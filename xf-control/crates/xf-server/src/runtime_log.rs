use std::io::IsTerminal;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use tracing::field::{Field, Visit};
use tracing::Event;
use tracing_subscriber::filter::filter_fn;
use tracing_subscriber::fmt::format::{self, Format, Writer};
use tracing_subscriber::fmt::{FmtContext, FormatEvent, FormatFields};
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;
use tracing_subscriber::{EnvFilter, Layer};
use xf_runtime::WORKER_PROGRESS_LOG_TARGET;

mod file_identity;
mod queue;
mod tail;
mod writer;

pub use queue::{RuntimeLogGuard, RuntimeLogHealth};
pub(crate) use tail::read_runtime_log;

pub const RUNTIME_LOG_TARGET: &str = "xf_server::runtime_log";
const LOG_FILENAME: &str = "runtime.log";
const PROGRESS_BAR_WIDTH: usize = 20;

// Keep this process's readers and file rotation on one view of the file set.
static LOG_FILES: Mutex<()> = Mutex::new(());

fn log_path(directory: &Path) -> PathBuf {
    directory.join(LOG_FILENAME)
}

pub fn init_tracing(
    log_level: &str,
    log_directory: Option<&Path>,
) -> anyhow::Result<RuntimeLogGuard> {
    let level = log_level.trim().to_ascii_lowercase();
    let level = match level.as_str() {
        "warning" => "warn",
        "critical" => "error",
        "" => "info",
        other => other,
    };
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new(level));
    let (writer, guard) = log_directory
        .map(|directory| queue::start(writer::RuntimeLogFile::new(directory)))
        .unwrap_or_default();
    tracing_subscriber::registry()
        .with(filter)
        .with(
            tracing_subscriber::fmt::layer()
                .event_format(ConsoleLogFormat::new(std::io::stdout().is_terminal())),
        )
        .with(writer.map(file_layer))
        .try_init()
        .map_err(|error| anyhow::anyhow!("Failed to initialize tracing: {error}"))?;
    Ok(guard)
}

// Only explicitly designated application events may reach the HTTP-visible log.
fn file_layer<S>(writer: queue::QueuedLogWriter) -> impl Layer<S>
where
    S: tracing::Subscriber + for<'lookup> tracing_subscriber::registry::LookupSpan<'lookup>,
{
    tracing_subscriber::fmt::layer()
        .with_ansi(false)
        .event_format(RuntimeLogFormat)
        .with_writer(writer)
        .with_filter(filter_fn(|meta| {
            meta.is_event()
                && matches!(
                    meta.target(),
                    RUNTIME_LOG_TARGET | WORKER_PROGRESS_LOG_TARGET
                )
        }))
}

struct RuntimeLogFormat;

struct ConsoleLogFormat {
    interactive: bool,
    default: Format,
}

impl ConsoleLogFormat {
    fn new(interactive: bool) -> Self {
        Self {
            interactive,
            default: format::format(),
        }
    }
}

#[derive(Default)]
struct ProgressPercent(Option<f64>);

impl Visit for ProgressPercent {
    fn record_f64(&mut self, field: &Field, value: f64) {
        if field.name() == "progress_percent" && (0.0..=100.0).contains(&value) {
            self.0 = Some(value);
        }
    }

    fn record_debug(&mut self, _: &Field, _: &dyn std::fmt::Debug) {}
}

impl<S, N> FormatEvent<S, N> for ConsoleLogFormat
where
    S: tracing::Subscriber + for<'lookup> tracing_subscriber::registry::LookupSpan<'lookup>,
    N: for<'writer> FormatFields<'writer> + 'static,
{
    fn format_event(
        &self,
        context: &FmtContext<'_, S, N>,
        mut writer: Writer<'_>,
        event: &Event<'_>,
    ) -> std::fmt::Result {
        if self.interactive && event.metadata().target() == WORKER_PROGRESS_LOG_TARGET {
            let mut progress = ProgressPercent::default();
            event.record(&mut progress);
            if let Some(percent) = progress.0 {
                let filled = (percent / 100.0 * PROGRESS_BAR_WIDTH as f64) as usize;
                write!(
                    writer,
                    "[{}{}] {percent:.1}% ",
                    "#".repeat(filled),
                    "-".repeat(PROGRESS_BAR_WIDTH - filled)
                )?;
                return RuntimeLogFormat.format_event(context, writer, event);
            }
        }
        self.default.format_event(context, writer, event)
    }
}

impl<S, N> FormatEvent<S, N> for RuntimeLogFormat
where
    S: tracing::Subscriber + for<'lookup> tracing_subscriber::registry::LookupSpan<'lookup>,
    N: for<'writer> FormatFields<'writer> + 'static,
{
    fn format_event(
        &self,
        context: &FmtContext<'_, S, N>,
        mut writer: Writer<'_>,
        event: &Event<'_>,
    ) -> std::fmt::Result {
        write!(
            writer,
            "{} {} ",
            chrono::Utc::now().to_rfc3339(),
            event.metadata().level()
        )?;
        context.format_fields(writer.by_ref(), event)?;
        writeln!(writer)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runtime_log_collector_reports_startup_failure_until_the_sink_can_open() {
        let directory = tempfile::tempdir().unwrap();
        let log = log_path(directory.path());
        std::fs::create_dir(&log).unwrap();
        let (_writer, guard) = queue::start(writer::RuntimeLogFile::new(directory.path()));
        let health = guard.health();
        assert!(!health.is_available());

        std::fs::remove_dir(&log).unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !health.is_available() && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert!(health.is_available());
        let page = serde_json::to_value(read_runtime_log(directory.path(), "").unwrap()).unwrap();
        assert_eq!(page["text"], "");
    }

    #[test]
    fn runtime_log_persists_safe_tracing_without_console_diagnostics_or_span_fields() {
        let directory = tempfile::tempdir().unwrap();
        let (writer, guard) = queue::start(writer::RuntimeLogFile::new(directory.path()));
        let subscriber = tracing_subscriber::registry().with(file_layer(writer.unwrap()));
        tracing::subscriber::with_default(subscriber, || {
            let span = tracing::info_span!("internal", password = "fixture-span-password");
            let _entered = span.enter();
            tracing::warn!("setup_token=fixture-console-token");
            tracing::info!(target: RUNTIME_LOG_TARGET, "Model terminated");
            tracing::info!(target: WORKER_PROGRESS_LOG_TARGET, progress_percent = 12.5, "Inference progress");
        });
        drop(guard);
        let log = std::fs::read_to_string(log_path(directory.path())).unwrap();
        assert!(log.contains("INFO Model terminated"));
        assert!(log.contains("Inference progress progress_percent=12.5"));
        assert!(!log.contains("[##"));
        assert!(!log.contains("fixture"));
        let page = serde_json::to_value(read_runtime_log(directory.path(), "").unwrap()).unwrap();
        assert_eq!(page["text"], log);
    }

    #[test]
    fn console_progress_bar_is_interactive_and_requires_a_numeric_percentage() {
        for interactive in [true, false] {
            let directory = tempfile::tempdir().unwrap();
            let (writer, guard) = queue::start(writer::RuntimeLogFile::new(directory.path()));
            let subscriber = tracing_subscriber::registry().with(
                tracing_subscriber::fmt::layer()
                    .with_ansi(false)
                    .event_format(ConsoleLogFormat::new(interactive))
                    .with_writer(writer.unwrap()),
            );
            tracing::subscriber::with_default(subscriber, || {
                tracing::info!(target: WORKER_PROGRESS_LOG_TARGET, progress_percent = 25.0, "Download progress");
                tracing::info!(target: WORKER_PROGRESS_LOG_TARGET, chunks = 3, "Inference progress");
                tracing::info!(target: WORKER_PROGRESS_LOG_TARGET, progress_percent = f64::NAN, "Invalid sample");
                tracing::info!(progress_percent = 25.0, "Other diagnostic");
            });
            drop(guard);
            let log = std::fs::read_to_string(log_path(directory.path())).unwrap();
            assert!(log.contains("Download progress progress_percent=25.0"));
            assert!(log.contains("Inference progress chunks=3"));
            assert!(log.contains("Invalid sample progress_percent=NaN"));
            assert!(log.contains("Other diagnostic progress_percent=25.0"));
            assert_eq!(
                log.matches("[#####---------------] 25.0%").count(),
                usize::from(interactive)
            );
        }
    }
}
