use std::path::{Path, PathBuf};
use std::sync::Mutex;

use tracing::Event;
use tracing_subscriber::filter::filter_fn;
use tracing_subscriber::fmt::format::Writer;
use tracing_subscriber::fmt::{FmtContext, FormatEvent, FormatFields};
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;
use tracing_subscriber::{EnvFilter, Layer};
use xf_runtime::WORKER_PROGRESS_LOG_TARGET;

mod file_identity;
mod tail;
mod writer;

pub(crate) use tail::read_runtime_log;

pub const RUNTIME_LOG_TARGET: &str = "xf_server::runtime_log";
const LOG_FILENAME: &str = "runtime.log";

// Keep this process's readers and file rotation on one view of the file set.
static LOG_FILES: Mutex<()> = Mutex::new(());

fn log_path(directory: &Path) -> PathBuf {
    directory.join(LOG_FILENAME)
}

pub fn init_tracing(log_level: &str, log_directory: Option<&Path>) -> anyhow::Result<()> {
    let level = log_level.trim().to_ascii_lowercase();
    let level = match level.as_str() {
        "warning" => "warn",
        "critical" => "error",
        "" => "info",
        other => other,
    };
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new(level));
    let file_layer =
        log_directory.and_then(
            |directory| match writer::RuntimeLogWriter::open(directory) {
                Ok(writer) => Some(file_layer(writer)),
                Err(error) => {
                    eprintln!("Unable to initialize runtime log: {error}");
                    None
                }
            },
        );
    tracing_subscriber::registry()
        .with(filter)
        .with(tracing_subscriber::fmt::layer())
        .with(file_layer)
        .try_init()
        .map_err(|error| anyhow::anyhow!("Failed to initialize tracing: {error}"))
}

// Only explicitly designated application events may reach the HTTP-visible log.
fn file_layer<S>(writer: writer::RuntimeLogWriter) -> impl Layer<S>
where
    S: tracing::Subscriber + for<'lookup> tracing_subscriber::registry::LookupSpan<'lookup>,
{
    tracing_subscriber::fmt::layer()
        .with_ansi(false)
        .event_format(RuntimeLogFormat)
        .with_writer(writer)
        .with_filter(filter_fn(|meta| {
            meta.is_event()
                && matches!(meta.target(), RUNTIME_LOG_TARGET | WORKER_PROGRESS_LOG_TARGET)
        }))
}

struct RuntimeLogFormat;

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
    fn runtime_log_persists_safe_tracing_without_console_diagnostics_or_span_fields() {
        let directory = tempfile::tempdir().unwrap();
        let subscriber = tracing_subscriber::registry().with(file_layer(
            writer::RuntimeLogWriter::open(directory.path()).unwrap(),
        ));
        tracing::subscriber::with_default(subscriber, || {
            let span = tracing::info_span!("internal", password = "fixture-span-password");
            let _entered = span.enter();
            tracing::warn!("setup_token=fixture-console-token");
            tracing::info!(target: RUNTIME_LOG_TARGET, "Model terminated");
            tracing::info!(target: WORKER_PROGRESS_LOG_TARGET, progress_percent = 12.5, "Inference progress");
        });
        let log = std::fs::read_to_string(log_path(directory.path())).unwrap();
        assert!(log.contains("INFO Model terminated"));
        assert!(log.contains("Inference progress progress_percent=12.5"));
        assert!(!log.contains("fixture"));
        let page = serde_json::to_value(read_runtime_log(directory.path(), "").unwrap()).unwrap();
        assert_eq!(page["text"], log);
    }
}
