use std::io::{self, Write};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, SyncSender, TrySendError};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use tracing::{Level, Metadata};
use tracing_subscriber::fmt::MakeWriter;
use xf_runtime::WORKER_PROGRESS_LOG_TARGET;

use super::writer::RuntimeLogFile;

const MAX_QUEUED_RECORDS: usize = 1024;
const MAX_QUEUED_PROGRESS: usize = 768;
const MAX_RECORD_BYTES: usize = 16 * 1024;
const REOPEN_INTERVAL: Duration = Duration::from_secs(1);
const TRUNCATED_RECORD_SUFFIX: &[u8] = b" [truncated]\n";

#[derive(Clone, Default)]
pub struct RuntimeLogHealth(Arc<CollectorStatus>);

#[derive(Default)]
struct CollectorStatus {
    available: AtomicBool,
    dropped_progress: AtomicU64,
    dropped_important: AtomicU64,
}

impl RuntimeLogHealth {
    pub(crate) fn is_available(&self) -> bool {
        self.0.available.load(Ordering::Acquire)
    }

    pub(crate) fn dropped_records(&self) -> (u64, u64) {
        let important = self.0.dropped_important.load(Ordering::Relaxed);
        let progress = self.0.dropped_progress.load(Ordering::Relaxed);
        (progress.saturating_add(important), important)
    }

    fn mark_failed(&self, action: &str, error: &io::Error, report_initial: bool) {
        if self.0.available.swap(false, Ordering::AcqRel) || report_initial {
            let _ = writeln!(io::stderr().lock(), "Runtime log {action} failed: {error}");
        }
    }

    fn mark_available(&self) {
        self.0.available.store(true, Ordering::Release);
    }

    fn mark_stopped(&self) {
        self.0.available.store(false, Ordering::Release);
    }

    fn record_drop(&self, important_record: Option<&[u8]>, reason: &str) {
        if let Some(record) = important_record {
            self.0.dropped_important.fetch_add(1, Ordering::Relaxed);
            // This fallback must never enter the tracing subscriber again.
            let mut stderr = io::stderr().lock();
            let _ = write!(stderr, "Runtime log fallback ({reason}): ");
            let _ = stderr.write_all(record);
        } else {
            self.0.dropped_progress.fetch_add(1, Ordering::Relaxed);
        }
    }
}

#[must_use = "hold the guard until server shutdown to drain the runtime log queue"]
#[derive(Default)]
pub struct RuntimeLogGuard {
    health: RuntimeLogHealth,
    worker: Option<(QueuedLogWriter, JoinHandle<()>)>,
}

impl RuntimeLogGuard {
    pub fn health(&self) -> RuntimeLogHealth {
        self.health.clone()
    }
}

impl Drop for RuntimeLogGuard {
    fn drop(&mut self) {
        if let Some((writer, handle)) = self.worker.take() {
            writer.0.sender.lock().unwrap().take();
            let _ = handle.join();
            self.health.mark_stopped();
        }
    }
}

#[derive(Clone)]
pub(super) struct QueuedLogWriter(Arc<LogQueue>);

struct LogQueue {
    sender: Mutex<Option<SyncSender<LogRecord>>>,
    queued_progress: AtomicUsize,
    health: RuntimeLogHealth,
}

struct LogRecord {
    bytes: Vec<u8>,
    is_progress: bool,
}

impl LogRecord {
    fn new(bytes: &[u8], is_progress: bool) -> Self {
        let bytes = if bytes.len() <= MAX_RECORD_BYTES {
            bytes.to_vec()
        } else {
            let prefix = &bytes[..MAX_RECORD_BYTES - TRUNCATED_RECORD_SUFFIX.len()];
            let end = std::str::from_utf8(prefix).map_or_else(|err| err.valid_up_to(), str::len);
            let mut truncated = Vec::with_capacity(MAX_RECORD_BYTES);
            truncated.extend_from_slice(&prefix[..end]);
            truncated.extend_from_slice(TRUNCATED_RECORD_SUFFIX);
            truncated
        };
        Self { bytes, is_progress }
    }

    fn report_drop(&self, health: &RuntimeLogHealth, reason: &str) {
        health.record_drop((!self.is_progress).then_some(self.bytes.as_slice()), reason);
    }
}

impl QueuedLogWriter {
    fn channel(health: RuntimeLogHealth) -> (Self, Receiver<LogRecord>) {
        let (sender, receiver) = mpsc::sync_channel(MAX_QUEUED_RECORDS);
        (
            Self(Arc::new(LogQueue {
                sender: Mutex::new(Some(sender)),
                queued_progress: AtomicUsize::new(0),
                health,
            })),
            receiver,
        )
    }

    fn enqueue(&self, bytes: &[u8], is_progress: bool) {
        let queue = &self.0;
        if is_progress
            && queue
                .queued_progress
                .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |count| {
                    (count < MAX_QUEUED_PROGRESS).then_some(count + 1)
                })
                .is_err()
        {
            queue.health.record_drop(None, "progress queue full");
            return;
        }

        let record = LogRecord::new(bytes, is_progress);
        // The sender mutex is held only for the nonblocking operation. The file
        // thread never takes it, including while reading or rotating files.
        let result = match queue.sender.lock().unwrap().as_ref() {
            Some(sender) => sender.try_send(record),
            None => Err(TrySendError::Disconnected(record)),
        };
        if let Err(error) = result {
            if is_progress {
                queue.queued_progress.fetch_sub(1, Ordering::Relaxed);
            }
            match error {
                TrySendError::Full(record) => record.report_drop(&queue.health, "queue full"),
                TrySendError::Disconnected(record) => {
                    queue.health.mark_stopped();
                    record.report_drop(&queue.health, "collector stopped");
                }
            }
        }
    }
}

pub(super) fn start(file: RuntimeLogFile) -> (Option<QueuedLogWriter>, RuntimeLogGuard) {
    let health = RuntimeLogHealth::default();
    match file.prepare() {
        Ok(()) => health.mark_available(),
        Err(error) => health.mark_failed("initialization", &error, true),
    }
    let (writer, receiver) = QueuedLogWriter::channel(health.clone());
    let queue = writer.0.clone();
    let worker = thread::Builder::new()
        .name("runtime-log-writer".into())
        .spawn(move || write_records(file, receiver, &queue));
    match worker {
        Ok(handle) => (
            Some(writer.clone()),
            RuntimeLogGuard {
                health,
                worker: Some((writer, handle)),
            },
        ),
        Err(error) => {
            health.mark_failed("writer startup", &error, true);
            (
                None,
                RuntimeLogGuard {
                    health,
                    worker: None,
                },
            )
        }
    }
}

fn write_records(file: RuntimeLogFile, receiver: Receiver<LogRecord>, queue: &LogQueue) {
    let health = &queue.health;
    let mut needs_successful_write = false;
    loop {
        match receiver.recv_timeout(REOPEN_INTERVAL) {
            Ok(record) => {
                if record.is_progress {
                    queue.queued_progress.fetch_sub(1, Ordering::Relaxed);
                }
                if !health.is_available() {
                    if let Err(error) = file.prepare() {
                        health.mark_failed("reopen", &error, false);
                        record.report_drop(health, "file unavailable");
                        continue;
                    }
                }
                match file.append(&record.bytes) {
                    Ok(()) => {
                        needs_successful_write = false;
                        health.mark_available();
                    }
                    Err(error) => {
                        needs_successful_write = true;
                        health.mark_failed("write", &error, false);
                        record.report_drop(health, "write failed");
                    }
                }
            }
            Err(RecvTimeoutError::Timeout) => {
                // Reopening is enough after an initialization failure. A failed
                // append or rotation needs a successful write to prove recovery.
                if !needs_successful_write && !health.is_available() && file.prepare().is_ok() {
                    health.mark_available();
                }
            }
            Err(RecvTimeoutError::Disconnected) => break,
        }
    }
}

pub(super) struct QueuedLogRecord<'a> {
    writer: &'a QueuedLogWriter,
    is_progress: bool,
}

impl<'a> MakeWriter<'a> for QueuedLogWriter {
    type Writer = QueuedLogRecord<'a>;

    fn make_writer(&'a self) -> Self::Writer {
        QueuedLogRecord {
            writer: self,
            is_progress: false,
        }
    }

    fn make_writer_for(&'a self, meta: &Metadata<'_>) -> Self::Writer {
        let is_progress = meta.target() == WORKER_PROGRESS_LOG_TARGET
            && !matches!(*meta.level(), Level::WARN | Level::ERROR)
            && meta.fields().field("progress_percent").is_some()
            && meta.fields().field("status").is_none();
        QueuedLogRecord {
            writer: self,
            is_progress,
        }
    }
}

impl Write for QueuedLogRecord<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.writer.enqueue(bytes, self.is_progress);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use tracing_subscriber::layer::SubscriberExt;

    use super::*;
    use crate::runtime_log::file_layer;

    #[test]
    fn runtime_log_queue_reserves_capacity_for_terminal_and_warning_events() {
        let health = RuntimeLogHealth::default();
        let (writer, receiver) = QueuedLogWriter::channel(health.clone());
        let subscriber = tracing_subscriber::registry().with(file_layer(writer));
        tracing::subscriber::with_default(subscriber, || {
            for _ in 0..=MAX_QUEUED_PROGRESS {
                tracing::info!(target: WORKER_PROGRESS_LOG_TARGET, progress_percent = 10.0, "Progress");
            }
            tracing::info!(target: WORKER_PROGRESS_LOG_TARGET, progress_percent = 100.0, status = "completed", "Ended");
            tracing::warn!(target: WORKER_PROGRESS_LOG_TARGET, progress_percent = 10.0, "Warning");
        });
        let queued = receiver.try_iter().collect::<Vec<_>>();
        assert_eq!(queued.len(), MAX_QUEUED_PROGRESS + 2);
        assert!(queued[..MAX_QUEUED_PROGRESS]
            .iter()
            .all(|record| record.is_progress));
        let terminal = &queued[MAX_QUEUED_PROGRESS..];
        assert!(terminal.iter().all(|record| !record.is_progress));
        assert!(std::str::from_utf8(&terminal[0].bytes)
            .unwrap()
            .contains("Ended"));
        assert!(std::str::from_utf8(&terminal[1].bytes)
            .unwrap()
            .contains("Warning"));
        assert_eq!(health.dropped_records(), (1, 0));
    }

    #[test]
    fn runtime_log_queue_counts_important_overflow() {
        let health = RuntimeLogHealth::default();
        let (writer, receiver) = QueuedLogWriter::channel(health.clone());
        for _ in 0..=MAX_QUEUED_RECORDS {
            writer.enqueue(b"fixture important event\n", false);
        }
        assert_eq!(receiver.try_iter().count(), MAX_QUEUED_RECORDS);
        assert_eq!(health.dropped_records(), (1, 1));
    }

    #[test]
    fn runtime_log_queue_bounds_record_bytes_without_splitting_utf8() {
        let input = "界".repeat(MAX_RECORD_BYTES);
        let record = LogRecord::new(input.as_bytes(), false);
        assert!(record.bytes.len() <= MAX_RECORD_BYTES);
        assert!(std::str::from_utf8(&record.bytes).is_ok());
        assert!(record.bytes.ends_with(TRUNCATED_RECORD_SUFFIX));
    }
}
