use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

use super::{log_path, LOG_FILENAME, LOG_FILES};

const DEFAULT_ROTATION_BYTES: u64 = 100 * 1024 * 1024;
const DEFAULT_BACKUP_COUNT: u32 = 300;
const MAX_BACKUP_COUNT: u32 = 1024;

pub(super) struct RuntimeLogFile {
    path: PathBuf,
    rotation_bytes: u64,
    backup_count: u32,
}

impl RuntimeLogFile {
    pub(super) fn new(directory: &Path) -> Self {
        Self {
            path: log_path(directory),
            rotation_bytes: std::env::var("XINFERENCE_LOG_MAX_BYTES")
                .ok()
                .and_then(|value| value.parse().ok())
                .unwrap_or(DEFAULT_ROTATION_BYTES),
            backup_count: std::env::var("XINFERENCE_LOG_BACKUP_COUNT")
                .ok()
                .and_then(|value| value.parse().ok())
                .unwrap_or(DEFAULT_BACKUP_COUNT)
                .min(MAX_BACKUP_COUNT),
        }
    }

    pub(super) fn prepare(&self) -> io::Result<()> {
        let _files = LOG_FILES.lock().unwrap_or_else(|error| error.into_inner());
        if let Some(directory) = self
            .path
            .parent()
            .filter(|path| !path.as_os_str().is_empty())
        {
            fs::create_dir_all(directory)?;
        }
        open_append(&self.path).map(drop)
    }

    pub(super) fn append(&self, record: &[u8]) -> io::Result<()> {
        let _files = LOG_FILES.lock().unwrap_or_else(|error| error.into_inner());
        let mut file = open_append(&self.path)?;
        if self.rotation_bytes > 0 && self.backup_count > 0 {
            let size = file.metadata()?.len();
            if size > 0 && size.saturating_add(record.len() as u64) > self.rotation_bytes {
                drop(file);
                self.rotate()?;
                file = open_append(&self.path)?;
            }
        }
        file.write_all(record)
    }

    fn rotate(&self) -> io::Result<()> {
        let archive = |sequence| {
            self.path
                .with_file_name(format!("{LOG_FILENAME}.{sequence}"))
        };
        for sequence in (1..self.backup_count).rev() {
            match fs::rename(archive(sequence), archive(sequence + 1)) {
                Ok(()) => {}
                Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                Err(error) => return Err(error),
            }
        }
        fs::rename(&self.path, archive(1))
    }
}

fn open_append(path: &Path) -> io::Result<File> {
    OpenOptions::new().create(true).append(true).open(path)
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use tracing_subscriber::layer::SubscriberExt;

    use super::*;
    use crate::runtime_log::{file_layer, queue, read_runtime_log, RUNTIME_LOG_TARGET};

    #[test]
    fn runtime_log_collector_recovers_from_blocked_rotation_on_next_write() {
        let directory = tempfile::tempdir().unwrap();
        let path = log_path(directory.path());
        let archive = path.with_file_name("runtime.log.1");
        fs::write(&path, "history\n").unwrap();
        fs::create_dir(&archive).unwrap();
        let (writer, guard) = queue::start(RuntimeLogFile {
            path: path.clone(),
            rotation_bytes: 16,
            backup_count: 1,
        });
        let health = guard.health();
        assert!(health.is_available());
        let subscriber = tracing_subscriber::registry().with(file_layer(writer.unwrap()));
        tracing::subscriber::with_default(subscriber, || {
            tracing::warn!(target: RUNTIME_LOG_TARGET, "Rotation blocked");
            let deadline = Instant::now() + Duration::from_secs(5);
            while health.is_available() && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(10));
            }
            assert!(!health.is_available());
            assert_eq!(fs::read_to_string(&path).unwrap(), "history\n");

            fs::remove_dir(&archive).unwrap();
            tracing::info!(target: RUNTIME_LOG_TARGET, "Rotation restored");
            let deadline = Instant::now() + Duration::from_secs(5);
            while !health.is_available() && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(10));
            }
            assert!(health.is_available());
        });
        drop(guard);
        assert!(fs::read_to_string(path)
            .unwrap()
            .contains("Rotation restored"));
        assert_eq!(fs::read_to_string(archive).unwrap(), "history\n");
        assert_eq!(health.dropped_records(), (1, 1));
    }

    #[test]
    fn rotation_replaces_oldest_file_and_resets_evicted_cursors() {
        let directory = tempfile::tempdir().unwrap();
        let writer = RuntimeLogFile {
            path: log_path(directory.path()),
            rotation_bytes: 12,
            backup_count: 2,
        };
        writer.append(b"first line\n").unwrap();
        let first = serde_json::to_value(read_runtime_log(directory.path(), "").unwrap()).unwrap();
        writer.append(b"second line\n").unwrap();
        writer.append(b"third line\n").unwrap();
        writer.append(b"fourth line\n").unwrap();

        assert_eq!(
            fs::read_to_string(directory.path().join("runtime.log.2")).unwrap(),
            "second line\n"
        );
        let page = read_runtime_log(directory.path(), first["cursor"].as_str().unwrap()).unwrap();
        let page = serde_json::to_value(page).unwrap();
        assert_eq!(page["text"], "fourth line\n");
        assert_eq!(page["reset"], true);
    }
}
