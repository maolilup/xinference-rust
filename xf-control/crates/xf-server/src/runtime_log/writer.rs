use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

use tracing_subscriber::fmt::MakeWriter;

use super::{log_path, LOG_FILENAME, LOG_FILES};

const DEFAULT_ROTATION_BYTES: u64 = 100 * 1024 * 1024;
const DEFAULT_BACKUP_COUNT: u32 = 300;
const MAX_BACKUP_COUNT: u32 = 1024;

pub(super) struct RuntimeLogWriter {
    path: PathBuf,
    rotation_bytes: u64,
    backup_count: u32,
}

impl RuntimeLogWriter {
    pub(super) fn open(directory: &Path) -> io::Result<Self> {
        fs::create_dir_all(directory)?;
        let path = log_path(directory);
        open_append(&path)?;
        Ok(Self {
            path,
            rotation_bytes: std::env::var("XINFERENCE_LOG_MAX_BYTES")
                .ok()
                .and_then(|value| value.parse().ok())
                .unwrap_or(DEFAULT_ROTATION_BYTES),
            backup_count: std::env::var("XINFERENCE_LOG_BACKUP_COUNT")
                .ok()
                .and_then(|value| value.parse().ok())
                .unwrap_or(DEFAULT_BACKUP_COUNT)
                .min(MAX_BACKUP_COUNT),
        })
    }

    fn append(&self, record: &[u8]) -> io::Result<()> {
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

impl<'a> MakeWriter<'a> for RuntimeLogWriter {
    type Writer = RuntimeLogRecord<'a>;

    fn make_writer(&'a self) -> Self::Writer {
        RuntimeLogRecord(self)
    }
}

pub(super) struct RuntimeLogRecord<'a>(&'a RuntimeLogWriter);

impl Write for RuntimeLogRecord<'_> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.0.append(buf)?;
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime_log::read_runtime_log;

    #[test]
    fn rotation_replaces_oldest_file_and_resets_evicted_cursors() {
        let directory = tempfile::tempdir().unwrap();
        let writer = RuntimeLogWriter {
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
