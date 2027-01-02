use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

use chrono::{DateTime, Local, NaiveDate, TimeDelta};
use serde::Serialize;
use xf_config::AuditLogConfig;

mod archive_identity;
mod reader;

const LOG_FILE: &str = "audit.log";
const LOCK_FILE: &str = "audit.log.rotate.lock";
const ARCHIVE_DATE_FORMAT: &str = "%Y-%m-%d";
const ARCHIVE_DATE_LEN: usize = 10;

pub struct AuditLog {
    filename: String,
    dir: PathBuf,
    config: AuditLogConfig,
    archive_index: reader::ArchiveIndex,
}

struct Archive {
    path: PathBuf,
    day: NaiveDate,
}

impl AuditLog {
    pub fn new(dir: &Path, config: AuditLogConfig) -> Self {
        Self {
            filename: LOG_FILE.into(),
            dir: dir.to_owned(),
            config,
            archive_index: reader::ArchiveIndex::default(),
        }
    }

    /// Reuse locking, midnight/size rotation and retention without exposing
    /// model request events to the audit reader.
    pub fn append_model_request(
        config: &xf_config::ModelRequestLogConfig,
        event: &impl Serialize,
    ) -> io::Result<()> {
        let file = &config.file;
        let filename = file
            .file_name()
            .and_then(|s| s.to_str())
            .filter(|s| {
                !["runtime.log", LOG_FILE]
                    .iter()
                    .any(|n| n.eq_ignore_ascii_case(s))
            })
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "invalid model request log name",
                )
            })?;
        let mut sink = Self::new(file.parent().unwrap_or(Path::new(".")), config.rotation);
        sink.filename = filename.into();
        sink.append(event)
    }

    pub fn append(&self, event: &impl Serialize) -> io::Result<()> {
        let mut line = serde_json::to_vec(event)?;
        line.push(b'\n');
        fs::create_dir_all(&self.dir)?;
        let lock = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(self.dir.join(format!("{}.rotate.lock", self.filename)))?;
        lock.lock()?;

        let current = self.dir.join(&self.filename);
        match fs::metadata(&current) {
            Ok(info) if info.len() != 0 => {
                let now = Local::now().date_naive();
                let modified: DateTime<Local> = info.modified()?.into();
                let day = modified.date_naive();
                let midnight = day < now;
                let over_size = self.config.max_bytes > 0
                    && info.len().saturating_add(line.len() as u64) >= self.config.max_bytes;
                if midnight || over_size {
                    self.rotate(&current, if midnight { day } else { now }, midnight)?;
                    self.prune(now);
                }
            }
            Ok(_) => {}
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(error),
        }
        let mut options = OpenOptions::new();
        options.append(true).create(true);
        #[cfg(unix)]
        if self.filename != LOG_FILE {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let mut file = options.open(current)?;
        #[cfg(unix)]
        if self.filename != LOG_FILE {
            use std::os::unix::fs::PermissionsExt;
            file.set_permissions(fs::Permissions::from_mode(0o600))?;
        }
        file.write_all(&line)
    }

    fn rotate(&self, current: &Path, day: NaiveDate, midnight: bool) -> io::Result<()> {
        let base = format!("{}.{}", self.filename, day.format(ARCHIVE_DATE_FORMAT));
        let base_path = self.dir.join(&base);
        if midnight && !base_path.try_exists()? {
            return fs::rename(current, base_path);
        }
        for index in 1u64.. {
            let archive = self.dir.join(format!("{base}.{index}"));
            if !archive.try_exists()? {
                return fs::rename(current, archive);
            }
        }
        unreachable!("positive archive sequence is unbounded in practice")
    }

    fn prune(&self, today: NaiveDate) {
        let oldest = (self.config.retention_days > 0)
            .then(|| today.checked_sub_signed(TimeDelta::days(self.config.retention_days.into())))
            .flatten();
        let mut kept = Vec::new();
        let Ok(archives) = self.archives() else {
            return;
        };
        for archive in archives {
            let Ok(modified) = fs::metadata(&archive.path).and_then(|info| info.modified()) else {
                continue;
            };
            if oldest.is_some_and(|min| archive.day < min) {
                let _ = fs::remove_file(&archive.path);
            } else {
                kept.push((modified, archive.path));
            }
        }
        if self.config.backup_count > 0 && kept.len() > self.config.backup_count {
            kept.sort_unstable();
            let excess = kept.len() - self.config.backup_count;
            for (_, path) in kept.into_iter().take(excess) {
                let _ = fs::remove_file(path);
            }
        }
    }

    fn archives(&self) -> io::Result<Vec<Archive>> {
        let entries = match fs::read_dir(&self.dir) {
            Ok(entries) => entries,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(error) => return Err(error),
        };
        Ok(entries
            .filter_map(|entry| {
                entry
                    .inspect_err(|error| tracing::warn!(error_kind = ?error.kind(), "Failed to list audit archive"))
                    .ok()
            })
            .filter_map(|entry| {
                let name = entry.file_name();
                let suffix = name.to_str()?.strip_prefix(self.filename.as_str())?.strip_prefix('.')?;
                let (date, segment) = suffix.split_at_checked(ARCHIVE_DATE_LEN)?;
                if !segment.is_empty()
                    && !segment.strip_prefix('.').is_some_and(|number| {
                        !number.is_empty() && number.bytes().all(|b| b.is_ascii_digit())
                    })
                {
                    return None;
                }
                let day = NaiveDate::parse_from_str(date, ARCHIVE_DATE_FORMAT).ok()?;
                if !entry
                    .file_type()
                    .inspect_err(|error| tracing::warn!(error_kind = ?error.kind(), "Failed to inspect audit archive"))
                    .ok()?
                    .is_file()
                {
                    return None;
                }
                Some(Archive {
                    path: entry.path(),
                    day,
                })
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::FileTimes;

    #[test]
    fn rotates_daily_and_by_size_and_applies_retention() {
        let dir = tempfile::tempdir().unwrap();
        let log = AuditLog::new(
            dir.path(),
            AuditLogConfig {
                max_bytes: 60,
                retention_days: 1,
                backup_count: 2,
            },
        );
        let today = Local::now().date_naive();
        let yesterday = today.pred_opt().unwrap();
        let old = yesterday.pred_opt().unwrap();
        let expired = dir.path().join(format!("audit.log.{old}.1"));
        let unrelated = dir.path().join("audit.log.unrelated");
        let daily = dir.path().join(format!("audit.log.{yesterday}"));
        let first_segment = dir.path().join(format!("audit.log.{today}.1"));
        let second_segment = dir.path().join(format!("audit.log.{today}.2"));
        fs::write(&expired, "{}\n").unwrap();
        fs::write(&unrelated, "{}\n").unwrap();

        let active = dir.path().join(LOG_FILE);
        let previous = serde_json::json!({"user":"previous day"});
        log.append(&previous).unwrap();
        let prior_timestamp = yesterday
            .and_hms_opt(18, 0, 0)
            .unwrap()
            .and_local_timezone(Local)
            .earliest()
            .unwrap();
        OpenOptions::new()
            .write(true)
            .open(&active)
            .unwrap()
            .set_times(FileTimes::new().set_modified(prior_timestamp.into()))
            .unwrap();

        let entry = serde_json::json!({"user":"a sufficiently long audit entry"});
        log.append(&entry).unwrap();
        assert!(daily.is_file());
        assert!(!expired.exists());
        log.append(&entry).unwrap();
        assert!(first_segment.is_file());
        log.append(&entry).unwrap();
        assert!(second_segment.is_file());
        assert!(!daily.exists());
        assert!(unrelated.is_file());
        let mut records = Vec::new();
        log.visit(|event| records.push(event));
        assert_eq!(records, vec![entry; 3]);
    }
}
