use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use chrono::{DateTime, Local, NaiveDate, TimeDelta};
use serde::Serialize;
use serde_json::Value;
use xf_config::AuditLogConfig;

const LOG_FILE: &str = "audit.log";
const LOCK_FILE: &str = "audit.log.rotate.lock";
const ARCHIVE_DATE_FORMAT: &str = "%Y-%m-%d";
const ARCHIVE_DATE_LEN: usize = 10;

pub struct AuditLog {
    dir: PathBuf,
    config: AuditLogConfig,
}

struct Archive {
    path: PathBuf,
    day: NaiveDate,
    modified: SystemTime,
}

impl AuditLog {
    pub fn new(dir: &Path, config: AuditLogConfig) -> Self {
        Self {
            dir: dir.to_owned(),
            config,
        }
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
            .open(self.dir.join(LOCK_FILE))?;
        lock.lock()?;

        let current = self.dir.join(LOG_FILE);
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
        let mut file = OpenOptions::new().append(true).create(true).open(current)?;
        file.write_all(&line)
    }

    pub fn visit(&self, mut visit_entry: impl FnMut(Value)) {
        // Open the files under the rotation lock, then scan outside that lock.
        // The captured active length bounds a scan while requests continue appending.
        let lock = File::open(self.dir.join(LOCK_FILE)).ok();
        let _ = lock.as_ref().map(File::lock_shared);
        let archives = self.archives();
        let files = std::iter::once(self.dir.join(LOG_FILE))
            .chain(archives.into_iter().map(|archive| archive.path))
            .filter_map(|path| {
                let file = File::open(path).ok()?;
                let len = file.metadata().ok()?.len();
                Some(file.take(len))
            })
            .collect::<Vec<_>>();
        drop(lock);

        for file in files {
            let mut reader = BufReader::new(file);
            let mut line = Vec::new();
            while let Ok(1..) = reader.read_until(b'\n', &mut line) {
                if let Ok(entry @ Value::Object(_)) = serde_json::from_slice(&line) {
                    visit_entry(entry);
                }
                line.clear();
            }
        }
    }

    fn rotate(&self, current: &Path, day: NaiveDate, midnight: bool) -> io::Result<()> {
        let base = format!("{LOG_FILE}.{}", day.format(ARCHIVE_DATE_FORMAT));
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
        for archive in self.archives() {
            if oldest.is_some_and(|min| archive.day < min) {
                let _ = fs::remove_file(&archive.path);
            } else {
                kept.push(archive);
            }
        }
        if self.config.backup_count > 0 && kept.len() > self.config.backup_count {
            kept.sort_by_key(|archive| (archive.modified, archive.path.clone()));
            let excess = kept.len() - self.config.backup_count;
            for archive in kept.into_iter().take(excess) {
                let _ = fs::remove_file(&archive.path);
            }
        }
    }

    fn archives(&self) -> Vec<Archive> {
        let Ok(entries) = fs::read_dir(&self.dir) else {
            return Vec::new();
        };
        entries
            .filter_map(Result::ok)
            .filter_map(|entry| {
                let name = entry.file_name();
                let suffix = name.to_str()?.strip_prefix(LOG_FILE)?.strip_prefix('.')?;
                let (date, segment) = suffix.split_at_checked(ARCHIVE_DATE_LEN)?;
                if !segment.is_empty()
                    && !segment.strip_prefix('.').is_some_and(|number| {
                        !number.is_empty() && number.bytes().all(|b| b.is_ascii_digit())
                    })
                {
                    return None;
                }
                let day = NaiveDate::parse_from_str(date, ARCHIVE_DATE_FORMAT).ok()?;
                if !entry.file_type().ok()?.is_file() {
                    return None;
                }
                let modified = entry.metadata().ok()?.modified().ok()?;
                Some(Archive {
                    path: entry.path(),
                    day,
                    modified,
                })
            })
            .collect()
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
