use std::collections::{HashMap, HashSet};
use std::fs::{File, Metadata};
use std::io::{self, BufRead, BufReader, Read, Take};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use chrono::{DateTime, NaiveDate, NaiveDateTime, Utc};
use serde_json::Value;

use super::archive_identity::ArchiveIdentity;
use super::{AuditLog, LOCK_FILE, LOG_FILE};

const MAX_INDEXED_ARCHIVES: usize = 1024;

#[derive(Default)]
pub(super) struct ArchiveIndex(Mutex<HashMap<PathBuf, IndexedArchive>>);

#[derive(Clone, Copy)]
struct IndexedArchive {
    identity: ArchiveIdentity,
    bounds: TimestampBounds,
}

#[derive(Default, Clone, Copy)]
struct TimestampBounds(Option<(DateTime<Utc>, DateTime<Utc>)>);

impl TimestampBounds {
    fn include(&mut self, time: DateTime<Utc>) {
        let (first, last) = self.0.unwrap_or((time, time));
        self.0 = Some((first.min(time), last.max(time)));
    }

    fn overlaps(self, range: TimeRange) -> bool {
        self.0.is_some_and(|(first, last)| {
            range.from.is_none_or(|from| last >= from) && range.to.is_none_or(|to| first <= to)
        })
    }
}

#[derive(Clone, Copy)]
struct TimeRange {
    from: Option<DateTime<Utc>>,
    to: Option<DateTime<Utc>>,
}

impl TimeRange {
    fn is_bounded(self) -> bool {
        self.from.is_some() || self.to.is_some()
    }

    fn contains(self, time: DateTime<Utc>) -> bool {
        self.from.is_none_or(|from| time >= from) && self.to.is_none_or(|to| time <= to)
    }
}

struct Snapshot {
    active: Option<Take<File>>,
    archives: Vec<ArchiveFile>,
}

struct ArchiveFile {
    path: PathBuf,
    file: Take<File>,
    unindexed: Option<ArchiveIdentity>,
}

impl AuditLog {
    pub fn visit(&self, visit_entry: impl FnMut(Value)) {
        if let Err(error) = self.visit_in_time_range(None, None, visit_entry) {
            tracing::warn!(error_kind = ?error.kind(), "Failed to read local audit log");
        }
    }

    pub fn visit_in_time_range(
        &self,
        from: Option<DateTime<Utc>>,
        to: Option<DateTime<Utc>>,
        mut visit_entry: impl FnMut(Value),
    ) -> io::Result<()> {
        if from.zip(to).is_some_and(|(from, to)| from > to) {
            return Ok(());
        }
        let range = TimeRange { from, to };
        let Snapshot { active, archives } = self.open_snapshot(range)?;
        if let Some(mut file) = active {
            read_entries(&mut file, range, false, &mut visit_entry)?;
        }
        for mut archive in archives {
            let bounds = match read_entries(
                &mut archive.file,
                range,
                archive.unindexed.is_some(),
                &mut visit_entry,
            ) {
                Ok(bounds) => bounds,
                Err(error) => {
                    tracing::warn!(error_kind = ?error.kind(), "Failed to read audit archive");
                    continue;
                }
            };
            if let Some((bounds, identity)) = bounds.zip(archive.unindexed) {
                let file = archive.file.get_ref();
                let current = file
                    .metadata()
                    .ok()
                    .and_then(|metadata| ArchiveIdentity::read(file, &metadata));
                if current == Some(identity) {
                    let mut index = self.archive_index.0.lock().unwrap();
                    if index.len() < MAX_INDEXED_ARCHIVES || index.contains_key(&archive.path) {
                        index.insert(archive.path, IndexedArchive { identity, bounds });
                    }
                }
            }
        }
        Ok(())
    }

    fn open_snapshot(&self, range: TimeRange) -> io::Result<Snapshot> {
        // Capture handles and the active length before rotation can rename or prune them.
        // The scan can then run without holding the lock used by writers.
        let lock = open_optional(&self.dir.join(LOCK_FILE))?;
        if let Some(lock) = &lock {
            lock.lock_shared()?;
        }
        let active = open_optional(&self.dir.join(LOG_FILE))?
            .map(|file| {
                let metadata = file_metadata(&file)?;
                Ok::<_, io::Error>(file.take(metadata.len()))
            })
            .transpose()?;
        let archives = self.archives()?;
        {
            let paths: HashSet<_> = archives.iter().map(|archive| &archive.path).collect();
            self.archive_index
                .0
                .lock()
                .unwrap()
                .retain(|path, _| paths.contains(path));
        }
        let archives = archives
            .into_iter()
            .filter_map(|archive| match self.open_archive(archive.path, range) {
                Ok(file) => file,
                Err(error) => {
                    tracing::warn!(error_kind = ?error.kind(), "Failed to open audit archive");
                    None
                }
            })
            .collect();
        Ok(Snapshot { active, archives })
    }

    fn open_archive(&self, path: PathBuf, range: TimeRange) -> io::Result<Option<ArchiveFile>> {
        let file = File::open(&path)?;
        let metadata = file_metadata(&file)?;
        let identity = ArchiveIdentity::read(&file, &metadata);
        let indexed = self
            .archive_index
            .0
            .lock()
            .unwrap()
            .get(&path)
            .copied()
            .filter(|cached| Some(cached.identity) == identity);
        if range.is_bounded() && indexed.is_some_and(|cached| !cached.bounds.overlaps(range)) {
            return Ok(None);
        }
        Ok(Some(ArchiveFile {
            path,
            file: file.take(metadata.len()),
            unindexed: identity.filter(|_| indexed.is_none()),
        }))
    }

    pub fn parse_timestamp(expr: &str) -> Option<DateTime<Utc>> {
        DateTime::parse_from_rfc3339(expr)
            .ok()
            .map(|time| time.to_utc())
            .or_else(|| {
                NaiveDateTime::parse_from_str(expr, "%Y-%m-%dT%H:%M:%S%.f")
                    .or_else(|_| NaiveDateTime::parse_from_str(expr, "%Y-%m-%d %H:%M:%S%.f"))
                    .ok()
                    .map(|time| time.and_utc())
            })
            .or_else(|| {
                NaiveDate::parse_from_str(expr, "%Y-%m-%d")
                    .ok()?
                    .and_hms_opt(0, 0, 0)
                    .map(|time| time.and_utc())
            })
    }
}

fn open_optional(path: &Path) -> io::Result<Option<File>> {
    match File::open(path) {
        Ok(file) => Ok(Some(file)),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error),
    }
}

fn file_metadata(file: &File) -> io::Result<Metadata> {
    let metadata = file.metadata()?;
    if !metadata.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "audit log is not a file",
        ));
    }
    Ok(metadata)
}

fn read_entries(
    file: &mut Take<File>,
    range: TimeRange,
    index_timestamps: bool,
    visit: &mut impl FnMut(Value),
) -> io::Result<Option<TimestampBounds>> {
    let mut reader = BufReader::new(file);
    let mut line = Vec::new();
    let mut bounds = index_timestamps.then(TimestampBounds::default);
    while reader.read_until(b'\n', &mut line)? != 0 {
        if let Ok(entry @ Value::Object(_)) = serde_json::from_slice::<Value>(&line) {
            let timestamp = (range.is_bounded() || bounds.is_some())
                .then(|| {
                    entry["@timestamp"]
                        .as_str()
                        .and_then(AuditLog::parse_timestamp)
                })
                .flatten();
            if let Some(time) = timestamp {
                if let Some(bounds) = &mut bounds {
                    bounds.include(time);
                }
            } else {
                // Legacy rows with unrecognized timestamps stay eligible for later scans.
                bounds = None;
            }
            if !range.is_bounded() || timestamp.is_some_and(|time| range.contains(time)) {
                visit(entry);
            }
        }
        line.clear();
    }
    if reader.get_ref().limit() != 0 {
        return Err(io::ErrorKind::UnexpectedEof.into());
    }
    Ok(bounds)
}

#[cfg(all(test, any(windows, unix)))]
mod tests {
    use super::*;
    use std::fs::{self, FileTimes, OpenOptions};

    use xf_config::AuditLogConfig;

    #[test]
    fn audit_archive_skip_uses_verified_timestamps_and_rechecks_changed_files() {
        let dir = tempfile::tempdir().unwrap();
        let log = AuditLog::new(
            dir.path(),
            AuditLogConfig {
                max_bytes: 0,
                retention_days: 0,
                backup_count: 0,
            },
        );
        let archive = dir.path().join("audit.log.2025-01-01.1");
        let unrecognized = dir.path().join("audit.log.2025-01-01.2");
        let older = "{\"@timestamp\":\"2026-04-02T01:00:00+02:00\"}\n";
        let newer = "{\"@timestamp\":\"2026-04-02T03:00:00+02:00\"}\n";
        fs::write(&archive, older).unwrap();
        fs::write(&unrecognized, "{\"@timestamp\":\"legacy format\"}\n").unwrap();

        let range = TimeRange {
            from: AuditLog::parse_timestamp("2026-04-02T00:00:00Z"),
            to: AuditLog::parse_timestamp("2026-04-03T00:00:00Z"),
        };
        assert_eq!(log.open_snapshot(range).unwrap().archives.len(), 2);
        log.visit_in_time_range(range.from, range.to, |_| panic!("unexpected newer entry"))
            .unwrap();
        let snapshot = log.open_snapshot(range).unwrap();
        assert_eq!(snapshot.archives.len(), 1);
        assert_eq!(snapshot.archives[0].path, unrecognized);

        let modification = fs::metadata(&archive).unwrap().modified().unwrap();
        fs::write(&archive, newer).unwrap();
        OpenOptions::new()
            .write(true)
            .open(&archive)
            .unwrap()
            .set_times(FileTimes::new().set_modified(modification))
            .unwrap();

        let mut results = Vec::new();
        log.visit_in_time_range(range.from, range.to, |event| {
            results.push(event);
        })
        .unwrap();
        assert_eq!(
            results,
            [serde_json::json!({"@timestamp":"2026-04-02T03:00:00+02:00"})]
        );
    }
}
