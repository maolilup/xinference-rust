use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use xf_config::ResolvedStatePaths;

use super::{io_err, remove_path_any, unique_nonce, SnapshotError};

const JOURNAL_VERSION: u32 = 1;
const JOURNAL_FILENAME: &str = ".xf-restore-journal.json";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RestorePhase {
    Swapping,
    Committed,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JournalSidecar {
    pub original_path: PathBuf,
    pub parked_path: PathBuf,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JournalEntry {
    pub key: String,
    pub live_path: PathBuf,
    pub stage_path: Option<PathBuf>,
    pub backup_path: PathBuf,
    pub existed_live_before: bool,
    pub existed_in_snapshot: bool,
    pub is_dir: bool,
    pub sidecars: Vec<JournalSidecar>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RestoreJournal {
    pub version: u32,
    pub nonce: String,
    pub phase: RestorePhase,
    pub entries: Vec<JournalEntry>,
}

impl RestoreJournal {
    pub(super) fn new_swapping(nonce: String, entries: Vec<JournalEntry>) -> Self {
        Self {
            version: JOURNAL_VERSION,
            nonce,
            phase: RestorePhase::Swapping,
            entries,
        }
    }
}

pub fn journal_path(expected_paths: &ResolvedStatePaths) -> PathBuf {
    expected_paths.xinference_home.join(JOURNAL_FILENAME)
}

pub(super) fn write_journal_atomic(
    path: &Path,
    journal: &RestoreJournal,
) -> Result<(), SnapshotError> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent).map_err(|e| io_err(parent, e))?;
    let bytes = serde_json::to_vec_pretty(journal)?;
    let nonce = unique_nonce();
    let tmp = parent.join(format!(".{JOURNAL_FILENAME}.tmp-{nonce}"));
    {
        let mut f = File::create(&tmp).map_err(|e| io_err(&tmp, e))?;
        f.write_all(&bytes).map_err(|e| io_err(&tmp, e))?;
        f.sync_all().map_err(|e| io_err(&tmp, e))?;
    }
    if let Err(e) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(io_err(path, e));
    }
    Ok(())
}

pub(super) fn remove_journal_file(path: &Path) -> Result<(), SnapshotError> {
    if path.exists() {
        fs::remove_file(path).map_err(|e| io_err(path, e))?;
    }
    Ok(())
}

/// Recover cleanly from an interrupted `restore_state_snapshot` (e.g., after a process crash
/// or an earlier partial rollback failure).
///
/// - If no restore journal exists, returns `Ok(false)` (nothing to recover).
/// - If a `Swapping` journal exists, undoes partial Phase 3 changes in reverse order, removes any
///   lingering staging copies, and restores parked originals and SQLite sidecars. Any rollback I/O
///   failure is aggregated into `SnapshotError::RollbackFailed` while retaining the journal so the
///   recovery can be retried after resolving the underlying lock/permission error.
/// - If a `Committed` journal exists (crash during Phase 4 backup cleanup), removes lingering
///   backups/sidecars/staging copies and clears the journal.
pub fn recover_interrupted_restore(
    expected_paths: &ResolvedStatePaths,
) -> Result<bool, SnapshotError> {
    let jpath = journal_path(expected_paths);
    if !jpath.exists() {
        return Ok(false);
    }
    let raw = fs::read(&jpath).map_err(|e| io_err(&jpath, e))?;
    let journal: RestoreJournal = serde_json::from_slice(&raw)?;
    if journal.version != JOURNAL_VERSION {
        return Err(SnapshotError::IntegrityCheckFailed(format!(
            "Unsupported restore journal version: {}",
            journal.version
        )));
    }

    let mut errors: Vec<String> = Vec::new();
    match journal.phase {
        RestorePhase::Committed => {
            for entry in &journal.entries {
                if entry.backup_path.exists() {
                    if let Err(e) = remove_path_any(&entry.backup_path) {
                        errors.push(format!(
                            "cleanup committed backup {}: {e}",
                            entry.backup_path.display()
                        ));
                    }
                }
                for sc in &entry.sidecars {
                    if sc.parked_path.exists() {
                        if let Err(e) = remove_path_any(&sc.parked_path) {
                            errors.push(format!(
                                "cleanup committed sidecar {}: {e}",
                                sc.parked_path.display()
                            ));
                        }
                    }
                }
                if let Some(ref stage) = entry.stage_path {
                    if stage.exists() {
                        if let Err(e) = remove_path_any(stage) {
                            errors.push(format!(
                                "cleanup committed stage {}: {e}",
                                stage.display()
                            ));
                        }
                    }
                }
            }
        }
        RestorePhase::Swapping => {
            for entry in journal.entries.iter().rev() {
                if entry.backup_path.exists() {
                    let mut live_clear = true;
                    if entry.live_path.exists() {
                        if let Err(e) = remove_path_any(&entry.live_path) {
                            errors.push(format!(
                                "remove partially restored {}: {e}",
                                entry.live_path.display()
                            ));
                            live_clear = false;
                        }
                    }
                    if live_clear {
                        if let Err(e) = fs::rename(&entry.backup_path, &entry.live_path) {
                            errors.push(format!(
                                "restore original {} from {}: {e}",
                                entry.live_path.display(),
                                entry.backup_path.display()
                            ));
                        }
                    }
                } else if !entry.existed_live_before && entry.live_path.exists() {
                    if let Err(e) = remove_path_any(&entry.live_path) {
                        errors.push(format!(
                            "remove newly added {} during crash rollback: {e}",
                            entry.live_path.display()
                        ));
                    }
                }

                for sc in entry.sidecars.iter().rev() {
                    if sc.parked_path.exists() {
                        if let Err(e) = fs::rename(&sc.parked_path, &sc.original_path) {
                            errors.push(format!(
                                "restore sidecar {} from {}: {e}",
                                sc.original_path.display(),
                                sc.parked_path.display()
                            ));
                        }
                    }
                }

                if let Some(ref stage) = entry.stage_path {
                    if stage.exists() {
                        if let Err(e) = remove_path_any(stage) {
                            errors.push(format!(
                                "cleanup stage {} during crash recovery: {e}",
                                stage.display()
                            ));
                        }
                    }
                }
            }
        }
    }

    if !errors.is_empty() {
        return Err(SnapshotError::RollbackFailed {
            cause: "interrupted restore crash recovery".to_string(),
            rollback_error: errors.join("; "),
        });
    }

    remove_journal_file(&jpath)?;
    Ok(true)
}
