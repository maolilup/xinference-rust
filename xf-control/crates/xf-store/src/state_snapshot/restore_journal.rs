use std::collections::BTreeSet;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use xf_config::{ResolvedStatePaths, StatePathKind};

use super::restore_lock::acquire_restore_lock;
use super::{
    io_err, normalized_key_path, paths_equal, prune_nested_specs, remove_path_any,
    sibling_temp_path, sqlite_sidecar_paths, unique_nonce, SnapshotError,
};

const JOURNAL_VERSION: u32 = 2;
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
    pub state_kind: StatePathKind,
    pub sidecars: Vec<JournalSidecar>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RestoreJournal {
    pub version: u32,
    pub nonce: String,
    pub xinference_home: PathBuf,
    pub phase: RestorePhase,
    pub entries: Vec<JournalEntry>,
}

impl RestoreJournal {
    pub(super) fn new_swapping(
        nonce: String,
        xinference_home: PathBuf,
        entries: Vec<JournalEntry>,
    ) -> Self {
        Self {
            version: JOURNAL_VERSION,
            nonce,
            xinference_home,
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

fn assert_normalized_paths_equal(
    label: &str,
    actual: &Path,
    expected: &Path,
) -> Result<(), SnapshotError> {
    let actual_norm = normalized_key_path(actual)?;
    let expected_norm = normalized_key_path(expected)?;
    if !paths_equal(&actual_norm, &expected_norm) {
        return Err(SnapshotError::TargetPathMismatch(format!(
            "Restore journal {label} mismatch: journal={}, runtime={}",
            actual.display(),
            expected.display()
        )));
    }
    Ok(())
}

/// Strictly validate a deserialized restore journal against the CURRENT runtime `expected_paths`
/// BEFORE touching any filesystem target, temp artifact, or journal file.
pub(super) fn validate_journal_against_paths(
    journal: &RestoreJournal,
    expected_paths: &ResolvedStatePaths,
) -> Result<(), SnapshotError> {
    if journal.version != JOURNAL_VERSION {
        return Err(SnapshotError::IntegrityCheckFailed(format!(
            "Unsupported restore journal version: {}",
            journal.version
        )));
    }
    if journal.nonce.is_empty()
        || !journal
            .nonce
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return Err(SnapshotError::IntegrityCheckFailed(format!(
            "Invalid restore journal nonce: `{}`",
            journal.nonce
        )));
    }

    assert_normalized_paths_equal(
        "xinference_home",
        &journal.xinference_home,
        &expected_paths.xinference_home,
    )?;

    let expected_specs = prune_nested_specs(expected_paths.snapshot_specs())?;
    if journal.entries.len() != expected_specs.len() {
        return Err(SnapshotError::TargetPathMismatch(format!(
            "Restore journal entry count ({}) does not match current runtime config ({})",
            journal.entries.len(),
            expected_specs.len()
        )));
    }

    let mut seen_keys = BTreeSet::new();
    for (idx, entry) in journal.entries.iter().enumerate() {
        if !seen_keys.insert(entry.key.as_str()) {
            return Err(SnapshotError::TargetPathMismatch(format!(
                "Restore journal contains duplicate state key `{}`",
                entry.key
            )));
        }

        let Some(expected) = expected_specs.iter().find(|s| s.key == entry.key) else {
            return Err(SnapshotError::TargetPathMismatch(format!(
                "Restore journal contains unknown state key `{}`",
                entry.key
            )));
        };

        if entry.state_kind != expected.kind {
            return Err(SnapshotError::TargetPathMismatch(format!(
                "Restore journal state kind mismatch for `{}`: journal={:?}, runtime={:?}",
                entry.key, entry.state_kind, expected.kind
            )));
        }

        assert_normalized_paths_equal(
            &format!("live_path for `{}`", entry.key),
            &entry.live_path,
            &expected.path,
        )?;

        let expected_backup =
            sibling_temp_path(&expected.path, &format!("xf-orig-{idx}"), &journal.nonce);
        assert_normalized_paths_equal(
            &format!("backup_path for `{}`", entry.key),
            &entry.backup_path,
            &expected_backup,
        )?;

        if entry.existed_in_snapshot {
            let Some(ref actual_stage) = entry.stage_path else {
                return Err(SnapshotError::TargetPathMismatch(format!(
                    "Restore journal missing stage_path for `{}`",
                    entry.key
                )));
            };
            let expected_stage =
                sibling_temp_path(&expected.path, &format!("xf-stage-{idx}"), &journal.nonce);
            assert_normalized_paths_equal(
                &format!("stage_path for `{}`", entry.key),
                actual_stage,
                &expected_stage,
            )?;
        } else if entry.stage_path.is_some() {
            return Err(SnapshotError::TargetPathMismatch(format!(
                "Restore journal unexpected stage_path for absent snapshot entry `{}`",
                entry.key
            )));
        }

        if expected.kind == StatePathKind::SqliteDb {
            let expected_sidecars = sqlite_sidecar_paths(&expected.path);
            if entry.sidecars.len() != expected_sidecars.len() {
                return Err(SnapshotError::TargetPathMismatch(format!(
                    "Restore journal sidecar count mismatch for `{}`: journal={}, expected={}",
                    entry.key,
                    entry.sidecars.len(),
                    expected_sidecars.len()
                )));
            }
            for (s_idx, (actual_sc, expected_sc)) in
                entry.sidecars.iter().zip(expected_sidecars.iter()).enumerate()
            {
                assert_normalized_paths_equal(
                    &format!("sidecar[{s_idx}].original_path for `{}`", entry.key),
                    &actual_sc.original_path,
                    expected_sc,
                )?;
                let expected_parked = sibling_temp_path(
                    expected_sc,
                    &format!("xf-orig-sc-{idx}-{s_idx}"),
                    &journal.nonce,
                );
                assert_normalized_paths_equal(
                    &format!("sidecar[{s_idx}].parked_path for `{}`", entry.key),
                    &actual_sc.parked_path,
                    &expected_parked,
                )?;
            }
        } else if !entry.sidecars.is_empty() {
            return Err(SnapshotError::TargetPathMismatch(format!(
                "Restore journal has unexpected sidecars for non-SQLite entry `{}`",
                entry.key
            )));
        }
    }

    Ok(())
}

/// Remove parked backups, sidecars, and leftover staging copies after a restore has committed,
/// retaining the `Committed` journal if ANY deletion fails so an operator can retry cleanup later.
pub(super) fn cleanup_committed_artifacts(
    journal: &RestoreJournal,
    jpath: &Path,
) -> Result<(), SnapshotError> {
    let mut pending_paths: Vec<PathBuf> = Vec::new();
    let mut errors: Vec<String> = Vec::new();

    for entry in &journal.entries {
        if entry.backup_path.exists() {
            if let Err(e) = remove_path_any(&entry.backup_path) {
                pending_paths.push(entry.backup_path.clone());
                errors.push(format!(
                    "cleanup committed backup {}: {e}",
                    entry.backup_path.display()
                ));
            }
        }
        for sc in &entry.sidecars {
            if sc.parked_path.exists() {
                if let Err(e) = remove_path_any(&sc.parked_path) {
                    pending_paths.push(sc.parked_path.clone());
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
                    pending_paths.push(stage.clone());
                    errors.push(format!(
                        "cleanup committed stage {}: {e}",
                        stage.display()
                    ));
                }
            }
        }
    }

    if !errors.is_empty() {
        return Err(SnapshotError::PostCommitCleanupFailed {
            journal_path: jpath.to_path_buf(),
            pending_paths,
            details: errors.join("; "),
        });
    }

    remove_journal_file(jpath)?;
    Ok(())
}

/// Recover cleanly from an interrupted `restore_state_snapshot` (e.g., after a process crash
/// or an earlier partial rollback/cleanup failure), holding the exclusive restore lock.
pub fn recover_interrupted_restore(
    expected_paths: &ResolvedStatePaths,
) -> Result<bool, SnapshotError> {
    let _lock = acquire_restore_lock(expected_paths)?;
    recover_interrupted_restore_locked(expected_paths)
}

/// Inner journal recovery assuming the caller already holds `acquire_restore_lock(expected_paths)`.
pub(super) fn recover_interrupted_restore_locked(
    expected_paths: &ResolvedStatePaths,
) -> Result<bool, SnapshotError> {
    let jpath = journal_path(expected_paths);
    if !jpath.exists() {
        return Ok(false);
    }
    let raw = fs::read(&jpath).map_err(|e| io_err(&jpath, e))?;
    let journal: RestoreJournal = serde_json::from_slice(&raw)?;

    // Validate ownership & temp-path alignment against CURRENT config BEFORE any file mutation.
    validate_journal_against_paths(&journal, expected_paths)?;

    match journal.phase {
        RestorePhase::Committed => {
            cleanup_committed_artifacts(&journal, &jpath)?;
            Ok(true)
        }
        RestorePhase::Swapping => {
            let mut errors: Vec<String> = Vec::new();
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

            if !errors.is_empty() {
                return Err(SnapshotError::RollbackFailed {
                    cause: "interrupted restore crash recovery".to_string(),
                    rollback_error: errors.join("; "),
                });
            }

            remove_journal_file(&jpath)?;
            Ok(true)
        }
    }
}
