use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use rusqlite::backup::Backup;
use rusqlite::{Connection, OpenFlags};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;
use xf_config::{
    normalize_path_for_containment, ResolvedStatePaths, StatePathKind, StatePathSpec,
};

mod restore_journal;
mod restore_lock;
pub use restore_journal::{journal_path as restore_journal_path, recover_interrupted_restore};
pub use restore_lock::{restore_lock_path, ExclusiveFileLock};
use restore_journal::{
    cleanup_committed_artifacts, journal_path, recover_interrupted_restore_locked,
    remove_journal_file, write_journal_atomic, JournalEntry, JournalSidecar, RestoreJournal,
    RestorePhase,
};
use restore_lock::acquire_restore_lock;

static NONCE_SEQ: AtomicU64 = AtomicU64::new(0);

const LEGACY_STATE_VERSION: u32 = 2;
const STATE_VERSION: u32 = 3;
const SQLITE_SIDECAR_SUFFIXES: &[&str] = &["-wal", "-shm", "-journal"];

#[derive(Debug, Error)]
pub enum SnapshotError {
    #[error("I/O error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("SQLite error: {0}")]
    Sqlite(#[from] rusqlite::Error),
    #[error("SQLite WAL checkpoint incomplete for {path}: busy={busy}, log={log}, checkpointed={checkpointed}")]
    SqliteCheckpointBusy {
        path: PathBuf,
        busy: i64,
        log: i64,
        checkpointed: i64,
    },
    #[error("SQLite integrity check failed for {path}: {detail}")]
    SqliteIntegrityFailed { path: PathBuf, detail: String },
    #[error("target path mismatch: {0}")]
    TargetPathMismatch(String),
    #[error("snapshot bundle integrity check failed: {0}")]
    IntegrityCheckFailed(String),
    #[error("state snapshot/restore operation already in progress (lock held at {lock_path})")]
    OperationInProgress { lock_path: PathBuf },
    #[error("restore failed ({cause}); rollback also encountered error: {rollback_error}")]
    RollbackFailed {
        cause: String,
        rollback_error: String,
    },
    #[error("restore committed live state, but post-commit cleanup failed ({details}); journal retained at {journal_path}")]
    PostCommitCleanupFailed {
        journal_path: PathBuf,
        pending_paths: Vec<PathBuf>,
        details: String,
    },
    #[error("manifest serialization error: {0}")]
    Json(#[from] serde_json::Error),
}

fn io_err(path: impl Into<PathBuf>, source: std::io::Error) -> SnapshotError {
    SnapshotError::Io {
        path: path.into(),
        source,
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SnapshotFileDigest {
    pub rel_path: String,
    pub size_bytes: u64,
    pub sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SnapshotEntry {
    pub id: String,
    pub key: String,
    pub original_path: PathBuf,
    pub state_kind: StatePathKind,
    pub existed: bool,
    pub files: Vec<SnapshotFileDigest>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StateSnapshotManifest {
    pub version: u32,
    pub xinference_home: PathBuf,
    pub entries: Vec<SnapshotEntry>,
}

/// Run `PRAGMA wal_checkpoint(TRUNCATE)` on an existing SQLite DB and strictly verify the
/// returned `(busy, log, checkpointed)` tuple so busy/unmerged WAL frames are never ignored.
pub fn checkpoint_sqlite_file(db_path: &Path) -> Result<(), SnapshotError> {
    if !db_path.is_file() {
        return Ok(());
    }
    let conn = Connection::open(db_path)?;
    conn.busy_timeout(Duration::from_secs(5))?;
    let (busy, log, checkpointed): (i64, i64, i64) =
        conn.query_row("PRAGMA wal_checkpoint(TRUNCATE);", [], |row| {
            Ok((row.get(0)?, row.get(1)?, row.get(2)?))
        })?;
    if busy != 0 || (log > 0 && checkpointed < log) {
        return Err(SnapshotError::SqliteCheckpointBusy {
            path: db_path.to_path_buf(),
            busy,
            log,
            checkpointed,
        });
    }
    Ok(())
}

/// Verify SQLite `PRAGMA integrity_check` returns `"ok"`.
pub fn verify_sqlite_integrity(db_path: &Path) -> Result<(), SnapshotError> {
    let conn = Connection::open_with_flags(db_path, OpenFlags::SQLITE_OPEN_READ_ONLY)?;
    conn.busy_timeout(Duration::from_secs(5))?;
    let mut stmt = conn.prepare("PRAGMA integrity_check;")?;
    let results: Vec<String> = stmt
        .query_map([], |row| row.get::<_, String>(0))?
        .collect::<Result<_, _>>()?;
    if results.len() == 1 && results[0].eq_ignore_ascii_case("ok") {
        Ok(())
    } else {
        Err(SnapshotError::SqliteIntegrityFailed {
            path: db_path.to_path_buf(),
            detail: results.join("; "),
        })
    }
}

/// Capture a consistent standalone copy of a SQLite database via SQLite's Online Backup API.
/// Captures all committed WAL frames even when WAL is uncheckpointed or uses a non-`.db` filename.
pub fn backup_sqlite_file(src_path: &Path, dst_path: &Path) -> Result<(), SnapshotError> {
    if let Some(parent) = dst_path.parent() {
        fs::create_dir_all(parent).map_err(|e| io_err(parent, e))?;
    }
    if dst_path.exists() {
        fs::remove_file(dst_path).map_err(|e| io_err(dst_path, e))?;
    }
    let src_conn = Connection::open_with_flags(src_path, OpenFlags::SQLITE_OPEN_READ_ONLY)?;
    src_conn.busy_timeout(Duration::from_secs(5))?;
    {
        let mut dst_conn = Connection::open(dst_path)?;
        let backup = Backup::new(&src_conn, &mut dst_conn)?;
        backup.run_to_completion(128, Duration::from_millis(20), None)?;
    }
    verify_sqlite_integrity(dst_path)?;
    Ok(())
}

fn normalized_key_path(path: &Path) -> Result<PathBuf, SnapshotError> {
    normalize_path_for_containment(path)
        .map_err(|msg| SnapshotError::TargetPathMismatch(msg))
}

fn paths_equal(a: &Path, b: &Path) -> bool {
    #[cfg(windows)]
    {
        a.to_string_lossy()
            .eq_ignore_ascii_case(&b.to_string_lossy())
    }
    #[cfg(not(windows))]
    {
        a == b
    }
}

fn path_is_strict_child(cand: &Path, parent: &Path) -> bool {
    if paths_equal(cand, parent) {
        return false;
    }
    #[cfg(windows)]
    {
        let c = cand.to_string_lossy().to_ascii_lowercase();
        let p = parent.to_string_lossy().to_ascii_lowercase();
        let p_trimmed = p.trim_end_matches('\\');
        c.starts_with(&format!("{p_trimmed}\\"))
    }
    #[cfg(not(windows))]
    {
        cand.starts_with(parent)
    }
}

/// Deduplicate typed targets so a directory child (e.g. `model/v2`) is not captured twice when
/// its parent directory (`model`) is also present, while preserving distinct file/SQLite entries.
fn prune_nested_specs(raw: Vec<StatePathSpec>) -> Result<Vec<StatePathSpec>, SnapshotError> {
    let mut normalized: Vec<(StatePathSpec, PathBuf)> = Vec::new();
    for spec in raw {
        let norm = normalized_key_path(&spec.path)?;
        if !normalized.iter().any(|(_, existing)| paths_equal(existing, &norm)) {
            normalized.push((spec, norm));
        }
    }
    let dir_norms: Vec<PathBuf> = normalized
        .iter()
        .filter(|(s, _)| s.kind == StatePathKind::Directory)
        .map(|(_, n)| n.clone())
        .collect();

    Ok(normalized
        .into_iter()
        .filter(|(spec, norm)| {
            if spec.kind != StatePathKind::Directory {
                return true;
            }
            !dir_norms.iter().any(|other| path_is_strict_child(norm, other))
        })
        .map(|(spec, _)| spec)
        .collect())
}

fn state_specs_for_version(
    paths: &ResolvedStatePaths,
    version: u32,
) -> Result<Vec<StatePathSpec>, SnapshotError> {
    let specs = match version {
        LEGACY_STATE_VERSION => paths.legacy_snapshot_specs(),
        STATE_VERSION => paths.snapshot_specs(),
        _ => return Err(SnapshotError::IntegrityCheckFailed(format!(
            "Unsupported state format version: {version}"
        ))),
    };
    prune_nested_specs(specs)
}

fn hash_file(path: &Path) -> Result<(u64, String), SnapshotError> {
    let data = fs::read(path).map_err(|e| io_err(path, e))?;
    let mut hasher = Sha256::new();
    hasher.update(&data);
    Ok((data.len() as u64, hex::encode(hasher.finalize())))
}

fn collect_dir_digests(root: &Path) -> Result<Vec<SnapshotFileDigest>, SnapshotError> {
    let mut out = BTreeMap::new();
    collect_dir_digests_inner(root, root, &mut out)?;
    Ok(out.into_values().collect())
}

fn collect_dir_digests_inner(
    root: &Path,
    cur: &Path,
    out: &mut BTreeMap<String, SnapshotFileDigest>,
) -> Result<(), SnapshotError> {
    for entry in fs::read_dir(cur).map_err(|e| io_err(cur, e))? {
        let entry = entry.map_err(|e| io_err(cur, e))?;
        let p = entry.path();
        if p.is_dir() {
            collect_dir_digests_inner(root, &p, out)?;
        } else {
            let rel = p
                .strip_prefix(root)
                .unwrap_or(&p)
                .to_string_lossy()
                .replace('\\', "/");
            let (size_bytes, sha256) = hash_file(&p)?;
            out.insert(
                rel.clone(),
                SnapshotFileDigest {
                    rel_path: rel,
                    size_bytes,
                    sha256,
                },
            );
        }
    }
    Ok(())
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> Result<(), SnapshotError> {
    fs::create_dir_all(dst).map_err(|e| io_err(dst, e))?;
    for entry in fs::read_dir(src).map_err(|e| io_err(src, e))? {
        let entry = entry.map_err(|e| io_err(src, e))?;
        let src_path = entry.path();
        let dst_path = dst.join(entry.file_name());
        if src_path.is_dir() {
            copy_dir_recursive(&src_path, &dst_path)?;
        } else {
            fs::copy(&src_path, &dst_path).map_err(|e| io_err(&dst_path, e))?;
        }
    }
    Ok(())
}

fn sqlite_sidecar_paths(db_path: &Path) -> Vec<PathBuf> {
    let base = db_path.as_os_str().to_string_lossy();
    SQLITE_SIDECAR_SUFFIXES
        .iter()
        .map(|suffix| PathBuf::from(format!("{base}{suffix}")))
        .collect()
}

fn write_atomic_bytes(path: &Path, bytes: &[u8]) -> Result<(), SnapshotError> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent).map_err(|e| io_err(parent, e))?;
    let nonce = unique_nonce();
    let file_name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "file".to_string());
    let tmp = parent.join(format!(".{file_name}.tmp-{nonce}"));
    {
        let mut f = File::create(&tmp).map_err(|e| io_err(&tmp, e))?;
        f.write_all(bytes).map_err(|e| io_err(&tmp, e))?;
        f.sync_all().map_err(|e| io_err(&tmp, e))?;
    }
    if let Err(e) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(io_err(path, e));
    }
    Ok(())
}

fn unique_nonce() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let pid = std::process::id();
    let seq = NONCE_SEQ.fetch_add(1, Ordering::Relaxed);
    format!("{pid}-{nanos}-{seq}")
}

/// Capture a consistent, integrity-verified full-state snapshot strictly from typed
/// runtime-resolved `ResolvedStatePaths::snapshot_specs()`.
pub fn capture_state_snapshot(
    paths: &ResolvedStatePaths,
    snapshot_dir: &Path,
) -> Result<StateSnapshotManifest, SnapshotError> {
    let _lock = acquire_restore_lock(paths)?;
    let jpath = journal_path(paths);
    if jpath.exists() {
        return Err(SnapshotError::IntegrityCheckFailed(format!(
            "Cannot capture snapshot while restore journal exists at {}; run recover_interrupted_restore first",
            jpath.display()
        )));
    }

    let items_dir = snapshot_dir.join("items");
    fs::create_dir_all(&items_dir).map_err(|e| io_err(&items_dir, e))?;

    let specs = state_specs_for_version(paths, STATE_VERSION)?;
    let mut entries = Vec::with_capacity(specs.len());

    for (idx, spec) in specs.into_iter().enumerate() {
        let id = format!("item_{idx:02}");
        let dst = items_dir.join(&id);
        let (existed, files) = match spec.kind {
            StatePathKind::SqliteDb => {
                if spec.path.is_file() {
                    backup_sqlite_file(&spec.path, &dst)?;
                    let (size_bytes, sha256) = hash_file(&dst)?;
                    (
                        true,
                        vec![SnapshotFileDigest {
                            rel_path: String::new(),
                            size_bytes,
                            sha256,
                        }],
                    )
                } else {
                    (false, Vec::new())
                }
            }
            StatePathKind::File => {
                if spec.path.is_file() {
                    fs::copy(&spec.path, &dst).map_err(|e| io_err(&dst, e))?;
                    let (size_bytes, sha256) = hash_file(&dst)?;
                    (
                        true,
                        vec![SnapshotFileDigest {
                            rel_path: String::new(),
                            size_bytes,
                            sha256,
                        }],
                    )
                } else {
                    (false, Vec::new())
                }
            }
            StatePathKind::Directory => {
                if spec.path.is_dir() {
                    copy_dir_recursive(&spec.path, &dst)?;
                    let digests = collect_dir_digests(&dst)?;
                    (true, digests)
                } else {
                    (false, Vec::new())
                }
            }
        };

        entries.push(SnapshotEntry {
            id,
            key: spec.key,
            original_path: spec.path,
            state_kind: spec.kind,
            existed,
            files,
        });
    }

    let manifest = StateSnapshotManifest {
        version: STATE_VERSION,
        xinference_home: paths.xinference_home.clone(),
        entries,
    };
    let manifest_bytes = serde_json::to_vec_pretty(&manifest)?;
    write_atomic_bytes(&snapshot_dir.join("manifest.json"), &manifest_bytes)?;
    Ok(manifest)
}

/// Validate target path alignment against current `expected_paths` and verify the integrity
/// (existence, byte sizes, SHA-256 checksums, SQLite integrity_check) of the entire snapshot bundle
/// WITHOUT modifying any live target.
pub fn verify_state_snapshot(
    snapshot_dir: &Path,
    expected_paths: &ResolvedStatePaths,
) -> Result<StateSnapshotManifest, SnapshotError> {
    let manifest_path = snapshot_dir.join("manifest.json");
    let manifest_raw = fs::read(&manifest_path).map_err(|e| io_err(&manifest_path, e))?;
    let manifest: StateSnapshotManifest = serde_json::from_slice(&manifest_raw)?;
    let expected_specs = state_specs_for_version(expected_paths, manifest.version)?;
    if !paths_equal(
        &normalized_key_path(&manifest.xinference_home)?,
        &normalized_key_path(&expected_paths.xinference_home)?,
    ) {
        return Err(SnapshotError::TargetPathMismatch("Snapshot home does not match runtime config".into()));
    }

    if manifest.entries.len() != expected_specs.len() {
        return Err(SnapshotError::TargetPathMismatch(format!(
            "Manifest entry count ({}) does not match current runtime config ({})",
            manifest.entries.len(),
            expected_specs.len()
        )));
    }

    let items_dir = snapshot_dir.join("items");
    let mut seen_keys = BTreeSet::new();
    for (idx, entry) in manifest.entries.iter().enumerate() {
        if !seen_keys.insert(entry.key.as_str()) || entry.id != format!("item_{idx:02}") {
            return Err(SnapshotError::IntegrityCheckFailed(format!(
                "Duplicate state key or invalid snapshot item ID for `{}`", entry.key
            )));
        }
        let Some(expected) = expected_specs.iter().find(|s| s.key == entry.key) else {
            return Err(SnapshotError::TargetPathMismatch(format!(
                "Manifest contains unknown state key `{}`",
                entry.key
            )));
        };
        if expected.kind != entry.state_kind {
            return Err(SnapshotError::TargetPathMismatch(format!(
                "State kind mismatch for `{}`: manifest={:?}, runtime={:?}",
                entry.key, entry.state_kind, expected.kind
            )));
        }
        let manifest_norm = normalized_key_path(&entry.original_path)?;
        let expected_norm = normalized_key_path(&expected.path)?;
        if !paths_equal(&manifest_norm, &expected_norm) {
            return Err(SnapshotError::TargetPathMismatch(format!(
                "Target path mismatch for `{}`: manifest={}, runtime={}",
                entry.key,
                entry.original_path.display(),
                expected.path.display()
            )));
        }

        if !entry.existed {
            continue;
        }
        let src = items_dir.join(&entry.id);
        match entry.state_kind {
            StatePathKind::SqliteDb | StatePathKind::File => {
                if !src.is_file() {
                    return Err(SnapshotError::IntegrityCheckFailed(format!(
                        "Missing snapshot file for `{}` at {}",
                        entry.key,
                        src.display()
                    )));
                }
                if entry.files.len() != 1 {
                    return Err(SnapshotError::IntegrityCheckFailed(format!(
                        "Invalid digest list for `{}`",
                        entry.key
                    )));
                }
                let expected_digest = &entry.files[0];
                let (actual_size, actual_sha) = hash_file(&src)?;
                if actual_size != expected_digest.size_bytes || actual_sha != expected_digest.sha256
                {
                    return Err(SnapshotError::IntegrityCheckFailed(format!(
                        "Checksum mismatch for `{}` (expected {} bytes {}, got {} bytes {})",
                        entry.key,
                        expected_digest.size_bytes,
                        expected_digest.sha256,
                        actual_size,
                        actual_sha
                    )));
                }
                if entry.state_kind == StatePathKind::SqliteDb {
                    verify_sqlite_integrity(&src)?;
                }
            }
            StatePathKind::Directory => {
                if !src.is_dir() {
                    return Err(SnapshotError::IntegrityCheckFailed(format!(
                        "Missing snapshot directory for `{}` at {}",
                        entry.key,
                        src.display()
                    )));
                }
                let actual_digests = collect_dir_digests(&src)?;
                if actual_digests != entry.files {
                    return Err(SnapshotError::IntegrityCheckFailed(format!(
                        "Directory content or checksum mismatch for `{}`",
                        entry.key
                    )));
                }
            }
        }
    }

    Ok(manifest)
}

struct AppliedSwap {
    live_path: PathBuf,
    backup_path: Option<PathBuf>,
    placed_new: bool,
    moved_sidecars: Vec<(PathBuf, PathBuf)>,
}

fn sibling_temp_path(target: &Path, tag: &str, nonce: &str) -> PathBuf {
    let parent = target.parent().unwrap_or_else(|| Path::new("."));
    let name = target
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "item".to_string());
    parent.join(format!(".{name}.{tag}-{nonce}"))
}

fn remove_path_any(path: &Path) -> Result<(), SnapshotError> {
    if !path.exists() {
        return Ok(());
    }
    if path.is_dir() {
        fs::remove_dir_all(path).map_err(|e| io_err(path, e))
    } else {
        fs::remove_file(path).map_err(|e| io_err(path, e))
    }
}

fn rollback_swaps(swaps: Vec<AppliedSwap>) -> Result<(), String> {
    let mut errors = Vec::new();
    for swap in swaps.into_iter().rev() {
        let mut main_cleared = true;
        if swap.placed_new && swap.live_path.exists() {
            if let Err(e) = remove_path_any(&swap.live_path) {
                errors.push(format!("remove newly placed {}: {e}", swap.live_path.display()));
                main_cleared = false;
            }
        }
        if main_cleared {
            if let Some(backup) = swap.backup_path {
                if backup.exists() {
                    if let Err(e) = fs::rename(&backup, &swap.live_path) {
                        errors.push(format!(
                            "restore original {} from {}: {e}",
                            swap.live_path.display(),
                            backup.display()
                        ));
                    }
                }
            }
        }
        for (orig_sidecar, parked_sidecar) in swap.moved_sidecars.into_iter().rev() {
            if parked_sidecar.exists() {
                if let Err(e) = fs::rename(&parked_sidecar, &orig_sidecar) {
                    errors.push(format!(
                        "restore sidecar {} from {}: {e}",
                        orig_sidecar.display(),
                        parked_sidecar.display()
                    ));
                }
            }
        }
    }
    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors.join("; "))
    }
}

#[allow(dead_code)]
pub(super) enum Phase3Event<'a> {
    AfterSidecarMoved {
        key: &'a str,
        sidecar: &'a Path,
        parked: &'a Path,
    },
    AfterEntrySwapped {
        key: &'a str,
    },
    AfterCommittedJournalWritten {
        journal_path: &'a Path,
    },
}

/// Transactional 4-phase restore protected by `.xf-restore.lock`:
/// 0. Validate & recover any previously interrupted restore recorded in `.xf-restore-journal.json`.
/// 1. Validate target paths against current runtime `expected_paths` & verify whole-bundle integrity.
/// 2. Stage all replacement copies beside their targets before touching live state.
/// 3. Persist crash-recovery journal, then park existing live targets and SQLite sidecars (never
///    ignoring sidecar or current-item rollback errors) and swap staged copies into place.
///    Any failure rolls back BOTH the current item's partial moves AND all prior items in reverse order.
/// 4. Mark journal committed, clean up parked backups (retaining `Committed` journal on error), and remove journal.
pub fn restore_state_snapshot(
    snapshot_dir: &Path,
    expected_paths: &ResolvedStatePaths,
) -> Result<StateSnapshotManifest, SnapshotError> {
    restore_state_snapshot_inner(snapshot_dir, expected_paths, |_| {})
}

#[cfg(test)]
pub(super) fn restore_state_snapshot_with_hook<F>(
    snapshot_dir: &Path,
    expected_paths: &ResolvedStatePaths,
    on_event: F,
) -> Result<StateSnapshotManifest, SnapshotError>
where
    F: FnMut(&Phase3Event<'_>),
{
    restore_state_snapshot_inner(snapshot_dir, expected_paths, on_event)
}

fn restore_state_snapshot_inner<F>(
    snapshot_dir: &Path,
    expected_paths: &ResolvedStatePaths,
    mut on_event: F,
) -> Result<StateSnapshotManifest, SnapshotError>
where
    F: FnMut(&Phase3Event<'_>),
{
    let _lock = acquire_restore_lock(expected_paths)?;

    // Phase 0: Undo any half-finished restore left behind by a prior crash after validating
    // journal ownership against current `expected_paths`.
    let _ = recover_interrupted_restore_locked(expected_paths)?;

    // Phase 1: Full target + bundle verification (zero live mutations)
    let manifest = verify_state_snapshot(snapshot_dir, expected_paths)?;
    let items_dir = snapshot_dir.join("items");
    let nonce = unique_nonce();

    // Phase 2: Stage all replacement copies into sibling paths (zero live mutations)
    let mut staged_paths: Vec<Option<PathBuf>> = Vec::with_capacity(manifest.entries.len());
    for (idx, entry) in manifest.entries.iter().enumerate() {
        if !entry.existed {
            staged_paths.push(None);
            continue;
        }
        let src = items_dir.join(&entry.id);
        if let Some(parent) = entry.original_path.parent() {
            fs::create_dir_all(parent).map_err(|e| io_err(parent, e))?;
        }
        let stage = sibling_temp_path(&entry.original_path, &format!("xf-stage-{idx}"), &nonce);
        let stage_res = match entry.state_kind {
            StatePathKind::SqliteDb | StatePathKind::File => {
                fs::copy(&src, &stage).map(|_| ()).map_err(|e| io_err(&stage, e))
            }
            StatePathKind::Directory => copy_dir_recursive(&src, &stage),
        };
        if let Err(err) = stage_res {
            for s in staged_paths.into_iter().flatten() {
                let _ = remove_path_any(&s);
            }
            let _ = remove_path_any(&stage);
            return Err(err);
        }
        staged_paths.push(Some(stage));
    }

    // Build deterministic Phase 3 journal BEFORE any live path is touched so abrupt process
    // exit at any line of Phase 3/4 remains cleanly recoverable.
    let jpath = journal_path(expected_paths);
    let mut journal_entries: Vec<JournalEntry> = Vec::with_capacity(manifest.entries.len());
    for (idx, entry) in manifest.entries.iter().enumerate() {
        let orig = &entry.original_path;
        let sidecars = if entry.state_kind == StatePathKind::SqliteDb {
            sqlite_sidecar_paths(orig)
                .into_iter()
                .enumerate()
                .map(|(s_idx, sc)| JournalSidecar {
                    parked_path: sibling_temp_path(&sc, &format!("xf-orig-sc-{idx}-{s_idx}"), &nonce),
                    original_path: sc,
                })
                .collect()
        } else {
            Vec::new()
        };
        journal_entries.push(JournalEntry {
            key: entry.key.clone(),
            live_path: orig.clone(),
            stage_path: staged_paths[idx].clone(),
            backup_path: sibling_temp_path(orig, &format!("xf-orig-{idx}"), &nonce),
            existed_live_before: orig.exists(),
            existed_in_snapshot: entry.existed,
            state_kind: entry.state_kind,
            sidecars,
        });
    }
    let mut journal = RestoreJournal::new_swapping(
        manifest.version,
        nonce.clone(),
        expected_paths.xinference_home.clone(),
        journal_entries,
    );
    if let Err(err) = write_journal_atomic(&jpath, &journal) {
        for s in staged_paths.into_iter().flatten() {
            let _ = remove_path_any(&s);
        }
        return Err(err);
    }

    // Phase 3: Park live targets + SQLite sidecars and swap staged replacements into place
    let mut applied: Vec<AppliedSwap> = Vec::with_capacity(manifest.entries.len());
    let mut swap_error: Option<SnapshotError> = None;

    for (idx, entry) in manifest.entries.iter().enumerate() {
        let orig = &entry.original_path;
        let jentry = &journal.entries[idx];
        let mut moved_sidecars: Vec<(PathBuf, PathBuf)> = Vec::new();

        for sc in &jentry.sidecars {
            if sc.original_path.exists() {
                if let Err(e) = fs::rename(&sc.original_path, &sc.parked_path) {
                    swap_error = Some(io_err(&sc.original_path, e));
                    break;
                }
                moved_sidecars.push((sc.original_path.clone(), sc.parked_path.clone()));
                on_event(&Phase3Event::AfterSidecarMoved {
                    key: &entry.key,
                    sidecar: &sc.original_path,
                    parked: &sc.parked_path,
                });
            }
        }
        if swap_error.is_some() {
            if !moved_sidecars.is_empty() {
                applied.push(AppliedSwap {
                    live_path: orig.clone(),
                    backup_path: None,
                    placed_new: false,
                    moved_sidecars,
                });
            }
            break;
        }

        let backup_path = if orig.exists() {
            let backup = &jentry.backup_path;
            if let Err(e) = fs::rename(orig, backup) {
                if !moved_sidecars.is_empty() {
                    applied.push(AppliedSwap {
                        live_path: orig.clone(),
                        backup_path: None,
                        placed_new: false,
                        moved_sidecars,
                    });
                }
                swap_error = Some(io_err(orig, e));
                break;
            }
            Some(backup.clone())
        } else {
            None
        };

        let placed_new = if let Some(ref stage) = staged_paths[idx] {
            if let Err(e) = fs::rename(stage, orig) {
                applied.push(AppliedSwap {
                    live_path: orig.clone(),
                    backup_path,
                    placed_new: false,
                    moved_sidecars,
                });
                swap_error = Some(io_err(orig, e));
                break;
            }
            true
        } else {
            false
        };

        applied.push(AppliedSwap {
            live_path: orig.clone(),
            backup_path,
            placed_new,
            moved_sidecars,
        });
        on_event(&Phase3Event::AfterEntrySwapped { key: &entry.key });
    }

    if let Some(err) = swap_error {
        let rollback_res = rollback_swaps(applied);
        for s in staged_paths.into_iter().flatten() {
            let _ = remove_path_any(&s);
        }
        if let Err(rb_err) = rollback_res {
            // Retain `.xf-restore-journal.json` so an operator / next startup can complete
            // recovery once the external file lock or permission error is cleared.
            return Err(SnapshotError::RollbackFailed {
                cause: err.to_string(),
                rollback_error: rb_err,
            });
        }
        remove_journal_file(&jpath)?;
        return Err(err);
    }

    journal.phase = RestorePhase::Committed;
    write_journal_atomic(&jpath, &journal)?;
    on_event(&Phase3Event::AfterCommittedJournalWritten {
        journal_path: &jpath,
    });

    // Phase 4: Commit succeeded — clean up parked backups/sidecars/stages and retain journal if
    // any deletion fails so an operator can retry cleanup via `recover_interrupted_restore`.
    cleanup_committed_artifacts(&journal, &jpath)?;

    Ok(manifest)
}

#[cfg(test)]
mod tests;
