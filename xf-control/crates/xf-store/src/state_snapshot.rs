use std::fs;
use std::path::{Path, PathBuf};

use rusqlite::Connection;
use serde::{Deserialize, Serialize};
use thiserror::Error;
use xf_config::ResolvedStatePaths;

#[derive(Debug, Error)]
pub enum SnapshotError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("SQLite checkpoint error: {0}")]
    Sqlite(#[from] rusqlite::Error),
    #[error("manifest serialization error: {0}")]
    Json(#[from] serde_json::Error),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SnapshotEntry {
    pub id: String,
    pub original_path: PathBuf,
    pub kind: String,
    pub existed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StateSnapshotManifest {
    pub xinference_home: PathBuf,
    pub entries: Vec<SnapshotEntry>,
}

/// Run `PRAGMA wal_checkpoint(TRUNCATE)` on an existing SQLite DB so its main file is self-contained.
pub fn checkpoint_sqlite_file(db_path: &Path) -> Result<(), SnapshotError> {
    if !db_path.is_file() {
        return Ok(());
    }
    let conn = Connection::open(db_path)?;
    conn.execute_batch("PRAGMA busy_timeout=5000; PRAGMA wal_checkpoint(TRUNCATE);")?;
    Ok(())
}

/// Deduplicate paths so a subdirectory (e.g. `model/v2`) is not copied separately when its
/// parent directory (`model`) is also present in the manifest.
fn prune_nested_paths(raw: Vec<PathBuf>) -> Vec<PathBuf> {
    let mut unique: Vec<PathBuf> = Vec::new();
    for p in raw {
        if !unique.contains(&p) {
            unique.push(p);
        }
    }
    unique
        .iter()
        .filter(|cand| {
            !unique
                .iter()
                .any(|other| other != *cand && cand.starts_with(other))
        })
        .cloned()
        .collect()
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> Result<(), std::io::Error> {
    fs::create_dir_all(dst)?;
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let src_path = entry.path();
        let dst_path = dst.join(entry.file_name());
        if src_path.is_dir() {
            copy_dir_recursive(&src_path, &dst_path)?;
        } else {
            fs::copy(&src_path, &dst_path)?;
        }
    }
    Ok(())
}

fn remove_sqlite_sidecars(db_path: &Path) {
    let base = db_path.as_os_str().to_string_lossy();
    for suffix in ["-wal", "-shm"] {
        let sidecar = PathBuf::from(format!("{base}{suffix}"));
        if sidecar.exists() {
            let _ = fs::remove_file(&sidecar);
        }
    }
}

/// Capture a consistent full-state snapshot strictly from runtime-resolved `ResolvedStatePaths`.
pub fn capture_state_snapshot(
    paths: &ResolvedStatePaths,
    snapshot_dir: &Path,
) -> Result<StateSnapshotManifest, SnapshotError> {
    let items_dir = snapshot_dir.join("items");
    fs::create_dir_all(&items_dir)?;

    let targets = prune_nested_paths(paths.snapshot_manifest());
    let mut entries = Vec::with_capacity(targets.len());

    for (idx, orig) in targets.into_iter().enumerate() {
        let id = format!("item_{idx:02}");
        if orig.extension().and_then(|e| e.to_str()) == Some("db") && orig.is_file() {
            checkpoint_sqlite_file(&orig)?;
        }
        let dst = items_dir.join(&id);
        let (kind, existed) = if orig.is_dir() {
            copy_dir_recursive(&orig, &dst)?;
            ("dir".to_string(), true)
        } else if orig.is_file() {
            fs::copy(&orig, &dst)?;
            ("file".to_string(), true)
        } else {
            ("absent".to_string(), false)
        };
        entries.push(SnapshotEntry {
            id,
            original_path: orig,
            kind,
            existed,
        });
    }

    let manifest = StateSnapshotManifest {
        xinference_home: paths.xinference_home.clone(),
        entries,
    };
    let manifest_bytes = serde_json::to_vec_pretty(&manifest)?;
    fs::write(snapshot_dir.join("manifest.json"), manifest_bytes)?;
    Ok(manifest)
}

/// Restore every tracked path in `manifest.json` back to its pre-cutover state (removing any
/// post-cutover files, directories, and stale SQLite `-wal`/`-shm` sidecars).
pub fn restore_state_snapshot(snapshot_dir: &Path) -> Result<StateSnapshotManifest, SnapshotError> {
    let manifest_raw = fs::read(snapshot_dir.join("manifest.json"))?;
    let manifest: StateSnapshotManifest = serde_json::from_slice(&manifest_raw)?;
    let items_dir = snapshot_dir.join("items");

    for entry in &manifest.entries {
        let orig = &entry.original_path;
        if orig.extension().and_then(|e| e.to_str()) == Some("db") {
            remove_sqlite_sidecars(orig);
        }
        if orig.is_dir() {
            fs::remove_dir_all(orig)?;
        } else if orig.is_file() {
            fs::remove_file(orig)?;
        }

        if !entry.existed {
            continue;
        }
        let src = items_dir.join(&entry.id);
        if let Some(parent) = orig.parent() {
            fs::create_dir_all(parent)?;
        }
        match entry.kind.as_str() {
            "dir" => copy_dir_recursive(&src, orig)?,
            "file" => {
                fs::copy(&src, orig)?;
            }
            _ => {}
        }
    }

    Ok(manifest)
}
