use std::collections::HashSet;
use std::fs::{self, File, OpenOptions, TryLockError};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use xf_config::ResolvedStatePaths;

use super::{io_err, normalized_key_path, SnapshotError};

pub const RESTORE_LOCK_FILENAME: &str = ".xf-restore.lock";

static ACTIVE_LOCKS: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();

fn active_locks() -> &'static Mutex<HashSet<String>> {
    ACTIVE_LOCKS.get_or_init(|| Mutex::new(HashSet::new()))
}

fn lock_norm_key(lock_path: &Path) -> Result<String, SnapshotError> {
    let norm = normalized_key_path(lock_path)?;
    #[cfg(windows)]
    {
        Ok(norm.to_string_lossy().to_ascii_lowercase())
    }
    #[cfg(not(windows))]
    {
        Ok(norm.to_string_lossy().into_owned())
    }
}

fn release_active_key(norm_key: &str) {
    let mut guard = active_locks().lock().unwrap_or_else(|e| e.into_inner());
    guard.remove(norm_key);
}

/// Non-blocking exclusive file lock coordinating across BOTH threads in the same process
/// (`ACTIVE_LOCKS`) and separate OS processes (`std::fs::File::try_lock()`).
///
/// The underlying lock file is intentionally NOT unlinked on drop to avoid cross-process
/// unlink races and Windows sharing violations.
#[derive(Debug)]
pub struct ExclusiveFileLock {
    file: File,
    norm_key: String,
    lock_path: PathBuf,
}

impl ExclusiveFileLock {
    pub fn try_acquire(lock_path: &Path) -> Result<Self, SnapshotError> {
        if let Some(parent) = lock_path.parent() {
            fs::create_dir_all(parent).map_err(|e| io_err(parent, e))?;
        }
        let norm_key = lock_norm_key(lock_path)?;

        {
            let mut guard = active_locks().lock().unwrap_or_else(|e| e.into_inner());
            if !guard.insert(norm_key.clone()) {
                return Err(SnapshotError::OperationInProgress {
                    lock_path: lock_path.to_path_buf(),
                });
            }
        }

        let file = match OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .open(lock_path)
        {
            Ok(f) => f,
            Err(e) => {
                release_active_key(&norm_key);
                return Err(io_err(lock_path, e));
            }
        };

        match file.try_lock() {
            Ok(()) => Ok(Self {
                file,
                norm_key,
                lock_path: lock_path.to_path_buf(),
            }),
            Err(TryLockError::WouldBlock) => {
                release_active_key(&norm_key);
                Err(SnapshotError::OperationInProgress {
                    lock_path: lock_path.to_path_buf(),
                })
            }
            Err(TryLockError::Error(e)) => {
                release_active_key(&norm_key);
                Err(io_err(lock_path, e))
            }
        }
    }

    pub fn lock_path(&self) -> &Path {
        &self.lock_path
    }
}

impl Drop for ExclusiveFileLock {
    fn drop(&mut self) {
        let _ = self.file.unlock();
        release_active_key(&self.norm_key);
    }
}

pub fn restore_lock_path(expected_paths: &ResolvedStatePaths) -> PathBuf {
    expected_paths.xinference_home.join(RESTORE_LOCK_FILENAME)
}

pub fn acquire_restore_lock(
    expected_paths: &ResolvedStatePaths,
) -> Result<ExclusiveFileLock, SnapshotError> {
    ExclusiveFileLock::try_acquire(&restore_lock_path(expected_paths))
}
