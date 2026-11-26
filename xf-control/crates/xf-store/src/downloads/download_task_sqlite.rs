use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use thiserror::Error;

/// Exact 9-state download status sets aligned 1:1 with `v4.2.0` `download_task_store.py`.
pub const ACTIVE_DOWNLOAD_STATUSES: &[&str] = &["pending", "resuming", "downloading", "pausing"];
pub const RESUMABLE_DOWNLOAD_STATUSES: &[&str] = &["paused", "interrupted", "failed"];
pub const TERMINAL_DOWNLOAD_STATUSES: &[&str] = &["completed", "cancelled"];

const SCHEMA_SQL: &str = r#"
CREATE TABLE IF NOT EXISTS download_tasks (
    cache_uid TEXT PRIMARY KEY,
    model_name TEXT NOT NULL,
    model_type TEXT NOT NULL,
    model_engine TEXT,
    model_version TEXT,
    worker_address TEXT,
    status TEXT NOT NULL,
    progress REAL NOT NULL DEFAULT 0,
    payload TEXT NOT NULL,
    download_files TEXT NOT NULL DEFAULT '[]',
    error TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_download_tasks_status_updated
    ON download_tasks(status, updated_at DESC);
"#;

#[derive(Debug, Error)]
pub enum DownloadTaskError {
    #[error("SQLite error: {0}")]
    Sqlite(#[from] rusqlite::Error),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("Invalid download status: {0}")]
    InvalidStatus(String),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DownloadTaskRecord {
    pub cache_uid: String,
    pub model_name: String,
    pub model_type: String,
    pub model_engine: Option<String>,
    pub model_version: Option<String>,
    pub worker_address: Option<String>,
    pub status: String,
    pub progress: f64,
    pub payload: Value,
    pub download_files: Value,
    pub error: Option<String>,
    pub created_at: f64,
    pub updated_at: f64,
}

#[derive(Debug, Default, Clone)]
pub struct DownloadTaskPatch {
    pub status: Option<String>,
    pub progress: Option<f64>,
    pub payload: Option<Value>,
    pub download_files: Option<Value>,
    pub error: Option<Option<String>>,
    pub worker_address: Option<Option<String>>,
}

pub fn is_valid_download_status(status: &str) -> bool {
    ACTIVE_DOWNLOAD_STATUSES.contains(&status)
        || RESUMABLE_DOWNLOAD_STATUSES.contains(&status)
        || TERMINAL_DOWNLOAD_STATUSES.contains(&status)
}

pub fn is_active_status(status: &str) -> bool {
    ACTIVE_DOWNLOAD_STATUSES.contains(&status)
}

pub fn is_resumable_status(status: &str) -> bool {
    RESUMABLE_DOWNLOAD_STATUSES.contains(&status)
}

pub fn is_terminal_status(status: &str) -> bool {
    TERMINAL_DOWNLOAD_STATUSES.contains(&status)
}

/// SQLite-backed 9-state download task store strictly compatible with `v4.2.0` `download_tasks.db`.
pub struct DownloadTaskStore {
    db_path: PathBuf,
    write_lock: Mutex<()>,
}

impl DownloadTaskStore {
    pub fn open(db_path: impl AsRef<Path>) -> Result<Self, DownloadTaskError> {
        let path = db_path.as_ref().to_path_buf();
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let store = Self {
            db_path: path,
            write_lock: Mutex::new(()),
        };
        let conn = store.connect()?;
        conn.execute_batch(SCHEMA_SQL)?;
        Ok(store)
    }

    pub fn db_path(&self) -> &Path {
        &self.db_path
    }

    fn connect(&self) -> Result<Connection, DownloadTaskError> {
        let conn = Connection::open(&self.db_path)?;
        conn.execute_batch("PRAGMA journal_mode=WAL; PRAGMA busy_timeout=5000;")?;
        Ok(conn)
    }

    pub fn upsert(&self, task: &DownloadTaskRecord) -> Result<(), DownloadTaskError> {
        if !is_valid_download_status(&task.status) {
            return Err(DownloadTaskError::InvalidStatus(task.status.clone()));
        }
        let _guard = self.write_lock.lock().unwrap();
        let conn = self.connect()?;
        let now = now_unix_secs();
        let created_at = if task.created_at > 0.0 {
            task.created_at
        } else {
            now
        };
        let payload_str = serde_json::to_string(&task.payload).unwrap_or_else(|_| "{}".to_string());
        let files_str =
            serde_json::to_string(&task.download_files).unwrap_or_else(|_| "[]".to_string());

        conn.execute(
            r#"INSERT INTO download_tasks (
                   cache_uid, model_name, model_type, model_engine,
                   model_version, worker_address, status, progress,
                   payload, download_files, error, created_at, updated_at
               ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13)
               ON CONFLICT(cache_uid) DO UPDATE SET
                   model_name = excluded.model_name,
                   model_type = excluded.model_type,
                   model_engine = excluded.model_engine,
                   model_version = excluded.model_version,
                   worker_address = excluded.worker_address,
                   status = excluded.status,
                   progress = excluded.progress,
                   payload = excluded.payload,
                   download_files = excluded.download_files,
                   error = excluded.error,
                   updated_at = excluded.updated_at"#,
            params![
                task.cache_uid,
                task.model_name,
                task.model_type,
                task.model_engine,
                task.model_version,
                task.worker_address,
                task.status,
                task.progress,
                payload_str,
                files_str,
                task.error,
                created_at,
                now,
            ],
        )?;
        Ok(())
    }

    pub fn update(
        &self,
        cache_uid: &str,
        patch: DownloadTaskPatch,
    ) -> Result<bool, DownloadTaskError> {
        if let Some(ref st) = patch.status {
            if !is_valid_download_status(st) {
                return Err(DownloadTaskError::InvalidStatus(st.clone()));
            }
        }
        let _guard = self.write_lock.lock().unwrap();
        let conn = self.connect()?;
        let Some(mut cur) = Self::get_with_conn(&conn, cache_uid)? else {
            return Ok(false);
        };
        if let Some(st) = patch.status {
            cur.status = st;
        }
        if let Some(p) = patch.progress {
            cur.progress = p;
        }
        if let Some(pl) = patch.payload {
            cur.payload = pl;
        }
        if let Some(df) = patch.download_files {
            cur.download_files = df;
        }
        if let Some(err) = patch.error {
            cur.error = err;
        }
        if let Some(wa) = patch.worker_address {
            cur.worker_address = wa;
        }
        let now = now_unix_secs();
        let payload_str = serde_json::to_string(&cur.payload).unwrap_or_else(|_| "{}".to_string());
        let files_str =
            serde_json::to_string(&cur.download_files).unwrap_or_else(|_| "[]".to_string());
        let changed = conn.execute(
            r#"UPDATE download_tasks
               SET status = ?1, progress = ?2, payload = ?3, download_files = ?4,
                   error = ?5, worker_address = ?6, updated_at = ?7
               WHERE cache_uid = ?8"#,
            params![
                cur.status,
                cur.progress,
                payload_str,
                files_str,
                cur.error,
                cur.worker_address,
                now,
                cache_uid,
            ],
        )?;
        Ok(changed > 0)
    }

    pub fn get(&self, cache_uid: &str) -> Result<Option<DownloadTaskRecord>, DownloadTaskError> {
        let conn = self.connect()?;
        Self::get_with_conn(&conn, cache_uid)
    }

    fn get_with_conn(
        conn: &Connection,
        cache_uid: &str,
    ) -> Result<Option<DownloadTaskRecord>, DownloadTaskError> {
        let row = conn
            .query_row(
                "SELECT cache_uid, model_name, model_type, model_engine, model_version, \
                 worker_address, status, progress, payload, download_files, error, \
                 created_at, updated_at FROM download_tasks WHERE cache_uid = ?1",
                params![cache_uid],
                row_to_record,
            )
            .optional()?;
        Ok(row)
    }

    pub fn list_unfinished(&self) -> Result<Vec<DownloadTaskRecord>, DownloadTaskError> {
        let conn = self.connect()?;
        let mut stmt = conn.prepare(
            "SELECT cache_uid, model_name, model_type, model_engine, model_version, \
             worker_address, status, progress, payload, download_files, error, \
             created_at, updated_at FROM download_tasks \
             WHERE status NOT IN ('completed', 'cancelled') \
             ORDER BY updated_at DESC",
        )?;
        let rows = stmt.query_map([], row_to_record)?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    pub fn list_all(&self) -> Result<Vec<DownloadTaskRecord>, DownloadTaskError> {
        let conn = self.connect()?;
        let mut stmt = conn.prepare(
            "SELECT cache_uid, model_name, model_type, model_engine, model_version, \
             worker_address, status, progress, payload, download_files, error, \
             created_at, updated_at FROM download_tasks \
             ORDER BY updated_at DESC",
        )?;
        let rows = stmt.query_map([], row_to_record)?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    /// Startup crash recovery matching `v4.2.0` `DownloadTaskStore.mark_active_interrupted()`:
    /// transitions all 4 active states (`pending`, `resuming`, `downloading`, `pausing`) to
    /// `interrupted` while preserving any existing error message.
    pub fn mark_active_interrupted(&self) -> Result<usize, DownloadTaskError> {
        let _guard = self.write_lock.lock().unwrap();
        let conn = self.connect()?;
        let now = now_unix_secs();
        let changed = conn.execute(
            "UPDATE download_tasks SET status = 'interrupted', \
             error = COALESCE(error, 'Download interrupted by service restart'), \
             updated_at = ?1 \
             WHERE status IN ('pending', 'resuming', 'downloading', 'pausing')",
            params![now],
        )?;
        Ok(changed)
    }

    pub fn delete(&self, cache_uid: &str) -> Result<bool, DownloadTaskError> {
        let _guard = self.write_lock.lock().unwrap();
        let conn = self.connect()?;
        let changed = conn.execute(
            "DELETE FROM download_tasks WHERE cache_uid = ?1",
            params![cache_uid],
        )?;
        Ok(changed > 0)
    }
}

fn row_to_record(row: &rusqlite::Row<'_>) -> rusqlite::Result<DownloadTaskRecord> {
    let payload_raw: String = row.get(8)?;
    let files_raw: String = row.get(9)?;
    let payload = serde_json::from_str(&payload_raw).unwrap_or_else(|_| json!({}));
    let download_files = serde_json::from_str(&files_raw).unwrap_or_else(|_| json!([]));
    Ok(DownloadTaskRecord {
        cache_uid: row.get(0)?,
        model_name: row.get(1)?,
        model_type: row.get(2)?,
        model_engine: row.get(3)?,
        model_version: row.get(4)?,
        worker_address: row.get(5)?,
        status: row.get(6)?,
        progress: row.get(7)?,
        payload,
        download_files,
        error: row.get(10)?,
        created_at: row.get(11)?,
        updated_at: row.get(12)?,
    })
}

fn now_unix_secs() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}
