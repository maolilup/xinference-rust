use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use rusqlite::{params, types::Value as SqlValue, Connection};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use thiserror::Error;

const DEFAULT_PRIORITY: i64 = 100;
const DEFAULT_MAX_RETRIES: i64 = 3;
const DEFAULT_RETRY_INTERVAL_SECONDS: i64 = 30;

const SCHEMA_SQL: &str = r#"
CREATE TABLE IF NOT EXISTS launch_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_name TEXT NOT NULL,
    model_uid TEXT NOT NULL DEFAULT '',
    data TEXT NOT NULL,
    ui_data TEXT NOT NULL DEFAULT '{}',
    autostart_enabled INTEGER NOT NULL DEFAULT 0,
    autostart_priority INTEGER NOT NULL DEFAULT 100,
    autostart_max_retries INTEGER NOT NULL DEFAULT 3,
    autostart_retry_interval_seconds INTEGER NOT NULL DEFAULT 30,
    created_by TEXT DEFAULT '',
    updated_by TEXT DEFAULT '',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_launch_history_model
    ON launch_history(model_name, model_uid, created_by);

CREATE TABLE IF NOT EXISTS launch_runtime (
    model_name TEXT NOT NULL,
    model_uid TEXT NOT NULL,
    python_executable TEXT NOT NULL,
    PRIMARY KEY (model_name, model_uid)
);
"#;

/// Columns migrated onto older `launch_history` databases (`launch_history_store.py:59`).
const MIGRATION_COLUMNS: &[(&str, &str)] = &[
    ("ui_data", "TEXT NOT NULL DEFAULT '{}'"),
    ("autostart_enabled", "INTEGER NOT NULL DEFAULT 0"),
    ("autostart_priority", "INTEGER NOT NULL DEFAULT 100"),
    ("autostart_max_retries", "INTEGER NOT NULL DEFAULT 3"),
    (
        "autostart_retry_interval_seconds",
        "INTEGER NOT NULL DEFAULT 30",
    ),
];

/// UI metadata keys preserved on write and cross-user reads (`launch_history_store.py:75`).
const UI_METADATA_KEYS: &[&str] = &["n_gpu"];

/// Fields safe to share with non-owner users (`launch_history_store.py:77-102`).
const SHAREABLE_KEYS: &[&str] = &[
    "model_uid",
    "model_name",
    "model_type",
    "model_engine",
    "model_format",
    "model_size_in_billions",
    "quantization",
    "n_worker",
    "n_gpu",
    "n_gpu_layers",
    "replica",
    "request_limits",
    "gpu_idx",
    "download_hub",
    "reasoning_content",
    "gguf_quantization",
    "lightning_version",
    "cpu_offload",
    "enable_thinking",
    "multimodal_projector",
    "enable_virtual_env",
    "virtual_env_packages",
];

#[derive(Debug, Error)]
pub enum LaunchHistoryError {
    #[error("{0}")]
    Validation(String),
    #[error("SQLite error: {0}")]
    Sqlite(#[from] rusqlite::Error),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LaunchHistoryEntry {
    pub id: i64,
    pub model_name: String,
    pub model_uid: String,
    pub data: Value,
    pub ui_data: Value,
    pub autostart_enabled: bool,
    pub autostart_priority: i64,
    pub autostart_max_retries: i64,
    pub autostart_retry_interval_seconds: i64,
    pub created_by: String,
    pub updated_by: String,
    pub created_at: Option<String>,
    pub updated_at: Option<String>,
}

/// 1:1 Rust port of `v4.2.0` `xinference/core/launch_history_store.py::LaunchHistoryStore`.
pub struct LaunchHistoryStore {
    db_path: PathBuf,
    write_lock: Mutex<()>,
}

impl LaunchHistoryStore {
    pub fn open(db_path: &Path) -> Result<Self, LaunchHistoryError> {
        if let Some(parent) = db_path.parent() {
            fs::create_dir_all(parent)?;
        }
        let store = Self {
            db_path: db_path.to_path_buf(),
            write_lock: Mutex::new(()),
        };
        let conn = store.connect()?;
        conn.execute_batch(SCHEMA_SQL)?;
        migrate_schema(&conn)?;
        Ok(store)
    }

    fn connect(&self) -> Result<Connection, LaunchHistoryError> {
        let conn = Connection::open(&self.db_path)?;
        conn.execute_batch("PRAGMA journal_mode=WAL;")?;
        Ok(conn)
    }

    pub(crate) fn open_connection_for_autostart(&self) -> Result<Connection, LaunchHistoryError> {
        self.connect()
    }

    /// List launch history entries with exact `v4.2.0` owner filtering, redaction, and UTC `Z` formatting.
    /// `username == None` means an unscoped/trusted call (no redaction).
    pub fn list(
        &self,
        model_name: Option<&str>,
        username: Option<&str>,
        owner_only: bool,
    ) -> Result<Vec<LaunchHistoryEntry>, LaunchHistoryError> {
        let conn = self.connect()?;
        let mut filters: Vec<&str> = Vec::new();
        let mut sql_params: Vec<SqlValue> = Vec::new();
        if let Some(name) = model_name.filter(|s| !s.is_empty()) {
            filters.push("model_name = ?");
            sql_params.push(SqlValue::Text(name.to_string()));
        }
        if owner_only {
            filters.push("created_by = ?");
            sql_params.push(SqlValue::Text(username.unwrap_or("").to_string()));
        }

        let mut query = String::from(
            "SELECT id, model_name, model_uid, data, ui_data, autostart_enabled, \
             autostart_priority, autostart_max_retries, autostart_retry_interval_seconds, \
             created_by, updated_by, created_at, updated_at FROM launch_history",
        );
        if !filters.is_empty() {
            query.push_str(" WHERE ");
            query.push_str(&filters.join(" AND "));
        }
        query.push_str(" ORDER BY updated_at DESC");

        let mut stmt = conn.prepare(&query)?;
        let rows = stmt.query_map(rusqlite::params_from_iter(sql_params.iter()), |r| {
            let data_raw: String = r.get(3)?;
            let ui_data_raw: String = r.get::<_, Option<String>>(4)?.unwrap_or_else(|| "{}".into());
            let autostart_enabled: i64 = r.get::<_, Option<i64>>(5)?.unwrap_or(0);
            let autostart_priority: i64 = r.get::<_, Option<i64>>(6)?.unwrap_or(DEFAULT_PRIORITY);
            let autostart_max_retries: i64 =
                r.get::<_, Option<i64>>(7)?.unwrap_or(DEFAULT_MAX_RETRIES);
            let autostart_retry_interval_seconds: i64 = r
                .get::<_, Option<i64>>(8)?
                .unwrap_or(DEFAULT_RETRY_INTERVAL_SECONDS);
            let created_by: String = r.get::<_, Option<String>>(9)?.unwrap_or_default();
            let updated_by: String = r.get::<_, Option<String>>(10)?.unwrap_or_default();
            let created_at: Option<String> = r.get(11)?;
            let updated_at: Option<String> = r.get(12)?;

            let mut data = serde_json::from_str::<Value>(&data_raw)
                .unwrap_or_else(|_| Value::String(data_raw));
            let mut ui_data = serde_json::from_str::<Value>(&ui_data_raw)
                .unwrap_or_else(|_| Value::String(ui_data_raw));

            if let Some(obj) = data.as_object_mut() {
                obj.remove("model_python_executable");
            }
            if let Some(caller) = username {
                if created_by != caller {
                    if let Some(obj) = data.as_object() {
                        let filtered: Map<String, Value> = obj
                            .iter()
                            .filter(|(k, _)| SHAREABLE_KEYS.contains(&k.as_str()))
                            .map(|(k, v)| (k.clone(), v.clone()))
                            .collect();
                        data = Value::Object(filtered);
                    }
                    if let Some(obj) = ui_data.as_object() {
                        let filtered: Map<String, Value> = obj
                            .iter()
                            .filter(|(k, _)| UI_METADATA_KEYS.contains(&k.as_str()))
                            .map(|(k, v)| (k.clone(), v.clone()))
                            .collect();
                        ui_data = Value::Object(filtered);
                    }
                }
            }

            Ok(LaunchHistoryEntry {
                id: r.get(0)?,
                model_name: r.get(1)?,
                model_uid: r.get::<_, Option<String>>(2)?.unwrap_or_default(),
                data,
                ui_data,
                autostart_enabled: autostart_enabled != 0,
                autostart_priority,
                autostart_max_retries,
                autostart_retry_interval_seconds,
                created_by,
                updated_by,
                created_at: format_utc_timestamp(created_at),
                updated_at: format_utc_timestamp(updated_at),
            })
        })?;

        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    pub fn upsert(
        &self,
        model_name: &str,
        model_uid: &str,
        data: &Value,
        username: &str,
        ui_data: Option<&Value>,
    ) -> Result<(), LaunchHistoryError> {
        if data
            .as_object()
            .map(|m| m.contains_key("model_python_executable"))
            .unwrap_or(false)
        {
            return Err(LaunchHistoryError::Validation(
                "model_python_executable is reserved for internal recovery".into(),
            ));
        }
        let data_json = serde_json::to_string(data)?;
        let preserve_ui_data = ui_data.is_none();
        let ui_metadata = match ui_data.and_then(Value::as_object) {
            Some(obj) => {
                let filtered: Map<String, Value> = obj
                    .iter()
                    .filter(|(k, _)| UI_METADATA_KEYS.contains(&k.as_str()))
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect();
                Value::Object(filtered)
            }
            None => Value::Object(Map::new()),
        };
        let ui_data_json = serde_json::to_string(&ui_metadata)?;

        let _guard = self.write_lock.lock().unwrap();
        let conn = self.connect()?;
        conn.execute(
            "INSERT INTO launch_history
                 (model_name, model_uid, data, ui_data, created_by, updated_by)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)
             ON CONFLICT(model_name, model_uid, created_by) DO UPDATE SET
                 data = excluded.data,
                 ui_data = CASE
                     WHEN ?7 THEN launch_history.ui_data
                     ELSE excluded.ui_data
                 END,
                 updated_by = excluded.updated_by,
                 updated_at = CURRENT_TIMESTAMP",
            params![
                model_name,
                model_uid,
                data_json,
                ui_data_json,
                username,
                username,
                i64::from(preserve_ui_data),
            ],
        )?;
        Ok(())
    }

    pub fn delete(
        &self,
        model_name: &str,
        model_uid: &str,
        username: &str,
    ) -> Result<bool, LaunchHistoryError> {
        let _guard = self.write_lock.lock().unwrap();
        let conn = self.connect()?;
        let affected = conn.execute(
            "DELETE FROM launch_history
             WHERE model_name = ?1 AND model_uid = ?2 AND created_by = ?3",
            params![model_name, model_uid, username],
        )?;
        if affected > 0 {
            conn.execute(
                "DELETE FROM launch_runtime WHERE model_name = ?1 AND model_uid = ?2
                 AND NOT EXISTS (SELECT 1 FROM launch_history
                 WHERE model_name = ?1 AND model_uid = ?2)",
                params![model_name, model_uid],
            )?;
        }
        Ok(affected > 0)
    }
}

fn migrate_schema(conn: &Connection) -> Result<(), LaunchHistoryError> {
    let mut stmt = conn.prepare("PRAGMA table_info(launch_history)")?;
    let existing: HashSet<String> = stmt
        .query_map([], |r| r.get::<_, String>(1))?
        .collect::<Result<HashSet<_>, _>>()?;
    for (col, def) in MIGRATION_COLUMNS {
        if !existing.contains(*col) {
            conn.execute(
                &format!("ALTER TABLE launch_history ADD COLUMN {col} {def}"),
                [],
            )?;
        }
    }
    conn.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_launch_history_autostart_model_uid
         ON launch_history(model_uid) WHERE autostart_enabled = 1",
        [],
    )?;
    Ok(())
}

fn format_utc_timestamp(value: Option<String>) -> Option<String> {
    value.map(|v| {
        if v.is_empty() {
            v
        } else {
            format!("{}Z", v.replace(' ', "T"))
        }
    })
}
