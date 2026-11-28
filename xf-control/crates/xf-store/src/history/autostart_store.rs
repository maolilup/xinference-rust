use rusqlite::params;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use crate::history::launch_history_sqlite::{LaunchHistoryError, LaunchHistoryStore};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AutostartModelRecord {
    pub enabled: bool,
    pub priority: i64,
    pub max_retries: i64,
    pub retry_interval_seconds: i64,
    pub launch: Value,
    pub state: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AutostartSummaryItem {
    pub enabled: bool,
    pub model_uid: String,
}

#[derive(Debug, Clone)]
pub struct UpsertAutostartInput {
    pub enabled: bool,
    pub priority: i64,
    pub max_retries: i64,
    pub retry_interval_seconds: i64,
    pub model_name: String,
    pub model_uid: String,
    pub launch: Value,
}

impl LaunchHistoryStore {
    pub fn list_autostart_models(&self) -> Result<Vec<AutostartModelRecord>, LaunchHistoryError> {
        self.list_autostart_internal(true)
    }

    pub fn list_autostart_models_raw(&self) -> Result<Vec<AutostartModelRecord>, LaunchHistoryError> {
        self.list_autostart_internal(false)
    }

    fn list_autostart_internal(
        &self,
        redact: bool,
    ) -> Result<Vec<AutostartModelRecord>, LaunchHistoryError> {
        let entries = self.list(None, None, false)?;
        let mut out = Vec::new();
        for e in entries {
            if !e.autostart_enabled {
                continue;
            }
            let launch = if redact {
                redact_autostart_launch(&e.data)
            } else {
                e.data.clone()
            };
            out.push((
                e.model_uid,
                AutostartModelRecord {
                    enabled: e.autostart_enabled,
                    priority: e.autostart_priority,
                    max_retries: e.autostart_max_retries,
                    retry_interval_seconds: e.autostart_retry_interval_seconds,
                    launch,
                    state: json!({ "status": "idle" }),
                },
            ));
        }
        out.sort_by(|(uid_a, rec_a), (uid_b, rec_b)| {
            rec_a.priority.cmp(&rec_b.priority).then_with(|| uid_a.cmp(uid_b))
        });
        Ok(out.into_iter().map(|(_, rec)| rec).collect())
    }

    pub fn update_autostart_launch_config(
        &self,
        model_uid: &str,
        patch: &Map<String, Value>,
    ) -> Result<(), LaunchHistoryError> {
        if patch.is_empty() {
            return Ok(());
        }
        let conn = self.open_connection_for_autostart()?;
        let mut stmt = conn.prepare(
            "SELECT id, data FROM launch_history WHERE model_uid = ?1 AND autostart_enabled = 1",
        )?;
        let rows: Vec<(i64, String)> = stmt
            .query_map(params![model_uid], |row| Ok((row.get(0)?, row.get(1)?)))?
            .collect::<Result<Vec<_>, _>>()?;
        drop(stmt);
        for (row_id, raw_data) in rows {
            let mut val: Value = serde_json::from_str(&raw_data).unwrap_or_else(|_| json!({}));
            if let Some(obj) = val.as_object_mut() {
                for (k, v) in patch {
                    obj.insert(k.clone(), v.clone());
                }
            }
            let updated = serde_json::to_string(&val)?;
            conn.execute(
                "UPDATE launch_history SET data = ?1, updated_at = CURRENT_TIMESTAMP WHERE id = ?2",
                params![updated, row_id],
            )?;
        }
        Ok(())
    }

    pub fn list_autostart_summary(&self) -> Result<Vec<AutostartSummaryItem>, LaunchHistoryError> {
        let entries = self.list(None, None, false)?;
        let mut out: Vec<AutostartSummaryItem> = entries
            .into_iter()
            .filter(|e| e.autostart_enabled && !e.model_uid.is_empty())
            .map(|e| AutostartSummaryItem {
                enabled: e.autostart_enabled,
                model_uid: e.model_uid,
            })
            .collect();
        out.sort_by(|a, b| a.model_uid.cmp(&b.model_uid));
        Ok(out)
    }

    pub fn upsert_autostart_model(
        &self,
        input: &UpsertAutostartInput,
        username: &str,
    ) -> Result<Vec<AutostartModelRecord>, LaunchHistoryError> {
        validate_model_uid(&input.model_uid)?;
        if input.max_retries < 1 {
            return Err(LaunchHistoryError::Validation(
                "max_retries must be >= 1".to_string(),
            ));
        }
        if input.retry_interval_seconds < 1 {
            return Err(LaunchHistoryError::Validation(
                "retry_interval_seconds must be >= 1".to_string(),
            ));
        }
        if input
            .launch
            .as_object()
            .map(|m| m.contains_key("model_python_executable"))
            .unwrap_or(false)
        {
            return Err(LaunchHistoryError::Validation(
                "model_python_executable is reserved for internal recovery".to_string(),
            ));
        }

        let mut clean_launch = input.launch.clone();
        if let Some(obj) = clean_launch.as_object_mut() {
            obj.remove("wait_ready");
            obj.insert("model_name".into(), Value::String(input.model_name.clone()));
            obj.insert("model_uid".into(), Value::String(input.model_uid.clone()));
        }
        let data_json = serde_json::to_string(&clean_launch)?;

        let conn = self.open_connection_for_autostart()?;
        if input.enabled {
            conn.execute(
                "UPDATE launch_history SET autostart_enabled = 0 \
                 WHERE model_uid = ?1 AND NOT (model_name = ?2 AND created_by = ?3)",
                params![input.model_uid, input.model_name, username],
            )?;
        }
        conn.execute(
            "INSERT INTO launch_history \
                (model_name, model_uid, data, ui_data, autostart_enabled, \
                 autostart_priority, autostart_max_retries, autostart_retry_interval_seconds, \
                 created_by, updated_by) \
             VALUES (?1, ?2, ?3, '{}', ?4, ?5, ?6, ?7, ?8, ?8) \
             ON CONFLICT(model_name, model_uid, created_by) DO UPDATE SET \
                 data = excluded.data, \
                 autostart_enabled = excluded.autostart_enabled, \
                 autostart_priority = excluded.autostart_priority, \
                 autostart_max_retries = excluded.autostart_max_retries, \
                 autostart_retry_interval_seconds = excluded.autostart_retry_interval_seconds, \
                 updated_by = excluded.updated_by, \
                 updated_at = CURRENT_TIMESTAMP",
            params![
                input.model_name,
                input.model_uid,
                data_json,
                i64::from(input.enabled),
                input.priority,
                input.max_retries,
                input.retry_interval_seconds,
                username,
            ],
        )?;
        self.list_autostart_models()
    }

    pub fn remove_autostart_model(
        &self,
        model_uid: &str,
    ) -> Result<Vec<AutostartSummaryItem>, LaunchHistoryError> {
        validate_model_uid(model_uid)?;
        let conn = self.open_connection_for_autostart()?;
        conn.execute(
            "UPDATE launch_history SET autostart_enabled = 0, updated_at = CURRENT_TIMESTAMP \
             WHERE model_uid = ?1 AND autostart_enabled = 1",
            params![model_uid],
        )?;
        self.list_autostart_summary()
    }
}

pub fn validate_model_uid(uid: &str) -> Result<(), LaunchHistoryError> {
    if uid.is_empty() || uid.len() > 100 {
        return Err(LaunchHistoryError::Validation(
            "model_uid length must be between 1 and 100".to_string(),
        ));
    }
    if let Some((_, suffix)) = uid.rsplit_once("-rep") {
        if !suffix.is_empty() && suffix.bytes().all(|b| b.is_ascii_digit()) {
            return Err(LaunchHistoryError::Validation(
                "model_uid must not end with reserved replica suffix `-rep<id>`".to_string(),
            ));
        }
    }
    Ok(())
}

fn redact_autostart_launch(data: &Value) -> Value {
    let Some(obj) = data.as_object() else {
        return data.clone();
    };
    let mut out = Map::new();
    for (k, v) in obj {
        if k == "model_python_executable" {
            continue;
        }
        let lower = k.to_ascii_lowercase();
        if lower.contains("token") || lower.contains("secret") || lower.contains("password") || lower.contains("api_key") {
            out.insert(k.clone(), Value::String("******".to_string()));
        } else if k == "envs" {
            if let Some(env_map) = v.as_object() {
                let redacted: Map<String, Value> = env_map
                    .keys()
                    .map(|ek| (ek.clone(), Value::String("******".to_string())))
                    .collect();
                out.insert(k.clone(), Value::Object(redacted));
            } else {
                out.insert(k.clone(), v.clone());
            }
        } else {
            out.insert(k.clone(), v.clone());
        }
    }
    Value::Object(out)
}
