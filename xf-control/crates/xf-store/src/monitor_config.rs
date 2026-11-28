use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use rusqlite::{params, Connection};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum MonitorConfigError {
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
    #[error("SQLite error: {0}")]
    Sqlite(#[from] rusqlite::Error),
}

const SCHEMA_SQL: &str = r#"
CREATE TABLE IF NOT EXISTS monitor_config (
    key           TEXT PRIMARY KEY,
    value         TEXT NOT NULL,
    description   TEXT DEFAULT '',
    updated_by    TEXT DEFAULT '',
    updated_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
"#;

const DEFAULT_KEYS: &[(&str, &str)] = &[
    ("grafana_url", "Grafana base URL"),
    ("grafana_datasource", "Prometheus datasource name"),
    ("grafana_alert_datasource", "Alert datasource name"),
    ("cluster_name", "Cluster name (for Grafana var-cluster)"),
    ("dashboard_overview", "Overview dashboard UID"),
    ("dashboard_model_load", "Model load dashboard UID"),
    ("dashboard_token_router", "Token Router dashboard UID"),
    ("dashboard_llm_slo", "LLM SLO dashboard UID"),
    ("dashboard_gpu", "GPU resources dashboard UID"),
    ("dashboard_host", "Host resources dashboard UID"),
    ("dashboard_security", "Security audit dashboard UID"),
];

const ENV_MAPPING: &[(&str, &str)] = &[
    ("grafana_url", "XINFERENCE_GRAFANA_URL"),
    ("grafana_datasource", "XINFERENCE_GRAFANA_DATASOURCE"),
    (
        "grafana_alert_datasource",
        "XINFERENCE_GRAFANA_ALERT_DATASOURCE",
    ),
    ("cluster_name", "XINFERENCE_CLUSTER_NAME"),
];

const DEFAULT_UIDS: &[(&str, &str)] = &[
    ("dashboard_overview", "xinference-overview"),
    ("dashboard_model_load", "xinference-model-load"),
    ("dashboard_token_router", "xinference-token-router"),
    ("dashboard_llm_slo", "xinference-llm-slo"),
    ("dashboard_gpu", "xinference-gpu-resources"),
    ("dashboard_host", "xinference-host-resources"),
    ("dashboard_security", "xinference-security-audit"),
];

fn env_var_for(key: &str) -> Option<&'static str> {
    ENV_MAPPING
        .iter()
        .find(|(k, _)| *k == key)
        .map(|(_, env_key)| *env_key)
}

fn default_uid_for(key: &str) -> Option<&'static str> {
    DEFAULT_UIDS
        .iter()
        .find(|(k, _)| *k == key)
        .map(|(_, uid)| *uid)
}

fn non_empty_env(var_name: &str) -> Option<String> {
    std::env::var(var_name)
        .ok()
        .filter(|v| !v.is_empty())
}

fn fallback_value(key: &str) -> String {
    if let Some(env_key) = env_var_for(key) {
        if let Some(v) = non_empty_env(env_key) {
            return v;
        }
    }
    default_uid_for(key).unwrap_or("").to_string()
}

/// SQLite-backed store matching upstream `xinference/core/monitor_config_store.py`.
/// Fallback order per key: non-empty DB row -> environment variable -> code default.
pub struct MonitorConfigStore {
    db_path: PathBuf,
    conn: Mutex<Connection>,
}

impl MonitorConfigStore {
    pub fn open(db_path: impl AsRef<Path>) -> Result<Self, MonitorConfigError> {
        let db_path = db_path.as_ref().to_path_buf();
        if let Some(parent) = db_path.parent() {
            fs::create_dir_all(parent)?;
        }
        let mut conn = Connection::open(&db_path)?;
        conn.execute_batch("PRAGMA journal_mode=WAL; PRAGMA busy_timeout=5000;")?;
        conn.execute_batch(SCHEMA_SQL)?;
        {
            let tx = conn.transaction()?;
            for (key, desc) in DEFAULT_KEYS {
                tx.execute(
                    "INSERT OR IGNORE INTO monitor_config (key, value, description) VALUES (?1, '', ?2)",
                    params![key, desc],
                )?;
            }
            tx.commit()?;
        }
        Ok(Self {
            db_path,
            conn: Mutex::new(conn),
        })
    }

    pub fn db_path(&self) -> &Path {
        &self.db_path
    }

    fn read_db_values(&self) -> Result<HashMap<String, String>, MonitorConfigError> {
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare("SELECT key, value FROM monitor_config")?;
        let rows = stmt.query_map([], |row| {
            let k: String = row.get(0)?;
            let v: String = row.get(1)?;
            Ok((k, v))
        })?;
        let mut map = HashMap::new();
        for item in rows {
            let (k, v) = item?;
            map.insert(k, v);
        }
        Ok(map)
    }

    pub fn get_all(&self) -> Result<BTreeMap<String, String>, MonitorConfigError> {
        let db_values = self.read_db_values()?;
        let mut result = BTreeMap::new();
        for (key, _) in DEFAULT_KEYS {
            let val = match db_values.get(*key) {
                Some(v) if !v.is_empty() => v.clone(),
                _ => fallback_value(key),
            };
            result.insert((*key).to_string(), val);
        }
        if result
            .get("grafana_alert_datasource")
            .map(String::is_empty)
            .unwrap_or(true)
        {
            let ds = result
                .get("grafana_datasource")
                .cloned()
                .unwrap_or_default();
            result.insert("grafana_alert_datasource".to_string(), ds);
        }
        Ok(result)
    }

    pub fn get_dashboards(&self) -> Result<BTreeMap<String, String>, MonitorConfigError> {
        let all = self.get_all()?;
        let mut dashboards = BTreeMap::new();
        for (key, _) in DEFAULT_UIDS {
            let name = key.trim_start_matches("dashboard_").to_string();
            let val = all.get(*key).cloned().unwrap_or_default();
            dashboards.insert(name, val);
        }
        Ok(dashboards)
    }

    pub fn get_sources(&self) -> Result<BTreeMap<String, String>, MonitorConfigError> {
        let db_values = self.read_db_values()?;
        let mut sources = BTreeMap::new();
        for (key, _) in DEFAULT_KEYS {
            let src = if db_values.get(*key).is_some_and(|v| !v.is_empty()) {
                "db"
            } else if env_var_for(key).and_then(non_empty_env).is_some() {
                "env"
            } else {
                "default"
            };
            sources.insert((*key).to_string(), src.to_string());
        }
        Ok(sources)
    }

    pub fn get_configured_dashboard_keys(&self) -> Result<Vec<String>, MonitorConfigError> {
        let sources = self.get_sources()?;
        let mut configured = Vec::new();
        for (key, _) in DEFAULT_UIDS {
            let name = key.trim_start_matches("dashboard_").to_string();
            let src = sources.get(*key).map(String::as_str).unwrap_or("default");
            if name == "overview" || src == "db" || src == "env" {
                configured.push(name);
            }
        }
        Ok(configured)
    }

    pub fn update(
        &self,
        updates: &HashMap<String, String>,
        username: &str,
    ) -> Result<(), MonitorConfigError> {
        let mut conn = self.conn.lock().unwrap();
        let tx = conn.transaction()?;
        for (key, value) in updates {
            if !DEFAULT_KEYS.iter().any(|(k, _)| k == key) {
                continue;
            }
            tx.execute(
                "INSERT INTO monitor_config (key, value, updated_by)
                 VALUES (?1, ?2, ?3)
                 ON CONFLICT(key) DO UPDATE SET
                     value = excluded.value,
                     updated_by = excluded.updated_by,
                     updated_at = CURRENT_TIMESTAMP",
                params![key, value, username],
            )?;
        }
        tx.commit()?;
        Ok(())
    }

    pub fn reset(&self) -> Result<(), MonitorConfigError> {
        let mut conn = self.conn.lock().unwrap();
        let tx = conn.transaction()?;
        tx.execute("DELETE FROM monitor_config", [])?;
        tx.commit()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn monitor_config_crud_fallback_and_reopen() {
        let dir = tempdir().unwrap();
        let db_path = dir.path().join("monitor_config.db");
        let store = MonitorConfigStore::open(&db_path).unwrap();

        let defaults = store.get_all().unwrap();
        assert_eq!(defaults["grafana_url"], "");
        assert_eq!(defaults["dashboard_overview"], "xinference-overview");
        assert_eq!(
            store.get_configured_dashboard_keys().unwrap(),
            vec!["overview".to_string()]
        );

        let mut updates = HashMap::new();
        updates.insert("grafana_url".into(), "http://grafana.local:3000".into());
        updates.insert("grafana_datasource".into(), "prom-main".into());
        updates.insert("cluster_name".into(), "prod-gpu".into());
        updates.insert("dashboard_gpu".into(), "custom-gpu-uid".into());
        store.update(&updates, "admin").unwrap();

        drop(store);
        let reopened = MonitorConfigStore::open(&db_path).unwrap();
        let all = reopened.get_all().unwrap();
        assert_eq!(all["grafana_url"], "http://grafana.local:3000");
        assert_eq!(all["grafana_datasource"], "prom-main");
        // Empty grafana_alert_datasource inherits grafana_datasource
        assert_eq!(all["grafana_alert_datasource"], "prom-main");
        assert_eq!(all["dashboard_gpu"], "custom-gpu-uid");
        let sources = reopened.get_sources().unwrap();
        assert_eq!(sources["grafana_url"], "db");
        assert_eq!(sources["grafana_alert_datasource"], "default");
        assert_eq!(
            reopened.get_configured_dashboard_keys().unwrap(),
            vec!["overview".to_string(), "gpu".to_string()]
        );

        reopened.reset().unwrap();
        let after_reset = reopened.get_all().unwrap();
        assert_eq!(after_reset["grafana_url"], "");
        assert_eq!(after_reset["dashboard_gpu"], "xinference-gpu-resources");
        assert_eq!(
            reopened.get_configured_dashboard_keys().unwrap(),
            vec!["overview".to_string()]
        );
    }
}
