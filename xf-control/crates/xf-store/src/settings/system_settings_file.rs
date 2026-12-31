use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use thiserror::Error;

const SYSTEM_SETTINGS_VERSION: i64 = 1;
const TOKEN_MASK: &str = "********";
const DOWNLOAD_SOURCES: &[&str] = &[
    "auto",
    "huggingface",
    "modelscope",
    "openmind_hub",
    "csghub",
];
const REQUIRED_FIELDS: &[&str] = &[
    "download_source",
    "hf_endpoint",
    "hf_token",
    "pip_index_url",
    "download_max_attempts",
    "hub_detect_timeout",
    "model_download_workers",
];

#[derive(Debug, Error)]
pub enum SystemSettingsError {
    #[error("{0}")]
    Validation(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SystemSettings {
    pub download_source: String,
    pub hf_endpoint: String,
    pub hf_token: String,
    pub pip_index_url: String,
    pub download_max_attempts: i64,
    pub hub_detect_timeout: f64,
    pub model_download_workers: i64,
}

impl SystemSettings {
    pub fn from_env_lookup<F>(mut lookup: F) -> Self
    where
        F: FnMut(&str) -> Option<String>,
    {
        let raw_src = lookup("XINFERENCE_MODEL_SRC")
            .unwrap_or_else(|| "auto".to_string())
            .trim()
            .to_ascii_lowercase();
        let download_source = if DOWNLOAD_SOURCES.contains(&raw_src.as_str()) {
            raw_src
        } else {
            "auto".to_string()
        };

        let hf_endpoint = lookup("HF_ENDPOINT")
            .unwrap_or_default()
            .trim()
            .to_string();
        let hf_token = lookup("HUGGING_FACE_HUB_TOKEN")
            .filter(|v| !v.is_empty())
            .or_else(|| lookup("HF_TOKEN"))
            .unwrap_or_default()
            .trim()
            .to_string();
        let pip_index_url = lookup("PIP_INDEX_URL")
            .unwrap_or_default()
            .trim()
            .to_string();
        let download_max_attempts = lookup("XINFERENCE_DOWNLOAD_MAX_ATTEMPTS")
            .and_then(|v| v.trim().parse::<i64>().ok())
            .filter(|&v| v >= 1)
            .unwrap_or(3);
        let hub_detect_timeout = lookup("XINFERENCE_HUB_DETECT_TIMEOUT")
            .and_then(|v| v.trim().parse::<f64>().ok())
            .filter(|&v| v.is_finite() && v > 0.0)
            .unwrap_or(3.0);
        let model_download_workers = lookup("XINFERENCE_MODEL_DOWNLOAD_WORKERS")
            .and_then(|v| v.trim().parse::<i64>().ok())
            .filter(|&v| v >= 1)
            .unwrap_or(2);

        Self {
            download_source,
            hf_endpoint,
            hf_token,
            pip_index_url,
            download_max_attempts,
            hub_detect_timeout,
            model_download_workers,
        }
    }

    pub fn from_env() -> Self {
        Self::from_env_lookup(|k| std::env::var(k).ok())
    }

    /// Strict `v4.2.0` validation (`SystemSettings.from_dict` / `SystemSettingsPayload` with `extra = forbid`).
    pub fn from_strict_map(data: &Map<String, Value>) -> Result<Self, SystemSettingsError> {
        let required: HashSet<&str> = REQUIRED_FIELDS.iter().copied().collect();
        let keys: HashSet<&str> = data.keys().map(String::as_str).collect();

        let mut missing: Vec<&str> = required.difference(&keys).copied().collect();
        missing.sort_unstable();
        if !missing.is_empty() {
            return Err(SystemSettingsError::Validation(format!(
                "Missing system setting fields: {missing:?}"
            )));
        }
        let mut unknown: Vec<&str> = keys.difference(&required).copied().collect();
        unknown.sort_unstable();
        if !unknown.is_empty() {
            return Err(SystemSettingsError::Validation(format!(
                "Unknown system setting fields: {unknown:?}"
            )));
        }

        let download_source = data["download_source"]
            .as_str()
            .ok_or_else(|| {
                SystemSettingsError::Validation("download_source must be a string".to_string())
            })?
            .trim()
            .to_ascii_lowercase();
        if !DOWNLOAD_SOURCES.contains(&download_source.as_str()) {
            return Err(SystemSettingsError::Validation(
                "download_source must be one of: auto, huggingface, modelscope, openmind_hub, csghub"
                    .to_string(),
            ));
        }

        let str_field = |field: &str| -> Result<String, SystemSettingsError> {
            data[field]
                .as_str()
                .map(|s| s.trim().to_string())
                .ok_or_else(|| {
                    SystemSettingsError::Validation(format!("{field} must be a string"))
                })
        };
        let hf_endpoint = str_field("hf_endpoint")?;
        let hf_token = str_field("hf_token")?;
        let pip_index_url = str_field("pip_index_url")?;

        let int_ge_1 = |field: &str| -> Result<i64, SystemSettingsError> {
            let v = &data[field];
            if v.is_boolean() {
                return Err(SystemSettingsError::Validation(format!(
                    "{field} must be an integer greater than 0"
                )));
            }
            let n = v.as_i64().ok_or_else(|| {
                SystemSettingsError::Validation(format!(
                    "{field} must be an integer greater than 0"
                ))
            })?;
            if n < 1 {
                return Err(SystemSettingsError::Validation(format!(
                    "{field} must be an integer greater than 0"
                )));
            }
            Ok(n)
        };
        let download_max_attempts = int_ge_1("download_max_attempts")?;
        let model_download_workers = int_ge_1("model_download_workers")?;

        let timeout_val = &data["hub_detect_timeout"];
        if timeout_val.is_boolean() {
            return Err(SystemSettingsError::Validation(
                "hub_detect_timeout must be a number greater than 0".to_string(),
            ));
        }
        let hub_detect_timeout = timeout_val.as_f64().ok_or_else(|| {
            SystemSettingsError::Validation(
                "hub_detect_timeout must be a number greater than 0".to_string(),
            )
        })?;
        if !hub_detect_timeout.is_finite() || hub_detect_timeout <= 0.0 {
            return Err(SystemSettingsError::Validation(
                "hub_detect_timeout must be a finite number greater than 0".to_string(),
            ));
        }

        Ok(Self {
            download_source,
            hf_endpoint,
            hf_token,
            pip_index_url,
            download_max_attempts,
            hub_detect_timeout,
            model_download_workers,
        })
    }

    pub fn masked_token(token: &str) -> String {
        if token.is_empty() {
            return String::new();
        }
        let chars: Vec<char> = token.chars().collect();
        if chars.len() <= 8 {
            return TOKEN_MASK.to_string();
        }
        let head: String = chars[..4].iter().collect();
        let tail: String = chars[chars.len() - 4..].iter().collect();
        format!("{head}{TOKEN_MASK}{tail}")
    }

    pub fn to_public_json(&self) -> Value {
        json!({
            "download_source": self.download_source,
            "hf_endpoint": self.hf_endpoint,
            "hf_token": Self::masked_token(&self.hf_token),
            "pip_index_url": self.pip_index_url,
            "download_max_attempts": self.download_max_attempts,
            "hub_detect_timeout": self.hub_detect_timeout,
            "model_download_workers": self.model_download_workers,
        })
    }

    /// Apply current settings to a child process environment map (exact match to `v4.2.0`
    /// `apply_system_settings()`).
    pub fn apply_to_env_map(&self, env: &mut BTreeMap<String, String>) {
        let set_optional = |map: &mut BTreeMap<String, String>, key: &str, val: &str| {
            if val.is_empty() {
                map.remove(key);
            } else {
                map.insert(key.to_string(), val.to_string());
            }
        };
        env.insert("XINFERENCE_MODEL_SRC".to_string(), self.download_source.clone());
        set_optional(env, "HF_ENDPOINT", &self.hf_endpoint);
        set_optional(env, "HUGGING_FACE_HUB_TOKEN", &self.hf_token);
        set_optional(env, "HF_TOKEN", &self.hf_token);
        set_optional(env, "PIP_INDEX_URL", &self.pip_index_url);
        env.insert(
            "XINFERENCE_DOWNLOAD_MAX_ATTEMPTS".to_string(),
            self.download_max_attempts.to_string(),
        );
        env.insert(
            "XINFERENCE_HUB_DETECT_TIMEOUT".to_string(),
            self.hub_detect_timeout.to_string(),
        );
        env.insert(
            "XINFERENCE_MODEL_DOWNLOAD_WORKERS".to_string(),
            self.model_download_workers.to_string(),
        );
    }
}

pub struct SystemSettingsStore {
    file_path: PathBuf,
    startup: SystemSettings,
    current: Mutex<SystemSettings>,
    telemetry: Mutex<super::observability::Telemetry>,
}

impl SystemSettingsStore {
    pub fn open(file_path: &Path) -> anyhow::Result<Self> {
        Self::open_with_startup(file_path, SystemSettings::from_env())
    }

    pub fn open_with_startup(file_path: &Path, startup: SystemSettings) -> anyhow::Result<Self> {
        if let Some(parent) = file_path.parent() {
            fs::create_dir_all(parent)?;
        }
        let current = Self::load_saved_from_disk(file_path, &startup).unwrap_or_else(|| startup.clone());
        Ok(Self {
            file_path: file_path.to_path_buf(),
            startup,
            current: Mutex::new(current),
            telemetry: Mutex::new(super::observability::Telemetry::open(file_path)),
        })
    }

    fn load_saved_from_disk(file_path: &Path, startup: &SystemSettings) -> Option<SystemSettings> {
        if !file_path.is_file() {
            return None;
        }
        let raw = fs::read_to_string(file_path).ok()?;
        let parsed: Value = serde_json::from_str(&raw).ok()?;
        let root = parsed.as_object()?;
        if root.get("version").and_then(Value::as_i64) != Some(SYSTEM_SETTINGS_VERSION) {
            return None;
        }
        let saved_obj = root.get("settings")?.as_object()?;
        let mut merged = serde_json::to_value(startup).ok()?.as_object()?.clone();
        for (k, v) in saved_obj {
            if !merged.contains_key(k) {
                return None;
            }
            merged.insert(k.clone(), v.clone());
        }
        SystemSettings::from_strict_map(&merged).ok()
    }

    /// Return raw runtime settings (unmasked) for internal worker / download propagation.
    pub fn current(&self) -> SystemSettings {
        self.current.lock().unwrap().clone()
    }

    /// Return public API payload with `hf_token` masked matching `v4.2.0` `get_public()`.
    pub fn get_public(&self) -> Value {
        self.current.lock().unwrap().to_public_json()
    }

    /// Apply current effective settings to a spawned child process environment map.
    pub fn apply_to_env_map(&self, env: &mut BTreeMap<String, String>) {
        self.current.lock().unwrap().apply_to_env_map(env);
    }

    /// Immutable startup snapshot. Never serialize this unmasked value into API responses.
    pub fn otel_runtime(&self) -> super::OtelOptions {
        self.telemetry.lock().unwrap().runtime.clone()
    }

    pub fn mark_otel_initialized(&self) {
        self.telemetry.lock().unwrap().initialized = true;
    }

    pub fn observability_public(&self) -> Value {
        self.telemetry.lock().unwrap().public()
    }

    pub fn update_observability(&self, body: Option<&Value>) -> Result<Value, SystemSettingsError> {
        // Serialize both sections across the entire read/modify/write transaction.
        let _writer = self.current.lock().unwrap();
        let mut telemetry = self.telemetry.lock().unwrap();
        let mut document = self.read_document()?;
        let next = telemetry.prepare(body, &mut document)?;
        self.write_document(&document)?;
        telemetry.current = next;
        Ok(telemetry.public())
    }

    pub fn apply_observability_env(&self, env: &mut BTreeMap<String, String>) {
        self.telemetry.lock().unwrap().apply(env);
    }

    fn read_document(&self) -> Result<Value, SystemSettingsError> {
        let raw = match fs::read_to_string(&self.file_path) {
            Ok(raw) => raw,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound =>
                return Ok(json!({"version":SYSTEM_SETTINGS_VERSION,"settings":{}})),
            Err(e) => return Err(e.into()),
        };
        let doc: Value = serde_json::from_str(&raw)?;
        if doc.get("version") != Some(&json!(SYSTEM_SETTINGS_VERSION))
            || !doc["settings"].is_object()
            || doc.get("observability").is_some_and(|v| !v.is_object()) {
            return Err(SystemSettingsError::Validation("Invalid system settings document".into()));
        }
        Ok(doc)
    }

    fn write_document(&self, payload: &Value) -> Result<(), SystemSettingsError> {
        if let Some(parent) = self.file_path.parent() {
            fs::create_dir_all(parent)?;
        }
        if payload.as_object().is_some_and(|v| v.len() == 2)
            && payload["settings"].as_object().is_some_and(Map::is_empty) {
            if self.file_path.try_exists()? { fs::remove_file(&self.file_path)?; }
            return Ok(());
        }
        let serialized = format!("{}\n", serde_json::to_string_pretty(&payload)?);

        let parent = self.file_path.parent().unwrap_or_else(|| Path::new("."));
        let name = self
            .file_path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "system-settings.json".to_string());
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let tmp_path = parent.join(format!(".{name}.{}.{nanos}.tmp", std::process::id()));
        {
            let mut f = File::create(&tmp_path)?;
            f.write_all(serialized.as_bytes())?;
            f.sync_all()?;
        }
        if let Err(e) = fs::rename(&tmp_path, &self.file_path) {
            let _ = fs::remove_file(&tmp_path);
            return Err(SystemSettingsError::Io(e));
        }
        Ok(())
    }

    /// Validate full payload strictly, preserve `hf_token` when masked (`*`), persist atomically,
    /// update in-memory runtime state, and return the masked public payload.
    pub fn save_public(&self, body: &Value) -> Result<Value, SystemSettingsError> {
        let Some(incoming) = body.as_object() else {
            return Err(SystemSettingsError::Validation(
                "Request body must be a JSON object".to_string(),
            ));
        };
        let Some(raw_token) = incoming.get("hf_token").and_then(Value::as_str) else {
            return Err(SystemSettingsError::Validation(
                "hf_token must be a string".to_string(),
            ));
        };

        let mut guard = self.current.lock().unwrap();
        let actual_token = if raw_token.contains('*') {
            guard.hf_token.clone()
        } else {
            raw_token.to_string()
        };
        let mut full = incoming.clone();
        full.insert("hf_token".to_string(), Value::String(actual_token));
        let validated = SystemSettings::from_strict_map(&full)?;
        let mut document = self.read_document()?;
        document["settings"] = serde_json::to_value(&validated)?;
        self.write_document(&document)?;
        *guard = validated;
        Ok(guard.to_public_json())
    }

    /// Reset system settings without deleting other sections.
    pub fn reset(&self) -> Result<Value, SystemSettingsError> {
        let mut guard = self.current.lock().unwrap();
        let mut document = self.read_document()?;
        document["settings"] = json!({});
        self.write_document(&document)?;
        *guard = self.startup.clone();
        Ok(guard.to_public_json())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn masks_hf_token_validates_strictly_persists_atomically_and_resets() {
        let tmp = tempdir().unwrap();
        let file = tmp.path().join("system-settings.json");
        let startup = SystemSettings::from_env_lookup(|_| None);
        let store = SystemSettingsStore::open_with_startup(&file, startup).unwrap();

        // Partial payload & unknown fields & invalid download_source MUST fail validation
        assert!(matches!(
            store.save_public(&json!({"download_source": "huggingface"})),
            Err(SystemSettingsError::Validation(_))
        ));
        assert!(matches!(
            store.save_public(&json!({
                "download_source": "bogus",
                "hf_endpoint": "",
                "hf_token": "",
                "pip_index_url": "",
                "download_max_attempts": 3,
                "hub_detect_timeout": 3.0,
                "model_download_workers": 2
            })),
            Err(SystemSettingsError::Validation(_))
        ));
        assert!(matches!(
            store.save_public(&json!({
                "download_source": "huggingface",
                "hf_endpoint": "",
                "hf_token": "",
                "pip_index_url": "",
                "download_max_attempts": 0,
                "hub_detect_timeout": 3.0,
                "model_download_workers": 2
            })),
            Err(SystemSettingsError::Validation(_))
        ));

        // Full valid payload saves atomically and masks hf_token in both save & GET
        let saved = store
            .save_public(&json!({
                "download_source": "huggingface",
                "hf_endpoint": "http://127.0.0.1:18080",
                "hf_token": "hf_secret_drill_1234",
                "pip_index_url": "https://pypi.example/simple",
                "download_max_attempts": 5,
                "hub_detect_timeout": 4.5,
                "model_download_workers": 3
            }))
            .unwrap();
        assert_eq!(saved["hf_token"], "hf_s********1234");
        assert_eq!(store.get_public()["hf_token"], "hf_s********1234");
        assert_eq!(store.current().hf_token, "hf_secret_drill_1234");

        // Saving with masked token preserves underlying secret
        store
            .save_public(&json!({
                "download_source": "modelscope",
                "hf_endpoint": "http://127.0.0.1:18080",
                "hf_token": "hf_s********1234",
                "pip_index_url": "",
                "download_max_attempts": 2,
                "hub_detect_timeout": 2.0,
                "model_download_workers": 1
            }))
            .unwrap();
        assert_eq!(store.current().hf_token, "hf_secret_drill_1234");

        // Disk file matches exact v4.2.0 versioned schema
        let disk: Value = serde_json::from_str(&fs::read_to_string(&file).unwrap()).unwrap();
        assert_eq!(disk["version"], 1);
        assert_eq!(disk["settings"]["hf_token"], "hf_secret_drill_1234");

        // Env propagation applies all settings
        let mut env = BTreeMap::new();
        env.insert("PIP_INDEX_URL".to_string(), "stale".to_string());
        store.apply_to_env_map(&mut env);
        assert_eq!(env.get("XINFERENCE_MODEL_SRC").map(String::as_str), Some("modelscope"));
        assert_eq!(env.get("HF_ENDPOINT").map(String::as_str), Some("http://127.0.0.1:18080"));
        assert_eq!(env.get("HUGGING_FACE_HUB_TOKEN").map(String::as_str), Some("hf_secret_drill_1234"));
        assert_eq!(env.get("HF_TOKEN").map(String::as_str), Some("hf_secret_drill_1234"));
        assert!(!env.contains_key("PIP_INDEX_URL"));

        // Reset removes disk file and restores startup baseline
        let reset_pub = store.reset().unwrap();
        assert!(!file.exists());
        assert_eq!(reset_pub["download_source"], "auto");
        assert_eq!(reset_pub["hf_token"], "");
    }
}
