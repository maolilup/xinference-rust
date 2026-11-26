use std::fs;
use std::path::{Path, PathBuf};

use serde_json::{json, Map, Value};

const SYSTEM_SETTINGS_VERSION: i64 = 1;

pub struct SystemSettingsStore {
    file_path: PathBuf,
}

fn default_settings_map() -> Map<String, Value> {
    let mut m = Map::new();
    m.insert("download_source".to_string(), json!("auto"));
    m.insert("hf_endpoint".to_string(), json!(""));
    m.insert("hf_token".to_string(), json!(""));
    m.insert("pip_index_url".to_string(), json!(""));
    m.insert("download_max_attempts".to_string(), json!(3));
    m.insert("hub_detect_timeout".to_string(), json!(3.0));
    m.insert("model_download_workers".to_string(), json!(2));
    m
}

impl SystemSettingsStore {
    pub fn open(file_path: &Path) -> anyhow::Result<Self> {
        if let Some(parent) = file_path.parent() {
            fs::create_dir_all(parent)?;
        }
        Ok(Self {
            file_path: file_path.to_path_buf(),
        })
    }

    pub fn load(&self) -> Value {
        let mut out = default_settings_map();
        if let Ok(raw) = fs::read_to_string(&self.file_path) {
            if let Ok(parsed) = serde_json::from_str::<Value>(&raw) {
                let inner = parsed
                    .get("settings")
                    .and_then(Value::as_object)
                    .or_else(|| parsed.as_object());
                if let Some(obj) = inner {
                    for (k, v) in obj {
                        if out.contains_key(k) {
                            out.insert(k.clone(), v.clone());
                        }
                    }
                }
            }
        }
        Value::Object(out)
    }

    pub fn save(&self, settings: &Value) -> anyhow::Result<()> {
        let mut merged = match self.load() {
            Value::Object(m) => m,
            _ => default_settings_map(),
        };
        let incoming = settings
            .get("settings")
            .and_then(Value::as_object)
            .or_else(|| settings.as_object());
        if let Some(obj) = incoming {
            for (k, v) in obj {
                if !merged.contains_key(k) {
                    continue;
                }
                if k == "hf_token" {
                    if let Some(s) = v.as_str() {
                        if s.contains('*') {
                            continue;
                        }
                    }
                }
                merged.insert(k.clone(), v.clone());
            }
        }
        let disk_payload = json!({
            "version": SYSTEM_SETTINGS_VERSION,
            "settings": Value::Object(merged),
        });
        fs::write(&self.file_path, format!("{}\n", serde_json::to_string_pretty(&disk_payload)?))?;
        Ok(())
    }
}
