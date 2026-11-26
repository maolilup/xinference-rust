use std::fs;
use std::path::{Path, PathBuf};

use serde_json::{json, Value};

pub struct SystemSettingsStore {
    file_path: PathBuf,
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
        fs::read_to_string(&self.file_path)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_else(|| json!({}))
    }

    pub fn save(&self, settings: &Value) -> anyhow::Result<()> {
        fs::write(&self.file_path, serde_json::to_string_pretty(settings)?)?;
        Ok(())
    }
}
