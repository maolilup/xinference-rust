use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

use serde_json::Value;

use crate::builtin_catalog::CatalogEntry;
use crate::model_type::ModelType;
use crate::registry_facade::RegistryError;

/// Persists custom models under `<XINFERENCE_MODEL_DIR>/v2/<type>` and reads legacy
/// `<XINFERENCE_MODEL_DIR>/<type>` with v2 taking precedence (mirrors `v4.2.0` `custom.py#L145-L159`).
pub(crate) struct CustomModelStorage {
    legacy_root: PathBuf,
    v2_root: PathBuf,
}

impl CustomModelStorage {
    pub(crate) fn new(legacy_root: PathBuf, v2_root: PathBuf) -> Self {
        Self {
            legacy_root,
            v2_root,
        }
    }

    pub(crate) fn load_all(&self) -> Result<Vec<CatalogEntry>, RegistryError> {
        let mut entries = Vec::new();
        for mt in ModelType::ALL {
            let mut seen_names = HashSet::new();
            // v2 takes precedence over legacy v1 directory.
            for dir in self.candidate_dirs(mt) {
                if !dir.is_dir() {
                    continue;
                }
                let mut files: Vec<PathBuf> = fs::read_dir(&dir)?
                    .filter_map(|e| e.ok().map(|x| x.path()))
                    .filter(|p| {
                        p.is_file()
                            && p.extension()
                                .and_then(|s| s.to_str())
                                .map(|s| s.eq_ignore_ascii_case("json"))
                                .unwrap_or(false)
                    })
                    .collect();
                files.sort();
                for path in files {
                    let Ok(text) = fs::read_to_string(&path) else {
                        continue;
                    };
                    let Ok(val) = serde_json::from_str::<Value>(&text) else {
                        continue;
                    };
                    if let Some(name) = val.get("model_name").and_then(Value::as_str) {
                        if seen_names.insert(name.to_string()) {
                            entries.push(CatalogEntry {
                                model_type: mt,
                                model_name: name.to_string(),
                                is_builtin: false,
                                raw: val,
                            });
                        }
                    }
                }
            }
        }
        Ok(entries)
    }

    pub(crate) fn persist(
        &self,
        mt: ModelType,
        model_name: &str,
        spec: &Value,
    ) -> Result<PathBuf, RegistryError> {
        use std::io::Write;
        validate_custom_model_filename(model_name)?;
        let dir = self.v2_root.join(mt.dir_name());
        fs::create_dir_all(&dir)?;
        let path = dir.join(format!("{model_name}.json"));
        // Atomic `create_new(true)` (O_EXCL / CREATE_NEW) prevents silent overwrite on
        // Windows case-insensitive filesystems (e.g. `Demo` vs `demo`).
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .map_err(|e| {
                if e.kind() == std::io::ErrorKind::AlreadyExists {
                    RegistryError::AlreadyExists(model_name.to_string())
                } else {
                    RegistryError::Io(e)
                }
            })?;
        file.write_all(serde_json::to_string_pretty(spec)?.as_bytes())?;
        Ok(path)
    }

    pub(crate) fn remove(&self, mt: ModelType, model_name: &str) -> Result<(), RegistryError> {
        let exact_name = format!("{model_name}.json");
        for dir in self.candidate_dirs(mt) {
            if !dir.is_dir() {
                continue;
            }
            let exact_path = dir.join(&exact_name);
            if exact_path.is_file() && json_matches_model_name(&exact_path, model_name) {
                fs::remove_file(&exact_path)?;
                continue;
            }
            // Fallback scan: only remove a `.json` file whose embedded `model_name` matches exactly.
            for entry in fs::read_dir(&dir)?.flatten() {
                let path = entry.path();
                if !path.is_file()
                    || !path
                        .extension()
                        .and_then(|s| s.to_str())
                        .map(|s| s.eq_ignore_ascii_case("json"))
                        .unwrap_or(false)
                {
                    continue;
                }
                if json_matches_model_name(&path, model_name) {
                    fs::remove_file(&path)?;
                }
            }
        }
        Ok(())
    }

    fn candidate_dirs(&self, mt: ModelType) -> Vec<PathBuf> {
        // Check both lowercase (`llm`) and canonical API case (`LLM`) in v2 first, then legacy.
        let mut dirs = vec![self.v2_root.join(mt.dir_name())];
        if mt.as_api_str() != mt.dir_name() {
            dirs.push(self.v2_root.join(mt.as_api_str()));
        }
        dirs.push(self.legacy_root.join(mt.dir_name()));
        if mt.as_api_str() != mt.dir_name() {
            dirs.push(self.legacy_root.join(mt.as_api_str()));
        }
        dirs
    }
}

/// Validate `model_name` as a safe single filename component matching `v4.2.0` (`{model_name}.json`)
/// while preserving Unicode characters losslessly so distinct names never collide on disk.
fn validate_custom_model_filename(name: &str) -> Result<(), RegistryError> {
    let trimmed = name.trim();
    if trimmed.is_empty()
        || trimmed != name
        || name == "."
        || name == ".."
        || name.contains("..")
        || name.ends_with('.')
        || name.chars().any(|c| {
            c.is_control() || matches!(c, '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|')
        })
    {
        return Err(RegistryError::InvalidSpec(format!(
            "Invalid custom model_name `{name}`: contains disallowed filename characters"
        )));
    }
    let upper = name.to_ascii_uppercase();
    let stem = upper.split('.').next().unwrap_or("");
    if matches!(
        stem,
        "CON" | "PRN" | "AUX" | "NUL"
            | "COM1" | "COM2" | "COM3" | "COM4" | "COM5" | "COM6" | "COM7" | "COM8" | "COM9"
            | "LPT1" | "LPT2" | "LPT3" | "LPT4" | "LPT5" | "LPT6" | "LPT7" | "LPT8" | "LPT9"
    ) {
        return Err(RegistryError::InvalidSpec(format!(
            "Invalid custom model_name `{name}`: reserved Windows filename"
        )));
    }
    Ok(())
}

fn json_matches_model_name(path: &Path, expected: &str) -> bool {
    let Ok(text) = fs::read_to_string(path) else {
        return false;
    };
    let Ok(val) = serde_json::from_str::<Value>(&text) else {
        return false;
    };
    val.get("model_name").and_then(Value::as_str) == Some(expected)
}

#[allow(dead_code)]
pub(crate) fn path_exists_readonly(root: Option<&Path>, key: &str) -> bool {
    root.map(|r| r.join(key).exists()).unwrap_or(false)
}
