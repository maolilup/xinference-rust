use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::PathBuf;
use std::sync::RwLock;

use serde::Serialize;
use serde_json::{json, Map, Value};
use thiserror::Error;
use xf_config::ResolvedStatePaths;

use crate::builtin_catalog::{load_builtin_catalog, CatalogEntry};
use crate::custom_storage::{path_exists_readonly, CustomModelStorage};
use crate::engine_resolver::resolve_engines;
use crate::model_type::ModelType;
use crate::version_builder::build_model_versions;

#[derive(Debug, Error)]
pub enum RegistryError {
    #[error("Unsupported model type: {0}")]
    UnsupportedModelType(String),
    #[error("Model {0} not found")]
    ModelNotFound(String),
    #[error("Invalid model specification: {0}")]
    InvalidSpec(String),
    #[error("Model {0} already exists")]
    AlreadyExists(String),
    #[error("Cannot unregister builtin model: {0}")]
    CannotUnregisterBuiltin(String),
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON parse error: {0}")]
    Json(#[from] serde_json::Error),
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct CatalogStats {
    pub json_files_loaded: usize,
    pub raw_entries_loaded: usize,
    pub unique_models_by_type: BTreeMap<String, usize>,
    pub load_elapsed_ms: u128,
}

pub struct RegistryFacade {
    builtin_entries: Vec<CatalogEntry>,
    custom_entries: RwLock<Vec<CatalogEntry>>,
    custom_storage: CustomModelStorage,
    cache_root: Option<PathBuf>,
    stats: CatalogStats,
}

impl RegistryFacade {
    pub fn load(paths: &ResolvedStatePaths) -> Result<Self, RegistryError> {
        let start = std::time::Instant::now();
        let builtin = load_builtin_catalog(&paths.builtin_catalog_dir)?;
        let custom_storage = CustomModelStorage::new(
            paths.custom_model_dir.clone(),
            paths.custom_model_v2_dir.clone(),
        );
        let custom_entries = custom_storage.load_all()?;

        let mut unique_models_by_type = BTreeMap::new();
        for mt in ModelType::ALL {
            let mut names = HashSet::new();
            for e in builtin
                .entries
                .iter()
                .chain(custom_entries.iter())
                .filter(|e| e.model_type == mt)
            {
                names.insert(e.model_name.clone());
            }
            unique_models_by_type.insert(mt.as_api_str().to_string(), names.len());
        }

        let stats = CatalogStats {
            json_files_loaded: builtin.json_files_loaded,
            raw_entries_loaded: builtin.entries.len(),
            unique_models_by_type,
            load_elapsed_ms: start.elapsed().as_millis(),
        };

        Ok(Self {
            builtin_entries: builtin.entries,
            custom_entries: RwLock::new(custom_entries),
            custom_storage,
            cache_root: paths.cache_dir.clone(),
            stats,
        })
    }

    pub fn stats(&self) -> &CatalogStats {
        &self.stats
    }

    pub fn list_model_registrations(
        &self,
        model_type_str: &str,
        detailed: bool,
    ) -> Result<Vec<Value>, RegistryError> {
        let mt = ModelType::parse(model_type_str)
            .ok_or_else(|| RegistryError::UnsupportedModelType(model_type_str.to_string()))?;
        let custom = self.custom_entries.read().unwrap();
        let mut seen = HashSet::new();
        let mut out = Vec::new();

        for entry in self
            .builtin_entries
            .iter()
            .chain(custom.iter())
            .filter(|e| e.model_type == mt)
        {
            if !seen.insert(entry.model_name.clone()) {
                continue;
            }
            if detailed {
                let mut obj = match entry.raw.clone() {
                    Value::Object(m) => m,
                    _ => Map::new(),
                };
                obj.insert("is_builtin".to_string(), Value::Bool(entry.is_builtin));
                let cache_name = entry
                    .raw
                    .get("cache_name")
                    .and_then(Value::as_str)
                    .unwrap_or(&entry.model_name);
                if self.cache_root.is_some() {
                    obj.insert(
                        "cache_status".to_string(),
                        Value::Bool(path_exists_readonly(self.cache_root.as_deref(), cache_name)),
                    );
                }
                out.push(Value::Object(obj));
            } else {
                out.push(json!({
                    "model_name": entry.model_name,
                    "is_builtin": entry.is_builtin,
                }));
            }
        }

        out.sort_by(|a, b| {
            let na = a["model_name"].as_str().unwrap_or("").to_ascii_lowercase();
            let nb = b["model_name"].as_str().unwrap_or("").to_ascii_lowercase();
            na.cmp(&nb)
        });
        Ok(out)
    }

    pub fn get_model_registration(
        &self,
        model_type_str: &str,
        model_name: &str,
    ) -> Result<Value, RegistryError> {
        let mt = ModelType::parse(model_type_str)
            .ok_or_else(|| RegistryError::UnsupportedModelType(model_type_str.to_string()))?;
        let custom = self.custom_entries.read().unwrap();
        let found = self
            .builtin_entries
            .iter()
            .chain(custom.iter())
            .find(|e| e.model_type == mt && e.model_name == model_name)
            .ok_or_else(|| RegistryError::ModelNotFound(model_name.to_string()))?;

        let mut obj = match found.raw.clone() {
            Value::Object(m) => m,
            _ => Map::new(),
        };
        obj.insert("is_builtin".to_string(), Value::Bool(found.is_builtin));
        Ok(Value::Object(obj))
    }

    pub fn register_custom_model(
        &self,
        model_type_str: &str,
        raw_spec_json: &str,
        persist: bool,
    ) -> Result<String, RegistryError> {
        let mt = ModelType::parse(model_type_str)
            .ok_or_else(|| RegistryError::UnsupportedModelType(model_type_str.to_string()))?;
        let parsed: Value = serde_json::from_str(raw_spec_json)
            .map_err(|e| RegistryError::InvalidSpec(e.to_string()))?;
        let model_name = parsed
            .get("model_name")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| RegistryError::InvalidSpec("model_name is required".into()))?
            .to_string();

        if self
            .builtin_entries
            .iter()
            .any(|e| e.model_type == mt && e.model_name == model_name)
        {
            return Err(RegistryError::AlreadyExists(model_name));
        }

        let mut custom = self.custom_entries.write().unwrap();
        if custom
            .iter()
            .any(|e| e.model_type == mt && e.model_name == model_name)
        {
            return Err(RegistryError::AlreadyExists(model_name));
        }

        if persist {
            self.custom_storage.persist(mt, &model_name, &parsed)?;
        }

        custom.push(CatalogEntry {
            model_type: mt,
            model_name: model_name.clone(),
            is_builtin: false,
            raw: parsed,
        });
        Ok(model_name)
    }

    pub fn unregister_custom_model(
        &self,
        model_type_str: &str,
        model_name: &str,
    ) -> Result<(), RegistryError> {
        let mt = ModelType::parse(model_type_str)
            .ok_or_else(|| RegistryError::UnsupportedModelType(model_type_str.to_string()))?;
        if self
            .builtin_entries
            .iter()
            .any(|e| e.model_type == mt && e.model_name == model_name)
        {
            return Err(RegistryError::CannotUnregisterBuiltin(
                model_name.to_string(),
            ));
        }
        let mut custom = self.custom_entries.write().unwrap();
        let exists = custom
            .iter()
            .any(|e| e.model_type == mt && e.model_name == model_name);
        if !exists {
            return Err(RegistryError::ModelNotFound(model_name.to_string()));
        }
        // Remove persisted file first so a disk error never reports false success & resurrects on restart.
        self.custom_storage.remove(mt, model_name)?;
        custom.retain(|e| !(e.model_type == mt && e.model_name == model_name));
        Ok(())
    }

    pub fn get_model_versions(
        &self,
        model_type_str: &str,
        model_name: &str,
    ) -> Result<Vec<Value>, RegistryError> {
        let mt = ModelType::parse(model_type_str)
            .ok_or_else(|| RegistryError::UnsupportedModelType(model_type_str.to_string()))?;
        let custom = self.custom_entries.read().unwrap();
        let matching: Vec<&CatalogEntry> = self
            .builtin_entries
            .iter()
            .chain(custom.iter())
            .filter(|e| e.model_type == mt && e.model_name == model_name)
            .collect();
        if matching.is_empty() {
            return Err(RegistryError::ModelNotFound(model_name.to_string()));
        }
        Ok(build_model_versions(&matching, self.cache_root.as_deref()))
    }

    pub fn query_engines_by_model_name(
        &self,
        model_type_str: Option<&str>,
        model_name: &str,
    ) -> Result<HashMap<String, Vec<Value>>, RegistryError> {
        let mt = match model_type_str {
            Some(s) => ModelType::parse(s)
                .ok_or_else(|| RegistryError::UnsupportedModelType(s.to_string()))?,
            None => ModelType::Llm,
        };
        let custom = self.custom_entries.read().unwrap();
        let matching: Vec<&CatalogEntry> = self
            .builtin_entries
            .iter()
            .chain(custom.iter())
            .filter(|e| e.model_type == mt && e.model_name == model_name)
            .collect();
        if matching.is_empty() {
            return Err(RegistryError::ModelNotFound(model_name.to_string()));
        }
        Ok(resolve_engines(mt, &matching))
    }

    pub fn builtin_families(&self) -> Value {
        let mut out = Map::new();
        for mt in ModelType::ALL {
            let mut families: Vec<String> = self
                .builtin_entries
                .iter()
                .filter(|e| e.model_type == mt)
                .map(|e| {
                    e.raw
                        .get("model_family")
                        .and_then(Value::as_str)
                        .unwrap_or(&e.model_name)
                        .to_string()
                })
                .collect::<HashSet<_>>()
                .into_iter()
                .collect();
            families.sort();
            out.insert(mt.dir_name().to_string(), json!(families));
        }
        Value::Object(out)
    }
}
