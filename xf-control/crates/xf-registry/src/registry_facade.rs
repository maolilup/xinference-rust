use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::RwLock;

use serde::Serialize;
use serde_json::{json, Map, Value};
use thiserror::Error;
use xf_config::ResolvedStatePaths;

use crate::auto_register_llm::{
    build_llm_registration_from_local_config, collect_allowed_register_roots,
};
use crate::builtin_catalog::{load_builtin_catalog, CatalogEntry};
use crate::catalog_updater::{
    fetch_remote_catalog, resolve_catalog_download_url, store_downloaded_catalog,
    validate_catalog_model_name,
};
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
    #[error("Failed to update model catalog: {0}")]
    UpstreamFetch(String),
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
    builtin_catalog_dir: PathBuf,
    downloaded_builtin_dir: PathBuf,
    register_roots: Vec<PathBuf>,
    catalog_download_url: RwLock<Option<String>>,
    builtin_entries: RwLock<Vec<CatalogEntry>>,
    custom_entries: RwLock<Vec<CatalogEntry>>,
    custom_storage: CustomModelStorage,
    cache_root: Option<PathBuf>,
    stats: CatalogStats,
}

fn overlay_downloaded_builtins(
    mut base: Vec<CatalogEntry>,
    downloaded_builtin_dir: &Path,
) -> Vec<CatalogEntry> {
    for mt in ModelType::ALL {
        let dir_name = mt.dir_name();
        let file = downloaded_builtin_dir
            .join(dir_name)
            .join(format!("{dir_name}_models.json"));
        let Ok(text) = fs::read_to_string(&file) else {
            continue;
        };
        let Ok(Value::Array(items)) = serde_json::from_str::<Value>(&text) else {
            continue;
        };
        let mut downloaded_names = HashSet::new();
        let mut additions = Vec::new();
        for item in items {
            if let Some(name) = item
                .get("model_name")
                .or_else(|| item.get("model_family"))
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            {
                downloaded_names.insert(name.to_string());
                additions.push(CatalogEntry {
                    model_type: mt,
                    model_name: name.to_string(),
                    is_builtin: true,
                    raw: item,
                });
            }
        }
        if !additions.is_empty() {
            base.retain(|e| !(e.model_type == mt && downloaded_names.contains(&e.model_name)));
            base.extend(additions);
        }
    }
    base
}

impl RegistryFacade {
    pub fn load(paths: &ResolvedStatePaths) -> Result<Self, RegistryError> {
        let start = std::time::Instant::now();
        let downloaded_builtin_dir = paths.custom_model_v2_dir.join("builtin");
        let builtin = load_builtin_catalog(&paths.builtin_catalog_dir)?;
        let merged_builtins = overlay_downloaded_builtins(builtin.entries, &downloaded_builtin_dir);

        let custom_storage = CustomModelStorage::new(
            paths.custom_model_dir.clone(),
            paths.custom_model_v2_dir.clone(),
        );
        let custom_entries = custom_storage.load_all()?;

        let mut unique_models_by_type = BTreeMap::new();
        for mt in ModelType::ALL {
            let mut names = HashSet::new();
            for e in merged_builtins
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
            raw_entries_loaded: merged_builtins.len(),
            unique_models_by_type,
            load_elapsed_ms: start.elapsed().as_millis(),
        };

        let mut register_roots = vec![
            paths.custom_model_dir.clone(),
            paths.writable_cache_dir.clone(),
        ];
        if let Some(ref c) = paths.cache_dir {
            register_roots.push(c.clone());
        }

        Ok(Self {
            builtin_catalog_dir: paths.builtin_catalog_dir.clone(),
            downloaded_builtin_dir,
            register_roots,
            catalog_download_url: RwLock::new(None),
            builtin_entries: RwLock::new(merged_builtins),
            custom_entries: RwLock::new(custom_entries),
            custom_storage,
            cache_root: paths.cache_dir.clone(),
            stats,
        })
    }

    pub fn set_catalog_download_url(&self, url: impl Into<String>) {
        *self.catalog_download_url.write().unwrap() = Some(url.into());
    }

    pub fn reload_builtin_catalog(&self) -> Result<(), RegistryError> {
        let builtin = load_builtin_catalog(&self.builtin_catalog_dir)?;
        let merged = overlay_downloaded_builtins(builtin.entries, &self.downloaded_builtin_dir);
        *self.builtin_entries.write().unwrap() = merged;
        Ok(())
    }

    pub async fn update_model_type(&self, model_type_str: &str) -> Result<String, RegistryError> {
        let mt = ModelType::parse(model_type_str)
            .ok_or_else(|| RegistryError::UnsupportedModelType(model_type_str.to_string()))?;
        let base_url = resolve_catalog_download_url(
            self.catalog_download_url.read().unwrap().as_deref(),
        );
        let data = fetch_remote_catalog(&base_url, mt, None).await?;
        let type_lower = mt.dir_name();
        let target_path = self
            .downloaded_builtin_dir
            .join(type_lower)
            .join(format!("{type_lower}_models.json"));
        store_downloaded_catalog(&target_path, data, None)?;
        self.reload_builtin_catalog()?;
        Ok(mt.dir_name().to_string())
    }

    pub async fn update_model_spec(
        &self,
        model_type_str: &str,
        model_name: &str,
    ) -> Result<(String, String), RegistryError> {
        let mt = ModelType::parse(model_type_str)
            .ok_or_else(|| RegistryError::UnsupportedModelType(model_type_str.to_string()))?;
        let clean_name = validate_catalog_model_name(model_name)?;
        let base_url = resolve_catalog_download_url(
            self.catalog_download_url.read().unwrap().as_deref(),
        );
        let data = fetch_remote_catalog(&base_url, mt, Some(clean_name)).await?;
        let type_lower = mt.dir_name();
        let target_path = self
            .downloaded_builtin_dir
            .join(type_lower)
            .join(format!("{type_lower}_models.json"));
        store_downloaded_catalog(&target_path, data, Some(clean_name))?;
        self.reload_builtin_catalog()?;
        Ok((mt.dir_name().to_string(), clean_name.to_string()))
    }

    pub fn auto_register_llm(&self, model_path: &str, model_family: &str) -> Result<Value, RegistryError> {
        let allowed_roots = collect_allowed_register_roots(&self.register_roots);
        let prompts_map = self.builtin_prompts_map();
        let prompt_style = prompts_map.get(model_family);
        build_llm_registration_from_local_config(
            Path::new(model_path),
            model_family,
            &allowed_roots,
            prompt_style,
        )
    }

    pub fn builtin_prompts_map(&self) -> HashMap<String, Map<String, Value>> {
        let builtins = self.builtin_entries.read().unwrap();
        let mut out: HashMap<String, Map<String, Value>> = HashMap::new();
        for entry in builtins.iter().filter(|e| e.model_type == ModelType::Llm) {
            if out.contains_key(&entry.model_name) {
                continue;
            }
            let Some(obj) = entry.raw.as_object() else {
                continue;
            };
            let is_chat = obj
                .get("model_ability")
                .and_then(Value::as_array)
                .map(|arr| arr.iter().any(|v| v.as_str() == Some("chat")))
                .unwrap_or(false);
            let Some(chat_template) = obj.get("chat_template").and_then(Value::as_str) else {
                continue;
            };
            if !is_chat || chat_template.is_empty() {
                continue;
            }
            let mut style = Map::new();
            style.insert("chat_template".into(), json!(chat_template));
            style.insert(
                "stop_token_ids".into(),
                obj.get("stop_token_ids").cloned().unwrap_or(Value::Null),
            );
            style.insert("stop".into(), obj.get("stop").cloned().unwrap_or(Value::Null));
            if let (Some(rs), Some(re)) = (
                obj.get("reasoning_start_tag").filter(|v| !v.is_null()),
                obj.get("reasoning_end_tag").filter(|v| !v.is_null()),
            ) {
                style.insert("reasoning_start_tag".into(), rs.clone());
                style.insert("reasoning_end_tag".into(), re.clone());
            }
            if let Some(tp) = obj.get("tool_parser").filter(|v| !v.is_null()) {
                style.insert("tool_parser".into(), tp.clone());
            }
            out.insert(entry.model_name.clone(), style);
        }
        out
    }

    pub fn builtin_prompts(&self) -> Value {
        let map: Map<String, Value> = self
            .builtin_prompts_map()
            .into_iter()
            .map(|(k, v)| (k, Value::Object(v)))
            .collect();
        Value::Object(map)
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
        let builtins = self.builtin_entries.read().unwrap();
        let custom = self.custom_entries.read().unwrap();
        let mut seen = HashSet::new();
        let mut out = Vec::new();

        for entry in builtins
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
        let builtins = self.builtin_entries.read().unwrap();
        let custom = self.custom_entries.read().unwrap();
        let found = builtins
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
            .read()
            .unwrap()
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
            .read()
            .unwrap()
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
        let builtins = self.builtin_entries.read().unwrap();
        let custom = self.custom_entries.read().unwrap();
        let matching: Vec<&CatalogEntry> = builtins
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
        let builtins = self.builtin_entries.read().unwrap();
        let custom = self.custom_entries.read().unwrap();
        let matching: Vec<&CatalogEntry> = builtins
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
        let builtins = self.builtin_entries.read().unwrap();
        let mut out = Map::new();
        for mt in ModelType::ALL {
            let mut families: Vec<String> = builtins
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
