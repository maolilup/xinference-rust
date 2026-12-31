use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, RwLock, RwLockReadGuard};
use std::thread;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::catalog_updater::{
    lock_downloaded_catalog, prepare_downloaded_catalog, replace_downloaded_catalog,
    stage_downloaded_catalog,
};
use crate::catalog_validation::record_name;
use crate::github_catalog::{Snapshot, Stored};
use crate::model_type::ModelType;
use crate::registry_facade::RegistryError;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CatalogEntry {
    pub model_type: ModelType,
    pub model_name: String,
    pub is_builtin: bool,
    pub raw: Value,
}

pub(crate) struct BuiltinCatalog {
    packaged_dir: PathBuf,
    downloaded_dir: PathBuf,
    entries: RwLock<Vec<CatalogEntry>>,
    publication: Mutex<()>,
}

impl BuiltinCatalog {
    pub(crate) fn load(
        packaged_dir: PathBuf,
        downloaded_dir: PathBuf,
    ) -> Result<(Self, usize), RegistryError> {
        let builtin = load_builtin_catalog(&packaged_dir)?;
        let entries = overlay_downloaded_builtins(builtin.entries, &downloaded_dir, None);
        Ok((
            Self {
                packaged_dir,
                downloaded_dir,
                entries: RwLock::new(entries),
                publication: Mutex::new(()),
            },
            builtin.json_files_loaded,
        ))
    }

    pub(crate) fn entries(&self) -> RwLockReadGuard<'_, Vec<CatalogEntry>> {
        self.entries.read().unwrap()
    }

    pub(crate) fn reload(&self) -> Result<(), RegistryError> {
        let _publication = self.publication.lock().unwrap();
        let entries = self.prepare_snapshot(None)?;
        *self.entries.write().unwrap() = entries;
        Ok(())
    }

    pub(crate) fn publish(
        &self,
        model_type: ModelType,
        data: Value,
        model_name: Option<&str>,
    ) -> Result<(), RegistryError> {
        let _publication = self.publication.lock().unwrap();
        let target = downloaded_catalog_path(&self.downloaded_dir, model_type);
        let _file_lock = lock_downloaded_catalog(&target)?;
        let records = prepare_downloaded_catalog(&target, model_type, data, model_name)?;
        let staged = stage_downloaded_catalog(&target, &records)?;
        let updated = self.prepare_snapshot(Some((model_type, records)))?;

        // Build the full snapshot first. Readers can resume once disk and memory are committed.
        let mut entries = self.entries.write().unwrap();
        replace_downloaded_catalog(staged, &target)?;
        *entries = updated;
        Ok(())
    }

    pub(crate) fn publish_github(
        &self,
        kind: ModelType,
        snapshot: Snapshot,
    ) -> Result<(), RegistryError> {
        let _publication = self.publication.lock().unwrap();
        let root = self.downloaded_dir.with_file_name("github");
        let target = downloaded_catalog_path(&root, kind);
        let _lock = lock_downloaded_catalog(&target)?;
        let stored = Stored::prepare(&target, kind, snapshot)?;
        let staged = stage_downloaded_catalog(&target, &stored)?;
        let base = load_builtin_catalog(&self.packaged_dir)?;
        let legacy = overlay_legacy(base.entries, &self.downloaded_dir, None);
        let updated = overlay_github(legacy, &root, Some((kind, stored)));
        let mut entries = self.entries.write().unwrap();
        replace_downloaded_catalog(staged, &target)?;
        *entries = updated;
        Ok(())
    }

    fn prepare_snapshot(
        &self,
        candidate: Option<(ModelType, Vec<Value>)>,
    ) -> Result<Vec<CatalogEntry>, RegistryError> {
        let builtin = load_builtin_catalog(&self.packaged_dir)?;
        Ok(overlay_downloaded_builtins(
            builtin.entries,
            &self.downloaded_dir,
            candidate,
        ))
    }
}

fn downloaded_catalog_path(root: &Path, model_type: ModelType) -> PathBuf {
    let name = model_type.dir_name();
    root.join(name).join(format!("{name}_models.json"))
}

fn overlay_downloaded_builtins(
    base: Vec<CatalogEntry>,
    dir: &Path,
    candidate: Option<(ModelType, Vec<Value>)>,
) -> Vec<CatalogEntry> {
    overlay_github(
        overlay_legacy(base, dir, candidate),
        &dir.with_file_name("github"),
        None,
    )
}

fn overlay_github(
    mut base: Vec<CatalogEntry>,
    root: &Path,
    mut candidate: Option<(ModelType, Stored)>,
) -> Vec<CatalogEntry> {
    for kind in ModelType::ALL {
        if kind == ModelType::Flexible {
            continue;
        }
        let stored = if candidate.as_ref().is_some_and(|(mt, _)| *mt == kind) {
            candidate.take().unwrap().1
        } else {
            let Ok(value) = Stored::read(&downloaded_catalog_path(root, kind), kind) else {
                continue;
            };
            value
        };
        if !stored.complete && stored.models.is_empty() {
            continue;
        }
        let names: HashSet<_> = stored.models.iter().filter_map(record_name).collect();
        base.retain(|e| {
            e.model_type != kind
                || (!stored.complete
                    && !names.contains(e.model_name.as_str())
                    && !(kind == ModelType::World
                        && e.raw["model_family"]
                            .as_str()
                            .is_some_and(|f| names.contains(f))))
        });
        for row in stored.models {
            append_builtin_record(kind, row, true, &mut base)
        }
    }
    base
}

fn overlay_legacy(
    mut base: Vec<CatalogEntry>,
    downloaded_dir: &Path,
    mut candidate: Option<(ModelType, Vec<Value>)>,
) -> Vec<CatalogEntry> {
    for model_type in ModelType::ALL {
        let items = if candidate
            .as_ref()
            .is_some_and(|(kind, _)| *kind == model_type)
        {
            candidate.take().unwrap().1
        } else {
            let file = downloaded_catalog_path(downloaded_dir, model_type);
            let Ok(text) = fs::read_to_string(file) else {
                continue;
            };
            let Ok(items) = serde_json::from_str::<Vec<Value>>(&text) else {
                continue;
            };
            items
        };

        let mut additions = Vec::new();
        for item in items {
            append_builtin_record(model_type, item, true, &mut additions);
        }
        if !additions.is_empty() {
            let downloaded_names: HashSet<_> = additions
                .iter()
                .map(|entry| entry.model_name.as_str())
                .collect();
            base.retain(|entry| {
                !(entry.model_type == model_type
                    && downloaded_names.contains(entry.model_name.as_str()))
            });
            base.extend(additions);
        }
    }
    base
}

struct BuiltinLoadOutput {
    entries: Vec<CatalogEntry>,
    json_files_loaded: usize,
}

/// Load all built-in categorized JSON files in parallel across model categories to minimize
/// cold NTFS metadata latency on Windows.
fn load_builtin_catalog(model_dir: &Path) -> Result<BuiltinLoadOutput, RegistryError> {
    let mut file_tasks: Vec<(ModelType, PathBuf)> = Vec::new();
    for mt in ModelType::ALL {
        let models_subdir = model_dir.join(mt.dir_name()).join("models");
        if !models_subdir.is_dir() {
            continue;
        }
        let mut paths: Vec<PathBuf> = fs::read_dir(&models_subdir)?
            .filter_map(|e| e.ok().map(|entry| entry.path()))
            .filter(|p| {
                p.is_file()
                    && p.extension()
                        .and_then(|ext| ext.to_str())
                        .map(|ext| ext.eq_ignore_ascii_case("json"))
                        .unwrap_or(false)
            })
            .collect();
        paths.sort();
        for p in paths {
            file_tasks.push((mt, p));
        }
    }

    let json_files_loaded = file_tasks.len();
    if file_tasks.is_empty() {
        return Ok(BuiltinLoadOutput {
            entries: Vec::new(),
            json_files_loaded: 0,
        });
    }

    let workers = thread::available_parallelism()
        .map(|n| n.get().clamp(1, 8))
        .unwrap_or(4);
    let chunk_size = file_tasks.len().div_ceil(workers);

    let per_chunk: Vec<Result<Vec<CatalogEntry>, RegistryError>> = thread::scope(|scope| {
        let mut handles = Vec::new();
        for chunk in file_tasks.chunks(chunk_size) {
            handles.push(scope.spawn(move || parse_chunk(chunk)));
        }
        handles
            .into_iter()
            .map(|h| h.join().expect("catalog loader worker panicked"))
            .collect()
    });

    let mut entries = Vec::with_capacity(json_files_loaded);
    for res in per_chunk {
        entries.extend(res?);
    }

    Ok(BuiltinLoadOutput {
        entries,
        json_files_loaded,
    })
}

fn parse_chunk(tasks: &[(ModelType, PathBuf)]) -> Result<Vec<CatalogEntry>, RegistryError> {
    let mut out = Vec::with_capacity(tasks.len());
    for (mt, path) in tasks {
        let text = fs::read_to_string(path)?;
        let parsed: Value = serde_json::from_str(&text)
            .map_err(|e| RegistryError::InvalidSpec(format!("{}: {e}", path.display())))?;
        match parsed {
            Value::Array(items) => {
                for item in items {
                    append_builtin_record(*mt, item, false, &mut out);
                }
            }
            Value::Object(_) => {
                append_builtin_record(*mt, parsed, false, &mut out);
            }
            _ => {}
        }
    }
    Ok(out)
}

fn append_builtin_record(
    model_type: ModelType,
    mut record: Value,
    allow_family_name: bool,
    out: &mut Vec<CatalogEntry>,
) {
    // The upstream World loader registers each nested spec by its own name.
    // Keep its hub map intact because Rust resolves assets later.
    if model_type == ModelType::World {
        if let Some(family) = record.as_object_mut() {
            if let Some(Value::Array(specs)) = family.remove("model_specs") {
                if !specs.is_empty() {
                    for spec in specs.into_iter().filter_map(|spec| match spec {
                        Value::Object(spec) => Some(spec),
                        _ => None,
                    }) {
                        let mut variant = family.clone();
                        variant.extend(spec);
                        append_named_builtin_record(model_type, Value::Object(variant), false, out);
                    }
                    return;
                }
            }
        }
    }
    append_named_builtin_record(model_type, record, allow_family_name, out);
}

fn append_named_builtin_record(
    model_type: ModelType,
    record: Value,
    allow_family_name: bool,
    out: &mut Vec<CatalogEntry>,
) {
    let name = if allow_family_name {
        record_name(&record)
    } else {
        record["model_name"].as_str()
    };
    if let Some(name) = name.filter(|name| !name.is_empty()) {
        out.push(CatalogEntry {
            model_type,
            model_name: name.to_owned(),
            is_builtin: true,
            raw: record,
        });
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Barrier};

    use serde_json::json;
    use tempfile::tempdir;

    use super::*;

    fn valid_llm_entry(name: &str) -> Value {
        json!({
            "version": 2,
            "context_length": 4096,
            "model_name": name,
            "model_lang": ["en"],
            "model_ability": ["generate", "chat"],
            "model_family": "qwen2.5",
            "model_specs": [{
                "model_format": "pytorch",
                "model_size_in_billions": 7,
                "quantization": "none",
                "model_hub": "huggingface",
                "model_id": format!("org/{name}")
            }]
        })
    }

    #[test]
    fn expands_named_world_variants_from_bundled_and_downloaded_catalogs() {
        let dir = tempdir().unwrap();
        let packaged = dir.path().join("packaged");
        let downloaded = dir.path().join("downloaded");
        let world_dir = packaged.join("world").join("models");
        fs::create_dir_all(&world_dir).unwrap();
        fs::create_dir_all(downloaded.join("world")).unwrap();
        let family = json!([{
            "model_family": "LingBot-World-V2",
            "model_format": "pytorch",
            "virtualenv": {"packages": ["torch"]},
            "model_specs": [
                {"model_name": "LingBot-World-V2-14B-Causal-Fast", "model_src": {"huggingface": {"model_id": "org/fast"}}},
                {"model_name": "LingBot-World-V2-14B-Causal-Pretrain", "model_src": {"huggingface": {"model_id": "org/pretrain"}}}
            ]
        }]);
        fs::write(world_dir.join("LingBot-World-V2.json"), family.to_string()).unwrap();
        let (catalog, _) = BuiltinCatalog::load(packaged.clone(), downloaded.clone()).unwrap();
        let entries = catalog.entries();
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].model_name, "LingBot-World-V2-14B-Causal-Fast");
        assert_eq!(entries[0].raw["model_format"], "pytorch");
        assert_eq!(entries[0].raw["virtualenv"]["packages"], json!(["torch"]));
        assert_eq!(
            entries[0].raw["model_src"]["huggingface"]["model_id"],
            "org/fast"
        );
        assert!(entries[0].raw.get("model_specs").is_none());
        drop(entries);

        let mut overlay = family;
        overlay[0]["model_specs"][0]["model_src"]["huggingface"]["model_id"] =
            json!("org/fast-updated");
        fs::write(
            downloaded_catalog_path(&downloaded, ModelType::World),
            overlay.to_string(),
        )
        .unwrap();
        let (catalog, _) = BuiltinCatalog::load(packaged, downloaded).unwrap();
        let entries = catalog.entries();
        assert_eq!(entries.len(), 2);
        assert_eq!(
            entries[0].raw["model_src"]["huggingface"]["model_id"],
            "org/fast-updated"
        );
    }

    #[test]
    fn concurrent_publish_preserves_both_models_and_invalid_schema_preserves_prior_catalog() {
        let dir = tempdir().unwrap();
        let packaged = dir.path().join("packaged");
        let downloaded = dir.path().join("downloaded");
        fs::create_dir_all(packaged.join("llm").join("models")).unwrap();

        let (catalog, _) = BuiltinCatalog::load(packaged, downloaded.clone()).unwrap();
        let catalog = Arc::new(catalog);
        let barrier = Arc::new(Barrier::new(2));

        let c1 = catalog.clone();
        let b1 = barrier.clone();
        let h1 = thread::spawn(move || {
            b1.wait();
            c1.publish(
                ModelType::Llm,
                valid_llm_entry("concurrent-alpha"),
                Some("concurrent-alpha"),
            )
        });
        let c2 = catalog.clone();
        let b2 = barrier.clone();
        let h2 = thread::spawn(move || {
            b2.wait();
            c2.publish(
                ModelType::Llm,
                valid_llm_entry("concurrent-beta"),
                Some("concurrent-beta"),
            )
        });
        h1.join().unwrap().unwrap();
        h2.join().unwrap().unwrap();

        let names: Vec<String> = catalog
            .entries()
            .iter()
            .map(|e| e.model_name.clone())
            .collect();
        assert!(names.contains(&"concurrent-alpha".to_string()));
        assert!(names.contains(&"concurrent-beta".to_string()));

        let on_disk_before =
            fs::read_to_string(downloaded_catalog_path(&downloaded, ModelType::Llm)).unwrap();
        let disk_rows: Vec<Value> = serde_json::from_str(&on_disk_before).unwrap();
        assert_eq!(disk_rows.len(), 2);

        // Invalid schema update (empty model_ability / unsupported format) must fail and leave both intact.
        let invalid = json!({
            "version": 2,
            "context_length": 4096,
            "model_name": "concurrent-alpha",
            "model_lang": ["en"],
            "model_ability": [],
            "model_family": "qwen2.5",
            "model_specs": []
        });
        assert!(matches!(
            catalog.publish(ModelType::Llm, invalid, Some("concurrent-alpha")),
            Err(RegistryError::UpstreamFetch(_))
        ));

        let on_disk_after =
            fs::read_to_string(downloaded_catalog_path(&downloaded, ModelType::Llm)).unwrap();
        assert_eq!(on_disk_after, on_disk_before);
        assert_eq!(catalog.entries().len(), 2);
    }

    #[test]
    fn github_catalog_full_then_single_preserves_snapshot_on_reload_and_error() {
        let dir = tempdir().unwrap();
        let packaged = dir.path().join("packaged");
        let downloaded = dir.path().join("builtin");
        let root = packaged.join("llm/models");
        fs::create_dir_all(&root).unwrap();
        fs::write(
            root.join("old.json"),
            json!([valid_llm_entry("old")]).to_string(),
        )
        .unwrap();
        let (catalog, _) = BuiltinCatalog::load(packaged, downloaded).unwrap();
        let publish = |name: Option<&str>, row: Value| {
            catalog.publish_github(
                ModelType::Llm,
                Snapshot {
                    commit: "a".repeat(40),
                    name: name.map(str::to_owned),
                    records: vec![row],
                },
            )
        };
        publish(Some("alpha"), valid_llm_entry("alpha")).unwrap();
        assert_eq!(catalog.entries().len(), 2);
        publish(None, valid_llm_entry("beta")).unwrap();
        publish(Some("gamma"), valid_llm_entry("gamma")).unwrap();
        assert!(publish(None, json!({})).is_err());
        catalog.reload().unwrap();
        let entries = catalog.entries();
        assert_eq!(
            entries
                .iter()
                .map(|e| e.model_name.as_str())
                .collect::<Vec<_>>(),
            vec!["beta", "gamma"]
        );
    }
}
