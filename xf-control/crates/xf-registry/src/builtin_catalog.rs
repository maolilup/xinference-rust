use std::fs;
use std::path::{Path, PathBuf};
use std::thread;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::model_type::ModelType;
use crate::registry_facade::RegistryError;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CatalogEntry {
    pub model_type: ModelType,
    pub model_name: String,
    pub is_builtin: bool,
    pub raw: Value,
}

pub(crate) struct BuiltinLoadOutput {
    pub entries: Vec<CatalogEntry>,
    pub json_files_loaded: usize,
}

/// Load all built-in categorized JSON files in parallel across model categories to minimize
/// cold NTFS metadata latency on Windows.
pub(crate) fn load_builtin_catalog(model_dir: &Path) -> Result<BuiltinLoadOutput, RegistryError> {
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
                    if let Some(name) = item.get("model_name").and_then(Value::as_str) {
                        out.push(CatalogEntry {
                            model_type: *mt,
                            model_name: name.to_string(),
                            is_builtin: true,
                            raw: item,
                        });
                    }
                }
            }
            Value::Object(_) => {
                if let Some(name) = parsed.get("model_name").and_then(Value::as_str) {
                    out.push(CatalogEntry {
                        model_type: *mt,
                        model_name: name.to_string(),
                        is_builtin: true,
                        raw: parsed,
                    });
                }
            }
            _ => {}
        }
    }
    Ok(out)
}
