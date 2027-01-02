use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Component, Path, PathBuf};

use serde_json::{json, Value};
use xf_store::DownloadTaskRecord;

const LLM_FORMATS: &[&str] = &[
    "ggufv2", "pytorch", "gptq", "awq", "mlx", "fp4", "fp8", "bnb", "ggmlv3",
];
const SOURCE_RECORD_DIR: &str = ".model-sources";

pub(super) struct DownloadIndex<'a>(HashMap<String, &'a DownloadTaskRecord>);

impl<'a> DownloadIndex<'a> {
    pub(super) fn new(tasks: &'a [DownloadTaskRecord]) -> Self {
        let mut index: HashMap<String, &DownloadTaskRecord> = HashMap::new();
        for task in tasks {
            if let Some(version) = task.model_version.as_deref() {
                let version = cache_version_directory(version).to_lowercase();
                let current = index.entry(version).or_insert(task);
                if task.updated_at > current.updated_at {
                    *current = task;
                }
            }
        }
        Self(index)
    }

    pub(super) fn get(&self, cache_directory: &str) -> Option<&'a DownloadTaskRecord> {
        self.0.get(&cache_directory.to_lowercase()).copied()
    }
}

struct LlmVersion<'a> {
    name: &'a str,
    format: &'a str,
    size: &'a str,
    quantization: &'a str,
}

fn llm_version_from_directory(name: &str) -> Option<LlmVersion<'_>> {
    LLM_FORMATS.iter().find_map(|format| {
        let (name, size_and_quantization) = name.rsplit_once(&format!("-{format}-"))?;
        let (size, quantization) = size_and_quantization.split_once("b-")?;
        if size.is_empty()
            || !size.bytes().all(|ch| ch.is_ascii_digit() || ch == b'_')
            || quantization.is_empty()
        {
            return None;
        }
        Some(LlmVersion {
            name,
            format,
            size,
            quantization,
        })
    })
}

pub(super) fn cache_version_directory(version: &str) -> String {
    let parts: Vec<_> = version.rsplitn(4, "--").collect();
    match parts.as_slice() {
        [q, format, size, name] if LLM_FORMATS.contains(format) && size.ends_with('B') => {
            format!(
                "{}-{format}-{}b-{q}",
                name.replace('.', "_"),
                size.trim_end_matches('B')
            )
        }
        _ => version.to_string(),
    }
}

pub(super) fn cache_row(
    path: &Path,
    name: &str,
    read_only: bool,
    worker_address: &str,
    task: Option<&DownloadTaskRecord>,
) -> Option<Value> {
    let llm = llm_version_from_directory(name);
    let bytes = inspect_ready_cache(path, name, task, true)?;

    let real_path = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let model_name = task
        .map(|task| task.model_name.as_str())
        .or_else(|| llm.as_ref().map(|llm| llm.name))
        .unwrap_or(name);
    let model_type = task
        .map(|task| task.model_type.as_str())
        .or_else(|| llm.as_ref().map(|_| "LLM"));
    let version = llm.as_ref().map(|llm| {
        format!(
            "{model_name}--{}B--{}--{}",
            llm.size, llm.format, llm.quantization
        )
    });
    let field = |key| {
        task.and_then(|task| task.payload.get(key))
            .filter(|v| !v.is_null())
            .cloned()
    };
    let format = field("model_format").or_else(|| llm.as_ref().map(|llm| json!(llm.format)));
    let size = field("model_size_in_billions").or_else(|| {
        llm.as_ref().map(|llm| {
            llm.size
                .parse::<u64>()
                .map_or_else(|_| json!(llm.size), |size| json!(size))
        })
    });
    let quantization =
        field("quantization").or_else(|| llm.as_ref().map(|llm| json!(llm.quantization)));
    Some(json!({
        "model_name": model_name,
        "model_type": model_type,
        "model_engine": task.and_then(|task| task.model_engine.as_ref()),
        "model_size_in_billions": size,
        "model_format": format,
        "quantization": quantization,
        "model_version": version.as_deref().unwrap_or(name),
        "cache_status": true,
        "model_file_location": path.to_string_lossy(),
        "path": path.to_string_lossy(),
        "real_path": real_path.to_string_lossy(),
        "actor_ip_address": worker_address,
        "size_bytes": bytes,
        "read_only": read_only,
    }))
}

pub(super) fn inspect_ready_cache(
    path: &Path,
    name: &str,
    task: Option<&DownloadTaskRecord>,
    measure_size: bool,
) -> Option<u64> {
    if task.is_some_and(|task| task.status != "completed") || !source_record_is_ready(path, name) {
        return None;
    }
    let format = llm_version_from_directory(name).map(|version| version.format);
    let inventory = CacheInventory::read(path, format, measure_size);
    if inventory.incomplete {
        return None;
    }
    let files = task
        .and_then(|task| task.download_files.as_array())
        .filter(|files| !files.is_empty());
    let ready = files.map_or(inventory.has_weights, |files| {
        files.iter().all(|file| task_file_is_ready(path, file))
    });
    ready.then_some(inventory.bytes)
}

fn relative_file(root: &Path, name: &str) -> Option<PathBuf> {
    let name = Path::new(name);
    if name.as_os_str().is_empty() || !name.components().all(|c| matches!(c, Component::Normal(_)))
    {
        return None;
    }
    Some(root.join(name))
}

fn task_file_is_ready(root: &Path, file: &Value) -> bool {
    file["path"]
        .as_str()
        .and_then(|name| relative_file(root, name))
        .and_then(|path| fs::metadata(path).ok())
        .is_some_and(|meta| {
            meta.is_file()
                && file["total_bytes"]
                    .as_u64()
                    .is_some_and(|size| meta.len() == size)
        })
}

fn source_record_is_ready(path: &Path, directory: &str) -> bool {
    let Some(root) = path.parent() else {
        return false;
    };
    let record = root
        .join(SOURCE_RECORD_DIR)
        .join(format!("{directory}.json"));
    match fs::read(record) {
        Err(err) => err.kind() == std::io::ErrorKind::NotFound,
        Ok(bytes) => serde_json::from_slice::<Value>(&bytes)
            .ok()
            .and_then(|v| v.as_object().cloned())
            .is_some_and(|files| {
                !files.is_empty()
                    && files.iter().all(|(name, source)| {
                        source["model_hub"].is_string()
                            && (name == "."
                                || relative_file(path, name).is_some_and(|p| p.is_file()))
                    })
            }),
    }
}

#[derive(Default)]
struct CacheInventory {
    bytes: u64,
    has_weights: bool,
    incomplete: bool,
}

impl CacheInventory {
    fn read(path: &Path, model_format: Option<&str>, measure_size: bool) -> Self {
        let mut inventory = Self::default();
        visit_files(path, |entry, metadata| {
            let Some(name) = entry
                .file_name()
                .and_then(|name| name.to_str())
                .map(str::to_ascii_lowercase)
            else {
                return;
            };
            if name.ends_with(".part") || name.ends_with(".incomplete") {
                inventory.incomplete = true;
                return;
            }
            if let Some(metadata) = metadata {
                if measure_size {
                    inventory.bytes = inventory.bytes.saturating_add(metadata.len());
                }
                if name.ends_with(".safetensors.index.json") || name.ends_with(".bin.index.json") {
                    inventory.incomplete |= !shard_index_is_ready(entry);
                }
                inventory.has_weights |= metadata.len() != 0
                    && is_weight(&name)
                    && (model_format != Some("ggufv2")
                        || name.ends_with(".gguf")
                        || name == "model.bin");
            } else if is_weight(&name) {
                inventory.incomplete = true;
            }
        });
        inventory
    }
}

fn is_weight(name: &str) -> bool {
    let is_weight_extension = [
        ".gguf",
        ".safetensors",
        ".bin",
        ".pt",
        ".pth",
        ".ckpt",
        ".onnx",
        ".npz",
        ".pdparams",
        ".tflite",
    ]
    .iter()
    .any(|extension| name.ends_with(extension));
    is_weight_extension && !name.starts_with("mmproj") && !name.starts_with("projector")
}

fn shard_index_is_ready(path: &Path) -> bool {
    let Some(parent) = path.parent() else {
        return false;
    };
    fs::read(path)
        .ok()
        .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok())
        .is_some_and(|index| {
            index["weight_map"].as_object().is_some_and(|map| {
                !map.is_empty()
                    && map.values().all(|file| {
                        file.as_str()
                            .and_then(|name| relative_file(parent, name))
                            .is_some_and(|p| {
                                fs::metadata(p).is_ok_and(|meta| meta.is_file() && meta.len() > 0)
                            })
                    })
            })
        })
}

// A normal Windows directory tree cannot cycle without a reparse point.
// FindFirstFile already supplied sizes. Avoid opening every directory a second
// time to canonicalize it. Restart with the link-aware walker on any junction.
#[cfg(windows)]
fn plain_tree_size(root: &Path) -> Option<u64> {
    use std::os::windows::fs::MetadataExt;
    const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x400;

    let mut bytes = 0u64;
    let mut dirs = vec![root.to_path_buf()];
    while let Some(dir) = dirs.pop() {
        for entry in fs::read_dir(dir).ok()? {
            let entry = entry.ok()?;
            let meta = entry.metadata().ok()?;
            if meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
                return None;
            }
            if meta.is_dir() {
                dirs.push(entry.path());
            } else if meta.is_file() {
                bytes = bytes.saturating_add(meta.len());
            }
        }
    }
    Some(bytes)
}

pub(super) fn dir_size_bytes(path: &Path) -> u64 {
    #[cfg(windows)]
    if let Some(bytes) = plain_tree_size(path) {
        return bytes;
    }
    let mut bytes = 0u64;
    visit_files(path, |_, metadata| {
        if let Some(metadata) = metadata {
            bytes = bytes.saturating_add(metadata.len());
        }
    });
    bytes
}

fn visit_files(path: &Path, mut visit: impl FnMut(&Path, Option<fs::Metadata>)) {
    let mut dirs = vec![path.to_path_buf()];
    let mut visited = HashSet::new();
    while let Some(dir) = dirs.pop() {
        let Ok(real_path) = fs::canonicalize(&dir) else {
            continue;
        };
        if !visited.insert(real_path) {
            continue;
        }
        if let Ok(entries) = fs::read_dir(dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                // On Windows the directory enumeration already holds this metadata.
                // Resolve links separately so their target size and cycle handling stay intact.
                let metadata = entry.metadata().and_then(|metadata| {
                    if metadata.is_symlink() {
                        fs::metadata(&path)
                    } else {
                        Ok(metadata)
                    }
                });
                match metadata {
                    Ok(meta) if meta.is_dir() => dirs.push(path),
                    Ok(meta) if meta.is_file() => visit(&path, Some(meta)),
                    Err(_) => visit(&path, None),
                    _ => {}
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    use std::os::unix::fs::{symlink as symlink_dir, symlink as symlink_file};
    #[cfg(windows)]
    use std::os::windows::fs::{symlink_dir, symlink_file};

    #[cfg(windows)]
    #[test]
    fn venv_inventory_refreshes_nested_files_without_stale_sizes() {
        let temp = tempfile::tempdir().unwrap();
        let dir = temp.path().join("Lib/site-packages");
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("file"), b"data").unwrap();
        assert_eq!(plain_tree_size(temp.path()), Some(4));
        fs::write(dir.join("file"), b"small").unwrap();
        assert_eq!(dir_size_bytes(temp.path()), 5);
    }

    #[cfg(any(unix, windows))]
    #[test]
    fn cache_inventory_counts_linked_weights_and_terminates_directory_cycles() {
        let temp = tempfile::tempdir().unwrap();
        let model = temp.path().join("demo-ggufv2-1b-Q4_K_M");
        let target = temp.path().join("weights.gguf");
        fs::create_dir(&model).unwrap();
        fs::write(&target, b"fixture weights").unwrap();
        let link = model.join("model.gguf");
        if let Err(err) = symlink_file(&target, &link) {
            if cfg!(windows) && matches!(err.raw_os_error(), Some(1314)) {
                eprintln!("symlink fixture unavailable: {err}");
                return;
            }
            panic!("failed to create file symlink: {err}");
        }
        symlink_dir(&model, model.join("cycle")).unwrap();
        #[cfg(windows)]
        assert_eq!(plain_tree_size(&model), None);
        assert_eq!(dir_size_bytes(&model), 15);
        let row = cache_row(&model, "demo-ggufv2-1b-Q4_K_M", true, "local", None).unwrap();
        assert_eq!(row["size_bytes"], 15);
        assert_eq!(row["read_only"], true);

        fs::remove_file(&target).unwrap();
        assert!(cache_row(&model, "demo-ggufv2-1b-Q4_K_M", true, "local", None).is_none());
    }
}
