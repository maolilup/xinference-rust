use std::collections::{HashMap, HashSet};
use std::path::PathBuf;

use serde_json::{json, Value};
use xf_registry::{extract_quantizations, ModelType};

use crate::app_state::AppState;
use crate::routes::cache_artifacts::gguf_artifact_is_ready;

pub(super) fn supports_cache_status(model_type: ModelType) -> bool {
    matches!(model_type, ModelType::Llm | ModelType::Audio | ModelType::Image)
}

pub(super) fn annotate_registrations(
    state: &AppState,
    model_type: ModelType,
    registrations: &mut [Value],
) {
    let directories = registrations
        .iter()
        .filter_map(|model| Some((model["model_name"].as_str()?, model["model_specs"].as_array()?)))
        .flat_map(|(name, specs)| {
            specs.iter().flat_map(move |spec| {
                extract_quantizations(spec)
                    .into_iter()
                    .filter_map(move |quant| spec_directory(model_type, name, spec, &quant))
            })
        })
        .collect();
    let paths = ready_paths(state, &directories);
    for model in registrations {
        let Some(name) = model["model_name"].as_str().map(str::to_owned) else {
            continue;
        };
        let Some(specs) = model["model_specs"].as_array_mut() else {
            continue;
        };
        let mut any_cached = false;
        for spec in specs.iter_mut().filter(|spec| spec.is_object()) {
            let quantizations = extract_quantizations(spec);
            let statuses: Vec<bool> = quantizations
                .iter()
                .map(|quant| is_ready(&paths, model_type, &name, spec, quant))
                .collect();
            any_cached |= statuses.iter().any(|&ready| ready);
            spec["cache_status"] = match statuses.as_slice() {
                [ready] => json!(ready),
                _ => json!(statuses),
            };
            if model_type == ModelType::Llm && !spec["quantization"].is_string() {
                spec["quantizations"] = json!(quantizations);
            }
        }
        if model.get("cache_status").is_some() {
            model["cache_status"] = json!(any_cached);
        }
    }
}

pub(super) fn annotate_versions(
    state: &AppState,
    model_type: ModelType,
    registration: &Value,
    versions: &mut [Value],
) {
    let Some(name) = registration["model_name"].as_str() else {
        return;
    };
    let Some(specs) = registration["model_specs"].as_array() else {
        return;
    };
    let directories = versions
        .iter()
        .filter_map(|version| version_directory(model_type, name, version))
        .collect();
    let paths = ready_paths(state, &directories);
    for version in versions {
        let cached = version_directory(model_type, name, version)
            .and_then(|directory| paths.get(&directory))
            .is_some_and(|directories| {
                if model_type != ModelType::Llm || version["model_format"] != "ggufv2" {
                    return true;
                }
                let quant = version["quantization"].as_str().unwrap_or("none");
                specs.iter().any(|spec| {
                    spec["model_format"] == "ggufv2"
                        && spec["model_size_in_billions"] == version["model_size_in_billions"]
                        && extract_quantizations(spec).iter().any(|value| value == quant)
                        && directories.iter().any(|path| {
                            gguf_artifact_is_ready(path, spec, quant).unwrap_or(true)
                        })
                })
            });
        version["cache_status"] = json!(cached);
    }
}

fn ready_paths(
    state: &AppState,
    directories: &HashSet<String>,
) -> HashMap<String, Vec<PathBuf>> {
    if directories.is_empty() {
        return HashMap::new();
    }
    let downloads = state.downloads.store().list_all();
    if let Err(err) = &downloads {
        tracing::warn!(%err, "Could not verify writable model cache status");
    }
    state
        .maintenance
        .ready_cache_paths(directories, downloads.as_deref().ok())
}

fn spec_directory(
    model_type: ModelType,
    model_name: &str,
    spec: &Value,
    quant: &str,
) -> Option<String> {
    if model_type == ModelType::Llm {
        let format = spec["model_format"].as_str().unwrap_or("pytorch");
        let size = &spec["model_size_in_billions"];
        let size = size
            .as_str()
            .map(str::to_owned)
            .or_else(|| size.is_number().then(|| size.to_string()))?;
        Some(format!(
            "{}-{format}-{}b-{quant}",
            model_name.replace('.', "_"),
            size.replace('.', "_"),
        ))
    } else {
        let name = spec["cache_name"].as_str().unwrap_or(model_name);
        Some(name.replace('.', "_"))
    }
}

fn version_directory(model_type: ModelType, model_name: &str, version: &Value) -> Option<String> {
    if model_type == ModelType::Llm {
        spec_directory(model_type, model_name, version, version["quantization"].as_str()?)
    } else {
        Some(version["model_version"].as_str()?.replace('.', "_"))
    }
}

fn is_ready(
    paths: &HashMap<String, Vec<PathBuf>>,
    model_type: ModelType,
    model_name: &str,
    spec: &Value,
    quant: &str,
) -> bool {
    spec_directory(model_type, model_name, spec, quant)
        .and_then(|directory| paths.get(&directory))
        .is_some_and(|paths| {
            model_type != ModelType::Llm
                || spec["model_format"] != "ggufv2"
                || paths
                    .iter()
                    .any(|path| gguf_artifact_is_ready(path, spec, quant).unwrap_or(true))
        })
}
