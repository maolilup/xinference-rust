use std::fs;
use std::path::{Component, Path};

use serde_json::Value;
use xf_registry::RegistryFacade;

pub(super) fn registered_gguf_is_ready(registry: &RegistryFacade, row: &Value) -> bool {
    if row["model_type"] != "LLM" || row["model_format"] != "ggufv2" {
        return true;
    }
    let (Some(path), Some(model_name), Some(quantization)) = (
        row["path"].as_str(),
        row["model_name"].as_str(),
        row["quantization"].as_str(),
    ) else {
        return true;
    };
    let Ok(model) = registry.get_model_registration("LLM", model_name) else {
        return true;
    };
    let Some(specs) = model["model_specs"].as_array() else {
        return true;
    };
    let matching = specs.iter().filter(|spec| {
        spec["model_format"] == "ggufv2"
            && spec["model_size_in_billions"] == row["model_size_in_billions"]
    });
    let mut matches = matching
        .filter_map(|spec| gguf_artifact_is_ready(Path::new(path), spec, quantization))
        .peekable();
    // Older cache directories may predate the currently registered version.
    matches.peek().is_none() || matches.any(|ready| ready)
}

pub(super) fn gguf_artifact_is_ready(root: &Path, spec: &Value, quantization: &str) -> Option<bool> {
    let sources = spec["model_src"]
        .as_object()
        .into_iter()
        .flat_map(|sources| sources.values());
    let mut readiness = None;
    for source in std::iter::once(spec).chain(sources) {
        if source["quantizations"]
            .as_array()
            .is_some_and(|quants| !quants.iter().any(|quant| quant == quantization))
            || source["quantization"]
                .as_str()
                .is_some_and(|quant| quant != quantization)
        {
            continue;
        }
        let matches = if let (Some(template), Some(parts)) = (
            source["model_file_name_split_template"].as_str(),
            source["quantization_parts"][quantization]
                .as_array()
                .filter(|parts| !parts.is_empty()),
        ) {
            parts.iter().all(|part| {
                let part = part.as_str().map_or_else(|| part.to_string(), String::from);
                let file = template
                    .replace("{quantization}", quantization)
                    .replace("{part}", &part);
                nonempty_file(root, &file)
            })
        } else if let Some(template) = source["model_file_name_template"].as_str() {
            let file = template.replace("{quantization}", quantization);
            nonempty_file(root, "model.bin") || nonempty_file(root, &file)
        } else {
            continue;
        };
        if matches {
            return Some(true);
        }
        readiness = Some(false);
    }
    readiness
}

fn nonempty_file(root: &Path, file: &str) -> bool {
    let file = Path::new(file);
    if !file.components().all(|c| matches!(c, Component::Normal(_))) {
        return false;
    }
    fs::metadata(root.join(file)).is_ok_and(|meta| meta.is_file() && meta.len() > 0)
}
