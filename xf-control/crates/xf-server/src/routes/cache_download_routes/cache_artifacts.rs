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
    let mut has_catalog_artifact = false;
    for spec in matching {
        let sources = spec["model_src"]
            .as_object()
            .into_iter()
            .flat_map(|sources| sources.values());
        for source in std::iter::once(spec).chain(sources) {
            if source["quantizations"]
                .as_array()
                .is_some_and(|quants| !quants.contains(&row["quantization"]))
            {
                continue;
            }
            if let Some(split_template) = source["model_file_name_split_template"].as_str() {
                if let Some(parts) = source["quantization_parts"][quantization]
                    .as_array()
                    .filter(|parts| !parts.is_empty())
                {
                    has_catalog_artifact = true;
                    if parts.iter().all(|part| {
                        let part = part.as_str().map_or_else(|| part.to_string(), String::from);
                        let file = split_template
                            .replace("{quantization}", quantization)
                            .replace("{part}", &part);
                        nonempty_file(Path::new(path), &file)
                    }) {
                        return true;
                    }
                    continue;
                }
            }
            if let Some(template) = source["model_file_name_template"].as_str() {
                has_catalog_artifact = true;
                let file = template.replace("{quantization}", quantization);
                if nonempty_file(Path::new(path), "model.bin")
                    || nonempty_file(Path::new(path), &file)
                {
                    return true;
                }
            }
        }
    }
    // Older cache directories may predate the currently registered version.
    !has_catalog_artifact
}

fn nonempty_file(root: &Path, file: &str) -> bool {
    let file = Path::new(file);
    if !file.components().all(|c| matches!(c, Component::Normal(_))) {
        return false;
    }
    fs::metadata(root.join(file)).is_ok_and(|meta| meta.is_file() && meta.len() > 0)
}
