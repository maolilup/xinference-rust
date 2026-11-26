use std::collections::HashMap;

use serde_json::{json, Value};

use crate::builtin_catalog::CatalogEntry;
use crate::model_type::ModelType;
use crate::version_builder::extract_quantizations;

pub(crate) fn resolve_engines(
    mt: ModelType,
    matching: &[&CatalogEntry],
) -> HashMap<String, Vec<Value>> {
    let mut engines: HashMap<String, Vec<Value>> = HashMap::new();
    for entry in matching {
        if let Some(specs) = entry.raw.get("model_specs").and_then(Value::as_array) {
            for spec in specs {
                let format = spec
                    .get("model_format")
                    .and_then(Value::as_str)
                    .unwrap_or("pytorch");
                let size = spec.get("model_size_in_billions").cloned();
                let quants = extract_quantizations(spec);
                for eng in infer_engines_for_format(mt, format) {
                    engines.entry((*eng).to_string()).or_default().push(json!({
                        "model_name": entry.model_name,
                        "model_format": format,
                        "model_size_in_billions": size,
                        "quantizations": quants,
                    }));
                }
            }
        } else {
            let eng = entry
                .raw
                .get("engine")
                .and_then(Value::as_str)
                .unwrap_or("default")
                .to_string();
            let format = entry
                .raw
                .get("model_format")
                .and_then(Value::as_str)
                .unwrap_or("pytorch");
            engines.entry(eng).or_default().push(json!({
                "model_name": entry.model_name,
                "model_format": format,
            }));
        }
    }
    engines
}

fn infer_engines_for_format(mt: ModelType, format: &str) -> &'static [&'static str] {
    match mt {
        ModelType::Llm => match format {
            "ggufv2" | "ggmlv3" => &["llama.cpp"],
            "mlx" => &["MLX"],
            "awq" | "gptq" | "fp4" | "fp8" => &["vLLM", "SGLang", "Transformers"],
            _ => &["Transformers", "vLLM", "SGLang"],
        },
        ModelType::Embedding => match format {
            "ggufv2" => &["llama.cpp"],
            _ => &["sentence_transformers", "flag", "vLLM"],
        },
        ModelType::Rerank => &["sentence_transformers", "flag", "vLLM"],
        ModelType::Image | ModelType::Video => &["diffusers"],
        ModelType::Audio | ModelType::World | ModelType::Flexible => &["default"],
    }
}
