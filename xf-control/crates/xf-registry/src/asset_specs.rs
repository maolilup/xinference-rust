use serde_json::{json, Value};

use crate::builtin_catalog::CatalogEntry;
use crate::model_type::ModelType;

pub(crate) fn has_asset_specs(model_type: ModelType) -> bool {
    matches!(model_type, ModelType::Audio | ModelType::Image)
}

fn asset_cache_name(entry: &CatalogEntry) -> String {
    let raw = &entry.raw;
    let explicit_name = raw["cache_name"].as_str().filter(|name| !name.is_empty());
    let mut name = explicit_name.unwrap_or(&entry.model_name).to_owned();
    if entry.model_type == ModelType::Image {
        for suffix in [&raw["model_format"], &raw["quantization"]]
            .into_iter()
            .filter_map(Value::as_str)
            .filter(|suffix| !suffix.is_empty())
        {
            name.push('-');
            name.push_str(suffix);
        }
    }
    name
}

pub(crate) fn build_asset_specs(entry: &CatalogEntry) -> Vec<Value> {
    let raw = &entry.raw;
    if let Some(specs) = raw["model_specs"].as_array().filter(|specs| !specs.is_empty()) {
        return specs.clone();
    }
    let cache_name = asset_cache_name(entry);
    let spec = |hub: Value, source: &Value| {
        json!({
            "cache_name": cache_name,
            "model_format": raw["model_format"].as_str().unwrap_or("pytorch"),
            "model_engine": raw["engine"],
            "quantization": raw["quantization"].as_str().unwrap_or("none"),
            "model_hub": hub,
            "model_id": source["model_id"],
        })
    };
    if let Some(sources) = raw["model_src"].as_object().filter(|sources| !sources.is_empty()) {
        sources.iter().map(|(hub, source)| spec(json!(hub), source)).collect()
    } else {
        vec![spec(raw["model_hub"].clone(), raw)]
    }
}
