use std::path::Path;

use serde_json::{json, Value};

use crate::builtin_catalog::CatalogEntry;
use crate::custom_storage::path_exists_readonly;

pub(crate) fn build_model_versions(
    matching: &[&CatalogEntry],
    cache_root: Option<&Path>,
) -> Vec<Value> {
    let mut versions = Vec::new();
    for entry in matching {
        if let Some(specs) = entry.raw.get("model_specs").and_then(Value::as_array) {
            for spec in specs {
                let format = spec
                    .get("model_format")
                    .and_then(Value::as_str)
                    .unwrap_or("pytorch");
                let size = spec.get("model_size_in_billions").cloned();
                for q in extract_quantizations(spec) {
                    let ver = if let Some(ref sz) = size {
                        format!("{}-{}-{}-{}", entry.model_name, format, sz, q)
                    } else {
                        format!("{}-{}-{}", entry.model_name, format, q)
                    };
                    versions.push(json!({
                        "model_version": ver,
                        "model_name": entry.model_name,
                        "model_format": format,
                        "model_size_in_billions": size,
                        "quantization": q,
                        "cache_status": path_exists_readonly(cache_root, &ver),
                    }));
                }
            }
        } else {
            let cache_name = entry
                .raw
                .get("cache_name")
                .and_then(Value::as_str)
                .unwrap_or(&entry.model_name);
            let format = entry
                .raw
                .get("model_format")
                .and_then(Value::as_str)
                .unwrap_or("pytorch");
            let engine = entry
                .raw
                .get("engine")
                .and_then(Value::as_str)
                .unwrap_or("default");
            versions.push(json!({
                "model_version": cache_name,
                "model_name": entry.model_name,
                "model_format": format,
                "engine": engine,
                "cache_status": path_exists_readonly(cache_root, cache_name),
            }));
        }
    }
    versions
}

pub fn extract_quantizations(spec: &Value) -> Vec<String> {
    let mut out = declared_quantizations(spec);
    if out.is_empty() {
        out.push("none".to_string());
    }
    out
}

pub(crate) fn declared_quantizations(spec: &Value) -> Vec<String> {
    let mut out = Vec::new();
    if let Some(arr) = spec.get("quantizations").and_then(Value::as_array) {
        for q in arr {
            if let Some(s) = q.as_str() {
                out.push(s.to_string());
            }
        }
    }
    if out.is_empty() {
        if let Some(quantization) = spec.get("quantization").and_then(Value::as_str) {
            out.push(quantization.to_owned());
        }
    }
    if out.is_empty() {
        if let Some(src) = spec.get("model_src").and_then(Value::as_object) {
            for hub in src.values() {
                if let Some(arr) = hub.get("quantizations").and_then(Value::as_array) {
                    for q in arr {
                        if let Some(s) = q.as_str() {
                            if !out.iter().any(|x| x == s) {
                                out.push(s.to_string());
                            }
                        }
                    }
                }
            }
        }
    }
    out
}
