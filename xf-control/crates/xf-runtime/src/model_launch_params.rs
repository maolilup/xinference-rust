use serde_json::{json, Map, Value};

use crate::replica_supervisor::LaunchModelRequest;

// These options are owned by the supervisor or provisioner. The upstream
// worker does not forward them to model constructors as engine kwargs.
const CONTROL_PLANE_KEYS: &[&str] = &[
    "n_gpu",
    "gpu_idx",
    "exclusive_gpu",
    "enable_virtual_env",
    "virtual_env_packages",
    "virtual_env_find_links",
    "virtual_env_index_url",
    "virtual_env_extra_index_urls",
];

pub(crate) fn uses_upstream_engine_default(model_type: &str) -> bool {
    ["audio", "image", "video", "world"]
        .iter()
        .any(|kind| model_type.eq_ignore_ascii_case(kind))
}

pub(crate) fn effective_model_engine<'a>(
    model_type: &str,
    engine: Option<&'a str>,
) -> Option<&'a str> {
    engine.map(str::trim).filter(|engine| {
        !engine.is_empty()
            && !(uses_upstream_engine_default(model_type) && engine.eq_ignore_ascii_case("default"))
    })
}

pub(crate) fn build_load_model_params(
    model_uid: &str,
    req: &LaunchModelRequest,
    effective_engine: Option<&str>,
    base_kwargs: &Map<String, Value>,
    enable_virtual_env: bool,
) -> Value {
    let mut kwargs = base_kwargs.clone();
    kwargs.retain(|key, _| !CONTROL_PLANE_KEYS.contains(&key.as_str()));
    kwargs.insert("enable_virtual_env".into(), enable_virtual_env.into());
    if req.model_type.eq_ignore_ascii_case("video")
        && effective_engine.is_some_and(|engine| engine.eq_ignore_ascii_case("mlx"))
    {
        if let Some(packages) = base_kwargs.get("virtual_env_packages") {
            kwargs.insert("_xinference_virtual_env_packages".into(), packages.clone());
        }
    }
    // Preserve explicit paths and let the adapter enforce upstream cache trust rules.
    json!({
        "model_uid": model_uid,
        "model_type": req.model_type,
        "model_name": req.model_name,
        "model_engine": effective_engine,
        "model_format": req.model_format,
        "model_size_in_billions": req.model_size_in_billions,
        "quantization": req.quantization,
        "download_hub": req.download_hub,
        "model_path": req.model_path,
        "kwargs": kwargs,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_legacy_default_engine_for_media_only() {
        for kind in ["image", "video", "audio", "world"] {
            assert_eq!(effective_model_engine(kind, Some(" Default ")), None);
            assert_eq!(effective_model_engine(kind, Some("PyTorch")), Some("PyTorch"));
        }
        assert_eq!(effective_model_engine("flexible", Some("default")), Some("default"));
    }

    #[test]
    fn worker_kwargs_include_the_effective_venv_flag_and_exclude_routing_options() {
        for kind in ["LLM", "audio", "embedding", "rerank", "image", "video", "world", "flexible"] {
            let req = LaunchModelRequest::from_json_value(&json!({
                "model_type": kind, "model_name": "fixture", "n_gpu": 1,
                "exclusive_gpu": true, "virtual_env_packages": ["some-package"],
                "torch_dtype": "bfloat16"
            })).unwrap();
            let mut kwargs = req.extra_kwargs.clone();
            kwargs.insert("n_gpu".into(), 1.into()); // Replica engine_config may also contain it.
            let payload = build_load_model_params("uid", &req, None, &kwargs, false);
            assert_eq!(payload["kwargs"], json!({"torch_dtype": "bfloat16", "enable_virtual_env": false}));
            if kind == "video" {
                let payload = build_load_model_params("uid", &req, Some("MLX"), &kwargs, true);
                assert_eq!(payload["kwargs"]["_xinference_virtual_env_packages"], json!(["some-package"]));
            }
        }
    }
}
