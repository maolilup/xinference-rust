use serde_json::{json, Map, Value};

use crate::replica_supervisor::SupervisorError;

/// In-place reloadable parameters without replacing the underlying engine process.
pub const HOT_RELOAD_FIELDS: &[&str] = &["reasoning_content"];

const IMAGE_LIMIT_ALLOWED_KEYS: &[&str] = &["image", "video", "audio"];

/// Engine-specific reload parameter schema (`vllm` / `sglang`) matching `weight_cache.py`.
pub fn engine_reload_fields(engine: Option<&str>) -> Option<&'static [(&'static str, &'static str)]> {
    let eng = engine?.trim().to_ascii_lowercase();
    match eng.as_str() {
        "vllm" => Some(&[
            ("reasoning_content", "bool"),
            ("limit_mm_per_prompt", "image_limits"),
            ("max_num_seqs", "positive_int"),
            ("max_num_batched_tokens", "positive_int"),
            ("max_model_len", "positive_int"),
            ("gpu_memory_utilization", "fraction"),
            ("enforce_eager", "bool"),
        ]),
        "sglang" => Some(&[
            ("reasoning_content", "bool"),
            ("limit_mm_data_per_request", "image_limits"),
            ("max_running_requests", "positive_int"),
            ("max_prefill_tokens", "positive_int"),
            ("context_length", "positive_int"),
            ("chunked_prefill_size", "chunk_size"),
            ("mem_fraction_static", "fraction"),
            ("disable_cuda_graph", "bool"),
            ("cuda_graph_max_bs_decode", "positive_int"),
            ("cuda_graph_max_bs_prefill", "positive_int"),
            ("schedule_conservativeness", "positive_number"),
        ]),
        _ => None,
    }
}

#[derive(Debug, Clone)]
pub struct ValidatedReloadRequest {
    pub model_config: Map<String, Value>,
    pub drain_timeout: f64,
    pub is_hot_only: bool,
}

/// Validate `POST /v1/models/{uid}/reload` request payload matching `restful_api.py#L2264`
/// and `weight_cache.py#L180` while enforcing server-owned interpreter boundaries.
pub fn validate_reload_payload(
    engine: Option<&str>,
    body: &Value,
) -> Result<ValidatedReloadRequest, SupervisorError> {
    let obj = body
        .as_object()
        .ok_or_else(|| SupervisorError::BadRequest("Invalid reload payload; expected object".into()))?;

    for key in obj.keys() {
        if !matches!(
            key.as_str(),
            "model_config" | "drain_timeout" | "python_executable"
        ) {
            return Err(SupervisorError::BadRequest(format!(
                "Unknown reload parameter `{key}`"
            )));
        }
    }

    if let Some(py_exe) = obj.get("python_executable") {
        if !py_exe.is_null() {
            return Err(SupervisorError::BadRequest(
                "Client-supplied `python_executable` is forbidden; interpreter selection is strictly server-owned."
                    .into(),
            ));
        }
    }

    let drain_timeout = match obj.get("drain_timeout") {
        None | Some(Value::Null) => 300.0,
        Some(Value::Number(n)) => {
            let v = n.as_f64().ok_or_else(|| {
                SupervisorError::BadRequest("drain_timeout must be a finite number".into())
            })?;
            if !v.is_finite() || v <= 0.0 || v > 3600.0 {
                return Err(SupervisorError::BadRequest(
                    "drain_timeout must satisfy 0 < drain_timeout <= 3600".into(),
                ));
            }
            v
        }
        Some(_) => {
            return Err(SupervisorError::BadRequest(
                "drain_timeout must be a number in (0, 3600]".into(),
            ));
        }
    };

    let patch = obj
        .get("model_config")
        .and_then(Value::as_object)
        .filter(|m| !m.is_empty())
        .ok_or_else(|| {
            SupervisorError::BadRequest("model_config must be a non-empty object".into())
        })?;

    let schema = engine_reload_fields(engine).ok_or_else(|| {
        SupervisorError::BadRequest(format!(
            "Parameter reload is not supported for engine `{}` (supported: vllm, sglang)",
            engine.unwrap_or("unknown")
        ))
    })?;

    for (key, val) in patch {
        let Some((_, kind)) = schema.iter().find(|(field, _)| *field == key.as_str()) else {
            let supported: Vec<&str> = schema.iter().map(|(f, _)| *f).collect();
            return Err(SupervisorError::BadRequest(format!(
                "{key} cannot be changed while reusing weights. Supported parameters: {}",
                supported.join(", ")
            )));
        };
        if !validate_field_value(kind, val) {
            return Err(SupervisorError::BadRequest(format!(
                "Invalid value for {key}: expected {kind}"
            )));
        }
    }

    let is_hot_only = patch
        .keys()
        .all(|k| HOT_RELOAD_FIELDS.contains(&k.as_str()));

    Ok(ValidatedReloadRequest {
        model_config: patch.clone(),
        drain_timeout,
        is_hot_only,
    })
}

fn validate_field_value(kind: &str, value: &Value) -> bool {
    match kind {
        "bool" => value.is_boolean(),
        "image_limits" => {
            let Some(map) = value.as_object() else {
                return false;
            };
            if !map.contains_key("image") {
                return false;
            }
            for (k, v) in map {
                if !IMAGE_LIMIT_ALLOWED_KEYS.contains(&k.as_str()) {
                    return false;
                }
                let Some(int_v) = v.as_i64() else {
                    return false;
                };
                if v.is_f64() || int_v < 0 {
                    return false;
                }
                if k == "image" && int_v <= 0 {
                    return false;
                }
            }
            true
        }
        "positive_int" | "chunk_size" => {
            if value.is_f64() {
                return false;
            }
            let Some(v) = value.as_i64() else {
                return false;
            };
            v > 0 || (kind == "chunk_size" && v == -1)
        }
        "fraction" | "positive_number" => {
            let Some(v) = value.as_f64() else {
                return false;
            };
            v.is_finite() && v > 0.0 && (kind != "fraction" || v <= 1.0)
        }
        _ => false,
    }
}

pub fn extract_replica_engine_config(
    engine: Option<&str>,
    kwargs: &Map<String, Value>,
) -> Map<String, Value> {
    let mut out = Map::new();
    let Some(schema) = engine_reload_fields(engine) else {
        return out;
    };
    for (field, _) in schema {
        if let Some(val) = kwargs.get(*field) {
            if !val.is_null() {
                out.insert((*field).to_string(), val.clone());
            }
        }
    }
    out
}

pub fn build_reload_config_response(
    engine: Option<&str>,
    replica_rows: &[(String, Map<String, Value>)],
) -> Value {
    let eng_norm = engine.map(|e| e.trim().to_ascii_lowercase());
    let Some(schema) = engine_reload_fields(eng_norm.as_deref()) else {
        return json!({
            "enabled": false,
            "engine": eng_norm,
            "engine_version": Value::Null,
            "parameters": {},
            "hot_parameters": [],
            "model_config": {},
            "can_upgrade_environment": false,
        });
    };

    let mut params_map = Map::new();
    let mut hot_params = Vec::new();
    for (field, kind) in schema {
        params_map.insert((*field).to_string(), Value::String((*kind).to_string()));
        if HOT_RELOAD_FIELDS.contains(field) {
            hot_params.push(Value::String((*field).to_string()));
        }
    }

    if replica_rows.len() <= 1 {
        let cfg = replica_rows
            .first()
            .map(|(_, c)| Value::Object(c.clone()))
            .unwrap_or_else(|| json!({}));
        return json!({
            "enabled": true,
            "engine": eng_norm,
            "engine_version": Value::Null,
            "parameters": params_map,
            "hot_parameters": hot_params,
            "model_config": cfg,
            "can_upgrade_environment": false,
        });
    }

    let mut shared = Map::new();
    let mut mixed = Vec::new();
    for (field, kind) in schema {
        let first_val = replica_rows[0].1.get(*field);
        let all_match = replica_rows
            .iter()
            .skip(1)
            .all(|(_, cfg)| cfg.get(*field) == first_val);
        if all_match {
            if let Some(val) = first_val {
                shared.insert((*field).to_string(), val.clone());
            }
        } else {
            if *kind == "image_limits" {
                let first_img = first_val
                    .and_then(Value::as_object)
                    .and_then(|m| m.get("image"))
                    .and_then(Value::as_i64);
                let img_match = first_img.is_some()
                    && replica_rows.iter().skip(1).all(|(_, cfg)| {
                        cfg.get(*field)
                            .and_then(Value::as_object)
                            .and_then(|m| m.get("image"))
                            .and_then(Value::as_i64)
                            == first_img
                    });
                if img_match {
                    shared.insert((*field).to_string(), json!({ "image": first_img.unwrap() }));
                    continue;
                }
            }
            if replica_rows.iter().any(|(_, cfg)| cfg.contains_key(*field)) {
                mixed.push(Value::String((*field).to_string()));
            }
        }
    }

    let rep_views: Vec<Value> = replica_rows
        .iter()
        .map(|(rep_uid, cfg)| {
            json!({
                "replica_uid": rep_uid,
                "enabled": true,
                "engine": eng_norm,
                "engine_version": Value::Null,
                "model_config": cfg,
            })
        })
        .collect();

    json!({
        "enabled": true,
        "engine": eng_norm,
        "engine_version": Value::Null,
        "parameters": params_map,
        "hot_parameters": hot_params,
        "model_config": shared,
        "mixed_parameters": mixed,
        "can_upgrade_environment": false,
        "replicas": rep_views,
    })
}

pub fn update_reload_progress_fields(status: &mut Map<String, Value>, active: bool) {
    let Some(replicas) = status.get("replicas").and_then(Value::as_array).cloned() else {
        return;
    };
    let total = replicas.len();
    let completed = replicas
        .iter()
        .filter(|r| r.get("status").and_then(Value::as_str) == Some("ready"))
        .count();
    let all_reused = completed == total
        && total > 0
        && replicas
            .iter()
            .all(|r| r.get("weights_reused").and_then(Value::as_bool) == Some(true));

    status.insert("completed_replicas".into(), json!(completed));
    status.insert("replica_count".into(), json!(total));
    status.insert("weights_reused".into(), json!(all_reused));

    let failed = replicas
        .iter()
        .find(|r| r.get("status").and_then(Value::as_str) == Some("error"));

    if let Some(fail_row) = failed {
        if status.get("status").and_then(Value::as_str) != Some("cancelled") {
            let err_msg = fail_row
                .get("error")
                .and_then(Value::as_str)
                .unwrap_or("Reload failed");
            let rep_uid = fail_row
                .get("replica_uid")
                .and_then(Value::as_str)
                .unwrap_or("");
            let formatted = if total > 1 {
                format!("Replica {rep_uid}: {err_msg}")
            } else {
                err_msg.to_string()
            };
            status.insert("stage".into(), json!("error"));
            status.insert("error".into(), json!(formatted));
            if !active {
                status.insert("status".into(), json!("error"));
            }
            if let Some(restored) = fail_row.get("restored").and_then(Value::as_bool) {
                status.insert("restored".into(), json!(completed == 0 && restored));
            }
        }
    }

    if status.get("status").and_then(Value::as_str) == Some("error") {
        let updated_reps: Vec<Value> = replicas
            .into_iter()
            .map(|mut r| {
                if r.get("status").and_then(Value::as_str) == Some("queued") {
                    if let Some(obj) = r.as_object_mut() {
                        obj.insert("status".into(), json!("skipped"));
                        obj.insert("stage".into(), json!("skipped"));
                    }
                }
                r
            })
            .collect();
        status.insert("replicas".into(), Value::Array(updated_reps));
    }

    let is_partial = matches!(
        status.get("status").and_then(Value::as_str),
        Some("error" | "cancelled")
    ) && completed > 0
        && completed < total;
    status.insert("partial".into(), json!(is_partial));
}
