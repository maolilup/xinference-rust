use axum::body::Bytes;
use axum::extract::{Path as AxumPath, Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::Deserialize;
use serde_json::{json, Value};
use xf_runtime::{AddReplicaRequest, LaunchModelRequest, SupervisorError};

use crate::app_state::SharedState;
use crate::auth_guard::{check_model_access, require_auth, MaybePeerAddr};
use crate::runtime_log::RUNTIME_LOG_TARGET;

pub fn supervisor_error_to_response(err: SupervisorError) -> Response {
    let launch_detail = err.model_launch_diagnostic();
    let launch_status = err
        .model_launch_failure_status()
        .and_then(|status| StatusCode::from_u16(status).ok());
    let status = launch_status.unwrap_or_else(|| match &err {
        SupervisorError::ModelNotFound(_) => StatusCode::NOT_FOUND,
        SupervisorError::BadRequest(_) => StatusCode::BAD_REQUEST,
        SupervisorError::Conflict(_) => StatusCode::CONFLICT,
        SupervisorError::ServiceUnavailable(_) => StatusCode::SERVICE_UNAVAILABLE,
        SupervisorError::Cancelled(_) => StatusCode::from_u16(499).unwrap_or(StatusCode::CONFLICT),
        SupervisorError::Runtime(re) => match re {
            xf_runtime::RuntimeError::RemoteError { code, .. }
                if code == "bad_request" || code == "invalid_request_seq" =>
            {
                StatusCode::BAD_REQUEST
            }
            xf_runtime::RuntimeError::RemoteError { code, .. } if code == "replica_busy" => {
                StatusCode::TOO_MANY_REQUESTS
            }
            xf_runtime::RuntimeError::RemoteError { code, .. } if code == "cancelled" => {
                StatusCode::from_u16(499).unwrap_or(StatusCode::CONFLICT)
            }
            xf_runtime::RuntimeError::Timeout(_) => StatusCode::GATEWAY_TIMEOUT,
            _ => StatusCode::INTERNAL_SERVER_ERROR,
        },
    });
    let detail = match status {
        StatusCode::INTERNAL_SERVER_ERROR | StatusCode::SERVICE_UNAVAILABLE => {
            tracing::warn!(target: RUNTIME_LOG_TARGET, %status,
                error_kind = err.diagnostic_kind(), "Model operation failed");
            launch_detail
                .unwrap_or("Model operation failed; see server logs for details")
                .into()
        }
        _ => launch_detail.map_or_else(|| err.to_string(), str::to_owned),
    };
    (status, Json(json!({ "detail": detail }))).into_response()
}

#[cfg(test)]
mod error_tests {
    use super::*;

    #[tokio::test]
    async fn launch_errors_use_fixed_details_and_contract_statuses() {
        for (code, status, expected) in [
            (
                "launch_engine_mismatch",
                StatusCode::BAD_REQUEST,
                "selected engine",
            ),
            (
                "launch_missing_dependency",
                StatusCode::INTERNAL_SERVER_ERROR,
                "import a dependency",
            ),
            (
                "launch_llamacpp_dependency",
                StatusCode::INTERNAL_SERVER_ERROR,
                "xllamacpp",
            ),
            (
                "hub_access_denied",
                StatusCode::SERVICE_UNAVAILABLE,
                "denied download access",
            ),
            (
                "launch_dependency_resolution",
                StatusCode::SERVICE_UNAVAILABLE,
                "could not be resolved",
            ),
            (
                "launch_flash_attention_build",
                StatusCode::SERVICE_UNAVAILABLE,
                "Building flash-attn",
            ),
        ] {
            let response = supervisor_error_to_response(
                xf_runtime::RuntimeError::RemoteError {
                    code: code.to_owned(),
                    message: "unexpected secret token".to_owned(),
                }
                .into(),
            );
            assert_eq!(response.status(), status);
            let bytes = axum::body::to_bytes(response.into_body(), 1024).await.unwrap();
            let body: Value = serde_json::from_slice(&bytes).unwrap();
            let detail = body["detail"].as_str().unwrap();
            assert!(detail.contains(expected), "{detail}");
            assert!(!detail.contains("secret token"), "{detail}");
        }
    }

    #[tokio::test]
    async fn model_download_stall_informs_the_user_with_504() {
        let response = supervisor_error_to_response(
            xf_runtime::RuntimeError::Timeout("model weight download without byte progress").into(),
        );
        assert_eq!(response.status(), StatusCode::GATEWAY_TIMEOUT);
        let bytes = axum::body::to_bytes(response.into_body(), 1024).await.unwrap();
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(body["detail"], "Model weight download timed out without byte progress.");
    }
}

pub async fn list_running_models(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
) -> Response {
    if let Err(resp) = require_auth(&state, "GET", "/v1/models", &headers, peer.0, &["models:list"]) {
        return resp;
    }
    let models = state.supervisor.list_models();
    let gpu_memory = crate::model_gpu_memory::readings(&state);
    let mut data = Vec::with_capacity(models.len());
    for (uid, mut info) in models {
        if let Some(bytes) = gpu_memory.get(&uid) {
            crate::model_gpu_memory::attach(&mut info, &state.bind_addr, bytes);
        }
        let mut obj = serde_json::Map::new();
        obj.insert("id".into(), Value::String(uid));
        obj.insert("object".into(), Value::String("model".into()));
        obj.insert("created".into(), json!(0));
        obj.insert("owned_by".into(), Value::String("xinference".into()));
        if let Some(map) = info.as_object_mut() {
            for (k, v) in map.iter() {
                obj.insert(k.clone(), v.clone());
            }
        }
        data.push(Value::Object(obj));
    }
    Json(json!({ "object": "list", "data": data })).into_response()
}

#[derive(Debug, Deserialize)]
pub struct LaunchQuery {
    #[serde(default = "default_true")]
    pub wait_ready: bool,
}

fn default_true() -> bool {
    true
}

fn validate_server_owned_launch_fields(
    state: &SharedState,
    obj: &serde_json::Map<String, Value>,
) -> Result<(), Response> {
    if !state.supervisor.allows_test_adapter_overrides()
        && (obj.contains_key("adapter_mode") || obj.contains_key("require_xinference_v420"))
    {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(json!({
                "detail": "Client-supplied `adapter_mode` and `require_xinference_v420` are forbidden; runtime verification is strictly server-owned."
            })),
        )
            .into_response());
    }

    if obj.contains_key("virtual_env_dir") || obj.contains_key("model_python_executable") {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(json!({
                "detail": "Client-supplied `virtual_env_dir` and `model_python_executable` are forbidden; interpreter selection is strictly server-owned."
            })),
        )
            .into_response());
    }

    Ok(())
}

struct ParsedModelVersion {
    model_name: String,
    model_size_in_billions: Option<Value>,
    model_format: Option<String>,
    quantization: Option<String>,
    controlnet: Option<String>,
}

/// Parses `model_version` formatted with `--` matching `xinference/core/utils.py#L453`.
fn parse_model_version(model_version: &str, model_type: &str) -> Result<ParsedModelVersion, String> {
    let parts: Vec<&str> = model_version.split("--").collect();
    if model_type == "LLM" {
        if parts.len() != 4 || parts.iter().any(|p| p.is_empty()) {
            return Err(format!(
                "LLM model_version parses failed! model_version: {model_version}"
            ));
        }
        let size_raw = parts[1];
        let Some(size_stripped) = size_raw.strip_suffix('B') else {
            return Err(format!("Cannot parse model_size_in_billions: {size_raw}"));
        };
        let size_val = if size_stripped.contains('_') {
            Value::String(size_stripped.to_string())
        } else {
            let n = size_stripped
                .parse::<i64>()
                .map_err(|_| format!("Cannot parse model_size_in_billions: {size_raw}"))?;
            json!(n)
        };
        return Ok(ParsedModelVersion {
            model_name: parts[0].to_string(),
            model_size_in_billions: Some(size_val),
            model_format: Some(parts[2].to_string()),
            quantization: Some(parts[3].to_string()),
            controlnet: None,
        });
    }
    if matches!(model_type, "embedding" | "rerank" | "world") {
        if parts[0].is_empty() {
            return Err(format!("{model_type} model_version parses failed!"));
        }
        return Ok(ParsedModelVersion {
            model_name: parts[0].to_string(),
            model_size_in_billions: None,
            model_format: None,
            quantization: None,
            controlnet: None,
        });
    }
    if model_type == "image" {
        if !(1..=2).contains(&parts.len()) || parts[0].is_empty() {
            return Err("Image model_version parses failed!".to_string());
        }
        return Ok(ParsedModelVersion {
            model_name: parts[0].to_string(),
            model_size_in_billions: None,
            model_format: None,
            quantization: None,
            controlnet: parts.get(1).filter(|s| !s.is_empty()).map(|s| (*s).to_string()),
        });
    }
    Err(format!("Not supported model_type: {model_type}"))
}

pub async fn launch_model(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    Query(q): Query<LaunchQuery>,
    Json(raw): Json<Value>,
) -> Response {
    if let Err(resp) = require_auth(&state, "POST", "/v1/models", &headers, peer.0, &["models:write"]) {
        return resp;
    }
    let Some(obj) = raw.as_object() else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "detail": "Invalid input. Expected a JSON object." })),
        )
            .into_response();
    };

    if let Err(resp) = validate_server_owned_launch_fields(&state, obj) {
        return resp;
    }

    let req = match LaunchModelRequest::from_json_value(&raw) {
        Ok(r) => r,
        Err(msg) => {
            return (StatusCode::BAD_REQUEST, Json(json!({ "detail": msg }))).into_response();
        }
    };

    match state.supervisor.start_launch_model(req, q.wait_ready).await {
        Ok(model_uid) => {
            tracing::info!(target: RUNTIME_LOG_TARGET, wait_ready = q.wait_ready, "Model launch accepted");
            Json(json!({ "model_uid": model_uid })).into_response()
        }
        Err(e) => supervisor_error_to_response(e),
    }
}

/// `POST /v1/models/instance` (`models:write`).
pub async fn launch_model_by_version(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    Query(q): Query<LaunchQuery>,
    Json(raw): Json<Value>,
) -> Response {
    if let Err(resp) = require_auth(
        &state,
        "POST",
        "/v1/models/instance",
        &headers,
        peer.0,
        &["models:write"],
    ) {
        return resp;
    }
    let Some(obj) = raw.as_object() else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "detail": "Invalid input. Expected a JSON object." })),
        )
            .into_response();
    };

    if let Err(resp) = validate_server_owned_launch_fields(&state, obj) {
        return resp;
    }

    let Some(model_type) = obj
        .get("model_type")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
    else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "detail": "Missing required field `model_type`" })),
        )
            .into_response();
    };
    let Some(model_version) = obj
        .get("model_version")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
    else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "detail": "Missing required field `model_version`" })),
        )
            .into_response();
    };

    let parsed = match parse_model_version(model_version, model_type) {
        Ok(p) => p,
        Err(msg) => {
            return (StatusCode::BAD_REQUEST, Json(json!({ "detail": msg }))).into_response();
        }
    };

    let mut launch_obj = obj.clone();
    launch_obj.insert("model_name".into(), Value::String(parsed.model_name));
    if let Some(size) = parsed.model_size_in_billions {
        launch_obj.insert("model_size_in_billions".into(), size);
    }
    if let Some(fmt) = parsed.model_format {
        launch_obj.insert("model_format".into(), Value::String(fmt));
    }
    if let Some(quant) = parsed.quantization {
        launch_obj.insert("quantization".into(), Value::String(quant));
    }
    if let Some(cn) = parsed.controlnet {
        launch_obj.insert("controlnet".into(), Value::String(cn));
    }

    let req = match LaunchModelRequest::from_json_value(&Value::Object(launch_obj)) {
        Ok(r) => r,
        Err(msg) => {
            return (StatusCode::BAD_REQUEST, Json(json!({ "detail": msg }))).into_response();
        }
    };

    match state.supervisor.start_launch_model(req, q.wait_ready).await {
        Ok(model_uid) => {
            tracing::info!(target: RUNTIME_LOG_TARGET, wait_ready = q.wait_ready, "Model launch accepted");
            Json(json!({ "model_uid": model_uid })).into_response()
        }
        Err(e) => supervisor_error_to_response(e),
    }
}

pub async fn describe_model(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    AxumPath(model_uid): AxumPath<String>,
) -> Response {
    let path = format!("/v1/models/{model_uid}");
    if let Err(resp) = require_auth(&state, "GET", &path, &headers, peer.0, &["models:list"]) {
        return resp;
    }
    match state.supervisor.describe_model(&model_uid) {
        Ok(mut desc) => {
            if let Some(bytes) = crate::model_gpu_memory::readings(&state).get(&model_uid) {
                crate::model_gpu_memory::attach(&mut desc, &state.bind_addr, bytes);
            }
            Json(desc).into_response()
        }
        Err(SupervisorError::ModelNotFound(msg)) => {
            (StatusCode::BAD_REQUEST, Json(json!({ "detail": msg }))).into_response()
        }
        Err(e) => supervisor_error_to_response(e),
    }
}

pub async fn terminate_model(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    AxumPath(model_uid): AxumPath<String>,
) -> Response {
    let path = format!("/v1/models/{model_uid}");
    if let Err(resp) = require_auth(&state, "DELETE", &path, &headers, peer.0, &["models:write"]) {
        return resp;
    }
    match state.supervisor.terminate_model(&model_uid).await {
        Ok(_) => {
            tracing::info!(target: RUNTIME_LOG_TARGET, "Model terminated");
            Json(Value::Null).into_response()
        }
        Err(SupervisorError::ModelNotFound(msg)) => {
            (StatusCode::BAD_REQUEST, Json(json!({ "detail": msg }))).into_response()
        }
        Err(e) => supervisor_error_to_response(e),
    }
}

pub async fn get_launch_progress(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    AxumPath(model_uid): AxumPath<String>,
) -> Response {
    let path = format!("/v1/models/{model_uid}/progress");
    if let Err(resp) = require_auth(&state, "GET", &path, &headers, peer.0, &["models:read"]) {
        return resp;
    }
    Json(state.supervisor.get_launch_progress_details(&model_uid)).into_response()
}

pub async fn cancel_launch_model(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    AxumPath(model_uid): AxumPath<String>,
) -> Response {
    let path = format!("/v1/models/{model_uid}/cancel");
    if let Err(resp) = require_auth(&state, "POST", &path, &headers, peer.0, &["models:write"]) {
        return resp;
    }
    match state.supervisor.cancel_launch(&model_uid).await {
        Ok(()) => Json(Value::Null).into_response(),
        Err(e) => supervisor_error_to_response(e),
    }
}

pub async fn get_model_events(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    AxumPath(model_uid): AxumPath<String>,
) -> Response {
    let path = format!("/v1/models/{model_uid}/events");
    if let Err(resp) = require_auth(&state, "GET", &path, &headers, peer.0, &["models:read"]) {
        return resp;
    }
    Json(state.supervisor.get_events(&model_uid)).into_response()
}

pub async fn get_model_replicas(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    AxumPath(model_uid): AxumPath<String>,
) -> Response {
    let path = format!("/v1/models/{model_uid}/replicas");
    if let Err(resp) = require_auth(&state, "GET", &path, &headers, peer.0, &["models:list"]) {
        return resp;
    }
    match state.supervisor.get_replicas(&model_uid) {
        Ok(reps) => {
            let items: Vec<Value> = reps
                .into_iter()
                .map(|r| {
                    json!({
                        "replica_id": r.replica_id,
                        "replica_model_uid": r.replica_model_uid,
                        "worker_address": state.bind_addr,
                        "model_address": state.bind_addr,
                        "accelerators": r.accelerators,
                        "gpu_idx": r.gpu_idx,
                        "status": r.status,
                        "model_state": if r.status == "READY" { "ready" } else { "error" },
                        "created_ts": r.created_at as i64,
                        "error_message": Value::Null,
                        "replica_uid": r.replica_uid,
                        "pid": r.pid,
                    })
                })
                .collect();
            Json(items).into_response()
        }
        Err(SupervisorError::ModelNotFound(_)) => Json(
            state.supervisor.get_pending_replica_statuses(&model_uid, &state.bind_addr),
        ).into_response(),
        Err(e) => supervisor_error_to_response(e),
    }
}

pub async fn add_model_replicas(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    AxumPath(model_uid): AxumPath<String>,
    body: Bytes,
) -> Response {
    let path = format!("/v1/models/{model_uid}/replicas");
    if let Err(resp) = require_auth(&state, "POST", &path, &headers, peer.0, &["models:write"]) {
        return resp;
    }
    let raw: Value = if body.iter().all(|b| b.is_ascii_whitespace()) {
        json!({})
    } else {
        match serde_json::from_slice(&body) {
            Ok(v) => v,
            Err(e) => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({ "detail": format!("Invalid JSON body: {e}") })),
                )
                    .into_response();
            }
        }
    };
    let req = match AddReplicaRequest::from_json_value(&raw) {
        Ok(r) => r,
        Err(e) => return supervisor_error_to_response(e),
    };
    match state
        .supervisor
        .add_replicas(&model_uid, req, &state.bind_addr)
        .await
    {
        Ok(res) => Json(res).into_response(),
        Err(e) => supervisor_error_to_response(e),
    }
}

pub async fn remove_model_replica(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    AxumPath((model_uid, replica_id)): AxumPath<(String, usize)>,
) -> Response {
    let path = format!("/v1/models/{model_uid}/replicas/{replica_id}");
    if let Err(resp) = require_auth(&state, "DELETE", &path, &headers, peer.0, &["models:write"]) {
        return resp;
    }
    match state.supervisor.remove_replica(&model_uid, replica_id).await {
        Ok(remaining_replicas) => {
            Json(json!({ "remaining_replicas": remaining_replicas })).into_response()
        }
        Err(e) => supervisor_error_to_response(e),
    }
}

pub async fn reload_model(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    AxumPath(model_uid): AxumPath<String>,
    body: Bytes,
) -> Response {
    let path = format!("/v1/models/{model_uid}/reload");
    if let Err(resp) = require_auth(&state, "POST", &path, &headers, peer.0, &["models:write"]) {
        return resp;
    }
    let raw: Value = if body.iter().all(|b| b.is_ascii_whitespace()) {
        json!({})
    } else {
        match serde_json::from_slice(&body) {
            Ok(v) => v,
            Err(e) => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({ "detail": format!("Invalid JSON body: {e}") })),
                )
                    .into_response();
            }
        }
    };
    match state
        .supervisor
        .start_reload_model(&model_uid, &raw, Some(state.history.clone()))
        .await
    {
        Ok(st) => (StatusCode::ACCEPTED, Json(st)).into_response(),
        Err(e) => supervisor_error_to_response(e),
    }
}

pub async fn get_reload_status(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    AxumPath(model_uid): AxumPath<String>,
) -> Response {
    let path = format!("/v1/models/{model_uid}/reload");
    if let Err(resp) = require_auth(&state, "GET", &path, &headers, peer.0, &["models:list"]) {
        return resp;
    }
    Json(state.supervisor.get_reload_status(&model_uid)).into_response()
}

pub async fn get_reload_config(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    AxumPath(model_uid): AxumPath<String>,
) -> Response {
    let path = format!("/v1/models/{model_uid}/reload/config");
    if let Err(resp) = require_auth(&state, "GET", &path, &headers, peer.0, &["models:list"]) {
        return resp;
    }
    match state.supervisor.get_reload_config(&model_uid) {
        Ok(cfg) => Json(cfg).into_response(),
        Err(e) => supervisor_error_to_response(e),
    }
}

#[derive(Debug, Deserialize)]
pub struct InstancesQuery {
    pub model_name: Option<String>,
    pub model_uid: Option<String>,
}

pub async fn list_model_instances(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    Query(q): Query<InstancesQuery>,
) -> Response {
    if let Err(resp) = require_auth(&state, "GET", "/v1/models/instances", &headers, peer.0, &["models:list"]) {
        return resp;
    }
    let mut items: Vec<Value> = state
        .supervisor
        .list_instances()
        .into_iter()
        .filter(|i| q.model_name.as_deref().map(|n| n == i.model_name).unwrap_or(true))
        .filter(|i| q.model_uid.as_deref().map(|u| u == i.model_uid).unwrap_or(true))
        .map(|i| {
            json!({
                "model_name": i.model_name,
                "model_uid": i.model_uid,
                "model_version": i.model_version,
                "model_ability": [],
                "replica": i.replica,
                "status": i.status,
                "instance_created_ts": 0,
                "n_worker": 1,
                "replica_statuses": [],
                "can_cancel_launch": state.supervisor.can_cancel_launch(&i.model_uid),
            })
        })
        .collect();
    items.sort_by(|a, b| {
        a.get("model_uid")
            .and_then(|v| v.as_str())
            .cmp(&b.get("model_uid").and_then(|v| v.as_str()))
    });
    Json(items).into_response()
}

pub async fn get_builtin_prompts(State(state): State<SharedState>) -> impl IntoResponse {
    Json(state.registry.builtin_prompts())
}

/// `GET /v1/models/:model_uid/runtime` (`models:list`).
pub async fn get_model_runtime(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    AxumPath(model_uid): AxumPath<String>,
) -> Response {
    let path = format!("/v1/models/{model_uid}/runtime");
    if let Err(resp) = require_auth(&state, "GET", &path, &headers, peer.0, &["models:list"]) {
        return resp;
    }
    match state.supervisor.get_model_runtime(&model_uid).await {
        Ok(info) => Json(info).into_response(),
        Err(e) => supervisor_error_to_response(e),
    }
}

fn validate_cache_session_payload(raw: &Value) -> Result<(), String> {
    let Some(obj) = raw.as_object() else {
        return Err("cache_session must be an object".to_string());
    };
    let Some(session_id) = obj.get("id").and_then(Value::as_str) else {
        return Err(
            "cache_session.id must be a non-blank string of at most 128 characters".to_string(),
        );
    };
    if session_id.trim().is_empty() || session_id.len() > 128 {
        return Err(
            "cache_session.id must be a non-blank string of at most 128 characters".to_string(),
        );
    }
    let Some(rev_val) = obj.get("revision") else {
        return Err("cache_session.revision must be a non-negative integer below 2**63".to_string());
    };
    if rev_val.is_f64() || rev_val.as_i64().filter(|&n| n >= 0).is_none() {
        return Err("cache_session.revision must be a non-negative integer below 2**63".to_string());
    }
    let phase = obj.get("phase").and_then(Value::as_str).unwrap_or("");
    if !matches!(phase, "active" | "waiting" | "finished") {
        return Err("cache_session.phase must be active, waiting, or finished".to_string());
    }
    Ok(())
}

/// `POST /v1/models/:model_uid/cache_sessions` (`models:read`).
pub async fn update_cache_session(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    AxumPath(model_uid): AxumPath<String>,
    Json(raw): Json<Value>,
) -> Response {
    let path = format!("/v1/models/{model_uid}/cache_sessions");
    let principal = match require_auth(&state, "POST", &path, &headers, peer.0, &["models:read"]) {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    if let Err(resp) = check_model_access(principal.as_ref(), &model_uid, Some("LLM")) {
        return resp;
    }
    if let Err(msg) = validate_cache_session_payload(&raw) {
        return (StatusCode::BAD_REQUEST, Json(json!({ "detail": msg }))).into_response();
    }
    match state.supervisor.describe_model(&model_uid) {
        Ok(desc) => {
            let mtype = desc.get("model_type").and_then(Value::as_str).unwrap_or("");
            if !mtype.eq_ignore_ascii_case("LLM") {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({ "detail": format!("Model `{model_uid}` is not an LLM model") })),
                )
                    .into_response();
            }
            (
                StatusCode::BAD_REQUEST,
                Json(json!({ "detail": "This model does not support agent cache lifecycle hints" })),
            )
                .into_response()
        }
        Err(e) => supervisor_error_to_response(e),
    }
}

pub async fn recommend_model(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
) -> Response {
    if let Err(resp) = require_auth(&state, "POST", "/v1/models/recommend", &headers, peer.0, &["models:list"]) {
        return resp;
    }
    Json(json!({ "recommended": [] })).into_response()
}

/// Exact `v4.2.0` `GET /anthropic/v1/models`: Bearer-only, returns JSON array of running models.
pub async fn anthropic_list_models(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
) -> Response {
    let principal = match require_auth(&state, "GET", "/anthropic/v1/models", &headers, peer.0, &["models:list"]) {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    let models = state.supervisor.list_models();
    let list: Vec<Value> = models
        .into_iter()
        .filter(|(uid, info)| {
            let mtype = info.get("model_type").and_then(|v| v.as_str());
            check_model_access(principal.as_ref(), uid, mtype).is_ok()
        })
        .map(|(uid, info)| {
            json!({
                "id": uid,
                "object": "model",
                "created": 0,
                "display_name": info.get("model_name").and_then(|v| v.as_str()).unwrap_or(&uid),
                "type": info.get("model_type").and_then(|v| v.as_str()).unwrap_or("model"),
                "max_tokens": info.get("context_length").and_then(|v| v.as_u64()).unwrap_or(4096),
            })
        })
        .collect();
    Json(list).into_response()
}

/// Exact `v4.2.0` `GET /anthropic/v1/models/{model_id}`: Bearer-only, returns running model object or 404.
pub async fn anthropic_get_model(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    AxumPath(model_id): AxumPath<String>,
) -> Response {
    let path = format!("/anthropic/v1/models/{model_id}");
    let principal = match require_auth(&state, "GET", &path, &headers, peer.0, &["models:list"]) {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    match state.supervisor.describe_model(&model_id) {
        Ok(info) => {
            let mtype = info.get("model_type").and_then(|v| v.as_str());
            if let Err(resp) = check_model_access(principal.as_ref(), &model_id, mtype) {
                return resp;
            }
            let mut obj = serde_json::Map::new();
            obj.insert("id".into(), Value::String(model_id.clone()));
            obj.insert("object".into(), Value::String("model".into()));
            obj.insert("created".into(), json!(0));
            obj.insert(
                "display_name".into(),
                Value::String(
                    info.get("model_name")
                        .and_then(|v| v.as_str())
                        .unwrap_or(&model_id)
                        .to_string(),
                ),
            );
            obj.insert(
                "type".into(),
                Value::String(
                    info.get("model_type")
                        .and_then(|v| v.as_str())
                        .unwrap_or("model")
                        .to_string(),
                ),
            );
            obj.insert(
                "max_tokens".into(),
                json!(info.get("context_length").and_then(|v| v.as_u64()).unwrap_or(4096)),
            );
            if let Some(map) = info.as_object() {
                for (k, v) in map {
                    obj.entry(k.clone()).or_insert_with(|| v.clone());
                }
            }
            Json(Value::Object(obj)).into_response()
        }
        Err(_) => (
            StatusCode::NOT_FOUND,
            Json(json!({ "detail": format!("Model not found: {model_id}") })),
        )
            .into_response(),
    }
}
