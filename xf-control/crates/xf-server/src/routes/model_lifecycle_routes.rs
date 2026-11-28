use axum::extract::{Path as AxumPath, Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::Deserialize;
use serde_json::{json, Value};
use xf_runtime::{LaunchModelRequest, SupervisorError};

use crate::app_state::SharedState;
use crate::auth_guard::{check_model_access, require_auth, MaybePeerAddr};

pub fn supervisor_error_to_response(err: SupervisorError) -> Response {
    let status = match &err {
        SupervisorError::ModelNotFound(_) => StatusCode::NOT_FOUND,
        SupervisorError::BadRequest(_) => StatusCode::BAD_REQUEST,
        SupervisorError::Conflict(_) => StatusCode::CONFLICT,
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
    };
    (status, Json(json!({ "detail": err.to_string() }))).into_response()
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
    let mut data = Vec::with_capacity(models.len());
    for (uid, mut info) in models {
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

pub async fn launch_model(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    Query(_q): Query<LaunchQuery>,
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
    let Some(model_name) = obj.get("model_name").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "detail": "Invalid input. Please specify the `model_name` field." })),
        )
            .into_response();
    };
    let model_type = obj
        .get("model_type")
        .and_then(|v| v.as_str())
        .unwrap_or("LLM")
        .to_string();
    let model_engine = obj
        .get("model_engine")
        .and_then(|v| v.as_str())
        .map(String::from);

    if !state.supervisor.allows_test_adapter_overrides()
        && (obj.contains_key("adapter_mode") || obj.contains_key("require_xinference_v420"))
    {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "detail": "Client-supplied `adapter_mode` and `require_xinference_v420` are forbidden; runtime verification is strictly server-owned."
            })),
        )
            .into_response();
    }

    if obj.contains_key("virtual_env_dir") || obj.contains_key("model_python_executable") {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "detail": "Client-supplied `virtual_env_dir` and `model_python_executable` are forbidden; interpreter selection is strictly server-owned."
            })),
        )
            .into_response();
    }

    let known_keys = [
        "model_uid",
        "model_name",
        "model_type",
        "model_engine",
        "model_format",
        "model_size_in_billions",
        "quantization",
        "replica",
        "n_gpu",
        "gpu_idx",
        "download_hub",
        "model_path",
        "virtual_env_dir",
        "adapter_mode",
        "require_xinference_v420",
        "max_in_flight",
        "model_python_executable",
    ];
    let mut extra_kwargs = serde_json::Map::new();
    for (k, v) in obj {
        if !known_keys.contains(&k.as_str()) {
            extra_kwargs.insert(k.clone(), v.clone());
        }
    }

    let req = LaunchModelRequest {
        model_uid: obj.get("model_uid").and_then(|v| v.as_str()).map(String::from),
        model_name: model_name.to_string(),
        model_type,
        model_engine,
        model_format: obj.get("model_format").and_then(|v| v.as_str()).map(String::from),
        model_size_in_billions: obj.get("model_size_in_billions").cloned(),
        quantization: obj.get("quantization").and_then(|v| v.as_str()).map(String::from),
        replica: obj.get("replica").and_then(|v| v.as_u64()).map(|n| n as usize),
        n_gpu: obj.get("n_gpu").cloned(),
        gpu_idx: obj.get("gpu_idx").cloned(),
        download_hub: obj.get("download_hub").and_then(|v| v.as_str()).map(String::from),
        model_path: obj.get("model_path").and_then(|v| v.as_str()).map(String::from),
        virtual_env_dir: None,
        adapter_mode: obj.get("adapter_mode").and_then(|v| v.as_str()).map(String::from),
        require_xinference_v420: obj.get("require_xinference_v420").and_then(|v| v.as_bool()),
        max_in_flight: obj.get("max_in_flight").and_then(|v| v.as_u64()).map(|n| n as usize),
        extra_kwargs,
    };

    match state.supervisor.launch_model(req).await {
        Ok(model_uid) => Json(json!({ "model_uid": model_uid })).into_response(),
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
        Ok(desc) => Json(desc).into_response(),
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
        Ok(_) => Json(Value::Null).into_response(),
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
    match state.supervisor.get_progress(&model_uid) {
        Ok(p) => Json(json!({
            "progress": p.progress,
            "stage": p.status.to_ascii_lowercase(),
            "download_files": [],
            "replicas": [{
                "replica_id": 0,
                "replica_model_uid": model_uid,
                "status": p.status,
                "progress": p.progress,
                "stage": p.status.to_ascii_lowercase(),
                "info": p.message,
                "download_files": [],
            }],
        }))
        .into_response(),
        Err(_) => Json(json!({
            "progress": 0.0,
            "stage": "pending",
            "download_files": [],
            "replicas": [],
        }))
        .into_response(),
    }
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
    match state.supervisor.cancel_launch(&model_uid) {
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
                        "replica_model_uid": r.runtime_id,
                        "worker_address": state.bind_addr,
                        "model_address": state.bind_addr,
                        "status": r.status,
                        "created_ts": r.created_at as i64,
                        "error_message": Value::Null,
                        "replica_uid": format!("{model_uid}-rep{}", r.replica_id),
                        "pid": r.pid,
                    })
                })
                .collect();
            Json(items).into_response()
        }
        Err(SupervisorError::ModelNotFound(msg)) => {
            (StatusCode::BAD_REQUEST, Json(json!({ "detail": msg }))).into_response()
        }
        Err(e) => supervisor_error_to_response(e),
    }
}

pub async fn reload_model(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    AxumPath(model_uid): AxumPath<String>,
) -> Response {
    let path = format!("/v1/models/{model_uid}/reload");
    if let Err(resp) = require_auth(&state, "POST", &path, &headers, peer.0, &["models:write"]) {
        return resp;
    }
    match state.supervisor.reload_model(&model_uid).await {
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
    match state.supervisor.describe_model(&model_uid) {
        Ok(desc) => Json(json!({
            "engine": desc.get("model_engine").cloned().unwrap_or(Value::Null),
            "engine_version": Value::Null,
            "enabled": true,
            "parameters": {},
            "model_config": desc,
            "can_upgrade_environment": false,
        }))
        .into_response(),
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
                "model_version": i.model_format,
                "model_ability": [],
                "replica": i.replica,
                "status": i.status,
                "instance_created_ts": 0,
                "n_worker": 1,
                "replica_statuses": [],
                "can_cancel_launch": false,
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

pub async fn get_builtin_prompts() -> impl IntoResponse {
    Json(json!({}))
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
