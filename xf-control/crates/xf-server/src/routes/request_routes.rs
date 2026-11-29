use axum::extract::{Path as AxumPath, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::{json, Value};
use xf_runtime::SupervisorError;

use crate::app_state::SharedState;
use crate::auth_guard::require_auth;
use crate::auth_guard::MaybePeerAddr;
use crate::routes::model_lifecycle_routes::supervisor_error_to_response;

pub fn extract_request_id(top_level: Option<&str>, kw: &Value) -> Option<String> {
    top_level
        .filter(|s| !s.is_empty())
        .or_else(|| {
            kw.get("request_id")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
        })
        .map(str::to_owned)
}

pub async fn invoke_tracked_with_metrics(
    state: &SharedState,
    model_uid: &str,
    expected_type: Option<&str>,
    request_id: Option<&str>,
    method: &str,
    mut params: Value,
    wait: std::time::Duration,
) -> Result<Value, SupervisorError> {
    if let (Some(id), Some(object)) = (request_id, params.as_object_mut()) {
        object.insert("request_id".into(), json!(id));
    }
    let mut guard =
        state
            .metrics
            .begin_if_loaded(&state.supervisor, model_uid, &state.bind_addr, false);
    match state
        .supervisor
        .invoke_tracked_request(model_uid, expected_type, request_id, method, params, wait)
        .await
    {
        Ok(res) => {
            if let Some(g) = guard.as_mut() {
                g.record_usage_json(&res);
            }
            Ok(res)
        }
        Err(e) => {
            if let Some(g) = guard.as_mut() {
                g.mark_error();
            }
            Err(e)
        }
    }
}

pub(crate) fn media_error_to_response(err: SupervisorError, request_id: Option<&str>) -> Response {
    if matches!(&err, SupervisorError::Runtime(xf_runtime::RuntimeError::RemoteError { code, .. }) if code == "cancelled") {
        let detail = format!("The request has been cancelled: {}", request_id.unwrap_or("unknown"));
        return (StatusCode::CONFLICT, Json(json!({ "detail": detail }))).into_response();
    }
    supervisor_error_to_response(err)
}

pub async fn invoke_unary_with_metrics(
    state: &SharedState,
    model_uid: &str,
    expected_type: Option<&str>,
    method: &str,
    params: Value,
    wait: std::time::Duration,
) -> Result<Value, SupervisorError> {
    invoke_tracked_with_metrics(state, model_uid, expected_type, None, method, params, wait).await
}

/// `GET /v1/requests/{request_id}/progress` (`models:read`).
pub async fn get_request_progress(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    AxumPath(request_id): AxumPath<String>,
) -> Response {
    let path = format!("/v1/requests/{request_id}/progress");
    if let Err(resp) = require_auth(&state, "GET", &path, &headers, peer.0, &["models:read"]) {
        return resp;
    }
    match state.supervisor.get_request_progress(&request_id) {
        Some(snap) => Json(snap).into_response(),
        None => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "detail": format!("'{request_id}'") })),
        )
            .into_response(),
    }
}

/// `POST /v1/models/{model_uid}/requests/{request_id}/abort` (`models:read`).
pub async fn abort_model_request(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    AxumPath((model_uid, request_id)): AxumPath<(String, String)>,
    body: axum::body::Bytes,
) -> Response {
    let path = format!("/v1/models/{model_uid}/requests/{request_id}/abort");
    if let Err(resp) = require_auth(&state, "POST", &path, &headers, peer.0, &["models:read"]) {
        return resp;
    }
    let mut block_seconds = xf_runtime::DEFAULT_ABORT_BLOCK_SECONDS;
    if !body.iter().all(|b| b.is_ascii_whitespace()) {
        let Ok(val) = serde_json::from_slice::<Value>(&body) else {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({ "detail": "Invalid JSON body" })),
            )
                .into_response();
        };
        if let Some(bd) = val.get("block_duration").filter(|bd| !bd.is_null()) {
            if let Some(seconds) = bd.as_i64() {
                block_seconds = seconds;
            } else {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({ "detail": "block_duration must be an integer" })),
                )
                    .into_response();
            }
        }
    }
    match state.supervisor.abort_request(&model_uid, &request_id, block_seconds).await {
        Ok(msg) => Json(json!({ "msg": msg })).into_response(),
        Err(e) => supervisor_error_to_response(e),
    }
}
