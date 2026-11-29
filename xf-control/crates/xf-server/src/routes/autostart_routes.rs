use axum::extract::{Path as AxumPath, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::{json, Value};
use xf_store::UpsertAutostartInput;

use crate::app_state::SharedState;
use crate::auth_guard::{require_auth, MaybePeerAddr};

pub async fn get_autostart_models(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
) -> Response {
    if let Err(resp) = require_auth(
        &state,
        "GET",
        "/v1/autostart/models",
        &headers,
        peer.0,
        &["models:write"],
    ) {
        return resp;
    }
    match state.history.list_autostart_models() {
        Ok(models) => {
            let decorated = state.autostart.decorate_autostart_models(models);
            Json(json!({ "models": decorated })).into_response()
        }
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "detail": e.to_string() })),
        )
            .into_response(),
    }
}

pub async fn get_autostart_summary(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
) -> Response {
    if let Err(resp) = require_auth(
        &state,
        "GET",
        "/v1/autostart/models/summary",
        &headers,
        peer.0,
        &["models:list"],
    ) {
        return resp;
    }
    match state.history.list_autostart_summary() {
        Ok(models) => Json(json!({ "models": models })).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "detail": e.to_string() })),
        )
            .into_response(),
    }
}

pub async fn upsert_autostart_model(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    let principal = match require_auth(
        &state,
        "POST",
        "/v1/autostart/models",
        &headers,
        peer.0,
        &["models:write"],
    ) {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    let username = principal
        .as_ref()
        .map(|p| p.user().username.as_str())
        .unwrap_or("");
    let launch_obj = body
        .get("launch")
        .filter(|v| v.is_object())
        .cloned()
        .unwrap_or_else(|| body.clone());
    let Some(model_name) = launch_obj
        .get("model_name")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
    else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "detail": "model_name is required" })),
        )
            .into_response();
    };
    let model_uid = launch_obj
        .get("model_uid")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(model_name)
        .to_string();

    let input = UpsertAutostartInput {
        enabled: body.get("enabled").and_then(|v| v.as_bool()).unwrap_or(true),
        priority: body.get("priority").and_then(|v| v.as_i64()).unwrap_or(100),
        max_retries: body.get("max_retries").and_then(|v| v.as_i64()).unwrap_or(3),
        retry_interval_seconds: body
            .get("retry_interval_seconds")
            .and_then(|v| v.as_i64())
            .unwrap_or(30),
        model_name: model_name.to_string(),
        model_uid,
        launch: launch_obj,
    };
    match state.history.upsert_autostart_model(&input, username) {
        Ok(models) => {
            state.autostart.on_configuration_changed(&input.model_uid);
            let decorated = state.autostart.decorate_autostart_models(models);
            Json(json!({ "models": decorated })).into_response()
        }
        Err(xf_store::LaunchHistoryError::Validation(msg)) => {
            (StatusCode::BAD_REQUEST, Json(json!({ "detail": msg }))).into_response()
        }
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "detail": e.to_string() })),
        )
            .into_response(),
    }
}

pub async fn remove_autostart_model(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    AxumPath(model_uid): AxumPath<String>,
) -> Response {
    let path = format!("/v1/autostart/models/{model_uid}");
    if let Err(resp) = require_auth(&state, "DELETE", &path, &headers, peer.0, &["models:write"]) {
        return resp;
    }
    match state.history.remove_autostart_model(&model_uid) {
        Ok(models) => {
            state.autostart.on_configuration_changed(&model_uid);
            Json(json!({ "models": models })).into_response()
        }
        Err(xf_store::LaunchHistoryError::Validation(msg)) => {
            (StatusCode::BAD_REQUEST, Json(json!({ "detail": msg }))).into_response()
        }
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "detail": e.to_string() })),
        )
            .into_response(),
    }
}
