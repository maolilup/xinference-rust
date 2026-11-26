use axum::extract::{Path as AxumPath, Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::Deserialize;
use serde_json::{json, Value};
use xf_store::LaunchHistoryError;

use crate::app_state::SharedState;
use crate::auth_guard::{require_auth, MaybePeerAddr};

#[derive(Debug, Deserialize)]
pub struct LaunchHistoryQuery {
    pub model_name: Option<String>,
    pub scope: Option<String>,
}

pub async fn list_launch_history(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    Query(query): Query<LaunchHistoryQuery>,
) -> Response {
    let principal = match require_auth(
        &state,
        "GET",
        "/v1/launch_history",
        &headers,
        peer.0,
        &["models:list"],
    ) {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    if let Some(ref scope) = query.scope {
        if scope != "mine" {
            return (
                StatusCode::UNPROCESSABLE_ENTITY,
                Json(json!({ "detail": "scope must be 'mine'" })),
            )
                .into_response();
        }
    }
    let username = principal
        .as_ref()
        .map(|p| p.user().username.as_str())
        .unwrap_or("");
    let owner_only = query.scope.as_deref() == Some("mine");

    match state
        .history
        .list(query.model_name.as_deref(), Some(username), owner_only)
    {
        Ok(items) => {
            let out: Vec<Value> = items
                .into_iter()
                .map(|entry| {
                    let is_owner = entry.created_by == username;
                    let mut obj = serde_json::to_value(entry).unwrap_or_else(|_| json!({}));
                    if let Some(map) = obj.as_object_mut() {
                        map.insert("is_owner".to_string(), Value::Bool(is_owner));
                    }
                    obj
                })
                .collect();
            Json(out).into_response()
        }
        Err(e) => history_error_to_response(e),
    }
}

pub async fn create_launch_history(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    let principal = match require_auth(
        &state,
        "POST",
        "/v1/launch_history",
        &headers,
        peer.0,
        &["models:write"],
    ) {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    let Some(obj) = body.as_object() else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "detail": "Request body must be a JSON object" })),
        )
            .into_response();
    };
    let model_name = obj
        .get("model_name")
        .and_then(Value::as_str)
        .unwrap_or("");
    if model_name.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "detail": "model_name is required" })),
        )
            .into_response();
    }
    let model_uid = obj.get("model_uid").and_then(Value::as_str).unwrap_or("");
    let data = obj.get("data").cloned().unwrap_or_else(|| json!({}));
    let ui_data = obj.get("ui_data");
    let username = principal
        .as_ref()
        .map(|p| p.user().username.as_str())
        .unwrap_or("");

    match state
        .history
        .upsert(model_name, model_uid, &data, username, ui_data)
    {
        Ok(()) => Json(json!({ "status": "ok" })).into_response(),
        Err(e) => history_error_to_response(e),
    }
}

pub async fn delete_launch_history_with_uid(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    AxumPath((model_name, model_uid)): AxumPath<(String, String)>,
) -> Response {
    delete_launch_history_inner(state, peer, headers, &model_name, &model_uid)
}

pub async fn delete_launch_history_no_uid(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    AxumPath(model_name): AxumPath<String>,
) -> Response {
    delete_launch_history_inner(state, peer, headers, &model_name, "")
}

fn delete_launch_history_inner(
    state: SharedState,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    model_name: &str,
    model_uid: &str,
) -> Response {
    let path = if model_uid.is_empty() {
        format!("/v1/launch_history/{model_name}")
    } else {
        format!("/v1/launch_history/{model_name}/{model_uid}")
    };
    let principal = match require_auth(&state, "DELETE", &path, &headers, peer.0, &["models:write"])
    {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    let username = principal
        .as_ref()
        .map(|p| p.user().username.as_str())
        .unwrap_or("");
    match state.history.delete(model_name, model_uid, username) {
        Ok(true) => Json(json!({ "status": "ok" })).into_response(),
        Ok(false) => (
            StatusCode::NOT_FOUND,
            Json(json!({ "detail": "Record not found" })),
        )
            .into_response(),
        Err(e) => history_error_to_response(e),
    }
}

fn history_error_to_response(err: LaunchHistoryError) -> Response {
    match err {
        LaunchHistoryError::Validation(msg) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "detail": msg })),
        )
            .into_response(),
        other => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "detail": other.to_string() })),
        )
            .into_response(),
    }
}

/// 1:1 implementation of `v4.2.0` `xinference/api/routers/model_favorites.py`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FavoritePayload {
    pub model_name: String,
}

fn validate_favorite_model_name(name: &str) -> Result<(), Response> {
    if name.is_empty()
        || name.len() > 512
        || name != name.trim()
        || name.chars().any(|c| (c as u32) < 32 || (c as u32) == 127)
    {
        return Err((
            StatusCode::UNPROCESSABLE_ENTITY,
            Json(json!({ "detail": "Invalid model name" })),
        )
            .into_response());
    }
    Ok(())
}

pub async fn list_model_favorites(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
) -> Response {
    let principal = match require_auth(
        &state,
        "GET",
        "/v1/model_favorites",
        &headers,
        peer.0,
        &["models:list"],
    ) {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    let owner = principal.map(|p| p.user().id);
    match state.favorites.list(owner) {
        Ok(items) => Json(items).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "detail": e.to_string() })),
        )
            .into_response(),
    }
}

pub async fn add_model_favorite(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    Json(body): Json<FavoritePayload>,
) -> Response {
    let principal = match require_auth(
        &state,
        "PUT",
        "/v1/model_favorites",
        &headers,
        peer.0,
        &["models:list"],
    ) {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    if let Some(ref p) = principal {
        if p.is_api_key() {
            return (
                StatusCode::FORBIDDEN,
                Json(json!({ "detail": "User session required to change favorites" })),
            )
                .into_response();
        }
    }
    if let Err(resp) = validate_favorite_model_name(&body.model_name) {
        return resp;
    }
    let owner = principal.map(|p| p.user().id);
    match state.favorites.add(owner, &body.model_name) {
        Ok(()) => Json(json!({ "status": "ok" })).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "detail": e.to_string() })),
        )
            .into_response(),
    }
}

pub async fn remove_model_favorite(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    Json(body): Json<FavoritePayload>,
) -> Response {
    let principal = match require_auth(
        &state,
        "DELETE",
        "/v1/model_favorites",
        &headers,
        peer.0,
        &["models:list"],
    ) {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    if let Some(ref p) = principal {
        if p.is_api_key() {
            return (
                StatusCode::FORBIDDEN,
                Json(json!({ "detail": "User session required to change favorites" })),
            )
                .into_response();
        }
    }
    if let Err(resp) = validate_favorite_model_name(&body.model_name) {
        return resp;
    }
    let owner = principal.map(|p| p.user().id);
    match state.favorites.remove(owner, &body.model_name) {
        Ok(()) => Json(json!({ "status": "ok" })).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "detail": e.to_string() })),
        )
            .into_response(),
    }
}

pub async fn get_system_settings(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
) -> Response {
    if let Err(resp) = require_auth(
        &state,
        "GET",
        "/v1/cluster/system_settings",
        &headers,
        peer.0,
        &["settings:read"],
    ) {
        return resp;
    }
    Json(state.settings.get_public()).into_response()
}

pub async fn put_system_settings(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if let Err(resp) = require_auth(
        &state,
        "PUT",
        "/v1/cluster/system_settings",
        &headers,
        peer.0,
        &["settings:write"],
    ) {
        return resp;
    }
    match state.settings.save_public(&body) {
        Ok(public_settings) => Json(public_settings).into_response(),
        Err(xf_store::SystemSettingsError::Validation(msg)) => (
            StatusCode::UNPROCESSABLE_ENTITY,
            Json(json!({ "detail": msg })),
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "detail": e.to_string() })),
        )
            .into_response(),
    }
}

pub async fn reset_system_settings(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
) -> Response {
    if let Err(resp) = require_auth(
        &state,
        "POST",
        "/v1/cluster/system_settings/reset",
        &headers,
        peer.0,
        &["settings:write"],
    ) {
        return resp;
    }
    match state.settings.reset() {
        Ok(public_settings) => Json(public_settings).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "detail": e.to_string() })),
        )
            .into_response(),
    }
}
