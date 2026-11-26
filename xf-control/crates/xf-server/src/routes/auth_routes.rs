use std::collections::HashMap;

use axum::extract::{Path as AxumPath, Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::Deserialize;
use serde_json::{json, Value};
use xf_store::{normalize_scopes, ApiKeyUpdatePatch, ModelPermission};

use crate::app_state::SharedState;
use crate::auth_guard::{auth_error_to_response, require_auth, MaybePeerAddr};

pub async fn get_cluster_auth(State(state): State<SharedState>) -> impl IntoResponse {
    Json(json!({ "auth": state.auth.config().auth_enabled }))
}

pub async fn setup_status(State(state): State<SharedState>) -> Response {
    match state.auth.needs_setup() {
        Ok(needs_setup) => Json(json!({
            "needs_setup": needs_setup,
            "initialized": !needs_setup,
            "password_min_length": state.auth.config().password_min_length,
        }))
        .into_response(),
        Err(e) => auth_error_to_response(e, &[]),
    }
}

pub async fn setup_admin(State(state): State<SharedState>, Json(body): Json<Value>) -> Response {
    let Some(obj) = body.as_object() else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "detail": "Request body must be a JSON object" })),
        )
            .into_response();
    };
    let setup_token = obj.get("setup_token").and_then(Value::as_str).unwrap_or("");
    let Some(username) = obj.get("username").and_then(Value::as_str) else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "detail": "username and password must be strings" })),
        )
            .into_response();
    };
    let Some(password) = obj.get("password").and_then(Value::as_str) else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "detail": "username and password must be strings" })),
        )
            .into_response();
    };

    match state.auth.setup_admin(setup_token, username, password) {
        Ok((id, uname)) => (
            StatusCode::CREATED,
            Json(json!({ "id": id, "username": uname })),
        )
            .into_response(),
        Err(e) => auth_error_to_response(e, &[]),
    }
}

pub async fn login_token(State(state): State<SharedState>, Json(body): Json<Value>) -> Response {
    let Some(obj) = body.as_object() else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "detail": "Request body must be a JSON object" })),
        )
            .into_response();
    };
    let (Some(username), Some(password)) = (
        obj.get("username").and_then(Value::as_str),
        obj.get("password").and_then(Value::as_str),
    ) else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "detail": "username and password must be strings" })),
        )
            .into_response();
    };

    match state.auth.login(username, password) {
        Ok(res) => Json(res).into_response(),
        Err(e) => auth_error_to_response(e, &[]),
    }
}

pub async fn refresh_token(State(state): State<SharedState>, Json(body): Json<Value>) -> Response {
    let rt = body
        .get("refresh_token")
        .and_then(Value::as_str)
        .unwrap_or("");
    if rt.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "detail": "refresh_token required" })),
        )
            .into_response();
    }
    match state.auth.refresh_access_token(rt) {
        Ok(res) => Json(res).into_response(),
        Err(e) => auth_error_to_response(e, &[]),
    }
}

pub async fn logout(State(state): State<SharedState>, Json(body): Json<Value>) -> Response {
    let rt = body
        .get("refresh_token")
        .and_then(Value::as_str)
        .unwrap_or("");
    let _ = state.auth.logout(rt);
    Json(json!({ "ok": true })).into_response()
}

pub async fn current_account(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
) -> Response {
    let principal = match require_auth(&state, "GET", "/v1/auth/me", &headers, peer.0, &[]) {
        Ok(Some(p)) => p,
        Ok(None) => {
            return Json(json!({
                "id": 0,
                "username": "anonymous",
                "source": "local",
                "permissions": ["admin"],
            }))
            .into_response()
        }
        Err(resp) => return resp,
    };
    if principal.is_api_key() {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({ "detail": "User session required" })),
        )
            .into_response();
    }
    let u = principal.user();
    Json(json!({
        "id": u.id,
        "username": u.username,
        "source": u.source,
        "permissions": u.permissions,
    }))
    .into_response()
}

#[derive(Debug, Deserialize)]
pub struct CreateApiKeyPayload {
    pub name: Option<String>,
    pub description: Option<String>,
    pub expires_at: Option<String>,
    pub owner: Option<i64>,
    pub rate_limit_max_failures: Option<i64>,
    pub rate_limit_window_seconds: Option<i64>,
    pub rate_limit_ban_seconds: Option<i64>,
    pub model_permissions: Option<Vec<ModelPermission>>,
}

pub async fn create_api_key(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    Json(body): Json<CreateApiKeyPayload>,
) -> Response {
    let principal = match require_auth(
        &state,
        "POST",
        "/v1/admin/keys",
        &headers,
        peer.0,
        &["keys:create"],
    ) {
        Ok(Some(p)) => p,
        Ok(None) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({ "detail": "Authentication disabled" })),
            )
                .into_response()
        }
        Err(resp) => return resp,
    };
    let caller = principal.user();
    let scopes = normalize_scopes(caller.permissions.iter().map(String::as_str));
    let is_admin = scopes.contains("admin") || scopes.contains("keys:manage");
    let owner_id = if is_admin {
        body.owner.unwrap_or(caller.id)
    } else {
        caller.id
    };

    match state.auth.create_api_key_for_user(
        owner_id,
        body.name.as_deref(),
        body.description.as_deref(),
        body.expires_at.as_deref(),
        body.rate_limit_max_failures,
        body.rate_limit_window_seconds,
        body.rate_limit_ban_seconds,
        body.model_permissions,
    ) {
        Ok(created) => (StatusCode::CREATED, Json(created)).into_response(),
        Err(e) => auth_error_to_response(e, &[]),
    }
}

#[derive(Debug, Deserialize)]
pub struct ListKeysQuery {
    pub owner: Option<i64>,
}

pub async fn list_api_keys(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    Query(query): Query<ListKeysQuery>,
) -> Response {
    let principal = match require_auth(&state, "GET", "/v1/admin/keys", &headers, peer.0, &[]) {
        Ok(Some(p)) => p,
        Ok(None) => return Json(json!([])).into_response(),
        Err(resp) => return resp,
    };
    if principal.is_api_key() {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({ "detail": "Not enough permissions: requires keys:create or keys:manage" })),
        )
            .into_response();
    }
    let caller = principal.user();
    let scopes = normalize_scopes(caller.permissions.iter().map(String::as_str));
    if !scopes.contains("admin")
        && !scopes.contains("keys:create")
        && !scopes.contains("keys:manage")
    {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({ "detail": "Not enough permissions: requires keys:create or keys:manage" })),
        )
            .into_response();
    }
    let is_admin = scopes.contains("admin") || scopes.contains("keys:manage");
    let owner_filter = if is_admin { query.owner } else { Some(caller.id) };

    let keys = match state.auth.list_api_keys(owner_filter) {
        Ok(k) => k,
        Err(e) => return auth_error_to_response(e, &[]),
    };
    let users = state.auth.list_users().unwrap_or_default();
    let uname_map: HashMap<i64, String> = users.into_iter().map(|u| (u.id, u.username)).collect();

    let out: Vec<Value> = keys
        .into_iter()
        .map(|k| {
            json!({
                "id": k.id,
                "user_id": k.user_id,
                "owner_username": uname_map.get(&k.user_id),
                "key_prefix": k.key_prefix,
                "name": k.name,
                "description": k.description,
                "enabled": k.enabled,
                "expires_at": k.expires_at,
                "model_permissions": k.model_permissions,
                "created_at": k.created_at,
            })
        })
        .collect();
    Json(out).into_response()
}

pub async fn update_api_key(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    AxumPath(key_id): AxumPath<i64>,
    Json(body): Json<Value>,
) -> Response {
    let path = format!("/v1/admin/keys/{key_id}");
    if let Err(resp) = require_auth(
        &state,
        "PUT",
        &path,
        &headers,
        peer.0,
        &["keys:manage"],
    ) {
        return resp;
    }
    let Some(obj) = body.as_object() else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "detail": "Request body must be a JSON object" })),
        )
            .into_response();
    };
    let mut patch = ApiKeyUpdatePatch::default();
    if let Some(v) = obj.get("name") {
        let Some(s) = v.as_str() else {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({ "detail": "API key name must be a string" })),
            )
                .into_response();
        };
        patch.name = Some(s.to_string());
    }
    if let Some(v) = obj.get("description") {
        patch.description = Some(v.as_str().map(String::from));
    }
    if let Some(v) = obj.get("enabled") {
        patch.enabled = v.as_bool().or_else(|| v.as_i64().map(|n| n != 0));
    }
    if let Some(v) = obj.get("expires_at") {
        patch.expires_at = Some(v.as_str().map(String::from));
    }
    if let Some(v) = obj.get("rate_limit_max_failures") {
        patch.rate_limit_max_failures = Some(v.as_i64());
    }
    if let Some(v) = obj.get("rate_limit_window_seconds") {
        patch.rate_limit_window_seconds = Some(v.as_i64());
    }
    if let Some(v) = obj.get("rate_limit_ban_seconds") {
        patch.rate_limit_ban_seconds = Some(v.as_i64());
    }
    let model_perms: Option<Vec<ModelPermission>> = match obj.get("model_permissions") {
        Some(v) => match serde_json::from_value(v.clone()) {
            Ok(p) => Some(p),
            Err(e) => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({ "detail": format!("Invalid model_permissions: {e}") })),
                )
                    .into_response()
            }
        },
        None => None,
    };

    match state
        .auth
        .update_api_key(key_id, &patch, model_perms.as_deref())
    {
        Ok(true) => Json(json!({ "ok": true })).into_response(),
        Ok(false) => (
            StatusCode::NOT_FOUND,
            Json(json!({ "detail": "API key not found" })),
        )
            .into_response(),
        Err(e) => auth_error_to_response(e, &[]),
    }
}

pub async fn delete_api_key(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    AxumPath(key_id): AxumPath<i64>,
) -> Response {
    if let Err(resp) = require_auth(
        &state,
        "DELETE",
        "/v1/admin/keys",
        &headers,
        peer.0,
        &["keys:manage"],
    ) {
        return resp;
    }
    match state.auth.delete_api_key(key_id) {
        Ok(true) => Json(json!({ "ok": true })).into_response(),
        Ok(false) => (
            StatusCode::NOT_FOUND,
            Json(json!({ "detail": "API key not found" })),
        )
            .into_response(),
        Err(e) => auth_error_to_response(e, &[]),
    }
}

pub async fn reveal_api_key(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    AxumPath(key_id): AxumPath<i64>,
) -> Response {
    if let Err(resp) = require_auth(
        &state,
        "GET",
        "/v1/admin/keys",
        &headers,
        peer.0,
        &["keys:manage"],
    ) {
        return resp;
    }
    match state.auth.reveal_api_key(key_id) {
        Ok(Some(plaintext)) => Json(json!({ "key": plaintext })).into_response(),
        Ok(None) => (
            StatusCode::NOT_FOUND,
            Json(json!({ "detail": "API key not found" })),
        )
            .into_response(),
        Err(e) => auth_error_to_response(e, &[]),
    }
}

#[derive(Debug, Deserialize)]
pub struct ListUsersQuery {
    pub source: Option<String>,
}

pub async fn list_users(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    Query(q): Query<ListUsersQuery>,
) -> Response {
    if let Err(resp) = require_auth(
        &state,
        "GET",
        "/v1/admin/users",
        &headers,
        peer.0,
        &["users:manage"],
    ) {
        return resp;
    }
    match state.auth.list_users_filtered(q.source.as_deref()) {
        Ok(users) => {
            let out: Vec<Value> = users
                .into_iter()
                .map(|u| {
                    json!({
                        "id": u.id,
                        "username": u.username,
                        "source": u.source,
                        "enabled": u.enabled,
                        "must_change_password": u.must_change_password,
                        "permissions": u.permissions,
                        "created_at": u.created_at,
                    })
                })
                .collect();
            Json(out).into_response()
        }
        Err(e) => auth_error_to_response(e, &[]),
    }
}

pub async fn change_user_password(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    AxumPath(user_id): AxumPath<i64>,
    Json(body): Json<Value>,
) -> Response {
    let path = format!("/v1/admin/users/{user_id}/password");
    let principal = match require_auth(&state, "PUT", &path, &headers, peer.0, &[]) {
        Ok(Some(p)) => p,
        Ok(None) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({ "detail": "Authentication disabled" })),
            )
                .into_response()
        }
        Err(resp) => return resp,
    };
    if principal.is_api_key() {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({ "detail": "Cannot change another user's password" })),
        )
            .into_response();
    }
    let Some(obj) = body.as_object() else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "detail": "Request body must be a JSON object" })),
        )
            .into_response();
    };
    let has_current = obj.contains_key("current_password");
    let current_password = obj.get("current_password").and_then(Value::as_str);
    let Some(new_password) = obj.get("new_password").and_then(Value::as_str) else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "detail": "new_password must be a string" })),
        )
            .into_response();
    };

    match state.auth.change_password_for_caller(
        principal.user(),
        user_id,
        has_current,
        current_password,
        new_password,
    ) {
        Ok(()) => Json(json!({ "ok": true })).into_response(),
        Err(e) => auth_error_to_response(e, &[]),
    }
}
