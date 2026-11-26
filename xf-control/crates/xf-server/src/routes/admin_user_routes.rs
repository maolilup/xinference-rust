use axum::extract::{Path as AxumPath, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::{json, Value};
use xf_store::{normalize_scopes, ModelPermission};

use crate::app_state::SharedState;
use crate::auth_guard::{auth_error_to_response, require_auth, MaybePeerAddr};

fn parse_string_list(val: &Value) -> Option<Vec<String>> {
    let arr = val.as_array()?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        out.push(item.as_str()?.to_string());
    }
    Some(out)
}

/// `POST /v1/admin/users` (`users:manage`, returns `201 Created`).
pub async fn create_user(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    let principal = match require_auth(
        &state,
        "POST",
        "/v1/admin/users",
        &headers,
        peer.0,
        &["users:manage"],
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
    let permissions = match obj.get("permissions") {
        Some(v) => match parse_string_list(v) {
            Some(list) => list,
            None => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({ "detail": "Permissions must be a list of strings" })),
                )
                    .into_response()
            }
        },
        None => Vec::new(),
    };

    match state
        .auth
        .create_user_for_caller(principal.user(), username, password, &permissions)
    {
        Ok(id) => (
            StatusCode::CREATED,
            Json(json!({ "id": id, "username": username })),
        )
            .into_response(),
        Err(e) => auth_error_to_response(e, &[]),
    }
}

/// `GET /v1/admin/users/:user_id` (`users:manage`).
pub async fn get_user(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    AxumPath(user_id): AxumPath<i64>,
) -> Response {
    let path = format!("/v1/admin/users/{user_id}");
    if let Err(resp) = require_auth(&state, "GET", &path, &headers, peer.0, &["users:manage"]) {
        return resp;
    }
    match state.auth.get_user_by_id(user_id) {
        Ok(Some(u)) => Json(json!({
            "id": u.id,
            "username": u.username,
            "source": u.source,
            "enabled": u.enabled,
            "must_change_password": u.must_change_password,
            "permissions": u.permissions,
            "created_at": u.created_at,
        }))
        .into_response(),
        Ok(None) => (
            StatusCode::NOT_FOUND,
            Json(json!({ "detail": "User not found" })),
        )
            .into_response(),
        Err(e) => auth_error_to_response(e, &[]),
    }
}

/// `PUT /v1/admin/users/:user_id` (`users:manage`, with Layer A & B escalation guards).
pub async fn update_user(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    AxumPath(user_id): AxumPath<i64>,
    Json(body): Json<Value>,
) -> Response {
    let path = format!("/v1/admin/users/{user_id}");
    let principal = match require_auth(&state, "PUT", &path, &headers, peer.0, &["users:manage"]) {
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
    let Some(obj) = body.as_object() else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "detail": "Request body must be a JSON object" })),
        )
            .into_response();
    };
    let enabled = match obj.get("enabled") {
        None => None,
        Some(Value::Bool(b)) => Some(*b),
        Some(Value::Number(n)) if matches!(n.as_i64(), Some(0 | 1)) => {
            Some(n.as_i64() == Some(1))
        }
        Some(_) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({ "detail": "enabled must be a boolean" })),
            )
                .into_response()
        }
    };
    let permissions = match obj.get("permissions") {
        Some(v) => match parse_string_list(v) {
            Some(list) => Some(list),
            None => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({ "detail": "Permissions must be a list of strings" })),
                )
                    .into_response()
            }
        },
        None => None,
    };

    match state.auth.update_user_for_caller(
        principal.user(),
        user_id,
        enabled,
        permissions.as_deref(),
    ) {
        Ok(()) => Json(json!({ "ok": true })).into_response(),
        Err(e) => auth_error_to_response(e, &[]),
    }
}

/// `DELETE /v1/admin/users/:user_id` (`users:manage`, non-admin cannot delete admin).
pub async fn delete_user(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    AxumPath(user_id): AxumPath<i64>,
) -> Response {
    let path = format!("/v1/admin/users/{user_id}");
    let principal =
        match require_auth(&state, "DELETE", &path, &headers, peer.0, &["users:manage"]) {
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
    match state.auth.delete_user_for_caller(principal.user(), user_id) {
        Ok(()) => Json(json!({ "ok": true })).into_response(),
        Err(e) => auth_error_to_response(e, &[]),
    }
}

/// `GET /v1/admin/users/:user_id/permissions` (`users:manage`).
pub async fn get_user_permissions(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    AxumPath(user_id): AxumPath<i64>,
) -> Response {
    let path = format!("/v1/admin/users/{user_id}/permissions");
    if let Err(resp) = require_auth(&state, "GET", &path, &headers, peer.0, &["users:manage"]) {
        return resp;
    }
    match state.auth.get_user_by_id(user_id) {
        Ok(Some(u)) => Json(json!({ "permissions": u.permissions })).into_response(),
        Ok(None) => (
            StatusCode::NOT_FOUND,
            Json(json!({ "detail": "User not found" })),
        )
            .into_response(),
        Err(e) => auth_error_to_response(e, &[]),
    }
}

/// `PUT /v1/admin/users/:user_id/permissions` (`users:manage`).
pub async fn update_user_permissions(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    AxumPath(user_id): AxumPath<i64>,
    Json(body): Json<Value>,
) -> Response {
    let path = format!("/v1/admin/users/{user_id}/permissions");
    let principal = match require_auth(&state, "PUT", &path, &headers, peer.0, &["users:manage"]) {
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
    let perms = match body.get("permissions") {
        Some(v) => match parse_string_list(v) {
            Some(list) => list,
            None => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({ "detail": "Permissions must be a list of strings" })),
                )
                    .into_response()
            }
        },
        None => Vec::new(),
    };
    match state
        .auth
        .update_user_permissions_for_caller(principal.user(), user_id, &perms)
    {
        Ok(()) => Json(json!({ "ok": true })).into_response(),
        Err(e) => auth_error_to_response(e, &[]),
    }
}

/// `GET /v1/admin/keys/:key_id` (`keys:create` or `keys:manage`, non-admin limited to own keys).
pub async fn get_api_key(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    AxumPath(key_id): AxumPath<i64>,
) -> Response {
    let path = format!("/v1/admin/keys/{key_id}");
    let principal = match require_auth(&state, "GET", &path, &headers, peer.0, &[]) {
        Ok(Some(p)) => p,
        Ok(None) => {
            return (
                StatusCode::NOT_FOUND,
                Json(json!({ "detail": "API key not found" })),
            )
                .into_response()
        }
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
    let key = match state.auth.get_api_key_by_id(key_id) {
        Ok(Some(k)) => k,
        Ok(None) => {
            return (
                StatusCode::NOT_FOUND,
                Json(json!({ "detail": "API key not found" })),
            )
                .into_response()
        }
        Err(e) => return auth_error_to_response(e, &[]),
    };
    if !is_admin && key.user_id != caller.id {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({ "detail": "Access denied" })),
        )
            .into_response();
    }
    Json(json!({
        "id": key.id,
        "user_id": key.user_id,
        "key_prefix": key.key_prefix,
        "name": key.name,
        "description": key.description,
        "enabled": key.enabled,
        "expires_at": key.expires_at,
        "rate_limit_max_failures": key.rate_limit_max_failures,
        "rate_limit_window_seconds": key.rate_limit_window_seconds,
        "rate_limit_ban_seconds": key.rate_limit_ban_seconds,
        "model_permissions": key.model_permissions,
        "created_at": key.created_at,
    }))
    .into_response()
}

/// `GET /v1/admin/keys/:key_id/permissions` (`keys:create`).
pub async fn get_key_permissions(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    AxumPath(key_id): AxumPath<i64>,
) -> Response {
    let path = format!("/v1/admin/keys/{key_id}/permissions");
    let principal =
        match require_auth(&state, "GET", &path, &headers, peer.0, &["keys:create"]) {
            Ok(Some(p)) => p,
            Ok(None) => {
                return (
                    StatusCode::NOT_FOUND,
                    Json(json!({ "detail": "API key not found" })),
                )
                    .into_response()
            }
            Err(resp) => return resp,
        };
    let caller = principal.user();
    let scopes = normalize_scopes(caller.permissions.iter().map(String::as_str));
    let is_admin = scopes.contains("admin") || scopes.contains("keys:manage");
    match state.auth.get_api_key_by_id(key_id) {
        Ok(Some(k)) => {
            if !is_admin && k.user_id != caller.id {
                return (
                    StatusCode::FORBIDDEN,
                    Json(json!({ "detail": "Access denied" })),
                )
                    .into_response();
            }
            Json(json!({ "model_permissions": k.model_permissions })).into_response()
        }
        Ok(None) => (
            StatusCode::NOT_FOUND,
            Json(json!({ "detail": "API key not found" })),
        )
            .into_response(),
        Err(e) => auth_error_to_response(e, &[]),
    }
}

/// `PUT /v1/admin/keys/:key_id/permissions` (`keys:manage`).
pub async fn update_key_permissions(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    AxumPath(key_id): AxumPath<i64>,
    Json(body): Json<Value>,
) -> Response {
    let path = format!("/v1/admin/keys/{key_id}/permissions");
    if let Err(resp) = require_auth(&state, "PUT", &path, &headers, peer.0, &["keys:manage"]) {
        return resp;
    }
    let perms: Vec<ModelPermission> = match body.get("model_permissions") {
        Some(v) => match serde_json::from_value(v.clone()) {
            Ok(p) => p,
            Err(e) => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({ "detail": format!("Invalid model_permissions: {e}") })),
                )
                    .into_response()
            }
        },
        None => Vec::new(),
    };
    match state.auth.set_api_key_model_permissions(key_id, &perms) {
        Ok(true) => Json(json!({ "ok": true })).into_response(),
        Ok(false) => (
            StatusCode::NOT_FOUND,
            Json(json!({ "detail": "API key not found" })),
        )
            .into_response(),
        Err(e) => auth_error_to_response(e, &[]),
    }
}
