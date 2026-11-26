use axum::extract::{Path as AxumPath, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::app_state::SharedState;
use crate::auth_guard::{require_auth, MaybePeerAddr};

/// Exact `v4.2.0` single-node rate-limit / ban admin endpoints (`security_routes.py`).

pub async fn get_rate_limit_config(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
) -> Response {
    if let Err(resp) = require_auth(
        &state,
        "GET",
        "/v1/admin/security/rate-limit",
        &headers,
        peer.0,
        &["admin"],
    ) {
        return resp;
    }
    let cfg = state.auth.rate_limiter().get_config();
    Json(cfg).into_response()
}

#[derive(Debug, Deserialize)]
struct LayerUpdate {
    max_failures: Option<usize>,
    window_seconds: Option<u64>,
    ban_seconds: Option<u64>,
}

#[derive(Debug, Deserialize)]
pub struct RateLimitUpdatePayload {
    ip: Option<LayerUpdate>,
    key: Option<LayerUpdate>,
}

pub async fn update_rate_limit_config(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    Json(body): Json<RateLimitUpdatePayload>,
) -> Response {
    if let Err(resp) = require_auth(
        &state,
        "PUT",
        "/v1/admin/security/rate-limit",
        &headers,
        peer.0,
        &["admin"],
    ) {
        return resp;
    }
    if let Some(ip) = body.ip {
        state
            .auth
            .rate_limiter()
            .update_ip_config(ip.max_failures, ip.window_seconds, ip.ban_seconds);
    }
    if let Some(key) = body.key {
        state
            .auth
            .rate_limiter()
            .update_key_config(key.max_failures, key.window_seconds, key.ban_seconds);
    }
    Json(json!({ "ok": true })).into_response()
}

pub async fn get_banned_ips(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
) -> Response {
    if let Err(resp) = require_auth(
        &state,
        "GET",
        "/v1/admin/security/banned-ips",
        &headers,
        peer.0,
        &["admin"],
    ) {
        return resp;
    }
    Json(state.auth.rate_limiter().get_banned_ips()).into_response()
}

pub async fn unban_ip(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if let Err(resp) = require_auth(
        &state,
        "POST",
        "/v1/admin/security/unban-ip",
        &headers,
        peer.0,
        &["admin"],
    ) {
        return resp;
    }
    let ip = body.get("ip").and_then(Value::as_str).unwrap_or("");
    if ip.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "detail": "ip required" })),
        )
            .into_response();
    }
    state.auth.rate_limiter().unban_ip(ip);
    Json(json!({ "ok": true })).into_response()
}

pub async fn unban_all_ips(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
) -> Response {
    if let Err(resp) = require_auth(
        &state,
        "POST",
        "/v1/admin/security/unban-all-ips",
        &headers,
        peer.0,
        &["admin"],
    ) {
        return resp;
    }
    let unbanned = state.auth.rate_limiter().unban_all_ips();
    Json(json!({ "unbanned": unbanned })).into_response()
}

pub async fn get_banned_keys(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
) -> Response {
    if let Err(resp) = require_auth(
        &state,
        "GET",
        "/v1/admin/security/banned-keys",
        &headers,
        peer.0,
        &["admin"],
    ) {
        return resp;
    }
    Json(state.auth.rate_limiter().get_banned_keys()).into_response()
}

pub async fn unban_key(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if let Err(resp) = require_auth(
        &state,
        "POST",
        "/v1/admin/security/unban-key",
        &headers,
        peer.0,
        &["admin"],
    ) {
        return resp;
    }
    let ip = body.get("ip").and_then(Value::as_str).unwrap_or("");
    let key_id = body.get("key_id").and_then(Value::as_i64);
    let (false, Some(kid)) = (ip.is_empty(), key_id) else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "detail": "ip and key_id required" })),
        )
            .into_response();
    };
    state.auth.rate_limiter().unban_key(ip, kid);
    Json(json!({ "ok": true })).into_response()
}

pub async fn unban_all_keys(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
) -> Response {
    if let Err(resp) = require_auth(
        &state,
        "POST",
        "/v1/admin/security/unban-all-keys",
        &headers,
        peer.0,
        &["admin"],
    ) {
        return resp;
    }
    let unbanned = state.auth.rate_limiter().unban_all_keys();
    Json(json!({ "unbanned": unbanned })).into_response()
}

pub async fn get_key_banned(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    AxumPath(key_id): AxumPath<i64>,
) -> Response {
    let path = format!("/v1/admin/keys/{key_id}/banned");
    if let Err(resp) = require_auth(&state, "GET", &path, &headers, peer.0, &["admin"]) {
        return resp;
    }
    Json(state.auth.rate_limiter().get_key_bans(key_id)).into_response()
}

pub async fn unban_key_ip(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    AxumPath(key_id): AxumPath<i64>,
    Json(body): Json<Value>,
) -> Response {
    let path = format!("/v1/admin/keys/{key_id}/unban");
    if let Err(resp) = require_auth(&state, "POST", &path, &headers, peer.0, &["admin"]) {
        return resp;
    }
    let ip = body.get("ip").and_then(Value::as_str).unwrap_or("");
    if ip.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "detail": "ip required" })),
        )
            .into_response();
    }
    state.auth.rate_limiter().unban_key(ip, key_id);
    Json(json!({ "ok": true })).into_response()
}

pub async fn unban_key_all(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    AxumPath(key_id): AxumPath<i64>,
) -> Response {
    let path = format!("/v1/admin/keys/{key_id}/unban-all");
    if let Err(resp) = require_auth(&state, "POST", &path, &headers, peer.0, &["admin"]) {
        return resp;
    }
    let unbanned = state.auth.rate_limiter().unban_key_all(key_id);
    Json(json!({ "unbanned": unbanned })).into_response()
}
