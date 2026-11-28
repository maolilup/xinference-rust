use axum::body::Bytes;
use axum::extract::{Path as AxumPath, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::{json, Value};

use crate::app_state::SharedState;
use crate::auth_guard::{require_auth, MaybePeerAddr};
use crate::ops_service::{validate_relaunch_body, OpsError};
use crate::routes::cluster_routes::CONTRACT_VERSION;

fn parse_optional_json_value(bytes: &[u8]) -> Result<Value, OpsError> {
    if bytes.iter().all(|b| b.is_ascii_whitespace()) {
        return Ok(json!({}));
    }
    let v: Value = serde_json::from_slice(bytes)
        .map_err(|_| OpsError::BadRequest("Invalid JSON request body".into()))?;
    if !v.is_object() {
        return Err(OpsError::BadRequest(
            "Expected python_executable, request_id and/or version".into(),
        ));
    }
    Ok(v)
}

/// `GET /v1/address` (public).
pub async fn get_address(State(state): State<SharedState>) -> impl IntoResponse {
    Json(state.bind_addr.clone())
}

/// `GET /v1/supervisor` (`admin`).
pub async fn get_supervisor_info(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
) -> Response {
    if let Err(resp) = require_auth(&state, "GET", "/v1/supervisor", &headers, peer.0, &["admin"]) {
        return resp;
    }
    Json(json!({ "supervisor_ip": state.bind_addr })).into_response()
}

/// `DELETE /v1/clusters` (`admin`).
pub async fn abort_cluster(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
) -> Response {
    if let Err(resp) = require_auth(&state, "DELETE", "/v1/clusters", &headers, peer.0, &["admin"])
    {
        return resp;
    }
    state.downloads.shutdown_all();
    state.supervisor.shutdown_all().await;
    state.shutdown_tx.send_replace(true);
    Json(json!({ "result": true })).into_response()
}

/// `GET /v1/api/updates` (`admin`).
pub async fn get_api_updates(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
) -> Response {
    if let Err(resp) = require_auth(
        &state,
        "GET",
        "/v1/api/updates",
        &headers,
        peer.0,
        &["admin"],
    ) {
        return resp;
    }
    match state.ops.host_request("updates", json!({})).await {
        Ok(v) => Json(v).into_response(),
        Err(e) => e.into_response(),
    }
}

/// `POST /v1/api/relaunch` (`admin`).
pub async fn relaunch_api(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    if let Err(resp) = require_auth(
        &state,
        "POST",
        "/v1/api/relaunch",
        &headers,
        peer.0,
        &["admin"],
    ) {
        return resp;
    }
    if let Err(e) = validate_relaunch_body(&body, CONTRACT_VERSION) {
        return e.into_response();
    }
    let opts = match parse_optional_json_value(&body) {
        Ok(v) => v,
        Err(e) => return e.into_response(),
    };
    match state.ops.host_request("relaunch", opts).await {
        Ok(v) => (StatusCode::ACCEPTED, Json(v)).into_response(),
        Err(e) => e.into_response(),
    }
}

/// `GET /v1/api-relaunches` (`admin`).
pub async fn list_api_relaunches(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
) -> Response {
    if let Err(resp) = require_auth(
        &state,
        "GET",
        "/v1/api-relaunches",
        &headers,
        peer.0,
        &["admin"],
    ) {
        return resp;
    }
    match state.ops.host_request("list", json!({})).await {
        Ok(v) => Json(v).into_response(),
        Err(e) => e.into_response(),
    }
}

/// `GET /v1/api-relaunches/:operation_id` (`admin`).
pub async fn get_api_relaunch(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    AxumPath(operation_id): AxumPath<String>,
) -> Response {
    let path = format!("/v1/api-relaunches/{operation_id}");
    if let Err(resp) = require_auth(&state, "GET", &path, &headers, peer.0, &["admin"]) {
        return resp;
    }
    match state
        .ops
        .host_request("get", json!({ "operation_id": operation_id }))
        .await
    {
        Ok(v) => Json(v).into_response(),
        Err(e) => e.into_response(),
    }
}

/// `GET /v1/supervisor/updates` (`admin`).
pub async fn get_supervisor_updates(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
) -> Response {
    if let Err(resp) = require_auth(
        &state,
        "GET",
        "/v1/supervisor/updates",
        &headers,
        peer.0,
        &["admin"],
    ) {
        return resp;
    }
    match state.ops.host_request("supervisor-updates", json!({})).await {
        Ok(v) => Json(v).into_response(),
        Err(e) => e.into_response(),
    }
}

/// `POST /v1/supervisor/relaunch` (`admin`).
pub async fn relaunch_supervisor(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    if let Err(resp) = require_auth(
        &state,
        "POST",
        "/v1/supervisor/relaunch",
        &headers,
        peer.0,
        &["admin"],
    ) {
        return resp;
    }
    if let Err(e) = validate_relaunch_body(&body, CONTRACT_VERSION) {
        return e.into_response();
    }
    let opts = match parse_optional_json_value(&body) {
        Ok(v) => v,
        Err(e) => return e.into_response(),
    };
    match state.ops.host_request("supervisor-relaunch", opts).await {
        Ok(v) => (StatusCode::ACCEPTED, Json(v)).into_response(),
        Err(e) => e.into_response(),
    }
}

/// `GET /v1/supervisor-relaunches` (`admin`).
pub async fn list_supervisor_relaunches(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
) -> Response {
    if let Err(resp) = require_auth(
        &state,
        "GET",
        "/v1/supervisor-relaunches",
        &headers,
        peer.0,
        &["admin"],
    ) {
        return resp;
    }
    match state.ops.host_request("supervisor-list", json!({})).await {
        Ok(v) => Json(v).into_response(),
        Err(e) => e.into_response(),
    }
}

/// `GET /v1/supervisor-relaunches/:operation_id` (`admin`).
pub async fn get_supervisor_relaunch(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    AxumPath(operation_id): AxumPath<String>,
) -> Response {
    let path = format!("/v1/supervisor-relaunches/{operation_id}");
    if let Err(resp) = require_auth(&state, "GET", &path, &headers, peer.0, &["admin"]) {
        return resp;
    }
    match state
        .ops
        .host_request("supervisor-get", json!({ "operation_id": operation_id }))
        .await
    {
        Ok(v) => Json(v).into_response(),
        Err(e) => e.into_response(),
    }
}

/// `GET /v1/workers/:worker_address/updates` (`admin`).
pub async fn get_worker_updates(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    AxumPath(worker_address): AxumPath<String>,
) -> Response {
    let path = format!("/v1/workers/{worker_address}/updates");
    if let Err(resp) = require_auth(&state, "GET", &path, &headers, peer.0, &["admin"]) {
        return resp;
    }
    match state.ops.get_worker_updates(&worker_address).await {
        Ok(v) => Json(v).into_response(),
        Err(e) => e.into_response(),
    }
}

/// `POST /v1/workers/:worker_address/relaunch` (`admin`).
pub async fn relaunch_worker(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    AxumPath(worker_address): AxumPath<String>,
    body: Bytes,
) -> Response {
    let path = format!("/v1/workers/{worker_address}/relaunch");
    if let Err(resp) = require_auth(&state, "POST", &path, &headers, peer.0, &["admin"]) {
        return resp;
    }
    match state.ops.relaunch_worker(&worker_address, &body).await {
        Ok(rec) => (StatusCode::ACCEPTED, Json(rec)).into_response(),
        Err(e) => e.into_response(),
    }
}

/// `GET /v1/worker-relaunches` (`admin`).
pub async fn list_worker_relaunches(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
) -> Response {
    if let Err(resp) = require_auth(
        &state,
        "GET",
        "/v1/worker-relaunches",
        &headers,
        peer.0,
        &["admin"],
    ) {
        return resp;
    }
    Json(state.ops.list_worker_relaunches()).into_response()
}

/// `GET /v1/worker-relaunches/:operation_id` (`admin`).
pub async fn get_worker_relaunch(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    AxumPath(operation_id): AxumPath<String>,
) -> Response {
    let path = format!("/v1/worker-relaunches/{operation_id}");
    if let Err(resp) = require_auth(&state, "GET", &path, &headers, peer.0, &["admin"]) {
        return resp;
    }
    match state.ops.get_worker_relaunch(&operation_id) {
        Ok(rec) => Json(rec).into_response(),
        Err(e) => e.into_response(),
    }
}
