use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::{json, Value};

use crate::app_state::SharedState;
use crate::auth_guard::{require_auth, MaybePeerAddr};

pub async fn get_observability_settings(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
) -> Response {
    if let Err(resp) = require_auth(
        &state,
        "GET",
        "/v1/cluster/observability_settings",
        &headers,
        peer.0,
        &["settings:read"],
    ) {
        return resp;
    }
    Json(state.settings.observability_public()).into_response()
}

pub async fn put_observability_settings(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if let Err(resp) = require_auth(
        &state,
        "PUT",
        "/v1/cluster/observability_settings",
        &headers,
        peer.0,
        &["settings:write"],
    ) {
        return resp;
    }
    match state.settings.update_observability(Some(&body)) {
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

pub async fn reset_observability_settings(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
) -> Response {
    if let Err(resp) = require_auth(
        &state,
        "POST",
        "/v1/cluster/observability_settings/reset",
        &headers,
        peer.0,
        &["settings:write"],
    ) {
        return resp;
    }
    match state.settings.update_observability(None) {
        Ok(public_settings) => Json(public_settings).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "detail": e.to_string() })),
        )
            .into_response(),
    }
}
