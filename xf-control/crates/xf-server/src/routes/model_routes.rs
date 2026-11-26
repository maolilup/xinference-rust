use axum::extract::{Path as AxumPath, Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::Deserialize;
use serde_json::{json, Value};
use xf_registry::RegistryError;

use crate::app_state::SharedState;
use crate::auth_guard::{require_auth, MaybePeerAddr};
use crate::routes::cluster_routes::DetailedQuery;

fn registry_error_to_response(err: RegistryError) -> Response {
    let status = match &err {
        RegistryError::UnsupportedModelType(_)
        | RegistryError::InvalidSpec(_)
        | RegistryError::ModelNotFound(_)
        | RegistryError::AlreadyExists(_)
        | RegistryError::CannotUnregisterBuiltin(_) => StatusCode::BAD_REQUEST,
        RegistryError::Io(_) | RegistryError::Json(_) => StatusCode::INTERNAL_SERVER_ERROR,
    };
    (status, Json(json!({ "detail": err.to_string() }))).into_response()
}

pub async fn get_model_families(State(state): State<SharedState>) -> impl IntoResponse {
    Json(state.registry.builtin_families())
}

pub async fn list_model_registrations(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    AxumPath(model_type): AxumPath<String>,
    Query(q): Query<DetailedQuery>,
) -> Response {
    let path = format!("/v1/model_registrations/{model_type}");
    if let Err(resp) = require_auth(&state, "GET", &path, &headers, peer.0, &["models:list"]) {
        return resp;
    }
    match state
        .registry
        .list_model_registrations(&model_type, q.detailed)
    {
        Ok(items) => Json(items).into_response(),
        Err(e) => registry_error_to_response(e),
    }
}

pub async fn get_model_registration(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    AxumPath((model_type, model_name)): AxumPath<(String, String)>,
) -> Response {
    let path = format!("/v1/model_registrations/{model_type}/{model_name}");
    if let Err(resp) = require_auth(&state, "GET", &path, &headers, peer.0, &["models:list"]) {
        return resp;
    }
    match state
        .registry
        .get_model_registration(&model_type, &model_name)
    {
        Ok(item) => Json(item).into_response(),
        Err(e) => registry_error_to_response(e),
    }
}

#[derive(Debug, Deserialize)]
pub struct RegisterModelPayload {
    pub model: String,
    #[serde(default)]
    pub persist: bool,
}

pub async fn register_model(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    AxumPath(model_type): AxumPath<String>,
    Json(body): Json<RegisterModelPayload>,
) -> Response {
    let path = format!("/v1/model_registrations/{model_type}");
    if let Err(resp) = require_auth(&state, "POST", &path, &headers, peer.0, &["models:register"]) {
        return resp;
    }
    match state
        .registry
        .register_custom_model(&model_type, &body.model, body.persist)
    {
        Ok(_) => Json(Value::Null).into_response(),
        Err(e) => registry_error_to_response(e),
    }
}

pub async fn unregister_model(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    AxumPath((model_type, model_name)): AxumPath<(String, String)>,
) -> Response {
    let path = format!("/v1/model_registrations/{model_type}/{model_name}");
    if let Err(resp) = require_auth(
        &state,
        "DELETE",
        &path,
        &headers,
        peer.0,
        &["models:register"],
    ) {
        return resp;
    }
    match state
        .registry
        .unregister_custom_model(&model_type, &model_name)
    {
        Ok(()) => Json(Value::Null).into_response(),
        Err(e) => registry_error_to_response(e),
    }
}

pub async fn get_model_versions(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    AxumPath((model_type, model_name)): AxumPath<(String, String)>,
) -> Response {
    let path = format!("/v1/models/{model_type}/{model_name}/versions");
    if let Err(resp) = require_auth(&state, "GET", &path, &headers, peer.0, &["models:list"]) {
        return resp;
    }
    match state.registry.get_model_versions(&model_type, &model_name) {
        Ok(items) => Json(items).into_response(),
        Err(e) => registry_error_to_response(e),
    }
}

pub async fn query_engines_default(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    AxumPath(model_name): AxumPath<String>,
) -> Response {
    let path = format!("/v1/engines/{model_name}");
    if let Err(resp) = require_auth(&state, "GET", &path, &headers, peer.0, &["models:list"]) {
        return resp;
    }
    match state.registry.query_engines_by_model_name(None, &model_name) {
        Ok(engines) => Json(engines).into_response(),
        Err(e) => registry_error_to_response(e),
    }
}

pub async fn query_engines_typed(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    AxumPath((model_type, model_name)): AxumPath<(String, String)>,
) -> Response {
    let path = format!("/v1/engines/{model_type}/{model_name}");
    if let Err(resp) = require_auth(&state, "GET", &path, &headers, peer.0, &["models:list"]) {
        return resp;
    }
    match state
        .registry
        .query_engines_by_model_name(Some(&model_type), &model_name)
    {
        Ok(engines) => Json(engines).into_response(),
        Err(e) => registry_error_to_response(e),
    }
}

pub async fn realtime_not_implemented() -> Response {
    (
        StatusCode::NOT_IMPLEMENTED,
        Json(json!({
            "detail": "Realtime WebSocket (/v1/models/{model_uid}/realtime) is out of v1 scope"
        })),
    )
        .into_response()
}
