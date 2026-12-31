use axum::extract::{Path as AxumPath, Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use xf_registry::{ModelType, RegistryError};

use crate::app_state::SharedState;
use crate::auth_guard::{require_auth, MaybePeerAddr};
use crate::routes::catalog_cache;
use crate::routes::cluster_routes::DetailedQuery;

fn registry_error_to_response(err: RegistryError) -> Response {
    let status = match &err {
        RegistryError::UnsupportedModelType(_)
        | RegistryError::InvalidSpec(_)
        | RegistryError::ModelNotFound(_)
        | RegistryError::AlreadyExists(_)
        | RegistryError::CannotUnregisterBuiltin(_) => StatusCode::BAD_REQUEST,
        RegistryError::UpstreamFetch(_) => StatusCode::BAD_GATEWAY,
        RegistryError::Io(_) | RegistryError::Json(_) => StatusCode::INTERNAL_SERVER_ERROR,
    };
    (status, Json(json!({ "detail": err.to_string() }))).into_response()
}

fn registry_response<T: Serialize>(result: Result<T, RegistryError>) -> Response {
    match result {
        Ok(data) => Json(data).into_response(),
        Err(err) => registry_error_to_response(err),
    }
}

async fn cached_registry_response<T: Serialize + Send + 'static>(
    operation: impl FnOnce() -> Result<T, RegistryError> + Send + 'static,
) -> Response {
    match tokio::task::spawn_blocking(operation).await {
        Ok(result) => registry_response(result),
        Err(err) => registry_error_to_response(RegistryError::Io(std::io::Error::other(err))),
    }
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
    let Some(kind) = ModelType::parse(&model_type)
        .filter(|&kind| q.detailed && catalog_cache::supports_cache_status(kind))
    else {
        return registry_response(state.registry.list_model_registrations(&model_type, q.detailed));
    };
    cached_registry_response(move || {
        let mut items = state.registry.list_model_registrations(&model_type, true)?;
        catalog_cache::annotate_registrations(&state, kind, &mut items);
        Ok(items)
    })
    .await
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
    let Some(kind) = ModelType::parse(&model_type).filter(|&kind| catalog_cache::supports_cache_status(kind))
    else {
        return registry_response(state.registry.get_model_registration(&model_type, &model_name));
    };
    cached_registry_response(move || {
        let mut item = state.registry.get_model_registration(&model_type, &model_name)?;
        catalog_cache::annotate_registrations(&state, kind, std::slice::from_mut(&mut item));
        Ok(item)
    })
    .await
}

#[derive(Debug, Deserialize)]
pub struct RegisterModelPayload {
    pub model: String,
    #[serde(default)]
    pub persist: bool,
}

pub async fn preview_hf_card(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    Json(query): Json<xf_registry::hf_card::Preview>,
) -> Response {
    if let Err(resp) = require_auth(
        &state,
        "POST",
        "/v1/models/huggingface/preview",
        &headers,
        peer.0,
        &["models:register"],
    ) {
        return resp;
    }
    registry_response(xf_registry::hf_card::preview(&state.registry, query).await)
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
    let Some(kind) = ModelType::parse(&model_type).filter(|&kind| catalog_cache::supports_cache_status(kind))
    else {
        return registry_response(state.registry.get_model_versions(&model_type, &model_name));
    };
    cached_registry_response(move || {
        let mut versions = state.registry.get_model_versions(&model_type, &model_name)?;
        let registration = state.registry.get_model_registration(&model_type, &model_name)?;
        catalog_cache::annotate_versions(&state, kind, &registration, &mut versions);
        Ok(versions)
    })
    .await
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

/// `POST /v1/models/llm/auto-register` (`models:register`).
pub async fn auto_register_llm(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    Json(raw): Json<Value>,
) -> Response {
    if let Err(resp) = require_auth(
        &state,
        "POST",
        "/v1/models/llm/auto-register",
        &headers,
        peer.0,
        &["models:register"],
    ) {
        return resp;
    }
    let Some(obj) = raw.as_object() else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "detail": "Invalid request body" })),
        )
            .into_response();
    };
    let (Some(model_path), Some(model_family)) = (
        obj.get("model_path").and_then(Value::as_str),
        obj.get("model_family").and_then(Value::as_str),
    ) else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "detail": "Missing required fields `model_path` and `model_family`" })),
        )
            .into_response();
    };
    match state.registry.auto_register_llm(model_path, model_family) {
        Ok(spec) => Json(spec).into_response(),
        Err(e) => registry_error_to_response(e),
    }
}

/// `POST /v1/models/update_type` (`models:register`).
pub async fn update_model_type(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    Json(raw): Json<Value>,
) -> Response {
    if let Err(resp) = require_auth(
        &state,
        "POST",
        "/v1/models/update_type",
        &headers,
        peer.0,
        &["models:register"],
    ) {
        return resp;
    }
    let Some(model_type) = raw
        .as_object()
        .and_then(|o| o.get("model_type"))
        .and_then(Value::as_str)
    else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "detail": "Invalid request body" })),
        )
            .into_response();
    };
    match state.registry.update_model_type(model_type).await {
        Ok(_updated_type) => Json(json!({
            "data": {
                "model_type": model_type,
                "message": format!("Successfully updated model type: {model_type}"),
            }
        }))
        .into_response(),
        Err(e) => registry_error_to_response(e),
    }
}

/// `POST /v1/models/update_spec` (`models:register`).
pub async fn update_model_spec(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    Json(raw): Json<Value>,
) -> Response {
    if let Err(resp) = require_auth(
        &state,
        "POST",
        "/v1/models/update_spec",
        &headers,
        peer.0,
        &["models:register"],
    ) {
        return resp;
    }
    let Some(obj) = raw.as_object() else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "detail": "Invalid request body" })),
        )
            .into_response();
    };
    let (Some(model_type), Some(model_name)) = (
        obj.get("model_type").and_then(Value::as_str),
        obj.get("model_name").and_then(Value::as_str),
    ) else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "detail": "Invalid request body" })),
        )
            .into_response();
    };
    match state.registry.update_model_spec(model_type, model_name).await {
        Ok((_updated_type, updated_name)) => Json(json!({
            "data": {
                "model_type": model_type,
                "model_name": updated_name,
                "message": format!("Successfully updated model: {updated_name}"),
            }
        }))
        .into_response(),
        Err(e) => registry_error_to_response(e),
    }
}

/// `GET /v1/models/vllm-supported` (public).
pub async fn get_vllm_supported(State(state): State<SharedState>) -> impl IntoResponse {
    let enabled = state.supervisor.model_virtualenv_enabled();
    let installed = if enabled {
        None
    } else {
        state.supervisor.fallback_python_venv()
            .and_then(|fallback| xf_registry::installed_vllm_version(&fallback.join("Lib").join("site-packages")))
            .or_else(|| state.supervisor.abi_config().abi_site_packages.values()
                .flatten().find_map(|dir| xf_registry::installed_vllm_version(dir)))
    };
    Json(xf_registry::vllm_supported_response(enabled, installed.as_deref()))
}
