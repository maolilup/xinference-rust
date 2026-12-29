use axum::extract::{Path as AxumPath, Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use rand::RngCore;
use serde::Deserialize;
use serde_json::{json, Value};
use xf_registry::{ModelType, RegistryFacade};
use xf_runtime::DownloadManagerError;

use crate::app_state::SharedState;
use crate::auth_guard::{require_auth, MaybePeerAddr};
use crate::routes::cache_artifacts;
use crate::routes::virtualenv_routes::maintenance_err_to_response;

const FORBIDDEN_CLIENT_KEYS: &[&str] = &[
    "worker_exe",
    "worker_args",
    "source_file",
    "resuming_hold_ms",
    "pausing_hold_ms",
    "chunk_bytes",
    "chunk_delay_ms",
    "ephemeral_command",
];

const ALLOWED_CACHE_KEYS: &[&str] = &[
    "model_name",
    "model_type",
    "model_engine",
    "model_size_in_billions",
    "model_format",
    "quantization",
    "gguf_quantization",
    "download_hub",
    "model_path",
    "enable_virtual_env",
    "virtual_env_packages",
    "model_uri",
    "revision",
    "peft_model_config",
];

fn download_err_to_response(err: DownloadManagerError) -> Response {
    let status = match &err {
        DownloadManagerError::BadRequest(_) => StatusCode::BAD_REQUEST,
        DownloadManagerError::Conflict(_) => StatusCode::CONFLICT,
        DownloadManagerError::CacheFailed { status, .. } => {
            StatusCode::from_u16(*status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR)
        }
        _ => StatusCode::INTERNAL_SERVER_ERROR,
    };
    (status, Json(json!({ "detail": err.to_string() }))).into_response()
}

fn gen_uuid_hex() -> String {
    let mut b = [0u8; 16];
    rand::thread_rng().fill_bytes(&mut b);
    hex::encode(b)
}

#[derive(Debug, Deserialize)]
pub struct CacheListQuery {
    pub model_name: Option<String>,
    pub worker_ip: Option<String>,
}

pub async fn list_cached_models(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    Query(q): Query<CacheListQuery>,
) -> Response {
    if let Err(resp) = require_auth(
        &state,
        "GET",
        "/v1/cache/models",
        &headers,
        peer.0,
        &["cache:list"],
    ) {
        return resp;
    }
    let result = tokio::task::spawn_blocking(move || {
        let tasks = state
            .downloads
            .store()
            .list_all()
            .map_err(DownloadManagerError::from)?;
        let mut list = state
            .maintenance
            .list_cached_models_with_downloads(q.model_name.as_deref(), &tasks);
        enrich_cached_model_metadata(&state.registry, &mut list);
        list.retain(|row| cache_artifacts::registered_gguf_is_ready(&state.registry, row));
        Ok::<_, DownloadManagerError>(list)
    })
    .await;
    match result {
        Ok(Ok(list)) => Json(json!({ "list": list })).into_response(),
        Ok(Err(err)) => download_err_to_response(err),
        Err(err) => {
            tracing::error!(%err, "Cache list operation failed");
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "detail": "Cache list operation failed" })),
            )
                .into_response()
        }
    }
}

fn enrich_cached_model_metadata(registry: &RegistryFacade, rows: &mut [Value]) {
    if rows.is_empty() {
        return;
    }
    let names: std::collections::HashMap<_, _> = ModelType::ALL
        .into_iter()
        .flat_map(|model_type| {
            registry
                .list_model_registrations(model_type.as_api_str(), false)
                .unwrap_or_default()
                .into_iter()
                .filter_map(move |row| {
                    row["model_name"]
                        .as_str()
                        .map(|name| (name.replace('.', "_"), (name.to_string(), model_type)))
                })
        })
        .collect();
    for row in rows {
        let Some(old_name) = row["model_name"].as_str() else {
            continue;
        };
        if let Some((name, model_type)) = names.get(&old_name.replace('.', "_")) {
            if let Some(version) = row["model_version"]
                .as_str()
                .and_then(|version| version.strip_prefix(old_name))
                .filter(|suffix| suffix.starts_with("--"))
            {
                row["model_version"] = json!(format!("{name}{version}"));
            }
            row["model_name"] = json!(name);
            row["model_type"] = json!(model_type.as_api_str());
        }
        if let Some(engine) = row["model_engine"].as_str() {
            row["model_engine"] = json!([engine]);
            continue;
        }
        let (Some(model_name), Some(model_type)) =
            (row["model_name"].as_str(), row["model_type"].as_str())
        else {
            continue;
        };
        if let Ok(engines) = registry.query_engines_by_model_name(Some(model_type), model_name) {
            let mut engines: Vec<_> = engines
                .into_iter()
                .filter_map(|(engine, specs)| {
                    let matches = specs.iter().any(|spec| {
                        (row["model_format"].is_null()
                            || spec["model_format"] == row["model_format"])
                            && (row["model_size_in_billions"].is_null()
                                || spec["model_size_in_billions"] == row["model_size_in_billions"])
                            && (row["quantization"].is_null()
                                || spec["quantizations"]
                                    .as_array()
                                    .is_some_and(|q| q.contains(&row["quantization"])))
                    });
                    matches.then_some(engine)
                })
                .collect();
            if !engines.is_empty() {
                engines.sort_unstable();
                row["model_engine"] = json!(engines);
            }
        }
    }
}

pub async fn cache_model(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if let Err(resp) = require_auth(
        &state,
        "POST",
        "/v1/cache/models",
        &headers,
        peer.0,
        &["models:write"],
    ) {
        return resp;
    }
    let Some(obj) = body.as_object() else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "detail": "Invalid input. Expected a JSON object." })),
        )
            .into_response();
    };
    if obj.keys().any(|k| k.starts_with('_')) {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "detail": "Internal fields starting with `_` are not allowed" })),
        )
            .into_response();
    }
    for forbidden in FORBIDDEN_CLIENT_KEYS {
        if obj.contains_key(*forbidden) {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({ "detail": format!("Client-supplied execution parameter `{forbidden}` is forbidden") })),
            )
                .into_response();
        }
    }
    let Some(model_name) = obj
        .get("model_name")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
    else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "detail": "Invalid input. Please specify `model_name`." })),
        )
            .into_response();
    };
    let model_type = obj
        .get("model_type")
        .and_then(|v| v.as_str())
        .unwrap_or("LLM");
    let norm_type = if model_type.eq_ignore_ascii_case("llm") {
        "LLM".to_string()
    } else {
        model_type.to_ascii_lowercase()
    };
    let model_engine = obj
        .get("model_engine")
        .and_then(|v| v.as_str())
        .map(String::from);
    if norm_type == "LLM" && model_engine.as_deref().unwrap_or("").is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "detail": "Invalid input. Please specify `model_engine`." })),
        )
            .into_response();
    }

    let cache_uid = obj
        .get("cache_uid")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(String::from)
        .unwrap_or_else(gen_uuid_hex);
    let model_version = obj
        .get("model_version")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(String::from)
        .unwrap_or_else(|| default_cache_directory(model_name, &norm_type, &body));

    let mut sanitized = serde_json::Map::new();
    for key in ALLOWED_CACHE_KEYS {
        if let Some(val) = obj.get(*key) {
            sanitized.insert((*key).to_string(), val.clone());
        }
    }
    // Always populate upstream v4.2.0 `cache_builtin_model` required keyword parameters so
    // `POST /v1/downloads/{cache_uid}/resume` after rolling back to Python v4.2.0 succeeds 1:1.
    // Do NOT inject `model_version` into `payload` (it belongs in the dedicated DB column; passing
    // it inside `**kwargs` breaks upstream model constructors).
    sanitized.insert("cache_uid".to_string(), json!(cache_uid));
    sanitized.insert("model_name".to_string(), json!(model_name));
    sanitized.insert("model_type".to_string(), json!(norm_type));
    sanitized
        .entry("model_size_in_billions".to_string())
        .or_insert(Value::Null);
    sanitized
        .entry("model_format".to_string())
        .or_insert(Value::Null);
    sanitized
        .entry("quantization".to_string())
        .or_insert(Value::Null);
    sanitized
        .entry("model_engine".to_string())
        .or_insert_with(|| {
            model_engine
                .clone()
                .map(Value::String)
                .unwrap_or(Value::Null)
        });
    sanitized
        .entry("download_hub".to_string())
        .or_insert(Value::Null);

    match state
        .downloads
        .cache_model(
            cache_uid,
            model_name.to_string(),
            norm_type,
            model_engine,
            model_version,
            Value::Object(sanitized),
        )
        .await
    {
        Ok(result) => Json(result).into_response(),
        Err(e) => download_err_to_response(e),
    }
}

fn default_cache_directory(model_name: &str, model_type: &str, body: &Value) -> String {
    if let (Some(format), Some(quantization)) =
        (body["model_format"].as_str(), body["quantization"].as_str())
    {
        if model_type == "LLM" {
            let size = &body["model_size_in_billions"];
            if size.is_number() || size.is_string() {
                let size = size.as_str().map_or_else(|| size.to_string(), String::from);
                return format!(
                    "{}-{format}-{size}b-{quantization}",
                    model_name.replace('.', "_")
                );
            }
        }
        if matches!(model_type, "embedding" | "rerank") {
            return format!("{model_name}-{format}-{quantization}");
        }
    }
    model_name.replace('.', "_")
}

#[derive(Debug, Deserialize)]
pub struct CacheVersionQuery {
    pub model_version: Option<String>,
    pub worker_ip: Option<String>,
}

pub async fn list_model_files(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    Query(q): Query<CacheVersionQuery>,
) -> Response {
    if let Err(resp) = require_auth(
        &state,
        "GET",
        "/v1/cache/models/files",
        &headers,
        peer.0,
        &["cache:list"],
    ) {
        return resp;
    }
    let paths = match q.model_version.as_deref() {
        Some(mv) => match state.maintenance.list_model_files(mv) {
            Ok(p) => p,
            Err(e) => return maintenance_err_to_response(e),
        },
        None => Vec::new(),
    };
    Json(json!({
        "model_version": q.model_version,
        "worker_ip": q.worker_ip,
        "paths": paths,
    }))
    .into_response()
}

pub async fn confirm_and_remove_model(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    Query(q): Query<CacheVersionQuery>,
) -> Response {
    if let Err(resp) = require_auth(
        &state,
        "DELETE",
        "/v1/cache/models",
        &headers,
        peer.0,
        &["cache:delete"],
    ) {
        return resp;
    }
    let Some(mv) = q.model_version.as_deref().filter(|s| !s.trim().is_empty()) else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "detail": "model_version is required" })),
        )
            .into_response();
    };
    match state.maintenance.remove_cached_model(mv) {
        Ok(removed) => Json(json!({ "result": removed })).into_response(),
        Err(e) => maintenance_err_to_response(e),
    }
}

pub async fn get_cache_model_progress(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    AxumPath(cache_uid): AxumPath<String>,
) -> Response {
    let path = format!("/v1/cache/models/{cache_uid}/progress");
    if let Err(resp) = require_auth(&state, "GET", &path, &headers, peer.0, &["models:read"]) {
        return resp;
    }
    match state.downloads.get_progress(&cache_uid) {
        Ok(v) => Json(v).into_response(),
        Err(e) => download_err_to_response(e),
    }
}

pub async fn cancel_cache_model(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    AxumPath(cache_uid): AxumPath<String>,
) -> Response {
    let path = format!("/v1/cache/models/{cache_uid}/cancel");
    if let Err(resp) = require_auth(&state, "POST", &path, &headers, peer.0, &["models:write"]) {
        return resp;
    }
    match state.downloads.cancel_download(&cache_uid) {
        Ok(()) => Json(Value::Null).into_response(),
        Err(e) => download_err_to_response(e),
    }
}

pub async fn list_model_downloads(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
) -> Response {
    if let Err(resp) = require_auth(
        &state,
        "GET",
        "/v1/downloads",
        &headers,
        peer.0,
        &["models:read"],
    ) {
        return resp;
    }
    match state.downloads.list_downloads() {
        Ok(list) => Json(json!({ "list": list })).into_response(),
        Err(e) => download_err_to_response(e),
    }
}

pub async fn pause_download(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    AxumPath(cache_uid): AxumPath<String>,
) -> Response {
    let path = format!("/v1/downloads/{cache_uid}/pause");
    if let Err(resp) = require_auth(&state, "POST", &path, &headers, peer.0, &["models:write"]) {
        return resp;
    }
    match state.downloads.pause_download(&cache_uid) {
        Ok(rec) => Json(rec).into_response(),
        Err(e) => download_err_to_response(e),
    }
}

pub async fn resume_download(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    AxumPath(cache_uid): AxumPath<String>,
) -> Response {
    let path = format!("/v1/downloads/{cache_uid}/resume");
    if let Err(resp) = require_auth(&state, "POST", &path, &headers, peer.0, &["models:write"]) {
        return resp;
    }
    match state.downloads.resume_download(&cache_uid) {
        Ok(rec) => Json(rec).into_response(),
        Err(e) => download_err_to_response(e),
    }
}

pub async fn delete_download(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    AxumPath(cache_uid): AxumPath<String>,
) -> Response {
    let path = format!("/v1/downloads/{cache_uid}");
    if let Err(resp) = require_auth(&state, "DELETE", &path, &headers, peer.0, &["cache:delete"]) {
        return resp;
    }
    match state.downloads.delete_download(&cache_uid) {
        Ok(res) => Json(res).into_response(),
        Err(e) => download_err_to_response(e),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allowed_cache_keys_accept_gguf_quantization_without_local_paths() {
        assert!(ALLOWED_CACHE_KEYS.contains(&"gguf_quantization"));
        assert!(!ALLOWED_CACHE_KEYS.contains(&"gguf_model_path"));
        for forbidden in FORBIDDEN_CLIENT_KEYS {
            assert!(!ALLOWED_CACHE_KEYS.contains(forbidden), "{forbidden}");
        }
    }
}
