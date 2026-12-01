use axum::extract::{Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::Deserialize;
use serde_json::json;
use xf_runtime::MaintenanceError;

use crate::app_state::SharedState;
use crate::auth_guard::{require_auth, MaybePeerAddr};

pub(crate) fn maintenance_err_to_response(err: MaintenanceError) -> Response {
    let status = match &err {
        MaintenanceError::BadRequest(_) => StatusCode::BAD_REQUEST,
        MaintenanceError::Forbidden(_) => StatusCode::FORBIDDEN,
        MaintenanceError::NotFound(_) => StatusCode::NOT_FOUND,
        MaintenanceError::Io(_) => StatusCode::INTERNAL_SERVER_ERROR,
    };
    let detail = if status.is_server_error() {
        tracing::warn!(error = %err, "Maintenance operation failed");
        "Maintenance operation failed; see server logs for details".into()
    } else {
        err.to_string()
    };
    (status, Json(json!({ "detail": detail }))).into_response()
}

#[derive(Debug, Deserialize)]
pub struct VenvListQuery {
    pub model_name: Option<String>,
    pub model_engine: Option<String>,
    pub worker_ip: Option<String>,
}

pub async fn list_virtual_envs(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    Query(q): Query<VenvListQuery>,
) -> Response {
    if let Err(resp) = require_auth(
        &state,
        "GET",
        "/v1/virtualenvs",
        &headers,
        peer.0,
        &["virtualenv:list"],
    ) {
        return resp;
    }
    match tokio::task::spawn_blocking(move || {
        state
            .maintenance
            .list_virtual_envs(q.model_name.as_deref(), q.model_engine.as_deref())
    })
    .await
    {
        Ok(list) => Json(json!({ "list": list })).into_response(),
        Err(err) => maintenance_err_to_response(MaintenanceError::Io(std::io::Error::other(err))),
    }
}

#[derive(Debug, Deserialize)]
pub struct VenvPackagesQuery {
    pub model_name: String,
    pub model_engine: String,
    pub python_version: String,
    pub worker_ip: String,
}

pub async fn list_virtual_env_packages(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    Query(q): Query<VenvPackagesQuery>,
) -> Response {
    if let Err(resp) = require_auth(
        &state,
        "GET",
        "/v1/virtualenvs/packages",
        &headers,
        peer.0,
        &["virtualenv:list"],
    ) {
        return resp;
    }
    let result = tokio::task::spawn_blocking(move || {
        let packages = state.maintenance.list_virtual_env_packages(
            &q.model_name,
            &q.model_engine,
            &q.python_version,
        )?;
        Ok::<_, MaintenanceError>(json!({
            "model_name": q.model_name,
            "model_engine": q.model_engine,
            "python_version": q.python_version,
            "worker_ip": q.worker_ip,
            "packages": packages,
        }))
    })
    .await;
    match result {
        Ok(Ok(body)) => Json(body).into_response(),
        Ok(Err(err)) => maintenance_err_to_response(err),
        Err(err) => maintenance_err_to_response(MaintenanceError::Io(std::io::Error::other(err))),
    }
}

#[derive(Debug, Deserialize)]
pub struct VenvDeleteQuery {
    pub model_name: Option<String>,
    pub model_engine: Option<String>,
    pub python_version: Option<String>,
    pub worker_ip: Option<String>,
}

pub async fn remove_virtual_env(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    Query(q): Query<VenvDeleteQuery>,
) -> Response {
    if let Err(resp) = require_auth(
        &state,
        "DELETE",
        "/v1/virtualenvs",
        &headers,
        peer.0,
        &["virtualenv:delete"],
    ) {
        return resp;
    }
    let Some(model_name) = q.model_name.as_deref().filter(|s| !s.trim().is_empty()) else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "detail": "model_name parameter is required" })),
        )
            .into_response();
    };
    let running = state.supervisor.list_models();
    for info in running.values() {
        if info.get("model_name").and_then(|v| v.as_str()) == Some(model_name) {
            return (
                StatusCode::CONFLICT,
                Json(json!({ "detail": format!("Virtualenv for `{model_name}` is currently in use") })),
            )
                .into_response();
        }
    }
    match state.maintenance.remove_virtual_env(
        model_name,
        q.model_engine.as_deref(),
        q.python_version.as_deref(),
    ) {
        Ok(removed) => Json(json!({ "result": removed })).into_response(),
        Err(e) => maintenance_err_to_response(e),
    }
}
