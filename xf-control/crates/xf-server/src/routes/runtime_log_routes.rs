use axum::extract::{Query, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::{Extension, Json};
use serde::Deserialize;
use serde_json::json;

use crate::app_state::SharedState;
use crate::auth_guard::{require_auth, MaybePeerAddr};
use crate::runtime_log::{read_runtime_log, RuntimeLogHealth};

const DROPPED_RECORDS_HEADER: &str = "x-runtime-log-dropped-records";
const DROPPED_IMPORTANT_RECORDS_HEADER: &str = "x-runtime-log-dropped-important-records";

pub async fn list_runtime_log_sources(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
) -> Response {
    if let Err(resp) = require_auth(
        &state,
        "GET",
        "/v1/cluster/runtime-logs/sources",
        &headers,
        peer.0,
        &["logs:list"],
    ) {
        return resp;
    }
    Json(json!({
        "sources": [{
            "id": "local",
            "label": "Local",
            "role": "local",
            "node_name": state.bind_addr,
        }]
    }))
    .into_response()
}

#[derive(Debug, Deserialize)]
pub struct RuntimeLogsQuery {
    #[serde(default = "default_log_source")]
    pub source: String,
    #[serde(default)]
    pub cursor: String,
}

fn default_log_source() -> String {
    "supervisor".to_string()
}

pub async fn read_runtime_logs(
    State(state): State<SharedState>,
    health: Option<Extension<RuntimeLogHealth>>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    Query(q): Query<RuntimeLogsQuery>,
) -> Response {
    if let Err(resp) = require_auth(
        &state,
        "GET",
        "/v1/cluster/runtime-logs",
        &headers,
        peer.0,
        &["logs:list"],
    ) {
        return resp;
    }
    if q.source.chars().count() > 256 || q.cursor.chars().count() > 100 {
        return (
            StatusCode::UNPROCESSABLE_ENTITY,
            Json(json!({ "detail": "Query parameter too long" })),
        )
            .into_response();
    }
    if q.source != "local" && q.source != "supervisor" && q.source != state.bind_addr {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({ "detail": "Log source not found" })),
        )
            .into_response();
    }
    let health = health.as_ref().map(|Extension(health)| health);
    let is_available = || health.is_none_or(RuntimeLogHealth::is_available);
    let mut response = if is_available() {
        let directory = state.paths.log_dir.clone();
        let result = tokio::task::spawn_blocking(move || read_runtime_log(&directory, &q.cursor))
            .await
            .map_err(anyhow::Error::from)
            .and_then(|page| page.map_err(anyhow::Error::from));
        match result {
            Ok(page) if is_available() => Json(page).into_response(),
            Ok(_) => runtime_logs_unavailable(),
            Err(error) => {
                // Keep filesystem details out of the client response.
                tracing::warn!(%error, "Could not read runtime logs");
                runtime_logs_unavailable()
            }
        }
    } else {
        runtime_logs_unavailable()
    };
    if let Some(health) = health {
        let (dropped, dropped_important) = health.dropped_records();
        if dropped > 0 {
            response
                .headers_mut()
                .insert(DROPPED_RECORDS_HEADER, HeaderValue::from(dropped));
            response.headers_mut().insert(
                DROPPED_IMPORTANT_RECORDS_HEADER,
                HeaderValue::from(dropped_important),
            );
        }
    }
    response
}

fn runtime_logs_unavailable() -> Response {
    (
        StatusCode::SERVICE_UNAVAILABLE,
        Json(json!({ "detail": "Runtime logs are unavailable" })),
    )
        .into_response()
}
