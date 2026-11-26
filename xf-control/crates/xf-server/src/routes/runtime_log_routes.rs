use axum::extract::{Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::Deserialize;
use serde_json::json;

use crate::app_state::SharedState;
use crate::auth_guard::{require_auth, MaybePeerAddr};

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
    "local".to_string()
}

pub async fn read_runtime_logs(
    State(state): State<SharedState>,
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
    if q.source.len() > 256 || q.cursor.len() > 100 {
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
    Json(state.maintenance.read_runtime_logs(&q.cursor)).into_response()
}
