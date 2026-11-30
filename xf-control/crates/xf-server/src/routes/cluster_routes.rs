use axum::extract::{Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::Deserialize;
use serde_json::json;

use crate::app_state::SharedState;
use crate::auth_guard::{require_auth, MaybePeerAddr};
use crate::hardware_probe::{collect_hardware_snapshot, format_cluster_info};

pub const CONTRACT_VERSION: &str = "4.2.0";
pub const CONTRACT_REVISION: &str = "02e362e3c1710bf4d20f915c23fc98ac5b20ef4c";

pub async fn get_status(State(state): State<SharedState>) -> impl IntoResponse {
    let uptime = state.started_at.elapsed().as_secs();
    Json(json!({
        "uptime": uptime,
        "workers": {
            state.bind_addr.clone(): "alive"
        }
    }))
}

pub async fn get_cluster_version() -> impl IntoResponse {
    Json(json!({
        "version": CONTRACT_VERSION,
        "full-revisionid": CONTRACT_REVISION,
    }))
}

#[derive(Debug, Deserialize)]
pub struct DetailedQuery {
    #[serde(default)]
    pub detailed: bool,
}

pub async fn get_cluster_info(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    Query(q): Query<DetailedQuery>,
) -> Response {
    if let Err(resp) = require_auth(&state, "GET", "/v1/cluster/info", &headers, peer.0, &[]) {
        return resp;
    }
    let Ok(hw) = tokio::task::spawn_blocking(collect_hardware_snapshot).await else {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"detail": "Cluster hardware is unavailable"})),
        )
            .into_response();
    };
    let worker_version = match (q.detailed, state.supervisor.local_worker()) {
        (true, Some(worker)) => worker.software_version().await,
        _ => CONTRACT_VERSION.to_owned(),
    };
    // The local Worker uses the same registered address as the Supervisor.
    Json(format_cluster_info(
        &state.bind_addr,
        &hw,
        q.detailed,
        &worker_version,
    ))
    .into_response()
}

pub async fn get_cluster_devices(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
) -> Response {
    if let Err(resp) = require_auth(&state, "GET", "/v1/cluster/devices", &headers, peer.0, &[]) {
        return resp;
    }
    let hw = collect_hardware_snapshot();
    Json(hw.gpus.len()).into_response()
}

pub async fn get_workers(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
) -> Response {
    if let Err(resp) = require_auth(&state, "GET", "/v1/workers", &headers, peer.0, &[]) {
        return resp;
    }
    let hw = collect_hardware_snapshot();
    Json(json!({
        state.bind_addr.clone(): {
            "cpu_count": hw.cpu_count,
            "mem_total": hw.mem_total_bytes,
            "mem_used": hw.mem_used_bytes,
            "gpu_count": hw.gpus.len(),
        }
    }))
    .into_response()
}
