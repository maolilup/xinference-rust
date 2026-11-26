use axum::extract::{Query, State};
use axum::http::HeaderMap;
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

pub async fn get_ui_config(State(state): State<SharedState>) -> impl IntoResponse {
    Json(json!({
        "grafana_url": "",
        "grafana_datasource": "",
        "grafana_alert_datasource": "",
        "grafana_dashboard_uid": "xinference-overview",
        "grafana_dashboards": {},
        "grafana_dashboards_configured": [],
        "cluster_name": "local",
        "es_enabled": false,
        "auth_advanced": state.auth.config().auth_enabled,
        "oidc_enabled": false,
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
    let hw = collect_hardware_snapshot();
    Json(format_cluster_info(&state.bind_addr, &hw, q.detailed)).into_response()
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
