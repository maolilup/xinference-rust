use std::collections::HashMap;
use std::time::Duration;

use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::{json, Value};
use xf_store::MonitorConfigError;

use crate::app_state::SharedState;
use crate::auth_guard::{require_auth, MaybePeerAddr};

const GRAFANA_CHECK_TIMEOUT_SECS: u64 = 10;

fn monitor_error_to_response(err: MonitorConfigError) -> Response {
    (
        StatusCode::INTERNAL_SERVER_ERROR,
        Json(json!({ "detail": err.to_string() })),
    )
        .into_response()
}

/// `GET /v1/cluster/ui_config` (public).
pub async fn get_ui_config(State(state): State<SharedState>) -> Response {
    let mon = match state.monitor_config.get_all() {
        Ok(m) => m,
        Err(e) => return monitor_error_to_response(e),
    };
    let dashboards = match state.monitor_config.get_dashboards() {
        Ok(d) => d,
        Err(e) => return monitor_error_to_response(e),
    };
    let configured = match state.monitor_config.get_configured_dashboard_keys() {
        Ok(c) => c,
        Err(e) => return monitor_error_to_response(e),
    };
    let overview_uid = dashboards
        .get("overview")
        .cloned()
        .unwrap_or_else(|| "xinference-overview".to_string());

    Json(json!({
        "grafana_url": mon.get("grafana_url").cloned().unwrap_or_default(),
        "grafana_datasource": mon.get("grafana_datasource").cloned().unwrap_or_default(),
        "grafana_alert_datasource": mon.get("grafana_alert_datasource").cloned().unwrap_or_default(),
        "grafana_dashboard_uid": overview_uid,
        "grafana_dashboards": dashboards,
        "grafana_dashboards_configured": configured,
        "cluster_name": mon.get("cluster_name").cloned().unwrap_or_default(),
        "es_enabled": state.paths.elasticsearch_config.is_enabled(),
        "auth_advanced": state.auth.config().auth_enabled,
        "oidc_enabled": state.oidc.is_enabled(),
        "token_router_enabled": false,
    }))
    .into_response()
}

/// `GET /v1/cluster/monitor_config` (`admin`).
pub async fn get_monitor_config(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
) -> Response {
    if let Err(resp) = require_auth(
        &state,
        "GET",
        "/v1/cluster/monitor_config",
        &headers,
        peer.0,
        &["admin"],
    ) {
        return resp;
    }
    let all_cfg = match state.monitor_config.get_all() {
        Ok(m) => m,
        Err(e) => return monitor_error_to_response(e),
    };
    let sources = match state.monitor_config.get_sources() {
        Ok(s) => s,
        Err(e) => return monitor_error_to_response(e),
    };
    let dashboards = match state.monitor_config.get_dashboards() {
        Ok(d) => d,
        Err(e) => return monitor_error_to_response(e),
    };
    let configured = match state.monitor_config.get_configured_dashboard_keys() {
        Ok(c) => c,
        Err(e) => return monitor_error_to_response(e),
    };

    Json(json!({
        "grafana_url": all_cfg.get("grafana_url").cloned().unwrap_or_default(),
        "grafana_datasource": all_cfg.get("grafana_datasource").cloned().unwrap_or_default(),
        "grafana_alert_datasource": all_cfg.get("grafana_alert_datasource").cloned().unwrap_or_default(),
        "cluster_name": all_cfg.get("cluster_name").cloned().unwrap_or_default(),
        "grafana_dashboards": dashboards,
        "grafana_dashboards_configured": configured,
        "sources": sources,
    }))
    .into_response()
}

/// `PUT /v1/cluster/monitor_config` (`admin`).
pub async fn update_monitor_config(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    Json(raw): Json<Value>,
) -> Response {
    let principal = match require_auth(
        &state,
        "PUT",
        "/v1/cluster/monitor_config",
        &headers,
        peer.0,
        &["admin"],
    ) {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    let Some(obj) = raw.as_object() else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "detail": "Invalid request body" })),
        )
            .into_response();
    };
    let mut updates = HashMap::new();
    for field in [
        "grafana_url",
        "grafana_datasource",
        "grafana_alert_datasource",
        "cluster_name",
    ] {
        if let Some(v) = obj.get(field).filter(|x| !x.is_null()) {
            let Some(s) = v.as_str() else {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({ "detail": format!("Field `{field}` must be a string") })),
                )
                    .into_response();
            };
            updates.insert(field.to_string(), s.to_string());
        }
    }
    if let Some(gd) = obj.get("grafana_dashboards").filter(|x| !x.is_null()) {
        let Some(gd_obj) = gd.as_object() else {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({ "detail": "Field `grafana_dashboards` must be an object" })),
            )
                .into_response();
        };
        for (k, v) in gd_obj {
            let Some(uid) = v.as_str() else {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({ "detail": format!("Dashboard UID for `{k}` must be a string") })),
                )
                    .into_response();
            };
            updates.insert(format!("dashboard_{k}"), uid.to_string());
        }
    }
    let username = principal
        .as_ref()
        .map(|p| p.user().username.as_str())
        .unwrap_or("");
    match state.monitor_config.update(&updates, username) {
        Ok(()) => Json(json!({ "status": "ok" })).into_response(),
        Err(e) => monitor_error_to_response(e),
    }
}

fn grafana_field(headers: &HeaderMap, bytes: &[u8]) -> Result<String, Value> {
    let missing =
        |loc: Value| json!({"type":"missing","loc":loc,"msg":"Field required","input":null});
    if bytes.is_empty() {
        return Err(missing(json!(["body"])));
    }
    let media = headers
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("application/json")
        .split(';')
        .next()
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase();
    if media != "application/json" && !media.ends_with("+json") {
        return Err(
            json!({"type":"model_attributes_type","loc":["body"],"msg":"Input should be a valid dictionary or object to extract fields from","input":String::from_utf8_lossy(bytes)}),
        );
    }
    let body:Value=serde_json::from_slice(bytes).map_err(|e|{
        let offset=if e.is_eof(){bytes.len()}else{bytes.split_inclusive(|b|*b==b'\n').take(e.line().saturating_sub(1)).map(|l|l.len()).sum::<usize>()+e.column().saturating_sub(1)};
        json!({"type":"json_invalid","loc":["body",offset],"msg":"JSON decode error","input":{},"ctx":{"error":e.to_string()}})
    })?;
    if body.is_null() {
        return Err(missing(json!(["body"])));
    }
    if !body.is_object() {
        return Err(
            json!({"type":"model_attributes_type","loc":["body"],"msg":"Input should be a valid dictionary or object to extract fields from","input":body}),
        );
    }
    let Some(field) = body.get("grafana_url") else {
        return Err(
            json!({"type":"missing","loc":["body","grafana_url"],"msg":"Field required","input":body}),
        );
    };
    field.as_str().map(str::to_owned).ok_or_else(||json!({"type":"string_type","loc":["body","grafana_url"],"msg":"Input should be a valid string","input":field}))
}

/// `POST /v1/cluster/monitor_config/check-grafana` (`admin`).
pub async fn check_grafana(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    input: Result<axum::body::Bytes, axum::extract::rejection::BytesRejection>,
) -> Response {
    if let Err(resp) = require_auth(
        &state,
        "POST",
        "/v1/cluster/monitor_config/check-grafana",
        &headers,
        peer.0,
        &["admin"],
    ) {
        return resp;
    }
    let bytes = match input {
        Ok(bytes) => bytes,
        Err(e) => return e.into_response(),
    };
    let url = match grafana_field(&headers, &bytes) {
        Ok(url) => url,
        Err(detail) => {
            return (
                StatusCode::UNPROCESSABLE_ENTITY,
                Json(json!({"detail":[detail]})),
            )
                .into_response()
        }
    };
    let grafana_url = url.trim_end_matches('/');
    if grafana_url.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "ok": false, "error": "Grafana URL is empty" })),
        )
            .into_response();
    }

    let client = match reqwest::Client::builder()
        .timeout(Duration::from_secs(GRAFANA_CHECK_TIMEOUT_SECS))
        .redirect(reqwest::redirect::Policy::none())
        .build()
    {
        Ok(c) => c,
        Err(err) => {
            return Json(json!({ "ok": false, "error": err.to_string() })).into_response();
        }
    };

    let health_url = format!("{grafana_url}/api/health");
    match client.get(&health_url).send().await {
        Ok(resp) if !resp.status().is_success() => {
            Json(json!({"ok":false,"error":format!("Grafana health returned {}",resp.status())}))
                .into_response()
        }
        Ok(resp) => match resp.json::<Value>().await {
            Ok(parsed) => Json(json!({ "ok": true, "body": parsed })).into_response(),
            Err(err) => {
                Json(json!({ "ok": false, "error": err.without_url().to_string() })).into_response()
            }
        },
        Err(err) => {
            Json(json!({ "ok": false, "error": err.without_url().to_string() })).into_response()
        }
    }
}

/// `POST /v1/cluster/monitor_config/reset` (`admin`).
pub async fn reset_monitor_config(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
) -> Response {
    if let Err(resp) = require_auth(
        &state,
        "POST",
        "/v1/cluster/monitor_config/reset",
        &headers,
        peer.0,
        &["admin"],
    ) {
        return resp;
    }
    match state.monitor_config.reset() {
        Ok(()) => Json(json!({ "status": "ok" })).into_response(),
        Err(e) => monitor_error_to_response(e),
    }
}
