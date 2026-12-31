use std::time::Duration;

use axum::extract::{Path as AxumPath, State};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::{json, Value};
use xf_runtime::SupervisorError;

use crate::app_state::SharedState;
use crate::auth_guard::{check_model_access, require_auth, MaybePeerAddr};
use crate::benchmark_service::{
    BenchmarkConfig, BenchmarkCredentialFactory, BenchmarkError, BENCHMARK_TIMEOUT_SECONDS,
};
use crate::hardware_probe::{collect_hardware_snapshot, format_benchmark_hardware};
use crate::routes::cluster_routes::CONTRACT_VERSION;

const CREDENTIAL_CLEANUP_GRACE_SECONDS: u64 = 60;

fn benchmark_endpoint(bind_addr: &str) -> String {
    if let Some(port) = bind_addr.strip_prefix("0.0.0.0:") {
        return format!("http://127.0.0.1:{port}");
    }
    if let Some(port) = bind_addr.strip_prefix("[::]:") {
        return format!("http://127.0.0.1:{port}");
    }
    if let Some(port) = bind_addr.strip_prefix("::") {
        return format!("http://127.0.0.1{port}");
    }
    format!("http://{bind_addr}")
}

/// `GET /v1/benchmarks` (`models:write` + `models:read`).
pub async fn list_benchmarks(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
) -> Response {
    if let Err(resp) = require_auth(
        &state,
        "GET",
        "/v1/benchmarks",
        &headers,
        peer.0,
        &["models:write", "models:read"],
    ) {
        return resp;
    }
    Json(state.benchmarks.list()).into_response()
}

/// `POST /v1/benchmarks` (`models:write` + `models:read`).
pub async fn create_benchmark(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    Json(raw): Json<Value>,
) -> Response {
    let principal = match require_auth(
        &state,
        "POST",
        "/v1/benchmarks",
        &headers,
        peer.0,
        &["models:write", "models:read"],
    ) {
        Ok(p) => p,
        Err(resp) => return resp,
    };

    let config: BenchmarkConfig = match serde_json::from_value(raw) {
        Ok(c) => c,
        Err(e) => {
            return BenchmarkError::Unprocessable(format!("Invalid benchmark config: {e}"))
                .into_response();
        }
    };
    if let Err(msg) = config.validate() {
        return BenchmarkError::Unprocessable(msg).into_response();
    }
    if let Err(resp) = check_model_access(principal.as_ref(), &config.model_uid, Some("LLM")) {
        return resp;
    }

    let model = match state.supervisor.describe_model(&config.model_uid) {
        Ok(m) => m,
        Err(SupervisorError::ModelNotFound(_)) => {
            let pending = state
                .supervisor
                .list_instances()
                .into_iter()
                .any(|i| i.model_uid == config.model_uid);
            if pending {
                return BenchmarkError::Conflict("Model is not ready".into()).into_response();
            }
            return BenchmarkError::NotFound("Model not found".into()).into_response();
        }
        Err(e) => return BenchmarkError::Internal(e.to_string()).into_response(),
    };

    let is_llm = model
        .get("model_type")
        .and_then(Value::as_str)
        .is_some_and(|t| t == "LLM");
    let has_chat = model
        .get("model_ability")
        .and_then(Value::as_array)
        .is_some_and(|arr| arr.iter().any(|v| v.as_str() == Some("chat")));
    if !is_llm || !has_chat {
        return BenchmarkError::Unprocessable("Benchmarks require a running chat LLM".into())
            .into_response();
    }

    let runtime = state.supervisor.get_model_runtime(&config.model_uid).await.ok();
    let ctx_len = benchmark_context_limit(runtime.as_ref(), &model);
    if config.input_tokens.saturating_add(config.output_tokens) > ctx_len {
        return BenchmarkError::Unprocessable(
            "Input and output exceed the model context length".into(),
        )
        .into_response();
    }

    let mut model_meta = serde_json::Map::new();
    for field in [
        "model_name",
        "model_type",
        "model_engine",
        "model_format",
        "model_size_in_billions",
        "quantization",
        "revision",
        "context_length",
        "replica",
        "address",
        "accelerators",
    ] {
        if let Some(v) = model.get(field) {
            model_meta.insert(field.to_string(), v.clone());
        }
    }
    let instances: Vec<Value> = state
        .supervisor
        .list_instances()
        .into_iter()
        .filter(|i| i.model_uid == config.model_uid)
        .map(|i| {
            json!({
                "model_uid": i.model_uid,
                "model_engine": i.model_engine,
                "replica": i.replica,
                "replica_statuses": [],
                "n_worker": 1,
                "status": i.status,
            })
        })
        .collect();
    let hw = collect_hardware_snapshot();
    let hardware = format_benchmark_hardware(&state.bind_addr, &hw);

    let snapshot = json!({
        "xinference_version": CONTRACT_VERSION,
        "engine": Value::Null,
        "model": Value::Object(model_meta),
        "instances": instances,
        "hardware": hardware,
        "target": "Xinference chat API (all replicas)",
        "input_length": "Approximate target calibrated with the model tokenizer; actual lengths from response usage",
        "cache_policy": "Independent prompts per stage; disjoint warmup prompts; server cache is not flushed",
    });

    let acquire_credential: Option<BenchmarkCredentialFactory> = match principal {
        Some(principal) => {
            let Some(identity) = principal.benchmark_identity() else {
                return (StatusCode::UNAUTHORIZED, Json(json!({ "detail": "Invalid benchmark credential" }))).into_response();
            };
            let state = state.clone();
            let model_uid = config.model_uid.clone();
            Some(Box::new(move || {
                state.auth.issue_benchmark_credential(
                    identity,
                    model_uid,
                    Duration::from_secs(BENCHMARK_TIMEOUT_SECONDS + CREDENTIAL_CLEANUP_GRACE_SECONDS),
                )
            }))
        }
        None => None,
    };
    let endpoint = benchmark_endpoint(&state.bind_addr);

    match state.benchmarks.create(config, snapshot, endpoint, acquire_credential) {
        Ok(job) => (StatusCode::CREATED, Json(job)).into_response(),
        Err(e) => e.into_response(),
    }
}

/// `GET /v1/benchmarks/:job_id` (`models:write` + `models:read`).
pub async fn get_benchmark(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    AxumPath(job_id): AxumPath<String>,
) -> Response {
    let path = format!("/v1/benchmarks/{job_id}");
    if let Err(resp) = require_auth(
        &state,
        "GET",
        &path,
        &headers,
        peer.0,
        &["models:write", "models:read"],
    ) {
        return resp;
    }
    match state.benchmarks.get(&job_id, false) {
        Ok(job) => Json(job).into_response(),
        Err(e) => e.into_response(),
    }
}

/// `DELETE /v1/benchmarks/:job_id` (`models:write` + `models:read`).
pub async fn delete_benchmark(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    AxumPath(job_id): AxumPath<String>,
) -> Response {
    let path = format!("/v1/benchmarks/{job_id}");
    if let Err(resp) = require_auth(
        &state,
        "DELETE",
        &path,
        &headers,
        peer.0,
        &["models:write", "models:read"],
    ) {
        return resp;
    }
    match state.benchmarks.delete(&job_id) {
        Ok(()) => Json(json!({ "status": "ok" })).into_response(),
        Err(e) => e.into_response(),
    }
}

/// `POST /v1/benchmarks/:job_id/stop` (`models:write` + `models:read`).
pub async fn stop_benchmark(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    AxumPath(job_id): AxumPath<String>,
) -> Response {
    let path = format!("/v1/benchmarks/{job_id}/stop");
    if let Err(resp) = require_auth(
        &state,
        "POST",
        &path,
        &headers,
        peer.0,
        &["models:write", "models:read"],
    ) {
        return resp;
    }
    match state.benchmarks.stop(&job_id).await {
        Ok(job) => Json(job).into_response(),
        Err(e) => e.into_response(),
    }
}

/// `GET /v1/benchmarks/:job_id/export` (`models:write` + `models:read`).
pub async fn export_benchmark(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    AxumPath(job_id): AxumPath<String>,
) -> Response {
    let path = format!("/v1/benchmarks/{job_id}/export");
    if let Err(resp) = require_auth(
        &state,
        "GET",
        &path,
        &headers,
        peer.0,
        &["models:write", "models:read"],
    ) {
        return resp;
    }
    match state.benchmarks.get(&job_id, true) {
        Ok(job) => {
            let id = job.get("id").and_then(Value::as_str).unwrap_or(&job_id).to_string();
            let mut resp = Json(job).into_response();
            if let Ok(hv) = HeaderValue::from_str(&format!(
                "attachment; filename=\"benchmark-{id}.json\""
            )) {
                resp.headers_mut().insert(header::CONTENT_DISPOSITION, hv);
            }
            resp
        }
        Err(e) => e.into_response(),
    }
}

/// `GET /v1/benchmarks/:job_id/logs` (`models:write` + `models:read`).
pub async fn benchmark_logs(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    AxumPath(job_id): AxumPath<String>,
) -> Response {
    let path = format!("/v1/benchmarks/{job_id}/logs");
    if let Err(resp) = require_auth(
        &state,
        "GET",
        &path,
        &headers,
        peer.0,
        &["models:write", "models:read"],
    ) {
        return resp;
    }
    match state.benchmarks.logs(&job_id) {
        Ok(logs) => Json(json!({ "logs": logs })).into_response(),
        Err(e) => e.into_response(),
    }
}

// A replica may be configured with less context than its model card advertises.
fn benchmark_context_limit(runtime: Option<&Value>, model: &Value) -> i64 {
    runtime
        .and_then(|v| v.get("runtime_context_length"))
        .and_then(Value::as_i64)
        .filter(|n| *n > 0)
        .or_else(|| model.get("context_length").and_then(Value::as_i64))
        .unwrap_or(1_i64 << 31)
}

#[test]
fn benchmark_context_limit_prefers_live_replicas() {
    let model = json!({"context_length": 8192});
    let running = json!({"runtime_context_length": 2048});
    assert_eq!(benchmark_context_limit(Some(&running), &model), 2048);
    assert_eq!(benchmark_context_limit(Some(&Value::Null), &model), 8192);
    assert_eq!(benchmark_context_limit(None, &json!({})), 1_i64 << 31);
}
