use std::convert::Infallible;
use std::time::Duration;

use axum::extract::State;
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::Json;
use futures_util::stream;
use serde_json::{json, Value};
use xf_runtime::{ModelActivityGuard, MultiplexedStream, StreamEvent};

use crate::app_state::SharedState;
use crate::audit_middleware::{correlation_id, note_requested_model};
use crate::auth_guard::{check_model_access, require_auth, MaybePeerAddr};
use crate::metrics_registry::RequestMetricGuard;
use crate::routes::model_lifecycle_routes::supervisor_error_to_response;
use crate::sse_framing::v420_sse;

const ANTHROPIC_SUPPORTED_VERSION: &str = "2023-06-01";
const INFERENCE_TIMEOUT: Duration = Duration::from_secs(300);

fn anthropic_error(status: StatusCode, err_type: &str, message: impl Into<String>, req_id: &str) -> Response {
    let mut resp = (
        status,
        Json(json!({
            "type": "error",
            "error": { "type": err_type, "message": message.into() },
            "request_id": req_id,
        })),
    )
        .into_response();
    if let Ok(hv) = HeaderValue::from_str(req_id) {
        resp.headers_mut().insert("request-id", hv);
    }
    resp
}

fn responses_error(status: StatusCode, code: &str, err_type: &str, param: Option<&str>, message: impl Into<String>) -> Response {
    (
        status,
        Json(json!({
            "error": {
                "message": message.into(),
                "type": err_type,
                "param": param,
                "code": code,
            }
        })),
    )
        .into_response()
}

fn sse_from_multiplexed_stream(
    ipc_stream: MultiplexedStream,
    emit_done: bool,
    extra_request_id: Option<String>,
    metric_guard: RequestMetricGuard,
    activity_guard: ModelActivityGuard,
) -> Response {
    let s = stream::unfold(
        (ipc_stream, false, emit_done, metric_guard, activity_guard),
        |(mut st, done_sent, send_done, mut guard, activity)| async move {
            if done_sent {
                return None;
            }
            match st.next_event().await {
                Some(StreamEvent::ChunkJson(v)) => {
                    guard.record_ttft();
                    if let Some(sse_d) = v.get("sse_data") {
                        guard.record_usage_json(sse_d);
                    } else if let Some(raw_s) = v.get("sse_data_raw").and_then(|x| x.as_str()) {
                        if let Ok(parsed) = serde_json::from_str::<Value>(raw_s) {
                            guard.record_usage_json(&parsed);
                        }
                    } else {
                        guard.record_usage_json(&v);
                    }
                    let ev = if let Some(ev_name) = v.get("sse_event").and_then(|x| x.as_str()) {
                        let data = v
                            .get("sse_data_raw")
                            .and_then(|x| x.as_str())
                            .map(String::from)
                            .unwrap_or_else(|| {
                                serde_json::to_string(v.get("sse_data").unwrap_or(&Value::Null))
                                    .unwrap_or_default()
                            });
                        Event::default().event(ev_name).data(data)
                    } else {
                        let payload = v.get("sse_data").unwrap_or(&v);
                        Event::default().data(serde_json::to_string(payload).unwrap_or_default())
                    };
                    Some((
                        Ok::<Event, Infallible>(ev),
                        (st, false, send_done, guard, activity),
                    ))
                }
                Some(StreamEvent::End(v)) => {
                    guard.record_ttft();
                    guard.record_usage_json(&v);
                    if send_done {
                        Some((
                            Ok(Event::default().data("[DONE]")),
                            (st, true, false, guard, activity),
                        ))
                    } else {
                        None
                    }
                }
                Some(StreamEvent::Error { message, .. }) => {
                    guard.mark_error();
                    let ev = Event::default().data(json!({ "error": message }).to_string());
                    Some((Ok(ev), (st, true, false, guard, activity)))
                }
                Some(StreamEvent::GenerationInvalidated(reason)) => {
                    guard.mark_error();
                    let ev = Event::default().data(json!({ "error": reason }).to_string());
                    Some((Ok(ev), (st, true, false, guard, activity)))
                }
                Some(StreamEvent::ChunkBinary(_)) => Some((
                    Ok(Event::default().comment("bin")),
                    (st, false, send_done, guard, activity),
                )),
                None => None,
            }
        },
    );

    let mut resp = v420_sse(Sse::new(s)
        .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
        .into_response());
    if let Some(req_id) = extra_request_id {
        if let Ok(hv) = HeaderValue::from_str(&req_id) {
            resp.headers_mut().insert("request-id", hv);
        }
    }
    resp
}

pub async fn create_chat_completion(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    note_requested_model(body.get("model").and_then(Value::as_str));
    let principal = match require_auth(&state, "POST", "/v1/chat/completions", &headers, peer.0, &["models:read"]) {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    let Some(obj) = body.as_object() else {
        return (StatusCode::BAD_REQUEST, Json(json!({ "detail": "Expected JSON object" }))).into_response();
    };
    let Some(model_uid) = obj.get("model").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) else {
        return (StatusCode::BAD_REQUEST, Json(json!({ "detail": "Missing required field `model`" }))).into_response();
    };
    if let Err(resp) = check_model_access(principal.as_ref(), model_uid, Some("LLM")) {
        return resp;
    }
    let Some(messages) = obj.get("messages").and_then(|v| v.as_array()).filter(|a| !a.is_empty()) else {
        return (StatusCode::BAD_REQUEST, Json(json!({ "detail": "`messages` must be a non-empty list" }))).into_response();
    };
    if obj.get("logit_bias").is_some() {
        return (StatusCode::NOT_IMPLEMENTED, Json(json!({ "detail": "logit_bias is not supported" }))).into_response();
    }
    let stream = obj.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let (session, meta, activity) =
        match state.supervisor.pick_session_or_wake(model_uid, Some("LLM")).await {
            Ok(s) => s,
            Err(e) => return supervisor_error_to_response(e),
        };

    let engine = meta.get("model_engine").and_then(Value::as_str).unwrap_or_default();
    let tools = obj.get("tools").and_then(Value::as_array).is_some_and(|v| !v.is_empty());
    if let Err(detail) = validate_chat_count(obj.get("n"), stream, tools, engine) {
        return (StatusCode::BAD_REQUEST, Json(json!({ "detail": detail }))).into_response();
    }
    let mut gen_cfg = serde_json::Map::new();
    for (k, v) in obj {
        if k != "model" && k != "messages" {
            gen_cfg.insert(k.clone(), v.clone());
        }
    }
    // Preflight on the selected replica before committing SSE headers.
    let mut config = Value::Object(gen_cfg);
    let controls = match reasoning_requested(&config) {
        Ok(requested) => requested,
        Err(detail) => return (StatusCode::BAD_REQUEST, Json(json!({"detail":detail}))).into_response(),
    };
    if controls {
        let prepared = match session.invoke_inference_unary(
            model_uid, "prepare_reasoning_request", json!({"generate_config":config}), INFERENCE_TIMEOUT,
        ).await {
            Ok(v) => v,
            Err(e) => return supervisor_error_to_response(e.into()),
        };
        if let Some(status @ (400 | 501)) = prepared["status"].as_u64() {
            let status = if status == 400 { StatusCode::BAD_REQUEST } else { StatusCode::NOT_IMPLEMENTED };
            return (status, Json(json!({"detail":prepared["detail"]}))).into_response();
        }
        if !prepared["generate_config"].is_object() {
            return StatusCode::BAD_GATEWAY.into_response();
        }
        config = prepared["generate_config"].clone();
    }
    let params = json!({
        "model": model_uid,
        "messages": messages,
        "generate_config": config,
    });

    let mut guard = state
        .metrics
        .begin_request(model_uid, &meta, stream);
    if stream {
        match session.invoke_inference_stream(model_uid, "llm_chat", params).await {
            Ok(st) => sse_from_multiplexed_stream(st, true, None, guard, activity),
            Err(e) => {
                guard.mark_error();
                supervisor_error_to_response(e.into())
            }
        }
    } else {
        match session.invoke_inference_unary(model_uid, "llm_chat", params, INFERENCE_TIMEOUT).await {
            Ok(res) => {
                guard.record_ttft();
                guard.record_usage_json(&res);
                Json(res).into_response()
            }
            Err(e) => {
                guard.mark_error();
                supervisor_error_to_response(e.into())
            }
        }
    }
}

pub async fn create_completion(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    note_requested_model(body.get("model").and_then(Value::as_str));
    let principal = match require_auth(&state, "POST", "/v1/completions", &headers, peer.0, &["models:read"]) {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    let Some(obj) = body.as_object() else {
        return (StatusCode::BAD_REQUEST, Json(json!({ "detail": "Expected JSON object" }))).into_response();
    };
    let Some(model_uid) = obj.get("model").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) else {
        return (StatusCode::BAD_REQUEST, Json(json!({ "detail": "Missing required field `model`" }))).into_response();
    };
    if let Err(resp) = check_model_access(principal.as_ref(), model_uid, Some("LLM")) {
        return resp;
    }
    let Some(prompt) = obj.get("prompt") else {
        return (StatusCode::BAD_REQUEST, Json(json!({ "detail": "Missing required field `prompt`" }))).into_response();
    };
    if obj.get("logit_bias").is_some() {
        return (StatusCode::NOT_IMPLEMENTED, Json(json!({ "detail": "logit_bias is not supported" }))).into_response();
    }
    let stream = obj.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);

    let (session, meta, activity) =
        match state.supervisor.pick_session_or_wake(model_uid, Some("LLM")).await {
            Ok(s) => s,
            Err(e) => return supervisor_error_to_response(e),
        };

    let mut gen_cfg = serde_json::Map::new();
    for (k, v) in obj {
        if k != "model" && k != "prompt" {
            gen_cfg.insert(k.clone(), v.clone());
        }
    }
    let params = json!({
        "model": model_uid,
        "prompt": prompt,
        "generate_config": Value::Object(gen_cfg),
    });

    let mut guard = state
        .metrics
        .begin_request(model_uid, &meta, stream);
    if stream {
        match session.invoke_inference_stream(model_uid, "llm_completions", params).await {
            Ok(st) => sse_from_multiplexed_stream(st, false, None, guard, activity),
            Err(e) => {
                guard.mark_error();
                supervisor_error_to_response(e.into())
            }
        }
    } else {
        match session.invoke_inference_unary(model_uid, "llm_completions", params, INFERENCE_TIMEOUT).await {
            Ok(res) => {
                guard.record_ttft();
                guard.record_usage_json(&res);
                Json(res).into_response()
            }
            Err(e) => {
                guard.mark_error();
                supervisor_error_to_response(e.into())
            }
        }
    }
}

fn is_truthy_json(val: &Value) -> bool {
    match val {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().map(|x| x != 0.0).unwrap_or(true),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

pub async fn create_response(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    note_requested_model(body.get("model").and_then(Value::as_str));
    let principal = match require_auth(&state, "POST", "/v1/responses", &headers, peer.0, &["models:read"]) {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    let Some(obj) = body.as_object() else {
        return responses_error(StatusCode::BAD_REQUEST, "invalid_request", "invalid_request_error", None, "Expected JSON object");
    };
    for forbidden in ["previous_response_id", "conversation", "prompt", "background"] {
        if obj.get(forbidden).map(is_truthy_json).unwrap_or(false) {
            return responses_error(
                StatusCode::BAD_REQUEST,
                "unsupported_parameter",
                "invalid_request_error",
                Some(forbidden),
                format!("Parameter `{forbidden}` is not supported"),
            );
        }
    }
    let Some(model_uid) = obj.get("model").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) else {
        return responses_error(StatusCode::BAD_REQUEST, "missing_required_parameter", "invalid_request_error", Some("model"), "Missing required parameter `model`");
    };
    if let Err(resp) = check_model_access(principal.as_ref(), model_uid, Some("LLM")) {
        return resp;
    }
    let stream = obj.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);

    let (session, meta, activity) =
        match state.supervisor.pick_session_or_wake(model_uid, Some("LLM")).await {
            Ok(s) => s,
            Err(e) => {
                let status = match e {
                    xf_runtime::SupervisorError::ModelNotFound(_) => StatusCode::NOT_FOUND,
                    _ => StatusCode::BAD_REQUEST,
                };
                return responses_error(status, "model_not_found", "invalid_request_error", Some("model"), e.to_string());
            }
        };

    let params = json!({ "body": body });
    let mut guard = state
        .metrics
        .begin_request(model_uid, &meta, stream);
    if stream {
        match session.invoke_inference_stream(model_uid, "llm_responses", params).await {
            Ok(st) => sse_from_multiplexed_stream(st, false, None, guard, activity),
            Err(e) => {
                guard.mark_error();
                responses_error(StatusCode::INTERNAL_SERVER_ERROR, "server_error", "server_error", None, e.to_string())
            }
        }
    } else {
        match session.invoke_inference_unary(model_uid, "llm_responses", params, INFERENCE_TIMEOUT).await {
            Ok(res) => {
                guard.record_ttft();
                guard.record_usage_json(&res);
                Json(res).into_response()
            }
            Err(xf_runtime::RuntimeError::RemoteError { code, message }) if code == "bad_request" => {
                guard.mark_error();
                responses_error(StatusCode::BAD_REQUEST, "invalid_request", "invalid_request_error", None, message)
            }
            Err(e) => {
                guard.mark_error();
                responses_error(StatusCode::INTERNAL_SERVER_ERROR, "server_error", "server_error", None, e.to_string())
            }
        }
    }
}

pub async fn create_anthropic_message_v1(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    handle_anthropic_message(state, peer, headers, "/v1/messages", true, body).await
}

pub async fn create_anthropic_message_prefixed(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    handle_anthropic_message(state, peer, headers, "/anthropic/v1/messages", false, body).await
}

async fn handle_anthropic_message(
    state: SharedState,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    route_path: &str,
    require_version_header: bool,
    body: Value,
) -> Response {
    let req_id = correlation_id(&headers);
    note_requested_model(body.get("model").and_then(Value::as_str));
    let principal = match require_auth(&state, "POST", route_path, &headers, peer.0, &["models:read"]) {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    match headers.get("anthropic-version").and_then(|v| v.to_str().ok()) {
        Some(v) if v.trim() == ANTHROPIC_SUPPORTED_VERSION => {}
        Some(v) => {
            return anthropic_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                format!("Unsupported anthropic-version: {v}. Expected {ANTHROPIC_SUPPORTED_VERSION}"),
                &req_id,
            );
        }
        None if require_version_header => {
            return anthropic_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                format!("Missing required header `anthropic-version` (expected {ANTHROPIC_SUPPORTED_VERSION})"),
                &req_id,
            );
        }
        None => {}
    }

    let Some(obj) = body.as_object() else {
        return anthropic_error(StatusCode::BAD_REQUEST, "invalid_request_error", "Expected JSON object", &req_id);
    };
    let Some(model_uid) = obj.get("model").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) else {
        return anthropic_error(StatusCode::BAD_REQUEST, "invalid_request_error", "Missing required field `model`", &req_id);
    };
    if let Err(resp) = check_model_access(principal.as_ref(), model_uid, Some("LLM")) {
        return resp;
    }
    let stream = obj.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);

    let (session, meta, activity) =
        match state.supervisor.pick_session_or_wake(model_uid, Some("LLM")).await {
            Ok(s) => s,
            Err(e) => {
                let status = match e {
                    xf_runtime::SupervisorError::ModelNotFound(_) => StatusCode::NOT_FOUND,
                    _ => StatusCode::BAD_REQUEST,
                };
                return anthropic_error(status, "not_found_error", e.to_string(), &req_id);
            }
        };

    let params = json!({ "body": body, "request_id": req_id });
    let mut guard = state
        .metrics
        .begin_request(model_uid, &meta, stream);
    if stream {
        match session.invoke_inference_stream(model_uid, "anthropic_messages", params).await {
            Ok(st) => sse_from_multiplexed_stream(st, false, Some(req_id), guard, activity),
            Err(e) => {
                guard.mark_error();
                anthropic_error(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string(), &req_id)
            }
        }
    } else {
        match session.invoke_inference_unary(model_uid, "anthropic_messages", params, INFERENCE_TIMEOUT).await {
            Ok(res) => {
                guard.record_ttft();
                guard.record_usage_json(&res);
                let mut resp = Json(res).into_response();
                if let Ok(hv) = HeaderValue::from_str(&req_id) {
                    resp.headers_mut().insert("request-id", hv);
                }
                resp
            }
            Err(xf_runtime::RuntimeError::RemoteError { code, message }) if code == "bad_request" => {
                guard.mark_error();
                anthropic_error(StatusCode::BAD_REQUEST, "invalid_request_error", message, &req_id)
            }
            Err(e) => {
                guard.mark_error();
                anthropic_error(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string(), &req_id)
            }
        }
    }
}

pub async fn count_anthropic_tokens_v1(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    handle_anthropic_count_tokens(state, peer, headers, "/v1/messages/count_tokens", true, body).await
}

pub async fn count_anthropic_tokens_prefixed(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    handle_anthropic_count_tokens(state, peer, headers, "/anthropic/v1/messages/count_tokens", false, body).await
}

async fn handle_anthropic_count_tokens(
    state: SharedState,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    route_path: &str,
    require_version_header: bool,
    body: Value,
) -> Response {
    let req_id = correlation_id(&headers);
    note_requested_model(body.get("model").and_then(Value::as_str));
    let principal = match require_auth(&state, "POST", route_path, &headers, peer.0, &["models:read"]) {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    match headers.get("anthropic-version").and_then(|v| v.to_str().ok()) {
        Some(v) if v.trim() == ANTHROPIC_SUPPORTED_VERSION => {}
        Some(v) => {
            return anthropic_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                format!("Unsupported anthropic-version: {v}"),
                &req_id,
            );
        }
        None if require_version_header => {
            return anthropic_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                format!("Missing required header `anthropic-version` (expected {ANTHROPIC_SUPPORTED_VERSION})"),
                &req_id,
            );
        }
        None => {}
    }

    let Some(model_uid) = body.get("model").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) else {
        return anthropic_error(StatusCode::BAD_REQUEST, "invalid_request_error", "Missing required field `model`", &req_id);
    };
    if let Err(resp) = check_model_access(principal.as_ref(), model_uid, Some("LLM")) {
        return resp;
    }
    let (session, _, _activity) =
        match state.supervisor.pick_session_or_wake(model_uid, Some("LLM")).await {
            Ok(s) => s,
            Err(e) => return anthropic_error(StatusCode::NOT_FOUND, "not_found_error", e.to_string(), &req_id),
        };

    match session
        .invoke_unary("anthropic_count_tokens", json!({ "body": body }), INFERENCE_TIMEOUT)
        .await
    {
        Ok(res) => {
            let mut resp = Json(res).into_response();
            if let Ok(hv) = HeaderValue::from_str(&req_id) {
                resp.headers_mut().insert("request-id", hv);
            }
            resp
        }
        Err(xf_runtime::RuntimeError::RemoteError { code, message }) if code == "not_implemented" => {
            anthropic_error(StatusCode::NOT_IMPLEMENTED, "api_error", message, &req_id)
        }
        Err(xf_runtime::RuntimeError::RemoteError { code, message }) if code == "bad_request" => {
            anthropic_error(StatusCode::BAD_REQUEST, "invalid_request_error", message, &req_id)
        }
        Err(e) => anthropic_error(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string(), &req_id),
    }
}

fn validate_chat_count(n: Option<&Value>, stream: bool, tools: bool, engine: &str) -> Result<(), &'static str> {
    let Some(n) = n.filter(|v| !v.is_null()) else { return Ok(()) };
    let n = n.as_i64().ok_or("n must be an integer")?;
    if n < 1 {
        return Err("n must be at least 1");
    }
    if n == 1 {
        return Ok(());
    }
    if stream {
        return Err("n > 1 is not supported with streaming");
    }
    if tools {
        return Err("n > 1 is not supported with tools");
    }
    match engine.to_ascii_lowercase().as_str() {
        "vllm" | "llama.cpp" | "llama_cpp" => Ok(()),
        _ => Err("n > 1 is not supported by this model backend"),
    }
}

#[test]
fn chat_count_respects_engine_stream_and_tools() {
    let n = json!(2);
    for engine in ["llama.cpp", "llama_cpp", "vLLM"] {
        assert!(validate_chat_count(Some(&n), false, false, engine).is_ok());
        assert!(validate_chat_count(Some(&n), true, false, engine).is_err());
        assert!(validate_chat_count(Some(&n), false, true, engine).is_err());
    }
    assert!(validate_chat_count(Some(&n), false, false, "Transformers").is_err());
    assert!(validate_chat_count(Some(&json!(0)), false, false, "vLLM").is_err());
    assert!(validate_chat_count(None, true, true, "Transformers").is_ok());
}

fn reasoning_requested(config: &Value) -> Result<bool, &'static str> {
    let has_control = |v: &Value| v.get("thinking_budget").is_some() || v.get("reasoning_effort").is_some();
    let nested = &config["chat_template_kwargs"];
    let parsed;
    let template = if let Some(text) = nested.as_str().filter(|s| !s.is_empty()) {
        parsed = serde_json::from_str(text).map_err(|_| "Invalid chat_template_kwargs JSON")?;
        &parsed
    } else {
        nested
    };
    Ok(has_control(config) || has_control(template))
}

#[test]
fn reasoning_request_preserves_explicit_zero_and_none() {
    assert!(reasoning_requested(&json!({"thinking_budget":0})).unwrap());
    assert!(reasoning_requested(&json!({"chat_template_kwargs":{"reasoning_effort":"none"}})).unwrap());
    assert!(reasoning_requested(&json!({"chat_template_kwargs":r#"{"thinking_budget":10}"#})).unwrap());
    assert!(!reasoning_requested(&json!({"chat_template_kwargs":{"enable_thinking":true}})).unwrap());
    assert!(reasoning_requested(&json!({"chat_template_kwargs":"{"})).is_err());
}
