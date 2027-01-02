//! Private, opt-in JSONL for external log shippers. Never log headers or response payloads.
mod capture;
mod outcome;
#[cfg(test)]
mod tests;

use crate::app_state::SharedState;
use axum::{
    body::Body,
    extract::{Request, State},
    http::{header, HeaderMap, Method, StatusCode},
    middleware::Next,
    response::Response,
};
use capture::Capture;
use chrono::{Local, SecondsFormat};
use http_body::Body as _;
use outcome::Outcome;
use serde_json::{json, Value};
use std::{sync::OnceLock, time::Instant};
use xf_config::ModelRequestLogConfig;
use xf_store::AuditLog;

fn inference(path: &str) -> Option<(&'static str, &'static str)> {
    Some(match path {
        "/v1/messages" | "/anthropic/v1/messages" => ("anthropic", "llm"),
        "/v1/completions" | "/v1/chat/completions" | "/v1/responses" => ("openai", "llm"),
        "/v1/embeddings" | "/v1/convert_ids_to_tokens" => ("xinference", "embedding"),
        "/v1/rerank" => ("xinference", "rerank"),
        "/v1/audio/embeddings"
        | "/v1/audio/transcriptions"
        | "/v1/audio/translations"
        | "/v1/audio/speech" => ("xinference", "audio"),
        "/v1/images/generations"
        | "/v1/images/variations"
        | "/v1/images/inpainting"
        | "/v1/images/ocr"
        | "/v1/images/edits"
        | "/sdapi/v1/txt2img"
        | "/sdapi/v1/img2img"
        | "/controlnet/detect" => ("xinference", "image"),
        "/v1/video/generations" | "/v1/video/generations/image" | "/v1/video/generations/flf" => {
            ("xinference", "video")
        }
        "/v1/worlds/generations" => ("xinference", "world"),
        "/v1/flexible/infers" => ("xinference", "flexible"),
        _ => return None,
    })
}

fn content_type(headers: &HeaderMap) -> &str {
    headers
        .get(header::CONTENT_TYPE)
        .and_then(|h| h.to_str().ok())
        .unwrap_or_default()
}

fn stamp(event: &mut Value, name: &str, success: bool) {
    event["timestamp"] = json!(Local::now().to_rfc3339_opts(SecondsFormat::Millis, false));
    event["level"] = json!(if success { "INFO" } else { "WARNING" });
    event["event"] = json!(name);
    event["event_type"] = json!(name);
}

fn write(config: &ModelRequestLogConfig, event: &Value) {
    if let Err(err) = AuditLog::append_model_request(config, event) {
        tracing::warn!(kind=?err.kind(),"Model request event not persisted");
    }
}

fn started(
    mut base: Value,
    capture: Capture,
    headers: HeaderMap,
    config: ModelRequestLogConfig,
) -> Value {
    let (field, body) = capture.decode(&headers);
    let uid = ["model_uid", "model"]
        .iter()
        .find_map(|k| body[*k].as_str().filter(|s| !s.is_empty()))
        .unwrap_or_default();
    base["model_uid"] = json!(uid);
    let mut event = base.clone();
    stamp(&mut event, "model_request_started", true);
    event["stream"] = json!(match &body["stream"] {
        Value::Bool(b) => Some(*b),
        Value::String(s) => match s.to_ascii_lowercase().as_str() {
            "true" | "1" | "yes" => Some(true),
            "false" | "0" | "no" => Some(false),
            _ => None,
        },
        _ => None,
    });
    event["method"] = json!("POST");
    event["content_type"] = json!(content_type(&headers));
    event[field] = body;
    write(&config, &event);
    base
}

pub(crate) async fn record(
    State(state): State<SharedState>,
    mut request: Request,
    next: Next,
) -> Response {
    let config = &state.paths.model_request_log;
    if request.method() != Method::POST {
        return next.run(request).await;
    }
    let path = request.uri().path();
    let Some((protocol, kind)) = inference(path) else {
        return next.run(request).await;
    };
    // The outer audit middleware has already assigned this validated ID.
    let id = crate::audit_middleware::correlation_id(request.headers());
    let path = path.to_owned();
    let reject = |status: StatusCode| {
        if status.is_client_error() && status.as_u16() != 499 {
            tracing::warn!(target: crate::runtime_log::RUNTIME_LOG_TARGET,request_id=%id,endpoint=%path,status_code=status.as_u16(),"Inference request rejected");
        }
    };
    if !config.enabled {
        let response = next.run(request).await;
        reject(response.status());
        return response;
    }
    static HOST: OnceLock<String> = OnceLock::new();
    let base = json!({"request_id":id,"endpoint":path,"api_protocol":protocol,"model_type":kind,
        "model_uid":"","address":state.bind_addr,"node":HOST.get_or_init(||sysinfo::System::host_name().unwrap_or_default()),
        "pid":std::process::id(),"role":"local","module":"xinference.model_request"});
    let mut terminal = Outcome::new(config.clone(), base, Instant::now());
    let mut headers = HeaderMap::new();
    for name in [header::CONTENT_TYPE, header::CONTENT_LENGTH] {
        if let Some(v) = request.headers().get(&name) {
            headers.insert(name, v.clone());
        }
    }
    let capture = Capture::install(&headers, request.body_mut(), config.body_max_bytes);
    let response = next.run(request).await;
    terminal.status = response.status();
    reject(response.status());
    if !matches!(
        response.status(),
        StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN | StatusCode::PAYLOAD_TOO_LARGE
    ) {
        let cfg = config.clone();
        let base = terminal.base.clone();
        match tokio::task::spawn_blocking(move || started(base, capture, headers, cfg)).await {
            Ok(data) => terminal.base = data,
            Err(_) => tracing::warn!("Model request capture unavailable"),
        }
    }
    if let Some((uid, kind)) = crate::audit_middleware::observed_model() {
        if !uid.is_empty() {
            terminal.base["model_uid"] = json!(uid);
        }
        if !kind.is_empty() {
            terminal.base["model_type"] = json!(kind);
        }
    }
    let sse = content_type(response.headers()).starts_with("text/event-stream");
    if sse || response.body().size_hint().exact().is_none() {
        terminal.stream = true;
        response.map(|body| {
            Body::new(outcome::Observed {
                body,
                terminal,
                sse,
            })
        })
    } else {
        if let Some(task) = terminal.finish("completed") {
            let _ = task.await;
        }
        response
    }
}
