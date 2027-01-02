use std::time::Duration;

use axum::body::Body;
use axum::extract::{Path as AxumPath, State};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use base64::engine::general_purpose::STANDARD as B64;
use base64::Engine;
use bytes::Bytes;
use futures_util::stream;
use serde_json::{json, Value};
use xf_runtime::StreamEvent;

use crate::app_state::SharedState;
use crate::auth_guard::{check_model_access, require_auth, MaybePeerAddr};
use crate::multipart_parser::{is_multipart_content_type, parse_multipart};
use crate::routes::model_lifecycle_routes::supervisor_error_to_response;
use crate::routes::request_routes::invoke_unary_with_metrics;

const AUDIO_TIMEOUT: Duration = Duration::from_secs(300);

fn audio_media_type(fmt: &str) -> &'static str {
    match fmt.to_ascii_lowercase().as_str() {
        "mp3" | "mpeg" => "audio/mpeg",
        "wav" | "wave" => "audio/wav",
        "pcm" => "audio/pcm",
        "opus" | "ogg" => "audio/ogg",
        "flac" => "audio/flac",
        "aac" => "audio/aac",
        "m4a" => "audio/mp4",
        "webm" => "audio/webm",
        _ => "application/octet-stream",
    }
}

pub async fn get_audio_capabilities(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    AxumPath(model_uid): AxumPath<String>,
) -> Response {
    let path = format!("/v1/models/{model_uid}/audio/capabilities");
    let principal = match require_auth(&state, "GET", &path, &headers, peer.0, &["models:read"]) {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    if let Err(resp) = check_model_access(principal.as_ref(), &model_uid, Some("audio")) {
        return resp;
    }
    let (session, _, _activity) =
        match state.supervisor.pick_session_or_wake(&model_uid, Some("audio")).await {
            Ok(s) => s,
            Err(e) => return supervisor_error_to_response(e),
        };
    match session
        .invoke_unary("audio_capabilities", json!({}), Duration::from_secs(30))
        .await
    {
        Ok(res) => Json(res).into_response(),
        Err(e) => supervisor_error_to_response(e.into()),
    }
}

pub async fn create_transcriptions(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    handle_audio_asr(state, peer, headers, "/v1/audio/transcriptions", "transcribe", body).await
}

pub async fn create_translations(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    handle_audio_asr(state, peer, headers, "/v1/audio/translations", "audio_translations", body).await
}

async fn handle_audio_asr(
    state: SharedState,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    route_path: &str,
    ipc_method: &str,
    body: Bytes,
) -> Response {
    let principal = match require_auth(&state, "POST", route_path, &headers, peer.0, &["models:read"]) {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    let form = match parse_multipart(&headers, &body) {
        Ok(f) => f,
        Err(e) => return (StatusCode::BAD_REQUEST, Json(json!({ "detail": e }))).into_response(),
    };
    let Some(model_uid) = form.first_field("model").filter(|s| !s.is_empty()) else {
        return (StatusCode::UNPROCESSABLE_ENTITY, Json(json!({ "detail": "Missing form field `model`" }))).into_response();
    };
    if let Err(resp) = check_model_access(principal.as_ref(), model_uid, Some("audio")) {
        return resp;
    }
    let Some(file) = form.first_file("file") else {
        return (StatusCode::UNPROCESSABLE_ENTITY, Json(json!({ "detail": "Missing file upload `file`" }))).into_response();
    };

    let mut kwargs = serde_json::Map::new();
    if let Some(raw_kw) = form.first_field("kwargs").filter(|s| !s.trim().is_empty()) {
        match serde_json::from_str::<Value>(raw_kw) {
            Ok(Value::Object(map)) => kwargs.extend(map),
            _ => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({ "detail": "Invalid `kwargs`: expected JSON object" })),
                )
                    .into_response();
            }
        }
    }
    if let Some(lang) = form.first_field("language").filter(|s| !s.is_empty()) {
        kwargs.insert("language".into(), Value::String(lang.to_string()));
    }
    if let Some(prompt) = form.first_field("prompt").filter(|s| !s.is_empty()) {
        kwargs.insert("prompt".into(), Value::String(prompt.to_string()));
    }
    if let Some(rf) = form.first_field("response_format").filter(|s| !s.is_empty()) {
        kwargs.insert("response_format".into(), Value::String(rf.to_string()));
    }
    if let Some(temp) = form.first_field("temperature").and_then(|s| s.parse::<f64>().ok()) {
        kwargs.insert("temperature".into(), json!(temp));
    }
    let granularities = form.field_list("timestamp_granularities[]");
    if !granularities.is_empty() {
        kwargs.insert("timestamp_granularities".into(), json!(granularities));
    }

    let params = json!({
        "model": model_uid,
        "audio_base64": B64.encode(&file.bytes),
        "kwargs": Value::Object(kwargs),
    });
    match invoke_unary_with_metrics(&state, model_uid, Some("audio"), ipc_method, params, AUDIO_TIMEOUT).await {
        Ok(res) => Json(res).into_response(),
        Err(e) => supervisor_error_to_response(e),
    }
}

pub async fn create_audio_embedding(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let principal = match require_auth(&state, "POST", "/v1/audio/embeddings", &headers, peer.0, &["models:read"]) {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    let form = match parse_multipart(&headers, &body) {
        Ok(f) => f,
        Err(e) => return (StatusCode::BAD_REQUEST, Json(json!({ "detail": e }))).into_response(),
    };
    let Some(model_uid) = form.first_field("model").filter(|s| !s.is_empty()) else {
        return (StatusCode::UNPROCESSABLE_ENTITY, Json(json!({ "detail": "Missing form field `model`" }))).into_response();
    };
    if let Err(resp) = check_model_access(principal.as_ref(), model_uid, Some("audio")) {
        return resp;
    }
    let Some(file) = form.first_file("file") else {
        return (StatusCode::UNPROCESSABLE_ENTITY, Json(json!({ "detail": "Missing file upload `file`" }))).into_response();
    };
    let params = json!({
        "model": model_uid,
        "audio_base64": B64.encode(&file.bytes),
    });
    match invoke_unary_with_metrics(&state, model_uid, Some("audio"), "audio_embeddings", params, AUDIO_TIMEOUT).await {
        Ok(res) => Json(res).into_response(),
        Err(e) => supervisor_error_to_response(e),
    }
}

pub async fn create_speech(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let principal = match require_auth(&state, "POST", "/v1/audio/speech", &headers, peer.0, &["models:read"]) {
        Ok(p) => p,
        Err(resp) => return resp,
    };

    let (model_uid, text_input, voice, response_format, speed, stream_mode, kwargs, prompt_speech_b64, prompt_latent_b64, emo_prompt_b64) =
        if is_multipart_content_type(&headers) {
            let form = match parse_multipart(&headers, &body) {
                Ok(f) => f,
                Err(e) => return (StatusCode::BAD_REQUEST, Json(json!({ "detail": e }))).into_response(),
            };
            let Some(m) = form.first_field("model").filter(|s| !s.is_empty()).map(String::from) else {
                return (StatusCode::BAD_REQUEST, Json(json!({ "detail": "Missing `model`" }))).into_response();
            };
            let Some(inp) = form.first_field("input").map(String::from) else {
                return (StatusCode::BAD_REQUEST, Json(json!({ "detail": "Missing `input`" }))).into_response();
            };
            let voice = form.first_field("voice").map(String::from);
            let rf = form.first_field("response_format").unwrap_or("mp3").to_string();
            let speed = form.first_field("speed").and_then(|s| s.parse::<f64>().ok()).unwrap_or(1.0);
            let st = form
                .first_field("stream")
                .map(|s| s.eq_ignore_ascii_case("true") || s == "1")
                .unwrap_or(false);
            let kw = match form.first_field("kwargs").filter(|s| !s.trim().is_empty()) {
                Some(raw) => match serde_json::from_str::<Value>(raw) {
                    Ok(Value::Object(map)) => Value::Object(map),
                    _ => return (StatusCode::BAD_REQUEST, Json(json!({ "detail": "Invalid `kwargs` JSON" }))).into_response(),
                },
                None => json!({}),
            };
            let ps = form.first_file("prompt_speech").map(|f| B64.encode(&f.bytes));
            let pl = form.first_file("prompt_latent").map(|f| B64.encode(&f.bytes));
            let ep = form.first_file("emo_prompt_speech").map(|f| B64.encode(&f.bytes));
            (m, inp, voice, rf, speed, st, kw, ps, pl, ep)
        } else {
            let parsed: Value = match serde_json::from_slice(&body) {
                Ok(v) => v,
                Err(e) => return (StatusCode::BAD_REQUEST, Json(json!({ "detail": format!("Invalid JSON: {e}") }))).into_response(),
            };
            let Some(m) = parsed.get("model").and_then(|v| v.as_str()).filter(|s| !s.is_empty()).map(String::from) else {
                return (StatusCode::BAD_REQUEST, Json(json!({ "detail": "Missing `model`" }))).into_response();
            };
            let Some(inp) = parsed.get("input").and_then(|v| v.as_str()).map(String::from) else {
                return (StatusCode::BAD_REQUEST, Json(json!({ "detail": "Missing `input`" }))).into_response();
            };
            let voice = parsed.get("voice").and_then(|v| v.as_str()).map(String::from);
            let rf = parsed.get("response_format").and_then(|v| v.as_str()).unwrap_or("mp3").to_string();
            let speed = parsed.get("speed").and_then(|v| v.as_f64()).unwrap_or(1.0);
            let st = parsed.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
            let kw = match parsed.get("kwargs") {
                Some(Value::String(s)) if !s.trim().is_empty() => match serde_json::from_str::<Value>(s) {
                    Ok(Value::Object(map)) => Value::Object(map),
                    _ => return (StatusCode::BAD_REQUEST, Json(json!({ "detail": "Invalid `kwargs` JSON" }))).into_response(),
                },
                Some(Value::Object(map)) => Value::Object(map.clone()),
                _ => json!({}),
            };
            (m, inp, voice, rf, speed, st, kw, None, None, None)
        };

    if let Err(resp) = check_model_access(principal.as_ref(), &model_uid, Some("audio")) {
        return resp;
    }
    let (session, meta, activity) =
        match state.supervisor.pick_session_or_wake(&model_uid, Some("audio")).await {
            Ok(s) => s,
            Err(e) => return supervisor_error_to_response(e),
        };

    let params = json!({
        "model": model_uid,
        "input": text_input,
        "voice": voice,
        "response_format": response_format,
        "speed": speed,
        "stream": stream_mode,
        "kwargs": kwargs,
        "prompt_speech_base64": prompt_speech_b64,
        "prompt_latent_base64": prompt_latent_b64,
        "emo_prompt_speech_base64": emo_prompt_b64,
    });

    let mut guard = state
        .metrics
        .begin_request(&model_uid, &meta, stream_mode);
    let mut ipc_stream = match session.invoke_inference_stream(&model_uid, "audio_speech", params).await {
        Ok(s) => s,
        Err(e) => {
            guard.mark_error();
            return supervisor_error_to_response(e.into());
        }
    };

    if stream_mode {
        // Streaming audio: each binary frame arrives <= 64 KiB; dropping the HTTP response
        // drops `ipc_stream` and immediately sends Control `CANCEL` to abort synthesis!
        let byte_stream = stream::unfold(
            (ipc_stream, guard, activity),
            |(mut st, mut g, act)| async move {
                loop {
                    match st.next_event().await {
                        Some(StreamEvent::ChunkBinary(b)) => {
                            return Some((Ok::<Bytes, std::io::Error>(b), (st, g, act)))
                        }
                        Some(StreamEvent::ChunkJson(_)) => continue,
                        Some(StreamEvent::End(_)) | None => return None,
                        Some(StreamEvent::Error { message, .. }) => {
                            g.mark_error();
                            return Some((
                                Err(std::io::Error::new(std::io::ErrorKind::Other, message)),
                                (st, g, act),
                            ));
                        }
                        Some(StreamEvent::GenerationInvalidated(r)) => {
                            g.mark_error();
                            return Some((
                                Err(std::io::Error::new(std::io::ErrorKind::BrokenPipe, r)),
                                (st, g, act),
                            ));
                        }
                    }
                }
            },
        );
        let mut resp = Response::new(Body::from_stream(byte_stream));
        resp.headers_mut().insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("application/octet-stream"),
        );
        resp
    } else {
        // Non-streaming audio: accumulate <= 64 KiB binary frames cleanly and return raw bytes.
        let mut out = Vec::new();
        loop {
            match ipc_stream.next_event_timeout(AUDIO_TIMEOUT).await {
                Ok(Some(StreamEvent::ChunkBinary(b))) => out.extend_from_slice(&b),
                Ok(Some(StreamEvent::ChunkJson(_))) => continue,
                Ok(Some(StreamEvent::End(_))) => break,
                Ok(Some(StreamEvent::Error { code, message })) => {
                    guard.mark_error();
                    return supervisor_error_to_response(
                        xf_runtime::RuntimeError::RemoteError { code, message }.into(),
                    );
                }
                Ok(Some(StreamEvent::GenerationInvalidated(r))) => {
                    guard.mark_error();
                    return supervisor_error_to_response(
                        xf_runtime::RuntimeError::GenerationInvalidated(r).into(),
                    );
                }
                Ok(None) => break,
                Err(e) => {
                    guard.mark_error();
                    return supervisor_error_to_response(e.into());
                }
            }
        }
        let mut resp = (StatusCode::OK, Bytes::from(out)).into_response();
        resp.headers_mut().insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static(audio_media_type(&response_format)),
        );
        resp
    }
}
