use std::collections::HashSet;
use std::error::Error as _;
use std::time::Duration;

use axum::extract::ws::{CloseFrame, Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Path as AxumPath, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use futures_util::{Sink, SinkExt, StreamExt};
use serde_json::{json, Value};
use tokio_tungstenite::tungstenite;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use xf_runtime::RuntimeError;

use crate::app_state::SharedState;
use crate::auth_guard::{check_model_access, require_auth, resolve_client_ip, MaybePeerAddr};
use crate::routes::model_lifecycle_routes::supervisor_error_to_response;

const MAX_FRAME_BYTES: usize = 65536;
// Preserve the gateway's 64 KiB application errors inside Uvicorn's 16 MiB transport limit.
const MAX_TRANSPORT_BYTES: usize = 16 * 1024 * 1024;
const MAX_OUTPUT_BYTES: usize = 2 * 1024 * 1024;
const START_TIMEOUT: Duration = Duration::from_secs(10);
const SEND_TIMEOUT: Duration = Duration::from_secs(10);
const SESSION_FAILED: &str = "Realtime session could not be completed";

fn allowed_realtime_origins() -> HashSet<String> {
    std::env::var("XINFERENCE_REALTIME_ALLOWED_ORIGINS")
        .unwrap_or_default()
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from)
        .collect()
}

fn realtime_error_json(code: &str, detail: &str) -> String {
    json!({
        "event": "error",
        "code": code,
        "detail": detail,
    })
    .to_string()
}

fn parse_event_text(text: &str) -> Result<Value, (u16, &'static str, &'static str)> {
    if text.len() > MAX_FRAME_BYTES {
        return Err((1009, "message_too_large", "Control message exceeds limit"));
    }
    let val: Value = serde_json::from_str(text)
        .map_err(|_| (1008, "invalid_event", "Expected a JSON control event"))?;
    let Some(obj) = val.as_object() else {
        return Err((1008, "invalid_event", "Expected an event object"));
    };
    if obj.get("event").and_then(Value::as_str).is_none() {
        return Err((1008, "invalid_event", "Expected an event object"));
    }
    Ok(val)
}

fn validate_start_event(val: &Value) -> Result<String, (u16, &'static str, &'static str)> {
    let Some(obj) = val.as_object() else {
        return Err((1008, "invalid_state", "First message must be session.start"));
    };
    for key in obj.keys() {
        if !matches!(
            key.as_str(),
            "event" | "protocol_version" | "task" | "input" | "parameters"
        ) {
            return Err((1008, "invalid_config", "Unknown session configuration field"));
        }
    }
    if obj.get("event").and_then(Value::as_str) != Some("session.start") {
        return Err((1008, "invalid_state", "First message must be session.start"));
    }
    let ver_ok = obj
        .get("protocol_version")
        .is_some_and(|v| !v.is_boolean() && v.as_i64() == Some(1));
    if !ver_ok {
        return Err((1008, "unsupported_version", "Supported protocol version is 1"));
    }
    let Some(task) = obj
        .get("task")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    else {
        return Err((1008, "invalid_config", "A task is required"));
    };
    if !obj.get("input").is_some_and(Value::is_object) {
        return Err((1008, "invalid_config", "input and parameters must be objects"));
    }
    if obj.get("parameters").is_some_and(|v| !v.is_object()) {
        return Err((1008, "invalid_config", "input and parameters must be objects"));
    }
    Ok(task.to_string())
}

async fn send_close_with_error(
    ws: &mut (impl Sink<Message, Error = axum::Error> + Unpin),
    close_code: u16,
    err_code: &str,
    detail: &str,
) {
    let payload = realtime_error_json(err_code, detail);
    let _ = tokio::time::timeout(SEND_TIMEOUT, ws.send(Message::Text(payload))).await;
    send_close(ws, close_code).await;
}

async fn send_close(ws: &mut (impl Sink<Message, Error = axum::Error> + Unpin), code: u16) {
    let _ = tokio::time::timeout(
        SEND_TIMEOUT,
        ws.send(Message::Close(Some(CloseFrame {
            code,
            reason: "".into(),
        }))),
    )
    .await;
}

fn exceeds_transport_limit(error: &axum::Error) -> bool {
    matches!(
        error.source().and_then(|source| source.downcast_ref::<tungstenite::Error>()),
        Some(tungstenite::Error::Capacity(_))
    )
}

async fn receive_first_message(socket: &mut WebSocket) -> Option<Result<Message, axum::Error>> {
    loop {
        match socket.recv().await {
            // Tungstenite handles protocol pings itself, before exposing them to the gateway.
            Some(Ok(Message::Ping(_) | Message::Pong(_))) => continue,
            result => return result,
        }
    }
}

/// `GET (WS upgrade) /v1/models/:model_uid/realtime` (`models:read`).
pub async fn realtime_ws(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    AxumPath(model_uid): AxumPath<String>,
    ws: WebSocketUpgrade,
) -> Response {
    if peer.0.is_none()
        || !state
            .auth
            .config()
            .is_ip_allowed(&resolve_client_ip(&state, &headers, peer.0))
    {
        return StatusCode::FORBIDDEN.into_response();
    }

    if let Some(origin) = headers.get("origin").filter(|v| !v.is_empty()) {
        let allowed = allowed_realtime_origins();
        if !origin.to_str().is_ok_and(|origin| allowed.contains(origin)) {
            return (
                StatusCode::FORBIDDEN,
                Json(json!({ "detail": "Realtime Origin is not allowed" })),
            )
                .into_response();
        }
    }

    let path = format!("/v1/models/{model_uid}/realtime");
    let principal = match require_auth(&state, "GET", &path, &headers, peer.0, &["models:read"]) {
        Ok(p) => p,
        Err(resp) => return resp,
    };

    let desc = match state.supervisor.describe_model(&model_uid) {
        Ok(d) => d,
        Err(e) => return supervisor_error_to_response(e),
    };
    let model_type = desc.get("model_type").and_then(Value::as_str);
    if let Err(resp) = check_model_access(principal.as_ref(), &model_uid, model_type) {
        return resp;
    }

    let subject = principal
        .as_ref()
        .map(|p| p.user().id.to_string())
        .unwrap_or_else(|| "anonymous".to_string());

    ws.max_frame_size(MAX_TRANSPORT_BYTES)
        .max_message_size(MAX_TRANSPORT_BYTES)
        .on_upgrade(move |socket| handle_realtime_socket(state, model_uid, subject, socket))
}

async fn handle_realtime_socket(
    state: SharedState,
    model_uid: String,
    subject: String,
    mut client_ws: WebSocket,
) {
    let first_msg = match tokio::time::timeout(START_TIMEOUT, receive_first_message(&mut client_ws)).await {
        Ok(Some(Ok(msg))) => msg,
        Ok(Some(Err(error))) => {
            if exceeds_transport_limit(&error) {
                send_close(&mut client_ws, 1009).await;
            }
            return;
        }
        Ok(None) => return,
        Err(_) => {
            send_close_with_error(&mut client_ws, 1011, "endpoint_unavailable", SESSION_FAILED)
                .await;
            return;
        }
    };

    let first_text = match first_msg {
        Message::Text(t) => t,
        Message::Close(_) => return,
        _ => {
            send_close_with_error(
                &mut client_ws,
                1008,
                "invalid_state",
                "First message must be session.start",
            )
            .await;
            return;
        }
    };

    let parsed = match parse_event_text(&first_text) {
        Ok(v) => v,
        Err((close_code, err_code, detail)) => {
            send_close_with_error(&mut client_ws, close_code, err_code, detail).await;
            return;
        }
    };
    let task = match validate_start_event(&parsed) {
        Ok(t) => t,
        Err((close_code, err_code, detail)) => {
            send_close_with_error(&mut client_ws, close_code, err_code, detail).await;
            return;
        }
    };

    let (candidates, _activity_guard) =
        match state.supervisor.realtime_candidates_or_wake(&model_uid).await {
            Ok(pair) => pair,
            Err(_) => {
                send_close_with_error(&mut client_ws, 1013, "endpoint_unavailable", "Model is not ready").await;
                return;
            }
        };
    let deadline = tokio::time::Instant::now() + START_TIMEOUT;
    let mut busy = false;
    let mut selected = None;
    for session in candidates {
        let request = session.invoke_unary(
            "get_realtime_endpoint",
            json!({"model_uid": model_uid, "subject": subject, "task": task}),
            START_TIMEOUT,
        );
        match tokio::time::timeout_at(deadline, request).await {
            Ok(Ok(d)) if d["readiness"] == true && d["model_uid"] == model_uid => {
                selected = Some((session, d));
                break;
            }
            Ok(Ok(_)) | Ok(Err(RuntimeError::GenerationInvalidated(_))) => continue,
            Ok(Err(RuntimeError::RemoteError { code, message })) => match code.as_str() {
                "capacity_exceeded" | "replica_busy" => busy = true,
                "endpoint_unavailable" => continue,
                "unsupported_task" => {
                    send_close_with_error(&mut client_ws, 1008, &code, &message).await;
                    return;
                }
                _ => {
                    send_close_with_error(&mut client_ws, 1011, "endpoint_unavailable", SESSION_FAILED).await;
                    return;
                }
            },
            Err(_) => break,
            Ok(Err(_)) => {
                send_close_with_error(&mut client_ws, 1011, "endpoint_unavailable", SESSION_FAILED).await;
                return;
            }
        }
    }
    let Some((_pinned, descriptor)) = selected else {
        let (code, detail) = if busy {
            ("capacity_exceeded", "Realtime capacity unavailable")
        } else {
            ("endpoint_unavailable", "Model is not ready")
        };
        send_close_with_error(&mut client_ws, 1013, code, detail).await;
        return;
    };
    let (Some(endpoint), Some(ticket)) = (
        descriptor.get("endpoint").and_then(Value::as_str),
        descriptor.get("ticket").and_then(Value::as_str),
    ) else {
        send_close_with_error(&mut client_ws, 1011, "endpoint_unavailable", SESSION_FAILED).await;
        return;
    };

    let mut req = match endpoint.into_client_request() {
        Ok(r) => r,
        Err(_) => {
            send_close_with_error(
                &mut client_ws,
                1011,
                "endpoint_unavailable",
                SESSION_FAILED,
            )
            .await;
            return;
        }
    };
    let Ok(authorization) = tungstenite::http::HeaderValue::from_str(&format!("Bearer {ticket}")) else {
        send_close_with_error(&mut client_ws, 1011, "endpoint_unavailable", SESSION_FAILED).await;
        return;
    };
    req.headers_mut().insert(tungstenite::http::header::AUTHORIZATION, authorization);

    let config = tungstenite::protocol::WebSocketConfig {
        max_message_size: Some(MAX_OUTPUT_BYTES),
        max_frame_size: Some(MAX_OUTPUT_BYTES),
        ..Default::default()
    };
    let (mut backend_ws, _) = match tokio::time::timeout(
        START_TIMEOUT,
        tokio_tungstenite::connect_async_with_config(req, Some(config), false),
    )
    .await
    {
        Ok(Ok(pair)) => pair,
        Ok(Err(tungstenite::Error::Http(resp))) => {
            let err_code = if resp
                .headers()
                .get("x-xinference-realtime-error")
                .and_then(|v| v.to_str().ok())
                == Some("capacity_exceeded")
            {
                "capacity_exceeded"
            } else {
                "endpoint_unavailable"
            };
            send_close_with_error(&mut client_ws, 1013, err_code, "Realtime admission failed").await;
            return;
        }
        _ => {
            send_close_with_error(
                &mut client_ws,
                1011,
                "endpoint_unavailable",
                SESSION_FAILED,
            )
            .await;
            return;
        }
    };

    if !matches!(tokio::time::timeout(
        SEND_TIMEOUT,
        backend_ws.send(tungstenite::Message::Text(first_text.into())),
    )
    .await, Ok(Ok(())))
    {
        send_close_with_error(
            &mut client_ws,
            1011,
            "endpoint_unavailable",
            SESSION_FAILED,
        )
        .await;
        return;
    }

    let (mut client_sink, mut client_stream) = client_ws.split();
    let (mut backend_sink, mut backend_stream) = backend_ws.split();

    loop {
        tokio::select! {
            client_item = client_stream.next() => {
                match client_item {
                    Some(Ok(Message::Binary(data))) => {
                        if data.len() > MAX_FRAME_BYTES {
                            send_close_with_error(
                                &mut client_sink, 1009, "message_too_large", "Media frame exceeds limit",
                            ).await;
                            break;
                        }
                        if !matches!(tokio::time::timeout(
                            SEND_TIMEOUT,
                            backend_sink.send(tungstenite::Message::Binary(data.into())),
                        )
                        .await, Ok(Ok(())))
                        {
                            send_close_with_error(&mut client_sink, 1011, "endpoint_unavailable", SESSION_FAILED).await;
                            break;
                        }
                    }
                    Some(Ok(Message::Text(text))) => {
                        if let Err((close_code, err_code, detail)) = parse_event_text(&text) {
                            send_close_with_error(&mut client_sink, close_code, err_code, detail).await;
                            break;
                        }
                        if !matches!(tokio::time::timeout(
                            SEND_TIMEOUT,
                            backend_sink.send(tungstenite::Message::Text(text.into())),
                        )
                        .await, Ok(Ok(())))
                        {
                            send_close_with_error(&mut client_sink, 1011, "endpoint_unavailable", SESSION_FAILED).await;
                            break;
                        }
                    }
                    Some(Err(error)) if exceeds_transport_limit(&error) => {
                        send_close(&mut client_sink, 1009).await;
                        break;
                    }
                    Some(Ok(Message::Close(_))) | None | Some(Err(_)) => {
                        break;
                    }
                    Some(Ok(Message::Ping(p))) => {
                        let _ = tokio::time::timeout(SEND_TIMEOUT, client_sink.send(Message::Pong(p))).await;
                    }
                    Some(Ok(Message::Pong(_))) => {}
                }
            }
            backend_item = backend_stream.next() => {
                match backend_item {
                    Some(Ok(tungstenite::Message::Text(text))) => {
                        if !matches!(tokio::time::timeout(SEND_TIMEOUT, client_sink.send(Message::Text(text.to_string())))
                            .await, Ok(Ok(())))
                        {
                            break;
                        }
                    }
                    Some(Ok(tungstenite::Message::Binary(data))) => {
                        if !matches!(tokio::time::timeout(SEND_TIMEOUT, client_sink.send(Message::Binary(data.to_vec())))
                            .await, Ok(Ok(())))
                        {
                            break;
                        }
                    }
                    Some(Ok(tungstenite::Message::Close(frame))) => {
                        let code = frame.map(|f| u16::from(f.code)).unwrap_or(1011);
                        send_close(&mut client_sink, code).await;
                        break;
                    }
                    Some(Ok(tungstenite::Message::Ping(p))) => {
                        let _ = tokio::time::timeout(
                            SEND_TIMEOUT,
                            backend_sink.send(tungstenite::Message::Pong(p)),
                        )
                        .await;
                    }
                    Some(Ok(tungstenite::Message::Pong(_))) | Some(Ok(tungstenite::Message::Frame(_))) => {}
                    Some(Err(_)) | None => {
                        send_close_with_error(
                            &mut client_sink, 1011, "endpoint_unavailable", "Internal realtime connection failed",
                        ).await;
                        break;
                    }
                }
            }
        }
    }
    let _ = tokio::time::timeout(
        Duration::from_secs(2),
        backend_sink.send(tungstenite::Message::Close(None)),
    )
    .await;
}
