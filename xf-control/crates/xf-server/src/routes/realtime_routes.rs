use std::collections::HashSet;
use std::time::Duration;

use axum::extract::ws::{CloseFrame, Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Path as AxumPath, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use futures_util::{SinkExt, StreamExt};
use serde_json::{json, Value};
use tokio_tungstenite::tungstenite;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;

use crate::app_state::SharedState;
use crate::auth_guard::{check_model_access, require_auth, MaybePeerAddr};
use crate::routes::model_lifecycle_routes::supervisor_error_to_response;

const MAX_FRAME_BYTES: usize = 65536;
const START_TIMEOUT: Duration = Duration::from_secs(10);
const SEND_TIMEOUT: Duration = Duration::from_secs(10);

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
    ws: &mut WebSocket,
    close_code: u16,
    err_code: &str,
    detail: &str,
) {
    let payload = realtime_error_json(err_code, detail);
    let _ = tokio::time::timeout(SEND_TIMEOUT, ws.send(Message::Text(payload))).await;
    let _ = tokio::time::timeout(
        SEND_TIMEOUT,
        ws.send(Message::Close(Some(CloseFrame {
            code: close_code,
            reason: detail.to_string().into(),
        }))),
    )
    .await;
}

/// `GET (WS upgrade) /v1/models/:model_uid/realtime` (`models:read`).
pub async fn realtime_ws(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    AxumPath(model_uid): AxumPath<String>,
    ws: WebSocketUpgrade,
) -> Response {
    if let Some(origin) = headers.get("origin").and_then(|v| v.to_str().ok()) {
        let allowed = allowed_realtime_origins();
        if !allowed.contains(origin) {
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

    ws.max_message_size(MAX_FRAME_BYTES)
        .on_upgrade(move |socket| handle_realtime_socket(state, model_uid, subject, socket))
}

async fn handle_realtime_socket(
    state: SharedState,
    model_uid: String,
    subject: String,
    mut client_ws: WebSocket,
) {
    let first_msg = match tokio::time::timeout(START_TIMEOUT, client_ws.recv()).await {
        Ok(Some(Ok(msg))) => msg,
        Ok(Some(Err(_))) | Ok(None) => return,
        Err(_) => {
            send_close_with_error(&mut client_ws, 1008, "timeout", "Timed out waiting for session.start")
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

    let Ok((session, _)) = state.supervisor.pick_session(&model_uid, None) else {
        send_close_with_error(
            &mut client_ws,
            1013,
            "endpoint_unavailable",
            "Realtime endpoint is not ready",
        )
        .await;
        return;
    };

    let descriptor = match session
        .invoke_unary(
            "get_realtime_endpoint",
            json!({
                "model_uid": model_uid,
                "subject": subject,
                "task": task,
            }),
            START_TIMEOUT,
        )
        .await
    {
        Ok(d) => d,
        Err(_) => {
            send_close_with_error(
                &mut client_ws,
                1013,
                "endpoint_unavailable",
                "Realtime endpoint is not ready",
            )
            .await;
            return;
        }
    };

    let ready = descriptor
        .get("readiness")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let desc_uid = descriptor
        .get("model_uid")
        .and_then(Value::as_str)
        .unwrap_or("");
    let Some(endpoint) = descriptor.get("endpoint").and_then(Value::as_str) else {
        send_close_with_error(
            &mut client_ws,
            1013,
            "endpoint_unavailable",
            "Realtime endpoint is not ready",
        )
        .await;
        return;
    };
    let Some(ticket) = descriptor.get("ticket").and_then(Value::as_str) else {
        send_close_with_error(
            &mut client_ws,
            1013,
            "endpoint_unavailable",
            "Realtime ticket missing",
        )
        .await;
        return;
    };
    if !ready || desc_uid != model_uid {
        send_close_with_error(
            &mut client_ws,
            1013,
            "endpoint_unavailable",
            "Realtime endpoint is not ready",
        )
        .await;
        return;
    }

    let mut req = match endpoint.into_client_request() {
        Ok(r) => r,
        Err(_) => {
            send_close_with_error(
                &mut client_ws,
                1013,
                "endpoint_unavailable",
                "Invalid internal realtime endpoint",
            )
            .await;
            return;
        }
    };
    if let Ok(hv) = tungstenite::http::HeaderValue::from_str(&format!("Bearer {ticket}")) {
        req.headers_mut().insert(tungstenite::http::header::AUTHORIZATION, hv);
    }

    let (mut backend_ws, _) = match tokio::time::timeout(
        START_TIMEOUT,
        tokio_tungstenite::connect_async(req),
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
                1013,
                "endpoint_unavailable",
                "Realtime admission failed",
            )
            .await;
            return;
        }
    };

    if tokio::time::timeout(
        SEND_TIMEOUT,
        backend_ws.send(tungstenite::Message::Text(first_text.into())),
    )
    .await
    .is_err()
    {
        send_close_with_error(
            &mut client_ws,
            1011,
            "endpoint_unavailable",
            "Failed sending session.start to realtime backend",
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
                            let err = realtime_error_json("message_too_large", "Media frame exceeds limit");
                            let _ = tokio::time::timeout(SEND_TIMEOUT, client_sink.send(Message::Text(err))).await;
                            let _ = tokio::time::timeout(
                                SEND_TIMEOUT,
                                client_sink.send(Message::Close(Some(CloseFrame {
                                    code: 1009,
                                    reason: "Media frame exceeds limit".into(),
                                }))),
                            ).await;
                            break;
                        }
                        if tokio::time::timeout(
                            SEND_TIMEOUT,
                            backend_sink.send(tungstenite::Message::Binary(data.into())),
                        )
                        .await
                        .is_err()
                        {
                            break;
                        }
                    }
                    Some(Ok(Message::Text(text))) => {
                        if let Err((close_code, err_code, detail)) = parse_event_text(&text) {
                            let err = realtime_error_json(err_code, detail);
                            let _ = tokio::time::timeout(SEND_TIMEOUT, client_sink.send(Message::Text(err))).await;
                            let _ = tokio::time::timeout(
                                SEND_TIMEOUT,
                                client_sink.send(Message::Close(Some(CloseFrame {
                                    code: close_code,
                                    reason: detail.into(),
                                }))),
                            ).await;
                            break;
                        }
                        if tokio::time::timeout(
                            SEND_TIMEOUT,
                            backend_sink.send(tungstenite::Message::Text(text.into())),
                        )
                        .await
                        .is_err()
                        {
                            break;
                        }
                    }
                    Some(Ok(Message::Close(_))) | None | Some(Err(_)) => {
                        let _ = tokio::time::timeout(
                            Duration::from_secs(2),
                            backend_sink.send(tungstenite::Message::Close(None)),
                        )
                        .await;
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
                        if tokio::time::timeout(SEND_TIMEOUT, client_sink.send(Message::Text(text.to_string())))
                            .await
                            .is_err()
                        {
                            break;
                        }
                    }
                    Some(Ok(tungstenite::Message::Binary(data))) => {
                        if tokio::time::timeout(SEND_TIMEOUT, client_sink.send(Message::Binary(data.to_vec())))
                            .await
                            .is_err()
                        {
                            break;
                        }
                    }
                    Some(Ok(tungstenite::Message::Close(frame))) => {
                        let code = frame.map(|f| u16::from(f.code)).unwrap_or(1011);
                        let _ = tokio::time::timeout(
                            SEND_TIMEOUT,
                            client_sink.send(Message::Close(Some(CloseFrame {
                                code,
                                reason: "".into(),
                            }))),
                        ).await;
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
                        let err = realtime_error_json("endpoint_unavailable", "Internal realtime connection failed");
                        let _ = tokio::time::timeout(SEND_TIMEOUT, client_sink.send(Message::Text(err))).await;
                        let _ = tokio::time::timeout(
                            SEND_TIMEOUT,
                            client_sink.send(Message::Close(Some(CloseFrame {
                                code: 1011,
                                reason: "Internal realtime connection failed".into(),
                            }))),
                        ).await;
                        break;
                    }
                }
            }
        }
    }
}
