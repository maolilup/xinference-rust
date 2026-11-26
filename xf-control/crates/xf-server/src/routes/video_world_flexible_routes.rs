use std::time::Duration;

use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use base64::engine::general_purpose::STANDARD as B64;
use base64::Engine;
use bytes::Bytes;
use serde_json::{json, Value};

use crate::app_state::SharedState;
use crate::auth_guard::{check_model_access, require_auth, MaybePeerAddr};
use crate::multipart_parser::parse_multipart;
use crate::routes::model_lifecycle_routes::supervisor_error_to_response;

const VIDEO_WORLD_TIMEOUT: Duration = Duration::from_secs(600);
const FLEXIBLE_TIMEOUT: Duration = Duration::from_secs(300);

fn parse_optional_kwargs(raw: Option<&str>) -> Result<Value, String> {
    match raw.filter(|s| !s.trim().is_empty()) {
        Some(s) => match serde_json::from_str::<Value>(s) {
            Ok(Value::Object(m)) => Ok(Value::Object(m)),
            _ => Err("Invalid `kwargs`: expected JSON object".to_string()),
        },
        None => Ok(json!({})),
    }
}

/// `POST /v1/video/generations` (`models:read`, JSON).
pub async fn create_videos(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    let principal = match require_auth(
        &state,
        "POST",
        "/v1/video/generations",
        &headers,
        peer.0,
        &["models:read"],
    ) {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    let Some(obj) = body.as_object() else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "detail": "Expected JSON object" })),
        )
            .into_response();
    };
    let Some(model_uid) = obj
        .get("model")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "detail": "Missing required field `model`" })),
        )
            .into_response();
    };
    let Some(prompt) = obj.get("prompt") else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "detail": "Missing required field `prompt`" })),
        )
            .into_response();
    };
    if let Err(resp) = check_model_access(principal.as_ref(), model_uid, Some("video")) {
        return resp;
    }
    let kw = match obj.get("kwargs") {
        Some(Value::String(s)) => match parse_optional_kwargs(Some(s)) {
            Ok(v) => v,
            Err(e) => return (StatusCode::BAD_REQUEST, Json(json!({ "detail": e }))).into_response(),
        },
        Some(Value::Object(m)) => Value::Object(m.clone()),
        _ => json!({}),
    };
    let (session, _) = match state.supervisor.pick_session(model_uid, Some("video")) {
        Ok(s) => s,
        Err(e) => return supervisor_error_to_response(e),
    };
    let params = json!({
        "model": model_uid,
        "prompt": prompt,
        "n": obj.get("n").and_then(Value::as_i64).unwrap_or(1),
        "kwargs": kw,
    });
    match session
        .invoke_unary("video_text_to_video", params, VIDEO_WORLD_TIMEOUT)
        .await
    {
        Ok(res) => Json(res).into_response(),
        Err(e) => supervisor_error_to_response(e.into()),
    }
}

/// `POST /v1/video/generations/image` (`models:read`, multipart form).
pub async fn create_videos_from_images(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let principal = match require_auth(
        &state,
        "POST",
        "/v1/video/generations/image",
        &headers,
        peer.0,
        &["models:read"],
    ) {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    let form = match parse_multipart(&headers, &body) {
        Ok(f) => f,
        Err(e) => return (StatusCode::BAD_REQUEST, Json(json!({ "detail": e }))).into_response(),
    };
    let Some(model_uid) = form.first_field("model").filter(|s| !s.is_empty()) else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "detail": "Missing required form field `model`" })),
        )
            .into_response();
    };
    let Some(img) = form.first_file("image") else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "detail": "Missing required file field `image`" })),
        )
            .into_response();
    };
    if let Err(resp) = check_model_access(principal.as_ref(), model_uid, Some("video")) {
        return resp;
    }
    let kw = match parse_optional_kwargs(form.first_field("kwargs")) {
        Ok(v) => v,
        Err(e) => return (StatusCode::BAD_REQUEST, Json(json!({ "detail": e }))).into_response(),
    };
    let (session, _) = match state.supervisor.pick_session(model_uid, Some("video")) {
        Ok(s) => s,
        Err(e) => return supervisor_error_to_response(e),
    };
    let params = json!({
        "model": model_uid,
        "image_base64": B64.encode(&img.bytes),
        "video_base64": form.first_file("video").map(|f| B64.encode(&f.bytes)),
        "prompt": form.first_field("prompt"),
        "negative_prompt": form.first_field("negative_prompt"),
        "n": form.first_field("n").and_then(|s| s.parse::<i64>().ok()).unwrap_or(1),
        "kwargs": kw,
    });
    match session
        .invoke_unary("video_image_to_video", params, VIDEO_WORLD_TIMEOUT)
        .await
    {
        Ok(res) => Json(res).into_response(),
        Err(e) => supervisor_error_to_response(e.into()),
    }
}

/// `POST /v1/video/generations/flf` (`models:read`, multipart form with `first_frame` + `last_frame`).
pub async fn create_videos_from_flf(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let principal = match require_auth(
        &state,
        "POST",
        "/v1/video/generations/flf",
        &headers,
        peer.0,
        &["models:read"],
    ) {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    let form = match parse_multipart(&headers, &body) {
        Ok(f) => f,
        Err(e) => return (StatusCode::BAD_REQUEST, Json(json!({ "detail": e }))).into_response(),
    };
    let Some(model_uid) = form.first_field("model").filter(|s| !s.is_empty()) else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "detail": "Missing required form field `model`" })),
        )
            .into_response();
    };
    let (Some(first), Some(last)) = (form.first_file("first_frame"), form.first_file("last_frame")) else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "detail": "Missing required file fields `first_frame` and `last_frame`" })),
        )
            .into_response();
    };
    if let Err(resp) = check_model_access(principal.as_ref(), model_uid, Some("video")) {
        return resp;
    }
    let kw = match parse_optional_kwargs(form.first_field("kwargs")) {
        Ok(v) => v,
        Err(e) => return (StatusCode::BAD_REQUEST, Json(json!({ "detail": e }))).into_response(),
    };
    let (session, _) = match state.supervisor.pick_session(model_uid, Some("video")) {
        Ok(s) => s,
        Err(e) => return supervisor_error_to_response(e),
    };
    let params = json!({
        "model": model_uid,
        "first_frame_base64": B64.encode(&first.bytes),
        "last_frame_base64": B64.encode(&last.bytes),
        "prompt": form.first_field("prompt"),
        "negative_prompt": form.first_field("negative_prompt"),
        "n": form.first_field("n").and_then(|s| s.parse::<i64>().ok()).unwrap_or(1),
        "kwargs": kw,
    });
    match session
        .invoke_unary("video_flf_to_video", params, VIDEO_WORLD_TIMEOUT)
        .await
    {
        Ok(res) => Json(res).into_response(),
        Err(e) => supervisor_error_to_response(e.into()),
    }
}

/// `POST /v1/worlds/generations` (`models:read`, JSON).
pub async fn create_world(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    let principal = match require_auth(
        &state,
        "POST",
        "/v1/worlds/generations",
        &headers,
        peer.0,
        &["models:read"],
    ) {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    let Some(obj) = body.as_object() else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "detail": "Invalid request body: expected JSON object" })),
        )
            .into_response();
    };
    let Some(model_uid) = obj
        .get("model")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "detail": "Missing required field `model`" })),
        )
            .into_response();
    };
    if let Err(resp) = check_model_access(principal.as_ref(), model_uid, Some("world")) {
        return resp;
    }
    let has_image = obj.get("image").map(|v| !v.is_null()).unwrap_or(false);
    let has_video = obj.get("video").map(|v| !v.is_null()).unwrap_or(false);
    if has_image && has_video {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "detail": "Only one of image and video may be provided" })),
        )
            .into_response();
    }
    let (session, _) = match state.supervisor.pick_session(model_uid, Some("world")) {
        Ok(s) => s,
        Err(e) => return supervisor_error_to_response(e),
    };
    match session
        .invoke_unary("world_generations", Value::Object(obj.clone()), VIDEO_WORLD_TIMEOUT)
        .await
    {
        Ok(res) => Json(res).into_response(),
        Err(e) => supervisor_error_to_response(e.into()),
    }
}

/// `POST /v1/flexible/infers` (`models:read`, JSON).
pub async fn create_flexible_infer(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    let principal = match require_auth(
        &state,
        "POST",
        "/v1/flexible/infers",
        &headers,
        peer.0,
        &["models:read"],
    ) {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    let Some(obj) = body.as_object() else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "detail": "Expected JSON object" })),
        )
            .into_response();
    };
    let Some(model_uid) = obj
        .get("model")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "detail": "Missing required field `model`" })),
        )
            .into_response();
    };
    if let Err(resp) = check_model_access(principal.as_ref(), model_uid, None) {
        return resp;
    }
    let args = obj.get("args").cloned().unwrap_or_else(|| json!([]));
    let mut kwargs = serde_json::Map::new();
    for (k, v) in obj {
        if k != "model" && k != "args" {
            kwargs.insert(k.clone(), v.clone());
        }
    }
    let (session, _) = match state.supervisor.pick_session(model_uid, None) {
        Ok(s) => s,
        Err(e) => return supervisor_error_to_response(e),
    };
    let params = json!({
        "model": model_uid,
        "args": args,
        "kwargs": Value::Object(kwargs),
    });
    match session
        .invoke_unary("flexible_infer", params, FLEXIBLE_TIMEOUT)
        .await
    {
        Ok(res) => Json(res).into_response(),
        Err(e) => supervisor_error_to_response(e.into()),
    }
}
