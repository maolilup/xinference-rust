use std::time::Duration;

use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use base64::engine::general_purpose::STANDARD as B64;
use base64::Engine;
use bytes::Bytes;
use serde::Deserialize;
use serde_json::{json, Map, Value};

use crate::app_state::SharedState;
use crate::auth_guard::{check_model_access, require_auth, MaybePeerAddr};
use crate::multipart_parser::parse_multipart;
use crate::routes::model_lifecycle_routes::supervisor_error_to_response;
use crate::routes::request_routes::{
    extract_request_id, invoke_tracked_with_metrics, invoke_unary_with_metrics, media_error_to_response,
};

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
    let request_id = extract_request_id(obj.get("request_id").and_then(Value::as_str), &kw);
    let params = json!({
        "model": model_uid,
        "prompt": prompt,
        "n": obj.get("n").and_then(Value::as_i64).unwrap_or(1),
        "kwargs": kw,
    });
    match invoke_tracked_with_metrics(
        &state,
            model_uid,
            Some("video"),
            request_id.as_deref(),
            "video_text_to_video",
            params,
            VIDEO_WORLD_TIMEOUT,
        )
        .await
    {
        Ok(res) => Json(res).into_response(),
        Err(e) => media_error_to_response(e, request_id.as_deref()),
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
    let request_id = extract_request_id(form.first_field("request_id"), &kw);
    let params = json!({
        "model": model_uid,
        "image_base64": B64.encode(&img.bytes),
        "video_base64": form.first_file("video").map(|f| B64.encode(&f.bytes)),
        "prompt": form.first_field("prompt"),
        "negative_prompt": form.first_field("negative_prompt"),
        "n": form.first_field("n").and_then(|s| s.parse::<i64>().ok()).unwrap_or(1),
        "kwargs": kw,
    });
    match invoke_tracked_with_metrics(
        &state,
            model_uid,
            Some("video"),
            request_id.as_deref(),
            "video_image_to_video",
            params,
            VIDEO_WORLD_TIMEOUT,
        )
        .await
    {
        Ok(res) => Json(res).into_response(),
        Err(e) => media_error_to_response(e, request_id.as_deref()),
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
    let request_id = extract_request_id(form.first_field("request_id"), &kw);
    let params = json!({
        "model": model_uid,
        "first_frame_base64": B64.encode(&first.bytes),
        "last_frame_base64": B64.encode(&last.bytes),
        "prompt": form.first_field("prompt"),
        "negative_prompt": form.first_field("negative_prompt"),
        "n": form.first_field("n").and_then(|s| s.parse::<i64>().ok()).unwrap_or(1),
        "kwargs": kw,
    });
    match invoke_tracked_with_metrics(
        &state,
            model_uid,
            Some("video"),
            request_id.as_deref(),
            "video_flf_to_video",
            params,
            VIDEO_WORLD_TIMEOUT,
        )
        .await
    {
        Ok(res) => Json(res).into_response(),
        Err(e) => media_error_to_response(e, request_id.as_deref()),
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WorldGenerationBody {
    model: String,
    prompt: String,
    image: Option<String>,
    video: Option<String>,
    #[serde(default)]
    generation_config: Map<String, Value>,
    #[serde(default)]
    extra_body: Map<String, Value>,
    #[serde(rename = "user")]
    _user: Option<String>,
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
    if !body.is_object() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "detail": "Invalid request body: expected JSON object" })),
        )
            .into_response();
    }
    let input: WorldGenerationBody = match serde_json::from_value(body) {
        Ok(input) => input,
        Err(error) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({ "detail": format!("Invalid request body: {error}") })),
            )
                .into_response();
        }
    };
    let model_uid = &input.model;
    if let Err(resp) = check_model_access(principal.as_ref(), model_uid, Some("world")) {
        return resp;
    }
    if input.image.is_some() && input.video.is_some() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "detail": "Only one of image and video may be provided" })),
        )
            .into_response();
    }
    for (media_type, reference) in [("image", input.image.as_deref()), ("video", input.video.as_deref())] {
        if let Some(reference) = reference {
            let valid = reference
                .split_once(',')
                .map(|(hdr, _)| hdr.starts_with(&format!("data:{media_type}/")) && hdr.contains(";base64"))
                .unwrap_or(false);
            if !valid {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({
                        "detail": format!("World generation {media_type} must be a base64 data URL. Use the Xinference client to encode local files.")
                    })),
                )
                    .into_response();
            }
        }
    }
    let request_id = input.extra_body.get("request_id")
        .and_then(Value::as_str)
        .filter(|id| !id.is_empty())
        .or_else(|| input.generation_config.get("request_id")
            .and_then(Value::as_str)
            .filter(|id| !id.is_empty()))
        .map(str::to_owned);
    let params = json!({
        "model": input.model,
        "prompt": input.prompt,
        "image": input.image,
        "video": input.video,
        "generation_config": input.generation_config,
        "extra_body": input.extra_body,
    });
    match invoke_tracked_with_metrics(
        &state,
            model_uid,
            Some("world"),
            request_id.as_deref(),
            "world_generations",
            params,
            VIDEO_WORLD_TIMEOUT,
        )
        .await
    {
        Ok(res) => Json(res).into_response(),
        Err(e) => media_error_to_response(e, request_id.as_deref()),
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
    let params = json!({
        "model": model_uid,
        "args": args,
        "kwargs": Value::Object(kwargs),
    });
    match invoke_unary_with_metrics(
        &state,
        model_uid,
        None,
        "flexible_infer",
        params,
        FLEXIBLE_TIMEOUT,
    )
    .await
    {
        Ok(res) => Json(res).into_response(),
        Err(e) => supervisor_error_to_response(e),
    }
}
