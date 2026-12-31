use std::convert::Infallible;
use std::time::Duration;

use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::Json;
use base64::engine::general_purpose::STANDARD as B64;
use base64::Engine;
use bytes::Bytes;
use futures_util::stream;
use serde_json::{json, Value};

use crate::app_state::SharedState;
use crate::auth_guard::{check_model_access, require_auth, MaybePeerAddr};
use crate::multipart_parser::parse_multipart;
use crate::routes::model_lifecycle_routes::supervisor_error_to_response;
use crate::routes::request_routes::{extract_request_id, invoke_tracked_with_metrics, media_error_to_response};

const IMAGE_TIMEOUT: Duration = Duration::from_secs(300);

fn parse_optional_kwargs(raw: Option<&str>) -> Result<Value, String> {
    match raw.filter(|s| !s.trim().is_empty()) {
        Some(s) => match serde_json::from_str::<Value>(s) {
            Ok(Value::Object(m)) => Ok(Value::Object(m)),
            _ => Err("Invalid `kwargs`: expected JSON object".to_string()),
        },
        None => Ok(json!({})),
    }
}

pub async fn create_images(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    let principal = match require_auth(&state, "POST", "/v1/images/generations", &headers, peer.0, &["models:read"]) {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    let Some(obj) = body.as_object() else {
        return (StatusCode::BAD_REQUEST, Json(json!({ "detail": "Expected JSON object" }))).into_response();
    };
    let Some(model_uid) = obj.get("model").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) else {
        return (StatusCode::BAD_REQUEST, Json(json!({ "detail": "Missing required field `model`" }))).into_response();
    };
    if let Err(resp) = check_model_access(principal.as_ref(), model_uid, Some("image")) {
        return resp;
    }
    let Some(prompt) = obj.get("prompt") else {
        return (StatusCode::BAD_REQUEST, Json(json!({ "detail": "Missing required field `prompt`" }))).into_response();
    };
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
        "n": obj.get("n").and_then(|v| v.as_i64()).unwrap_or(1),
        "size": obj.get("size").and_then(|v| v.as_str()).unwrap_or("1024*1024"),
        "response_format": obj.get("response_format").and_then(|v| v.as_str()).unwrap_or("url"),
        "kwargs": kw,
    });
    match invoke_tracked_with_metrics(
        &state,
            model_uid,
            Some("image"),
            request_id.as_deref(),
            "image_generations",
            params,
            IMAGE_TIMEOUT,
        )
        .await
    {
        Ok(res) => Json(res).into_response(),
        Err(e) => media_error_to_response(e, request_id.as_deref()),
    }
}

pub async fn create_image_edits(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let principal = match require_auth(&state, "POST", "/v1/images/edits", &headers, peer.0, &["models:read"]) {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    let form = match parse_multipart(&headers, &body) {
        Ok(f) => f,
        Err(e) => return (StatusCode::BAD_REQUEST, Json(json!({ "detail": e }))).into_response(),
    };
    let Some(prompt) = form.first_field("prompt").map(String::from) else {
        return (StatusCode::UNPROCESSABLE_ENTITY, Json(json!({ "detail": "Missing `prompt`" }))).into_response();
    };
    let imgs = form.files_for_keys(&["images[]", "images", "image[]", "image"]);
    if imgs.is_empty() {
        return (StatusCode::BAD_REQUEST, Json(json!({ "detail": "At least one image file is required" }))).into_response();
    }
    let rf = form.first_field("response_format").unwrap_or("url").to_string();
    if rf != "url" && rf != "b64_json" {
        return (StatusCode::BAD_REQUEST, Json(json!({ "detail": "response_format must be `url` or `b64_json`" }))).into_response();
    }
    let model_uid = match form.first_field("model").filter(|s| !s.is_empty()) {
        Some(m) => m.to_string(),
        None => {
            // Auto-pick first running image model accessible to this caller matching v4.2.0
            let running = state.supervisor.list_models();
            match running.into_iter().find(|(uid, info)| {
                info.get("model_type")
                    .and_then(|v| v.as_str())
                    .map(|t| t.eq_ignore_ascii_case("image"))
                    .unwrap_or(false)
                    && check_model_access(principal.as_ref(), uid, Some("image")).is_ok()
            }) {
                Some((uid, _)) => uid,
                None => {
                    return (StatusCode::BAD_REQUEST, Json(json!({ "detail": "No available image model found" }))).into_response();
                }
            }
        }
    };
    if let Err(resp) = check_model_access(principal.as_ref(), &model_uid, Some("image")) {
        return resp;
    }
    let size = form
        .first_field("size")
        .filter(|size| *size != "original")
        .unwrap_or_default()
        .replace('x', "*");
    let n = form.first_field("n").and_then(|s| s.parse::<i64>().ok()).unwrap_or(1);
    let stream_mode = form
        .first_field("stream")
        .map(|s| s.eq_ignore_ascii_case("true") || s == "1")
        .unwrap_or(false);
    let mask_b64 = form.first_file("mask").map(|f| B64.encode(&f.bytes));
    let imgs_b64: Vec<String> = imgs.iter().map(|f| B64.encode(&f.bytes)).collect();
    let mut kw = match parse_optional_kwargs(form.first_field("kwargs")) {
        Ok(v) => v,
        Err(e) => return (StatusCode::BAD_REQUEST, Json(json!({ "detail": e }))).into_response(),
    };
    if let Some(raw) = form.first_field("use_lightning") {
        let Some(enabled) = parse_lightning(raw) else {
            return (StatusCode::UNPROCESSABLE_ENTITY, Json(json!({"detail":"Invalid use_lightning"}))).into_response();
        };
        kw["use_lightning"] = json!(enabled);
    }
    let description = match state.supervisor.describe_model(&model_uid) {
        Ok(desc) => desc,
        Err(e) => return supervisor_error_to_response(e),
    };
    let request_id = extract_request_id(form.first_field("request_id"), &kw);

    let params = json!({
        "model": model_uid,
        "model_name": description.get("model_name"),
        "prompt": prompt,
        "images_base64": imgs_b64,
        "mask_base64": mask_b64,
        "n": if n == 0 { 1 } else { n },
        "size": size,
        "response_format": rf,
        "kwargs": kw,
    });

    if stream_mode {
        let has_mask = mask_b64.is_some();
        let state_clone = state.clone();
        let model_uid_clone = model_uid.clone();
        let request_id_clone = request_id.clone();
        let ev_stream = stream::once(async move {
            let mut events = vec![Event::default()
                .event("start")
                .data(json!({ "type": "image_edit_started" }).to_string())];
            if has_mask {
                events.push(
                    Event::default()
                        .event("processing")
                        .data(json!({ "type": "mask_loaded" }).to_string()),
                );
            }
            events.push(
                Event::default()
                    .event("processing")
                    .data(json!({ "type": "starting_generation" }).to_string()),
            );
            match invoke_tracked_with_metrics(
                &state_clone,
                &model_uid_clone,
                Some("image"),
                request_id_clone.as_deref(),
                "image_edits",
                params,
                IMAGE_TIMEOUT,
            )
            .await
            {
                Ok(res) => events.push(Event::default().event("complete").data(res.to_string())),
                Err(e) => events.push(
                    Event::default()
                        .event("error")
                        .data(json!({ "type": "image_edit_error", "message": e.to_string() }).to_string()),
                ),
            }
            stream::iter(events.into_iter().map(Ok::<Event, Infallible>))
        });
        use futures_util::StreamExt;
        return crate::sse_framing::v420_sse(
            Sse::new(ev_stream.flatten())
                .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
                .into_response(),
        );
    }

    match invoke_tracked_with_metrics(
        &state,
            &model_uid,
            Some("image"),
            request_id.as_deref(),
            "image_edits",
            params,
            IMAGE_TIMEOUT,
        )
        .await
    {
        Ok(res) => Json(res).into_response(),
        Err(e) => media_error_to_response(e, request_id.as_deref()),
    }
}

pub async fn create_variations(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let principal = match require_auth(&state, "POST", "/v1/images/variations", &headers, peer.0, &["models:read"]) {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    let form = match parse_multipart(&headers, &body) {
        Ok(f) => f,
        Err(e) => return (StatusCode::BAD_REQUEST, Json(json!({ "detail": e }))).into_response(),
    };
    let Some(model_uid) = form.first_field("model").filter(|s| !s.is_empty()) else {
        return (StatusCode::UNPROCESSABLE_ENTITY, Json(json!({ "detail": "Missing `model`" }))).into_response();
    };
    if let Err(resp) = check_model_access(principal.as_ref(), model_uid, Some("image")) {
        return resp;
    }
    let imgs = form.files_for_keys(&["image", "image[]"]);
    if imgs.is_empty() {
        return (StatusCode::UNPROCESSABLE_ENTITY, Json(json!({ "detail": "Missing `image` file" }))).into_response();
    }
    let kw = match parse_optional_kwargs(form.first_field("kwargs")) {
        Ok(v) => v,
        Err(e) => return (StatusCode::BAD_REQUEST, Json(json!({ "detail": e }))).into_response(),
    };
    let request_id = extract_request_id(form.first_field("request_id"), &kw);
    let params = json!({
        "model": model_uid,
        "images_base64": imgs.iter().map(|f| B64.encode(&f.bytes)).collect::<Vec<_>>(),
        "prompt": form.first_field("prompt"),
        "negative_prompt": form.first_field("negative_prompt"),
        "n": form.first_field("n").and_then(|s| s.parse::<i64>().ok()).unwrap_or(1),
        "size": form.first_field("size"),
        "response_format": form.first_field("response_format").unwrap_or("url"),
        "kwargs": kw,
    });
    match invoke_tracked_with_metrics(
        &state,
            model_uid,
            Some("image"),
            request_id.as_deref(),
            "image_variations",
            params,
            IMAGE_TIMEOUT,
        )
        .await
    {
        Ok(res) => Json(res).into_response(),
        Err(e) => media_error_to_response(e, request_id.as_deref()),
    }
}

pub async fn create_inpainting(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let principal = match require_auth(&state, "POST", "/v1/images/inpainting", &headers, peer.0, &["models:read"]) {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    let form = match parse_multipart(&headers, &body) {
        Ok(f) => f,
        Err(e) => return (StatusCode::BAD_REQUEST, Json(json!({ "detail": e }))).into_response(),
    };
    let Some(model_uid) = form.first_field("model").filter(|s| !s.is_empty()) else {
        return (StatusCode::UNPROCESSABLE_ENTITY, Json(json!({ "detail": "Missing `model`" }))).into_response();
    };
    if let Err(resp) = check_model_access(principal.as_ref(), model_uid, Some("image")) {
        return resp;
    }
    let Some(image) = form.first_file("image") else {
        return (StatusCode::UNPROCESSABLE_ENTITY, Json(json!({ "detail": "Missing `image`" }))).into_response();
    };
    let Some(mask) = form.first_file("mask_image") else {
        return (StatusCode::UNPROCESSABLE_ENTITY, Json(json!({ "detail": "Missing `mask_image`" }))).into_response();
    };
    let kw = match parse_optional_kwargs(form.first_field("kwargs")) {
        Ok(v) => v,
        Err(e) => return (StatusCode::BAD_REQUEST, Json(json!({ "detail": e }))).into_response(),
    };
    let request_id = extract_request_id(form.first_field("request_id"), &kw);
    let params = json!({
        "model": model_uid,
        "image_base64": B64.encode(&image.bytes),
        "mask_base64": B64.encode(&mask.bytes),
        "prompt": form.first_field("prompt"),
        "negative_prompt": form.first_field("negative_prompt"),
        "n": form.first_field("n").and_then(|s| s.parse::<i64>().ok()).unwrap_or(1),
        "size": form.first_field("size"),
        "response_format": form.first_field("response_format").unwrap_or("url"),
        "kwargs": kw,
    });
    match invoke_tracked_with_metrics(
        &state,
            model_uid,
            Some("image"),
            request_id.as_deref(),
            "image_inpainting",
            params,
            IMAGE_TIMEOUT,
        )
        .await
    {
        Ok(res) => Json(res).into_response(),
        Err(e) => media_error_to_response(e, request_id.as_deref()),
    }
}

pub async fn create_ocr(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let principal = match require_auth(&state, "POST", "/v1/images/ocr", &headers, peer.0, &["models:read"]) {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    let form = match parse_multipart(&headers, &body) {
        Ok(f) => f,
        Err(e) => return (StatusCode::BAD_REQUEST, Json(json!({ "detail": e }))).into_response(),
    };
    let Some(model_uid) = form.first_field("model").filter(|s| !s.is_empty()) else {
        return (StatusCode::UNPROCESSABLE_ENTITY, Json(json!({ "detail": "Missing `model`" }))).into_response();
    };
    if let Err(resp) = check_model_access(principal.as_ref(), model_uid, Some("image")) {
        return resp;
    }
    let Some(image) = form.first_file("image") else {
        return (StatusCode::UNPROCESSABLE_ENTITY, Json(json!({ "detail": "Missing `image`" }))).into_response();
    };
    let kw = match parse_optional_kwargs(form.first_field("kwargs")) {
        Ok(v) => v,
        Err(e) => return (StatusCode::BAD_REQUEST, Json(json!({ "detail": e }))).into_response(),
    };
    let request_id = extract_request_id(form.first_field("request_id"), &kw);
    let params = json!({
        "model": model_uid,
        "image_base64": B64.encode(&image.bytes),
        "kwargs": kw,
    });
    match invoke_tracked_with_metrics(
        &state,
            model_uid,
            Some("image"),
            request_id.as_deref(),
            "image_ocr",
            params,
            IMAGE_TIMEOUT,
        )
        .await
    {
        Ok(res) => Json(res).into_response(),
        Err(e) => media_error_to_response(e, request_id.as_deref()),
    }
}

pub async fn create_doc_analyze(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let principal = match require_auth(&state, "POST", "/v1/images/docanalyze", &headers, peer.0, &["models:read"]) {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    let form = match parse_multipart(&headers, &body) {
        Ok(f) => f,
        Err(e) => return (StatusCode::BAD_REQUEST, Json(json!({ "detail": e }))).into_response(),
    };
    let Some(model_uid) = form.first_field("model").filter(|s| !s.is_empty()) else {
        return (StatusCode::UNPROCESSABLE_ENTITY, Json(json!({ "detail": "Missing `model`" }))).into_response();
    };
    if let Err(resp) = check_model_access(principal.as_ref(), model_uid, Some("image")) {
        return resp;
    }
    let Some(file) = form.first_file("file") else {
        return (StatusCode::UNPROCESSABLE_ENTITY, Json(json!({ "detail": "Missing `file`" }))).into_response();
    };
    if file.bytes.is_empty() || file.filename.is_empty() {
        return (StatusCode::BAD_REQUEST, Json(json!({ "detail": "File can't be empty" }))).into_response();
    }
    let kw = match parse_optional_kwargs(form.first_field("kwargs")) {
        Ok(v) => v,
        Err(e) => return (StatusCode::BAD_REQUEST, Json(json!({ "detail": e }))).into_response(),
    };
    let request_id = extract_request_id(form.first_field("request_id"), &kw);
    let params = json!({
        "model": model_uid,
        "filename": file.filename,
        "file_base64": B64.encode(&file.bytes),
        "kwargs": kw,
    });
    match invoke_tracked_with_metrics(
        &state,
            model_uid,
            Some("image"),
            request_id.as_deref(),
            "image_docanalyze",
            params,
            IMAGE_TIMEOUT,
        )
        .await
    {
        Ok(res) => Json(res).into_response(),
        Err(e) => media_error_to_response(e, request_id.as_deref()),
    }
}

fn parse_lightning(value: &str) -> Option<bool> {
    match value.to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" | "on" | "t" | "y" => Some(true),
        "false" | "0" | "no" | "off" | "f" | "n" => Some(false),
        _ => None,
    }
}

#[test]
fn image_edits_distinguish_false_from_invalid_lightning() {
    assert_eq!(parse_lightning("False"), Some(false));
    assert_eq!(parse_lightning("1"), Some(true));
    assert_eq!(parse_lightning("maybe"), None);
}
