use std::time::Duration;

use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::{json, Value};

use crate::app_state::SharedState;
use crate::auth_guard::{check_model_access, require_auth, MaybePeerAddr};
use crate::routes::model_lifecycle_routes::supervisor_error_to_response;

const EMBED_TIMEOUT: Duration = Duration::from_secs(120);

pub async fn create_embedding(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    let principal = match require_auth(&state, "POST", "/v1/embeddings", &headers, peer.0, &["models:read"]) {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    let Some(obj) = body.as_object() else {
        return (StatusCode::BAD_REQUEST, Json(json!({ "detail": "Expected JSON object" }))).into_response();
    };
    let Some(model_uid) = obj.get("model").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) else {
        return (StatusCode::BAD_REQUEST, Json(json!({ "detail": "Missing required field `model`" }))).into_response();
    };
    if let Err(resp) = check_model_access(principal.as_ref(), model_uid, Some("embedding")) {
        return resp;
    }
    let Some(input) = obj.get("input") else {
        return (StatusCode::BAD_REQUEST, Json(json!({ "detail": "Missing required field `input`" }))).into_response();
    };
    let encoding_format = obj.get("encoding_format").and_then(|v| v.as_str());
    let mut kwargs = serde_json::Map::new();
    for (k, v) in obj {
        if !matches!(k.as_str(), "model" | "input" | "user" | "encoding_format") {
            kwargs.insert(k.clone(), v.clone());
        }
    }

    let (session, _) = match state.supervisor.pick_session(model_uid, Some("embedding")) {
        Ok(s) => s,
        Err(e) => return supervisor_error_to_response(e),
    };
    let params = json!({
        "model": model_uid,
        "input": input,
        "encoding_format": encoding_format,
        "kwargs": Value::Object(kwargs),
    });
    match session.invoke_unary("embeddings", params, EMBED_TIMEOUT).await {
        Ok(res) => Json(res).into_response(),
        Err(e) => supervisor_error_to_response(e.into()),
    }
}

pub async fn convert_ids_to_tokens(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    let principal = match require_auth(
        &state,
        "POST",
        "/v1/convert_ids_to_tokens",
        &headers,
        peer.0,
        &["models:read"],
    ) {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    let Some(obj) = body.as_object() else {
        return (StatusCode::BAD_REQUEST, Json(json!({ "detail": "Expected JSON object" }))).into_response();
    };
    let Some(model_uid) = obj.get("model").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) else {
        return (StatusCode::BAD_REQUEST, Json(json!({ "detail": "Missing required field `model`" }))).into_response();
    };
    if let Err(resp) = check_model_access(principal.as_ref(), model_uid, Some("embedding")) {
        return resp;
    }
    let Some(input) = obj.get("input") else {
        return (StatusCode::BAD_REQUEST, Json(json!({ "detail": "Missing required field `input`" }))).into_response();
    };
    let mut kwargs = serde_json::Map::new();
    for (k, v) in obj {
        if !matches!(k.as_str(), "model" | "input" | "user") {
            kwargs.insert(k.clone(), v.clone());
        }
    }

    let (session, _) = match state.supervisor.pick_session(model_uid, Some("embedding")) {
        Ok(s) => s,
        Err(e) => return supervisor_error_to_response(e),
    };
    let params = json!({
        "model": model_uid,
        "input": input,
        "kwargs": Value::Object(kwargs),
    });
    match session
        .invoke_unary("convert_ids_to_tokens", params, EMBED_TIMEOUT)
        .await
    {
        Ok(res) => Json(res).into_response(),
        Err(e) => supervisor_error_to_response(e.into()),
    }
}

pub async fn rerank(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    let principal = match require_auth(&state, "POST", "/v1/rerank", &headers, peer.0, &["models:read"]) {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    let Some(obj) = body.as_object() else {
        return (StatusCode::BAD_REQUEST, Json(json!({ "detail": "Expected JSON object" }))).into_response();
    };
    let Some(model_uid) = obj.get("model").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) else {
        return (StatusCode::BAD_REQUEST, Json(json!({ "detail": "Missing required field `model`" }))).into_response();
    };
    if let Err(resp) = check_model_access(principal.as_ref(), model_uid, Some("rerank")) {
        return resp;
    }
    let Some(query) = obj.get("query") else {
        return (StatusCode::BAD_REQUEST, Json(json!({ "detail": "Missing required field `query`" }))).into_response();
    };
    let Some(documents) = obj.get("documents").and_then(|v| v.as_array()) else {
        return (StatusCode::BAD_REQUEST, Json(json!({ "detail": "Missing required list `documents`" }))).into_response();
    };

    let kw = match obj.get("kwargs") {
        Some(Value::String(s)) if !s.trim().is_empty() => match serde_json::from_str::<Value>(s) {
            Ok(Value::Object(map)) => Value::Object(map),
            _ => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({ "detail": "Invalid `kwargs` JSON object" })),
                )
                    .into_response();
            }
        },
        Some(Value::Object(map)) => Value::Object(map.clone()),
        _ => json!({}),
    };

    let (session, _) = match state.supervisor.pick_session(model_uid, Some("rerank")) {
        Ok(s) => s,
        Err(e) => return supervisor_error_to_response(e),
    };
    let params = json!({
        "model": model_uid,
        "query": query,
        "documents": documents,
        "top_n": obj.get("top_n"),
        "return_documents": obj.get("return_documents").and_then(|v| v.as_bool()).unwrap_or(false),
        "return_len": obj.get("return_len").and_then(|v| v.as_bool()).unwrap_or(false),
        "max_chunks_per_doc": obj.get("max_chunks_per_doc"),
        "kwargs": kw,
    });
    match session.invoke_unary("rerank", params, EMBED_TIMEOUT).await {
        Ok(res) => Json(res).into_response(),
        Err(e) => supervisor_error_to_response(e.into()),
    }
}
