use std::time::Duration;

use axum::extract::{Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::app_state::SharedState;
use crate::auth_guard::{check_model_access, require_auth, MaybePeerAddr};
use crate::routes::model_lifecycle_routes::supervisor_error_to_response;

const SDAPI_TIMEOUT: Duration = Duration::from_secs(300);

/// Exact `v4.2.0` `SAMPLING_METHODS` (`xinference/model/image/stable_diffusion/core.py#L54`).
const SAMPLING_METHODS: &[&str] = &[
    "default",
    "DPM++ 2M",
    "DPM++ 2M Karras",
    "DPM++ 2M SDE",
    "DPM++ 2M SDE Karras",
    "DPM++ SDE",
    "DPM++ SDE Karras",
    "DPM2",
    "DPM2 Karras",
    "DPM2 a",
    "DPM2 a Karras",
    "Euler",
    "Euler a",
    "Heun",
    "LMS",
    "LMS Karras",
];

const LATENT_AND_CLASSIC_UPSCALERS: &[&str] = &[
    "Latent",
    "Latent (antialiased)",
    "Latent (bicubic)",
    "Latent (bicubic antialiased)",
    "Latent (nearest)",
    "Latent (nearest-exact)",
    "Lanczos",
    "Nearest",
];

fn parse_sdapi_kwargs(
    obj: &serde_json::Map<String, Value>,
) -> Result<serde_json::Map<String, Value>, String> {
    let mut merged = obj.clone();
    if let Some(raw_kw) = merged.remove("kwargs") {
        match raw_kw {
            Value::String(s) if !s.trim().is_empty() => match serde_json::from_str::<Value>(&s) {
                Ok(Value::Object(extra)) => {
                    for (k, v) in extra {
                        merged.insert(k, v);
                    }
                }
                _ => return Err("Invalid `kwargs`: expected JSON object".to_string()),
            },
            Value::Object(extra) => {
                for (k, v) in extra {
                    merged.insert(k, v);
                }
            }
            _ => {}
        }
    }
    Ok(merged)
}

fn find_running_sd_models(
    state: &SharedState,
    principal: Option<&xf_store::AuthenticatedPrincipal>,
) -> Vec<String> {
    let running = state.supervisor.list_models();
    let mut out = Vec::new();
    for (uid, info) in running {
        if info.get("model_type").and_then(Value::as_str) != Some("image") {
            continue;
        }
        let has_cn = info
            .get("controlnet")
            .map(|v| !v.is_null() && v.as_bool() != Some(false))
            .unwrap_or(false);
        let model_base = info.get("model_base").and_then(Value::as_str).unwrap_or("");
        let is_sd_base = matches!(model_base, "SD 1.5" | "SD 2.0" | "SD 2.1" | "SDXL");
        let is_mock = info.get("adapter_mode").and_then(Value::as_str) == Some("mock");
        if !has_cn && !is_sd_base && !is_mock {
            continue;
        }
        if check_model_access(principal, &uid, Some("image")).is_ok() {
            out.push(uid);
        }
    }
    out
}

fn sdapi_lora_specs(state: &SharedState) -> Vec<Value> {
    state
        .registry
        .list_model_registrations("image", true)
        .unwrap_or_default()
        .into_iter()
        .filter(|spec| spec.get("model_family").and_then(Value::as_str) == Some("lora"))
        .collect()
}

/// `POST /sdapi/v1/options` (`models:read`).
pub async fn sdapi_options(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    let principal =
        match require_auth(&state, "POST", "/sdapi/v1/options", &headers, peer.0, &["models:read"])
        {
            Ok(p) => p,
            Err(resp) => return resp,
        };
    let model_uid = body
        .get("sd_model_checkpoint")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty());
    let Some(model_uid) = model_uid else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "detail": "Unknown model" })),
        )
            .into_response();
    };
    if let Err(resp) = check_model_access(principal.as_ref(), model_uid, Some("image")) {
        return resp;
    }
    match state.supervisor.pick_session_or_wake(model_uid, Some("image")).await {
        Ok(_) => StatusCode::OK.into_response(),
        Err(e) => supervisor_error_to_response(e),
    }
}

/// `GET /sdapi/v1/sd-models` (`models:read`).
pub async fn sdapi_sd_models(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
) -> Response {
    let principal =
        match require_auth(&state, "GET", "/sdapi/v1/sd-models", &headers, peer.0, &["models:read"])
        {
            Ok(p) => p,
            Err(resp) => return resp,
        };
    let running = state.supervisor.list_models();
    let mut sd_models = Vec::new();
    for (uid, info) in running {
        if info.get("model_type").and_then(Value::as_str) != Some("image") {
            continue;
        }
        if check_model_access(principal.as_ref(), &uid, Some("image")).is_err() {
            continue;
        }
        sd_models.push(json!({ "model_name": uid, "config": Value::Null }));
    }
    Json(sd_models).into_response()
}

/// `GET /sdapi/v1/samplers` (`models:read`).
pub async fn sdapi_samplers(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
) -> Response {
    if let Err(resp) =
        require_auth(&state, "GET", "/sdapi/v1/samplers", &headers, peer.0, &["models:read"])
    {
        return resp;
    }
    let samplers: Vec<Value> = SAMPLING_METHODS
        .iter()
        .map(|name| json!({ "name": name, "alias": [], "options": {} }))
        .collect();
    Json(samplers).into_response()
}

/// `GET /sdapi/v1/upscalers` (`models:read`).
pub async fn sdapi_upscalers(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
) -> Response {
    if let Err(resp) =
        require_auth(&state, "GET", "/sdapi/v1/upscalers", &headers, peer.0, &["models:read"])
    {
        return resp;
    }
    let mut upscalers = vec![
        json!({ "name": "None", "model_name": Value::Null, "model_path": Value::Null, "model_url": Value::Null, "scale": 4 }),
        json!({ "name": "R-ESRGAN 4x+", "model_name": Value::Null, "model_path": Value::Null, "model_url": Value::Null, "scale": 4 }),
        json!({ "name": "R-ESRGAN 4x+ Anime6B", "model_name": Value::Null, "model_path": Value::Null, "model_url": Value::Null, "scale": 4 }),
    ];
    for name in LATENT_AND_CLASSIC_UPSCALERS {
        upscalers.push(json!({
            "name": name,
            "model_name": Value::Null,
            "model_path": Value::Null,
            "model_url": Value::Null,
            "scale": 1,
        }));
    }
    Json(upscalers).into_response()
}

/// `GET /sdapi/v1/loras` (`models:read`).
pub async fn sdapi_loras(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
) -> Response {
    if let Err(resp) =
        require_auth(&state, "GET", "/sdapi/v1/loras", &headers, peer.0, &["models:read"])
    {
        return resp;
    }
    let mut loras = Vec::new();
    for spec in sdapi_lora_specs(&state) {
        let Some(name) = spec.get("model_name").and_then(Value::as_str) else {
            continue;
        };
        let metadata = spec.get("metadata").cloned().unwrap_or_else(|| json!({}));
        let alias = metadata
            .get("ss_output_name")
            .and_then(Value::as_str)
            .unwrap_or(name);
        loras.push(json!({
            "name": name,
            "alias": alias,
            "path": Value::Null,
            "metadata": metadata,
        }));
    }
    Json(loras).into_response()
}

#[derive(Debug, Deserialize)]
pub struct SdapiProgressQuery {
    pub request_id: Option<String>,
}

/// `GET /sdapi/v1/progress` (`models:read`).
pub async fn sdapi_progress(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    Query(q): Query<SdapiProgressQuery>,
) -> Response {
    if let Err(resp) =
        require_auth(&state, "GET", "/sdapi/v1/progress", &headers, peer.0, &["models:read"])
    {
        return resp;
    }
    let Some(req_id) = q.request_id else {
        return (
            StatusCode::UNPROCESSABLE_ENTITY,
            Json(json!({ "detail": "request_id query parameter is required" })),
        )
            .into_response();
    };
    match state.supervisor.get_sdapi_progress(&req_id) {
        Some(progress) => Json(json!({ "progress": progress })).into_response(),
        None => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "detail": format!("'{req_id}'") })),
        )
            .into_response(),
    }
}

/// `POST /sdapi/v1/interrupt` (`models:read`).
pub async fn sdapi_interrupt(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    let principal = match require_auth(
        &state,
        "POST",
        "/sdapi/v1/interrupt",
        &headers,
        peer.0,
        &["models:read"],
    ) {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    let Some(model_uid) = body
        .get("model")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    else {
        return (
            StatusCode::UNPROCESSABLE_ENTITY,
            Json(json!({ "detail": "Missing required field `model`" })),
        )
            .into_response();
    };
    let Some(request_id) = body.get("request_id").and_then(Value::as_str) else {
        return (
            StatusCode::UNPROCESSABLE_ENTITY,
            Json(json!({ "detail": "Missing required field `request_id`" })),
        )
            .into_response();
    };
    if let Err(resp) = check_model_access(principal.as_ref(), model_uid, Some("image")) {
        return resp;
    }
    match state
        .supervisor
        .interrupt_sdapi_generation(model_uid, request_id)
        .await
    {
        Ok(status) => Json(json!({ "status": status })).into_response(),
        Err(e) => supervisor_error_to_response(e),
    }
}

async fn handle_sdapi_gen(
    state: SharedState,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    path: &str,
    ipc_method: &str,
    body: Value,
) -> Response {
    let principal = match require_auth(&state, "POST", path, &headers, peer.0, &["models:read"]) {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    let Some(obj) = body.as_object() else {
        return (
            StatusCode::UNPROCESSABLE_ENTITY,
            Json(json!({ "detail": "Expected JSON object" })),
        )
            .into_response();
    };
    let model_uid = obj
        .get("model")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .or_else(|| {
            obj.get("override_settings")
                .and_then(|o| o.get("sd_model_checkpoint"))
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
        });
    let Some(model_uid) = model_uid else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "detail": "Missing required `model` or `override_settings.sd_model_checkpoint`" })),
        )
            .into_response();
    };
    if let Err(resp) = check_model_access(principal.as_ref(), model_uid, Some("image")) {
        return resp;
    }
    let mut params = match parse_sdapi_kwargs(obj) {
        Ok(p) => p,
        Err(e) => return (StatusCode::BAD_REQUEST, Json(json!({ "detail": e }))).into_response(),
    };
    let request_id = params
        .get("request_id")
        .and_then(Value::as_str)
        .map(str::to_owned);
    let forwards_lora = params
        .get("prompt")
        .and_then(Value::as_str)
        .is_some_and(|prompt| prompt.contains("<lora:"));
    params.remove("_sdapi_lora_specs");
    if forwards_lora {
        params.insert(
            "_sdapi_lora_specs".to_string(),
            json!(sdapi_lora_specs(&state)),
        );
    }
    match state
        .supervisor
        .invoke_sdapi_generation(
            model_uid,
            request_id.as_deref(),
            ipc_method,
            Value::Object(params),
            SDAPI_TIMEOUT,
        )
        .await
    {
        Ok(res) => Json(res).into_response(),
        Err(xf_runtime::SupervisorError::Runtime(xf_runtime::RuntimeError::RemoteError {
            code,
            ..
        })) if matches!(
            code.as_str(),
            "cancelled" | "already_cancelled" | "duplicate_or_late_request"
        ) =>
        {
            let id = request_id.as_deref().unwrap_or("None");
            (
                StatusCode::CONFLICT,
                Json(json!({ "detail": format!("The request has been cancelled: {id}") })),
            )
                .into_response()
        }
        Err(e) => supervisor_error_to_response(e),
    }
}

/// `POST /sdapi/v1/txt2img` (`models:read`).
pub async fn sdapi_txt2img(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    handle_sdapi_gen(state, peer, headers, "/sdapi/v1/txt2img", "sdapi_txt2img", body).await
}

/// `POST /sdapi/v1/img2img` (`models:read`).
pub async fn sdapi_img2img(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    handle_sdapi_gen(state, peer, headers, "/sdapi/v1/img2img", "sdapi_img2img", body).await
}

/// `GET /controlnet/model_list` (`models:read`).
pub async fn controlnet_model_list(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
) -> Response {
    let principal = match require_auth(
        &state,
        "GET",
        "/controlnet/model_list",
        &headers,
        peer.0,
        &["models:read"],
    ) {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    let sd_models = find_running_sd_models(&state, principal.as_ref());
    if sd_models.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "detail": "No running sd models" })),
        )
            .into_response();
    }
    let mut combined: Vec<Value> = Vec::new();
    for uid in sd_models {
        if let Ok((session, _, _activity)) =
            state.supervisor.pick_session_or_wake(&uid, Some("image")).await
        {
            if let Ok(res) = session
                .invoke_unary("controlnet_model_list", json!({}), SDAPI_TIMEOUT)
                .await
            {
                if let Some(arr) = res.get("model_list").and_then(Value::as_array) {
                    combined.extend(arr.iter().cloned());
                }
            }
        }
    }
    Json(json!({ "model_list": combined })).into_response()
}

async fn invoke_first_sd_controlnet(
    state: SharedState,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    method: &str,
    path: &str,
    ipc_method: &str,
    params: Value,
) -> Response {
    let principal = match require_auth(&state, method, path, &headers, peer.0, &["models:read"]) {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    let sd_models = find_running_sd_models(&state, principal.as_ref());
    let Some(first_uid) = sd_models.first() else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "detail": "No running sd models" })),
        )
            .into_response();
    };
    let (session, _, _activity) =
        match state.supervisor.pick_session_or_wake(first_uid, Some("image")).await {
            Ok(s) => s,
            Err(e) => return supervisor_error_to_response(e),
        };
    match session.invoke_unary(ipc_method, params, SDAPI_TIMEOUT).await {
        Ok(res) => Json(res).into_response(),
        Err(e) => supervisor_error_to_response(e.into()),
    }
}

/// `GET /controlnet/module_list` (`models:read`).
pub async fn controlnet_module_list(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
) -> Response {
    invoke_first_sd_controlnet(
        state,
        peer,
        headers,
        "GET",
        "/controlnet/module_list",
        "controlnet_module_list",
        json!({}),
    )
    .await
}

/// `GET /controlnet/control_types` (`models:read`).
pub async fn controlnet_control_types(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
) -> Response {
    invoke_first_sd_controlnet(
        state,
        peer,
        headers,
        "GET",
        "/controlnet/control_types",
        "controlnet_control_types",
        json!({}),
    )
    .await
}

/// `POST /controlnet/detect` (`models:read`).
pub async fn controlnet_detect(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    let Some(mut obj) = body.as_object().cloned() else {
        return (
            StatusCode::UNPROCESSABLE_ENTITY,
            Json(json!({ "detail": "Expected JSON object" })),
        )
            .into_response();
    };
    let has_no_input_images = match obj.get("controlnet_input_images") {
        None | Some(Value::Null) => true,
        Some(Value::Array(images)) => images.is_empty(),
        _ => false,
    };
    if has_no_input_images {
        if let Some(imgs) = obj.get("controlnet_images").cloned() {
            obj.insert("controlnet_input_images".to_string(), imgs);
        }
    }
    obj.remove("controlnet_images");
    invoke_first_sd_controlnet(
        state,
        peer,
        headers,
        "POST",
        "/controlnet/detect",
        "controlnet_detect",
        Value::Object(obj),
    )
    .await
}
