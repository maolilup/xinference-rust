use std::cell::RefCell;
use std::sync::OnceLock;
use std::time::Instant;

use axum::extract::{Request, State};
use axum::http::{HeaderMap, HeaderValue, Method, StatusCode};
use axum::middleware::Next;
use axum::response::Response;
use chrono::{SecondsFormat, Utc};
use serde::Serialize;
use xf_store::{AuditLog, AuthenticationAudit};

use crate::app_state::SharedState;
use crate::auth_guard::{resolve_client_ip, MaybePeerAddr};

const SKIPPED_PATHS: &[&str] = &[
    "/v1/audit/",
    "/v1/cluster/auth",
    "/v1/cluster/ui_config",
    "/status",
    "/v1/address",
    "/v1/internal/token-router/",
];
const INFERENCE_PATHS: &[&str] = &[
    "/v1/chat/",
    "/v1/completions",
    "/v1/responses",
    "/v1/embeddings",
    "/v1/rerank",
    "/v1/images/",
    "/v1/audio/",
    "/v1/video/",
    "/v1/worlds/",
    "/v1/sdapi/",
];
const REQUEST_ID_HEADER: &str = "x-request-id";
pub(crate) const MAX_REQUEST_ID_LEN: usize = 256;

#[derive(Default)]
struct RequestAudit {
    auth: AuthenticationAudit,
    model_id: String,
    model_type: String,
    model_denied: bool,
}

#[derive(Serialize)]
struct AuditEvent {
    #[serde(rename = "@timestamp")]
    timestamp: String,
    event_type: &'static str,
    category: &'static str,
    auth_type: &'static str,
    request_id: String,
    method: String,
    status_code: u16,
    user: String,
    api_key_name: String,
    api_key_prefix: String,
    model_id: String,
    model_name: String,
    model_type: String,
    endpoint: String,
    status: &'static str,
    latency_ms: f64,
    client_ip: String,
    node: &'static str,
    address: String,
}

tokio::task_local! {
    static AUDIT_CONTEXT: RefCell<RequestAudit>;
}

pub(crate) fn is_capturing() -> bool {
    AUDIT_CONTEXT.try_with(|_| ()).is_ok()
}

pub(crate) fn note_authentication(auth: AuthenticationAudit) {
    let _ = AUDIT_CONTEXT.try_with(|slot| slot.borrow_mut().auth = auth);
}

pub(crate) fn note_login(username: &str) {
    let _ = AUDIT_CONTEXT.try_with(|slot| {
        let mut ctx = slot.borrow_mut();
        ctx.auth.auth_type = "none";
        ctx.auth.user = username.to_owned();
    });
}

pub(crate) fn note_model_access(model_id: &str, model_type: Option<&str>, allowed: bool) {
    let _ = AUDIT_CONTEXT.try_with(|slot| {
        let mut ctx = slot.borrow_mut();
        ctx.model_id = model_id.to_owned();
        ctx.model_type = model_type.unwrap_or_default().to_owned();
        ctx.model_denied |= !allowed;
    });
}

pub(crate) fn observed_model() -> Option<(String, String)> {
    AUDIT_CONTEXT.try_with(|slot| {
        let ctx = slot.borrow();
        (ctx.model_id.clone(), ctx.model_type.to_ascii_lowercase())
    }).ok()
}

pub(crate) fn note_requested_model(model_id: Option<&str>) {
    if let Some(model_id) = model_id.filter(|id| !id.is_empty()) {
        let _ = AUDIT_CONTEXT.try_with(|slot| {
            slot.borrow_mut().model_id = model_id.to_owned();
        });
    }
}

pub(crate) fn is_valid_request_id(value: &str) -> bool {
    !value.is_empty()
        && value.chars().count() <= MAX_REQUEST_ID_LEN
        && !value.chars().any(|ch| ch < ' ' || ch == '\u{7f}')
}

pub(crate) fn correlation_id(headers: &HeaderMap) -> String {
    if let Some(id) = headers
        .get("request-id")
        .filter(|value| !value.is_empty())
        .or_else(|| headers.get(REQUEST_ID_HEADER))
        .and_then(|value| value.to_str().ok())
        .filter(|id| is_valid_request_id(id))
    {
        return id.to_owned();
    }
    let mut random = rand::random::<[u8; 16]>();
    random[6] = (random[6] & 0x0f) | 0x40;
    random[8] = (random[8] & 0x3f) | 0x80;
    let hexadecimal = hex::encode(random);
    format!(
        "{}-{}-{}-{}-{}",
        &hexadecimal[..8],
        &hexadecimal[8..12],
        &hexadecimal[12..16],
        &hexadecimal[16..20],
        &hexadecimal[20..]
    )
}

fn add_request_id(response: &mut Response, id: &str) {
    response
        .headers_mut()
        .entry(REQUEST_ID_HEADER)
        .or_insert_with(|| HeaderValue::from_str(id).expect("validated HTTP request ID"));
}

fn category(endpoint: &str, audit: &RequestAudit) -> &'static str {
    if INFERENCE_PATHS
        .iter()
        .any(|prefix| endpoint.starts_with(prefix))
        || (audit.auth.auth_type == "api_key"
            && !audit.model_id.is_empty()
            && (endpoint.starts_with("/v1/messages")
                || endpoint.starts_with("/anthropic/v1/messages")))
    {
        "inference"
    } else if endpoint.starts_with("/token") || endpoint.starts_with("/v1/auth/") {
        "auth"
    } else {
        "admin"
    }
}

pub(crate) async fn record_audit(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    mut request: Request,
    next: Next,
) -> Response {
    let request_id = correlation_id(request.headers());
    // Share the generated correlation ID with handlers that send it to model workers.
    request.headers_mut().insert(
        "request-id",
        HeaderValue::from_str(&request_id).expect("validated HTTP request ID"),
    );
    let endpoint = request.uri().path().to_owned();
    if !state.auth.config().auth_enabled
        || SKIPPED_PATHS.iter().any(|path| endpoint.starts_with(path))
    {
        let mut response =
            xf_runtime::with_inference_request_id(&request_id, next.run(request)).await;
        add_request_id(&mut response, &request_id);
        return response;
    }

    let method = request.method().clone();
    let client_ip = resolve_client_ip(&state, request.headers(), peer.0);
    let started = Instant::now();
    let (mut response, audit) = AUDIT_CONTEXT
        .scope(RefCell::new(RequestAudit::default()), async {
            let response =
                xf_runtime::with_inference_request_id(&request_id, next.run(request)).await;
            (response, AUDIT_CONTEXT.with(RefCell::take))
        })
        .await;
    add_request_id(&mut response, &request_id);
    let code = response.status();
    if method == Method::GET
        && matches!(endpoint.as_str(), "/metrics" | "/v1/auth/me")
        && code.as_u16() < 400
    {
        return response;
    }

    let category = category(&endpoint, &audit);
    let status = if !audit.auth.status.is_empty() {
        audit.auth.status
    } else if audit.model_denied && code == StatusCode::FORBIDDEN {
        "denied"
    } else if code.as_u16() < 400 {
        "success"
    } else if !audit.model_id.is_empty() && code == StatusCode::NOT_FOUND {
        "model_not_found"
    } else if method == Method::POST && endpoint == "/token" {
        "login_failed"
    } else {
        "error"
    };
    let model = (!audit.model_id.is_empty())
        .then(|| state.supervisor.describe_model(&audit.model_id).ok())
        .flatten();
    let model_field = |field| {
        model
            .as_ref()
            .and_then(|model| model[field].as_str())
            .unwrap_or_default()
            .to_owned()
    };
    let model_type = if audit.model_type.is_empty() {
        model_field("model_type")
    } else {
        audit.model_type
    };
    static HOSTNAME: OnceLock<String> = OnceLock::new();
    let event = AuditEvent {
        timestamp: Utc::now().to_rfc3339_opts(SecondsFormat::Millis, true),
        event_type: "api_call",
        category,
        auth_type: audit.auth.auth_type,
        request_id,
        method: method.to_string(),
        status_code: code.as_u16(),
        user: audit.auth.user,
        api_key_name: audit.auth.api_key_name,
        api_key_prefix: audit.auth.api_key_prefix,
        model_id: audit.model_id,
        model_name: model_field("model_name"),
        model_type,
        endpoint,
        status,
        latency_ms: (started.elapsed().as_secs_f64() * 10_000.0).round() / 10.0,
        client_ip,
        node: HOSTNAME.get_or_init(|| sysinfo::System::host_name().unwrap_or_default()),
        address: state.bind_addr.clone(),
    };
    let log = AuditLog::new(&state.paths.log_dir, state.paths.audit_log_config);
    match tokio::task::spawn_blocking(move || log.append(&event)).await {
        Ok(Ok(())) => {}
        Ok(Err(error)) => tracing::warn!(%error, "could not append audit event"),
        Err(error) => tracing::warn!(%error, "audit event writer failed"),
    }
    response
}
