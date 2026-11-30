use std::convert::Infallible;
use std::net::SocketAddr;

use axum::async_trait;
use axum::extract::{ConnectInfo, FromRequestParts};
use axum::http::request::Parts;
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::json;
use xf_store::{
    AuthError, AuthRequestContext, AuthenticatedPrincipal, AuthenticationAudit, ERROR_CODE_IP_BANNED,
    ERROR_CODE_KEY_BANNED,
};

use crate::api_key_metrics_middleware;
use crate::app_state::SharedState;
use crate::audit_middleware;

/// Optional peer socket address extractor.
/// Returns `Some(addr)` when served via `into_make_service_with_connect_info::<SocketAddr>()`,
/// and `None` inside unit tests using `tower::ServiceExt::oneshot`.
#[derive(Debug, Clone, Copy)]
pub struct MaybePeerAddr(pub Option<SocketAddr>);

#[async_trait]
impl<S> FromRequestParts<S> for MaybePeerAddr
where
    S: Send + Sync,
{
    type Rejection = Infallible;

    async fn from_request_parts(parts: &mut Parts, _state: &S) -> Result<Self, Self::Rejection> {
        let addr = parts
            .extensions
            .get::<ConnectInfo<SocketAddr>>()
            .map(|ci| ci.0);
        Ok(Self(addr))
    }
}

pub fn auth_error_to_response(err: AuthError, required_scopes: &[&str]) -> Response {
    match err {
        AuthError::IpBanned { retry_after } => {
            let mut resp = (
                StatusCode::TOO_MANY_REQUESTS,
                Json(json!({ "detail": "Too many failed attempts. IP temporarily banned." })),
            )
                .into_response();
            resp.headers_mut().insert(
                "X-Xinference-Error-Code",
                HeaderValue::from_static(ERROR_CODE_IP_BANNED),
            );
            if let Ok(hv) = HeaderValue::from_str(&retry_after.max(1).to_string()) {
                resp.headers_mut().insert(header::RETRY_AFTER, hv);
            }
            resp
        }
        AuthError::KeyBanned { retry_after } => {
            let mut resp = (
                StatusCode::TOO_MANY_REQUESTS,
                Json(json!({ "detail": "Too many failed attempts for this key." })),
            )
                .into_response();
            resp.headers_mut().insert(
                "X-Xinference-Error-Code",
                HeaderValue::from_static(ERROR_CODE_KEY_BANNED),
            );
            if let Ok(hv) = HeaderValue::from_str(&retry_after.max(1).to_string()) {
                resp.headers_mut().insert(header::RETRY_AFTER, hv);
            }
            resp
        }
        AuthError::Unauthorized(msg) => {
            with_www_authenticate(StatusCode::UNAUTHORIZED, msg, required_scopes)
        }
        AuthError::Forbidden(msg) => {
            with_www_authenticate(StatusCode::FORBIDDEN, msg, required_scopes)
        }
        AuthError::BadRequest(msg) => {
            (StatusCode::BAD_REQUEST, Json(json!({ "detail": msg }))).into_response()
        }
        AuthError::Conflict(msg) => {
            (StatusCode::CONFLICT, Json(json!({ "detail": msg }))).into_response()
        }
        AuthError::NotFound(msg) => {
            (StatusCode::NOT_FOUND, Json(json!({ "detail": msg }))).into_response()
        }
        AuthError::Internal(msg) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "detail": msg })),
        )
            .into_response(),
    }
}

fn with_www_authenticate(status: StatusCode, detail: String, required_scopes: &[&str]) -> Response {
    let mut resp = (status, Json(json!({ "detail": detail }))).into_response();
    let val = if required_scopes.is_empty() {
        "Bearer".to_string()
    } else {
        format!("Bearer scope=\"{}\"", required_scopes.join(" "))
    };
    if let Ok(hv) = HeaderValue::from_str(&val) {
        resp.headers_mut().insert(header::WWW_AUTHENTICATE, hv);
    }
    resp
}

pub fn extract_bearer_or_anthropic_key<'a>(
    headers: &'a HeaderMap,
    allow_x_api_key: bool,
) -> Option<&'a str> {
    if let Some(raw) = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
    {
        if let Some((scheme, tok)) = raw.split_once(' ') {
            if scheme.eq_ignore_ascii_case("bearer") {
                let t = tok.trim();
                if !t.is_empty() {
                    return Some(t);
                }
            }
        }
    }
    if allow_x_api_key {
        if let Some(tok) = headers.get("x-api-key").and_then(|v| v.to_str().ok()) {
            let t = tok.trim();
            if !t.is_empty() {
                return Some(t);
            }
        }
    }
    None
}

/// Resolve client IP matching `v4.2.0` `auth_service.py::_get_client_ip`.
pub fn resolve_client_ip(
    state: &SharedState,
    headers: &HeaderMap,
    peer_addr: Option<SocketAddr>,
) -> String {
    let peer_ip = peer_addr
        .map(|a| a.ip().to_string())
        .unwrap_or_else(|| "127.0.0.1".to_string());
    let trusted = &state.auth.config().trusted_proxies;
    if !trusted.is_empty() && trusted.contains(&peer_ip) {
        if let Some(xff) = headers.get("x-forwarded-for").and_then(|v| v.to_str().ok()) {
            if let Some(first) = xff.split(',').next().map(str::trim).filter(|s| !s.is_empty()) {
                return first.to_string();
            }
        }
        if let Some(real_ip) = headers.get("x-real-ip").and_then(|v| v.to_str().ok()) {
            let trimmed = real_ip.trim();
            if !trimmed.is_empty() {
                return trimmed.to_string();
            }
        }
    }
    peer_ip
}

pub fn require_auth(
    state: &SharedState,
    method: &str,
    path: &str,
    headers: &HeaderMap,
    peer_addr: Option<SocketAddr>,
    required_scopes: &[&str],
) -> Result<Option<AuthenticatedPrincipal>, Response> {
    if !state.auth.config().auth_enabled {
        return Ok(None);
    }
    let allow_x_api_key = matches!(
        path,
        "/v1/messages"
            | "/anthropic/v1/messages"
            | "/v1/messages/count_tokens"
            | "/anthropic/v1/messages/count_tokens"
    );
    let token = extract_bearer_or_anthropic_key(headers, allow_x_api_key);
    let client_ip = resolve_client_ip(state, headers, peer_addr);

    let context = AuthRequestContext {
        method,
        path,
        client_ip: &client_ip,
        bearer_token: token,
        required_scopes,
    };
    let result = if audit_middleware::is_capturing() {
        let mut audit = AuthenticationAudit::default();
        let result = state.auth.authenticate_with_audit(&context, &mut audit);
        audit_middleware::note_authentication(audit);
        result
    } else {
        state.auth.authenticate(&context)
    };
    result
        .map(Some)
        .map_err(|e| auth_error_to_response(e, required_scopes))
}

/// Enforce `v4.2.0` model permissions for API keys and benchmark credentials.
pub fn check_model_access(
    principal: Option<&AuthenticatedPrincipal>,
    model_uid: &str,
    model_type: Option<&str>,
) -> Result<(), Response> {
    if let Some(AuthenticatedPrincipal::Benchmark { model_uid: target, .. }) = principal {
        let allowed = target == model_uid && model_type.is_none_or(|kind| kind == "LLM");
        audit_middleware::note_model_access(model_uid, model_type, allowed);
        return if allowed {
            Ok(())
        } else {
            Err((
                StatusCode::FORBIDDEN,
                Json(json!({ "detail": format!("Benchmark credential does not have access to model: {model_uid}") })),
            )
                .into_response())
        };
    }
    let Some(AuthenticatedPrincipal::ApiKey { api_key, .. }) = principal else {
        audit_middleware::note_model_access(model_uid, model_type, true);
        return Ok(());
    };
    let allowed = api_key.model_permissions.iter().any(|p| match p.permission_type.as_str() {
        "all" => true,
        "model_type" => model_type.is_some() && p.permission_value.as_deref() == model_type,
        "model_id" => p.permission_value.as_deref() == Some(model_uid),
        _ => false,
    });
    api_key_metrics_middleware::note_model_access(model_uid, model_type, allowed);
    audit_middleware::note_model_access(model_uid, model_type, allowed);
    if allowed {
        Ok(())
    } else {
        Err((
            StatusCode::FORBIDDEN,
            Json(json!({ "detail": format!("API key does not have access to model: {model_uid}") })),
        )
            .into_response())
    }
}
