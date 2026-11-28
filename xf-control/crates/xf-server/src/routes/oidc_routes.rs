use axum::extract::{Query, State};
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use serde::Deserialize;

use crate::app_state::SharedState;

/// `GET /api/oidc/authorize` (public browser redirect endpoint).
pub async fn oidc_authorize(State(state): State<SharedState>) -> Response {
    match state.oidc.build_authorize_redirect().await {
        Ok(url) => (StatusCode::FOUND, [(header::LOCATION, url)]).into_response(),
        Err(e) => e.into_response(),
    }
}

#[derive(Debug, Deserialize)]
pub struct OidcCallbackQuery {
    pub code: Option<String>,
    pub state: Option<String>,
    pub error: Option<String>,
}

/// `GET /api/oidc/callback` (public browser callback exchanging code & minting local JWT).
pub async fn oidc_callback(
    State(state): State<SharedState>,
    Query(q): Query<OidcCallbackQuery>,
) -> Response {
    match state
        .oidc
        .handle_callback(
            &state.auth,
            q.code.as_deref(),
            q.state.as_deref(),
            q.error.as_deref(),
        )
        .await
    {
        Ok(html) => html.into_response(),
        Err(e) => e.into_response(),
    }
}
