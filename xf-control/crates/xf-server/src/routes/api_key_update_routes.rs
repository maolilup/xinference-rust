use axum::extract::{Path, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::{Deserialize, Deserializer};
use serde_json::{json, Value};
use xf_store::{ApiKeyUpdatePatch, ModelPermission};

use crate::app_state::SharedState;
use crate::auth_guard::{auth_error_to_response, require_auth, MaybePeerAddr};

#[derive(Deserialize)]
#[serde(untagged)]
enum EnabledValue {
    Bool(bool),
    Integer(i64),
}

impl EnabledValue {
    fn into_bool(self) -> bool {
        match self {
            Self::Bool(value) => value,
            Self::Integer(value) => value != 0,
        }
    }
}

// Serde's default Option behavior conflates an absent field with JSON null.
// For a provided field, deserialize T itself so nullable fields can be cleared.
fn present<'de, D: Deserializer<'de>, T: Deserialize<'de>>(
    deserializer: D,
) -> Result<Option<T>, D::Error> {
    T::deserialize(deserializer).map(Some)
}

#[derive(Deserialize)]
struct ApiKeyUpdateBody {
    #[serde(default, deserialize_with = "present")]
    name: Option<String>,
    #[serde(default, deserialize_with = "present")]
    description: Option<Option<String>>,
    #[serde(default, deserialize_with = "present")]
    enabled: Option<EnabledValue>,
    #[serde(default, deserialize_with = "present")]
    expires_at: Option<Option<String>>,
    #[serde(default, deserialize_with = "present")]
    rate_limit_max_failures: Option<Option<i64>>,
    #[serde(default, deserialize_with = "present")]
    rate_limit_window_seconds: Option<Option<i64>>,
    #[serde(default, deserialize_with = "present")]
    rate_limit_ban_seconds: Option<Option<i64>>,
    #[serde(default, deserialize_with = "present")]
    model_permissions: Option<Vec<ModelPermission>>,
}

pub async fn update_api_key(
    State(state): State<SharedState>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    Path(key_id): Path<i64>,
    Json(body): Json<Value>,
) -> Response {
    let path = format!("/v1/admin/keys/{key_id}");
    if let Err(response) = require_auth(&state, "PUT", &path, &headers, peer.0, &["keys:manage"]) {
        return response;
    }
    if !body.is_object() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "detail": "Request body must be a JSON object" })),
        )
            .into_response();
    }
    let update: ApiKeyUpdateBody = match serde_json::from_value(body) {
        Ok(update) => update,
        Err(error) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({ "detail": format!("Invalid API key update: {error}") })),
            )
                .into_response();
        }
    };
    let patch = ApiKeyUpdatePatch {
        name: update.name,
        description: update.description,
        enabled: update.enabled.map(EnabledValue::into_bool),
        expires_at: update.expires_at,
        rate_limit_max_failures: update.rate_limit_max_failures,
        rate_limit_window_seconds: update.rate_limit_window_seconds,
        rate_limit_ban_seconds: update.rate_limit_ban_seconds,
    };
    match state.auth.update_api_key(key_id, &patch, update.model_permissions.as_deref()) {
        Ok(true) => Json(json!({ "ok": true })).into_response(),
        Ok(false) => (
            StatusCode::NOT_FOUND,
            Json(json!({ "detail": "API key not found" })),
        )
            .into_response(),
        Err(error) => auth_error_to_response(error, &[]),
    }
}
