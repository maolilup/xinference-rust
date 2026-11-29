use std::cell::RefCell;
use std::time::Instant;

use axum::extract::{MatchedPath, Request, State};
use axum::http::StatusCode;
use axum::middleware::Next;
use axum::response::Response;

use crate::app_state::SharedState;
use crate::metrics_registry::{ApiKeyModelLabels, ApiKeyRequestLabels};

struct ModelAccess {
    model_id: String,
    model_type: String,
    user: String,
    api_key_name: String,
    denied: bool,
}

tokio::task_local! {
    static MODEL_ACCESS: RefCell<Option<ModelAccess>>;
}

pub(crate) fn note_model_access(
    model_id: &str,
    model_type: Option<&str>,
    user: &str,
    api_key_name: &str,
    allowed: bool,
) {
    let _ = MODEL_ACCESS.try_with(|slot| {
        let mut slot = slot.borrow_mut();
        // Upstream keeps the last checked model and preserves any explicit denial.
        let denied = !allowed || slot.as_ref().is_some_and(|access| access.denied);
        slot.replace(ModelAccess {
            model_id: model_id.to_owned(),
            model_type: model_type.unwrap_or_default().to_owned(),
            user: user.to_owned(),
            api_key_name: api_key_name.to_owned(),
            denied,
        });
    });
}

pub(crate) async fn record_api_key_metrics(
    State(state): State<SharedState>,
    request: Request,
    next: Next,
) -> Response {
    // The upstream Anthropic model metadata handlers and WebSocket upgrade have no HTTP model audit.
    if matches!(
        request.extensions().get::<MatchedPath>().map(MatchedPath::as_str),
        Some("/anthropic/v1/models" | "/anthropic/v1/models/:model_id" | "/v1/models/:model_uid/realtime")
    ) {
        return next.run(request).await;
    }

    let started = Instant::now();
    MODEL_ACCESS
        .scope(RefCell::new(None), async move {
            let response = next.run(request).await;
            let elapsed_secs = started.elapsed().as_secs_f64();
            let access = MODEL_ACCESS.with(RefCell::take);
            if let Some(access) = access.filter(|access| !access.model_id.is_empty()) {
                let code = response.status();
                let status = match code {
                    _ if access.denied => "denied",
                    _ if code.as_u16() < 400 => "success",
                    StatusCode::NOT_FOUND => "model_not_found",
                    _ => "error",
                };
                let model_name = state
                    .supervisor
                    .describe_model(&access.model_id)
                    .ok()
                    .and_then(|model| model.get("model_name")?.as_str().map(str::to_owned))
                    .unwrap_or_default();
                state.metrics.record_api_key_request(
                    ApiKeyRequestLabels {
                        model: ApiKeyModelLabels {
                            model_id: access.model_id,
                            model_name,
                            model_type: access.model_type,
                        },
                        user: access.user,
                        api_key_name: access.api_key_name,
                        status,
                    },
                    elapsed_secs,
                );
            }
            response
        })
        .await
}
