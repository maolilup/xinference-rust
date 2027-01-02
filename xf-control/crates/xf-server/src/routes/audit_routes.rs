use std::collections::{BTreeSet, HashMap};
use std::io;
use std::sync::Arc;

use axum::extract::rejection::QueryRejection;
use axum::extract::{Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::{Extension, Json, Router};
use chrono::{DateTime, TimeDelta, Utc};
use serde_json::json;
use unicase::UniCase;
use xf_store::AuditLog;

use crate::app_state::SharedState;
use crate::audit_middleware::is_valid_request_id;
use crate::auth_guard::{require_auth, MaybePeerAddr};

mod indexed;
mod page;
use crate::elasticsearch::EsLogClient;

use page::AuditPage;

const SEARCH_PATH: &str = "/v1/audit/search";
const FILTER_OPTIONS_PATH: &str = "/v1/audit/filter-options";
const TEXT_FIELDS: [&str; 5] = [
    "user",
    "api_key_name",
    "model_id",
    "model_name",
    "client_ip",
];
const ENUM_FIELDS: [&str; 4] = ["model_type", "category", "auth_type", "status"];
const FILTER_OPTION_LIMIT: usize = 500;
const DEFAULT_TIME_FROM: &str = "now-1h";
const DEFAULT_TIME_TO: &str = "now";
const DEFAULT_PAGE_SIZE: i64 = 50;
const LEGACY_REQUEST_ID_PREFIX: &str = "xinf-";

type RawQuery = Result<Query<HashMap<String, String>>, QueryRejection>;

pub(crate) fn router(state: &SharedState) -> Router<SharedState> {
    let log = Arc::new(AuditLog::new(
        &state.paths.log_dir,
        state.paths.audit_log_config,
    ));
    Router::new()
        .route(SEARCH_PATH, get(search))
        .route(FILTER_OPTIONS_PATH, get(filter_options))
        .layer(Extension(log))
}

async fn search(
    State(state): State<SharedState>,
    Extension(log): Extension<Arc<AuditLog>>,
    Extension(es): Extension<Arc<EsLogClient>>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    query: RawQuery,
) -> Response {
    if let Err(response) = require_auth(&state, "GET", SEARCH_PATH, &headers, peer.0, &["admin"]) {
        return response;
    }
    let query = match query {
        Ok(Query(query)) => query,
        Err(error) => return error.into_response(),
    };
    let request_id = match request_ids(query.get("request_id").map_or("", String::as_str)) {
        Some(ids) => ids,
        None => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({"detail": "Invalid request_id"})),
            )
                .into_response()
        }
    };
    let pagination = [("page_from", 0), ("size", DEFAULT_PAGE_SIZE)];
    let parsed = pagination.map(|(field, default)| {
        query
            .get(field)
            .map_or(Ok(default), |value| value.trim().parse::<i64>())
    });
    let [Ok(page_from), Ok(size)] = parsed else {
        let detail = parsed
            .iter()
            .zip(pagination)
            .filter_map(|(result, (field, _))| {
                result.is_err().then(|| json!({
                "type": "int_parsing",
                "loc": ["query", field],
                "msg": "Input should be a valid integer, unable to parse string as an integer",
                "input": query[field],
            }))
            })
            .collect::<Vec<_>>();
        return (
            StatusCode::UNPROCESSABLE_ENTITY,
            Json(json!({"detail": detail})),
        )
            .into_response();
    };

    if es.config().is_enabled() {
        return indexed::search(
            &es,
            &query,
            &request_id,
            page_from.max(0) as usize,
            size.clamp(1, 500) as usize,
        )
        .await;
    }
    let (hits, total) = read_audit(move || {
        let time = TimeRange::from_query(&query);
        let text = TEXT_FIELDS.map(|field| {
            query
                .get(field)
                .map(|value| value.to_lowercase())
                .unwrap_or_default()
        });
        let enums = ENUM_FIELDS.map(|field| {
            query
                .get(field)
                .into_iter()
                .flat_map(|value| value.split(','))
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .map(str::to_lowercase)
                .collect::<Vec<_>>()
        });
        let mut page = AuditPage::new(page_from, size);
        log.visit_in_time_range(time.from, time.to, |entry| {
            if TEXT_FIELDS.iter().zip(&text).all(|(&field, needle)| {
                needle.is_empty()
                    || entry[field]
                        .as_str()
                        .is_some_and(|stored| stored.to_lowercase().contains(needle))
            }) && ENUM_FIELDS.iter().zip(&enums).all(|(&field, choices)| {
                choices.is_empty()
                    || entry[field]
                        .as_str()
                        .is_some_and(|stored| choices.contains(&stored.to_lowercase()))
            }) && (request_id.is_empty()
                || entry["request_id"]
                    .as_str()
                    .is_some_and(|stored| request_id.iter().any(|candidate| candidate == stored)))
            {
                page.push(entry);
            }
        })?;
        Ok(page.finish())
    })
    .await
    .unwrap_or_default();
    Json(json!({"hits": hits, "total": total})).into_response()
}

async fn filter_options(
    State(state): State<SharedState>,
    Extension(log): Extension<Arc<AuditLog>>,
    Extension(es): Extension<Arc<EsLogClient>>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    query: RawQuery,
) -> Response {
    if let Err(response) = require_auth(
        &state,
        "GET",
        FILTER_OPTIONS_PATH,
        &headers,
        peer.0,
        &["admin"],
    ) {
        return response;
    }
    let query = match query {
        Ok(Query(query)) => query,
        Err(error) => return error.into_response(),
    };
    if es.config().is_enabled() {
        return match indexed::filter_options(&es, &query).await {
            Ok(data) => Json(data).into_response(),
            Err(err) => indexed::failure(err),
        };
    }
    let options = read_audit(move || {
        let time = TimeRange::from_query(&query);
        let mut options = TEXT_FIELDS.map(|_| BTreeSet::new());
        log.visit_in_time_range(time.from, time.to, |entry| {
            for (field, options) in TEXT_FIELDS.iter().zip(&mut options) {
                let value = &entry[field];
                if value.is_null() {
                    continue;
                }
                let value = value
                    .as_str()
                    .map(str::to_owned)
                    .unwrap_or_else(|| value.to_string());
                if !value.is_empty() {
                    options.insert((UniCase::new(value.as_str()).to_folded_case(), value));
                    if options.len() > FILTER_OPTION_LIMIT {
                        options.pop_last();
                    }
                }
            }
        })?;
        Ok(options.map(|values| {
            values
                .into_iter()
                .map(|(_, original)| original)
                .collect::<Vec<_>>()
        }))
    })
    .await
    .unwrap_or_default();
    Json(
        TEXT_FIELDS
            .into_iter()
            .zip(options)
            .collect::<HashMap<_, _>>(),
    )
    .into_response()
}

async fn read_audit<T: Send + 'static>(
    read: impl FnOnce() -> io::Result<T> + Send + 'static,
) -> Option<T> {
    match tokio::task::spawn_blocking(read).await {
        Ok(Ok(value)) => Some(value),
        Ok(Err(error)) => {
            tracing::warn!(error_kind = ?error.kind(), "Failed to read local audit log");
            None
        }
        Err(error) => {
            tracing::warn!(
                panicked = error.is_panic(),
                "Audit reader task did not finish"
            );
            None
        }
    }
}

struct TimeRange {
    from: Option<DateTime<Utc>>,
    to: Option<DateTime<Utc>>,
}

impl TimeRange {
    fn from_query(query: &HashMap<String, String>) -> Self {
        let now = Utc::now();
        Self {
            from: parse_time(
                query
                    .get("time_from")
                    .map_or(DEFAULT_TIME_FROM, String::as_str),
                now,
            ),
            to: parse_time(
                query.get("time_to").map_or(DEFAULT_TIME_TO, String::as_str),
                now,
            ),
        }
    }
}

fn parse_time(expr: &str, now: DateTime<Utc>) -> Option<DateTime<Utc>> {
    if expr == "now" {
        return Some(now);
    }
    if let Some(relative) = expr.strip_prefix("now-") {
        let (amount, unit) = relative.split_at_checked(relative.len().checked_sub(1)?)?;
        if !amount.bytes().all(|byte| byte.is_ascii_digit()) {
            return None;
        }
        let amount = amount.parse().ok()?;
        let delta = match unit {
            "m" => TimeDelta::try_minutes(amount),
            "h" => TimeDelta::try_hours(amount),
            "d" => TimeDelta::try_days(amount),
            "w" => TimeDelta::try_weeks(amount),
            _ => None,
        }?;
        return now.checked_sub_signed(delta);
    }
    if !expr.is_empty() && expr.bytes().all(|byte| byte.is_ascii_digit()) {
        return DateTime::from_timestamp_millis(expr.parse().ok()?);
    }
    AuditLog::parse_timestamp(expr)
}

fn request_ids(value: &str) -> Option<Vec<String>> {
    if value.is_empty() {
        return Some(Vec::new());
    }
    let value = value.trim();
    if !is_valid_request_id(value) {
        return None;
    }
    let mut ids = vec![value.to_owned()];
    let suffix = value
        .strip_prefix(LEGACY_REQUEST_ID_PREFIX)
        .unwrap_or(value);
    if suffix.len() == 36
        && suffix.bytes().enumerate().all(|(index, byte)| {
            if matches!(index, 8 | 13 | 18 | 23) {
                byte == b'-'
            } else {
                byte.is_ascii_hexdigit()
            }
        })
    {
        let canonical = suffix.to_ascii_lowercase();
        if value != canonical {
            ids.push(canonical.clone());
        }
        if suffix == value {
            ids.push(format!("{LEGACY_REQUEST_ID_PREFIX}{canonical}"));
        }
    }
    Some(ids)
}
