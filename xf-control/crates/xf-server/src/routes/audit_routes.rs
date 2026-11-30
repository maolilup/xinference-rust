use std::collections::{BTreeSet, HashMap};

use axum::extract::rejection::QueryRejection;
use axum::extract::{Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use chrono::{DateTime, NaiveDate, NaiveDateTime, TimeDelta, Utc};
use serde_json::{json, Value};
use unicase::UniCase;
use xf_store::AuditLog;

use crate::app_state::SharedState;
use crate::audit_middleware::is_valid_request_id;
use crate::auth_guard::{require_auth, MaybePeerAddr};

pub(crate) const SEARCH_PATH: &str = "/v1/audit/search";
pub(crate) const FILTER_OPTIONS_PATH: &str = "/v1/audit/filter-options";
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

pub(crate) async fn search(
    State(state): State<SharedState>,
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

    let log = AuditLog::new(&state.paths.log_dir, state.paths.audit_log_config);
    tokio::task::spawn_blocking(move || {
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
        let mut results = Vec::new();
        log.visit(|entry| {
            if time.matches(&entry)
                && TEXT_FIELDS.iter().zip(&text).all(|(&field, needle)| {
                    needle.is_empty()
                        || entry[field]
                            .as_str()
                            .is_some_and(|stored| stored.to_lowercase().contains(needle))
                })
                && ENUM_FIELDS.iter().zip(&enums).all(|(&field, choices)| {
                    choices.is_empty()
                        || entry[field]
                            .as_str()
                            .is_some_and(|stored| choices.contains(&stored.to_lowercase()))
                })
                && (request_id.is_empty()
                    || entry["request_id"].as_str().is_some_and(|stored| {
                        request_id.iter().any(|candidate| candidate == stored)
                    }))
            {
                results.push(entry);
            }
        });
        results.sort_by(|a, b| b["@timestamp"].as_str().cmp(&a["@timestamp"].as_str()));
        let total = results.len();
        let from = slice_index(page_from, total);
        let end = slice_index(page_from.saturating_add(size), total).max(from);
        Json(json!({"hits": &results[from..end], "total": total})).into_response()
    })
    .await
    .unwrap_or_else(|_| Json(json!({"hits": [], "total": 0})).into_response())
}

pub(crate) async fn filter_options(
    State(state): State<SharedState>,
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
    let log = AuditLog::new(&state.paths.log_dir, state.paths.audit_log_config);
    let options = tokio::task::spawn_blocking(move || {
        let time = TimeRange::from_query(&query);
        let mut options = TEXT_FIELDS.map(|_| BTreeSet::new());
        log.visit(|entry| {
            if !time.matches(&entry) {
                return;
            }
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
        });
        options.map(|values| {
            values
                .into_iter()
                .map(|(_, original)| original)
                .collect::<Vec<_>>()
        })
    })
    .await
    .unwrap_or_else(|_| TEXT_FIELDS.map(|_| Vec::new()));
    Json(
        TEXT_FIELDS
            .into_iter()
            .zip(options)
            .collect::<HashMap<_, _>>(),
    )
    .into_response()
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

    fn matches(&self, entry: &Value) -> bool {
        (self.from.is_none() && self.to.is_none())
            || entry["@timestamp"]
                .as_str()
                .and_then(iso_time)
                .is_some_and(|time| {
                    self.from.is_none_or(|from| time >= from) && self.to.is_none_or(|to| time <= to)
                })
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
    iso_time(expr)
}

fn iso_time(expr: &str) -> Option<DateTime<Utc>> {
    DateTime::parse_from_rfc3339(expr)
        .ok()
        .map(|time| time.to_utc())
        .or_else(|| {
            NaiveDateTime::parse_from_str(expr, "%Y-%m-%dT%H:%M:%S%.f")
                .or_else(|_| NaiveDateTime::parse_from_str(expr, "%Y-%m-%d %H:%M:%S%.f"))
                .ok()
                .map(|time| time.and_utc())
        })
        .or_else(|| {
            NaiveDate::parse_from_str(expr, "%Y-%m-%d")
                .ok()?
                .and_hms_opt(0, 0, 0)
                .map(|time| time.and_utc())
        })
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

fn slice_index(index: i64, len: usize) -> usize {
    if index < 0 {
        len.saturating_sub(usize::try_from(index.unsigned_abs()).unwrap_or(usize::MAX))
    } else {
        len.min(usize::try_from(index).unwrap_or(usize::MAX))
    }
}
