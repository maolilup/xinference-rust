mod detail;
use detail::{get_model_request_body, search_correlated_logs, search_logs_context};
use std::collections::HashMap;
use std::sync::Arc;

use axum::extract::rejection::QueryRejection;
use axum::extract::{Path, Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::{Extension, Json, Router};
use chrono::{TimeDelta, Utc};
use serde_json::{json, Value};

use crate::app_state::SharedState;
use crate::auth_guard::{require_auth, MaybePeerAddr};

pub(super) mod query_builder;

use crate::elasticsearch::{get_es_total, EsLogClient};
use query_builder::{
    build_context_query, build_correlated_query, build_log_search_query,
    build_model_request_body_query, build_nodes_agg_query, correlated_request_id_candidates,
    dedup_and_sort_correlated_hits, format_utc_z, get_log_node_role, normalize_log_node_field,
    parse_relative_time, validate_request_id, LogSearchParams, CORRELATED_LOG_MAX_DAYS,
    LOG_NODE_FIELDS, LOG_SOURCE_EXCLUDES,
};

const LOGS_PATH: &str = "/v1/cluster/logs";
const LOGS_NODES_PATH: &str = "/v1/cluster/logs/nodes";
const LOGS_CONTEXT_PATH: &str = "/v1/cluster/logs/context";
const LOGS_CORRELATED_PATH: &str = "/v1/cluster/logs/correlated";
const MODEL_REQUEST_BODY_PATH: &str = "/v1/cluster/model-requests/:request_id/body";

type QueryPairs = Result<Query<Vec<(String, String)>>, QueryRejection>;

pub(crate) fn router(_state: &SharedState) -> Router<SharedState> {
    Router::new()
        .route(LOGS_PATH, get(search_logs))
        .route(LOGS_NODES_PATH, get(list_log_nodes))
        .route(LOGS_CONTEXT_PATH, get(search_logs_context))
        .route(LOGS_CORRELATED_PATH, get(search_correlated_logs))
        .route(MODEL_REQUEST_BODY_PATH, get(get_model_request_body))
}

fn int_parse_422(field: &str, input: &str) -> Response {
    (
        StatusCode::UNPROCESSABLE_ENTITY,
        Json(json!({
            "detail": [{
                "type": "int_parsing",
                "loc": ["query", field],
                "msg": "Input should be a valid integer, unable to parse string as an integer",
                "input": input,
            }]
        })),
    )
        .into_response()
}

fn missing_query_422(field: &str) -> Response {
    (
        StatusCode::UNPROCESSABLE_ENTITY,
        Json(json!({
            "detail": [{
                "type": "missing",
                "loc": ["query", field],
                "msg": "Field required",
            }]
        })),
    )
        .into_response()
}

fn parse_i64_param(map: &HashMap<&str, &str>, field: &str, default: i64) -> Result<i64, Response> {
    match map.get(field) {
        None => Ok(default),
        Some(raw) => raw
            .trim()
            .parse::<i64>()
            .map_err(|_| int_parse_422(field, raw)),
    }
}

/// `GET /v1/cluster/logs` (`logs:list`).
async fn search_logs(
    State(state): State<SharedState>,
    Extension(es): Extension<Arc<EsLogClient>>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    query: QueryPairs,
) -> Response {
    if let Err(resp) = require_auth(&state, "GET", LOGS_PATH, &headers, peer.0, &["logs:list"]) {
        return resp;
    }
    let pairs = match query {
        Ok(Query(p)) => p,
        Err(err) => return err.into_response(),
    };
    let mut single: HashMap<&str, &str> = HashMap::new();
    let mut filters: Vec<String> = Vec::new();
    for (k, v) in &pairs {
        if k == "filters" {
            filters.push(v.clone());
        } else {
            single.insert(k.as_str(), v.as_str());
        }
    }

    let size = match parse_i64_param(&single, "size", 200) {
        Ok(v) => v.clamp(1, 500) as usize,
        Err(resp) => return resp,
    };
    let page_from = match parse_i64_param(&single, "page_from", 0) {
        Ok(v) => v.max(0) as usize,
        Err(resp) => return resp,
    };

    if let Err(err) = es.ensure_configured() {
        return err.into_response();
    }

    let query_body = build_log_search_query(
        &LogSearchParams {
            q: single.get("q").copied().unwrap_or(""),
            level: single.get("level").copied().unwrap_or(""),
            module: single.get("module").copied().unwrap_or(""),
            node: single.get("node").copied().unwrap_or(""),
            log_type: single.get("log_type").copied().unwrap_or(""),
            filters: &filters,
            time_from: single.get("time_from").copied().unwrap_or("now-1h"),
            time_to: single.get("time_to").copied().unwrap_or("now"),
            node_field: single.get("node_field").copied().unwrap_or("node"),
        },
        Utc::now(),
    );

    match es
        .search_es_page(
            &query_body,
            page_from,
            size,
            &es.config().index,
            Some(json!({ "excludes": LOG_SOURCE_EXCLUDES })),
            "ES log query",
        )
        .await
    {
        Ok((hits, total)) => Json(json!({ "hits": hits, "total": total })).into_response(),
        Err(err) => err.into_response(),
    }
}

/// `GET /v1/cluster/logs/nodes` (`logs:list`).
async fn list_log_nodes(
    State(state): State<SharedState>,
    Extension(es): Extension<Arc<EsLogClient>>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
) -> Response {
    if let Err(resp) = require_auth(
        &state,
        "GET",
        LOGS_NODES_PATH,
        &headers,
        peer.0,
        &["logs:list"],
    ) {
        return resp;
    }
    if let Err(err) = es.ensure_configured() {
        return err.into_response();
    }

    let index = es.config().index.as_str();
    let mut first_success: Option<(&str, Vec<Value>)> = None;
    let mut selected: Option<(&str, Vec<Value>)> = None;

    for field in LOG_NODE_FIELDS {
        let body = build_nodes_agg_query(field);
        let data = match es.post_search_optional(index, &body).await {
            Ok(Some(d)) => d,
            Ok(None) => continue,
            Err(err) => return err.into_response(),
        };
        let buckets = data
            .get("aggregations")
            .and_then(|v| v.get("nodes"))
            .and_then(|v| v.get("buckets"))
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        if first_success.is_none() {
            first_success = Some((field, buckets.clone()));
        }
        if !buckets.is_empty() {
            selected = Some((field, buckets));
            break;
        }
    }

    let Some((node_field, buckets)) = selected.or(first_success) else {
        tracing::error!(
            fields = ?LOG_NODE_FIELDS,
            "ES node aggregation failed for all fields"
        );
        return (
            StatusCode::BAD_GATEWAY,
            Json(json!({ "detail": "Elasticsearch query failed" })),
        )
            .into_response();
    };

    let mut nodes: Vec<String> = Vec::new();
    let mut node_roles: HashMap<String, &str> = HashMap::new();
    for bucket in &buckets {
        let Some(key) = bucket
            .get("key")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        else {
            continue;
        };
        nodes.push(key.to_string());
        if let Some(role) = get_log_node_role(bucket) {
            node_roles.insert(key.to_string(), role);
        }
    }

    Json(json!({
        "nodes": nodes,
        "node_field": node_field,
        "node_roles": node_roles,
    }))
    .into_response()
}
