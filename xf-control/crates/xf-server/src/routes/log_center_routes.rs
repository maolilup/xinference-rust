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

mod es_client;
mod query_builder;

use es_client::{get_es_total, EsLogClient};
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

pub(crate) fn router(state: &SharedState) -> Router<SharedState> {
    let client = Arc::new(EsLogClient::new(state.paths.elasticsearch_config.clone()));
    Router::new()
        .route(LOGS_PATH, get(search_logs))
        .route(LOGS_NODES_PATH, get(list_log_nodes))
        .route(LOGS_CONTEXT_PATH, get(search_logs_context))
        .route(LOGS_CORRELATED_PATH, get(search_correlated_logs))
        .route(MODEL_REQUEST_BODY_PATH, get(get_model_request_body))
        .layer(Extension(client))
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

fn parse_i64_param(
    map: &HashMap<&str, &str>,
    field: &str,
    default: i64,
) -> Result<i64, Response> {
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

/// `GET /v1/cluster/logs/context` (`logs:list`).
async fn search_logs_context(
    State(state): State<SharedState>,
    Extension(es): Extension<Arc<EsLogClient>>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    query: QueryPairs,
) -> Response {
    if let Err(resp) = require_auth(
        &state,
        "GET",
        LOGS_CONTEXT_PATH,
        &headers,
        peer.0,
        &["logs:list"],
    ) {
        return resp;
    }
    let pairs = match query {
        Ok(Query(p)) => p,
        Err(err) => return err.into_response(),
    };
    let single: HashMap<&str, &str> = pairs.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();

    let timestamp = single.get("timestamp").copied().unwrap_or("");
    if timestamp.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "detail": "timestamp is required" })),
        )
            .into_response();
    }
    let size = match parse_i64_param(&single, "size", 5) {
        Ok(v) => v.clamp(1, 50) as usize,
        Err(resp) => return resp,
    };
    if let Err(err) = es.ensure_configured() {
        return err.into_response();
    }

    let node = single.get("node").copied().unwrap_or("");
    let node_field = normalize_log_node_field(single.get("node_field").copied().unwrap_or("node"));
    let older_body = build_context_query(timestamp, true, size, node, node_field);
    let newer_body = build_context_query(timestamp, false, size, node, node_field);
    let index = es.config().index.as_str();

    let (older_data, newer_data) = match tokio::try_join!(
        es.post_search(index, &older_body, "ES context older"),
        es.post_search(index, &newer_body, "ES context newer"),
    ) {
        Ok(pair) => pair,
        Err(err) => return err.into_response(),
    };

    let extract_sources = |data: Value| -> Vec<Value> {
        data.get("hits")
            .and_then(|v| v.get("hits"))
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(|h| h.get("_source").cloned())
                    .collect()
            })
            .unwrap_or_default()
    };

    let mut older_hits = extract_sources(older_data);
    let mut newer_hits = extract_sources(newer_data);
    let has_more_older = older_hits.len() > size;
    let has_more_newer = newer_hits.len() > size;
    older_hits.truncate(size);
    newer_hits.truncate(size);

    Json(json!({
        "older": older_hits,
        "newer": newer_hits,
        "anchor_timestamp": timestamp,
        "has_more_older": has_more_older,
        "has_more_newer": has_more_newer,
    }))
    .into_response()
}

/// `GET /v1/cluster/logs/correlated` (`logs:list`).
async fn search_correlated_logs(
    State(state): State<SharedState>,
    Extension(es): Extension<Arc<EsLogClient>>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
    query: QueryPairs,
) -> Response {
    if let Err(resp) = require_auth(
        &state,
        "GET",
        LOGS_CORRELATED_PATH,
        &headers,
        peer.0,
        &["logs:list"],
    ) {
        return resp;
    }
    let pairs = match query {
        Ok(Query(p)) => p,
        Err(err) => return err.into_response(),
    };
    let single: HashMap<&str, &str> = pairs.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();

    let Some(raw_request_id) = single.get("request_id").copied() else {
        return missing_query_422("request_id");
    };
    let Ok(request_id) = validate_request_id(raw_request_id) else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "detail": "Invalid request_id" })),
        )
            .into_response();
    };
    let size = match parse_i64_param(&single, "size", 500) {
        Ok(v) => v.clamp(1, 1000) as usize,
        Err(resp) => return resp,
    };

    if let Err(err) = es.ensure_configured() {
        return err.into_response();
    }

    let now = Utc::now();
    let time_from = single.get("time_from").copied().unwrap_or("now-24h");
    let time_to = single.get("time_to").copied().unwrap_or("now");
    let (Some(parsed_from), Some(parsed_to)) = (
        parse_relative_time(time_from, now),
        parse_relative_time(time_to, now),
    ) else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "detail": "Invalid correlated log time range" })),
        )
            .into_response();
    };
    let max_range = TimeDelta::days(CORRELATED_LOG_MAX_DAYS);
    if parsed_to < parsed_from || parsed_to - parsed_from > max_range {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "detail": "Correlated log time range must not exceed 7 days" })),
        )
            .into_response();
    }

    let candidates = correlated_request_id_candidates(&request_id);
    let body = build_correlated_query(
        &candidates,
        &format_utc_z(parsed_from),
        &format_utc_z(parsed_to),
        size,
    );
    let data = match es
        .post_search(es.config().index.as_str(), &body, "ES correlated log")
        .await
    {
        Ok(d) => d,
        Err(err) => return err.into_response(),
    };

    let raw_hits = data
        .get("hits")
        .and_then(|v| v.get("hits"))
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let truncated = raw_hits.len() > size;
    let total = get_es_total(&data);
    let hits = dedup_and_sort_correlated_hits(&raw_hits, size);

    Json(json!({
        "hits": hits,
        "total": total,
        "truncated": truncated,
        "request_id": request_id,
    }))
    .into_response()
}

/// `GET /v1/cluster/model-requests/:request_id/body` (`logs:list` + `model_requests:read_body`).
async fn get_model_request_body(
    State(state): State<SharedState>,
    Extension(es): Extension<Arc<EsLogClient>>,
    Path(raw_request_id): Path<String>,
    peer: MaybePeerAddr,
    headers: HeaderMap,
) -> Response {
    let req_path = format!("/v1/cluster/model-requests/{raw_request_id}/body");
    if let Err(resp) = require_auth(
        &state,
        "GET",
        &req_path,
        &headers,
        peer.0,
        &["logs:list", "model_requests:read_body"],
    ) {
        return resp;
    }
    if !state.auth.config().auth_enabled {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({ "detail": "Request body access is disabled" })),
        )
            .into_response();
    }

    let Ok(request_id) = validate_request_id(&raw_request_id) else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "detail": "Invalid request_id" })),
        )
            .into_response();
    };
    if let Err(err) = es.ensure_configured() {
        return err.into_response();
    }

    let body = build_model_request_body_query(&request_id);
    let data = match es
        .post_search(
            es.config().model_request_index.as_str(),
            &body,
            "ES model request body",
        )
        .await
    {
        Ok(d) => d,
        Err(err) => return err.into_response(),
    };

    let Some(first_hit) = data
        .get("hits")
        .and_then(|v| v.get("hits"))
        .and_then(Value::as_array)
        .and_then(|arr| arr.first())
    else {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({ "detail": "Model request body not found" })),
        )
            .into_response();
    };
    let source = first_hit.get("_source").cloned().unwrap_or(Value::Null);
    let has_body_field = source.as_object().is_some_and(|obj| {
        obj.contains_key("request_body")
            || obj.contains_key("request_body_raw")
            || obj.contains_key("request_body_omitted")
    });
    if !has_body_field {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({ "detail": "Model request body not found" })),
        )
            .into_response();
    }
    Json(source).into_response()
}
