mod correlation;
mod time_bounds;
pub use correlation::*;
use std::collections::{BTreeMap, HashSet};
pub use time_bounds::*;

use chrono::{DateTime, Utc};
use serde_json::{json, Map, Value};

use crate::audit_middleware::is_valid_request_id;

pub const LOG_NODE_FIELDS: [&str; 4] = ["address", "address.keyword", "node", "node.keyword"];
pub const LOG_SOURCE_EXCLUDES: [&str; 3] = ["@version", "request_body", "request_body_raw"];
const TEXT_FIELDS: [&str; 2] = ["message", "error.message"];
const LOG_SEARCH_TEXT_FIELDS: [&str; 2] = ["message", "error.message"];
const LOG_SEARCH_PREFIX_FIELDS: [&str; 2] = ["request_id", "correlation_id"];
const LOG_SEARCH_KEYWORD_FIELDS: [&str; 3] = ["endpoint", "model_uid", "event_type"];
const LEGACY_REQUEST_ID_PREFIX: &str = "xinf-";
pub const CORRELATED_LOG_MAX_DAYS: i64 = 7;

pub struct LogSearchParams<'a> {
    pub q: &'a str,
    pub level: &'a str,
    pub module: &'a str,
    pub node: &'a str,
    pub log_type: &'a str,
    pub filters: &'a [String],
    pub time_from: &'a str,
    pub time_to: &'a str,
    pub node_field: &'a str,
}

pub fn normalize_log_node_field(value: &str) -> &str {
    if LOG_NODE_FIELDS.contains(&value) {
        value
    } else {
        "node"
    }
}

pub fn normalize_log_node_role(value: &Value) -> Option<&'static str> {
    let raw = match value {
        Value::Null => return None,
        Value::String(s) => s.to_ascii_lowercase(),
        other => other.to_string().to_ascii_lowercase(),
    };
    for role in ["supervisor", "worker", "local", "unknown"] {
        if raw.contains(role) {
            return Some(role);
        }
    }
    None
}

pub fn get_log_node_role(bucket: &Value) -> Option<&'static str> {
    let hits = bucket
        .get("latest_identity")
        .and_then(|v| v.get("hits"))
        .and_then(|v| v.get("hits"))
        .and_then(Value::as_array)?;
    for hit in hits {
        let Some(source) = hit.get("_source").and_then(Value::as_object) else {
            continue;
        };
        for field in ["node_role", "role", "log_type"] {
            if let Some(val) = source.get(field) {
                if let Some(role) = normalize_log_node_role(val) {
                    return Some(role);
                }
            }
        }
    }
    None
}

pub fn escape_es_wildcard(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for ch in value.chars() {
        match ch {
            '\\' | '*' | '?' => {
                out.push('\\');
                out.push(ch);
            }
            _ => out.push(ch),
        }
    }
    out
}

fn is_valid_field_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'@'))
}

fn build_log_search_clause(query: &str) -> Value {
    let keyword_pattern = format!("*{}*", escape_es_wildcard(query));
    let mut should = Vec::with_capacity(6);
    should.push(json!({
        "simple_query_string": {
            "query": query,
            "fields": LOG_SEARCH_TEXT_FIELDS,
            "default_operator": "AND",
        }
    }));
    for field in LOG_SEARCH_PREFIX_FIELDS {
        should.push(json!({
            "prefix": {
                field: {
                    "value": query,
                    "case_insensitive": true,
                }
            }
        }));
    }
    for field in LOG_SEARCH_KEYWORD_FIELDS {
        should.push(json!({
            "wildcard": {
                field: {
                    "value": keyword_pattern,
                    "case_insensitive": true,
                }
            }
        }));
    }
    json!({
        "bool": {
            "should": should,
            "minimum_should_match": 1,
        }
    })
}

fn build_log_exact_filter_clause(field_name: &str, values: &[String], multiple: bool) -> Value {
    let fields: &[&str] = if field_name == "node" {
        &["node", "node.keyword"]
    } else {
        &[field_name]
    };
    let query_type = if multiple { "terms" } else { "term" };
    let clauses: Vec<Value> = fields
        .iter()
        .map(|&field| {
            let val = if multiple {
                json!(values)
            } else {
                json!(values[0])
            };
            json!({ query_type: { field: val } })
        })
        .collect();
    if clauses.len() == 1 {
        clauses.into_iter().next().unwrap()
    } else {
        json!({
            "bool": {
                "should": clauses,
                "minimum_should_match": 1,
            }
        })
    }
}

pub fn build_log_search_query(params: &LogSearchParams<'_>, now: DateTime<Utc>) -> Value {
    let (time_from, time_to) = freeze_es_time_bounds(params.time_from, params.time_to, now);
    let node_field = normalize_log_node_field(params.node_field);

    let mut must = Vec::new();
    let mut filter_clauses = vec![json!({
        "range": {
            "@timestamp": {
                "gte": time_from,
                "lte": time_to,
            }
        }
    })];

    if !params.q.is_empty() {
        must.push(build_log_search_clause(params.q));
    }

    for (field, value) in [
        ("level", params.level),
        ("module", params.module),
        (node_field, params.node),
        ("log_type", params.log_type),
    ] {
        if !value.is_empty() {
            let terms: Vec<&str> = value
                .split(',')
                .map(str::trim)
                .filter(|v| !v.is_empty())
                .collect();
            if !terms.is_empty() {
                filter_clauses.push(json!({ "terms": { field: terms } }));
            }
        }
    }

    let mut must_not = Vec::new();
    let mut plus_filters: Vec<(String, Vec<String>)> = Vec::new();
    for raw_token in params.filters {
        let token = raw_token.trim();
        if token.len() < 3 {
            continue;
        }
        let op = token.as_bytes()[0];
        if op != b'+' && op != b'-' {
            continue;
        }
        let Some(rel_sep) = token[1..].find(':') else {
            continue;
        };
        let sep = 1 + rel_sep;
        let field_name = &token[1..sep];
        let field_value = &token[sep + 1..];
        if !is_valid_field_name(field_name) || field_value.is_empty() {
            continue;
        }
        if op == b'+' {
            if let Some((_, vals)) = plus_filters.iter_mut().find(|(k, _)| k == field_name) {
                vals.push(field_value.to_string());
            } else {
                plus_filters.push((field_name.to_string(), vec![field_value.to_string()]));
            }
        } else if TEXT_FIELDS.contains(&field_name) {
            must_not.push(json!({ "match_phrase": { field_name: field_value } }));
        } else {
            must_not.push(build_log_exact_filter_clause(
                field_name,
                &[field_value.to_string()],
                false,
            ));
        }
    }

    for (field_name, values) in plus_filters {
        if TEXT_FIELDS.contains(&field_name.as_str()) {
            let should: Vec<Value> = values
                .iter()
                .map(|v| json!({ "match_phrase": { &field_name: v } }))
                .collect();
            filter_clauses.push(json!({ "bool": { "should": should } }));
        } else {
            filter_clauses.push(build_log_exact_filter_clause(&field_name, &values, true));
        }
    }

    json!({
        "bool": {
            "must": must,
            "filter": filter_clauses,
            "must_not": must_not,
        }
    })
}

pub fn build_nodes_agg_query(field: &str) -> Value {
    json!({
        "size": 0,
        "aggs": {
            "nodes": {
                "terms": { "field": field, "size": 200 },
                "aggs": {
                    "latest_identity": {
                        "top_hits": {
                            "size": 5,
                            "sort": [{ "@timestamp": { "order": "desc" } }],
                            "_source": {
                                "includes": ["node_role", "role", "log_type"]
                            }
                        }
                    }
                }
            }
        }
    })
}

pub fn build_context_query(
    timestamp: &str,
    older: bool,
    size: usize,
    node: &str,
    node_field: &str,
) -> Value {
    let range_op = if older { "lt" } else { "gt" };
    let sort_order = if older { "desc" } else { "asc" };
    let mut filters = vec![json!({
        "range": { "@timestamp": { range_op: timestamp } }
    })];
    if !node.is_empty() {
        filters.push(json!({ "term": { node_field: node } }));
    }
    json!({
        "query": {
            "bool": {
                "filter": filters,
            }
        },
        "sort": [{ "@timestamp": sort_order }],
        "size": size + 1,
        "_source": { "excludes": LOG_SOURCE_EXCLUDES },
    })
}

#[cfg(test)]
mod tests;
