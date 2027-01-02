use std::collections::{BTreeMap, HashSet};

use chrono::{DateTime, NaiveDateTime, SecondsFormat, TimeDelta, Utc};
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

fn is_relative_time_expr(expr: &str) -> bool {
    if expr == "now" {
        return true;
    }
    let Some(rest) = expr.strip_prefix("now-") else {
        return false;
    };
    let Some((digits, unit)) = rest.split_at_checked(rest.len().saturating_sub(1)) else {
        return false;
    };
    !digits.is_empty()
        && digits.bytes().all(|b| b.is_ascii_digit())
        && matches!(unit, "m" | "h" | "d" | "w")
}

pub fn parse_relative_time(expr: &str, now: DateTime<Utc>) -> Option<DateTime<Utc>> {
    if expr == "now" {
        return Some(now);
    }
    if let Some(relative) = expr.strip_prefix("now-") {
        let (amount_str, unit) = relative.split_at_checked(relative.len().checked_sub(1)?)?;
        if amount_str.is_empty() || !amount_str.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let amount = amount_str.parse::<i64>().ok()?;
        let delta = match unit {
            "m" => TimeDelta::try_minutes(amount),
            "h" => TimeDelta::try_hours(amount),
            "d" => TimeDelta::try_days(amount),
            "w" => TimeDelta::try_weeks(amount),
            _ => None,
        }?;
        return now.checked_sub_signed(delta);
    }
    if !expr.is_empty() && expr.bytes().all(|b| b.is_ascii_digit()) {
        let ms = expr.parse::<i64>().ok()?;
        return DateTime::from_timestamp_millis(ms);
    }
    if let Ok(dt) = DateTime::parse_from_rfc3339(expr) {
        return Some(dt.with_timezone(&Utc));
    }
    for fmt in [
        "%Y-%m-%dT%H:%M:%S%.f",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%d %H:%M:%S%.f",
        "%Y-%m-%d %H:%M:%S",
    ] {
        if let Ok(naive) = NaiveDateTime::parse_from_str(expr, fmt) {
            return Some(naive.and_utc());
        }
    }
    None
}

pub fn format_utc_z(dt: DateTime<Utc>) -> String {
    dt.to_rfc3339_opts(SecondsFormat::AutoSi, true)
}

pub fn freeze_es_time_bounds(time_from: &str, time_to: &str, now: DateTime<Utc>) -> (String, String) {
    let freeze = |value: &str| -> String {
        if !is_relative_time_expr(value) {
            return value.to_string();
        }
        parse_relative_time(value, now)
            .map(format_utc_z)
            .unwrap_or_else(|| value.to_string())
    };
    (freeze(time_from), freeze(time_to))
}

pub fn validate_request_id(raw: &str) -> Result<String, ()> {
    let trimmed = raw.trim();
    if is_valid_request_id(trimmed) {
        Ok(trimmed.to_string())
    } else {
        Err(())
    }
}

fn is_canonical_uuid(text: &str) -> bool {
    text.len() == 36
        && text.bytes().enumerate().all(|(idx, b)| {
            if matches!(idx, 8 | 13 | 18 | 23) {
                b == b'-'
            } else {
                b.is_ascii_hexdigit()
            }
        })
}

pub fn correlated_request_id_candidates(request_id: &str) -> Vec<String> {
    let mut candidates = vec![request_id.to_string()];
    let has_legacy_prefix = request_id.starts_with(LEGACY_REQUEST_ID_PREFIX);
    let uuid_text = if has_legacy_prefix {
        &request_id[LEGACY_REQUEST_ID_PREFIX.len()..]
    } else {
        request_id
    };
    if !is_canonical_uuid(uuid_text) {
        return candidates;
    }
    let canonical = uuid_text.to_ascii_lowercase();
    if !candidates.contains(&canonical) {
        candidates.push(canonical.clone());
    }
    if !has_legacy_prefix {
        let legacy = format!("{LEGACY_REQUEST_ID_PREFIX}{canonical}");
        if !candidates.contains(&legacy) {
            candidates.push(legacy);
        }
    }
    candidates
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

pub fn build_correlated_query(
    candidates: &[String],
    time_from: &str,
    time_to: &str,
    size: usize,
) -> Value {
    let mut should = Vec::with_capacity(candidates.len() * 3);
    for candidate in candidates {
        should.push(json!({ "term": { "request_id": candidate } }));
        should.push(json!({ "term": { "correlation_id": candidate } }));
        should.push(json!({
            "wildcard": {
                "message.keyword": {
                    "value": format!("*[request {}]*", escape_es_wildcard(candidate)),
                }
            }
        }));
    }
    json!({
        "query": {
            "bool": {
                "filter": [{
                    "range": {
                        "@timestamp": {
                            "gte": time_from,
                            "lte": time_to,
                        }
                    }
                }],
                "should": should,
                "minimum_should_match": 1,
                "must_not": [{ "term": { "module": "uvicorn.access" } }],
            }
        },
        "sort": [{ "@timestamp": "asc" }],
        "size": size + 1,
        "_source": { "excludes": LOG_SOURCE_EXCLUDES },
    })
}

pub fn build_model_request_body_query(request_id: &str) -> Value {
    json!({
        "query": {
            "bool": {
                "filter": [{ "term": { "request_id": request_id } }],
                "should": [
                    { "term": { "event_type": "model_request_started" } },
                    { "term": { "event": "model_request_started" } },
                    { "exists": { "field": "request_body" } },
                    { "exists": { "field": "request_body_raw" } },
                    { "exists": { "field": "request_body_omitted" } },
                ],
                "minimum_should_match": 1,
            }
        },
        "sort": [{ "@timestamp": "asc" }],
        "size": 1,
        "_source": {
            "includes": [
                "request_id",
                "event_type",
                "event",
                "endpoint",
                "model_uid",
                "api_protocol",
                "request_body",
                "request_body_raw",
                "request_body_omitted",
            ]
        }
    })
}

fn canonicalize_value(val: &Value) -> Value {
    match val {
        Value::Object(map) => {
            let sorted: BTreeMap<&String, Value> = map
                .iter()
                .map(|(k, v)| (k, canonicalize_value(v)))
                .collect();
            let mut out = Map::with_capacity(sorted.len());
            for (k, v) in sorted {
                out.insert(k.clone(), v);
            }
            Value::Object(out)
        }
        Value::Array(arr) => Value::Array(arr.iter().map(canonicalize_value).collect()),
        other => other.clone(),
    }
}

pub fn dedup_and_sort_correlated_hits(raw_hits: &[Value], size: usize) -> Vec<Value> {
    let mut unique: Vec<(Value, String, String)> = Vec::with_capacity(raw_hits.len());
    let mut seen: HashSet<String> = HashSet::with_capacity(raw_hits.len());

    for doc in raw_hits {
        let source = doc
            .get("_source")
            .cloned()
            .unwrap_or_else(|| Value::Object(Map::new()));
        let index_name = doc
            .get("_index")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let doc_id = doc
            .get("_id")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();

        let fingerprint = if !index_name.is_empty() || !doc_id.is_empty() {
            format!("doc\0{index_name}\0{doc_id}")
        } else {
            let canonical = serde_json::to_string(&canonicalize_value(&source)).unwrap_or_default();
            format!("src\0{canonical}")
        };
        if seen.insert(fingerprint) {
            unique.push((source, index_name, doc_id));
        }
    }

    unique.sort_by(|a, b| {
        let ts_a = a.0.get("@timestamp").and_then(Value::as_str).unwrap_or("");
        let ts_b = b.0.get("@timestamp").and_then(Value::as_str).unwrap_or("");
        (ts_a, a.1.as_str(), a.2.as_str()).cmp(&(ts_b, b.1.as_str(), b.2.as_str()))
    });

    unique.into_iter().take(size).map(|(src, _, _)| src).collect()
}

#[cfg(test)]
mod tests {
    use chrono::TimeZone;

    use super::*;

    #[test]
    fn freeze_resolves_relative_and_preserves_absolute() {
        let now = Utc.with_ymd_and_hms(2026, 6, 1, 12, 0, 0).unwrap();
        let (from, to) = freeze_es_time_bounds("now-1h", "now", now);
        assert_eq!(from, "2026-06-01T11:00:00Z");
        assert_eq!(to, "2026-06-01T12:00:00Z");

        let (from2, to2) = freeze_es_time_bounds("1716854400000", "2026-06-01T12:00:00Z", now);
        assert_eq!(from2, "1716854400000");
        assert_eq!(to2, "2026-06-01T12:00:00Z");
    }

    #[test]
    fn correlated_candidates_handle_uuid_and_legacy_prefix() {
        let raw_uuid = "12345678-1234-1234-1234-123456789ABC";
        assert_eq!(
            correlated_request_id_candidates(raw_uuid),
            vec![
                raw_uuid.to_string(),
                "12345678-1234-1234-1234-123456789abc".to_string(),
                "xinf-12345678-1234-1234-1234-123456789abc".to_string(),
            ]
        );
        let legacy = "xinf-12345678-1234-1234-1234-123456789abc";
        assert_eq!(
            correlated_request_id_candidates(legacy),
            vec![
                legacy.to_string(),
                "12345678-1234-1234-1234-123456789abc".to_string(),
            ]
        );
        assert_eq!(
            correlated_request_id_candidates("req-custom-1"),
            vec!["req-custom-1".to_string()]
        );
    }

    #[test]
    fn log_search_query_handles_node_and_text_filters() {
        let now = Utc.with_ymd_and_hms(2026, 6, 1, 12, 0, 0).unwrap();
        let filters = vec![
            "+node:host-a".to_string(),
            "-message:noisy".to_string(),
            "+message:timeout".to_string(),
            "-node:host-b".to_string(),
            "invalid".to_string(),
        ];
        let query = build_log_search_query(
            &LogSearchParams {
                q: "err*?",
                level: "ERROR, WARNING",
                module: "",
                node: "127.0.0.1:9999",
                log_type: "worker",
                filters: &filters,
                time_from: "now-1h",
                time_to: "now",
                node_field: "address",
            },
            now,
        );
        let must = query["bool"]["must"].as_array().unwrap();
        assert_eq!(must.len(), 1);
        assert_eq!(
            must[0]["bool"]["should"][3]["wildcard"]["endpoint"]["value"],
            "*err\\*\\?*"
        );
        let filter_arr = query["bool"]["filter"].as_array().unwrap();
        // range + level + address + log_type + (+node) + (+message)
        assert_eq!(filter_arr.len(), 6);
        assert_eq!(
            filter_arr[4]["bool"]["should"][0]["terms"]["node"],
            json!(["host-a"])
        );
        assert_eq!(
            filter_arr[4]["bool"]["should"][1]["terms"]["node.keyword"],
            json!(["host-a"])
        );
        let must_not = query["bool"]["must_not"].as_array().unwrap();
        assert_eq!(must_not.len(), 2);
        assert_eq!(must_not[0]["match_phrase"]["message"], "noisy");
        assert_eq!(must_not[1]["bool"]["should"][0]["term"]["node"], "host-b");
    }
}
