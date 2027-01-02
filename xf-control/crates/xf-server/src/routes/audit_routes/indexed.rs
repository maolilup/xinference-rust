use super::*;
use crate::elasticsearch::EsClientError;
use crate::routes::log_center_routes::query_builder::{escape_es_wildcard, freeze_es_time_bounds};
use serde_json::{Map, Value};
use std::collections::BTreeMap;

type QueryMap = HashMap<String, String>;

pub(super) fn failure(err: EsClientError) -> Response {
    match err {
        EsClientError::ConnectionFailed => EsClientError::Unavailable.into_response(),
        other => other.into_response(),
    }
}

fn bounds(query: &QueryMap) -> (&str, &str) {
    (
        query
            .get("time_from")
            .map_or(DEFAULT_TIME_FROM, String::as_str),
        query.get("time_to").map_or(DEFAULT_TIME_TO, String::as_str),
    )
}

pub(super) async fn search(
    es: &EsLogClient,
    query: &QueryMap,
    ids: &[String],
    offset: usize,
    size: usize,
) -> Response {
    let (from, to) = bounds(query);
    let (from, to) = freeze_es_time_bounds(from, to, Utc::now());
    let mut filters = vec![json!({"range":{"@timestamp":{"gte":from,"lte":to}}})];
    if !ids.is_empty() {
        filters.push(json!({"bool":{"should":[{"terms":{"request_id":ids}},{"terms":{"request_id.keyword":ids}}],"minimum_should_match":1}}));
    }
    for field in TEXT_FIELDS {
        if let Some(value) = query.get(field).filter(|v| !v.is_empty()) {
            let pattern = format!("*{}*", escape_es_wildcard(value));
            let choices = [field.to_owned(), format!("{field}.keyword")]
                .map(|key| json!({"wildcard":{key:{"value":pattern,"case_insensitive":true}}}));
            filters.push(json!({"bool":{"should":choices,"minimum_should_match":1}}));
        }
    }
    for field in ENUM_FIELDS {
        if let Some(raw) = query.get(field).filter(|v| !v.is_empty()) {
            let terms = raw
                .split(',')
                .map(str::trim)
                .filter(|v| !v.is_empty())
                .map(str::to_lowercase)
                .collect::<Vec<_>>();
            filters.push(if terms.len() == 1 {
                json!({"term":{field:&terms[0]}})
            } else {
                json!({"terms":{field:terms}})
            });
        }
    }
    let body = json!({"bool":{"must":[],"filter":filters}});
    match es
        .search_es_page(
            &body,
            offset,
            size,
            &es.config().audit_index,
            Some(json!({"excludes":["request_body","request_body_raw"]})),
            "ES audit",
        )
        .await
    {
        Ok((hits, total)) => Json(json!({"hits":hits,"total":total})).into_response(),
        Err(err) => failure(err),
    }
}

type Mapping = BTreeMap<String, String>;
fn groups(caps: &Value) -> Result<BTreeMap<Mapping, Vec<String>>, EsClientError> {
    let indices = caps["indices"]
        .as_array()
        .ok_or(EsClientError::Unavailable)?;
    let fields = caps["fields"]
        .as_object()
        .ok_or(EsClientError::Unavailable)?;
    let mut groups = BTreeMap::<Mapping, Vec<String>>::new();
    for idx in indices {
        let name = idx
            .as_str()
            .filter(|n| !n.is_empty() && !n.contains(['/', '?', '#', ',', '\\']))
            .ok_or(EsClientError::Unavailable)?;
        let mut mapping = Mapping::new();
        for field in TEXT_FIELDS {
            for key in [field.to_string(), format!("{field}.keyword")] {
                let Some(types) = fields.get(&key) else {
                    continue;
                };
                let types = types.as_object().ok_or(EsClientError::Unavailable)?;
                if types.values().any(|t| {
                    let excluded = t["non_aggregatable_indices"].as_array();
                    (t["aggregatable"] == true || excluded.is_some_and(|v| !v.is_empty()))
                        && t["indices"]
                            .as_array()
                            .is_none_or(|v| v.is_empty() || v.contains(idx))
                        && !excluded.is_some_and(|v| v.contains(idx))
                }) {
                    mapping.insert(field.into(), key);
                    break;
                }
            }
        }
        if !mapping.is_empty() {
            groups.entry(mapping).or_default().push(name.to_string());
        }
    }
    Ok(groups)
}

pub(super) async fn filter_options(
    es: &EsLogClient,
    query: &QueryMap,
) -> Result<Value, EsClientError> {
    let fields = TEXT_FIELDS
        .map(|name| format!("{name},{name}.keyword"))
        .join(",");
    let caps = es.field_caps(&fields).await?;
    let (from, to) = bounds(query);
    let mut options = TEXT_FIELDS.map(|_| BTreeSet::new());
    for (mapping, mut indices) in groups(&caps)? {
        indices.sort();
        let aggs = mapping
            .iter()
            .map(|(k, v)| {
                (
                    k.clone(),
                    json!({"terms":{"field":v,"size":FILTER_OPTION_LIMIT}}),
                )
            })
            .collect::<Map<_, _>>();
        let body =
            json!({"size":0,"query":{"range":{"@timestamp":{"gte":from,"lte":to}}},"aggs":aggs});
        let data = es
            .post_search(&indices.join(","), &body, "ES audit options")
            .await?;
        for (field, set) in TEXT_FIELDS.iter().zip(&mut options) {
            if !mapping.contains_key(*field) {
                continue;
            }
            let buckets = data["aggregations"][*field]["buckets"]
                .as_array()
                .ok_or(EsClientError::Unavailable)?;
            for bucket in buckets {
                let key = bucket.get("key").ok_or(EsClientError::Unavailable)?;
                if key.is_null() {
                    continue;
                }
                let text = key
                    .as_str()
                    .map(str::to_owned)
                    .unwrap_or_else(|| key.to_string());
                if !text.is_empty() {
                    set.insert((UniCase::new(text.as_str()).to_folded_case(), text));
                    if set.len() > FILTER_OPTION_LIMIT {
                        set.pop_last();
                    }
                }
            }
        }
    }
    Ok(Value::Object(
        TEXT_FIELDS
            .into_iter()
            .zip(options)
            .map(|(name, set)| {
                (
                    name.into(),
                    Value::Array(set.into_iter().map(|(_, s)| Value::String(s)).collect()),
                )
            })
            .collect(),
    ))
}
