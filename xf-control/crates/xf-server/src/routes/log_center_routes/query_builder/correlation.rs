use super::*;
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

    unique
        .into_iter()
        .take(size)
        .map(|(src, _, _)| src)
        .collect()
}
