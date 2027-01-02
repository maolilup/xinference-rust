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
