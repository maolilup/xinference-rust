use super::*;
#[derive(Default)]
struct MockEsState {
    auth_headers: Mutex<Vec<String>>,
    pit_opened: Mutex<usize>,
    pit_closed: Mutex<usize>,
    search_bodies: Mutex<Vec<Value>>,
    model_req_bodies: Mutex<Vec<Value>>,
}

#[tokio::test]
async fn all_five_es_log_endpoints_match_upstream_430_contracts() {
    let mock = Arc::new(MockEsState::default());

    let es_router = Router::new()
        .route(
            "/:index/_pit",
            post(
                |State(m): State<Arc<MockEsState>>,
                 AxumPath(index): AxumPath<String>,
                 headers: HeaderMap| async move {
                    assert_eq!(index, "xinference-logs-*");
                    if let Some(auth) =
                        headers.get(header::AUTHORIZATION).and_then(|v| v.to_str().ok())
                    {
                        m.auth_headers.lock().unwrap().push(auth.to_string());
                    }
                    *m.pit_opened.lock().unwrap() += 1;
                    Json(json!({ "id": "pit-1" }))
                },
            ),
        )
        .route(
            "/_pit",
            delete(|State(m): State<Arc<MockEsState>>| async move {
                *m.pit_closed.lock().unwrap() += 1;
                Json(json!({ "succeeded": true, "num_freed": 1 }))
            }),
        )
        .route(
            "/_search",
            post(|State(m): State<Arc<MockEsState>>, Json(body): Json<Value>| async move {
                m.search_bodies.lock().unwrap().push(body.clone());
                let size = body.get("size").and_then(Value::as_u64).unwrap_or(0);
                // Count query
                if size == 0 && body.get("track_total_hits") == Some(&json!(true)) {
                    let is_huge = body["query"]["bool"]["must"]
                        .as_array()
                        .and_then(|a| a.first())
                        .and_then(|v| v["bool"]["should"][0]["simple_query_string"]["query"].as_str())
                        == Some("HUGE");
                    let total = if is_huge { 120_000 } else { 3 };
                    return Json(json!({ "pit_id": "pit-2", "hits": { "total": { "value": total }, "hits": [] } }));
                }
                // Ascending reverse walk test when sort order is asc
                let order = body["sort"][0]["@timestamp"]["order"].as_str().unwrap_or("desc");
                if order == "asc" {
                    return Json(json!({
                        "pit_id": "pit-2",
                        "hits": {
                            "total": { "value": 3 },
                            "hits": [
                                { "_source": { "@timestamp": "2026-06-01T10:00:00Z", "message": "oldest" }, "sort": [1, 1] },
                                { "_source": { "@timestamp": "2026-06-01T11:00:00Z", "message": "middle" }, "sort": [2, 2] },
                            ]
                        }
                    }));
                }
                Json(json!({
                    "pit_id": "pit-2",
                    "hits": {
                        "total": { "value": 3 },
                        "hits": [
                            { "_source": { "@timestamp": "2026-06-01T12:00:00Z", "message": "newest" }, "sort": [3, 3] },
                        ]
                    }
                }))
            }),
        )
        .route(
            "/:index/_search",
            post(
                |State(m): State<Arc<MockEsState>>,
                 AxumPath(index): AxumPath<String>,
                 Json(body): Json<Value>| async move {
                    if index == "xinference-model-request-*" {
                        m.model_req_bodies.lock().unwrap().push(body.clone());
                        let req_id = body["query"]["bool"]["filter"][0]["term"]["request_id"]
                            .as_str()
                            .unwrap_or("");
                        if req_id == "missing-req" {
                            return (StatusCode::OK, Json(json!({ "hits": { "hits": [] } })));
                        }
                        if req_id == "no-body-field" {
                            return (
                                StatusCode::OK,
                                Json(json!({ "hits": { "hits": [{ "_source": { "request_id": req_id } }] } })),
                            );
                        }
                        return (
                            StatusCode::OK,
                            Json(json!({
                                "hits": {
                                    "hits": [{
                                        "_source": {
                                            "request_id": req_id,
                                            "event_type": "model_request_started",
                                            "endpoint": "/v1/chat/completions",
                                            "request_body": { "model": "qwen", "messages": [] }
                                        }
                                    }]
                                }
                            })),
                        );
                    }
                    assert_eq!(index, "xinference-logs-*");
                    m.search_bodies.lock().unwrap().push(body.clone());
                    // Nodes aggregation
                    if let Some(field) = body["aggs"]["nodes"]["terms"]["field"].as_str() {
                        if field == "address" {
                            return (
                                StatusCode::BAD_REQUEST,
                                Json(json!({ "error": "text field" })),
                            );
                        }
                        return (
                            StatusCode::OK,
                            Json(json!({
                                "aggregations": {
                                    "nodes": {
                                        "buckets": [
                                            {
                                                "key": "127.0.0.1:9997",
                                                "latest_identity": {
                                                    "hits": { "hits": [{ "_source": { "node_role": "supervisor" } }] }
                                                }
                                            },
                                            {
                                                "key": "127.0.0.1:10001",
                                                "latest_identity": {
                                                    "hits": { "hits": [{ "_source": { "log_type": "worker" } }] }
                                                }
                                            }
                                        ]
                                    }
                                }
                            })),
                        );
                    }
                    // Context query
                    if body["query"]["bool"]["filter"][0]["range"]["@timestamp"]
                        .get("lt")
                        .is_some()
                    {
                        return (
                            StatusCode::OK,
                            Json(json!({
                                "hits": {
                                    "hits": [
                                        { "_source": { "@timestamp": "2026-06-01T11:59:59Z", "message": "old-1" } },
                                        { "_source": { "@timestamp": "2026-06-01T11:59:58Z", "message": "old-2" } },
                                        { "_source": { "@timestamp": "2026-06-01T11:59:57Z", "message": "old-3" } }
                                    ]
                                }
                            })),
                        );
                    }
                    if body["query"]["bool"]["filter"][0]["range"]["@timestamp"]
                        .get("gt")
                        .is_some()
                    {
                        return (
                            StatusCode::OK,
                            Json(json!({
                                "hits": {
                                    "hits": [
                                        { "_source": { "@timestamp": "2026-06-01T12:00:01Z", "message": "new-1" } }
                                    ]
                                }
                            })),
                        );
                    }
                    // Correlated logs query
                    (
                        StatusCode::OK,
                        Json(json!({
                            "hits": {
                                "total": { "value": 3 },
                                "hits": [
                                    { "_index": "idx-1", "_id": "b", "_source": { "@timestamp": "2026-06-01T12:00:02Z", "message": "step-2" } },
                                    { "_index": "idx-1", "_id": "a", "_source": { "@timestamp": "2026-06-01T12:00:01Z", "message": "step-1" } },
                                    { "_index": "idx-1", "_id": "a", "_source": { "@timestamp": "2026-06-01T12:00:01Z", "message": "step-1-dup" } }
                                ]
                            }
                        })),
                    )
                },
            ),
        )
        .with_state(mock.clone());

    let es_base = spawn_mock_server(es_router).await;
    let env = HashMap::from([
        ("XINFERENCE_ES_URL", es_base.clone()),
        ("XINFERENCE_ES_AUTH", "ApiKey test-es-key".to_string()),
    ]);

    let temp = tempdir().unwrap();
    let (state, app) = build_app(&temp.path().join("home"), true, env);
    let (_admin_tok, viewer_tok, body_tok, api_key) = setup_users(&state);

    // 0. ui_config reports es_enabled = true
    let (status, ui) = call(
        &app,
        Method::GET,
        "/v1/cluster/ui_config",
        None,
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(ui["es_enabled"], true);

    // API key denied on logs endpoints
    let (status, _) = call(
        &app,
        Method::GET,
        "/v1/cluster/logs",
        Some(&api_key),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN);

    // 1. GET /v1/cluster/logs with repeated filters and reverse pagination
    let (status, body) = call(
        &app,
        Method::GET,
        "/v1/cluster/logs?q=hello&filters=%2Bnode:host-a&filters=-message:drop&size=2&page_from=1",
        Some(&viewer_tok),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["total"], 3);
    // Ascending results reversed back to descending order (middle, oldest)
    assert_eq!(body["hits"][0]["message"], "middle");
    assert_eq!(body["hits"][1]["message"], "oldest");
    assert_eq!(mock.auth_headers.lock().unwrap()[0], "ApiKey test-es-key");
    assert_eq!(*mock.pit_opened.lock().unwrap(), 1);
    assert_eq!(*mock.pit_closed.lock().unwrap(), 1);

    // Deep page > 50,000 from both ends -> 400 and still closes PIT
    let (status, body) = call(
        &app,
        Method::GET,
        "/v1/cluster/logs?q=HUGE&size=10&page_from=60000",
        Some(&viewer_tok),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(body["detail"].as_str().unwrap().contains("too far"));
    assert_eq!(*mock.pit_opened.lock().unwrap(), 2);
    assert_eq!(*mock.pit_closed.lock().unwrap(), 2);

    // Invalid size -> 422
    let (status, _) = call(
        &app,
        Method::GET,
        "/v1/cluster/logs?size=not-an-int",
        Some(&viewer_tok),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);

    // 2. GET /v1/cluster/logs/nodes (falls back from address 400 -> address.keyword)
    let (status, body) = call(
        &app,
        Method::GET,
        "/v1/cluster/logs/nodes",
        Some(&viewer_tok),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["node_field"], "address.keyword");
    assert_eq!(body["nodes"], json!(["127.0.0.1:9997", "127.0.0.1:10001"]));
    assert_eq!(body["node_roles"]["127.0.0.1:9997"], "supervisor");
    assert_eq!(body["node_roles"]["127.0.0.1:10001"], "worker");

    // 3. GET /v1/cluster/logs/context
    let (status, body) = call(
        &app,
        Method::GET,
        "/v1/cluster/logs/context",
        Some(&viewer_tok),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["detail"], "timestamp is required");

    let (status, body) = call(
        &app,
        Method::GET,
        "/v1/cluster/logs/context?timestamp=2026-06-01T12:00:00Z&size=2&node=127.0.0.1:9997&node_field=address",
        Some(&viewer_tok),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["anchor_timestamp"], "2026-06-01T12:00:00Z");
    assert_eq!(body["older"].as_array().unwrap().len(), 2);
    assert_eq!(body["has_more_older"], true);
    assert_eq!(body["newer"].as_array().unwrap().len(), 1);
    assert_eq!(body["has_more_newer"], false);

    // 4. GET /v1/cluster/logs/correlated
    let (status, _) = call(
        &app,
        Method::GET,
        "/v1/cluster/logs/correlated",
        Some(&viewer_tok),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);

    let (status, body) = call(
        &app,
        Method::GET,
        "/v1/cluster/logs/correlated?request_id=req-1&time_from=now-10d&time_to=now",
        Some(&viewer_tok),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(
        body["detail"],
        "Correlated log time range must not exceed 7 days"
    );

    let req_uuid = "12345678-1234-1234-1234-123456789abc";
    let (status, body) = call(
        &app,
        Method::GET,
        &format!("/v1/cluster/logs/correlated?request_id={req_uuid}&size=2"),
        Some(&viewer_tok),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["request_id"], req_uuid);
    assert_eq!(body["total"], 3);
    assert_eq!(body["truncated"], true);
    assert_eq!(body["hits"].as_array().unwrap().len(), 2);
    assert_eq!(body["hits"][0]["message"], "step-1");
    assert_eq!(body["hits"][1]["message"], "step-2");

    // 5. GET /v1/cluster/model-requests/:request_id/body
    // viewer only has logs:list -> 403
    let (status, _) = call(
        &app,
        Method::GET,
        "/v1/cluster/model-requests/req-42/body",
        Some(&viewer_tok),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN);

    // bodyreader has logs:list + model_requests:read_body -> 200
    let (status, body) = call(
        &app,
        Method::GET,
        "/v1/cluster/model-requests/req-42/body",
        Some(&body_tok),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["request_id"], "req-42");
    assert_eq!(body["request_body"]["model"], "qwen");

    // Missing or no body field -> 404
    for missing in ["missing-req", "no-body-field"] {
        let (status, body) = call(
            &app,
            Method::GET,
            &format!("/v1/cluster/model-requests/{missing}/body"),
            Some(&body_tok),
            Value::Null,
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND, "missing={missing}");
        assert_eq!(body["detail"], "Model request body not found");
    }
}
