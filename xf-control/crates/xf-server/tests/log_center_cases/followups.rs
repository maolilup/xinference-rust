use super::*;
use tokio::{
    sync::Notify,
    time::{timeout, Duration},
};

#[tokio::test]
async fn grafana_redirect_and_invalid_field() {
    let url = spawn_mock_server(Router::new().route(
        "/api/health",
        get(|| async { (StatusCode::FOUND, Json(json!({"database":"ok"}))) }),
    ))
    .await;
    let home = tempdir().unwrap();
    let (_, app) = build_app(home.path(), false, HashMap::new());
    let path = "/v1/cluster/monitor_config/check-grafana";
    let (status, reply) = call(&app, Method::POST, path, None, json!({"grafana_url":url})).await;
    assert_eq!(status, 200);
    assert_eq!(reply["ok"], false);
    for (body, kind) in [
        (json!({}), "missing"),
        (json!({"grafana_url":1}), "string_type"),
    ] {
        let (status, reply) = call(&app, Method::POST, path, None, body).await;
        assert_eq!(status, 422);
        assert_eq!(reply["detail"][0]["loc"], json!(["body", "grafana_url"]));
        assert_eq!(reply["detail"][0]["type"], kind);
    }
}

#[tokio::test]
async fn audit_index_and_mapping_groups() {
    let url = spawn_mock_server(
        Router::new()
            .route(
                "/audit-custom/_pit",
                post(|| async { Json(json!({"id":"v1"})) }),
            )
            .route("/_pit", delete(|| async { Json(json!({})) }))
            .route(
                "/_search",
                post(|Json(b): Json<Value>| async move {
                    assert!(b["query"].to_string().contains("*alice*"));
                    if b["size"] == 0 {
                        Json(json!({"hits":{"total":{"value":1},"hits":[]}}))
                    } else {
                        Json(json!({"hits":{"hits":[{"_source":{"user":"Alice"}}]}}))
                    }
                }),
            )
            .route(
                "/audit-custom/_field_caps",
                post(|| async {
                    Json(json!({"indices":["old","new"],"fields":{
                        "user":{"keyword":{"indices":["old"],"aggregatable":true}},
                        "user.keyword":{"keyword":{"indices":["new"],"aggregatable":true}}
                    }}))
                }),
            )
            .route(
                "/:index/_search",
                post(
                    |AxumPath(index): AxumPath<String>, Json(b): Json<Value>| async move {
                        assert_eq!(
                            b["aggs"]["user"]["terms"]["field"],
                            if index == "old" {
                                "user"
                            } else {
                                "user.keyword"
                            }
                        );
                        Json(json!({"aggregations":{"user":{"buckets":[{"key":index}]}}}))
                    },
                ),
            ),
    )
    .await;
    let home = tempdir().unwrap();
    let (_, app) = build_app(
        home.path(),
        false,
        HashMap::from([
            ("XINFERENCE_ES_URL", url),
            ("XINFERENCE_AUDIT_ES_INDEX", "audit-custom".into()),
        ]),
    );
    let (code, reply) = call(
        &app,
        Method::GET,
        "/v1/audit/search?user=alice",
        None,
        Value::Null,
    )
    .await;
    assert_eq!(code, 200, "{reply}");
    assert_eq!(reply, json!({"hits":[{"user":"Alice"}],"total":1}));
    let (code, reply) = call(
        &app,
        Method::GET,
        "/v1/audit/filter-options",
        None,
        Value::Null,
    )
    .await;
    assert_eq!(code, 200, "{reply}");
    assert_eq!(reply["user"], json!(["new", "old"]));
}

#[tokio::test]
async fn bad_es_payloads_and_date_only_bounds() {
    let url = spawn_mock_server(Router::new().route(
        "/:index/_search",
        post(|Json(b): Json<Value>| async move {
            if b.get("aggs").is_some() {
                "not-json"
            } else {
                r#"{"hits":{"total":1}}"#
            }
        }),
    ))
    .await;
    let home = tempdir().unwrap();
    let (_, app) = build_app(
        home.path(),
        false,
        HashMap::from([("XINFERENCE_ES_URL", url)]),
    );
    for path in [
        "/v1/cluster/logs/nodes",
        "/v1/cluster/logs/correlated?request_id=req-1&time_from=2027-01-01&time_to=2027-01-02",
    ] {
        let (code, reply) = call(&app, Method::GET, path, None, Value::Null).await;
        assert_eq!(code, 502, "{path} {reply}");
    }
}

#[tokio::test]
async fn cancellation_closes_latest_pit() {
    let entered = Arc::new(Notify::new());
    let closed = Arc::new(Notify::new());
    let (signal, done) = (entered.clone(), closed.clone());
    let url = spawn_mock_server(
        Router::new()
            .route(
                "/:index/_pit",
                post(|| async { Json(json!({"id":"initial"})) }),
            )
            .route(
                "/_search",
                post(move |Json(b): Json<Value>| async move {
                    if b["size"] == 0 {
                        return Json(json!({"pit_id":"updated","hits":{"total":1,"hits":[]}}));
                    }
                    signal.notify_one();
                    std::future::pending().await
                }),
            )
            .route(
                "/_pit",
                delete(move |Json(b): Json<Value>| async move {
                    assert_eq!(b["id"], "updated");
                    done.notify_one();
                    Json(json!({}))
                }),
            ),
    )
    .await;
    let home = tempdir().unwrap();
    let (_, app) = build_app(
        home.path(),
        false,
        HashMap::from([("XINFERENCE_ES_URL", url)]),
    );
    let task = tokio::spawn(async move {
        call(&app, Method::GET, "/v1/cluster/logs", None, Value::Null).await
    });
    timeout(Duration::from_secs(4), entered.notified())
        .await
        .unwrap();
    task.abort();
    assert!(task.await.unwrap_err().is_cancelled());
    timeout(Duration::from_secs(4), closed.notified())
        .await
        .unwrap();
}

#[tokio::test]
async fn captured_event_to_private_body_query() {
    let home = tempdir().unwrap();
    let file = home.path().join("private.jsonl");
    let input = file.clone();
    let url = spawn_mock_server(Router::new().route(
        "/private-events/_search",
        post(move |Json(q): Json<Value>| async move {
            let data = std::fs::read_to_string(&input).unwrap();
            let first: Value = serde_json::from_str(data.lines().next().unwrap()).unwrap();
            assert!(q
                .to_string()
                .contains(first["request_id"].as_str().unwrap()));
            Json(json!({"hits":{"hits":[{"_source":first}]}}))
        }),
    ))
    .await;
    let (state, app) = build_app(
        home.path(),
        true,
        HashMap::from([
            ("XINFERENCE_ES_URL", url),
            ("XINFERENCE_MODEL_REQUEST_ES_INDEX", "private-events".into()),
            ("XINFERENCE_MODEL_REQUEST_LOG_ENABLED", "true".into()),
            (
                "XINFERENCE_MODEL_REQUEST_LOG_FILE",
                file.display().to_string(),
            ),
        ]),
    );
    let (admin, viewer, reader, _) = setup_users(&state);
    let payload=json!({"model":"absent","messages":[{"role":"user","content":"test"}],"extra_body":{"cache_salt":"sensitive"}}).to_string();
    let request = Request::post("/v1/chat/completions")
        .header(header::AUTHORIZATION, format!("Bearer {admin}"))
        .header(header::CONTENT_TYPE, "application/json")
        .header(header::CONTENT_LENGTH, payload.len())
        .body(Body::from(payload))
        .unwrap();
    let response = app.clone().oneshot(request).await.unwrap();
    let id = response.headers()["x-request-id"].to_str().unwrap();
    let data = std::fs::read_to_string(file).unwrap();
    assert!(!data.contains("sensitive") && !data.contains(&admin));
    let events = data
        .lines()
        .map(|s| serde_json::from_str::<Value>(s).unwrap())
        .collect::<Vec<_>>();
    assert_eq!(events.len(), 2);
    assert_eq!(events[0]["event"], "model_request_started");
    assert_eq!(events[1]["event"], "model_request_failed");
    assert!(events.iter().all(|e| e["request_id"] == id));
    let path = format!("/v1/cluster/model-requests/{id}/body");
    assert_eq!(
        call(&app, Method::GET, &path, Some(&viewer), Value::Null)
            .await
            .0,
        403
    );
    let (code, body) = call(&app, Method::GET, &path, Some(&reader), Value::Null).await;
    assert_eq!(code, 200, "{body}");
    assert_eq!(
        body["request_body"]["extra_body"]["cache_salt"],
        "<redacted>"
    );
}

#[tokio::test]
async fn log_guard_denied_and_default_off() {
    for enabled in [false, true] {
        let home = tempdir().unwrap();
        let mut vars = HashMap::new();
        if enabled {
            vars.insert("XINFERENCE_MODEL_REQUEST_LOG_ENABLED", "true".into());
        }
        let (state, app) = build_app(home.path(), true, vars);
        let setup = state.auth.setup_token().unwrap().unwrap();
        state.auth.setup_admin(&setup, "admin", PASSWORD).unwrap();
        let body=json!({"model":"private-model","messages":[{"role":"user","content":"private-message"}]}).to_string();
        let response = app
            .oneshot(
                Request::post("/v1/chat/completions")
                    .header(header::CONTENT_TYPE, "application/json")
                    .header(header::CONTENT_LENGTH, body.len())
                    .body(Body::from(body))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), 401);
        let path = &state.paths.model_request_log.file;
        assert_eq!(path.exists(), enabled);
        if enabled {
            let data = std::fs::read_to_string(path).unwrap();
            let record: Value = serde_json::from_str(&data).unwrap();
            assert_eq!(record["status_code"], 401);
            assert_eq!(record["event_type"], "model_request_failed");
            assert!(!data.contains("private-message") && !data.contains("request_body"));
        }
    }
}
