use super::*;
#[tokio::test]
async fn check_grafana_enforces_admin_and_handles_health_responses() {
    let grafana_router = Router::new()
        .route(
            "/api/health",
            get(|| async { Json(json!({ "database": "ok", "version": "11.2.0" })) }),
        )
        .route(
            "/broken/api/health",
            get(|| async { (StatusCode::SERVICE_UNAVAILABLE, "down") }),
        );
    let grafana_base = spawn_mock_server(grafana_router).await;

    let temp = tempdir().unwrap();
    let (state, app) = build_app(&temp.path().join("home"), true, HashMap::new());
    let (admin_tok, viewer_tok, _, api_key) = setup_users(&state);

    let (status, _) = call(
        &app,
        Method::POST,
        "/v1/cluster/monitor_config/check-grafana",
        None,
        json!({ "grafana_url": grafana_base }),
    )
    .await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);

    for tok in [&viewer_tok, &api_key] {
        let (status, _) = call(
            &app,
            Method::POST,
            "/v1/cluster/monitor_config/check-grafana",
            Some(tok),
            json!({ "grafana_url": grafana_base }),
        )
        .await;
        assert_eq!(status, StatusCode::FORBIDDEN);
    }

    let (status, body) = call(
        &app,
        Method::POST,
        "/v1/cluster/monitor_config/check-grafana",
        Some(&admin_tok),
        json!({ "grafana_url": "/// " }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["ok"], false);

    let (status, body) = call(
        &app,
        Method::POST,
        "/v1/cluster/monitor_config/check-grafana",
        Some(&admin_tok),
        json!({ "grafana_url": "" }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(
        body,
        json!({ "ok": false, "error": "Grafana URL is empty" })
    );

    let (status, body) = call(
        &app,
        Method::POST,
        "/v1/cluster/monitor_config/check-grafana",
        Some(&admin_tok),
        json!({ "grafana_url": format!("{grafana_base}/") }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["ok"], true);
    assert_eq!(body["body"]["database"], "ok");

    let (status, body) = call(
        &app,
        Method::POST,
        "/v1/cluster/monitor_config/check-grafana",
        Some(&admin_tok),
        json!({ "grafana_url": format!("{grafana_base}/broken") }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["ok"], false);
    assert!(body["error"].as_str().unwrap_or("").contains("503"));
}

#[tokio::test]
async fn unconfigured_es_and_no_auth_body_guard_match_upstream() {
    let temp = tempdir().unwrap();
    let (_state, no_auth_app) = build_app(&temp.path().join("no-auth"), false, HashMap::new());

    let (status, ui) = call(
        &no_auth_app,
        Method::GET,
        "/v1/cluster/ui_config",
        None,
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(ui["es_enabled"], false);

    for uri in [
        "/v1/cluster/logs",
        "/v1/cluster/logs/nodes",
        "/v1/cluster/logs/context?timestamp=2026-06-01T12:00:00Z",
        "/v1/cluster/logs/correlated?request_id=req-1",
    ] {
        let (status, body) = call(&no_auth_app, Method::GET, uri, None, Value::Null).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "uri={uri}");
        assert_eq!(body["detail"], "Elasticsearch is not configured");
    }

    // Without auth enabled, model request body access MUST be 403 even before ES check.
    let (status, body) = call(
        &no_auth_app,
        Method::GET,
        "/v1/cluster/model-requests/req-1/body",
        None,
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    assert_eq!(body["detail"], "Request body access is disabled");
}
