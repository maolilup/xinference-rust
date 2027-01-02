mod support;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use axum::body::Body;
use axum::extract::{Path as AxumPath, State};
use axum::http::{header, HeaderMap, Method, Request, StatusCode};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tempfile::tempdir;
use tokio::net::TcpListener;
use tower::ServiceExt;
use xf_config::{AbiBaseConfig, AuthRuntimeConfig, IpcRuntimeConfig, ResolvedStatePaths};
use xf_registry::RegistryFacade;
use xf_runtime::{AutostartScheduler, DownloadManager, MaintenanceService, ReplicaSupervisor};
use xf_server::{
    build_router, AppState, BenchmarkService, MetricsRegistry, OidcService, OpsService,
};
use xf_store::{
    AuthFacade, FavoritesStore, LaunchHistoryStore, MonitorConfigStore, SystemSettingsStore,
};

const ADDRESS: &str = "127.0.0.1:19997";
const PASSWORD: &str = "LogCenterPass123";

fn build_app(
    home: &Path,
    auth_enabled: bool,
    env: HashMap<&'static str, String>,
) -> (Arc<AppState>, Router) {
    let paths =
        ResolvedStatePaths::resolve_with_lookup(home, support::catalog_dir(), None, None, |key| {
            env.get(key).cloned()
        });
    let auth = AuthFacade::open(&paths, AuthRuntimeConfig::from_env(auth_enabled)).unwrap();
    let registry = RegistryFacade::load(&paths).unwrap();
    let history = Arc::new(LaunchHistoryStore::open(&paths.launch_history_db).unwrap());
    let settings = Arc::new(SystemSettingsStore::open(&paths.system_settings_file).unwrap());
    let venv = support::v420_venv();
    let abi = AbiBaseConfig::from_env(PathBuf::from(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../python"
    )))
    .with_abi_base("3.12", vec![venv.join("Lib/site-packages")]);
    let supervisor = Arc::new(
        ReplicaSupervisor::new(
            abi,
            IpcRuntimeConfig::default(),
            paths.xinference_home.clone(),
            None,
            paths.writable_cache_dir.clone(),
            paths.writable_virtualenv_dir.clone(),
            Some(venv),
        )
        .with_test_adapter_overrides(true)
        .with_auto_create_venv(false)
        .with_host_gpus(vec![]),
    );
    let (shutdown_tx, _) = tokio::sync::watch::channel(false);
    let state = Arc::new(AppState {
        favorites: FavoritesStore::open(&paths.auth_db).unwrap(),
        monitor_config: Arc::new(MonitorConfigStore::open(&paths.monitor_config_db).unwrap()),
        metrics: MetricsRegistry::new(),
        ops: OpsService::open(
            &paths,
            ADDRESS,
            "4.3.0",
            settings.clone(),
            supervisor.clone(),
        )
        .unwrap(),
        oidc: OidcService::new(),
        benchmarks: BenchmarkService::open(paths.benchmark_dir(), None).unwrap(),
        autostart: Arc::new(AutostartScheduler::new(supervisor.clone(), history.clone())),
        downloads: Arc::new(
            DownloadManager::open(&paths.download_tasks_db, &paths.writable_cache_dir, ADDRESS)
                .unwrap(),
        ),
        maintenance: Arc::new(MaintenanceService::new(
            paths.writable_virtualenv_dir.clone(),
            None,
            paths.writable_cache_dir.clone(),
            None,
            paths.xinference_home.clone(),
            ADDRESS.into(),
        )),
        paths,
        auth,
        history,
        settings,
        supervisor,
        registry,
        shutdown_tx,
        started_at: Instant::now(),
        bind_addr: ADDRESS.into(),
    });
    (state.clone(), build_router(state))
}

async fn call(
    app: &Router,
    method: Method,
    uri: &str,
    bearer: Option<&str>,
    body: Value,
) -> (StatusCode, Value) {
    let mut request = Request::builder().method(method).uri(uri);
    if let Some(token) = bearer {
        request = request.header(header::AUTHORIZATION, format!("Bearer {token}"));
    }
    let body = if body.is_null() {
        Body::empty()
    } else {
        request = request.header(header::CONTENT_TYPE, "application/json");
        Body::from(body.to_string())
    };
    let response = app
        .clone()
        .oneshot(request.body(body).unwrap())
        .await
        .unwrap();
    let status = response.status();
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    let data =
        serde_json::from_slice(&bytes).unwrap_or_else(|_| json!(String::from_utf8_lossy(&bytes)));
    (status, data)
}

fn setup_users(state: &AppState) -> (String, String, String, String) {
    let setup_token = state.auth.setup_token().unwrap().unwrap();
    let admin_user = state
        .auth
        .setup_admin(&setup_token, "admin", PASSWORD)
        .unwrap();
    let admin_tok = state.auth.login("admin", PASSWORD).unwrap().access_token;

    state
        .auth
        .create_user("viewer", PASSWORD, &["logs:list".to_string()])
        .unwrap();
    let viewer_tok = state.auth.login("viewer", PASSWORD).unwrap().access_token;

    state
        .auth
        .create_user(
            "bodyreader",
            PASSWORD,
            &[
                "logs:list".to_string(),
                "model_requests:read_body".to_string(),
            ],
        )
        .unwrap();
    let body_tok = state
        .auth
        .login("bodyreader", PASSWORD)
        .unwrap()
        .access_token;

    let created_key = state
        .auth
        .create_api_key_for_user(
            admin_user.0,
            Some("readonly-key"),
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();

    (admin_tok, viewer_tok, body_tok, created_key.key)
}

async fn spawn_mock_server(router: Router) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });
    format!("http://{addr}")
}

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
    assert_eq!(body, json!({ "ok": false, "error": "Grafana URL is empty" }));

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

    let (status, ui) = call(&no_auth_app, Method::GET, "/v1/cluster/ui_config", None, Value::Null).await;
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
    let (status, ui) = call(&app, Method::GET, "/v1/cluster/ui_config", None, Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(ui["es_enabled"], true);

    // API key denied on logs endpoints
    let (status, _) = call(&app, Method::GET, "/v1/cluster/logs", Some(&api_key), Value::Null).await;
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
    assert_eq!(body["detail"], "Correlated log time range must not exceed 7 days");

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
