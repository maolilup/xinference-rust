mod support;

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use axum::body::Body;
use axum::http::{header, Method, Request, StatusCode};
use axum::Router;
use chrono::{TimeDelta, Utc};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tempfile::tempdir;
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
const PASSWORD: &str = "AuditPassword123";

fn app(home: &Path, log_dir: &Path, auth_enabled: bool) -> (Arc<AppState>, Router) {
    let paths =
        ResolvedStatePaths::resolve_with_lookup(home, support::catalog_dir(), None, None, |key| {
            (key == "XINFERENCE_LOG_DIR").then(|| log_dir.to_string_lossy().into_owned())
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
            "4.2.0",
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
) -> (StatusCode, String, Value) {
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
    let id = response
        .headers()
        .get("x-request-id")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_owned();
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    let data =
        serde_json::from_slice(&bytes).unwrap_or_else(|_| json!(String::from_utf8_lossy(&bytes)));
    (status, id, data)
}

#[tokio::test]
async fn audit_search_authorization_and_safe_recording() {
    let temp = tempdir().unwrap();
    let log_dir = temp.path().join("custom-logs");
    let (state, app) = app(&temp.path().join("home"), &log_dir, true);
    let setup_token = state.auth.setup_token().unwrap().unwrap();
    state
        .auth
        .setup_admin(&setup_token, "auditor", PASSWORD)
        .unwrap();
    state
        .auth
        .create_user("reader", PASSWORD, &["models:read".into()])
        .unwrap();
    let reader_token = state.auth.login("reader", PASSWORD).unwrap().access_token;

    let (status, _, login) = call(
        &app,
        Method::POST,
        "/token",
        None,
        json!({"username":"auditor", "password":PASSWORD}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let admin = login["access_token"].as_str().unwrap();
    for route in ["/v1/audit/search", "/v1/audit/filter-options"] {
        let (status, _, _) = call(&app, Method::GET, route, None, Value::Null).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED, "{route}");
        let (status, _, _) = call(&app, Method::GET, route, Some(&reader_token), Value::Null).await;
        assert_eq!(status, StatusCode::FORBIDDEN, "{route}");
    }

    let (status, _, key) = call(
        &app,
        Method::POST,
        "/v1/admin/keys",
        Some(admin),
        json!({"name":"smoke-key"}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    let api_key = key["key"].as_str().unwrap();
    let (status, _, _) = call(
        &app,
        Method::GET,
        "/v1/audit/search",
        Some(api_key),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    let (status, _, launch) = call(&app, Method::POST, "/v1/models", Some(admin), json!({
        "model_uid":"audit-model","model_name":"qwen2.5-instruct","model_type":"LLM","model_engine":"vllm",
        "n_gpu":null,"adapter_mode":"mock","require_xinference_v420":false
    })).await;
    assert_eq!(status, StatusCode::OK, "{launch}");

    let request = json!({"model":"audit-model", "messages":[{"role":"user", "content":"private-prompt-fixture"}]});
    let (status, request_id, answer) = call(
        &app,
        Method::POST,
        "/v1/chat/completions",
        Some(api_key),
        request.clone(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{answer}");
    assert!(!request_id.is_empty());
    let (status, _, _) = call(
        &app,
        Method::POST,
        "/v1/chat/completions",
        Some("xf-invalid-audit-key"),
        request,
    )
    .await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    let (status, _, _) = call(
        &app,
        Method::DELETE,
        "/v1/models/audit-model",
        Some(admin),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    let (status, _, results) = call(
        &app,
        Method::GET,
        &format!("/v1/audit/search?request_id={request_id}"),
        Some(admin),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(results["total"], 1);
    let hit = &results["hits"][0];
    for (field, value) in [
        ("event_type", json!("api_call")),
        ("category", json!("inference")),
        ("auth_type", json!("api_key")),
        ("user", json!("auditor")),
        ("api_key_name", json!("smoke-key")),
        ("api_key_prefix", key["prefix"].clone()),
        ("model_id", json!("audit-model")),
        ("model_name", json!("qwen2.5-instruct")),
        ("model_type", json!("LLM")),
        ("endpoint", json!("/v1/chat/completions")),
        ("method", json!("POST")),
        ("status_code", json!(200)),
        ("status", json!("success")),
    ] {
        assert_eq!(hit[field], value, "{field}");
    }

    let (status, _, rejected) = call(
        &app,
        Method::GET,
        "/v1/audit/search?status=INVALID_KEY&category=INFERENCE",
        Some(admin),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(rejected["total"], 1);
    assert_eq!(rejected["hits"][0]["status_code"], 401);
    assert_eq!(rejected["hits"][0]["model_id"], "audit-model");
    assert_eq!(rejected["hits"][0]["model_name"], "qwen2.5-instruct");
    let (status, _, _) = call(
        &app,
        Method::GET,
        "/v1/audit/search?request_id=%20",
        Some(admin),
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);

    let file = fs::read_to_string(log_dir.join("audit.log")).unwrap();
    for secret in [
        PASSWORD,
        admin,
        api_key,
        "xf-invalid-audit-key",
        "private-prompt-fixture",
    ] {
        assert!(!file.contains(secret), "audit log exposed a fixture secret");
    }
    for line in file.lines() {
        let event: Value = serde_json::from_str(line).unwrap();
        assert!(!event["endpoint"]
            .as_str()
            .unwrap()
            .starts_with("/v1/audit/"));
    }
    assert!(file.contains("\"endpoint\":\"/v1/admin/keys\""));
    assert!(file.contains("\"auth_type\":\"none\""));
}

#[tokio::test]
async fn audit_local_history_filters_and_pagination() {
    let temp = tempdir().unwrap();
    let log_dir = temp.path().join("logs");
    fs::create_dir(&log_dir).unwrap();
    let current = Utc::now();
    let previous = current - TimeDelta::hours(2);
    let id = "5e9010d2-1e4a-4c30-ad9f-184a88794782";
    let entries = [
        json!({"@timestamp":current.to_rfc3339(), "user":"Bob", "status":"success", "category":"inference"}),
        json!({"@timestamp":previous.to_rfc3339(), "user":"ALICE", "status":"error", "category":"INFERENCE","request_id":format!("xinf-{id}")}),
    ];
    fs::write(
        log_dir.join("audit.log"),
        format!("{}\nnull\n{{malformed\n", entries[0]),
    )
    .unwrap();
    fs::write(
        log_dir.join("audit.log.2026-11-29.1"),
        format!("{}\n", entries[1]),
    )
    .unwrap();
    let (_, app) = app(&temp.path().join("home"), &log_dir, false);

    let (status, response_id, _) = call(&app, Method::GET, "/v1/models", None, Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(response_id.len(), 36);

    let (status, _, defaults) =
        call(&app, Method::GET, "/v1/audit/search", None, Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(defaults["hits"], json!([entries[0]]));
    let (_, _, page) = call(&app, Method::GET, "/v1/audit/search?time_from=now-1d&category=inference&status=SUCCESS,error&page_from=1&size=1", None, Value::Null).await;
    assert_eq!(page, json!({"hits":[entries[1]],"total":2}));
    let (_, _, correlated) = call(
        &app,
        Method::GET,
        &format!("/v1/audit/search?time_from=now-1d&request_id={id}&user=lic"),
        None,
        Value::Null,
    )
    .await;
    assert_eq!(correlated["hits"], json!([entries[1]]));
    let (_, _, filters) = call(
        &app,
        Method::GET,
        "/v1/audit/filter-options?time_from=now-1d",
        None,
        Value::Null,
    )
    .await;
    assert_eq!(
        filters,
        json!({"user":["ALICE","Bob"],"api_key_name":[],"model_id":[],"model_name":[],"client_ip":[]})
    );
}

#[tokio::test]
async fn audit_search_keeps_stable_ties_and_python_slice_indices() {
    let temp = tempdir().unwrap();
    let log_dir = temp.path().join("logs");
    fs::create_dir(&log_dir).unwrap();
    fs::write(
        log_dir.join("audit.log"),
        concat!(
            "{\"@timestamp\":\"2026-01-01\",\"user\":\"older\"}\n",
            "{\"@timestamp\":\"2026-04-01\",\"user\":\"first tie\"}\n",
            "{\"@timestamp\":\"2026-05-01\",\"user\":\"newest\"}\n",
        ),
    )
    .unwrap();
    fs::write(
        log_dir.join("audit.log.2025-01-01.1"),
        concat!(
            "{\"@timestamp\":\"2026-04-01\",\"user\":\"second tie\"}\n",
            "{\"user\":\"undated\"}\n",
        ),
    )
    .unwrap();
    let (_, app) = app(&temp.path().join("home"), &log_dir, false);

    for (page_from, size, expected) in [
        (1, 2, vec!["first tie", "second tie"]),
        (-3, 2, vec!["second tie", "older"]),
        (0, -1, vec!["newest", "first tie", "second tie", "older"]),
        (0, 0, vec![]),
        (i64::MAX, i64::MAX, vec![]),
    ] {
        let (status, _, page) = call(
            &app,
            Method::GET,
            &format!(
                "/v1/audit/search?time_from=invalid&time_to=invalid&page_from={page_from}&size={size}"
            ),
            None,
            Value::Null,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(page["total"], 5);
        let users: Vec<_> = page["hits"]
            .as_array()
            .unwrap()
            .iter()
            .map(|event| event["user"].as_str().unwrap())
            .collect();
        assert_eq!(users, expected, "{page_from}, {size}");
    }
}

#[tokio::test]
async fn audit_routes_keep_empty_fallback_for_an_unreadable_active_log() {
    let temp = tempdir().unwrap();
    let log_dir = temp.path().join("logs");
    let active = log_dir.join("audit.log");
    fs::create_dir_all(&active).unwrap();
    fs::write(
        log_dir.join("audit.log.2026-05-01.1"),
        "{\"@timestamp\":\"2026-05-01\",\"user\":\"archive\"}\n",
    )
    .unwrap();
    let (_, app) = app(&temp.path().join("home"), &log_dir, false);

    let (status, _, search) = call(
        &app,
        Method::GET,
        "/v1/audit/search?time_from=2026-05-01",
        None,
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(search, json!({"hits": [], "total": 0}));
    let (status, _, filters) = call(
        &app,
        Method::GET,
        "/v1/audit/filter-options?time_from=2026-05-01",
        None,
        Value::Null,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        filters,
        json!({"user":[],"api_key_name":[],"model_id":[],"model_name":[],"client_ip":[]})
    );
}
