mod support;

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::http::{header, Method, Request, StatusCode};
use axum::response::Html;
use axum::routing::get;
use axum::Router;
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tempfile::tempdir;
use tokio::net::TcpListener;
use tower::ServiceExt;
use xf_config::{AbiBaseConfig, AuthRuntimeConfig, IpcRuntimeConfig, ResolvedStatePaths};
use xf_registry::RegistryFacade;
use xf_runtime::local_worker::{LocalWorker, WorkerArtifact};
use xf_runtime::{AutostartScheduler, DownloadManager, MaintenanceService, ReplicaSupervisor};
use xf_server::routes::cluster_routes::CONTRACT_VERSION;
use xf_server::{
    build_router, AppState, BenchmarkService, MetricsRegistry, OidcService, OpsService,
};
use xf_store::{
    AuthFacade, FavoritesStore, LaunchHistoryStore, MonitorConfigStore, SystemSettingsStore,
};

const WORKSPACE_ROOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../..");

async fn read_body_text(resp: axum::response::Response) -> (StatusCode, String, Option<String>) {
    let status = resp.status();
    let ctype = resp
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .map(String::from);
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, String::from_utf8_lossy(&bytes).into_owned(), ctype)
}

async fn read_json(resp: axum::response::Response) -> (StatusCode, Value) {
    let (status, text, _) = read_body_text(resp).await;
    let v = if text.is_empty() {
        Value::Null
    } else {
        serde_json::from_str(&text).unwrap_or_else(|_| json!({ "raw": text }))
    };
    (status, v)
}

fn build_test_state(
    home: &Path,
    auth_enabled: bool,
    oidc: Arc<OidcService>,
) -> (Arc<AppState>, Router, String) {
    let paths =
        ResolvedStatePaths::resolve_with_lookup(home, support::catalog_dir(), None, None, |_| None);
    let auth = AuthFacade::open(&paths, AuthRuntimeConfig::from_env(auth_enabled)).unwrap();
    let setup_tok = auth.setup_token().unwrap().unwrap_or_default();
    let favorites = FavoritesStore::open(&paths.auth_db).unwrap();
    let history = Arc::new(LaunchHistoryStore::open(&paths.launch_history_db).unwrap());
    let settings = Arc::new(SystemSettingsStore::open(&paths.system_settings_file).unwrap());
    let monitor_config = Arc::new(MonitorConfigStore::open(&paths.monitor_config_db).unwrap());
    let metrics = MetricsRegistry::new();
    let registry = RegistryFacade::load(&paths).unwrap();

    let venv = support::v420_venv();
    let abi_cfg = AbiBaseConfig::from_env(PathBuf::from(WORKSPACE_ROOT).join("python"))
        .with_abi_base("3.12", vec![venv.join("Lib/site-packages")]);
    let supervisor = Arc::new(
        ReplicaSupervisor::new(
            abi_cfg,
            IpcRuntimeConfig::default(),
            paths.xinference_home.clone(),
            paths.cache_dir.clone(),
            paths.writable_cache_dir.clone(),
            paths.writable_virtualenv_dir.clone(),
            Some(venv),
        )
        .with_test_adapter_overrides(true)
        .with_auto_create_venv(false)
        .with_system_settings(settings.clone())
        .with_local_worker(Arc::new(LocalWorker::new(
            WorkerArtifact {
                executable: PathBuf::from(env!("CARGO_BIN_EXE_xf-server")),
                version: CONTRACT_VERSION.into(),
            },
            IpcRuntimeConfig::default().hello_timeout_ms,
            IpcRuntimeConfig::default().shutdown_grace_ms,
        )))
        .with_host_gpus(vec!["0".to_string()]),
    );
    let autostart = Arc::new(AutostartScheduler::new(supervisor.clone(), history.clone()));
    let downloads = Arc::new(
        DownloadManager::open(
            &paths.download_tasks_db,
            &paths.writable_cache_dir,
            "127.0.0.1:19997",
        )
        .unwrap(),
    );
    let maintenance = Arc::new(MaintenanceService::new(
        paths.writable_virtualenv_dir.clone(),
        None,
        paths.writable_cache_dir.clone(),
        None,
        paths.xinference_home.clone(),
        "127.0.0.1:19997".to_string(),
    ));
    let ops = OpsService::open(
        &paths,
        "127.0.0.1:19997",
        CONTRACT_VERSION,
        settings.clone(),
        supervisor.clone(),
    )
    .unwrap();
    let benchmarks = BenchmarkService::open(paths.benchmark_dir(), None).unwrap();
    let (shutdown_tx, _shutdown_rx) = tokio::sync::watch::channel(false);

    let state = Arc::new(AppState {
        paths,
        auth,
        favorites,
        history,
        settings,
        monitor_config,
        metrics,
        ops,
        oidc,
        benchmarks,
        registry,
        supervisor,
        autostart,
        downloads,
        maintenance,
        shutdown_tx,
        started_at: Instant::now(),
        bind_addr: "127.0.0.1:19997".to_string(),
    });
    let app = build_router(state.clone());
    (state, app, setup_tok)
}

async fn send_req(
    app: &Router,
    method: Method,
    uri: &str,
    bearer: Option<&str>,
    body: Option<Value>,
) -> (StatusCode, Value) {
    let mut b = Request::builder().method(method).uri(uri);
    if let Some(tok) = bearer {
        b = b.header(header::AUTHORIZATION, format!("Bearer {tok}"));
    }
    let req_body = match body {
        Some(v) => {
            b = b.header(header::CONTENT_TYPE, "application/json");
            Body::from(v.to_string())
        }
        None => Body::empty(),
    };
    let resp = app
        .clone()
        .oneshot(b.body(req_body).unwrap())
        .await
        .unwrap();
    read_json(resp).await
}

#[tokio::test]
async fn cluster_info_uses_registered_single_node_address_and_detailed_telemetry() {
    let tmp = tempdir().unwrap();
    let (state, app, _) = build_test_state(tmp.path(), false, OidcService::new());
    let (status, basic) = send_req(&app, Method::GET, "/v1/cluster/info", None, None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(basic[0]["ip_address"], state.bind_addr);
    assert_eq!(basic[1]["ip_address"], state.bind_addr);
    assert_eq!(basic[0]["gpu_count"], 0);
    assert!(basic[0].get("cpu_available").is_none());

    let details_path = "/v1/cluster/info?detailed=true";
    let (status, detailed) = send_req(&app, Method::GET, details_path, None, None).await;
    assert_eq!(status, StatusCode::OK);
    for node in detailed.as_array().unwrap() {
        assert_eq!(node["ip_address"], state.bind_addr);
        assert!(node["cpu_available"].is_number());
        assert!(node["mem_available"].is_u64());
        assert!(node["gpu_vram_total"].is_u64());
        assert!(node["gpu_vram_available"].is_u64());
    }
    assert_eq!(detailed[1]["software_version"], CONTRACT_VERSION);
    let (status, ui_config) = send_req(&app, Method::GET, "/v1/cluster/ui_config", None, None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(ui_config["es_enabled"], false);
}

#[tokio::test]
async fn runtime_log_route_drains_retained_archives_before_the_active_file() {
    let tmp = tempdir().unwrap();
    let home = tmp.path().join("xf-runtime-log-home");
    let (state, app, _) = build_test_state(&home, false, OidcService::new());
    let dir = &state.paths.log_dir;
    let active = dir.join("runtime.log");
    let first_archive = dir.join("runtime.log.2026-09-27.1");
    let second_archive = dir.join("runtime.log.2026-09-27.2");
    let endpoint = "/v1/cluster/runtime-logs";
    fs::create_dir_all(dir).unwrap();
    fs::write(&active, "first\n").unwrap();
    let (status, sources) = send_req(
        &app,
        Method::GET,
        "/v1/cluster/runtime-logs/sources",
        None,
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(sources["sources"], json!([{
        "id": "local", "label": "Local", "role": "local", "node_name": state.bind_addr,
    }]));
    let (status, first) = send_req(&app, Method::GET, endpoint, None, None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(first["text"], "first\n");
    assert_eq!(first["has_more"], false);

    fs::rename(&active, &first_archive).unwrap();
    fs::write(&first_archive, "first\nlast old line\n").unwrap();
    fs::write(&active, "intermediate line\n").unwrap();
    fs::rename(&active, &second_archive).unwrap();
    fs::write(&active, "active line\n").unwrap();

    let mut cursor = first["cursor"].as_str().unwrap().to_owned();
    for (text, more) in [
        ("last old line\n", true),
        ("intermediate line\n", true),
        ("active line\n", false),
    ] {
        let (status, page) = send_req(
            &app,
            Method::GET,
            &format!("{endpoint}?cursor={cursor}"),
            None,
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(page["text"], text);
        assert_eq!(page["reset"], false);
        assert_eq!(page["has_more"], more);
        cursor = page["cursor"].as_str().unwrap().to_owned();
    }
}

#[tokio::test]
async fn runtime_log_route_reports_collector_failure_even_when_history_is_readable() {
    let tmp = tempdir().unwrap();
    let (state, app, _) = build_test_state(tmp.path(), false, OidcService::new());
    fs::create_dir_all(&state.paths.log_dir).unwrap();
    fs::write(state.paths.log_dir.join("runtime.log"), "history\n").unwrap();
    let app = app.layer(axum::Extension(
        xf_server::runtime_log::RuntimeLogHealth::default(),
    ));
    let (status, response) =
        send_req(&app, Method::GET, "/v1/cluster/runtime-logs", None, None).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(response, json!({"detail": "Runtime logs are unavailable"}));
}

async fn mock_pypi_simple() -> Html<&'static str> {
    Html(
        r#"<!DOCTYPE html>
<html><body>
<a href="xinference-4.2.0-py3-none-any.whl">xinference-4.2.0-py3-none-any.whl</a>
<a href="xinference-4.3.0-py3-none-any.whl">xinference-4.3.0-py3-none-any.whl</a>
<a href="xinference-4.4.0rc1-py3-none-any.whl">xinference-4.4.0rc1-py3-none-any.whl</a>
</body></html>"#,
    )
}

#[tokio::test]
async fn p3_monitoring_metrics_and_managed_single_node_ops_contracts() {
    let tmp = tempdir().unwrap();
    let home = tmp.path().join("xf-p3-home");
    fs::create_dir_all(&home).unwrap();
    let worker_journal = home.join("worker-relaunches.json");
    fs::write(
        &worker_journal,
        json!({
            "version": 1,
            "operations": {
                "upstream-operation": {
                    "operation_id": "upstream-operation",
                    "source_worker": "127.0.0.1:19997",
                    "source_incarnation": "upstream-source",
                    "target_worker": "127.0.0.1:20000",
                    "target_incarnation": "upstream-target",
                    "python_executable": null,
                    "status": "succeeded",
                    "created_at": 1.0,
                    "finished_at": 2.0
                },
                "legacy-operation": {
                    "operation_id": "legacy-operation",
                    "request_id": "wk-1",
                    "source_worker": "127.0.0.1:19997",
                    "source_pid": 123,
                    "source_version": "4.2.0",
                    "requested_version": "4.3.0",
                    "status": "starting",
                    "created_at": 3.0
                }
            }
        })
        .to_string(),
    )
    .unwrap();
    let (state, app, setup_tok) = build_test_state(&home, true, OidcService::new());

    // Setup + login admin
    let (st_setup, _) = send_req(
        &app,
        Method::POST,
        "/v1/admin/setup",
        None,
        Some(json!({
            "setup_token": setup_tok,
            "username": "admin",
            "password": "AdminPassword123"
        })),
    )
    .await;
    assert_eq!(st_setup, StatusCode::CREATED);
    let (st_login, body_login) = send_req(
        &app,
        Method::POST,
        "/token",
        None,
        Some(json!({
            "username": "admin",
            "password": "AdminPassword123"
        })),
    )
    .await;
    assert_eq!(st_login, StatusCode::OK);
    let jwt = body_login["access_token"].as_str().unwrap().to_string();

    // 1. monitor_config.db CRUD + public ui_config + reopen persistence
    let (st_unauth, _) =
        send_req(&app, Method::GET, "/v1/cluster/monitor_config", None, None).await;
    assert_eq!(st_unauth, StatusCode::UNAUTHORIZED);

    let (st_ui0, ui0) = send_req(&app, Method::GET, "/v1/cluster/ui_config", None, None).await;
    assert_eq!(st_ui0, StatusCode::OK);
    assert_eq!(ui0["auth_advanced"], true);
    assert_eq!(ui0["es_enabled"], false);
    assert_eq!(ui0["grafana_dashboard_uid"], "xinference-overview");

    let (st_put_mon, _) = send_req(
        &app,
        Method::PUT,
        "/v1/cluster/monitor_config",
        Some(&jwt),
        Some(json!({
            "grafana_url": "http://grafana.p3.test:3000",
            "grafana_datasource": "prom-p3",
            "cluster_name": "p3-cluster",
            "grafana_dashboards": { "gpu": "gpu-p3-uid" }
        })),
    )
    .await;
    assert_eq!(st_put_mon, StatusCode::OK);

    let (st_mon, mon) = send_req(
        &app,
        Method::GET,
        "/v1/cluster/monitor_config",
        Some(&jwt),
        None,
    )
    .await;
    assert_eq!(st_mon, StatusCode::OK);
    assert_eq!(mon["grafana_url"], "http://grafana.p3.test:3000");
    assert_eq!(mon["grafana_alert_datasource"], "prom-p3");
    assert_eq!(mon["sources"]["grafana_url"], "db");

    let (st_ui1, ui1) = send_req(&app, Method::GET, "/v1/cluster/ui_config", None, None).await;
    assert_eq!(st_ui1, StatusCode::OK);
    assert_eq!(ui1["cluster_name"], "p3-cluster");
    assert_eq!(ui1["grafana_dashboards"]["gpu"], "gpu-p3-uid");
    assert!(ui1["grafana_dashboards_configured"]
        .as_array()
        .unwrap()
        .iter()
        .any(|k| k == "gpu"));

    let reopened = MonitorConfigStore::open(&state.paths.monitor_config_db).unwrap();
    assert_eq!(
        reopened.get_all().unwrap()["grafana_url"],
        "http://grafana.p3.test:3000"
    );

    let (st_reset, _) = send_req(
        &app,
        Method::POST,
        "/v1/cluster/monitor_config/reset",
        Some(&jwt),
        None,
    )
    .await;
    assert_eq!(st_reset, StatusCode::OK);
    let (_, ui2) = send_req(&app, Method::GET, "/v1/cluster/ui_config", None, None).await;
    assert_eq!(ui2["grafana_url"], "");

    // 2. Prometheus /metrics after mock LLM request
    let (st_launch, launch_body) = send_req(
        &app,
        Method::POST,
        "/v1/models",
        Some(&jwt),
        Some(json!({
            "model_uid": "prom-llm",
            "model_name": "qwen2.5-instruct",
            "model_type": "LLM",
            "model_engine": "vllm",
            "adapter_mode": "mock",
            "require_xinference_v420": false
        })),
    )
    .await;
    assert_eq!(st_launch, StatusCode::OK, "model Worker launch: {launch_body}");

    let (st_chat, _) = send_req(
        &app,
        Method::POST,
        "/v1/chat/completions",
        Some(&jwt),
        Some(json!({
            "model": "prom-llm",
            "messages": [{"role": "user", "content": "hello metrics"}]
        })),
    )
    .await;
    assert_eq!(st_chat, StatusCode::OK);

    for (key_config, expected_status) in [
        (
            json!({
                "name": "restricted-metrics",
                "model_permissions": [{"permission_type": "model_id", "permission_value": "allowed-model"}]
            }),
            StatusCode::FORBIDDEN,
        ),
        (
            json!({
                "name": "second-restricted-metrics",
                "model_permissions": [{"permission_type": "model_id", "permission_value": "allowed-model"}]
            }),
            StatusCode::FORBIDDEN,
        ),
        (
            json!({"name": "expired-metrics", "expires_at": "2000-01-01T00:00:00"}),
            StatusCode::UNAUTHORIZED,
        ),
    ] {
        let (created_status, key) = send_req(
            &app, Method::POST, "/v1/admin/keys", Some(&jwt), Some(key_config),
        ).await;
        assert_eq!(created_status, StatusCode::CREATED);
        let (status, _) = send_req(
            &app,
            Method::POST,
            "/v1/chat/completions",
            key["key"].as_str(),
            Some(json!({
                "model": "prom-llm",
                "messages": [{"role": "user", "content": "hello metrics"}]
            })),
        ).await;
        assert_eq!(status, expected_status);
    }

    let m_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/metrics")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let (st_metrics, metrics_text, metrics_ctype) = read_body_text(m_resp).await;
    assert_eq!(st_metrics, StatusCode::OK);
    assert!(metrics_ctype
        .as_deref()
        .is_some_and(|c| c.starts_with("text/plain")));
    for needle in [
        "xinference:build_info{",
        "xinference:config_info{",
        "xinference:supervisor_uptime_seconds ",
        "xinference:workers_total 1",
        "xinference:models_loaded_total{model_type=\"LLM\"} 1",
        "xinference:model_info{model_uid=\"prom-llm\"",
        "xinference:model_status{model_uid=\"prom-llm\"",
        "xinference:model_request_total{",
        "xinference:model_request_duration_seconds_count{",
        "xinference:input_tokens_total_counter{",
        "xinference:output_tokens_total_counter{",
        "xinference:generate_tokens_total{",
        "xinference:time_to_first_token_seconds_count{",
        "xinference:api_keys_active_total 2\n",
        "xinference:api_keys_expired_total 1\n",
    ] {
        assert!(
            metrics_text.contains(needle),
            "missing `{needle}` in /metrics:\n{metrics_text}"
        );
    }
    let key_metric_rows: Vec<_> = metrics_text
        .lines()
        .filter(|line| line.starts_with("xinference:api_key_requests_total{"))
        .collect();
    assert_eq!(key_metric_rows, [concat!(
        "xinference:api_key_requests_total{model_id=\"prom-llm\",model_name=\"qwen2.5-instruct\",model_type=\"LLM\",",
        "status=\"denied\"} 2",
    )]);
    for private in [
        "xinference_home=",
        "127.0.0.1:19997",
        "p3-cluster",
        "user=",
        "api_key_name=",
        "restricted-metrics",
    ] {
        assert!(!metrics_text.contains(private), "unexpected metrics label: {private}");
    }
    assert!(metrics_text.contains("worker_address=\"local\""));
    let duration_labels = r#"model_id="prom-llm",model_name="qwen2.5-instruct",model_type="LLM""#;
    assert!(metrics_text.contains(&format!(
        "xinference:api_key_request_duration_seconds_count{{{duration_labels}}} 2\n"
    )));
    assert!(metrics_text.contains(&format!(
        "xinference:api_key_request_duration_seconds_bucket{{{duration_labels},le=\"+Inf\"}} 2\n"
    )));

    // 3. /v1/address & /v1/supervisor
    let (st_addr, body_addr) = send_req(&app, Method::GET, "/v1/address", None, None).await;
    assert_eq!(st_addr, StatusCode::OK);
    assert_eq!(body_addr, "127.0.0.1:19997");

    let (st_sup, body_sup) = send_req(&app, Method::GET, "/v1/supervisor", Some(&jwt), None).await;
    assert_eq!(st_sup, StatusCode::OK);
    assert_eq!(body_sup["supervisor_ip"], "127.0.0.1:19997");

    // 4. Unhosted 409, Worker update checks and Worker journal recovery.
    let pypi_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let pypi_addr = pypi_listener.local_addr().unwrap();
    let pypi_app = Router::new().route("/simple/xinference/", get(mock_pypi_simple));
    let _pypi_srv = tokio::spawn(async move {
        let _ = axum::serve(pypi_listener, pypi_app).await;
    });

    let (st_get_set, mut sys_set) = send_req(
        &app,
        Method::GET,
        "/v1/cluster/system_settings",
        Some(&jwt),
        None,
    )
    .await;
    assert_eq!(st_get_set, StatusCode::OK);
    sys_set["pip_index_url"] = json!(format!("http://{pypi_addr}/simple"));
    let (st_set_pip, _) = send_req(
        &app,
        Method::PUT,
        "/v1/cluster/system_settings",
        Some(&jwt),
        Some(sys_set),
    )
    .await;
    assert_eq!(st_set_pip, StatusCode::OK);

    for (method, path, body) in [
        (Method::GET, "/v1/api/updates", None),
        (Method::POST, "/v1/api/relaunch", Some(json!({}))),
        (Method::GET, "/v1/api-relaunches", None),
        (Method::GET, "/v1/supervisor/updates", None),
        (Method::POST, "/v1/supervisor/relaunch", Some(json!({}))),
        (Method::GET, "/v1/supervisor-relaunches", None),
    ] {
        let (st, _) = send_req(&app, method, path, Some(&jwt), body).await;
        assert_eq!(
            st,
            StatusCode::CONFLICT,
            "unhosted {path} should return 409"
        );
    }

    let (st_bad_wk, _) = send_req(
        &app,
        Method::GET,
        "/v1/workers/unknown:9999/updates",
        Some(&jwt),
        None,
    )
    .await;
    assert_eq!(st_bad_wk, StatusCode::BAD_REQUEST);

    let (st_wk_up, wk_up) = send_req(
        &app,
        Method::GET,
        "/v1/workers/127.0.0.1:19997/updates",
        Some(&jwt),
        None,
    )
    .await;
    assert_eq!(st_wk_up, StatusCode::OK, "worker updates: {wk_up}");
    assert_eq!(wk_up["current_version"], "4.2.0");
    assert_eq!(wk_up["latest_version"], "4.3.0");
    assert_eq!(wk_up["update_available"], true);

    let (st_bad_py, _) = send_req(
        &app,
        Method::POST,
        "/v1/workers/127.0.0.1:19997/relaunch",
        Some(&jwt),
        Some(json!({ "python_executable": "C:\\evil\\python.exe" })),
    )
    .await;
    assert_eq!(st_bad_py, StatusCode::BAD_REQUEST);

    let (st_bad_ver, _) = send_req(
        &app,
        Method::POST,
        "/v1/workers/127.0.0.1:19997/relaunch",
        Some(&jwt),
        Some(json!({ "version": "4.1.0" })),
    )
    .await;
    assert_eq!(st_bad_ver, StatusCode::BAD_REQUEST);

    let (st_wk_rel, wk_rel) = send_req(
        &app,
        Method::POST,
        "/v1/workers/127.0.0.1:19997/relaunch",
        Some(&jwt),
        Some(json!({ "request_id": "wk-new" })),
    )
    .await;
    assert_eq!(
        st_wk_rel,
        StatusCode::ACCEPTED,
        "worker relaunch: {wk_rel}"
    );
    assert_eq!(wk_rel["status"], "starting");
    let source_worker_pid = wk_rel["source_pid"].as_u64().unwrap() as u32;
    let model_pid = state.supervisor.get_replicas("prom-llm").unwrap()[0].pid;
    let worker_operation = wk_rel["operation_id"].as_str().unwrap();
    let operation_path = format!("/v1/worker-relaunches/{worker_operation}");
    let deadline = Instant::now() + Duration::from_secs(10);
    let done = loop {
        let (status, row) = send_req(&app, Method::GET, &operation_path, Some(&jwt), None).await;
        assert_eq!(status, StatusCode::OK);
        if row["status"] != "starting" {
            break row;
        }
        assert!(Instant::now() < deadline, "Worker did not finish relaunch");
        tokio::time::sleep(Duration::from_millis(25)).await;
    };
    assert_eq!(done["status"], "succeeded", "worker result: {done}");
    assert_eq!(done["target_version"], CONTRACT_VERSION);
    let target_worker_pid = done["target_pid"].as_u64().unwrap() as u32;
    assert_ne!(target_worker_pid, source_worker_pid);
    let processes = sysinfo::System::new_all();
    assert!(processes.process(sysinfo::Pid::from_u32(source_worker_pid)).is_none());
    assert!(processes.process(sysinfo::Pid::from_u32(target_worker_pid)).is_some());
    assert_eq!(state.supervisor.get_replicas("prom-llm").unwrap()[0].pid, model_pid);
    let (retry_status, retry) = send_req(
        &app, Method::POST, "/v1/workers/127.0.0.1:19997/relaunch", Some(&jwt),
        Some(json!({ "request_id": "wk-new" })),
    ).await;
    assert_eq!(retry_status, StatusCode::ACCEPTED);
    assert_eq!(retry["operation_id"], worker_operation);
    assert_eq!(retry["target_pid"], target_worker_pid);

    // The replacement executable reports 4.2.0 even when the provisioned target is 4.3.0.
    // A bad target must leave the same live Worker and the model's session usable.
    let worker = state.supervisor.local_worker().unwrap();
    let healthy = worker.identity().await.unwrap();
    let rejected = worker.relaunch(&healthy, Some(WorkerArtifact {
        executable: PathBuf::from(env!("CARGO_BIN_EXE_xf-server")),
        version: "4.3.0".into(),
    })).await;
    assert!(rejected.is_err());
    assert_eq!(worker.identity().await.unwrap().pid, target_worker_pid);
    let (status, reply) = send_req(&app, Method::POST, "/v1/chat/completions", Some(&jwt), Some(json!({
        "model": "prom-llm", "messages": [{"role": "user", "content": "still alive"}]
    }))).await;
    assert_eq!(status, StatusCode::OK, "model after Worker relaunch: {reply}");

    let (st_wk_idem, wk_idem) = send_req(
        &app,
        Method::POST,
        "/v1/workers/127.0.0.1:19997/relaunch",
        Some(&jwt),
        Some(json!({ "request_id": "wk-1", "version": "4.3.0" })),
    )
    .await;
    assert_eq!(st_wk_idem, StatusCode::ACCEPTED);
    assert_eq!(wk_idem["operation_id"], "legacy-operation");
    assert_eq!(wk_idem["status"], "failed");
    assert!(wk_idem["finished_at"].is_number());

    let (st_wk_conflict, _) = send_req(
        &app,
        Method::POST,
        "/v1/workers/127.0.0.1:19997/relaunch",
        Some(&jwt),
        Some(json!({ "request_id": "wk-1", "version": "4.5.0" })),
    )
    .await;
    assert_eq!(st_wk_conflict, StatusCode::CONFLICT);

    let journal: Value = serde_json::from_slice(&fs::read(worker_journal).unwrap()).unwrap();
    let records = journal["operations"].as_object().unwrap();
    assert_eq!(records.len(), 3);
    assert_eq!(records[worker_operation]["target_pid"], target_worker_pid);
    let legacy = &records["legacy-operation"];
    assert_eq!(legacy["status"], "failed");
    for field in ["source_incarnation", "target_worker", "python_executable"] {
        assert_eq!(legacy.get(field), Some(&Value::Null));
    }
    let (st_wk_get, upstream) = send_req(
        &app,
        Method::GET,
        "/v1/worker-relaunches/upstream-operation",
        Some(&jwt),
        None,
    )
    .await;
    assert_eq!(st_wk_get, StatusCode::OK);
    assert_eq!(upstream["status"], "succeeded");
    assert_eq!(upstream["target_incarnation"], "upstream-target");
    assert!(upstream.get("source_pid").is_none());

    let shutdown_rx = state.shutdown_tx.subscribe();
    let (st_abort, body_abort) =
        send_req(&app, Method::DELETE, "/v1/clusters", Some(&jwt), None).await;
    assert_eq!(st_abort, StatusCode::OK);
    assert_eq!(body_abort["result"], true);
    assert!(*shutdown_rx.borrow());
    assert!(state.supervisor.list_models().is_empty());

    // 5. Isolated `xf-server --hosted` subprocess relaunch + abort drill
    let port_probe = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let hosted_port = port_probe.local_addr().unwrap().port();
    drop(port_probe);

    let hosted_home = tmp.path().join("xf-hosted-home");
    fs::create_dir_all(&hosted_home).unwrap();
    let bin_path = env!("CARGO_BIN_EXE_xf-server");
    let wrong_version_candidate = tmp.path().join("xf-server-upgrade-candidate.exe");
    fs::copy(bin_path, &wrong_version_candidate).unwrap();
    let mut hosted_proc = tokio::process::Command::new(bin_path)
        .args([
            "--host",
            "127.0.0.1",
            "--port",
            &hosted_port.to_string(),
            "--xinference-home",
            &hosted_home.to_string_lossy(),
            "--model-dir",
            &support::catalog_dir().to_string_lossy(),
            "--no-auth",
            "--hosted",
        ])
        .env(
            "XINFERENCE_UPGRADE_INDEX_URL",
            format!("http://{pypi_addr}/simple"),
        )
        .env("XF_HOSTED_UPGRADE_EXECUTABLE", &wrong_version_candidate)
        .env("XF_HOSTED_UPGRADE_VERSION", "4.3.0")
        .kill_on_drop(true)
        .spawn()
        .unwrap();

    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(10))
        .build()
        .unwrap();
    let base_url = format!("http://127.0.0.1:{hosted_port}");

    let mut up_resp: Option<Value> = None;
    for _ in 0..80 {
        if let Ok(response) = client
            .get(format!("{base_url}/v1/api/updates"))
            .send()
            .await
        {
            if response.status().is_success() {
                up_resp = Some(response.json().await.unwrap());
                break;
            }
            assert_eq!(response.status(), reqwest::StatusCode::CONFLICT);
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    let up_resp =
        up_resp.unwrap_or_else(|| panic!("hosted xf-server did not become ready on {base_url}"));
    assert_eq!(up_resp["latest_version"], "4.3.0");
    assert_eq!(up_resp["update_available"], true);

    let sup_up_resp: Value = client
        .get(format!("{base_url}/v1/supervisor/updates"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(sup_up_resp["latest_version"], "4.3.0");

    let unavailable_upgrade = client
        .post(format!("{base_url}/v1/api/relaunch"))
        .json(&json!({ "request_id": "api-upgrade-missing", "version": "4.4.0" }))
        .send()
        .await
        .unwrap();
    assert_eq!(
        unavailable_upgrade.status(),
        reqwest::StatusCode::SERVICE_UNAVAILABLE
    );

    // Metadata advertises 4.3.0, but the actual replacement still reports 4.2.0.
    let bad_artifact = client.post(format!("{base_url}/v1/api/relaunch"))
        .json(&json!({ "request_id": "api-version-mismatch", "version": "4.3.0" }))
        .send().await.unwrap();
    assert_eq!(bad_artifact.status(), reqwest::StatusCode::ACCEPTED);
    let bad_artifact: Value = bad_artifact.json().await.unwrap();
    let operation = bad_artifact["operation_id"].as_str().unwrap();
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        if let Ok(response) = client.get(format!("{base_url}/v1/api-relaunches/{operation}")).send().await {
            if response.status().is_success() {
                let state: Value = response.json().await.unwrap();
                assert_ne!(state["status"], "succeeded", "bad-version artifact was accepted: {state}");
                if state["status"] == "failed" {
                    let error = state["error"].as_str().unwrap();
                    assert!(error.contains("reported 4.2.0"), "{state}");
                    assert!(error.contains("original version 4.2.0 is serving as PID"), "{state}");
                    break;
                }
            }
        }
        assert!(Instant::now() < deadline, "original hosted service did not recover");
        tokio::time::sleep(Duration::from_millis(75)).await;
    }
    let recovered: Value = client.get(format!("{base_url}/v1/cluster/version"))
        .send().await.unwrap().error_for_status().unwrap().json().await.unwrap();
    assert_eq!(recovered["version"], CONTRACT_VERSION);
    // A successful same-version relaunch below confirms the recovered host is usable.

    let rel_resp = client
        .post(format!("{base_url}/v1/api/relaunch"))
        .json(&json!({ "request_id": "api-rel-1" }))
        .send()
        .await
        .unwrap();
    assert_eq!(rel_resp.status(), reqwest::StatusCode::ACCEPTED);
    let rel_body: Value = rel_resp.json().await.unwrap();
    let api_op_id = rel_body["operation_id"].as_str().unwrap().to_string();
    let source_pid = rel_body["source_pid"].as_u64().unwrap();

    let mut api_succeeded = false;
    for _ in 0..150 {
        if let Ok(resp) = client
            .get(format!("{base_url}/v1/api-relaunches/{api_op_id}"))
            .send()
            .await
        {
            if resp.status().is_success() {
                let job: Value = resp.json().await.unwrap();
                if job["status"] == "succeeded" {
                    let target_pid = job["target_pid"].as_u64().unwrap();
                    assert_ne!(target_pid, source_pid);
                    assert_eq!(job["source_version"], CONTRACT_VERSION);
                    assert_eq!(job["target_version"], CONTRACT_VERSION);
                    api_succeeded = true;
                    break;
                }
                assert_ne!(job["status"], "failed", "api relaunch failed: {job}");
            }
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    assert!(api_succeeded, "hosted api relaunch did not reach succeeded");

    let post_status = client
        .get(format!("{base_url}/status"))
        .send()
        .await
        .unwrap();
    assert_eq!(post_status.status(), reqwest::StatusCode::OK);

    let abort_resp = client
        .delete(format!("{base_url}/v1/clusters"))
        .send()
        .await
        .unwrap();
    assert_eq!(abort_resp.status(), reqwest::StatusCode::OK);

    let exit_status = tokio::time::timeout(Duration::from_secs(10), hosted_proc.wait())
        .await
        .expect("hosted parent process did not exit after DELETE /v1/clusters")
        .unwrap();
    assert!(exit_status.success(), "hosted exit status: {exit_status}");
}
