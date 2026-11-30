mod support;

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::http::{header, Method, Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tempfile::tempdir;
use tower::ServiceExt;
use xf_config::{AbiBaseConfig, AuthRuntimeConfig, IpcRuntimeConfig, ResolvedStatePaths};
use xf_registry::RegistryFacade;
use xf_runtime::{AutostartScheduler, DownloadManager, MaintenanceService, ReplicaSupervisor};
use xf_server::routes::cluster_routes::CONTRACT_VERSION;
use xf_server::{build_router, AppState, BenchmarkService, MetricsRegistry, OidcService, OpsService};
use xf_store::{
    AuthFacade, FavoritesStore, LaunchHistoryStore, MonitorConfigStore, SystemSettingsStore,
};

const WORKSPACE_ROOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../..");

async fn read_json(resp: axum::response::Response) -> (StatusCode, Value) {
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let v = if bytes.is_empty() {
        Value::Null
    } else {
        serde_json::from_slice(&bytes).unwrap_or_else(|_| json!({ "raw": String::from_utf8_lossy(&bytes) }))
    };
    (status, v)
}

fn build_test_state(home: &Path, auth_enabled: bool, with_autostart_bg: bool) -> (Arc<AppState>, axum::Router) {
    let paths = ResolvedStatePaths::resolve(home, support::catalog_dir(), None, None);
    let auth = AuthFacade::open(&paths, AuthRuntimeConfig::from_env(auth_enabled)).unwrap();
    let favorites = FavoritesStore::open(&paths.auth_db).unwrap();
    let history = Arc::new(LaunchHistoryStore::open(&paths.launch_history_db).unwrap());
    let settings = Arc::new(SystemSettingsStore::open(&paths.system_settings_file).unwrap());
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
        .with_host_gpus(vec!["0".to_string(), "1".to_string()]),
    );
    let autostart = Arc::new(AutostartScheduler::new(supervisor.clone(), history.clone()));
    if with_autostart_bg {
        let _ = autostart.spawn_background();
        autostart.trigger();
    }
    let downloads = Arc::new(
        DownloadManager::open(&paths.download_tasks_db, &paths.writable_cache_dir, "127.0.0.1:19997")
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
    let monitor_config = Arc::new(MonitorConfigStore::open(&paths.monitor_config_db).unwrap());
    let metrics = MetricsRegistry::new();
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
        oidc: OidcService::new(),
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
    (state, app)
}

async fn post_json(app: &axum::Router, uri: &str, body: Value) -> (StatusCode, Value) {
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri(uri)
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    read_json(resp).await
}

async fn get_json(app: &axum::Router, uri: &str) -> (StatusCode, Value) {
    let resp = app
        .clone()
        .oneshot(Request::builder().uri(uri).body(Body::empty()).unwrap())
        .await
        .unwrap();
    read_json(resp).await
}

#[tokio::test]
async fn p1_all_five_model_lifecycle_contracts() {
    let tmp = tempdir().unwrap();
    let home = tmp.path().join("xf-p1-home");
    fs::create_dir_all(&home).unwrap();
    let (state, app) = build_test_state(&home, false, false);

    // 1. P1 GPU selection & replica naming
    // 1a. Ordinary launch n_gpu=0 -> 400
    let (st_zero, _) = post_json(
        &app,
        "/v1/models",
        json!({
            "model_uid": "bad-zero",
            "model_name": "qwen2.5-instruct",
            "model_type": "LLM",
            "model_engine": "vllm",
            "n_gpu": 0,
            "adapter_mode": "mock",
            "require_xinference_v420": false
        }),
    )
    .await;
    assert_eq!(st_zero, StatusCode::BAD_REQUEST);

    // 1b. Ordinary launch n_gpu=null -> CPU-only (CUDA_VISIBLE_DEVICES="-1")
    let (st_cpu, body_cpu) = post_json(
        &app,
        "/v1/models",
        json!({
            "model_uid": "cpu-llm",
            "model_name": "qwen2.5-instruct",
            "model_type": "LLM",
            "model_engine": "vllm",
            "n_gpu": null,
            "adapter_mode": "mock",
            "require_xinference_v420": false
        }),
    )
    .await;
    assert_eq!(st_cpu, StatusCode::OK, "cpu launch: {body_cpu}");
    let (sess_cpu, _) = state.supervisor.pick_session("cpu-llm", None).unwrap();
    let stats_cpu = sess_cpu
        .invoke_unary("get_stats", json!({}), Duration::from_secs(5))
        .await
        .unwrap();
    assert_eq!(stats_cpu["cuda_visible_devices"], "-1");
    assert_eq!(stats_cpu["xinference_model_uid"], "cpu-llm-rep0");
    let (st_rep_cpu, rep_cpu) = get_json(&app, "/v1/models/cpu-llm/replicas").await;
    assert_eq!(st_rep_cpu, StatusCode::OK);
    assert_eq!(rep_cpu[0]["replica_model_uid"], "cpu-llm-rep0");
    assert_eq!(rep_cpu[0]["replica_uid"], "cpu-llm-0");
    assert_eq!(rep_cpu[0]["accelerators"], json!([]));

    // 1b-2. Online scale omitting n_gpu inherits CPU-only constraint from cpu-llm (P1 #7).
    let (st_cpu_scale, body_cpu_scale) = post_json(
        &app,
        "/v1/models/cpu-llm/replicas",
        json!({ "replica": 1 }),
    )
    .await;
    assert_eq!(st_cpu_scale, StatusCode::OK, "cpu scale: {body_cpu_scale}");
    let (_, rep_cpu_scaled) = get_json(&app, "/v1/models/cpu-llm/replicas").await;
    assert_eq!(rep_cpu_scaled.as_array().unwrap().len(), 2);
    assert_eq!(rep_cpu_scaled[1]["accelerators"], json!([]));
    let del_cpu_rep1 = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::DELETE)
                .uri("/v1/models/cpu-llm/replicas/1")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(del_cpu_rep1.status(), StatusCode::OK);

    // 1c. Explicit gpu_idx slicing + custom replica_config[].replica_uid
    let (st_multi, _) = post_json(
        &app,
        "/v1/models",
        json!({
            "model_uid": "multi-vllm",
            "model_name": "qwen2.5-instruct",
            "model_type": "LLM",
            "model_engine": "vllm",
            "enable_virtual_env": true,
            "replica": 2,
            "gpu_idx": [0, 1],
            "replica_config": [
                { "replica_uid": "custom-alpha", "devices": [{ "worker_ip": "127.0.0.1:19997", "n_gpu": 1, "gpu_idx": [0] }] },
                { "replica_uid": "custom-beta", "devices": [{ "worker_ip": "127.0.0.1:19997", "n_gpu": 1, "gpu_idx": [1] }] }
            ],
            "adapter_mode": "mock",
            "require_xinference_v420": false
        }),
    )
    .await;
    assert_eq!(st_multi, StatusCode::OK);
    let (_, rep_multi) = get_json(&app, "/v1/models/multi-vllm/replicas").await;
    assert_eq!(rep_multi.as_array().unwrap().len(), 2);
    assert_eq!(rep_multi[0]["replica_model_uid"], "multi-vllm-rep0");
    assert_eq!(rep_multi[0]["replica_uid"], "custom-alpha");
    assert_eq!(rep_multi[0]["gpu_idx"], json!(["0"]));
    assert_eq!(rep_multi[1]["replica_model_uid"], "multi-vllm-rep1");
    assert_eq!(rep_multi[1]["replica_uid"], "custom-beta");
    assert_eq!(rep_multi[1]["gpu_idx"], json!(["1"]));

    // 2. P1 Online Replica Scale: POST .../replicas (n_gpu=0 -> CPU-only) & DELETE .../replicas/:id
    let (st_add, body_add) = post_json(
        &app,
        "/v1/models/multi-vllm/replicas",
        json!({ "replica": 1, "n_gpu": 0 }),
    )
    .await;
    assert_eq!(st_add, StatusCode::OK, "add replica: {body_add}");
    assert_eq!(body_add["replica_id"], 2);
    assert_eq!(body_add["replica_model_uid"], "multi-vllm-rep2");

    let (_, rep_after_add) = get_json(&app, "/v1/models/multi-vllm/replicas").await;
    assert_eq!(rep_after_add.as_array().unwrap().len(), 3);
    assert_eq!(rep_after_add[2]["accelerators"], json!([]));

    let resp_del_1 = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::DELETE)
                .uri("/v1/models/multi-vllm/replicas/2")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let (st_del_1, body_del_1) = read_json(resp_del_1).await;
    assert_eq!(st_del_1, StatusCode::OK);
    assert_eq!(body_del_1["remaining_replicas"], 2);

    // 2b. Online scale omitting n_gpu on a 2-replica gpu_idx=[0,1] model inherits 1 GPU/replica (P1 #7).
    let (st_omitted_gpu, body_omitted_gpu) = post_json(
        &app,
        "/v1/models/multi-vllm/replicas",
        json!({ "replica": 1 }),
    )
    .await;
    assert_eq!(st_omitted_gpu, StatusCode::OK, "omitted gpu scale: {body_omitted_gpu}");
    let (_, rep_omitted_gpu) = get_json(&app, "/v1/models/multi-vllm/replicas").await;
    assert_eq!(rep_omitted_gpu.as_array().unwrap().len(), 3);
    assert_eq!(rep_omitted_gpu[2]["gpu_idx"].as_array().unwrap().len(), 1);
    let del_rep_omitted = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::DELETE)
                .uri(format!("/v1/models/multi-vllm/replicas/{}", rep_omitted_gpu[2]["replica_id"]))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(del_rep_omitted.status(), StatusCode::OK);

    // Delete single replica cpu-llm -> remaining 0 removes model completely
    let resp_del_last = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::DELETE)
                .uri("/v1/models/cpu-llm/replicas/0")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let (st_del_last, body_del_last) = read_json(resp_del_last).await;
    assert_eq!(st_del_last, StatusCode::OK);
    assert_eq!(body_del_last["remaining_replicas"], 0);
    let (st_desc_gone, _) = get_json(&app, "/v1/models/cpu-llm").await;
    assert_ne!(st_desc_gone, StatusCode::OK);

    // 3. P1 Hot Reload: config, hot-only branch (weights_reused=true), invalid patch (400), engine-replace + failure restoration
    let (st_rc, body_rc) = get_json(&app, "/v1/models/multi-vllm/reload/config").await;
    assert_eq!(st_rc, StatusCode::OK);
    assert_eq!(body_rc["enabled"], true);
    assert_eq!(body_rc["engine"], "vllm");
    assert!(body_rc["parameters"]["max_num_seqs"].is_string());

    // Invalid reload field -> 400
    let (st_bad_reload, _) = post_json(
        &app,
        "/v1/models/multi-vllm/reload",
        json!({ "model_config": { "nonexistent_field": 1 } }),
    )
    .await;
    assert_eq!(st_bad_reload, StatusCode::BAD_REQUEST);

    // Hot-only patch -> 202 + operation_id, drains & weights_reused=true
    let (st_hot, body_hot) = post_json(
        &app,
        "/v1/models/multi-vllm/reload",
        json!({ "model_config": { "reasoning_content": true }, "drain_timeout": 10 }),
    )
    .await;
    assert_eq!(st_hot, StatusCode::ACCEPTED, "hot reload: {body_hot}");
    assert!(body_hot["operation_id"].as_str().unwrap().len() >= 16);

    let mut hot_final = Value::Null;
    for _ in 0..80 {
        let (_, st) = get_json(&app, "/v1/models/multi-vllm/reload").await;
        if st["status"] != "reloading" {
            hot_final = st;
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert_eq!(hot_final["status"], "ready", "hot_final: {hot_final}");
    assert_eq!(hot_final["weights_reused"], true);
    assert_eq!(hot_final["completed_replicas"], 2);

    // Engine-replace patch -> replaces both replicas
    let (st_eng, _) = post_json(
        &app,
        "/v1/models/multi-vllm/reload",
        json!({ "model_config": { "max_num_seqs": 32 } }),
    )
    .await;
    assert_eq!(st_eng, StatusCode::ACCEPTED);
    let mut eng_final = Value::Null;
    for _ in 0..100 {
        let (_, st) = get_json(&app, "/v1/models/multi-vllm/reload").await;
        if st["status"] != "reloading" {
            eng_final = st;
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    assert_eq!(eng_final["status"], "ready", "eng_final: {eng_final}");
    assert_eq!(eng_final["weights_reused"], false);

    // This model opted into per-model venv lookup so replacement uses the broken fixture.
    let broken_venv = home
        .join("virtualenv")
        .join("v4")
        .join("qwen2.5-instruct")
        .join("vllm")
        .join("3.12.5");
    fs::create_dir_all(broken_venv.join("Scripts")).unwrap();
    fs::write(broken_venv.join("pyvenv.cfg"), "version = 3.12.5\n").unwrap();
    fs::write(broken_venv.join("Scripts").join("python.exe"), b"").unwrap();

    let (st_fail_start, _) = post_json(
        &app,
        "/v1/models/multi-vllm/reload",
        json!({ "model_config": { "max_num_seqs": 64 } }),
    )
    .await;
    assert_eq!(st_fail_start, StatusCode::ACCEPTED);
    let mut fail_final = Value::Null;
    for _ in 0..80 {
        let (_, st) = get_json(&app, "/v1/models/multi-vllm/reload").await;
        if st["status"] != "reloading" {
            fail_final = st;
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let _ = fs::remove_dir_all(home.join("virtualenv"));
    assert_eq!(fail_final["status"], "error", "fail_final: {fail_final}");
    assert_eq!(fail_final["restored"], true);
    // Old model replicas remain alive and responsive
    let (st_chat_after_fail, chat_after_fail) = post_json(
        &app,
        "/v1/chat/completions",
        json!({ "model": "multi-vllm", "messages": [{"role": "user", "content": "alive"}] }),
    )
    .await;
    assert_eq!(st_chat_after_fail, StatusCode::OK, "still serving: {chat_after_fail}");

    // 4. P1 wait_ready=false returns 200 immediately + progress + cancel
    let (st_async, body_async) = post_json(
        &app,
        "/v1/models?wait_ready=false",
        json!({
            "model_uid": "async-llm",
            "model_name": "qwen2.5-instruct",
            "model_type": "LLM",
            "model_engine": "vllm",
            "adapter_mode": "mock",
            "require_xinference_v420": false
        }),
    )
    .await;
    assert_eq!(st_async, StatusCode::OK, "wait_ready=false: {body_async}");
    assert_eq!(body_async["model_uid"], "async-llm");

    // Cancel or await ready
    let (_, prog_now) = get_json(&app, "/v1/models/async-llm/progress").await;
    assert!(prog_now["stage"].is_string());
    let mut async_ready = false;
    for _ in 0..80 {
        let (st_d, _) = get_json(&app, "/v1/models/async-llm").await;
        if st_d == StatusCode::OK {
            async_ready = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert!(async_ready, "async wait_ready=false launch did not reach READY");

    // Verify wait_ready=false + immediate POST /v1/models/{uid}/cancel aborts launch
    let (st_c_start, _) = post_json(
        &app,
        "/v1/models?wait_ready=false",
        json!({
            "model_uid": "cancel-async-llm",
            "model_name": "qwen2.5-instruct",
            "model_type": "LLM",
            "model_engine": "vllm",
            "replica": 4,
            "gpu_idx": [0, 1, 0, 1],
            "adapter_mode": "mock",
            "require_xinference_v420": false
        }),
    )
    .await;
    assert_eq!(st_c_start, StatusCode::OK);
    let (st_cancel_call, _) = post_json(&app, "/v1/models/cancel-async-llm/cancel", json!({})).await;
    assert_eq!(st_cancel_call, StatusCode::OK);
    tokio::time::sleep(Duration::from_millis(300)).await;
    let (st_cancelled_desc, _) = get_json(&app, "/v1/models/cancel-async-llm").await;
    assert_ne!(st_cancelled_desc, StatusCode::OK);

    // 4b. Delayed LOADING async launch + can_cancel_launch + CANCELLED status preserved (P1 #6, P2 #8).
    let (st_slow, _) = post_json(
        &app,
        "/v1/models?wait_ready=false",
        json!({
            "model_uid": "slow-cancel-llm",
            "model_name": "qwen2.5-instruct",
            "model_type": "LLM",
            "model_engine": "vllm",
            "mock_load_delay_ms": 4000,
            "adapter_mode": "mock",
            "require_xinference_v420": false
        }),
    )
    .await;
    assert_eq!(st_slow, StatusCode::OK);
    let mut saw_loading_cancelable = false;
    for _ in 0..80 {
        let (_, instances) = get_json(&app, "/v1/models/instances").await;
        if let Some(arr) = instances.as_array() {
            if let Some(item) = arr.iter().find(|v| v["model_uid"] == "slow-cancel-llm") {
                if item["status"] == "LOADING" && item["can_cancel_launch"] == true {
                    saw_loading_cancelable = true;
                    break;
                }
            }
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    assert!(saw_loading_cancelable, "expected LOADING instance with can_cancel_launch=true");
    let (st_loading_replicas, loading_replicas) =
        get_json(&app, "/v1/models/slow-cancel-llm/replicas").await;
    assert_eq!(st_loading_replicas, StatusCode::OK);
    assert_eq!(loading_replicas[0]["replica_model_uid"], "slow-cancel-llm-rep0");
    assert_eq!(loading_replicas[0]["status"], "LOADING");
    assert_eq!(loading_replicas[0]["model_state"], "loading");
    let (st_slow_cancel, _) = post_json(&app, "/v1/models/slow-cancel-llm/cancel", json!({})).await;
    assert_eq!(st_slow_cancel, StatusCode::OK);
    assert_eq!(
        state.supervisor.coordinator().get_progress("slow-cancel-llm").unwrap().status,
        "CANCELLED"
    );
    let (st_slow_desc, _) = get_json(&app, "/v1/models/slow-cancel-llm").await;
    assert_ne!(st_slow_desc, StatusCode::OK);
    let (st_cancelled_replicas, cancelled_replicas) =
        get_json(&app, "/v1/models/slow-cancel-llm/replicas").await;
    assert_eq!(st_cancelled_replicas, StatusCode::OK);
    assert_eq!(cancelled_replicas, json!([]));
    let (st_unknown_replicas, unknown_replicas) =
        get_json(&app, "/v1/models/never-launched/replicas").await;
    assert_eq!(st_unknown_replicas, StatusCode::OK);
    assert_eq!(unknown_replicas, json!([]));

    // 4c. Failed async launch retains ERROR instance + replica progress and supports DELETE (P2 #6, P2 #8).
    let (st_err_launch, _) = post_json(
        &app,
        "/v1/models?wait_ready=false",
        json!({
            "model_uid": "err-async-llm",
            "model_name": "qwen2.5-instruct",
            "model_type": "LLM",
            "model_engine": "vllm",
            "enable_virtual_env": true,
            "adapter_mode": "mock",
            "require_xinference_v420": false,
            "mock_load_fail": true
        }),
    )
    .await;
    assert_eq!(st_err_launch, StatusCode::OK);
    let mut saw_err_inst = false;
    // ERROR is visible after handshaking and cleaning up the failed replica.
    let ipc = IpcRuntimeConfig::default();
    let deadline =
        Instant::now() + Duration::from_millis(ipc.hello_timeout_ms + ipc.shutdown_grace_ms + 1000);
    while Instant::now() < deadline {
        let (_, instances) = get_json(&app, "/v1/models/instances").await;
        if let Some(arr) = instances.as_array() {
            if let Some(item) = arr.iter().find(|v| v["model_uid"] == "err-async-llm") {
                if item["status"] == "ERROR" {
                    saw_err_inst = true;
                    break;
                }
            }
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    assert!(saw_err_inst, "expected failed async launch ERROR instance");
    let (_, err_prog) = get_json(&app, "/v1/models/err-async-llm/progress").await;
    assert_eq!(err_prog["stage"], "failed");
    assert_eq!(err_prog["replicas"].as_array().unwrap().len(), 1);
    let (st_err_replicas, err_replicas) =
        get_json(&app, "/v1/models/err-async-llm/replicas").await;
    assert_eq!(st_err_replicas, StatusCode::OK);
    assert_eq!(err_replicas[0]["status"], "ERROR");
    assert!(err_replicas[0]["error_message"].is_string());
    let del_err = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::DELETE)
                .uri("/v1/models/err-async-llm")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(del_err.status(), StatusCode::OK);

    // 4d. Delete mid-reload + recreate same UID prevents old reload clobbering new generation (P1 #4).
    let (st_rel_del_launch, _) = post_json(
        &app,
        "/v1/models",
        json!({
            "model_uid": "reload-del-llm",
            "model_name": "qwen2.5-instruct",
            "model_type": "LLM",
            "model_engine": "vllm",
            "adapter_mode": "mock",
            "require_xinference_v420": false
        }),
    )
    .await;
    assert_eq!(st_rel_del_launch, StatusCode::OK);
    let (old_sess, _) = state.supervisor.pick_session("reload-del-llm", None).unwrap();
    let drain_blocker = old_sess
        .invoke_stream("sleep_cancellable", json!({ "duration_ms": 1500 }))
        .await
        .unwrap();
    let (st_mid_reload, _) = post_json(
        &app,
        "/v1/models/reload-del-llm/reload",
        json!({ "model_config": { "reasoning_content": true }, "drain_timeout": 5 }),
    )
    .await;
    assert_eq!(st_mid_reload, StatusCode::ACCEPTED);
    tokio::time::sleep(Duration::from_millis(50)).await;
    drop(drain_blocker);
    let del_during_reload = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::DELETE)
                .uri("/v1/models/reload-del-llm")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(del_during_reload.status(), StatusCode::OK);
    let (st_recreated, _) = post_json(
        &app,
        "/v1/models",
        json!({
            "model_uid": "reload-del-llm",
            "model_name": "qwen2.5-instruct",
            "model_type": "LLM",
            "model_engine": "vllm",
            "adapter_mode": "mock",
            "require_xinference_v420": false
        }),
    )
    .await;
    assert_eq!(st_recreated, StatusCode::OK);
    let (_, recreated_reps) = get_json(&app, "/v1/models/reload-del-llm/replicas").await;
    let recreated_pid = recreated_reps[0]["pid"].as_u64().unwrap();
    tokio::time::sleep(Duration::from_millis(200)).await;
    let (_, recreated_reps_after) = get_json(&app, "/v1/models/reload-del-llm/replicas").await;
    assert_eq!(recreated_reps_after[0]["pid"].as_u64().unwrap(), recreated_pid);

    // 4e. Generation replacement honors >5s drain_timeout instead of truncating old streams (P1 #8).
    let (st_drain_launch, _) = post_json(
        &app,
        "/v1/models",
        json!({
            "model_uid": "drain-llm",
            "model_name": "qwen2.5-instruct",
            "model_type": "LLM",
            "model_engine": "vllm",
            "adapter_mode": "mock",
            "require_xinference_v420": false
        }),
    )
    .await;
    assert_eq!(st_drain_launch, StatusCode::OK);
    let (drain_sess, _) = state.supervisor.pick_session("drain-llm", None).unwrap();
    let mut long_stream = drain_sess
        .invoke_stream("sleep_cancellable", json!({ "duration_ms": 5300 }))
        .await
        .unwrap();
    tokio::time::sleep(Duration::from_millis(50)).await;
    let (st_drain_reload, _) = post_json(
        &app,
        "/v1/models/drain-llm/reload",
        json!({ "model_config": { "max_num_seqs": 64 }, "drain_timeout": 12 }),
    )
    .await;
    assert_eq!(st_drain_reload, StatusCode::ACCEPTED);
    // New traffic succeeds on replacement replica while 5.3s stream still drains on old replica.
    let mut switched = false;
    for _ in 0..80 {
        let (_, st) = get_json(&app, "/v1/models/drain-llm/reload").await;
        if st["status"] == "ready" {
            switched = true;
            break;
        }
        if matches!(
            post_json(
                &app,
                "/v1/chat/completions",
                json!({ "model": "drain-llm", "messages": [{"role": "user", "content": "hi"}] }),
            )
            .await
            .0,
            StatusCode::OK
        ) {
            // Confirm old stream finishes un-truncated (> 5s)!
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    let mut long_end = Value::Null;
    while let Ok(Some(ev)) = long_stream.next_event_timeout(Duration::from_secs(10)).await {
        if let xf_runtime::StreamEvent::End(v) = ev {
            long_end = v;
            break;
        }
    }
    assert_eq!(long_end["slept_ms"], 5300, "long stream must finish without 5s cutoff: {long_end}, switched={switched}");

    state.supervisor.shutdown_all().await;

    // 5. P1 Autostart Scheduler: restart with persisted enabled & disabled rows
    let paths_reopen = ResolvedStatePaths::resolve(&home, support::catalog_dir(), None, None);
    let hist_seed = LaunchHistoryStore::open(&paths_reopen.launch_history_db).unwrap();
    hist_seed
        .upsert_autostart_model(
            &xf_store::UpsertAutostartInput {
                enabled: true,
                priority: 10,
                max_retries: 2,
                retry_interval_seconds: 5,
                model_name: "qwen2.5-instruct".to_string(),
                model_uid: "auto-on".to_string(),
                launch: json!({
                    "model_name": "qwen2.5-instruct",
                    "model_uid": "auto-on",
                    "model_type": "LLM",
                    "model_engine": "vllm",
                    "adapter_mode": "mock",
                    "require_xinference_v420": false
                }),
            },
            "admin",
        )
        .unwrap();
    hist_seed
        .upsert_autostart_model(
            &xf_store::UpsertAutostartInput {
                enabled: false,
                priority: 20,
                max_retries: 2,
                retry_interval_seconds: 5,
                model_name: "qwen2.5-instruct".to_string(),
                model_uid: "auto-off".to_string(),
                launch: json!({
                    "model_name": "qwen2.5-instruct",
                    "model_uid": "auto-off",
                    "model_type": "LLM",
                    "model_engine": "vllm",
                    "adapter_mode": "mock",
                    "require_xinference_v420": false
                }),
            },
            "admin",
        )
        .unwrap();
    drop(hist_seed);

    let (state2, app2) = build_test_state(&home, false, true);
    let mut auto_ready = false;
    for _ in 0..100 {
        let (st, _) = get_json(&app2, "/v1/models/auto-on").await;
        if st == StatusCode::OK {
            auto_ready = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert!(auto_ready, "AutostartScheduler did not launch enabled entry after restart");
    let (st_off, _) = get_json(&app2, "/v1/models/auto-off").await;
    assert_ne!(st_off, StatusCode::OK, "disabled autostart entry must stay stopped");

    let (st_auto_list, auto_list) = get_json(&app2, "/v1/autostart/models").await;
    assert_eq!(st_auto_list, StatusCode::OK);
    assert_eq!(auto_list["models"][0]["state"]["status"], "active");

    // 5b. Updating autostart config after retry exhaustion clears retry count & triggers immediately (P2 #5).
    let (st_fail_seed, _) = post_json(
        &app2,
        "/v1/autostart/models",
        json!({
            "enabled": true,
            "priority": 30,
            "max_retries": 1,
            "retry_interval_seconds": 1,
            "model_name": "nonexistent-autostart-model",
            "model_uid": "auto-retry-reset",
            "launch": {
                "model_name": "nonexistent-autostart-model",
                "model_uid": "auto-retry-reset",
                "model_type": "LLM",
                "adapter_mode": "mock",
                "require_xinference_v420": false,
                "mock_load_fail": true
            }
        }),
    )
    .await;
    assert_eq!(st_fail_seed, StatusCode::OK);
    let mut exhausted = false;
    for _ in 0..80 {
        let (_, list_now) = get_json(&app2, "/v1/autostart/models").await;
        if let Some(entry) = list_now["models"]
            .as_array()
            .and_then(|arr| arr.iter().find(|m| m["launch"]["model_uid"] == "auto-retry-reset"))
        {
            if entry["state"]["status"] == "error"
                && entry["state"]["attempts"].as_u64().unwrap_or(0) >= 1
                && entry["state"]["message"] == "Autostart retry limit reached."
            {
                exhausted = true;
                break;
            }
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    assert!(exhausted, "autostart entry did not exhaust retries into failed");

    let (st_fix_save, _) = post_json(
        &app2,
        "/v1/autostart/models",
        json!({
            "enabled": true,
            "priority": 30,
            "max_retries": 1,
            "retry_interval_seconds": 1,
            "model_name": "qwen2.5-instruct",
            "model_uid": "auto-retry-reset",
            "launch": {
                "model_name": "qwen2.5-instruct",
                "model_uid": "auto-retry-reset",
                "model_type": "LLM",
                "model_engine": "vllm",
                "adapter_mode": "mock",
                "require_xinference_v420": false
            }
        }),
    )
    .await;
    assert_eq!(st_fix_save, StatusCode::OK);
    let mut reset_ready = false;
    for _ in 0..80 {
        let (st, _) = get_json(&app2, "/v1/models/auto-retry-reset").await;
        if st == StatusCode::OK {
            reset_ready = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert!(reset_ready, "saving updated autostart config did not clear retry limit without restart");

    state2.supervisor.shutdown_all().await;
}
