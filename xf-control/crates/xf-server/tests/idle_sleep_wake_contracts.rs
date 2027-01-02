mod support;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::http::{header, Method, Request, StatusCode};
use axum::Router;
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

fn build_app(home: &Path) -> (Arc<AppState>, Router) {
    let paths =
        ResolvedStatePaths::resolve_with_lookup(home, support::catalog_dir(), None, None, |_| None);
    let auth = AuthFacade::open(&paths, AuthRuntimeConfig::from_env(false)).unwrap();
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

async fn call(app: &Router, method: Method, uri: &str, body: Value) -> (StatusCode, Value) {
    let mut request = Request::builder().method(method).uri(uri);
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

#[tokio::test]
async fn idle_sleep_ready_warm_cold_coalesced_wake_and_manual_stop() {
    let temp = tempdir().unwrap();
    let (state, app) = build_app(&temp.path().join("home"));

    // 1. Launch mock LLM with 1s WARM / 2s COLD policy
    let (status, launched) = call(
        &app,
        Method::POST,
        "/v1/models?wait_ready=true",
        json!({
            "model_uid": "sleep-demo",
            "model_name": "sleep-demo",
            "model_type": "LLM",
            "adapter_mode": "mock",
            "max_in_flight": 16,
            "mock_load_delay_ms": 200,
            "idle_sleep": {
                "enabled": true,
                "idle_unload_seconds": 1,
                "idle_exit_seconds": 2,
                "restore_on_demand": true
            }
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "launch failed: {launched}");
    assert_eq!(
        state.supervisor.instance_status("sleep-demo").as_deref(),
        Some("READY")
    );

    let initial_pids = state
        .supervisor
        .list_instances()
        .into_iter()
        .find(|i| i.model_uid == "sleep-demo")
        .unwrap()
        .pids;
    assert_eq!(initial_pids.len(), 1);
    let pid_initial = initial_pids[0];

    // 2. Wait >1s -> reap transitions READY -> WARM (same worker PID kept alive, /v1/models still lists it)
    tokio::time::sleep(Duration::from_millis(1100)).await;
    state.supervisor.reap_idle_models_once().await;
    assert_eq!(
        state.supervisor.instance_status("sleep-demo").as_deref(),
        Some("WARM")
    );
    let warm_pids = state
        .supervisor
        .list_instances()
        .into_iter()
        .find(|i| i.model_uid == "sleep-demo")
        .unwrap()
        .pids;
    assert_eq!(
        warm_pids,
        vec![pid_initial],
        "WARM sleep must keep the worker PID alive"
    );

    let (status, models_list) = call(&app, Method::GET, "/v1/models", Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    assert!(
        models_list["data"]
            .as_array()
            .unwrap()
            .iter()
            .any(|m| m["id"] == "sleep-demo"),
        "/v1/models must still expose WARM sleeping models"
    );

    // 3. Request wakes from WARM -> READY reusing the SAME worker PID
    let (status, chat) = call(
        &app,
        Method::POST,
        "/v1/chat/completions",
        json!({
            "model": "sleep-demo",
            "messages": [{"role": "user", "content": "wake from warm"}]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "warm wake chat failed: {chat}");
    assert_eq!(
        state.supervisor.instance_status("sleep-demo").as_deref(),
        Some("READY")
    );
    let after_warm_pids = state
        .supervisor
        .list_instances()
        .into_iter()
        .find(|i| i.model_uid == "sleep-demo")
        .unwrap()
        .pids;
    assert_eq!(
        after_warm_pids,
        vec![pid_initial],
        "WARM wake must reuse existing worker PID"
    );

    // 4. Wait >2s -> reap transitions READY -> WARM -> COLD (worker exits, pids empty, /v1/models still lists it)
    tokio::time::sleep(Duration::from_millis(2150)).await;
    state.supervisor.reap_idle_models_once().await;
    assert_eq!(
        state.supervisor.instance_status("sleep-demo").as_deref(),
        Some("WARM")
    );
    state.supervisor.reap_idle_models_once().await;
    assert_eq!(
        state.supervisor.instance_status("sleep-demo").as_deref(),
        Some("COLD")
    );
    let cold_pids = state
        .supervisor
        .list_instances()
        .into_iter()
        .find(|i| i.model_uid == "sleep-demo")
        .unwrap()
        .pids;
    assert!(cold_pids.is_empty(), "COLD sleep must exit worker process");

    let (status, models_list) = call(&app, Method::GET, "/v1/models", Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    assert!(
        models_list["data"]
            .as_array()
            .unwrap()
            .iter()
            .any(|m| m["id"] == "sleep-demo"),
        "/v1/models must still expose COLD sleeping models"
    );

    // 5. 10 concurrent requests from COLD coalesce into a single worker load
    let mut handles = Vec::new();
    for i in 0..10 {
        let app_clone = app.clone();
        handles.push(tokio::spawn(async move {
            call(
                &app_clone,
                Method::POST,
                "/v1/chat/completions",
                json!({
                    "model": "sleep-demo",
                    "messages": [{"role": "user", "content": format!("concurrent-{i}")}]
                }),
            )
            .await
        }));
    }
    for h in handles {
        let (st, resp) = h.await.unwrap();
        assert_eq!(st, StatusCode::OK, "coalesced cold wake failed: {resp}");
    }
    assert_eq!(
        state.supervisor.instance_status("sleep-demo").as_deref(),
        Some("READY")
    );
    let after_cold_pids = state
        .supervisor
        .list_instances()
        .into_iter()
        .find(|i| i.model_uid == "sleep-demo")
        .unwrap()
        .pids;
    assert_eq!(after_cold_pids.len(), 1);
    assert_ne!(
        after_cold_pids[0], pid_initial,
        "COLD wake spawns a fresh worker PID"
    );

    // 6. Manual terminate removes deployment; subsequent requests MUST return 404 (never auto-wake)
    let (status, _) = call(&app, Method::DELETE, "/v1/models/sleep-demo", Value::Null).await;
    assert_eq!(status, StatusCode::OK);
    let (status, _) = call(
        &app,
        Method::POST,
        "/v1/chat/completions",
        json!({
            "model": "sleep-demo",
            "messages": [{"role": "user", "content": "should not wake"}]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    state.supervisor.shutdown_all().await;
}

#[tokio::test]
async fn autostart_restore_on_demand_registers_cold_and_wakes_on_first_request() {
    let temp = tempdir().unwrap();
    let (state, app) = build_app(&temp.path().join("home"));

    // Save autostart entry with restore_on_demand = true
    let (status, _) = call(
        &app,
        Method::POST,
        "/v1/autostart/models",
        json!({
            "enabled": true,
            "priority": 100,
            "launch": {
                "model_uid": "ondemand-demo",
                "model_name": "ondemand-demo",
                "model_type": "LLM",
                "adapter_mode": "mock",
                "idle_sleep": {
                    "enabled": true,
                    "idle_unload_seconds": 900,
                    "idle_exit_seconds": 1800,
                    "restore_on_demand": true
                }
            }
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    // Run autostart reconciliation: must register COLD without spawning worker
    state.autostart.run_once().await;
    assert_eq!(
        state.supervisor.instance_status("ondemand-demo").as_deref(),
        Some("COLD")
    );
    let cold_pids = state
        .supervisor
        .list_instances()
        .into_iter()
        .find(|i| i.model_uid == "ondemand-demo")
        .unwrap()
        .pids;
    assert!(cold_pids.is_empty());

    // Running autostart again must NOT eagerly launch the COLD model
    state.autostart.run_once().await;
    assert_eq!(
        state.supervisor.instance_status("ondemand-demo").as_deref(),
        Some("COLD")
    );

    // First inference request wakes it to READY
    let (status, resp) = call(
        &app,
        Method::POST,
        "/v1/chat/completions",
        json!({
            "model": "ondemand-demo",
            "messages": [{"role": "user", "content": "first request"}]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "on-demand wake failed: {resp}");
    assert_eq!(
        state.supervisor.instance_status("ondemand-demo").as_deref(),
        Some("READY")
    );
    state.supervisor.shutdown_all().await;
}

#[tokio::test]
async fn idle_fix_scaled_cold_restore_and_activity_lease() {
    let temp = tempdir().unwrap();
    let (state, app) = build_app(&temp.path().join("home"));
    let uid = "scale-sleep";
    let path = "/v1/models/scale-sleep/replicas";
    let (status, reply) = call(&app, Method::POST, "/v1/models?wait_ready=true", json!({
        "model_uid": uid, "model_name": uid, "model_type":"LLM", "adapter_mode":"mock",
        "n_gpu":null, "idle_sleep":{"enabled":true,"idle_unload_seconds":0,"idle_exit_seconds":1}
    })).await;
    assert_eq!(status, 200, "{reply}");
    let (status, reply) = call(&app, Method::POST, path, json!({"replica":2,"n_gpu":0})).await;
    assert_eq!(status, 200, "{reply}");
    assert_eq!(
        call(&app, Method::DELETE, &format!("{path}/0"), Value::Null)
            .await
            .0,
        200
    );
    let (_, _, lease) = state
        .supervisor
        .pick_session_or_wake(uid, None)
        .await
        .unwrap();
    tokio::time::sleep(Duration::from_millis(1150)).await;
    state.supervisor.reap_idle_models_once().await;
    assert_eq!(
        state.supervisor.instance_status(uid).as_deref(),
        Some("READY")
    );
    drop(lease);
    tokio::time::sleep(Duration::from_millis(1150)).await;
    state.supervisor.reap_idle_models_once().await;
    assert_eq!(
        state.supervisor.instance_status(uid).as_deref(),
        Some("COLD")
    );
    let (_, _, _lease) = state
        .supervisor
        .pick_session_or_wake(uid, None)
        .await
        .unwrap();
    let (_, replicas) = call(&app, Method::GET, path, Value::Null).await;
    let ids: Vec<_> = replicas
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["replica_id"].clone())
        .collect();
    assert_eq!(ids, vec![json!(1), json!(2)]);
    drop(_lease);
    assert_eq!(
        call(&app, Method::DELETE, "/v1/models/scale-sleep", Value::Null)
            .await
            .0,
        200
    );
}

#[tokio::test]
async fn idle_fix_sdapi_wakes_both_generators() {
    let temp = tempdir().unwrap();
    let (state, app) = build_app(&temp.path().join("home"));
    let uid = "mock-sd";
    let (status, reply) = call(&app,Method::POST,"/v1/models?wait_ready=true",json!({
        "model_uid":uid,"model_name":uid,"model_type":"image","model_engine":"diffusers","adapter_mode":"mock",
        "idle_sleep":{"enabled":true,"idle_unload_seconds":1,"idle_exit_seconds":2}
    })).await;
    assert_eq!(status, 200, "{reply}");
    for (method, expected) in [("txt2img", "WARM"), ("img2img", "COLD")] {
        tokio::time::sleep(Duration::from_millis(if expected == "COLD" {
            2150
        } else {
            1150
        }))
        .await;
        state.supervisor.reap_idle_models_once().await;
        if expected == "COLD" {
            state.supervisor.reap_idle_models_once().await;
        }
        assert_eq!(
            state.supervisor.instance_status(uid).as_deref(),
            Some(expected)
        );
        let (status, res) = call(
            &app,
            Method::POST,
            &format!("/sdapi/v1/{method}"),
            json!({"model":uid,"prompt":"a cat"}),
        )
        .await;
        assert_eq!(status, 200, "{res}");
        assert_eq!(res["images"].as_array().unwrap().len(), 1);
        assert_eq!(
            state.supervisor.instance_status(uid).as_deref(),
            Some("READY")
        );
    }
    assert_eq!(
        call(&app, Method::DELETE, "/v1/models/mock-sd", Value::Null)
            .await
            .0,
        200
    );
}

// Pause a real lifecycle operation at the worker await. The record still says
// READY, just as it does during the unload RPC. Don't rely on a timer race.
#[tokio::test]
async fn idle_admission_waits_while_lifecycle_lock_is_held() {
    let temp = tempdir().unwrap();
    let (state, app) = build_app(&temp.path().join("home"));
    let uid = "admission";
    let (status, result) = call(
        &app,
        Method::POST,
        "/v1/models?wait_ready=true",
        json!({
            "model_uid":uid,"model_name":uid,"model_type":"LLM","adapter_mode":"mock",
            "n_gpu":null,"mock_load_delay_ms":100,
            "idle_sleep":{"enabled":true,"idle_unload_seconds":10,"idle_exit_seconds":20}
        }),
    )
    .await;
    assert_eq!(status, 200, "{result}");
    let scale = call(
        &app,
        Method::POST,
        "/v1/models/admission/replicas",
        json!({"replica":1,"n_gpu":0}),
    );
    tokio::pin!(scale);
    loop {
        tokio::select! {
            result = &mut scale => panic!("scale finished before loading: {result:?}"),
            _ = tokio::time::sleep(Duration::from_millis(5)) => {
                if state.supervisor.get_progress(uid).unwrap().status == "LOADING" { break; }
            }
        }
    }
    let request = state.supervisor.pick_session_or_wake(uid, None);
    tokio::pin!(request);
    assert!(futures_util::poll!(&mut request).is_pending());
    let realtime = state.supervisor.realtime_candidates_or_wake(uid);
    tokio::pin!(realtime);
    assert!(futures_util::poll!(&mut realtime).is_pending());
    assert_eq!(scale.await.0, 200);
    drop(request.await.unwrap());
    assert_eq!(realtime.await.unwrap().0.len(), 2);
    assert_eq!(
        call(&app, Method::DELETE, "/v1/models/admission", Value::Null)
            .await
            .0,
        200
    );
}
