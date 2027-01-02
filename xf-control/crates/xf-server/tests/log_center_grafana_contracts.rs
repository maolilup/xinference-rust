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

mod log_center_cases;
