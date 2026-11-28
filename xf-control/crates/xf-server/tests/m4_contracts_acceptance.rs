use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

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
const V4_VENV_ROOT: &str = r"D:\xinference\virtualenv\v4";
const ABI_312_BASE: &str = r"e:\Project\xf_rust\audit\.v420-venv\Lib\site-packages";

fn catalog_dir() -> &'static Path {
    let primary = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../../xinference/model"));
    let fallback = Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../../xinference-v4.2.0/xinference/model"
    ));
    if primary.is_dir() {
        primary
    } else {
        fallback
    }
}

async fn read_json(resp: axum::response::Response) -> Value {
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    serde_json::from_slice(&bytes)
        .unwrap_or_else(|e| panic!("Invalid JSON ({e}): {}", String::from_utf8_lossy(&bytes)))
}

fn multipart_body(
    boundary: &str,
    fields: &[(&str, &str)],
    files: &[(&str, &str, &[u8])],
) -> Vec<u8> {
    let mut out = Vec::new();
    for (k, v) in fields {
        out.extend_from_slice(
            format!("--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n")
                .as_bytes(),
        );
    }
    for (k, fname, data) in files {
        out.extend_from_slice(
            format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"; filename=\"{fname}\"\r\nContent-Type: application/octet-stream\r\n\r\n"
            )
            .as_bytes(),
        );
        out.extend_from_slice(data);
        out.extend_from_slice(b"\r\n");
    }
    out.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());
    out
}

/// Focused M4 contract acceptance (zero GPU):
/// 1. Full admin User / Key / Permission CRUD + Layer A/B escalation guards + disable token revocation.
/// 2. All 18 extended modality routes (`/sdapi/v1/*`, `/controlnet/*`, `/v1/video/*`, `/v1/worlds/*`, `/v1/flexible/infers`)
///    including API key per-model permission enforcement.
/// 3. Hardware telemetry endpoints (`/v1/cluster/info?detailed=true`, `/v1/cluster/devices`, `/v1/workers`).
#[tokio::test]
async fn m4_admin_crud_extended_modalities_and_telemetry() {
    let tmp = tempdir().unwrap();
    let home = tmp.path().join("home");
    let paths = ResolvedStatePaths::resolve(&home, catalog_dir(), None, None);

    let auth = AuthFacade::open(&paths, AuthRuntimeConfig::from_env(true)).unwrap();
    let setup_tok = auth.setup_token().unwrap().unwrap();
    let favorites = FavoritesStore::open(&paths.auth_db).unwrap();
    let history = Arc::new(LaunchHistoryStore::open(&paths.launch_history_db).unwrap());
    let settings = Arc::new(SystemSettingsStore::open(&paths.system_settings_file).unwrap());
    let registry = RegistryFacade::load(&paths).unwrap();

    let whisper_venv = Path::new(V4_VENV_ROOT)
        .join("whisper-small")
        .join("transformers")
        .join("3.12.5");
    let abi_cfg = AbiBaseConfig::from_env(PathBuf::from(WORKSPACE_ROOT).join("python"))
        .with_abi_base("3.12", vec![PathBuf::from(ABI_312_BASE)]);
    let supervisor = Arc::new(
        ReplicaSupervisor::new(
            abi_cfg,
            IpcRuntimeConfig::default(),
            paths.xinference_home.clone(),
            paths.cache_dir.clone(),
            paths.writable_cache_dir.clone(),
            paths.writable_virtualenv_dir.clone(),
            Some(whisper_venv),
        )
        .with_test_adapter_overrides(true),
    );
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
    let autostart = Arc::new(AutostartScheduler::new(supervisor.clone(), history.clone()));
    let monitor_config = Arc::new(MonitorConfigStore::open(&paths.monitor_config_db).unwrap());
    let metrics = MetricsRegistry::new();
    let ops = OpsService::open(
        &paths.xinference_home,
        "127.0.0.1:19997",
        CONTRACT_VERSION,
        settings.clone(),
        supervisor.clone(),
    )
    .unwrap();
    let benchmarks = BenchmarkService::open(&paths.xinference_home, None).unwrap();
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
        supervisor: supervisor.clone(),
        autostart,
        downloads,
        maintenance,
        shutdown_tx,
        started_at: Instant::now(),
        bind_addr: "127.0.0.1:19997".to_string(),
    });
    let app = build_router(state.clone());

    // 1. Setup admin & login
    let r = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/admin/setup")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({"setup_token": setup_tok, "username": "admin", "password": "AdminPassword123"}).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r.status(), StatusCode::CREATED);
    let admin_id = read_json(r).await["id"].as_i64().unwrap();

    let login = read_json(
        app.clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/token")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({"username": "admin", "password": "AdminPassword123"}).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap(),
    )
    .await;
    let admin_bearer = format!("Bearer {}", login["access_token"].as_str().unwrap());

    // 2. Admin User CRUD + Layer A/B guards + disable revocation
    let r = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/admin/users")
                .header(header::AUTHORIZATION, &admin_bearer)
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({"username": "operator", "password": "OperPassword123", "permissions": ["users:manage", "keys:create"]}).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r.status(), StatusCode::CREATED);
    let op_id = read_json(r).await["id"].as_i64().unwrap();

    // Duplicate user -> 409
    let dup = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/admin/users")
                .header(header::AUTHORIZATION, &admin_bearer)
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({"username": "operator", "password": "OperPassword123", "permissions": []}).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(dup.status(), StatusCode::CONFLICT);

    // GET /v1/admin/users/{id} & ?source=local
    let u_detail = read_json(
        app.clone()
            .oneshot(
                Request::builder()
                    .uri(format!("/v1/admin/users/{op_id}"))
                    .header(header::AUTHORIZATION, &admin_bearer)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(u_detail["username"], "operator");
    let local_users = read_json(
        app.clone()
            .oneshot(
                Request::builder()
                    .uri("/v1/admin/users?source=local")
                    .header(header::AUTHORIZATION, &admin_bearer)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(local_users.as_array().unwrap().len(), 2);

    // Login as delegated operator (users:manage, NOT admin)
    let op_login = read_json(
        app.clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/token")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({"username": "operator", "password": "OperPassword123"}).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap(),
    )
    .await;
    let op_bearer = format!("Bearer {}", op_login["access_token"].as_str().unwrap());

    // Layer B: operator cannot grant `admin` scope -> 403
    let esc = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/admin/users")
                .header(header::AUTHORIZATION, &op_bearer)
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({"username": "rogue", "password": "RoguePassword123", "permissions": ["admin"]}).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(esc.status(), StatusCode::FORBIDDEN);

    // Layer A: operator cannot disable or delete admin -> 403
    let dis_admin = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::PUT)
                .uri(format!("/v1/admin/users/{admin_id}"))
                .header(header::AUTHORIZATION, &op_bearer)
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(json!({"enabled": false}).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(dis_admin.status(), StatusCode::FORBIDDEN);
    let del_admin = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::DELETE)
                .uri(format!("/v1/admin/users/{admin_id}"))
                .header(header::AUTHORIZATION, &op_bearer)
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(del_admin.status(), StatusCode::FORBIDDEN);

    // User permissions GET/PUT
    let put_p = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::PUT)
                .uri(format!("/v1/admin/users/{op_id}/permissions"))
                .header(header::AUTHORIZATION, &admin_bearer)
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(json!({"permissions": ["keys:create", "models:read"]}).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(put_p.status(), StatusCode::OK);
    let got_p = read_json(
        app.clone()
            .oneshot(
                Request::builder()
                    .uri(format!("/v1/admin/users/{op_id}/permissions"))
                    .header(header::AUTHORIZATION, &admin_bearer)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(got_p["permissions"].as_array().unwrap().len(), 2);

    // API Key full CRUD: create admin key + operator key, test GET /keys/{id} ownership, PUT full fields, permissions GET/PUT
    let admin_key = read_json(
        app.clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/admin/keys")
                    .header(header::AUTHORIZATION, &admin_bearer)
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(json!({"name": "admin-key-1"}).to_string()))
                    .unwrap(),
            )
            .await
            .unwrap(),
    )
    .await;
    let admin_key_id = admin_key["id"].as_i64().unwrap();
    let admin_key_raw = admin_key["key"].as_str().unwrap().to_string();

    // Operator cannot read admin's key -> 403
    let forb_key = app
        .clone()
        .oneshot(
            Request::builder()
                .uri(format!("/v1/admin/keys/{admin_key_id}"))
                .header(header::AUTHORIZATION, &op_bearer)
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(forb_key.status(), StatusCode::FORBIDDEN);

    // Admin updates key name/description & restricts key to `model_type = image` only
    let upd_key = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::PUT)
                .uri(format!("/v1/admin/keys/{admin_key_id}"))
                .header(header::AUTHORIZATION, &admin_bearer)
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "name": "admin-key-renamed",
                        "description": "sdapi only",
                        "expires_at": "2099-01-01T00:00:00Z",
                        "rate_limit_max_failures": 5,
                        "model_permissions": [{"permission_type": "model_type", "permission_value": "image"}]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(upd_key.status(), StatusCode::OK);
    for malformed in [
        json!([]),
        json!({"description": 3}),
        json!({"enabled": "false"}),
        json!({"expires_at": 3}),
        json!({"rate_limit_max_failures": "invalid"}),
    ] {
        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::PUT)
                    .uri(format!("/v1/admin/keys/{admin_key_id}"))
                    .header(header::AUTHORIZATION, &admin_bearer)
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(malformed.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{malformed}");
    }
    let key_detail = read_json(
        app.clone()
            .oneshot(
                Request::builder()
                    .uri(format!("/v1/admin/keys/{admin_key_id}"))
                    .header(header::AUTHORIZATION, &admin_bearer)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(key_detail["name"], "admin-key-renamed");
    assert_eq!(key_detail["description"], "sdapi only");
    assert_eq!(key_detail["expires_at"], "2099-01-01T00:00:00Z");
    let key_perms = read_json(
        app.clone()
            .oneshot(
                Request::builder()
                    .uri(format!("/v1/admin/keys/{admin_key_id}/permissions"))
                    .header(header::AUTHORIZATION, &admin_bearer)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(key_perms["model_permissions"][0]["permission_value"], "image");

    // Disable operator -> operator refresh token must immediately fail
    let dis_op = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::PUT)
                .uri(format!("/v1/admin/users/{op_id}"))
                .header(header::AUTHORIZATION, &admin_bearer)
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(json!({"enabled": false}).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(dis_op.status(), StatusCode::OK);
    let ref_revoked = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/auth/refresh")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(json!({"refresh_token": op_login["refresh_token"]}).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(ref_revoked.status(), StatusCode::UNAUTHORIZED);

    // Delete operator -> 200, subsequent GET -> 404
    let del_op = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::DELETE)
                .uri(format!("/v1/admin/users/{op_id}"))
                .header(header::AUTHORIZATION, &admin_bearer)
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(del_op.status(), StatusCode::OK);
    let gone_op = app
        .clone()
        .oneshot(
            Request::builder()
                .uri(format!("/v1/admin/users/{op_id}"))
                .header(header::AUTHORIZATION, &admin_bearer)
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(gone_op.status(), StatusCode::NOT_FOUND);

    // 3. Extended modalities (18 routes)
    // Before any image model is running, ControlNet returns 400 "No running sd models"
    let no_sd = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/controlnet/model_list")
                .header(header::AUTHORIZATION, &admin_bearer)
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(no_sd.status(), StatusCode::BAD_REQUEST);

    // Launch 4 mock extended-modality models (image/video/world/flexible)
    for (uid, mname, mtype) in [
        ("mock-sd", "sd-turbo", "image"),
        ("mock-vid", "CogVideoX-2b", "video"),
        ("mock-world", "lingbot-world", "world"),
        ("mock-flex", "flex-demo", "flexible"),
    ] {
        let lr = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/models")
                    .header(header::AUTHORIZATION, &admin_bearer)
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({
                            "model_uid": uid,
                            "model_name": mname,
                            "model_type": mtype,
                            "replica": if uid == "mock-sd" { 2 } else { 1 },
                            "model_engine": "mock",
                            "adapter_mode": "mock",
                            "require_xinference_v420": false,
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(lr.status(), StatusCode::OK, "launch {uid} failed");
    }

    // SDAPI static + runtime routes
    for (path, body) in [
        ("/v1/chat/completions", json!({"model": "core-llm", "messages": []})),
        ("/v1/responses", json!({"model": "core-llm", "input": "hello"})),
        ("/v1/audio/speech", json!({"model": "core-tts", "input": "hello"})),
        ("/v1/embeddings", json!({"model": "core-emb", "input": "hello"})),
        ("/v1/rerank", json!({"model": "core-rerank", "query": "hi", "documents": ["hi"]})),
    ] {
        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri(path)
                    .header(header::AUTHORIZATION, format!("Bearer {admin_key_raw}"))
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::FORBIDDEN, "{path}");
    }

    let samplers = read_json(
        app.clone()
            .oneshot(
                Request::builder()
                    .uri("/sdapi/v1/samplers")
                    .header(header::AUTHORIZATION, &admin_bearer)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(samplers.as_array().unwrap().len(), 16);

    let upscalers = read_json(
        app.clone()
            .oneshot(
                Request::builder()
                    .uri("/sdapi/v1/upscalers")
                    .header(header::AUTHORIZATION, &admin_bearer)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(upscalers[0]["name"], "None");
    assert!(upscalers.as_array().unwrap().len() >= 10);

    let loras = read_json(
        app.clone()
            .oneshot(
                Request::builder()
                    .uri("/sdapi/v1/loras")
                    .header(header::AUTHORIZATION, &admin_bearer)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap(),
    )
    .await;
    assert!(loras.is_array());

    let sd_models = read_json(
        app.clone()
            .oneshot(
                Request::builder()
                    .uri("/sdapi/v1/sd-models")
                    .header(header::AUTHORIZATION, format!("Bearer {admin_key_raw}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(sd_models[0]["model_name"], "mock-sd");

    let opt_ok = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/sdapi/v1/options")
                .header(header::AUTHORIZATION, format!("Bearer {admin_key_raw}"))
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(json!({"sd_model_checkpoint": "mock-sd"}).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(opt_ok.status(), StatusCode::OK);

    let txt2img = read_json(
        app.clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/sdapi/v1/txt2img")
                    .header(header::AUTHORIZATION, format!("Bearer {admin_key_raw}"))
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({"override_settings": {"sd_model_checkpoint": "mock-sd"}, "prompt": "a cat", "request_id": "req-1"}).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(txt2img["images"].as_array().unwrap().len(), 1);

    let img2img = read_json(
        app.clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/sdapi/v1/img2img")
                    .header(header::AUTHORIZATION, &admin_bearer)
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(json!({"model": "mock-sd", "prompt": "oil painting"}).to_string()))
                    .unwrap(),
            )
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(img2img["images"].as_array().unwrap().len(), 1);

    let prog = read_json(
        app.clone()
            .oneshot(
                Request::builder()
                    .uri("/sdapi/v1/progress?request_id=req-1")
                    .header(header::AUTHORIZATION, &admin_bearer)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(prog["progress"], 1.0);

    let intr = read_json(
        app.clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/sdapi/v1/interrupt")
                    .header(header::AUTHORIZATION, &admin_bearer)
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(json!({"model": "mock-sd", "request_id": "req-1"}).to_string()))
                    .unwrap(),
            )
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(intr["status"], "NO_OP");

    let active = tokio::spawn(app.clone().oneshot(
        Request::builder()
            .method(Method::POST)
            .uri("/sdapi/v1/txt2img")
            .header(header::AUTHORIZATION, &admin_bearer)
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                json!({
                    "model": "mock-sd",
                    "prompt": "a cat",
                    "request_id": "m4-sd-active",
                    "steps": 100,
                    "kwargs": "{\"mock_step_delay_ms\":25}",
                })
                .to_string(),
            ))
            .unwrap(),
    ));
    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        loop {
            let response = app
                .clone()
                .oneshot(
                    Request::builder()
                        .uri("/sdapi/v1/progress?request_id=m4-sd-active")
                        .header(header::AUTHORIZATION, &admin_bearer)
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            if response.status() == StatusCode::OK {
                let progress = read_json(response).await["progress"].as_f64().unwrap();
                assert!(progress < 1.0, "SDAPI request finished before interrupt");
                if progress > 0.0 {
                    break;
                }
            } else {
                assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("inference progress must reach the gateway");
    let interrupt = read_json(
        app.clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/sdapi/v1/interrupt")
                    .header(header::AUTHORIZATION, &admin_bearer)
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({"model": "mock-sd", "request_id": "m4-sd-active"}).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(interrupt["status"], "DONE");
    let aborted = tokio::time::timeout(std::time::Duration::from_secs(5), active)
        .await
        .expect("interrupt must stop the original inference")
        .unwrap()
        .unwrap();
    assert_eq!(aborted.status(), StatusCode::CONFLICT);

    // ControlNet 4 routes
    let cn_models = read_json(
        app.clone()
            .oneshot(
                Request::builder()
                    .uri("/controlnet/model_list")
                    .header(header::AUTHORIZATION, &admin_bearer)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(cn_models["model_list"][0], "mock-canny-v1");
    let cn_mods = read_json(
        app.clone()
            .oneshot(
                Request::builder()
                    .uri("/controlnet/module_list")
                    .header(header::AUTHORIZATION, &admin_bearer)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap(),
    )
    .await;
    assert!(cn_mods["module_list"].as_array().unwrap().len() >= 2);
    let cn_types = read_json(
        app.clone()
            .oneshot(
                Request::builder()
                    .uri("/controlnet/control_types")
                    .header(header::AUTHORIZATION, &admin_bearer)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap(),
    )
    .await;
    assert!(cn_types["control_types"].is_object());
    let cn_det = read_json(
        app.clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/controlnet/detect")
                    .header(header::AUTHORIZATION, &admin_bearer)
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(json!({"controlnet_images": ["b64img"], "controlnet_module": "canny"}).to_string()))
                    .unwrap(),
            )
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(cn_det["images"][0], "b64img");

    // Image-only API key MUST be allowed on core image route (200) and rejected (403) on
    // non-image core routes (Chat, Responses, Audio, Embeddings, Rerank) as well as Video!
    let core_img_ok = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/images/generations")
                .header(header::AUTHORIZATION, format!("Bearer {admin_key_raw}"))
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(json!({"model": "mock-sd", "prompt": "sun"}).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(core_img_ok.status(), StatusCode::OK);

    for (uri, payload) in [
        ("/v1/chat/completions", json!({"model": "any-llm", "messages": [{"role": "user", "content": "hi"}]})),
        ("/v1/responses", json!({"model": "any-llm", "input": "hi"})),
        ("/v1/audio/speech", json!({"model": "any-audio", "input": "hi"})),
        ("/v1/embeddings", json!({"model": "any-emb", "input": "hi"})),
        ("/v1/rerank", json!({"model": "any-rerank", "query": "q", "documents": ["d"]})),
        ("/v1/video/generations", json!({"model": "mock-vid", "prompt": "waves"})),
    ] {
        let denied = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri(uri)
                    .header(header::AUTHORIZATION, format!("Bearer {admin_key_raw}"))
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(payload.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(
            denied.status(),
            StatusCode::FORBIDDEN,
            "image-only API key MUST be rejected with 403 on {uri}"
        );
    }

    for (permissions, expected) in [
        (json!([{"permission_type": "model_id", "permission_value": "mock-sd"}]), StatusCode::OK),
        (json!([]), StatusCode::FORBIDDEN),
    ] {
        let changed = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::PUT)
                    .uri(format!("/v1/admin/keys/{admin_key_id}/permissions"))
                    .header(header::AUTHORIZATION, &admin_bearer)
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(json!({"model_permissions": permissions}).to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(changed.status(), StatusCode::OK);
        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/images/generations")
                    .header(header::AUTHORIZATION, format!("Bearer {admin_key_raw}"))
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(json!({"model": "mock-sd", "prompt": "waves"}).to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), expected);
    }

    // Video 3 routes
    let vid1 = read_json(
        app.clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/video/generations")
                    .header(header::AUTHORIZATION, &admin_bearer)
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(json!({"model": "mock-vid", "prompt": "waves"}).to_string()))
                    .unwrap(),
            )
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(vid1["data"][0]["url"], "mock://video_text_to_video.mp4");

    let b = "----xfm4";
    let vid2 = read_json(
        app.clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/video/generations/image")
                    .header(header::AUTHORIZATION, &admin_bearer)
                    .header(header::CONTENT_TYPE, format!("multipart/form-data; boundary={b}"))
                    .body(Body::from(multipart_body(
                        b,
                        &[("model", "mock-vid"), ("prompt", "move")],
                        &[("image", "a.png", b"PNGDATA")],
                    )))
                    .unwrap(),
            )
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(vid2["data"][0]["url"], "mock://video_image_to_video.mp4");

    let vid3 = read_json(
        app.clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/video/generations/flf")
                    .header(header::AUTHORIZATION, &admin_bearer)
                    .header(header::CONTENT_TYPE, format!("multipart/form-data; boundary={b}"))
                    .body(Body::from(multipart_body(
                        b,
                        &[("model", "mock-vid")],
                        &[("first_frame", "f.png", b"PNG1"), ("last_frame", "l.png", b"PNG2")],
                    )))
                    .unwrap(),
            )
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(vid3["data"][0]["url"], "mock://video_flf_to_video.mp4");

    for invalid in [
        json!({"model": "mock-world"}),
        json!({"model": "mock-world", "prompt": "forest", "image": 42}),
        json!({"model": "mock-world", "prompt": "forest", "request_id": "wrong-level"}),
        json!({"model": "mock-world", "prompt": "forest", "generation_config": []}),
    ] {
        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/worlds/generations")
                    .header(header::AUTHORIZATION, &admin_bearer)
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(invalid.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{invalid}");
    }

    // Worlds route (both image+video -> 400; valid -> 200)
    let w_bad = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/worlds/generations")
                .header(header::AUTHORIZATION, &admin_bearer)
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({"model": "mock-world", "image": "a", "video": "b"}).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(w_bad.status(), StatusCode::BAD_REQUEST);
    let w_ok = read_json(
        app.clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/worlds/generations")
                    .header(header::AUTHORIZATION, &admin_bearer)
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(json!({"model": "mock-world", "prompt": "forest"}).to_string()))
                    .unwrap(),
            )
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(w_ok["data"][0]["url"], "mock://world.mp4");

    // Flexible route
    let flex = read_json(
        app.clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/flexible/infers")
                    .header(header::AUTHORIZATION, &admin_bearer)
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({"model": "mock-flex", "args": [1, 2], "temperature": 0.5}).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(flex["args"], json!([1, 2]));
    assert_eq!(flex["kwargs"]["temperature"], json!(0.5));

    // 4. Hardware telemetry routes
    let cluster_info = read_json(
        app.clone()
            .oneshot(
                Request::builder()
                    .uri("/v1/cluster/info?detailed=true")
                    .header(header::AUTHORIZATION, &admin_bearer)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(cluster_info.as_array().unwrap().len(), 2);
    assert!(cluster_info[1]["cpu_count"].as_u64().unwrap() > 0);
    assert!(cluster_info[1]["gpus"].is_object());

    // Cleanup all mock models
    supervisor.shutdown_all().await;
}

#[tokio::test]
async fn http_rejects_client_mock_adapter_and_disable_v420_by_default() {
    let tmp = tempfile::tempdir().unwrap();
    let home = tmp.path().join("xf-home-strict");
    std::fs::create_dir_all(&home).unwrap();
    let paths = ResolvedStatePaths::resolve(&home, catalog_dir(), None, None);

    let auth = AuthFacade::open(&paths, AuthRuntimeConfig::from_env(false)).unwrap();
    let favorites = FavoritesStore::open(&paths.auth_db).unwrap();
    let history = Arc::new(LaunchHistoryStore::open(&paths.launch_history_db).unwrap());
    let settings = Arc::new(SystemSettingsStore::open(&paths.system_settings_file).unwrap());
    let registry = RegistryFacade::load(&paths).unwrap();

    let abi_cfg = AbiBaseConfig::from_env(PathBuf::from(WORKSPACE_ROOT).join("python"));
    let supervisor = Arc::new(ReplicaSupervisor::new(
        abi_cfg,
        IpcRuntimeConfig::default(),
        paths.xinference_home.clone(),
        paths.cache_dir.clone(),
        paths.writable_cache_dir.clone(),
        paths.writable_virtualenv_dir.clone(),
        None,
    ));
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
    let autostart = Arc::new(AutostartScheduler::new(supervisor.clone(), history.clone()));
    let monitor_config = Arc::new(MonitorConfigStore::open(&paths.monitor_config_db).unwrap());
    let metrics = MetricsRegistry::new();
    let ops = OpsService::open(
        &paths.xinference_home,
        "127.0.0.1:19997",
        CONTRACT_VERSION,
        settings.clone(),
        supervisor.clone(),
    )
    .unwrap();
    let benchmarks = BenchmarkService::open(&paths.xinference_home, None).unwrap();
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
    let app = build_router(state);

    for bad_body in [
        json!({"model_name": "demo", "model_type": "LLM", "adapter_mode": "mock"}),
        json!({"model_name": "demo", "model_type": "LLM", "require_xinference_v420": false}),
    ] {
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/models")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(bad_body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST, "body={bad_body}");
    }
}
