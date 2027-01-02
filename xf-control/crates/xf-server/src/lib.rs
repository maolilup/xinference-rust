mod api_key_metrics_middleware;
pub mod app_state;
mod audit_middleware;
mod elasticsearch;
mod model_request_log;
pub mod auth_guard;
pub mod benchmark_service;
pub mod frontend;
pub mod hardware_probe;
pub mod hosted_supervisor;
pub mod metrics_registry;
mod model_gpu_memory;
pub mod multipart_parser;
pub mod oidc_service;
pub mod ops_service;
pub mod router;
pub mod routes;
pub mod runtime_log;
mod sse_framing;

pub use app_state::{AppState, SharedState};
pub use benchmark_service::BenchmarkService;
pub use metrics_registry::MetricsRegistry;
pub use oidc_service::OidcService;
pub use ops_service::OpsService;
pub use router::build_router;

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::Path;
    use std::sync::Arc;
    use std::time::Instant;

    use axum::body::Body;
    use axum::http::{header, Method, Request, StatusCode};
    use http_body_util::BodyExt;
    use serde_json::{json, Value};
    use tempfile::tempdir;
    use tower::ServiceExt;
    use xf_config::{
        AbiBaseConfig, AuthRuntimeConfig, IpcRuntimeConfig, RateLimitLayerConfig,
        RateLimitSettings, ResolvedStatePaths,
    };
    use xf_registry::RegistryFacade;
    use xf_runtime::{AutostartScheduler, DownloadManager, MaintenanceService, ReplicaSupervisor};
    use xf_store::{
        AuthFacade, FavoritesStore, LaunchHistoryStore, MonitorConfigStore, SystemSettingsStore,
    };

    use crate::routes::cluster_routes::CONTRACT_VERSION;
    use crate::{build_router, AppState, BenchmarkService, MetricsRegistry, OidcService, OpsService};

    async fn read_json(resp: axum::response::Response) -> Value {
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        serde_json::from_slice(&bytes).unwrap()
    }

    #[tokio::test]
    async fn m1_contracts_auth_ip_key_ban_catalog_favorites_and_static_shell() {
        let tmp = tempdir().unwrap();
        let home = tmp.path().join("xf_home");
        let dist = tmp.path().join("dist");
        fs::create_dir_all(dist.join("running-model")).unwrap();
        fs::write(dist.join("index.html"), "<html>INDEX</html>").unwrap();
        fs::write(
            dist.join("running-model").join("__shell__.html"),
            "<html>DYNAMIC_SHELL</html>",
        )
        .unwrap();
        fs::write(
            dist.join("running-model").join("__shell__.txt"),
            "RSC_PAYLOAD",
        )
        .unwrap();

        let primary = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../../xinference/model"));
        let fallback = Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../xinference-v4.2.0/xinference/model"
        ));
        let catalog_dir = if primary.is_dir() { primary } else { fallback };
        let paths = ResolvedStatePaths::resolve(&home, catalog_dir, None, Some(dist));
        let mut auth_cfg = AuthRuntimeConfig::from_env(true);
        auth_cfg.rate_limit = RateLimitSettings {
            ip: RateLimitLayerConfig {
                max_failures: 2,
                window_seconds: 60,
                ban_seconds: 120,
            },
            key: RateLimitLayerConfig {
                max_failures: 2,
                window_seconds: 60,
                ban_seconds: 120,
            },
        };

        let auth = AuthFacade::open(&paths, auth_cfg).unwrap();
        let setup_tok = auth.setup_token().unwrap().unwrap();
        let favorites = FavoritesStore::open(&paths.auth_db).unwrap();
        let history = Arc::new(LaunchHistoryStore::open(&paths.launch_history_db).unwrap());
        let settings = Arc::new(SystemSettingsStore::open(&paths.system_settings_file).unwrap());
        let registry = RegistryFacade::load(&paths).unwrap();
        let supervisor = Arc::new(ReplicaSupervisor::new(
            AbiBaseConfig::from_env(tmp.path().join("py")),
            IpcRuntimeConfig::default(),
            paths.xinference_home.clone(),
            paths.cache_dir.clone(),
            paths.writable_cache_dir.clone(),
            paths.writable_virtualenv_dir.clone(),
            None,
        ));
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
            paths.cache_dir.clone(),
            paths.xinference_home.clone(),
            "127.0.0.1:19997".to_string(),
        ));

        let autostart = Arc::new(AutostartScheduler::new(supervisor.clone(), history.clone()));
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
        let oidc = OidcService::new();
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

        // 1. Setup + login
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/admin/setup")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({"setup_token": setup_tok, "username": "admin", "password": "StrongPassword123"}).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::CREATED);

        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/token")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({"username": "admin", "password": "StrongPassword123"}).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let access_token = read_json(resp).await["access_token"]
            .as_str()
            .unwrap()
            .to_string();

        // 2. Authenticated /v1/models + v4.2.0 /v1/model_favorites (GET array / PUT / DELETE) + /v1/launch_history
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/v1/models")
                    .header(header::AUTHORIZATION, format!("Bearer {access_token}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(read_json(resp).await, json!({"object": "list", "data": []}));

        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::PUT)
                    .uri("/v1/model_favorites")
                    .header(header::AUTHORIZATION, format!("Bearer {access_token}"))
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(json!({"model_name": "whisper-small"}).to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(read_json(resp).await, json!({"status": "ok"}));

        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/v1/model_favorites")
                    .header(header::AUTHORIZATION, format!("Bearer {access_token}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(read_json(resp).await, json!(["whisper-small"]));

        // Launch history POST / GET / DELETE matching v4.2.0 schema
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/launch_history")
                    .header(header::AUTHORIZATION, format!("Bearer {access_token}"))
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({
                            "model_name": "whisper-small",
                            "model_uid": "whisper-small",
                            "data": {"model_name": "whisper-small", "model_type": "audio", "envs": {"SECRET": "1"}},
                            "ui_data": {"n_gpu": "auto"}
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(read_json(resp).await, json!({"status": "ok"}));

        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/v1/launch_history?scope=mine")
                    .header(header::AUTHORIZATION, format!("Bearer {access_token}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let hist = read_json(resp).await;
        assert_eq!(hist.as_array().unwrap().len(), 1);
        assert_eq!(hist[0]["is_owner"], true);
        assert_eq!(hist[0]["data"]["envs"]["SECRET"], "1");

        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::DELETE)
                    .uri("/v1/launch_history/whisper-small/whisper-small")
                    .header(header::AUTHORIZATION, format!("Bearer {access_token}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        // 3. IP ban (429 + X-Xinference-Error-Code: ip_banned + Retry-After) + admin security unban
        for _ in 0..2 {
            let r = app
                .clone()
                .oneshot(
                    Request::builder()
                        .uri("/v1/models")
                        .header(header::AUTHORIZATION, "Bearer xf-badkey0000000000000000000000000000000000000000")
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(r.status(), StatusCode::UNAUTHORIZED);
        }
        let banned = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/v1/models")
                    .header(header::AUTHORIZATION, format!("Bearer {access_token}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(banned.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(
            banned.headers().get("X-Xinference-Error-Code").unwrap(),
            "ip_banned"
        );
        assert!(banned.headers().get(header::RETRY_AFTER).is_some());

        // Admin can still reach /v1/admin/security/unban-all-ips even while IP banned
        let unban = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/admin/security/unban-all-ips")
                    .header(header::AUTHORIZATION, format!("Bearer {access_token}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(unban.status(), StatusCode::OK);
        assert_eq!(read_json(unban).await["unbanned"], 1);

        // 4. Key ban (429 + X-Xinference-Error-Code: key_banned + Retry-After)
        let key_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/admin/keys")
                    .header(header::AUTHORIZATION, format!("Bearer {access_token}"))
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(json!({"name": "ban-test"}).to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let kj = read_json(key_resp).await;
        let kid = kj["id"].as_i64().unwrap();
        let raw_key = kj["key"].as_str().unwrap().to_string();

        // API key cannot mutate /v1/model_favorites (PUT & DELETE must return 403)
        let fav_put_key = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::PUT)
                    .uri("/v1/model_favorites")
                    .header(header::AUTHORIZATION, format!("Bearer {raw_key}"))
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(json!({"model_name": "whisper-small"}).to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(fav_put_key.status(), StatusCode::FORBIDDEN);

        let fav_del_key = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::DELETE)
                    .uri("/v1/model_favorites")
                    .header(header::AUTHORIZATION, format!("Bearer {raw_key}"))
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(json!({"model_name": "whisper-small"}).to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(fav_del_key.status(), StatusCode::FORBIDDEN);

        // User session DELETE /v1/model_favorites succeeds
        let fav_del_user = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::DELETE)
                    .uri("/v1/model_favorites")
                    .header(header::AUTHORIZATION, format!("Bearer {access_token}"))
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(json!({"model_name": "whisper-small"}).to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(fav_del_user.status(), StatusCode::OK);
        assert_eq!(read_json(fav_del_user).await, json!({"status": "ok"}));

        state.auth.set_api_key_enabled(kid, false).unwrap();
        for _ in 0..2 {
            let r = app
                .clone()
                .oneshot(
                    Request::builder()
                        .uri("/v1/models")
                        .header(header::AUTHORIZATION, format!("Bearer {raw_key}"))
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(r.status(), StatusCode::UNAUTHORIZED);
        }
        state.auth.set_api_key_enabled(kid, true).unwrap();
        let kb = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/v1/models")
                    .header(header::AUTHORIZATION, format!("Bearer {raw_key}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(kb.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(
            kb.headers().get("X-Xinference-Error-Code").unwrap(),
            "key_banned"
        );
        assert!(kb.headers().get(header::RETRY_AFTER).is_some());

        // 5. Next.js __shell__ HTML/RSC + backend JSON 404 + realtime WebSocket upgrade guard
        let shell = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/running-model/uid-1")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(shell.status(), StatusCode::OK);
        assert_eq!(shell.headers().get(header::CACHE_CONTROL).unwrap(), "no-cache");

        let api_404 = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/v1/nonexistent")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(api_404.status(), StatusCode::NOT_FOUND);
        assert_eq!(read_json(api_404).await, json!({"detail": "Not Found"}));

        let oidc_disabled = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/oidc/authorize")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(oidc_disabled.status(), StatusCode::NOT_FOUND);

        let rt_upgrade_req = app
            .oneshot(
                Request::builder()
                    .uri("/v1/models/uid-1/realtime")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(rt_upgrade_req.status(), StatusCode::BAD_REQUEST);
    }
}
