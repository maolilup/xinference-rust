mod support;

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::extract::Query;
use axum::http::{header, Method, Request, StatusCode};
use axum::response::IntoResponse;
use axum::routing::get;
use axum::{Json, Router};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tempfile::tempdir;
use tokio::net::TcpListener;
use tower::ServiceExt;
use tracing::instrument::WithSubscriber;
use xf_config::{AbiBaseConfig, AuthRuntimeConfig, IpcRuntimeConfig, ResolvedStatePaths};
use xf_registry::RegistryFacade;
use xf_runtime::{AutostartScheduler, DownloadManager, DownloadWorkerConfig, MaintenanceService, ReplicaSupervisor};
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
        serde_json::from_slice(&bytes)
            .unwrap_or_else(|_| json!({ "raw": String::from_utf8_lossy(&bytes) }))
    };
    (status, v)
}

fn build_test_state(home: &Path) -> (Arc<AppState>, Router) {
    build_test_state_with_downloads(home, None)
}

fn build_test_state_with_downloads(home: &Path, mirror: Option<PathBuf>) -> (Arc<AppState>, Router) {
    build_test_state_with_cache(home, mirror, None)
}

fn build_test_state_with_cache(
    home: &Path,
    mirror: Option<PathBuf>,
    shared_cache: Option<PathBuf>,
) -> (Arc<AppState>, Router) {
    let paths = ResolvedStatePaths::resolve(home, support::catalog_dir(), shared_cache, None);
    let auth = AuthFacade::open(&paths, AuthRuntimeConfig::from_env(false)).unwrap();
    let favorites = FavoritesStore::open(&paths.auth_db).unwrap();
    let history = Arc::new(LaunchHistoryStore::open(&paths.launch_history_db).unwrap());
    let settings = Arc::new(SystemSettingsStore::open(&paths.system_settings_file).unwrap());
    let registry = RegistryFacade::load(&paths).unwrap();

    let venv = support::v420_venv();
    let abi_cfg = AbiBaseConfig::from_env(PathBuf::from(WORKSPACE_ROOT).join("python"))
        .with_abi_base("3.12", vec![venv.join("Lib/site-packages")]);
    let worker_config = mirror.map(|mirror| {
        let mut config = DownloadWorkerConfig::from_server_paths(
            Some(&venv), abi_cfg.clone(), home.to_path_buf(), Some(mirror),
        );
        config.mirror_chunk_bytes = Some(8192);
        config.mirror_chunk_delay_ms = Some(30);
        config
    });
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
        .with_host_gpus(vec!["0".to_string()]),
    );
    let autostart = Arc::new(AutostartScheduler::new(supervisor.clone(), history.clone()));
    let downloads = DownloadManager::open(&paths.download_tasks_db, &paths.writable_cache_dir, "127.0.0.1:19997").unwrap();
    let downloads = Arc::new(match worker_config {
        Some(config) => downloads.with_worker_config(config),
        None => downloads,
    });
    let maintenance = Arc::new(MaintenanceService::new(
        paths.writable_virtualenv_dir.clone(),
        None,
        paths.writable_cache_dir.clone(),
        paths.cache_dir.clone(),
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

async fn post_json(app: &Router, uri: &str, body: Value) -> (StatusCode, Value) {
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

async fn get_json(app: &Router, uri: &str) -> (StatusCode, Value) {
    let resp = app
        .clone()
        .oneshot(Request::builder().uri(uri).body(Body::empty()).unwrap())
        .await
        .unwrap();
    read_json(resp).await
}

#[tokio::test]
async fn cache_post_returns_download_worker_failure() {
    let tmp = tempdir().unwrap();
    let (_, app) = build_test_state(tmp.path());
    let (status, body) = post_json(
        &app,
        "/v1/cache/models",
        json!({"cache_uid": "unconfigured", "model_name": "test", "model_type": "audio"}),
    )
    .await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");
    assert_eq!(body["detail"], "Server download worker runtime is not configured");
}

#[tokio::test]
async fn cache_post_waits_for_mirror_completion_and_cancel() {
    let tmp = tempdir().unwrap();
    let mirror = tmp.path().join("mirror");
    let weights = vec![b'x'; 256 * 1024];
    let source = mirror.join("test-model");
    fs::create_dir_all(&source).unwrap();
    fs::write(source.join("weights.bin"), &weights).unwrap();
    let (state, app) = build_test_state_with_downloads(&tmp.path().join("home"), Some(mirror));

    let log_path = tmp.path().join("download.log");
    let subscriber = tracing_subscriber::fmt()
        .with_ansi(false)
        .with_env_filter(xf_runtime::WORKER_PROGRESS_LOG_TARGET)
        .with_writer(Mutex::new(fs::File::create(&log_path).unwrap()))
        .finish();
    tracing::subscriber::set_global_default(subscriber).unwrap();
    for (cache_uid, version, stop_status) in [
        ("download", "test-complete", None),
        ("cancel", "test-cancel", Some("cancelled")),
        ("pause-resume", "test-resume", Some("paused")),
    ] {
        let request = tokio::spawn({
            let app = app.clone();
            async move {
                post_json(&app, "/v1/cache/models", json!({
                    "cache_uid": cache_uid, "model_name": "test-model", "model_type": "audio", "model_version": version,
                })).await
            }
        });
        tokio::time::timeout(Duration::from_secs(8), async {
            loop {
                let (_, progress) = get_json(&app, &format!("/v1/cache/models/{cache_uid}/progress")).await;
                if progress["progress"].as_f64().is_some_and(|p| p > 0.0 && p < 1.0) {
                    break;
                }
                assert!(!request.is_finished(), "POST returned before partial progress");
                tokio::time::sleep(Duration::from_millis(15)).await;
            }
        }).await.unwrap();
        assert!(!request.is_finished());
        let (_, caches) = get_json(&app, "/v1/cache/models").await;
        assert!(!caches["list"].as_array().unwrap().iter().any(|row| row["model_version"] == version));

        if let Some(stopped) = stop_status {
            let uri = if stopped == "paused" {
                format!("/v1/downloads/{cache_uid}/pause")
            } else {
                format!("/v1/cache/models/{cache_uid}/cancel")
            };
            let (status, _) = post_json(&app, &uri, Value::Null).await;
            assert_eq!(status, StatusCode::OK);
        }
        let (status, body) = tokio::time::timeout(Duration::from_secs(8), request).await.unwrap().unwrap();
        if let Some(stopped) = stop_status {
            assert_eq!(status.as_u16(), 499);
            assert_eq!(body["detail"], "Download cancelled");
            let task = state.downloads.store().get(cache_uid).unwrap().unwrap();
            assert_eq!(task.status, stopped);
            assert!(!task.download_files.as_array().unwrap().is_empty());
            if stopped == "paused" {
                let (status, body) = post_json(
                    &app, &format!("/v1/downloads/{cache_uid}/resume"), Value::Null
                ).await;
                assert_eq!(status, StatusCode::OK, "{body}");
                tokio::time::timeout(Duration::from_secs(8), async {
                    loop {
                        let row = state.downloads.store().get(cache_uid).unwrap().unwrap();
                        if row.status == "completed" { break; }
                        assert_ne!(row.status, "failed", "{:?}", row.error);
                        tokio::time::sleep(Duration::from_millis(15)).await;
                    }
                }).await.unwrap();
                assert_eq!(fs::read(state.paths.writable_cache_dir.join(version).join("weights.bin")).unwrap(), weights);
            }
        } else {
            assert_eq!(status, StatusCode::OK, "{body}");
            assert_eq!(body["version_info"]["cache_status"], true);
            assert_eq!(body["version_info"]["model_version"], version);
            let task = state.downloads.store().get(cache_uid).unwrap().unwrap();
            assert_eq!(task.status, "completed");
            assert_eq!(task.progress, 1.0);
            assert_eq!(task.download_files, json!([]));
            assert_eq!(fs::read(state.paths.writable_cache_dir.join(version).join("weights.bin")).unwrap(), weights);
        }
    }
    let (_, caches) = get_json(&app, "/v1/cache/models").await;
    assert_eq!(caches["list"].as_array().unwrap().len(), 2);
    assert_eq!(caches["list"][0]["size_bytes"], weights.len());

    let (status, failure) = post_json(&app, "/v1/cache/models", json!({
        "cache_uid": "missing", "model_name": "missing", "model_type": "audio",
    })).await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
    assert!(failure["detail"].as_str().unwrap().contains("not found in server local mirror"));
    let failed = state.downloads.store().get("missing").unwrap().unwrap();
    assert_eq!(failed.status, "failed");
    assert_eq!(failed.error.as_deref(), failure["detail"].as_str());
    let log = fs::read_to_string(log_path).unwrap();
    for (id, statuses) in [
        ("download", &["completed"][..]),
        ("cancel", &["cancelled"][..]),
        ("pause-resume", &["paused", "completed"][..]),
        ("missing", &["failed"][..]),
    ] {
        let terminal: Vec<_> = log.lines().filter(|line| {
            line.contains("Model weight download ended") && line.contains(&format!("download_id=\"{id}\""))
        }).collect();
        assert_eq!(terminal.len(), statuses.len(), "{log}");
        for (line, status) in terminal.iter().zip(statuses) {
            assert!(line.contains(&format!("status=\"{status}\"")), "{line}");
            assert_eq!(line.contains("progress_percent=100.0"), *status == "completed", "{line}");
        }
    }
    assert!(log.lines().any(|line| line.contains("Model weight download scheduled")
        && line.contains("download_id=\"pause-resume\"") && line.contains("status=\"resuming\"")), "{log}");
}

#[tokio::test]
async fn inference_lifecycle_logs_audio_bytes_and_unary_results_without_payloads() {
    let tmp = tempdir().unwrap();
    let (state, app) = build_test_state(&tmp.path().join("home"));
    for (uid, model, model_type) in [
        ("progress-audio", "CosyVoice2-0.5B", "audio"),
        ("progress-embedding", "bge-small-en-v1.5", "embedding"),
        ("progress-llm", "qwen2.5-instruct", "LLM"),
    ] {
        let (status, body) = post_json(&app, "/v1/models", json!({
            "model_uid": uid, "model_name": model, "model_type": model_type,
            "n_gpu": null, "adapter_mode": "mock", "require_xinference_v420": false,
        })).await;
        assert_eq!(status, StatusCode::OK, "{body}");
    }

    let log_path = tmp.path().join("progress.log");
    let subscriber = tracing_subscriber::fmt()
        .with_ansi(false)
        .with_env_filter(xf_runtime::WORKER_PROGRESS_LOG_TARGET)
        .with_writer(Mutex::new(fs::File::create(&log_path).unwrap()))
        .finish();
    let payload = "fixture-private-inference-input";
    let speech_bytes = async {
        let mut speech_bytes = Vec::new();
        for stream in [false, true] {
            let response = app.clone().oneshot(Request::builder()
                .method(Method::POST)
                .uri("/v1/audio/speech")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(json!({
                    "model": "progress-audio", "input": payload, "stream": stream,
                    "response_format": if stream { "pcm" } else { "wav" },
                }).to_string())).unwrap()).await.unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            let body = response.into_body().collect().await.unwrap().to_bytes();
            assert!(!body.is_empty());
            speech_bytes.push(body.len());
        }
        let (status, _) = post_json(&app, "/v1/embeddings", json!({
            "model": "progress-embedding", "input": payload,
        })).await;
        assert_eq!(status, StatusCode::OK);
        for (id, disconnect) in [("usage-fixture", false), ("disconnect-fixture", true)] {
            let response = app.clone().oneshot(Request::builder()
                .method(Method::POST)
                .uri("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .header("x-request-id", id)
                .body(Body::from(json!({
                    "model": "progress-llm",
                    "messages": [{"role": "user", "content": payload}],
                    "stream": true,
                    "stream_options": {"include_usage": true},
                }).to_string())).unwrap()).await.unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            assert_eq!(response.headers()["x-request-id"], id);
            if disconnect {
                drop(response);
            } else {
                let body = response.into_body().collect().await.unwrap().to_bytes();
                assert!(String::from_utf8_lossy(&body).contains("[DONE]"));
            }
        }
        speech_bytes
    }.with_subscriber(subscriber).await;
    state.supervisor.shutdown_all().await;

    let log = fs::read_to_string(log_path).unwrap();
    assert_eq!(log.matches("Inference started").count(), 5, "{log}");
    let audio: Vec<_> = log.lines().filter(|line| {
        line.contains("Inference ended") && line.contains("method=\"audio_speech\"")
    }).collect();
    assert_eq!(audio.len(), 2, "{log}");
    for (line, bytes) in audio.into_iter().zip(speech_bytes) {
        assert!(line.contains("model_uid=\"progress-audio\""), "{line}");
        assert!(line.contains("replica_model_uid=\"progress-audio-rep0\""), "{line}");
        assert!(line.contains(&format!("binary_bytes={bytes}")), "{line}");
        assert!(line.contains("first_byte_ms="), "{line}");
        assert!(line.contains("status=\"completed\""), "{line}");
    }
    assert!(log.lines().any(|line| {
        line.contains("Inference ended") && line.contains("method=\"embeddings\"")
            && line.contains("status=\"completed\"")
    }), "{log}");
    for (id, status) in [("usage-fixture", "completed"), ("disconnect-fixture", "disconnected")] {
        let mut terminal = log.lines().filter(|line| {
            line.contains("Inference ended") && line.contains(id)
        });
        let event = terminal.next().expect("request has a correlated terminal event");
        assert!(event.contains(&format!("status=\"{status}\"")), "{event}");
        assert!(terminal.next().is_none(), "{log}");
        if status == "completed" {
            assert!(event.contains("output_tokens=3"), "{event}");
        }
    }
    assert!(!log.contains(payload), "{log}");
    assert!(!log.contains("progress_percent"), "{log}");
}

#[tokio::test]
async fn cache_list_uses_registered_gguf_filename_and_version() {
    let tmp = tempdir().unwrap();
    let (state, app) = build_test_state(tmp.path());
    let model_dir = state.paths.writable_cache_dir.join("Hy-MT2-1_8B-ggufv2-2b-Q4_K_M");
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(model_dir.join("unrelated.gguf"), b"different weights").unwrap();
    let (_, before) = get_json(&app, "/v1/cache/models?model_name=Hy-MT2-1.8B").await;
    assert_eq!(before["list"], json!([]));

    fs::write(model_dir.join("Hy-MT2-1.8B-Q4_K_M.gguf"), b"expected weights").unwrap();
    let (_, after) = get_json(&app, "/v1/cache/models?model_name=Hy-MT2-1.8B").await;
    let row = &after["list"][0];
    assert_eq!(row["model_name"], "Hy-MT2-1.8B");
    assert_eq!(row["model_version"], "Hy-MT2-1.8B--2B--ggufv2--Q4_K_M");
    assert_eq!(row["model_engine"], json!(["llama.cpp"]));
    let (_, files) = get_json(&app, "/v1/cache/models/files?model_version=Hy-MT2-1.8B--2B--ggufv2--Q4_K_M").await;
    assert_eq!(files["paths"], json!([model_dir.to_string_lossy()]));
}

#[tokio::test]
async fn launch_catalog_badges_match_ready_cache_versions() {
    let home = tempdir().unwrap();
    let shared = tempdir().unwrap();
    let (state, app) = build_test_state_with_cache(home.path(), None, Some(shared.path().into()));
    for (root, directory, files) in [
        (
            shared.path(),
            "gemma-4-ggufv2-4b-Q4_K_M",
            &["gemma-4-E4B-it-Q4_K_M.gguf"][..],
        ),
        (
            state.paths.writable_cache_dir.as_path(),
            "gemma-4-pytorch-4b-none",
            &["model.safetensors"][..],
        ),
        (
            state.paths.writable_cache_dir.as_path(),
            "gemma-4-ggufv2-4b-Q4_K_M",
            &["unrelated.gguf"][..],
        ),
        (
            state.paths.writable_cache_dir.as_path(),
            "gemma-4-ggufv2-4b-Q4_K_S",
            &["gemma-4-E4B-it-Q4_K_S.gguf", "weights.part"][..],
        ),
        (
            shared.path(),
            "gemma-4-ggufv2-4b-Q5_K_M",
            &["unrelated.gguf"][..],
        ),
    ] {
        let directory = root.join(directory);
        fs::create_dir_all(&directory).unwrap();
        for file in files {
            fs::write(directory.join(file), b"fixture").unwrap();
        }
    }

    let (status, list) = get_json(&app, "/v1/model_registrations/LLM?detailed=true").await;
    assert_eq!(status, StatusCode::OK);
    let gemma = list
        .as_array()
        .unwrap()
        .iter()
        .find(|model| model["model_name"] == "gemma-4")
        .unwrap();
    let (status, detail) = get_json(&app, "/v1/model_registrations/LLM/gemma-4").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(gemma["model_specs"], detail["model_specs"]);
    let specs = detail["model_specs"].as_array().unwrap();
    let find = |format: &str, size: u64| {
        specs
            .iter()
            .find(|spec| spec["model_format"] == format && spec["model_size_in_billions"] == size)
            .unwrap()
    };
    assert_eq!(find("pytorch", 4)["cache_status"], true);
    assert_eq!(find("pytorch", 2)["cache_status"], false);
    let gguf = find("ggufv2", 4);
    let quants = gguf["quantizations"].as_array().unwrap();
    let statuses = gguf["cache_status"].as_array().unwrap();
    assert_eq!(quants.len(), statuses.len());
    for (quant, status) in quants.iter().zip(statuses) {
        assert_eq!(*status, json!(quant == "Q4_K_M"), "{quant}");
    }

    let (status, versions) = get_json(&app, "/v1/models/LLM/gemma-4/versions").await;
    assert_eq!(status, StatusCode::OK);
    for version in versions.as_array().unwrap() {
        let expected = version["model_size_in_billions"] == 4
            && (version["model_format"] == "pytorch"
                || (version["model_format"] == "ggufv2" && version["quantization"] == "Q4_K_M"));
        assert_eq!(version["cache_status"], expected, "{version}");
    }

    let (_, names) = get_json(&app, "/v1/model_registrations/LLM").await;
    let gemma = names
        .as_array()
        .unwrap()
        .iter()
        .find(|model| model["model_name"] == "gemma-4")
        .unwrap();
    assert_eq!(gemma, &json!({"model_name": "gemma-4", "is_builtin": true}));
}

#[tokio::test]
async fn cache_post_without_version_uses_v420_llm_cache_identity() {
    let tmp = tempdir().unwrap();
    let mirror = tmp.path().join("mirror");
    let model = mirror.join("tiny-llama");
    fs::create_dir_all(&model).unwrap();
    fs::write(model.join("tinyllama-1.1b-chat-v0.3.Q4_K_M.gguf"), b"fixture weights").unwrap();
    let (state, app) = build_test_state_with_downloads(&tmp.path().join("home"), Some(mirror));
    let (status, response) = post_json(&app, "/v1/cache/models", json!({
        "cache_uid": "tiny-fixture", "model_name": "tiny-llama", "model_type": "LLM",
        "model_engine": "llama.cpp", "model_format": "ggufv2", "model_size_in_billions": 1,
        "quantization": "Q4_K_M",
    })).await;
    assert_eq!(status, StatusCode::OK, "{response}");
    let cache_dir = state.paths.writable_cache_dir.join("tiny-llama-ggufv2-1b-Q4_K_M");
    assert_eq!(response["version_info"]["model_version"], "tiny-llama--1B--ggufv2--Q4_K_M");
    assert_eq!(response["version_info"]["model_file_location"], cache_dir.to_string_lossy().as_ref());
    let (_, caches) = get_json(&app, "/v1/cache/models").await;
    assert_eq!(caches["list"][0]["model_version"], "tiny-llama--1B--ggufv2--Q4_K_M");
}

async fn mock_catalog_handler(Query(params): Query<HashMap<String, String>>) -> impl IntoResponse {
    let model_type = params.get("model_type").map(String::as_str).unwrap_or("");
    let model_name = params.get("model_name").map(String::as_str);
    match (model_type, model_name) {
        ("llm", None) => (
            StatusCode::OK,
            Json(json!([{
                "model_name": "qwen2.5-instruct",
                "model_family": "qwen2.5-instruct",
                "model_lang": ["en", "zh"],
                "model_ability": ["generate", "chat"],
                "chat_template": "{% for message in messages %}{{ message['content'] }}{% endfor %}",
                "model_specs": [{
                    "model_format": "pytorch",
                    "model_size_in_billions": 7,
                    "quantization": "none",
                    "model_id": "Qwen/Qwen2.5-7B-Instruct"
                }]
            }])),
        )
            .into_response(),
        ("llm", Some("new-remote-llm")) => (
            StatusCode::OK,
            Json(json!([{
                "model_name": "new-remote-llm",
                "model_family": "qwen2.5-instruct",
                "model_lang": ["en"],
                "model_ability": ["generate", "chat"],
                "model_specs": [{
                    "model_format": "pytorch",
                    "model_size_in_billions": 14,
                    "quantization": "none",
                    "model_id": "example/new-remote-llm"
                }]
            }])),
        )
            .into_response(),
        _ => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "detail": "upstream unavailable" })),
        )
            .into_response(),
    }
}

#[tokio::test]
async fn p2_all_catalog_runtime_and_request_contracts() {
    let tmp = tempdir().unwrap();
    let home = tmp.path().join("xf-p2-home");
    fs::create_dir_all(&home).unwrap();
    let (state, app) = build_test_state(&home);

    // 1. POST /v1/models/llm/auto-register
    let local_dir = state.paths.writable_cache_dir.join("qwen25-local-test");
    fs::create_dir_all(&local_dir).unwrap();
    fs::write(
        local_dir.join("config.json"),
        json!({
            "architectures": ["Qwen2ForCausalLM"],
            "hidden_size": 3584,
            "num_hidden_layers": 28,
            "intermediate_size": 18944,
            "vocab_size": 152064,
            "num_attention_heads": 28,
            "num_key_value_heads": 4,
            "max_position_embeddings": 32768,
            "tie_word_embeddings": true,
            "torch_dtype": "bfloat16"
        })
        .to_string(),
    )
    .unwrap();
    let (st_auto, body_auto) = post_json(
        &app,
        "/v1/models/llm/auto-register",
        json!({
            "model_path": local_dir.to_string_lossy(),
            "model_family": "qwen2.5-instruct",
        }),
    )
    .await;
    assert_eq!(st_auto, StatusCode::OK, "auto-register failed: {body_auto}");
    assert_eq!(body_auto["context_length"], 32768);
    assert_eq!(body_auto["model_family"], "qwen2.5-instruct");
    assert_eq!(body_auto["model_specs"][0]["model_format"], "pytorch");
    assert!(body_auto["chat_template"].is_string());

    let outside_dir = tmp.path().join("outside-root");
    fs::create_dir_all(&outside_dir).unwrap();
    fs::write(outside_dir.join("config.json"), "{}").unwrap();
    let (st_outside, _) = post_json(
        &app,
        "/v1/models/llm/auto-register",
        json!({
            "model_path": outside_dir.to_string_lossy(),
            "model_family": "qwen2.5-instruct",
        }),
    )
    .await;
    assert_eq!(st_outside, StatusCode::BAD_REQUEST);

    // 2. POST /v1/models/update_type & update_spec (preserving custom models & clean 502)
    state
        .registry
        .register_custom_model(
            "LLM",
            r#"{"model_name":"my-custom-persist","model_specs":[{"model_format":"pytorch","model_size_in_billions":1,"quantization":"none"}]}"#,
            true,
        )
        .unwrap();

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let mock_addr = listener.local_addr().unwrap();
    let mock_router = Router::new().route("/api/models/download", get(mock_catalog_handler));
    let _mock_server = tokio::spawn(async move {
        let _ = axum::serve(listener, mock_router).await;
    });
    state
        .registry
        .set_catalog_download_url(format!("http://{mock_addr}/api/models/download"));

    let (st_ut, body_ut) = post_json(&app, "/v1/models/update_type", json!({ "model_type": "llm" })).await;
    assert_eq!(st_ut, StatusCode::OK, "update_type: {body_ut}");
    assert_eq!(body_ut["data"]["model_type"], "llm");

    let (st_us, body_us) = post_json(
        &app,
        "/v1/models/update_spec",
        json!({ "model_type": "llm", "model_name": "new-remote-llm" }),
    )
    .await;
    assert_eq!(st_us, StatusCode::OK, "update_spec: {body_us}");
    assert_eq!(body_us["data"]["model_name"], "new-remote-llm");

    let (st_custom, _) = get_json(&app, "/v1/model_registrations/LLM/my-custom-persist").await;
    assert_eq!(st_custom, StatusCode::OK);
    let (st_new, _) = get_json(&app, "/v1/model_registrations/LLM/new-remote-llm").await;
    assert_eq!(st_new, StatusCode::OK);

    let (st_bad_up, _) = post_json(
        &app,
        "/v1/models/update_type",
        json!({ "model_type": "embedding" }),
    )
    .await;
    assert_eq!(st_bad_up, StatusCode::BAD_GATEWAY);
    let (st_emb, emb_list) = get_json(&app, "/v1/model_registrations/embedding").await;
    assert_eq!(st_emb, StatusCode::OK);
    assert!(!emb_list.as_array().unwrap().is_empty());

    // 3. GET /v1/models/vllm-supported & GET /v1/models/prompts
    let (st_vllm, body_vllm) = get_json(&app, "/v1/models/vllm-supported").await;
    assert_eq!(st_vllm, StatusCode::OK);
    assert!(body_vllm["chat"]
        .as_array()
        .unwrap()
        .iter()
        .any(|v| v == "LlamaForCausalLM"));
    assert!(!body_vllm["generate"].as_array().unwrap().is_empty());

    let (st_prompts, body_prompts) = get_json(&app, "/v1/models/prompts").await;
    assert_eq!(st_prompts, StatusCode::OK);
    assert!(body_prompts["qwen2.5-instruct"]["chat_template"].is_string());

    // 4. POST /v1/models/instance
    let (st_bad_ver, _) = post_json(
        &app,
        "/v1/models/instance",
        json!({
            "model_type": "LLM",
            "model_version": "bad-format",
        }),
    )
    .await;
    assert_eq!(st_bad_ver, StatusCode::BAD_REQUEST);

    let (st_ver, body_ver) = post_json(
        &app,
        "/v1/models/instance",
        json!({
            "model_uid": "ver-llm",
            "model_type": "LLM",
            "model_engine": "vllm",
            "model_version": "qwen2.5-instruct--7B--pytorch--none",
            "adapter_mode": "mock",
            "require_xinference_v420": false,
        }),
    )
    .await;
    assert_eq!(st_ver, StatusCode::OK, "launch by version: {body_ver}");
    assert_eq!(body_ver["model_uid"], "ver-llm");
    let (st_insts, body_insts) = get_json(&app, "/v1/models/instances").await;
    assert_eq!(st_insts, StatusCode::OK);
    let ver_inst = body_insts
        .as_array()
        .unwrap()
        .iter()
        .find(|v| v["model_uid"] == "ver-llm")
        .expect("ver-llm in instances");
    assert_eq!(ver_inst["model_version"], "qwen2.5-instruct--7B--pytorch--none");

    // 5. enable_virtual_env: false launch
    let (st_no_venv, body_no_venv) = post_json(
        &app,
        "/v1/models",
        json!({
            "model_uid": "no-venv-llm",
            "model_name": "qwen2.5-instruct",
            "model_type": "LLM",
            "enable_virtual_env": false,
            "adapter_mode": "mock",
            "require_xinference_v420": false,
        }),
    )
    .await;
    assert_eq!(st_no_venv, StatusCode::OK, "no-venv launch: {body_no_venv}");

    // 6. GET /v1/models/:uid/runtime
    let (st_rt, body_rt) = get_json(&app, "/v1/models/ver-llm/runtime").await;
    assert_eq!(st_rt, StatusCode::OK, "runtime: {body_rt}");
    assert_eq!(body_rt["runtime_context_length"], 4096);
    assert_eq!(body_rt["replicas"][0]["replica_uid"], "ver-llm-rep0");
    assert_eq!(body_rt["replicas"][0]["runtime_context_length"], 4096);

    let (st_rt_missing, _) = get_json(&app, "/v1/models/missing-model/runtime").await;
    assert_eq!(st_rt_missing, StatusCode::NOT_FOUND);

    // 7. POST /v1/models/:uid/cache_sessions
    let (st_cs_bad, _) = post_json(
        &app,
        "/v1/models/ver-llm/cache_sessions",
        json!({ "id": " ", "revision": -1, "phase": "bad" }),
    )
    .await;
    assert_eq!(st_cs_bad, StatusCode::BAD_REQUEST);

    let (st_cs_ok, body_cs_ok) = post_json(
        &app,
        "/v1/models/ver-llm/cache_sessions",
        json!({ "id": "sess-1", "revision": 1, "phase": "active" }),
    )
    .await;
    assert_eq!(st_cs_ok, StatusCode::BAD_REQUEST);
    assert_eq!(
        body_cs_ok["detail"],
        "This model does not support agent cache lifecycle hints"
    );

    // 8. Request progress + abort tracking on /v1/images/generations
    let (st_img_launch, _) = post_json(
        &app,
        "/v1/models",
        json!({
            "model_uid": "img-track",
            "model_name": "sdxl-turbo",
            "model_type": "image",
            "adapter_mode": "mock",
            "require_xinference_v420": false,
        }),
    )
    .await;
    assert_eq!(st_img_launch, StatusCode::OK);

    let app_for_req = app.clone();
    let req_task = tokio::spawn(async move {
        post_json(
            &app_for_req,
            "/v1/images/generations",
            json!({
                "model": "img-track",
                "prompt": "test tracked abort",
                "request_id": "req-p2-1",
                "kwargs": {
                    "mock_step_delay_ms": 150,
                    "mock_steps": 8
                }
            }),
        )
        .await
    });

    let mut saw_progress = false;
    for _ in 0..40 {
        let (st_p, body_p) = get_json(&app, "/v1/requests/req-p2-1/progress").await;
        if st_p == StatusCode::OK {
            let p = body_p["progress"].as_f64().unwrap_or(0.0);
            if p > 0.0 {
                assert!(body_p["elapsed_seconds"].is_number());
                saw_progress = true;
                break;
            }
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert!(saw_progress, "expected positive tracked request progress");

    let (st_abort, body_abort) = post_json(
        &app,
        "/v1/models/img-track/requests/req-p2-1/abort",
        json!({}),
    )
    .await;
    assert_eq!(st_abort, StatusCode::OK);
    assert_eq!(body_abort["msg"], "DONE");

    let (st_aborted_req, _) = req_task.await.unwrap();
    assert_eq!(st_aborted_req, StatusCode::CONFLICT);

    let (st_miss_p, _) = get_json(&app, "/v1/requests/unknown-req/progress").await;
    assert_eq!(st_miss_p, StatusCode::BAD_REQUEST);
    let (st_miss_a, body_miss_a) = post_json(
        &app,
        "/v1/models/img-track/requests/unknown-req/abort",
        json!({}),
    )
    .await;
    assert_eq!(st_miss_a, StatusCode::OK);
    assert_eq!(body_miss_a["msg"], "NOT_FOUND");

    // Pre-registration abort with block_duration blocks subsequent submission for the same request_id (P1 #10).
    let (st_pre_abort, body_pre_abort) = post_json(
        &app,
        "/v1/models/img-track/requests/req-p2-preblock/abort",
        json!({ "block_duration": 10 }),
    )
    .await;
    assert_eq!(st_pre_abort, StatusCode::OK);
    assert_eq!(body_pre_abort["msg"], "NOT_FOUND");
    let (st_blocked_submit, _) = post_json(
        &app,
        "/v1/images/generations",
        json!({
            "model": "img-track",
            "prompt": "blocked before dispatch",
            "request_id": "req-p2-preblock",
        }),
    )
    .await;
    assert_eq!(st_blocked_submit, StatusCode::CONFLICT);

    // 9. POST /v1/responses background: false vs true
    let (st_resp_ok, _) = post_json(
        &app,
        "/v1/responses",
        json!({
            "model": "ver-llm",
            "input": "hello",
            "background": false,
        }),
    )
    .await;
    assert_eq!(st_resp_ok, StatusCode::OK);

    let (st_resp_bg, _) = post_json(
        &app,
        "/v1/responses",
        json!({
            "model": "ver-llm",
            "input": "hello",
            "background": true,
        }),
    )
    .await;
    assert_eq!(st_resp_bg, StatusCode::BAD_REQUEST);

    state.supervisor.shutdown_all().await;
}
