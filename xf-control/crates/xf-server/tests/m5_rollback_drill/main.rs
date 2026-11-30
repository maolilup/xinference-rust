mod http_client;
mod mock_hf_hub;
mod service_runner;

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::Ordering;
use std::time::Duration;

use rusqlite::{Connection, OpenFlags};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use tempfile::tempdir;
use xf_config::{ResolvedStatePaths, ISOLATED_STATE_ENV_VARS};
use xf_store::StateSnapshotManifest;

use http_client::{http_request, wait_for_service_ready};
use mock_hf_hub::{MockHfHubServer, MOCK_REPO_ID};
use service_runner::{
    build_isolated_env, catalog_dir, pick_ephemeral_port, resolve_report_path, resolve_v420_python,
    ManagedService,
};

const M6_BENCHMARK_PATH: &str = "/v1/benchmarks/pre-cutover-job";
const M6_BASELINE_WORKER_OP: &str = "/v1/worker-relaunches/pre-cutover-worker-operation";

fn seed_m6_operational_state(paths: &ResolvedStatePaths) {
    fs::create_dir_all(paths.benchmark_dir()).unwrap();
    fs::write(paths.benchmark_dir().join("pre-cutover-job.json"), json!({
        "id": "pre-cutover-job", "state": "completed", "results": [], "created_at": "2026-11-29T00:00:00Z"
    }).to_string()).unwrap();
    fs::write(paths.worker_relaunch_journal(), json!({
        "version": 1,
        "operations": {"pre-cutover-worker-operation": {
            "operation_id": "pre-cutover-worker-operation", "status": "succeeded",
            "source_worker": "isolated-source", "source_incarnation": "isolated-generation-1",
            "target_worker": "isolated-target", "target_incarnation": "isolated-generation-2",
            "created_at": 1.0, "python_executable": null
        }}
    }).to_string()).unwrap();
}

async fn relaunch_m6_worker(address: std::net::SocketAddr, bearer: &str) -> String {
    let url = format!("/v1/workers/{address}/relaunch");
    let accepted = http_request(address, "POST", &url, Some(bearer), Some(&json!({"request_id": "rollback-drill-worker"})))
        .await.unwrap();
    assert_eq!(accepted.status, 202, "worker relaunch: {}", accepted.text());
    let row = accepted.json();
    let id = row["operation_id"].as_str().unwrap();
    let path = format!("/v1/worker-relaunches/{id}");
    let deadline = tokio::time::Instant::now() + Duration::from_secs(30);
    loop {
        let response = http_request(address, "GET", &path, Some(bearer), None).await.unwrap();
        assert_eq!(response.status, 200);
        let job = response.json();
        if job["status"] != "starting" {
            assert_eq!(job["status"], "succeeded", "worker relaunch: {job}");
            assert_ne!(job["source_pid"], job["target_pid"]);
            return path;
        }
        assert!(tokio::time::Instant::now() < deadline, "worker relaunch timed out");
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

fn run_xf_server_state_cli(
    paths: &ResolvedStatePaths,
    service_env: &BTreeMap<String, String>,
    args: &[&str],
) -> Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_xf-server"));
    for key in ISOLATED_STATE_ENV_VARS {
        cmd.env_remove(key);
    }
    for (k, v) in service_env {
        cmd.env(k, v);
    }
    cmd.env("XINFERENCE_HOME", &paths.xinference_home);
    cmd.arg("state")
        .args(args)
        .output()
        .expect("run xf-server state CLI")
}

fn read_setup_token_readonly(auth_db: &Path) -> String {
    let conn = Connection::open_with_flags(auth_db, OpenFlags::SQLITE_OPEN_READ_ONLY)
        .expect("open auth db read-only for setup_token");
    conn.query_row(
        "SELECT value FROM system_config WHERE key = 'setup_token'",
        [],
        |r| r.get::<_, String>(0),
    )
    .expect("read setup_token from system_config")
}

fn candidate_artifact_sha256() -> String {
    let binary = fs::read(env!("CARGO_BIN_EXE_xf-server")).expect("read tested executable");
    hex::encode(Sha256::digest(binary))
}

fn custom_pytorch_model_json(model_name: &str) -> String {
    json!({
        "version": 2,
        "context_length": 2048,
        "model_name": model_name,
        "model_lang": ["en"],
        "model_ability": ["generate"],
        "model_family": "other",
        "model_specs": [{
            "model_format": "pytorch",
            "model_size_in_billions": 1,
            "quantization": "none",
            "model_id": MOCK_REPO_ID,
            "model_hub": "huggingface"
        }]
    })
    .to_string()
}

fn sorted_string_field(arr: &[Value], key: &str) -> Vec<String> {
    let mut out: Vec<String> = arr
        .iter()
        .filter_map(|v| v.get(key).and_then(Value::as_str).map(String::from))
        .collect();
    out.sort();
    out
}

async fn start_v420_with_retry(
    phase_label: &str,
    python_exe: &Path,
    env: &std::collections::BTreeMap<String, String>,
    work_dir: &Path,
    log_dir: &Path,
) -> (u16, ManagedService) {
    let mut last_err = String::new();
    for attempt in 1..=2 {
        let port = pick_ephemeral_port();
        eprintln!(
            "[M5-DRILL] {phase_label}: starting real Python v4.2.0 on 127.0.0.1:{port} (attempt {attempt})..."
        );
        let srv = ManagedService::spawn_v420_python(python_exe, port, env, work_dir);
        match wait_for_service_ready(
            srv.addr,
            || srv.try_exit_code(),
            log_dir,
            Duration::from_secs(240),
        )
        .await
        {
            Ok(()) => {
                eprintln!("[M5-DRILL] {phase_label}: Python v4.2.0 ready on 127.0.0.1:{port}");
                return (port, srv);
            }
            Err(err) => {
                eprintln!("[M5-DRILL] {phase_label}: attempt {attempt} failed: {err}");
                srv.stop_and_drain();
                last_err = err;
                tokio::time::sleep(Duration::from_secs(1)).await;
            }
        }
    }
    panic!("{phase_label} Python v4.2.0 server failed to start after 2 attempts: {last_err}");
}

/// Real dual-service, zero-GPU M5 bidirectional rollback drill:
/// - Uses custom non-`.db` SQLite filenames (`*.sqlite` / `*.sqlite3`) and custom settings path
///   strictly isolated inside `tmp` (ambient `XINFERENCE_*` / `HF_*` env vars are stripped and
///   containment is verified BEFORE opening any writable file).
/// - Runs real upstream Python `v4.2.0` (`start_local_cluster`) and real compiled `xf-server.exe`
///   binaries on independent ephemeral ports (never touching production `9997` or the RTX 4060 GPU).
/// - Covers auth/JWT/refresh/API keys, favorites, launch history, `monitor_config.sqlite`,
///   `system-settings.json` (GET masking, strict PUT 422 validation, runtime HF endpoint + token
///   propagation), custom model registrations, and real HTTP download + pause + upstream resume.
#[tokio::test]
async fn m5_real_dual_service_bidirectional_rollback_drill() {
    let artifact_sha256 = candidate_artifact_sha256();
    let build_info = Command::new(env!("CARGO_BIN_EXE_xf-server"))
        .arg("build-info")
        .output()
        .expect("run build-info on tested executable");
    assert!(build_info.status.success(), "build-info: {}", String::from_utf8_lossy(&build_info.stderr));
    let build_info: Value = serde_json::from_slice(&build_info.stdout).unwrap();
    if let Ok(expected) = std::env::var("XF_BUILD_COMMIT") {
        assert_eq!(build_info["source_revision"], expected, "artifact/source revision mismatch");
    }
    let v420_python = resolve_v420_python();
    assert!(
        v420_python.is_file(),
        "v4.2.0 python executable not found at {} (override via XF_V420_PYTHON)",
        v420_python.display()
    );
    let v420_venv_root = v420_python
        .parent()
        .and_then(|p| p.parent())
        .expect("derive v4.2.0 venv root")
        .to_path_buf();
    let adapter_python_dir = PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../..")).join("python");

    let tmp = tempdir().unwrap();
    let home = tmp.path().join("isolated_home");
    let custom_dir = tmp.path().join("custom_state");
    let snapshot_dir = tmp.path().join("snapshot_pre_cutover");

    // Explicit custom non-default paths (all non-`.db` SQLite filenames!)
    let mut explicit_env = HashMap::new();
    explicit_env.insert(
        "XINFERENCE_AUTH_DB_PATH".to_string(),
        custom_dir.join("auth_store.sqlite").to_string_lossy().into_owned(),
    );
    explicit_env.insert(
        "XINFERENCE_LAUNCH_HISTORY_DB_PATH".to_string(),
        custom_dir.join("launch_history.sqlite3").to_string_lossy().into_owned(),
    );
    explicit_env.insert(
        "XINFERENCE_DOWNLOAD_TASK_DB_PATH".to_string(),
        custom_dir.join("download_tasks.sqlite").to_string_lossy().into_owned(),
    );
    explicit_env.insert(
        "XINFERENCE_MONITOR_CONFIG_DB_PATH".to_string(),
        custom_dir.join("monitor_config.sqlite").to_string_lossy().into_owned(),
    );
    explicit_env.insert(
        "XINFERENCE_SYSTEM_SETTINGS_PATH".to_string(),
        custom_dir
            .join("custom_system_settings.json")
            .to_string_lossy()
            .into_owned(),
    );

    // Resolve paths ONLY from `explicit_env` (NEVER ambient shell vars) and enforce containment!
    let paths = ResolvedStatePaths::resolve_with_lookup(&home, &catalog_dir(), None, None, |k| {
        explicit_env.get(k).cloned()
    });
    paths
        .validate_writable_paths_within(tmp.path())
        .expect("every writable path must stay inside isolated tempdir");
    fs::create_dir_all(&home).unwrap();
    fs::create_dir_all(&custom_dir).unwrap();
    seed_m6_operational_state(&paths);

    let service_env = build_isolated_env(&paths, &v420_venv_root, &adapter_python_dir);
    let mock_hub = MockHfHubServer::start(256 * 1024, 120).await;

    let log_dir = home.join("logs");

    // =========================================================================
    // PHASE 0: Real upstream Python v4.2.0 server #1 seeds full baseline via HTTP API
    // =========================================================================
    let (py_port_0, py_srv_0) =
        start_v420_with_retry("Phase 0", &v420_python, &service_env, tmp.path(), &log_dir).await;

    let setup_token = read_setup_token_readonly(&paths.auth_db);
    let setup_resp = http_request(
        py_srv_0.addr,
        "POST",
        "/v1/admin/setup",
        None,
        Some(&json!({
            "setup_token": setup_token,
            "username": "admin",
            "password": "V420AdminPass123"
        })),
    )
    .await
    .unwrap();
    assert!(
        matches!(setup_resp.status, 200 | 201),
        "setup failed: {} {}",
        setup_resp.status,
        setup_resp.text()
    );

    let login_resp = http_request(
        py_srv_0.addr,
        "POST",
        "/token",
        None,
        Some(&json!({"username": "admin", "password": "V420AdminPass123"})),
    )
    .await
    .unwrap();
    assert_eq!(login_resp.status, 200, "login failed: {}", login_resp.text());
    let login_json = login_resp.json();
    let py_jwt = login_json["access_token"].as_str().unwrap().to_string();
    let py_rt = login_json["refresh_token"].as_str().unwrap().to_string();
    let py_bearer = format!("Bearer {py_jwt}");

    let old_key_resp = http_request(
        py_srv_0.addr,
        "POST",
        "/v1/admin/keys",
        Some(&py_bearer),
        Some(&json!({"name": "legacy-py-key", "description": "seeded via v4.2.0 API"})),
    )
    .await
    .unwrap();
    assert!(matches!(old_key_resp.status, 200 | 201), "create key failed: {}", old_key_resp.text());
    let old_key_json = old_key_resp.json();
    let old_key_id = old_key_json["id"].as_i64().unwrap();
    let old_key_plain = old_key_json["key"].as_str().unwrap().to_string();

    // Seed favorite, launch history, custom model registration, monitor_config, and system_settings
    assert_eq!(
        http_request(
            py_srv_0.addr,
            "PUT",
            "/v1/model_favorites",
            Some(&py_bearer),
            Some(&json!({"model_name": "whisper-small"})),
        )
        .await
        .unwrap()
        .status,
        200
    );
    assert_eq!(
        http_request(
            py_srv_0.addr,
            "POST",
            "/v1/launch_history",
            Some(&py_bearer),
            Some(&json!({
                "model_name": "whisper-small",
                "model_uid": "whisper-legacy",
                "data": {"model_name": "whisper-small", "model_type": "audio"}
            })),
        )
        .await
        .unwrap()
        .status,
        200
    );
    let py_reg_resp = http_request(
        py_srv_0.addr,
        "POST",
        "/v1/model_registrations/LLM",
        Some(&py_bearer),
        Some(&json!({
            "model": custom_pytorch_model_json("py-custom-v2"),
            "persist": true
        })),
    )
    .await
    .unwrap();
    assert_eq!(py_reg_resp.status, 200, "py register failed: {}", py_reg_resp.text());

    let mon_put = http_request(
        py_srv_0.addr,
        "PUT",
        "/v1/cluster/monitor_config",
        Some(&py_bearer),
        Some(&json!({
            "grafana_url": "http://grafana.drill.local:3000",
            "grafana_datasource": "prom-drill",
            "cluster_name": "m5-drill-cluster"
        })),
    )
    .await
    .unwrap();
    assert_eq!(mon_put.status, 200, "monitor_config put failed: {}", mon_put.text());

    let init_ss_resp = http_request(
        py_srv_0.addr,
        "PUT",
        "/v1/cluster/system_settings",
        Some(&py_bearer),
        Some(&json!({
            "download_source": "modelscope",
            "hf_endpoint": "",
            "hf_token": "hf_init_legacy_1111",
            "pip_index_url": "",
            "download_max_attempts": 3,
            "hub_detect_timeout": 3.0,
            "model_download_workers": 2
        })),
    )
    .await
    .unwrap();
    assert_eq!(init_ss_resp.status, 200, "init system_settings failed: {}", init_ss_resp.text());
    assert_eq!(init_ss_resp.json()["hf_token"], "hf_i********1111");

    // Verify real `xf-server state snapshot` refuses while upstream Python v4.2.0 is still alive!
    let snap_dir_str = snapshot_dir.to_string_lossy().into_owned();
    let py0_addr = format!("127.0.0.1:{py_port_0}");
    let pre_snap_out = run_xf_server_state_cli(
        &paths,
        &service_env,
        &[
            "snapshot",
            "--snapshot-dir",
            &snap_dir_str,
            "--check-stopped-addr",
            &py0_addr,
        ],
    );
    let snapshot_cli_rejected_while_v420_running = !pre_snap_out.status.success();
    assert!(
        snapshot_cli_rejected_while_v420_running,
        "xf-server state snapshot MUST reject while Python v4.2.0 server is running"
    );
    assert!(!snapshot_dir.join("manifest.json").exists());

    // Drain Python server #1 completely before snapshot
    py_srv_0.stop_and_drain();

    // =========================================================================
    // PHASE 1: Capture integrity-verified full-state snapshot via real `xf-server state` CLI
    // =========================================================================
    let snap_out = run_xf_server_state_cli(
        &paths,
        &service_env,
        &[
            "snapshot",
            "--snapshot-dir",
            &snap_dir_str,
            "--check-stopped-addr",
            &py0_addr,
        ],
    );
    assert!(
        snap_out.status.success(),
        "xf-server state snapshot failed:\nSTDOUT:\n{}\nSTDERR:\n{}",
        String::from_utf8_lossy(&snap_out.stdout),
        String::from_utf8_lossy(&snap_out.stderr)
    );
    let verify_out = run_xf_server_state_cli(
        &paths,
        &service_env,
        &["verify", "--snapshot-dir", &snap_dir_str],
    );
    assert!(
        verify_out.status.success(),
        "xf-server state verify failed:\nSTDOUT:\n{}\nSTDERR:\n{}",
        String::from_utf8_lossy(&verify_out.stdout),
        String::from_utf8_lossy(&verify_out.stderr)
    );
    let manifest: StateSnapshotManifest = serde_json::from_slice(
        &fs::read(snapshot_dir.join("manifest.json")).expect("read manifest.json"),
    )
    .expect("parse snapshot manifest");
    for key in ["benchmark_dir", "worker_relaunch_journal"] {
        assert!(manifest.entries.iter().any(|entry| entry.key == key && entry.existed), "snapshot missing {key}");
    }
    assert!(
        manifest.entries.iter().any(|e| e.key == "monitor_config_db" && e.existed),
        "monitor_config_db must be captured"
    );

    // =========================================================================
    // PHASE 2: Real compiled Rust xf-server.exe takes over on independent port
    // =========================================================================
    let rust_port = pick_ephemeral_port();
    eprintln!("[M5-DRILL] Phase 2: starting real Rust xf-server.exe on 127.0.0.1:{rust_port}...");
    let rust_srv = ManagedService::spawn_rust_xf_server(
        rust_port,
        &paths,
        &v420_venv_root,
        &adapter_python_dir,
        &service_env,
        tmp.path(),
    );
    wait_for_service_ready(
        rust_srv.addr,
        || rust_srv.try_exit_code(),
        &log_dir,
        Duration::from_secs(30),
    )
    .await
    .expect("Phase 2 Rust xf-server failed to start");
    eprintln!("[M5-DRILL] Phase 2: Rust xf-server.exe ready");

    // Legacy JWT & API key work immediately under Rust
    let me_resp = http_request(rust_srv.addr, "GET", "/v1/auth/me", Some(&py_bearer), None)
        .await
        .unwrap();
    assert_eq!(me_resp.status, 200);
    assert_eq!(me_resp.json()["username"], "admin");

    let rev_old = http_request(
        rust_srv.addr,
        "GET",
        &format!("/v1/admin/keys/{old_key_id}/reveal"),
        Some(&py_bearer),
        None,
    )
    .await
    .unwrap();
    assert_eq!(rev_old.status, 200);
    assert_eq!(rev_old.json()["key"], old_key_plain);

    // Rotate refresh token in Rust (py_rt -> rust_rt)
    let rot_resp = http_request(
        rust_srv.addr,
        "POST",
        "/v1/auth/refresh",
        None,
        Some(&json!({"refresh_token": py_rt})),
    )
    .await
    .unwrap();
    assert_eq!(rot_resp.status, 200, "rust refresh failed: {}", rot_resp.text());
    let rot_json = rot_resp.json();
    let rust_jwt = rot_json["access_token"].as_str().unwrap().to_string();
    let rust_rt = rot_json["refresh_token"].as_str().unwrap().to_string();
    let rust_bearer = format!("Bearer {rust_jwt}");

    // Create API key, favorite, launch history, and custom GGUF model in Rust
    let rust_key_resp = http_request(
        rust_srv.addr,
        "POST",
        "/v1/admin/keys",
        Some(&rust_bearer),
        Some(&json!({"name": "rust-cutover-key"})),
    )
    .await
    .unwrap();
    assert!(matches!(rust_key_resp.status, 200 | 201));
    let rust_key_json = rust_key_resp.json();
    let rust_key_id = rust_key_json["id"].as_i64().unwrap();
    let rust_key_plain = rust_key_json["key"].as_str().unwrap().to_string();

    assert_eq!(
        http_request(
            rust_srv.addr,
            "PUT",
            "/v1/model_favorites",
            Some(&rust_bearer),
            Some(&json!({"model_name": "gemma-4"})),
        )
        .await
        .unwrap()
        .status,
        200
    );
    assert_eq!(
        http_request(
            rust_srv.addr,
            "POST",
            "/v1/launch_history",
            Some(&rust_bearer),
            Some(&json!({
                "model_name": "gemma-4",
                "model_uid": "gemma-rust-uid",
                "model_type": "LLM",
                "data": {"model_name": "gemma-4", "model_type": "LLM"}
            })),
        )
        .await
        .unwrap()
        .status,
        200
    );
    let rust_reg_resp = http_request(
        rust_srv.addr,
        "POST",
        "/v1/model_registrations/LLM",
        Some(&rust_bearer),
        Some(&json!({
            "model": custom_pytorch_model_json("rust-custom-gguf"),
            "persist": true
        })),
    )
    .await
    .unwrap();
    assert_eq!(rust_reg_resp.status, 200, "rust register failed: {}", rust_reg_resp.text());

    // SystemSettings contract verification on Rust: GET masking + strict 422 validation + atomic save
    let ss_get = http_request(
        rust_srv.addr,
        "GET",
        "/v1/cluster/system_settings",
        Some(&rust_bearer),
        None,
    )
    .await
    .unwrap();
    assert_eq!(ss_get.status, 200);
    assert_eq!(
        ss_get.json()["hf_token"],
        "hf_i********1111",
        "Rust GET /v1/cluster/system_settings must mask hf_token"
    );

    let ss_partial = http_request(
        rust_srv.addr,
        "PUT",
        "/v1/cluster/system_settings",
        Some(&rust_bearer),
        Some(&json!({"download_source": "huggingface"})),
    )
    .await
    .unwrap();
    assert_eq!(ss_partial.status, 422, "partial PUT system_settings must return 422");

    let ss_invalid = http_request(
        rust_srv.addr,
        "PUT",
        "/v1/cluster/system_settings",
        Some(&rust_bearer),
        Some(&json!({
            "download_source": "bogus",
            "hf_endpoint": "",
            "hf_token": "",
            "pip_index_url": "",
            "download_max_attempts": 3,
            "hub_detect_timeout": 3.0,
            "model_download_workers": 2
        })),
    )
    .await
    .unwrap();
    assert_eq!(ss_invalid.status, 422, "invalid download_source must return 422");

    let drill_hf_token = "hf_drill_secret_987654321";
    let ss_update = http_request(
        rust_srv.addr,
        "PUT",
        "/v1/cluster/system_settings",
        Some(&rust_bearer),
        Some(&json!({
            "download_source": "huggingface",
            "hf_endpoint": mock_hub.base_url(),
            "hf_token": drill_hf_token,
            "pip_index_url": "",
            "download_max_attempts": 4,
            "hub_detect_timeout": 5.0,
            "model_download_workers": 2
        })),
    )
    .await
    .unwrap();
    assert_eq!(ss_update.status, 200, "valid system_settings PUT failed: {}", ss_update.text());
    assert_eq!(ss_update.json()["hf_token"], "hf_d********4321");

    // Start REAL cache download under Rust (omitting `download_hub` so saved SystemSettings applies!)
    let cache_uid = "rust-rollback-download";
    let download_address = rust_srv.addr;
    let download_bearer = rust_bearer.clone();
    let download = tokio::spawn(async move {
        http_request(
            download_address,
            "POST",
            "/v1/cache/models",
            Some(&download_bearer),
            Some(&json!({
                "cache_uid": cache_uid,
                "model_name": "rust-custom-gguf",
                "model_type": "LLM",
                "model_engine": "Transformers",
                "model_format": "pytorch",
                "model_size_in_billions": 1,
                "quantization": "none",
                "enable_virtual_env": false
            })),
        ).await.unwrap()
    });

    // Wait until our local mock HF Hub actually receives the first chunk request with our saved hf_token
    let dl_wait_deadline = tokio::time::Instant::now() + Duration::from_secs(90);
    while tokio::time::Instant::now() < dl_wait_deadline {
        if mock_hub.state.first_chunk_sent.load(Ordering::SeqCst) {
            break;
        }
        let dls_poll = http_request(rust_srv.addr, "GET", "/v1/downloads", Some(&rust_bearer), None)
            .await
            .unwrap();
        if dls_poll.status == 200 {
            if let Some(task) = dls_poll.json()["list"]
                .as_array()
                .and_then(|arr| arr.iter().find(|t| t["cache_uid"] == cache_uid))
            {
                if task["status"] == "failed" {
                    panic!("Rust download worker failed early: {task}");
                }
            }
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
    assert!(
        mock_hub.state.first_chunk_sent.load(Ordering::SeqCst),
        "Rust download worker never reached local mock HF Hub configured via SystemSettings"
    );
    assert!(
        mock_hub.seen_bearer(drill_hf_token),
        "Rust download worker did not forward hf_token from SystemSettings"
    );
    let rust_download_used_settings = true;
    eprintln!("[M5-DRILL] Phase 2: Rust download hit local mock HF Hub with SystemSettings token; pausing...");

    // Pause the real download mid-flight via HTTP API
    let pause_resp = http_request(
        rust_srv.addr,
        "POST",
        &format!("/v1/downloads/{cache_uid}/pause"),
        Some(&rust_bearer),
        None,
    )
    .await
    .unwrap();
    assert_eq!(pause_resp.status, 200, "rust pause failed: {}", pause_resp.text());
    assert_eq!(pause_resp.json()["status"], "paused");
    let interrupted = download.await.unwrap();
    assert_eq!(interrupted.status, 499, "rust cache POST returned {}", interrupted.text());

    let deleted_job = http_request(rust_srv.addr, "DELETE", M6_BENCHMARK_PATH, Some(&rust_bearer), None).await.unwrap();
    assert_eq!(deleted_job.status, 200, "delete existing benchmark: {}", deleted_job.text());
    let m6_worker_operation = relaunch_m6_worker(rust_srv.addr, &rust_bearer).await;

    // Stop Rust server cleanly before Drill A rollback
    rust_srv.stop_and_drain();

    // =========================================================================
    // PHASE 3 (Drill A): Real Python v4.2.0 server #2 KEEPING Rust's writes
    // =========================================================================
    mock_hub.reset_observations();
    mock_hub.set_chunk_delay_ms(0);

    let (py_port_a, py_srv_a) = start_v420_with_retry(
        "Phase 3 (Drill A)",
        &v420_python,
        &service_env,
        tmp.path(),
        &log_dir,
    )
    .await;

    // 3.1 Auth: consumed py_rt rejected; Rust-minted rust_rt rotates cleanly; both API keys work
    let stale_rot = http_request(
        py_srv_a.addr,
        "POST",
        "/v1/auth/refresh",
        None,
        Some(&json!({"refresh_token": py_rt})),
    )
    .await
    .unwrap();
    assert_eq!(stale_rot.status, 401, "consumed py_rt must be rejected on Drill A");

    let drill_a_rot = http_request(
        py_srv_a.addr,
        "POST",
        "/v1/auth/refresh",
        None,
        Some(&json!({"refresh_token": rust_rt})),
    )
    .await
    .unwrap();
    assert_eq!(drill_a_rot.status, 200, "rust_rt refresh failed on v4.2.0: {}", drill_a_rot.text());
    let py_a_jwt = drill_a_rot.json()["access_token"].as_str().unwrap().to_string();
    let py_a_bearer = format!("Bearer {py_a_jwt}");
    let worker_a = http_request(py_srv_a.addr, "GET", &m6_worker_operation, Some(&py_a_bearer), None).await.unwrap();
    assert_eq!(worker_a.status, 200, "Python reads Rust Worker ledger: {}", worker_a.text());
    assert_eq!(worker_a.json()["status"], "succeeded");
    let job_a = http_request(py_srv_a.addr, "GET", M6_BENCHMARK_PATH, Some(&py_a_bearer), None).await.unwrap();
    assert_eq!(job_a.status, 404, "Python sees removed Benchmark job: {}", job_a.text());

    assert_eq!(
        http_request(py_srv_a.addr, "GET", "/v1/models", Some(&format!("Bearer {old_key_plain}")), None)
            .await
            .unwrap()
            .status,
        200
    );
    assert_eq!(
        http_request(py_srv_a.addr, "GET", "/v1/models", Some(&format!("Bearer {rust_key_plain}")), None)
            .await
            .unwrap()
            .status,
        200
    );
    let rev_rust_a = http_request(
        py_srv_a.addr,
        "GET",
        &format!("/v1/admin/keys/{rust_key_id}/reveal"),
        Some(&py_a_bearer),
        None,
    )
    .await
    .unwrap();
    assert_eq!(rev_rust_a.status, 200);
    assert_eq!(rev_rust_a.json()["key"], rust_key_plain);

    // 3.2 Custom model registrations loaded by real upstream v4.2.0 API
    let regs_a = http_request(py_srv_a.addr, "GET", "/v1/model_registrations/LLM", Some(&py_a_bearer), None)
        .await
        .unwrap();
    assert_eq!(regs_a.status, 200);
    let reg_names_a = sorted_string_field(regs_a.json().as_array().unwrap(), "model_name");
    assert!(reg_names_a.iter().any(|n| n == "py-custom-v2"));
    assert!(reg_names_a.iter().any(|n| n == "rust-custom-gguf"));
    assert_eq!(
        http_request(
            py_srv_a.addr,
            "GET",
            "/v1/model_registrations/LLM/rust-custom-gguf",
            Some(&py_a_bearer),
            None,
        )
        .await
        .unwrap()
        .status,
        200
    );

    // 3.3 SystemSettings & MonitorConfig persisted across custom paths
    let ss_a = http_request(py_srv_a.addr, "GET", "/v1/cluster/system_settings", Some(&py_a_bearer), None)
        .await
        .unwrap();
    assert_eq!(ss_a.status, 200);
    let ss_a_json = ss_a.json();
    assert_eq!(ss_a_json["download_source"], "huggingface");
    assert_eq!(ss_a_json["hf_endpoint"], mock_hub.base_url());
    assert_eq!(ss_a_json["hf_token"], "hf_d********4321");
    assert_eq!(ss_a_json["download_max_attempts"], 4);

    let mon_a = http_request(py_srv_a.addr, "GET", "/v1/cluster/monitor_config", Some(&py_a_bearer), None)
        .await
        .unwrap();
    assert_eq!(mon_a.status, 200);
    let mon_a_json = mon_a.json();
    assert_eq!(mon_a_json["grafana_url"], "http://grafana.drill.local:3000");
    assert_eq!(mon_a_json["cluster_name"], "m5-drill-cluster");
    assert_eq!(mon_a_json["grafana_datasource"], "prom-drill");

    // 3.4 Favorites & launch history merged cleanly
    let fav_a = http_request(py_srv_a.addr, "GET", "/v1/model_favorites", Some(&py_a_bearer), None)
        .await
        .unwrap();
    assert_eq!(fav_a.status, 200);
    let mut fav_names_a: Vec<String> = fav_a
        .json()
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|v| v.as_str().map(String::from))
        .collect();
    fav_names_a.sort();
    assert_eq!(fav_names_a, vec!["gemma-4", "whisper-small"]);

    let lh_a = http_request(py_srv_a.addr, "GET", "/v1/launch_history", Some(&py_a_bearer), None)
        .await
        .unwrap();
    assert_eq!(lh_a.status, 200);
    let lh_uids_a = sorted_string_field(lh_a.json().as_array().unwrap(), "model_uid");
    assert_eq!(lh_uids_a, vec!["gemma-rust-uid", "whisper-legacy"]);

    // 3.5 Real upstream v4.2.0 resumes Rust's paused download & applies persisted hf_endpoint/hf_token!
    let dls_a = http_request(py_srv_a.addr, "GET", "/v1/downloads", Some(&py_a_bearer), None)
        .await
        .unwrap();
    assert_eq!(dls_a.status, 200);
    assert!(
        dls_a.json()["list"]
            .as_array()
            .unwrap()
            .iter()
            .any(|t| t["cache_uid"] == cache_uid && t["status"] == "paused"),
        "Rust paused download not visible in v4.2.0 GET /v1/downloads: {}",
        dls_a.text()
    );

    let resume_a = http_request(
        py_srv_a.addr,
        "POST",
        &format!("/v1/downloads/{cache_uid}/resume"),
        Some(&py_a_bearer),
        None,
    )
    .await
    .unwrap();
    assert_eq!(resume_a.status, 200, "v4.2.0 resume_download failed: {}", resume_a.text());

    let resume_deadline = tokio::time::Instant::now() + Duration::from_secs(90);
    let mut resumed_completed = false;
    let mut last_dl_state = Value::Null;
    let mut last_cache_state = Value::Null;
    while tokio::time::Instant::now() < resume_deadline {
        let dls_now = http_request(py_srv_a.addr, "GET", "/v1/downloads", Some(&py_a_bearer), None)
            .await
            .unwrap();
        if dls_now.status == 200 {
            last_dl_state = dls_now.json();
            if let Some(task) = last_dl_state["list"]
                .as_array()
                .and_then(|arr| arr.iter().find(|t| t["cache_uid"] == cache_uid))
            {
                if task["status"] == "failed" {
                    panic!("v4.2.0 resumed download failed: {task}");
                }
            }
        }
        let cached = http_request(py_srv_a.addr, "GET", "/v1/cache/models", Some(&py_a_bearer), None)
            .await
            .unwrap();
        if cached.status == 200 {
            last_cache_state = cached.json();
            if last_cache_state["list"]
                .as_array()
                .map(|arr| arr.iter().any(|m| m["model_name"] == "rust-custom-gguf"))
                .unwrap_or(false)
            {
                resumed_completed = true;
                break;
            }
        }
        tokio::time::sleep(Duration::from_millis(300)).await;
    }
    assert!(
        resumed_completed,
        "v4.2.0 resumed download did not complete into /v1/cache/models within 90s.\n\
         last /v1/downloads: {last_dl_state}\n\
         last /v1/cache/models: {last_cache_state}\n\
         mock_hub get_requests={}, seen_bearer={}",
        mock_hub.state.get_requests.load(Ordering::SeqCst),
        mock_hub.seen_bearer(drill_hf_token)
    );
    eprintln!("[M5-DRILL] Phase 3 (Drill A): v4.2.0 resumed download completed and verified!");
    assert!(
        mock_hub.seen_bearer(drill_hf_token),
        "v4.2.0 resumed download did not apply persisted hf_token from system-settings.json"
    );
    let py_resume_used_settings = true;

    let py_a_addr = format!("127.0.0.1:{py_port_a}");
    let pre_restore_out = run_xf_server_state_cli(
        &paths,
        &service_env,
        &[
            "restore",
            "--snapshot-dir",
            &snap_dir_str,
            "--check-stopped-addr",
            &py_a_addr,
        ],
    );
    let restore_cli_rejected_while_v420_running = !pre_restore_out.status.success();
    assert!(
        restore_cli_rejected_while_v420_running,
        "xf-server state restore MUST reject while Python v4.2.0 server is running"
    );

    py_srv_a.stop_and_drain();

    // =========================================================================
    // PHASE 4 (Drill B): Transactional snapshot restore via `xf-server state restore` CLI + Real Python v4.2.0 server #3
    // =========================================================================
    let restore_out = run_xf_server_state_cli(
        &paths,
        &service_env,
        &[
            "restore",
            "--snapshot-dir",
            &snap_dir_str,
            "--check-stopped-addr",
            &py_a_addr,
        ],
    );
    assert!(
        restore_out.status.success(),
        "xf-server state restore failed:\nSTDOUT:\n{}\nSTDERR:\n{}",
        String::from_utf8_lossy(&restore_out.stdout),
        String::from_utf8_lossy(&restore_out.stderr)
    );
    let restore_json: Value =
        serde_json::from_slice(&restore_out.stdout).expect("parse restore CLI JSON output");
    assert_eq!(restore_json["action"], "restore");
    assert_eq!(restore_json["status"], "ok");
    assert_eq!(restore_json["entries_count"], manifest.entries.len());

    let (py_port_b, py_srv_b) = start_v420_with_retry(
        "Phase 4 (Drill B)",
        &v420_python,
        &service_env,
        tmp.path(),
        &log_dir,
    )
    .await;

    // 4.1 Post-cutover rust_rt & rust_key_plain rejected; pre-cutover py_rt & old_key work again
    assert_eq!(
        http_request(
            py_srv_b.addr,
            "POST",
            "/v1/auth/refresh",
            None,
            Some(&json!({"refresh_token": rust_rt})),
        )
        .await
        .unwrap()
        .status,
        401
    );
    let drill_b_rot = http_request(
        py_srv_b.addr,
        "POST",
        "/v1/auth/refresh",
        None,
        Some(&json!({"refresh_token": py_rt})),
    )
    .await
    .unwrap();
    assert_eq!(drill_b_rot.status, 200, "pre-cutover py_rt failed after snapshot restore: {}", drill_b_rot.text());
    let py_b_bearer = format!("Bearer {}", drill_b_rot.json()["access_token"].as_str().unwrap());
    for (path, expected) in [(M6_BASELINE_WORKER_OP, 200), (&m6_worker_operation, 404), (M6_BENCHMARK_PATH, 200)] {
        let restored = http_request(py_srv_b.addr, "GET", path, Some(&py_b_bearer), None).await.unwrap();
        assert_eq!(restored.status, expected, "restored {path}: {}", restored.text());
    }

    assert_eq!(
        http_request(py_srv_b.addr, "GET", "/v1/models", Some(&format!("Bearer {rust_key_plain}")), None)
            .await
            .unwrap()
            .status,
        401
    );
    assert_eq!(
        http_request(py_srv_b.addr, "GET", "/v1/models", Some(&format!("Bearer {old_key_plain}")), None)
            .await
            .unwrap()
            .status,
        200
    );

    // 4.2 Custom registrations, SystemSettings, MonitorConfig, Favorites, LaunchHistory, Downloads & Cache
    let regs_b = http_request(py_srv_b.addr, "GET", "/v1/model_registrations/LLM", Some(&py_b_bearer), None)
        .await
        .unwrap();
    assert_eq!(regs_b.status, 200);
    let reg_names_b = sorted_string_field(regs_b.json().as_array().unwrap(), "model_name");
    assert!(reg_names_b.iter().any(|n| n == "py-custom-v2"));
    assert!(
        !reg_names_b.iter().any(|n| n == "rust-custom-gguf"),
        "post-cutover rust-custom-gguf must be reverted in Drill B"
    );
    assert_eq!(
        http_request(py_srv_b.addr, "GET", "/v1/model_registrations/LLM/py-custom-v2", Some(&py_b_bearer), None)
            .await
            .unwrap()
            .status,
        200
    );
    let missing_reg = http_request(
        py_srv_b.addr,
        "GET",
        "/v1/model_registrations/LLM/rust-custom-gguf",
        Some(&py_b_bearer),
        None,
    )
    .await
    .unwrap();
    assert!(
        matches!(missing_reg.status, 400 | 404),
        "expected 400/404 for reverted registration, got {} {}",
        missing_reg.status,
        missing_reg.text()
    );

    let ss_b = http_request(py_srv_b.addr, "GET", "/v1/cluster/system_settings", Some(&py_b_bearer), None)
        .await
        .unwrap()
        .json();
    assert_eq!(ss_b["download_source"], "modelscope");
    assert_eq!(ss_b["hf_endpoint"], "");
    assert_eq!(ss_b["hf_token"], "hf_i********1111");

    let mon_b = http_request(py_srv_b.addr, "GET", "/v1/cluster/monitor_config", Some(&py_b_bearer), None)
        .await
        .unwrap()
        .json();
    assert_eq!(mon_b["grafana_url"], "http://grafana.drill.local:3000");
    assert_eq!(mon_b["cluster_name"], "m5-drill-cluster");

    let fav_b = http_request(py_srv_b.addr, "GET", "/v1/model_favorites", Some(&py_b_bearer), None)
        .await
        .unwrap()
        .json();
    assert_eq!(fav_b, json!(["whisper-small"]));

    let lh_b = http_request(py_srv_b.addr, "GET", "/v1/launch_history", Some(&py_b_bearer), None)
        .await
        .unwrap()
        .json();
    let lh_uids_b = sorted_string_field(lh_b.as_array().unwrap(), "model_uid");
    assert_eq!(lh_uids_b, vec!["whisper-legacy"]);

    let dls_b = http_request(py_srv_b.addr, "GET", "/v1/downloads", Some(&py_b_bearer), None)
        .await
        .unwrap()
        .json();
    assert!(dls_b["list"].as_array().unwrap().is_empty());

    let cached_b = http_request(py_srv_b.addr, "GET", "/v1/cache/models", Some(&py_b_bearer), None)
        .await
        .unwrap()
        .json();
    assert!(
        !cached_b["list"]
            .as_array()
            .unwrap()
            .iter()
            .any(|m| m["model_name"] == "rust-custom-gguf"),
        "post-cutover cached model must be reverted after snapshot restore"
    );

    py_srv_b.stop_and_drain();

    assert_eq!(candidate_artifact_sha256(), artifact_sha256, "candidate binary changed during drill");
    // Bind the report to the executable rather than the checkout's HEAD at test time.
    let report = json!({
        "milestone": "M5-real-dual-service-rollback-drill",
        "artifact_sha256": artifact_sha256,
        "artifact_build_info": build_info,
        "cli_binary_path": env!("CARGO_BIN_EXE_xf-server"),
        "snapshot_cli_rejected_while_v420_running": snapshot_cli_rejected_while_v420_running,
        "restore_cli_rejected_while_v420_running": restore_cli_rejected_while_v420_running,
        "upstream_baseline_version": "v4.2.0",
        "upstream_baseline_commit": "02e362e3c1710bf4d20f915c23fc98ac5b20ef4c",
        "gpu_touched": false,
        "production_9997_touched": false,
        "runtime_config": {
            "isolation_verified": true,
            "custom_non_db_filenames": [
                "auth_store.sqlite",
                "launch_history.sqlite3",
                "download_tasks.sqlite",
                "monitor_config.sqlite",
                "custom_system_settings.json"
            ],
            "ports": {
                "py_phase0": py_port_0,
                "rust_phase2": rust_port,
                "py_drill_a": py_port_a,
                "py_drill_b": py_port_b,
                "mock_hf_hub": mock_hub.addr.port()
            }
        },
        "snapshot_manifest_version": manifest.version,
        "snapshot_manifest_entries": manifest.entries.len(),
        "m6_operational_state": {
            "v420_read_rust_worker_relaunch_in_drill_a": true,
            "v420_observed_rust_benchmark_delete_in_drill_a": true,
            "v420_read_pre_cutover_benchmark_and_worker_ledger_in_drill_b": true,
        },
        "system_settings_runtime_verified": {
            "rust_get_masked": true,
            "rust_put_partial_and_invalid_422": true,
            "rust_download_used_hf_endpoint_and_token": rust_download_used_settings,
            "python_resume_used_persisted_hf_endpoint_and_token": py_resume_used_settings
        },
        "drill_a_real_v420_keep_rust_writes": {
            "ok": true,
            "custom_models_loaded": ["py-custom-v2", "rust-custom-gguf"],
            "favorites": fav_names_a,
            "launch_history_uids": lh_uids_a,
            "monitor_config_preserved": true,
            "rust_paused_download_resumed_and_completed": resumed_completed
        },
        "drill_b_real_v420_snapshot_restore": {
            "ok": true,
            "favorites": ["whisper-small"],
            "launch_history_uids": lh_uids_b,
            "monitor_config_preserved": true,
            "post_cutover_model_and_cache_reverted": true
        }
    });

    let report_path = resolve_report_path();
    if let Some(parent) = report_path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    fs::write(&report_path, serde_json::to_string_pretty(&report).unwrap()).unwrap();
}
