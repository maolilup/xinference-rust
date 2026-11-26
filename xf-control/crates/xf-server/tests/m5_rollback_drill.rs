use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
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
use xf_runtime::{DownloadManager, MaintenanceService, ReplicaSupervisor};
use xf_server::{build_router, AppState};
use xf_store::{
    capture_state_snapshot, checkpoint_sqlite_file, restore_state_snapshot, AuthFacade,
    DownloadTaskRecord, FavoritesStore, LaunchHistoryStore, SystemSettingsStore,
};

const V420_PY: &str = r"e:\Project\xf_rust\audit\.v420-venv\Scripts\python.exe";
const AUDIT_OUT: &str = r"e:\Project\xf_rust\audit\m5-rollback-drill-verification.json";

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

fn run_v420_python(home: &Path, script: &str) -> Value {
    let out = Command::new(V420_PY)
        .arg("-c")
        .arg(script)
        .env("XINFERENCE_HOME", home)
        .env("PYTHONUTF8", "1")
        .output()
        .expect("failed to execute v4.2.0 python");
    assert!(
        out.status.success(),
        "v4.2.0 python failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    let last_line = stdout.trim().lines().last().unwrap_or("{}");
    serde_json::from_str(last_line)
        .unwrap_or_else(|e| panic!("Invalid JSON from v4.2.0 python ({e}): {stdout}"))
}

/// Isolated zero-GPU M5 full-state snapshot & bidirectional rollback drill:
/// - Phase 0: Seed complete baseline state using upstream Python `v4.2.0`
///   (`auth.db` + `model_favorites`, `jwt_secret_key`, `encryption_key`, `launch_history.db`,
///    `download_tasks.db` + partial `.part` file, `system-settings.json`, `model/v2/llm` + legacy `model/embedding`).
/// - Phase 1: Capture consistent pre-cutover snapshot strictly from `ResolvedStatePaths::snapshot_manifest()`.
/// - Phase 2: Cut over to Rust `xf-server`, verify all pre-cutover state works, and perform real writes across every store.
/// - Phase 3 (Drill A): Roll back directly to Python `v4.2.0` *keeping Rust's new writes* and verify every artifact via `v4.2.0`.
/// - Phase 4 (Drill B): Restore the pre-cutover snapshot via `restore_state_snapshot()` and verify via `v4.2.0`
///   that every artifact matches the exact pre-cutover baseline and all Rust post-cutover writes are cleanly reverted.
#[tokio::test]
async fn m5_isolated_bidirectional_rollback_drill() {
    let tmp = tempdir().unwrap();
    let home = tmp.path().join("isolated_9997_home");
    let snapshot_dir = tmp.path().join("snapshot_pre_cutover");
    fs::create_dir_all(&home).unwrap();

    // =========================================================================
    // PHASE 0: Upstream Python v4.2.0 creates full baseline state
    // =========================================================================
    let seed_script = r#"
import json, os, time
from pathlib import Path
from xinference.api.oauth2.advanced.auth_service import AdvancedAuthService
from xinference.api.oauth2.advanced.crypto import get_password_hash
from xinference.core.model_favorites_store import SQLiteModelFavoritesStore
from xinference.core.launch_history_store import LaunchHistoryStore
from xinference.core.download_task_store import DownloadTaskStore
from xinference.core.system_settings_store import SystemSettingsStore

home = Path(os.environ["XINFERENCE_HOME"])
auth_dir = home / "auth"
auth_dir.mkdir(parents=True, exist_ok=True)
auth_db = auth_dir / "auth.db"
jwt_secret = "m5-drill-persisted-jwt-secret-key-0123456789"
enc_key = "m5-drill-persisted-encryption-key-0123456789"
(auth_dir / "jwt_secret_key").write_text(jwt_secret, encoding="utf-8")
(auth_dir / "encryption_key").write_text(enc_key, encoding="utf-8")

auth = AdvancedAuthService(
    db_path=str(auth_db),
    jwt_secret_key=jwt_secret,
    encryption_key=enc_key,
)
uid = auth.db.create_user(
    username="admin",
    password_hash=get_password_hash("V420AdminPass123"),
    source="local",
    permissions=["admin"],
)
login_res = auth.login("admin", "V420AdminPass123")
old_key = auth.create_api_key_for_user(user_id=uid, name="legacy-py-key", description="seeded by v4.2.0")

fav = SQLiteModelFavoritesStore(str(auth_db))
fav.add(uid, "whisper-small")

lh = LaunchHistoryStore(str(home / "launch_history.db"))
lh.upsert(
    model_name="whisper-small",
    model_uid="whisper-legacy",
    data={"model_name": "whisper-small", "model_type": "audio"},
    username="admin",
)

dt = DownloadTaskStore(str(home / "download_tasks.db"))
dt.upsert({
    "cache_uid": "dl-legacy-1",
    "model_name": "demo-legacy",
    "model_type": "LLM",
    "model_engine": "llama.cpp",
    "model_version": "demo-legacy-v1",
    "worker_address": "127.0.0.1:9997",
    "status": "paused",
    "progress": 0.25,
    "payload": {"model_name": "demo-legacy"},
})
part_dir = home / "cache" / "v2" / "demo-legacy-v1"
part_dir.mkdir(parents=True, exist_ok=True)
(part_dir / "weights.bin.part").write_bytes(b"LEGACY_PARTIAL_BYTES_0123456789")

ss = SystemSettingsStore(str(home / "system-settings.json"), environ={})
ss.save_public({
    "download_source": "modelscope",
    "hf_endpoint": "",
    "hf_token": "",
    "pip_index_url": "",
    "download_max_attempts": 3,
    "hub_detect_timeout": 3.0,
    "model_download_workers": 2,
})

# Seed v2 custom LLM + legacy custom embedding registration
v2_llm_dir = home / "model" / "v2" / "llm"
v2_llm_dir.mkdir(parents=True, exist_ok=True)
(v2_llm_dir / "py-custom-v2.json").write_text(json.dumps({
    "version": 2,
    "model_name": "py-custom-v2",
    "model_lang": ["en"],
    "model_ability": ["generate"],
    "model_family": "other",
    "model_specs": [{
        "model_format": "pytorch",
        "model_size_in_billions": 1,
        "quantization": "none",
        "model_id": "example/py-custom-v2",
        "model_hub": "huggingface",
    }],
}), encoding="utf-8")

legacy_emb_dir = home / "model" / "embedding"
legacy_emb_dir.mkdir(parents=True, exist_ok=True)
(legacy_emb_dir / "py-legacy-emb.json").write_text(json.dumps({
    "model_name": "py-legacy-emb",
    "dimensions": 384,
    "max_tokens": 512,
    "language": ["en"],
    "model_id": "example/py-legacy-emb",
}), encoding="utf-8")

print(json.dumps({
    "user_id": uid,
    "access_token": login_res["access_token"],
    "refresh_token": login_res["refresh_token"],
    "old_key_id": old_key["id"],
    "old_key_plain": old_key["key"],
}))
"#;
    let seed = run_v420_python(&home, seed_script);
    let py_jwt = seed["access_token"].as_str().unwrap().to_string();
    let py_rt = seed["refresh_token"].as_str().unwrap().to_string();
    let old_key_id = seed["old_key_id"].as_i64().unwrap();
    let old_key_plain = seed["old_key_plain"].as_str().unwrap().to_string();

    // =========================================================================
    // PHASE 1: Dynamic runtime-resolved full-state snapshot before Rust cutover
    // =========================================================================
    let paths = ResolvedStatePaths::resolve(&home, catalog_dir(), None, None);
    let manifest = capture_state_snapshot(&paths, &snapshot_dir).unwrap();
    assert!(
        manifest.entries.iter().any(|e| e.original_path == paths.auth_db && e.existed),
        "auth.db must be captured in dynamic manifest"
    );
    assert!(
        manifest.entries.iter().any(|e| e.original_path == paths.writable_cache_dir && e.existed),
        "writable_cache_dir (partial downloads) must be captured in dynamic manifest"
    );

    // =========================================================================
    // PHASE 2: Rust xf-server takes over & produces real writes across all stores
    // =========================================================================
    let (rust_rt, rust_key_id, rust_key_plain) = {
        let auth = AuthFacade::open(&paths, AuthRuntimeConfig::from_env(true)).unwrap();
        let favorites = FavoritesStore::open(&paths.auth_db).unwrap();
        let history = LaunchHistoryStore::open(&paths.launch_history_db).unwrap();
        let settings = SystemSettingsStore::open(&paths.system_settings_file).unwrap();
        let registry = RegistryFacade::load(&paths).unwrap();
        let supervisor = Arc::new(ReplicaSupervisor::new(
            AbiBaseConfig::from_env(PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../..")).join("python")),
            IpcRuntimeConfig::default(),
            paths.xinference_home.clone(),
            paths.cache_dir.clone(),
            paths.writable_cache_dir.clone(),
            paths.writable_virtualenv_dir.clone(),
            None,
        ));
        let downloads = Arc::new(
            DownloadManager::open(&paths.download_tasks_db, &paths.writable_cache_dir, "127.0.0.1:9997")
                .unwrap(),
        );
        let maintenance = Arc::new(MaintenanceService::new(
            paths.writable_virtualenv_dir.clone(),
            None,
            paths.writable_cache_dir.clone(),
            None,
            paths.xinference_home.clone(),
            "127.0.0.1:9997".to_string(),
        ));
        let state = Arc::new(AppState {
            paths: paths.clone(),
            auth,
            favorites,
            history,
            settings,
            registry,
            supervisor,
            downloads: downloads.clone(),
            maintenance,
            started_at: Instant::now(),
            bind_addr: "127.0.0.1:9997".to_string(),
        });
        let app = build_router(state.clone());

        // Verify legacy Python JWT & API key work immediately under Rust
        let me = read_json(
            app.clone()
                .oneshot(
                    Request::builder()
                        .uri("/v1/auth/me")
                        .header(header::AUTHORIZATION, format!("Bearer {py_jwt}"))
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap(),
        )
        .await;
        assert_eq!(me["username"], "admin");

        let reveal_old = read_json(
            app.clone()
                .oneshot(
                    Request::builder()
                        .uri(format!("/v1/admin/keys/{old_key_id}/reveal"))
                        .header(header::AUTHORIZATION, format!("Bearer {py_jwt}"))
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap(),
        )
        .await;
        assert_eq!(reveal_old["key"], old_key_plain);

        // 2.1 Rotate refresh token in Rust (consumes py_rt -> mints rust_rt)
        let rotated = read_json(
            app.clone()
                .oneshot(
                    Request::builder()
                        .method(Method::POST)
                        .uri("/v1/auth/refresh")
                        .header(header::CONTENT_TYPE, "application/json")
                        .body(Body::from(json!({"refresh_token": py_rt}).to_string()))
                        .unwrap(),
                )
                .await
                .unwrap(),
        )
        .await;
        let rust_jwt = rotated["access_token"].as_str().unwrap().to_string();
        let rust_rt = rotated["refresh_token"].as_str().unwrap().to_string();
        let rust_bearer = format!("Bearer {rust_jwt}");

        // 2.2 Create a new API key in Rust
        let created_key = read_json(
            app.clone()
                .oneshot(
                    Request::builder()
                        .method(Method::POST)
                        .uri("/v1/admin/keys")
                        .header(header::AUTHORIZATION, &rust_bearer)
                        .header(header::CONTENT_TYPE, "application/json")
                        .body(Body::from(json!({"name": "rust-cutover-key"}).to_string()))
                        .unwrap(),
                )
                .await
                .unwrap(),
        )
        .await;
        let rust_key_id = created_key["id"].as_i64().unwrap();
        let rust_key_plain = created_key["key"].as_str().unwrap().to_string();

        // 2.3 Add favorite in Rust
        let fav_put = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::PUT)
                    .uri("/v1/model_favorites")
                    .header(header::AUTHORIZATION, &rust_bearer)
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(json!({"model_name": "gemma-4"}).to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(fav_put.status(), StatusCode::OK);

        // 2.4 Register a new v2 custom LLM in Rust
        let reg_post = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/model_registrations/LLM")
                    .header(header::AUTHORIZATION, &rust_bearer)
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({
                            "model": json!({
                                "version": 2,
                                "model_name": "rust-custom-llm",
                                "model_lang": ["en"],
                                "model_ability": ["generate"],
                                "model_family": "other",
                                "model_specs": [{
                                    "model_format": "pytorch",
                                    "model_size_in_billions": 1,
                                    "quantization": "none",
                                    "model_id": "example/rust-custom-llm",
                                    "model_hub": "huggingface",
                                }]
                            }).to_string(),
                            "persist": true
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(reg_post.status(), StatusCode::OK);

        // 2.5 Record launch history in Rust
        let lh_post = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/launch_history")
                    .header(header::AUTHORIZATION, &rust_bearer)
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({
                            "model_name": "gemma-4",
                            "model_uid": "gemma-rust-uid",
                            "model_type": "LLM",
                            "data": {"model_name": "gemma-4", "model_type": "LLM"}
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(lh_post.status(), StatusCode::OK);

        // 2.6 Update system settings in Rust (v4.2.0 schema: download_source)
        let ss_put = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::PUT)
                    .uri("/v1/cluster/system_settings")
                    .header(header::AUTHORIZATION, &rust_bearer)
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(json!({"download_source": "huggingface"}).to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(ss_put.status(), StatusCode::OK);

        // 2.7 Persist a new unfinished download task + partial file in Rust
        downloads
            .store()
            .upsert(&DownloadTaskRecord {
                cache_uid: "dl-rust-2".to_string(),
                model_name: "demo-rust".to_string(),
                model_type: "LLM".to_string(),
                model_engine: Some("llama.cpp".to_string()),
                model_version: Some("demo-rust-v1".to_string()),
                worker_address: Some("127.0.0.1:9997".to_string()),
                status: "paused".to_string(),
                progress: 0.6,
                payload: json!({"model_name": "demo-rust"}),
                download_files: json!([]),
                error: None,
                created_at: 1000.0,
                updated_at: 1001.0,
            })
            .unwrap();
        let rust_part_dir = paths.writable_cache_dir.join("demo-rust-v1");
        fs::create_dir_all(&rust_part_dir).unwrap();
        fs::write(rust_part_dir.join("model.gguf.part"), b"RUST_PARTIAL_BYTES").unwrap();

        (rust_rt, rust_key_id, rust_key_plain)
    };

    // Checkpoint SQLite DBs cleanly after stopping Rust server
    for db in [&paths.auth_db, &paths.launch_history_db, &paths.download_tasks_db] {
        checkpoint_sqlite_file(db).unwrap();
    }

    // =========================================================================
    // PHASE 3 (Drill A): Direct rollback to v4.2.0 KEEPING Rust's new writes
    // =========================================================================
    let verify_keep_script = format!(
        r#"
import json, os
from pathlib import Path
from xinference.api.oauth2.advanced.auth_service import AdvancedAuthService
from xinference.core.model_favorites_store import SQLiteModelFavoritesStore
from xinference.core.launch_history_store import LaunchHistoryStore
from xinference.core.download_task_store import DownloadTaskStore
from xinference.core.system_settings_store import SystemSettingsStore

home = Path(os.environ["XINFERENCE_HOME"])
auth_db = home / "auth" / "auth.db"
jwt_secret = (home / "auth" / "jwt_secret_key").read_text(encoding="utf-8").strip()
enc_key = (home / "auth" / "encryption_key").read_text(encoding="utf-8").strip()
auth = AdvancedAuthService(
    db_path=str(auth_db),
    jwt_secret_key=jwt_secret,
    encryption_key=enc_key,
)

# Old rotated py_rt must stay invalid; Rust-minted rust_rt must rotate cleanly under Python v4.2.0!
assert auth.refresh_access_token({py_rt:?}) is None, "consumed py_rt must remain rejected"
rot = auth.refresh_access_token({rust_rt:?})
assert rot is not None and rot.get("access_token"), "Rust refresh token failed under v4.2.0"

# Both legacy key and Rust-created key must decrypt & validate under Python v4.2.0!
assert auth.reveal_api_key({old_key_id}) == {old_key_plain:?}
assert auth.reveal_api_key({rust_key_id}) == {rust_key_plain:?}
assert auth.validate_api_key({old_key_plain:?}) is not None
assert auth.validate_api_key({rust_key_plain:?}) is not None

# Favorites in auth.db must contain both legacy & Rust-added models
favs = sorted(SQLiteModelFavoritesStore(str(auth_db)).list(1))
assert favs == ["gemma-4", "whisper-small"], f"unexpected favs: {{favs}}"

# Custom registrations: v2 (legacy + rust) & legacy dir must all be readable
v2_files = sorted(p.stem for p in (home / "model" / "v2" / "llm").glob("*.json"))
legacy_files = sorted(p.stem for p in (home / "model" / "embedding").glob("*.json"))
assert v2_files == ["py-custom-v2", "rust-custom-llm"], f"unexpected v2_files: {{v2_files}}"
assert legacy_files == ["py-legacy-emb"], f"unexpected legacy_files: {{legacy_files}}"

# Launch history must contain both entries
lh_rows = LaunchHistoryStore(str(home / "launch_history.db")).list()
lh_uids = sorted(r["model_uid"] for r in lh_rows)
assert lh_uids == ["gemma-rust-uid", "whisper-legacy"], f"unexpected lh_uids: {{lh_uids}}"

# System settings must reflect Rust update via v4.2.0 versioned schema
ss = SystemSettingsStore(str(home / "system-settings.json"), environ={{}})
assert ss.get().download_source == "huggingface", f"unexpected download_source: {{ss.get()}}"

# Unfinished downloads & partial files must both be visible
dl_rows = DownloadTaskStore(str(home / "download_tasks.db")).list_unfinished()
dl_uids = sorted(r["cache_uid"] for r in dl_rows)
assert dl_uids == ["dl-legacy-1", "dl-rust-2"], f"unexpected dl_uids: {{dl_uids}}"
assert (home / "cache" / "v2" / "demo-rust-v1" / "model.gguf.part").read_bytes() == b"RUST_PARTIAL_BYTES"

print(json.dumps({{
    "drill_a_keep_writes_ok": True,
    "favorites": favs,
    "v2_custom_llm": v2_files,
    "legacy_custom_emb": legacy_files,
    "launch_history_uids": lh_uids,
    "unfinished_downloads": dl_uids,
}}))
"#
    );
    let drill_a = run_v420_python(&home, &verify_keep_script);
    assert_eq!(drill_a["drill_a_keep_writes_ok"], true);

    // =========================================================================
    // PHASE 4 (Drill B): Restore pre-cutover snapshot & verify exact baseline via v4.2.0
    // =========================================================================
    let restored_manifest = restore_state_snapshot(&snapshot_dir).unwrap();
    assert_eq!(restored_manifest.entries.len(), manifest.entries.len());

    let verify_restore_script = format!(
        r#"
import json, os
from pathlib import Path
from xinference.api.oauth2.advanced.auth_service import AdvancedAuthService
from xinference.core.model_favorites_store import SQLiteModelFavoritesStore
from xinference.core.launch_history_store import LaunchHistoryStore
from xinference.core.download_task_store import DownloadTaskStore
from xinference.core.system_settings_store import SystemSettingsStore

home = Path(os.environ["XINFERENCE_HOME"])
auth_db = home / "auth" / "auth.db"
jwt_secret = (home / "auth" / "jwt_secret_key").read_text(encoding="utf-8").strip()
enc_key = (home / "auth" / "encryption_key").read_text(encoding="utf-8").strip()
auth = AdvancedAuthService(
    db_path=str(auth_db),
    jwt_secret_key=jwt_secret,
    encryption_key=enc_key,
)

# Pre-cutover py_rt must work again; Rust-created key & rust_rt must be gone!
assert auth.refresh_access_token({rust_rt:?}) is None, "post-cutover rust_rt must be reverted"
rot = auth.refresh_access_token({py_rt:?})
assert rot is not None and rot.get("access_token"), "pre-cutover py_rt failed after snapshot restore"
assert auth.reveal_api_key({old_key_id}) == {old_key_plain:?}
assert auth.validate_api_key({rust_key_plain:?}) is None, "post-cutover rust key must be reverted"

# Favorites reverted cleanly to ["whisper-small"]
favs = sorted(SQLiteModelFavoritesStore(str(auth_db)).list(1))
assert favs == ["whisper-small"], f"unexpected restored favs: {{favs}}"

# Custom registrations reverted cleanly to pre-cutover v2 + legacy
v2_files = sorted(p.stem for p in (home / "model" / "v2" / "llm").glob("*.json"))
legacy_files = sorted(p.stem for p in (home / "model" / "embedding").glob("*.json"))
assert v2_files == ["py-custom-v2"], f"unexpected restored v2_files: {{v2_files}}"
assert legacy_files == ["py-legacy-emb"], f"unexpected restored legacy_files: {{legacy_files}}"

# Launch history reverted
lh_rows = LaunchHistoryStore(str(home / "launch_history.db")).list()
lh_uids = sorted(r["model_uid"] for r in lh_rows)
assert lh_uids == ["whisper-legacy"], f"unexpected restored lh_uids: {{lh_uids}}"

# System settings reverted
ss = SystemSettingsStore(str(home / "system-settings.json"), environ={{}})
assert ss.get().download_source == "modelscope", f"unexpected restored download_source: {{ss.get()}}"

# Unfinished downloads & partial bytes reverted cleanly
dl_rows = DownloadTaskStore(str(home / "download_tasks.db")).list_unfinished()
dl_uids = sorted(r["cache_uid"] for r in dl_rows)
assert dl_uids == ["dl-legacy-1"], f"unexpected restored dl_uids: {{dl_uids}}"
assert (home / "cache" / "v2" / "demo-legacy-v1" / "weights.bin.part").read_bytes() == b"LEGACY_PARTIAL_BYTES_0123456789"
assert not (home / "cache" / "v2" / "demo-rust-v1").exists(), "post-cutover partial dir must be reverted"

print(json.dumps({{
    "drill_b_snapshot_restore_ok": True,
    "favorites": favs,
    "v2_custom_llm": v2_files,
    "legacy_custom_emb": legacy_files,
    "launch_history_uids": lh_uids,
    "unfinished_downloads": dl_uids,
}}))
"#
    );
    let drill_b = run_v420_python(&home, &verify_restore_script);
    assert_eq!(drill_b["drill_b_snapshot_restore_ok"], true);

    let report = json!({
        "milestone": "M5-isolated-rollback-drill",
        "gpu_touched": false,
        "production_9997_touched": false,
        "snapshot_manifest_entries": manifest.entries.len(),
        "drill_a_keep_rust_writes": drill_a,
        "drill_b_restore_pre_cutover_snapshot": drill_b,
    });
    if let Some(parent) = Path::new(AUDIT_OUT).parent() {
        let _ = fs::create_dir_all(parent);
    }
    fs::write(AUDIT_OUT, serde_json::to_string_pretty(&report).unwrap()).unwrap();
}
