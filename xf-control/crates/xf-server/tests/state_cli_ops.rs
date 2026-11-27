use std::collections::HashMap;
use std::fs;
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use rusqlite::Connection;
use serde_json::Value;
use tempfile::tempdir;
use xf_config::{ResolvedStatePaths, ISOLATED_STATE_ENV_VARS};
use xf_store::{restore_lock_path, ExclusiveFileLock};

fn isolated_env(root: &Path) -> HashMap<String, String> {
    let custom = root.join("custom_stores");
    let mut env = HashMap::new();
    env.insert(
        "XINFERENCE_AUTH_DB_PATH".to_string(),
        custom.join("auth.sqlite").to_string_lossy().into_owned(),
    );
    env.insert(
        "XINFERENCE_LAUNCH_HISTORY_DB_PATH".to_string(),
        custom.join("launch.sqlite3").to_string_lossy().into_owned(),
    );
    env.insert(
        "XINFERENCE_DOWNLOAD_TASK_DB_PATH".to_string(),
        custom.join("downloads.sqlite").to_string_lossy().into_owned(),
    );
    env.insert(
        "XINFERENCE_MONITOR_CONFIG_DB_PATH".to_string(),
        custom.join("monitor.sqlite").to_string_lossy().into_owned(),
    );
    env.insert(
        "XINFERENCE_SYSTEM_SETTINGS_PATH".to_string(),
        custom.join("settings.json").to_string_lossy().into_owned(),
    );
    env
}

fn resolve_isolated_paths(root: &Path, env: &HashMap<String, String>) -> ResolvedStatePaths {
    let home = root.join("home");
    let paths =
        ResolvedStatePaths::resolve_with_lookup(&home, &home, None, None, |k| env.get(k).cloned());
    paths.validate_writable_paths_within(root).unwrap();
    paths
}

fn run_xf_server_state(home: &Path, env: &HashMap<String, String>, args: &[&str]) -> Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_xf-server"));
    for var in ISOLATED_STATE_ENV_VARS {
        cmd.env_remove(var);
    }
    cmd.env("XINFERENCE_HOME", home);
    for (k, v) in env {
        cmd.env(k, v);
    }
    cmd.arg("state").args(args).output().unwrap()
}

fn parse_stdout_json(out: &Output) -> Value {
    assert!(
        out.status.success(),
        "command failed (code={:?}):\nSTDOUT:\n{}\nSTDERR:\n{}",
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).expect("stdout must be valid JSON")
}

fn sibling_temp(target: &Path, tag: &str, nonce: &str) -> PathBuf {
    let parent = target.parent().unwrap_or_else(|| Path::new("."));
    let name = target
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "item".to_string());
    parent.join(format!(".{name}.{tag}-{nonce}"))
}

fn assert_no_leftover_temp_files(dir: &Path) {
    if !dir.exists() {
        return;
    }
    for entry in fs::read_dir(dir).unwrap() {
        let p = entry.unwrap().path();
        if p.is_dir() {
            assert_no_leftover_temp_files(&p);
        } else {
            let name = p.file_name().unwrap().to_string_lossy();
            assert!(
                !name.contains(".xf-orig-")
                    && !name.contains(".xf-stage-")
                    && name != ".xf-restore-journal.json",
                "unexpected leftover restore temp file: {}",
                p.display()
            );
        }
    }
}

#[test]
fn state_cli_end_to_end_guards_snapshot_verify_recover_and_restore() {
    let tmp = tempdir().unwrap();
    let env = isolated_env(tmp.path());
    let paths = resolve_isolated_paths(tmp.path(), &env);

    fs::create_dir_all(paths.auth_db.parent().unwrap()).unwrap();
    fs::create_dir_all(&paths.auth_dir).unwrap();
    for (db, tag) in [(&paths.auth_db, "auth_v1"), (&paths.launch_history_db, "lh_v1")] {
        let c = Connection::open(db).unwrap();
        c.execute_batch(&format!(
            "PRAGMA journal_mode=WAL;
             CREATE TABLE t (v TEXT);
             INSERT INTO t VALUES ('{tag}');"
        ))
        .unwrap();
    }
    fs::write(&paths.jwt_secret_file, b"jwt_v1").unwrap();
    fs::write(&paths.system_settings_file, r#"{"version":1}"#).unwrap();

    let home = &paths.xinference_home;
    let snap_dir = tmp.path().join("snap");
    let snap_str = snap_dir.to_string_lossy().into_owned();

    // 1. Live TCP listener guard rejects snapshot, restore, and recover before touching disk.
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr_str = listener.local_addr().unwrap().to_string();
    for op_args in [
        vec!["snapshot", "--snapshot-dir", &snap_str, "--check-stopped-addr", &addr_str],
        vec!["restore", "--snapshot-dir", &snap_str, "--check-stopped-addr", &addr_str],
        vec!["recover", "--check-stopped-addr", &addr_str],
    ] {
        let out = run_xf_server_state(home, &env, &op_args);
        let stderr = String::from_utf8_lossy(&out.stderr);
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            !out.status.success(),
            "expected stopped-addr check to reject `{op_args:?}`\nSTDOUT:\n{stdout}\nSTDERR:\n{stderr}"
        );
        assert!(
            stderr.contains("still accepting TCP connections"),
            "expected active TCP listener rejection for `{op_args:?}`\nSTDOUT:\n{stdout}\nSTDERR:\n{stderr}"
        );
    }
    assert!(!snap_dir.join("manifest.json").exists());
    drop(listener);

    // 2. Active `.xf-server.lock` (running xf-server guard) rejects snapshot/restore/recover.
    let server_lock =
        ExclusiveFileLock::try_acquire(&paths.xinference_home.join(".xf-server.lock")).unwrap();
    for op_args in [
        vec!["snapshot", "--snapshot-dir", &snap_str],
        vec!["restore", "--snapshot-dir", &snap_str],
        vec!["recover"],
    ] {
        let out = run_xf_server_state(home, &env, &op_args);
        assert!(
            !out.status.success(),
            "expected server lock to reject `{op_args:?}`"
        );
    }
    assert!(!snap_dir.join("manifest.json").exists());
    drop(server_lock);

    // 3. Active uncheckpointed SQLite WAL reader rejects `xf-server state snapshot`.
    {
        let writer = Connection::open(&paths.auth_db).unwrap();
        writer.execute_batch("PRAGMA wal_autocheckpoint=0;").unwrap();
        let reader = Connection::open(&paths.auth_db).unwrap();
        reader.execute_batch("BEGIN TRANSACTION;").unwrap();
        let _: String = reader
            .query_row("SELECT v FROM t LIMIT 1", [], |r| r.get(0))
            .unwrap();
        writer
            .execute("INSERT INTO t VALUES ('wal_pinned')", [])
            .unwrap();

        let out = run_xf_server_state(home, &env, &["snapshot", "--snapshot-dir", &snap_str]);
        assert!(
            !out.status.success(),
            "expected active WAL reader to block `xf-server state snapshot`"
        );
        assert!(!snap_dir.join("manifest.json").exists());
    }

    // Re-seed auth_db back cleanly to only `'auth_v1'` before capturing baseline snapshot.
    {
        let c = Connection::open(&paths.auth_db).unwrap();
        c.execute("DELETE FROM t WHERE v != 'auth_v1'", []).unwrap();
    }

    // 4. Stopped state (confirming closed --check-stopped-addr gets ConnectionRefused and proceeds)
    //    -> `snapshot` and `verify` succeed cleanly; drifted env rejects `verify`.
    let snap_json = parse_stdout_json(&run_xf_server_state(
        home,
        &env,
        &[
            "snapshot",
            "--snapshot-dir",
            &snap_str,
            "--check-stopped-addr",
            &addr_str,
        ],
    ));
    assert_eq!(snap_json["action"], "snapshot");
    assert_eq!(snap_json["status"], "ok");
    assert!(snap_dir.join("manifest.json").is_file());

    let verify_json = parse_stdout_json(&run_xf_server_state(
        home,
        &env,
        &["verify", "--snapshot-dir", &snap_str],
    ));
    assert_eq!(verify_json["action"], "verify");
    assert_eq!(verify_json["status"], "ok");

    let mut drifted_env = env.clone();
    drifted_env.insert(
        "XINFERENCE_AUTH_DB_PATH".to_string(),
        tmp.path()
            .join("drifted_store")
            .join("auth.sqlite")
            .to_string_lossy()
            .into_owned(),
    );
    let drifted_verify =
        run_xf_server_state(home, &drifted_env, &["verify", "--snapshot-dir", &snap_str]);
    assert!(
        !drifted_verify.status.success(),
        "drifted XINFERENCE_AUTH_DB_PATH must fail verify"
    );

    // 5. Advance live state to v2, verify clean no-op `recover`, then simulate mid-Phase 3 journal.
    for (db, tag) in [(&paths.auth_db, "auth_v2"), (&paths.launch_history_db, "lh_v2")] {
        let c = Connection::open(db).unwrap();
        c.execute("UPDATE t SET v = ?1", [tag]).unwrap();
    }
    fs::write(&paths.jwt_secret_file, b"jwt_v2").unwrap();

    let noop_rec = parse_stdout_json(&run_xf_server_state(home, &env, &["recover"]));
    assert_eq!(noop_rec["action"], "recover");
    assert_eq!(noop_rec["recovered"], false);

    // Build a genuine v2 interrupted `Swapping` journal aligned with `manifest.json`,
    // parking live `jwt_secret_file` into `.xf-orig-*` and placing `jwt_v1` at live path.
    let manifest: Value =
        serde_json::from_slice(&fs::read(snap_dir.join("manifest.json")).unwrap()).unwrap();
    let nonce = "cli-ops-crash-1";
    let mut j_entries = Vec::new();
    for (idx, m_entry) in manifest["entries"].as_array().unwrap().iter().enumerate() {
        let key = m_entry["key"].as_str().unwrap();
        let orig = PathBuf::from(m_entry["original_path"].as_str().unwrap());
        let state_kind = m_entry["state_kind"].as_str().unwrap();
        let existed_in_snapshot = m_entry["existed"].as_bool().unwrap();
        let backup = sibling_temp(&orig, &format!("xf-orig-{idx}"), nonce);
        let stage = if existed_in_snapshot {
            Some(sibling_temp(&orig, &format!("xf-stage-{idx}"), nonce))
        } else {
            None
        };
        let sidecars = if state_kind == "sqlite_db" {
            ["-wal", "-shm", "-journal"]
                .iter()
                .enumerate()
                .map(|(s_idx, suf)| {
                    let sc_orig = PathBuf::from(format!("{}{}", orig.display(), suf));
                    let sc_parked =
                        sibling_temp(&sc_orig, &format!("xf-orig-sc-{idx}-{s_idx}"), nonce);
                    serde_json::json!({
                        "original_path": sc_orig,
                        "parked_path": sc_parked,
                    })
                })
                .collect::<Vec<_>>()
        } else {
            Vec::new()
        };
        if key == "jwt_secret_file" {
            fs::rename(&orig, &backup).unwrap();
            fs::write(&orig, b"jwt_v1").unwrap();
        }
        j_entries.push(serde_json::json!({
            "key": key,
            "live_path": orig,
            "stage_path": stage,
            "backup_path": backup,
            "existed_live_before": true,
            "existed_in_snapshot": existed_in_snapshot,
            "state_kind": state_kind,
            "sidecars": sidecars,
        }));
    }
    let jpath = home.join(".xf-restore-journal.json");
    fs::write(
        &jpath,
        serde_json::to_vec_pretty(&serde_json::json!({
            "version": 2,
            "nonce": nonce,
            "xinference_home": home,
            "phase": "swapping",
            "entries": j_entries,
        }))
        .unwrap(),
    )
    .unwrap();

    // Drifted config must reject `xf-server state recover` without mutating journal or `jwt_secret_file`.
    let drifted_rec = run_xf_server_state(home, &drifted_env, &["recover"]);
    assert!(
        !drifted_rec.status.success(),
        "drifted XINFERENCE_AUTH_DB_PATH must fail recover"
    );
    assert!(jpath.is_file());
    assert_eq!(fs::read(&paths.jwt_secret_file).unwrap(), b"jwt_v1");

    // Matching config completes crash recovery cleanly back to v2.
    let rec_json = parse_stdout_json(&run_xf_server_state(home, &env, &["recover"]));
    assert_eq!(rec_json["action"], "recover");
    assert_eq!(rec_json["status"], "ok");
    assert_eq!(rec_json["recovered"], true);
    assert!(!jpath.exists());
    assert_eq!(fs::read(&paths.jwt_secret_file).unwrap(), b"jwt_v2");

    // Lock `.xf-restore.lock` externally -> CLI restore must reject immediately before touching files.
    let restore_lock = ExclusiveFileLock::try_acquire(&restore_lock_path(&paths)).unwrap();
    let locked_restore = run_xf_server_state(
        home,
        &env,
        &["restore", "--snapshot-dir", &snap_str],
    );
    assert!(!locked_restore.status.success());
    assert_eq!(fs::read(&paths.jwt_secret_file).unwrap(), b"jwt_v2");
    drop(restore_lock);

    // 6. Full end-to-end `xf-server state restore` brings live state back to v1 with 0 temp leftovers.
    let restore_json = parse_stdout_json(&run_xf_server_state(
        home,
        &env,
        &["restore", "--snapshot-dir", &snap_str],
    ));
    assert_eq!(restore_json["action"], "restore");
    assert_eq!(restore_json["status"], "ok");
    assert_eq!(fs::read(&paths.jwt_secret_file).unwrap(), b"jwt_v1");

    let auth_val: String = Connection::open(&paths.auth_db)
        .unwrap()
        .query_row("SELECT v FROM t", [], |r| r.get(0))
        .unwrap();
    let lh_val: String = Connection::open(&paths.launch_history_db)
        .unwrap()
        .query_row("SELECT v FROM t", [], |r| r.get(0))
        .unwrap();
    assert_eq!(auth_val, "auth_v1");
    assert_eq!(lh_val, "lh_v1");
    assert_no_leftover_temp_files(tmp.path());
}
