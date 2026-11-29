use std::collections::HashMap;
use std::fs;
use std::io::ErrorKind;
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::time::{Duration, Instant};

use rusqlite::Connection;
use serde_json::Value;
use tempfile::tempdir;
use xf_config::{ResolvedStatePaths, ISOLATED_STATE_ENV_VARS};
use xf_store::{restore_lock_path, ExclusiveFileLock};

struct ChildKillGuard(Option<Child>);

impl ChildKillGuard {
    fn new(child: Child) -> Self {
        Self(Some(child))
    }

    fn kill_and_wait(&mut self) {
        if let Some(mut c) = self.0.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

impl Drop for ChildKillGuard {
    fn drop(&mut self) {
        self.kill_and_wait();
    }
}

fn python_executable() -> PathBuf {
    let repo_venv = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../audit/.v420-venv/Scripts/python.exe");
    if repo_venv.is_file() {
        repo_venv
    } else {
        PathBuf::from("python")
    }
}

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

fn build_xf_server_command(home: &Path, env: &HashMap<String, String>) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_xf-server"));
    for var in ISOLATED_STATE_ENV_VARS {
        cmd.env_remove(var);
    }
    cmd.env("XINFERENCE_HOME", home);
    for (k, v) in env {
        cmd.env(k, v);
    }
    cmd
}

fn run_xf_server_state(home: &Path, env: &HashMap<String, String>, args: &[&str]) -> Output {
    build_xf_server_command(home, env)
        .arg("state")
        .args(args)
        .output()
        .unwrap()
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

fn closed_loopback_addr() -> String {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.local_addr().unwrap().to_string()
}

fn wait_for_ready_file(path: &Path) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while !path.is_file() {
        assert!(
            Instant::now() < deadline,
            "timed out waiting for readiness marker {}",
            path.display()
        );
        std::thread::sleep(Duration::from_millis(20));
    }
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

fn write_interrupted_swapping_journal(
    home: &Path,
    snap_dir: &Path,
    nonce: &str,
    park_only_keys: &[&str],
    park_and_replace: &[(&str, &[u8])],
) -> PathBuf {
    let manifest: Value =
        serde_json::from_slice(&fs::read(snap_dir.join("manifest.json")).unwrap()).unwrap();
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

        let existed_live_before = orig.exists();
        if park_only_keys.contains(&key) {
            fs::rename(&orig, &backup).unwrap();
        } else if let Some((_, repl)) = park_and_replace.iter().find(|(k, _)| *k == key) {
            fs::rename(&orig, &backup).unwrap();
            fs::write(&orig, repl).unwrap();
        }

        j_entries.push(serde_json::json!({
            "key": key,
            "live_path": orig,
            "stage_path": stage,
            "backup_path": backup,
            "existed_live_before": existed_live_before,
            "existed_in_snapshot": existed_in_snapshot,
            "state_kind": state_kind,
            "sidecars": sidecars,
        }));
    }

    let jpath = home.join(".xf-restore-journal.json");
    fs::write(
        &jpath,
        serde_json::to_vec_pretty(&serde_json::json!({
            "version": manifest["version"],
            "nonce": nonce,
            "xinference_home": home,
            "phase": "swapping",
            "entries": j_entries,
        }))
        .unwrap(),
    )
    .unwrap();
    jpath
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

    // 0. Omitting mandatory `--check-stopped-addr` is rejected at CLI parse stage (zero disk mutation).
    for op_args in [
        vec!["snapshot", "--snapshot-dir", &snap_str],
        vec!["restore", "--snapshot-dir", &snap_str],
        vec!["recover"],
    ] {
        let out = run_xf_server_state(home, &env, &op_args);
        assert!(
            !out.status.success(),
            "missing --check-stopped-addr must be rejected for `{op_args:?}`"
        );
    }
    assert!(!snap_dir.join("manifest.json").exists());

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
        vec!["snapshot", "--snapshot-dir", &snap_str, "--check-stopped-addr", &addr_str],
        vec!["restore", "--snapshot-dir", &snap_str, "--check-stopped-addr", &addr_str],
        vec!["recover", "--check-stopped-addr", &addr_str],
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

        let out = run_xf_server_state(
            home,
            &env,
            &[
                "snapshot",
                "--snapshot-dir",
                &snap_str,
                "--check-stopped-addr",
                &addr_str,
            ],
        );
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

    // 4. Stopped state -> `snapshot` and `verify` succeed cleanly; drifted env rejects `verify`.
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

    let noop_rec = parse_stdout_json(&run_xf_server_state(
        home,
        &env,
        &["recover", "--check-stopped-addr", &addr_str],
    ));
    assert_eq!(noop_rec["action"], "recover");
    assert_eq!(noop_rec["recovered"], false);

    let jpath = write_interrupted_swapping_journal(
        home,
        &snap_dir,
        "cli-ops-crash-1",
        &[],
        &[("jwt_secret_file", b"jwt_v1")],
    );

    // Drifted config must reject `xf-server state recover` without mutating journal or `jwt_secret_file`.
    let drifted_rec = run_xf_server_state(
        home,
        &drifted_env,
        &["recover", "--check-stopped-addr", &addr_str],
    );
    assert!(
        !drifted_rec.status.success(),
        "drifted XINFERENCE_AUTH_DB_PATH must fail recover"
    );
    assert!(jpath.is_file());
    assert_eq!(fs::read(&paths.jwt_secret_file).unwrap(), b"jwt_v1");

    // Matching config completes crash recovery cleanly back to v2.
    let rec_json = parse_stdout_json(&run_xf_server_state(
        home,
        &env,
        &["recover", "--check-stopped-addr", &addr_str],
    ));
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
        &[
            "restore",
            "--snapshot-dir",
            &snap_str,
            "--check-stopped-addr",
            &addr_str,
        ],
    );
    assert!(!locked_restore.status.success());
    assert_eq!(fs::read(&paths.jwt_secret_file).unwrap(), b"jwt_v2");
    drop(restore_lock);

    // 6. Full end-to-end `xf-server state restore` brings live state back to v1 with 0 temp leftovers.
    let restore_json = parse_stdout_json(&run_xf_server_state(
        home,
        &env,
        &[
            "restore",
            "--snapshot-dir",
            &snap_str,
            "--check-stopped-addr",
            &addr_str,
        ],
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

#[test]
fn normal_server_startup_refuses_unfinished_swapping_journal_without_mutating_state() {
    let tmp = tempdir().unwrap();
    let env = isolated_env(tmp.path());
    let paths = resolve_isolated_paths(tmp.path(), &env);

    fs::create_dir_all(paths.auth_db.parent().unwrap()).unwrap();
    fs::create_dir_all(&paths.auth_dir).unwrap();
    for (db, tag) in [(&paths.auth_db, "auth_v1"), (&paths.launch_history_db, "lh_v1")] {
        let c = Connection::open(db).unwrap();
        c.execute_batch(&format!(
            "CREATE TABLE t (v TEXT);
             INSERT INTO t VALUES ('{tag}');"
        ))
        .unwrap();
    }
    fs::write(&paths.jwt_secret_file, b"jwt_v1").unwrap();
    fs::write(&paths.encryption_key_file, b"enc_v1").unwrap();

    let closed_addr = closed_loopback_addr();
    let snap_dir = tmp.path().join("snap");
    let snap_str = snap_dir.to_string_lossy().into_owned();
    parse_stdout_json(&run_xf_server_state(
        &paths.xinference_home,
        &env,
        &[
            "snapshot",
            "--snapshot-dir",
            &snap_str,
            "--check-stopped-addr",
            &closed_addr,
        ],
    ));

    // Advance live state to v2, then simulate an interrupted Swapping journal where
    // `jwt_secret_file` was parked & replaced and `encryption_key_file` was parked (currently absent!).
    for (db, tag) in [(&paths.auth_db, "auth_v2"), (&paths.launch_history_db, "lh_v2")] {
        let c = Connection::open(db).unwrap();
        c.execute("UPDATE t SET v = ?1", [tag]).unwrap();
    }
    fs::write(&paths.jwt_secret_file, b"jwt_v2").unwrap();
    fs::write(&paths.encryption_key_file, b"enc_v2").unwrap();

    let jpath = write_interrupted_swapping_journal(
        &paths.xinference_home,
        &snap_dir,
        "startup-crash-test",
        &["encryption_key_file"],
        &[("jwt_secret_file", b"jwt_v1")],
    );
    assert!(!paths.encryption_key_file.exists());

    let auth_before = fs::read(&paths.auth_db).unwrap();
    let lh_before = fs::read(&paths.launch_history_db).unwrap();
    let jwt_before = fs::read(&paths.jwt_secret_file).unwrap();
    let journal_before = fs::read(&jpath).unwrap();

    let empty_catalog = tmp.path().join("empty_catalog");
    fs::create_dir_all(&empty_catalog).unwrap();
    let server_addr = closed_loopback_addr();
    let port_str = server_addr.split(':').nth(1).unwrap().to_string();

    // Normal startup MUST refuse immediately before listening, creating secrets, or opening DBs!
    let startup_out = build_xf_server_command(&paths.xinference_home, &env)
        .args([
            "--host",
            "127.0.0.1",
            "--port",
            &port_str,
            "--xinference-home",
            &paths.xinference_home.to_string_lossy(),
            "--model-dir",
            &empty_catalog.to_string_lossy(),
        ])
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&startup_out.stderr);
    assert!(
        !startup_out.status.success(),
        "normal startup MUST fail while `.xf-restore-journal.json` exists"
    );
    assert!(
        stderr.contains(".xf-restore-journal.json") && stderr.contains("state recover"),
        "expected actionable journal/state-recover guidance in stderr, got:\n{stderr}"
    );

    // Server never bound port, never recreated `encryption_key_file`, and never touched DBs or journal.
    let probe_err = TcpStream::connect_timeout(
        &server_addr.parse().unwrap(),
        Duration::from_millis(3000),
    )
    .unwrap_err();
    assert_eq!(probe_err.kind(), ErrorKind::ConnectionRefused);
    assert!(!paths.encryption_key_file.exists());
    assert_eq!(fs::read(&paths.auth_db).unwrap(), auth_before);
    assert_eq!(fs::read(&paths.launch_history_db).unwrap(), lh_before);
    assert_eq!(fs::read(&paths.jwt_secret_file).unwrap(), jwt_before);
    assert_eq!(fs::read(&jpath).unwrap(), journal_before);

    // Run `xf-server state recover` -> restores v2 cleanly and removes journal.
    let rec_json = parse_stdout_json(&run_xf_server_state(
        &paths.xinference_home,
        &env,
        &["recover", "--check-stopped-addr", &server_addr],
    ));
    assert_eq!(rec_json["recovered"], true);
    assert!(!jpath.exists());
    assert_eq!(fs::read(&paths.jwt_secret_file).unwrap(), b"jwt_v2");
    assert_eq!(fs::read(&paths.encryption_key_file).unwrap(), b"enc_v2");

    // After recovery succeeds, normal server startup starts cleanly and binds its port!
    let child = build_xf_server_command(&paths.xinference_home, &env)
        .args([
            "--host",
            "127.0.0.1",
            "--port",
            &port_str,
            "--xinference-home",
            &paths.xinference_home.to_string_lossy(),
            "--model-dir",
            &empty_catalog.to_string_lossy(),
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut guard = ChildKillGuard::new(child);

    let deadline = Instant::now() + Duration::from_secs(10);
    let mut connected = false;
    while Instant::now() < deadline {
        if TcpStream::connect_timeout(
            &server_addr.parse().unwrap(),
            Duration::from_millis(200),
        )
        .is_ok()
        {
            connected = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    assert!(
        connected,
        "xf-server did not start listening cleanly after recovery"
    );
    guard.kill_and_wait();
}

#[test]
fn cli_blocks_live_legacy_python_writer_even_when_port_is_closed_and_allows_after_exit() {
    let tmp = tempdir().unwrap();
    let env = isolated_env(tmp.path());
    let paths = resolve_isolated_paths(tmp.path(), &env);

    fs::create_dir_all(paths.auth_db.parent().unwrap()).unwrap();
    fs::create_dir_all(&paths.auth_dir).unwrap();
    for (db, tag) in [(&paths.auth_db, "auth_v1"), (&paths.launch_history_db, "lh_v1")] {
        let c = Connection::open(db).unwrap();
        c.execute_batch(&format!(
            "CREATE TABLE t (v TEXT);
             INSERT INTO t VALUES ('{tag}');"
        ))
        .unwrap();
    }
    fs::write(&paths.jwt_secret_file, b"jwt_v1").unwrap();

    let closed_addr = closed_loopback_addr();
    let snap_dir = tmp.path().join("snap_v1");
    let snap_str = snap_dir.to_string_lossy().into_owned();
    parse_stdout_json(&run_xf_server_state(
        &paths.xinference_home,
        &env,
        &[
            "snapshot",
            "--snapshot-dir",
            &snap_str,
            "--check-stopped-addr",
            &closed_addr,
        ],
    ));

    // Mutate live state to v2.
    for (db, tag) in [(&paths.auth_db, "auth_v2"), (&paths.launch_history_db, "lh_v2")] {
        let c = Connection::open(db).unwrap();
        c.execute("UPDATE t SET v = ?1", [tag]).unwrap();
    }
    fs::write(&paths.jwt_secret_file, b"jwt_v2").unwrap();

    let py_exe = python_executable();
    let home = &paths.xinference_home;
    let blocked_snap = tmp.path().join("blocked_snap");
    let blocked_snap_str = blocked_snap.to_string_lossy().into_owned();

    // Subcase A: Idle legacy Python process bound by `XINFERENCE_HOME` env (port closed, no DB handles open).
    let ready_a = tmp.path().join("py_a.ready");
    let mut cmd_a = Command::new(&py_exe);
    for var in ISOLATED_STATE_ENV_VARS {
        cmd_a.env_remove(var);
    }
    let child_a = cmd_a
        .env("XINFERENCE_HOME", home)
        .env("TEST_READY_FILE", &ready_a)
        .args([
            "-c",
            "import os, pathlib, time; pathlib.Path(os.environ['TEST_READY_FILE']).write_text('ok'); time.sleep(30)",
        ])
        .spawn()
        .unwrap();
    let mut guard_a = ChildKillGuard::new(child_a);
    wait_for_ready_file(&ready_a);

    for (args, expected_token) in [
        (
            vec![
                "snapshot",
                "--snapshot-dir",
                &blocked_snap_str,
                "--check-stopped-addr",
                &closed_addr,
            ],
            "active runtime process",
        ),
        (
            vec![
                "restore",
                "--snapshot-dir",
                &snap_str,
                "--check-stopped-addr",
                &closed_addr,
            ],
            "active runtime process",
        ),
    ] {
        let out = run_xf_server_state(home, &env, &args);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            !out.status.success() && stderr.contains(expected_token),
            "Subcase A must reject `{args:?}` due to live legacy env process\nSTDERR:\n{stderr}"
        );
    }
    assert!(!blocked_snap.join("manifest.json").exists());

    // Also test `recover` while Subcase A process is running + journal exists.
    let jpath = write_interrupted_swapping_journal(
        home,
        &snap_dir,
        "legacy-proc-a",
        &[],
        &[("jwt_secret_file", b"jwt_v1")],
    );
    let rec_a = run_xf_server_state(
        home,
        &env,
        &["recover", "--check-stopped-addr", &closed_addr],
    );
    assert!(
        !rec_a.status.success()
            && String::from_utf8_lossy(&rec_a.stderr).contains("active runtime process")
    );
    assert!(jpath.is_file());
    assert_eq!(fs::read(&paths.jwt_secret_file).unwrap(), b"jwt_v1");

    // Kill Subcase A process and recover back to v2 cleanly before Subcase B.
    guard_a.kill_and_wait();
    let rec_after_a = parse_stdout_json(&run_xf_server_state(
        home,
        &env,
        &["recover", "--check-stopped-addr", &closed_addr],
    ));
    assert_eq!(rec_after_a["recovered"], true);
    assert_eq!(fs::read(&paths.jwt_secret_file).unwrap(), b"jwt_v2");

    // Subcase B: Legacy Python process WITHOUT any `XINFERENCE_*` env or path on CLI,
    // holding an open SQLite handle on `auth.sqlite` while port is closed!
    let ready_b = tmp.path().join("py_b.ready");
    let mut cmd_b = Command::new(&py_exe);
    for var in ISOLATED_STATE_ENV_VARS {
        cmd_b.env_remove(var);
    }
    let child_b = cmd_b
        .env("TEST_OPEN_DB", &paths.auth_db)
        .env("TEST_READY_FILE", &ready_b)
        .args([
            "-c",
            "import os, pathlib, sqlite3, time; c = sqlite3.connect(os.environ['TEST_OPEN_DB']); c.execute('BEGIN'); c.execute('SELECT name FROM sqlite_master').fetchall(); pathlib.Path(os.environ['TEST_READY_FILE']).write_text('ok'); time.sleep(30)",
        ])
        .spawn()
        .unwrap();
    let mut guard_b = ChildKillGuard::new(child_b);
    wait_for_ready_file(&ready_b);

    for args in [
        vec![
            "snapshot",
            "--snapshot-dir",
            &blocked_snap_str,
            "--check-stopped-addr",
            &closed_addr,
        ],
        vec![
            "restore",
            "--snapshot-dir",
            &snap_str,
            "--check-stopped-addr",
            &closed_addr,
        ],
    ] {
        let out = run_xf_server_state(home, &env, &args);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            !out.status.success() && stderr.contains("still open by another process"),
            "Subcase B must reject `{args:?}` due to open DB handle\nSTDERR:\n{stderr}"
        );
    }
    assert!(!blocked_snap.join("manifest.json").exists());

    let jpath_b = write_interrupted_swapping_journal(
        home,
        &snap_dir,
        "legacy-proc-b",
        &[],
        &[("jwt_secret_file", b"jwt_v1")],
    );
    let rec_b = run_xf_server_state(
        home,
        &env,
        &["recover", "--check-stopped-addr", &closed_addr],
    );
    assert!(
        !rec_b.status.success()
            && String::from_utf8_lossy(&rec_b.stderr).contains("still open by another process")
    );
    assert!(jpath_b.is_file());
    assert_eq!(fs::read(&paths.jwt_secret_file).unwrap(), b"jwt_v1");

    // Subcase C: Once legacy writer exits, `recover`, `snapshot`, and `restore` all succeed cleanly!
    guard_b.kill_and_wait();

    let rec_ok = parse_stdout_json(&run_xf_server_state(
        home,
        &env,
        &["recover", "--check-stopped-addr", &closed_addr],
    ));
    assert_eq!(rec_ok["recovered"], true);
    assert_eq!(fs::read(&paths.jwt_secret_file).unwrap(), b"jwt_v2");

    let snap2 = tmp.path().join("snap_v2");
    let snap2_str = snap2.to_string_lossy().into_owned();
    let snap2_ok = parse_stdout_json(&run_xf_server_state(
        home,
        &env,
        &[
            "snapshot",
            "--snapshot-dir",
            &snap2_str,
            "--check-stopped-addr",
            &closed_addr,
        ],
    ));
    assert_eq!(snap2_ok["status"], "ok");

    let restore_ok = parse_stdout_json(&run_xf_server_state(
        home,
        &env,
        &[
            "restore",
            "--snapshot-dir",
            &snap_str,
            "--check-stopped-addr",
            &closed_addr,
        ],
    ));
    assert_eq!(restore_ok["status"], "ok");
    assert_eq!(fs::read(&paths.jwt_secret_file).unwrap(), b"jwt_v1");
    let auth_val: String = Connection::open(&paths.auth_db)
        .unwrap()
        .query_row("SELECT v FROM t", [], |r| r.get(0))
        .unwrap();
    assert_eq!(auth_val, "auth_v1");
    assert_no_leftover_temp_files(tmp.path());
}
