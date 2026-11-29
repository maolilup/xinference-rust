use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;

use rusqlite::Connection;
use tempfile::tempdir;
use xf_config::ResolvedStatePaths;

use super::{
    capture_state_snapshot, checkpoint_sqlite_file, journal_path, recover_interrupted_restore,
    restore_state_snapshot, restore_state_snapshot_with_hook, Phase3Event, SnapshotError,
};

fn isolated_custom_paths(root: &std::path::Path) -> ResolvedStatePaths {
    let home = root.join("home");
    let custom = root.join("custom_stores");
    let mut env_map = HashMap::new();
    env_map.insert(
        "XINFERENCE_AUTH_DB_PATH".to_string(),
        custom.join("auth_store.sqlite").to_string_lossy().into_owned(),
    );
    env_map.insert(
        "XINFERENCE_LAUNCH_HISTORY_DB_PATH".to_string(),
        custom.join("launch.sqlite3").to_string_lossy().into_owned(),
    );
    env_map.insert(
        "XINFERENCE_DOWNLOAD_TASK_DB_PATH".to_string(),
        custom.join("downloads.sqlite").to_string_lossy().into_owned(),
    );
    env_map.insert(
        "XINFERENCE_MONITOR_CONFIG_DB_PATH".to_string(),
        custom.join("monitor_cfg.sqlite").to_string_lossy().into_owned(),
    );
    env_map.insert(
        "XINFERENCE_SYSTEM_SETTINGS_PATH".to_string(),
        custom.join("settings.json").to_string_lossy().into_owned(),
    );
    let paths = ResolvedStatePaths::resolve_with_lookup(&home, &home, None, None, |k| {
        env_map.get(k).cloned()
    });
    paths.validate_writable_paths_within(root).unwrap();
    paths
}

#[test]
fn restores_m6_state_and_keeps_v2_snapshot_scope_compatible() {
    let tmp = tempdir().unwrap();
    let paths = isolated_custom_paths(tmp.path());
    let baseline_files = [
        paths.custom_model_v2_dir.join("builtin").join("llm").join("llm_models.json"),
        paths.benchmark_dir().join("job.json"),
        paths.worker_relaunch_journal(),
    ];
    for path in &baseline_files {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, b"baseline").unwrap();
    }
    let snap_dir = tmp.path().join("snapshot");
    let manifest = capture_state_snapshot(&paths, &snap_dir).unwrap();
    assert_eq!(manifest.version, super::STATE_VERSION);
    for path in &baseline_files {
        fs::write(path, b"after cutover").unwrap();
    }

    let added_log = paths.benchmark_dir().join("new-job.log");
    fs::write(&added_log, b"added after cutover").unwrap();
    restore_state_snapshot(&snap_dir, &paths).unwrap();
    for path in &baseline_files {
        assert_eq!(fs::read(path).unwrap(), b"baseline");
    }
    assert!(!added_log.exists());

    // A v2 bundle has the exact prior key set. It still covers catalogs via `model`.
    let mut legacy_manifest = manifest;
    legacy_manifest.version = super::LEGACY_STATE_VERSION;
    legacy_manifest.entries.retain(|entry| !matches!(entry.key.as_str(), "benchmark_dir" | "worker_relaunch_journal"));
    fs::write(snap_dir.join("manifest.json"), serde_json::to_vec(&legacy_manifest).unwrap()).unwrap();
    for path in &baseline_files {
        fs::write(path, b"latest").unwrap();
    }
    restore_state_snapshot(&snap_dir, &paths).unwrap();
    assert_eq!(fs::read(&baseline_files[0]).unwrap(), b"baseline");
    for path in &baseline_files[1..] {
        assert_eq!(fs::read(path).unwrap(), b"latest");
    }
}

#[test]
fn captures_uncheckpointed_wal_and_non_db_filename_via_online_backup() {
    let tmp = tempdir().unwrap();
    let paths = isolated_custom_paths(tmp.path());
    fs::create_dir_all(paths.auth_db.parent().unwrap()).unwrap();

    // Open WAL DB with autocheckpoint disabled and keep an active reader holding WAL open
    // so `PRAGMA wal_checkpoint(TRUNCATE)` returns busy=1 while committed rows live only in `-wal`.
    let writer = Connection::open(&paths.auth_db).unwrap();
    writer
        .execute_batch(
            "PRAGMA journal_mode=WAL;
             PRAGMA wal_autocheckpoint=0;
             CREATE TABLE items (id INTEGER PRIMARY KEY, val TEXT NOT NULL);
             INSERT INTO items (id, val) VALUES (1, 'initial');",
        )
        .unwrap();

    let reader = Connection::open(&paths.auth_db).unwrap();
    reader.execute_batch("BEGIN TRANSACTION;").unwrap();
    let initial: String = reader
        .query_row("SELECT val FROM items WHERE id = 1", [], |r| r.get(0))
        .unwrap();
    assert_eq!(initial, "initial");

    // Commit a new row while reader holds a read snapshot on page 1 -> row 2 lives strictly in `-wal`
    writer
        .execute("INSERT INTO items (id, val) VALUES (2, 'wal_only_committed')", [])
        .unwrap();
    let wal_path = PathBuf::from(format!("{}-wal", paths.auth_db.display()));
    assert!(wal_path.is_file() && fs::metadata(&wal_path).unwrap().len() > 0);

    // `checkpoint_sqlite_file` MUST report busy rather than silently succeeding!
    let cp_err = checkpoint_sqlite_file(&paths.auth_db).unwrap_err();
    assert!(
        matches!(cp_err, SnapshotError::SqliteCheckpointBusy { busy: 1, .. }),
        "expected SqliteCheckpointBusy, got {cp_err:?}"
    );

    // `capture_state_snapshot` uses SQLite Online Backup API & typed StatePathKind::SqliteDb,
    // so it captures BOTH rows even for `.sqlite` filename while WAL is uncheckpointed.
    let snap_dir = tmp.path().join("snap");
    let manifest = capture_state_snapshot(&paths, &snap_dir).unwrap();
    let auth_entry = manifest
        .entries
        .iter()
        .find(|e| e.key == "auth_db")
        .unwrap();
    assert!(auth_entry.existed);

    // Drop locks, mutate live DB, then restore and confirm row 2 survived and row 3 was reverted.
    drop(reader);
    writer
        .execute("INSERT INTO items (id, val) VALUES (3, 'post_cutover')", [])
        .unwrap();
    drop(writer);

    restore_state_snapshot(&snap_dir, &paths).unwrap();
    let restored = Connection::open(&paths.auth_db).unwrap();
    let vals: Vec<String> = restored
        .prepare("SELECT val FROM items ORDER BY id")
        .unwrap()
        .query_map([], |r| r.get(0))
        .unwrap()
        .map(|r| r.unwrap())
        .collect();
    assert_eq!(vals, vec!["initial", "wal_only_committed"]);
}

#[test]
fn restore_rejects_missing_or_corrupted_bundle_and_path_mismatch_without_mutating_live() {
    let tmp = tempdir().unwrap();
    let paths = isolated_custom_paths(tmp.path());
    fs::create_dir_all(paths.system_settings_file.parent().unwrap()).unwrap();
    fs::write(&paths.system_settings_file, b"baseline-settings").unwrap();

    let snap_dir = tmp.path().join("snap");
    let manifest = capture_state_snapshot(&paths, &snap_dir).unwrap();

    // Update live file after snapshot
    fs::write(&paths.system_settings_file, b"live-newer-settings").unwrap();

    // 1. Target path mismatch -> fails without touching live file
    let other_tmp = tempdir().unwrap();
    let other_paths = isolated_custom_paths(other_tmp.path());
    let mismatch_err = restore_state_snapshot(&snap_dir, &other_paths).unwrap_err();
    assert!(matches!(mismatch_err, SnapshotError::TargetPathMismatch(_)));
    assert_eq!(
        fs::read(&paths.system_settings_file).unwrap(),
        b"live-newer-settings"
    );

    // 2. Corrupt a snapshot file -> fails integrity check without touching live file
    let ss_entry = manifest
        .entries
        .iter()
        .find(|e| e.key == "system_settings_file")
        .unwrap();
    let snap_item = snap_dir.join("items").join(&ss_entry.id);
    fs::write(&snap_item, b"corrupted-payload").unwrap();
    let corrupt_err = restore_state_snapshot(&snap_dir, &paths).unwrap_err();
    assert!(matches!(corrupt_err, SnapshotError::IntegrityCheckFailed(_)));
    assert_eq!(
        fs::read(&paths.system_settings_file).unwrap(),
        b"live-newer-settings"
    );

    // 3. Delete snapshot file (missing item) -> fails integrity check without touching live file
    fs::remove_file(&snap_item).unwrap();
    let missing_err = restore_state_snapshot(&snap_dir, &paths).unwrap_err();
    assert!(matches!(missing_err, SnapshotError::IntegrityCheckFailed(_)));
    assert_eq!(
        fs::read(&paths.system_settings_file).unwrap(),
        b"live-newer-settings"
    );
}

#[cfg(windows)]
#[test]
fn restore_rolls_back_prior_items_when_later_target_or_sidecar_is_locked() {
    use std::os::windows::fs::OpenOptionsExt;

    let tmp = tempdir().unwrap();
    let paths = isolated_custom_paths(tmp.path());
    fs::create_dir_all(paths.auth_db.parent().unwrap()).unwrap();
    fs::create_dir_all(paths.auth_dir.clone()).unwrap();

    // Seed auth_db (item 0) and launch_history_db (item 3)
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

    let snap_dir = tmp.path().join("snap");
    capture_state_snapshot(&paths, &snap_dir).unwrap();

    // Advance live state to v2
    for (db, tag) in [(&paths.auth_db, "auth_v2"), (&paths.launch_history_db, "lh_v2")] {
        let c = Connection::open(db).unwrap();
        c.execute("UPDATE t SET v = ?1", [tag]).unwrap();
    }
    fs::write(&paths.jwt_secret_file, b"jwt_v2").unwrap();

    // Hold an exclusive lock (share_mode = 0) on `launch_history_db`'s `-wal` sidecar (or main file)
    // so Phase 3 fails midway AFTER `auth_db` and `jwt_secret_file` were already swapped!
    let lh_wal = PathBuf::from(format!("{}-wal", paths.launch_history_db.display()));
    if !lh_wal.exists() {
        fs::write(&lh_wal, b"dummy-wal").unwrap();
    }
    let _lock_guard = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .share_mode(0)
        .open(&lh_wal)
        .unwrap();

    let err = restore_state_snapshot(&snap_dir, &paths).unwrap_err();
    assert!(
        matches!(err, SnapshotError::Io { .. }),
        "expected Io error on locked sidecar, got {err:?}"
    );
    drop(_lock_guard);

    // Earlier items (`auth_db` and `jwt_secret_file`) MUST have been rolled back cleanly to v2!
    assert_eq!(fs::read(&paths.jwt_secret_file).unwrap(), b"jwt_v2");
    {
        let auth_conn = Connection::open(&paths.auth_db).unwrap();
        let auth_val: String = auth_conn
            .query_row("SELECT v FROM t", [], |r| r.get(0))
            .unwrap();
        assert_eq!(auth_val, "auth_v2");
    }

    // Once all locks are released, re-running restore MUST succeed cleanly and reach v1!
    restore_state_snapshot(&snap_dir, &paths).unwrap();
    assert_eq!(fs::read(&paths.jwt_secret_file).unwrap(), b"jwt_v1");
    let auth_conn2 = Connection::open(&paths.auth_db).unwrap();
    let auth_val2: String = auth_conn2
        .query_row("SELECT v FROM t", [], |r| r.get(0))
        .unwrap();
    assert_eq!(auth_val2, "auth_v1");
}

#[cfg(windows)]
#[test]
fn current_item_double_failure_reports_both_move_and_sidecar_rollback_errors() {
    use std::os::windows::fs::OpenOptionsExt;

    let tmp = tempdir().unwrap();
    let paths = isolated_custom_paths(tmp.path());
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

    let snap_dir = tmp.path().join("snap");
    capture_state_snapshot(&paths, &snap_dir).unwrap();

    // Advance live state to v2 and ensure both `-wal` and `-shm` exist on `launch_history_db`.
    for (db, tag) in [(&paths.auth_db, "auth_v2"), (&paths.launch_history_db, "lh_v2")] {
        let c = Connection::open(db).unwrap();
        c.execute("UPDATE t SET v = ?1", [tag]).unwrap();
    }
    fs::write(&paths.jwt_secret_file, b"jwt_v2").unwrap();
    let lh_wal = PathBuf::from(format!("{}-wal", paths.launch_history_db.display()));
    let lh_shm = PathBuf::from(format!("{}-shm", paths.launch_history_db.display()));
    fs::write(&lh_wal, b"v2-wal-bytes").unwrap();
    fs::write(&lh_shm, b"v2-shm-bytes").unwrap();

    // Inject a double failure on the current item (`launch_history_db`):
    // 1. After `-wal` moves to `parked`, lock `-shm` so the next sidecar move fails (`cause`).
    // 2. Simultaneously lock `parked` (`share_mode(0)`) so rolling back `-wal` ALSO fails (`rollback_error`).
    let mut guards: Vec<fs::File> = Vec::new();
    let err = restore_state_snapshot_with_hook(&snap_dir, &paths, |ev| {
        if let Phase3Event::AfterSidecarMoved { key, sidecar, parked } = ev {
            if *key == "launch_history_db" && sidecar.to_string_lossy().ends_with("-wal") {
                let shm_lock = fs::OpenOptions::new()
                    .read(true)
                    .write(true)
                    .share_mode(0)
                    .open(&lh_shm)
                    .unwrap();
                let parked_lock = fs::OpenOptions::new()
                    .read(true)
                    .write(true)
                    .share_mode(0)
                    .open(parked)
                    .unwrap();
                guards.push(shm_lock);
                guards.push(parked_lock);
            }
        }
    })
    .unwrap_err();

    match &err {
        SnapshotError::RollbackFailed { cause, rollback_error } => {
            assert!(
                cause.contains("-shm"),
                "expected primary failure on -shm, got cause={cause}"
            );
            assert!(
                rollback_error.contains("-wal"),
                "expected rollback_error to retain -wal restore failure (not swallowed), got rollback_error={rollback_error}"
            );
        }
        other => panic!("expected SnapshotError::RollbackFailed, got {other:?}"),
    }

    // Prior entries (`auth_db`, `jwt_secret_file`) were still rolled back cleanly to v2,
    // and `.xf-restore-journal.json` remains on disk until the lock is cleared.
    assert!(journal_path(&paths).is_file());
    assert_eq!(fs::read(&paths.jwt_secret_file).unwrap(), b"jwt_v2");
    {
        let auth_conn = Connection::open(&paths.auth_db).unwrap();
        let auth_val: String = auth_conn
            .query_row("SELECT v FROM t", [], |r| r.get(0))
            .unwrap();
        assert_eq!(auth_val, "auth_v2");
    }

    // Release locks and complete recovery via journal.
    drop(guards);
    assert!(recover_interrupted_restore(&paths).unwrap());
    assert!(!journal_path(&paths).exists());
    assert_eq!(fs::read(&lh_wal).unwrap(), b"v2-wal-bytes");
    assert_eq!(fs::read(&lh_shm).unwrap(), b"v2-shm-bytes");
    assert!(!recover_interrupted_restore(&paths).unwrap());

    // Now full restore completes cleanly to v1.
    restore_state_snapshot(&snap_dir, &paths).unwrap();
    assert_eq!(fs::read(&paths.jwt_secret_file).unwrap(), b"jwt_v1");
    assert!(!lh_wal.exists() && !lh_shm.exists());
}

#[test]
fn crash_helper_mid_restore() {
    let Some(root) = std::env::var_os("XF_SNAPSHOT_CRASH_ROOT_DIR") else {
        return;
    };
    let snap = std::env::var_os("XF_SNAPSHOT_CRASH_SNAP_DIR")
        .expect("XF_SNAPSHOT_CRASH_SNAP_DIR must be set with crash root");
    let paths = isolated_custom_paths(&PathBuf::from(root));
    restore_state_snapshot_with_hook(&PathBuf::from(snap), &paths, |ev| {
        if let Phase3Event::AfterSidecarMoved { key, sidecar, .. } = ev {
            if *key == "launch_history_db" && sidecar.to_string_lossy().ends_with("-wal") {
                std::process::exit(99);
            }
        }
    })
    .expect("crash_helper_mid_restore restore failed unexpectedly");
    panic!("crash_helper_mid_restore reached end without triggering exit(99)");
}

fn assert_no_leftover_temp_files(dir: &std::path::Path) {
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
fn process_crash_mid_restore_recovers_to_original_and_allows_clean_retry() {
    let tmp = tempdir().unwrap();
    let paths = isolated_custom_paths(tmp.path());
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

    let snap_dir = tmp.path().join("snap");
    capture_state_snapshot(&paths, &snap_dir).unwrap();

    // Advance live state to v2, deleting `encryption_key_file` so we test both
    // `existed_live_before = true` and `existed_live_before = false` crash recovery!
    for (db, tag) in [(&paths.auth_db, "auth_v2"), (&paths.launch_history_db, "lh_v2")] {
        let c = Connection::open(db).unwrap();
        c.execute("UPDATE t SET v = ?1", [tag]).unwrap();
    }
    fs::write(&paths.jwt_secret_file, b"jwt_v2").unwrap();
    fs::remove_file(&paths.encryption_key_file).unwrap();
    let lh_wal = PathBuf::from(format!("{}-wal", paths.launch_history_db.display()));
    fs::write(&lh_wal, b"live-v2-wal-marker").unwrap();

    // Scenario A: Real child process crashes mid-Phase 3 (`exit(99)`), then explicit
    // `recover_interrupted_restore` rolls everything cleanly back to pre-restore v2.
    let status = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "state_snapshot::tests::crash_helper_mid_restore"])
        .env("XF_SNAPSHOT_CRASH_ROOT_DIR", tmp.path())
        .env("XF_SNAPSHOT_CRASH_SNAP_DIR", &snap_dir)
        .status()
        .unwrap();
    assert_eq!(status.code(), Some(99), "expected abrupt child exit(99)");

    // Live disk is genuinely half-swapped before recovery!
    assert!(journal_path(&paths).is_file());
    assert_eq!(fs::read(&paths.jwt_secret_file).unwrap(), b"jwt_v1");
    assert_eq!(fs::read(&paths.encryption_key_file).unwrap(), b"enc_v1");
    assert!(!lh_wal.exists());

    assert!(recover_interrupted_restore(&paths).unwrap());
    assert!(!journal_path(&paths).exists());
    assert_eq!(fs::read(&paths.jwt_secret_file).unwrap(), b"jwt_v2");
    assert!(!paths.encryption_key_file.exists());
    assert_eq!(fs::read(&lh_wal).unwrap(), b"live-v2-wal-marker");
    {
        let auth_val: String = Connection::open(&paths.auth_db)
            .unwrap()
            .query_row("SELECT v FROM t", [], |r| r.get(0))
            .unwrap();
        let lh_val: String = Connection::open(&paths.launch_history_db)
            .unwrap()
            .query_row("SELECT v FROM t", [], |r| r.get(0))
            .unwrap();
        assert_eq!(auth_val, "auth_v2");
        assert_eq!(lh_val, "lh_v2");
    }
    assert_no_leftover_temp_files(tmp.path());

    // Scenario B: Recreate `-wal` marker on the live v2 state (opening SQLite above in default
    // journal mode deletes invalid `-wal` files on close), crash mid-Phase 3 a second time,
    // then call `restore_state_snapshot` directly (must auto-recover prior crash in Phase 0
    // and complete restore to v1 cleanly).
    fs::write(&lh_wal, b"live-v2-wal-marker-2").unwrap();
    let status2 = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "state_snapshot::tests::crash_helper_mid_restore"])
        .env("XF_SNAPSHOT_CRASH_ROOT_DIR", tmp.path())
        .env("XF_SNAPSHOT_CRASH_SNAP_DIR", &snap_dir)
        .status()
        .unwrap();
    assert_eq!(status2.code(), Some(99), "expected abrupt child exit(99)");
    assert!(journal_path(&paths).is_file());

    restore_state_snapshot(&snap_dir, &paths).unwrap();
    assert_eq!(fs::read(&paths.jwt_secret_file).unwrap(), b"jwt_v1");
    assert_eq!(fs::read(&paths.encryption_key_file).unwrap(), b"enc_v1");
    assert!(!lh_wal.exists());
    {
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
    }
    assert_no_leftover_temp_files(tmp.path());
}

fn isolated_custom_paths_with_auth_override(
    root: &std::path::Path,
    auth_db_override: &std::path::Path,
) -> ResolvedStatePaths {
    let home = root.join("home");
    let custom = root.join("custom_stores");
    let mut env_map = HashMap::new();
    env_map.insert(
        "XINFERENCE_AUTH_DB_PATH".to_string(),
        auth_db_override.to_string_lossy().into_owned(),
    );
    env_map.insert(
        "XINFERENCE_LAUNCH_HISTORY_DB_PATH".to_string(),
        custom.join("launch.sqlite3").to_string_lossy().into_owned(),
    );
    env_map.insert(
        "XINFERENCE_DOWNLOAD_TASK_DB_PATH".to_string(),
        custom.join("downloads.sqlite").to_string_lossy().into_owned(),
    );
    env_map.insert(
        "XINFERENCE_MONITOR_CONFIG_DB_PATH".to_string(),
        custom.join("monitor_cfg.sqlite").to_string_lossy().into_owned(),
    );
    env_map.insert(
        "XINFERENCE_SYSTEM_SETTINGS_PATH".to_string(),
        custom.join("settings.json").to_string_lossy().into_owned(),
    );
    let paths = ResolvedStatePaths::resolve_with_lookup(&home, &home, None, None, |k| {
        env_map.get(k).cloned()
    });
    paths.validate_writable_paths_within(root).unwrap();
    paths
}

#[test]
fn recover_and_restore_reject_config_drift_and_tampered_journal_without_mutating_files() {
    let tmp = tempdir().unwrap();
    let paths_a = isolated_custom_paths(tmp.path());
    fs::create_dir_all(paths_a.auth_db.parent().unwrap()).unwrap();
    fs::create_dir_all(&paths_a.auth_dir).unwrap();

    for (db, tag) in [(&paths_a.auth_db, "auth_v1"), (&paths_a.launch_history_db, "lh_v1")] {
        let c = Connection::open(db).unwrap();
        c.execute_batch(&format!(
            "CREATE TABLE t (v TEXT);
             INSERT INTO t VALUES ('{tag}');"
        ))
        .unwrap();
    }
    fs::write(&paths_a.jwt_secret_file, b"jwt_v1").unwrap();

    let snap_dir = tmp.path().join("snap");
    capture_state_snapshot(&paths_a, &snap_dir).unwrap();

    for (db, tag) in [(&paths_a.auth_db, "auth_v2"), (&paths_a.launch_history_db, "lh_v2")] {
        let c = Connection::open(db).unwrap();
        c.execute("UPDATE t SET v = ?1", [tag]).unwrap();
    }
    fs::write(&paths_a.jwt_secret_file, b"jwt_v2").unwrap();
    let lh_wal = PathBuf::from(format!("{}-wal", paths_a.launch_history_db.display()));
    fs::write(&lh_wal, b"live-v2-wal").unwrap();

    // Crash a child mid-Phase 3 to produce a genuine interrupted Swapping journal on disk.
    let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
    for var in xf_config::ISOLATED_STATE_ENV_VARS {
        cmd.env_remove(var);
    }
    let status = cmd
        .args(["--exact", "state_snapshot::tests::crash_helper_mid_restore"])
        .env("XF_SNAPSHOT_CRASH_ROOT_DIR", tmp.path())
        .env("XF_SNAPSHOT_CRASH_SNAP_DIR", &snap_dir)
        .status()
        .unwrap();
    assert_eq!(status.code(), Some(99));

    let jpath = journal_path(&paths_a);
    let journal_before = fs::read(&jpath).unwrap();
    let auth_a_before = fs::read(&paths_a.auth_db).unwrap();
    let jwt_before = fs::read(&paths_a.jwt_secret_file).unwrap();

    // Same XINFERENCE_HOME, but drifted XINFERENCE_AUTH_DB_PATH with its own live file!
    let drifted_auth_db = tmp.path().join("custom_stores_b").join("auth_store.sqlite");
    fs::create_dir_all(drifted_auth_db.parent().unwrap()).unwrap();
    fs::write(&drifted_auth_db, b"DRIFTED_INSTANCE_AUTH_DB").unwrap();
    let paths_b = isolated_custom_paths_with_auth_override(tmp.path(), &drifted_auth_db);
    assert_eq!(paths_a.xinference_home, paths_b.xinference_home);

    let err_rec = recover_interrupted_restore(&paths_b).unwrap_err();
    assert!(
        matches!(err_rec, SnapshotError::TargetPathMismatch(_)),
        "expected TargetPathMismatch on recover, got {err_rec:?}"
    );
    let err_res = restore_state_snapshot(&snap_dir, &paths_b).unwrap_err();
    assert!(
        matches!(err_res, SnapshotError::TargetPathMismatch(_)),
        "expected TargetPathMismatch on restore, got {err_res:?}"
    );

    // Neither old files, drifted DB, nor the journal was touched!
    assert_eq!(fs::read(&jpath).unwrap(), journal_before);
    assert_eq!(fs::read(&paths_a.auth_db).unwrap(), auth_a_before);
    assert_eq!(fs::read(&paths_a.jwt_secret_file).unwrap(), jwt_before);
    assert_eq!(fs::read(&drifted_auth_db).unwrap(), b"DRIFTED_INSTANCE_AUTH_DB");

    // Case B: Tamper `backup_path` inside the journal while keeping `live_path` valid -> reject cleanly!
    let sentinel = tmp.path().join("unrelated_sentinel.txt");
    fs::write(&sentinel, b"SENTINEL_MUST_NOT_CHANGE").unwrap();
    let mut jval: serde_json::Value = serde_json::from_slice(&journal_before).unwrap();
    jval["entries"][0]["backup_path"] =
        serde_json::Value::String(sentinel.to_string_lossy().into_owned());
    fs::write(&jpath, serde_json::to_vec_pretty(&jval).unwrap()).unwrap();

    let err_tamper = recover_interrupted_restore(&paths_a).unwrap_err();
    assert!(
        matches!(err_tamper, SnapshotError::TargetPathMismatch(_)),
        "expected TargetPathMismatch on tampered backup_path, got {err_tamper:?}"
    );
    assert_eq!(fs::read(&sentinel).unwrap(), b"SENTINEL_MUST_NOT_CHANGE");

    // Restore original journal bytes so cleanup / final recovery can still complete cleanly.
    fs::write(&jpath, &journal_before).unwrap();
    assert!(recover_interrupted_restore(&paths_a).unwrap());
    assert_eq!(fs::read(&paths_a.jwt_secret_file).unwrap(), b"jwt_v2");
    assert_eq!(fs::read(&lh_wal).unwrap(), b"live-v2-wal");
}

#[test]
fn lock_holder_helper_mid_restore() {
    let Some(root) = std::env::var_os("XF_SNAPSHOT_LOCK_HOLDER_ROOT") else {
        return;
    };
    let snap = std::env::var_os("XF_SNAPSHOT_LOCK_HOLDER_SNAP").unwrap();
    let ready_file = PathBuf::from(std::env::var_os("XF_SNAPSHOT_LOCK_READY_FILE").unwrap());
    let release_file = PathBuf::from(std::env::var_os("XF_SNAPSHOT_LOCK_RELEASE_FILE").unwrap());

    let paths = isolated_custom_paths(&PathBuf::from(root));
    let _ = restore_state_snapshot_with_hook(&PathBuf::from(snap), &paths, |ev| {
        if let Phase3Event::AfterSidecarMoved { key, sidecar, .. } = ev {
            if *key == "launch_history_db" && sidecar.to_string_lossy().ends_with("-wal") {
                fs::write(&ready_file, b"ready").unwrap();
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
                while !release_file.exists() && std::time::Instant::now() < deadline {
                    std::thread::sleep(std::time::Duration::from_millis(20));
                }
                std::process::exit(99);
            }
        }
    });
    panic!("lock_holder_helper_mid_restore returned unexpectedly without exit(99)");
}

#[test]
fn dual_process_restore_lock_rejects_concurrent_caller_and_allows_takeover_after_exit() {
    let tmp = tempdir().unwrap();
    let paths = isolated_custom_paths(tmp.path());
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

    let snap_dir = tmp.path().join("snap");
    capture_state_snapshot(&paths, &snap_dir).unwrap();

    for (db, tag) in [(&paths.auth_db, "auth_v2"), (&paths.launch_history_db, "lh_v2")] {
        let c = Connection::open(db).unwrap();
        c.execute("UPDATE t SET v = ?1", [tag]).unwrap();
    }
    fs::write(&paths.jwt_secret_file, b"jwt_v2").unwrap();
    let lh_wal = PathBuf::from(format!("{}-wal", paths.launch_history_db.display()));
    fs::write(&lh_wal, b"v2-wal").unwrap();

    let ready_file = tmp.path().join("child.ready");
    let release_file = tmp.path().join("child.release");
    let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
    for var in xf_config::ISOLATED_STATE_ENV_VARS {
        cmd.env_remove(var);
    }
    let mut child = cmd
        .args(["--exact", "state_snapshot::tests::lock_holder_helper_mid_restore"])
        .env("XF_SNAPSHOT_LOCK_HOLDER_ROOT", tmp.path())
        .env("XF_SNAPSHOT_LOCK_HOLDER_SNAP", &snap_dir)
        .env("XF_SNAPSHOT_LOCK_READY_FILE", &ready_file)
        .env("XF_SNAPSHOT_LOCK_RELEASE_FILE", &release_file)
        .spawn()
        .unwrap();

    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while !ready_file.exists() {
        assert!(
            std::time::Instant::now() < deadline,
            "timed out waiting for lock holder child to reach Phase 3"
        );
        std::thread::sleep(std::time::Duration::from_millis(20));
    }

    // While child holds `.xf-restore.lock`, parent cannot recover, restore, or capture!
    let jpath = journal_path(&paths);
    let journal_before = fs::read(&jpath).unwrap();

    let rec_err = recover_interrupted_restore(&paths).unwrap_err();
    assert!(
        matches!(rec_err, SnapshotError::OperationInProgress { .. }),
        "expected OperationInProgress on concurrent recover, got {rec_err:?}"
    );
    let res_err = restore_state_snapshot(&snap_dir, &paths).unwrap_err();
    assert!(
        matches!(res_err, SnapshotError::OperationInProgress { .. }),
        "expected OperationInProgress on concurrent restore, got {res_err:?}"
    );
    let snap_err = capture_state_snapshot(&paths, &tmp.path().join("blocked_snap")).unwrap_err();
    assert!(
        matches!(snap_err, SnapshotError::OperationInProgress { .. }),
        "expected OperationInProgress on concurrent capture, got {snap_err:?}"
    );
    assert_eq!(fs::read(&jpath).unwrap(), journal_before);

    // Signal child to exit abruptly (`exit(99)`); OS releases lock automatically on exit.
    fs::write(&release_file, b"go").unwrap();
    let child_status = child.wait().unwrap();
    assert_eq!(child_status.code(), Some(99));

    // Parent can now take over, undo interrupted journal in Phase 0, and restore cleanly to v1!
    restore_state_snapshot(&snap_dir, &paths).unwrap();
    assert_eq!(fs::read(&paths.jwt_secret_file).unwrap(), b"jwt_v1");
    assert!(!lh_wal.exists());
    assert!(!jpath.exists());
    let auth_val: String = Connection::open(&paths.auth_db)
        .unwrap()
        .query_row("SELECT v FROM t", [], |r| r.get(0))
        .unwrap();
    assert_eq!(auth_val, "auth_v1");
    assert_no_leftover_temp_files(tmp.path());
}

#[cfg(windows)]
#[test]
fn post_commit_cleanup_failure_retains_committed_journal_and_retries_cleanly() {
    use std::os::windows::fs::OpenOptionsExt;

    let tmp = tempdir().unwrap();
    let paths = isolated_custom_paths(tmp.path());
    fs::create_dir_all(paths.auth_db.parent().unwrap()).unwrap();
    fs::create_dir_all(&paths.auth_dir).unwrap();

    let c = Connection::open(&paths.auth_db).unwrap();
    c.execute_batch("CREATE TABLE t (v TEXT); INSERT INTO t VALUES ('auth_v1');")
        .unwrap();
    drop(c);
    fs::write(&paths.jwt_secret_file, b"jwt_v1").unwrap();

    let snap_dir = tmp.path().join("snap");
    capture_state_snapshot(&paths, &snap_dir).unwrap();

    let c2 = Connection::open(&paths.auth_db).unwrap();
    c2.execute("UPDATE t SET v = 'auth_v2'", []).unwrap();
    drop(c2);
    fs::write(&paths.jwt_secret_file, b"jwt_v2").unwrap();

    let mut lock_guard: Option<fs::File> = None;
    let mut locked_backup: Option<PathBuf> = None;

    let err = restore_state_snapshot_with_hook(&snap_dir, &paths, |ev| {
        if let Phase3Event::AfterCommittedJournalWritten { journal_path: jp } = ev {
            let raw: serde_json::Value =
                serde_json::from_slice(&fs::read(jp).unwrap()).unwrap();
            let jwt_entry = raw["entries"]
                .as_array()
                .unwrap()
                .iter()
                .find(|e| e["key"] == "jwt_secret_file")
                .unwrap();
            let bpath = PathBuf::from(jwt_entry["backup_path"].as_str().unwrap());
            let f = fs::OpenOptions::new()
                .read(true)
                .write(true)
                .share_mode(0)
                .open(&bpath)
                .unwrap();
            locked_backup = Some(bpath);
            lock_guard = Some(f);
        }
    })
    .unwrap_err();

    let parked_jwt_backup = locked_backup.expect("hook should have recorded backup_path");
    match err {
        SnapshotError::PostCommitCleanupFailed {
            journal_path: jp,
            pending_paths,
            ..
        } => {
            assert_eq!(jp, journal_path(&paths));
            assert!(
                pending_paths.contains(&parked_jwt_backup),
                "pending_paths={pending_paths:?} should list {parked_jwt_backup:?}"
            );
        }
        other => panic!("expected PostCommitCleanupFailed, got {other:?}"),
    }

    // Live state ALREADY committed to v1, while parked backup and Committed journal are preserved!
    assert_eq!(fs::read(&paths.jwt_secret_file).unwrap(), b"jwt_v1");
    assert!(parked_jwt_backup.exists());
    let jpath = journal_path(&paths);
    assert!(jpath.is_file());
    let jval: serde_json::Value = serde_json::from_slice(&fs::read(&jpath).unwrap()).unwrap();
    assert_eq!(jval["phase"], "committed");

    // Release exclusive lock and retry cleanup cleanly via `recover_interrupted_restore`.
    drop(lock_guard);
    assert!(recover_interrupted_restore(&paths).unwrap());
    assert!(!parked_jwt_backup.exists());
    assert!(!jpath.exists());
    assert_eq!(fs::read(&paths.jwt_secret_file).unwrap(), b"jwt_v1");
    assert_no_leftover_temp_files(tmp.path());
    assert!(!recover_interrupted_restore(&paths).unwrap());
}

#[test]
fn capture_state_snapshot_rejects_when_restore_journal_exists() {
    let tmp = tempdir().unwrap();
    let paths = isolated_custom_paths(tmp.path());
    fs::create_dir_all(&paths.xinference_home).unwrap();
    fs::write(journal_path(&paths), b"{}").unwrap();

    let err = capture_state_snapshot(&paths, &tmp.path().join("blocked_snap")).unwrap_err();
    assert!(
        matches!(err, SnapshotError::IntegrityCheckFailed(_)),
        "expected IntegrityCheckFailed when restore journal exists, got {err:?}"
    );
    assert!(!tmp.path().join("blocked_snap").join("manifest.json").exists());
}
