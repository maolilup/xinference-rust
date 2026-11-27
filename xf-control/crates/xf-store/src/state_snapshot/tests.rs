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
