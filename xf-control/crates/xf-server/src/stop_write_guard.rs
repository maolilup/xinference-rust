use std::collections::HashSet;
use std::fs::OpenOptions;
use std::net::{TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{bail, Context};
use sysinfo::{Pid, ProcessRefreshKind, ProcessesToUpdate, System, UpdateKind};
use xf_config::{normalize_path_for_containment, ResolvedStatePaths, StatePathKind};
use xf_store::{
    checkpoint_sqlite_file, restore_journal_path, restore_lock_path, ExclusiveFileLock,
    SnapshotError,
};

pub const SERVER_LOCK_FILENAME: &str = ".xf-server.lock";
const ENDPOINT_STOP_PROBE_TIMEOUT_MS: u64 = 3000;
const SQLITE_SIDECAR_SUFFIXES: &[&str] = &["-wal", "-shm", "-journal"];
const TARGET_ENV_PATH_KEYS: &[&str] = &[
    "XINFERENCE_HOME",
    "XINFERENCE_AUTH_DB_PATH",
    "XINFERENCE_LAUNCH_HISTORY_DB_PATH",
    "XINFERENCE_DOWNLOAD_TASK_DB_PATH",
    "XINFERENCE_MONITOR_CONFIG_DB_PATH",
    "XINFERENCE_SYSTEM_SETTINGS_PATH",
    "XINFERENCE_MODEL_DIR",
    "XINFERENCE_WRITABLE_CACHE_DIR",
    "XINFERENCE_WRITABLE_VIRTUALENV_DIR",
];

pub fn acquire_server_lock(xinference_home: &Path) -> anyhow::Result<ExclusiveFileLock> {
    let lock_path = xinference_home.join(SERVER_LOCK_FILENAME);
    match ExclusiveFileLock::try_acquire(&lock_path) {
        Ok(lock) => Ok(lock),
        Err(SnapshotError::OperationInProgress { lock_path }) => {
            bail!(
                "xf-server or state maintenance lock is currently held at {} (stop running service before proceeding)",
                lock_path.display()
            );
        }
        Err(err) => Err(err.into()),
    }
}

/// Server startup gate (runs BEFORE opening AuthFacade, SQLite stores, settings, catalog, or socket):
/// 1. Acquires `.xf-server.lock` so no concurrent `xf-server` or `xf-server state` runs.
/// 2. Probes `.xf-restore.lock` to reject startup while restore/recover is actively executing.
/// 3. Refuses startup if `.xf-restore-journal.json` exists so normal startup never opens
///    partially restored / half-swapped databases or recreates missing secrets/files.
pub fn ensure_clean_startup_state(paths: &ResolvedStatePaths) -> anyhow::Result<ExclusiveFileLock> {
    let server_lock = acquire_server_lock(&paths.xinference_home)?;

    match ExclusiveFileLock::try_acquire(&restore_lock_path(paths)) {
        Ok(probe_lock) => drop(probe_lock),
        Err(SnapshotError::OperationInProgress { lock_path }) => {
            bail!(
                "Refusing to start xf-server: state restore/recover operation currently in progress (lock held at {})",
                lock_path.display()
            );
        }
        Err(err) => return Err(err.into()),
    }

    let jpath = restore_journal_path(paths);
    if jpath.exists() {
        bail!(
            "Refusing to start xf-server: unfinished restore journal detected at {} — will not open stores on partially restored state; ensure all writers are stopped and run `xf-server state recover --xinference-home {} --check-stopped-addr <host:port>` first",
            jpath.display(),
            paths.xinference_home.display()
        );
    }

    Ok(server_lock)
}

/// Multi-layer pre-flight and post-flight stop-write verification for state maintenance commands.
pub struct StopWriteGuard {
    _server_lock: ExclusiveFileLock,
    check_stopped_addr: String,
    check_stopped_pids: Vec<u32>,
}

impl StopWriteGuard {
    pub fn verify_before(
        paths: &ResolvedStatePaths,
        check_stopped_addr: &str,
        check_stopped_pids: &[u32],
        require_sqlite_checkpoint: bool,
    ) -> anyhow::Result<Self> {
        ensure_endpoint_stopped(check_stopped_addr)?;
        let server_lock = acquire_server_lock(&paths.xinference_home)?;
        ensure_no_target_writer_processes(paths, check_stopped_addr, check_stopped_pids)?;
        ensure_no_open_state_handles(paths)?;

        if require_sqlite_checkpoint {
            let jpath = restore_journal_path(paths);
            if jpath.exists() {
                bail!(
                    "Refusing snapshot while restore journal exists at {}; run `xf-server state recover` first",
                    jpath.display()
                );
            }
            for spec in paths.snapshot_specs() {
                if spec.kind == StatePathKind::SqliteDb && spec.path.is_file() {
                    checkpoint_sqlite_file(&spec.path).with_context(|| {
                        format!(
                            "SQLite writer still active or WAL checkpoint incomplete for `{}` ({})",
                            spec.key,
                            spec.path.display()
                        )
                    })?;
                }
            }
        }

        Ok(Self {
            _server_lock: server_lock,
            check_stopped_addr: check_stopped_addr.to_string(),
            check_stopped_pids: check_stopped_pids.to_vec(),
        })
    }

    pub fn verify_remained_stopped(&self, paths: &ResolvedStatePaths) -> anyhow::Result<()> {
        ensure_endpoint_stopped(&self.check_stopped_addr)?;
        ensure_no_target_writer_processes(paths, &self.check_stopped_addr, &self.check_stopped_pids)
    }
}

fn ensure_endpoint_stopped(addr_str: &str) -> anyhow::Result<Option<u16>> {
    let addrs: Vec<_> = addr_str
        .to_socket_addrs()
        .with_context(|| format!("Invalid --check-stopped-addr `{addr_str}`"))?
        .collect();
    if addrs.is_empty() {
        bail!("--check-stopped-addr `{addr_str}` did not resolve to any address");
    }
    let port = addrs.first().map(|a| a.port());
    for addr in addrs {
        match TcpStream::connect_timeout(&addr, Duration::from_millis(ENDPOINT_STOP_PROBE_TIMEOUT_MS))
        {
            Ok(_) => {
                bail!(
                    "Refusing state operation: service endpoint `{addr_str}` ({addr}) is still accepting TCP connections; stop server first"
                );
            }
            Err(e) if e.kind() == std::io::ErrorKind::ConnectionRefused => {}
            Err(e) => {
                bail!("Unable to confirm service endpoint `{addr_str}` ({addr}) is stopped: {e}");
            }
        }
    }
    Ok(port)
}

fn path_match_key(path: &Path) -> String {
    let resolved = normalize_path_for_containment(path).unwrap_or_else(|_| path.to_path_buf());
    canonical_str_for_match(&resolved.to_string_lossy())
}

fn raw_path_match_key(path: &Path) -> String {
    canonical_str_for_match(&path.to_string_lossy())
}

fn canonical_str_for_match(raw: &str) -> String {
    #[cfg(windows)]
    {
        let s = raw.replace('/', "\\").to_ascii_lowercase();
        s.strip_prefix(r"\\?\")
            .unwrap_or(&s)
            .trim_end_matches('\\')
            .to_string()
    }
    #[cfg(not(windows))]
    {
        raw.trim_end_matches('/').to_string()
    }
}

fn path_is_equal_or_child(candidate_key: &str, target_key: &str) -> bool {
    if candidate_key.is_empty() || target_key.is_empty() {
        return false;
    }
    if candidate_key == target_key {
        return true;
    }
    #[cfg(windows)]
    {
        candidate_key.starts_with(&format!("{target_key}\\"))
    }
    #[cfg(not(windows))]
    {
        candidate_key.starts_with(&format!("{target_key}/"))
    }
}

fn cmd_has_port_token(cmd_args: &[String], cmd_lower: &str, port: u16) -> bool {
    let port_str = port.to_string();
    for pair in cmd_args.windows(2) {
        if (pair[0] == "--port" || pair[0] == "-p") && pair[1] == port_str {
            return true;
        }
    }
    for prefix in [
        format!("--port={port_str}"),
        format!("--port {port_str}"),
        format!("-p={port_str}"),
        format!("-p {port_str}"),
        format!(":{port_str}"),
        format!("_{port_str}.py"),
    ] {
        let mut search_from = 0;
        while let Some(idx) = cmd_lower[search_from..].find(&prefix) {
            let abs_end = search_from + idx + prefix.len();
            let next_byte = cmd_lower.as_bytes().get(abs_end).copied();
            if prefix.ends_with(".py") || !matches!(next_byte, Some(b'0'..=b'9')) {
                return true;
            }
            search_from = abs_end;
        }
    }
    false
}

fn ensure_no_target_writer_processes(
    paths: &ResolvedStatePaths,
    check_stopped_addr: &str,
    check_stopped_pids: &[u32],
) -> anyhow::Result<()> {
    let target_port = check_stopped_addr
        .to_socket_addrs()
        .ok()
        .and_then(|mut it| it.next().map(|a| a.port()));

    let mut sys = System::new();
    sys.refresh_processes_specifics(
        ProcessesToUpdate::All,
        true,
        ProcessRefreshKind::new()
            .with_cmd(UpdateKind::Always)
            .with_exe(UpdateKind::Always)
            .with_environ(UpdateKind::Always),
    );

    // Exclude current CLI process and its ancestor chain (caller shell / cargo / test runner).
    let mut excluded_pids: HashSet<Pid> = HashSet::new();
    let mut cur = Some(Pid::from_u32(std::process::id()));
    while let Some(pid) = cur {
        if !excluded_pids.insert(pid) {
            break;
        }
        cur = sys.process(pid).and_then(|p| p.parent());
    }

    for &raw_pid in check_stopped_pids {
        let pid = Pid::from_u32(raw_pid);
        if !excluded_pids.contains(&pid) {
            if let Some(proc) = sys.process(pid) {
                bail!(
                    "Refusing state operation: target process pid={} (`{}`) specified via --check-stopped-pid is still running",
                    raw_pid,
                    proc.name().to_string_lossy()
                );
            }
        }
    }

    let home_key = path_match_key(&paths.xinference_home);
    let mut exact_target_keys: HashSet<String> = HashSet::new();
    exact_target_keys.insert(home_key.clone());
    exact_target_keys.insert(path_match_key(&paths.writable_virtualenv_dir));
    for spec in paths.snapshot_specs() {
        exact_target_keys.insert(path_match_key(&spec.path));
    }

    let mut cmd_path_keys: Vec<String> = Vec::new();
    for raw in [
        &paths.xinference_home,
        &paths.auth_db,
        &paths.launch_history_db,
        &paths.download_tasks_db,
        &paths.monitor_config_db,
        &paths.system_settings_file,
    ] {
        let norm_k = path_match_key(raw);
        if norm_k.len() >= 4 && !cmd_path_keys.contains(&norm_k) {
            cmd_path_keys.push(norm_k);
        }
        let raw_k = raw_path_match_key(raw);
        if raw_k.len() >= 4 && !cmd_path_keys.contains(&raw_k) {
            cmd_path_keys.push(raw_k);
        }
    }

    for (pid, proc) in sys.processes() {
        if excluded_pids.contains(pid) {
            continue;
        }
        let name_lower = proc.name().to_string_lossy().to_ascii_lowercase();
        let exe_lower = proc
            .exe()
            .map(|p| p.to_string_lossy().to_ascii_lowercase())
            .unwrap_or_default();
        let is_relevant_runtime = name_lower.contains("python")
            || name_lower.contains("xinference")
            || name_lower.contains("xf-server")
            || exe_lower.contains("python")
            || exe_lower.contains("xinference")
            || exe_lower.contains("xf-server");
        if !is_relevant_runtime {
            continue;
        }

        for kv in proc.environ() {
            let kv_str = kv.to_string_lossy();
            let Some((key, val)) = kv_str.split_once('=') else {
                continue;
            };
            let trimmed = val.trim();
            if trimmed.is_empty()
                || !TARGET_ENV_PATH_KEYS
                    .iter()
                    .any(|expected_key| key.eq_ignore_ascii_case(expected_key))
            {
                continue;
            }
            let val_key = path_match_key(Path::new(trimmed));
            if exact_target_keys.contains(&val_key) || path_is_equal_or_child(&val_key, &home_key) {
                bail!(
                    "Refusing state operation: active runtime process pid={} (`{}`) targets state path via {}={}",
                    pid.as_u32(),
                    proc.name().to_string_lossy(),
                    key,
                    trimmed
                );
            }
        }

        let cmd_args: Vec<String> = proc
            .cmd()
            .iter()
            .map(|s| s.to_string_lossy().into_owned())
            .collect();
        if cmd_args.is_empty() {
            continue;
        }
        let cmd_joined = cmd_args.join(" ");
        let cmd_lower = canonical_str_for_match(&cmd_joined);

        for target_k in &cmd_path_keys {
            if cmd_lower.contains(target_k) {
                bail!(
                    "Refusing state operation: active runtime process pid={} (`{}`) references target state path `{}` in command line",
                    pid.as_u32(),
                    proc.name().to_string_lossy(),
                    target_k
                );
            }
        }

        let has_service_marker = cmd_lower.contains("xinference")
            || cmd_lower.contains("xoscar")
            || cmd_lower.contains("xf_adapter");
        if has_service_marker {
            if let Some(port) = target_port {
                if cmd_has_port_token(&cmd_args, &cmd_lower, port) {
                    bail!(
                        "Refusing state operation: active service process pid={} (`{}`) matches target port {} in command line",
                        pid.as_u32(),
                        proc.name().to_string_lossy(),
                        port
                    );
                }
            }
        }
    }

    Ok(())
}

fn ensure_no_open_state_handles(paths: &ResolvedStatePaths) -> anyhow::Result<()> {
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;

        let mut candidates: Vec<PathBuf> = Vec::new();
        for spec in paths.snapshot_specs() {
            match spec.kind {
                StatePathKind::SqliteDb => {
                    candidates.push(spec.path.clone());
                    for suf in SQLITE_SIDECAR_SUFFIXES {
                        candidates.push(PathBuf::from(format!("{}{}", spec.path.display(), suf)));
                    }
                }
                StatePathKind::File => {
                    candidates.push(spec.path.clone());
                }
                StatePathKind::Directory => {}
            }
        }

        for path in candidates {
            if !path.is_file() {
                continue;
            }
            if let Err(err) = OpenOptions::new()
                .read(true)
                .write(true)
                .share_mode(0)
                .open(&path)
            {
                bail!(
                    "Refusing state operation: state file `{}` is still open by another process ({err})",
                    path.display()
                );
            }
        }
    }
    #[cfg(not(windows))]
    {
        let _ = paths;
    }
    Ok(())
}
