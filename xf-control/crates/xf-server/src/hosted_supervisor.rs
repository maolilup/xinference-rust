use std::cmp::Ordering;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use subtle::ConstantTimeEq;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::tcp::OwnedWriteHalf;
use tokio::net::{TcpListener, TcpStream};
use tokio::process::{Child, Command};
use tokio::sync::{watch, Mutex, Notify};
use xf_store::SystemSettingsStore;

use crate::ops_service::{
    check_package_updates, new_operation_id, now_unix_ts, resolve_upgrade_index_url,
    validate_relaunch_body, HostControlEndpoint, CHILD_IDENTITY_ENV, HOST_CONTROL_ENV,
};
use crate::routes::cluster_routes::CONTRACT_VERSION;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ServiceRelaunchOperation {
    pub operation_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub request_id: Option<String>,
    pub requested_executable: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub requested_version: Option<String>,
    pub python_executable: String,
    pub source_pid: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_pid: Option<u32>,
    pub source_version: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_version: Option<String>,
    pub status: String,
    pub created_at: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub finished_at: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

pub struct HostedLaunchConfig {
    pub exe_path: PathBuf,
    pub child_args: Vec<String>,
    pub bind_addr: String,
    pub system_settings_file: PathBuf,
}

struct ChildProcessSlot {
    pid: u32,
    version: String,
    child: Child,
    control_writer: Option<OwnedWriteHalf>,
    ready_notify: Arc<Notify>,
    ready: bool,
    exited: bool,
    intentional_abort: bool,
}

#[derive(Default)]
struct ControllerState {
    active_identity: Option<String>,
    children: HashMap<String, ChildProcessSlot>,
    api_ops: HashMap<String, ServiceRelaunchOperation>,
    supervisor_ops: HashMap<String, ServiceRelaunchOperation>,
    relaunch_in_progress: bool,
    shutting_down_all: bool,
}

/// Parent `--hosted` supervisor that manages child `xf-server` generations,
/// update checks, relaunch handoffs (releasing `.xf-server.lock` and listen port
/// cleanly between generations), and child cleanup on exit.
pub async fn run_hosted_supervisor(cfg: HostedLaunchConfig) -> anyhow::Result<()> {
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let ctrl_port = listener.local_addr()?.port();
    let ctrl_token = new_operation_id();
    let host_json = serde_json::to_string(&HostControlEndpoint {
        port: ctrl_port,
        token: ctrl_token.clone(),
    })?;

    let state = Arc::new(Mutex::new(ControllerState::default()));
    let all_done = Arc::new(Notify::new());

    let (shutdown_tx, mut shutdown_rx) = watch::channel(false);

    // Spawn initial managed child server generation.
    let init_id = spawn_and_register_child(&cfg, &host_json, &state, &all_done, shutdown_tx.clone())
        .await?;

    let accept_state = state.clone();
    let accept_token = ctrl_token.clone();
    let accept_cfg = Arc::new(cfg);
    let accept_host_json = Arc::new(host_json);
    let accept_done = all_done.clone();
    let accept_shutdown = shutdown_tx.clone();

    let accept_task = tokio::spawn(async move {
        loop {
            match listener.accept().await {
                Ok((stream, _)) => {
                    let st = accept_state.clone();
                    let tok = accept_token.clone();
                    let c = accept_cfg.clone();
                    let hj = accept_host_json.clone();
                    let dn = accept_done.clone();
                    let sd = accept_shutdown.clone();
                    tokio::spawn(async move {
                        handle_control_connection(stream, tok, st, c, hj, dn, sd).await;
                    });
                }
                Err(_) => break,
            }
        }
    });

    // Wait for initial child readiness or early exit/Ctrl+C.
    let ready_notify = {
        let guard = state.lock().await;
        guard
            .children
            .get(&init_id)
            .map(|c| c.ready_notify.clone())
    };
    if let Some(rn) = ready_notify {
        tokio::select! {
            _ = rn.notified() => {}
            _ = tokio::signal::ctrl_c() => {
                let _ = shutdown_tx.send(true);
            }
            _ = tokio::time::sleep(Duration::from_secs(30)) => {
                tracing::error!("Hosted child failed to report ready within 30s");
                let _ = shutdown_tx.send(true);
            }
        }
    }

    tokio::select! {
        _ = shutdown_rx.changed() => {}
        _ = tokio::signal::ctrl_c() => {}
        _ = all_done.notified() => {}
    }

    {
        let mut guard = state.lock().await;
        guard.shutting_down_all = true;
    }
    terminate_all_children(&state).await;
    accept_task.abort();
    Ok(())
}

async fn spawn_and_register_child(
    cfg: &HostedLaunchConfig,
    host_json: &str,
    state: &Arc<Mutex<ControllerState>>,
    all_done: &Arc<Notify>,
    shutdown_tx: watch::Sender<bool>,
) -> anyhow::Result<String> {
    let identity = new_operation_id();
    let mut cmd = Command::new(&cfg.exe_path);
    cmd.args(&cfg.child_args)
        .env(HOST_CONTROL_ENV, host_json)
        .env(CHILD_IDENTITY_ENV, &identity)
        .kill_on_drop(true);
    let child = cmd.spawn()?;
    let pid = child.id().unwrap_or(0);
    let ready_notify = Arc::new(Notify::new());

    {
        let mut guard = state.lock().await;
        guard.active_identity = Some(identity.clone());
        guard.children.insert(
            identity.clone(),
            ChildProcessSlot {
                pid,
                version: CONTRACT_VERSION.to_string(),
                child,
                control_writer: None,
                ready_notify,
                ready: false,
                exited: false,
                intentional_abort: false,
            },
        );
    }

    // Reap monitor if child dies unexpectedly outside an intentional relaunch.
    let mon_state = state.clone();
    let mon_id = identity.clone();
    let mon_done = all_done.clone();
    tokio::spawn(async move {
        loop {
            tokio::time::sleep(Duration::from_millis(100)).await;
            let mut guard = mon_state.lock().await;
            let active_matches = guard.active_identity.as_deref() == Some(mon_id.as_str());
            let relaunch_in_progress = guard.relaunch_in_progress;
            let shutting_down_all = guard.shutting_down_all;
            let should_signal = match guard.children.get_mut(&mon_id) {
                Some(slot) => {
                    if let Ok(Some(_)) = slot.child.try_wait() {
                        slot.exited = true;
                        (slot.intentional_abort || (!relaunch_in_progress && active_matches))
                            && !shutting_down_all
                    } else {
                        false
                    }
                }
                None => break,
            };
            if should_signal {
                let _ = shutdown_tx.send(true);
                mon_done.notify_waiters();
                break;
            }
            if guard.children.get(&mon_id).is_none_or(|s| s.exited) {
                break;
            }
        }
    });

    Ok(identity)
}

async fn terminate_all_children(state: &Arc<Mutex<ControllerState>>) {
    let ids: Vec<String> = {
        let guard = state.lock().await;
        guard.children.keys().cloned().collect()
    };
    for id in ids {
        let mut writer_opt = {
            let mut guard = state.lock().await;
            guard
                .children
                .get_mut(&id)
                .and_then(|s| s.control_writer.take())
        };
        if let Some(mut w) = writer_opt.take() {
            let _ = w.write_all(b"{\"command\":\"shutdown\"}\n").await;
            let _ = w.flush().await;
        }
        let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
        loop {
            let done = {
                let mut guard = state.lock().await;
                if let Some(slot) = guard.children.get_mut(&id) {
                    if slot.exited {
                        true
                    } else if let Ok(Some(_)) = slot.child.try_wait() {
                        slot.exited = true;
                        true
                    } else if tokio::time::Instant::now() >= deadline {
                        let _ = slot.child.start_kill();
                        let _ = slot.child.wait().await;
                        slot.exited = true;
                        true
                    } else {
                        false
                    }
                } else {
                    true
                }
            };
            if done {
                break;
            }
            tokio::time::sleep(Duration::from_millis(40)).await;
        }
    }
}

async fn handle_control_connection(
    stream: TcpStream,
    expected_token: String,
    state: Arc<Mutex<ControllerState>>,
    cfg: Arc<HostedLaunchConfig>,
    host_json: Arc<String>,
    all_done: Arc<Notify>,
    shutdown_tx: watch::Sender<bool>,
) {
    let (reader_half, mut writer_half) = stream.into_split();
    let mut reader = BufReader::new(reader_half);
    let mut first_line = String::new();
    if tokio::time::timeout(Duration::from_secs(10), reader.read_line(&mut first_line))
        .await
        .ok()
        .and_then(Result::ok)
        .unwrap_or(0)
        == 0
    {
        return;
    }

    let req: Value = match serde_json::from_str(first_line.trim()) {
        Ok(v) => v,
        Err(_) => return,
    };
    let supplied_token = req.get("token").and_then(Value::as_str).unwrap_or("");
    if supplied_token
        .as_bytes()
        .ct_eq(expected_token.as_bytes())
        .unwrap_u8()
        != 1
    {
        let _ = writer_half
            .write_all(b"{\"error\":\"Invalid API host capability\",\"type\":\"ValueError\"}\n")
            .await;
        return;
    }

    let command = req.get("command").and_then(Value::as_str).unwrap_or("");
    if command == "register" {
        let id = req.get("identity").and_then(Value::as_str).unwrap_or("").to_string();
        let pid = req.get("pid").and_then(Value::as_u64).unwrap_or(0) as u32;
        {
            let mut guard = state.lock().await;
            let Some(slot) = guard.children.get_mut(&id) else {
                return;
            };
            if slot.pid != pid || slot.control_writer.is_some() {
                return;
            }
            slot.control_writer = Some(writer_half);
        }

        let mut line = String::new();
        while let Ok(n) = reader.read_line(&mut line).await {
            if n == 0 {
                break;
            }
            if let Ok(ev) = serde_json::from_str::<Value>(line.trim()) {
                match ev.get("state").and_then(Value::as_str) {
                    Some("ready") => {
                        let mut guard = state.lock().await;
                        if let Some(slot) = guard.children.get_mut(&id) {
                            slot.ready = true;
                            if let Some(ver) = ev.get("version").and_then(Value::as_str) {
                                slot.version = ver.to_string();
                            }
                            slot.ready_notify.notify_waiters();
                        }
                    }
                    Some("aborting") => {
                        let mut guard = state.lock().await;
                        if let Some(slot) = guard.children.get_mut(&id) {
                            slot.intentional_abort = true;
                        }
                    }
                    _ => {}
                }
            }
            line.clear();
        }

        let mut guard = state.lock().await;
        if let Some(slot) = guard.children.get_mut(&id) {
            slot.control_writer = None;
        }
        return;
    }

    let resp_json = match command {
        "updates" | "supervisor-updates" => handle_updates(&state, &cfg).await,
        "list" | "supervisor-list" => handle_list(&state, command == "supervisor-list").await,
        "get" | "supervisor-get" => {
            let op_id = req.get("operation_id").and_then(Value::as_str).unwrap_or("");
            handle_get(&state, command == "supervisor-get", op_id).await
        }
        "relaunch" | "supervisor-relaunch" => {
            handle_relaunch(
                &state,
                &cfg,
                &host_json,
                &all_done,
                shutdown_tx,
                command == "supervisor-relaunch",
                &req,
            )
            .await
        }
        _ => json!({ "error": "Unknown API host command", "type": "ValueError" }),
    };

    if let Ok(mut bytes) = serde_json::to_vec(&resp_json) {
        bytes.push(b'\n');
        let _ = writer_half.write_all(&bytes).await;
        let _ = writer_half.flush().await;
    }
}

async fn handle_updates(state: &Arc<Mutex<ControllerState>>, cfg: &HostedLaunchConfig) -> Value {
    let active_version = {
        let guard = state.lock().await;
        let Some(active_id) = guard.active_identity.as_deref() else {
            return json!({ "error": "Component is not hosted or not ready", "type": "RuntimeError" });
        };
        let Some(slot) = guard.children.get(active_id).filter(|s| s.ready && !s.exited) else {
            return json!({ "error": "Component is not hosted or not ready", "type": "RuntimeError" });
        };
        slot.version.clone()
    };
    let settings = match SystemSettingsStore::open(&cfg.system_settings_file) {
        Ok(s) => s,
        Err(e) => return json!({ "error": e.to_string(), "type": "RuntimeError" }),
    };
    let index_url = resolve_upgrade_index_url(&settings);
    match check_package_updates(&active_version, &index_url).await {
        Ok(res) => json!({ "result": res }),
        Err(err) => {
            let detail = match err {
                crate::ops_service::OpsError::Conflict(m)
                | crate::ops_service::OpsError::BadRequest(m)
                | crate::ops_service::OpsError::NotFound(m)
                | crate::ops_service::OpsError::ServiceUnavailable(m) => m,
            };
            json!({ "error": detail, "type": "RuntimeError" })
        }
    }
}

async fn handle_list(state: &Arc<Mutex<ControllerState>>, is_supervisor: bool) -> Value {
    let guard = state.lock().await;
    let map = if is_supervisor {
        &guard.supervisor_ops
    } else {
        &guard.api_ops
    };
    let mut list: Vec<ServiceRelaunchOperation> = map.values().cloned().collect();
    list.sort_by(|a, b| {
        b.created_at
            .partial_cmp(&a.created_at)
            .unwrap_or(Ordering::Equal)
    });
    json!({ "result": list })
}

async fn handle_get(
    state: &Arc<Mutex<ControllerState>>,
    is_supervisor: bool,
    op_id: &str,
) -> Value {
    let guard = state.lock().await;
    let map = if is_supervisor {
        &guard.supervisor_ops
    } else {
        &guard.api_ops
    };
    match map.get(op_id) {
        Some(op) => json!({ "result": op }),
        None => json!({ "error": format!("Unknown operation: {op_id}"), "type": "KeyError" }),
    }
}

async fn handle_relaunch(
    state: &Arc<Mutex<ControllerState>>,
    cfg: &Arc<HostedLaunchConfig>,
    host_json: &Arc<String>,
    all_done: &Arc<Notify>,
    shutdown_tx: watch::Sender<bool>,
    is_supervisor: bool,
    req: &Value,
) -> Value {
    let mut sanitized = serde_json::Map::new();
    for key in ["python_executable", "request_id", "version"] {
        if let Some(v) = req.get(key) {
            sanitized.insert(key.to_string(), v.clone());
        }
    }
    let body_bytes = serde_json::to_vec(&Value::Object(sanitized)).unwrap_or_default();

    let (active_id, active_pid, active_ver) = {
        let guard = state.lock().await;
        let ops_map = if is_supervisor {
            &guard.supervisor_ops
        } else {
            &guard.api_ops
        };
        let req_id_param = req.get("request_id").and_then(Value::as_str);
        let ver_param = req.get("version").and_then(Value::as_str).map(String::from);
        if let Some(rid) = req_id_param {
            if let Some(existing) = ops_map
                .values()
                .find(|op| op.request_id.as_deref() == Some(rid))
            {
                if existing.requested_version != ver_param {
                    return json!({
                        "error": "request_id already names a different relaunch",
                        "type": "RuntimeError"
                    });
                }
                return json!({ "result": existing });
            }
        }
        let Some(active_id) = guard.active_identity.clone() else {
            return json!({ "error": "Component is not ready", "type": "RuntimeError" });
        };
        let Some(slot) = guard.children.get(&active_id).filter(|s| s.ready && !s.exited) else {
            return json!({ "error": "Component is not ready", "type": "RuntimeError" });
        };
        if guard.relaunch_in_progress {
            return json!({
                "error": "A relaunch operation is already in progress",
                "type": "RuntimeError"
            });
        }
        (active_id, slot.pid, slot.version.clone())
    };

    let validated = match validate_relaunch_body(&body_bytes, &active_ver) {
        Ok(v) => v,
        Err(crate::ops_service::OpsError::BadRequest(m)) => {
            return json!({ "error": m, "type": "ValueError" });
        }
        Err(e) => {
            let msg = match e {
                crate::ops_service::OpsError::BadRequest(m)
                | crate::ops_service::OpsError::NotFound(m)
                | crate::ops_service::OpsError::Conflict(m)
                | crate::ops_service::OpsError::ServiceUnavailable(m) => m,
            };
            return json!({ "error": msg, "type": "RuntimeError" });
        }
    };

    let op_id = new_operation_id();
    let op = ServiceRelaunchOperation {
        operation_id: op_id.clone(),
        request_id: validated.request_id,
        requested_executable: None,
        requested_version: validated.version,
        python_executable: cfg.exe_path.to_string_lossy().into_owned(),
        source_pid: active_pid,
        target_pid: None,
        source_version: active_ver,
        target_version: None,
        status: "starting".to_string(),
        created_at: now_unix_ts(),
        finished_at: None,
        error: None,
    };

    {
        let mut guard = state.lock().await;
        guard.relaunch_in_progress = true;
        if is_supervisor {
            guard.supervisor_ops.insert(op_id.clone(), op.clone());
        } else {
            guard.api_ops.insert(op_id.clone(), op.clone());
        }
    }

    let bg_state = state.clone();
    let bg_cfg = cfg.clone();
    let bg_host_json = host_json.clone();
    let bg_done = all_done.clone();
    tokio::spawn(async move {
        execute_child_replacement(
            bg_state,
            bg_cfg,
            bg_host_json,
            bg_done,
            shutdown_tx,
            is_supervisor,
            op_id,
            active_id,
        )
        .await;
    });

    json!({ "result": op })
}

async fn execute_child_replacement(
    state: Arc<Mutex<ControllerState>>,
    cfg: Arc<HostedLaunchConfig>,
    host_json: Arc<String>,
    all_done: Arc<Notify>,
    shutdown_tx: watch::Sender<bool>,
    is_supervisor: bool,
    op_id: String,
    source_id: String,
) {
    let set_status = |st: &mut ControllerState, status: &str| {
        let map = if is_supervisor {
            &mut st.supervisor_ops
        } else {
            &mut st.api_ops
        };
        if let Some(op) = map.get_mut(&op_id) {
            op.status = status.to_string();
        }
    };

    // 1. Drain and wait for the existing child to exit cleanly so `.xf-server.lock` and listen port are released.
    let mut writer_opt = {
        let mut guard = state.lock().await;
        set_status(&mut guard, "draining");
        guard
            .children
            .get_mut(&source_id)
            .and_then(|s| s.control_writer.take())
    };
    if let Some(mut w) = writer_opt.take() {
        let _ = w.write_all(b"{\"command\":\"shutdown\"}\n").await;
        let _ = w.flush().await;
    }

    let drain_deadline = tokio::time::Instant::now() + Duration::from_secs(15);
    loop {
        let exited = {
            let mut guard = state.lock().await;
            if let Some(slot) = guard.children.get_mut(&source_id) {
                if slot.exited {
                    true
                } else if let Ok(Some(_)) = slot.child.try_wait() {
                    slot.exited = true;
                    true
                } else if tokio::time::Instant::now() >= drain_deadline {
                    let _ = slot.child.start_kill();
                    let _ = slot.child.wait().await;
                    slot.exited = true;
                    true
                } else {
                    false
                }
            } else {
                true
            }
        };
        if exited {
            break;
        }
        tokio::time::sleep(Duration::from_millis(40)).await;
    }

    // 2. Spawn replacement generation and wait for TCP registration + `/status` probe.
    {
        let mut guard = state.lock().await;
        set_status(&mut guard, "starting");
    }

    let spawn_res =
        spawn_and_register_child(&cfg, &host_json, &state, &all_done, shutdown_tx).await;
    let outcome: Result<(u32, String), String> = match spawn_res {
        Err(e) => Err(format!("Failed to spawn replacement child: {e}")),
        Ok(new_id) => {
            let (new_pid, rn) = {
                let guard = state.lock().await;
                let s = guard.children.get(&new_id).unwrap();
                (s.pid, s.ready_notify.clone())
            };
            tokio::select! {
                _ = rn.notified() => {
                    let probe_addr = cfg
                        .bind_addr
                        .strip_prefix("0.0.0.0:")
                        .map(|p| format!("127.0.0.1:{p}"))
                        .unwrap_or_else(|| cfg.bind_addr.clone());
                    let status_url = format!("http://{probe_addr}/status");
                    let ok = reqwest::Client::builder()
                        .timeout(Duration::from_secs(5))
                        .build()
                        .ok();
                    let probe_ok = if let Some(c) = ok {
                        c.get(&status_url)
                            .send()
                            .await
                            .is_ok_and(|r| r.status().is_success())
                    } else {
                        true
                    };
                    if probe_ok {
                        let ver = {
                            let guard = state.lock().await;
                            guard
                                .children
                                .get(&new_id)
                                .map(|s| s.version.clone())
                                .unwrap_or_else(|| CONTRACT_VERSION.to_string())
                        };
                        Ok((new_pid, ver))
                    } else {
                        Err("Replacement child did not respond healthy on /status".into())
                    }
                }
                _ = tokio::time::sleep(Duration::from_secs(30)) => {
                    Err("Timed out waiting for replacement child readiness".into())
                }
            }
        }
    };

    let mut guard = state.lock().await;
    guard.relaunch_in_progress = false;
    let map = if is_supervisor {
        &mut guard.supervisor_ops
    } else {
        &mut guard.api_ops
    };
    if let Some(op) = map.get_mut(&op_id) {
        match outcome {
            Ok((new_pid, target_ver)) => {
                op.status = "succeeded".to_string();
                op.target_pid = Some(new_pid);
                op.target_version = Some(op.requested_version.clone().unwrap_or(target_ver));
                op.finished_at = Some(now_unix_ts());
            }
            Err(err) => {
                op.status = "failed".to_string();
                op.error = Some(err);
                op.finished_at = Some(now_unix_ts());
            }
        }
    }
}
