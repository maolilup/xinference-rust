use std::collections::HashMap;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use subtle::ConstantTimeEq;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{watch, Mutex};
use xf_store::SystemSettingsStore;

use crate::ops_service::{
    check_package_updates, new_operation_id, now_unix_ts, parse_relaunch_body,
    parse_stable_version, require_newer_version, resolve_upgrade_index_url, HostControlEndpoint,
    OpsError,
};
use crate::routes::cluster_routes::CONTRACT_VERSION;

mod child_lifecycle;

use child_lifecycle::{ChildArtifact, ChildProcessSlot};

const REGISTRATION_TIMEOUT: Duration = Duration::from_secs(10);
const UPGRADE_EXECUTABLE_ENV: &str = "XF_HOSTED_UPGRADE_EXECUTABLE";
const UPGRADE_VERSION_ENV: &str = "XF_HOSTED_UPGRADE_VERSION";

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

pub struct HostedUpgradeTarget {
    pub executable: PathBuf,
    pub version: String,
}

impl HostedUpgradeTarget {
    pub fn from_env() -> anyhow::Result<Option<Self>> {
        match (
            std::env::var_os(UPGRADE_EXECUTABLE_ENV),
            std::env::var_os(UPGRADE_VERSION_ENV),
        ) {
            (None, None) => Ok(None),
            (Some(executable), Some(version)) => Ok(Some(Self {
                executable: executable.into(),
                version: version.into_string().map_err(|_| {
                    anyhow::anyhow!("{UPGRADE_VERSION_ENV} must contain a stable version")
                })?,
            })),
            _ => anyhow::bail!(
                "{UPGRADE_EXECUTABLE_ENV} and {UPGRADE_VERSION_ENV} must be configured together"
            ),
        }
    }
}

pub struct HostedLaunchConfig {
    pub exe_path: PathBuf,
    pub child_args: Vec<String>,
    pub child_resource_env: Vec<(&'static str, PathBuf)>,
    pub bind_addr: String,
    pub system_settings_file: PathBuf,
    pub upgrade_target: Option<HostedUpgradeTarget>,
}

#[derive(Default)]
struct ControllerState {
    active_identity: Option<String>,
    children: HashMap<String, ChildProcessSlot>,
    api_ops: HashMap<String, ServiceRelaunchOperation>,
    supervisor_ops: HashMap<String, ServiceRelaunchOperation>,
    relaunch_in_progress: bool,
    unrecoverable_error: Option<String>,
}

impl ControllerState {
    fn operations(&self, is_supervisor: bool) -> &HashMap<String, ServiceRelaunchOperation> {
        if is_supervisor {
            &self.supervisor_ops
        } else {
            &self.api_ops
        }
    }

    fn operations_mut(
        &mut self,
        is_supervisor: bool,
    ) -> &mut HashMap<String, ServiceRelaunchOperation> {
        if is_supervisor {
            &mut self.supervisor_ops
        } else {
            &mut self.api_ops
        }
    }
}

struct HostedController {
    cfg: HostedLaunchConfig,
    bind_addr: SocketAddr,
    host_json: String,
    token: String,
    state: Mutex<ControllerState>,
    shutdown: watch::Sender<bool>,
}

/// Manages one child generation at a time because generations share the state lock and port.
pub async fn run_hosted_supervisor(cfg: HostedLaunchConfig) -> anyhow::Result<()> {
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let endpoint = HostControlEndpoint {
        port: listener.local_addr()?.port(),
        token: new_operation_id(),
    };
    let initial = ChildArtifact {
        executable: std::fs::canonicalize(&cfg.exe_path)?,
        version: CONTRACT_VERSION.into(),
    };
    if let Some(target) = &cfg.upgrade_target {
        parse_stable_version(&target.version)
            .map_err(|error| anyhow::anyhow!("Invalid hosted upgrade configuration: {error}"))?;
    }
    let (shutdown, mut shutdown_rx) = watch::channel(false);
    let controller = Arc::new(HostedController {
        bind_addr: cfg.bind_addr.parse()?,
        cfg,
        host_json: serde_json::to_string(&endpoint)?,
        token: endpoint.token,
        state: Mutex::new(ControllerState::default()),
        shutdown,
    });
    let accepting = controller.clone();
    let accept_task = tokio::spawn(async move {
        while let Ok((stream, _)) = listener.accept().await {
            tokio::spawn(accepting.clone().handle_connection(stream));
        }
    });

    let outcome = tokio::select! {
        result = controller.launch_child(&initial) => result.map(Some),
        _ = tokio::signal::ctrl_c() => Ok(None),
    };
    if matches!(outcome, Ok(Some(_))) {
        tokio::select! {
            _ = shutdown_rx.wait_for(|stop| *stop) => {}
            _ = tokio::signal::ctrl_c() => {}
        }
    }
    controller.shutdown.send_replace(true);
    accept_task.abort();
    controller.terminate_all_children().await;
    outcome?;
    if let Some(error) = controller.state.lock().await.unrecoverable_error.take() {
        anyhow::bail!(error);
    }
    Ok(())
}

impl HostedController {
    async fn handle_connection(self: Arc<Self>, stream: TcpStream) {
        let (reader_half, mut writer) = stream.into_split();
        let mut reader = BufReader::new(reader_half);
        let mut first_line = String::new();
        let Ok(Ok(1..)) =
            tokio::time::timeout(REGISTRATION_TIMEOUT, reader.read_line(&mut first_line)).await
        else {
            return;
        };
        let Ok(req) = serde_json::from_str::<Value>(&first_line) else {
            return;
        };
        let supplied = req.get("token").and_then(Value::as_str).unwrap_or("");
        if supplied.as_bytes().ct_eq(self.token.as_bytes()).unwrap_u8() != 1 {
            let _ = writer
                .write_all(b"{\"error\":\"Invalid API host capability\",\"type\":\"ValueError\"}\n")
                .await;
            return;
        }

        let command = req.get("command").and_then(Value::as_str).unwrap_or("");
        let is_supervisor = command.starts_with("supervisor-");
        let response = match command {
            "register" => {
                self.handle_child_events(&req, reader, writer).await;
                return;
            }
            "updates" | "supervisor-updates" => self.handle_updates().await,
            "list" | "supervisor-list" => self.handle_list(is_supervisor).await,
            "get" | "supervisor-get" => {
                let id = req
                    .get("operation_id")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                self.handle_get(is_supervisor, id).await
            }
            "relaunch" | "supervisor-relaunch" => self.handle_relaunch(is_supervisor, req).await,
            _ => json!({ "error": "Unknown API host command", "type": "ValueError" }),
        };
        if let Ok(mut bytes) = serde_json::to_vec(&response) {
            bytes.push(b'\n');
            let _ = writer.write_all(&bytes).await;
        }
    }

    async fn handle_updates(&self) -> Value {
        let version = {
            let state = self.state.lock().await;
            let Some(child) = state.active_child() else {
                return request_error(OpsError::Conflict("Component is not ready".into()));
            };
            child.artifact.version
        };
        let settings = match SystemSettingsStore::open(&self.cfg.system_settings_file) {
            Ok(settings) => settings,
            Err(error) => return request_error(OpsError::Conflict(error.to_string())),
        };
        let index_url = resolve_upgrade_index_url(&settings);
        match check_package_updates(&version, &index_url).await {
            Ok(result) => json!({ "result": result }),
            Err(error) => request_error(error),
        }
    }

    async fn handle_list(&self, is_supervisor: bool) -> Value {
        let state = self.state.lock().await;
        let mut list: Vec<_> = state.operations(is_supervisor).values().collect();
        list.sort_by(|a, b| b.created_at.total_cmp(&a.created_at));
        json!({ "result": list })
    }

    async fn handle_get(&self, is_supervisor: bool, operation_id: &str) -> Value {
        let state = self.state.lock().await;
        match state.operations(is_supervisor).get(operation_id) {
            Some(operation) => json!({ "result": operation }),
            None => request_error(OpsError::NotFound(format!(
                "Unknown operation: {operation_id}"
            ))),
        }
    }

    async fn handle_relaunch(self: &Arc<Self>, is_supervisor: bool, mut req: Value) -> Value {
        if let Some(request) = req.as_object_mut() {
            request.remove("token");
            request.remove("command");
        }
        let params = match parse_relaunch_body(req.to_string().as_bytes()) {
            Ok(params) => params,
            Err(error) => return request_error(error),
        };
        let mut state = self.state.lock().await;
        if let Some(request_id) = params.request_id.as_deref() {
            if let Some(existing) = state
                .operations(is_supervisor)
                .values()
                .find(|operation| operation.request_id.as_deref() == Some(request_id))
            {
                if existing.requested_version != params.version {
                    return request_error(OpsError::Conflict(
                        "request_id already names a different relaunch".into(),
                    ));
                }
                return json!({ "result": existing });
            }
        }
        let Some(source) = state.active_child() else {
            return request_error(OpsError::Conflict("Component is not ready".into()));
        };
        if *self.shutdown.borrow() || state.relaunch_in_progress {
            return request_error(OpsError::Conflict(
                "A relaunch or shutdown is already in progress".into(),
            ));
        }
        let target = if let Some(version) = params.version.as_deref() {
            if let Err(error) = require_newer_version(version, &source.artifact.version) {
                return request_error(error);
            }
            let Some(target) = self
                .cfg
                .upgrade_target
                .as_ref()
                .filter(|target| child_lifecycle::versions_match(&target.version, version))
            else {
                return request_error(OpsError::ServiceUnavailable(
                    "No operator-provisioned xf-server executable for the requested version".into(),
                ));
            };
            ChildArtifact {
                executable: target.executable.clone(),
                version: version.to_owned(),
            }
        } else {
            source.artifact.clone()
        };
        let operation = ServiceRelaunchOperation {
            operation_id: new_operation_id(),
            request_id: params.request_id,
            requested_executable: None,
            requested_version: params.version,
            python_executable: target.executable.to_string_lossy().into_owned(),
            source_pid: source.pid,
            target_pid: None,
            source_version: source.artifact.version.clone(),
            target_version: None,
            status: "starting".into(),
            created_at: now_unix_ts(),
            finished_at: None,
            error: None,
        };
        state.relaunch_in_progress = true;
        state
            .operations_mut(is_supervisor)
            .insert(operation.operation_id.clone(), operation.clone());
        drop(state);

        let controller = self.clone();
        let operation_id = operation.operation_id.clone();
        tokio::spawn(async move {
            let result = controller
                .replace_child(source, target, is_supervisor, &operation_id)
                .await;
            let mut state = controller.state.lock().await;
            state.relaunch_in_progress = false;
            let operation = state
                .operations_mut(is_supervisor)
                .get_mut(&operation_id)
                .unwrap();
            operation.finished_at = Some(now_unix_ts());
            match result {
                Ok(child) => {
                    operation.status = "succeeded".into();
                    operation.target_pid = Some(child.pid);
                    operation.target_version = Some(child.artifact.version);
                }
                Err(error) => {
                    operation.status = "failed".into();
                    let detail = format!("{error:#}");
                    operation.error = Some(detail.clone());
                    tracing::warn!(%operation_id, %error, "Hosted relaunch failed");
                    if state.active_identity.is_none() && !*controller.shutdown.borrow() {
                        state.unrecoverable_error = Some(detail);
                        controller.shutdown.send_replace(true);
                    }
                }
            }
        });
        json!({ "result": operation })
    }
}

fn request_error(error: OpsError) -> Value {
    let (detail, error_type) = match error {
        OpsError::BadRequest(detail) => (detail, "ValueError"),
        OpsError::NotFound(detail) => (detail, "KeyError"),
        OpsError::Conflict(detail) => (detail, "RuntimeError"),
        OpsError::ServiceUnavailable(detail) => (detail, "ServiceUnavailable"),
    };
    json!({ "error": detail, "type": error_type })
}
