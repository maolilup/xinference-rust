use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{anyhow, bail, ensure, Context};
use serde_json::Value;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::tcp::{OwnedReadHalf, OwnedWriteHalf};
use tokio::process::{Child, Command};
use tokio::sync::Notify;
use tokio::time::{sleep, timeout, Instant};

use crate::ops_service::{
    compare_versions, new_operation_id, parse_stable_version, CHILD_IDENTITY_ENV, HOST_CONTROL_ENV,
    HOST_CONTROL_PROTOCOL_VERSION,
};

use super::{ControllerState, HostedController};

const CHILD_START_TIMEOUT: Duration = Duration::from_secs(30);
const HEALTH_PROBE_TIMEOUT: Duration = Duration::from_secs(5);
const RELAUNCH_DRAIN_TIMEOUT: Duration = Duration::from_secs(15);
const HOST_DRAIN_TIMEOUT: Duration = Duration::from_secs(10);
const FORCE_REAP_TIMEOUT: Duration = Duration::from_secs(5);
const PROCESS_POLL_INTERVAL: Duration = Duration::from_millis(100);
const STATUS_PATH: &str = "/status";
const VERSION_PATH: &str = "/v1/cluster/version";
const SHUTDOWN_COMMAND: &[u8] = b"{\"command\":\"shutdown\"}\n";

#[derive(Clone)]
pub(super) struct ChildArtifact {
    pub(super) executable: PathBuf,
    pub(super) version: String,
}

pub(super) struct ActiveChild {
    identity: String,
    pub(super) pid: u32,
    pub(super) artifact: ChildArtifact,
}

#[derive(Clone)]
struct ChildReady {
    version: String,
    listen_port: Option<u16>,
}

pub(super) struct ChildProcessSlot {
    artifact: ChildArtifact,
    pid: u32,
    child: Child,
    control_writer: Option<OwnedWriteHalf>,
    registered: bool,
    ready: Option<ChildReady>,
    changed: Arc<Notify>,
    exited: bool,
}

impl ControllerState {
    pub(super) fn active_child(&self) -> Option<ActiveChild> {
        let identity = self.active_identity.as_ref()?;
        let slot = self.children.get(identity)?;
        if slot.exited || slot.control_writer.is_none() {
            return None;
        }
        Some(ActiveChild {
            identity: identity.clone(),
            pid: slot.pid,
            artifact: ChildArtifact {
                executable: slot.artifact.executable.clone(),
                version: slot.ready.as_ref()?.version.clone(),
            },
        })
    }
}

impl HostedController {
    pub(super) async fn launch_child(
        self: &Arc<Self>,
        artifact: &ChildArtifact,
    ) -> anyhow::Result<ActiveChild> {
        let identity = new_operation_id();
        let changed = Arc::new(Notify::new());
        {
            let mut state = self.state.lock().await;
            ensure!(!*self.shutdown.borrow(), "Hosted service is shutting down");
            ensure!(
                state.children.is_empty(),
                "Previous hosted child has not exited"
            );
            let child = Command::new(&artifact.executable)
                .args(&self.cfg.child_args)
                .envs(self.cfg.child_resource_env.iter().map(|(key, path)| (*key, path)))
                .env(HOST_CONTROL_ENV, &self.host_json)
                .env(CHILD_IDENTITY_ENV, &identity)
                .kill_on_drop(true)
                .spawn()
                .with_context(|| format!("Cannot spawn {}", artifact.executable.display()))?;
            let pid = child.id().context("Hosted child has no process ID")?;
            state.children.insert(
                identity.clone(),
                ChildProcessSlot {
                    artifact: artifact.clone(),
                    pid,
                    child,
                    control_writer: None,
                    registered: false,
                    ready: None,
                    changed: changed.clone(),
                    exited: false,
                },
            );
        }

        tokio::spawn(self.clone().monitor_child(identity.clone()));
        let mut shutdown_rx = self.shutdown.subscribe();
        let outcome = tokio::select! {
            result = timeout(CHILD_START_TIMEOUT, self.activate_child(&identity, &changed)) => {
                result.context("Timed out waiting for hosted child readiness").and_then(|r| r)
            }
            _ = shutdown_rx.wait_for(|stop| *stop) => Err(anyhow!("Hosted service is shutting down")),
        };
        match outcome {
            Ok(child) => Ok(child),
            Err(error) => match self.stop_child(&identity, Duration::ZERO).await {
                Ok(()) => Err(error),
                Err(cleanup) => Err(anyhow!("{error}; failed reaping rejected child: {cleanup}")),
            },
        }
    }

    async fn activate_child(
        &self,
        identity: &str,
        changed: &Notify,
    ) -> anyhow::Result<ActiveChild> {
        let ready = loop {
            {
                let state = self.state.lock().await;
                let slot = state
                    .children
                    .get(identity)
                    .context("Hosted child is missing")?;
                ensure!(!slot.exited, "Hosted child exited before readiness");
                if slot.registered {
                    ensure!(
                        slot.control_writer.is_some(),
                        "Hosted child disconnected before readiness"
                    );
                }
                if let Some(ready) = &slot.ready {
                    ensure!(
                        versions_match(&slot.artifact.version, &ready.version),
                        "Expected version {}, hosted child reported {}",
                        slot.artifact.version,
                        ready.version,
                    );
                    break ready.clone();
                }
            }
            changed.notified().await;
        };
        self.verify_http_service(&ready).await?;

        let mut state = self.state.lock().await;
        ensure!(!*self.shutdown.borrow(), "Hosted service is shutting down");
        let slot = state
            .children
            .get_mut(identity)
            .context("Hosted child is missing")?;
        ensure!(
            slot.control_writer.is_some() && slot.child.try_wait()?.is_none(),
            "Hosted child disconnected or exited during its readiness probe",
        );
        state.active_identity = Some(identity.into());
        Ok(state.active_child().expect("The verified child is active"))
    }

    async fn verify_http_service(&self, ready: &ChildReady) -> anyhow::Result<()> {
        let mut address = self.bind_addr;
        if address.port() == 0 {
            address.set_port(
                ready
                    .listen_port
                    .context("Hosted child did not report its listen port")?,
            );
        }
        if address.ip().is_unspecified() {
            address.set_ip(if address.is_ipv4() {
                IpAddr::V4(Ipv4Addr::LOCALHOST)
            } else {
                IpAddr::V6(Ipv6Addr::LOCALHOST)
            });
        }
        let origin = format!("http://{address}");
        let client = reqwest::Client::builder()
            .timeout(HEALTH_PROBE_TIMEOUT)
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .build()?;
        let status = client.get(format!("{origin}{STATUS_PATH}")).send().await?;
        ensure!(
            status.status().is_success(),
            "Hosted child status probe returned {}",
            status.status()
        );
        let response = client.get(format!("{origin}{VERSION_PATH}")).send().await?;
        ensure!(
            response.status().is_success(),
            "Hosted child version probe returned {}",
            response.status()
        );
        let body: Value = response.json().await?;
        let version = body
            .get("version")
            .and_then(Value::as_str)
            .context("Hosted HTTP service did not report its version")?;
        ensure!(
            versions_match(&ready.version, version),
            "Hosted HTTP service reported version {version}, child reported {}",
            ready.version,
        );
        Ok(())
    }

    async fn monitor_child(self: Arc<Self>, identity: String) {
        loop {
            sleep(PROCESS_POLL_INTERVAL).await;
            let mut state = self.state.lock().await;
            let active = state.active_identity.as_deref() == Some(identity.as_str());
            let Some(slot) = state.children.get_mut(&identity) else {
                return;
            };
            match slot.child.try_wait() {
                Ok(None) => continue,
                Ok(Some(_)) => {}
                Err(error) => tracing::warn!(%error, "Cannot inspect hosted child"),
            }
            slot.exited = true;
            slot.changed.notify_one();
            if active {
                self.shutdown.send_replace(true);
            }
            return;
        }
    }

    pub(super) async fn handle_child_events(
        &self,
        request: &Value,
        mut reader: BufReader<OwnedReadHalf>,
        writer: OwnedWriteHalf,
    ) {
        let Some(identity) = request.get("identity").and_then(Value::as_str) else {
            return;
        };
        let pid = request.get("pid").and_then(Value::as_u64);
        {
            let mut state = self.state.lock().await;
            let Some(slot) = state.children.get_mut(identity) else {
                return;
            };
            if slot.registered || slot.exited || pid != Some(u64::from(slot.pid)) {
                return;
            }
            slot.registered = true;
            slot.control_writer = Some(writer);
        }

        let mut line = String::new();
        while let Ok(1..) = reader.read_line(&mut line).await {
            if let Ok(event) = serde_json::from_str::<Value>(&line) {
                if event.get("state").and_then(Value::as_str) == Some("ready")
                    && event.get("protocol").and_then(Value::as_u64)
                        == Some(HOST_CONTROL_PROTOCOL_VERSION)
                    && event.get("pid").and_then(Value::as_u64) == pid
                {
                    if let Some(version) = event.get("version").and_then(Value::as_str) {
                        let listen_port = event
                            .get("listen_port")
                            .and_then(Value::as_u64)
                            .and_then(|port| u16::try_from(port).ok())
                            .filter(|port| *port != 0);
                        let mut state = self.state.lock().await;
                        if let Some(slot) = state
                            .children
                            .get_mut(identity)
                            .filter(|slot| slot.ready.is_none())
                        {
                            slot.ready = Some(ChildReady {
                                version: version.into(),
                                listen_port,
                            });
                            slot.changed.notify_one();
                        }
                    }
                }
            }
            line.clear();
        }

        let mut state = self.state.lock().await;
        if let Some(slot) = state.children.get_mut(identity) {
            slot.control_writer = None;
            slot.changed.notify_one();
        }
    }

    pub(super) async fn replace_child(
        self: &Arc<Self>,
        source: ActiveChild,
        mut target: ChildArtifact,
        is_supervisor: bool,
        operation_id: &str,
    ) -> anyhow::Result<ActiveChild> {
        target.executable = tokio::fs::canonicalize(&target.executable)
            .await
            .with_context(|| format!("Cannot resolve {}", target.executable.display()))?;
        ensure!(
            tokio::fs::metadata(&target.executable).await?.is_file(),
            "Configured executable is not a file"
        );
        ensure!(
            target.executable != source.artifact.executable
                || versions_match(&target.version, &source.artifact.version),
            "The configured upgrade executable is already serving a different version",
        );
        {
            let mut state = self.state.lock().await;
            ensure!(!*self.shutdown.borrow(), "Hosted service is shutting down");
            ensure!(
                state.active_identity.as_deref() == Some(source.identity.as_str()),
                "The relaunch source changed"
            );
            state.active_identity = None;
            if let Some(operation) = state.operations_mut(is_supervisor).get_mut(operation_id) {
                operation.status = "draining".into();
            }
        }
        self.stop_child(&source.identity, RELAUNCH_DRAIN_TIMEOUT)
            .await
            .context("Could not stop original hosted child")?;
        {
            let mut state = self.state.lock().await;
            if let Some(operation) = state.operations_mut(is_supervisor).get_mut(operation_id) {
                operation.status = "starting".into();
            }
        }
        let error = match self.launch_child(&target).await {
            Ok(child) => return Ok(child),
            Err(error) => error,
        };
        ensure!(
            !*self.shutdown.borrow(),
            "Replacement failed during hosted shutdown: {error:#}"
        );
        match self.launch_child(&source.artifact).await {
            Ok(child) => bail!("Replacement failed: {error:#}; original version {} is serving as PID {}", child.artifact.version, child.pid),
            Err(fallback) => bail!("Replacement failed: {error:#}; failed restoring the original version: {fallback:#}"),
        }
    }

    async fn stop_child(&self, identity: &str, grace: Duration) -> anyhow::Result<()> {
        let writer = self
            .state
            .lock()
            .await
            .children
            .get_mut(identity)
            .and_then(|slot| slot.control_writer.take());
        let deadline = Instant::now() + grace;
        if let Some(mut writer) = writer.filter(|_| !grace.is_zero()) {
            let _ = tokio::time::timeout_at(deadline, writer.write_all(SHUTDOWN_COMMAND)).await;
        }
        if self.reap_until(identity, deadline).await? {
            return Ok(());
        }
        if let Some(slot) = self.state.lock().await.children.get_mut(identity) {
            if slot.child.try_wait()?.is_none() {
                slot.child.start_kill()?;
            }
        }
        ensure!(
            self.reap_until(identity, Instant::now() + FORCE_REAP_TIMEOUT)
                .await?,
            "Hosted child did not exit after termination",
        );
        Ok(())
    }

    async fn reap_until(&self, identity: &str, deadline: Instant) -> std::io::Result<bool> {
        loop {
            {
                let mut state = self.state.lock().await;
                let Some(slot) = state.children.get_mut(identity) else {
                    return Ok(true);
                };
                if slot.child.try_wait()?.is_some() {
                    state.children.remove(identity);
                    return Ok(true);
                }
            }
            if Instant::now() >= deadline {
                return Ok(false);
            }
            sleep(PROCESS_POLL_INTERVAL).await;
        }
    }

    pub(super) async fn terminate_all_children(&self) {
        let identities: Vec<_> = self.state.lock().await.children.keys().cloned().collect();
        for identity in identities {
            if let Err(error) = self.stop_child(&identity, HOST_DRAIN_TIMEOUT).await {
                tracing::error!(%identity, %error, "Could not shut down hosted child");
            }
        }
    }
}

pub(super) fn versions_match(expected: &str, observed: &str) -> bool {
    match (
        parse_stable_version(expected),
        parse_stable_version(observed),
    ) {
        (Ok(expected), Ok(observed)) => compare_versions(&expected, &observed).is_eq(),
        _ => false,
    }
}
