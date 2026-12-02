use std::collections::BTreeMap;
use std::net::Ipv4Addr;
use std::path::PathBuf;
use std::time::Duration;

use rand::RngCore;
use serde::{Deserialize, Serialize};
use subtle::ConstantTimeEq;
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::Mutex;
use tokio::time::timeout;
use xf_process::job_object_win::ChildOutput;
use xf_process::job_object_win::worker_spawn::{PendingAdapterJob, WorkerSpawnRequest};
use xf_process::{JobBoundChild, RawProcessSpawn};
use xf_protocol::{FrameEnvelope, FrameTransport, FrameType, ProtocolError};

use crate::RuntimeError;

const WORKER_CONNECT_ENV: &str = "XF_WORKER_CONNECT";
pub const LOCAL_WORKER_COMMAND: &str = "worker-host";

#[derive(Clone)]
pub struct WorkerArtifact {
    pub executable: PathBuf,
    pub version: String,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct WorkerIdentity {
    pub incarnation: String,
    pub pid: u32,
    pub version: String,
}

#[derive(Serialize, Deserialize)]
struct ConnectConfig {
    port: u16,
    token: String,
}

#[derive(Serialize, Deserialize)]
struct WorkerHello {
    token: String,
    pid: u32,
    version: String,
}

#[derive(Deserialize, Serialize)]
#[serde(untagged)]
enum AdapterSpawnReply {
    Captured { pid: u32 },
    Legacy(Result<u32, String>),
}

struct ActiveWorker {
    child: JobBoundChild,
    transport: FrameTransport,
    identity: WorkerIdentity,
}

struct WorkerSlot {
    artifact: WorkerArtifact,
    active: Option<ActiveWorker>,
}

/// Local model-launch authority. Adapter Jobs and inference sockets stay owned by the API
/// so Worker replacement keeps the same live model processes and established streams.
pub struct LocalWorker {
    slot: Mutex<WorkerSlot>,
    command_timeout: Duration,
    reap_timeout_ms: u64,
}

impl LocalWorker {
    pub fn new(artifact: WorkerArtifact, timeout_ms: u64, reap_timeout_ms: u64) -> Self {
        Self {
            slot: Mutex::new(WorkerSlot {
                artifact,
                active: None,
            }),
            command_timeout: Duration::from_millis(timeout_ms),
            reap_timeout_ms,
        }
    }

    pub async fn identity(&self) -> Result<WorkerIdentity, RuntimeError> {
        let mut slot = self.slot.lock().await;
        self.ensure_worker(&mut slot).await?;
        Ok(slot.active.as_ref().unwrap().identity.clone())
    }

    pub async fn software_version(&self) -> String {
        self.slot.lock().await.artifact.version.clone()
    }

    async fn ensure_worker(&self, slot: &mut WorkerSlot) -> Result<(), RuntimeError> {
        if let Some(active) = &slot.active {
            if active.child.try_exit_code()?.is_none() {
                return Ok(());
            }
        }
        slot.active = Some(self.start_worker(&slot.artifact).await?);
        Ok(())
    }

    async fn start_worker(&self, artifact: &WorkerArtifact) -> Result<ActiveWorker, RuntimeError> {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await?;
        let cfg = ConnectConfig {
            port: listener.local_addr()?.port(),
            token: new_nonce(),
        };
        // Winsock provider paths can contain %SystemRoot%. Keep Windows' runtime
        // location without inheriting the API's credentials or hosted controller token.
        let mut env = BTreeMap::new();
        if let Ok(root) = std::env::var("SystemRoot") {
            env.insert("SystemRoot".into(), root);
        }
        env.insert(
            WORKER_CONNECT_ENV.into(),
            serde_json::to_string(&cfg).map_err(ProtocolError::from)?,
        );
        let child = JobBoundChild::spawn(&RawProcessSpawn {
            executable: artifact.executable.clone(),
            args: vec![LOCAL_WORKER_COMMAND.into()],
            current_dir: None,
            env,
        })?;
        let established = async {
            let (socket, _) = listener.accept().await?;
            let mut transport = FrameTransport::new(socket);
            let frame = transport.recv().await?;
            check_frame(&frame, FrameType::Hello)?;
            let hello: WorkerHello = frame.decode_json()?;
            if !bool::from(cfg.token.as_bytes().ct_eq(hello.token.as_bytes()))
                || child.pid() != hello.pid
                || child.try_exit_code()?.is_some()
                || artifact.version != hello.version
            {
                return Err(invalid(
                    "Local Worker reported an unexpected identity or version",
                ));
            }
            transport
                .send(&FrameEnvelope::json(FrameType::HelloAck, 0, &())?)
                .await?;
            check_frame(&transport.recv().await?, FrameType::Pong)?;
            Ok((transport, hello))
        };
        let exited = async {
            loop {
                if let Some(code) = child.try_exit_code()? {
                    return Err(invalid(&format!(
                        "Local Worker exited before handshake (exit code {code})"
                    )));
                }
                tokio::time::sleep(Duration::from_millis(25)).await;
            }
        };
        let (transport, hello) = tokio::select! {
            outcome = timeout(self.command_timeout, established) => {
                outcome.map_err(|_| RuntimeError::Timeout("local Worker handshake"))??
            }
            outcome = exited => outcome?,
        };
        let identity = WorkerIdentity {
            incarnation: new_nonce(),
            pid: hello.pid,
            version: hello.version,
        };
        Ok(ActiveWorker {
            child,
            transport,
            identity,
        })
    }

    pub async fn relaunch(
        &self,
        source: &WorkerIdentity,
        target: Option<WorkerArtifact>,
    ) -> Result<WorkerIdentity, RuntimeError> {
        let mut slot = self.slot.lock().await;
        self.ensure_worker(&mut slot).await?;
        if slot.active.as_ref().unwrap().identity.incarnation != source.incarnation {
            return Err(invalid(
                "Local Worker incarnation changed before replacement",
            ));
        }
        let artifact = target.unwrap_or_else(|| slot.artifact.clone());
        let replacement = self.start_worker(&artifact).await?;
        let identity = replacement.identity.clone();
        let old = slot.active.take().unwrap();
        let reap_timeout_ms = self.reap_timeout_ms;
        // The old transport is disconnected before waiting on its kernel Job. New launches
        // still wait on this slot until the old generation has exited or cleanup has failed.
        let retirement = tokio::task::spawn_blocking(move || {
            drop(old.transport);
            old.child.shutdown_and_wait_job_empty(0, reap_timeout_ms)
        })
        .await
        .map_err(|_| invalid("Local Worker cleanup task failed"))?;
        if let Err(error) = retirement.and_then(|_| {
            if replacement.child.try_exit_code()?.is_some() {
                Err(xf_process::ProcessError::InvalidSpec(
                    "Replacement Worker exited during handoff".into(),
                ))
            } else {
                Ok(())
            }
        }) {
            drop(replacement);
            // Keep the previous artifact selected so subsequent launches also retry it
            // if recovery itself cannot start a new Worker immediately.
            return match self.ensure_worker(&mut slot).await {
                Ok(()) => Err(error.into()),
                Err(recovery) => Err(invalid(&format!(
                    "Worker handoff failed: {error}. Recovery failed: {recovery}"
                ))),
            };
        }
        slot.active = Some(replacement);
        slot.artifact = artifact;
        Ok(identity)
    }

    pub(crate) async fn spawn_adapter(
        &self,
        spec: RawProcessSpawn,
    ) -> Result<(JobBoundChild, ChildOutput), RuntimeError> {
        let mut slot = self.slot.lock().await;
        self.ensure_worker(&mut slot).await?;
        let job = PendingAdapterJob::new()?;
        // Fail closed on cancellation or interrupted IPC. Dropping the taken Worker closes
        // its Job and any handles duplicated into it. Healthy pre-existing models are separate.
        let mut worker = slot.active.take().unwrap();
        let request = job.request(&worker.child, spec)?;
        let reply = timeout(self.command_timeout, async {
            worker
                .transport
                .send(&FrameEnvelope::json(FrameType::Invoke, 0, &request)?)
                .await?;
            let frame = worker.transport.recv().await?;
            check_frame(&frame, FrameType::End)?;
            Ok::<AdapterSpawnReply, RuntimeError>(frame.decode_json()?)
        })
        .await
        .map_err(|_| RuntimeError::Timeout("local Worker adapter spawn"))??;
        let adapter = match reply {
            AdapterSpawnReply::Captured { pid } => {
                let adapter = job.adopt(pid)?;
                let ack = FrameEnvelope::json(FrameType::Pong, 0, &())?;
                timeout(self.command_timeout, worker.transport.send(&ack))
                    .await
                    .map_err(|_| RuntimeError::Timeout("local Worker adapter adoption"))??;
                adapter
            }
            AdapterSpawnReply::Legacy(Ok(pid)) => job.adopt(pid)?,
            AdapterSpawnReply::Legacy(Err(message)) => {
                slot.active = Some(worker);
                return Err(RuntimeError::RemoteError {
                    code: "adapter_spawn".into(),
                    message,
                });
            }
        };
        slot.active = Some(worker);
        Ok(adapter)
    }
}

pub async fn run_local_worker(version: &str) -> Result<(), RuntimeError> {
    let raw =
        std::env::var(WORKER_CONNECT_ENV).map_err(|_| invalid("Missing local Worker channel"))?;
    let cfg: ConnectConfig = serde_json::from_str(&raw).map_err(ProtocolError::from)?;
    let stream = TcpStream::connect((Ipv4Addr::LOCALHOST, cfg.port)).await?;
    let mut transport = FrameTransport::new(stream);
    let hello = WorkerHello {
        token: cfg.token,
        pid: std::process::id(),
        version: version.into(),
    };
    transport
        .send(&FrameEnvelope::json(FrameType::Hello, 0, &hello)?)
        .await?;
    check_frame(&transport.recv().await?, FrameType::HelloAck)?;
    transport
        .send(&FrameEnvelope::json(FrameType::Pong, 0, &())?)
        .await?;
    loop {
        let frame = match transport.recv().await {
            Ok(frame) => frame,
            Err(ProtocolError::UnexpectedEof) => return Ok(()),
            Err(err) => return Err(err.into()),
        };
        check_frame(&frame, FrameType::Invoke)?;
        let request: WorkerSpawnRequest = frame.decode_json()?;
        // Only the server's private control channel can send this request. It duplicates
        // exactly two non-inheritable handles into this live Worker per invocation.
        let captures_output = request.captures_output();
        match unsafe { request.spawn() } {
            Ok((process, pid)) if captures_output => {
                let reply = AdapterSpawnReply::Captured { pid };
                transport.send(&FrameEnvelope::json(FrameType::End, 0, &reply)?).await?;
                // Preserve the PID even when Python exits before the API opens its handle.
                check_frame(&transport.recv().await?, FrameType::Pong)?;
                drop(process);
            }
            result => {
                let reply = AdapterSpawnReply::Legacy(
                    result.map(|(_process, pid)| pid).map_err(|error| error.to_string()),
                );
                transport.send(&FrameEnvelope::json(FrameType::End, 0, &reply)?).await?;
            }
        }
    }
}

fn check_frame(frame: &FrameEnvelope, ty: FrameType) -> Result<(), RuntimeError> {
    if frame.frame_type != ty || frame.request_seq != 0 || frame.is_binary() {
        return Err(invalid("Invalid local Worker frame"));
    }
    Ok(())
}

fn new_nonce() -> String {
    let mut bytes = [0u8; 24];
    rand::thread_rng().fill_bytes(&mut bytes);
    hex::encode(bytes)
}

fn invalid(message: &str) -> RuntimeError {
    RuntimeError::GenerationInvalidated(message.into())
}
