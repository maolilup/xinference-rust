use std::net::SocketAddr;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use rand::RngCore;
use serde_json::{json, Value};
use thiserror::Error;
use tokio::net::TcpListener;
use tokio::time::timeout;
use xf_config::{AbiBaseConfig, IpcRuntimeConfig};
use xf_process::{
    build_adapter_spawn_spec, AdapterLaunchConfig, JobBoundChild, JobShutdownSummary, ProcessError,
    ResolvedVenv,
};
use xf_protocol::{
    CancelAckPayload, CancelRequest, ChannelRole, EndPayload, ErrorPayload, FrameEnvelope,
    FrameTransport, FrameType, GenerationInvalidatedPayload, HelloAckPayload, HelloPayload,
    InvokeRequest, ProtocolError, RequestSeqGenerator,
};

use crate::hello_validator::{validate_hello, HelloExpectation, HelloValidationError};
use crate::local_worker::LocalWorker;
use crate::worker_diagnostics::WorkerDiagnostics;

#[derive(Debug, Error)]
pub enum RuntimeError {
    #[error("process error: {0}")]
    Process(#[from] ProcessError),
    #[error("protocol error: {0}")]
    Protocol(#[from] ProtocolError),
    #[error("HELLO validation failed: {0}")]
    HelloValidation(#[from] HelloValidationError),
    #[error("timed out waiting for `{0}`")]
    Timeout(&'static str),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("unexpected frame type {0:?}")]
    UnexpectedFrame(FrameType),
    #[error("unexpected frame sequence: expected {expected}, got {actual}")]
    UnexpectedFrameSeq { expected: u64, actual: u64 },
    #[error("adapter returned error [{code}]: {message}")]
    RemoteError { code: String, message: String },
    #[error("generation invalidated: {0}")]
    GenerationInvalidated(String),
}

impl RuntimeError {
    pub(crate) fn diagnostic_kind(&self) -> &'static str {
        match self {
            Self::Process(_) => "process",
            Self::Protocol(_) | Self::UnexpectedFrame(_) | Self::UnexpectedFrameSeq { .. } => "protocol",
            Self::HelloValidation(_) => "hello_validation",
            Self::Timeout(_) => "timeout",
            Self::Io(_) => "io",
            Self::RemoteError { .. } => "adapter_error",
            Self::GenerationInvalidated(_) => "generation_invalidated",
        }
    }
}

#[derive(Debug, Clone)]
pub struct ReplicaStartOptions {
    pub runtime_id: String,
    pub generation: u64,
    pub venv: ResolvedVenv,
    pub abi_config: AbiBaseConfig,
    pub xinference_home: PathBuf,
    pub cuda_visible_devices: Option<String>,
    pub adapter_mode: String,
    pub require_xinference_v420: bool,
    pub ipc: IpcRuntimeConfig,
}

/// Active dual-channel (independent Control + Data TCP) session owning a Job-bound `xf_adapter` child.
pub struct DualChannelSession {
    runtime_id: String,
    generation: u64,
    child: JobBoundChild,
    control: FrameTransport,
    data: FrameTransport,
    hello: HelloPayload,
    seq_gen: RequestSeqGenerator,
    shutdown_grace_ms: u64,
}

impl DualChannelSession {
    pub async fn start(opts: ReplicaStartOptions) -> Result<Self, RuntimeError> {
        Self::start_with_settings(opts, None).await
    }

    pub async fn start_with_settings(
        opts: ReplicaStartOptions,
        system_settings: Option<&xf_store::SystemSettings>,
    ) -> Result<Self, RuntimeError> {
        Self::start_with_worker(opts, system_settings, None, None).await
    }

    pub(crate) async fn start_with_worker(
        opts: ReplicaStartOptions,
        system_settings: Option<&xf_store::SystemSettings>,
        telemetry: Option<&xf_store::SystemSettingsStore>,
        local_worker: Option<&LocalWorker>,
    ) -> Result<Self, RuntimeError> {
        let control_listener = TcpListener::bind("127.0.0.1:0").await?;
        let data_listener = TcpListener::bind("127.0.0.1:0").await?;
        let control_addr: SocketAddr = control_listener.local_addr()?;
        let data_addr: SocketAddr = data_listener.local_addr()?;

        let mut tok_bytes = [0u8; 24];
        rand::thread_rng().fill_bytes(&mut tok_bytes);
        let hello_token = hex::encode(tok_bytes);

        let launch_cfg = AdapterLaunchConfig {
            runtime_id: opts.runtime_id.clone(),
            model_uid: Some(opts.runtime_id.clone()),
            generation: opts.generation,
            hello_token: hello_token.clone(),
            control_addr,
            data_addr,
            xinference_home: opts.xinference_home.clone(),
            writable_cache_dir: opts.abi_config.writable_cache_dir.clone(),
            cuda_visible_devices: opts.cuda_visible_devices.clone(),
            adapter_mode: opts.adapter_mode.clone(),
            ipc: opts.ipc.clone(),
        };
        std::fs::create_dir_all(&opts.xinference_home)?;
        let mut spawn_spec = build_adapter_spawn_spec(&opts.venv, &opts.abi_config, &launch_cfg);
        if let Some(ss) = system_settings {
            ss.apply_to_env_map(&mut spawn_spec.env);
        }
        if let Some(ss) = telemetry {
            ss.apply_observability_env(&mut spawn_spec.env);
        }
        let diagnostics =
            WorkerDiagnostics::new("model_adapter", &opts.runtime_id, Some(opts.generation));
        let child = match local_worker {
            Some(worker) => {
                let (child, output) = worker.spawn_adapter(spawn_spec).await.inspect_err(|error| {
                    diagnostics.event("spawn", "failed", error.diagnostic_kind(), None);
                })?;
                diagnostics.attach(&child, output);
                child
            }
            None => diagnostics.spawn(&spawn_spec)?,
        };
        diagnostics.event("hello", "started", "none", None);

        let hello_deadline = Duration::from_millis(opts.ipc.hello_timeout_ms);
        let allowed_roots: Vec<String> = opts
            .venv
            .abi_base_paths
            .iter()
            .map(|p| p.to_string_lossy().into_owned())
            .collect();

        let ctrl_exp = HelloExpectation {
            expected_token: hello_token.clone(),
            expected_runtime_id: opts.runtime_id.clone(),
            expected_generation: opts.generation,
            expected_role: ChannelRole::Control,
            expected_venv_root: Some(opts.venv.venv_root.to_string_lossy().into_owned()),
            expected_abi: opts.venv.python_abi.clone(),
            require_xinference_v420: opts.require_xinference_v420,
            allowed_xinference_roots: allowed_roots.clone(),
        };
        let data_exp = HelloExpectation {
            expected_token: hello_token,
            expected_runtime_id: opts.runtime_id.clone(),
            expected_generation: opts.generation,
            expected_role: ChannelRole::Data,
            expected_venv_root: Some(opts.venv.venv_root.to_string_lossy().into_owned()),
            expected_abi: opts.venv.python_abi.clone(),
            require_xinference_v420: opts.require_xinference_v420,
            allowed_xinference_roots: allowed_roots,
        };

        let (ctrl_res, data_res) = tokio::join!(
            accept_and_verify_hello(&control_listener, &ctrl_exp, hello_deadline),
            accept_and_verify_hello(&data_listener, &data_exp, hello_deadline),
        );

        let ((control, hello), (data, _data_hello)) = ctrl_res
            .and_then(|control| data_res.map(|data| (control, data)))
            .inspect_err(|error| {
                diagnostics.event("hello", "failed", error.diagnostic_kind(), None);
            })?;
        diagnostics.event("hello", "succeeded", "none", None);

        Ok(Self {
            runtime_id: opts.runtime_id,
            generation: opts.generation,
            child,
            control,
            data,
            hello,
            seq_gen: RequestSeqGenerator::new(),
            shutdown_grace_ms: opts.ipc.shutdown_grace_ms,
        })
    }

    pub fn runtime_id(&self) -> &str {
        &self.runtime_id
    }

    pub fn generation(&self) -> u64 {
        self.generation
    }

    pub fn child_pid(&self) -> u32 {
        self.child.pid()
    }

    pub fn active_job_processes(&self) -> Result<u32, RuntimeError> {
        Ok(self.child.active_process_count()?)
    }

    pub fn hello_report(&self) -> &HelloPayload {
        &self.hello
    }

    pub fn allocate_seq(&self) -> u64 {
        self.seq_gen.allocate()
    }

    pub async fn send_invoke(
        &mut self,
        request_seq: u64,
        method: &str,
        params: Value,
    ) -> Result<(), RuntimeError> {
        let req = InvokeRequest {
            method: method.to_string(),
            params,
        };
        let frame = FrameEnvelope::json(FrameType::Invoke, request_seq, &req)?;
        self.data.send(&frame).await?;
        Ok(())
    }

    pub async fn recv_data_frame(&mut self, wait: Duration) -> Result<FrameEnvelope, RuntimeError> {
        timeout(wait, self.data.recv())
            .await
            .map_err(|_| RuntimeError::Timeout("data_frame"))?
            .map_err(RuntimeError::from)
    }

    /// Unary RPC helper allocating a fresh monotonic `request_seq`.
    pub async fn invoke_unary(
        &mut self,
        method: &str,
        params: Value,
        wait: Duration,
    ) -> Result<Value, RuntimeError> {
        let seq = self.allocate_seq();
        self.invoke_unary_with_seq(seq, method, params, wait).await
    }

    /// Send `INVOKE(request_seq)` and wait for the matching response frame with `frame.request_seq == request_seq`.
    ///
    /// Stale frames belonging to an earlier timed-out/cancelled request (`frame.request_seq < request_seq`,
    /// when `request_seq > 0`) are logged and discarded rather than leaking into the current caller.
    pub async fn invoke_unary_with_seq(
        &mut self,
        request_seq: u64,
        method: &str,
        params: Value,
        wait: Duration,
    ) -> Result<Value, RuntimeError> {
        self.send_invoke(request_seq, method, params).await?;
        let deadline = Instant::now() + wait;
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(RuntimeError::Timeout("data_frame"));
            }
            let frame = self.recv_data_frame(remaining).await?;
            if frame.request_seq != request_seq {
                if request_seq > 0 && frame.request_seq > 0 && frame.request_seq < request_seq {
                    tracing::warn!(
                        "Discarding stale data frame {:?} for seq={} while waiting for seq={}",
                        frame.frame_type,
                        frame.request_seq,
                        request_seq
                    );
                    continue;
                }
                return Err(RuntimeError::UnexpectedFrameSeq {
                    expected: request_seq,
                    actual: frame.request_seq,
                });
            }
            match frame.frame_type {
                FrameType::End => {
                    let end: EndPayload = frame.decode_json()?;
                    return Ok(end.result);
                }
                FrameType::Error => {
                    let err: ErrorPayload = frame.decode_json()?;
                    return Err(RuntimeError::RemoteError {
                        code: err.code,
                        message: err.message,
                    });
                }
                FrameType::Chunk => {
                    // Ignore intermediate chunks in unary mode while waiting for End/Error.
                    continue;
                }
                other => return Err(RuntimeError::UnexpectedFrame(other)),
            }
        }
    }

    /// Read adapter diagnostic counters & ledger state (uses seq=0 read-only path).
    pub async fn get_stats(&mut self) -> Result<Value, RuntimeError> {
        self.invoke_unary_with_seq(0, "get_stats", json!({}), Duration::from_secs(5))
            .await
    }

    /// Send `CANCEL(request_seq)` over the independent control channel and measure exact ACK RTT.
    pub async fn cancel(
        &mut self,
        request_seq: u64,
        reason: &str,
    ) -> Result<(CancelAckPayload, Duration), RuntimeError> {
        let t0 = Instant::now();
        let req = CancelRequest {
            reason: reason.to_string(),
        };
        let frame = FrameEnvelope::json(FrameType::Cancel, request_seq, &req)?;
        self.control.send(&frame).await?;

        let deadline = Duration::from_secs(5);
        loop {
            let reply = timeout(deadline, self.control.recv())
                .await
                .map_err(|_| RuntimeError::Timeout("cancel_ack"))??;
            match reply.frame_type {
                FrameType::CancelAck if reply.request_seq == request_seq => {
                    let ack: CancelAckPayload = reply.decode_json()?;
                    return Ok((ack, t0.elapsed()));
                }
                FrameType::GenerationInvalidated => {
                    let inv: GenerationInvalidatedPayload = reply.decode_json()?;
                    return Err(RuntimeError::GenerationInvalidated(inv.reason));
                }
                _ => continue,
            }
        }
    }

    /// Wait for a `GenerationInvalidated` frame on the control channel.
    pub async fn wait_generation_invalidated(
        &mut self,
        wait: Duration,
    ) -> Result<GenerationInvalidatedPayload, RuntimeError> {
        let reply = timeout(wait, self.control.recv())
            .await
            .map_err(|_| RuntimeError::Timeout("generation_invalidated"))??;
        match reply.frame_type {
            FrameType::GenerationInvalidated => Ok(reply.decode_json()?),
            other => Err(RuntimeError::UnexpectedFrame(other)),
        }
    }

    /// Graceful shutdown followed by kernel-verified whole-Job process-tree exit (`ActiveProcesses == 0`).
    /// Propagates any `TerminateJobObject` error or non-empty Job failure.
    pub async fn shutdown(mut self) -> Result<JobShutdownSummary, RuntimeError> {
        if let Ok(frame) = FrameEnvelope::json(FrameType::Shutdown, 0, &json!({})) {
            let _ = self.control.send(&frame).await;
        }
        let summary = self
            .child
            .shutdown_and_wait_job_empty(self.shutdown_grace_ms, 5_000)?;
        Ok(summary)
    }

    /// Decompose a freshly handshaked session into its owned parts for multiplexed full-duplex I/O.
    pub(crate) fn into_parts(
        self,
    ) -> (
        String,
        u64,
        JobBoundChild,
        FrameTransport,
        FrameTransport,
        HelloPayload,
        RequestSeqGenerator,
        u64,
    ) {
        (
            self.runtime_id,
            self.generation,
            self.child,
            self.control,
            self.data,
            self.hello,
            self.seq_gen,
            self.shutdown_grace_ms,
        )
    }
}

async fn accept_and_verify_hello(
    listener: &TcpListener,
    exp: &HelloExpectation,
    deadline: Duration,
) -> Result<(FrameTransport, HelloPayload), RuntimeError> {
    let (stream, _peer) = timeout(deadline, listener.accept())
        .await
        .map_err(|_| RuntimeError::Timeout("channel_accept"))??;
    let mut transport = FrameTransport::new(stream);
    let hello_frame = timeout(deadline, transport.recv())
        .await
        .map_err(|_| RuntimeError::Timeout("hello_frame"))??;
    if hello_frame.frame_type != FrameType::Hello {
        return Err(RuntimeError::UnexpectedFrame(hello_frame.frame_type));
    }
    let hello: HelloPayload = hello_frame.decode_json()?;
    match validate_hello(&hello, exp) {
        Ok(()) => {
            let ack = FrameEnvelope::json(
                FrameType::HelloAck,
                0,
                &HelloAckPayload {
                    accepted: true,
                    reason: None,
                },
            )?;
            transport.send(&ack).await?;
            Ok((transport, hello))
        }
        Err(err) => {
            if let Ok(nack) = FrameEnvelope::json(
                FrameType::HelloAck,
                0,
                &HelloAckPayload {
                    accepted: false,
                    reason: Some(err.to_string()),
                },
            ) {
                let _ = transport.send(&nack).await;
            }
            Err(RuntimeError::HelloValidation(err))
        }
    }
}
