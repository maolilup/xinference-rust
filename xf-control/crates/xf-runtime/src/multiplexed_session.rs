use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use bytes::Bytes;
use serde_json::{json, Value};
use tokio::sync::{mpsc, oneshot, watch, Notify};
use tokio::time::timeout;
use xf_config::ModelLoadTimeouts;
use xf_process::{JobBoundChild, JobShutdownSummary};
use xf_protocol::{
    CancelAckPayload, CancelRequest, EndPayload, ErrorPayload, FrameEnvelope, FrameType,
    GenerationInvalidatedPayload, HelloPayload, InvokeRequest, RequestSeqGenerator,
};

use crate::dual_channel_session::{DualChannelSession, ReplicaStartOptions, RuntimeError};
use crate::model_load_deadline::ModelLoadDeadline;
use crate::worker_progress::InferenceProgress;

/// Stream event demultiplexed from the data channel for a specific `request_seq`.
#[derive(Debug, Clone)]
pub enum StreamEvent {
    ChunkJson(Value),
    ChunkBinary(Bytes),
    End(Value),
    Error { code: String, message: String },
    GenerationInvalidated(String),
}

struct StreamSlot {
    tx: mpsc::Sender<StreamEvent>,
    overflowed: Arc<AtomicBool>,
}

struct CancelWaiter {
    sender: Option<oneshot::Sender<Result<CancelAckPayload, String>>>,
}

struct DemuxState {
    in_flight: HashMap<u64, StreamSlot>,
    pending_responses: HashSet<u64>,
    retiring: bool,
    cancel_waiters: HashMap<u64, CancelWaiter>,
    invalidated_reason: Option<String>,
}

struct CancelWaitGuard<'a> {
    demux: &'a Mutex<DemuxState>,
    request_seq: u64,
}

impl Drop for CancelWaitGuard<'_> {
    fn drop(&mut self) {
        self.demux.lock().unwrap().cancel_waiters.remove(&self.request_seq);
    }
}

/// Guaranteed-delivery priority lane for explicit interrupts, stream drop and slow consumers.
/// Deduplicate queued frames by `request_seq` so a full regular control queue cannot block cancellation.
struct ControlCancelLane {
    queue: Mutex<VecDeque<(u64, FrameEnvelope)>>,
    enqueued_seqs: Mutex<HashSet<u64>>,
    notify: Notify,
}

impl ControlCancelLane {
    fn new() -> Self {
        Self {
            queue: Mutex::new(VecDeque::new()),
            enqueued_seqs: Mutex::new(HashSet::new()),
            notify: Notify::new(),
        }
    }

    fn enqueue_cancel(&self, request_seq: u64, reason: &str) {
        if request_seq == 0 {
            return;
        }
        let Ok(frame) = FrameEnvelope::json(
            FrameType::Cancel,
            request_seq,
            &CancelRequest {
                reason: reason.to_string(),
            },
        ) else {
            return;
        };
        self.enqueue_frame(frame);
    }

    fn enqueue_frame(&self, frame: FrameEnvelope) {
        let request_seq = frame.request_seq;
        let newly_inserted = self.enqueued_seqs.lock().unwrap().insert(request_seq);
        if newly_inserted {
            self.queue.lock().unwrap().push_back((request_seq, frame));
            self.notify.notify_one();
        }
    }

    async fn next_cancel(&self) -> FrameEnvelope {
        loop {
            let notified = self.notify.notified();
            if let Some((seq, frame)) = self.queue.lock().unwrap().pop_front() {
                self.enqueued_seqs.lock().unwrap().remove(&seq);
                return frame;
            }
            notified.await;
        }
    }
}

/// Active per-request stream handle. Dropping it before terminal completion automatically
/// enqueues `CANCEL(request_seq)` onto the guaranteed-delivery Control cancel lane.
pub struct MultiplexedStream {
    request_seq: u64,
    rx: mpsc::Receiver<StreamEvent>,
    overflowed: Arc<AtomicBool>,
    overflow_reported: bool,
    cancel_lane: Arc<ControlCancelLane>,
    demux: Arc<Mutex<DemuxState>>,
    finished: bool,
    inference_progress: Option<InferenceProgress>,
}

impl MultiplexedStream {
    pub fn request_seq(&self) -> u64 {
        self.request_seq
    }

    pub async fn next_event(&mut self) -> Option<StreamEvent> {
        let event = match self.rx.recv().await {
            Some(event) => {
                if matches!(
                    event,
                    StreamEvent::End(_)
                        | StreamEvent::Error { .. }
                        | StreamEvent::GenerationInvalidated(_)
                ) {
                    self.finished = true;
                }
                Some(event)
            }
            None => {
                self.finished = true;
                if self.overflowed.load(Ordering::SeqCst) && !self.overflow_reported {
                    self.overflow_reported = true;
                    Some(StreamEvent::Error {
                        code: "slow_consumer_overflow".to_string(),
                        message: format!(
                            "Stream request_seq={} exceeded bounded receive queue and was evicted to protect sibling requests",
                            self.request_seq
                        ),
                    })
                } else {
                    None
                }
            }
        };
        if let Some(progress) = &mut self.inference_progress {
            progress.observe(event.as_ref());
        }
        event
    }

    pub async fn next_event_timeout(
        &mut self,
        wait: Duration,
    ) -> Result<Option<StreamEvent>, RuntimeError> {
        timeout(wait, self.next_event()).await.map_err(|_| self.data_timeout())
    }

    pub(crate) fn data_timeout(&mut self) -> RuntimeError {
        if let Some(progress) = &mut self.inference_progress {
            progress.finish("timed_out");
        }
        RuntimeError::Timeout("data_frame")
    }

    /// Explicitly mark finished without sending a drop-cancel (e.g., caller already sent CANCEL).
    pub fn disarm_drop_cancel(&mut self) {
        self.finished = true;
    }
}

impl Drop for MultiplexedStream {
    fn drop(&mut self) {
        {
            let mut st = self.demux.lock().unwrap();
            st.in_flight.remove(&self.request_seq);
        }
        if !self.finished && self.request_seq > 0 {
            self.cancel_lane
                .enqueue_cancel(self.request_seq, "client_stream_dropped");
        }
    }
}

/// Full-duplex multiplexed dual-channel session supporting concurrent `INVOKE` streams,
/// non-blocking per-stream backpressure isolation, guaranteed-delivery Control `CANCEL`,
/// and whole-Job shutdown.
pub struct MultiplexedSession {
    runtime_id: String,
    generation: u64,
    child: Mutex<Option<JobBoundChild>>,
    child_pid: u32,
    hello: HelloPayload,
    seq_gen: RequestSeqGenerator,
    shutdown_grace_ms: u64,
    per_stream_bound: usize,
    data_tx: mpsc::Sender<FrameEnvelope>,
    control_tx: mpsc::Sender<FrameEnvelope>,
    cancel_lane: Arc<ControlCancelLane>,
    demux: Arc<Mutex<DemuxState>>,
    invalidation_rx: watch::Receiver<Option<String>>,
}

impl MultiplexedSession {
    pub async fn start(opts: ReplicaStartOptions) -> Result<Arc<Self>, RuntimeError> {
        Self::start_with_settings(opts, None).await
    }

    pub async fn start_with_settings(
        opts: ReplicaStartOptions,
        system_settings: Option<&xf_store::SystemSettings>,
    ) -> Result<Arc<Self>, RuntimeError> {
        Self::start_with_worker(opts, system_settings, None, None).await
    }

    pub(crate) async fn start_with_worker(
        opts: ReplicaStartOptions,
        system_settings: Option<&xf_store::SystemSettings>,
        telemetry: Option<&xf_store::SystemSettingsStore>,
        local_worker: Option<&crate::local_worker::LocalWorker>,
    ) -> Result<Arc<Self>, RuntimeError> {
        let send_bound = opts.ipc.data_send_queue_bound.max(1);
        let recv_bound = opts.ipc.data_recv_queue_bound.max(1);
        let ctrl_bound = opts.ipc.control_queue_bound.max(1);
        let raw = DualChannelSession::start_with_worker(opts, system_settings, telemetry, local_worker).await?;
        Ok(Self::from_handshaked_with_bounds(
            raw, send_bound, recv_bound, ctrl_bound,
        ))
    }

    pub fn from_handshaked(
        raw: DualChannelSession,
        send_bound: usize,
        recv_bound: usize,
    ) -> Arc<Self> {
        Self::from_handshaked_with_bounds(raw, send_bound, recv_bound, 64)
    }

    pub fn from_handshaked_with_bounds(
        raw: DualChannelSession,
        send_bound: usize,
        recv_bound: usize,
        control_bound: usize,
    ) -> Arc<Self> {
        let (runtime_id, generation, child, control, data, hello, seq_gen, shutdown_grace_ms) =
            raw.into_parts();
        let child_pid = child.pid();
        let (mut ctrl_reader, mut ctrl_writer) = control.into_split();
        let (mut data_reader, mut data_writer) = data.into_split();

        let (data_tx, mut data_rx) = mpsc::channel::<FrameEnvelope>(send_bound.max(1));
        let (control_tx, mut control_rx) = mpsc::channel::<FrameEnvelope>(control_bound.max(1));
        let cancel_lane = Arc::new(ControlCancelLane::new());
        let (inv_tx, inv_rx) = watch::channel::<Option<String>>(None);

        let demux = Arc::new(Mutex::new(DemuxState {
            in_flight: HashMap::new(),
            pending_responses: HashSet::new(),
            retiring: false,
            cancel_waiters: HashMap::new(),
            invalidated_reason: None,
        }));

        // Control writer task: prioritizes guaranteed-delivery cancel lane ahead of control_rx
        let cancel_lane_writer = cancel_lane.clone();
        let demux_ctrl_w = demux.clone();
        let inv_tx_ctrl_w = inv_tx.clone();
        tokio::spawn(async move {
            loop {
                let frame = tokio::select! {
                    biased;
                    cancel_frame = cancel_lane_writer.next_cancel() => cancel_frame,
                    maybe_ctrl = control_rx.recv() => match maybe_ctrl {
                        Some(f) => f,
                        None => break,
                    },
                };
                if ctrl_writer.send(&frame).await.is_err() {
                    broadcast_invalidation(
                        &demux_ctrl_w,
                        &inv_tx_ctrl_w,
                        "control_channel_closed".to_string(),
                    );
                    break;
                }
            }
        });

        // Data writer task (explicit bounded queue backpressure)
        let demux_data_w = demux.clone();
        let inv_tx_data_w = inv_tx.clone();
        tokio::spawn(async move {
            while let Some(frame) = data_rx.recv().await {
                if data_writer.send(&frame).await.is_err() {
                    let reason =
                        resolve_data_close_reason(&demux_data_w, &inv_tx_data_w).await;
                    broadcast_invalidation(&demux_data_w, &inv_tx_data_w, reason);
                    break;
                }
            }
        });

        // Control reader task: routes CancelAck and broadcasts GenerationInvalidated immediately
        let demux_ctrl = demux.clone();
        let inv_tx_ctrl = inv_tx.clone();
        tokio::spawn(async move {
            loop {
                match ctrl_reader.recv().await {
                    Ok(frame) => match frame.frame_type {
                        FrameType::CancelAck => {
                            if let Ok(ack) = frame.decode_json::<CancelAckPayload>() {
                                let waiter = demux_ctrl
                                    .lock()
                                    .unwrap()
                                    .cancel_waiters
                                    .get_mut(&frame.request_seq)
                                    .and_then(|waiter| waiter.sender.take());
                                if let Some(tx) = waiter {
                                    let _ = tx.send(Ok(ack));
                                }
                            }
                        }
                        FrameType::GenerationInvalidated => {
                            let reason = frame
                                .decode_json::<GenerationInvalidatedPayload>()
                                .map(|p| p.reason)
                                .unwrap_or_else(|_| "generation_invalidated".to_string());
                            broadcast_invalidation(&demux_ctrl, &inv_tx_ctrl, reason);
                            break;
                        }
                        _ => {}
                    },
                    Err(_) => {
                        broadcast_invalidation(
                            &demux_ctrl,
                            &inv_tx_ctrl,
                            "control_channel_closed".to_string(),
                        );
                        break;
                    }
                }
            }
        });

        // Data reader demux task: strictly non-blocking `try_send` so a full slow-consumer
        // queue NEVER stalls frame dispatch for sibling multiplexed requests!
        let demux_data = demux.clone();
        let inv_tx_data = inv_tx.clone();
        let cancel_lane_data = cancel_lane.clone();
        tokio::spawn(async move {
            loop {
                match data_reader.recv().await {
                    Ok(frame) => {
                        let seq = frame.request_seq;
                        let ev = match frame.frame_type {
                            FrameType::Chunk => {
                                if frame.is_binary() {
                                    StreamEvent::ChunkBinary(frame.payload)
                                } else {
                                    match frame.decode_json::<Value>() {
                                        Ok(v) => StreamEvent::ChunkJson(v),
                                        Err(e) => StreamEvent::Error {
                                            code: "decode_error".into(),
                                            message: e.to_string(),
                                        },
                                    }
                                }
                            }
                            FrameType::End => match frame.decode_json::<EndPayload>() {
                                Ok(end) => StreamEvent::End(end.result),
                                Err(e) => StreamEvent::Error {
                                    code: "decode_error".into(),
                                    message: e.to_string(),
                                },
                            },
                            FrameType::Error => match frame.decode_json::<ErrorPayload>() {
                                Ok(err) => StreamEvent::Error {
                                    code: err.code,
                                    message: err.message,
                                },
                                Err(e) => StreamEvent::Error {
                                    code: "decode_error".into(),
                                    message: e.to_string(),
                                },
                            },
                            other => StreamEvent::Error {
                                code: "unexpected_frame".into(),
                                message: format!("Unexpected data frame {other:?}"),
                            },
                        };

                        let is_terminal = matches!(
                            ev,
                            StreamEvent::End(_)
                                | StreamEvent::Error { .. }
                                | StreamEvent::GenerationInvalidated(_)
                        );
                        let slot = {
                            let mut st = demux_data.lock().unwrap();
                            if is_terminal {
                                st.pending_responses.remove(&seq);
                                st.in_flight.remove(&seq)
                            } else {
                                st.in_flight.get(&seq).map(|s| StreamSlot {
                                    tx: s.tx.clone(),
                                    overflowed: s.overflowed.clone(),
                                })
                            }
                        };
                        if let Some(slot) = slot {
                            match slot.tx.try_send(ev) {
                                Ok(()) => {}
                                Err(mpsc::error::TrySendError::Full(_)) => {
                                    // Evict slow consumer immediately without blocking sibling streams;
                                    // mark overflow flag so receiver sees explicit error and notify worker via CANCEL.
                                    slot.overflowed.store(true, Ordering::SeqCst);
                                    demux_data.lock().unwrap().in_flight.remove(&seq);
                                    cancel_lane_data
                                        .enqueue_cancel(seq, "slow_consumer_overflow");
                                }
                                Err(mpsc::error::TrySendError::Closed(_)) => {
                                    demux_data.lock().unwrap().in_flight.remove(&seq);
                                    cancel_lane_data
                                        .enqueue_cancel(seq, "client_stream_dropped");
                                }
                            }
                        }
                    }
                    Err(_) => {
                        let reason =
                            resolve_data_close_reason(&demux_data, &inv_tx_data).await;
                        broadcast_invalidation(&demux_data, &inv_tx_data, reason);
                        break;
                    }
                }
            }
        });

        Arc::new(Self {
            runtime_id,
            generation,
            child: Mutex::new(Some(child)),
            child_pid,
            hello,
            seq_gen,
            shutdown_grace_ms,
            per_stream_bound: recv_bound.max(1),
            data_tx,
            control_tx,
            cancel_lane,
            demux,
            invalidation_rx: inv_rx,
        })
    }

    pub fn runtime_id(&self) -> &str {
        &self.runtime_id
    }

    pub fn generation(&self) -> u64 {
        self.generation
    }

    pub fn child_pid(&self) -> u32 {
        self.child_pid
    }

    pub fn hello_report(&self) -> &HelloPayload {
        &self.hello
    }

    pub fn allocate_seq(&self) -> u64 {
        self.seq_gen.allocate()
    }

    pub fn active_job_processes(&self) -> Result<u32, RuntimeError> {
        let guard = self.child.lock().unwrap();
        match guard.as_ref() {
            Some(c) => Ok(c.active_process_count()?),
            None => Ok(0),
        }
    }

    pub fn invalidation_reason(&self) -> Option<String> {
        self.demux.lock().unwrap().invalidated_reason.clone()
    }

    pub fn is_healthy(&self) -> bool {
        self.demux.lock().unwrap().invalidated_reason.is_none()
    }

    pub fn active_request_count(&self) -> usize {
        let st = self.demux.lock().unwrap();
        st.in_flight.len() + st.pending_responses.len()
    }

    pub async fn wait_generation_invalidated(&self, wait: Duration) -> Result<String, RuntimeError> {
        let mut rx = self.invalidation_rx.clone();
        if let Some(reason) = rx.borrow().clone() {
            return Ok(reason);
        }
        timeout(wait, async move {
            loop {
                if rx.changed().await.is_err() {
                    return Err(RuntimeError::GenerationInvalidated(
                        "control_channel_closed".into(),
                    ));
                }
                if let Some(reason) = rx.borrow().clone() {
                    return Ok(reason);
                }
            }
        })
        .await
        .map_err(|_| RuntimeError::Timeout("generation_invalidated"))?
    }

    pub async fn invoke_stream(
        &self,
        method: &str,
        params: Value,
    ) -> Result<MultiplexedStream, RuntimeError> {
        // Acquire bounded send queue permit BEFORE allocating `request_seq` or inserting
        // into `in_flight`, so caller cancellation while waiting for queue capacity leaves
        // zero sequence gap and zero leaked `in_flight` registration!
        let permit = self.reserve_data_slot().await?;
        self.commit_invoke_with_permit(permit, None, method, params)
    }

    pub async fn invoke_inference_stream(
        &self,
        model_uid: &str,
        method: &str,
        params: Value,
    ) -> Result<MultiplexedStream, RuntimeError> {
        let mut stream = self.invoke_stream(method, params).await?;
        self.track_inference(&mut stream, model_uid, method, false);
        Ok(stream)
    }

    pub(crate) fn track_inference(
        &self,
        stream: &mut MultiplexedStream,
        model_uid: &str,
        method: &str,
        reports_steps: bool,
    ) {
        stream.inference_progress = Some(InferenceProgress::start(
            model_uid,
            self.runtime_id(),
            method,
            self.generation(),
            stream.request_seq(),
            reports_steps,
        ));
    }

    pub async fn invoke_stream_with_seq(
        &self,
        request_seq: u64,
        method: &str,
        params: Value,
    ) -> Result<MultiplexedStream, RuntimeError> {
        let permit = self.reserve_data_slot().await?;
        self.commit_invoke_with_permit(permit, Some(request_seq), method, params)
    }

    pub(crate) async fn reserve_data_slot(&self) -> Result<mpsc::Permit<'_, FrameEnvelope>, RuntimeError> {
        self.data_tx.reserve().await.map_err(|_| {
            let reason = self
                .invalidation_reason()
                .unwrap_or_else(|| "data_channel_closed".into());
            RuntimeError::GenerationInvalidated(reason)
        })
    }

    pub(crate) fn commit_invoke_with_permit(
        &self,
        permit: mpsc::Permit<'_, FrameEnvelope>,
        request_seq: Option<u64>,
        method: &str,
        params: Value,
    ) -> Result<MultiplexedStream, RuntimeError> {
        let req = InvokeRequest {
            method: method.to_string(),
            params,
        };
        let (tx, rx) = mpsc::channel(self.per_stream_bound);
        let overflowed = Arc::new(AtomicBool::new(false));
        let request_seq = {
            let mut st = self.demux.lock().unwrap();
            if let Some(ref reason) = st.invalidated_reason {
                return Err(RuntimeError::GenerationInvalidated(reason.clone()));
            }
            if st.retiring && method != "unload_model" {
                return Err(RuntimeError::GenerationInvalidated("replica_retiring".into()));
            }
            let request_seq = request_seq.unwrap_or_else(|| self.allocate_seq());
            let frame = FrameEnvelope::json(FrameType::Invoke, request_seq, &req)?;
            st.pending_responses.insert(request_seq);
            st.in_flight.insert(
                request_seq,
                StreamSlot {
                    tx,
                    overflowed: overflowed.clone(),
                },
            );
            // Keep the send inside the admission boundary so retirement sees it.
            permit.send(frame);
            request_seq
        };

        Ok(MultiplexedStream {
            request_seq,
            rx,
            overflowed,
            overflow_reported: false,
            cancel_lane: self.cancel_lane.clone(),
            demux: self.demux.clone(),
            finished: false,
            inference_progress: None,
        })
    }

    pub(crate) fn begin_retirement(&self) {
        self.demux.lock().unwrap().retiring = true;
    }

    pub(crate) async fn wait_for_engine_responses(&self) {
        while !self.demux.lock().unwrap().pending_responses.is_empty() {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }

    pub async fn invoke_unary(
        &self,
        method: &str,
        params: Value,
        wait: Duration,
    ) -> Result<Value, RuntimeError> {
        let stream = self.invoke_stream(method, params).await?;
        self.drain_unary_stream(stream, wait, None, |_| {}).await
    }

    pub async fn invoke_inference_unary(
        &self,
        model_uid: &str,
        method: &str,
        params: Value,
        wait: Duration,
    ) -> Result<Value, RuntimeError> {
        let stream = self.invoke_inference_stream(model_uid, method, params).await?;
        self.drain_unary_stream(stream, wait, None, |_| {}).await
    }

    pub(crate) async fn invoke_model_load_reporting(
        &self,
        params: Value,
        timeouts: ModelLoadTimeouts,
        report: impl FnMut(&Value),
    ) -> Result<Value, RuntimeError> {
        let stream = self.invoke_stream("load_model", params).await?;
        let deadline = ModelLoadDeadline::new(Instant::now(), timeouts);
        self.drain_unary_stream(stream, timeouts.total, Some(deadline), report).await
    }

    pub async fn invoke_unary_with_seq(
        &self,
        request_seq: u64,
        method: &str,
        params: Value,
        wait: Duration,
    ) -> Result<Value, RuntimeError> {
        let stream = self
            .invoke_stream_with_seq(request_seq, method, params)
            .await?;
        self.drain_unary_stream(stream, wait, None, |_| {}).await
    }

    async fn drain_unary_stream(
        &self,
        mut stream: MultiplexedStream,
        wait: Duration,
        mut model_load: Option<ModelLoadDeadline>,
        mut report: impl FnMut(&Value),
    ) -> Result<Value, RuntimeError> {
        let deadline = Instant::now() + wait;
        loop {
            let now = Instant::now();
            let remaining = model_load.as_ref().map_or_else(
                || deadline.saturating_duration_since(now),
                |load| load.remaining(now),
            );
            let event = if remaining.is_zero() {
                Err(stream.data_timeout())
            } else {
                stream.next_event_timeout(remaining).await
            }.map_err(|error| match (&model_load, error) {
                (Some(load), RuntimeError::Timeout(_)) => RuntimeError::Timeout(load.timeout_stage()),
                (_, error) => error,
            })?;
            match event {
                Some(StreamEvent::ChunkJson(chunk)) => {
                    if let Some(load) = &mut model_load {
                        load.report(Instant::now(), &chunk);
                    }
                    report(&chunk);
                }
                Some(StreamEvent::ChunkBinary(_)) => {}
                Some(StreamEvent::End(v)) => return Ok(v),
                Some(StreamEvent::Error { code, message }) => {
                    return Err(RuntimeError::RemoteError { code, message });
                }
                Some(StreamEvent::GenerationInvalidated(reason)) => {
                    return Err(RuntimeError::GenerationInvalidated(reason));
                }
                None => {
                    let reason = self
                        .invalidation_reason()
                        .unwrap_or_else(|| "data_channel_closed".into());
                    return Err(RuntimeError::GenerationInvalidated(reason));
                }
            }
        }
    }

    pub async fn get_stats(&self) -> Result<Value, RuntimeError> {
        self.invoke_unary_with_seq(0, "get_stats", json!({}), Duration::from_secs(5))
            .await
    }

    pub async fn cancel(
        &self,
        request_seq: u64,
        reason: &str,
    ) -> Result<(CancelAckPayload, Duration), RuntimeError> {
        let t0 = Instant::now();
        let frame = FrameEnvelope::json(
            FrameType::Cancel,
            request_seq,
            &CancelRequest {
                reason: reason.to_string(),
            },
        )?;
        let (tx, rx) = oneshot::channel();
        {
            let mut st = self.demux.lock().unwrap();
            if let Some(ref inv) = st.invalidated_reason {
                return Err(RuntimeError::GenerationInvalidated(inv.clone()));
            }
            match st.cancel_waiters.entry(request_seq) {
                std::collections::hash_map::Entry::Occupied(_) => {
                    return Err(RuntimeError::RemoteError {
                        code: "cancel_pending".into(),
                        message: format!("Cancellation for request sequence {request_seq} is pending"),
                    });
                }
                std::collections::hash_map::Entry::Vacant(slot) => {
                    slot.insert(CancelWaiter { sender: Some(tx) });
                }
            }
        }
        let _guard = CancelWaitGuard {
            demux: &self.demux,
            request_seq,
        };
        self.cancel_lane.enqueue_frame(frame);

        let res = timeout(Duration::from_secs(5), rx)
            .await
            .map_err(|_| RuntimeError::Timeout("cancel_ack"))?
            .map_err(|_| RuntimeError::GenerationInvalidated("control_channel_closed".into()))?;
        match res {
            Ok(ack) => Ok((ack, t0.elapsed())),
            Err(inv) => Err(RuntimeError::GenerationInvalidated(inv)),
        }
    }

    /// Graceful shutdown followed by kernel-verified whole-Job `ActiveProcesses == 0` exit.
    pub async fn shutdown(&self) -> Result<JobShutdownSummary, RuntimeError> {
        if let Ok(frame) = FrameEnvelope::json(FrameType::Shutdown, 0, &json!({})) {
            let _ = self.control_tx.send(frame).await;
        }
        let maybe_child = self.child.lock().unwrap().take();
        let Some(child) = maybe_child else {
            return Ok(JobShutdownSummary {
                forced_terminate: false,
                active_processes_after: 0,
                wait_elapsed_ms: 0.0,
            });
        };
        let grace_ms = self.shutdown_grace_ms;
        let summary = tokio::task::spawn_blocking(move || {
            child.shutdown_and_wait_job_empty(grace_ms, 5_000)
        })
        .await
        .map_err(|e| RuntimeError::Io(std::io::Error::new(std::io::ErrorKind::Other, e)))??;
        Ok(summary)
    }
}

async fn resolve_data_close_reason(
    demux: &Arc<Mutex<DemuxState>>,
    inv_tx: &watch::Sender<Option<String>>,
) -> String {
    if let Some(existing) = demux.lock().unwrap().invalidated_reason.clone() {
        return existing;
    }
    let mut rx = inv_tx.subscribe();
    let _ = tokio::time::timeout(Duration::from_millis(50), async {
        let _ = rx.wait_for(|v| v.is_some()).await;
    })
    .await;
    demux
        .lock()
        .unwrap()
        .invalidated_reason
        .clone()
        .unwrap_or_else(|| "data_channel_closed".to_string())
}

fn broadcast_invalidation(
    demux: &Arc<Mutex<DemuxState>>,
    inv_tx: &watch::Sender<Option<String>>,
    reason: String,
) {
    let (streams, cancels) = {
        let mut st = demux.lock().unwrap();
        if st.invalidated_reason.is_none() {
            st.invalidated_reason = Some(reason.clone());
        }
        st.pending_responses.clear();
        let s: Vec<_> = st.in_flight.drain().map(|(_, s)| s).collect();
        let c: Vec<_> = st.cancel_waiters.drain().filter_map(|(_, waiter)| waiter.sender).collect();
        (s, c)
    };
    let _ = inv_tx.send(Some(reason.clone()));
    for slot in streams {
        let _ = slot
            .tx
            .try_send(StreamEvent::GenerationInvalidated(reason.clone()));
    }
    for tx in cancels {
        let _ = tx.send(Err(reason.clone()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn control_cancel_lane_delivers_when_control_channel_is_saturated() {
        let (control_tx, mut control_rx) = mpsc::channel::<FrameEnvelope>(1);
        // Saturate regular control queue completely
        let filler = FrameEnvelope::json(FrameType::Shutdown, 0, &json!({})).unwrap();
        control_tx.try_send(filler).unwrap();
        assert!(
            control_tx
                .try_send(FrameEnvelope::json(FrameType::Shutdown, 0, &json!({})).unwrap())
                .is_err(),
            "control_tx must be full"
        );

        let lane = Arc::new(ControlCancelLane::new());
        let demux = Arc::new(Mutex::new(DemuxState {
            in_flight: HashMap::new(),
            pending_responses: HashSet::new(),
            retiring: false,
            cancel_waiters: HashMap::new(),
            invalidated_reason: None,
        }));
        let (_tx, rx) = mpsc::channel(1);
        {
            let stream = MultiplexedStream {
                request_seq: 42,
                rx,
                overflowed: Arc::new(AtomicBool::new(false)),
                overflow_reported: false,
                cancel_lane: lane.clone(),
                demux: demux.clone(),
                finished: false,
                inference_progress: None,
            };
            drop(stream);
        }

        // Biased select in control writer delivers CANCEL ahead of saturated control_rx!
        let picked = tokio::select! {
            biased;
            f = lane.next_cancel() => f,
            Some(f) = control_rx.recv() => f,
        };
        assert_eq!(picked.frame_type, FrameType::Cancel);
        assert_eq!(picked.request_seq, 42);
        let req: CancelRequest = picked.decode_json().unwrap();
        assert_eq!(req.reason, "client_stream_dropped");
    }

    fn test_session(
        data_tx: mpsc::Sender<FrameEnvelope>,
        control_tx: mpsc::Sender<FrameEnvelope>,
    ) -> MultiplexedSession {
        let (_inv_tx, inv_rx) = watch::channel::<Option<String>>(None);
        MultiplexedSession {
            runtime_id: "unit-permit-test".into(),
            generation: 1,
            child: Mutex::new(None),
            child_pid: 0,
            hello: HelloPayload {
                token: String::new(),
                runtime_id: "unit-permit-test".into(),
                generation: 1,
                role: xf_protocol::ChannelRole::Control,
                pid: 0,
                python_version: "3.12.5".into(),
                python_abi: "3.12".into(),
                python_executable: String::new(),
                dont_write_bytecode: true,
                sys_prefix: String::new(),
                sys_exec_prefix: String::new(),
                sys_base_prefix: String::new(),
                sys_base_exec_prefix: String::new(),
                venv_root: None,
                skipped_pth_files: vec![],
                injected_abi_paths: vec![],
                xinference_file: None,
                xinference_version: None,
                xoscar_file: None,
                xoscar_version: None,
                native_modules: Default::default(),
            },
            seq_gen: RequestSeqGenerator::new(),
            shutdown_grace_ms: 500,
            per_stream_bound: 4,
            data_tx,
            control_tx,
            cancel_lane: Arc::new(ControlCancelLane::new()),
            demux: Arc::new(Mutex::new(DemuxState {
                in_flight: HashMap::new(),
                pending_responses: HashSet::new(),
                retiring: false,
                cancel_waiters: HashMap::new(),
                invalidated_reason: None,
            })),
            invalidation_rx: inv_rx,
        }
    }

    #[tokio::test]
    async fn model_load_reporting_survives_healthy_download_past_initialization_timeout() {
        let (data_tx, mut data_rx) = mpsc::channel(1);
        let (control_tx, _control_rx) = mpsc::channel(1);
        let session = test_session(data_tx, control_tx);
        let timeouts = ModelLoadTimeouts {
            initialization: Duration::from_millis(100),
            download_stall: Duration::from_secs(1),
            total: Duration::from_secs(2),
        };
        let adapt = async {
            let req = data_rx.recv().await.unwrap();
            let tx = session.demux.lock().unwrap().in_flight[&req.request_seq].tx.clone();
            tx.send(StreamEvent::ChunkJson(json!({
                "stage": "downloading", "download_files": [{"name": "weight", "downloaded_bytes": 1}],
            }))).await.unwrap();
            tokio::time::sleep(Duration::from_millis(150)).await;
            tx.send(StreamEvent::ChunkJson(json!({"stage": "loading", "download_files": []}))).await.unwrap();
            tx.send(StreamEvent::End(json!({"loaded": true}))).await.unwrap();
        };
        let mut reports = 0;
        let (actual, ()) = tokio::join!(
            session.invoke_model_load_reporting(json!({}), timeouts, |_| reports += 1),
            adapt,
        );
        assert_eq!(actual.unwrap(), json!({"loaded": true}));
        assert_eq!(reports, 2);
    }

    #[tokio::test]
    async fn dropped_interrupt_waiter_uses_priority_lane_and_releases_ack_slot() {
        let (data_tx, _data_rx) = mpsc::channel(1);
        let (control_tx, _control_rx) = mpsc::channel(1);
        control_tx
            .try_send(FrameEnvelope::json(FrameType::Shutdown, 0, &json!({})).unwrap())
            .unwrap();
        let session = test_session(data_tx, control_tx);

        let mut waiting_for_ack = Box::pin(session.cancel(42, "interrupt"));
        let frame = tokio::select! {
            frame = session.cancel_lane.next_cancel() => frame,
            result = &mut waiting_for_ack => panic!("cancel did not wait for ACK: {result:?}"),
            _ = tokio::time::sleep(Duration::from_millis(50)) => panic!("cancel blocked on regular control queue"),
        };
        assert_eq!(frame.request_seq, 42);
        drop(waiting_for_ack);
        assert!(session.demux.lock().unwrap().cancel_waiters.is_empty());
    }

    #[tokio::test]
    async fn cancelled_unary_and_stream_permit_wait_leaves_zero_seq_gap() {
        let (data_tx, _data_rx) = mpsc::channel::<FrameEnvelope>(1);
        let (control_tx, _control_rx) = mpsc::channel::<FrameEnvelope>(1);
        // Saturate data_tx so `invoke_unary()` and `invoke_stream()` block in `reserve().await`
        data_tx
            .try_send(FrameEnvelope::json(FrameType::Invoke, 999, &json!({})).unwrap())
            .unwrap();
        let session = test_session(data_tx, control_tx);

        // Cancel BOTH real `invoke_unary()` and real `invoke_stream()` while waiting for send permit!
        assert!(timeout(
            Duration::from_millis(25),
            session.invoke_unary("echo", json!({}), Duration::from_secs(1)),
        )
        .await
        .is_err());
        assert!(timeout(
            Duration::from_millis(25),
            session.invoke_stream("echo", json!({})),
        )
        .await
        .is_err());

        // Zero sequence number gap and zero leaked `in_flight` registrations!
        assert_eq!(session.allocate_seq(), 1);
        assert!(session.demux.lock().unwrap().in_flight.is_empty());
    }
}
