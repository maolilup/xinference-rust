use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde::Serialize;
use serde_json::Value;
use tokio::sync::Notify;

use crate::{MultiplexedSession, ProgressLogThrottle, RuntimeError, StreamEvent, SupervisorError, WORKER_PROGRESS_LOG_TARGET};

const DEFAULT_PROGRESS_RETENTION: Duration = Duration::from_secs(300);
const MAX_RETAINED_REQUESTS: usize = 4096;
const MAX_RETAINED_ID_BYTES: usize = 1024 * 1024;
pub const DEFAULT_ABORT_BLOCK_SECONDS: i64 = 30;

#[derive(Debug, Clone, Serialize)]
pub struct RequestProgressSnapshot {
    pub progress: f64,
    pub elapsed_seconds: f64,
    pub eta_seconds: Option<f64>,
}

struct Invocation {
    session: Arc<MultiplexedSession>,
    seq: u64,
    cancel_requested: bool,
}

struct ActiveRequest {
    model_uid: String,
    progress: f64,
    started_at: Instant,
    last_progress_at: Instant,
    progress_samples: usize,
    last_progress_interval: f64,
    seconds_per_progress: Option<f64>,
    invocation: Option<Invocation>,
    abort_before_dispatch: Arc<Notify>,
    aborted: bool,
}

#[derive(Clone)]
struct FinishedRequest {
    model_uid: String,
    progress: f64,
    elapsed_seconds: f64,
}

#[derive(Default)]
struct RequestState {
    active: HashMap<Arc<str>, ActiveRequest>,
    finished: HashMap<Arc<str>, FinishedRequest>,
    finished_order: VecDeque<(Instant, Arc<str>)>,
    finished_id_bytes: usize,
    blocked_until: HashMap<(String, String), Instant>,
}

pub(crate) struct SdapiRequests {
    state: Mutex<RequestState>,
    retention: Duration,
}

impl SdapiRequests {
    pub(crate) fn new() -> Self {
        let retention = std::env::var("XINFERENCE_REMOVE_PROGRESS_INTERVAL")
            .ok()
            .and_then(|seconds| seconds.parse::<f64>().ok())
            .and_then(|seconds| Duration::try_from_secs_f64(seconds).ok())
            .unwrap_or(DEFAULT_PROGRESS_RETENTION);
        Self {
            state: Mutex::new(RequestState::default()),
            retention,
        }
    }

    pub(crate) fn progress(&self, request_id: &str) -> Option<f64> {
        let mut state = self.state.lock().unwrap();
        state.prune_finished(Instant::now(), self.retention);
        if let Some(active) = state.active.get(request_id) {
            return active.invocation.as_ref().map(|_| active.progress);
        }
        state.finished.get(request_id).map(|f| f.progress)
    }

    pub(crate) fn progress_snapshot(&self, request_id: &str) -> Option<RequestProgressSnapshot> {
        let mut state = self.state.lock().unwrap();
        let now = Instant::now();
        state.prune_finished(now, self.retention);
        if let Some(active) = state.active.get(request_id) {
            active.invocation.as_ref()?;
            let elapsed_seconds = now.duration_since(active.started_at).as_secs_f64().max(0.0);
            let eta_seconds = if let Some(spp) = active.seconds_per_progress {
                if active.progress_samples >= 2
                    && active.progress > 0.0
                    && active.progress < 1.0
                    && now.duration_since(active.last_progress_at).as_secs_f64()
                        <= f64::max(30.0, 3.0 * active.last_progress_interval)
                {
                    Some((1.0 - active.progress) * spp)
                } else {
                    None
                }
            } else {
                None
            };
            return Some(RequestProgressSnapshot {
                progress: active.progress,
                elapsed_seconds,
                eta_seconds,
            });
        }
        state.finished.get(request_id).map(|f| RequestProgressSnapshot {
            progress: f.progress,
            elapsed_seconds: f.elapsed_seconds,
            eta_seconds: None,
        })
    }

    pub(crate) async fn invoke(
        &self,
        session: Arc<MultiplexedSession>,
        model_uid: &str,
        request_id: Option<&str>,
        method: &str,
        params: Value,
        wait: Duration,
    ) -> Result<Value, SupervisorError> {
        let Some(request_id) = request_id.filter(|id| !id.is_empty()) else {
            return Ok(session.invoke_unary(method, params, wait).await?);
        };
        let registration = self.register(model_uid, request_id)?;
        let permit = tokio::select! {
            biased;
            _ = registration.abort_before_dispatch.notified() => {
                return Err(request_aborted(request_id).into());
            }
            result = session.reserve_data_slot() => result?,
        };
        // Claim the invocation while holding the same lock used by abort.
        let mut stream = {
            let mut state = self.state.lock().unwrap();
            let active = state.active.get_mut(&registration.id).unwrap();
            if active.aborted {
                return Err(request_aborted(request_id).into());
            }
            let stream = session.commit_invoke_with_permit(permit, None, method, params)?;
            active.invocation = Some(Invocation {
                session: session.clone(),
                seq: stream.request_seq(),
                cancel_requested: false,
            });
            stream
        };
        let deadline = Instant::now() + wait;
        let mut progress_log = ProgressLogThrottle::default();
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(RuntimeError::Timeout("data_frame").into());
            }
            match stream.next_event_timeout(remaining).await? {
                Some(StreamEvent::ChunkJson(chunk)) => {
                    if let Some(progress) = chunk.get("progress").and_then(Value::as_f64) {
                        let progress = progress.clamp(0.0, 0.99);
                        registration.update(progress);
                        if progress_log.ready() {
                            tracing::info!(target: WORKER_PROGRESS_LOG_TARGET, ?request_id, ?method,
                                progress_percent = progress * 100.0, "Inference progress");
                        }
                    }
                }
                Some(StreamEvent::ChunkBinary(_)) => {}
                Some(StreamEvent::End(result)) => {
                    registration.update(1.0);
                    return Ok(result);
                }
                Some(StreamEvent::Error { code, message }) => {
                    // The upstream Progressor closes its outer stage even on inference errors.
                    if matches!(
                        code.as_str(),
                        "execution_error" | "bad_request" | "cancelled"
                    ) {
                        registration.update(1.0);
                    }
                    return Err(RuntimeError::RemoteError { code, message }.into());
                }
                Some(StreamEvent::GenerationInvalidated(reason)) => {
                    return Err(RuntimeError::GenerationInvalidated(reason).into());
                }
                None => {
                    let reason = session
                        .invalidation_reason()
                        .unwrap_or_else(|| "data_channel_closed".into());
                    return Err(RuntimeError::GenerationInvalidated(reason).into());
                }
            }
        }
    }

    pub(crate) async fn interrupt(
        &self,
        model_uid: &str,
        request_id: &str,
    ) -> Result<&'static str, RuntimeError> {
        let Some((session, seq)) = self.claim_interrupt(model_uid, request_id) else {
            return Ok("NO_OP");
        };
        let (ack, _) = session.cancel(seq, "sdapi_interrupt").await?;
        if ack.request_seq != seq {
            return Err(RuntimeError::UnexpectedFrameSeq {
                expected: seq,
                actual: ack.request_seq,
            });
        }
        match ack.status.as_str() {
            "cancelled_in_flight" | "recorded_early_cancel" if !ack.generation_invalidated => {
                Ok("DONE")
            }
            "already_settled" if !ack.generation_invalidated => Ok("NO_OP"),
            _ => Err(RuntimeError::GenerationInvalidated(ack.status)),
        }
    }

    pub(crate) async fn abort(
        &self,
        model_uid: &str,
        request_id: &str,
        block_seconds: i64,
    ) -> Result<&'static str, SupervisorError> {
        enum AbortLookup {
            Active(Arc<MultiplexedSession>, u64),
            CancelledBeforeDispatch,
            AlreadyHandled,
            NotFound,
        }
        let lookup = {
            let mut state = self.state.lock().unwrap();
            let now = Instant::now();
            state.blocked_until.retain(|_, until| *until > now);
            if block_seconds > 0 {
                let until = now.checked_add(Duration::from_secs(block_seconds as u64))
                    .ok_or_else(|| SupervisorError::BadRequest("block_duration is too large".into()))?;
                let key = (model_uid.to_string(), request_id.to_string());
                if !state.blocked_until.contains_key(&key)
                    && (state.blocked_until.len() >= MAX_RETAINED_REQUESTS
                        || state.blocked_until.keys().map(|(model, id)| model.len() + id.len()).sum::<usize>()
                            .saturating_add(key.0.len() + key.1.len()) > MAX_RETAINED_ID_BYTES)
                {
                    return Err(SupervisorError::ServiceUnavailable("Request cancel ledger is full".into()));
                }
                state.blocked_until.insert(key, until);
            }
            if let Some(active) = state.active.get_mut(request_id) {
                if active.model_uid != model_uid {
                    AbortLookup::NotFound
                } else if let Some(inv) = active.invocation.as_mut() {
                    if inv.cancel_requested {
                        AbortLookup::AlreadyHandled
                    } else {
                        inv.cancel_requested = true;
                        AbortLookup::Active(inv.session.clone(), inv.seq)
                    }
                } else if active.aborted {
                    AbortLookup::AlreadyHandled
                } else {
                    active.aborted = true;
                    active.abort_before_dispatch.notify_one();
                    AbortLookup::CancelledBeforeDispatch
                }
            } else if state
                .finished
                .get(request_id)
                .is_some_and(|f| f.model_uid == model_uid)
            {
                AbortLookup::AlreadyHandled
            } else {
                AbortLookup::NotFound
            }
        };

        match lookup {
            AbortLookup::NotFound => Ok("NOT_FOUND"),
            AbortLookup::AlreadyHandled => Ok("NO_OP"),
            AbortLookup::CancelledBeforeDispatch => Ok("DONE"),
            AbortLookup::Active(session, seq) => {
                let (ack, _) = session.cancel(seq, "client_abort").await?;
                if ack.request_seq != seq {
                    return Err(RuntimeError::UnexpectedFrameSeq {
                        expected: seq,
                        actual: ack.request_seq,
                    }.into());
                }
                match ack.status.as_str() {
                    "cancelled_in_flight" | "recorded_early_cancel"
                        if !ack.generation_invalidated =>
                    {
                        Ok("DONE")
                    }
                    "already_settled" if !ack.generation_invalidated => Ok("NO_OP"),
                    _ => Err(RuntimeError::GenerationInvalidated(ack.status).into()),
                }
            }
        }
    }

    fn register(
        &self,
        model_uid: &str,
        request_id: &str,
    ) -> Result<RequestRegistration<'_>, SupervisorError> {
        let mut state = self.state.lock().unwrap();
        let now = Instant::now();
        state.blocked_until.retain(|_, until| *until > now);
        if state.blocked_until.contains_key(&(model_uid.to_string(), request_id.to_string())) {
            return Err(request_aborted(request_id).into());
        }
        if state.active.contains_key(request_id) {
            return Err(SupervisorError::Conflict(format!(
                "Request `{request_id}` is already active"
            )));
        }
        let id: Arc<str> = request_id.into();
        let abort_before_dispatch = Arc::new(Notify::new());
        state.active.insert(
            id.clone(),
            ActiveRequest {
                model_uid: model_uid.to_string(),
                progress: 0.0,
                started_at: now,
                last_progress_at: now,
                progress_samples: 0,
                last_progress_interval: 0.0,
                seconds_per_progress: None,
                invocation: None,
                abort_before_dispatch: abort_before_dispatch.clone(),
                aborted: false,
            },
        );
        Ok(RequestRegistration { owner: self, id, abort_before_dispatch })
    }

    fn claim_interrupt(
        &self,
        model_uid: &str,
        request_id: &str,
    ) -> Option<(Arc<MultiplexedSession>, u64)> {
        let mut state = self.state.lock().unwrap();
        let active = state.active.get_mut(request_id)?;
        if active.model_uid != model_uid {
            return None;
        }
        let invocation = active.invocation.as_mut()?;
        if invocation.cancel_requested {
            return None;
        }
        invocation.cancel_requested = true;
        Some((invocation.session.clone(), invocation.seq))
    }
}

fn request_aborted(request_id: &str) -> RuntimeError {
    RuntimeError::RemoteError {
        code: "cancelled".into(),
        message: format!("The request has been aborted: {request_id}"),
    }
}

impl RequestState {
    fn prune_finished(&mut self, now: Instant, retention: Duration) {
        while let Some((finished_at, _)) = self.finished_order.front() {
            if self.finished_order.len() <= MAX_RETAINED_REQUESTS
                && self.finished_id_bytes <= MAX_RETAINED_ID_BYTES
                && now.duration_since(*finished_at) < retention
            {
                break;
            }
            let (_, id) = self.finished_order.pop_front().unwrap();
            self.finished_id_bytes -= id.len();
            if self
                .finished
                .get_key_value(&id)
                .is_some_and(|(latest_id, _)| Arc::ptr_eq(latest_id, &id))
            {
                self.finished.remove(&id);
            }
        }
    }
}

struct RequestRegistration<'a> {
    owner: &'a SdapiRequests,
    id: Arc<str>,
    abort_before_dispatch: Arc<Notify>,
}

impl RequestRegistration<'_> {
    fn update(&self, progress: f64) {
        let mut state = self.owner.state.lock().unwrap();
        let active = state.active.get_mut(&self.id).unwrap();
        let next_progress = active.progress.max(progress);
        let change = next_progress - active.progress;
        let now = Instant::now();
        if change > 0.0 {
            let duration = now.duration_since(active.last_progress_at).as_secs_f64();
            if duration > 0.0 {
                active.progress_samples += 1;
                active.last_progress_interval = duration;
                let sample = duration / change;
                active.seconds_per_progress = Some(match active.seconds_per_progress {
                    Some(prev) => 0.3 * sample + 0.7 * prev,
                    None => sample,
                });
            }
            active.last_progress_at = now;
        }
        active.progress = next_progress;
    }
}

impl Drop for RequestRegistration<'_> {
    fn drop(&mut self) {
        let mut state = self.owner.state.lock().unwrap();
        if let Some(request) = state.active.remove(&self.id) {
            if request.invocation.is_some() {
                let now = Instant::now();
                let elapsed_seconds = now.duration_since(request.started_at).as_secs_f64().max(0.0);
                // Replacing the key keeps the queue entry's identity tied to this invocation.
                state.finished.remove(&self.id);
                state.finished.insert(
                    self.id.clone(),
                    FinishedRequest {
                        model_uid: request.model_uid,
                        progress: request.progress,
                        elapsed_seconds,
                    },
                );
                state.finished_order.push_back((now, self.id.clone()));
                state.finished_id_bytes += self.id.len();
                state.prune_finished(now, self.owner.retention);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pruning_a_prior_use_of_an_id_preserves_the_new_progress() {
        let issued_at = Instant::now();
        let prior_id: Arc<str> = "reused".into();
        let new_id: Arc<str> = "reused".into();
        let mut state = RequestState::default();
        state.finished.insert(
            new_id.clone(),
            FinishedRequest {
                model_uid: "sd".into(),
                progress: 1.0,
                elapsed_seconds: 1.0,
            },
        );
        state.finished_id_bytes = prior_id.len() + new_id.len();
        state.finished_order.push_back((issued_at, prior_id));
        state.finished_order.push_back((issued_at, new_id));
        // Force eviction of only the first entry via the aggregate ID byte budget.
        let extra_id: Arc<str> = "x".repeat(MAX_RETAINED_ID_BYTES - "reused".len()).into();
        state.finished_id_bytes += extra_id.len();
        state.finished_order.push_back((issued_at, extra_id));

        state.prune_finished(issued_at, DEFAULT_PROGRESS_RETENTION);

        assert_eq!(state.finished.get("reused").map(|f| f.progress), Some(1.0));
        assert_eq!(state.finished_id_bytes, MAX_RETAINED_ID_BYTES);
    }

    #[test]
    fn dropping_a_pending_registration_releases_the_request_id() {
        let requests = SdapiRequests::new();
        let pending = requests.register("image-a", "queued").unwrap();
        assert!(matches!(
            requests.register("image-b", "queued"),
            Err(SupervisorError::Conflict(_))
        ));
        assert_eq!(requests.progress("queued"), None);
        assert!(requests.claim_interrupt("image-a", "queued").is_none());
        drop(pending);
        assert!(requests.register("image-b", "queued").is_ok());
    }

    #[tokio::test]
    async fn abort_respects_pre_registration_block_duration_and_pre_dispatch_state() {
        let requests = SdapiRequests::new();

        // Queued before dispatch: first abort returns "DONE", repeat returns "NO_OP".
        let pre_dispatch = requests.register("img-1", "req-queued").unwrap();
        assert_eq!(requests.abort("img-1", "req-queued", 30).await.unwrap(), "DONE");
        assert_eq!(requests.abort("img-1", "req-queued", 30).await.unwrap(), "NO_OP");
        drop(pre_dispatch);

        // Pre-registration abort with block_duration > 0 rejects subsequent submission.
        assert_eq!(requests.abort("img-1", "req-pre", 10).await.unwrap(), "NOT_FOUND");
        assert!(matches!(
            requests.register("img-1", "req-pre"),
            Err(SupervisorError::Runtime(RuntimeError::RemoteError { ref code, .. })) if code == "cancelled"
        ));

        // block_duration = 0 must not insert a tombstone blocking a later submission.
        assert_eq!(requests.abort("img-1", "req-unblocked", 0).await.unwrap(), "NOT_FOUND");
        assert!(requests.register("img-1", "req-unblocked").is_ok());

        // Expired tombstone allows re-registration.
        {
            let mut st = requests.state.lock().unwrap();
            st.blocked_until.insert(
                ("img-1".into(), "req-pre".into()),
                Instant::now() - Duration::from_secs(1),
            );
        }
        assert!(requests.register("img-1", "req-pre").is_ok());
    }
}
