use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::Value;

use crate::{MultiplexedSession, RuntimeError, StreamEvent, SupervisorError};

const DEFAULT_PROGRESS_RETENTION: Duration = Duration::from_secs(300);
const MAX_RETAINED_REQUESTS: usize = 4096;
const MAX_RETAINED_ID_BYTES: usize = 1024 * 1024;

struct Invocation {
    session: Arc<MultiplexedSession>,
    seq: u64,
    cancel_requested: bool,
}

struct ActiveRequest {
    model_uid: String,
    progress: f64,
    invocation: Option<Invocation>,
}

#[derive(Default)]
struct RequestState {
    active: HashMap<Arc<str>, ActiveRequest>,
    finished: HashMap<Arc<str>, f64>,
    finished_order: VecDeque<(Instant, Arc<str>)>,
    finished_id_bytes: usize,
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
        state.finished.get(request_id).copied()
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
        let mut stream = session.invoke_stream(method, params).await?;
        registration.bind(session.clone(), stream.request_seq());
        let deadline = Instant::now() + wait;
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(RuntimeError::Timeout("data_frame").into());
            }
            match stream.next_event_timeout(remaining).await? {
                Some(StreamEvent::ChunkJson(chunk)) => {
                    if let Some(progress) = chunk.get("progress").and_then(Value::as_f64) {
                        registration.update(progress.clamp(0.0, 1.0));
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

    fn register(
        &self,
        model_uid: &str,
        request_id: &str,
    ) -> Result<RequestRegistration<'_>, SupervisorError> {
        let mut state = self.state.lock().unwrap();
        if state.active.contains_key(request_id) {
            return Err(SupervisorError::Conflict(format!(
                "Request `{request_id}` is already active"
            )));
        }
        let id: Arc<str> = request_id.into();
        state.active.insert(
            id.clone(),
            ActiveRequest {
                model_uid: model_uid.to_string(),
                progress: 0.0,
                invocation: None,
            },
        );
        Ok(RequestRegistration { owner: self, id })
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
}

impl RequestRegistration<'_> {
    fn bind(&self, session: Arc<MultiplexedSession>, seq: u64) {
        let mut state = self.owner.state.lock().unwrap();
        let active = state.active.get_mut(&self.id).unwrap();
        active.invocation = Some(Invocation {
            session,
            seq,
            cancel_requested: false,
        });
    }

    fn update(&self, progress: f64) {
        let mut state = self.owner.state.lock().unwrap();
        let active = state.active.get_mut(&self.id).unwrap();
        active.progress = active.progress.max(progress);
    }
}

impl Drop for RequestRegistration<'_> {
    fn drop(&mut self) {
        let mut state = self.owner.state.lock().unwrap();
        if let Some(request) = state.active.remove(&self.id) {
            if request.invocation.is_some() {
                let now = Instant::now();
                // Replacing the key keeps the queue entry's identity tied to this invocation.
                state.finished.remove(&self.id);
                state.finished.insert(self.id.clone(), request.progress);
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
        state.finished.insert(new_id.clone(), 1.0);
        state.finished_id_bytes = prior_id.len() + new_id.len();
        state.finished_order.push_back((issued_at, prior_id));
        state.finished_order.push_back((issued_at, new_id));
        // Force eviction of only the first entry via the aggregate ID byte budget.
        let extra_id: Arc<str> = "x".repeat(MAX_RETAINED_ID_BYTES - "reused".len()).into();
        state.finished_id_bytes += extra_id.len();
        state.finished_order.push_back((issued_at, extra_id));

        state.prune_finished(issued_at, DEFAULT_PROGRESS_RETENTION);

        assert_eq!(state.finished.get("reused"), Some(&1.0));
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
}
