use std::time::Instant;

use crate::StreamEvent;

use super::{ProgressLogThrottle, WORKER_PROGRESS_LOG_TARGET};

pub(crate) struct InferenceProgress {
    model_uid: String,
    replica_model_uid: String,
    method: String,
    generation: u64,
    request_seq: u64,
    started: Instant,
    chunks: u64,
    binary_bytes: u64,
    first_chunk_ms: Option<u64>,
    first_byte_ms: Option<u64>,
    throttle: ProgressLogThrottle,
    reports_steps: bool,
    saw_step_progress: bool,
    finished: bool,
}

impl InferenceProgress {
    pub(crate) fn start(
        model_uid: &str,
        replica_model_uid: &str,
        method: &str,
        generation: u64,
        request_seq: u64,
        reports_steps: bool,
    ) -> Self {
        tracing::info!(target: WORKER_PROGRESS_LOG_TARGET, ?model_uid, ?replica_model_uid,
            ?method, generation, request_seq, "Inference started");
        Self {
            model_uid: model_uid.to_owned(),
            replica_model_uid: replica_model_uid.to_owned(),
            method: method.to_owned(),
            generation,
            request_seq,
            started: Instant::now(),
            chunks: 0,
            binary_bytes: 0,
            first_chunk_ms: None,
            first_byte_ms: None,
            throttle: ProgressLogThrottle::default(),
            reports_steps,
            saw_step_progress: false,
            finished: false,
        }
    }

    pub(crate) fn observe(&mut self, event: Option<&StreamEvent>) {
        match event {
            Some(StreamEvent::ChunkJson(chunk)) => {
                let progress = if self.reports_steps {
                    chunk.get("progress").and_then(serde_json::Value::as_f64)
                } else {
                    None
                };
                self.chunk(0, progress);
            }
            Some(StreamEvent::ChunkBinary(chunk)) => self.chunk(chunk.len(), None),
            Some(StreamEvent::End(_)) => self.finish("completed"),
            Some(StreamEvent::Error { code, .. }) if code == "cancelled" => self.finish("cancelled"),
            Some(StreamEvent::Error { .. } | StreamEvent::GenerationInvalidated(_)) => self.finish("failed"),
            None => self.finish("closed"),
        }
    }

    fn chunk(&mut self, bytes: usize, progress: Option<f64>) {
        let elapsed_ms = self.elapsed_ms();
        self.chunks = self.chunks.saturating_add(1);
        self.binary_bytes = self.binary_bytes.saturating_add(bytes as u64);
        self.first_chunk_ms.get_or_insert(elapsed_ms);
        if bytes != 0 {
            self.first_byte_ms.get_or_insert(elapsed_ms);
        }
        self.saw_step_progress |= progress.is_some();
        if self.throttle.ready() {
            tracing::info!(target: WORKER_PROGRESS_LOG_TARGET, model_uid = ?self.model_uid,
                replica_model_uid = ?self.replica_model_uid, method = ?self.method,
                generation = self.generation, request_seq = self.request_seq,
                chunks = self.chunks, binary_bytes = self.binary_bytes,
                first_chunk_ms = self.first_chunk_ms, first_byte_ms = self.first_byte_ms, elapsed_ms,
                progress_percent = progress.map(|value| value.clamp(0.0, 0.99) * 100.0),
                "Inference progress");
        }
    }

    pub(crate) fn finish(&mut self, status: &'static str) {
        if self.finished {
            return;
        }
        self.finished = true;
        tracing::info!(target: WORKER_PROGRESS_LOG_TARGET, model_uid = ?self.model_uid,
            replica_model_uid = ?self.replica_model_uid, method = ?self.method,
            generation = self.generation, request_seq = self.request_seq,
            chunks = self.chunks, binary_bytes = self.binary_bytes,
            first_chunk_ms = self.first_chunk_ms, first_byte_ms = self.first_byte_ms,
            elapsed_ms = self.elapsed_ms(), status,
            progress_percent = (self.saw_step_progress && status == "completed").then_some(100.0),
            "Inference ended");
    }

    fn elapsed_ms(&self) -> u64 {
        self.started.elapsed().as_millis().try_into().unwrap_or(u64::MAX)
    }
}

impl Drop for InferenceProgress {
    fn drop(&mut self) {
        self.finish("disconnected");
    }
}
