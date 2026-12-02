use std::future::Future;
use std::sync::Arc;
use std::time::Instant;

use serde_json::Value;

use crate::StreamEvent;

use super::{ProgressLogThrottle, WORKER_PROGRESS_LOG_TARGET};

tokio::task_local! {
    static HTTP_REQUEST_ID: Arc<str>;
}

/// Link inference telemetry to the gateway's validated HTTP correlation ID.
pub async fn with_inference_request_id<T>(id: &str, call: impl Future<Output = T>) -> T {
    HTTP_REQUEST_ID.scope(Arc::from(id), call).await
}

/// Accept the common OpenAI, Anthropic and Responses usage layouts.
pub fn inference_usage_tokens(value: &Value) -> (Option<u64>, Option<u64>) {
    let usage = value
        .get("usage")
        .or_else(|| value.pointer("/message/usage"))
        .or_else(|| value.pointer("/response/usage"));
    let Some(usage) = usage else { return (None, None) };
    let input = usage.get("prompt_tokens").or_else(|| usage.get("input_tokens"));
    let output = usage.get("completion_tokens").or_else(|| usage.get("output_tokens"));
    (input.and_then(Value::as_u64), output.and_then(Value::as_u64))
}

pub(crate) struct InferenceProgress {
    model_uid: String,
    replica_model_uid: String,
    method: String,
    generation: u64,
    request_seq: u64,
    request_id: Option<Arc<str>>,
    started: Instant,
    chunks: u64,
    binary_bytes: u64,
    first_chunk_ms: Option<u64>,
    first_byte_ms: Option<u64>,
    output_tokens: Option<u64>,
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
        // The response body may continue after the gateway's request scope ends.
        let request_id = HTTP_REQUEST_ID.try_with(Arc::clone).ok();
        tracing::info!(target: WORKER_PROGRESS_LOG_TARGET, ?model_uid, ?replica_model_uid,
            ?method, generation, request_seq, request_id = request_id.as_deref(),
            "Inference started");
        Self {
            model_uid: model_uid.to_owned(),
            replica_model_uid: replica_model_uid.to_owned(),
            method: method.to_owned(),
            generation,
            request_seq,
            request_id,
            started: Instant::now(),
            chunks: 0,
            binary_bytes: 0,
            first_chunk_ms: None,
            first_byte_ms: None,
            output_tokens: None,
            throttle: ProgressLogThrottle::default(),
            reports_steps,
            saw_step_progress: false,
            finished: false,
        }
    }

    pub(crate) fn observe(&mut self, event: Option<&StreamEvent>) {
        match event {
            Some(StreamEvent::ChunkJson(chunk)) => {
                self.record_usage(chunk);
                let progress = if self.reports_steps {
                    chunk.get("progress").and_then(serde_json::Value::as_f64)
                } else {
                    None
                };
                self.chunk(0, progress);
            }
            Some(StreamEvent::ChunkBinary(chunk)) => self.chunk(chunk.len(), None),
            Some(StreamEvent::End(result)) => {
                self.record_usage(result);
                self.finish("completed");
            }
            Some(StreamEvent::Error { code, .. }) if code == "cancelled" => self.finish("cancelled"),
            Some(StreamEvent::Error { .. } | StreamEvent::GenerationInvalidated(_)) => self.finish("failed"),
            None => self.finish("closed"),
        }
    }

    fn record_usage(&mut self, event: &Value) {
        let mut tokens = inference_usage_tokens(event.get("sse_data").unwrap_or(event)).1;
        if tokens.is_none() {
            // Text-encoded SSE envelopes are used by some engines for usage events.
            if let Some(raw) = event.get("sse_data_raw").and_then(Value::as_str) {
                if raw.contains("\"usage\"") {
                    if let Ok(value) = serde_json::from_str::<Value>(raw) {
                        tokens = inference_usage_tokens(&value).1;
                    }
                }
            }
        }
        self.output_tokens = self.output_tokens.max(tokens);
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
                request_id = self.request_id.as_deref(), output_tokens = self.output_tokens,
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
            request_id = self.request_id.as_deref(), output_tokens = self.output_tokens,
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
