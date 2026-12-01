use std::time::Instant;

use xf_runtime::{ProgressLogThrottle, WORKER_PROGRESS_LOG_TARGET};

pub(super) struct StreamProgress {
    model_uid: String,
    started: Instant,
    chunks: u64,
    first_chunk_ms: Option<u128>,
    throttle: ProgressLogThrottle,
    status: &'static str,
}

impl StreamProgress {
    pub(super) fn new(model_uid: &str) -> Self {
        Self {
            model_uid: model_uid.to_owned(),
            started: Instant::now(),
            chunks: 0,
            first_chunk_ms: None,
            throttle: ProgressLogThrottle::default(),
            status: "disconnected",
        }
    }

    pub(super) fn chunk(&mut self) {
        self.chunks = self.chunks.saturating_add(1);
        self.first_chunk_ms.get_or_insert_with(|| self.started.elapsed().as_millis());
        if self.throttle.ready() {
            tracing::info!(target: WORKER_PROGRESS_LOG_TARGET, model_uid = ?self.model_uid,
                chunks = self.chunks, elapsed_ms = self.started.elapsed().as_millis(),
                "Inference stream progress");
        }
    }

    pub(super) fn finish(&mut self, status: &'static str) {
        self.status = status;
    }
}

impl Drop for StreamProgress {
    fn drop(&mut self) {
        tracing::info!(target: WORKER_PROGRESS_LOG_TARGET, model_uid = ?self.model_uid,
            chunks = self.chunks, first_chunk_ms = ?self.first_chunk_ms,
            elapsed_ms = self.started.elapsed().as_millis(), status = self.status,
            "Inference stream ended");
    }
}
