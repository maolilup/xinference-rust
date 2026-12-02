use std::time::{Duration, Instant};

use serde_json::Value;

mod inference;

pub(crate) use inference::InferenceProgress;

pub const WORKER_PROGRESS_LOG_TARGET: &str = "xf_runtime::worker_progress";

// Safety bound for diagnostic events sourced from arbitrary-size inference streams.
const MIN_LOG_INTERVAL: Duration = Duration::from_secs(1);

#[derive(Default)]
pub struct ProgressLogThrottle(Option<Instant>);

impl ProgressLogThrottle {
    pub fn ready(&mut self) -> bool {
        let now = Instant::now();
        if self.0.is_some_and(|previous| now.duration_since(previous) < MIN_LOG_INTERVAL) {
            return false;
        }
        self.0 = Some(now);
        true
    }
}

pub(crate) fn log_download_progress(id: &str, replica_id: Option<usize>, progress: f64, files: &[Value]) {
    let sum_bytes = |field| {
        files.iter().filter_map(|file| file[field].as_u64()).fold(0u64, u64::saturating_add)
    };
    tracing::info!(
        target: WORKER_PROGRESS_LOG_TARGET,
        download_id = ?id,
        ?replica_id,
        progress_percent = progress.clamp(0.0, 1.0) * 100.0,
        downloaded_bytes = sum_bytes("downloaded_bytes"),
        known_total_bytes = sum_bytes("total_bytes"),
        files = files.len(),
        "Model weight download progress"
    );
}
