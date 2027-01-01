use std::time::{Duration, Instant};

mod download;
mod inference;
pub(crate) mod lifecycle;

pub(crate) use download::{log_download_status, DownloadProgressLog};
pub(crate) use inference::InferenceProgress;
pub use inference::{inference_usage_tokens, with_inference_request_id};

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
