use serde_json::Value;

use super::{ProgressLogThrottle, WORKER_PROGRESS_LOG_TARGET};

#[derive(PartialEq)]
struct DownloadSample {
    percent: f64,
    downloaded_bytes: u64,
    known_total_bytes: u64,
    files: usize,
}

#[derive(Default)]
pub(crate) struct DownloadProgressLog {
    throttle: ProgressLogThrottle,
    last: Option<DownloadSample>,
}

impl DownloadProgressLog {
    pub(crate) fn ready(&mut self) -> bool {
        self.throttle.ready()
    }

    pub(crate) fn record(
        &mut self,
        id: &str,
        replica_id: Option<usize>,
        progress: f64,
        files: &[Value],
    ) {
        let sum_bytes = |field| {
            files
                .iter()
                .filter_map(|file| file[field].as_u64())
                .fold(0u64, u64::saturating_add)
        };
        let sample = DownloadSample {
            percent: progress.clamp(0.0, 0.99) * 100.0,
            downloaded_bytes: sum_bytes("downloaded_bytes"),
            known_total_bytes: sum_bytes("total_bytes"),
            files: files.len(),
        };
        if !sample.percent.is_finite() || self.last.as_ref() == Some(&sample) {
            return;
        }
        tracing::info!(
            target: WORKER_PROGRESS_LOG_TARGET,
            download_id = ?id,
            ?replica_id,
            progress_percent = sample.percent,
            downloaded_bytes = sample.downloaded_bytes,
            known_total_bytes = sample.known_total_bytes,
            files = sample.files,
            "Model weight download progress"
        );
        self.last = Some(sample);
    }
}

pub(crate) fn log_download_status(id: &str, status: &'static str) {
    match status {
        "pending" | "resuming" => tracing::info!(
            target: WORKER_PROGRESS_LOG_TARGET,
            download_id = ?id, status, "Model weight download scheduled"
        ),
        "downloading" => tracing::info!(
            target: WORKER_PROGRESS_LOG_TARGET,
            download_id = ?id, status, "Model weight download started"
        ),
        _ => tracing::info!(
            target: WORKER_PROGRESS_LOG_TARGET,
            download_id = ?id, status,
            progress_percent = (status == "completed").then_some(100.0),
            "Model weight download ended"
        ),
    }
}
