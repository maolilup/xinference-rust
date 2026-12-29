use std::collections::HashMap;
use std::time::{Duration, Instant};

use serde_json::Value;
use xf_config::ModelLoadTimeouts;

pub(crate) const MODEL_DOWNLOAD_STALLED: &str = "model weight download without byte progress";
pub(crate) const MODEL_INITIALIZATION_TIMEOUT: &str = "model initialization";
pub(crate) const MODEL_LOAD_TOTAL_TIMEOUT: &str = "model download and initialization total";
const MAX_TRACKED_FILES: usize = 4_096;
const MAX_FILE_NAME_BYTES: usize = 1_024;

pub(crate) struct ModelLoadDeadline {
    timeouts: ModelLoadTimeouts,
    total: Instant,
    phase: Instant,
    activity: u64,
    downloads: Option<HashMap<String, u64>>,
}

impl ModelLoadDeadline {
    pub(crate) fn new(now: Instant, timeouts: ModelLoadTimeouts) -> Self {
        Self {
            timeouts,
            total: now + timeouts.total,
            phase: now + timeouts.initialization,
            activity: 0,
            downloads: None,
        }
    }

    pub(crate) fn remaining(&self, now: Instant) -> Duration {
        self.total.min(self.phase).saturating_duration_since(now)
    }

    pub(crate) fn timeout_stage(&self) -> &'static str {
        if self.total <= self.phase {
            MODEL_LOAD_TOTAL_TIMEOUT
        } else if self.downloads.is_some() {
            MODEL_DOWNLOAD_STALLED
        } else {
            MODEL_INITIALIZATION_TIMEOUT
        }
    }

    pub(crate) fn report(&mut self, now: Instant, chunk: &Value) {
        match chunk["stage"].as_str() {
            Some("downloading") => {
                let Some(files) = chunk["download_files"]
                    .as_array()
                    .filter(|files| !files.is_empty())
                else {
                    return;
                };
                // Upstream can keep completed byte bars until the download context exits.
                if files.iter().all(|file| file["status"] == "completed") {
                    self.finish_download(now);
                    return;
                }
                let first_sample = self.downloads.is_none();
                let seen = self.downloads.get_or_insert_with(HashMap::new);
                // v4.2.0 may truncate multiple names to the same label. New
                // adapters count byte advances per live bar before truncation.
                if let Some(sequence) = chunk["download_activity"].as_u64() {
                    if first_sample || sequence > self.activity {
                        self.activity = sequence;
                        self.phase = now + self.timeouts.download_stall;
                    }
                    return;
                }
                // Compatibility with adapters that only send display fields.
                let mut advanced = false;
                for file in files {
                    let (Some(name), Some(bytes)) =
                        (file["name"].as_str(), file["downloaded_bytes"].as_u64())
                    else {
                        continue;
                    };
                    if let Some(previous) = seen.get_mut(name) {
                        advanced |= bytes > *previous;
                        *previous = (*previous).max(bytes);
                    } else if name.len() <= MAX_FILE_NAME_BYTES && seen.len() < MAX_TRACKED_FILES {
                        seen.insert(name.to_owned(), bytes);
                        advanced |= bytes > 0;
                    }
                }
                if first_sample || advanced {
                    self.phase = now + self.timeouts.download_stall;
                }
            }
            Some("loading") => self.finish_download(now),
            _ => {}
        }
    }

    fn finish_download(&mut self, now: Instant) {
        if self.downloads.take().is_some() {
            self.phase = now + self.timeouts.initialization;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn downloading(file: &str, bytes: u64) -> Value {
        json!({"stage": "downloading", "download_files": [{"name": file, "downloaded_bytes": bytes}]})
    }

    #[test]
    fn distinct_bars_with_the_same_display_name_extend_only_on_byte_activity() {
        let start = Instant::now();
        let at = |s| start + Duration::from_secs(s);
        let mut deadline = ModelLoadDeadline::new(start, ModelLoadTimeouts {
            initialization: Duration::from_secs(30),
            download_stall: Duration::from_secs(10),
            total: Duration::from_secs(90),
        });
        let sample = |seq, bytes| json!({
            "stage": "downloading", "download_activity": seq, "download_files": [
                {"name": "weights...", "downloaded_bytes": 900},
                {"name": "weights...", "downloaded_bytes": bytes},
            ]
        });
        deadline.report(at(0), &sample(1, 0));
        deadline.report(at(8), &sample(2, 10));
        deadline.report(at(14), &sample(2, 10));
        assert_eq!(deadline.remaining(at(15)), Duration::from_secs(3));
    }

    #[test]
    fn download_can_cross_the_original_deadline_and_then_initialize() {
        let start = Instant::now();
        let at = |seconds| start + Duration::from_secs(seconds);
        let mut deadline = ModelLoadDeadline::new(
            start,
            ModelLoadTimeouts {
                initialization: Duration::from_secs(300),
                download_stall: Duration::from_secs(120),
                total: Duration::from_secs(900),
            },
        );
        deadline.report(at(30), &downloading("shard", 1));
        deadline.report(at(130), &downloading("shard", 2));
        deadline.report(at(230), &downloading("shard", 3));
        deadline.report(at(320), &downloading("shard", 4));
        assert_eq!(deadline.remaining(at(350)), Duration::from_secs(90));
        deadline.report(
            at(351),
            &json!({"stage": "downloading", "download_files": [
                {"name": "shard", "downloaded_bytes": 5, "status": "completed"},
            ]}),
        );
        deadline.report(at(500), &json!({"stage": "loading", "download_files": []}));
        assert_eq!(deadline.remaining(at(650)), Duration::from_secs(1));
    }

    #[test]
    fn unchanged_or_regressed_byte_counts_do_not_extend_stall_or_total_deadlines() {
        let start = Instant::now();
        let at = |seconds| start + Duration::from_secs(seconds);
        let mut deadline = ModelLoadDeadline::new(
            start,
            ModelLoadTimeouts {
                initialization: Duration::from_secs(5),
                download_stall: Duration::from_secs(5),
                total: Duration::from_secs(12),
            },
        );
        deadline.report(at(1), &downloading("shard", 4));
        deadline.report(at(2), &downloading("shard", 2));
        deadline.report(at(3), &downloading("shard", 4));
        deadline.report(at(4), &downloading("another-shard", 0));
        assert_eq!(deadline.remaining(at(6)), Duration::ZERO);
        assert_eq!(deadline.timeout_stage(), MODEL_DOWNLOAD_STALLED);

        deadline.report(at(5), &downloading("another-shard", 10));
        deadline.report(at(9), &downloading("another-shard", 11));
        assert_eq!(deadline.remaining(at(12)), Duration::ZERO);
        assert_eq!(deadline.timeout_stage(), MODEL_LOAD_TOTAL_TIMEOUT);
    }
}
