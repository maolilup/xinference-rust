use std::collections::BTreeMap;
use std::fmt::Write as _;

use super::{format_label_pairs, write_histogram, HistogramData};

const DURATION_BUCKETS: &[f64] = &[0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0];

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct ApiKeyModelLabels {
    pub(crate) model_id: String,
    pub(crate) model_name: String,
    pub(crate) model_type: String,
}

impl ApiKeyModelLabels {
    fn pairs(&self) -> [(&'static str, &str); 3] {
        [
            ("model_id", &self.model_id),
            ("model_name", &self.model_name),
            ("model_type", &self.model_type),
        ]
    }
}

#[derive(PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct ApiKeyRequestLabels {
    pub(crate) model: ApiKeyModelLabels,
    pub(crate) user: String,
    pub(crate) api_key_name: String,
    pub(crate) status: &'static str,
}

#[derive(Default)]
pub(super) struct ApiKeyMetrics {
    requests: BTreeMap<ApiKeyRequestLabels, u64>,
    durations: BTreeMap<ApiKeyModelLabels, HistogramData>,
}

impl ApiKeyMetrics {
    pub(super) fn record(&mut self, labels: ApiKeyRequestLabels, elapsed_secs: f64) {
        let model = labels.model.clone();
        *self.requests.entry(labels).or_default() += 1;
        self.durations
            .entry(model)
            .or_insert_with(|| HistogramData::new(DURATION_BUCKETS.len()))
            .observe(DURATION_BUCKETS, elapsed_secs);
    }

    pub(super) fn append_prometheus_series(&self, out: &mut String) {
        out.push_str("# HELP xinference:api_key_requests_total Total API key requests.\n");
        out.push_str("# TYPE xinference:api_key_requests_total counter\n");
        for (labels, count) in &self.requests {
            let mut pairs = labels.model.pairs().to_vec();
            pairs.push(("user", &labels.user));
            pairs.push(("api_key_name", &labels.api_key_name));
            pairs.push(("status", labels.status));
            let _ = writeln!(
                out,
                "xinference:api_key_requests_total{} {count}",
                format_label_pairs(&pairs)
            );
        }

        out.push_str(
            "# HELP xinference:api_key_request_duration_seconds API key request duration in seconds.\n",
        );
        out.push_str("# TYPE xinference:api_key_request_duration_seconds histogram\n");
        for (labels, hist) in &self.durations {
            write_histogram(
                out,
                "xinference:api_key_request_duration_seconds",
                &labels.pairs(),
                DURATION_BUCKETS.iter().map(|le| format!("{le:?}")),
                hist,
            );
        }
    }
}
