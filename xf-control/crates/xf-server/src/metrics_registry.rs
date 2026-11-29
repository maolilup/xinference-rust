use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use serde_json::Value;
use xf_runtime::ReplicaSupervisor;

mod api_key_metrics;

use api_key_metrics::ApiKeyMetrics;
pub(crate) use api_key_metrics::{ApiKeyModelLabels, ApiKeyRequestLabels};

const DURATION_BUCKETS: &[f64] = &[
    0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0,
];
const TTFT_BUCKETS: &[f64] = &[0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0];

pub fn escape_prom_label(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '\\' => out.push_str(r"\\"),
            '"' => out.push_str(r#"\""#),
            '\n' => out.push_str(r"\n"),
            _ => out.push(ch),
        }
    }
    out
}

pub fn format_label_pairs(pairs: &[(&str, &str)]) -> String {
    let mut out = String::from("{");
    for (idx, (k, v)) in pairs.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let _ = write!(out, "{k}=\"{}\"", escape_prom_label(v));
    }
    out.push('}');
    out
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ModelMetricLabels {
    pub model_type: String,
    pub model_uid: String,
    pub replica_index: String,
    pub model_name: String,
    pub engine: String,
    pub worker_address: String,
    pub format: String,
    pub quantization: String,
    pub gpu_index: String,
}

impl ModelMetricLabels {
    pub fn from_metadata(model_uid: &str, metadata: &Value, worker_address: &str) -> Self {
        let model_type = metadata
            .get("model_type")
            .and_then(Value::as_str)
            .unwrap_or("unknown")
            .to_string();
        let is_llm = model_type.eq_ignore_ascii_case("LLM");
        let model_name = metadata
            .get("model_name")
            .and_then(Value::as_str)
            .unwrap_or("unknown")
            .to_string();
        let engine = metadata
            .get("model_engine")
            .and_then(Value::as_str)
            .unwrap_or(if is_llm { "" } else { "unknown" })
            .to_string();
        let format = metadata
            .get("model_format")
            .and_then(Value::as_str)
            .unwrap_or(if is_llm { "" } else { "unknown" })
            .to_string();
        let quantization = metadata
            .get("quantization")
            .and_then(Value::as_str)
            .unwrap_or("none")
            .to_string();
        let gpu_index = metadata
            .get("accelerators")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| {
                        v.as_str()
                            .map(str::to_string)
                            .or_else(|| v.as_u64().map(|n| n.to_string()))
                    })
                    .collect::<Vec<_>>()
                    .join(",")
            })
            .unwrap_or_default();
        Self {
            model_type,
            model_uid: model_uid.to_string(),
            replica_index: "0".to_string(),
            model_name,
            engine,
            worker_address: worker_address.to_string(),
            format,
            quantization,
            gpu_index,
        }
    }

    pub fn fallback(model_uid: &str, worker_address: &str) -> Self {
        Self {
            model_type: "unknown".to_string(),
            model_uid: model_uid.to_string(),
            replica_index: "0".to_string(),
            model_name: "unknown".to_string(),
            engine: "unknown".to_string(),
            worker_address: worker_address.to_string(),
            format: "unknown".to_string(),
            quantization: "none".to_string(),
            gpu_index: String::new(),
        }
    }

    fn base_pairs(&self) -> [(&'static str, &str); 9] {
        [
            ("model_type", self.model_type.as_str()),
            ("model_uid", self.model_uid.as_str()),
            ("replica_index", self.replica_index.as_str()),
            ("model_name", self.model_name.as_str()),
            ("engine", self.engine.as_str()),
            ("worker_address", self.worker_address.as_str()),
            ("format", self.format.as_str()),
            ("quantization", self.quantization.as_str()),
            ("gpu_index", self.gpu_index.as_str()),
        ]
    }
}

#[derive(Debug, Clone)]
struct HistogramData {
    counts: Vec<u64>,
    inf_count: u64,
    sum: f64,
}

impl HistogramData {
    fn new(bucket_len: usize) -> Self {
        Self {
            counts: vec![0; bucket_len],
            inf_count: 0,
            sum: 0.0,
        }
    }

    fn observe(&mut self, buckets: &[f64], value: f64) {
        self.sum += value;
        self.inf_count += 1;
        for (idx, le) in buckets.iter().enumerate() {
            if value <= *le {
                self.counts[idx] += 1;
            }
        }
    }
}

#[derive(Default)]
struct MetricsState {
    api_key: ApiKeyMetrics,
    serve_count: BTreeMap<ModelMetricLabels, u64>,
    request_total: BTreeMap<(ModelMetricLabels, &'static str), u64>,
    request_errors_total: BTreeMap<ModelMetricLabels, u64>,
    request_duration: BTreeMap<ModelMetricLabels, HistogramData>,
    input_tokens_total: BTreeMap<ModelMetricLabels, u64>,
    output_tokens_total: BTreeMap<ModelMetricLabels, u64>,
    generate_tokens_total: BTreeMap<ModelMetricLabels, u64>,
    ttft: BTreeMap<(ModelMetricLabels, &'static str), HistogramData>,
}

/// Process-wide request and LLM token telemetry matching upstream `xinference/core/metrics.py`.
#[derive(Default)]
pub struct MetricsRegistry {
    state: Mutex<MetricsState>,
}

impl MetricsRegistry {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    pub(crate) fn record_api_key_request(&self, labels: ApiKeyRequestLabels, elapsed_secs: f64) {
        self.state.lock().unwrap().api_key.record(labels, elapsed_secs);
    }

    pub fn begin_request(
        self: &Arc<Self>,
        model_uid: &str,
        metadata: &Value,
        worker_address: &str,
        stream: bool,
    ) -> RequestMetricGuard {
        let labels = ModelMetricLabels::from_metadata(model_uid, metadata, worker_address);
        self.begin_with_labels(labels, stream)
    }

    pub fn begin_if_loaded(
        self: &Arc<Self>,
        supervisor: &ReplicaSupervisor,
        model_uid: &str,
        worker_address: &str,
        stream: bool,
    ) -> Option<RequestMetricGuard> {
        let meta = supervisor.describe_model(model_uid).ok()?;
        let labels = ModelMetricLabels::from_metadata(model_uid, &meta, worker_address);
        Some(self.begin_with_labels(labels, stream))
    }

    fn begin_with_labels(
        self: &Arc<Self>,
        labels: ModelMetricLabels,
        stream: bool,
    ) -> RequestMetricGuard {
        {
            let mut st = self.state.lock().unwrap();
            *st.serve_count.entry(labels.clone()).or_insert(0) += 1;
        }
        RequestMetricGuard {
            registry: self.clone(),
            labels,
            started: Instant::now(),
            stream_label: if stream { "true" } else { "false" },
            errored: false,
            ttft_recorded: false,
        }
    }

    pub fn append_prometheus_series(&self, out: &mut String) {
        let st = self.state.lock().unwrap();
        st.api_key.append_prometheus_series(out);

        if !st.request_total.is_empty() {
            out.push_str("# TYPE xinference:model_request_total counter\n");
            for ((labels, stream), count) in &st.request_total {
                let mut pairs = labels.base_pairs().to_vec();
                pairs.push(("stream", stream));
                let _ = writeln!(
                    out,
                    "xinference:model_request_total{} {}",
                    format_label_pairs(&pairs),
                    count
                );
            }
        }

        if !st.request_errors_total.is_empty() {
            out.push_str("# TYPE xinference:model_request_errors_total counter\n");
            for (labels, count) in &st.request_errors_total {
                let _ = writeln!(
                    out,
                    "xinference:model_request_errors_total{} {}",
                    format_label_pairs(&labels.base_pairs()),
                    count
                );
            }
        }

        if !st.serve_count.is_empty() {
            out.push_str("# TYPE xinference:model_serve_count gauge\n");
            for (labels, count) in &st.serve_count {
                let _ = writeln!(
                    out,
                    "xinference:model_serve_count{} {}",
                    format_label_pairs(&labels.base_pairs()),
                    count
                );
            }
        }

        if !st.request_duration.is_empty() {
            out.push_str("# TYPE xinference:model_request_duration_seconds histogram\n");
            for (labels, hist) in &st.request_duration {
                write_histogram(
                    out,
                    "xinference:model_request_duration_seconds",
                    &labels.base_pairs(),
                    DURATION_BUCKETS.iter().map(f64::to_string),
                    hist,
                );
            }
        }

        if !st.input_tokens_total.is_empty() {
            out.push_str("# TYPE xinference:input_tokens_total_counter counter\n");
            for (labels, count) in &st.input_tokens_total {
                let _ = writeln!(
                    out,
                    "xinference:input_tokens_total_counter{} {}",
                    format_label_pairs(&labels.base_pairs()),
                    count
                );
            }
        }

        if !st.output_tokens_total.is_empty() {
            out.push_str("# TYPE xinference:output_tokens_total_counter counter\n");
            for (labels, count) in &st.output_tokens_total {
                let _ = writeln!(
                    out,
                    "xinference:output_tokens_total_counter{} {}",
                    format_label_pairs(&labels.base_pairs()),
                    count
                );
            }
        }

        if !st.generate_tokens_total.is_empty() {
            out.push_str("# TYPE xinference:generate_tokens_total counter\n");
            for (labels, count) in &st.generate_tokens_total {
                let _ = writeln!(
                    out,
                    "xinference:generate_tokens_total{} {}",
                    format_label_pairs(&labels.base_pairs()),
                    count
                );
            }
        }

        if !st.ttft.is_empty() {
            out.push_str("# TYPE xinference:time_to_first_token_seconds histogram\n");
            for ((labels, stream), hist) in &st.ttft {
                let mut pairs = labels.base_pairs().to_vec();
                pairs.push(("stream", stream));
                write_histogram(
                    out,
                    "xinference:time_to_first_token_seconds",
                    &pairs,
                    TTFT_BUCKETS.iter().map(f64::to_string),
                    hist,
                );
            }
        }
    }
}

fn write_histogram(
    out: &mut String,
    metric: &str,
    base_pairs: &[(&str, &str)],
    bucket_labels: impl Iterator<Item = String>,
    hist: &HistogramData,
) {
    for (idx, le) in bucket_labels.enumerate() {
        let mut pairs = base_pairs.to_vec();
        pairs.push(("le", le.as_str()));
        let _ = writeln!(
            out,
            "{metric}_bucket{} {}",
            format_label_pairs(&pairs),
            hist.counts[idx]
        );
    }
    let mut inf_pairs = base_pairs.to_vec();
    inf_pairs.push(("le", "+Inf"));
    let _ = writeln!(
        out,
        "{metric}_bucket{} {}",
        format_label_pairs(&inf_pairs),
        hist.inf_count
    );
    let _ = writeln!(
        out,
        "{metric}_sum{} {:.6}",
        format_label_pairs(base_pairs),
        hist.sum
    );
    let _ = writeln!(
        out,
        "{metric}_count{} {}",
        format_label_pairs(base_pairs),
        hist.inf_count
    );
}

pub fn extract_usage_tokens(val: &Value) -> (u64, u64) {
    let usage = val
        .get("usage")
        .or_else(|| val.get("message").and_then(|m| m.get("usage")))
        .or_else(|| val.get("response").and_then(|r| r.get("usage")));
    let Some(u) = usage.and_then(Value::as_object) else {
        return (0, 0);
    };
    let input = u
        .get("prompt_tokens")
        .or_else(|| u.get("input_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let output = u
        .get("completion_tokens")
        .or_else(|| u.get("output_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    (input, output)
}

pub struct RequestMetricGuard {
    registry: Arc<MetricsRegistry>,
    labels: ModelMetricLabels,
    started: Instant,
    stream_label: &'static str,
    errored: bool,
    ttft_recorded: bool,
}

impl RequestMetricGuard {
    pub fn mark_error(&mut self) {
        self.errored = true;
    }

    pub fn record_ttft(&mut self) {
        if self.ttft_recorded {
            return;
        }
        self.ttft_recorded = true;
        let elapsed = self.started.elapsed().as_secs_f64();
        let mut st = self.registry.state.lock().unwrap();
        let hist = st
            .ttft
            .entry((self.labels.clone(), self.stream_label))
            .or_insert_with(|| HistogramData::new(TTFT_BUCKETS.len()));
        hist.observe(TTFT_BUCKETS, elapsed);
    }

    pub fn record_usage_json(&mut self, val: &Value) {
        let (input, output) = extract_usage_tokens(val);
        if input == 0 && output == 0 {
            return;
        }
        let mut st = self.registry.state.lock().unwrap();
        if input > 0 {
            *st.input_tokens_total.entry(self.labels.clone()).or_insert(0) += input;
        }
        if output > 0 {
            *st.output_tokens_total
                .entry(self.labels.clone())
                .or_insert(0) += output;
            *st.generate_tokens_total
                .entry(self.labels.clone())
                .or_insert(0) += output;
        }
    }
}

impl Drop for RequestMetricGuard {
    fn drop(&mut self) {
        let elapsed = self.started.elapsed().as_secs_f64();
        let mut st = self.registry.state.lock().unwrap();
        if let Some(cnt) = st.serve_count.get_mut(&self.labels) {
            *cnt = cnt.saturating_sub(1);
        }
        *st.request_total
            .entry((self.labels.clone(), self.stream_label))
            .or_insert(0) += 1;
        let hist = st
            .request_duration
            .entry(self.labels.clone())
            .or_insert_with(|| HistogramData::new(DURATION_BUCKETS.len()));
        hist.observe(DURATION_BUCKETS, elapsed);
        if self.errored {
            *st.request_errors_total
                .entry(self.labels.clone())
                .or_insert(0) += 1;
        }
    }
}
