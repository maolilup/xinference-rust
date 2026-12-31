use super::SystemSettingsError;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{collections::BTreeMap, path::Path};

#[derive(Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OtelOptions {
    pub enable_otel: bool,
    pub otlp_base_endpoint: String,
    pub otlp_trace_endpoint: String,
    pub otlp_metric_endpoint: String,
    pub otlp_api_key: String,
    pub otel_exporter_otlp_protocol: String,
    pub otel_sampling_rate: f64,
    pub otel_batch_export_schedule_delay: u32,
    pub otel_max_queue_size: u32,
    pub otel_max_export_batch_size: u32,
    pub otel_metric_export_interval: u32,
    pub otel_batch_export_timeout: u32,
    pub otel_metric_export_timeout: u32,
}

fn invalid(msg: &str) -> SystemSettingsError {
    SystemSettingsError::Validation(msg.into())
}

fn env_key(key: &str) -> String {
    format!("XINFERENCE_{}", key.to_ascii_uppercase())
}

impl OtelOptions {
    fn from_env() -> Self {
        let get = |k| {
            std::env::var(env_key(k))
                .unwrap_or_default()
                .trim()
                .to_owned()
        };
        let positive = |k, default| {
            get(k)
                .parse::<u32>()
                .ok()
                .filter(|v| *v > 0)
                .unwrap_or(default)
        };
        let queue = positive("otel_max_queue_size", 2048);
        let batch = positive("otel_max_export_batch_size", 512);
        let base = get("otlp_base_endpoint");
        let base = base.trim_end_matches('/');
        Self {
            enable_otel: matches!(
                get("enable_otel").to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            ),
            otlp_base_endpoint: if base.is_empty() {
                "http://localhost:4318"
            } else {
                base
            }
            .into(),
            otlp_trace_endpoint: get("otlp_trace_endpoint"),
            otlp_metric_endpoint: get("otlp_metric_endpoint"),
            otlp_api_key: get("otlp_api_key"),
            otel_exporter_otlp_protocol: if get("otel_exporter_otlp_protocol")
                .eq_ignore_ascii_case("grpc")
            {
                "grpc"
            } else {
                "http/protobuf"
            }
            .into(),
            otel_sampling_rate: get("otel_sampling_rate")
                .parse::<f64>()
                .ok()
                .filter(|v| (0.0..=1.0).contains(v))
                .unwrap_or(0.1),
            otel_batch_export_schedule_delay: positive("otel_batch_export_schedule_delay", 5000),
            otel_max_queue_size: queue,
            otel_max_export_batch_size: if batch > queue { 512.min(queue) } else { batch },
            otel_metric_export_interval: positive("otel_metric_export_interval", 60000),
            otel_batch_export_timeout: positive("otel_batch_export_timeout", 10000),
            otel_metric_export_timeout: positive("otel_metric_export_timeout", 30000),
        }
    }

    fn parse(data: &Value) -> Result<Self, SystemSettingsError> {
        let mut o: Self = serde_json::from_value(data.clone())
            .map_err(|_| invalid("Invalid OpenTelemetry fields"))?;
        o.otlp_base_endpoint = o.otlp_base_endpoint.trim().trim_end_matches('/').into();
        o.otlp_trace_endpoint = o.otlp_trace_endpoint.trim().into();
        o.otlp_metric_endpoint = o.otlp_metric_endpoint.trim().into();
        o.otlp_api_key = o.otlp_api_key.trim().into();
        if o.otlp_base_endpoint.is_empty() {
            return Err(invalid("otlp_base_endpoint must not be empty"));
        }
        if !matches!(
            o.otel_exporter_otlp_protocol.as_str(),
            "http/protobuf" | "grpc"
        ) || !(0.0..=1.0).contains(&o.otel_sampling_rate)
            || [
                o.otel_batch_export_schedule_delay,
                o.otel_max_queue_size,
                o.otel_max_export_batch_size,
                o.otel_metric_export_interval,
                o.otel_batch_export_timeout,
                o.otel_metric_export_timeout,
            ]
            .contains(&0)
        {
            return Err(invalid(
                "Invalid OpenTelemetry protocol, sampling rate or positive integer",
            ));
        }
        if o.otel_max_export_batch_size > o.otel_max_queue_size {
            return Err(invalid(
                "otel_max_export_batch_size must not exceed otel_max_queue_size",
            ));
        }
        Ok(o)
    }
}

pub(super) struct Telemetry {
    startup: OtelOptions,
    pub(super) runtime: OtelOptions,
    pub(super) initialized: bool,
    pub(super) current: OtelOptions,
}

impl Telemetry {
    pub(super) fn open(path: &Path) -> Self {
        let startup = OtelOptions::from_env();
        let current = std::fs::read(path)
            .ok()
            .and_then(|b| serde_json::from_slice::<Value>(&b).ok())
            .filter(|v| v["version"] == 1)
            .and_then(|v| OtelOptions::parse(&v["observability"]["opentelemetry"]).ok())
            .unwrap_or_else(|| startup.clone());
        Self {
            startup,
            runtime: current.clone(),
            initialized: false,
            current,
        }
    }

    pub(super) fn public(&self) -> Value {
        let mut options = json!(self.current);
        let key: Vec<char> = self.current.otlp_api_key.chars().collect();
        if !key.is_empty() {
            options["otlp_api_key"] = if key.len() <= 8 {
                json!("********")
            } else {
                json!(format!(
                    "{}********{}",
                    key[..4].iter().collect::<String>(),
                    key[key.len() - 4..].iter().collect::<String>()
                ))
            };
        }
        let error = (self.runtime.enable_otel && !self.initialized)
            .then_some("OpenTelemetry initialization failed. Check collector endpoint and protocol.");
        let pending = self.runtime != self.current || error.is_some();
        json!({"opentelemetry":options,"runtime_enable_otel":self.runtime.enable_otel,
            "restart_required":pending,"restart_supported":false,"restart_error":error,
            "restart_components": if pending {json!(["api"])} else {json!([])}})
    }

    pub(super) fn prepare(
        &self,
        body: Option<&Value>,
        doc: &mut Value,
    ) -> Result<OtelOptions, SystemSettingsError> {
        if let Some(body) = body {
            if body.as_object().is_none_or(|m| {
                m.keys().any(|k| {
                    !matches!(
                        k.as_str(),
                        "opentelemetry"
                            | "restart_required"
                            | "runtime_enable_otel"
                            | "restart_supported"
                            | "restart_error"
                            | "restart_components"
                    )
                })
            }) {
                return Err(invalid("Invalid observability settings"));
            }
            let mut next = OtelOptions::parse(&body["opentelemetry"])?;
            if next.otlp_api_key.contains('*') {
                next.otlp_api_key = self.current.otlp_api_key.clone();
            }
            doc["observability"]["opentelemetry"] = json!(next);
            return Ok(next);
        }
        if let Some(section) = doc.get_mut("observability").and_then(Value::as_object_mut) {
            section.remove("opentelemetry");
            if section.is_empty() {
                doc.as_object_mut().unwrap().remove("observability");
            }
        }
        Ok(self.startup.clone())
    }

    pub(super) fn apply(&self, env: &mut BTreeMap<String, String>) {
        for (key, val) in json!(self.current).as_object().unwrap() {
            let name = env_key(key);
            if val.as_str() == Some("") {
                env.remove(&name);
            } else {
                env.insert(
                    name,
                    val.as_str()
                        .map(str::to_owned)
                        .unwrap_or_else(|| val.to_string()),
                );
            }
        }
    }
}

#[test]
fn observability_and_system_settings_survive_independent_resets() {
    use super::SystemSettingsStore;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("settings.json");
    let store = SystemSettingsStore::open(&path).unwrap();
    let mut body = store.observability_public();
    body["opentelemetry"]["otlp_api_key"] = json!("abcd_private_efgh");
    body["opentelemetry"]["otlp_base_endpoint"] = json!("http://localhost:7777/");
    let masked = store.update_observability(Some(&body)).unwrap();
    assert_eq!(masked["opentelemetry"]["otlp_api_key"], "abcd********efgh");
    assert_eq!(masked["restart_required"], true);
    store.update_observability(Some(&masked)).unwrap();
    store.save_public(&store.get_public()).unwrap();
    store.reset().unwrap();
    let reopened = SystemSettingsStore::open(&path).unwrap();
    let mut env = BTreeMap::new();
    reopened.apply_observability_env(&mut env);
    assert_eq!(env["XINFERENCE_OTLP_API_KEY"], "abcd_private_efgh");
    assert_eq!(
        env["XINFERENCE_OTLP_BASE_ENDPOINT"],
        "http://localhost:7777"
    );
    let before = std::fs::read(&path).unwrap();
    body["opentelemetry"]["otel_max_queue_size"] = json!(0);
    assert!(reopened.update_observability(Some(&body)).is_err());
    assert_eq!(std::fs::read(&path).unwrap(), before);
    reopened.save_public(&reopened.get_public()).unwrap();
    reopened.update_observability(None).unwrap();
    assert!(path.exists());
    reopened.reset().unwrap();
    assert!(!path.exists());
}
