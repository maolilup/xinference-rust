//! Low-frequency model lifecycle events for the terminal and runtime.log.
use super::WORKER_PROGRESS_LOG_TARGET;
use serde_json::Value;
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Environment {
    Existing,
    ExistingUnderLock,
    Created,
    CreatedSide,
    Base,
}

impl Environment {
    pub(crate) fn log(self, model_uid: &str, engine: Option<&str>, start: Instant) {
        let venv_reused = matches!(self, Self::Existing | Self::ExistingUnderLock);
        tracing::info!(target: WORKER_PROGRESS_LOG_TARGET, ?model_uid, ?engine,
            environment = ?self, venv_reused, environment_ms = ms(start.elapsed()),
            "Model environment ready");
    }
}

pub(crate) fn ms(duration: Duration) -> f64 {
    duration.as_micros() as f64 / 1000.0
}

// Never forward arbitrary worker metadata or request parameters to runtime.log.
fn timing(value: &Value) -> Option<f64> {
    value.as_f64().filter(|v| v.is_finite() && *v >= 0.0)
}

fn registration(detail: &Value) -> &'static str {
    match detail["registration"].as_str() {
        Some("single_engine") => "single_engine",
        Some("single_embedding") => "single_embedding",
        Some("full") => "full",
        _ => "unknown",
    }
}

pub(crate) fn loaded(
    worker_id: &str,
    generation: u64,
    startup: Duration,
    load: Duration,
    meta: &mut Value,
) {
    let detail = meta
        .as_object_mut()
        .and_then(|m| m.remove("_xf_timing"))
        .unwrap_or_default();
    let mode = registration(&detail);
    tracing::info!(target: WORKER_PROGRESS_LOG_TARGET, ?worker_id, generation,
        registration = mode,
        single_engine_hit = (mode != "unknown").then_some(mode == "single_engine"),
        spawn_hello_ms = ms(startup), load_rpc_ms = ms(load),
        register_ms = timing(&meta["register_ms"]),
        bootstrap_ms = timing(&detail["bootstrap_ms"]),
        llm_import_ms = timing(&detail["llm_import_ms"]),
        engine_import_ms = timing(&detail["engine_import_ms"]),
        metadata_ms = timing(&detail["metadata_ms"]),
        fallback_import_ms = timing(&detail["fallback_import_ms"]),
        registry_finish_ms = timing(&detail["registry_finish_ms"]),
        create_ms = timing(&meta["create_ms"]),
        model_load_ms = timing(&meta["model_load_ms"]),
        post_load_ms = timing(&detail["post_load_ms"]),
        bootstrap_cpu_ms = timing(&detail["bootstrap_cpu_ms"]),
        bootstrap_read_ops = detail["bootstrap_read_ops"].as_u64(),
        bootstrap_read_bytes = detail["bootstrap_read_bytes"].as_u64(),
        llm_import_cpu_ms = timing(&detail["llm_import_cpu_ms"]),
        llm_import_read_ops = detail["llm_import_read_ops"].as_u64(),
        llm_import_read_bytes = detail["llm_import_read_bytes"].as_u64(),
        torch_loaded = detail["torch_loaded"].as_bool(),
        openai_loaded = detail["openai_loaded"].as_bool(),
        torch_import_ms = timing(&detail["torch_import_ms"]),
        openai_import_ms = timing(&detail["openai_import_ms"]),
        gguf_cache_hit = detail["gguf_cache_hit"].as_bool(),
        gpu_estimate_ok = detail["gpu_estimate_ok"].as_bool(),
        gpu_estimate_ms = timing(&detail["gpu_estimate_ms"]),
        "Model load timing");
}

pub(crate) fn unloaded(
    worker_id: &str,
    generation: u64,
    reply: Option<&Value>,
    unload: Duration,
    shutdown: Duration,
    forced: Option<bool>,
) {
    let detail = &reply.unwrap_or(&Value::Null)["_xf_timing"];
    tracing::info!(target: WORKER_PROGRESS_LOG_TARGET, ?worker_id, generation,
        unload_ok = reply.is_some(), shutdown_ok = forced.is_some(), forced_terminate = forced,
        unload_rpc_ms = ms(unload), shutdown_ms = ms(shutdown),
        drain_ms = timing(&detail["drain_ms"]), release_ms = timing(&detail["release_ms"]),
        gc_ms = timing(&detail["gc_ms"]), cuda_cleanup_ms = timing(&detail["cuda_cleanup_ms"]),
        "Model unload timing");
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn diagnostics_stay_private_and_old_workers_remain_compatible() {
        for mut meta in [
            json!({"status":"loaded"}),
            json!({
                "status":"loaded","_xf_timing":{"registration":"single_engine","metadata_ms":1.5}
            }),
        ] {
            loaded("test", 1, Duration::ZERO, Duration::ZERO, &mut meta);
            assert_eq!(meta, json!({"status":"loaded"}));
        }
        assert_eq!(
            registration(&json!({"registration":"user input"})),
            "unknown"
        );
        assert_eq!(timing(&json!(-1)), None);
        assert_eq!(timing(&json!("1")), None);
        assert_eq!(timing(&json!(1.5)), Some(1.5));
    }
}
