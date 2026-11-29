use std::collections::BTreeMap;
use std::fmt::Write as _;

use axum::extract::State;
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use serde_json::Value;

use crate::app_state::SharedState;
use crate::hardware_probe::collect_hardware_snapshot;
use crate::metrics_registry::format_label_pairs;
use crate::routes::cluster_routes::CONTRACT_VERSION;

fn is_metrics_disabled() -> bool {
    std::env::var("XINFERENCE_DISABLE_METRICS")
        .ok()
        .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
        .unwrap_or(false)
}

pub async fn get_metrics(State(state): State<SharedState>) -> Response {
    if is_metrics_disabled() {
        return (StatusCode::NOT_FOUND, "Prometheus metrics are disabled").into_response();
    }

    let uptime = state.started_at.elapsed().as_secs_f64();
    let hw = collect_hardware_snapshot();
    let models = state.supervisor.list_models();
    let instances = state.supervisor.list_instances();
    let cluster_name = state
        .monitor_config
        .get_all()
        .ok()
        .and_then(|m| m.get("cluster_name").cloned())
        .unwrap_or_default();
    let (active_keys, expired_keys) = state.auth.api_key_counts().unwrap_or_default();
    let (banned_ips, banned_keys) = state.auth.rate_limiter().active_ban_counts();
    let home_str = state.paths.xinference_home.to_string_lossy();
    let worker_addr = state.bind_addr.as_str();

    let mut body = String::new();

    body.push_str("# TYPE xinference:build_info gauge\n");
    let mut build_pairs = vec![
        ("version", CONTRACT_VERSION),
        ("python_version", "rust-control-plane"),
        ("xinference_role", "supervisor"),
        ("supervisor_address", worker_addr),
    ];
    if !cluster_name.is_empty() {
        build_pairs.push(("cluster", cluster_name.as_str()));
    }
    let _ = writeln!(
        body,
        "xinference:build_info{} 1",
        format_label_pairs(&build_pairs)
    );

    body.push_str("# TYPE xinference:config_info gauge\n");
    let mut cfg_pairs = vec![
        ("xinference_home", home_str.as_ref()),
        ("xinference_role", "supervisor"),
        ("supervisor_address", worker_addr),
    ];
    if !cluster_name.is_empty() {
        cfg_pairs.push(("cluster", cluster_name.as_str()));
    }
    let _ = writeln!(
        body,
        "xinference:config_info{} 1",
        format_label_pairs(&cfg_pairs)
    );

    body.push_str("# TYPE xinference:supervisor_uptime_seconds gauge\n");
    let _ = writeln!(body, "xinference:supervisor_uptime_seconds {uptime:.3}");
    body.push_str("# TYPE xinference:workers_total gauge\n");
    body.push_str("xinference:workers_total 1\n");

    let mut type_counts: BTreeMap<String, usize> = BTreeMap::new();
    for info in models.values() {
        let mtype = info
            .get("model_type")
            .and_then(Value::as_str)
            .unwrap_or("unknown")
            .to_string();
        *type_counts.entry(mtype).or_insert(0) += 1;
    }
    if !type_counts.is_empty() {
        body.push_str("# TYPE xinference:models_loaded_total gauge\n");
        for (mtype, count) in &type_counts {
            let _ = writeln!(
                body,
                "xinference:models_loaded_total{} {}",
                format_label_pairs(&[("model_type", mtype.as_str())]),
                count
            );
        }
    }

    body.push_str("# TYPE xinference:worker_cpu_utilization gauge\n");
    let _ = writeln!(
        body,
        "xinference:worker_cpu_utilization{} {:.4}",
        format_label_pairs(&[("worker_address", worker_addr)]),
        hw.cpu_utilization / 100.0
    );
    body.push_str("# TYPE xinference:worker_memory_total_bytes gauge\n");
    let _ = writeln!(
        body,
        "xinference:worker_memory_total_bytes{} {}",
        format_label_pairs(&[("worker_address", worker_addr)]),
        hw.mem_total_bytes
    );
    body.push_str("# TYPE xinference:worker_memory_used_bytes gauge\n");
    let _ = writeln!(
        body,
        "xinference:worker_memory_used_bytes{} {}",
        format_label_pairs(&[("worker_address", worker_addr)]),
        hw.mem_used_bytes
    );

    if !hw.gpus.is_empty() {
        body.push_str("# TYPE xinference:worker_gpu_utilization_percent gauge\n");
        for g in &hw.gpus {
            let idx = g.index.to_string();
            let _ = writeln!(
                body,
                "xinference:worker_gpu_utilization_percent{} {}",
                format_label_pairs(&[
                    ("worker_address", worker_addr),
                    ("gpu_index", idx.as_str()),
                    ("gpu_name", g.name.as_str()),
                ]),
                g.gpu_util_percent
            );
        }
        body.push_str("# TYPE xinference:worker_gpu_memory_used_bytes gauge\n");
        for g in &hw.gpus {
            let idx = g.index.to_string();
            let _ = writeln!(
                body,
                "xinference:worker_gpu_memory_used_bytes{} {}",
                format_label_pairs(&[
                    ("worker_address", worker_addr),
                    ("gpu_index", idx.as_str()),
                    ("gpu_name", g.name.as_str()),
                ]),
                g.mem_used_bytes
            );
        }
        body.push_str("# TYPE xinference:worker_gpu_memory_total_bytes gauge\n");
        for g in &hw.gpus {
            let idx = g.index.to_string();
            let _ = writeln!(
                body,
                "xinference:worker_gpu_memory_total_bytes{} {}",
                format_label_pairs(&[
                    ("worker_address", worker_addr),
                    ("gpu_index", idx.as_str()),
                    ("gpu_name", g.name.as_str()),
                ]),
                g.mem_total_bytes
            );
        }
    }

    if !models.is_empty() {
        body.push_str("# TYPE xinference:model_info gauge\n");
        let mut sorted_uids: Vec<&String> = models.keys().collect();
        sorted_uids.sort();
        for uid in &sorted_uids {
            let info = &models[*uid];
            let mname = info
                .get("model_name")
                .and_then(Value::as_str)
                .unwrap_or("unknown");
            let mtype = info
                .get("model_type")
                .and_then(Value::as_str)
                .unwrap_or("unknown");
            let rep = info
                .get("replica")
                .and_then(Value::as_u64)
                .unwrap_or(1)
                .to_string();
            let _ = writeln!(
                body,
                "xinference:model_info{} 1",
                format_label_pairs(&[
                    ("model_uid", uid.as_str()),
                    ("model_name", mname),
                    ("model_type", mtype),
                    ("worker_address", worker_addr),
                    ("replica_on_worker", rep.as_str()),
                    ("replica_total", rep.as_str()),
                ])
            );
        }

        let mut gpu_binding_lines = Vec::new();
        for uid in &sorted_uids {
            let info = &models[*uid];
            let mname = info
                .get("model_name")
                .and_then(Value::as_str)
                .unwrap_or("unknown");
            let mtype = info
                .get("model_type")
                .and_then(Value::as_str)
                .unwrap_or("unknown");
            if let Ok(replicas) = state.supervisor.get_replicas(uid) {
                for rep in replicas {
                    let rep_idx = rep.replica_id.to_string();
                    for gpu_idx in rep.gpu_idx {
                        gpu_binding_lines.push(format!(
                            "xinference:model_gpu_binding{} 1\n",
                            format_label_pairs(&[
                                ("model_uid", uid.as_str()),
                                ("model_name", mname),
                                ("model_type", mtype),
                                ("worker_address", worker_addr),
                                ("gpu_index", gpu_idx.as_str()),
                                ("replica_index", rep_idx.as_str()),
                            ])
                        ));
                    }
                }
            }
        }
        if !gpu_binding_lines.is_empty() {
            body.push_str("# TYPE xinference:model_gpu_binding gauge\n");
            for line in gpu_binding_lines {
                body.push_str(&line);
            }
        }
    }

    if !instances.is_empty() {
        body.push_str("# TYPE xinference:model_status gauge\n");
        let mut sorted_insts = instances;
        sorted_insts.sort_by(|a, b| a.model_uid.cmp(&b.model_uid));
        for inst in sorted_insts {
            let _ = writeln!(
                body,
                "xinference:model_status{} 1",
                format_label_pairs(&[
                    ("model_uid", inst.model_uid.as_str()),
                    ("model_name", inst.model_name.as_str()),
                    ("status", inst.status.as_str()),
                ])
            );
        }
    }

    body.push_str("# TYPE xinference:api_keys_active_total gauge\n");
    let _ = writeln!(body, "xinference:api_keys_active_total {active_keys}");
    body.push_str("# TYPE xinference:api_keys_expired_total gauge\n");
    let _ = writeln!(body, "xinference:api_keys_expired_total {expired_keys}");
    body.push_str("# TYPE xinference:banned_ips_total gauge\n");
    let _ = writeln!(body, "xinference:banned_ips_total {banned_ips}");
    body.push_str("# TYPE xinference:banned_keys_total gauge\n");
    let _ = writeln!(body, "xinference:banned_keys_total {banned_keys}");

    state.metrics.append_prometheus_series(&mut body);

    let mut resp = (StatusCode::OK, body).into_response();
    resp.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/plain; version=0.0.4; charset=utf-8"),
    );
    resp
}
