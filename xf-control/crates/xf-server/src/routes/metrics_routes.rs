use axum::extract::State;
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};

use crate::app_state::SharedState;
use crate::hardware_probe::collect_hardware_snapshot;

pub async fn get_metrics(State(state): State<SharedState>) -> Response {
    let uptime = state.started_at.elapsed().as_secs_f64();
    let hw = collect_hardware_snapshot();
    let active_keys = state
        .auth
        .list_api_keys(None)
        .map(|ks| ks.into_iter().filter(|k| k.enabled).count())
        .unwrap_or(0);
    let (banned_ips, banned_keys) = state.auth.rate_limiter().active_ban_counts();

    let mut body = String::new();
    body.push_str("# TYPE xinference_supervisor_uptime_seconds gauge\n");
    body.push_str(&format!(
        "xinference_supervisor_uptime_seconds {uptime:.3}\n"
    ));
    body.push_str("# TYPE xinference_workers_total gauge\n");
    body.push_str("xinference_workers_total 1\n");
    body.push_str("# TYPE xinference_models_loaded_total gauge\n");
    body.push_str("xinference_models_loaded_total 0\n");
    body.push_str("# TYPE xinference_api_keys_active_total gauge\n");
    body.push_str(&format!("xinference_api_keys_active_total {active_keys}\n"));
    body.push_str("# TYPE xinference_banned_ips_total gauge\n");
    body.push_str(&format!("xinference_banned_ips_total {banned_ips}\n"));
    body.push_str("# TYPE xinference_banned_keys_total gauge\n");
    body.push_str(&format!("xinference_banned_keys_total {banned_keys}\n"));
    body.push_str("# TYPE xinference_worker_memory_total_bytes gauge\n");
    body.push_str(&format!(
        "xinference_worker_memory_total_bytes {}\n",
        hw.mem_total_bytes
    ));
    body.push_str("# TYPE xinference_worker_memory_used_bytes gauge\n");
    body.push_str(&format!(
        "xinference_worker_memory_used_bytes {}\n",
        hw.mem_used_bytes
    ));
    for g in &hw.gpus {
        body.push_str(&format!(
            "xinference_worker_gpu_memory_total_bytes{{gpu=\"{}\",name=\"{}\"}} {}\n",
            g.index, g.name, g.mem_total_bytes
        ));
        body.push_str(&format!(
            "xinference_worker_gpu_memory_used_bytes{{gpu=\"{}\",name=\"{}\"}} {}\n",
            g.index, g.name, g.mem_used_bytes
        ));
        body.push_str(&format!(
            "xinference_worker_gpu_utilization_percent{{gpu=\"{}\",name=\"{}\"}} {}\n",
            g.index, g.name, g.gpu_util_percent
        ));
    }

    let mut resp = (StatusCode::OK, body).into_response();
    resp.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/plain; version=0.0.4; charset=utf-8"),
    );
    resp
}
