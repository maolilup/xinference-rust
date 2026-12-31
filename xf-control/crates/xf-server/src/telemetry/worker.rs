use opentelemetry::{metrics::Meter, KeyValue};
use std::time::Duration;
use xf_server::hardware_probe::collect_hardware_snapshot;

pub(super) fn sample(
    meter: Meter,
    addr: String,
    interval: Duration,
) -> tokio::task::JoinHandle<()> {
    let gauge = |name, unit| meter.u64_gauge(name).with_unit(unit).build();
    let count = gauge("xinference.worker.cpu.count", "{cores}");
    let cpu = meter
        .f64_gauge("xinference.worker.cpu.utilization")
        .with_unit("1")
        .build();
    let used = gauge("xinference.worker.memory.used", "By");
    let total = gauge("xinference.worker.memory.total", "By");
    let gpu = gauge("xinference.worker.gpu.utilization", "%");
    let gu = gauge("xinference.worker.gpu.memory.used", "By");
    let gt = gauge("xinference.worker.gpu.memory.total", "By");
    let gf = gauge("xinference.worker.gpu.memory.free", "By");
    tokio::spawn(async move {
        let labels = [KeyValue::new("worker_address", addr)];
        let mut ticks = tokio::time::interval(interval);
        ticks.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            ticks.tick().await;
            let Ok(hw) = tokio::task::spawn_blocking(collect_hardware_snapshot).await else {
                continue;
            };
            count.record(hw.cpu_count as u64, &labels);
            cpu.record(hw.cpu_utilization as f64 / 100.0, &labels);
            used.record(hw.mem_used_bytes, &labels);
            total.record(hw.mem_total_bytes, &labels);
            for card in hw.gpus {
                let attrs = [
                    labels[0].clone(),
                    KeyValue::new("gpu_index", card.index.to_string()),
                    KeyValue::new("gpu_name", card.name),
                ];
                gpu.record(card.gpu_util_percent.into(), &attrs);
                gu.record(card.mem_used_bytes, &attrs);
                gt.record(card.mem_total_bytes, &attrs);
                gf.record(card.mem_free_bytes, &attrs);
            }
        }
    })
}
