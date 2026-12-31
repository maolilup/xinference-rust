use std::sync::{LazyLock, Mutex};

use nvml_wrapper::Nvml;
use serde::Serialize;
use serde_json::{json, Value};
use sysinfo::System;

// CPU utilization is calculated from successive measurements by sysinfo.
static HOST_SYSTEM: LazyLock<Mutex<System>> = LazyLock::new(|| Mutex::new(System::new()));

#[derive(Debug, Clone, Serialize)]
pub struct GpuSnapshot {
    pub index: u32,
    pub name: String,
    pub uuid: String,
    pub mem_total_bytes: u64,
    pub mem_used_bytes: u64,
    pub mem_free_bytes: u64,
    pub gpu_util_percent: u32,
}

#[derive(Debug, Clone, Serialize)]
pub struct HostHardwareSnapshot {
    pub cpu_count: usize,
    pub cpu_utilization: f32,
    pub mem_total_bytes: u64,
    pub mem_used_bytes: u64,
    pub mem_available_bytes: u64,
    pub gpus: Vec<GpuSnapshot>,
}

/// Probe host CPU, RAM, and NVIDIA GPU via `sysinfo` + `nvml-wrapper` (zero Torch/CUDA DLLs).
pub fn collect_hardware_snapshot() -> HostHardwareSnapshot {
    let mut snapshot = {
        let mut sys = HOST_SYSTEM.lock().unwrap_or_else(|err| err.into_inner());
        sys.refresh_memory();
        sys.refresh_cpu_usage();
        HostHardwareSnapshot {
            cpu_count: sys.cpus().len(),
            cpu_utilization: sys.global_cpu_usage(),
            mem_total_bytes: sys.total_memory(),
            mem_used_bytes: sys.used_memory(),
            mem_available_bytes: sys.available_memory(),
            gpus: Vec::new(),
        }
    };
    snapshot.gpus = collect_nvml_gpus();
    snapshot
}

fn collect_nvml_gpus() -> Vec<GpuSnapshot> {
    let Ok(nvml) = Nvml::init() else {
        return Vec::new();
    };
    let Ok(count) = nvml.device_count() else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(count as usize);
    for idx in 0..count {
        let Ok(dev) = nvml.device_by_index(idx) else {
            continue;
        };
        let name = dev.name().unwrap_or_else(|_| format!("GPU-{idx}"));
        let uuid = dev.uuid().unwrap_or_default();
        let (mem_total_bytes, mem_used_bytes, mem_free_bytes) = match dev.memory_info() {
            Ok(m) => (m.total, m.used, m.free),
            Err(_) => (0, 0, 0),
        };
        let gpu_util_percent = dev.utilization_rates().map(|u| u.gpu).unwrap_or(0);
        out.push(GpuSnapshot {
            index: idx,
            name,
            uuid,
            mem_total_bytes,
            mem_used_bytes,
            mem_free_bytes,
            gpu_util_percent,
        });
    }
    out
}

pub fn format_cluster_info(
    bind_addr: &str,
    hw: &HostHardwareSnapshot,
    detailed: bool,
    worker_version: &str,
) -> Value {
    const BYTES_PER_MIB: u64 = 1024 * 1024;
    let gpu_count = hw.gpus.len();
    let vram_total: u64 = hw.gpus.iter().map(|gpu| gpu.mem_total_bytes).sum();
    if !detailed {
        let worker_total = if vram_total > 0 {
            json!(format!("{}MiB", vram_total / BYTES_PER_MIB))
        } else {
            json!(0)
        };
        return json!([
            {"node_type": "Supervisor", "ip_address": bind_addr, "gpu_count": 0, "gpu_vram_total": 0},
            {"node_type": "Worker", "ip_address": bind_addr, "gpu_count": gpu_count, "gpu_vram_total": worker_total},
        ]);
    }

    let mut supervisor = serde_json::Map::from_iter([
        ("ip_address".into(), json!(bind_addr)),
        ("cpu_count".into(), json!(hw.cpu_count)),
        (
            "cpu_available".into(),
            json!(hw.cpu_count as f64 * (1.0 - f64::from(hw.cpu_utilization) / 100.0)),
        ),
        ("mem_used".into(), json!(hw.mem_used_bytes)),
        ("mem_available".into(), json!(hw.mem_available_bytes)),
        ("mem_total".into(), json!(hw.mem_total_bytes)),
    ]);
    let mut worker = supervisor.clone();
    supervisor.extend([
        ("node_type".into(), json!("Supervisor")),
        ("gpu_count".into(), json!(0)),
        ("gpu_vram_total".into(), json!(0)),
        ("gpu_vram_available".into(), json!(0)),
        ("gpu_utilization".into(), Value::Null),
    ]);
    let utilization = (gpu_count > 0).then(|| {
        hw.gpus
            .iter()
            .map(|gpu| f64::from(gpu.gpu_util_percent))
            .sum::<f64>()
            / gpu_count as f64
    });
    let devices: Vec<_> = hw.gpus.iter().map(|gpu| json!({
        "index": gpu.index.to_string(),
        "name": gpu.name,
        "utilization": gpu.gpu_util_percent,
        "memory_used": gpu.mem_used_bytes,
        "memory_total": gpu.mem_total_bytes,
        "memory_available": gpu.mem_free_bytes,
    })).collect();
    worker.extend([
        ("gpus".into(), Value::Array(devices)),
        ("node_type".into(), json!("Worker")),
        ("gpu_count".into(), json!(gpu_count)),
        ("gpu_vram_total".into(), json!(vram_total)),
        (
            "gpu_vram_available".into(),
            json!(hw.gpus.iter().map(|gpu| gpu.mem_free_bytes).sum::<u64>()),
        ),
        ("gpu_utilization".into(), json!(utilization)),
        ("software_version".into(), json!(worker_version)),
    ]);
    json!([supervisor, worker])
}

pub(crate) fn format_benchmark_hardware(bind_addr: &str, hw: &HostHardwareSnapshot) -> Value {
    let mut gpu_map = serde_json::Map::new();
    for g in &hw.gpus {
        gpu_map.insert(
            format!("gpu-{}", g.index),
            json!({
                "name": g.name,
                "uuid": g.uuid,
                "mem_total": g.mem_total_bytes,
                "mem_used": g.mem_used_bytes,
                "mem_free": g.mem_free_bytes,
                "mem_usage": if g.mem_total_bytes > 0 { g.mem_used_bytes as f64 / g.mem_total_bytes as f64 } else { 0.0 },
                "gpu_util": g.gpu_util_percent,
            }),
        );
    }

    let worker_entry = json!({
        "address": bind_addr,
        "node_type": "Worker",
        "cpu_count": hw.cpu_count,
        "cpu_utilization": hw.cpu_utilization,
        "mem_total": hw.mem_total_bytes,
        "mem_used": hw.mem_used_bytes,
        "mem_available": hw.mem_available_bytes,
        "gpu_count": hw.gpus.len(),
        "gpus": gpu_map,
    });

    json!([
        {
            "address": bind_addr,
            "node_type": "Supervisor",
            "cpu_count": hw.cpu_count,
            "mem_total": hw.mem_total_bytes,
            "mem_used": hw.mem_used_bytes,
        },
        worker_entry
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cluster_info_matches_upstream_basic_and_detailed_units() {
        let gpu = |index, gpu_util_percent| GpuSnapshot {
            index,
            name: format!("GPU-{index}"),
            uuid: String::new(),
            mem_total_bytes: 1_048_576_000,
            mem_used_bytes: 262_144_000,
            mem_free_bytes: 786_432_000,
            gpu_util_percent,
        };
        let hardware = HostHardwareSnapshot {
            cpu_count: 8,
            cpu_utilization: 25.0,
            mem_total_bytes: 20_000,
            mem_used_bytes: 10_000,
            mem_available_bytes: 12_000,
            gpus: vec![gpu(0, 50), gpu(1, 75)],
        };
        let address = "127.0.0.1:19997";
        let basic = format_cluster_info(address, &hardware, false, "4.2.1");
        assert_eq!(
            basic,
            json!([
                {"node_type": "Supervisor", "ip_address": address, "gpu_count": 0, "gpu_vram_total": 0},
                {"node_type": "Worker", "ip_address": address, "gpu_count": 2, "gpu_vram_total": "2000MiB"},
            ])
        );
        let detailed = format_cluster_info(address, &hardware, true, "4.2.1");
        assert_eq!(
            detailed,
            json!([
                {"node_type": "Supervisor", "ip_address": address, "cpu_count": 8, "cpu_available": 6.0,
                 "mem_total": 20_000, "mem_used": 10_000, "mem_available": 12_000, "gpu_count": 0,
                 "gpu_vram_total": 0, "gpu_vram_available": 0, "gpu_utilization": null},
                {"node_type": "Worker", "ip_address": address, "cpu_count": 8, "cpu_available": 6.0,
                 "mem_total": 20_000, "mem_used": 10_000, "mem_available": 12_000, "gpu_count": 2,
                 "gpu_vram_total": 2_097_152_000_u64, "gpu_vram_available": 1_572_864_000_u64,
                 "gpus": [
                    {"index":"0", "name":"GPU-0", "utilization":50, "memory_used":262144000,
                     "memory_total":1048576000, "memory_available":786432000},
                    {"index":"1", "name":"GPU-1", "utilization":75, "memory_used":262144000,
                     "memory_total":1048576000, "memory_available":786432000}
                 ],
                 "gpu_utilization": 62.5, "software_version": "4.2.1"},
            ])
        );
    }
}
