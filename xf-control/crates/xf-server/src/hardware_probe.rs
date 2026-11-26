use nvml_wrapper::Nvml;
use serde::Serialize;
use serde_json::{json, Value};
use sysinfo::System;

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
    let mut sys = System::new_all();
    sys.refresh_memory();
    sys.refresh_cpu_usage();

    let cpu_count = sys.cpus().len();
    let cpu_utilization = if cpu_count > 0 {
        sys.cpus().iter().map(|c| c.cpu_usage()).sum::<f32>() / cpu_count as f32
    } else {
        0.0
    };

    HostHardwareSnapshot {
        cpu_count,
        cpu_utilization,
        mem_total_bytes: sys.total_memory(),
        mem_used_bytes: sys.used_memory(),
        mem_available_bytes: sys.available_memory(),
        gpus: collect_nvml_gpus(),
    }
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

pub fn format_cluster_info(bind_addr: &str, hw: &HostHardwareSnapshot, detailed: bool) -> Value {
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

    let mut worker_entry = json!({
        "address": bind_addr,
        "node_type": "Worker",
        "cpu_count": hw.cpu_count,
        "cpu_utilization": hw.cpu_utilization,
        "mem_total": hw.mem_total_bytes,
        "mem_used": hw.mem_used_bytes,
        "mem_available": hw.mem_available_bytes,
        "gpu_count": hw.gpus.len(),
    });
    if detailed {
        if let Some(obj) = worker_entry.as_object_mut() {
            obj.insert("gpus".to_string(), Value::Object(gpu_map));
        }
    }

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
