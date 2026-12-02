use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{LazyLock, Mutex};
use std::time::{Duration, Instant};

use nvml_wrapper::{enums::device::UsedGpuMemory, Nvml};
use serde_json::{json, Value};
use sysinfo::{ProcessRefreshKind, ProcessesToUpdate, System};

use crate::SharedState;

type ModelProcesses = HashMap<String, Vec<u32>>;
type GpuBytes = BTreeMap<u32, u64>;
type ModelBytes = HashMap<String, GpuBytes>;

const COLLECTION_INTERVAL: Duration = Duration::from_secs(5);

#[derive(Default)]
struct Sample {
    requested_at: Option<Instant>,
    pending: bool,
    processes: ModelProcesses,
    memory: ModelBytes,
}

static SAMPLE: LazyLock<Mutex<Sample>> = LazyLock::new(|| Mutex::new(Sample::default()));

pub(crate) fn readings(state: &SharedState) -> ModelBytes {
    let processes = state.supervisor.running_gpu_processes();
    let mut sample = SAMPLE.lock().unwrap();
    if processes.is_empty() {
        sample.processes.clear();
        sample.memory.clear();
        return HashMap::new();
    }

    let due = sample.requested_at.is_none_or(|at| at.elapsed() >= COLLECTION_INTERVAL);
    if due && !sample.pending {
        sample.requested_at = Some(Instant::now());
        sample.pending = true;
        let to_probe = processes.clone();
        tokio::spawn(async move {
            let result = tokio::task::spawn_blocking(move || {
                let memory = probe(&to_probe);
                (to_probe, memory)
            }).await.unwrap_or_default();
            let mut cache = SAMPLE.lock().unwrap();
            (cache.processes, cache.memory) = result;
            cache.pending = false;
        });
    }

    // Never attach a previous model's result after its replicas were replaced or removed.
    sample.memory.iter().filter_map(|(uid, bytes)| {
        (processes.get(uid) == sample.processes.get(uid) && processes.contains_key(uid))
            .then(|| (uid.clone(), bytes.clone()))
    }).collect()
}

pub(crate) fn attach(model: &mut Value, worker: &str, bytes: &GpuBytes) {
    if let Some(fields) = model.as_object_mut() {
        fields.insert("gpu_memory".into(), json!({ (worker): bytes }));
    }
}

fn probe(models: &ModelProcesses) -> ModelBytes {
    let Ok(nvml) = Nvml::init() else { return HashMap::new() };
    let mut rows = Vec::new();
    for gpu in 0..nvml.device_count().unwrap_or(0) {
        let Ok(dev) = nvml.device_by_index(gpu) else { continue };
        let Ok(processes) = dev.running_compute_processes() else { continue };
        for process in processes {
            if let UsedGpuMemory::Used(bytes) = process.used_gpu_memory {
                rows.push((process.pid, gpu, bytes));
            }
        }
    }
    if rows.is_empty() {
        return HashMap::new();
    }
    let mut os = System::new();
    os.refresh_processes_specifics(ProcessesToUpdate::All, true, ProcessRefreshKind::new());
    let parents = os.processes().values().filter_map(|process| {
        let parent = os.process(process.parent()?)?;
        (parent.start_time() <= process.start_time())
            .then_some((process.pid().as_u32(), parent.pid().as_u32()))
    }).collect();
    aggregate(models, &parents, &rows)
}

fn aggregate(models: &ModelProcesses, parents: &HashMap<u32, u32>, rows: &[(u32, u32, u64)]) -> ModelBytes {
    let owners: HashMap<_, _> = models.iter().flat_map(|(uid, pids)| {
        pids.iter().map(move |pid| (*pid, uid))
    }).collect();
    let mut result: ModelBytes = HashMap::new();
    let mut recorded = HashSet::new();
    for &(mut pid, gpu, bytes) in rows {
        if !recorded.insert((pid, gpu)) { continue; }
        let mut visited = HashSet::new();
        while visited.insert(pid) {
            if let Some(uid) = owners.get(&pid) {
                let slot = result.entry((*uid).clone()).or_default().entry(gpu).or_default();
                *slot = slot.saturating_add(bytes);
                break;
            }
            let Some(&parent) = parents.get(&pid) else { break };
            pid = parent;
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adds_replica_descendants_and_excludes_unrelated_compute_processes() {
        let models = HashMap::from([("test".into(), vec![11, 13]), ("other".into(), vec![20])]);
        let parents = HashMap::from([(12, 11), (14, 13), (21, 20), (30, 31), (31, 30)]);
        let rows = [(11, 0, 64), (12, 0, 32), (14, 1, 16), (21, 0, 8), (12, 0, 32), (30, 0, 9)];
        let result = aggregate(&models, &parents, &rows);
        assert_eq!(result["test"], BTreeMap::from([(0, 96), (1, 16)]));
        assert_eq!(result["other"], BTreeMap::from([(0, 8)]));
        let mut model = json!({});
        attach(&mut model, "127.0.0.1:19997", &result["test"]);
        assert_eq!(model["gpu_memory"]["127.0.0.1:19997"], json!({ "0": 96, "1": 16 }));
    }
}
