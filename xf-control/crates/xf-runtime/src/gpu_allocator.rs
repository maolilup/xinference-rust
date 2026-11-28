use std::collections::{HashMap, HashSet};

use serde_json::Value;

use crate::replica_supervisor::SupervisorError;
use crate::resource_reservation::ResourceCoordinator;

/// Resolved GPU device placement and public UID for one replica.
#[derive(Debug, Clone)]
pub struct ReplicaGpuPlan {
    pub replica_id: usize,
    pub replica_model_uid: String,
    pub replica_uid: String,
    pub gpu_indices: Vec<String>,
    pub cuda_visible_devices: Option<String>,
    pub model_engine: Option<String>,
    pub engine_config: serde_json::Map<String, Value>,
}

/// Detect visible host GPU indices using `CUDA_VISIBLE_DEVICES` (if set) or NVML.
pub fn detect_host_gpu_indices() -> Vec<String> {
    if let Ok(raw) = std::env::var("CUDA_VISIBLE_DEVICES") {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed == "-1" {
            return Vec::new();
        }
        return trimmed
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty() && *s != "-1")
            .map(String::from)
            .collect();
    }
    match nvml_wrapper::Nvml::init().and_then(|nvml| nvml.device_count()) {
        Ok(cnt) => (0..cnt).map(|idx| idx.to_string()).collect(),
        Err(_) => Vec::new(),
    }
}

pub fn is_reserved_replica_uid(uid: &str) -> bool {
    if uid.ends_with("-rank0") {
        return true;
    }
    if let Some((_, suffix)) = uid.rsplit_once("-rep") {
        if !suffix.is_empty() && suffix.bytes().all(|b| b.is_ascii_digit()) {
            return true;
        }
    }
    false
}

/// Plan per-replica GPU assignments matching upstream `v4.2.0` rules:
/// - Ordinary launch (`allow_zero_as_cpu == false`): `n_gpu=0` -> 400; `n_gpu=null` -> CPU-only (`CUDA_VISIBLE_DEVICES="-1"`).
/// - Scale-up (`allow_zero_as_cpu == true`): `n_gpu=0` normalizes to CPU-only (`CUDA_VISIBLE_DEVICES="-1"`).
/// - Explicit `gpu_idx` must divide cleanly by `replica_count` and belong to `host_gpus`.
/// - Preserves custom `replica_config[].replica_uid` while keeping `{model_uid}-rep{id}` as `replica_model_uid`.
#[allow(clippy::too_many_arguments)]
pub fn plan_replica_gpus(
    model_uid: &str,
    replica_count: usize,
    starting_replica_id: usize,
    req_n_gpu: Option<&Value>,
    req_gpu_idx: Option<&Value>,
    replica_config: Option<&Value>,
    allow_zero_as_cpu: bool,
    host_gpus: &[String],
    existing_replica_uids: &HashSet<String>,
    coordinator: &ResourceCoordinator,
) -> Result<Vec<ReplicaGpuPlan>, SupervisorError> {
    if replica_count == 0 {
        return Err(SupervisorError::BadRequest(
            "replica must be >= 1".to_string(),
        ));
    }

    let top_gpu_idx = parse_top_gpu_idx(req_gpu_idx)?;
    if let Some(ref gpus) = top_gpu_idx {
        if gpus.len() % replica_count != 0 {
            return Err(SupervisorError::BadRequest(
                "gpu_idx length must be a multiple of replica when specifying GPUs.".to_string(),
            ));
        }
    }

    let parsed_configs = parse_replica_configs(replica_config, replica_count)?;
    let mut seen_uids: HashSet<String> = existing_replica_uids.clone();
    let mut pending_counts: HashMap<String, usize> = HashMap::new();
    let mut plans = Vec::with_capacity(replica_count);

    for offset in 0..replica_count {
        let rep_id = starting_replica_id + offset;
        let replica_model_uid = format!("{model_uid}-rep{rep_id}");
        let cfg = parsed_configs.as_ref().map(|v| &v[offset]);

        let replica_uid = match cfg.and_then(|c| c.replica_uid.as_ref()) {
            Some(custom) => custom.clone(),
            None => format!("{model_uid}-{rep_id}"),
        };
        if replica_uid.len() > 100 || is_reserved_replica_uid(&replica_uid) {
            return Err(SupervisorError::BadRequest(format!(
                "Invalid or reserved replica_uid `{replica_uid}`"
            )));
        }
        if !seen_uids.insert(replica_uid.clone()) {
            return Err(SupervisorError::BadRequest(format!(
                "Duplicate replica_uid `{replica_uid}`"
            )));
        }

        let per_replica_explicit: Option<Vec<String>> =
            if let Some(cfg_gpus) = cfg.and_then(|c| c.gpu_idx.clone()) {
                Some(cfg_gpus)
            } else if let Some(ref top) = top_gpu_idx {
                let per_rep = top.len() / replica_count;
                let start = offset * per_rep;
                Some(top[start..start + per_rep].to_vec())
            } else {
                None
            };

        let effective_n_gpu = cfg.and_then(|c| c.n_gpu.as_ref()).or(req_n_gpu);

        let (gpu_indices, cuda_visible_devices) = if let Some(explicit) = per_replica_explicit {
            validate_explicit_slice(&explicit, host_gpus, effective_n_gpu)?;
            if explicit.is_empty() {
                (Vec::new(), None)
            } else {
                let joined = explicit.join(",");
                (explicit, Some(joined))
            }
        } else {
            allocate_by_n_gpu(
                effective_n_gpu,
                allow_zero_as_cpu,
                host_gpus,
                coordinator,
                &mut pending_counts,
            )?
        };

        plans.push(ReplicaGpuPlan {
            replica_id: rep_id,
            replica_model_uid,
            replica_uid,
            gpu_indices,
            cuda_visible_devices,
            model_engine: cfg.and_then(|c| c.model_engine.clone()),
            engine_config: cfg
                .map(|c| c.engine_config.clone())
                .unwrap_or_default(),
        });
    }

    Ok(plans)
}

#[derive(Default)]
struct ParsedReplicaCfg {
    replica_uid: Option<String>,
    n_gpu: Option<Value>,
    gpu_idx: Option<Vec<String>>,
    model_engine: Option<String>,
    engine_config: serde_json::Map<String, Value>,
}

fn parse_replica_configs(
    raw: Option<&Value>,
    replica_count: usize,
) -> Result<Option<Vec<ParsedReplicaCfg>>, SupervisorError> {
    let Some(val) = raw else {
        return Ok(None);
    };
    if val.is_null() {
        return Ok(None);
    }
    let items: Vec<&Value> = match val {
        Value::Array(arr) => arr.iter().collect(),
        Value::Object(_) if replica_count == 1 => vec![val],
        Value::Object(_) => {
            return Err(SupervisorError::BadRequest(format!(
                "replica_config must be an array of length {replica_count}"
            )));
        }
        _ => {
            return Err(SupervisorError::BadRequest(
                "replica_config must be an array or object".to_string(),
            ));
        }
    };
    if items.len() != replica_count {
        return Err(SupervisorError::BadRequest(format!(
            "replica_config length ({}) must equal replica ({replica_count}).",
            items.len()
        )));
    }

    let mut out = Vec::with_capacity(items.len());
    for (idx, item) in items.into_iter().enumerate() {
        let obj = item.as_object().ok_or_else(|| {
            SupervisorError::BadRequest(format!("replica_config[{idx}] must be a JSON object"))
        })?;
        let mut parsed = ParsedReplicaCfg::default();
        if let Some(v) = obj.get("replica_uid").filter(|v| !v.is_null()) {
            let s = v.as_str().ok_or_else(|| {
                SupervisorError::BadRequest(format!(
                    "replica_config[{idx}].replica_uid must be a string"
                ))
            })?;
            let trimmed = s.trim();
            if trimmed.is_empty() {
                return Err(SupervisorError::BadRequest(format!(
                    "replica_config[{idx}].replica_uid must not be empty"
                )));
            }
            parsed.replica_uid = Some(trimmed.to_string());
        }
        if let Some(v) = obj.get("model_engine").and_then(Value::as_str) {
            if !v.trim().is_empty() {
                parsed.model_engine = Some(v.trim().to_string());
            }
        }
        if let Some(v) = obj.get("engine_config").filter(|v| !v.is_null()) {
            let map = v.as_object().ok_or_else(|| {
                SupervisorError::BadRequest(format!(
                    "replica_config[{idx}].engine_config must be an object"
                ))
            })?;
            parsed.engine_config = map.clone();
        }
        if let Some(devs) = obj.get("devices").filter(|v| !v.is_null()) {
            let dev_arr = devs.as_array().ok_or_else(|| {
                SupervisorError::BadRequest(format!(
                    "replica_config[{idx}].devices must be an array"
                ))
            })?;
            if dev_arr.len() != 1 {
                return Err(SupervisorError::BadRequest(format!(
                    "Each replica_config entry must have exactly one device (replica {idx} has {})",
                    dev_arr.len()
                )));
            }
            let dev_obj = dev_arr[0].as_object().ok_or_else(|| {
                SupervisorError::BadRequest(format!(
                    "replica_config[{idx}].devices[0] must be an object"
                ))
            })?;
            parsed.n_gpu = dev_obj.get("n_gpu").cloned();
            if let Some(gi) = dev_obj.get("gpu_idx").filter(|v| !v.is_null()) {
                parsed.gpu_idx = parse_top_gpu_idx(Some(gi))?;
            }
        } else {
            if obj.contains_key("n_gpu") {
                parsed.n_gpu = obj.get("n_gpu").cloned();
            }
            if let Some(gi) = obj.get("gpu_idx").filter(|v| !v.is_null()) {
                parsed.gpu_idx = parse_top_gpu_idx(Some(gi))?;
            }
        }
        out.push(parsed);
    }
    Ok(Some(out))
}

fn parse_top_gpu_idx(gpu_idx: Option<&Value>) -> Result<Option<Vec<String>>, SupervisorError> {
    let Some(val) = gpu_idx else {
        return Ok(None);
    };
    if val.is_null() {
        return Ok(None);
    }
    let list = match val {
        Value::Number(n) => {
            let idx = n.as_u64().ok_or_else(|| {
                SupervisorError::BadRequest("gpu_idx must contain non-negative integers".to_string())
            })?;
            vec![idx.to_string()]
        }
        Value::String(s) => {
            let items: Vec<String> = s
                .split(',')
                .map(str::trim)
                .filter(|v| !v.is_empty())
                .map(String::from)
                .collect();
            for item in &items {
                if item.parse::<u64>().is_err() {
                    return Err(SupervisorError::BadRequest(format!(
                        "gpu_idx contains invalid device index `{item}`"
                    )));
                }
            }
            items
        }
        Value::Array(arr) => {
            let mut items = Vec::with_capacity(arr.len());
            for elem in arr {
                match elem {
                    Value::Number(n) => {
                        let idx = n.as_u64().ok_or_else(|| {
                            SupervisorError::BadRequest(
                                "gpu_idx must contain non-negative integers".to_string(),
                            )
                        })?;
                        items.push(idx.to_string());
                    }
                    Value::String(s) if !s.trim().is_empty() => {
                        let t = s.trim();
                        if t.parse::<u64>().is_err() {
                            return Err(SupervisorError::BadRequest(format!(
                                "gpu_idx contains invalid device index `{t}`"
                            )));
                        }
                        items.push(t.to_string());
                    }
                    _ => {
                        return Err(SupervisorError::BadRequest(
                            "gpu_idx must contain only integer device indexes".to_string(),
                        ));
                    }
                }
            }
            items
        }
        _ => {
            return Err(SupervisorError::BadRequest(
                "gpu_idx must be an integer or list of integers".to_string(),
            ));
        }
    };
    if list.is_empty() {
        Ok(None)
    } else {
        Ok(Some(list))
    }
}

fn validate_explicit_slice(
    slice: &[String],
    host_gpus: &[String],
    n_gpu: Option<&Value>,
) -> Result<(), SupervisorError> {
    let mut seen = HashSet::new();
    for dev in slice {
        if !seen.insert(dev.as_str()) {
            return Err(SupervisorError::BadRequest(format!(
                "gpu_idx slice must not contain duplicate index `{dev}`"
            )));
        }
        if !host_gpus.contains(dev) {
            return Err(SupervisorError::BadRequest(format!(
                "Requested GPU index `{dev}` is not available in host devices {host_gpus:?}"
            )));
        }
    }
    if let Some(Value::Number(n)) = n_gpu {
        if let Some(expected) = n.as_u64() {
            if expected as usize != slice.len() {
                return Err(SupervisorError::BadRequest(format!(
                    "n_gpu ({expected}) must equal per-replica gpu_idx count ({})",
                    slice.len()
                )));
            }
        }
    }
    Ok(())
}

fn allocate_by_n_gpu(
    n_gpu: Option<&Value>,
    allow_zero_as_cpu: bool,
    host_gpus: &[String],
    coordinator: &ResourceCoordinator,
    pending_counts: &mut HashMap<String, usize>,
) -> Result<(Vec<String>, Option<String>), SupervisorError> {
    match n_gpu {
        None => allocate_auto(host_gpus, coordinator, pending_counts),
        Some(Value::Null) => Ok((Vec::new(), Some("-1".to_string()))),
        Some(Value::String(s)) if s == "auto" => {
            allocate_auto(host_gpus, coordinator, pending_counts)
        }
        Some(Value::Number(n)) => {
            let count_i = n.as_i64().ok_or_else(|| {
                SupervisorError::BadRequest("n_gpu must be an integer, \"auto\", or null".into())
            })?;
            if count_i < 0 {
                return Err(SupervisorError::BadRequest(
                    "n_gpu must be a non-negative integer, \"auto\", or null".into(),
                ));
            }
            if count_i == 0 {
                if allow_zero_as_cpu {
                    return Ok((Vec::new(), Some("-1".to_string())));
                }
                return Err(SupervisorError::BadRequest(
                    "Invalid n_gpu: 0 is not valid for model launch; pass null for CPU-only"
                        .into(),
                ));
            }
            let cnt = count_i as usize;
            if cnt > host_gpus.len() {
                return Err(SupervisorError::BadRequest(format!(
                    "Requested {cnt} GPU(s), but only {} GPU device(s) available",
                    host_gpus.len()
                )));
            }
            let picked =
                coordinator.least_loaded_gpus_with_pending(host_gpus, cnt, pending_counts);
            if picked.len() < cnt {
                return Err(SupervisorError::Conflict(format!(
                    "Only {} eligible non-exclusive GPU(s) available, need {cnt}",
                    picked.len()
                )));
            }
            for g in &picked {
                *pending_counts.entry(g.clone()).or_insert(0) += 1;
            }
            let joined = picked.join(",");
            Ok((picked, Some(joined)))
        }
        Some(other) => Err(SupervisorError::BadRequest(format!(
            "Invalid n_gpu value `{other}`; expected positive integer, \"auto\", or null"
        ))),
    }
}

fn allocate_auto(
    host_gpus: &[String],
    coordinator: &ResourceCoordinator,
    pending_counts: &mut HashMap<String, usize>,
) -> Result<(Vec<String>, Option<String>), SupervisorError> {
    if host_gpus.is_empty() {
        return Ok((Vec::new(), None));
    }
    let picked = coordinator.least_loaded_gpus_with_pending(host_gpus, 1, pending_counts);
    if picked.is_empty() {
        return Err(SupervisorError::Conflict(
            "All host GPUs are exclusively occupied".to_string(),
        ));
    }
    *pending_counts.entry(picked[0].clone()).or_insert(0) += 1;
    let joined = picked[0].clone();
    Ok((picked, Some(joined)))
}
