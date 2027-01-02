use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use crate::worker_progress::lifecycle::{self, Environment};

use rand::RngCore;
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{json, Map, Value};
use thiserror::Error;
use tokio::sync::{oneshot, watch};
use xf_config::{AbiBaseConfig, IdleSleepPolicy, IpcRuntimeConfig, ModelLoadTimeouts};
use xf_process::{JobShutdownSummary, ResolvedVenv};
use xf_store::{validate_model_uid, LaunchHistoryStore};

use crate::dual_channel_session::{ReplicaStartOptions, RuntimeError};
use crate::gpu_allocator::{detect_host_gpu_indices, plan_replica_gpus, ReplicaGpuPlan};
use crate::idle_sleep::{ModelActivityTracker, ModelSleepState};
use crate::launch_progress::LaunchReplicaProgress;

mod idle_lifecycle;
use crate::model_launch_params::{build_load_model_params, effective_model_engine, uses_upstream_engine_default};
use crate::model_load_deadline::{MODEL_DOWNLOAD_STALLED, MODEL_INITIALIZATION_TIMEOUT, MODEL_LOAD_TOTAL_TIMEOUT};
use crate::model_reload::{
    build_reload_config_response, extract_replica_engine_config, update_reload_progress_fields,
    validate_reload_payload,
};
use crate::multiplexed_session::MultiplexedSession;
use crate::resource_reservation::{
    LaunchProgressSnapshot, ModelEventRecord, ReservationGuard, ResourceCoordinator,
    ResourceReservationRequest,
};
use crate::sdapi_requests::{RequestProgressSnapshot, SdapiRequests};
use crate::venv_provisioner::{is_selectable_venv, resolve_configured_venv, VenvProvisioner};

const DEFAULT_CANCEL_LAUNCH_TIMEOUT_SECONDS: u64 = 60;

#[derive(Debug, Error)]
pub enum SupervisorError {
    #[error("model not found: {0}")]
    ModelNotFound(String),
    #[error("invalid request: {0}")]
    BadRequest(String),
    #[error("conflict: {0}")]
    Conflict(String),
    #[error("service unavailable: {0}")]
    ServiceUnavailable(String),
    #[error("launch cancelled: {0}")]
    Cancelled(String),
    #[error("runtime error: {0}")]
    Runtime(#[from] RuntimeError),
}

impl SupervisorError {
    pub fn diagnostic_kind(&self) -> &'static str {
        match self {
            Self::ModelNotFound(_) => "model_not_found",
            Self::BadRequest(_) => "invalid_request",
            Self::Conflict(_) => "conflict",
            Self::ServiceUnavailable(_) => "unavailable",
            Self::Cancelled(_) => "cancelled",
            Self::Runtime(error) => error.diagnostic_kind(),
        }
    }

    pub fn model_launch_diagnostic(&self) -> Option<&'static str> {
        match self {
            Self::Runtime(RuntimeError::RemoteError { code, .. }) => crate::worker_diagnostics::model_failure_detail(code),
            Self::Runtime(RuntimeError::Timeout(MODEL_DOWNLOAD_STALLED)) => Some("Model weight download timed out without byte progress."),
            Self::Runtime(RuntimeError::Timeout(MODEL_INITIALIZATION_TIMEOUT)) => Some("Model initialization timed out."),
            Self::Runtime(RuntimeError::Timeout(MODEL_LOAD_TOTAL_TIMEOUT)) => Some("Model download and initialization reached the total time limit."),
            _ => None,
        }
    }

    pub fn model_launch_failure_status(&self) -> Option<u16> {
        let Self::Runtime(RuntimeError::RemoteError { code, .. }) = self else {
            return None;
        };
        crate::worker_diagnostics::model_launch_failure_status(code)
    }
}

fn deserialize_present_opt_value<'de, D>(deserializer: D) -> Result<Option<Value>, D::Error>
where
    D: Deserializer<'de>,
{
    Value::deserialize(deserializer).map(Some)
}

fn parse_replica_count(value: &Value) -> Result<usize, &'static str> {
    let count = value
        .as_u64()
        .or_else(|| value.as_str()?.trim().parse().ok())
        .and_then(|n| usize::try_from(n).ok())
        .filter(|n| *n > 0);
    count.ok_or("replica must be a positive integer")
}

#[cfg(test)]
#[test]
fn launch_and_expansion_accept_numeric_replica_strings() {
    let raw = json!({ "model_name": "fixture", "replica": "3" });
    assert_eq!(LaunchModelRequest::from_json_value(&raw).unwrap().replica, Some(3));
    assert_eq!(AddReplicaRequest::from_json_value(&raw).unwrap().replica, 3);
    for replica in [json!(0), json!("0"), json!(-1), json!("1.5"), json!(true), json!("")] {
        let raw = json!({ "model_name": "fixture", "replica": replica });
        assert!(LaunchModelRequest::from_json_value(&raw).is_err());
        assert!(AddReplicaRequest::from_json_value(&raw).is_err());
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct LaunchModelRequest {
    pub model_uid: Option<String>,
    pub model_name: String,
    pub model_type: String,
    pub model_engine: Option<String>,
    pub model_version: Option<String>,
    pub model_format: Option<String>,
    pub model_size_in_billions: Option<Value>,
    pub quantization: Option<String>,
    pub replica: Option<usize>,
    #[serde(default, deserialize_with = "deserialize_present_opt_value")]
    pub n_gpu: Option<Value>,
    pub gpu_idx: Option<Value>,
    #[serde(default)]
    pub replica_config: Option<Value>,
    pub download_hub: Option<String>,
    pub model_path: Option<String>,
    pub virtual_env_dir: Option<String>,
    #[serde(default)]
    pub enable_virtual_env: Option<bool>,
    pub adapter_mode: Option<String>,
    pub require_xinference_v420: Option<bool>,
    #[serde(default)]
    pub max_in_flight: Option<usize>,
    #[serde(default)]
    pub idle_sleep: Option<IdleSleepPolicy>,
    #[serde(default)]
    pub extra_kwargs: Map<String, Value>,
}

const LAUNCH_KNOWN_KEYS: &[&str] = &[
    "model_uid",
    "model_name",
    "model_type",
    "model_engine",
    "model_version",
    "model_format",
    "model_size_in_billions",
    "quantization",
    "replica",
    "n_gpu",
    "gpu_idx",
    "replica_config",
    "download_hub",
    "model_path",
    "virtual_env_dir",
    "enable_virtual_env",
    "adapter_mode",
    "require_xinference_v420",
    "max_in_flight",
    "idle_sleep",
    "model_python_executable",
];

impl LaunchModelRequest {
    /// Parse a raw launch JSON payload preserving explicit `"n_gpu": null` vs omitted `"n_gpu"`.
    pub fn from_json_value(raw: &Value) -> Result<Self, String> {
        let obj = raw
            .as_object()
            .ok_or_else(|| "Invalid input. Expected a JSON object.".to_string())?;
        let model_name = obj
            .get("model_name")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "Invalid input. Please specify the `model_name` field.".to_string())?;
        let model_type = obj
            .get("model_type")
            .and_then(Value::as_str)
            .unwrap_or("LLM")
            .to_string();
        let replica = match obj.get("replica") {
            None | Some(Value::Null) => None,
            Some(value) => Some(parse_replica_count(value)?),
        };
        let max_in_flight = match obj.get("max_in_flight") {
            None | Some(Value::Null) => None,
            Some(Value::Number(n)) if !n.is_f64() => n.as_u64().map(|v| v as usize),
            Some(_) => return Err("max_in_flight must be a positive integer".to_string()),
        };

        let enable_virtual_env = match obj.get("enable_virtual_env") {
            None | Some(Value::Null) => None,
            Some(Value::Bool(b)) => Some(*b),
            Some(_) => {
                return Err("enable_virtual_env must be a boolean or null".to_string());
            }
        };

        let idle_sleep = match obj.get("idle_sleep") {
            None | Some(Value::Null) => None,
            Some(val) => {
                let policy: IdleSleepPolicy = serde_json::from_value(val.clone())
                    .map_err(|e| format!("Invalid idle_sleep configuration: {e}"))?;
                policy.validate()?;
                Some(policy)
            }
        };

        let mut extra_kwargs = Map::new();
        for (k, v) in obj {
            if !LAUNCH_KNOWN_KEYS.contains(&k.as_str()) {
                extra_kwargs.insert(k.clone(), v.clone());
            }
        }

        Ok(Self {
            model_uid: obj.get("model_uid").and_then(Value::as_str).map(String::from),
            model_name: model_name.to_string(),
            model_type,
            model_engine: obj
                .get("model_engine")
                .and_then(Value::as_str)
                .map(String::from),
            model_version: obj.get("model_version").and_then(Value::as_str).map(String::from),
            model_format: obj
                .get("model_format")
                .and_then(Value::as_str)
                .map(String::from),
            model_size_in_billions: obj.get("model_size_in_billions").cloned(),
            quantization: obj
                .get("quantization")
                .and_then(Value::as_str)
                .map(String::from),
            replica,
            n_gpu: obj.get("n_gpu").cloned(),
            gpu_idx: obj.get("gpu_idx").cloned(),
            replica_config: obj.get("replica_config").cloned(),
            download_hub: obj
                .get("download_hub")
                .and_then(Value::as_str)
                .map(String::from),
            model_path: obj
                .get("model_path")
                .and_then(Value::as_str)
                .map(String::from),
            virtual_env_dir: None,
            enable_virtual_env,
            adapter_mode: obj
                .get("adapter_mode")
                .and_then(Value::as_str)
                .map(String::from),
            require_xinference_v420: obj
                .get("require_xinference_v420")
                .and_then(Value::as_bool),
            max_in_flight,
            idle_sleep,
            extra_kwargs,
        })
    }
}

#[derive(Debug, Clone)]
pub struct AddReplicaRequest {
    pub replica: usize,
    pub model_engine: Option<String>,
    pub n_gpu: Option<Value>,
    pub replica_config: Option<Value>,
}

impl AddReplicaRequest {
    pub fn from_json_value(raw: &Value) -> Result<Self, SupervisorError> {
        if raw.is_null() {
            return Ok(Self {
                replica: 1,
                model_engine: None,
                n_gpu: None,
                replica_config: None,
            });
        }
        let obj = raw
            .as_object()
            .ok_or_else(|| SupervisorError::BadRequest("Invalid request body".into()))?;
        let replica = match obj.get("replica") {
            None | Some(Value::Null) => 1,
            Some(value) => parse_replica_count(value)
                .map_err(|error| SupervisorError::BadRequest(error.into()))?,
        };
        let model_engine = match obj.get("model_engine") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) => {
                let t = s.trim();
                if t.is_empty() {
                    return Err(SupervisorError::BadRequest(
                        "model_engine must be a non-empty string".into(),
                    ));
                }
                validate_path_segment("model_engine", t)?;
                Some(t.to_string())
            }
            Some(_) => {
                return Err(SupervisorError::BadRequest(
                    "model_engine must be a non-empty string".into(),
                ))
            }
        };
        Ok(Self {
            replica,
            model_engine,
            n_gpu: obj.get("n_gpu").cloned(),
            replica_config: obj.get("replica_config").cloned(),
        })
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ReplicaInfoDto {
    pub replica_id: usize,
    pub replica_model_uid: String,
    pub replica_uid: String,
    pub accelerators: Vec<String>,
    pub gpu_idx: Vec<String>,
    pub generation: u64,
    pub pid: u32,
    pub status: String,
    pub created_at: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelInstanceDto {
    pub model_uid: String,
    pub model_name: String,
    pub model_type: String,
    pub model_engine: Option<String>,
    pub model_version: Option<String>,
    pub model_format: Option<String>,
    pub quantization: Option<String>,
    pub replica: usize,
    pub status: String,
    pub pids: Vec<u32>,
}

struct ActiveReplica {
    replica_id: usize,
    replica_model_uid: String,
    replica_uid: String,
    gpu_indices: Vec<String>,
    cuda_visible_devices: Option<String>,
    model_engine: Option<String>,
    engine_config: Map<String, Value>,
    session: Arc<MultiplexedSession>,
    created_at: f64,
}

struct ActiveModelRecord {
    model_uid: String,
    model_type: String,
    model_name: String,
    model_engine: Option<String>,
    model_format: Option<String>,
    quantization: Option<String>,
    exclusive_gpu: bool,
    gpu_committed: bool,
    gpu_plans: Vec<ReplicaGpuPlan>,
    scaled_venvs: HashMap<usize, ResolvedVenv>,
    resolved_venv: ResolvedVenv,
    adapter_mode: String,
    require_v420: bool,
    launch_req: LaunchModelRequest,
    idle_sleep: IdleSleepPolicy,
    sleep_state: ModelSleepState,
    activity: Arc<ModelActivityTracker>,
    metadata: Value,
    replicas: Vec<ActiveReplica>,
    rr_cursor: AtomicUsize,
}

impl ActiveModelRecord {
    fn all_gpu_indices(&self) -> Vec<String> {
        if self.replicas.is_empty() {
            return self
                .gpu_plans
                .iter()
                .flat_map(|p| p.gpu_indices.iter().cloned())
                .collect();
        }
        self.replicas
            .iter()
            .flat_map(|r| r.gpu_indices.iter().cloned())
            .collect()
    }

    fn sync_metadata_counts(&mut self) {
        let count = if self.replicas.is_empty() {
            self.gpu_plans.len().max(1)
        } else {
            self.replicas.len()
        };
        let mut accel_set = Vec::new();
        for rep in &self.replicas {
            for g in &rep.gpu_indices {
                if !accel_set.contains(g) {
                    accel_set.push(g.clone());
                }
            }
        }
        if let Some(obj) = self.metadata.as_object_mut() {
            obj.insert("replica".into(), json!(count));
            obj.insert("accelerators".into(), json!(accel_set));
            obj.insert("status".into(), json!(self.sleep_state.as_str()));
            if self.idle_sleep.enabled {
                obj.insert("idle_sleep".into(), json!(self.idle_sleep));
            }
        }
    }
}

/// Coordinates full single-node model lifecycle: resource reservation & rollback,
/// venv discovery/provisioning, dual-channel multiplexed sessions, replica scaling,
/// hot reload, and launch cancellation.
struct ReloadTask {
    cancel: Arc<AtomicBool>,
    finished: oneshot::Receiver<()>,
}

struct LaunchCancellation {
    cancel: Arc<AtomicBool>,
    finishing: bool,
    finished: watch::Receiver<Option<bool>>,
}

type LaunchPreparation = (
    String,
    Vec<ReplicaGpuPlan>,
    ReservationGuard,
    Arc<AtomicBool>,
    watch::Sender<Option<bool>>,
);

pub struct ReplicaSupervisor {
    local_worker: Option<Arc<crate::local_worker::LocalWorker>>,
    abi_config: AbiBaseConfig,
    ipc_config: IpcRuntimeConfig,
    xinference_home: PathBuf,
    /// Optional read-only shared cache root (reused strictly read-only).
    cache_dir: Option<PathBuf>,
    /// Instance-owned writable cache directory shared with `DownloadManager`.
    writable_cache_dir: PathBuf,
    /// Instance-owned writable virtualenv directory (server-trusted root).
    writable_virtualenv_dir: PathBuf,
    fallback_python_venv: Option<PathBuf>,
    venv_provisioner: VenvProvisioner,
    allow_test_adapter_overrides: bool,
    host_gpus_override: Option<Vec<String>>,
    system_settings: Option<Arc<xf_store::SystemSettingsStore>>,
    generation_counter: AtomicU64,
    cancel_launch_timeout: Duration,
    model_load_timeouts: ModelLoadTimeouts,
    coordinator: ResourceCoordinator,
    sdapi_requests: SdapiRequests,
    models: RwLock<HashMap<String, Arc<RwLock<ActiveModelRecord>>>>,
    pending_launches: RwLock<HashMap<String, ModelInstanceDto>>,
    stopping: Arc<AtomicBool>,
    launch_cancels: Mutex<HashMap<String, LaunchCancellation>>,
    model_locks: Mutex<HashMap<String, Arc<tokio::sync::Mutex<()>>>>,
    reload_tasks: Mutex<HashMap<String, ReloadTask>>,
    reload_status: Mutex<HashMap<String, Value>>,
}

impl ReplicaSupervisor {
    pub fn new(
        abi_config: AbiBaseConfig,
        ipc_config: IpcRuntimeConfig,
        xinference_home: PathBuf,
        cache_dir: Option<PathBuf>,
        writable_cache_dir: PathBuf,
        writable_virtualenv_dir: PathBuf,
        fallback_python_venv: Option<PathBuf>,
    ) -> Self {
        let venv_provisioner = VenvProvisioner::new(
            writable_virtualenv_dir.clone(),
            abi_config.clone(),
            fallback_python_venv.clone(),
        );
        Self {
            local_worker: None,
            abi_config,
            ipc_config,
            xinference_home,
            cache_dir,
            writable_cache_dir,
            writable_virtualenv_dir,
            fallback_python_venv,
            venv_provisioner,
            allow_test_adapter_overrides: false,
            host_gpus_override: None,
            system_settings: None,
            generation_counter: AtomicU64::new(1),
            cancel_launch_timeout: Duration::from_secs(
                std::env::var("XINFERENCE_CANCEL_LAUNCH_TIMEOUT")
                    .ok()
                    .and_then(|raw| raw.parse().ok())
                    .unwrap_or(DEFAULT_CANCEL_LAUNCH_TIMEOUT_SECONDS),
            ),
            model_load_timeouts: ModelLoadTimeouts::from_env(),
            coordinator: ResourceCoordinator::new(),
            sdapi_requests: SdapiRequests::new(),
            models: RwLock::new(HashMap::new()),
            pending_launches: RwLock::new(HashMap::new()),
            stopping: Arc::new(AtomicBool::new(false)),
            launch_cancels: Mutex::new(HashMap::new()),
            model_locks: Mutex::new(HashMap::new()),
            reload_tasks: Mutex::new(HashMap::new()),
            reload_status: Mutex::new(HashMap::new()),
        }
    }

    pub fn with_system_settings(mut self, settings: Arc<xf_store::SystemSettingsStore>) -> Self {
        self.system_settings = Some(settings);
        self
    }

    pub fn with_local_worker(mut self, worker: Arc<crate::local_worker::LocalWorker>) -> Self {
        self.local_worker = Some(worker);
        self
    }

    pub fn local_worker(&self) -> Option<&Arc<crate::local_worker::LocalWorker>> {
        self.local_worker.as_ref()
    }

    pub fn with_test_adapter_overrides(mut self, allow: bool) -> Self {
        self.allow_test_adapter_overrides = allow;
        self
    }

    pub fn with_auto_create_venv(mut self, enabled: bool) -> Self {
        self.venv_provisioner.set_auto_create_venv(enabled);
        self
    }

    pub fn with_host_gpus(mut self, gpus: Vec<String>) -> Self {
        self.host_gpus_override = Some(gpus);
        self
    }

    pub fn allows_test_adapter_overrides(&self) -> bool {
        self.allow_test_adapter_overrides
    }

    pub fn next_generation(&self) -> u64 {
        self.generation_counter.fetch_add(1, Ordering::Relaxed)
    }

    pub fn abi_config(&self) -> &AbiBaseConfig {
        &self.abi_config
    }

    pub fn model_virtualenv_enabled(&self) -> bool {
        self.venv_provisioner.auto_create_enabled()
    }

    pub fn fallback_python_venv(&self) -> Option<&Path> {
        self.fallback_python_venv.as_deref()
    }

    pub fn coordinator(&self) -> &ResourceCoordinator {
        &self.coordinator
    }

    fn effective_host_gpus(&self) -> Vec<String> {
        match &self.host_gpus_override {
            Some(v) => v.clone(),
            None => detect_host_gpu_indices(),
        }
    }

    fn model_lock(&self, model_uid: &str) -> Arc<tokio::sync::Mutex<()>> {
        let mut guard = self.model_locks.lock().unwrap();
        guard
            .entry(model_uid.to_string())
            .or_insert_with(|| Arc::new(tokio::sync::Mutex::new(())))
            .clone()
    }

    fn validate_and_reserve_launch(
        &self,
        req: &LaunchModelRequest,
    ) -> Result<LaunchPreparation, SupervisorError> {
        if req.model_name.trim().is_empty() {
            return Err(SupervisorError::BadRequest(
                "model_name is required".to_string(),
            ));
        }
        validate_path_segment("model_name", &req.model_name)?;
        if let Some(ref eng) = req.model_engine {
            if !eng.trim().is_empty() {
                validate_path_segment("model_engine", eng)?;
            }
        }
        if !self.allow_test_adapter_overrides
            && (req.adapter_mode.is_some() || req.require_xinference_v420 == Some(false))
        {
            return Err(SupervisorError::BadRequest(
                "Client-supplied `adapter_mode` and disabling `require_xinference_v420` are forbidden; runtime verification is strictly server-owned."
                    .to_string(),
            ));
        }

        let model_uid = req
            .model_uid
            .clone()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| req.model_name.clone());
        validate_model_uid(&model_uid).map_err(|e| SupervisorError::BadRequest(e.to_string()))?;

        if req.replica == Some(0) {
            return Err(SupervisorError::BadRequest(
                "replica must be >= 1".to_string(),
            ));
        }
        if let Some(ref policy) = req.idle_sleep {
            policy.validate().map_err(SupervisorError::BadRequest)?;
        }
        let replica_count = req.replica.unwrap_or(1);

        let host_gpus = self.effective_host_gpus();
        let gpu_plans = plan_replica_gpus(
            &model_uid,
            replica_count,
            0,
            req.n_gpu.as_ref(),
            req.gpu_idx.as_ref(),
            req.replica_config.as_ref(),
            false,
            &host_gpus,
            &HashSet::new(),
            &self.coordinator,
        )?;
        let reserved_gpus: Vec<String> = gpu_plans
            .iter()
            .flat_map(|p| p.gpu_indices.iter().cloned())
            .collect();
        let exclusive_gpu = req
            .extra_kwargs
            .get("exclusive_gpu")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        let mut launches = self.launch_cancels.lock().unwrap();
        self.ensure_accepting_launches()?;
        let guard = self
            .coordinator
            .try_reserve(ResourceReservationRequest {
                model_uid: model_uid.clone(),
                gpu_indices: reserved_gpus,
                exclusive_gpu,
            })
            .map_err(SupervisorError::Conflict)?;
        self.record_planned_replicas(&model_uid, &gpu_plans);

        let cancel_flag = Arc::new(AtomicBool::new(false));
        let (finished_tx, finished_rx) = watch::channel(None);
        launches.insert(model_uid.clone(), LaunchCancellation {
            cancel: cancel_flag.clone(),
            finishing: false,
            finished: finished_rx,
        });
        drop(launches);
        self.pending_launches.write().unwrap().insert(
            model_uid.clone(),
            ModelInstanceDto {
                model_uid: model_uid.clone(),
                model_name: req.model_name.clone(),
                model_type: req.model_type.clone(),
                model_engine: req.model_engine.clone(),
                model_version: req.model_version.clone(),
                model_format: req.model_format.clone(),
                quantization: req.quantization.clone(),
                replica: replica_count,
                status: "CREATING".to_string(),
                pids: Vec::new(),
            },
        );
        Ok((model_uid, gpu_plans, guard, cancel_flag, finished_tx))
    }

    /// Launch a model replica (or `replica` copies) waiting for completion (`wait_ready=true`).
    pub async fn launch_model(&self, req: LaunchModelRequest) -> Result<String, SupervisorError> {
        let (model_uid, gpu_plans, guard, cancel_flag, finished) =
            self.validate_and_reserve_launch(&req)?;
        let outcome = self
            .execute_prepared_launch(model_uid, req, gpu_plans, guard, cancel_flag, false)
            .await;
        finished.send_replace(Some(matches!(&outcome, Err(SupervisorError::Cancelled(_)))));
        outcome
    }

    /// Launch a model either blocking until ready (`wait_ready=true`) or asynchronously in
    /// the background (`wait_ready=false`), returning `model_uid` once pre-validated and reserved.
    pub async fn start_launch_model(
        self: &Arc<Self>,
        req: LaunchModelRequest,
        wait_ready: bool,
    ) -> Result<String, SupervisorError> {
        let (model_uid, gpu_plans, guard, cancel_flag, finished) =
            self.validate_and_reserve_launch(&req)?;
        let sup = Arc::clone(self);
        let ret_uid = model_uid.clone();
        let task = tokio::spawn(async move {
            let outcome = sup
                .execute_prepared_launch(model_uid, req, gpu_plans, guard, cancel_flag, !wait_ready)
                .await;
            finished.send_replace(Some(matches!(&outcome, Err(SupervisorError::Cancelled(_)))));
            outcome
        });
        if wait_ready {
            task.await.map_err(|e| SupervisorError::ServiceUnavailable(
                format!("Model launch task failed: {e}"),
            ))?
        } else {
            Ok(ret_uid)
        }
    }

    async fn execute_prepared_launch(
        &self,
        model_uid: String,
        mut req: LaunchModelRequest,
        gpu_plans: Vec<ReplicaGpuPlan>,
        guard: ReservationGuard,
        cancel_flag: Arc<AtomicBool>,
        keep_error_instance: bool,
    ) -> Result<String, SupervisorError> {
        let launch_start = Instant::now();
        let result = self
            .launch_model_inner(&model_uid, &mut req, &gpu_plans, &cancel_flag)
            .await;

        let cancelled = {
            let mut launches = self.launch_cancels.lock().unwrap();
            let cancelled = cancel_flag.load(Ordering::SeqCst);
            if let Some(launch) = launches.get_mut(&model_uid) {
                launch.finishing = true;
            }
            cancelled
        };
        let result = match result {
            Ok((replicas, ..)) if cancelled => {
                let mut cleanup_error = None;
                for replica in replicas {
                    if let Err(error) = replica.session.shutdown().await {
                        cleanup_error.get_or_insert(error);
                    }
                }
                Err(cleanup_error.map_or_else(
                    || SupervisorError::Cancelled(model_uid.clone()),
                    SupervisorError::Runtime,
                ))
            }
            other => other,
        };

        match result {
            Ok((replicas, metadata, resolved_venv, adapter_mode, require_v420)) => {
                let (_, committed_excl) = guard.commit();
                let replica_count = replicas.len();
                let idle_sleep = req.idle_sleep.clone().unwrap_or_default();
                let mut record = ActiveModelRecord {
                    model_uid: model_uid.clone(),
                    model_type: req.model_type.clone(),
                    model_name: req.model_name.clone(),
                    model_engine: req.model_engine.clone(),
                    model_format: req.model_format.clone(),
                    quantization: req.quantization.clone(),
                    exclusive_gpu: committed_excl,
                    gpu_committed: true,
                    gpu_plans,
                    scaled_venvs: HashMap::new(),
                    resolved_venv,
                    adapter_mode,
                    require_v420,
                    launch_req: req,
                    idle_sleep,
                    sleep_state: ModelSleepState::Ready,
                    activity: Arc::new(ModelActivityTracker::new()),
                    metadata,
                    replicas,
                    rr_cursor: AtomicUsize::new(0),
                };
                record.sync_metadata_counts();
                self.models
                    .write()
                    .unwrap()
                    .insert(model_uid.clone(), Arc::new(RwLock::new(record)));
                self.pending_launches.write().unwrap().remove(&model_uid);
                self.coordinator.update_progress(
                    &model_uid,
                    1.0,
                    "READY",
                    "Model loaded and ready",
                );
                self.coordinator.record_event(
                    &model_uid,
                    "INFO",
                    format!("Model {model_uid} is ready with {replica_count} replica(s)"),
                );
                self.launch_cancels.lock().unwrap().remove(&model_uid);
                tracing::info!(target: crate::WORKER_PROGRESS_LOG_TARGET, ?model_uid, replica_count,
                    launch_total_ms = lifecycle::ms(launch_start.elapsed()), "Model ready");
                Ok(model_uid)
            }
            Err(err) => {
                let cancelled = matches!(&err, SupervisorError::Cancelled(_));
                let detail = err.model_launch_diagnostic().unwrap_or(if cancelled {
                    "Model launch cancelled"
                } else {
                    "Model launch failed"
                });
                let preserve_error = keep_error_instance && !cancelled;
                if preserve_error {
                    let mut p = self.pending_launches.write().unwrap();
                    if let Some(dto) = p.get_mut(&model_uid) {
                        dto.status = "ERROR".to_string();
                    }
                } else {
                    self.pending_launches.write().unwrap().remove(&model_uid);
                }
                self.launch_cancels.lock().unwrap().remove(&model_uid);
                guard.rollback(
                    if cancelled { "CANCELLED" } else { "ERROR" },
                    detail,
                    preserve_error,
                );
                if cancelled {
                    tracing::info!(target: crate::WORKER_PROGRESS_LOG_TARGET, ?model_uid, "Model launch cancelled");
                    self.coordinator.record_event(&model_uid, "INFO", detail);
                } else {
                    tracing::warn!(target: crate::WORKER_PROGRESS_LOG_TARGET, ?model_uid,
                        error_kind = err.diagnostic_kind(), reason = detail, "Model launch failed");
                    self.coordinator.record_event(&model_uid, "ERROR", detail);
                }
                Err(err)
            }
        }
    }

    async fn launch_model_inner(
        &self,
        model_uid: &str,
        req: &mut LaunchModelRequest,
        gpu_plans: &[ReplicaGpuPlan],
        cancel_flag: &Arc<AtomicBool>,
    ) -> Result<(Vec<ActiveReplica>, Value, ResolvedVenv, String, bool), SupervisorError> {
        let (adapter_mode, require_v420) = self.resolve_adapter_mode(req)?;
        let devices = assigned_cuda_devices(gpu_plans, &req.extra_kwargs);
        let resolved_venv = self
            .resolve_or_provision_model_venv(model_uid, req, &adapter_mode, cancel_flag, false, devices)
            .await?;

        let mut replicas: Vec<ActiveReplica> = Vec::with_capacity(gpu_plans.len());
        let mut last_meta = json!({});

        for (idx, plan) in gpu_plans.iter().enumerate() {
            if cancel_flag.load(Ordering::SeqCst) {
                let mut cleanup_error = None;
                for r in replicas {
                    if let Err(error) = r.session.shutdown().await {
                        cleanup_error.get_or_insert(error);
                    }
                }
                return Err(cleanup_error.map_or_else(
                    || SupervisorError::Cancelled(model_uid.to_string()),
                    SupervisorError::Runtime,
                ));
            }
            let frac = (idx as f64 + 0.2) / (gpu_plans.len() as f64);
            self.coordinator.update_progress(
                model_uid,
                frac,
                "LAUNCHING",
                &format!("Spawning replica {}", plan.replica_id),
            );

            match self
                .spawn_and_load_single_replica(
                    model_uid,
                    req,
                    plan,
                    &resolved_venv,
                    &adapter_mode,
                    require_v420,
                    Some((idx, gpu_plans.len())),
                    cancel_flag,
                )
                .await
            {
                Ok((active_rep, meta)) => {
                    last_meta = meta;
                    replicas.push(active_rep);
                }
                Err(mut err) => {
                    for r in replicas {
                        if let Err(error) = r.session.shutdown().await {
                            if matches!(&err, SupervisorError::Cancelled(_)) {
                                err = SupervisorError::Runtime(error);
                            }
                        }
                    }
                    return Err(err);
                }
            }
        }

        let mut desc = json!({
            "model_type": req.model_type,
            "model_name": req.model_name,
            "model_engine": req.model_engine,
            "model_version": req.model_version,
            "model_format": req.model_format,
            "model_size_in_billions": req.model_size_in_billions,
            "quantization": req.quantization,
            "replica": replicas.len(),
            "address": "127.0.0.1",
            "accelerators": Vec::<String>::new(),
        });
        if let (Some(obj), Some(meta_obj)) = (desc.as_object_mut(), last_meta.as_object()) {
            for (k, v) in meta_obj {
                obj.entry(k.clone()).or_insert_with(|| v.clone());
            }
        }
        Ok((replicas, desc, resolved_venv, adapter_mode, require_v420))
    }

    fn resolve_adapter_mode(&self, req: &LaunchModelRequest) -> Result<(String, bool), SupervisorError> {
        if self.allow_test_adapter_overrides {
            let mode = req
                .adapter_mode
                .clone()
                .unwrap_or_else(|| "model".to_string());
            let require = req
                .require_xinference_v420
                .unwrap_or_else(|| mode != "mock");
            Ok((mode, require))
        } else {
            if req.adapter_mode.is_some() || req.require_xinference_v420 == Some(false) {
                return Err(SupervisorError::BadRequest(
                    "Client-supplied `adapter_mode` and disabling `require_xinference_v420` are forbidden."
                        .to_string(),
                ));
            }
            Ok(("model".to_string(), true))
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn spawn_and_load_single_replica(
        &self,
        model_uid: &str,
        req: &LaunchModelRequest,
        plan: &ReplicaGpuPlan,
        resolved_venv: &ResolvedVenv,
        adapter_mode: &str,
        require_v420: bool,
        launch_progress: Option<(usize, usize)>,
        cancel_flag: &Arc<AtomicBool>,
    ) -> Result<(ActiveReplica, Value), SupervisorError> {
        let mut merged_kwargs = req.extra_kwargs.clone();
        for (k, v) in &plan.engine_config {
            merged_kwargs.insert(k.clone(), v.clone());
        }
        let requested_engine = effective_model_engine(&req.model_type, req.model_engine.as_deref());
        let override_engine = effective_model_engine(&req.model_type, plan.model_engine.as_deref());
        let eff_engine = override_engine.or(requested_engine);
        if adapter_mode != "mock" && is_llama_backend(eff_engine, req.model_format.as_deref()) {
            // Use the same effective per-replica options as wheel selection.
            if replica_cuda_devices(plan, &req.extra_kwargs).is_none() {
                let device = merged_kwargs.get("device").and_then(Value::as_str).unwrap_or("");
                let layers = merged_kwargs.get("n_gpu_layers").and_then(Value::as_i64);
                if layers != Some(0) && !device.eq_ignore_ascii_case("cpu")
                    && (device.to_ascii_lowercase().starts_with("cuda") || layers.is_some_and(|n| n > 0))
                {
                    return Err(SupervisorError::BadRequest(
                        "llama.cpp requested CUDA offload but this replica has no assigned GPU".into(),
                    ));
                }
                merged_kwargs.insert("n_gpu_layers".into(), json!(0));
            } else {
                merged_kwargs.entry("n_gpu_layers".to_string()).or_insert(json!(-1));
            }
        }
        let override_venv = if let Some(engine) = override_engine.filter(|engine| {
            adapter_mode != "mock" && !requested_engine.is_some_and(|base| base.eq_ignore_ascii_case(engine))
        }) {
            let mut replica_request = req.clone();
            replica_request.model_engine = Some(engine.to_owned());
            replica_request.extra_kwargs = merged_kwargs.clone();
            Some(self.resolve_or_provision_model_venv(model_uid, &mut replica_request, adapter_mode, cancel_flag, true, replica_cuda_devices(plan, &req.extra_kwargs)).await?)
        } else {
            None
        };
        let resolved_venv = override_venv.as_ref().unwrap_or(resolved_venv);
        let mut ipc = self.ipc_config.clone();
        if let Some(mif) = req.max_in_flight {
            ipc.max_in_flight = mif.max(1);
        }

        let mut abi_for_session = self.abi_config.clone();
        if abi_for_session.xinference_cache_dir.is_none() {
            abi_for_session.xinference_cache_dir = self.cache_dir.clone();
        }
        abi_for_session.writable_cache_dir = Some(self.writable_cache_dir.clone());

        let current_settings = self.system_settings.as_ref().map(|s| s.current());
        let spawn_start = Instant::now();
        let start_fut = MultiplexedSession::start_with_worker(
            ReplicaStartOptions {
                runtime_id: plan.replica_model_uid.clone(),
                generation: self.next_generation(),
                venv: resolved_venv.clone(),
                abi_config: abi_for_session,
                xinference_home: self.xinference_home.clone(),
                cuda_visible_devices: plan.cuda_visible_devices.clone(),
                adapter_mode: adapter_mode.to_string(),
                require_xinference_v420: require_v420,
                ipc,
            },
            current_settings.as_ref(),
            self.system_settings.as_deref(),
            self.local_worker.as_deref(),
        );
        let session = tokio::select! {
            res = start_fut => res?,
            _ = wait_until_cancelled(cancel_flag) => {
                return Err(SupervisorError::Cancelled(model_uid.to_string()));
            }
        };

        if cancel_flag.load(Ordering::SeqCst) {
            session.shutdown().await?;
            return Err(SupervisorError::Cancelled(model_uid.to_string()));
        }

        let startup = spawn_start.elapsed();
        let eff_engine = eff_engine.map(str::to_owned);

        let last_meta = if adapter_mode != "mock" {
            if let Some((progress_idx, total_replicas)) = launch_progress {
                let info = format!("Loading model weights in replica {}", plan.replica_id);
                self.coordinator.update_progress(
                    model_uid,
                    (progress_idx as f64 + 0.5) / total_replicas.max(1) as f64,
                    "LOADING",
                    &info,
                );
                self.coordinator.mark_replica_progress(
                    model_uid, plan.replica_id, "LOADING", "loading", 0.0, Some(&info),
                );
                let mut p = self.pending_launches.write().unwrap();
                if let Some(dto) = p.get_mut(model_uid) {
                    dto.status = "LOADING".to_string();
                }
            }
            let venv_enabled = req.enable_virtual_env.unwrap_or_else(|| self.model_virtualenv_enabled());
            let load_params = build_load_model_params(
                model_uid, req, eff_engine.as_deref(), &merged_kwargs, venv_enabled,
            );
            let mut download_log = crate::worker_progress::DownloadProgressLog::default();
            let load_start = Instant::now();
            let loaded_with_progress = session.invoke_model_load_reporting(
                load_params, self.model_load_timeouts, |chunk| {
                    if launch_progress.is_some() {
                        self.coordinator.report_replica_download(model_uid, plan.replica_id, chunk);
                    }
                    if let Some(files) = chunk["download_files"].as_array().filter(|files| !files.is_empty()) {
                        if download_log.ready() {
                            download_log.record(
                                model_uid, Some(plan.replica_id), chunk["progress"].as_f64().unwrap_or(0.0), files,
                            );
                        }
                    }
                },
            );
            let loaded = tokio::select! {
                biased;
                _ = wait_until_cancelled(cancel_flag) => {
                    session.shutdown().await?;
                    return Err(SupervisorError::Cancelled(model_uid.to_string()));
                }
                result = loaded_with_progress => result,
            };
            match loaded {
                Ok(mut meta) => {
                    lifecycle::loaded(session.runtime_id(), session.generation(), startup,
                        load_start.elapsed(), &mut meta);
                    meta
                }
                Err(e) => {
                    let _ = session.shutdown().await;
                    return Err(SupervisorError::Runtime(e));
                }
            }
        } else {
            if let Some(delay_ms) = req
                .extra_kwargs
                .get("mock_load_delay_ms")
                .and_then(Value::as_u64)
                .filter(|&ms| ms > 0)
            {
                if let Some((progress_idx, total_replicas)) = launch_progress {
                    let info = format!("Loading model weights in replica {}", plan.replica_id);
                    self.coordinator.update_progress(
                        model_uid,
                        (progress_idx as f64 + 0.5) / total_replicas.max(1) as f64,
                        "LOADING",
                        &info,
                    );
                    self.coordinator.mark_replica_progress(
                        model_uid, plan.replica_id, "LOADING", "loading", 0.0, Some(&info),
                    );
                    let mut p = self.pending_launches.write().unwrap();
                    if let Some(dto) = p.get_mut(model_uid) {
                        dto.status = "LOADING".to_string();
                    }
                }
                tokio::select! {
                    biased;
                    _ = wait_until_cancelled(cancel_flag) => {
                        let _ = session.shutdown().await;
                        return Err(SupervisorError::Cancelled(model_uid.to_string()));
                    }
                    _ = tokio::time::sleep(Duration::from_millis(delay_ms.min(30_000))) => {}
                }
            }
            if req
                .extra_kwargs
                .get("mock_load_fail")
                .and_then(Value::as_bool)
                == Some(true)
            {
                let _ = session.shutdown().await;
                return Err(SupervisorError::ServiceUnavailable(
                    "Injected mock load failure".to_string(),
                ));
            }
            let mut mock_meta = serde_json::Map::new();
            mock_meta.insert("model_uid".into(), json!(model_uid));
            mock_meta.insert("model_type".into(), json!(req.model_type));
            mock_meta.insert("model_name".into(), json!(req.model_name));
            mock_meta.insert("model_engine".into(), json!(eff_engine));
            mock_meta.insert("model_format".into(), json!(req.model_format));
            mock_meta.insert("quantization".into(), json!(req.quantization));
            mock_meta.insert("adapter_mode".into(), json!("mock"));
            if req.model_type.eq_ignore_ascii_case("LLM") {
                let abilities = req
                    .extra_kwargs
                    .get("model_ability")
                    .cloned()
                    .unwrap_or_else(|| json!(["generate", "chat"]));
                let ctx_len = req
                    .extra_kwargs
                    .get("context_length")
                    .cloned()
                    .unwrap_or_else(|| json!(4096));
                mock_meta.insert("model_ability".into(), abilities);
                mock_meta.insert("context_length".into(), ctx_len);
            }
            Value::Object(mock_meta)
        };
        if launch_progress.is_some() {
            self.coordinator.mark_replica_progress(
                model_uid, plan.replica_id, "READY", "completed", 1.0, None,
            );
        }

        let engine_cfg = extract_replica_engine_config(eff_engine.as_deref(), &merged_kwargs);
        let active_rep = ActiveReplica {
            replica_id: plan.replica_id,
            replica_model_uid: plan.replica_model_uid.clone(),
            replica_uid: plan.replica_uid.clone(),
            gpu_indices: plan.gpu_indices.clone(),
            cuda_visible_devices: plan.cuda_visible_devices.clone(),
            model_engine: eff_engine,
            engine_config: engine_cfg,
            session,
            created_at: now_ts(),
        };
        Ok((active_rep, last_meta))
    }

    fn is_allowed_venv_path(&self, candidate: &Path) -> bool {
        let Ok(cand_canon) = std::fs::canonicalize(candidate) else {
            return false;
        };
        let allowed_roots = [
            Some(self.writable_virtualenv_dir.as_path()),
            self.abi_config.virtualenv_root.as_deref(),
        ];
        for root in allowed_roots.into_iter().flatten() {
            if let Ok(root_canon) = std::fs::canonicalize(root) {
                if cand_canon.starts_with(&root_canon) {
                    return true;
                }
            }
        }
        if let Some(ref fb) = self.fallback_python_venv {
            if let Ok(fb_canon) = std::fs::canonicalize(fb) {
                if cand_canon == fb_canon {
                    return true;
                }
            }
        }
        false
    }

    fn validate_resolved_venv(&self, resolved: &ResolvedVenv) -> Result<(), SupervisorError> {
        if !self.is_allowed_venv_path(&resolved.venv_root) {
            tracing::warn!(venv = %resolved.venv_root.display(), "Virtualenv outside server-allowed roots");
            return Err(SupervisorError::BadRequest(
                "Resolved virtualenv is outside server-allowed virtualenv roots".into(),
            ));
        }
        let venv_canon = std::fs::canonicalize(&resolved.venv_root).map_err(|e| {
            tracing::warn!(venv = %resolved.venv_root.display(), error = %e, "Could not resolve virtualenv root");
            SupervisorError::BadRequest("Could not resolve the server's virtualenv root".into())
        })?;
        let py_canon = std::fs::canonicalize(&resolved.python_executable).map_err(|e| {
            tracing::warn!(python = %resolved.python_executable.display(), error = %e, "Could not resolve Python executable");
            SupervisorError::BadRequest("Could not resolve the server's Python executable".into())
        })?;
        if !py_canon.starts_with(&venv_canon) || !py_canon.is_file() {
            tracing::warn!(python = %py_canon.display(), venv = %venv_canon.display(), "Python executable outside virtualenv");
            return Err(SupervisorError::BadRequest(
                "Python executable is outside the server's virtualenv root".into(),
            ));
        }
        Ok(())
    }

    fn try_resolve_existing_model_venv(
        &self,
        req: &LaunchModelRequest,
        require_matching_engine: bool,
    ) -> Result<Option<ResolvedVenv>, SupervisorError> {
        validate_path_segment("model_name", &req.model_name)?;
        if let Some(ref eng) = req.model_engine {
            if !eng.trim().is_empty() {
                validate_path_segment("model_engine", eng)?;
            }
        }

        if let Some(ref explicit) = req.virtual_env_dir {
            let explicit_path = Path::new(explicit);
            let resolved = resolve_configured_venv(explicit_path, &self.abi_config)?;
            self.validate_resolved_venv(&resolved)?;
            return Ok(Some(resolved));
        }

        let engine_candidates: Vec<String> = match req.model_engine.as_deref() {
            Some(e) if !e.is_empty() => vec![e.to_ascii_lowercase(), "default".to_string()],
            _ => vec![
                "default".to_string(),
                "transformers".to_string(),
                "llama.cpp".to_string(),
            ],
        };

        // Prefer instance writable venvs first, then read-only shared v4 venv root.
        let search_roots = [
            Some(self.writable_virtualenv_dir.as_path()),
            self.abi_config.virtualenv_root.as_deref(),
        ];
        for v4_root in search_roots.into_iter().flatten() {
            let model_dir = v4_root.join(&req.model_name);
            for eng in &engine_candidates {
                if require_matching_engine && eng == "default" {
                    continue;
                }
                let eng_dir = model_dir.join(eng);
                if let Some(venv_path) = pick_latest_python_subdir(&eng_dir) {
                    if let Ok(v) = ResolvedVenv::resolve(&venv_path, &self.abi_config, true) {
                        self.validate_resolved_venv(&v)?;
                        return Ok(Some(v));
                    }
                }
            }
            if require_matching_engine {
                continue;
            }
            // Also scan any engine directory under `<v4_root>/<model_name>`
            if let Ok(rd) = std::fs::read_dir(&model_dir) {
                for entry in rd.flatten() {
                    if let Some(name) = entry.file_name().to_str() {
                        if validate_path_segment("model_engine_dir", name).is_err() {
                            continue;
                        }
                    } else {
                        continue;
                    }
                    if entry.path().is_dir() {
                        if let Some(venv_path) = pick_latest_python_subdir(&entry.path()) {
                            if let Ok(v) = ResolvedVenv::resolve(&venv_path, &self.abi_config, true)
                            {
                                self.validate_resolved_venv(&v)?;
                                return Ok(Some(v));
                            }
                        }
                    }
                }
            }
        }
        Ok(None)
    }

    #[cfg(test)]
    fn resolve_model_venv(&self, req: &LaunchModelRequest) -> Result<ResolvedVenv, SupervisorError> {
        if let Some(resolved) = self.try_resolve_existing_model_venv(req, false)? {
            return Ok(resolved);
        }

        if let Some(ref fallback) = self.fallback_python_venv {
            let resolved = resolve_configured_venv(fallback, &self.abi_config)?;
            self.validate_resolved_venv(&resolved)?;
            return Ok(resolved);
        }

        Err(SupervisorError::BadRequest(format!(
            "No virtualenv found for model `{}` (engine={:?}) and no fallback venv configured",
            req.model_name, req.model_engine
        )))
    }

    async fn resolve_or_provision_model_venv(
        &self,
        model_uid: &str,
        req: &mut LaunchModelRequest,
        adapter_mode: &str,
        cancel_flag: &Arc<AtomicBool>,
        exact_engine_override: bool,
        cuda_devices: Option<&str>,
    ) -> Result<ResolvedVenv, SupervisorError> {
        let env_start = Instant::now();
        req.model_engine = effective_model_engine(&req.model_type, req.model_engine.as_deref())
            .map(str::to_owned);
        let llama_devices = |req: &LaunchModelRequest| cuda_devices.filter(|devices| {
            adapter_mode != "mock" && !devices.is_empty() && *devices != "-1"
                && is_llama_backend(req.model_engine.as_deref(), req.model_format.as_deref())
        });
        let llama_gpu = llama_devices(req);
        // Follow the request override or the server default before any per-model venv lookup.
        let enabled = req.enable_virtual_env.unwrap_or_else(|| self.model_virtualenv_enabled());
        if !enabled {
            if let Some(ref fallback) = self.fallback_python_venv {
                let resolved = resolve_configured_venv(fallback, &self.abi_config)?;
                self.validate_resolved_venv(&resolved)?;
                if llama_gpu.is_some() && !self.venv_provisioner
                    .existing_dependencies_compatible(&resolved, llama_gpu, None, cancel_flag, model_uid).await? {
                    return Err(SupervisorError::BadRequest(
                        "Selected Python environment has no CUDA-capable xllamacpp. Enable the model virtualenv or install a compatible GPU wheel.".into()));
                }
                Environment::Base.log(model_uid, req.model_engine.as_deref(), env_start);
                return Ok(resolved);
            }
            return Err(SupervisorError::BadRequest(format!(
                "Model virtualenv is disabled for `{}` but no server fallback is configured",
                req.model_name
            )));
        }

        let automatic_engine = adapter_mode != "mock" && uses_upstream_engine_default(&req.model_type)
            && req.model_engine.is_none();
        if automatic_engine && req.virtual_env_dir.is_none() {
            let selected = tokio::select! {
                biased;
                _ = wait_until_cancelled(cancel_flag) => return Err(SupervisorError::Cancelled(model_uid.into())),
                result = self.venv_provisioner.resolve_model_engine(req, &self.xinference_home, &self.writable_cache_dir) => result?,
            };
            if let Some(engine) = selected {
                req.model_engine = Some(engine);
            }
        }

        let llama_gpu = llama_devices(req);
        let require_matching_engine = adapter_mode != "mock"
            && (exact_engine_override || uses_upstream_engine_default(&req.model_type))
            && req.model_engine.is_some();

        let repair_abi = if let Some(resolved) =
            self.try_resolve_existing_model_venv(req, require_matching_engine)?
        {
            let compatible = adapter_mode == "mock" || self.venv_provisioner
                .existing_dependencies_compatible(&resolved, llama_gpu, crate::venv_provisioner::gguf_profile(req), cancel_flag, model_uid).await?;
            if compatible {
                Environment::Existing.log(model_uid, req.model_engine.as_deref(), env_start);
                return Ok(resolved);
            }
            Some(resolved.python_abi)
        } else {
            None
        };

        if adapter_mode != "mock" {
            self.coordinator.update_progress(
                model_uid,
                0.05,
                "LAUNCHING",
                "Provisioning isolated Python v4 virtualenv on first launch",
            );
            let (provisioned, outcome) = self
                .venv_provisioner
                .provision_with_outcome(
                    req,
                    &self.xinference_home,
                    &self.writable_cache_dir,
                    cancel_flag,
                    repair_abi.as_deref(),
                    llama_gpu,
                )
                .await?;
            self.validate_resolved_venv(&provisioned)?;
            outcome.log(model_uid, req.model_engine.as_deref(), env_start);
            return Ok(provisioned);
        }

        if let Some(ref fallback) = self.fallback_python_venv {
            let resolved = resolve_configured_venv(fallback, &self.abi_config)?;
            self.validate_resolved_venv(&resolved)?;
            return Ok(resolved);
        }

        Err(SupervisorError::BadRequest(format!(
            "No virtualenv found for model `{}` (engine={:?}) and auto-creation disabled / no fallback venv configured",
            req.model_name, req.model_engine
        )))
    }

    pub async fn terminate_model(
        &self,
        model_uid: &str,
    ) -> Result<JobShutdownSummary, SupervisorError> {
        let lock = self.model_lock(model_uid);
        let _model_guard = lock.lock().await;

        let reload = self.reload_tasks.lock().unwrap().remove(model_uid);
        if let Some(reload) = reload {
            reload.cancel.store(true, Ordering::SeqCst);
            let _ = reload.finished.await;
        }
        self.reload_status.lock().unwrap().remove(model_uid);

        let entry = self.models.write().unwrap().remove(model_uid);
        let Some(rec_arc) = entry else {
            let mut pending = self.pending_launches.write().unwrap();
            if pending.get(model_uid).is_some_and(|instance| instance.status == "ERROR") {
                pending.remove(model_uid);
                self.coordinator.clear_launch_progress(model_uid);
                return Ok(JobShutdownSummary {
                    forced_terminate: false,
                    active_processes_after: 0,
                    wait_elapsed_ms: 0.0,
                });
            }
            return Err(SupervisorError::ModelNotFound(model_uid.to_string()));
        };
        self.pending_launches.write().unwrap().remove(model_uid);

        let (sessions, gpu_indices, exclusive_gpu, gpu_committed) = {
            let mut rec = rec_arc.write().unwrap();
            let gpus = rec.all_gpu_indices();
            let sessions: Vec<Arc<MultiplexedSession>> =
                rec.replicas.drain(..).map(|r| r.session).collect();
            (sessions, gpus, rec.exclusive_gpu, rec.gpu_committed)
        };

        let mut last_summary = JobShutdownSummary {
            forced_terminate: false,
            active_processes_after: 0,
            wait_elapsed_ms: 0.0,
        };
        let mut first_err: Option<RuntimeError> = None;

        for sess in sessions {
            let unload_start = Instant::now();
            let reply = sess
                .invoke_unary("unload_model", json!({}), Duration::from_secs(5))
                .await;
            let unload = unload_start.elapsed();
            let shutdown_start = Instant::now();
            let result = sess.shutdown().await;
            lifecycle::unloaded(sess.runtime_id(), sess.generation(), reply.as_ref().ok(),
                unload, shutdown_start.elapsed(), result.as_ref().ok().map(|s| s.forced_terminate));
            match result {
                Ok(s) => {
                    last_summary.forced_terminate |= s.forced_terminate;
                    last_summary.active_processes_after += s.active_processes_after;
                    last_summary.wait_elapsed_ms += s.wait_elapsed_ms;
                }
                Err(e) => {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
            }
        }

        if let Some(err) = first_err {
            return Err(SupervisorError::Runtime(err));
        }
        if gpu_committed {
            self.coordinator
                .release_committed(model_uid, &gpu_indices, exclusive_gpu);
        }
        self.coordinator
            .record_event(model_uid, "INFO", format!("Terminated model {model_uid}"));
        Ok(last_summary)
    }

    pub async fn cancel_launch(&self, model_uid: &str) -> Result<(), SupervisorError> {
        let mut finished = {
            let launches = self.launch_cancels.lock().unwrap();
            let launch = launches.get(model_uid).filter(|l| !l.finishing).ok_or_else(|| {
                SupervisorError::BadRequest(format!("No initial launch in progress for model {model_uid}"))
            })?;
            launch.cancel.store(true, Ordering::SeqCst);
            self.coordinator.update_progress(
                model_uid,
                0.0,
                "CANCELLING",
                "Cancel requested by client",
            );
            launch.finished.clone()
        };
        let stopped = tokio::time::timeout(self.cancel_launch_timeout, async {
            let status = finished.wait_for(Option::is_some).await;
            status.is_ok_and(|value| *value == Some(true))
        })
        .await
        .unwrap_or(false);
        if !stopped {
            return Err(SupervisorError::ServiceUnavailable(format!(
                "Initial launch did not confirm cancellation for {model_uid}"
            )));
        }
        Ok(())
    }

    pub fn can_cancel_launch(&self, model_uid: &str) -> bool {
        self.launch_cancels
            .lock()
            .unwrap()
            .get(model_uid)
            .is_some_and(|launch| !launch.finishing && !launch.cancel.load(Ordering::SeqCst))
    }

    pub fn instance_status(&self, model_uid: &str) -> Option<String> {
        if let Some(rec_arc) = self.models.read().unwrap().get(model_uid) {
            return Some(rec_arc.read().unwrap().sleep_state.as_str().to_string());
        }
        self.pending_launches
            .read()
            .unwrap()
            .get(model_uid)
            .map(|dto| dto.status.clone())
    }

    pub fn list_models(&self) -> HashMap<String, Value> {
        let guard = self.models.read().unwrap();
        let mut out = HashMap::new();
        for (uid, rec_arc) in guard.iter() {
            let rec = rec_arc.read().unwrap();
            out.insert(uid.clone(), rec.metadata.clone());
        }
        out
    }

    pub fn running_gpu_processes(&self) -> HashMap<String, Vec<u32>> {
        self.models
            .read()
            .unwrap()
            .iter()
            .filter_map(|(uid, record)| {
                let record = record.read().unwrap();
                let pids: Vec<_> = record.replicas.iter()
                    .filter(|replica| !replica.gpu_indices.is_empty() && replica.session.is_healthy())
                    .map(|replica| replica.session.child_pid())
                    .collect();
                (!pids.is_empty()).then(|| (uid.clone(), pids))
            })
            .collect()
    }

    pub fn describe_model(&self, model_uid: &str) -> Result<Value, SupervisorError> {
        let guard = self.models.read().unwrap();
        let rec_arc = guard
            .get(model_uid)
            .ok_or_else(|| SupervisorError::ModelNotFound(model_uid.to_string()))?;
        let desc = rec_arc.read().unwrap().metadata.clone();
        Ok(desc)
    }

    pub fn list_instances(&self) -> Vec<ModelInstanceDto> {
        let mut items: HashMap<String, ModelInstanceDto> = HashMap::new();
        {
            let guard = self.models.read().unwrap();
            for rec_arc in guard.values() {
                let rec = rec_arc.read().unwrap();
                items.insert(
                    rec.model_uid.clone(),
                    ModelInstanceDto {
                        model_uid: rec.model_uid.clone(),
                        model_name: rec.model_name.clone(),
                        model_type: rec.model_type.clone(),
                        model_engine: rec.model_engine.clone(),
                        model_version: rec.launch_req.model_version.clone(),
                        model_format: rec.model_format.clone(),
                        quantization: rec.quantization.clone(),
                        replica: if rec.replicas.is_empty() {
                            rec.gpu_plans.len().max(1)
                        } else {
                            rec.replicas.len()
                        },
                        status: rec.sleep_state.as_str().to_string(),
                        pids: rec.replicas.iter().map(|r| r.session.child_pid()).collect(),
                    },
                );
            }
        }
        {
            let pending = self.pending_launches.read().unwrap();
            for (uid, dto) in pending.iter() {
                items.entry(uid.clone()).or_insert_with(|| dto.clone());
            }
        }
        items.into_values().collect()
    }

    pub fn get_progress(&self, model_uid: &str) -> Result<LaunchProgressSnapshot, SupervisorError> {
        self.coordinator
            .get_progress(model_uid)
            .ok_or_else(|| SupervisorError::ModelNotFound(model_uid.to_string()))
    }

    pub fn get_launch_progress_details(&self, model_uid: &str) -> Value {
        self.coordinator.launch_progress_details(model_uid)
    }

    pub fn get_sdapi_progress(&self, request_id: &str) -> Option<f64> {
        self.sdapi_requests.progress(request_id)
    }

    pub fn get_request_progress(&self, request_id: &str) -> Option<RequestProgressSnapshot> {
        self.sdapi_requests.progress_snapshot(request_id)
    }

    pub async fn invoke_tracked_request(
        &self,
        model_uid: &str,
        expected_type: Option<&str>,
        request_id: Option<&str>,
        method: &str,
        params: Value,
        wait: Duration,
    ) -> Result<Value, SupervisorError> {
        let (session, _, _activity_guard) =
            self.pick_session_or_wake(model_uid, expected_type).await?;
        self.sdapi_requests
            .invoke(session, model_uid, request_id, method, params, wait)
            .await
    }

    pub async fn abort_request(
        &self,
        model_uid: &str,
        request_id: &str,
        block_seconds: i64,
    ) -> Result<&'static str, SupervisorError> {
        let known_model = self.models.read().unwrap().contains_key(model_uid);
        let result = self.sdapi_requests.abort(model_uid, request_id, block_seconds).await?;
        Ok(if known_model { result } else { "NO_OP" })
    }

    pub async fn get_model_runtime(&self, model_uid: &str) -> Result<Value, SupervisorError> {
        let targets: Vec<(String, Arc<MultiplexedSession>)> = {
            let guard = self.models.read().unwrap();
            let rec_arc = guard
                .get(model_uid)
                .ok_or_else(|| SupervisorError::ModelNotFound(model_uid.to_string()))?;
            let rec = rec_arc.read().unwrap();
            rec.replicas
                .iter()
                .map(|r| (r.replica_model_uid.clone(), r.session.clone()))
                .collect()
        };
        let expected_uids: Vec<String> = targets.iter().map(|(u, _)| u.clone()).collect();
        let probe_futures = targets.into_iter().map(|(rep_uid, sess)| async move {
            let len = sess
                .invoke_unary("get_runtime_context_length", json!({}), Duration::from_secs(3))
                .await
                .ok()
                .and_then(|v| v.get("runtime_context_length").and_then(Value::as_i64))
                .filter(|&n| n > 0);
            (rep_uid, len)
        });
        let probed: Vec<(String, Option<i64>)> = futures_util::future::join_all(probe_futures).await;

        let current_uids: Option<Vec<String>> = {
            let guard = self.models.read().unwrap();
            guard.get(model_uid).map(|r| {
                r.read()
                    .unwrap()
                    .replicas
                    .iter()
                    .map(|rep| rep.replica_model_uid.clone())
                    .collect()
            })
        };
        let topology_stable = current_uids.as_ref() == Some(&expected_uids);
        let runtime_context_length: Option<i64> =
            if topology_stable && !probed.is_empty() && probed.iter().all(|(_, v)| v.is_some()) {
                probed.iter().filter_map(|(_, v)| *v).min()
            } else {
                None
            };
        let replicas: Vec<Value> = probed
            .into_iter()
            .map(|(rep_uid, len)| {
                json!({
                    "replica_uid": rep_uid,
                    "runtime_context_length": len,
                })
            })
            .collect();
        Ok(json!({
            "model_uid": model_uid,
            "runtime_context_length": runtime_context_length,
            "replicas": replicas,
        }))
    }

    pub async fn invoke_sdapi_generation(
        &self,
        model_uid: &str,
        request_id: Option<&str>,
        method: &str,
        params: Value,
        wait: Duration,
    ) -> Result<Value, SupervisorError> {
        let (session, _, _activity) = self.pick_session_or_wake(model_uid, Some("image")).await?;
        self.sdapi_requests
            .invoke(session, model_uid, request_id, method, params, wait)
            .await
    }

    pub async fn interrupt_sdapi_generation(
        &self,
        model_uid: &str,
        request_id: &str,
    ) -> Result<&'static str, SupervisorError> {
        let model = self.describe_model(model_uid)?;
        if let Some(model_type) = model.get("model_type").and_then(Value::as_str) {
            if !model_type.eq_ignore_ascii_case("image") {
                return Err(SupervisorError::BadRequest(format!(
                    "Model `{model_uid}` is type `{model_type}`, expected `image`"
                )));
            }
        }
        Ok(self.sdapi_requests.interrupt(model_uid, request_id).await?)
    }

    pub fn get_events(&self, model_uid: &str) -> Vec<ModelEventRecord> {
        self.coordinator.get_events(model_uid)
    }

    pub fn get_replicas(&self, model_uid: &str) -> Result<Vec<ReplicaInfoDto>, SupervisorError> {
        let guard = self.models.read().unwrap();
        let rec_arc = guard
            .get(model_uid)
            .ok_or_else(|| SupervisorError::ModelNotFound(model_uid.to_string()))?;
        let rec = rec_arc.read().unwrap();
        Ok(rec
            .replicas
            .iter()
            .map(|r| ReplicaInfoDto {
                replica_id: r.replica_id,
                replica_model_uid: r.replica_model_uid.clone(),
                replica_uid: r.replica_uid.clone(),
                accelerators: r.gpu_indices.clone(),
                gpu_idx: r.gpu_indices.clone(),
                generation: r.session.generation(),
                pid: r.session.child_pid(),
                status: if r.session.invalidation_reason().is_some() {
                    "INVALIDATED".to_string()
                } else {
                    "READY".to_string()
                },
                created_at: r.created_at,
            })
            .collect())
    }

    pub fn get_pending_replica_statuses(&self, model_uid: &str, worker_address: &str) -> Vec<Value> {
        if !self.pending_launches.read().unwrap().contains_key(model_uid) {
            return Vec::new();
        }
        self.coordinator.planned_replica_statuses(model_uid, worker_address)
    }

    fn record_planned_replicas(&self, model_uid: &str, plans: &[ReplicaGpuPlan]) {
        let created_ts = now_ts() as i64;
        self.coordinator.plan_replica_progress(model_uid, plans.iter().map(|plan| {
            LaunchReplicaProgress::starting(
                plan.replica_id,
                &plan.replica_model_uid,
                &plan.replica_uid,
                &plan.gpu_indices,
                created_ts,
            )
        }));
    }

    /// Add `req.replica` online replicas to an active model (rollback-safe on multi-replica failure).
    pub async fn add_replicas(
        &self,
        model_uid: &str,
        req: AddReplicaRequest,
        worker_address: &str,
    ) -> Result<Value, SupervisorError> {
        let lock = self.model_lock(model_uid);
        let _model_guard = lock.lock().await;

        if self.reload_tasks.lock().unwrap().contains_key(model_uid) {
            return Err(SupervisorError::Conflict(
                "Model reload is in progress; cannot scale replicas".to_string(),
            ));
        }

        self.ensure_accepting_launches()?;
        let (
            mut base_launch_req,
            resolved_venv,
            adapter_mode,
            require_v420,
            exclusive_gpu,
            next_id,
            existing_uids,
            existing_replica_gpus,
        ) = {
            let guard = self.models.read().unwrap();
            let rec_arc = guard
                .get(model_uid)
                .ok_or_else(|| SupervisorError::BadRequest(format!("Model `{model_uid}` not found")))?;
            let rec = rec_arc.read().unwrap();
            if rec.sleep_state != ModelSleepState::Ready {
                return Err(SupervisorError::Conflict("Wake the sleeping model before changing replicas or reloading".into()));
            }
            if rec.replicas.is_empty() {
                return Err(SupervisorError::BadRequest(format!(
                    "No active replicas for model `{model_uid}`"
                )));
            }
            let max_id = rec.replicas.iter().map(|r| r.replica_id).max().unwrap_or(0);
            let existing_uids: HashSet<String> =
                rec.replicas.iter().map(|r| r.replica_uid.clone()).collect();
            let existing_replica_gpus = rec.replicas.first().map(|r| r.gpu_indices.len());
            (
                rec.launch_req.clone(),
                rec.resolved_venv.clone(),
                rec.adapter_mode.clone(),
                rec.require_v420,
                rec.exclusive_gpu,
                max_id + 1,
                existing_uids,
                existing_replica_gpus,
            )
        };

        if let Some(ref eng) = req.model_engine {
            base_launch_req.model_engine = Some(eng.clone());
        }
        let scale_gpu_count = match req.n_gpu.as_ref() {
            Some(v) if !v.is_null() => Some(v.clone()),
            _ => match base_launch_req.n_gpu.as_ref() {
                Some(Value::Null) => Some(Value::Null),
                Some(Value::Number(n)) => Some(Value::Number(n.clone())),
                other => {
                    if let Some(gpus_per_rep) = existing_replica_gpus {
                        if gpus_per_rep == 0
                            && (base_launch_req.gpu_idx.is_some()
                                || base_launch_req.replica_config.is_some())
                        {
                            Some(Value::Null)
                        } else if gpus_per_rep > 0 {
                            Some(json!(gpus_per_rep))
                        } else {
                            other.cloned()
                        }
                    } else {
                        other.cloned()
                    }
                }
            },
        };
        base_launch_req.n_gpu = scale_gpu_count.clone();

        let host_gpus = self.effective_host_gpus();
        let plans = plan_replica_gpus(
            model_uid,
            req.replica,
            next_id,
            scale_gpu_count.as_ref(),
            None,
            req.replica_config.as_ref(),
            true, // Online replica scale normalizes n_gpu=0 to CPU-only matching supervisor.py#L5970
            &host_gpus,
            &existing_uids,
            &self.coordinator,
        )?;
        // Scaling a CPU-only deployment onto CUDA cannot reuse its CPU wheel.
        let devices = assigned_cuda_devices(&plans, &base_launch_req.extra_kwargs);
        let resolved_venv = if adapter_mode != "mock"
            && is_llama_backend(base_launch_req.model_engine.as_deref(), base_launch_req.model_format.as_deref())
            && devices.is_some()
        {
            self.resolve_or_provision_model_venv(model_uid, &mut base_launch_req, &adapter_mode,
                &self.stopping, false, devices).await?
        } else {
            resolved_venv
        };
        let new_gpus: Vec<String> = plans
            .iter()
            .flat_map(|p| p.gpu_indices.iter().cloned())
            .collect();

        self.coordinator
            .reserve_gpus_for_existing(model_uid, &new_gpus, exclusive_gpu)
            .map_err(SupervisorError::Conflict)?;
        self.record_planned_replicas(model_uid, &plans);

        let cancel_flag = self.stopping.clone();
        let mut added: Vec<ActiveReplica> = Vec::with_capacity(plans.len());
        for (idx, plan) in plans.iter().enumerate() {
            match self
                .spawn_and_load_single_replica(
                    model_uid,
                    &base_launch_req,
                    plan,
                    &resolved_venv,
                    &adapter_mode,
                    require_v420,
                    Some((idx, plans.len())),
                    &cancel_flag,
                )
                .await
            {
                Ok((rep, _)) => added.push(rep),
                Err(err) => {
                    for prev in added.into_iter().rev() {
                        let _ = prev
                            .session
                            .invoke_unary("unload_model", json!({}), Duration::from_secs(5))
                            .await;
                        let _ = prev.session.shutdown().await;
                    }
                    self.coordinator
                        .release_gpu_slice(model_uid, &new_gpus, exclusive_gpu);
                    for plan in &plans {
                        self.coordinator.mark_replica_progress(
                            model_uid, plan.replica_id, "ERROR", "failed", 0.0,
                            Some("Replica scale-up failed"),
                        );
                    }
                    return Err(err);
                }
            }
        }

        let items: Vec<Value> = added
            .iter()
            .map(|r| {
                json!({
                    "replica_id": r.replica_id,
                    "replica_model_uid": r.replica_model_uid,
                    "replica_uid": r.replica_uid,
                    "worker_address": worker_address,
                })
            })
            .collect();

        let maybe_rec = self.models.read().unwrap().get(model_uid).cloned();
        if let Some(rec_arc) = maybe_rec {
            let mut rec = rec_arc.write().unwrap();
            // Publish only after every new replica has loaded. Preserve the
            // effective engine and environment even for mixed CPU/CUDA plans.
            for (mut plan, active) in plans.into_iter().zip(&added) {
                plan.model_engine = active.model_engine.clone();
                rec.scaled_venvs.insert(plan.replica_id, resolved_venv.clone());
                rec.gpu_plans.push(plan);
            }
            rec.replicas.extend(added);
            rec.sync_metadata_counts();
            self.coordinator
                .update_progress(model_uid, 1.0, "READY", "Model loaded and ready");
        } else {
            for prev in added.into_iter().rev() {
                let _ = prev.session.shutdown().await;
            }
            self.coordinator
                .release_gpu_slice(model_uid, &new_gpus, exclusive_gpu);
            return Err(SupervisorError::BadRequest(format!(
                "Model `{model_uid}` was terminated while scaling"
            )));
        }

        if items.len() == 1 {
            Ok(items.into_iter().next().unwrap())
        } else {
            Ok(json!({
                "replica": items.len(),
                "replicas": items,
            }))
        }
    }

    /// Remove a single replica by `replica_id`; if `remaining_replicas == 0`, terminates model entry.
    pub async fn remove_replica(
        &self,
        model_uid: &str,
        replica_id: usize,
    ) -> Result<usize, SupervisorError> {
        let lock = self.model_lock(model_uid);
        let _model_guard = lock.lock().await;

        if self.reload_tasks.lock().unwrap().contains_key(model_uid) {
            return Err(SupervisorError::Conflict(
                "Model reload is in progress; cannot remove replica".to_string(),
            ));
        }

        let (removed_rep, remaining, exclusive_gpu) = {
            let mut models_guard = self.models.write().unwrap();
            let rec_arc = models_guard
                .get(model_uid)
                .ok_or_else(|| SupervisorError::BadRequest(format!("Model `{model_uid}` not found")))?
                .clone();
            let mut rec = rec_arc.write().unwrap();
            if rec.sleep_state != ModelSleepState::Ready {
                return Err(SupervisorError::Conflict("Wake the sleeping model before changing replicas or reloading".into()));
            }
            let Some(pos) = rec.replicas.iter().position(|r| r.replica_id == replica_id) else {
                return Err(SupervisorError::BadRequest(format!(
                    "Replica `{replica_id}` not found for model `{model_uid}`"
                )));
            };
            rec.gpu_plans.retain(|plan| plan.replica_id != replica_id);
            rec.scaled_venvs.remove(&replica_id);
            let removed = rec.replicas.remove(pos);
            let remaining = rec.replicas.len();
            let excl = rec.exclusive_gpu;
            if remaining == 0 {
                drop(rec);
                models_guard.remove(model_uid);
            } else {
                rec.sync_metadata_counts();
            }
            (removed, remaining, excl)
        };

        let _ = removed_rep
            .session
            .invoke_unary("unload_model", json!({}), Duration::from_secs(5))
            .await;
        removed_rep.session.shutdown().await?;
        self.coordinator.remove_replica_progress(model_uid, replica_id);

        if remaining == 0 {
            self.coordinator
                .release_committed(model_uid, &removed_rep.gpu_indices, exclusive_gpu);
            self.pending_launches.write().unwrap().remove(model_uid);
        } else {
            self.coordinator
                .release_gpu_slice(model_uid, &removed_rep.gpu_indices, exclusive_gpu);
        }
        Ok(remaining)
    }

    pub fn get_reload_config(&self, model_uid: &str) -> Result<Value, SupervisorError> {
        let guard = self.models.read().unwrap();
        let rec_arc = guard
            .get(model_uid)
            .ok_or_else(|| SupervisorError::BadRequest(format!("Model `{model_uid}` not found")))?;
        let rec = rec_arc.read().unwrap();
        let rep_rows: Vec<(String, Map<String, Value>)> = rec
            .replicas
            .iter()
            .map(|r| (r.replica_model_uid.clone(), r.engine_config.clone()))
            .collect();
        Ok(build_reload_config_response(
            rec.model_engine.as_deref(),
            &rep_rows,
        ))
    }

    /// Start async rolling parameter reload (returning 202 payload with `operation_id`).
    /// Branches between in-place drain/apply (`reasoning_content`) and per-replica generation
    /// replacement with automatic preservation/restoration of old healthy replicas on failure.
    pub async fn start_reload_model(
        self: &Arc<Self>,
        model_uid: &str,
        body: &Value,
        history: Option<Arc<LaunchHistoryStore>>,
    ) -> Result<Value, SupervisorError> {
        if self.reload_tasks.lock().unwrap().contains_key(model_uid) {
            return Err(SupervisorError::Conflict(
                "This model already has a reload in progress".to_string(),
            ));
        }

        let model_lock = self.model_lock(model_uid);
        let _model_guard = model_lock.lock().await;

        if self.reload_tasks.lock().unwrap().contains_key(model_uid) {
            return Err(SupervisorError::Conflict(
                "This model already has a reload in progress".to_string(),
            ));
        }

        #[derive(Clone)]
        struct ReplicaReloadSnapshot {
            replica_id: usize,
            replica_model_uid: String,
            replica_uid: String,
            gpu_indices: Vec<String>,
            cuda_visible_devices: Option<String>,
            model_engine: Option<String>,
            engine_config: Map<String, Value>,
            session: Arc<MultiplexedSession>,
        }

        let (
            model_engine,
            mut base_launch_req,
            resolved_venv,
            adapter_mode,
            require_v420,
            snapshots,
        ) = {
            let guard = self.models.read().unwrap();
            let rec_arc = guard.get(model_uid).ok_or_else(|| {
                SupervisorError::BadRequest(format!("Model not found: {model_uid}"))
            })?;
            let rec = rec_arc.read().unwrap();
            if rec.sleep_state != ModelSleepState::Ready {
                return Err(SupervisorError::Conflict("Wake the sleeping model before changing replicas or reloading".into()));
            }
            if rec.replicas.is_empty() {
                return Err(SupervisorError::BadRequest(format!(
                    "No active replicas for model: {model_uid}"
                )));
            }
            for rep in &rec.replicas {
                if !rep.session.is_healthy() {
                    return Err(SupervisorError::ServiceUnavailable(format!(
                        "Replica `{}` is not ready for reload",
                        rep.replica_model_uid
                    )));
                }
            }
            let snaps: Vec<ReplicaReloadSnapshot> = rec
                .replicas
                .iter()
                .map(|r| ReplicaReloadSnapshot {
                    replica_id: r.replica_id,
                    replica_model_uid: r.replica_model_uid.clone(),
                    replica_uid: r.replica_uid.clone(),
                    gpu_indices: r.gpu_indices.clone(),
                    cuda_visible_devices: r.cuda_visible_devices.clone(),
                    model_engine: r.model_engine.clone(),
                    engine_config: r.engine_config.clone(),
                    session: r.session.clone(),
                })
                .collect();
            (
                rec.model_engine.clone(),
                rec.launch_req.clone(),
                rec.resolved_venv.clone(),
                rec.adapter_mode.clone(),
                rec.require_v420,
                snaps,
            )
        };

        let validated = validate_reload_payload(model_engine.as_deref(), body)?;

        let mut rand_bytes = [0u8; 16];
        rand::thread_rng().fill_bytes(&mut rand_bytes);
        let op_id = hex::encode(rand_bytes);
        let initial_replicas: Vec<Value> = snapshots
            .iter()
            .map(|s| {
                json!({
                    "replica_uid": s.replica_model_uid,
                    "status": "queued",
                    "stage": "queued",
                })
            })
            .collect();
        let initial_status = json!({
            "operation_id": op_id,
            "model_uid": model_uid,
            "status": "reloading",
            "stage": "queued",
            "started_at": now_ts(),
            "weights_reused": false,
            "completed_replicas": 0,
            "replica_count": snapshots.len(),
            "replicas": initial_replicas,
        });

        let cancel_flag = Arc::new(AtomicBool::new(false));
        let (finished_tx, finished_rx) = oneshot::channel();
        {
            let mut reloads = self.reload_tasks.lock().unwrap();
            self.ensure_accepting_launches()?;
            reloads.insert(model_uid.to_string(), ReloadTask {
                cancel: cancel_flag.clone(),
                finished: finished_rx,
            });
        }
        self.reload_status
            .lock()
            .unwrap()
            .insert(model_uid.to_string(), initial_status.clone());

        let sup = Arc::clone(self);
        let uid = model_uid.to_string();
        let expected_uids: Vec<String> = snapshots
            .iter()
            .map(|s| s.replica_model_uid.clone())
            .collect();

        let spawned_status = initial_status.clone();
        tokio::spawn(async move {
            let mut st_map = spawned_status
                .as_object()
                .cloned()
                .unwrap_or_else(Map::new);
            let mut any_error = false;
            let patch = validated.model_config.clone();
            let drain_wait = Duration::from_secs_f64(validated.drain_timeout);
            for (k, v) in &patch {
                base_launch_req.extra_kwargs.insert(k.clone(), v.clone());
            }

            for (idx, snap) in snapshots.iter().enumerate() {
                if cancel_flag.load(Ordering::SeqCst) {
                    break;
                }
                // Verify active topology matches before touching next replica
                let current_uids: Option<Vec<String>> = {
                    let g = sup.models.read().unwrap();
                    g.get(&uid).map(|r| {
                        r.read()
                            .unwrap()
                            .replicas
                            .iter()
                            .map(|rep| rep.replica_model_uid.clone())
                            .collect()
                    })
                };
                if current_uids.as_ref() != Some(&expected_uids) {
                    st_map.insert("status".into(), json!("error"));
                    st_map.insert("stage".into(), json!("error"));
                    st_map.insert(
                        "error".into(),
                        json!("Model placement changed during reload"),
                    );
                    any_error = true;
                    break;
                }

                let stage_str = if validated.is_hot_only {
                    "draining"
                } else {
                    "loading"
                };
                if let Some(reps) = st_map.get_mut("replicas").and_then(Value::as_array_mut) {
                    if let Some(row) = reps[idx].as_object_mut() {
                        row.insert("status".into(), json!("reloading"));
                        row.insert("stage".into(), json!(stage_str));
                        row.insert("started_at".into(), json!(now_ts()));
                    }
                }
                st_map.insert("stage".into(), json!(stage_str));
                st_map.insert("current_replica".into(), json!(snap.replica_model_uid));
                sup.reload_status
                    .lock()
                    .unwrap()
                    .insert(uid.clone(), Value::Object(st_map.clone()));

                let mut replica_ok = false;
                let mut replica_err = String::new();
                let mut replica_restored = false;
                let mut weights_reused = false;

                if validated.is_hot_only {
                    let params = json!({
                        "model_config": patch,
                        "drain_timeout": validated.drain_timeout,
                    });
                    let timeout_dur = Duration::from_secs_f64(validated.drain_timeout.max(1.0));
                    let applied = tokio::select! {
                        biased;
                        _ = wait_until_cancelled(&cancel_flag) => break,
                        result = snap.session.invoke_unary("apply_hot_reload_config", params, timeout_dur) => result,
                    };
                    match applied {
                        Ok(res) if res.get("applied").and_then(Value::as_bool) == Some(true)
                            && res.get("weights_reused").and_then(Value::as_bool) == Some(true) =>
                        {
                            weights_reused = true;
                            replica_ok = true;
                            let g = sup.models.read().unwrap();
                            if let Some(rec_arc) = g.get(&uid) {
                                let mut rec = rec_arc.write().unwrap();
                                if let Some(rep) = rec
                                    .replicas
                                    .iter_mut()
                                    .find(|r| Arc::ptr_eq(&r.session, &snap.session))
                                {
                                    for (k, v) in &patch {
                                        rep.engine_config.insert(k.clone(), v.clone());
                                    }
                                }
                            }
                        }
                        Ok(_) => {
                            replica_err = "Adapter did not confirm applying the hot reload".into();
                            replica_restored = snap.session.is_healthy();
                        }
                        Err(e) => {
                            tracing::warn!(target: crate::WORKER_PROGRESS_LOG_TARGET,
                                model_uid = ?uid, error_kind = e.diagnostic_kind(), "In-place reload failed");
                            replica_err = "In-place reload failed; see server logs for details".into();
                            replica_restored = snap.session.is_healthy();
                        }
                    }
                } else {
                    let mut rep_req = base_launch_req.clone();
                    let mut exact_engine_override = false;
                    if let Some(engine) = effective_model_engine(&rep_req.model_type, snap.model_engine.as_deref()) {
                        exact_engine_override = !rep_req.model_engine.as_deref().is_some_and(|base| base.eq_ignore_ascii_case(engine));
                        rep_req.model_engine = Some(engine.to_owned());
                    }
                    let mut rep_cfg = snap.engine_config.clone();
                    for (k, v) in &patch {
                        rep_cfg.insert(k.clone(), v.clone());
                        rep_req.extra_kwargs.insert(k.clone(), v.clone());
                    }
                    let plan = ReplicaGpuPlan {
                        replica_id: snap.replica_id,
                        replica_model_uid: snap.replica_model_uid.clone(),
                        replica_uid: snap.replica_uid.clone(),
                        gpu_indices: snap.gpu_indices.clone(),
                        cuda_visible_devices: snap.cuda_visible_devices.clone(),
                        model_engine: snap.model_engine.clone(),
                        engine_config: rep_cfg,
                    };
                    let devices = replica_cuda_devices(&plan, &rep_req.extra_kwargs);
                    match sup
                        .resolve_or_provision_model_venv(&uid, &mut rep_req, &adapter_mode, &cancel_flag, exact_engine_override, devices)
                        .await
                    {
                        Ok(new_venv) => {
                            let venv_to_use = new_venv;
                            match sup
                                .spawn_and_load_single_replica(
                                    &uid,
                                    &rep_req,
                                    &plan,
                                    &venv_to_use,
                                    &adapter_mode,
                                    require_v420,
                                    None,
                                    &cancel_flag,
                                )
                                .await
                            {
                                Ok((new_rep, _meta)) => {
                                    enum SwapOutcome {
                                        Swapped(Arc<MultiplexedSession>),
                                        MissingModel(ActiveReplica),
                                        MissingReplica(ActiveReplica),
                                    }
                                    let outcome = {
                                        let g = sup.models.read().unwrap();
                                        if let Some(rec_arc) = g.get(&uid) {
                                            let mut rec = rec_arc.write().unwrap();
                                            if let Some(slot) = rec
                                                .replicas
                                                .iter_mut()
                                                .find(|r| Arc::ptr_eq(&r.session, &snap.session))
                                            {
                                                let old = slot.session.clone();
                                                old.begin_retirement();
                                                *slot = new_rep;
                                                SwapOutcome::Swapped(old)
                                            } else {
                                                SwapOutcome::MissingReplica(new_rep)
                                            }
                                        } else {
                                            SwapOutcome::MissingModel(new_rep)
                                        }
                                    };
                                    match outcome {
                                        SwapOutcome::Swapped(old) => {
                                            st_map.insert("stage".into(), json!("draining"));
                                            if let Some(row) = st_map.get_mut("replicas")
                                                .and_then(Value::as_array_mut)
                                                .and_then(|rows| rows.get_mut(idx))
                                                .and_then(Value::as_object_mut)
                                            {
                                                row.insert("stage".into(), json!("draining"));
                                            }
                                            sup.reload_status.lock().unwrap().insert(
                                                uid.clone(), Value::Object(st_map.clone()),
                                            );
                                            tokio::select! {
                                                biased;
                                                _ = wait_until_cancelled(&cancel_flag) => {}
                                                _ = old.wait_for_engine_responses() => {}
                                                _ = tokio::time::sleep(drain_wait) => {
                                                    sup.coordinator.record_event(
                                                        &uid, "WARNING",
                                                        "Reload retirement is still waiting for admitted requests",
                                                    );
                                                    tokio::select! {
                                                        _ = wait_until_cancelled(&cancel_flag) => {}
                                                        _ = old.wait_for_engine_responses() => {}
                                                    }
                                                }
                                            }
                                            if !cancel_flag.load(Ordering::SeqCst) {
                                                tokio::select! {
                                                    _ = wait_until_cancelled(&cancel_flag) => {}
                                                    _ = old.invoke_unary(
                                                        "unload_model", json!({}), drain_wait,
                                                    ) => {}
                                                }
                                            }
                                            match old.shutdown().await {
                                                Ok(_) => replica_ok = true,
                                                Err(e) => {
                                                    tracing::warn!(target: crate::WORKER_PROGRESS_LOG_TARGET,
                                                        model_uid = ?uid, error_kind = e.diagnostic_kind(), "Could not retire old replica");
                                                    replica_err = "Could not retire the old replica; see server logs for details".into();
                                                }
                                            }
                                        }
                                        SwapOutcome::MissingModel(new_rep) => {
                                            replica_err =
                                                "Model was terminated during reload".into();
                                            let _ = new_rep.session.shutdown().await;
                                        }
                                        SwapOutcome::MissingReplica(new_rep) => {
                                            replica_err =
                                                "Model replica disappeared during reload".into();
                                            let _ = new_rep.session.shutdown().await;
                                        }
                                    }
                                }
                                Err(e) => {
                                    tracing::warn!(target: crate::WORKER_PROGRESS_LOG_TARGET,
                                        model_uid = ?uid, error_kind = e.diagnostic_kind(), "Replacement replica failed");
                                    replica_err = "Replacement replica failed; see server logs for details".into();
                                    // Existing replica stays alive and serving!
                                    replica_restored = snap.session.is_healthy();
                                }
                            }
                        }
                        Err(e) => {
                            tracing::warn!(target: crate::WORKER_PROGRESS_LOG_TARGET,
                                model_uid = ?uid, error_kind = e.diagnostic_kind(), "Could not prepare replacement replica");
                            replica_err = "Could not prepare the replacement replica; see server logs for details".into();
                            replica_restored = snap.session.is_healthy();
                        }
                    }
                    let _ = resolved_venv;
                }

                if let Some(reps) = st_map.get_mut("replicas").and_then(Value::as_array_mut) {
                    if let Some(row) = reps[idx].as_object_mut() {
                        if replica_ok {
                            row.insert("status".into(), json!("ready"));
                            row.insert("stage".into(), json!("ready"));
                            row.insert("weights_reused".into(), json!(weights_reused));
                            row.insert("finished_at".into(), json!(now_ts()));
                        } else {
                            row.insert("status".into(), json!("error"));
                            row.insert("stage".into(), json!("error"));
                            row.insert("error".into(), json!(replica_err));
                            row.insert("restored".into(), json!(replica_restored));
                            any_error = true;
                        }
                    }
                }
                update_reload_progress_fields(&mut st_map, !any_error);
                sup.reload_status
                    .lock()
                    .unwrap()
                    .insert(uid.clone(), Value::Object(st_map.clone()));
                if any_error {
                    break;
                }
            }

            if cancel_flag.load(Ordering::SeqCst) {
                st_map.insert("status".into(), json!("cancelled"));
                st_map.insert("stage".into(), json!("cancelled"));
            } else if !any_error {
                let g = sup.models.read().unwrap();
                if let Some(rec_arc) = g.get(&uid) {
                    let mut rec = rec_arc.write().unwrap();
                    for (k, v) in &patch {
                        rec.launch_req.extra_kwargs.insert(k.clone(), v.clone());
                    }
                }
                drop(g);
                if let Some(hist) = history {
                    let _ = hist.update_autostart_launch_config(&uid, &patch);
                }
                st_map.insert("status".into(), json!("ready"));
                st_map.insert("stage".into(), json!("ready"));
            } else {
                st_map.insert("status".into(), json!("error"));
                st_map.insert("stage".into(), json!("error"));
            }
            st_map.insert("finished_at".into(), json!(now_ts()));
            update_reload_progress_fields(&mut st_map, false);
            sup.reload_status
                .lock()
                .unwrap()
                .insert(uid.clone(), Value::Object(st_map));
            sup.reload_tasks.lock().unwrap().remove(&uid);
            let _ = finished_tx.send(());
        });

        Ok(initial_status)
    }

    pub fn get_reload_status(&self, model_uid: &str) -> Value {
        self.reload_status
            .lock()
            .unwrap()
            .get(model_uid)
            .cloned()
            .unwrap_or_else(|| json!({ "status": "idle" }))
    }

    /// One round-robin turn per handshake. Never hold model locks across IPC.
    pub fn realtime_candidates(&self, uid: &str) -> Vec<Arc<MultiplexedSession>> {
        let models = self.models.read().unwrap();
        let Some(record) = models.get(uid) else { return Vec::new() };
        let record = record.read().unwrap();
        let count = record.replicas.len();
        if count == 0 { return Vec::new(); }
        let start = record.rr_cursor.fetch_add(1, Ordering::Relaxed) % count;
        record.replicas.iter().cycle().skip(start).take(count)
            .filter(|r| r.session.is_healthy())
            .map(|r| r.session.clone()).collect()
    }

    pub fn pick_session(
        &self,
        model_uid: &str,
        expected_type: Option<&str>,
    ) -> Result<(Arc<MultiplexedSession>, Value), SupervisorError> {
        let guard = self.models.read().unwrap();
        let rec_arc = guard
            .get(model_uid)
            .ok_or_else(|| SupervisorError::ModelNotFound(model_uid.to_string()))?;
        let rec = rec_arc.read().unwrap();
        if let Some(exp) = expected_type {
            if !rec.model_type.eq_ignore_ascii_case(exp) {
                return Err(SupervisorError::BadRequest(format!(
                    "Model `{model_uid}` is type `{}`, expected `{exp}`",
                    rec.model_type
                )));
            }
        }
        if rec.replicas.is_empty() {
            return Err(SupervisorError::ModelNotFound(model_uid.to_string()));
        }
        let len = rec.replicas.len();
        let start = rec.rr_cursor.fetch_add(1, Ordering::Relaxed) % len;
        let mut last_reason = None;
        for offset in 0..len {
            let candidate = &rec.replicas[(start + offset) % len];
            if candidate.session.is_healthy() {
                return Ok((candidate.session.clone(), rec.metadata.clone()));
            }
            last_reason = candidate.session.invalidation_reason();
        }
        Err(SupervisorError::Runtime(RuntimeError::GenerationInvalidated(
            last_reason.unwrap_or_else(|| "all_replicas_invalidated".to_string()),
        )))
    }

    fn ensure_accepting_launches(&self) -> Result<(), SupervisorError> {
        if self.stopping.load(Ordering::SeqCst) {
            return Err(SupervisorError::ServiceUnavailable("Server is shutting down".into()));
        }
        Ok(())
    }

    /// Signal model downloads before HTTP drains wait_ready requests.
    pub fn begin_shutdown(&self) {
        self.stopping.store(true, Ordering::SeqCst);
        for launch in self.launch_cancels.lock().unwrap().values() {
            launch.cancel.store(true, Ordering::SeqCst);
        }
        for reload in self.reload_tasks.lock().unwrap().values() {
            reload.cancel.store(true, Ordering::SeqCst);
        }
    }

    /// Graceful whole-Job shutdown of all active replicas on server exit.
    pub async fn shutdown_all(&self) {
        self.begin_shutdown();
        let pending: Vec<_> = self.launch_cancels.lock().unwrap().values()
            .map(|launch| launch.finished.clone()).collect();
        let drained = tokio::time::timeout(self.cancel_launch_timeout, async {
            for mut finished in pending {
                let _ = finished.wait_for(Option::is_some).await;
            }
        }).await;
        if drained.is_err() {
            tracing::warn!("Timed out draining model launches during shutdown");
        }
        let uids: Vec<String> = self.models.read().unwrap().keys().cloned().collect();
        for uid in uids {
            let _ = self.terminate_model(&uid).await;
        }
    }
}

fn replica_cuda_devices<'a>(plan: &'a ReplicaGpuPlan, base: &Map<String, Value>) -> Option<&'a str> {
    let option = |key: &str| plan.engine_config.get(key).or_else(|| base.get(key));
    if plan.gpu_indices.is_empty()
        || option("device").and_then(Value::as_str).is_some_and(|s| s.eq_ignore_ascii_case("cpu"))
        || option("n_gpu_layers").and_then(Value::as_i64) == Some(0)
    {
        return None;
    }
    plan.cuda_visible_devices.as_deref().filter(|d| !d.is_empty() && *d != "-1")
}

fn assigned_cuda_devices<'a>(plans: &'a [ReplicaGpuPlan], base: &Map<String, Value>) -> Option<&'a str> {
    plans.iter().find_map(|plan| {
        // A different explicit engine is provisioned separately at spawn.
        if plan.model_engine.as_deref().is_some_and(|name| !is_llama_backend(Some(name.trim()), None)) {
            return None;
        }
        replica_cuda_devices(plan, base)
    })
}

pub(crate) fn is_llama_backend(engine: Option<&str>, format: Option<&str>) -> bool {
    match engine {
        Some(name) if !name.is_empty() => name.eq_ignore_ascii_case("llama.cpp")
            || name.eq_ignore_ascii_case("llama_cpp"),
        _ => format.is_some_and(|f| f.eq_ignore_ascii_case("ggufv2")),
    }
}

fn pick_latest_python_subdir(engine_dir: &Path) -> Option<PathBuf> {
    let entries = std::fs::read_dir(engine_dir).ok()?;
    let mut dirs: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir() && is_selectable_venv(p))
        .collect();
    dirs.sort();
    dirs.pop()
}

pub(crate) fn validate_path_segment(label: &str, value: &str) -> Result<(), SupervisorError> {
    if value.is_empty()
        || value == "."
        || value == ".."
        || value.contains(['/', '\\', ':', '\0'])
    {
        return Err(SupervisorError::BadRequest(format!(
            "Invalid `{label}` path segment: `{value}`"
        )));
    }
    Ok(())
}

fn now_ts() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

pub(super) async fn wait_until_cancelled(flag: &AtomicBool) {
    while !flag.load(Ordering::SeqCst) {
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn llama_gpu_backend_selection_honors_explicit_engine_and_mixed_plans() {
        assert!(is_llama_backend(Some("LLAMA.CPP"), None));
        assert!(is_llama_backend(Some("llama_cpp"), Some("ggufv2")));
        assert!(is_llama_backend(None, Some("ggufv2")));
        assert!(!is_llama_backend(Some("vLLM"), Some("ggufv2")));
        assert!(!is_llama_backend(None, Some("pytorch")));

        let plan = |gpu: bool| ReplicaGpuPlan {
            replica_id: 0,
            replica_model_uid: "demo-rep0".into(),
            replica_uid: Default::default(),
            gpu_indices: if gpu { vec!["0".into()] } else { vec![] },
            cuda_visible_devices: Some(if gpu { "0" } else { "-1" }.into()),
            model_engine: None,
            engine_config: Default::default(),
        };
        assert_eq!(assigned_cuda_devices(&[plan(false)], &Map::new()), None);
        assert_eq!(assigned_cuda_devices(&[plan(false), plan(true)], &Map::new()), Some("0"));
        let mut base = Map::new();
        let mut gpu = plan(true);
        base.insert("n_gpu_layers".into(), json!(0));
        assert_eq!(replica_cuda_devices(&gpu, &base), None);
        gpu.engine_config.insert("n_gpu_layers".into(), json!(-1));
        assert_eq!(replica_cuda_devices(&gpu, &base), Some("0"));
        base.insert("device".into(), json!("CPU"));
        assert_eq!(replica_cuda_devices(&gpu, &base), None);
        gpu.engine_config.insert("device".into(), json!("cuda"));
        gpu.model_engine = Some("vllm".into());
        assert_eq!(assigned_cuda_devices(&[gpu.clone()], &base), None);
        gpu.model_engine = None;
        gpu.engine_config.insert("n_gpu_layers".into(), json!(0));
        assert_eq!(assigned_cuda_devices(&[gpu], &Map::new()), None);
    }

    #[tokio::test]
    async fn shutdown_cancels_launch_and_reload_and_rejects_new_reservations() {
        let tmp = tempfile::tempdir().unwrap();
        let supervisor = ReplicaSupervisor::new(
            AbiBaseConfig::from_env(tmp.path().join("adapter")), IpcRuntimeConfig::default(),
            tmp.path().join("home"), None, tmp.path().join("cache"), tmp.path().join("v4"), None,
        ).with_host_gpus(vec![]);
        let request = LaunchModelRequest::from_json_value(&json!({
            "model_type": "video", "model_name": "fixture", "model_engine": "diffusers"
        })).unwrap();
        let (_, _, _guard, cancel, finished) =
            supervisor.validate_and_reserve_launch(&request).unwrap();
        let reload = Arc::new(AtomicBool::new(false));
        let (_tx, rx) = oneshot::channel();
        supervisor.reload_tasks.lock().unwrap().insert("reload".into(), ReloadTask {
            cancel: reload.clone(), finished: rx,
        });
        drop(finished);
        supervisor.shutdown_all().await;
        assert!(cancel.load(Ordering::SeqCst));
        assert!(reload.load(Ordering::SeqCst));
        let late = LaunchModelRequest::from_json_value(&json!({
            "model_type": "video", "model_name": "late", "model_engine": "diffusers"
        })).unwrap();
        assert!(matches!(supervisor.validate_and_reserve_launch(&late),
            Err(SupervisorError::ServiceUnavailable(_))));
    }

    #[test]
    fn explicit_media_engine_ignores_a_shared_placeholder_environment() {
        let tmp = tempfile::tempdir().unwrap();
        let shared_root = tmp.path().join("shared");
        let writable_root = tmp.path().join("writable");
        let abi_dir = tmp.path().join("abi");
        std::fs::create_dir_all(&abi_dir).unwrap();
        let mut abi = AbiBaseConfig::from_env(tmp.path().join("adapter"))
            .with_abi_base("3.12", vec![abi_dir]);
        abi.virtualenv_root = Some(shared_root.clone());
        let supervisor = ReplicaSupervisor::new(
            abi, IpcRuntimeConfig::default(), tmp.path().join("home"), None,
            tmp.path().join("cache"), writable_root.clone(), None,
        );
        let make_venv = |root: &Path, engine: &str| {
            let path = root.join("fixture").join(engine).join("3.12.5");
            std::fs::create_dir_all(path.join("Scripts")).unwrap();
            std::fs::write(path.join("pyvenv.cfg"), b"version = 3.12.5\n").unwrap();
            std::fs::write(path.join("Scripts/python.exe"), b"").unwrap();
            path
        };
        make_venv(&shared_root, "default");
        let request = LaunchModelRequest::from_json_value(&json!({
            "model_type": "video", "model_name": "fixture", "model_engine": "diffusers"
        })).unwrap();
        assert!(supervisor.try_resolve_existing_model_venv(&request, true).unwrap().is_none());
        let expected = make_venv(&writable_root, "diffusers");
        let resolved = supervisor.try_resolve_existing_model_venv(&request, true).unwrap().unwrap();
        assert_eq!(resolved.venv_root, expected);
    }

    #[test]
    fn resolve_model_venv_rejects_paths_outside_server_roots() {
        let tmp = tempfile::tempdir().unwrap();
        let allowed_writable = tmp.path().join("writable_venvs");
        let allowed_shared = tmp.path().join("shared_venvs");
        let rogue_venv = tmp.path().join("rogue_venv");
        std::fs::create_dir_all(&allowed_writable).unwrap();
        std::fs::create_dir_all(&allowed_shared).unwrap();
        std::fs::create_dir_all(rogue_venv.join("Scripts")).unwrap();
        std::fs::write(rogue_venv.join("pyvenv.cfg"), "version = 3.12.5\n").unwrap();
        std::fs::write(rogue_venv.join("Scripts").join("python.exe"), b"").unwrap();

        let abi = AbiBaseConfig::from_env(tmp.path().join("py"))
            .with_virtualenv_root(&allowed_shared);
        let sup = ReplicaSupervisor::new(
            abi,
            IpcRuntimeConfig::default(),
            tmp.path().join("home"),
            None,
            tmp.path().join("writable_cache").join("v2"),
            allowed_writable,
            None,
        );
        let req = LaunchModelRequest {
            model_uid: Some("test-uid".to_string()),
            model_name: "demo".to_string(),
            model_type: "LLM".to_string(),
            model_engine: Some("llama.cpp".to_string()),
            model_version: None,
            model_format: None,
            model_size_in_billions: None,
            quantization: None,
            replica: None,
            n_gpu: None,
            gpu_idx: None,
            replica_config: None,
            download_hub: None,
            model_path: None,
            virtual_env_dir: Some(rogue_venv.to_string_lossy().into_owned()),
            enable_virtual_env: None,
            adapter_mode: None,
            require_xinference_v420: None,
            max_in_flight: None,
            idle_sleep: None,
            extra_kwargs: serde_json::Map::new(),
        };
        let err = sup.resolve_model_venv(&req).unwrap_err();
        assert!(
            matches!(err, SupervisorError::BadRequest(_)),
            "expected BadRequest for outside venv, got {err:?}"
        );
    }

    #[test]
    fn resolve_model_venv_rejects_traversal_and_symlink_escape_during_autodiscovery() {
        let tmp = tempfile::tempdir().unwrap();
        let allowed_writable = tmp.path().join("writable_venvs");
        let allowed_shared = tmp.path().join("shared_venvs");
        let outside_dir = tmp.path().join("outside_abi_base");
        std::fs::create_dir_all(&allowed_writable).unwrap();
        std::fs::create_dir_all(&allowed_shared).unwrap();
        std::fs::create_dir_all(&outside_dir).unwrap();

        let rogue_venv = tmp.path().join("rogue_target");
        std::fs::create_dir_all(rogue_venv.join("Scripts")).unwrap();
        std::fs::write(rogue_venv.join("pyvenv.cfg"), "version = 3.12.5\n").unwrap();
        std::fs::write(rogue_venv.join("Scripts").join("python.exe"), b"").unwrap();

        // Plant a directory junction inside allowed_shared/evil-model/default/3.12.5 -> rogue_target
        let eng_dir = allowed_shared.join("evil-model").join("default");
        std::fs::create_dir_all(&eng_dir).unwrap();
        let junction_path = eng_dir.join("3.12.5");
        let mk_status = std::process::Command::new("cmd")
            .args([
                "/C",
                "mklink",
                "/J",
                junction_path.to_str().unwrap(),
                rogue_venv.to_str().unwrap(),
            ])
            .status()
            .unwrap();
        assert!(mk_status.success(), "mklink /J failed");

        let abi = AbiBaseConfig::from_env(tmp.path().join("py"))
            .with_virtualenv_root(&allowed_shared)
            .with_abi_base("3.12", vec![outside_dir.clone()]);
        let sup = ReplicaSupervisor::new(
            abi,
            IpcRuntimeConfig::default(),
            tmp.path().join("home"),
            None,
            tmp.path().join("writable_cache").join("v2"),
            allowed_writable,
            None,
        );

        let traversal_req = LaunchModelRequest {
            model_uid: None,
            model_name: "../rogue_target".to_string(),
            model_type: "LLM".to_string(),
            model_engine: Some("default".to_string()),
            model_version: None,
            model_format: None,
            model_size_in_billions: None,
            quantization: None,
            replica: None,
            n_gpu: None,
            gpu_idx: None,
            replica_config: None,
            download_hub: None,
            model_path: None,
            virtual_env_dir: None,
            enable_virtual_env: None,
            adapter_mode: None,
            require_xinference_v420: None,
            max_in_flight: None,
            idle_sleep: None,
            extra_kwargs: serde_json::Map::new(),
        };
        assert!(matches!(
            sup.resolve_model_venv(&traversal_req).unwrap_err(),
            SupervisorError::BadRequest(_)
        ));

        let junction_req = LaunchModelRequest {
            model_name: "evil-model".to_string(),
            ..traversal_req.clone()
        };
        assert!(matches!(
            sup.resolve_model_venv(&junction_req).unwrap_err(),
            SupervisorError::BadRequest(_)
        ));

        // Direct validation check on forged interpreter path outside venv root
        let forged_resolved = ResolvedVenv {
            venv_root: eng_dir.clone(),
            python_executable: rogue_venv.join("Scripts").join("python.exe"),
            python_version: "3.12.5".to_string(),
            python_abi: "3.12".to_string(),
            base_home: None,
            include_system_site_packages: false,
            abi_base_paths: vec![outside_dir],
        };
        assert!(matches!(
            sup.validate_resolved_venv(&forged_resolved).unwrap_err(),
            SupervisorError::BadRequest(_)
        ));
    }

    #[tokio::test]
    async fn launch_model_rejects_client_mock_and_disable_v420_by_default() {
        let tmp = tempfile::tempdir().unwrap();
        let abi = AbiBaseConfig::from_env(tmp.path().join("py"));
        let sup = ReplicaSupervisor::new(
            abi,
            IpcRuntimeConfig::default(),
            tmp.path().join("home"),
            None,
            tmp.path().join("writable_cache").join("v2"),
            tmp.path().join("writable_venvs"),
            None,
        );
        let mock_req = LaunchModelRequest {
            model_uid: Some("bad-mock".to_string()),
            model_name: "demo".to_string(),
            model_type: "LLM".to_string(),
            model_engine: Some("default".to_string()),
            model_version: None,
            model_format: None,
            model_size_in_billions: None,
            quantization: None,
            replica: None,
            n_gpu: None,
            gpu_idx: None,
            replica_config: None,
            download_hub: None,
            model_path: None,
            virtual_env_dir: None,
            enable_virtual_env: None,
            adapter_mode: Some("mock".to_string()),
            require_xinference_v420: None,
            max_in_flight: None,
            idle_sleep: None,
            extra_kwargs: serde_json::Map::new(),
        };
        assert!(matches!(
            sup.launch_model(mock_req.clone()).await.unwrap_err(),
            SupervisorError::BadRequest(_)
        ));

        let bypass_v420_req = LaunchModelRequest {
            adapter_mode: None,
            require_xinference_v420: Some(false),
            ..mock_req
        };
        assert!(matches!(
            sup.launch_model(bypass_v420_req).await.unwrap_err(),
            SupervisorError::BadRequest(_)
        ));
    }
}
