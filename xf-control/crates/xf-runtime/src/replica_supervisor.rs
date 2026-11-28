use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use thiserror::Error;
use xf_config::{AbiBaseConfig, IpcRuntimeConfig};
use xf_process::{JobShutdownSummary, ResolvedVenv};

use crate::dual_channel_session::{ReplicaStartOptions, RuntimeError};
use crate::multiplexed_session::MultiplexedSession;
use crate::resource_reservation::{
    LaunchProgressSnapshot, ModelEventRecord, ResourceCoordinator, ResourceReservationRequest,
};
use crate::sdapi_requests::SdapiRequests;
use crate::venv_provisioner::VenvProvisioner;

#[derive(Debug, Error)]
pub enum SupervisorError {
    #[error("model not found: {0}")]
    ModelNotFound(String),
    #[error("invalid request: {0}")]
    BadRequest(String),
    #[error("conflict: {0}")]
    Conflict(String),
    #[error("launch cancelled: {0}")]
    Cancelled(String),
    #[error("runtime error: {0}")]
    Runtime(#[from] RuntimeError),
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct LaunchModelRequest {
    pub model_uid: Option<String>,
    pub model_name: String,
    pub model_type: String,
    pub model_engine: Option<String>,
    pub model_format: Option<String>,
    pub model_size_in_billions: Option<Value>,
    pub quantization: Option<String>,
    pub replica: Option<usize>,
    pub n_gpu: Option<Value>,
    pub gpu_idx: Option<Value>,
    pub download_hub: Option<String>,
    pub model_path: Option<String>,
    pub virtual_env_dir: Option<String>,
    pub adapter_mode: Option<String>,
    pub require_xinference_v420: Option<bool>,
    #[serde(default)]
    pub max_in_flight: Option<usize>,
    #[serde(default)]
    pub extra_kwargs: serde_json::Map<String, Value>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ReplicaInfoDto {
    pub replica_id: usize,
    pub runtime_id: String,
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
    pub model_format: Option<String>,
    pub quantization: Option<String>,
    pub replica: usize,
    pub status: String,
    pub pids: Vec<u32>,
}

struct ActiveReplica {
    replica_id: usize,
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
    gpu_indices: Vec<String>,
    exclusive_gpu: bool,
    launch_req: LaunchModelRequest,
    metadata: Value,
    replicas: Vec<ActiveReplica>,
    rr_cursor: AtomicUsize,
}

/// Coordinates full single-node model lifecycle: resource reservation & rollback,
/// venv discovery, dual-channel multiplexed sessions, replica scaling, reload, and cancel.
pub struct ReplicaSupervisor {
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
    system_settings: Option<Arc<xf_store::SystemSettingsStore>>,
    generation_counter: AtomicU64,
    coordinator: ResourceCoordinator,
    sdapi_requests: SdapiRequests,
    models: RwLock<HashMap<String, Arc<RwLock<ActiveModelRecord>>>>,
    launch_cancels: Mutex<HashMap<String, Arc<AtomicBool>>>,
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
            abi_config,
            ipc_config,
            xinference_home,
            cache_dir,
            writable_cache_dir,
            writable_virtualenv_dir,
            fallback_python_venv,
            venv_provisioner,
            allow_test_adapter_overrides: false,
            system_settings: None,
            generation_counter: AtomicU64::new(1),
            coordinator: ResourceCoordinator::new(),
            sdapi_requests: SdapiRequests::new(),
            models: RwLock::new(HashMap::new()),
            launch_cancels: Mutex::new(HashMap::new()),
            reload_status: Mutex::new(HashMap::new()),
        }
    }

    pub fn with_system_settings(mut self, settings: Arc<xf_store::SystemSettingsStore>) -> Self {
        self.system_settings = Some(settings);
        self
    }

    pub fn with_test_adapter_overrides(mut self, allow: bool) -> Self {
        self.allow_test_adapter_overrides = allow;
        self
    }

    pub fn with_auto_create_venv(mut self, enabled: bool) -> Self {
        self.venv_provisioner.set_auto_create_venv(enabled);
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

    pub fn coordinator(&self) -> &ResourceCoordinator {
        &self.coordinator
    }

    /// Launch a model replica (or `replica` copies) with atomic UID/GPU reservation and
    /// guaranteed rollback + Job cleanup on any failure or cancellation.
    pub async fn launch_model(&self, req: LaunchModelRequest) -> Result<String, SupervisorError> {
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
        let replica_count = req.replica.unwrap_or(1).max(1);
        let gpu_indices = parse_gpu_indices(req.gpu_idx.as_ref());
        let exclusive_gpu = req
            .extra_kwargs
            .get("exclusive_gpu")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        let guard = self
            .coordinator
            .try_reserve(ResourceReservationRequest {
                model_uid: model_uid.clone(),
                gpu_indices: gpu_indices.clone(),
                exclusive_gpu,
            })
            .map_err(SupervisorError::Conflict)?;

        let cancel_flag = Arc::new(AtomicBool::new(false));
        self.launch_cancels
            .lock()
            .unwrap()
            .insert(model_uid.clone(), cancel_flag.clone());

        let result = self
            .launch_model_inner(&model_uid, &req, replica_count, &gpu_indices, &cancel_flag)
            .await;

        self.launch_cancels.lock().unwrap().remove(&model_uid);

        match result {
            Ok((replicas, metadata)) => {
                let (committed_gpus, committed_excl) = guard.commit();
                let record = ActiveModelRecord {
                    model_uid: model_uid.clone(),
                    model_type: req.model_type.clone(),
                    model_name: req.model_name.clone(),
                    model_engine: req.model_engine.clone(),
                    model_format: req.model_format.clone(),
                    quantization: req.quantization.clone(),
                    gpu_indices: committed_gpus,
                    exclusive_gpu: committed_excl,
                    launch_req: req,
                    metadata,
                    replicas,
                    rr_cursor: AtomicUsize::new(0),
                };
                self.models
                    .write()
                    .unwrap()
                    .insert(model_uid.clone(), Arc::new(RwLock::new(record)));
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
                Ok(model_uid)
            }
            Err(err) => {
                // `guard` drops here -> automatically rolls back UID and GPU reservations!
                self.coordinator.record_event(
                    &model_uid,
                    "ERROR",
                    format!("Launch failed for {model_uid}: {err}"),
                );
                Err(err)
            }
        }
    }

    async fn launch_model_inner(
        &self,
        model_uid: &str,
        req: &LaunchModelRequest,
        replica_count: usize,
        gpu_indices: &[String],
        cancel_flag: &Arc<AtomicBool>,
    ) -> Result<(Vec<ActiveReplica>, Value), SupervisorError> {
        let (adapter_mode, require_v420) = if self.allow_test_adapter_overrides {
            let mode = req
                .adapter_mode
                .clone()
                .unwrap_or_else(|| "model".to_string());
            let require = req
                .require_xinference_v420
                .unwrap_or_else(|| mode != "mock");
            (mode, require)
        } else {
            if req.adapter_mode.is_some() || req.require_xinference_v420 == Some(false) {
                return Err(SupervisorError::BadRequest(
                    "Client-supplied `adapter_mode` and disabling `require_xinference_v420` are forbidden."
                        .to_string(),
                ));
            }
            ("model".to_string(), true)
        };
        let resolved_venv = self
            .resolve_or_provision_model_venv(model_uid, req, &adapter_mode, cancel_flag)
            .await?;

        let mut replicas: Vec<ActiveReplica> = Vec::with_capacity(replica_count);
        let mut last_meta = json!({});

        for idx in 0..replica_count {
            if cancel_flag.load(Ordering::SeqCst) {
                for r in replicas {
                    let _ = r.session.shutdown().await;
                }
                return Err(SupervisorError::Cancelled(model_uid.to_string()));
            }
            let frac = (idx as f64 + 0.2) / (replica_count as f64);
            self.coordinator.update_progress(
                model_uid,
                frac,
                "LAUNCHING",
                &format!("Spawning replica {idx}"),
            );

            let cuda_dev = if gpu_indices.is_empty() {
                None
            } else {
                Some(gpu_indices.join(","))
            };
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
            let session = MultiplexedSession::start_with_settings(
                ReplicaStartOptions {
                    runtime_id: format!("{model_uid}-r{idx}"),
                    generation: self.next_generation(),
                    venv: resolved_venv.clone(),
                    abi_config: abi_for_session,
                    xinference_home: self.xinference_home.clone(),
                    cuda_visible_devices: cuda_dev,
                    adapter_mode: adapter_mode.clone(),
                    require_xinference_v420: require_v420,
                    ipc,
                },
                current_settings.as_ref(),
            )
            .await;

            let session = match session {
                Ok(s) => s,
                Err(e) => {
                    for r in replicas {
                        let _ = r.session.shutdown().await;
                    }
                    return Err(SupervisorError::Runtime(e));
                }
            };

            if cancel_flag.load(Ordering::SeqCst) {
                let _ = session.shutdown().await;
                for r in replicas {
                    let _ = r.session.shutdown().await;
                }
                return Err(SupervisorError::Cancelled(model_uid.to_string()));
            }

            if adapter_mode != "mock" {
                self.coordinator.update_progress(
                    model_uid,
                    (idx as f64 + 0.5) / (replica_count as f64),
                    "LOADING",
                    &format!("Loading model weights in replica {idx}"),
                );
                let load_params = self.build_load_model_params(model_uid, req);
                let load_res = session
                    .invoke_unary("load_model", load_params, Duration::from_secs(300))
                    .await;
                match load_res {
                    Ok(meta) => {
                        last_meta = meta;
                    }
                    Err(e) => {
                        let _ = session.shutdown().await;
                        for r in replicas {
                            let _ = r.session.shutdown().await;
                        }
                        return Err(SupervisorError::Runtime(e));
                    }
                }
            } else {
                last_meta = json!({
                    "model_uid": model_uid,
                    "model_type": req.model_type,
                    "model_name": req.model_name,
                    "model_engine": req.model_engine,
                    "model_format": req.model_format,
                    "quantization": req.quantization,
                    "adapter_mode": "mock",
                });
            }

            replicas.push(ActiveReplica {
                replica_id: idx,
                session,
                created_at: now_ts(),
            });
        }

        let mut desc = json!({
            "model_type": req.model_type,
            "model_name": req.model_name,
            "model_engine": req.model_engine,
            "model_format": req.model_format,
            "model_size_in_billions": req.model_size_in_billions,
            "quantization": req.quantization,
            "replica": replica_count,
            "address": "127.0.0.1",
            "accelerators": gpu_indices,
        });
        if let (Some(obj), Some(meta_obj)) = (desc.as_object_mut(), last_meta.as_object()) {
            for (k, v) in meta_obj {
                obj.entry(k.clone()).or_insert_with(|| v.clone());
            }
        }
        Ok((replicas, desc))
    }

    fn build_load_model_params(&self, model_uid: &str, req: &LaunchModelRequest) -> Value {
        let mut kwargs = req.extra_kwargs.clone();
        if let Some(ref n_gpu) = req.n_gpu {
            kwargs
                .entry("n_gpu".to_string())
                .or_insert_with(|| n_gpu.clone());
        }
        // Preserve `req.model_path` verbatim (`None` for builtin cached models so v4.2.0
        // builtin cache trust rules apply via `XINFERENCE_CACHE_DIR` without relaxing
        // explicit `model_path` security checks such as CosyVoice2's `XINFERENCE_TRUST_REMOTE_CODE`).
        json!({
            "model_uid": model_uid,
            "model_type": req.model_type,
            "model_name": req.model_name,
            "model_engine": req.model_engine,
            "model_format": req.model_format,
            "model_size_in_billions": req.model_size_in_billions,
            "quantization": req.quantization,
            "download_hub": req.download_hub,
            "model_path": req.model_path,
            "kwargs": Value::Object(kwargs),
        })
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
            return Err(SupervisorError::BadRequest(format!(
                "Resolved venv `{}` is outside server-allowed virtualenv roots",
                resolved.venv_root.display()
            )));
        }
        let venv_canon = std::fs::canonicalize(&resolved.venv_root).map_err(|e| {
            SupervisorError::BadRequest(format!(
                "Failed to canonicalize venv root `{}`: {e}",
                resolved.venv_root.display()
            ))
        })?;
        let py_canon = std::fs::canonicalize(&resolved.python_executable).map_err(|e| {
            SupervisorError::BadRequest(format!(
                "Failed to canonicalize python executable `{}`: {e}",
                resolved.python_executable.display()
            ))
        })?;
        if !py_canon.starts_with(&venv_canon) || !py_canon.is_file() {
            return Err(SupervisorError::BadRequest(format!(
                "Python executable `{}` escapes venv ownership root `{}`",
                py_canon.display(),
                venv_canon.display()
            )));
        }
        Ok(())
    }

    fn try_resolve_existing_model_venv(
        &self,
        req: &LaunchModelRequest,
    ) -> Result<Option<ResolvedVenv>, SupervisorError> {
        validate_path_segment("model_name", &req.model_name)?;
        if let Some(ref eng) = req.model_engine {
            if !eng.trim().is_empty() {
                validate_path_segment("model_engine", eng)?;
            }
        }

        if let Some(ref explicit) = req.virtual_env_dir {
            let explicit_path = Path::new(explicit);
            let resolved = ResolvedVenv::resolve(explicit_path, &self.abi_config, true)
                .map_err(|e| SupervisorError::BadRequest(e.to_string()))?;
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
                let eng_dir = model_dir.join(eng);
                if let Some(venv_path) = pick_latest_python_subdir(&eng_dir) {
                    if let Ok(v) = ResolvedVenv::resolve(&venv_path, &self.abi_config, true) {
                        self.validate_resolved_venv(&v)?;
                        return Ok(Some(v));
                    }
                }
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
        if let Some(resolved) = self.try_resolve_existing_model_venv(req)? {
            return Ok(resolved);
        }

        if let Some(ref fallback) = self.fallback_python_venv {
            let resolved = ResolvedVenv::resolve(fallback, &self.abi_config, true)
                .map_err(|e| SupervisorError::BadRequest(e.to_string()))?;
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
        req: &LaunchModelRequest,
        adapter_mode: &str,
        cancel_flag: &Arc<AtomicBool>,
    ) -> Result<ResolvedVenv, SupervisorError> {
        if let Some(resolved) = self.try_resolve_existing_model_venv(req)? {
            return Ok(resolved);
        }

        if self.venv_provisioner.auto_create_enabled() && adapter_mode != "mock" {
            self.coordinator.update_progress(
                model_uid,
                0.05,
                "LAUNCHING",
                "Provisioning isolated Python v4 virtualenv on first launch",
            );
            let provisioned = self
                .venv_provisioner
                .provision_model_venv(
                    req,
                    &self.xinference_home,
                    &self.writable_cache_dir,
                    cancel_flag,
                )
                .await?;
            self.validate_resolved_venv(&provisioned)?;
            return Ok(provisioned);
        }

        if let Some(ref fallback) = self.fallback_python_venv {
            let resolved = ResolvedVenv::resolve(fallback, &self.abi_config, true)
                .map_err(|e| SupervisorError::BadRequest(e.to_string()))?;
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
        let entry = self.models.write().unwrap().remove(model_uid);
        let Some(rec_arc) = entry else {
            return Err(SupervisorError::ModelNotFound(model_uid.to_string()));
        };

        let (sessions, gpu_indices, exclusive_gpu) = {
            let mut rec = rec_arc.write().unwrap();
            let sessions: Vec<Arc<MultiplexedSession>> =
                rec.replicas.drain(..).map(|r| r.session).collect();
            (sessions, rec.gpu_indices.clone(), rec.exclusive_gpu)
        };

        let mut last_summary = JobShutdownSummary {
            forced_terminate: false,
            active_processes_after: 0,
            wait_elapsed_ms: 0.0,
        };
        let mut first_err: Option<RuntimeError> = None;

        for sess in sessions {
            let _ = sess
                .invoke_unary("unload_model", json!({}), Duration::from_secs(5))
                .await;
            match sess.shutdown().await {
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

        self.coordinator
            .release_committed(model_uid, &gpu_indices, exclusive_gpu);
        self.coordinator
            .record_event(model_uid, "INFO", format!("Terminated model {model_uid}"));

        if let Some(err) = first_err {
            return Err(SupervisorError::Runtime(err));
        }
        Ok(last_summary)
    }

    pub fn cancel_launch(&self, model_uid: &str) -> Result<(), SupervisorError> {
        if let Some(flag) = self.launch_cancels.lock().unwrap().get(model_uid) {
            flag.store(true, Ordering::SeqCst);
            self.coordinator.update_progress(
                model_uid,
                0.0,
                "CANCELLING",
                "Cancel requested by client",
            );
            Ok(())
        } else {
            Err(SupervisorError::ModelNotFound(format!(
                "No in-progress launch for `{model_uid}`"
            )))
        }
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

    pub fn describe_model(&self, model_uid: &str) -> Result<Value, SupervisorError> {
        let guard = self.models.read().unwrap();
        let rec_arc = guard
            .get(model_uid)
            .ok_or_else(|| SupervisorError::ModelNotFound(model_uid.to_string()))?;
        let desc = rec_arc.read().unwrap().metadata.clone();
        Ok(desc)
    }

    pub fn list_instances(&self) -> Vec<ModelInstanceDto> {
        let guard = self.models.read().unwrap();
        guard
            .values()
            .map(|rec_arc| {
                let rec = rec_arc.read().unwrap();
                ModelInstanceDto {
                    model_uid: rec.model_uid.clone(),
                    model_name: rec.model_name.clone(),
                    model_type: rec.model_type.clone(),
                    model_engine: rec.model_engine.clone(),
                    model_format: rec.model_format.clone(),
                    quantization: rec.quantization.clone(),
                    replica: rec.replicas.len(),
                    status: "READY".to_string(),
                    pids: rec.replicas.iter().map(|r| r.session.child_pid()).collect(),
                }
            })
            .collect()
    }

    pub fn get_progress(&self, model_uid: &str) -> Result<LaunchProgressSnapshot, SupervisorError> {
        self.coordinator
            .get_progress(model_uid)
            .ok_or_else(|| SupervisorError::ModelNotFound(model_uid.to_string()))
    }

    pub fn get_sdapi_progress(&self, request_id: &str) -> Option<f64> {
        self.sdapi_requests.progress(request_id)
    }

    pub async fn invoke_sdapi_generation(
        &self,
        model_uid: &str,
        request_id: Option<&str>,
        method: &str,
        params: Value,
        wait: Duration,
    ) -> Result<Value, SupervisorError> {
        let (session, _) = self.pick_session(model_uid, Some("image"))?;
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
                runtime_id: r.session.runtime_id().to_string(),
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

    pub async fn reload_model(&self, model_uid: &str) -> Result<Value, SupervisorError> {
        let req = {
            let guard = self.models.read().unwrap();
            let rec_arc = guard
                .get(model_uid)
                .ok_or_else(|| SupervisorError::ModelNotFound(model_uid.to_string()))?;
            let r = rec_arc.read().unwrap().launch_req.clone();
            r
        };
        self.reload_status.lock().unwrap().insert(
            model_uid.to_string(),
            json!({ "status": "reloading", "model_uid": model_uid }),
        );
        self.terminate_model(model_uid).await?;
        let mut reload_req = req;
        reload_req.model_uid = Some(model_uid.to_string());
        match self.launch_model(reload_req).await {
            Ok(_) => {
                let st = json!({ "status": "completed", "model_uid": model_uid });
                self.reload_status
                    .lock()
                    .unwrap()
                    .insert(model_uid.to_string(), st.clone());
                Ok(st)
            }
            Err(e) => {
                let st = json!({ "status": "failed", "model_uid": model_uid, "error": e.to_string() });
                self.reload_status
                    .lock()
                    .unwrap()
                    .insert(model_uid.to_string(), st);
                Err(e)
            }
        }
    }

    pub fn get_reload_status(&self, model_uid: &str) -> Value {
        self.reload_status
            .lock()
            .unwrap()
            .get(model_uid)
            .cloned()
            .unwrap_or_else(|| json!({ "status": "idle", "model_uid": model_uid }))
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

    /// Graceful whole-Job shutdown of all active replicas on server exit.
    pub async fn shutdown_all(&self) {
        let uids: Vec<String> = self.models.read().unwrap().keys().cloned().collect();
        for uid in uids {
            let _ = self.terminate_model(&uid).await;
        }
    }
}

fn pick_latest_python_subdir(engine_dir: &Path) -> Option<PathBuf> {
    let entries = std::fs::read_dir(engine_dir).ok()?;
    let mut dirs: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir() && p.join("pyvenv.cfg").is_file())
        .collect();
    dirs.sort();
    dirs.pop()
}

fn parse_gpu_indices(gpu_idx: Option<&Value>) -> Vec<String> {
    match gpu_idx {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Number(n)) => vec![n.to_string()],
        Some(Value::String(s)) => s
            .split(',')
            .map(str::trim)
            .filter(|v| !v.is_empty())
            .map(String::from)
            .collect(),
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|v| match v {
                Value::Number(n) => Some(n.to_string()),
                Value::String(s) if !s.trim().is_empty() => Some(s.trim().to_string()),
                _ => None,
            })
            .collect(),
        _ => Vec::new(),
    }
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

#[cfg(test)]
mod tests {
    use super::*;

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
            model_format: None,
            model_size_in_billions: None,
            quantization: None,
            replica: None,
            n_gpu: None,
            gpu_idx: None,
            download_hub: None,
            model_path: None,
            virtual_env_dir: Some(rogue_venv.to_string_lossy().into_owned()),
            adapter_mode: None,
            require_xinference_v420: None,
            max_in_flight: None,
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
            model_format: None,
            model_size_in_billions: None,
            quantization: None,
            replica: None,
            n_gpu: None,
            gpu_idx: None,
            download_hub: None,
            model_path: None,
            virtual_env_dir: None,
            adapter_mode: None,
            require_xinference_v420: None,
            max_in_flight: None,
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
            model_format: None,
            model_size_in_billions: None,
            quantization: None,
            replica: None,
            n_gpu: None,
            gpu_idx: None,
            download_hub: None,
            model_path: None,
            virtual_env_dir: None,
            adapter_mode: Some("mock".to_string()),
            require_xinference_v420: None,
            max_in_flight: None,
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
