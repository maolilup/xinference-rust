use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use thiserror::Error;
use tokio::sync::oneshot;
use xf_config::AbiBaseConfig;
use xf_process::{JobBoundChild, RawProcessSpawn, ResolvedVenv};
use xf_store::{
    DownloadTaskError, DownloadTaskPatch, DownloadTaskRecord, DownloadTaskStore,
    ACTIVE_DOWNLOAD_STATUSES, RESUMABLE_DOWNLOAD_STATUSES,
};

use crate::worker_progress::{log_download_status, DownloadProgressLog, WORKER_PROGRESS_LOG_TARGET};

#[derive(Debug, Error)]
pub enum DownloadManagerError {
    #[error("store error: {0}")]
    Store(#[from] DownloadTaskError),
    #[error("bad request: {0}")]
    BadRequest(String),
    #[error("conflict: {0}")]
    Conflict(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("{detail}")]
    CacheFailed { status: u16, detail: String },
}

type Completion = Result<Value, DownloadManagerError>;
type CompletionSender = oneshot::Sender<Completion>;
type CompletionWaiters = Arc<Mutex<HashMap<String, CompletionSender>>>;

/// Strictly server-owned configuration for the ephemeral `xf_adapter.download_worker`
/// Python subprocess. None of these fields are ever read from HTTP client payloads.
#[derive(Debug, Clone, Default)]
pub struct DownloadWorkerConfig {
    pub python_venv: Option<ResolvedVenv>,
    pub abi_config: Option<AbiBaseConfig>,
    pub xinference_home: Option<PathBuf>,
    /// Optional server-trusted local mirror root (used for air-gapped / offline test drills).
    pub local_mirror_dir: Option<PathBuf>,
    pub mirror_chunk_bytes: Option<usize>,
    pub mirror_chunk_delay_ms: Option<u64>,
    /// Server-side deterministic hold windows used solely by crash-recovery test harnesses.
    pub resuming_hold_ms: u64,
    pub pausing_hold_ms: u64,
}

impl DownloadWorkerConfig {
    /// Build a server-owned worker configuration from runtime paths without exposing `xf-process`
    /// directly to the HTTP server layer.
    pub fn from_server_paths(
        fallback_venv_root: Option<&Path>,
        abi_config: AbiBaseConfig,
        xinference_home: PathBuf,
        local_mirror_dir: Option<PathBuf>,
    ) -> Self {
        let python_venv = fallback_venv_root
            .and_then(|root| ResolvedVenv::resolve(root, &abi_config, false).ok());
        Self {
            python_venv,
            abi_config: Some(abi_config),
            xinference_home: Some(xinference_home),
            local_mirror_dir,
            mirror_chunk_bytes: std::env::var("XF_DOWNLOAD_CHUNK_BYTES")
                .ok()
                .and_then(|s| s.parse().ok()),
            mirror_chunk_delay_ms: std::env::var("XF_DOWNLOAD_CHUNK_DELAY_MS")
                .ok()
                .and_then(|s| s.parse().ok()),
            resuming_hold_ms: std::env::var("XF_DOWNLOAD_RESUMING_HOLD_MS")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(0),
            pausing_hold_ms: std::env::var("XF_DOWNLOAD_PAUSING_HOLD_MS")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(0),
        }
    }
}

struct ActiveWorker {
    token: u64,
    cancel_requested: Arc<AtomicBool>,
    pause_requested: Arc<AtomicBool>,
    child: Arc<Mutex<Option<JobBoundChild>>>,
    child_pid: Arc<Mutex<Option<u32>>>,
}

struct DrainingWorker {
    op_id: u64,
    child: Arc<Mutex<Option<JobBoundChild>>>,
    done: Arc<(Mutex<bool>, Condvar)>,
}

struct DrainingGuard {
    draining: Arc<Mutex<HashMap<String, DrainingWorker>>>,
    cache_uid: String,
    op_id: u64,
    done: Arc<(Mutex<bool>, Condvar)>,
}

impl Drop for DrainingGuard {
    fn drop(&mut self) {
        {
            let mut draining = self.draining.lock().unwrap();
            if draining.get(&self.cache_uid).map(|d| d.op_id) == Some(self.op_id) {
                draining.remove(&self.cache_uid);
            }
        }
        let (finished, cvar) = &*self.done;
        *finished.lock().unwrap() = true;
        cvar.notify_all();
    }
}

/// Rust-owned 9-state download coordinator (`pending`, `resuming`, `downloading`, `pausing`,
/// `paused`, `interrupted`, `failed`, `completed`, `cancelled`) backed by `download_tasks.db`
/// with server-owned Job-bound ephemeral `python -S -B -u -m xf_adapter.download_worker`
/// subprocesses and lock files inside the instance writable cache dir.
pub struct DownloadManager {
    store: Arc<DownloadTaskStore>,
    db_path: PathBuf,
    cache_root: PathBuf,
    worker_address: String,
    worker_config: DownloadWorkerConfig,
    system_settings: Option<Arc<xf_store::SystemSettingsStore>>,
    /// Serializes per-task state transitions + `active` reservation + terminal worker commits atomically.
    transition_lock: Arc<Mutex<()>>,
    stopping: AtomicBool,
    next_worker_token: AtomicU64,
    /// Monotonic operation epoch per `cache_uid` so stale in-flight pause/cancel completions
    /// can never overwrite a newer concurrent state transition (e.g., `cancel` beating `pausing`).
    next_op_id: AtomicU64,
    task_op_id: Arc<Mutex<HashMap<String, u64>>>,
    /// Tracks tasks whose subprocess is currently being terminated outside `transition_lock`.
    draining: Arc<Mutex<HashMap<String, DrainingWorker>>>,
    active: Arc<Mutex<HashMap<String, ActiveWorker>>>,
    /// Entries are inserted and taken under `transition_lock` by the operation that owns the task.
    completion_waiters: CompletionWaiters,
}

impl DownloadManager {
    /// Open `download_tasks.db` and immediately execute `v4.2.0`-compatible startup crash
    /// recovery (`pending`/`resuming`/`downloading`/`pausing` -> `interrupted`).
    pub fn open(
        db_path: impl AsRef<Path>,
        cache_root: impl AsRef<Path>,
        worker_address: impl Into<String>,
    ) -> Result<Self, DownloadManagerError> {
        let db_path_buf = db_path.as_ref().to_path_buf();
        let store = Arc::new(DownloadTaskStore::open(&db_path_buf)?);
        let recovered = store.mark_active_interrupted()?;
        if recovered > 0 {
            tracing::info!(
                "DownloadManager startup recovery transitioned {recovered} active download(s) to interrupted"
            );
        }
        Ok(Self {
            store,
            db_path: db_path_buf,
            cache_root: cache_root.as_ref().to_path_buf(),
            worker_address: worker_address.into(),
            worker_config: DownloadWorkerConfig::default(),
            system_settings: None,
            transition_lock: Arc::new(Mutex::new(())),
            stopping: AtomicBool::new(false),
            next_worker_token: AtomicU64::new(1),
            next_op_id: AtomicU64::new(1),
            task_op_id: Arc::new(Mutex::new(HashMap::new())),
            draining: Arc::new(Mutex::new(HashMap::new())),
            active: Arc::new(Mutex::new(HashMap::new())),
            completion_waiters: Arc::new(Mutex::new(HashMap::new())),
        })
    }

    pub fn with_worker_config(mut self, cfg: DownloadWorkerConfig) -> Self {
        self.worker_config = cfg;
        self
    }

    pub fn with_system_settings(mut self, settings: Arc<xf_store::SystemSettingsStore>) -> Self {
        self.system_settings = Some(settings);
        self
    }

    pub fn store(&self) -> &Arc<DownloadTaskStore> {
        &self.store
    }

    pub fn db_path(&self) -> &Path {
        &self.db_path
    }

    pub fn cache_root(&self) -> &Path {
        &self.cache_root
    }

    pub fn active_worker_pid(&self, cache_uid: &str) -> Option<u32> {
        let guard = self.active.lock().unwrap();
        guard
            .get(cache_uid)
            .and_then(|w| *w.child_pid.lock().unwrap())
    }

    pub fn shutdown_all(&self) {
        let (workers, draining): (Vec<_>, Vec<_>) = {
            let _guard = self.transition_lock.lock().unwrap();
            self.stopping.store(true, Ordering::SeqCst);
            let workers: Vec<_> = self.active.lock().unwrap().drain().collect();
            for (_, worker) in &workers {
                worker.cancel_requested.store(true, Ordering::SeqCst);
            }
            let draining: Vec<_> = self
                .draining
                .lock()
                .unwrap()
                .values()
                .map(|entry| (entry.child.clone(), entry.done.clone()))
                .collect();
            // Include cache callers whose worker is already draining for pause.
            for (_, waiter) in self.completion_waiters.lock().unwrap().drain() {
                let _ = waiter.send(Err(cache_cancelled()));
            }
            (workers, draining)
        };
        for (uid, worker) in workers {
            if let Some(child) = worker.child.lock().unwrap().take() {
                let _ = child.shutdown_and_wait_job_empty(100, 3_000);
            }
            let _ = std::fs::remove_file(self.lock_file_for(&uid));
            let _ = std::fs::remove_file(self.task_file_for(&uid));
            let _ = std::fs::remove_file(self.task_file_for(&uid).with_extension("result.json"));
        }
        for (child_slot, done) in draining {
            if let Some(child) = child_slot.lock().unwrap().take() {
                let _ = child.shutdown_and_wait_job_empty(100, 3_000);
            }
            let (finished, cvar) = &*done;
            let guard = finished.lock().unwrap();
            let _ = cvar.wait_timeout_while(guard, Duration::from_millis(3_500), |flag| !*flag);
        }
    }

    fn ensure_accepting(&self) -> Result<(), DownloadManagerError> {
        if self.stopping.load(Ordering::SeqCst) {
            return Err(DownloadManagerError::CacheFailed {
                status: 503,
                detail: "Download manager is shutting down".into(),
            });
        }
        Ok(())
    }

    fn lock_dir(&self) -> PathBuf {
        self.cache_root.join(".download-locks")
    }

    fn task_file_key(cache_uid: &str) -> String {
        format!(
            "xf-download-{}",
            hex::encode(Sha256::digest(cache_uid.as_bytes()))
        )
    }

    fn lock_file_for(&self, cache_uid: &str) -> PathBuf {
        self.lock_dir()
            .join(format!("{}.lock", Self::task_file_key(cache_uid)))
    }

    fn task_file_for(&self, cache_uid: &str) -> PathBuf {
        self.lock_dir()
            .join(format!("{}.task.json", Self::task_file_key(cache_uid)))
    }

    fn partial_dir_for(&self, model_version: &str) -> PathBuf {
        self.cache_root.join(model_version)
    }

    /// Start a new cache-only download task (`pending` -> `downloading` -> `completed` / `paused` / `failed`).
    /// Only sanitized model metadata is stored; process execution parameters come strictly from
    /// server-owned `DownloadWorkerConfig`.
    pub fn start_download(
        &self,
        cache_uid: String,
        model_name: String,
        model_type: String,
        model_engine: Option<String>,
        model_version: String,
        payload: Value,
    ) -> Result<DownloadTaskRecord, DownloadManagerError> {
        self.start_download_inner(
            cache_uid,
            model_name,
            model_type,
            model_engine,
            model_version,
            payload,
            None,
        )
    }

    /// Await the result of this specific operation while progress and control requests proceed.
    pub async fn cache_model(
        &self,
        cache_uid: String,
        model_name: String,
        model_type: String,
        model_engine: Option<String>,
        model_version: String,
        payload: Value,
    ) -> Completion {
        let (sender, receiver) = oneshot::channel();
        self.start_download_inner(
            cache_uid,
            model_name,
            model_type,
            model_engine,
            model_version,
            payload,
            Some(sender),
        )?;
        receiver.await.unwrap_or_else(|_| {
            Err(DownloadManagerError::CacheFailed {
                status: 503,
                detail: "Download worker stopped before returning a result".to_string(),
            })
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn start_download_inner(
        &self,
        cache_uid: String,
        model_name: String,
        model_type: String,
        model_engine: Option<String>,
        model_version: String,
        payload: Value,
        waiter: Option<CompletionSender>,
    ) -> Result<DownloadTaskRecord, DownloadManagerError> {
        if model_name.trim().is_empty() {
            return Err(DownloadManagerError::BadRequest(
                "model_name is required".to_string(),
            ));
        }
        if model_version.is_empty()
            || model_version.contains("..")
            || model_version.contains('/')
            || model_version.contains('\\')
            || model_version.contains(':')
            || model_version == "."
        {
            return Err(DownloadManagerError::BadRequest(
                "Invalid model_version".to_string(),
            ));
        }

        // Atomic check + reservation + SQLite upsert + worker launch under `transition_lock`.
        let _guard = self.transition_lock.lock().unwrap();
        self.ensure_accepting()?;
        if self.active.lock().unwrap().contains_key(&cache_uid)
            || self.draining.lock().unwrap().contains_key(&cache_uid)
        {
            return Err(DownloadManagerError::Conflict(format!(
                "Download `{cache_uid}` is already active"
            )));
        }
        if let Some(existing) = self.store.get(&cache_uid)? {
            if ACTIVE_DOWNLOAD_STATUSES.contains(&existing.status.as_str()) {
                return Err(DownloadManagerError::Conflict(format!(
                    "Download `{cache_uid}` is already active (status={})",
                    existing.status
                )));
            }
        }
        let op_id = self.next_op_id.fetch_add(1, Ordering::SeqCst);
        self.task_op_id
            .lock()
            .unwrap()
            .insert(cache_uid.clone(), op_id);
        let now = now_ts();
        let rec = DownloadTaskRecord {
            cache_uid: cache_uid.clone(),
            model_name,
            model_type,
            model_engine,
            model_version: Some(model_version),
            worker_address: Some(self.worker_address.clone()),
            status: "pending".to_string(),
            progress: 0.0,
            payload,
            download_files: json!([]),
            error: None,
            created_at: now,
            updated_at: now,
        };
        self.store.upsert(&rec)?;
        log_download_status(&cache_uid, "pending");
        self.spawn_or_record_error(rec.clone(), false, waiter)?;
        Ok(self.store.get(&cache_uid)?.unwrap_or(rec))
    }

    /// Transition an active download (`pending`/`resuming`/`downloading`) -> `pausing` -> `paused`.
    /// Re-verifies operation ownership and persisted `pausing` status after releasing the lock so
    /// a concurrent `cancel_download` can never be overwritten back to `paused`.
    pub fn pause_download(
        &self,
        cache_uid: &str,
    ) -> Result<DownloadTaskRecord, DownloadManagerError> {
        let (existing, maybe_worker, my_op_id, draining_guard) = {
            let _guard = self.transition_lock.lock().unwrap();
            let existing = self.store.get(cache_uid)?.ok_or_else(|| {
                DownloadManagerError::Conflict(format!("Download task `{cache_uid}` not found"))
            })?;
            if existing.status == "pausing" || self.draining.lock().unwrap().contains_key(cache_uid)
            {
                return Err(DownloadManagerError::Conflict(format!(
                    "Download `{cache_uid}` is already transitioning (`{}`)",
                    existing.status
                )));
            }
            if !ACTIVE_DOWNLOAD_STATUSES.contains(&existing.status.as_str()) {
                return Err(DownloadManagerError::Conflict(format!(
                    "Download `{cache_uid}` is in status `{}` and cannot be paused",
                    existing.status
                )));
            }
            self.store.update(
                cache_uid,
                DownloadTaskPatch {
                    status: Some("pausing".to_string()),
                    ..Default::default()
                },
            )?;
            let my_op_id = self.next_op_id.fetch_add(1, Ordering::SeqCst);
            self.task_op_id
                .lock()
                .unwrap()
                .insert(cache_uid.to_string(), my_op_id);
            let worker = self.active.lock().unwrap().remove(cache_uid);
            if let Some(ref w) = worker {
                w.pause_requested.store(true, Ordering::SeqCst);
            }
            let child_slot = worker
                .as_ref()
                .map(|w| w.child.clone())
                .unwrap_or_else(|| Arc::new(Mutex::new(None)));
            let done = Arc::new((Mutex::new(false), Condvar::new()));
            self.draining.lock().unwrap().insert(
                cache_uid.to_string(),
                DrainingWorker {
                    op_id: my_op_id,
                    child: child_slot,
                    done: done.clone(),
                },
            );
            let guard = DrainingGuard {
                draining: self.draining.clone(),
                cache_uid: cache_uid.to_string(),
                op_id: my_op_id,
                done,
            };
            (existing, worker, my_op_id, guard)
        };

        if self.worker_config.pausing_hold_ms > 0 {
            let deadline = Instant::now() + Duration::from_millis(self.worker_config.pausing_hold_ms);
            while !self.stopping.load(Ordering::SeqCst)
                && self.task_op_id.lock().unwrap().get(cache_uid).copied() == Some(my_op_id)
            {
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    break;
                }
                std::thread::sleep(remaining.min(Duration::from_millis(25)));
            }
        }

        if let Some(worker) = maybe_worker {
            worker.pause_requested.store(true, Ordering::SeqCst);
            if let Some(child) = worker.child.lock().unwrap().take() {
                let _ = child.shutdown_and_wait_job_empty(100, 3_000);
            }
        }

        let _guard = self.transition_lock.lock().unwrap();
        {
            let mut draining = self.draining.lock().unwrap();
            if draining.get(cache_uid).map(|d| d.op_id) == Some(my_op_id) {
                draining.remove(cache_uid);
            }
        }
        let still_owner = self.task_op_id.lock().unwrap().get(cache_uid).copied() == Some(my_op_id);
        let current = self.store.get(cache_uid)?;
        let current_status = current
            .as_ref()
            .map(|r| r.status.as_str())
            .unwrap_or("deleted");
        if !still_owner || current_status != "pausing" {
            return Err(DownloadManagerError::Conflict(format!(
                "Download `{cache_uid}` changed to `{current_status}` while pausing"
            )));
        }

        let _ = std::fs::remove_file(self.lock_file_for(cache_uid));
        let _ = std::fs::remove_file(self.task_file_for(cache_uid));
        let result = self.store.update(
            cache_uid,
            DownloadTaskPatch {
                status: Some("paused".to_string()),
                ..Default::default()
            },
        );
        if matches!(result, Ok(true)) {
            log_download_status(cache_uid, "paused");
        }
        notify_completion(
            &self.completion_waiters,
            cache_uid,
            Err(result.as_ref().err().map_or_else(cache_cancelled, |err| {
                DownloadManagerError::CacheFailed {
                    status: 500,
                    detail: err.to_string(),
                }
            })),
        );
        result?;
        let final_rec = self.store.get(cache_uid)?.unwrap_or(existing);
        drop(draining_guard);
        Ok(final_rec)
    }

    /// Transition a resumable download (`paused`/`interrupted`/`failed`) -> `resuming` -> `downloading`.
    pub fn resume_download(
        &self,
        cache_uid: &str,
    ) -> Result<DownloadTaskRecord, DownloadManagerError> {
        let _guard = self.transition_lock.lock().unwrap();
        self.ensure_accepting()?;
        if self.draining.lock().unwrap().contains_key(cache_uid) {
            return Err(DownloadManagerError::Conflict(format!(
                "Download `{cache_uid}` is still terminating"
            )));
        }
        let existing = self.store.get(cache_uid)?.ok_or_else(|| {
            DownloadManagerError::Conflict(format!("Download task `{cache_uid}` not found"))
        })?;
        if !RESUMABLE_DOWNLOAD_STATUSES.contains(&existing.status.as_str()) {
            return Err(DownloadManagerError::Conflict(format!(
                "Download `{cache_uid}` is in status `{}` and cannot be resumed",
                existing.status
            )));
        }
        if self.active.lock().unwrap().contains_key(cache_uid) {
            return Err(DownloadManagerError::Conflict(format!(
                "Download `{cache_uid}` is already running"
            )));
        }

        let op_id = self.next_op_id.fetch_add(1, Ordering::SeqCst);
        self.task_op_id
            .lock()
            .unwrap()
            .insert(cache_uid.to_string(), op_id);
        self.store.update(
            cache_uid,
            DownloadTaskPatch {
                status: Some("resuming".to_string()),
                error: Some(None),
                ..Default::default()
            },
        )?;
        let updated = self.store.get(cache_uid)?.unwrap_or(existing);
        log_download_status(cache_uid, "resuming");
        self.spawn_or_record_error(updated.clone(), true, None)?;
        Ok(self.store.get(cache_uid)?.unwrap_or(updated))
    }

    /// Cancel an active or resumable download -> `cancelled`.
    /// Immediately claims ownership (`task_op_id`) and persists `cancelled` under `transition_lock`
    /// so any concurrent `pause_download` finishing later cannot revert it to `paused`.
    pub fn cancel_download(&self, cache_uid: &str) -> Result<(), DownloadManagerError> {
        let (maybe_worker, existing_draining, my_op_id, draining_guard) = {
            let _guard = self.transition_lock.lock().unwrap();
            let existing = self.store.get(cache_uid)?.ok_or_else(|| {
                DownloadManagerError::Conflict(format!("Download task `{cache_uid}` not found"))
            })?;
            if !ACTIVE_DOWNLOAD_STATUSES.contains(&existing.status.as_str())
                && !RESUMABLE_DOWNLOAD_STATUSES.contains(&existing.status.as_str())
            {
                return Err(DownloadManagerError::Conflict(format!(
                    "Download `{cache_uid}` is already terminal (`{}`)",
                    existing.status
                )));
            }
            let persisted = self.store.update(
                cache_uid,
                DownloadTaskPatch {
                    status: Some("cancelled".to_string()),
                    ..Default::default()
                },
            )?;
            let my_op_id = self.next_op_id.fetch_add(1, Ordering::SeqCst);
            self.task_op_id
                .lock()
                .unwrap()
                .insert(cache_uid.to_string(), my_op_id);
            let worker = self.active.lock().unwrap().remove(cache_uid);
            let (existing_draining, guard) = if let Some(ref w) = worker {
                w.cancel_requested.store(true, Ordering::SeqCst);
                let done = Arc::new((Mutex::new(false), Condvar::new()));
                self.draining.lock().unwrap().insert(
                    cache_uid.to_string(),
                    DrainingWorker {
                        op_id: my_op_id,
                        child: w.child.clone(),
                        done: done.clone(),
                    },
                );
                (
                    None,
                    Some(DrainingGuard {
                        draining: self.draining.clone(),
                        cache_uid: cache_uid.to_string(),
                        op_id: my_op_id,
                        done,
                    }),
                )
            } else {
                let pending = self
                    .draining
                    .lock()
                    .unwrap()
                    .get(cache_uid)
                    .map(|entry| (entry.child.clone(), entry.done.clone()));
                (pending, None)
            };
            if persisted {
                log_download_status(cache_uid, "cancelled");
            }
            notify_completion(&self.completion_waiters, cache_uid, Err(cache_cancelled()));
            (worker, existing_draining, my_op_id, guard)
        };
        if let Some(worker) = maybe_worker {
            if let Some(child) = worker.child.lock().unwrap().take() {
                let _ = child.shutdown_and_wait_job_empty(100, 3_000);
            }
        }
        if let Some((child_slot, done)) = existing_draining {
            if let Some(child) = child_slot.lock().unwrap().take() {
                let _ = child.shutdown_and_wait_job_empty(100, 3_000);
            }
            let (finished, cvar) = &*done;
            let guard = finished.lock().unwrap();
            let _ = cvar.wait_timeout_while(guard, Duration::from_millis(3_500), |flag| !*flag);
        }
        let _guard = self.transition_lock.lock().unwrap();
        {
            let mut draining = self.draining.lock().unwrap();
            if draining.get(cache_uid).map(|d| d.op_id) == Some(my_op_id) {
                draining.remove(cache_uid);
            }
        }
        if self.task_op_id.lock().unwrap().get(cache_uid).copied() == Some(my_op_id) {
            let _ = std::fs::remove_file(self.lock_file_for(cache_uid));
            let _ = std::fs::remove_file(self.task_file_for(cache_uid));
            let _ =
                std::fs::remove_file(self.task_file_for(cache_uid).with_extension("result.json"));
        }
        drop(draining_guard);
        Ok(())
    }

    fn spawn_or_record_error(
        &self,
        rec: DownloadTaskRecord,
        is_resume: bool,
        waiter: Option<CompletionSender>,
    ) -> Result<(), DownloadManagerError> {
        let cache_uid = rec.cache_uid.clone();
        if let Err(err) = self.spawn_worker_locked(rec, is_resume, waiter) {
            let persisted = self.store.update(
                &cache_uid,
                DownloadTaskPatch {
                    status: Some("failed".into()),
                    error: Some(Some(err.to_string())),
                    ..Default::default()
                },
            )?;
            if persisted {
                log_download_status(&cache_uid, "failed");
            }
            let _ = std::fs::remove_file(self.lock_file_for(&cache_uid));
            let _ = std::fs::remove_file(self.task_file_for(&cache_uid));
            return Err(err);
        }
        Ok(())
    }

    /// Delete an inactive download record and clean partial files + lock file inside writable cache root.
    pub fn delete_download(&self, cache_uid: &str) -> Result<Value, DownloadManagerError> {
        let _guard = self.transition_lock.lock().unwrap();
        if self.active.lock().unwrap().contains_key(cache_uid)
            || self.draining.lock().unwrap().contains_key(cache_uid)
        {
            return Err(DownloadManagerError::Conflict(format!(
                "Cannot delete download `{cache_uid}` while worker is still active or terminating"
            )));
        }
        let existing = self.store.get(cache_uid)?.ok_or_else(|| {
            DownloadManagerError::Conflict(format!("Download task `{cache_uid}` not found"))
        })?;
        if ACTIVE_DOWNLOAD_STATUSES.contains(&existing.status.as_str()) {
            return Err(DownloadManagerError::Conflict(format!(
                "Cannot delete active download `{cache_uid}` (status={}); pause or cancel first",
                existing.status
            )));
        }
        let op_id = self.next_op_id.fetch_add(1, Ordering::SeqCst);
        self.task_op_id
            .lock()
            .unwrap()
            .insert(cache_uid.to_string(), op_id);

        let mut removed_bytes: u64 = 0;
        let mut removed_repos: Vec<String> = Vec::new();
        let preserved_repos: Vec<String> = Vec::new();

        if let Some(ref mv) = existing.model_version {
            if !mv.is_empty() && !mv.contains("..") && !mv.contains('/') && !mv.contains('\\') {
                let target = self.partial_dir_for(mv);
                if target.exists() {
                    removed_bytes += dir_size_bytes(&target);
                    let _ = std::fs::remove_dir_all(&target);
                    removed_repos.push(target.to_string_lossy().into_owned());
                }
            }
        }
        let _ = std::fs::remove_file(self.lock_file_for(cache_uid));
        let _ = std::fs::remove_file(self.task_file_for(cache_uid));
        self.store.delete(cache_uid)?;

        Ok(json!({
            "removed_bytes": removed_bytes,
            "removed_repositories": removed_repos,
            "preserved_repositories": preserved_repos,
        }))
    }

    pub fn get_progress(&self, cache_uid: &str) -> Result<Value, DownloadManagerError> {
        let Some(rec) = self.store.get(cache_uid)? else {
            return Ok(json!({
                "progress": 0.0,
                "stage": "pending",
                "download_files": [],
                "targets": [],
            }));
        };
        let stage = status_to_stage(&rec.status);
        Ok(json!({
            "progress": rec.progress,
            "stage": stage,
            "status": rec.status,
            "download_files": rec.download_files,
            "targets": [{
                "cache_uid": rec.cache_uid,
                "worker_address": rec.worker_address,
                "progress": rec.progress,
                "stage": stage,
                "info": rec.error,
                "updated_at": rec.updated_at,
                "download_files": rec.download_files,
            }],
        }))
    }

    pub fn list_downloads(&self) -> Result<Vec<Value>, DownloadManagerError> {
        let rows = self.store.list_unfinished()?;
        let mut out = Vec::with_capacity(rows.len());
        for r in rows {
            let resumable = RESUMABLE_DOWNLOAD_STATUSES.contains(&r.status.as_str());
            let stage = status_to_stage(&r.status);
            out.push(json!({
                "kind": "cache",
                "cache_uid": r.cache_uid,
                "model_name": r.model_name,
                "model_uid": r.cache_uid,
                "model_version": r.model_version,
                "model_type": r.model_type,
                "model_engine": r.model_engine,
                "model_size_in_billions": r.payload.get("model_size_in_billions"),
                "model_format": r.payload.get("model_format"),
                "quantization": r
                    .payload
                    .get("quantization")
                    .filter(|v| !v.is_null())
                    .or_else(|| r.payload.get("gguf_quantization")),
                "status": r.status,
                "instance_created_ts": r.created_at as i64,
                "updated_at": r.updated_at,
                "progress": r.progress,
                "stage": stage,
                "error": r.error,
                "resumable": resumable,
                "download_files": r.download_files,
                "replicas": [{
                    "replica_id": 0,
                    "replica_model_uid": r.cache_uid,
                    "progress": r.progress,
                    "stage": stage,
                    "info": r.error,
                    "updated_at": r.updated_at,
                    "worker_address": r.worker_address,
                    "download_files": r.download_files,
                }],
            }));
        }
        Ok(out)
    }

    /// Caller MUST hold `self.transition_lock`. Registers the worker with a unique `token`
    /// BEFORE launching the background thread so cleanup only ever removes its own registration.
    fn spawn_worker_locked(
        &self,
        rec: DownloadTaskRecord,
        is_resume: bool,
        waiter: Option<CompletionSender>,
    ) -> Result<(), DownloadManagerError> {
        std::fs::create_dir_all(self.lock_dir())?;
        let lock_path = self.lock_file_for(&rec.cache_uid);
        let task_path = self.task_file_for(&rec.cache_uid);

        // If no server-owned Python runtime is configured, fail honestly (NEVER fake `completed`!).
        let (Some(venv), Some(abi_cfg)) = (
            self.worker_config.python_venv.clone(),
            self.worker_config.abi_config.clone(),
        ) else {
            let detail = "Server download worker runtime is not configured".to_string();
            let persisted = self.store.update(
                &rec.cache_uid,
                DownloadTaskPatch {
                    status: Some("failed".to_string()),
                    error: Some(Some(detail.clone())),
                    ..Default::default()
                },
            )?;
            if persisted {
                log_download_status(&rec.cache_uid, "failed");
            }
            if let Some(waiter) = waiter {
                let _ = waiter.send(Err(DownloadManagerError::CacheFailed {
                    status: 503,
                    detail,
                }));
            }
            return Ok(());
        };

        let result_path = task_path.with_extension("result.json");
        if result_path.exists() {
            std::fs::remove_file(&result_path)?;
        }
        std::fs::write(&lock_path, format!("{}\n", rec.cache_uid))?;
        let task_json = build_download_task_json(&rec);
        std::fs::write(
            &task_path,
            serde_json::to_string_pretty(&task_json).unwrap_or_else(|_| "{}".to_string()),
        )?;

        let my_token = self.next_worker_token.fetch_add(1, Ordering::SeqCst);
        let cancel_requested = Arc::new(AtomicBool::new(false));
        let pause_requested = Arc::new(AtomicBool::new(false));
        let child_slot: Arc<Mutex<Option<JobBoundChild>>> = Arc::new(Mutex::new(None));
        let child_pid: Arc<Mutex<Option<u32>>> = Arc::new(Mutex::new(None));

        let worker = ActiveWorker {
            token: my_token,
            cancel_requested: cancel_requested.clone(),
            pause_requested: pause_requested.clone(),
            child: child_slot.clone(),
            child_pid: child_pid.clone(),
        };
        self.active
            .lock()
            .unwrap()
            .insert(rec.cache_uid.clone(), worker);
        if let Some(waiter) = waiter {
            self.completion_waiters
                .lock()
                .unwrap()
                .insert(rec.cache_uid.clone(), waiter);
        }

        let store = self.store.clone();
        let active_map = self.active.clone();
        let transition_lock = self.transition_lock.clone();
        let cache_root = self.cache_root.clone();
        let db_path = self.db_path.clone();
        let cache_uid = rec.cache_uid.clone();
        let worker_cfg = self.worker_config.clone();
        let completion_waiters = self.completion_waiters.clone();

        let current_settings = self.system_settings.as_ref().map(|s| s.current());
        let spec = build_download_worker_spawn_spec(
            &venv,
            &abi_cfg,
            &worker_cfg,
            current_settings.as_ref(),
            &task_path,
            &db_path,
            &cache_root,
            is_resume,
        );

        let dispatch = tracing::dispatcher::get_default(Clone::clone);
        std::thread::spawn(move || {
            let _subscriber = tracing::dispatcher::set_default(&dispatch);
            let _ = std::fs::create_dir_all(&cache_root);
            let spawn_result = {
                // A pausing or cancelling caller must account for an in-flight process spawn.
                let mut slot = child_slot.lock().unwrap();
                if cancel_requested.load(Ordering::SeqCst) || pause_requested.load(Ordering::SeqCst)
                {
                    return;
                }
                let diagnostics = crate::worker_diagnostics::WorkerDiagnostics::new(
                    "download", &cache_uid, Some(my_token),
                );
                diagnostics.spawn(&spec).map(|child| {
                    *child_pid.lock().unwrap() = Some(child.pid());
                    *slot = Some(child);
                })
            };
            let mut progress_log = DownloadProgressLog::default();
            if spawn_result.is_ok() {
                let _transition = transition_lock.lock().unwrap();
                if !cancel_requested.load(Ordering::SeqCst) && !pause_requested.load(Ordering::SeqCst) {
                    log_download_status(&cache_uid, "downloading");
                }
            }
            let run_result = match spawn_result {
                Ok(()) => loop {
                    if cancel_requested.load(Ordering::SeqCst)
                        || pause_requested.load(Ordering::SeqCst)
                    {
                        let _tg = transition_lock.lock().unwrap();
                        remove_if_token_matches(&active_map, &cache_uid, my_token);
                        return;
                    }
                    let done = {
                        let guard = child_slot.lock().unwrap();
                        match guard.as_ref() {
                            Some(c) => match c.try_exit_code() {
                                Ok(Some(code)) => Some(code),
                                Ok(None) => None,
                                Err(_) => Some(1),
                            },
                            None => {
                                let _tg = transition_lock.lock().unwrap();
                                remove_if_token_matches(&active_map, &cache_uid, my_token);
                                return;
                            }
                        }
                    };
                    if let Some(code) = done {
                        break if code == 0 {
                            Ok(())
                        } else {
                            Err("Server download worker exited before completing the transfer")
                        };
                    }
                    if progress_log.ready() {
                        let _transition = transition_lock.lock().unwrap();
                        if cancel_requested.load(Ordering::SeqCst)
                            || pause_requested.load(Ordering::SeqCst)
                        {
                            continue;
                        }
                        if let Ok(Some(row)) = store.get(&cache_uid) {
                            if row.status == "downloading" {
                                if let Some(files) = row.download_files.as_array().filter(|files| !files.is_empty()) {
                                    progress_log.record(&cache_uid, None, row.progress, files);
                                }
                            }
                        }
                    }
                    std::thread::sleep(Duration::from_millis(40));
                },
                Err(_) => Err("Failed to start server download worker"),
            };

            finish_terminal_if_owned(
                &transition_lock,
                &store,
                &active_map,
                &completion_waiters,
                &rec,
                &cache_uid,
                my_token,
                &lock_path,
                &task_path,
                &cancel_requested,
                &pause_requested,
                run_result,
            );
        });

        Ok(())
    }
}

fn build_download_worker_spawn_spec(
    venv: &ResolvedVenv,
    abi_cfg: &AbiBaseConfig,
    worker_cfg: &DownloadWorkerConfig,
    system_settings: Option<&xf_store::SystemSettings>,
    task_path: &Path,
    db_path: &Path,
    cache_root: &Path,
    is_resume: bool,
) -> RawProcessSpawn {
    let mut env_map: BTreeMap<String, String> = std::env::vars().collect();
    if let Some(ss) = system_settings {
        ss.apply_to_env_map(&mut env_map);
    }
    env_map.insert(
        "PYTHONPATH".to_string(),
        abi_cfg.adapter_python_dir.to_string_lossy().into_owned(),
    );
    if !venv.abi_base_paths.is_empty() {
        if let Ok(joined) = AbiBaseConfig::join_abi_paths(&venv.abi_base_paths) {
            env_map.insert("XF_ABI_SITE_PACKAGES".to_string(), joined);
        }
    } else {
        env_map.remove("XF_ABI_SITE_PACKAGES");
    }

    let mut path_parts: Vec<PathBuf> = Vec::new();
    path_parts.push(venv.venv_root.join("Scripts"));
    path_parts.extend(abi_cfg.extra_path_entries.iter().cloned());
    if let Some(existing_path) = std::env::var_os("PATH") {
        path_parts.extend(std::env::split_paths(&existing_path));
    }
    if let Ok(joined_path) = std::env::join_paths(&path_parts) {
        env_map.insert(
            "PATH".to_string(),
            joined_path.to_string_lossy().into_owned(),
        );
    }

    env_map.insert("PYTHONUTF8".to_string(), "1".to_string());
    env_map.insert("PYTHONIOENCODING".to_string(), "utf-8".to_string());
    env_map.insert("PYTHONDONTWRITEBYTECODE".to_string(), "1".to_string());

    if let Some(ref home) = worker_cfg.xinference_home {
        let _ = std::fs::create_dir_all(home);
        env_map.insert(
            "XINFERENCE_HOME".to_string(),
            home.to_string_lossy().into_owned(),
        );
    }
    env_map.extend(
        abi_cfg
            .model_environment()
            .map(|(k, p)| (k.into(), p.to_string_lossy().into_owned())),
    );

    env_map.insert(
        "XF_DOWNLOAD_TASK_JSON".to_string(),
        task_path.to_string_lossy().into_owned(),
    );
    env_map.insert(
        "XF_DOWNLOAD_DB_PATH".to_string(),
        db_path.to_string_lossy().into_owned(),
    );
    env_map.insert(
        "XF_DOWNLOAD_CACHE_ROOT".to_string(),
        cache_root.to_string_lossy().into_owned(),
    );
    env_map.insert(
        "XF_DOWNLOAD_IS_RESUME".to_string(),
        if is_resume { "1" } else { "0" }.to_string(),
    );
    if worker_cfg.resuming_hold_ms > 0 {
        env_map.insert(
            "XF_DOWNLOAD_RESUMING_HOLD_MS".to_string(),
            worker_cfg.resuming_hold_ms.to_string(),
        );
    } else {
        env_map.remove("XF_DOWNLOAD_RESUMING_HOLD_MS");
    }
    if let Some(ref mirror) = worker_cfg.local_mirror_dir {
        env_map.insert(
            "XF_DOWNLOAD_MIRROR_DIR".to_string(),
            mirror.to_string_lossy().into_owned(),
        );
    } else {
        env_map.remove("XF_DOWNLOAD_MIRROR_DIR");
    }
    if let Some(cb) = worker_cfg.mirror_chunk_bytes {
        env_map.insert("XF_DOWNLOAD_CHUNK_BYTES".to_string(), cb.to_string());
    }
    if let Some(cd) = worker_cfg.mirror_chunk_delay_ms {
        env_map.insert("XF_DOWNLOAD_CHUNK_DELAY_MS".to_string(), cd.to_string());
    }

    RawProcessSpawn {
        executable: venv.python_executable.clone(),
        args: vec![
            "-S".to_string(),
            "-B".to_string(),
            "-u".to_string(),
            "-m".to_string(),
            "xf_adapter.download_worker".to_string(),
        ],
        current_dir: worker_cfg
            .xinference_home
            .clone()
            .or_else(|| Some(cache_root.to_path_buf())),
        env: env_map,
    }
}

fn remove_if_token_matches(
    active_map: &Arc<Mutex<HashMap<String, ActiveWorker>>>,
    cache_uid: &str,
    token: u64,
) -> bool {
    let mut guard = active_map.lock().unwrap();
    if guard.get(cache_uid).map(|w| w.token) == Some(token) {
        guard.remove(cache_uid);
        true
    } else {
        false
    }
}

#[allow(clippy::too_many_arguments)]
fn finish_terminal_if_owned(
    transition_lock: &Arc<Mutex<()>>,
    store: &Arc<DownloadTaskStore>,
    active_map: &Arc<Mutex<HashMap<String, ActiveWorker>>>,
    completion_waiters: &CompletionWaiters,
    rec: &DownloadTaskRecord,
    cache_uid: &str,
    token: u64,
    lock_path: &Path,
    task_path: &Path,
    cancel_requested: &AtomicBool,
    pause_requested: &AtomicBool,
    run_result: Result<(), &'static str>,
) {
    let _tg = transition_lock.lock().unwrap();
    if cancel_requested.load(Ordering::SeqCst) || pause_requested.load(Ordering::SeqCst) {
        remove_if_token_matches(active_map, cache_uid, token);
        return;
    }
    // Only the still-registered owner token may clean lock/task files and write terminal DB status.
    if !remove_if_token_matches(active_map, cache_uid, token) {
        return;
    }
    let _ = std::fs::remove_file(lock_path);
    let _ = std::fs::remove_file(task_path);
    let result_path = task_path.with_extension("result.json");
    let worker_result: Option<Value> = std::fs::read(&result_path)
        .ok()
        .and_then(|bytes| serde_json::from_slice(&bytes).ok());
    let _ = std::fs::remove_file(result_path);
    let result = run_result.and_then(|()| {
        worker_result
            .as_ref()
            .and_then(|result| result.get("version_info"))
            .filter(|info| {
                info.is_object()
                    || info.as_array().is_some_and(|entries| {
                        !entries.is_empty() && entries.iter().all(Value::is_object)
                    })
            })
            .ok_or("Download worker did not return version info")
    });
    let (patch, completion) = match result {
        Ok(version_info) => (
            DownloadTaskPatch {
                status: Some("completed".to_string()),
                progress: Some(1.0),
                download_files: Some(json!([])),
                error: Some(None),
                ..Default::default()
            },
            Ok(json!({
                "cache_uid": cache_uid,
                "model_name": rec.model_name,
                "model_engine": rec.model_engine,
                "worker_address": rec.worker_address,
                "version_info": version_info,
            })),
        ),
        Err(message) => {
            let (status, detail) = download_failure_response(worker_result.as_ref(), message);
            (
                DownloadTaskPatch {
                    status: Some("failed".to_string()),
                    error: Some(Some(detail.to_string())),
                    ..Default::default()
                },
                Err(DownloadManagerError::CacheFailed {
                    status,
                    detail: detail.to_string(),
                }),
            )
        }
    };
    let persisted_status = if completion.is_ok() { "completed" } else { "failed" };
    let persisted = store.update(cache_uid, patch);
    if matches!(persisted, Ok(true)) {
        log_download_status(cache_uid, persisted_status);
    } else {
        tracing::warn!(target: WORKER_PROGRESS_LOG_TARGET, download_id = ?cache_uid,
            status = "state_write_failed", "Download outcome could not be saved");
    }
    let outcome = persisted
        .map_err(DownloadManagerError::from)
        .and_then(|updated| {
            if updated {
                completion
            } else {
                Err(DownloadManagerError::CacheFailed {
                    status: 500,
                    detail: "Download task disappeared before completion".to_string(),
                })
            }
        });
    notify_completion(completion_waiters, cache_uid, outcome);
}

fn download_failure_response(
    response: Option<&Value>,
    fallback: &'static str,
) -> (u16, &'static str) {
    let Some(response) = response else {
        return (500, fallback);
    };
    let status = match response["status"].as_u64() {
        Some(400) => 400,
        Some(503) => 503,
        _ => 500,
    };
    let detail = response["code"]
        .as_str()
        .filter(|code| code.starts_with("download_") || code.starts_with("hub_"))
        .and_then(crate::worker_diagnostics::model_failure_detail)
        .unwrap_or(fallback);
    (status, detail)
}

fn notify_completion(waiters: &CompletionWaiters, cache_uid: &str, result: Completion) {
    if let Some(waiter) = waiters.lock().unwrap().remove(cache_uid) {
        let _ = waiter.send(result);
    }
}

fn cache_cancelled() -> DownloadManagerError {
    DownloadManagerError::CacheFailed {
        status: 499,
        detail: "Download cancelled".to_string(),
    }
}

fn status_to_stage(status: &str) -> &'static str {
    match status {
        "pending" => "pending",
        "resuming" => "resuming",
        "downloading" => "downloading",
        "pausing" => "pausing",
        "paused" => "paused",
        "interrupted" => "interrupted",
        "failed" => "failed",
        "completed" => "completed",
        "cancelled" => "cancelled",
        _ => "downloading",
    }
}

fn now_ts() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs_f64()
}

fn dir_size_bytes(path: &Path) -> u64 {
    let Ok(entries) = std::fs::read_dir(path) else {
        return 0;
    };
    let mut total = 0u64;
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_dir() {
            total += dir_size_bytes(&p);
        } else if let Ok(meta) = entry.metadata() {
            total += meta.len();
        }
    }
    total
}

fn build_download_task_json(rec: &DownloadTaskRecord) -> Value {
    json!({
        "cache_uid": rec.cache_uid,
        "model_name": rec.model_name,
        "model_type": rec.model_type,
        "model_engine": rec.model_engine,
        "model_version": rec.model_version,
        "model_format": rec.payload.get("model_format"),
        "model_size_in_billions": rec.payload.get("model_size_in_billions"),
        "quantization": rec.payload.get("quantization"),
        "gguf_quantization": rec.payload.get("gguf_quantization"),
        "download_hub": rec.payload.get("download_hub"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn download_worker_results_use_only_allowlisted_statuses_and_details() {
        let response = json!({"status": 503, "code": "hub_access_denied", "detail": "private token"});
        let (status, detail) = download_failure_response(Some(&response), "generic failure");
        assert_eq!(status, 503);
        assert!(detail.contains("denied download access"));
        assert!(!detail.contains("private token"));

        let response = json!({"status": 401, "code": "private token", "detail": "private token"});
        assert_eq!(
            download_failure_response(Some(&response), "generic failure"),
            (500, "generic failure")
        );
    }

    #[test]
    fn shutdown_unblocks_cache_waiters_and_closes_download_admission() {
        let tmp = tempfile::tempdir().unwrap();
        let mgr = DownloadManager::open(tmp.path().join("tasks.db"), tmp.path(), "test").unwrap();
        let (tx, mut rx) = oneshot::channel();
        mgr.completion_waiters.lock().unwrap().insert("waiting".into(), tx);
        let (draining_tx, mut draining_rx) = oneshot::channel();
        mgr.completion_waiters.lock().unwrap().insert("pausing".into(), draining_tx);
        let cancel = Arc::new(AtomicBool::new(false));
        mgr.active.lock().unwrap().insert("waiting".into(), ActiveWorker {
            token: 1,
            cancel_requested: cancel.clone(),
            pause_requested: Arc::new(AtomicBool::new(false)),
            child: Arc::new(Mutex::new(None)),
            child_pid: Arc::new(Mutex::new(None)),
        });
        std::fs::create_dir_all(mgr.lock_dir()).unwrap();
        std::fs::write(mgr.task_file_for("waiting"), b"{}").unwrap();
        mgr.shutdown_all();
        mgr.shutdown_all();
        assert!(cancel.load(Ordering::SeqCst));
        assert!(matches!(rx.try_recv(), Ok(Err(DownloadManagerError::CacheFailed { status: 499, .. }))));
        assert!(matches!(draining_rx.try_recv(),
            Ok(Err(DownloadManagerError::CacheFailed { status: 499, .. }))));
        assert!(!mgr.task_file_for("waiting").exists());
        let late = mgr.start_download(
            "late".into(), "model".into(), "video".into(), None, "ver".into(), json!({}),
        );
        assert!(matches!(late, Err(DownloadManagerError::CacheFailed { status: 503, .. })));
        assert!(mgr.store().get("late").unwrap().is_none());
        assert!(matches!(mgr.resume_download("late"),
            Err(DownloadManagerError::CacheFailed { status: 503, .. })));
    }

    #[test]
    fn concurrent_cancel_during_pausing_cannot_revert_to_paused() {
        let tmp = tempfile::tempdir().unwrap();
        let db_path = tmp.path().join("download_tasks.db");
        let cache_root = tmp.path().join("cache").join("v2");
        let mut cfg = DownloadWorkerConfig::default();
        cfg.pausing_hold_ms = 250;
        let mgr = Arc::new(
            DownloadManager::open(&db_path, &cache_root, "127.0.0.1:19997")
                .unwrap()
                .with_worker_config(cfg),
        );

        let now = now_ts();
        mgr.store()
            .upsert(&DownloadTaskRecord {
                cache_uid: "race-uid".to_string(),
                model_name: "demo".to_string(),
                model_type: "LLM".to_string(),
                model_engine: Some("llama.cpp".to_string()),
                model_version: Some("demo-v1".to_string()),
                worker_address: Some("127.0.0.1:19997".to_string()),
                status: "downloading".to_string(),
                progress: 0.3,
                payload: json!({}),
                download_files: json!([]),
                error: None,
                created_at: now,
                updated_at: now,
            })
            .unwrap();

        let mgr_pause = mgr.clone();
        let pause_handle = std::thread::spawn(move || mgr_pause.pause_download("race-uid"));

        // Wait until pause enters `pausing` and releases `transition_lock`.
        for _ in 0..50 {
            if mgr.store().get("race-uid").unwrap().unwrap().status == "pausing" {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(
            mgr.store().get("race-uid").unwrap().unwrap().status,
            "pausing"
        );

        // Concurrent cancel preempts the in-flight pause.
        mgr.cancel_download("race-uid").unwrap();
        assert_eq!(
            mgr.store().get("race-uid").unwrap().unwrap().status,
            "cancelled"
        );

        // Once pause wakes up after `pausing_hold_ms`, it MUST fail with Conflict and keep `cancelled`.
        let pause_res = pause_handle.join().unwrap();
        assert!(
            matches!(pause_res, Err(DownloadManagerError::Conflict(_))),
            "expected Conflict when cancel preempts pause, got {pause_res:?}"
        );
        assert_eq!(
            mgr.store().get("race-uid").unwrap().unwrap().status,
            "cancelled"
        );
    }

    #[test]
    fn shutdown_waits_for_draining_workers_before_returning() {
        let tmp = tempfile::tempdir().unwrap();
        let mgr = Arc::new(
            DownloadManager::open(tmp.path().join("tasks.db"), tmp.path(), "test").unwrap(),
        );
        let done = Arc::new((Mutex::new(false), Condvar::new()));
        mgr.draining.lock().unwrap().insert(
            "draining-uid".into(),
            DrainingWorker {
                op_id: 1,
                child: Arc::new(Mutex::new(None)),
                done: done.clone(),
            },
        );
        let guard = DrainingGuard {
            draining: mgr.draining.clone(),
            cache_uid: "draining-uid".into(),
            op_id: 1,
            done: done.clone(),
        };
        let releaser = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(60));
            drop(guard);
        });
        let started = Instant::now();
        mgr.shutdown_all();
        assert!(*done.0.lock().unwrap());
        assert!(started.elapsed() < Duration::from_secs(2));
        releaser.join().unwrap();
    }

    #[test]
    fn task_json_and_list_downloads_preserve_gguf_quantization() {
        let tmp = tempfile::tempdir().unwrap();
        let mgr = DownloadManager::open(tmp.path().join("tasks.db"), tmp.path(), "test").unwrap();
        let now = now_ts();
        let rec = DownloadTaskRecord {
            cache_uid: "ocr-gguf".into(),
            model_name: "MiniCPM-OCR-1.0".into(),
            model_type: "image".into(),
            model_engine: Some("llama.cpp".into()),
            model_version: Some("MiniCPM-OCR-1_0".into()),
            worker_address: Some("test".into()),
            status: "downloading".into(),
            progress: 0.1,
            payload: json!({
                "quantization": null,
                "gguf_quantization": "Q4_K_M",
                "gguf_model_path": "C:/secret/model.gguf",
                "download_hub": "huggingface",
            }),
            download_files: json!([]),
            error: None,
            created_at: now,
            updated_at: now,
        };
        let task_json = build_download_task_json(&rec);
        assert_eq!(task_json["gguf_quantization"], "Q4_K_M");
        assert!(task_json.get("gguf_model_path").is_none());

        mgr.store().upsert(&rec).unwrap();
        let list = mgr.list_downloads().unwrap();
        assert_eq!(list.len(), 1);
        assert_eq!(list[0]["quantization"], "Q4_K_M");
    }

    #[test]
    fn cancel_during_pausing_waits_for_draining_so_delete_succeeds_immediately() {
        let tmp = tempfile::tempdir().unwrap();
        let db_path = tmp.path().join("tasks.db");
        let cache_root = tmp.path().join("cache").join("v2");
        let mut cfg = DownloadWorkerConfig::default();
        cfg.pausing_hold_ms = 250;
        let mgr = Arc::new(
            DownloadManager::open(&db_path, &cache_root, "test")
                .unwrap()
                .with_worker_config(cfg),
        );
        let now = now_ts();
        mgr.store()
            .upsert(&DownloadTaskRecord {
                cache_uid: "drain-cancel".into(),
                model_name: "demo".into(),
                model_type: "image".into(),
                model_engine: Some("diffusers".into()),
                model_version: Some("demo-v1".into()),
                worker_address: Some("test".into()),
                status: "downloading".into(),
                progress: 0.2,
                payload: json!({}),
                download_files: json!([]),
                error: None,
                created_at: now,
                updated_at: now,
            })
            .unwrap();

        let mgr_pause = mgr.clone();
        let pause_handle = std::thread::spawn(move || mgr_pause.pause_download("drain-cancel"));
        for _ in 0..50 {
            if mgr.store().get("drain-cancel").unwrap().unwrap().status == "pausing" {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(
            mgr.store().get("drain-cancel").unwrap().unwrap().status,
            "pausing"
        );

        mgr.cancel_download("drain-cancel").unwrap();
        assert!(mgr.delete_download("drain-cancel").is_ok());
        assert!(matches!(
            pause_handle.join().unwrap(),
            Err(DownloadManagerError::Conflict(_))
        ));
    }
}
