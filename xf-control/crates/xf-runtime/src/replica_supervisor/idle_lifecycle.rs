use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use super::{
    ActiveModelRecord, ActiveReplica, LaunchModelRequest, ReplicaSupervisor, SupervisorError,
};
use crate::dual_channel_session::RuntimeError;
use crate::gpu_allocator::plan_replica_gpus;
use crate::idle_sleep::{
    evaluate_idle_transition, IdleSleepDecision, ModelActivityGuard, ModelActivityTracker,
    ModelSleepState,
};
use crate::model_launch_params::build_load_model_params;
use crate::multiplexed_session::MultiplexedSession;
use crate::resource_reservation::ResourceReservationRequest;
use crate::worker_progress::lifecycle;

const WARM_UNLOAD_TIMEOUT: Duration = Duration::from_secs(30);

impl ReplicaSupervisor {
    /// Pick a healthy ready session, automatically waking the model from `WARM` or `COLD`
    /// if it is sleeping. Concurrent requests coalesce behind `model_lock(model_uid)` so only
    /// a single load runs. Returns an RAII `ModelActivityGuard` that prevents idle sleep while
    /// the request/stream is active.
    pub async fn pick_session_or_wake(
        &self,
        model_uid: &str,
        expected_type: Option<&str>,
    ) -> Result<(Arc<MultiplexedSession>, Value, ModelActivityGuard), SupervisorError> {
        let (rec_arc, guard) = self.ensure_model_ready(model_uid, expected_type).await?;
        let rec = rec_arc.read().unwrap();
        if rec.replicas.is_empty() {
            return Err(SupervisorError::ModelNotFound(model_uid.to_string()));
        }
        let len = rec.replicas.len();
        let start = rec.rr_cursor.fetch_add(1, Ordering::Relaxed) % len;
        let mut last_reason = None;
        for offset in 0..len {
            let candidate = &rec.replicas[(start + offset) % len];
            if candidate.session.is_healthy() {
                return Ok((candidate.session.clone(), rec.metadata.clone(), guard));
            }
            last_reason = candidate.session.invalidation_reason();
        }
        Err(SupervisorError::Runtime(
            RuntimeError::GenerationInvalidated(
                last_reason.unwrap_or_else(|| "all_replicas_invalidated".to_string()),
            ),
        ))
    }

    /// Return round-robin realtime candidate sessions, waking the model if `WARM` or `COLD`,
    /// along with an activity guard to hold for the duration of the WebSocket session.
    pub async fn realtime_candidates_or_wake(
        &self,
        model_uid: &str,
    ) -> Result<(Vec<Arc<MultiplexedSession>>, ModelActivityGuard), SupervisorError> {
        let (rec_arc, guard) = self.ensure_model_ready(model_uid, None).await?;
        let rec = rec_arc.read().unwrap();
        let count = rec.replicas.len();
        if count == 0 {
            return Ok((Vec::new(), guard));
        }
        let start = rec.rr_cursor.fetch_add(1, Ordering::Relaxed) % count;
        let sessions = rec
            .replicas
            .iter()
            .cycle()
            .skip(start)
            .take(count)
            .filter(|r| r.session.is_healthy())
            .map(|r| r.session.clone())
            .collect();
        Ok((sessions, guard))
    }

    /// Register a persisted on-demand model directly in `COLD` state without spawning a worker
    /// or reserving GPU VRAM (used on server restart when `restore_on_demand` is enabled).
    pub async fn register_cold_model(
        &self,
        mut req: LaunchModelRequest,
    ) -> Result<String, SupervisorError> {
        self.ensure_accepting_launches()?;
        if let Some(ref policy) = req.idle_sleep {
            policy.validate().map_err(SupervisorError::BadRequest)?;
        }
        let model_uid = req
            .model_uid
            .as_deref()
            .filter(|s| !s.is_empty())
            .unwrap_or(&req.model_name)
            .to_string();
        xf_store::validate_model_uid(&model_uid)
            .map_err(|e| SupervisorError::BadRequest(e.to_string()))?;

        if self.models.read().unwrap().contains_key(&model_uid)
            || self
                .pending_launches
                .read()
                .unwrap()
                .contains_key(&model_uid)
        {
            return Err(SupervisorError::Conflict(format!(
                "Model `{model_uid}` is already running or launching"
            )));
        }

        let host_gpus = self.effective_host_gpus();
        let gpu_plans = plan_replica_gpus(
            &model_uid,
            req.replica.unwrap_or(1),
            0,
            req.n_gpu.as_ref(),
            req.gpu_idx.as_ref(),
            req.replica_config.as_ref(),
            false,
            &host_gpus,
            &std::collections::HashSet::new(),
            &self.coordinator,
        )?;
        let (adapter_mode, require_v420) = self.resolve_adapter_mode(&req)?;
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let cuda_devices = gpu_plans
            .first()
            .and_then(|p| p.cuda_visible_devices.as_deref());
        let resolved_venv = self
            .resolve_or_provision_model_venv(
                &model_uid,
                &mut req,
                &adapter_mode,
                &cancel_flag,
                false,
                cuda_devices,
            )
            .await?;

        let exclusive_gpu = req
            .extra_kwargs
            .get("exclusive_gpu")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let mut idle_sleep = req.idle_sleep.clone().unwrap_or_default();
        idle_sleep.enabled = true;
        req.idle_sleep = Some(idle_sleep.clone());

        let mut metadata = json!({
            "model_type": req.model_type,
            "model_name": req.model_name,
            "model_engine": req.model_engine,
            "model_version": req.model_version,
            "model_format": req.model_format,
            "model_size_in_billions": req.model_size_in_billions,
            "quantization": req.quantization,
            "replica": gpu_plans.len(),
            "address": "127.0.0.1",
            "accelerators": Vec::<String>::new(),
        });
        if req.model_type.eq_ignore_ascii_case("LLM") {
            if let Some(obj) = metadata.as_object_mut() {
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
                obj.insert("model_ability".into(), abilities);
                obj.insert("context_length".into(), ctx_len);
            }
        }

        let mut record = ActiveModelRecord {
            model_uid: model_uid.clone(),
            model_type: req.model_type.clone(),
            model_name: req.model_name.clone(),
            model_engine: req.model_engine.clone(),
            model_format: req.model_format.clone(),
            quantization: req.quantization.clone(),
            exclusive_gpu,
            gpu_committed: false,
            gpu_plans,
            scaled_venvs: Default::default(),
            resolved_venv,
            adapter_mode,
            require_v420,
            launch_req: req,
            idle_sleep,
            sleep_state: ModelSleepState::Cold,
            activity: Arc::new(ModelActivityTracker::new()),
            metadata,
            replicas: Vec::new(),
            rr_cursor: AtomicUsize::new(0),
        };
        record.sync_metadata_counts();
        self.models
            .write()
            .unwrap()
            .insert(model_uid.clone(), Arc::new(RwLock::new(record)));
        self.coordinator.record_event(
            &model_uid,
            "INFO",
            format!("Registered model {model_uid} in COLD (on-demand) state"),
        );
        Ok(model_uid)
    }

    async fn ensure_model_ready(
        &self,
        model_uid: &str,
        expected_type: Option<&str>,
    ) -> Result<(Arc<RwLock<ActiveModelRecord>>, ModelActivityGuard), SupervisorError> {
        let lookup = || {
            let record = self
                .models
                .read()
                .unwrap()
                .get(model_uid)
                .cloned()
                .ok_or_else(|| SupervisorError::ModelNotFound(model_uid.to_owned()))?;
            if let Some(exp) = expected_type {
                let rec = record.read().unwrap();
                if !rec.model_type.eq_ignore_ascii_case(exp) {
                    return Err(SupervisorError::BadRequest(format!(
                        "Model `{model_uid}` is type `{}`, expected `{exp}`",
                        rec.model_type
                    )));
                }
            }
            Ok(record)
        };
        // Keep ordinary deployments off the lifecycle lock. For sleep-enabled
        // models admission and the reaper's final idle check must be serialized.
        let initial = lookup()?;
        if !initial.read().unwrap().idle_sleep.enabled {
            let activity = initial.read().unwrap().activity.enter();
            return Ok((initial, activity));
        }
        let lock = self.model_lock(model_uid);
        let _model_guard = lock.lock().await;
        let current = lookup()?;
        if !Arc::ptr_eq(&current, &initial) {
            return Err(SupervisorError::Conflict(
                "Deployment changed during admission".into(),
            ));
        }
        let state = current.read().unwrap().sleep_state;
        self.ensure_accepting_launches()?;
        match state {
            ModelSleepState::Ready => {}
            ModelSleepState::Warm => {
                if !self.try_wake_from_warm_locked(model_uid, &current).await? {
                    self.wake_from_cold_locked(model_uid, &current).await?;
                }
            }
            ModelSleepState::Cold => self.wake_from_cold_locked(model_uid, &current).await?,
        }
        // The activity lease outlives this mutex, including for SSE and WebSocket.
        let activity = current.read().unwrap().activity.enter();
        Ok((current, activity))
    }

    /// Returns `Ok(true)` if woken in-place from warm worker(s), or `Ok(false)` if a warm worker
    /// had died and the caller should fall through to cold wake.
    async fn try_wake_from_warm_locked(
        &self,
        model_uid: &str,
        rec_arc: &Arc<RwLock<ActiveModelRecord>>,
    ) -> Result<bool, SupervisorError> {
        let wake_start = Instant::now();
        let stale_sessions: Option<Vec<Arc<MultiplexedSession>>> = {
            let rec = rec_arc.read().unwrap();
            if rec.replicas.is_empty() || !rec.replicas.iter().all(|r| r.session.is_healthy()) {
                Some(rec.replicas.iter().map(|r| r.session.clone()).collect())
            } else {
                None
            }
        };
        if let Some(stale) = stale_sessions {
            for sess in stale {
                let _ = sess.shutdown().await;
            }
            let mut rec_w = rec_arc.write().unwrap();
            rec_w.replicas.clear();
            rec_w.sleep_state = ModelSleepState::Cold;
            rec_w.sync_metadata_counts();
            return Ok(false);
        }
        let (replicas, gpu_indices, exclusive_gpu, req, adapter_mode) = {
            let rec = rec_arc.read().unwrap();
            let reps: Vec<(
                Arc<MultiplexedSession>,
                Option<String>,
                serde_json::Map<String, Value>,
            )> = rec
                .replicas
                .iter()
                .map(|r| {
                    (
                        r.session.clone(),
                        r.model_engine.clone(),
                        r.engine_config.clone(),
                    )
                })
                .collect();
            (
                reps,
                rec.all_gpu_indices(),
                rec.exclusive_gpu,
                rec.launch_req.clone(),
                rec.adapter_mode.clone(),
            )
        };

        let guard = self
            .coordinator
            .try_reserve(ResourceReservationRequest {
                model_uid: model_uid.to_string(),
                gpu_indices,
                exclusive_gpu,
            })
            .map_err(SupervisorError::Conflict)?;

        let venv_enabled = req
            .enable_virtual_env
            .unwrap_or_else(|| self.model_virtualenv_enabled());
        let mut last_meta: Option<Value> = None;

        for (session, eff_engine, engine_cfg) in &replicas {
            if adapter_mode != "mock" {
                let mut merged_kwargs = req.extra_kwargs.clone();
                for (k, v) in engine_cfg {
                    merged_kwargs.insert(k.clone(), v.clone());
                }
                let load_params = build_load_model_params(
                    model_uid,
                    &req,
                    eff_engine.as_deref(),
                    &merged_kwargs,
                    venv_enabled,
                );
                let load_start = Instant::now();
                match session
                    .invoke_model_load_reporting(load_params, self.model_load_timeouts, |_| {})
                    .await
                {
                    Ok(mut meta) => {
                        lifecycle::loaded(
                            session.runtime_id(),
                            session.generation(),
                            Duration::ZERO,
                            load_start.elapsed(),
                            &mut meta,
                        );
                        last_meta = Some(meta);
                    }
                    Err(err) => {
                        // Warm reload failed: clean up workers and drop to COLD so next call retries cleanly.
                        for (s, _, _) in &replicas {
                            let _ = s.shutdown().await;
                        }
                        let mut rec_w = rec_arc.write().unwrap();
                        rec_w.replicas.clear();
                        rec_w.sleep_state = ModelSleepState::Cold;
                        rec_w.gpu_committed = false;
                        rec_w.sync_metadata_counts();
                        return Err(SupervisorError::Runtime(err));
                    }
                }
            } else if let Some(delay_ms) = req
                .extra_kwargs
                .get("mock_load_delay_ms")
                .and_then(Value::as_u64)
                .filter(|&ms| ms > 0)
            {
                tokio::time::sleep(Duration::from_millis(delay_ms.min(30_000))).await;
            }
        }

        let (_, committed_excl) = guard.commit();
        {
            let mut rec_w = rec_arc.write().unwrap();
            rec_w.exclusive_gpu = committed_excl;
            rec_w.gpu_committed = true;
            rec_w.sleep_state = ModelSleepState::Ready;
            if let Some(meta) = last_meta {
                if let (Some(dst), Some(src)) = (rec_w.metadata.as_object_mut(), meta.as_object()) {
                    for (k, v) in src {
                        dst.insert(k.clone(), v.clone());
                    }
                }
            }
            rec_w.activity.touch();
            rec_w.sync_metadata_counts();
        }
        let elapsed_ms = lifecycle::ms(wake_start.elapsed());
        self.coordinator.record_event(
            model_uid,
            "INFO",
            format!("Woke model {model_uid} from WARM in {elapsed_ms} ms"),
        );
        tracing::info!(
            target: crate::WORKER_PROGRESS_LOG_TARGET,
            ?model_uid,
            wake_from_warm_ms = elapsed_ms,
            "Model woke from WARM"
        );
        Ok(true)
    }

    async fn wake_from_cold_locked(
        &self,
        model_uid: &str,
        rec_arc: &Arc<RwLock<ActiveModelRecord>>,
    ) -> Result<(), SupervisorError> {
        let wake_start = Instant::now();
        let (
            gpu_plans,
            exclusive_gpu,
            req,
            resolved_venv,
            scaled_venvs,
            adapter_mode,
            require_v420,
        ) = {
            let rec = rec_arc.read().unwrap();
            (
                rec.gpu_plans.clone(),
                rec.exclusive_gpu,
                rec.launch_req.clone(),
                rec.resolved_venv.clone(),
                rec.scaled_venvs.clone(),
                rec.adapter_mode.clone(),
                rec.require_v420,
            )
        };
        let gpu_indices: Vec<String> = gpu_plans
            .iter()
            .flat_map(|p| p.gpu_indices.iter().cloned())
            .collect();
        let guard = self
            .coordinator
            .try_reserve(ResourceReservationRequest {
                model_uid: model_uid.to_string(),
                gpu_indices,
                exclusive_gpu,
            })
            .map_err(SupervisorError::Conflict)?;

        let cancel_flag = Arc::new(AtomicBool::new(false));
        let mut replicas: Vec<ActiveReplica> = Vec::with_capacity(gpu_plans.len());
        let mut last_meta = Value::Null;

        for plan in &gpu_plans {
            match self
                .spawn_and_load_single_replica(
                    model_uid,
                    &req,
                    plan,
                    scaled_venvs.get(&plan.replica_id).unwrap_or(&resolved_venv),
                    &adapter_mode,
                    require_v420,
                    None,
                    &cancel_flag,
                )
                .await
            {
                Ok((active_rep, meta)) => {
                    last_meta = meta;
                    replicas.push(active_rep);
                }
                Err(err) => {
                    for r in replicas {
                        let _ = r.session.shutdown().await;
                    }
                    return Err(err);
                }
            }
        }

        let (_, committed_excl) = guard.commit();
        {
            let mut rec_w = rec_arc.write().unwrap();
            rec_w.replicas = replicas;
            rec_w.exclusive_gpu = committed_excl;
            rec_w.gpu_committed = true;
            rec_w.sleep_state = ModelSleepState::Ready;
            if let (Some(dst), Some(src)) = (rec_w.metadata.as_object_mut(), last_meta.as_object())
            {
                for (k, v) in src {
                    dst.insert(k.clone(), v.clone());
                }
            }
            rec_w.activity.touch();
            rec_w.sync_metadata_counts();
        }
        let elapsed_ms = lifecycle::ms(wake_start.elapsed());
        self.coordinator.record_event(
            model_uid,
            "INFO",
            format!("Woke model {model_uid} from COLD in {elapsed_ms} ms"),
        );
        tracing::info!(
            target: crate::WORKER_PROGRESS_LOG_TARGET,
            ?model_uid,
            wake_from_cold_ms = elapsed_ms,
            "Model woke from COLD"
        );
        Ok(())
    }

    async fn transition_ready_to_warm(&self, model_uid: &str) {
        let lock = self.model_lock(model_uid);
        let Ok(_model_guard) = lock.try_lock() else {
            return;
        };
        if self.reload_tasks.lock().unwrap().contains_key(model_uid) {
            return;
        }
        let Some(rec_arc) = self.models.read().unwrap().get(model_uid).cloned() else {
            return;
        };
        let (sessions, adapter_mode, gpu_indices, exclusive_gpu, gpu_committed) = {
            let rec = rec_arc.read().unwrap();
            let session_active: usize = rec
                .replicas
                .iter()
                .map(|r| r.session.active_request_count())
                .sum();
            let decision = evaluate_idle_transition(
                rec.sleep_state,
                &rec.idle_sleep,
                rec.activity.active_count(),
                session_active,
                rec.activity.idle_elapsed(),
            );
            if decision != IdleSleepDecision::UnloadToWarm {
                return;
            }
            (
                rec.replicas
                    .iter()
                    .map(|r| r.session.clone())
                    .collect::<Vec<_>>(),
                rec.adapter_mode.clone(),
                rec.all_gpu_indices(),
                rec.exclusive_gpu,
                rec.gpu_committed,
            )
        };

        let mut all_ok = true;
        if adapter_mode != "mock" {
            for sess in &sessions {
                let start = Instant::now();
                match sess
                    .invoke_unary("unload_model", json!({}), WARM_UNLOAD_TIMEOUT)
                    .await
                {
                    Ok(reply) => {
                        tracing::info!(
                            target: crate::WORKER_PROGRESS_LOG_TARGET,
                            ?model_uid,
                            runtime_id = sess.runtime_id(),
                            unload_ms = lifecycle::ms(start.elapsed()),
                            ?reply,
                            "Unloaded model weights for WARM sleep"
                        );
                    }
                    Err(err) => {
                        tracing::warn!(
                            target: crate::WORKER_PROGRESS_LOG_TARGET,
                            ?model_uid,
                            runtime_id = sess.runtime_id(),
                            error = %err,
                            "WARM unload_model failed; falling back to COLD sleep"
                        );
                        all_ok = false;
                    }
                }
            }
        }

        if all_ok && sessions.iter().all(|s| s.is_healthy()) {
            if gpu_committed {
                self.coordinator
                    .release_committed(model_uid, &gpu_indices, exclusive_gpu);
            }
            let mut rec_w = rec_arc.write().unwrap();
            rec_w.gpu_committed = false;
            rec_w.sleep_state = ModelSleepState::Warm;
            rec_w.sync_metadata_counts();
            self.coordinator.record_event(
                model_uid,
                "INFO",
                format!("Model {model_uid} entered WARM sleep (weights unloaded, worker kept)"),
            );
        } else {
            // Unload failed or worker died: shut down workers and move straight to COLD.
            for sess in sessions {
                let _ = sess.shutdown().await;
            }
            if gpu_committed {
                self.coordinator
                    .release_committed(model_uid, &gpu_indices, exclusive_gpu);
            }
            let mut rec_w = rec_arc.write().unwrap();
            rec_w.replicas.clear();
            rec_w.gpu_committed = false;
            rec_w.sleep_state = ModelSleepState::Cold;
            rec_w.sync_metadata_counts();
            self.coordinator.record_event(
                model_uid,
                "WARN",
                format!("Model {model_uid} fell back to COLD sleep after WARM unload error"),
            );
        }
    }

    async fn transition_to_cold(&self, model_uid: &str) {
        let lock = self.model_lock(model_uid);
        let Ok(_model_guard) = lock.try_lock() else {
            return;
        };
        if self.reload_tasks.lock().unwrap().contains_key(model_uid) {
            return;
        }
        let Some(rec_arc) = self.models.read().unwrap().get(model_uid).cloned() else {
            return;
        };
        let (was_ready, adapter_mode, sessions, gpu_indices, exclusive_gpu, gpu_committed) = {
            let mut rec = rec_arc.write().unwrap();
            let session_active: usize = rec
                .replicas
                .iter()
                .map(|r| r.session.active_request_count())
                .sum();
            let decision = evaluate_idle_transition(
                rec.sleep_state,
                &rec.idle_sleep,
                rec.activity.active_count(),
                session_active,
                rec.activity.idle_elapsed(),
            );
            if decision != IdleSleepDecision::ExitToCold {
                return;
            }
            let was_ready = rec.sleep_state == ModelSleepState::Ready;
            let gpus = rec.all_gpu_indices();
            let sessions: Vec<Arc<MultiplexedSession>> =
                rec.replicas.drain(..).map(|r| r.session).collect();
            let gpu_committed = rec.gpu_committed;
            rec.gpu_committed = false;
            rec.sleep_state = ModelSleepState::Cold;
            rec.sync_metadata_counts();
            (
                was_ready,
                rec.adapter_mode.clone(),
                sessions,
                gpus,
                rec.exclusive_gpu,
                gpu_committed,
            )
        };

        for sess in sessions {
            if was_ready && adapter_mode != "mock" {
                let _ = sess
                    .invoke_unary("unload_model", json!({}), WARM_UNLOAD_TIMEOUT)
                    .await;
            }
            let _ = sess.shutdown().await;
        }
        if gpu_committed {
            self.coordinator
                .release_committed(model_uid, &gpu_indices, exclusive_gpu);
        }
        self.coordinator.record_event(
            model_uid,
            "INFO",
            format!("Model {model_uid} entered COLD sleep (worker exited)"),
        );
        tracing::info!(
            target: crate::WORKER_PROGRESS_LOG_TARGET,
            ?model_uid,
            "Model entered COLD sleep"
        );
    }

    /// Evaluate all deployed models once and transition any overdue idle models (`READY -> WARM -> COLD`).
    pub async fn reap_idle_models_once(&self) {
        if self.stopping.load(Ordering::SeqCst) {
            return;
        }
        let candidates: Vec<(String, IdleSleepDecision)> = {
            let guard = self.models.read().unwrap();
            guard
                .iter()
                .filter_map(|(uid, rec_arc)| {
                    let rec = rec_arc.read().unwrap();
                    if !rec.idle_sleep.enabled || rec.sleep_state == ModelSleepState::Cold {
                        return None;
                    }
                    let session_active: usize = rec
                        .replicas
                        .iter()
                        .map(|r| r.session.active_request_count())
                        .sum();
                    let decision = evaluate_idle_transition(
                        rec.sleep_state,
                        &rec.idle_sleep,
                        rec.activity.active_count(),
                        session_active,
                        rec.activity.idle_elapsed(),
                    );
                    (decision != IdleSleepDecision::None).then(|| (uid.clone(), decision))
                })
                .collect()
        };

        for (uid, decision) in candidates {
            match decision {
                IdleSleepDecision::UnloadToWarm => self.transition_ready_to_warm(&uid).await,
                IdleSleepDecision::ExitToCold => self.transition_to_cold(&uid).await,
                IdleSleepDecision::None => {}
            }
        }
    }

    /// Spawn the background idle-sleep reaper loop (exits cleanly on supervisor shutdown).
    pub fn spawn_idle_reaper(
        self: &Arc<Self>,
        poll_interval: Duration,
    ) -> tokio::task::JoinHandle<()> {
        let sup = Arc::clone(self);
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(poll_interval.max(Duration::from_millis(50)));
            ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            loop {
                ticker.tick().await;
                if sup.stopping.load(Ordering::SeqCst) {
                    break;
                }
                sup.reap_idle_models_once().await;
            }
        })
    }
}
