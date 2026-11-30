use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::Serialize;
use serde_json::Value;

use crate::launch_progress::{progress_details, LaunchReplicaProgress};

#[derive(Debug, Clone, Serialize)]
pub struct ModelEventRecord {
    pub event_type: String,
    pub event_ts: f64,
    pub event_content: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct LaunchProgressSnapshot {
    pub progress: f64,
    pub status: String,
    pub message: String,
}

#[derive(Debug, Clone)]
pub struct ResourceReservationRequest {
    pub model_uid: String,
    pub gpu_indices: Vec<String>,
    pub exclusive_gpu: bool,
}

#[derive(Debug)]
struct ReservationInner {
    reserved_uids: HashSet<String>,
    exclusive_gpus: HashMap<String, (String, usize)>,
    shared_gpu_counts: HashMap<String, usize>,
    progress: HashMap<String, LaunchProgressSnapshot>,
    replica_progress: HashMap<String, Vec<LaunchReplicaProgress>>,
    events: HashMap<String, Vec<ModelEventRecord>>,
}

/// Coordinates concurrent launch/terminate reservations, prevents duplicate `model_uid`
/// races, and guarantees automatic rollback via `ReservationGuard` on any launch error.
#[derive(Clone)]
pub struct ResourceCoordinator {
    inner: Arc<Mutex<ReservationInner>>,
}

impl Default for ResourceCoordinator {
    fn default() -> Self {
        Self::new()
    }
}

impl ResourceCoordinator {
    pub fn new() -> Self {
        Self {
            inner: Arc::new(Mutex::new(ReservationInner {
                reserved_uids: HashSet::new(),
                exclusive_gpus: HashMap::new(),
                shared_gpu_counts: HashMap::new(),
                progress: HashMap::new(),
                replica_progress: HashMap::new(),
                events: HashMap::new(),
            })),
        }
    }

    /// Atomically reserve `model_uid` and optional GPU slots. Returns an RAII guard that
    /// rolls back the reservation automatically unless `commit()` is called.
    pub fn try_reserve(
        &self,
        req: ResourceReservationRequest,
    ) -> Result<ReservationGuard, String> {
        let mut st = self.inner.lock().unwrap();
        if st.reserved_uids.contains(&req.model_uid) {
            return Err(format!(
                "Model UID `{}` is already launching or running",
                req.model_uid
            ));
        }
        reserve_gpu_slots(&mut st, &req.model_uid, &req.gpu_indices, req.exclusive_gpu)?;
        st.reserved_uids.insert(req.model_uid.clone());
        st.replica_progress.remove(&req.model_uid);
        st.progress.insert(
            req.model_uid.clone(),
            LaunchProgressSnapshot {
                progress: 0.0,
                status: "LAUNCHING".to_string(),
                message: "Reserved resources and preparing runtime".to_string(),
            },
        );
        st.events
            .entry(req.model_uid.clone())
            .or_default()
            .push(ModelEventRecord {
                event_type: "INFO".to_string(),
                event_ts: now_ts(),
                event_content: format!("Launch requested for {}", req.model_uid),
            });

        Ok(ReservationGuard {
            coordinator: self.clone(),
            model_uid: req.model_uid,
            gpu_indices: req.gpu_indices,
            exclusive_gpu: req.exclusive_gpu,
            committed: false,
        })
    }

    pub fn update_progress(&self, model_uid: &str, progress: f64, status: &str, message: &str) {
        let mut st = self.inner.lock().unwrap();
        st.progress.insert(
            model_uid.to_string(),
            LaunchProgressSnapshot {
                progress: progress.clamp(0.0, 1.0),
                status: status.to_string(),
                message: message.to_string(),
            },
        );
        let stage = match status {
            "ERROR" => "failed",
            "CANCELLED" => "cancelled",
            _ => return,
        };
        if let Some(replicas) = st.replica_progress.get_mut(model_uid) {
            let now = now_ts();
            for replica in replicas {
                replica.set(status, stage, 0.0, Some(message), now);
            }
        }
    }

    pub(crate) fn plan_replica_progress(
        &self,
        model_uid: &str,
        replicas: impl IntoIterator<Item = LaunchReplicaProgress>,
    ) {
        let mut st = self.inner.lock().unwrap();
        let rows = st.replica_progress.entry(model_uid.to_owned()).or_default();
        for replica in replicas {
            rows.retain(|row| row.replica_id != replica.replica_id);
            rows.push(replica);
        }
        rows.sort_by(|a, b| a.replica_model_uid.cmp(&b.replica_model_uid));
    }

    pub(crate) fn mark_replica_progress(
        &self,
        model_uid: &str,
        replica_id: usize,
        status: &str,
        stage: &str,
        progress: f64,
        info: Option<&str>,
    ) {
        if let Some(row) = self.inner.lock().unwrap().replica_progress.get_mut(model_uid)
            .and_then(|rows| rows.iter_mut().find(|row| row.replica_id == replica_id))
        {
            row.set(status, stage, progress, info, now_ts());
        }
    }

    pub(crate) fn report_replica_download(&self, model_uid: &str, replica_id: usize, chunk: &Value) {
        if let Some(row) = self.inner.lock().unwrap().replica_progress.get_mut(model_uid)
            .and_then(|rows| rows.iter_mut().find(|row| row.replica_id == replica_id))
        {
            row.report_download(chunk, now_ts());
        }
    }

    pub(crate) fn remove_replica_progress(&self, model_uid: &str, replica_id: usize) {
        if let Some(rows) = self.inner.lock().unwrap().replica_progress.get_mut(model_uid) {
            rows.retain(|row| row.replica_id != replica_id);
        }
    }

    pub(crate) fn launch_progress_details(&self, model_uid: &str) -> Value {
        let st = self.inner.lock().unwrap();
        progress_details(st.replica_progress.get(model_uid).map(Vec::as_slice).unwrap_or_default())
    }

    pub(crate) fn planned_replica_statuses(
        &self,
        model_uid: &str,
        worker_address: &str,
    ) -> Vec<Value> {
        let state = self.inner.lock().unwrap();
        state
            .replica_progress
            .get(model_uid)
            .into_iter()
            .flatten()
            .map(|replica| replica.public_status(worker_address))
            .collect()
    }

    pub fn record_event(&self, model_uid: &str, event_type: &str, content: impl Into<String>) {
        let mut st = self.inner.lock().unwrap();
        let entry = st.events.entry(model_uid.to_string()).or_default();
        entry.push(ModelEventRecord {
            event_type: event_type.to_string(),
            event_ts: now_ts(),
            event_content: content.into(),
        });
        if entry.len() > 200 {
            let drain = entry.len() - 200;
            entry.drain(0..drain);
        }
    }

    pub fn get_progress(&self, model_uid: &str) -> Option<LaunchProgressSnapshot> {
        self.inner.lock().unwrap().progress.get(model_uid).cloned()
    }

    pub fn get_events(&self, model_uid: &str) -> Vec<ModelEventRecord> {
        self.inner
            .lock()
            .unwrap()
            .events
            .get(model_uid)
            .cloned()
            .unwrap_or_default()
    }

    pub fn release_committed(&self, model_uid: &str, gpu_indices: &[String], exclusive_gpu: bool) {
        let mut st = self.inner.lock().unwrap();
        st.reserved_uids.remove(model_uid);
        st.replica_progress.remove(model_uid);
        release_gpu_slots(&mut st, model_uid, gpu_indices, exclusive_gpu);
    }

    pub fn release_slots_preserving_progress(
        &self,
        model_uid: &str,
        gpu_indices: &[String],
        exclusive_gpu: bool,
    ) {
        let mut st = self.inner.lock().unwrap();
        st.reserved_uids.remove(model_uid);
        release_gpu_slots(&mut st, model_uid, gpu_indices, exclusive_gpu);
    }

    pub fn clear_launch_progress(&self, model_uid: &str) {
        let mut st = self.inner.lock().unwrap();
        st.progress.remove(model_uid);
        st.replica_progress.remove(model_uid);
    }

    pub fn reserve_gpus_for_existing(
        &self,
        model_uid: &str,
        gpu_indices: &[String],
        exclusive_gpu: bool,
    ) -> Result<(), String> {
        let mut st = self.inner.lock().unwrap();
        reserve_gpu_slots(&mut st, model_uid, gpu_indices, exclusive_gpu)
    }

    pub fn release_gpu_slice(&self, model_uid: &str, gpu_indices: &[String], exclusive_gpu: bool) {
        let mut st = self.inner.lock().unwrap();
        release_gpu_slots(&mut st, model_uid, gpu_indices, exclusive_gpu);
    }

    pub fn least_loaded_gpus_with_pending(
        &self,
        host_gpus: &[String],
        count: usize,
        pending_counts: &HashMap<String, usize>,
    ) -> Vec<String> {
        if count == 0 || host_gpus.is_empty() {
            return Vec::new();
        }
        let st = self.inner.lock().unwrap();
        let mut candidates: Vec<(usize, usize, &String)> = host_gpus
            .iter()
            .filter(|g| !st.exclusive_gpus.contains_key(*g))
            .map(|g| {
                let load = st.shared_gpu_counts.get(g).copied().unwrap_or(0)
                    + pending_counts.get(g).copied().unwrap_or(0);
                let ord_idx = g.parse::<usize>().unwrap_or(usize::MAX);
                (load, ord_idx, g)
            })
            .collect();
        candidates.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(b.2)));
        candidates
            .into_iter()
            .take(count)
            .map(|(_, _, g)| g.clone())
            .collect()
    }

    pub fn least_loaded_gpus(&self, host_gpus: &[String], count: usize) -> Vec<String> {
        self.least_loaded_gpus_with_pending(host_gpus, count, &HashMap::new())
    }

    pub fn is_uid_reserved(&self, model_uid: &str) -> bool {
        self.inner.lock().unwrap().reserved_uids.contains(model_uid)
    }

    pub fn is_reserved(&self, model_uid: &str) -> bool {
        self.is_uid_reserved(model_uid)
    }
}

fn reserve_gpu_slots(
    st: &mut ReservationInner,
    model_uid: &str,
    gpu_indices: &[String],
    exclusive_gpu: bool,
) -> Result<(), String> {
    for gpu in gpu_indices {
        if let Some((holder, _)) = st.exclusive_gpus.get(gpu) {
            if holder != model_uid {
                return Err(format!(
                    "GPU `{gpu}` is exclusively reserved by model `{holder}`"
                ));
            }
        }
        if exclusive_gpu && st.shared_gpu_counts.get(gpu).copied().unwrap_or(0) > 0 {
            return Err(format!(
                "GPU `{gpu}` is currently in use by another model; cannot reserve exclusively"
            ));
        }
    }
    for gpu in gpu_indices {
        if exclusive_gpu {
            let (_, count) = st.exclusive_gpus
                .entry(gpu.clone())
                .or_insert_with(|| (model_uid.to_string(), 0));
            *count += 1;
        } else {
            *st.shared_gpu_counts.entry(gpu.clone()).or_insert(0) += 1;
        }
    }
    Ok(())
}

fn release_gpu_slots(
    st: &mut ReservationInner,
    model_uid: &str,
    gpu_indices: &[String],
    exclusive_gpu: bool,
) {
    for gpu in gpu_indices {
        if exclusive_gpu {
            if let Some((holder, count)) = st.exclusive_gpus.get_mut(gpu) {
                if holder == model_uid {
                    *count -= 1;
                    if *count == 0 {
                        st.exclusive_gpus.remove(gpu);
                    }
                }
            }
        } else if let Some(cnt) = st.shared_gpu_counts.get_mut(gpu) {
            if *cnt <= 1 {
                st.shared_gpu_counts.remove(gpu);
            } else {
                *cnt -= 1;
            }
        }
    }
}

/// RAII reservation guard: rolls back `model_uid` and GPU slots automatically on drop if uncommitted.
pub struct ReservationGuard {
    coordinator: ResourceCoordinator,
    model_uid: String,
    gpu_indices: Vec<String>,
    exclusive_gpu: bool,
    committed: bool,
}

impl ReservationGuard {
    pub fn commit(mut self) -> (Vec<String>, bool) {
        self.committed = true;
        (self.gpu_indices.clone(), self.exclusive_gpu)
    }

    pub fn rollback(mut self, status: &str, message: &str, keep_replica_progress: bool) {
        self.committed = true;
        self.coordinator.record_event(
            &self.model_uid,
            "WARNING",
            format!("Rolled back reservation for {}: {message}", self.model_uid),
        );
        self.coordinator
            .update_progress(&self.model_uid, 0.0, status, message);
        if keep_replica_progress {
            self.coordinator.release_slots_preserving_progress(
                &self.model_uid,
                &self.gpu_indices,
                self.exclusive_gpu,
            );
        } else {
            self.coordinator.release_committed(
                &self.model_uid,
                &self.gpu_indices,
                self.exclusive_gpu,
            );
        }
    }
}

impl Drop for ReservationGuard {
    fn drop(&mut self) {
        if !self.committed {
            self.coordinator.record_event(
                &self.model_uid,
                "WARNING",
                format!("Rolled back reservation for {}", self.model_uid),
            );
            self.coordinator.update_progress(
                &self.model_uid,
                0.0,
                "ERROR",
                "Launch failed or cancelled; reservation rolled back",
            );
            self.coordinator.release_committed(
                &self.model_uid,
                &self.gpu_indices,
                self.exclusive_gpu,
            );
        }
    }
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
    fn exclusive_gpu_refcounts_per_replica_and_rollback_preserves_cancelled_and_error_progress() {
        let coord = ResourceCoordinator::default();
        let gpu = vec!["0".to_string()];

        // Exclusive GPU ref-count across two replicas of the same model.
        let g1 = coord
            .try_reserve(ResourceReservationRequest {
                model_uid: "m-excl".into(),
                gpu_indices: gpu.clone(),
                exclusive_gpu: true,
            })
            .unwrap();
        g1.commit();
        coord.reserve_gpus_for_existing("m-excl", &gpu, true).unwrap();

        // Other model is still blocked; removing one replica keeps exclusive lock; removing second frees it.
        assert!(coord.reserve_gpus_for_existing("other", &gpu, false).is_err());
        coord.release_gpu_slice("m-excl", &gpu, true);
        assert!(coord.reserve_gpus_for_existing("other", &gpu, false).is_err());
        coord.release_gpu_slice("m-excl", &gpu, true);
        assert!(coord.reserve_gpus_for_existing("other", &gpu, false).is_ok());

        // Cancel rollback marks CANCELLED (never overwritten to ERROR) and clears UID reservation.
        let g_cancel = coord
            .try_reserve(ResourceReservationRequest {
                model_uid: "m-cancel".into(),
                gpu_indices: vec![],
                exclusive_gpu: false,
            })
            .unwrap();
        g_cancel.rollback("CANCELLED", "Model launch cancelled", false);
        assert_eq!(coord.get_progress("m-cancel").unwrap().status, "CANCELLED");

        // Error rollback with keep_replica_progress preserves replica details until explicit cleanup.
        let g_err = coord
            .try_reserve(ResourceReservationRequest {
                model_uid: "m-err".into(),
                gpu_indices: vec![],
                exclusive_gpu: false,
            })
            .unwrap();
        coord.plan_replica_progress(
            "m-err",
            [LaunchReplicaProgress::starting(0, "m-err-rep0", "m-err-0", &[], 1)],
        );
        g_err.rollback("ERROR", "Model launch failed", true);
        let details = coord.launch_progress_details("m-err");
        assert_eq!(details["stage"], "failed");
        assert_eq!(details["replicas"].as_array().unwrap().len(), 1);
        coord.clear_launch_progress("m-err");
        assert!(coord.get_progress("m-err").is_none());
    }
}
