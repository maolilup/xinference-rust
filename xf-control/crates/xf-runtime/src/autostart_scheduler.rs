use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};
use tokio::sync::Notify;
use xf_store::{AutostartModelRecord, LaunchHistoryStore};

use crate::replica_supervisor::{LaunchModelRequest, ReplicaSupervisor};

#[derive(Debug, Clone)]
struct AutostartEntryState {
    model_uid: String,
    status: String,
    attempts: i64,
    last_attempt_ts: Option<f64>,
    last_started_ts: Option<f64>,
    last_error: Option<String>,
    message: Option<String>,
}

impl AutostartEntryState {
    fn new(model_uid: &str) -> Self {
        Self {
            model_uid: model_uid.to_string(),
            status: "idle".to_string(),
            attempts: 0,
            last_attempt_ts: None,
            last_started_ts: None,
            last_error: None,
            message: None,
        }
    }

    fn to_json(&self, instance_status: Option<&str>) -> Value {
        let mut val = json!({
            "model_uid": self.model_uid,
            "status": self.status,
            "attempts": self.attempts,
            "last_attempt_ts": self.last_attempt_ts,
            "last_started_ts": self.last_started_ts,
            "last_error": self.last_error,
            "message": self.message,
        });
        if let Some(inst) = instance_status {
            if let Some(obj) = val.as_object_mut() {
                obj.insert("instance_status".into(), json!(inst));
            }
        }
        val
    }
}

/// Schedules enabled persisted `launch_history` autostart entries sequentially on startup
/// and whenever `POST /v1/autostart/models` updates entries, matching `supervisor.py#L1283`.
pub struct AutostartScheduler {
    supervisor: Arc<ReplicaSupervisor>,
    history: Arc<LaunchHistoryStore>,
    wakeup: Arc<Notify>,
    states: Mutex<HashMap<String, AutostartEntryState>>,
    run_lock: Arc<tokio::sync::Mutex<()>>,
}

impl AutostartScheduler {
    pub fn new(supervisor: Arc<ReplicaSupervisor>, history: Arc<LaunchHistoryStore>) -> Self {
        Self {
            supervisor,
            history,
            wakeup: Arc::new(Notify::new()),
            states: Mutex::new(HashMap::new()),
            run_lock: Arc::new(tokio::sync::Mutex::new(())),
        }
    }

    /// Notify background scheduler to re-evaluate enabled autostart records.
    pub fn trigger(&self) {
        self.wakeup.notify_one();
    }

    pub fn on_configuration_changed(&self, model_uid: &str) {
        self.states.lock().unwrap().remove(model_uid);
        self.trigger();
    }

    /// Spawn the background autostart reconciliation loop (for `xf-server` runtime and explicit autostart tests).
    pub fn spawn_background(self: &Arc<Self>) -> tokio::task::JoinHandle<()> {
        let this = Arc::clone(self);
        tokio::spawn(async move {
            loop {
                let next_retry = this.run_once().await;
                match next_retry {
                    Some(delay) => {
                        tokio::select! {
                            _ = this.wakeup.notified() => {}
                            _ = tokio::time::sleep(delay) => {}
                        }
                    }
                    None => {
                        this.wakeup.notified().await;
                    }
                }
            }
        })
    }

    /// Run one sequential pass over enabled autostart models and return earliest retry delay if any.
    pub async fn run_once(&self) -> Option<Duration> {
        let _guard = self.run_lock.lock().await;
        let records = match self.history.list_autostart_models_raw() {
            Ok(v) => v,
            Err(e) => {
                tracing::warn!("AutostartScheduler failed to read launch_history: {e}");
                return Some(Duration::from_secs(10));
            }
        };

        let mut min_retry: Option<Duration> = None;
        for rec in records {
            if !rec.enabled {
                continue;
            }
            let uid = rec
                .launch
                .get("model_uid")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .or_else(|| rec.launch.get("model_name").and_then(Value::as_str))
                .unwrap_or("")
                .to_string();
            if uid.is_empty() {
                continue;
            }

            if let Some(inst_status) = self.supervisor.instance_status(&uid) {
                if matches!(inst_status.as_str(), "READY" | "WARM" | "COLD") {
                    let mut guard = self.states.lock().unwrap();
                    let st = guard
                        .entry(uid.clone())
                        .or_insert_with(|| AutostartEntryState::new(&uid));
                    st.status = "active".to_string();
                    st.attempts = 0;
                    st.last_error = None;
                    st.message = (inst_status != "READY")
                        .then(|| format!("Model is sleeping ({inst_status})"));
                    continue;
                }
                if matches!(inst_status.as_str(), "CREATING" | "LOADING" | "CANCELLING") {
                    let mut guard = self.states.lock().unwrap();
                    let st = guard
                        .entry(uid.clone())
                        .or_insert_with(|| AutostartEntryState::new(&uid));
                    st.status = "waiting_model".to_string();
                    st.message = Some(format!("Model is currently {inst_status}"));
                    let wait = Duration::from_secs(rec.retry_interval_seconds.max(1) as u64);
                    min_retry = Some(min_retry.map_or(wait, |cur| cur.min(wait)));
                    continue;
                }
            }

            let now = now_ts();
            let (attempts_so_far, last_attempt_ts) = {
                let guard = self.states.lock().unwrap();
                guard
                    .get(&uid)
                    .map(|s| (s.attempts, s.last_attempt_ts))
                    .unwrap_or((0, None))
            };
            if attempts_so_far >= rec.max_retries {
                let mut guard = self.states.lock().unwrap();
                let st = guard
                    .entry(uid.clone())
                    .or_insert_with(|| AutostartEntryState::new(&uid));
                st.status = "error".to_string();
                st.message = Some("Autostart retry limit reached.".to_string());
                continue;
            }
            let interval_secs = rec.retry_interval_seconds.max(1) as f64;
            if let Some(last_ts) = last_attempt_ts {
                let elapsed = (now - last_ts).max(0.0);
                if elapsed < interval_secs {
                    let remain = Duration::from_secs_f64((interval_secs - elapsed).max(0.1));
                    min_retry = Some(min_retry.map_or(remain, |cur| cur.min(remain)));
                    continue;
                }
            }

            let req = match LaunchModelRequest::from_json_value(&rec.launch) {
                Ok(r) => r,
                Err(msg) => {
                    let mut guard = self.states.lock().unwrap();
                    let st = guard
                        .entry(uid.clone())
                        .or_insert_with(|| AutostartEntryState::new(&uid));
                    st.status = "error".to_string();
                    st.attempts = rec.max_retries;
                    st.last_attempt_ts = Some(now);
                    st.last_error = Some(msg.clone());
                    st.message = Some(msg);
                    continue;
                }
            };

            {
                let mut guard = self.states.lock().unwrap();
                let st = guard
                    .entry(uid.clone())
                    .or_insert_with(|| AutostartEntryState::new(&uid));
                st.status = "launching".to_string();
                st.attempts += 1;
                st.last_attempt_ts = Some(now);
                st.message = Some("Launching autostart model".to_string());
            }

            let restore_on_demand = req
                .idle_sleep
                .as_ref()
                .is_some_and(|p| p.enabled && p.restore_on_demand);
            let launch_res = if restore_on_demand {
                self.supervisor.register_cold_model(req).await
            } else {
                self.supervisor.start_launch_model(req, true).await
            };
            match launch_res {
                Ok(_) => {
                    let mut guard = self.states.lock().unwrap();
                    let Some(st) = guard.get_mut(&uid) else {
                        continue;
                    };
                    st.status = "active".to_string();
                    st.attempts = 0;
                    st.last_started_ts = Some(now_ts());
                    st.last_error = None;
                    st.message = restore_on_demand
                        .then(|| "Restored as COLD (on-demand)".to_string());
                }
                Err(err) => {
                    tracing::warn!(model_uid = ?uid, error_kind = err.diagnostic_kind(), "Autostart launch failed");
                    let err_str = err.to_string();
                    let reached_limit = {
                        let mut guard = self.states.lock().unwrap();
                        let Some(st) = guard.get_mut(&uid) else {
                            continue;
                        };
                        st.status = "error".to_string();
                        st.last_error = Some(err_str.clone());
                        st.message = if st.attempts >= rec.max_retries {
                            Some("Autostart retry limit reached.".to_string())
                        } else {
                            Some(err_str)
                        };
                        st.attempts >= rec.max_retries
                    };
                    if !reached_limit {
                        let wait = Duration::from_secs(rec.retry_interval_seconds.max(1) as u64);
                        min_retry = Some(min_retry.map_or(wait, |cur| cur.min(wait)));
                    }
                }
            }
        }
        min_retry
    }

    pub fn decorate_autostart_models(
        &self,
        mut records: Vec<AutostartModelRecord>,
    ) -> Vec<AutostartModelRecord> {
        let guard = self.states.lock().unwrap();
        for rec in &mut records {
            let uid = rec
                .launch
                .get("model_uid")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let inst = if uid.is_empty() {
                None
            } else {
                self.supervisor.instance_status(&uid)
            };
            if let Some(st) = guard.get(&uid) {
                rec.state = st.to_json(inst.as_deref());
            } else if let Some(ref inst_status) = inst {
                let mut tmp = AutostartEntryState::new(&uid);
                if inst_status == "READY" {
                    tmp.status = "active".to_string();
                }
                rec.state = tmp.to_json(Some(inst_status));
            }
        }
        records
    }
}

fn now_ts() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}
