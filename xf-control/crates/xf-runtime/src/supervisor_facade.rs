use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use xf_protocol::HelloPayload;

use crate::dual_channel_session::{DualChannelSession, ReplicaStartOptions, RuntimeError};

#[derive(Debug, Clone)]
pub struct ReplicaSummary {
    pub runtime_id: String,
    pub generation: u64,
    pub child_pid: u32,
    pub hello: HelloPayload,
}

/// Public supervisor facade coordinating generation allocation and active replica sessions.
pub struct RuntimeSupervisor {
    generation_counter: AtomicU64,
    replicas: Mutex<HashMap<String, ReplicaSummary>>,
}

impl Default for RuntimeSupervisor {
    fn default() -> Self {
        Self::new()
    }
}

impl RuntimeSupervisor {
    pub fn new() -> Self {
        Self {
            generation_counter: AtomicU64::new(1),
            replicas: Mutex::new(HashMap::new()),
        }
    }

    pub fn next_generation(&self) -> u64 {
        self.generation_counter.fetch_add(1, Ordering::Relaxed)
    }

    pub async fn launch_session(
        &self,
        mut opts: ReplicaStartOptions,
    ) -> Result<DualChannelSession, RuntimeError> {
        if opts.generation == 0 {
            opts.generation = self.next_generation();
        }
        let session = DualChannelSession::start(opts).await?;
        let summary = ReplicaSummary {
            runtime_id: session.runtime_id().to_string(),
            generation: session.generation(),
            child_pid: session.child_pid(),
            hello: session.hello_report().clone(),
        };
        self.replicas
            .lock()
            .unwrap()
            .insert(summary.runtime_id.clone(), summary);
        Ok(session)
    }

    pub fn unregister(&self, runtime_id: &str) {
        self.replicas.lock().unwrap().remove(runtime_id);
    }

    pub fn list_replicas(&self) -> Vec<ReplicaSummary> {
        self.replicas.lock().unwrap().values().cloned().collect()
    }
}
