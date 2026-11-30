use serde::Serialize;
use serde_json::{json, Value};

#[derive(Debug, Clone, Serialize)]
pub(crate) struct LaunchReplicaProgress {
    pub replica_id: usize,
    pub replica_model_uid: String,
    pub status: String,
    pub progress: f64,
    pub stage: String,
    pub info: Option<String>,
    pub updated_at: Option<f64>,
    pub download_files: Vec<Value>,
    #[serde(skip)]
    pub created_ts: i64,
    #[serde(skip)]
    pub replica_uid: String,
    #[serde(skip)]
    pub gpu_idx: Vec<String>,
}

impl LaunchReplicaProgress {
    pub fn starting(
        replica_id: usize,
        replica_model_uid: &str,
        replica_uid: &str,
        gpu_idx: &[String],
        created_ts: i64,
    ) -> Self {
        Self {
            replica_id,
            replica_model_uid: replica_model_uid.to_owned(),
            status: "CREATING".into(),
            progress: 0.0,
            stage: "launching".into(),
            info: None,
            updated_at: None,
            download_files: Vec::new(),
            created_ts,
            replica_uid: replica_uid.to_owned(),
            gpu_idx: gpu_idx.to_vec(),
        }
    }

    pub fn public_status(&self, worker_address: &str) -> Value {
        let model_state = match self.status.as_str() {
            "CREATING" => "registering",
            "LOADING" => "loading",
            "READY" => "ready",
            "ERROR" => "error",
            _ => "",
        };
        json!({
            "replica_id": self.replica_id,
            "replica_model_uid": self.replica_model_uid,
            "replica_uid": self.replica_uid,
            "worker_address": worker_address,
            "model_address": null,
            "status": self.status,
            "model_state": model_state,
            "created_ts": self.created_ts,
            "error_message": self.info.as_ref().filter(|_| self.status == "ERROR"),
            "gpu_idx": self.gpu_idx,
            "accelerators": self.gpu_idx,
            "pid": null,
        })
    }

    pub fn set(
        &mut self,
        status: &str,
        stage: &str,
        progress: f64,
        info: Option<&str>,
        now: f64,
    ) {
        self.status = status.into();
        self.stage = stage.into();
        self.progress = progress;
        self.info = info.map(str::to_owned);
        self.updated_at = Some(now);
        if stage != "downloading" {
            self.download_files.clear();
        }
    }

    pub fn report_download(&mut self, chunk: &Value, now: f64) {
        let Some(files) = chunk.get("download_files").and_then(Value::as_array) else {
            return;
        };
        let progress = chunk.get("progress").and_then(Value::as_f64).unwrap_or(0.0);
        if chunk.get("stage").and_then(Value::as_str) == Some("loading") {
            self.set("LOADING", "loading", progress.clamp(0.0, 0.99), None, now);
            return;
        }
        self.set("CREATING", "downloading", progress.clamp(0.0, 0.99), None, now);
        self.download_files = files.iter().filter_map(Value::as_object).map(|file| {
            let mut file = file.clone();
            file.insert("replica_id".into(), json!(self.replica_id));
            file.insert("replica_model_uid".into(), json!(self.replica_model_uid));
            file.insert("status".into(), json!(self.status));
            Value::Object(file)
        }).collect();
    }
}

pub(crate) fn progress_details(replicas: &[LaunchReplicaProgress]) -> Value {
    let stage = ["failed", "downloading", "loading", "cancelled", "launching", "completed"]
        .into_iter()
        .find(|stage| replicas.iter().any(|replica| replica.stage == *stage))
        .unwrap_or("pending");
    let progress = if replicas.is_empty() { 0.0 } else {
        replicas.iter().map(|replica| replica.progress).sum::<f64>() / replicas.len() as f64
    };
    let download_files: Vec<_> = replicas.iter().flat_map(|replica| &replica.download_files).collect();
    json!({
        "progress": progress,
        "stage": stage,
        "download_files": download_files,
        "replicas": replicas,
    })
}
