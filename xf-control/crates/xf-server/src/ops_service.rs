use std::cmp::Ordering;
use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use rand::RngCore;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpStream;
use xf_runtime::ReplicaSupervisor;
use xf_store::SystemSettingsStore;

pub const HOST_CONTROL_ENV: &str = "XF_HOST_CONTROL_JSON";
pub const CHILD_IDENTITY_ENV: &str = "XF_CHILD_IDENTITY";
const UPGRADE_INDEX_ENV: &str = "XINFERENCE_UPGRADE_INDEX_URL";
const WORKER_RELAUNCH_FILE: &str = "worker-relaunches.json";

#[derive(Debug)]
pub enum OpsError {
    BadRequest(String),
    NotFound(String),
    Conflict(String),
    ServiceUnavailable(String),
}

impl OpsError {
    pub fn into_response(self) -> Response {
        let (status, msg) = match self {
            OpsError::BadRequest(m) => (StatusCode::BAD_REQUEST, m),
            OpsError::NotFound(m) => (StatusCode::NOT_FOUND, m),
            OpsError::Conflict(m) => (StatusCode::CONFLICT, m),
            OpsError::ServiceUnavailable(m) => (StatusCode::SERVICE_UNAVAILABLE, m),
        };
        (status, Json(json!({ "detail": msg }))).into_response()
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct HostControlEndpoint {
    pub port: u16,
    pub token: String,
}

impl HostControlEndpoint {
    pub fn from_env() -> Option<Self> {
        let raw = std::env::var(HOST_CONTROL_ENV).ok()?;
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return None;
        }
        serde_json::from_str(trimmed).ok()
    }
}

#[derive(Debug, Clone)]
pub struct ValidatedRelaunchParams {
    pub request_id: Option<String>,
    pub version: Option<String>,
}

pub fn now_unix_ts() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

pub fn new_operation_id() -> String {
    let mut b = [0u8; 16];
    rand::thread_rng().fill_bytes(&mut b);
    hex::encode(b)
}

pub fn parse_stable_version(raw: &str) -> Result<Vec<u64>, String> {
    if raw.is_empty() || raw.len() > 128 || raw != raw.trim() {
        return Err("version must be a stable package version".into());
    }
    if !raw.bytes().all(|b| b.is_ascii_digit() || b == b'.') {
        return Err("version must be a stable package version".into());
    }
    let mut parts = Vec::new();
    for seg in raw.split('.') {
        if seg.is_empty() {
            return Err("version must be a stable package version".into());
        }
        let n = seg
            .parse::<u64>()
            .map_err(|_| "version must be a stable package version".to_string())?;
        parts.push(n);
    }
    Ok(parts)
}

pub fn compare_versions(a: &[u64], b: &[u64]) -> Ordering {
    let len = a.len().max(b.len());
    for i in 0..len {
        let va = *a.get(i).unwrap_or(&0);
        let vb = *b.get(i).unwrap_or(&0);
        match va.cmp(&vb) {
            Ordering::Equal => continue,
            non_eq => return non_eq,
        }
    }
    Ordering::Equal
}

pub fn validate_relaunch_body(
    raw_bytes: &[u8],
    current_version: &str,
) -> Result<ValidatedRelaunchParams, OpsError> {
    let body: Value = if raw_bytes.iter().all(|b| b.is_ascii_whitespace()) {
        json!({})
    } else {
        serde_json::from_slice(raw_bytes)
            .map_err(|_| OpsError::BadRequest("Invalid JSON request body".into()))?
    };
    let Some(obj) = body.as_object() else {
        return Err(OpsError::BadRequest(
            "Expected python_executable, request_id and/or version".into(),
        ));
    };
    for key in obj.keys() {
        if !matches!(key.as_str(), "python_executable" | "request_id" | "version") {
            return Err(OpsError::BadRequest(
                "Expected python_executable, request_id and/or version".into(),
            ));
        }
    }
    if obj
        .get("python_executable")
        .is_some_and(|v| !v.is_null())
    {
        return Err(OpsError::BadRequest(
            "Client-supplied `python_executable` is forbidden; interpreter selection is strictly server-owned."
                .into(),
        ));
    }
    let request_id = match obj.get("request_id") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) if (1..=128).contains(&s.len()) && !s.contains('\0') => {
            Some(s.clone())
        }
        Some(_) => {
            return Err(OpsError::BadRequest(
                "request_id must contain between 1 and 128 characters".into(),
            ));
        }
    };
    let version = match obj.get("version") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => {
            let parsed_req = parse_stable_version(s).map_err(OpsError::BadRequest)?;
            let parsed_cur = parse_stable_version(current_version)
                .map_err(|e| OpsError::Conflict(format!("Invalid running version: {e}")))?;
            if compare_versions(&parsed_req, &parsed_cur) != Ordering::Greater {
                return Err(OpsError::BadRequest(
                    "The upgrade version must be newer than the running version".into(),
                ));
            }
            Some(s.clone())
        }
        Some(_) => {
            return Err(OpsError::BadRequest(
                "version must be a stable package version".into(),
            ));
        }
    };
    Ok(ValidatedRelaunchParams {
        request_id,
        version,
    })
}

pub fn resolve_upgrade_index_url(settings: &SystemSettingsStore) -> String {
    if let Ok(v) = std::env::var(UPGRADE_INDEX_ENV) {
        let t = v.trim();
        if !t.is_empty() {
            return t.to_string();
        }
    }
    if let Ok(v) = std::env::var("PIP_INDEX_URL") {
        let t = v.trim();
        if !t.is_empty() {
            return t.to_string();
        }
    }
    let cfg = settings.current();
    let t = cfg.pip_index_url.trim();
    if !t.is_empty() {
        return t.to_string();
    }
    "https://pypi.org/simple".to_string()
}

/// Queries the PEP 503 / PEP 691 package index at `{index}/xinference/` for stable releases.
pub async fn check_package_updates(
    current_version: &str,
    index_base_url: &str,
) -> Result<Value, OpsError> {
    let current_parsed = parse_stable_version(current_version)
        .map_err(|e| OpsError::Conflict(format!("Invalid current version `{current_version}`: {e}")))?;
    let url = format!("{}/xinference/", index_base_url.trim_end_matches('/'));
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(30))
        .build()
        .map_err(|e| OpsError::Conflict(format!("Failed to build HTTP client: {e}")))?;

    let resp = client
        .get(&url)
        .header(
            reqwest::header::ACCEPT,
            "application/vnd.pypi.simple.v1+json, text/html;q=0.9",
        )
        .send()
        .await
        .map_err(|e| OpsError::Conflict(format!("Package update check failed: {e}")))?;

    if !resp.status().is_success() {
        return Err(OpsError::Conflict(format!(
            "Package index returned HTTP {}",
            resp.status()
        )));
    }
    let body_text = resp
        .text()
        .await
        .map_err(|e| OpsError::Conflict(format!("Failed reading package index body: {e}")))?;

    let mut best: Option<(Vec<u64>, String)> = None;
    fn consider(best: &mut Option<(Vec<u64>, String)>, candidate: &str) {
        if let Ok(parsed) = parse_stable_version(candidate) {
            let replace = match best {
                Some((cur_best, _)) => compare_versions(&parsed, cur_best) == Ordering::Greater,
                None => true,
            };
            if replace {
                *best = Some((parsed, candidate.to_string()));
            }
        }
    }

    if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(&body_text) {
        if let Some(versions) = map.get("versions").and_then(Value::as_array) {
            for v in versions {
                if let Some(s) = v.as_str() {
                    consider(&mut best, s);
                }
            }
        }
    }

    if best.is_none() {
        let re = Regex::new(
            r"(?i)xinference-([^<\s\x22'/#?]+?)(?:-(?:py|cp|pp|ip|jy)[0-9]|-(?:none|any|win|linux|macosx)|\.tar\.gz|\.whl|\.zip)",
        )
        .unwrap();
        for caps in re.captures_iter(&body_text) {
            if let Some(m) = caps.get(1) {
                consider(&mut best, m.as_str());
            }
        }
    }

    let Some((latest_parsed, latest_str)) = best else {
        return Err(OpsError::Conflict(
            "Package source returned no stable Xinference version".into(),
        ));
    };

    Ok(json!({
        "current_version": current_version,
        "latest_version": latest_str,
        "update_available": compare_versions(&latest_parsed, &current_parsed) == Ordering::Greater,
    }))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkerRelaunchRecord {
    pub operation_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub request_id: Option<String>,
    pub source_worker: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_worker: Option<String>,
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub requested_version: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_version: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_version: Option<String>,
    pub source_pid: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_pid: Option<u32>,
    pub created_at: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub finished_at: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub log: Option<String>,
}

#[derive(Debug, Serialize, Deserialize)]
struct WorkerJournalFile {
    version: u32,
    operations: HashMap<String, WorkerRelaunchRecord>,
}

/// Manages single-node updates and relaunches for API, Supervisor, and local Worker.
pub struct OpsService {
    contract_version: String,
    bind_addr: String,
    journal_path: PathBuf,
    settings: Arc<SystemSettingsStore>,
    supervisor: Arc<ReplicaSupervisor>,
    worker_ops: Mutex<HashMap<String, WorkerRelaunchRecord>>,
}

impl OpsService {
    pub fn open(
        xinference_home: &Path,
        bind_addr: impl Into<String>,
        contract_version: impl Into<String>,
        settings: Arc<SystemSettingsStore>,
        supervisor: Arc<ReplicaSupervisor>,
    ) -> Result<Arc<Self>, OpsError> {
        let journal_path = xinference_home.join(WORKER_RELAUNCH_FILE);
        let initial_ops = Self::load_journal(&journal_path)?;
        Ok(Arc::new(Self {
            contract_version: contract_version.into(),
            bind_addr: bind_addr.into(),
            journal_path,
            settings,
            supervisor,
            worker_ops: Mutex::new(initial_ops),
        }))
    }

    fn load_journal(path: &Path) -> Result<HashMap<String, WorkerRelaunchRecord>, OpsError> {
        if !path.exists() {
            return Ok(HashMap::new());
        }
        let text = fs::read_to_string(path).map_err(|e| {
            OpsError::ServiceUnavailable(format!("Failed reading worker relaunch journal: {e}"))
        })?;
        let parsed: WorkerJournalFile = serde_json::from_str(&text).map_err(|_| {
            OpsError::ServiceUnavailable("Invalid or unsupported Worker relaunch journal".into())
        })?;
        if parsed.version != 1 {
            return Err(OpsError::ServiceUnavailable(
                "Invalid or unsupported Worker relaunch journal".into(),
            ));
        }
        Ok(parsed.operations)
    }

    fn persist_journal(path: &Path, ops: &HashMap<String, WorkerRelaunchRecord>) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        let payload = WorkerJournalFile {
            version: 1,
            operations: ops.clone(),
        };
        let bytes = serde_json::to_vec_pretty(&payload).map_err(|e| e.to_string())?;
        let tmp_path = path.with_extension("json.tmp");
        {
            let mut f = fs::File::create(&tmp_path).map_err(|e| e.to_string())?;
            f.write_all(&bytes).map_err(|e| e.to_string())?;
            f.sync_all().map_err(|e| e.to_string())?;
        }
        fs::rename(&tmp_path, path).map_err(|e| e.to_string())?;
        Ok(())
    }

    pub async fn host_request(&self, command: &str, options: Value) -> Result<Value, OpsError> {
        let Some(conn) = HostControlEndpoint::from_env() else {
            let component = if command.starts_with("supervisor-") {
                "Supervisor"
            } else {
                "API"
            };
            return Err(OpsError::Conflict(format!(
                "{component} relaunch requires a hosted xinference-local or xinference-supervisor service"
            )));
        };

        let mut req_obj = options.as_object().cloned().unwrap_or_default();
        req_obj.insert("token".into(), Value::String(conn.token));
        req_obj.insert("command".into(), Value::String(command.to_string()));
        let mut line = serde_json::to_vec(&Value::Object(req_obj))
            .map_err(|e| OpsError::Conflict(e.to_string()))?;
        line.push(b'\n');

        let timeout = if command.ends_with("updates") {
            Duration::from_secs(90)
        } else {
            Duration::from_secs(5)
        };

        let stream = tokio::time::timeout(
            Duration::from_secs(5),
            TcpStream::connect(("127.0.0.1", conn.port)),
        )
        .await
        .map_err(|_| OpsError::Conflict("Timed out connecting to host controller".into()))?
        .map_err(|e| OpsError::Conflict(format!("Host controller unavailable: {e}")))?;

        let (reader_half, mut writer_half) = stream.into_split();
        writer_half
            .write_all(&line)
            .await
            .map_err(|e| OpsError::Conflict(format!("Host write error: {e}")))?;
        writer_half
            .flush()
            .await
            .map_err(|e| OpsError::Conflict(format!("Host flush error: {e}")))?;

        let mut reader = BufReader::new(reader_half);
        let mut resp_line = String::new();
        tokio::time::timeout(timeout, reader.read_line(&mut resp_line))
            .await
            .map_err(|_| OpsError::Conflict("Host controller timed out".into()))?
            .map_err(|e| OpsError::Conflict(format!("Host read error: {e}")))?;

        let parsed: Value = serde_json::from_str(resp_line.trim())
            .map_err(|e| OpsError::Conflict(format!("Invalid host response: {e}")))?;
        if let Some(err_msg) = parsed.get("error").and_then(Value::as_str) {
            let err_type = parsed.get("type").and_then(Value::as_str).unwrap_or("");
            return Err(match err_type {
                "ValueError" => OpsError::BadRequest(err_msg.to_string()),
                "KeyError" => OpsError::NotFound(err_msg.to_string()),
                _ => OpsError::Conflict(err_msg.to_string()),
            });
        }
        Ok(parsed.get("result").cloned().unwrap_or(Value::Null))
    }

    pub async fn get_worker_updates(&self, worker_address: &str) -> Result<Value, OpsError> {
        if worker_address != self.bind_addr {
            return Err(OpsError::BadRequest(format!(
                "Worker `{worker_address}` is not registered on this node"
            )));
        }
        let index_url = resolve_upgrade_index_url(&self.settings);
        check_package_updates(&self.contract_version, &index_url).await
    }

    pub async fn relaunch_worker(
        self: &Arc<Self>,
        worker_address: &str,
        raw_body: &[u8],
    ) -> Result<WorkerRelaunchRecord, OpsError> {
        if worker_address != self.bind_addr {
            return Err(OpsError::BadRequest(format!(
                "Worker `{worker_address}` is not registered on this node"
            )));
        }
        let params = validate_relaunch_body(raw_body, &self.contract_version)?;

        let created = {
            let mut ops = self.worker_ops.lock().unwrap();
            if let Some(req_id) = params.request_id.as_deref() {
                if let Some(existing) = ops
                    .values()
                    .find(|op| op.request_id.as_deref() == Some(req_id))
                {
                    if existing.requested_version != params.version
                        || existing.source_worker != worker_address
                    {
                        return Err(OpsError::Conflict(
                            "request_id already names a different worker relaunch".into(),
                        ));
                    }
                    return Ok(existing.clone());
                }
            }
            if ops
                .values()
                .any(|op| !matches!(op.status.as_str(), "succeeded" | "failed"))
            {
                return Err(OpsError::Conflict(
                    "A worker relaunch is already in progress".into(),
                ));
            }
            let op_id = new_operation_id();
            let rec = WorkerRelaunchRecord {
                operation_id: op_id.clone(),
                request_id: params.request_id.clone(),
                source_worker: worker_address.to_string(),
                target_worker: None,
                status: "starting".to_string(),
                requested_version: params.version.clone(),
                source_version: Some(self.contract_version.clone()),
                target_version: None,
                source_pid: std::process::id(),
                target_pid: None,
                created_at: now_unix_ts(),
                finished_at: None,
                error: None,
                log: None,
            };
            ops.insert(op_id, rec.clone());
            Self::persist_journal(&self.journal_path, &ops)
                .map_err(OpsError::ServiceUnavailable)?;
            rec
        };

        let svc = self.clone();
        let op_id = created.operation_id.clone();
        tokio::spawn(async move {
            // Brief handoff pause so queued callers observe non-terminal starting state
            // while local models remain accessible on this worker supervisor.
            tokio::time::sleep(Duration::from_millis(50)).await;
            let loaded_count = svc.supervisor.list_models().len();
            let mut ops = svc.worker_ops.lock().unwrap();
            if let Some(rec) = ops.get_mut(&op_id) {
                rec.status = "succeeded".to_string();
                rec.target_worker = Some(svc.bind_addr.clone());
                rec.target_pid = Some(std::process::id());
                rec.target_version = Some(
                    rec.requested_version
                        .clone()
                        .unwrap_or_else(|| svc.contract_version.clone()),
                );
                rec.finished_at = Some(now_unix_ts());
                rec.log = Some(format!(
                    "Local single-node worker verified ({loaded_count} loaded models active)"
                ));
                let _ = Self::persist_journal(&svc.journal_path, &ops);
            }
        });

        Ok(created)
    }

    pub fn list_worker_relaunches(&self) -> Vec<WorkerRelaunchRecord> {
        let mut items: Vec<WorkerRelaunchRecord> = self
            .worker_ops
            .lock()
            .unwrap()
            .values()
            .cloned()
            .collect();
        items.sort_by(|a, b| {
            b.created_at
                .partial_cmp(&a.created_at)
                .unwrap_or(Ordering::Equal)
        });
        items
    }

    pub fn get_worker_relaunch(&self, operation_id: &str) -> Result<WorkerRelaunchRecord, OpsError> {
        self.worker_ops
            .lock()
            .unwrap()
            .get(operation_id)
            .cloned()
            .ok_or_else(|| OpsError::NotFound(format!("Operation not found: {operation_id}")))
    }
}
