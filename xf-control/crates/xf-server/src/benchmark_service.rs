use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use chrono::Utc;
use rand::RngCore;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::Command;
use tokio::sync::{watch, Mutex as AsyncMutex};
use tokio::task::JoinHandle;

pub const BENCHMARK_TIMEOUT_SECONDS: u64 = 3600;
const ACTIVE_STATES: &[&str] = &["queued", "running"];

#[derive(Debug)]
pub enum BenchmarkError {
    BadRequest(String),
    Unprocessable(String),
    NotFound(String),
    Conflict(String),
    ServiceUnavailable(String),
    Internal(String),
}

impl BenchmarkError {
    pub fn into_response(self) -> Response {
        let (status, msg) = match self {
            BenchmarkError::BadRequest(m) => (StatusCode::BAD_REQUEST, m),
            BenchmarkError::Unprocessable(m) => (StatusCode::UNPROCESSABLE_ENTITY, m),
            BenchmarkError::NotFound(m) => (StatusCode::NOT_FOUND, m),
            BenchmarkError::Conflict(m) => (StatusCode::CONFLICT, m),
            BenchmarkError::ServiceUnavailable(m) => (StatusCode::SERVICE_UNAVAILABLE, m),
            BenchmarkError::Internal(m) => (StatusCode::INTERNAL_SERVER_ERROR, m),
        };
        (status, Json(json!({ "detail": msg }))).into_response()
    }
}

fn default_runner() -> String {
    "xinference".to_string()
}
fn default_input_tokens() -> i64 {
    256
}
fn default_output_tokens() -> i64 {
    128
}
fn default_concurrency() -> Vec<i64> {
    vec![1, 4, 16]
}
fn default_requests() -> i64 {
    100
}
fn default_warmup() -> i64 {
    3
}
fn default_seed() -> i64 {
    42
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BenchmarkConfig {
    pub model_uid: String,
    #[serde(default)]
    pub name: String,
    #[serde(default = "default_runner")]
    pub runner: String,
    #[serde(default = "default_input_tokens")]
    pub input_tokens: i64,
    #[serde(default = "default_output_tokens")]
    pub output_tokens: i64,
    #[serde(default = "default_concurrency")]
    pub concurrency: Vec<i64>,
    #[serde(default = "default_requests")]
    pub requests: i64,
    #[serde(default = "default_warmup")]
    pub warmup: i64,
    #[serde(default = "default_seed")]
    pub seed: i64,
}

impl BenchmarkConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.model_uid.is_empty() || self.model_uid.len() > 256 {
            return Err("model_uid must have length between 1 and 256".into());
        }
        if self.name.len() > 128 {
            return Err("name must be at most 128 characters".into());
        }
        if self.runner != "xinference" {
            return Err("Unsupported benchmark runner".into());
        }
        if !(16..=32768).contains(&self.input_tokens) {
            return Err("input_tokens must be between 16 and 32768".into());
        }
        if !(1..=8192).contains(&self.output_tokens) {
            return Err("output_tokens must be between 1 and 8192".into());
        }
        if self.concurrency.is_empty() || self.concurrency.len() > 10 {
            return Err("concurrency must contain between 1 and 10 points".into());
        }
        let mut seen = HashSet::new();
        for &c in &self.concurrency {
            if !(1..=256).contains(&c) {
                return Err("Concurrency must contain integers between 1 and 256".into());
            }
            if !seen.insert(c) {
                return Err("Concurrency points must be unique".into());
            }
        }
        if !(1..=5000).contains(&self.requests) {
            return Err("requests must be between 1 and 5000".into());
        }
        let max_conc = *self.concurrency.iter().max().unwrap_or(&1);
        if max_conc > self.requests {
            return Err("Requests per point must be at least the maximum concurrency".into());
        }
        if !(0..=10).contains(&self.warmup) {
            return Err("warmup must be between 0 and 10".into());
        }
        if !(0..=i32::MAX as i64).contains(&self.seed) {
            return Err("seed must be between 0 and 2**31 - 1".into());
        }
        Ok(())
    }
}

fn now_iso() -> String {
    Utc::now().to_rfc3339()
}

fn new_job_id() -> String {
    let mut b = [0u8; 16];
    rand::thread_rng().fill_bytes(&mut b);
    hex::encode(b)
}

fn default_runner_capabilities() -> Value {
    json!({
        "name": "xinference",
        "version": "1",
        "metrics_version": "1",
        "load_modes": ["concurrency"],
        "datasets": ["random"],
        "metrics": [
            "latency_ms",
            "ttft_ms",
            "tpot_ms",
            "itl_ms",
            "request_throughput",
            "input_throughput",
            "output_throughput"
        ],
    })
}

fn redact_job(mut job: Value, raw: bool) -> Value {
    if !raw {
        if let Some(results) = job.get_mut("results").and_then(Value::as_array_mut) {
            for stage in results {
                if let Some(obj) = stage.as_object_mut() {
                    obj.remove("raw_requests");
                }
            }
        }
    }
    job
}

fn venv_python_path(venv: &Path) -> PathBuf {
    if cfg!(windows) {
        let scripts = venv.join("Scripts").join("python.exe");
        if scripts.is_file() {
            return scripts;
        }
    }
    let bin = venv.join("bin").join("python");
    if bin.is_file() {
        return bin;
    }
    if cfg!(windows) {
        venv.join("Scripts").join("python.exe")
    } else {
        bin
    }
}

fn resolve_benchmark_python(fallback_venv: Option<&Path>) -> PathBuf {
    if let Some(explicit) = std::env::var_os("XINFERENCE_BENCHMARK_PYTHON").filter(|s| !s.is_empty())
    {
        return PathBuf::from(explicit);
    }
    if let Some(venv) = fallback_venv {
        let exe = venv_python_path(venv);
        if exe.is_file() {
            return exe;
        }
    }
    PathBuf::from("python")
}

async fn wait_stop(rx: &mut watch::Receiver<bool>) {
    let _ = rx.wait_for(|&v| v).await;
}

/// Manages persisted single-node benchmark jobs wrapping `python -m xinference.benchmark`.
pub struct BenchmarkService {
    directory: PathBuf,
    fallback_venv: Option<PathBuf>,
    jobs: Mutex<HashMap<String, Value>>,
    tasks: Mutex<HashMap<String, JoinHandle<()>>>,
    stop_senders: Mutex<HashMap<String, watch::Sender<bool>>>,
    stopping: Mutex<HashSet<String>>,
    exec_lock: Arc<AsyncMutex<()>>,
    closed: AtomicBool,
}

impl BenchmarkService {
    pub fn open(
        xinference_home: &Path,
        fallback_venv: Option<PathBuf>,
    ) -> anyhow::Result<Arc<Self>> {
        let directory = xinference_home.join("benchmarks");
        fs::create_dir_all(&directory)?;
        let mut jobs = HashMap::new();

        for entry in fs::read_dir(&directory)? {
            let Ok(entry) = entry else { continue };
            let path = entry.path();
            if path.extension().and_then(|s| s.to_str()) != Some("json") {
                continue;
            }
            let Ok(text) = fs::read_to_string(&path) else {
                continue;
            };
            let Ok(mut job) = serde_json::from_str::<Value>(&text) else {
                continue;
            };
            let Some(job_id) = job.get("id").and_then(Value::as_str).map(String::from) else {
                continue;
            };
            let is_active = job
                .get("state")
                .and_then(Value::as_str)
                .is_some_and(|st| ACTIVE_STATES.contains(&st));
            if is_active {
                if let Some(obj) = job.as_object_mut() {
                    obj.insert("state".into(), json!("interrupted"));
                    obj.insert("finished_at".into(), json!(now_iso()));
                    obj.insert(
                        "error".into(),
                        json!("API server restarted during the benchmark"),
                    );
                }
                let _ = Self::save_job_to_disk(&directory, &job_id, &job);
            }
            jobs.insert(job_id, job);
        }

        Ok(Arc::new(Self {
            directory,
            fallback_venv,
            jobs: Mutex::new(jobs),
            tasks: Mutex::new(HashMap::new()),
            stop_senders: Mutex::new(HashMap::new()),
            stopping: Mutex::new(HashSet::new()),
            exec_lock: Arc::new(AsyncMutex::new(())),
            closed: AtomicBool::new(false),
        }))
    }

    fn save_job_to_disk(directory: &Path, job_id: &str, job: &Value) -> std::io::Result<()> {
        let target = directory.join(format!("{job_id}.json"));
        let tmp = directory.join(format!("{job_id}.tmp"));
        let bytes = serde_json::to_vec(job)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        {
            let mut f = fs::File::create(&tmp)?;
            f.write_all(&bytes)?;
            f.sync_all()?;
        }
        fs::rename(&tmp, &target)?;
        Ok(())
    }

    pub fn list(&self) -> Vec<Value> {
        let jobs = self.jobs.lock().unwrap();
        let mut items: Vec<Value> = jobs.values().cloned().collect();
        items.sort_by(|a, b| {
            let ca = a.get("created_at").and_then(Value::as_str).unwrap_or("");
            let cb = b.get("created_at").and_then(Value::as_str).unwrap_or("");
            cb.cmp(ca)
        });
        items.into_iter().map(|j| redact_job(j, false)).collect()
    }

    pub fn get(&self, job_id: &str, raw: bool) -> Result<Value, BenchmarkError> {
        let jobs = self.jobs.lock().unwrap();
        let job = jobs
            .get(job_id)
            .ok_or_else(|| BenchmarkError::NotFound("Benchmark not found".into()))?;
        Ok(redact_job(job.clone(), raw))
    }

    pub fn create(
        self: &Arc<Self>,
        config: BenchmarkConfig,
        snapshot: Value,
        endpoint: String,
        token: String,
    ) -> Result<Value, BenchmarkError> {
        if self.closed.load(Ordering::SeqCst) {
            return Err(BenchmarkError::ServiceUnavailable(
                "Benchmark service is shutting down".into(),
            ));
        }
        let job_id = new_job_id();
        let display_name = if config.name.is_empty() {
            config.model_uid.clone()
        } else {
            config.name.clone()
        };
        let job = json!({
            "id": job_id,
            "name": display_name,
            "created_at": now_iso(),
            "started_at": Value::Null,
            "finished_at": Value::Null,
            "state": "queued",
            "config": config,
            "snapshot": snapshot,
            "runner": default_runner_capabilities(),
            "results": [],
            "progress": 0,
            "logs": [],
            "error": Value::Null,
        });
        {
            let mut jobs = self.jobs.lock().unwrap();
            jobs.insert(job_id.clone(), job.clone());
            Self::save_job_to_disk(&self.directory, &job_id, &job)
                .map_err(|e| BenchmarkError::Internal(e.to_string()))?;
        }

        let (stop_tx, stop_rx) = watch::channel(false);
        self.stop_senders
            .lock()
            .unwrap()
            .insert(job_id.clone(), stop_tx);

        let svc = self.clone();
        let jid = job_id.clone();
        let handle = tokio::spawn(async move {
            svc.execute_job(&jid, config, endpoint, token, stop_rx)
                .await;
            svc.stop_senders.lock().unwrap().remove(&jid);
            svc.tasks.lock().unwrap().remove(&jid);
        });
        self.tasks.lock().unwrap().insert(job_id.clone(), handle);

        Ok(redact_job(job, false))
    }

    async fn execute_job(
        &self,
        job_id: &str,
        config: BenchmarkConfig,
        endpoint: String,
        token: String,
        mut stop_rx: watch::Receiver<bool>,
    ) {
        let _guard = tokio::select! {
            g = self.exec_lock.lock() => g,
            _ = wait_stop(&mut stop_rx) => {
                self.finish_stopped(job_id);
                return;
            }
        };

        if *stop_rx.borrow() || self.closed.load(Ordering::SeqCst) {
            self.finish_stopped(job_id);
            return;
        }

        self.update_job(job_id, |obj| {
            obj.insert("state".into(), json!("running"));
            obj.insert("started_at".into(), json!(now_iso()));
        });

        let python_exe = resolve_benchmark_python(self.fallback_venv.as_deref());
        let log_path = self.directory.join(format!("{job_id}.log"));
        let outcome = self
            .run_subprocess(
                job_id,
                &python_exe,
                &log_path,
                &config,
                &endpoint,
                &token,
                &mut stop_rx,
            )
            .await;

        self.update_job(job_id, |obj| {
            match outcome {
                Ok(()) => {
                    obj.insert("state".into(), json!("completed"));
                    obj.insert("progress".into(), json!(100));
                }
                Err(JobOutcome::Stopped) => {
                    let st = if self.closed.load(Ordering::SeqCst) {
                        "interrupted"
                    } else {
                        "stopped"
                    };
                    obj.insert("state".into(), json!(st));
                }
                Err(JobOutcome::Failed(err)) => {
                    obj.insert("state".into(), json!("failed"));
                    obj.insert("error".into(), json!(err));
                }
            }
            obj.insert("finished_at".into(), json!(now_iso()));
        });
    }

    async fn run_subprocess(
        &self,
        job_id: &str,
        python_exe: &Path,
        log_path: &Path,
        config: &BenchmarkConfig,
        endpoint: &str,
        token: &str,
        stop_rx: &mut watch::Receiver<bool>,
    ) -> Result<(), JobOutcome> {
        let stderr_file = fs::File::create(log_path)
            .map_err(|e| JobOutcome::Failed(format!("Failed creating benchmark log: {e}")))?;
        let mut cmd = Command::new(python_exe);
        cmd.args(["-m", "xinference.benchmark"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::from(stderr_file))
            .kill_on_drop(true);
        if let Some(extra_py) = std::env::var_os("XINFERENCE_BENCHMARK_PYTHONPATH") {
            cmd.env("PYTHONPATH", extra_py);
        }
        let mut child = cmd
            .spawn()
            .map_err(|e| JobOutcome::Failed(format!("Failed spawning benchmark runner: {e}")))?;

        let mut stdin = child
            .stdin
            .take()
            .ok_or_else(|| JobOutcome::Failed("Missing child stdin".into()))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| JobOutcome::Failed("Missing child stdout".into()))?;

        let init_line = json!({
            "config": config,
            "endpoint": endpoint,
            "token": token,
        });
        let mut init_bytes =
            serde_json::to_vec(&init_line).map_err(|e| JobOutcome::Failed(e.to_string()))?;
        init_bytes.push(b'\n');
        stdin
            .write_all(&init_bytes)
            .await
            .map_err(|e| JobOutcome::Failed(format!("Failed writing runner stdin: {e}")))?;
        stdin
            .flush()
            .await
            .map_err(|e| JobOutcome::Failed(format!("Failed flushing runner stdin: {e}")))?;
        // Keep `stdin` open for the child's `watch_parent` liveness pipe until exit/stop.

        let mut lines = BufReader::new(stdout).lines();
        let deadline = tokio::time::sleep(Duration::from_secs(BENCHMARK_TIMEOUT_SECONDS));
        tokio::pin!(deadline);

        let total_units = (config.concurrency.len() as i64 * config.requests).max(1);
        let mut last_progress: i64 = -1;

        loop {
            tokio::select! {
                _ = &mut deadline => {
                    drop(stdin);
                    let _ = child.start_kill();
                    let _ = child.wait().await;
                    return Err(JobOutcome::Failed("Benchmark timed out".into()));
                }
                _ = wait_stop(stop_rx) => {
                    drop(stdin);
                    let _ = child.start_kill();
                    let _ = child.wait().await;
                    return Err(JobOutcome::Stopped);
                }
                line_res = lines.next_line() => {
                    match line_res {
                        Ok(Some(line)) => {
                            let Ok(ev) = serde_json::from_str::<Value>(&line) else {
                                continue;
                            };
                            match ev.get("type").and_then(Value::as_str) {
                                Some("stage") => {
                                    if let Some(res) = ev.get("result").cloned() {
                                        self.update_job(job_id, |obj| {
                                            if let Some(arr) = obj.get_mut("results").and_then(Value::as_array_mut) {
                                                arr.push(res);
                                            }
                                        });
                                    }
                                }
                                Some("log") => {
                                    if let Some(msg) = ev.get("message").and_then(Value::as_str) {
                                        let m = msg.to_string();
                                        self.update_job(job_id, |obj| {
                                            if let Some(arr) = obj.get_mut("logs").and_then(Value::as_array_mut) {
                                                if arr.len() >= 100 {
                                                    let drain_n = arr.len() - 99;
                                                    arr.drain(0..drain_n);
                                                }
                                                arr.push(Value::String(m));
                                            }
                                        });
                                    }
                                }
                                Some("progress") => {
                                    let stage = ev.get("stage").and_then(Value::as_i64).unwrap_or(0);
                                    let completed = ev.get("completed").and_then(Value::as_i64).unwrap_or(0);
                                    let pct = ((stage * config.requests + completed) * 100 / total_units).clamp(0, 100);
                                    if pct != last_progress {
                                        last_progress = pct;
                                        self.update_job(job_id, |obj| {
                                            obj.insert("progress".into(), json!(pct));
                                        });
                                    }
                                }
                                _ => {}
                            }
                        }
                        Ok(None) => break,
                        Err(e) => {
                            drop(stdin);
                            let _ = child.start_kill();
                            let _ = child.wait().await;
                            return Err(JobOutcome::Failed(format!("Benchmark read error: {e}")));
                        }
                    }
                }
            }
        }

        drop(stdin);
        let status = child
            .wait()
            .await
            .map_err(|e| JobOutcome::Failed(format!("Benchmark wait error: {e}")))?;
        if status.success() {
            Ok(())
        } else {
            let last_log = self.get(job_id, false).ok().and_then(|j| {
                j.get("logs")
                    .and_then(Value::as_array)
                    .and_then(|arr| arr.last())
                    .and_then(Value::as_str)
                    .map(String::from)
            });
            let msg = match last_log {
                Some(s) if s.starts_with("Error: ") => s,
                _ => "Benchmark runner failed; inspect the task log and request errors".to_string(),
            };
            Err(JobOutcome::Failed(msg))
        }
    }

    fn finish_stopped(&self, job_id: &str) {
        let st = if self.closed.load(Ordering::SeqCst) {
            "interrupted"
        } else {
            "stopped"
        };
        self.update_job(job_id, |obj| {
            obj.insert("state".into(), json!(st));
            obj.insert("finished_at".into(), json!(now_iso()));
        });
    }

    fn update_job(&self, job_id: &str, f: impl FnOnce(&mut serde_json::Map<String, Value>)) {
        let mut jobs = self.jobs.lock().unwrap();
        if let Some(job) = jobs.get_mut(job_id) {
            if let Some(obj) = job.as_object_mut() {
                f(obj);
            }
            let _ = Self::save_job_to_disk(&self.directory, job_id, job);
        }
    }

    pub async fn stop(&self, job_id: &str) -> Result<Value, BenchmarkError> {
        let _ = self.get(job_id, false)?;
        let already_stopping = {
            let mut st = self.stopping.lock().unwrap();
            !st.insert(job_id.to_string())
        };
        if let Some(tx) = self.stop_senders.lock().unwrap().get(job_id).cloned() {
            tx.send_replace(true);
        }
        let handle = self.tasks.lock().unwrap().remove(job_id);
        if let Some(h) = handle {
            let _ = h.await;
        }
        if !already_stopping {
            self.stopping.lock().unwrap().remove(job_id);
        }
        self.update_job(job_id, |obj| {
            if obj
                .get("state")
                .and_then(Value::as_str)
                .is_some_and(|s| ACTIVE_STATES.contains(&s))
            {
                obj.insert("state".into(), json!("stopped"));
                obj.insert("finished_at".into(), json!(now_iso()));
            }
        });
        self.get(job_id, false)
    }

    pub fn delete(&self, job_id: &str) -> Result<(), BenchmarkError> {
        let mut jobs = self.jobs.lock().unwrap();
        let Some(job) = jobs.get(job_id) else {
            return Err(BenchmarkError::NotFound("Benchmark not found".into()));
        };
        if job
            .get("state")
            .and_then(Value::as_str)
            .is_some_and(|s| ACTIVE_STATES.contains(&s))
        {
            return Err(BenchmarkError::Conflict(
                "Stop the benchmark before deleting it".into(),
            ));
        }
        jobs.remove(job_id);
        for suffix in ["json", "log", "tmp"] {
            let _ = fs::remove_file(self.directory.join(format!("{job_id}.{suffix}")));
        }
        Ok(())
    }

    pub fn logs(&self, job_id: &str) -> Result<String, BenchmarkError> {
        let _ = self.get(job_id, false)?;
        let path = self.directory.join(format!("{job_id}.log"));
        if !path.is_file() {
            return Ok(String::new());
        }
        let mut file = fs::File::open(&path).map_err(|e| BenchmarkError::Internal(e.to_string()))?;
        let len = file.metadata().map(|m| m.len()).unwrap_or(0);
        if len > 64000 {
            let _ = file.seek(SeekFrom::Start(len - 64000));
        }
        let mut buf = Vec::new();
        let _ = file.read_to_end(&mut buf);
        Ok(String::from_utf8_lossy(&buf).into_owned())
    }

    pub async fn close(&self) {
        self.closed.store(true, Ordering::SeqCst);
        let senders: Vec<watch::Sender<bool>> =
            self.stop_senders.lock().unwrap().values().cloned().collect();
        for tx in senders {
            tx.send_replace(true);
        }
        let handles: Vec<JoinHandle<()>> = self
            .tasks
            .lock()
            .unwrap()
            .drain()
            .map(|(_, h)| h)
            .collect();
        for h in handles {
            let _ = h.await;
        }
    }
}

enum JobOutcome {
    Stopped,
    Failed(String),
}
