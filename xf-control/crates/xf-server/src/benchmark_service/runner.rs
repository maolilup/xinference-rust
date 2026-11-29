use std::collections::BTreeMap;
use std::env;
use std::fs::File;
use std::os::windows::io::OwnedHandle;
use std::path::{Path, PathBuf};
use std::time::Duration;

use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::sync::watch;
use xf_process::{JobBoundChild, RawProcessSpawn};

use super::{wait_stop, BenchmarkConfig, BenchmarkService, JobOutcome, BENCHMARK_TIMEOUT_SECONDS};

const EXIT_POLL_INTERVAL: Duration = Duration::from_millis(10);
const JOB_CLEANUP_TIMEOUT_MS: u64 = 5000;

impl BenchmarkService {
    pub(super) async fn run_subprocess(
        &self,
        job_id: &str,
        config: &BenchmarkConfig,
        endpoint: &str,
        token: &str,
        stop_rx: &mut watch::Receiver<bool>,
    ) -> Result<(), JobOutcome> {
        if *stop_rx.borrow() {
            return Err(JobOutcome::Stopped);
        }
        let deadline = tokio::time::Instant::now() + Duration::from_secs(BENCHMARK_TIMEOUT_SECONDS);
        let spec = runner_spec(self.fallback_venv.as_deref())?;
        let log_path = self.directory.join(format!("{job_id}.log"));
        let stderr = File::create(log_path)
            .map_err(|e| JobOutcome::Failed(format!("Failed creating benchmark log: {e}")))?;
        let (child, stdin, stdout) = JobBoundChild::spawn_piped(&spec, stderr)
            .map_err(|e| JobOutcome::Failed(format!("Failed spawning benchmark runner: {e}")))?;
        let mut stdin = tokio::fs::File::from_std(File::from(OwnedHandle::from(stdin)));
        let stdout = tokio::fs::File::from_std(File::from(OwnedHandle::from(stdout)));

        let outcome = tokio::select! {
            biased;
            _ = wait_stop(stop_rx) => Err(JobOutcome::Stopped),
            _ = tokio::time::sleep_until(deadline) => Err(JobOutcome::Failed("Benchmark timed out".into())),
            result = async {
                let init = json!({ "config": config, "endpoint": endpoint, "token": token });
                let ((), code) = tokio::try_join!(
                    self.collect_runner_events(job_id, config, init, &mut stdin, stdout),
                    wait_for_runner(&child),
                )?;
                Ok(code)
            } => result,
        };

        // Keep stdin open for the runner's parent liveness check through process exit.
        drop(stdin);
        // Publish a terminal state only once the runner and all descendants are gone.
        tokio::task::spawn_blocking(move || {
            child.shutdown_and_wait_job_empty(0, JOB_CLEANUP_TIMEOUT_MS)
        })
        .await
        .map_err(|e| JobOutcome::Failed(format!("Benchmark cleanup task failed: {e}")))?
        .map_err(|e| JobOutcome::Failed(format!("Benchmark process cleanup failed: {e}")))?;

        match outcome? {
            0 => Ok(()),
            _ => Err(JobOutcome::Failed(self.runner_failure_message(job_id))),
        }
    }

    async fn collect_runner_events(
        &self,
        job_id: &str,
        config: &BenchmarkConfig,
        init: Value,
        stdin: &mut tokio::fs::File,
        stdout: tokio::fs::File,
    ) -> Result<(), JobOutcome> {
        let mut init_bytes = serde_json::to_vec(&init).map_err(|e| JobOutcome::Failed(e.to_string()))?;
        init_bytes.push(b'\n');
        stdin
            .write_all(&init_bytes)
            .await
            .map_err(|e| JobOutcome::Failed(format!("Failed writing runner stdin: {e}")))?;
        stdin
            .flush()
            .await
            .map_err(|e| JobOutcome::Failed(format!("Failed flushing runner stdin: {e}")))?;

        let mut lines = BufReader::new(stdout).lines();
        let stages = config.concurrency.len() as i64;
        let total_units = (stages * config.requests).max(1);
        let mut last_progress = -1;
        while let Some(line) = lines
            .next_line()
            .await
            .map_err(|e| JobOutcome::Failed(format!("Benchmark read error: {e}")))?
        {
            let Ok(event) = serde_json::from_str::<Value>(&line) else {
                continue;
            };
            match event.get("type").and_then(Value::as_str) {
                Some("stage") => {
                    if let Some(result) = event.get("result").cloned() {
                        self.update_job(job_id, |obj| {
                            if let Some(results) = obj.get_mut("results").and_then(Value::as_array_mut) {
                                results.push(result);
                            }
                        });
                    }
                }
                Some("log") => {
                    if let Some(message) = event.get("message").and_then(Value::as_str) {
                        self.update_job(job_id, |obj| {
                            if let Some(logs) = obj.get_mut("logs").and_then(Value::as_array_mut) {
                                if logs.len() >= 100 {
                                    let trim = logs.len() - 99;
                                    logs.drain(0..trim);
                                }
                                logs.push(json!(message));
                            }
                        });
                    }
                }
                Some("progress") => {
                    let stage = event.get("stage").and_then(Value::as_i64).unwrap_or(0).clamp(0, stages);
                    let done = event.get("completed").and_then(Value::as_i64).unwrap_or(0).clamp(0, config.requests);
                    let percent = ((stage * config.requests + done) * 100 / total_units).min(100);
                    if percent != last_progress {
                        last_progress = percent;
                        self.update_job(job_id, |obj| {
                            obj.insert("progress".into(), json!(percent));
                        });
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn runner_failure_message(&self, job_id: &str) -> String {
        let last_log = self.get(job_id, false).ok().and_then(|job| {
            job.get("logs")?
                .as_array()?
                .last()?
                .as_str()
                .filter(|text| text.starts_with("Error: "))
                .map(String::from)
        });
        last_log.unwrap_or_else(|| {
            "Benchmark runner failed; inspect the task log and request errors".to_string()
        })
    }
}

async fn wait_for_runner(child: &JobBoundChild) -> Result<u32, JobOutcome> {
    loop {
        let status = child
            .try_exit_code()
            .map_err(|e| JobOutcome::Failed(format!("Benchmark wait error: {e}")))?;
        if let Some(code) = status {
            // Descendants can inherit stdout and delay EOF after the runner exits.
            if child.active_process_count().unwrap_or(1) > 0 {
                child.terminate_tree()
                    .map_err(|e| JobOutcome::Failed(format!("Benchmark process cleanup failed: {e}")))?;
            }
            return Ok(code);
        }
        tokio::time::sleep(EXIT_POLL_INTERVAL).await;
    }
}

fn runner_spec(fallback_venv: Option<&Path>) -> Result<RawProcessSpawn, JobOutcome> {
    let program = env::var_os("XINFERENCE_BENCHMARK_PYTHON")
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            fallback_venv
                .map(|venv| venv.join("Scripts").join("python.exe"))
                .filter(|path| path.is_file())
        })
        .unwrap_or_else(|| PathBuf::from("python.exe"));
    let executable = resolve_executable(&program).ok_or_else(|| {
        JobOutcome::Failed(format!("Benchmark Python executable not found: {}", program.display()))
    })?;
    let mut env: BTreeMap<_, _> = env::vars_os()
        .map(|(name, value)| (name.to_string_lossy().into_owned(), value.to_string_lossy().into_owned()))
        .collect();
    if let Some(extra_path) = env::var_os("XINFERENCE_BENCHMARK_PYTHONPATH") {
        env.retain(|name, _| !name.eq_ignore_ascii_case("PYTHONPATH"));
        env.insert("PYTHONPATH".into(), extra_path.to_string_lossy().into_owned());
    }
    Ok(RawProcessSpawn {
        executable,
        args: vec!["-m".into(), "xinference.benchmark".into()],
        current_dir: None,
        env,
    })
}

fn resolve_executable(program: &Path) -> Option<PathBuf> {
    let with_extension = if program.extension().is_none() { program.with_extension("exe") } else { program.to_owned() };
    let to_executable = |path: PathBuf| path.is_file().then(|| std::path::absolute(path).ok()).flatten();
    to_executable(with_extension.clone()).or_else(|| {
        if program.components().count() != 1 {
            return None;
        }
        env::var_os("PATH")
            .as_ref()
            .into_iter()
            .flat_map(env::split_paths)
            .find_map(|dir| to_executable(dir.join(&with_extension)))
    })
}
