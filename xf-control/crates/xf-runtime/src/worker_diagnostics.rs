use std::collections::HashSet;
use std::io::{self, Read};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::Duration;

use xf_process::job_object_win::ChildOutput;
use xf_process::{JobBoundChild, ProcessError, RawProcessSpawn};

use crate::WORKER_PROGRESS_LOG_TARGET;

mod model_failure;
mod hub_failure;

pub(crate) use model_failure::{model_failure_detail, model_launch_failure_status};
use hub_failure::HubFailure;

const MAX_DIAGNOSTIC_LINE: usize = 256;
const MAX_ID_CHARS: usize = 256;
const PROVISION_DIAGNOSTIC_DRAIN_TIMEOUT: Duration = Duration::from_millis(200);

#[derive(Default)]
struct ProvisionDiagnostics {
    solver_failed: bool,
    build_failed: bool,
    flash_attention_build_failed: bool,
    uv_venv_failed: bool,
    uv_install_failed: bool,
    drained: bool,
    step: Option<&'static str>,
    milestone: Option<&'static str>,
}

impl ProvisionDiagnostics {
    fn record(&mut self, record: &Record) {
        if record.status == "started" && matches!(record.stage,
            "dependency_plan" | "cuda_select" | "uv_venv" | "uv_replay" |
            "uv_install" | "uv_cuda_install" | "uv_cuda_local" | "uv_build_dependencies")
        {
            self.step = Some(record.stage);
            self.milestone = None;
        } else if matches!(self.step, Some("uv_install" | "uv_cuda_install" | "uv_cuda_local" | "uv_build_dependencies"))
            && matches!(record.stage, "uv_resolved" | "uv_prepared" | "uv_installed" | "uv_wheel_download")
        {
            self.milestone = Some(record.stage);
        } else if self.step == Some(record.stage) && record.status != "started" {
            self.step = None;
            self.milestone = None;
        }
        match (record.stage, record.status, record.error_class) {
            // An offline miss is recoverable. Classify a subsequent normal
            // installation solely from its own output.
            ("uv_replay", "failed", _) => {
                self.solver_failed = false;
                self.build_failed = false;
                self.flash_attention_build_failed = false;
            }
            ("native", "failed", "uv_dependency_resolution") => self.solver_failed = true,
            ("native", "failed", "uv_package_build") => self.build_failed = true,
            ("native", "failed", "uv_flash_attention_build") => self.flash_attention_build_failed = true,
            ("uv_venv", "failed", "uv_exit" | "uv_start") => self.uv_venv_failed = true,
            ("uv_install" | "uv_cuda_install" | "uv_cuda_local" | "uv_build_dependencies", "failed", "uv_exit" | "uv_start") => self.uv_install_failed = true,
            _ => {}
        }
    }

    fn failure(&self) -> Option<&'static str> {
        if self.uv_install_failed && self.flash_attention_build_failed {
            Some("launch_flash_attention_build")
        } else if self.uv_install_failed && self.build_failed {
            Some("launch_package_build")
        } else if self.uv_install_failed && self.solver_failed {
            Some("launch_dependency_resolution")
        } else if self.uv_venv_failed || self.uv_install_failed {
            Some("launch_environment_setup")
        } else {
            None
        }
    }
}

#[derive(Clone)]
pub(crate) struct WorkerDiagnostics {
    kind: &'static str,
    id: String,
    generation_or_attempt: Option<u64>,
    provision: Option<Arc<(Mutex<ProvisionDiagnostics>, Condvar)>>,
}

impl WorkerDiagnostics {
    pub(crate) fn new(kind: &'static str, id: &str, generation_or_attempt: Option<u64>) -> Self {
        Self {
            kind,
            id: id.chars().take(MAX_ID_CHARS).collect(),
            generation_or_attempt,
            provision: (kind == "venv_provisioner").then(Arc::default),
        }
    }

    pub(crate) fn spawn(&self, spec: &RawProcessSpawn) -> Result<JobBoundChild, ProcessError> {
        let (child, output) = JobBoundChild::spawn_captured(spec).inspect_err(|_| {
            self.event("spawn", "failed", "process_start", None);
        })?;
        self.attach(&child, output);
        Ok(child)
    }

    pub(crate) fn attach(&self, child: &JobBoundChild, output: ChildOutput) {
        let pid = child.pid();
        self.event("spawn", "succeeded", "none", None);
        self.background(move |diagnostics| {
            let mut reader = output.stdout;
            match io::copy(&mut reader, &mut io::sink()) {
                Ok(bytes) => diagnostics.stream_summary(pid, "stdout", bytes),
                Err(_) => diagnostics.event("stdout", "failed", "pipe_read", None),
            }
        });
        self.background(move |diagnostics| {
            let mut emitted = HashSet::new();
            let result = read_diagnostics(output.stderr, |record| {
                if let Some((state, _)) = diagnostics.provision.as_deref() {
                    state.lock().unwrap().record(&record);
                }
                // Only the first instance of each allowed stage, status and error class
                // is emitted per process. Third-party stderr cannot flood the log.
                if emitted.insert((record.stage, record.status, record.error_class)) {
                    if let Some(hub) = record.hub {
                        tracing::warn!(target: WORKER_PROGRESS_LOG_TARGET,
                            worker_kind = diagnostics.kind, worker_id = ?diagnostics.id,
                            provider = hub.provider, repository = %hub.repository,
                            revision = %hub.revision, http_status = hub.status,
                            "Model Hub request failed");
                    } else {
                        diagnostics.event(record.stage, record.status, record.error_class, record.exit_code);
                    }
                }
            });
            if let Some((state, finished)) = diagnostics.provision.as_deref() {
                state.lock().unwrap().drained = true;
                finished.notify_all();
            }
            match result {
                Ok(bytes) => diagnostics.stream_summary(pid, "stderr", bytes),
                Err(_) => diagnostics.event("stderr", "failed", "pipe_read", None),
            }
        });
        match child.exit_monitor() {
            Ok(monitor) => self.background(move |diagnostics| match monitor.wait() {
                // The exit code can also come from terminating a cancelled or paused Job.
                // Only the owner of the business operation can classify its outcome.
                Ok(code) => diagnostics.event("exit", "exited", "none", Some(code.into())),
                Err(_) => diagnostics.event("exit", "failed", "process_wait", None),
            }),
            Err(_) => self.event("exit", "failed", "process_wait", None),
        }
    }

    pub(crate) fn provision_step(&self) -> (&'static str, &'static str) {
        let Some((state, _)) = self.provision.as_deref() else {
            return ("venv_provision", "none");
        };
        let state = state.lock().unwrap();
        (state.step.unwrap_or("venv_provision"), state.milestone.unwrap_or("none"))
    }

    /// Call after reaping the provisioner's Job so its redirected stderr can drain.
    pub(crate) fn provision_failure(&self) -> Option<&'static str> {
        let (state, finished) = self.provision.as_deref()?;
        let state = state.lock().unwrap();
        let (state, _) = finished
            .wait_timeout_while(state, PROVISION_DIAGNOSTIC_DRAIN_TIMEOUT, |state| {
                !state.drained
            })
            .unwrap();
        state.failure()
    }

    pub(crate) fn event(
        &self,
        stage: &'static str,
        status: &'static str,
        error_class: &'static str,
        exit_code: Option<i64>,
    ) {
        macro_rules! emit {
            ($level:ident) => {
                tracing::$level!(
                    target: WORKER_PROGRESS_LOG_TARGET,
                    worker_kind = self.kind,
                    worker_id = ?self.id,
                    generation_or_attempt = ?self.generation_or_attempt,
                    stage,
                    status,
                    error_class,
                    ?exit_code,
                    "Python worker diagnostic"
                )
            };
        }
        if status == "failed" {
            emit!(warn);
        } else {
            emit!(info);
        }
    }

    fn stream_summary(&self, pid: u32, stream: &'static str, bytes: u64) {
        if bytes > 0 {
            tracing::info!(
                target: WORKER_PROGRESS_LOG_TARGET,
                worker_kind = self.kind,
                worker_id = ?self.id,
                generation_or_attempt = ?self.generation_or_attempt,
                pid,
                stream,
                bytes,
                "Python worker output collected"
            );
        }
    }

    fn background(&self, run: impl FnOnce(Self) + Send + 'static) {
        let diagnostics = self.clone();
        let dispatcher = tracing::dispatcher::get_default(Clone::clone);
        if thread::Builder::new()
            .name("xf-worker-diagnostics".into())
            .spawn(move || {
                tracing::dispatcher::with_default(&dispatcher, || run(diagnostics));
            })
            .is_err()
        {
            self.event("diagnostics", "failed", "thread_start", None);
        }
    }
}

#[derive(Debug, PartialEq)]
struct Record {
    stage: &'static str,
    status: &'static str,
    error_class: &'static str,
    exit_code: Option<i64>,
    hub: Option<HubFailure>,
}

fn allowlisted(value: &str, choices: &[&'static str]) -> Option<&'static str> {
    choices.iter().copied().find(|choice| *choice == value)
}

fn parse_record(line: &[u8]) -> Option<Record> {
    let line = String::from_utf8_lossy(line);
    let line = line.trim_end_matches(['\r', '\n']);
    if let Some(fields) = line.strip_prefix("XF_HUB_FAILURE_V1 ") {
        return Some(Record {
            stage: "hub", status: "failed", error_class: "hub_http", exit_code: None,
            hub: Some(HubFailure::parse(fields)?),
        });
    }
    let Some(fields) = line.strip_prefix("XF_DIAGNOSTIC_V1 ") else {
        // uv writes progress to stderr. Never retain a URL, name, or duration
        // from the child. Server timestamps supply the elapsed time.
        let mut words = line.split_ascii_whitespace();
        let milestone = match (words.next(), words.next(), words.next(), words.next()) {
            (Some("Downloading"), Some("xllamacpp"), _, _) => Some(("uv_wheel_download", "started")),
            (Some(action), Some(count), Some("package" | "packages"), Some("in"))
                if count.parse::<u32>().is_ok() => match action {
                    "Resolved" => Some(("uv_resolved", "succeeded")),
                    "Prepared" => Some(("uv_prepared", "succeeded")),
                    "Installed" => Some(("uv_installed", "succeeded")),
                    _ => None,
                },
            _ => None,
        };
        if let Some((stage, status)) = milestone {
            return Some(Record { stage, status, error_class: "none", exit_code: None, hub: None });
        }
        // Match fixed symptoms but publish only the corresponding category.
        let error_class = [
            ("CUDA out of memory", "cuda_out_of_memory"),
            ("DLL load failed", "native_library_load"),
            (
                "Invalid data found when processing input",
                "ffmpeg_invalid_input",
            ),
            (
                "No solution found when resolving dependencies",
                "uv_dependency_resolution",
            ),
            ("Failed to build `flash-attn", "uv_flash_attention_build"),
            ("Failed to build `", "uv_package_build"),
        ]
        .into_iter()
        .find_map(|(symptom, class)| line.contains(symptom).then_some(class))?;
        return Some(Record {
            stage: "native",
            status: "failed",
            error_class,
            exit_code: None,
            hub: None,
        });
    };
    let mut fields = fields.split(' ');
    let stage = allowlisted(
        fields.next()?,
        &[
            "bootstrap",
            "adapter",
            "model_load",
            "inference",
            "download",
            "venv_provision",
            "dependency_plan",
            "cuda_select",
            "uv_cuda_install",
            "uv_cuda_local",
            "uv_venv",
            "uv_replay",
            "uv_install",
            "uv_build_dependencies",
        ],
    )?;
    let status = allowlisted(fields.next()?, &["started", "succeeded", "failed"])?;
    let error_class = allowlisted(
        fields.next()?,
        &[
            "none",
            "configuration",
            "invalid_input",
            "timeout",
            "io",
            "import",
            "engine",
            "hub_access_denied",
            "hub_repository_unavailable",
            "hub_connection_failed",
            "hub_download_failed",
            "launch_engine_mismatch",
            "launch_invalid_parameters",
            "launch_engine_arguments",
            "launch_missing_dependency",
            "launch_llamacpp_dependency",
            "launch_llamacpp_cuda",
            "launch_io_error",
            "launch_out_of_memory",
            "launch_runtime_error",
            "launch_failed",
            "download_invalid_parameters",
            "download_mirror_file_missing",
            "download_failed",
            "uv_exit",
            "uv_start",
            "cuda_out_of_memory",
        ],
    )?;
    let exit_code = match fields.next()? {
        "-" => None,
        raw => Some(i64::from(raw.parse::<u32>().ok()?)),
    };
    if fields.next().is_some() || (status == "failed") == (error_class == "none") {
        return None;
    }
    Some(Record {
        stage,
        status,
        error_class,
        exit_code,
        hub: None,
    })
}

fn read_diagnostics(mut input: impl Read, mut report: impl FnMut(Record)) -> io::Result<u64> {
    let mut buffer = [0; 8192];
    let mut total = 0u64;
    let mut line = Vec::with_capacity(MAX_DIAGNOSTIC_LINE);
    let mut overlong = false;
    loop {
        let length = match input.read(&mut buffer) {
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            result => result?,
        };
        if length == 0 {
            if !overlong {
                if let Some(record) = parse_record(&line) {
                    report(record);
                }
            }
            return Ok(total);
        }
        total = total.saturating_add(length as u64);
        for part in buffer[..length].split_inclusive(|byte| matches!(byte, b'\r' | b'\n')) {
            if !overlong && line.len() + part.len() <= MAX_DIAGNOSTIC_LINE {
                line.extend_from_slice(part);
            } else {
                overlong = true;
            }
            if matches!(part.last(), Some(b'\r' | b'\n')) {
                if !overlong {
                    if let Some(record) = parse_record(&line) {
                        report(record);
                    }
                }
                line.clear();
                overlong = false;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uv_milestones_are_scoped_to_the_active_install() {
        let mut state = ProvisionDiagnostics::default();
        state.record(&parse_record(b"Resolved 3 packages in 20ms").unwrap());
        assert_eq!(state.milestone, None);
        state.record(&parse_record(b"XF_DIAGNOSTIC_V1 uv_cuda_install started none -").unwrap());
        for (line, expected) in [
            ("Resolved 1 package in 2ms", "uv_resolved"),
            ("Downloading xllamacpp (private detail)", "uv_wheel_download"),
            ("Prepared 1 package in 3s", "uv_prepared"),
            ("Installed 2 packages in 6ms", "uv_installed"),
        ] {
            state.record(&parse_record(line.as_bytes()).unwrap());
            assert_eq!(state.milestone, Some(expected));
        }
        state.record(&parse_record(b"XF_DIAGNOSTIC_V1 uv_cuda_install succeeded none 0").unwrap());
        assert_eq!(state.milestone, None);
        assert!(parse_record(b"Downloading xllamacpp-other").is_none());
    }

    #[test]
    fn cuda_timeout_context_is_bounded_and_does_not_leak_between_steps() {
        let mut state = ProvisionDiagnostics::default();
        for stage in ["dependency_plan", "cuda_select", "uv_install", "uv_cuda_install"] {
            let line = format!("XF_DIAGNOSTIC_V1 {stage} started none -");
            state.record(&parse_record(line.as_bytes()).unwrap());
            assert_eq!(state.step, Some(stage));
            let line = format!("XF_DIAGNOSTIC_V1 {stage} succeeded none 0");
            state.record(&parse_record(line.as_bytes()).unwrap());
            assert_eq!(state.step, None);
        }
        assert!(parse_record(b"XF_DIAGNOSTIC_V1 uv_cuda_install started none - private").is_none());
        state.record(&parse_record(b"XF_DIAGNOSTIC_V1 uv_cuda_install failed uv_exit 1").unwrap());
        assert_eq!(state.failure(), Some("launch_environment_setup"));
    }

    #[test]
    fn replay_miss_does_not_mask_normal_install_failure() {
        let mut outcome = ProvisionDiagnostics::default();
        outcome.record(&parse_record(b"No solution found when resolving dependencies: offline").unwrap());
        outcome.record(&parse_record(b"XF_DIAGNOSTIC_V1 uv_replay failed uv_exit 1").unwrap());
        assert_eq!(outcome.failure(), None);
        assert!(!outcome.solver_failed);
    }

    #[test]
    fn provision_failure_needs_a_failed_uv_install_and_prefers_solver_evidence() {
        let mut outcome = ProvisionDiagnostics::default();
        let solver =
            parse_record(b"No solution found when resolving dependencies: hidden URL").unwrap();
        let failed = parse_record(b"XF_DIAGNOSTIC_V1 uv_install failed uv_exit 1").unwrap();
        outcome.record(&solver);
        assert_eq!(outcome.failure(), None);
        outcome.record(&failed);
        assert_eq!(outcome.failure(), Some("launch_dependency_resolution"));

        let mut outcome = ProvisionDiagnostics::default();
        outcome.record(&failed);
        assert_eq!(outcome.failure(), Some("launch_environment_setup"));
        outcome.record(&parse_record(b"Failed to build `flash-attn==2.8.3` from private source").unwrap());
        assert_eq!(outcome.failure(), Some("launch_flash_attention_build"));
    }

    #[test]
    fn hub_context_accepts_identifiers_without_urls_or_credentials() {
        let hub = parse_record(b"XF_HUB_FAILURE_V1 huggingface org/component refs/pr/7 404").unwrap().hub.unwrap();
        assert_eq!(hub.repository, "org/component");
        assert_eq!(hub.revision, "refs/pr/7");
        assert_eq!(hub.status, 404);
        for invalid in [
            "XF_HUB_FAILURE_V1 huggingface org/component?token=SECRET main 404",
            "XF_HUB_FAILURE_V1 other org/component main 404",
            "XF_HUB_FAILURE_V1 modelscope org/component main 200",
            "XF_HUB_FAILURE_V1 huggingface org/component main 404 bearer-token",
        ] {
            assert!(parse_record(invalid.as_bytes()).is_none());
        }
    }

    #[test]
    fn diagnostics_only_publish_bounded_allowlisted_fields() {
        let mut input = b"fixture text\n\xffCUDA out of memory. fixture detail\r".to_vec();
        input.extend([b'x'; 32_768]);
        input.extend(b"XF_DIAGNOSTIC_V1 uv_install started none -\n");
        input.extend(b"XF_DIAGNOSTIC_V1 uv_install failed uv_exit 17\r\n");
        input.extend(b"XF_DIAGNOSTIC_V1 uv_install failed fixture_detail 17\n");
        input.extend(b"XF_DIAGNOSTIC_V1 uv_install failed uv_exit 17 fixture detail\n");
        input.extend(b"XF_DIAGNOSTIC_V1 download succeeded none -");
        let mut records = Vec::new();
        let bytes = read_diagnostics(&input[..], |record| records.push(record)).unwrap();
        assert_eq!(bytes, input.len() as u64);
        assert_eq!(
            records,
            [
                Record {
                    stage: "native",
                    status: "failed",
                    error_class: "cuda_out_of_memory",
                    exit_code: None,
                    hub: None,
                },
                Record {
                    stage: "uv_install",
                    status: "failed",
                    error_class: "uv_exit",
                    exit_code: Some(17),
                    hub: None,
                },
                Record {
                    stage: "download",
                    status: "succeeded",
                    error_class: "none",
                    exit_code: None,
                    hub: None,
                },
            ]
        );
    }
}
