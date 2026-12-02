use std::collections::HashSet;
use std::io::{self, Read};
use std::thread;

use xf_process::job_object_win::ChildOutput;
use xf_process::{JobBoundChild, ProcessError, RawProcessSpawn};

use crate::WORKER_PROGRESS_LOG_TARGET;

const MAX_DIAGNOSTIC_LINE: usize = 256;
const MAX_ID_CHARS: usize = 256;

#[derive(Clone)]
pub(crate) struct WorkerDiagnostics {
    kind: &'static str,
    id: String,
    generation_or_attempt: Option<u64>,
}

impl WorkerDiagnostics {
    pub(crate) fn new(kind: &'static str, id: &str, generation_or_attempt: Option<u64>) -> Self {
        Self {
            kind,
            id: id.chars().take(MAX_ID_CHARS).collect(),
            generation_or_attempt,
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
                // Only the first instance of each allowed stage, status and error class
                // is emitted per process. Third-party stderr cannot flood the log.
                if emitted.insert((record.stage, record.status, record.error_class)) {
                    diagnostics.event(
                        record.stage,
                        record.status,
                        record.error_class,
                        record.exit_code,
                    );
                }
            });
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
}

fn allowlisted(value: &str, choices: &[&'static str]) -> Option<&'static str> {
    choices.iter().copied().find(|choice| *choice == value)
}

fn parse_record(line: &[u8]) -> Option<Record> {
    let line = String::from_utf8_lossy(line);
    let line = line.trim_end_matches(['\r', '\n']);
    let Some(fields) = line.strip_prefix("XF_DIAGNOSTIC_V1 ") else {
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
        ]
        .into_iter()
        .find_map(|(symptom, class)| line.contains(symptom).then_some(class))?;
        return Some(Record {
            stage: "native",
            status: "failed",
            error_class,
            exit_code: None,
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
            "uv_venv",
            "uv_install",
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
                    exit_code: None
                },
                Record {
                    stage: "uv_install",
                    status: "failed",
                    error_class: "uv_exit",
                    exit_code: Some(17)
                },
                Record {
                    stage: "download",
                    status: "succeeded",
                    error_class: "none",
                    exit_code: None
                },
            ]
        );
    }
}
