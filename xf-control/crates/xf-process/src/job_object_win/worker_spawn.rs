use std::os::windows::io::{AsRawHandle, FromRawHandle, IntoRawHandle, OwnedHandle};

use serde::{Deserialize, Serialize};
use windows::Win32::Foundation::{
    DuplicateHandle, BOOL, DUPLICATE_HANDLE_OPTIONS, DUPLICATE_SAME_ACCESS, HANDLE,
};
use windows::Win32::System::JobObjects::IsProcessInJob;
use windows::Win32::System::Threading::{
    GetCurrentProcess, OpenProcess, PROCESS_CREATE_PROCESS, PROCESS_QUERY_LIMITED_INFORMATION,
    PROCESS_SYNCHRONIZE,
};

use super::stdio::{self, ChildStdio};
use super::{ChildOutput, JobBoundChild, ProcessError, RawProcessSpawn};

/// One pending adapter launch. The API retains this handle before the Worker can spawn.
pub struct PendingAdapterJob {
    job: OwnedHandle,
    stdio: ChildStdio,
    output: ChildOutput,
}

#[derive(Serialize, Deserialize)]
pub struct WorkerSpawnRequest {
    spec: RawProcessSpawn,
    job: isize,
    parent: isize,
    #[serde(default)]
    stdio: Option<[isize; 3]>,
}

impl PendingAdapterJob {
    pub fn new() -> Result<Self, ProcessError> {
        let job = JobBoundChild::create_job()?;
        let (stdio, output) = stdio::capture()?;
        Ok(Self { job, stdio, output })
    }

    pub fn request(
        &self,
        worker: &JobBoundChild,
        spec: RawProcessSpawn,
    ) -> Result<WorkerSpawnRequest, ProcessError> {
        let current = unsafe { GetCurrentProcess() };
        // The caller must close the Worker on protocol failure, so it also releases any
        // duplicated handles that it never received or consumed.
        let job = duplicate_into(
            worker,
            HANDLE(self.job.as_raw_handle() as isize),
            0,
            DUPLICATE_SAME_ACCESS,
        )?;
        let parent = duplicate_into(
            worker,
            current,
            PROCESS_CREATE_PROCESS.0,
            DUPLICATE_HANDLE_OPTIONS(0),
        )?;
        Ok(WorkerSpawnRequest {
            spec,
            job: job.0,
            parent: parent.0,
            // The explicit parent of the new process is the API. The kernel resolves
            // the inheritable standard handles in that process's handle table.
            stdio: Some(self.stdio.handles().map(|handle| handle.0)),
        })
    }

    pub fn adopt(self, pid: u32) -> Result<(JobBoundChild, ChildOutput), ProcessError> {
        let Self { job, stdio, output } = self;
        drop(stdio);
        let raw_process = unsafe {
            OpenProcess(
                PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_SYNCHRONIZE,
                false,
                pid,
            )
        }
        .map_err(|source| ProcessError::Win32 {
            op: "OpenProcess(adapter)",
            source,
        })?;
        let process = unsafe { OwnedHandle::from_raw_handle(raw_process.0 as _) };
        let raw_job = HANDLE(job.as_raw_handle() as isize);
        let mut member = BOOL(0);
        unsafe { IsProcessInJob(raw_process, raw_job, &mut member) }.map_err(|source| {
            ProcessError::Win32 {
                op: "IsProcessInJob(adapter)",
                source,
            }
        })?;
        if !member.as_bool() {
            return Err(ProcessError::InvalidSpec(
                "Worker returned a process outside the adapter Job".into(),
            ));
        }
        Ok((
            JobBoundChild {
                job: HANDLE(job.into_raw_handle() as isize),
                process: HANDLE(process.into_raw_handle() as isize),
                pid,
            },
            output,
        ))
    }
}

fn duplicate_into(
    worker: &JobBoundChild,
    source_handle: HANDLE,
    access: u32,
    options: DUPLICATE_HANDLE_OPTIONS,
) -> Result<HANDLE, ProcessError> {
    let mut remote = HANDLE::default();
    unsafe {
        DuplicateHandle(
            GetCurrentProcess(),
            source_handle,
            worker.process,
            &mut remote,
            access,
            false,
            options,
        )
    }
    .map_err(|source| ProcessError::Win32 {
        op: "DuplicateHandle(Worker)",
        source,
    })?;
    Ok(remote)
}

impl WorkerSpawnRequest {
    pub fn captures_output(&self) -> bool {
        self.stdio.is_some()
    }

    /// Starts the adapter using a pair of handles sent over the authenticated Worker channel.
    ///
    /// # Safety
    /// Both handle values must be different, valid handles duplicated into this process for
    /// this request. They must not be used again after this function takes ownership of them.
    /// The optional standard handles must remain live in the explicit parent until spawn returns.
    pub unsafe fn spawn(self) -> Result<(OwnedHandle, u32), ProcessError> {
        let job = unsafe { OwnedHandle::from_raw_handle(self.job as _) };
        let parent = unsafe { OwnedHandle::from_raw_handle(self.parent as _) };
        let stdio = self.stdio.map(|handles| handles.map(HANDLE));
        JobBoundChild::spawn_in_job(&self.spec, &job, stdio, Some(&parent), || {}, |_| {})
    }
}

#[cfg(test)]
mod tests {
    use std::io::{BufRead, BufReader, Read, Write};

    use super::*;

    const FIXTURE_ROLE: &str = "XF_PROCESS_PIPE_TEST_ROLE";

    fn fixture_spec(role: &str, test_name: &str) -> RawProcessSpawn {
        RawProcessSpawn {
            executable: std::env::current_exe().unwrap(),
            args: vec!["--exact".into(), test_name.into(), "--nocapture".into()],
            current_dir: None,
            env: std::env::vars().chain([(FIXTURE_ROLE.into(), role.into())]).collect(),
        }
    }

    fn adapter_spec() -> RawProcessSpawn {
        fixture_spec("adapter", "job_object_win::worker_spawn::tests::adapter_fixture")
    }

    #[test]
    fn adapter_fixture() {
        if std::env::var(FIXTURE_ROLE).as_deref() == Ok("adapter") {
            println!("fixture standard output");
            eprintln!("fixture standard error");
            std::process::exit(17);
        }
    }

    #[test]
    fn broker_fixture() {
        if std::env::var(FIXTURE_ROLE).as_deref() != Ok("broker") {
            return;
        }
        let mut line = String::new();
        std::io::stdin().read_line(&mut line).unwrap();
        let handles: Vec<isize> =
            line.split_ascii_whitespace().map(|value| value.parse().unwrap()).collect();
        let request = WorkerSpawnRequest {
            spec: adapter_spec(),
            job: handles[0],
            parent: handles[1],
            stdio: Some(handles[2..].try_into().unwrap()),
        };
        let (process, pid) = unsafe { request.spawn() }.unwrap();
        println!("adapter pid: {pid}");
        line.clear();
        std::io::stdin().read_line(&mut line).unwrap();
        drop(process);
    }

    fn assert_captured(child: JobBoundChild, mut output: ChildOutput) {
        assert_eq!(child.wait_timeout(5_000).unwrap(), Some(17));
        assert_eq!(child.exit_monitor().unwrap().wait().unwrap(), 17);
        let mut stdout = String::new();
        let mut stderr = String::new();
        output.stdout.read_to_string(&mut stdout).unwrap();
        output.stderr.read_to_string(&mut stderr).unwrap();
        assert!(stdout.contains("fixture standard output"), "{stdout:?}");
        assert!(stderr.contains("fixture standard error"), "{stderr:?}");
        assert!(child.wait_job_empty(5_000).unwrap());
    }

    #[test]
    fn captures_diagnostics_for_direct_and_brokered_children() {
        let (direct, output) = JobBoundChild::spawn_captured(&adapter_spec()).unwrap();
        assert_captured(direct, output);

        let spec = fixture_spec("broker", "job_object_win::worker_spawn::tests::broker_fixture");
        let stderr = std::fs::OpenOptions::new().write(true).open("NUL").unwrap();
        let (broker, mut input, output) = JobBoundChild::spawn_piped(&spec, stderr).unwrap();
        let pending = PendingAdapterJob::new().unwrap();
        let request = pending.request(&broker, adapter_spec()).unwrap();
        let [stdin, stdout, stderr] = request.stdio.unwrap();
        writeln!(input, "{} {} {stdin} {stdout} {stderr}", request.job, request.parent).unwrap();
        let (reply, received) = std::sync::mpsc::sync_channel(1);
        std::thread::spawn(move || {
            let pid = BufReader::new(output).lines().map_while(Result::ok).find_map(|line| {
                line.strip_prefix("adapter pid: ").and_then(|value| value.parse().ok())
            });
            let _ = reply.send(pid);
        });
        let pid = received.recv_timeout(std::time::Duration::from_secs(5))
            .expect("broker did not report adapter PID").expect("broker did not start adapter");
        let (child, output) = pending.adopt(pid).unwrap();
        assert_captured(child, output);
        drop(input);
        assert!(broker.wait_job_empty(5_000).unwrap());
    }
}
