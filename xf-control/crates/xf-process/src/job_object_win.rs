use std::collections::BTreeMap;
use std::ffi::OsStr;
use std::fs::File;
use std::io::{PipeReader, PipeWriter};
use std::mem::size_of;
use std::os::windows::ffi::OsStrExt;
use std::os::windows::io::{AsRawHandle, FromRawHandle, IntoRawHandle, OwnedHandle};
use std::path::{Path, PathBuf};
use std::ptr::{null, null_mut};
use std::thread;
use std::time::{Duration, Instant};

use thiserror::Error;
use windows::core::{PCWSTR, PWSTR};
use windows::Win32::Foundation::{
    CloseHandle, BOOL, ERROR_INSUFFICIENT_BUFFER, HANDLE, STILL_ACTIVE, WAIT_OBJECT_0,
};
use windows::Win32::Security::SECURITY_ATTRIBUTES;
use windows::Win32::System::JobObjects::{
    CreateJobObjectW, JobObjectBasicAccountingInformation, JobObjectExtendedLimitInformation,
    QueryInformationJobObject, SetInformationJobObject, TerminateJobObject,
    JOBOBJECT_BASIC_ACCOUNTING_INFORMATION, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
    JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
};
use windows::Win32::System::Threading::{
    CreateProcessW, DeleteProcThreadAttributeList, GetExitCodeProcess,
    InitializeProcThreadAttributeList, UpdateProcThreadAttribute, WaitForSingleObject,
    CREATE_NO_WINDOW, CREATE_UNICODE_ENVIRONMENT, EXTENDED_STARTUPINFO_PRESENT,
    LPPROC_THREAD_ATTRIBUTE_LIST, PROCESS_INFORMATION, PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
    PROC_THREAD_ATTRIBUTE_JOB_LIST, STARTF_USESTDHANDLES, STARTUPINFOEXW, STARTUPINFOW,
};

mod stdio;
pub mod worker_spawn;
pub use stdio::ChildOutput;

pub struct ChildExitMonitor(OwnedHandle);

impl ChildExitMonitor {
    /// Wait without keeping the Job itself alive.
    pub fn wait(self) -> Result<u32, ProcessError> {
        let handle = HANDLE(self.0.as_raw_handle() as isize);
        if unsafe { WaitForSingleObject(handle, u32::MAX) } != WAIT_OBJECT_0 {
            return Err(ProcessError::Win32 {
                op: "WaitForSingleObject(child diagnostics)",
                source: windows::core::Error::from_win32(),
            });
        }
        let mut code = 0;
        unsafe { GetExitCodeProcess(handle, &mut code) }.map_err(|source| ProcessError::Win32 {
            op: "GetExitCodeProcess(child diagnostics)",
            source,
        })?;
        Ok(code)
    }
}

#[derive(Debug, Error)]
pub enum ProcessError {
    #[error("Win32 API `{op}` failed: {source}")]
    Win32 {
        op: &'static str,
        #[source]
        source: windows::core::Error,
    },
    #[error("invalid spawn specification: {0}")]
    InvalidSpec(String),
    #[error("Job Object still has {active_processes} active process(es) after {timeout_ms} ms")]
    JobNotEmpty {
        active_processes: u32,
        timeout_ms: u64,
    },
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

#[derive(Debug, Clone)]
pub struct JobShutdownSummary {
    pub forced_terminate: bool,
    pub active_processes_after: u32,
    pub wait_elapsed_ms: f64,
}

/// Pure specification for spawning a Job-bound Win32 child process.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct RawProcessSpawn {
    pub executable: PathBuf,
    pub args: Vec<String>,
    pub current_dir: Option<PathBuf>,
    pub env: BTreeMap<String, String>,
}

/// RAII handle to a Windows child process atomically created inside an anonymous,
/// non-inheritable Job Object with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`.
///
/// Even if the parent Rust process is hard-killed (`TerminateProcess` / Task Manager)
/// during or immediately after `CreateProcessW`, the Windows kernel automatically
/// closes the Job handle and terminates the entire descendant process tree.
pub struct JobBoundChild {
    job: HANDLE,
    process: HANDLE,
    pid: u32,
}

// Win32 HANDLEs for Job Objects and Processes are safe to send across threads when owned exclusively.
unsafe impl Send for JobBoundChild {}
unsafe impl Sync for JobBoundChild {}

impl JobBoundChild {
    pub fn spawn(spec: &RawProcessSpawn) -> Result<Self, ProcessError> {
        Self::spawn_with_create_hooks(spec, || {}, |_| {})
    }

    /// Redirect stdout and stderr to distinct, privately inherited pipes.
    pub fn spawn_captured(spec: &RawProcessSpawn) -> Result<(Self, ChildOutput), ProcessError> {
        let (stdio, output) = stdio::capture()?;
        let child = Self::spawn_inner(spec, Some(stdio.handles()), || {}, |_| {})?;
        Ok((child, output))
    }

    pub fn exit_monitor(&self) -> Result<ChildExitMonitor, ProcessError> {
        stdio::duplicate(self.process, false).map(ChildExitMonitor)
    }

    /// Spawn with privately redirected standard streams and return the parent's pipe ends.
    pub fn spawn_piped(
        spec: &RawProcessSpawn,
        stderr: File,
    ) -> Result<(Self, PipeWriter, PipeReader), ProcessError> {
        let (child_stdin, stdin) = std::io::pipe()?;
        let (stdout, child_stdout) = std::io::pipe()?;
        // Use inheritable copies only for the three child ends, and close them as soon
        // as CreateProcessW returns so the parent's copies cannot keep the pipes open.
        let stdio = stdio::ChildStdio::new(&child_stdin, &child_stdout, &stderr)?;
        let child = Self::spawn_inner(spec, Some(stdio.handles()), || {}, |_| {})?;
        Ok((child, stdin, stdout))
    }

    /// Spawn a Job-bound child with zero-overhead hooks executed immediately before and
    /// immediately after the raw Win32 `CreateProcessW` call (after all Job Object,
    /// `PROC_THREAD_ATTRIBUTE_LIST`, command-line, and environment preparation completes,
    /// and before attribute-list teardown). Used by `xf_job_probe` for forensic phase tracking.
    pub fn spawn_with_create_hooks<FBefore, FAfter>(
        spec: &RawProcessSpawn,
        before_create_process: FBefore,
        after_create_process: FAfter,
    ) -> Result<Self, ProcessError>
    where
        FBefore: FnOnce(),
        FAfter: FnOnce(u32),
    {
        Self::spawn_inner(spec, None, before_create_process, after_create_process)
    }

    fn spawn_inner<FBefore, FAfter>(
        spec: &RawProcessSpawn,
        stdio: Option<[HANDLE; 3]>,
        before_create_process: FBefore,
        after_create_process: FAfter,
    ) -> Result<Self, ProcessError>
    where
        FBefore: FnOnce(),
        FAfter: FnOnce(u32),
    {
        let job = Self::create_job()?;
        let (process, pid) = Self::spawn_in_job(
            spec, &job, stdio, None, before_create_process, after_create_process,
        )?;
        Ok(Self {
            job: HANDLE(job.into_raw_handle() as isize),
            process: HANDLE(process.into_raw_handle() as isize),
            pid,
        })
    }

    fn create_job() -> Result<OwnedHandle, ProcessError> {
        // 1. Create anonymous, non-inheritable Job Object with KILL_ON_JOB_CLOSE.
        let sa = SECURITY_ATTRIBUTES {
            nLength: size_of::<SECURITY_ATTRIBUTES>() as u32,
            lpSecurityDescriptor: null_mut(),
            bInheritHandle: BOOL(0),
        };
        let job = unsafe { CreateJobObjectW(Some(&sa), PCWSTR::null()) }.map_err(|e| {
            ProcessError::Win32 {
                op: "CreateJobObjectW",
                source: e,
            }
        })?;

        let mut limits = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        if let Err(e) = unsafe {
            SetInformationJobObject(
                job,
                JobObjectExtendedLimitInformation,
                (&limits as *const JOBOBJECT_EXTENDED_LIMIT_INFORMATION).cast(),
                size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
            )
        } {
            unsafe {
                let _ = CloseHandle(job);
            }
            return Err(ProcessError::Win32 {
                op: "SetInformationJobObject",
                source: e,
            });
        }
        Ok(unsafe { OwnedHandle::from_raw_handle(job.0 as _) })
    }

    fn spawn_in_job<FBefore, FAfter>(
        spec: &RawProcessSpawn,
        job: &OwnedHandle,
        mut stdio: Option<[HANDLE; 3]>,
        parent: Option<&OwnedHandle>,
        before_create_process: FBefore,
        after_create_process: FAfter,
    ) -> Result<(OwnedHandle, u32), ProcessError>
    where
        FBefore: FnOnce(),
        FAfter: FnOnce(u32),
    {
        if !spec.executable.is_file() {
            return Err(ProcessError::InvalidSpec(format!(
                "executable not found: {}", spec.executable.display()
            )));
        }

        // 2. Initialize PROC_THREAD_ATTRIBUTE_LIST with PROC_THREAD_ATTRIBUTE_JOB_LIST
        //    so the kernel binds the child process into `job` atomically inside CreateProcessW.
        let mut attr_size: usize = 0;
        let attr_count = 1 + u32::from(stdio.is_some()) + u32::from(parent.is_some());
        let init_probe =
            unsafe { InitializeProcThreadAttributeList(LPPROC_THREAD_ATTRIBUTE_LIST(null_mut()), attr_count, 0, &mut attr_size) };
        if init_probe.is_ok() {
            // Unexpected success with NULL buffer; still require non-zero size.
        } else if let Err(e) = init_probe {
            if e.code() != ERROR_INSUFFICIENT_BUFFER.to_hresult() || attr_size == 0 {
                return Err(ProcessError::Win32 {
                    op: "InitializeProcThreadAttributeList(size)",
                    source: e,
                });
            }
        }

        // Align attribute list storage to pointer size.
        let word_count = attr_size.div_ceil(size_of::<usize>());
        let mut attr_storage = vec![0usize; word_count];
        let attr_list = LPPROC_THREAD_ATTRIBUTE_LIST(attr_storage.as_mut_ptr().cast());

        if let Err(e) = unsafe { InitializeProcThreadAttributeList(attr_list, attr_count, 0, &mut attr_size) } {
            return Err(ProcessError::Win32 {
                op: "InitializeProcThreadAttributeList(init)",
                source: e,
            });
        }

        let mut job_list = [HANDLE(job.as_raw_handle() as isize)];
        let update_res = unsafe {
            UpdateProcThreadAttribute(
                attr_list,
                0,
                PROC_THREAD_ATTRIBUTE_JOB_LIST as usize,
                Some(job_list.as_mut_ptr().cast()),
                size_of::<[HANDLE; 1]>(),
                None,
                None,
            )
        };
        if let Err(e) = update_res {
            unsafe {
                DeleteProcThreadAttributeList(attr_list);
            }
            return Err(ProcessError::Win32 {
                op: "UpdateProcThreadAttribute(PROC_THREAD_ATTRIBUTE_JOB_LIST)",
                source: e,
            });
        }

        // A broker is in its own service-owned Job. Anchor the adapter in the API's
        // job ancestry so replacing the broker cannot tear down the adapter.
        let mut parent_handle = parent.map(|h| HANDLE(h.as_raw_handle() as isize));
        if let Some(handle) = &mut parent_handle {
            let result = unsafe {
                UpdateProcThreadAttribute(
                    attr_list, 0,
                    windows::Win32::System::Threading::PROC_THREAD_ATTRIBUTE_PARENT_PROCESS as usize,
                    Some((handle as *mut HANDLE).cast()), size_of::<HANDLE>(), None, None,
                )
            };
            if let Err(source) = result {
                unsafe { DeleteProcThreadAttributeList(attr_list) };
                return Err(ProcessError::Win32 { op: "UpdateProcThreadAttribute(PROC_THREAD_ATTRIBUTE_PARENT_PROCESS)", source });
            }
        }

        // 3. Build command line, Unicode environment block, and STARTUPINFOEXW.
        let app_wide = to_wide_null(spec.executable.as_os_str());
        let mut cmd_wide = build_command_line(&spec.executable, &spec.args);
        let env_block = build_unicode_env_block(&spec.env);
        let cwd_wide = spec.current_dir.as_deref().map(|d| to_wide_null(d.as_os_str()));

        let mut startup = STARTUPINFOEXW {
            StartupInfo: STARTUPINFOW {
                cb: size_of::<STARTUPINFOEXW>() as u32,
                ..Default::default()
            },
            lpAttributeList: attr_list,
        };
        if let Some(handles) = &mut stdio {
            if let Err(e) = unsafe {
                UpdateProcThreadAttribute(
                    attr_list,
                    0,
                    PROC_THREAD_ATTRIBUTE_HANDLE_LIST as usize,
                    Some(handles.as_mut_ptr().cast()),
                    size_of::<[HANDLE; 3]>(),
                    None,
                    None,
                )
            } {
                unsafe {
                    DeleteProcThreadAttributeList(attr_list);
                }
                return Err(ProcessError::Win32 {
                    op: "UpdateProcThreadAttribute(PROC_THREAD_ATTRIBUTE_HANDLE_LIST)",
                    source: e,
                });
            }
            let [stdin, stdout, stderr] = *handles;
            startup.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
            startup.StartupInfo.hStdInput = stdin;
            startup.StartupInfo.hStdOutput = stdout;
            startup.StartupInfo.hStdError = stderr;
        }
        let mut proc_info = PROCESS_INFORMATION::default();

        let flags = EXTENDED_STARTUPINFO_PRESENT | CREATE_NO_WINDOW | CREATE_UNICODE_ENVIRONMENT;
        before_create_process();
        let create_res = unsafe {
            CreateProcessW(
                PCWSTR(app_wide.as_ptr()),
                PWSTR(cmd_wide.as_mut_ptr()),
                None,
                None,
                BOOL::from(stdio.is_some()),
                flags,
                Some(env_block.as_ptr().cast()),
                cwd_wide
                    .as_ref()
                    .map(|w| PCWSTR(w.as_ptr()))
                    .unwrap_or(PCWSTR(null())),
                &mut startup.StartupInfo,
                &mut proc_info,
            )
        };
        if create_res.is_ok() {
            after_create_process(proc_info.dwProcessId);
        }

        unsafe {
            DeleteProcThreadAttributeList(attr_list);
        }

        if let Err(e) = create_res {
            return Err(ProcessError::Win32 {
                op: "CreateProcessW",
                source: e,
            });
        }

        // Thread handle is not needed once started.
        unsafe {
            let _ = CloseHandle(proc_info.hThread);
        }

        Ok((unsafe { OwnedHandle::from_raw_handle(proc_info.hProcess.0 as _) }, proc_info.dwProcessId))
    }

    pub fn pid(&self) -> u32 {
        self.pid
    }

    /// Returns `Some(exit_code)` if the process has exited, or `None` if still running.
    pub fn try_exit_code(&self) -> Result<Option<u32>, ProcessError> {
        let mut code: u32 = 0;
        unsafe { GetExitCodeProcess(self.process, &mut code) }.map_err(|e| ProcessError::Win32 {
            op: "GetExitCodeProcess",
            source: e,
        })?;
        if code == STILL_ACTIVE.0 as u32 {
            Ok(None)
        } else {
            Ok(Some(code))
        }
    }

    /// Wait up to `timeout_ms` milliseconds for the main child process to exit cleanly.
    pub fn wait_timeout(&self, timeout_ms: u32) -> Result<Option<u32>, ProcessError> {
        let wait = unsafe { WaitForSingleObject(self.process, timeout_ms) };
        if wait == WAIT_OBJECT_0 {
            self.try_exit_code()
        } else {
            Ok(None)
        }
    }

    /// Query the OS kernel for the current number of active processes inside this Job Object
    /// (main child plus all descendant subprocesses such as FFmpeg or worker helpers).
    pub fn active_process_count(&self) -> Result<u32, ProcessError> {
        let mut info = JOBOBJECT_BASIC_ACCOUNTING_INFORMATION::default();
        unsafe {
            QueryInformationJobObject(
                self.job,
                JobObjectBasicAccountingInformation,
                (&mut info as *mut JOBOBJECT_BASIC_ACCOUNTING_INFORMATION).cast(),
                size_of::<JOBOBJECT_BASIC_ACCOUNTING_INFORMATION>() as u32,
                None,
            )
        }
        .map_err(|e| ProcessError::Win32 {
            op: "QueryInformationJobObject",
            source: e,
        })?;
        Ok(info.ActiveProcesses)
    }

    /// Poll `ActiveProcesses` until the entire Job Object reaches 0 active processes or times out.
    pub fn wait_job_empty(&self, timeout_ms: u64) -> Result<bool, ProcessError> {
        let deadline = Instant::now() + Duration::from_millis(timeout_ms);
        loop {
            if self.active_process_count()? == 0 {
                return Ok(true);
            }
            if Instant::now() >= deadline {
                return Ok(false);
            }
            thread::sleep(Duration::from_millis(10));
        }
    }

    /// Immediately terminate the entire Job Object process tree (child + all descendants).
    pub fn terminate_tree(&self) -> Result<(), ProcessError> {
        terminate_job_handle(self.job)
    }

    /// Wait up to `grace_ms` for the entire Job Object process tree to exit gracefully.
    /// If any process remains active, invoke `TerminateJobObject` (propagating any Win32 error)
    /// and wait up to `kill_wait_ms` until `ActiveProcesses == 0`.
    pub fn shutdown_and_wait_job_empty(
        &self,
        grace_ms: u64,
        kill_wait_ms: u64,
    ) -> Result<JobShutdownSummary, ProcessError> {
        let t0 = Instant::now();
        if self.wait_job_empty(grace_ms)? {
            return Ok(JobShutdownSummary {
                forced_terminate: false,
                active_processes_after: 0,
                wait_elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            });
        }

        // Graceful exit timed out with active process(es) still in the Job: hard-terminate tree
        // and propagate any Win32 failure instead of silently ignoring it.
        self.terminate_tree()?;
        if self.wait_job_empty(kill_wait_ms)? {
            return Ok(JobShutdownSummary {
                forced_terminate: true,
                active_processes_after: 0,
                wait_elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            });
        }

        let remaining = self.active_process_count()?;
        Err(ProcessError::JobNotEmpty {
            active_processes: remaining,
            timeout_ms: grace_ms + kill_wait_ms,
        })
    }
}

pub(crate) fn terminate_job_handle(job: HANDLE) -> Result<(), ProcessError> {
    unsafe { TerminateJobObject(job, 1) }.map_err(|e| ProcessError::Win32 {
        op: "TerminateJobObject",
        source: e,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn terminate_job_object_propagates_win32_error_on_invalid_handle() {
        let res = terminate_job_handle(HANDLE(0));
        assert!(matches!(
            res,
            Err(ProcessError::Win32 {
                op: "TerminateJobObject",
                ..
            })
        ));
    }
}

impl Drop for JobBoundChild {
    fn drop(&mut self) {
        unsafe {
            let _ = TerminateJobObject(self.job, 1);
            let _ = CloseHandle(self.job);
            let _ = CloseHandle(self.process);
        }
    }
}

fn to_wide_null(s: &OsStr) -> Vec<u16> {
    s.encode_wide().chain(std::iter::once(0)).collect()
}

/// Quote arguments according to Windows CommandLineToArgvW rules.
pub fn quote_windows_arg(arg: &str) -> String {
    if !arg.is_empty() && !arg.chars().any(|c| c == ' ' || c == '\t' || c == '"') {
        return arg.to_string();
    }
    let mut out = String::with_capacity(arg.len() + 2);
    out.push('"');
    let mut backslashes = 0usize;
    for ch in arg.chars() {
        match ch {
            '\\' => backslashes += 1,
            '"' => {
                for _ in 0..(backslashes * 2 + 1) {
                    out.push('\\');
                }
                out.push('"');
                backslashes = 0;
            }
            _ => {
                for _ in 0..backslashes {
                    out.push('\\');
                }
                backslashes = 0;
                out.push(ch);
            }
        }
    }
    for _ in 0..(backslashes * 2) {
        out.push('\\');
    }
    out.push('"');
    out
}

fn build_command_line(exe: &Path, args: &[String]) -> Vec<u16> {
    let mut parts = Vec::with_capacity(args.len() + 1);
    parts.push(quote_windows_arg(&exe.to_string_lossy()));
    for arg in args {
        parts.push(quote_windows_arg(arg));
    }
    let joined = parts.join(" ");
    joined.encode_utf16().chain(std::iter::once(0)).collect()
}

fn build_unicode_env_block(env: &BTreeMap<String, String>) -> Vec<u16> {
    // Win32 CREATE_UNICODE_ENVIRONMENT requires case-insensitive sorted KEY=VALUE entries
    // terminated by a NUL, plus a trailing NUL.
    let mut entries: Vec<(&String, &String)> = env.iter().collect();
    entries.sort_by(|a, b| a.0.to_ascii_uppercase().cmp(&b.0.to_ascii_uppercase()));

    let mut block = Vec::new();
    for (k, v) in entries {
        for unit in k.encode_utf16() {
            block.push(unit);
        }
        block.push(b'=' as u16);
        for unit in v.encode_utf16() {
            block.push(unit);
        }
        block.push(0);
    }
    if block.is_empty() {
        block.push(0);
    }
    block.push(0);
    block
}
