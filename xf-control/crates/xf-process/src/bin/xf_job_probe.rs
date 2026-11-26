use std::collections::BTreeMap;
use std::env;
use std::io::{self, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::Duration;

use windows::Win32::System::Threading::GetCurrentThreadId;
use xf_process::{JobBoundChild, RawProcessSpawn};

/// Shared in-memory forensic phase state read externally via Win32 `ReadProcessMemory`
/// AFTER `SuspendThread`, eliminating pipe-buffering ambiguity and bracketing the exact
/// `CreateProcessW` call with a single `SeqCst` atomic store on entry and exit.
///
/// Phase values:
/// - `0`: `before_create_process_w` (pre-CreateProcessW prep / between iterations)
/// - `1`: `inside_create_process_w` (set 1 instruction before `CreateProcessW`, cleared immediately upon return)
/// - `2`: `after_create_process_w` (returned from `CreateProcessW` with `last_pid` populated)
#[repr(C)]
struct ProbeCreateState {
    phase: AtomicU64,
    iteration: AtomicU64,
    last_pid: AtomicU64,
}

static PROBE_STATE: ProbeCreateState = ProbeCreateState {
    phase: AtomicU64::new(0),
    iteration: AtomicU64::new(0),
    last_pid: AtomicU64::new(0),
};

/// Dedicated fault-injection harness binary for verifying `PROC_THREAD_ATTRIBUTE_JOB_LIST`
/// zero-survivor cleanup when the parent Rust process is hard-killed (`TerminateProcess`):
/// - `create_storm`: exports `PROBE_READY TID=<tid> STATE_ADDR=<hex>` and executes tight
///   `JobBoundChild::spawn_with_create_hooks` loops so the external driver can freeze the
///   thread via `SuspendThread`, verify frozen `(phase, CONTEXT.Rip, mapped_module)` via
///   `ReadProcessMemory` + `GetThreadContext` + `K32GetMappedFileNameW`, call `TerminateProcess`,
///   and independently scan the OS process table for zero surviving children.
///   Optional 5th arg `<pre_delay_ms>` pauses briefly in `phase=0` before iteration 0 so
///   explicit `before_create_process_w` verification rounds can freeze deterministically.
///   Optional 6th arg `<post_delay_ms>` pauses briefly in `phase=2` after each `CreateProcessW`
///   so explicit `after_create_process_w` verification rounds can freeze deterministically.
/// - `direct`: spawns a single marked child and prints `SPAWNED_PID=<pid>`.
/// - `grandchild`: spawns a child that spawns a SIGINT-ignoring grandchild.
fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 4 {
        eprintln!(
            "Usage: xf_job_probe <python_exe> <pid_file_or_marker> <mode: create_storm|direct|grandchild> [arg4] [arg5]"
        );
        std::process::exit(2);
    }
    let python_exe = PathBuf::from(&args[1]);
    let target_arg = args[2].clone();
    let mode = args[3].as_str();
    let extra_arg4 = args.get(4).cloned().unwrap_or_default();
    let extra_arg5 = args.get(5).cloned().unwrap_or_default();

    let base_env: BTreeMap<String, String> = env::vars().collect();
    let mut stdout = io::stdout();

    if mode == "create_storm" {
        let pre_delay_ms: u64 = extra_arg4.parse().unwrap_or(0);
        let post_delay_ms: u64 = extra_arg5.parse().unwrap_or(0);
        let tid = unsafe { GetCurrentThreadId() };
        let state_addr = (&PROBE_STATE as *const ProbeCreateState) as usize;

        PROBE_STATE.phase.store(0, Ordering::SeqCst);
        PROBE_STATE.iteration.store(0, Ordering::SeqCst);
        PROBE_STATE.last_pid.store(0, Ordering::SeqCst);

        let _ = writeln!(stdout, "PROBE_READY TID={tid} STATE_ADDR=0x{state_addr:x}");
        let _ = stdout.flush();

        if pre_delay_ms > 0 {
            thread::sleep(Duration::from_millis(pre_delay_ms));
        }

        let mut children: Vec<JobBoundChild> = Vec::with_capacity(40);
        for i in 0..40u64 {
            PROBE_STATE.iteration.store(i, Ordering::SeqCst);
            PROBE_STATE.phase.store(0, Ordering::SeqCst);

            let py_code = format!("import time; time.sleep(120) # {target_arg}_{i}");
            let spec = RawProcessSpawn {
                executable: python_exe.clone(),
                args: vec![
                    "-S".to_string(),
                    "-B".to_string(),
                    "-u".to_string(),
                    "-c".to_string(),
                    py_code,
                ],
                current_dir: None,
                env: base_env.clone(),
            };

            let child = JobBoundChild::spawn_with_create_hooks(
                &spec,
                || {
                    PROBE_STATE.phase.store(1, Ordering::SeqCst);
                },
                |pid| {
                    PROBE_STATE.last_pid.store(pid as u64, Ordering::Relaxed);
                    PROBE_STATE.phase.store(2, Ordering::SeqCst);
                },
            )
            .expect("JobBoundChild::spawn_with_create_hooks failed");

            children.push(child);
            if post_delay_ms > 0 {
                thread::sleep(Duration::from_millis(post_delay_ms));
            }
        }
        thread::sleep(Duration::from_secs(120));
        drop(children);
        return;
    }

    let mut child_env = base_env;
    child_env.insert("XF_PROBE_CHILD_PID_FILE".to_string(), target_arg);
    if !extra_arg4.is_empty() {
        child_env.insert("XF_PROBE_GRANDCHILD_PID_FILE".to_string(), extra_arg4);
    }

    let py_code = match mode {
        "grandchild" => {
            "import os, sys, time, subprocess; \
             f = open(os.environ['XF_PROBE_CHILD_PID_FILE'], 'w'); f.write(str(os.getpid())); f.close(); \
             gc_code = 'import os, signal, time; signal.signal(signal.SIGINT, signal.SIG_IGN); g = open(os.environ[\"XF_PROBE_GRANDCHILD_PID_FILE\"], \"w\"); g.write(str(os.getpid())); g.close(); time.sleep(120)'; \
             subprocess.Popen([sys.executable, '-S', '-B', '-u', '-c', gc_code]); \
             time.sleep(120)"
        }
        _ => {
            "import os, time; \
             f = open(os.environ['XF_PROBE_CHILD_PID_FILE'], 'w'); f.write(str(os.getpid())); f.close(); \
             time.sleep(120)"
        }
    };

    let spec = RawProcessSpawn {
        executable: python_exe,
        args: vec![
            "-S".to_string(),
            "-B".to_string(),
            "-u".to_string(),
            "-c".to_string(),
            py_code.to_string(),
        ],
        current_dir: None,
        env: child_env,
    };

    let child = JobBoundChild::spawn(&spec).expect("JobBoundChild::spawn failed");
    let _ = writeln!(stdout, "SPAWNED_PID={}", child.pid());
    let _ = stdout.flush();
    thread::sleep(Duration::from_secs(120));
    drop(child);
}
