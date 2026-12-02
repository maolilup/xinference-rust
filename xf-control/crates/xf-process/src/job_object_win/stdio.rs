use std::io::PipeReader;
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};

use windows::Win32::Foundation::{DuplicateHandle, BOOL, DUPLICATE_SAME_ACCESS, HANDLE};
use windows::Win32::System::Threading::GetCurrentProcess;

use super::ProcessError;

pub(super) struct ChildStdio([OwnedHandle; 3]);

pub struct ChildOutput {
    pub stdout: PipeReader,
    pub stderr: PipeReader,
}

pub(super) fn capture() -> Result<(ChildStdio, ChildOutput), ProcessError> {
    let (stdin, _stdin_writer) = std::io::pipe()?;
    let (stdout, stdout_writer) = std::io::pipe()?;
    let (stderr, stderr_writer) = std::io::pipe()?;
    let stdio = ChildStdio::new(&stdin, &stdout_writer, &stderr_writer)?;
    Ok((stdio, ChildOutput { stdout, stderr }))
}

impl ChildStdio {
    pub(super) fn new(
        stdin: &impl AsRawHandle,
        stdout: &impl AsRawHandle,
        stderr: &impl AsRawHandle,
    ) -> Result<Self, ProcessError> {
        Ok(Self([
            inheritable_copy(stdin)?,
            inheritable_copy(stdout)?,
            inheritable_copy(stderr)?,
        ]))
    }

    pub(super) fn handles(&self) -> [HANDLE; 3] {
        let [stdin, stdout, stderr] = &self.0;
        [stdin, stdout, stderr].map(|handle| HANDLE(handle.as_raw_handle() as isize))
    }
}

fn inheritable_copy(handle: &impl AsRawHandle) -> Result<OwnedHandle, ProcessError> {
    duplicate(HANDLE(handle.as_raw_handle() as isize), true)
}

pub(super) fn duplicate(handle: HANDLE, inheritable: bool) -> Result<OwnedHandle, ProcessError> {
    let mut duplicate = HANDLE::default();
    unsafe {
        let process = GetCurrentProcess();
        DuplicateHandle(
            process,
            handle,
            process,
            &mut duplicate,
            0,
            BOOL::from(inheritable),
            DUPLICATE_SAME_ACCESS,
        )
        .map_err(|source| ProcessError::Win32 {
            op: "DuplicateHandle(child process or standard stream)",
            source,
        })?;
        Ok(OwnedHandle::from_raw_handle(duplicate.0 as _))
    }
}
