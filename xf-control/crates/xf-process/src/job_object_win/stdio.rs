use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};

use windows::Win32::Foundation::{DuplicateHandle, BOOL, DUPLICATE_SAME_ACCESS, HANDLE};
use windows::Win32::System::Threading::GetCurrentProcess;

use super::ProcessError;

pub(super) struct ChildStdio([OwnedHandle; 3]);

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
    let mut duplicate = HANDLE::default();
    unsafe {
        let process = GetCurrentProcess();
        DuplicateHandle(
            process,
            HANDLE(handle.as_raw_handle() as isize),
            process,
            &mut duplicate,
            0,
            BOOL(1),
            DUPLICATE_SAME_ACCESS,
        )
        .map_err(|source| ProcessError::Win32 {
            op: "DuplicateHandle(child standard stream)",
            source,
        })?;
        Ok(OwnedHandle::from_raw_handle(duplicate.0 as _))
    }
}
