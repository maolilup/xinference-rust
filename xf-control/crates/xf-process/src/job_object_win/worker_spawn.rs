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

use super::{JobBoundChild, ProcessError, RawProcessSpawn};

/// One pending adapter launch. The API retains this handle before the Worker can spawn.
pub struct PendingAdapterJob(OwnedHandle);

#[derive(Serialize, Deserialize)]
pub struct WorkerSpawnRequest {
    spec: RawProcessSpawn,
    job: isize,
    parent: isize,
}

impl PendingAdapterJob {
    pub fn new() -> Result<Self, ProcessError> {
        JobBoundChild::create_job().map(Self)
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
            HANDLE(self.0.as_raw_handle() as isize),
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
        })
    }

    pub fn adopt(self, pid: u32) -> Result<JobBoundChild, ProcessError> {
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
        let job = HANDLE(self.0.as_raw_handle() as isize);
        let mut member = BOOL(0);
        unsafe { IsProcessInJob(raw_process, job, &mut member) }.map_err(|source| {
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
        Ok(JobBoundChild {
            job: HANDLE(self.0.into_raw_handle() as isize),
            process: HANDLE(process.into_raw_handle() as isize),
            pid,
        })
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
    /// Starts the adapter using a pair of handles sent over the authenticated Worker channel.
    ///
    /// # Safety
    /// Both handle values must be different, valid handles duplicated into this process for
    /// this request. They must not be used again after this function takes ownership of them.
    pub unsafe fn spawn(self) -> Result<u32, ProcessError> {
        let job = unsafe { OwnedHandle::from_raw_handle(self.job as _) };
        let parent = unsafe { OwnedHandle::from_raw_handle(self.parent as _) };
        let (_process, pid) =
            JobBoundChild::spawn_in_job(&self.spec, &job, None, Some(&parent), || {}, |_| {})?;
        Ok(pid)
    }
}
