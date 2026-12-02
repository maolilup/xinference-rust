use std::fs::{File, Metadata};
use std::time::SystemTime;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct ArchiveIdentity {
    len: u64,
    modified: SystemTime,
    platform: PlatformIdentity,
}

impl ArchiveIdentity {
    pub(super) fn read(file: &File, metadata: &Metadata) -> Option<Self> {
        Some(Self {
            len: metadata.len(),
            modified: metadata.modified().ok()?,
            platform: platform_identity(file, metadata)?,
        })
    }
}

#[cfg(windows)]
#[derive(Clone, Copy, PartialEq, Eq)]
struct PlatformIdentity {
    volume: u64,
    id: [u8; 16],
    changed: i64,
}

#[cfg(windows)]
fn platform_identity(file: &File, _: &Metadata) -> Option<PlatformIdentity> {
    use std::mem::size_of;
    use std::os::windows::io::AsRawHandle;

    use windows::Win32::Foundation::HANDLE;
    use windows::Win32::Storage::FileSystem::{
        FileBasicInfo, FileIdInfo, GetFileInformationByHandleEx, FILE_BASIC_INFO, FILE_ID_INFO,
    };

    let handle = HANDLE(file.as_raw_handle() as isize);
    let mut id = FILE_ID_INFO::default();
    let mut basic = FILE_BASIC_INFO::default();
    // The handle is borrowed from the open file and each buffer matches its information class.
    unsafe {
        GetFileInformationByHandleEx(
            handle,
            FileIdInfo,
            std::ptr::from_mut(&mut id).cast(),
            size_of::<FILE_ID_INFO>() as u32,
        )
        .ok()?;
        GetFileInformationByHandleEx(
            handle,
            FileBasicInfo,
            std::ptr::from_mut(&mut basic).cast(),
            size_of::<FILE_BASIC_INFO>() as u32,
        )
        .ok()?;
    }
    Some(PlatformIdentity {
        volume: id.VolumeSerialNumber,
        id: id.FileId.Identifier,
        changed: basic.ChangeTime,
    })
}

#[cfg(unix)]
#[derive(Clone, Copy, PartialEq, Eq)]
struct PlatformIdentity {
    device: u64,
    inode: u64,
    changed: (i64, i64),
}

#[cfg(unix)]
fn platform_identity(_: &File, metadata: &Metadata) -> Option<PlatformIdentity> {
    use std::os::unix::fs::MetadataExt;

    Some(PlatformIdentity {
        device: metadata.dev(),
        inode: metadata.ino(),
        changed: (metadata.ctime(), metadata.ctime_nsec()),
    })
}

#[cfg(not(any(windows, unix)))]
#[derive(Clone, Copy, PartialEq, Eq)]
struct PlatformIdentity;

#[cfg(not(any(windows, unix)))]
fn platform_identity(_: &File, _: &Metadata) -> Option<PlatformIdentity> {
    None
}
