pub use xf_config::{
    HARD_MAX_DATA_CHUNK_BYTES, HARD_MAX_FRAME_BYTES, IPC_INNER_HEADER_BYTES, IPC_PROTOCOL_MAGIC,
    IPC_PROTOCOL_VERSION,
};

pub const FLAG_BINARY_PAYLOAD: u8 = 0x01;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum FrameType {
    Hello = 1,
    HelloAck = 2,
    Invoke = 3,
    Chunk = 4,
    End = 5,
    Error = 6,
    Cancel = 7,
    CancelAck = 8,
    Ping = 9,
    Pong = 10,
    LoadModel = 11,
    UnloadModel = 12,
    Shutdown = 13,
    GenerationInvalidated = 14,
}

impl FrameType {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            1 => Some(Self::Hello),
            2 => Some(Self::HelloAck),
            3 => Some(Self::Invoke),
            4 => Some(Self::Chunk),
            5 => Some(Self::End),
            6 => Some(Self::Error),
            7 => Some(Self::Cancel),
            8 => Some(Self::CancelAck),
            9 => Some(Self::Ping),
            10 => Some(Self::Pong),
            11 => Some(Self::LoadModel),
            12 => Some(Self::UnloadModel),
            13 => Some(Self::Shutdown),
            14 => Some(Self::GenerationInvalidated),
            _ => None,
        }
    }
}
