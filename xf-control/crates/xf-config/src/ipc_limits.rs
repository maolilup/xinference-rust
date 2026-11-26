use crate::ConfigError;

/// Fixed protocol wire constants and safety hard caps (never loosened by user config).
pub const IPC_PROTOCOL_MAGIC: [u8; 4] = *b"XFRP";
pub const IPC_PROTOCOL_VERSION: u8 = 1;
pub const IPC_INNER_HEADER_BYTES: usize = 16;

/// Hard maximum binary frame size accepted on either control or data channel (4 MiB).
pub const HARD_MAX_FRAME_BYTES: usize = 4 * 1024 * 1024;
/// Hard maximum payload chunk size on the data channel (64 KiB).
pub const HARD_MAX_DATA_CHUNK_BYTES: usize = 64 * 1024;
/// Hard maximum bounded capacity for `settled_requests` ledger.
pub const HARD_MAX_SETTLED_CAPACITY: usize = 65_536;
/// Hard maximum bounded in-flight queue depth.
pub const HARD_MAX_QUEUE_DEPTH: usize = 1_024;

pub const DEFAULT_HELLO_TIMEOUT_MS: u64 = 15_000;
pub const DEFAULT_CANCEL_WAIT_WINDOW_MS: u64 = 30_000;
pub const DEFAULT_SETTLED_CAPACITY: usize = 4_096;
pub const DEFAULT_DATA_CHUNK_BYTES: usize = 64 * 1024;
pub const DEFAULT_SHUTDOWN_GRACE_MS: u64 = 2_000;
/// M2 enforces single in-flight request per replica; M3 raises this when enabling multiplexing.
pub const DEFAULT_MAX_IN_FLIGHT: usize = 1;
pub const DEFAULT_DATA_QUEUE_BOUND: usize = 64;
pub const DEFAULT_CONTROL_QUEUE_BOUND: usize = 64;

/// Validated IPC runtime knobs bounded by hard protocol safety caps.
#[derive(Debug, Clone)]
pub struct IpcRuntimeConfig {
    pub hello_timeout_ms: u64,
    pub cancel_wait_window_ms: u64,
    pub settled_capacity: usize,
    pub data_chunk_bytes: usize,
    pub shutdown_grace_ms: u64,
    pub max_in_flight: usize,
    pub data_send_queue_bound: usize,
    pub data_recv_queue_bound: usize,
    pub control_queue_bound: usize,
}

impl Default for IpcRuntimeConfig {
    fn default() -> Self {
        Self {
            hello_timeout_ms: DEFAULT_HELLO_TIMEOUT_MS,
            cancel_wait_window_ms: DEFAULT_CANCEL_WAIT_WINDOW_MS,
            settled_capacity: DEFAULT_SETTLED_CAPACITY,
            data_chunk_bytes: DEFAULT_DATA_CHUNK_BYTES,
            shutdown_grace_ms: DEFAULT_SHUTDOWN_GRACE_MS,
            max_in_flight: DEFAULT_MAX_IN_FLIGHT,
            data_send_queue_bound: DEFAULT_DATA_QUEUE_BOUND,
            data_recv_queue_bound: DEFAULT_DATA_QUEUE_BOUND,
            control_queue_bound: DEFAULT_CONTROL_QUEUE_BOUND,
        }
    }
}

impl IpcRuntimeConfig {
    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.hello_timeout_ms == 0 {
            return Err(ConfigError::InvalidValue {
                field: "hello_timeout_ms",
                reason: "must be > 0".to_string(),
            });
        }
        if self.cancel_wait_window_ms == 0 {
            return Err(ConfigError::InvalidValue {
                field: "cancel_wait_window_ms",
                reason: "must be > 0".to_string(),
            });
        }
        if self.settled_capacity == 0 || self.settled_capacity > HARD_MAX_SETTLED_CAPACITY {
            return Err(ConfigError::InvalidValue {
                field: "settled_capacity",
                reason: "must be in 1..=HARD_MAX_SETTLED_CAPACITY".to_string(),
            });
        }
        if self.data_chunk_bytes == 0 || self.data_chunk_bytes > HARD_MAX_DATA_CHUNK_BYTES {
            return Err(ConfigError::InvalidValue {
                field: "data_chunk_bytes",
                reason: "must be in 1..=HARD_MAX_DATA_CHUNK_BYTES".to_string(),
            });
        }
        if self.max_in_flight == 0 || self.max_in_flight > HARD_MAX_QUEUE_DEPTH {
            return Err(ConfigError::InvalidValue {
                field: "max_in_flight",
                reason: "must be in 1..=HARD_MAX_QUEUE_DEPTH".to_string(),
            });
        }
        if self.data_send_queue_bound == 0 || self.data_send_queue_bound > HARD_MAX_QUEUE_DEPTH {
            return Err(ConfigError::InvalidValue {
                field: "data_send_queue_bound",
                reason: "must be in 1..=HARD_MAX_QUEUE_DEPTH".to_string(),
            });
        }
        if self.data_recv_queue_bound == 0 || self.data_recv_queue_bound > HARD_MAX_QUEUE_DEPTH {
            return Err(ConfigError::InvalidValue {
                field: "data_recv_queue_bound",
                reason: "must be in 1..=HARD_MAX_QUEUE_DEPTH".to_string(),
            });
        }
        if self.control_queue_bound == 0 || self.control_queue_bound > HARD_MAX_QUEUE_DEPTH {
            return Err(ConfigError::InvalidValue {
                field: "control_queue_bound",
                reason: "must be in 1..=HARD_MAX_QUEUE_DEPTH".to_string(),
            });
        }
        Ok(())
    }
}
