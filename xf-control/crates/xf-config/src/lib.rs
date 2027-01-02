pub mod abi_base_config;
mod audit_log_config;
mod model_request_log_config;
pub use model_request_log_config::ModelRequestLogConfig;
pub mod elasticsearch_config;
pub mod idle_sleep_config;
pub mod ipc_limits;
mod model_load_timeouts;
pub mod rate_limit_config;
pub mod resolved_paths;
pub mod runtime_config;

pub use abi_base_config::AbiBaseConfig;
pub use audit_log_config::AuditLogConfig;
pub use elasticsearch_config::{
    ElasticsearchConfig, DEFAULT_ES_INDEX, DEFAULT_ES_TIMEOUT_SECS,
    DEFAULT_MODEL_REQUEST_ES_INDEX,
};
pub use idle_sleep_config::{
    IdleSleepPolicy, DEFAULT_IDLE_EXIT_SECONDS, DEFAULT_IDLE_REAPER_POLL_MS,
    DEFAULT_IDLE_UNLOAD_SECONDS, MAX_IDLE_TIMEOUT_SECONDS,
};
pub use model_load_timeouts::{ModelLoadTimeouts, ProvisionTimeouts};
pub use ipc_limits::{
    IpcRuntimeConfig, DEFAULT_CANCEL_WAIT_WINDOW_MS, DEFAULT_DATA_CHUNK_BYTES,
    DEFAULT_HELLO_TIMEOUT_MS, DEFAULT_SETTLED_CAPACITY, DEFAULT_SHUTDOWN_GRACE_MS,
    HARD_MAX_DATA_CHUNK_BYTES, HARD_MAX_FRAME_BYTES, HARD_MAX_QUEUE_DEPTH,
    HARD_MAX_SETTLED_CAPACITY, IPC_INNER_HEADER_BYTES, IPC_PROTOCOL_MAGIC, IPC_PROTOCOL_VERSION,
};
pub use rate_limit_config::{
    ConfigError, RateLimitLayerConfig, RateLimitSettings, DEFAULT_IP_BAN_SECONDS,
    DEFAULT_IP_MAX_FAILURES, DEFAULT_IP_WINDOW_SECONDS, DEFAULT_KEY_BAN_SECONDS,
    DEFAULT_KEY_MAX_FAILURES, DEFAULT_KEY_WINDOW_SECONDS,
};
pub use resolved_paths::{
    model_paths_overlap, normalize_path_for_containment, ResolvedStatePaths, StatePathKind,
    StatePathSpec, ISOLATED_STATE_ENV_VARS,
};
pub use runtime_config::{
    AuthRuntimeConfig, DEFAULT_ACCESS_TOKEN_EXPIRE_MINUTES, DEFAULT_PASSWORD_MIN_LENGTH,
    DEFAULT_REFRESH_TOKEN_EXPIRE_DAYS,
};
