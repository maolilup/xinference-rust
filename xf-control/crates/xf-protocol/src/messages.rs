use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ChannelRole {
    Control,
    Data,
}

/// Handshake payload sent by `xf_adapter` on BOTH control and data connections.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HelloPayload {
    pub token: String,
    pub runtime_id: String,
    pub generation: u64,
    pub role: ChannelRole,
    pub pid: u32,
    pub python_version: String,
    pub python_abi: String,
    pub python_executable: String,
    #[serde(default)]
    pub dont_write_bytecode: bool,
    pub sys_prefix: String,
    pub sys_exec_prefix: String,
    pub sys_base_prefix: String,
    pub sys_base_exec_prefix: String,
    pub venv_root: Option<String>,
    pub skipped_pth_files: Vec<String>,
    pub injected_abi_paths: Vec<String>,
    pub xinference_file: Option<String>,
    pub xinference_version: Option<String>,
    pub xoscar_file: Option<String>,
    pub xoscar_version: Option<String>,
    pub native_modules: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HelloAckPayload {
    pub accepted: bool,
    pub reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InvokeRequest {
    pub method: String,
    pub params: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CancelRequest {
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CancelAckPayload {
    pub request_seq: u64,
    pub status: String,
    pub generation_invalidated: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ErrorPayload {
    pub code: String,
    pub message: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EndPayload {
    pub result: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerationInvalidatedPayload {
    pub reason: String,
    pub closed_watermark: u64,
    pub settled_count: usize,
    pub in_flight_count: usize,
}
