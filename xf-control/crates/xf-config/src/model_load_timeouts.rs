use std::time::Duration;

#[derive(Debug, Clone, Copy)]
pub struct ModelLoadTimeouts {
    pub initialization: Duration,
    pub download_stall: Duration,
    pub total: Duration,
}

impl ModelLoadTimeouts {
    pub fn from_env() -> Self {
        Self {
            initialization: read_timeout("XF_MODEL_LOAD_TIMEOUT_SECONDS", 300),
            download_stall: read_timeout("XF_MODEL_DOWNLOAD_STALL_TIMEOUT_SECONDS", 300),
            total: read_timeout("XF_MODEL_LOAD_TOTAL_TIMEOUT_SECONDS", 7_200),
        }
    }
}

fn read_timeout(name: &str, default_seconds: u64) -> Duration {
    let seconds = std::env::var(name)
        .ok()
        .and_then(|raw| raw.trim().parse::<u64>().ok())
        .filter(|seconds| (1..=604_800).contains(seconds))
        .unwrap_or(default_seconds);
    Duration::from_secs(seconds)
}

/// The binary CUDA package is a separate uv transaction. Do not charge
/// network time against the budget for resolving and creating the env.
#[derive(Debug, Clone, Copy)]
pub struct ProvisionTimeouts {
    pub setup: Duration,
    pub cuda_wheel: Duration,
}

impl ProvisionTimeouts {
    pub fn from_env() -> Self {
        Self {
            setup: read_timeout("XF_VENV_PROVISION_TIMEOUT_SECONDS", 600),
            cuda_wheel: read_timeout("XF_CUDA_WHEEL_TIMEOUT_SECONDS", 1800),
        }
    }
}
