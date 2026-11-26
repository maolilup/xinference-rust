use serde::{Deserialize, Serialize};
use thiserror::Error;

pub const DEFAULT_IP_MAX_FAILURES: usize = 10;
pub const DEFAULT_IP_WINDOW_SECONDS: u64 = 300;
pub const DEFAULT_IP_BAN_SECONDS: u64 = 3600;

pub const DEFAULT_KEY_MAX_FAILURES: usize = 5;
pub const DEFAULT_KEY_WINDOW_SECONDS: u64 = 300;
pub const DEFAULT_KEY_BAN_SECONDS: u64 = 3600;

#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("Invalid configuration value for {field}: {reason}")]
    InvalidValue { field: &'static str, reason: String },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RateLimitLayerConfig {
    pub max_failures: usize,
    pub window_seconds: u64,
    pub ban_seconds: u64,
}

impl RateLimitLayerConfig {
    pub fn validate(&self, field: &'static str) -> Result<(), ConfigError> {
        if self.max_failures == 0 || self.window_seconds == 0 || self.ban_seconds == 0 {
            return Err(ConfigError::InvalidValue {
                field,
                reason: "max_failures, window_seconds, and ban_seconds must be positive"
                    .to_string(),
            });
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RateLimitSettings {
    pub ip: RateLimitLayerConfig,
    pub key: RateLimitLayerConfig,
}

impl Default for RateLimitSettings {
    fn default() -> Self {
        Self {
            ip: RateLimitLayerConfig {
                max_failures: DEFAULT_IP_MAX_FAILURES,
                window_seconds: DEFAULT_IP_WINDOW_SECONDS,
                ban_seconds: DEFAULT_IP_BAN_SECONDS,
            },
            key: RateLimitLayerConfig {
                max_failures: DEFAULT_KEY_MAX_FAILURES,
                window_seconds: DEFAULT_KEY_WINDOW_SECONDS,
                ban_seconds: DEFAULT_KEY_BAN_SECONDS,
            },
        }
    }
}

impl RateLimitSettings {
    /// Load rate-limit thresholds from `v4.2.0` environment variables with safe defaults.
    pub fn from_env() -> Self {
        Self {
            ip: RateLimitLayerConfig {
                max_failures: env_usize(
                    "XINFERENCE_RATE_LIMIT_IP_MAX_FAILURES",
                    DEFAULT_IP_MAX_FAILURES,
                ),
                window_seconds: env_u64(
                    "XINFERENCE_RATE_LIMIT_IP_WINDOW_SECONDS",
                    DEFAULT_IP_WINDOW_SECONDS,
                ),
                ban_seconds: env_u64(
                    "XINFERENCE_RATE_LIMIT_IP_BAN_SECONDS",
                    DEFAULT_IP_BAN_SECONDS,
                ),
            },
            key: RateLimitLayerConfig {
                max_failures: env_usize(
                    "XINFERENCE_RATE_LIMIT_KEY_MAX_FAILURES",
                    DEFAULT_KEY_MAX_FAILURES,
                ),
                window_seconds: env_u64(
                    "XINFERENCE_RATE_LIMIT_KEY_WINDOW_SECONDS",
                    DEFAULT_KEY_WINDOW_SECONDS,
                ),
                ban_seconds: env_u64(
                    "XINFERENCE_RATE_LIMIT_KEY_BAN_SECONDS",
                    DEFAULT_KEY_BAN_SECONDS,
                ),
            },
        }
    }
}

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(default)
}

fn env_u64(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(default)
}
