use std::collections::HashSet;

use serde::{Deserialize, Serialize};

use crate::rate_limit_config::RateLimitSettings;

pub const DEFAULT_ACCESS_TOKEN_EXPIRE_MINUTES: i64 = 30;
pub const DEFAULT_REFRESH_TOKEN_EXPIRE_DAYS: i64 = 7;
pub const DEFAULT_PASSWORD_MIN_LENGTH: usize = 8;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AuthRuntimeConfig {
    pub auth_enabled: bool,
    pub access_token_expire_minutes: i64,
    pub refresh_token_expire_days: i64,
    pub password_min_length: usize,
    pub trusted_proxies: HashSet<String>,
    pub rate_limit: RateLimitSettings,
}

impl AuthRuntimeConfig {
    pub fn from_env(auth_enabled: bool) -> Self {
        let access_token_expire_minutes = std::env::var("XINFERENCE_ACCESS_TOKEN_EXPIRE_MINUTES")
            .ok()
            .and_then(|v| v.parse::<i64>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(DEFAULT_ACCESS_TOKEN_EXPIRE_MINUTES);

        let password_min_length = std::env::var("XINFERENCE_PASSWORD_MIN_LENGTH")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(DEFAULT_PASSWORD_MIN_LENGTH);

        let trusted_proxies = std::env::var("XINFERENCE_TRUSTED_PROXIES")
            .unwrap_or_default()
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from)
            .collect();

        Self {
            auth_enabled,
            access_token_expire_minutes,
            refresh_token_expire_days: DEFAULT_REFRESH_TOKEN_EXPIRE_DAYS,
            password_min_length,
            trusted_proxies,
            rate_limit: RateLimitSettings::from_env(),
        }
    }
}
