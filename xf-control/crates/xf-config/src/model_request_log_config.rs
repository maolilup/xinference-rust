use crate::AuditLogConfig;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, serde::Serialize)]
pub struct ModelRequestLogConfig {
    pub enabled: bool,
    pub file: PathBuf,
    pub body_max_bytes: i64,
    pub rotation: AuditLogConfig,
}

impl ModelRequestLogConfig {
    pub(crate) fn resolve(dir: &Path, mut lookup: impl FnMut(&str) -> Option<String>) -> Self {
        let mut get = |key: &str| lookup(&format!("XINFERENCE_MODEL_REQUEST_LOG_{key}"));
        Self {
            enabled: get("ENABLED").is_some_and(|v| v.eq_ignore_ascii_case("true")),
            file: dir.join(get("FILE").unwrap_or_else(|| "model_request.log".into())),
            body_max_bytes: get("BODY_MAX_BYTES")
                .and_then(|v| v.parse().ok())
                .unwrap_or(16 * 1024 * 1024),
            rotation: AuditLogConfig {
                max_bytes: get("MAX_BYTES")
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(1 << 30),
                backup_count: get("BACKUP_COUNT")
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(7),
                retention_days: get("RETENTION_DAYS")
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(7),
            },
        }
    }
}
