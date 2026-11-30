const DEFAULT_RETENTION_DAYS: u32 = 90;
const DEFAULT_MAX_BYTES: u64 = 100 * 1024 * 1024;
const DEFAULT_BACKUP_COUNT: usize = 300;

#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct AuditLogConfig {
    pub retention_days: u32,
    pub max_bytes: u64,
    pub backup_count: usize,
}

impl AuditLogConfig {
    pub(crate) fn from_lookup(mut lookup: impl FnMut(&str) -> Option<String>) -> Self {
        Self {
            retention_days: lookup("XINFERENCE_AUDIT_LOG_RETENTION_DAYS")
                .and_then(|value| value.trim().parse().ok())
                .unwrap_or(DEFAULT_RETENTION_DAYS),
            max_bytes: lookup("XINFERENCE_LOG_MAX_BYTES")
                .and_then(|value| value.trim().parse().ok())
                .unwrap_or(DEFAULT_MAX_BYTES),
            backup_count: lookup("XINFERENCE_LOG_BACKUP_COUNT")
                .and_then(|value| value.trim().parse().ok())
                .unwrap_or(DEFAULT_BACKUP_COUNT),
        }
    }
}
