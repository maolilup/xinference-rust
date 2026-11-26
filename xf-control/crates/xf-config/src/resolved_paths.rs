use std::path::{Path, PathBuf};

use serde::Serialize;

/// All runtime-resolved writable and read-only state paths matching `v4.2.0` (`constants.py`).
/// Snapshot and rollback manifests MUST be generated from this struct rather than hardcoded paths.
#[derive(Debug, Clone, Serialize)]
pub struct ResolvedStatePaths {
    pub xinference_home: PathBuf,
    pub auth_dir: PathBuf,
    pub auth_db: PathBuf,
    pub jwt_secret_file: PathBuf,
    pub encryption_key_file: PathBuf,
    pub launch_history_db: PathBuf,
    pub download_tasks_db: PathBuf,
    pub monitor_config_db: PathBuf,
    pub system_settings_file: PathBuf,
    /// `XINFERENCE_MODEL_DIR`: custom registrations live in `v2/<type>` with legacy `<type>`.
    pub custom_model_dir: PathBuf,
    pub custom_model_v2_dir: PathBuf,
    /// Read-only built-in catalog directory (`xinference/model`).
    pub builtin_catalog_dir: PathBuf,
    /// Optional read-only shared weight cache root (reused for model loading; NEVER mutated).
    pub cache_dir: Option<PathBuf>,
    /// Instance-owned writable cache directory for downloads & cache deletion.
    pub writable_cache_dir: PathBuf,
    /// Instance-owned writable virtualenv directory for venv creation & deletion.
    pub writable_virtualenv_dir: PathBuf,
    /// Optional Next.js static export directory for Web UI hosting.
    pub frontend_dist: Option<PathBuf>,
}

impl ResolvedStatePaths {
    pub fn resolve(
        xinference_home: &Path,
        builtin_catalog_dir: &Path,
        cache_dir: Option<PathBuf>,
        frontend_dist: Option<PathBuf>,
    ) -> Self {
        let auth_dir = xinference_home.join("auth");
        let auth_db = env_path("XINFERENCE_AUTH_DB_PATH")
            .unwrap_or_else(|| auth_dir.join("auth.db"));
        let launch_history_db = env_path("XINFERENCE_LAUNCH_HISTORY_DB_PATH")
            .unwrap_or_else(|| xinference_home.join("launch_history.db"));
        let download_tasks_db = env_path("XINFERENCE_DOWNLOAD_TASK_DB_PATH")
            .unwrap_or_else(|| xinference_home.join("download_tasks.db"));
        let monitor_config_db = env_path("XINFERENCE_MONITOR_CONFIG_DB_PATH")
            .unwrap_or_else(|| xinference_home.join("monitor_config.db"));
        let system_settings_file = env_path("XINFERENCE_SYSTEM_SETTINGS_PATH")
            .unwrap_or_else(|| xinference_home.join("system-settings.json"));
        let custom_model_dir = env_path("XINFERENCE_MODEL_DIR")
            .unwrap_or_else(|| xinference_home.join("model"));
        let custom_model_v2_dir = custom_model_dir.join("v2");
        let raw_writable_cache = env_path("XINFERENCE_WRITABLE_CACHE_DIR")
            .unwrap_or_else(|| xinference_home.join("cache").join("v2"));
        let writable_cache_dir = if raw_writable_cache.file_name().and_then(|n| n.to_str()) == Some("v2") {
            raw_writable_cache
        } else {
            raw_writable_cache.join("v2")
        };
        let writable_virtualenv_dir = env_path("XINFERENCE_WRITABLE_VIRTUALENV_DIR")
            .unwrap_or_else(|| xinference_home.join("virtualenv").join("v4"));

        Self {
            xinference_home: xinference_home.to_path_buf(),
            jwt_secret_file: auth_dir.join("jwt_secret_key"),
            encryption_key_file: auth_dir.join("encryption_key"),
            auth_dir,
            auth_db,
            launch_history_db,
            download_tasks_db,
            monitor_config_db,
            system_settings_file,
            custom_model_dir,
            custom_model_v2_dir,
            builtin_catalog_dir: builtin_catalog_dir.to_path_buf(),
            cache_dir,
            writable_cache_dir,
            writable_virtualenv_dir,
            frontend_dist,
        }
    }

    /// Dynamic list of writable state paths required for consistent backup / rollback snapshots
    /// (SQLite DBs including `auth.db` favorites, persisted secrets, settings, v2 + legacy custom
    /// registrations, and instance writable cache containing partial downloads & lock files).
    pub fn snapshot_manifest(&self) -> Vec<PathBuf> {
        vec![
            self.auth_db.clone(),
            self.jwt_secret_file.clone(),
            self.encryption_key_file.clone(),
            self.launch_history_db.clone(),
            self.download_tasks_db.clone(),
            self.monitor_config_db.clone(),
            self.system_settings_file.clone(),
            self.custom_model_v2_dir.clone(),
            self.custom_model_dir.clone(),
            self.writable_cache_dir.clone(),
        ]
    }
}

fn env_path(name: &str) -> Option<PathBuf> {
    std::env::var(name)
        .ok()
        .filter(|v| !v.trim().is_empty())
        .map(PathBuf::from)
}
