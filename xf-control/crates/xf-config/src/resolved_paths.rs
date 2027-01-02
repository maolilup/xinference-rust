use std::path::{Component, Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::{AuditLogConfig, ElasticsearchConfig};

/// All environment variables that can override writable state or download settings paths.
/// Isolated tests and rollback drills MUST strip or explicitly override every variable here
/// so they never silently inherit production shell settings.
pub const ISOLATED_STATE_ENV_VARS: &[&str] = &[
    "XINFERENCE_HOME",
    "XINFERENCE_AUTH_DB_PATH",
    "XINFERENCE_LAUNCH_HISTORY_DB_PATH",
    "XINFERENCE_DOWNLOAD_TASK_DB_PATH",
    "XINFERENCE_MONITOR_CONFIG_DB_PATH",
    "XINFERENCE_SYSTEM_SETTINGS_PATH",
    "XINFERENCE_MODEL_DIR",
    "XINFERENCE_CACHE_DIR",
    "XINFERENCE_WRITABLE_CACHE_DIR",
    "XINFERENCE_WRITABLE_VIRTUALENV_DIR",
    "XINFERENCE_LOG_DIR",
    "XINFERENCE_AUTH_JWT_SECRET_KEY",
    "XINFERENCE_AUTH_ENCRYPTION_KEY",
    "XINFERENCE_MODEL_SRC",
    "HF_ENDPOINT",
    "HUGGING_FACE_HUB_TOKEN",
    "HF_TOKEN",
    "PIP_INDEX_URL",
    "XINFERENCE_DOWNLOAD_MAX_ATTEMPTS",
    "XINFERENCE_HUB_DETECT_TIMEOUT",
    "XINFERENCE_MODEL_DOWNLOAD_WORKERS",
    "XINFERENCE_AUDIT_ES_INDEX",
    "XINFERENCE_MODEL_REQUEST_LOG_FILE",
    "XINFERENCE_MODEL_REQUEST_LOG_ENABLED",
    "XINFERENCE_MODEL_REQUEST_LOG_MAX_BYTES",
    "XINFERENCE_MODEL_REQUEST_LOG_BACKUP_COUNT",
    "XINFERENCE_MODEL_REQUEST_LOG_RETENTION_DAYS",
    "XINFERENCE_MODEL_REQUEST_LOG_BODY_MAX_BYTES",
    "XINFERENCE_ES_URL",
    "XINFERENCE_ES_INDEX",
    "XINFERENCE_MODEL_REQUEST_ES_INDEX",
    "XINFERENCE_ES_AUTH",
];

/// Semantic state classification so snapshot/restore never guesses SQLite DBs by filename suffix.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StatePathKind {
    SqliteDb,
    File,
    Directory,
}

/// Typed entry in the runtime-resolved state snapshot manifest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StatePathSpec {
    pub key: String,
    pub path: PathBuf,
    pub kind: StatePathKind,
}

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
    /// Runtime and audit log directory, respecting `XINFERENCE_LOG_DIR`.
    pub log_dir: PathBuf,
    pub model_request_log: crate::ModelRequestLogConfig,
    pub audit_log_config: AuditLogConfig,
    pub elasticsearch_config: ElasticsearchConfig,
    /// `XINFERENCE_MODEL_DIR`: custom registrations live in `v2/<type>` with legacy `<type>`.
    pub custom_model_dir: PathBuf,
    pub custom_model_v2_dir: PathBuf,
    /// Python model workers' state root, including the upstream hub caches.
    pub model_runtime_home: PathBuf,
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
        Self::resolve_with_lookup(
            xinference_home,
            builtin_catalog_dir,
            cache_dir,
            frontend_dist,
            |name| std::env::var(name).ok(),
        )
    }

    /// Resolve all paths using an explicit environment lookup function (avoids ambient shell
    /// leakage in isolated tests and rollback drills).
    pub fn resolve_with_lookup<F>(
        xinference_home: &Path,
        builtin_catalog_dir: &Path,
        cache_dir: Option<PathBuf>,
        frontend_dist: Option<PathBuf>,
        env_lookup: F,
    ) -> Self
    where
        F: FnMut(&str) -> Option<String>,
    {
        Self::resolve_with_defaults(
            xinference_home,
            builtin_catalog_dir,
            cache_dir,
            frontend_dist,
            false,
            env_lookup,
        )
    }

    /// Preserve Xinference's state databases while writing model assets to an installed instance's own roots.
    pub fn resolve_for_installation(
        xinference_home: &Path,
        builtin_catalog_dir: &Path,
        cache_dir: Option<PathBuf>,
        frontend_dist: Option<PathBuf>,
    ) -> Self {
        Self::resolve_with_defaults(
            xinference_home,
            builtin_catalog_dir,
            cache_dir,
            frontend_dist,
            true,
            |name| std::env::var(name).ok(),
        )
    }

    pub fn legacy_virtualenv_dir(xinference_home: &Path) -> PathBuf {
        xinference_home.join("virtualenv").join("v4")
    }

    fn resolve_with_defaults<F>(
        xinference_home: &Path,
        builtin_catalog_dir: &Path,
        cache_dir: Option<PathBuf>,
        frontend_dist: Option<PathBuf>,
        installed: bool,
        mut env_lookup: F,
    ) -> Self
    where
        F: FnMut(&str) -> Option<String>,
    {
        let mut lookup = |name: &str| -> Option<PathBuf> {
            env_lookup(name)
                .filter(|v| !v.trim().is_empty())
                .map(PathBuf::from)
        };

        let auth_dir = xinference_home.join("auth");
        let auth_db = lookup("XINFERENCE_AUTH_DB_PATH")
            .unwrap_or_else(|| auth_dir.join("auth.db"));
        let launch_history_db = lookup("XINFERENCE_LAUNCH_HISTORY_DB_PATH")
            .unwrap_or_else(|| xinference_home.join("launch_history.db"));
        let download_tasks_db = lookup("XINFERENCE_DOWNLOAD_TASK_DB_PATH")
            .unwrap_or_else(|| xinference_home.join("download_tasks.db"));
        let monitor_config_db = lookup("XINFERENCE_MONITOR_CONFIG_DB_PATH")
            .unwrap_or_else(|| xinference_home.join("monitor_config.db"));
        let system_settings_file = lookup("XINFERENCE_SYSTEM_SETTINGS_PATH")
            .unwrap_or_else(|| xinference_home.join("system-settings.json"));
        let log_dir = lookup("XINFERENCE_LOG_DIR").unwrap_or_else(|| xinference_home.join("logs"));
        let custom_model_dir = lookup("XINFERENCE_MODEL_DIR")
            .unwrap_or_else(|| xinference_home.join("model"));
        let custom_model_v2_dir = custom_model_dir.join("v2");
        let model_write_home = if installed {
            xinference_home.join("xf-server")
        } else {
            xinference_home.to_path_buf()
        };
        let cache_dir =
            cache_dir.or_else(|| installed.then(|| xinference_home.join("cache").join("v2")));
        let raw_writable_cache = lookup("XINFERENCE_WRITABLE_CACHE_DIR")
            .unwrap_or_else(|| model_write_home.join("cache").join("v2"));
        let writable_cache_dir =
            if raw_writable_cache.file_name().and_then(|n| n.to_str()) == Some("v2") {
                raw_writable_cache
            } else {
                raw_writable_cache.join("v2")
            };
        let writable_virtualenv_dir = lookup("XINFERENCE_WRITABLE_VIRTUALENV_DIR")
            .unwrap_or_else(|| Self::legacy_virtualenv_dir(&model_write_home));
        let model_request_log = crate::ModelRequestLogConfig::resolve(&log_dir, &mut env_lookup);
        let audit_log_config = AuditLogConfig::from_lookup(&mut env_lookup);
        let elasticsearch_config = ElasticsearchConfig::from_lookup(&mut env_lookup);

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
            log_dir,
            model_request_log,
            audit_log_config,
            elasticsearch_config,
            custom_model_dir,
            custom_model_v2_dir,
            model_runtime_home: model_write_home,
            builtin_catalog_dir: builtin_catalog_dir.to_path_buf(),
            cache_dir,
            writable_cache_dir,
            writable_virtualenv_dir,
            frontend_dist,
        }
    }

    pub fn benchmark_dir(&self) -> PathBuf {
        self.xinference_home.join("benchmarks")
    }

    pub fn worker_relaunch_journal(&self) -> PathBuf {
        self.xinference_home.join("worker-relaunches.json")
    }

    /// Include the entire instance model directory, including refreshed `v2/builtin` catalogs.
    pub fn snapshot_specs(&self) -> Vec<StatePathSpec> {
        let mut specs = self.legacy_snapshot_specs();
        specs.extend([
            StatePathSpec {
                key: "benchmark_dir".into(),
                path: self.benchmark_dir(),
                kind: StatePathKind::Directory,
            },
            StatePathSpec {
                key: "worker_relaunch_journal".into(),
                path: self.worker_relaunch_journal(),
                kind: StatePathKind::File,
            },
        ]);
        specs
    }

    /// Targets recorded by version 2 snapshots and restore journals.
    pub fn legacy_snapshot_specs(&self) -> Vec<StatePathSpec> {
        vec![
            StatePathSpec {
                key: "auth_db".to_string(),
                path: self.auth_db.clone(),
                kind: StatePathKind::SqliteDb,
            },
            StatePathSpec {
                key: "jwt_secret_file".to_string(),
                path: self.jwt_secret_file.clone(),
                kind: StatePathKind::File,
            },
            StatePathSpec {
                key: "encryption_key_file".to_string(),
                path: self.encryption_key_file.clone(),
                kind: StatePathKind::File,
            },
            StatePathSpec {
                key: "launch_history_db".to_string(),
                path: self.launch_history_db.clone(),
                kind: StatePathKind::SqliteDb,
            },
            StatePathSpec {
                key: "download_tasks_db".to_string(),
                path: self.download_tasks_db.clone(),
                kind: StatePathKind::SqliteDb,
            },
            StatePathSpec {
                key: "monitor_config_db".to_string(),
                path: self.monitor_config_db.clone(),
                kind: StatePathKind::SqliteDb,
            },
            StatePathSpec {
                key: "system_settings_file".to_string(),
                path: self.system_settings_file.clone(),
                kind: StatePathKind::File,
            },
            StatePathSpec {
                key: "custom_model_v2_dir".to_string(),
                path: self.custom_model_v2_dir.clone(),
                kind: StatePathKind::Directory,
            },
            StatePathSpec {
                key: "custom_model_dir".to_string(),
                path: self.custom_model_dir.clone(),
                kind: StatePathKind::Directory,
            },
            StatePathSpec {
                key: "writable_cache_dir".to_string(),
                path: self.writable_cache_dir.clone(),
                kind: StatePathKind::Directory,
            },
            StatePathSpec {
                key: "huggingface_hub_cache".to_string(),
                path: self.model_runtime_home.join("huggingface"),
                kind: StatePathKind::Directory,
            },
            StatePathSpec {
                key: "modelscope_cache".to_string(),
                path: self.model_runtime_home.join("modelscope"),
                kind: StatePathKind::Directory,
            },
            StatePathSpec {
                key: "openmind_hub_cache".to_string(),
                path: self.model_runtime_home.join("openmind_hub"),
                kind: StatePathKind::Directory,
            },
        ]
    }

    /// Flat path projection of `snapshot_specs()`.
    pub fn snapshot_manifest(&self) -> Vec<PathBuf> {
        self.snapshot_specs().into_iter().map(|s| s.path).collect()
    }

    /// Assert that EVERY writable path in this configuration resides strictly inside `allowed_root`.
    /// Must be called before opening any writable file in isolated tests or rollback drills.
    pub fn validate_writable_paths_within(&self, allowed_root: &Path) -> Result<(), String> {
        let root_norm = normalize_path_for_containment(allowed_root)?;
        let mut checks: Vec<(&str, &Path)> = vec![
            ("xinference_home", &self.xinference_home),
            ("auth_dir", &self.auth_dir),
            ("writable_virtualenv_dir", &self.writable_virtualenv_dir),
        ];
        let specs = self.snapshot_specs();
        for spec in &specs {
            checks.push((&spec.key, &spec.path));
        }
        for (label, p) in checks {
            let norm = normalize_path_for_containment(p)?;
            if !path_is_within(&norm, &root_norm) {
                return Err(format!(
                    "Writable state path `{label}` ({}) escapes isolated root ({})",
                    p.display(),
                    allowed_root.display()
                ));
            }
        }
        Ok(())
    }
}

/// Normalize a path lexically (resolving `.` and `..`, and canonicalizing the deepest existing
/// ancestor so Windows 8.3 short paths / symlinks match consistently).
pub fn normalize_path_for_containment(path: &Path) -> Result<PathBuf, String> {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(|e| format!("Failed to resolve cwd: {e}"))?
            .join(path)
    };

    let mut clean = PathBuf::new();
    for comp in abs.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                clean.pop();
            }
            other => clean.push(other.as_os_str()),
        }
    }

    // Canonicalize the deepest existing prefix so `C:\Users\...` vs `\\?\C:\Users\...` and
    // Windows 8.3 short names align consistently.
    let mut existing = clean.as_path();
    let mut suffix_parts: Vec<std::ffi::OsString> = Vec::new();
    while !existing.exists() {
        let Some(name) = existing.file_name() else {
            break;
        };
        suffix_parts.push(name.to_os_string());
        let Some(parent) = existing.parent() else {
            break;
        };
        existing = parent;
    }

    let mut resolved = if existing.exists() {
        std::fs::canonicalize(existing).unwrap_or_else(|_| existing.to_path_buf())
    } else {
        existing.to_path_buf()
    };
    for part in suffix_parts.into_iter().rev() {
        resolved.push(part);
    }
    Ok(resolved)
}

pub fn model_paths_overlap(first: &Path, second: &Path) -> Result<bool, String> {
    let first = normalize_path_for_containment(first)?;
    let second = normalize_path_for_containment(second)?;
    Ok(path_is_within(&first, &second) || path_is_within(&second, &first))
}

fn path_is_within(candidate: &Path, root: &Path) -> bool {
    #[cfg(windows)]
    {
        let c = candidate.to_string_lossy().to_ascii_lowercase();
        let r = root.to_string_lossy().to_ascii_lowercase();
        let r_trimmed = r.trim_end_matches('\\');
        c == r_trimmed || c.starts_with(&format!("{r_trimmed}\\"))
    }
    #[cfg(not(windows))]
    {
        candidate.starts_with(root)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::fs;

    #[test]
    fn installed_migration_preserves_account_state_and_separates_model_assets() {
        let home = Path::new("test-home");
        let paths =
            ResolvedStatePaths::resolve_with_defaults(home, home, None, None, true, |_| None);
        assert_eq!(paths.auth_db, home.join("auth/auth.db"));
        assert_eq!(paths.model_runtime_home, home.join("xf-server"));
        assert_eq!(
            paths.legacy_snapshot_specs().into_iter()
                .find(|spec| spec.key == "huggingface_hub_cache").unwrap().path,
            home.join("xf-server/huggingface")
        );
        assert_eq!(paths.cache_dir, Some(home.join("cache/v2")));
        assert_eq!(paths.writable_cache_dir, home.join("xf-server/cache/v2"));
        assert_eq!(
            paths.writable_virtualenv_dir,
            home.join("xf-server/virtualenv/v4")
        );
        assert!(!model_paths_overlap(&paths.writable_cache_dir, &home.join("cache/v2")).unwrap());
        assert!(model_paths_overlap(&home.join("cache/v2/child"), &home.join("cache/v2")).unwrap());
    }

    #[test]
    fn rejects_external_override_without_touching_sentinel_file() {
        let base = std::env::temp_dir().join(format!(
            "xf-config-isolation-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&base);
        let isolated_root = base.join("isolated");
        let external_root = base.join("external_prod_sentinel");
        fs::create_dir_all(&isolated_root).unwrap();
        fs::create_dir_all(&external_root).unwrap();

        let sentinel = external_root.join("auth.sqlite");
        fs::write(&sentinel, b"DO_NOT_TOUCH_SENTINEL").unwrap();

        let mut env_map = HashMap::new();
        env_map.insert(
            "XINFERENCE_AUTH_DB_PATH".to_string(),
            sentinel.to_string_lossy().into_owned(),
        );
        let paths = ResolvedStatePaths::resolve_with_lookup(
            &isolated_root.join("home"),
            &isolated_root,
            None,
            None,
            |k| env_map.get(k).cloned(),
        );

        let err = paths
            .validate_writable_paths_within(&isolated_root)
            .unwrap_err();
        assert!(err.contains("auth_db"), "unexpected error: {err}");
        assert_eq!(fs::read(&sentinel).unwrap(), b"DO_NOT_TOUCH_SENTINEL");

        let _ = fs::remove_dir_all(&base);
    }
}
