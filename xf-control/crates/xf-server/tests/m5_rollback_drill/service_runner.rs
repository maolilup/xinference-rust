use std::collections::BTreeMap;
use std::net::{SocketAddr, TcpListener};
use std::path::{Path, PathBuf};

use xf_config::{ResolvedStatePaths, ISOLATED_STATE_ENV_VARS};
use xf_process::{JobBoundChild, RawProcessSpawn};

pub fn workspace_root() -> PathBuf {
    PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../.."))
        .canonicalize()
        .unwrap_or_else(|_| PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../..")))
}

pub fn catalog_dir() -> PathBuf {
    let root = workspace_root();
    let primary = root.join("xinference").join("model");
    if primary.is_dir() {
        primary
    } else {
        root.join("xinference-v4.2.0").join("xinference").join("model")
    }
}

pub fn resolve_v420_python() -> PathBuf {
    if let Ok(explicit) = std::env::var("XF_V420_PYTHON") {
        if !explicit.trim().is_empty() {
            return PathBuf::from(explicit);
        }
    }
    workspace_root()
        .join("audit")
        .join(".v420-venv")
        .join("Scripts")
        .join("python.exe")
}

pub fn resolve_report_path() -> PathBuf {
    if let Ok(explicit) = std::env::var("XF_M5_ROLLBACK_REPORT_PATH") {
        if !explicit.trim().is_empty() {
            return PathBuf::from(explicit);
        }
    }
    workspace_root()
        .join("audit")
        .join("m5-rollback-drill-verification.json")
}

pub fn pick_ephemeral_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
    listener.local_addr().unwrap().port()
}

/// Build an explicitly sanitized environment map that strips every inherited `XINFERENCE_*` /
/// `HF_*` / `HUGGING_FACE_*` / `PIP_INDEX_URL` variable and injects only the isolated test paths.
pub fn build_isolated_env(
    paths: &ResolvedStatePaths,
    v420_venv_root: &Path,
    adapter_python_dir: &Path,
) -> BTreeMap<String, String> {
    let mut env: BTreeMap<String, String> = std::env::vars().collect();
    for key in ISOLATED_STATE_ENV_VARS {
        env.remove(*key);
    }
    // Also strip any extra ambient XINFERENCE_* / XF_* / HF_* overrides from developer shells.
    let stale_keys: Vec<String> = env
        .keys()
        .filter(|k| {
            let u = k.to_ascii_uppercase();
            u.starts_with("XINFERENCE_")
                || u.starts_with("HF_")
                || u.starts_with("HUGGING_FACE_")
                || u.starts_with("XF_ABI_")
                || u == "XF_DOWNLOAD_MIRROR_DIR"
                || u == "XINFERENCE_MODEL_DIR"
        })
        .cloned()
        .collect();
    for k in stale_keys {
        env.remove(&k);
    }

    // Strict zero-GPU guard so real processes never touch the host RTX 4060.
    env.insert("CUDA_VISIBLE_DEVICES".to_string(), String::new());
    env.insert("PYTHONUTF8".to_string(), "1".to_string());
    env.insert("PYTHONIOENCODING".to_string(), "utf-8".to_string());
    env.insert("PYTHONDONTWRITEBYTECODE".to_string(), "1".to_string());
    env.insert("XINFERENCE_DISABLE_HEALTH_CHECK".to_string(), "1".to_string());
    env.insert("XINFERENCE_DISABLE_METRICS".to_string(), "1".to_string());
    env.insert("XINFERENCE_ENABLE_VIRTUAL_ENV".to_string(), "0".to_string());
    env.insert("XINFERENCE_SUBPOOL_LAUNCH_TIMEOUT".to_string(), "180".to_string());
    env.insert("XINFERENCE_HEALTH_CHECK_TIMEOUT".to_string(), "120".to_string());
    env.insert("XINFERENCE_LOG_CONSOLE".to_string(), "false".to_string());
    env.insert("XINFERENCE_AUTH_ADVANCED".to_string(), "true".to_string());
    // Prevent HuggingFace Hub from contacting real internet telemetry or xet endpoints.
    env.insert("HF_HUB_DISABLE_TELEMETRY".to_string(), "1".to_string());
    env.insert("HF_HUB_DISABLE_XET".to_string(), "1".to_string());

    // Explicit isolated custom state paths (non-default `.sqlite` / `.sqlite3` filenames!)
    env.insert(
        "XINFERENCE_HOME".to_string(),
        paths.xinference_home.to_string_lossy().into_owned(),
    );
    env.insert(
        "XINFERENCE_AUTH_DB_PATH".to_string(),
        paths.auth_db.to_string_lossy().into_owned(),
    );
    env.insert(
        "XINFERENCE_LAUNCH_HISTORY_DB_PATH".to_string(),
        paths.launch_history_db.to_string_lossy().into_owned(),
    );
    env.insert(
        "XINFERENCE_DOWNLOAD_TASK_DB_PATH".to_string(),
        paths.download_tasks_db.to_string_lossy().into_owned(),
    );
    env.insert(
        "XINFERENCE_MONITOR_CONFIG_DB_PATH".to_string(),
        paths.monitor_config_db.to_string_lossy().into_owned(),
    );
    env.insert(
        "XINFERENCE_SYSTEM_SETTINGS_PATH".to_string(),
        paths.system_settings_file.to_string_lossy().into_owned(),
    );
    env.insert(
        "XINFERENCE_LOG_DIR".to_string(),
        paths.xinference_home.join("logs").to_string_lossy().into_owned(),
    );
    env.insert(
        "XF_ADAPTER_PARENT_DIR".to_string(),
        adapter_python_dir.to_string_lossy().into_owned(),
    );
    let v420_site = v420_venv_root.join("Lib").join("site-packages");
    if v420_site.is_dir() {
        env.insert(
            "XF_ABI_312_SITE_PACKAGES".to_string(),
            v420_site.to_string_lossy().into_owned(),
        );
    }

    env
}

pub struct ManagedService {
    pub addr: SocketAddr,
    child: Option<JobBoundChild>,
}

impl ManagedService {
    pub fn spawn_v420_python(
        python_exe: &Path,
        port: u16,
        env: &BTreeMap<String, String>,
        work_dir: &Path,
    ) -> Self {
        let local_cli = python_exe
            .parent()
            .map(|p| p.join("xinference-local.exe"))
            .filter(|p| p.is_file());
        let spec = if let Some(cli) = local_cli {
            RawProcessSpawn {
                executable: cli,
                args: vec![
                    "--host".to_string(),
                    "127.0.0.1".to_string(),
                    "--port".to_string(),
                    port.to_string(),
                    "--log-level".to_string(),
                    "INFO".to_string(),
                ],
                current_dir: Some(work_dir.to_path_buf()),
                env: env.clone(),
            }
        } else {
            let launcher = work_dir.join(format!("launch_v420_{port}.py"));
            std::fs::write(
                &launcher,
                format!(
                    "from xinference.deploy.cmdline import start_local_cluster\n\
                     if __name__ == '__main__':\n\
                         start_local_cluster('WARNING', '127.0.0.1', {port})\n"
                ),
            )
            .expect("write v420 launcher script");
            RawProcessSpawn {
                executable: python_exe.to_path_buf(),
                args: vec!["-u".to_string(), launcher.to_string_lossy().into_owned()],
                current_dir: Some(work_dir.to_path_buf()),
                env: env.clone(),
            }
        };
        let child = JobBoundChild::spawn(&spec).expect("spawn upstream v4.2.0 python server");
        Self {
            addr: SocketAddr::from(([127, 0, 0, 1], port)),
            child: Some(child),
        }
    }

    pub fn try_exit_code(&self) -> Option<u32> {
        self.child
            .as_ref()
            .and_then(|c| c.try_exit_code().ok().flatten())
    }

    pub fn spawn_rust_xf_server(
        port: u16,
        paths: &ResolvedStatePaths,
        v420_venv_root: &Path,
        adapter_python_dir: &Path,
        env: &BTreeMap<String, String>,
        work_dir: &Path,
    ) -> Self {
        let bin = PathBuf::from(env!("CARGO_BIN_EXE_xf-server"));
        let spec = RawProcessSpawn {
            executable: bin,
            args: vec![
                "--host".to_string(),
                "127.0.0.1".to_string(),
                "--port".to_string(),
                port.to_string(),
                "--xinference-home".to_string(),
                paths.xinference_home.to_string_lossy().into_owned(),
                "--model-dir".to_string(),
                paths.builtin_catalog_dir.to_string_lossy().into_owned(),
                "--adapter-dir".to_string(),
                adapter_python_dir.to_string_lossy().into_owned(),
                "--fallback-venv".to_string(),
                v420_venv_root.to_string_lossy().into_owned(),
            ],
            current_dir: Some(work_dir.to_path_buf()),
            env: env.clone(),
        };
        let child = JobBoundChild::spawn(&spec).expect("spawn rust xf-server binary");
        Self {
            addr: SocketAddr::from(([127, 0, 0, 1], port)),
            child: Some(child),
        }
    }

    /// Stop the entire Win32 Job Object process tree and wait until `ActiveProcesses == 0`
    /// so all SQLite writers are completely drained before snapshot or rollback.
    pub fn stop_and_drain(mut self) {
        if let Some(child) = self.child.take() {
            let summary = child
                .shutdown_and_wait_job_empty(100, 10_000)
                .expect("shutdown service job tree");
            assert_eq!(
                summary.active_processes_after, 0,
                "Service job tree still has active processes after shutdown"
            );
        }
    }
}

impl Drop for ManagedService {
    fn drop(&mut self) {
        if let Some(child) = self.child.take() {
            let _ = child.shutdown_and_wait_job_empty(50, 5_000);
        }
    }
}
