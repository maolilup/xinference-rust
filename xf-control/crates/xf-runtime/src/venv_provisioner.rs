use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::{json, Value};
use xf_config::AbiBaseConfig;
use xf_process::{RawProcessSpawn, ResolvedVenv};

use crate::replica_supervisor::{validate_path_segment, LaunchModelRequest, SupervisorError};
use crate::worker_diagnostics::WorkerDiagnostics;

const PROVISION_TIMEOUT: Duration = Duration::from_secs(600);
const PROVISION_JOB_REAP_TIMEOUT_MS: u64 = 5_000;
const IMAGE_ENGINE_RESOLUTION_TIMEOUT: Duration = Duration::from_secs(60);

pub(crate) fn resolve_configured_venv(
    path: &Path,
    config: &AbiBaseConfig,
) -> Result<ResolvedVenv, SupervisorError> {
    ResolvedVenv::resolve(path, config, true).map_err(|err| {
        tracing::warn!(%err, "Could not resolve configured virtualenv");
        SupervisorError::BadRequest("Could not resolve the server-configured Python virtualenv".into())
    })
}

/// Serialized, instance-isolated first-launch Python `v4` virtualenv provisioner.
///
/// Always provisions strictly inside `writable_virtualenv_dir` (never mutating shared
/// read-only `virtualenv_root`), cleans up incomplete environments on error or cancellation,
/// and relies on `-S` + `XF_ABI_SITE_PACKAGES` rather than `_xinference_parent.pth`.
pub struct VenvProvisioner {
    writable_virtualenv_dir: PathBuf,
    abi_config: AbiBaseConfig,
    fallback_python_venv: Option<PathBuf>,
    auto_create_venv: bool,
    provision_locks: Mutex<HashMap<PathBuf, Arc<tokio::sync::Mutex<()>>>>,
}

#[derive(Debug, Clone)]
struct BaseProvisionerPython {
    python_exe: PathBuf,
    python_version: String,
    abi_base_paths: Vec<PathBuf>,
}

impl VenvProvisioner {
    pub fn new(
        writable_virtualenv_dir: PathBuf,
        abi_config: AbiBaseConfig,
        fallback_python_venv: Option<PathBuf>,
    ) -> Self {
        let auto_create_venv = match std::env::var("XINFERENCE_ENABLE_VIRTUAL_ENV") {
            Ok(raw) => !matches!(
                raw.trim().to_ascii_lowercase().as_str(),
                "0" | "false" | "no" | "off"
            ),
            Err(_) => true,
        };
        Self {
            writable_virtualenv_dir,
            abi_config,
            fallback_python_venv,
            auto_create_venv,
            provision_locks: Mutex::new(HashMap::new()),
        }
    }

    pub fn with_auto_create_venv(mut self, enabled: bool) -> Self {
        self.auto_create_venv = enabled;
        self
    }

    pub fn set_auto_create_venv(&mut self, enabled: bool) {
        self.auto_create_venv = enabled;
    }

    pub fn auto_create_enabled(&self) -> bool {
        self.auto_create_venv
    }

    fn resolve_base_python(&self) -> Result<BaseProvisionerPython, SupervisorError> {
        if let Some(explicit) = std::env::var_os("XF_PROVISIONER_PYTHON").filter(|v| !v.is_empty()) {
            let py_path = PathBuf::from(explicit);
            if let Some(base) = self.inspect_python_candidate(&py_path) {
                return Ok(base);
            }
        }

        if let Some(ref fb) = self.fallback_python_venv {
            if let Ok(resolved) = ResolvedVenv::resolve(fb, &self.abi_config, true) {
                return Ok(BaseProvisionerPython {
                    python_exe: resolved.python_executable,
                    python_version: resolved.python_version,
                    abi_base_paths: resolved.abi_base_paths,
                });
            }
        }

        for abi in ["3.12", "3.11", "3.10", "3.13"] {
            if let Some(paths) = self.abi_config.base_paths_for_abi(abi) {
                for sp in paths {
                    if let Some(venv_root) = sp.parent().and_then(Path::parent) {
                        if let Ok(resolved) = ResolvedVenv::resolve(venv_root, &self.abi_config, true) {
                            return Ok(BaseProvisionerPython {
                                python_exe: resolved.python_executable,
                                python_version: resolved.python_version,
                                abi_base_paths: resolved.abi_base_paths,
                            });
                        }
                    }
                }
            }
        }

        Err(SupervisorError::BadRequest(
            "No provisioner base Python found; configure fallback venv or ABI base with a Python environment"
                .to_string(),
        ))
    }

    fn inspect_python_candidate(&self, py_path: &Path) -> Option<BaseProvisionerPython> {
        if !py_path.is_file() {
            return None;
        }
        if let Some(venv_root) = py_path.parent().and_then(Path::parent) {
            if let Ok(resolved) = ResolvedVenv::resolve(venv_root, &self.abi_config, true) {
                return Some(BaseProvisionerPython {
                    python_exe: resolved.python_executable,
                    python_version: resolved.python_version,
                    abi_base_paths: resolved.abi_base_paths,
                });
            }
        }
        let out = Command::new(py_path)
            .args([
                "-S",
                "-B",
                "-c",
                "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}.{sys.version_info[2]}')",
            ])
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        let ver = String::from_utf8_lossy(&out.stdout).trim().to_string();
        let mut parts = ver.split('.');
        let abi = format!("{}.{}", parts.next()?, parts.next()?);
        let abi_base_paths = self.abi_config.base_paths_for_abi(&abi)?.to_vec();
        Some(BaseProvisionerPython {
            python_exe: py_path.to_path_buf(),
            python_version: ver,
            abi_base_paths,
        })
    }

    pub(crate) fn target_venv_dir(
        &self,
        model_name: &str,
        engine_dir_name: &str,
        python_version: &str,
    ) -> Result<PathBuf, SupervisorError> {
        validate_path_segment("model_name", model_name)?;
        validate_path_segment("model_engine", engine_dir_name)?;
        validate_path_segment("python_version", python_version)?;
        Ok(self
            .writable_virtualenv_dir
            .join(model_name)
            .join(engine_dir_name)
            .join(python_version))
    }

    pub(super) async fn resolve_image_engine(
        &self,
        request: &LaunchModelRequest,
        xinference_home: &Path,
    ) -> Result<Option<String>, SupervisorError> {
        let Ok(base) = self.resolve_base_python() else {
            return Ok(None);
        };
        let payload = json!({
            "model_name": request.model_name,
            "model_format": request.model_format,
            "gguf_quantization": request.extra_kwargs.get("gguf_quantization"),
            "gguf_model_path": request.extra_kwargs.get("gguf_model_path"),
        }).to_string();
        let mut cmd = tokio::process::Command::new(&base.python_exe);
        cmd.args(["-S", "-B", "-m", "xf_adapter.venv_provisioner", "--resolve-image-engine", "--payload-json", &payload]);
        cmd.env("PYTHONPATH", &self.abi_config.adapter_python_dir);
        if let Ok(paths) = AbiBaseConfig::join_abi_paths(&base.abi_base_paths) {
            cmd.env("XF_ABI_SITE_PACKAGES", paths);
        }
        cmd.env("XINFERENCE_HOME", xinference_home)
            .envs(self.abi_config.model_environment())
            .stdin(Stdio::null())
            .stderr(Stdio::null())
            .kill_on_drop(true);
        #[cfg(windows)]
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW

        let unavailable = || SupervisorError::ServiceUnavailable("Could not resolve the default image engine".into());
        let output = tokio::time::timeout(IMAGE_ENGINE_RESOLUTION_TIMEOUT, cmd.output())
            .await.map_err(|_| unavailable())?.map_err(|_| unavailable())?;
        if !output.status.success() {
            return Err(unavailable());
        }
        let response: Value = serde_json::from_slice(&output.stdout).map_err(|_| unavailable())?;
        let engine = response["model_engine"].as_str().ok_or_else(unavailable)?;
        validate_path_segment("model_engine", engine)?;
        Ok(Some(engine.to_owned()))
    }

    pub async fn provision_model_venv(
        &self,
        req: &LaunchModelRequest,
        xinference_home: &Path,
        writable_cache_dir: &Path,
        cancel_flag: &Arc<AtomicBool>,
    ) -> Result<ResolvedVenv, SupervisorError> {
        let base = self.resolve_base_python()?;
        let engine_dir = req
            .model_engine
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_else(|| "default".to_string());
        let target_dir = self.target_venv_dir(&req.model_name, &engine_dir, &base.python_version)?;

        let lock = {
            let mut guard = self.provision_locks.lock().unwrap();
            guard
                .entry(target_dir.clone())
                .or_insert_with(|| Arc::new(tokio::sync::Mutex::new(())))
                .clone()
        };
        let _permit = lock.lock().await;

        if cancel_flag.load(Ordering::SeqCst) {
            return Err(SupervisorError::Cancelled(req.model_name.clone()));
        }

        // Another concurrent launch may have completed provisioning while we waited on the lock.
        if target_dir.join("pyvenv.cfg").is_file()
            && target_dir.join("Scripts").join("python.exe").is_file()
        {
            return resolve_configured_venv(&target_dir, &self.abi_config);
        }

        if target_dir.exists() {
            let _ = std::fs::remove_dir_all(&target_dir);
        }

        let cache_parent = if writable_cache_dir
            .file_name()
            .and_then(|n| n.to_str())
            == Some("v2")
        {
            writable_cache_dir.parent().unwrap_or(writable_cache_dir)
        } else {
            writable_cache_dir
        };

        let uv_bin = self
            .abi_config
            .extra_path_entries
            .iter()
            .map(|dir| dir.join("uv.exe"))
            .find(|path| path.is_absolute() && path.is_file());
        let payload = json!({
            "model_type": req.model_type,
            "model_name": req.model_name,
            "model_engine": req.model_engine,
            "model_format": req.model_format,
            "model_size_in_billions": req.model_size_in_billions,
            "quantization": req.quantization,
            "gguf_quantization": req.extra_kwargs.get("gguf_quantization"),
            "gguf_model_path": req.extra_kwargs.get("gguf_model_path"),
            "download_hub": req.download_hub,
            "model_path": req.model_path,
            "target_dir": target_dir.to_string_lossy(),
            "base_python": base.python_exe.to_string_lossy(),
            "uv_bin": uv_bin,
            "extra_packages": req.extra_kwargs.get("virtual_env_packages").cloned().unwrap_or(Value::Null),
            "index_url": req.extra_kwargs.get("virtual_env_index_url").cloned().unwrap_or(Value::Null),
            "extra_index_urls": req.extra_kwargs.get("virtual_env_extra_index_urls").cloned().unwrap_or(Value::Null),
            "find_links": req.extra_kwargs.get("virtual_env_find_links").cloned().unwrap_or(Value::Null),
        });

        let mut env: std::collections::BTreeMap<String, String> = std::env::vars().collect();
        env.insert("PYTHONPATH".into(), self.abi_config.adapter_python_dir.to_string_lossy().into_owned());
        if let Ok(abi_joined) = AbiBaseConfig::join_abi_paths(&base.abi_base_paths) {
            env.insert("XF_ABI_SITE_PACKAGES".into(), abi_joined);
        }
        env.insert("XINFERENCE_HOME".into(), xinference_home.to_string_lossy().into_owned());
        env.extend(self.abi_config.model_environment().map(|(key, path)| {
            (key.to_owned(), path.to_string_lossy().into_owned())
        }));
        env.insert("XINFERENCE_CACHE_DIR".into(), cache_parent.to_string_lossy().into_owned());
        env.insert("PYTHONUNBUFFERED".into(), "1".into());
        let spec = RawProcessSpawn {
            executable: base.python_exe,
            args: vec![
                "-S".into(), "-B".into(), "-m".into(), "xf_adapter.venv_provisioner".into(),
                "--payload-json".into(), payload.to_string(),
            ],
            current_dir: None,
            env,
        };
        let diagnostics = WorkerDiagnostics::new("venv_provisioner", &req.model_name, None);
        let child = diagnostics.spawn(&spec).map_err(|_| {
            SupervisorError::BadRequest("Could not start the server's virtualenv provisioner".into())
        })?;

        let reap = || {
            let _ = child.shutdown_and_wait_job_empty(0, PROVISION_JOB_REAP_TIMEOUT_MS);
            let _ = std::fs::remove_dir_all(&target_dir);
        };
        let started = Instant::now();
        let exit_code = loop {
            if cancel_flag.load(Ordering::SeqCst) {
                diagnostics.event("venv_provision", "cancelled", "none", None);
                reap();
                return Err(SupervisorError::Cancelled(req.model_name.clone()));
            }
            if started.elapsed() > PROVISION_TIMEOUT {
                diagnostics.event("venv_provision", "failed", "timeout", None);
                reap();
                return Err(SupervisorError::BadRequest(format!(
                    "Timed out auto-creating virtualenv for `{}` after {}s",
                    req.model_name,
                    PROVISION_TIMEOUT.as_secs()
                )));
            }
            match child.try_exit_code() {
                Ok(Some(st)) => break st,
                Ok(None) => tokio::time::sleep(Duration::from_millis(100)).await,
                Err(e) => {
                    diagnostics.event("venv_provision", "failed", "process_wait", None);
                    reap();
                    return Err(SupervisorError::BadRequest(format!(
                        "Error waiting for venv provisioner for `{}`: {e}",
                        req.model_name
                    )));
                }
            }
        };

        if exit_code != 0 {
            reap();
            return Err(SupervisorError::BadRequest(format!(
                "Auto-creating virtualenv for `{}` failed (exit {})",
                req.model_name,
                exit_code as i32
            )));
        }

        resolve_configured_venv(&target_dir, &self.abi_config)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_req(name: &str, engine: Option<&str>) -> LaunchModelRequest {
        LaunchModelRequest {
            model_uid: None,
            model_name: name.to_string(),
            model_type: "embedding".to_string(),
            model_engine: engine.map(String::from),
            model_version: None,
            model_format: None,
            model_size_in_billions: None,
            quantization: None,
            replica: None,
            n_gpu: None,
            gpu_idx: None,
            replica_config: None,
            download_hub: None,
            model_path: None,
            virtual_env_dir: None,
            enable_virtual_env: None,
            adapter_mode: None,
            require_xinference_v420: None,
            max_in_flight: None,
            extra_kwargs: serde_json::Map::new(),
        }
    }

    #[test]
    fn target_venv_dir_rejects_traversal_and_stays_under_writable_root() {
        let tmp = tempfile::tempdir().unwrap();
        let writable = tmp.path().join("home").join("virtualenv").join("v4");
        let abi = AbiBaseConfig::from_env(tmp.path().join("py"));
        let prov = VenvProvisioner::new(writable.clone(), abi, None);

        assert!(prov.target_venv_dir("../evil", "default", "3.12.5").is_err());
        assert!(prov.target_venv_dir("bge", "..\\evil", "3.12.5").is_err());
        assert!(prov.target_venv_dir("bge", "default", "../3.12").is_err());

        let ok = prov
            .target_venv_dir("bge-small-zh-v1.5", "sentence_transformers", "3.12.5")
            .unwrap();
        assert_eq!(
            ok,
            writable
                .join("bge-small-zh-v1.5")
                .join("sentence_transformers")
                .join("3.12.5")
        );
    }

    #[tokio::test]
    async fn failed_provision_removes_partial_directory_cleanly() {
        let tmp = tempfile::tempdir().unwrap();
        let writable = tmp.path().join("home").join("virtualenv").join("v4");
        let base_venv = tmp.path().join("base_venv");
        std::fs::create_dir_all(base_venv.join("Scripts")).unwrap();
        std::fs::write(base_venv.join("pyvenv.cfg"), "version = 3.12.5\n").unwrap();
        // Dummy non-executable python.exe ensures child spawn fails and cleans up partial target dir
        std::fs::write(base_venv.join("Scripts").join("python.exe"), b"").unwrap();
        let abi_dir = tmp.path().join("abi_312");
        std::fs::create_dir_all(&abi_dir).unwrap();
        let abi = AbiBaseConfig::from_env(tmp.path().join("py")).with_abi_base("3.12", vec![abi_dir]);
        let prov = VenvProvisioner::new(writable.clone(), abi, Some(base_venv));

        let partial = writable.join("new-model").join("default").join("3.12.5");
        std::fs::create_dir_all(&partial).unwrap();
        std::fs::write(partial.join("stale.txt"), b"partial").unwrap();

        let flag = Arc::new(AtomicBool::new(false));
        let err = prov
            .provision_model_venv(&sample_req("new-model", Some("default")), tmp.path(), tmp.path(), &flag)
            .await
            .unwrap_err();
        assert!(matches!(err, SupervisorError::BadRequest(_)));
        assert!(!partial.exists(), "stale/partial target dir must be removed on failure");
    }

    #[tokio::test]
    async fn provision_respects_cancel_flag_before_spawning() {
        let tmp = tempfile::tempdir().unwrap();
        let writable = tmp.path().join("home").join("virtualenv").join("v4");
        let base_venv = tmp.path().join("base_venv");
        std::fs::create_dir_all(base_venv.join("Scripts")).unwrap();
        std::fs::write(base_venv.join("pyvenv.cfg"), "version = 3.12.5\n").unwrap();
        std::fs::write(base_venv.join("Scripts").join("python.exe"), b"").unwrap();
        let abi_dir = tmp.path().join("abi_312");
        std::fs::create_dir_all(&abi_dir).unwrap();
        let abi = AbiBaseConfig::from_env(tmp.path().join("py")).with_abi_base("3.12", vec![abi_dir]);
        let prov = VenvProvisioner::new(writable, abi, Some(base_venv));

        let flag = Arc::new(AtomicBool::new(true));
        let err = prov
            .provision_model_venv(&sample_req("new-model", Some("default")), tmp.path(), tmp.path(), &flag)
            .await
            .unwrap_err();
        assert!(matches!(err, SupervisorError::Cancelled(_)));
    }
}
