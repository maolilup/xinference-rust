use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use crate::worker_progress::lifecycle::Environment;
use std::time::{Duration, Instant};

use serde_json::{json, Value};
use xf_config::AbiBaseConfig;
use xf_process::{RawProcessSpawn, ResolvedVenv};

use crate::dual_channel_session::RuntimeError;
use crate::replica_supervisor::{validate_path_segment, LaunchModelRequest, SupervisorError};
use crate::worker_diagnostics::WorkerDiagnostics;


const PROVISION_JOB_REAP_TIMEOUT_MS: u64 = 5_000;
const MODEL_ENGINE_RESOLUTION_TIMEOUT: Duration = Duration::from_secs(60);
const DEPENDENCY_PROBE_TIMEOUT: Duration = Duration::from_secs(8);
const REPAIRED_VENV_SUFFIX: &str = "+xf-deps1";
const GGUF_REPAIR_SUFFIX: &str = "+xf-deps2";
const REPAIRED_VENV_READY: &str = ".xf-dependencies-ready";

// Match the loader that consumes each optional dependency.
// A GGUF filename alone does not turn an OCR or vLLM request into llama.cpp.
pub(crate) fn gguf_profile(req: &LaunchModelRequest) -> Option<&'static str> {
    let engine = req.model_engine.as_deref();
    if ["LLM", "embedding", "rerank"].iter().any(|kind| req.model_type.eq_ignore_ascii_case(kind))
        && crate::replica_supervisor::is_llama_backend(engine, req.model_format.as_deref())
    {
        return Some("llama");
    }
    if req.model_type.eq_ignore_ascii_case("LLM")
        && engine.is_some_and(|name| name.eq_ignore_ascii_case("vllm"))
        && req.model_format.as_deref().is_some_and(|fmt| fmt.eq_ignore_ascii_case("ggufv2"))
    {
        return Some("vllm");
    }
    if ["image", "video"].iter().any(|kind| req.model_type.eq_ignore_ascii_case(kind))
        && engine.is_some_and(|name| name.eq_ignore_ascii_case("diffusers"))
        && ["gguf_quantization", "gguf_model_path"].iter().any(|key| {
            req.extra_kwargs.get(*key).and_then(Value::as_str).is_some_and(|s| !s.trim().is_empty())
        })
    {
        return Some("diffusers");
    }
    None
}

// The worker owns the pin format. Only expose aggregate installation facts.
pub(crate) fn plan_summary(dir: &Path) -> Option<(&'static str, u64)> {
    let file = dir.join(".xf-dependency-plan.json");
    let meta = file.symlink_metadata().ok()?;
    if !meta.is_file() || meta.len() > 512 * 1024 {
        return None;
    }
    let data: Value = serde_json::from_slice(&std::fs::read(file).ok()?).ok()?;
    let kind = if data["reused"].as_bool()? { "reused" } else { "resolved" };
    Some((kind, data["linked_package_bytes"].as_u64()?))
}

fn writable_cache_parent(writable_cache_dir: &Path) -> &Path {
    if writable_cache_dir.file_name().and_then(|n| n.to_str()) == Some("v2") {
        writable_cache_dir.parent().unwrap_or(writable_cache_dir)
    } else {
        writable_cache_dir
    }
}

// uv creates pyvenv.cfg before installing packages. A sibling survives uv
// recreating the directory and keeps interrupted installations undiscoverable.
fn installing_marker(path: &Path) -> PathBuf {
    let mut name = std::ffi::OsString::from(".");
    name.push(path.file_name().unwrap_or_default());
    name.push(".xf-installing");
    path.with_file_name(name)
}

pub(crate) fn is_selectable_venv(path: &Path) -> bool {
    path.join("pyvenv.cfg").is_file()
        && matches!(installing_marker(path).try_exists(), Ok(false))
        && (!path.file_name().and_then(|name| name.to_str()).is_some_and(|name| name.ends_with(REPAIRED_VENV_SUFFIX) || name.ends_with(GGUF_REPAIR_SUFFIX))
            || path.join(REPAIRED_VENV_READY).is_file())
}

fn dependency_setup_failed(code: &str) -> SupervisorError {
    RuntimeError::RemoteError {
        code: code.into(),
        message: "Model environment setup failed".into(),
    }.into()
}

pub(crate) fn resolve_configured_venv(
    path: &Path,
    config: &AbiBaseConfig,
) -> Result<ResolvedVenv, SupervisorError> {
    if !is_selectable_venv(path) {
        return Err(dependency_setup_failed("launch_environment_setup"));
    }
    resolve_for_validation(path, config)
}

fn resolve_for_validation(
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

    fn resolve_base_python(
        &self,
        required_abi: Option<&str>,
    ) -> Result<BaseProvisionerPython, SupervisorError> {
        if let Some(explicit) = std::env::var_os("XF_PROVISIONER_PYTHON").filter(|v| !v.is_empty()) {
            let py_path = PathBuf::from(explicit);
            if let Some(base) = self.inspect_python_candidate(&py_path).filter(|base| {
                required_abi.is_none_or(|abi| base.python_version.split('.').take(2).eq(abi.split('.')))
            }) {
                return Ok(base);
            }
        }

        if let Some(ref fb) = self.fallback_python_venv {
            if let Some(resolved) = ResolvedVenv::resolve(fb, &self.abi_config, true).ok()
                .filter(|resolved| required_abi.is_none_or(|abi| abi == resolved.python_abi)) {
                return Ok(BaseProvisionerPython {
                    python_exe: resolved.python_executable,
                    python_version: resolved.python_version,
                    abi_base_paths: resolved.abi_base_paths,
                });
            }
        }

        let abis = required_abi
            .as_ref()
            .map_or(["3.12", "3.11", "3.10", "3.13"].as_slice(), std::slice::from_ref);
        for &abi in abis {
            if let Some(paths) = self.abi_config.base_paths_for_abi(abi) {
                for sp in paths {
                    if let Some(venv_root) = sp.parent().and_then(Path::parent) {
                        if let Some(resolved) = ResolvedVenv::resolve(venv_root, &self.abi_config, true).ok()
                            .filter(|resolved| abi == resolved.python_abi) {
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

        if required_abi.is_some() {
            return Err(dependency_setup_failed("launch_environment_setup"));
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

    fn engine_resolution_env(
        &self,
        xinference_home: &Path,
        writable_cache_dir: &Path,
        abi_base_paths: &[PathBuf],
    ) -> std::collections::BTreeMap<&'static str, std::ffi::OsString> {
        let mut env = std::collections::BTreeMap::new();
        env.insert(
            "PYTHONPATH",
            self.abi_config.adapter_python_dir.as_os_str().to_owned(),
        );
        if let Ok(paths) = AbiBaseConfig::join_abi_paths(abi_base_paths) {
            env.insert("XF_ABI_SITE_PACKAGES", paths.into());
        }
        env.insert("XINFERENCE_HOME", xinference_home.as_os_str().to_owned());
        for (key, path) in self.abi_config.model_environment() {
            env.insert(key, path.into_os_string());
        }
        // Upstream registration instantiates CacheManager(XINFERENCE_CACHE_DIR + "/v2").
        // Keep the probe pointing at the writable cache parent instead of read-only cache/v2.
        env.insert(
            "XINFERENCE_CACHE_DIR",
            writable_cache_parent(writable_cache_dir).as_os_str().to_owned(),
        );
        env.insert("XINFERENCE_ENABLE_VIRTUAL_ENV", "1".into());
        env.insert("PYTHONDONTWRITEBYTECODE", "1".into());
        env
    }

    pub(super) async fn resolve_model_engine(
        &self,
        request: &LaunchModelRequest,
        xinference_home: &Path,
        writable_cache_dir: &Path,
    ) -> Result<Option<String>, SupervisorError> {
        let Ok(base) = self.resolve_base_python(None) else {
            return Ok(None);
        };
        let payload = json!({
            "model_type": request.model_type,
            "model_name": request.model_name,
            "model_format": request.model_format,
            "gguf_quantization": request.extra_kwargs.get("gguf_quantization"),
            "gguf_model_path": request.extra_kwargs.get("gguf_model_path"),
        }).to_string();
        let mut cmd = tokio::process::Command::new(&base.python_exe);
        cmd.args(["-P", "-S", "-B", "-m", "xf_adapter.venv_provisioner", "--resolve-model-engine", "--payload-json", &payload]);
        cmd.envs(self.engine_resolution_env(xinference_home, writable_cache_dir, &base.abi_base_paths))
            .stdin(Stdio::null())
            .stderr(Stdio::null())
            .kill_on_drop(true);
        #[cfg(windows)]
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW

        let unavailable = || SupervisorError::ServiceUnavailable("Could not resolve the model's default engine".into());
        let output = tokio::time::timeout(MODEL_ENGINE_RESOLUTION_TIMEOUT, cmd.output())
            .await.map_err(|_| unavailable())?.map_err(|_| unavailable())?;
        if !output.status.success() {
            return Err(unavailable());
        }
        let response: Value = serde_json::from_slice(&output.stdout).map_err(|_| unavailable())?;
        if response.get("model_engine").is_some_and(Value::is_null) {
            return Ok(None);
        }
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
        repair_abi: Option<&str>,
        llama_gpu: Option<&str>,
    ) -> Result<ResolvedVenv, SupervisorError> {
        self.provision_with_outcome(req, xinference_home, writable_cache_dir, cancel_flag, repair_abi, llama_gpu)
            .await.map(|(venv, _)| venv)
    }

    pub(crate) async fn provision_with_outcome(
        &self,
        req: &LaunchModelRequest,
        xinference_home: &Path,
        writable_cache_dir: &Path,
        cancel_flag: &Arc<AtomicBool>,
        repair_abi: Option<&str>,
        llama_gpu: Option<&str>,
    ) -> Result<(ResolvedVenv, Environment), SupervisorError> {
        let base = self.resolve_base_python(repair_abi)?;
        let mut repair_dependencies = repair_abi.is_some();
        let profile = gguf_profile(req);
        let mut suffix = REPAIRED_VENV_SUFFIX;
        let engine_dir = req
            .model_engine
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_else(|| "default".to_string());
        // A CPU launch may win the original directory between lookup and
        // lock acquisition. Retry only the same-ABI side directory, never
        // overwrite a published environment or hold both locks at once.
        let (target_dir, _permit) = loop {
            let version = if repair_dependencies {
                format!("{}{}", base.python_version, suffix)
            } else {
                base.python_version.clone()
            };
            let target = self.target_venv_dir(&req.model_name, &engine_dir, &version)?;
            let lock = {
                let mut locks = self.provision_locks.lock().unwrap();
                locks.entry(target.clone()).or_default().clone()
            };
            let permit = tokio::select! {
                biased;
                _ = crate::replica_supervisor::wait_until_cancelled(cancel_flag) => {
                    return Err(SupervisorError::Cancelled(req.model_name.clone()));
                }
                permit = lock.lock_owned() => permit,
            };
            if cancel_flag.load(Ordering::SeqCst) {
                return Err(SupervisorError::Cancelled(req.model_name.clone()));
            }
            if !is_selectable_venv(&target) || !target.join("Scripts/python.exe").is_file() {
                break (target, permit);
            }
            let resolved = resolve_configured_venv(&target, &self.abi_config)?;
            if !base.python_version.split('.').take(2).eq(resolved.python_abi.split('.')) {
                return Err(dependency_setup_failed("launch_environment_setup"));
            }
            if (!repair_dependencies && llama_gpu.is_none() && profile.is_none()) || self.existing_dependencies_compatible(
                &resolved, llama_gpu, profile, cancel_flag, &req.model_name,
            ).await? {
                return Ok((resolved, Environment::ExistingUnderLock));
            }
            // A previously published side environment can predate GGUF checks.
            // Never repair it in place, even after waiting on its lock.
            if repair_dependencies && profile.is_some() && suffix == REPAIRED_VENV_SUFFIX {
                suffix = GGUF_REPAIR_SUFFIX;
                continue;
            }
            if repair_dependencies {
                return Err(dependency_setup_failed(if llama_gpu.is_some() {
                    "launch_llamacpp_cuda"
                } else {
                    "launch_dependency_resolution"
                }));
            }
            repair_dependencies = true;
        };

        let marker = installing_marker(&target_dir);
        let setup_error = |_| dependency_setup_failed("launch_environment_setup");
        std::fs::create_dir_all(target_dir.parent().unwrap()).map_err(setup_error)?;
        std::fs::write(&marker, b"").map_err(setup_error)?;
        let discard = || {
            if !target_dir.try_exists()? {
                return std::fs::remove_file(&marker);
            }
            std::fs::remove_dir_all(&target_dir)?;
            std::fs::remove_file(&marker)
        };
        if target_dir.try_exists().map_err(setup_error)? {
            std::fs::remove_dir_all(&target_dir).map_err(setup_error)?;
        }

        let cache_parent = writable_cache_parent(writable_cache_dir);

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
            "plan_root": self.writable_virtualenv_dir,
            "llama_cuda_devices": llama_gpu,
            "gguf_profile": profile,
            // This path always probes the resolved target before publishing it.
            "final_probe_by_supervisor": true,
            // Resolve against the server home before applying model-specific paths.
            "llama_wheel_dir": std::env::var_os("XF_XLLAMACPP_WHEEL_DIR")
                .filter(|dir| !dir.is_empty())
                .map(PathBuf::from)
                .unwrap_or_else(|| xinference_home.join("wheels")),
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
        // Imports during dependency planning can initialize the CUDA runtime
        // before the wheel selector queries torch. Apply the mask at spawn.
        if let Some(devices) = llama_gpu {
            env.insert("CUDA_VISIBLE_DEVICES".into(), devices.to_owned());
        }
        env.insert("PYTHONUNBUFFERED".into(), "1".into());
        let mut spec = RawProcessSpawn {
            executable: base.python_exe,
            args: vec![
                "-P".into(), "-S".into(), "-B".into(), "-m".into(), "xf_adapter.venv_provisioner".into(),
                "--payload-json".into(), payload.to_string(),
            ],
            current_dir: None,
            env,
        };
        let mut deadline = crate::provision_deadline::ProvisionDeadline::new(
            xf_config::ProvisionTimeouts::from_env(),
        );
        let started = Instant::now();
        let mut retried = false;
        let resolved = loop {
            if cancel_flag.load(Ordering::SeqCst) {
                let _ = discard();
                return Err(SupervisorError::Cancelled(req.model_name.clone()));
            }
            let diagnostics = WorkerDiagnostics::new("venv_provisioner", &req.model_name, None);
            let child = diagnostics.spawn(&spec).map_err(|_| {
                let _ = discard();
                SupervisorError::BadRequest("Could not start the server's virtualenv provisioner".into())
            })?;

            let reap = || {
                if child.shutdown_and_wait_job_empty(0, PROVISION_JOB_REAP_TIMEOUT_MS).is_ok() {
                    let _ = discard();
                }
            };
            let exit_code = loop {
                if cancel_flag.load(Ordering::SeqCst) {
                    diagnostics.event("venv_provision", "cancelled", "none", None);
                    reap();
                    return Err(SupervisorError::Cancelled(req.model_name.clone()));
                }
                let (step, milestone) = diagnostics.provision_step();
                if let Some((phase, limit)) = deadline.expired(started.elapsed(), step) {
                    diagnostics.event(step, "failed", "timeout", None);
                    reap();
                    return Err(SupervisorError::BadRequest(format!(
                        "Timed out auto-creating virtualenv for `{}` after {}s ({phase} limit {}s, stage {step}, last uv milestone {milestone})",
                        req.model_name,
                        started.elapsed().as_secs(),
                        limit.as_secs()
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
                return Err(dependency_setup_failed(
                    diagnostics.provision_failure().unwrap_or("launch_environment_setup"),
                ));
            }

            let resolved = resolve_for_validation(&target_dir, &self.abi_config).inspect_err(|_| reap())?;
            let compatible = self.existing_dependencies_compatible(&resolved, llama_gpu, profile, cancel_flag, &req.model_name).await.inspect_err(|_| reap())?;
            if cancel_flag.load(Ordering::SeqCst) {
                reap();
                return Err(SupervisorError::Cancelled(req.model_name.clone()));
            }
            if !compatible && !retried && matches!(plan_summary(&target_dir), Some(("reused", _))) {
                // The model-specific probe is authoritative even with identical
                // wheel versions. Keep the marker, lock and original deadline.
                child.shutdown_and_wait_job_empty(0, PROVISION_JOB_REAP_TIMEOUT_MS)
                    .map_err(|_| dependency_setup_failed("launch_environment_setup"))?;
                std::fs::remove_dir_all(&target_dir).map_err(setup_error)?;
                spec.env.insert("XF_SKIP_PLAN_REPLAY".into(), "1".into());
                retried = true;
                continue;
            }
            if !compatible {
                reap();
                return Err(dependency_setup_failed(if llama_gpu.is_some() { "launch_llamacpp_cuda" } else { "launch_dependency_resolution" }));
            }
            if repair_dependencies {
                std::fs::write(target_dir.join(REPAIRED_VENV_READY), b"").map_err(|_| {
                    reap();
                    dependency_setup_failed("launch_environment_setup")
                })?;
            }
            break resolved;
        };
        // Publish only after the interpreter and dependency probe both passed.
        std::fs::remove_file(&marker).map_err(setup_error)?;
        let outcome = if repair_dependencies { Environment::CreatedSide } else { Environment::Created };
        Ok((resolved, outcome))
    }

    pub(crate) async fn existing_dependencies_compatible(
        &self,
        venv: &ResolvedVenv,
        llama_gpu: Option<&str>,
        profile: Option<&str>,
        cancel_flag: &AtomicBool,
        model_uid: &str,
    ) -> Result<bool, SupervisorError> {
        let site_packages = venv.venv_root.join("Lib").join("site-packages");
        let has_dedicated_diffusers = std::fs::read_dir(site_packages).is_ok_and(|entries| {
            entries.filter_map(Result::ok).any(|entry| {
                entry.file_name().to_str().is_some_and(|name| name.starts_with("diffusers-") && name.ends_with(".dist-info"))
            })
        });
        if !has_dedicated_diffusers && llama_gpu.is_none() && profile.is_none() {
            return Ok(true);
        }

        let mut cmd = tokio::process::Command::new(&venv.python_executable);
        cmd.args(["-P", "-S", "-B", "-m", "xf_adapter.venv_dependency_probe"])
            .env("PYTHONPATH", &self.abi_config.adapter_python_dir)
            .stdin(Stdio::null())
            .stderr(Stdio::null())
            .kill_on_drop(true);
        if let Some(name) = profile {
            cmd.arg("--gguf-profile").arg(name);
        }
        if let Some(devices) = llama_gpu {
            cmd.arg("--llama-cuda").env("CUDA_VISIBLE_DEVICES", devices);
        }
        if let Ok(paths) = AbiBaseConfig::join_abi_paths(&venv.abi_base_paths) {
            cmd.env("XF_ABI_SITE_PACKAGES", paths);
        }
        #[cfg(windows)]
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW

        let unavailable = || dependency_setup_failed("launch_environment_setup");
        let output = cancellable_probe(cancel_flag, async { cmd.output().await }).await
            .ok_or_else(|| SupervisorError::Cancelled(model_uid.to_string()))?
            .map_err(|_| unavailable())?.map_err(|_| unavailable())?;
        if !output.status.success() {
            return Err(unavailable());
        }
        let result: Value = serde_json::from_slice(&output.stdout).map_err(|_| unavailable())?;
        result["compatible"].as_bool().ok_or_else(unavailable)
    }
}

// Shared by fallback, lock-wait reuse and post-install verification. Dropping
// Command::output with kill_on_drop stops a pending native import on cancel.
async fn cancellable_probe<F: std::future::Future>(
    flag: &AtomicBool,
    probe: F,
) -> Option<Result<F::Output, tokio::time::error::Elapsed>> {
    tokio::select! {
        biased;
        _ = crate::replica_supervisor::wait_until_cancelled(flag) => None,
        output = tokio::time::timeout(DEPENDENCY_PROBE_TIMEOUT, probe) => Some(output),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn cancelled_probe_never_starts_and_pending_probe_is_dropped() {
        let flag = AtomicBool::new(true);
        assert!(cancellable_probe(&flag, async { panic!("cancelled probe started") }).await.is_none());
        flag.store(false, Ordering::SeqCst);
        let (result, ()) = tokio::join!(
            tokio::time::timeout(Duration::from_secs(1), cancellable_probe(&flag, std::future::pending::<()>())),
            async {
                tokio::time::sleep(Duration::from_millis(20)).await;
                flag.store(true, Ordering::SeqCst);
            }
        );
        assert!(result.unwrap().is_none());
    }

    #[test]
    fn plan_summary_handles_old_and_malformed_environments() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join(".xf-dependency-plan.json");
        assert_eq!(plan_summary(dir.path()), None);
        std::fs::write(&file, b"{").unwrap();
        assert_eq!(plan_summary(dir.path()), None);
        std::fs::write(file, br#"{"reused":true,"linked_package_bytes":123}"#).unwrap();
        assert_eq!(plan_summary(dir.path()), Some(("reused", 123)));
    }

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
            idle_sleep: None,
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

    #[test]
    fn installing_environment_is_hidden_until_published() {
        let tmp = tempfile::tempdir().unwrap();
        let target = tmp.path().join("3.12.5");
        let marker = tmp.path().join(".3.12.5.xf-installing");
        std::fs::write(&marker, b"").unwrap();
        std::fs::create_dir_all(target.join("Scripts")).unwrap();
        std::fs::write(target.join("pyvenv.cfg"), "version = 3.12.5\n").unwrap();
        std::fs::write(target.join("Scripts/python.exe"), b"").unwrap();
        assert!(!is_selectable_venv(&target));
        std::fs::remove_file(marker).unwrap();
        assert!(is_selectable_venv(&target));
    }

    #[test]
    fn gguf_dependency_profile_tracks_the_loader_not_the_model_name() {
        let mut req = sample_req("custom", Some("llama.cpp"));
        for kind in ["embedding", "rerank", "LLM"] {
            req.model_type = kind.into();
            assert_eq!(gguf_profile(&req), Some("llama"));
        }
        req.model_format = Some("ggufv2".into());
        req.model_engine = Some("vLLM".into());
        assert_eq!(gguf_profile(&req), Some("vllm"));
        req.model_engine = None;
        assert_eq!(gguf_profile(&req), Some("llama"));
        req.model_type = "image".into();
        req.model_engine = Some("diffusers".into());
        assert_eq!(gguf_profile(&req), None);
        req.extra_kwargs.insert("gguf_quantization".into(), json!("Q4_K_M"));
        assert_eq!(gguf_profile(&req), Some("diffusers"));
        req.model_engine = Some("llama.cpp".into());
        assert_eq!(gguf_profile(&req), None); // OCR constructs Server directly.
    }

    #[test]
    fn optional_gguf_templates_select_only_the_active_media_or_vllm_backend() {
        let mut req = sample_req("family", Some("Diffusers"));
        req.model_type = "video".into();
        assert_eq!(gguf_profile(&req), None);
        req.extra_kwargs.insert("gguf_model_path".into(), json!("transformer.gguf"));
        assert_eq!(gguf_profile(&req), Some("diffusers"));
        req.model_engine = Some("other".into());
        assert_eq!(gguf_profile(&req), None);
        req.model_type = "LLM".into();
        req.model_engine = Some("vLLM".into());
        req.model_format = Some("pytorch".into());
        assert_eq!(gguf_profile(&req), None);
        req.model_format = Some("ggufv2".into());
        assert_eq!(gguf_profile(&req), Some("vllm"));
    }

    #[test]
    fn second_gguf_repair_needs_a_publication_marker() {
        let tmp = tempfile::tempdir().unwrap();
        let side = tmp.path().join(format!("3.12.5{GGUF_REPAIR_SUFFIX}"));
        std::fs::create_dir(&side).unwrap();
        std::fs::write(side.join("pyvenv.cfg"), "").unwrap();
        assert!(!is_selectable_venv(&side));
        std::fs::write(side.join(REPAIRED_VENV_READY), "").unwrap();
        assert!(is_selectable_venv(&side));
        std::fs::write(installing_marker(&side), "").unwrap();
        assert!(!is_selectable_venv(&side));
    }

    #[test]
    fn repaired_environment_is_not_selectable_until_marked_ready() {
        let tmp = tempfile::tempdir().unwrap();
        let original = tmp.path().join("3.12.5");
        let repaired = tmp.path().join(format!("3.12.5{REPAIRED_VENV_SUFFIX}"));
        std::fs::create_dir(&original).unwrap();
        std::fs::create_dir(&repaired).unwrap();
        for path in [&original, &repaired] {
            std::fs::write(path.join("pyvenv.cfg"), b"version = 3.12.5\n").unwrap();
        }
        assert!(is_selectable_venv(&original));
        assert!(!is_selectable_venv(&repaired));
        std::fs::write(repaired.join(REPAIRED_VENV_READY), b"").unwrap();
        assert!(is_selectable_venv(&repaired));
    }

    #[test]
    fn repairing_an_old_environment_selects_a_base_with_the_same_abi() {
        let tmp = tempfile::tempdir().unwrap();
        let make_base = |name: &str, version: &str| {
            let base = tmp.path().join(name);
            let site = base.join("Lib/site-packages");
            std::fs::create_dir_all(&site).unwrap();
            std::fs::create_dir(base.join("Scripts")).unwrap();
            std::fs::write(base.join("Scripts/python.exe"), b"").unwrap();
            std::fs::write(base.join("pyvenv.cfg"), format!("version = {version}\n")).unwrap();
            (base, site)
        };
        let (fallback, py312) = make_base("py312", "3.12.5");
        let (matching, py311) = make_base("py311", "3.11.9");
        let abi = AbiBaseConfig::from_env(tmp.path().join("adapter"))
            .with_abi_base("3.11", vec![py311])
            .with_abi_base("3.12", vec![py312]);
        let provisioner = VenvProvisioner::new(tmp.path().join("model-envs"), abi, Some(fallback));
        let selected = provisioner.resolve_base_python(Some("3.11")).unwrap();
        assert_eq!(selected.python_exe, matching.join("Scripts/python.exe"));
        assert!(provisioner.resolve_base_python(Some("3.9")).is_err());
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
            .provision_model_venv(&sample_req("new-model", Some("default")), tmp.path(), tmp.path(), &flag, None, None)
            .await
            .unwrap_err();
        assert!(matches!(err, SupervisorError::BadRequest(_)));
        assert!(!installing_marker(&partial).exists());
        assert!(!partial.exists(), "stale/partial target dir must be removed on failure");
    }

    #[tokio::test]
    #[ignore = "requires XF_TEST_PLAN_VENV pointing to an existing Python 3.12 venv"]
    async fn rejected_replay_retries_once_before_publication() {
        let base = PathBuf::from(std::env::var_os("XF_TEST_PLAN_VENV").unwrap());
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        let pkg = root.join("xf_adapter");
        std::fs::create_dir(&pkg).unwrap();
        std::fs::write(pkg.join("__init__.py"), "").unwrap();
        std::fs::write(pkg.join("venv_provisioner.py"), r#"
import json, os, sys, venv
from pathlib import Path
p = json.loads(sys.argv[-1])
target = Path(p["target_dir"])
assert not target.exists()
assert target.with_name("." + target.name + ".xf-installing").is_file()
venv.EnvBuilder(with_pip=False, symlinks=False).create(target)
# Mainline runs the dependency probe for dedicated Diffusers installations.
(target / "Lib" / "site-packages" / "diffusers-1.0.dist-info").mkdir()
reused = os.environ.get("XF_SKIP_PLAN_REPLAY") != "1"
(target / ".xf-dependency-plan.json").write_text(json.dumps(dict(reused=reused, linked_package_bytes=0)))
with (Path(p["plan_root"]) / "attempts").open("a") as f:
    f.write("R" if reused else "F")
"#).unwrap();
        std::fs::write(pkg.join("venv_dependency_probe.py"), r#"
import json, sys
from pathlib import Path
receipt = Path(sys.executable).parent.parent / ".xf-dependency-plan.json"
print(json.dumps(dict(compatible=not json.loads(receipt.read_text())["reused"])))
"#).unwrap();
        let abi = AbiBaseConfig::from_env(root.to_owned())
            .with_abi_base("3.12", vec![root.to_owned()]);
        let prov = VenvProvisioner::new(root.join("models"), abi, Some(base));
        let mut req = sample_req("demo", Some("diffusers"));
        req.model_type = "image".into();
        let flag = Arc::new(AtomicBool::new(false));
        let ready = prov.provision_model_venv(&req, root, root, &flag, None, None).await.unwrap();
        assert_eq!(std::fs::read_to_string(root.join("models/attempts")).unwrap(), "RF");
        let dir = ready.python_executable.parent().unwrap().parent().unwrap();
        assert!(is_selectable_venv(dir));
        assert_eq!(plan_summary(dir), Some(("resolved", 0)));
    }

    #[tokio::test]
    #[ignore = "requires XF_TEST_PLAN_VENV pointing to an existing Python 3.12 venv"]
    async fn queued_gpu_rechecks_same_abi_side_directory_after_cpu_wins() {
        let base = PathBuf::from(std::env::var_os("XF_TEST_PLAN_VENV").unwrap());
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        let pkg = root.join("xf_adapter");
        std::fs::create_dir(&pkg).unwrap();
        std::fs::write(pkg.join("__init__.py"), "").unwrap();
        std::fs::write(pkg.join("venv_dependency_probe.py"), r#"
import json, os, sys
from pathlib import Path
assert "--llama-cuda" in sys.argv and os.environ["CUDA_VISIBLE_DEVICES"] == "2"
print(json.dumps(dict(compatible=Path(sys.executable).parent.parent.name.endswith("+xf-deps1"))))
"#).unwrap();
        let abi = AbiBaseConfig::from_env(root.to_owned()).with_abi_base("3.12", vec![root.to_owned()]);
        let prov = VenvProvisioner::new(root.join("models"), abi, Some(base.clone()));
        let version = prov.resolve_base_python(None).unwrap().python_version;
        let original = prov.target_venv_dir("demo", "llama.cpp", &version).unwrap();
        let side = original.with_file_name(format!("{version}{REPAIRED_VENV_SUFFIX}"));
        let lock = Arc::new(tokio::sync::Mutex::new(()));
        prov.provision_locks.lock().unwrap().insert(original.clone(), lock.clone());
        let owner = lock.lock().await;
        let flag = Arc::new(AtomicBool::new(false));
        let req = sample_req("demo", Some("llama.cpp"));
        let waiting = prov.provision_with_outcome(&req, root, root, &flag, None, Some("2"));
        let (result, ()) = tokio::join!(waiting, async {
            for dir in [&original, &side] {
                std::fs::create_dir_all(dir.join("Scripts")).unwrap();
                for file in ["Scripts/python.exe", "pyvenv.cfg"] {
                    std::fs::copy(base.join(file), dir.join(file)).unwrap();
                }
            }
            std::fs::write(original.join("owner"), b"cpu").unwrap();
            std::fs::write(side.join(REPAIRED_VENV_READY), b"").unwrap();
            drop(owner);
        });
        let (resolved, outcome) = result.unwrap();
        assert_eq!(outcome, Environment::ExistingUnderLock);
        assert_eq!(resolved.venv_root, side);
        assert_eq!(std::fs::read(original.join("owner")).unwrap(), b"cpu");
        assert!(lock.try_lock().is_ok());
    }

    #[tokio::test]
    async fn queued_provision_cancel_does_not_wait_for_owner() {
        let tmp = tempfile::tempdir().unwrap();
        let base = tmp.path().join("base");
        std::fs::create_dir_all(base.join("Scripts")).unwrap();
        std::fs::write(base.join("pyvenv.cfg"), "version = 3.12.5\n").unwrap();
        std::fs::write(base.join("Scripts/python.exe"), b"").unwrap();
        let abi = AbiBaseConfig::from_env(tmp.path().join("py"))
            .with_abi_base("3.12", vec![tmp.path().to_owned()]);
        let prov = VenvProvisioner::new(tmp.path().join("v4"), abi, Some(base));
        let target = prov.target_venv_dir("test", "default", "3.12.5").unwrap();
        let lock = Arc::new(tokio::sync::Mutex::new(()));
        prov.provision_locks.lock().unwrap().insert(target.clone(), lock.clone());
        let _owner = lock.lock().await;
        let flag = Arc::new(AtomicBool::new(false));
        let request = sample_req("test", Some("default"));
        let waiting = prov.provision_model_venv(&request, tmp.path(), tmp.path(), &flag, None, None);
        let (result, ()) = tokio::join!(tokio::time::timeout(Duration::from_secs(1), waiting), async {
            tokio::time::sleep(Duration::from_millis(20)).await;
            flag.store(true, Ordering::SeqCst);
        });
        assert!(matches!(result, Ok(Err(SupervisorError::Cancelled(_)))));
        assert!(!target.exists());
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
            .provision_model_venv(&sample_req("new-model", Some("default")), tmp.path(), tmp.path(), &flag, None, None)
            .await
            .unwrap_err();
        assert!(matches!(err, SupervisorError::Cancelled(_)));
    }

    #[test]
    fn engine_resolution_overrides_readonly_cache_dir_with_writable_parent() {
        let tmp = tempfile::tempdir().unwrap();
        let readonly_cache = tmp.path().join("readonly").join("cache").join("v2");
        let writable_cache = tmp.path().join("home").join("cache").join("v2");
        let home = tmp.path().join("home");
        let mut abi = AbiBaseConfig::from_env(tmp.path().join("py"));
        abi.xinference_cache_dir = Some(readonly_cache);
        let prov = VenvProvisioner::new(tmp.path().join("v4"), abi, None);

        let env = prov.engine_resolution_env(&home, &writable_cache, &[]);
        assert_eq!(
            env.get("XINFERENCE_CACHE_DIR").map(|v| v.as_os_str()),
            Some(home.join("cache").as_os_str())
        );
        assert_eq!(env.get("XINFERENCE_ENABLE_VIRTUAL_ENV").map(|v| v.as_os_str()), Some("1".as_ref()));
        assert_eq!(env.get("PYTHONDONTWRITEBYTECODE").map(|v| v.as_os_str()), Some("1".as_ref()));
    }
}
