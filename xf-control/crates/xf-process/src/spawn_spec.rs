use std::collections::BTreeMap;
use std::env;
use std::net::SocketAddr;
use std::path::PathBuf;

use xf_config::{AbiBaseConfig, IpcRuntimeConfig};

use crate::job_object_win::RawProcessSpawn;
use crate::venv_resolver::ResolvedVenv;

/// High-level launch specification for an `xf_adapter` Python host running under `python.exe -S`.
#[derive(Debug, Clone)]
pub struct AdapterLaunchConfig {
    pub runtime_id: String,
    pub model_uid: Option<String>,
    pub generation: u64,
    pub hello_token: String,
    pub control_addr: SocketAddr,
    pub data_addr: SocketAddr,
    pub xinference_home: PathBuf,
    /// Instance-owned writable cache directory (either `<root>/v2` or `<root>`).
    /// Passed as `XINFERENCE_CACHE_DIR` so downloads and model loading share the exact same writable root.
    pub writable_cache_dir: Option<PathBuf>,
    pub cuda_visible_devices: Option<String>,
    /// Execution mode: `"mock"` for deterministic non-GPU protocol tests, `"selfcheck"` for venv probe,
    /// or `"model"` for real inference engine hosting.
    pub adapter_mode: String,
    pub ipc: IpcRuntimeConfig,
}

/// Build a `RawProcessSpawn` invoking `<venv>/Scripts/python.exe -S -u -m xf_adapter`
/// with strict isolation against stale `_xinference_parent.pth` and full PATH/CUDA preservation.
pub fn build_adapter_spawn_spec(
    venv: &ResolvedVenv,
    abi_cfg: &AbiBaseConfig,
    launch: &AdapterLaunchConfig,
) -> RawProcessSpawn {
    let mut env_map: BTreeMap<String, String> = env::vars().collect();

    // Ensure `xf_adapter` package is importable under `-S` via PYTHONPATH,
    // without polluting or writing to the target venv.
    env_map.insert(
        "PYTHONPATH".to_string(),
        abi_cfg.adapter_python_dir.to_string_lossy().into_owned(),
    );

    // Inject ABI-matched read-only v4.2.0 base site-packages (empty if none configured).
    if !venv.abi_base_paths.is_empty() {
        if let Ok(joined) = AbiBaseConfig::join_abi_paths(&venv.abi_base_paths) {
            env_map.insert("XF_ABI_SITE_PACKAGES".to_string(), joined);
        }
    } else {
        env_map.remove("XF_ABI_SITE_PACKAGES");
    }

    // Preserve host PATH (FFmpeg, CUDA, System32) and prepend extra_path_entries + venv Scripts dir.
    let mut path_parts: Vec<PathBuf> = Vec::new();
    path_parts.push(venv.venv_root.join("Scripts"));
    path_parts.extend(abi_cfg.extra_path_entries.iter().cloned());
    if let Some(existing_path) = env::var_os("PATH") {
        path_parts.extend(env::split_paths(&existing_path));
    }
    if let Ok(joined_path) = env::join_paths(&path_parts) {
        env_map.insert("PATH".to_string(), joined_path.to_string_lossy().into_owned());
    }

    // Standard UTF-8 I/O, bytecode write suppression (protects read-only production venvs), and isolated XINFERENCE_HOME
    env_map.insert("PYTHONUTF8".to_string(), "1".to_string());
    env_map.insert("PYTHONIOENCODING".to_string(), "utf-8".to_string());
    env_map.insert("PYTHONDONTWRITEBYTECODE".to_string(), "1".to_string());
    env_map.insert(
        "XINFERENCE_HOME".to_string(),
        launch.xinference_home.to_string_lossy().into_owned(),
    );
    env_map.extend(abi_cfg.model_environment().map(|(k, p)| {
        (k.into(), p.to_string_lossy().into_owned())
    }));
    if let Some(ref writable_cache) = launch.writable_cache_dir {
        let writable_root = if writable_cache.file_name().and_then(|n| n.to_str()) == Some("v2") {
            writable_cache.parent().unwrap_or(writable_cache).to_path_buf()
        } else {
            writable_cache.clone()
        };
        env_map.insert(
            "XINFERENCE_CACHE_DIR".to_string(),
            writable_root.to_string_lossy().into_owned(),
        );
    } else {
        env_map.remove("XINFERENCE_CACHE_DIR");
    }
    if let Some(ref cache_dir) = abi_cfg.xinference_cache_dir {
        // Pass shared production cache strictly as read-only fallback (`XF_READONLY_CACHE_DIR`),
        // keeping `XINFERENCE_CACHE_DIR` confined to the writable instance cache root.
        let normalized = if cache_dir.file_name().and_then(|n| n.to_str()) == Some("v2") {
            cache_dir.parent().unwrap_or(cache_dir).to_path_buf()
        } else {
            cache_dir.clone()
        };
        env_map.insert(
            "XF_READONLY_CACHE_DIR".to_string(),
            normalized.to_string_lossy().into_owned(),
        );
    } else {
        env_map.remove("XF_READONLY_CACHE_DIR");
    }
    if let Some(ref cuda_devs) = launch.cuda_visible_devices {
        env_map.insert("CUDA_VISIBLE_DEVICES".to_string(), cuda_devs.clone());
    }
    env_map.insert(
        "XINFERENCE_MODEL_UID".to_string(),
        launch
            .model_uid
            .clone()
            .unwrap_or_else(|| launch.runtime_id.clone()),
    );

    // Dual-channel handshake & ledger invariants
    env_map.insert("XF_RUNTIME_ID".to_string(), launch.runtime_id.clone());
    env_map.insert("XF_GENERATION".to_string(), launch.generation.to_string());
    env_map.insert("XF_HELLO_TOKEN".to_string(), launch.hello_token.clone());
    env_map.insert("XF_CONTROL_ADDR".to_string(), launch.control_addr.to_string());
    env_map.insert("XF_DATA_ADDR".to_string(), launch.data_addr.to_string());
    env_map.insert("XF_ADAPTER_MODE".to_string(), launch.adapter_mode.clone());
    env_map.insert(
        "XF_CANCEL_WAIT_MS".to_string(),
        launch.ipc.cancel_wait_window_ms.to_string(),
    );
    env_map.insert(
        "XF_SHUTDOWN_GRACE_MS".to_string(),
        launch.ipc.shutdown_grace_ms.to_string(),
    );
    env_map.insert(
        "XF_SETTLED_CAPACITY".to_string(),
        launch.ipc.settled_capacity.to_string(),
    );
    env_map.insert(
        "XF_DATA_CHUNK_BYTES".to_string(),
        launch.ipc.data_chunk_bytes.to_string(),
    );
    env_map.insert(
        "XF_MAX_IN_FLIGHT".to_string(),
        launch.ipc.max_in_flight.to_string(),
    );

    RawProcessSpawn {
        executable: venv.python_executable.clone(),
        args: vec![
            "-S".to_string(),
            "-B".to_string(),
            "-u".to_string(),
            "-m".to_string(),
            "xf_adapter".to_string(),
        ],
        current_dir: Some(launch.xinference_home.clone()),
        env: env_map,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::{IpAddr, Ipv4Addr};

    #[test]
    fn spawn_spec_propagates_custom_writable_cache_alongside_readonly_cache() {
        let base = std::env::temp_dir().join("xf-spawn-spec-cache-test");
        let venv = ResolvedVenv {
            venv_root: base.join("venv"),
            python_executable: base.join("venv").join("Scripts").join("python.exe"),
            python_version: "3.12.5".to_string(),
            python_abi: "3.12".to_string(),
            base_home: None,
            include_system_site_packages: false,
            abi_base_paths: Vec::new(),
        };
        let custom_writable = base.join("custom_writable").join("v2");
        let ro_shared = base.join("readonly_shared").join("v2");
        let abi_cfg = AbiBaseConfig::from_env(base.join("py"))
            .with_cache_dir(&ro_shared)
            .with_writable_cache_dir(&custom_writable);
        let addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 12345);
        let launch = AdapterLaunchConfig {
            runtime_id: "r0".to_string(),
            model_uid: Some("demo-rep0".to_string()),
            generation: 1,
            hello_token: "tok".to_string(),
            control_addr: addr,
            data_addr: addr,
            xinference_home: base.join("home"),
            writable_cache_dir: abi_cfg.writable_cache_dir.clone(),
            cuda_visible_devices: None,
            adapter_mode: "model".to_string(),
            ipc: IpcRuntimeConfig::default(),
        };
        let spec = build_adapter_spawn_spec(&venv, &abi_cfg, &launch);
        assert_eq!(
            spec.env.get("XINFERENCE_CACHE_DIR").map(String::as_str),
            Some(base.join("custom_writable").to_string_lossy().as_ref())
        );
        assert_eq!(
            spec.env.get("XF_READONLY_CACHE_DIR").map(String::as_str),
            Some(base.join("readonly_shared").to_string_lossy().as_ref())
        );
    }
}
