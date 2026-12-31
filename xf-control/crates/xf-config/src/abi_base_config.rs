use std::collections::BTreeMap;
use std::env;
use std::ffi::OsString;
use std::path::{Path, PathBuf};

/// Per-ABI read-only base site-packages mapping and Python host environment configuration.
///
/// Configured exclusively via CLI / environment variables — never hardcoded inside business logic.
#[derive(Debug, Clone)]
pub struct AbiBaseConfig {
    /// Root directory containing read-only `v4` model virtualenvs (`XINFERENCE_VIRTUAL_ENV_DIR`).
    pub virtualenv_root: Option<PathBuf>,
    /// Optional read-only cache root (`XINFERENCE_CACHE_DIR`) so built-in models use v4.2.0 builtin cache trust rules.
    pub xinference_cache_dir: Option<PathBuf>,
    /// Optional instance-owned writable cache directory (`<home>/cache/v2` or `XINFERENCE_WRITABLE_CACHE_DIR`)
    /// shared identically between `DownloadManager` and model loading.
    pub writable_cache_dir: Option<PathBuf>,
    /// Path to the `xf-control/python` directory hosting the zero-dependency `xf_adapter` package.
    pub adapter_python_dir: PathBuf,
    /// Ordered read-only `site-packages` (and optional pure-Python `v4.2.0` root) per Python ABI (`"3.12"`, `"3.11"`).
    pub abi_site_packages: BTreeMap<String, Vec<PathBuf>>,
    /// Extra PATH entries prepended for child processes (e.g., FFmpeg or CUDA bin dirs).
    pub extra_path_entries: Vec<PathBuf>,
    /// The model subprocess home and persistent registry path when the model assets are isolated.
    pub model_runtime_paths: Option<(PathBuf, PathBuf)>,
}

impl AbiBaseConfig {
    /// Managed bases are optional. Never discover an arbitrary sibling venv.
    pub fn managed_runtime_root(home: &std::path::Path) -> PathBuf {
        env::var_os("XF_RUNTIME_ROOT")
            .filter(|path| !path.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| home.join("runtime"))
    }

    pub fn virtualenv_root_from_env() -> Option<PathBuf> {
        env::var_os("XINFERENCE_VIRTUAL_ENV_DIR")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    }

    pub fn from_env(adapter_python_dir: PathBuf) -> Self {
        let virtualenv_root = Self::virtualenv_root_from_env();
        let xinference_cache_dir = env::var_os("XINFERENCE_CACHE_DIR")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from);
        let mut abi_site_packages = BTreeMap::new();
        for abi in ["3.12", "3.11", "3.10", "3.13"] {
            let env_key = format!("XINFERENCE_ABI_BASE_{}", abi.replace('.', ""));
            if let Some(raw) = env::var_os(&env_key).filter(|v| !v.is_empty()) {
                let paths: Vec<PathBuf> = env::split_paths(&raw)
                    .filter(|p| !p.as_os_str().is_empty())
                    .collect();
                if !paths.is_empty() {
                    abi_site_packages.insert(abi.to_string(), paths);
                }
            }
        }
        let extra_path_entries = env::var_os("XINFERENCE_EXTRA_PATH")
            .map(|raw| {
                env::split_paths(&raw)
                    .filter(|p| !p.as_os_str().is_empty())
                    .collect()
            })
            .unwrap_or_default();

        Self {
            virtualenv_root,
            xinference_cache_dir,
            writable_cache_dir: None,
            adapter_python_dir,
            abi_site_packages,
            extra_path_entries,
            model_runtime_paths: None,
        }
    }

    pub fn model_environment(&self) -> impl Iterator<Item = (&'static str, PathBuf)> + '_ {
        // Xinference redirects XDG_CACHE_HOME before the Hub SDK initializes,
        // even when no installed model runtime paths were configured.
        inherited_hf_token_path(|key| env::var_os(key), env::home_dir())
            .map(|path| ("HF_TOKEN_PATH", path))
            .into_iter()
            // Let Python expand SDK path variables before anchoring relative
            // login paths. Workers run with a different current directory.
            .chain(env::current_dir().ok().map(|cwd| ("XF_HF_TOKEN_BASE_DIR", cwd)))
            .chain(
                self.model_runtime_paths
                    .iter()
                    .flat_map(|(home, registry)| {
                        [
                            ("XINFERENCE_HOME", home.clone()),
                            ("XF_MODEL_REGISTRY_DIR", registry.clone()),
                            ("HF_HUB_CACHE", home.join("huggingface")),
                            ("HUGGINGFACE_HUB_CACHE", home.join("huggingface")),
                            ("MODELSCOPE_CACHE", home.join("modelscope")),
                            ("XDG_CACHE_HOME", home.join("openmind_hub")),
                        ]
                    }),
            )
    }

    pub fn with_writable_cache_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.writable_cache_dir = Some(dir.into());
        self
    }

    pub fn with_abi_base(mut self, abi: impl Into<String>, paths: Vec<PathBuf>) -> Self {
        self.abi_site_packages.insert(abi.into(), paths);
        self
    }

    pub fn with_virtualenv_root(mut self, root: impl Into<PathBuf>) -> Self {
        self.virtualenv_root = Some(root.into());
        self
    }

    pub fn with_cache_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.xinference_cache_dir = Some(dir.into());
        self
    }

    pub fn base_paths_for_abi(&self, abi: &str) -> Option<&[PathBuf]> {
        self.abi_site_packages.get(abi).map(Vec::as_slice)
    }

    pub fn validate_adapter_dir(&self) -> bool {
        self.adapter_python_dir
            .join("xf_adapter")
            .join("__main__.py")
            .is_file()
    }

    pub fn join_abi_paths(paths: &[PathBuf]) -> Result<String, env::JoinPathsError> {
        let joined = env::join_paths(paths)?;
        Ok(joined.to_string_lossy().into_owned())
    }

    pub fn resolve_default_adapter_dir(workspace_hint: &Path) -> PathBuf {
        if let Some(p) = env::var_os("XF_ADAPTER_PYTHON_DIR").filter(|v| !v.is_empty()) {
            return PathBuf::from(p);
        }
        workspace_hint.join("python")
    }
}

fn inherited_hf_token_path(
    lookup: impl Fn(&str) -> Option<OsString>,
    user_home: Option<PathBuf>,
) -> Option<PathBuf> {
    if lookup("HF_TOKEN_PATH").is_some() {
        return None;
    }
    let hf_home = lookup("HF_HOME").map(PathBuf::from).or_else(|| {
        lookup("XDG_CACHE_HOME")
            .map(PathBuf::from)
            .or_else(|| user_home.map(|home| home.join(".cache")))
            .map(|cache| cache.join("huggingface"))
    })?;
    Some(hf_home.join("token"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_path_preserves_invoking_directory_for_workers() {
        let cfg = AbiBaseConfig::from_env(PathBuf::from("python"));
        let vars: std::collections::HashMap<_, _> = cfg.model_environment().collect();
        assert_eq!(vars.get("XF_HF_TOKEN_BASE_DIR"), Some(&env::current_dir().unwrap()));
    }

    #[test]
    fn token_path_keeps_hugging_face_precedence_before_model_cache_isolation() {
        for (vars, expected) in [
            (vec![], Some("user/.cache/huggingface/token")),
            (
                vec![("XDG_CACHE_HOME", "original-cache")],
                Some("original-cache/huggingface/token"),
            ),
            (
                vec![("XDG_CACHE_HOME", "original-cache"), ("HF_HOME", "hf-home")],
                Some("hf-home/token"),
            ),
            (
                vec![("HF_HOME", "hf-home"), ("HF_TOKEN_PATH", "explicit/token")],
                None,
            ),
        ] {
            let actual = inherited_hf_token_path(
                |key| {
                    vars.iter()
                        .find(|(name, _)| *name == key)
                        .map(|(_, path)| OsString::from(path))
                },
                Some(PathBuf::from("user")),
            );
            assert_eq!(
                actual,
                expected.map(|path| path.split('/').collect::<PathBuf>())
            );
        }
    }
}
