use std::path::{Path, PathBuf};

use xf_config::{model_paths_overlap, AbiBaseConfig, ResolvedStatePaths};

pub(crate) const INSTALL_ROOT_ENV: &str = "XF_SERVER_INSTALL_ROOT";
const INSTALL_MARKER: &str = ".xf-managed-install";

pub(crate) fn discover(exe_dir: Option<&Path>) -> anyhow::Result<Option<PathBuf>> {
    if let Some(root) = std::env::var_os(INSTALL_ROOT_ENV).filter(|root| !root.is_empty()) {
        let root = PathBuf::from(root);
        anyhow::ensure!(
            root.join("bin").join(INSTALL_MARKER).is_file(),
            "{INSTALL_ROOT_ENV} does not point to a managed xf-server installation"
        );
        return Ok(Some(root));
    }
    Ok(exe_dir
        .filter(|bin| bin.join(INSTALL_MARKER).is_file())
        .and_then(Path::parent)
        .map(Path::to_path_buf))
}

pub(crate) fn runtime_venv(install_root: &Path, contract_version: &str) -> anyhow::Result<PathBuf> {
    let venv = install_root.join("runtime").join("xinference");
    let site_packages = venv.join("Lib").join("site-packages");
    let metadata = site_packages.join(format!("xinference-{contract_version}.dist-info"));
    let package = site_packages.join("xinference");
    anyhow::ensure!(
        venv.join("pyvenv.cfg").is_file()
            && venv.join("Scripts").join("python.exe").is_file()
            && metadata.join("METADATA").is_file()
            && package.join("model/llm/models").is_dir()
            && package.join("ui/web/dist/index.html").is_file(),
        "Installed Xinference {contract_version} Python environment is incomplete; rerun the installation script"
    );
    Ok(venv)
}

pub(crate) fn resolve_state_paths(
    home: &Path,
    model_dir: &Path,
    cache_dir: Option<PathBuf>,
    frontend: Option<PathBuf>,
    install_root: Option<&Path>,
) -> anyhow::Result<ResolvedStatePaths> {
    let Some(root) = install_root else {
        return Ok(ResolvedStatePaths::resolve(home, model_dir, cache_dir, frontend));
    };
    let paths = ResolvedStatePaths::resolve_for_installation(home, model_dir, cache_dir, frontend);
    let readonly_venv = shared_virtualenv_dir(home);
    validate_model_asset_paths(&paths, &readonly_venv, root)?;
    Ok(paths)
}

pub(crate) fn shared_virtualenv_dir(home: &Path) -> PathBuf {
    AbiBaseConfig::virtualenv_root_from_env()
        .unwrap_or_else(|| ResolvedStatePaths::legacy_virtualenv_dir(home))
}

fn validate_model_asset_paths(
    paths: &ResolvedStatePaths,
    readonly_venv: &Path,
    install_root: &Path,
) -> anyhow::Result<()> {
    let legacy_cache = paths.xinference_home.join("cache").join("v2");
    let legacy_venv = ResolvedStatePaths::legacy_virtualenv_dir(&paths.xinference_home);
    let legacy_huggingface = paths.xinference_home.join("huggingface");
    let legacy_modelscope = paths.xinference_home.join("modelscope");
    let legacy_openmind = paths.xinference_home.join("openmind_hub");
    let readonly = [
        paths.cache_dir.as_deref(),
        Some(readonly_venv),
        Some(legacy_cache.as_path()),
        Some(legacy_venv.as_path()),
        Some(legacy_huggingface.as_path()),
        Some(legacy_modelscope.as_path()),
        Some(legacy_openmind.as_path()),
        Some(install_root),
    ];
    for (name, writable) in [
        ("XINFERENCE_WRITABLE_CACHE_DIR", &paths.writable_cache_dir),
        ("XINFERENCE_WRITABLE_VIRTUALENV_DIR", &paths.writable_virtualenv_dir),
        ("Installed model runtime home", &paths.model_runtime_home),
    ] {
        for root in readonly.into_iter().flatten() {
            anyhow::ensure!(
                !model_paths_overlap(writable, root).map_err(anyhow::Error::msg)?,
                "{name} overlaps a read-only model asset directory"
            );
        }
    }
    anyhow::ensure!(
        !model_paths_overlap(&paths.writable_cache_dir, &paths.writable_virtualenv_dir)
            .map_err(anyhow::Error::msg)?,
        "Writable cache and virtualenv directories overlap"
    );
    Ok(())
}
