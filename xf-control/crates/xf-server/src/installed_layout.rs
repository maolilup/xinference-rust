use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::Context;
use xf_config::{model_paths_overlap, AbiBaseConfig, ResolvedStatePaths};

pub(crate) const INSTALL_ROOT_ENV: &str = "XF_SERVER_INSTALL_ROOT";
const INSTALL_MARKER: &str = ".xf-managed-install";

pub(crate) fn discover(exe_dir: Option<&Path>) -> anyhow::Result<Option<PathBuf>> {
    if let Some(root) = std::env::var_os(INSTALL_ROOT_ENV).filter(|root| !root.is_empty()) {
        let root = PathBuf::from(root);
        anyhow::ensure!(
            is_install_root(&root),
            "{INSTALL_ROOT_ENV} does not point to a managed xf-server installation"
        );
        return Ok(Some(root));
    }
    Ok(exe_dir
        .filter(|bin| {
            bin.file_name()
                .is_some_and(|name| name.eq_ignore_ascii_case("bin"))
        })
        .and_then(Path::parent)
        .filter(|root| is_install_root(root))
        .map(Path::to_path_buf))
}

fn is_install_root(root: &Path) -> bool {
    is_legacy_install(root) || root.join(".crates2.json").is_file()
}

pub(crate) fn is_legacy_install(root: &Path) -> bool {
    root.join("bin").join(INSTALL_MARKER).is_file()
}

pub(crate) fn find_uv(root: &Path) -> Option<PathBuf> {
    let uv = format!("uv{}", std::env::consts::EXE_SUFFIX);
    let bundled = root.join("bin").join("tools").join(&uv);
    if is_legacy_install(root) && bundled.is_file() {
        return Some(bundled);
    }
    std::env::split_paths(&std::env::var_os("PATH")?)
        .filter(|dir| dir.is_absolute())
        .map(|dir| dir.join(&uv))
        .find(|exe| exe.is_file())
}

pub(crate) fn runtime_venv(
    install_root: &Path,
    uv: Option<&Path>,
    contract_version: &str,
) -> anyhow::Result<PathBuf> {
    let tool_dir = if is_legacy_install(install_root) {
        install_root.join("runtime")
    } else {
        let uv = uv.context("Cannot find uv on PATH; install uv or specify --fallback-venv")?;
        let output = Command::new(uv)
            .args(["tool", "dir", "--no-config"])
            .output()
            .context("Cannot run `uv tool dir`")?;
        anyhow::ensure!(
            output.status.success(),
            "`uv tool dir` exited with {}",
            output.status
        );
        let dir = PathBuf::from(std::str::from_utf8(&output.stdout)?.trim());
        anyhow::ensure!(
            dir.is_absolute(),
            "`uv tool dir` did not return an absolute path"
        );
        dir
    };
    let venv = tool_dir.join("xinference");
    validate_runtime_venv(&venv, contract_version).with_context(|| {
        format!(
            "Run `uv tool install --python 3.12 --torch-backend auto \"xinference=={contract_version}\"` in the intended uv tool directory, or specify --fallback-venv"
        )
    })?;
    Ok(venv)
}

pub(crate) fn validate_runtime_venv(venv: &Path, contract_version: &str) -> anyhow::Result<()> {
    let site_packages = crate::startup_defaults::venv_site_packages(venv);
    // The HTTP contract stays at 4.2. Only accept the two qualified Python layouts.
    let contract_version = if contract_version == "4.2.0"
        && site_packages.join("xinference-4.3.0.dist-info").is_dir()
    {
        anyhow::ensure!(
            !site_packages.join("xinference-4.2.0.dist-info").exists(),
            "Ambiguous Xinference installations at {}", venv.display()
        );
        "4.3.0"
    } else {
        contract_version
    };
    let metadata = site_packages.join(format!("xinference-{contract_version}.dist-info"));
    let package = site_packages.join("xinference");
    let version_header = format!("Version: {contract_version}");
    anyhow::ensure!(
        crate::startup_defaults::is_valid_venv(venv)
            && std::fs::read_to_string(metadata.join("METADATA"))
                .is_ok_and(|data| data.lines().take_while(|line| !line.is_empty()).any(|line| line == version_header))
            && package.join("model/llm/models").is_dir(),
        "Expected a Xinference {contract_version} Python environment with the model catalog at {}",
        venv.display()
    );
    Ok(())
}

pub(crate) fn resolve_state_paths(
    home: &Path,
    model_dir: &Path,
    cache_dir: Option<PathBuf>,
    frontend: Option<PathBuf>,
    install_root: Option<&Path>,
) -> anyhow::Result<ResolvedStatePaths> {
    let Some(root) = install_root else {
        return Ok(ResolvedStatePaths::resolve(
            home, model_dir, cache_dir, frontend,
        ));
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
        (
            "XINFERENCE_WRITABLE_VIRTUALENV_DIR",
            &paths.writable_virtualenv_dir,
        ),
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
