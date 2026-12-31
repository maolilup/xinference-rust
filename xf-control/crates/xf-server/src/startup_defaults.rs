use std::fs;
use std::path::{Path, PathBuf};

use xf_config::AbiBaseConfig;
use xf_process::ResolvedVenv;
use xf_registry::ModelType;

/// Parse a boolean environment variable using upstream `xinference/constants.py#L23-L35` rules.
pub fn parse_env_bool(name: &str, default: bool) -> anyhow::Result<bool> {
    parse_env_bool_from(std::env::var(name).ok().as_deref(), name, default)
}

fn parse_env_bool_from(raw: Option<&str>, name: &str, default: bool) -> anyhow::Result<bool> {
    let Some(val) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(default);
    };
    match val.to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Ok(true),
        "0" | "false" | "no" | "off" => Ok(false),
        _ => anyhow::bail!("{name} must be one of true/false, 1/0, yes/no, or on/off; got {val:?}"),
    }
}

/// Resolve `XINFERENCE_HOME` matching upstream `Path.home() / ".xinference"` when omitted.
pub fn resolve_xinference_home(explicit: Option<PathBuf>) -> anyhow::Result<PathBuf> {
    if let Some(p) = explicit.filter(|p| !p.as_os_str().is_empty()) {
        return Ok(p);
    }
    let home = std::env::var_os("USERPROFILE")
        .or_else(|| std::env::var_os("HOME"))
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .ok_or_else(|| {
            anyhow::anyhow!(
                "Cannot determine default XINFERENCE_HOME (USERPROFILE/HOME unset); pass --xinference-home or set XINFERENCE_HOME"
            )
        })?;
    Ok(home.join(".xinference"))
}

/// Discover fallback Python venv from explicit arg, active `VIRTUAL_ENV`, or local `.venv`/`venv` dirs.
pub fn discover_fallback_venv(
    explicit: Option<PathBuf>,
    exe_dir: Option<&Path>,
    cwd: Option<&Path>,
) -> Option<PathBuf> {
    discover_fallback_venv_with(
        explicit,
        std::env::var_os("VIRTUAL_ENV").map(PathBuf::from),
        exe_dir,
        cwd,
    )
}

fn discover_fallback_venv_with(
    explicit: Option<PathBuf>,
    active_virtual_env: Option<PathBuf>,
    exe_dir: Option<&Path>,
    cwd: Option<&Path>,
) -> Option<PathBuf> {
    if let Some(p) = explicit.filter(|p| !p.as_os_str().is_empty()) {
        return Some(p);
    }
    if let Some(active) = active_virtual_env.filter(|p| is_valid_venv(p)) {
        return Some(active);
    }
    let mut candidates = Vec::new();
    if let Some(c) = cwd {
        candidates.push(c.join(".venv"));
        candidates.push(c.join("venv"));
    }
    if let Some(e) = exe_dir {
        candidates.push(e.join(".venv"));
        candidates.push(e.join("../../..").join(".venv"));
    }
    candidates
        .into_iter()
        .find(|p| is_valid_venv(p) && venv_has_xinference(p))
}

/// Read `<venv>/pyvenv.cfg` and register `<venv>/Lib/site-packages` for its Python ABI unless already set.
pub fn enrich_abi_config_from_venv(abi_config: &mut AbiBaseConfig, fallback_venv: Option<&Path>) {
    let Some(venv) = fallback_venv else {
        return;
    };
    let Ok(resolved) = ResolvedVenv::resolve(venv, abi_config, false) else {
        return;
    };
    let site_packages = venv_site_packages(&resolved.venv_root);
    if site_packages.is_dir() {
        abi_config
            .abi_site_packages
            .entry(resolved.python_abi)
            .or_insert_with(|| vec![site_packages]);
    }
}

/// Only explicitly named, ABI-matching bases with a supported Python catalog.
pub fn managed_bases(root: &Path, contract: &str) -> Vec<PathBuf> {
    ["3.12", "3.11", "3.10", "3.13"].into_iter().filter_map(|abi| {
        let path = root.join(format!("py{}", abi.replace('.', "")));
        if crate::installed_layout::validate_runtime_venv(&path, contract).is_err() {
            return None;
        }
        let cfg = AbiBaseConfig::from_env(PathBuf::new());
        let resolved = ResolvedVenv::resolve(&path, &cfg, false).ok()?;
        (resolved.python_abi == abi).then_some(path)
    }).collect()
}

/// Locate built-in `xinference/model` catalog via explicit arg, workspace/exe relative paths, or venv.
pub fn resolve_model_dir(
    explicit: Option<PathBuf>,
    fallback_venv: Option<&Path>,
    exe_dir: Option<&Path>,
    cwd: Option<&Path>,
) -> anyhow::Result<PathBuf> {
    if let Some(p) = explicit.filter(|p| !p.as_os_str().is_empty()) {
        return Ok(p);
    }
    let mut candidates = Vec::new();
    if let Some(e) = exe_dir {
        candidates.push(e.join("model"));
        candidates.push(e.join("xinference").join("model"));
    }
    if let Some(v) = fallback_venv {
        candidates.push(venv_site_packages(v).join("xinference").join("model"));
    }
    if let Some(c) = cwd {
        candidates.push(c.join("xinference").join("model"));
    }
    if let Some(e) = exe_dir {
        candidates.push(e.join("../..").join("xinference").join("model"));
        candidates.push(e.join("../../..").join("xinference").join("model"));
    }
    for cand in candidates {
        // The upstream catalog loader reads individual specs from `<type>/models/`.
        let llm_specs = cand.join(ModelType::Llm.dir_name()).join("models");
        if fs::read_dir(llm_specs).is_ok_and(|mut entries| {
            entries.any(|entry| {
                entry.is_ok_and(|entry| {
                    let path = entry.path();
                    path.extension()
                        .is_some_and(|ext| ext.eq_ignore_ascii_case("json"))
                        && path.is_file()
                })
            })
        }) {
            return Ok(fs::canonicalize(&cand).unwrap_or(cand));
        }
    }
    anyhow::bail!(
        "Cannot locate built-in `xinference/model` catalog; activate your Xinference Python venv or pass --model-dir"
    )
}

/// Locate the zero-dependency `xf_adapter` Python package parent directory.
pub fn resolve_adapter_dir(
    explicit: Option<PathBuf>,
    exe_dir: Option<&Path>,
    cwd: Option<&Path>,
) -> anyhow::Result<PathBuf> {
    resolve_adapter_dir_with(
        explicit,
        std::env::var_os("XF_ADAPTER_PYTHON_DIR")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from),
        exe_dir,
        cwd,
    )
}

fn resolve_adapter_dir_with(
    explicit: Option<PathBuf>,
    env_override: Option<PathBuf>,
    exe_dir: Option<&Path>,
    cwd: Option<&Path>,
) -> anyhow::Result<PathBuf> {
    if let Some(p) = explicit.filter(|p| !p.as_os_str().is_empty()) {
        return Ok(p);
    }
    if let Some(p) = env_override {
        return Ok(p);
    }
    let mut candidates = Vec::new();
    if let Some(e) = exe_dir {
        candidates.push(e.join("python"));
    }
    if let Some(c) = cwd {
        candidates.push(c.join("xf-control").join("python"));
        candidates.push(c.join("python"));
    }
    if let Some(e) = exe_dir {
        candidates.push(e.join("..").join("python"));
        candidates.push(e.join("../..").join("python"));
    }
    for cand in candidates {
        if cand.join("xf_adapter").join("__main__.py").is_file() {
            return Ok(fs::canonicalize(&cand).unwrap_or(cand));
        }
    }
    anyhow::bail!("Cannot locate xf_adapter; run from the source checkout or pass --adapter-dir")
}

/// Locate built Next.js Web UI static export (`index.html`), or `None` if absent.
pub fn resolve_frontend_dist(
    explicit: Option<PathBuf>,
    fallback_venv: Option<&Path>,
    exe_dir: Option<&Path>,
    cwd: Option<&Path>,
) -> Option<PathBuf> {
    if let Some(p) = explicit.filter(|p| !p.as_os_str().is_empty()) {
        return Some(p);
    }
    let mut candidates = Vec::new();
    if let Some(e) = exe_dir {
        candidates.push(e.join("web-dist"));
        candidates.push(e.join("ui").join("web").join("dist"));
    }
    if let Some(v) = fallback_venv {
        candidates.push(
            venv_site_packages(v)
                .join("xinference")
                .join("ui")
                .join("web")
                .join("dist"),
        );
    }
    if let Some(c) = cwd {
        candidates.push(c.join("xinference").join("ui").join("web").join("dist"));
    }
    if let Some(e) = exe_dir {
        candidates.push(
            e.join("../../..")
                .join("xinference")
                .join("ui")
                .join("web")
                .join("dist"),
        );
    }
    candidates
        .into_iter()
        .find(|p| p.join("index.html").is_file())
        .map(|p| fs::canonicalize(&p).unwrap_or(p))
}

pub(crate) fn is_valid_venv(venv_root: &Path) -> bool {
    if !venv_root.join("pyvenv.cfg").is_file() {
        return false;
    }
    venv_root.join("Scripts").join("python.exe").is_file()
}

fn venv_has_xinference(venv_root: &Path) -> bool {
    venv_site_packages(venv_root)
        .join("xinference")
        .join("__init__.py")
        .is_file()
}

pub(crate) fn venv_site_packages(venv_root: &Path) -> PathBuf {
    venv_root.join("Lib").join("site-packages")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    fn make_mock_venv(root: &Path, abi: &str, with_xinference: bool) {
        fs::create_dir_all(root.join("Scripts")).unwrap();
        fs::write(root.join("Scripts").join("python.exe"), b"").unwrap();
        fs::write(root.join("pyvenv.cfg"), format!("version_info = {abi}.5\n")).unwrap();
        let sp = root.join("Lib").join("site-packages");
        fs::create_dir_all(&sp).unwrap();
        if with_xinference {
            let xf_pkg = sp.join("xinference");
            let models = xf_pkg.join("model").join("llm").join("models");
            fs::create_dir_all(&models).unwrap();
            fs::write(xf_pkg.join("__init__.py"), b"").unwrap();
            fs::write(models.join("example.json"), b"[]").unwrap();
            let dist = xf_pkg.join("ui").join("web").join("dist");
            fs::create_dir_all(&dist).unwrap();
            fs::write(dist.join("index.html"), b"<html></html>").unwrap();
        }
    }

    #[test]
    fn managed_bases_accept_43_but_reject_mixed_installations() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("py312");
        make_mock_venv(&path, "3.12", true);
        let site = venv_site_packages(&path);
        let metadata = site.join("xinference-4.3.0.dist-info");
        fs::create_dir_all(&metadata).unwrap();
        fs::write(metadata.join("METADATA"), "Version: 4.3.0\n").unwrap();
        assert_eq!(managed_bases(dir.path(), "4.3.0"), vec![path.clone()]);
        fs::create_dir_all(site.join("xinference-4.2.0.dist-info")).unwrap();
        assert!(managed_bases(dir.path(), "4.3.0").is_empty());
    }

    #[test]
    fn managed_bases_require_matching_abi_and_contract() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("py312");
        make_mock_venv(&path, "3.12", true);
        let metadata = venv_site_packages(&path).join("xinference-4.2.0.dist-info");
        fs::create_dir_all(&metadata).unwrap();
        fs::write(metadata.join("METADATA"), "Version: 4.2.0\n").unwrap();
        assert_eq!(managed_bases(dir.path(), "4.2.0"), vec![path.clone()]);
        assert!(managed_bases(dir.path(), "4.2.1").is_empty());
        fs::rename(&path, dir.path().join("py311")).unwrap();
        assert!(managed_bases(dir.path(), "4.2.0").is_empty());
    }

    #[test]
    fn resolves_relative_fallback_and_configured_abi_paths_before_child_chdir() {
        let directory = tempfile::tempdir_in(".").unwrap();
        let venv = PathBuf::from(directory.path().file_name().unwrap()).join("venv");
        make_mock_venv(&venv, "3.12", true);
        let site_packages = venv_site_packages(&venv);
        let mut config = AbiBaseConfig::from_env(PathBuf::new());
        config.abi_site_packages.clear();
        enrich_abi_config_from_venv(&mut config, Some(&venv));
        let expected = std::path::absolute(&site_packages).unwrap();
        assert_eq!(config.base_paths_for_abi("3.12"), Some([expected.clone()].as_slice()));

        let config = config.with_abi_base("3.12", vec![site_packages]);
        let resolved = ResolvedVenv::resolve(&venv, &config, true).unwrap();
        assert!(resolved.python_executable.is_absolute());
        assert_eq!(resolved.abi_base_paths, [expected]);
    }

    #[test]
    fn parse_env_bool_matches_upstream() {
        assert!(parse_env_bool_from(None, "X", true).unwrap());
        assert!(!parse_env_bool_from(Some("0"), "X", true).unwrap());
        assert!(!parse_env_bool_from(Some("False"), "X", true).unwrap());
        assert!(parse_env_bool_from(Some("ON"), "X", false).unwrap());
        assert!(parse_env_bool_from(Some("maybe"), "X", true).is_err());
    }

    #[test]
    fn active_virtual_env_discovers_abi_catalog_and_frontend() {
        let dir = tempfile::tempdir().unwrap();
        let venv = dir.path().join("my-venv");
        make_mock_venv(&venv, "3.12", true);

        let found_venv = discover_fallback_venv_with(None, Some(venv.clone()), None, None).unwrap();
        assert_eq!(found_venv, venv);

        let mut abi_cfg = AbiBaseConfig {
            virtualenv_root: None,
            xinference_cache_dir: None,
            writable_cache_dir: None,
            adapter_python_dir: dir.path().to_path_buf(),
            abi_site_packages: BTreeMap::new(),
            extra_path_entries: Vec::new(),
            model_runtime_paths: None,
        };
        enrich_abi_config_from_venv(&mut abi_cfg, Some(&found_venv));
        assert_eq!(
            abi_cfg.base_paths_for_abi("3.12").unwrap(),
            &[venv.join("Lib").join("site-packages")]
        );

        let model_dir = resolve_model_dir(None, Some(&found_venv), None, Some(dir.path())).unwrap();
        assert_eq!(
            model_dir,
            fs::canonicalize(venv_site_packages(&venv).join("xinference/model")).unwrap()
        );

        let dist = resolve_frontend_dist(None, Some(&found_venv), None, Some(dir.path())).unwrap();
        assert_eq!(
            dist,
            fs::canonicalize(venv_site_packages(&venv).join("xinference/ui/web/dist")).unwrap()
        );
    }

    #[test]
    fn discovers_release_bundle_from_outside_its_directory() {
        let dir = tempfile::tempdir().unwrap();
        let bundle = dir.path().join("bundle");
        let models = bundle.join("model/llm/models");
        let adapter = bundle.join("python/xf_adapter");
        let web = bundle.join("web-dist");
        for path in [&models, &adapter, &web] {
            fs::create_dir_all(path).unwrap();
        }
        fs::write(models.join("example.json"), b"[]").unwrap();
        fs::write(adapter.join("__main__.py"), b"").unwrap();
        fs::write(web.join("index.html"), b"<html></html>").unwrap();

        let exe_dir = Some(bundle.as_path());
        let cwd = Some(dir.path());
        assert_eq!(
            resolve_model_dir(None, None, exe_dir, cwd).unwrap(),
            fs::canonicalize(bundle.join("model")).unwrap()
        );
        assert_eq!(
            resolve_frontend_dist(None, None, exe_dir, cwd).unwrap(),
            fs::canonicalize(web).unwrap()
        );
        assert_eq!(
            resolve_adapter_dir_with(None, None, exe_dir, cwd).unwrap(),
            fs::canonicalize(bundle.join("python")).unwrap()
        );
    }

    #[test]
    fn explicit_cli_and_env_override_auto_discovery() {
        let dir = tempfile::tempdir().unwrap();
        let venv = dir.path().join("my-venv");
        make_mock_venv(&venv, "3.12", true);
        let explicit_venv = dir.path().join("explicit-venv");
        let explicit_abi = dir.path().join("custom-abi");
        let explicit_model = dir.path().join("custom-model");
        let explicit_adapter = dir.path().join("custom-adapter");
        let explicit_dist = dir.path().join("custom-dist");

        assert_eq!(
            discover_fallback_venv_with(
                Some(explicit_venv.clone()),
                Some(venv.clone()),
                None,
                None
            ),
            Some(explicit_venv)
        );
        let mut abi_cfg = AbiBaseConfig {
            virtualenv_root: None,
            xinference_cache_dir: None,
            writable_cache_dir: None,
            adapter_python_dir: explicit_adapter.clone(),
            abi_site_packages: BTreeMap::from([("3.12".to_string(), vec![explicit_abi.clone()])]),
            extra_path_entries: Vec::new(),
            model_runtime_paths: None,
        };
        enrich_abi_config_from_venv(&mut abi_cfg, Some(&venv));
        assert_eq!(abi_cfg.base_paths_for_abi("3.12").unwrap(), &[explicit_abi]);
        assert_eq!(
            resolve_model_dir(Some(explicit_model.clone()), Some(&venv), None, None).unwrap(),
            explicit_model
        );
        assert_eq!(
            resolve_adapter_dir_with(Some(explicit_adapter.clone()), None, None, None).unwrap(),
            explicit_adapter
        );
        assert_eq!(
            resolve_frontend_dist(Some(explicit_dist.clone()), Some(&venv), None, None),
            Some(explicit_dist)
        );
    }

    #[test]
    fn missing_resources_do_not_fall_back_to_the_build_machine() {
        let dir = tempfile::tempdir().unwrap();
        let cwd = Some(dir.path());
        assert!(resolve_model_dir(None, None, None, cwd).is_err());
        assert!(resolve_adapter_dir_with(None, None, None, cwd).is_err());
    }

    #[test]
    fn resolve_xinference_home_uses_explicit_or_home_dot_xinference() {
        let explicit = PathBuf::from("custom-home");
        assert_eq!(
            resolve_xinference_home(Some(explicit.clone())).unwrap(),
            explicit
        );
        let resolved = resolve_xinference_home(None).unwrap();
        assert_eq!(
            resolved.file_name().and_then(|s| s.to_str()),
            Some(".xinference")
        );
    }
}
