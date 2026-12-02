use std::fs;
use std::path::{Path, PathBuf};

use thiserror::Error;
use xf_config::AbiBaseConfig;

#[derive(Debug, Error)]
pub enum VenvResolveError {
    #[error("venv root does not exist: {0}")]
    MissingVenvRoot(PathBuf),
    #[error("python executable not found inside venv: {0}")]
    MissingPythonExecutable(PathBuf),
    #[error("pyvenv.cfg not found in venv: {0}")]
    MissingPyvenvCfg(PathBuf),
    #[error("unable to parse Python ABI version_info from {0}")]
    UnknownAbi(PathBuf),
    #[error("no configured v4.2.0 read-only ABI base site-packages for Python {abi}")]
    MissingAbiBase { abi: String },
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// Parsed read-only metadata for a target Python virtualenv (zero writes to the venv).
#[derive(Debug, Clone)]
pub struct ResolvedVenv {
    pub venv_root: PathBuf,
    pub python_executable: PathBuf,
    pub python_version: String,
    pub python_abi: String,
    pub base_home: Option<PathBuf>,
    pub include_system_site_packages: bool,
    pub abi_base_paths: Vec<PathBuf>,
}

impl ResolvedVenv {
    /// Inspect an existing venv directory strictly read-only and resolve its ABI base paths.
    pub fn resolve(
        venv_root: &Path,
        abi_config: &AbiBaseConfig,
        require_abi_base: bool,
    ) -> Result<Self, VenvResolveError> {
        let venv_root = std::path::absolute(venv_root)?;
        if !venv_root.is_dir() {
            return Err(VenvResolveError::MissingVenvRoot(venv_root));
        }
        let python_executable = venv_root.join("Scripts").join("python.exe");
        if !python_executable.is_file() {
            return Err(VenvResolveError::MissingPythonExecutable(python_executable));
        }
        let cfg_path = venv_root.join("pyvenv.cfg");
        if !cfg_path.is_file() {
            return Err(VenvResolveError::MissingPyvenvCfg(cfg_path));
        }

        let content = fs::read_to_string(&cfg_path)?;
        let mut version_info = None;
        let mut home = None;
        let mut include_system = false;

        for line in content.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            if let Some((k, v)) = trimmed.split_once('=') {
                let key = k.trim().to_ascii_lowercase();
                let val = v.trim();
                match key.as_str() {
                    "version_info" | "version" => {
                        if version_info.is_none() {
                            version_info = Some(val.to_string());
                        }
                    }
                    "home" => {
                        home = Some(PathBuf::from(val));
                    }
                    "include-system-site-packages" => {
                        include_system = val.eq_ignore_ascii_case("true");
                    }
                    _ => {}
                }
            }
        }

        let python_version = version_info
            .clone()
            .ok_or_else(|| VenvResolveError::UnknownAbi(cfg_path.clone()))?;
        let python_abi = parse_major_minor(&python_version)
            .ok_or_else(|| VenvResolveError::UnknownAbi(cfg_path.clone()))?;

        let abi_base_paths = match abi_config.base_paths_for_abi(&python_abi) {
            Some(paths) => paths.iter().map(std::path::absolute).collect::<Result<_, _>>()?,
            None if require_abi_base => {
                return Err(VenvResolveError::MissingAbiBase { abi: python_abi });
            }
            None => Vec::new(),
        };

        Ok(Self {
            venv_root,
            python_executable,
            python_version,
            python_abi,
            base_home: home,
            include_system_site_packages: include_system,
            abi_base_paths,
        })
    }
}

fn parse_major_minor(version_str: &str) -> Option<String> {
    let mut parts = version_str.split('.');
    let major: u32 = parts.next()?.trim().parse().ok()?;
    let minor_raw = parts.next()?.trim();
    let minor_digits: String = minor_raw
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect();
    let minor: u32 = minor_digits.parse().ok()?;
    Some(format!("{major}.{minor}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_cpython_version_info_to_abi() {
        assert_eq!(parse_major_minor("3.12.5"), Some("3.12".to_string()));
        assert_eq!(parse_major_minor("3.11.9.final.0"), Some("3.11".to_string()));
        assert_eq!(parse_major_minor("invalid"), None);
    }
}
