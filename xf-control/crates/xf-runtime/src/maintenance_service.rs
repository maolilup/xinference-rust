use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use serde_json::{json, Value};
use thiserror::Error;
use xf_store::DownloadTaskRecord;

mod cache_index;
use cache_index::{
    cache_row, cache_version_directory, dir_size_bytes, inspect_ready_cache, DownloadIndex,
};

const MAX_RUNTIME_LOG_BYTES: usize = 256 * 1024;

#[derive(Debug, Error)]
pub enum MaintenanceError {
    #[error("bad request: {0}")]
    BadRequest(String),
    #[error("forbidden: {0}")]
    Forbidden(String),
    #[error("not found: {0}")]
    NotFound(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// Service facade separating **read-only shared reuse directories** from **writable
/// instance-owned maintenance directories** (virtualenvs, model weight cache, runtime logs).
/// Destructive operations (`remove_*`) are strictly confined to writable roots and reject
/// attempts to mutate read-only production assets with `Forbidden`.
#[derive(Debug, Clone)]
pub struct MaintenanceService {
    writable_venv_root: PathBuf,
    readonly_venv_root: Option<PathBuf>,
    writable_cache_root: PathBuf,
    readonly_cache_root: Option<PathBuf>,
    xinference_home: PathBuf,
    bind_addr: String,
}

impl MaintenanceService {
    pub fn new(
        writable_venv_root: PathBuf,
        readonly_venv_root: Option<PathBuf>,
        writable_cache_root: PathBuf,
        readonly_cache_root: Option<PathBuf>,
        xinference_home: PathBuf,
        bind_addr: String,
    ) -> Self {
        let readonly_venv_root = readonly_venv_root.filter(|p| !same_path(p, &writable_venv_root));
        let readonly_cache_root =
            readonly_cache_root.filter(|p| !same_path(p, &writable_cache_root));
        Self {
            writable_venv_root,
            readonly_venv_root,
            writable_cache_root,
            readonly_cache_root,
            xinference_home,
            bind_addr,
        }
    }

    pub fn writable_venv_root(&self) -> &Path {
        &self.writable_venv_root
    }

    pub fn writable_cache_root(&self) -> &Path {
        &self.writable_cache_root
    }

    pub fn list_virtual_envs(
        &self,
        model_name_filter: Option<&str>,
        model_engine_filter: Option<&str>,
    ) -> Vec<Value> {
        let mut items = Vec::new();
        let mut seen = HashSet::new();
        self.scan_venv_root(
            &self.writable_venv_root,
            false,
            model_name_filter,
            model_engine_filter,
            &mut seen,
            &mut items,
        );
        if let Some(ref ro) = self.readonly_venv_root {
            self.scan_venv_root(
                ro,
                true,
                model_name_filter,
                model_engine_filter,
                &mut seen,
                &mut items,
            );
        }
        items.sort_by(|a, b| {
            a.get("model_name")
                .and_then(|v| v.as_str())
                .cmp(&b.get("model_name").and_then(|v| v.as_str()))
        });
        items
    }

    pub fn list_virtual_env_packages(
        &self,
        model_name: &str,
        model_engine: &str,
        python_version: &str,
    ) -> Result<Vec<Value>, MaintenanceError> {
        validate_segment(model_name)?;
        validate_segment(model_engine)?;
        validate_segment(python_version)?;

        let rel = Path::new(model_name).join(model_engine).join(python_version);
        let writable_dir = self.writable_venv_root.join(&rel);
        let venv_dir = if writable_dir.is_dir()
            && crate::venv_provisioner::is_selectable_venv(&writable_dir)
        {
            writable_dir
        } else if let Some(ro_dir) = self
            .readonly_venv_root
            .as_ref()
            .map(|r| r.join(&rel))
            .filter(|p| p.is_dir() && crate::venv_provisioner::is_selectable_venv(p))
        {
            ro_dir
        } else {
            return Err(MaintenanceError::NotFound(format!(
                "Virtualenv not found: {model_name}/{model_engine}/{python_version}"
            )));
        };

        let mut packages = read_installed_dist_info_packages(&venv_dir.join("Lib").join("site-packages"));
        packages.sort_by(|a, b| a.0.to_ascii_lowercase().cmp(&b.0.to_ascii_lowercase()));
        Ok(packages
            .into_iter()
            .map(|(name, version, size_bytes)| {
                json!({ "name": name, "version": version, "size_bytes": size_bytes })
            })
            .collect())
    }

    /// Delete ONLY an instance-owned writable virtualenv; rejects deleting read-only shared venvs.
    pub fn remove_virtual_env(
        &self,
        model_name: &str,
        model_engine: Option<&str>,
        python_version: Option<&str>,
    ) -> Result<bool, MaintenanceError> {
        validate_segment(model_name)?;
        if let Some(eng) = model_engine {
            validate_segment(eng)?;
        }
        if let Some(pv) = python_version {
            validate_segment(pv)?;
        }

        let rel = build_venv_rel(model_name, model_engine, python_version);
        let writable_target = self.writable_venv_root.join(&rel);
        if writable_target.exists() {
            ensure_contained(&self.writable_venv_root, &writable_target)?;
            fs::remove_dir_all(&writable_target)?;
            return Ok(true);
        }
        if let Some(ref ro) = self.readonly_venv_root {
            if ro.join(&rel).exists() {
                return Err(MaintenanceError::Forbidden(format!(
                    "Virtualenv `{}` belongs to read-only shared directory and cannot be deleted",
                    rel.display()
                )));
            }
        }
        Ok(false)
    }

    pub fn list_cached_models(&self, model_name_filter: Option<&str>) -> Vec<Value> {
        self.list_cached_models_with_downloads(model_name_filter, &[])
    }

    pub fn list_cached_models_with_downloads(
        &self,
        model_name_filter: Option<&str>,
        downloads: &[DownloadTaskRecord],
    ) -> Vec<Value> {
        let mut items = Vec::new();
        let mut seen = HashSet::new();
        let downloads = DownloadIndex::new(downloads);
        self.scan_cache_root(
            &self.writable_cache_root,
            false,
            model_name_filter,
            Some(&downloads),
            &mut seen,
            &mut items,
        );
        if let Some(ref ro) = self.readonly_cache_root {
            self.scan_cache_root(ro, true, model_name_filter, None, &mut seen, &mut items);
        }
        items.sort_by(|a, b| {
            a.get("model_name")
                .and_then(|v| v.as_str())
                .cmp(&b.get("model_name").and_then(|v| v.as_str()))
        });
        items
    }

    /// Finds complete copies of the requested cache directories in either root.
    /// Catalog callers only need readiness and can skip calculating inventory sizes.
    pub fn ready_cache_paths(
        &self,
        directories: &HashSet<String>,
        downloads: Option<&[DownloadTaskRecord]>,
    ) -> HashMap<String, Vec<PathBuf>> {
        let mut ready: HashMap<String, Vec<PathBuf>> = HashMap::new();
        if directories.is_empty() {
            return ready;
        }
        let downloads = downloads.map(DownloadIndex::new);
        let roots = downloads
            .iter()
            .map(|index| (&self.writable_cache_root, Some(index)))
            .chain(self.readonly_cache_root.iter().map(|root| (root, None)));
        for (root, tasks) in roots {
            let Ok(entries) = fs::read_dir(root) else {
                continue;
            };
            for entry in entries.flatten() {
                let name = entry.file_name();
                let Some(name) = name.to_str().filter(|name| directories.contains(*name)) else {
                    continue;
                };
                let path = entry.path();
                let task = tasks.and_then(|index| index.get(name));
                if path.is_dir() && inspect_ready_cache(&path, name, task, false).is_some() {
                    ready.entry(name.to_owned()).or_default().push(path);
                }
            }
        }
        ready
    }

    pub fn list_model_files(&self, model_version: &str) -> Result<Vec<String>, MaintenanceError> {
        validate_segment(model_version)?;
        let mut paths = Vec::new();
        let w = model_version_path(&self.writable_cache_root, model_version);
        if w.exists() {
            paths.push(w.to_string_lossy().into_owned());
        } else if let Some(ro) = self
            .readonly_cache_root
            .as_ref()
            .map(|r| model_version_path(r, model_version))
            .filter(|p| p.exists())
        {
            paths.push(ro.to_string_lossy().into_owned());
        }
        Ok(paths)
    }

    /// Delete ONLY an instance-owned writable cache directory; rejects deleting read-only cache.
    pub fn remove_cached_model(&self, model_version: &str) -> Result<bool, MaintenanceError> {
        validate_segment(model_version)?;
        let writable_target = model_version_path(&self.writable_cache_root, model_version);
        if writable_target.exists() {
            ensure_contained(&self.writable_cache_root, &writable_target)?;
            fs::remove_dir_all(&writable_target)?;
            return Ok(true);
        }
        if let Some(ref ro) = self.readonly_cache_root {
            if model_version_path(ro, model_version).exists() {
                return Err(MaintenanceError::Forbidden(format!(
                    "Cached model `{model_version}` belongs to read-only shared cache and cannot be deleted"
                )));
            }
        }
        Ok(false)
    }

    pub fn read_runtime_logs(&self, cursor: &str) -> Value {
        let log_path = resolve_runtime_log_path(&self.xinference_home);
        read_bounded_log_tail(&log_path, cursor)
    }

    fn scan_venv_root(
        &self,
        root: &Path,
        read_only: bool,
        model_name_filter: Option<&str>,
        model_engine_filter: Option<&str>,
        seen: &mut HashSet<(String, String, String)>,
        items: &mut Vec<Value>,
    ) {
        let Ok(models) = fs::read_dir(root) else {
            return;
        };
        for m_entry in models.flatten() {
            let m_path = m_entry.path();
            if !m_path.is_dir() {
                continue;
            }
            let model_name = m_entry.file_name().to_string_lossy().into_owned();
            if model_name_filter.map(|f| f != model_name).unwrap_or(false) {
                continue;
            }
            let Ok(engines) = fs::read_dir(&m_path) else {
                continue;
            };
            for e_entry in engines.flatten() {
                let e_path = e_entry.path();
                if !e_path.is_dir() {
                    continue;
                }
                let model_engine = e_entry.file_name().to_string_lossy().into_owned();
                if model_engine_filter
                    .map(|f| !f.eq_ignore_ascii_case(&model_engine))
                    .unwrap_or(false)
                {
                    continue;
                }
                let Ok(py_vers) = fs::read_dir(&e_path) else {
                    continue;
                };
                for pv_entry in py_vers.flatten() {
                    let pv_path = pv_entry.path();
                    if !pv_path.is_dir() || !crate::venv_provisioner::is_selectable_venv(&pv_path) {
                        continue;
                    }
                    let python_version = pv_entry.file_name().to_string_lossy().into_owned();
                    let key = (model_name.clone(), model_engine.clone(), python_version.clone());
                    if !seen.insert(key) {
                        continue;
                    }
                    let real_path = fs::canonicalize(&pv_path).unwrap_or_else(|_| pv_path.clone());
                    let plan = crate::venv_provisioner::plan_summary(&pv_path);
                    items.push(json!({
                        "model_name": model_name,
                        "model_engine": model_engine,
                        "path": pv_path.to_string_lossy(),
                        "real_path": real_path.to_string_lossy(),
                        "python_version": python_version,
                        "actor_ip_address": self.bind_addr,
                        "size_bytes": dir_size_bytes(&pv_path),
                        "dependency_plan": plan.map(|(kind, _)| kind),
                        "linked_package_bytes": plan.map(|(_, bytes)| bytes),
                        "read_only": read_only,
                    }));
                }
            }
        }
    }

    fn scan_cache_root(
        &self,
        root: &Path,
        read_only: bool,
        model_name_filter: Option<&str>,
        downloads: Option<&DownloadIndex<'_>>,
        seen: &mut HashSet<String>,
        items: &mut Vec<Value>,
    ) {
        let Ok(entries) = fs::read_dir(root) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let name = entry.file_name().to_string_lossy().into_owned();
            if !path.is_dir() || name.starts_with('.') {
                continue;
            }
            if seen.contains(&name) {
                continue;
            }
            let task = downloads.and_then(|index| index.get(&name));
            let Some(row) = cache_row(&path, &name, read_only, &self.bind_addr, task) else {
                continue;
            };
            if model_name_filter.is_some_and(|filter| {
                !row["model_name"].as_str().is_some_and(|name| name.replace('.', "_").eq_ignore_ascii_case(&filter.replace('.', "_")))
            }) {
                continue;
            }
            seen.insert(name);
            items.push(row);
        }
    }
}

fn model_version_path(root: &Path, version: &str) -> PathBuf {
    let path = root.join(cache_version_directory(version));
    if path.exists() {
        return path;
    }
    root.join(version)
}

fn validate_segment(s: &str) -> Result<(), MaintenanceError> {
    if s.trim().is_empty()
        || s.contains("..")
        || s.contains('/')
        || s.contains('\\')
        || s.contains(':')
    {
        return Err(MaintenanceError::BadRequest(format!(
            "Unsafe path segment: `{s}`"
        )));
    }
    Ok(())
}

fn build_venv_rel(
    model_name: &str,
    model_engine: Option<&str>,
    python_version: Option<&str>,
) -> PathBuf {
    let mut p = PathBuf::from(model_name);
    if let Some(eng) = model_engine {
        p.push(eng);
        if let Some(pv) = python_version {
            p.push(pv);
        }
    }
    p
}

fn same_path(a: &Path, b: &Path) -> bool {
    match (fs::canonicalize(a), fs::canonicalize(b)) {
        (Ok(ca), Ok(cb)) => ca == cb,
        _ => a == b,
    }
}

fn ensure_contained(root: &Path, target: &Path) -> Result<(), MaintenanceError> {
    let canon_root = fs::canonicalize(root)?;
    let canon_target = fs::canonicalize(target)?;
    if !canon_target.starts_with(&canon_root) || canon_target == canon_root {
        return Err(MaintenanceError::Forbidden(
            "Target path escapes writable root".to_string(),
        ));
    }
    Ok(())
}

fn resolve_runtime_log_path(xinference_home: &Path) -> PathBuf {
    if let Ok(dir) = std::env::var("XINFERENCE_LOG_DIR") {
        if !dir.trim().is_empty() {
            return PathBuf::from(dir).join("runtime.log");
        }
    }
    xinference_home.join("logs").join("runtime.log")
}

fn read_bounded_log_tail(path: &Path, cursor: &str) -> Value {
    let Ok(mut file) = fs::File::open(path) else {
        return json!({ "text": "", "cursor": "", "has_more": false, "reset": false });
    };
    let Ok(meta) = file.metadata() else {
        return json!({ "text": "", "cursor": "", "has_more": false, "reset": false });
    };
    let total_len = meta.len();
    let parsed_offset = cursor
        .split(':')
        .last()
        .and_then(|s| s.parse::<u64>().ok())
        .filter(|_| !cursor.is_empty());

    let (start, reset) = match parsed_offset {
        Some(off) if off <= total_len => (off, false),
        Some(_) => (total_len.saturating_sub(MAX_RUNTIME_LOG_BYTES as u64), true),
        None => (
            total_len.saturating_sub(MAX_RUNTIME_LOG_BYTES as u64),
            !cursor.is_empty(),
        ),
    };
    let aligned = if start == 0 {
        true
    } else {
        let mut previous = [0];
        file.seek(SeekFrom::Start(start - 1)).is_ok()
            && file.read_exact(&mut previous).is_ok()
            && previous[0] == b'\n'
    };
    if file.seek(SeekFrom::Start(start)).is_err() {
        return json!({ "text": "", "cursor": "", "has_more": false, "reset": true });
    }
    let mut buf = vec![0u8; MAX_RUNTIME_LOG_BYTES];
    let n = file.read(&mut buf).unwrap_or(0);
    buf.truncate(n);
    // Serve whole lines only. A caller-controlled byte cursor must not bypass
    // credential filtering by starting in the middle of a setup message.
    let line_start = if aligned {
        0
    } else {
        buf.iter().position(|&b| b == b'\n').map_or(n, |pos| pos + 1)
    };
    let line_end = buf[line_start..]
        .iter()
        .rposition(|&b| b == b'\n')
        .map_or(line_start, |pos| line_start + pos + 1);
    let consumed = if line_end == 0 && n == MAX_RUNTIME_LOG_BYTES {
        n
    } else {
        line_end
    };
    let text: String = String::from_utf8_lossy(&buf[line_start..line_end])
        .split_inclusive('\n')
        .filter(|line| {
            !line.contains("Initial setup required. Use setup_token=")
                && !(line.contains("Initial administrator setup")
                    && line.contains("Setup token:"))
        })
        .collect();
    let next_offset = start + consumed as u64;
    json!({
        "text": text,
        "cursor": format!("0:0:{next_offset}"),
        "has_more": next_offset < total_len && n == MAX_RUNTIME_LOG_BYTES,
        "reset": reset,
    })
}

fn read_installed_dist_info_packages(site_packages: &Path) -> Vec<(String, String, u64)> {
    let mut out = Vec::new();
    let Ok(entries) = fs::read_dir(site_packages) else {
        return out;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        let fname = entry.file_name().to_string_lossy().into_owned();
        if !p.is_dir() || !fname.ends_with(".dist-info") {
            continue;
        }
        let Ok(content) = fs::read_to_string(p.join("METADATA")) else {
            continue;
        };
        let (mut name, mut version) = (None, None);
        for line in content.lines() {
            if line.is_empty() {
                break;
            }
            if let Some(v) = line.strip_prefix("Name:") {
                name = Some(v.trim().to_string());
            } else if let Some(v) = line.strip_prefix("Version:") {
                version = Some(v.trim().to_string());
            }
            if name.is_some() && version.is_some() {
                break;
            }
        }
        if let (Some(n), Some(v)) = (name, version) {
            out.push((n, v, dir_size_bytes(&p)));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn cache_lists_completed_gguf_weights_with_version_metadata() {
        let dir = tempdir().unwrap();
        let cache = dir.path().join("cache");
        let complete = cache.join("Hy-MT2-1_8B-ggufv2-1_8b-Q4_K_M");
        let partial = cache.join("Hy-MT2-1_8B-ggufv2-1_8b-Q5_K_M");
        fs::create_dir_all(&complete).unwrap();
        fs::create_dir_all(&partial).unwrap();
        fs::write(complete.join("model.gguf"), b"weights").unwrap();
        fs::write(partial.join("model.gguf.part"), b"partial").unwrap();
        let svc = MaintenanceService::new(
            dir.path().join("venv"), None, cache, None, dir.path().to_path_buf(), "local".into(),
        );
        let rows = svc.list_cached_models(None);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0]["model_format"], "ggufv2");
        assert_eq!(rows[0]["model_size_in_billions"], "1_8");
        assert_eq!(rows[0]["quantization"], "Q4_K_M");
        assert_eq!(rows[0]["size_bytes"], 7);
    }

    #[test]
    fn runtime_log_tail_hides_setup_credentials_at_any_cursor() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("runtime.log");
        let log = concat!(
            "service ready\n",
            "Initial setup required. Use setup_token=fixture-rust at POST /v1/admin/setup\n",
            "Initial administrator setup reopened. Setup token: fixture-python\n",
            "listener started\n",
        );
        fs::write(&path, log).unwrap();
        assert_eq!(
            read_bounded_log_tail(&path, "")["text"],
            "service ready\nlistener started\n"
        );
        for offset in 0..log.len() {
            let result = read_bounded_log_tail(&path, &format!("0:0:{offset}"));
            let text = result["text"].as_str().unwrap();
            assert!(!text.contains("fixture"), "cursor {offset}: {text}");
            assert_eq!(result["cursor"], format!("0:0:{}", log.len()));
        }
    }

    #[test]
    fn readonly_production_assets_cannot_be_deleted_while_writable_assets_can() {
        let tmp = tempdir().unwrap();
        let ro_venv = tmp.path().join("ro_v4");
        let w_venv = tmp.path().join("w_v4");
        let ro_cache = tmp.path().join("ro_cache");
        let w_cache = tmp.path().join("w_cache");

        fs::create_dir_all(ro_venv.join("prod-m").join("default").join("3.12.5")).unwrap();
        fs::write(ro_venv.join("prod-m").join("default").join("3.12.5").join("pyvenv.cfg"), "version = 3.12.5\n").unwrap();
        fs::create_dir_all(w_venv.join("test-m").join("default").join("3.12.5")).unwrap();
        fs::write(w_venv.join("test-m").join("default").join("3.12.5").join("pyvenv.cfg"), "version = 3.12.5\n").unwrap();
        fs::create_dir_all(ro_cache.join("prod-weights")).unwrap();
        fs::create_dir_all(w_cache.join("test-weights")).unwrap();

        let svc = MaintenanceService::new(
            w_venv.clone(),
            Some(ro_venv.clone()),
            w_cache.clone(),
            Some(ro_cache.clone()),
            tmp.path().to_path_buf(),
            "127.0.0.1:19997".into(),
        );

        // Read-only shared assets MUST be protected with Forbidden!
        assert!(matches!(
            svc.remove_virtual_env("prod-m", None, None),
            Err(MaintenanceError::Forbidden(_))
        ));
        assert!(ro_venv.join("prod-m").exists());
        assert!(matches!(
            svc.remove_cached_model("prod-weights"),
            Err(MaintenanceError::Forbidden(_))
        ));
        assert!(ro_cache.join("prod-weights").exists());

        // Instance-owned writable assets CAN be deleted cleanly!
        assert_eq!(svc.remove_virtual_env("test-m", None, None).unwrap(), true);
        assert!(!w_venv.join("test-m").exists());
        assert_eq!(svc.remove_cached_model("test-weights").unwrap(), true);
        assert!(!w_cache.join("test-weights").exists());
    }

    #[test]
    fn list_virtualenvs_hides_installing_and_unready_repaired_venvs() {
        let tmp = tempdir().unwrap();
        let w_venv = tmp.path().join("w_v4");
        let installing = w_venv.join("m-install").join("default").join("3.12.5");
        let repairing = w_venv.join("m-repair").join("default").join("3.12.5+xf-deps1");
        fs::create_dir_all(&installing).unwrap();
        fs::write(installing.join("pyvenv.cfg"), "version = 3.12.5\n").unwrap();
        fs::write(installing.with_file_name(".3.12.5.xf-installing"), b"").unwrap();
        fs::create_dir_all(&repairing).unwrap();
        fs::write(repairing.join("pyvenv.cfg"), "version = 3.12.5\n").unwrap();

        let svc = MaintenanceService::new(
            w_venv,
            None,
            tmp.path().join("cache"),
            None,
            tmp.path().to_path_buf(),
            "127.0.0.1:19997".into(),
        );
        assert!(svc.list_virtual_envs(None, None).is_empty());

        fs::remove_file(installing.with_file_name(".3.12.5.xf-installing")).unwrap();
        fs::write(repairing.join(".xf-dependencies-ready"), b"").unwrap();
        fs::write(installing.join(".xf-dependency-plan.json"),
            br#"{"reused":true,"linked_package_bytes":140000,"pins":{"private":"hidden"}}"#).unwrap();
        let published = svc.list_virtual_envs(None, None);
        assert_eq!(published[0]["dependency_plan"], "reused");
        assert_eq!(published[0]["linked_package_bytes"], 140000);
        assert!(published[0].get("pins").is_none());
        assert!(published[1]["dependency_plan"].is_null());
        let mut names: Vec<String> = svc
            .list_virtual_envs(None, None)
            .into_iter()
            .filter_map(|row| row["model_name"].as_str().map(String::from))
            .collect();
        names.sort();
        assert_eq!(names, vec!["m-install", "m-repair"]);
    }

    #[test]
    fn list_virtual_env_packages_skips_installing_writable_venv_and_uses_ready_readonly() {
        let tmp = tempdir().unwrap();
        let w_venv = tmp.path().join("w_v4");
        let ro_venv = tmp.path().join("ro_v4");
        let w_target = w_venv.join("demo").join("default").join("3.12.5");
        let ro_target = ro_venv.join("demo").join("default").join("3.12.5");
        fs::create_dir_all(w_target.join("Lib/site-packages/bad_pkg-0.1.dist-info")).unwrap();
        fs::write(w_target.join("pyvenv.cfg"), "version = 3.12.5\n").unwrap();
        fs::write(w_target.with_file_name(".3.12.5.xf-installing"), b"").unwrap();
        fs::write(
            w_target.join("Lib/site-packages/bad_pkg-0.1.dist-info/METADATA"),
            "Name: bad-pkg\nVersion: 0.1\n",
        )
        .unwrap();

        fs::create_dir_all(ro_target.join("Lib/site-packages/good_pkg-1.0.dist-info")).unwrap();
        fs::write(ro_target.join("pyvenv.cfg"), "version = 3.12.5\n").unwrap();
        fs::write(
            ro_target.join("Lib/site-packages/good_pkg-1.0.dist-info/METADATA"),
            "Name: good-pkg\nVersion: 1.0\n",
        )
        .unwrap();

        let svc = MaintenanceService::new(
            w_venv,
            Some(ro_venv),
            tmp.path().join("cache"),
            None,
            tmp.path().to_path_buf(),
            "127.0.0.1:19997".into(),
        );
        let pkgs = svc
            .list_virtual_env_packages("demo", "default", "3.12.5")
            .unwrap();
        assert_eq!(pkgs.len(), 1);
        assert_eq!(pkgs[0]["name"], "good-pkg");
    }
}
