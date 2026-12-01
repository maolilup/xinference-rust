use std::io::Cursor;

use anyhow::Context;
use tempfile::TempDir;
use zip::ZipArchive;

const WEB_DIST: &[u8] = include_bytes!("../assets/web-dist.zip");

pub(crate) fn extract() -> anyhow::Result<TempDir> {
    let dir = tempfile::Builder::new()
        .prefix("xf-web-")
        .tempdir()
        .context("Cannot create a temporary directory for the bundled Web UI")?;
    ZipArchive::new(Cursor::new(WEB_DIST))?
        .extract(dir.path())
        .context("Cannot extract the bundled Web UI")?;
    anyhow::ensure!(dir.path().join("index.html").is_file(), "Bundled Web UI has no index.html");
    Ok(dir)
}

#[cfg(test)]
mod tests {
    #[test]
    fn bundled_web_ui_has_root_and_static_assets() {
        let dir = super::extract().unwrap();
        let root = dir.path().to_path_buf();
        assert!(root.join("index.html").is_file());
        assert!(root.join("setup.html").is_file());
        assert!(root.join("_next/static/chunks").is_dir());
        drop(dir);
        assert!(!root.exists());
    }
}
