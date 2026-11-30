use std::fs;

use anyhow::Context;
use tempfile::TempDir;

include!(concat!(env!("OUT_DIR"), "/embedded_adapter.rs"));

pub(crate) fn extract() -> anyhow::Result<TempDir> {
    let dir = tempfile::Builder::new()
        .prefix("xf-adapter-")
        .tempdir()
        .context("Cannot create a temporary directory for the Python adapter")?;
    let package = dir.path().join("xf_adapter");
    fs::create_dir(&package)?;
    for (name, bytes) in FILES {
        fs::write(package.join(name), bytes)?;
    }
    Ok(dir)
}
