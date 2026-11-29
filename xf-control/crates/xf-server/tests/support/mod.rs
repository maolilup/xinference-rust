use std::path::{Path, PathBuf};

pub fn catalog_dir() -> &'static Path {
    let checkout = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../../xinference/model"));
    if checkout.join("llm/models").is_dir() {
        checkout
    } else {
        Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../xinference-v4.2.0/xinference/model"
        ))
    }
}

pub fn v420_venv() -> PathBuf {
    let venv = match std::env::var_os("XF_V420_PYTHON").filter(|p| !p.is_empty()) {
        Some(python) => Path::new(&python)
            .parent()
            .and_then(Path::parent)
            .expect("XF_V420_PYTHON must point to a virtualenv's Scripts/python.exe")
            .to_path_buf(),
        None => Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../audit/.v420-venv"),
    };
    venv.canonicalize()
        .expect("Set XF_V420_PYTHON to a Xinference v4.2.0 virtualenv's Scripts/python.exe")
}
