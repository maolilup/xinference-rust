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
    let python = ["XF_V430_PYTHON", "XF_V420_PYTHON"]
        .into_iter()
        .find_map(|key| std::env::var_os(key).filter(|p| !p.is_empty()));
    let venv = match python {
        Some(python) => Path::new(&python)
            .parent()
            .and_then(Path::parent)
            .expect("Python override must point to a virtualenv's Scripts/python.exe")
            .to_path_buf(),
        None => Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../audit/.v420-venv"),
    };
    venv.canonicalize()
        .expect("Set XF_V430_PYTHON to a Xinference 4.3.0 virtualenv's Scripts/python.exe")
}
