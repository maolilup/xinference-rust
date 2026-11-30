use std::env;
use std::fs;
use std::path::PathBuf;

fn main() -> std::io::Result<()> {
    let source = "../../python/xf_adapter";
    println!("cargo:rerun-if-changed={source}");
    let mut entries = Vec::new();
    for entry in fs::read_dir(source)? {
        let entry = entry?;
        if entry.file_type()?.is_file() && entry.path().extension().is_some_and(|ext| ext == "py") {
            entries.push(
                entry
                    .file_name()
                    .into_string()
                    .expect("UTF-8 Python filename"),
            );
        }
    }
    entries.sort_unstable();
    assert!(entries.iter().any(|name| name == "__main__.py"));
    assert!(entries.iter().any(|name| name == "__init__.py"));
    let mut module = String::from("static FILES: &[(&str, &[u8])] = &[\n");
    for name in entries {
        let path = format!("/{source}/{name}");
        module.push_str(&format!(
            "    ({name:?}, include_bytes!(concat!(env!(\"CARGO_MANIFEST_DIR\"), {path:?}))),\n"
        ));
    }
    module.push_str("];\n");
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo OUT_DIR"));
    fs::write(out.join("embedded_adapter.rs"), module)
}
