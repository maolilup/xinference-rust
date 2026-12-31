use serde_json::Value;
use sha2::{Digest, Sha256};

use super::invalid;
use crate::auto_register_llm::format_size_in_billions;
use crate::RegistryError;

pub fn is_single_file_gguf(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    lower.ends_with(".gguf")
        && !path.contains('/')
        && !lower.contains("mmproj")
        && !lower.contains("-of-")
        && super::reference::file_segment(path)
}

pub(super) fn gguf_quantization(path: &str) -> Result<&str, RegistryError> {
    path.rsplit_once('.')
        .filter(|(_, extension)| extension.eq_ignore_ascii_case("gguf"))
        .and_then(|(name, _)| name.rsplit_once(['-', '.']))
        .map(|(_, quant)| quant)
        .filter(|q| {
            (q.to_ascii_uppercase().starts_with(['Q', 'F'])
                || q.starts_with("IQ")
                || q.starts_with("BF"))
                && q.bytes().any(|c| c.is_ascii_digit())
                && q.len() <= 32
                && q.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_')
        })
        .ok_or_else(|| invalid("Could not identify the GGUF quantization from its file name"))
}

pub(super) fn format_parameter_count(params: u64) -> String {
    let rounded = format_size_in_billions(params as f64 / 1e9);
    if rounded == "0" {
        format!("0_{params:09}").trim_end_matches('0').to_owned()
    } else {
        rounded
    }
}

pub(super) fn number(config: &Value, key: &str) -> Option<u64> {
    config[key]
        .as_u64()
        .filter(|n| *n > 0 && *n <= i64::MAX as u64)
}

pub(super) fn name_for(repo_id: &str, revision: &str, file: Option<&str>) -> String {
    let identity = format!("{repo_id}\0{revision}\0{}", file.unwrap_or_default());
    let digest = format!("{:x}", Sha256::digest(identity));
    let mut slug = repo_id
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|part| !part.is_empty())
        .collect::<Vec<_>>()
        .join("-");
    slug.truncate(slug.len().min(70));
    format!("hf-{}-{}", slug.trim_end_matches('-'), &digest[..10])
}
