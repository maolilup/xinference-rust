use std::cmp::Ordering;
use std::path::Path;

use serde_json::{json, Value};

/// Exact `v4.2.0` baseline `VLLM_SUPPORTED_MODELS` (`xinference/model/llm/vllm/core.py#L378`).
pub const DEFAULT_VLLM_SUPPORTED_MODELS: &[&str] = &[
    "LlamaForCausalLM",
    "MistralForCausalLM",
    "Spark2_5ForCausalLM",
];

/// Exact `v4.2.0` baseline `VLLM_SUPPORTED_CHAT_MODELS` (`xinference/model/llm/vllm/core.py#L383`).
pub const DEFAULT_VLLM_SUPPORTED_CHAT_MODELS: &[&str] = &[
    "LlamaForCausalLM",
    "BaichuanForCausalLM",
    "InternLM2ForCausalLM",
    "QWenLMHeadModel",
    "MistralForCausalLM",
    "MixtralForCausalLM",
    "ChatGLMForConditionalGeneration",
    "GlmForCausalLM",
    "ChatGLMModel",
    "Qwen3_5MoeForCausalLM",
    "Spark2_5ForCausalLM",
];

// The exposed lists are only the chat/generate branches of _update_vllm_supported_lists.
const VENV_VLLM_VERSION: &str = "0.21.0";

const CHAT_ADDITIONS: &[([u32; 3], &[&str])] = &[
    ([0, 3, 0], &["Qwen2ForCausalLM"]),
    ([0, 3, 2], &["GemmaForCausalLM"]),
    ([0, 3, 3], &["OrionForCausalLM"]),
    ([0, 4, 0], &["Qwen2MoeForCausalLM", "CohereForCausalLM"]),
    ([0, 5, 1], &["DeepseekV2ForCausalLM", "DeepseekV3ForCausalLM", "Qwen3ForCausalLM"]),
    ([0, 6, 2], &["MiniCPM3ForCausalLM"]),
    ([0, 7, 0], &["InternLM3ForCausalLM"]),
    ([0, 8, 0], &["Gemma3ForCausalLM"]),
    ([0, 8, 4], &["Glm4ForCausalLM"]),
    ([0, 9, 1], &["MiniCPMForCausalLM"]),
    ([0, 9, 2], &["Ernie4_5ForCausalLM", "Qwen3MoeForCausalLM"]),
    ([0, 10, 0], &["Glm4MoeForCausalLM"]),
    ([0, 10, 2], &["SeedOssForCausalLM", "Qwen3NextForCausalLM"]),
    ([0, 11, 0], &["DeepseekV32ForCausalLM"]),
    ([0, 11, 2], &["MiniMaxM2ForCausalLM"]),
    ([0, 15, 0], &["Glm4MoeLiteForCausalLM"]),
    ([0, 16, 0], &["GlmMoeDsaForCausalLM"]),
    ([0, 20, 1], &["DeepseekV4ForCausalLM"]),
    ([0, 21, 0], &["HunYuanDenseV1ForCausalLM", "HYV3ForCausalLM"]),
    ([0, 28, 0], &["BailingMoeV3ForCausalLM"]),
];

/// Read distribution metadata without importing the GPU runtime.
pub fn installed_vllm_version(site_packages: &Path) -> Option<String> {
    let mut entries: Vec<_> = std::fs::read_dir(site_packages).ok()?.flatten().collect();
    entries.sort_by_key(|entry| entry.file_name());
    entries.into_iter().find_map(|entry| {
        let name = entry.file_name().into_string().ok()?;
        if !name.starts_with("vllm-") || !name.ends_with(".dist-info") {
            return None;
        }
        let metadata = std::fs::read_to_string(entry.path().join("METADATA")).ok()?;
        metadata.lines()
            .find_map(|line| line.strip_prefix("Version: ").map(|v| v.trim().to_owned()))
    })
}

fn compare_release(raw: &str, threshold: [u32; 3]) -> Ordering {
    let mut release = raw.trim().trim_start_matches(['v', 'V']);
    if let Some((epoch_str, after_epoch)) = release.split_once('!') {
        if !epoch_str.is_empty() && epoch_str.bytes().all(|b| b.is_ascii_digit()) {
            release = after_epoch;
        }
    }
    let (release, has_local_version) = release
        .split_once('+')
        .map_or((release, false), |(public, _)| (public, true));
    let mut remaining = release;
    let mut segments: Vec<u32> = Vec::with_capacity(4);
    loop {
        let len = remaining.bytes().take_while(u8::is_ascii_digit).count();
        if len == 0 {
            break;
        }
        let Ok(value) = remaining[..len].parse::<u32>() else {
            return Ordering::Less;
        };
        segments.push(value);
        remaining = &remaining[len..];
        if remaining.as_bytes().first() == Some(&b'.')
            && remaining.as_bytes().get(1).is_some_and(u8::is_ascii_digit)
        {
            remaining = &remaining[1..];
            continue;
        }
        break;
    }
    let max_len = segments.len().max(threshold.len());
    for i in 0..max_len {
        let lhs = segments.get(i).copied().unwrap_or(0);
        let rhs = threshold.get(i).copied().unwrap_or(0);
        match lhs.cmp(&rhs) {
            Ordering::Equal => continue,
            non_eq => return non_eq,
        }
    }
    let suffix = remaining.trim_start_matches(['.', '-', '_']).to_ascii_lowercase();
    if suffix.is_empty() {
        if has_local_version { Ordering::Greater } else { Ordering::Equal }
    } else if suffix.starts_with("post") || (suffix.starts_with('r') && !suffix.starts_with("rc")) {
        Ordering::Greater
    } else {
        Ordering::Less
    }
}

pub fn vllm_supported_response(virtualenv_enabled: bool, installed_version: Option<&str>) -> Value {
    let version = if virtualenv_enabled { VENV_VLLM_VERSION } else { installed_version.unwrap_or("0.0.0") };
    let mut chat = DEFAULT_VLLM_SUPPORTED_CHAT_MODELS.to_vec();
    for (release, models) in CHAT_ADDITIONS {
        if compare_release(version, *release).is_ge() {
            chat.extend_from_slice(models);
        }
        if *release == [0, 10, 0] && compare_release(version, *release).is_gt() {
            chat.push("GptOssForCausalLM");
        }
    }
    let mut generate = DEFAULT_VLLM_SUPPORTED_MODELS.to_vec();
    if compare_release(version, [0, 3, 0]).is_ge() {
        generate.push("Qwen2ForCausalLM");
    }
    if compare_release(version, [0, 6, 3]).is_ge() {
        generate.push("MllamaForConditionalGeneration");
    }
    json!({
        "chat": chat,
        "generate": generate,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn compare_release_and_installed_version_handle_four_segment_and_pep440_versions() {
        assert_eq!(compare_release("0.10.0.1", [0, 10, 0]), Ordering::Greater);
        assert_eq!(compare_release("v0.10.0.1", [0, 10, 0]), Ordering::Greater);
        assert_eq!(compare_release("0.10.0rc1", [0, 10, 0]), Ordering::Less);
        assert_eq!(compare_release("0.10.0.post1", [0, 10, 0]), Ordering::Greater);
        assert_eq!(compare_release("0.10.0+cu124", [0, 10, 0]), Ordering::Greater);
        assert_eq!(compare_release("1!0.10.0", [0, 10, 0]), Ordering::Equal);

        let dir = tempdir().unwrap();
        let dist = dir.path().join("vllm-0.10.0.1.dist-info");
        std::fs::create_dir_all(&dist).unwrap();
        std::fs::write(dist.join("METADATA"), "Metadata-Version: 2.1\nName: vllm\nVersion: 0.10.0.1\n").unwrap();
        let ver = installed_vllm_version(dir.path()).unwrap();
        assert_eq!(ver, "0.10.0.1");

        let supported = vllm_supported_response(false, Some(&ver));
        let chat = supported["chat"].as_array().unwrap();
        assert!(chat.iter().any(|v| v == "Glm4MoeForCausalLM"));
        assert!(chat.iter().any(|v| v == "GptOssForCausalLM"));
    }
}
