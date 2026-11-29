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
    let release = raw.trim().trim_start_matches(['v', 'V']);
    let (release, has_local_version) = release
        .split_once('+')
        .map_or((release, false), |(public, _)| (public, true));
    let mut remaining = release;
    let mut version = [0; 3];
    for (index, component) in version.iter_mut().enumerate() {
        let len = remaining.bytes().take_while(u8::is_ascii_digit).count();
        if len == 0 {
            break;
        }
        let Ok(value) = remaining[..len].parse() else {
            return Ordering::Less;
        };
        *component = value;
        remaining = &remaining[len..];
        if index < 2 && remaining.as_bytes().get(1).is_some_and(u8::is_ascii_digit) {
            if let Some(rest) = remaining.strip_prefix('.') {
                remaining = rest;
                continue;
            }
        }
        break;
    }
    version.cmp(&threshold).then_with(|| {
        let suffix = remaining.trim_start_matches(['.', '-', '_']).to_ascii_lowercase();
        if suffix.is_empty() {
            if has_local_version { Ordering::Greater } else { Ordering::Equal }
        } else if suffix.starts_with("post") || suffix.starts_with('r') && !suffix.starts_with("rc") {
            Ordering::Greater
        } else {
            Ordering::Less
        }
    })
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
