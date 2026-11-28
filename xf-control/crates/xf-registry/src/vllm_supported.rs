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

pub fn default_vllm_supported_response() -> Value {
    json!({
        "chat": DEFAULT_VLLM_SUPPORTED_CHAT_MODELS,
        "generate": DEFAULT_VLLM_SUPPORTED_MODELS,
    })
}
