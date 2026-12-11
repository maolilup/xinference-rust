use std::collections::HashMap;

use serde_json::{json, Value};

use crate::builtin_catalog::CatalogEntry;
use crate::model_type::ModelType;
use crate::multimodal_engines::append_multimodal_engines;
use crate::version_builder::extract_quantizations;

pub(crate) fn resolve_engines(
    mt: ModelType,
    matching: &[&CatalogEntry],
) -> HashMap<String, Vec<Value>> {
    let mut engines: HashMap<String, Vec<Value>> = HashMap::new();
    for entry in matching {
        if matches!(
            mt,
            ModelType::Image | ModelType::Audio | ModelType::Video | ModelType::World
        ) {
            append_multimodal_engines(mt, entry, &mut engines);
            continue;
        }
        if mt == ModelType::Flexible {
            continue;
        }
        if let Some(specs) = entry.raw.get("model_specs").and_then(Value::as_array) {
            for spec in specs {
                let format = spec
                    .get("model_format")
                    .and_then(Value::as_str)
                    .unwrap_or("pytorch");
                let size = spec.get("model_size_in_billions").cloned();
                let quants = extract_quantizations(spec);
                for eng in infer_engines_for_format(mt, format) {
                    engines.entry((*eng).to_string()).or_default().push(json!({
                        "model_name": entry.model_name,
                        "model_format": format,
                        "model_size_in_billions": size,
                        "quantizations": quants,
                    }));
                }
            }
        } else {
            let eng = entry
                .raw
                .get("engine")
                .and_then(Value::as_str)
                .unwrap_or("default")
                .to_string();
            let format = entry
                .raw
                .get("model_format")
                .and_then(Value::as_str)
                .unwrap_or("pytorch");
            engines.entry(eng).or_default().push(json!({
                "model_name": entry.model_name,
                "model_format": format,
            }));
        }
    }
    engines
}

fn infer_engines_for_format(mt: ModelType, format: &str) -> &'static [&'static str] {
    match mt {
        ModelType::Llm => match format {
            "ggufv2" | "ggmlv3" => &["llama.cpp"],
            "mlx" => &["MLX"],
            "awq" | "gptq" | "fp4" | "fp8" => &["vLLM", "SGLang", "Transformers"],
            _ => &["Transformers", "vLLM", "SGLang"],
        },
        ModelType::Embedding => match format {
            "ggufv2" => &["llama.cpp"],
            _ => &["sentence_transformers", "flag", "vLLM"],
        },
        ModelType::Rerank => &["sentence_transformers", "flag", "vLLM"],
        _ => &[],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(model_type: ModelType, model_name: &str, raw: Value) -> CatalogEntry {
        CatalogEntry {
            model_type,
            model_name: model_name.into(),
            is_builtin: true,
            raw,
        }
    }

    #[test]
    fn flat_image_engines_follow_the_upstream_family_and_format() {
        for (name, family, engine, format) in [
            ("flux-3-image-klein", "flux3", "diffusers", "diffusers"),
            ("MOSS-Image-SFT", "moss_image", "diffusers", "diffusers"),
            (
                "SenseNova-U1.5-8B-MoT",
                "sensenova_u1",
                "transformers",
                "pytorch",
            ),
            ("iris-3b", "iris", "transformers", "pytorch"),
            (
                "Ming-Image-0.1-Design",
                "ming_image",
                "diffusers",
                "pytorch",
            ),
            ("MinerU2.5", "docanalyze", "transformers", "pytorch"),
        ] {
            let image = entry(ModelType::Image, name, json!({"model_family": family}));
            let engines = resolve_engines(ModelType::Image, &[&image]);
            assert!(!engines.contains_key("default"), "{name}: {engines:?}");
            assert_eq!(engines[engine][0]["model_format"], format, "{name}");
        }
    }

    #[test]
    fn ocr_candidates_preserve_variant_formats_and_quantizations() {
        let ocr = entry(
            ModelType::Image,
            "TeleOCR",
            json!({
                "model_family": "ocr", "model_ability": ["ocr"],
                "model_specs": [
                    {"model_format": "pytorch"},
                    {"model_format": "ggufv2", "model_src": {
                        "huggingface": {"quantizations": ["Q4_K_M", "Q8_0"]}
                    }},
                ],
            }),
        );
        let engines = resolve_engines(ModelType::Image, &[&ocr]);
        assert_eq!(engines["transformers"][0]["model_format"], "pytorch");
        assert_eq!(engines["llama.cpp"][0]["model_format"], "ggufv2");
        assert_eq!(engines["llama.cpp"][0]["quantization"], "Q4_K_M");
        assert_eq!(engines["llama.cpp"][1]["quantization"], "Q8_0");
        assert!(!engines.contains_key("diffusers"));
    }

    #[test]
    fn audio_registry_resolves_declared_engines_and_installable_alternatives() {
        let audio = entry(
            ModelType::Audio,
            "Qwen3-ASR-0.6B",
            json!({
                "model_family": "qwen3_asr", "engine": "transformers", "model_format": "pytorch",
                "virtualenv": {"packages": ["vllm; #engine# == 'vllm'"]},
            }),
        );
        let engines = resolve_engines(ModelType::Audio, &[&audio]);
        assert_eq!(engines["transformers"][0]["model_format"], "pytorch");
        assert_eq!(engines["vLLM"][0]["model_format"], "pytorch");

        let legacy = entry(
            ModelType::Audio,
            "ChatTTS",
            json!({"model_family": "ChatTTS"}),
        );
        assert!(resolve_engines(ModelType::Audio, &[&legacy]).is_empty());
    }

    #[test]
    fn native_video_engines_do_not_follow_the_weight_format() {
        let video = entry(
            ModelType::Video,
            "MiniMax-H3",
            json!({
                "model_family": "MiniMax-H3", "model_format": "diffusers",
                "model_specs": [{"engine": "vLLM"}, {"engine": "SGLang"}],
            }),
        );
        let engines = resolve_engines(ModelType::Video, &[&video]);
        assert_eq!(engines.len(), 2);
        assert_eq!(engines["vLLM"][0]["model_format"], "diffusers");
        assert_eq!(engines["SGLang"][0]["model_format"], "diffusers");
    }

    #[test]
    fn world_specs_inherit_the_pytorch_format_and_engine() {
        let world = entry(
            ModelType::World,
            "LingBot-World-V2-14B-Causal-Fast",
            json!({
                "model_family": "LingBot-World-V2", "model_format": "pytorch",
                "model_specs": [{"inference_task": "i2v-A14B"}],
            }),
        );
        let engines = resolve_engines(ModelType::World, &[&world]);
        assert_eq!(engines.len(), 1);
        assert_eq!(engines["PyTorch"][0]["model_format"], "pytorch");
    }
}
