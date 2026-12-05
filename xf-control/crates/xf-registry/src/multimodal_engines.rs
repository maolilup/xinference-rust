use std::collections::HashMap;

use serde_json::{json, Value};

use crate::builtin_catalog::CatalogEntry;
use crate::model_type::ModelType;
use crate::version_builder::declared_quantizations;

const IMAGE_ENGINES: &[&str] = &["diffusers", "transformers", "vLLM", "SGLang"];
const OCR_ENGINES: &[&str] = &[
    "transformers",
    "vllm",
    "llama.cpp",
    "sglang",
    "mlx",
    "deepdoc",
];
const AUDIO_ENGINES: &[&str] = &[
    "transformers",
    "SGLang-Omni",
    "PyTorch",
    "vLLM",
    "MLX",
    "diffusers",
];
const VIDEO_ENGINES: &[&str] = &["diffusers", "MLX", "vLLM", "SGLang"];

pub(crate) fn append_multimodal_engines(
    ty: ModelType,
    entry: &CatalogEntry,
    engines: &mut HashMap<String, Vec<Value>>,
) {
    let raw = &entry.raw;
    let specs = raw["model_specs"]
        .as_array()
        .filter(|specs| !specs.is_empty())
        .map_or(std::slice::from_ref(raw), Vec::as_slice);

    for spec in specs {
        let field = |name| {
            spec.get(name)
                .filter(|value| !value.is_null())
                .or_else(|| raw.get(name))
        };
        let family = field("model_family")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let format = field("model_format").and_then(Value::as_str);
        let explicit = [spec, raw].into_iter().find_map(|record| {
            record["engine"]
                .as_str()
                .or_else(|| record["model_engine"].as_str())
        });
        let is_ocr = ty == ModelType::Image
            && (family == "ocr"
                || field("model_ability")
                    .and_then(Value::as_array)
                    .is_some_and(|abilities| abilities.iter().any(|ability| ability == "ocr")));
        let options = match ty {
            ModelType::Image if is_ocr => {
                let declared = canonical_engine(explicit, OCR_ENGINES);
                let engines = if explicit.is_some() {
                    declared.as_slice()
                } else {
                    ocr_engines(&entry.model_name, format)
                };
                engines.iter().map(|&engine| (engine, format)).collect()
            }
            ModelType::Image => image_engines(&entry.model_name, family, explicit),
            ModelType::Audio => audio_engines(family, explicit, format, |engine| {
                has_engine_marker(spec, engine) || has_engine_marker(raw, engine)
            }),
            ModelType::Video => canonical_engine(explicit.or(Some("diffusers")), VIDEO_ENGINES)
                .into_iter()
                .map(|engine| {
                    (
                        engine,
                        format.or(Some(if engine == "MLX" { "mlx" } else { "diffusers" })),
                    )
                })
                .collect(),
            ModelType::World => vec![("PyTorch", format.or(Some("pytorch")))],
            _ => unreachable!("multimodal engine resolver received {ty}"),
        };
        let mut quantizations = declared_quantizations(spec);
        if quantizations.is_empty() {
            quantizations = declared_quantizations(raw);
        }
        for (engine, format) in options {
            let mut candidate = json!({"model_name": entry.model_name, "model_format": format});
            if !quantizations.is_empty() {
                candidate["quantizations"] = json!(quantizations);
            }
            for key in [
                "model_size_in_billions",
                "default_model_config",
                "runtime_precisions",
                "default_runtime_precision",
            ] {
                if let Some(value) = field(key) {
                    candidate[key] = value.clone();
                }
            }
            let candidates = engines.entry(engine.to_string()).or_default();
            if is_ocr || ty == ModelType::Audio {
                for quantization in quantizations
                    .iter()
                    .map(Some)
                    .chain(quantizations.is_empty().then_some(None))
                {
                    let mut variant = candidate.clone();
                    variant["quantization"] = json!(quantization);
                    push_unique(candidates, variant);
                }
            } else {
                push_unique(candidates, candidate);
            }
        }
    }
}

fn push_unique(candidates: &mut Vec<Value>, candidate: Value) {
    if !candidates.contains(&candidate) {
        candidates.push(candidate);
    }
}

fn canonical_engine(engine: Option<&str>, allowed: &'static [&str]) -> Option<&'static str> {
    let engine = engine?;
    allowed
        .iter()
        .copied()
        .find(|name| name.eq_ignore_ascii_case(engine.trim()))
}

// Match the registered image classes in v4.2.0 image/engine.py and the two
// native diffusion compatibility lists. Format describes the backend's asset.
fn image_engines(
    name: &str,
    family: &str,
    explicit: Option<&str>,
) -> Vec<(&'static str, Option<&'static str>)> {
    let primary = match family {
        "sensenova_u1" | "iris" | "docanalyze" => ("transformers", "pytorch"),
        "ming_image" | "hidream_o1" => ("diffusers", "pytorch"),
        _ => ("diffusers", "diffusers"),
    };
    if let Some(engine) = canonical_engine(explicit, IMAGE_ENGINES) {
        let format = if engine == primary.0 {
            primary.1
        } else if engine == "transformers" {
            "pytorch"
        } else {
            "diffusers"
        };
        return vec![(engine, Some(format))];
    }
    let mut engines = vec![(primary.0, Some(primary.1))];
    if matches!(
        name,
        "Qwen-Image"
            | "Qwen-Image-2512"
            | "Z-Image"
            | "Z-Image-Turbo"
            | "FLUX.1-dev"
            | "sd3.5-medium"
            | "MinerU2.5"
    ) {
        engines.push((
            "vLLM",
            Some(if family == "docanalyze" {
                "pytorch"
            } else {
                "diffusers"
            }),
        ));
    }
    if matches!(
        name,
        "GLM-Image"
            | "Krea-2-Raw"
            | "Krea-2-Turbo"
            | "Qwen-Image"
            | "Qwen-Image-2512"
            | "Z-Image"
            | "Z-Image-Turbo"
            | "FLUX.1-dev"
    ) {
        engines.push(("SGLang", Some("diffusers")));
    }
    engines
}

// OCR has its own v4.2.0 registry. Match classes by name and distinguish the
// PyTorch, MLX and GGUF variants before creating discovery rows.
fn ocr_engines(name: &str, format: Option<&str>) -> &'static [&'static str] {
    match (name, format) {
        ("DeepDoc", _) => &["deepdoc"],
        ("DeepSeek-OCR", Some("mlx")) => &["mlx"],
        ("MiniCPM-OCR-1.0" | "TeleOCR", Some("ggufv2")) => &["llama.cpp"],
        ("MiniCPM-OCR-1.0" | "OvisOCR3", Some("pytorch")) => &["transformers", "vllm", "sglang"],
        (
            "DeepSeek-OCR" | "HunyuanOCR" | "NaviDC-OCR" | "OvisOCR2" | "TeleOCR",
            Some("pytorch") | None,
        ) => &["transformers", "vllm"],
        ("GOT-OCR2_0" | "Unlimited-OCR" | "PaddleOCR-VL", _) => &["transformers"],
        ("jina-ocr-v1" | "Unlimited-OCR-2" | "xiaomi-ocr-0", Some("pytorch")) => &["transformers"],
        (name, _)
            if name.starts_with("PaddleOCR-VL-")
                || name.eq_ignore_ascii_case("dots.ocr")
                || name.eq_ignore_ascii_case("monkeyocr") =>
        {
            &["transformers"]
        }
        _ => &[],
    }
}

fn audio_engines<'a>(
    family: &str,
    explicit: Option<&str>,
    format: Option<&'a str>,
    marker: impl Fn(&str) -> bool,
) -> Vec<(&'static str, Option<&'a str>)> {
    let fallback = match family {
        "audio8_tts" | "qwen3_asr" => Some("transformers"),
        "ace_step_1_5" | "yue2" => Some("PyTorch"),
        _ => None,
    };
    let format = format.or(Some("pytorch"));
    let mut engines: Vec<_> = canonical_engine(explicit.or(fallback), AUDIO_ENGINES)
        .into_iter()
        .map(|engine| (engine, format))
        .collect();
    let alternate = match family {
        "audio8_tts" => Some("SGLang-Omni"),
        "qwen3_asr" | "qwen3_tts" if format == Some("pytorch") => Some("vLLM"),
        _ => None,
    };
    if let Some(engine) = alternate.filter(|engine| marker(engine)) {
        let candidate = (engine, format);
        if !engines.contains(&candidate) {
            engines.push(candidate);
        }
    }
    engines
}

fn has_engine_marker(record: &Value, engine: &str) -> bool {
    record["virtualenv"]["packages"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .any(|package| {
            ["#engine#", "#model_engine#"].iter().any(|marker| {
                package.split(marker).skip(1).any(|tail| {
                    let Some(value) = tail.trim_start().strip_prefix("==").map(str::trim_start)
                    else {
                        return false;
                    };
                    let Some(quote @ ('\'' | '"')) = value.chars().next() else {
                        return false;
                    };
                    value[1..]
                        .split_once(quote)
                        .is_some_and(|(name, _)| name.eq_ignore_ascii_case(engine))
                })
            })
        })
}
