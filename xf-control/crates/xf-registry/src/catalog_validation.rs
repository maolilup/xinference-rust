use serde_json::Value;

use crate::model_type::ModelType;
use crate::registry_facade::RegistryError;

const LLM_ABILITIES: &[&str] = &[
    "embed", "generate", "chat", "tools", "vision", "audio", "omni", "reasoning", "hybrid",
];
const LLM_FORMATS: &[&str] = &["pytorch", "gptq", "awq", "fp4", "fp8", "bnb", "ggufv2", "mlx"];
const RETRIEVAL_FORMATS: &[&str] = &["pytorch", "ggufv2"];

type ValidationResult = Result<(), &'static str>;

pub fn validate_catalog_model_name(name: &str) -> Result<&str, RegistryError> {
    if name.is_empty()
        || name.len() > 512
        || name != name.trim()
        || name.bytes().any(|b| b < 32 || b == 127)
    {
        return Err(RegistryError::InvalidSpec(
            "Invalid catalog model name".into(),
        ));
    }
    Ok(name)
}

pub(crate) fn record_name(row: &Value) -> Option<&str> {
    match row.get("model_name") {
        None | Some(Value::Null) => row.get("model_family").and_then(Value::as_str),
        Some(Value::String(name)) if name.is_empty() => {
            row.get("model_family").and_then(Value::as_str)
        }
        Some(value) => value.as_str(),
    }
}

pub(crate) fn validate_catalog_records(
    model_type: ModelType,
    records: &[Value],
) -> Result<(), RegistryError> {
    for (index, record) in records.iter().enumerate() {
        validate_record(model_type, record).map_err(|field| {
            RegistryError::UpstreamFetch(format!(
                "Invalid {} catalog entry {}: {field}",
                model_type.dir_name(),
                index + 1
            ))
        })?;
    }
    Ok(())
}

fn validate_record(model_type: ModelType, record: &Value) -> ValidationResult {
    let name = record_name(record).ok_or("model_name or model_family is required")?;
    validate_catalog_model_name(name).map_err(|_| "invalid model name")?;

    if let Some(virtualenv) = record.get("virtualenv").filter(|value| !value.is_null()) {
        string_list(virtualenv.get("packages"))
            .ok_or("virtualenv.packages must be a string array")?;
    }
    if let Some(cache_config) = record.get("cache_config").filter(|value| !value.is_null()) {
        if !cache_config.is_object() {
            return Err("cache_config must be an object");
        }
    }

    match model_type {
        ModelType::Llm | ModelType::Embedding | ModelType::Rerank => {
            validate_text_record(model_type, record)
        }
        ModelType::Flexible => {
            nonempty_string(record.get("model_name")).ok_or("model_name is required")?;
            nonempty_string(record.get("launcher")).ok_or("launcher is required")?;
            if let Some(version) = record.get("version") {
                if !matches!(version.as_u64(), Some(1 | 2)) {
                    return Err("invalid version");
                }
            }
            Ok(())
        }
        ModelType::Image | ModelType::Audio | ModelType::Video | ModelType::World => {
            validate_multimodal_record(model_type, record)
        }
    }
}

fn validate_text_record(model_type: ModelType, record: &Value) -> ValidationResult {
    nonempty_string(record.get("model_name")).ok_or("model_name is required")?;
    let specs = nonempty_array(record.get("model_specs"))
        .ok_or("model_specs must be a nonempty array")?;
    // The Hub wraps sources in model_src. Existing Rust catalogs can hold flattened specs.
    let grouped = specs.iter().any(|spec| spec.get("model_src").is_some());
    validate_version(record.get("version"), 2, grouped)?;

    let formats = match model_type {
        ModelType::Llm => {
            string_list(record.get("model_lang")).ok_or("model_lang must be a string array")?;
            let abilities = string_list(record.get("model_ability"))
                .ok_or("model_ability must be a string array")?;
            if abilities.is_empty()
                || abilities
                    .iter()
                    .filter_map(Value::as_str)
                    .any(|ability| !LLM_ABILITIES.contains(&ability))
            {
                return Err("invalid LLM model_ability");
            }
            LLM_FORMATS
        }
        ModelType::Embedding | ModelType::Rerank => {
            string_list(record.get("language")).ok_or("language must be a string array")?;
            if model_type == ModelType::Embedding {
                positive_integer(record.get("dimensions"))
                    .ok_or("dimensions must be a positive integer")?;
                positive_integer(record.get("max_tokens"))
                    .ok_or("max_tokens must be a positive integer")?;
            }
            RETRIEVAL_FORMATS
        }
        _ => unreachable!("text catalog model type"),
    };

    for spec in specs {
        match spec.get("model_src") {
            Some(sources) => {
                for source in source_variants(sources)? {
                    nonempty_array(source.get("quantizations"))
                        .filter(|values| {
                            values.iter().all(|value| nonempty_string(Some(value)).is_some())
                        })
                        .ok_or("model_src.quantizations must be a nonempty string array")?;
                    validate_text_spec(model_type, formats, spec, Some(source))?;
                }
            }
            None => validate_text_spec(model_type, formats, spec, None)?,
        }
    }
    Ok(())
}

fn validate_text_spec(
    model_type: ModelType,
    formats: &[&str],
    spec: &Value,
    source: Option<&Value>,
) -> ValidationResult {
    let field = |key| source.and_then(|source| source.get(key)).or_else(|| spec.get(key));
    let format = nonempty_string(field("model_format"))
        .filter(|format| formats.contains(format))
        .ok_or("invalid model_format")?;

    if model_type == ModelType::Llm && !field("model_size_in_billions").is_some_and(valid_model_size) {
        return Err("invalid model_size_in_billions");
    }
    if source.is_none()
        && (model_type != ModelType::Rerank || format == "ggufv2" || field("quantization").is_some())
        && nonempty_string(field("quantization")).is_none()
    {
        return Err("quantization is required");
    }
    if nonempty_string(field("model_id"))
        .or_else(|| nonempty_string(field("model_uri")))
        .is_none()
    {
        return Err("model_id or model_uri is required");
    }
    if format == "ggufv2" {
        let template = field("model_file_name_template").and_then(Value::as_str);
        let split_template = nonempty_string(field("model_file_name_split_template"));
        if !template.is_some_and(|template| !template.is_empty() || split_template.is_some()) {
            return Err("GGUF model file name template is required");
        }
    }
    Ok(())
}

fn validate_multimodal_record(model_type: ModelType, record: &Value) -> ValidationResult {
    let specs = match record.get("model_specs") {
        Some(specs) => nonempty_array(Some(specs)).ok_or("model_specs must be a nonempty array")?,
        None => std::slice::from_ref(record),
    };
    for spec in specs {
        if !spec.is_object() {
            return Err("model_specs entries must be objects");
        }
        if let Some(sources) = spec.get("model_src") {
            for source in source_variants(sources)? {
                validate_multimodal_spec(model_type, record, spec, Some(source))?;
            }
        } else {
            validate_multimodal_spec(model_type, record, spec, None)?;
        }
    }
    Ok(())
}

fn validate_multimodal_spec(
    model_type: ModelType,
    record: &Value,
    spec: &Value,
    source: Option<&Value>,
) -> ValidationResult {
    let field = |key| {
        source
            .and_then(|source| source.get(key))
            .or_else(|| spec.get(key))
            .or_else(|| record.get(key))
    };
    let version = if model_type == ModelType::World { 1 } else { 2 };
    validate_version(
        field("version"),
        version,
        source.is_some() && model_type != ModelType::Image,
    )?;
    nonempty_string(field("model_name")).ok_or("model_name is required")?;
    nonempty_string(field("model_family")).ok_or("model_family is required")?;
    nonempty_string(field("model_id")).ok_or("model_id is required")?;
    if matches!(model_type, ModelType::Image | ModelType::Video) {
        nonempty_string(field("model_revision")).ok_or("model_revision is required")?;
    }
    if model_type == ModelType::Audio {
        field("multilingual")
            .and_then(Value::as_bool)
            .ok_or("multilingual must be a boolean")?;
    }
    if model_type == ModelType::World {
        string_list(field("model_ability")).ok_or("model_ability must be a string array")?;
        nonempty_string(field("source_url")).ok_or("source_url is required")?;
        nonempty_string(field("source_revision")).ok_or("source_revision is required")?;
    }
    Ok(())
}

fn source_variants(sources: &Value) -> Result<impl Iterator<Item = &Value>, &'static str> {
    let sources = sources
        .as_object()
        .filter(|sources| !sources.is_empty())
        .ok_or("model_src must be a nonempty object")?;
    if sources
        .iter()
        .any(|(hub, source)| hub.trim().is_empty() || !source.is_object())
    {
        return Err("invalid model_src variant");
    }
    Ok(sources.values())
}

fn validate_version(version: Option<&Value>, expected: u64, required: bool) -> ValidationResult {
    match version {
        Some(version) if version.as_u64() == Some(expected) => Ok(()),
        None if !required => Ok(()),
        _ => Err("invalid or missing version"),
    }
}

fn valid_model_size(value: &Value) -> bool {
    if let Some(size) = value.as_str() {
        let digits = |part: &str| !part.is_empty() && part.bytes().all(|byte| byte.is_ascii_digit());
        return match size.split_once('_') {
            Some((whole, fraction)) => digits(whole) && digits(fraction),
            None => digits(size),
        };
    }
    positive_integer(Some(value)).is_some()
}

fn positive_integer(value: Option<&Value>) -> Option<u64> {
    value.and_then(Value::as_u64).filter(|value| *value > 0)
}

fn nonempty_string(value: Option<&Value>) -> Option<&str> {
    value.and_then(Value::as_str).filter(|text| !text.trim().is_empty())
}

fn nonempty_array(value: Option<&Value>) -> Option<&[Value]> {
    value
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .filter(|values| !values.is_empty())
}

fn string_list(value: Option<&Value>) -> Option<&[Value]> {
    value
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .filter(|values| values.iter().all(Value::is_string))
}
