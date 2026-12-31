use std::fs;
use std::path::{Path, PathBuf};

use serde_json::{json, Map, Value};

use crate::registry_facade::RegistryError;

const MODEL_REGISTER_ROOTS_ENV: &str = "XINFERENCE_MODEL_REGISTER_ROOTS";

/// Collect canonicalized allowed root directories for `POST /v1/models/llm/auto-register`.
pub fn collect_allowed_register_roots(configured_roots: &[PathBuf]) -> Vec<PathBuf> {
    let mut raw: Vec<PathBuf> = configured_roots.to_vec();
    for env_key in ["XINFERENCE_MODEL_DIR", "XINFERENCE_CACHE_DIR", "XINFERENCE_WRITABLE_CACHE_DIR"] {
        if let Some(val) = std::env::var_os(env_key).filter(|s| !s.is_empty()) {
            raw.push(PathBuf::from(val));
        }
    }
    if let Some(extra) = std::env::var_os(MODEL_REGISTER_ROOTS_ENV).filter(|s| !s.is_empty()) {
        raw.extend(std::env::split_paths(&extra).filter(|p| !p.as_os_str().is_empty()));
    }
    let mut out = Vec::new();
    for root in raw {
        if let Ok(canon) = fs::canonicalize(&root) {
            if !out.contains(&canon) {
                out.push(canon);
            }
        }
    }
    out
}

fn ensure_within_allowed_roots(path: &Path, allowed_roots: &[PathBuf]) -> Result<PathBuf, RegistryError> {
    let canon = fs::canonicalize(path).map_err(|e| {
        RegistryError::InvalidSpec(format!(
            "Invalid or inaccessible model_path `{}`: {e}",
            path.display()
        ))
    })?;
    if allowed_roots.iter().any(|root| canon.starts_with(root)) {
        return Ok(canon);
    }
    Err(RegistryError::InvalidSpec(format!(
        "model_path is outside the allowed model directories. Set {MODEL_REGISTER_ROOTS_ENV} to permit additional roots."
    )))
}

fn strip_verbatim_prefix(path: &Path) -> String {
    let s = path.to_string_lossy();
    s.strip_prefix(r"\\?\").unwrap_or(&s).to_string()
}

fn resolve_huggingface_snapshot(
    model_dir: &Path,
    allowed_roots: &[PathBuf],
) -> Result<Option<PathBuf>, RegistryError> {
    let snapshots_dir_raw = model_dir.join("snapshots");
    if !snapshots_dir_raw.is_dir() {
        return Ok(None);
    }
    let snapshots_dir = ensure_within_allowed_roots(&snapshots_dir_raw, allowed_roots)?;
    if !snapshots_dir.is_dir() {
        return Ok(None);
    }

    for ref_name in ["main", "master"] {
        let ref_path = model_dir.join("refs").join(ref_name);
        if ref_path.is_file() {
            let ref_canon = ensure_within_allowed_roots(&ref_path, allowed_roots)?;
            let revision = fs::read_to_string(&ref_canon)?.trim().to_string();
            if !revision.is_empty() {
                let snap = snapshots_dir.join(&revision);
                if snap.join("config.json").is_file() {
                    return Ok(Some(snap));
                }
            }
        }
    }

    let mut candidates: Vec<PathBuf> = fs::read_dir(&snapshots_dir)?
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.join("config.json").is_file())
        .collect();
    candidates.sort();
    match candidates.len() {
        0 => Ok(None),
        1 => Ok(Some(candidates.into_iter().next().unwrap())),
        _ => Err(RegistryError::InvalidSpec(format!(
            "Multiple Hugging Face snapshots found under {}; specify one snapshots/<revision> directory explicitly.",
            model_dir.display()
        ))),
    }
}

fn resolve_config_and_dir(
    model_path: &Path,
    allowed_roots: &[PathBuf],
) -> Result<(PathBuf, PathBuf), RegistryError> {
    let canon_input = ensure_within_allowed_roots(model_path, allowed_roots)?;
    let (mut config_path, mut model_dir) = if canon_input.is_dir() {
        (canon_input.join("config.json"), canon_input)
    } else {
        let dir = canon_input
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf();
        let cfg = if canon_input.file_name().and_then(|s| s.to_str()) == Some("config.json") {
            canon_input
        } else {
            dir.join("config.json")
        };
        (cfg, dir)
    };

    if !config_path.exists() && model_dir.is_dir() {
        if let Some(snap_dir) = resolve_huggingface_snapshot(&model_dir, allowed_roots)? {
            model_dir = snap_dir;
            config_path = model_dir.join("config.json");
        }
    }
    if !config_path.exists() {
        return Err(RegistryError::InvalidSpec(format!(
            "config.json not found under {}.",
            model_path.display()
        )));
    }
    let config_canon = ensure_within_allowed_roots(&config_path, allowed_roots)?;
    Ok((config_canon, model_dir))
}

fn load_json_checked(path: &Path, allowed_roots: &[PathBuf]) -> Result<Map<String, Value>, RegistryError> {
    let canon = ensure_within_allowed_roots(path, allowed_roots)?;
    let text = fs::read_to_string(&canon)?;
    let val: Value = serde_json::from_str(&text)
        .map_err(|e| RegistryError::InvalidSpec(format!("{}: {e}", canon.display())))?;
    val.as_object()
        .cloned()
        .ok_or_else(|| RegistryError::InvalidSpec(format!("{} must contain a JSON object", canon.display())))
}

fn with_text_config_fallback(cfg: &Map<String, Value>) -> Map<String, Value> {
    let Some(text_cfg) = cfg.get("text_config").and_then(Value::as_object) else {
        return cfg.clone();
    };
    let mut merged = text_cfg.clone();
    for (k, v) in cfg {
        merged.insert(k.clone(), v.clone());
    }
    merged
}

fn get_first_value<'a>(cfg: &'a Map<String, Value>, keys: &[&str]) -> Option<&'a Value> {
    keys.iter().find_map(|k| cfg.get(*k).filter(|v| !v.is_null()))
}

fn infer_context_length(cfg: &Map<String, Value>) -> i64 {
    let candidates = [
        "max_sequence_length",
        "seq_length",
        "max_position_embeddings",
        "max_seq_len",
        "model_max_length",
    ];
    let mut best: Option<i64> = None;
    for k in candidates {
        if let Some(v) = cfg.get(k).and_then(Value::as_f64) {
            if v.is_finite() {
                let iv = v as i64;
                best = Some(best.map_or(iv, |b| b.max(iv)));
            }
        }
    }
    best.unwrap_or(2048)
}

fn infer_languages(cfg: &Map<String, Value>) -> Vec<String> {
    if let Some(v) = get_first_value(cfg, &["language", "languages", "lang"]) {
        if let Some(arr) = v.as_array() {
            let items: Vec<String> = arr
                .iter()
                .filter_map(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(String::from)
                .collect();
            if !items.is_empty() {
                return items;
            }
        } else if let Some(s) = v.as_str() {
            if !s.is_empty() {
                return vec![s.to_string()];
            }
        }
    }
    vec!["en".to_string()]
}

fn extract_numeric_size(val: Option<&Value>) -> Option<f64> {
    let v = val?;
    if let Some(n) = v.as_f64() {
        return if n.is_finite() { Some(n) } else { None };
    }
    if let Some(s) = v.as_str() {
        let t = s.trim();
        if t.is_empty() {
            return None;
        }
        let lower = t.to_ascii_lowercase();
        if let Some(prefix) = lower.strip_suffix('b') {
            return prefix.parse::<f64>().ok();
        }
        if let Some(prefix) = lower.strip_suffix('m') {
            return prefix.parse::<f64>().ok().map(|n| n / 1000.0);
        }
        return t.parse::<f64>().ok();
    }
    None
}

pub(crate) fn format_size_in_billions(size: f64) -> String {
    let rounded = (size * 10.0).round() / 10.0;
    if (rounded - rounded.round()).abs() < 0.05 {
        format!("{}", rounded.round() as i64)
    } else {
        let s = format!("{rounded}");
        s.replace('.', "_")
    }
}

pub(crate) fn infer_model_size_in_billions(cfg: &Map<String, Value>) -> Option<String> {
    if let Some(b) = extract_numeric_size(get_first_value(
        cfg,
        &["model_size_in_billions", "num_parameters_in_billions"],
    )) {
        if b > 0.0 {
            return Some(format_size_in_billions(b));
        }
    }
    if let Some(m) = extract_numeric_size(get_first_value(
        cfg,
        &["num_parameters_in_millions", "num_params_in_millions"],
    )) {
        if m > 0.0 {
            return Some(format_size_in_billions(m / 1000.0));
        }
    }
    if let Some(p) = extract_numeric_size(get_first_value(
        cfg,
        &["num_parameters", "num_params", "n_params", "total_params"],
    )) {
        if p > 1e6 {
            return Some(format_size_in_billions(p / 1e9));
        }
        if p > 0.0 {
            return Some(format_size_in_billions(p));
        }
    }

    let hidden_size = get_first_value(cfg, &["hidden_size", "d_model", "n_embd"])?.as_f64()? as i64;
    let num_layers =
        get_first_value(cfg, &["num_hidden_layers", "num_layers", "n_layer"])?.as_f64()? as i64;
    let vocab_size = get_first_value(cfg, &["vocab_size"])
        .and_then(Value::as_f64)
        .unwrap_or(0.0) as i64;
    let intermediate_size = get_first_value(cfg, &["intermediate_size", "ffn_dim", "n_inner"])
        .and_then(Value::as_f64)
        .map(|v| v as i64)
        .filter(|&v| v > 0)
        .unwrap_or(4 * hidden_size);

    let embedding_params = (vocab_size as f64) * (hidden_size as f64);
    let attention_params = 4.0 * (hidden_size as f64) * (hidden_size as f64);
    let mlp_params = 3.0 * (hidden_size as f64) * (intermediate_size as f64);
    let total_params = embedding_params + (num_layers as f64) * (attention_params + mlp_params);
    let billions = total_params / 1e9;
    if billions <= 0.0 || !billions.is_finite() {
        return None;
    }
    Some(format_size_in_billions(billions))
}

pub(crate) fn infer_model_format(cfg: &Map<String, Value>) -> &'static str {
    let quant_cfg = cfg.get("quantization_config").and_then(Value::as_object);
    let method = quant_cfg.and_then(|q| {
        q.get("quant_method")
            .or_else(|| q.get("method"))
            .and_then(Value::as_str)
    });
    if let Some(m) = method {
        let lower = m.to_ascii_lowercase();
        if lower.contains("awq") {
            return "awq";
        }
        if lower.contains("gptq") {
            return "gptq";
        }
        if lower.contains("fp8") {
            return "fp8";
        }
        if lower.contains("bnb") || lower.contains("bitsandbytes") {
            return "bnb";
        }
    }
    "pytorch"
}

pub(crate) fn infer_quantization(cfg: &Map<String, Value>, model_format: &str) -> String {
    if model_format == "pytorch" {
        return "none".to_string();
    }
    if let Some(qcfg) = cfg.get("quantization_config").and_then(Value::as_object) {
        if let Some(bits) = get_first_value(qcfg, &["bits", "wbits"]).and_then(Value::as_i64) {
            return format!("Int{bits}");
        }
        if let Some(m) = qcfg
            .get("quant_method")
            .or_else(|| qcfg.get("method"))
            .and_then(Value::as_str)
        {
            if m.to_ascii_lowercase().contains("gptq") {
                return "Int4".to_string();
            }
        }
    }
    if let Some(q) = cfg.get("quantization").and_then(Value::as_str) {
        if !q.is_empty() {
            return q.to_string();
        }
    }
    String::new()
}

/// Rust port of `xinference/model/llm/config_parser.py::build_llm_registration_from_local_config`.
pub fn build_llm_registration_from_local_config(
    model_path: &Path,
    model_family: &str,
    allowed_roots: &[PathBuf],
    prompt_style: Option<&Map<String, Value>>,
) -> Result<Value, RegistryError> {
    let (config_path, model_dir) = resolve_config_and_dir(model_path, allowed_roots)?;
    let config = load_json_checked(&config_path, allowed_roots)?;
    let inference_config = with_text_config_fallback(&config);

    let tok_cfg_path = model_dir.join("tokenizer_config.json");
    let tok_cfg = if tok_cfg_path.exists() {
        Some(load_json_checked(&tok_cfg_path, allowed_roots)?)
    } else {
        None
    };

    let chat_jinja_path = model_dir.join("chat_template.jinja");
    let chat_template_file = if chat_jinja_path.exists() {
        let canon = ensure_within_allowed_roots(&chat_jinja_path, allowed_roots)?;
        let raw = fs::read_to_string(&canon)?;
        let trimmed = raw.trim().to_string();
        if trimmed.is_empty() { None } else { Some(trimmed) }
    } else {
        None
    };

    let model_lang = infer_languages(&config);
    let chat_template = tok_cfg
        .as_ref()
        .and_then(|t| t.get("chat_template").and_then(Value::as_str))
        .filter(|s| !s.trim().is_empty())
        .map(String::from)
        .or(chat_template_file);

    let mut model_ability = vec!["generate".to_string()];
    if chat_template.is_some() {
        model_ability.push("chat".to_string());
    }
    if config.get("vision_config").is_some_and(|v| !v.is_null()) {
        model_ability.push("vision".to_string());
    }

    if let Some(ps) = prompt_style {
        if ps.get("chat_template").is_some_and(|v| !v.is_null())
            && !model_ability.iter().any(|a| a == "chat")
        {
            model_ability.push("chat".to_string());
        }
        if ps.get("reasoning_start_tag").is_some_and(|v| !v.is_null())
            && ps.get("reasoning_end_tag").is_some_and(|v| !v.is_null())
            && !model_ability.iter().any(|a| a == "reasoning")
        {
            model_ability.push("reasoning".to_string());
        }
    }

    let context_length = infer_context_length(&inference_config);
    let model_size_in_billions = infer_model_size_in_billions(&inference_config).ok_or_else(|| {
        RegistryError::InvalidSpec("Unable to infer model_size_in_billions from config.json.".into())
    })?;

    let model_format = infer_model_format(&config);
    let quantization = infer_quantization(&config, model_format);
    if model_format != "pytorch" && quantization.is_empty() {
        return Err(RegistryError::InvalidSpec(
            "Unable to infer quantization for the selected model_format from config.json.".into(),
        ));
    }

    let model_spec = json!({
        "model_uri": strip_verbatim_prefix(&model_dir),
        "model_format": model_format,
        "model_size_in_billions": model_size_in_billions,
        "quantization": quantization,
    });

    let mut result = Map::new();
    result.insert("context_length".into(), json!(context_length));
    result.insert("model_lang".into(), json!(model_lang));
    result.insert("model_family".into(), json!(model_family));
    result.insert("model_ability".into(), json!(model_ability));
    result.insert("model_specs".into(), json!([model_spec]));

    if model_ability.iter().any(|a| a == "chat") {
        if let Some(ps) = prompt_style {
            result.insert(
                "chat_template".into(),
                ps.get("chat_template").cloned().unwrap_or(Value::Null),
            );
            result.insert("stop".into(), ps.get("stop").cloned().unwrap_or(Value::Null));
            result.insert(
                "stop_token_ids".into(),
                ps.get("stop_token_ids").cloned().unwrap_or(Value::Null),
            );
        }
    }
    if model_ability.iter().any(|a| a == "reasoning") {
        if let Some(ps) = prompt_style {
            result.insert(
                "reasoning_start_tag".into(),
                ps.get("reasoning_start_tag").cloned().unwrap_or(Value::Null),
            );
            result.insert(
                "reasoning_end_tag".into(),
                ps.get("reasoning_end_tag").cloned().unwrap_or(Value::Null),
            );
        }
    }
    Ok(Value::Object(result))
}
