//! Read-only conversion of a public Hugging Face repository into form values.
pub(crate) mod catalog_match;
mod checkpoint;
mod draft;
mod embedding;
mod hf_client;
mod reference;
#[cfg(test)]
mod tests;

use crate::auto_register_llm::{
    infer_model_format, infer_model_size_in_billions, infer_quantization,
};
use crate::{ModelType, RegistryError, RegistryFacade};
pub(crate) use catalog_match::CatalogMatch;
use draft::{format_parameter_count, is_single_file_gguf, number};
use hf_client::{HfClient, HubRepository};
pub(crate) use reference::HubReference;
use serde::Deserialize;
use serde_json::{json, Value};
use std::time::Duration;

const PREVIEW_TIMEOUT: Duration = Duration::from_secs(35);
const MAX_TEMPLATE_BYTES: usize = 128 * 1024;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Preview {
    pub reference: String,
    pub model_type: Option<String>,
    pub file: Option<String>,
}

fn invalid(reason: impl Into<String>) -> RegistryError {
    RegistryError::InvalidSpec(reason.into())
}

fn existing(registry: &RegistryFacade, r: &HubReference) -> Option<Value> {
    let cards = registry.match_hf_card(r);
    (!cards.is_empty()).then(|| json!({"kind":"existing","matches":cards}))
}

pub async fn preview(registry: &RegistryFacade, query: Preview) -> Result<Value, RegistryError> {
    let mut r = HubReference::parse(&query.reference)?;
    if let Some(file) = query.file {
        if r.file.is_some() || !is_single_file_gguf(&file) {
            return Err(invalid("Choose one complete GGUF file"));
        }
        r.file = Some(file);
    }
    if let Some(file) = &r.file {
        if !is_single_file_gguf(file) {
            return Err(invalid(
                "Use a repository link or a complete, root-level GGUF file",
            ));
        }
    }
    if let Some(hit) = existing(registry, &r) {
        return Ok(hit);
    }
    tokio::time::timeout(PREVIEW_TIMEOUT, resolve(registry, r, query.model_type))
        .await
        .map_err(|_| RegistryError::UpstreamFetch("Hugging Face preview timed out".into()))?
}

fn select_type(
    repo: &HubRepository,
    selected: Option<&str>,
) -> Result<Option<ModelType>, RegistryError> {
    let inferred = match repo.pipeline_tag.as_deref() {
        Some("text-generation"|"conversational")=>Some(ModelType::Llm),
        Some("sentence-similarity"|"feature-extraction")=>Some(ModelType::Embedding),
        Some("text-ranking"|"reranking")=>Some(ModelType::Rerank),
        Some("text-classification")|None=>None,
        _ => return Err(invalid(
            "This pipeline needs a matching catalog card. Use manual registration for other model families.",
        )),
    };
    match selected {
        None => Ok(inferred),
        Some(s) => match ModelType::parse(s) {
            Some(kind @ (ModelType::Llm | ModelType::Embedding | ModelType::Rerank))
                if inferred.is_none_or(|v| v == kind) =>
            {
                Ok(Some(kind))
            }
            _ => Err(invalid(
                "The selected type does not match the repository task",
            )),
        },
    }
}

async fn resolve(
    registry: &RegistryFacade,
    mut r: HubReference,
    selected: Option<String>,
) -> Result<Value, RegistryError> {
    let hf = HfClient::new()?;
    let repo = hf.inspect(&r).await?;
    r.revision = Some(repo.sha.clone());
    if let Some(hit) = existing(registry, &r) {
        return Ok(hit);
    }
    let reference = format!("https://huggingface.co/{}/tree/{}", r.repo_id, repo.sha);
    let files: Vec<_> = repo
        .files
        .iter()
        .filter(|s| is_single_file_gguf(s))
        .collect();
    let text = repo.has("config.json") && checkpoint::has_text_checkpoint(&repo.files);
    if let Some(f) = &r.file {
        if !repo.has(f) {
            return Err(invalid("Selected GGUF file missing at this revision"));
        }
    } else if !files.is_empty() && (!text || selected.is_none()) {
        if files.len() > 1 || text {
            return Ok(json!({"kind":"options","reference":reference,"files":files,"text":text}));
        }
        r.file = Some(files[0].clone());
    }
    let kind = if r.file.is_some() {
        if selected.is_some() {
            return Err(invalid("Choose a file or a text type, not both"));
        }
        ModelType::Llm
    } else {
        if !text {
            return Err(invalid(
                "Expected standard text weights or a complete, unsharded GGUF file",
            ));
        }
        let Some(kind) = select_type(&repo, selected.as_deref())? else {
            return Ok(json!({"kind":"options","reference":reference,"files":[],"text":true}));
        };
        kind
    };
    let mut cfg = hf.config(&r, &repo, "config.json").await?;
    let mut shape = (None, None);
    let mut template = None;
    if r.file.is_none() {
        checkpoint::validate_text_checkpoint(&cfg, &repo.files)?;
        if let Some(index) = checkpoint::text_checkpoint_index(&repo.files) {
            checkpoint::validate_checkpoint_index(
                index,
                &hf.config(&r, &repo, index).await?,
                &repo.files,
            )?;
        }
        if kind == ModelType::Embedding {
            shape = embedding::embedding_shape(&hf, &r, &repo, &cfg).await?;
        }
        if kind == ModelType::Llm {
            template = hf.text(&r, &repo, "chat_template.jinja").await?;
            if template.is_none() {
                let tokenizer = hf.config(&r, &repo, "tokenizer_config.json").await?;
                template = tokenizer["chat_template"].as_str().map(str::to_owned);
            }
        }
    } else if !cfg.is_object() {
        cfg = json!({});
    }
    if cfg.is_object()
        && ["language", "languages", "lang"]
            .iter()
            .all(|key| cfg[*key].is_null())
    {
        cfg["language"] = repo.language.clone();
    }
    let model = make_draft(&r, &repo, kind, &cfg, shape, template)?;
    Ok(json!({"kind":"draft","model_type":kind.as_api_str(),"model":model}))
}

fn make_draft(
    r: &HubReference,
    repo: &HubRepository,
    kind: ModelType,
    cfg: &Value,
    shape: (Option<u64>, Option<u64>),
    template: Option<String>,
) -> Result<Value, RegistryError> {
    let config = cfg
        .as_object()
        .ok_or_else(|| invalid("Invalid config.json"))?;
    let mut spec = json!({"model_hub":"huggingface","model_id":r.repo_id,"model_revision":repo.sha,"model_format":"pytorch","quantization":"none"});
    let mut model = json!({"version":2,"model_name":draft::name_for(&r.repo_id,&repo.sha,r.file.as_deref()),"virtualenv":{"packages":[]}});
    let context = [
        "max_position_embeddings",
        "max_seq_len",
        "max_sequence_length",
        "seq_length",
        "model_max_length",
    ]
    .iter()
    .find_map(|k| number(cfg, k));
    let mut language = Vec::new();
    for key in ["language", "languages", "lang"] {
        if let Some(lang) = cfg[key].as_str() {
            language.push(lang);
        }
        if let Some(langs) = cfg[key].as_array() {
            language.extend(langs.iter().filter_map(Value::as_str));
        }
        if !language.is_empty() {
            break;
        }
    }
    if kind == ModelType::Llm {
        model["model_lang"] = json!(language);
        model["model_family"] = json!("other");
        model["model_ability"] = json!(["generate"]);
        if let Some(file) = r.file.as_deref() {
            spec["model_format"] = json!("ggufv2");
            spec["model_file_name_template"] = json!(file);
            spec["quantization"] = json!(draft::gguf_quantization(file).ok());
            spec["model_size_in_billions"] =
                json!(number(&repo.gguf, "total").map(format_parameter_count));
            model["context_length"] = json!(number(&repo.gguf, "context_length").or(context));
            if repo.gguf["chat_template"]
                .as_str()
                .is_some_and(|s| !s.is_empty())
            {
                model["model_ability"] = json!(["generate", "chat"]);
                model["chat_template"] = json!("");
            }
        } else {
            let format = infer_model_format(config);
            if format == "bnb" || (format == "pytorch" && !cfg["quantization_config"].is_null()) {
                return Err(invalid(
                    "Unsupported quantization. Use manual registration.",
                ));
            }
            spec["model_format"] = json!(format);
            let quant = &cfg["quantization_config"];
            spec["quantization"] =
                if format == "gptq" && quant["bits"].is_null() && quant["wbits"].is_null() {
                    // Remote metadata may omit the bit width. Never assume Int4.
                    json!(cfg["quantization"].as_str().unwrap_or_default())
                } else {
                    json!(infer_quantization(config, format))
                };
            spec["model_size_in_billions"] = json!(repo
                .parameter_count
                .filter(|p| *p > 0)
                .map(format_parameter_count)
                .or_else(|| infer_model_size_in_billions(config)));
            model["context_length"] = json!(context);
            if let Some(t) =
                template.filter(|s| !s.trim().is_empty() && s.len() <= MAX_TEMPLATE_BYTES)
            {
                model["model_ability"] = json!(["chat"]);
                model["chat_template"] = json!(t);
            }
        }
    } else {
        if !cfg["quantization_config"].is_null() {
            return Err(invalid("Use manual registration for quantized encoders"));
        }
        model["language"] = json!(language);
        model["model_ability"] = json!([]);
        if kind == ModelType::Embedding {
            model["dimensions"] = json!(shape.0);
            model["max_tokens"] = json!(shape.1);
        } else {
            if !cfg["architectures"].as_array().is_some_and(|a| {
                a.iter().any(|c| {
                    c.as_str()
                        .is_some_and(|s| s.ends_with("ForSequenceClassification"))
                })
            }) || cfg["num_labels"]
                .as_u64()
                .or_else(|| cfg["id2label"].as_object().map(|v| v.len() as u64))
                .is_some_and(|n| n != 1)
            {
                return Err(invalid(
                    "Expected a single-score sequence classification reranker",
                ));
            }
            model["type"] = json!("normal");
            model["max_tokens"] = json!(context);
        }
    }
    model["model_specs"] = json!([spec]);
    Ok(model)
}
