use super::{number, HubRepository, RegistryError};
use serde_json::Value;
pub(super) async fn embedding_shape(
    hf: &super::HfClient,
    reference: &super::HubReference,
    repo: &HubRepository,
    config: &Value,
) -> Result<(Option<u64>, Option<u64>), RegistryError> {
    let modules = hf.config(reference, repo, "modules.json").await?;
    let sentence = hf
        .config(reference, repo, "sentence_bert_config.json")
        .await?;
    let settings = hf
        .config(reference, repo, "config_sentence_transformers.json")
        .await?;
    let max_tokens =
        number(&sentence, "max_seq_length").or_else(|| number(config, "max_position_embeddings"));
    let mut dimension = number(config, "hidden_size");
    if let Some(modules) = modules.as_array() {
        if modules.len() > 8 {
            return Ok((None, max_tokens));
        }
        for module in modules {
            let name = module["type"]
                .as_str()
                .and_then(|name| name.rsplit('.').next());
            match name {
                Some("Transformer" | "Normalize") => {}
                Some("Pooling" | "Dense") => {
                    let Some(path) = module["path"]
                        .as_str()
                        .and_then(|s| s.strip_suffix('/').or(Some(s)))
                        .filter(|s| super::reference::file_segment(s) && !s.contains('/'))
                    else {
                        return Ok((None, max_tokens));
                    };
                    let module_config = hf
                        .config(reference, repo, &format!("{path}/config.json"))
                        .await?;
                    if name == Some("Dense") {
                        dimension = number(&module_config, "out_features");
                    } else {
                        let count = module_config.as_object().map_or(0, |fields| {
                            fields
                                .iter()
                                .filter(|(key, enabled)| {
                                    key.starts_with("pooling_mode_")
                                        && enabled.as_bool() == Some(true)
                                })
                                .count()
                        });
                        dimension = number(&module_config, "word_embedding_dimension")
                            .or(dimension)
                            .filter(|_| count > 0)
                            .and_then(|n| n.checked_mul(count as u64));
                    }
                }
                _ => return Ok((None, max_tokens)),
            }
        }
    } else if !modules.is_null() {
        return Ok((None, max_tokens));
    }
    if let Some(truncate) = number(&settings, "truncate_dim") {
        dimension = dimension.map(|n| n.min(truncate));
    }
    Ok((dimension, max_tokens))
}
