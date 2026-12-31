use serde::Serialize;
use serde_json::Value;

use super::HubReference;
use crate::CatalogEntry;

#[derive(Debug, Serialize, PartialEq, Eq)]
pub struct CatalogMatch {
    pub model_name: String,
    pub model_type: &'static str,
    pub is_builtin: bool,
    pub model_format: Option<String>,
    pub model_size_in_billions: Option<Value>,
    pub quantization: Option<String>,
}

pub(crate) fn find_matches<'a>(
    entries: impl IntoIterator<Item = &'a CatalogEntry>,
    reference: &HubReference,
) -> Vec<CatalogMatch> {
    let mut matches = Vec::new();
    for entry in entries {
        let raw = &entry.raw;
        let mut append = |spec: &Value, fallback: &Value, inherited_hub: bool| {
            let field = |key: &str| spec.get(key).or_else(|| fallback.get(key));
            let text = |key: &str| field(key).and_then(Value::as_str);
            if (!inherited_hub && text("model_hub").unwrap_or("huggingface") != "huggingface")
                || text("model_uri").is_some_and(|uri| !uri.is_empty())
            {
                return;
            }
            let Some(repo) = text("model_id") else {
                return;
            };
            let mut quantizations: Vec<_> = field("quantizations")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
                .map(Some)
                .collect();
            if quantizations.is_empty() {
                quantizations.push(text("quantization"));
            }
            for quantization in quantizations {
                let fill = |s: &str| match quantization {
                    Some(q) => s.replace("{quantization}", q),
                    None => s.to_owned(),
                };
                if !fill(repo).eq_ignore_ascii_case(&reference.repo_id)
                    || reference
                        .revision
                        .as_deref()
                        .is_some_and(|r| text("model_revision").unwrap_or("main") != r)
                    || reference.file.as_deref().is_some_and(|file| {
                        text("model_file_name_template").map(fill).as_deref() != Some(file)
                    })
                {
                    continue;
                }
                let candidate = CatalogMatch {
                    model_name: entry.model_name.clone(),
                    model_type: entry.model_type.as_api_str(),
                    is_builtin: entry.is_builtin,
                    model_format: text("model_format").map(str::to_owned),
                    model_size_in_billions: field("model_size_in_billions").cloned(),
                    quantization: quantization.map(str::to_owned),
                };
                if !matches.contains(&candidate) {
                    matches.push(candidate);
                }
            }
        };
        if let Some(specs) = raw["model_specs"]
            .as_array()
            .filter(|items| !items.is_empty())
        {
            for spec in specs {
                if let Some(hub) = spec["model_src"].get("huggingface") {
                    append(hub, spec, true);
                }
                if spec.get("model_src").is_none() || spec.get("model_id").is_some() {
                    append(spec, raw, false);
                }
            }
        } else if let Some(hub) = raw["model_src"].get("huggingface") {
            append(hub, raw, true);
        } else {
            append(raw, &Value::Null, false);
        }
    }
    matches
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ModelType;
    use serde_json::json;

    #[test]
    fn explicit_main_matches_default_revisions_without_accepting_unrelated_revisions() {
        for revision in [Value::Null, json!("main")] {
            let entry = CatalogEntry {
                model_type: ModelType::Llm,
                model_name: "fixture".into(),
                is_builtin: true,
                raw: json!({
                    "model_id": "org/model",
                    "model_revision": revision,
                    "model_file_name_template": "model-{quantization}.gguf",
                    "quantizations": ["Q4_K_M"]
                }),
            };
            let main =
                HubReference::parse("https://huggingface.co/org/model/blob/main/model-Q4_K_M.gguf")
                    .unwrap();
            assert_eq!(find_matches([&entry], &main).len(), 1);
            let mut other = main;
            other.revision = Some("other".into());
            assert!(find_matches([&entry], &other).is_empty());
            other.revision = Some("main".into());
            other.file = Some("wrong.gguf".into());
            assert!(find_matches([&entry], &other).is_empty());
        }
    }
}
