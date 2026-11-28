use std::fs;
use std::io::Write;
use std::path::Path;
use std::time::Duration;

use serde_json::Value;

use crate::model_type::ModelType;
use crate::registry_facade::RegistryError;

const DEFAULT_CATALOG_DOWNLOAD_URL: &str = "https://model.xinference.io/api/models/download";

pub fn resolve_catalog_download_url(override_url: Option<&str>) -> String {
    override_url
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from)
        .or_else(|| {
            std::env::var("XINFERENCE_MODEL_CATALOG_URL")
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
        })
        .unwrap_or_else(|| DEFAULT_CATALOG_DOWNLOAD_URL.to_string())
}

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

fn record_name(row: &Value) -> Option<&str> {
    row.get("model_name")
        .or_else(|| row.get("model_family"))
        .and_then(Value::as_str)
}

pub async fn fetch_remote_catalog(
    base_url: &str,
    mt: ModelType,
    model_name: Option<&str>,
) -> Result<Value, RegistryError> {
    let type_lower = mt.dir_name();
    let mut pairs: Vec<(&str, &str)> = vec![("model_type", type_lower)];
    if let Some(name) = model_name {
        validate_catalog_model_name(name)?;
        pairs.push(("model_name", name));
        pairs.push(("include_readme", "true"));
    }
    let parsed_url = reqwest::Url::parse_with_params(base_url, &pairs)
        .map_err(|e| RegistryError::UpstreamFetch(format!("Invalid catalog URL `{base_url}`: {e}")))?;

    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(30))
        .build()
        .map_err(|e| RegistryError::UpstreamFetch(format!("Failed to build HTTP client: {e}")))?;

    let resp = client
        .get(parsed_url)
        .send()
        .await
        .map_err(|e| RegistryError::UpstreamFetch(format!("Failed to update model catalog: {e}")))?;
    if !resp.status().is_success() {
        return Err(RegistryError::UpstreamFetch(format!(
            "Model catalog server returned HTTP {}",
            resp.status()
        )));
    }
    resp.json::<Value>()
        .await
        .map_err(|e| RegistryError::UpstreamFetch(format!("Invalid catalog JSON response: {e}")))
}

/// Atomically persist full category or merged single-model catalog into `<downloaded_builtin_dir>/<type>/<type>_models.json`.
pub fn store_downloaded_catalog(
    target_path: &Path,
    data: Value,
    model_name: Option<&str>,
) -> Result<(), RegistryError> {
    let payload_to_write: Value = if let Some(target_name) = model_name {
        validate_catalog_model_name(target_name)?;
        let records: Vec<Value> = match data {
            Value::Object(_) => vec![data],
            Value::Array(arr) => arr,
            _ => {
                return Err(RegistryError::UpstreamFetch(
                    "Invalid single-model catalog response".into(),
                ))
            }
        };
        if records.is_empty()
            || records
                .iter()
                .any(|row| !row.is_object() || record_name(row) != Some(target_name))
        {
            return Err(RegistryError::UpstreamFetch(
                "Invalid single-model catalog response".into(),
            ));
        }

        let existing: Vec<Value> = if target_path.exists() {
            let text = fs::read_to_string(target_path)?;
            let parsed: Value = serde_json::from_str(&text)
                .map_err(|_| RegistryError::UpstreamFetch("Invalid stored model catalog".into()))?;
            let Some(arr) = parsed.as_array() else {
                return Err(RegistryError::UpstreamFetch(
                    "Invalid stored model catalog".into(),
                ));
            };
            if arr
                .iter()
                .any(|row| !row.is_object() || record_name(row).is_none())
            {
                return Err(RegistryError::UpstreamFetch(
                    "Invalid stored model catalog".into(),
                ));
            }
            arr.clone()
        } else {
            Vec::new()
        };

        let mut merged = Vec::new();
        let mut replaced = false;
        for row in existing {
            if record_name(&row) == Some(target_name) {
                if !replaced {
                    merged.extend(records.iter().cloned());
                    replaced = true;
                }
            } else {
                merged.push(row);
            }
        }
        if !replaced {
            merged.extend(records);
        }
        Value::Array(merged)
    } else {
        let Some(arr) = data.as_array() else {
            return Err(RegistryError::UpstreamFetch(
                "Expected catalog JSON array for model_type update".into(),
            ));
        };
        if arr.iter().any(|r| !r.is_object() || record_name(r).is_none()) {
            return Err(RegistryError::UpstreamFetch(
                "Catalog response contains malformed entry".into(),
            ));
        }
        data
    };

    if let Some(parent) = target_path.parent() {
        fs::create_dir_all(parent)?;
    }

    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp_name = format!(".catalog-{}-{}.json", std::process::id(), nonce);
    let tmp_path = target_path
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join(tmp_name);
    {
        let mut f = fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(&tmp_path)?;
        let bytes = serde_json::to_vec_pretty(&payload_to_write)?;
        f.write_all(&bytes)?;
        f.sync_all()?;
    }
    if let Err(err) = fs::rename(&tmp_path, target_path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(RegistryError::Io(err));
    }
    Ok(())
}
