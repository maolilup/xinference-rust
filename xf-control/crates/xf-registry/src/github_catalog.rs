//! Upstream 4.3 model_catalog.py. Pin the entire refresh to one Git revision.
use crate::{
    catalog_updater::merge_records,
    catalog_validation::{record_name, validate_catalog_records},
    model_type::ModelType,
    registry_facade::RegistryError as Error,
};
use futures_util::{stream, StreamExt, TryStreamExt};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{path::Path, time::Duration};

const API: &str = "https://api.github.com/repos/xorbitsai/inference";
const RAW: &str = "https://raw.githubusercontent.com/xorbitsai/inference";
const MAX_FETCHES: usize = 8;
const TIMEOUT: Duration = Duration::from_secs(30);

pub(crate) struct Snapshot {
    pub commit: String,
    pub name: Option<String>,
    pub records: Vec<Value>,
}

#[derive(Serialize, Deserialize, Default)]
pub(crate) struct Stored {
    #[serde(default)]
    last_update_commit: String,
    pub complete: bool,
    pub models: Vec<Value>,
}
fn invalid(msg: &str) -> Error {
    Error::UpstreamFetch(msg.into())
}
impl Stored {
    pub fn read(path: &Path, kind: ModelType) -> Result<Self, Error> {
        let bytes = match std::fs::read(path) {
            Ok(bytes) => bytes,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Self::default()),
            Err(e) => return Err(e.into()),
        };
        let stored: Self =
            serde_json::from_slice(&bytes).map_err(|_| invalid("Invalid stored GitHub catalog"))?;
        validate_catalog_records(kind, &stored.models)?;
        Ok(stored)
    }
    pub fn prepare(path: &Path, kind: ModelType, snapshot: Snapshot) -> Result<Self, Error> {
        let Snapshot {
            commit,
            name,
            records,
        } = snapshot;
        validate_catalog_records(kind, &records)?;
        let (complete, models) = if let Some(name) = name {
            let old = Self::read(path, kind)?;
            (old.complete, merge_records(old.models, records, &name))
        } else {
            (true, records)
        };
        Ok(Self {
            last_update_commit: commit,
            complete,
            models,
        })
    }
}
fn valid_name(name: &str) -> bool {
    name.as_bytes()
        .first()
        .is_some_and(u8::is_ascii_alphanumeric)
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
}
async fn json(client: &Client, url: String) -> Result<Value, Error> {
    let resp = client
        .get(url)
        .send()
        .await
        .and_then(|r| r.error_for_status())
        .map_err(|e| invalid(&e.to_string()))?;
    resp.json()
        .await
        .map_err(|_| invalid("Invalid GitHub catalog JSON"))
}
fn checked(name: &str, data: Value) -> Result<Vec<Value>, Error> {
    match data {
        Value::Array(rows)
            if !rows.is_empty() && rows.iter().all(|row| record_name(row) == Some(name)) =>
        {
            Ok(rows)
        }
        _ => Err(invalid(&format!(
            "Invalid or mismatched catalog file {name}"
        ))),
    }
}
async fn listing(client: &Client, dir: &str, sha: &str) -> Result<Vec<String>, Error> {
    let data = json(client, format!("{API}/contents/{dir}?ref={sha}")).await?;
    let entries = data
        .as_array()
        .filter(|a| (1..1000).contains(&a.len()))
        .ok_or_else(|| invalid("Invalid GitHub directory"))?;
    let mut names = Vec::new();
    for entry in entries {
        let filename = entry["name"]
            .as_str()
            .ok_or_else(|| invalid("Missing filename"))?;
        let Some(name) = filename.strip_suffix(".json") else {
            continue;
        };
        if entry["type"] != "file" || !valid_name(name) {
            return Err(invalid("Invalid GitHub catalog filename"));
        }
        names.push(name.to_owned());
    }
    names.sort_by_cached_key(|n| n.to_ascii_lowercase());
    if names.is_empty() || names.windows(2).any(|w| w[0].eq_ignore_ascii_case(&w[1])) {
        return Err(invalid("Empty or ambiguous GitHub catalog"));
    }
    Ok(names)
}
pub(crate) async fn fetch(kind: ModelType, name: Option<String>) -> Result<Snapshot, Error> {
    if kind == ModelType::Flexible || name.as_deref().is_some_and(|n| !valid_name(n)) {
        return Err(Error::InvalidSpec(
            "Unsupported catalog type or model name".into(),
        ));
    }
    let client = Client::builder()
        .timeout(TIMEOUT)
        .user_agent("xf-server/4.3")
        .build()
        .map_err(|e| invalid(&e.to_string()))?;
    let head = json(&client, format!("{API}/commits/main")).await?;
    let sha = head["sha"]
        .as_str()
        .filter(|s| {
            s.len() == 40
                && s.bytes()
                    .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
        })
        .ok_or_else(|| invalid("Invalid GitHub commit"))?;
    let dir = format!("xinference/model/{}/models", kind.dir_name());
    let mut names = match &name {
        Some(n) if kind != ModelType::World => vec![n.clone()],
        _ => listing(&client, &dir, sha).await?,
    };
    let mut variant = false;
    if let Some(n) = &name {
        if names.contains(n) {
            names = vec![n.clone()]
        } else {
            variant = true
        }
    }
    let client = &client;
    let base = &format!("{RAW}/{sha}/{dir}");
    let groups: Vec<Vec<Value>> =
        stream::iter(names)
            .map(|stem| async move {
                checked(&stem, json(client, format!("{base}/{stem}.json")).await?)
            })
            .buffered(MAX_FETCHES)
            .try_collect()
            .await?;
    let commit = sha.to_owned();
    if variant {
        for records in groups {
            if records.iter().any(|row| {
                row["model_specs"].as_array().is_some_and(|specs| {
                    specs
                        .iter()
                        .any(|s| s["model_name"].as_str() == name.as_deref())
                })
            }) {
                return Ok(Snapshot {
                    commit,
                    name: record_name(&records[0]).map(str::to_owned),
                    records,
                });
            }
        }
        return Err(invalid("Missing World variant"));
    }
    Ok(Snapshot {
        commit,
        name,
        records: groups.into_iter().flatten().collect(),
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn github_catalog_packaged_files() {
        for kind in ModelType::ALL {
            if kind == ModelType::Flexible {
                continue;
            }
            let root = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../../xinference/model")
                .join(kind.dir_name())
                .join("models");
            for entry in std::fs::read_dir(root).unwrap() {
                let file = entry.unwrap().path();
                if file.extension().is_none_or(|e| e != "json") {
                    continue;
                }
                let name = file.file_stem().unwrap().to_str().unwrap();
                assert!(valid_name(name));
                let rows = checked(
                    name,
                    serde_json::from_slice(&std::fs::read(&file).unwrap()).unwrap(),
                )
                .unwrap();
                validate_catalog_records(kind, &rows).unwrap_or_else(|e| panic!("{name}: {e}"));
            }
        }
    }
}
