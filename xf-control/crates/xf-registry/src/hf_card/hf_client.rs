use std::time::Duration;

use reqwest::{redirect::Policy, Client, Url};
use serde_json::Value;

use super::{invalid, HubReference, RegistryError};

const MAX_DOCUMENT: usize = 2 * 1024 * 1024;
const MAX_FILES: usize = 25_000;
const HTTP_TIMEOUT: Duration = Duration::from_secs(12);

pub(super) struct HubRepository {
    pub sha: String,
    pub files: Vec<String>,
    pub gguf: Value,
    pub language: Value,
    pub parameter_count: Option<u64>,
    pub pipeline_tag: Option<String>,
}

impl HubRepository {
    pub(super) fn parse(value: &Value) -> Result<Self, RegistryError> {
        let sha = value["sha"]
            .as_str()
            .filter(|s| s.len() == 40 && s.bytes().all(|c| c.is_ascii_hexdigit()))
            .ok_or_else(|| invalid("No immutable Hugging Face revision available"))?;
        let files = value["siblings"]
            .as_array()
            .filter(|f| f.len() <= MAX_FILES)
            .ok_or_else(|| invalid("Missing or oversized repository file list"))?
            .iter()
            .filter_map(|s| s["rfilename"].as_str().map(str::to_owned))
            .collect();
        Ok(Self {
            sha: sha.into(),
            files,
            gguf: value["gguf"].clone(),
            language: value["cardData"]["language"].clone(),
            parameter_count: value["safetensors"]["total"].as_u64(),
            pipeline_tag: value["pipeline_tag"].as_str().map(str::to_owned),
        })
    }

    pub(super) fn has(&self, name: &str) -> bool {
        self.files.iter().any(|f| f == name)
    }
}

pub(super) struct HfClient(Client);

fn unavailable(error: reqwest::Error) -> RegistryError {
    let detail = if error.is_timeout() {
        "Hugging Face metadata request timed out"
    } else if error.is_connect() {
        "Cannot connect to Hugging Face. Check the server network and proxy."
    } else {
        "Could not read public Hugging Face metadata"
    };
    RegistryError::UpstreamFetch(detail.into())
}

impl HfClient {
    pub(super) fn new() -> Result<Self, RegistryError> {
        let policy = Policy::custom(|attempt| {
            let url = attempt.url();
            if attempt.previous().len() < 3
                && url.scheme() == "https"
                && url.host_str() == Some("huggingface.co")
                && url.port().is_none()
                && url.username().is_empty()
                && url.password().is_none()
            {
                attempt.follow()
            } else {
                attempt.stop()
            }
        });
        Client::builder()
            .timeout(HTTP_TIMEOUT)
            .redirect(policy)
            .user_agent("xf-server/hf-card")
            .build()
            .map(Self)
            .map_err(unavailable)
    }

    async fn get(&self, parts: &[&str]) -> Result<Vec<u8>, RegistryError> {
        let mut url = Url::parse("https://huggingface.co/").unwrap();
        url.path_segments_mut().unwrap().clear().extend(parts);
        let mut response = self.0.get(url).send().await.map_err(unavailable)?;
        match response.status().as_u16() {
            200 => (),
            401 | 403 | 404 => {
                return Err(invalid(
                    "Repository, revision or file not publicly accessible",
                ))
            }
            code => {
                return Err(RegistryError::UpstreamFetch(format!(
                    "Hugging Face HTTP {code}"
                )))
            }
        }
        let mut data = Vec::new();
        while let Some(chunk) = response.chunk().await.map_err(unavailable)? {
            if chunk.len() > MAX_DOCUMENT - data.len() {
                return Err(invalid("Hugging Face metadata exceeds 2 MiB"));
            }
            data.extend_from_slice(&chunk);
        }
        Ok(data)
    }

    pub(super) async fn inspect(&self, r: &HubReference) -> Result<HubRepository, RegistryError> {
        let mut path = vec!["api", "models"];
        path.extend(r.repo_id.split('/'));
        if let Some(rev) = &r.revision {
            path.extend(["revision", rev.as_str()]);
        }
        let value: Value = serde_json::from_slice(&self.get(&path).await?)
            .map_err(|_| invalid("Invalid Hugging Face response"))?;
        let repo = HubRepository::parse(&value)?;
        if r.revision.as_ref().is_some_and(|rev| {
            rev.len() == 40
                && rev.bytes().all(|c| c.is_ascii_hexdigit())
                && !rev.eq_ignore_ascii_case(&repo.sha)
        }) {
            return Err(invalid("Revision changed while reading repository"));
        }
        Ok(repo)
    }

    pub(super) async fn text(
        &self,
        r: &HubReference,
        repo: &HubRepository,
        file: &str,
    ) -> Result<Option<String>, RegistryError> {
        if !repo.has(file) {
            return Ok(None);
        }
        let mut path: Vec<_> = r.repo_id.split('/').collect();
        path.extend(["raw", &repo.sha]);
        path.extend(file.split('/'));
        String::from_utf8(self.get(&path).await?)
            .map(Some)
            .map_err(|_| invalid("Expected UTF-8 metadata"))
    }

    pub(super) async fn config(
        &self,
        r: &HubReference,
        repo: &HubRepository,
        file: &str,
    ) -> Result<Value, RegistryError> {
        match self.text(r, repo, file).await? {
            Some(text) => serde_json::from_str(&text)
                .map_err(|_| invalid("Invalid repository configuration JSON")),
            None => Ok(Value::Null),
        }
    }
}
