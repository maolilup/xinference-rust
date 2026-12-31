use reqwest::Url;

use super::invalid;
use crate::RegistryError;

#[derive(Debug)]
pub struct HubReference {
    pub repo_id: String,
    pub revision: Option<String>,
    pub file: Option<String>,
}

fn repo_part(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 96
        && !value.starts_with(['.', '-'])
        && !value.ends_with(['.', '-'])
        && !value.contains("..")
        && value
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || b"._-".contains(&c))
}

pub(super) fn file_segment(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 255
        && value != "."
        && value != ".."
        && !value
            .chars()
            .any(|c| c.is_control() || ":\\?#%".contains(c))
}

impl HubReference {
    pub fn parse(input: &str) -> Result<Self, RegistryError> {
        let input = input.trim();
        if input.len() > 1024 {
            return Err(invalid("Model Hub reference is too long"));
        }
        if !input.starts_with("https://") {
            let (owner, name) = input.split_once('/').ok_or_else(bad_repo)?;
            return Self::new(owner, name, None, None);
        }
        if input.contains(['?', '#', '%']) || input.contains("/../") {
            return Err(bad_repo());
        }
        let url = Url::parse(input).map_err(|_| bad_repo())?;
        if url.host_str() != Some("huggingface.co")
            || url.port().is_some()
            || !url.username().is_empty()
            || url.password().is_some()
        {
            return Err(bad_repo());
        }
        let parts: Vec<_> = url
            .path()
            .trim_end_matches('/')
            .trim_start_matches('/')
            .split('/')
            .collect();
        match parts.as_slice() {
            [owner, name] => Self::new(owner, name, None, None),
            [owner, name, "tree", revision] => Self::new(owner, name, Some(revision), None),
            [owner, name, "blob" | "resolve", revision, file @ ..]
                if !file.is_empty() && file.iter().all(|part| file_segment(part)) =>
            {
                Self::new(owner, name, Some(revision), Some(file.join("/")))
            }
            _ => Err(bad_repo()),
        }
    }

    fn new(
        owner: &str,
        name: &str,
        revision: Option<&str>,
        file: Option<String>,
    ) -> Result<Self, RegistryError> {
        if !repo_part(owner) || !repo_part(name) || name.ends_with(".git") {
            return Err(bad_repo());
        }
        if revision.is_some_and(|v| !repo_part(v)) {
            return Err(invalid("Unsupported Hub branch or revision"));
        }
        Ok(Self {
            repo_id: format!("{owner}/{name}"),
            revision: revision.map(str::to_owned),
            file,
        })
    }
}

fn bad_repo() -> RegistryError {
    invalid("Enter an owner/repo ID or an official model link for the selected Hub")
}
