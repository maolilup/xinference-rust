use std::fmt;

use serde::Serialize;

pub const DEFAULT_ES_INDEX: &str = "xinference-logs-*";
pub const DEFAULT_AUDIT_ES_INDEX: &str = "xinference-audit-*";
pub const DEFAULT_MODEL_REQUEST_ES_INDEX: &str = "xinference-model-request-*";
pub const DEFAULT_ES_TIMEOUT_SECS: u64 = 10;

/// Centralized Elasticsearch log-center configuration matching upstream 4.3.0 (`admin.py`).
#[derive(Clone, PartialEq, Eq, Serialize)]
pub struct ElasticsearchConfig {
    pub url: String,
    pub index: String,
    pub audit_index: String,
    pub model_request_index: String,
    /// `ApiKey <token>` or `username:password`. Never serialized to avoid credential leaks.
    #[serde(skip_serializing)]
    pub auth: String,
}

impl fmt::Debug for ElasticsearchConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ElasticsearchConfig")
            .field("url", &self.url)
            .field("index", &self.index)
            .field("model_request_index", &self.model_request_index)
            .field(
                "auth",
                &if self.auth.is_empty() {
                    ""
                } else {
                    "<redacted>"
                },
            )
            .finish()
    }
}

impl Default for ElasticsearchConfig {
    fn default() -> Self {
        Self {
            url: String::new(),
            index: DEFAULT_ES_INDEX.to_string(),
            audit_index: DEFAULT_AUDIT_ES_INDEX.into(),
            model_request_index: DEFAULT_MODEL_REQUEST_ES_INDEX.to_string(),
            auth: String::new(),
        }
    }
}

impl ElasticsearchConfig {
    pub(crate) fn from_lookup(mut lookup: impl FnMut(&str) -> Option<String>) -> Self {
        let url = lookup("XINFERENCE_ES_URL").unwrap_or_default();
        let index = lookup("XINFERENCE_ES_INDEX")
            .filter(|v| !v.trim().is_empty())
            .unwrap_or_else(|| DEFAULT_ES_INDEX.to_string());
        let model_request_index = lookup("XINFERENCE_MODEL_REQUEST_ES_INDEX")
            .filter(|v| !v.trim().is_empty())
            .unwrap_or_else(|| DEFAULT_MODEL_REQUEST_ES_INDEX.to_string());
        let auth = lookup("XINFERENCE_ES_AUTH").unwrap_or_default();
        Self {
            url,
            index,
            model_request_index,
            audit_index: lookup("XINFERENCE_AUDIT_ES_INDEX")
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| DEFAULT_AUDIT_ES_INDEX.into()),
            auth,
        }
    }

    pub fn is_enabled(&self) -> bool {
        !self.url.is_empty()
    }

    pub fn base_url(&self) -> &str {
        self.url.trim_end_matches('/')
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    #[test]
    fn defaults_when_env_unset() {
        let cfg = ElasticsearchConfig::from_lookup(|_| None);
        assert!(!cfg.is_enabled());
        assert_eq!(cfg.url, "");
        assert_eq!(cfg.index, DEFAULT_ES_INDEX);
        assert_eq!(cfg.model_request_index, DEFAULT_MODEL_REQUEST_ES_INDEX);
        assert_eq!(cfg.auth, "");
    }

    #[test]
    fn reads_overrides_and_redacts_auth_in_debug() {
        let env = HashMap::from([
            ("XINFERENCE_ES_URL", "http://127.0.0.1:9200/"),
            ("XINFERENCE_ES_INDEX", "custom-logs-*"),
            ("XINFERENCE_MODEL_REQUEST_ES_INDEX", "custom-req-*"),
            ("XINFERENCE_ES_AUTH", "ApiKey secret-token"),
        ]);
        let cfg = ElasticsearchConfig::from_lookup(|k| env.get(k).map(|v| (*v).to_string()));
        assert!(cfg.is_enabled());
        assert_eq!(cfg.base_url(), "http://127.0.0.1:9200");
        assert_eq!(cfg.index, "custom-logs-*");
        assert_eq!(cfg.model_request_index, "custom-req-*");
        assert_eq!(cfg.auth, "ApiKey secret-token");
        let debug_str = format!("{cfg:?}");
        assert!(!debug_str.contains("secret-token"));
        assert!(debug_str.contains("<redacted>"));
    }
}
