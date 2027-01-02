use std::time::Duration;

use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use reqwest::RequestBuilder;
use serde_json::{json, Value};
use xf_config::{ElasticsearchConfig, DEFAULT_ES_TIMEOUT_SECS};

mod pit;
pub(crate) enum EsClientError {
    Unavailable,
    NotConfigured,
    BadRequest(String),
    UpstreamFailed,
    ConnectionFailed,
}

impl EsClientError {
    pub fn into_response(self) -> Response {
        match self {
            Self::Unavailable => (
                StatusCode::BAD_GATEWAY,
                Json(json!({"detail":"Audit service unavailable"})),
            )
                .into_response(),
            Self::NotConfigured => (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(json!({ "detail": "Elasticsearch is not configured" })),
            )
                .into_response(),
            Self::BadRequest(detail) => {
                (StatusCode::BAD_REQUEST, Json(json!({ "detail": detail }))).into_response()
            }
            Self::UpstreamFailed => (
                StatusCode::BAD_GATEWAY,
                Json(json!({ "detail": "Elasticsearch query failed" })),
            )
                .into_response(),
            Self::ConnectionFailed => (
                StatusCode::BAD_GATEWAY,
                Json(json!({ "detail": "Failed to connect to Elasticsearch or query timed out" })),
            )
                .into_response(),
        }
    }
}

#[derive(Clone)]
pub(crate) struct EsLogClient {
    config: ElasticsearchConfig,
    http: Option<reqwest::Client>,
}

impl EsLogClient {
    pub fn new(config: ElasticsearchConfig) -> Self {
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(DEFAULT_ES_TIMEOUT_SECS))
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .map_err(|_| tracing::error!("Unable to initialize Elasticsearch client"))
            .ok();
        Self { config, http }
    }

    pub fn config(&self) -> &ElasticsearchConfig {
        &self.config
    }

    pub fn ensure_configured(&self) -> Result<&str, EsClientError> {
        if !self.config.is_enabled() {
            return Err(EsClientError::NotConfigured);
        }
        Ok(self.config.base_url())
    }

    fn http(&self) -> Result<&reqwest::Client, EsClientError> {
        self.http.as_ref().ok_or(EsClientError::ConnectionFailed)
    }

    pub async fn field_caps(&self, fields: &str) -> Result<Value, EsClientError> {
        let base = self.ensure_configured()?;
        let url = format!("{base}/{}/_field_caps", self.config.audit_index);
        let resp = self
            .apply_auth(
                self.http()?
                    .post(url)
                    .query(&[("fields", fields), ("include_unmapped", "true")]),
            )
            .send()
            .await
            .map_err(|_| EsClientError::ConnectionFailed)?;
        Self::read_json_response(resp, "audit", "field caps").await
    }

    fn apply_auth(&self, req: RequestBuilder) -> RequestBuilder {
        let req = req.header("Content-Type", "application/json");
        let auth = &self.config.auth;
        if auth.is_empty() {
            return req;
        }
        if auth.starts_with("ApiKey ") {
            return req.header("Authorization", auth);
        }
        if let Some((user, pass)) = auth.split_once(':') {
            return req.basic_auth(user, Some(pass));
        }
        req
    }

    async fn read_json_response(
        resp: reqwest::Response,
        context: &str,
        operation: &str,
    ) -> Result<Value, EsClientError> {
        let status = resp.status();
        if status != StatusCode::OK {
            tracing::error!(
                context,
                operation,
                status = status.as_u16(),
                "Elasticsearch request failed"
            );
            return Err(EsClientError::UpstreamFailed);
        }
        let data = resp.json::<Value>().await.map_err(|err| {
            tracing::error!(context, operation, error = %err, "Failed to parse Elasticsearch JSON");
            EsClientError::UpstreamFailed
        })?;
        if !data.is_object()
            || data["timed_out"] == true
            || data["_shards"]["failed"].as_u64().unwrap_or(0) > 0
        {
            return Err(EsClientError::UpstreamFailed);
        }
        Ok(data)
    }

    pub async fn post_search(
        &self,
        index: &str,
        body: &Value,
        context: &str,
    ) -> Result<Value, EsClientError> {
        let base_url = self.ensure_configured()?;
        let url = format!("{base_url}/{index}/_search");
        let resp = self
            .apply_auth(self.http()?.post(&url).json(body))
            .send()
            .await
            .map_err(|err| {
                tracing::error!(context, error = %err, "ES connection error or timeout");
                EsClientError::ConnectionFailed
            })?;
        let data = Self::read_json_response(resp, context, "search").await?;
        if body.get("aggs").is_none() {
            validate_hits(&data, true)?;
        }
        Ok(data)
    }

    /// Used by `list_log_nodes`: non-200 returns `Ok(None)` so the caller can fall back to the next field.
    pub async fn post_search_optional(
        &self,
        index: &str,
        body: &Value,
    ) -> Result<Option<Value>, EsClientError> {
        let base_url = self.ensure_configured()?;
        let url = format!("{base_url}/{index}/_search");
        let resp = self
            .apply_auth(self.http()?.post(&url).json(body))
            .send()
            .await
            .map_err(|err| {
                tracing::error!(error = %err, "ES connection error or timeout");
                EsClientError::ConnectionFailed
            })?;
        if resp.status() != StatusCode::OK {
            return Ok(None);
        }
        let data = Self::read_json_response(resp, "log nodes", "aggregate").await?;
        let buckets = data
            .pointer("/aggregations/nodes/buckets")
            .and_then(Value::as_array)
            .ok_or(EsClientError::UpstreamFailed)?;
        if buckets.iter().any(|b| b.get("key").is_none()) {
            return Err(EsClientError::UpstreamFailed);
        }
        Ok(Some(data))
    }
}
pub(crate) fn get_es_total(data: &Value) -> Result<u64, EsClientError> {
    let total = &data["hits"]["total"];
    total
        .as_u64()
        .or_else(|| total["value"].as_u64())
        .ok_or(EsClientError::UpstreamFailed)
}

fn validate_hits(data: &Value, source: bool) -> Result<(), EsClientError> {
    let hits = data
        .pointer("/hits/hits")
        .and_then(Value::as_array)
        .ok_or(EsClientError::UpstreamFailed)?;
    if source && hits.iter().any(|h| !h["_source"].is_object()) {
        return Err(EsClientError::UpstreamFailed);
    }
    Ok(())
}

#[cfg(test)]
#[test]
fn log_followup_client_init_failure_is_not_replaced() {
    let es = EsLogClient {
        config: ElasticsearchConfig::default(),
        http: None,
    };
    assert!(matches!(es.http(), Err(EsClientError::ConnectionFailed)));
}
