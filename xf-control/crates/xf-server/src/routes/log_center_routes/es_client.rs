use std::time::Duration;

use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use reqwest::RequestBuilder;
use serde_json::{json, Value};
use xf_config::{ElasticsearchConfig, DEFAULT_ES_TIMEOUT_SECS};

const ES_PIT_KEEP_ALIVE: &str = "1m";
const ES_SEARCH_AFTER_BATCH_SIZE: usize = 5000;
const ES_MAX_SEARCH_AFTER_REQUESTS: usize = 10;

pub enum EsClientError {
    NotConfigured,
    BadRequest(String),
    UpstreamFailed,
    ConnectionFailed,
}

impl EsClientError {
    pub fn into_response(self) -> Response {
        match self {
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

pub struct EsLogClient {
    config: ElasticsearchConfig,
    http: reqwest::Client,
}

impl EsLogClient {
    pub fn new(config: ElasticsearchConfig) -> Self {
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(DEFAULT_ES_TIMEOUT_SECS))
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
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
            let text = resp.text().await.unwrap_or_default();
            let truncated: String = text.chars().take(500).collect();
            tracing::error!(
                context,
                operation,
                status = status.as_u16(),
                body = %truncated,
                "Elasticsearch request failed"
            );
            return Err(EsClientError::UpstreamFailed);
        }
        resp.json::<Value>().await.map_err(|err| {
            tracing::error!(context, operation, error = %err, "Failed to parse Elasticsearch JSON");
            EsClientError::UpstreamFailed
        })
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
            .apply_auth(self.http.post(&url).json(body))
            .send()
            .await
            .map_err(|err| {
                tracing::error!(context, error = %err, "ES connection error or timeout");
                EsClientError::ConnectionFailed
            })?;
        Self::read_json_response(resp, context, "search").await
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
            .apply_auth(self.http.post(&url).json(body))
            .send()
            .await
            .map_err(|err| {
                tracing::error!(error = %err, "ES connection error or timeout");
                EsClientError::ConnectionFailed
            })?;
        if resp.status() != StatusCode::OK {
            return Ok(None);
        }
        match resp.json::<Value>().await {
            Ok(data) => Ok(Some(data)),
            Err(_) => Ok(None),
        }
    }

    pub async fn search_es_page(
        &self,
        query: &Value,
        page_from: usize,
        size: usize,
        source: Option<Value>,
        context: &str,
    ) -> Result<(Vec<Value>, u64), EsClientError> {
        let base_url = self.ensure_configured()?;
        let pit_url = format!("{base_url}/{}/_pit", self.config.index);
        let pit_resp = self
            .apply_auth(
                self.http
                    .post(&pit_url)
                    .query(&[("keep_alive", ES_PIT_KEEP_ALIVE)]),
            )
            .send()
            .await
            .map_err(|err| {
                tracing::error!(context, error = %err, "ES connection error or timeout");
                EsClientError::ConnectionFailed
            })?;
        let pit_data = Self::read_json_response(pit_resp, context, "PIT open").await?;
        let mut pit_id = pit_data
            .get("id")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        if pit_id.is_empty() {
            tracing::error!(context, "ES PIT open returned no id");
            return Err(EsClientError::UpstreamFailed);
        }

        let result = self
            .search_es_page_with_pit(base_url, &mut pit_id, query, page_from, size, source, context)
            .await;

        if !pit_id.is_empty() {
            self.close_pit(base_url, &pit_id, context).await;
        }
        result
    }

    async fn close_pit(&self, base_url: &str, pit_id: &str, context: &str) {
        let url = format!("{base_url}/_pit");
        match self
            .apply_auth(self.http.delete(&url).json(&json!({ "id": pit_id })))
            .send()
            .await
        {
            Ok(resp) if resp.status() != StatusCode::OK => {
                let status = resp.status().as_u16();
                let text = resp.text().await.unwrap_or_default();
                let truncated: String = text.chars().take(500).collect();
                tracing::warn!(context, status, body = %truncated, "ES PIT close failed");
            }
            Err(err) => {
                tracing::warn!(context, error = %err, "ES PIT close failed");
            }
            Ok(_) => {}
        }
    }

    async fn pit_search(
        &self,
        base_url: &str,
        pit_id: &mut String,
        mut body: Value,
        source: Option<&Value>,
        context: &str,
    ) -> Result<Value, EsClientError> {
        if let Some(obj) = body.as_object_mut() {
            obj.insert(
                "pit".to_string(),
                json!({ "id": pit_id.as_str(), "keep_alive": ES_PIT_KEEP_ALIVE }),
            );
            if let Some(src) = source {
                obj.insert("_source".to_string(), src.clone());
            }
        }
        let url = format!("{base_url}/_search");
        let resp = self
            .apply_auth(self.http.post(&url).json(&body))
            .send()
            .await
            .map_err(|err| {
                tracing::error!(context, error = %err, "ES connection error or timeout");
                EsClientError::ConnectionFailed
            })?;
        let data = Self::read_json_response(resp, context, "search").await?;
        if let Some(next_pit) = data.get("pit_id").and_then(Value::as_str).filter(|s| !s.is_empty()) {
            *pit_id = next_pit.to_string();
        }
        Ok(data)
    }

    #[allow(clippy::too_many_arguments)]
    async fn search_es_page_with_pit(
        &self,
        base_url: &str,
        pit_id: &mut String,
        query: &Value,
        page_from: usize,
        size: usize,
        source: Option<Value>,
        context: &str,
    ) -> Result<(Vec<Value>, u64), EsClientError> {
        let count_data = self
            .pit_search(
                base_url,
                pit_id,
                json!({
                    "query": query,
                    "size": 0,
                    "track_total_hits": true,
                    "_source": false,
                }),
                None,
                context,
            )
            .await?;
        let total = get_es_total(&count_data);
        if page_from as u64 >= total {
            return Ok((Vec::new(), total));
        }

        let remaining_from_start = (total - page_from as u64) as usize;
        let result_size = size.min(remaining_from_start);
        let reverse_offset = (total - (page_from + result_size) as u64) as usize;
        let ascending = reverse_offset < page_from;
        let mut remaining = if ascending { reverse_offset } else { page_from };
        let max_traversal_hits = ES_SEARCH_AFTER_BATCH_SIZE * ES_MAX_SEARCH_AFTER_REQUESTS;
        if remaining > max_traversal_hits {
            return Err(EsClientError::BadRequest(
                "Requested page is too far from either end of the result set; narrow the filters or time range"
                    .to_string(),
            ));
        }

        let order = if ascending { "asc" } else { "desc" };
        let sort = json!([
            {
                "@timestamp": {
                    "order": order,
                    "format": "strict_date_optional_time_nanos",
                    "numeric_type": "date_nanos",
                }
            },
            { "_shard_doc": order }
        ]);
        let mut search_after: Option<Value> = None;

        while remaining > 0 {
            let batch_size = remaining.min(ES_SEARCH_AFTER_BATCH_SIZE);
            let mut batch_body = json!({
                "query": query,
                "size": batch_size,
                "sort": sort,
                "track_total_hits": false,
                "_source": false,
            });
            if let Some(ref sa) = search_after {
                batch_body["search_after"] = sa.clone();
            }
            let batch_data = self
                .pit_search(base_url, pit_id, batch_body, None, context)
                .await?;
            let batch_hits = batch_data
                .get("hits")
                .and_then(|v| v.get("hits"))
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            if batch_hits.is_empty() {
                return Ok((Vec::new(), total));
            }
            let last_sort = batch_hits.last().and_then(|h| h.get("sort")).cloned();
            let Some(sa) = last_sort.filter(|v| v.as_array().is_some_and(|a| !a.is_empty())) else {
                tracing::error!(context, "ES search hit returned no sort values");
                return Err(EsClientError::UpstreamFailed);
            };
            search_after = Some(sa);
            remaining = remaining.saturating_sub(batch_hits.len());
            if batch_hits.len() < batch_size {
                return Ok((Vec::new(), total));
            }
        }

        let mut page_body = json!({
            "query": query,
            "size": result_size,
            "sort": sort,
            "track_total_hits": false,
        });
        if let Some(sa) = search_after {
            page_body["search_after"] = sa;
        }
        let page_data = self
            .pit_search(base_url, pit_id, page_body, source.as_ref(), context)
            .await?;
        let mut page_hits = page_data
            .get("hits")
            .and_then(|v| v.get("hits"))
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        if ascending {
            page_hits.reverse();
        }
        let sources = page_hits
            .into_iter()
            .filter_map(|mut hit| hit.get_mut("_source").map(Value::take))
            .collect();
        Ok((sources, total))
    }
}

pub fn get_es_total(data: &Value) -> u64 {
    let Some(total) = data.get("hits").and_then(|v| v.get("total")) else {
        return 0;
    };
    if let Some(n) = total.as_u64() {
        return n;
    }
    total
        .get("value")
        .and_then(Value::as_u64)
        .unwrap_or(0)
}
