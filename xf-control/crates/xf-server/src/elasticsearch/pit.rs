use super::*;
const ES_PIT_KEEP_ALIVE: &str = "1m";
const ES_SEARCH_AFTER_BATCH_SIZE: usize = 5000;
const ES_MAX_SEARCH_AFTER_REQUESTS: usize = 10;

struct Pit {
    client: EsLogClient,
    base: String,
    id: String,
}

impl Drop for Pit {
    fn drop(&mut self) {
        if self.id.is_empty() {
            return;
        }
        // Cancellation drops the search future. Release the latest PIT id
        // outside that future; ES keep_alive also covers runtime shutdown.
        if let Ok(runtime) = tokio::runtime::Handle::try_current() {
            let client = self.client.clone();
            let base = std::mem::take(&mut self.base);
            let id = std::mem::take(&mut self.id);
            runtime.spawn(async move {
                client.close_pit(&base, &id, "cancelled").await;
            });
        }
    }
}

impl EsLogClient {
    pub async fn search_es_page(
        &self,
        query: &Value,
        page_from: usize,
        size: usize,
        index: &str,
        source: Option<Value>,
        context: &str,
    ) -> Result<(Vec<Value>, u64), EsClientError> {
        let base_url = self.ensure_configured()?;
        let pit_url = format!("{base_url}/{index}/_pit");
        let pit_resp = self
            .apply_auth(
                self.http()?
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
        let pit_id = pit_data
            .get("id")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        if pit_id.is_empty() {
            tracing::error!(context, "ES PIT open returned no id");
            return Err(EsClientError::UpstreamFailed);
        }

        let mut pit = Pit {
            client: self.clone(),
            base: base_url.into(),
            id: pit_id,
        };
        let result = self
            .search_es_page_with_pit(
                base_url,
                &mut pit.id,
                query,
                page_from,
                size,
                source,
                context,
            )
            .await;

        self.close_pit(base_url, &pit.id, context).await;
        pit.id.clear();
        result
    }

    async fn close_pit(&self, base_url: &str, pit_id: &str, context: &str) {
        let url = format!("{base_url}/_pit");
        let Ok(http) = self.http() else { return };
        match self
            .apply_auth(http.delete(&url).json(&json!({ "id": pit_id })))
            .send()
            .await
        {
            Ok(resp) if resp.status() != StatusCode::OK => {
                let status = resp.status().as_u16();
                tracing::warn!(context, status, "ES PIT close failed");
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
            .apply_auth(self.http()?.post(&url).json(&body))
            .send()
            .await
            .map_err(|err| {
                tracing::error!(context, error = %err, "ES connection error or timeout");
                EsClientError::ConnectionFailed
            })?;
        let data = Self::read_json_response(resp, context, "search").await?;
        if let Some(next_pit) = data
            .get("pit_id")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            *pit_id = next_pit.to_string();
        }
        validate_hits(&data, body["_source"] != false)?;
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
        let total = get_es_total(&count_data)?;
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
