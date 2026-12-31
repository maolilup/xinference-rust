use std::collections::HashMap;
use std::time::Duration;

use anyhow::{ensure, Result};
use opentelemetry_otlp::{
    MetricExporter, Protocol, SpanExporter, WithExportConfig, WithHttpConfig, WithTonicConfig,
};
use tonic::metadata::MetadataMap;
use tonic::transport::ClientTlsConfig;
use xf_store::settings::OtelOptions;

fn endpoint(o: &OtelOptions, custom: &str, signal: &str) -> Result<String> {
    let value = if !custom.is_empty() {
        custom.to_owned()
    } else if o.otel_exporter_otlp_protocol == "grpc" {
        o.otlp_base_endpoint.clone()
    } else {
        format!("{}/v1/{signal}", o.otlp_base_endpoint)
    };
    let url = reqwest::Url::parse(&value)?;
    ensure!(
        matches!(url.scheme(), "http" | "https")
            && url.has_host()
            && url.username().is_empty()
            && url.password().is_none()
            && url.fragment().is_none(),
        "invalid OTLP endpoint"
    );
    Ok(value)
}

pub(super) fn exporters(o: &OtelOptions) -> Result<(SpanExporter, MetricExporter)> {
    let traces = endpoint(o, &o.otlp_trace_endpoint, "traces")?;
    let metrics = endpoint(o, &o.otlp_metric_endpoint, "metrics")?;
    let span_timeout = Duration::from_millis(o.otel_batch_export_timeout.into());
    let metric_timeout = Duration::from_millis(o.otel_metric_export_timeout.into());
    let mut headers = HashMap::new();
    if !o.otlp_api_key.is_empty() {
        let bearer = format!("Bearer {}", o.otlp_api_key);
        reqwest::header::HeaderValue::from_str(&bearer)?;
        headers.insert("authorization".to_string(), bearer);
    }
    if o.otel_exporter_otlp_protocol == "grpc" {
        let mut metadata = MetadataMap::new();
        if let Some(value) = headers.get("authorization") {
            metadata.insert("authorization", value.parse()?);
        }
        let mut spans = SpanExporter::builder()
            .with_tonic()
            .with_timeout(span_timeout)
            .with_metadata(metadata.clone());
        let mut gauges = MetricExporter::builder()
            .with_tonic()
            .with_timeout(metric_timeout)
            .with_metadata(metadata);
        if traces.starts_with("https://") {
            spans = spans.with_tls_config(ClientTlsConfig::new().with_webpki_roots());
        }
        if metrics.starts_with("https://") {
            gauges = gauges.with_tls_config(ClientTlsConfig::new().with_webpki_roots());
        }
        return Ok((
            spans.with_endpoint(traces).build()?,
            gauges.with_endpoint(metrics).build()?,
        ));
    }
    let client = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .build()?;
    let spans = SpanExporter::builder()
        .with_http()
        .with_http_client(client.clone())
        .with_protocol(Protocol::HttpBinary)
        .with_endpoint(traces)
        .with_timeout(span_timeout)
        .with_headers(headers.clone())
        .build()?;
    let metrics = MetricExporter::builder()
        .with_http()
        .with_http_client(client)
        .with_protocol(Protocol::HttpBinary)
        .with_endpoint(metrics)
        .with_timeout(metric_timeout)
        .with_headers(headers)
        .build()?;
    Ok((spans, metrics))
}
