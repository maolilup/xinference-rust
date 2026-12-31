mod request;
mod transport;
mod worker;

use std::time::Duration;

use axum::{middleware, Router};
use opentelemetry::{metrics::MeterProvider, trace::TracerProvider};
use opentelemetry_sdk::{
    metrics::{periodic_reader_with_async_runtime::PeriodicReader, SdkMeterProvider},
    runtime::Tokio,
    trace::{
        span_processor_with_async_runtime::BatchSpanProcessor, BatchConfigBuilder, Sampler,
        SdkTracerProvider,
    },
    Resource,
};
use xf_store::{settings::OtelOptions, SystemSettingsStore};

pub(super) struct Export {
    traces: SdkTracerProvider,
    metrics: SdkMeterProvider,
    sampler: tokio::task::JoinHandle<()>,
}

impl Export {
    pub(super) fn start(settings: &SystemSettingsStore, addr: &str) -> Option<Self> {
        let o = settings.otel_runtime();
        if !o.enable_otel {
            return None;
        }
        match Self::new(&o, addr) {
            Ok(export) => {
                settings.mark_otel_initialized();
                Some(export)
            }
            Err(_) => {
                // SDK errors may contain collector URLs or auth metadata.
                tracing::warn!("OpenTelemetry initialization failed; check endpoint and protocol");
                None
            }
        }
    }

    fn new(o: &OtelOptions, addr: &str) -> anyhow::Result<Self> {
        let (spans, metrics) = transport::exporters(o)?;
        let resource = Resource::builder_empty()
            .with_service_name("xinference")
            .build();
        let ms = |v: u32| Duration::from_millis(v.into());
        let batch = BatchConfigBuilder::default()
            .with_scheduled_delay(ms(o.otel_batch_export_schedule_delay))
            .with_max_queue_size(o.otel_max_queue_size as usize)
            .with_max_export_batch_size(o.otel_max_export_batch_size as usize)
            .with_max_export_timeout(ms(o.otel_batch_export_timeout))
            .build();
        let processor = BatchSpanProcessor::builder(spans, Tokio)
            .with_batch_config(batch)
            .build();
        let traces = SdkTracerProvider::builder()
            .with_resource(resource.clone())
            .with_sampler(Sampler::TraceIdRatioBased(o.otel_sampling_rate))
            .with_span_processor(processor)
            .build();
        let interval = ms(o.otel_metric_export_interval);
        let reader = PeriodicReader::builder(metrics, Tokio)
            .with_interval(interval)
            .with_timeout(ms(o.otel_metric_export_timeout))
            .build();
        let metrics = SdkMeterProvider::builder()
            .with_resource(resource)
            .with_reader(reader)
            .build();
        let sampler = worker::sample(
            metrics.meter("xinference.worker"),
            addr.to_owned(),
            interval,
        );
        Ok(Self {
            traces,
            metrics,
            sampler,
        })
    }

    pub(super) fn instrument(&self, app: Router) -> Router {
        let state = request::Signals::new(
            self.traces.tracer("xinference.api"),
            self.metrics.meter("xinference.api"),
        );
        app.layer(middleware::from_fn_with_state(state, request::observe))
    }

    pub(super) async fn shutdown(self) {
        self.sampler.abort();
        let _ = self.sampler.await;
        // Keep Tokio available while the SDK drains pending HTTP/gRPC requests.
        let traces = tokio::task::spawn_blocking(move || self.traces.shutdown());
        let metrics = tokio::task::spawn_blocking(move || self.metrics.shutdown());
        let (a, b) = tokio::join!(traces, metrics);
        if !matches!(a, Ok(Ok(()))) || !matches!(b, Ok(Ok(()))) {
            tracing::warn!("OpenTelemetry shutdown could not flush all signals");
        }
    }
}
