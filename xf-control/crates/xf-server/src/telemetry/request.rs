use axum::{
    body::{Body, Bytes},
    extract::{MatchedPath, Request, State},
    middleware::Next,
    response::Response,
};
use http_body::{Body as HttpBody, Frame, SizeHint};
use opentelemetry::{
    metrics::{Counter, Histogram, Meter},
    trace::{Span, SpanKind, Status, Tracer},
    KeyValue,
};
use opentelemetry_sdk::trace::{SdkTracer, Span as SdkSpan};
use std::{
    pin::Pin,
    task::{Context, Poll},
    time::Instant,
};

#[derive(Clone)]
pub(super) struct Signals {
    tracer: SdkTracer,
    duration: Histogram<f64>,
    requests: Counter<u64>,
}

impl Signals {
    pub(super) fn new(tracer: SdkTracer, meter: Meter) -> Self {
        Self {
            tracer,
            duration: meter
                .f64_histogram("http.server.request.duration")
                .with_unit("s")
                .build(),
            requests: meter.u64_counter("xinference.api.requests").build(),
        }
    }
}

pub(super) async fn observe(State(signals): State<Signals>, req: Request, next: Next) -> Response {
    // Never include concrete paths, query strings, request bodies or headers.
    let route = req
        .extensions()
        .get::<MatchedPath>()
        .map(|p| p.as_str())
        .unwrap_or("unmatched")
        .to_owned();
    let method = match req.method().as_str() {
        m @ ("POST" | "GET" | "DELETE" | "PUT" | "PATCH" | "OPTIONS" | "HEAD") => m.to_owned(),
        _ => "_OTHER".to_owned(),
    };
    let attrs = vec![
        KeyValue::new("http.request.method", method.clone()),
        KeyValue::new("http.route", route.clone()),
    ];
    let span = signals
        .tracer
        .span_builder(format!("{method} {route}"))
        .with_kind(SpanKind::Server)
        .with_attributes(attrs.clone())
        .start(&signals.tracer);
    let mut timer = Timer {
        signals,
        span,
        attrs,
        start: Instant::now(),
        complete: false,
    };
    let response = next.run(req).await;
    let status = response.status();
    let code = KeyValue::new("http.response.status_code", i64::from(status.as_u16()));
    timer.span.set_attribute(code.clone());
    timer.attrs.push(code);
    if status.is_server_error() {
        timer.span.set_status(Status::error("server error"));
    }
    response.map(|inner| {
        timer.complete = inner.is_end_stream();
        Body::new(MeasuredBody { inner, timer })
    })
}

struct Timer {
    signals: Signals,
    span: SdkSpan,
    attrs: Vec<KeyValue>,
    start: Instant,
    complete: bool,
}

impl Drop for Timer {
    fn drop(&mut self) {
        if !self.complete {
            self.span.set_status(Status::error("response interrupted"));
        }
        self.signals
            .duration
            .record(self.start.elapsed().as_secs_f64(), &self.attrs);
        self.signals.requests.add(1, &self.attrs);
        self.span.end();
    }
}

// Time the stream through completion or disconnect. Preserve trailers and backpressure.
struct MeasuredBody {
    inner: Body,
    timer: Timer,
}
impl HttpBody for MeasuredBody {
    type Data = Bytes;
    type Error = axum::Error;
    fn is_end_stream(&self) -> bool {
        self.inner.is_end_stream()
    }
    fn size_hint(&self) -> SizeHint {
        self.inner.size_hint()
    }
    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, axum::Error>>> {
        let result = Pin::new(&mut self.inner).poll_frame(cx);
        if let Poll::Ready(frame) = &result {
            self.timer.complete =
                frame.is_none() || (matches!(frame, Some(Ok(_))) && self.inner.is_end_stream());
        }
        result
    }
}
