use super::*;
use http_body::{Body as HttpBody, Frame, SizeHint};
use std::{
    pin::Pin,
    task::{Context, Poll},
};
use tokio::{runtime::Handle, task::JoinHandle};

pub(super) struct Outcome {
    config: ModelRequestLogConfig,
    pub base: Value,
    start: Instant,
    pub status: StatusCode,
    pub stream: bool,
}
impl Outcome {
    pub fn new(config: ModelRequestLogConfig, base: Value, start: Instant) -> Self {
        Self {
            config,
            base,
            start,
            status: StatusCode::from_u16(499).unwrap(),
            stream: false,
        }
    }
    pub fn finish(&mut self, outcome: &str) -> Option<JoinHandle<()>> {
        if self.base.is_null() {
            return None;
        }
        let mut event = self.base.take();
        let completed = outcome == "completed";
        let ok = self.status.as_u16() < 400 && completed;
        stamp(
            &mut event,
            if ok {
                "model_request_finished"
            } else {
                "model_request_failed"
            },
            ok,
        );
        event["status_code"] = json!(self.status.as_u16());
        event["success"] = json!(ok);
        event["stream"] = json!(self.stream);
        event["elapsed_ms"] = json!((self.start.elapsed().as_secs_f64() * 1e6).round() / 1000.);
        if self.stream {
            event["stream_completed"] = json!(completed);
            event["http_success"] = json!(self.status.as_u16() < 400);
            event["stream_outcome"] = json!(outcome);
            if !completed {
                event["failure_origin"] = json!(if outcome == "client_disconnected" {
                    "client"
                } else {
                    "upstream"
                });
            }
        }
        if !ok {
            event["error"] = if completed {
                json!({"type":"HTTPError","message":self.status.canonical_reason().unwrap_or("Request failed")})
            } else {
                json!({"type":outcome,"message":outcome})
            };
        }
        let cfg = self.config.clone();
        Some(
            Handle::try_current()
                .ok()?
                .spawn_blocking(move || write(&cfg, &event)),
        )
    }
}
impl Drop for Outcome {
    fn drop(&mut self) {
        self.finish(if self.stream {
            "client_disconnected"
        } else {
            "cancelled"
        });
    }
}

pub(super) struct Observed {
    pub body: Body,
    pub terminal: Outcome,
    pub sse: bool,
}

// Axum SSE and v420_sse emit a complete event per frame. Never retain output.
fn error_event(bytes: &bytes::Bytes) -> bool {
    let Ok(text) = std::str::from_utf8(bytes) else {
        return false;
    };
    text.lines().any(|line| {
        if let Some(name) = line.strip_prefix("event:") {
            return matches!(name.trim(), "error" | "response.failed");
        }
        let Some(data) = line.strip_prefix("data:") else {
            return false;
        };
        if !data.contains("\"error\"") && !data.contains("response.failed") {
            return false;
        }
        serde_json::from_str::<Value>(data).is_ok_and(|v| {
            !v["error"].is_null() || v["type"] == "error" || v["type"] == "response.failed"
        })
    })
}
impl HttpBody for Observed {
    type Data = bytes::Bytes;
    type Error = axum::Error;
    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        let result = Pin::new(&mut self.body).poll_frame(cx);
        match &result {
            Poll::Ready(Some(Err(_))) => {
                self.terminal.finish("failed");
            }
            Poll::Ready(None) => {
                self.terminal.finish("completed");
            }
            Poll::Ready(Some(Ok(frame)))
                if self.sse && frame.data_ref().is_some_and(error_event) =>
            {
                self.terminal.finish("failed");
            }
            Poll::Ready(Some(Ok(_))) if self.body.is_end_stream() => {
                self.terminal.finish("completed");
            }
            _ => {}
        }
        result
    }
    fn size_hint(&self) -> SizeHint {
        self.body.size_hint()
    }
    fn is_end_stream(&self) -> bool {
        self.body.is_end_stream()
    }
}
