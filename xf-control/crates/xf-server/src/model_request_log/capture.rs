//! Observe only frames the handler actually consumes. Never pre-read an upload.
use crate::multipart_parser::parse_multipart;
use axum::{
    body::{Body, Bytes},
    http::{header, HeaderMap},
};
use http_body::{Body as HttpBody, Frame, SizeHint};
use serde_json::{json, Value};
use std::{
    pin::Pin,
    sync::{Arc, Mutex},
    task::{Context, Poll},
};

type Buffer = Arc<Mutex<Option<Vec<u8>>>>;
pub(super) enum Capture {
    Omitted(Value),
    Bounded(usize, Buffer),
}

impl Capture {
    pub fn install(headers: &HeaderMap, body: &mut Body, limit: i64) -> Self {
        let Some(len) = headers
            .get(header::CONTENT_LENGTH)
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.parse::<usize>().ok())
        else {
            return Self::Omitted(json!({"reason":"unknown_size"}));
        };
        if limit >= 0 && len > limit as usize {
            return Self::Omitted(
                json!({"reason":"size_limit","size_bytes":len,"max_bytes":limit}),
            );
        }
        if !matches!(
            media(headers).as_str(),
            "application/x-www-form-urlencoded" | "multipart/form-data" | "application/json"
        ) && !media(headers).ends_with("+json")
        {
            return Self::Omitted(json!({"reason":"unsupported_content_type"}));
        }
        let data = Arc::new(Mutex::new(Some(Vec::new())));
        let inner = std::mem::replace(body, Body::empty());
        *body = Body::new(Tap {
            inner,
            len,
            data: data.clone(),
        });
        Self::Bounded(len, data)
    }
    pub fn decode(self, headers: &HeaderMap) -> (&'static str, Value) {
        let omitted = "request_body_omitted";
        let (len, data) = match self {
            Self::Omitted(reason) => return (omitted, reason),
            Self::Bounded(len, data) => (len, data),
        };
        let Some(bytes) = data
            .lock()
            .ok()
            .and_then(|mut b| b.take())
            .filter(|b| b.len() == len)
        else {
            return (omitted, json!({"reason":"capture_failed"}));
        };
        let mut value = match media(headers).as_str() {
            "multipart/form-data" => {
                let Ok(form) = parse_multipart(headers, &bytes) else {
                    return (omitted, json!({"reason":"capture_failed"}));
                };
                let mut out = json!({});
                for (name, values) in form.fields {
                    for value in values {
                        add(&mut out, &name, Value::String(value));
                    }
                }
                for (name, files) in form.files {
                    for file in files {
                        add(&mut out, &name, json!({"filename":file.filename}));
                    }
                }
                out
            }
            "application/x-www-form-urlencoded" => {
                let mut out = json!({});
                let Ok(mut url) = reqwest::Url::parse("http://localhost/") else {
                    unreachable!()
                };
                url.set_query(Some(&String::from_utf8_lossy(&bytes)));
                for (k, v) in url.query_pairs() {
                    add(&mut out, &k, json!(v));
                }
                out
            }
            _ => match serde_json::from_slice(&bytes) {
                Ok(body) => body,
                Err(_) => return (omitted, json!({"reason":"invalid_json"})),
            },
        };
        redact(&mut value);
        ("request_body", value)
    }
}

fn add(out: &mut Value, k: &str, v: Value) {
    if let Some(old) = out.get_mut(k) {
        if let Some(values) = old.as_array_mut() {
            values.push(v)
        } else {
            *old = Value::Array(vec![old.take(), v]);
        }
    } else {
        out[k] = v;
    }
}

fn media(headers: &HeaderMap) -> String {
    headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default()
        .split(';')
        .next()
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase()
}

fn redact(v: &mut Value) {
    match v {
        Value::Array(arr) => arr.iter_mut().for_each(redact),
        Value::Object(obj) => {
            for (key, value) in obj {
                if key == "cache_salt" {
                    *value = json!("<redacted>")
                } else {
                    redact(value)
                }
            }
        }
        _ => {}
    }
}

struct Tap {
    inner: Body,
    len: usize,
    data: Buffer,
}
impl HttpBody for Tap {
    type Data = Bytes;
    type Error = axum::Error;
    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, Self::Error>>> {
        let result = Pin::new(&mut self.inner).poll_frame(cx);
        if let Poll::Ready(Some(Ok(frame))) = &result {
            if let (Some(bytes), Ok(mut data)) = (frame.data_ref(), self.data.lock()) {
                if let Some(buf) = data.as_mut() {
                    if bytes.len() <= self.len.saturating_sub(buf.len()) {
                        buf.extend_from_slice(bytes)
                    } else {
                        *data = None
                    }
                }
            }
        }
        result
    }
    fn size_hint(&self) -> SizeHint {
        self.inner.size_hint()
    }
    fn is_end_stream(&self) -> bool {
        self.inner.is_end_stream()
    }
}
