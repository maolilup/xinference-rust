use axum::body::{Body, Bytes};
use axum::response::Response;
use futures_util::TryStreamExt;

/// Axum emits one complete event per body frame, including LF delimiters.
/// The v4.2.0 Web UI expects CRLF and splits on a CRLF blank line.
pub(crate) fn v420_sse(response: Response) -> Response {
    let (parts, body) = response.into_parts();
    let stream = body.into_data_stream().map_ok(encode_crlf);
    Response::from_parts(parts, Body::from_stream(stream))
}

fn encode_crlf(bytes: Bytes) -> Bytes {
    let mut encoded = Vec::with_capacity(bytes.len() + 2);
    let mut previous = 0;
    for &byte in &bytes {
        if byte == b'\n' && previous != b'\r' {
            encoded.push(b'\r');
        }
        encoded.push(byte);
        previous = byte;
    }
    encoded.into()
}

#[cfg(test)]
mod tests {
    use std::convert::Infallible;

    use axum::body::to_bytes;
    use axum::response::sse::{Event, Sse};
    use axum::response::IntoResponse;
    use futures_util::stream;

    use super::v420_sse;

    #[tokio::test]
    async fn sse_uses_v420_crlf_delimiters() {
        let events = [
            Event::default().event("delta").data("first\nsecond"),
            Event::default().comment("keep alive"),
            Event::default().data("[DONE]"),
        ];
        let response = v420_sse(
            Sse::new(stream::iter(events.into_iter().map(Ok::<_, Infallible>))).into_response(),
        );
        assert_eq!(response.headers()["content-type"], "text/event-stream");
        let body = to_bytes(response.into_body(), 1024).await.unwrap();
        assert_eq!(
            body.as_ref(),
            b"event: delta\r\ndata: first\r\ndata: second\r\n\r\n: keep alive\r\n\r\ndata: [DONE]\r\n\r\n"
        );
    }
}
