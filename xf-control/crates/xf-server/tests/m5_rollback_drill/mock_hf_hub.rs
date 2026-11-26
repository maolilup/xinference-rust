use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::Body;
use axum::extract::State;
use axum::http::{header, HeaderMap, HeaderValue, Method, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::any;
use axum::{Json, Router};
use bytes::Bytes;
use futures_util::stream;
use serde_json::json;

pub const MOCK_REPO_ID: &str = "drill/tiny-pytorch";
pub const MOCK_FILENAME: &str = "model.safetensors";
const MOCK_COMMIT_SHA: &str = "1111111111111111111111111111111111111111";
const MOCK_ETAG: &str = "\"drill-pytorch-etag-v1\"";

#[derive(Clone)]
pub struct MockHfHubState {
    pub payload: Arc<Vec<u8>>,
    pub auth_headers_seen: Arc<Mutex<Vec<String>>>,
    pub get_requests: Arc<AtomicUsize>,
    pub range_requests: Arc<AtomicUsize>,
    pub chunk_delay_ms: Arc<AtomicUsize>,
    pub first_chunk_sent: Arc<AtomicBool>,
}

pub struct MockHfHubServer {
    pub addr: SocketAddr,
    pub state: MockHfHubState,
    shutdown_tx: Option<tokio::sync::oneshot::Sender<()>>,
}

impl MockHfHubServer {
    pub async fn start(total_bytes: usize, initial_chunk_delay_ms: usize) -> Self {
        let mut payload = Vec::with_capacity(total_bytes);
        for i in 0..total_bytes {
            payload.push((i % 251) as u8);
        }
        let state = MockHfHubState {
            payload: Arc::new(payload),
            auth_headers_seen: Arc::new(Mutex::new(Vec::new())),
            get_requests: Arc::new(AtomicUsize::new(0)),
            range_requests: Arc::new(AtomicUsize::new(0)),
            chunk_delay_ms: Arc::new(AtomicUsize::new(initial_chunk_delay_ms)),
            first_chunk_sent: Arc::new(AtomicBool::new(false)),
        };

        let app = Router::new()
            .route("/api/models/*rest", any(handle_api_models))
            .route("/:org/:repo/resolve/*rest", any(handle_resolve_file))
            .with_state(state.clone());

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (tx, rx) = tokio::sync::oneshot::channel::<()>();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app)
                .with_graceful_shutdown(async {
                    let _ = rx.await;
                })
                .await;
        });

        Self {
            addr,
            state,
            shutdown_tx: Some(tx),
        }
    }

    pub fn base_url(&self) -> String {
        format!("http://{}", self.addr)
    }

    pub fn set_chunk_delay_ms(&self, ms: usize) {
        self.state.chunk_delay_ms.store(ms, Ordering::SeqCst);
    }

    pub fn reset_observations(&self) {
        self.state.auth_headers_seen.lock().unwrap().clear();
        self.state.get_requests.store(0, Ordering::SeqCst);
        self.state.range_requests.store(0, Ordering::SeqCst);
        self.state.first_chunk_sent.store(false, Ordering::SeqCst);
    }

    pub fn seen_bearer(&self, expected_token: &str) -> bool {
        let want = format!("Bearer {expected_token}");
        self.state
            .auth_headers_seen
            .lock()
            .unwrap()
            .iter()
            .any(|h| h == &want)
    }
}

impl Drop for MockHfHubServer {
    fn drop(&mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
    }
}

fn record_auth(state: &MockHfHubState, headers: &HeaderMap) {
    if let Some(val) = headers.get(header::AUTHORIZATION).and_then(|v| v.to_str().ok()) {
        state.auth_headers_seen.lock().unwrap().push(val.to_string());
    }
}

async fn handle_api_models(
    State(state): State<MockHfHubState>,
    headers: HeaderMap,
) -> Response {
    record_auth(&state, &headers);
    Json(json!({
        "id": MOCK_REPO_ID,
        "modelId": MOCK_REPO_ID,
        "sha": MOCK_COMMIT_SHA,
        "private": false,
        "siblings": [
            { "rfilename": MOCK_FILENAME, "size": state.payload.len() }
        ]
    }))
    .into_response()
}

async fn handle_resolve_file(
    State(state): State<MockHfHubState>,
    method: Method,
    headers: HeaderMap,
) -> Response {
    record_auth(&state, &headers);
    let total = state.payload.len();

    if method == Method::HEAD {
        let mut resp = StatusCode::OK.into_response();
        let h = resp.headers_mut();
        h.insert(header::CONTENT_LENGTH, HeaderValue::from_str(&total.to_string()).unwrap());
        h.insert(header::ETAG, HeaderValue::from_static(MOCK_ETAG));
        h.insert(header::ACCEPT_RANGES, HeaderValue::from_static("bytes"));
        h.insert("x-repo-commit", HeaderValue::from_static(MOCK_COMMIT_SHA));
        h.insert("x-linked-etag", HeaderValue::from_static(MOCK_ETAG));
        h.insert("x-linked-size", HeaderValue::from_str(&total.to_string()).unwrap());
        return resp;
    }

    state.get_requests.fetch_add(1, Ordering::SeqCst);
    let mut start = 0usize;
    let mut is_partial = false;
    if let Some(range_str) = headers.get(header::RANGE).and_then(|v| v.to_str().ok()) {
        if let Some(spec) = range_str.strip_prefix("bytes=") {
            if let Some((s, _)) = spec.split_once('-') {
                if let Ok(parsed) = s.parse::<usize>() {
                    if parsed < total {
                        start = parsed;
                        is_partial = parsed > 0;
                        if is_partial {
                            state.range_requests.fetch_add(1, Ordering::SeqCst);
                        }
                    }
                }
            }
        }
    }

    let slice = state.payload[start..].to_vec();
    let content_len = slice.len();
    let delay_ms = state.chunk_delay_ms.clone();
    let first_sent = state.first_chunk_sent.clone();

    let chunk_size = 16 * 1024;
    let chunks: Vec<Vec<u8>> = slice.chunks(chunk_size).map(|c| c.to_vec()).collect();
    let body_stream = stream::unfold(chunks.into_iter(), move |mut iter| {
        let delay_ms = delay_ms.clone();
        let first_sent = first_sent.clone();
        async move {
            let chunk = iter.next()?;
            first_sent.store(true, Ordering::SeqCst);
            let d = delay_ms.load(Ordering::SeqCst);
            if d > 0 {
                tokio::time::sleep(Duration::from_millis(d as u64)).await;
            }
            Some((Ok::<Bytes, std::io::Error>(Bytes::from(chunk)), iter))
        }
    });

    let status = if is_partial {
        StatusCode::PARTIAL_CONTENT
    } else {
        StatusCode::OK
    };
    let mut resp = Response::builder()
        .status(status)
        .header(header::CONTENT_LENGTH, content_len.to_string())
        .header(header::ETAG, MOCK_ETAG)
        .header(header::ACCEPT_RANGES, "bytes")
        .header("x-repo-commit", MOCK_COMMIT_SHA)
        .body(Body::from_stream(body_stream))
        .unwrap();
    if is_partial {
        resp.headers_mut().insert(
            header::CONTENT_RANGE,
            HeaderValue::from_str(&format!("bytes {start}-{}/{total}", total - 1)).unwrap(),
        );
    }
    resp
}
