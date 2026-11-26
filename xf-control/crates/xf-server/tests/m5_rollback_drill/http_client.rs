use std::net::SocketAddr;
use std::time::Duration;

use serde_json::Value;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

#[derive(Debug)]
pub struct HttpResponse {
    pub status: u16,
    pub body: Vec<u8>,
}

impl HttpResponse {
    pub fn json(&self) -> Value {
        serde_json::from_slice(&self.body).unwrap_or_else(|e| {
            panic!(
                "Invalid JSON response (status {}, err {}): {}",
                self.status,
                e,
                String::from_utf8_lossy(&self.body)
            )
        })
    }

    pub fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }
}

pub async fn http_request(
    addr: SocketAddr,
    method: &str,
    path: &str,
    auth_header: Option<&str>,
    json_body: Option<&Value>,
) -> Result<HttpResponse, String> {
    let payload = json_body.map(|v| serde_json::to_vec(v).unwrap());
    let mut req = format!(
        "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\nAccept: application/json\r\n"
    );
    if let Some(auth) = auth_header {
        req.push_str(&format!("Authorization: {auth}\r\n"));
    }
    if let Some(ref bytes) = payload {
        req.push_str("Content-Type: application/json\r\n");
        req.push_str(&format!("Content-Length: {}\r\n", bytes.len()));
    } else if matches!(method, "POST" | "PUT" | "DELETE") {
        req.push_str("Content-Length: 0\r\n");
    }
    req.push_str("\r\n");

    let mut stream = tokio::time::timeout(Duration::from_secs(10), TcpStream::connect(addr))
        .await
        .map_err(|_| format!("TCP connect timeout to {addr}"))?
        .map_err(|e| format!("TCP connect to {addr} failed: {e}"))?;

    stream
        .write_all(req.as_bytes())
        .await
        .map_err(|e| format!("write headers failed: {e}"))?;
    if let Some(ref bytes) = payload {
        stream
            .write_all(bytes)
            .await
            .map_err(|e| format!("write body failed: {e}"))?;
    }
    stream
        .flush()
        .await
        .map_err(|e| format!("flush failed: {e}"))?;

    let mut raw = Vec::new();
    tokio::time::timeout(Duration::from_secs(60), stream.read_to_end(&mut raw))
        .await
        .map_err(|_| format!("HTTP response timeout for {method} {path}"))?
        .map_err(|e| format!("HTTP read failed for {method} {path}: {e}"))?;

    let Some(split) = raw.windows(4).position(|w| w == b"\r\n\r\n") else {
        return Err(format!(
            "Malformed HTTP response for {method} {path}: {}",
            String::from_utf8_lossy(&raw)
        ));
    };
    let head_str = String::from_utf8_lossy(&raw[..split]);
    let mut lines = head_str.lines();
    let status_line = lines.next().unwrap_or("");
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| format!("Invalid HTTP status line: {status_line}"))?;

    let is_chunked = lines.any(|l| {
        l.to_ascii_lowercase().starts_with("transfer-encoding:")
            && l.to_ascii_lowercase().contains("chunked")
    });
    let raw_body = &raw[split + 4..];
    let body = if is_chunked {
        decode_chunked(raw_body)?
    } else {
        raw_body.to_vec()
    };

    Ok(HttpResponse { status, body })
}

fn decode_chunked(mut input: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    loop {
        let Some(pos) = input.windows(2).position(|w| w == b"\r\n") else {
            break;
        };
        let size_str = std::str::from_utf8(&input[..pos])
            .map_err(|e| format!("invalid chunk size utf8: {e}"))?
            .split(';')
            .next()
            .unwrap_or("")
            .trim();
        let size = usize::from_str_radix(size_str, 16)
            .map_err(|e| format!("invalid chunk hex `{size_str}`: {e}"))?;
        input = &input[pos + 2..];
        if size == 0 {
            break;
        }
        if input.len() < size {
            return Err("truncated chunked HTTP body".to_string());
        }
        out.extend_from_slice(&input[..size]);
        input = &input[size..];
        if input.starts_with(b"\r\n") {
            input = &input[2..];
        }
    }
    Ok(out)
}

pub async fn wait_for_service_ready(
    addr: SocketAddr,
    try_exit: impl Fn() -> Option<u32>,
    log_dir: &std::path::Path,
    timeout: Duration,
) -> Result<(), String> {
    let deadline = tokio::time::Instant::now() + timeout;
    while tokio::time::Instant::now() < deadline {
        if let Some(code) = try_exit() {
            return Err(format!(
                "Server at {addr} exited early with code {code}. Logs:\n{}",
                tail_logs(log_dir)
            ));
        }
        if let Ok(resp) = http_request(addr, "GET", "/status", None, None).await {
            if resp.status == 200 {
                return Ok(());
            }
        }
        tokio::time::sleep(Duration::from_millis(250)).await;
    }
    Err(format!(
        "Server at {addr} did not become ready within {timeout:?}. Logs:\n{}",
        tail_logs(log_dir)
    ))
}

fn tail_logs(log_dir: &std::path::Path) -> String {
    let Ok(entries) = std::fs::read_dir(log_dir) else {
        return "<no log dir>".to_string();
    };
    let mut out = String::new();
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_file() {
            if let Ok(text) = std::fs::read_to_string(&p) {
                let lines: Vec<&str> = text.lines().collect();
                let start = lines.len().saturating_sub(25);
                out.push_str(&format!("--- {} ---\n", p.display()));
                for l in &lines[start..] {
                    out.push_str(l);
                    out.push('\n');
                }
            }
        }
    }
    if out.is_empty() {
        "<no log files>".to_string()
    } else {
        out
    }
}
