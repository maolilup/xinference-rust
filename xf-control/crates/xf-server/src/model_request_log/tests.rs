use super::*;
use http_body_util::BodyExt;
use std::fs;
use tempfile::tempdir;

fn config(dir: &std::path::Path) -> ModelRequestLogConfig {
    ModelRequestLogConfig {
        enabled: true,
        file: dir.join("model_request.log"),
        body_max_bytes: 256,
        rotation: xf_config::AuditLogConfig {
            retention_days: 7,
            max_bytes: 0,
            backup_count: 1,
        },
    }
}

#[tokio::test]
async fn log_followup_limits_and_form_redaction() {
    for (media, bytes, len, reason) in [
        ("application/json", "{}", None, "unknown_size"),
        ("application/json", "12345", Some(5), "size_limit"),
        ("application/json", "{", Some(1), "invalid_json"),
        ("text/plain", "xyz", Some(3), "unsupported_content_type"),
    ] {
        let mut body = Body::from(bytes);
        let mut headers = HeaderMap::new();
        if let Some(n) = len {
            headers.insert(header::CONTENT_LENGTH, n.to_string().parse().unwrap());
        }
        headers.insert(header::CONTENT_TYPE, media.parse().unwrap());
        let tap = Capture::install(&headers, &mut body, 4);
        assert_eq!(body.collect().await.unwrap().to_bytes(), bytes);
        assert_eq!(tap.decode(&headers).1["reason"], reason);
    }
    let data = "a=1&a=2&cache_salt=omit";
    let mut body = Body::from(data);
    let mut h = HeaderMap::new();
    h.insert(
        header::CONTENT_TYPE,
        "Application/X-Www-Form-Urlencoded".parse().unwrap(),
    );
    h.insert(header::CONTENT_LENGTH, data.len().into());
    let tap = Capture::install(&h, &mut body, 128);
    body.collect().await.unwrap();
    assert_eq!(
        tap.decode(&h).1,
        json!({"a":["1","2"],"cache_salt":"<redacted>"})
    );
}

#[test]
fn log_followup_rotation_does_not_prune_audit() {
    let home = tempdir().unwrap();
    let mut cfg = config(home.path());
    cfg.rotation.max_bytes = 1;
    let audit = home.path().join("audit.log");
    fs::write(&audit, "untouched").unwrap();
    for n in 1..=3 {
        AuditLog::append_model_request(&cfg, &json!({"n":n})).unwrap();
    }
    assert_eq!(fs::read_to_string(&cfg.file).unwrap().trim(), r#"{"n":3}"#);
    assert_eq!(
        fs::read_dir(home.path())
            .unwrap()
            .filter_map(Result::ok)
            .filter(|f| f
                .file_name()
                .to_string_lossy()
                .starts_with("model_request.log.2"))
            .count(),
        1
    );
    cfg.file = audit.clone();
    assert!(AuditLog::append_model_request(&cfg, &Value::Null).is_err());
    assert_eq!(fs::read_to_string(audit).unwrap(), "untouched");
}

#[tokio::test]
async fn log_followup_stream_terminal_once() {
    for (frame, expected) in [
        ("data: {\"error\":\"private\"}\r\n\r\n", "failed"),
        ("event: error\ndata: {}\n\n", "failed"),
        ("data: {\"error\":null}\n\n", "completed"),
        ("", "client_disconnected"),
    ] {
        let home = tempdir().unwrap();
        let cfg = config(home.path());
        let mut terminal = Outcome::new(cfg.clone(), json!({}), Instant::now());
        terminal.status = StatusCode::OK;
        terminal.stream = true;
        let stream = outcome::Observed {
            body: Body::from(frame),
            terminal,
            sse: true,
        };
        if frame.is_empty() {
            drop(stream)
        } else {
            assert_eq!(stream.collect().await.unwrap().to_bytes(), frame);
        }
        tokio::time::timeout(std::time::Duration::from_secs(3), async {
            loop {
                if let Ok(line) = fs::read_to_string(&cfg.file) {
                    if line.ends_with('\n') {
                        let v: Value = serde_json::from_str(&line).unwrap();
                        assert_eq!(v["stream_outcome"], expected);
                        assert_eq!(v["success"], expected == "completed");
                        assert!(!line.contains("private"));
                        break;
                    }
                }
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap();
    }
}
