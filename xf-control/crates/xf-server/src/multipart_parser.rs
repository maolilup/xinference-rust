use std::collections::HashMap;

use axum::http::HeaderMap;

#[derive(Debug, Clone)]
pub struct UploadedFile {
    pub filename: String,
    pub content_type: Option<String>,
    pub bytes: Vec<u8>,
}

#[derive(Debug, Default)]
pub struct MultipartForm {
    pub fields: HashMap<String, Vec<String>>,
    pub files: HashMap<String, Vec<UploadedFile>>,
}

impl MultipartForm {
    pub fn first_field(&self, key: &str) -> Option<&str> {
        self.fields
            .get(key)
            .and_then(|v| v.first())
            .map(String::as_str)
    }

    pub fn field_list(&self, key: &str) -> Vec<String> {
        self.fields.get(key).cloned().unwrap_or_default()
    }

    pub fn first_file(&self, key: &str) -> Option<&UploadedFile> {
        self.files.get(key).and_then(|v| v.first())
    }

    pub fn files_for_keys(&self, keys: &[&str]) -> Vec<&UploadedFile> {
        let mut out = Vec::new();
        for k in keys {
            if let Some(list) = self.files.get(*k) {
                out.extend(list.iter());
            }
        }
        out
    }
}

pub fn is_multipart_content_type(headers: &HeaderMap) -> bool {
    headers
        .get(axum::http::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .map(|s| s.to_ascii_lowercase().starts_with("multipart/form-data"))
        .unwrap_or(false)
}

/// Pure-Rust RFC 7578 `multipart/form-data` parser supporting repeated field names
/// (`timestamp_granularities[]`, `images[]`, `image`) and binary file uploads.
pub fn parse_multipart(headers: &HeaderMap, body: &[u8]) -> Result<MultipartForm, String> {
    let ct = headers
        .get(axum::http::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .ok_or_else(|| "Missing Content-Type header".to_string())?;
    let boundary = extract_boundary(ct)
        .ok_or_else(|| "Missing multipart boundary in Content-Type".to_string())?;
    parse_multipart_with_boundary(&boundary, body)
}

fn extract_boundary(content_type: &str) -> Option<String> {
    for part in content_type.split(';') {
        let trimmed = part.trim();
        if let Some(val) = trimmed
            .strip_prefix("boundary=")
            .or_else(|| trimmed.strip_prefix("BOUNDARY="))
        {
            let unquoted = val.trim().trim_matches('"');
            if !unquoted.is_empty() {
                return Some(unquoted.to_string());
            }
        }
    }
    None
}

pub fn parse_multipart_with_boundary(boundary: &str, body: &[u8]) -> Result<MultipartForm, String> {
    let delim = format!("--{boundary}").into_bytes();
    let mut form = MultipartForm::default();

    let mut pos = find_bytes(body, &delim, 0)
        .ok_or_else(|| "Multipart opening boundary not found".to_string())?;

    while pos + delim.len() <= body.len() {
        let after_delim = pos + delim.len();
        if body[after_delim..].starts_with(b"--") {
            break;
        }
        let part_start = if body[after_delim..].starts_with(b"\r\n") {
            after_delim + 2
        } else if body[after_delim..].starts_with(b"\n") {
            after_delim + 1
        } else {
            return Err("Malformed multipart boundary line ending".to_string());
        };

        let next_boundary = find_bytes(body, &delim, part_start)
            .ok_or_else(|| "Multipart closing boundary not found".to_string())?;

        let mut part_end = next_boundary;
        if part_end >= part_start + 2 && &body[part_end - 2..part_end] == b"\r\n" {
            part_end -= 2;
        } else if part_end >= part_start + 1 && body[part_end - 1] == b'\n' {
            part_end -= 1;
        }
        let part = &body[part_start..part_end];

        let (hdr_bytes, content_bytes) = if let Some(idx) = find_bytes(part, b"\r\n\r\n", 0) {
            (&part[..idx], &part[idx + 4..])
        } else if let Some(idx) = find_bytes(part, b"\n\n", 0) {
            (&part[..idx], &part[idx + 2..])
        } else {
            pos = next_boundary;
            continue;
        };

        let hdr_str = String::from_utf8_lossy(hdr_bytes);
        let mut field_name: Option<String> = None;
        let mut filename: Option<String> = None;
        let mut content_type: Option<String> = None;

        for line in hdr_str.lines() {
            if let Some((k, v)) = line.split_once(':') {
                let kl = k.trim().to_ascii_lowercase();
                let val = v.trim();
                if kl == "content-disposition" {
                    for seg in val.split(';') {
                        let s = seg.trim();
                        if let Some(n) = s.strip_prefix("name=") {
                            field_name = Some(n.trim().trim_matches('"').to_string());
                        } else if let Some(f) = s.strip_prefix("filename=") {
                            filename = Some(f.trim().trim_matches('"').to_string());
                        }
                    }
                } else if kl == "content-type" {
                    content_type = Some(val.to_string());
                }
            }
        }

        if let Some(name) = field_name {
            if let Some(fname) = filename {
                form.files.entry(name).or_default().push(UploadedFile {
                    filename: fname,
                    content_type,
                    bytes: content_bytes.to_vec(),
                });
            } else {
                let text = String::from_utf8_lossy(content_bytes).into_owned();
                form.fields.entry(name).or_default().push(text);
            }
        }

        pos = next_boundary;
    }

    Ok(form)
}

fn find_bytes(haystack: &[u8], needle: &[u8], start: usize) -> Option<usize> {
    if needle.is_empty() || start + needle.len() > haystack.len() {
        return None;
    }
    haystack[start..]
        .windows(needle.len())
        .position(|w| w == needle)
        .map(|i| start + i)
}
