use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::SystemTime;

use axum::body::Body;
use axum::extract::Path as AxumPath;
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Redirect, Response};
use axum::routing::get;
use axum::{Json, Router};
use regex::Regex;
use serde_json::json;

const SHELL_TOKEN: &str = "__shell__";

struct ShellTable {
    mtime: Option<SystemTime>,
    patterns: Vec<(Regex, PathBuf)>,
}

/// Rust port of `v4.2.0` `xinference/api/frontend_static.py`.
#[derive(Clone)]
pub struct ShellStaticRouter {
    dist_dir: PathBuf,
    resolved_root: PathBuf,
    backend_prefixes: Arc<HashSet<String>>,
    shell_table: Arc<Mutex<ShellTable>>,
}

impl ShellStaticRouter {
    pub fn try_load(dist_dir: &Path, backend_prefixes: HashSet<String>) -> Option<Self> {
        if !dist_dir.is_dir() || !dist_dir.join("index.html").is_file() {
            return None;
        }
        let resolved_root = fs::canonicalize(dist_dir).ok()?;
        let mtime = fs::metadata(dist_dir).ok().and_then(|m| m.modified().ok());
        let patterns = build_shell_patterns(dist_dir);

        tracing::info!(
            "Serving frontend static export from {} ({} dynamic-route shells)",
            dist_dir.display(),
            patterns.len()
        );

        Some(Self {
            dist_dir: dist_dir.to_path_buf(),
            resolved_root,
            backend_prefixes: Arc::new(backend_prefixes),
            shell_table: Arc::new(Mutex::new(ShellTable { mtime, patterns })),
        })
    }

    pub fn attach<S>(self, router: Router<S>) -> Router<S>
    where
        S: Clone + Send + Sync + 'static,
    {
        let root_handler = self.clone();
        let fallback_handler = self;
        router
            .route("/ui", get(|| async { Redirect::temporary("/") }))
            .route("/ui/*legacy", get(|| async { Redirect::temporary("/") }))
            .route(
                "/",
                get(move || {
                    let s = root_handler.clone();
                    async move { s.serve_path("") }
                }),
            )
            .route(
                "/*full_path",
                get(move |AxumPath(full_path): AxumPath<String>| {
                    let s = fallback_handler.clone();
                    async move { s.serve_path(&full_path) }
                }),
            )
    }

    fn current_patterns(&self) -> Vec<(Regex, PathBuf)> {
        let mtime = fs::metadata(&self.dist_dir)
            .ok()
            .and_then(|m| m.modified().ok());
        let mut guard = self.shell_table.lock().unwrap();
        if mtime != guard.mtime {
            guard.mtime = mtime;
            guard.patterns = build_shell_patterns(&self.dist_dir);
        }
        guard.patterns.clone()
    }

    fn is_within_root(&self, candidate: &Path) -> bool {
        fs::canonicalize(candidate)
            .map(|canon| canon.starts_with(&self.resolved_root))
            .unwrap_or(false)
    }

    fn resolve(&self, raw_rel: &str) -> Option<PathBuf> {
        if raw_rel
            .split('/')
            .any(|seg| seg == ".." || seg.contains('\\'))
        {
            return None;
        }
        if !raw_rel.is_empty() {
            let exact = self.dist_dir.join(raw_rel);
            if exact.is_file() && self.is_within_root(&exact) {
                return Some(exact);
            }
        }
        let rel = raw_rel.trim_end_matches('/');
        if rel.is_empty() {
            return None;
        }
        let is_rsc = rel.ends_with(".txt");
        let lookup = if is_rsc { &rel[..rel.len() - 4] } else { rel };
        let ext = if is_rsc { ".txt" } else { ".html" };

        if !lookup.is_empty() {
            let static_file = self.dist_dir.join(format!("{lookup}{ext}"));
            if static_file.is_file() && self.is_within_root(&static_file) {
                return Some(static_file);
            }
        }
        if !is_rsc {
            let index = self.dist_dir.join(rel).join("index.html");
            if index.is_file() && self.is_within_root(&index) {
                return Some(index);
            }
        }
        for (pattern, target) in self.current_patterns() {
            if pattern.is_match(lookup) {
                if is_rsc {
                    let txt = target.with_extension("txt");
                    if txt.is_file() && self.is_within_root(&txt) {
                        return Some(txt);
                    }
                }
                if self.is_within_root(&target) {
                    return Some(target);
                }
            }
        }
        None
    }

    fn serve_path(&self, full_path: &str) -> Response {
        let trimmed = full_path.trim_start_matches('/');
        if trimmed.is_empty() {
            return serve_file(&self.dist_dir.join("index.html"), StatusCode::OK, true);
        }
        let first_segment = trimmed.split('/').next().unwrap_or("");
        if self.backend_prefixes.contains(first_segment) {
            return (StatusCode::NOT_FOUND, Json(json!({ "detail": "Not Found" }))).into_response();
        }
        if let Some(resolved) = self.resolve(trimmed) {
            let no_cache = matches!(
                resolved.extension().and_then(|e| e.to_str()),
                Some("html") | Some("txt")
            );
            return serve_file(&resolved, StatusCode::OK, no_cache);
        }
        let not_found = self.dist_dir.join("404.html");
        if not_found.is_file() && self.is_within_root(&not_found) {
            return serve_file(&not_found, StatusCode::NOT_FOUND, true);
        }
        (StatusCode::NOT_FOUND, Json(json!({ "detail": "Not Found" }))).into_response()
    }
}

fn serve_file(path: &Path, status: StatusCode, no_cache: bool) -> Response {
    let Ok(bytes) = fs::read(path) else {
        return (StatusCode::NOT_FOUND, Json(json!({ "detail": "Not Found" }))).into_response();
    };
    let mime = mime_guess::from_path(path).first_or_octet_stream();
    let mut builder = Response::builder().status(status).header(
        header::CONTENT_TYPE,
        HeaderValue::from_str(mime.as_ref())
            .unwrap_or_else(|_| HeaderValue::from_static("application/octet-stream")),
    );
    if no_cache {
        builder = builder.header(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    }
    builder.body(Body::from(bytes)).unwrap_or_else(|_| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "detail": "Static response build error" })),
        )
            .into_response()
    })
}

fn build_shell_patterns(dist_dir: &Path) -> Vec<(Regex, PathBuf)> {
    let mut files = Vec::new();
    collect_html(dist_dir, &mut files);
    files.sort();

    let mut patterns = Vec::new();
    for html in files {
        let Ok(rel) = html.strip_prefix(dist_dir) else {
            continue;
        };
        let parts: Vec<String> = rel
            .with_extension("")
            .components()
            .map(|c| c.as_os_str().to_string_lossy().to_string())
            .collect();
        if !parts.iter().any(|p| p == SHELL_TOKEN) {
            continue;
        }
        let expr: Vec<String> = parts
            .iter()
            .map(|seg| {
                if seg == SHELL_TOKEN {
                    "[^/]+".to_string()
                } else {
                    regex::escape(seg)
                }
            })
            .collect();
        if let Ok(re) = Regex::new(&format!("^{}$", expr.join("/"))) {
            patterns.push((re, html));
        }
    }
    patterns
}

fn collect_html(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_dir() {
            collect_html(&p, out);
        } else if p
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.eq_ignore_ascii_case("html"))
            .unwrap_or(false)
        {
            out.push(p);
        }
    }
}
