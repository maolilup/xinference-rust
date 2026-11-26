use std::collections::HashMap;
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::Serialize;
use xf_config::{RateLimitLayerConfig, RateLimitSettings};

const CLEANUP_INTERVAL_SECS: f64 = 300.0;

#[derive(Debug, Default, Clone)]
struct FailureRecord {
    timestamps: Vec<f64>,
    banned_until: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct BannedIpInfo {
    pub ip: String,
    pub banned_until: f64,
    pub remaining_seconds: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct BannedKeyInfo {
    pub ip: String,
    pub key_id: i64,
    pub banned_until: f64,
    pub remaining_seconds: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct KeyIpBanInfo {
    pub ip: String,
    pub banned_until: f64,
    pub remaining_seconds: u64,
}

struct Inner {
    ip_records: HashMap<String, FailureRecord>,
    key_records: HashMap<(String, i64), FailureRecord>,
    ip_config: RateLimitLayerConfig,
    key_config: RateLimitLayerConfig,
    last_cleanup: f64,
}

/// Exact `v4.2.0` dual-layer sliding-window brute-force limiter (`rate_limiter.py#L48-L308`).
/// Intentionally preserves upstream sliding-window + `ceil(remaining)` Retry-After semantics
/// rather than GCRA (per `AGENTS.md` Rule 6).
pub struct IpKeyRateLimiter {
    inner: Mutex<Inner>,
}

impl IpKeyRateLimiter {
    pub fn new(settings: RateLimitSettings) -> Self {
        Self {
            inner: Mutex::new(Inner {
                ip_records: HashMap::new(),
                key_records: HashMap::new(),
                ip_config: settings.ip,
                key_config: settings.key,
                last_cleanup: now_unix_secs(),
            }),
        }
    }

    pub fn is_ip_banned(&self, ip: &str) -> bool {
        self.is_ip_banned_at(ip, now_unix_secs())
    }

    pub fn is_ip_banned_at(&self, ip: &str, now: f64) -> bool {
        let mut g = self.inner.lock().unwrap();
        let Some(rec) = g.ip_records.get(ip) else {
            return false;
        };
        if rec.banned_until > 0.0 && now < rec.banned_until {
            return true;
        }
        if rec.banned_until > 0.0 && now >= rec.banned_until {
            g.ip_records.remove(ip);
        }
        false
    }

    pub fn get_ip_ban_remaining(&self, ip: &str) -> u64 {
        self.get_ip_ban_remaining_at(ip, now_unix_secs())
    }

    pub fn get_ip_ban_remaining_at(&self, ip: &str, now: f64) -> u64 {
        let g = self.inner.lock().unwrap();
        let Some(rec) = g.ip_records.get(ip) else {
            return 0;
        };
        if rec.banned_until <= now {
            return 0;
        }
        (rec.banned_until - now).ceil().max(0.0) as u64
    }

    pub fn record_invalid_key(&self, ip: &str) {
        self.record_invalid_key_at(ip, now_unix_secs());
    }

    pub fn record_invalid_key_at(&self, ip: &str, now: f64) {
        let mut g = self.inner.lock().unwrap();
        maybe_cleanup(&mut g, now);
        let window = g.ip_config.window_seconds as f64;
        let max_failures = g.ip_config.max_failures;
        let ban_secs = g.ip_config.ban_seconds as f64;

        let rec = g.ip_records.entry(ip.to_string()).or_default();
        let cutoff = now - window;
        rec.timestamps.retain(|&t| t > cutoff);
        rec.timestamps.push(now);
        if rec.timestamps.len() >= max_failures {
            rec.banned_until = now + ban_secs;
        }
    }

    pub fn is_key_banned(&self, ip: &str, key_id: i64) -> bool {
        self.is_key_banned_at(ip, key_id, now_unix_secs())
    }

    pub fn is_key_banned_at(&self, ip: &str, key_id: i64, now: f64) -> bool {
        let mut g = self.inner.lock().unwrap();
        let key = (ip.to_string(), key_id);
        let Some(rec) = g.key_records.get(&key) else {
            return false;
        };
        if rec.banned_until > 0.0 && now < rec.banned_until {
            return true;
        }
        if rec.banned_until > 0.0 && now >= rec.banned_until {
            g.key_records.remove(&key);
        }
        false
    }

    pub fn get_key_ban_remaining(&self, ip: &str, key_id: i64) -> u64 {
        self.get_key_ban_remaining_at(ip, key_id, now_unix_secs())
    }

    pub fn get_key_ban_remaining_at(&self, ip: &str, key_id: i64, now: f64) -> u64 {
        let g = self.inner.lock().unwrap();
        let Some(rec) = g.key_records.get(&(ip.to_string(), key_id)) else {
            return 0;
        };
        if rec.banned_until <= now {
            return 0;
        }
        (rec.banned_until - now).ceil().max(0.0) as u64
    }

    pub fn record_key_failure(
        &self,
        ip: &str,
        key_id: i64,
        override_cfg: Option<RateLimitLayerConfig>,
    ) {
        self.record_key_failure_at(ip, key_id, override_cfg, now_unix_secs());
    }

    pub fn record_key_failure_at(
        &self,
        ip: &str,
        key_id: i64,
        override_cfg: Option<RateLimitLayerConfig>,
        now: f64,
    ) {
        let mut g = self.inner.lock().unwrap();
        maybe_cleanup(&mut g, now);
        let cfg = override_cfg.unwrap_or_else(|| g.key_config.clone());
        let cutoff = now - cfg.window_seconds as f64;
        let rec = g.key_records.entry((ip.to_string(), key_id)).or_default();
        rec.timestamps.retain(|&t| t > cutoff);
        rec.timestamps.push(now);
        if rec.timestamps.len() >= cfg.max_failures {
            rec.banned_until = now + cfg.ban_seconds as f64;
        }
    }

    pub fn reset_key(&self, ip: &str, key_id: i64) {
        let mut g = self.inner.lock().unwrap();
        g.key_records.remove(&(ip.to_string(), key_id));
    }

    // --- Admin operations (`security_routes.py`) ---

    pub fn get_config(&self) -> RateLimitSettings {
        let g = self.inner.lock().unwrap();
        RateLimitSettings {
            ip: g.ip_config.clone(),
            key: g.key_config.clone(),
        }
    }

    pub fn update_ip_config(
        &self,
        max_failures: Option<usize>,
        window_seconds: Option<u64>,
        ban_seconds: Option<u64>,
    ) {
        let mut g = self.inner.lock().unwrap();
        if let Some(v) = max_failures.filter(|&v| v > 0) {
            g.ip_config.max_failures = v;
        }
        if let Some(v) = window_seconds.filter(|&v| v > 0) {
            g.ip_config.window_seconds = v;
        }
        if let Some(v) = ban_seconds.filter(|&v| v > 0) {
            g.ip_config.ban_seconds = v;
        }
    }

    pub fn update_key_config(
        &self,
        max_failures: Option<usize>,
        window_seconds: Option<u64>,
        ban_seconds: Option<u64>,
    ) {
        let mut g = self.inner.lock().unwrap();
        if let Some(v) = max_failures.filter(|&v| v > 0) {
            g.key_config.max_failures = v;
        }
        if let Some(v) = window_seconds.filter(|&v| v > 0) {
            g.key_config.window_seconds = v;
        }
        if let Some(v) = ban_seconds.filter(|&v| v > 0) {
            g.key_config.ban_seconds = v;
        }
    }

    pub fn get_banned_ips(&self) -> Vec<BannedIpInfo> {
        let now = now_unix_secs();
        let g = self.inner.lock().unwrap();
        g.ip_records
            .iter()
            .filter(|(_, r)| r.banned_until > now)
            .map(|(ip, r)| BannedIpInfo {
                ip: ip.clone(),
                banned_until: r.banned_until,
                remaining_seconds: (r.banned_until - now).max(0.0) as u64,
            })
            .collect()
    }

    pub fn get_banned_keys(&self) -> Vec<BannedKeyInfo> {
        let now = now_unix_secs();
        let g = self.inner.lock().unwrap();
        g.key_records
            .iter()
            .filter(|(_, r)| r.banned_until > now)
            .map(|((ip, key_id), r)| BannedKeyInfo {
                ip: ip.clone(),
                key_id: *key_id,
                banned_until: r.banned_until,
                remaining_seconds: (r.banned_until - now).max(0.0) as u64,
            })
            .collect()
    }

    pub fn get_key_bans(&self, key_id: i64) -> Vec<KeyIpBanInfo> {
        let now = now_unix_secs();
        let g = self.inner.lock().unwrap();
        g.key_records
            .iter()
            .filter(|((_, kid), r)| *kid == key_id && r.banned_until > now)
            .map(|((ip, _), r)| KeyIpBanInfo {
                ip: ip.clone(),
                banned_until: r.banned_until,
                remaining_seconds: (r.banned_until - now).max(0.0) as u64,
            })
            .collect()
    }

    pub fn unban_ip(&self, ip: &str) -> bool {
        self.inner.lock().unwrap().ip_records.remove(ip).is_some()
    }

    pub fn unban_all_ips(&self) -> usize {
        let now = now_unix_secs();
        let mut g = self.inner.lock().unwrap();
        let count = g
            .ip_records
            .values()
            .filter(|r| r.banned_until > now)
            .count();
        g.ip_records.clear();
        count
    }

    pub fn unban_key(&self, ip: &str, key_id: i64) -> bool {
        self.inner
            .lock()
            .unwrap()
            .key_records
            .remove(&(ip.to_string(), key_id))
            .is_some()
    }

    pub fn unban_all_keys(&self) -> usize {
        let now = now_unix_secs();
        let mut g = self.inner.lock().unwrap();
        let count = g
            .key_records
            .values()
            .filter(|r| r.banned_until > now)
            .count();
        g.key_records.clear();
        count
    }

    pub fn unban_key_all(&self, key_id: i64) -> usize {
        let now = now_unix_secs();
        let mut g = self.inner.lock().unwrap();
        let keys: Vec<(String, i64)> = g
            .key_records
            .keys()
            .filter(|(_, kid)| *kid == key_id)
            .cloned()
            .collect();
        let mut count = 0usize;
        for k in keys {
            if let Some(rec) = g.key_records.remove(&k) {
                if rec.banned_until > now {
                    count += 1;
                }
            }
        }
        count
    }

    pub fn active_ban_counts(&self) -> (usize, usize) {
        let now = now_unix_secs();
        let g = self.inner.lock().unwrap();
        let ips = g
            .ip_records
            .values()
            .filter(|r| r.banned_until > now)
            .count();
        let keys = g
            .key_records
            .values()
            .filter(|r| r.banned_until > now)
            .count();
        (ips, keys)
    }
}

fn maybe_cleanup(g: &mut Inner, now: f64) {
    if now - g.last_cleanup < CLEANUP_INTERVAL_SECS {
        return;
    }
    g.last_cleanup = now;
    let ip_win = g.ip_config.window_seconds as f64;
    g.ip_records.retain(|_, r| {
        r.banned_until > now
            || r.timestamps
                .last()
                .map(|&t| now - t <= ip_win)
                .unwrap_or(false)
    });
    let key_win = g.key_config.window_seconds as f64;
    g.key_records.retain(|_, r| {
        r.banned_until > now
            || r.timestamps
                .last()
                .map(|&t| now - t <= key_win)
                .unwrap_or(false)
    });
}

fn now_unix_secs() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}
