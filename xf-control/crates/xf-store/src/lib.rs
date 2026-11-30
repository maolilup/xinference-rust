mod audit_log;
pub mod auth;
pub mod downloads;
pub mod favorites;
pub mod history;
pub mod monitor_config;
pub mod settings;
pub mod state_snapshot;

pub use audit_log::AuditLog;
pub use auth::{
    normalize_scopes, AccessTokenClaims, ApiKeyRecord, ApiKeyUpdatePatch, AuthDbError, AuthError,
    AuthFacade, AuthRequestContext, AuthenticatedPrincipal, AuthenticationAudit, BannedIpInfo,
    BannedKeyInfo, BenchmarkCredential,
    CreatedApiKeyResponse, IpKeyRateLimiter, KeyIpBanInfo, LoginResponse, ModelPermission,
    UserRecord, API_KEY_ALLOWED_SCOPES, ERROR_CODE_IP_BANNED, ERROR_CODE_KEY_BANNED,
    INITIAL_ADMIN_PERMISSIONS,
};
pub use downloads::{
    DownloadTaskError, DownloadTaskPatch, DownloadTaskRecord, DownloadTaskStore,
    ACTIVE_DOWNLOAD_STATUSES, RESUMABLE_DOWNLOAD_STATUSES, TERMINAL_DOWNLOAD_STATUSES,
};
pub use favorites::FavoritesStore;
pub use history::{
    validate_model_uid, AutostartModelRecord, AutostartSummaryItem, LaunchHistoryEntry,
    LaunchHistoryError, LaunchHistoryStore, UpsertAutostartInput,
};
pub use monitor_config::{MonitorConfigError, MonitorConfigStore};
pub use settings::{SystemSettings, SystemSettingsError, SystemSettingsStore};
pub use state_snapshot::{
    backup_sqlite_file, capture_state_snapshot, checkpoint_sqlite_file,
    recover_interrupted_restore, restore_journal_path, restore_lock_path, restore_state_snapshot,
    verify_sqlite_integrity, verify_state_snapshot, ExclusiveFileLock, SnapshotEntry,
    SnapshotError, SnapshotFileDigest, StateSnapshotManifest,
};

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;
    use xf_config::{AuthRuntimeConfig, RateLimitLayerConfig, RateLimitSettings, ResolvedStatePaths};

    #[test]
    fn rate_limiter_sliding_window_and_ceil_retry_after_match_v420() {
        let rl = IpKeyRateLimiter::new(RateLimitSettings {
            ip: RateLimitLayerConfig {
                max_failures: 3,
                window_seconds: 10,
                ban_seconds: 60,
            },
            key: RateLimitLayerConfig {
                max_failures: 2,
                window_seconds: 10,
                ban_seconds: 30,
            },
        });

        // Two failures inside window, third after window expires -> NOT banned yet.
        rl.record_invalid_key_at("10.0.0.1", 100.0);
        rl.record_invalid_key_at("10.0.0.1", 101.0);
        rl.record_invalid_key_at("10.0.0.1", 112.0); // 100.0 & 101.0 fell outside window
        assert!(!rl.is_ip_banned_at("10.0.0.1", 112.0));

        // Two more inside window -> reaches 3 failures -> banned until 174.0
        rl.record_invalid_key_at("10.0.0.1", 113.0);
        rl.record_invalid_key_at("10.0.0.1", 114.0);
        assert!(rl.is_ip_banned_at("10.0.0.1", 114.1));
        assert_eq!(rl.get_ip_ban_remaining_at("10.0.0.1", 114.1), 60); // ceil(59.9) == 60
        assert!(!rl.is_ip_banned_at("10.0.0.1", 174.1));

        // Key layer ban independent per (IP, key_id)
        rl.record_key_failure_at("10.0.0.2", 42, None, 200.0);
        assert!(!rl.is_key_banned_at("10.0.0.2", 42, 200.5));
        rl.record_key_failure_at("10.0.0.2", 42, None, 201.0);
        assert!(rl.is_key_banned_at("10.0.0.2", 42, 201.2));
        assert_eq!(rl.get_key_ban_remaining_at("10.0.0.2", 42, 201.2), 30); // ceil(29.8) == 30
        assert!(!rl.is_key_banned_at("10.0.0.3", 42, 201.2));
    }

    #[test]
    fn auth_facade_enforces_ip_ban_key_ban_admin_recovery_and_favorites_in_auth_db() {
        let dir = tempdir().unwrap();
        let paths = ResolvedStatePaths::resolve(dir.path(), dir.path(), None, None);
        let mut cfg = AuthRuntimeConfig::from_env(true);
        cfg.rate_limit = RateLimitSettings {
            ip: RateLimitLayerConfig {
                max_failures: 2,
                window_seconds: 60,
                ban_seconds: 120,
            },
            key: RateLimitLayerConfig {
                max_failures: 2,
                window_seconds: 60,
                ban_seconds: 120,
            },
        };
        let auth = AuthFacade::open(&paths, cfg).unwrap();
        let setup_tok = auth.setup_token().unwrap().unwrap();
        let (uid, _) = auth.setup_admin(&setup_tok, "admin", "StrongPass123").unwrap();
        let login = auth.login("admin", "StrongPass123").unwrap();

        // Trigger IP ban with 2 invalid xf- keys from 192.0.2.10
        for _ in 0..2 {
            let err = auth
                .authenticate(&AuthRequestContext {
                    method: "GET",
                    path: "/v1/models",
                    client_ip: "192.0.2.10",
                    bearer_token: Some("xf-invalidkey00000000000000000000000000000000000000"),
                    required_scopes: &["models:list"],
                })
                .unwrap_err();
            assert!(matches!(err, AuthError::Unauthorized(_)));
        }
        // Third call from same IP gets 429 IpBanned
        let banned = auth
            .authenticate(&AuthRequestContext {
                method: "GET",
                path: "/v1/models",
                client_ip: "192.0.2.10",
                bearer_token: Some(&login.access_token),
                required_scopes: &["models:list"],
            })
            .unwrap_err();
        assert!(matches!(banned, AuthError::IpBanned { retry_after } if retry_after >= 1));

        // Admin recovery bypass allows GET /v1/auth/me and /v1/admin/security/* even while IP banned!
        assert!(auth
            .authenticate(&AuthRequestContext {
                method: "GET",
                path: "/v1/admin/security/banned-ips",
                client_ip: "192.0.2.10",
                bearer_token: Some(&login.access_token),
                required_scopes: &["admin"],
            })
            .is_ok());

        // Unban IP and verify key_banned flow (disable key -> 2 failures -> re-enable -> 429 KeyBanned)
        assert!(auth.rate_limiter().unban_ip("192.0.2.10"));
        let created = auth
            .create_api_key_for_user(uid, Some("k1"), None, None, None, None, None, None)
            .unwrap();
        assert_eq!(auth.reveal_api_key(created.id).unwrap().unwrap(), created.key);

        // API key cannot access admin scopes (403)
        let forbidden = auth
            .authenticate(&AuthRequestContext {
                method: "GET",
                path: "/v1/admin/users",
                client_ip: "192.0.2.20",
                bearer_token: Some(&created.key),
                required_scopes: &["users:manage"],
            })
            .unwrap_err();
        assert!(matches!(forbidden, AuthError::Forbidden(_)));

        // Disable key, send 2 attempts -> records (IP, Key) ban
        auth.set_api_key_enabled(created.id, false).unwrap();
        for _ in 0..2 {
            let err = auth
                .authenticate(&AuthRequestContext {
                    method: "GET",
                    path: "/v1/models",
                    client_ip: "192.0.2.20",
                    bearer_token: Some(&created.key),
                    required_scopes: &["models:list"],
                })
                .unwrap_err();
            assert!(matches!(err, AuthError::Unauthorized(ref m) if m == "API key is disabled"));
        }
        auth.set_api_key_enabled(created.id, true).unwrap();
        let kb = auth
            .authenticate(&AuthRequestContext {
                method: "GET",
                path: "/v1/models",
                client_ip: "192.0.2.20",
                bearer_token: Some(&created.key),
                required_scopes: &["models:list"],
            })
            .unwrap_err();
        assert!(matches!(kb, AuthError::KeyBanned { retry_after } if retry_after >= 1));

        // Verify model_favorites lives in auth.db and is isolated per owner
        let favs = FavoritesStore::open(&paths.auth_db).unwrap();
        favs.add(Some(uid), "whisper-small").unwrap();
        favs.add(Some(uid), "CosyVoice2-0.5B").unwrap();
        favs.add(Some(uid), "whisper-small").unwrap(); // idempotent
        assert_eq!(
            favs.list(Some(uid)).unwrap(),
            vec!["CosyVoice2-0.5B", "whisper-small"]
        );
        assert!(favs.list(Some(999)).unwrap().is_empty());

        // P2 Unicode password min_length boundary: 4 Chinese chars = 12 UTF-8 bytes MUST fail (< 8 chars)
        let short_unicode = auth.change_password(uid, "密码密码");
        assert!(matches!(short_unicode, Err(AuthError::BadRequest(_))));
        // 8 Chinese chars MUST pass (matching Python len("密码密码密码密码") == 8)
        assert!(auth.change_password(uid, "密码密码密码密码").is_ok());
    }
}
