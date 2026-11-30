use chrono::{DateTime, Duration, NaiveDateTime, Utc};
use serde::Serialize;
use thiserror::Error;
use xf_config::{AuthRuntimeConfig, RateLimitLayerConfig, ResolvedStatePaths};

use crate::auth::api_key_crypto::{
    aes_decrypt_base64, aes_encrypt_base64, constant_time_eq, derive_encryption_key,
    generate_api_key, generate_urlsafe_token, hash_password, sha256_hex, verify_password,
};
use crate::auth::auth_sqlite::{
    ApiKeyRecord, ApiKeyUpdatePatch, AuthDbError, AuthSqlite, ModelPermission, UserRecord,
};
use crate::auth::authentication_audit::AuthenticationAudit;
use crate::auth::ip_key_rate_limit::IpKeyRateLimiter;
use crate::auth::jwt_token::JwtSigner;
use crate::auth::persisted_secret::load_or_create_persisted_secret;
use crate::auth::scope_alias::{
    normalize_scopes, API_KEY_ALLOWED_SCOPES, INITIAL_ADMIN_PERMISSIONS,
};

mod benchmark_credentials;

pub use benchmark_credentials::{BenchmarkCredential, BenchmarkIdentity};
use benchmark_credentials::BenchmarkCredentials;

pub const ERROR_CODE_IP_BANNED: &str = "ip_banned";
pub const ERROR_CODE_KEY_BANNED: &str = "key_banned";
const AUDIT_KEY_PREFIX_LEN: usize = 7;

#[derive(Debug, Clone, Serialize)]
pub struct LoginResponse {
    pub access_token: String,
    pub refresh_token: String,
    pub token_type: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub must_change_password: Option<bool>,
}

#[derive(Debug, Clone, Serialize)]
pub struct CreatedApiKeyResponse {
    pub id: i64,
    pub key: String,
    pub prefix: String,
    pub name: String,
}

#[derive(Debug, Clone)]
pub enum AuthenticatedPrincipal {
    JwtUser {
        user: UserRecord,
    },
    ApiKey {
        user: UserRecord,
        api_key: ApiKeyRecord,
    },
    Benchmark {
        user: UserRecord,
        model_uid: String,
    },
}

impl AuthenticatedPrincipal {
    pub fn user(&self) -> &UserRecord {
        match self {
            Self::JwtUser { user } | Self::ApiKey { user, .. } | Self::Benchmark { user, .. } => user,
        }
    }

    pub fn is_api_key(&self) -> bool {
        matches!(self, Self::ApiKey { .. })
    }
}

#[derive(Debug, Error)]
pub enum AuthError {
    #[error("{0}")]
    Unauthorized(String),
    #[error("{0}")]
    Forbidden(String),
    #[error("{0}")]
    BadRequest(String),
    #[error("{0}")]
    Conflict(String),
    #[error("{0}")]
    NotFound(String),
    #[error("Too many failed attempts. IP temporarily banned.")]
    IpBanned { retry_after: u64 },
    #[error("Too many failed attempts for this key.")]
    KeyBanned { retry_after: u64 },
    #[error("{0}")]
    Internal(String),
}

impl From<AuthDbError> for AuthError {
    fn from(value: AuthDbError) -> Self {
        match value {
            AuthDbError::ApiKeyNameRequired => Self::BadRequest(value.to_string()),
            AuthDbError::ApiKeyNameConflict => Self::Conflict(value.to_string()),
            other => Self::Internal(other.to_string()),
        }
    }
}

pub struct AuthRequestContext<'a> {
    pub method: &'a str,
    pub path: &'a str,
    pub client_ip: &'a str,
    pub bearer_token: Option<&'a str>,
    pub required_scopes: &'a [&'a str],
}

pub struct AuthFacade {
    db: AuthSqlite,
    jwt: JwtSigner,
    encryption_key: [u8; 32],
    rate_limiter: IpKeyRateLimiter,
    benchmark_credentials: BenchmarkCredentials,
    config: AuthRuntimeConfig,
}

impl AuthFacade {
    pub fn open(paths: &ResolvedStatePaths, config: AuthRuntimeConfig) -> anyhow::Result<Self> {
        let jwt_secret = load_or_create_persisted_secret(
            "XINFERENCE_AUTH_JWT_SECRET_KEY",
            &paths.jwt_secret_file,
        )?;
        let enc_key_str = load_or_create_persisted_secret(
            "XINFERENCE_AUTH_ENCRYPTION_KEY",
            &paths.encryption_key_file,
        )?;
        let db = AuthSqlite::open(&paths.auth_db)?;
        let _ = db.get_or_create_setup_token()?;

        Ok(Self {
            db,
            jwt: JwtSigner::new(jwt_secret, config.access_token_expire_minutes),
            encryption_key: derive_encryption_key(&enc_key_str),
            rate_limiter: IpKeyRateLimiter::new(config.rate_limit.clone()),
            benchmark_credentials: BenchmarkCredentials::default(),
            config,
        })
    }

    pub fn config(&self) -> &AuthRuntimeConfig {
        &self.config
    }

    pub fn rate_limiter(&self) -> &IpKeyRateLimiter {
        &self.rate_limiter
    }

    pub fn needs_setup(&self) -> Result<bool, AuthError> {
        Ok(self.db.user_count()? == 0)
    }

    pub fn setup_token(&self) -> Result<Option<String>, AuthError> {
        Ok(self.db.get_or_create_setup_token()?)
    }

    pub fn setup_admin(
        &self,
        setup_token: &str,
        username: &str,
        password: &str,
    ) -> Result<(i64, String), AuthError> {
        if !self.needs_setup()? {
            return Err(AuthError::Forbidden(
                "Setup already completed; an account already exists.".into(),
            ));
        }
        let expected = self.setup_token()?;
        let valid_tok = expected
            .as_deref()
            .map(|e| setup_token.is_ascii() && constant_time_eq(setup_token.trim(), e))
            .unwrap_or(false);
        if !valid_tok {
            return Err(AuthError::Forbidden("Invalid setup token.".into()));
        }
        if username.is_empty() || password.is_empty() {
            return Err(AuthError::BadRequest(
                "username and password required".into(),
            ));
        }
        if password.chars().count() < self.config.password_min_length {
            return Err(AuthError::BadRequest(format!(
                "Password must be at least {} characters",
                self.config.password_min_length
            )));
        }
        let hashed = hash_password(password)
            .map_err(|e| AuthError::Internal(format!("bcrypt failed: {e}")))?;
        let created = self.db.create_first_user(
            username,
            &hashed,
            INITIAL_ADMIN_PERMISSIONS,
            setup_token.trim(),
        )?;
        match created {
            Some(id) => Ok((id, username.to_string())),
            None => Err(AuthError::Forbidden(
                if !self.needs_setup()? {
                    "Setup already completed; an account already exists."
                } else {
                    "Invalid setup token."
                }
                .into(),
            )),
        }
    }

    fn issue_tokens_for_user(&self, user: &UserRecord) -> Result<LoginResponse, AuthError> {
        let access_token = self
            .jwt
            .mint(user.id, &user.username, &user.permissions, user.token_version)
            .map_err(|e| AuthError::Internal(e.to_string()))?;
        let refresh_token = generate_urlsafe_token(64);
        let refresh_hash = sha256_hex(&refresh_token);
        let expires_at = (Utc::now().naive_utc()
            + Duration::days(self.config.refresh_token_expire_days))
        .format("%Y-%m-%dT%H:%M:%S%.6f")
        .to_string();
        let issued = self.db.create_refresh_token_if_version_matches(
            user.id,
            user.token_version,
            &refresh_hash,
            &expires_at,
        )?;
        if issued.is_none() {
            return Err(AuthError::Unauthorized(
                "Could not issue credentials for user".into(),
            ));
        }
        Ok(LoginResponse {
            access_token,
            refresh_token,
            token_type: "bearer".to_string(),
            must_change_password: user.must_change_password.then_some(true),
        })
    }

    pub fn login(&self, username: &str, password: &str) -> Result<LoginResponse, AuthError> {
        let user = self
            .db
            .get_user_by_username(username, "local")?
            .filter(|u| u.enabled)
            .ok_or_else(|| AuthError::Unauthorized("Incorrect username or password".into()))?;
        let Some(ref hash) = user.password_hash else {
            return Err(AuthError::Unauthorized(
                "Incorrect username or password".into(),
            ));
        };
        if !verify_password(password, hash) {
            return Err(AuthError::Unauthorized(
                "Incorrect username or password".into(),
            ));
        }
        self.issue_tokens_for_user(&user)
    }

    /// Authenticate or auto-provision an OIDC user matching `xinference/api/oauth2/advanced/oidc.py`.
    pub fn login_or_provision_oidc(
        &self,
        sub: &str,
        preferred_username: &str,
    ) -> Result<LoginResponse, AuthError> {
        let existing = self.db.get_user_by_oidc_sub(sub)?;
        let user = match existing {
            Some(u) => u,
            None => {
                let default_perms = vec!["models:list".to_string()];
                match self
                    .db
                    .create_oidc_user(preferred_username, sub, &default_perms)
                {
                    Ok(u) => u,
                    Err(create_err) => match self.db.get_user_by_oidc_sub(sub)? {
                        Some(u) => u,
                        None => return Err(create_err.into()),
                    },
                }
            }
        };
        if !user.enabled {
            return Err(AuthError::Forbidden("User account is disabled".into()));
        }
        self.issue_tokens_for_user(&user)
    }

    pub fn refresh_access_token(&self, refresh_token: &str) -> Result<LoginResponse, AuthError> {
        let token_hash = sha256_hex(refresh_token);
        let rt = self
            .db
            .get_refresh_token(&token_hash)?
            .ok_or_else(|| AuthError::Unauthorized("Invalid or expired refresh token".into()))?;
        if is_expired_iso(&rt.expires_at) {
            let _ = self.db.delete_refresh_token(&token_hash);
            return Err(AuthError::Unauthorized(
                "Invalid or expired refresh token".into(),
            ));
        }
        let user = self
            .db
            .get_user_by_id(rt.user_id)?
            .filter(|u| u.enabled)
            .ok_or_else(|| {
                let _ = self.db.delete_refresh_token(&token_hash);
                AuthError::Unauthorized("Invalid or expired refresh token".into())
            })?;

        let new_refresh = generate_urlsafe_token(64);
        let new_hash = sha256_hex(&new_refresh);
        let new_expires = (Utc::now().naive_utc()
            + Duration::days(self.config.refresh_token_expire_days))
        .format("%Y-%m-%dT%H:%M:%S%.6f")
        .to_string();
        if self
            .db
            .rotate_refresh_token(&token_hash, &new_hash, &new_expires)?
            .is_none()
        {
            return Err(AuthError::Unauthorized(
                "Invalid or expired refresh token".into(),
            ));
        }
        let access_token = self
            .jwt
            .mint(user.id, &user.username, &user.permissions, user.token_version)
            .map_err(|e| AuthError::Internal(e.to_string()))?;
        Ok(LoginResponse {
            access_token,
            refresh_token: new_refresh,
            token_type: "bearer".to_string(),
            must_change_password: None,
        })
    }

    pub fn logout(&self, refresh_token: &str) -> Result<bool, AuthError> {
        Ok(self.db.delete_refresh_token(&sha256_hex(refresh_token))?)
    }

    pub fn list_users(&self) -> Result<Vec<UserRecord>, AuthError> {
        Ok(self.db.list_users()?)
    }

    pub fn list_users_filtered(&self, source: Option<&str>) -> Result<Vec<UserRecord>, AuthError> {
        Ok(self.db.list_users_filtered(source)?)
    }

    pub fn get_user_by_id(&self, user_id: i64) -> Result<Option<UserRecord>, AuthError> {
        Ok(self.db.get_user_by_id(user_id)?)
    }

    fn reject_permission_escalation(
        caller: &UserRecord,
        requested: &[String],
    ) -> Result<(), AuthError> {
        let caller_scopes = normalize_scopes(caller.permissions.iter().map(String::as_str));
        if caller_scopes.contains("admin") {
            return Ok(());
        }
        let escalated: Vec<&str> = requested
            .iter()
            .map(String::as_str)
            .filter(|p| !caller_scopes.contains(*p))
            .collect();
        if !escalated.is_empty() {
            return Err(AuthError::Forbidden(format!(
                "Cannot grant permissions you do not hold: {escalated:?}"
            )));
        }
        Ok(())
    }

    fn reject_admin_target_takeover(
        caller: &UserRecord,
        target: &UserRecord,
    ) -> Result<(), AuthError> {
        let caller_scopes = normalize_scopes(caller.permissions.iter().map(String::as_str));
        if caller_scopes.contains("admin") {
            return Ok(());
        }
        if normalize_scopes(target.permissions.iter().map(String::as_str)).contains("admin") {
            return Err(AuthError::Forbidden(
                "Non-admin cannot perform this action on an admin user".into(),
            ));
        }
        Ok(())
    }

    pub fn create_user_for_caller(
        &self,
        caller: &UserRecord,
        username: &str,
        password: &str,
        permissions: &[String],
    ) -> Result<i64, AuthError> {
        Self::reject_permission_escalation(caller, permissions)?;
        self.create_user(username, password, permissions)
    }

    pub fn update_user_for_caller(
        &self,
        caller: &UserRecord,
        user_id: i64,
        enabled: Option<bool>,
        permissions: Option<&[String]>,
    ) -> Result<(), AuthError> {
        let found = if enabled.is_none() && permissions.is_none() {
            self.db.get_user_by_id(user_id)?.is_some()
        } else {
            self.db.update_user(
                user_id,
                enabled,
                permissions,
                |target| -> Result<(), AuthError> {
                    Self::reject_admin_target_takeover(caller, target)?;
                    if let Some(perms) = permissions {
                        Self::reject_permission_escalation(caller, perms)?;
                    }
                    Ok(())
                },
            )?
        };
        found
            .then_some(())
            .ok_or_else(|| AuthError::NotFound("User not found".into()))
    }

    pub fn update_user_permissions_for_caller(
        &self,
        caller: &UserRecord,
        user_id: i64,
        permissions: &[String],
    ) -> Result<(), AuthError> {
        self.update_user_for_caller(caller, user_id, None, Some(permissions))
    }

    pub fn delete_user_for_caller(
        &self,
        caller: &UserRecord,
        user_id: i64,
    ) -> Result<(), AuthError> {
        let found = self.db.delete_user(user_id, |target| {
            Self::reject_admin_target_takeover(caller, target)
        })?;
        found
            .then_some(())
            .ok_or_else(|| AuthError::NotFound("User not found".into()))
    }

    pub fn create_user(
        &self,
        username: &str,
        password: &str,
        permissions: &[String],
    ) -> Result<i64, AuthError> {
        if username.is_empty() || password.is_empty() {
            return Err(AuthError::BadRequest(
                "username and password required".into(),
            ));
        }
        if password.chars().count() < self.config.password_min_length {
            return Err(AuthError::BadRequest(format!(
                "Password must be at least {} characters",
                self.config.password_min_length
            )));
        }
        if self.db.get_user_by_username(username, "local")?.is_some() {
            return Err(AuthError::Conflict("User already exists".into()));
        }
        let hashed = hash_password(password)
            .map_err(|e| AuthError::Internal(format!("bcrypt failed: {e}")))?;
        Ok(self
            .db
            .create_user(username, Some(&hashed), "local", true, false, permissions)?)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn create_api_key_for_user(
        &self,
        user_id: i64,
        name: Option<&str>,
        description: Option<&str>,
        expires_at: Option<&str>,
        rate_limit_max_failures: Option<i64>,
        rate_limit_window_seconds: Option<i64>,
        rate_limit_ban_seconds: Option<i64>,
        model_permissions: Option<Vec<ModelPermission>>,
    ) -> Result<CreatedApiKeyResponse, AuthError> {
        let plaintext = generate_api_key();
        let key_hash = sha256_hex(&plaintext);
        let key_encrypted = aes_encrypt_base64(&plaintext, &self.encryption_key)
            .map_err(|e| AuthError::Internal(e.to_string()))?;
        let key_prefix = plaintext[..7].to_string();
        let perms = match model_permissions {
            Some(p) if !p.is_empty() => p,
            _ => vec![ModelPermission {
                permission_type: "all".to_string(),
                permission_value: None,
            }],
        };
        let id = self.db.create_api_key(
            user_id,
            &key_hash,
            &key_encrypted,
            &key_prefix,
            name,
            description,
            expires_at,
            rate_limit_max_failures,
            rate_limit_window_seconds,
            rate_limit_ban_seconds,
            &perms,
        )?;
        let saved = self
            .db
            .get_api_key_by_id(id)?
            .ok_or_else(|| AuthError::Internal("Failed to reload created API key".into()))?;
        Ok(CreatedApiKeyResponse {
            id,
            key: plaintext,
            prefix: key_prefix,
            name: saved.name,
        })
    }

    pub fn list_api_keys(&self, user_id: Option<i64>) -> Result<Vec<ApiKeyRecord>, AuthError> {
        Ok(self.db.list_api_keys(user_id)?)
    }

    /// Return the current counts of active and expired enabled API keys, respectively.
    pub fn api_key_counts(&self) -> Result<(usize, usize), AuthError> {
        let expirations = self.db.enabled_api_key_expirations()?;
        let now = Utc::now();
        let expired = expirations
            .iter()
            .flatten()
            .filter(|expires_at| is_expired_at(expires_at, now))
            .count();
        Ok((expirations.len() - expired, expired))
    }

    pub fn get_api_key_by_id(&self, key_id: i64) -> Result<Option<ApiKeyRecord>, AuthError> {
        Ok(self.db.get_api_key_by_id(key_id)?)
    }

    pub fn set_api_key_enabled(&self, key_id: i64, enabled: bool) -> Result<bool, AuthError> {
        Ok(self.db.set_api_key_enabled(key_id, enabled)?)
    }

    pub fn update_api_key(
        &self,
        key_id: i64,
        patch: &ApiKeyUpdatePatch,
        model_permissions: Option<&[ModelPermission]>,
    ) -> Result<bool, AuthError> {
        Ok(self.db.update_api_key(key_id, patch, model_permissions)?)
    }

    pub fn set_api_key_model_permissions(
        &self,
        key_id: i64,
        permissions: &[ModelPermission],
    ) -> Result<bool, AuthError> {
        self.update_api_key(key_id, &ApiKeyUpdatePatch::default(), Some(permissions))
    }

    pub fn delete_api_key(&self, key_id: i64) -> Result<bool, AuthError> {
        Ok(self.db.delete_api_key(key_id)?)
    }

    pub fn reveal_api_key(&self, key_id: i64) -> Result<Option<String>, AuthError> {
        let Some(rec) = self.db.get_api_key_by_id(key_id)? else {
            return Ok(None);
        };
        Ok(aes_decrypt_base64(&rec.key_encrypted, &self.encryption_key))
    }

    pub fn change_password(&self, user_id: i64, new_password: &str) -> Result<(), AuthError> {
        if new_password.chars().count() < self.config.password_min_length {
            return Err(AuthError::BadRequest(format!(
                "Password must be at least {} characters",
                self.config.password_min_length
            )));
        }
        let hashed = hash_password(new_password)
            .map_err(|e| AuthError::Internal(format!("bcrypt failed: {e}")))?;
        self.db
            .update_password_and_revoke_tokens(user_id, &hashed)?;
        Ok(())
    }

    /// 1:1 implementation of `v4.2.0` `routes.py::change_password` (`PUT /v1/admin/users/{user_id}/password`).
    pub fn change_password_for_caller(
        &self,
        caller: &UserRecord,
        target_user_id: i64,
        has_current_password_field: bool,
        current_password: Option<&str>,
        new_password: &str,
    ) -> Result<(), AuthError> {
        let caller_scopes = normalize_scopes(caller.permissions.iter().map(String::as_str));
        let caller_is_admin = caller_scopes.contains("admin");
        let manages_users = caller_is_admin || caller_scopes.contains("users:manage");

        if caller.id != target_user_id && !manages_users {
            return Err(AuthError::Forbidden(
                "Cannot change another user's password".into(),
            ));
        }

        let target = self
            .db
            .get_user_by_id(target_user_id)?
            .ok_or_else(|| AuthError::NotFound("User not found".into()))?;
        if target.source != "local" {
            return Err(AuthError::BadRequest(
                "Only local users can change password".into(),
            ));
        }

        let target_is_admin =
            normalize_scopes(target.permissions.iter().map(String::as_str)).contains("admin");
        if target_is_admin && !caller_is_admin {
            return Err(AuthError::Forbidden(
                "Only admin users can modify admin accounts".into(),
            ));
        }

        if !target.must_change_password
            && (!manages_users || (caller.id == target_user_id && has_current_password_field))
        {
            let ok = match (current_password, target.password_hash.as_deref()) {
                (Some(cur), Some(hash)) => verify_password(cur, hash),
                _ => false,
            };
            if !ok {
                return Err(AuthError::Forbidden(
                    "Current password is incorrect".into(),
                ));
            }
        }

        if new_password.is_empty() {
            return Err(AuthError::BadRequest("new_password required".into()));
        }
        self.change_password(target_user_id, new_password)
    }

    /// Authenticate request enforcing `v4.2.0` IP ban, `(IP, Key)` ban, exact 401/403/429 semantics,
    /// admin IP-ban recovery bypass, and API key scope cap (`models:read`/`models:list`).
    pub fn authenticate(
        &self,
        ctx: &AuthRequestContext<'_>,
    ) -> Result<AuthenticatedPrincipal, AuthError> {
        self.authenticate_inner(ctx, &mut AuthenticationAudit::default())
    }

    pub fn authenticate_with_audit(
        &self,
        ctx: &AuthRequestContext<'_>,
        audit: &mut AuthenticationAudit,
    ) -> Result<AuthenticatedPrincipal, AuthError> {
        let result = self.authenticate_inner(ctx, audit);
        match &result {
            Ok(principal) => {
                audit.user.clone_from(&principal.user().username);
                audit.status = "";
            }
            Err(AuthError::Internal(_)) => audit.status = "",
            Err(_) => {
                if let Some(user) = audit.key_owner_id.and_then(|id| self.db.get_user_by_id(id).ok().flatten()) {
                    audit.user = user.username;
                }
            }
        }
        result
    }

    fn authenticate_inner(
        &self,
        ctx: &AuthRequestContext<'_>,
        audit: &mut AuthenticationAudit,
    ) -> Result<AuthenticatedPrincipal, AuthError> {
        let token = ctx.bearer_token.map(str::trim).filter(|s| !s.is_empty());

        // 1. IP ban check (with v4.2.0 admin recovery bypass for `/v1/admin/security/*` and `GET /v1/auth/me`).
        if !ctx.client_ip.is_empty()
            && self.rate_limiter.is_ip_banned(ctx.client_ip)
            && !self.can_recover_ip_ban(ctx.method, ctx.path, token)
        {
            audit.status = ERROR_CODE_IP_BANNED;
            let retry_after = self.rate_limiter.get_ip_ban_remaining(ctx.client_ip).max(1);
            return Err(AuthError::IpBanned { retry_after });
        }

        let Some(token) = token else {
            audit.status = "no_credentials";
            return Err(AuthError::Unauthorized(
                "Could not validate credentials".into(),
            ));
        };

        // Job credentials and API keys are looked up by SHA-256 hash.
        let key_hash = sha256_hex(token);
        if let Some(result) = self.authenticate_benchmark_credential(ctx, &key_hash) {
            audit.auth_type = "benchmark";
            audit.status = "invalid_benchmark_credential";
            return result;
        }
        if let Some(api_key) = self.db.get_api_key_by_hash(&key_hash)? {
            audit.auth_type = "api_key";
            audit.api_key_name.clone_from(&api_key.name);
            audit.api_key_prefix.clone_from(&api_key.key_prefix);
            audit.key_owner_id = Some(api_key.user_id);
            let is_expired = api_key
                .expires_at
                .as_deref()
                .map(is_expired_iso)
                .unwrap_or(false);

            // Check (IP, Key) ban BEFORE or after validity? Upstream checks validity first to record failure,
            // then checks key_banned; if already banned while disabled/expired, verify exact upstream order:
            // auth_service.py#L627-L701:
            if !api_key.enabled || is_expired {
                if !ctx.client_ip.is_empty() {
                    let per_key_cfg = api_key.rate_limit_max_failures.filter(|&m| m > 0).map(|m| {
                        RateLimitLayerConfig {
                            max_failures: m as usize,
                            window_seconds: api_key
                                .rate_limit_window_seconds
                                .filter(|&w| w > 0)
                                .unwrap_or(300) as u64,
                            ban_seconds: api_key
                                .rate_limit_ban_seconds
                                .filter(|&b| b > 0)
                                .unwrap_or(300) as u64,
                        }
                    });
                    self.rate_limiter
                        .record_key_failure(ctx.client_ip, api_key.id, per_key_cfg);
                }
                if is_expired {
                    audit.status = "key_expired";
                    return Err(AuthError::Unauthorized("API key has expired".into()));
                }
                audit.status = "key_disabled";
                return Err(AuthError::Unauthorized("API key is disabled".into()));
            }

            if !ctx.client_ip.is_empty()
                && self.rate_limiter.is_key_banned(ctx.client_ip, api_key.id)
            {
                audit.status = ERROR_CODE_KEY_BANNED;
                let retry_after = self
                    .rate_limiter
                    .get_key_ban_remaining(ctx.client_ip, api_key.id)
                    .max(1);
                return Err(AuthError::KeyBanned { retry_after });
            }

            // API keys are strictly limited to `models:read` and `models:list` (`auth_service.py:703`).
            for &req in ctx.required_scopes {
                if !API_KEY_ALLOWED_SCOPES.contains(&req) {
                    audit.status = "insufficient_scope";
                    return Err(AuthError::Forbidden(
                        "API keys can only access model query and inference endpoints".into(),
                    ));
                }
            }

            audit.status = "invalid_key";
            let user = self
                .db
                .get_user_by_id(api_key.user_id)?
                .filter(|u| u.enabled)
                .ok_or_else(|| AuthError::Unauthorized("Could not validate credentials".into()))?;
            if user.must_change_password {
                audit.status = "must_change_password";
                return Err(AuthError::Forbidden(
                    "Password change required before using this account.".into(),
                ));
            }
            audit.status = "insufficient_scope";
            check_user_scopes(&user.permissions, ctx.required_scopes)?;
            if !ctx.client_ip.is_empty() {
                self.rate_limiter.reset_key(ctx.client_ip, api_key.id);
            }
            return Ok(AuthenticatedPrincipal::ApiKey { user, api_key });
        }

        // Unknown API-key-shaped token triggers IP failure tracking (`auth_service.py:759`).
        if token.starts_with("sk-") || token.starts_with("xf-") {
            audit.auth_type = "api_key";
            audit.status = "invalid_key";
            if token.chars().nth(AUDIT_KEY_PREFIX_LEN).is_some() {
                audit.api_key_prefix = token.chars().take(AUDIT_KEY_PREFIX_LEN).collect();
            }
            if !ctx.client_ip.is_empty() {
                self.rate_limiter.record_invalid_key(ctx.client_ip);
            }
            return Err(AuthError::Unauthorized(
                "Could not validate credentials".into(),
            ));
        }

        // 3. HS256 JWT verification + token_version check + live DB permissions.
        audit.auth_type = "jwt";
        audit.status = "invalid_token";
        let Some(claims) = self.verify_access_token_live(token) else {
            if !ctx.client_ip.is_empty() && !self.jwt.is_naturally_expired(token) {
                self.rate_limiter.record_invalid_key(ctx.client_ip);
            }
            return Err(AuthError::Unauthorized(
                "Could not validate credentials".into(),
            ));
        };

        audit.user.clone_from(&claims.sub);
        let user = self
            .db
            .get_user_by_id(claims.user_id)?
            .filter(|u| u.token_version == claims.token_version)
            .ok_or_else(|| AuthError::Unauthorized("Could not validate credentials".into()))?;
        if !user.enabled {
            audit.status = "user_disabled";
            return Err(AuthError::Unauthorized("Could not validate credentials".into()));
        }

        if user.must_change_password && !is_own_password_change(ctx.method, ctx.path, user.id) {
            audit.status = "must_change_password";
            return Err(AuthError::Forbidden(
                "Password change required before using this account.".into(),
            ));
        }

        audit.status = "insufficient_scope";
        check_user_scopes(&user.permissions, ctx.required_scopes)?;
        Ok(AuthenticatedPrincipal::JwtUser { user })
    }

    fn verify_access_token_live(&self, token: &str) -> Option<crate::auth::jwt_token::AccessTokenClaims> {
        let claims = self.jwt.verify_valid(token)?;
        let current_ver = self.db.get_user_token_version(claims.user_id).ok()??;
        (claims.token_version == current_ver).then_some(claims)
    }

    fn can_recover_ip_ban(&self, method: &str, path: &str, token: Option<&str>) -> bool {
        let is_security = path.starts_with("/v1/admin/security/")
            || (path.starts_with("/v1/admin/keys/")
                && (path.ends_with("/banned")
                    || path.ends_with("/unban")
                    || path.ends_with("/unban-all")));
        let is_me = method == "GET" && path == "/v1/auth/me";
        if !(is_security || is_me) {
            return false;
        }
        let Some(tok) = token else {
            return false;
        };
        let Some(claims) = self.verify_access_token_live(tok) else {
            return false;
        };
        let Ok(Some(user)) = self.db.get_user_by_id(claims.user_id) else {
            return false;
        };
        user.enabled
            && !user.must_change_password
            && normalize_scopes(user.permissions.iter().map(String::as_str)).contains("admin")
    }
}

fn is_own_password_change(method: &str, path: &str, user_id: i64) -> bool {
    if method != "PUT" {
        return false;
    }
    let segs: Vec<&str> = path.split('/').collect();
    if segs.len() < 3 {
        return false;
    }
    let n = segs.len();
    if segs[n - 1] != "password" || segs[n - 3] != "users" {
        return false;
    }
    let id_seg = segs[n - 2];
    !id_seg.is_empty()
        && id_seg.bytes().all(|b| b.is_ascii_digit())
        && id_seg.parse::<i64>().ok() == Some(user_id)
}

fn check_user_scopes(user_permissions: &[String], required: &[&str]) -> Result<(), AuthError> {
    if required.is_empty() {
        return Ok(());
    }
    let scopes = normalize_scopes(user_permissions.iter().map(String::as_str));
    if scopes.contains("admin") {
        return Ok(());
    }
    for &req in required {
        if !scopes.contains(req) {
            return Err(AuthError::Forbidden("Not enough permissions".into()));
        }
    }
    Ok(())
}

fn is_expired_iso(iso: &str) -> bool {
    is_expired_at(iso, Utc::now())
}

fn is_expired_at(iso: &str, now: DateTime<Utc>) -> bool {
    if let Ok(dt) = DateTime::parse_from_rfc3339(iso) {
        return now > dt.with_timezone(&Utc);
    }
    if let Ok(naive) = NaiveDateTime::parse_from_str(iso, "%Y-%m-%dT%H:%M:%S%.f")
        .or_else(|_| NaiveDateTime::parse_from_str(iso, "%Y-%m-%dT%H:%M:%S"))
        .or_else(|_| NaiveDateTime::parse_from_str(iso, "%Y-%m-%d %H:%M:%S"))
    {
        return now.naive_utc() > naive;
    }
    false
}

#[cfg(test)]
mod transaction_tests;
