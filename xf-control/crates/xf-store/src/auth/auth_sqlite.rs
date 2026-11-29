use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use rusqlite::{params, Connection, OptionalExtension, TransactionBehavior};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::auth::api_key_crypto::{constant_time_eq, generate_urlsafe_token};

pub const API_KEY_NAME_REQUIRED_MESSAGE: &str = "API key name is required";
pub const API_KEY_NAME_CONFLICT_MESSAGE: &str = "API key name already exists";
const USER_ID_SEQUENCE_KEY: &str = "_user_id_sequence";

const SCHEMA_SQL: &str = r#"
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY,
    username TEXT NOT NULL,
    password_hash TEXT,
    source TEXT NOT NULL DEFAULT 'local',
    oidc_sub TEXT,
    enabled INTEGER DEFAULT 1,
    must_change_password INTEGER DEFAULT 0,
    token_version INTEGER NOT NULL DEFAULT 0,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_users_source_username ON users(source, username);
CREATE UNIQUE INDEX IF NOT EXISTS idx_users_oidc_sub ON users(oidc_sub) WHERE oidc_sub IS NOT NULL;

CREATE TABLE IF NOT EXISTS user_permissions (
    user_id INTEGER NOT NULL,
    permission TEXT NOT NULL,
    PRIMARY KEY (user_id, permission),
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS api_keys (
    id INTEGER PRIMARY KEY,
    user_id INTEGER NOT NULL,
    key_hash TEXT UNIQUE NOT NULL,
    key_encrypted TEXT NOT NULL,
    key_prefix TEXT NOT NULL,
    name TEXT NOT NULL CHECK (length(trim(name, char(9) || char(10) || char(11) || char(12) || char(13) || ' ')) > 0),
    description TEXT,
    enabled INTEGER DEFAULT 1,
    expires_at TIMESTAMP,
    encryption_version INTEGER DEFAULT 1,
    rate_limit_max_failures INTEGER,
    rate_limit_window_seconds INTEGER,
    rate_limit_ban_seconds INTEGER,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_api_keys_name_unique
    ON api_keys(lower(trim(name, char(9) || char(10) || char(11) || char(12) || char(13) || ' ')));

CREATE TABLE IF NOT EXISTS api_key_model_permissions (
    id INTEGER PRIMARY KEY,
    api_key_id INTEGER NOT NULL,
    permission_type TEXT NOT NULL,
    permission_value TEXT,
    UNIQUE(api_key_id, permission_type, permission_value),
    FOREIGN KEY (api_key_id) REFERENCES api_keys(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS refresh_tokens (
    id INTEGER PRIMARY KEY,
    user_id INTEGER NOT NULL,
    token_hash TEXT UNIQUE NOT NULL,
    expires_at TIMESTAMP NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS system_config (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"#;

#[derive(Debug, Error)]
pub enum AuthDbError {
    #[error("{API_KEY_NAME_REQUIRED_MESSAGE}")]
    ApiKeyNameRequired,
    #[error("{API_KEY_NAME_CONFLICT_MESSAGE}")]
    ApiKeyNameConflict,
    #[error("SQLite error: {0}")]
    Sqlite(#[from] rusqlite::Error),
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UserRecord {
    pub id: i64,
    pub username: String,
    pub password_hash: Option<String>,
    pub source: String,
    pub oidc_sub: Option<String>,
    pub enabled: bool,
    pub must_change_password: bool,
    pub token_version: i64,
    pub created_at: Option<String>,
    pub permissions: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ModelPermission {
    pub permission_type: String,
    pub permission_value: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ApiKeyRecord {
    pub id: i64,
    pub user_id: i64,
    pub key_hash: String,
    pub key_encrypted: String,
    pub key_prefix: String,
    pub name: String,
    pub description: Option<String>,
    pub enabled: bool,
    pub expires_at: Option<String>,
    pub encryption_version: i64,
    pub rate_limit_max_failures: Option<i64>,
    pub rate_limit_window_seconds: Option<i64>,
    pub rate_limit_ban_seconds: Option<i64>,
    pub created_at: Option<String>,
    pub model_permissions: Vec<ModelPermission>,
}

#[derive(Debug, Clone, Default)]
pub struct ApiKeyUpdatePatch {
    pub name: Option<String>,
    pub description: Option<Option<String>>,
    pub enabled: Option<bool>,
    pub expires_at: Option<Option<String>>,
    pub rate_limit_max_failures: Option<Option<i64>>,
    pub rate_limit_window_seconds: Option<Option<i64>>,
    pub rate_limit_ban_seconds: Option<Option<i64>>,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct RefreshTokenRecord {
    pub id: i64,
    pub user_id: i64,
    pub token_hash: String,
    pub expires_at: String,
    pub created_at: Option<String>,
}

pub(crate) struct AuthSqlite {
    path: PathBuf,
    lock: Mutex<()>,
}

impl AuthSqlite {
    pub(crate) fn open(path: &Path) -> Result<Self, AuthDbError> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let db = Self {
            path: path.to_path_buf(),
            lock: Mutex::new(()),
        };
        db.init_schema()?;
        Ok(db)
    }

    fn connect(&self) -> Result<Connection, AuthDbError> {
        let conn = Connection::open(&self.path)?;
        conn.pragma_update(None, "journal_mode", "WAL")?;
        conn.pragma_update(None, "foreign_keys", "ON")?;
        conn.busy_timeout(std::time::Duration::from_secs(5))?;
        Ok(conn)
    }

    fn init_schema(&self) -> Result<(), AuthDbError> {
        let _g = self.lock.lock().unwrap();
        let conn = self.connect()?;
        conn.execute_batch(SCHEMA_SQL)?;
        let api_cols = table_columns(&conn, "api_keys")?;
        if !api_cols.contains("description") {
            conn.execute("ALTER TABLE api_keys ADD COLUMN description TEXT", [])?;
        }
        let user_cols = table_columns(&conn, "users")?;
        if !user_cols.contains("oidc_sub") {
            conn.execute("ALTER TABLE users ADD COLUMN oidc_sub TEXT", [])?;
        }
        if !user_cols.contains("token_version") {
            conn.execute(
                "ALTER TABLE users ADD COLUMN token_version INTEGER NOT NULL DEFAULT 0",
                [],
            )?;
        }
        sync_user_id_sequence(&conn)?;
        Ok(())
    }

    fn with_immediate_tx<T, E>(&self, op: impl FnOnce(&Connection) -> Result<T, E>) -> Result<T, E>
    where
        E: From<AuthDbError>,
    {
        let _g = self.lock.lock().unwrap();
        self.with_transaction(TransactionBehavior::Immediate, op)
    }

    fn with_transaction<T, E>(
        &self,
        behavior: TransactionBehavior,
        op: impl FnOnce(&Connection) -> Result<T, E>,
    ) -> Result<T, E>
    where
        E: From<AuthDbError>,
    {
        let mut conn = self.connect()?;
        let tx = conn
            .transaction_with_behavior(behavior)
            .map_err(AuthDbError::from)?;
        let result = op(&tx)?;
        tx.commit().map_err(AuthDbError::from)?;
        Ok(result)
    }

    pub(crate) fn user_count(&self) -> Result<i64, AuthDbError> {
        let conn = self.connect()?;
        Ok(conn.query_row("SELECT COUNT(*) FROM users", [], |r| r.get(0))?)
    }

    pub(crate) fn get_or_create_setup_token(&self) -> Result<Option<String>, AuthDbError> {
        self.with_immediate_tx(|conn| {
            let has_user: Option<i64> = conn
                .query_row("SELECT 1 FROM users LIMIT 1", [], |r| r.get(0))
                .optional()?;
            if has_user.is_some() {
                conn.execute("DELETE FROM system_config WHERE key = 'setup_token'", [])?;
                return Ok(None);
            }
            if let Some(tok) = conn
                .query_row(
                    "SELECT value FROM system_config WHERE key = 'setup_token'",
                    [],
                    |r| r.get::<_, String>(0),
                )
                .optional()?
            {
                return Ok(Some(tok));
            }
            let tok = generate_urlsafe_token(32);
            conn.execute(
                "INSERT INTO system_config (key, value) VALUES ('setup_token', ?1)",
                params![tok],
            )?;
            Ok(Some(tok))
        })
    }

    pub(crate) fn create_first_user(
        &self,
        username: &str,
        password_hash: &str,
        permissions: &[&str],
        setup_token: &str,
    ) -> Result<Option<i64>, AuthDbError> {
        self.with_immediate_tx(|conn| {
            let cnt: i64 = conn.query_row("SELECT COUNT(*) FROM users", [], |r| r.get(0))?;
            if cnt > 0 {
                return Ok(None);
            }
            let stored: Option<String> = conn
                .query_row(
                    "SELECT value FROM system_config WHERE key = 'setup_token'",
                    [],
                    |r| r.get(0),
                )
                .optional()?;
            let Some(expected) = stored else {
                return Ok(None);
            };
            if !setup_token.is_ascii() || !constant_time_eq(setup_token.trim(), &expected) {
                return Ok(None);
            }
            let uid = insert_user(
                conn,
                username,
                Some(password_hash),
                "local",
                None,
                true,
                false,
                permissions,
            )?;
            conn.execute("DELETE FROM system_config WHERE key = 'setup_token'", [])?;
            Ok(Some(uid))
        })
    }

    pub(crate) fn create_user(
        &self,
        username: &str,
        password_hash: Option<&str>,
        source: &str,
        enabled: bool,
        must_change_password: bool,
        permissions: &[String],
    ) -> Result<i64, AuthDbError> {
        let perm_refs: Vec<&str> = permissions.iter().map(String::as_str).collect();
        self.with_immediate_tx(|conn| {
            insert_user(
                conn,
                username,
                password_hash,
                source,
                None,
                enabled,
                must_change_password,
                &perm_refs,
            )
        })
    }

    pub(crate) fn create_oidc_user(
        &self,
        username: &str,
        oidc_sub: &str,
        permissions: &[String],
    ) -> Result<UserRecord, AuthDbError> {
        let perm_refs: Vec<&str> = permissions.iter().map(String::as_str).collect();
        self.with_immediate_tx(|conn| {
            let uid = insert_user(
                conn,
                username,
                None,
                "oidc",
                Some(oidc_sub),
                true,
                false,
                &perm_refs,
            )?;
            load_user_by_id(conn, uid)?
                .ok_or_else(|| AuthDbError::Sqlite(rusqlite::Error::QueryReturnedNoRows))
        })
    }

    pub(crate) fn get_user_by_oidc_sub(
        &self,
        oidc_sub: &str,
    ) -> Result<Option<UserRecord>, AuthDbError> {
        self.with_transaction(TransactionBehavior::Deferred, |conn| {
            let mut user = conn
                .query_row(
                    "SELECT id, username, password_hash, source, oidc_sub, enabled, must_change_password, token_version, created_at FROM users WHERE oidc_sub = ?1",
                    params![oidc_sub],
                    row_to_user_base,
                )
                .optional()?;
            if let Some(user) = &mut user {
                user.permissions = load_user_permissions(conn, user.id)?;
            }
            Ok(user)
        })
    }

    pub(crate) fn get_user_by_id(&self, user_id: i64) -> Result<Option<UserRecord>, AuthDbError> {
        self.with_transaction(TransactionBehavior::Deferred, |conn| {
            load_user_by_id(conn, user_id)
        })
    }

    pub(crate) fn get_user_by_username(
        &self,
        username: &str,
        source: &str,
    ) -> Result<Option<UserRecord>, AuthDbError> {
        self.with_transaction(TransactionBehavior::Deferred, |conn| {
            let mut user = conn
                .query_row(
                    "SELECT id, username, password_hash, source, oidc_sub, enabled, must_change_password, token_version, created_at FROM users WHERE username = ?1 AND source = ?2",
                    params![username, source],
                    row_to_user_base,
                )
                .optional()?;
            if let Some(user) = &mut user {
                user.permissions = load_user_permissions(conn, user.id)?;
            }
            Ok(user)
        })
    }

    pub(crate) fn list_users(&self) -> Result<Vec<UserRecord>, AuthDbError> {
        self.list_users_filtered(None)
    }

    pub(crate) fn list_users_filtered(
        &self,
        source: Option<&str>,
    ) -> Result<Vec<UserRecord>, AuthDbError> {
        let conn = self.connect()?;
        let mut out = Vec::new();
        if let Some(src) = source {
            let mut stmt = conn.prepare(
                "SELECT id, username, password_hash, source, oidc_sub, enabled, must_change_password, token_version, created_at FROM users WHERE source = ?1 ORDER BY id",
            )?;
            for r in stmt.query_map(params![src], row_to_user_base)? {
                let mut u = r?;
                u.permissions = load_user_permissions(&conn, u.id)?;
                out.push(u);
            }
        } else {
            let mut stmt = conn.prepare(
                "SELECT id, username, password_hash, source, oidc_sub, enabled, must_change_password, token_version, created_at FROM users ORDER BY id",
            )?;
            for r in stmt.query_map([], row_to_user_base)? {
                let mut u = r?;
                u.permissions = load_user_permissions(&conn, u.id)?;
                out.push(u);
            }
        }
        Ok(out)
    }

    pub(crate) fn update_user<E>(
        &self,
        user_id: i64,
        enabled: Option<bool>,
        permissions: Option<&[String]>,
        authorize: impl FnOnce(&UserRecord) -> Result<(), E>,
    ) -> Result<bool, E>
    where
        E: From<AuthDbError>,
    {
        self.with_user_write(user_id, authorize, |conn| {
            match enabled {
                Some(true) => {
                    conn.execute(
                        "UPDATE users SET enabled = 1 WHERE id = ?1",
                        params![user_id],
                    )?;
                }
                Some(false) => {
                    conn.execute(
                        "UPDATE users SET enabled = 0, token_version = token_version + 1 WHERE id = ?1",
                        params![user_id],
                    )?;
                    conn.execute(
                        "DELETE FROM refresh_tokens WHERE user_id = ?1",
                        params![user_id],
                    )?;
                }
                None => {}
            }
            if let Some(permissions) = permissions {
                conn.execute(
                    "DELETE FROM user_permissions WHERE user_id = ?1",
                    params![user_id],
                )?;
                for permission in permissions {
                    conn.execute(
                        "INSERT OR IGNORE INTO user_permissions (user_id, permission) VALUES (?1, ?2)",
                        params![user_id, permission],
                    )?;
                }
            }
            Ok(())
        })
    }

    pub(crate) fn delete_user<E>(
        &self,
        user_id: i64,
        authorize: impl FnOnce(&UserRecord) -> Result<(), E>,
    ) -> Result<bool, E>
    where
        E: From<AuthDbError>,
    {
        self.with_user_write(user_id, authorize, |conn| {
            conn.execute(
                "DELETE FROM refresh_tokens WHERE user_id = ?1",
                params![user_id],
            )?;
            conn.execute(
                "DELETE FROM user_permissions WHERE user_id = ?1",
                params![user_id],
            )?;
            conn.execute("DELETE FROM api_keys WHERE user_id = ?1", params![user_id])?;
            conn.execute("DELETE FROM users WHERE id = ?1", params![user_id])?;
            Ok(())
        })
    }

    fn with_user_write<E>(
        &self,
        user_id: i64,
        authorize: impl FnOnce(&UserRecord) -> Result<(), E>,
        write: impl FnOnce(&Connection) -> Result<(), AuthDbError>,
    ) -> Result<bool, E>
    where
        E: From<AuthDbError>,
    {
        self.with_immediate_tx(|conn| {
            // A concurrent permission grant must wait until authorization and the write finish.
            let Some(target) = load_user_by_id(conn, user_id)? else {
                return Ok(false);
            };
            authorize(&target)?;
            write(conn)?;
            Ok(true)
        })
    }

    pub(crate) fn get_user_token_version(&self, user_id: i64) -> Result<Option<i64>, AuthDbError> {
        let conn = self.connect()?;
        Ok(conn
            .query_row(
                "SELECT token_version FROM users WHERE id = ?1",
                params![user_id],
                |r| r.get(0),
            )
            .optional()?)
    }

    pub(crate) fn update_password_and_revoke_tokens(
        &self,
        user_id: i64,
        password_hash: &str,
    ) -> Result<(), AuthDbError> {
        self.with_immediate_tx(|conn| {
            conn.execute(
                "UPDATE users SET password_hash = ?1, must_change_password = 0, token_version = token_version + 1 WHERE id = ?2",
                params![password_hash, user_id],
            )?;
            conn.execute(
                "DELETE FROM refresh_tokens WHERE user_id = ?1",
                params![user_id],
            )?;
            Ok(())
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn create_api_key(
        &self,
        user_id: i64,
        key_hash: &str,
        key_encrypted: &str,
        key_prefix: &str,
        name: Option<&str>,
        description: Option<&str>,
        expires_at: Option<&str>,
        rate_limit_max_failures: Option<i64>,
        rate_limit_window_seconds: Option<i64>,
        rate_limit_ban_seconds: Option<i64>,
        model_permissions: &[ModelPermission],
    ) -> Result<i64, AuthDbError> {
        let trimmed = name
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or(AuthDbError::ApiKeyNameRequired)?
            .to_string();

        self.with_immediate_tx(|conn| {
            let dup: Option<i64> = conn
                .query_row(
                    "SELECT 1 FROM api_keys WHERE lower(trim(name, char(9) || char(10) || char(11) || char(12) || char(13) || ' ')) = lower(trim(?1, char(9) || char(10) || char(11) || char(12) || char(13) || ' '))",
                    params![trimmed],
                    |r| r.get(0),
                )
                .optional()?;
            if dup.is_some() {
                return Err(AuthDbError::ApiKeyNameConflict);
            }
            conn.execute(
                "INSERT INTO api_keys (user_id, key_hash, key_encrypted, key_prefix, name, description, expires_at, rate_limit_max_failures, rate_limit_window_seconds, rate_limit_ban_seconds) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
                params![
                    user_id,
                    key_hash,
                    key_encrypted,
                    key_prefix,
                    trimmed,
                    description,
                    expires_at,
                    rate_limit_max_failures,
                    rate_limit_window_seconds,
                    rate_limit_ban_seconds
                ],
            )?;
            let key_id = conn.last_insert_rowid();
            for perm in model_permissions {
                conn.execute(
                    "INSERT OR IGNORE INTO api_key_model_permissions (api_key_id, permission_type, permission_value) VALUES (?1, ?2, ?3)",
                    params![key_id, perm.permission_type, perm.permission_value],
                )?;
            }
            Ok(key_id)
        })
    }

    pub(crate) fn get_api_key_by_id(
        &self,
        key_id: i64,
    ) -> Result<Option<ApiKeyRecord>, AuthDbError> {
        self.with_transaction(TransactionBehavior::Deferred, |conn| {
            let mut key = conn
                .query_row(
                    "SELECT id, user_id, key_hash, key_encrypted, key_prefix, name, description, enabled, expires_at, encryption_version, rate_limit_max_failures, rate_limit_window_seconds, rate_limit_ban_seconds, created_at FROM api_keys WHERE id = ?1",
                    params![key_id],
                    row_to_api_key_base,
                )
                .optional()?;
            if let Some(key) = &mut key {
                key.model_permissions = load_api_key_permissions(conn, key.id)?;
            }
            Ok(key)
        })
    }

    pub(crate) fn get_api_key_by_hash(
        &self,
        key_hash: &str,
    ) -> Result<Option<ApiKeyRecord>, AuthDbError> {
        self.with_transaction(TransactionBehavior::Deferred, |conn| {
            let mut key = conn
                .query_row(
                    "SELECT id, user_id, key_hash, key_encrypted, key_prefix, name, description, enabled, expires_at, encryption_version, rate_limit_max_failures, rate_limit_window_seconds, rate_limit_ban_seconds, created_at FROM api_keys WHERE key_hash = ?1",
                    params![key_hash],
                    row_to_api_key_base,
                )
                .optional()?;
            if let Some(key) = &mut key {
                key.model_permissions = load_api_key_permissions(conn, key.id)?;
            }
            Ok(key)
        })
    }

    pub(crate) fn list_api_keys(
        &self,
        user_id: Option<i64>,
    ) -> Result<Vec<ApiKeyRecord>, AuthDbError> {
        let conn = self.connect()?;
        let mut out = Vec::new();
        if let Some(uid) = user_id {
            let mut stmt = conn.prepare(
                "SELECT id, user_id, key_hash, key_encrypted, key_prefix, name, description, enabled, expires_at, encryption_version, rate_limit_max_failures, rate_limit_window_seconds, rate_limit_ban_seconds, created_at FROM api_keys WHERE user_id = ?1 ORDER BY id",
            )?;
            for r in stmt.query_map(params![uid], row_to_api_key_base)? {
                let mut k = r?;
                k.model_permissions = load_api_key_permissions(&conn, k.id)?;
                out.push(k);
            }
        } else {
            let mut stmt = conn.prepare(
                "SELECT id, user_id, key_hash, key_encrypted, key_prefix, name, description, enabled, expires_at, encryption_version, rate_limit_max_failures, rate_limit_window_seconds, rate_limit_ban_seconds, created_at FROM api_keys ORDER BY id",
            )?;
            for r in stmt.query_map([], row_to_api_key_base)? {
                let mut k = r?;
                k.model_permissions = load_api_key_permissions(&conn, k.id)?;
                out.push(k);
            }
        }
        Ok(out)
    }

    pub(crate) fn set_api_key_enabled(&self, key_id: i64, enabled: bool) -> Result<bool, AuthDbError> {
        self.with_immediate_tx(|conn| {
            let updated = conn.execute(
                "UPDATE api_keys SET enabled = ?1 WHERE id = ?2",
                params![i64::from(enabled), key_id],
            )?;
            Ok(updated > 0)
        })
    }

    pub(crate) fn enabled_api_key_expirations(&self) -> Result<Vec<Option<String>>, AuthDbError> {
        let conn = self.connect()?;
        let mut stmt = conn.prepare("SELECT expires_at FROM api_keys WHERE enabled != 0")?;
        let rows = stmt.query_map([], |row| row.get(0))?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    pub(crate) fn update_api_key(
        &self,
        key_id: i64,
        patch: &ApiKeyUpdatePatch,
        model_permissions: Option<&[ModelPermission]>,
    ) -> Result<bool, AuthDbError> {
        let trimmed_name = if let Some(ref raw_name) = patch.name {
            let t = raw_name.trim();
            if t.is_empty() {
                return Err(AuthDbError::ApiKeyNameRequired);
            }
            Some(t.to_string())
        } else {
            None
        };
        self.with_immediate_tx(|conn| {
            let exists: Option<i64> = conn
                .query_row(
                    "SELECT 1 FROM api_keys WHERE id = ?1",
                    params![key_id],
                    |r| r.get(0),
                )
                .optional()?;
            if exists.is_none() {
                return Ok(false);
            }
            if let Some(ref new_name) = trimmed_name {
                let dup: Option<i64> = conn
                    .query_row(
                        "SELECT 1 FROM api_keys WHERE id != ?1 AND lower(trim(name, char(9) || char(10) || char(11) || char(12) || char(13) || ' ')) = lower(trim(?2, char(9) || char(10) || char(11) || char(12) || char(13) || ' '))",
                        params![key_id, new_name],
                        |r| r.get(0),
                    )
                    .optional()?;
                if dup.is_some() {
                    return Err(AuthDbError::ApiKeyNameConflict);
                }
                conn.execute(
                    "UPDATE api_keys SET name = ?1 WHERE id = ?2",
                    params![new_name, key_id],
                )?;
            }
            if let Some(ref desc) = patch.description {
                conn.execute(
                    "UPDATE api_keys SET description = ?1 WHERE id = ?2",
                    params![desc.as_deref(), key_id],
                )?;
            }
            if let Some(enabled) = patch.enabled {
                conn.execute(
                    "UPDATE api_keys SET enabled = ?1 WHERE id = ?2",
                    params![i64::from(enabled), key_id],
                )?;
            }
            if let Some(ref exp) = patch.expires_at {
                conn.execute(
                    "UPDATE api_keys SET expires_at = ?1 WHERE id = ?2",
                    params![exp.as_deref(), key_id],
                )?;
            }
            if let Some(val) = patch.rate_limit_max_failures {
                conn.execute(
                    "UPDATE api_keys SET rate_limit_max_failures = ?1 WHERE id = ?2",
                    params![val, key_id],
                )?;
            }
            if let Some(val) = patch.rate_limit_window_seconds {
                conn.execute(
                    "UPDATE api_keys SET rate_limit_window_seconds = ?1 WHERE id = ?2",
                    params![val, key_id],
                )?;
            }
            if let Some(val) = patch.rate_limit_ban_seconds {
                conn.execute(
                    "UPDATE api_keys SET rate_limit_ban_seconds = ?1 WHERE id = ?2",
                    params![val, key_id],
                )?;
            }
            if let Some(permissions) = model_permissions {
                conn.execute(
                    "DELETE FROM api_key_model_permissions WHERE api_key_id = ?1",
                    params![key_id],
                )?;
                for permission in permissions {
                    conn.execute(
                        "INSERT OR IGNORE INTO api_key_model_permissions (api_key_id, permission_type, permission_value) VALUES (?1, ?2, ?3)",
                        params![key_id, permission.permission_type, permission.permission_value],
                    )?;
                }
            }
            Ok(true)
        })
    }

    pub(crate) fn delete_api_key(&self, key_id: i64) -> Result<bool, AuthDbError> {
        self.with_immediate_tx(|conn| {
            Ok(conn.execute("DELETE FROM api_keys WHERE id = ?1", params![key_id])? > 0)
        })
    }

    pub(crate) fn create_refresh_token_if_version_matches(
        &self,
        user_id: i64,
        expected_token_version: i64,
        token_hash: &str,
        expires_at: &str,
    ) -> Result<Option<i64>, AuthDbError> {
        self.with_immediate_tx(|conn| {
            let current: Option<(i64, i64)> = conn
                .query_row(
                    "SELECT enabled, token_version FROM users WHERE id = ?1",
                    params![user_id],
                    |r| Ok((r.get(0)?, r.get(1)?)),
                )
                .optional()?;
            match current {
                Some((enabled, ver)) if enabled != 0 && ver == expected_token_version => {
                    conn.execute(
                        "INSERT INTO refresh_tokens (user_id, token_hash, expires_at) VALUES (?1, ?2, ?3)",
                        params![user_id, token_hash, expires_at],
                    )?;
                    Ok(Some(conn.last_insert_rowid()))
                }
                _ => Ok(None),
            }
        })
    }

    pub(crate) fn get_refresh_token(
        &self,
        token_hash: &str,
    ) -> Result<Option<RefreshTokenRecord>, AuthDbError> {
        let conn = self.connect()?;
        Ok(conn
            .query_row(
                "SELECT id, user_id, token_hash, expires_at, created_at FROM refresh_tokens WHERE token_hash = ?1",
                params![token_hash],
                |r| {
                    Ok(RefreshTokenRecord {
                        id: r.get(0)?,
                        user_id: r.get(1)?,
                        token_hash: r.get(2)?,
                        expires_at: r.get(3)?,
                        created_at: r.get(4)?,
                    })
                },
            )
            .optional()?)
    }

    pub(crate) fn delete_refresh_token(&self, token_hash: &str) -> Result<bool, AuthDbError> {
        self.with_immediate_tx(|conn| {
            conn.execute(
                "DELETE FROM refresh_tokens WHERE token_hash = ?1",
                params![token_hash],
            )?;
            Ok(true)
        })
    }

    pub(crate) fn rotate_refresh_token(
        &self,
        old_token_hash: &str,
        new_token_hash: &str,
        new_expires_at: &str,
    ) -> Result<Option<RefreshTokenRecord>, AuthDbError> {
        self.with_immediate_tx(|conn| {
            let old = conn
                .query_row(
                    "SELECT id, user_id, token_hash, expires_at, created_at FROM refresh_tokens WHERE token_hash = ?1",
                    params![old_token_hash],
                    |r| {
                        Ok(RefreshTokenRecord {
                            id: r.get(0)?,
                            user_id: r.get(1)?,
                            token_hash: r.get(2)?,
                            expires_at: r.get(3)?,
                            created_at: r.get(4)?,
                        })
                    },
                )
                .optional()?;
            let Some(old) = old else {
                return Ok(None);
            };
            conn.execute(
                "DELETE FROM refresh_tokens WHERE token_hash = ?1",
                params![old_token_hash],
            )?;
            conn.execute(
                "INSERT INTO refresh_tokens (user_id, token_hash, expires_at) VALUES (?1, ?2, ?3)",
                params![old.user_id, new_token_hash, new_expires_at],
            )?;
            Ok(Some(old))
        })
    }
}

fn table_columns(conn: &Connection, table: &str) -> Result<HashSet<String>, AuthDbError> {
    let mut stmt = conn.prepare(&format!("PRAGMA table_info({table})"))?;
    let mut cols = HashSet::new();
    for c in stmt.query_map([], |r| r.get::<_, String>(1))? {
        cols.insert(c?);
    }
    Ok(cols)
}

fn sync_user_id_sequence(conn: &Connection) -> Result<(), AuthDbError> {
    conn.execute(
        "INSERT OR IGNORE INTO system_config(key, value) SELECT ?1, COALESCE(MAX(id), 0) FROM users",
        params![USER_ID_SEQUENCE_KEY],
    )?;
    conn.execute(
        "UPDATE system_config SET value = MAX(CAST(value AS INTEGER), (SELECT COALESCE(MAX(id), 0) FROM users)) WHERE key = ?1",
        params![USER_ID_SEQUENCE_KEY],
    )?;
    Ok(())
}

fn insert_user(
    conn: &Connection,
    username: &str,
    password_hash: Option<&str>,
    source: &str,
    oidc_sub: Option<&str>,
    enabled: bool,
    must_change_password: bool,
    permissions: &[&str],
) -> Result<i64, AuthDbError> {
    sync_user_id_sequence(conn)?;
    let prev: String = conn.query_row(
        "SELECT value FROM system_config WHERE key = ?1",
        params![USER_ID_SEQUENCE_KEY],
        |r| r.get(0),
    )?;
    let user_id = prev.parse::<i64>().unwrap_or(0) + 1;
    conn.execute(
        "UPDATE system_config SET value = ?1 WHERE key = ?2",
        params![user_id.to_string(), USER_ID_SEQUENCE_KEY],
    )?;
    conn.execute(
        "INSERT INTO users (id, username, password_hash, source, oidc_sub, enabled, must_change_password) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
        params![
            user_id,
            username,
            password_hash,
            source,
            oidc_sub,
            i64::from(enabled),
            i64::from(must_change_password)
        ],
    )?;
    for p in permissions {
        conn.execute(
            "INSERT OR IGNORE INTO user_permissions (user_id, permission) VALUES (?1, ?2)",
            params![user_id, p],
        )?;
    }
    Ok(user_id)
}

fn row_to_user_base(r: &rusqlite::Row<'_>) -> rusqlite::Result<UserRecord> {
    Ok(UserRecord {
        id: r.get(0)?,
        username: r.get(1)?,
        password_hash: r.get(2)?,
        source: r.get(3)?,
        oidc_sub: r.get(4)?,
        enabled: r.get::<_, i64>(5)? != 0,
        must_change_password: r.get::<_, i64>(6)? != 0,
        token_version: r.get(7)?,
        created_at: r.get(8)?,
        permissions: Vec::new(),
    })
}

fn load_user_by_id(conn: &Connection, user_id: i64) -> Result<Option<UserRecord>, AuthDbError> {
    let mut user = conn
        .query_row(
            "SELECT id, username, password_hash, source, oidc_sub, enabled, must_change_password, token_version, created_at FROM users WHERE id = ?1",
            params![user_id],
            row_to_user_base,
        )
        .optional()?;
    if let Some(user) = &mut user {
        user.permissions = load_user_permissions(conn, user.id)?;
    }
    Ok(user)
}

fn load_user_permissions(conn: &Connection, user_id: i64) -> Result<Vec<String>, AuthDbError> {
    let mut stmt = conn.prepare(
        "SELECT permission FROM user_permissions WHERE user_id = ?1 ORDER BY permission",
    )?;
    let mut perms = Vec::new();
    for p in stmt.query_map(params![user_id], |r| r.get(0))? {
        perms.push(p?);
    }
    Ok(perms)
}

fn row_to_api_key_base(r: &rusqlite::Row<'_>) -> rusqlite::Result<ApiKeyRecord> {
    Ok(ApiKeyRecord {
        id: r.get(0)?,
        user_id: r.get(1)?,
        key_hash: r.get(2)?,
        key_encrypted: r.get(3)?,
        key_prefix: r.get(4)?,
        name: r.get(5)?,
        description: r.get(6)?,
        enabled: r.get::<_, i64>(7)? != 0,
        expires_at: r.get(8)?,
        encryption_version: r.get(9)?,
        rate_limit_max_failures: r.get(10)?,
        rate_limit_window_seconds: r.get(11)?,
        rate_limit_ban_seconds: r.get(12)?,
        created_at: r.get(13)?,
        model_permissions: Vec::new(),
    })
}

fn load_api_key_permissions(
    conn: &Connection,
    api_key_id: i64,
) -> Result<Vec<ModelPermission>, AuthDbError> {
    let mut stmt = conn.prepare(
        "SELECT permission_type, permission_value FROM api_key_model_permissions WHERE api_key_id = ?1 ORDER BY id",
    )?;
    let mut perms = Vec::new();
    for p in stmt.query_map(params![api_key_id], |r| {
        Ok(ModelPermission {
            permission_type: r.get(0)?,
            permission_value: r.get(1)?,
        })
    })? {
        perms.push(p?);
    }
    Ok(perms)
}
