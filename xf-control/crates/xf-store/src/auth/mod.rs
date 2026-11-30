pub mod api_key_crypto;
pub mod auth_facade;
mod auth_sqlite;
mod authentication_audit;
pub mod ip_key_rate_limit;
pub mod jwt_token;
mod persisted_secret;
pub mod scope_alias;

pub use auth_facade::{
    AuthError, AuthFacade, AuthRequestContext, AuthenticatedPrincipal, BenchmarkCredential,
    CreatedApiKeyResponse, LoginResponse, ERROR_CODE_IP_BANNED, ERROR_CODE_KEY_BANNED,
};
pub use auth_sqlite::{
    ApiKeyRecord, ApiKeyUpdatePatch, AuthDbError, ModelPermission, UserRecord,
};
pub use authentication_audit::AuthenticationAudit;
pub use ip_key_rate_limit::{BannedIpInfo, BannedKeyInfo, IpKeyRateLimiter, KeyIpBanInfo};
pub use jwt_token::AccessTokenClaims;
pub use scope_alias::{normalize_scopes, API_KEY_ALLOWED_SCOPES, INITIAL_ADMIN_PERMISSIONS};
