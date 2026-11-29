use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::http::StatusCode;
use axum::response::{Html, IntoResponse, Response};
use axum::Json;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine;
use jsonwebtoken::jwk::JwkSet;
use jsonwebtoken::{decode, decode_header, Algorithm, DecodingKey, Validation};
use rand::RngCore;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use xf_store::{AuthError, AuthFacade};

const STATE_TTL_SECS: f64 = 600.0;
const JWKS_CACHE_TTL_SECS: f64 = 86400.0;

pub struct OidcConfig {
    pub enabled: bool,
    pub issuer: String,
    pub client_id: String,
    pub client_secret: String,
    pub redirect_uri: String,
}

impl OidcConfig {
    pub fn from_env() -> Self {
        let enabled = std::env::var("XINFERENCE_OIDC_ENABLED")
            .ok()
            .map(|v| matches!(v.to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
            .unwrap_or(false);
        Self {
            enabled,
            issuer: std::env::var("XINFERENCE_OIDC_ISSUER").unwrap_or_default(),
            client_id: std::env::var("XINFERENCE_OIDC_CLIENT_ID").unwrap_or_default(),
            client_secret: std::env::var("XINFERENCE_OIDC_CLIENT_SECRET").unwrap_or_default(),
            redirect_uri: std::env::var("XINFERENCE_OIDC_REDIRECT_URI").unwrap_or_default(),
        }
    }

    fn validate(&self) -> anyhow::Result<()> {
        let missing: Vec<_> = [
            ("XINFERENCE_OIDC_ISSUER", &self.issuer),
            ("XINFERENCE_OIDC_CLIENT_ID", &self.client_id),
            ("XINFERENCE_OIDC_CLIENT_SECRET", &self.client_secret),
            ("XINFERENCE_OIDC_REDIRECT_URI", &self.redirect_uri),
        ]
        .into_iter()
        .filter_map(|(name, value)| value.is_empty().then_some(name))
        .collect();
        if !missing.is_empty() {
            anyhow::bail!(
                "OIDC is enabled but missing required config: {}",
                missing.join(", ")
            );
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Deserialize)]
struct WellKnownDoc {
    authorization_endpoint: String,
    token_endpoint: String,
    jwks_uri: String,
}

#[derive(Debug, Deserialize, Serialize)]
struct OidcIdClaims {
    sub: String,
    preferred_username: Option<String>,
    email: Option<String>,
    aud: Value,
    iss: Option<String>,
    exp: Option<u64>,
}

#[derive(Default)]
struct CachedMetadata {
    issuer: String,
    well_known: Option<WellKnownDoc>,
    jwks: Option<JwkSet>,
    jwks_fetched_at: Option<Instant>,
}

/// Manages Keycloak/OIDC authorization states, discovery, JWKS caching, and local session minting.
#[derive(Default)]
pub struct OidcService {
    config: Option<OidcConfig>,
    states: Mutex<HashMap<String, Instant>>,
    metadata: Mutex<CachedMetadata>,
}

#[derive(Debug)]
pub enum OidcError {
    BadRequest(String),
    Unauthorized(String),
    Forbidden(String),
    NotConfigured(String),
    BadGateway(String),
    Internal(String),
}

impl OidcError {
    pub fn into_response(self) -> Response {
        let (status, msg) = match self {
            OidcError::BadRequest(m) => (StatusCode::BAD_REQUEST, m),
            OidcError::Unauthorized(m) => (StatusCode::UNAUTHORIZED, m),
            OidcError::Forbidden(m) => (StatusCode::FORBIDDEN, m),
            OidcError::NotConfigured(m) => (StatusCode::NOT_FOUND, m),
            OidcError::BadGateway(m) => (StatusCode::BAD_GATEWAY, m),
            OidcError::Internal(m) => (StatusCode::INTERNAL_SERVER_ERROR, m),
        };
        (status, Json(json!({ "detail": msg }))).into_response()
    }
}

impl OidcService {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    pub fn from_config(config: OidcConfig, auth_enabled: bool) -> anyhow::Result<Arc<Self>> {
        if !auth_enabled || !config.enabled {
            return Ok(Self::new());
        }
        config.validate()?;
        Ok(Arc::new(Self {
            config: Some(config),
            ..Self::default()
        }))
    }

    pub fn is_enabled(&self) -> bool {
        self.config.is_some()
    }

    async fn get_well_known(&self, issuer: &str) -> Result<WellKnownDoc, OidcError> {
        {
            let guard = self.metadata.lock().unwrap();
            if guard.issuer == issuer {
                if let Some(ref doc) = guard.well_known {
                    return Ok(doc.clone());
                }
            }
        }
        let url = format!("{}/.well-known/openid-configuration", issuer.trim_end_matches('/'));
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(15))
            .build()
            .map_err(|e| OidcError::BadGateway(format!("OIDC HTTP client error: {e}")))?;
        let resp = client
            .get(&url)
            .send()
            .await
            .map_err(|e| OidcError::BadGateway(format!("OIDC discovery failed: {e}")))?;
        if !resp.status().is_success() {
            return Err(OidcError::BadGateway(format!(
                "OIDC discovery returned HTTP {}",
                resp.status()
            )));
        }
        let doc: WellKnownDoc = resp
            .json()
            .await
            .map_err(|e| OidcError::BadGateway(format!("Invalid OIDC discovery JSON: {e}")))?;
        let mut guard = self.metadata.lock().unwrap();
        if guard.issuer != issuer {
            *guard = CachedMetadata {
                issuer: issuer.to_string(),
                well_known: Some(doc.clone()),
                jwks: None,
                jwks_fetched_at: None,
            };
        } else {
            guard.well_known = Some(doc.clone());
        }
        Ok(doc)
    }

    async fn get_jwks(&self, issuer: &str, jwks_uri: &str) -> Result<JwkSet, OidcError> {
        {
            let guard = self.metadata.lock().unwrap();
            if guard.issuer == issuer {
                if let (Some(ref jwks), Some(ts)) = (&guard.jwks, guard.jwks_fetched_at) {
                    if ts.elapsed().as_secs_f64() < JWKS_CACHE_TTL_SECS {
                        return Ok(jwks.clone());
                    }
                }
            }
        }
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(15))
            .build()
            .map_err(|e| OidcError::BadGateway(format!("OIDC HTTP client error: {e}")))?;
        let resp = client
            .get(jwks_uri)
            .send()
            .await
            .map_err(|e| OidcError::BadGateway(format!("OIDC JWKS fetch failed: {e}")))?;
        if !resp.status().is_success() {
            return Err(OidcError::BadGateway(format!(
                "OIDC JWKS returned HTTP {}",
                resp.status()
            )));
        }
        let jwks: JwkSet = resp
            .json()
            .await
            .map_err(|e| OidcError::BadGateway(format!("Invalid JWKS JSON: {e}")))?;
        let mut guard = self.metadata.lock().unwrap();
        guard.jwks = Some(jwks.clone());
        guard.jwks_fetched_at = Some(Instant::now());
        Ok(jwks)
    }

    pub async fn build_authorize_redirect(&self) -> Result<String, OidcError> {
        let cfg = self
            .config
            .as_ref()
            .ok_or_else(|| OidcError::NotConfigured("OIDC is disabled".into()))?;

        let well_known = self.get_well_known(&cfg.issuer).await?;
        let mut raw_state = [0u8; 24];
        rand::thread_rng().fill_bytes(&mut raw_state);
        let state_tok = URL_SAFE_NO_PAD.encode(raw_state);

        {
            let now = Instant::now();
            let mut st = self.states.lock().unwrap();
            st.retain(|_, created| now.duration_since(*created).as_secs_f64() <= STATE_TTL_SECS);
            st.insert(state_tok.clone(), now);
        }

        let mut url = reqwest::Url::parse(&well_known.authorization_endpoint)
            .map_err(|e| OidcError::BadGateway(format!("Invalid authorization_endpoint: {e}")))?;
        url.query_pairs_mut()
            .append_pair("response_type", "code")
            .append_pair("client_id", &cfg.client_id)
            .append_pair("redirect_uri", &cfg.redirect_uri)
            .append_pair("scope", "openid profile email")
            .append_pair("state", &state_tok);
        Ok(url.into())
    }

    pub async fn handle_callback(
        &self,
        auth: &AuthFacade,
        code: Option<&str>,
        state: Option<&str>,
        error: Option<&str>,
    ) -> Result<Html<String>, OidcError> {
        let cfg = self
            .config
            .as_ref()
            .ok_or_else(|| OidcError::NotConfigured("OIDC is disabled".into()))?;

        if let Some(err) = error.filter(|s| !s.is_empty()) {
            return Err(OidcError::BadRequest(format!("OIDC error: {err}")));
        }
        let code = code
            .filter(|s| !s.is_empty())
            .ok_or_else(|| OidcError::BadRequest("Missing authorization code".into()))?;
        let state_val = state
            .filter(|s| !s.is_empty())
            .ok_or_else(|| OidcError::BadRequest("Invalid state parameter".into()))?;

        {
            let mut st = self.states.lock().unwrap();
            let valid = st
                .remove(state_val)
                .is_some_and(|created| created.elapsed().as_secs_f64() <= STATE_TTL_SECS);
            if !valid {
                return Err(OidcError::BadRequest("Invalid state parameter".into()));
            }
        }

        let well_known = self.get_well_known(&cfg.issuer).await?;
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(15))
            .build()
            .map_err(|e| OidcError::BadGateway(format!("OIDC HTTP client error: {e}")))?;
        let token_resp = client
            .post(&well_known.token_endpoint)
            .form(&[
                ("grant_type", "authorization_code"),
                ("code", code),
                ("redirect_uri", &cfg.redirect_uri),
                ("client_id", &cfg.client_id),
                ("client_secret", &cfg.client_secret),
            ])
            .send()
            .await
            .map_err(|_| OidcError::BadGateway("Token exchange failed".into()))?;
        if !token_resp.status().is_success() {
            return Err(OidcError::BadGateway("Token exchange failed".into()));
        }
        let token_data: Value = token_resp
            .json()
            .await
            .map_err(|_| OidcError::BadGateway("Token exchange failed".into()))?;
        let Some(id_token) = token_data.get("id_token").and_then(Value::as_str) else {
            return Err(OidcError::BadGateway("No ID token in response".into()));
        };

        let jwks = self.get_jwks(&cfg.issuer, &well_known.jwks_uri).await?;
        let claims = verify_id_token(id_token, &jwks, &cfg.client_id, &cfg.issuer)?;
        let sub = claims.sub.trim().to_string();
        if sub.is_empty() {
            return Err(OidcError::BadRequest("No 'sub' claim in ID token".into()));
        }
        let preferred_username = claims
            .preferred_username
            .as_deref()
            .or(claims.email.as_deref())
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(&sub);

        let login = auth
            .login_or_provision_oidc(&sub, preferred_username)
            .map_err(|e| match e {
                AuthError::Forbidden(m) => OidcError::Forbidden(m),
                other => OidcError::Internal(other.to_string()),
            })?;

        let access_js = serde_json::to_string(&login.access_token).unwrap_or_else(|_| "\"\"".into());
        let refresh_js =
            serde_json::to_string(&login.refresh_token).unwrap_or_else(|_| "\"\"".into());
        let html = format!(
            "<html><body><script>\n\
             sessionStorage.setItem('token', {access_js});\n\
             sessionStorage.setItem('refresh_token', {refresh_js});\n\
             document.cookie = 'token=' + encodeURIComponent({access_js}) + '; path=/';\n\
             window.location.href = '/';\n\
             </script></body></html>"
        );
        Ok(Html(html))
    }
}

fn verify_id_token(
    id_token: &str,
    jwks: &JwkSet,
    client_id: &str,
    issuer: &str,
) -> Result<OidcIdClaims, OidcError> {
    let header = decode_header(id_token)
        .map_err(|_| OidcError::Unauthorized("ID token verification failed".into()))?;
    let candidates: Vec<_> = match header.kid.as_deref() {
        Some(kid) => jwks.find(kid).into_iter().collect(),
        None => jwks.keys.iter().collect(),
    };
    let mut validation = Validation::new(Algorithm::RS256);
    validation.set_audience(&[client_id]);
    validation.set_issuer(&[issuer]);

    for jwk in candidates {
        let Ok(decoding_key) = DecodingKey::from_jwk(jwk) else {
            continue;
        };
        if let Ok(token_data) = decode::<OidcIdClaims>(id_token, &decoding_key, &validation) {
            return Ok(token_data.claims);
        }
    }
    Err(OidcError::Unauthorized(
        "ID token verification failed".into(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn oidc_from_config_validates_only_when_auth_and_oidc_both_enabled() {
        let incomplete = || OidcConfig {
            enabled: true,
            issuer: "https://idp.example".into(),
            client_id: "".into(),
            client_secret: "".into(),
            redirect_uri: "".into(),
        };
        // With --no-auth (auth_enabled = false), incomplete OIDC config does not fail startup and stays disabled.
        let disabled = OidcService::from_config(incomplete(), false).unwrap();
        assert!(!disabled.is_enabled());

        // With auth enabled and OIDC enabled, incomplete OIDC config must fail startup.
        assert!(OidcService::from_config(incomplete(), true).is_err());
    }
}
