use chrono::{Duration, Utc};
use jsonwebtoken::{decode, encode, Algorithm, DecodingKey, EncodingKey, Header, Validation};
use serde::{Deserialize, Serialize};

pub const ACCESS_TOKEN_TYPE: &str = "access";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AccessTokenClaims {
    pub sub: String,
    pub user_id: i64,
    pub scopes: Vec<String>,
    #[serde(default)]
    pub token_version: i64,
    pub exp: usize,
    #[serde(rename = "type")]
    pub token_type: String,
}

pub struct JwtSigner {
    secret: String,
    expire_minutes: i64,
}

impl JwtSigner {
    pub fn new(secret: String, expire_minutes: i64) -> Self {
        Self {
            secret,
            expire_minutes,
        }
    }

    pub fn mint(
        &self,
        user_id: i64,
        username: &str,
        scopes: &[String],
        token_version: i64,
    ) -> anyhow::Result<String> {
        let exp = (Utc::now() + Duration::minutes(self.expire_minutes)).timestamp() as usize;
        let claims = AccessTokenClaims {
            sub: username.to_string(),
            user_id,
            scopes: scopes.to_vec(),
            token_version,
            exp,
            token_type: ACCESS_TOKEN_TYPE.to_string(),
        };
        let tok = encode(
            &Header::new(Algorithm::HS256),
            &claims,
            &EncodingKey::from_secret(self.secret.as_bytes()),
        )?;
        Ok(tok)
    }

    pub fn verify_valid(&self, token: &str) -> Option<AccessTokenClaims> {
        let mut validation = Validation::new(Algorithm::HS256);
        validation.validate_exp = true;
        validation.leeway = 0;
        let data = decode::<AccessTokenClaims>(
            token,
            &DecodingKey::from_secret(self.secret.as_bytes()),
            &validation,
        )
        .ok()?;
        (data.claims.token_type == ACCESS_TOKEN_TYPE).then_some(data.claims)
    }

    /// Recognize naturally expired access tokens after verifying signature (`auth_service.py::_is_expired_access_token`).
    pub fn is_naturally_expired(&self, token: &str) -> bool {
        let mut validation = Validation::new(Algorithm::HS256);
        validation.validate_exp = false;
        let Ok(data) = decode::<AccessTokenClaims>(
            token,
            &DecodingKey::from_secret(self.secret.as_bytes()),
            &validation,
        ) else {
            return false;
        };
        data.claims.token_type == ACCESS_TOKEN_TYPE
            && (data.claims.exp as i64) < Utc::now().timestamp()
    }
}
