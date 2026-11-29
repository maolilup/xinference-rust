use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use super::{
    check_user_scopes, generate_urlsafe_token, sha256_hex, AuthError, AuthFacade,
    AuthRequestContext, AuthenticatedPrincipal, UserRecord,
};

const SUBMIT_SCOPES: &[&str] = &["models:read", "models:write"];
const RUNNER_SCOPES: &[&str] = &["models:read"];

#[derive(Clone, Copy)]
pub struct BenchmarkIdentity {
    user_id: i64,
    token_version: i64,
}

impl AuthenticatedPrincipal {
    /// Capture the identity approved at submission without retaining its access token.
    pub fn benchmark_identity(&self) -> Option<BenchmarkIdentity> {
        let Self::JwtUser { user } = self else {
            return None;
        };
        Some(BenchmarkIdentity {
            user_id: user.id,
            token_version: user.token_version,
        })
    }
}

#[derive(Clone)]
struct CredentialScope {
    identity: BenchmarkIdentity,
    model_uid: String,
    expires_at: Instant,
}

#[derive(Default)]
pub(super) struct BenchmarkCredentials(Arc<Mutex<HashMap<String, CredentialScope>>>);

/// The credential remains valid only while the runner owns this lease.
pub struct BenchmarkCredential {
    token: String,
    token_hash: String,
    credentials: Arc<Mutex<HashMap<String, CredentialScope>>>,
}

impl BenchmarkCredential {
    pub fn token(&self) -> &str {
        &self.token
    }
}

impl Drop for BenchmarkCredential {
    fn drop(&mut self) {
        self.credentials.lock().unwrap().remove(&self.token_hash);
    }
}

impl AuthFacade {
    pub fn issue_benchmark_credential(
        &self,
        identity: BenchmarkIdentity,
        model_uid: String,
        duration: Duration,
    ) -> Result<BenchmarkCredential, AuthError> {
        let scope = CredentialScope {
            identity,
            model_uid,
            expires_at: Instant::now() + duration,
        };
        if self.benchmark_user(&scope)?.is_none() {
            return Err(AuthError::Forbidden(
                "Benchmark authorization was revoked before execution".into(),
            ));
        }
        let token = format!("xf-benchmark-{}", generate_urlsafe_token(32));
        let token_hash = sha256_hex(&token);
        let credentials = self.benchmark_credentials.0.clone();
        credentials.lock().unwrap().insert(token_hash.clone(), scope);
        Ok(BenchmarkCredential {
            token,
            token_hash,
            credentials,
        })
    }

    pub(super) fn authenticate_benchmark_credential(
        &self,
        ctx: &AuthRequestContext<'_>,
        token_hash: &str,
    ) -> Option<Result<AuthenticatedPrincipal, AuthError>> {
        let scope = self.benchmark_credentials.0.lock().unwrap().get(token_hash).cloned()?;
        let invalid = || AuthError::Unauthorized("Could not validate credentials".into());
        if ctx.method != "POST"
            || !matches!(ctx.path, "/v1/chat/completions" | "/v1/messages/count_tokens")
            || ctx.required_scopes != RUNNER_SCOPES
        {
            return Some(Err(invalid()));
        }
        Some(self.benchmark_user(&scope).and_then(|user| {
            // The lease may have been dropped during the live account lookup.
            let credentials = self.benchmark_credentials.0.lock().unwrap();
            let user = user.filter(|_| credentials.contains_key(token_hash)).ok_or_else(invalid)?;
            Ok(AuthenticatedPrincipal::Benchmark { user, model_uid: scope.model_uid })
        }))
    }

    fn benchmark_user(&self, scope: &CredentialScope) -> Result<Option<UserRecord>, AuthError> {
        if Instant::now() >= scope.expires_at {
            return Ok(None);
        }
        Ok(self.db.get_user_by_id(scope.identity.user_id)?.filter(|user| {
            user.enabled
                && !user.must_change_password
                && user.token_version == scope.identity.token_version
                && check_user_scopes(&user.permissions, SUBMIT_SCOPES).is_ok()
        }))
    }
}
