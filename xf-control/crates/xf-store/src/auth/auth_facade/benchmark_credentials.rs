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

#[cfg(test)]
mod tests {
    use tempfile::tempdir;
    use xf_config::{AuthRuntimeConfig, ResolvedStatePaths};

    use super::*;

    #[test]
    fn benchmark_credential_enforces_scope_model_expiry_revocation_and_drop() {
        let dir = tempdir().unwrap();
        let paths = ResolvedStatePaths::resolve(dir.path(), dir.path(), None, None);
        let auth = AuthFacade::open(&paths, AuthRuntimeConfig::from_env(true)).unwrap();
        let setup_tok = auth.setup_token().unwrap().unwrap();
        let (uid, _) = auth.setup_admin(&setup_tok, "admin", "StrongPass123").unwrap();
        let login = auth.login("admin", "StrongPass123").unwrap();

        let principal = auth
            .authenticate(&AuthRequestContext {
                method: "POST",
                path: "/v1/benchmarks",
                client_ip: "127.0.0.1",
                bearer_token: Some(&login.access_token),
                required_scopes: SUBMIT_SCOPES,
            })
            .unwrap();
        let identity = principal.benchmark_identity().unwrap();
        let cred = auth
            .issue_benchmark_credential(identity, "llm-a".into(), Duration::from_secs(60))
            .unwrap();

        // Allowed only on benchmark execution endpoints with RUNNER_SCOPES.
        for path in ["/v1/chat/completions", "/v1/messages/count_tokens"] {
            let p = auth
                .authenticate(&AuthRequestContext {
                    method: "POST",
                    path,
                    client_ip: "127.0.0.1",
                    bearer_token: Some(cred.token()),
                    required_scopes: RUNNER_SCOPES,
                })
                .unwrap();
            assert!(matches!(p, AuthenticatedPrincipal::Benchmark { ref model_uid, .. } if model_uid == "llm-a"));
        }

        // Disallowed route & disallowed scope fail cleanly.
        assert!(auth
            .authenticate(&AuthRequestContext {
                method: "GET",
                path: "/v1/models",
                client_ip: "127.0.0.1",
                bearer_token: Some(cred.token()),
                required_scopes: RUNNER_SCOPES,
            })
            .is_err());
        assert!(auth
            .authenticate(&AuthRequestContext {
                method: "POST",
                path: "/v1/chat/completions",
                client_ip: "127.0.0.1",
                bearer_token: Some(cred.token()),
                required_scopes: SUBMIT_SCOPES,
            })
            .is_err());

        // Password change / token_version bump immediately invalidates active lease.
        auth.change_password(uid, "NewStrongPass123").unwrap();
        assert!(auth
            .authenticate(&AuthRequestContext {
                method: "POST",
                path: "/v1/chat/completions",
                client_ip: "127.0.0.1",
                bearer_token: Some(cred.token()),
                required_scopes: RUNNER_SCOPES,
            })
            .is_err());

        drop(cred);
        let login2 = auth.login("admin", "NewStrongPass123").unwrap();
        let id2 = auth
            .authenticate(&AuthRequestContext {
                method: "POST",
                path: "/v1/benchmarks",
                client_ip: "127.0.0.1",
                bearer_token: Some(&login2.access_token),
                required_scopes: SUBMIT_SCOPES,
            })
            .unwrap()
            .benchmark_identity()
            .unwrap();
        let cred2 = auth
            .issue_benchmark_credential(id2, "llm-a".into(), Duration::from_secs(60))
            .unwrap();
        let tok2 = cred2.token().to_string();
        drop(cred2);
        assert!(auth
            .authenticate(&AuthRequestContext {
                method: "POST",
                path: "/v1/chat/completions",
                client_ip: "127.0.0.1",
                bearer_token: Some(&tok2),
                required_scopes: RUNNER_SCOPES,
            })
            .is_err());
    }
}
