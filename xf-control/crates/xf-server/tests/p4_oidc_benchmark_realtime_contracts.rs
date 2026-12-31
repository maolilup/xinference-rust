mod support;

use std::collections::HashMap;
use std::fs;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Form, Json, Router};
use futures_util::{SinkExt, StreamExt};
use jsonwebtoken::{encode, Algorithm, EncodingKey, Header};
use serde::Serialize;
use serde_json::{json, Value};
use tempfile::tempdir;
use tokio::net::TcpListener;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::{self, Message as WsMsg};
use xf_config::{AbiBaseConfig, AuthRuntimeConfig, IpcRuntimeConfig, ResolvedStatePaths};
use xf_registry::RegistryFacade;
use xf_runtime::{AutostartScheduler, DownloadManager, MaintenanceService, ReplicaSupervisor};
use xf_server::oidc_service::OidcConfig;
use xf_server::routes::cluster_routes::CONTRACT_VERSION;
use xf_server::{build_router, AppState, BenchmarkService, MetricsRegistry, OidcService, OpsService};
use xf_store::{
    AuthFacade, FavoritesStore, LaunchHistoryStore, MonitorConfigStore, SystemSettingsStore,
};

const WORKSPACE_ROOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../..");

const TEST_RSA_N: &str = "pvDyP8lIonJE0pWZRIjFHb9jpUN-1qmLbyewMxppT8mSpc58o03S-f9CASy5GId9dhpS3U8BBa2oJMJbTutIQZfqI6sx3psxxencnaX4ocJfxYjLj7tl3zki5HBOJtzBucIAUQNqprFGXE7hTC_Svk3f9ffZf8a0YUk28D5ZkNWph7UFuWry_zy6O75XJEA3xuzNQuaTpWmtlzjta2RSCGEoxU5kVFBy0QeSjZ1g5pdb83rNEuzhKRkRnoF1VdIbxVVb2Y0SSBDHnJFroTEEMkqjacj7qcrU26Dl1fUOB_2k_WBQNfteuuF-y9PdToocItYDSrzKCUzkpFUDwiRxaw";
const TEST_RSA_E: &str = "AQAB";
const TEST_RSA_PKCS8_PEM: &str = "-----BEGIN PRIVATE KEY-----\n\
MIIEvwIBADANBgkqhkiG9w0BAQEFAASCBKkwggSlAgEAAoIBAQCm8PI/yUiickTS\n\
lZlEiMUdv2OlQ37WqYtvJ7AzGmlPyZKlznyjTdL5/0IBLLkYh312GlLdTwEFragk\n\
wltO60hBl+ojqzHemzHF6dydpfihwl/FiMuPu2XfOSLkcE4m3MG5wgBRA2qmsUZc\n\
TuFML9K+Td/199l/xrRhSTbwPlmQ1amHtQW5avL/PLo7vlckQDfG7M1C5pOlaa2X\n\
OO1rZFIIYSjFTmRUUHLRB5KNnWDml1vzes0S7OEpGRGegXVV0hvFVVvZjRJIEMec\n\
kWuhMQQySqNpyPupytTboOXV9Q4H/aT9YFA1+1664X7L091Oihwi1gNKvMoJTOSk\n\
VQPCJHFrAgMBAAECggEAT69ySr03FQdrT4OGCd8pC+aH12Js4GVEf7XXlsUUILgs\n\
bkWuW7rxqlBL/siMv6co3V96T1X/PGkkegtlzzlin6C2a/kzEDlPHFPhcUTAdeIU\n\
mfMOi5ida1xYCeeLfmRgel0ejo0Ncuzqk3Q5eYbYVutQLJX2dVXxUwDCHxH76bQ1\n\
DMdmcGQh312oelQL8NNEC24HS5XHY75g/4rSMEI1+C0BDGbKdQN+HtmlETZhE813\n\
aVb1OHspmHQ4D9D85zUokcNL8jWUeTPgBnu9YsI/S75YprWWyEWQvE3Mg9y68ArT\n\
s6YleQdgNWMOMHnqS+8mPj5nGfEQ+2v+Cxa1/RIF2QKBgQDij+YW4haZRPejec9S\n\
vaaj3VjDL7NyDBtNj0jvVHPCxv8PlEM7YOQAogjeCBVnxW9tMxGfL4a//eTQ1qIP\n\
8umg5nxFzdTF2hy/YsEo0ASPqw5/qP4a660lqk+PxxV6wR/vb5M6vUl0wn5fB4LK\n\
ON29QBiUvgJZeNT2xeZIgZEQgwKBgQC8oeLdvUXOaGbpm/6rhV0ybMzIJduD0izU\n\
OqCippbiD5t6rI/5nXXnsQt2wgUUeSDNlNfQwKLtnKD4d5FR1Zt+4ICNI9pR5dnN\n\
W+uN07OF8meceKxsUTk9/+wBbmrr2kkMznS87tAG+XgnsC84qALLhsfpfMogyaWP\n\
gzisvqV2+QKBgQC3YW4Fm55bFL20rkWnXSZigCj2Y8fFShNXZeDNBvhj8ZpFy+XX\n\
TAeAk6bFwJlC00Xrh2h+BoP1JtZsSy4F5sI/oA96mK3eLzsRlidul2D5wKUNo4V5\n\
2MTfNckMQUIbh/IHZbIv20J3pW2QEY5FjF2+bwD2dA2GygzmaSyKB4WZbQKBgQCh\n\
dukc6UDxl8hPuynZZAUMfrkjsdQfGC8rUyvhTjvlMXrjHQb4oeIk+xVXCGkUx0Je\n\
90Ns+xf70JCxXpfTtsatajpflgrxA5DWChKtikMnKwGpnFnrNfOLsJ8x8nQvgt/4\n\
yFiAyOLktXI2dsdU9eu+j5ZbtGfIfRLsr2Q56c708QKBgQCu8e7a3M/EfaTT6CNv\n\
t4XXLzzBrfZR30sDYyHTHDBXDKLk8FSdBt2YZ7Mh3euXMMNe1bP6yMf7K16hmqlv\n\
JmvHNBQzdBWrKhbKaI1z8t8aIMY+8ypWEYWCJEqGt22USZ53J7m71Qc/MrNRIGOe\n\
QZLqCq7UNH19Ohk5+UCF5cssag==\n\
-----END PRIVATE KEY-----\n";

struct EnvGuard(&'static str);
impl Drop for EnvGuard {
    fn drop(&mut self) {
        std::env::remove_var(self.0);
    }
}

async fn assert_realtime_error(
    ws: &mut tokio_tungstenite::WebSocketStream<
        tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>,
    >,
    code: &str,
    detail: &str,
    close_code: u16,
) {
    let frame = tokio::time::timeout(Duration::from_secs(5), ws.next())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    let event: Value = serde_json::from_str(frame.to_text().unwrap()).unwrap();
    assert_eq!(event, json!({ "event": "error", "code": code, "detail": detail }));
    let close = tokio::time::timeout(Duration::from_secs(5), ws.next())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    let WsMsg::Close(Some(frame)) = close else {
        panic!("expected WebSocket close after the error event, got {close:?}");
    };
    assert_eq!(u16::from(frame.code), close_code);
    assert!(frame.reason.is_empty());
}

#[derive(Clone)]
struct MockIdpState {
    issuer: String,
    client_id: String,
}

#[derive(Serialize)]
struct MockIdClaims<'a> {
    iss: &'a str,
    aud: &'a str,
    sub: &'a str,
    preferred_username: &'a str,
    exp: u64,
}

async fn idp_well_known(State(st): State<MockIdpState>) -> impl IntoResponse {
    Json(json!({
        "issuer": st.issuer,
        "authorization_endpoint": format!("{}/authorize", st.issuer),
        "token_endpoint": format!("{}/token", st.issuer),
        "jwks_uri": format!("{}/jwks", st.issuer),
    }))
}

async fn idp_jwks() -> impl IntoResponse {
    Json(json!({
        "keys": [{
            "kty": "RSA",
            "use": "sig",
            "alg": "RS256",
            "kid": "test-kid-1",
            "n": TEST_RSA_N,
            "e": TEST_RSA_E,
        }]
    }))
}

async fn idp_token(
    State(st): State<MockIdpState>,
    Form(form): Form<HashMap<String, String>>,
) -> Response {
    let code = form.get("code").map(String::as_str).unwrap_or("");
    let exp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs()
        + 3600;
    let claims = MockIdClaims {
        iss: &st.issuer,
        aud: &st.client_id,
        sub: "oidc-sub-alice",
        preferred_username: "alice_oidc",
        exp,
    };
    let mut hdr = Header::new(Algorithm::RS256);
    hdr.kid = Some("test-kid-1".into());
    let mut jwt = encode(
        &hdr,
        &claims,
        &EncodingKey::from_rsa_pem(TEST_RSA_PKCS8_PEM.as_bytes()).unwrap(),
    )
    .unwrap();
    if code == "bad_sig" {
        let replacement = if jwt.ends_with('a') { 'b' } else { 'a' };
        jwt.pop();
        jwt.push(replacement);
    } else if code != "good_code" {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "invalid_grant" })),
        )
            .into_response();
    }
    Json(json!({
        "access_token": "idp-access-placeholder",
        "token_type": "Bearer",
        "id_token": jwt,
    }))
    .into_response()
}

fn extract_state_param(location: &str) -> String {
    location
        .split('?')
        .nth(1)
        .unwrap_or("")
        .split('&')
        .find_map(|pair| pair.strip_prefix("state="))
        .expect("missing state query param")
        .to_string()
}

fn extract_html_token(html: &str) -> String {
    let marker = "sessionStorage.setItem('token', ";
    let start = html.find(marker).expect("missing token script") + marker.len();
    let rest = &html[start..];
    let end = rest.find(");").expect("missing script terminator");
    serde_json::from_str::<String>(&rest[..end]).expect("invalid JSON string token in HTML")
}

#[tokio::test]
async fn p4_oidc_benchmark_and_realtime_contracts() {
    let dir = tempdir().unwrap();
    let paths = ResolvedStatePaths::resolve(dir.path(), support::catalog_dir(), None, None);

    // Bind live xf-server listener first so BenchmarkService gets the real bound port.
    let xf_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let xf_addr = xf_listener.local_addr().unwrap();
    let bind_addr = xf_addr.to_string();
    let base_url = format!("http://{bind_addr}");

    // Seed one stale persisted running benchmark before BenchmarkService::open to test recovery.
    let bench_dir = paths.xinference_home.join("benchmarks");
    fs::create_dir_all(&bench_dir).unwrap();
    fs::write(
        bench_dir.join("stale-running-1.json"),
        serde_json::to_vec(&json!({
            "id": "stale-running-1",
            "name": "stale",
            "state": "running",
            "created_at": "2026-11-28T00:00:00Z",
            "started_at": "2026-11-28T00:00:01Z",
            "finished_at": Value::Null,
            "config": {},
            "snapshot": {},
            "runner": {},
            "results": [],
            "progress": 25,
            "logs": [],
            "error": Value::Null
        }))
        .unwrap(),
    )
    .unwrap();

    // Start ephemeral mock OIDC IdP server.
    let idp_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let idp_addr = idp_listener.local_addr().unwrap();
    let idp_issuer = format!("http://{idp_addr}");
    let idp_app = Router::new()
        .route("/.well-known/openid-configuration", get(idp_well_known))
        .route("/jwks", get(idp_jwks))
        .route("/token", post(idp_token))
        .with_state(MockIdpState {
            issuer: idp_issuer.clone(),
            client_id: "xf-client".into(),
        });
    let idp_handle = tokio::spawn(async move {
        let _ = axum::serve(idp_listener, idp_app).await;
    });

    // Build live xf-server with auth enabled + fallback venv for benchmark & realtime.
    std::env::set_var("XINFERENCE_ALLOWED_IPS", "127.0.0.0/8, 192.0.2.10");
    let _allowed_ips_guard = EnvGuard("XINFERENCE_ALLOWED_IPS");
    let mut auth_config = AuthRuntimeConfig::from_env(true);
    auth_config.trusted_proxies.insert("127.0.0.1".into());
    let auth = AuthFacade::open(&paths, auth_config).unwrap();
    let setup_tok = auth.setup_token().unwrap().unwrap();
    let favorites = FavoritesStore::open(&paths.auth_db).unwrap();
    let history = Arc::new(LaunchHistoryStore::open(&paths.launch_history_db).unwrap());
    let settings = Arc::new(SystemSettingsStore::open(&paths.system_settings_file).unwrap());
    let monitor_config = Arc::new(MonitorConfigStore::open(&paths.monitor_config_db).unwrap());
    let metrics = MetricsRegistry::new();
    let registry = RegistryFacade::load(&paths).unwrap();

    let venv = support::v420_venv();
    let abi_cfg = AbiBaseConfig::from_env(PathBuf::from(WORKSPACE_ROOT).join("python"))
        .with_abi_base("3.12", vec![venv.join("Lib/site-packages")]);
    let supervisor = Arc::new(
        ReplicaSupervisor::new(
            abi_cfg,
            IpcRuntimeConfig::default(),
            paths.xinference_home.clone(),
            paths.cache_dir.clone(),
            paths.writable_cache_dir.clone(),
            paths.writable_virtualenv_dir.clone(),
            Some(venv.clone()),
        )
        .with_test_adapter_overrides(true)
        .with_auto_create_venv(false)
        .with_system_settings(settings.clone())
        .with_host_gpus(vec!["0".to_string()]),
    );
    let autostart = Arc::new(AutostartScheduler::new(supervisor.clone(), history.clone()));
    let downloads = Arc::new(
        DownloadManager::open(&paths.download_tasks_db, &paths.writable_cache_dir, &bind_addr)
            .unwrap(),
    );
    let maintenance = Arc::new(MaintenanceService::new(
        paths.writable_virtualenv_dir.clone(),
        None,
        paths.writable_cache_dir.clone(),
        None,
        paths.xinference_home.clone(),
        bind_addr.clone(),
    ));
    let ops = OpsService::open(
        &paths,
        &bind_addr,
        CONTRACT_VERSION,
        settings.clone(),
        supervisor.clone(),
    )
    .unwrap();
    let oidc = OidcService::from_config(OidcConfig {
        enabled: true,
        issuer: idp_issuer,
        client_id: "xf-client".into(),
        client_secret: "xf-secret".into(),
        redirect_uri: format!("{base_url}/api/oidc/callback"),
    }, auth.config().auth_enabled).unwrap();
    let benchmarks =
        BenchmarkService::open(paths.benchmark_dir(), Some(venv)).unwrap();

    // Verify stale active benchmark recovery -> "interrupted".
    let recovered = benchmarks.get("stale-running-1", false).unwrap();
    assert_eq!(recovered["state"], "interrupted");

    let (shutdown_tx, mut shutdown_rx) = tokio::sync::watch::channel(false);
    let state = Arc::new(AppState {
        paths,
        auth,
        favorites,
        history,
        settings,
        monitor_config,
        metrics,
        ops,
        oidc,
        benchmarks: benchmarks.clone(),
        registry,
        supervisor: supervisor.clone(),
        autostart,
        downloads: downloads.clone(),
        maintenance,
        shutdown_tx: shutdown_tx.clone(),
        started_at: Instant::now(),
        bind_addr,
    });
    let app = build_router(state.clone());
    let server_handle = tokio::spawn(async move {
        let _ = axum::serve(xf_listener, app.into_make_service_with_connect_info::<SocketAddr>())
            .with_graceful_shutdown(async move {
                let _ = shutdown_rx.wait_for(|&v| v).await;
            })
            .await;
    });

    let client = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(Duration::from_secs(30))
        .build()
        .unwrap();

    // =========================================================================
    // 1. OIDC SSO Contracts
    // =========================================================================
    let ui_cfg: Value = client
        .get(format!("{base_url}/v1/cluster/ui_config"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(ui_cfg["oidc_enabled"], true);
    assert_eq!(ui_cfg["auth_advanced"], true);

    // Bootstrap initial admin before OIDC user auto-provisioning adds rows to `users`
    let setup_resp = client
        .post(format!("{base_url}/v1/admin/setup"))
        .json(&json!({
            "setup_token": setup_tok,
            "username": "admin",
            "password": "AdminPassword123"
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(setup_resp.status(), reqwest::StatusCode::CREATED);
    let admin_login: Value = client
        .post(format!("{base_url}/token"))
        .json(&json!({ "username": "admin", "password": "AdminPassword123" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let admin_jwt = admin_login["access_token"].as_str().unwrap().to_string();
    let obs_url = format!("{base_url}/v1/cluster/observability_settings");
    let get = client.get(&obs_url).bearer_auth(&admin_jwt).send().await.unwrap();
    assert_eq!(get.status(), 200);
    let mut body: Value = get.json().await.unwrap();
    let original = body.clone();
    body["opentelemetry"]["otlp_api_key"] = json!("abcd_dummy_efgh");
    body["opentelemetry"]["otel_sampling_rate"] = json!(1.5);
    let bad = client.put(&obs_url).bearer_auth(&admin_jwt).json(&body).send().await.unwrap();
    assert_eq!(bad.status(), 422);
    body["opentelemetry"]["otel_sampling_rate"] = json!(0.25);
    let saved: Value = client.put(&obs_url).bearer_auth(&admin_jwt).json(&body)
        .send().await.unwrap().error_for_status().unwrap().json().await.unwrap();
    assert_eq!(saved["opentelemetry"]["otlp_api_key"], "abcd********efgh");
    assert_eq!(saved["restart_required"], true);
    let reset: Value = client.post(format!("{obs_url}/reset")).bearer_auth(&admin_jwt)
        .send().await.unwrap().error_for_status().unwrap().json().await.unwrap();
    assert_eq!(reset, original);


    // Invalid state rejected -> 400
    let bad_st_resp = client
        .get(format!("{base_url}/api/oidc/callback?code=good_code&state=bogus"))
        .send()
        .await
        .unwrap();
    assert_eq!(bad_st_resp.status(), reqwest::StatusCode::BAD_REQUEST);

    // Bad RSA signature -> 401, and state cannot be reused -> 400
    let auth_red_1 = client
        .get(format!("{base_url}/api/oidc/authorize"))
        .send()
        .await
        .unwrap();
    assert_eq!(auth_red_1.status(), reqwest::StatusCode::FOUND);
    let loc_1 = auth_red_1
        .headers()
        .get(reqwest::header::LOCATION)
        .unwrap()
        .to_str()
        .unwrap();
    let state_1 = extract_state_param(loc_1);

    let bad_sig_resp = client
        .get(format!(
            "{base_url}/api/oidc/callback?code=bad_sig&state={state_1}"
        ))
        .send()
        .await
        .unwrap();
    assert_eq!(bad_sig_resp.status(), reqwest::StatusCode::UNAUTHORIZED);

    let replay_resp = client
        .get(format!(
            "{base_url}/api/oidc/callback?code=good_code&state={state_1}"
        ))
        .send()
        .await
        .unwrap();
    assert_eq!(replay_resp.status(), reqwest::StatusCode::BAD_REQUEST);

    // First valid OIDC login -> auto-provisions oidc user & mints usable JWT
    let auth_red_2 = client
        .get(format!("{base_url}/api/oidc/authorize"))
        .send()
        .await
        .unwrap();
    let state_2 = extract_state_param(
        auth_red_2
            .headers()
            .get(reqwest::header::LOCATION)
            .unwrap()
            .to_str()
            .unwrap(),
    );
    let cb_ok_1 = client
        .get(format!(
            "{base_url}/api/oidc/callback?code=good_code&state={state_2}"
        ))
        .send()
        .await
        .unwrap();
    assert_eq!(cb_ok_1.status(), reqwest::StatusCode::OK);
    let html_1 = cb_ok_1.text().await.unwrap();
    let oidc_jwt_1 = extract_html_token(&html_1);

    let me_1_resp = client
        .get(format!("{base_url}/v1/auth/me"))
        .bearer_auth(&oidc_jwt_1)
        .send()
        .await
        .unwrap();
    assert_eq!(me_1_resp.status(), reqwest::StatusCode::OK);
    let me_1: Value = me_1_resp.json().await.unwrap();
    assert_eq!(me_1["username"], "alice_oidc");
    assert_eq!(me_1["source"], "oidc");
    let oidc_user_id = me_1["id"].as_i64().unwrap();

    // Repeat OIDC login -> reuses exact same user ID
    let auth_red_3 = client
        .get(format!("{base_url}/api/oidc/authorize"))
        .send()
        .await
        .unwrap();
    let state_3 = extract_state_param(
        auth_red_3
            .headers()
            .get(reqwest::header::LOCATION)
            .unwrap()
            .to_str()
            .unwrap(),
    );
    let html_2 = client
        .get(format!(
            "{base_url}/api/oidc/callback?code=good_code&state={state_3}"
        ))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    let oidc_jwt_2 = extract_html_token(&html_2);
    let me_2: Value = client
        .get(format!("{base_url}/v1/auth/me"))
        .bearer_auth(&oidc_jwt_2)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(me_2["id"], oidc_user_id);

    // Disable OIDC user via admin -> callback returns 403 Forbidden
    let disable_resp = client
        .put(format!("{base_url}/v1/admin/users/{oidc_user_id}"))
        .bearer_auth(&admin_jwt)
        .json(&json!({ "enabled": false }))
        .send()
        .await
        .unwrap();
    assert_eq!(disable_resp.status(), reqwest::StatusCode::OK);

    let auth_red_4 = client
        .get(format!("{base_url}/api/oidc/authorize"))
        .send()
        .await
        .unwrap();
    let state_4 = extract_state_param(
        auth_red_4
            .headers()
            .get(reqwest::header::LOCATION)
            .unwrap()
            .to_str()
            .unwrap(),
    );
    let disabled_cb = client
        .get(format!(
            "{base_url}/api/oidc/callback?code=good_code&state={state_4}"
        ))
        .send()
        .await
        .unwrap();
    assert_eq!(disabled_cb.status(), reqwest::StatusCode::FORBIDDEN);

    // =========================================================================
    // 2. Benchmark Runner Contracts (via python -m xinference.benchmark)
    // =========================================================================
    let launch_llm = client
        .post(format!("{base_url}/v1/models"))
        .bearer_auth(&admin_jwt)
        .json(&json!({
            "model_uid": "p4-bench-llm",
            "model_name": "qwen2.5-instruct",
            "model_type": "LLM",
            "model_engine": "vllm",
            "adapter_mode": "mock",
            "require_xinference_v420": false
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(launch_llm.status(), reqwest::StatusCode::OK);

    for stream in [false, true] {
        let rejected = client.post(format!("{base_url}/v1/chat/completions"))
            .bearer_auth(&admin_jwt)
            .json(&json!({"model":"p4-bench-llm","stream":stream,"thinking_budget":12,
                          "messages":[{"role":"user","content":"test"}]}))
            .send().await.unwrap();
        assert_eq!(rejected.status(), 501);
        assert!(rejected.headers()["content-type"].to_str().unwrap().starts_with("application/json"));
    }

    // Invalid config -> 422
    let bad_bench = client
        .post(format!("{base_url}/v1/benchmarks"))
        .bearer_auth(&admin_jwt)
        .json(&json!({
            "model_uid": "p4-bench-llm",
            "requests": 0
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(bad_bench.status(), reqwest::StatusCode::UNPROCESSABLE_ENTITY);

    // Job 1: small fast run -> completes via real Python runner against mock LLM
    let create_b1 = client
        .post(format!("{base_url}/v1/benchmarks"))
        .bearer_auth(&admin_jwt)
        .json(&json!({
            "model_uid": "p4-bench-llm",
            "name": "p4-fast",
            "runner": "xinference",
            "input_tokens": 16,
            "output_tokens": 4,
            "concurrency": [1],
            "requests": 2,
            "warmup": 0,
            "seed": 42
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(create_b1.status(), reqwest::StatusCode::CREATED);
    let b1: Value = create_b1.json().await.unwrap();
    let b1_id = b1["id"].as_str().unwrap().to_string();

    let mut b1_done = Value::Null;
    for _ in 0..120 {
        let cur: Value = client
            .get(format!("{base_url}/v1/benchmarks/{b1_id}"))
            .bearer_auth(&admin_jwt)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let st = cur["state"].as_str().unwrap_or("");
        assert_ne!(st, "failed", "benchmark job failed: {cur}");
        if st == "completed" {
            b1_done = cur;
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    assert_eq!(b1_done["state"], "completed");
    assert_eq!(b1_done["progress"], 100);
    let b1_results = b1_done["results"].as_array().unwrap();
    assert!(!b1_results.is_empty());
    assert!(b1_results[0].get("raw_requests").is_none());

    let listed_b: Value = client
        .get(format!("{base_url}/v1/benchmarks"))
        .bearer_auth(&admin_jwt)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(listed_b
        .as_array()
        .unwrap()
        .iter()
        .any(|item| item["id"] == b1_id));

    let exp_resp = client
        .get(format!("{base_url}/v1/benchmarks/{b1_id}/export"))
        .bearer_auth(&admin_jwt)
        .send()
        .await
        .unwrap();
    assert_eq!(exp_resp.status(), reqwest::StatusCode::OK);
    let disp = exp_resp
        .headers()
        .get(reqwest::header::CONTENT_DISPOSITION)
        .unwrap()
        .to_str()
        .unwrap();
    assert!(disp.contains(&format!("benchmark-{b1_id}.json")));
    let exp_json: Value = exp_resp.json().await.unwrap();
    assert!(exp_json["results"][0].get("raw_requests").is_some());

    let logs_json: Value = client
        .get(format!("{base_url}/v1/benchmarks/{b1_id}/logs"))
        .bearer_auth(&admin_jwt)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(logs_json["logs"].is_string());

    let del_b1 = client
        .delete(format!("{base_url}/v1/benchmarks/{b1_id}"))
        .bearer_auth(&admin_jwt)
        .send()
        .await
        .unwrap();
    assert_eq!(del_b1.status(), reqwest::StatusCode::OK);

    // Job 2: larger request count -> DELETE fails 409 while active, stop succeeds, then DELETE 200
    let create_b2 = client
        .post(format!("{base_url}/v1/benchmarks"))
        .bearer_auth(&admin_jwt)
        .json(&json!({
            "model_uid": "p4-bench-llm",
            "name": "p4-stop-target",
            "runner": "xinference",
            "input_tokens": 16,
            "output_tokens": 8,
            "concurrency": [1],
            "requests": 2000,
            "warmup": 2,
            "seed": 42
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(create_b2.status(), reqwest::StatusCode::CREATED);
    let b2_id = create_b2.json::<Value>().await.unwrap()["id"]
        .as_str()
        .unwrap()
        .to_string();

    let del_active = client
        .delete(format!("{base_url}/v1/benchmarks/{b2_id}"))
        .bearer_auth(&admin_jwt)
        .send()
        .await
        .unwrap();
    assert_eq!(del_active.status(), reqwest::StatusCode::CONFLICT);

    let stop_b2 = client
        .post(format!("{base_url}/v1/benchmarks/{b2_id}/stop"))
        .bearer_auth(&admin_jwt)
        .send()
        .await
        .unwrap();
    assert_eq!(stop_b2.status(), reqwest::StatusCode::OK);
    let b2_stopped: Value = stop_b2.json().await.unwrap();
    assert_eq!(b2_stopped["state"], "stopped");

    let del_b2 = client
        .delete(format!("{base_url}/v1/benchmarks/{b2_id}"))
        .bearer_auth(&admin_jwt)
        .send()
        .await
        .unwrap();
    assert_eq!(del_b2.status(), reqwest::StatusCode::OK);

    // =========================================================================
    // 3. Realtime WebSocket & Audio Capabilities Contracts
    // =========================================================================
    let launch_audio = client
        .post(format!("{base_url}/v1/models"))
        .bearer_auth(&admin_jwt)
        .json(&json!({
            "model_uid": "p4-audio",
            "replica": 2,
            "n_gpu": null,
            "model_name": "whisper-small",
            "model_type": "audio",
            "adapter_mode": "mock",
            "require_xinference_v420": false
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(launch_audio.status(), reqwest::StatusCode::OK);

    let caps: Value = client
        .get(format!("{base_url}/v1/models/p4-audio/audio/capabilities"))
        .bearer_auth(&admin_jwt)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(caps["asr"]["streaming"], true);
    assert_eq!(caps["tts"]["streaming"], true);

    std::env::set_var("XINFERENCE_REALTIME_ALLOWED_ORIGINS", "https://allowed.example");
    let _origin_guard = EnvGuard("XINFERENCE_REALTIME_ALLOWED_ORIGINS");
    let ws_url = format!("ws://{xf_addr}/v1/models/p4-audio/realtime");

    let mut bad_ip_req = ws_url.clone().into_client_request().unwrap();
    bad_ip_req
        .headers_mut()
        .insert("Origin", "https://allowed.example".parse().unwrap());
    bad_ip_req
        .headers_mut()
        .insert("X-Forwarded-For", "198.51.100.20".parse().unwrap());
    match tokio_tungstenite::connect_async(bad_ip_req).await {
        Err(tungstenite::Error::Http(resp)) => assert_eq!(resp.status().as_u16(), 403),
        other => panic!("expected client IP denial before Bearer auth, got: {other:?}"),
    }

    let mut allowed_ip_req = ws_url.clone().into_client_request().unwrap();
    allowed_ip_req
        .headers_mut()
        .insert("Origin", "https://allowed.example".parse().unwrap());
    allowed_ip_req
        .headers_mut()
        .insert("X-Forwarded-For", "192.0.2.10".parse().unwrap());
    match tokio_tungstenite::connect_async(allowed_ip_req).await {
        Err(tungstenite::Error::Http(resp)) => assert_eq!(resp.status().as_u16(), 401),
        other => panic!("expected Bearer auth after client IP admission, got: {other:?}"),
    }

    // 3a. Disallowed Origin rejected at HTTP handshake with 403
    let mut bad_origin_req = ws_url.clone().into_client_request().unwrap();
    bad_origin_req
        .headers_mut()
        .insert("Origin", "https://evil.example".parse().unwrap());
    bad_origin_req.headers_mut().insert(
        "Authorization",
        format!("Bearer {admin_jwt}").parse().unwrap(),
    );
    match tokio_tungstenite::connect_async(bad_origin_req).await {
        Err(tungstenite::Error::Http(resp)) => assert_eq!(resp.status().as_u16(), 403),
        other => panic!("expected 403 Forbidden for disallowed Origin, got: {other:?}"),
    }

    // 3b. First message != session.start -> error event (invalid_state) + 1008 close
    let mut bad_start_req = ws_url.clone().into_client_request().unwrap();
    bad_start_req
        .headers_mut()
        .insert("Origin", "https://allowed.example".parse().unwrap());
    bad_start_req.headers_mut().insert(
        "Authorization",
        format!("Bearer {admin_jwt}").parse().unwrap(),
    );
    let (mut ws_bad, _) = tokio_tungstenite::connect_async(bad_start_req).await.unwrap();
    ws_bad
        .send(WsMsg::Text(json!({ "event": "input.end" }).to_string().into()))
        .await
        .unwrap();
    assert_realtime_error(&mut ws_bad, "invalid_state", "First message must be session.start", 1008).await;

    let mut unsupported_req = ws_url.clone().into_client_request().unwrap();
    unsupported_req.headers_mut().insert(
        "Authorization",
        format!("Bearer {admin_jwt}").parse().unwrap(),
    );
    let (mut ws_unsupported, _) = tokio_tungstenite::connect_async(unsupported_req).await.unwrap();
    ws_unsupported
        .send(WsMsg::Text(
            json!({
                "event": "session.start",
                "protocol_version": 1,
                "task": "audio.unsupported",
                "input": {}
            })
            .to_string()
            .into(),
        ))
        .await
        .unwrap();
    assert_realtime_error(
        &mut ws_unsupported, "unsupported_task", "Model does not support this task", 1008,
    ).await;

    // 3c. Full session.start -> PCM16 binary -> transcription.delta -> input.end -> closed
    let mut good_req = ws_url.clone().into_client_request().unwrap();
    good_req
        .headers_mut()
        .insert("Origin", "https://allowed.example".parse().unwrap());
    good_req.headers_mut().insert(
        "Authorization",
        format!("Bearer {admin_jwt}").parse().unwrap(),
    );
    let start_event = WsMsg::Text(json!({
        "event": "session.start", "protocol_version": 1,
        "task": "audio.transcription",
        "input": { "format": "pcm16", "sample_rate": 16000 },
        "parameters": {}
    }).to_string().into());
    let (mut ws_ok, _) = tokio_tungstenite::connect_async(good_req.clone()).await.unwrap();
    ws_ok.send(start_event.clone()).await.unwrap();

    let started_msg = ws_ok.next().await.unwrap().unwrap();
    let started_ev: Value = serde_json::from_str(started_msg.to_text().unwrap()).unwrap();
    assert_eq!(started_ev["event"], "session.started");

    // Advance one turn so the busy replica is tried first. Only fallback can succeed.
    assert_eq!(state.supervisor.realtime_candidates("p4-audio").len(), 2);
    let (mut second, _) = tokio_tungstenite::connect_async(good_req.clone()).await.unwrap();
    second.send(start_event.clone()).await.unwrap();
    let started = tokio::time::timeout(Duration::from_secs(10), second.next())
        .await.unwrap().unwrap().unwrap();
    let event: Value = serde_json::from_str(started.to_text().unwrap()).unwrap();
    assert_eq!(event["event"], "session.started");
    let (mut third, _) = tokio_tungstenite::connect_async(good_req).await.unwrap();
    third.send(start_event).await.unwrap();
    assert_realtime_error(&mut third, "capacity_exceeded", "Realtime capacity unavailable", 1013).await;
    second.close(None).await.unwrap();

    ws_ok.send(WsMsg::Binary(vec![1u8; 320].into())).await.unwrap();
    let mut saw_delta = false;
    let mut saw_completed = false;
    let mut saw_closed = false;

    for _ in 0..8 {
        match tokio::time::timeout(Duration::from_secs(5), ws_ok.next()).await {
            Ok(Some(Ok(WsMsg::Text(txt)))) => {
                let ev: Value = serde_json::from_str(&txt).unwrap();
                match ev["event"].as_str() {
                    Some("output") => {
                        let data = &ev["data"];
                        match data["event"].as_str() {
                            Some("transcription.delta") => {
                                assert_eq!(data["text"], "mock-rt:320");
                                saw_delta = true;
                                ws_ok
                                    .send(WsMsg::Text(
                                        json!({ "event": "input.end" }).to_string().into(),
                                    ))
                                    .await
                                    .unwrap();
                            }
                            Some("transcription.completed") => saw_completed = true,
                            _ => {}
                        }
                    }
                    Some("session.closed") => {
                        saw_closed = true;
                        break;
                    }
                    _ => {}
                }
            }
            Ok(Some(Ok(WsMsg::Close(_)))) | Ok(None) => break,
            other => panic!("unexpected realtime message: {other:?}"),
        }
    }
    assert!(saw_delta && saw_completed && saw_closed);

    // 3d. Oversized messages return an error event followed by close 1009.
    let mut big_req = ws_url.clone().into_client_request().unwrap();
    big_req
        .headers_mut()
        .insert("Origin", "https://allowed.example".parse().unwrap());
    big_req.headers_mut().insert(
        "Authorization",
        format!("Bearer {admin_jwt}").parse().unwrap(),
    );
    let (mut ws_big, _) = tokio_tungstenite::connect_async(big_req).await.unwrap();
    ws_big
        .send(WsMsg::Text(
            json!({
                "event": "session.start",
                "protocol_version": 1,
                "task": "audio.transcription",
                "input": { "format": "pcm16", "sample_rate": 16000 },
                "parameters": {}
            })
            .to_string()
            .into(),
        ))
        .await
        .unwrap();
    let started = ws_big.next().await.unwrap().unwrap();
    let event: Value = serde_json::from_str(started.to_text().unwrap()).unwrap();
    assert_eq!(event["event"], "session.started");
    ws_big.send(WsMsg::Binary(vec![0u8; 65537].into())).await.unwrap();
    assert_realtime_error(&mut ws_big, "message_too_large", "Media frame exceeds limit", 1009).await;

    let mut big_control_req = ws_url.into_client_request().unwrap();
    big_control_req.headers_mut().insert(
        "Authorization",
        format!("Bearer {admin_jwt}").parse().unwrap(),
    );
    let (mut ws_big_control, _) = tokio_tungstenite::connect_async(big_control_req).await.unwrap();
    ws_big_control.send(WsMsg::Text("x".repeat(65537).into())).await.unwrap();
    assert_realtime_error(
        &mut ws_big_control, "message_too_large", "Control message exceeds limit", 1009,
    ).await;

    // Cleanup models and servers cleanly
    assert_eq!(
        client
            .delete(format!("{base_url}/v1/models/p4-audio"))
            .bearer_auth(&admin_jwt)
            .send()
            .await
            .unwrap()
            .status(),
        reqwest::StatusCode::OK
    );
    assert_eq!(
        client
            .delete(format!("{base_url}/v1/models/p4-bench-llm"))
            .bearer_auth(&admin_jwt)
            .send()
            .await
            .unwrap()
            .status(),
        reqwest::StatusCode::OK
    );

    // Realtime client IP allowlist must also enforce 403 when --no-auth (auth_enabled = false) (P2 #3).
    let no_auth_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let no_auth_addr = no_auth_listener.local_addr().unwrap();
    let mut no_auth_cfg = AuthRuntimeConfig::from_env(false);
    no_auth_cfg.trusted_proxies.insert("127.0.0.1".into());
    let no_auth_paths = ResolvedStatePaths::resolve(&dir.path().join("no_auth"), support::catalog_dir(), None, None);
    let no_auth_facade = AuthFacade::open(&no_auth_paths, no_auth_cfg).unwrap();
    let no_auth_settings = Arc::new(SystemSettingsStore::open(&no_auth_paths.system_settings_file).unwrap());
    let no_auth_history = Arc::new(LaunchHistoryStore::open(&no_auth_paths.launch_history_db).unwrap());
    let no_auth_sup = Arc::new(
        ReplicaSupervisor::new(
            AbiBaseConfig::from_env(PathBuf::from(WORKSPACE_ROOT).join("python")),
            IpcRuntimeConfig::default(),
            no_auth_paths.xinference_home.clone(),
            None,
            no_auth_paths.writable_cache_dir.clone(),
            no_auth_paths.writable_virtualenv_dir.clone(),
            None,
        ),
    );
    let no_auth_ops = OpsService::open(
        &no_auth_paths,
        &no_auth_addr.to_string(),
        CONTRACT_VERSION,
        no_auth_settings.clone(),
        no_auth_sup.clone(),
    )
    .unwrap();
    let no_auth_state = Arc::new(AppState {
        paths: no_auth_paths.clone(),
        auth: no_auth_facade,
        favorites: FavoritesStore::open(&no_auth_paths.auth_db).unwrap(),
        history: no_auth_history.clone(),
        settings: no_auth_settings,
        monitor_config: Arc::new(MonitorConfigStore::open(&no_auth_paths.monitor_config_db).unwrap()),
        metrics: MetricsRegistry::new(),
        ops: no_auth_ops,
        oidc: OidcService::new(),
        benchmarks: BenchmarkService::open(no_auth_paths.benchmark_dir(), None).unwrap(),
        registry: RegistryFacade::load(&no_auth_paths).unwrap(),
        supervisor: no_auth_sup.clone(),
        autostart: Arc::new(AutostartScheduler::new(no_auth_sup, no_auth_history)),
        downloads: Arc::new(
            DownloadManager::open(
                &no_auth_paths.download_tasks_db,
                &no_auth_paths.writable_cache_dir,
                &no_auth_addr.to_string(),
            )
            .unwrap(),
        ),
        maintenance: Arc::new(MaintenanceService::new(
            no_auth_paths.writable_virtualenv_dir.clone(),
            None,
            no_auth_paths.writable_cache_dir.clone(),
            None,
            no_auth_paths.xinference_home.clone(),
            no_auth_addr.to_string(),
        )),
        shutdown_tx: tokio::sync::watch::channel(false).0,
        started_at: Instant::now(),
        bind_addr: no_auth_addr.to_string(),
    });
    let no_auth_srv = tokio::spawn(async move {
        let _ = axum::serve(no_auth_listener, build_router(no_auth_state)).await;
    });
    let mut no_auth_ip_req = format!("ws://{no_auth_addr}/v1/models/p4-audio/realtime")
        .into_client_request()
        .unwrap();
    no_auth_ip_req
        .headers_mut()
        .insert("Origin", "https://allowed.example".parse().unwrap());
    no_auth_ip_req
        .headers_mut()
        .insert("X-Forwarded-For", "198.51.100.20".parse().unwrap());
    match tokio_tungstenite::connect_async(no_auth_ip_req).await {
        Err(tungstenite::Error::Http(resp)) => assert_eq!(resp.status().as_u16(), 403),
        other => panic!("expected 403 Forbidden under --no-auth for disallowed IP, got: {other:?}"),
    }
    no_auth_srv.abort();

    benchmarks.close().await;
    downloads.shutdown_all();
    supervisor.shutdown_all().await;
    shutdown_tx.send_replace(true);
    let _ = server_handle.await;
    idp_handle.abort();
}
