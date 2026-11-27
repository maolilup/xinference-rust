use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use clap::{Parser, Subcommand};
use tracing_subscriber::EnvFilter;
use xf_config::{AbiBaseConfig, AuthRuntimeConfig, IpcRuntimeConfig, ResolvedStatePaths};
use xf_registry::RegistryFacade;
use xf_runtime::{DownloadManager, DownloadWorkerConfig, MaintenanceService, ReplicaSupervisor};
use xf_store::{AuthFacade, FavoritesStore, LaunchHistoryStore, SystemSettingsStore};

use xf_server::{build_router, AppState};

mod state_cli;
mod stop_write_guard;

#[derive(Debug, Subcommand)]
enum ServerCommand {
    /// Offline / pre-cutover state snapshot, verification, restore, and crash-journal recovery.
    State {
        #[command(subcommand)]
        action: state_cli::StateCommand,
    },
}

#[derive(Debug, Parser)]
#[command(name = "xf-server", about = "Xinference v4.2.0 Rust Control Plane")]
struct CliArgs {
    #[command(subcommand)]
    command: Option<ServerCommand>,

    #[arg(long, env = "XINFERENCE_HOST", default_value = "127.0.0.1")]
    host: String,

    #[arg(long, env = "XINFERENCE_PORT", default_value_t = 19997)]
    port: u16,

    /// Isolated XINFERENCE_HOME for auth DB, secrets, launch history, settings, and custom models.
    #[arg(long, env = "XINFERENCE_HOME")]
    xinference_home: Option<PathBuf>,

    /// Read-only path to v4.2.0 `xinference/model` directory (390 categorized JSON files).
    #[arg(long, env = "XINFERENCE_MODEL_CATALOG_DIR")]
    model_dir: Option<PathBuf>,

    /// Optional cache root for model weights & download tasks.
    #[arg(long, env = "XINFERENCE_CACHE_DIR")]
    cache_dir: Option<PathBuf>,

    /// Optional Next.js static export directory for Web UI hosting.
    #[arg(long, env = "XINFERENCE_FRONTEND_DIST")]
    frontend_dist: Option<PathBuf>,

    /// Directory containing the `xf_adapter` zero-dependency Python package.
    #[arg(long, env = "XF_ADAPTER_PARENT_DIR")]
    adapter_dir: Option<PathBuf>,

    /// Optional fallback Python venv root when no model-specific v4 venv exists.
    #[arg(long, env = "XF_FALLBACK_PYTHON_VENV")]
    fallback_venv: Option<PathBuf>,

    /// Maximum concurrent in-flight IPC requests per model replica (M3 multiplexing).
    #[arg(long, env = "XF_MAX_IN_FLIGHT", default_value_t = 8)]
    max_in_flight: usize,

    /// Disable authentication (for testing only; enabled by default matching v4.2.0).
    #[arg(long, default_value_t = false)]
    no_auth: bool,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let args = CliArgs::parse();
    if let Some(ServerCommand::State { action }) = args.command {
        return state_cli::run_state_command(action);
    }

    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    let xinference_home = args.xinference_home.ok_or_else(|| {
        anyhow::anyhow!("--xinference-home (or XINFERENCE_HOME) is required in server mode")
    })?;
    let model_dir = args.model_dir.ok_or_else(|| {
        anyhow::anyhow!("--model-dir (or XINFERENCE_MODEL_CATALOG_DIR) is required in server mode")
    })?;
    let started_at = Instant::now();

    let paths = ResolvedStatePaths::resolve(
        &xinference_home,
        &model_dir,
        args.cache_dir.clone(),
        args.frontend_dist,
    );
    let _server_lock = stop_write_guard::ensure_clean_startup_state(&paths)?;
    let auth_cfg = AuthRuntimeConfig::from_env(!args.no_auth);
    let auth = AuthFacade::open(&paths, auth_cfg)?;
    if auth.config().auth_enabled {
        if let Some(setup_token) = auth.setup_token()? {
            tracing::info!(
                "Initial setup required. Use setup_token={} at POST /v1/admin/setup",
                setup_token
            );
        }
    }

    let favorites = FavoritesStore::open(&paths.auth_db)?;
    let history = LaunchHistoryStore::open(&paths.launch_history_db)?;
    let settings = Arc::new(SystemSettingsStore::open(&paths.system_settings_file)?);
    let registry = RegistryFacade::load(&paths)?;
    let stats = registry.stats();
    tracing::info!(
        "Loaded {} static model JSON files ({} entries) in {} ms",
        stats.json_files_loaded,
        stats.raw_entries_loaded,
        stats.load_elapsed_ms
    );

    let bind_addr = format!("{}:{}", args.host, args.port);
    let addr: SocketAddr = bind_addr.parse()?;

    let adapter_parent = args
        .adapter_dir
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../python"));
    let abi_config = AbiBaseConfig::from_env(adapter_parent);
    let mut ipc_config = IpcRuntimeConfig::default();
    ipc_config.max_in_flight = args.max_in_flight.max(1);

    let supervisor = Arc::new(
        ReplicaSupervisor::new(
            abi_config.clone(),
            ipc_config,
            paths.xinference_home.clone(),
            paths.cache_dir.clone(),
            paths.writable_cache_dir.clone(),
            paths.writable_virtualenv_dir.clone(),
            args.fallback_venv.clone(),
        )
        .with_system_settings(settings.clone()),
    );

    // Strictly separate writable instance directories (`paths.writable_*`) from
    // read-only shared production reuse directories (`paths.cache_dir`, `abi_config.virtualenv_root`).
    let worker_cfg = DownloadWorkerConfig::from_server_paths(
        args.fallback_venv.as_deref(),
        abi_config.clone(),
        paths.xinference_home.clone(),
        std::env::var_os("XF_DOWNLOAD_MIRROR_DIR").map(PathBuf::from),
    );
    let downloads = Arc::new(
        DownloadManager::open(
            &paths.download_tasks_db,
            &paths.writable_cache_dir,
            bind_addr.clone(),
        )?
        .with_worker_config(worker_cfg)
        .with_system_settings(settings.clone()),
    );
    let maintenance = Arc::new(MaintenanceService::new(
        paths.writable_virtualenv_dir.clone(),
        abi_config.virtualenv_root.clone(),
        paths.writable_cache_dir.clone(),
        paths.cache_dir.clone(),
        paths.xinference_home.clone(),
        bind_addr.clone(),
    ));

    let state = Arc::new(AppState {
        paths,
        auth,
        favorites,
        history,
        settings,
        registry,
        supervisor: supervisor.clone(),
        downloads: downloads.clone(),
        maintenance,
        started_at,
        bind_addr,
    });

    let app = build_router(state);
    let listener = tokio::net::TcpListener::bind(addr).await?;
    tracing::info!(
        "xf-server listening on http://{} (startup {} ms)",
        addr,
        started_at.elapsed().as_millis()
    );

    axum::serve(
        listener,
        app.into_make_service_with_connect_info::<SocketAddr>(),
    )
    .with_graceful_shutdown(shutdown_signal())
    .await?;

    downloads.shutdown_all();
    supervisor.shutdown_all().await;
    Ok(())
}

async fn shutdown_signal() {
    let _ = tokio::signal::ctrl_c().await;
    tracing::info!("Received Ctrl+C, shutting down xf-server");
}
