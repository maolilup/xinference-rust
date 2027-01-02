use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use clap::{Parser, Subcommand};
use serde_json::json;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpStream;
use tokio::sync::watch;
use xf_config::{AbiBaseConfig, AuthRuntimeConfig, IpcRuntimeConfig};
use xf_registry::RegistryFacade;
use xf_runtime::{
    AutostartScheduler, DownloadManager, DownloadWorkerConfig, MaintenanceService,
    ReplicaSupervisor,
};
use xf_runtime::local_worker::{run_local_worker, LocalWorker, WorkerArtifact};
use xf_store::{
    AuthFacade, FavoritesStore, LaunchHistoryStore, MonitorConfigStore, SystemSettingsStore,
};

use xf_server::hosted_supervisor::{
    run_hosted_supervisor, HostedLaunchConfig, HostedUpgradeTarget,
};
use xf_server::oidc_service::OidcConfig;
use xf_server::ops_service::{
    HostControlEndpoint, CHILD_IDENTITY_ENV, HOST_CONTROL_PROTOCOL_VERSION,
};
use xf_server::routes::cluster_routes::CONTRACT_VERSION;
use xf_server::runtime_log::{init_tracing, RUNTIME_LOG_TARGET};
use xf_server::{
    build_router, AppState, BenchmarkService, MetricsRegistry, OidcService, OpsService,
};

mod embedded_adapter;
mod embedded_frontend;
mod telemetry;
mod installed_layout;
mod startup_console;
mod startup_defaults;
mod state_cli;
mod stop_write_guard;

#[derive(Debug, Subcommand)]
enum ServerCommand {
    #[command(hide = true)]
    WorkerHost,
    /// Report build metadata for the exact executable being qualified for release.
    BuildInfo,
    /// Offline / pre-cutover state snapshot, verification, restore, and crash-journal recovery.
    State {
        #[command(subcommand)]
        action: state_cli::StateCommand,
    },
}

const MODEL_CATALOG_ENV: &str = "XINFERENCE_MODEL_CATALOG_DIR";
const FRONTEND_DIST_ENV: &str = "XINFERENCE_FRONTEND_DIST";
const ADAPTER_PARENT_ENV: &str = "XF_ADAPTER_PARENT_DIR";
const FALLBACK_VENV_ENV: &str = "XF_FALLBACK_PYTHON_VENV";

#[derive(Debug, Parser)]
#[command(name = "xf-server", about = "Xinference v4.2.0 Rust Control Plane")]
struct CliArgs {
    #[command(subcommand)]
    command: Option<ServerCommand>,

    #[arg(long, short = 'H', env = "XINFERENCE_HOST", default_value = "127.0.0.1")]
    host: String,

    #[arg(long, short = 'p', env = "XINFERENCE_PORT", default_value_t = 9997)]
    port: u16,

    /// Logger level matching `xinference-local --log-level` (DEBUG/INFO/WARNING/ERROR/CRITICAL).
    #[arg(long, env = "XINFERENCE_LOG_LEVEL", default_value = "INFO")]
    log_level: String,

    /// Isolated XINFERENCE_HOME for auth DB, secrets, launch history, settings, and custom models.
    #[arg(long, env = "XINFERENCE_HOME")]
    xinference_home: Option<PathBuf>,

    /// Read-only path to v4.2.0 `xinference/model` directory (390 categorized JSON files).
    #[arg(long, env = MODEL_CATALOG_ENV)]
    model_dir: Option<PathBuf>,

    /// Optional cache root for model weights & download tasks.
    #[arg(long, env = "XINFERENCE_CACHE_DIR")]
    cache_dir: Option<PathBuf>,

    /// Optional Next.js static export directory for Web UI hosting.
    #[arg(long, env = FRONTEND_DIST_ENV)]
    frontend_dist: Option<PathBuf>,

    /// Directory containing the `xf_adapter` zero-dependency Python package.
    #[arg(long, env = ADAPTER_PARENT_ENV)]
    adapter_dir: Option<PathBuf>,

    /// Optional fallback Python venv root when no model-specific v4 venv exists.
    #[arg(long, env = FALLBACK_VENV_ENV)]
    fallback_venv: Option<PathBuf>,

    /// Maximum concurrent in-flight IPC requests per model replica (M3 multiplexing).
    #[arg(long, env = "XF_MAX_IN_FLIGHT", default_value_t = 8)]
    max_in_flight: usize,

    /// Disable authentication (for testing only; enabled by default matching v4.2.0).
    #[arg(long, default_value_t = false)]
    no_auth: bool,

    /// Run parent supervisor host to manage child server relaunches & update handoff.
    #[arg(long, default_value_t = false)]
    hosted: bool,
}

fn main() -> anyhow::Result<()> {
    let args = CliArgs::parse();
    match args.command {
        Some(ServerCommand::State { action }) => return state_cli::run_state_command(action),
        Some(ServerCommand::WorkerHost) => {
            return Ok(tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()?
                .block_on(run_local_worker(CONTRACT_VERSION))?);
        }
        Some(ServerCommand::BuildInfo) => {
            println!("{}", json!({
                "source_revision": option_env!("XF_BUILD_COMMIT"),
                "contract_version": CONTRACT_VERSION,
                "debug_assertions": cfg!(debug_assertions),
            }));
            return Ok(());
        }
        None => {}
    }
    tokio::runtime::Builder::new_multi_thread().enable_all().build()?.block_on(run_server(args))
}

async fn run_server(args: CliArgs) -> anyhow::Result<()> {
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf));
    let cwd = std::env::current_dir().ok();

    let xinference_home = startup_defaults::resolve_xinference_home(args.xinference_home)?;
    let install_root = installed_layout::discover(exe_dir.as_deref())?;
    let uv = install_root.as_deref().and_then(installed_layout::find_uv);
    let explicit_venv = args.fallback_venv.filter(|p| !p.as_os_str().is_empty());
    let managed = startup_defaults::managed_bases(
        &AbiBaseConfig::managed_runtime_root(&xinference_home), CONTRACT_VERSION,
    );
    let legacy_install = install_root
        .as_deref()
        .is_some_and(installed_layout::is_legacy_install);
    let fallback_venv = match (install_root.as_deref(), explicit_venv) {
        (Some(_), Some(venv)) => {
            installed_layout::validate_runtime_venv(&venv, CONTRACT_VERSION)?;
            Some(venv)
        }
        (Some(_), None) if !legacy_install && !managed.is_empty() => managed.first().cloned(),
        (Some(root), None) => {
            Some(installed_layout::runtime_venv(root, uv.as_deref(), CONTRACT_VERSION)?)
        }
        (None, explicit) => explicit.or_else(|| {
            startup_defaults::discover_fallback_venv(None, exe_dir.as_deref(), cwd.as_deref())
        }).or_else(|| managed.first().cloned()),
    };
    let cargo_install = install_root.is_some() && !legacy_install;
    let resource_exe_dir = if cargo_install { None } else { exe_dir.as_deref() };
    let resource_cwd = if install_root.is_some() { None } else { cwd.as_deref() };
    let model_dir = startup_defaults::resolve_model_dir(
        args.model_dir,
        fallback_venv.as_deref(),
        resource_exe_dir,
        resource_cwd,
    )?;
    let frontend_dist = if install_root.is_some() {
        args.frontend_dist.filter(|path| !path.as_os_str().is_empty())
    } else {
        startup_defaults::resolve_frontend_dist(
            args.frontend_dist,
            fallback_venv.as_deref(),
            resource_exe_dir,
            resource_cwd,
        )
    };
    let adapter_parent =
        startup_defaults::resolve_adapter_dir(args.adapter_dir, resource_exe_dir, resource_cwd)
            .ok();

    let addr = tokio::net::lookup_host((args.host.as_str(), args.port))
        .await?
        .next()
        .ok_or_else(|| anyhow::anyhow!("No listen address found for {}", args.host))?;
    let auth_enabled =
        !args.no_auth && startup_defaults::parse_env_bool("XINFERENCE_AUTH_ADVANCED", true)?;
    let auth_cfg = AuthRuntimeConfig::from_env(auth_enabled);
    let oidc = OidcService::from_config(OidcConfig::from_env(), auth_cfg.auth_enabled)?;
    let mut paths = installed_layout::resolve_state_paths(
        &xinference_home,
        &model_dir,
        args.cache_dir,
        frontend_dist,
        install_root.as_deref(),
    )?;
    if args.hosted {
        // The managed API child owns the local runtime log.
        let _runtime_log = init_tracing(&args.log_level, None)?;
        let exe_path = std::env::current_exe()?;
        let child_args: Vec<String> = std::env::args()
            .skip(1)
            .filter(|a| a != "--hosted")
            .collect();
        // An upgrade may run an executable from a different directory.
        let child_resource_env = [
            (MODEL_CATALOG_ENV, Some(model_dir)),
            (ADAPTER_PARENT_ENV, adapter_parent),
            (FRONTEND_DIST_ENV, paths.frontend_dist),
            (FALLBACK_VENV_ENV, fallback_venv),
            (installed_layout::INSTALL_ROOT_ENV, install_root),
        ]
        .into_iter()
        .filter_map(|(key, path)| path.map(|path| (key, path)))
        .collect();
        return run_hosted_supervisor(HostedLaunchConfig {
            exe_path,
            child_args,
            child_resource_env,
            bind_addr: addr.to_string(),
            system_settings_file: paths.system_settings_file,
            upgrade_target: HostedUpgradeTarget::from_env()?,
        })
        .await;
    }

    let started_at = Instant::now();
    let embedded;
    let adapter_parent = match adapter_parent {
        Some(path) => path,
        None => {
            embedded = embedded_adapter::extract()?;
            embedded.path().to_path_buf()
        }
    };
    let mut abi_config = AbiBaseConfig::from_env(adapter_parent);
    startup_defaults::enrich_abi_config_from_venv(&mut abi_config, fallback_venv.as_deref());
    for base in &managed {
        startup_defaults::enrich_abi_config_from_venv(&mut abi_config, Some(base));
    }
    if install_root.is_some() {
        if let Some(tools) = uv.as_deref().and_then(Path::parent) {
            abi_config.extra_path_entries.insert(0, tools.to_path_buf());
        }
        abi_config.virtualenv_root = Some(installed_layout::shared_virtualenv_dir(&xinference_home));
        abi_config.model_runtime_paths =
            Some((paths.model_runtime_home.clone(), paths.custom_model_dir.clone()));
    }
    let _server_lock = stop_write_guard::ensure_clean_startup_state(&paths)?;
    // Fail on an occupied port before opening databases or starting model autostart.
    let listener = tokio::net::TcpListener::bind(addr).await?;
    let addr = listener.local_addr()?;
    let bind_addr = addr.to_string();
    let _bundled_frontend = if paths.frontend_dist.is_none() {
        let dist = embedded_frontend::extract()?;
        paths.frontend_dist = Some(dist.path().to_path_buf());
        Some(dist)
    } else {
        None
    };
    let runtime_log = init_tracing(&args.log_level, Some(&paths.log_dir))?;
    let auth = AuthFacade::open(&paths, auth_cfg)?;
    let setup_token = if auth_enabled { auth.setup_token()? } else { None };

    let favorites = FavoritesStore::open(&paths.auth_db)?;
    let history = Arc::new(LaunchHistoryStore::open(&paths.launch_history_db)?);
    let settings = Arc::new(SystemSettingsStore::open(&paths.system_settings_file)?);
    let monitor_config = Arc::new(MonitorConfigStore::open(&paths.monitor_config_db)?);
    let metrics = MetricsRegistry::new();
    let registry = RegistryFacade::load(&paths)?;
    let stats = registry.stats();
    tracing::info!(
        target: RUNTIME_LOG_TARGET,
        "Loaded {} static model JSON files ({} entries) in {} ms",
        stats.json_files_loaded,
        stats.raw_entries_loaded,
        stats.load_elapsed_ms
    );

    let mut ipc_config = IpcRuntimeConfig::default();
    ipc_config.max_in_flight = args.max_in_flight.max(1);
    let local_worker = Arc::new(LocalWorker::new(
        WorkerArtifact {
            executable: std::env::current_exe()?,
            version: CONTRACT_VERSION.into(),
        },
        ipc_config.hello_timeout_ms,
        ipc_config.shutdown_grace_ms,
    ));

    let supervisor = Arc::new(
        ReplicaSupervisor::new(
            abi_config.clone(),
            ipc_config,
            paths.xinference_home.clone(),
            paths.cache_dir.clone(),
            paths.writable_cache_dir.clone(),
            paths.writable_virtualenv_dir.clone(),
            fallback_venv.clone(),
        )
        .with_system_settings(settings.clone())
        .with_local_worker(local_worker),
    );

    let worker_cfg = DownloadWorkerConfig::from_server_paths(
        fallback_venv.as_deref(),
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

    let ops = OpsService::open(
        &paths,
        &bind_addr,
        CONTRACT_VERSION,
        settings.clone(),
        supervisor.clone(),
    )
    .map_err(|e| anyhow::anyhow!("Failed initializing ops service: {e:?}"))?;
    let benchmarks = BenchmarkService::open(paths.benchmark_dir(), fallback_venv.clone())
        .map_err(|e| anyhow::anyhow!("Failed initializing benchmark service: {e:?}"))?;

    let autostart = Arc::new(AutostartScheduler::new(supervisor.clone(), history.clone()));
    let _autostart_handle = autostart.spawn_background();
    autostart.trigger();
    let _idle_reaper = supervisor.spawn_idle_reaper(std::time::Duration::from_millis(
        xf_config::DEFAULT_IDLE_REAPER_POLL_MS,
    ));

    let (shutdown_tx, shutdown_rx) = watch::channel(false);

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
        started_at,
        bind_addr,
    });

    let export = telemetry::Export::start(&state.settings, &state.bind_addr);
    let mut app = build_router(state).layer(axum::Extension(runtime_log.health()));
    if let Some(export) = &export {
        app = export.instrument(app);
    }
    tracing::info!(
        target: RUNTIME_LOG_TARGET,
        "xf-server listening on http://{} (startup {} ms)",
        addr,
        started_at.elapsed().as_millis()
    );
    startup_console::announce_auth(addr, auth_enabled, setup_token.as_deref());
    drop(setup_token);

    if let Some(ctrl) = HostControlEndpoint::from_env() {
        spawn_hosted_child_bridge(
            ctrl,
            shutdown_tx,
            shutdown_rx.clone(),
            listener.local_addr()?.port(),
        );
    }

    // Synchronous cache and wait_ready requests depend on worker completion.
    // Start cancellation as soon as shutdown is signalled, before HTTP drains.
    let (drain_tx, drain_rx) = tokio::sync::oneshot::channel();
    let stopping = supervisor.clone();
    let server = axum::serve(
        listener,
        app.into_make_service_with_connect_info::<SocketAddr>(),
    )
    .with_graceful_shutdown(async move {
        wait_for_shutdown(shutdown_rx).await;
        stopping.begin_shutdown();
        let _ = drain_tx.send(());
    });
    let cleanup = async move {
        let _ = drain_rx.await;
        tokio::task::spawn_blocking(move || downloads.shutdown_all()).await
    };
    let (served, cleaned) = tokio::join!(async { server.await }, cleanup);
    benchmarks.close().await;
    supervisor.shutdown_all().await;
    if let Some(export) = export {
        export.shutdown().await;
    }
    cleaned?;
    served?;
    Ok(())
}

fn spawn_hosted_child_bridge(
    ctrl: HostControlEndpoint,
    shutdown_tx: watch::Sender<bool>,
    mut shutdown_rx: watch::Receiver<bool>,
    listen_port: u16,
) {
    let identity = std::env::var(CHILD_IDENTITY_ENV).unwrap_or_default();
    tokio::spawn(async move {
        let Ok(stream) = TcpStream::connect(("127.0.0.1", ctrl.port)).await else {
            return;
        };
        let (reader_half, mut writer_half) = stream.into_split();
        let pid = std::process::id();
        let reg = json!({
            "token": ctrl.token,
            "command": "register",
            "identity": identity,
            "pid": pid,
            "version": CONTRACT_VERSION,
        });
        let ready = json!({
            "state": "ready",
            "protocol": HOST_CONTROL_PROTOCOL_VERSION,
            "version": CONTRACT_VERSION,
            "pid": pid,
            "listen_port": listen_port,
        });
        if writer_half
            .write_all(format!("{reg}\n{ready}\n").as_bytes())
            .await
            .is_err()
        {
            return;
        }
        let _ = writer_half.flush().await;

        let mut reader = BufReader::new(reader_half);
        let mut line = String::new();
        loop {
            tokio::select! {
                res = reader.read_line(&mut line) => {
                    match res {
                        Ok(0) | Err(_) => {
                            shutdown_tx.send_replace(true);
                            break;
                        }
                        Ok(_) => {
                            if let Ok(v) = serde_json::from_str::<serde_json::Value>(line.trim()) {
                                if v.get("command").and_then(|c| c.as_str()) == Some("shutdown") {
                                    shutdown_tx.send_replace(true);
                                    break;
                                }
                            }
                            line.clear();
                        }
                    }
                }
                Ok(_) = shutdown_rx.changed() => {
                    if *shutdown_rx.borrow() {
                        let _ = writer_half.write_all(b"{\"state\":\"aborting\"}\n").await;
                        let _ = writer_half.flush().await;
                        break;
                    }
                }
            }
        }
    });
}

async fn wait_for_shutdown(mut shutdown_rx: watch::Receiver<bool>) {
    if *shutdown_rx.borrow() {
        return;
    }
    tokio::select! {
        _ = tokio::signal::ctrl_c() => {
            tracing::info!(target: RUNTIME_LOG_TARGET, "Received Ctrl+C, shutting down xf-server");
        }
        _ = shutdown_rx.wait_for(|&v| v) => {
            tracing::info!(target: RUNTIME_LOG_TARGET, "Received shutdown signal, shutting down xf-server");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_zero_args_and_upstream_short_flags_match_xinference_local() {
        let default_args = CliArgs::try_parse_from(["xf-server"]).unwrap();
        assert!(default_args.command.is_none());
        assert_eq!(default_args.host, "127.0.0.1");
        assert_eq!(default_args.port, 9997);
        assert_eq!(default_args.log_level, "INFO");

        let custom = CliArgs::try_parse_from([
            "xf-server",
            "-H",
            "0.0.0.0",
            "-p",
            "19997",
            "--log-level",
            "DEBUG",
        ])
        .unwrap();
        assert_eq!(custom.host, "0.0.0.0");
        assert_eq!(custom.port, 19997);
        assert_eq!(custom.log_level, "DEBUG");
    }
}
