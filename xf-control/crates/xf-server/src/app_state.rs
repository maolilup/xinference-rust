use std::sync::Arc;
use std::time::Instant;

use tokio::sync::watch;
use xf_config::ResolvedStatePaths;
use xf_registry::RegistryFacade;
use xf_runtime::{AutostartScheduler, DownloadManager, MaintenanceService, ReplicaSupervisor};
use xf_store::{
    AuthFacade, FavoritesStore, LaunchHistoryStore, MonitorConfigStore, SystemSettingsStore,
};

use crate::benchmark_service::BenchmarkService;
use crate::metrics_registry::MetricsRegistry;
use crate::oidc_service::OidcService;
use crate::ops_service::OpsService;

pub struct AppState {
    pub paths: ResolvedStatePaths,
    pub auth: AuthFacade,
    pub favorites: FavoritesStore,
    pub history: Arc<LaunchHistoryStore>,
    pub settings: Arc<SystemSettingsStore>,
    pub monitor_config: Arc<MonitorConfigStore>,
    pub metrics: Arc<MetricsRegistry>,
    pub ops: Arc<OpsService>,
    pub oidc: Arc<OidcService>,
    pub benchmarks: Arc<BenchmarkService>,
    pub registry: RegistryFacade,
    pub supervisor: Arc<ReplicaSupervisor>,
    pub autostart: Arc<AutostartScheduler>,
    pub downloads: Arc<DownloadManager>,
    pub maintenance: Arc<MaintenanceService>,
    pub shutdown_tx: watch::Sender<bool>,
    pub started_at: Instant,
    pub bind_addr: String,
}

pub type SharedState = Arc<AppState>;
