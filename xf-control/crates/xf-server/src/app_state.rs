use std::sync::Arc;
use std::time::Instant;

use xf_config::ResolvedStatePaths;
use xf_registry::RegistryFacade;
use xf_runtime::{DownloadManager, MaintenanceService, ReplicaSupervisor};
use xf_store::{AuthFacade, FavoritesStore, LaunchHistoryStore, SystemSettingsStore};

pub struct AppState {
    pub paths: ResolvedStatePaths,
    pub auth: AuthFacade,
    pub favorites: FavoritesStore,
    pub history: LaunchHistoryStore,
    pub settings: Arc<SystemSettingsStore>,
    pub registry: RegistryFacade,
    pub supervisor: Arc<ReplicaSupervisor>,
    pub downloads: Arc<DownloadManager>,
    pub maintenance: Arc<MaintenanceService>,
    pub started_at: Instant,
    pub bind_addr: String,
}

pub type SharedState = Arc<AppState>;
