use std::path::PathBuf;

use clap::{Args, Subcommand};
use serde_json::json;
use xf_config::ResolvedStatePaths;
use xf_store::{
    capture_state_snapshot, recover_interrupted_restore, restore_state_snapshot,
    verify_state_snapshot,
};

use crate::installed_layout;
use crate::stop_write_guard::StopWriteGuard;

#[derive(Debug, Args)]
pub struct StatePathArgs {
    /// Target instance XINFERENCE_HOME directory.
    #[arg(long, env = "XINFERENCE_HOME")]
    pub xinference_home: PathBuf,

    /// Optional built-in catalog directory (`xinference/model`); defaults to `<xinference_home>/model`.
    #[arg(long, env = "XINFERENCE_MODEL_CATALOG_DIR")]
    pub model_dir: Option<PathBuf>,

    /// Optional read-only shared weight cache root.
    #[arg(long, env = "XINFERENCE_CACHE_DIR")]
    pub cache_dir: Option<PathBuf>,
}

impl StatePathArgs {
    pub fn resolve(&self) -> anyhow::Result<ResolvedStatePaths> {
        let catalog_dir = self
            .model_dir
            .clone()
            .unwrap_or_else(|| self.xinference_home.join("model"));
        let exe = std::env::current_exe()?;
        installed_layout::resolve_state_paths(
            &self.xinference_home,
            &catalog_dir,
            self.cache_dir.clone(),
            None,
            installed_layout::discover(exe.parent())?.as_deref(),
        )
    }
}

#[derive(Debug, Subcommand)]
pub enum StateCommand {
    /// Capture an integrity-verified full-state snapshot after verifying all writers are stopped.
    Snapshot {
        #[command(flatten)]
        paths: StatePathArgs,

        /// Destination directory for the snapshot bundle.
        #[arg(long)]
        snapshot_dir: PathBuf,

        /// Required host:port endpoint to probe and confirm stopped before/after snapshotting.
        #[arg(long, env = "XF_CHECK_STOPPED_ADDR")]
        check_stopped_addr: String,

        /// Optional legacy/worker PIDs that must already have exited before snapshotting.
        #[arg(long = "check-stopped-pid")]
        check_stopped_pids: Vec<u32>,
    },

    /// Verify a snapshot bundle's target path alignment, SHA-256 digests, and SQLite integrity.
    Verify {
        #[command(flatten)]
        paths: StatePathArgs,

        /// Directory containing `manifest.json` and `items/`.
        #[arg(long)]
        snapshot_dir: PathBuf,
    },

    /// Restore live state transactionally after verifying all writers are stopped.
    Restore {
        #[command(flatten)]
        paths: StatePathArgs,

        /// Source snapshot bundle directory.
        #[arg(long)]
        snapshot_dir: PathBuf,

        /// Required host:port endpoint to probe and confirm stopped before/after restoring.
        #[arg(long, env = "XF_CHECK_STOPPED_ADDR")]
        check_stopped_addr: String,

        /// Optional legacy/worker PIDs that must already have exited before restoring.
        #[arg(long = "check-stopped-pid")]
        check_stopped_pids: Vec<u32>,
    },

    /// Validate and finish recovery from `.xf-restore-journal.json` after verifying writers stopped.
    Recover {
        #[command(flatten)]
        paths: StatePathArgs,

        /// Required host:port endpoint to probe and confirm stopped before/after recovering.
        #[arg(long, env = "XF_CHECK_STOPPED_ADDR")]
        check_stopped_addr: String,

        /// Optional legacy/worker PIDs that must already have exited before recovering.
        #[arg(long = "check-stopped-pid")]
        check_stopped_pids: Vec<u32>,
    },
}

pub fn run_state_command(cmd: StateCommand) -> anyhow::Result<()> {
    match cmd {
        StateCommand::Snapshot {
            paths: path_args,
            snapshot_dir,
            check_stopped_addr,
            check_stopped_pids,
        } => {
            let paths = path_args.resolve()?;
            let guard = StopWriteGuard::verify_before(
                &paths,
                &check_stopped_addr,
                &check_stopped_pids,
                true,
            )?;
            let manifest = capture_state_snapshot(&paths, &snapshot_dir)?;
            if let Err(err) = guard.verify_remained_stopped(&paths) {
                let _ = std::fs::remove_file(snapshot_dir.join("manifest.json"));
                return Err(err);
            }
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "action": "snapshot",
                    "status": "ok",
                    "xinference_home": paths.xinference_home,
                    "snapshot_dir": snapshot_dir,
                    "entries_count": manifest.entries.len(),
                }))?
            );
        }
        StateCommand::Verify {
            paths: path_args,
            snapshot_dir,
        } => {
            let paths = path_args.resolve()?;
            let manifest = verify_state_snapshot(&snapshot_dir, &paths)?;
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "action": "verify",
                    "status": "ok",
                    "xinference_home": paths.xinference_home,
                    "snapshot_dir": snapshot_dir,
                    "entries_count": manifest.entries.len(),
                }))?
            );
        }
        StateCommand::Restore {
            paths: path_args,
            snapshot_dir,
            check_stopped_addr,
            check_stopped_pids,
        } => {
            let paths = path_args.resolve()?;
            let guard = StopWriteGuard::verify_before(
                &paths,
                &check_stopped_addr,
                &check_stopped_pids,
                false,
            )?;
            let manifest = restore_state_snapshot(&snapshot_dir, &paths)?;
            guard.verify_remained_stopped(&paths)?;
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "action": "restore",
                    "status": "ok",
                    "xinference_home": paths.xinference_home,
                    "snapshot_dir": snapshot_dir,
                    "entries_count": manifest.entries.len(),
                }))?
            );
        }
        StateCommand::Recover {
            paths: path_args,
            check_stopped_addr,
            check_stopped_pids,
        } => {
            let paths = path_args.resolve()?;
            let guard = StopWriteGuard::verify_before(
                &paths,
                &check_stopped_addr,
                &check_stopped_pids,
                false,
            )?;
            let recovered = recover_interrupted_restore(&paths)?;
            guard.verify_remained_stopped(&paths)?;
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "action": "recover",
                    "status": "ok",
                    "xinference_home": paths.xinference_home,
                    "recovered": recovered,
                }))?
            );
        }
    }
    Ok(())
}
