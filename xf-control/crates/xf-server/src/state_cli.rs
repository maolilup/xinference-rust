use std::net::{TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{bail, Context};
use clap::{Args, Subcommand};
use serde_json::json;
use xf_config::{ResolvedStatePaths, StatePathKind};
use xf_store::{
    capture_state_snapshot, checkpoint_sqlite_file, recover_interrupted_restore,
    restore_state_snapshot, verify_state_snapshot, ExclusiveFileLock, SnapshotError,
};

pub const SERVER_LOCK_FILENAME: &str = ".xf-server.lock";
const ENDPOINT_STOP_PROBE_TIMEOUT_MS: u64 = 3000;

pub fn acquire_server_lock(xinference_home: &Path) -> anyhow::Result<ExclusiveFileLock> {
    let lock_path = xinference_home.join(SERVER_LOCK_FILENAME);
    match ExclusiveFileLock::try_acquire(&lock_path) {
        Ok(lock) => Ok(lock),
        Err(SnapshotError::OperationInProgress { lock_path }) => {
            bail!(
                "xf-server or state maintenance lock is currently held at {} (stop running service before proceeding)",
                lock_path.display()
            );
        }
        Err(err) => Err(err.into()),
    }
}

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
    pub fn resolve(&self) -> ResolvedStatePaths {
        let catalog_dir = self
            .model_dir
            .clone()
            .unwrap_or_else(|| self.xinference_home.join("model"));
        ResolvedStatePaths::resolve(
            &self.xinference_home,
            &catalog_dir,
            self.cache_dir.clone(),
            None,
        )
    }
}

#[derive(Debug, Subcommand)]
pub enum StateCommand {
    /// Capture an integrity-verified full-state snapshot using runtime-resolved paths.
    Snapshot {
        #[command(flatten)]
        paths: StatePathArgs,

        /// Destination directory for the snapshot bundle.
        #[arg(long)]
        snapshot_dir: PathBuf,

        /// Optional host:port endpoint to probe and confirm stopped before snapshotting.
        #[arg(long)]
        check_stopped_addr: Option<String>,
    },

    /// Verify a snapshot bundle's target path alignment, SHA-256 digests, and SQLite integrity.
    Verify {
        #[command(flatten)]
        paths: StatePathArgs,

        /// Directory containing `manifest.json` and `items/`.
        #[arg(long)]
        snapshot_dir: PathBuf,
    },

    /// Restore live state transactionally from a verified snapshot bundle.
    Restore {
        #[command(flatten)]
        paths: StatePathArgs,

        /// Source snapshot bundle directory.
        #[arg(long)]
        snapshot_dir: PathBuf,

        /// Optional host:port endpoint to probe and confirm stopped before restoring.
        #[arg(long)]
        check_stopped_addr: Option<String>,
    },

    /// Validate and finish recovery from `.xf-restore-journal.json` without starting a new restore.
    Recover {
        #[command(flatten)]
        paths: StatePathArgs,

        /// Optional host:port endpoint to probe and confirm stopped before recovering.
        #[arg(long)]
        check_stopped_addr: Option<String>,
    },
}

fn ensure_endpoint_stopped(addr_str: &str) -> anyhow::Result<()> {
    let addrs: Vec<_> = addr_str
        .to_socket_addrs()
        .with_context(|| format!("Invalid --check-stopped-addr `{addr_str}`"))?
        .collect();
    if addrs.is_empty() {
        bail!("--check-stopped-addr `{addr_str}` did not resolve to any address");
    }
    for addr in addrs {
        match TcpStream::connect_timeout(&addr, Duration::from_millis(ENDPOINT_STOP_PROBE_TIMEOUT_MS))
        {
            Ok(_) => {
                bail!(
                    "Refusing state operation: service endpoint `{addr_str}` ({addr}) is still accepting TCP connections; stop server first"
                );
            }
            Err(e) if e.kind() == std::io::ErrorKind::ConnectionRefused => {}
            Err(e) => {
                bail!(
                    "Unable to confirm service endpoint `{addr_str}` ({addr}) is stopped: {e}"
                );
            }
        }
    }
    Ok(())
}

fn verify_writers_stopped(
    paths: &ResolvedStatePaths,
    check_stopped_addr: Option<&str>,
    require_sqlite_checkpoint: bool,
) -> anyhow::Result<ExclusiveFileLock> {
    if let Some(addr_str) = check_stopped_addr {
        ensure_endpoint_stopped(addr_str)?;
    }
    let server_lock = acquire_server_lock(&paths.xinference_home)?;
    if require_sqlite_checkpoint {
        let jpath = paths.xinference_home.join(".xf-restore-journal.json");
        if jpath.exists() {
            bail!(
                "Refusing snapshot while restore journal exists at {}; run `xf-server state recover` first",
                jpath.display()
            );
        }
        for spec in paths.snapshot_specs() {
            if spec.kind == StatePathKind::SqliteDb && spec.path.is_file() {
                checkpoint_sqlite_file(&spec.path).with_context(|| {
                    format!(
                        "SQLite writer still active or WAL checkpoint incomplete for `{}` ({})",
                        spec.key,
                        spec.path.display()
                    )
                })?;
            }
        }
    }
    Ok(server_lock)
}

pub fn run_state_command(cmd: StateCommand) -> anyhow::Result<()> {
    match cmd {
        StateCommand::Snapshot {
            paths: path_args,
            snapshot_dir,
            check_stopped_addr,
        } => {
            let paths = path_args.resolve();
            let _server_lock = verify_writers_stopped(&paths, check_stopped_addr.as_deref(), true)?;
            let manifest = capture_state_snapshot(&paths, &snapshot_dir)?;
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
            let paths = path_args.resolve();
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
        } => {
            let paths = path_args.resolve();
            let _server_lock =
                verify_writers_stopped(&paths, check_stopped_addr.as_deref(), false)?;
            let manifest = restore_state_snapshot(&snapshot_dir, &paths)?;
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
        } => {
            let paths = path_args.resolve();
            let _server_lock =
                verify_writers_stopped(&paths, check_stopped_addr.as_deref(), false)?;
            let recovered = recover_interrupted_restore(&paths)?;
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
