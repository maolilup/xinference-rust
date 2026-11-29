use std::collections::HashMap;
use std::fs;
use std::io;
use std::path::Path;

use serde::ser::SerializeMap;
use serde::{Deserialize, Serialize, Serializer};
use serde_json::{json, Map, Value};

use super::{now_unix_ts, OpsError};

const WORKER_RELAUNCH_FILE: &str = "worker-relaunches.json";
const WORKER_JOURNAL_VERSION: u32 = 1;

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum WorkerRelaunchStatus {
    Installing,
    Migrating,
    Starting,
    Transferring,
    Pending,
    Succeeded,
    Failed,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkerRelaunchRecord {
    pub operation_id: String,
    pub source_worker: String,
    pub created_at: f64,
    status: WorkerRelaunchStatus,
    #[serde(flatten)]
    fields: Map<String, Value>,
}

impl WorkerRelaunchRecord {
    fn recover(&mut self, recovered_at: f64) -> Result<bool, OpsError> {
        let mut changed = false;
        // Older Rust records had a PID but omitted required upstream keys.
        let legacy_rust_record = self.fields.contains_key("source_pid");
        for key in ["source_incarnation", "target_worker", "python_executable"] {
            if !self.fields.contains_key(key) {
                if !legacy_rust_record {
                    return Err(OpsError::ServiceUnavailable(
                        "Invalid Worker relaunch journal records".into(),
                    ));
                }
                self.fields.insert(key.into(), Value::Null);
                changed = true;
            }
        }
        if !matches!(
            self.status,
            WorkerRelaunchStatus::Succeeded | WorkerRelaunchStatus::Failed
        ) {
            self.status = WorkerRelaunchStatus::Failed;
            self.fields.insert(
                "error".into(),
                json!("Worker handoff could not be confirmed after server startup"),
            );
            self.fields.insert("updated_at".into(), json!(recovered_at));
            self.fields
                .insert("finished_at".into(), json!(recovered_at));
            changed = true;
        }
        Ok(changed)
    }

    pub(super) fn matches_request(&self, address: &str, version: Option<&str>) -> bool {
        self.source_worker == address
            && self
                .fields
                .get("python_executable")
                .is_some_and(Value::is_null)
            && self.fields.get("requested_version").and_then(Value::as_str) == version
    }
}

#[derive(Serialize, Deserialize)]
pub(super) struct WorkerRelaunchJournal {
    version: u32,
    #[serde(serialize_with = "serialize_operations")]
    operations: HashMap<String, WorkerRelaunchRecord>,
    #[serde(flatten)]
    fields: Map<String, Value>,
}

fn serialize_operations<S: Serializer>(
    operations: &HashMap<String, WorkerRelaunchRecord>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    let mut ordered: Vec<_> = operations.iter().collect();
    // Upstream prunes completed operations in insertion order.
    ordered
        .sort_by(|(id_a, a), (id_b, b)| a.created_at.total_cmp(&b.created_at).then(id_a.cmp(id_b)));
    let mut map = serializer.serialize_map(Some(ordered.len()))?;
    for (id, record) in ordered {
        map.serialize_entry(id, record)?;
    }
    map.end()
}

impl WorkerRelaunchJournal {
    pub(super) fn open(home: &Path) -> Result<Self, OpsError> {
        let path = home.join(WORKER_RELAUNCH_FILE);
        let bytes = match fs::read(&path) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                return Ok(Self {
                    version: WORKER_JOURNAL_VERSION,
                    operations: HashMap::new(),
                    fields: Map::new(),
                });
            }
            Err(error) => {
                return Err(OpsError::ServiceUnavailable(format!(
                    "Failed reading Worker relaunch journal: {error}"
                )));
            }
        };
        let invalid = || {
            OpsError::ServiceUnavailable("Invalid or unsupported Worker relaunch journal".into())
        };
        let mut journal: Self = serde_json::from_slice(&bytes).map_err(|_| invalid())?;
        if journal.version != WORKER_JOURNAL_VERSION {
            return Err(invalid());
        }
        let recovered_at = now_unix_ts();
        let mut changed = false;
        for (id, record) in &mut journal.operations {
            if id != &record.operation_id {
                return Err(invalid());
            }
            changed |= record.recover(recovered_at)?;
        }
        if changed {
            journal.persist(home, &path).map_err(|error| {
                OpsError::ServiceUnavailable(format!(
                    "Failed recovering Worker relaunch journal: {error}"
                ))
            })?;
        }
        Ok(journal)
    }

    fn persist(&self, home: &Path, path: &Path) -> io::Result<()> {
        let mut temp = tempfile::NamedTempFile::new_in(home)?;
        serde_json::to_writer_pretty(temp.as_file_mut(), self)?;
        temp.as_file().sync_all()?;
        temp.persist(path).map_err(|error| error.error)?;
        Ok(())
    }

    pub(super) fn find_by_request_id(&self, id: &str) -> Option<&WorkerRelaunchRecord> {
        self.operations
            .values()
            .find(|record| record.fields.get("request_id").and_then(Value::as_str) == Some(id))
    }

    pub(super) fn list(&self) -> Vec<WorkerRelaunchRecord> {
        let mut records: Vec<_> = self.operations.values().cloned().collect();
        records.sort_by(|a, b| b.created_at.total_cmp(&a.created_at));
        records
    }

    pub(super) fn get(&self, id: &str) -> Result<WorkerRelaunchRecord, OpsError> {
        self.operations
            .get(id)
            .cloned()
            .ok_or_else(|| OpsError::NotFound(format!("Operation not found: {id}")))
    }
}
