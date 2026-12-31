use std::fs::{self, File, TryLockError};
use std::io;
use std::path::Path;
use std::thread;
use std::time::{Duration, Instant};

use serde_json::Value;
use tempfile::{Builder, TempPath};

use crate::catalog_validation::{record_name, validate_catalog_records};
use crate::model_type::ModelType;
use crate::registry_facade::RegistryError;

pub use crate::catalog_validation::validate_catalog_model_name;

const CATALOG_LOCK_TIMEOUT: Duration = Duration::from_secs(30);
const CATALOG_LOCK_POLL_INTERVAL: Duration = Duration::from_millis(50);
#[cfg(windows)]
const CATALOG_REPLACE_RETRY_INTERVAL: Duration = Duration::from_millis(50);
#[cfg(windows)]
const CATALOG_REPLACE_MAX_RETRIES: u8 = 4;
#[cfg(windows)]
const ERROR_SHARING_VIOLATION: i32 = 32;

pub fn resolve_catalog_download_url(override_url: Option<&str>) -> Option<String> {
    override_url
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from)
        .or_else(|| {
            std::env::var("XINFERENCE_MODEL_CATALOG_URL")
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
        })
}

pub async fn fetch_remote_catalog(
    base_url: &str,
    mt: ModelType,
    model_name: Option<&str>,
) -> Result<Value, RegistryError> {
    let type_lower = mt.dir_name();
    let mut pairs: Vec<(&str, &str)> = vec![("model_type", type_lower)];
    if let Some(name) = model_name {
        validate_catalog_model_name(name)?;
        pairs.push(("model_name", name));
        pairs.push(("include_readme", "true"));
    }
    let parsed_url = reqwest::Url::parse_with_params(base_url, &pairs).map_err(|e| {
        RegistryError::UpstreamFetch(format!("Invalid catalog URL `{base_url}`: {e}"))
    })?;

    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(30))
        .build()
        .map_err(|e| RegistryError::UpstreamFetch(format!("Failed to build HTTP client: {e}")))?;

    let resp = client.get(parsed_url).send().await.map_err(|e| {
        RegistryError::UpstreamFetch(format!("Failed to update model catalog: {e}"))
    })?;
    if !resp.status().is_success() {
        return Err(RegistryError::UpstreamFetch(format!(
            "Model catalog server returned HTTP {}",
            resp.status()
        )));
    }
    resp.json::<Value>()
        .await
        .map_err(|e| RegistryError::UpstreamFetch(format!("Invalid catalog JSON response: {e}")))
}

/// Keep the upstream FileLock path stable and hold its OS lock through publication.
pub(crate) fn lock_downloaded_catalog(target_path: &Path) -> Result<File, RegistryError> {
    fs::create_dir_all(catalog_parent(target_path))?;
    let mut lock_path = target_path.as_os_str().to_os_string();
    lock_path.push(".lock");
    let file = File::options()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(lock_path)?;
    let deadline = Instant::now() + CATALOG_LOCK_TIMEOUT;
    loop {
        // Rust uses LockFileEx on Windows and flock on Unix, like upstream filelock.
        match file.try_lock() {
            Ok(()) => return Ok(file),
            Err(TryLockError::WouldBlock) => {
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    return Err(RegistryError::UpstreamFetch(
                        "Timed out waiting for the model catalog lock".into(),
                    ));
                }
                thread::sleep(remaining.min(CATALOG_LOCK_POLL_INTERVAL));
            }
            Err(TryLockError::Error(error)) => return Err(error.into()),
        }
    }
}

/// Build and validate the candidate with the category lock already held.
pub(crate) fn prepare_downloaded_catalog(
    target_path: &Path,
    model_type: ModelType,
    data: Value,
    model_name: Option<&str>,
) -> Result<Vec<Value>, RegistryError> {
    let records = match data {
        Value::Array(records) => records,
        record @ Value::Object(_) if model_name.is_some() => vec![record],
        _ => {
            return Err(RegistryError::UpstreamFetch(
                "Invalid model catalog response shape".into(),
            ));
        }
    };
    let candidate = if let Some(target_name) = model_name {
        if records.is_empty()
            || records
                .iter()
                .any(|row| record_name(row) != Some(target_name))
        {
            return Err(RegistryError::UpstreamFetch(
                "Invalid single-model catalog response".into(),
            ));
        }
        let existing: Vec<Value> = match fs::read_to_string(target_path) {
            Ok(text) => serde_json::from_str(&text)
                .map_err(|_| RegistryError::UpstreamFetch("Invalid stored model catalog".into()))?,
            Err(error) if error.kind() == io::ErrorKind::NotFound => Vec::new(),
            Err(error) => return Err(error.into()),
        };
        if existing.iter().any(|row| record_name(row).is_none()) {
            return Err(RegistryError::UpstreamFetch(
                "Invalid stored model catalog".into(),
            ));
        }
        merge_records(existing, records, target_name)
    } else {
        records
    };
    validate_catalog_records(model_type, &candidate)?;
    Ok(candidate)
}

pub(crate) fn stage_downloaded_catalog(
    target_path: &Path,
    records: &impl serde::Serialize,
) -> Result<TempPath, RegistryError> {
    let mut builder = Builder::new();
    builder.prefix(".catalog-").suffix(".json");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        builder.permissions(fs::Permissions::from_mode(0o666));
    }
    let mut temporary = builder.tempfile_in(catalog_parent(target_path))?;
    serde_json::to_writer_pretty(temporary.as_file_mut(), records)?;
    match fs::metadata(target_path) {
        Ok(metadata) => temporary
            .as_file()
            .set_permissions(metadata.permissions())?,
        Err(error) if error.kind() == io::ErrorKind::NotFound => {}
        Err(error) => return Err(error.into()),
    }
    temporary.as_file().sync_all()?;
    Ok(temporary.into_temp_path())
}

pub(crate) fn replace_downloaded_catalog(
    temporary: TempPath,
    target_path: &Path,
) -> Result<(), RegistryError> {
    #[cfg(windows)]
    let temporary = {
        let mut temporary = temporary;
        // Readers that deny delete sharing can briefly prevent replacement on Windows.
        for _ in 0..CATALOG_REPLACE_MAX_RETRIES {
            match temporary.persist(target_path) {
                Ok(()) => return Ok(()),
                Err(error)
                    if error.error.kind() == io::ErrorKind::PermissionDenied
                        || error.error.raw_os_error() == Some(ERROR_SHARING_VIOLATION) =>
                {
                    temporary = error.path;
                    thread::sleep(CATALOG_REPLACE_RETRY_INTERVAL);
                }
                Err(error) => return Err(error.error.into()),
            }
        }
        temporary
    };
    temporary
        .persist(target_path)
        .map_err(|error| error.error.into())
}

fn catalog_parent(target_path: &Path) -> &Path {
    target_path
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
}

pub(crate) fn merge_records(
    existing: Vec<Value>,
    records: Vec<Value>,
    target_name: &str,
) -> Vec<Value> {
    let mut replacements = records.into_iter();
    let mut merged = Vec::new();
    for record in existing {
        if record_name(&record) == Some(target_name) {
            merged.extend(replacements.by_ref());
        } else {
            merged.push(record);
        }
    }
    merged.extend(replacements);
    merged
}
