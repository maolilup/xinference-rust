use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;
use std::time::{Duration, Instant, SystemTime};

use crate::auth::api_key_crypto::generate_hex_token;

const STALE_SECRET_GRACE: Duration = Duration::from_secs(10);
const SECRET_WAIT_DEADLINE: Duration = Duration::from_secs(30);
const SECRET_RANDOM_BYTES: usize = 32;

/// Mirrors `v4.2.0` `xinference/constants.py::_get_or_create_persisted_secret`.
pub fn load_or_create_persisted_secret(
    env_name: &str,
    secret_path: &Path,
) -> anyhow::Result<String> {
    if let Ok(val) = std::env::var(env_name) {
        if !val.is_empty() {
            return Ok(val);
        }
    }
    if let Some(parent) = secret_path.parent() {
        fs::create_dir_all(parent)?;
    }
    let deadline = Instant::now() + SECRET_WAIT_DEADLINE;
    while Instant::now() < deadline {
        if let Ok(meta) = fs::metadata(secret_path) {
            if meta.len() > 0 {
                if let Ok(content) = fs::read_to_string(secret_path) {
                    let trimmed = content.trim();
                    if !trimmed.is_empty() {
                        return Ok(trimmed.to_string());
                    }
                }
            } else if let Ok(modified) = meta.modified() {
                if let Ok(elapsed) = SystemTime::now().duration_since(modified) {
                    if elapsed > STALE_SECRET_GRACE {
                        let _ = fs::remove_file(secret_path);
                        continue;
                    }
                }
            }
            std::thread::sleep(Duration::from_millis(100));
            continue;
        }

        let generated = generate_hex_token(SECRET_RANDOM_BYTES);
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(secret_path)
        {
            Ok(mut file) => {
                file.write_all(generated.as_bytes())?;
                file.sync_all()?;
                return Ok(generated);
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e.into()),
        }
    }
    anyhow::bail!(
        "Failed to read or create secret file: {}",
        secret_path.display()
    )
}
