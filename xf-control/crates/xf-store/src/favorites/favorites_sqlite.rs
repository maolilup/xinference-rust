use std::fs;
use std::path::{Path, PathBuf};

use rusqlite::{params, Connection};

/// Exact `v4.2.0` `SQLiteModelFavoritesStore` (`model_favorites_store.py`).
/// Persists per-account favorites in the `model_favorites` table of `auth.db` (owner 0 when unauthenticated).
pub struct FavoritesStore {
    db_path: PathBuf,
}

impl FavoritesStore {
    pub fn open(auth_db_path: &Path) -> anyhow::Result<Self> {
        if let Some(parent) = auth_db_path.parent() {
            fs::create_dir_all(parent)?;
        }
        let store = Self {
            db_path: auth_db_path.to_path_buf(),
        };
        let conn = store.connect()?;
        conn.execute_batch(
            "PRAGMA journal_mode=WAL;
             CREATE TABLE IF NOT EXISTS model_favorites (
                 owner INTEGER NOT NULL,
                 model_name TEXT NOT NULL,
                 PRIMARY KEY (owner, model_name)
             );",
        )?;
        Ok(store)
    }

    fn connect(&self) -> rusqlite::Result<Connection> {
        let conn = Connection::open(&self.db_path)?;
        conn.busy_timeout(std::time::Duration::from_secs(10))?;
        Ok(conn)
    }

    pub fn list(&self, owner: Option<i64>) -> anyhow::Result<Vec<String>> {
        let key = owner.unwrap_or(0);
        let conn = self.connect()?;
        let mut stmt = conn.prepare(
            "SELECT model_name FROM model_favorites WHERE owner = ?1 ORDER BY model_name",
        )?;
        let rows = stmt.query_map(params![key], |r| r.get(0))?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    pub fn add(&self, owner: Option<i64>, model_name: &str) -> anyhow::Result<()> {
        let key = owner.unwrap_or(0);
        let conn = self.connect()?;
        conn.execute(
            "INSERT INTO model_favorites (owner, model_name) VALUES (?1, ?2) ON CONFLICT (owner, model_name) DO NOTHING",
            params![key, model_name],
        )?;
        Ok(())
    }

    pub fn remove(&self, owner: Option<i64>, model_name: &str) -> anyhow::Result<()> {
        let key = owner.unwrap_or(0);
        let conn = self.connect()?;
        conn.execute(
            "DELETE FROM model_favorites WHERE owner = ?1 AND model_name = ?2",
            params![key, model_name],
        )?;
        Ok(())
    }
}
