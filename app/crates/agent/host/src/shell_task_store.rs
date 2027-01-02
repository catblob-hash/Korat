//! Versioned, exclusively owned shell-task tombstones. This store never starts a process.

use std::{
    fs::{File, OpenOptions},
    path::Path,
    sync::Mutex,
};

use rusqlite::Connection;
use serde::{Deserialize, Serialize};

use crate::shell_tasks::ShellTaskSnapshot;

pub(crate) const DATABASE_FILE_NAME: &str = "shell-tasks.v1.sqlite3";
const STORE_VERSION: i32 = 1;
/// The `shell_task_meta` row holding the highest id ever minted.
const MINTED_KEY: &str = "minted";

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct ShellTaskRecord {
    pub snapshot: ShellTaskSnapshot,
    pub output: String,
    pub dropped_head_bytes: u64,
    pub sequence: u64,
}

pub(crate) struct ShellTaskStore {
    connection: Mutex<Connection>,
    // An OS lock, not a PID heuristic: it is released by process death and
    // prevents a second live host from falsely recovering the first one's tasks.
    _authority: File,
}

impl ShellTaskStore {
    pub(crate) fn open(directory: &Path) -> Result<Self, String> {
        std::fs::create_dir_all(directory)
            .map_err(|error| format!("Could not create the shell history directory: {error}"))?;
        let authority = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(directory.join("shell-tasks.v1.lock"))
            .map_err(|error| format!("Could not open the shell history lock: {error}"))?;
        crate::document_store::try_lock_authority(&authority)
            .map_err(|error| format!("Another host still holds the shell history; refusing to recover live tasks: {error}"))?;
        let mut connection = Connection::open(directory.join(DATABASE_FILE_NAME))
            .map_err(|error| format!("Could not open the shell history: {error}"))?;
        connection
            .busy_timeout(std::time::Duration::from_secs(5))
            .map_err(|error| error.to_string())?;
        connection
            .pragma_update(None, "journal_mode", "WAL")
            .map_err(|error| error.to_string())?;
        connection
            .pragma_update(None, "synchronous", "FULL")
            .map_err(|error| error.to_string())?;
        let version: i32 = connection
            .pragma_query_value(None, "user_version", |row| row.get(0))
            .map_err(|error| format!("Could not read the shell history's version: {error}"))?;
        if version == 0 {
            let tx = connection
                .transaction()
                .map_err(|error| error.to_string())?;
            tx.execute_batch(
                "CREATE TABLE shell_task (id TEXT PRIMARY KEY, data TEXT NOT NULL) STRICT;",
            )
            .map_err(|error| format!("Could not create the shell history: {error}"))?;
            tx.pragma_update(None, "user_version", STORE_VERSION)
                .map_err(|error| error.to_string())?;
            tx.commit().map_err(|error| error.to_string())?;
        } else if version != STORE_VERSION {
            return Err(format!("Unsupported shell history version {version}; the history was not cleared"));
        }
        // Additive and ignorable in both directions, so the store version does not move: an older
        // build reads and rewrites `shell_task` without touching this table, and a newer build
        // finds an absent mark and recovers the counter from the rows.
        connection
            .execute_batch(
                "CREATE TABLE IF NOT EXISTS shell_task_meta (key TEXT PRIMARY KEY, value INTEGER NOT NULL) STRICT;",
            )
            .map_err(|error| format!("Could not create the shell history's counter table: {error}"))?;
        Ok(Self {
            connection: Mutex::new(connection),
            _authority: authority,
        })
    }

    /// The highest id ever minted, or 0 when this store predates the mark.
    pub(crate) fn minted_high_water(&self) -> Result<u64, String> {
        let connection = self
            .connection
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        connection
            .query_row(
                "SELECT value FROM shell_task_meta WHERE key = ?1",
                [MINTED_KEY],
                |row| row.get::<_, i64>(0),
            )
            .map(|value| value.max(0) as u64)
            .or_else(|error| match error {
                rusqlite::Error::QueryReturnedNoRows => Ok(0),
                error => Err(format!("Could not read the shell history's counter: {error}")),
            })
    }

    pub(crate) fn load(&self) -> Result<Vec<ShellTaskRecord>, String> {
        let connection = self
            .connection
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let mut statement = connection
            .prepare("SELECT id, data FROM shell_task")
            .map_err(|error| format!("Could not query the shell history: {error}"))?;
        let rows = statement
            .query_map([], |row| {
                Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
            })
            .map_err(|error| error.to_string())?;
        let mut records = Vec::new();
        for row in rows {
            let (id, data) = row.map_err(|error| error.to_string())?;
            let record: ShellTaskRecord = serde_json::from_str(&data)
                .map_err(|error| format!("Shell history record {id} is damaged and was not dropped: {error}"))?;
            if id != record.snapshot.shell_task_id
                || record.snapshot.conversation_id.is_empty()
                || record.output.len() > 256 * 1024
                || record.snapshot.command.len() > 4096
            {
                return Err(format!("The identity or size of shell history record {id} is invalid; it was not dropped"));
            }
            records.push(record);
        }
        records.sort_by_key(|record| record.sequence);
        Ok(records)
    }

    /// A single transaction covers additions, terminal outcomes, forks, and
    /// removals, so retention/deletion cannot resurrect an independently saved row.
    ///
    /// `minted` travels with them because it is the one number that must outlive every row: it
    /// only ever rises, so a concurrent older writer cannot lower it.
    pub(crate) fn replace(&self, records: &[ShellTaskRecord], minted: u64) -> Result<(), String> {
        let mut connection = self
            .connection
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let tx = connection
            .transaction()
            .map_err(|error| error.to_string())?;
        tx.execute("DELETE FROM shell_task", [])
            .map_err(|error| error.to_string())?;
        for record in records {
            let data = serde_json::to_string(record).map_err(|error| error.to_string())?;
            tx.execute(
                "INSERT INTO shell_task (id, data) VALUES (?1, ?2)",
                rusqlite::params![record.snapshot.shell_task_id, data],
            )
            .map_err(|error| format!("Could not write the shell history: {error}"))?;
        }
        tx.execute(
            "INSERT INTO shell_task_meta (key, value) VALUES (?1, ?2)
             ON CONFLICT(key) DO UPDATE SET value = MAX(value, excluded.value)",
            rusqlite::params![MINTED_KEY, minted.min(i64::MAX as u64) as i64],
        )
        .map_err(|error| format!("Could not write the shell history's counter: {error}"))?;
        tx.commit()
            .map_err(|error| format!("Could not commit the shell history: {error}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_live_store_blocks_another_host_and_releases_authority_on_drop() {
        let directory = tempfile::tempdir().unwrap();
        let first = ShellTaskStore::open(directory.path()).unwrap();
        assert!(ShellTaskStore::open(directory.path())
            .err()
            .unwrap()
            .contains("still holds"));
        drop(first);
        ShellTaskStore::open(directory.path()).unwrap();
    }

    #[test]
    fn malformed_history_is_reported_and_preserved() {
        let directory = tempfile::tempdir().unwrap();
        let store = ShellTaskStore::open(directory.path()).unwrap();
        let connection = Connection::open(directory.path().join(DATABASE_FILE_NAME)).unwrap();
        connection
            .execute("INSERT INTO shell_task VALUES ('broken', '{')", [])
            .unwrap();
        assert!(store.load().unwrap_err().contains("is damaged"));
        let count: i64 = connection
            .query_row("SELECT COUNT(*) FROM shell_task", [], |row| row.get(0))
            .unwrap();
        assert_eq!(count, 1);
    }
}
