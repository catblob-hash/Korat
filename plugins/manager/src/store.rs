use serde_json::Value;
use std::path::Path;
use std::sync::Mutex;

#[path = "../../../backend/src/store/catalogue.rs"]
mod catalogue;
#[path = "../../../backend/src/store/folder.rs"]
pub(crate) mod folder;
#[allow(dead_code)]
#[path = "../../../backend/src/store/get.rs"]
mod get;
#[allow(dead_code)]
#[path = "../../../backend/src/store/index.rs"]
mod index;

use catalogue::cached;
use index::describe_installation;
pub(crate) use index::check_activation;

fn runtime() -> Result<tokio::runtime::Runtime, String> {
    tokio::runtime::Builder::new_current_thread().build().map_err(|e| e.to_string())
}

/// Runs on the caller's worker thread.
pub fn index(dir: &Path, refresh: bool) -> Result<Value, String> {
    runtime()?.block_on(catalogue::listing(true, refresh, Some(dir)))
}

pub fn change(dir: &Path, action: &str, name: &str, version: Option<&str>, source: &str) -> Result<Value, String> {
    let bytes = match action {
        "install" | "update" => {
            let catalogue = runtime()?.block_on(catalogue::index_now(Some(dir)))?;
            let entry = catalogue.entry(name).ok_or_else(|| format!("the index has no plugin {name}"))?;
            let v = entry.select(crate::bare::API, version).ok_or_else(|| format!("{name} is unavailable or needs a model engine"))?;
            Some(catalogue.download(dir, name, v, entry.official, source, &mut |_| true).map_err(index::said)?)
        }
        _ => None,
    };
    // Serialize only disk mutations. Network I/O never holds the writer lock.
    static WRITE: Mutex<()> = Mutex::new(());
    let _write = WRITE.lock().unwrap_or_else(|e| e.into_inner());
    match (action, bytes) {
        ("enable", _) => folder::turn(dir, name, true)?,
        ("disable", _) => folder::turn(dir, name, false)?,
        ("remove", _) => folder::remove(dir, name, &crate::plugins::scan(dir).wrong)?,
        (_, Some(b)) => folder::put(dir, name, &b)?,
        _ => return Err(format!("unknown plugin operation {action}")),
    }
    Ok(crate::list(dir))
}
