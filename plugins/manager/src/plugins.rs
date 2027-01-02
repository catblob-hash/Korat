use korat_plugin_host::source;
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

#[path = "../../../backend/src/plugins/brings.rs"]
mod brings;
#[path = "../../../backend/src/plugins/steps.rs"]
mod steps;
#[allow(dead_code)]
mod pictures {
    use serde_json::{Value, json};
    use std::sync::LazyLock;
    include!("pictures.rs");
}

include!("manifest.rs");

pub fn files(dir: &Path) -> Vec<PathBuf> {
    let mut files: Vec<_> = std::fs::read_dir(dir).into_iter().flatten().flatten()
        .map(|e| e.path()).filter(|p| p.extension().is_some_and(|e| e == "wasm") && p.is_file()).collect();
    files.sort();
    files
}

pub fn scan(dir: &Path) -> Found {
    let files = files(dir).into_iter().map(|p| (p.file_name().unwrap_or_default().to_string_lossy().into_owned(), read(&p))).collect();
    parse_files(files, false, true, Some(dir))
}

pub fn list(dir: &Path) -> Value {
    describe(Some(dir), &scan(dir), &crate::store::folder::all(dir))
}

pub fn check_in(dir: &Path, name: &str, bytes: Vec<u8>) -> Result<(), String> {
    parse_files(vec![(format!("{name}.wasm"), Ok(bytes))], false, true, Some(dir)).wrong.pop().map_or(Ok(()), |w| Err(w.1))
}
