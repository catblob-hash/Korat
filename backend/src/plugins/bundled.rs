//! A service package can include official plugins for offline installation.
//! They are ordinary instance plugins after the first import, including for
//! updates, disabling and removal. Only the catalogue built into this executable
//! can authorize this import.

use anyhow::{bail, ensure, Context, Result};
use serde_json::Value;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::Path;

pub(super) fn install(folder: &Path) -> Result<()> {
    let executable = std::env::current_exe()?;
    let bundled = executable.parent().context("service directory")?.join("official");
    if bundled.try_exists()? {
        import(folder, &bundled, include_str!("../../../plugins/catalog.json"))?;
    }
    Ok(())
}

fn import(folder: &Path, bundled: &Path, catalogue: &str) -> Result<()> {
    let initialized = folder.join(".initialized");
    if initialized.try_exists()? {
        return Ok(());
    }
    fs::create_dir_all(folder)?;
    // Simultaneous first starts (including CLI operations) share a single import.
    let lock = OpenOptions::new().create(true).truncate(false).read(true).write(true).open(folder.join(".official.lock"))?;
    lock.lock()?;
    if initialized.try_exists()? {
        return Ok(());
    }
    let index: Value = serde_json::from_str(catalogue)?;
    ensure!(index["schema"] == 2, "invalid packaged catalogue");
    let existing = crate::store::folder::all(folder);
    let mut ready = Vec::new();
    for entry in index["plugins"].as_array().context("missing packaged catalogue")?.iter().filter(|e| e["official"] == true) {
        let name = entry["name"].as_str().filter(|n| super::is_name(n)).context("invalid official plugin name")?;
        let file = format!("{name}.wasm");
        // Also respect renamed modules, disabled versions and unreadable files.
        if existing.iter().any(|p| p.name() == Some(name) || p.file == file) {
            continue;
        }
        let from = bundled.join(&file);
        let bytes = super::read(&from).with_context(|| from.display().to_string())?;
        let read = korat_plugin_host::read(&bytes).map_err(anyhow::Error::msg)?;
        let version = read.says["version"].as_str().context("missing packaged plugin version")?;
        let pinned = entry["versions"].as_array().into_iter().flatten().any(|v|
            v["version"] == version && v["channel"] != "withdrawn" &&
            v["bytes"] == bytes.len() as u64 && v["sha256"] == read.id);
        let blocked = entry["blocked"].as_array().is_some_and(|l| l.iter().any(|v| v == version));
        if read.says["name"] != name || !pinned || blocked {
            bail!("official/{file} does not match the packaged catalogue");
        }
        ready.push((folder.join(file), bytes));
    }
    // Validate the whole bundle before exposing any file. Link a complete,
    // private copy so a concurrently installed file cannot be overwritten.
    for (to, bytes) in ready {
        let temp = folder.join(format!(".{}.part", uuid::Uuid::new_v4()));
        let mut part = File::create_new(&temp)?;
        let result = part.write_all(&bytes).and_then(|()| part.sync_all()).and_then(|()| fs::hard_link(&temp, &to));
        drop(part);
        let _ = fs::remove_file(&temp);
        result.with_context(|| to.display().to_string())?;
    }
    File::create_new(initialized)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plugins::tests::wasm;
    use crate::store::folder;
    use serde_json::json;

    #[test]
    fn offline_import_checks_all_files_and_respects_the_instance() {
        let root = std::env::temp_dir().join(format!("korat-bundle-{}", uuid::Uuid::new_v4()));
        let bundle = root.join("official");
        let dest = root.join("instance");
        fs::create_dir_all(&bundle).unwrap();
        let make = |name, version| wasm(&json!({"name": name, "version": version, "nodes": []}));
        let entries: Vec<_> = ["film", "music", "mine", "other"].into_iter().map(|name| {
            let bytes = make(name, "1.0.0");
            fs::write(bundle.join(format!("{name}.wasm")), &bytes).unwrap();
            json!({"name": name, "official": name != "other", "versions": [{"version": "1.0.0",
                "bytes": bytes.len(), "sha256": korat_plugin_host::id_of(&bytes)}]})
        }).collect();
        let index = json!({"schema": 2, "plugins": entries}).to_string();
        let run = || import(&dest, &bundle, &index);
        fs::write(bundle.join("music.wasm"), make("music", "1.0.1")).unwrap();
        assert!(run().is_err());
        assert!(folder::all(&dest).is_empty());
        fs::write(bundle.join("music.wasm"), make("music", "1.0.0")).unwrap();
        folder::put(&dest, "mine", &make("mine", "2.0.0")).unwrap();
        fs::rename(dest.join("mine.wasm"), dest.join("renamed.wasm")).unwrap();
        folder::put(&dest, "music", &make("music", "0.9.0")).unwrap();
        folder::turn(&dest, "music", false).unwrap();
        std::thread::scope(|s| {
            let a = s.spawn(run);
            run().unwrap();
            a.join().unwrap().unwrap();
        });
        assert_eq!(folder::all(&dest).len(), 3);
        assert_eq!(fs::read(dest.join("film.wasm")).unwrap(), make("film", "1.0.0"));
        assert_eq!(fs::read(dest.join("renamed.wasm")).unwrap(), make("mine", "2.0.0"));
        assert_eq!(fs::read(dest.join("disabled/music.wasm")).unwrap(), make("music", "0.9.0"));
        folder::remove(&dest, "film", &[]).unwrap();
        run().unwrap();
        assert!(!dest.join("film.wasm").exists());
        fs::remove_dir_all(root).unwrap();
    }
}
