//! An instance's plugins folder, as the manager works on it: a `.wasm` file each, those that are switched off in `disabled/`, and `<plugin>/` with what
//! a plugin has of its own, which stays whatever version of it there is and goes when it is removed.

use serde_json::{json, Value};
use std::path::{Path, PathBuf};

/// Where those switched off are. (No plugin is called so.)
pub const DISABLED: &str = "disabled";

/// A file of the folder, or of `disabled/`.
pub struct Lies {
    pub path: PathBuf,
    pub file: String,
    pub enabled: bool,
    /// What it says of itself and its hash, or why it is no plugin.
    pub read: Result<korat_plugin_host::Read, String>,
    pub bytes: u64,
}

impl Lies {
    pub fn name(&self) -> Option<&str> {
        self.read.as_ref().ok()?.says["name"].as_str().filter(|name| crate::plugins::is_name(name) && *name != DISABLED)
    }

    /// Syntax errors also matter for disabled files. A readable module can
    /// still be rejected by the node loader or duplicate another plugin.
    pub fn problem<'a>(&'a self, wrong: &'a [(String, String)]) -> Option<&'a str> {
        if let Err(why) = &self.read {
            return Some(why);
        }
        if self.name().is_none() {
            return Some("plugin.json: invalid plugin name");
        }
        if self.enabled {
            return wrong.iter().find(|(file, _)| *file == self.file).map(|(_, why)| why.as_str());
        }
        None
    }
}

/// What lies there, by the names of the files.
pub fn all(folder: &Path) -> Vec<Lies> {
    let mut out = Vec::new();
    for (dir, enabled) in [(folder.to_owned(), true), (folder.join(DISABLED), false)] {
        let mut files: Vec<PathBuf> = std::fs::read_dir(&dir).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|e| e == "wasm") && p.is_file()).collect();
        files.sort();
        for path in files {
            let read = crate::plugins::read(&path).map_err(|e| e.to_string());
            let (bytes, read) = (read.as_ref().map_or(0, |b| b.len() as u64), read.and_then(|b| korat_plugin_host::read(&b)));
            out.push(Lies { file: path.file_name().unwrap_or_default().to_string_lossy().into_owned(), path, enabled, read, bytes });
        }
    }
    out
}

/// Of a plugin's file as a front end shows it.
pub fn says(l: &Lies) -> Value {
    match &l.read {
        Ok(r) => {
            let mut o = json!({"name": r.says["name"], "file": l.file, "enabled": l.enabled, "module": r.id, "bytes": l.bytes, "sites": crate::plugins::outside(&r.says), "node_details": crate::plugins::node_details(&r.says)});
            for k in ["title", "version", "about", "author", "licence", "home"] {
                if let Some(text) = r.says[k].as_str() {
                    let english = r.says["words"]["en"][text].as_str().filter(|s| !s.trim().is_empty());
                    o[k] = json!(if matches!(k, "title" | "about") { english.unwrap_or(text) } else { text });
                }
            }
            super::describe_installation(&mut o);
            o
        }
        Err(e) => json!({"file": l.file, "enabled": l.enabled, "wrong": e}),
    }
}

fn error(p: &Path, e: std::io::Error) -> String {
    format!("{}: {e}", p.display())
}

/// Puts a plugin's file there, under its own name, in the place of any other version of it. One that was switched off stays so.
pub fn put(folder: &Path, name: &str, bytes: &[u8]) -> Result<(), String> {
    let old: Vec<Lies> = all(folder).into_iter().filter(|l| l.name() == Some(name)).collect();
    let off = !old.is_empty() && old.iter().all(|l| !l.enabled);
    let dir = if off { folder.join(DISABLED) } else { folder.to_owned() };
    std::fs::create_dir_all(&dir).map_err(|e| error(&dir, e))?;
    let (to, part) = (dir.join(format!("{name}.wasm")), dir.join(format!(".{name}.part")));
    // (a file of that name that is another plugin's, or none, is somebody's)
    if to.exists() && !old.iter().any(|l| l.path == to) {
        return Err(format!("{} is another file", to.display()));
    }
    std::fs::write(&part, bytes).and_then(|()| std::fs::rename(&part, &to)).map_err(|e| {
        let _ = std::fs::remove_file(&part);
        error(&to, e)
    })?;
    for l in old.iter().filter(|l| l.path != to) {
        std::fs::remove_file(&l.path).map_err(|e| error(&l.path, e))?;
    }
    Ok(())
}

/// Switches a plugin on or off.
pub fn turn(folder: &Path, name: &str, on: bool) -> Result<(), String> {
    let found: Vec<Lies> = all(folder).into_iter().filter(|l| l.name() == Some(name)).collect();
    if found.is_empty() {
        return Err(format!("there is no plugin {name}"));
    }
    if found.iter().any(|l| l.enabled == on) {
        return Ok(());
    }
    let (l, dir) = (&found[0], if on { folder.to_owned() } else { folder.join(DISABLED) });
    let to = dir.join(&l.file);
    if on {
        let bytes = crate::plugins::read(&l.path).map_err(|e| error(&l.path, e))?;
        let module = korat_plugin_host::read(&bytes)?;
        if module.says["name"] != name {
            return Err(format!("the file no longer contains {name}"));
        }
        crate::plugins::check_in(folder, name, bytes)?;
    }
    if to.exists() {
        return Err(format!("{} is there already", to.display()));
    }
    std::fs::create_dir_all(&dir).and_then(|()| std::fs::rename(&l.path, &to)).map_err(|e| error(&to, e))
}

/// Removes a plugin, with its own folder; or a file that is none, by its name.
pub fn remove(folder: &Path, name: &str, wrong: &[(String, String)]) -> Result<(), String> {
    let plugin = crate::plugins::is_name(name);
    let found: Vec<Lies> = all(folder).into_iter().filter(|l| if plugin { l.name() == Some(name) } else { l.file == name && l.problem(wrong).is_some() }).collect();
    if found.is_empty() {
        return Err(format!("there is no plugin {name}"));
    }
    for l in &found {
        std::fs::remove_file(&l.path).map_err(|e| error(&l.path, e))?;
    }
    let own = folder.join(name);
    if plugin && own.is_dir() {
        std::fs::remove_dir_all(&own).map_err(|e| error(&own, e))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plugins::tests::wasm;

    #[test]
    fn a_folder_has_one_version_of_a_plugin() {
        let d = std::env::temp_dir().join(format!("korat-plugins-folder-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        let of = |v: &str| wasm(&json!({"name": "film", "version": v, "nodes": [{"key":"grain","title":"Grain","out":[{"key":"t","type":"text"}]}]}));
        let there = || all(&d).iter().map(|l| (l.file.clone(), l.enabled, l.read.as_ref().map_or("?".into(), |r| r.says["version"].as_str().unwrap_or("").to_owned()))).collect::<Vec<_>>();
        let is = |f: &str, on: bool, v: &str| (f.to_owned(), on, v.to_owned());
        // (put there by hand, under a name of its own)
        std::fs::create_dir_all(d.join("film")).unwrap();
        std::fs::write(d.join("film/kept"), b"mine").unwrap();
        std::fs::write(d.join("my_film.wasm"), of("0.9.0")).unwrap();
        std::fs::write(d.join("broken.wasm"), b"MZ").unwrap();
        put(&d, "film", &of("1.0.0")).unwrap();
        assert_eq!(there(), [is("broken.wasm", true, "?"), is("film.wasm", true, "1.0.0")]);
        turn(&d, "film", false).unwrap();
        turn(&d, "film", false).unwrap();
        assert_eq!(there(), [is("broken.wasm", true, "?"), is("film.wasm", false, "1.0.0")]);
        // (switched off, and still so when it is another version)
        put(&d, "film", &of("1.1.0")).unwrap();
        assert_eq!(there()[1], is("film.wasm", false, "1.1.0"));
        turn(&d, "film", true).unwrap();
        assert_eq!(there()[1], is("film.wasm", true, "1.1.0"));
        assert_eq!(std::fs::read(d.join("film/kept")).unwrap(), b"mine");
        // (a file that is no plugin is not written over, and goes by its name)
        assert!(put(&d, "broken", &wasm(&json!({"name": "broken"}))).is_err());
        for no in ["film.wasm", "../film", "..", "film/kept", "", "other"] {
            assert!(remove(&d, no, &[]).is_err() && turn(&d, no, true).is_err(), "{no}");
        }
        remove(&d, "broken.wasm", &[]).unwrap();
        std::fs::copy(d.join("film.wasm"), d.join("duplicate.wasm")).unwrap();
        remove(&d, "duplicate.wasm", &[("duplicate.wasm".into(), "duplicate plugin".into())]).unwrap();
        assert!(d.join("film.wasm").exists() && d.join("film/kept").exists());
        remove(&d, "film", &[]).unwrap();
        assert!(there().is_empty() && !d.join("film").exists());
        let _ = std::fs::remove_dir_all(&d);
    }
}
