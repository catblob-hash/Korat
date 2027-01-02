//! The client carries its own local and API nodes. Remote libraries are cached by id
//! so workflows can be restored before their server responds.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use serde_json::Value;

use crate::app::App;
use crate::graph::{self, library};
use crate::net::Endpoint;

/// How many versions are kept.
const KEPT: usize = 8;

fn folder(data_dir: &Path) -> PathBuf {
    data_dir.join("nodes")
}

/// An id as a file's name (it comes from a backend).
fn is_id(id: &str) -> bool {
    (8..=64).contains(&id.len()) && id.bytes().all(|b| b.is_ascii_hexdigit())
}

type Library = &'static library::Library;

/// Those read, by their ids: each once.
static READ: Mutex<Option<HashMap<String, Library>>> = Mutex::new(None);

fn read(text: &[u8]) -> Result<Library, String> {
    let v: Value = serde_json::from_slice(text).map_err(|e| format!("not a node library: {e}"))?;
    let l = library::read(&v)?;
    READ.lock().unwrap_or_else(|p| p.into_inner()).get_or_insert_default().insert(l.id.clone(), l);
    Ok(l)
}

/// A library that was kept.
pub fn kept(data_dir: &Path, id: &str) -> Option<Library> {
    if !is_id(id) {
        return None;
    }
    let known = READ.lock().unwrap_or_else(|p| p.into_inner()).as_ref().and_then(|r| r.get(id).copied());
    known.or_else(|| read(&std::fs::read(folder(data_dir).join(format!("{id}.json"))).ok()?).ok().filter(|l| l.id == id))
}

/// Keeps a library a backend gave, and lets go of the oldest.
fn keep(data_dir: &Path, text: &[u8]) -> Result<Library, String> {
    let l = read(text)?;
    let dir = folder(data_dir);
    if is_id(&l.id) && std::fs::create_dir_all(&dir).is_ok() {
        let part = dir.join(format!("{}.part", l.id));
        if std::fs::write(&part, text).is_ok() {
            let _ = std::fs::rename(&part, dir.join(format!("{}.json", l.id)));
        }
        let mut all: Vec<_> = std::fs::read_dir(&dir).into_iter().flatten().flatten().filter_map(|e| Some((e.metadata().ok()?.modified().ok()?, e.path()))).filter(|(_, p)| p.extension().is_some_and(|e| e == "json")).collect();
        all.sort_by(|a, b| b.0.cmp(&a.0));
        for (_, p) in all.into_iter().skip(KEPT) {
            let _ = std::fs::remove_file(p);
        }
    }
    Ok(l)
}

/// The library of a backend that says (`/studio/info`) it has `id`: one kept, or asked for. Off the UI thread.
pub fn of_backend(data_dir: &Path, ep: &Endpoint, id: &str) -> Result<Library, String> {
    match kept(data_dir, id) {
        Some(l) => Ok(l),
        None => keep(data_dir, &ep.get_raw("/studio/nodes")?),
    }
}

/// Puts a library in use, with the open tabs' nodes as it has them.
pub fn put(app: &mut App, l: Library) {
    if !std::ptr::eq(library::active(), l) {
        graph::renewed(app, l);
        for (file, why) in &l.wrong {
            crate::ui::el::toast_error(format!("插件 {file} 用不了：{why}"));
        }
    }
    let open = app.open;
    if let Some(i) = open.and_then(|id| app.instance_mut(id)) {
        i.nodes.clone_from(&l.id);
    }
    graph::start_fresh(app);
    app.saved.nodes.clone_from(&l.id);
    app.save();
}

/// Before an instance's tabs are read: its own library, as it last was. One never connected, or whose library is not kept any more, has none:
/// its tabs wait for the backend's.
pub fn before_opening(app: &mut App, id: u64) {
    if !app.demo && !app.engine_of(id) {
        let l = Local::of(app, id).library();
        library::activate(l);
        if let Some(i) = app.instance_mut(id) {
            i.nodes.clone_from(&l.id);
        }
        return;
    }
    let of = app.instance(id).map(|i| i.nodes.clone()).unwrap_or_default();
    match kept(&app.data_dir, &of) {
        Some(l) => library::activate(l),
        None => {
            if let Some(i) = app.instance_mut(id) {
                i.nodes.clear();
            }
        }
    }
}

/// A compiled resource. No executable, HTTP server or configuration in the backend home.
const LOCAL: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/local-nodes.json"));

#[derive(Clone, Default, PartialEq)]
pub struct Local {
    pub dir: PathBuf,
    pub plugins_off: bool,
    api_off: bool,
    metadata_off: bool,
}

impl Local {
    pub fn of(app: &App, id: u64) -> Self {
        let args = app.instance(id).map(|i| crate::conn::words(&i.conn.args)).unwrap_or_default();
        let has = |flag| args.iter().any(|a| a == flag);
        Self {
            dir: crate::plugins::folder(app, id),
            plugins_off: has("--disable-plugins"),
            api_off: has("--disable-api-nodes"),
            metadata_off: has("--disable-metadata"),
        }
    }

    pub fn library(&self) -> Library {
        let mut v: Value = serde_json::from_slice(LOCAL).expect("embedded nodes");
        if self.api_off { v["api"] = Value::Null; }
        #[cfg(not(target_family = "wasm"))]
        if !self.plugins_off && !self.dir.as_os_str().is_empty() {
            korat_plugin_manager::extend(&self.dir, &mut v);
        }
        let id = format!("{:016x}", crate::imgops::fnv64(v.to_string().as_bytes()));
        let mut libs = READ.lock().unwrap_or_else(|p| p.into_inner());
        *libs.get_or_insert_default().entry(id.clone()).or_insert_with(|| {
            v["id"] = id.into();
            library::read(&v).expect("embedded library")
        })
    }
}

pub fn start(app: &mut App) {
    if let Some(l) = kept(&app.data_dir, &app.saved.nodes) {
        library::activate(l);
    } else if !cfg!(target_family = "wasm") {
        library::activate(Local::default().library());
    }
}

#[cfg(not(target_family = "wasm"))]
pub fn models(s: &crate::conn::ConnSettings) -> Value {
    let models = crate::local::home(s).join("models/plugin_models");
    let files: Vec<_> = korat_plugin_host::files_in(&models).into_iter()
        .map(|f| serde_json::json!({"name": f.name, "bytes": f.size})).collect();
    serde_json::json!({"plugin_models": files})
}

pub fn here(app: &mut App) {
    let Some(i) = app.current() else { return };
    let local = Local::of(app, i.id);
    // before_opening already read the files. Reconnect also picks up manual changes.
    let l = if app.conn.link == crate::conn::Link::Idle && i.nodes == library::active().id {
        library::active()
    } else {
        local.library()
    };
    #[cfg(not(target_family = "wasm"))]
    let models = models(&i.conn);
    #[cfg(target_family = "wasm")]
    let models = serde_json::json!({});
    app.conn.info = serde_json::json!({"name": i.conn.name, "engine": false, "nodes": l.id, "metadata": !local.metadata_off, "families": {}, "models": {}, "store": !local.plugins_off});
    app.conn.models = models.into();
    app.conn.link = crate::conn::Link::Online;
    put(app, l);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("korat-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    fn library_of(id: &str) -> Vec<u8> {
        serde_json::to_vec(&serde_json::json!({"protocol": 1, "id": id, "categories": ["图像"], "nodes": [{"key": "one", "title": "一", "category": "图像", "in": [{"key": "image", "type": "image"}], "out": [{"key": "image", "type": "image"}], "run": {"backend": "one"}}]})).unwrap()
    }

    #[test]
    fn a_library_is_fetched_once_and_the_last_few_are_kept() {
        let d = dir("nodes");
        for i in 0..KEPT + 3 {
            keep(&d, &library_of(&format!("{i:016x}"))).unwrap();
        }
        assert_eq!(std::fs::read_dir(folder(&d)).unwrap().count(), KEPT);
        let id = format!("{:016x}", KEPT + 2);
        // (no request: nothing answers there)
        let nowhere = Endpoint { base: "http://127.0.0.1:9".into(), key: String::new() };
        assert_eq!(of_backend(&d, &nowhere, &id).unwrap().id, id);
        assert!(of_backend(&d, &nowhere, "00000000000000ff").is_err());
        // (what a backend calls its library is no path)
        assert!(kept(&d, "../../settings").is_none() && kept(&d, "").is_none());
        let old = serde_json::json!({"protocol": 2, "id": id, "nodes": []}).to_string();
        assert!(keep(&d, old.as_bytes()).err().unwrap().contains("更新 app"));
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A workflow is read with its own instance's library or not at all: with another one its nodes would not be there, and the file would
    /// lose them.
    #[test]
    fn a_tab_waits_for_its_own_library() {
        let d = dir("waits");
        let mut app = App::new(d.clone(), Arc::new(|| {}));
        graph::WAITS.set(true);
        let id = crate::instances::add(&mut app, "a".into(), crate::conn::ConnSettings::default());
        let tab = app.instance(id).unwrap().tabs[0].id;
        let path = graph::tab_path(&d, id, tab);
        let _ = std::fs::create_dir_all(path.parent().unwrap());
        // (as an earlier version wrote it: a wire's ends are numbers)
        let file = serde_json::json!({"version": 11, "nodes": [{"id": 1, "op": "load-te"}, {"id": 2, "op": "encode-qwen", "ins": ["te"], "params": {"prompt": "猫"}}], "wires": [{"from": 1, "out": 0, "to": 2, "port": 0}]}).to_string();
        std::fs::write(&path, &file).unwrap();
        app.graph = graph::load_tab(&mut app, id, tab);
        app.open = Some(id);
        app.graph.loaded = true;
        assert!(app.graph.fresh && app.graph.nodes.is_empty());
        graph::save(&app);
        crate::app::flush_writes();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), file, "not touched");
        put(&mut app, library::active());
        assert_eq!((app.graph.fresh, app.graph.nodes.len(), app.graph.wires.len()), (false, 2, 1));
        assert_eq!(app.graph.node(2).unwrap().text("prompt"), "猫");
        assert_eq!(app.instance(id).unwrap().nodes, library::active().id);
        // (one that cannot be read is put aside, not written over)
        std::fs::write(&path, "{cut off").unwrap();
        let g = graph::load_tab(&mut app, id, tab);
        assert!(g.note.is_some() && g.nodes.is_empty());
        assert_eq!(std::fs::read_to_string(path.with_extension("unreadable.json")).unwrap(), "{cut off");
        graph::WAITS.set(false);
        let _ = std::fs::remove_dir_all(&d);
    }
}
