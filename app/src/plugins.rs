//! Plugins on this machine (docs/plugins.md): a node of one runs here, in this process, on what comes into it. The backend the node library came
//! from has the plugin's file; it is fetched once, kept under its hash and is what that hash says or nothing. What a plugin can reach is its own
//! memory and the files its user picked (`korat_plugin_host`).

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex, Weak};

use crate::app::App;
use crate::net::Endpoint;

/// A file picked for a plugin, in the system's own dialog: that plugin reads it, wherever it is.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Picked {
    pub plugin: String,
    pub path: PathBuf,
}

/// The plugin a node is of, by its key (Korat's own nodes have no dot in theirs).
fn plugin_of(key: &str) -> &str {
    key.split_once('.').map_or("", |k| k.0)
}

/// Where the plugins of an instance are on this computer: all that is theirs for an instance with no engine or one on this machine; for one elsewhere,
/// whose plugins lie with its backend, what the functions that run here have of their own.
pub fn folder(app: &App, id: u64) -> PathBuf {
    match app.instance(id).map(|i| &i.conn).filter(|c| c.mode != crate::conn::Mode::Ssh && !c.name.is_empty()) {
        #[cfg(not(target_family = "wasm"))]
        Some(c) => c.plugins_directory().map(|p| crate::local::home(c).join("instances").join(p)).unwrap_or_else(|| crate::local::home(c).join("plugins").join(&c.name)),
        _ => app.data_dir.join("plugins").join(id.to_string()),
    }
}

// ---------------------------------------------------------------- addresses that are not on Korat's list

/// A plugin its user enabled, with the addresses outside Korat's list it had then (`korat_plugin_host::sites`), for one instance: always, or as long
/// as the instance is open this time.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Enabled {
    pub instance: u64,
    pub plugin: String,
    pub sites: Vec<String>,
    /// The opening it is for (`App::opened`); none: every one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub opened: Option<u64>,
}

/// An instance was opened: what was enabled for the last time it was is not any more.
pub fn opened(app: &mut App, id: u64) {
    app.plugins_left.clear();
    // (a page is told by its server, whose opening it is: a page that is loaded again opens nothing)
    if !cfg!(target_family = "wasm") {
        app.opened = fastrand::u64(1..1 << 52);
        app.saved.plugins.retain(|e| e.instance != id || e.opened.is_none());
    }
}

/// The addresses outside Korat's list a node's plugin names, while its user has not enabled it.
fn waiting(app: &App, plugin: &str) -> Option<&'static [String]> {
    let sites = crate::graph::library::active().outside.get(plugin)?;
    let on = |e: &Enabled| Some(e.instance) == app.open && e.plugin == plugin && e.opened.is_none_or(|o| o == app.opened) && sites.iter().all(|s| e.sites.contains(s));
    (!app.saved.plugins.iter().any(on)).then_some(sites)
}

/// Why no node of a plugin runs, and no link of its opens: its user has not enabled it.
pub fn off(app: &App, key: &str) -> Option<String> {
    let plugin = plugin_of(key);
    waiting(app, plugin).map(|_| format!("插件 {plugin} 没有启用：重新打开实例时可以启用"))
}

/// The next plugin to ask about, and the addresses.
pub fn asks(app: &App) -> Option<(&'static str, &'static [String])> {
    if app.open.is_none() || app.opened == 0 {
        return None;
    }
    crate::graph::library::active().outside.keys().filter(|p| !app.plugins_left.contains(*p)).find_map(|p| Some((p.as_str(), waiting(app, p)?)))
}

/// What its user said to it: enabled (`always`: from now on without asking, as long as it names no more addresses than now), or not this time.
pub fn answer(app: &mut App, on: bool, always: bool) {
    let (Some((plugin, sites)), Some(instance)) = (asks(app), app.open) else { return };
    if on {
        app.saved.plugins.retain(|e| e.instance != instance || e.plugin != plugin);
        app.saved.plugins.push(Enabled { instance, plugin: plugin.to_owned(), sites: sites.to_vec(), opened: (!always).then_some(app.opened) });
        app.save();
    } else {
        app.plugins_left.push(plugin.to_owned());
    }
}

/// The name of a picked file, from what the option keeps: `<number>/<name>`. Where the file is, the workflow does not say.
pub fn name_of(kept: &str) -> Option<&str> {
    kept.split_once('/').map(|x| x.1).filter(|n| !n.is_empty())
}

/// The button of a file option: the system's file dialog, and what is picked there.
pub fn pick(app: &mut App, id: u64, key: &str) {
    let Some(plugin) = app.graph.node(id).map(|n| plugin_of(crate::graph::def(n.op).key).to_owned()) else { return };
    let (tab, key) = (app.graph.tab, key.to_owned());
    app.spawn(move |task| {
        let Some(path) = crate::pick::FileDialog::new().pick_file() else { return };
        task.post(move |app| {
            app.in_tab(tab, move |app| picked(app, id, &key, plugin, path));
        });
    });
}

fn picked(app: &mut App, id: u64, key: &str, plugin: String, path: PathBuf) {
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let number = format!("{:016x}", fastrand::u64(..));
    app.saved.picked.insert(number.clone(), Picked { plugin, path });
    app.save();
    crate::graph::set_param(app, id, key, serde_json::json!(format!("{number}/{name}")));
}

/// The function of a plugin's behind a node.
#[derive(Debug, PartialEq)]
pub struct Function {
    pub model_files: bool,
    /// the plugin's file, by its hash
    pub module: &'static str,
    pub name: &'static str,
    pub bands: Option<u32>,
    /// inputs that are given with all that came in at once
    pub whole: Vec<&'static str>,
    /// The addresses it asks beneath: one with any has nothing of its user's but what is typed on its node.
    pub net: Vec<&'static str>,
    /// The folders of the assets it reads ("inputs", "outputs"): it is run again when something in them changed.
    pub reads: Vec<&'static str>,
    /// 3D models it has as data; another is the file it came in.
    pub data: Vec<&'static str>,
}

#[cfg(not(target_family = "wasm"))]
mod solid;

/// What a node's functions read of the assets, as it is now.
pub fn read_now(app: &App, d: &crate::graph::Def) -> u64 {
    let mut h = 0u64;
    #[cfg(not(target_family = "wasm"))]
    for of in d.functions().flat_map(|f| &f.reads) {
        let dir = if *of == "outputs" { app.outputs_dir() } else { app.inputs_dir() };
        for f in korat_plugin_host::files_in(&dir) {
            h = (h ^ crate::imgops::fnv64(format!("{of}/{}|{}|{}", f.name, f.size, f.modified).as_bytes())).rotate_left(9).wrapping_mul(0x0000_0100_0000_01B3);
        }
    }
    #[cfg(target_family = "wasm")]
    let _ = (app, d, &mut h);
    h
}

/// Where a run's plugins come from, and what stops them.
#[derive(Clone)]
pub struct Place {
    pub local_models: Option<PathBuf>,
    pub data_dir: PathBuf,
    pub endpoint: Option<Endpoint>,
    pub stop: Arc<AtomicBool>,
    pub picked: BTreeMap<String, Picked>,
    /// where the instance's plugins have their own folders here
    pub folder: PathBuf,
    /// why the plugin does not run
    pub off: Option<String>,
}

/// The runs of the canvas that are under way, each with the data folder of its app.
static RUNS: Mutex<Vec<(PathBuf, Weak<AtomicBool>)>> = Mutex::new(Vec::new());

/// For a run of a plugin's node on the canvas, which [`stop_runs`] stops.
pub fn of_canvas(app: &App, key: &str) -> Place {
    let stop = Arc::new(AtomicBool::new(false));
    let mut runs = RUNS.lock().unwrap_or_else(|p| p.into_inner());
    runs.retain(|r| r.1.strong_count() > 0);
    runs.push((app.data_dir.clone(), Arc::downgrade(&stop)));
    #[cfg(not(target_family = "wasm"))]
    let local_models = app.current().filter(|i| !app.demo && !i.conn.has_backend()).map(|i| crate::local::home(&i.conn).join("models/plugin_models"));
    #[cfg(target_family = "wasm")]
    let local_models = None;
    Place { local_models, data_dir: app.data_dir.clone(), endpoint: app.conn.endpoint.clone(), stop, picked: app.saved.picked.clone(), folder: folder(app, app.open.unwrap_or(0)), off: off(app, key) }
}

pub fn stop_runs(app: &App) {
    for (_, r) in RUNS.lock().unwrap_or_else(|p| p.into_inner()).iter().filter(|r| r.0 == app.data_dir) {
        if let Some(r) = r.upgrade() {
            r.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

#[cfg(not(target_family = "wasm"))]
pub use here::run;

#[cfg(not(target_family = "wasm"))]
mod here {
    use std::path::Path;
    use std::sync::atomic::Ordering;

    use korat_plugin_host::{Audio, Call, Finds, Folder, Net, Pixels, Place as At, Plugin, Task, Value, files_in};
    use serde_json::Value as Json;

    use super::*;
    use crate::graph::local::{Dirs, Nums, Table};
    use crate::graph::{Data, Def, Params, Px, Ty, W, n_media, n_mesh};
    use crate::mesh::Scene;

    /// How many plugins' files are kept.
    const KEPT: usize = 64;

    /// A plugin, ready to be called.
    fn plugin(at: &Place, id: &str) -> Result<Arc<Plugin>, String> {
        if let Some(p) = Plugin::known(id) {
            return Ok(p);
        }
        // (a hash, by which it also goes on the disk)
        if id.len() != 64 || !id.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err("no plugin's name".into());
        }
        if at.local_models.is_some() {
            return Plugin::load(&korat_plugin_manager::module(&at.folder, id)?, id);
        }
        let dir = at.data_dir.join("nodes").join("plugins");
        let file = dir.join(format!("{id}.wasm"));
        if let Some(p) = std::fs::read(&file).ok().and_then(|b| Plugin::load(&b, id).ok()) {
            return Ok(p);
        }
        let ep = at.endpoint.as_ref().ok_or("还没连上服务端")?;
        let bytes = ep.get_raw(&format!("/studio/plugins/{id}"))?;
        let p = Plugin::load(&bytes, id)?;
        if std::fs::create_dir_all(&dir).is_ok() {
            let part = dir.join(format!("{id}.part"));
            if std::fs::write(&part, &bytes).is_ok() {
                let _ = std::fs::rename(&part, &file);
            }
            let mut all: Vec<_> = std::fs::read_dir(&dir).into_iter().flatten().flatten().filter_map(|e| Some((e.metadata().ok()?.modified().ok()?, e.path()))).collect();
            all.sort_by(|a, b| b.0.cmp(&a.0));
            all.into_iter().skip(KEPT).for_each(|(_, p)| drop(std::fs::remove_file(p)));
        }
        Ok(p)
    }

    fn ending(p: &Path) -> String {
        p.extension().map(|e| e.to_string_lossy().to_ascii_lowercase()).unwrap_or_else(|| "bin".into())
    }

    /// What came into an input, as a plugin has it (`data`: a mesh as what it is, not as its file).
    fn given(d: &Data, data: bool) -> Result<Vec<Value>, String> {
        let px = |p: &Px| Pixels { w: p.w, h: p.h, px: p.px.clone() };
        let file = |(p, _): &(PathBuf, u64)| std::fs::read(p).map(|b| Value::File(ending(p), b)).map_err(|e| format!("{}: {e}", p.display()));
        Ok(match d {
            Data::Image(v) => v.iter().map(|p| Value::Image(px(p))).collect(),
            Data::Mask(v) => v.iter().map(|p| Value::Mask(px(p))).collect(),
            Data::Text(v) => v.iter().cloned().map(Value::Text).collect(),
            Data::Number(v) => v.iter().copied().map(Value::Number).collect(),
            Data::Bool(v) => v.iter().copied().map(Value::Bool).collect(),
            Data::Audio(v) => v
                .iter()
                .map(|(p, _)| {
                    let pcm = n_media::read_sound(p)?;
                    let samples = (0..pcm.len()).flat_map(|i| pcm.ch.iter().map(move |c| c[i])).collect();
                    Ok(Value::Audio(Audio { rate: pcm.rate, channels: pcm.ch.len() as u32, samples }))
                })
                .collect::<Result<_, String>>()?,
            Data::Files(Ty::Mesh, v) if data => v.iter().map(|(p, _)| solid::mesh_of(p).map(Value::Mesh)).collect::<Result<_, _>>()?,
            Data::Files(Ty::Rig, v) => v.iter().map(|(p, _)| solid::rig_of(p).map(Value::Rig)).collect::<Result<_, _>>()?,
            Data::Video(v) | Data::Files(_, v) => v.iter().map(file).collect::<Result<_, _>>()?,
            Data::Held(t, _) => return Err(format!("a plugin does not take {t}")),
        })
    }

    /// What an output of type `ty` gives, from what the plugin gave. `scenes`: the meshes among it, and those that came in: what a rig is of.
    fn taken(name: &str, ty: Ty, l: Vec<Value>, scenes: &[Scene], dirs: &Dirs) -> Result<Option<Data>, String> {
        if l.is_empty() {
            return Ok(None);
        }
        let other = |v: &Value| {
            let is = match v { Value::Image(_) => "image", Value::Mask(_) => "mask", Value::Audio(_) => "audio", Value::File(..) => "file", Value::Mesh(_) => "mesh", Value::Rig(_) => "rig", Value::Text(_) => "text", Value::Number(_) => "number", Value::Bool(_) => "bool" };
            format!("the plugin gives {is} at {name}, which is {}", ty.key())
        };
        macro_rules! all {
            ($kind:ident, $as:expr) => { l.into_iter().map(|v| if let Value::$kind(x) = v { $as(x) } else { Err(other(&v)) }).collect::<Result<Vec<_>, String>>()? };
        }
        let px = |p: Pixels| -> Result<Px, String> { Ok(Px::shared(p.w, p.h, p.px)) };
        Ok(Some(match ty {
            Ty::Image => Data::Image(all!(Image, px)),
            Ty::Mask => Data::Mask(all!(Mask, px)),
            Ty::Text => Data::Text(all!(Text, Ok)),
            Ty::Number => Data::Number(all!(Number, Ok)),
            Ty::Bool => Data::Bool(all!(Bool, Ok)),
            Ty::Audio => Data::Audio(all!(Audio, |a: Audio| {
                let n = a.channels.max(1) as usize;
                n_media::keep_sound(a.rate, (0..n).map(|c| a.samples.iter().skip(c).step_by(n).copied().collect()).collect(), dirs)
            })),
            // (numbers, looked through: the file is written here)
            Ty::Mesh => {
                let l = all!(Mesh, solid::scene);
                Data::Files(ty, l.iter().map(|s| n_mesh::put(&crate::mesh::gltf::write(s), "glb", dirs)).collect::<Result<_, _>>()?)
            }
            Ty::Rig => {
                let l = all!(Rig, |r| solid::bones(r, scenes));
                Data::Files(ty, l.iter().map(|(s, b)| n_mesh::put(&n_mesh::rig_file(s, b, &Json::Null), "glb", dirs)).collect::<Result<_, _>>()?)
            }
            // (a file could hold anything: a plugin gives none, whatever its definition says)
            ty => return Err(format!("a plugin gives no {}", ty.key())),
        }))
    }

    /// Runs a function on a node: on what there is under each name, which what it gives takes the place of. As every node here it works item by item on
    /// the lists, the shorter ones cycling; the items go over all cores.
    pub fn run(at: &Place, f: &Function, d: &Def, p: &Params, ins: &[Option<Data>], table: &mut Table, dirs: &Dirs) -> Result<(), String> {
        if let Some(why) = &at.off {
            return Err(why.clone());
        }
        let nums = Nums::of(d, p, ins)?;
        // (every name there is, and what is under it: an input's stands for an output's of the name, until something is given there)
        let out_key = crate::graph::library::out_key;
        let mut names: Vec<(&'static str, Ty)> = d.outputs.iter().map(|s| (out_key(s.key), s.follows.iter().find_map(|i| ins.get(*i)?.as_ref().map(Data::ty)).unwrap_or(s.ty))).collect();
        for s in d.between.iter().chain(d.inputs.iter().filter(|s| s.widget.is_none())) {
            if !names.iter().any(|n| n.0 == s.key) {
                names.push((s.key, s.ty));
            }
        }
        let mut lists = Vec::new();
        for (key, _) in &names {
            if let Some(x) = table.now(key) {
                lists.push((*key, f.whole.contains(key), given(x, f.data.contains(key))?));
            }
        }
        let count = lists.iter().filter(|l| !l.1).map(|l| l.2.len()).max().unwrap_or(1).max(nums.len()).max(1);
        let one = |k: usize| -> Result<Call, String> {
            let p = nums.params(k);
            let options: serde_json::Map<String, Json> = d.widgets.iter().filter(|w| !matches!(w, W::Button { .. })).map(|w| (w.key().to_owned(), p.get(w.key()).filter(|v| !v.is_null()).cloned().unwrap_or_else(|| w.default_value()))).collect();
            let inputs = lists.iter().filter(|l| !l.2.is_empty()).map(|(key, whole, l)| ((*key).to_owned(), if *whole { l.clone() } else { vec![l[k % l.len()].clone()] })).collect();
            Ok(Call { options, inputs })
        };
        // (the folders there are to read from, on this machine; a picked file is this plugin's only if it was picked for it)
        let (own, all) = (at.folder.join(plugin_of(d.key)), at.picked.clone());
        let assets = |of: &str, dir: &PathBuf| f.reads.contains(&of).then(|| dir.clone());
        let (inputs, outputs) = (assets("inputs", &dirs.inputs), assets("outputs", &dirs.outputs));
        let mut kept = BTreeMap::new();
        for m in d.more.iter().filter(|m| m.opens == Some(crate::graph::Opens::Pick)) {
            let Some(said) = p.get(m.key).and_then(Json::as_str).filter(|s| !s.is_empty()) else { continue };
            match all.get(said.split('/').next().unwrap_or("")).filter(|x| x.plugin == plugin_of(d.key)) {
                Some(x) => drop(kept.insert(m.key, x.path.clone())),
                None => return Err(format!("「{}」不是在这台电脑上选的：重新选一次", name_of(said).unwrap_or(said))),
            }
        }
        let (own2, inputs2, outputs2) = (own.clone(), inputs.clone(), outputs.clone());
        let models = at.local_models.clone().filter(|_| f.model_files);
        let models2 = models.clone();
        let finds = Finds {
            whose: own.to_string_lossy().into_owned(),
            file: Some(Arc::new(move |p| match p {
                At::Own(name) => Some(own.join(name)),
                At::Inputs(name) => Some(inputs.as_ref()?.join(name)),
                At::Outputs(name) => Some(outputs.as_ref()?.join(name)),
                At::Picked(option) => kept.get(option).cloned(),
                At::Models("plugin_models", name) => Some(models.as_ref()?.join(name)),
                At::Models(..) => None,
            })),
            list: Some(Arc::new(move |f| match f {
                Folder::Own => Some(files_in(&own2)),
                Folder::Inputs => Some(files_in(inputs2.as_ref()?)),
                Folder::Outputs => Some(files_in(outputs2.as_ref()?)),
                Folder::Models("plugin_models") => Some(files_in(models2.as_ref()?)),
                Folder::Models(_) => None,
            })),
        };
        // (the network, or files: the sandbox runs none that has both)
        let (finds, net) = match &f.net[..] {
            [] => (finds, Net::default()),
            to => (Default::default(), Net { to: to.iter().map(|s| (*s).to_owned()).collect(), ask: Some(Arc::new(crate::net::of_plugin)) }),
        };
        let task = Task { finds, net, node: f.name.to_owned(), bands: f.bands, calls: (0..count).map(one).collect::<Result<_, _>>()?, ..Default::default() };
        let made = plugin(at, f.module)?.run(&task, &|| at.stop.load(Ordering::Relaxed))?;
        let mut all: Vec<Vec<Value>> = names.iter().map(|_| Vec::new()).collect();
        for mut m in made {
            for ((name, _), to) in names.iter().zip(&mut all) {
                to.extend(m.remove(*name).unwrap_or_default());
            }
        }
        let mut scenes = Vec::new();
        if names.iter().zip(&all).any(|(n, l)| n.1 == Ty::Rig && !l.is_empty()) {
            let came = lists.iter().flat_map(|l| &l.2);
            for v in all.iter().flatten().chain(came) {
                if let Value::Mesh(m) = v {
                    scenes.push(solid::scene(m.clone())?);
                }
            }
        }
        for ((name, ty), l) in names.into_iter().zip(all) {
            if let Some(x) = taken(name, ty, l, &scenes, dirs)? {
                table.put(name, x);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
pub mod tests {
    use serde_json::{Value, json};

    use super::*;
    use crate::graph::local::{Dirs, Own, run_node};
    use crate::graph::{Data, Def, Does, Params, Px, library};

    pub const EXAMPLE: &[u8] = include_bytes!("../../plugins/examples/film-grain/film_grain.wasm");

    const SAME: &str = "77341395a2145f57ba1627b9b24ae154c70c15685dcafbb241aa33030325d599";

    /// The app's own library with the example's nodes in it, as a backend puts them there; and a data folder that has the plugin.
    pub fn with_example(name: &str) -> (&'static library::Library, PathBuf) {
        with(EXAMPLE, name)
    }

    /// The same with another plugin.
    fn with(wasm: &[u8], name: &str) -> (&'static library::Library, PathBuf) {
        let read = korat_plugin_host::read(wasm).unwrap();
        let mut all = crate::demo::library(false);
        for n in read.says["nodes"].as_array().unwrap() {
            let mut n = n.clone();
            n["key"] = json!(format!("{}.{}", read.says["name"].as_str().unwrap(), n["key"].as_str().unwrap()));
            let key = n["key"].clone();
            let one = |mut s: Value| if s["on"] == "backend" { json!({"backend": key}) } else { s["module"] = json!(read.id); s };
            n["run"] = match n["run"].take() {
                Value::Array(l) => l.into_iter().map(one).collect(),
                s => one(s),
            };
            for o in n["options"].as_array_mut().into_iter().flatten() {
                let opens = match o["kind"].as_str() {
                    Some("file") => "pick",
                    Some("link") => "link",
                    _ => continue,
                };
                (o["kind"], o["opens"]) = (json!("button"), json!(opens));
            }
            all["nodes"].as_array_mut().unwrap().push(n);
        }
        for (k, v) in read.says["words"]["en"].as_object().unwrap() {
            all["words"]["en"][k] = v.clone();
        }
        let dir = std::env::temp_dir().join(format!("korat-plugins-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("nodes/plugins")).unwrap();
        std::fs::write(dir.join("nodes/plugins").join(format!("{}.wasm", read.id)), wasm).unwrap();
        (library::read(&all).unwrap(), dir)
    }

    fn place(dir: &std::path::Path) -> Place {
        Place { local_models: None, data_dir: dir.to_owned(), endpoint: None, stop: Default::default(), picked: BTreeMap::new(), folder: dir.join("plugins"), off: None }
    }

    fn run(d: &Def, p: Value, ins: &[Option<Data>], dir: &std::path::Path) -> Result<Vec<Option<Data>>, String> {
        run_at(place(dir), d, p, ins, dir)
    }

    fn run_at(at: Place, d: &Def, p: Value, ins: &[Option<Data>], dir: &std::path::Path) -> Result<Vec<Option<Data>>, String> {
        let dirs = Dirs { outputs: dir.join("outputs"), temp: dir.join("temp"), inputs: dir.join("inputs"), origin: None };
        let own = Own { plugin: Some(at), ..Own::default() };
        let p: Params = p.as_object().unwrap().clone().into_iter().collect();
        run_node(d, &p, ins, own, &dirs).map(|o| o.outs)
    }

    fn picture(w: u32, h: u32, seed: usize) -> Px {
        Px::shared(w, h, Arc::new((0..(w * h * 4) as usize).map(|i| ((i + seed).wrapping_mul(2_654_435_761) >> 11) as u8).collect()))
    }

    #[test]
    fn a_plugin_s_node_runs_here_on_every_item() {
        let (l, dir) = with_example("runs");
        let of = |key: &str| l.defs.iter().find(|d| d.key == key).unwrap();
        let grain = of("film-grain.grain");
        assert_eq!((grain.lost, grain.cat), (None, "胶片"));
        assert!(l.categories.contains(&"图像") && l.wrong.is_empty());
        let port = |d: &Def, key: &str| d.inputs.iter().position(|s| s.key == key || s.widget == Some(key)).unwrap();
        // two pictures, three strengths: three of them, each as it is by itself
        let mut ins = vec![None; grain.inputs.len()];
        ins[port(grain, "image")] = Some(Data::Image(vec![picture(300, 500, 0), picture(20, 10, 5)]));
        ins[port(grain, "strength")] = Some(Data::Number(vec![0.0, 0.5, 1.0]));
        let made = run(grain, json!({"seed": 3, "size": 1, "grey": false}), &ins, &dir).unwrap();
        let Some(Data::Image(v)) = &made[0] else { panic!() };
        assert_eq!(v.iter().map(|p| (p.w, p.h)).collect::<Vec<_>>(), [(300, 500), (20, 10), (300, 500)]);
        // (strength 0 changes nothing; a picture's opacity never does)
        assert!(v[0].px == picture(300, 500, 0).px && v[2].px != v[0].px && v[2].px.iter().skip(3).step_by(4).eq(v[0].px.iter().skip(3).step_by(4)));
        // options left at what they start with
        ins[port(grain, "strength")] = None;
        assert!(matches!(&run(grain, json!({}), &ins, &dir).unwrap()[0], Some(Data::Image(v)) if v.len() == 2));
        let split = of("film-grain.sentences");
        let mut ins = vec![None; split.inputs.len()];
        ins[port(split, "text")] = Some(Data::Text(vec!["喵。喵！".into(), "One. Two".into()]));
        let made = run(split, json!({}), &ins, &dir).unwrap();
        assert!(matches!(&made[0], Some(Data::Text(t)) if *t == ["喵。", "喵！", "One.", "Two"]) && matches!(&made[1], Some(Data::Number(n)) if *n == [2.0, 2.0]));
        // stopped before it began
        let app = |d: PathBuf| crate::app::App::new(d, Arc::new(|| {}));
        let (this, other) = (app(dir.clone()), app(dir.join("other")));
        let (stops, goes_on) = (of_canvas(&this, "film-grain.grain"), of_canvas(&other, "film-grain.grain"));
        stop_runs(&this);
        assert!(stops.stop.load(std::sync::atomic::Ordering::Relaxed) && !goes_on.stop.load(std::sync::atomic::Ordering::Relaxed));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A plugin that works on 3D models: a mesh goes in as numbers and one comes out, a rig is given for the mesh that went in; the files are Korat's, and a
    /// model is put together of what it gave and what it did not touch.
    #[test]
    fn a_plugin_gives_a_mesh_and_what_moves_it() {
        use crate::graph::n_mesh;
        use crate::graph::{Ty, local::Dirs};
        let (l, dir) = with(include_bytes!("../../plugins/examples/model-tools/model_tools.wasm"), "models");
        let of = |key: &str| l.defs.iter().find(|d| d.key == key).unwrap();
        let (reduce, sway) = (of("model-tools.reduce"), of("model-tools.sway"));
        assert_eq!((reduce.lost, sway.lost), (None, None));
        let dirs = Dirs { outputs: dir.join("outputs"), temp: dir.join("temp"), inputs: dir.join("inputs"), origin: None };
        std::fs::create_dir_all(&dirs.temp).unwrap();
        let path = dirs.temp.join("dancer.glb");
        std::fs::write(&path, crate::demo::dancer()).unwrap();
        let four = n_mesh::apart(&[(path, 1)], &dirs).unwrap();
        let ins = |d: &Def| [&[four[0].clone()][..], &vec![None; d.inputs.len() - 1]].concat();
        let made = run(reduce, json!({"cells": 10}), &ins(reduce), &dir).unwrap();
        let Some(Data::Files(Ty::Mesh, small)) = &made[0] else { panic!("{made:?}") };
        let (was, now) = (n_mesh::whole(&four, &dirs).unwrap(), crate::mesh::load(&small[0].0).unwrap());
        assert!(now.faces() < crate::mesh::load(&was[0].0).unwrap().faces() / 2 && now.faces() > 100, "{}", now.faces());
        // the texture and the bones it had still fit it
        let all = n_mesh::whole(&[made[0].clone(), four[1].clone(), four[2].clone(), four[3].clone()], &dirs).unwrap();
        let s = crate::mesh::load(&all[0].0).unwrap();
        assert!(s.materials[0].base_tex.is_some() && s.materials[0].normal_tex.is_some() && crate::mesh::moving(&all[0].0).is_some());
        // a rig of its own making, for the mesh as it came
        let made = run(sway, json!({"bones": 6, "period": 3.0}), &ins(sway), &dir).unwrap();
        assert!(matches!(&made[0], Some(Data::Files(Ty::Rig, v)) if v.len() == 1));
        let all = n_mesh::whole(&[four[0].clone(), four[1].clone(), None, made[0].clone()], &dirs).unwrap();
        let (_, b) = crate::mesh::apart(&all[0].0).unwrap();
        let b = b.unwrap();
        assert_eq!((b.bones.len(), b.clips.len(), b.clips[0].name.as_str(), b.clips[0].long()), (6, 1, "sway", 3.0));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// What a plugin gives as a model is looked through before a file is made of it.
    #[test]
    fn a_model_that_is_none_is_refused() {
        use korat_plugin_host::solid::{Bone, Mesh, Part, Rig, Weights};
        let part = |faces: Vec<[u32; 3]>, normals: usize, material: u32| Mesh { parts: vec![Part { positions: vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], normals: vec![[0.0; 3]; normals], faces, material, ..Part::default() }], materials: vec![] };
        let says = |m: Mesh| solid::scene(m).err().unwrap_or_default();
        assert!(says(part(vec![[0, 1, 3]], 0, 0)).contains("vertex 3") && says(part(vec![[0, 1, 2]], 2, 0)).contains("2 normals") && says(part(vec![[0, 1, 2]], 0, 1)).contains("material 1") && says(part(vec![], 0, 0)).contains("faces"));
        let good = solid::scene(part(vec![[0, 1, 2]], 3, 0)).unwrap();
        let rig = |parent: Option<u32>, starts: Vec<u32>, bone: u32| Rig { bones: vec![Bone { parent, scale: [1.0; 3], ..Bone::default() }], skins: vec![korat_plugin_host::solid::Skin { bones: vec![0], inverse_bind: vec![[0.0; 16]] }], parts: vec![Some(Weights { skin: 0, starts, bones: vec![bone; 3], weights: vec![1.0; 3] })], animations: vec![] };
        let fits = |r: Rig| solid::bones(r, [&good]).err().unwrap_or_default();
        assert_eq!(fits(rig(None, vec![0, 1, 2, 3], 0)), "");
        assert!(fits(rig(Some(0), vec![0, 1, 2, 3], 0)).contains("not there") && fits(rig(None, vec![0, 1, 2, 3], 1)).contains("not there") && fits(rig(None, vec![0, 9, 2, 3], 0)).contains("not there") && fits(rig(None, vec![0, 1, 3], 0)).contains("no mesh"));
    }

    /// The app and the browser version run the same plugin to the same bytes: `scripts/web-test.py` looks for this very hash in what korat-web makes.
    #[test]
    fn the_same_bytes_as_in_the_browser() {
        let (l, dir) = with_example("same");
        let d = l.defs.iter().find(|d| d.key == "film-grain.grain").unwrap();
        let mut ins = vec![None; d.inputs.len()];
        ins[0] = Some(Data::Image(vec![Px::shared(640, 480, Arc::new([200, 40, 20, 255].repeat(640 * 480)))]));
        let made = run(d, json!({"strength": 0.5, "size": 2.0, "grey": true, "seed": 5.0}), &ins, &dir).unwrap();
        let Some(Data::Image(v)) = &made[0] else { panic!() };
        assert_eq!(korat_plugin_host::id_of(&v[0].px), SAME);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The boundary: a file that is not what its hash says is not run; what comes out is what the definition names.
    #[test]
    fn nothing_but_what_was_meant_is_run() {
        let mut other = EXAMPLE.to_vec();
        *other.last_mut().unwrap() ^= 1;
        let id = korat_plugin_host::id_of(&other);
        let dir = std::env::temp_dir().join(format!("korat-plugins-boundary-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("nodes/plugins")).unwrap();
        let said = |module: &str, out: &str| {
            let v = json!({"protocol": 1, "id": "0123456789abcdef", "categories": ["x"], "nodes": [{"key": "p.a", "title": "a", "category": "x", "in": [{"key": "text", "type": "text"}], "out": [{"key": "sentences", "type": out}], "run": {"plugin": "sentences", "module": module}}]});
            let l = library::read(&v).unwrap();
            let mut ins = vec![None; l.defs[0].inputs.len()];
            ins[0] = Some(Data::Text(vec!["a.".into()]));
            run(&l.defs[0], json!({}), &ins, &dir)
        };
        std::fs::write(dir.join("nodes/plugins").join(format!("{id}.wasm")), EXAMPLE).unwrap();
        assert_eq!(said(&id, "text").unwrap_err(), "还没连上服务端");
        assert_eq!(said("../../x", "text").unwrap_err(), "no plugin's name");
        let good = korat_plugin_host::id_of(EXAMPLE);
        std::fs::write(dir.join("nodes/plugins").join(format!("{good}.wasm")), EXAMPLE).unwrap();
        // (its function gives a count too, which this definition does not have)
        let outs = said(&good, "text").unwrap();
        assert!(outs.len() == 1 && matches!(&outs[0], Some(Data::Text(t)) if *t == ["a."]));
        // (a definition that says it gives a file, from a backend that let it pass)
        for ty in ["video", "file", "splat"] {
            assert!(said(&good, ty).unwrap_err().contains("gives no"), "{ty}");
        }
        // (a model is numbers: a text is none)
        for ty in ["mesh", "rig"] {
            assert!(said(&good, ty).unwrap_err().contains("gives text"), "{ty}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A file outside the folders is read when it was picked here, for this plugin. What a workflow says of it opens nothing.
    #[test]
    fn a_picked_file_is_this_computer_s_and_this_plugin_s() {
        let (l, dir) = with_example("picked");
        let d = l.defs.iter().find(|d| d.key == "film-grain.look").unwrap();
        assert_eq!((d.lost, d.more("file").unwrap().opens), (None, Some(crate::graph::Opens::Pick)));
        let file = dir.join("anywhere.look");
        std::fs::write(&file, [0.0f32, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0].iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        let mut ins = vec![None; d.inputs.len()];
        ins[0] = Some(Data::Image(vec![Px::shared(1, 1, Arc::new(vec![10, 20, 30, 40]))]));
        let with = |plugin: &str, said: &str| {
            let mut at = place(&dir);
            at.picked.insert("00aa".into(), Picked { plugin: plugin.into(), path: file.clone() });
            run_at(at, d, json!({"file": said}), &ins, &dir)
        };
        let made = with("film-grain", "00aa/anywhere.look").unwrap();
        assert!(matches!(&made[0], Some(Data::Image(v)) if *v[0].px == [30, 20, 10, 40]));
        let here = file.display().to_string();
        for (plugin, said) in [("another", "00aa/anywhere.look"), ("film-grain", "00ab/anywhere.look"), ("film-grain", here.as_str()), ("film-grain", "/etc/passwd"), ("film-grain", "../anywhere.look")] {
            assert!(with(plugin, said).unwrap_err().contains("不是在这台电脑上选的"), "{plugin} {said}");
        }
        assert!(with("film-grain", "").unwrap_err().contains("no such file"));
        // (picked: the workflow keeps a number and the name, not where the file is)
        let mut app = crate::app::App::new(dir.clone(), Arc::new(|| {}));
        let kept = library::with(l, || {
            let id = app.graph.add(d.op, 0.0, 0.0);
            picked(&mut app, id, "file", "film-grain".into(), file.clone());
            app.graph.node(id).unwrap().text("file")
        });
        let (number, name) = kept.split_once('/').unwrap();
        assert_eq!((name, app.saved.picked[number].path.as_path(), name_of(&kept)), ("anywhere.look", file.as_path(), Some("anywhere.look")));
        assert!(!kept.contains(dir.to_str().unwrap()));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The assets are read by a function that says so, without anybody picking anything, and its node is made anew when there is something new in them.
    #[test]
    fn the_assets_are_read_by_themselves() {
        let (l, dir) = with_example("assets");
        library::activate(l);
        let d = l.defs.iter().find(|d| d.key == "film-grain.newest").unwrap();
        assert_eq!(d.lost, None);
        let app = crate::app::App::new(dir.clone(), Arc::new(|| {}));
        assert!(run(d, json!({"back": 0}), &[], &dir).unwrap_err().contains("no such picture"));
        let png = |name: &str, w: u32, px: u8| {
            let at = dir.join("outputs").join(name);
            std::fs::create_dir_all(at.parent().unwrap()).unwrap();
            std::fs::write(&at, crate::imgops::png_rgba(w, 2, &vec![px; w as usize * 8])).unwrap();
            read_now(&app, d)
        };
        let nothing = read_now(&app, d);
        let one = png("a.png", 3, 9);
        std::thread::sleep(std::time::Duration::from_millis(20));
        let two = png("mcp/2.png", 5, 7);
        assert!(nothing != one && one != two && two == read_now(&app, d));
        let made = |back: u32| {
            let outs = run(d, json!({"back": back}), &[], &dir).unwrap();
            let (Some(Data::Image(i)), Some(Data::Text(t))) = (&outs[0], &outs[1]) else { panic!() };
            (i[0].w, i[0].px[0], t[0].clone())
        };
        assert_eq!((made(0), made(1)), ((5, 7, "mcp/2.png".to_owned()), (3, 9, "a.png".to_owned())));
        // (one that does not say so reads none of them: the user would see what was there before)
        let Does::Plugin(f) = d.steps[0].does else { panic!() };
        let silent: &'static Function = Box::leak(Box::new(Function { model_files: false, module: f.module, name: f.name, bands: None, whole: vec![], net: vec![], reads: vec![], data: vec![] }));
        let dirs = Dirs { outputs: dir.join("outputs"), temp: dir.join("temp"), inputs: dir.join("inputs"), origin: None };
        let p = json!({"back": 0}).as_object().unwrap().clone().into_iter().collect();
        assert!(super::run(&place(&dir), silent, d, &p, &[], &mut crate::graph::local::Table::of(d, &[]), &dirs).unwrap_err().contains("no folder"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// One node, three functions: here, on the backend, and here again, each on what the one before it gave. (The demo's backend gives back what it is
    /// sent, a little warmer.)
    #[test]
    fn a_node_goes_to_the_backend_and_back() {
        let (l, dir) = with_example("both-sides");
        library::activate(l);
        let mut app = crate::app::App::new(dir.clone(), Arc::new(|| {}));
        app.demo = true;
        let inst = crate::instances::add(&mut app, "one".into(), crate::conn::ConnSettings::no_engine());
        app.load_instance(inst);
        std::fs::create_dir_all(app.outputs_dir()).unwrap();
        std::fs::write(app.outputs_dir().join("a.png"), crate::imgops::png_rgba(64, 48, &[90u8, 90, 90, 255].repeat(64 * 48))).unwrap();
        let id = app.graph.add(crate::graph::Op::named("film-grain.develop"), 0.0, 0.0);
        let d = crate::graph::def(crate::graph::Op::named("film-grain.develop"));
        assert!(d.lost.is_none() && matches!(d.does(), Does::Backend("film-grain.develop")) && d.functions().count() == 2 && d.between.len() == 1, "{:?}", d.lost);
        let see = app.graph.add(crate::graph::Op::named("preview"), 400.0, 0.0);
        app.graph.connect(id, 0, see, 0).unwrap();
        let put = |app: &mut crate::app::App, k: &str, v: Value| crate::graph::set_param(app, id, k, v);
        put(&mut app, "strength", json!(0.0));
        let run = |app: &mut crate::app::App| {
            crate::graph::enqueue(app, None, None, 1);
            crate::graph::tests::settle(app);
            let n = app.graph.node(id).unwrap();
            assert!(!matches!(n.state, crate::graph::State::Failed(_)), "{:?}", n.state);
            let Some(Some(Data::Image(i))) = n.outs.first() else { panic!("{:?}", app.graph.note) };
            assert_eq!((n.outs.len(), i.len(), i[0].w, i[0].h), (1, 1, 64, 48));
            (n.state.clone(), i[0].px.to_vec())
        };
        let (_, plain) = run(&mut app);
        assert!(plain != [90u8, 90, 90, 255].repeat(64 * 48) && plain[..4] == plain[4..8], "what the backend made of it");
        // what comes after it here
        put(&mut app, "strength", json!(0.5));
        let (_, grain) = run(&mut app);
        assert!(grain != plain && grain[..4] != grain[16..20], "grain on what the backend made");
        // the same again is there; a new picture among the assets is something else
        std::thread::sleep(std::time::Duration::from_millis(20));
        std::fs::write(app.outputs_dir().join("b.png"), crate::imgops::png_rgba(64, 48, &[200u8, 10, 10, 255].repeat(64 * 48))).unwrap();
        assert!(run(&mut app).1 != grain);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The example that has the network, as a backend puts it into a library (`more`: another address it names).
    pub fn with_pictures(name: &str, more: &[&str]) -> (&'static library::Library, PathBuf) {
        const PICTURES: &[u8] = include_bytes!("../../plugins/examples/open-pictures/open_pictures.wasm");
        let read = korat_plugin_host::read(PICTURES).unwrap();
        let mut all = crate::demo::library(false);
        let mut n = read.says["nodes"][0].clone();
        n["key"] = json!("open-pictures.met");
        n["run"]["module"] = json!(read.id);
        n["run"]["net"].as_array_mut().unwrap().extend(more.iter().map(|s| json!(s)));
        n["options"].as_array_mut().unwrap().iter_mut().for_each(|o| o["socket"] = json!(false));
        all["nodes"].as_array_mut().unwrap().push(n);
        let dir = std::env::temp_dir().join(format!("korat-plugins-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("nodes/plugins")).unwrap();
        std::fs::write(dir.join("nodes/plugins").join(format!("{}.wasm", read.id)), PICTURES).unwrap();
        (library::read(&all).unwrap(), dir)
    }

    /// A plugin that names an address outside the list runs once its user enabled it: for the instance it was asked in, as long as that is open, or
    /// always. One more address, and it is asked about again. One whose addresses are all on the list is not asked about.
    #[test]
    fn an_address_outside_the_list_is_asked_about() {
        let (l, dir) = with_pictures("asks", &["https://a.example.com/x/"]);
        library::activate(l);
        let mut app = crate::app::App::new(dir.clone(), Arc::new(|| {}));
        app.demo = true;
        let conn = || crate::conn::ConnSettings { home: dir.join("backend").display().to_string(), ..crate::conn::ConnSettings::no_engine() };
        let (one, two) = (crate::instances::add(&mut app, "one".into(), conn()), crate::instances::add(&mut app, "two".into(), conn()));
        let key = "open-pictures.met";
        assert_eq!(asks(&app), None, "no instance is open");
        app.load_instance(one);
        assert_eq!(asks(&app), Some(("open-pictures", &["https://a.example.com/x/".to_owned()][..])));
        assert!(off(&app, key).unwrap().contains("open-pictures") && off(&app, "solid-image").is_none() && of_canvas(&app, key).off.is_some());
        // not this time
        answer(&mut app, false, true);
        assert!(asks(&app).is_none() && off(&app, key).is_some() && app.saved.plugins.is_empty());
        // the next time: for this one
        app.load_instance(one);
        assert!(asks(&app).is_some());
        answer(&mut app, true, false);
        assert!(asks(&app).is_none() && off(&app, key).is_none());
        app.load_instance(one);
        assert!(asks(&app).is_some() && off(&app, key).is_some());
        // always, in this instance and no other
        answer(&mut app, true, true);
        app.load_instance(one);
        assert!(asks(&app).is_none() && off(&app, key).is_none());
        app.load_instance(two);
        assert!(asks(&app).is_some() && off(&app, key).is_some());
        answer(&mut app, true, false);
        app.load_instance(one);
        assert_eq!((app.saved.plugins.len(), off(&app, key)), (2, None));
        // another address: asked about again; one less is what was agreed to
        let (more, other) = with_pictures("asks-more", &["https://a.example.com/x/", "https://b.example.com/"]);
        library::activate(more);
        assert!(asks(&app).is_some_and(|a| a.1.len() == 2) && off(&app, key).is_some());
        let (none, third) = with_pictures("asks-none", &[]);
        library::activate(none);
        assert!(asks(&app).is_none() && off(&app, key).is_none());
        // The UI removes the managed folder of a no-engine instance.
        let name = &app.instance(one).unwrap().conn.name;
        assert!(!name.is_empty());
        assert_eq!(folder(&app, one), dir.join("backend/plugins").join(name));
        assert_ne!(folder(&app, one), folder(&app, two));
        std::fs::create_dir_all(folder(&app, two)).unwrap();
        let gone = folder(&app, two);
        crate::instances::delete(&mut app, two);
        assert!(!gone.exists() && app.saved.plugins.iter().all(|e| e.instance == one));
        for d in [dir, other, third] {
            let _ = std::fs::remove_dir_all(d);
        }
    }

    /// A node of a plugin that is not enabled does nothing, and one with the network gets no input even where a definition was made to have one.
    #[test]
    fn what_is_not_enabled_does_not_run() {
        let (l, dir) = with_pictures("not-enabled", &["https://a.example.com/x/"]);
        let d = l.defs.iter().find(|d| d.key == "open-pictures.met").unwrap();
        let at = Place { off: Some("no".into()), ..place(&dir) };
        assert_eq!(run_at(at, d, json!({"query": "cat"}), &[], &dir).unwrap_err(), "no");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The whole way, to the museum and back.
    #[test]
    #[ignore = "asks The Metropolitan Museum of Art"]
    fn pictures_come_from_the_museum() {
        let (l, dir) = with_pictures("museum", &[]);
        let d = l.defs.iter().find(|d| d.key == "open-pictures.met").unwrap();
        let t = std::time::Instant::now();
        let outs = run(d, json!({"query": "cat", "from": 1, "count": 3}), &[], &dir).unwrap();
        let (Some(Data::Image(i)), Some(Data::Text(t2))) = (&outs[0], &outs[1]) else { panic!() };
        println!("{:?} {:?} in {:?}", i.iter().map(|p| (p.w, p.h)).collect::<Vec<_>>(), t2, t.elapsed());
        assert!(i.len() == 3 && t2.len() == 3 && i.iter().all(|p| p.w > 100 && p.h > 100));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
