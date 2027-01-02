//! What the interface asks for away from the canvas: instances and making them, their tabs, saved workflows, the files made and put in, the look of it all.
//! The providers of media models are in `keys`.

use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::time::{Duration, UNIX_EPOCH};

use serde_json::{Value, json};

use super::{Done, OK, With};
use crate::app::App;
use crate::conn::{self, ConnSettings, Mode};
use crate::graph;
use crate::phone::tr;
use crate::machine::{self, Reach, Source};
use crate::ui::connect;
use crate::{instances, library};

pub fn act(app: &mut App, what: &str, w: &With) -> Done {
    if let Some(action) = what.strip_prefix("plugins.") {
        return crate::phone::plugins::act(app, action, w);
    }
    if let Some(what) = what.strip_prefix("api.") {
        return crate::phone::keys::act(app, what, w);
    }
    match what {
        // ---- instances
        "open" => instances::open(app, w.id("id")?),
        "close" => instances::close(app),
        "connect" => conn::connect(app),
        "read_models" => conn::load_models(app),
        "log" => conn::load_log(app),
        "delete_instance" => instances::delete(app, w.id("id")?),
        "move_instance" => {
            let (id, to) = (w.id("id")?, w.at("to")?);
            let all = &mut app.saved.instances;
            if let Some(from) = all.iter().position(|i| i.id == id) {
                let one = all.remove(from);
                all.insert(to.min(all.len()), one);
                app.save();
            }
        }
        "away" => away(app),
        "back" => back(app),
        // ---- one being made, or set
        "new" => {
            connect::open_new(app);
            THERE.take();
        }
        "details" => {
            connect::open_details(app, w.id("id")?);
            THERE.take();
        }
        "done_with_it" => connect::close(app),
        "machine" => {
            let d = app.draft.as_mut().ok_or("nothing is being made")?;
            d.mode = if w.flag("none") { Mode::NoEngine } else { Mode::Ssh };
            d.host = w.text("host").trim().to_owned();
            d.key = w.text("key").to_owned();
            d.home = w.text("home").trim().to_owned();
            let port = w.0["port"].as_u64().filter(|p| *p != 22);
            d.ssh_options = port.map(|p| format!("-p {p}")).unwrap_or_default();
            app.setup.probe = None;
            app.setup.pick_new = None;
            app.setup.pick_module = None;
            THERE.take();
            if !w.flag("none") {
                machine::look(app, w.flag("trust"));
            }
        }
        "let_in" => {
            app.setup.password = w.text("password").to_owned();
            machine::add_key(app);
        }
        "look" => machine::look(app, w.flag("trust")),
        "there" => there(app),
        "join" => return join(app, w.text("name")),
        "pick" => {
            app.setup.pick_new = Some(w.text("version").to_owned()).filter(|v| !v.is_empty());
            app.setup.pick_module = Some(w.text("module").to_owned()).filter(|v| !v.is_empty());
        }
        "draft" => {
            if let Some(n) = w.0["name"].as_str() {
                (app.setup.new_name, app.draft_name) = (n.to_owned(), n.to_owned());
                app.setup.name_edited = true;
            }
            if let Some(d) = w.0["dirs"].as_array() {
                app.setup.model_dirs = d.iter().filter_map(Value::as_str).map(str::to_owned).collect();
            }
            if let (Some(h), Some(d)) = (w.0["home"].as_str(), app.draft.as_mut()) {
                d.home = h.trim().to_owned();
            }
            if let (Some(a), Some(d)) = (w.0["args"].as_str(), app.draft.as_mut()) {
                d.args = a.to_owned();
            }
        }
        "option" => {
            let flag = w.text("flag");
            let o = crate::options::GROUPS.iter().flat_map(|g| g.1).find(|o| o.flag == flag).ok_or("no such option")?;
            if let Some(d) = app.draft.as_mut() {
                d.args = crate::options::with(&d.args, o, w.0["value"].as_str());
            }
        }
        "create" => machine::create(app),
        "keep" => machine::save(app),
        "folders" => return folders(app, w),
        // ---- tabs
        "tab" => instances::switch_tab(app, w.id("id")?),
        "new_tab" => instances::new_tab(app),
        "close_tab" => instances::close_tab(app, w.id("id")?),
        "reopen_tab" => instances::reopen_tab(app),
        "rename_tab" => instances::rename_tab(app, w.id("id")?, w.text("title").to_owned()),
        "move_tab" => {
            let (id, to) = (w.id("id")?, w.at("to")?);
            if let Some(i) = app.open.and_then(|o| app.instance_mut(o))
                && let Some(from) = i.tabs.iter().position(|t| t.id == id)
            {
                let one = i.tabs.remove(from);
                i.tabs.insert(to.min(i.tabs.len()), one);
                app.save();
            }
        }
        "thumb" => {
            let m = match w.0["name"].as_str() {
                Some(n) => crate::ui::mini::of_saved(app, n),
                None => crate::ui::mini::of_tab(app, w.id("instance")?, w.id("tab")?),
            };
            return Ok(m.blocks());
        }
        // ---- saved workflows
        "workflows" => return Ok(json!(library::list(&app.data_dir))),
        "save" => {
            let name = w.text("name");
            let linked = library::meta(app).map(|t| t.saved.clone()).filter(|s| !s.is_empty());
            match (name.is_empty(), linked) {
                (false, _) => library::save_as(app, name),
                (true, Some(_)) => library::save(app),
                // (one never saved is asked for a name first)
                (true, None) => return Ok(json!({"name": library::meta(app).map(|t| t.title.clone())})),
            }
        }
        "taken" => return Ok(json!(library::clean(w.text("name")).is_some_and(|n| library::exists(app, &n)))),
        "open_workflow" => {
            let (id, name) = (w.id("instance")?, w.text("name").to_owned());
            instances::enter(app, id);
            library::open(app, &name);
            instances::open(app, id);
        }
        "rename_workflow" => library::rename(app, w.text("name"), w.text("to")),
        "copy_workflow" => library::duplicate(app, w.text("name")),
        "delete_workflow" => library::remove(app, w.text("name")),
        "import_workflow" => {
            let path = PathBuf::from(w.text("path"));
            // (into the library; a picture that remembers one opens it)
            if library::add_file(app, &path).is_none() && !(app.open.is_some() && library::import(app, &path)) {
                return Err("不是工作流文件".into());
            }
        }
        "export" => {
            let (bytes, title) = match w.0["name"].as_str() {
                Some(n) => (std::fs::read(library::path_of(&app.data_dir, n)).map_err(|e| e.to_string())?, library::leaf(n).to_owned()),
                None => (graph::workflow_bytes(app).ok_or("没有打开的工作流")?.0, library::meta(app).map(|t| t.title.clone()).unwrap_or_default()),
            };
            let dir = app.temp_dir();
            std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
            let to = dir.join(format!("{}.json", crate::outputs::clean_part(&title)));
            std::fs::write(&to, bytes).map_err(|e| e.to_string())?;
            return Ok(json!(to));
        }
        // ---- files
        "assets" => return Ok(assets(app)),
        "add_asset" => return graph::import_file(&app.inputs_dir(), Path::new(w.text("path"))).map(|n| json!(n)),
        "delete_assets" => {
            for p in w.0["paths"].as_array().into_iter().flatten().filter_map(Value::as_str).map(Path::new) {
                // (of these two folders alone, whatever is asked)
                if p.starts_with(app.outputs_dir()) || p.starts_with(app.inputs_dir()) {
                    std::fs::remove_file(p).map_err(|e| e.to_string())?;
                }
            }
            crate::outputs::touch();
        }
        "origin" => return Ok(json!(crate::origin::read(Path::new(w.text("path"))).is_some())),
        "open_origin" => {
            if let Some(id) = w.0["instance"].as_u64() {
                instances::enter(app, id);
            }
            if app.open.is_none() || !library::import(app, Path::new(w.text("path"))) {
                return Err("这个文件里没有工作流".into());
            }
            app.home = false;
        }
        "look_at" => return look_at(w),
        "models" => return Ok(models(app)),
        // ---- the keys a login uses
        "ssh_keys" => {
            let own: Vec<String> = crate::far::keys()?.into_iter().map(|k| k.name).collect();
            return Ok(json!({"mine": crate::far::public_line("")?, "own": own}));
        }
        "ssh_line" => return crate::far::public_line(&format!("key:{}", w.text("name"))).map(|l| json!(l)),
        "add_ssh_key" => return crate::far::import_key(w.text("name"), w.text("text"), Some(w.text("passphrase")).filter(|p| !p.is_empty())).map(|n| json!(n)),
        "drop_ssh_key" => crate::far::remove_key(w.text("name"))?,
        "forget_machine" => crate::far::forget_host(app.draft.as_ref().ok_or("nothing is being made")?)?,
        // ---- the look
        "theme" => {
            app.saved.theme = w.text("to").to_owned();
            app.save();
        }
        "dark" => app.system_dark = w.flag("on"),
        "lang" => {
            app.saved.lang = w.text("to").to_owned();
            crate::i18n::set(crate::i18n::of_setting(&app.saved.lang));
            app.save();
        }
        "words" => return Ok(words()),
        "snap" => {
            app.saved.grid_snap = w.flag("on");
            app.save();
        }
        "colour" => {
            let c = w.text("used").to_owned();
            app.saved.colours.retain(|x| *x != c);
            app.saved.colours.insert(0, c);
            app.saved.colours.truncate(12);
            app.save();
        }
        "flush" => crate::app::flush_writes(),
        _ => return Err(format!("not known: {what}")),
    }
    OK
}

// ---------------------------------------------------------------- behind other apps, and back

/// The app goes behind others, and may be put to sleep there at any moment: all that is to be kept is written.
fn away(app: &mut App) {
    if app.open.is_some() {
        graph::save(app);
    }
    crate::app::flush_writes();
}

/// It is in front again. The connections there were are most likely dead without anybody having noticed: looked at now, and made anew at once.
fn back(app: &mut App) {
    if app.current().is_some_and(|i| i.conn.mode == Mode::Ssh) {
        std::thread::spawn(crate::phone::look_at_links);
    }
}

// ---------------------------------------------------------------- an instance being made

thread_local! {
    /// The instances that are on the machine looked at, as its backend lists them, and which look that was.
    static THERE: RefCell<Option<(u64, Vec<Value>)>> = const { RefCell::new(None) };
}

/// Asks the machine looked at which instances it has. (Any backend there lists all of them.)
fn there(app: &mut App) {
    let Some(d) = app.draft.clone().filter(ConnSettings::engine) else { return };
    let Some(Ok(p)) = &app.setup.probe else { return };
    let generation = app.setup.generation;
    if p.names.is_empty() || THERE.with_borrow(|t| t.as_ref().is_some_and(|t| t.0 == generation)) {
        return;
    }
    THERE.set(Some((generation, Vec::new())));
    let names = p.names.clone();
    app.spawn(move |task| {
        let list = names.iter().find_map(|n| {
            let s = ConnSettings { name: n.clone(), ..d.clone() };
            machine::backend_json(&s, &["ls"], Duration::from_secs(20)).ok()
        });
        let all: Vec<Value> = list.as_ref().and_then(|l| l["instances"].as_array()).cloned().unwrap_or_default();
        task.post(move |app| {
            if app.setup.generation == generation {
                THERE.set(Some((generation, all)));
                fluent::el::repaint();
            }
        });
    });
}

/// An instance that is on the machine already becomes one of this app's, too: nothing is made or changed there.
fn join(app: &mut App, name: &str) -> Done {
    let d = app.draft.clone().ok_or("nothing is being made")?;
    let shown = format!("{} · {name}", app.setup.host_label(&d));
    let args = String::new();
    let id = instances::add(app, shown, ConnSettings { name: name.to_owned(), args, ..d });
    connect::close(app);
    Ok(json!(id))
}

pub fn setup(app: &App) -> Value {
    let (Some(d), s) = (&app.draft, &app.setup) else { return Value::Null };
    let reach = |r: &Reach| match r {
        Reach::HostKey => "host_key",
        Reach::Auth => "auth",
        _ => "other",
    };
    let probe = match &s.probe {
        None => Value::Null,
        Some(Err(r)) => json!({"lacks": reach(r), "words": tr(&r.words(d.host.trim())), "password": *r == Reach::Auth && crate::far::takes_password(d), "fingerprint": matches!(r, Reach::HostKey).then(|| crate::far::host_key(d)).flatten().map(|k| k.fingerprint)}),
        Some(Ok(p)) => {
            let known = |name: &str| app.saved.instances.iter().any(|i| i.conn.name == name && i.conn.host.trim() == d.host.trim() && i.conn.ssh_options == d.ssh_options);
            let all: Vec<Value> = THERE.with_borrow(|t| {
                t.iter().filter(|t| t.0 == s.generation).flat_map(|t| &t.1).filter_map(|i| Some(json!({"name": i["name"].as_str()?, "version": i["version"], "runs": i["running"], "known": known(i["name"].as_str()?)}))).collect()
            });
            json!({"summary": p.summary(), "problems": p.problems().iter().map(|w| tr(w).to_string()).collect::<Vec<_>>(), "count": p.names.len(), "there": all})
        }
    };
    let picked = if app.editing.is_some() { s.target() } else { s.picked() };
    let module = picked.as_ref().and_then(|p| s.module_of(p));
    let modules: Vec<Value> = picked.as_ref().and_then(|p| s.module_options(p)).unwrap_or_default().iter().map(|m| json!({"id": m.info.id, "name": m.info.words(), "on": module.as_ref().is_some_and(|x| x.info.id == m.info.id)})).collect();
    let options: Vec<Value> = crate::options::GROUPS.iter().map(|(name, all)| json!({"name": tr(name), "all": all.iter().filter(|o| d.engine() || o.plain).map(|o| option(&d.args, o)).collect::<Vec<_>>()})).collect();
    json!({
        "editing": app.editing, "mode": if d.engine() { "ssh" } else { "none" }, "host": d.host, "home": d.home, "key": d.key, "busy": s.busy, "probe": probe,
        "error": s.error.as_ref().map(|e| tr(e).to_string()), "progress": s.progress, "moving": tr(s.moving),
        "reading": s.releases_busy, "no_releases": s.releases.as_ref().and_then(|r| r.as_ref().err()).map(|e| tr(e).to_string()),
        "offers": s.offers().iter().map(|o| json!({"version": o.version(), "label": tr(&o.label()), "about": tr(&o.about())})).collect::<Vec<_>>(),
        "version": picked.as_ref().map(Source::version), "modules": modules, "bytes": s.download_bytes(),
        "name": if app.editing.is_some() { app.draft_name.clone() } else if s.name_edited { s.new_name.clone() } else if d.engine() { s.default_name(d) } else { instances::fresh_name(app) },
        "dirs": s.model_dirs, "args": d.args, "options": options,
        "unsaved": app.editing.is_some() && machine::unsaved(app), "restarts": app.editing.is_some() && machine::restarts(app),
    })
}

fn option(line: &str, o: &crate::options::Opt) -> Value {
    use crate::options::Takes;
    let (kind, hint, of) = match o.takes {
        Takes::Nothing => ("switch", "", Vec::new()),
        Takes::Maybe(h) => ("maybe", h, Vec::new()),
        Takes::Value(h) => ("value", h, Vec::new()),
        Takes::One(of) => ("one", "", of.iter().map(|(v, l)| json!({"value": v, "label": tr(l)})).collect()),
    };
    json!({"flag": o.flag, "name": tr(o.name), "kind": kind, "hint": tr(hint), "of": of, "value": crate::options::value(line, o)})
}

/// The folders at a place of the machine being set: asked for in the background, told by what is said (`folders`).
fn folders(app: &mut App, w: &With) -> Done {
    let s = app.editing.and_then(|id| app.instance(id)).map(|i| i.conn.clone()).or_else(|| app.draft.clone()).ok_or("nothing is being made")?;
    let (path, asked) = (w.text("path").to_owned(), w.0["asked"].clone());
    app.spawn(move |_| {
        let l = machine::list_dir(&s, if path.is_empty() { "~" } else { &path }, true);
        crate::phone::say(match l {
            Ok(l) => json!({"folders": {"asked": asked, "path": l.shown(&l.path), "up": (l.path != "/").then(|| l.shown(&l.parent())), "denied": l.denied, "dirs": l.dirs.iter().map(|d| json!({"name": d, "path": l.shown(&l.child(d))})).collect::<Vec<_>>(), "files": l.files.iter().map(|(n, b)| json!({"name": n, "bytes": b})).collect::<Vec<_>>()}}),
            Err(e) => json!({"folders": {"asked": asked, "error": tr(&e)}}),
        });
    });
    OK
}

// ---------------------------------------------------------------- files

/// The files made here and put in, the newest first.
fn assets(app: &App) -> Value {
    let one = |made: bool| {
        move |a: crate::outputs::Asset| {
            let at = a.modified.duration_since(UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0);
            let kind = if a.video {
                "video"
            } else if a.audio {
                "audio"
            } else {
                a.kind.map_or("image", crate::graph::Ty::key)
            };
            (at, json!({"path": a.path, "value": a.value, "name": a.name, "kind": kind, "loads": graph::asset_kind(&a), "at": at, "made": made}))
        }
    };
    let mut all: Vec<(f64, Value)> = crate::outputs::assets(&app.outputs_dir(), true).into_iter().map(one(true)).chain(crate::outputs::assets(&app.inputs_dir(), false).into_iter().map(one(false))).collect();
    all.sort_by(|a, b| b.0.total_cmp(&a.0));
    all.into_iter().map(|a| a.1).collect()
}

/// A picture of a file only this app draws (a 3D model, a motion, notes, a page …), from where one looks at it. In a file, as it may take a while: it is
/// made in the background and told by what is said (`looked`).
fn look_at(w: &With) -> Done {
    let (path, side, asked) = (PathBuf::from(w.text("path")), w.num("side") as u32, w.0["asked"].clone());
    let view = crate::mesh::raster::View { yaw: w.num("yaw"), pitch: w.num("pitch"), ..crate::look::first(crate::outputs::kind_of_file(&path).unwrap_or(graph::Ty::File)) };
    std::thread::spawn(move || {
        let ty = crate::outputs::played(&path).or_else(|| crate::outputs::kind_of_file(&path)).unwrap_or(graph::Ty::File);
        let made = crate::look::still(ty, &path, &view, side);
        crate::phone::say(json!({"looked": {"asked": asked, "file": made}}));
    });
    OK
}

/// The open instance's model files, as its backend lists them.
fn models(app: &App) -> Value {
    let lists = &graph::library::active().files;
    let all: Vec<Value> = lists
        .iter()
        .map(|f| {
            let files: Vec<Value> = app.conn.models[f.list].as_array().into_iter().flatten().filter(|m| f.has(m)).map(|m| json!({"name": m["name"], "about": tr(&conn::entry_words(m)), "bytes": m["bytes"], "wrong": !m["error"].is_null()})).collect();
            json!({"list": f.list, "name": tr(f.name), "files": files})
        })
        .filter(|l| l["files"].as_array().is_some_and(|f| !f.is_empty()))
        .collect();
    json!({"known": app.conn.models.is_object(), "lists": all})
}

// ---------------------------------------------------------------- words

/// Every text of the interface in the language it is in, by the Chinese one it is written as in the source.
fn words() -> Value {
    json!({"speaks": crate::i18n::lang().code(), "words": crate::i18n::all()})
}
