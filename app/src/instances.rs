//! Instances and their tabs: opening one (its backend starts there; the one open before closes and stops), closing,
//! adding and deleting them; a tab's switching, opening, closing (its file moves aside, ⌘⇧T brings it back) and
//! renaming.

use fluent::el::repaint;

use crate::app::{App, Instance, Place, TabMeta};
use crate::conn::{self, ConnSettings};
use crate::graph::{self, Graph};

/// Shows an instance, opening it (its backend starts, the app connects) when it is not the one open; the one open
/// before closes and stops on its machine. One with no workflow open gets an empty one.
pub fn open(app: &mut App, id: u64) {
    enter(app, id);
    if app.current().is_some_and(|i| i.tabs.is_empty()) {
        new_tab(app);
    }
}

/// The same where a workflow is put into it right after: none open is none.
pub fn enter(app: &mut App, id: u64) {
    app.home = false;
    if app.open != Some(id) {
        if app.open.is_some() {
            let ours = conn::ours(app);
            app.close_instance(ours);
        }
        app.load_instance(id);
        conn::connect(app);
    }
    repaint();
}

/// Closes the open instance (its runs stop, it stops on its machine) and shows the instances.
pub fn close(app: &mut App) {
    if app.open.is_some() {
        app.close_instance(true);
    }
    app.home = true;
    app.place = Place::Instances;
    app.recheck_releases();
    repaint();
}

/// Stops the open instance on its machine for a change to how it runs; its workflows stay open. `conn::connect` starts it again.
pub fn pause(app: &mut App) {
    app.stop_runs();
    let Some(s) = app.conn_settings() else { return };
    conn::shutdown(app);
    app.conn = Default::default();
    conn::stop_instance(s);
    repaint();
}

/// Puts an instance next to another one in the list (`after` it, or before).
pub fn put(app: &mut App, id: u64, next: u64, after: bool) {
    let all = &mut app.saved.instances;
    let Some(from) = all.iter().position(|i| i.id == id).filter(|_| id != next) else { return };
    let one = all.remove(from);
    let at = all.iter().position(|i| i.id == next).map_or(from, |k| k + usize::from(after));
    all.insert(at, one);
    app.save();
    repaint();
}

/// Moves an instance by one place in the list.
pub fn nudge(app: &mut App, id: u64, down: bool) {
    let all = &app.saved.instances;
    let next = all.iter().position(|i| i.id == id).and_then(|k| all.get(if down { k + 1 } else { k.checked_sub(1)? })).map(|i| i.id);
    if let Some(next) = next {
        put(app, id, next, down);
    }
}

/// Shows the home screen, at the page it was left at; the open instance stays open behind it.
pub fn home(app: &mut App) {
    app.home = true;
    app.recheck_releases();
    repaint();
}

/// The name of a new instance given none: 实例 2, a number no other has.
pub fn fresh_name(app: &App) -> String {
    let all = &app.saved.instances;
    (all.len() + 1..).map(|n| crate::i18n::tr(&format!("实例 {n}")).to_string()).find(|n| all.iter().all(|i| i.name != *n)).unwrap_or_default()
}

/// A new instance with these settings and one empty tab.
pub fn add(app: &mut App, name: String, mut conn: ConnSettings) -> u64 {
    let id = app.new_id();
    conn.identify(&app.data_dir, id);
    let tab = app.new_id();
    let name = if name.trim().is_empty() { fresh_name(app) } else { name.trim().to_owned() };
    app.saved.instances.push(Instance { id, name, conn, tabs: vec![TabMeta { id: tab, title: "工作流".into(), saved: String::new(), saved_mark: 0 }], active_tab: tab, closed: Vec::new(), nodes: String::new(), model_dirs: Vec::new() });
    app.save();
    repaint();
    id
}

/// Deletes an instance: it closes if open, the instance goes from its machine (`rm` by its own backend: stopped, its
/// settings and its backend there deleted), its workflows from here (the pictures they used stay under `inputs/`).
pub fn delete(app: &mut App, id: u64) {
    let Some(i) = app.saved.instances.iter().position(|x| x.id == id) else {
        return;
    };
    let inst = app.saved.instances.remove(i);
    if app.open == Some(id) {
        // (gone from the settings: its workflows are not written; `rm` stops it)
        app.close_instance(false);
        app.home = true;
    }
    if !app.demo {
        crate::conn::remove_instance(inst.conn.clone());
    }
    crate::app::flush_writes();
    for t in inst.tabs.iter().chain(&inst.closed) {
        graph::delete_tab_file(&app.data_dir, id, t.id);
    }
    let _ = std::fs::remove_dir_all(app.data_dir.join("workflows").join(id.to_string()).join(".closed"));
    let _ = std::fs::remove_dir(app.data_dir.join("workflows").join(id.to_string()));
    #[cfg(not(target_family = "wasm"))]
    if !inst.conn.has_backend() && inst.conn.plugins_directory().is_none() {
        // Only remove a directory assigned by identify(). A user override can be shared.
        let mut managed = ConnSettings::no_engine();
        managed.identify(&app.data_dir, id);
        if inst.conn.name == managed.name {
            let _ = std::fs::remove_dir_all(crate::local::home(&inst.conn).join("plugins").join(&managed.name));
        }
    }
    if inst.conn.mode == conn::Mode::Ssh {
        let _ = std::fs::remove_dir_all(app.data_dir.join("plugins").join(id.to_string()));
    }
    app.saved.plugins.retain(|e| e.instance != id);
    app.save();
    repaint();
}

fn set_active(app: &mut App, tab: u64) {
    if let Some(id) = app.open
        && let Some(inst) = app.instance_mut(id)
    {
        inst.active_tab = tab;
    }
    app.save();
}

/// Brings a tab of the open instance into view.
pub fn switch_tab(app: &mut App, tab: u64) {
    if app.graph.tab == tab || !app.parked.contains_key(&tab) {
        return;
    }
    graph::close_editor(app);
    {
        let g = &mut app.graph;
        (g.menu, g.search, g.combo, g.typing) = (None, None, None, None);
        g.drag = graph::Drag::None;
    }
    graph::save(app);
    let Some(mut next) = app.parked.remove(&tab) else {
        return;
    };
    std::mem::swap(&mut app.graph, &mut next);
    // (none was open: nothing to park)
    if next.tab != 0 {
        app.parked.insert(next.tab, next);
    }
    set_active(app, tab);
    repaint();
}

/// A new empty tab, in view.
pub fn new_tab(app: &mut App) {
    let Some(inst_id) = app.open else {
        return;
    };
    let tab = app.new_id();
    let n = app.current().map(|i| i.tabs.len() + 1).unwrap_or(1);
    if let Some(inst) = app.instance_mut(inst_id) {
        inst.tabs.push(TabMeta { id: tab, title: format!("工作流 {n}"), saved: String::new(), saved_mark: 0 });
    }
    let g = Graph::new(tab, inst_id);
    app.parked.insert(tab, g);
    switch_tab(app, tab);
    app.home = false;
    graph::save(app);
}

/// Closes a tab: its run stops, its file moves aside. With the last one closed the instance's page is in view. (A page in a browser has
/// no such page: an empty tab.)
pub fn close_tab(app: &mut App, tab: u64) {
    let Some(inst_id) = app.open else {
        return;
    };
    let Some(meta) = app.current().and_then(|i| i.tabs.iter().find(|t| t.id == tab).cloned()) else {
        return;
    };
    if app.graph.tab == tab {
        let tabs: Vec<u64> = app.current().map(|i| i.tabs.iter().map(|t| t.id).collect()).unwrap_or_default();
        let at = tabs.iter().position(|t| *t == tab).unwrap_or(0);
        match tabs.get(at + 1).or_else(|| at.checked_sub(1).and_then(|k| tabs.get(k))) {
            Some(&other) => switch_tab(app, other),
            None if cfg!(target_family = "wasm") => new_tab(app),
            None => {}
        }
    }
    app.in_tab(tab, |app| {
        graph::close_editor(app);
        graph::stop(app);
        graph::save(app);
    });
    let last = app.graph.tab == tab;
    if let Some(g) = if last { Some(std::mem::take(&mut app.graph)) } else { app.parked.remove(&tab) } {
        for n in g.nodes {
            graph::release_node(app, n);
        }
    }
    // (after the saves asked for above)
    graph::trash_tab_file(&app.data_dir, inst_id, tab);
    if let Some(inst) = app.instance_mut(inst_id) {
        inst.tabs.retain(|t| t.id != tab);
        inst.closed.retain(|t| t.id != tab);
        inst.closed.push(meta);
        if inst.closed.len() > 20 {
            inst.closed.remove(0);
        }
    }
    if last {
        crate::ui::home::pick(inst_id);
        home(app);
        app.place = Place::Instances;
    }
    app.save();
    repaint();
}

/// Brings back the tab closed last.
pub fn reopen_tab(app: &mut App) {
    let Some(inst_id) = app.open else {
        return;
    };
    let Some(meta) = app.instance_mut(inst_id).and_then(|i| i.closed.pop()) else {
        return;
    };
    let dir = &app.data_dir;
    // (its file was moved aside by the writer: once that is done, back)
    crate::app::flush_writes();
    let _ = std::fs::rename(graph::closed_path(dir, inst_id, meta.id), graph::tab_path(dir, inst_id, meta.id));
    let g = graph::load_tab(app, inst_id, meta.id);
    if let Some(inst) = app.instance_mut(inst_id) {
        inst.tabs.push(meta.clone());
    }
    app.parked.insert(meta.id, g);
    switch_tab(app, meta.id);
    app.home = false;
}

pub fn rename_tab(app: &mut App, tab: u64, title: String) {
    let Some(inst_id) = app.open else {
        return;
    };
    if let Some(t) = app.instance_mut(inst_id).and_then(|i| i.tabs.iter_mut().find(|t| t.id == tab))
        && !title.trim().is_empty()
    {
        t.title = title.trim().to_owned();
    }
    app.save();
    repaint();
}

/// Moves a tab one place left (-1) or right (+1).
pub fn move_tab(app: &mut App, tab: u64, by: i64) {
    let Some(inst_id) = app.open else {
        return;
    };
    if let Some(inst) = app.instance_mut(inst_id)
        && let Some(at) = inst.tabs.iter().position(|t| t.id == tab)
    {
        let to = at as i64 + by;
        if to >= 0 && (to as usize) < inst.tabs.len() {
            inst.tabs.swap(at, to as usize);
        }
    }
    app.save();
    repaint();
}

/// The open instance's tabs, in order, with whether each is running or has runs queued.
pub fn tabs(app: &App) -> Vec<(TabMeta, bool, usize)> {
    let Some(inst) = app.current() else {
        return Vec::new();
    };
    inst.tabs
        .iter()
        .map(|t| {
            let g = if app.graph.tab == t.id { Some(&app.graph) } else { app.parked.get(&t.id) };
            (t.clone(), g.is_some_and(|g| g.run.is_some()), g.map(|g| g.queue.len()).unwrap_or(0))
        })
        .collect()
}
