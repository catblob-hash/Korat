//! Saved workflows: the library, one folder of workflow files for every instance (`library/` in the app's folder; a
//! name with "/" is in a sub-folder). A tab saved there stays linked to its name, ⌘S writes it again; opening one
//! brings a copy into a new tab (or the tab of it already open).

use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use fluent::el::{repaint, use_state};

use crate::app::{App, Dialog, TabMeta};
use crate::graph;
use crate::instances;

pub fn dir(data_dir: &Path) -> PathBuf {
    data_dir.join("library")
}

fn path_of(data_dir: &Path, name: &str) -> PathBuf {
    dir(data_dir).join(format!("{name}.json"))
}

/// A name typed, made a file's: trimmed, the characters files cannot have replaced, empty and dot parts dropped (None:
/// nothing left).
pub fn clean(name: &str) -> Option<String> {
    let name = name.trim();
    let name = name.strip_suffix(".json").unwrap_or(name);
    let parts: Vec<String> = name
        .split(['/', '\\'])
        .map(|p| p.chars().map(|c| if matches!(c, ':' | '*' | '?' | '"' | '<' | '>' | '|') || c.is_control() { '_' } else { c }).collect::<String>())
        .map(|p| p.trim().trim_matches('.').trim().to_owned())
        .filter(|p| !p.is_empty())
        .collect();
    (!parts.is_empty()).then(|| parts.join("/"))
}

/// A saved workflow's own name (without its folder).
pub fn leaf(name: &str) -> &str {
    name.rsplit('/').next().unwrap_or(name)
}

thread_local! {
    static LIST: RefCell<Option<(Instant, PathBuf, Vec<String>)>> = const { RefCell::new(None) };
}

/// The saved workflows' names, sorted (read again every few seconds: another window may have saved one).
pub fn list(data_dir: &Path) -> Vec<String> {
    LIST.with(|l| {
        let mut l = l.borrow_mut();
        if let Some((at, d, v)) = &*l
            && d == data_dir
            && at.elapsed() < Duration::from_secs(3)
        {
            return v.clone();
        }
        let mut v = Vec::new();
        walk(&dir(data_dir), "", &mut v);
        v.sort_by_key(|n| n.to_lowercase());
        *l = Some((Instant::now(), data_dir.to_owned(), v.clone()));
        v
    })
}

fn forget() {
    LIST.with(|l| *l.borrow_mut() = None);
}

fn walk(at: &Path, prefix: &str, out: &mut Vec<String>) {
    let Ok(rd) = std::fs::read_dir(at) else { return };
    for e in rd.flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        if name.starts_with('.') {
            continue;
        }
        let path = e.path();
        if path.is_dir() {
            walk(&path, &format!("{prefix}{name}/"), out);
        } else if let Some(stem) = name.strip_suffix(".json") {
            out.push(format!("{prefix}{stem}"));
        }
    }
}

pub fn exists(app: &App, name: &str) -> bool {
    path_of(&app.data_dir, name).is_file()
}

fn meta_mut(app: &mut App, tab: u64) -> Option<&mut TabMeta> {
    let id = app.open?;
    app.instance_mut(id)?.tabs.iter_mut().find(|t| t.id == tab)
}

/// The tab in view's entry.
pub fn meta(app: &App) -> Option<&TabMeta> {
    app.current()?.tabs.iter().find(|t| t.id == app.graph.tab)
}

/// Whether a tab of a saved workflow was changed since it was saved (or opened).
pub fn changed(app: &App, t: &TabMeta) -> bool {
    if t.saved.is_empty() {
        return false;
    }
    let g = if app.graph.tab == t.id { Some(&app.graph) } else { app.parked.get(&t.id) };
    g.is_some_and(|g| g.history.mark() != t.saved_mark)
}

/// Saves the tab in view as `name` (overwriting one of that name): the tab is that workflow from then on.
pub fn save_as(app: &mut App, name: &str) {
    let Some(name) = clean(name) else { return };
    let Some((bytes, masks)) = graph::workflow_bytes(app) else { return };
    if !app.demo {
        crate::app::write_later(path_of(&app.data_dir, &name), bytes, masks);
        crate::app::flush_writes();
    }
    forget();
    let mark = graph::mark_of(&app.graph);
    let tab = app.graph.tab;
    if let Some(t) = meta_mut(app, tab) {
        t.title = leaf(&name).to_owned();
        (t.saved, t.saved_mark) = (name, mark);
    }
    app.save();
    repaint();
}

/// ⌘S: the tab in view written to its saved workflow again; one not saved yet asks for a name.
pub fn save(app: &mut App) {
    match meta(app).map(|t| t.saved.clone()).filter(|s| !s.is_empty()) {
        Some(name) => save_as(app, &name),
        None => ask_name(app, None),
    }
}

/// What the name dialog names: the tab in view, to be saved (None), or a saved workflow, to be renamed.
pub fn naming() -> fluent::el::Local<Option<Option<String>>> {
    use_state("korat-wf-naming", || None)
}

/// The name typed into the dialog.
pub fn name_typed() -> fluent::el::Local<String> {
    use_state("korat-wf-name", String::new)
}

/// Asks for a name: to save the tab in view as (None), or for a saved workflow (`Some(name)`).
pub fn ask_name(app: &mut App, renaming: Option<String>) {
    let start = match &renaming {
        Some(name) => name.clone(),
        None => meta(app).map(|t| if t.saved.is_empty() { t.title.clone() } else { t.saved.clone() }).unwrap_or_default(),
    };
    name_typed().set(start);
    naming().set(Some(renaming));
    app.dialog = Some(Dialog::WorkflowName);
    repaint();
}

pub fn close_dialog(app: &mut App) {
    naming().set(None);
    if app.dialog == Some(Dialog::WorkflowName) {
        app.dialog = None;
    }
    repaint();
}

/// The dialog's answer.
pub fn name_done(app: &mut App) {
    let typed = name_typed().get();
    match naming().get() {
        Some(None) => save_as(app, &typed),
        Some(Some(from)) => rename(app, &from, &typed),
        None => {}
    }
    close_dialog(app);
}

/// Renames a saved workflow (its tabs, in every instance, follow).
pub fn rename(app: &mut App, from: &str, to: &str) {
    let Some(to) = clean(to) else { return };
    if to == from || exists(app, &to) {
        return;
    }
    crate::app::flush_writes();
    let dest = path_of(&app.data_dir, &to);
    if let Some(d) = dest.parent() {
        let _ = std::fs::create_dir_all(d);
    }
    if std::fs::rename(path_of(&app.data_dir, from), &dest).is_err() {
        return;
    }
    remove_empty_dirs(app, from);
    forget();
    for inst in &mut app.saved.instances {
        for t in inst.tabs.iter_mut().chain(inst.closed.iter_mut()).filter(|t| t.saved == from) {
            if t.title == leaf(from) {
                t.title = leaf(&to).to_owned();
            }
            t.saved = to.clone();
        }
    }
    app.save();
    repaint();
}

/// Moves a saved workflow to the bin; its tabs stay, unlinked.
pub fn remove(app: &mut App, name: &str) {
    crate::app::flush_writes();
    if crate::outputs::to_trash(&path_of(&app.data_dir, name)).is_err() {
        return;
    }
    remove_empty_dirs(app, name);
    forget();
    for inst in &mut app.saved.instances {
        for t in inst.tabs.iter_mut().chain(inst.closed.iter_mut()).filter(|t| t.saved == name) {
            (t.saved, t.saved_mark) = (String::new(), 0);
        }
    }
    app.save();
    repaint();
}

/// The folders a workflow was in, gone when nothing else is in them.
fn remove_empty_dirs(app: &App, name: &str) {
    let root = dir(&app.data_dir);
    let mut at = path_of(&app.data_dir, name);
    while let Some(d) = at.parent().map(Path::to_path_buf) {
        if d == root || !d.starts_with(&root) || std::fs::remove_dir(&d).is_err() {
            break;
        }
        at = d;
    }
}

/// Opens a saved workflow: the tab of it already open, else a copy in a new tab.
pub fn open(app: &mut App, name: &str) {
    if let Some(t) = app.current().and_then(|i| i.tabs.iter().find(|t| t.saved == name)).map(|t| t.id) {
        instances::switch_tab(app, t);
        return;
    }
    let Ok(bytes) = std::fs::read(path_of(&app.data_dir, name)) else { return };
    open_bytes(app, bytes, leaf(name).to_owned(), name.to_owned());
}

/// A workflow file from anywhere, into a new tab (not linked to the library).
pub fn import(app: &mut App, path: &Path) -> bool {
    let Ok(bytes) = std::fs::read(path) else { return false };
    if !graph::is_workflow(&bytes) {
        return false;
    }
    let title = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "工作流".into());
    open_bytes(app, bytes, title, String::new());
    true
}

fn open_bytes(app: &mut App, bytes: Vec<u8>, title: String, saved: String) {
    let Some(inst_id) = app.open else { return };
    let tab = app.new_id();
    // (the new tab's file first: after the writes asked for so far)
    crate::app::flush_writes();
    let path = graph::tab_path(&app.data_dir, inst_id, tab);
    if let Some(d) = path.parent() {
        let _ = std::fs::create_dir_all(d);
    }
    if std::fs::write(&path, &bytes).is_err() {
        return;
    }
    let g = graph::load_tab(app, inst_id, tab, None);
    let saved_mark = if saved.is_empty() { 0 } else { graph::mark_of(&g) };
    if let Some(inst) = app.instance_mut(inst_id) {
        inst.tabs.push(TabMeta { id: tab, title, saved, saved_mark });
    }
    app.parked.insert(tab, g);
    instances::switch_tab(app, tab);
    app.save();
}

/// Writes the tab in view to a file picked (a copy: the tab stays as it is).
pub fn export(app: &mut App) {
    let Some((bytes, _)) = graph::workflow_bytes(app) else { return };
    let name = format!("{}.json", meta(app).map(|t| t.title.clone()).unwrap_or_else(|| "工作流".into()));
    app.spawn(move |_| {
        if let Some(path) = rfd::FileDialog::new().add_filter("工作流", &["json"]).set_file_name(&name).save_file() {
            let _ = std::fs::write(path, bytes);
        }
    });
}

/// Picks a workflow file to open in a new tab.
pub fn pick_import(app: &mut App) {
    app.spawn(move |task| {
        if let Some(path) = rfd::FileDialog::new().add_filter("工作流", &["json"]).pick_file() {
            task.post(move |app| {
                if !import(app, &path) {
                    app.graph.note = Some("不是工作流文件".into());
                    repaint();
                }
            });
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_become_file_names() {
        assert_eq!(clean("  海报  ").as_deref(), Some("海报"));
        assert_eq!(clean("a/b c/d.json").as_deref(), Some("a/b c/d"));
        assert_eq!(clean("../../etc/x").as_deref(), Some("etc/x"));
        assert_eq!(clean("a:b*c?").as_deref(), Some("a_b_c_"));
        assert_eq!(clean(" / .. / "), None);
        assert_eq!(leaf("a/b/海报"), "海报");
    }

    /// A tab saved is linked to its name (changed after a change, not after ⌘S), follows a rename, and opens
    /// into a new tab from the library.
    #[test]
    fn a_tab_saved_is_linked_renamed_and_opened_again() {
        let dir = std::env::temp_dir().join(format!("korat-library-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut app = App::new(dir.clone(), std::sync::Arc::new(|| {}));
        let inst = instances::add(&mut app, "t".into(), crate::conn::ConnSettings::default());
        let tab = app.instance(inst).unwrap().tabs[0].id;
        app.open = Some(inst);
        app.graph = graph::Graph::new(tab, inst);
        let a = app.graph.add(graph::Op::Adjust, 0.0, 0.0);
        graph::save(&app);
        graph::settle(&mut app.graph);
        save_as(&mut app, " a/海报 ");
        assert_eq!(list(&app.data_dir), vec!["a/海报".to_owned()]);
        let m = meta(&app).unwrap().clone();
        assert_eq!((m.title.as_str(), m.saved.as_str()), ("海报", "a/海报"));
        assert!(!changed(&app, &m));
        app.graph.node_mut(a).unwrap().x = 40.0;
        graph::save(&app);
        graph::settle(&mut app.graph);
        assert!(changed(&app, &meta(&app).unwrap().clone()));
        save(&mut app);
        graph::settle(&mut app.graph);
        assert!(!changed(&app, &meta(&app).unwrap().clone()));
        // renamed: the file, its emptied folder, the tab's link and title
        rename(&mut app, "a/海报", "海报 2");
        assert_eq!(list(&app.data_dir), vec!["海报 2".to_owned()]);
        assert!(!dir.join("library").join("a").exists());
        assert_eq!(meta(&app).map(|m| (m.title.clone(), m.saved.clone())), Some(("海报 2".into(), "海报 2".into())));
        // opened again while its tab is open: that tab; unlinked, a new tab with a copy
        open(&mut app, "海报 2");
        assert_eq!(app.graph.tab, tab);
        app.instance_mut(inst).unwrap().tabs[0].saved.clear();
        open(&mut app, "海报 2");
        assert_ne!(app.graph.tab, tab);
        assert_eq!(app.graph.node(a).map(|n| (n.op, n.x)), Some((graph::Op::Adjust, 40.0)));
        let m = meta(&app).unwrap().clone();
        assert_eq!(m.saved, "海报 2");
        assert!(!changed(&app, &m));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
