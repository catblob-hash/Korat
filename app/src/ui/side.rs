//! The left side, as ComfyUI's: a rail of panels (Workflows, Models, Nodes, Media) and the one open, floating over the canvas
//! (the canvas keeps its room).

use std::collections::{BTreeMap, HashSet};
use std::rc::Rc;

use super::el::*;
use fluent::theme::*;
use fluent::{Key, KeyPress};
use serde_json::{Value, json};

use super::assets;
use super::flow::{matches_query, op_icon, ty_color};
use super::widgets::{E, fade_line, spinner, svg_tool, tool};
use crate::app::App;
use crate::brand::palette;
use crate::graph::{self, Op};
use crate::i18n::many;
use crate::library;

pub const RAIL_W: f32 = 40.0;
const PANEL_W: f32 = 300.0;
const FLOAT: &str = "korat-side-float";

/// Whether a point of the window is on the open panel (the canvas under it takes no pointer and no wheel there).
pub fn over_panel(x: f32, y: f32) -> bool {
    rect_of(FLOAT).is_some_and(|r| r.contains(x, y))
}

/// How much of the canvas's left the open panel takes (what the canvas puts at its top left goes beside it).
pub fn left_taken(app: &App) -> f32 {
    if panels(app).any(|(k, ..)| app.saved.side == k) { PANEL_W } else { 0.0 }
}
const ROW_H: f32 = 28.0;

/// The panels: (key, icon, name).
const PANELS: [(&str, &str, &str); 4] = [("workflows", "Workflow", "工作流"), ("models", "Box", "模型"), ("nodes", "Blocks", "节点"), ("media", "Images", "媒体")];

/// Those the open instance has: with no engine there are no models.
fn panels(app: &App) -> impl Iterator<Item = (&'static str, &'static str, &'static str)> + use<> {
    let engine = app.engine();
    PANELS.into_iter().filter(move |(key, ..)| engine || *key != "models")
}

fn toggle(app: &mut App, key: &str) {
    if app.saved.side == key {
        app.saved.side.clear();
    } else {
        app.saved.side = key.to_owned();
    }
    app.save();
    repaint();
}

pub fn close(app: &mut App) {
    app.saved.side.clear();
    app.save();
    repaint();
}

fn rail_frame() -> E {
    col().key("korat-rail").w(RAIL_W).h_full().shrink0().items_center().gap(2.0).pt(6.0).pb(6.0).border_right(theme().divider)
}

/// A button of the rail that puts a panel up (`on`: it is up).
fn rail_button(key: &'static str, ic: &'static str, name: String, on: bool) -> E {
    let t = theme();
    row()
        .key(("korat-rail", key))
        .size(32.0, 32.0)
        .center()
        .radius(CORNER)
        .when(on, |e| e.bg(t.accent))
        .when(!on, |e| e.hover_bg(t.subtle_hover).press_bg(t.subtle_pressed))
        .role(Role::Button)
        .aria_pressed(on)
        .tip(name)
        .child(icon(ic, 17.0).color(if on { t.text_on_accent } else { t.text_secondary }))
}

/// The canvas's rail (only a workflow's canvas has one): a button per panel.
pub fn rail(app: &App) -> E {
    let mut r = rail_frame();
    for (key, ic, name) in panels(app) {
        r = r.child(rail_button(key, ic, many(name).to_string(), app.saved.side == key).on_click(move |app: &mut App| toggle(app, key)));
    }
    r
}

/// The panel open, over the canvas along its left edge, a line between them (None: none).
pub fn panel(app: &mut App) -> Option<E> {
    let t = theme();
    let body = match app.saved.side.as_str() {
        "workflows" => workflows(app),
        "models" if app.engine() => models(app),
        "nodes" => nodes(app),
        "media" => assets::panel(app),
        _ => return None,
    };
    Some(div().key(FLOAT).absolute().left(0.0).top(0.0).bottom(0.0).w(PANEL_W).bg(palette().ground).border_right(t.divider).clip().on_click(|_: &mut App| {}).child(body))
}

/// A panel: its name and tools on top, a search box, what it lists.
fn frame(key: &'static str, title: &'static str, tools: Vec<E>, query: Option<E>, body: E) -> E {
    let t = theme();
    let mut head = row().w_full().h(36.0).pl(12.0).pr(6.0).gap(2.0).items_center().shrink0().child(raw_text(many(title)).ty(BODY_STRONG).color(t.text_primary).flex1().min_w(0.0));
    for tl in tools {
        head = head.child(tl);
    }
    head = head.child(tool((key, "close"), "X", "关闭", 26.0, 12.0).on_click(close));
    let mut p = col().key(key).w_full().h_full().child(head);
    if let Some(q) = query {
        p = p.child(div().w_full().px(10.0).pb(8.0).shrink0().child(q));
    }
    p.child(col().w_full().flex1().min_h(0.0).scroll_y().px(6.0).pb(10.0).child(body))
}

/// A search box (`key`'s words in a state of the same key).
fn search_box(key: &'static str) -> (E, String) {
    let t = theme();
    let q = use_state(key, String::new);
    let words = q.get();
    let set = q.clone();
    let clear = q.clone();
    let f = field::<App>(key, words.clone())
        .ty(BODY_SMALL)
        .bare()
        .on_change(move |_, v| {
            set.set(v);
            repaint();
        })
        .on_key(move |_, k: &KeyPress| {
            if k.key == Key::Escape {
                clear.set(String::new());
                repaint();
                return true;
            }
            false
        })
        .build();
    let b = row().w_full().h(32.0).px(10.0).gap(8.0).items_center().radius(CORNER).bg(t.control_fill).field_box(false).child(icon("Search", 13.0).color(t.text_tertiary)).child(div().flex1().min_w(0.0).child(f));
    (b, words.trim().to_lowercase())
}

/// A folder of a list: its name, open or shut (shut ones in `shut`).
fn folder_row(key: impl std::hash::Hash, name: &str, depth: usize, open: bool, shut: Local<HashSet<String>>, id: String) -> E {
    let t = theme();
    row()
        .key(key)
        .w_full()
        .h(ROW_H)
        .pl(6.0 + depth as f32 * 14.0)
        .pr(6.0)
        .gap(6.0)
        .items_center()
        .radius(6.0)
        .hover_bg(t.subtle_hover)
        .role(Role::Button)
        .aria_expanded(open)
        .child(icon("ChevronRight", 12.0).color(t.text_tertiary).rotate(if open { 90.0 } else { 0.0 }))
        .child(text(name.to_owned()).ty(CAPTION_STRONG).color(t.text_secondary).nowrap().ellipsis().min_w(0.0))
        .on_click(move |_: &mut App| {
            shut.update(|s| {
                if !s.remove(&id) {
                    s.insert(id.clone());
                }
            });
            repaint();
        })
}

/// A row of a list.
fn item_row(key: impl std::hash::Hash, ic: E, name: String, depth: usize) -> E {
    let t = theme();
    row()
        .key(key)
        .w_full()
        .h(ROW_H)
        .pl(10.0 + depth as f32 * 14.0)
        .pr(6.0)
        .gap(8.0)
        .items_center()
        .radius(6.0)
        .hover_bg(t.subtle_hover)
        .role(Role::Button)
        .child(ic)
        .child(text(name).ty(BODY_SMALL).color(t.text_primary).nowrap().ellipsis().flex1().min_w(0.0))
}

/// ... of a model: what is said of its being compressed is never cut off with its name.
fn model_row(key: impl std::hash::Hash, ic: E, name: String, compressed: bool) -> E {
    let t = theme();
    let named = marked_name(text(name).ty(BODY_SMALL).color(t.text_primary), compressed, t.text_primary);
    row().key(key).w_full().h(ROW_H).pl(24.0).pr(6.0).gap(8.0).items_center().radius(6.0).hover_bg(t.subtle_hover).role(Role::Button).child(ic).child(named)
}

/// A model's name, as long as there is room for, and what stands behind it.
fn marked_name(name: E, compressed: bool, color: fluent::Color) -> E {
    let name = name.nowrap().ellipsis().min_w(0.0);
    if !compressed {
        return name.flex1();
    }
    row().flex1().min_w(0.0).items_center().child(name).child(raw_text(crate::compress::mark()).ty(BODY_SMALL).color(color).nowrap().shrink0())
}

// ---------------------------------------------------------------- Workflows

type WfMenu = Option<(String, f32, f32)>;

fn workflows(app: &mut App) -> E {
    let t = theme();
    let (q_box, q) = search_box("korat-side-wf-q");
    let hit = |s: &str| q.is_empty() || s.to_lowercase().contains(&q);
    let mut body = col().w_full().gap(1.0);
    // (the saved ones alone: those open are the tabs over the canvas)
    let all = library::list(&app.data_dir);
    let (made, shut) = (library::made_groups(), use_state("korat-side-wf-shut", HashSet::<String>::new));
    if all.is_empty() && made.is_empty() {
        body = body.child(row().px(6.0).py(4.0).child(text("没有保存的工作流").ty(CAPTION).color(t.text_tertiary)));
    }
    let names: Vec<String> = all.into_iter().filter(|n| hit(n)).collect();
    if !names.is_empty() {
        let linked: HashSet<String> = app.current().map(|i| i.tabs.iter().map(|t| t.saved.clone()).collect()).unwrap_or_default();
        let mut tree = Tree::default();
        for n in &names {
            tree.put(n);
        }
        body = body.child(library_tree(&tree, "", 0, &linked, &shut, !q.is_empty()));
    }
    // (those that came with the nodes, under the user's own)
    for (group, all) in made {
        let id = format!("{group}:");
        let open = !q.is_empty() || !shut.get().contains(&id);
        let rows: Vec<E> = all
            .into_iter()
            .filter(|(_, w)| hit(&crate::i18n::tr(w.title)) || hit(&crate::i18n::tr(w.about)))
            .map(|(name, w)| {
                let ic = icon("File", 13.0).color(t.text_tertiary);
                item_row(("korat-side-wf", name.clone()), ic, crate::i18n::tr(w.title).to_string(), 1).tip(crate::i18n::tr(w.about).to_string()).on_click(move |app: &mut App| library::open(app, &name))
            })
            .collect();
        if !rows.is_empty() {
            body = body.child(folder_row(("korat-side-wf-dir", id.clone()), &crate::i18n::tr(group), 0, open, shut.clone(), id)).children(if open { rows } else { Vec::new() });
        }
    }
    let tools = vec![tool("korat-side-wf-import", "FolderOpen", "打开文件", 26.0, 13.0).on_click(library::pick_import), svg_tool("korat-side-wf-save", "Save", "保存（⌘S）", 26.0, 13.0, false).on_click(library::save)];
    let mut p = frame("korat-side-workflows", "工作流", tools, Some(q_box), body);
    if let Some(m) = wf_menu(app, library::open) {
        p = p.child(m);
    }
    p
}

#[derive(Default)]
struct Tree {
    dirs: BTreeMap<String, Tree>,
    files: Vec<String>,
}

impl Tree {
    fn put(&mut self, name: &str) {
        let mut at = self;
        let parts: Vec<&str> = name.split('/').collect();
        for d in &parts[..parts.len() - 1] {
            at = at.dirs.entry((*d).to_owned()).or_default();
        }
        at.files.push(name.to_owned());
    }
}

fn library_tree(tree: &Tree, path: &str, depth: usize, linked: &HashSet<String>, shut: &Local<HashSet<String>>, all_open: bool) -> E {
    let t = theme();
    let mut c = col().w_full().gap(1.0);
    for (name, sub) in &tree.dirs {
        let id = format!("{path}{name}/");
        let open = all_open || !shut.get().contains(&id);
        c = c.child(folder_row(("korat-side-wf-dir", id.clone()), name, depth, open, shut.clone(), id.clone()));
        if open {
            c = c.child(library_tree(sub, &id, depth + 1, linked, shut, all_open));
        }
    }
    for name in &tree.files {
        let on = linked.contains(name);
        let (open, menu) = (name.clone(), name.clone());
        let r = item_row(("korat-side-wf", name.clone()), icon("File", 13.0).color(if on { t.accent } else { t.text_tertiary }), library::leaf(name).to_owned(), depth)
            .on_click(move |app: &mut App| library::open(app, &open))
            .on_context_menu(move |_: &mut App, ev| open_wf_menu(&menu, ev.x, ev.y));
        c = c.child(r);
    }
    c
}

/// Opens the menu of a saved workflow at a point.
pub fn open_wf_menu(name: &str, x: f32, y: f32) {
    use_state("korat-side-wf-menu", || -> WfMenu { None }).set(Some((name.to_owned(), x, y)));
    repaint();
}

/// The menu of a saved workflow, when it is up; `open` opens one.
pub fn wf_menu(app: &App, open: fn(&mut App, &str)) -> Option<E> {
    let state = use_state("korat-side-wf-menu", || -> WfMenu { None });
    let (name, x, y) = state.get()?;
    let s = state.clone();
    let close: Handler<App> = Rc::new(move |_| {
        s.set(None);
        repaint();
    });
    let dismiss = close.clone();
    let (a, b, c, d) = (name.clone(), name.clone(), name.clone(), name.clone());
    let mut rows = vec![
        menu_row("打开", move |app: &mut App| open(app, &a)).icon("FolderOpen"),
        menu_row("重命名", move |app: &mut App| library::ask_name(app, Some(b.clone()))).icon("Pencil").separated(),
        menu_row("创建副本", move |app: &mut App| library::duplicate(app, &d)).icon("CopyPlus"),
    ];
    // (a browser shows no folder of another machine)
    if !cfg!(target_family = "wasm") {
        let path = library::path_of(&app.data_dir, &name);
        rows.push(menu_row(crate::jobs::REVEAL.0, move |_: &mut App| crate::jobs::reveal_path(&path)).icon(crate::jobs::REVEAL.1));
    }
    rows.push(menu_row("删除", move |app: &mut App| library::remove(app, &c)).icon("Trash2").danger().separated());
    Some(menu_panel(rows, close).key("korat-side-wf-menu").min_w(160.0).popover_at(x, y, move |a| dismiss(a)))
}

/// The name dialog: saving the tab in view as, or renaming a saved workflow.
pub fn name_dialog(app: &App) -> E {
    let renaming = library::naming().get().flatten();
    let typed = library::name_typed();
    let words = typed.get();
    let name = library::clean(&words);
    let mine = renaming.clone().or_else(|| library::meta(app).map(|m| m.saved.clone()).filter(|s| !s.is_empty()));
    let taken = name.as_ref().is_some_and(|n| Some(n) != mine.as_ref() && library::exists(app, n));
    // (a rename onto one there is refused; a save onto one there overwrites it)
    let ok = name.is_some() && !(renaming.is_some() && taken);
    let set = typed.clone();
    let f = field::<App>("korat-wf-name-field", words.clone())
        .ty(BODY_SMALL)
        .select_on_focus(true)
        .on_change(move |_, v| {
            set.set(v);
            repaint();
        })
        .on_submit(move |app, _| {
            if ok {
                library::name_done(app);
            }
        })
        .on_key(|app: &mut App, k: &KeyPress| {
            if k.key == Key::Escape {
                library::close_dialog(app);
                return true;
            }
            false
        })
        .build();
    if focused_id() != hash_key(("field", "korat-wf-name-field")) {
        focus_request(("field", "korat-wf-name-field"));
    }
    let label = match (&renaming, taken) {
        (Some(_), _) => "重命名",
        (None, true) => "覆盖",
        (None, false) => "保存",
    };
    let go = if taken && renaming.is_none() { danger_button(label) } else { accent_button(label) };
    let go = if ok { go.on_click(library::name_done) } else { go.disabled(true) };
    let title = if renaming.is_some() { "重命名工作流" } else { "保存工作流" };
    let words = |w: &'static str| crate::i18n::tr(w).to_string();
    Sheet::new("korat-wf-name", 420.0, words(title), words("关闭"), library::close_dialog).child([f]).foot(vec![button("取消").on_click(library::close_dialog), go]).build()
}

// ---------------------------------------------------------------- Models

/// Lists the models again. What is listed stays until the new list is there, and the button turns until then.
fn reload_models(app: &App, key: &'static str, size: f32) -> E {
    if app.conn.models_busy {
        return row().size(size, size).center().shrink0().child(spinner(size * 0.5));
    }
    tool(key, "RotateCcw", "刷新", size, size * 0.5).on_click(crate::conn::load_models)
}

fn models(app: &mut App) -> E {
    let t = theme();
    crate::conn::want_models(app);
    let (q_box, q) = search_box("korat-side-models-q");
    let shut = use_state("korat-side-models-shut", HashSet::<String>::new);
    let mut body = col().w_full().gap(1.0);
    let models = &app.conn.models;
    for files in &graph::library::active().files {
        let (kind, name, op) = (files.list, files.name, files.node);
        let found: Vec<&Value> = models[kind].as_array().into_iter().flatten().filter(|m| files.has(m)).filter(|m| m["name"].as_str().is_some_and(|n| q.is_empty() || n.to_lowercase().contains(&q))).collect();
        if found.is_empty() {
            continue;
        }
        let open = !q.is_empty() || !shut.get().contains(name);
        body = body.child(folder_row(("korat-side-kind", name), &format!("{}  {}", crate::i18n::heading(name), found.len()), 0, open, shut.clone(), name.to_owned()));
        if !open {
            continue;
        }
        for m in found {
            let file = m["name"].as_str().unwrap_or("").to_owned();
            let words = crate::i18n::tr(&crate::conn::entry_words(m));
            let show = graph::file_label(&file).rsplit('/').next().unwrap_or(&file).to_owned();
            let f = file.clone();
            let mut r = model_row(("korat-side-model", kind, file.clone()), icon(op_icon(op), 13.0).color(t.text_tertiary), show, crate::compress::is(m)).on_click(move |app: &mut App| use_model(app, op, kind, &f));
            let tip = if words.is_empty() { file.clone() } else { format!("{file}\n{words}") };
            r = r.tip(tip);
            if crate::compress::can(m) {
                let of = (kind.to_owned(), file.clone());
                r = r.on_context_menu(move |_: &mut App, ev| open_model_menu(&of.0, &of.1, ev.x, ev.y));
            }
            body = body.child(r);
        }
    }
    let tools = vec![reload_models(app, "korat-side-models-reload", 26.0)];
    let mut p = frame("korat-side-models", "模型", tools, Some(q_box), body);
    if let Some(m) = model_menu() {
        p = p.child(m);
    }
    p
}

/// Which model's menu is up (its list, its name), and where.
type ModelMenu = Option<((String, String), f32, f32)>;

/// Opens the menu of a model that can be compressed at a point.
pub fn open_model_menu(list: &str, name: &str, x: f32, y: f32) {
    use_state("korat-side-model-menu", || -> ModelMenu { None }).set(Some(((list.to_owned(), name.to_owned()), x, y)));
    repaint();
}

fn model_menu() -> Option<E> {
    let state = use_state("korat-side-model-menu", || -> ModelMenu { None });
    let ((kind, file), x, y) = state.get()?;
    let close: Handler<App> = Rc::new(move |_| {
        state.set(None);
        repaint();
    });
    let dismiss = close.clone();
    let rows = vec![menu_row("压缩模型", move |app: &mut App| crate::compress::start(app, &kind, &file)).icon("Shrink")];
    Some(menu_panel(rows, close).key("korat-side-model-menu").min_w(140.0).popover_at(x, y, move |a| dismiss(a)))
}

/// The models of the instance that is open, for the assets' page: by kind, found by name. Another instance's are listed
/// once it is open (its machine is reached through it).
pub(super) fn models_page(app: &mut App) -> (Vec<E>, E) {
    let p = palette();
    if app.open.is_none() || !app.engine() {
        let words = if app.engine() { "没有打开的实例" } else { "打开的实例没有引擎" };
        return (Vec::new(), super::home::empty("korat-page-models", "Box", words, None));
    }
    crate::conn::want_models(app);
    let (q_box, q) = super::home::search("korat-models-q", 220.0);
    let reload = reload_models(app, "korat-models-reload", 28.0);
    let name = app.instance_name();
    let whose = crate::i18n::tr(&format!("{name} 上的模型"));
    let mut body = col().w_full().gap(22.0).child(raw_text(whose).ty(CAPTION).color(p.dim));
    let models = &app.conn.models;
    for files in &graph::library::active().files {
        let (kind, title, op) = (files.list, files.name, files.node);
        let found: Vec<&Value> = models[kind].as_array().into_iter().flatten().filter(|m| files.has(m)).filter(|m| m["name"].as_str().is_some_and(|n| q.is_empty() || n.to_lowercase().contains(&q))).collect();
        if found.is_empty() {
            continue;
        }
        let mut part = col().w_full().child(raw_text(format!("{}  {}", crate::i18n::heading(title), found.len())).ty(BODY_SMALL_STRONG).color(p.sub).pb(4.0));
        for (i, m) in found.into_iter().enumerate() {
            let file = m["name"].as_str().unwrap_or("").to_owned();
            let show = graph::file_label(&file).rsplit('/').next().unwrap_or(&file).to_owned();
            if i > 0 {
                part = part.child(fade_line());
            }
            part = part.child(
                row()
                    .key(("korat-model", kind, file.clone()))
                    .w_full()
                    .py(8.0)
                    .gap(12.0)
                    .items_center()
                    .tip(file)
                    .child(icon(op_icon(op), 13.0).color(p.dim))
                    .child(marked_name(raw_text(show).ty(BODY_SMALL).color(p.text), crate::compress::is(m), p.text))
                    .child(text(crate::conn::entry_words(m)).ty(CAPTION).color(p.dim).nowrap()),
            );
        }
        body = body.child(part);
    }
    (vec![q_box, reload], super::home::scroll("korat-page-models", 1100.0, body))
}

/// A model clicked: a loader of it (a LoRA goes into the loader selected, if one takes it).
fn use_model(app: &mut App, op: Op, list: &str, file: &str) {
    let rows = |op: Op| graph::def(op).widgets.iter().find(|w| matches!(w, graph::W::Loras { .. })).map(graph::W::key).filter(|k| graph::def(op).more(k).is_some_and(|m| m.lists.contains(&list)));
    if rows(op).is_some() {
        let into = app.graph.selected().filter(|id| app.graph.node(*id).is_some_and(|n| n.op == op));
        let id = into.unwrap_or_else(|| graph::add_node(app, op, None));
        graph::set_lora(app, id, None, file.to_owned());
    } else {
        let id = graph::add_node(app, op, None);
        if let Some(key) = graph::option_for(app, id, list, file) {
            graph::set_param(app, id, key, json!(file));
        }
    }
    graph::save(app);
    repaint();
}

// ---------------------------------------------------------------- Nodes

fn nodes(app: &mut App) -> E {
    let t = theme();
    let (q_box, q) = search_box("korat-side-nodes-q");
    let shut = use_state("korat-side-nodes-shut", || graph::library::active().categories.iter().map(|c| (*c).to_owned()).collect::<HashSet<String>>());
    let open_makers = use_state("korat-side-makers-open", HashSet::<String>::new);
    let mut body = col().w_full().gap(1.0);
    for cat in &graph::library::active().categories {
        // (one in another, the API nodes by what they make; among what was searched for each by itself)
        let within = graph::category_of(cat).filter(|_| q.is_empty());
        if within.is_some_and(|c| shut.get().contains(c)) {
            continue;
        }
        let (down, name) = within.map_or((0, *cat), |c| (1, cat[c.len()..].trim_start()));
        let found: Vec<_> = graph::offered().filter(|d| d.cat == *cat && matches_query(d.op, &q)).collect();
        if found.is_empty() {
            continue;
        }
        let open = !q.is_empty() || !shut.get().contains(*cat);
        body = body.child(folder_row(("korat-side-cat", *cat), &crate::i18n::heading(name), down, open, shut.clone(), (*cat).to_owned()));
        if !open {
            continue;
        }
        let mut under = "";
        let mut shown = true;
        for d in found {
            let op = d.op;
            // (the API nodes by who made their model)
            let maker = graph::n_api::maker(op);
            if let Some(m) = maker.filter(|m| *m != under) {
                under = m;
                let id = format!("{cat}/{m}");
                // (these start shut too: there are many)
                shown = !q.is_empty() || open_makers.get().contains(&id);
                body = body.child(folder_row(("korat-side-maker", id.clone()), m, down + 1, shown, open_makers.clone(), id));
            }
            if maker.is_some() && !shown {
                continue;
            }
            let depth = down + if maker.is_some() { 2 } else { 1 };
            let color = d.outputs.first().or(d.inputs.first()).map(|sd| ty_color(sd.ty)).unwrap_or(t.text_tertiary);
            body = body.child(item_row(("korat-side-node", d.key), icon(op_icon(op), 13.0).color(color), d.title.to_owned(), depth).tip(d.blurb).on_click(move |app: &mut App| {
                graph::add_node(app, op, None);
            }));
        }
    }
    // (where nodes come from that are not Korat's own)
    let plugins = app.open.map(|id| tool("korat-side-plugins", "Blocks", "插件管理器", 26.0, 13.0).on_click(move |app: &mut App| crate::store::open(app, id)));
    frame("korat-side-nodes", "节点", plugins.into_iter().collect(), Some(q_box), body)
}
