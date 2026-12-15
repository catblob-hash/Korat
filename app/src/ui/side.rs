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
use super::widgets::{E, spinner, svg_tool, tool};
use crate::app::App;
use crate::graph::{self, CATEGORIES, Op, defs};
use crate::instances;
use crate::library;

pub const RAIL_W: f32 = 44.0;
const PANEL_W: f32 = 300.0;
/// The open panel's gap to the canvas's edges.
const GAP: f32 = 8.0;
const FLOAT: &str = "korat-side-float";

/// Whether a point of the window is on the open panel (the canvas under it takes no pointer and no wheel there).
pub fn over_panel(x: f32, y: f32) -> bool {
    rect_of(FLOAT).is_some_and(|r| r.contains(x, y))
}

/// How much of the canvas's left the open panel takes (what the canvas puts at its top left goes beside it).
pub fn left_taken(app: &App) -> f32 {
    if PANELS.iter().any(|(k, ..)| app.saved.side == *k) { PANEL_W + GAP } else { 0.0 }
}
const ROW_H: f32 = 28.0;

/// The panels: (key, icon, name).
const PANELS: [(&str, &str, &str); 4] = [("workflows", "Workflow", "工作流"), ("models", "Box", "模型"), ("nodes", "Blocks", "节点"), ("media", "Images", "媒体")];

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

/// The rail: a button per panel.
pub fn rail(app: &App) -> E {
    let t = theme();
    let mut r = col().key("korat-rail").w(RAIL_W).h_full().shrink0().items_center().gap(2.0).pt(6.0).bg(t.mica_base.mix(t.layer, 0.35)).border_right(t.divider);
    for (key, ic, name) in PANELS {
        let on = app.saved.side == key;
        r = r.child(
            row()
                .key(("korat-rail", key))
                .size(34.0, 34.0)
                .center()
                .radius(7.0)
                .hover_bg(t.subtle_hover)
                .press_bg(t.subtle_pressed)
                .when(on, |e| e.bg(t.accent.fade(0.16)))
                .role(Role::Button)
                .aria_pressed(on)
                .tip(name)
                .child(icon(ic, 17.0).color(if on { t.accent } else { t.text_secondary }))
                .on_click(move |app: &mut App| toggle(app, key)),
        );
    }
    r
}

/// The panel open, floating over the canvas at its left (None: none).
pub fn panel(app: &mut App) -> Option<E> {
    let t = theme();
    let body = match app.saved.side.as_str() {
        "workflows" => workflows(app),
        "models" => models(app),
        "nodes" => nodes(app),
        "media" => assets::panel(app),
        _ => return None,
    };
    Some(div().key(FLOAT).absolute().left(GAP).top(GAP).bottom(GAP).w(PANEL_W).bg(t.flyout).border(t.flyout_stroke).radius(OVERLAY_RADIUS).clip().on_click(|_: &mut App| {}).child(body))
}

/// A panel: its name and tools on top, a search box, what it lists.
fn frame(key: &'static str, title: &str, tools: Vec<E>, query: Option<E>, body: E) -> E {
    let t = theme();
    let mut head = row().w_full().h(40.0).pl(14.0).pr(8.0).gap(2.0).items_center().shrink0().child(text(title.to_owned()).ty(BODY_STRONG).color(t.text_primary).flex1().min_w(0.0));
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
    let b = row().w_full().h(30.0).px(8.0).gap(6.0).items_center().radius(6.0).bg(t.control_fill).border(t.control_stroke).child(icon("Search", 13.0).color(t.text_tertiary)).child(div().flex1().min_w(0.0).child(f));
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
        .child(icon(if open { "ChevronDown" } else { "ChevronRight" }, 12.0).color(t.text_tertiary))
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

// ---------------------------------------------------------------- Workflows

type WfMenu = Option<(String, f32, f32)>;

fn workflows(app: &mut App) -> E {
    let t = theme();
    let (q_box, q) = search_box("korat-side-wf-q");
    let hit = |s: &str| q.is_empty() || s.to_lowercase().contains(&q);
    let mut body = col().w_full().gap(1.0);
    // (the tabs open)
    let open: Vec<_> = instances::tabs(app).into_iter().filter(|(m, ..)| hit(&m.title)).collect();
    if !open.is_empty() {
        body = body.child(text("打开的").ty(FINE_STRONG).color(t.text_tertiary).px(8.0).pt(4.0).pb(2.0));
        for (m, running, _) in open {
            let id = m.id;
            let on = id == app.graph.tab;
            let changed = library::changed(app, &m);
            let mark: E = if running {
                div().size(6.0, 6.0).radius(3.0).bg(t.success)
            } else if changed {
                div().size(6.0, 6.0).radius(3.0).bg(t.text_secondary)
            } else {
                div().size(6.0, 6.0)
            };
            let r = item_row(("korat-side-tab", id), icon("Workflow", 13.0).color(if on { t.accent } else { t.text_tertiary }), m.title.clone(), 0)
                .when(on, |e| e.bg(t.subtle_hover))
                .child(mark)
                .child(tool(("korat-side-tab-x", id), "X", "关闭", 20.0, 10.0).on_click(move |app: &mut App| instances::close_tab(app, id)))
                .on_click(move |app: &mut App| instances::switch_tab(app, id));
            body = body.child(r);
        }
        body = body.child(div().h(8.0));
    }
    // (the library)
    let names: Vec<String> = library::list(&app.data_dir).into_iter().filter(|n| hit(n)).collect();
    if !names.is_empty() {
        body = body.child(text("已保存").ty(FINE_STRONG).color(t.text_tertiary).px(8.0).pt(4.0).pb(2.0));
        let linked: HashSet<String> = app.current().map(|i| i.tabs.iter().map(|t| t.saved.clone()).collect()).unwrap_or_default();
        let shut = use_state("korat-side-wf-shut", HashSet::<String>::new);
        let mut tree = Tree::default();
        for n in &names {
            tree.put(n);
        }
        body = body.child(library_tree(&tree, "", 0, &linked, &shut, !q.is_empty()));
    }
    let tools = vec![tool("korat-side-wf-import", "FolderOpen", "打开文件", 26.0, 13.0).on_click(library::pick_import), svg_tool("korat-side-wf-save", "Save", "保存（⌘S）", 26.0, 13.0, false).on_click(library::save)];
    let mut p = frame("korat-side-workflows", "工作流", tools, Some(q_box), body);
    if let Some(m) = wf_menu(app) {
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
        let r = item_row(("korat-side-wf", name.clone()), icon("File", 13.0).color(if on { t.accent } else { t.text_tertiary }), library::leaf(name).to_owned(), depth).on_click(move |app: &mut App| library::open(app, &open)).on_context_menu(
            move |_: &mut App, ev| {
                use_state("korat-side-wf-menu", || -> WfMenu { None }).set(Some((menu.clone(), ev.x, ev.y)));
                repaint();
            },
        );
        c = c.child(r);
    }
    c
}

fn wf_menu(app: &App) -> Option<E> {
    let state = use_state("korat-side-wf-menu", || -> WfMenu { None });
    let (name, x, y) = state.get()?;
    let s = state.clone();
    let close: Handler<App> = Rc::new(move |_| {
        s.set(None);
        repaint();
    });
    let dismiss = close.clone();
    let (a, b, c) = (name.clone(), name.clone(), name.clone());
    let rows = vec![
        menu_row("打开", move |app: &mut App| library::open(app, &a)).icon("FolderOpen"),
        menu_row("重命名", move |app: &mut App| library::ask_name(app, Some(b.clone()))).icon("Pencil"),
        menu_row("删除", move |app: &mut App| library::remove(app, &c)).icon("Trash2").danger().separated(),
    ];
    let _ = app;
    Some(menu_panel(rows, close).key("korat-side-wf-menu").min_w(160.0).popover_at(x, y, move |a| dismiss(a)))
}

/// The name dialog: saving the tab in view as, or renaming a saved workflow.
pub fn name_dialog(app: &App) -> E {
    let t = theme();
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
    let body = col()
        .w_full()
        .p(20.0)
        .gap(14.0)
        .child(
            row().w_full().items_center().child(text(if renaming.is_some() { "重命名工作流" } else { "保存工作流" }).ty(SUBTITLE).color(t.text_primary).flex1()).child(tool("korat-wf-name-x", "X", "关闭", 28.0, 14.0).on_click(library::close_dialog)),
        )
        .child(f)
        .child(row().w_full().gap(8.0).justify_end().child(button("取消").on_click(library::close_dialog)).child(go));
    dialog(380.0, body, Some(Rc::new(library::close_dialog)))
}

// ---------------------------------------------------------------- Models

/// The kinds listed: (the backend's list, name, the loader that takes one, its key).
const KINDS: [(&str, &str, Op, &str); 6] = [
    ("diffusion_models", "扩散模型", Op::LoadModel, "dit"),
    ("loras", "LoRA", Op::LoadModel, "loras"),
    ("text_encoders", "文本编码器", Op::LoadTe, "te"),
    ("llm", "语言模型", Op::LoadTe, "te"),
    ("vae", "VAE", Op::LoadVae, "vae"),
    ("audio_encoders", "音频编码器", Op::LoadVae, "vae"),
];

fn models(app: &mut App) -> E {
    let t = theme();
    crate::conn::want_models(app);
    let (q_box, q) = search_box("korat-side-models-q");
    let shut = use_state("korat-side-models-shut", HashSet::<String>::new);
    let mut body = col().w_full().gap(1.0);
    let models = &app.conn.models;
    for (kind, name, op, key) in KINDS {
        let found: Vec<&Value> = models[kind].as_array().into_iter().flatten().filter(|m| m["name"].as_str().is_some_and(|n| q.is_empty() || n.to_lowercase().contains(&q))).collect();
        if found.is_empty() {
            continue;
        }
        let open = !q.is_empty() || !shut.get().contains(kind);
        body = body.child(folder_row(("korat-side-kind", kind), &format!("{}  {}", crate::i18n::heading(name), found.len()), 0, open, shut.clone(), kind.to_owned()));
        if !open {
            continue;
        }
        for m in found {
            let file = m["name"].as_str().unwrap_or("").to_owned();
            let words = crate::conn::entry_words(m);
            let show = file.rsplit('/').next().unwrap_or(&file).to_owned();
            let f = file.clone();
            let mut r = item_row(("korat-side-model", kind, file.clone()), icon(op_icon(op), 13.0).color(t.text_tertiary), show, 1).on_click(move |app: &mut App| use_model(app, op, key, &f));
            let tip = if words.is_empty() { file.clone() } else { format!("{file}\n{words}") };
            r = r.tip(tip);
            body = body.child(r);
        }
    }
    if app.conn.models_busy {
        body = body.child(row().w_full().py(20.0).center().child(spinner(14.0)));
    }
    let tools = vec![tool("korat-side-models-reload", "RotateCcw", "重新列出", 26.0, 13.0).on_click(|app: &mut App| {
        if !app.demo {
            app.conn.models = Value::Null;
            crate::conn::want_models(app);
        }
    })];
    frame("korat-side-models", "模型", tools, Some(q_box), body)
}

/// A model clicked: a loader of it (a LoRA goes into the Load Model selected, if one is).
fn use_model(app: &mut App, op: Op, key: &str, file: &str) {
    if key == "loras" {
        let into = app.graph.selected().filter(|id| app.graph.node(*id).is_some_and(|n| n.op == Op::LoadModel));
        let id = into.unwrap_or_else(|| graph::add_node(app, Op::LoadModel, None));
        graph::set_lora(app, id, None, file.to_owned());
    } else {
        let id = graph::add_node(app, op, None);
        graph::set_param(app, id, key, json!(file));
    }
    graph::save(app);
    repaint();
}

// ---------------------------------------------------------------- Nodes

fn nodes(app: &mut App) -> E {
    let t = theme();
    let (q_box, q) = search_box("korat-side-nodes-q");
    let shut = use_state("korat-side-nodes-shut", || CATEGORIES.iter().map(|c| (*c).to_owned()).collect::<HashSet<String>>());
    let mut body = col().w_full().gap(1.0);
    for cat in CATEGORIES {
        let found: Vec<_> = defs().iter().filter(|d| d.cat == *cat && matches_query(d.op, &q)).collect();
        if found.is_empty() {
            continue;
        }
        let open = !q.is_empty() || !shut.get().contains(*cat);
        body = body.child(folder_row(("korat-side-cat", *cat), &crate::i18n::heading(cat), 0, open, shut.clone(), (*cat).to_owned()));
        if !open {
            continue;
        }
        for d in found {
            let op = d.op;
            let color = d.outputs.first().or(d.inputs.first()).map(|sd| ty_color(sd.ty)).unwrap_or(t.text_tertiary);
            body = body.child(item_row(("korat-side-node", d.key), icon(op_icon(op), 13.0).color(color), d.title.to_owned(), 1).tip(d.blurb).on_click(move |app: &mut App| {
                graph::add_node(app, op, None);
            }));
        }
    }
    let _ = app;
    frame("korat-side-nodes", "节点", Vec::new(), Some(q_box), body)
}
