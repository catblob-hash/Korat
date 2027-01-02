//! The window: one bar along its top (the Agent and the instances at its start, the open instance's workflows as tabs,
//! the assets and the settings at its end), and under it the page picked or a workflow's canvas. Only the canvas has a
//! rail at its left (its panels); its run floats at its top right. Dialogs and the viewer go over everything.

pub mod el;
pub mod marks;
pub mod painter;
pub mod path;
pub mod widgets;

pub mod advanced;
pub mod api;
mod assets;
pub mod canvas;
pub mod colour;
pub mod connect;
mod details;
pub mod expose;
pub mod flow;
pub mod gallery;
pub mod home;
pub mod look3d;
mod media;
pub mod mini;
mod pages;
mod plugin;
mod pull;
pub mod queue;
mod request;
pub mod settings;
pub mod side;
mod store;

#[cfg(all(test, feature = "desktop"))]
pub use flow::name_and_value;
pub use flow::pointer_shows;
#[cfg(any(feature = "desktop", target_family = "wasm"))]
pub use flow::ZOOM_PER_PX;
#[cfg(feature = "desktop")]
pub use home::go;
pub use side::RAIL_W;

/// The key of the workflow canvas (its rectangle is where nodes added from the menus go).
pub const GRAPH_CANVAS: &str = "korat-graph-canvas";
/// The bar over the canvas.
pub const BAR_H: f32 = 36.0;

use std::rc::Rc;

use self::el::*;
use fluent::theme::*;
use fluent::{Key, KeyPress};

use crate::app::{App, Dialog, Place};
use crate::brand::palette;
use crate::conn::Link;
use crate::graph;
use crate::instances;
use crate::library;
use widgets::{E, power, tool};

/// Where the first of the window's own buttons is, from the left (macOS): where a plain title bar has it.
pub const LIGHTS_LEFT: f32 = 7.0;

/// How wide the window's own buttons are together (macOS).
pub const LIGHTS_W: f32 = 54.0;

/// Room the window's own buttons take at the bar's left (macOS draws them over the content).
pub fn lights_w() -> f32 {
    if cfg!(target_os = "macos") { LIGHTS_LEFT + LIGHTS_W + 6.0 } else { 8.0 }
}

/// The whole window.
pub fn root(app: &mut App) -> E {
    let t = theme();
    // (a plugin of the instance that was opened, to be asked about: one after the other)
    match (app.dialog, !app.home && crate::plugins::asks(app).is_some()) {
        (None, true) => app.dialog = Some(Dialog::Plugin),
        (Some(Dialog::Plugin), false) => app.dialog = None,
        (Some(Dialog::Plugins), _) if app.store.shelf.is_none() => app.dialog = None,
        (Some(Dialog::Missing), _) if app.store.wanted.is_none() => app.dialog = None,
        _ => {}
    }
    crate::store::each_frame(app);
    let agent = on_agent(app);
    let body = if app.open.is_none() || app.home {
        home::view(app)
    } else {
        let mut over = div().key("korat-work").flex1().min_w(0.0).h_full().child(flow::view(app));
        // (the side panel floats over the canvas)
        if let Some(p) = side::panel(app) {
            over = over.child(p);
        }
        row().key("korat-instance").w_full().flex1().min_h(0.0).child(side::rail(app)).child(over)
    };
    // (which page that is: another one takes its place with a thin fade)
    let page = if app.open.is_none() || app.home { (app.place as u64, app.assets_tab as u64) } else { (u64::MAX, app.graph.tab) };
    let body = col().key("korat-body").w_full().flex1().min_h(0.0).child(body).turns(page);
    let window = col().key("korat-window").w_full().h_full().bg(palette().ground).child(bar(app)).child(body);
    let mut stack = div().key("korat-stack").w_full().h_full().bg(t.layer).child(window).on_key_global(keys);
    // (files dropped on the Agent's page are its own to take)
    if !agent {
        stack = stack.child(drop_watch());
    }
    match app.dialog {
        Some(Dialog::Instance) => stack = stack.child(connect::instance_dialog(app)),
        Some(Dialog::Plugin) => stack = stack.child(plugin::dialog(app)),
        Some(Dialog::Plugins) => stack = stack.child(store::plugins(app)),
        Some(Dialog::Missing) => stack = stack.child(store::missing(app)),
        Some(Dialog::RunError) => stack = stack.child(queue::error_dialog(app)),
        Some(Dialog::WorkflowName) => stack = stack.child(side::name_dialog(app)),
        Some(Dialog::ApiModels) => stack = stack.child(api::picker(app)),
        Some(Dialog::ApiModel) => stack = stack.child(api::model_dialog(app)),
        Some(Dialog::MediaList) => stack = stack.child(media::found(app)),
        Some(Dialog::MediaModels) => stack = stack.child(media::picker(app)),
        Some(Dialog::MediaModel) => stack = stack.child(media::model_dialog(app)),
        Some(Dialog::MediaKey) => stack = stack.child(media::key_dialog(app)),
        Some(Dialog::MediaOwn) => stack = stack.child(media::own_dialog(app)),
        None => {}
    }
    if let Some(viewer) = gallery::viewer(app) {
        stack = stack.child(viewer);
    }
    // (what the canvas in view has to say)
    if app.open.is_some() && !app.home && let Some(note) = app.graph.note.take() {
        toast_error(note);
    }
    stack.child(toasts::<App>(&crate::i18n::tr("关闭")))
}

/// Whether a page of the bar is in view (else the open instance's canvas, or another page).
pub fn at(app: &App, place: Place) -> bool {
    (app.open.is_none() || app.home) && app.place == place
}

/// Whether the Agent's page is in view.
pub fn on_agent(app: &App) -> bool {
    at(app, Place::Agent)
}

/// The shortcuts: the settings, and back from them (⌘,); in the open instance its tabs (⌘T, ⌘W, ⌘⇧T, ⌘1…9), saving (⌘S, ⌘⇧S as).
fn keys(app: &mut App, press: &KeyPress) -> bool {
    if press.cmd && press.key == Key::Char(',') && app.dialog.is_none() && app.viewer.is_none() {
        settings::toggle(app);
        return true;
    }
    // (every workflow of the instance closed: its page is in view, and the ones for tabs work there)
    let none = app.home && app.place == Place::Instances && app.current().is_some_and(|i| i.tabs.is_empty());
    if !press.cmd || app.dialog.is_some() || app.viewer.is_some() || app.open.is_none() || (app.home && !none) {
        return false;
    }
    match press.key {
        Key::Char('t') if press.shift => instances::reopen_tab(app),
        Key::Char('t') => instances::new_tab(app),
        _ if none => return false,
        Key::Char('s') if press.shift => library::ask_name(app, None),
        Key::Char('s') => library::save(app),
        Key::Char('w') => {
            let tab = app.graph.tab;
            instances::close_tab(app, tab);
        }
        Key::Char(c @ '1'..='9') => {
            let tabs = instances::tabs(app);
            let i = (c as usize - '1' as usize).min(tabs.len().saturating_sub(1));
            if let Some((t, ..)) = tabs.get(i) {
                instances::switch_tab(app, t.id);
            }
        }
        _ => return false,
    }
    true
}

/// A stretch of the bar the window is dragged by (a press there goes to the window, not to the page).
pub fn drag_area() -> E {
    div().flex1().min_w(12.0).h_full().drags_window()
}

/// The room for the window's buttons, which drags the window too.
pub fn lights_area() -> E {
    div().w(lights_w()).h_full().shrink0().drags_window()
}

/// Modifier keys held, as bits (the window's event loop keeps them; a press on the canvas reads them).
pub const MOD_SHIFT: u8 = 1;
pub const MOD_CTRL: u8 = 2;
pub const MOD_CMD: u8 = 4;
pub const MOD_ALT: u8 = 8;

thread_local! {
    static MODS: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
    static SPACE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static RESIZE_CURSOR: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
}

pub fn set_mods(m: u8) {
    MODS.with(|c| c.set(m));
}

pub fn mods() -> u8 {
    MODS.with(|c| c.get())
}

/// Whether the space bar is held (not while something is typed).
pub fn set_space(on: bool) {
    SPACE.with(|c| c.set(on));
}

pub fn space() -> bool {
    SPACE.with(|c| c.get())
}

/// The canvas asks for a resize cursor for edges (`graph::L` … bits) this frame: fluent has none of these.
pub fn set_resize_cursor(edges: u8) {
    RESIZE_CURSOR.with(|c| c.set(edges));
}

/// The resize cursor asked for since the last call (0: none), cleared.
pub fn take_resize_cursor() -> u8 {
    RESIZE_CURSOR.with(|c| c.replace(0))
}

/// Applies the canvas's drag and the wheel before the frame is built.
pub fn pre_frame(app: &mut App, input: &mut fluent::ui::Input) {
    look3d::pre_frame(app, input);
    painter::pre_frame(app, input);
    flow::pre_frame(app, input);
}

/// A window too narrow for all of the canvas's run bar: the grid (also in the canvas's menu), undo and redo (⌘Z, ⌘X)
/// give way.
fn tight() -> bool {
    window_size().0 < 1040.0
}

/// The bar: the Agent and the instances at its start, the open instance's workflows as tabs after them, the assets and
/// the settings at its end. The page or the tab shown is the choice made.
fn bar(app: &mut App) -> E {
    let p = palette();
    let talks = crate::agent::light(app).filter(|_| !on_agent(app));
    let newer = (crate::update::offered(app).is_some() || matches!(app.update.state, crate::update::State::Ready { .. })).then_some(p.amber);
    let mut b = bar_frame();
    // (a page in a browser has one instance, the one of the machine it comes from, and no Agent)
    let page = cfg!(target_family = "wasm");
    if !page {
        b = b.child(place_tab(app, Place::Agent, "Bot", "Agent", None, talks)).child(instances_tab(app, at(app, Place::Instances)));
    }
    if app.open.is_some() {
        if !page {
            b = b.child(div().w(1.0).h(16.0).mx(6.0).shrink0().bg(theme().divider));
        }
        b = b.child(tab_strip(app));
    }
    b.child(drag_area()).child(place_tab(app, Place::Assets, "Package", "资产", None, None)).child(place_tab(app, Place::Settings, "Settings", "设置", Some("设置（⌘,）"), newer))
}

/// A page in the bar: its icon, its name (only its icon where a `tip` says it), a light at its corner if it has something
/// to say.
fn place_tab(app: &App, place: Place, ic: &'static str, name: &'static str, tip: Option<&'static str>, dot: Option<Color>) -> E {
    let (p, on) = (palette(), at(app, place));
    let color = if on { p.text } else { p.sub };
    let mut tab = tab_look(row().key(("korat-place", place)), on).shrink0().aria_label(crate::i18n::many(name)).child(icon(ic, 15.0).color(color));
    tab = match tip {
        None => tab.pl(9.0).pr(11.0).gap(6.0).child(text(name).ty(if on { BODY_SMALL_STRONG } else { BODY_SMALL }).color(color).nowrap()),
        Some(tip) => tab.w(TAB_H).justify_center().tip(tip),
    };
    if let Some(c) = dot {
        tab = tab.child(div().absolute().top(4.0).right(4.0).size(6.0, 6.0).radius(3.0).bg(c).pass_through());
    }
    tab.on_click(move |app: &mut App| home::go(app, place))
}

/// How the open instance's backend is (a light) and what to say of it.
fn link_light(app: &App) -> (Color, String) {
    let t = theme();
    let machine = app.conn_settings().map(|s| crate::i18n::tr(&s.machine()).to_string()).unwrap_or_default();
    let (dot, words) = match &app.conn.link {
        Link::NeedsSetup(e) => (t.caution, e.clone()),
        Link::Down(e) => (t.critical, e.clone()),
        Link::Online => {
            let ver = &app.conn.backend_version;
            (t.success, if ver.is_empty() { machine } else { crate::i18n::tr(&format!("{machine} · 服务端 {ver}")).to_string() })
        }
        Link::Idle | Link::Connecting => (t.text_tertiary, machine),
    };
    (if app.demo { t.success } else { dot }, words)
}

/// The instances: with one open, a click opens a menu of the open ones (each leads into its workflows, its red button closes
/// it, which stops it on its machine) and of the page of all of them; with none, it goes to that page. The light at its
/// corner is the open one's backend.
fn instances_tab(app: &App, on: bool) -> E {
    let (p, t) = (palette(), theme());
    let menu = use_state("korat-inst-menu-open", || false);
    let anchor = ("korat-place", Place::Instances);
    let open: Vec<&crate::app::Instance> = app.saved.instances.iter().filter(|i| app.open == Some(i.id)).collect();
    let color = if on { p.text } else { p.sub };
    let mut tab = tab_look(row().key(anchor), on)
        .when(menu.get() && !on, |e| e.bg(p.hover))
        .shrink0()
        .pl(9.0)
        .pr(if open.is_empty() { 11.0 } else { 7.0 })
        .gap(6.0)
        .aria_label(crate::i18n::many("实例"))
        .child(icon("Server", 15.0).color(color))
        .child(text("实例").ty(if on { BODY_SMALL_STRONG } else { BODY_SMALL }).color(color).nowrap());
    if open.is_empty() {
        return tab.on_click(|app: &mut App| home::go(app, Place::Instances));
    }
    let (light, words) = link_light(app);
    let flip = menu.clone();
    tab = tab.aria_expanded(menu.get()).child(icon("ChevronDown", 12.0).color(p.dim)).child(div().absolute().top(4.0).right(4.0).size(6.0, 6.0).radius(3.0).bg(light).pass_through()).on_click(move |_: &mut App| {
        flip.update(|v| *v = !*v);
        repaint();
    });
    if !menu.get() {
        return tab;
    }
    let mut panel = flyout_panel::<App>().key("korat-inst-menu").min_w(240.0).max_w(420.0).p(4.0).role(Role::Menu);
    for inst in open {
        let id = inst.id;
        let dot = div().size(8.0, 8.0).radius(4.0).bg(light).shrink0();
        let (shut, stop) = (menu.clone(), menu.clone());
        let close = power(("korat-inst-menu-close", id), home::close_words(inst), 22.0, 13.0).on_click(move |app: &mut App| {
            stop.set(false);
            // (from a page, the page stays; from the canvas, to the instances)
            let (home, place) = (app.home, app.place);
            instances::close(app);
            if home {
                app.place = place;
            }
        });
        panel = panel.child(menu_line(("korat-inst-menu", id), dot, inst.name.clone(), Some(words.clone()), !app.home).child(close).on_click(move |app: &mut App| {
            shut.set(false);
            instances::open(app, id);
        }));
    }
    let shut = menu.clone();
    let all = menu_line("korat-inst-menu-all", icon("Home", 14.0).color(t.text_secondary), "实例管理".to_owned(), None, app.home && app.place == Place::Instances);
    panel = panel.child(div().h(1.0).my(4.0).mx(4.0).bg(t.divider)).child(all.on_click(move |app: &mut App| {
        shut.set(false);
        home::go(app, Place::Instances);
    }));
    let shut = menu.clone();
    tab.child(panel.popover(anchor, Side::Below, Align::Start, 4.0, move |_: &mut App| shut.set(false)))
}

/// The bar along the window's top, over an instance and over a page of the home screen alike: the room for the window's
/// own buttons first, a line under it.
fn bar_frame() -> E {
    row().key("korat-bar").w_full().h(BAR_H).shrink0().items_center().gap(2.0).pr(6.0).border_bottom(theme().divider).child(lights_area())
}

/// What every tab looks like: the one in view (`on`) is the choice made.
fn tab_look(tab: E, on: bool) -> E {
    let p = palette();
    tab.h(TAB_H).items_center().radius(CORNER).when(on, |e| e.shrink0().bg(p.tile)).when(!on, |e| e.hover_bg(p.hover)).role(Role::Tab).aria_selected(on)
}

/// The Agent's page when its host could not start: why.
#[cfg(feature = "desktop")]
pub fn agent_failed(app: &mut App) -> E {
    let t = theme();
    let why = app.agent.failed.clone().unwrap_or_default();
    col()
        .key("korat-agent-failed")
        .w_full()
        .h_full()
        .bg(palette().ground)
        .center()
        .gap(14.0)
        .child(icon("Bot", 28.0).color(t.text_tertiary))
        .child(text("Agent 启动失败").ty(BODY_STRONG).color(t.text_primary))
        .child(text(why).ty(CAPTION).color(t.text_secondary).max_w(520.0))
}

/// A row of the instances' menu: its light or icon, its name, what to say of it, a tick on the one in view.
fn menu_line(key: impl std::hash::Hash, lead: E, name: String, hint: Option<String>, here: bool) -> E {
    let t = theme();
    let mut r = row()
        .key(key)
        .h(30.0)
        .px(8.0)
        .gap(8.0)
        .items_center()
        .radius(CORNER)
        .hover_bg(t.subtle_hover)
        .press_bg(t.subtle_pressed)
        .role(Role::MenuItem)
        .aria_label(name.clone())
        .child(lead)
        .child(text(name).ty(BODY_SMALL).color(t.text_primary).ellipsis().flex1().min_w(0.0));
    if let Some(h) = hint {
        r = r.child(raw_text(h).ty(FINE).color(t.text_tertiary).nowrap().ml(16.0));
    }
    if here {
        r = r.child(icon("Check", 12.0).color(t.accent));
    }
    r
}

/// A tab's height, in the bar's middle.
const TAB_H: f32 = 28.0;

/// Into the open instance, at one of its workflows (from a page, the instance's canvas comes back).
fn into_tab(app: &mut App, tab: u64) {
    if let Some(id) = app.open {
        instances::open(app, id);
    }
    instances::switch_tab(app, tab);
}

fn tab_strip(app: &App) -> E {
    let t = theme();
    let renaming = use_state("korat-tab-renaming", || 0u64);
    let tab_menu = use_state("korat-tab-menu-at", || None::<(u64, f32, f32)>);
    let editing = renaming.get();
    let p = palette();
    let mut strip = row().key("korat-tabs").h_full().items_center().gap(2.0).min_w(0.0).clip();
    let all = instances::tabs(app);
    let least = if all.len() <= 4 { 76.0 } else { 0.0 };
    for (meta, running, queued) in all {
        let id = meta.id;
        let on = id == app.graph.tab && !app.home;
        if editing == id {
            let r1 = renaming.clone();
            let r2 = renaming.clone();
            let f = field::<App>(("korat-tab-name", id), meta.title.clone())
                .ty(CAPTION)
                .select_on_focus(true)
                .on_submit(move |app, s| {
                    instances::rename_tab(app, id, s);
                    r1.set(0);
                })
                .on_blur(move |app, s| {
                    instances::rename_tab(app, id, s);
                    r2.set(0);
                })
                .build();
            if focused_id() != hash_key(("field", ("korat-tab-name", id))) {
                focus_request(("field", ("korat-tab-name", id)));
            }
            strip = strip.child(row().key(("korat-tab", id)).h(TAB_H).w(160.0).px(8.0).radius(CORNER).bg(p.tile).items_center().child(div().flex1().min_w(0.0).child(f)));
            continue;
        }
        let hovered = use_state(("korat-tab-hover", id), || false);
        let close =
            row().key(("korat-tab-x", id)).size(16.0, 16.0).center().radius(4.0).hover_bg(t.subtle_pressed).tip("关闭（⌘W）").child(icon("X", 10.0).color(t.text_tertiary)).on_click(move |app: &mut App| instances::close_tab(app, id));
        let mark: Option<E> = if running {
            Some(div().size(7.0, 7.0).radius(4.0).bg(p.eye).shrink0())
        } else if queued > 0 {
            Some(text(format!("{queued}")).ty(FINE).color(t.text_tertiary).nowrap().shrink0())
        } else {
            None
        };
        let changed = library::changed(app, &meta);
        let show_x = hovered.get() || (on && !changed);
        let h2 = hovered.clone();
        let r = renaming.clone();
        let tm = tab_menu.clone();
        // (in a narrow window the others give way: the name of the one in view stays readable)
        let mut tab = tab_look(row().key(("korat-tab", id)), on).pl(12.0).pr(6.0).gap(6.0).min_w(least).max_w(200.0).on_hover_change(move |_, h| h2.set(h));
        if let Some(m) = mark {
            tab = tab.child(m);
        }
        let tab = tab
            .child(text(meta.title.clone()).ty(if on { BODY_SMALL_STRONG } else { BODY_SMALL }).color(if on { t.text_primary } else { t.text_secondary }).nowrap().ellipsis().min_w(0.0))
            .child(if show_x {
                close
            } else if changed {
                row().size(16.0, 16.0).center().child(div().size(6.0, 6.0).radius(3.0).bg(t.text_secondary))
            } else {
                div().size(16.0, 16.0).shrink0()
            })
            .on_click(move |app: &mut App| into_tab(app, id))
            .on_double_click(move |_| {
                r.set(id);
                repaint();
            })
            .on_context_menu(move |app: &mut App, ev| {
                app.graph.menu = None;
                tm.set(Some((id, ev.x, ev.y)));
                repaint();
            });
        strip = strip.child(tab);
    }
    strip = strip.child(row().h(TAB_H).pl(4.0).items_center().shrink0().child(tool("korat-tab-new", "Plus", "新标签页（⌘T）", 26.0, 14.0).on_click(|app: &mut App| {
        app.home = false;
        instances::new_tab(app);
    })));
    if let Some((id, x, y)) = tab_menu.get() {
        let tm = tab_menu.clone();
        let close: Handler<App> = Rc::new(move |_| {
            tm.set(None);
            repaint();
        });
        let dismiss = close.clone();
        let r = renaming.clone();
        // (what there is to do with it where it is: a first one has no left to go to)
        let at = app.current().and_then(|i| Some((i.tabs.iter().position(|t| t.id == id)?, i.tabs.len())));
        let left = at.is_some_and(|(at, _)| at > 0);
        let right = at.is_some_and(|(at, n)| at + 1 < n);
        let mut rows = vec![
            menu_row("保存", move |app: &mut App| {
                instances::switch_tab(app, id);
                library::save(app);
            })
            .icon("File")
            .hint("⌘S"),
            menu_row("另存为…", move |app: &mut App| {
                instances::switch_tab(app, id);
                library::ask_name(app, None);
            })
            .icon("FilePlus2")
            .hint("⌘⇧S"),
            menu_row("导出…", move |app: &mut App| {
                instances::switch_tab(app, id);
                library::export(app);
            })
            .icon("Download"),
            menu_row("重命名", move |_: &mut App| r.set(id)).icon("Pencil").separated(),
        ];
        if left {
            rows.push(menu_row("左移", move |app: &mut App| instances::move_tab(app, id, -1)).icon("ArrowLeft"));
        }
        if right {
            rows.push(menu_row("右移", move |app: &mut App| instances::move_tab(app, id, 1)).icon("ArrowRight"));
        }
        rows.push(menu_row("关闭", move |app: &mut App| instances::close_tab(app, id)).icon("X").hint("⌘W").separated());
        if app.current().is_some_and(|i| !i.closed.is_empty()) {
            rows.push(menu_row("重新打开关闭的标签页", instances::reopen_tab).icon("RotateCcw").hint("⌘⇧T"));
        }
        strip = strip.child(menu_panel(rows, close).key("korat-tab-menu").min_w(180.0).popover_at(x, y, move |a| dismiss(a)));
    }
    strip
}

/// What stands between the canvas and the backend.
fn status(app: &App) -> Option<E> {
    let t = theme();
    let out = row().key("korat-status").gap(6.0).items_center().min_w(0.0).px(4.0);
    let (color, words) = match &app.conn.link {
        _ if app.demo => return None,
        Link::NeedsSetup(e) => (t.caution, e.clone()),
        Link::Down(e) => (t.critical, e.clone()),
        Link::Idle | Link::Connecting | Link::Online => return None,
    };
    Some(
        out.child(div().size(7.0, 7.0).radius(4.0).bg(color).shrink0())
            .child(text(words.clone()).ty(FINE).color(t.text_secondary).nowrap().ellipsis().min_w(0.0).tip(words))
            .child(subtle_button("重试").on_click(crate::conn::connect))
            .child(log_button(app)),
    )
}

/// The backend's log (after it did not start, or when asked for), under a button in the bar.
fn log_button(app: &App) -> E {
    let t = theme();
    let anchor = hash_key("korat-log-button");
    let shown = app.conn.log.is_some();
    let mut c = row().key(anchor).child(subtle_button("日志").on_click(move |app: &mut App| {
        if app.conn.log.is_some() {
            app.conn.log = None;
            repaint();
        } else {
            crate::conn::load_log(app);
        }
    }));
    if let Some(log) = &app.conn.log {
        let panel = col().key("korat-log").w(640.0).max_h(420.0).scroll_stick().p(10.0).child(text(log.clone()).ty(MONO_SMALL).color(t.text_secondary).selectable());
        c = c.child(flyout_panel::<App>().key("korat-log-panel").child(panel).popover(anchor, Side::Below, Align::End, 4.0, |app: &mut App| {
            app.conn.log = None;
            repaint();
        }));
    }
    let _ = shown;
    c
}

/// Undo and redo of the tab in view.
fn undo_redo(app: &App) -> E {
    let h = &app.graph.history;
    let (back, fwd) = (h.can_undo(), h.can_redo());
    row()
        .key("korat-undo-redo")
        .gap(1.0)
        .items_center()
        .shrink0()
        .child(widgets::button_dim(back, tool("korat-undo", "Undo2", "撤销（⌘Z）", 28.0, 15.0).on_click(graph::undo)))
        .child(widgets::button_dim(fwd, tool("korat-redo", "Redo2", "重做（⌘X）", 28.0, 15.0).on_click(graph::redo)))
}

/// The run bar's key (the canvas takes no pointer under it).
pub(super) const ACTIONS: &str = "korat-actions";

/// What goes with the run, floating at the canvas's top right as ComfyUI's: a note, undo and
/// redo, the grid, the queue, the batch and Run.
pub(super) fn actions(app: &App) -> E {
    let mut r = row().key(ACTIONS).absolute().top(14.0).right(14.0).p(3.0).gap(2.0).items_center().radius(9.0).bg(palette().tile).on_double_click(|_: &mut App| {}).child(status(app));
    if !tight() {
        r = r.child(undo_redo(app)).child(grid_control(app));
    }
    r.child(queue::chip(app)).child(run_controls(app))
}

/// Snapping to the grid: on / off, and its size.
fn grid_control(app: &App) -> E {
    let t = theme();
    let on = app.saved.grid_snap;
    let size = app.saved.grid_size;
    let open = use_state("korat-grid-menu", || false);
    let flip = open.clone();
    let anchor = hash_key("korat-grid-size");
    let mut c = row()
        .key("korat-grid")
        .h(28.0)
        .mx(4.0)
        .items_center()
        .radius(CORNER)
        .bg(inset())
        .shrink0()
        .child(
            row()
                .key("korat-grid-toggle")
                .h_full()
                .px(7.0)
                .gap(4.0)
                .items_center()
                .radius(CORNER)
                .hover_bg(t.subtle_hover)
                .role(Role::Button)
                .aria_pressed(on)
                .tip("网格吸附（⌘G）")
                .child(widgets::svg("Grid", 14.0, if on { t.text_primary } else { t.text_disabled }))
                .on_click(|app: &mut App| {
                    app.saved.grid_snap = !app.saved.grid_snap;
                    app.save();
                    repaint();
                }),
        )
        .child(
            row()
                .key(anchor)
                .h_full()
                .px(6.0)
                .gap(4.0)
                .items_center()
                .radius(CORNER)
                .hover_bg(t.subtle_hover)
                .role(Role::Button)
                .tip("网格大小")
                .child(raw_text(format!("{}", size as u32)).ty(CAPTION).color(if on { t.text_primary } else { t.text_disabled }))
                .child(icon("ChevronDown", 10.0).color(t.text_tertiary))
                .on_click(move |_| {
                    flip.update(|v| *v = !*v);
                    repaint();
                }),
        );
    if open.get() {
        let closer = open.clone();
        let close: Handler<App> = Rc::new(move |_| closer.set(false));
        let dismiss = close.clone();
        let mut rows: Vec<MenuRow<App>> = [5.0f32, 8.0, 10.0, 16.0, 20.0, 24.0, 32.0, 40.0, 50.0, 64.0]
            .into_iter()
            .map(|g| {
                menu_row(format!("{} 像素", g as u32), move |app: &mut App| {
                    app.saved.grid_size = g;
                    app.saved.grid_snap = true;
                    app.save();
                })
                .checked((size - g).abs() < 0.01)
                .radio()
            })
            .collect();
        let pans = app.saved.trackpad_pans;
        rows.push(
            menu_row("触控板双指平移", |app: &mut App| {
                app.saved.trackpad_pans = !app.saved.trackpad_pans;
                app.save();
            })
            .checked(pans)
            .separated(),
        );
        let custom = field::<App>("korat-grid-custom", format!("{}", size as u32))
            .ty(CAPTION)
            .align_end()
            .on_submit(|app, s| {
                if let Ok(v) = s.trim().parse::<f32>()
                    && (2.0..=400.0).contains(&v)
                {
                    app.saved.grid_size = v;
                    app.saved.grid_snap = true;
                    app.save();
                    repaint();
                }
            })
            .build();
        let panel = col()
            .w_full()
            .child(row().w_full().px(12.0).pt(8.0).pb(4.0).gap(8.0).items_center().child(text("自定义").ty(CAPTION).color(t.text_secondary)).child(div().w(64.0).child(custom)).child(raw_text("px").ty(FINE).color(t.text_tertiary)))
            .child(menu_panel(rows, close));
        c = c.child(flyout_panel::<App>().key("korat-grid-panel").min_w(240.0).child(panel).popover(anchor, Side::Below, Align::End, 4.0, move |a| dismiss(a)));
    }
    c
}

/// The ground of a group of controls in the bar.
fn inset() -> Color {
    let p = palette();
    if theme().dark { p.tile } else { p.well }
}

/// Run with its batch count.
fn run_controls(app: &App) -> E {
    let t = theme();
    let batch = app.graph.batch;
    let run = row()
        .key("korat-run")
        .h(28.0)
        .pl(11.0)
        .pr(14.0)
        .gap(7.0)
        .items_center()
        .radius(8.0)
        .bg(t.accent)
        .hover_bg(t.accent_hover)
        .role(Role::Button)
        .tip("加入队列（⌘↵）")
        .child(widgets::svg("Run", 12.0, t.text_on_accent))
        .child(text("运行").ty(BODY_SMALL_STRONG).color(t.text_on_accent))
        .on_click(queue::run_all);
    let stepper = row()
        .h(28.0)
        .items_center()
        .radius(CORNER)
        .bg(inset())
        .tip("批次数量")
        .child(tool("korat-batch-dec", "Minus", "减少", 26.0, 12.0).on_click(|app: &mut App| {
            app.graph.batch = app.graph.batch.saturating_sub(1).max(1);
            repaint();
        }))
        .child(raw_text(format!("×{batch}")).ty(CAPTION).color(t.text_primary).w(26.0).text_center())
        .child(tool("korat-batch-inc", "Plus", "增加", 26.0, 12.0).on_click(|app: &mut App| {
            app.graph.batch = (app.graph.batch + 1).min(64);
            repaint();
        }));
    row().key("korat-run-controls").gap(4.0).items_center().shrink0().pl(4.0).child(stepper).child(run.ml(4.0))
}

/// Reads files dropped on the window and ⌘V with a picture on the clipboard.
fn drop_watch() -> E {
    custom::<App>(|app: &mut App, ui: &mut fluent::Ui<'_>, _| {
        if !ui.input.dropped.is_empty() {
            let paths: Vec<std::path::PathBuf> = ui.input.dropped.clone();
            app.drop_hover = false;
            if app.open.is_some() {
                let at = ui.input.pointer.filter(|p| flow::on_canvas(app, *p)).map(|(x, y)| app.graph.to_canvas(app.graph.origin, x, y));
                graph::drop_files(app, paths, at);
            }
            repaint();
            return;
        }
        let hovering = ui.input.hovered_file;
        if app.drop_hover != hovering {
            app.drop_hover = hovering;
            repaint();
        }
    })
    // (over the whole window: what has no size is not painted, and it hears of files as it is)
    .absolute()
    .top(0.0)
    .left(0.0)
    .w_full()
    .h_full()
    .pass_through()
    .on_key_global(|app: &mut App, press| {
        if press.cmd && press.key == Key::Char('v') && !text_input_focused() && app.open.is_some() && app.dialog.is_none() && app.graph.editor.is_none() {
            graph::paste(app, press.shift, None);
            return true;
        }
        false
    })
}
