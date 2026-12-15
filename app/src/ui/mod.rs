//! The window: the instance manager, or the open instance — one thin bar (the instance, its tabs, the run, the queue,
//! the grid) over the workflow canvas. Dialogs and the viewer go over everything.

pub mod el;
pub mod widgets;

mod advanced;
mod assets;
mod canvas;
pub mod connect;
mod flow;
mod gallery;
mod home;
mod side;

pub use flow::ZOOM_PER_PX;
pub use side::RAIL_W;

/// The key of the workflow canvas (its rectangle is where nodes added from the menus go).
pub const GRAPH_CANVAS: &str = "korat-graph-canvas";
/// The bar over the canvas.
pub const BAR_H: f32 = 36.0;

use std::rc::Rc;

use self::el::*;
use fluent::theme::*;
use fluent::{Key, KeyPress};

use crate::app::{App, Dialog};
use crate::conn::Link;
use crate::graph;
use crate::instances;
use crate::library;
use widgets::{E, spinner, tool};

/// Room the window's own buttons take at the bar's left (macOS draws them over the content).
pub fn lights_w() -> f32 {
    if cfg!(target_os = "macos") { 76.0 } else { 8.0 }
}

/// The whole window.
pub fn root(app: &mut App) -> E {
    let t = theme();
    let body = if app.open.is_none() || app.home {
        home::view(app)
    } else {
        // (the side panel floats over the canvas)
        let mut over = div().key("korat-work").flex1().min_w(0.0).h_full().child(flow::view(app));
        if let Some(p) = side::panel(app) {
            over = over.child(p);
        }
        let work = row().w_full().flex1().min_h(0.0).child(side::rail(app)).child(over);
        col().key("korat-instance").w_full().h_full().child(bar(app)).child(work)
    };
    let mut stack = div().key("korat-stack").w_full().h_full().bg(t.layer).child(body).child(drop_watch()).on_key_global(keys);
    match app.dialog {
        Some(Dialog::Instance) => stack = stack.child(connect::instance_dialog(app)),
        Some(Dialog::WorkflowName) => stack = stack.child(side::name_dialog(app)),
        None => {}
    }
    if let Some(viewer) = gallery::viewer(app) {
        stack = stack.child(viewer);
    }
    stack
}

/// The open instance's shortcuts: tabs (⌘T, ⌘W, ⌘⇧T, ⌘1…9), saving (⌘S, ⌘⇧S as).
fn keys(app: &mut App, press: &KeyPress) -> bool {
    if !press.cmd || app.dialog.is_some() || app.viewer.is_some() || app.open.is_none() || app.home {
        return false;
    }
    match press.key {
        Key::Char('t') if press.shift => instances::reopen_tab(app),
        Key::Char('t') => instances::new_tab(app),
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
    div().flex1().min_w(12.0).h_full().on_hover_change(|app: &mut App, over| app.over_drag = over)
}

/// The room for the window's buttons, which drags the window too.
pub fn lights_area() -> E {
    div().w(lights_w()).h_full().shrink0().on_hover_change(|app: &mut App, over| app.over_drag = over)
}

/// Modifier keys held, as bits (the window's event loop keeps them; a press on the canvas reads them).
pub const MOD_SHIFT: u8 = 1;
pub const MOD_CTRL: u8 = 2;
pub const MOD_CMD: u8 = 4;
pub const MOD_ALT: u8 = 8;

thread_local! {
    static MODS: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
    static RESIZE_CURSOR: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
}

pub fn set_mods(m: u8) {
    MODS.with(|c| c.set(m));
}

pub fn mods() -> u8 {
    MODS.with(|c| c.get())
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
    flow::pre_frame(app, input);
}

/// The instance page's bar: the instance, its tabs, then the run.
fn bar(app: &mut App) -> E {
    let t = theme();
    let ground = t.mica_base.mix(t.layer, 0.35);
    let mut b = row().key("korat-bar").w_full().h(BAR_H).shrink0().items_center().gap(2.0).bg(ground).border_bottom(t.divider).pr(8.0);
    b = b.child(lights_area());
    b = b.child(instance_chip(app));
    b = b.child(div().w(1.0).h(16.0).mx(4.0).bg(t.divider).shrink0());
    b = b.child(tab_strip(app));
    b = b.child(drag_area());
    b = b.child(status(app));
    b = b.child(undo_redo(app));
    b = b.child(grid_control(app));
    b = b.child(queue_chip(app));
    b.child(run_controls(app))
}

/// The instance: its name and how its backend is (a click goes back to the instance manager).
fn instance_chip(app: &App) -> E {
    let t = theme();
    let (dot, tip) = match &app.conn.link {
        Link::Online => {
            let machine = app.conn_settings().map(|s| s.machine()).unwrap_or_default();
            let ver = &app.conn.backend_version;
            let tip = match (crate::i18n::en(), ver.is_empty()) {
                (true, true) => format!("{machine} (click to go back to the instances)"),
                (true, false) => format!("{machine} · backend {ver} (click to go back to the instances)"),
                (false, true) => format!("{machine}（点这里回到实例列表）"),
                (false, false) => format!("{machine} · 后端 {ver}（点这里回到实例列表）"),
            };
            (t.success, tip)
        }
        Link::Connecting(w) => (t.text_tertiary, format!("{w}…")),
        Link::NeedsSetup(e) => (t.caution, e.clone()),
        Link::Down(e) => (t.critical, e.clone()),
        Link::Idle => (t.text_tertiary, "没有连接".into()),
    };
    let dot = if app.demo { t.success } else { dot };
    row()
        .key("korat-instance-chip")
        .h(26.0)
        .px(8.0)
        .gap(7.0)
        .items_center()
        .radius(6.0)
        .shrink0()
        .hover_bg(t.subtle_hover)
        .role(Role::Button)
        .tip(tip)
        .child(icon("Server", 13.0).color(t.text_secondary))
        .child(div().size(7.0, 7.0).radius(4.0).bg(dot))
        .child(text(app.instance_name()).ty(CAPTION_STRONG).color(t.text_primary).nowrap().max_w(160.0).ellipsis())
        .on_click(instances::home)
}

fn tab_strip(app: &App) -> E {
    let t = theme();
    let renaming = use_state("korat-tab-renaming", || 0u64);
    let tab_menu = use_state("korat-tab-menu-at", || None::<(u64, f32, f32)>);
    let editing = renaming.get();
    let mut strip = row().key("korat-tabs").h_full().items_center().gap(2.0).min_w(0.0).clip();
    for (meta, running, queued) in instances::tabs(app) {
        let id = meta.id;
        let on = id == app.graph.tab;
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
            strip = strip.child(row().key(("korat-tab", id)).h(26.0).w(150.0).px(8.0).radius(6.0).bg(t.layer).border(t.accent).items_center().child(div().flex1().min_w(0.0).child(f)));
            continue;
        }
        let hovered = use_state(("korat-tab-hover", id), || false);
        let close =
            row().key(("korat-tab-x", id)).size(16.0, 16.0).center().radius(4.0).hover_bg(t.subtle_pressed).tip("关闭（⌘W，⌘⇧T 找回）").child(icon("X", 10.0).color(t.text_tertiary)).on_click(move |app: &mut App| instances::close_tab(app, id));
        let mark: E = if running {
            div().size(6.0, 6.0).radius(3.0).bg(t.success)
        } else if queued > 0 {
            text(format!("{queued}")).ty(FINE).color(t.text_tertiary)
        } else {
            div()
        };
        let changed = library::changed(app, &meta);
        let show_x = hovered.get() || (on && !changed);
        let h2 = hovered.clone();
        let r = renaming.clone();
        let tm = tab_menu.clone();
        let tab = row()
            .key(("korat-tab", id))
            .h(26.0)
            .pl(10.0)
            .pr(4.0)
            .gap(6.0)
            .items_center()
            .radius(6.0)
            .min_w(0.0)
            .max_w(190.0)
            .when(on, |e| e.bg(t.layer).border(t.card_stroke))
            .when(!on, |e| e.hover_bg(t.subtle_hover))
            .role(Role::Tab)
            .aria_selected(on)
            .on_hover_change(move |_, h| h2.set(h))
            .child(mark)
            .child(text(meta.title.clone()).ty(CAPTION).color(if on { t.text_primary } else { t.text_secondary }).nowrap().ellipsis().min_w(0.0))
            .child(if show_x {
                close
            } else if changed {
                row().size(16.0, 16.0).center().child(div().size(6.0, 6.0).radius(3.0).bg(t.text_secondary))
            } else {
                div().size(16.0, 16.0)
            })
            .on_click(move |app: &mut App| instances::switch_tab(app, id))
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
    strip = strip.child(tool("korat-tab-new", "Plus", "新标签页（⌘T）", 26.0, 13.0).on_click(instances::new_tab));
    if let Some((id, x, y)) = tab_menu.get() {
        let tm = tab_menu.clone();
        let close: Handler<App> = Rc::new(move |_| {
            tm.set(None);
            repaint();
        });
        let dismiss = close.clone();
        let r = renaming.clone();
        let rows = vec![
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
            menu_row("左移", move |app: &mut App| instances::move_tab(app, id, -1)).icon("ArrowLeft"),
            menu_row("右移", move |app: &mut App| instances::move_tab(app, id, 1)).icon("ArrowRight"),
            menu_row("关闭", move |app: &mut App| instances::close_tab(app, id)).icon("X").hint("⌘W").separated(),
            menu_row("找回关闭的标签页", instances::reopen_tab).icon("RotateCcw").hint("⌘⇧T").enabled(app.current().is_some_and(|i| !i.closed.is_empty())),
        ];
        strip = strip.child(menu_panel(rows, close).key("korat-tab-menu").min_w(180.0).popover_at(x, y, move |a| dismiss(a)));
    }
    strip
}

/// What the run is doing, a note, or what stands between the canvas and the backend.
fn status(app: &App) -> E {
    let t = theme();
    let g = &app.graph;
    if let Some(r) = &g.run {
        let n = r.order.get(r.at).and_then(|id| g.node(*id));
        let name = n.map(graph::Node::name).unwrap_or_default();
        let detail = match n.and_then(|n| n.job.and_then(|j| app.jobs.get(&j)).map(|j| (n, j))) {
            Some((n, j)) if j.total > 0 => {
                let of = if n.progress.1 > 1 { format!("第 {}/{} 张 · ", n.progress.0 + 1, n.progress.1) } else { String::new() };
                format!("{of}{} {}/{}", crate::jobs::stage_label(&j.stage), j.step, j.total)
            }
            Some((_, j)) => crate::jobs::stage_label(&j.stage),
            None => "运行中".into(),
        };
        let words = format!("#{} · {}/{} · {name} · {detail}", r.no, r.at + 1, r.order.len());
        return row().key("korat-status").gap(6.0).items_center().min_w(0.0).px(6.0).child(spinner(12.0)).child(text(words).ty(FINE).color(t.text_secondary).nowrap().ellipsis().min_w(0.0));
    }
    let link_words = match &app.conn.link {
        _ if app.demo => None,
        Link::Online => None,
        Link::Connecting(w) => Some((t.text_tertiary, format!("{w}…"))),
        Link::NeedsSetup(e) => Some((t.caution, e.clone())),
        Link::Down(e) => Some((t.critical, e.clone())),
        Link::Idle => Some((t.text_tertiary, "没有连接".into())),
    };
    let down = matches!(app.conn.link, Link::Down(_) | Link::NeedsSetup(_)) && !app.demo;
    let mut out = row().key("korat-status").gap(6.0).items_center().min_w(0.0).px(4.0);
    if let Some(note) = g.note.clone() {
        out = out.child(text(note.clone()).ty(FINE).color(t.text_secondary).nowrap().ellipsis().min_w(0.0).tip(note).selectable()).child(tool("korat-note-x", "X", "知道了", 20.0, 10.0).on_click(|app: &mut App| {
            app.graph.note = None;
            repaint();
        }));
    } else if let Some((color, words)) = link_words {
        out = out.child(div().size(7.0, 7.0).radius(4.0).bg(color).shrink0()).child(text(words.clone()).ty(FINE).color(t.text_secondary).nowrap().ellipsis().min_w(0.0).tip(words));
        if matches!(app.conn.link, Link::Connecting(_)) {
            out = out.child(spinner(11.0));
        }
        if down {
            out = out.child(subtle_button("重试").on_click(crate::conn::connect)).child(log_button(app));
        }
    }
    out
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
    let t = theme();
    let h = &app.graph.history;
    let (back, fwd) = (h.can_undo(), h.can_redo());
    let dim = |on: bool, e: E| if on { e } else { e.opacity(0.35) };
    row()
        .key("korat-undo-redo")
        .gap(1.0)
        .items_center()
        .shrink0()
        .child(dim(back, tool("korat-undo", "Undo2", "撤销（⌘Z）", 26.0, 13.0).on_click(graph::undo)))
        .child(dim(fwd, tool("korat-redo", "Redo2", "重做（⌘X）", 26.0, 13.0).on_click(graph::redo)))
        .child(div().w(1.0).h(16.0).mx(4.0).bg(t.divider).shrink0())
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
        .h(26.0)
        .items_center()
        .radius(6.0)
        .shrink0()
        .child(
            row()
                .key("korat-grid-toggle")
                .h_full()
                .px(6.0)
                .gap(4.0)
                .items_center()
                .radius(6.0)
                .hover_bg(t.subtle_hover)
                .when(on, |e| e.bg(t.accent.fade(0.14)))
                .role(Role::Button)
                .aria_pressed(on)
                .tip(if on { "网格吸附：开（拖节点时左上角吸到网格，拖大小时尺寸吸到网格）" } else { "网格吸附：关" })
                .child(widgets::svg("Grid", 14.0, if on { t.accent } else { t.text_tertiary }))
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
                .px(5.0)
                .gap(2.0)
                .items_center()
                .radius(6.0)
                .hover_bg(t.subtle_hover)
                .role(Role::Button)
                .tip("网格大小")
                .child(text(format!("{}", size as u32)).ty(FINE).color(if on { t.text_secondary } else { t.text_tertiary }))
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
            menu_row("触控板双指滚动平移画布", |app: &mut App| {
                app.saved.trackpad_pans = !app.saved.trackpad_pans;
                app.save();
            })
            .checked(pans)
            .separated()
            .hint(crate::i18n::tr("鼠标滚轮总是缩放")),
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
            .child(row().w_full().px(12.0).pt(8.0).pb(4.0).gap(8.0).items_center().child(text("自定义").ty(CAPTION).color(t.text_secondary)).child(div().w(64.0).child(custom)).child(text("像素，回车").ty(FINE).color(t.text_tertiary)))
            .child(menu_panel(rows, close));
        c = c.child(flyout_panel::<App>().key("korat-grid-panel").min_w(240.0).child(panel).popover(anchor, Side::Below, Align::End, 4.0, move |a| dismiss(a)));
    }
    c
}

fn queue_chip(app: &App) -> E {
    let t = theme();
    let g = &app.graph;
    let open = use_state("korat-queue-open", || false);
    let flip = open.clone();
    let pending = g.queue.len() + usize::from(g.run.is_some());
    let anchor = hash_key("korat-queue-chip");
    let mut c = row()
        .key(anchor)
        .h(26.0)
        .px(7.0)
        .gap(5.0)
        .items_center()
        .radius(6.0)
        .shrink0()
        .hover_bg(t.subtle_hover)
        .when(open.get(), |e| e.bg(t.subtle_pressed))
        .role(Role::Button)
        .tip("队列和做完的")
        .child(icon("ListChecks", 13.0).color(t.text_secondary))
        .when(pending > 0, |e| e.child(text(format!("{pending}")).ty(FINE_STRONG).color(t.text_secondary)))
        .on_click(move |_| {
            flip.update(|v| *v = !*v);
            repaint();
        });
    if open.get() {
        let closer = open.clone();
        let dismiss: Handler<App> = Rc::new(move |_| closer.set(false));
        c = c.child(flyout_panel::<App>().key("korat-queue-panel").w(320.0).max_h(440.0).scroll_y().p(8.0).child(flow::queue_view(app)).popover(anchor, Side::Below, Align::End, 4.0, move |a| dismiss(a)));
    }
    c
}

/// Run with its batch count, and Interrupt while a run is under way.
fn run_controls(app: &App) -> E {
    let t = theme();
    let batch = app.graph.batch;
    let running = app.graph.run.is_some();
    let run = row()
        .key("korat-run")
        .h(26.0)
        .px(12.0)
        .gap(6.0)
        .items_center()
        .radius(6.0)
        .bg(t.accent)
        .hover_bg(t.accent_hover)
        .role(Role::Button)
        .tip("把现在的画布排进队列（⌘↩）：做所有通向输出的节点，没变的用上次的结果")
        .child(icon("Play", 12.0).color(t.text_on_accent))
        .child(text("运行").ty(CAPTION_STRONG).color(t.text_on_accent))
        .on_click(|app: &mut App| {
            let batch = app.graph.batch;
            graph::enqueue(app, None, None, batch);
        });
    let stepper = row()
        .h(26.0)
        .items_center()
        .radius(6.0)
        .border(t.control_stroke)
        .tip("批次：一次排几次")
        .child(tool("korat-batch-dec", "Minus", "少一次", 22.0, 10.0).on_click(|app: &mut App| {
            app.graph.batch = app.graph.batch.saturating_sub(1).max(1);
            repaint();
        }))
        .child(text(format!("×{batch}")).ty(FINE).color(t.text_primary).w(26.0).text_center())
        .child(tool("korat-batch-inc", "Plus", "多一次", 22.0, 10.0).on_click(|app: &mut App| {
            app.graph.batch = (app.graph.batch + 1).min(64);
            repaint();
        }));
    let mut r = row().key("korat-run-controls").gap(4.0).items_center().shrink0().pl(4.0).child(stepper).child(run);
    if running {
        r = r.child(tool("korat-stop", "Square", "中断这次（排着的接着做）", 26.0, 12.0).on_click(graph::stop));
    }
    r
}

/// Reads files dropped on the window and ⌘V with a picture on the clipboard.
fn drop_watch() -> E {
    custom::<App>(|app: &mut App, ui: &mut fluent::Ui<'_>, _| {
        if !ui.input.dropped.is_empty() {
            let paths: Vec<std::path::PathBuf> = ui.input.dropped.clone();
            app.drop_hover = false;
            if app.open.is_some() {
                graph::drop_files(app, paths);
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
    .size(0.0, 0.0)
    .absolute()
    .pass_through()
    .on_key_global(|app: &mut App, press| {
        if press.cmd && press.key == Key::Char('v') && !text_input_focused() && app.open.is_some() && app.dialog.is_none() {
            graph::paste(app, press.shift, None);
            return true;
        }
        false
    })
}
