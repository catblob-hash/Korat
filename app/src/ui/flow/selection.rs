//! What goes with several things selected, as ComfyUI has it: a dashed line around all of them, and over it a bar of what can be done
//! with them at once.

use super::*;
use crate::graph::Arrange;
use crate::ui::widgets::slider;

/// The key of the bar.
pub(super) const BAR: &str = "korat-sel-bar";
/// The key of the slider over it.
pub(super) const GAP_BAR: &str = "korat-sel-gap-bar";
/// The room between what is selected and the line around it (canvas), as ComfyUI's.
const ROOM: f32 = 10.0;
/// A button of the bar; the bar, and the room between it and the line.
const BUTTON: f32 = 28.0;
const BAR_H: f32 = BUTTON + 6.0;
const BAR_GAP: f32 = 8.0;
/// How far it stays from the canvas's sides, and from its top, where the canvas's own controls are.
const SIDE: f32 = 14.0;
const TOP: f32 = 58.0;

/// Where the line around what is selected is (window): None with less than two things selected.
fn around(g: &Graph, view: Rect) -> Option<Rect> {
    if g.sel.len() < 2 {
        return None;
    }
    Some(lined(g, view, g.sel_rect()?))
}

/// The line around `q` (canvas), in the window.
fn lined(g: &Graph, view: Rect, q: Rect) -> Rect {
    let q = q.inset(-ROOM);
    let (x, y) = screen(g, view)((q.x, q.y));
    rect(x, y, q.w * g.zoom, q.h * g.zoom)
}

/// What the bar goes over: that line, or while things are being tidied where it was as that began. None out of sight.
fn under_bar(g: &Graph, view: Rect) -> Option<Rect> {
    let s = around(g, view)?;
    Some(tidied(g).map_or(s, |t| lined(g, view, t.over))).filter(|s| s.intersects(&view))
}

/// The dashed line around what is selected: as thick and as long a dash at every zoom.
pub(super) fn outline(ui: &mut Ui<'_>, g: &Graph, view: Rect, p: &Palette) {
    const DASH: f32 = 5.0;
    let Some(s) = around(g, view) else { return };
    let (w, r) = (1.5, 8.0f32.min(s.w * 0.5).min(s.h * 0.5));
    // (along a side: only the dashes in sight, however long it is)
    let mut side = |from: f32, to: f32, across: bool, at: f32| {
        let (low, high) = if across { (view.x, view.right()) } else { (view.y, view.bottom()) };
        let mut k = ((low - from) / (DASH * 2.0)).floor().max(0.0);
        loop {
            let a = from + k * DASH * 2.0;
            if a >= to.min(high) {
                break;
            }
            let len = DASH.min(to - a);
            let dash = if across { rect(a, at - w * 0.5, len, w) } else { rect(at - w * 0.5, a, w, len) };
            ui.fill(dash, 0.0, p.dim);
            k += 1.0;
        }
    };
    for y in [s.y, s.bottom()] {
        side(s.x + r, s.right() - r, true, y);
    }
    for x in [s.x, s.right()] {
        side(s.y + r, s.bottom() - r, false, x);
    }
    // (the corners: a dash in the middle of each)
    for (cx, cy, from) in [(s.x + r, s.y + r, 180.0f32), (s.right() - r, s.y + r, 270.0), (s.right() - r, s.bottom() - r, 0.0), (s.x + r, s.bottom() - r, 90.0)] {
        let at = |deg: f32| (cx + r * (from + deg).to_radians().cos(), cy + r * (from + deg).to_radians().sin());
        for (a, b) in [(25.0, 45.0), (45.0, 65.0)] {
            let (a, b) = (at(a), at(b));
            ui.line(a.0, a.1, b.0, b.1, w, p.dim);
        }
    }
}

/// The output nodes among what is selected (in its packs and groups too) that a run would make.
pub(super) fn outputs(g: &Graph) -> Vec<u64> {
    let mut stack = g.sel.clone();
    let mut out = Vec::new();
    while let Some(id) = stack.pop() {
        if g.group(id).is_some() {
            stack.extend(g.group_members(id));
        } else if g.pack(id).is_some() {
            stack.extend(g.under(id));
        } else if g.node(id).is_some_and(|n| def(n.op).output_node) && !g.is_bypassed(id) && !out.contains(&id) {
            out.push(id);
        }
    }
    out.sort_unstable();
    out
}

/// A run of the output nodes selected and what they need, as many as Run queues; None with none selected.
pub(super) fn run_item(app: &App) -> Option<Item> {
    let to = outputs(&app.graph);
    (!to.is_empty()).then(|| Item::act("运行选中的分支", move |app: &mut App| run(app, &to)).icon("Play"))
}

fn run(app: &mut App, to: &[u64]) {
    let batch = app.graph.batch;
    crate::ui::queue::run(app, to, None, batch);
}

/// ⌘B in a menu: for `ids`, where a run can go past them.
pub(super) fn bypass_item(app: &App, ids: Vec<u64>) -> Option<Item> {
    let all = app.graph.all_bypassed(&ids)?;
    Some(Item::act(if all { "取消忽略" } else { "忽略" }, move |app: &mut App| graph::toggle_bypass(app, &ids)).icon("RedoDot").hint("⌘B"))
}

/// The ways to line up what is selected: how, icon, name; a part of the panel each.
const WAYS: [&[(Arrange, &str, &str)]; 4] = [
    &[(Arrange::Left, "AlignStartVertical", "左对齐"), (Arrange::Center, "AlignCenterVertical", "水平居中"), (Arrange::Right, "AlignEndVertical", "右对齐")],
    &[(Arrange::Top, "AlignStartHorizontal", "顶部对齐"), (Arrange::Middle, "AlignCenterHorizontal", "垂直居中"), (Arrange::Bottom, "AlignEndHorizontal", "底部对齐")],
    &[(Arrange::SpreadX, "AlignHorizontalSpaceBetween", "水平分布"), (Arrange::SpreadY, "AlignVerticalSpaceBetween", "垂直分布")],
    &[(Arrange::Width, "UnfoldHorizontal", "统一宽度"), (Arrange::Height, "UnfoldVertical", "统一高度")],
];

fn parting() -> E {
    div().w(1.0).h(16.0).mx(4.0).shrink0().bg(theme().divider)
}

/// What floats over the canvas for what is selected. (What is pressed on it is not for the canvas under it.)
fn floating(key: &'static str) -> E {
    row().key(key).absolute().h(BAR_H).p(3.0).items_center().radius(9.0).bg(palette().tile).on_click(|_: &mut App| {}).on_double_click(|_: &mut App| {}).arrives()
}

/// The bar over the line around what is selected; not while it is being moved.
pub(super) fn bar(app: &App) -> Option<E> {
    let g = &app.graph;
    if matches!(g.drag, Drag::Move { .. } | Drag::Resize { .. } | Drag::Box { .. } | Drag::Wire { .. }) {
        return None;
    }
    let view = graph::view_rect()?;
    let s = under_bar(g, view)?;
    let button = |key: &'static str, ic: &'static str, tip: &'static str, on: bool| tool(key, ic, tip, BUTTON, 15.0).when(on, |e| e.bg(theme().subtle_pressed)).aria_pressed(on);
    let movable = graph::can_align(g, Arrange::Left);
    let mut parts: Vec<Vec<E>> = vec![vec![button("korat-sel-delete", "Trash2", "删除（⌫）", false).on_click(|app: &mut App| {
        let ids = app.graph.sel.clone();
        graph::remove_items(app, &ids);
    })]];
    let mut place = Vec::new();
    if movable {
        place.push(button("korat-sel-tidy", "LayoutDashboard", "整理", tidied(g).is_some()).on_click(tidy));
        place.push(ways(g));
    }
    place.push(button("korat-sel-group", "Square", "创建分组（⌘G）", false).on_click(graph::group_sel));
    if g.sel.iter().any(|id| g.node(*id).is_some() || g.pack(*id).is_some()) {
        place.push(button("korat-sel-pack", "Package", "转换为子图（⌘⇧E）", false).on_click(graph::pack_sel));
    }
    parts.push(place);
    let mut runs = Vec::new();
    if let Some(all) = g.all_bypassed(&g.sel) {
        runs.push(button("korat-sel-bypass", "RedoDot", if all { "取消忽略（⌘B）" } else { "忽略（⌘B）" }, all).on_click(graph::toggle_bypass_sel));
    }
    let to = outputs(g);
    if !to.is_empty() {
        runs.push(button("korat-sel-run", "Play", "运行选中的分支", false).on_click(move |app: &mut App| run(app, &to)));
    }
    runs.push(button("korat-sel-more", "MoreHorizontal", "更多", false).on_click(more));
    parts.push(runs);

    // (its place goes by how wide it is: as many buttons, as many lines between its parts)
    let w = 6.0 + parts.iter().map(Vec::len).sum::<usize>() as f32 * BUTTON + (parts.len() - 1) as f32 * 9.0;
    let (x, y) = place_of(app, view, s, w);
    let mut r = floating(BAR).left(x).top(y).w(w);
    for (i, part) in parts.into_iter().enumerate() {
        r = r.when(i > 0, |e| e.child(parting())).children(part);
    }
    Some(r)
}

/// Where a bar `w` wide goes, on the canvas: over the line's middle, in sight.
fn place_of(app: &App, view: Rect, s: Rect, w: f32) -> (f32, f32) {
    let least = SIDE + crate::ui::side::left_taken(app);
    let x = (s.x - view.x + (s.w - w) * 0.5).min(view.w - SIDE - w).max(least);
    (x.round(), (s.y - view.y - BAR_GAP - BAR_H).min(view.h - SIDE - BAR_H).max(TOP).round())
}

/// The button of the ways to line up, with their panel when it is open: those there is enough selected for.
fn ways(g: &Graph) -> E {
    let open = use_state("korat-sel-ways", || false);
    let flip = open.clone();
    let key = "korat-sel-align";
    let b = tool(key, "AlignStartVertical", "对齐", BUTTON, 15.0).when(open.get(), |e| e.bg(theme().subtle_pressed)).aria_expanded(open.get()).on_click(move |_: &mut App| {
        flip.update(|v| *v = !*v);
        repaint();
    });
    if !open.get() {
        return b;
    }
    let mut panel = flyout_panel::<App>().key("korat-sel-ways-panel").p(4.0);
    let mut r = row().items_center();
    for (i, part) in WAYS.iter().enumerate() {
        let some: Vec<E> = part.iter().filter(|(how, ..)| graph::can_align(g, *how)).map(|&(how, ic, name)| tool(("korat-sel-way", how), ic, name, BUTTON, 15.0).on_click(move |app: &mut App| graph::align_sel(app, how))).collect();
        if !some.is_empty() {
            r = r.when(i > 0, |e| e.child(parting())).children(some);
        }
    }
    panel = panel.child(r);
    b.child(panel.popover(key, Side::Above, Align::Center, 6.0, move |_: &mut App| open.set(false)))
}

/// What is selected as it was tidied, while the slider of that is up.
fn tidied(g: &Graph) -> Option<&graph::Tidied> {
    g.tidied.as_ref().filter(|t| t.sel == g.sel)
}

/// Tidies what is selected, and puts up the slider of how far apart it is; or takes it down.
fn tidy(app: &mut App) {
    let g = &mut app.graph;
    if tidied(g).is_some() {
        g.tidied = None;
        repaint();
        return;
    }
    let Some(gap) = graph::tidy_gap(g) else { return };
    graph::tidy(app, gap);
    let g = &mut app.graph;
    g.tidied = g.sel_rect().map(|over| graph::Tidied { sel: g.sel.clone(), gap, over });
}

/// The slider of the gap what is selected was tidied to, over the bar.
pub(super) fn gap(app: &App) -> Option<E> {
    let g = &app.graph;
    let now = tidied(g)?.gap;
    let view = graph::view_rect()?;
    let s = under_bar(g, view)?;
    let w = 200.0;
    let (x, y) = place_of(app, view, s, w);
    // (a pull of it is one step to undo)
    let line = slider("korat-sel-gap", now, 0.0, graph::TIDY_MOST, |_, _| {}).on_pointer(|app: &mut App, ev| {
        let to = (((ev.x - ev.rect.x) / ev.rect.w.max(1.0)).clamp(0.0, 1.0) * graph::TIDY_MOST).round();
        app.graph.held = ev.phase != Phase::Up;
        if let Some(t) = &mut app.graph.tidied {
            t.gap = to;
        }
        graph::tidy(app, to);
    });
    let words = raw_text(format!("{now:.0}")).ty(CAPTION).color(theme().text_secondary).w(26.0).shrink0();
    Some(floating(GAP_BAR).left(x).top(y - BAR_H - 6.0).w(w).pl(12.0).gap(10.0).child(line).child(words))
}

/// The menu of what is selected, under its button.
fn more(app: &mut App) {
    let Some(r) = rect_of("korat-sel-more") else { return };
    close_popups(app);
    end_typing(app);
    tree_path().set(Vec::new());
    app.graph.menu = Some(Menu { x: r.x, y: r.bottom() + 6.0, gx: 0.0, gy: 0.0, node: app.graph.sel.last().copied(), cell: None, io: None });
    repaint();
}
