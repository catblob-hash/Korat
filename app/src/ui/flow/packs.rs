//! Packs, groups and the open pack's panels on the canvas, the trail of packs opened, and their menus.

use super::*;
use crate::graph::{GROUP_COLORS, Group, Pack, io_geom};

/// The key of the trail of packs opened.
pub(super) const TRAIL: &str = "korat-graph-trail";

/// A slot's place (canvas) on a node or a pack: an input (`input`) or an output.
pub(super) fn slot_pos(g: &Graph, item: u64, k: usize, input: bool) -> Option<(f32, f32)> {
    let gm = match g.node(item) {
        Some(n) => geom(n),
        None => pack_geom(g.pack(item)?),
    };
    let q = if input { gm.inputs.get(k) } else { gm.outputs.get(k) }.copied()?;
    (!q.0.is_nan()).then_some(q)
}

/// A group, as ComfyUI draws one: a tinted ground under its nodes, its title at the top.
#[allow(clippy::too_many_arguments)]
pub(super) fn group(ui: &mut Ui<'_>, g: &Graph, gr: &Group, sc: impl Fn((f32, f32)) -> (f32, f32), z: f32, p: &Palette, hit: Hit, view: Rect) {
    let (x, y) = sc((gr.x, gr.y));
    let s = rect(x, y, gr.w * z, gr.h * z);
    if !s.inset(-20.0).intersects(&view) {
        return;
    }
    let c = Color::rgb(GROUP_COLORS.get(gr.color).map_or(GROUP_COLORS[0].1, |c| c.1));
    let radius = 14.0 * z;
    let head = GROUP_TITLE_H * z;
    let selected = g.is_sel(gr.id);
    if selected {
        // (the outline right around it; the ground under its tint, which the outline would show through)
        ui.fill(s.inset(-GAP), radius + GAP, p.solid);
        ui.fill(s, radius, p.ground);
    }
    // (faint in the dark: the nodes on it stand out by their shade)
    ui.block(s, radius, c.with_alpha(if theme().dark { 0.16 } else { 0.26 }));
    if z >= 0.25 {
        let ty = scaled(BODY_STRONG, z * 1.15);
        ui.label_ellipsis(x + 14.0 * z, y + (head - ty.line) * 0.5, s.w - 28.0 * z, &tx(&gr.name()), &ty, p.text);
    }
    if selected || matches!(hit, Hit::Resize(id, _) if id == gr.id) {
        grip(ui, s, z, p);
    }
}

/// A pack: a node whose slots are the ones it lets out, over another tile for the nodes in it.
#[allow(clippy::too_many_arguments)]
pub(super) fn pack(ui: &mut Ui<'_>, app: &App, pk: &Pack, sc: impl Fn((f32, f32)) -> (f32, f32) + Copy, z: f32, p: &Palette, f: Frame, view: Rect) {
    let g = &app.graph;
    let gm = pack_geom(pk);
    let (x, y) = sc((gm.x, gm.y));
    let (w, h) = (gm.w * z, gm.h * z);
    let s = rect(x, y, w, h);
    if !s.inset(-40.0).intersects(&view) {
        return;
    }
    let detail = z >= 0.45;
    let radius = NODE_R * z;
    let state = g.pack_state(pk.id);
    let bypassed = g.pack_bypassed(pk.id);
    let outline = if bypassed { g.is_sel(pk.id).then_some(p.solid) } else { outline_of(&state, g.is_sel(pk.id), p) };
    // (the tile behind, the ground between it and the pack's outline or the pack)
    let gap = GAP * if outline.is_some() { 2.0 } else { 1.0 };
    ui.block(rect(x + 7.0 * z + gap, y + 7.0 * z + gap, w, h), radius, p.raise);
    ui.fill(s.inset(-gap), radius + gap, p.ground);
    if bypassed { tile(ui, s, z, outline, &pale(p)) } else { tile(ui, s, z, outline, p) }
    let faint = Faint::begin(ui, bypassed);
    if detail {
        let tag = (matches!(state, State::Failed(_)) && !bypassed).then_some("出错");
        title(ui, s, z, &tx(&pk.name()), tag.map(|s| (tx(s).to_string(), tag_color(&state, p))), p);
    }
    let sty = scaled(CAPTION, z);
    // (a name has the whole width where nothing is on the other side of its row)
    let room = |shared: bool| if shared { w * 0.5 - 20.0 * z } else { w - 30.0 * z };
    for (k, slot) in pk.ins.iter().enumerate() {
        let ty = g.shown_in(*slot);
        let (px, py) = sc(gm.inputs[k]);
        socket(ui, (px, py), z, ty, look(f, pk.id, k, true, g.in_slot(*slot).unwrap_or(&ANY), ty), p);
        if detail {
            ui.label_ellipsis(x + TITLE_X * z, py - sty.line * 0.5, room(k < pk.outs.len()), &slot_name(g, pk, false, k), &sty, p.sub);
        }
    }
    for (k, slot) in pk.outs.iter().enumerate() {
        let ty = g.out_ty(*slot).unwrap_or(Ty::Any);
        let (px, py) = sc(gm.outputs[k]);
        socket(ui, (px, py), z, ty, look(f, pk.id, k, false, &ANY, ty), p);
        if detail {
            let name = slot_name(g, pk, true, k);
            let tw = ui.measure(&name, &sty).min(room(k < pk.ins.len()));
            ui.label_ellipsis(x + w - TITLE_X * z - tw, py - sty.line * 0.5, tw + 1.0, &name, &sty, p.sub);
        }
    }
    if detail {
        let count = g.under(pk.id).len();
        let words = tx(&format!("{count} 个节点"));
        ui.label(x + TITLE_X * z, s.bottom() - (PACK_FOOT_LINE + 8.0) * z, &words, &sty, p.dim);
    }
    faint.end(ui, s, z, pk.bypassed && detail, p);
    if let State::Failed(e) = &state
        && detail
        && !bypassed
    {
        failed(ui, e, rect(x, y + h + 14.0 * z, w * 1.6, 0.0), z, p);
    }
}

/// The height of the line under a pack's slots' words (canvas).
const PACK_FOOT_LINE: f32 = 14.0;
/// A slot of which only the type counts.
static ANY: graph::SlotDef = graph::slot_of("", Ty::Any);

/// The open pack's panels' wires: from its input panel into the slots it lets in, from the slots it lets out into
/// its output panel.
pub(super) fn io_wires(ui: &mut Ui<'_>, g: &Graph, pk: &Pack, sc: impl Fn((f32, f32)) -> (f32, f32), z: f32, width: f32, p: &Palette) {
    let gi = io_geom(pk, false);
    for (k, slot) in pk.ins.iter().enumerate() {
        if let (Some(b), Some(&a)) = (g.in_at(*slot), gi.outputs.get(k)) {
            curve(ui, sc(a), sc(b), z, width, wire_rest(g.in_ty(*slot).unwrap_or(Ty::Any), p));
        }
    }
    let go = io_geom(pk, true);
    for (k, slot) in pk.outs.iter().enumerate() {
        if let (Some(a), Some(&b)) = (g.out_at(*slot), go.inputs.get(k)) {
            curve(ui, sc(a), sc(b), z, width, wire_rest(g.out_ty(*slot).unwrap_or(Ty::Any), p));
        }
    }
}

/// The open pack's input and output panels (ComfyUI's subgraph input and output nodes): a row per slot let through;
/// a loose wire of the right side dropped on one lets its slot out.
pub(super) fn io_panels(ui: &mut Ui<'_>, g: &Graph, pk: &Pack, sc: impl Fn((f32, f32)) -> (f32, f32) + Copy, z: f32, p: &Palette, f: Frame) {
    let sty = scaled(CAPTION, z);
    for out in [false, true] {
        let gm = io_geom(pk, out);
        let id = if out { IO_OUT } else { IO_IN };
        let (x, y) = sc((gm.x, gm.y));
        let s = rect(x, y, gm.w * z, gm.h * z);
        // (a loose wire of this side may be let go on it)
        let target = f.loose.is_some_and(|l| l.carries() == out);
        tile(ui, s, z, (target || g.is_sel(id)).then_some(p.solid), p);
        if z >= 0.45 {
            title(ui, s, z, &tx(if out { "输出" } else { "输入" }), None, p);
        }
        let dots = if out { &gm.inputs } else { &gm.outputs };
        for (k, &q) in dots.iter().enumerate() {
            let slot = if out { pk.outs[k] } else { pk.ins[k] };
            let ty = if out { g.out_ty(slot) } else { g.in_ty(slot) }.unwrap_or(Ty::Any);
            let (px, py) = sc(q);
            if f.hit == Hit::Io(out, k) {
                ui.fill(rect(x + PAD * z, py - SLOT_H * z * 0.5, s.w - PAD * 2.0 * z, SLOT_H * z), ROW_R * z, p.well);
            }
            socket(ui, (px, py), z, ty, Look::default(), p);
            if z >= 0.45 {
                let name = slot_name(g, pk, out, k);
                let room = s.w - TITLE_X * 2.0 * z;
                if out {
                    ui.label_ellipsis(x + TITLE_X * z, py - sty.line * 0.5, room, &name, &sty, p.sub);
                } else {
                    let tw = ui.measure(&name, &sty).min(room);
                    ui.label_ellipsis(s.right() - TITLE_X * z - tw, py - sty.line * 0.5, tw + 1.0, &name, &sty, p.sub);
                }
            }
        }
    }
}

/// Where the canvas is: the workflow, then each pack opened; a click goes back out to it.
pub(super) fn trail(app: &App) -> E {
    let t = theme();
    let g = &app.graph;
    let crumb = |level: u64, label: String, current: bool| -> E {
        let mut c = row().key(("korat-graph-crumb", level)).h(24.0).px(8.0).items_center().radius(6.0).child(text(label).ty(if current { CAPTION_STRONG } else { CAPTION }).color(if current { t.text_primary } else { t.text_secondary }).nowrap());
        if !current {
            c = c.hover_bg(t.subtle_hover).press_bg(t.subtle_pressed).on_click(move |app: &mut App| graph::leave_to(app, level));
        }
        c
    };
    let mut r = row().key(TRAIL).absolute().top(14.0).left(14.0 + super::super::side::left_taken(app)).p(3.0).gap(1.0).items_center().radius(9.0).bg(palette().tile).on_double_click(|_: &mut App| {}).child(crumb(0, "工作流".into(), false));
    let packs = g.trail();
    for (i, pid) in packs.iter().enumerate() {
        r = r.child(icon("ChevronRight", 11.0).color(t.text_tertiary));
        r = r.child(crumb(*pid, g.pack(*pid).map(Pack::name).unwrap_or_default(), i + 1 == packs.len()));
    }
    r
}

// ---------------------------------------------------------------- menus

/// The menu of several things selected.
pub(super) fn sel_items(app: &App) -> Vec<Item> {
    let mut rows: Vec<Item> = selection::run_item(app).into_iter().collect();
    let pack = Item::act("转换为子图", graph::pack_sel).icon("Package").hint("⌘⇧E");
    rows.push(if rows.is_empty() { pack } else { pack.separated() });
    rows.push(Item::act("创建分组", graph::group_sel).icon("Square").hint("⌘G"));
    rows.extend(selection::bypass_item(app, app.graph.sel.clone()));
    rows.extend([
        Item::act(if graph::sel_all_collapsed(app) { "展开" } else { "折叠" }, graph::toggle_collapsed_sel).icon(if graph::sel_all_collapsed(app) { "ChevronDown" } else { "ChevronRight" }).hint("⌥C"),
        Item::act("复制", graph::copy).icon("Copy").hint("⌘C").separated(),
        Item::act("创建副本", graph::duplicate).icon("CopyPlus").hint("⌘D"),
        Item::act("删除", |app: &mut App| {
            let ids = app.graph.sel.clone();
            graph::remove_items(app, &ids);
        })
        .icon("Trash2")
        .hint("⌫")
        .danger()
        .separated(),
    ]);
    rows
}

pub(super) fn pack_items(app: &App, id: u64) -> Vec<Item> {
    let mut rows = vec![
        Item::act("打开", move |app: &mut App| graph::open_pack(app, id)).icon("Maximize2").hint("双击"),
        Item::act("展开子图", move |app: &mut App| graph::unpack(app, id)).icon("Blocks"),
    ];
    rows.extend(selection::bypass_item(app, vec![id]));
    rows.extend([
        Item::act("重命名", move |app: &mut App| open_typing(app, id, "", 0, None)).icon("Pencil").separated(),
        Item::act("复制", graph::copy).icon("Copy").hint("⌘C"),
        Item::act("创建副本", graph::duplicate).icon("CopyPlus").hint("⌘D"),
        Item::act("删除", move |app: &mut App| graph::remove_items(app, &[id])).icon("Trash2").hint("⌫").danger(),
    ]);
    rows
}

pub(super) fn group_items(app: &App, id: u64) -> Vec<Item> {
    let cur = app.graph.group(id).map_or(0, |q| q.color);
    let colors: Vec<Item> = GROUP_COLORS
        .iter()
        .enumerate()
        .map(|(i, (name, rgb))| {
            Item::act(*name, move |app: &mut App| {
                if let Some(q) = app.graph.group_mut(id) {
                    q.color = i;
                }
                graph::save(app);
            })
            .icon("Square")
            .color(Color::rgb(*rgb))
            .checked(i == cur)
        })
        .collect();
    let mut rows = vec![
        Item::act("重命名", move |app: &mut App| open_typing(app, id, "", 0, None)).icon("Pencil").hint("双击标题"),
        Item::sub("颜色", move || colors.clone()).icon("Palette"),
        Item::act("适应节点", move |app: &mut App| graph::fit_group(app, id)).icon("Scan"),
        Item::act("选中组内节点", move |app: &mut App| {
            app.graph.sel = app.graph.group_members(id);
            repaint();
        })
        .icon("ListChecks"),
    ];
    // (the nodes in it: a frame around them is no part of a run)
    rows.extend(selection::bypass_item(app, vec![id]));
    rows.extend([
        Item::act("删除分组", move |app: &mut App| graph::remove_items(app, &[id])).icon("Trash2").hint("⌫").separated(),
        Item::act("删除分组和节点", move |app: &mut App| {
            let mut ids = app.graph.group_members(id);
            ids.push(id);
            graph::remove_items(app, &ids);
        })
        .icon("Trash2")
        .danger(),
    ]);
    rows
}

/// A row of the open pack's panels.
pub(super) fn io_items(out: bool, k: usize) -> Vec<Item> {
    vec![Item::act("移除接口", move |app: &mut App| graph::unexpose(app, out, k)).icon("X")]
}

/// The name a pack's slot shows: the node's slot's, with the node's name where two would read the same.
fn slot_name(g: &Graph, p: &Pack, out: bool, k: usize) -> String {
    let list = if out { &p.outs } else { &p.ins };
    let name = |(n, s): (u64, usize)| {
        let n = g.node(n)?;
        let sd = if out { def(n.op).outputs.get(s) } else { def(n.op).inputs.get(s) }?;
        Some((n, slot_words(g, n, s, out, sd)))
    };
    let Some((n, own)) = list.get(k).copied().and_then(name) else { return String::new() };
    let twice = list.iter().filter(|s| name(**s).is_some_and(|(_, x)| x == own)).count() > 1;
    if twice { format!("{} · {own}", tx(&n.name())) } else { own }
}
