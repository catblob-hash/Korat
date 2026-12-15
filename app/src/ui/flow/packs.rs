//! Packs, groups and the open pack's panels on the canvas, the trail of packs opened, and their menus.

use super::*;
use crate::graph::{GROUP_COLORS, Group, Pack, io_geom};

/// A slot's place (canvas) on a node or a pack: an input (`input`) or an output.
pub(super) fn slot_pos(g: &Graph, item: u64, k: usize, input: bool) -> Option<(f32, f32)> {
    let gm = match g.node(item) {
        Some(n) => geom(n),
        None => pack_geom(g.pack(item)?),
    };
    let q = if input { gm.inputs.get(k) } else { gm.outputs.get(k) }.copied()?;
    (!q.0.is_nan()).then_some(q)
}

/// A group, as ComfyUI draws one: a tinted box with its title in a band along the top.
#[allow(clippy::too_many_arguments)]
pub(super) fn group(ui: &mut Ui<'_>, g: &Graph, gr: &Group, sc: impl Fn((f32, f32)) -> (f32, f32), z: f32, p: &Pal, hit: Hit, view: Rect) {
    let (x, y) = sc((gr.x, gr.y));
    let s = rect(x, y, gr.w * z, gr.h * z);
    if !s.inset(-20.0).intersects(&view) {
        return;
    }
    let c = Color::rgb(GROUP_COLORS.get(gr.color).map_or(GROUP_COLORS[0].1, |c| c.1));
    let radius = 6.0 * z;
    let head = GROUP_TITLE_H * z;
    ui.fill(s, radius, c.with_alpha(0.22));
    ui.fill_radii(rect(x, y, s.w, head), [radius, radius, 0.0, 0.0], c.with_alpha(0.5));
    let selected = g.is_sel(gr.id);
    ui.card(s, radius, Color::TRANSPARENT, if selected { p.selected } else { c.with_alpha(0.75) });
    if z >= 0.25 {
        let ty = scaled(BODY_STRONG, z * 1.15);
        ui.label_ellipsis(x + 10.0 * z, y + (head - ty.line) * 0.5, s.w - 20.0 * z, &tx(&gr.name()), &ty, p.title_text);
    }
    if selected || matches!(hit, Hit::Resize(id, _) if id == gr.id) {
        let (cx, cy) = (s.right() - 3.0 * z, s.bottom() - 3.0 * z);
        for k in [5.0, 9.0] {
            ui.line(cx - k * z, cy, cx, cy - k * z, 1.2, p.widget_label);
        }
    }
}

/// A pack: a node whose slots are the ones it lets out, over a card or two for the nodes in it.
#[allow(clippy::too_many_arguments)]
pub(super) fn pack(ui: &mut Ui<'_>, app: &App, pk: &Pack, sc: impl Fn((f32, f32)) -> (f32, f32) + Copy, z: f32, p: &Pal, t: &Theme, hit: Hit, loose: Option<(Ty, bool)>, snapped: Option<(u64, usize)>, view: Rect) {
    let g = &app.graph;
    let gm = pack_geom(pk);
    let (x, y) = sc((gm.x, gm.y));
    let (w, h) = (gm.w * z, gm.h * z);
    let s = rect(x, y, w, h);
    if !s.inset(-40.0).intersects(&view) {
        return;
    }
    let selected = g.is_sel(pk.id);
    let detail = z >= 0.45;
    let radius = 8.0 * z;
    let head = TITLE_H * z;
    let shadow = Color::rgb(0x000000).with_alpha(if t.dark { 0.45 } else { 0.12 });
    let back = rect(x + 6.0 * z, y + 6.0 * z, w, h);
    ui.fill(rect(back.x + 2.0 * z, back.y + 3.0 * z, w, h), radius, shadow);
    ui.fill(back, radius, p.title);
    ui.card(back, radius, Color::TRANSPARENT, p.widget_line);
    ui.fill(rect(x + 2.0 * z, y + 3.0 * z, w, h), radius, shadow);
    ui.fill(s, radius, p.node);
    ui.fill_radii(rect(x, y, w, head), [radius, radius, 0.0, 0.0], p.title);
    let state = g.pack_state(pk.id);
    let edge = match &state {
        State::Running => Some(p.running),
        State::Failed(_) => Some(p.error),
        _ if selected => Some(p.selected),
        _ => None,
    };
    if let Some(c) = edge {
        ui.card(s.inset(-1.0), radius + 1.0, Color::TRANSPARENT, c);
        ui.card(s.inset(-2.0), radius + 2.0, Color::TRANSPARENT, c.fade(0.6));
    }
    if detail {
        let ty = scaled(BODY_SMALL_STRONG, z);
        ui.named_icon("Package", x + 14.0 * z, y + head * 0.5, 13.0 * z, p.title_text.fade(0.6), 0.0);
        let tag = match &state {
            State::Running => Some(("运行中", p.running)),
            State::Waiting => Some(("排队", p.widget_label)),
            State::Failed(_) => Some(("出错", p.error)),
            _ => None,
        };
        let fty = scaled(FINE, z);
        let tag = tag.map(|(s, c)| (tx(s), c));
        let tag_w = tag.as_ref().map(|(s, _)| ui.measure(s, &fty) + 12.0 * z).unwrap_or(0.0);
        ui.label_ellipsis(x + 27.0 * z, y + (head - ty.line) * 0.5, w - 37.0 * z - tag_w, &tx(&pk.name()), &ty, if selected { p.selected } else { p.title_text });
        if let Some((tag, color)) = tag {
            ui.label_right(x + w - 10.0 * z, y + (head - fty.line) * 0.5, &tag, &fty, color);
        }
    }
    let sty = scaled(FINE, z);
    let rad = 5.0 * z.max(0.6);
    for (k, slot) in pk.ins.iter().enumerate() {
        let ty = g.in_ty(*slot).unwrap_or(Ty::Any);
        let (px, py) = sc(gm.inputs[k]);
        let wired = g.input_of(slot.0, slot.1).is_some_and(|src| g.repr(src.0).is_some_and(|r| r != pk.id));
        let fits = matches!(loose, Some((lt, true)) if lt.fits(ty));
        let hot = hit == Hit::Input(pk.id, k) || fits;
        let color = if loose.is_some_and(|(lt, from)| from && !lt.fits(ty)) { ty_color(ty).fade(0.3) } else { ty_color(ty) };
        let snap_here = matches!(loose, Some((_, true))) && snapped == Some((pk.id, k));
        if snap_here {
            dot(ui, px, py, rad * 2.2, true, color.fade(0.35), p.node);
        }
        dot(
            ui,
            px,
            py,
            if snap_here {
                rad * 1.6
            } else if hot {
                rad * 1.35
            } else {
                rad
            },
            wired || hot,
            color,
            p.node,
        );
        if detail {
            // (the whole width where no output is on the row)
            let room = if k < pk.outs.len() { w * 0.5 - 20.0 * z } else { w - 30.0 * z };
            ui.label_ellipsis(px + 10.0 * z, py - sty.line * 0.5, room, &tx(&g.pack_slot_name(pk, false, k)), &sty, p.slot_text);
        }
    }
    for (k, slot) in pk.outs.iter().enumerate() {
        let ty = g.out_ty(*slot).unwrap_or(Ty::Any);
        let (px, py) = sc(gm.outputs[k]);
        let wired = g.wires.iter().any(|wi| wi.from == slot.0 && wi.out == slot.1 && g.repr(wi.to).is_some_and(|r| r != pk.id));
        let fits = matches!(loose, Some((lt, false)) if ty.fits(lt));
        let hot = hit == Hit::Output(pk.id, k) || fits;
        let color = if loose.is_some_and(|(lt, from)| !from && !ty.fits(lt)) { ty_color(ty).fade(0.3) } else { ty_color(ty) };
        let snap_here = matches!(loose, Some((_, false))) && snapped == Some((pk.id, k));
        if snap_here {
            dot(ui, px, py, rad * 2.2, true, color.fade(0.35), p.node);
        }
        dot(
            ui,
            px,
            py,
            if snap_here {
                rad * 1.6
            } else if hot {
                rad * 1.35
            } else {
                rad
            },
            wired || hot,
            color,
            p.node,
        );
        if detail {
            let name = tx(&g.pack_slot_name(pk, true, k));
            let room = if k < pk.ins.len() { w * 0.5 - 20.0 * z } else { w - 30.0 * z };
            let tw = ui.measure(&name, &sty).min(room);
            ui.label_ellipsis(px - 10.0 * z - tw, py - sty.line * 0.5, tw + 1.0, &name, &sty, p.slot_text);
        }
    }
    if detail {
        let count = g.under(pk.id).len();
        let words = tx(&format!("{count} 个节点"));
        ui.label(x + 12.0 * z, s.bottom() - (PACK_FOOT_LINE + 6.0) * z, &words, &sty, p.widget_label);
    }
    if let State::Failed(e) = &state
        && detail
    {
        let fty = scaled(CAPTION, z);
        let e = tx(e);
        let e = &*e;
        let tw = ui.measure(e, &fty).min(w * 1.6);
        let r = rect(x, y + h + 10.0 * z, tw + 16.0 * z, fty.line + 8.0 * z);
        ui.fill(r, 5.0 * z, p.error.with_alpha(0.9));
        ui.label_ellipsis(r.x + 8.0 * z, r.y + 4.0 * z, tw, e, &fty, Color::rgb(0xFFFFFF));
    }
}

/// The height of the line under a pack's slots' words (canvas).
const PACK_FOOT_LINE: f32 = 14.0;

/// The open pack's panels' wires: from its input panel into the slots it lets in, from the slots it lets out into
/// its output panel.
pub(super) fn io_wires(ui: &mut Ui<'_>, g: &Graph, pk: &Pack, sc: impl Fn((f32, f32)) -> (f32, f32), z: f32, width: f32) {
    let gi = io_geom(pk, false);
    for (k, slot) in pk.ins.iter().enumerate() {
        if let (Some(b), Some(&a)) = (g.in_at(*slot), gi.outputs.get(k)) {
            curve(ui, sc(a), sc(b), z, width, ty_color(g.in_ty(*slot).unwrap_or(Ty::Any)).fade(0.85));
        }
    }
    let go = io_geom(pk, true);
    for (k, slot) in pk.outs.iter().enumerate() {
        if let (Some(a), Some(&b)) = (g.out_at(*slot), go.inputs.get(k)) {
            curve(ui, sc(a), sc(b), z, width, ty_color(g.out_ty(*slot).unwrap_or(Ty::Any)).fade(0.85));
        }
    }
}

/// The open pack's input and output panels (ComfyUI's subgraph input and output nodes): a row per slot let through;
/// a loose wire of the right side dropped on one lets its slot out.
#[allow(clippy::too_many_arguments)]
pub(super) fn io_panels(ui: &mut Ui<'_>, g: &Graph, pk: &Pack, sc: impl Fn((f32, f32)) -> (f32, f32) + Copy, z: f32, p: &Pal, t: &Theme, hit: Hit, loose: Option<(Ty, bool)>) {
    let sty = scaled(FINE, z);
    let rad = 5.0 * z.max(0.6);
    for out in [false, true] {
        let gm = io_geom(pk, out);
        let id = if out { IO_OUT } else { IO_IN };
        let (x, y) = sc((gm.x, gm.y));
        let s = rect(x, y, gm.w * z, gm.h * z);
        let radius = 8.0 * z;
        let head = TITLE_H * z;
        let target = loose.is_some_and(|(_, from)| from == out);
        ui.fill(rect(x + 2.0 * z, y + 3.0 * z, s.w, s.h), radius, Color::rgb(0x000000).with_alpha(if t.dark { 0.45 } else { 0.12 }));
        ui.fill(s, radius, p.node);
        ui.fill_radii(rect(x, y, s.w, head), [radius, radius, 0.0, 0.0], p.title);
        let edge = if target {
            Some(t.accent)
        } else if g.is_sel(id) {
            Some(p.selected)
        } else {
            None
        };
        if let Some(c) = edge {
            ui.card(s.inset(-1.0), radius + 1.0, Color::TRANSPARENT, c);
        }
        if z >= 0.45 {
            let ty = scaled(BODY_SMALL_STRONG, z);
            ui.named_icon(if out { "ArrowRight" } else { "LogIn" }, x + 14.0 * z, y + head * 0.5, 13.0 * z, p.title_text.fade(0.6), 0.0);
            ui.label(x + 27.0 * z, y + (head - ty.line) * 0.5, &tx(if out { "输出" } else { "输入" }), &ty, p.title_text);
        }
        let dots = if out { &gm.inputs } else { &gm.outputs };
        for (k, &q) in dots.iter().enumerate() {
            let slot = if out { pk.outs[k] } else { pk.ins[k] };
            let ty = if out { g.out_ty(slot) } else { g.in_ty(slot) }.unwrap_or(Ty::Any);
            let (px, py) = sc(q);
            if hit == Hit::Io(out, k) {
                ui.fill(rect(x + 4.0 * z, py - SLOT_H * z * 0.5, s.w - 8.0 * z, SLOT_H * z), 4.0 * z, p.widget);
            }
            dot(ui, px, py, rad, true, ty_color(ty), p.node);
            if z >= 0.45 {
                let name = tx(&g.pack_slot_name(pk, out, k));
                let room = s.w - 30.0 * z;
                if out {
                    ui.label_ellipsis(px + 10.0 * z, py - sty.line * 0.5, room, &name, &sty, p.slot_text);
                } else {
                    let tw = ui.measure(&name, &sty).min(room);
                    ui.label_ellipsis(px - 10.0 * z - tw, py - sty.line * 0.5, tw + 1.0, &name, &sty, p.slot_text);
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
    let mut r = row().key("korat-graph-trail").absolute().top(8.0).left(8.0 + super::super::side::left_taken(app)).p(2.0).gap(1.0).items_center().radius(8.0).bg(t.layer.with_alpha(0.92)).border(t.card_stroke).child(crumb(0, "工作流".into(), false));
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
    let n = app.graph.sel.len();
    vec![
        Item::act(format!("打包这 {n} 个"), graph::pack_sel).icon("Package").hint("⌘⇧E"),
        Item::act("建分组", graph::group_sel).icon("Square").hint("⌘G"),
        Item::act(if graph::sel_all_collapsed(app) { "展开" } else { "收起" }, graph::toggle_collapsed_sel).icon(if graph::sel_all_collapsed(app) { "ChevronDown" } else { "ChevronRight" }).hint("⌥C"),
        Item::act("复制", graph::copy).icon("Copy").hint("⌘C").separated(),
        Item::act("复制一份", graph::duplicate).icon("CopyPlus").hint("⌘D"),
        Item::act("删除", |app: &mut App| {
            let ids = app.graph.sel.clone();
            graph::remove_items(app, &ids);
        })
        .icon("Trash2")
        .hint("⌫")
        .danger()
        .separated(),
    ]
}

pub(super) fn pack_items(id: u64) -> Vec<Item> {
    vec![
        Item::act("打开", move |app: &mut App| graph::open_pack(app, id)).icon("Maximize2").hint("双击"),
        Item::act("解包", move |app: &mut App| graph::unpack(app, id)).icon("Blocks"),
        Item::act("重命名", move |app: &mut App| open_typing(app, id, "", 0, None)).icon("Pencil").separated(),
        Item::act("复制", graph::copy).icon("Copy").hint("⌘C"),
        Item::act("复制一份", graph::duplicate).icon("CopyPlus").hint("⌘D"),
        Item::act("删除", move |app: &mut App| graph::remove_items(app, &[id])).icon("Trash2").hint("⌫").danger(),
    ]
}

pub(super) fn group_items(app: &App, id: u64) -> Vec<Item> {
    let cur = app.graph.group(id).map_or(0, |q| q.color);
    let colors = GROUP_COLORS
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
    vec![
        Item::act("重命名", move |app: &mut App| open_typing(app, id, "", 0, None)).icon("Pencil").hint("双击标题"),
        Item::sub("颜色", colors).icon("Palette"),
        Item::act("贴合里面的节点", move |app: &mut App| graph::fit_group(app, id)).icon("Scan"),
        Item::act("选中里面的节点", move |app: &mut App| {
            app.graph.sel = app.graph.group_members(id);
            repaint();
        })
        .icon("ListChecks"),
        Item::act("删除分组", move |app: &mut App| graph::remove_items(app, &[id])).icon("Trash2").hint("⌫").separated(),
        Item::act("连同里面的节点删除", move |app: &mut App| {
            let mut ids = app.graph.group_members(id);
            ids.push(id);
            graph::remove_items(app, &ids);
        })
        .icon("Trash2")
        .danger(),
    ]
}

/// A row of the open pack's panels.
pub(super) fn io_items(out: bool, k: usize) -> Vec<Item> {
    vec![Item::act("不再露出", move |app: &mut App| graph::unexpose(app, out, k)).icon("X")]
}
