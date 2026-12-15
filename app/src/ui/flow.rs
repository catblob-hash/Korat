//! The workflow canvas, ComfyUI's way: nodes with a title bar, typed coloured slots (inputs left, outputs right),
//! their parameters as widgets in the node, pictures under them; wires coloured by type. The right button adds nodes.
//! Grid, wires and nodes are painted by hand so all of it zooms; multiline text boxes are real fields laid over the
//! canvas. As ComfyUI: ⌃ (or ⌘) and a drag selects with a box, ⇧ adds to the selection; what is selected moves, copies
//! (⌘C / ⌘V, ⌘⇧V keeping the wires coming in, ⌘D), groups (⌘G) and packs into one (⌘⇧E; see `graph::items`).
//! A loose wire snaps to the nearest slot that takes it. Nodes, packs and groups resize by any edge or corner.
//!
//! Panning, dragging and the wheel are applied before the frame is built ([`pre_frame`]), so what moves is drawn where
//! the pointer is in the same frame, not one behind. The wheel zooms about the pointer. With snapping on, a dragged
//! item's corner (and a resized node's size) lands on the grid; what moves with it moves by as much.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use super::el::*;
use crate::i18n::tr as tx;
use fluent::theme::*;
use fluent::ui::{CursorKind, Input};
use fluent::{Key, KeyPress, Rect, Theme, Ui, rect};
use serde_json::{Value, json};

use crate::app::{App, ViewTarget};
use crate::graph::{
    self, B, CATEGORIES, Drag, EditorKind, GROUP_TITLE_H, Graph, Hit, IO_IN, IO_OUT, L, LoraPart, MIN_W, Menu, Node, Op, Part, R, SLOT_H, Search, Src, State, T, TITLE_H, Ty, W, choices, def, defs, geom, lora_parts, lora_row_rects, need_h, pack_geom,
    shown_value, snap, stepped, typed,
};
use crate::pics::Pic;

use super::widgets::{E, fit, paint_svg, tool};
use super::{GRAPH_CANVAS, MOD_CMD, MOD_CTRL, MOD_SHIFT, mods};

mod packs;

// ---------------------------------------------------------------- colours

/// ComfyUI's palette, dark and light.
struct Pal {
    canvas: Color,
    grid: Color,
    grid_major: Color,
    node: Color,
    title: Color,
    title_text: Color,
    slot_text: Color,
    widget: Color,
    widget_line: Color,
    widget_text: Color,
    widget_label: Color,
    selected: Color,
    running: Color,
    error: Color,
}

fn pal(t: &Theme) -> Pal {
    let hex = Color::rgb;
    if t.dark {
        Pal {
            canvas: hex(0x1E1E1E),
            grid: hex(0x262626),
            grid_major: hex(0x2E2E2E),
            node: hex(0x353535),
            title: hex(0x2A2A2A),
            title_text: hex(0xD0D0D0),
            slot_text: hex(0xAAAAAA),
            widget: hex(0x222222),
            widget_line: hex(0x555555),
            widget_text: hex(0xDDDDDD),
            widget_label: hex(0x999999),
            selected: hex(0xFFFFFF),
            running: hex(0x00E070),
            error: hex(0xFF4040),
        }
    } else {
        Pal {
            canvas: hex(0xEDEDED),
            grid: hex(0xE2E2E2),
            grid_major: hex(0xD6D6D6),
            node: hex(0xFAFAFA),
            title: hex(0xE4E4E4),
            title_text: hex(0x222222),
            slot_text: hex(0x444444),
            widget: hex(0xEFEFEF),
            widget_line: hex(0xC4C4C4),
            widget_text: hex(0x222222),
            widget_label: hex(0x777777),
            selected: hex(0x333333),
            running: hex(0x23A455),
            error: hex(0xD93030),
        }
    }
}

/// The colours of the slot types.
pub fn ty_color(ty: Ty) -> Color {
    match ty {
        Ty::Image => Color::rgb(0x64B5F6),
        Ty::Mask => Color::rgb(0x81C784),
        Ty::Text => Color::rgb(0xFFD54F),
        Ty::Video => Color::rgb(0xFF9CF9),
        Ty::Audio => Color::rgb(0x4DD0E1),
        Ty::Model => Color::rgb(0xB39DDB),
        Ty::Clip => Color::rgb(0xFFB74D),
        Ty::Vae => Color::rgb(0xF06292),
        Ty::Cond => Color::rgb(0xFFA726),
        Ty::Latent => Color::rgb(0xE0E0E0),
        Ty::Number => Color::rgb(0xA1887F),
        Ty::Bool => Color::rgb(0x90A4AE),
        Ty::Any => Color::rgb(0x9E9E9E),
    }
}

pub fn op_icon(op: Op) -> &'static str {
    match op {
        Op::LoadModel => "Box",
        Op::LoadTe => "BookOpen",
        Op::LoadVae => "Package",
        Op::EncodeQwen | Op::EncodeMoss | Op::EncodeKrea | Op::EncodeIdeogram | Op::EncodeH3 | Op::OldEncode => "FolderInput",
        Op::Sample => "Sparkles",
        Op::EmptyLatent => "Square",
        Op::VaeEncode => "Blocks",
        Op::LatentMask => "SquareX",
        Op::VaeDecode | Op::OldDecode => "Image",
        Op::Upscale => "ZoomIn",
        Op::VideoH3 | Op::VideoVidu => "Play",
        Op::TextGen => "Bot",
        Op::LoadAudio => "Volume2",
        Op::LoadImage => "ImagePlus",
        Op::Preview => "Monitor",
        Op::Save => "Download",
        Op::Scale => "Shrink",
        Op::ScaleBy => "ZoomIn",
        Op::ScalePixels => "Maximize",
        Op::ScaleSide => "Maximize2",
        Op::Crop => "Crosshair",
        Op::Pad => "SquareArrowOutUpRight",
        Op::Adjust => "SlidersHorizontal",
        Op::Blend => "Palette",
        Op::Composite => "CopyPlus",
        Op::ImageToMask => "ScanSearch",
        Op::SolidMask => "SquareCheck",
        Op::MaskCombine => "Blocks",
        Op::MaskAdjust => "Scan",
        Op::Text => "TextCursorInput",
        Op::LoadVideo => "MonitorPlay",
        Op::VideoFrames => "Images",
        Op::ImageSize => "Info",
        Op::Rotate => "RotateCw",
        Op::SolidImage => "Square",
        Op::Stitch => "PanelRight",
        Op::ImageBatch => "Images",
        Op::ImagePick => "Filter",
        Op::MaskToImage => "Image",
        Op::MaskBounds => "Maximize",
        Op::Int => "PenLine",
        Op::Float => "Pencil",
        Op::Math => "Wrench",
        op => graph::more_icon(op).unwrap_or("Box"),
    }
}

fn scaled(ty: TypeStyle, z: f32) -> TypeStyle {
    TypeStyle { size: ty.size * z, line: ty.line * z, ..ty }
}

/// How near a slot a press counts as on it, on the canvas.
fn tol(z: f32) -> f32 {
    (10.0 / z).clamp(6.0, 20.0)
}

pub const ZOOM_MIN: f32 = 0.1;
pub const ZOOM_MAX: f32 = 4.0;
/// The zoom levels a wheel notch and the − / + buttons step through: fine around 100%, coarser away from it.
const ZOOM_LEVELS: [f32; 20] = [0.1, 0.15, 0.2, 0.25, 0.33, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0];
/// What one wheel line is in `Input::scroll` (see `main.rs`).
const WHEEL_LINE: f32 = 48.0;
/// Continuous zoom (trackpad, pinch) per pixel, log scale: about one level near 100% per wheel line.
pub const ZOOM_PER_PX: f32 = 0.0025;
/// How much further (log scale) a continuous zoom must push to leave 100% once it has stopped there.
const ZOOM_HOLD: f32 = 0.12;

/// The level `n` levels above (below, for `n` < 0) zoom `z`; from between two levels the first step lands on the next.
fn step_zoom(z: f32, n: i32) -> f32 {
    let mut z = z;
    for _ in 0..n.unsigned_abs() {
        z = if n > 0 { ZOOM_LEVELS.iter().copied().find(|&l| l > z * 1.001).unwrap_or(ZOOM_MAX) } else { ZOOM_LEVELS.iter().rev().copied().find(|&l| l < z / 1.001).unwrap_or(ZOOM_MIN) };
    }
    z
}

/// The zoom `d` (log scale) on from the graph's, for continuous input: crossing 100% stops there, and it moves on
/// only once [`ZOOM_HOLD`] more has been pushed the same way.
fn glide(g: &mut Graph, d: f32) -> f32 {
    let z0 = g.zoom;
    let mut d = d;
    if z0 == 1.0 {
        g.zoom_hold += d;
        if g.zoom_hold.abs() < ZOOM_HOLD {
            return 1.0;
        }
        d = g.zoom_hold - ZOOM_HOLD.copysign(g.zoom_hold);
    }
    g.zoom_hold = 0.0;
    let z1 = (z0 * d.exp()).clamp(ZOOM_MIN, ZOOM_MAX);
    if (z0 - 1.0) * (z1 - 1.0) < 0.0 { 1.0 } else { z1 }
}

/// Sets the zoom to `z1` keeping the canvas point at `(lx, ly)` (from the view's top-left corner) where it is.
fn zoom_about(g: &mut Graph, z1: f32, (lx, ly): (f32, f32)) {
    let z0 = g.zoom;
    g.pan = (lx - (lx - g.pan.0) * z1 / z0, ly - (ly - g.pan.1) * z1 / z0);
    g.zoom = z1;
}

// ---------------------------------------------------------------- before the frame

/// Applies the drag under way and the wheel before the frame is built, from the input of this frame.
pub fn pre_frame(app: &mut App, input: &mut Input) {
    if app.open.is_none() || app.dialog.is_some() || app.viewer.is_some() {
        return;
    }
    // (where the pointer is on the canvas: ⌘V puts what was copied there)
    if let (Some(r), Some((px, py))) = (graph::view_rect(), input.pointer) {
        let g = &mut app.graph;
        g.origin = (r.x, r.y);
        g.hover = g.to_canvas((r.x, r.y), px, py);
    }
    if input.down
        && let Some(p) = input.pointer
    {
        follow(app, p);
    }
    if let Some(r) = graph::view_rect() {
        wheel(app, r, input);
    }
}

/// The wheel over the canvas `r` zooms about the pointer (a trackpad's two fingers pan, when set so); it is used up.
fn wheel(app: &mut App, r: Rect, input: &mut Input) {
    let (sx, sy) = (input.scroll_x, input.scroll);
    if sx == 0.0 && sy == 0.0 {
        return;
    }
    let g = &app.graph;
    if g.menu.is_some() || g.search.is_some() || g.combo.is_some() || g.editor.is_some() {
        return;
    }
    let Some((px, py)) = input.pointer else {
        return;
    };
    if !r.contains(px, py) || super::side::over_panel(px, py) {
        return;
    }
    // (over a text box the wheel scrolls the text)
    let (gx, gy) = g.to_canvas((r.x, r.y), px, py);
    if let Hit::Widget(id, i, _) = g.hit(gx, gy, 0.0)
        && g.node(id).is_some_and(|n| matches!(def(n.op).widgets[i], W::Text { multiline: true, .. }))
        && g.zoom >= 0.5
    {
        return;
    }
    let g = &mut app.graph;
    if input.scroll_is_pixels && app.saved.trackpad_pans && !input.zoom_modifier {
        g.pan.0 += sx;
        g.pan.1 += sy;
    } else if sy != 0.0 {
        // (a mouse wheel steps through the levels as the buttons do, a notch a level, a few at most for a fast spin;
        // a trackpad or a pinch zooms smoothly and stops at 100% on the way through)
        let z1 = if input.scroll_is_pixels {
            glide(g, sy * ZOOM_PER_PX)
        } else {
            g.zoom_hold = 0.0;
            let n = (sy.abs() / WHEEL_LINE).round().clamp(1.0, 3.0) as i32;
            step_zoom(g.zoom, if sy > 0.0 { n } else { -n })
        };
        zoom_about(g, z1, (px - r.x, py - r.y));
    }
    input.scroll = 0.0;
    input.scroll_x = 0.0;
    repaint();
}

/// The drag under way follows the pointer `p` (window): the view, what is selected, a size, a loose wire.
fn follow(app: &mut App, p: (f32, f32)) {
    let grid = app.grid();
    let g = &mut app.graph;
    let (dx, dy) = (p.0 - g.press.0, p.1 - g.press.1);
    let z = g.zoom;
    match g.drag {
        Drag::Pan { start } => g.pan = (start.0 + dx, start.1 + dy),
        Drag::Move { id, start } => {
            // (the dragged item's corner on the grid; what moves with it, by as much)
            let (x, y) = (snap(start.0 + dx / z, grid), snap(start.1 + dy / z, grid));
            g.set_item_pos(id, x, y);
            for k in 0..g.moving.len() {
                let (m, sx, sy) = g.moving[k];
                g.set_item_pos(m, sx + x - start.0, sy + y - start.1);
            }
        }
        Drag::Resize { id, start, edges } => resize(g, id, start, edges, (dx / z, dy / z), grid),
        Drag::Wire { from, to, .. } => {
            let c = g.to_canvas(g.origin, p.0, p.1);
            let snap = wire_snap(g, from, to, c);
            g.drag = Drag::Wire { from, to, at: p, snap };
        }
        _ => {}
    }
}

/// A node, pack or group pulled by `edges` by (dx, dy) (canvas) from its rectangle `start`: never smaller than it needs
/// (a pack only gets wider); with snapping, the edges pulled land on the grid.
fn resize(g: &mut Graph, id: u64, (x0, y0, w0, h0): (f32, f32, f32, f32), e: u8, (dx, dy): (f32, f32), grid: f32) {
    let (min_w, min_h) = match g.node(id) {
        Some(n) => (MIN_W, need_h(n)),
        None if g.pack(id).is_some() => (MIN_W, h0),
        None => (160.0, GROUP_TITLE_H + 40.0),
    };
    let up = |v: f32, min: f32| if grid >= 1.0 { snap(v, grid).max((min / grid).ceil() * grid) } else { v.max(min) };
    let (mut x, mut y, mut w, mut h) = (x0, y0, w0, h0);
    if e & R != 0 {
        w = up(w0 + dx, min_w);
    }
    if e & B != 0 {
        h = up(h0 + dy, min_h);
    }
    if e & L != 0 {
        let right = x0 + w0;
        x = snap(x0 + dx, grid).min(right - min_w);
        w = right - x;
    }
    if e & T != 0 {
        let bottom = y0 + h0;
        y = snap(y0 + dy, grid).min(bottom - min_h);
        h = bottom - y;
    }
    if let Some(n) = g.node_mut(id) {
        (n.x, n.y, n.w, n.h) = (x, y, w, h);
    } else if let Some(p) = g.pack_mut(id) {
        (p.x, p.w) = (x, w);
    } else if let Some(q) = g.group_mut(id) {
        (q.x, q.y, q.w, q.h) = (x, y, w, h);
    }
}

/// Whether the pointer at `c` (canvas) is on the row of the widget input `i` of node `n` feeds, or on its dot left of
/// it: only there does a wire go into a widget's input with no wire.
fn on_widget_row(n: &Node, i: usize, (cx, cy): (f32, f32), z: f32) -> bool {
    let d = def(n.op);
    let Some(key) = d.inputs.get(i).and_then(|s| s.widget) else { return false };
    let gm = geom(n);
    gm.widgets.iter().find(|(w, _)| d.widgets[*w].key() == key).is_some_and(|(_, r)| cx >= n.x - tol(z) && cx <= r.right() && cy >= r.y - graph::WIDGET_GAP * 0.5 && cy <= r.bottom() + graph::WIDGET_GAP * 0.5)
}

/// The slot a loose wire would go into if let go at `c` (canvas): a widget's input with no wire when the pointer is on
/// that widget's row; over a node or a pack, its slot near the pointer that takes it (else its first free one, else
/// its first); over nothing, the nearest that takes it within reach.
fn wire_snap(g: &Graph, from: Option<(u64, usize)>, to: Option<(u64, usize)>, (cx, cy): (f32, f32)) -> Option<(u64, usize)> {
    // (item, slot, where, taken)
    let mut cands: Vec<(u64, usize, (f32, f32), bool)> = Vec::new();
    let hit = g.hit(cx, cy, tol(g.zoom));
    match (from, to) {
        (Some(src), _) => {
            let ty = g.out_ty(src)?;
            let own = g.repr(src.0);
            for id in g.visible().into_iter().filter(|id| Some(*id) != own) {
                if let Some(n) = g.node(id) {
                    for (i, q) in geom(n).inputs.into_iter().enumerate() {
                        if q.0.is_nan() || !ty.fits(def(n.op).inputs[i].ty) || g.reaches(id, src.0) {
                            continue;
                        }
                        if n.idle_socket(i) {
                            // (the node on top, when nodes overlap there)
                            if on_widget_row(n, i, (cx, cy), g.zoom) && hit.node().is_none_or(|h| h == id) {
                                return Some((id, i));
                            }
                            continue;
                        }
                        cands.push((id, i, q, g.input_of(id, i).is_some()));
                    }
                } else if let Some(p) = g.pack(id) {
                    let gm = pack_geom(p);
                    for (k, s) in p.ins.iter().enumerate() {
                        if g.in_ty(*s).is_some_and(|t| ty.fits(t)) && !g.reaches(s.0, src.0) {
                            cands.push((id, k, gm.inputs[k], g.input_of(s.0, s.1).is_some()));
                        }
                    }
                }
            }
        }
        (None, Some(dst)) => {
            let ty = g.in_ty(dst)?;
            let own = g.repr(dst.0);
            for id in g.visible().into_iter().filter(|id| Some(*id) != own) {
                if let Some(n) = g.node(id) {
                    for (o, q) in geom(n).outputs.into_iter().enumerate() {
                        if !q.0.is_nan() && def(n.op).outputs[o].ty.fits(ty) && !g.reaches(dst.0, id) {
                            cands.push((id, o, q, false));
                        }
                    }
                } else if let Some(p) = g.pack(id) {
                    let gm = pack_geom(p);
                    for (k, s) in p.outs.iter().enumerate() {
                        if g.out_ty(*s).is_some_and(|t| t.fits(ty)) && !g.reaches(dst.0, s.0) {
                            cands.push((id, k, gm.outputs[k], false));
                        }
                    }
                }
            }
        }
        _ => return None,
    }
    let d = |q: (f32, f32)| (q.0 - cx).hypot(q.1 - cy);
    let nearest = |c: &mut dyn Iterator<Item = &(u64, usize, (f32, f32), bool)>| c.min_by(|a, b| d(a.2).total_cmp(&d(b.2))).map(|c| (c.0, c.1, d(c.2)));
    // (over a widget whose input takes it, wired already: that input)
    if let Hit::Widget(id, wi, _) = hit
        && let Some(n) = g.node(id)
        && let Some(b) = graph::widget_input(n.op, def(n.op).widgets[wi].key())
        && cands.iter().any(|c| (c.0, c.1) == (id, b))
    {
        return Some((id, b));
    }
    match hit.node().filter(|id| g.node(*id).is_some() || g.pack(*id).is_some()) {
        Some(over) => {
            let mine: Vec<&(u64, usize, (f32, f32), bool)> = cands.iter().filter(|c| c.0 == over).collect();
            match nearest(&mut mine.iter().copied()) {
                Some((item, k, dist)) if dist <= SLOT_H * 1.5 => Some((item, k)),
                _ => mine.iter().find(|c| !c.3).or(mine.first()).map(|c| (c.0, c.1)),
            }
        }
        None => nearest(&mut cands.iter()).filter(|c| c.2 * g.zoom <= 48.0).map(|c| (c.0, c.1)),
    }
}

// ---------------------------------------------------------------- the view

pub fn view(app: &mut App) -> E {
    crate::conn::want_models(app);
    // (families, and the values a sampler starts on, follow the graph and the models as they change)
    if app.conn.models.get("diffusion_models").is_some() && graph::refresh_families(app) {
        graph::save_auto(app);
    }
    // (what changed since the last frame: an undo step)
    graph::settle(&mut app.graph);
    let t = theme();
    let p = pal(&t);
    let mut canvas = div()
        .key(GRAPH_CANVAS)
        .w_full()
        .h_full()
        .clip()
        .bg(p.canvas)
        .role(Role::Application)
        .aria_label("工作流画布")
        .on_pointer(pointer)
        .on_double_click(double_click)
        .on_context_menu(context_menu)
        .on_key_global(keys)
        .child(custom::<App>(paint).absolute().inset(0.0).pass_through());
    // (each node and pack paints in a layer of its own, its text boxes over it: one over another hides all of it, the
    // words too, where one layer would draw every box before any words)
    {
        let g = &app.graph;
        for n in g.nodes.iter().filter(|n| n.pack == g.view) {
            let id = n.id;
            canvas = canvas.child(custom::<App>(move |app: &mut App, ui, r| paint_node(app, ui, r, id)).absolute().inset(0.0).pass_through());
            canvas = canvas.children(text_boxes(app, n));
        }
        for pk in g.packs.iter().filter(|q| q.parent == g.view) {
            let id = pk.id;
            canvas = canvas.child(custom::<App>(move |app: &mut App, ui, r| paint_pack(app, ui, r, id)).absolute().inset(0.0).pass_through());
        }
    }
    canvas = canvas.child(custom::<App>(paint_top).absolute().inset(0.0).pass_through());
    if let Some(field) = typing_box(app) {
        canvas = canvas.child(field);
    }
    canvas = canvas.child(zoom_bar(app));
    if app.graph.view != 0 {
        canvas = canvas.child(packs::trail(app));
    }
    if app.drop_hover {
        canvas = canvas.child(div().absolute().inset(8.0).radius(12.0).bg(t.accent.fade(0.12)).border(t.accent).pass_through());
    }
    if let Some(m) = app.graph.menu {
        canvas = canvas.child(menu(app, m));
    }
    if let Some(s) = app.graph.search {
        canvas = canvas.child(search(app, s));
    }
    if let Some(c) = app.graph.combo {
        canvas = canvas.child(combo_list(app, c));
    }
    let mut area = div().key("korat-graph").w_full().h_full().child(canvas);
    if let Some(m) = editor_modal(app) {
        area = area.child(m);
    }
    area
}

// ---------------------------------------------------------------- painting

/// What the canvas's painters share in a frame, worked out by the first (the ground's).
#[derive(Clone, Copy)]
struct Frame {
    hit: Hit,
    /// The type a loose wire carries, and which end it has; the slot it would go into.
    loose: Option<(Ty, bool)>,
    snapped: Option<(u64, usize)>,
}

thread_local! {
    static FRAME: Cell<Option<Frame>> = const { Cell::new(None) };
}

fn frame() -> Frame {
    FRAME.with(Cell::get).unwrap_or(Frame { hit: Hit::Empty, loose: None, snapped: None })
}

/// The canvas's mapping onto the screen: canvas → window.
fn screen(g: &Graph, r: Rect) -> impl Fn((f32, f32)) -> (f32, f32) + Copy {
    let (o, z) = ((r.x + g.pan.0, r.y + g.pan.1), g.zoom);
    move |q: (f32, f32)| (o.0 + q.0 * z, o.1 + q.1 * z)
}

/// A node, in its own layer.
fn paint_node(app: &mut App, ui: &mut Ui<'_>, r: Rect, id: u64) {
    let app: &App = app;
    let (t, g) = (theme(), &app.graph);
    let f = frame();
    if let Some(n) = g.node(id) {
        ui.with_clip(r, |ui| node(ui, app, n, screen(g, r), g.zoom, &pal(&t), &t, f.hit, f.loose, f.snapped, r));
    }
}

/// A pack, in its own layer.
fn paint_pack(app: &mut App, ui: &mut Ui<'_>, r: Rect, id: u64) {
    let app: &App = app;
    let (t, g) = (theme(), &app.graph);
    let f = frame();
    if let Some(pk) = g.pack(id) {
        ui.with_clip(r, |ui| packs::pack(ui, app, pk, screen(g, r), g.zoom, &pal(&t), &t, f.hit, f.loose, f.snapped, r));
    }
}

/// Over the nodes: an open pack's inputs and outputs, the wire being pulled, the selection box.
fn paint_top(app: &mut App, ui: &mut Ui<'_>, r: Rect) {
    let app: &App = app;
    let (t, g) = (theme(), &app.graph);
    let p = pal(&t);
    let (z, sc) = (g.zoom, screen(g, r));
    let Frame { hit, loose, .. } = frame();
    let width = (2.4 * z).clamp(1.2, 3.5);
    ui.with_clip(r, |ui| {
        if let Some(pk) = g.pack(g.view) {
            packs::io_panels(ui, g, pk, sc, z, &p, &t, hit, loose);
        }
        // the wire being pulled, over the nodes
        if let Drag::Wire { from, to, at, snap } = g.drag {
            let color = loose.map(|(ty, _)| ty_color(ty)).unwrap_or(p.slot_text);
            // (snapped: its end on the slot it would go into)
            let end = snap.and_then(|(item, k)| packs::slot_pos(g, item, k, from.is_some())).map(sc).unwrap_or(at);
            match (from, to) {
                (Some(s), _) => {
                    if let Some(a) = g.out_at(s) {
                        curve(ui, sc(a), end, z, width, color);
                    }
                }
                (None, Some(s)) => {
                    if let Some(b) = g.in_at(s) {
                        curve(ui, end, sc(b), z, width, color);
                    }
                }
                _ => {}
            }
        }
        // the selection box
        if let (Drag::Box { .. }, Some(q)) = (g.drag, ui.input.pointer) {
            let a = g.press;
            let b = rect(a.0.min(q.0), a.1.min(q.1), (a.0 - q.0).abs(), (a.1 - q.1).abs());
            ui.fill(b, 2.0, t.accent.fade(0.10));
            ui.card(b, 2.0, Color::TRANSPARENT, t.accent.fade(0.8));
        }
    });
}

/// The ground: the grid, groups and wires (and what the other painters share).
fn paint(app: &mut App, ui: &mut Ui<'_>, r: Rect) {
    DRAWN.with(|d| d.borrow_mut().clear());
    let grid_size = app.saved.grid_size;
    let snapping = app.saved.grid_snap;
    let app: &App = app;
    let t = theme();
    let p = pal(&t);
    let g = &app.graph;
    let z = g.zoom;
    let o = (r.x + g.pan.0, r.y + g.pan.1);
    let sc = move |q: (f32, f32)| (o.0 + q.0 * z, o.1 + q.1 * z);
    let hit = match ui.input.pointer {
        Some((x, y)) if ui.pointer_in(&r) && !super::side::over_panel(x, y) && g.menu.is_none() && g.search.is_none() => g.hit((x - o.0) / z, (y - o.1) / z, tol(z)),
        _ => Hit::Empty,
    };
    // (a resize cursor by the edges held or under the pointer: the window shows it, fluent has none)
    let edges = match (g.drag, hit) {
        (Drag::Resize { edges, .. }, _) | (Drag::None, Hit::Resize(_, edges)) => edges,
        _ => 0,
    };
    ui.cursor = match (g.drag, hit) {
        _ if edges != 0 => CursorKind::Crosshair,
        (Drag::Pan { .. } | Drag::Move { .. }, _) => CursorKind::Grabbing,
        (Drag::Number { .. }, _) => CursorKind::ColResize,
        (Drag::Box { .. } | Drag::Wire { .. }, _) | (_, Hit::Input(..) | Hit::Output(..)) => CursorKind::Crosshair,
        (_, Hit::Widget(..) | Hit::Lora(..)) => CursorKind::Hand,
        (_, Hit::Title(_) | Hit::Node(_) | Hit::Cell(..) | Hit::Group(_)) => CursorKind::Grab,
        _ => ui.cursor,
    };
    if edges != 0 {
        super::set_resize_cursor(edges);
    }
    // the type a loose wire carries, and which end it has; the slot it would go into
    let loose: Option<(Ty, bool)> = match g.drag {
        Drag::Wire { from: Some(s), .. } => g.out_ty(s).map(|ty| (ty, true)),
        Drag::Wire { to: Some(s), .. } => g.in_ty(s).map(|ty| (ty, false)),
        _ => None,
    };
    let snapped = match g.drag {
        Drag::Wire { snap, .. } => snap,
        _ => None,
    };
    FRAME.with(|f| f.set(Some(Frame { hit, loose, snapped })));
    let running = g.nodes.iter().any(|n| n.state == State::Running);
    ui.with_clip(r, |ui| {
        grid(ui, r, o, z, if snapping { grid_size } else { 20.0 }, &p);
        for gr in g.groups.iter().filter(|q| q.parent == g.view) {
            packs::group(ui, g, gr, sc, z, &p, hit, r);
        }
        let width = (2.4 * z).clamp(1.2, 3.5);
        for w in &g.wires {
            // (both ends on this canvas, not in the same pack)
            let (fa, fb) = (g.repr(w.from), g.repr(w.to));
            if fa.is_none() || fb.is_none() || fa == fb {
                continue;
            }
            let (Some(a), Some(b)) = (g.out_at((w.from, w.out)), g.in_at((w.to, w.port))) else {
                continue;
            };
            let ty = g.out_ty((w.from, w.out)).unwrap_or(Ty::Any);
            let lit = fa.is_some_and(|i| g.is_sel(i)) || fb.is_some_and(|i| g.is_sel(i));
            curve(ui, sc(a), sc(b), z, if lit { width * 1.35 } else { width }, ty_color(ty).fade(if lit { 1.0 } else { 0.85 }));
        }
        if let Some(pk) = g.pack(g.view) {
            packs::io_wires(ui, g, pk, sc, z, width);
        }
    });
    if running {
        repaint();
    }
}

/// Lines every `step` canvas pixels (the snapping grid when it is on), every fifth stronger; thinned out when dense.
fn grid(ui: &mut Ui<'_>, r: Rect, o: (f32, f32), z: f32, step: f32, p: &Pal) {
    let mut step = step.max(2.0) * z;
    let mut every = 5i64;
    while step < 8.0 {
        step *= 5.0;
        every = 1;
    }
    let mut i = ((r.x - o.0) / step).ceil() as i64;
    let mut x = o.0 + i as f32 * step;
    while x < r.right() {
        ui.fill(rect(x.floor(), r.y, 1.0, r.h), 0.0, if i.rem_euclid(every) == 0 { p.grid_major } else { p.grid });
        x += step;
        i += 1;
    }
    let mut j = ((r.y - o.1) / step).ceil() as i64;
    let mut y = o.1 + j as f32 * step;
    while y < r.bottom() {
        ui.fill(rect(r.x, y.floor(), r.w, 1.0), 0.0, if j.rem_euclid(every) == 0 { p.grid_major } else { p.grid });
        y += step;
        j += 1;
    }
}

/// A wire: ComfyUI's spline, leaving the output to the right and entering the input from the left.
fn curve(ui: &mut Ui<'_>, a: (f32, f32), b: (f32, f32), z: f32, width: f32, color: Color) {
    let d = ((b.0 - a.0).hypot(b.1 - a.1) * 0.25).max(30.0 * z);
    let (c1, c2) = ((a.0 + d, a.1), (b.0 - d, b.1));
    let at = |s: f32| {
        let u = 1.0 - s;
        let (k0, k1, k2, k3) = (u * u * u, 3.0 * u * u * s, 3.0 * u * s * s, s * s * s);
        (k0 * a.0 + k1 * c1.0 + k2 * c2.0 + k3 * b.0, k0 * a.1 + k1 * c1.1 + k2 * c2.1 + k3 * b.1)
    };
    let segments = (((b.0 - a.0).abs() + (b.1 - a.1).abs()) / 12.0).clamp(10.0, 56.0) as usize;
    let mut prev = a;
    for i in 1..=segments {
        let q = at(i as f32 / segments as f32);
        ui.line(prev.0, prev.1, q.0, q.1, width, color);
        prev = q;
    }
}

fn dot(ui: &mut Ui<'_>, cx: f32, cy: f32, rad: f32, filled: bool, color: Color, ground: Color) {
    let r = rect(cx - rad, cy - rad, rad * 2.0, rad * 2.0);
    ui.fill(r, rad, color);
    if !filled {
        let i = (rad * 0.45).max(1.0);
        ui.fill(r.inset(i), rad - i, ground);
    }
}

/// A picture fitted into a cell, centred; its rectangle.
fn fitted(pic: Pic, cell: Rect) -> Rect {
    let (fw, fh) = fit((pic.w as f32, pic.h as f32), cell.w, cell.h);
    rect(cell.x + (cell.w - fw) * 0.5, cell.y + (cell.h - fh) * 0.5, fw, fh)
}

#[allow(clippy::too_many_arguments)]
fn node(ui: &mut Ui<'_>, app: &App, n: &Node, sc: impl Fn((f32, f32)) -> (f32, f32) + Copy, z: f32, p: &Pal, t: &Theme, hit: Hit, loose: Option<(Ty, bool)>, snapped: Option<(u64, usize)>, view: Rect) {
    let d = def(n.op);
    let gm = geom(n);
    let (x, y) = sc((gm.x, gm.y));
    let (w, h) = (gm.w * z, gm.h * z);
    let s = rect(x, y, w, h);
    if !s.inset(-40.0).intersects(&view) {
        return;
    }
    let g = &app.graph;
    let selected = g.is_sel(n.id);
    let detail = z >= 0.45;
    let radius = 8.0 * z;
    let head = TITLE_H * z;
    ui.fill(rect(x + 2.0 * z, y + 3.0 * z, w, h), radius, Color::rgb(0x000000).with_alpha(if t.dark { 0.45 } else { 0.12 }));
    if n.collapsed {
        ui.fill(s, radius, p.title);
    } else {
        ui.fill(s, radius, p.node);
        ui.fill_radii(rect(x, y, w, head), [radius, radius, 0.0, 0.0], p.title);
    }
    // outline: running green, failed red, selected white
    let edge = match &n.state {
        State::Running => Some(p.running),
        State::Failed(_) => Some(p.error),
        _ if selected => Some(p.selected),
        _ => None,
    };
    if let Some(c) = edge {
        ui.card(s.inset(-1.0), radius + 1.0, Color::TRANSPARENT, c);
        ui.card(s.inset(-2.0), radius + 2.0, Color::TRANSPARENT, c.fade(0.6));
    }
    // progress over the title, as ComfyUI draws it (all of a node's jobs together)
    if let Some(j) = n.job.and_then(|j| app.jobs.get(&j))
        && j.total > 0
    {
        let (done, all) = (n.progress.0 as f32, n.progress.1.max(1) as f32);
        let frac = ((done + j.step as f32 / j.total as f32) / all).clamp(0.02, 1.0);
        ui.fill_radii(rect(x, y, w * frac, 3.0 * z), [radius, 0.0, 0.0, 0.0], p.running);
    }
    if detail {
        let ty = scaled(BODY_SMALL_STRONG, z);
        // (the icon is the button that collapses and opens the node: a chevron while the pointer is on it)
        let on_toggle = ui.input.pointer.is_some_and(|(px, py)| collapse_toggle(sc, n, z).contains(px, py)) && matches!(hit, Hit::Title(id) if id == n.id);
        let mark = match (on_toggle, n.collapsed) {
            (true, true) => "ChevronRight",
            (true, false) => "ChevronDown",
            _ => op_icon(n.op),
        };
        ui.named_icon(mark, x + 14.0 * z, y + head * 0.5, 13.0 * z, if on_toggle { p.title_text } else { p.title_text.fade(0.6) }, 0.0);
        let tag = match &n.state {
            State::Running => n
                .job
                .and_then(|j| app.jobs.get(&j))
                .filter(|j| j.total > 0)
                .map(|j| if n.progress.1 > 1 { format!("{}/{} · {}/{}", n.progress.0 + 1, n.progress.1, j.step, j.total) } else { format!("{}/{}", j.step, j.total) })
                .or(Some("运行中".into())),
            State::Waiting => Some("排队".into()),
            State::Cached => Some("缓存".into()),
            State::Failed(_) => Some("出错".into()),
            _ => n.ms.filter(|ms| *ms >= 1000 && n.state == State::Done).map(|ms| format!("{:.1} 秒", ms as f32 / 1000.0)),
        };
        let tag = tag.map(|s| tx(&s).to_string());
        let fty = scaled(FINE, z);
        let tag_w = tag.as_ref().map(|s| ui.measure(s, &fty) + 12.0 * z).unwrap_or(0.0);
        ui.label_ellipsis(x + 27.0 * z, y + (head - ty.line) * 0.5, w - 37.0 * z - tag_w, &tx(&n.name()), &ty, if selected { p.selected } else { p.title_text });
        if let Some(tag) = tag {
            let color = match n.state {
                State::Failed(_) => p.error,
                State::Running => p.running,
                _ => p.widget_label,
            };
            ui.label_right(x + w - 10.0 * z, y + (head - fty.line) * 0.5, &tag, &fty, color);
        }
    }
    if n.collapsed {
        // (a dot at either end where wires meet it)
        let rad = 4.0 * z.max(0.6);
        if g.wires.iter().any(|wi| wi.to == n.id) {
            dot(ui, x, y + head * 0.5, rad, true, p.widget_label, p.title);
        }
        if g.wires.iter().any(|wi| wi.from == n.id) {
            dot(ui, x + w, y + head * 0.5, rad, true, p.widget_label, p.title);
        }
        failure(ui, n, rect(x, y, w, h), z, p, detail);
        return;
    }
    // slots
    let sty = scaled(FINE, z);
    let rad = 5.0 * z.max(0.6);
    let input_dot = |ui: &mut Ui<'_>, i: usize| {
        let sd = &d.inputs[i];
        let (px, py) = sc(gm.inputs[i]);
        let wired = g.input_of(n.id, i).is_some();
        let fits = matches!(loose, Some((ty, true)) if ty.fits(sd.ty));
        let hot = hit == Hit::Input(n.id, i) || fits;
        let color = if loose.is_some_and(|(ty, from)| from && !ty.fits(sd.ty)) { ty_color(sd.ty).fade(0.3) } else { ty_color(sd.ty) };
        let snap_here = matches!(loose, Some((_, true))) && snapped == Some((n.id, i));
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
        (px, py)
    };
    for (i, sd) in d.inputs.iter().enumerate() {
        if gm.inputs[i].0.is_nan() || sd.widget.is_some() {
            continue;
        }
        let (px, py) = input_dot(ui, i);
        if detail {
            ui.label(px + 10.0 * z, py - sty.line * 0.5, &tx(sd.name), &sty, p.slot_text);
        }
    }
    for (i, sd) in d.outputs.iter().enumerate() {
        if gm.outputs[i].0.is_nan() {
            continue;
        }
        let (px, py) = sc(gm.outputs[i]);
        let wired = g.wires.iter().any(|wi| wi.from == n.id && wi.out == i);
        let fits = matches!(loose, Some((ty, false)) if sd.ty.fits(ty));
        let hot = hit == Hit::Output(n.id, i) || fits;
        let color = if loose.is_some_and(|(ty, from)| !from && !sd.ty.fits(ty)) { ty_color(sd.ty).fade(0.3) } else { ty_color(sd.ty) };
        let snap_here = matches!(loose, Some((_, false))) && snapped == Some((n.id, i));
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
            let count = n.outs.get(i).cloned().flatten().map(|d| d.len()).filter(|c| *c > 1);
            let label = match count {
                Some(c) => format!("{} ×{c}", tx(sd.name)),
                None => tx(sd.name).to_string(),
            };
            ui.label_right(px - 10.0 * z, py - sty.line * 0.5, &label, &sty, p.slot_text);
        }
    }
    // widgets
    for (i, wr) in &gm.widgets {
        let (wx, wy) = sc((wr.x, wr.y));
        let r = rect(wx, wy, wr.w * z, wr.h * z);
        let hot = match hit {
            Hit::Widget(id, wi, _) => id == n.id && wi == *i,
            _ => false,
        };
        let wd = &d.widgets[*i];
        if let W::Loras { .. } = wd {
            loras(ui, n, *i, r, z, p, hit, detail);
        } else if n.widget_wired(wd.key()) {
            // (its value comes from the wire: its name, and a number that came in)
            ui.card(r, r.h * 0.5, Color::TRANSPARENT, p.widget_line);
            if detail {
                let ty = scaled(CAPTION, z);
                let lw = ui.label(r.x + 10.0 * z, r.y + (r.h - ty.line) * 0.5, &tx(wd.label()), &ty, p.widget_label);
                if let Some(words) = wired_words(g, n, wd.key()) {
                    let room = (r.w - lw - 30.0 * z).max(0.0);
                    let tw = ui.measure(&words, &ty).min(room);
                    ui.label_ellipsis(r.right() - 10.0 * z - tw, r.y + (r.h - ty.line) * 0.5, tw + 1.0, &words, &ty, p.widget_text);
                }
            }
        } else {
            widget(ui, app, n, wd, r, z, p, t, hot, detail);
        }
    }
    for (i, sd) in d.inputs.iter().enumerate() {
        // (a widget's input: wired, or a wire let go over its widget would go into it)
        let shown = !n.idle_socket(i) || (matches!(loose, Some((_, true))) && snapped == Some((n.id, i)));
        if sd.widget.is_some() && !gm.inputs[i].0.is_nan() && shown {
            input_dot(ui, i);
        }
    }
    // the pictures
    if let Some(pr) = gm.preview {
        let (px, py) = sc((pr.x, pr.y));
        let area = rect(px, py, pr.w * z, pr.h * z);
        pictures(ui, app, n, area, z, p, detail);
    }
    // the corner to resize by (any edge or corner does)
    if selected || matches!(hit, Hit::Resize(id, _) if id == n.id) {
        let (cx, cy) = (x + w - 3.0 * z, y + h - 3.0 * z);
        for k in [5.0, 9.0] {
            ui.line(cx - k * z, cy, cx, cy - k * z, 1.2, p.widget_label);
        }
    }
    failure(ui, n, s, z, p, detail);
}

/// A failure under a node, as ComfyUI marks it (`s`: the node on screen).
fn failure(ui: &mut Ui<'_>, n: &Node, s: Rect, z: f32, p: &Pal, detail: bool) {
    if let State::Failed(e) = &n.state
        && detail
    {
        let fty = scaled(CAPTION, z);
        let e = tx(e);
        let e = &*e;
        let tw = ui.measure(e, &fty).min(s.w.max(180.0 * z) * 1.6);
        let r = rect(s.x, s.y + s.h + 6.0 * z, tw + 16.0 * z, fty.line + 8.0 * z);
        ui.fill(r, 5.0 * z, p.error.with_alpha(0.9));
        ui.label_ellipsis(r.x + 8.0 * z, r.y + 4.0 * z, tw, e, &fty, Color::rgb(0xFFFFFF));
    }
}

/// Where a node's collapse button is on screen: its icon, at the left of its title bar.
fn collapse_toggle(sc: impl Fn((f32, f32)) -> (f32, f32), n: &Node, z: f32) -> Rect {
    let (x, y) = sc((n.x, n.y));
    rect(x, y, 27.0 * z, TITLE_H * z)
}

/// Whether a canvas point is on a node's collapse button.
fn on_collapse_toggle(n: &Node, (gx, gy): (f32, f32)) -> bool {
    gx >= n.x && gx <= n.x + 27.0 && gy >= n.y && gy <= n.y + TITLE_H
}

/// What a wire brings into a widget (once the node it comes from has made it): a number or a text, the first of them
/// and how many.
fn wired_words(g: &Graph, n: &Node, key: &str) -> Option<String> {
    let (from, o) = g.input_of(n.id, graph::widget_input(n.op, key)?)?;
    let (first, count) = match g.node(from)?.outs.get(o)?.as_ref()? {
        graph::Data::Number(v) => (graph::number_text(*v.first()?), v.len()),
        graph::Data::Text(v) => (v.first()?.lines().next().unwrap_or("").to_owned(), v.len()),
        graph::Data::Bool(v) => (v.first()?.to_string(), v.len()),
        _ => return None,
    };
    Some(if count > 1 { format!("{first} …×{count}") } else { first })
}

/// A text as the rows that fit `max_w`: broken at its own line ends, then between the pieces a line keeps whole (a word
/// with the spaces after it, a CJK character with the punctuation that stays beside it), and inside a piece wider than a
/// row. At most `max_rows` of them; true when the text goes on after them.
fn wrap_rows<'a>(ui: &mut Ui<'_>, text: &'a str, ty: &TypeStyle, max_w: f32, max_rows: usize) -> (Vec<&'a str>, bool) {
    let mut rows = Vec::new();
    for line in text.lines() {
        let mut rest = line;
        loop {
            if rows.len() >= max_rows {
                return (rows, true);
            }
            // (pieces as a line is shaped: their advances add up to the row's width)
            let (mut end, mut w) = (0, 0.0);
            while end < rest.len() {
                let piece = &rest[end..end + fluent::text::next_segment(&rest[end..])];
                if w + ui.measure(piece, ty) > max_w {
                    break;
                }
                w += ui.advance_of(piece, ty);
                end += piece.len();
            }
            if end == 0 && !rest.is_empty() {
                // a piece wider than a row: the characters of it that fit, one at least
                let piece = &rest[..fluent::text::next_segment(rest)];
                let ends: Vec<usize> = piece.char_indices().map(|(i, c)| i + c.len_utf8()).collect();
                let (mut lo, mut hi) = (0, ends.len() - 1);
                while lo < hi {
                    let mid = (lo + hi).div_ceil(2);
                    if ui.measure(&piece[..ends[mid]], ty) <= max_w { lo = mid } else { hi = mid - 1 }
                }
                end = ends[lo];
            }
            rows.push(rest[..end].trim_end());
            rest = &rest[end..];
            if rest.is_empty() {
                break;
            }
        }
    }
    (rows, false)
}

/// A node's picture area: Load Image's pictures (and the cell that adds one), a generation's live preview or results, an
/// output's pictures, videos or text.
#[allow(clippy::too_many_arguments)]
fn pictures(ui: &mut Ui<'_>, app: &App, n: &Node, area: Rect, z: f32, p: &Pal, detail: bool) {
    let fty = scaled(FINE, z);
    let cty = scaled(CAPTION, z);
    // a generation under way: its live preview over the area
    if let Some(j) = n.job.and_then(|j| app.jobs.get(&j))
        && let Some(pv) = j.preview
    {
        let pr = fitted(pv, rect(area.x, area.y, area.w, area.h - 16.0 * z));
        ui.image(pv.id, pr, 0.0, 0.9);
        return;
    }
    let canvas = |k: usize| graph::cells(graph::cell_count(n), area).get(k).copied();
    match n.op {
        Op::LoadImage | Op::LoadVideo | Op::LoadAudio => {
            let file = n.input_file();
            let pic = n.images.first().and_then(|l| l.input.pic.map(|pic| (l, pic)));
            if file.is_empty() || (n.op == Op::LoadImage && pic.is_none()) {
                ui.card(area, 6.0 * z, p.widget, p.widget_line);
                if detail && file.is_empty() {
                    ui.named_icon("Upload", area.x + area.w * 0.5, area.y + area.h * 0.5, 20.0 * z, p.widget_label, 0.0);
                }
                return;
            }
            match pic {
                Some((l, pic)) => {
                    let c = rect(area.x, area.y, area.w, area.h - 16.0 * z);
                    let pr = fitted(pic, c);
                    ui.image(pic.id, pr, 3.0 * z, 1.0);
                    if let Some(m) = graph::mask_of(app, n, 0).filter(|m| m.px.iter().any(|v| *v > 0)) {
                        ui.image(m.tex, pr, 3.0 * z, 1.0);
                    }
                    if detail {
                        let words = format!("{} × {}", l.input.natural.0, l.input.natural.1);
                        let tw = ui.measure(&words, &fty);
                        ui.label(area.x + (area.w - tw) * 0.5, area.bottom() - fty.line - 1.0 * z, &words, &fty, p.widget_label);
                    }
                }
                None => {
                    ui.card(area, 6.0 * z, p.widget, p.widget_line);
                    ui.named_icon(op_icon(n.op), area.x + area.w * 0.5, area.y + area.h * 0.5 - 8.0 * z, 20.0 * z, p.widget_text, 0.0);
                    if detail {
                        let tw = ui.measure(&file, &fty).min(area.w - 8.0 * z);
                        ui.label_ellipsis(area.x + (area.w - tw) * 0.5, area.y + area.h * 0.5 + 8.0 * z, tw + 1.0, &file, &fty, p.widget_label);
                    }
                }
            }
        }
        _ => {
            let shown: Vec<&crate::app::Job> = n.shown.iter().filter_map(|j| app.jobs.get(j)).collect();
            if shown.is_empty() {
                if !n.texts.is_empty() && detail {
                    // (wrapped to the area's width; what does not fit its height is cut, the last row says so)
                    let (x, max_w) = (area.x + 6.0 * z, area.w - 12.0 * z);
                    let room = (((area.h - 8.0 * z) / cty.line.max(1.0)) as usize).max(1);
                    let mut rows: Vec<&str> = Vec::new();
                    let mut cut = false;
                    for t in &n.texts {
                        if rows.len() >= room {
                            cut |= !t.is_empty();
                            continue;
                        }
                        let (more, rest) = wrap_rows(ui, t, &cty, max_w, room - rows.len());
                        rows.extend(more);
                        cut |= rest;
                    }
                    let mut yy = area.y + 4.0 * z;
                    for (k, row) in rows.iter().enumerate() {
                        if cut && k + 1 == rows.len() {
                            ui.label_ellipsis(x, yy, max_w, &format!("{row}…"), &cty, p.widget_text);
                        } else {
                            ui.label(x, yy, row, &cty, p.widget_text);
                        }
                        yy += cty.line;
                    }
                }
                return;
            }
            let single = shown.len() == 1;
            for (k, j) in shown.iter().enumerate() {
                let Some(c) = canvas(k) else { continue };
                let c = if single { rect(c.x, c.y, c.w, c.h - 16.0 * z) } else { c };
                match j.image {
                    Some(pic) => {
                        let pr = fitted(pic, c);
                        ui.image(pic.id, pr, if single { 0.0 } else { 3.0 * z }, 1.0);
                        if single && detail {
                            let natural = j.natural.unwrap_or((pic.w, pic.h));
                            let words = format!("{} × {}", natural.0, natural.1);
                            let tw = ui.measure(&words, &fty);
                            ui.label(area.x + (area.w - tw) * 0.5, area.bottom() - fty.line - 1.0 * z, &words, &fty, p.widget_label);
                        }
                    }
                    None if j.video => {
                        ui.card(c, 6.0 * z, p.widget, p.widget_line);
                        ui.named_icon("Play", c.x + c.w * 0.5, c.y + c.h * 0.5 - 8.0 * z, 20.0 * z, p.widget_text, 0.0);
                        if detail {
                            let name = j.file.as_ref().and_then(|f| f.file_name()).map(|f| f.to_string_lossy().into_owned()).unwrap_or_default();
                            let tw = ui.measure(&name, &fty).min(c.w - 8.0 * z);
                            ui.label_ellipsis(c.x + (c.w - tw) * 0.5, c.y + c.h * 0.5 + 8.0 * z, tw + 1.0, &name, &fty, p.widget_label);
                        }
                    }
                    None => {}
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn widget(ui: &mut Ui<'_>, app: &App, n: &Node, w: &W, r: Rect, z: f32, p: &Pal, t: &Theme, hot: bool, detail: bool) {
    let v = n.params.get(w.key());
    let line = if hot { p.widget_text.fade(0.7) } else { p.widget_line };
    match w {
        W::Text { multiline: true, .. } => {
            ui.card(r, 4.0 * z, p.widget, line);
            // (the words are a field laid over this, except zoomed out or covered)
            if detail && !over_text(app, n, w.key(), z) {
                let ty = scaled(CAPTION, z);
                let words = v.map(crate::form::num_text).unwrap_or_default();
                let ph = tx(w.placeholder());
                let (words, color) = if words.trim().is_empty() { (&*ph, p.widget_label) } else { (words.lines().next().unwrap_or(""), p.widget_text) };
                ui.label_ellipsis(r.x + 6.0 * z, r.y + 4.0 * z, r.w - 12.0 * z, words, &ty, color);
            }
        }
        W::Button { .. } => {
            ui.card(r, r.h * 0.5, if hot { p.widget.mix(p.widget_text, 0.08) } else { p.widget }, line);
            if detail {
                let ty = scaled(CAPTION, z);
                let label = tx(&graph::button_label(n, w));
                let tw = ui.measure(&label, &ty).min(r.w - 12.0 * z);
                ui.label_ellipsis(r.x + (r.w - tw) * 0.5, r.y + (r.h - ty.line) * 0.5, tw + 1.0, &label, &ty, p.widget_text);
            }
        }
        _ => {
            let typing_here = app.graph.typing == Some((n.id, w.key(), 0));
            let line = if typing_here { t.accent } else { line };
            let full = r;
            // (a seed's dice: random after every run when lit, as ComfyUI's control_after_generate)
            let r = if graph::has_dice(w) {
                let dr = rect(full.right() - graph::DICE_W * z, full.y, graph::DICE_W * z, full.h);
                let random = n.seed_random();
                ui.card(dr, dr.h * 0.5, if random { t.accent.fade(0.22) } else { p.widget }, if random { t.accent } else { p.widget_line });
                if detail {
                    paint_svg(ui, "Dices", dr.x + dr.w * 0.5, dr.y + dr.h * 0.5, 13.0 * z, if random { t.accent_text } else { p.widget_label });
                }
                rect(full.x, full.y, (full.w - (graph::DICE_W + 4.0) * z).max(10.0), full.h)
            } else {
                full
            };
            ui.card(r, r.h * 0.5, p.widget, line);
            if !detail {
                return;
            }
            let ty = scaled(CAPTION, z);
            let ay = r.y + r.h * 0.5;
            let arrows = matches!(w, W::Int { .. } | W::Float { .. } | W::Combo { .. });
            if arrows {
                let a = 9.0 * z;
                ui.named_icon("ChevronLeft", r.x + 10.0 * z, ay, a, p.widget_label, 0.0);
                ui.named_icon("ChevronRight", r.right() - 10.0 * z, ay, a, p.widget_label, 0.0);
            }
            let inset = if arrows { graph::ARROW_W * z } else { 10.0 * z };
            let label_w = ui.label(r.x + inset, r.y + (r.h - ty.line) * 0.5, &tx(w.label()), &ty, p.widget_label);
            match w {
                W::Toggle { .. } => {
                    let on = v.and_then(Value::as_bool).unwrap_or(false);
                    let tr = rect(r.right() - 34.0 * z, ay - 6.0 * z, 24.0 * z, 12.0 * z);
                    ui.fill(tr, 6.0 * z, if on { t.accent } else { p.widget_line });
                    let kx = if on { tr.right() - 6.0 * z } else { tr.x + 6.0 * z };
                    ui.fill(rect(kx - 4.5 * z, ay - 4.5 * z, 9.0 * z, 9.0 * z), 4.5 * z, Color::rgb(0xFFFFFF));
                }
                _ => {
                    let value = graph::combo_text(app, n, w);
                    // (a combo's choice in the interface's language; typed values as they are)
                    let value = if matches!(w, W::Combo { .. }) { tx(&value).to_string() } else { value };
                    let room = r.w - inset * 2.0 - label_w - 10.0 * z;
                    let unset = matches!(w, W::Combo { .. }) && v.map(crate::form::num_text).unwrap_or_default().is_empty();
                    let vw = ui.measure(&value, &ty).min(room.max(0.0));
                    let vx = r.right() - inset - vw;
                    // (where its words are, for the field typed into it: the caret goes where the click was)
                    if (hot || typing_here) && matches!(w, W::Int { .. } | W::Float { .. } | W::Text { .. }) {
                        let stops = value.char_indices().map(|(b, _)| b).chain([value.len()]).map(|b| (b, vx + ui.measure(&value[..b], &ty))).collect();
                        DRAWN.with(|d| d.borrow_mut().push(Drawn { id: n.id, key: w.key(), label_end: (label_w + inset) / z, text: value.clone(), stops }));
                    }
                    if !typing_here {
                        ui.label_ellipsis(vx, r.y + (r.h - ty.line) * 0.5, vw + 1.0, &value, &ty, if unset { p.widget_label } else { p.widget_text });
                    }
                }
            }
        }
    }
}

/// The LoRA rows of a generation node: name, ◀ strength ▶, ×; then + LoRA.
#[allow(clippy::too_many_arguments)]
fn loras(ui: &mut Ui<'_>, n: &Node, wi: usize, r: Rect, z: f32, p: &Pal, hit: Hit, detail: bool) {
    let rows = n.loras();
    let ty = scaled(CAPTION, z);
    // (rows laid out in canvas units, then drawn scaled: the widget's rectangle is already on screen)
    let rects = lora_row_rects(rect(0.0, 0.0, r.w / z, r.h / z), rows.len());
    let on_screen = |q: Rect| rect(r.x + q.x * z, r.y + q.y * z, q.w * z, q.h * z);
    for (k, rr) in rects.iter().enumerate() {
        let row = on_screen(*rr);
        let hot = |part: LoraPart| hit == Hit::Lora(n.id, wi, k, part);
        if k == rows.len() {
            ui.card(row, row.h * 0.5, if hot(LoraPart::Add) { p.widget.mix(p.widget_text, 0.08) } else { Color::TRANSPARENT }, p.widget_line);
            if detail {
                let words = "+ LoRA";
                let tw = ui.measure(words, &ty);
                ui.label(row.x + (row.w - tw) * 0.5, row.y + (row.h - ty.line) * 0.5, words, &ty, p.widget_label);
            }
            continue;
        }
        let (name, strength, remove) = lora_parts(*rr);
        let (name, strength, remove) = (on_screen(name), on_screen(strength), on_screen(remove));
        ui.card(name, name.h * 0.5, p.widget, if hot(LoraPart::Name) { p.widget_text.fade(0.7) } else { p.widget_line });
        ui.card(strength, strength.h * 0.5, p.widget, if hot(LoraPart::Strength) || hot(LoraPart::Dec) || hot(LoraPart::Inc) { p.widget_text.fade(0.7) } else { p.widget_line });
        if !detail {
            continue;
        }
        let (file, s) = &rows[k];
        let label = if file.is_empty() { "—".to_owned() } else { file.trim_end_matches(".safetensors").to_owned() };
        ui.label_ellipsis(name.x + 10.0 * z, name.y + (name.h - ty.line) * 0.5, name.w - 20.0 * z, &label, &ty, if file.is_empty() { p.widget_label } else { p.widget_text });
        let ay = strength.y + strength.h * 0.5;
        ui.named_icon("ChevronLeft", strength.x + 9.0 * z, ay, 8.0 * z, p.widget_label, 0.0);
        ui.named_icon("ChevronRight", strength.right() - 9.0 * z, ay, 8.0 * z, p.widget_label, 0.0);
        let sv = format!("{s:.2}");
        let sw = ui.measure(&sv, &ty);
        ui.label(strength.x + (strength.w - sw) * 0.5, strength.y + (strength.h - ty.line) * 0.5, &sv, &ty, p.widget_text);
        ui.named_icon("X", remove.x + remove.w * 0.5, remove.y + remove.h * 0.5, 10.0 * z, if hot(LoraPart::Remove) { p.error } else { p.widget_label }, 0.0);
    }
}

// ---------------------------------------------------------------- text boxes over the canvas

/// Whether a node's multiline text widget has a field over it (shown, zoomed in enough, not under another node).
fn over_text(app: &App, n: &Node, key: &str, z: f32) -> bool {
    if z < 0.5 || app.graph.editor.is_some() {
        return false;
    }
    let gm = geom(n);
    let d = def(n.op);
    let Some((_, r)) = gm.widgets.iter().find(|(i, _)| d.widgets[*i].key() == key) else {
        return false;
    };
    let g = &app.graph;
    let above = g.nodes.iter().skip_while(|m| m.id != n.id).skip(1).filter(|m| m.pack == g.view).map(geom).chain(g.packs.iter().filter(|q| q.parent == g.view).map(pack_geom));
    for a in above {
        if r.intersects(&rect(a.x, a.y, a.w, a.h)) {
            return false;
        }
    }
    true
}

/// Real fields over the canvas for a node's multiline text widgets, as ComfyUI lays textareas over its canvas (where
/// nothing covers them: else the words are painted, and a press raises the node).
fn text_boxes(app: &App, n: &Node) -> Vec<E> {
    let g = &app.graph;
    let z = g.zoom;
    let (vw, vh) = graph::view_rect().map(|r| (r.w, r.h)).unwrap_or((4000.0, 4000.0));
    let p = pal(&theme());
    let mut out = Vec::new();
    {
        let d = def(n.op);
        let gm = geom(n);
        for (i, r) in &gm.widgets {
            let wd = &d.widgets[*i];
            let W::Text { key, multiline: true, .. } = *wd else {
                continue;
            };
            if n.widget_wired(key) {
                continue;
            }
            let (x, y) = (g.pan.0 + r.x * z, g.pan.1 + r.y * z);
            let (w, h) = (r.w * z, r.h * z);
            if x > vw || y > vh || x + w < 0.0 || y + h < 0.0 || !over_text(app, n, key, z) {
                continue;
            }
            let id = n.id;
            let value = n.text(key);
            let pad = 5.0 * z;
            let f = field::<App>(("korat-gw", id, key), value)
                .multiline(h - pad * 2.0, h - pad * 2.0)
                .ph(wd.placeholder())
                .submit_on_enter(false)
                .bare()
                .ty(scaled(CAPTION, z))
                .color(p.widget_text)
                .on_change(move |app, v| graph::set_param(app, id, key, json!(v)))
                .on_blur(|app, _| graph::save(app))
                .build();
            out.push(div().key(("korat-gw-box", id, key)).absolute().left(x + pad).top(y + pad * 0.6).w(w - pad * 2.0).h(h - pad * 1.2).clip().child(f));
        }
    }
    out
}

/// A widget's words as last painted (the one under the pointer, the one being typed into): where its label ends (canvas
/// units from its left) and where each character starts on screen.
struct Drawn {
    id: u64,
    key: &'static str,
    label_end: f32,
    text: String,
    stops: Vec<(usize, f32)>,
}

thread_local! {
    static DRAWN: RefCell<Vec<Drawn>> = const { RefCell::new(Vec::new()) };
}

/// Where in `text` a click at `x` (window) puts the caret: between the characters it falls between, else the end.
fn caret_at(id: u64, key: &str, x: f32, text: &str) -> usize {
    DRAWN
        .with(|d| {
            let d = d.borrow();
            let drawn = d.iter().find(|d| d.id == id && d.key == key && d.text == text)?;
            let (first, last) = (drawn.stops.first()?.1, drawn.stops.last()?.1);
            if x < first - 8.0 || x > last + 8.0 {
                return None;
            }
            drawn.stops.iter().min_by(|a, b| (a.1 - x).abs().total_cmp(&(b.1 - x).abs())).map(|s| s.0)
        })
        .unwrap_or(text.len())
}

/// The title as typed (a node's "" when it is its kind's), of a node, a pack or a group.
fn raw_title(g: &Graph, id: u64) -> Option<String> {
    g.node(id).map(|n| n.title.clone()).or_else(|| g.pack(id).map(|p| p.title.clone())).or_else(|| g.group(id).map(|q| q.title.clone()))
}

fn set_title(g: &mut Graph, id: u64, s: &str) {
    let s = s.trim();
    if let Some(n) = g.node_mut(id) {
        n.title = if s.is_empty() || s == def(n.op).title { String::new() } else { s.to_owned() };
    } else if let Some(p) = g.pack_mut(id) {
        p.title = s.to_owned();
    } else if let Some(q) = g.group_mut(id) {
        q.title = s.to_owned();
    }
}

/// What the field starts with: the title, a LoRA's strength, or the widget's value (a number in full).
fn typing_text(g: &Graph, id: u64, key: &str, row: usize) -> String {
    if key.is_empty() {
        return g.title_of(id).unwrap_or_default();
    }
    let Some(n) = g.node(id) else { return String::new() };
    let Some(wd) = def(n.op).widgets.iter().find(|w| w.key() == key).copied() else {
        return String::new();
    };
    match wd {
        W::Loras { .. } => n.loras().get(row).map(|(_, s)| format!("{s}")).unwrap_or_default(),
        W::Float { .. } => {
            let v = n.params.get(key).filter(|v| !v.is_null());
            let shown = shown_value(&wd, v);
            match v.and_then(Value::as_f64) {
                Some(x) if shown.parse::<f64>().ok() != Some(x) => crate::form::num_text(v.expect("checked")),
                _ => shown,
            }
        }
        _ => shown_value(&wd, n.params.get(key)),
    }
}

/// What is typed goes in at once (a number when it reads as one, clamped), so nothing is lost however typing ends.
fn typed_live(app: &mut App, (id, key, row): (u64, &'static str, usize), s: &str) {
    if app.graph.typing != Some((id, key, row)) {
        return;
    }
    if key.is_empty() {
        set_title(&mut app.graph, id, s);
        repaint();
        return;
    }
    let Some(n) = app.graph.node_mut(id) else { return };
    let Some(wd) = def(n.op).widgets.iter().find(|w| w.key() == key).copied() else { return };
    match wd {
        W::Loras { .. } => {
            if let Ok(v) = s.trim().parse::<f64>() {
                graph::set_lora_strength(app, id, row, v.clamp(-4.0, 4.0));
            }
        }
        W::Int { .. } | W::Float { .. } => {
            if !s.trim().is_empty()
                && let Some(v) = typed(&wd, s)
            {
                graph::set_param(app, id, key, v);
            }
        }
        _ => graph::set_param(app, id, key, json!(s)),
    }
    repaint();
}

/// Typing ends (Enter, a click elsewhere, focus gone): what was typed stays.
fn typing_done(app: &mut App, at: (u64, &'static str, usize), s: &str) {
    if app.graph.typing != Some(at) {
        return;
    }
    typed_live(app, at, s);
    let (id, key, _) = at;
    let wd = app.graph.node(id).and_then(|n| def(n.op).widgets.iter().find(|w| w.key() == key).copied());
    let bad = match wd {
        Some(W::Loras { .. }) => s.trim().parse::<f64>().is_err().then(|| "LoRA 强度要是数字".to_owned()),
        Some(wd @ (W::Int { .. } | W::Float { .. })) => (!s.trim().is_empty() && typed(&wd, s).is_none()).then(|| format!("「{}」要是数字", wd.label())),
        _ => None,
    };
    if bad.is_some() {
        app.graph.note = bad;
    }
    end_typing(app);
}

/// Stops typing, keeping what is there.
fn end_typing(app: &mut App) {
    if app.graph.typing.take().is_some() {
        app.graph.typing_was = Value::Null;
        app.graph.typing_caret = None;
        graph::save(app);
        repaint();
    }
}

/// Escape: what it held before goes back.
fn cancel_typing(app: &mut App) {
    let Some((id, key, row)) = app.graph.typing.take() else { return };
    let was = std::mem::take(&mut app.graph.typing_was);
    match key {
        "" => {
            let was = was.as_str().unwrap_or_default().to_owned();
            if let Some(n) = app.graph.node_mut(id) {
                n.title = was;
            } else {
                set_title(&mut app.graph, id, &was);
            }
        }
        "loras" => {
            if let Some(v) = was.as_f64() {
                graph::set_lora_strength(app, id, row, v);
            }
        }
        _ => graph::set_param(app, id, key, was),
    }
    app.graph.typing_caret = None;
    graph::save(app);
    repaint();
}

/// The field a number, a one-line text, a LoRA strength or a title is typed into: laid over the value where it is
/// drawn, in its type, so the words do not move; the caret goes where the click was.
fn typing_box(app: &App) -> Option<E> {
    let at @ (id, key, lrow) = app.graph.typing?;
    let g = &app.graph;
    let z = g.zoom;
    let p = pal(&theme());
    let value = typing_text(g, id, key, lrow);
    let (r, end) = if key.is_empty() {
        let ir = g.item_rect(id)?;
        match g.group(id) {
            Some(_) => (rect(ir.x + 8.0, ir.y + 4.0, ir.w - 16.0, GROUP_TITLE_H - 8.0), false),
            None => (rect(ir.x + 22.0, ir.y + 4.0, ir.w - 32.0, TITLE_H - 8.0), false),
        }
    } else {
        let n = g.node(id)?;
        let gm = geom(n);
        let d = def(n.op);
        let (i, wr) = gm.widgets.iter().find(|(i, _)| d.widgets[*i].key() == key).copied()?;
        let wd = d.widgets[i];
        if let W::Loras { .. } = wd {
            let rows = n.loras();
            let rr = lora_row_rects(wr, rows.len()).get(lrow).copied()?;
            let (_, strength, _) = lora_parts(rr);
            (rect(strength.x + 16.0, strength.y, strength.w - 32.0, strength.h), true)
        } else {
            let vr = graph::value_rect(&wd, wr);
            let inset = if matches!(wd, W::Text { .. }) { 10.0 } else { graph::ARROW_W };
            let label_end = DRAWN.with(|dr| dr.borrow().iter().find(|x| x.id == id && x.key == key).map(|x| x.label_end)).unwrap_or(inset + 40.0);
            let left = vr.x + label_end + 6.0;
            (rect(left, vr.y, (vr.right() - inset + 1.0 / z - left).max(24.0), vr.h), true)
        }
    };
    let caret = g.typing_caret.unwrap_or(value.len()).min(value.len());
    let mut f = field::<App>(("korat-graph-typing", g.typing_seq), value).ty(scaled(CAPTION, z)).bare().color(p.widget_text);
    f = if key.is_empty() { f.select_on_focus(true) } else { f.select_on_focus_range(caret, caret) };
    if end {
        f = f.align_end();
    }
    let f = f
        .on_change(move |app, s| typed_live(app, at, &s))
        .on_submit(move |app, s| typing_done(app, at, &s))
        .on_blur(move |app, s| typing_done(app, at, &s))
        .on_key(move |app: &mut App, k: &KeyPress| {
            if k.key == Key::Escape && app.graph.typing == Some(at) {
                cancel_typing(app);
                return true;
            }
            false
        })
        .build();
    Some(row().key("korat-graph-typing-box").absolute().left(g.pan.0 + r.x * z).top(g.pan.1 + r.y * z).w(r.w * z).h(r.h * z).items_center().child(div().flex1().min_w(0.0).child(f)))
}

// ---------------------------------------------------------------- input

fn close_popups(app: &mut App) {
    let g = &mut app.graph;
    g.menu = None;
    g.search = None;
    g.combo = None;
}

fn pointer(app: &mut App, ev: PointerEvent) {
    let r = ev.rect;
    app.graph.origin = (r.x, r.y);
    let (gx, gy) = app.graph.to_canvas((r.x, r.y), ev.x, ev.y);
    let z = app.graph.zoom;
    let at = (ev.x, ev.y);
    match ev.phase {
        Phase::Down => {
            close_popups(app);
            end_typing(app);
            app.graph.press = at;
            let held = mods();
            // (⌃ or ⌘ and a drag: a selection box, from anywhere, as ComfyUI's; ⇧ too: onto the selection)
            if held & (MOD_CTRL | MOD_CMD) != 0 {
                app.graph.drag = Drag::Box { add: held & MOD_SHIFT != 0 };
                repaint();
                return;
            }
            let shift = held & MOD_SHIFT != 0;
            let hit = app.graph.hit(gx, gy, tol(z));
            if let Some(id) = hit.node() {
                // (⇧ on a title or a body: in or out of the selection; else what is pressed, unless it is selected
                // with others)
                if shift && matches!(hit, Hit::Title(_) | Hit::Node(_) | Hit::Cell(..) | Hit::Group(_)) {
                    app.graph.toggle(id);
                } else if !app.graph.is_sel(id) {
                    app.graph.select(id);
                }
                app.graph.raise(id);
            }
            app.graph.drag = match hit {
                Hit::Output(id, o) => match app.graph.real_out(id, o) {
                    Some(src) => Drag::Wire { from: Some(src), to: None, at, snap: None },
                    None => Drag::None,
                },
                Hit::Input(id, i) => match app.graph.real_in(id, i) {
                    Some(slot) => match app.graph.input_of(slot.0, slot.1) {
                        // (pulling a wired input takes the wire off, to drop it elsewhere; one from outside the pack open
                        // stays: its panel feeds the input)
                        Some(src) if app.graph.repr(src.0).is_some() => {
                            app.graph.disconnect(slot.0, slot.1);
                            Drag::Wire { from: Some(src), to: None, at, snap: None }
                        }
                        _ => Drag::Wire { from: None, to: Some(slot), at, snap: None },
                    },
                    None => Drag::None,
                },
                Hit::Widget(id, i, part) => widget_down(app, id, i, part),
                Hit::Lora(id, _, row, part) => lora_down(app, id, row, part),
                Hit::Resize(id, edges) => match app.graph.item_rect(id) {
                    Some(q) => Drag::Resize { id, start: (q.x, q.y, q.w, q.h), edges },
                    None => Drag::None,
                },
                // (a node's icon: collapses or opens it, at the release)
                Hit::Title(id) if !shift && app.graph.node(id).is_some_and(|n| on_collapse_toggle(n, (gx, gy))) => Drag::Press { id, key: "collapse", row: 0 },
                Hit::Title(id) | Hit::Node(id) | Hit::Cell(id, _) | Hit::Group(id) => {
                    if app.graph.is_sel(id) {
                        app.graph.start_move(id);
                        let start = app.graph.item_pos(id).unwrap_or((0.0, 0.0));
                        Drag::Move { id, start }
                    } else {
                        Drag::None
                    }
                }
                Hit::Io(..) => Drag::None,
                Hit::Empty => {
                    if !shift {
                        app.graph.sel.clear();
                    }
                    Drag::Pan { start: app.graph.pan }
                }
            };
        }
        Phase::Move => match app.graph.drag {
            Drag::Pan { .. } | Drag::Move { .. } | Drag::Resize { .. } | Drag::Wire { .. } => follow(app, at),
            Drag::Box { .. } => {}
            Drag::Number { id, key, row, start, moved } => {
                if moved || ev.dx.abs() > 4.0 {
                    let steps = (ev.dx / 8.0).round() as f64;
                    if key == "loras" {
                        let base = if start.is_nan() { 1.0 } else { start };
                        graph::set_lora_strength(app, id, row, graph::lora_stepped(base, steps));
                    } else {
                        let wd = app.graph.node(id).and_then(|n| def(n.op).widgets.iter().find(|w| w.key() == key).copied());
                        if let Some(wd) = wd {
                            let base = (!start.is_nan()).then(|| json!(start));
                            graph::set_param(app, id, key, stepped(&wd, base.as_ref(), steps));
                        }
                    }
                    app.graph.drag = Drag::Number { id, key, row, start, moved: true };
                }
            }
            Drag::Press { .. } | Drag::None => {}
        },
        Phase::Up => match std::mem::take(&mut app.graph.drag) {
            Drag::Wire { from, to, snap, .. } => drop_wire(app, from, to, snap, (gx, gy), at),
            Drag::Move { id, .. } => {
                // (a click on one of several selected: it alone)
                let press = app.graph.press;
                if (at.0 - press.0).abs() < 3.0 && (at.1 - press.1).abs() < 3.0 && mods() & MOD_SHIFT == 0 && app.graph.sel.len() > 1 {
                    app.graph.select(id);
                }
                app.graph.moving.clear();
                graph::save(app);
            }
            Drag::Resize { .. } | Drag::Pan { .. } => graph::save(app),
            Drag::Box { add } => {
                let a = app.graph.press;
                if (a.0 - at.0).abs() < 4.0 && (a.1 - at.1).abs() < 4.0 {
                    // (a click: what is under it, in or out of the selection)
                    match app.graph.hit(gx, gy, tol(z)).node() {
                        Some(id) => app.graph.toggle(id),
                        None if !add => app.graph.sel.clear(),
                        None => {}
                    }
                } else {
                    let (ax, ay) = app.graph.to_canvas((r.x, r.y), a.0, a.1);
                    app.graph.box_select(rect(ax.min(gx), ay.min(gy), (ax - gx).abs(), (ay - gy).abs()), add);
                }
            }
            Drag::Number { id, key, row, moved, .. } => {
                if moved {
                    graph::save(app);
                } else {
                    open_typing(app, id, key, row, Some(app.graph.press.0));
                }
            }
            Drag::Press { id, key, row } => {
                // (acted on only if let go on the same thing)
                let now = app.graph.hit(gx, gy, tol(z));
                let same = match key {
                    "lora-name" => {
                        matches!(now, Hit::Lora(h, _, r, LoraPart::Name) if h == id && r == row)
                    }
                    "lora-add" => matches!(now, Hit::Lora(h, _, _, LoraPart::Add) if h == id),
                    "lora-remove" => {
                        matches!(now, Hit::Lora(h, _, r, LoraPart::Remove) if h == id && r == row)
                    }
                    "collapse" => matches!(now, Hit::Title(h) if h == id) && app.graph.node(id).is_some_and(|n| on_collapse_toggle(n, (gx, gy))),
                    _ => {
                        matches!(now, Hit::Widget(h, i, _) if h == id && app.graph.node(id).is_some_and(|n| def(n.op).widgets[i].key() == key))
                    }
                };
                if same {
                    press(app, id, key, row, r);
                }
            }
            Drag::None => {}
        },
    }
    repaint();
}

/// A press on a widget: arrows step it at once, a switch flips, the middle of a number may be dragged.
fn widget_down(app: &mut App, id: u64, i: usize, part: Part) -> Drag {
    let Some(n) = app.graph.node(id) else {
        return Drag::None;
    };
    let wd = def(n.op).widgets[i];
    let key = wd.key();
    // (a widget fed by a wire is part of the node: pressed, the node moves)
    if n.widget_wired(key) {
        return Drag::Move { id, start: (n.x, n.y) };
    }
    match (wd, part) {
        (W::Int { .. }, Part::Dice) => {
            let random = n.seed_random();
            graph::set_param(app, id, graph::SEED_CONTROL, json!(if random { graph::SEED_FIXED } else { graph::SEED_RANDOM }));
            graph::save(app);
            Drag::None
        }
        (W::Int { .. } | W::Float { .. }, Part::Dec | Part::Inc) => {
            let v = stepped(&wd, n.params.get(key), if part == Part::Dec { -1.0 } else { 1.0 });
            graph::set_param(app, id, key, v);
            graph::save(app);
            Drag::None
        }
        (W::Int { .. } | W::Float { .. }, Part::Body) => Drag::Number { id, key, row: 0, start: n.num(key).unwrap_or(f64::NAN), moved: false },
        (W::Combo { src, .. }, Part::Dec | Part::Inc) => {
            let list = choices(app, src, n);
            let cur = n.text(key);
            if !list.is_empty() {
                let at = list.iter().position(|c| *c == cur).unwrap_or(0) as i64;
                let next = (at + if part == Part::Dec { -1 } else { 1 }).rem_euclid(list.len() as i64) as usize;
                graph::set_param(app, id, key, json!(list[next]));
                graph::save(app);
            }
            Drag::None
        }
        (W::Toggle { .. }, _) => {
            let on = n.flag(key);
            graph::set_param(app, id, key, json!(!on));
            graph::save(app);
            Drag::None
        }
        (W::Text { multiline: true, .. }, _) => {
            let start = (n.x, n.y);
            Drag::Move { id, start }
        }
        _ => Drag::Press { id, key, row: 0 },
    }
}

fn lora_down(app: &mut App, id: u64, row: usize, part: LoraPart) -> Drag {
    let Some(n) = app.graph.node(id) else {
        return Drag::None;
    };
    let cur = n.loras().get(row).map(|(_, s)| *s).unwrap_or(1.0);
    match part {
        LoraPart::Dec | LoraPart::Inc => {
            graph::set_lora_strength(app, id, row, graph::lora_stepped(cur, if part == LoraPart::Dec { -1.0 } else { 1.0 }));
            graph::save(app);
            Drag::None
        }
        LoraPart::Strength => Drag::Number { id, key: "loras", row, start: cur, moved: false },
        LoraPart::Name => Drag::Press { id, key: "lora-name", row },
        LoraPart::Add => Drag::Press { id, key: "lora-add", row },
        LoraPart::Remove => Drag::Press { id, key: "lora-remove", row },
    }
}

/// Let go on what was pressed: a button acts, a choice opens its list, a one-line text opens for typing.
fn press(app: &mut App, id: u64, key: &'static str, row: usize, view: Rect) {
    let Some(n) = app.graph.node(id) else { return };
    let gm = geom(n);
    let g = &app.graph;
    let below = |r: Rect| (view.x + g.pan.0 + r.x * g.zoom, view.y + g.pan.1 + (r.y + r.h) * g.zoom + 2.0);
    match key {
        "lora-name" | "lora-add" => {
            let Some((_, r)) = gm.widgets.iter().find(|(i, _)| matches!(def(n.op).widgets[*i], W::Loras { .. })).copied() else {
                return;
            };
            let rows = n.loras().len();
            let rr = lora_row_rects(r, rows)[row.min(rows)];
            let (x, y) = below(rr);
            app.graph.combo = Some(graph::ComboOpen { id, key: "loras", row: (key == "lora-name").then_some(row), x, y });
        }
        "lora-remove" => graph::remove_lora(app, id, row),
        "collapse" => graph::set_collapsed(app, &[id], !n.collapsed),
        _ => {
            let Some((i, r)) = gm.widgets.iter().find(|(i, _)| def(n.op).widgets[*i].key() == key).copied() else {
                return;
            };
            match def(n.op).widgets[i] {
                W::Button { .. } => graph::press_button(app, id, key),
                W::Combo { .. } => {
                    let (x, y) = below(r);
                    app.graph.combo = Some(graph::ComboOpen { id, key, row: None, x, y });
                }
                W::Text { .. } => open_typing(app, id, key, 0, Some(app.graph.press.0)),
                _ => {}
            }
        }
    }
}

/// Opens a widget (or the title: key "") for typing; `click`: where it was clicked (window x), for the caret.
fn open_typing(app: &mut App, id: u64, key: &'static str, row: usize, click: Option<f32>) {
    end_typing(app);
    let was = match (key, app.graph.node(id)) {
        ("", _) => match raw_title(&app.graph, id) {
            Some(t) => json!(t),
            None => return,
        },
        (_, None) => return,
        ("loras", Some(n)) => json!(n.loras().get(row).map(|(_, s)| *s).unwrap_or(1.0)),
        (k, Some(n)) => n.params.get(k).cloned().unwrap_or(Value::Null),
    };
    let text = typing_text(&app.graph, id, key, row);
    let g = &mut app.graph;
    g.typing_caret = click.map(|x| caret_at(id, key, x, &text));
    g.typing_was = was;
    g.typing_seq += 1;
    g.typing = Some((id, key, row));
    focus_request(("field", ("korat-graph-typing", g.typing_seq)));
    repaint();
}

/// A wire let go: into the slot it snapped to (see [`wire_snap`]), onto the open pack's panel (the slot is let out),
/// or over nothing (the node search, the new node gets the wire).
fn drop_wire(app: &mut App, from: Option<(u64, usize)>, to: Option<(u64, usize)>, snap: Option<(u64, usize)>, (gx, gy): (f32, f32), (x, y): (f32, f32)) {
    let hit = app.graph.hit(gx, gy, tol(app.graph.zoom));
    match (hit, from, to) {
        (Hit::Io(false, _) | Hit::Title(IO_IN) | Hit::Node(IO_IN), None, Some(slot)) => return graph::expose(app, false, slot),
        (Hit::Io(true, _) | Hit::Title(IO_OUT) | Hit::Node(IO_OUT), Some(slot), _) => return graph::expose(app, true, slot),
        _ => {}
    }
    let g = &mut app.graph;
    let result = match (from, to, snap) {
        (Some((f, o)), _, Some((item, k))) => g.real_in(item, k).map(|(n, i)| g.connect(f, o, n, i)),
        (None, Some((n, i)), Some((item, k))) => g.real_out(item, k).map(|(f, o)| g.connect(f, o, n, i)),
        (_, _, None) if hit == Hit::Empty => {
            g.search = Some(Search { x, y, gx, gy, from, to });
            None
        }
        // (over a node with nothing that takes it)
        // (one with a widget that takes it: on that widget's row it would go in)
        (Some(src), _, None) => hit
            .node()
            .filter(|n| Some(*n) != g.repr(src.0) && g.group(*n).is_none())
            .filter(|n| !g.node(*n).is_some_and(|m| def(m.op).inputs.iter().any(|s| s.widget.is_some() && g.out_ty(src).is_some_and(|t| t.fits(s.ty)))))
            .map(|n| Err(format!("「{}」没有能接{}的输入", g.title_of(n).unwrap_or_default(), g.out_ty(src).map_or("", Ty::name)))),
        (None, Some(dst), None) => hit.node().filter(|n| Some(*n) != g.repr(dst.0) && g.group(*n).is_none()).map(|n| Err(format!("「{}」没有{}输出", g.title_of(n).unwrap_or_default(), g.in_ty(dst).map_or("", Ty::name)))),
        _ => None,
    };
    match result {
        Some(Ok(())) => {
            g.note = None;
            graph::save(app);
        }
        Some(Err(e)) => g.note = Some(e),
        None => {}
    }
}

fn double_click(app: &mut App) {
    let Some(r) = rect_of(GRAPH_CANVAS) else {
        return;
    };
    let (x, y) = app.graph.press;
    let (gx, gy) = app.graph.to_canvas((r.x, r.y), x, y);
    app.graph.drag = Drag::None;
    app.graph.moving.clear();
    match app.graph.hit(gx, gy, tol(app.graph.zoom)) {
        Hit::Title(IO_IN | IO_OUT) => {}
        Hit::Title(id) | Hit::Group(id) => open_typing(app, id, "", 0, None),
        Hit::Node(id) if app.graph.pack(id).is_some() => graph::open_pack(app, id),
        Hit::Cell(id, k) => {
            let Some(n) = app.graph.node(id) else { return };
            match n.op {
                Op::LoadImage => graph::open_editor(app, id, EditorKind::Mask),
                Op::LoadVideo | Op::LoadAudio => crate::jobs::open_path(&graph::input_path(app, &n.input_file())),
                _ => {
                    if let Some(&j) = n.shown.get(k) {
                        match app.jobs.get(&j) {
                            Some(job) if job.video => {
                                if let Some(f) = &job.file {
                                    crate::jobs::open_path(f);
                                }
                            }
                            Some(job) if job.image.is_some() => app.viewer = Some(ViewTarget::Job(j)),
                            _ => {}
                        }
                    }
                }
            }
        }
        Hit::Node(id) => {
            if app.graph.node(id).is_some_and(|n| n.op == Op::EncodeMoss && !n.layout.is_empty()) {
                graph::open_editor(app, id, EditorKind::Layout);
            }
        }
        _ => {}
    }
    repaint();
}

fn context_menu(app: &mut App, ev: PointerEvent) {
    let r = ev.rect;
    let (gx, gy) = app.graph.to_canvas((r.x, r.y), ev.x, ev.y);
    let hit = app.graph.hit(gx, gy, tol(app.graph.zoom));
    let node = hit.node();
    let cell = match hit {
        Hit::Cell(_, k) => Some(k),
        _ => None,
    };
    let io = match hit {
        Hit::Io(out, k) => Some((out, k)),
        _ => None,
    };
    // (on something not selected: it alone; on what is selected: all of it)
    if let Some(id) = node
        && !app.graph.is_sel(id)
    {
        app.graph.select(id);
    }
    close_popups(app);
    end_typing(app);
    tree_path().set(Vec::new());
    app.graph.menu = Some(Menu { x: ev.x, y: ev.y, gx, gy, node, cell, io });
    repaint();
}

fn keys(app: &mut App, press: &KeyPress) -> bool {
    if app.open.is_none() || app.viewer.is_some() || app.dialog.is_some() || app.graph.editor.is_some() {
        return false;
    }
    if press.key == Key::Escape && (app.graph.menu.is_some() || app.graph.search.is_some() || app.graph.combo.is_some()) {
        close_popups(app);
        repaint();
        return true;
    }
    if text_input_focused() {
        return false;
    }
    let some = !app.graph.sel.is_empty();
    match press.key {
        // (⌘Z back, ⌘X — or ⌘⇧Z — forward again)
        Key::Char('z') if press.cmd && !press.shift => {
            graph::undo(app);
            true
        }
        Key::Char('x') | Key::Char('z') if press.cmd => {
            graph::redo(app);
            true
        }
        Key::Delete | Key::Backspace if some => {
            let ids = app.graph.sel.clone();
            graph::remove_items(app, &ids);
            true
        }
        Key::Enter if press.cmd => {
            let batch = app.graph.batch;
            graph::enqueue(app, None, None, batch);
            true
        }
        Key::Char('a') if press.cmd => {
            graph::select_all(app);
            true
        }
        Key::Char('c') if press.cmd && some => {
            graph::copy(app);
            true
        }
        Key::Char('d') if press.cmd && some => {
            graph::duplicate(app);
            true
        }
        Key::Char('e') if press.cmd && press.shift && some => {
            graph::pack_sel(app);
            true
        }
        // (⌘G: a group around what is selected, as ComfyUI's; with nothing selected, grid snapping)
        Key::Char('g') if press.cmd && some => {
            graph::group_sel(app);
            true
        }
        Key::Char('g') if press.cmd => {
            app.saved.grid_snap = !app.saved.grid_snap;
            app.save();
            repaint();
            true
        }
        Key::Char('0') if press.cmd => {
            fit_view(app);
            true
        }
        // (⌥C: the selected nodes collapsed, or opened if all of them are, as ComfyUI's)
        Key::Char('c') if press.alt && !press.cmd && some => {
            graph::toggle_collapsed_sel(app);
            true
        }
        Key::Escape if some => {
            app.graph.sel.clear();
            repaint();
            true
        }
        // (out of the pack open, to the one around it)
        Key::Escape if app.graph.view != 0 => {
            let up = app.graph.views.last().map_or(0, |v| v.0);
            graph::leave_to(app, up);
            true
        }
        _ => false,
    }
}

fn fit_view(app: &mut App) {
    if let Some(r) = rect_of(GRAPH_CANVAS) {
        app.graph.fit(r.w, r.h);
        graph::save(app);
        repaint();
    }
}

/// One zoom level up (`n` = 1) or down (-1), about the view's centre.
fn zoom_step(app: &mut App, n: i32) {
    let Some(r) = rect_of(GRAPH_CANVAS) else {
        return;
    };
    let g = &mut app.graph;
    g.zoom_hold = 0.0;
    zoom_about(g, step_zoom(g.zoom, n), (r.w * 0.5, r.h * 0.5));
    repaint();
}

// ---------------------------------------------------------------- over the canvas

fn zoom_bar(app: &App) -> E {
    let t = theme();
    row()
        .key("korat-graph-zoom")
        .absolute()
        .bottom(8.0)
        .right(8.0)
        .p(2.0)
        .gap(1.0)
        .items_center()
        .radius(8.0)
        .bg(t.layer.with_alpha(0.92))
        .border(t.card_stroke)
        .child(tool("korat-graph-zoom-out", "Minus", "缩小", 22.0, 11.0).on_click(|app: &mut App| zoom_step(app, -1)))
        .child(text(format!("{:.0}%", app.graph.zoom * 100.0)).ty(FINE).color(t.text_secondary).w(36.0).text_center())
        .child(tool("korat-graph-zoom-in", "Plus", "放大", 22.0, 11.0).on_click(|app: &mut App| zoom_step(app, 1)))
        .child(tool("korat-graph-fit", "Maximize", "显示全部节点（⌘0）", 22.0, 11.0).on_click(fit_view))
        .tip("滚轮缩放；拖空白处平移；⌃ 拖动框选")
}

// ---------------------------------------------------------------- the right-click menu: a tree, as ComfyUI's

/// A row of the tree menu: it acts, or opens the rows under it beside it.
struct Item {
    label: String,
    icon: Option<&'static str>,
    color: Option<Color>,
    hint: Option<String>,
    tip: Option<&'static str>,
    checked: bool,
    danger: bool,
    separated: bool,
    act: Option<Rc<dyn Fn(&mut App)>>,
    sub: Vec<Item>,
}

impl Item {
    fn act(label: impl Into<String>, f: impl Fn(&mut App) + 'static) -> Item {
        Item { label: label.into(), icon: None, color: None, hint: None, tip: None, checked: false, danger: false, separated: false, act: Some(Rc::new(f)), sub: Vec::new() }
    }

    fn sub(label: impl Into<String>, sub: Vec<Item>) -> Item {
        Item { act: None, sub, ..Item::act(label, |_| {}) }
    }

    fn icon(mut self, name: &'static str) -> Item {
        self.icon = Some(name);
        self
    }

    fn color(mut self, c: Color) -> Item {
        self.color = Some(c);
        self
    }

    fn hint(mut self, h: impl Into<String>) -> Item {
        self.hint = Some(h.into());
        self
    }

    fn tip(mut self, t: &'static str) -> Item {
        self.tip = Some(t);
        self
    }

    fn checked(mut self, on: bool) -> Item {
        self.checked = on;
        self
    }

    fn danger(mut self) -> Item {
        self.danger = true;
        self
    }

    fn separated(mut self) -> Item {
        self.separated = true;
        self
    }
}

const TREE_PATH: &str = "korat-tree-path";

/// The rows of the tree open at each level, and whether each was opened by a click (none open when a menu opens). A
/// row opened by hovering gives way to the next row with a submenu the pointer reaches; one opened by a click stays
/// until another row with a submenu of its level is clicked. A row without a submenu leaves what is open alone.
fn tree_path() -> Local<Vec<(usize, bool)>> {
    use_state(TREE_PATH, Vec::new)
}

thread_local! {
    /// Whether this frame's press landed on a panel of the tree: the panels it does not land on are not dismissed by it
    /// (a click on a row of a panel underneath keeps what it opened, and opens nothing twice).
    static TREE_PRESS: Cell<bool> = const { Cell::new(false) };
}

fn close_menu(app: &mut App) {
    app.graph.menu = None;
    tree_path().set(Vec::new());
    repaint();
}

/// Opens row `i` of `level` (`click`: and keeps it open while the pointer goes over other rows).
fn tree_open(level: usize, i: usize, click: bool) {
    tree_path().update(|p| {
        if !click && p.get(level).is_some_and(|&(at, pinned)| pinned || at == i) {
            return;
        }
        if click && p.get(level) == Some(&(i, true)) {
            return;
        }
        p.truncate(level);
        p.push((i, click));
    });
    repaint();
}

/// The tree menu at (x, y): a panel for the first level, and one beside each row opened (on the right, else the left).
fn tree_menu(root: Vec<Item>, x: f32, y: f32) -> E {
    TREE_PRESS.with(|c| c.set(false));
    let path = tree_path();
    let open: Vec<usize> = path.get().iter().map(|(i, _)| *i).collect();
    let (ww, _) = window_size();
    let mut out = div().key("korat-tree").absolute().left(0.0).top(0.0).w(0.0).h(0.0);
    let mut items: &[Item] = &root;
    let mut at = (x, y);
    for level in 0..8 {
        out = out.child(tree_panel(level, items, at, &open));
        let Some(item) = open.get(level).and_then(|&i| items.get(i)) else { break };
        if item.sub.is_empty() {
            break;
        }
        let (Some(r), Some(panel)) = (rect_of(("korat-tree-row", level, open[level])), rect_of(("korat-tree-panel", level))) else { break };
        let w = rect_of(("korat-tree-panel", level + 1)).map_or(200.0, |p| p.w);
        let right = panel.right() + 2.0;
        at = (if right + w > ww - 4.0 { (panel.x - 2.0 - w).max(4.0) } else { right }, r.y - 5.0);
        items = &item.sub;
    }
    out
}

fn tree_panel(level: usize, items: &[Item], (x, y): (f32, f32), open: &[usize]) -> E {
    let t = theme();
    let mut panel = flyout_panel::<App>().key(("korat-tree-panel", level)).min_w(190.0).max_w(360.0).max_h(560.0).scroll_y().p(4.0).role(Role::Menu).on_press_capture(|_, _| {
        TREE_PRESS.with(|c| c.set(true));
        false
    });
    for (i, it) in items.iter().enumerate() {
        if it.separated {
            panel = panel.child(div().h(1.0).my(4.0).mx(4.0).bg(t.divider));
        }
        let has_sub = !it.sub.is_empty();
        let lit = open.get(level) == Some(&i) && has_sub;
        let fg = if it.danger { t.critical } else { t.text_primary };
        let mut r = row()
            .key(("korat-tree-row", level, i))
            .items_center()
            .gap(8.0)
            .h(28.0)
            .px(8.0)
            .radius(CONTROL_RADIUS)
            .shrink0()
            .hover_bg(t.subtle_hover)
            .when(lit, |e| e.bg(t.subtle_hover))
            .role(Role::MenuItem)
            .aria_label(it.label.clone());
        if has_sub {
            r = r.on_hover_change(move |_, on| {
                if on {
                    tree_open(level, i, false);
                }
            });
        }
        if let Some(tip) = it.tip {
            r = r.tip(tip);
        }
        r = match it.icon {
            Some(name) => r.child(icon(name, 14.0).color(it.color.unwrap_or(fg))),
            None => r.child(div().w(14.0).shrink0()),
        };
        r = r.child(text(it.label.clone()).ty(BODY_SMALL).color(fg).ellipsis().flex1());
        if let Some(h) = &it.hint {
            r = r.child(text(h.clone()).ty(FINE).color(t.text_tertiary).nowrap().ml(16.0));
        }
        if it.checked {
            r = r.child(icon("Check", 12.0).color(t.accent));
        }
        if has_sub {
            r = r.child(icon("ChevronRight", 12.0).color(t.text_secondary));
        }
        r = match it.act.clone() {
            Some(f) => r.press_bg(t.subtle_pressed).on_click(move |app: &mut App| {
                close_menu(app);
                f(app);
            }),
            None => r.on_click(move |_: &mut App| tree_open(level, i, true)),
        };
        panel = panel.child(r);
    }
    // (a press outside every panel of the tree closes it: the first one's dismissal does; Escape closes the top one)
    if level == 0 {
        panel.popover_at(x, y, close_menu)
    } else {
        panel.popover_at(x, y, move |_| {
            if TREE_PRESS.with(Cell::get) {
                return;
            }
            tree_path().update(|p| p.truncate(level - 1));
            repaint();
        })
    }
}

/// Add Node's tree: the categories, each its nodes; a click adds one where the menu was opened.
fn add_items(gx: f32, gy: f32) -> Vec<Item> {
    let t = theme();
    CATEGORIES
        .iter()
        .map(|cat| {
            let nodes = defs()
                .iter()
                .filter(|d| d.cat == *cat)
                .map(|d| {
                    let op = d.op;
                    let color = d.outputs.first().or(d.inputs.first()).map(|sd| ty_color(sd.ty)).unwrap_or(t.text_tertiary);
                    Item::act(d.title, move |app: &mut App| {
                        graph::add_node(app, op, Some((gx, gy)));
                    })
                    .icon(op_icon(op))
                    .color(color)
                    .tip(d.blurb)
                })
                .collect();
            Item::sub(crate::i18n::heading(cat), nodes)
        })
        .collect()
}

/// The empty canvas's menu.
fn canvas_items(app: &App, m: Menu) -> Vec<Item> {
    let (x, y, gx, gy) = (m.x, m.y, m.gx, m.gy);
    vec![
        Item::sub("添加节点", add_items(gx, gy)).icon("Plus"),
        Item::act("搜索节点", move |app: &mut App| app.graph.search = Some(Search { x, y, gx, gy, from: None, to: None })).icon("Search"),
        Item::act("添加分组", move |app: &mut App| graph::add_group(app, (gx, gy))).icon("Square"),
        Item::act("粘贴", move |app: &mut App| graph::paste(app, false, Some((gx, gy)))).icon("Clipboard").hint("⌘V").separated(),
        Item::act("全选", graph::select_all).icon("ListChecks").hint("⌘A"),
        Item::act("运行", |app: &mut App| {
            let batch = app.graph.batch;
            graph::enqueue(app, None, None, batch);
        })
        .icon("Play")
        .hint("⌘↩")
        .separated(),
        Item::act("显示全部节点", fit_view).icon("Maximize").hint("⌘0"),
        Item::act("网格吸附", |app: &mut App| {
            app.saved.grid_snap = !app.saved.grid_snap;
            app.save();
        })
        .icon("Crosshair")
        .hint("⌘G")
        .checked(app.saved.grid_snap),
        Item::act("打开输出文件夹", |app: &mut App| crate::jobs::open_path(&app.outputs_dir())).icon("FolderOpen").separated(),
    ]
}

fn menu(app: &App, m: Menu) -> E {
    let g = &app.graph;
    let mut items = match (m.io, m.node) {
        (Some((out, k)), _) => packs::io_items(out, k),
        (_, Some(id)) if g.sel.len() > 1 && g.is_sel(id) => packs::sel_items(app),
        (_, Some(id)) if g.node(id).is_some() => node_items(app, g.node(id).expect("checked"), m.cell),
        (_, Some(id)) if g.pack(id).is_some() => packs::pack_items(id),
        (_, Some(id)) if g.group(id).is_some() => packs::group_items(app, id),
        _ => canvas_items(app, m),
    };
    if g.view != 0 && m.node.is_none() && m.io.is_none() {
        let up = g.views.last().map_or(0, |v| v.0);
        items.insert(0, Item::act("回到上一层", move |app: &mut App| graph::leave_to(app, up)).icon("CornerUpLeft").hint("Esc"));
    }
    tree_menu(items, m.x, m.y)
}

fn node_items(app: &App, n: &Node, cell: Option<usize>) -> Vec<Item> {
    let id = n.id;
    let busy = app.graph.run.is_some();
    let mut rows = vec![
        Item::act("运行到这里", move |app: &mut App| graph::enqueue(app, Some(id), None, 1)).icon("Play").hint(if busy { "排队" } else { "" }),
        Item::act("重新生成", move |app: &mut App| graph::enqueue(app, Some(id), Some(id), 1)).icon("RefreshCw"),
    ];
    match n.op {
        Op::LoadImage => {
            rows.push(Item::act("上传…", move |app: &mut App| graph::upload(app, id)).icon("Upload").separated());
            if !n.images.is_empty() {
                rows.push(Item::act("涂遮罩…", move |app: &mut App| graph::open_editor(app, id, EditorKind::Mask)).icon("PenLine").hint("双击图片"));
            }
            if graph::mask_of(app, n, 0).is_some_and(|m| m.px.iter().any(|v| *v > 0)) {
                rows.push(Item::act("清除遮罩", move |app: &mut App| graph::clear_mask(app, id)).icon("X"));
            }
        }
        Op::LoadVideo | Op::LoadAudio => rows.push(Item::act("上传…", move |app: &mut App| graph::upload(app, id)).icon("Upload").separated()),
        Op::EncodeMoss => rows.push(Item::act("编辑布局框", move |app: &mut App| graph::open_editor(app, id, EditorKind::Layout)).icon("PenLine").separated()),
        Op::LoadModel => rows.push(Item::act("精度 / 加速细调…", move |app: &mut App| graph::open_editor(app, id, EditorKind::Advanced)).icon("Rocket").separated()),
        Op::LoadTe | Op::LoadVae => rows.push(Item::act("精度…", move |app: &mut App| graph::open_editor(app, id, EditorKind::Advanced)).icon("Rocket").separated()),
        Op::TextGen => rows.push(Item::act("精度 / 加速…", move |app: &mut App| graph::open_editor(app, id, EditorKind::Advanced)).icon("Rocket").separated()),
        _ => {}
    }
    let at = cell.unwrap_or(0);
    if !matches!(n.op, Op::LoadImage | Op::LoadVideo | Op::LoadAudio)
        && let Some(&j) = n.shown.get(at)
        && let Some(job) = app.jobs.get(&j)
    {
        let mut first = true;
        if job.image.is_some() {
            rows.push(Item::act("查看大图", move |app: &mut App| app.viewer = Some(ViewTarget::Job(j))).icon("Maximize2").hint("双击").separated());
            first = false;
        }
        if job.video
            && let Some(f) = job.file.clone()
        {
            let r = Item::act("播放视频", move |_: &mut App| crate::jobs::open_path(&f)).icon("Play");
            rows.push(if first { r.separated() } else { r });
            first = false;
        }
        if let Some(file) = job.file.clone() {
            let shown = file.clone();
            let r = Item::act("打开文件", move |_: &mut App| crate::jobs::open_path(&file)).icon("ExternalLink");
            rows.push(if first { r.separated() } else { r });
            rows.push(Item::act(if cfg!(target_os = "macos") { "在访达中显示" } else { "在文件夹中显示" }, move |_: &mut App| crate::jobs::reveal_path(&shown)).icon("FolderOpen"));
        }
    }
    let folded = n.collapsed;
    rows.push(Item::act(if folded { "展开" } else { "收起" }, move |app: &mut App| graph::set_collapsed(app, &[id], !folded)).icon(if folded { "ChevronDown" } else { "ChevronRight" }).hint("⌥C").separated());
    rows.push(Item::act("重命名", move |app: &mut App| open_typing(app, id, "", 0, None)).icon("Pencil"));
    rows.push(Item::act("复制", graph::copy).icon("Copy").hint("⌘C"));
    rows.push(Item::act("复制一份", graph::duplicate).icon("CopyPlus").hint("⌘D"));
    rows.push(Item::act("打包", graph::pack_sel).icon("Package").hint("⌘⇧E"));
    rows.push(Item::act("建分组", graph::group_sel).icon("Square").hint("⌘G"));
    rows.push(Item::act("删除", move |app: &mut App| graph::remove_node(app, id)).icon("Trash2").hint("⌫").danger());
    rows
}

/// A combo's choices, under it (for the LoRA rows: the node family's LoRA files).
fn combo_list(app: &App, c: graph::ComboOpen) -> E {
    let Some(n) = app.graph.node(c.id) else {
        return div();
    };
    let (id, key, row) = (c.id, c.key, c.row);
    let (src, wd) = if key == "loras" {
        (Src::Lora, None)
    } else {
        let Some(wd) = def(n.op).widgets.iter().find(|w| w.key() == key).copied() else {
            return div();
        };
        let W::Combo { src, .. } = wd else {
            return div();
        };
        (src, Some(wd))
    };
    if let Src::Inputs(kind) = src {
        return super::assets::picker(app, id, key, kind, (c.x, c.y));
    }
    let cur = match (key, row) {
        ("loras", Some(r)) => n.loras().get(r).map(|(f, _)| f.clone()).unwrap_or_default(),
        ("loras", None) => String::new(),
        _ => n.text(key),
    };
    let taken: Vec<String> = if key == "loras" { n.loras().into_iter().map(|(f, _)| f).collect() } else { Vec::new() };
    let rows: Vec<MenuRow<App>> = choices(app, src, n)
        .into_iter()
        .filter(|choice| key != "loras" || *choice == cur || !taken.contains(choice))
        .map(|choice| {
            let label = match (choice.is_empty(), src, wd) {
                (true, Src::Fixed(_), _) => "（空）".to_owned(),
                (true, _, Some(wd)) => shown_value(&wd, None),
                _ => choice.clone(),
            };
            let on = choice == cur;
            let hint = graph::choice_hint(app, src, &choice);
            let r = menu_row(label, move |app: &mut App| {
                if key == "loras" {
                    graph::set_lora(app, id, row, choice.clone());
                } else {
                    graph::set_param(app, id, key, json!(choice));
                }
                graph::save(app);
            })
            .checked(on)
            .radio();
            match hint {
                Some(h) if !h.is_empty() => r.hint(h),
                _ => r,
            }
        })
        .collect();
    let close: Handler<App> = Rc::new(|app: &mut App| {
        app.graph.combo = None;
        repaint();
    });
    let dismiss = close.clone();
    let model_list = matches!(src, Src::Dit | Src::Te | Src::Vae | Src::Lora);
    let panel = if rows.len() <= usize::from(!matches!(src, Src::Lora | Src::Inputs(_))) && !matches!(src, Src::Fixed(_)) {
        let words = match src {
            Src::Dit | Src::Lora | Src::Te | Src::Vae if !app.conn.models.is_object() => "正在读模型列表…",
            Src::Dit => "机器上没有这个系列的 DiT",
            Src::Lora => "机器上没有这个系列的（别的）LoRA",
            Src::Te => "机器上没有它的文本编码器",
            _ => "（无）",
        };
        flyout_panel::<App>().p(10.0).child(text(words).ty(CAPTION).color(theme().text_tertiary))
    } else {
        menu_panel(rows, close).max_h(380.0).scroll_y()
    };
    panel.key("korat-graph-combo").min_w(if model_list { 420.0 } else { 200.0 }).popover_at(c.x, c.y, move |a| dismiss(a))
}

// ---------------------------------------------------------------- the node search

/// Whether a kind of node can take (or give) a loose wire.
#[cfg(test)]
fn fits_wire(app: &App, op: Op, s: &Search) -> bool {
    wire_rank(app, op, s).is_some()
}

/// How well a kind of node takes a loose wire (lower first): an input or output of its very type, then a number
/// widget's input, then one that takes it otherwise (any, a number written out); `None`: not at all.
fn wire_rank(app: &App, op: Op, s: &Search) -> Option<u8> {
    let d = def(op);
    let rank = |from: Ty, to: Ty, socket: bool| {
        if !from.fits(to) {
            None
        } else if from != to {
            Some(2)
        } else {
            Some(u8::from(socket))
        }
    };
    match (s.from, s.to) {
        (Some((f, o)), _) => {
            let out = app.graph.node(f).and_then(|n| def(n.op).outputs.get(o))?;
            d.inputs.iter().filter_map(|i| rank(out.ty, i.ty, i.socket)).min()
        }
        (None, Some((n, i))) => {
            let inp = app.graph.node(n).and_then(|n| def(n.op).inputs.get(i))?;
            d.outputs.iter().filter_map(|o| rank(o.ty, inp.ty, false)).min()
        }
        _ => Some(0),
    }
}

pub fn matches_query(op: Op, q: &str) -> bool {
    let d = def(op);
    let q = q.trim().to_lowercase();
    // (in either language: what is shown, and the Chinese of the source)
    let has = |s: &str| s.to_lowercase().contains(&q) || crate::i18n::tr(s).to_lowercase().contains(&q);
    q.is_empty() || has(d.title) || d.key.contains(&q) || has(d.cat) || has(d.blurb)
}

fn search(app: &App, s: Search) -> E {
    let t = theme();
    let query = use_state("korat-graph-search-q", String::new);
    let q = query.get();
    let wire = s.from.is_some() || s.to.is_some();
    let found: Vec<Op> = if q.trim().is_empty() && !wire {
        Vec::new()
    } else {
        let mut ranked: Vec<(u8, Op)> = defs().iter().filter(|d| !d.cat.is_empty() && matches_query(d.op, &q)).filter_map(|d| Some((wire_rank(app, d.op, &s)?, d.op))).collect();
        ranked.sort_by_key(|(r, _)| *r);
        ranked.into_iter().map(|(_, op)| op).take(16).collect()
    };
    let first = found.first().copied();
    let set_q = query.clone();
    let field_el = field::<App>("korat-graph-search", q.clone())
        .ph("搜索节点")
        .ty(BODY_SMALL)
        .bare()
        .on_change(move |_, v| {
            set_q.set(v);
            repaint();
        })
        .on_submit(move |app, _| {
            if let Some(op) = first {
                add_searched(app, op, s);
            }
        })
        .on_key(|app: &mut App, k: &KeyPress| {
            if k.key == Key::Escape {
                app.graph.search = None;
                repaint();
                return true;
            }
            false
        })
        .build();
    if focused_id() != hash_key(("field", "korat-graph-search")) {
        focus_request(("field", "korat-graph-search"));
    }
    let mut list = col().w_full().gap(1.0).when(!found.is_empty(), |e| e.pt(4.0));
    for op in found {
        let d = def(op);
        let color = d.outputs.first().or(d.inputs.first()).map(|sd| ty_color(sd.ty)).unwrap_or(t.text_tertiary);
        list = list.child(
            row()
                .key(("korat-graph-found", d.key))
                .h(32.0)
                .px(8.0)
                .gap(8.0)
                .items_center()
                .radius(6.0)
                .hover_bg(t.subtle_hover)
                .when(Some(op) == first, |e| e.bg(t.subtle_hover))
                .role(Role::MenuItem)
                .child(icon(op_icon(op), 14.0).color(color))
                .child(text(d.title).ty(BODY_SMALL).color(t.text_primary).nowrap())
                .child(text(crate::i18n::heading(d.cat)).ty(FINE).color(t.text_tertiary).nowrap())
                .child(text(d.blurb).ty(FINE).color(t.text_tertiary).ellipsis().flex1().min_w(0.0))
                .on_click(move |app: &mut App| add_searched(app, op, s)),
        );
    }
    let dismiss = |app: &mut App| {
        app.graph.search = None;
        repaint();
    };
    flyout_panel::<App>()
        .key("korat-graph-search-panel")
        .w(440.0)
        .p(6.0)
        .child(row().w_full().h(34.0).px(8.0).gap(6.0).items_center().radius(7.0).bg(t.control_fill).border(t.control_stroke).child(icon("Search", 13.0).color(t.text_tertiary)).child(div().flex1().min_w(0.0).child(field_el)))
        .child(list)
        .popover_at(s.x, s.y, dismiss)
}

fn add_searched(app: &mut App, op: Op, s: Search) {
    use_state("korat-graph-search-q", String::new).set(String::new());
    app.graph.search = None;
    let d = def(op);
    // (a node taking a loose wire is put so the wire's end is on its slot)
    let at = match (s.from, s.to) {
        (Some(_), _) => (s.gx - 4.0, s.gy - TITLE_H - 4.0 - SLOT_H * 0.5),
        (None, Some(_)) => (s.gx - d.width + 4.0, s.gy - TITLE_H - 4.0 - SLOT_H * 0.5),
        _ => (s.gx - 20.0, s.gy - 14.0),
    };
    let id = graph::add_node(app, op, Some(at));
    let linked = match (s.from, s.to) {
        (Some((f, o)), _) => {
            let ty = app.graph.node(f).map(|n| def(n.op).outputs[o].ty).unwrap_or(Ty::Image);
            app.graph.input_for(id, ty).map(|i| app.graph.connect(f, o, id, i))
        }
        (None, Some((n, i))) => {
            let ty = app.graph.node(n).map(|m| def(m.op).inputs[i].ty).unwrap_or(Ty::Image);
            app.graph.output_for(id, ty).map(|o| app.graph.connect(id, o, n, i))
        }
        _ => None,
    };
    if let Some(Err(e)) = linked {
        app.graph.note = Some(e);
    }
    graph::save(app);
    repaint();
}

/// The run under way, what is queued and what finished (the bar's queue popover).
pub fn queue_view(app: &App) -> E {
    let t = theme();
    let g = &app.graph;
    let mut body = col().w_full().gap(4.0);
    let row_of = |no: u64, label: &str, words: String, color: Color| {
        col()
            .w_full()
            .px(8.0)
            .py(6.0)
            .gap(2.0)
            .radius(8.0)
            .bg(t.card)
            .border(t.card_stroke)
            .child(row().gap(6.0).items_center().child(text(format!("#{no}")).ty(CAPTION_STRONG).color(t.text_primary)).child(text(label.to_owned()).ty(CAPTION).color(t.text_secondary).ellipsis().flex1().min_w(0.0)))
            .child(text(words).ty(FINE).color(color))
    };
    if let Some(r) = &g.run {
        let name = r.order.get(r.at).and_then(|id| g.node(*id)).map(Node::name).unwrap_or_default();
        body = body.child(text("正在做").ty(CAPTION_STRONG).color(t.text_secondary).px(4.0).pt(4.0)).child(row_of(r.no, &r.label, format!("第 {}/{} 个：{name}", r.at + 1, r.order.len()), t.accent_text));
    }
    if let Some(other) = graph::running_tab(app).filter(|t| *t != g.tab) {
        let title = app.current().and_then(|i| i.tabs.iter().find(|x| x.id == other)).map(|x| x.title.clone()).unwrap_or_default();
        body = body.child(text(format!("「{title}」正在运行，这里排着的等它做完")).ty(CAPTION).color(t.text_tertiary).px(4.0).pt(4.0));
    }
    if !g.queue.is_empty() {
        body = body.child(row().w_full().px(4.0).pt(8.0).items_center().child(text(format!("排着 {}", g.queue.len())).ty(CAPTION_STRONG).color(t.text_secondary)).child(spacer()).child(subtle_button("清空").on_click(graph::clear_queue)));
        for q in &g.queue {
            body = body.child(row_of(q.no, &q.label, format!("{} 个节点", q.order.len()), t.text_tertiary));
        }
    }
    if !g.done.is_empty() {
        body = body.child(text("做完的").ty(CAPTION_STRONG).color(t.text_secondary).px(4.0).pt(8.0));
        for d in &g.done {
            body = body.child(row_of(d.no, &d.label, d.words.clone(), if d.ok { t.text_secondary } else { t.critical }));
        }
    }
    body
}

// ---------------------------------------------------------------- the editors

fn editor_modal(app: &mut App) -> Option<E> {
    let e = app.graph.editor.as_ref()?;
    let (kind, node) = (e.kind, e.node);
    let t = theme();
    let name = app.graph.node(node).map(Node::name).unwrap_or_default();
    let (win_w, win_h) = window_size();
    let title = match kind {
        EditorKind::Mask => format!("遮罩 · {name}"),
        EditorKind::Layout => format!("布局框 · {name}"),
        EditorKind::Advanced => format!("精度 / 加速 · {name}"),
    };
    let painter = match kind {
        EditorKind::Mask => super::canvas::mask_painter(app),
        EditorKind::Layout => super::canvas::layout_painter(app),
        EditorKind::Advanced => super::advanced::editor(app, node),
    };
    let short = app.graph.node(node).is_some_and(|n| n.op == crate::graph::Op::TextGen);
    let tall = match kind {
        EditorKind::Advanced if short => 600.0f32.min(win_h - 80.0),
        EditorKind::Advanced => 1000.0f32.min(win_h - 80.0),
        _ => win_h - 80.0,
    };
    let body = col()
        .key("korat-graph-editor")
        .w_full()
        .h(tall.max(360.0))
        .child(
            row()
                .w_full()
                .h(46.0)
                .px(16.0)
                .gap(10.0)
                .items_center()
                .border_bottom(t.divider)
                .child(text(title).ty(BODY_STRONG).color(t.text_primary))
                .child(spacer())
                .child(accent_button("完成").on_click(graph::close_editor)),
        )
        .child(div().w_full().flex1().min_h(0.0).child(painter));
    Some(dialog((win_w - 100.0).clamp(480.0, 1200.0), body, Some(Rc::new(graph::close_editor))))
}

#[cfg(test)]
mod tests;
