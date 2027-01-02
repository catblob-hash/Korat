//! The workflow canvas, ComfyUI's way: nodes with a title, typed coloured slots (inputs left, outputs right), their
//! parameters as widgets in the node, pictures under them; wires coloured by type. The right button adds nodes. Nothing is
//! outlined but what is selected or at work: a node is a tile on the ground, its options are blocks cut out of it one
//! under another (a faded line between them), its slots dots on its edges, and what stands out of it is a button.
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
use fluent::{Key, KeyPress, Rect, Ui, rect};
use serde_json::{Value, json};

use crate::app::{App, ViewTarget};
use crate::brand::{Palette, palette};
use crate::graph::{
    self, B, Do, Does, Drag, EditorKind, GROUP_TITLE_H, Graph, Hit, IO_IN, IO_OUT, L, LoraPart, MIN_W, Menu, Node, Op, Opens, Part, R, SLOT_H, Search, Service, Src, State, T, TITLE_H, Ty, W, choices, def, geom, lora_parts, lora_row_rects, need_h, pack_geom,
    shown_value, snap, stepped, typed,
};
use crate::pics::{self, Pic, Spot};

use super::widgets::{E, fade_across, fade_down, fit, paint_svg, tool};
use super::{GRAPH_CANVAS, MOD_CMD, MOD_CTRL, MOD_SHIFT, mods};
use crate::graph::{PAD, TITLE_X};

mod packs;
mod selection;
#[cfg(feature = "phone")]
pub mod touch;

// ---------------------------------------------------------------- colours

/// The colours of the slot types.
pub fn ty_color(ty: Ty) -> Color {
    crate::brand::wire(ty)
}

pub fn op_icon(op: Op) -> &'static str {
    def(op).icon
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
/// Continuous zoom (trackpad, pinch) per pixel, log scale: about one level near 100% per wheel line.
pub const ZOOM_PER_PX: f32 = 0.0025;
/// How much further (log scale) a continuous zoom must push to leave 100% once it has stopped there.
const ZOOM_HOLD: f32 = 0.12;
/// A press that moves less than this (in the window) is a click.
const STILL: f32 = 3.0;

/// The level `n` levels above (below, for `n` < 0) zoom `z`; from between two levels the first step lands on the next.
fn step_zoom(z: f32, n: i32) -> f32 {
    step_in(&ZOOM_LEVELS, z, n)
}

/// The same among other levels (past the last of them it stays where it is).
pub(super) fn step_in(levels: &[f32], z: f32, n: i32) -> f32 {
    let mut z = z;
    for _ in 0..n.unsigned_abs() {
        z = if n > 0 { levels.iter().copied().find(|&l| l > z * 1.001) } else { levels.iter().rev().copied().find(|&l| l < z / 1.001) }.unwrap_or(z);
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
            let n = (sy.abs() / fluent::ui::WHEEL_NOTCH).round().clamp(1.0, 3.0) as i32;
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
        Drag::Pan { start, keeps } => {
            g.pan = (start.0 + dx, start.1 + dy);
            g.drag = Drag::Pan { start, keeps: keeps || dx.abs() >= STILL || dy.abs() >= STILL };
        }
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
    gm.widgets.iter().find(|(w, _)| d.widgets[*w].key() == key).is_some_and(|(_, r)| cx >= n.x - tol(z) && cx <= r.right() && cy >= r.y && cy <= r.bottom())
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
            let kinds = g.out_kinds(src)?;
            let own = g.repr(src.0);
            for id in g.visible().into_iter().filter(|id| Some(*id) != own) {
                if let Some(n) = g.node(id) {
                    for (i, q) in geom(n).inputs.iter().copied().enumerate() {
                        if q.0.is_nan() || !kinds.go_into(&def(n.op).inputs[i]) || g.rings(src.0, id) {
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
                        if g.in_slot(*s).is_some_and(|d| kinds.go_into(d)) && !g.rings(src.0, s.0) {
                            cands.push((id, k, gm.inputs[k], g.input_of(s.0, s.1).is_some()));
                        }
                    }
                }
            }
        }
        (None, Some(dst)) => {
            let slot = g.in_slot(dst)?;
            let own = g.repr(dst.0);
            for id in g.visible().into_iter().filter(|id| Some(*id) != own) {
                if let Some(n) = g.node(id) {
                    for (o, q) in geom(n).outputs.iter().copied().enumerate() {
                        if !q.0.is_nan() && g.out_kinds((id, o)).is_some_and(|k| k.go_into(slot)) && !g.rings(id, dst.0) {
                            cands.push((id, o, q, false));
                        }
                    }
                } else if let Some(p) = g.pack(id) {
                    let gm = pack_geom(p);
                    for (k, s) in p.outs.iter().enumerate() {
                        if g.out_kinds(*s).is_some_and(|k| k.go_into(slot)) && !g.rings(s.0, dst.0) {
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
            let mut mine: Vec<&(u64, usize, (f32, f32), bool)> = cands.iter().filter(|c| c.0 == over).collect();
            // (a slot for this very kind of thing before one that takes it as something else)
            if let Some(ty) = from.and_then(|s| g.out_ty(s)) {
                mine.sort_by_key(|c| !g.real_in(c.0, c.1).and_then(|s| g.in_slot(s)).is_some_and(|s| s.is_for(ty)));
            }
            match nearest(&mut mine.iter().copied()) {
                Some((item, k, dist)) if dist <= SLOT_H * 1.5 => Some((item, k)),
                _ => mine.iter().find(|c| !c.3).or(mine.first()).map(|c| (c.0, c.1)),
            }
        }
        None => nearest(&mut cands.iter()).filter(|c| c.2 * g.zoom <= 48.0).map(|c| (c.0, c.1)),
    }
}

// ---------------------------------------------------------------- the view

/// The canvas with all that is painted on it.
fn drawn(app: &mut App, canvas: E) -> E {
    crate::conn::want_models(app);
    // (families, and the values a sampler starts on, follow the graph and the models as they change)
    if graph::refresh_families(app) {
        graph::save_auto(app);
    }
    // (what changed since the last frame: an undo step)
    graph::settle(&mut app.graph);
    let mut canvas = canvas.child(custom::<App>(paint).absolute().inset(0.0).pass_through());
    // (nodes and packs clear of each other paint in one layer, their text boxes over it; one over another starts the
    // next layer: it hides all of what is under it, the words too, where one layer would draw every box before any words)
    {
        let g = &app.graph;
        // (of those in sight alone: `node` and `packs::pack` paint no other)
        let sight = graph::view_rect().map(|r| {
            let (at, end) = (g.to_canvas((r.x, r.y), r.x, r.y), g.to_canvas((r.x, r.y), r.right(), r.bottom()));
            rect(at.0, at.1, end.0 - at.0, end.1 - at.1).inset(-60.0 / g.zoom)
        });
        let seen = |gm: &graph::Geom, failed: bool| sight.is_none_or(|s| painted_rect(gm, failed, g.zoom).intersects(&s));
        let mut layer = Layer::default();
        for n in g.nodes.iter().filter(|n| n.pack == g.view) {
            let (gm, failed) = (geom(n), matches!(state_of(n), State::Failed(_)));
            if seen(&gm, failed) {
                canvas = layer.add(canvas, n.id, &gm, failed, g.zoom);
                layer.boxes.extend(text_boxes(app, n));
            }
        }
        for pk in g.packs.iter().filter(|q| q.parent == g.view) {
            let (gm, failed) = (pack_geom(pk), matches!(g.pack_state(pk.id), State::Failed(_)));
            if seen(&gm, failed) {
                canvas = layer.add(canvas, pk.id, &gm, failed, g.zoom);
            }
        }
        canvas = layer.close(canvas);
    }
    canvas.child(custom::<App>(paint_top).absolute().inset(0.0).pass_through())
}

pub fn view(app: &mut App) -> E {
    let t = theme();
    let p = palette();
    let canvas = div()
        .key(GRAPH_CANVAS)
        .w_full()
        .h_full()
        .clip()
        .bg(p.ground)
        .role(Role::Application)
        .aria_label("工作流画布")
        .on_pointer(pointer)
        .on_double_click(double_click)
        .on_context_menu(context_menu)
        .on_key_global(keys);
    let mut canvas = drawn(app, canvas);
    if let Some(field) = typing_box(app) {
        canvas = canvas.child(field);
    }
    // (its file is there: which nodes it has is the backend's to say)
    if app.graph.fresh && matches!(app.conn.link, crate::conn::Link::NeedsSetup(_) | crate::conn::Link::Down(_)) {
        canvas = canvas.child(col().absolute().inset(0.0).center().pass_through().child(text("连上这个实例的服务端后显示工作流").ty(BODY).color(p.dim)));
    }
    // (for what is selected: under the canvas's own controls)
    canvas = canvas.children(selection::bar(app)).children(selection::gap(app));
    canvas = canvas.child(zoom_bar(app)).children(super::queue::panel(app)).child(super::actions(app));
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

/// Nodes and packs that paint in one layer, as they are gathered.
#[derive(Default)]
struct Layer {
    /// Each, and whether it lies over one of an earlier layer.
    items: Vec<(u64, bool)>,
    /// What they paint on (canvas).
    rects: Vec<Rect>,
    boxes: Vec<E>,
    /// What is on the canvas already: the tiles of the layers before.
    under: Vec<Rect>,
    tiles: Vec<Rect>,
}

impl Layer {
    /// Adds an item; where it paints over one of those gathered, they go on the canvas first.
    fn add(&mut self, canvas: E, id: u64, gm: &graph::Geom, failed: bool, z: f32) -> E {
        let (r, own) = (painted_rect(gm, failed, z), rect(gm.x, gm.y, gm.w, gm.h));
        let canvas = if self.rects.iter().any(|q| q.intersects(&r)) { self.close(canvas) } else { canvas };
        self.items.push((id, self.under.iter().any(|q| q.intersects(&own))));
        self.rects.push(r);
        self.tiles.push(own);
        canvas
    }

    fn close(&mut self, canvas: E) -> E {
        self.rects.clear();
        let (items, boxes) = (std::mem::take(&mut self.items), std::mem::take(&mut self.boxes));
        if items.is_empty() {
            return canvas;
        }
        self.under.append(&mut self.tiles);
        canvas.child(custom::<App>(move |app: &mut App, ui, r| paint_items(app, ui, r, &items)).absolute().inset(0.0).pass_through()).children(boxes)
    }
}

/// Where a node or a pack paints (canvas), at most: its outline and its slots, which do not get smaller with the zoom,
/// and under it what went wrong.
fn painted_rect(gm: &graph::Geom, failed: bool, z: f32) -> Rect {
    let m = 9.0 + 7.0 / z;
    let (w, h) = if failed { (gm.w.max(180.0) * 1.6 + 16.0, gm.h + 40.0) } else { (gm.w, gm.h) };
    rect(gm.x - m, gm.y - m, w + m * 2.0, h + m * 2.0)
}

// ---------------------------------------------------------------- painting

thread_local! {
    /// What the pointer was on in the last frame drawn (see [`pointed`]).
    static POINTED: Cell<Option<Hit>> = const { Cell::new(None) };
}

/// Whether a pointer at `p` is on the canvas itself, not on what lies over it. (The canvas's painters cannot ask
/// `Ui::pointer_in`: they take no pointer, so for them it never is.)
pub fn on_canvas(app: &App, p: (f32, f32)) -> bool {
    let g = &app.graph;
    let covered = app.dialog.is_some() || app.viewer.is_some() || g.menu.is_some() || g.search.is_some() || g.combo.is_some() || g.editor.is_some() || popover_open() || overlay_rects().iter().any(|r| r.contains(p.0, p.1));
    let over = |key: &str| rect_of(key).is_some_and(|r| r.contains(p.0, p.1));
    !covered && over(GRAPH_CANVAS) && !super::side::over_panel(p.0, p.1) && !over(ZOOM_BAR) && !over(super::ACTIONS) && !over(super::queue::PANEL) && !over(selection::BAR) && !over(selection::GAP_BAR) && !(g.view != 0 && over(packs::TRAIL))
}

/// All the window shows of a pointer at `p`: what it is on. None where more than the canvas may show it (a panel, a
/// field, a menu, a drag).
fn pointed(app: &App, p: (f32, f32)) -> Option<Hit> {
    let g = &app.graph;
    if app.open.is_none() || app.home || app.drop_hover || g.typing.is_some() || !matches!(g.drag, Drag::None) || !on_canvas(app, p) {
        return None;
    }
    let r = graph::view_rect()?;
    let (gx, gy) = g.to_canvas((r.x, r.y), p.0, p.1);
    let hit = g.hit(gx, gy, tol(g.zoom));
    match hit {
        // (a field may be over it)
        Hit::Widget(id, i, _) if g.node(id).is_none_or(|n| matches!(def(n.op).widgets[i], W::Text { multiline: true, .. })) => None,
        _ => Some(hit),
    }
}

/// Whether the pointer at `p` shows as anything else than in the last frame.
pub fn pointer_shows(app: &App, p: (f32, f32)) -> bool {
    let now = pointed(app, p);
    now.is_none() || now != POINTED.with(Cell::get)
}

/// A wire with one end.
#[derive(Clone, Copy)]
enum Loose {
    /// It comes out of an output, and carries one of these.
    Carries(graph::Kinds),
    /// It goes into this input.
    Into(&'static graph::SlotDef),
}

impl Loose {
    fn carries(self) -> bool {
        matches!(self, Loose::Carries(_))
    }

    fn ty(self) -> Ty {
        match self {
            Loose::Carries(kinds) => kinds.first(),
            Loose::Into(s) => s.ty,
        }
    }
}

/// What the canvas's painters share in a frame, worked out by the first (the ground's).
#[derive(Clone, Copy)]
struct Frame {
    hit: Hit,
    /// The loose wire; the slot it would go into.
    loose: Option<Loose>,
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

/// The nodes and packs of a layer; one that lies over another is cut out of it, a gap of the ground around it.
fn paint_items(app: &mut App, ui: &mut Ui<'_>, r: Rect, items: &[(u64, bool)]) {
    let app: &App = app;
    let g = &app.graph;
    let (p, f, z) = (palette(), frame(), g.zoom);
    ui.with_clip(r, |ui| {
        for (id, over) in items {
            if *over && let Some(q) = g.item_rect(*id) {
                let (x, y) = screen(g, r)((q.x, q.y));
                ui.fill(rect(x, y, q.w * z, q.h * z).inset(-GAP), NODE_R * z + GAP, p.ground);
            }
            if let Some(n) = g.node(*id) {
                node(ui, app, n, screen(g, r), z, p, f, r);
            } else if let Some(pk) = g.pack(*id) {
                packs::pack(ui, app, pk, screen(g, r), z, p, f, r);
            }
        }
    });
}

/// The corner radius of a node (canvas).
const NODE_R: f32 = 10.0;
/// How wide a node's outline is; and the ground left between a node and the node under it.
const GAP: f32 = 2.0;

/// A node's tile with its outline right around it, or the thin line everything with round corners has.
fn tile(ui: &mut Ui<'_>, s: Rect, z: f32, outline: Option<Color>, p: &Palette) {
    let r = NODE_R * z;
    if let Some(c) = outline {
        ui.fill(s.inset(-GAP), r + GAP, c);
        ui.fill(s, r, p.tile);
    } else {
        ui.block(s, r, p.tile);
    }
}

/// How a node stands: one that cannot run has failed before it is tried.
fn state_of(n: &Node) -> &State {
    static LOST: State = State::Failed(String::new());
    if def(n.op).lost.is_some() { &LOST } else { &n.state }
}

/// The outline of a node: at work, failed, selected.
fn outline_of(state: &State, selected: bool, p: &Palette) -> Option<Color> {
    match state {
        State::Running => Some(p.eye),
        State::Failed(_) => Some(p.red),
        _ => selected.then_some(p.solid),
    }
}

/// How a slot shows.
#[derive(Clone, Copy, Default)]
struct Look {
    /// Under the pointer, or the loose wire may go into it; or it may not.
    hot: bool,
    faint: bool,
    /// Where the loose wire would go if let go.
    snapped: bool,
}

/// How slot `k` of an item shows: an input, or an output that carries `ty`.
fn look(f: Frame, item: u64, k: usize, input: bool, sd: &graph::SlotDef, ty: Ty) -> Look {
    let hit = f.hit == if input { Hit::Input(item, k) } else { Hit::Output(item, k) };
    // (a loose wire from an output looks for inputs, one from an input for outputs)
    let fits = f.loose.map(|l| match l {
        Loose::Carries(kinds) => input && kinds.go_into(sd),
        Loose::Into(s) => !input && s.takes(ty),
    });
    let sought = f.loose.is_some_and(|l| l.carries() == input);
    Look { hot: hit || fits == Some(true), faint: sought && fits == Some(false), snapped: sought && f.snapped == Some((item, k)) }
}

/// A slot: a ball of its type's colour, its middle on its node's edge, wired or not; bigger under the pointer, bigger
/// still where the loose wire would go.
fn socket(ui: &mut Ui<'_>, (cx, cy): (f32, f32), z: f32, ty: Ty, l: Look, p: &Palette) {
    let color = if l.faint { p.ground.mix(ty_color(ty), 0.3) } else { ty_color(ty) };
    let size = if l.snapped {
        7.0
    } else if l.hot {
        6.0
    } else {
        DOT_R
    };
    let r = z.max(0.6) * size;
    ui.fill(rect(cx - r, cy - r, r * 2.0, r * 2.0), r, color);
}

/// The radius of a slot's dot (canvas; on screen never less than 0.6 of it).
const DOT_R: f32 = 4.5;

/// Over the nodes: an open pack's inputs and outputs, the wire being pulled, the selection box.
fn paint_top(app: &mut App, ui: &mut Ui<'_>, r: Rect) {
    let app: &App = app;
    let (g, p) = (&app.graph, palette());
    let (z, sc) = (g.zoom, screen(g, r));
    let f = frame();
    let loose = f.loose;
    let width = wire_width(z);
    ui.with_clip(r, |ui| {
        if let Some(pk) = g.pack(g.view) {
            packs::io_panels(ui, g, pk, sc, z, p, f);
        }
        // the wire being pulled, over the nodes
        if let Drag::Wire { from, to, at, snap } = g.drag {
            let color = loose.map(|l| ty_color(l.ty())).unwrap_or(p.sub);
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
        selection::outline(ui, g, r, p);
        // the selection box
        if let (Drag::Box { .. }, Some(q)) = (g.drag, ui.input.pointer) {
            let a = g.press;
            let b = rect(a.0.min(q.0), a.1.min(q.1), (a.0 - q.0).abs(), (a.1 - q.1).abs());
            ui.card(b, 3.0, p.solid.fade(0.10), p.solid.fade(0.7));
        }
    });
}

/// The ground: the grid, groups and wires (and what the other painters share).
fn paint(app: &mut App, ui: &mut Ui<'_>, r: Rect) {
    DRAWN.with(|d| d.borrow_mut().clear());
    POINTED.with(|q| q.set(ui.input.pointer.and_then(|at| pointed(app, at))));
    let grid_size = app.saved.grid_size;
    let snapping = app.saved.grid_snap;
    let app: &App = app;
    let p = palette();
    let g = &app.graph;
    let z = g.zoom;
    let o = (r.x + g.pan.0, r.y + g.pan.1);
    let sc = move |q: (f32, f32)| (o.0 + q.0 * z, o.1 + q.1 * z);
    let hit = match ui.input.pointer {
        Some((x, y)) if on_canvas(app, (x, y)) => g.hit((x - o.0) / z, (y - o.1) / z, tol(z)),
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
    // the loose wire; the slot it would go into
    let loose: Option<Loose> = match g.drag {
        Drag::Wire { from: Some(s), .. } => g.out_kinds(s).map(Loose::Carries),
        Drag::Wire { to: Some(s), .. } => g.in_slot(s).map(Loose::Into),
        _ => None,
    };
    let snapped = match g.drag {
        Drag::Wire { snap, .. } => snap,
        _ => None,
    };
    FRAME.with(|f| f.set(Some(Frame { hit, loose, snapped })));
    ui.with_clip(r, |ui| {
        grid(ui, r, o, z, if snapping { grid_size } else { 20.0 }, p);
        for gr in g.groups.iter().filter(|q| q.parent == g.view) {
            packs::group(ui, g, gr, sc, z, p, hit, r);
        }
        let width = wire_width(z);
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
            // (opaque, a selected one brighter: the pieces of a wire lie over each other at their ends)
            curve(ui, sc(a), sc(b), z, if lit { width * 1.35 } else { width }, if lit { ty_color(ty) } else { wire_rest(ty, p) });
        }
        if let Some(pk) = g.pack(g.view) {
            packs::io_wires(ui, g, pk, sc, z, width, p);
        }
    });
}

/// Lines every `step` canvas pixels (the snapping grid when it is on), every fifth stronger; thinned out when dense.
fn grid(ui: &mut Ui<'_>, r: Rect, o: (f32, f32), z: f32, step: f32, p: &Palette) {
    let major = p.grid.mix(p.text, 0.02);
    let mut step = step.max(2.0) * z;
    let mut every = 5i64;
    while step < 8.0 {
        step *= 5.0;
        every = 1;
    }
    let mut i = ((r.x - o.0) / step).ceil() as i64;
    let mut x = o.0 + i as f32 * step;
    while x < r.right() {
        ui.fill(rect(x.floor(), r.y, 1.0, r.h), 0.0, if i.rem_euclid(every) == 0 { major } else { p.grid });
        x += step;
        i += 1;
    }
    let mut j = ((r.y - o.1) / step).ceil() as i64;
    let mut y = o.1 + j as f32 * step;
    while y < r.bottom() {
        ui.fill(rect(r.x, y.floor(), r.w, 1.0), 0.0, if j.rem_euclid(every) == 0 { major } else { p.grid });
        y += step;
        j += 1;
    }
}

/// A wire's colour when neither end is selected: a little into the ground, opaque.
fn wire_rest(ty: Ty, p: &Palette) -> Color {
    p.ground.mix(ty_color(ty), 0.9)
}

fn wire_width(z: f32) -> f32 {
    (2.2 * z).clamp(1.2, 3.5)
}

/// A wire: ComfyUI's spline, leaving the output to the right and entering the input from the left.
fn curve(ui: &mut Ui<'_>, a: (f32, f32), b: (f32, f32), z: f32, width: f32, color: Color) {
    let d = ((b.0 - a.0).hypot(b.1 - a.1) * 0.25).max(30.0 * z);
    let (c1, c2) = ((a.0 + d, a.1), (b.0 - d, b.1));
    // (it lies between its four points: out of sight where they all are to one side)
    let (left, top) = (a.0.min(c2.0), a.1.min(b.1));
    if !rect(left, top, b.0.max(c1.0) - left, a.1.max(b.1) - top).inset(-2.0 * width).intersects(&ui.clip) {
        return;
    }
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

/// A picture fitted into a cell, centred; its rectangle.
fn fitted(pic: Pic, cell: Rect) -> Rect {
    let (fw, fh) = fit((pic.w as f32, pic.h as f32), cell.w, cell.h);
    rect(cell.x + (cell.w - fw) * 0.5, cell.y + (cell.h - fh) * 0.5, fw, fh)
}

#[allow(clippy::too_many_arguments)]
fn node(ui: &mut Ui<'_>, app: &App, n: &Node, sc: impl Fn((f32, f32)) -> (f32, f32) + Copy, z: f32, p: &Palette, f: Frame, view: Rect) {
    let d = def(n.op);
    let gm = geom(n);
    let (x, y) = sc((gm.x, gm.y));
    let (w, h) = (gm.w * z, gm.h * z);
    let s = rect(x, y, w, h);
    if !s.inset(-40.0).intersects(&view) {
        return;
    }
    let (g, hit) = (&app.graph, f.hit);
    let selected = g.is_sel(n.id);
    let detail = z >= 0.45;
    let head = TITLE_H * z;
    let bypassed = g.is_bypassed(n.id);
    if bypassed {
        tile(ui, s, z, selected.then_some(p.solid), &pale(p));
    } else {
        tile(ui, s, z, outline_of(state_of(n), selected, p), p);
    }
    let faint = Faint::begin(ui, bypassed);
    // progress along the top, as ComfyUI draws it (a decoder waiting for its sampler shows none: it is the sampler's)
    if n.state == State::Running
        && let Some(j) = n.job.and_then(|j| app.jobs.get(&j))
        && j.total > 0
    {
        let (done, all) = (n.progress.0 as f32, n.progress.1.max(1) as f32);
        let frac = ((done + j.step as f32 / j.total as f32) / all).clamp(0.02, 1.0);
        progress(ui, s, z, frac, p);
    }
    if detail {
        let tag = match &n.state {
            _ if bypassed => None,
            State::Running => n
                .job
                .and_then(|j| app.jobs.get(&j))
                .filter(|j| j.total > 0)
                .map(|j| if n.progress.1 > 1 { format!("{}/{} · {}/{}", n.progress.0 + 1, n.progress.1, j.step, j.total) } else { format!("{}/{}", j.step, j.total) }),
            State::Failed(_) => Some("出错".into()),
            _ => n.ms.filter(|ms| *ms >= 1000 && n.state == State::Done).map(|ms| format!("{:.1} 秒", ms as f32 / 1000.0)),
        };
        title(ui, s, z, &tx(&n.name()), tag.map(|s| (tx(&s).to_string(), tag_color(&n.state, p))), p);
    }
    if n.collapsed {
        // (a slot on either end where wires meet it)
        if g.wires.iter().any(|wi| wi.to == n.id) {
            socket(ui, (x, y + head * 0.5), z, Ty::Any, Look::default(), p);
        }
        if g.wires.iter().any(|wi| wi.from == n.id) {
            socket(ui, (x + w, y + head * 0.5), z, Ty::Any, Look::default(), p);
        }
        faint.end(ui, s, z, n.bypassed && detail, p);
        if !bypassed {
            failure(ui, n, s, z, p, detail);
        }
        return;
    }
    // slots
    let sty = scaled(CAPTION, z);
    let input_socket = |ui: &mut Ui<'_>, i: usize| {
        let sd = &d.inputs[i];
        let at = sc(gm.inputs[i]);
        socket(ui, at, z, g.shown_in((n.id, i)), look(f, n.id, i, true, sd, sd.ty), p);
        at
    };
    // (the names of the inputs and the outputs, by their rows)
    let mut names: Vec<(f32, String, String)> = Vec::new();
    for (i, sd) in d.inputs.iter().enumerate() {
        if gm.inputs[i].0.is_nan() || sd.widget.is_some() {
            continue;
        }
        let (_, py) = input_socket(ui, i);
        if detail {
            names.push((py, slot_words(g, n, i, false, sd), String::new()));
        }
    }
    for (i, sd) in d.outputs.iter().enumerate() {
        if gm.outputs[i].0.is_nan() {
            continue;
        }
        let (px, py) = sc(gm.outputs[i]);
        let ty = g.out_ty((n.id, i)).unwrap_or(sd.ty);
        socket(ui, (px, py), z, ty, look(f, n.id, i, false, sd, ty), p);
        if detail {
            let count = n.outs.get(i).cloned().flatten().map(|d| d.len()).filter(|c| *c > 1);
            let name = slot_words(g, n, i, true, sd);
            let label = match count {
                Some(c) => format!("{name} ×{c}"),
                None => name,
            };
            match names.iter_mut().find(|n| (n.0 - py).abs() < 1.0) {
                Some(row) => row.2 = label,
                None => names.push((py, String::new(), label)),
            }
        }
    }
    for (py, into, out) in &names {
        // (too narrow for both: each has half, or what the other leaves)
        let all = (w - TITLE_X * 2.0 * z - 10.0 * z).max(0.0);
        let y = py - sty.line * 0.5;
        let wants = if out.is_empty() { 0.0 } else { ui.measure(out, &sty) };
        let used = if into.is_empty() { 0.0 } else { name_beside(ui, into, (x + TITLE_X * z, y), &sty, p.sub, all - wants.min(all * 0.5)) };
        if !out.is_empty() {
            let room = wants.min(all - used).max(0.0);
            name_beside(ui, out, (x + w - TITLE_X * z - room, y), &sty, p.sub, room.max(wants.min(room + 0.5)));
        }
    }
    // options: blocks one under another, nothing between them, a faded line where one goes on from the one over it
    let strips: Vec<(bool, bool)> = gm.widgets.iter().map(|(i, _)| strip_ends(n, &d.widgets[*i])).collect();
    for (k, (i, wr)) in gm.widgets.iter().enumerate() {
        let (wx, wy) = sc((wr.x, wr.y));
        let r = rect(wx, wy, wr.w * z, wr.h * z);
        let hot = matches!(hit, Hit::Widget(id, wi, _) if id == n.id && wi == *i);
        let wd = &graph::own::on(n, &d.widgets[*i]);
        if let W::Loras { .. } = wd {
            loras(ui, n, *i, r, z, p, hit, detail);
        } else if n.widget_wired(wd.key()) {
            // (its value comes from the wire: its name, and a number that came in)
            well(ui, r, z, p);
            if detail {
                let ty = scaled(CAPTION, z);
                let all = r.w - 30.0 * z;
                let words = wired_words(g, n, wd.key());
                let wants = words.as_ref().map_or(0.0, |w| ui.measure(w, &ty)).min(all * 0.5);
                let lw = name_beside(ui, &label_of(n, wd), (r.x + WELL_X * z, r.y + (r.h - ty.line) * 0.5), &ty, p.sub, all - wants);
                if let Some(words) = words {
                    let room = (all - lw).max(0.0);
                    let tw = ui.measure(&words, &ty).min(room);
                    ui.label_ellipsis(r.right() - WELL_X * z - tw, r.y + (r.h - ty.line) * 0.5, tw + 1.0, &words, &ty, p.text);
                }
            }
        } else {
            widget(ui, app, n, wd, r, z, p, hot, detail);
        }
        if detail && k > 0 && strips[k - 1].1 && strips[k].0 {
            seam(ui, r);
        }
    }
    if detail {
        for run in option_runs(n, &gm, &strips) {
            let (rx, ry) = sc((run.x, run.y));
            ui.block(rect(rx, ry, run.w * z, run.h * z), ROW_R * z, Color::TRANSPARENT);
        }
    }
    for (i, sd) in d.inputs.iter().enumerate() {
        // (a widget's input: wired, or a wire let go over its widget would go into it)
        let shown = !n.idle_socket(i) || (f.loose.is_some_and(Loose::carries) && f.snapped == Some((n.id, i)));
        if sd.widget.is_some() && !gm.inputs[i].0.is_nan() && shown {
            input_socket(ui, i);
        }
    }
    // the pictures
    if let Some(pr) = gm.preview {
        let (px, py) = sc((pr.x, pr.y));
        let area = rect(px, py, pr.w * z, pr.h * z);
        pictures(ui, app, n, area, z, p, detail);
    }
    if selected || matches!(hit, Hit::Resize(id, _) if id == n.id) {
        grip(ui, s, z, p);
    }
    faint.end(ui, s, z, n.bypassed && detail, p);
    if !bypassed {
        failure(ui, n, s, z, p, detail);
    }
}

/// How much of a bypassed node's words, options and slots is left.
const FAINT: f32 = 0.35;

/// The colours of a bypassed node's tile: half gone into the ground. (Opaque: what is under it does not show through.)
fn pale(p: &Palette) -> Palette {
    Palette { tile: p.ground.mix(p.tile, 0.5), ..*p }
}

/// What is drawn on a bypassed node, made faint once it is all there.
struct Faint(Option<usize>);

impl Faint {
    fn begin(ui: &mut Ui<'_>, on: bool) -> Faint {
        Faint(on.then(|| ui.paint_mark()))
    }

    /// (`told`: it is bypassed itself, and says so in its title; one in a bypassed pack is only faint)
    fn end(self, ui: &mut Ui<'_>, s: Rect, z: f32, told: bool, p: &Palette) {
        let Some(mark) = self.0 else { return };
        ui.fade_since(mark, FAINT);
        if told {
            let ty = scaled(CAPTION, z);
            ui.label_right(s.right() - TITLE_X * z, s.y + (TITLE_H * z - ty.line) * 0.5, &tx("已忽略"), &ty, p.sub);
        }
    }
}

/// Where a widget's words start, from its ends (canvas): where they line up with the node's other words.
const WELL_X: f32 = TITLE_X - PAD;
/// The corner radius of a text box, a button, a picture (canvas); of an option, a little.
const WELL_R: f32 = 7.0;
const ROW_R: f32 = 3.0;

/// A node's title row: its name over its options' names, how it is doing (words and their colour) over their values.
fn title(ui: &mut Ui<'_>, s: Rect, z: f32, name: &str, tag: Option<(String, Color)>, p: &Palette) {
    let head = TITLE_H * z;
    let (ty, fty) = (scaled(BODY_SMALL_STRONG, z), scaled(CAPTION, z));
    let tag_w = tag.as_ref().map_or(0.0, |(t, _)| ui.measure(t, &fty) + 12.0 * z);
    ui.label_ellipsis(s.x + TITLE_X * z, s.y + (head - ty.line) * 0.5, s.w - TITLE_X * 2.0 * z - tag_w, name, &ty, p.text);
    if let Some((tag, color)) = tag {
        ui.label_right(s.right() - TITLE_X * z, s.y + (head - fty.line) * 0.5, &tag, &fty, color);
    }
}

fn tag_color(state: &State, p: &Palette) -> Color {
    match state {
        State::Running => p.eye,
        State::Failed(_) => p.red,
        _ => p.sub,
    }
}

/// How far a run is, along the top of its node: a bar that keeps to the node's corners, its end cut at 45° as the
/// mark's.
fn progress(ui: &mut Ui<'_>, s: Rect, z: f32, frac: f32, p: &Palette) {
    let h = 4.0 * z;
    let rows = (h * 2.0).ceil().max(1.0);
    let step = h / rows;
    for k in 0..rows as usize {
        let at = k as f32 * step;
        ui.with_clip(rect(s.x, s.y + at, (s.w * frac - if frac < 1.0 { at } else { 0.0 }).max(0.0), step), |ui| ui.fill(s, NODE_R * z, p.eye));
    }
}

/// The corner to resize by (any edge or corner does).
fn grip(ui: &mut Ui<'_>, s: Rect, z: f32, p: &Palette) {
    let (cx, cy) = (s.right() - 3.5 * z, s.bottom() - 3.5 * z);
    for k in [4.0, 8.0] {
        ui.line(cx - k * z, cy, cx, cy - k * z, 1.2, p.dim);
    }
}

/// Whether a widget's top and its bottom go on from the options over and under it (a button, a text box stand by
/// themselves).
fn strip_ends(n: &Node, w: &W) -> (bool, bool) {
    match w {
        _ if n.widget_wired(w.key()) || w.key() == graph::REST => (true, true),
        W::Text { multiline: true, .. } | W::Button { .. } => (false, false),
        W::Loras { .. } => (!n.loras().is_empty(), false),
        _ => (true, true),
    }
}

/// The runs of options that go on from each other (canvas), which have one line around them all. (What stands by itself,
/// a button or a text box, has its own.)
fn option_runs(n: &Node, gm: &graph::Geom, strips: &[(bool, bool)]) -> Vec<Rect> {
    let d = def(n.op);
    let mut runs: Vec<Rect> = Vec::new();
    for (k, (i, r)) in gm.widgets.iter().enumerate() {
        let own = match &d.widgets[*i] {
            // (its rows, without the button under them)
            W::Loras { .. } => {
                let rows = lora_row_rects(*r, n.loras().len());
                match rows.len() {
                    0 | 1 => continue,
                    count => rect(r.x, r.y, r.w, rows[count - 2].bottom() - r.y),
                }
            }
            _ if strips[k] == (false, false) => continue,
            _ => *r,
        };
        match runs.last_mut() {
            Some(run) if k > 0 && strips[k - 1].1 && strips[k].0 => run.h = own.bottom() - run.y,
            _ => runs.push(own),
        }
    }
    runs
}

/// An option: a block cut out of a node, its corners a little round. (The pointer on it does not change its shade.)
fn well(ui: &mut Ui<'_>, r: Rect, z: f32, p: &Palette) {
    ui.fill(r, ROW_R * z, p.well);
}

/// The line between an option and the one over it (at the top of `r`), faded out towards its ends: where they end
/// the node shows between the two, by their round corners.
fn seam(ui: &mut Ui<'_>, r: Rect) {
    fade_across(ui, rect(r.x, r.y, r.w, 1.0), theme().divider);
}

/// A button standing out of a node, its words in the middle. (A little less high than its row: apart from what is over it.)
fn node_button(ui: &mut Ui<'_>, r: Rect, z: f32, words: &str, hot: bool, detail: bool, p: &Palette) {
    let r = rect(r.x, r.y + 2.0 * z, r.w, r.h - 2.0 * z);
    ui.block(r, WELL_R * z, if hot { p.raise.over(p.press) } else { p.raise });
    if detail {
        let ty = scaled(CAPTION, z);
        let tw = ui.measure(words, &ty).min(r.w - 12.0 * z);
        ui.label_ellipsis(r.x + (r.w - tw) * 0.5, r.y + (r.h - ty.line) * 0.5, tw + 1.0, words, &ty, p.text);
    }
}

/// The arrows at the ends of a value that steps, while the pointer is on it.
fn arrows(ui: &mut Ui<'_>, r: Rect, z: f32, p: &Palette) {
    let y = r.y + r.h * 0.5;
    // (in the room before the words start: as near the ends as they go)
    ui.named_icon("ChevronLeft", r.x + 4.0 * z, y, 10.0 * z, p.sub, 0.0);
    ui.named_icon("ChevronRight", r.right() - 4.0 * z, y, 10.0 * z, p.sub, 0.0);
}

/// A failure under a node, as ComfyUI marks it (`s`: the node on screen), or why it is one that cannot run at all.
fn failure(ui: &mut Ui<'_>, n: &Node, s: Rect, z: f32, p: &Palette, detail: bool) {
    let why = if let State::Failed(e) = &n.state { Some(e.as_str()) } else { def(n.op).lost };
    if let Some(e) = why
        && detail
    {
        failed(ui, e, rect(s.x, s.bottom() + 8.0 * z, s.w.max(180.0 * z) * 1.6, 0.0), z, p);
    }
}

/// What went wrong, at `at`, no wider than it.
fn failed(ui: &mut Ui<'_>, e: &str, at: Rect, z: f32, p: &Palette) {
    let ty = scaled(CAPTION, z);
    let e = tx(e);
    let tw = ui.measure(&e, &ty).min(at.w);
    let r = rect(at.x, at.y, tw + 20.0 * z, ty.line + 8.0 * z);
    ui.block(r, WELL_R * z, p.red);
    // (its words dark on the dark theme's light red)
    ui.label_ellipsis(r.x + WELL_X * z, r.y + 4.0 * z, tw + 1.0, &e, &ty, if theme().dark { p.on_solid } else { Color::WHITE });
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
pub fn wrap_rows<'a>(ui: &mut Ui<'_>, text: &'a str, ty: &TypeStyle, max_w: f32, max_rows: usize) -> (Vec<&'a str>, bool) {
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

/// A node's picture area: a loader's file (and the cell that adds one), or what comes into a Preview or a Save: pictures,
/// videos, files, text.
#[allow(clippy::too_many_arguments)]
fn pictures(ui: &mut Ui<'_>, app: &App, n: &Node, area: Rect, z: f32, p: &Palette, detail: bool) {
    let fty = scaled(FINE, z);
    let cty = scaled(CAPTION, z);
    // what it is for is being made: the picture as far as it is
    if let Some(pv) = on_its_way(app, n) {
        let pr = fitted(pv, rect(area.x, area.y, area.w, area.h - 16.0 * z));
        pics::draw(ui, pv, pr, WELL_R * z, 1.0, Spot::Node);
        return;
    }
    let canvas = |k: usize| graph::cells(graph::cell_count(n), area).get(k).copied();
    match def(n.op).ability() {
        Some(Do::LoadImage) => {
            let Some((l, pic)) = n.images.first().and_then(|l| l.input.pic.map(|pic| (l, pic))) else {
                ui.block(area, WELL_R * z, p.well);
                if detail && n.input_file().is_empty() {
                    ui.named_icon("Upload", area.x + area.w * 0.5, area.y + area.h * 0.5, 20.0 * z, p.sub, 0.0);
                }
                return;
            };
            let c = rect(area.x, area.y, area.w, area.h - 16.0 * z);
            let pr = fitted(pic, c);
            pics::draw(ui, pic, pr, WELL_R * z, 1.0, Spot::Node);
            if let Some(m) = graph::mask_of(app, n, 0).filter(|m| m.painted()) {
                ui.mask_image(m.tex, pr, WELL_R * z, crate::imgops::MASK_ALPHA, 0.75 * z);
            }
            if detail {
                let words = format!("{} × {}", l.input.natural.0, l.input.natural.1);
                let tw = ui.measure(&words, &fty);
                ui.label(area.x + (area.w - tw) * 0.5, area.bottom() - fty.line - 1.0 * z, &words, &fty, p.sub);
            }
        }
        Some(Do::LoadVideo | Do::LoadAudio | Do::LoadMesh | Do::Load3d | Do::LoadFile) => {
            let file = n.input_file();
            if file.is_empty() {
                ui.block(area, WELL_R * z, p.well);
                if detail {
                    ui.named_icon("Upload", area.x + area.w * 0.5, area.y + area.h * 0.5, 20.0 * z, p.sub, 0.0);
                }
                return;
            }
            file_face(ui, app, &graph::input_path(app, &file), op_icon(n.op), area, true, z, p, detail);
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
                            ui.label_ellipsis(x, yy, max_w, &format!("{row}…"), &cty, p.text);
                        } else {
                            ui.label(x, yy, row, &cty, p.text);
                        }
                        yy += cty.line;
                    }
                }
                return;
            }
            let single = shown.len() == 1;
            for (k, j) in shown.iter().enumerate() {
                let Some(c) = canvas(k) else { continue };
                if let (Some(ty), Some(file)) = (j.kind.or(j.video.then_some(Ty::Video)), &j.file) {
                    file_face(ui, app, file, graph::n_api::ty_icon(ty), c, single, z, p, detail);
                    continue;
                }
                let c = if single { rect(c.x, c.y, c.w, c.h - 16.0 * z) } else { c };
                match j.image {
                    Some(pic) => {
                        let pr = fitted(pic, c);
                        pics::draw(ui, pic, pr, if single { WELL_R } else { 4.0 } * z, 1.0, Spot::Node);
                        if single && detail {
                            let natural = j.natural.unwrap_or((pic.w, pic.h));
                            let words = format!("{} × {}", natural.0, natural.1);
                            let tw = ui.measure(&words, &fty);
                            ui.label(area.x + (area.w - tw) * 0.5, area.bottom() - fty.line - 1.0 * z, &words, &fty, p.sub);
                        }
                    }
                    None => {}
                }
            }
        }
    }
}

/// The step preview of a node that is at work on what comes into this one (what it makes shows here, not there).
fn on_its_way(app: &App, n: &Node) -> Option<pics::Pic> {
    let from = (0..def(n.op).inputs.len()).filter_map(|p| app.graph.fed_by(n.id, p));
    from.filter_map(|(f, _)| app.jobs.get(&app.graph.node(f)?.job?)?.preview).next()
}

/// A file that is no picture over `c`: what it looks like, and (`words`) what there is of it under it; what cannot be
/// drawn: its icon and its name.
#[allow(clippy::too_many_arguments)]
fn file_face(ui: &mut Ui<'_>, app: &App, file: &std::path::Path, icon: &'static str, c: Rect, words: bool, z: f32, p: &Palette, detail: bool) {
    use super::assets::{Look, played};
    let fty = scaled(FINE, z);
    let look = super::assets::look(app, file);
    let (facts, drawn) = match &look {
        Look::Ready(_, f, _) | Look::Page(_, f) => (f.clone(), true),
        Look::None(f) => (f.clone(), false),
        Look::Loading => ("".into(), true),
    };
    let under = if words && drawn { 16.0 * z } else { 0.0 };
    let well = rect(c.x, c.y, c.w, c.h - under);
    ui.block(well, WELL_R * z, p.well);
    let line = |ui: &mut Ui<'_>, y: f32, s: &str| {
        let tw = ui.measure(s, &fty).min(c.w - 8.0 * z);
        ui.label_ellipsis(c.x + (c.w - tw) * 0.5, y, tw + 1.0, s, &fty, p.sub);
    };
    match look {
        Look::Loading => {}
        Look::Ready(pic, _, sheet) => {
            // (a sheet has corners as a picture has them; what stands free has none)
            pics::draw(ui, pic, fitted(pic, well), if sheet { WELL_R * z } else { 0.0 }, 1.0, Spot::Node);
            if crate::outputs::played(file) == Some(Ty::Video) {
                played(ui, well.x + well.w * 0.5, well.y + well.h * 0.5, z);
            }
        }
        Look::Page(page, _) if detail && well.w >= 110.0 * z => super::pages::paint(ui, &page, well, z, p.text, p.sub),
        // (in a tile too narrow for its lines a text is its name)
        Look::Page(..) | Look::None(_) => {
            let mid = c.y + c.h * 0.5;
            ui.named_icon(icon, c.x + c.w * 0.5, mid - 8.0 * z, 20.0 * z, p.text, 0.0);
            if detail {
                line(ui, mid + 8.0 * z, &file.file_name().map(|f| f.to_string_lossy().into_owned()).unwrap_or_default());
                if words {
                    line(ui, mid + 8.0 * z + fty.line, &facts);
                }
            }
        }
    }
    if words && drawn && detail {
        line(ui, c.bottom() - fty.line - 1.0 * z, &tx(&facts));
    }
}

#[allow(clippy::too_many_arguments)]
fn widget(ui: &mut Ui<'_>, app: &App, n: &Node, w: &W, r: Rect, z: f32, p: &Palette, hot: bool, detail: bool) {
    let v = n.params.get(w.key());
    match w {
        W::Text { multiline: true, .. } => {
            let r = text_rect(r, z);
            ui.block(r, WELL_R * z, p.well);
            // (the words are a field laid over this, except zoomed out or covered)
            if detail && over_text(app, n, w.key(), z) && graph::n_custom::written_label(w) {
                ui.label_ellipsis(r.x + WELL_X * z, r.y + TEXT_PAD_Y * z, r.w - WELL_X * 2.0 * z, w.label(), &scaled(CAPTION, z), p.sub);
            }
            if detail && !over_text(app, n, w.key(), z) {
                let ty = scaled(CAPTION, z);
                let words = v.map(crate::form::num_text).unwrap_or_default();
                let written = graph::n_custom::written_label(w);
                if written {
                    ui.label_ellipsis(r.x + WELL_X * z, r.y + TEXT_PAD_Y * z, r.w - WELL_X * 2.0 * z, w.label(), &ty, p.sub);
                }
                let r = rect(r.x, r.y + text_top(w) * z, r.w, r.h);
                let ph = if written { String::new() } else { placeholder(n, w) };
                let (words, color) = if words.trim().is_empty() { (&*ph, p.dim) } else { (words.lines().next().unwrap_or(""), p.text) };
                ui.label_ellipsis(r.x + WELL_X * z, r.y + TEXT_PAD_Y * z, r.w - WELL_X * 2.0 * z, words, &ty, color);
            }
        }
        // (a row of the options, with the way it goes)
        W::Button { key: graph::REST, label } => {
            well(ui, r, z, p);
            if detail {
                let ty = scaled(CAPTION, z);
                let words = tx(label);
                name_beside(ui, &words, (r.x + WELL_X * z, r.y + (r.h - ty.line) * 0.5), &ty, if hot { p.text } else { p.sub }, r.w - 40.0 * z);
                ui.named_icon(if n.rest_open() { "ChevronUp" } else { "ChevronDown" }, r.right() - WELL_X * z - 5.0 * z, r.y + r.h * 0.5, 11.0 * z, if hot { p.text } else { p.sub }, 0.0);
            }
        }
        // (words that lead to a page: as every other option's, underlined)
        W::Button { .. } if def(n.op).more(w.key()).is_some_and(|m| m.opens == Some(graph::Opens::Link)) => {
            if detail {
                let ty = scaled(CAPTION, z);
                let words = graph::button_label(n, w);
                let (x, y) = (r.x + WELL_X * z, r.y + (r.h - ty.line) * 0.5);
                let c = if hot { p.text } else { p.sub };
                let wide = name_beside(ui, &words, (x, y), &ty, c, r.w - 40.0 * z);
                ui.fill(rect(x, y + ty.line - 1.5 * z, wide, 1.0), 0.0, c.fade(0.5));
                ui.named_icon("ExternalLink", x + wide + 10.0 * z, r.y + r.h * 0.5, 10.0 * z, c, 0.0);
            }
        }
        // (where what is typed here goes)
        W::Button { label, .. } if def(n.op).more(w.key()).is_some_and(|m| m.opens == Some(graph::Opens::Site)) => {
            if detail {
                let ty = scaled(CAPTION, z);
                ui.named_icon("Globe", r.x + WELL_X * z + 5.0 * z, r.y + r.h * 0.5, 11.0 * z, p.sub, 0.0);
                ui.label_ellipsis(r.x + (WELL_X + 16.0) * z, r.y + (r.h - ty.line) * 0.5, r.w - (WELL_X * 2.0 + 16.0) * z, label, &ty, p.sub);
            }
        }
        W::Button { .. } => node_button(ui, r, z, &tx(&graph::button_label(n, w)), hot, detail, p),
        _ => {
            let typing_here = app.graph.typing == Some((n.id, w.key(), 0));
            well(ui, r, z, p);
            if !detail {
                return;
            }
            // (a seed's dice: random after every run when lit, as ComfyUI's control_after_generate)
            let r = if graph::has_dice(w) {
                let at = r.right() - graph::DICE_W * z;
                paint_svg(ui, "Dices", at + (graph::DICE_W - 4.0) * 0.5 * z, r.y + r.h * 0.5, 14.0 * z, if n.seed_random() { p.text } else { p.dim });
                rect(r.x, r.y, (at - r.x).max(10.0), r.h)
            } else {
                r
            };
            let ty = scaled(CAPTION, z);
            let ay = r.y + r.h * 0.5;
            if hot && !typing_here && matches!(w, W::Int { .. } | W::Float { .. } | W::Combo { .. }) {
                arrows(ui, r, z, p);
            }
            let inset = WELL_X * z;
            let (label, at) = (label_of(n, w), (r.x + inset, r.y + (r.h - ty.line) * 0.5));
            match w {
                W::Toggle { .. } => {
                    name_beside(ui, &label, at, &ty, p.sub, r.w - inset - 42.0 * z);
                    let on = v.and_then(Value::as_bool).unwrap_or(false);
                    let tr = rect(r.right() - 34.0 * z, ay - 7.0 * z, 25.0 * z, 14.0 * z);
                    let far = ui.glide(hash_key(("korat-node-switch", n.id, w.key())), on as u8 as f32, motion::FAST);
                    ui.fill(tr, 7.0 * z, p.track.mix(p.solid, far));
                    let kx = tr.x + 7.0 * z + (tr.w - 14.0 * z) * far;
                    ui.fill(rect(kx - 5.0 * z, ay - 5.0 * z, 10.0 * z, 10.0 * z), 5.0 * z, p.tile.mix(p.on_solid, far));
                }
                _ => {
                    let value = graph::combo_text(app, n, w);
                    // (a key that cannot be asked with: in red)
                    let trouble = matches!(w, W::Combo { src: Src::Keys, .. }) && graph::n_api::trouble(app, n).is_some();
                    // (a combo's choice in the interface's language; typed values, and the names of keys, as they are)
                    let value = if matches!(w, W::Combo { .. }) && !matches!(w, W::Combo { src: Src::Keys, .. }) { tx(&value).to_string() } else { value };
                    let rest = at_rest(n, w);
                    let value = rest.clone().unwrap_or(value);
                    // (dim: a combo left empty or to the model, what a 0 or nothing means)
                    let unset = rest.is_some() || (matches!(w, W::Combo { .. }) && v.and_then(Value::as_str).is_none_or(|v| v.is_empty() || v == "自动"));
                    // (an MCP tool's ID, a gateway's name: what MCP calls it, dim after it, where that is not what was typed)
                    let mcp = match (def(n.op).does(), w.key()) {
                        _ if typing_here => None,
                        (Does::Service(Service::Tool), "name") => crate::services::shown_name(app, n),
                        (Does::Service(Service::Gateway), "name") => crate::services::shown_server(app, n),
                        _ => None,
                    };
                    // (a compressed model: it says so, whatever there is room for of its name)
                    let packed = matches!(w, W::Combo { .. }) && v.and_then(Value::as_str).is_some_and(|v| graph::compressed(app, n, w.key(), v));
                    // (a colour: its swatch at the end)
                    let swatch = if matches!(w, W::Color { .. }) { 20.0 * z } else { 0.0 };
                    if swatch > 0.0 {
                        let s = 13.0 * z;
                        let written = v.map(crate::form::num_text).unwrap_or_default();
                        // (nothing written is black, but where its label says what it is)
                        super::colour::swatch(ui, rect(r.right() - inset - s, ay - s * 0.5, s, s), 3.0 * z, if written.trim().is_empty() && rest.is_none() { "#000000" } else { &written });
                    }
                    let r = rect(r.x, r.y, r.w - swatch, r.h);
                    let after = mcp.as_ref().map(|m| if value.trim().is_empty() { m.clone() } else { format!("  → {m}") }).unwrap_or_else(|| if packed { crate::compress::mark() } else { String::new() });
                    // (too narrow for both: the name gives way to a number, and leaves half to words)
                    let all = (r.w - inset * 2.0 - 10.0 * z).max(0.0);
                    let wants = ui.measure(&value, &ty) + if after.is_empty() { 0.0 } else { ui.measure(&after, &ty) };
                    let share = if matches!(w, W::Int { .. } | W::Float { .. }) { 0.75 } else { 0.5 };
                    let label_w = name_beside(ui, &label, at, &ty, p.sub, all - wants.min(all * share));
                    let room = all - label_w;
                    let aw = if after.is_empty() { 0.0 } else { ui.measure(&after, &ty).min(room.max(0.0)) };
                    let vw = ui.measure(&value, &ty).min((room - aw).max(0.0));
                    let vx = r.right() - inset - aw - vw;
                    if aw > 0.0 {
                        ui.label_ellipsis(r.right() - inset - aw, r.y + (r.h - ty.line) * 0.5, aw + 1.0, &after, &ty, p.dim);
                    }
                    // (where its words are, for the field typed into it: the caret goes where the click was)
                    if (hot || typing_here) && matches!(w, W::Int { .. } | W::Float { .. } | W::Text { .. }) {
                        let stops = value.char_indices().map(|(b, _)| b).chain([value.len()]).map(|b| (b, vx + ui.measure(&value[..b], &ty))).collect();
                        DRAWN.with(|d| d.borrow_mut().push(Drawn { id: n.id, key: w.key(), label_end: (label_w + inset) / z, text: value.clone(), stops }));
                    }
                    // (nothing written: the form it is written in)
                    let form = def(n.op).more(w.key()).map_or("", |m| m.form);
                    if !form.is_empty() && !typing_here && value.is_empty() {
                        let hw = ui.measure(form, &ty).min(room.max(0.0));
                        ui.label_ellipsis(r.right() - inset - hw, r.y + (r.h - ty.line) * 0.5, hw + 1.0, form, &ty, p.dim);
                    } else if !typing_here {
                        ui.label_ellipsis(
                            vx,
                            r.y + (r.h - ty.line) * 0.5,
                            vw + 1.0,
                            &value,
                            &ty,
                            if trouble {
                                p.red
                            } else if unset {
                                p.dim
                            } else {
                                p.text
                            },
                        );
                    }
                }
            }
        }
    }
}

/// Paints a name at `at`, in `room` at most (cut at its end, where it is longer), and answers how wide it came out.
fn name_beside(ui: &mut Ui<'_>, name: &str, (x, y): (f32, f32), ty: &TypeStyle, c: Color, room: f32) -> f32 {
    let wide = ui.measure(name, ty);
    if wide <= room {
        return ui.label(x, y, name, ty, c);
    }
    let room = room.max(0.0);
    ui.label_ellipsis(x, y, room, name, ty, c);
    room
}

/// The room between a text box's words and its top (canvas).
const TEXT_PAD_Y: f32 = 6.0;

/// What a text box has over its words: its name, where that is the user's (the others' stands in them while they are
/// empty).
fn text_top(w: &W) -> f32 {
    if graph::n_custom::written_label(w) { graph::TEXT_NAME_H } else { 0.0 }
}

/// An option's name, in the interface's language where it is not the user's own.
fn label_of(n: &Node, w: &W) -> std::sync::Arc<str> {
    if graph::n_custom::written_label(w) { w.label().into() } else { graph::name_and_rest(&crate::i18n::heading(graph::label_of(n, w))).0.into() }
}

/// What a text box shows while it is empty.
fn placeholder(n: &Node, w: &W) -> String {
    let negative = def(n.op).widgets.iter().any(|w| w.key() == "negative" && n.shows_widget("negative"));
    graph::name_and_rest(&crate::i18n::heading(w.placeholder(negative))).0.into_owned()
}

/// What an option says in place of a 0, or of nothing.
fn at_rest(n: &Node, w: &W) -> Option<String> {
    let v = n.params.get(w.key());
    let none = match w {
        W::Int { .. } | W::Float { .. } => v.and_then(Value::as_f64) == Some(0.0),
        W::Text { .. } | W::Color { .. } => v.map(crate::form::num_text).unwrap_or_default().trim().is_empty(),
        _ => false,
    };
    if !none || graph::n_custom::written_label(w) {
        return None;
    }
    graph::name_and_rest(&tx(w.label())).1.map(crate::i18n::heading)
}

/// The same of a slot.
fn slot_words(g: &Graph, n: &Node, i: usize, out: bool, sd: &graph::SlotDef) -> String {
    if let Some(own) = graph::slot_label(g, n, i, out) {
        return own;
    }
    if graph::shapes::as_written(n.op, sd) {
        return sd.name.to_owned();
    }
    // (one that goes by its kind alone is called what is there: a video where a picture is as good)
    let there = || if out { g.out_ty((n.id, i)) } else { Some(g.shown_in((n.id, i))) }.filter(|t| *t != sd.ty && !matches!(t, Ty::Any | Ty::Mask));
    let kind = if sd.ty != Ty::Mask && sd.name == sd.ty.name() { there() } else { None };
    crate::i18n::slot(kind.map_or_else(|| graph::name_of(n, sd), Ty::name))
}

/// A text box in its row: a little apart from what is over and under it.
fn text_rect(r: Rect, z: f32) -> Rect {
    rect(r.x, r.y + 2.0 * z, r.w, r.h - 4.0 * z)
}

/// The LoRA rows of a generation node: name and strength (◀ ▶ while the pointer is on it), options side by side, × while
/// the pointer is on the row; then the button that adds one.
#[allow(clippy::too_many_arguments)]
fn loras(ui: &mut Ui<'_>, n: &Node, wi: usize, r: Rect, z: f32, p: &Palette, hit: Hit, detail: bool) {
    let rows = n.loras();
    let ty = scaled(CAPTION, z);
    // (rows laid out in canvas units, then drawn scaled: the widget's rectangle is already on screen)
    let rects = lora_row_rects(rect(0.0, 0.0, r.w / z, r.h / z), rows.len());
    let on_screen = |q: Rect| rect(r.x + q.x * z, r.y + q.y * z, q.w * z, q.h * z);
    for (k, rr) in rects.iter().enumerate() {
        let row = on_screen(*rr);
        let hot = |part: LoraPart| hit == Hit::Lora(n.id, wi, k, part);
        if k == rows.len() {
            node_button(ui, row, z, "+ LoRA", hot(LoraPart::Add), detail, p);
            continue;
        }
        let (name, strength, remove) = lora_parts(*rr);
        let (name, strength, remove) = (on_screen(name), on_screen(strength), on_screen(remove));
        let on_row = matches!(hit, Hit::Lora(id, w, at, _) if (id, w, at) == (n.id, wi, k));
        let on_strength = hot(LoraPart::Strength) || hot(LoraPart::Dec) || hot(LoraPart::Inc);
        well(ui, name, z, p);
        well(ui, strength, z, p);
        if !detail {
            continue;
        }
        if k > 0 {
            seam(ui, row);
        }
        fade_down(ui, rect(strength.x, strength.y, 1.0, strength.h), theme().divider);
        let (file, s) = &rows[k];
        let label = if file.is_empty() { "—".to_owned() } else { graph::file_label(file).trim_end_matches(".safetensors").to_owned() };
        let end = if on_row { remove.x } else { name.right() - WELL_X * z };
        ui.label_ellipsis(name.x + WELL_X * z, name.y + (name.h - ty.line) * 0.5, end - name.x - WELL_X * z, &label, &ty, if file.is_empty() { p.dim } else { p.text });
        if on_strength {
            arrows(ui, strength, z, p);
        }
        let sv = format!("{s:.2}");
        let sw = ui.measure(&sv, &ty);
        ui.label(strength.x + (strength.w - sw) * 0.5, strength.y + (strength.h - ty.line) * 0.5, &sv, &ty, p.text);
        if on_row {
            ui.named_icon("X", remove.x + remove.w * 0.5, remove.y + remove.h * 0.5, 11.0 * z, if hot(LoraPart::Remove) { p.red } else { p.sub }, 0.0);
        }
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
    let p = palette();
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
            let r = text_rect(*r, 1.0);
            let (x, y) = (g.pan.0 + r.x * z, g.pan.1 + r.y * z);
            let (w, h) = (r.w * z, r.h * z);
            if x > vw || y > vh || x + w < 0.0 || y + h < 0.0 || !over_text(app, n, key, z) {
                continue;
            }
            let id = n.id;
            let value = n.text(key);
            let (px, py) = (WELL_X * z, TEXT_PAD_Y * z);
            let top = text_top(wd) * z;
            let f = field::<App>(("korat-gw", id, key), value)
                .multiline(h - py * 2.0 - top, h - py * 2.0 - top)
                .ph(if top > 0.0 { String::new() } else { placeholder(n, wd) })
                .submit_on_enter(false)
                .bare()
                .ty(scaled(CAPTION, z))
                .color(p.text)
                .on_change(move |app, v| graph::set_param(app, id, key, json!(v)))
                .on_blur(|app, _| {
                    graph::shapes::typed_out(&mut app.graph);
                    graph::save(app);
                })
                .build();
            out.push(div().key(("korat-gw-box", id, key)).absolute().left(x + px).top(y + py + top).w(w - px * 2.0).h(h - py * 2.0 - top).clip().child(f));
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

/// Where the name of the option under the pointer ends and its value starts, in canvas units from its left.
#[cfg(test)]
pub fn name_and_value(id: u64, key: &str, left: f32) -> Option<(f32, f32)> {
    DRAWN.with(|d| d.borrow().iter().find(|d| d.id == id && d.key == key).and_then(|d| Some((d.label_end, d.stops.first()?.1 - left))))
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
    let Some(wd) = graph::own::widget_of(n, key) else {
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
    let Some(wd) = graph::own::widget_of(n, key) else { return };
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
    let wd = app.graph.node(id).and_then(|n| graph::own::widget_of(n, key));
    let bad = match wd {
        Some(W::Loras { .. }) => s.trim().parse::<f64>().is_err().then(|| "LoRA 强度必须是数字".to_owned()),
        Some(wd @ (W::Int { .. } | W::Float { .. })) => (!s.trim().is_empty() && typed(&wd, s).is_none()).then(|| format!("「{}」必须是数字", wd.label())),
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
    let p = palette();
    let value = typing_text(g, id, key, lrow);
    let (r, end) = if key.is_empty() {
        let ir = g.item_rect(id)?;
        match g.group(id) {
            Some(_) => (rect(ir.x + 14.0, ir.y + 4.0, ir.w - 28.0, GROUP_TITLE_H - 8.0), false),
            None => (rect(ir.x + TITLE_X, ir.y + 4.0, ir.w - TITLE_X * 2.0, TITLE_H - 8.0), false),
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
            (rect(strength.x + WELL_X, strength.y, strength.w - WELL_X * 2.0, strength.h), true)
        } else {
            let vr = graph::value_rect(&wd, wr);
            let inset = WELL_X;
            let label_end = DRAWN.with(|dr| dr.borrow().iter().find(|x| x.id == id && x.key == key).map(|x| x.label_end)).unwrap_or(inset + 40.0);
            let left = vr.x + label_end + 6.0;
            (rect(left, vr.y, (vr.right() - inset + 1.0 / z - left).max(24.0), vr.h), true)
        }
    };
    let caret = g.typing_caret.unwrap_or(value.len()).min(value.len());
    let mut f = field::<App>(("korat-graph-typing", g.typing_seq), value).ty(scaled(CAPTION, z)).bare().color(p.text);
    f = if key.is_empty() { f.ty(scaled(BODY_SMALL_STRONG, z)).select_on_focus(true) } else { f.select_on_focus_range(caret, caret) };
    if end {
        f = f.align_end();
    }
    // (a gateway's name, a tool's ID: what MCP calls it, typed in letters, digits, `_` and `-` only)
    if key == "name" && matches!(g.node(id).map(|n| def(n.op).does()), Some(Does::Service(Service::Tool | Service::Gateway))) {
        f = f.only(graph::tool::id_char);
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
                Hit::Empty => Drag::Pan { start: app.graph.pan, keeps: shift },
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
                        let wd = app.graph.node(id).and_then(|n| graph::own::widget_of(n, key));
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
                if (at.0 - press.0).abs() < STILL && (at.1 - press.1).abs() < STILL && mods() & MOD_SHIFT == 0 && app.graph.sel.len() > 1 {
                    app.graph.select(id);
                }
                app.graph.moving.clear();
                graph::save(app);
            }
            Drag::Pan { keeps, .. } => {
                if !keeps {
                    app.graph.sel.clear();
                }
                graph::save(app);
            }
            Drag::Resize { .. } => graph::save(app),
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
    let wd = graph::own::on(n, &def(n.op).widgets[i]);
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
        (W::Combo { .. }, Part::Dec | Part::Inc) => {
            let list = choices(app, key, n);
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
                W::Color { .. } => {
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
        (Some((f, o)), _, Some((item, k))) => g.real_in(item, k).map(|(n, i)| graph::shapes::take(g, n, Some(i), (f, o)).unwrap_or_else(|| g.connect(f, o, n, i))),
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
            .filter(|n| !g.node(*n).is_some_and(|m| def(m.op).inputs.iter().any(|s| s.widget.is_some() && g.out_kinds(src).is_some_and(|k| k.go_into(s)))))
            .map(|n| Err(format!("「{}」没有{}输入", g.title_of(n).unwrap_or_default(), g.out_ty(src).map_or("", Ty::name)))),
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

/// Shows a file in the viewer, or in its program when it is not looked at here.
fn open_file(app: &mut App, path: std::path::PathBuf) {
    match crate::outputs::played(&path).or_else(|| crate::outputs::kind_of_file(&path)).filter(|t| crate::look::seen(*t, &path)) {
        Some(ty) => app.viewer = Some(ViewTarget::File(ty, path)),
        None => crate::jobs::open_path(&path),
    }
}

fn double_click(app: &mut App) {
    let Some(r) = rect_of(GRAPH_CANVAS) else {
        return;
    };
    let (x, y) = app.graph.press;
    let (gx, gy) = app.graph.to_canvas((r.x, r.y), x, y);
    let hit = app.graph.hit(gx, gy, tol(app.graph.zoom));
    // (nothing there to open: the second press drags the view as the first did)
    if hit == Hit::Empty {
        return;
    }
    app.graph.drag = Drag::None;
    app.graph.moving.clear();
    match hit {
        Hit::Title(IO_IN | IO_OUT) => {}
        Hit::Title(id) | Hit::Group(id) => open_typing(app, id, "", 0, None),
        Hit::Node(id) if app.graph.pack(id).is_some() => graph::open_pack(app, id),
        Hit::Cell(id, k) => {
            let Some(n) = app.graph.node(id) else { return };
            match def(n.op).ability() {
                Some(Do::LoadImage) => graph::open_editor(app, id, EditorKind::Mask),
                Some(Do::LoadVideo) if !n.input_file().is_empty() => crate::jobs::open_path(&graph::input_path(app, &n.input_file())),
                Some(Do::LoadAudio | Do::LoadMesh | Do::Load3d | Do::LoadFile) if !n.input_file().is_empty() => open_file(app, graph::input_path(app, &n.input_file())),
                Some(Do::LoadVideo | Do::LoadAudio | Do::LoadMesh | Do::Load3d | Do::LoadFile) => {}
                _ => {
                    if let Some(&j) = n.shown.get(k) {
                        match app.jobs.get(&j) {
                            Some(job) if job.video => {
                                if let Some(f) = &job.file {
                                    crate::jobs::open_path(f);
                                }
                            }
                            Some(job) if super::gallery::seen(job) => app.viewer = Some(ViewTarget::Job(j)),
                            Some(crate::app::Job { kind: Some(_), file: Some(f), .. }) => crate::jobs::open_path(f),
                            _ => {}
                        }
                    }
                }
            }
        }
        Hit::Node(id) => {
            let opens = |what: Opens| app.graph.node(id).filter(|n| def(n.op).opens(what).is_some_and(|m| n.shows_widget(m.key)));
            if opens(Opens::Layout).or_else(|| opens(Opens::Regions)).is_some_and(|n| !n.layout.is_empty()) {
                graph::open_editor(app, id, EditorKind::Layout);
            } else if opens(Opens::Marks).is_some() {
                graph::open_editor(app, id, EditorKind::Marks);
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
            super::queue::run_all(app);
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
        // (⌘B: the selected nodes bypassed, or in use again if all of them are, as ComfyUI's)
        Key::Char('b') if press.cmd && !press.shift && some => {
            graph::toggle_bypass_sel(app);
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

/// Selects a node and brings it to the middle of the canvas, in the pack it is in.
pub fn show_node(app: &mut App, id: u64) {
    let Some(mut pack) = app.graph.node(id).map(|n| n.pack) else { return };
    if app.graph.view != pack {
        let mut way = Vec::new();
        while pack != 0 && !way.contains(&pack) {
            way.push(pack);
            pack = app.graph.pack(pack).map_or(0, |p| p.parent);
        }
        graph::leave_to(app, 0);
        way.into_iter().rev().for_each(|p| graph::open_pack(app, p));
    }
    app.graph.select(id);
    if let (Some(r), Some(q)) = (rect_of(GRAPH_CANVAS), app.graph.sel_rect()) {
        let g = &mut app.graph;
        g.pan = (r.w * 0.5 - (q.x + q.w * 0.5) * g.zoom, r.h * 0.5 - (q.y + q.h * 0.5) * g.zoom);
    }
    graph::save(app);
    repaint();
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

const ZOOM_BAR: &str = "korat-graph-zoom";

fn zoom_bar(app: &App) -> E {
    let steps = zoom_steps(
        app.graph.zoom,
        tool("korat-graph-zoom-out", "Minus", "缩小", 28.0, 13.0).on_click(|app: &mut App| zoom_step(app, -1)),
        tool("korat-graph-zoom-in", "Plus", "放大", 28.0, 13.0).on_click(|app: &mut App| zoom_step(app, 1)),
        tool("korat-graph-fit", "Maximize", "适应窗口（⌘0）", 28.0, 13.0).on_click(fit_view),
    );
    row().key(ZOOM_BAR).absolute().bottom(14.0).right(14.0).p(3.0).items_center().radius(9.0).bg(palette().tile).on_double_click(|_: &mut App| {}).child(steps).tip("滚轮缩放，拖动空白处平移，⌃ 拖动框选")
}

/// How large something is shown: a level down and up, and all of it.
pub(super) fn zoom_steps(zoom: f32, out: E, into: E, fit: E) -> E {
    let words = raw_text(format!("{:.0}%", zoom * 100.0)).ty(CAPTION).color(palette().text).w(44.0).text_center();
    row().items_center().shrink0().child(out).child(words).child(into).child(fit)
}

// ---------------------------------------------------------------- the right-click menu: a tree, as ComfyUI's

/// A row of the tree menu: it acts, or opens the rows under it beside it.
#[derive(Clone)]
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
    /// Made when it is open: there are a thousand nodes to add.
    sub: Option<Rc<dyn Fn() -> Vec<Item>>>,
}

impl Item {
    fn act(label: impl Into<String>, f: impl Fn(&mut App) + 'static) -> Item {
        Item { label: label.into(), icon: None, color: None, hint: None, tip: None, checked: false, danger: false, separated: false, act: Some(Rc::new(f)), sub: None }
    }

    fn sub(label: impl Into<String>, sub: impl Fn() -> Vec<Item> + 'static) -> Item {
        Item { act: None, sub: Some(Rc::new(sub)), ..Item::act(label, |_| {}) }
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
    let mut items = root;
    let mut at = (x, y);
    for level in 0..8 {
        out = out.child(tree_panel(level, &items, at, &open));
        let Some(sub) = open.get(level).and_then(|&i| items.get(i)).and_then(|i| i.sub.clone()) else { break };
        let (Some(r), Some(panel)) = (rect_of(("korat-tree-row", level, open[level])), rect_of(("korat-tree-panel", level))) else { break };
        let w = rect_of(("korat-tree-panel", level + 1)).map_or(200.0, |p| p.w);
        let right = panel.right() + 2.0;
        at = (if right + w > ww - 4.0 { (panel.x - 2.0 - w).max(4.0) } else { right }, r.y - 5.0);
        items = sub();
    }
    out
}

fn tree_panel(level: usize, items: &[Item], (x, y): (f32, f32), open: &[usize]) -> E {
    let t = theme();
    let mut panel = flyout_panel::<App>().key(("korat-tree-panel", level)).min_w(190.0).max_w(360.0).max_h(560.0).scroll_y().p(4.0).role(Role::Menu).on_press_capture(|_, _| {
        TREE_PRESS.with(|c| c.set(true));
        false
    });
    let icons = items.iter().any(|it| it.icon.is_some());
    for (i, it) in items.iter().enumerate() {
        if it.separated {
            panel = panel.child(div().h(1.0).my(4.0).mx(4.0).bg(t.divider));
        }
        let has_sub = it.sub.is_some();
        let lit = open.get(level) == Some(&i) && has_sub;
        let fg = if it.danger { t.critical } else { t.text_primary };
        let mut r = row().key(("korat-tree-row", level, i)).items_center().gap(8.0).h(28.0).px(8.0).radius(CONTROL_RADIUS).shrink0().hover_bg(t.subtle_hover).when(lit, |e| e.bg(t.subtle_hover)).role(Role::MenuItem).aria_label(it.label.clone());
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
            None if icons => r.child(div().w(14.0).shrink0()),
            None => r,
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

/// Add Node's tree: the categories, each its nodes (the API nodes by what they make, then by who made their model); a click adds one where
/// the menu was opened.
fn add_items(at: (f32, f32)) -> Vec<Item> {
    let has = move |cat: &'static str| graph::offered().any(|d| d.cat == cat);
    let in_category = move |cat: &'static str| {
        let of = move |m: Option<&'static str>| nodes_to_add(cat, m, at);
        let makers = graph::n_api::makers(cat);
        let mut items = if makers.is_empty() { of(None) } else { makers.into_iter().map(|m| Item::sub(m, move || of(Some(m)))).collect() };
        items.extend(graph::categories_in(cat).filter(|(c, _)| has(c)).map(|(c, name)| {
            let of = move |m: Option<&'static str>| nodes_to_add(c, m, at);
            Item::sub(crate::i18n::heading(name), move || graph::n_api::makers(c).into_iter().map(|m| Item::sub(m, move || of(Some(m)))).collect())
        }));
        items
    };
    graph::library::active().categories.iter().copied().filter(|c| graph::category_of(c).is_none() && (has(c) || graph::categories_in(c).any(|(c, _)| has(c)))).map(|cat| Item::sub(crate::i18n::heading(cat), move || in_category(cat))).collect()
}

/// The rows of a category's nodes (`maker`: of that maker's models, none for the nodes that are no model's).
fn nodes_to_add(cat: &'static str, maker: Option<&'static str>, (gx, gy): (f32, f32)) -> Vec<Item> {
    let t = theme();
    let row = |d: &'static graph::Def| {
        let op = d.op;
        let color = d.outputs.first().or(d.inputs.first()).map(|sd| ty_color(sd.ty)).unwrap_or(t.text_tertiary);
        Item::act(d.title, move |app: &mut App| {
            graph::add_node(app, op, Some((gx, gy)));
        })
        .icon(op_icon(op))
        .color(color)
        .tip(d.blurb)
    };
    graph::offered().filter(|d| d.cat == cat && graph::n_api::maker(d.op) == maker).map(row).collect()
}

/// The empty canvas's menu.
fn canvas_items(app: &App, m: Menu) -> Vec<Item> {
    let (x, y, gx, gy) = (m.x, m.y, m.gx, m.gy);
    let mut items = vec![
        Item::sub("添加节点", move || add_items((gx, gy))).icon("Plus"),
        Item::act("搜索节点", move |app: &mut App| app.graph.search = Some(Search { x, y, gx, gy, from: None, to: None })).icon("Search"),
        Item::act("添加分组", move |app: &mut App| graph::add_group(app, (gx, gy))).icon("Square"),
        Item::act("粘贴", move |app: &mut App| graph::paste(app, false, Some((gx, gy)))).icon("Clipboard").hint("⌘V").separated(),
        Item::act("全选", graph::select_all).icon("ListChecks").hint("⌘A"),
        Item::act("运行", super::queue::run_all)
        .icon("Play")
        .hint("⌘↵")
        .separated(),
        Item::act("适应窗口", fit_view).icon("Maximize").hint("⌘0"),
        Item::act("网格吸附", |app: &mut App| {
            app.saved.grid_snap = !app.saved.grid_snap;
            app.save();
        })
        .icon("Crosshair")
        .hint("⌘G")
        .checked(app.saved.grid_snap),
    ];
    if !graph::needs::missing(app).is_empty() {
        items.push(Item::act("缺少的插件和模型…", crate::store::look_again).icon("Download").separated());
    }
    // (a browser opens no folder of another machine)
    if !cfg!(target_family = "wasm") {
        items.push(Item::act("打开输出文件夹", |app: &mut App| crate::jobs::open_path(&app.outputs_dir())).icon("FolderOpen").separated());
    }
    items
}

fn menu(app: &App, m: Menu) -> E {
    let g = &app.graph;
    let mut items = match (m.io, m.node) {
        (Some((out, k)), _) => packs::io_items(out, k),
        (_, Some(id)) if g.sel.len() > 1 && g.is_sel(id) => packs::sel_items(app),
        (_, Some(id)) if g.node(id).is_some() => node_items(app, g.node(id).expect("checked"), m.cell),
        (_, Some(id)) if g.pack(id).is_some() => packs::pack_items(app, id),
        (_, Some(id)) if g.group(id).is_some() => packs::group_items(app, id),
        _ => canvas_items(app, m),
    };
    if g.view != 0 && m.node.is_none() && m.io.is_none() {
        let up = g.views.last().map_or(0, |v| v.0);
        items.insert(0, Item::act("退出子图", move |app: &mut App| graph::leave_to(app, up)).icon("CornerUpLeft").hint("Esc"));
    }
    tree_menu(items, m.x, m.y)
}

fn node_items(app: &App, n: &Node, cell: Option<usize>) -> Vec<Item> {
    let id = n.id;
    let busy = app.graph.run.is_some();
    let mut rows = Vec::new();
    if !app.graph.is_bypassed(id) {
        // (as ComfyUI's Run Branch: what ends in an output node; what another node makes shows nowhere by itself)
        if def(n.op).output_node {
            rows.push(Item::act("运行这条分支", move |app: &mut App| super::queue::run(app, &[id], None, 1)).icon("Play").hint(if busy { "排队" } else { "" }));
        }
        rows.push(Item::act("重新运行", move |app: &mut App| super::queue::run(app, &[id], Some(id), 1)).icon("RefreshCw"));
    }
    let does = def(n.op).ability();
    match does {
        Some(Do::LoadImage) => {
            rows.push(Item::act("上传…", move |app: &mut App| graph::upload(app, id)).icon("Upload").separated());
            if !n.images.is_empty() {
                rows.push(Item::act("编辑遮罩…", move |app: &mut App| graph::open_editor(app, id, EditorKind::Mask)).icon("PenLine").hint("双击图片"));
            }
            if graph::painted_on(app, n, 0).is_some() {
                rows.push(Item::act("清除遮罩", move |app: &mut App| graph::clear_mask(app, id)).icon("X"));
            }
        }
        Some(Do::LoadVideo | Do::LoadAudio | Do::LoadMesh | Do::Load3d | Do::LoadFile) => rows.push(Item::act("上传…", move |app: &mut App| graph::upload(app, id)).icon("Upload").separated()),
        _ => {}
    }
    // (what an editor's button on the node opens; where its button shows)
    let d = def(n.op);
    for m in d.more.iter().filter(|m| n.shows_widget(m.key)) {
        let icon = match m.opens {
            Some(Opens::Layout | Opens::Regions) => "PenLine",
            Some(Opens::Link) => "ExternalLink",
            Some(Opens::Path) => "Waypoints",
            Some(Opens::Marks) => "MousePointerClick",
            Some(Opens::Precision) => "Rocket",
            Some(Opens::Request) => "Code2",
            Some(Opens::Loras) => "SlidersHorizontal",
            _ => continue,
        };
        if let Some(w) = d.widget(m.key) {
            rows.push(Item::act(if m.opens == Some(Opens::Link) { graph::button_label(n, w) } else { graph::label_of(n, w).to_owned() }, move |app: &mut App| graph::press_button(app, id, m.key)).icon(icon).separated());
        }
    }
    let at = cell.unwrap_or(0);
    if !matches!(does, Some(Do::LoadImage | Do::LoadVideo | Do::LoadAudio | Do::LoadMesh | Do::Load3d | Do::LoadFile))
        && let Some(&j) = n.shown.get(at)
        && let Some(job) = app.jobs.get(&j)
    {
        let mut first = true;
        if super::gallery::seen(job) {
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
            rows.push(Item::act(crate::jobs::REVEAL.0, move |_: &mut App| crate::jobs::reveal_path(&shown)).icon(crate::jobs::REVEAL.1));
        }
    }
    let folded = n.collapsed;
    let bypass = selection::bypass_item(app, vec![id]);
    let first = bypass.is_none();
    rows.extend(bypass.map(Item::separated));
    let fold = Item::act(if folded { "展开" } else { "折叠" }, move |app: &mut App| graph::set_collapsed(app, &[id], !folded)).icon(if folded { "ChevronDown" } else { "ChevronRight" }).hint("⌥C");
    rows.push(if first { fold.separated() } else { fold });
    rows.push(Item::act("重命名", move |app: &mut App| open_typing(app, id, "", 0, None)).icon("Pencil"));
    rows.push(Item::act("复制", graph::copy).icon("Copy").hint("⌘C"));
    rows.push(Item::act("创建副本", graph::duplicate).icon("CopyPlus").hint("⌘D"));
    rows.push(Item::act("转换为子图", graph::pack_sel).icon("Package").hint("⌘⇧E"));
    rows.push(Item::act("创建分组", graph::group_sel).icon("Square").hint("⌘G"));
    rows.push(Item::act("删除", move |app: &mut App| graph::remove_node(app, id)).icon("Trash2").hint("⌫").danger());
    rows
}

/// An API node's keys, under its combo: a group for each provider, its name small over its keys, a faded line between
/// two; the keys' settings last.
fn key_list(app: &App, c: graph::ComboOpen, n: &graph::Node) -> E {
    let t = theme();
    let (id, key) = (c.id, c.key);
    let now = n.text(key);
    let close: Handler<App> = Rc::new(|app: &mut App| {
        app.graph.combo = None;
        repaint();
    });
    // (as wide as the panel, which is as wide as its widest row)
    let line = || custom::<App>(|_, ui, r| fade_across(ui, r, theme().divider)).h(1.0).my(4.0).mx(4.0).shrink0().self_stretch().pass_through();
    let item = |key: (&'static str, String)| row().key(key).h(30.0).px(8.0).gap(8.0).items_center().radius(CONTROL_RADIUS).shrink0().hover_bg(t.subtle_hover).press_bg(t.subtle_pressed);
    let mut panel = flyout_panel::<App>().p(4.0).role(Role::Menu);
    let groups = graph::n_api::key_groups(app, n);
    for (i, (name, keys)) in groups.iter().enumerate() {
        if i > 0 {
            panel = panel.child(line());
        }
        if !name.is_empty() {
            panel = panel.child(row().h(24.0).px(8.0).items_center().shrink0().child(raw_text(name.clone()).ty(CAPTION).color(t.text_tertiary).ellipsis()));
        }
        for (choice, label) in keys {
            let on = *choice == now;
            let (shut, choice) = (close.clone(), choice.clone());
            let r = item(("korat-key-choice", choice.clone()))
                .role(Role::MenuItemRadio)
                .aria_checked(on)
                .aria_label(label.clone())
                .child(raw_text(label.clone()).ty(BODY_SMALL).color(t.text_primary).ellipsis().flex1())
                .when(on, |e| e.child(icon("Check", 12.0).color(t.accent)))
                .on_click(move |app: &mut App| {
                    shut(app);
                    graph::set_param(app, id, key, json!(choice));
                    graph::save(app);
                });
            panel = panel.child(r);
        }
    }
    if !groups.is_empty() {
        panel = panel.child(line());
    }
    let (shut, of) = (close.clone(), graph::n_api::provider_of(app, n));
    let settings = item(("korat-key-choice", String::new())).role(Role::MenuItem).child(icon("KeyRound", 14.0).color(t.text_primary)).child(text("密钥设置…").ty(BODY_SMALL).color(t.text_primary).flex1()).on_click(move |app: &mut App| {
        shut(app);
        super::media::open(app, &of);
    });
    panel = panel.child(settings);
    panel.key("korat-graph-combo").min_w(200.0).max_w(420.0).max_h(380.0).scroll_y().popover_at(c.x, c.y, move |a| close(a))
}

/// Why a list of files is empty.
fn missing(n: &Node, key: &str) -> String {
    let d = def(n.op);
    let of = d.more(key).and_then(|m| m.lists.first()).and_then(|l| graph::library::active().files.iter().find(|f| f.list == *l));
    // (an option called only "model": what its loader loads)
    let name = d.widget(key).map(|w| graph::label_of(n, w)).filter(|l| *l != "模型").or(of.map(|f| f.name)).unwrap_or("模型");
    format!("机器上没有可用的{name}")
}

/// A combo's choices, under it (for the LoRA rows: the node family's LoRA files).
fn combo_list(app: &App, c: graph::ComboOpen) -> E {
    let Some(n) = app.graph.node(c.id) else {
        return div();
    };
    let (id, key, row) = (c.id, c.key, c.row);
    let src = match def(n.op).widget(key) {
        Some(W::Color { .. }) => return super::colour::picker(app, c),
        Some(W::Combo { src, .. } | W::Loras { src, .. }) => *src,
        _ => return div(),
    };
    if let Src::Inputs(kind) = src {
        return super::assets::picker(app, id, key, kind, (c.x, c.y));
    }
    if src == Src::Keys {
        return key_list(app, c, n);
    }
    let cur = match (key, row) {
        ("loras", Some(r)) => n.loras().get(r).map(|(f, _)| f.clone()).unwrap_or_default(),
        ("loras", None) => String::new(),
        _ => n.text(key),
    };
    let taken: Vec<String> = if key == "loras" { n.loras().into_iter().map(|(f, _)| f).collect() } else { Vec::new() };
    let offered = choices(app, key, n);
    // (Auto alone is no choice)
    let none = offered.iter().all(String::is_empty);
    let rows: Vec<MenuRow<App>> = offered
        .into_iter()
        .filter(|choice| key != "loras" || *choice == cur || !taken.contains(choice))
        .map(|choice| {
            let label = match graph::choice_words(app, n, key, &choice) {
                l if !l.is_empty() => l,
                _ if matches!(src, Src::Fixed(_)) => "（空）".to_owned(),
                _ => "自动".to_owned(),
            };
            let on = choice == cur;
            let hint = graph::choice_hint(app, n, key, &choice);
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
    let model_list = def(n.op).more(key).is_some_and(|m| !m.lists.is_empty());
    // On their way: there is nothing to choose from until they are there. (A press elsewhere calls it off.)
    if model_list && !app.conn.models.is_object() && app.conn.models_busy {
        return div().size(1.0, 1.0).pass_through().popover_at(c.x, c.y, move |a| dismiss(a)).still();
    }
    let panel = if !matches!(src, Src::Fixed(_)) && (none || rows.is_empty()) {
        let words = match graph::choice_label(n, key, "") {
            _ if model_list && !app.conn.models.is_object() => "无法读取模型列表".to_owned(),
            // (a family that has no such file)
            none if !none.is_empty() => none,
            _ => missing(n, key),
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
    let rank = |from: Ty, to: &graph::SlotDef, socket: bool| {
        if !to.takes(from) {
            None
        } else if to.as_which(from) != from || to.ty == Ty::Any {
            Some(2)
        } else {
            Some(u8::from(socket))
        }
    };
    match (s.from, s.to) {
        (Some((f, o)), _) => {
            let kinds = app.graph.out_kinds((f, o))?;
            // (a Preview shows whatever comes: as good as one of its type)
            d.inputs.iter().filter_map(|i| if i.every { Some(0) } else { kinds.iter().filter_map(|t| rank(t, i, i.socket)).min() }).min()
        }
        (None, Some((n, i))) => {
            let inp = app.graph.in_slot((n, i))?;
            d.outputs.iter().flat_map(|o| d.may_give(o).iter()).filter_map(|t| rank(t, inp, false)).min()
        }
        _ => Some(0),
    }
}

/// How well a kind of node answers the words typed (lower first): its name begins with them, has them, something else of it does; `None`:
/// nothing does. In either language: what is shown, the Chinese of the source, the English of a name.
fn query_rank(op: Op, q: &str) -> Option<u8> {
    let d = def(op);
    let q = q.trim().to_lowercase();
    let at = |s: &str| [s.to_lowercase(), crate::i18n::tr(s).to_lowercase()].iter().filter_map(|s| s.find(&q)).min();
    let name = at(d.title).into_iter().chain(crate::i18n::english(d.title).to_lowercase().find(&q)).min();
    let has = |s: &str| at(s).is_some();
    match name {
        Some(0) => Some(0),
        Some(_) => Some(1),
        None => (d.key.contains(&q.replace(' ', "-")) || has(d.cat) || has(d.blurb) || graph::n_api::maker(op).is_some_and(has)).then_some(2),
    }
}

pub fn matches_query(op: Op, q: &str) -> bool {
    q.trim().is_empty() || query_rank(op, q).is_some()
}

/// The kinds of node for the words typed and a loose wire, the likeliest first: by its name, by how it takes the wire, one that needs
/// what the wire has before one that can do without.
fn found(app: &App, q: &str, s: &Search) -> Vec<Op> {
    found_most(app, q, s, 16)
}

fn found_most(app: &App, q: &str, s: &Search, most: usize) -> Vec<Op> {
    let needs = |d: &graph::Def| match s.from.and_then(|slot| app.graph.out_kinds(slot)) {
        Some(kinds) => d.inputs.iter().any(|i| !i.optional && kinds.go_into(i)),
        None => true,
    };
    let mut ranked: Vec<((u8, u8, bool), Op)> = graph::offered().filter_map(|d| Some(((query_rank(d.op, q)?, wire_rank(app, d.op, s)?, !needs(d)), d.op))).collect();
    ranked.sort_by_key(|(r, _)| *r);
    ranked.into_iter().map(|(_, op)| op).take(most).collect()
}

fn search(app: &App, s: Search) -> E {
    let t = theme();
    let query = use_state("korat-graph-search-q", String::new);
    let q = query.get();
    let wire = s.from.is_some() || s.to.is_some();
    let found: Vec<Op> = if q.trim().is_empty() && !wire {
        Vec::new()
    } else {
        // (of a thousand nodes: gone through again for other words or another wire)
        type Found = (Option<(String, Option<(u64, usize)>, Option<(u64, usize)>)>, Vec<Op>);
        let known = use_state("korat-graph-search-found", Found::default);
        let of = Some((q.clone(), s.from, s.to));
        if known.get().0 != of {
            known.set((of, found(app, &q, &s)));
        }
        known.get().1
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
        .child(row().w_full().h(34.0).px(8.0).gap(6.0).items_center().radius(CORNER).bg(t.control_fill).field_box(false).child(icon("Search", 13.0).color(t.text_tertiary)).child(div().flex1().min_w(0.0).child(field_el)))
        .child(list)
        .popover_at(s.x, s.y, dismiss)
}

fn add_searched(app: &mut App, op: Op, s: Search) {
    use_state("korat-graph-search-q", String::new).set(String::new());
    app.graph.search = None;
    let d = def(op);
    // (a node taking a loose wire is put so the wire's end is on its slot)
    let at = match (s.from, s.to) {
        (Some(_), _) => (s.gx, s.gy - TITLE_H - 4.0 - SLOT_H * 0.5),
        (None, Some(_)) => (s.gx - d.width, s.gy - TITLE_H - 4.0 - SLOT_H * 0.5),
        _ => (s.gx - 20.0, s.gy - 14.0),
    };
    let id = graph::add_node(app, op, Some(at));
    let linked = match (s.from, s.to) {
        (Some((f, o)), _) => {
            let kinds = app.graph.out_kinds((f, o)).unwrap_or(graph::Kinds::of(Ty::Image));
            graph::shapes::take(&mut app.graph, id, None, (f, o)).or_else(|| kinds.iter().find_map(|t| app.graph.input_for(id, t)).map(|i| app.graph.connect(f, o, id, i)))
        }
        (None, Some((n, i))) => {
            app.graph.in_slot((n, i)).and_then(|s| app.graph.output_for(id, s)).map(|o| app.graph.connect(id, o, n, i))
        }
        _ => None,
    };
    if let Some(Err(e)) = linked {
        app.graph.note = Some(e);
    }
    graph::save(app);
    repaint();
}

// ---------------------------------------------------------------- the editors

fn editor_modal(app: &mut App) -> Option<E> {
    let e = app.graph.editor.as_ref()?;
    let (kind, node) = (e.kind, e.node);
    let t = theme();
    let name = app.graph.node(node).map(Node::name).unwrap_or_default();
    let (win_w, win_h) = window_size();
    let llm = app.graph.node(node).is_some_and(|n| super::advanced::runs_llm(app, n));
    let request = app.graph.node(node).is_some_and(|n| def(n.op).does() == Does::Custom);
    let title = match kind {
        EditorKind::Mask => format!("遮罩 · {name}"),
        EditorKind::Layout if app.graph.node(node).is_some_and(|n| def(n.op).boxes().is_some_and(|b| b.1)) => format!("区域 · {name}"),
        EditorKind::Layout => format!("布局框 · {name}"),
        EditorKind::Marks => {
            let what = app.graph.node(node).and_then(|n| def(n.op).opens(Opens::Marks).and_then(|m| def(n.op).widget(m.key)).map(|w| graph::label_of(n, w))).unwrap_or_default();
            format!("{} · {name}", what.trim_end_matches('…'))
        }
        EditorKind::Path => format!("路径 · {name}"),
        EditorKind::Loras => format!("LoRA 选项 · {name}"),
        EditorKind::Advanced if request => format!("请求 · {name}"),
        EditorKind::Advanced if llm => format!("精度 / 加速 · {name}"),
        EditorKind::Advanced => format!("精度 · {name}"),
    };
    let whole = win_h - 80.0;
    let painter = match kind {
        EditorKind::Mask => super::canvas::mask_painter(app),
        EditorKind::Layout => super::canvas::layout_painter(app),
        EditorKind::Marks => super::marks::painter(app),
        EditorKind::Path => super::path::painter(app, node),
        EditorKind::Loras => super::advanced::loras(app, node),
        EditorKind::Advanced if request => super::request::editor(app, node, whole.max(360.0)),
        EditorKind::Advanced => super::advanced::editor(app, node),
    };
    let tall = match kind {
        EditorKind::Advanced if request => whole,
        EditorKind::Advanced => (if llm { 600.0f32 } else { 300.0 }).min(whole),
        EditorKind::Loras => 480.0f32.min(whole),
        _ => whole,
    };
    let body = col()
        .key("korat-graph-editor")
        .on_key_global(super::painter::keys)
        .w_full()
        .h(tall.max(300.0))
        .child(row().w_full().h(46.0).px(16.0).gap(10.0).items_center().border_bottom(t.divider).child(text(title).ty(BODY_STRONG).color(t.text_primary)).child(spacer()).child(accent_button("完成").key("korat-editor-done").tip("⌘↵").on_click(graph::close_editor)))
        .child(div().w_full().flex1().min_h(0.0).child(painter));
    Some(super::widgets::sheet((win_w - 100.0).clamp(480.0, 1200.0), body, Some(Rc::new(graph::close_editor))))
}

#[cfg(test)]
mod tests;
