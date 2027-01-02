//! The painters the workflow's editors open: the mask painter (a Load Image picture's mask) and the layout box editor
//! (a Layout Generation node's boxes). The node's picture or boxes are swapped into the page state they paint on while the
//! editor is open. What they have in common with the other editors is in `painter`.

use std::f32::consts::TAU;

use super::el::*;
use fluent::Rect;
use fluent::theme::*;
use fluent::ui::CursorKind;

use crate::app::{App, Drag, Tool};
use crate::form::{LayoutBox, Page};
use crate::graph::{self, Op};
use crate::imgops;
use crate::paint::Paint;
use crate::pics;

use super::painter::{self, Press};
use super::widgets::{E, canvas_ground, fit, segmented, slider, svg_tool, tool};
use super::{MOD_SHIFT, mods};

// ---------------------------------------------------------------- the mask

/// The mask painter: the picture, its mask over it.
pub fn mask_painter(app: &mut App) -> E {
    let Some(init) = app.media(Page::Inpaint).init.clone() else { return col() };
    let bar = mask_bar(app);
    let stage = painter::stage(app, init.natural, [Box::new(move |app, ui, at| draw_mask(app, ui, at, init.pic)), Box::new(draw_brush)], mask_press);
    let said = raw_text(format!("{} × {}", init.natural.0, init.natural.1)).ty(CAPTION).color(theme().text_tertiary);
    let foot = painter::foot(vec![said], Some(painter::zoom(app)));
    painter::frame("korat-mask-painter", bar, stage, foot)
}

fn mask_bar(app: &mut App) -> E {
    let m = app.media(Page::Inpaint);
    let (erase, show, painted) = (m.tool == Tool::Erase, m.show_mask, m.mask.as_ref().is_some_and(Paint::painted));
    let pick = |key, icon, tip, to: Tool| {
        svg_tool(key, icon, tip, 30.0, 15.0, (to == Tool::Erase) == erase).on_click(move |app: &mut App| {
            app.media(Page::Inpaint).tool = to;
            repaint();
        })
    };
    let all = |key, icon, tip, f: fn(&mut [u8])| {
        svg_tool(key, icon, tip, 30.0, 15.0, false).on_click(move |app: &mut App| {
            if let Some(p) = app.media(Page::Inpaint).mask.as_mut() {
                p.all(f);
            }
            repaint();
        })
    };
    let tools = vec![pick("korat-brush", "Brush", "画笔（B）", Tool::Brush), pick("korat-erase", "Eraser", "橡皮擦（E，右键拖动也擦除）", Tool::Erase)];
    let more = vec![
        all("korat-mask-invert", "Invert", "反转", |px| px.iter_mut().for_each(|v| *v = 255 - *v)),
        all("korat-mask-all", "PaintBucket", "全部填充", |px| px.fill(255)),
        tool("korat-mask-show", if show { "Eye" } else { "EyeOff" }, if show { "隐藏遮罩" } else { "显示遮罩" }, 30.0, 15.0).on_click(|app: &mut App| {
            let m = app.media(Page::Inpaint);
            m.show_mask = !m.show_mask;
            repaint();
        }),
    ];
    let clear = painted.then(|| {
        painter::clear(|app: &mut App| {
            if let Some(p) = app.media(Page::Inpaint).mask.as_mut() {
                p.all(|px| px.fill(0));
            }
            repaint();
        })
    });
    let size = brush_size(app);
    painter::bar(app, tools, Some(size), more, clear)
}

/// The longer side of the picture being painted on.
fn long_side(app: &App) -> f32 {
    app.media.get(&Page::Inpaint).and_then(|m| m.init.as_ref()).map_or(1.0, |i| i.natural.0.max(i.natural.1) as f32)
}

/// How wide the brush is, in pixels of the picture (what is kept is its share of the picture: on another it is as large to the eye).
fn brush(app: &App) -> f32 {
    (app.text_of(Page::Inpaint).brush * long_side(app)).round().clamp(1.0, widest(app))
}

fn widest(app: &App) -> f32 {
    (long_side(app) * 0.5).round().max(8.0)
}

fn set_brush(app: &mut App, px: f32) {
    let share = px.round().clamp(1.0, widest(app)) / long_side(app);
    app.text(Page::Inpaint).brush = share;
    app.save();
    repaint();
}

/// The next size up or down (`]`, `[`).
pub fn step_brush(app: &mut App, up: bool) {
    let was = brush(app);
    set_brush(app, if up { (was * 1.25).round().max(was + 1.0) } else { (was / 1.25).round().min(was - 1.0) });
}

/// The brush's size: small ones have as much of the slider as large ones.
fn brush_size(app: &App) -> E {
    let (px, most) = (brush(app), widest(app));
    let bend = most.ln();
    row()
        .gap(8.0)
        .items_center()
        .shrink0()
        .child(row().w(120.0).items_center().child(slider("korat-brush-size", px.ln() / bend, 0.0, 1.0, move |app: &mut App, v| set_brush(app, (v * bend).exp()))).tip("画笔大小（[ ]）"))
        .child(painter::number("korat-brush-px", format!("{px}"), Some("px"), (1.0, f64::from(most)), |app, v| set_brush(app, v as f32)))
}

fn draw_mask(app: &mut App, ui: &mut fluent::Ui<'_>, at: Rect, pic: Option<pics::Pic>) {
    ui.fill(at, 0.0, canvas_ground());
    if let Some(pic) = pic {
        pics::draw(ui, pic, at, 0.0, 1.0, pics::Spot::Big);
    }
    let m = app.media(Page::Inpaint);
    if let Some(p) = m.mask.as_ref().filter(|p| m.show_mask && p.painted()) {
        ui.mask_image(p.tex, at, 0.0, imgops::MASK_ALPHA, 1.0);
    }
}

/// The brush's outline under the pointer, as large as what it paints. (No timer: the pointer moving over the stage asks for the frames that
/// move it.)
fn draw_brush(app: &mut App, ui: &mut fluent::Ui<'_>, at: Rect) {
    let Some((x, y)) = painter::pointer_on(app, ui) else { return };
    let px = brush(app);
    let erase = painter::right_held(app);
    let m = app.media(Page::Inpaint);
    let Some((p, init)) = m.mask.as_ref().zip(m.init.as_ref()) else { return };
    let radius = px * at.w / init.natural.0.max(1) as f32 * 0.5;
    let c = if erase || m.tool == Tool::Erase { Color::rgb(0xFFFFFF) } else { Color { r: p.tint[0], g: p.tint[1], b: p.tint[2], a: 255 } };
    let dark = Color::rgb(0x000000).with_alpha(0.5);
    // (too small to be seen by itself: a cross around it)
    if radius < 3.0 {
        for (wide, c) in [(3.0, dark), (1.5, c)] {
            for (dx, dy) in [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)] {
                ui.line(x + dx * 6.0, y + dy * 6.0, x + dx * 11.0, y + dy * 11.0, wide, c);
            }
        }
    }
    ui.arc(x, y, radius + 1.5, 3.0, 0.0, TAU, dark);
    ui.arc(x, y, radius + 0.75, 1.5, 0.0, TAU, c);
}

/// A press on the picture: the brush paints, the eraser (and the right button) erases; with Shift the stroke is straight, and a click goes on
/// from where the last one ended.
fn mask_press(app: &mut App, press: Press) {
    let r = brush(app) * 0.5;
    let straight = mods() & MOD_SHIFT != 0;
    let m = app.media(Page::Inpaint);
    let on = m.tool == Tool::Brush && !press.right;
    let Some((p, init)) = m.mask.as_mut().zip(m.init.as_ref()) else { return };
    let k = p.w as f32 / init.natural.0.max(1) as f32;
    let at = (press.at.0 * k, press.at.1 * k);
    match press.phase {
        Phase::Down => p.press(at, (r * k).max(0.5), on),
        Phase::Move => {
            if press.far >= painter::STILL || !straight {
                p.draw(at, straight);
            }
        }
        Phase::Up => {
            if straight && press.far < painter::STILL {
                p.join();
            }
            p.lift();
        }
    }
}

// ---------------------------------------------------------------- the layout

const LABELS: [&str; 3] = ["object", "character", "text"];

/// The layout box editor: the boxes, and beside them what the chosen one holds.
pub fn layout_painter(app: &mut App) -> E {
    let boxes = app.text_of(Page::Layout).layout;
    if let Some(e) = app.graph.editor.as_mut() {
        // (where it starts; a box being drawn or a word being typed is a step once it is done)
        if e.boxes.is_new() {
            e.boxes.take(&boxes);
        }
    }
    let chosen = app.media(Page::Layout).selected_box.and_then(|i| boxes.get(i));
    let regions = regions(app);
    let at = LABELS.iter().position(|l| *l == chosen.map_or(app.graph.box_label, |b| &b.label)).unwrap_or(0);
    let kinds = div().w(230.0).shrink0().child(segmented("korat-box-label", &["物体", "人物", "文字"], at, |app: &mut App, k| {
        app.graph.box_label = LABELS[k];
        let i = app.media(Page::Layout).selected_box;
        if let Some(b) = i.and_then(|i| app.text(Page::Layout).layout.get_mut(i)) {
            b.label = LABELS[k].to_owned();
            done(app);
        }
        repaint();
    }));
    let clear = (!boxes.is_empty()).then(|| {
        painter::clear(|app: &mut App| {
            app.text(Page::Layout).layout.clear();
            app.media(Page::Layout).selected_box = None;
            done(app);
        })
    });
    // (a region is one and the same kind of thing)
    let bar = painter::bar(app, if regions { Vec::new() } else { vec![kinds] }, None, Vec::new(), clear);
    let work = row().flex1().min_w(0.0).items_stretch().child(layout_stage(app)).child(inspector(app));
    let said = sampled_at(app).map(|(w, h)| raw_text(format!("{w} × {h}")).ty(CAPTION).color(theme().text_tertiary));
    painter::frame("korat-layout-painter", bar, work, painter::foot(said.into_iter().collect(), None))
}

/// Whether the boxes being drawn are regions with a prompt each, and not a layout's.
fn regions(app: &App) -> bool {
    app.graph.editor.as_ref().and_then(|e| app.graph.node(e.node)).is_some_and(|n| graph::def(n.op).boxes().is_some_and(|b| b.1))
}

/// A change of the boxes is over: a step.
fn done(app: &mut App) {
    let boxes = app.text_of(Page::Layout).layout;
    if let Some(e) = app.graph.editor.as_mut() {
        e.boxes.take(&boxes);
    }
    app.save();
    repaint();
}

/// The boxes as they were a step ago, or are again.
pub fn go(app: &mut App, back: bool) {
    let boxes = app.text_of(Page::Layout).layout;
    let Some(e) = app.graph.editor.as_mut() else { return };
    // (what is under way first)
    e.boxes.take(&boxes);
    if let Some(boxes) = e.boxes.go(back) {
        let m = app.media(Page::Layout);
        m.drag = None;
        m.selected_box = m.selected_box.filter(|i| *i < boxes.len());
        app.text(Page::Layout).layout = boxes;
        app.save();
    }
}

pub fn remove_selected(app: &mut App) {
    let Some(i) = app.media(Page::Layout).selected_box.take() else { return };
    let boxes = &mut app.text(Page::Layout).layout;
    if i < boxes.len() {
        boxes.remove(i);
    }
    done(app);
}

/// The size of what the encoder's prompt is sampled at: of the latent that goes into the sampler it leads to, or of the picture that is
/// encoded into it (`None`: neither is wired).
fn sampled_at(app: &App) -> Option<(u32, u32)> {
    sampled_from(app, app.graph.editor.as_ref()?.node)
}

/// The same for an encoder that is in no editor.
pub fn sampled_from(app: &App, id: u64) -> Option<(u32, u32)> {
    let g = &app.graph;
    let size = |id: u64| {
        let n = g.node(id)?;
        match (n.num("width"), n.num("height")) {
            (Some(w), Some(h)) if w >= 1.0 && h >= 1.0 => Some((w as u32, h as u32)),
            _ => n.images.first().map(|l| l.input.natural),
        }
    };
    let wires = g.run_wires();
    let latent = |to: u64| Some(g.fed_by(to, graph::port(g.node(to).filter(|n| n.op == Op::Sample)?.op, "latent")?)?.0);
    // (the sampler: past what a condition goes through, ControlNets and the like)
    let (mut on, mut k) = (vec![id], 0);
    let first = loop {
        let from = *on.get(k).filter(|_| k < 64)?;
        k += 1;
        let to: Vec<u64> = wires.iter().filter(|w| w.from == from).map(|w| w.to).collect();
        if let Some(l) = to.iter().find_map(|t| latent(*t)) {
            break l;
        }
        on.extend(to.into_iter().filter(|t| g.node(*t).is_some_and(|n| graph::port(n.op, "positive").is_some() && n.op != Op::Sample)));
    };
    // (the first with a size, from the sampler up)
    let mut up = vec![first];
    let mut at = 0;
    while let Some(&n) = up.get(at).filter(|_| at < 32) {
        if let Some(found) = size(n) {
            return Some(found);
        }
        up.extend(wires.iter().filter(|w| w.to == n).map(|w| w.from));
        at += 1;
    }
    None
}

fn label_color(label: &str) -> Color {
    match label {
        "character" => Color::rgb(0xF4A261),
        "text" => Color::rgb(0x2A9D8F),
        _ => Color::rgb(0x4895EF),
    }
}

fn label_name(label: &str) -> &'static str {
    match label {
        "character" => "人物",
        "text" => "文字",
        _ => "物体",
    }
}

fn layout_stage(app: &mut App) -> E {
    let t = theme();
    let page = Page::Layout;
    let key = "korat-layout-stage";
    let room = rect_of(key).map_or((640.0, 480.0), |r| (r.w - 32.0, r.h - 28.0));
    // (not known: square)
    let (w, h) = sampled_at(app).unwrap_or((1, 1));
    let (w, h) = fit((w as f32, h as f32), room.0.max(64.0), room.1.max(64.0));
    let regions = regions(app);
    let boxes = app.text_of(page).layout;
    let selected = app.media(page).selected_box;
    let mut canvas = div().key(("korat-layout-canvas", page.key())).size(w, h).bg(canvas_ground()).radius(8.0).border(t.card_stroke).cursor(CursorKind::Crosshair).on_pointer(move |app: &mut App, ev| draw_box(app, page, ev));
    for (i, b) in boxes.iter().enumerate() {
        let c = label_color(&b.label);
        let on = selected == Some(i);
        let (bx, by, bw, bh) = (b.x0 * w, b.y0 * h, ((b.x1 - b.x0) * w).max(2.0), ((b.y1 - b.y0) * h).max(2.0));
        let kind = crate::i18n::tr(label_name(&b.label));
        let title = match b.caption.trim() {
            "" if regions => format!("{}", i + 1),
            said if regions => said.to_owned(),
            "" => kind.to_string(),
            said => format!("{kind} · {said}"),
        };
        let mut el = div()
            .key(("korat-layout-box", i))
            .absolute()
            .left(bx)
            .top(by)
            .size(bw, bh)
            .radius(4.0)
            .bg(c.fade(if on { 0.28 } else { 0.16 }))
            .border(if on { t.text_primary } else { c })
            .cursor(CursorKind::Grab)
            .on_pointer(move |app: &mut App, ev| move_box(app, page, i, 0, ev, (w, h)))
            .child(row().absolute().left(4.0).top(3.0).right(4.0).child(raw_text(title).ty(FINE_STRONG).color(t.text_primary).ellipsis()).pass_through());
        // (where there is room for it under the title)
        if b.label == "text" && !b.text.is_empty() && bh >= FINE_STRONG.line + CAPTION.line + 6.0 {
            el = el.child(raw_text(format!("“{}”", b.text)).ty(CAPTION).color(t.text_secondary).absolute().left(4.0).bottom(3.0).right(4.0).ellipsis().pass_through());
        }
        if on {
            for (handle, (hx, hy)) in [(1u8, (0.0, 0.0)), (2, (1.0, 0.0)), (3, (1.0, 1.0)), (4, (0.0, 1.0))] {
                el = el.child(
                    div()
                        .key(("korat-layout-handle", i, handle))
                        .absolute()
                        .left(hx * bw - 5.0)
                        .top(hy * bh - 5.0)
                        .size(10.0, 10.0)
                        .radius(2.0)
                        .bg(t.text_primary)
                        .border(t.card)
                        .cursor(CursorKind::Crosshair)
                        .on_pointer(move |app: &mut App, ev| move_box(app, page, i, handle, ev, (w, h))),
                );
            }
        }
        canvas = canvas.child(el);
    }
    painter::ground().key(key).row().center().child(canvas)
}

/// Dragging on the empty canvas draws a new box.
fn draw_box(app: &mut App, page: Page, ev: PointerEvent) {
    let nx = ((ev.x - ev.rect.x) / ev.rect.w.max(1.0)).clamp(0.0, 1.0);
    let ny = ((ev.y - ev.rect.y) / ev.rect.h.max(1.0)).clamp(0.0, 1.0);
    match ev.phase {
        Phase::Down => {
            // (what was being typed in another box is done)
            done(app);
            let b = LayoutBox { label: app.graph.box_label.into(), x0: nx, y0: ny, x1: nx, y1: ny, ..LayoutBox::default() };
            let text = app.text(page);
            text.layout.push(b.clone());
            let index = text.layout.len() - 1;
            let m = app.media(page);
            m.selected_box = Some(index);
            m.drag = Some(Drag { index, handle: 5, start: b });
        }
        Phase::Move => {
            let Some(d) = app.media(page).drag.clone() else {
                return;
            };
            if let Some(b) = app.text(page).layout.get_mut(d.index) {
                b.x0 = d.start.x0.min(nx);
                b.x1 = d.start.x0.max(nx);
                b.y0 = d.start.y0.min(ny);
                b.y1 = d.start.y0.max(ny);
            }
        }
        Phase::Up => {
            let Some(d) = app.media(page).drag.take() else {
                return;
            };
            let text = app.text(page);
            if text.layout.get(d.index).is_some_and(|b| b.x1 - b.x0 < 0.02 || b.y1 - b.y0 < 0.02) {
                text.layout.remove(d.index);
                app.media(page).selected_box = None;
            }
            done(app);
        }
    }
    repaint();
}

/// Moving a box (handle 0) or one of its corners.
fn move_box(app: &mut App, page: Page, index: usize, handle: u8, ev: PointerEvent, size: (f32, f32)) {
    match ev.phase {
        Phase::Down => {
            done(app);
            let Some(b) = app.text(page).layout.get(index).cloned() else {
                return;
            };
            let m = app.media(page);
            m.selected_box = Some(index);
            m.drag = Some(Drag { index, handle, start: b });
        }
        Phase::Move => {
            let Some(d) = app.media(page).drag.clone() else {
                return;
            };
            let (dx, dy) = (ev.dx / size.0.max(1.0), ev.dy / size.1.max(1.0));
            let s = &d.start;
            let Some(b) = app.text(page).layout.get_mut(d.index) else {
                return;
            };
            match d.handle {
                0 => {
                    let (bw, bh) = (s.x1 - s.x0, s.y1 - s.y0);
                    let x0 = (s.x0 + dx).clamp(0.0, 1.0 - bw);
                    let y0 = (s.y0 + dy).clamp(0.0, 1.0 - bh);
                    (b.x0, b.y0, b.x1, b.y1) = (x0, y0, x0 + bw, y0 + bh);
                }
                1 => (b.x0, b.y0) = ((s.x0 + dx).clamp(0.0, s.x1 - 0.02), (s.y0 + dy).clamp(0.0, s.y1 - 0.02)),
                2 => (b.x1, b.y0) = ((s.x1 + dx).clamp(s.x0 + 0.02, 1.0), (s.y0 + dy).clamp(0.0, s.y1 - 0.02)),
                3 => (b.x1, b.y1) = ((s.x1 + dx).clamp(s.x0 + 0.02, 1.0), (s.y1 + dy).clamp(s.y0 + 0.02, 1.0)),
                4 => (b.x0, b.y1) = ((s.x0 + dx).clamp(0.0, s.x1 - 0.02), (s.y1 + dy).clamp(s.y0 + 0.02, 1.0)),
                _ => {}
            }
        }
        Phase::Up => {
            app.media(page).drag = None;
            done(app);
        }
    }
    repaint();
}

// ---------------------------------------------------------------- what a box holds

/// The column beside the boxes: the tags of the whole, then what the chosen box holds.
fn inspector(app: &mut App) -> E {
    let t = theme();
    let words = app.text_of(Page::Layout);
    let named = |name: &'static str, f: E| col().w_full().gap(4.0).child(raw_text(crate::i18n::heading(name)).ty(CAPTION).color(t.text_secondary)).child(f);
    let mut c = col().key("korat-layout-inspector").w(252.0).shrink0().h_full().border_left(t.divider).scroll_y().p(14.0).gap(12.0);
    let regions = regions(app);
    if !regions {
        let meta = field::<App>("korat-layout-meta", words.layout_meta.clone()).ty(CAPTION).on_change(|app, v| app.text(Page::Layout).layout_meta = v).build();
        c = c.child(named("风格标签", meta));
    }
    let Some((i, b)) = app.media(Page::Layout).selected_box.and_then(|i| Some((i, words.layout.get(i)?.clone()))) else { return c };
    let set = move |f: fn(&mut LayoutBox, String)| {
        move |app: &mut App, v: String| {
            if let Some(b) = app.text(Page::Layout).layout.get_mut(i) {
                f(b, v);
            }
            repaint();
        }
    };
    let typed = |key: &'static str, value: String, f: fn(&mut LayoutBox, String)| field::<App>((key, i), value).ty(CAPTION).on_change(set(f)).on_blur(|app, _| done(app));
    let head = row()
        .w_full()
        .gap(8.0)
        .items_center()
        .child(div().size(10.0, 10.0).radius(3.0).bg(label_color(&b.label)))
        .child(if regions { raw_text(format!("{} {}", crate::i18n::tr("区域"), i + 1)) } else { text(label_name(&b.label)) }.ty(CAPTION_STRONG).color(t.text_primary))
        .child(spacer())
        .child(tool("korat-box-delete", "Trash2", "删除（⌫）", 26.0, 13.0).on_click(remove_selected));
    if regions {
        return c.child(head).child(named("提示词", typed("korat-box-caption", b.caption, |b, v| b.caption = v).multiline(120.0, 360.0).build()));
    }
    c = c.child(super::widgets::fade_line()).child(head);
    if b.label == "text" {
        c = c.child(named("文字", typed("korat-box-text", b.text, |b, v| b.text = v).build()));
    }
    c.child(named("描述", typed("korat-box-caption", b.caption, |b, v| b.caption = v).multiline(60.0, 160.0).build())).child(named("配色", typed("korat-box-palette", b.palette, |b, v| b.palette = v).build()))
}
