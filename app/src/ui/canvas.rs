//! The painters the workflow's editors open: the mask painter (a Load Image picture's mask) and the layout box editor
//! (a Layout Generation node's boxes). The node's picture or boxes are swapped into the page state they paint on while the
//! editor is open.

use std::f32::consts::TAU;

use super::el::*;
use fluent::theme::*;
use fluent::ui::CursorKind;

use crate::app::{App, Drag, Paint, Tool};
use crate::form::{LayoutBox, Page};
use crate::imgops;
use crate::jobs;

use super::widgets::{E, canvas_ground, fit, note, segmented, slider, svg, svg_tool, tool};

/// The mask painter: its tools over the picture.
pub fn mask_painter(app: &mut App) -> E {
    let page = Page::Inpaint;
    col().key("korat-mask-painter").w_full().h_full().child(toolbar(app, page)).child(stage(app, page))
}

/// The layout box editor: the boxes, and the selected one's settings under them.
pub fn layout_painter(app: &mut App) -> E {
    let page = Page::Layout;
    col().key("korat-layout-painter").w_full().h_full().child(toolbar(app, page)).child(stage(app, page)).child(options(app, page))
}

fn sep() -> E {
    div().w(1.0).h(18.0).mx(4.0).bg(theme().divider)
}

fn toolbar(app: &mut App, page: Page) -> E {
    let t = theme();
    let mut bar = row().key(("korat-toolbar", page.key())).w_full().shrink0().min_h(42.0).px(12.0).py(4.0).gap(2.0).gap_y(4.0).items_center().wrap();
    if page == Page::Inpaint {
        let show = app.media(page).show_mask;
        bar = bar.children(paint_tools(app, page));
        bar = bar
            .child(sep())
            .child(svg_tool("korat-mask-invert", "Invert", "反选遮罩", 30.0, 15.0, false).on_click(move |app: &mut App| edit_paint(app, page, |p| p.px.iter_mut().for_each(|v| *v = 255 - *v))))
            .child(tool("korat-mask-all", "Maximize", "全部涂上", 30.0, 15.0).on_click(move |app: &mut App| edit_paint(app, page, |p| p.px.fill(255))))
            .child(tool("korat-mask-clear", "SquareX", "清空遮罩", 30.0, 15.0).on_click(move |app: &mut App| edit_paint(app, page, |p| p.px.fill(0))))
            .child(tool("korat-mask-show", if show { "Eye" } else { "EyeOff" }, if show { "隐藏遮罩" } else { "显示遮罩" }, 30.0, 15.0).on_click(move |app: &mut App| {
                let m = app.media(page);
                m.show_mask = !m.show_mask;
                repaint();
            }));
        if let Some(i) = app.media(page).init.as_ref() {
            let words = format!("{} · {}×{}", i.name, i.natural.0, i.natural.1);
            bar = bar.child(sep()).child(text(words).ty(CAPTION).color(t.text_tertiary).ellipsis().min_w(0.0).max_w(360.0));
        }
    } else {
        let n = app.text_of(page).layout.len();
        bar = bar.child(spacer()).child(text(format!("{n} 个框")).ty(FINE).color(t.text_tertiary).mr(6.0)).child(button("清空").disabled(n == 0).on_click(
            move |app: &mut App| {
                app.text(page).layout.clear();
                app.media(page).selected_box = None;
                app.save();
                repaint();
            },
        ));
    }
    bar
}

/// Brush, eraser, size, undo.
fn paint_tools(app: &mut App, page: Page) -> Vec<E> {
    let t = theme();
    let tool_ = app.media(page).tool;
    let brush = app.text_of(page).brush;
    vec![
        svg_tool("korat-brush", "Brush", "画笔（涂上要重画的地方）", 30.0, 15.0, tool_ == Tool::Brush).on_click(move |app: &mut App| {
            app.media(page).tool = Tool::Brush;
            repaint();
        }),
        svg_tool("korat-erase", "Eraser", "橡皮", 30.0, 15.0, tool_ == Tool::Erase).on_click(move |app: &mut App| {
            app.media(page).tool = Tool::Erase;
            repaint();
        }),
        row().w(120.0).gap(6.0).items_center().child(svg("Circle", 10.0, t.text_tertiary)).child(slider(("korat-brush-size", page.key()), brush, 0.005, 0.25, move |app: &mut App, v| app.text(page).brush = v)).tip("画笔大小"),
        tool("korat-undo", "Undo2", "撤销", 30.0, 15.0).on_click(move |app: &mut App| {
            if let Some(p) = app.media(page).mask.as_mut()
                && let Some(prev) = p.undo.pop()
            {
                p.px = prev;
                jobs::upload_paint(p);
            }
            repaint();
        }),
    ]
}

/// Changes the whole mask at once (undoable).
fn edit_paint(app: &mut App, page: Page, f: impl FnOnce(&mut Paint)) {
    if let Some(p) = app.media(page).mask.as_mut() {
        p.undo.push(p.px.clone());
        if p.undo.len() > 30 {
            p.undo.remove(0);
        }
        f(p);
        jobs::upload_paint(p);
    }
    repaint();
}

/// The width-to-height ratio of the Layout Generation node being edited (its width and height, else square).
fn aspect_ratio(app: &App) -> f32 {
    let Some(n) = app.graph.editor.as_ref().and_then(|e| app.graph.node(e.node)) else {
        return 1.0;
    };
    match (n.num("width"), n.num("height")) {
        (Some(w), Some(h)) if w > 0.0 && h > 0.0 => (w / h) as f32,
        _ => 1.0,
    }
}

fn stage(app: &mut App, page: Page) -> E {
    let key = ("korat-stage", page.key());
    let room = rect_of(key).map(|r| (r.w - 32.0, r.h - 24.0)).unwrap_or((640.0, 480.0));
    let inner = if page == Page::Layout { layout_stage(app, page, room) } else { image_stage(app, page, room) };
    row().key(key).w_full().flex1().min_h(160.0).center().px(16.0).py(12.0).clip().child(inner)
}

fn image_stage(app: &mut App, page: Page, room: (f32, f32)) -> E {
    let brush = app.text_of(page).brush;
    let m = app.media(page);
    let Some(init) = m.init.clone() else {
        return note("没有图片");
    };
    let (w, h) = fit((init.natural.0 as f32, init.natural.1 as f32), room.0.max(64.0), room.1.max(64.0));
    let mut frame = div().key(("korat-image-frame", page.key())).size(w, h).bg(canvas_ground()).radius(6.0);
    if let Some(pic) = init.pic {
        frame = frame.child(image(pic.id, (pic.w, pic.h)).absolute().inset(0.0).image_radius(6.0));
    }
    if let Some(mask) = &m.mask
        && m.show_mask
    {
        frame = frame.child(image(mask.tex, (mask.w, mask.h)).absolute().inset(0.0).image_radius(6.0).pass_through());
    }
    frame.cursor(CursorKind::Crosshair).on_pointer(move |app: &mut App, ev| paint_event(app, page, ev)).child(brush_ring(page, brush))
}

/// The brush's outline under the pointer.
fn brush_ring(page: Page, brush: f32) -> E {
    custom::<App>(move |app: &mut App, ui: &mut fluent::Ui<'_>, r| {
        let Some((x, y)) = ui.input.pointer else {
            return;
        };
        if !r.contains(x, y) {
            return;
        }
        let erase = app.media(page).tool == Tool::Erase;
        let radius = brush * r.w.max(r.h) * 0.5;
        let c = if erase { Color::rgb(0xFFFFFF) } else { Color { r: imgops::MASK_TINT[0], g: imgops::MASK_TINT[1], b: imgops::MASK_TINT[2], a: 255 } };
        ui.arc(x, y, radius + 1.0, 2.5, 0.0, TAU, Color::rgb(0x000000).with_alpha(0.5));
        ui.arc(x, y, radius, 1.5, 0.0, TAU, c);
        ui.repaint_after(0.05);
    })
    .absolute()
    .inset(0.0)
    .pass_through()
}

/// A press, drag or release on a painted canvas.
fn paint_event(app: &mut App, page: Page, ev: PointerEvent) {
    let brush = app.text_of(page).brush;
    let m = app.media(page);
    let erase = m.tool == Tool::Erase;
    let Some(p) = m.mask.as_mut() else { return };
    let (cx, cy) = ((ev.x - ev.rect.x) / ev.rect.w.max(1.0) * p.w as f32, (ev.y - ev.rect.y) / ev.rect.h.max(1.0) * p.h as f32);
    let r = (brush * p.w.max(p.h) as f32 * 0.5).max(0.5);
    let (w, h) = (p.w, p.h);
    let dab = |px: &mut Vec<u8>, x: f32, y: f32| imgops::dab_mask(px, w, h, x, y, r, if erase { 0 } else { 255 });
    let dirty = match ev.phase {
        Phase::Down => {
            p.undo.push(p.px.clone());
            if p.undo.len() > 30 {
                p.undo.remove(0);
            }
            p.last = Some((cx, cy));
            dab(&mut p.px, cx, cy)
        }
        Phase::Move => {
            let from = p.last.unwrap_or((cx, cy));
            if (from.0 - cx).abs() < 0.25 && (from.1 - cy).abs() < 0.25 {
                None
            } else {
                p.last = Some((cx, cy));
                let px = &mut p.px;
                imgops::stroke(from, (cx, cy), r, |x, y| dab(px, x, y))
            }
        }
        Phase::Up => {
            p.last = None;
            None
        }
    };
    if let Some(d) = dirty {
        let bytes = imgops::mask_overlay(&p.px, p.w, d);
        fluent::write_image(p.tex, d.0, d.1, d.2, d.3, bytes);
        p.version += 1;
    }
    repaint();
}

// ---------------------------------------------------------------- layout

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

fn layout_stage(app: &mut App, page: Page, room: (f32, f32)) -> E {
    let t = theme();
    let ratio = aspect_ratio(app);
    let (w, h) = fit((ratio * 1000.0, 1000.0), room.0.max(64.0), room.1.max(64.0));
    let boxes = app.text_of(page).layout;
    let selected = app.media(page).selected_box;
    let mut canvas = div().key(("korat-layout-canvas", page.key())).size(w, h).bg(canvas_ground()).radius(8.0).border(t.card_stroke).cursor(CursorKind::Crosshair).on_pointer(move |app: &mut App, ev| draw_box(app, page, ev));
    for (i, b) in boxes.iter().enumerate() {
        let c = label_color(&b.label);
        let on = selected == Some(i);
        let (bx, by, bw, bh) = (b.x0 * w, b.y0 * h, ((b.x1 - b.x0) * w).max(2.0), ((b.y1 - b.y0) * h).max(2.0));
        let title = if b.caption.trim().is_empty() { label_name(&b.label).to_owned() } else { format!("{} · {}", label_name(&b.label), b.caption.trim()) };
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
            .child(row().absolute().left(4.0).top(3.0).right(4.0).child(text(title).ty(FINE_STRONG).color(t.text_primary).ellipsis()).pass_through());
        if b.label == "text" && !b.text.is_empty() {
            el = el.child(text(format!("“{}”", b.text)).ty(CAPTION).color(t.text_secondary).absolute().left(4.0).bottom(3.0).right(4.0).ellipsis().pass_through());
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
    canvas
}

/// Dragging on the empty canvas draws a new box.
fn draw_box(app: &mut App, page: Page, ev: PointerEvent) {
    let nx = ((ev.x - ev.rect.x) / ev.rect.w.max(1.0)).clamp(0.0, 1.0);
    let ny = ((ev.y - ev.rect.y) / ev.rect.h.max(1.0)).clamp(0.0, 1.0);
    match ev.phase {
        Phase::Down => {
            let b = LayoutBox { label: "object".into(), x0: nx, y0: ny, x1: nx, y1: ny, ..LayoutBox::default() };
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
            app.save();
        }
    }
    repaint();
}

/// Moving a box (handle 0) or one of its corners.
fn move_box(app: &mut App, page: Page, index: usize, handle: u8, ev: PointerEvent, size: (f32, f32)) {
    match ev.phase {
        Phase::Down => {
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
            app.save();
        }
    }
    repaint();
}

// ---------------------------------------------------------------- the selected box

fn options(app: &mut App, page: Page) -> E {
    let text_ = app.text_of(page);
    let mut block = col().key(("korat-options", page.key())).w_full().shrink0().px(20.0).pb(10.0).gap(2.0);
    let sel = app.media(page).selected_box;
    match sel.and_then(|i| text_.layout.get(i).cloned().map(|b| (i, b))) {
        Some((i, b)) => block = block.child(box_editor(page, i, &b)),
        None => block = block.child(note("选中一个框可以改它的类型、描述和文字。")),
    }
    let meta = field::<App>(("korat-layout-meta", page.key()), text_.layout_meta.clone()).ty(CAPTION).on_change(move |app, v| app.text(page).layout_meta = v).on_blur(|app, _| app.save()).build();
    block.child(super::widgets::prow("meta 标签", Some("整体风格标签，逗号分隔".into()), meta))
}

fn box_editor(page: Page, i: usize, b: &LayoutBox) -> E {
    let t = theme();
    let labels = ["object", "character", "text"];
    let at = labels.iter().position(|l| *l == b.label).unwrap_or(0);
    let set = move |f: Box<dyn Fn(&mut LayoutBox, String)>| {
        move |app: &mut App, v: String| {
            if let Some(b) = app.text(page).layout.get_mut(i) {
                f(b, v);
            }
            repaint();
        }
    };
    let caption = field::<App>(("korat-box-caption", i), b.caption.clone()).ph("描述").ty(CAPTION).on_change(set(Box::new(|b, v| b.caption = v))).on_blur(|app, _| app.save()).build();
    let palette = field::<App>(("korat-box-palette", i), b.palette.clone()).ph("配色").ty(CAPTION).on_change(set(Box::new(|b, v| b.palette = v))).on_blur(|app, _| app.save()).build();
    let mut card = col().w_full().p(10.0).gap(6.0).radius(10.0).bg(t.card).border(t.card_stroke);
    card = card.child(
        row()
            .w_full()
            .gap(8.0)
            .items_center()
            .child(div().size(10.0, 10.0).radius(3.0).bg(label_color(&b.label)))
            .child(text(format!("框 {}", i + 1)).ty(CAPTION_STRONG).color(t.text_primary))
            .child(div().w(220.0).child(segmented("korat-box-label", &["物体", "人物", "文字"], at, move |app: &mut App, k| {
                if let Some(b) = app.text(page).layout.get_mut(i) {
                    b.label = labels[k].to_owned();
                }
                app.save();
                repaint();
            })))
            .child(spacer())
            .child(tool("korat-box-delete", "Trash2", "删除这个框", 26.0, 13.0).on_click(move |app: &mut App| {
                let text = app.text(page);
                if i < text.layout.len() {
                    text.layout.remove(i);
                }
                app.media(page).selected_box = None;
                app.save();
                repaint();
            })),
    );
    card = card.child(row().w_full().gap(8.0).child(div().flex1().min_w(0.0).child(caption)).child(div().w(200.0).child(palette)));
    if b.label == "text" {
        let words = field::<App>(("korat-box-text", i), b.text.clone()).ph("文字").ty(CAPTION).on_change(set(Box::new(|b, v| b.text = v))).on_blur(|app, _| app.save()).build();
        card = card.child(words);
    }
    card
}
