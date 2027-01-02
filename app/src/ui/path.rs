//! The path of a Text to Motion node, drawn on the ground as seen from above: the body starts in the middle and looks up the page; a press adds
//! a point, a drag moves one, a press on one takes it away.

use super::el::*;
use fluent::theme::*;
use fluent::ui::CursorKind;
use fluent::{Rect, rect};

use crate::app::App;
use crate::graph::{self, Node, Opens};

use super::painter;
use super::widgets::{E, canvas_ground};

/// Metres across the ground shown.
const ACROSS: f32 = 12.0;
const POINT_R: f32 = 8.0;

/// A place on a plane `side` wide, in metres: ahead is up, and its left is the body's.
fn key_of(n: &Node) -> Option<&'static str> {
    graph::def(n.op).opens(Opens::Path).map(|m| m.key)
}

fn path_at(n: &Node) -> Vec<[f32; 2]> {
    key_of(n).map(|k| graph::path_of(n, k)).unwrap_or_default()
}

fn set_path(app: &mut App, id: u64, l: &[[f32; 2]]) {
    if let Some(k) = app.graph.node(id).and_then(key_of) {
        graph::set_path(app, id, k, l);
    }
}

fn metres((x, y): (f32, f32), side: f32) -> [f32; 2] {
    let of = |v: f32| (0.5 - v / side) * ACROSS;
    [of(x), of(y)]
}

fn on_plane(p: [f32; 2], side: f32) -> (f32, f32) {
    let of = |v: f32| (0.5 - v / ACROSS) * side;
    (of(p[0]), of(p[1]))
}

fn near(path: &[[f32; 2]], at: (f32, f32), side: f32) -> Option<usize> {
    path.iter().rposition(|p| {
        let q = on_plane(*p, side);
        (q.0 - at.0).hypot(q.1 - at.1) <= POINT_R + 4.0
    })
}

/// What a press from `from` to `to` on the plane does.
pub fn place(app: &mut App, id: u64, from: (f32, f32), to: (f32, f32), side: f32) {
    let Some(mut path) = app.graph.node(id).map(path_at) else { return };
    let still = (from.0 - to.0).hypot(from.1 - to.1) < 4.0;
    match near(&path, from, side) {
        Some(i) if still => drop(path.remove(i)),
        Some(i) => path[i] = metres(to, side),
        None => path.push(metres(to, side)),
    }
    set_path(app, id, &path);
    graph::save(app);
    repaint();
}

pub fn painter(app: &mut App, id: u64) -> E {
    let t = theme();
    let Some((path, seconds)) = app.graph.node(id).map(|n| (path_at(n), n.params.get("seconds").and_then(serde_json::Value::as_f64).unwrap_or(5.0))) else { return col() };
    let key = "korat-path-stage";
    let side = rect_of(key).map_or(480.0, |r| (r.w - 32.0).min(r.h - 28.0)).max(120.0);
    let held = use_state("korat-path-held", || None::<((f32, f32), (f32, f32))>);
    // (a point being dragged is drawn where it is now)
    let mut seen = path.clone();
    if let Some((a, b)) = held.get()
        && let Some(i) = near(&path, a, side)
    {
        seen[i] = metres(b, side);
    }
    let long: f32 = std::iter::once([0.0, 0.0]).chain(seen.iter().copied()).collect::<Vec<_>>().windows(2).map(|w| (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1])).sum();
    let grab = held.clone();
    let plane = div()
        .key("korat-path-plane")
        .size(side, side)
        .bg(canvas_ground())
        .radius(6.0)
        .cursor(CursorKind::Crosshair)
        .on_pointer(move |app: &mut App, ev| {
            let at = ((ev.x - ev.rect.x).clamp(0.0, ev.rect.w), (ev.y - ev.rect.y).clamp(0.0, ev.rect.h));
            match ev.phase {
                Phase::Down => grab.set(Some((at, at))),
                Phase::Move => grab.set(grab.get().map(|(a, _)| (a, at))),
                Phase::Up => {
                    if let Some((a, _)) = grab.get() {
                        grab.set(None);
                        place(app, id, a, at, ev.rect.w.max(1.0));
                    }
                }
            }
            repaint();
        })
        .child(custom::<App>(move |_: &mut App, ui: &mut fluent::Ui<'_>, r| draw(ui, r, &seen)).absolute().inset(0.0).pass_through());
    // (how far, and how fast that is in the node's time)
    let told = text(format!("{long:.1} 米 · {:.1} 米/秒", f64::from(long) / seconds.max(0.1))).ty(CAPTION).color(t.text_secondary).tip("点击加点，拖动移动，点击已有的点删除");
    let clear = (!path.is_empty()).then(|| {
        painter::clear(move |app: &mut App| {
            set_path(app, id, &[]);
            graph::save(app);
        })
    });
    let bar = painter::bar(app, Vec::new(), None, Vec::new(), clear);
    painter::frame("korat-path", bar, painter::ground().key(key).row().center().child(plane), painter::foot(vec![told], None))
}

fn draw(ui: &mut fluent::Ui<'_>, r: Rect, path: &[[f32; 2]]) {
    let t = theme();
    let n = ACROSS as usize;
    for i in 1..n {
        let at = r.w * i as f32 / n as f32;
        let c = if i == n / 2 { t.text_tertiary.with_alpha(0.45) } else { t.divider };
        ui.fill(rect(r.x + at, r.y, 1.0, r.h), 0.0, c);
        ui.fill(rect(r.x, r.y + at, r.w, 1.0), 0.0, c);
    }
    // (how long a square is)
    let (one, y) = (r.w / n as f32, r.bottom() - 10.0);
    let c = t.text_tertiary;
    ui.fill(rect(r.x + 10.0, y, one, 1.0), 0.0, c);
    for x in [r.x + 10.0, r.x + 10.0 + one - 1.0] {
        ui.fill(rect(x, y - 4.0, 1.0, 5.0), 0.0, c);
    }
    ui.label(r.x + 14.0 + one, y - FINE.line * 0.7, &crate::i18n::tr("1 米"), &FINE, c);
    let points: Vec<(f32, f32)> = std::iter::once([0.0, 0.0]).chain(path.iter().copied()).map(|p| on_plane(p, r.w)).map(|(x, y)| (r.x + x, r.y + y)).collect();
    let line = Color::rgb(graph::marks::COLOURS[0]);
    for w in points.windows(2) {
        ui.line(w[0].0, w[0].1, w[1].0, w[1].1, 2.5, line);
    }
    let mut disc = |(x, y): (f32, f32), s: f32, c| ui.fill(rect(x - s, y - s, s * 2.0, s * 2.0), s, c);
    let white = Color::rgb(0xFFFFFF);
    for (i, p) in points.iter().enumerate() {
        disc(*p, POINT_R + 1.5, if i == 0 { line } else { white });
        disc(*p, POINT_R, if i == 0 { white } else { line });
    }
    // (which way the body looks at first)
    let (x, y) = points[0];
    let (l, u) = (POINT_R * 0.5, POINT_R * 0.35);
    ui.line(x - l, y + u, x, y - l, 2.0, line);
    ui.line(x, y - l, x + l, y + u, 2.0, line);
}
