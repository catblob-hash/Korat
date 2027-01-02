//! The canvas under fingers (`phone`). It is painted as under a pointer; what a touch means is told here, and all that is set is set in the
//! panel of what was touched, not on the node: a row of a node is half as high as a fingertip.
//!
//! One finger moves the view, wherever it lies, two zoom it. A tap picks what is under it. Something held is picked up: a node moves, a slot pulls a
//! wire. A wire has a way without pulling, too: a slot tapped waits for its other end ([`Held::Waits`]), the slots that take it stand out, and the
//! view can be moved to where they are.

use super::*;
use crate::graph::{Arrange, GROUP_COLORS};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
enum Held {
    #[default]
    Nothing,
    /// A slot was tapped: its wire waits for the other end.
    Waits,
    /// Something is under the finger, which is here (window).
    Pulled((f32, f32)),
}

thread_local! {
    static HELD: Cell<Held> = const { Cell::new(Held::Nothing) };
    /// What lies over the canvas: how much of its top and its foot is not seen.
    static COVERED: Cell<(f32, f32)> = const { Cell::new((0.0, 0.0)) };
    /// And of its end, where a panel is at the side.
    static SIDE: Cell<f32> = const { Cell::new(0.0) };
}

/// How far from a slot's dot a finger is on it, on screen. (Dots of one side are 20 apart at 100 %: the nearest is meant.)
const REACH: f32 = 20.0;
/// Below this zoom the dots are too close to each other to be meant.
const SLOTS_FROM: f32 = 0.45;

/// The canvas alone: its painters, with nothing on it that is pressed.
pub fn alone(app: &mut App) -> E {
    let mut canvas = drawn(app, div().key(GRAPH_CANVAS).w_full().h_full().clip().bg(palette().ground));
    if app.graph.zoom < SLOTS_FROM {
        canvas = canvas.child(custom::<App>(names).absolute().inset(0.0).pass_through());
    }
    div().key("korat-graph").w_full().h_full().child(canvas)
}

/// A name written on a node from afar.
const NAME: TypeStyle = TypeStyle { size: 10.5, line: 13.0, ..BODY_SMALL_STRONG };

/// From afar the nodes have no words on them, and a phone shows a workflow from afar most of the time: their names, as large as can be read whatever
/// the zoom. One that shows a picture has it over the picture, if there is room.
fn names(app: &mut App, ui: &mut Ui<'_>, r: Rect) {
    let app: &App = app;
    let (g, p) = (&app.graph, palette());
    let (z, sc) = (g.zoom, screen(g, r));
    let on = |gm: &graph::Geom| {
        let (x, y) = sc((gm.x, gm.y));
        rect(x, y, gm.w * z, gm.h * z)
    };
    // (in the order they are drawn: what lies under another has no name)
    let mut all: Vec<(Rect, Rect, String, bool)> = Vec::new();
    for n in g.nodes.iter().filter(|n| n.pack == g.view) {
        let gm = geom(n);
        let s = on(&gm);
        let mut room = s;
        if let Some(q) = gm.preview.filter(|_| !n.images.is_empty() || graph::cell_count(n) > 0 || on_its_way(app, n).is_some()) {
            room.h = sc((q.x, q.y)).1 - s.y;
        }
        all.push((s, room, n.name().to_string(), g.is_bypassed(n.id)));
    }
    for k in g.packs.iter().filter(|k| k.parent == g.view) {
        let s = on(&pack_geom(k));
        all.push((s, s, k.name().to_string(), g.pack_bypassed(k.id)));
    }
    ui.with_clip(r, |ui| {
        for (i, (s, room, name, pale)) in all.iter().enumerate() {
            let wide = s.w - 4.0;
            if wide < 20.0 || room.h < NAME.line || !s.intersects(&r) || all[i + 1..].iter().any(|o| o.0.intersects(s)) {
                continue;
            }
            let lines = broken(ui, &tx(name), wide, (room.h / NAME.line) as usize);
            let mut y = room.y + (room.h - lines.len() as f32 * NAME.line) * 0.5;
            for l in lines.iter() {
                ui.label_centered(rect(s.x, y, s.w, NAME.line), l, &NAME, if *pale { p.dim } else { p.text });
                y += NAME.line;
            }
        }
    });
}

/// A name in lines no wider than this, three at most: between words where it has some, the last one cut.
fn broken(ui: &mut Ui<'_>, name: &str, wide: f32, most: usize) -> Rc<[String]> {
    type Lines = std::collections::HashMap<(String, u32, usize), Rc<[String]>>;
    thread_local! {
        static HAD: RefCell<Lines> = RefCell::default();
    }
    let most = most.clamp(1, 3);
    // (by whole points: a zoom goes through every width there is)
    let wide = wide.floor();
    let key = (name.to_owned(), wide as u32, most);
    if let Some(had) = HAD.with_borrow(|h| h.get(&key).cloned()) {
        return had;
    }
    let mut lines: Vec<String> = Vec::new();
    let mut rest = name.trim();
    while !rest.is_empty() && lines.len() < most {
        let last = lines.len() + 1 == most;
        let mut end = 0;
        for (i, c) in rest.char_indices() {
            let to = i + c.len_utf8();
            if ui.measure(&rest[..to], &NAME) > wide {
                break;
            }
            end = to;
        }
        if end == rest.len() || (last && end == 0) {
            lines.push(rest.to_owned());
            break;
        }
        if last {
            // (room for the dots)
            let mut cut = rest[..end].to_owned();
            while !cut.is_empty() && ui.measure(&format!("{cut}…"), &NAME) > wide {
                cut.pop();
            }
            lines.push(format!("{}…", cut.trim_end()));
            break;
        }
        let ascii = |s: &str, back: bool| if back { s.chars().next_back() } else { s.chars().next() }.is_some_and(|c| c.is_ascii_alphanumeric());
        // (not within a word, unless it is wider than a line)
        if ascii(&rest[..end], true) && ascii(&rest[end..], false) {
            end = rest[..end].rfind(|c: char| !c.is_ascii_alphanumeric()).map_or(end, |i| i + rest[i..].chars().next().map_or(1, char::len_utf8));
        }
        // (nor before what only closes)
        if rest[end..].starts_with(['）', ')', '」', '】', '》', '，', '。', '、', ':', '：']) {
            end = rest[..end].char_indices().next_back().map_or(end, |c| c.0);
        }
        let end = end.max(rest.chars().next().map_or(1, char::len_utf8));
        lines.push(rest[..end].trim().to_owned());
        rest = rest[end..].trim_start();
    }
    let lines: Rc<[String]> = lines.into();
    HAD.with_borrow_mut(|h| {
        if h.len() > 4000 {
            h.clear();
        }
        h.insert(key, lines.clone());
    });
    lines
}

/// What a node is for, without what only a mouse and a keyboard do on it.
fn about(d: &graph::Def) -> String {
    const DESK: [&str; 7] = ["拖进来", "⌘", "双击", "drag ", "Drag ", "ouble-click", "ight-click"];
    let all = crate::phone::tr(d.blurb);
    let mut kept = String::new();
    // (sentence by sentence, each with the mark it ends in)
    for part in all.split_inclusive(['。', '；', ';']).flat_map(|p| p.split_inclusive(". ")) {
        if !DESK.iter().any(|w| part.contains(w)) {
            kept.push_str(part);
        }
    }
    kept.trim_end_matches(['；', ';', ' ']).to_owned()
}

/// Where the finger is, for the box it pulls around things.
pub fn finger(app: &App) -> Option<(f32, f32)> {
    match (HELD.get(), app.graph.drag) {
        (Held::Pulled(at), Drag::Box { .. }) => Some(at),
        _ => None,
    }
}

pub fn covered(top: f32, foot: f32, side: f32) {
    COVERED.set((top, foot));
    SIDE.set(side);
}

/// How wide the canvas is that is seen, of this much.
pub fn seen(wide: f32) -> f32 {
    (wide - SIDE.get()).max(wide * 0.3)
}

/// Whether a slot tapped waits for the other end of its wire.
pub fn waits(app: &App) -> bool {
    HELD.get() == Held::Waits && matches!(app.graph.drag, Drag::Wire { .. })
}

// ---------------------------------------------------------------- the view

/// The loose end of a waiting wire stays at its slot, wherever that goes.
fn keep_waiting(app: &mut App) {
    if !waits(app) {
        return;
    }
    let g = &mut app.graph;
    if let Drag::Wire { from, to, .. } = g.drag {
        let at = from.and_then(|s| g.out_at(s)).or_else(|| to.and_then(|s| g.in_at(s)));
        match at {
            Some((x, y)) => g.drag = Drag::Wire { from, to, at: (g.pan.0 + x * g.zoom, g.pan.1 + y * g.zoom), snap: None },
            None => forget(app),
        }
    }
}

pub fn pan(app: &mut App, dx: f32, dy: f32) {
    let g = &mut app.graph;
    g.pan = (g.pan.0 + dx, g.pan.1 + dy);
    if let Held::Pulled(at) = HELD.get() {
        // (what is held stays under the finger, over a view that moves)
        g.press = (g.press.0 + dx, g.press.1 + dy);
        follow(app, at);
    }
    keep_waiting(app);
}

/// The zoom `k` times what it is, about a point of the window. Past its ends it gives way a little ([`zoom_ends`] brings it back).
pub fn zoom(app: &mut App, k: f32, x: f32, y: f32) {
    let g = &mut app.graph;
    let to = (g.zoom * k).clamp(ZOOM_MIN * 0.7, ZOOM_MAX * 1.25);
    zoom_about(g, to, (x, y));
    keep_waiting(app);
}

/// The fingers are off: the zoom it settles at, when that is another (its ends, and 100 % where it is near it: words are sharpest there).
pub fn zoom_ends(app: &App) -> Option<f32> {
    let z = app.graph.zoom;
    let to = if (z - 1.0).abs() < 0.04 { 1.0 } else { z.clamp(ZOOM_MIN, ZOOM_MAX) };
    (to != z).then_some(to)
}

/// Where the view has to go to for all of it to be seen, or what is at `(x, y)` at 100 %: (pan, zoom). It is the interface that moves it there.
pub fn whole(app: &App, w: f32, h: f32) -> ((f32, f32), f32) {
    let (top, foot) = COVERED.get();
    let all: Vec<Rect> = app.graph.visible().into_iter().chain([IO_IN, IO_OUT]).filter_map(|id| app.graph.item_rect(id)).collect();
    let Some(first) = all.first().copied() else { return ((w * 0.5 - 140.0, top + 40.0), 1.0) };
    let r = all.iter().fold(first, |a, b| {
        let (x, y) = (a.x.min(b.x), a.y.min(b.y));
        rect(x, y, a.right().max(b.right()) - x, a.bottom().max(b.bottom()) - y)
    });
    let (room, pad) = ((h - top - foot).max(80.0), 16.0);
    let z = ((w - pad * 2.0) / r.w.max(1.0)).min((room - pad * 2.0) / r.h.max(1.0)).clamp(ZOOM_MIN, 1.0);
    (((w - r.w * z) * 0.5 - r.x * z, top + (room - r.h * z) * 0.5 - r.y * z), z)
}

/// The same for one thing: its middle in the middle of what is seen, its top where it is higher than that; at a zoom it can be read at.
pub fn at_item(app: &App, id: u64, w: f32, h: f32) -> Option<((f32, f32), f32)> {
    let (top, foot) = COVERED.get();
    let r = app.graph.item_rect(id)?;
    let room = (h - top - foot).max(80.0);
    let z = app.graph.zoom.clamp(0.7, ((w - 24.0) / r.w.max(1.0)).clamp(0.7, 1.4));
    let y = if r.h * z > room - 24.0 { top + 12.0 - r.y * z } else { top + (room - r.h * z) * 0.5 - r.y * z };
    Some((((w - r.w * z) * 0.5 - r.x * z, y), z))
}

/// How far the view has to move for a thing to be in sight, as little as does it. None: it is.
pub fn into_sight(app: &App, id: u64, w: f32, h: f32) -> Option<(f32, f32)> {
    let (top, foot) = COVERED.get();
    let (g, r) = (&app.graph, app.graph.item_rect(id)?);
    let z = g.zoom;
    let (x, y, rw, rh) = (g.pan.0 + r.x * z, g.pan.1 + r.y * z, r.w * z, r.h * z);
    let by = |at: f32, size: f32, low: f32, high: f32| {
        let (low, high) = (low + 12.0, high - 12.0);
        // (larger than what is seen: its beginning)
        if size > high - low || at < low { low - at } else { (high - (at + size)).min(0.0) }
    };
    let d = (by(x, rw, 0.0, w), by(y, rh, top, h - foot));
    (d != (0.0, 0.0)).then_some(d)
}

// ---------------------------------------------------------------- what is there

/// The slot nearest to a point of the canvas, within a finger's reach.
fn slot_near(g: &Graph, gx: f32, gy: f32) -> Option<Hit> {
    if g.zoom < SLOTS_FROM {
        return None;
    }
    let most = REACH / g.zoom;
    let mut best: Option<(f32, Hit)> = None;
    let mut look = |at: (f32, f32), hit: Hit| {
        // (a dot's row is as high as it is far to the next: sideways there is room)
        let d = ((at.0 - gx) * 0.8).hypot(at.1 - gy);
        if d <= most && best.is_none_or(|(b, _)| d < b) {
            best = Some((d, hit));
        }
    };
    let over = g.hit(gx, gy, 0.0).node();
    for id in g.visible() {
        // (not one of a node under another)
        if over.is_some_and(|o| o != id && g.group(o).is_none()) {
            continue;
        }
        if let Some(n) = g.node(id).filter(|n| !n.collapsed) {
            let gm = geom(n);
            gm.inputs.iter().enumerate().filter(|(i, q)| !q.0.is_nan() && !n.idle_socket(*i)).for_each(|(i, q)| look(*q, Hit::Input(id, i)));
            gm.outputs.iter().enumerate().filter(|(_, q)| !q.0.is_nan()).for_each(|(o, q)| look(*q, Hit::Output(id, o)));
        } else if let Some(p) = g.pack(id) {
            let gm = pack_geom(p);
            gm.inputs.iter().enumerate().for_each(|(i, q)| look(*q, Hit::Input(id, i)));
            gm.outputs.iter().enumerate().for_each(|(o, q)| look(*q, Hit::Output(id, o)));
        }
    }
    best.map(|b| b.1)
}

fn at(app: &App, x: f32, y: f32) -> (Hit, (f32, f32)) {
    let g = &app.graph;
    let (gx, gy) = g.to_canvas((0.0, 0.0), x, y);
    let hit = slot_near(g, gx, gy).unwrap_or_else(|| match g.hit(gx, gy, 0.0) {
        // (edges are for a pointer: under a finger they are the thing itself)
        Hit::Resize(id, _) if g.group(id).is_none() => Hit::Node(id),
        Hit::Resize(..) => Hit::Empty,
        h => h,
    });
    (hit, (gx, gy))
}

/// What the interface is told of a touch.
fn told(app: &App, hit: Hit) -> Value {
    let g = &app.graph;
    match hit {
        Hit::Empty => json!({"on": "ground"}),
        Hit::Io(out, k) => json!({"on": "io", "out": out, "k": k}),
        Hit::Input(id, k) | Hit::Output(id, k) => json!({"on": "slot", "id": id, "out": matches!(hit, Hit::Output(..)), "k": k}),
        Hit::Group(id) => json!({"on": "group", "id": id}),
        Hit::Title(IO_IN | IO_OUT) | Hit::Node(IO_IN | IO_OUT) => json!({"on": "ground"}),
        _ => {
            let id = hit.node().unwrap_or(0);
            let key = match (hit, g.node(id)) {
                (Hit::Widget(_, i, _) | Hit::Lora(_, i, ..), Some(n)) => def(n.op).widgets[i].key(),
                _ => "",
            };
            let cell = if let Hit::Cell(_, k) = hit { Some(k) } else { None };
            json!({"on": if g.pack(id).is_some() { "pack" } else { "node" }, "id": id, "key": key, "cell": cell})
        }
    }
}

// ---------------------------------------------------------------- a tap

/// A tap: picks what is there. With `many` (things are being chosen) it goes in or out of what is.
pub fn tap(app: &mut App, x: f32, y: f32, many: bool) -> Value {
    if waits(app) {
        return end_of_wire(app, x, y);
    }
    let (hit, _) = at(app, x, y);
    let what = told(app, hit);
    match hit {
        _ if many => {
            if let Some(id) = hit.node().filter(|id| !matches!(*id, IO_IN | IO_OUT)) {
                app.graph.toggle(id);
            }
        }
        Hit::Empty => app.graph.sel.clear(),
        Hit::Input(id, k) | Hit::Output(id, k) => {
            let out = matches!(hit, Hit::Output(..));
            let slot = if out { app.graph.real_out(id, k) } else { app.graph.real_in(id, k) };
            if let Some(slot) = slot {
                app.graph.select(id);
                wait_for(app, slot, out);
            }
        }
        _ => {
            if let Some(id) = hit.node().filter(|id| !matches!(*id, IO_IN | IO_OUT)) {
                app.graph.select(id);
                app.graph.raise(id);
            }
        }
    }
    repaint();
    what
}

/// A slot's wire waits for its other end.
pub fn wait_for(app: &mut App, slot: (u64, usize), out: bool) {
    let (from, to) = if out { (Some(slot), None) } else { (None, Some(slot)) };
    app.graph.drag = Drag::Wire { from, to, at: (0.0, 0.0), snap: None };
    HELD.set(Held::Waits);
    keep_waiting(app);
    repaint();
}

fn end_of_wire(app: &mut App, x: f32, y: f32) -> Value {
    let Drag::Wire { from, to, .. } = app.graph.drag else { return Value::Null };
    let (hit, (gx, gy)) = at(app, x, y);
    // (a slot under the finger is meant, if it takes the wire; else the best one of what is there)
    let near = match hit {
        Hit::Input(id, k) if from.is_some() => Some((id, k)),
        Hit::Output(id, k) if to.is_some() => Some((id, k)),
        _ => None,
    };
    let at = near.and_then(|(id, k)| packs::slot_pos(&app.graph, id, k, from.is_some())).unwrap_or((gx, gy));
    let snap = if hit == Hit::Empty { None } else { wire_snap(&app.graph, from, to, at) };
    if hit == Hit::Empty {
        forget(app);
        return json!({"on": "ground"});
    }
    let same = hit.node().is_some_and(|h| from.or(to).and_then(|s| app.graph.repr(s.0)) == Some(h));
    if same {
        // (its own node: called off, or another of its slots)
        forget(app);
        return if matches!(hit, Hit::Input(..) | Hit::Output(..)) { tap(app, x, y, false) } else { json!({"on": "ground"}) };
    }
    app.graph.drag = Drag::None;
    HELD.set(Held::Nothing);
    app.graph.press = (x, y);
    drop_wire(app, from, to, snap, at, (x, y));
    repaint();
    json!({"on": "wired", "ok": snap.is_some()})
}

/// What was held or waited for is let go of, and nothing comes of it.
pub fn forget(app: &mut App) {
    let (g, was) = (&mut app.graph, HELD.replace(Held::Nothing));
    if let (Held::Pulled(_), Drag::Move { id, start }) = (was, g.drag) {
        g.set_item_pos(id, start.0, start.1);
        for (m, x, y) in std::mem::take(&mut g.moving) {
            g.set_item_pos(m, x, y);
        }
    }
    g.drag = Drag::None;
    g.moving.clear();
    g.search = None;
    repaint();
}

// ---------------------------------------------------------------- a hold, and what is pulled

/// A finger that rests: picks up what is under it. On the ground nothing is; there the interface has a menu.
pub fn hold(app: &mut App, x: f32, y: f32) -> Value {
    forget(app);
    let (hit, _) = at(app, x, y);
    let what = told(app, hit);
    app.graph.press = (x, y);
    let drag = match hit {
        Hit::Output(id, o) => app.graph.real_out(id, o).map(|src| Drag::Wire { from: Some(src), to: None, at: (x, y), snap: None }),
        Hit::Input(id, i) => app.graph.real_in(id, i).map(|slot| match app.graph.input_of(slot.0, slot.1) {
            // (a wired input: its wire comes off, to go elsewhere)
            Some(src) if app.graph.repr(src.0).is_some() => {
                app.graph.disconnect(slot.0, slot.1);
                Drag::Wire { from: Some(src), to: None, at: (x, y), snap: None }
            }
            _ => Drag::Wire { from: None, to: Some(slot), at: (x, y), snap: None },
        }),
        _ => hit.node().filter(|id| !matches!(*id, IO_IN | IO_OUT)).map(|id| {
            if !app.graph.is_sel(id) {
                app.graph.select(id);
            }
            app.graph.raise(id);
            app.graph.start_move(id);
            Drag::Move { id, start: app.graph.item_pos(id).unwrap_or_default() }
        }),
    };
    if let Some(d) = drag {
        app.graph.drag = d;
        HELD.set(Held::Pulled((x, y)));
    }
    repaint();
    what
}

/// A box is begun, to choose what is in it (while things are being chosen).
pub fn begin_box(app: &mut App, x: f32, y: f32) {
    app.graph.press = (x, y);
    app.graph.drag = Drag::Box { add: true };
    HELD.set(Held::Pulled((x, y)));
}

/// The corner a node, a pack or a group is resized by follows the finger.
pub fn begin_resize(app: &mut App, id: u64, x: f32, y: f32) {
    if let Some(q) = app.graph.item_rect(id) {
        app.graph.press = (x, y);
        app.graph.drag = Drag::Resize { id, start: (q.x, q.y, q.w, q.h), edges: R | B };
        HELD.set(Held::Pulled((x, y)));
    }
}

/// The finger is at `(x, y)`. Answers whether what it pulls would go in there now (for the tick that says so).
pub fn pull(app: &mut App, x: f32, y: f32) -> bool {
    if !matches!(HELD.get(), Held::Pulled(_)) {
        return false;
    }
    HELD.set(Held::Pulled((x, y)));
    follow(app, (x, y));
    matches!(app.graph.drag, Drag::Wire { snap: Some(_), .. })
}

/// The finger is off. `search`: a wire was let go over the ground, for a node to be made there.
pub fn let_go(app: &mut App, x: f32, y: f32) -> Value {
    if !matches!(HELD.replace(Held::Nothing), Held::Pulled(_)) {
        return Value::Null;
    }
    let (gx, gy) = app.graph.to_canvas((0.0, 0.0), x, y);
    let press = app.graph.press;
    let still = (x - press.0).hypot(y - press.1) < 6.0;
    let what = match std::mem::take(&mut app.graph.drag) {
        Drag::Wire { from, to, snap, .. } => {
            // (held and not pulled anywhere: as if tapped)
            if still {
                if let Some(s) = from.or(to) {
                    wait_for(app, s, from.is_some());
                }
                return json!({"did": "waits"});
            }
            drop_wire(app, from, to, snap, (gx, gy), (x, y));
            // (a wire that came off and went nowhere is off)
            graph::save(app);
            json!({"did": if app.graph.search.is_some() { "search" } else { "wire" }})
        }
        Drag::Move { .. } => {
            app.graph.moving.clear();
            if !still {
                graph::save(app);
            }
            json!({"did": if still { "menu" } else { "move" }})
        }
        Drag::Resize { .. } => {
            graph::save(app);
            json!({"did": "move"})
        }
        Drag::Box { add } => {
            let (ax, ay) = app.graph.to_canvas((0.0, 0.0), press.0, press.1);
            app.graph.box_select(rect(ax.min(gx), ay.min(gy), (ax - gx).abs(), (ay - gy).abs()), add);
            json!({"did": "box"})
        }
        _ => Value::Null,
    };
    repaint();
    what
}

// ---------------------------------------------------------------- nodes to add

fn listed(d: &'static graph::Def) -> Value {
    let color = d.outputs.first().or(d.inputs.first()).map(|sd| ty_color(sd.ty));
    json!({"key": d.op.key(), "title": crate::phone::tr(d.title), "cat": crate::i18n::heading(d.cat), "about": about(d), "icon": d.icon, "color": color.map(crate::phone::color), "maker": graph::n_api::maker(d.op)})
}

/// The loose wire a node is looked for (`search`), or the one that waits.
fn loose(app: &App) -> Option<Search> {
    let Drag::Wire { from, to, at, .. } = app.graph.drag else { return app.graph.search };
    let (gx, gy) = app.graph.to_canvas((0.0, 0.0), at.0, at.1);
    Some(Search { x: at.0, y: at.1, gx, gy, from, to })
}

/// The kinds there are, in the order of their categories; for words typed or a loose wire those that answer it, the likeliest first.
pub fn kinds(app: &App, q: &str, wire: bool) -> Value {
    let s = loose(app).filter(|_| wire);
    if q.trim().is_empty() && s.is_none() {
        let cats = &graph::library::active().categories;
        let mut all: Vec<_> = graph::offered().collect();
        all.sort_by_key(|d| cats.iter().position(|c| *c == graph::category_of(d.cat).unwrap_or(d.cat)).unwrap_or(usize::MAX));
        return all.into_iter().map(listed).collect();
    }
    let s = s.unwrap_or(Search { x: 0.0, y: 0.0, gx: 0.0, gy: 0.0, from: None, to: None });
    found_most(app, q, &s, 60).into_iter().map(|op| listed(def(op))).collect()
}

/// Adds one: at a point of the window, else in the middle of what is seen. With a loose wire it takes that.
pub fn add(app: &mut App, op: Op, spot: Option<(f32, f32)>, wire: bool, (w, h): (f32, f32)) -> u64 {
    let s = loose(app).filter(|_| wire);
    HELD.set(Held::Nothing);
    app.graph.drag = Drag::None;
    let g = &app.graph;
    match s {
        // (a wire that waited has its end at its slot: the node goes beside that one, clear of it)
        Some(mut s) => {
            if app.graph.search.is_none() {
                if let Some(r) = s.from.or(s.to).and_then(|(n, _)| g.repr(n)).and_then(|id| g.item_rect(id)) {
                    s.gx = if s.from.is_some() { r.right() + 60.0 } else { r.x - 60.0 };
                }
                s.gy = clear_of(g, if s.from.is_some() { s.gx } else { s.gx - def(op).width }, s.gy, def(op).width);
            }
            add_searched(app, op, s);
            app.graph.sel.last().copied().unwrap_or(0)
        }
        None => {
            let (top, foot) = COVERED.get();
            let (x, y) = spot.unwrap_or((w * 0.5, top + (h - top - foot) * 0.35));
            let (gx, gy) = g.to_canvas((0.0, 0.0), x, y);
            let gx = gx - def(op).width * 0.5;
            let gy = clear_of(g, gx, gy, def(op).width);
            graph::add_node(app, op, Some((gx, gy)))
        }
    }
}

/// How far down a node `w` wide at `(x, y)` has to go so as not to begin on another.
fn clear_of(g: &Graph, x: f32, y: f32, w: f32) -> f32 {
    let mut y = y;
    let all: Vec<Rect> = g.visible().into_iter().filter(|id| g.group(*id).is_none()).filter_map(|id| g.item_rect(id)).collect();
    for _ in 0..32 {
        let head = rect(x, y, w, 120.0);
        match all.iter().filter(|r| r.intersects(&head)).map(Rect::bottom).max_by(f32::total_cmp) {
            Some(foot) => y = foot + 24.0,
            None => break,
        }
    }
    y
}

// ---------------------------------------------------------------- what a slot can be wired to

/// What goes into a slot of a node, or takes what comes out of it: of the nodes in view, the nearest first.
pub fn partners(app: &App, (id, k): (u64, usize), out: bool) -> Value {
    let g = &app.graph;
    let middle = |id: u64| g.repr(id).and_then(|i| g.item_rect(i)).map_or((0.0, 0.0), |r| (r.x + r.w * 0.5, r.y + r.h * 0.5));
    let here = middle(id);
    let mut all: Vec<(f32, Value)> = Vec::new();
    for n in g.nodes.iter().filter(|n| n.id != id && g.repr(n.id).is_some()) {
        let (d, there) = (def(n.op), middle(n.id));
        let far = (there.0 - here.0).hypot(there.1 - here.1);
        let slots = if out { &d.inputs } else { &d.outputs };
        for (i, s) in slots.iter().enumerate() {
            let (shows, fits, on) = if out {
                let fits = g.out_kinds((id, k)).is_some_and(|q| q.go_into(s)) && !g.rings(id, n.id);
                (n.shows_input(i), fits, g.input_of(n.id, i) == Some((id, k)))
            } else {
                let fits = g.in_slot((id, k)).is_some_and(|q| g.out_kinds((n.id, i)).is_some_and(|o| o.go_into(q))) && !g.rings(n.id, id);
                (n.shows_output(i), fits, g.input_of(id, k) == Some((n.id, i)))
            };
            if shows && fits {
                let ty = if out { s.ty } else { g.out_ty((n.id, i)).unwrap_or(s.ty) };
                // (an option's socket is a long shot beside an input of its own)
                let far = far + if out && s.widget.is_some() { 1e6 } else { 0.0 };
                all.push((far, json!({"node": n.id, "k": i, "title": crate::phone::tr(&n.name()), "slot": slot_words(g, n, i, !out, s), "color": crate::phone::color(ty_color(ty)), "on": on})));
            }
        }
    }
    all.sort_by(|a, b| a.0.total_cmp(&b.0));
    all.into_iter().map(|a| a.1).collect()
}

// ---------------------------------------------------------------- what is told of a node

fn hex(c: Color) -> String {
    crate::phone::color(c)
}

fn end_of(g: &Graph, (id, k): (u64, usize), out: bool) -> Value {
    let Some(n) = g.node(id) else { return Value::Null };
    let d = def(n.op);
    let s = if out { d.outputs.get(k) } else { d.inputs.get(k) };
    json!({"node": id, "k": k, "title": crate::phone::tr(&n.name()), "slot": s.map(|s| slot_words(g, n, k, out, s))})
}

fn state_words(s: &State) -> &'static str {
    match s {
        State::Idle => "idle",
        State::Waiting => "waiting",
        State::Running => "running",
        State::Done => "done",
        State::Cached => "kept",
        State::Failed(_) => "failed",
    }
}

/// An option as the panel has it.
fn option(app: &App, n: &Node, w: &W) -> Value {
    let g = &app.graph;
    let d = def(n.op);
    let key = w.key();
    let v = n.params.get(key).cloned().unwrap_or(Value::Null);
    let more = d.more(key);
    let mut o = json!({"key": key, "name": &*label_of(n, w)});
    if n.widget_wired(key) {
        let port = graph::widget_input(n.op, key);
        o["wired"] = port.and_then(|p| Some((p, g.input_of(n.id, p)?))).map_or(Value::Null, |(p, s)| {
            let mut e = end_of(g, s, true);
            (e["port"], e["words"]) = (json!(p), json!(wired_words(g, n, key)));
            e["color"] = json!(hex(ty_color(g.shown_in((n.id, p)))));
            e
        });
    } else if let Some(p) = graph::widget_input(n.op, key) {
        o["port"] = json!(p);
    }
    let rest = at_rest(n, w);
    match w {
        W::Text { multiline, .. } => {
            (o["kind"], o["lines"], o["value"]) = (json!("text"), json!(multiline), json!(n.text(key)));
            o["hint"] = json!(rest.or_else(|| more.map(|m| m.form.to_owned()).filter(|f| !f.is_empty())).unwrap_or_else(|| if *multiline { placeholder(n, w) } else { String::new() }));
        }
        W::Int { min, max, step, .. } | W::Float { min, max, step, .. } => {
            (o["kind"], o["whole"], o["value"]) = (json!("number"), json!(matches!(w, W::Int { .. })), v.clone());
            (o["shown"], o["min"], o["max"], o["step"]) = (json!(shown_value(w, Some(&v))), json!(min), json!(max), json!(step));
            o["hint"] = json!(rest);
            if graph::has_dice(w) {
                o["dice"] = json!(n.seed_random());
            }
        }
        W::Combo { src, .. } => {
            let shown = graph::combo_text(app, n, w);
            o["kind"] = json!("choice");
            o["value"] = json!(n.text(key));
            o["shown"] = json!(if *src == Src::Keys { shown } else { crate::phone::tr(&shown) });
            o["unset"] = json!(v.as_str().is_none_or(|v| v.is_empty() || v == "自动"));
            o["trouble"] = json!(if *src == Src::Keys { graph::n_api::trouble(app, n).map(|t| crate::phone::tr(&t)) } else { None });
            o["from"] = json!(match src {
                Src::Inputs(kind) => format!("inputs:{kind}"),
                Src::Keys => "keys".into(),
                _ if more.is_some_and(|m| !m.lists.is_empty()) => "models".into(),
                _ => String::new(),
            });
        }
        W::Toggle { .. } => (o["kind"], o["value"]) = (json!("toggle"), json!(n.flag(key))),
        W::Color { .. } => (o["kind"], o["value"], o["hint"]) = (json!("color"), json!(n.text(key)), json!(rest)),
        W::Button { .. } => {
            (o["kind"], o["name"]) = (json!("button"), json!(crate::phone::tr(&graph::button_label(n, w))));
            o["opens"] = json!(match more.and_then(|m| m.opens) {
                Some(Opens::Upload) => "upload",
                Some(Opens::Layout) => "layout",
                Some(Opens::Regions) => "regions",
                Some(Opens::Marks) => "marks",
                Some(Opens::Path) => "path",
                Some(Opens::Request) => "request",
                Some(Opens::Loras) => "loras",
                Some(Opens::Link) => "link",
                Some(Opens::Site) => "site",
                Some(Opens::Rest) => "rest",
                Some(Opens::Precision) => "precision",
                Some(Opens::Pick) => "pick",
                Some(Opens::Address | Opens::McpAddress) => "address",
                None => "",
            });
            if key == graph::REST {
                o["value"] = json!(n.rest_open());
            }
        }
        W::Loras { .. } => {
            o["kind"] = json!("loras");
            let label = |f: &str| if f.is_empty() { "—".to_owned() } else { graph::file_label(f).trim_end_matches(".safetensors").to_owned() };
            o["rows"] = n.loras().iter().map(|(f, s)| json!({"file": f, "name": label(f), "strength": s})).collect();
        }
    }
    o
}

/// All of a node, for its panel.
pub fn told_of(app: &App, id: u64) -> Value {
    let g = &app.graph;
    if let Some(p) = g.pack(id) {
        let inner = g.under(id).len();
        return json!({"id": id, "kind": "pack", "title": p.name(), "own": p.title, "count": inner, "bypassed": g.all_bypassed(&[id])});
    }
    if let Some(q) = g.group(id) {
        let colors: Vec<Value> = GROUP_COLORS.iter().map(|(name, c)| json!({"name": crate::phone::tr(name), "color": hex(Color::rgb(*c))})).collect();
        return json!({"id": id, "kind": "group", "title": q.name(), "own": q.title, "color": q.color, "colors": colors, "count": g.group_members(id).len(), "bypassed": g.all_bypassed(&[id])});
    }
    let Some(n) = g.node(id) else { return Value::Null };
    let d = def(n.op);
    let gm = if n.collapsed { None } else { Some(geom(n)) };
    // (a collapsed node has no rows to go by: its panel has them all the same)
    let shown: Vec<usize> = match &gm {
        Some(gm) => gm.widgets.iter().map(|w| w.0).collect(),
        None => (0..d.widgets.len()).filter(|i| n.shows_widget(d.widgets[*i].key()) && !n.tucks(&d.widgets[*i])).collect(),
    };
    let inputs: Vec<Value> = (0..d.inputs.len())
        .filter(|i| d.inputs[*i].widget.is_none() && n.shows_input(*i))
        .map(|i| {
            let s = &d.inputs[i];
            json!({"k": i, "name": slot_words(g, n, i, false, s), "color": hex(ty_color(g.shown_in((id, i)))), "needed": n.needs(s), "from": g.input_of(id, i).map(|s| end_of(g, s, true))})
        })
        .collect();
    let outputs: Vec<Value> = (0..d.outputs.len())
        .filter(|o| n.shows_output(*o))
        .map(|o| {
            let s = &d.outputs[o];
            let to: Vec<Value> = g.wires.iter().filter(|w| (w.from, w.out) == (id, o)).map(|w| end_of(g, (w.to, w.port), false)).collect();
            json!({"k": o, "name": slot_words(g, n, o, true, s), "color": hex(ty_color(g.out_ty((id, o)).unwrap_or(s.ty))), "count": n.outs.get(o).cloned().flatten().map(|d| d.len()), "to": to})
        })
        .collect();
    let options: Vec<Value> = shown.into_iter().map(|i| option(app, n, &graph::own::on(n, &d.widgets[i]))).collect();
    let why = match state_of(n) {
        State::Failed(e) if !e.is_empty() => Some(e.as_str()),
        _ => d.lost,
    };
    let step = n.job.and_then(|j| app.jobs.get(&j)).filter(|j| j.total > 0).map(|j| (j.step, j.total));
    json!({
        "id": id, "kind": "node", "op": d.key, "title": crate::phone::tr(&n.name()), "own": n.title, "called": crate::phone::tr(d.title), "about": about(d),
        "state": state_words(state_of(n)), "why": why.map(|w| crate::phone::tr(w)), "ms": n.ms, "step": step,
        "bypassed": g.is_bypassed(id), "can_bypass": g.all_bypassed(&[id]).is_some(), "collapsed": n.collapsed, "ends": d.output_node,
        "loads": graph::loader_key(n.op).map(|_| loads_kind(n.op)), "file": Some(n.input_file()).filter(|f| !f.is_empty()).map(|f| graph::input_path(app, &f)),
        "mask": n.images.first().is_some_and(|l| l.mask.is_some()),
        "inputs": inputs, "outputs": outputs, "options": options, "shown": n.shown.iter().filter_map(|j| crate::phone::made(app, *j)).collect::<Vec<_>>(), "texts": n.texts,
    })
}

/// The kind of file a loader reads.
fn loads_kind(op: Op) -> &'static str {
    match def(op).widgets.iter().find_map(|w| if let W::Combo { src: Src::Inputs(k), .. } = w { Some(*k) } else { None }) {
        Some(k) => k,
        None => "file",
    }
}

/// The choices of an option (`row`: of a LoRA; a new one where there is none of it), as its list has them.
pub fn choices_of(app: &App, id: u64, key: &str, row: Option<usize>) -> Value {
    let Some(n) = app.graph.node(id) else { return Value::Null };
    let src = match def(n.op).widget(key) {
        Some(W::Combo { src, .. } | W::Loras { src, .. }) => *src,
        _ => return Value::Null,
    };
    if src == Src::Keys {
        let now = n.text(key);
        let groups: Vec<Value> = graph::n_api::key_groups(app, n).into_iter().map(|(name, keys)| json!({"name": name, "keys": keys.into_iter().map(|(v, l)| json!({"value": v, "label": l, "on": v == now})).collect::<Vec<_>>()})).collect();
        return json!({"groups": groups, "provider": graph::n_api::provider_of(app, n)});
    }
    let loras = key == "loras";
    let rows = n.loras();
    let cur = if loras { row.and_then(|r| rows.get(r)).map(|r| r.0.clone()).unwrap_or_default() } else { n.text(key) };
    let all: Vec<Value> = choices(app, key, n)
        .into_iter()
        .filter(|c| !loras || *c == cur || !rows.iter().any(|r| r.0 == *c))
        .map(|c| {
            let label = match graph::choice_label(n, key, &c) {
                l if !l.is_empty() => l,
                _ if matches!(src, Src::Fixed(_)) => "（空）".to_owned(),
                _ => "自动".to_owned(),
            };
            json!({"value": c, "label": crate::phone::tr(&label), "hint": graph::choice_hint(app, n, key, &c).map(|h| crate::phone::tr(&h)), "on": c == cur})
        })
        .collect();
    let models = def(n.op).more(key).is_some_and(|m| !m.lists.is_empty());
    let none = all.iter().all(|c| c["value"] == "");
    let why = (none && !matches!(src, Src::Fixed(_))).then(|| if models && !app.conn.models.is_object() { crate::phone::tr("无法读取模型列表") } else { crate::phone::tr(&missing(n, key)) });
    json!({"all": if none && !matches!(src, Src::Fixed(_)) { Vec::new() } else { all }, "none": why, "busy": models && app.conn.models_busy})
}

/// Sets an option as it was typed or chosen. A number goes in only as one, within its bounds.
pub fn set(app: &mut App, id: u64, key: &str, v: &Value) {
    let Some(n) = app.graph.node(id) else { return };
    let Some(wd) = graph::own::widget_of(n, key) else { return };
    let v = match (&wd, v) {
        (W::Int { .. } | W::Float { .. }, Value::String(s)) => typed(&wd, s),
        (W::Int { min, max, .. }, v) => v.as_f64().map(|f| json!(f.round().clamp(*min, *max))),
        (W::Float { min, max, .. }, v) => v.as_f64().map(|f| json!(f.clamp(*min, *max))),
        (_, v) => Some(v.clone()),
    };
    if let Some(v) = v {
        graph::set_param(app, id, key, v);
    }
}

/// A number one step on or back, as its arrows on the node do it.
pub fn step(app: &mut App, id: u64, key: &str, by: f64) {
    let Some((n, wd)) = app.graph.node(id).and_then(|n| Some((n, graph::own::widget_of(n, key)?))) else { return };
    let v = stepped(&wd, n.params.get(key), by);
    graph::set_param(app, id, key, v);
    graph::save(app);
}

pub fn rename(app: &mut App, id: u64, title: &str) {
    set_title(&mut app.graph, id, title);
    graph::save(app);
    repaint();
}

pub fn double_tap(app: &mut App, x: f32, y: f32) -> Value {
    let (hit, _) = at(app, x, y);
    if let Some(id) = hit.node().filter(|id| app.graph.pack(*id).is_some()) {
        graph::open_pack(app, id);
        return json!({"on": "opened"});
    }
    told(app, hit)
}

/// What can be done with what is selected, for the bar of several and the menu of one.
pub fn chosen(app: &App) -> Value {
    let g = &app.graph;
    let ways: Vec<&str> = [(Arrange::Left, "left"), (Arrange::Center, "center"), (Arrange::Right, "right"), (Arrange::Top, "top"), (Arrange::Middle, "middle"), (Arrange::Bottom, "bottom"), (Arrange::SpreadX, "spread_x"), (Arrange::SpreadY, "spread_y"), (Arrange::Width, "width"), (Arrange::Height, "height")]
        .into_iter()
        .filter(|(how, _)| graph::can_align(g, *how))
        .map(|w| w.1)
        .collect();
    json!({"ids": g.sel, "bypassed": g.all_bypassed(&g.sel), "runs": !selection::outputs(g).is_empty(), "align": ways, "collapsed": !g.sel.is_empty() && graph::sel_all_collapsed(app), "tidy": graph::tidy_gap(g)})
}

pub fn align(app: &mut App, how: &str) {
    let how = match how {
        "left" => Arrange::Left,
        "center" => Arrange::Center,
        "right" => Arrange::Right,
        "top" => Arrange::Top,
        "middle" => Arrange::Middle,
        "bottom" => Arrange::Bottom,
        "spread_x" => Arrange::SpreadX,
        "spread_y" => Arrange::SpreadY,
        "width" => Arrange::Width,
        "height" => Arrange::Height,
        _ => return,
    };
    graph::align_sel(app, how);
}

/// The output nodes among what is selected.
pub fn ends(app: &App) -> Vec<u64> {
    selection::outputs(&app.graph)
}

/// What a slot of a node is called.
pub fn slot_name(g: &Graph, n: &Node, k: usize, out: bool) -> Option<String> {
    let d = def(n.op);
    let s = if out { d.outputs.get(k) } else { d.inputs.get(k) }?;
    Some(slot_words(g, n, k, out, s))
}
