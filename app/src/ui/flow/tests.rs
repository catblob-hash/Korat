use std::sync::Arc;

use super::*;

fn app() -> App {
    let dir = std::env::temp_dir().join(format!("korat-flow-test-{}-{:?}", std::process::id(), std::thread::current().id()));
    let mut app = App::new(dir, Arc::new(|| {}));
    app.demo = true;
    app.graph = graph::Graph::new(1, 1);
    app.graph.pan = (0.0, 0.0);
    app.open = Some(1);
    app.saved.grid_snap = false;
    app
}

/// The canvas is at (100, 50) in the window.
const VIEW: Rect = rect(100.0, 50.0, 1400.0, 900.0);

fn ev(phase: Phase, at: (f32, f32), from: (f32, f32)) -> PointerEvent {
    PointerEvent { phase, button: Default::default(), x: at.0, y: at.1, dx: at.0 - from.0, dy: at.1 - from.1, rect: VIEW }
}

/// A press at `a`, dragged to `b`, let go.
fn drag(app: &mut App, a: (f32, f32), b: (f32, f32)) {
    pointer(app, ev(Phase::Down, a, a));
    pointer(app, ev(Phase::Move, ((a.0 + b.0) * 0.5, (a.1 + b.1) * 0.5), a));
    pointer(app, ev(Phase::Move, b, a));
    pointer(app, ev(Phase::Up, b, a));
}

fn click(app: &mut App, a: (f32, f32)) {
    pointer(app, ev(Phase::Down, a, a));
    pointer(app, ev(Phase::Up, a, a));
}

fn on_screen(app: &App, q: (f32, f32)) -> (f32, f32) {
    (VIEW.x + app.graph.pan.0 + q.0 * app.graph.zoom, VIEW.y + app.graph.pan.1 + q.1 * app.graph.zoom)
}

fn widget_at(app: &App, id: u64, key: &str) -> Rect {
    let n = app.graph.node(id).unwrap();
    geom(n).widgets.iter().find(|(i, _)| def(n.op).widgets[*i].key() == key).map(|(_, r)| *r).unwrap()
}

#[test]
fn wires_join_typed_slots_and_loose_ones_open_the_search() {
    let mut app = app();
    let load = app.graph.add(Op::LoadImage, 0.0, 0.0);
    let lm = app.graph.add(Op::LatentMask, 420.0, 0.0);
    let enc = app.graph.add(Op::Encode, 420.0, 400.0);
    graph::refresh_families(&mut app);
    let (latent, mask) = (graph::port(Op::LatentMask, "latent").unwrap(), graph::port(Op::LatentMask, "mask").unwrap());
    let mask_out = on_screen(&app, geom(app.graph.node(load).unwrap()).outputs[1]);
    let latent_in = on_screen(&app, geom(app.graph.node(lm).unwrap()).inputs[latent]);
    let mask_in = on_screen(&app, geom(app.graph.node(lm).unwrap()).inputs[mask]);
    drag(&mut app, mask_out, latent_in);
    assert_eq!(app.graph.input_of(lm, latent), None, "a mask onto a latent input: not there");
    assert_eq!(app.graph.input_of(lm, mask), Some((load, 1)), "it snaps to the input that takes it");
    app.graph.disconnect(lm, mask);
    drag(&mut app, mask_out, mask_in);
    assert_eq!(app.graph.input_of(lm, mask), Some((load, 1)));
    // dropped on the node's body: the first free input of the picture's type
    let image_out = on_screen(&app, geom(app.graph.node(load).unwrap()).outputs[0]);
    let body = on_screen(&app, (420.0 + 150.0, 400.0 + 60.0));
    drag(&mut app, image_out, body);
    assert_eq!(app.graph.input_of(enc, graph::port(Op::Encode, "image_1").unwrap()), Some((load, 0)));
    // pulled off and let go over nothing: the search, narrowed to what takes a mask
    drag(&mut app, mask_in, (mask_in.0 + 300.0, mask_in.1 + 900.0));
    assert_eq!(app.graph.input_of(lm, mask), None);
    let s = app.graph.search.expect("the node search");
    assert_eq!(s.from, Some((load, 1)));
    assert!(fits_wire(&app, Op::MaskAdjust, &s));
    assert!(!fits_wire(&app, Op::LoadModel, &s));
    assert!(wire_rank(&app, Op::MaskAdjust, &s) < wire_rank(&app, Op::Canny, &s), "one for masks before one that takes it as a picture");
    add_searched(&mut app, Op::MaskAdjust, s);
    let m = app.graph.nodes.iter().find(|n| n.op == Op::MaskAdjust).unwrap().id;
    assert_eq!(app.graph.input_of(m, 0), Some((load, 1)));
}

#[test]
fn a_text_wired_into_the_prompt_takes_the_box_place() {
    let mut app = app();
    let enc = app.graph.add(Op::Encode, 420.0, 0.0);
    let t = app.graph.add(Op::TextBox, 0.0, 0.0);
    graph::refresh_families(&mut app);
    let tall = widget_at(&app, enc, "prompt").h;
    let out = on_screen(&app, geom(app.graph.node(t).unwrap()).outputs[0]);
    let dot = on_screen(&app, geom(app.graph.node(enc).unwrap()).inputs[graph::port(Op::Encode, "prompt").unwrap()]);
    drag(&mut app, out, dot);
    assert_eq!(app.graph.input_of(enc, graph::port(Op::Encode, "prompt").unwrap()), Some((t, 0)));
    graph::refresh_families(&mut app);
    assert!(app.graph.node(enc).unwrap().widget_wired("prompt"));
    assert!(widget_at(&app, enc, "prompt").h < tall, "one row once wired");
}

#[test]
fn widgets_step_drag_type_toggle_and_choose() {
    let mut app = app();
    let id = app.graph.add(Op::Sample, 0.0, 0.0);
    let enc = app.graph.add(Op::Encode, 0.0, 600.0);
    let load = app.graph.add(Op::LoadImage, -400.0, 600.0);
    app.graph.connect(load, 0, enc, graph::port(Op::Encode, "image_1").unwrap()).unwrap();
    let sc = app.graph.add(Op::AdjustColor, 600.0, 0.0);
    graph::refresh_families(&mut app);
    app.graph.node_mut(id).unwrap().params.insert("steps".into(), json!(8.0));
    let r = widget_at(&app, id, "steps");
    {
        let p = on_screen(&app, (r.x + r.w - 5.0, r.y + 10.0));
        click(&mut app, p);
    }
    assert_eq!(app.graph.node(id).unwrap().num("steps"), Some(9.0));
    {
        let p = on_screen(&app, (r.x + 5.0, r.y + 10.0));
        click(&mut app, p);
    }
    {
        let p = on_screen(&app, (r.x + 5.0, r.y + 10.0));
        click(&mut app, p);
    }
    assert_eq!(app.graph.node(id).unwrap().num("steps"), Some(7.0));
    let mid = on_screen(&app, (r.x + r.w * 0.5, r.y + 10.0));
    drag(&mut app, mid, (mid.0 + 40.0, mid.1));
    assert_eq!(app.graph.node(id).unwrap().num("steps"), Some(12.0), "8 px a step");
    click(&mut app, mid);
    assert_eq!(app.graph.typing, Some((id, "steps", 0)), "clicked without moving: typing");
    let k = widget_at(&app, sc, "invert");
    assert!(!app.graph.node(sc).unwrap().flag("invert"));
    {
        let p = on_screen(&app, (k.x + k.w * 0.5, k.y + 10.0));
        click(&mut app, p);
    }
    assert!(app.graph.node(sc).unwrap().flag("invert"));
    let _ = enc;
    // the seed's dice: lit (random after each run) and back (fixed)
    let s = widget_at(&app, id, "seed");
    assert!(!app.graph.node(id).unwrap().seed_random());
    let dice = on_screen(&app, (s.x + s.w - graph::DICE_W * 0.5, s.y + 10.0));
    click(&mut app, dice);
    assert!(app.graph.node(id).unwrap().seed_random());
    click(&mut app, dice);
    assert!(!app.graph.node(id).unwrap().seed_random());
    assert_eq!(app.graph.typing, None, "a press elsewhere ends typing");
    // the sampler's list opens on a click
    let c = widget_at(&app, id, "sampler");
    {
        let p = on_screen(&app, (c.x + c.w * 0.5, c.y + 10.0));
        click(&mut app, p);
    }
    assert_eq!(app.graph.combo.map(|c| c.key), Some("sampler"));
    assert!(!graph::choices(&app, "sampler", app.graph.node(id).unwrap()).is_empty(), "a sampler list without the backend's too");
}

#[test]
fn lora_rows_are_added_stepped_typed_and_removed_on_the_node() {
    let mut app = app();
    let id = app.graph.add(Op::LoadModel, 0.0, 0.0);
    let r = widget_at(&app, id, "loras");
    // the add row opens the LoRA list for a new row
    {
        let p = on_screen(&app, (r.x + r.w * 0.5, r.y + 10.0));
        click(&mut app, p);
    }
    let c = app.graph.combo.expect("the LoRA list");
    assert_eq!((c.key, c.row), ("loras", None));
    graph::set_lora(&mut app, id, None, "a.safetensors".into());
    graph::set_lora(&mut app, id, None, "b.safetensors".into());
    assert_eq!(app.graph.node(id).unwrap().loras(), vec![("a.safetensors".to_owned(), 1.0), ("b.safetensors".to_owned(), 1.0)]);
    // the node grew a row per LoRA
    let r = widget_at(&app, id, "loras");
    let rows = lora_row_rects(r, 2);
    let (name, strength, remove) = lora_parts(rows[1]);
    {
        let p = on_screen(&app, (strength.x + 4.0, strength.y + 10.0));
        click(&mut app, p);
    }
    assert_eq!(app.graph.node(id).unwrap().loras()[1].1, 0.95);
    let mid = on_screen(&app, (strength.x + strength.w * 0.5, strength.y + 10.0));
    drag(&mut app, mid, (mid.0 - 24.0, mid.1));
    assert_eq!(app.graph.node(id).unwrap().loras()[1].1, 0.8, "dragged three steps down");
    click(&mut app, mid);
    assert_eq!(app.graph.typing, Some((id, "loras", 1)));
    {
        let p = on_screen(&app, (name.x + 10.0, name.y + 10.0));
        click(&mut app, p);
    }
    assert_eq!(app.graph.combo.map(|c| c.row), Some(Some(1)), "the name opens the list for its row");
    {
        let p = on_screen(&app, (remove.x + 6.0, remove.y + 10.0));
        click(&mut app, p);
    }
    assert_eq!(app.graph.node(id).unwrap().loras(), vec![("a.safetensors".to_owned(), 1.0)]);
}

#[test]
fn nodes_move_resize_and_the_view_pans() {
    let mut app = app();
    let a = app.graph.add(Op::AdjustColor, 0.0, 0.0);
    let b = app.graph.add(Op::Preview, 400.0, 0.0);
    app.graph.connect(a, 0, b, 0).unwrap();
    let title = on_screen(&app, (400.0 + 120.0, 12.0));
    drag(&mut app, title, (title.0 + 57.0, title.1 + 13.0));
    let n = app.graph.node(b).unwrap();
    assert_eq!((n.x, n.y), (457.0, 13.0), "snapping off: exactly where it was let go");
    let gm = geom(app.graph.node(b).unwrap());
    let corner = on_screen(&app, (gm.x + gm.w - 3.0, gm.y + gm.h - 3.0));
    drag(&mut app, corner, (corner.0 + 100.0, corner.1 + 50.0));
    let resized = geom(app.graph.node(b).unwrap());
    assert!((resized.w - (gm.w + 100.0)).abs() < 0.5 && (resized.h - (gm.h + 50.0)).abs() < 0.5, "{resized:?}");
    drag(&mut app, (1300.0, 900.0), (1270.0, 920.0));
    assert_eq!(app.graph.pan, (-30.0, 20.0));
    assert_eq!(app.graph.selected(), Some(b), "still selected: the view was dragged, not clicked");
    let del = KeyPress { key: Key::Backspace, shift: false, cmd: false, alt: false, ctrl: false };
    assert!(keys(&mut app, &del));
    assert!(app.graph.node(b).is_none() && app.graph.wires.is_empty());
}

#[test]
fn snapping_is_lazy_the_dragged_corner_and_the_resized_size_only() {
    let mut app = app();
    let a = app.graph.add(Op::AdjustColor, 3.0, 7.0);
    let b = app.graph.add(Op::AdjustColor, 413.0, 9.0);
    app.saved.grid_snap = true;
    app.saved.grid_size = 20.0;
    assert_eq!((app.graph.node(a).unwrap().x, app.graph.node(a).unwrap().y), (3.0, 7.0), "turning snapping on moves nothing");
    let title = on_screen(&app, (60.0, 12.0));
    drag(&mut app, title, (title.0 + 31.0, title.1 + 44.0));
    let n = app.graph.node(a).unwrap();
    assert_eq!((n.x, n.y), (40.0, 60.0), "the dragged node's corner on the grid");
    let m = app.graph.node(b).unwrap();
    assert_eq!((m.x, m.y), (413.0, 9.0), "the other node stays");
    // resizing snaps the size (not the corner), never below what the node needs
    let gm = geom(app.graph.node(a).unwrap());
    let corner = on_screen(&app, (gm.x + gm.w - 3.0, gm.y + gm.h - 3.0));
    drag(&mut app, corner, (corner.0 + 47.0, corner.1 + 33.0));
    let n = app.graph.node(a).unwrap();
    assert_eq!(n.w % 20.0, 0.0);
    assert_eq!(n.h % 20.0, 0.0);
    assert!(n.h >= graph::need_h(n));
    assert_eq!((n.x, n.y), (40.0, 60.0));
    // another grid size applies to the next drag only
    app.saved.grid_size = 50.0;
    assert_eq!((app.graph.node(a).unwrap().x, app.graph.node(a).unwrap().y), (40.0, 60.0));
}

#[test]
fn the_drag_follows_the_pointer_before_the_frame_and_the_wheel_zooms() {
    let mut app = app();
    let a = app.graph.add(Op::AdjustColor, 0.0, 0.0);
    let title = on_screen(&app, (60.0, 12.0));
    pointer(&mut app, ev(Phase::Down, title, title));
    // the next frame's input, before any handler hears the move
    let mut input = Input { pointer: Some((title.0 + 80.0, title.1 + 30.0)), down: true, ..Input::default() };
    pre_frame(&mut app, &mut input);
    let n = app.graph.node(a).unwrap();
    assert_eq!((n.x, n.y), (80.0, 30.0), "moved in the same frame as the pointer");
    pointer(&mut app, ev(Phase::Up, (title.0 + 80.0, title.1 + 30.0), title));
    // the wheel zooms about the pointer: the canvas point under it stays put
    let p = (VIEW.x + 500.0, VIEW.y + 300.0);
    let before = app.graph.to_canvas((VIEW.x, VIEW.y), p.0, p.1);
    let mut input = Input { pointer: Some(p), scroll: 96.0, ..Input::default() };
    wheel(&mut app, VIEW, &mut input);
    assert!(app.graph.zoom > 1.2, "{}", app.graph.zoom);
    let after = app.graph.to_canvas((VIEW.x, VIEW.y), p.0, p.1);
    assert!((before.0 - after.0).abs() < 0.01 && (before.1 - after.1).abs() < 0.01);
    assert_eq!(input.scroll, 0.0, "used up");
    // a trackpad pans when set so
    app.saved.trackpad_pans = true;
    let (pan, z) = (app.graph.pan, app.graph.zoom);
    let mut input = Input { pointer: Some(p), scroll: -40.0, scroll_x: 15.0, scroll_is_pixels: true, ..Input::default() };
    wheel(&mut app, VIEW, &mut input);
    assert_eq!(app.graph.zoom, z);
    assert_eq!(app.graph.pan, (pan.0 + 15.0, pan.1 - 40.0));
}

#[test]
fn a_wheel_notch_steps_a_level_as_the_buttons_do_and_a_trackpad_stops_at_100() {
    let mut app = app();
    let p = (VIEW.x + 500.0, VIEW.y + 300.0);
    let spin = |app: &mut App, scroll: f32, pixels: bool| {
        let mut input = Input { pointer: Some(p), scroll, scroll_is_pixels: pixels, ..Input::default() };
        wheel(app, VIEW, &mut input);
        app.graph.zoom
    };
    // a notch a level, both ways, through 100%
    assert_eq!(spin(&mut app, 48.0, false), 1.1);
    assert_eq!(spin(&mut app, -48.0, false), 1.0);
    assert_eq!(spin(&mut app, -48.0, false), 0.9);
    // from between two levels the first notch lands on the next one; a fast spin moves a few at most
    app.graph.zoom = 0.72;
    assert_eq!(spin(&mut app, 48.0, false), 0.8);
    assert_eq!(spin(&mut app, 48.0 * 10.0, false), 1.1);
    assert_eq!(step_zoom(0.72, 1), 0.8);
    assert_eq!(step_zoom(0.72, -1), 0.7);
    assert_eq!(step_zoom(ZOOM_MAX, 1), ZOOM_MAX);
    assert_eq!(step_zoom(ZOOM_MIN, -1), ZOOM_MIN);
    // a trackpad crossing 100% stops there, holds a while, then moves on by what was pushed past the hold
    app.graph.zoom = 0.8;
    assert_eq!(spin(&mut app, 200.0, true), 1.0);
    assert_eq!(spin(&mut app, 30.0, true), 1.0);
    assert_eq!(spin(&mut app, -30.0, true), 1.0, "backing off undoes the push");
    let past = spin(&mut app, ZOOM_HOLD / ZOOM_PER_PX + 20.0, true);
    assert!((past - (20.0 * ZOOM_PER_PX).exp()).abs() < 1e-4, "{past}");
    assert_eq!(spin(&mut app, -400.0, true), 1.0, "and on the way back");
}

#[test]
fn a_loaders_picture_fills_its_preview_and_a_click_selects_it() {
    let mut app = app();
    let load = app.graph.add(Op::LoadImage, 0.0, 0.0);
    let bytes = Arc::new(crate::demo::synthetic(30, 20, 0.3));
    app.graph.node_mut(load).unwrap().images.push(graph::Loaded { input: crate::app::InImage::new("0.png".into(), bytes, (30, 20), None), file: "0.png".into(), mask: None });
    let n = app.graph.node(load).unwrap();
    let cs = graph::cells(graph::cell_count(n), geom(n).preview.unwrap());
    assert_eq!(cs.len(), 1);
    {
        let p = on_screen(&app, (cs[0].x + cs[0].w * 0.5, cs[0].y + cs[0].h * 0.5));
        click(&mut app, p);
    }
    assert_eq!(app.graph.selected(), Some(load));
    assert_eq!(app.graph.node(load).unwrap().images.len(), 1, "a click takes nothing away");
}

#[test]
fn typing_goes_in_at_once_stays_on_a_click_elsewhere_and_escape_takes_it_back() {
    let mut app = app();
    let id = app.graph.add(Op::Sample, 0.0, 0.0);
    app.graph.node_mut(id).unwrap().params.insert("steps".into(), json!(8.0));
    let r = widget_at(&app, id, "steps");
    let mid = on_screen(&app, (r.x + r.w * 0.5, r.y + 10.0));
    click(&mut app, mid);
    let at = app.graph.typing.expect("typing");
    // what is typed is the value at once (a number when it reads as one, clamped)
    typed_live(&mut app, at, "3");
    assert_eq!(app.graph.node(id).unwrap().num("steps"), Some(3.0));
    typed_live(&mut app, at, "");
    assert_eq!(app.graph.node(id).unwrap().num("steps"), Some(3.0), "an empty box changes nothing");
    typed_live(&mut app, at, "35");
    // a press on the canvas elsewhere ends typing, keeping it
    let away = on_screen(&app, (r.x + r.w * 0.5, r.y + 400.0));
    click(&mut app, away);
    assert_eq!((app.graph.typing, app.graph.node(id).unwrap().num("steps")), (None, Some(35.0)));
    // Escape: what it was before
    click(&mut app, mid);
    let at = app.graph.typing.expect("typing again");
    typed_live(&mut app, at, "9000");
    assert_eq!(app.graph.node(id).unwrap().num("steps"), Some(200.0), "clamped");
    cancel_typing(&mut app);
    assert_eq!((app.graph.typing, app.graph.node(id).unwrap().num("steps")), (None, Some(35.0)));
    // Enter with something not a number: the last number stays, and it says so
    click(&mut app, mid);
    let at = app.graph.typing.unwrap();
    typing_done(&mut app, at, "abc");
    assert_eq!((app.graph.typing, app.graph.node(id).unwrap().num("steps")), (None, Some(35.0)));
    assert!(app.graph.note.as_deref().is_some_and(|n| n.contains("步数")));
}

#[test]
fn the_caret_goes_where_the_click_was() {
    DRAWN.with(|d| d.borrow_mut().push(Drawn { id: 7, key: "steps", label_end: 40.0, text: "128".into(), stops: vec![(0, 100.0), (1, 108.0), (2, 116.0), (3, 124.0)] }));
    assert_eq!(caret_at(7, "steps", 109.0, "128"), 1);
    assert_eq!(caret_at(7, "steps", 121.0, "128"), 3);
    assert_eq!(caret_at(7, "steps", 30.0, "128"), 3, "off the words: the end");
    assert_eq!(caret_at(7, "steps", 109.0, "12"), 2, "other words than drawn: the end");
}

fn pos(app: &App, id: u64) -> (f32, f32) {
    app.graph.item_pos(id).unwrap()
}

fn key(k: Key, cmd: bool, shift: bool) -> KeyPress {
    KeyPress { key: k, shift, cmd, alt: false, ctrl: false }
}

#[test]
fn ctrl_drag_selects_with_a_box_and_what_is_selected_moves_and_goes_together() {
    let mut app = app();
    let a = app.graph.add(Op::AdjustColor, 0.0, 0.0);
    let b = app.graph.add(Op::AdjustColor, 400.0, 0.0);
    let c = app.graph.add(Op::AdjustColor, 0.0, 600.0);
    crate::ui::set_mods(MOD_CTRL);
    {
        let (q0, q1) = (on_screen(&app, (-50.0, -50.0)), on_screen(&app, (700.0, 100.0)));
        drag(&mut app, q0, q1);
    }
    crate::ui::set_mods(0);
    let mut sel = app.graph.sel.clone();
    sel.sort();
    assert_eq!(sel, vec![a, b], "the box touches a and b");
    // dragged by one of them, both move by as much
    let title = on_screen(&app, (60.0, 12.0));
    drag(&mut app, title, (title.0 + 30.0, title.1 + 40.0));
    assert_eq!((pos(&app, a), pos(&app, b), pos(&app, c)), ((30.0, 40.0), (430.0, 40.0), (0.0, 600.0)));
    // a click on one of them: it alone
    {
        let q = on_screen(&app, (90.0, 52.0));
        click(&mut app, q);
    }
    assert_eq!(app.graph.sel, vec![a]);
    // ⇧ adds and takes away, ⌃ and a click too
    crate::ui::set_mods(MOD_SHIFT);
    {
        let q = on_screen(&app, (60.0, 612.0));
        click(&mut app, q);
    }
    assert_eq!(app.graph.sel, vec![a, c]);
    {
        let q = on_screen(&app, (60.0, 612.0));
        click(&mut app, q);
    }
    assert_eq!(app.graph.sel, vec![a]);
    crate::ui::set_mods(MOD_CTRL);
    {
        let q = on_screen(&app, (60.0, 612.0));
        click(&mut app, q);
    }
    crate::ui::set_mods(0);
    assert_eq!(app.graph.sel, vec![a, c]);
    // ⌫ takes them all; ⌘A selects what is left
    assert!(keys(&mut app, &key(Key::Backspace, false, false)));
    assert!(app.graph.node(a).is_none() && app.graph.node(c).is_none() && app.graph.node(b).is_some());
    assert!(keys(&mut app, &key(Key::Char('a'), true, false)));
    assert_eq!(app.graph.sel, vec![b]);
}

/// The ground dragged moves the view and nothing else: only a click on it lets go of what is selected.
#[test]
fn dragging_the_view_keeps_the_selection() {
    let mut app = app();
    let a = app.graph.add(Op::AdjustColor, 0.0, 0.0);
    app.graph.select(a);
    let ground = (VIEW.x + 900.0, VIEW.y + 700.0);
    drag(&mut app, ground, (ground.0 + 60.0, ground.1 - 40.0));
    assert_eq!((app.graph.pan, app.graph.sel.clone()), ((60.0, -40.0), vec![a]));
    // there and back again: dragged all the same
    pointer(&mut app, ev(Phase::Down, ground, ground));
    assert_eq!(app.graph.sel, vec![a], "a press alone says nothing yet");
    pointer(&mut app, ev(Phase::Move, (ground.0 + 50.0, ground.1), ground));
    pointer(&mut app, ev(Phase::Move, ground, ground));
    pointer(&mut app, ev(Phase::Up, ground, ground));
    assert_eq!((app.graph.pan, app.graph.sel.clone()), ((60.0, -40.0), vec![a]));
    // with ⇧ a click leaves it as well
    crate::ui::set_mods(MOD_SHIFT);
    click(&mut app, ground);
    crate::ui::set_mods(0);
    assert_eq!(app.graph.sel, vec![a]);
    // a click, the hand not quite still
    pointer(&mut app, ev(Phase::Down, ground, ground));
    pointer(&mut app, ev(Phase::Up, (ground.0 + 1.0, ground.1 + 2.0), ground));
    assert!(app.graph.sel.is_empty());
}

#[test]
fn nodes_resize_by_any_edge_or_corner() {
    let mut app = app();
    let a = app.graph.add(Op::AdjustColor, 100.0, 100.0);
    let gm = geom(app.graph.node(a).unwrap());
    // the left edge: the right one stays
    let left = on_screen(&app, (gm.x - 1.0, gm.y + gm.h - 30.0));
    drag(&mut app, left, (left.0 - 50.0, left.1));
    let n = geom(app.graph.node(a).unwrap());
    assert_eq!(n.x, 50.0);
    assert!((n.x + n.w - (gm.x + gm.w)).abs() < 0.01, "{n:?}");
    // the top: the bottom stays
    let top = on_screen(&app, (n.x + n.w * 0.5, n.y + 1.0));
    drag(&mut app, top, (top.0, top.1 - 30.0));
    let m = geom(app.graph.node(a).unwrap());
    assert_eq!(m.y, 70.0);
    assert!((m.y + m.h - (n.y + n.h)).abs() < 0.01, "{m:?}");
    // never narrower or shorter than it may be
    let corner = on_screen(&app, (m.x + m.w - 2.0, m.y + m.h - 2.0));
    drag(&mut app, corner, (corner.0 - 2000.0, corner.1 - 2000.0));
    let k = geom(app.graph.node(a).unwrap());
    assert_eq!((k.x, k.y, k.w), (m.x, m.y, MIN_W));
    assert_eq!(k.h, need_h(app.graph.node(a).unwrap()));
}

#[test]
fn a_loose_wire_snaps_to_the_nearest_slot_that_takes_it() {
    let mut app = app();
    let a = app.graph.add(Op::AdjustColor, 0.0, 0.0);
    let b = app.graph.add(Op::AdjustColor, 500.0, 0.0);
    let out = on_screen(&app, geom(app.graph.node(a).unwrap()).outputs[0]);
    let inp = geom(app.graph.node(b).unwrap()).inputs[0];
    // over nothing, a little off b's input: it snaps there, and goes in when let go
    let near = on_screen(&app, (inp.0 - 40.0, inp.1 + 15.0));
    pointer(&mut app, ev(Phase::Down, out, out));
    pointer(&mut app, ev(Phase::Move, near, out));
    assert!(matches!(app.graph.drag, Drag::Wire { snap: Some((s, 0)), .. } if s == b));
    pointer(&mut app, ev(Phase::Up, near, out));
    assert_eq!(app.graph.input_of(b, 0), Some((a, 0)));
    // over the node's body, far from its slots: its first free one that takes it
    app.graph.disconnect(b, 0);
    {
        let q = on_screen(&app, (600.0, 140.0));
        drag(&mut app, out, q);
    }
    assert_eq!(app.graph.input_of(b, 0), Some((a, 0)));
    // far from anything: no snap, the search
    app.graph.disconnect(b, 0);
    {
        let q = on_screen(&app, (300.0, 900.0));
        drag(&mut app, out, q);
    }
    assert!(app.graph.search.is_some());
}

#[test]
fn copies_keep_the_wires_between_them_and_on_request_the_ones_coming_in() {
    let mut app = app();
    let x = app.graph.add(Op::AdjustColor, -400.0, 0.0);
    let a = app.graph.add(Op::AdjustColor, 0.0, 0.0);
    let b = app.graph.add(Op::AdjustColor, 400.0, 0.0);
    app.graph.connect(x, 0, a, 0).unwrap();
    app.graph.connect(a, 0, b, 0).unwrap();
    app.graph.node_mut(a).unwrap().params.insert("brightness".into(), json!(3.0));
    let text = graph::copy_items(&app, &[a, b]).unwrap();
    assert!(graph::is_clip(&text));
    assert!(graph::paste_items(&mut app, &text, Some((0.0, 700.0)), false));
    let (na, nb) = (app.graph.sel[0], app.graph.sel[1]);
    assert_eq!(app.graph.node(na).unwrap().num("brightness"), Some(3.0));
    assert_eq!(pos(&app, na), (0.0, 700.0));
    assert_eq!(pos(&app, nb), (400.0, 700.0));
    assert_eq!(app.graph.input_of(nb, 0), Some((na, 0)), "the wire between them");
    assert_eq!(app.graph.input_of(na, 0), None, "the wire coming in stays behind");
    assert!(graph::paste_items(&mut app, &text, Some((0.0, 1400.0)), true));
    assert_eq!(app.graph.input_of(app.graph.sel[0], 0), Some((x, 0)), "⌘⇧V keeps it");
    // ⌘D: a copy beside them
    app.graph.sel = vec![a, b];
    assert!(keys(&mut app, &key(Key::Char('d'), true, false)));
    assert_eq!(app.graph.nodes.len(), 9);
    assert!(!graph::paste_items(&mut app, "hello", None, false));
}

#[test]
fn packs_let_their_slots_out_open_copy_and_unpack() {
    let mut app = app();
    let x = app.graph.add(Op::AdjustColor, -400.0, 0.0);
    let a = app.graph.add(Op::AdjustColor, 0.0, 0.0);
    let b = app.graph.add(Op::AdjustColor, 400.0, 0.0);
    let y = app.graph.add(Op::Preview, 800.0, 0.0);
    app.graph.connect(x, 0, a, 0).unwrap();
    app.graph.connect(a, 0, b, 0).unwrap();
    app.graph.connect(b, 0, y, 0).unwrap();
    app.graph.sel = vec![a, b];
    assert!(keys(&mut app, &key(Key::Char('e'), true, true)));
    let p = app.graph.selected().unwrap();
    let pk = app.graph.pack(p).unwrap().clone();
    assert_eq!((pk.ins.clone(), pk.outs.clone()), (vec![(a, 0)], vec![(b, 0)]), "fed from outside in, used outside out");
    assert_eq!(app.graph.visible().len(), 3);
    assert_eq!(app.graph.wires.len(), 3, "the wires stay as they were");
    assert_eq!(app.graph.in_at((a, 0)), Some(pack_geom(&pk).inputs[0]), "drawn into the pack's slot");
    // pulled off the pack's slot to nowhere, then dropped back on the pack: into a's input again
    let slot = on_screen(&app, pack_geom(&pk).inputs[0]);
    drag(&mut app, slot, (slot.0 - 200.0, slot.1 + 400.0));
    assert_eq!(app.graph.input_of(a, 0), None);
    app.graph.search = None;
    let out = on_screen(&app, geom(app.graph.node(x).unwrap()).outputs[0]);
    {
        let q = on_screen(&app, (pk.x + 120.0, pk.y + 60.0));
        drag(&mut app, out, q);
    }
    assert_eq!(app.graph.input_of(a, 0), Some((x, 0)));
    // opened: its nodes, and panels for what comes in and goes out
    graph::open_pack(&mut app, p);
    assert_eq!(app.graph.view, p);
    let mut shown = app.graph.visible();
    shown.sort();
    assert_eq!(shown, vec![a, b]);
    assert_eq!(app.graph.repr(x), None);
    assert!(keys(&mut app, &key(Key::Escape, false, false)), "Esc: back out");
    assert_eq!(app.graph.view, 0);
    // copied, the pack takes its nodes and the wire between them with it
    let text = graph::copy_items(&app, &[p]).unwrap();
    assert!(graph::paste_items(&mut app, &text, Some((0.0, 800.0)), false));
    let q = app.graph.selected().unwrap();
    let inner = app.graph.under(q);
    assert_eq!((app.graph.packs.len(), app.graph.nodes.len(), inner.len()), (2, 6, 2));
    assert!(app.graph.wires.iter().any(|w| inner.contains(&w.from) && inner.contains(&w.to)));
    assert_eq!(app.graph.pack(q).unwrap().ins.len(), 1);
    graph::remove_items(&mut app, &[q]);
    assert_eq!((app.graph.packs.len(), app.graph.nodes.len()), (1, 4));
    // unpacked: its nodes are back on the canvas, wired as before
    graph::unpack(&mut app, p);
    assert!(app.graph.packs.is_empty());
    assert!(app.graph.node(a).unwrap().pack == 0 && app.graph.node(b).unwrap().pack == 0);
    assert_eq!(app.graph.wires.len(), 3);
}

#[test]
fn a_group_carries_what_is_in_it() {
    let mut app = app();
    let a = app.graph.add(Op::AdjustColor, 0.0, 0.0);
    let far = app.graph.add(Op::AdjustColor, 900.0, 0.0);
    app.graph.select(a);
    assert!(keys(&mut app, &key(Key::Char('g'), true, false)));
    let gid = app.graph.selected().unwrap();
    let gr = app.graph.group(gid).unwrap().clone();
    assert!(!app.saved.grid_snap, "⌘G with something selected groups it");
    let title = on_screen(&app, (gr.x + gr.w * 0.5, gr.y + 12.0));
    drag(&mut app, title, (title.0 + 50.0, title.1 + 20.0));
    assert_eq!(pos(&app, a), (50.0, 20.0));
    assert_eq!(pos(&app, far), (900.0, 0.0));
    // pressed inside it (not on its title or a node): the canvas pans
    let pan = app.graph.pan;
    let gr = app.graph.group(gid).unwrap().clone();
    // (below the node's inputs, clear of the group's edges)
    let inside = on_screen(&app, (gr.x + 3.0, gr.y + gr.h * 0.75));
    drag(&mut app, inside, (inside.0 + 10.0, inside.1));
    assert_eq!(app.graph.pan, (pan.0 + 10.0, pan.1));
    // its frame goes, what was in it stays
    graph::remove_items(&mut app, &[gid]);
    assert!(app.graph.groups.is_empty() && app.graph.node(a).is_some());
}

#[test]
fn numbers_wire_into_number_widgets() {
    let mut app = app();
    let size = app.graph.add(Op::ImageSize, 0.0, 0.0);
    let sc = app.graph.add(Op::Resize, 420.0, 0.0);
    let (w_in, h_in) = (graph::widget_input(Op::Resize, "width").unwrap(), graph::widget_input(Op::Resize, "height").unwrap());
    // no wire: no dot, the row is the widget's (its arrow steps it)
    let r = widget_at(&app, sc, "width");
    let dot = geom(app.graph.node(sc).unwrap()).inputs[w_in];
    assert!(app.graph.node(sc).unwrap().idle_socket(w_in));
    assert!(!matches!(app.graph.hit(dot.0, dot.1, tol(1.0)), Hit::Input(..)));
    let arrow = on_screen(&app, (r.x + 5.0, r.y + r.h * 0.5));
    click(&mut app, arrow);
    assert_eq!(app.graph.node(sc).unwrap().num("width"), Some(1016.0));
    // a number let go over the Height row goes into Height's input, over Width's into Width's
    let width_out = on_screen(&app, geom(app.graph.node(size).unwrap()).outputs[0]);
    let hr = widget_at(&app, sc, "height");
    let over = on_screen(&app, (hr.x + hr.w * 0.6, hr.y + hr.h * 0.5));
    drag(&mut app, width_out, over);
    assert_eq!(app.graph.input_of(sc, h_in), Some((size, 0)));
    assert_eq!(app.graph.input_of(sc, w_in), None);
    let r = widget_at(&app, sc, "width");
    let over = on_screen(&app, (r.x + r.w * 0.6, r.y + r.h * 0.5));
    drag(&mut app, width_out, over);
    assert_eq!(app.graph.input_of(sc, w_in), Some((size, 0)));
    // wired: its dot shows left of the widget (which keeps its width), and pressing the row moves the node
    let n = app.graph.node(sc).unwrap();
    assert!(!n.idle_socket(w_in) && n.widget_wired("width"));
    let wired_r = widget_at(&app, sc, "width");
    assert_eq!((wired_r.x, wired_r.w), (r.x, r.w));
    let at = geom(app.graph.node(sc).unwrap()).inputs[w_in];
    assert!(matches!(app.graph.hit(at.0, at.1, tol(1.0)), Hit::Input(id, i) if id == sc && i == w_in));
    let (a, b) = (on_screen(&app, (wired_r.x + wired_r.w * 0.5, wired_r.y + wired_r.h * 0.5)), on_screen(&app, (wired_r.x + wired_r.w * 0.5 + 40.0, wired_r.y + wired_r.h * 0.5)));
    drag(&mut app, a, b);
    let n = app.graph.node(sc).unwrap();
    assert_eq!((n.x, n.num("width")), (460.0, Some(1016.0)));
    // a number let go over nothing: the nodes that take a number come first, a picture's never
    app.graph.disconnect(sc, w_in);
    drag(&mut app, width_out, (width_out.0 + 200.0, width_out.1 + 700.0));
    let s = app.graph.search.expect("the node search");
    let (math, text) = (Op::Formula, Op::TextBox);
    assert!(fits_wire(&app, math, &s) && fits_wire(&app, text, &s) && fits_wire(&app, Op::Preview, &s));
    assert!(!fits_wire(&app, Op::LoadImage, &s) && !fits_wire(&app, Op::SplitAlpha, &s));
    assert!(wire_rank(&app, math, &s) < wire_rank(&app, text, &s), "a number's input before a text");
    // a Text chosen for it has a name for what comes in, called what it is
    add_searched(&mut app, text, s);
    let n = app.graph.nodes.last().unwrap();
    assert_eq!((n.text("text").as_str(), app.graph.input_of(n.id, 0)), ("{宽度}", Some((size, 0))));
}

#[test]
fn a_widget_input_shows_and_takes_a_wire_only_over_its_widget() {
    let mut app = app();
    let int = app.graph.add(Op::Number, 0.0, 0.0);
    let lat = app.graph.add(Op::EmptyLatent, 420.0, 0.0);
    let w_in = graph::widget_input(Op::EmptyLatent, "width").unwrap();
    let out = on_screen(&app, geom(app.graph.node(int).unwrap()).outputs[0]);
    // let go on the title: nothing (and no complaint: its widgets take numbers)
    let title = on_screen(&app, (420.0 + 100.0, 10.0));
    drag(&mut app, out, title);
    assert!(app.graph.wires.is_empty() && app.graph.note.is_none());
    // pulled over the Width row: it would go into Width's input, whose dot is then drawn
    let r = widget_at(&app, lat, "width");
    let over = on_screen(&app, (r.x + r.w * 0.5, r.y + r.h * 0.5));
    pointer(&mut app, ev(Phase::Down, out, out));
    pointer(&mut app, ev(Phase::Move, over, out));
    assert!(matches!(app.graph.drag, Drag::Wire { snap: Some((id, i)), .. } if id == lat && i == w_in));
    // on its dot, left of the widget, too
    let dot = on_screen(&app, geom(app.graph.node(lat).unwrap()).inputs[w_in]);
    assert!(dot.0 < on_screen(&app, (r.x, r.y)).0);
    pointer(&mut app, ev(Phase::Move, dot, out));
    assert!(matches!(app.graph.drag, Drag::Wire { snap: Some((id, i)), .. } if id == lat && i == w_in));
    // near it but over nothing: not there
    pointer(&mut app, ev(Phase::Move, (dot.0 - 40.0, dot.1), out));
    assert!(matches!(app.graph.drag, Drag::Wire { snap: None, .. }));
    pointer(&mut app, ev(Phase::Move, dot, out));
    pointer(&mut app, ev(Phase::Up, dot, out));
    assert_eq!(app.graph.input_of(lat, w_in), Some((int, 0)));
}

#[test]
fn texts_wire_into_text_widgets() {
    let mut app = app();
    let t = app.graph.add(Op::TextBox, 0.0, 0.0);
    let save = app.graph.add(Op::SaveAny, 420.0, 0.0);
    let p_in = graph::widget_input(Op::SaveAny, "prefix").expect("文件名前缀 takes a text");
    assert_eq!(def(Op::SaveAny).inputs[p_in].ty, Ty::Text);
    let out = on_screen(&app, geom(app.graph.node(t).unwrap()).outputs[0]);
    let r = widget_at(&app, save, "prefix");
    let over = on_screen(&app, (r.x + r.w * 0.5, r.y + r.h * 0.5));
    drag(&mut app, out, over);
    assert_eq!(app.graph.input_of(save, p_in), Some((t, 0)));
    assert!(app.graph.node(save).unwrap().widget_wired("prefix"));
    // onto the box of a Text with nothing in it: a name, for words to be written around; onto one with words: in their place
    let (size, new) = (app.graph.add(Op::ImageSize, 0.0, 400.0), app.graph.add(Op::TextBox, 420.0, 400.0));
    let onto_text = |app: &mut App| {
        let (out, r) = (on_screen(app, geom(app.graph.node(size).unwrap()).outputs[1]), widget_at(app, new, "text"));
        let over = on_screen(app, (r.x + r.w * 0.5, r.y + r.h * 0.5));
        drag(app, out, over);
        let n = app.graph.node(new).unwrap();
        (n.text("text"), app.graph.input_of(new, 0), n.widget_wired("text"))
    };
    assert_eq!(onto_text(&mut app), ("{高度}".into(), Some((size, 1)), false));
    graph::set_param(&mut app, new, "text", json!("tall"));
    assert_eq!(onto_text(&mut app), ("tall".into(), Some((size, 1)), true));
    // the sampler's custom schedule and Text's own words take one too
    assert!(graph::widget_input(Op::Sample, "sigmas").is_some() && graph::widget_input(Op::TextBox, "text").is_some());
}

#[test]
fn undo_and_redo_go_a_change_at_a_time() {
    let mut app = app();
    let a = app.graph.add(Op::AdjustColor, 0.0, 0.0);
    graph::history_start_for_tests(&mut app.graph);
    assert!(!app.graph.history.can_undo());
    // a move is one step, however many frames it takes
    let title = on_screen(&app, (60.0, 10.0));
    drag(&mut app, title, (title.0 + 100.0, title.1));
    graph::settle(&mut app.graph);
    // a second node, wired
    let b = graph::add_node(&mut app, Op::AdjustColor, Some((500.0, 0.0)));
    graph::settle(&mut app.graph);
    app.graph.connect(a, 0, b, 0).unwrap();
    graph::save(&app);
    graph::settle(&mut app.graph);
    // a widget typed into: one step for the word, none for the app's own changes
    graph::set_param(&mut app, b, "brightness", json!(3.0));
    graph::save(&app);
    graph::settle(&mut app.graph);
    app.graph.node_mut(b).unwrap().params.insert(graph::FAM_KEY.into(), json!(""));
    graph::save_auto(&app);
    graph::settle(&mut app.graph);
    assert!(keys(&mut app, &key(Key::Char('z'), true, false)));
    assert_eq!(app.graph.node(b).unwrap().num("brightness"), Some(0.0));
    assert!(keys(&mut app, &key(Key::Char('z'), true, false)));
    assert!(app.graph.wires.is_empty());
    assert!(keys(&mut app, &key(Key::Char('z'), true, false)));
    assert!(app.graph.node(b).is_none());
    assert!(keys(&mut app, &key(Key::Char('z'), true, false)));
    assert_eq!(app.graph.node(a).unwrap().x, 0.0);
    assert!(!app.graph.history.can_undo());
    // ⌘X forward again: the node is back where it was, then its wire
    assert!(keys(&mut app, &key(Key::Char('x'), true, false)));
    assert_eq!(app.graph.node(a).unwrap().x, 100.0);
    assert!(keys(&mut app, &key(Key::Char('x'), true, false)));
    assert_eq!(app.graph.node(b).map(|n| (n.x, n.op)), Some((500.0, Op::AdjustColor)));
    assert!(keys(&mut app, &key(Key::Char('x'), true, false)));
    assert_eq!(app.graph.input_of(b, 0), Some((a, 0)));
    // a change after an undo: no going forward
    assert!(keys(&mut app, &key(Key::Char('z'), true, false)));
    graph::set_param(&mut app, a, "brightness", json!(1.0));
    graph::save(&app);
    graph::settle(&mut app.graph);
    assert!(!app.graph.history.can_redo());
}

/// A node's text box is a real field only while nothing is over any of it: covered at a corner, its words are painted
/// (in the node's own layer, under what covers it).
#[test]
fn a_text_box_covered_anywhere_is_painted_not_a_field() {
    let mut app = app();
    let t = app.graph.add(Op::TextBox, 0.0, 0.0);
    assert_eq!(text_boxes(&app, app.graph.node(t).unwrap()).len(), 1);
    let r = widget_at(&app, t, "text");
    let a = app.graph.add(Op::AdjustColor, r.right() - 20.0, r.bottom() - 10.0);
    assert_eq!(text_boxes(&app, app.graph.node(t).unwrap()).len(), 0);
    // the cover taken away: a field again
    app.graph.nodes.retain(|n| n.id != a);
    assert_eq!(text_boxes(&app, app.graph.node(t).unwrap()).len(), 1);
}

/// A window without a GPU: what each frame would draw, written out.
struct Window {
    text: fluent::TextCtx,
    mem: fluent::UiMemory,
    input: Input,
    time: f32,
}

impl Window {
    const SIZE: (f32, f32) = (1440.0, 920.0);

    fn new() -> Self {
        Self { text: fluent::TextCtx::new(1.0), mem: Default::default(), input: Input::default(), time: 0.0 }
    }

    /// The scene once what was easing has come to rest, and the cursor over it.
    fn rest(&mut self, app: &mut App) -> (String, CursorKind, u8) {
        use std::fmt::Write;
        let (mut last, mut taken) = (String::new(), false);
        loop {
            let mut scene = fluent::Scene::default();
            let t = app.theme();
            self.time += 0.1;
            super::super::take_resize_cursor();
            let mut clipboard = fluent::ui::NoClipboard;
            let mut ui = Ui::new(&mut scene, &mut self.text, t, &self.input, &mut self.mem, &mut clipboard, 1.0, Self::SIZE, 0.1, self.time);
            fluent::el::set_theme(t);
            fluent::el::set_window_size(Self::SIZE.0, Self::SIZE.1);
            let view = super::super::root(app);
            let again = fluent::el::render(view, app, &mut ui);
            let (cursor, moving) = (ui.cursor, ui.animating);
            drop(ui);
            let mut out = String::new();
            for l in scene.layers.iter() {
                let images: Vec<_> = l.images.iter().map(|i| (i.image.0, i.inst)).collect();
                writeln!(out, "{:?} {images:?} {:?}", l.rects, l.glyphs).unwrap();
            }
            // (textures made in the background for the sizes drawn: in before the window counts as at rest; what is still
            // waiting after a frame that changed nothing is another test's, never drawn here)
            let still = out == last && !again && !moving;
            if still && (!crate::pics::settle(std::time::Duration::from_secs(5)) || taken) {
                return (out, cursor, super::super::take_resize_cursor());
            }
            taken = still;
            last = out;
        }
    }
}

#[test]
fn a_pointer_that_shows_nothing_new_needs_no_frame() {
    for scene in ["graph", "graph-pack", "graph-side-nodes", "graph-overlap"] {
        let dir = std::env::temp_dir().join(format!("korat-pointed-test-{}", std::process::id()));
        let mut app = App::new(dir, Arc::new(|| {}));
        crate::demo::load(&mut app, scene).unwrap();
        // (the spinner turns by the clock)
        app.graph.run = None;
        let mut w = Window::new();
        let mut rng = fastrand::Rng::with_seed(7);
        let mut at = (700.0, 400.0);
        w.input.pointer = Some(at);
        let mut drawn = w.rest(&mut app);
        let (mut skipped, mut shown) = (0, 0);
        for k in 0..160 {
            // (short moves, and now and then one across the window)
            let far = if k % 8 == 0 { 600.0 } else { 14.0 };
            at = ((at.0 + (rng.f32() - 0.5) * far).clamp(1.0, Window::SIZE.0 - 1.0), (at.1 + (rng.f32() - 0.5) * far).clamp(1.0, Window::SIZE.1 - 1.0));
            let shows = pointer_shows(&app, at);
            w.input.pointer = Some(at);
            let now = w.rest(&mut app);
            if shows {
                shown += 1;
            } else {
                skipped += 1;
                assert!(now == drawn, "{scene}: moved to {at:?} and the window changed");
            }
            drawn = now;
        }
        assert!(skipped > 20 && shown > 5, "{scene}: {skipped} skipped, {shown} drawn");
    }
}

#[test]
fn the_canvas_shows_what_the_pointer_is_on() {
    let dir = std::env::temp_dir().join(format!("korat-hover-test-{}", std::process::id()));
    let mut app = App::new(dir, Arc::new(|| {}));
    crate::demo::load(&mut app, "graph-comfy").unwrap();
    app.graph.zoom = 1.0;
    let mut w = Window::new();
    let mut at = |app: &mut App, p: Option<(f32, f32)>| {
        w.input.pointer = p;
        w.rest(app)
    };
    let (away, ..) = at(&mut app, None);
    let r = graph::view_rect().unwrap();
    let g = &app.graph;
    let n = g.nodes.iter().find(|n| n.op == Op::Quantize).unwrap();
    let gm = geom(n);
    let on = |x: f32, y: f32| (r.x + g.pan.0 + x * g.zoom, r.y + g.pan.1 + y * g.zoom);
    let wr = gm.widgets[0].1;
    let (widget, title, corner) = (on(wr.x + wr.w * 0.5, wr.y + wr.h * 0.5), on(n.x + 20.0, n.y + 18.0), on(gm.x + gm.w, gm.y + gm.h));
    let (scene, cursor, _) = at(&mut app, Some(widget));
    assert!(scene != away && cursor == CursorKind::Hand, "a number shows its arrows");
    // (the running step's mark turns by the clock: drawn until both fall into one of its positions)
    let same = (0..50).any(|_| {
        let (away, ..) = at(&mut app, None);
        let (scene, cursor, _) = at(&mut app, Some(title));
        scene == away && cursor == CursorKind::Grab
    });
    assert!(same, "a node's title is only taken to drag: nothing on it changes");
    assert_eq!(at(&mut app, Some(corner)).2, R | B, "a corner's resize cursor");
    app.graph.menu = Some(Menu { x: widget.0 + 300.0, y: widget.1 + 200.0, gx: 0.0, gy: 0.0, node: None, cell: None, io: None });
    at(&mut app, Some(widget));
    assert_ne!(at(&mut app, Some(widget)).1, CursorKind::Hand, "not under a menu");
}

/// A loose wire's search has what needs the wire first, a Preview among them; words find a node by its name in either language first.
#[test]
fn the_search_has_the_likeliest_first() {
    let mut app = App::new(std::env::temp_dir().join(format!("korat-flow-search-{}", std::process::id())), std::sync::Arc::new(|| {}));
    app.demo = true;
    let load = app.graph.add(Op::LoadImage, 0.0, 0.0);
    let at = |from| Search { x: 0.0, y: 0.0, gx: 0.0, gy: 0.0, from, to: None };
    let of_wire = found(&app, "", &at(Some((load, 0))));
    let place = |op: Op| of_wire.iter().position(|x| *x == op).unwrap_or(usize::MAX);
    assert!(place(Op::Preview) < 6 && place(Op::Resize) < 16, "{of_wire:?}");
    assert!(place(Op::Encode) > place(Op::Resize));
    for (words, op) in [("分割", Op::VisionSegment), ("segment", Op::VisionSegment), ("文本转语音", Op::Speak), ("text to speech", Op::Speak), ("load image", Op::LoadImage), ("upscale", Op::Upscale), ("预览", Op::Preview)] {
        assert_eq!(found(&app, words, &at(None)).first(), Some(&op), "{words}");
    }
    // (by what it was called, and by what others call it)
    let models: [(&[&str], Op); 7] = [
        (&["sam", "目标检测", "object detection"], Op::VisionSegment),
        (&["tts", "语音合成"], Op::Speak),
        (&["六视图", "多视图", "截图", "法线图"], Op::Render3d),
        (&["转盘", "turntable", "骨骼动画"], Op::Render3dVideo),
        (&["姿势"], Op::Render3d),
        (&["材质", "骨骼"], Op::LoadMesh),
        (&["导出"], Op::Save3d),
    ];
    let mut lost = Vec::new();
    for (words, op) in models {
        for w in words {
            // (the English of a description is looked in where the interface is English)
            let english = !crate::i18n::has_han(w) && [graph::def(op).title, graph::def(op).blurb].iter().any(|s| crate::i18n::english(s).to_lowercase().contains(w));
            let l = found(&app, w, &at(None));
            if !l.contains(&op) && !english {
                lost.push((op, w));
            }
        }
    }
    assert!(lost.is_empty(), "{lost:?}");
}

/// A slot that goes by its kind alone is called what is wired there.
#[test]
fn a_slot_is_called_what_is_there() {
    let mut app = app();
    let (film, size, cut) = (app.graph.add(Op::LoadVideo, 0.0, 0.0), app.graph.add(Op::Resize, 400.0, 0.0), app.graph.add(Op::VisionSegment, 800.0, 0.0));
    let of = |app: &App, id: u64, i: usize, out: bool| {
        let n = app.graph.node(id).unwrap();
        slot_words(&app.graph, n, i, out, if out { &def(n.op).outputs[i] } else { &def(n.op).inputs[i] })
    };
    assert_eq!([of(&app, size, 0, false), of(&app, size, 0, true)], ["图像", "图像"]);
    app.graph.connect(film, 0, size, 0).unwrap();
    app.graph.connect(size, 0, cut, 1).unwrap();
    assert_eq!([of(&app, size, 0, false), of(&app, size, 0, true), of(&app, cut, 1, false)], ["视频", "视频", "视频"]);
    assert_eq!([of(&app, cut, 0, true), of(&app, cut, 2, true)], ["遮罩", "标注图"], "a mask is one in a video too");
}

/// 运行这条分支 is there for an output node alone, one or among several selected; not for one that is bypassed.
#[test]
fn a_branch_is_run_from_its_output_node() {
    let mut app = app();
    let a = app.graph.add(Op::AdjustColor, 0.0, 0.0);
    let out = app.graph.add(Op::Preview, 400.0, 0.0);
    app.graph.connect(a, 0, out, 0).unwrap();
    let has = |items: Vec<Item>, words: &str| items.iter().any(|i| i.label == words);
    let menu = |app: &App, id: u64| node_items(app, app.graph.node(id).unwrap(), None);
    assert!(has(menu(&app, out), "运行这条分支") && !has(menu(&app, a), "运行这条分支"));
    assert!(has(menu(&app, a), "重新运行"));
    app.graph.sel = vec![a, out];
    assert!(has(packs::sel_items(&app), "运行选中的分支"));
    graph::toggle_bypass(&mut app, &[out]);
    assert!(!has(menu(&app, out), "运行这条分支") && !has(packs::sel_items(&app), "运行选中的分支"));
}
