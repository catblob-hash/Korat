//! What moves by itself: overlays coming and going, a dialog's height, switches and ticks. No GPU: the scene is read.

use fluent::el::*;
use fluent::gpu::{LAYER_BASE, LAYER_MODAL, LAYER_POPUP};
use fluent::ui::{Input, NoClipboard, Rect, UiMemory};
use fluent::{Color, Scene, TextCtx, Theme, Ui};

const DT: f32 = 1.0 / 60.0;
const GROUND: Color = Color::rgb(0x204060);
const SCRIM: Color = Color { r: 0, g: 0, b: 0, a: 120 };

#[derive(Default, Clone)]
struct App {
    menu: bool,
    dialog: Option<&'static str>,
    lines: usize,
    on: bool,
    late: bool,
    page: bool,
    turned: bool,
    clicks: Vec<&'static str>,
}

struct Rig {
    scene: Scene,
    /// The last frame's, which a window has on screen, and whether this one has it known.
    shown: Scene,
    keeps_what_is_shown: bool,
    text: TextCtx,
    mem: UiMemory,
    input: Input,
    views: usize,
    time: f32,
}

/// What a frame asked for: whether it only painted, and whether another is wanted.
struct Made {
    painted: bool,
    more: bool,
}

impl Rig {
    fn new() -> Self {
        Self { scene: Scene::default(), shown: Scene::default(), keeps_what_is_shown: false, text: TextCtx::new(1.0), mem: UiMemory::default(), input: Input::default(), views: 0, time: 0.0 }
    }

    /// A frame as the window makes them: the last tree painted again where that will do.
    fn frame(&mut self, app: &mut App, view: &dyn Fn(&App) -> El<App>) -> Made {
        std::mem::swap(&mut self.scene, &mut self.shown);
        self.scene.clear();
        self.time += DT;
        let mut clipboard = NoClipboard;
        let views = take_repaint_request();
        let mut ui = Ui::new(&mut self.scene, &mut self.text, Theme::dark(), &self.input, &mut self.mem, &mut clipboard, 1.0, (800.0, 600.0), DT, self.time);
        ui.was = self.keeps_what_is_shown.then_some(&self.shown);
        let (painted, again) = match if views { None } else { render_scrolled(app, &mut ui) } {
            Some(p) => (true, p.again),
            None => {
                self.views += 1;
                begin_views(false);
                (false, render(view(app), app, &mut ui))
            }
        };
        let more = again || ui.animating;
        if again {
            repaint();
        }
        self.input.end_frame();
        Made { painted, more }
    }

    /// The app changed: a frame with its views run.
    fn changed(&mut self, app: &mut App, view: &dyn Fn(&App) -> El<App>) -> Made {
        repaint();
        self.frame(app, view)
    }

    /// Frames until none is asked for, and how many that took.
    fn rest(&mut self, app: &mut App, view: &dyn Fn(&App) -> El<App>) -> usize {
        for n in 1..200 {
            if !self.frame(app, view).more {
                return n;
            }
        }
        panic!("it never comes to rest");
    }

    fn press(&mut self, app: &mut App, view: &dyn Fn(&App) -> El<App>, (x, y): (f32, f32)) {
        self.input.pointer = Some((x, y));
        self.input.down = true;
        self.input.pressed = true;
        self.frame(app, view);
        self.input.down = false;
        self.input.released = true;
        self.frame(app, view);
    }

    /// The boxes filled with `color`, however solid, from `layer` on in its band: where it is and how solid.
    fn boxes(&self, band: usize, color: Color) -> Vec<([f32; 4], u8)> {
        (0..32).flat_map(|slot| &self.scene.layers[band + slot].rects).filter(|r| (r.fill.r, r.fill.g, r.fill.b) == (color.r, color.g, color.b)).map(|r| (r.rect, r.fill.a)).collect()
    }

    /// Every box and glyph there is.
    fn all(&self) -> Vec<String> {
        self.scene.layers.iter().filter(|l| !(l.rects.is_empty() && l.glyphs.is_empty())).flat_map(|l| l.rects.iter().map(|r| format!("{r:?}")).chain(l.glyphs.iter().map(|g| format!("{g:?}")))).collect()
    }
}

/// The same scene, drawn by a window that has never been anywhere else.
fn drawn_afresh(app: &App, view: &dyn Fn(&App) -> El<App>) -> Vec<String> {
    let app = app.clone();
    let mut other = WindowRuntime::default();
    swap_window(&mut other);
    fluent::set_reduced_motion(true);
    let mut rig = Rig::new();
    let mut app = app;
    rig.frame(&mut app, view);
    rig.changed(&mut app, view);
    fluent::set_reduced_motion(false);
    swap_window(&mut other);
    rig.all()
}

fn menu(app: &App) -> El<App> {
    let mut root = div().child(div().key("anchor").size(100.0, 30.0)).child(div().key("page").size(300.0, 300.0).on_click(|a: &mut App| a.clicks.push("page")));
    if app.menu {
        root = root.child(col().key("menu").size(120.0, 80.0).bg(GROUND).child(text("open")).on_click(|a: &mut App| a.clicks.push("menu")).popover("anchor", Side::Below, Align::Start, 4.0, |a: &mut App| a.menu = false));
    }
    root
}

#[test]
fn a_menu_comes_from_its_anchor_and_ends_up_as_if_it_had_always_been_there() {
    let (mut rig, mut app) = (Rig::new(), App::default());
    rig.frame(&mut app, &menu);
    app.menu = true;
    let first = rig.changed(&mut app, &menu);
    let (at, solid) = rig.boxes(LAYER_POPUP, GROUND)[0];
    assert!(first.more && at[1] < 34.0 && at[1] >= 26.0 && solid > 0 && solid < 255, "{at:?} {solid}");
    // It is pressed where it will be, whatever it looks like.
    assert_eq!(rect_of("menu"), Some(Rect { x: 4.0, y: 34.0, w: 120.0, h: 80.0 }));
    let (mut last, mut strength, views) = (at[1], solid, rig.views);
    let mut frames = 1;
    loop {
        let made = rig.frame(&mut app, &menu);
        assert!(made.painted, "what only fades needs no views");
        let (at, solid) = rig.boxes(LAYER_POPUP, GROUND)[0];
        assert!(at[1] >= last && solid >= strength, "it goes one way: {last} to {}, {strength} to {solid}", at[1]);
        (last, strength) = (at[1], solid);
        frames += 1;
        if !made.more {
            break;
        }
    }
    assert!((8..=20).contains(&frames), "{frames} frames");
    assert_eq!(rig.views, views);
    assert_eq!(rig.all(), drawn_afresh(&app, &menu));
}

#[test]
fn a_menu_that_is_gone_fades_where_it_was_and_takes_no_press() {
    let (mut rig, mut app) = (Rig::new(), App::default());
    app.menu = true;
    rig.frame(&mut app, &menu);
    rig.rest(&mut app, &menu);
    app.menu = false;
    rig.changed(&mut app, &menu);
    let (at, solid) = rig.boxes(LAYER_POPUP, GROUND)[0];
    assert!(at == [4.0, 34.0, 120.0, 80.0] && solid > 0 && solid < 255, "{at:?} {solid}");
    assert!(!rig.scene.layers[LAYER_POPUP].glyphs.is_empty(), "with its words");
    rig.press(&mut app, &menu, (60.0, 60.0));
    assert_eq!(app.clicks, ["page"], "what is under it is pressed");
    let frames = rig.rest(&mut app, &menu);
    assert!(rig.boxes(LAYER_POPUP, GROUND).is_empty() && frames < 12, "{frames}");
    assert_eq!(rig.all(), drawn_afresh(&app, &menu));
}

#[test]
fn a_menu_closed_while_it_opens_goes_from_as_far_as_it_had_come() {
    let (mut rig, mut app) = (Rig::new(), App::default());
    rig.frame(&mut app, &menu);
    app.menu = true;
    rig.changed(&mut app, &menu);
    rig.frame(&mut app, &menu);
    let (at, solid) = rig.boxes(LAYER_POPUP, GROUND)[0];
    assert!(solid < 255);
    app.menu = false;
    rig.changed(&mut app, &menu);
    let (gone_at, left) = rig.boxes(LAYER_POPUP, GROUND)[0];
    assert!(gone_at == at && left < solid, "{at:?} {solid}, then {gone_at:?} {left}");
}

#[test]
fn what_follows_the_pointer_is_there_at_once_and_gone_at_once() {
    let view = |app: &App| {
        let mut root = div::<App>().child(div().key("page").size(10.0, 10.0));
        if app.menu {
            root = root.child(div().key("held").size(50.0, 50.0).bg(GROUND).popover_at(20.0, 20.0, |_| {}).still());
        }
        root
    };
    let (mut rig, mut app) = (Rig::new(), App::default());
    rig.frame(&mut app, &view);
    app.menu = true;
    rig.changed(&mut app, &view);
    assert_eq!(rig.boxes(LAYER_POPUP, GROUND), [([20.0, 20.0, 50.0, 50.0], 255)]);
    app.menu = false;
    rig.changed(&mut app, &view);
    assert!(rig.boxes(LAYER_POPUP, GROUND).is_empty());
}

/// A dialog named as asked, of a head, as many lines as there are and a foot.
fn dialogs(app: &App) -> El<App> {
    let mut root = div::<App>().child(div().key("page").size(800.0, 600.0));
    if let Some(name) = app.dialog {
        let body = col()
            .key(("dialog", name))
            .max_h(400.0)
            .child(div().h(40.0).shrink0())
            .child(col().key("lines").min_h(0.0).grow().scroll_y().children((0..app.lines).map(|_| div().h(20.0).shrink0())))
            .child(div().key("foot").h(30.0).shrink0());
        root = root.child(row().center().bg(SCRIM).child(div().w(300.0).bg(GROUND).clip().eases_height().child(body.grow().min_h(0.0))).modal_layer(None));
    }
    root
}

#[test]
fn a_dialog_in_anothers_place_leaves_what_is_behind_it_dimmed() {
    let (mut rig, mut app) = (Rig::new(), App { lines: 2, ..App::default() });
    rig.frame(&mut app, &dialogs);
    let scrim = |rig: &Rig| rig.boxes(LAYER_MODAL, SCRIM).iter().map(|(_, a)| *a).collect::<Vec<_>>();
    app.dialog = Some("one");
    rig.changed(&mut app, &dialogs);
    assert!(scrim(&rig)[0] < SCRIM.a, "it dims slowly");
    rig.rest(&mut app, &dialogs);
    assert_eq!(scrim(&rig), [SCRIM.a]);
    app.dialog = Some("two");
    rig.changed(&mut app, &dialogs);
    let boxes = rig.boxes(LAYER_MODAL, GROUND);
    assert_eq!(boxes.len(), 2, "the one going under the one coming");
    assert_eq!(scrim(&rig), [SCRIM.a]);
    rig.rest(&mut app, &dialogs);
    assert_eq!((rig.boxes(LAYER_MODAL, GROUND).len(), scrim(&rig)), (1, vec![SCRIM.a]));
    app.dialog = None;
    rig.changed(&mut app, &dialogs);
    assert!(scrim(&rig)[0] < SCRIM.a && scrim(&rig)[0] > 0);
    rig.rest(&mut app, &dialogs);
    assert!(rig.boxes(LAYER_MODAL, GROUND).is_empty() && scrim(&rig).is_empty());
    assert_eq!(rig.all(), drawn_afresh(&app, &dialogs));
}

#[test]
fn a_dialog_goes_from_one_height_to_another_with_its_foot_at_its_foot() {
    let (mut rig, mut app) = (Rig::new(), App { lines: 2, dialog: Some("one"), ..App::default() });
    rig.frame(&mut app, &dialogs);
    rig.rest(&mut app, &dialogs);
    let height = |rig: &Rig| rig.boxes(LAYER_MODAL, GROUND)[0].0[3];
    assert_eq!(height(&rig), 110.0);
    for (lines, to) in [(9, 250.0), (3, 130.0), (40, 400.0), (2, 110.0)] {
        let before = height(&rig);
        app.lines = lines;
        rig.changed(&mut app, &dialogs);
        let mut last = before;
        let mut between = 0;
        loop {
            let now = height(&rig);
            assert!(if to > before { now >= last && now <= to } else { now <= last && now >= to }, "{before} to {to}: {last}, then {now}");
            between += (now != before && now != to) as usize;
            let foot = rect_of("foot").expect("it has one");
            let dialog = rect_of(("dialog", "one")).expect("it is up");
            assert!((dialog.h - now).abs() < 1.0 && (foot.bottom() - dialog.bottom()).abs() < 1.0, "{before} to {to}: it is {now} high, {dialog:?} in it, its foot {foot:?}");
            assert!((dialog.y + dialog.h * 0.5 - 300.0).abs() <= 1.0, "in the middle of the window all the way");
            last = now;
            if !rig.frame(&mut app, &dialogs).more {
                break;
            }
        }
        assert!(between >= 5, "{before} to {to} by {between} heights");
        assert_eq!(height(&rig), to);
        assert_eq!(rig.all(), drawn_afresh(&app, &dialogs), "{lines} lines");
    }
    // Another dialog has a height of its own from the start.
    (app.dialog, app.lines) = (Some("two"), 12);
    rig.changed(&mut app, &dialogs);
    assert_eq!(rect_of(("dialog", "two")).expect("it is up").h, 310.0);
}

/// Its lines come once something answers (`late`); it has room for a few from the start.
fn steady(app: &App) -> El<App> {
    let lines = if app.late { app.lines } else { 0 };
    div().child(Sheet::new("steady", 300.0, "A dialog", "Close", |_: &mut App| {}).steady(260.0).child((0..lines).map(|_| div().h(20.0).shrink0())).foot(vec![div().key("foot").size(60.0, 32.0)]).build())
}

#[test]
fn a_dialog_with_room_for_an_answer_stays_as_high_as_it_was() {
    let (mut rig, mut app) = (Rig::new(), App { lines: 4, ..App::default() });
    rig.frame(&mut app, &steady);
    rig.rest(&mut app, &steady);
    let places = || (rect_of(("sheet", hash_key("steady"))).expect("it is up").h, rect_of("foot").expect("it has one").y);
    let empty = places();
    assert_eq!(empty.0, 260.0);
    app.late = true;
    rig.changed(&mut app, &steady);
    assert_eq!(places(), empty);
    rig.rest(&mut app, &steady);
    assert_eq!(places(), empty, "what came has its room already");
    // More than that is grown for, and only as far as the window goes.
    set_window_size(800.0, 600.0);
    app.lines = 12;
    rig.changed(&mut app, &steady);
    let mut heights = vec![260.0, places().0];
    while rig.frame(&mut app, &steady).more {
        heights.push(places().0);
    }
    let end = places().0;
    assert!(end > 400.0 && heights.windows(2).all(|w| w[1] >= w[0] && w[1] - w[0] <= (end - 260.0) * 0.25), "no step of it is a jump: {heights:?} to {end}");
    app.lines = 60;
    rig.changed(&mut app, &steady);
    rig.rest(&mut app, &steady);
    assert_eq!(places().0, 552.0);
}

/// Three tabs, the chosen one filled.
fn tabs(app: &App) -> El<App> {
    row().children((0..3).map(|i| div().key(("tab", i)).size(60.0, 20.0).when(i == app.lines, |e| e.bg(GROUND)).slides_in("tabs")))
}

#[test]
fn the_chosen_tabs_ground_goes_over_to_the_next_one() {
    let (mut rig, mut app) = (Rig::new(), App::default());
    rig.frame(&mut app, &tabs);
    assert!(!rig.frame(&mut app, &tabs).more, "it is there with its page");
    app.lines = 2;
    rig.changed(&mut app, &tabs);
    let mut stops = Vec::new();
    loop {
        let at = rig.boxes(LAYER_BASE, GROUND);
        assert_eq!((at.len(), at[0].1), (1, 255), "one ground, never fainter: {at:?}");
        stops.push(at[0].0[0]);
        if !rig.frame(&mut app, &tabs).more {
            break;
        }
    }
    assert!(stops.windows(2).all(|w| w[1] >= w[0]) && stops.iter().filter(|x| **x > 0.0 && **x < 120.0).count() >= 4, "{stops:?}");
    assert_eq!(rig.boxes(LAYER_BASE, GROUND)[0].0[0], 120.0);
}

/// Two of them on one page, their tabs of other widths, another one chosen in each.
fn two_rows_of_tabs(app: &App) -> El<App> {
    let tabs = |name: &'static str, w: f32, on: usize| row().children((0..3).map(move |i| div().key((name, i)).size(w, 20.0).when(i == on, |e| e.bg(GROUND)).slides_in("tabs")));
    col().child(tabs("first", 60.0, app.lines)).child(tabs("second", 50.0, 0))
}

#[test]
fn two_rows_of_tabs_do_not_share_a_ground() {
    let (mut rig, mut app) = (Rig::new(), App { lines: 1, ..App::default() });
    for _ in 0..3 {
        assert!(!rig.changed(&mut app, &two_rows_of_tabs).more, "neither is on its way to where the other's is");
        assert_eq!(rig.boxes(LAYER_BASE, GROUND).iter().map(|(r, _)| [r[0], r[2]]).collect::<Vec<_>>(), [[60.0, 60.0], [0.0, 50.0]]);
    }
    app.lines = 2;
    rig.changed(&mut app, &two_rows_of_tabs);
    rig.rest(&mut app, &two_rows_of_tabs);
    assert_eq!(rig.boxes(LAYER_BASE, GROUND).iter().map(|(r, _)| r[0]).collect::<Vec<_>>(), [120.0, 0.0]);
}

const OTHER: Color = Color::rgb(0x705030);

/// A rail, and beside it the page that was picked in it, as high as the window.
fn paged(app: &App) -> El<App> {
    let rail = col().w(100.0).children((0..2).map(|i| row().key(("rail", i)).h(30.0).at_once().when(i == app.lines, |e| e.bg(Color::rgb(0x112233))).on_click(move |a: &mut App| a.lines = i)));
    let page = col().w_full().h_full().bg(if app.lines == 0 { GROUND } else { OTHER }).child(text("page"));
    row().w_full().h(600.0).child(rail).child(col().key("side").flex1().h_full().child(page).turns(app.lines))
}

#[test]
fn a_page_gives_way_to_another_with_a_thin_fade_and_its_rail_at_once() {
    let (mut rig, mut app) = (Rig::new(), App::default());
    rig.frame(&mut app, &paged);
    assert!(!rig.frame(&mut app, &paged).more, "nothing to come from");
    rig.keeps_what_is_shown = true;
    app.lines = 1;
    rig.changed(&mut app, &paged);
    let mut left = Vec::new();
    loop {
        assert_eq!(rig.boxes(LAYER_BASE, Color::rgb(0x112233)), [([0.0, 30.0, 100.0, 30.0], 255)], "the rail's mark is where it belongs from the first frame on");
        assert_eq!(rig.boxes(LAYER_BASE, OTHER), [([100.0, 0.0, 700.0, 600.0], 255)], "the new page is all there: no frame lets the ground through");
        left.extend(rig.boxes(LAYER_BASE, GROUND).iter().map(|(_, a)| *a));
        if !rig.frame(&mut app, &paged).more {
            break;
        }
    }
    assert!(left[0] > 200 && left.windows(2).all(|w| w[1] <= w[0]) && (5..=9).contains(&left.len()), "the old one goes over it: {left:?}");
    assert!(rig.boxes(LAYER_BASE, GROUND).is_empty());
    assert_eq!(rig.all(), drawn_afresh(&app, &paged));

    fluent::set_reduced_motion(true);
    app.lines = 0;
    rig.changed(&mut app, &paged);
    assert!(rig.boxes(LAYER_BASE, OTHER).is_empty(), "at once with less motion");
    fluent::set_reduced_motion(false);
}

fn controls(app: &App) -> El<App> {
    row()
        .items_center()
        .gap(10.0)
        .child(switch(app.on, |a: &mut App| a.on = !a.on).key("switch"))
        .child(checkbox(app.on, |_: &mut App| {}).key("check"))
        .child(radio(app.on, |_: &mut App| {}).key("radio"))
        .child(icon("ChevronRight", 12.0).rotate(if app.turned { 90.0 } else { 0.0 }))
}

#[test]
fn a_switch_and_a_tick_go_over_and_are_then_as_they_always_were() {
    let (mut rig, mut app) = (Rig::new(), App::default());
    rig.frame(&mut app, &controls);
    assert!(!rig.frame(&mut app, &controls).more, "nothing moves on a page that just opened");
    let off = rig.all();
    // the knob, 12 wide
    let knob = |rig: &Rig| rig.scene.layers[LAYER_BASE].rects.iter().find(|r| r.rect[2] == 12.0 && r.rect[3] == 12.0).map(|r| r.rect[0]).expect("it has a knob");
    let start = knob(&rig);
    let switch = rect_of("switch").expect("laid out");
    rig.press(&mut app, &controls, (switch.x + 5.0, switch.y + 5.0));
    assert!(app.on);
    rig.input.pointer = None;
    let mut stops = vec![start];
    for _ in 0..40 {
        let made = rig.frame(&mut app, &controls);
        stops.push(knob(&rig));
        if !made.more {
            break;
        }
    }
    let end = *stops.last().expect("frames");
    assert_eq!(end - start, 18.0);
    assert!(stops.windows(2).all(|w| w[1] >= w[0]) && stops.iter().filter(|x| **x > start && **x < end).count() >= 4, "{stops:?}");
    assert_eq!(rig.all(), drawn_afresh(&app, &controls));
    app.on = false;
    rig.changed(&mut app, &controls);
    rig.rest(&mut app, &controls);
    assert_eq!(rig.all(), off);
}

#[test]
fn a_turned_icon_turns_in_few_drawings() {
    let (mut rig, mut app) = (Rig::new(), App::default());
    rig.frame(&mut app, &controls);
    let mut drawings = std::collections::HashSet::new();
    for turned in [true, false, true] {
        app.turned = turned;
        rig.changed(&mut app, &controls);
        for _ in 0..20 {
            drawings.extend(rig.scene.layers[LAYER_BASE].glyphs.iter().map(|g| g.uv));
            rig.frame(&mut app, &controls);
        }
    }
    assert!((4..=14).contains(&drawings.len()), "{}", drawings.len());
}

#[test]
fn what_was_waited_for_fades_in_and_what_came_with_its_page_does_not() {
    let view = |app: &App| {
        let mut root = div::<App>().key("root");
        if app.page {
            let mut page = col().key("a page").child(div().size(10.0, 10.0));
            if app.late {
                page = page.child(div().size(40.0, 40.0).bg(GROUND).arrives());
            }
            root = root.child(page);
        }
        root
    };
    let (mut rig, mut app) = (Rig::new(), App { page: true, ..App::default() });
    rig.frame(&mut app, &view);
    app.late = true;
    rig.changed(&mut app, &view);
    let solid = |rig: &Rig| rig.boxes(LAYER_BASE, GROUND)[0].1;
    assert!(solid(&rig) < 128);
    rig.rest(&mut app, &view);
    assert_eq!(solid(&rig), 255);
    (app.page, app.late) = (false, true);
    rig.changed(&mut app, &view);
    rig.changed(&mut app, &view);
    app.page = true;
    rig.changed(&mut app, &view);
    assert_eq!(solid(&rig), 255);
}

#[test]
fn with_reduce_motion_on_everything_is_where_it_ends_up_at_once() {
    fluent::set_reduced_motion(true);
    let (mut rig, mut app) = (Rig::new(), App { lines: 2, ..App::default() });
    rig.frame(&mut app, &dialogs);
    app.dialog = Some("one");
    let made = rig.changed(&mut app, &dialogs);
    assert_eq!((made.more, rig.boxes(LAYER_MODAL, GROUND)[0].1, rig.boxes(LAYER_MODAL, SCRIM)[0].1), (false, 255, SCRIM.a));
    app.lines = 9;
    let made = rig.changed(&mut app, &dialogs);
    assert_eq!((made.more, rig.boxes(LAYER_MODAL, GROUND)[0].0[3]), (false, 250.0));
    app.dialog = None;
    let made = rig.changed(&mut app, &dialogs);
    assert!(!made.more && rig.boxes(LAYER_MODAL, GROUND).is_empty());
    fluent::set_reduced_motion(false);
}
