//! The element layer, driven with scripted input and no GPU.

use fluent::el::*;
use fluent::ui::{Input, Key, KeyPress, NoClipboard, Rect, UiMemory};
use fluent::{Color, Scene, TextCtx, Theme, Ui, WheelAxis};
use std::sync::Arc;

#[derive(Default)]
struct App {
    clicks: Vec<&'static str>,
    open: bool,
}

struct Rig {
    scene: Scene,
    text: TextCtx,
    mem: UiMemory,
    input: Input,
    clipboard: NoClipboard,
    time: f32,
}

impl Rig {
    fn new() -> Self {
        Self { scene: Scene::default(), text: TextCtx::new(1.0), mem: UiMemory::default(), input: Input::default(), clipboard: NoClipboard, time: 0.0 }
    }

    fn frame<A: 'static>(&mut self, app: &mut A, view: &dyn Fn(&A) -> El<A>) {
        self.scene.clear();
        let mut ui = Ui::new(&mut self.scene, &mut self.text, Theme::dark(), &self.input, &mut self.mem, &mut self.clipboard, 1.0, (800.0, 600.0), 0.016, self.time);
        render(view(app), app, &mut ui);
        self.input.end_frame();
    }

    /// Rests the pointer on what carries this key, for long enough that hover text comes up, and says how many glyphs were drawn for it.
    fn rest_on(&mut self, app: &mut App, view: &dyn Fn(&App) -> El<App>, key: &'static str) -> usize {
        self.frame(app, view);
        let r = rect_of(key).expect("laid out");
        self.input.pointer = Some((r.x + r.w / 2.0, r.y + r.h / 2.0));
        self.frame(app, view);
        assert_eq!(self.hover_glyphs(), 0, "too soon, for {key}");
        self.time += 1.0;
        self.frame(app, view);
        self.hover_glyphs()
    }

    fn hover_glyphs(&self) -> usize {
        self.scene.layers[fluent::gpu::LAYER_TOOLTIP].glyphs.len()
    }

    /// A key on one frame, and the frame after it, which is when a focus request lands.
    fn key(&mut self, app: &mut App, view: &dyn Fn(&App) -> El<App>, key: Key, shift: bool) {
        self.input.keys.push(KeyPress { key, shift, cmd: false, alt: false, ctrl: false });
        self.frame(app, view);
        self.frame(app, view);
    }

    fn click(&mut self, app: &mut App, view: &dyn Fn(&App) -> El<App>, x: f32, y: f32) {
        self.input.pointer = Some((x, y));
        self.frame(app, view);
        self.input.pressed = true;
        self.input.down = true;
        self.frame(app, view);
        self.input.down = false;
        self.input.released = true;
        self.frame(app, view);
    }
}

fn rect_near(r: Rect, x: f32, y: f32, w: f32, h: f32) {
    assert!((r.x - x).abs() < 1.0 && (r.y - y).abs() < 1.0 && (r.w - w).abs() < 1.0 && (r.h - h).abs() < 1.0, "{r:?} is not ({x},{y},{w},{h})");
}

#[test]
fn flex_lays_out_like_flex() {
    let view = |_: &App| {
        row::<App>()
            .p(10.0)
            .gap(5.0)
            .child(div().key("a").w(100.0).h(40.0))
            .child(div().key("b").flex1().h(40.0))
            .child(div().key("c").w(50.0).self_stretch())
    };
    let mut rig = Rig::new();
    let mut app = App::default();
    rig.frame(&mut app, &view);
    rect_near(rect_of("a").unwrap(), 10.0, 10.0, 100.0, 40.0);
    rect_near(rect_of("b").unwrap(), 115.0, 10.0, 620.0, 40.0);
    rect_near(rect_of("c").unwrap(), 740.0, 10.0, 50.0, 580.0);
}

#[test]
fn a_click_goes_to_the_deepest_element_only() {
    let view = |_: &App| {
        div::<App>().child(
            row().key("row").h(40.0).on_click(|a: &mut App| a.clicks.push("row")).child(div().key("btn").w(30.0).h(30.0).on_click(|a: &mut App| a.clicks.push("btn"))),
        )
    };
    let mut rig = Rig::new();
    let mut app = App::default();
    rig.click(&mut app, &view, 10.0, 10.0);
    assert_eq!(app.clicks, ["btn"]);
    rig.click(&mut app, &view, 200.0, 10.0);
    assert_eq!(app.clicks, ["btn", "row"]);
}

#[test]
fn a_press_that_leaves_the_element_is_not_a_click() {
    let view = |_: &App| div::<App>().child(div().key("x").h(40.0).on_click(|a: &mut App| a.clicks.push("x")));
    let mut rig = Rig::new();
    let mut app = App::default();
    rig.input.pointer = Some((10.0, 10.0));
    rig.frame(&mut app, &view);
    rig.input.pressed = true;
    rig.input.down = true;
    rig.frame(&mut app, &view);
    rig.input.pointer = Some((10.0, 300.0));
    rig.input.down = false;
    rig.input.released = true;
    rig.frame(&mut app, &view);
    assert!(app.clicks.is_empty());
}

#[test]
fn popovers_sit_on_their_anchor_take_clicks_and_close_on_an_outside_press() {
    let view = |a: &App| {
        div::<App>()
            .child(div().key("anchor").w(100.0).h(30.0).ml(50.0).on_click(|a: &mut App| a.open = !a.open))
            .child(div().key("below").h(200.0).on_click(|a: &mut App| a.clicks.push("below")))
            .when(a.open, |e| {
                e.child(div().key("pop").w(120.0).h(60.0).on_click(|a: &mut App| a.clicks.push("pop")).popover("anchor", Side::Below, Align::Start, 4.0, |a: &mut App| a.open = false))
            })
    };
    let mut rig = Rig::new();
    let mut app = App::default();
    rig.click(&mut app, &view, 60.0, 10.0);
    assert!(app.open);
    rig.frame(&mut app, &view);
    rig.frame(&mut app, &view);
    rect_near(rect_of("pop").unwrap(), 50.0, 34.0, 120.0, 60.0);
    // It lies over `below`, and takes the click instead of it.
    rig.click(&mut app, &view, 60.0, 50.0);
    assert_eq!(app.clicks, ["pop"]);
    assert!(app.open);
    // Elsewhere, the press closes it and still lands.
    rig.click(&mut app, &view, 400.0, 150.0);
    assert!(!app.open);
    assert_eq!(app.clicks, ["pop", "below"]);
}

#[test]
fn a_right_press_outside_a_menu_closes_it_before_it_opens_another() {
    #[derive(Default)]
    struct App {
        menu: Option<(&'static str, f32)>,
    }
    let mut rig = Rig::new();
    let mut app = App::default();
    let view = |a: &App| {
        let mut page: El<App> = col().size(800.0, 600.0);
        for (at, key) in ["by handler", "in paint"].into_iter().enumerate() {
            let row: El<App> = row().key(key).size(800.0, 100.0);
            page = page.child(if at == 0 {
                row.on_context_menu(move |a: &mut App, e| a.menu = Some((key, e.x)))
            } else {
                row.child(custom(move |a: &mut App, ui: &mut Ui<'_>, r: Rect| if ui.input.right_pressed && ui.input.pointer.is_some_and(|(x, y)| r.contains(x, y)) { a.menu = Some((key, ui.input.pointer.unwrap().0)) }).size(800.0, 100.0))
            });
        }
        page.child(a.menu.map(|(_, x)| div().key("menu").size(50.0, 20.0).popover_at(x, 300.0, |a: &mut App| a.menu = None)))
    };
    let mut right = |app: &mut App, x: f32, y: f32| {
        rig.input.pointer = Some((x, y));
        rig.frame(app, &view);
        rig.input.right_pressed = true;
        rig.frame(app, &view);
        rig.frame(app, &view);
    };
    for (x, y, opened) in [(10.0, 50.0, "by handler"), (200.0, 50.0, "by handler"), (30.0, 150.0, "in paint"), (90.0, 150.0, "in paint"), (120.0, 50.0, "by handler")] {
        right(&mut app, x, y);
        assert_eq!(app.menu, Some((opened, x)));
    }
    right(&mut app, 130.0, 310.0);
    assert!(app.menu.is_some(), "one on the menu itself leaves it");
    right(&mut app, 400.0, 500.0);
    assert!(app.menu.is_none(), "one on nothing closes it");
}

#[test]
fn a_tray_nothing_dismisses_leaves_escape_to_the_menu_under_it() {
    let view = |a: &App| {
        div::<App>()
            .child(div().key("anchor").w(100.0).h(30.0))
            .when(a.open, |e| e.child(div().key("pop").w(120.0).h(60.0).popover("anchor", Side::Below, Align::Start, 4.0, |a: &mut App| a.open = false)))
            .child(div().key("tray").w(100.0).h(40.0).overlay_at(600.0, 10.0))
            .on_key_global(|a: &mut App, press| {
                if press.key == fluent::ui::Key::Escape {
                    a.clicks.push("global");
                }
                false
            })
    };
    let escape = fluent::ui::KeyPress { key: fluent::ui::Key::Escape, shift: false, cmd: false, alt: false, ctrl: false };
    let mut rig = Rig::new();
    let mut app = App { open: true, ..App::default() };
    rig.frame(&mut app, &view);
    rect_near(rect_of("tray").unwrap(), 600.0, 10.0, 100.0, 40.0);
    rig.input.keys.push(escape.clone());
    rig.frame(&mut app, &view);
    assert!(!app.open, "the menu under the tray closes");
    assert!(app.clicks.is_empty());
    // With no menu left, the tray does not swallow the key either.
    rig.input.keys.push(escape);
    rig.frame(&mut app, &view);
    assert_eq!(app.clicks, ["global"]);
    // And a press beside it goes where it was going, with the tray still up.
    rig.frame(&mut app, &view);
    assert!(rect_of("tray").is_some());
}

#[test]
fn a_press_on_the_anchor_does_not_close_and_reopen() {
    let view = |a: &App| {
        div::<App>()
            .child(div().key("anchor").w(100.0).h(30.0).on_click(|a: &mut App| a.open = !a.open))
            .when(a.open, |e| e.child(div().key("pop").w(120.0).h(60.0).popover("anchor", Side::Below, Align::Start, 4.0, |a: &mut App| a.open = false)))
    };
    let mut rig = Rig::new();
    let mut app = App::default();
    rig.click(&mut app, &view, 10.0, 10.0);
    assert!(app.open);
    rig.click(&mut app, &view, 10.0, 10.0);
    assert!(!app.open);
}

#[test]
fn a_scroller_scrolls_its_children_and_clips_their_clicks() {
    let view = |_: &App| {
        col::<App>().child(
            div()
                .key("list")
                .h(100.0)
                .scroll_y()
                .children((0..10).map(|i| div::<App>().key(("row", i)).h(50.0).shrink0().on_click(move |a: &mut App| a.clicks.push(if i == 0 { "zero" } else if i == 2 { "two" } else { "other" })))),
        )
    };
    let mut rig = Rig::new();
    let mut app = App::default();
    rig.input.pointer = Some((10.0, 10.0));
    rig.frame(&mut app, &view);
    rig.frame(&mut app, &view);
    let (_, content, viewport) = scroll_state("list").unwrap();
    assert_eq!((content, viewport), (500.0, 100.0));
    rig.input.scroll = -100.0;
    rig.input.scroll_is_pixels = true;
    rig.frame(&mut app, &view);
    rig.frame(&mut app, &view);
    rect_near(rect_of(("row", 2)).unwrap(), 0.0, 0.0, 800.0, 50.0);
    rig.click(&mut app, &view, 10.0, 10.0);
    assert_eq!(app.clicks, ["two"]);
    // Rows scrolled out of the box are not there to click, even where they would be.
    rig.click(&mut app, &view, 10.0, 300.0);
    assert_eq!(app.clicks, ["two"]);
}

#[test]
fn local_state_lasts_while_asked_for_and_ends_when_not() {
    let mut rig = Rig::new();
    let mut app = App::default();
    let keep = std::cell::Cell::new(true);
    let view = |_: &App| {
        if keep.get() {
            let v = use_state("counter", || 0);
            v.update(|x| *x += 1);
        }
        div::<App>()
    };
    rig.frame(&mut app, &view);
    rig.frame(&mut app, &view);
    assert_eq!(use_state("counter", || 100).get(), 2);
    keep.set(false);
    for _ in 0..4 {
        rig.frame(&mut app, &view);
    }
    assert_eq!(use_state("counter", || 100).get(), 100);
}

#[test]
fn text_wraps_at_the_box_and_pushes_siblings_down() {
    let long = "word ".repeat(100);
    let view = move |_: &App| {
        col::<App>().child(div().w(200.0).child(text(long.clone()).key("t"))).child(div().key("after").h(10.0))
    };
    let mut rig = Rig::new();
    let mut app = App::default();
    rig.frame(&mut app, &view);
    let t = rect_of("t").unwrap();
    assert_eq!(t.w, 200.0);
    assert!(t.h > 100.0, "{t:?}");
    assert_eq!(rect_of("after").unwrap().y, t.bottom());
}

#[test]
fn ellipsis_shrinks_in_a_row_and_keeps_siblings_in_view() {
    let long = "word ".repeat(100);
    let view = move |_: &App| {
        div::<App>().child(row().w(300.0).h(30.0).items_center().child(text(long.clone()).key("t").ellipsis().flex1()).child(div().key("end").w(40.0).h(10.0)))
    };
    let mut rig = Rig::new();
    let mut app = App::default();
    rig.frame(&mut app, &view);
    assert_eq!(rect_of("t").unwrap().w, 260.0);
    assert_eq!(rect_of("end").unwrap().x, 260.0);
}

#[test]
fn hover_handlers_hear_the_pointer_arrive_and_leave_once_each() {
    use std::cell::RefCell;
    use std::rc::Rc;
    let log: Rc<RefCell<Vec<bool>>> = Rc::default();
    let sink = log.clone();
    let view = move |_: &App| {
        let sink = sink.clone();
        div::<App>().child(div().key("h").h(40.0).on_hover_change(move |_: &mut App, on| sink.borrow_mut().push(on)))
    };
    let mut rig = Rig::new();
    let mut app = App::default();
    rig.input.pointer = Some((10.0, 300.0));
    rig.frame(&mut app, &view);
    rig.input.pointer = Some((10.0, 10.0));
    rig.frame(&mut app, &view);
    rig.frame(&mut app, &view);
    rig.input.pointer = Some((10.0, 300.0));
    rig.frame(&mut app, &view);
    assert_eq!(*log.borrow(), [true, false]);
}

#[test]
fn a_popover_limited_by_max_w_is_as_tall_as_its_wrapped_text() {
    let long = "A heading long enough that it has to wrap, because the panel may not be any wider than the limit it was given. ".repeat(3);
    let view = move |_: &App| -> El<App> {
        div()
            .child(div().key(1u32).w(10.0).h(10.0))
            .child(
                col()
                    .key(2u32)
                    .max_w(200.0)
                    .child(text(long.clone()))
                    .child(div().key(3u32).h(10.0))
                    .popover(1u32, Side::Below, Align::Start, 0.0, |_: &mut App| {}),
            )
    };
    let (mut rig, mut app) = (Rig::new(), App::default());
    rig.frame(&mut app, &view);
    rig.frame(&mut app, &view);
    let panel = rect_of(2u32).expect("the panel was laid out");
    let last = rect_of(3u32).expect("the last row was laid out");
    assert!((panel.w - 200.0).abs() < 1.0, "{panel:?}");
    assert!(panel.h > 60.0, "the text wraps to several lines: {panel:?}");
    assert!(last.bottom() <= panel.bottom() + 0.5, "the last row is inside: {last:?} {panel:?}");
}

#[test]
fn a_turn_of_the_wheel_stays_with_the_inner_scroller_and_the_next_one_goes_to_the_outer() {
    let view = |_: &App| -> El<App> {
        div().child(col().key(10u32).w(200.0).h(100.0).scroll_y().child(
            col().w(200.0).shrink0().child(col().key(20u32).w(200.0).h(60.0).shrink0().scroll_y().child(div().h(100.0).shrink0())).child(div().h(300.0).shrink0()),
        ))
    };
    let (mut rig, mut app) = (Rig::new(), App::default());
    rig.input.pointer = Some((50.0, 30.0));
    rig.frame(&mut app, &view);
    let wheel = |rig: &mut Rig, app: &mut App, delta: f32| {
        rig.input.scroll = delta;
        rig.input.scroll_is_pixels = true;
        rig.frame(app, &view);
        rig.input.scroll = 0.0;
        rig.frame(app, &view);
    };
    let offsets = || (scroll_state(10u32).map_or(0.0, |s| s.0), scroll_state(20u32).map_or(0.0, |s| s.0));

    // The inner one has 40 of room: it takes this all, and the outer one stays put.
    wheel(&mut rig, &mut app, -30.0);
    assert_eq!(offsets(), (0.0, 30.0));
    // It has 10 left. The rest of the turn goes nowhere, however long that lasts.
    for _ in 0..20 {
        rig.time += 0.1;
        wheel(&mut rig, &mut app, -30.0);
        assert_eq!(offsets(), (0.0, 40.0));
    }
    // After a rest the same way again is the outer one's, and stays so with the inner one under the pointer all the while.
    rig.time += 0.4;
    wheel(&mut rig, &mut app, -20.0);
    assert_eq!(offsets(), (20.0, 40.0));
    // Back at once is the same turn: what it began outside does not slip inside, though that lies under the pointer and has room.
    rig.time += 0.1;
    wheel(&mut rig, &mut app, 10.0);
    assert_eq!(offsets(), (10.0, 40.0));
    // After a rest the inner one unwinds first, and at its top it holds on to the turn as at its end, back and forth.
    rig.time += 0.4;
    wheel(&mut rig, &mut app, 25.0);
    wheel(&mut rig, &mut app, 25.0);
    wheel(&mut rig, &mut app, 25.0);
    assert_eq!(offsets(), (10.0, 0.0));
    wheel(&mut rig, &mut app, -5.0);
    wheel(&mut rig, &mut app, 25.0);
    assert_eq!(offsets(), (10.0, 0.0));
    // The pointer taken off it is meant for what it is over now, with no rest.
    rig.input.pointer = Some((50.0, 80.0));
    wheel(&mut rig, &mut app, -10.0);
    assert_eq!(offsets(), (20.0, 0.0));
    // Fingers coming down again are a turn of their own with no rest before it.
    rig.input.pointer = Some((50.0, 30.0));
    rig.input.scroll_began = true;
    wheel(&mut rig, &mut app, -5.0);
    assert_eq!(offsets(), (20.0, 5.0));
}

/// The inner one slides out from under a pointer at rest, as a reply being written moves it: the turn is still its own.
#[test]
fn a_turn_stays_with_what_moved_away_from_under_the_pointer() {
    let above = std::rc::Rc::new(std::cell::Cell::new(0.0f32));
    let pushed = above.clone();
    let view = move |_: &App| -> El<App> {
        div().child(col().key("around").w(200.0).h(200.0).scroll_y().child(div().h(pushed.get()).shrink0()).child(col().key("inside").w(200.0).h(60.0).shrink0().scroll_y().child(div().h(300.0).shrink0())).child(div().h(300.0).shrink0()))
    };
    let (mut rig, mut app) = (Rig::new(), App::default());
    rig.input.pointer = Some((50.0, 30.0));
    rig.input.scroll_is_pixels = true;
    rig.frame(&mut app, &view);
    let offsets = || (scroll_state("around").unwrap().0, scroll_state("inside").unwrap().0);
    rig.input.scroll = -10.0;
    rig.frame(&mut app, &view);
    above.set(100.0);
    rig.frame(&mut app, &view);
    rig.input.scroll = -10.0;
    rig.frame(&mut app, &view);
    assert_eq!(offsets(), (0.0, 20.0));
    rig.time += 1.0;
    rig.input.scroll = -10.0;
    rig.frame(&mut app, &view);
    assert_eq!(offsets(), (10.0, 20.0), "and the next one is not");
}

/// What a leaf scrolls takes part as an element does: one of the two moves, never both, and each way of scrolling keeps to itself.
#[test]
fn a_leaf_that_scrolls_and_the_page_around_it_never_move_together() {
    let offset = std::rc::Rc::new(std::cell::Cell::new((0.0f32, 0.0f32)));
    let own = offset.clone();
    let view = move |_: &App| -> El<App> {
        let own = own.clone();
        let leaf = custom(move |_: &mut App, ui: &mut Ui<'_>, r| {
            let (down, across) = own.get();
            own.set((ui.wheel(1, &r, WheelAxis::Down, down, 40.0), ui.wheel(2, &r, WheelAxis::Across, across, 40.0)));
        });
        div().child(col().key("page").w(200.0).h(100.0).scroll_y().child(leaf.w(200.0).h(60.0).shrink0()).child(div().h(300.0).shrink0()))
    };
    let (mut rig, mut app) = (Rig::new(), App::default());
    rig.input.pointer = Some((50.0, 30.0));
    rig.frame(&mut app, &view);
    rig.input.scroll_is_pixels = true;
    let page = || scroll_state("page").unwrap().0;
    for _ in 0..3 {
        rig.input.scroll = -30.0;
        rig.frame(&mut app, &view);
    }
    assert_eq!((offset.get(), page()), ((40.0, 0.0), 0.0));
    rig.input.scroll_x = -15.0;
    rig.frame(&mut app, &view);
    assert_eq!((offset.get(), page()), ((40.0, 15.0), 0.0));
    rig.time += 1.0;
    rig.input.scroll = -30.0;
    // (a frame that only scrolls hands the wheel out the same)
    rig.scroll_frame(&mut app).expect("nothing but the wheel");
    assert_eq!((offset.get(), page()), ((40.0, 15.0), 30.0));

    // A mouse's notch eases there, over the same few frames as anywhere.
    rig.time += 1.0;
    (rig.input.scroll, rig.input.scroll_is_pixels) = (20.0, false);
    rig.input.pointer = Some((50.0, 10.0));
    let mut seen = Vec::new();
    for _ in 0..12 {
        rig.frame(&mut app, &view);
        seen.push(offset.get().0);
    }
    assert!(seen[0] < 40.0 && seen[0] > 20.0 && seen.windows(2).all(|pair| pair[1] <= pair[0]), "{seen:?}");
    assert_eq!((*seen.last().unwrap(), page()), (20.0, 30.0));
}

#[test]
fn what_is_invisible_keeps_its_box_and_runs_but_is_not_drawn_and_takes_no_press() {
    let ran = Arc::new(std::sync::atomic::AtomicU32::new(0));
    let counted = ran.clone();
    let view = move |app: &App| {
        let counted = counted.clone();
        let tile = div::<App>()
            .key("tile")
            .absolute()
            .left(0.0)
            .top(0.0)
            .size(200.0, 200.0)
            .bg(fluent::Color::WHITE)
            .on_click(|app: &mut App| app.clicks.push("tile"))
            .child(text("under"))
            .child(div().absolute().left(0.0).top(0.0).size(10.0, 10.0).bg(fluent::Color::WHITE).opacity(0.5))
            .child(custom::<App>(move |_, _, _| {
                counted.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }).size(10.0, 10.0));
        div().size(800.0, 600.0).child(if app.open { tile.invisible() } else { tile })
    };
    let (mut rig, mut app) = (Rig::new(), App::default());
    rig.frame(&mut app, &view);
    assert!(rig.scene.counts().0 > 0 && rig.scene.counts().1 > 0);

    app.open = true;
    let before = ran.load(std::sync::atomic::Ordering::Relaxed);
    rig.frame(&mut app, &view);
    assert_eq!(rig.scene.counts(), (0, 0), "nothing of it is left to draw");
    assert!(ran.load(std::sync::atomic::Ordering::Relaxed) > before, "what keeps state as it paints goes on keeping it");
    rect_near(rect_of("tile").expect("its box"), 0.0, 0.0, 200.0, 200.0);
    rig.click(&mut app, &view, 50.0, 50.0);
    assert!(app.clicks.is_empty(), "{:?}", app.clicks);
}

#[test]
fn what_is_invisible_spends_no_layers_on_what_comes_after_it() {
    let tile = |key: &'static str| div::<App>().key(key).absolute().left(0.0).top(0.0).size(100.0, 100.0).bg(fluent::Color::WHITE);
    let layer_of_last = |rig: &Rig| rig.scene.layers.iter().rposition(|layer| !layer.rects.is_empty());
    let (mut rig, mut app) = (Rig::new(), App::default());
    let shown = |_: &App| div::<App>().size(800.0, 600.0).child(tile("under").child(div().absolute().size(1.0, 1.0).bg(fluent::Color::WHITE))).child(tile("over"));
    rig.frame(&mut app, &shown);
    let spent = layer_of_last(&rig);
    let hidden = |_: &App| div::<App>().size(800.0, 600.0).child(tile("under").child(div().absolute().size(1.0, 1.0).bg(fluent::Color::WHITE)).invisible()).child(tile("over"));
    rig.frame(&mut app, &hidden);
    assert!(layer_of_last(&rig) < spent, "{:?} against {spent:?}", layer_of_last(&rig));
}

#[test]
fn what_turns_invisible_gives_up_the_focus_and_is_passed_by() {
    let view = |app: &App| {
        let covered = div::<App>().child(button("inside"));
        col::<App>().child(if app.open { covered.invisible() } else { covered }).child(button("outside"))
    };
    let (mut rig, mut app) = (Rig::new(), App::default());
    rig.frame(&mut app, &view);
    rig.key(&mut app, &view, Key::Tab, false);
    assert_eq!(rig.mem.focus, hash_key("inside"));
    app.open = true;
    rig.frame(&mut app, &view);
    assert_eq!(rig.mem.focus, 0, "keys must not go on landing in something nobody can see");
    rig.key(&mut app, &view, Key::Tab, false);
    assert_eq!(rig.mem.focus, hash_key("outside"));
    rig.key(&mut app, &view, Key::Tab, false);
    assert_eq!(rig.mem.focus, hash_key("outside"), "the only stop left");
}

#[test]
fn a_surface_drawn_after_many_others_still_lies_over_their_text() {
    let view = |_: &App| {
        let many = (0..120).map(|_| div::<App>().absolute().left(0.0).top(0.0).size(100.0, 20.0).child(text("under"))).collect::<Vec<_>>();
        div::<App>().size(800.0, 600.0).children(many).child(div().absolute().left(0.0).top(0.0).size(800.0, 600.0).bg(fluent::Color::WHITE))
    };
    let (mut rig, mut app) = (Rig::new(), App::default());
    rig.frame(&mut app, &view);
    let text_top = rig.scene.layers.iter().rposition(|layer| !layer.glyphs.is_empty()).expect("text");
    let surface = rig.scene.layers.iter().rposition(|layer| !layer.rects.is_empty()).expect("the surface");
    assert!(surface > text_top, "a layer draws its boxes first, so sharing one puts the text over the surface: {surface} {text_top}");
}

#[test]
fn a_dialog_over_a_dialog_that_spent_many_layers_still_lies_over_its_text() {
    let view = |_: &App| {
        let many = (0..120).map(|_| div::<App>().absolute().left(0.0).top(0.0).size(100.0, 20.0).child(text("under"))).collect::<Vec<_>>();
        let lower = dialog(400.0, div().h(300.0).children(many), None);
        let upper = dialog(200.0, div().h(100.0), None);
        div::<App>().size(800.0, 600.0).child(lower).child(upper)
    };
    let (mut rig, mut app) = (Rig::new(), App::default());
    rig.frame(&mut app, &view);
    let text_top = rig.scene.layers.iter().rposition(|layer| !layer.glyphs.is_empty()).expect("text");
    let surface = rig.scene.layers.iter().rposition(|layer| layer.rects.iter().any(|inst| inst.rect[2] == 200.0)).expect("the upper dialog");
    assert!(surface > text_top, "{surface} {text_top}");
}

#[test]
fn a_flyout_over_many_others_still_lies_over_their_text() {
    let view = |_: &App| {
        let many = (0..120).map(|_| div::<App>().absolute().left(0.0).top(0.0).size(100.0, 20.0).child(text("under"))).collect::<Vec<_>>();
        let lower = flyout_panel::<App>().w(300.0).h(200.0).children(many).popover_at(10.0, 10.0, |_| {});
        let upper = flyout_panel::<App>().w(150.0).h(100.0).popover_at(10.0, 10.0, |_| {});
        div::<App>().size(800.0, 600.0).child(lower).child(upper)
    };
    let (mut rig, mut app) = (Rig::new(), App::default());
    rig.frame(&mut app, &view);
    let text_top = rig.scene.layers.iter().rposition(|layer| !layer.glyphs.is_empty()).expect("text");
    let surface = rig.scene.layers.iter().rposition(|layer| layer.rects.iter().any(|inst| inst.rect[2] == 150.0)).expect("the upper flyout");
    assert!(surface > text_top, "{surface} {text_top}");
}

#[test]
fn a_fade_and_an_invisible_reach_the_layers_made_after_they_began() {
    let lid = fluent::Color::rgb(0x123456);
    let shown = |fade: f32, hide: bool| {
        move |_: &App| {
            let faded = div::<App>().opacity(fade).child(div().absolute().left(0.0).top(0.0).size(50.0, 50.0).bg(lid));
            let hidden = div::<App>().child(div().absolute().left(100.0).top(0.0).size(60.0, 60.0).bg(lid));
            div::<App>().size(800.0, 600.0).child(faded).child(if hide { hidden.invisible() } else { hidden })
        }
    };
    let drawn = |rig: &Rig, width: f32| rig.scene.layers.iter().flat_map(|layer| &layer.rects).find(|inst| inst.rect[2] == width).map(|inst| inst.fill.a);
    let (mut rig, mut app) = (Rig::new(), App::default());
    rig.frame(&mut app, &shown(0.5, true));
    assert_eq!(drawn(&rig, 50.0), Some(128));
    assert_eq!(drawn(&rig, 60.0), None);
    rig.frame(&mut app, &shown(1.0, false));
    assert_eq!(drawn(&rig, 50.0), Some(255));
    assert_eq!(drawn(&rig, 60.0), Some(255));
}

#[test]
fn what_floats_over_the_page_is_solid_in_either_theme() {
    for theme in [fluent::Theme::dark(), fluent::Theme::light()] {
        assert_eq!(theme.flyout.a, 255);
        assert_eq!(theme.flyout_stroke.a, 255);
    }
}

fn button(key: &'static str) -> El<App> {
    div().key(key).w(60.0).h(20.0).on_click(move |app: &mut App| app.clicks.push(key))
}

#[test]
fn tab_walks_the_controls_in_document_order_and_comes_round() {
    let view = |_: &App| col::<App>().child(button("a")).child(row().child(button("b")).child(div().key("not a control").w(60.0).h(20.0))).child(button("c"));
    let (mut rig, mut app) = (Rig::new(), App::default());
    rig.frame(&mut app, &view);
    assert_eq!(rig.mem.focus, 0);
    for expected in ["a", "b", "c", "a"] {
        rig.key(&mut app, &view, Key::Tab, false);
        assert_eq!(rig.mem.focus, hash_key(expected), "{expected}");
        assert!(focus_visible());
    }
    rig.key(&mut app, &view, Key::Tab, true);
    assert_eq!(rig.mem.focus, hash_key("c"));
    rig.key(&mut app, &view, Key::Tab, true);
    assert_eq!(rig.mem.focus, hash_key("b"));
}

#[test]
fn what_cannot_be_used_is_not_a_stop() {
    let view = |_: &App| col::<App>().child(button("a")).child(button("off").disabled(true)).child(div().inert().child(button("under"))).child(button("hidden").w(0.0)).child(button("b"));
    let (mut rig, mut app) = (Rig::new(), App::default());
    rig.frame(&mut app, &view);
    rig.key(&mut app, &view, Key::Tab, false);
    rig.key(&mut app, &view, Key::Tab, false);
    assert_eq!(rig.mem.focus, hash_key("b"));
    rig.key(&mut app, &view, Key::Tab, false);
    assert_eq!(rig.mem.focus, hash_key("a"));
}

#[test]
fn a_click_that_only_stops_the_click_is_not_a_stop() {
    let view = |_: &App| col::<App>().child(div().key("panel").role(Role::GenericContainer).on_click(|_: &mut App| {}).child(button("a"))).child(button("b"));
    let (mut rig, mut app) = (Rig::new(), App::default());
    rig.frame(&mut app, &view);
    for expected in ["a", "b", "a"] {
        rig.key(&mut app, &view, Key::Tab, false);
        assert_eq!(rig.mem.focus, hash_key(expected), "{expected}");
    }
}

#[test]
fn tab_passes_by_what_says_so() {
    let view = |_: &App| col::<App>().child(button("a")).child(button("row").focusable().skip_tab(true)).child(button("b"));
    let (mut rig, mut app) = (Rig::new(), App::default());
    rig.frame(&mut app, &view);
    rig.key(&mut app, &view, Key::Tab, false);
    rig.key(&mut app, &view, Key::Tab, false);
    assert_eq!(rig.mem.focus, hash_key("b"));
    // It can still hold the focus, and Tab goes on from there.
    rig.click(&mut app, &view, 5.0, 25.0);
    assert_eq!(rig.mem.focus, hash_key("row"));
    rig.key(&mut app, &view, Key::Tab, false);
    assert_eq!(rig.mem.focus, hash_key("a"), "from a passed-by element the walk starts over");
}

#[test]
fn a_dialog_keeps_the_focus_inside_it() {
    let view = |_: &App| col::<App>().child(button("behind")).child(div().modal_layer(Some(std::rc::Rc::new(|_: &mut App| {}))).on_click(|_: &mut App| {}).child(button("one")).child(button("two")));
    let (mut rig, mut app) = (Rig::new(), App::default());
    rig.frame(&mut app, &view);
    for expected in ["one", "two", "one"] {
        rig.key(&mut app, &view, Key::Tab, false);
        assert_eq!(rig.mem.focus, hash_key(expected), "{expected}");
    }
}

#[test]
fn enter_and_space_press_what_holds_the_focus() {
    let view = |_: &App| col::<App>().child(button("a"));
    let (mut rig, mut app) = (Rig::new(), App::default());
    rig.frame(&mut app, &view);
    rig.key(&mut app, &view, Key::Enter, false);
    assert!(app.clicks.is_empty(), "nothing holds the focus yet");
    rig.key(&mut app, &view, Key::Tab, false);
    rig.key(&mut app, &view, Key::Enter, false);
    rig.key(&mut app, &view, Key::Char(' '), false);
    assert_eq!(app.clicks, ["a", "a"]);
    rig.key(&mut app, &view, Key::Char('x'), false);
    assert_eq!(app.clicks.len(), 2);
    rig.input.keys.push(KeyPress { key: Key::Enter, shift: false, cmd: true, alt: false, ctrl: false });
    rig.frame(&mut app, &view);
    assert_eq!(app.clicks.len(), 2, "a chord is a shortcut's");
}

#[test]
fn what_hears_a_key_first_can_keep_it_from_its_default() {
    let view = |_: &App| col::<App>().child(button("a").on_key(|app: &mut App, press| {
        app.clicks.push("heard");
        press.key == Key::Enter
    })).child(button("b"));
    let (mut rig, mut app) = (Rig::new(), App::default());
    rig.frame(&mut app, &view);
    rig.key(&mut app, &view, Key::Tab, false);
    rig.key(&mut app, &view, Key::Enter, false);
    assert_eq!(app.clicks, ["heard"]);
    rig.key(&mut app, &view, Key::Char(' '), false);
    assert_eq!(app.clicks, ["heard", "heard", "a"], "not taken, so it goes on to the default");
}

#[test]
fn a_text_field_is_a_stop_and_its_keys_stay_its_own() {
    let view = |_: &App| col::<App>().child(button("a")).child(field::<App>("name", "").build()).child(button("b"));
    let (mut rig, mut app) = (Rig::new(), App::default());
    rig.frame(&mut app, &view);
    rig.key(&mut app, &view, Key::Tab, false);
    rig.key(&mut app, &view, Key::Tab, false);
    let in_field = rig.mem.focus;
    assert_ne!(in_field, hash_key("a"));
    assert_ne!(in_field, hash_key("b"));
    assert!(text_input_focused());
    rig.key(&mut app, &view, Key::Enter, false);
    rig.key(&mut app, &view, Key::Char(' '), false);
    assert!(app.clicks.is_empty());
    rig.key(&mut app, &view, Key::Tab, false);
    assert_eq!(rig.mem.focus, hash_key("b"));
    rig.key(&mut app, &view, Key::Tab, true);
    assert_eq!(rig.mem.focus, in_field);
}

#[test]
fn a_widget_that_wants_tab_keeps_it() {
    let view = |_: &App| col::<App>().child(button("a")).child(custom::<App>(|_, _, _| {}).key("terminal").w(60.0).h(20.0).focus_under(77).keeps_tab()).child(button("b"));
    let (mut rig, mut app) = (Rig::new(), App::default());
    rig.frame(&mut app, &view);
    rig.key(&mut app, &view, Key::Tab, false);
    rig.key(&mut app, &view, Key::Tab, false);
    assert_eq!(rig.mem.focus, 77, "it can be reached");
    rig.key(&mut app, &view, Key::Tab, false);
    assert_eq!(rig.mem.focus, 77, "and Tab stays there, for the shell");
}

#[test]
fn focus_only_shows_for_the_keyboard() {
    let view = |_: &App| col::<App>().child(button("a")).child(button("b").focusable());
    let (mut rig, mut app) = (Rig::new(), App::default());
    rig.frame(&mut app, &view);
    rig.key(&mut app, &view, Key::Tab, false);
    assert!(focus_visible());
    rig.click(&mut app, &view, 5.0, 25.0);
    assert_eq!(rig.mem.focus, hash_key("b"));
    assert!(!focus_visible(), "a press takes it away");
}

#[test]
fn tab_starts_from_what_was_last_pressed() {
    let view = |_: &App| col::<App>().child(button("a")).child(button("b")).child(button("c"));
    let (mut rig, mut app) = (Rig::new(), App::default());
    rig.frame(&mut app, &view);
    rig.click(&mut app, &view, 5.0, 25.0);
    assert_eq!(rig.mem.focus, 0, "a plain button doesn't keep focus on a press");
    rig.key(&mut app, &view, Key::Tab, false);
    assert_eq!(rig.mem.focus, hash_key("c"));
}

#[test]
fn a_stop_out_of_view_is_scrolled_to() {
    let view = |_: &App| col::<App>().h(100.0).child(col().key("list").h(100.0).scroll_y().children((0..20).map(|i| div().key(("row", i)).h(30.0).shrink0().on_click(|_: &mut App| {}))));
    let (mut rig, mut app) = (Rig::new(), App::default());
    rig.frame(&mut app, &view);
    for _ in 0..8 {
        rig.key(&mut app, &view, Key::Tab, false);
    }
    assert_eq!(rig.mem.focus, hash_key(("row", 7)));
    for _ in 0..60 {
        rig.frame(&mut app, &view);
    }
    let row = rect_of(("row", 7)).expect("laid out");
    assert!(row.y >= 0.0 && row.bottom() <= 100.5, "{row:?}");
}

#[test]
fn what_shows_under_a_pointer_shows_for_the_keyboard() {
    use std::cell::Cell;
    use std::rc::Rc;
    let painted = Rc::new(Cell::new(false));
    let view = {
        let painted = painted.clone();
        move |_: &App| {
            let painted = painted.clone();
            row::<App>().child(button("a")).child(button("action").reveal_on_parent_hover().child(custom::<App>(move |_, _, _| painted.set(true)).w(4.0).h(4.0)))
        }
    };
    let (mut rig, mut app) = (Rig::new(), App::default());
    rig.frame(&mut app, &view);
    assert!(!painted.get());
    rig.key(&mut app, &view, Key::Tab, false);
    assert!(!painted.get());
    rig.key(&mut app, &view, Key::Tab, false);
    assert_eq!(rig.mem.focus, hash_key("action"));
    assert!(painted.get());
}

#[test]
fn a_sideways_scroller_moves_what_does_not_fit_and_stops_at_its_ends() {
    let mut rig = Rig::new();
    let mut app = App::default();
    let view = |_: &App| -> El<App> {
        let content = row().child(div().key("first").w(300.0).h(30.0).shrink0()).child(div().key("last").w(300.0).h(30.0).shrink0());
        div().child(col().w(400.0).child(sideways("strip", content)))
    };
    rig.frame(&mut app, &view);
    rig.frame(&mut app, &view);
    let start = rect_of("last").unwrap();
    assert_eq!(start.x, 300.0, "laid out at its natural width, not squeezed or wrapped");
    rig.input.pointer = Some((100.0, 10.0));
    rig.frame(&mut app, &view);
    rig.input.scroll_is_pixels = true;
    rig.input.scroll_x = -50.0;
    rig.frame(&mut app, &view);
    rig.frame(&mut app, &view);
    assert_eq!(rect_of("last").unwrap().x, 250.0, "the wheel moves it");
    // As a browser reads it, Shift turns the plain wheel sideways.
    rig.input.shift = true;
    rig.input.scroll = -20.0;
    rig.input.scroll_is_pixels = true;
    rig.frame(&mut app, &view);
    rig.input.shift = false;
    rig.frame(&mut app, &view);
    assert_eq!(rect_of("last").unwrap().x, 230.0);
    rig.input.scroll_x = -100_000.0;
    rig.frame(&mut app, &view);
    rig.frame(&mut app, &view);
    assert_eq!(rect_of("last").unwrap().right(), 400.0, "and it stops at the end");
    rig.input.scroll_x = 100_000.0;
    rig.frame(&mut app, &view);
    rig.frame(&mut app, &view);
    assert_eq!(rect_of("first").unwrap().x, 0.0, "and at the start");
}

#[test]
fn a_select_can_set_each_option_in_its_own_family() {
    let mut rig = Rig::new();
    let mut app = App::default();
    let view = |_: &App| -> El<App> {
        select_in_fonts("fonts", vec![Arc::from("Default"), Arc::from("Menlo")], vec![None, Some(Arc::from("Menlo"))], 0, |_: &mut App, _| {}).w(200.0)
    };
    rig.frame(&mut app, &view);
    let anchor = rect_of(hash_key(("select", hash_key("fonts")))).expect("the trigger");
    rig.click(&mut app, &view, anchor.x + 20.0, anchor.y + 10.0);
    rig.frame(&mut app, &view);
    rig.frame(&mut app, &view);
    assert!(rect_of(("select-panel", hash_key(("select", hash_key("fonts"))))).is_some(), "it opened, and paints without a word in the interface font's stack failing");
}

#[test]
fn hovering_something_with_a_tooltip_draws_no_text_for_it() {
    let mut rig = Rig::new();
    let mut app = App::default();
    let view = |_: &App| div::<App>().child(icon_button::<App>("X", "Close the window").key("close")).child(button("stop").tooltip("Stops the run"));
    rig.frame(&mut app, &view);
    for key in ["close", "stop"] {
        assert_eq!(rig.rest_on(&mut app, &view, key), 0, "{key}");
    }
}

// No spaces, so that a glyph is drawn for each character.
const LONG: &str = "/Users/somebody/projects/a-very-long-directory-name/that-goes-on/and-on/and-on/until-it-can-not-fit.rs";

#[test]
fn a_line_too_long_for_its_box_comes_up_whole_on_hover_and_one_that_fits_does_not() {
    let mut rig = Rig::new();
    let mut app = App::default();
    let view = |_: &App| col::<App>().child(text(LONG).key("cut").ellipsis().w(120.0)).child(text("short").key("fits").ellipsis().w(120.0));
    assert_eq!(rig.rest_on(&mut app, &view, "fits"), 0);
    rig.input.pointer = None;
    assert_eq!(rig.rest_on(&mut app, &view, "cut"), LONG.chars().count());
}

#[test]
fn hover_text_waits_for_the_pointer_to_rest() {
    let mut rig = Rig::new();
    let mut app = App::default();
    let view = |_: &App| col::<App>().child(text(LONG).key("cut").ellipsis().w(120.0)).child(text(LONG).key("other").ellipsis().w(120.0));
    rig.frame(&mut app, &view);
    let (first, other) = (rect_of("cut").expect("laid out"), rect_of("other").expect("laid out"));
    rig.input.pointer = Some((first.x + 4.0, first.y + 4.0));
    rig.frame(&mut app, &view);
    rig.time += 0.3;
    rig.frame(&mut app, &view);
    assert_eq!(rig.hover_glyphs(), 0);
    // Moving on to another line starts over.
    rig.input.pointer = Some((other.x + 4.0, other.y + 4.0));
    rig.time += 0.3;
    rig.frame(&mut app, &view);
    assert_eq!(rig.hover_glyphs(), 0);
    rig.time += 0.5;
    rig.frame(&mut app, &view);
    assert_eq!(rig.hover_glyphs(), LONG.chars().count());
}

#[test]
fn what_a_line_is_cut_from_comes_up_in_its_place_and_only_while_it_is_cut() {
    let mut rig = Rig::new();
    let mut app = App::default();
    let view = |_: &App| {
        col::<App>()
            .child(row::<App>().full_text(LONG).w(120.0).child(text("a-name-a-good-deal-wider-than-its-box-here.rs").key("cut").ellipsis()))
            .child(row::<App>().full_text(LONG).w(120.0).child(text("name.rs").key("fits").ellipsis()))
    };
    assert_eq!(rig.rest_on(&mut app, &view, "fits"), 0);
    rig.input.pointer = None;
    assert_eq!(rig.rest_on(&mut app, &view, "cut"), LONG.chars().count());
}

#[test]
fn hover_text_beside_cut_text_gives_way_to_it_only_while_the_line_is_cut() {
    const WHERE: &str = "/somewhere/else";
    const BOTH: &str = "both-of-them-at-once";
    let mut rig = Rig::new();
    let mut app = App::default();
    let view = |_: &App| {
        col::<App>()
            .child(text("name.rs").key("fits").ellipsis().w(120.0).hover_text(WHERE).cut_text(BOTH))
            .child(text(LONG).key("cut").ellipsis().w(120.0).hover_text(WHERE).cut_text(BOTH))
    };
    assert_eq!(rig.rest_on(&mut app, &view, "fits"), WHERE.chars().count());
    rig.input.pointer = None;
    assert_eq!(rig.rest_on(&mut app, &view, "cut"), BOTH.chars().count());
}

#[test]
fn a_disabled_reason_comes_up_with_or_without_a_click_handler_and_a_plain_name_does_not() {
    const WHY: &str = "Project-is-being-deleted";
    let mut rig = Rig::new();
    let mut app = App::default();
    let view = |_: &App| {
        col::<App>()
            .child(div::<App>().key("still").size(40.0, 30.0).disabled(true).disabled_reason(WHY))
            .child(button("pressable").disabled(true).on_click(|_: &mut App| {}).disabled_reason(WHY))
            .child(button("named").disabled(true).tooltip("Delete"))
            .child(div::<App>().key("none").size(40.0, 30.0).maybe_disabled_reason(None::<&str>))
    };
    assert_eq!(rig.rest_on(&mut app, &view, "still"), WHY.chars().count());
    rig.input.pointer = None;
    assert_eq!(rig.rest_on(&mut app, &view, "pressable"), WHY.chars().count());
    rig.input.pointer = None;
    assert_eq!(rig.rest_on(&mut app, &view, "named"), 0);
    rig.input.pointer = None;
    assert_eq!(rig.rest_on(&mut app, &view, "none"), 0);
}

#[test]
fn a_press_ends_hover_text_until_the_pointer_moves_on_but_not_on_something_disabled() {
    const WHY: &str = "Not-now";
    let mut rig = Rig::new();
    let mut app = App::default();
    let view = |_: &App| {
        col::<App>()
            .child(row::<App>().key("live").w(120.0).on_click(|_: &mut App| {}).child(text(LONG).ellipsis()))
            .child(div::<App>().key("away").size(40.0, 30.0))
            .child(div::<App>().key("still").size(40.0, 30.0).disabled(true).disabled_reason(WHY))
    };
    assert_eq!(rig.rest_on(&mut app, &view, "live"), LONG.chars().count());
    let (x, y) = rig.input.pointer.expect("resting");
    rig.click(&mut app, &view, x, y);
    rig.time += 1.0;
    rig.frame(&mut app, &view);
    assert_eq!(rig.hover_glyphs(), 0, "after the press");
    let away = rect_of("away").expect("laid out");
    rig.input.pointer = Some((away.x + 2.0, away.y + 2.0));
    rig.frame(&mut app, &view);
    rig.input.pointer = Some((x, y));
    rig.frame(&mut app, &view);
    rig.time += 1.0;
    rig.frame(&mut app, &view);
    assert_eq!(rig.hover_glyphs(), LONG.chars().count(), "after moving off and back");

    rig.input.pointer = None;
    assert_eq!(rig.rest_on(&mut app, &view, "still"), WHY.chars().count());
    let (x, y) = rig.input.pointer.expect("resting");
    rig.click(&mut app, &view, x, y);
    rig.time += 1.0;
    rig.frame(&mut app, &view);
    assert_eq!(rig.hover_glyphs(), WHY.chars().count(), "a press does nothing on it, so the reason stays");
}

#[test]
fn hover_text_wraps_inside_the_window_and_lies_over_a_portal() {
    let words = format!("{LONG} {LONG} {LONG} {LONG} {LONG} {LONG}");
    let mut rig = Rig::new();
    let mut app = App::default();
    let shown = words.clone();
    let view = move |_: &App| {
        col::<App>().p(0.0).child(text(shown.clone()).key("cut").ellipsis().w(120.0)).child(div::<App>().popover_at(300.0, 40.0, |_: &mut App| {}).size(300.0, 200.0).bg(fluent::Color::WHITE))
    };
    rig.frame(&mut app, &view);
    let r = rect_of("cut").expect("laid out");
    rig.input.pointer = Some((r.x + 4.0, r.y + 4.0));
    rig.frame(&mut app, &view);
    rig.time += 1.0;
    rig.frame(&mut app, &view);
    let glyphs = &rig.scene.layers[fluent::gpu::LAYER_TOOLTIP].glyphs;
    assert!(!glyphs.is_empty());
    let distinct: std::collections::BTreeSet<i32> = glyphs.iter().map(|g| g.pos[1] as i32).collect();
    assert!(distinct.len() > 1, "more than one line: {distinct:?}");
    for g in glyphs {
        assert!(g.pos[0] >= 0.0 && g.pos[0] < 800.0 && g.pos[1] >= 0.0 && g.pos[1] < 600.0, "{:?}", g.pos);
    }
}

// ---------------------------------------------------------------- frames that only scroll, and layouts kept

thread_local! {
    static VIEWS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

impl Rig {
    /// A frame that tries to only scroll, as the app's loop does when nothing but the wheel has happened.
    fn scroll_frame(&mut self, app: &mut App) -> Option<Scrolled> {
        self.scene.clear();
        let mut ui = Ui::new(&mut self.scene, &mut self.text, Theme::dark(), &self.input, &mut self.mem, &mut self.clipboard, 1.0, (800.0, 600.0), 0.016, self.time);
        let scrolled = render_scrolled(app, &mut ui);
        self.input.end_frame();
        scrolled
    }
}

fn counted_list(_: &App) -> El<App> {
    VIEWS.set(VIEWS.get() + 1);
    col::<App>().child(
        div()
            .key("list")
            .h(100.0)
            .scroll_y()
            .children((0..10).map(|i| div::<App>().key(("row", i)).h(50.0).shrink0().bg(fluent::Color::rgb(0x10_0000 * (i + 1))).on_click(move |a: &mut App| a.clicks.push(if i == 2 { "two" } else { "other" })))),
    )
}

#[test]
fn a_frame_that_only_scrolls_moves_what_was_laid_out_without_running_the_view() {
    let mut rig = Rig::new();
    let mut app = App::default();
    rig.input.pointer = Some((10.0, 10.0));
    rig.frame(&mut app, &counted_list);
    rig.frame(&mut app, &counted_list);
    let views = VIEWS.get();
    rig.input.scroll = -100.0;
    rig.input.scroll_is_pixels = true;
    let scrolled = rig.scroll_frame(&mut app).expect("only the wheel happened");
    assert!(!scrolled.moving && !scrolled.again);
    assert_eq!(VIEWS.get(), views, "the view did not run");
    assert_eq!(scroll_state("list").unwrap().0, 100.0);
    rect_near(rect_of(("row", 2)).unwrap(), 0.0, 0.0, 800.0, 50.0);
    // What is drawn is where it now is: the third row's fill at the top.
    let top: Vec<u8> = rig.scene.layers[fluent::gpu::LAYER_BASE].rects.iter().filter(|r| r.rect[1] == 0.0 && r.rect[3] == 50.0).map(|r| r.fill.r).collect();
    assert_eq!(top, [0x30]);
    // And what the pointer lands on, once the views have run again.
    rig.click(&mut app, &counted_list, 10.0, 10.0);
    assert_eq!(app.clicks, ["two"]);
}

#[test]
fn a_frame_that_only_scrolls_goes_no_further_than_what_was_built() {
    let view = |app: &App| {
        // Only the first three rows' worth is built, as a virtual list builds what is near the viewport.
        scroll_coverage("list", f32::NEG_INFINITY, 150.0);
        counted_list(app)
    };
    let mut rig = Rig::new();
    let mut app = App::default();
    rig.input.pointer = Some((10.0, 10.0));
    rig.frame(&mut app, &view);
    rig.frame(&mut app, &view);
    rig.input.scroll = -40.0;
    rig.input.scroll_is_pixels = true;
    assert!(rig.scroll_frame(&mut app).is_some(), "40 down still shows only what was built");
    rig.input.scroll = -40.0;
    rig.input.scroll_is_pixels = true;
    assert!(rig.scroll_frame(&mut app).is_none(), "180 is past it");
    assert_eq!(scroll_state("list").unwrap().0, 40.0, "and the frame that gave up moved nothing");
}

#[test]
fn anything_but_the_wheel_needs_the_views() {
    let mut rig = Rig::new();
    let mut app = App::default();
    rig.input.pointer = Some((10.0, 10.0));
    rig.frame(&mut app, &counted_list);
    rig.input.scroll = -50.0;
    rig.input.pressed = true;
    assert!(rig.scroll_frame(&mut app).is_none(), "a press");
    // (the pointer moving alone is not one of them: `a_pointer_move_paints_unless_something_hears_it`)
    rig.frame(&mut app, &counted_list);
    repaint();
    rig.input.scroll = -50.0;
    assert!(rig.scroll_frame(&mut app).is_none(), "a view asked for a frame");
}

#[test]
fn a_pointer_move_paints_unless_something_hears_it() {
    let heard = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
    let sink = heard.clone();
    let view = move |_: &App| {
        VIEWS.set(VIEWS.get() + 1);
        let sink = sink.clone();
        col::<App>().child(div().key("plain").h(40.0).hover_bg(fluent::Color::rgb(0x20_2020))).child(div().key("heard").h(40.0).on_hover_change(move |_: &mut App, on| sink.borrow_mut().push(on)))
    };
    let mut rig = Rig::new();
    let mut app = App::default();
    rig.input.pointer = Some((10.0, 300.0));
    rig.frame(&mut app, &view);
    let views = VIEWS.get();
    rig.input.pointer = Some((10.0, 20.0));
    assert!(rig.scroll_frame(&mut app).is_some(), "onto what only paints its hover");
    assert_eq!(VIEWS.get(), views, "the view did not run");
    let hovered = rig.scene.layers.iter().flat_map(|l| &l.rects).any(|r| r.fill.r == 0x20 && r.rect[1] == 0.0);
    assert!(hovered, "and the hover is painted where the pointer now is");
    rig.input.pointer = Some((10.0, 60.0));
    assert!(rig.scroll_frame(&mut app).is_none(), "onto what hears the pointer arrive");
    rig.frame(&mut app, &view);
    assert_eq!(*heard.borrow(), [true]);
}

fn rows_view(texts: &[String]) -> El<App> {
    col::<App>().w(400.0).children(texts.iter().enumerate().map(|(i, t)| {
        col::<App>().key(("memo-row", i)).p(6.0).gap(4.0).child(text(t.clone())).child(row::<App>().gap(8.0).child(icon(fluent::ui::Icon::Check, 12.0)).child(text("meta").ellipsis()))
    }))
}

#[test]
fn rows_that_come_out_the_same_keep_their_layout_and_land_where_a_fresh_layout_puts_them() {
    let long = "words that wrap across the column more than once, as a reply does when it runs on for a while ".repeat(3);
    let mut texts: Vec<String> = (0..6).map(|i| format!("row {i}: {long}")).collect();
    let mut rig = Rig::new();
    let mut app = App::default();
    let shown = std::cell::RefCell::new(texts.clone());
    let view = |_: &App| rows_view(&shown.borrow());
    rig.frame(&mut app, &view);
    rig.frame(&mut app, &view);
    assert_eq!(last_render_phases().laid_out, 0, "nothing changed");
    // A token lands in the second row: that row is laid out again, and everything under it moves down with it.
    texts[1].push_str("and a few more words, enough for another line of it");
    *shown.borrow_mut() = texts.clone();
    rig.frame(&mut app, &view);
    let some = last_render_phases().laid_out;
    let kept: Vec<Rect> = (0..6).map(|i| rect_of(("memo-row", i)).unwrap()).collect();
    set_layout_kept(false);
    rig.frame(&mut app, &view);
    set_layout_kept(true);
    let fresh: Vec<Rect> = (0..6).map(|i| rect_of(("memo-row", i)).unwrap()).collect();
    let all = last_render_phases().laid_out;
    assert!(some * 2 < all, "one row of six: {some} of {all}");
    assert_eq!(kept, fresh);
}

#[test]
fn a_width_limit_from_last_frame_gives_way_when_the_room_shrinks() {
    let long = "a line long enough to be held to its widest, and then some more words to be sure of it ".repeat(2);
    let width = std::cell::Cell::new(800.0f32);
    // Stretched across a column, the text takes the room it has, and is held to its widest only when there is more.
    let view = |_: &App| col::<App>().child(col::<App>().w(width.get()).child(col::<App>().key("capped-row").child(text(long.clone()).key("capped").max_w(500.0))));
    let mut rig = Rig::new();
    let mut app = App::default();
    rig.frame(&mut app, &view);
    rig.frame(&mut app, &view);
    assert!((rect_of("capped").unwrap().w - 500.0).abs() < 1.0, "held to its widest: {:?}", rect_of("capped"));
    width.set(300.0);
    rig.frame(&mut app, &view);
    let kept = rect_of("capped").unwrap();
    set_layout_kept(false);
    rig.frame(&mut app, &view);
    set_layout_kept(true);
    assert_eq!(kept, rect_of("capped").unwrap());
    assert!(kept.w <= 300.5, "{kept:?}");
}

/// The widths of the lines drawn around boxes this wide, in the order they are drawn.
fn lines_around(rig: &Rig, w: f32) -> Vec<f32> {
    rig.scene.layers.iter().flat_map(|layer| &layer.rects).filter(|inst| inst.rect[2] == w).map(|inst| if inst.border.a > 0 { inst.params[0] } else { 0.0 }).collect()
}

#[test]
fn a_field_stays_as_it_is_under_the_pointer() {
    let mut rig = Rig::new();
    let mut app = App::default();
    let view = |_: &App| col().child(field::<App>("typed-in", String::new()).build().w(211.0).h(30.0));
    let boxes = |rig: &Rig| rig.scene.layers.iter().flat_map(|layer| &layer.rects).filter(|inst| inst.rect[2] == 211.0).map(|inst| inst.fill).collect::<Vec<_>>();
    rig.frame(&mut app, &view);
    let rest = boxes(&rig);
    assert!(rest.iter().any(|fill| fill.a > 0), "it has a box");
    rig.input.pointer = Some((100.0, 15.0));
    for _ in 0..40 {
        rig.time += 0.016;
        rig.frame(&mut app, &view);
    }
    assert_eq!(boxes(&rig), rest);
}

#[test]
fn a_theme_that_lines_its_fields_lines_every_rounded_box_that_is_filled_in() {
    let mut rig = Rig::new();
    let fill = Color::rgb(0x303030);
    let view = move |_: &App| {
        col()
            .child(div().size(101.0, 30.0).bg(fill).radius(6.0))
            .child(div().size(102.0, 30.0).bg(fill))
            .child(div().size(103.0, 30.0).radius(6.0).hover_bg(fill))
            .child(div().size(104.0, 8.0).bg(fill).radius(4.0))
            .child(div().size(105.0, 30.0).bg(fill).radius(6.0).unlined())
            .child(div().size(106.0, 30.0).radius(6.0).border(Color::TRANSPARENT))
            .child(div().size(107.0, 30.0).bg(fill).radius(6.0).clip().child(div().size(107.0, 30.0).bg(fill)))
    };
    for (stroke, line) in [(Color::TRANSPARENT, 0.0), (Color::rgb(0x808080).with_alpha(0.2), 1.0)] {
        let theme = Theme { field_stroke: stroke, ..Theme::dark() };
        set_theme(theme);
        rig.scene.clear();
        let mut ui = Ui::new(&mut rig.scene, &mut rig.text, theme, &rig.input, &mut rig.mem, &mut rig.clipboard, 1.0, (800.0, 600.0), 0.016, 0.0);
        render(view(&App::default()), &mut App::default(), &mut ui);
        assert_eq!(lines_around(&rig, 101.0), [line], "a card");
        assert_eq!(lines_around(&rig, 102.0), [0.0], "square corners");
        assert!(lines_around(&rig, 103.0).is_empty(), "filled in under the pointer alone");
        assert_eq!(lines_around(&rig, 104.0), [0.0], "a track");
        assert_eq!(lines_around(&rig, 105.0), [0.0], "asked to go without");
        assert!(lines_around(&rig, 106.0).iter().eq([line].iter().filter(|line| **line > 0.0)), "a border the theme leaves out: with no line, nothing at all");
        // Over what it holds, which reaches its edges.
        assert_eq!(lines_around(&rig, 107.0).last(), Some(&line), "a box that cuts off what is in it");
    }
    set_theme(Theme::dark());
}

/// An app inside another, and what a page of its own does once it is drawn there.
#[derive(Default)]
struct Outer {
    inner: Option<Inner>,
    heard: Vec<&'static str>,
}

#[derive(Default)]
struct Inner {
    heard: Vec<&'static str>,
    painted: u32,
    measured: u32,
}

#[test]
fn a_page_of_an_app_inside_another_runs_on_its_own_app() {
    fn page() -> El<Inner> {
        col()
            .child(div().key("in").w(100.0).h(40.0).on_click(|app: &mut Inner| app.heard.push("click")).on_key_global(|app: &mut Inner, _| {
                app.heard.push("key");
                false
            }))
            .child(custom(|app: &mut Inner, _, _| app.painted += 1).measure(|app: &mut Inner, _, _, _| {
                app.measured += 1;
                (30.0, 20.0)
            }).key("leaf"))
    }
    // (always there: with no app inside, nothing may run)
    let view = |_: &Outer| {
        col::<Outer>().child(div().key("out").w(100.0).h(40.0).on_click(|app: &mut Outer| app.heard.push("click"))).child(page().lens(|app: &mut Outer| app.inner.as_mut()))
    };
    let mut rig = Rig::new();
    let mut app = Outer { inner: Some(Inner::default()), ..Outer::default() };
    rig.frame(&mut app, &view);
    let inner = app.inner.as_ref().unwrap();
    assert!(inner.painted == 1 && inner.measured >= 1);
    assert_eq!(rect_of("leaf").unwrap().h, 20.0);

    let press = |rig: &mut Rig, app: &mut Outer, key: &'static str| {
        let r = rect_of(key).unwrap();
        rig.input.pointer = Some((r.x + 5.0, r.y + 5.0));
        (rig.input.pressed, rig.input.down) = (true, true);
        rig.frame(app, &view);
        (rig.input.down, rig.input.released) = (false, true);
        rig.frame(app, &view);
        rig.input.keys.push(KeyPress { key: Key::Down, shift: false, cmd: false, alt: false, ctrl: false });
        rig.frame(app, &view);
    };
    press(&mut rig, &mut app, "out");
    assert_eq!((app.heard.len(), app.inner.as_ref().unwrap().heard.as_slice()), (1, &["key"][..]));
    press(&mut rig, &mut app, "in");
    assert_eq!((app.heard.len(), app.inner.as_ref().unwrap().heard.as_slice()), (1, &["key", "click", "key"][..]));

    app.inner = None;
    press(&mut rig, &mut app, "in");
    assert_eq!(app.heard.len(), 1);
}

#[test]
fn a_spinning_icon_asks_only_to_be_painted_and_turns_in_a_few_drawings() {
    let mut rig = Rig::new();
    let mut app = App::default();
    let view = |_: &App| col().child(icon("LoaderCircle", 14.0).spinning());
    let mut drawn = std::collections::HashSet::new();
    for i in 0..400 {
        rig.time = 100.0 + i as f32 * 0.0171;
        rig.scene.clear();
        let mut ui = Ui::new(&mut rig.scene, &mut rig.text, Theme::dark(), &rig.input, &mut rig.mem, &mut rig.clipboard, 1.0, (800.0, 600.0), 0.016, rig.time);
        render(view(&app), &mut app, &mut ui);
        assert!(!ui.animating && ui.wake_in.is_none());
        assert!(ui.paint_wake_in.is_some_and(|secs| secs > 0.0 && secs < 0.034), "{:?}", ui.paint_wake_in);
        drawn.extend(rig.scene.layers.iter().flat_map(|layer| &layer.glyphs).map(|glyph| glyph.uv));
    }
    assert!((25..=30).contains(&drawn.len()), "{} drawings in the atlas", drawn.len());
}
