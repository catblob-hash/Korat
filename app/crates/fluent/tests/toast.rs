//! What is said once over the page: where it is, how long it stays, and that nothing under it moves.

use fluent::el::*;
use fluent::ui::{Input, NoClipboard, UiMemory};
use fluent::{Scene, TextCtx, Theme, Ui};

#[derive(Default)]
struct App {
    pressed: Vec<&'static str>,
}

struct Rig {
    scene: Scene,
    text: TextCtx,
    mem: UiMemory,
    input: Input,
    time: f32,
}

const WINDOW: (f32, f32) = (1000.0, 700.0);

/// A page with a panel at its right, whose foot has a bar.
fn page(_: &App) -> El<App> {
    toast_place("panel", Some(hash_key("bar")));
    let panel = col().key("panel").w(400.0).h_full().child(button("Go").key("go").on_click(|app: &mut App| app.pressed.push("go"))).child(div().flex1()).child(div().key("bar").w_full().h(50.0));
    div().w_full().h_full().child(row().w_full().h_full().child(button("Far").key("far").on_click(|app: &mut App| app.pressed.push("far"))).child(div().flex1()).child(panel)).child(toasts::<App>("Close"))
}

impl Rig {
    fn new() -> Self {
        set_window_size(WINDOW.0, WINDOW.1);
        clear_toasts();
        Self { scene: Scene::default(), text: TextCtx::new(1.0), mem: UiMemory::default(), input: Input::default(), time: 0.0 }
    }

    fn frame(&mut self, app: &mut App) -> Option<f32> {
        self.scene.clear();
        self.time += 0.016;
        let mut clipboard = NoClipboard;
        let mut ui = Ui::new(&mut self.scene, &mut self.text, Theme::dark(), &self.input, &mut self.mem, &mut clipboard, 1.0, WINDOW, 0.016, self.time);
        render(page(app), app, &mut ui);
        let wake = ui.wake_in;
        self.input.end_frame();
        wake
    }

    fn click(&mut self, app: &mut App, key: impl std::hash::Hash) {
        self.frame(app);
        let r = rect_of(key).expect("there");
        self.input.pointer = Some((r.x + r.w / 2.0, r.y + r.h / 2.0));
        self.frame(app);
        (self.input.pressed, self.input.down) = (true, true);
        self.frame(app);
        (self.input.released, self.input.down) = (true, false);
        self.frame(app);
        self.frame(app);
    }
}

#[test]
fn it_is_said_at_the_foot_of_where_it_was_asked_and_moves_nothing() {
    let (mut rig, mut app) = (Rig::new(), App::default());
    rig.click(&mut app, "go");
    let before = (rect_of("go"), rect_of("bar"), rect_of("far"));
    toast_error("It is broken");
    rig.frame(&mut app);
    rig.frame(&mut app);
    assert_eq!((rect_of("go"), rect_of("bar"), rect_of("far")), before);
    assert_eq!(toast_words(), ["It is broken"]);
    let (r, bar) = (rect_of(("toast", 1u64)).expect("up"), rect_of("bar").unwrap());
    assert!(r.w > 100.0 && r.h < 40.0, "its words on one line: {r:?}");
    assert!(r.y + r.h <= bar.y - 8.0 && r.x >= 600.0 && ((r.x + r.w / 2.0) - 800.0).abs() < 2.0, "over the bar, in the middle of the panel: {r:?}");

    // Pressed somewhere without a place of its own: the window's foot, and one over the other.
    clear_toasts();
    rig.click(&mut app, "far");
    toast_error("One");
    toast_note("Two");
    rig.frame(&mut app);
    rig.frame(&mut app);
    rig.frame(&mut app);
    let (one, two) = (rect_of(("toast", 2u64)).unwrap(), rect_of(("toast", 3u64)).unwrap());
    assert!(two.y + two.h > 670.0 && one.y + one.h <= two.y && ((two.x + two.w / 2.0) - 500.0).abs() < 2.0, "{one:?} {two:?}");
}

#[test]
fn it_goes_by_itself_and_its_button_does_what_it_says() {
    let (mut rig, mut app) = (Rig::new(), App::default());
    toast_error("Short");
    rig.frame(&mut app);
    rig.frame(&mut app);
    let wake = rig.frame(&mut app).expect("the frame it goes in is asked for");
    assert!(wake > 2.0 && wake < 6.0, "{wake}");
    toast_error("Not sent");
    toast_action("Again", |app: &mut App| app.pressed.push("again"));
    rig.frame(&mut app);
    rig.frame(&mut app);
    let again = toast_action_key("Not sent").unwrap();
    let r = rect_by_id(again).unwrap();
    rig.input.pointer = Some((r.x + 4.0, r.y + 4.0));
    rig.frame(&mut app);
    (rig.input.pressed, rig.input.down) = (true, true);
    rig.frame(&mut app);
    (rig.input.released, rig.input.down) = (true, false);
    rig.frame(&mut app);
    assert_eq!(app.pressed, ["again"]);
    assert_eq!(toast_words(), ["Short"]);
}

#[test]
fn the_same_words_are_one_and_only_a_few_are_up() {
    let _rig = Rig::new();
    toast_error("  ");
    for words in ["a", "b", "a", "c", "d"] {
        toast_error(words);
    }
    assert_eq!(toast_words(), ["a", "c", "d"]);
}

#[test]
fn what_a_view_keeps_is_said_once_until_it_is_gone() {
    let _rig = Rig::new();
    assert!(toast_while("probe", Some("no answer")));
    clear_toasts();
    // The page goes, and comes back with it still there.
    assert!(!toast_while("probe", Some("no answer")) && toast_words().is_empty());
    assert!(toast_while("probe", Some("refused")), "another one");
    assert!(!toast_while("probe", None));
    assert!(toast_while("probe", Some("refused")), "it was gone, and is again");
    assert!(toast_while("other", Some("refused")));
}

#[test]
fn the_page_under_it_is_worked_as_ever() {
    let (mut rig, mut app) = (Rig::new(), App::default());
    toast_error("It is broken");
    for _ in 0..4 {
        rig.frame(&mut app);
    }
    assert!(overlay_open() && !popover_open(), "nothing is held up by it");
    let r = rect_of(("toast", 1u64)).unwrap();
    assert!(overlay_over(r) && !overlay_over(fluent::Rect { x: 0.0, y: 0.0, w: 100.0, h: 100.0 }), "a native view gives way only where it is");
    rig.click(&mut app, "go");
    assert_eq!((app.pressed.as_slice(), toast_words().len()), (&["go"][..], 1));
}
