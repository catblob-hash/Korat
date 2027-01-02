//! The strip of tabs, driven the way a person drives it: `PageTabs.test.tsx`, as far as it is about what a click does.

use std::cell::{Cell, RefCell};
use std::sync::{Arc, Mutex, MutexGuard};

use fluent::el::{hash_key, rect_of, render, set_theme, set_window_size, theme};
use fluent::ui::{Input, Key, KeyPress, NoClipboard, UiMemory};
use fluent::{Scene, TextCtx, Theme, Ui};
use agent_client::prelude::*;
use agent_client::{i18n, App, StartOptions};
use agent_ui_common::page_tabs::{page_tabs, PageTab, PageTabs};

const WIN: (f32, f32) = (800.0, 400.0);
static SERIAL: Mutex<()> = Mutex::new(());

struct Rig {
    scene: Scene,
    text: TextCtx,
    mem: UiMemory,
    input: Input,
    clipboard: NoClipboard,
    _serial: MutexGuard<'static, ()>,
}

fn start() -> (Rig, App) {
    let serial = SERIAL.lock().unwrap_or_else(|p| p.into_inner());
    let n = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let dir = std::env::temp_dir().join(format!("korat-page-tabs-{}-{n:x}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    set_theme(Theme::dark());
    set_window_size(WIN.0, WIN.1);
    let app = App::start(StartOptions { identifier: "korat.test".into(), version: "0.0.0".into(), data_dir: dir, resource_dir: None, wake: Arc::new(|| {}), exit: Arc::new(|_| {}), show_window: Arc::new(|| {}) }).map_err(|e| format!("{e:?}")).unwrap();
    i18n::set(i18n::Lang::ZH);
    (Rig { scene: Scene::default(), text: TextCtx::new(1.0), mem: UiMemory::default(), input: Input::default(), clipboard: NoClipboard, _serial: serial }, app)
}

fn frame(rig: &mut Rig, app: &mut App, view: &mut dyn FnMut(&mut App) -> E) {
    app.tick();
    rig.scene.clear();
    let root = view(app);
    let mut ui = Ui::new(&mut rig.scene, &mut rig.text, theme(), &rig.input, &mut rig.mem, &mut rig.clipboard, 1.0, WIN, 0.016, 0.0);
    render(root, app, &mut ui);
    rig.input.end_frame();
}

fn settle(rig: &mut Rig, app: &mut App, view: &mut dyn FnMut(&mut App) -> E) {
    for _ in 0..4 {
        frame(rig, app, view);
    }
}

fn press(rig: &mut Rig, app: &mut App, view: &mut dyn FnMut(&mut App) -> E, p: (f32, f32)) {
    rig.input.pointer = Some(p);
    frame(rig, app, view);
    rig.input.pressed = true;
    rig.input.down = true;
    frame(rig, app, view);
}

fn release(rig: &mut Rig, app: &mut App, view: &mut dyn FnMut(&mut App) -> E) {
    rig.input.down = false;
    rig.input.released = true;
    frame(rig, app, view);
    frame(rig, app, view);
}

fn center(key: impl std::hash::Hash) -> (f32, f32) {
    let r = rect_of(key).expect("on screen");
    (r.x + r.w * 0.5, r.y + r.h * 0.5)
}

fn click(rig: &mut Rig, app: &mut App, view: &mut dyn FnMut(&mut App) -> E, key: impl std::hash::Hash) {
    let p = center(key);
    press(rig, app, view, p);
    release(rig, app, view);
}

#[derive(Default, Clone)]
struct Log {
    selected: Rc<RefCell<Vec<String>>>,
    closed: Rc<RefCell<Vec<String>>>,
    reordered: Rc<RefCell<Vec<Vec<String>>>>,
}

struct Bar {
    /// Each one's id and label.
    tabs: Vec<(&'static str, &'static str)>,
    active: Option<&'static str>,
    closing: Vec<&'static str>,
}

fn bar(log: &Log, spec: &Bar) -> E {
    let (a, b, d) = (log.selected.clone(), log.closed.clone(), log.reordered.clone());
    page_tabs(PageTabs {
        key: "bar".into(),
        tabs: spec
            .tabs
            .iter()
            .map(|(id, label)| {
                let mut tab = PageTab::new(*id, *label);
                tab.icon = Some("SquareTerminal".into());
                tab.close_disabled = spec.closing.contains(id);
                tab
            })
            .collect(),
        active_id: spec.active.map(str::to_owned),
        aria_label: "Tabs".into(),
        more_label: "More tabs".into(),
        on_select: Rc::new(move |_, id| a.borrow_mut().push(id.to_owned())),
        on_close: Some(Rc::new(move |_, id| b.borrow_mut().push(id.to_owned()))),
        close_label: None,
        close_on_delete_key: false,
        on_reorder: Some(Rc::new(move |_, ids| d.borrow_mut().push(ids))),
        max_tab_width: 180.0,
        on_tab_context_menu: None,
        on_tab_double_click: None,
        editor: None,
        trailing: None,
        trailing_width: 0.0,
    })
}

fn three() -> Bar {
    Bar { tabs: vec![("t1", "zsh"), ("t2", "bash"), ("t3", "fish")], active: Some("t1"), closing: Vec::new() }
}

fn label_key<'a>(id: &'a str) -> (&'static str, &'static str, &'a str) {
    ("page-tab-label", "bar", id)
}

#[test]
fn closes_from_its_own_tab_and_spends_the_control_while_it_is_going() {
    let (mut rig, mut app) = start();
    let log = Log::default();
    let closing = Rc::new(Cell::new(false));
    let mut view = {
        let (log, closing) = (log.clone(), closing.clone());
        move |_: &mut App| -> E {
            let mut spec = three();
            if closing.get() {
                spec.closing = vec!["t1"];
            }
            col().child(row().h(32.0).child(bar(&log, &spec)))
        }
    };
    settle(&mut rig, &mut app, &mut view);
    click(&mut rig, &mut app, &mut view, ("page-tab-close", "bar", "t1"));
    assert_eq!(log.closed.borrow().as_slice(), ["t1"]);
    assert!(log.selected.borrow().is_empty(), "closing is not selecting");
    closing.set(true);
    settle(&mut rig, &mut app, &mut view);
    click(&mut rig, &mut app, &mut view, ("page-tab-close", "bar", "t1"));
    assert_eq!(log.closed.borrow().len(), 1, "spent");
}

#[test]
fn the_middle_button_closes_a_tab_unless_its_close_is_spent() {
    let (mut rig, mut app) = start();
    let log = Log::default();
    let mut view = {
        let log = log.clone();
        move |_: &mut App| -> E { col().child(row().h(32.0).child(bar(&log, &Bar { closing: vec!["t3"], ..three() }))) }
    };
    settle(&mut rig, &mut app, &mut view);
    for tab in ["t2", "t3"] {
        rig.input.pointer = Some(center(label_key(tab)));
        frame(&mut rig, &mut app, &mut view);
        rig.input.middle_pressed = true;
        frame(&mut rig, &mut app, &mut view);
        frame(&mut rig, &mut app, &mut view);
    }
    assert_eq!(log.closed.borrow().as_slice(), ["t2"]);
}

#[test]
fn moves_between_tabs_with_the_arrows_wrapping_and_hands_over_the_order_with_ctrl_shift() {
    let (mut rig, mut app) = start();
    let log = Log::default();
    let mut view = {
        let log = log.clone();
        move |_: &mut App| -> E { col().child(row().h(32.0).child(bar(&log, &three()))) }
    };
    settle(&mut rig, &mut app, &mut view);
    click(&mut rig, &mut app, &mut view, label_key("t1"));
    log.selected.borrow_mut().clear();
    let key = |rig: &mut Rig, k: Key, ctrl: bool, shift: bool| rig.input.keys.push(KeyPress { key: k, shift, cmd: false, alt: false, ctrl });
    key(&mut rig, Key::Left, false, false);
    frame(&mut rig, &mut app, &mut view);
    assert_eq!(log.selected.borrow().as_slice(), ["t3"], "wraps at the ends");
    frame(&mut rig, &mut app, &mut view);
    key(&mut rig, Key::Right, false, false);
    frame(&mut rig, &mut app, &mut view);
    assert_eq!(log.selected.borrow().as_slice(), ["t3", "t1"], "focus followed it there");
    frame(&mut rig, &mut app, &mut view);
    key(&mut rig, Key::Right, true, true);
    frame(&mut rig, &mut app, &mut view);
    assert_eq!(log.reordered.borrow().as_slice(), [vec!["t2".to_owned(), "t1".to_owned(), "t3".to_owned()]]);
}

#[test]
fn a_drag_reorders_marks_the_landing_spot_and_swallows_the_click() {
    let (mut rig, mut app) = start();
    let log = Log::default();
    let mut view = {
        let log = log.clone();
        move |_: &mut App| -> E { col().child(row().h(32.0).child(bar(&log, &three()))) }
    };
    settle(&mut rig, &mut app, &mut view);
    let from = center(label_key("t1"));
    let r = rect_of(hash_key(("page-tab", "bar", "t3"))).expect("the last tab");
    let to = (r.right() - 2.0, from.1);
    press(&mut rig, &mut app, &mut view, from);
    // Under the threshold it is still a click.
    rig.input.pointer = Some((from.0 + 2.0, from.1));
    frame(&mut rig, &mut app, &mut view);
    rig.input.pointer = Some(to);
    frame(&mut rig, &mut app, &mut view);
    frame(&mut rig, &mut app, &mut view);
    release(&mut rig, &mut app, &mut view);
    assert_eq!(log.reordered.borrow().as_slice(), [vec!["t2".to_owned(), "t3".to_owned(), "t1".to_owned()]]);
    assert!(log.selected.borrow().is_empty(), "a drag is not a click");

    // A press that stays put is.
    let p = center(label_key("t2"));
    press(&mut rig, &mut app, &mut view, p);
    rig.input.pointer = Some((p.0 + 1.0, p.1));
    frame(&mut rig, &mut app, &mut view);
    release(&mut rig, &mut app, &mut view);
    assert_eq!(log.selected.borrow().as_slice(), ["t2"]);
}

#[test]
fn tabs_give_way_to_each_other_then_some_go_to_the_menu() {
    let (mut rig, mut app) = start();
    let log = Log::default();
    let width = Rc::new(Cell::new(700.0));
    let mut view = {
        let (log, width) = (log.clone(), width.clone());
        move |_: &mut App| -> E {
            let spec = Bar { tabs: vec![("t1", "the first terminal"), ("t2", "the second terminal"), ("t3", "the third terminal")], active: Some("t1"), closing: Vec::new() };
            col().child(row().w(width.get()).h(32.0).child(bar(&log, &spec)))
        }
    };
    let tab = |id: &str| rect_of(hash_key(("page-tab", "bar", id)));
    let close = |id: &str| rect_of(("page-tab-close", "bar", id));
    let trigger = hash_key(("page-tabs-trigger", hash_key(("page-tabs", "bar"))));
    settle(&mut rig, &mut app, &mut view);
    let whole = tab("t2").expect("there").w;

    width.set(330.0);
    settle(&mut rig, &mut app, &mut view);
    assert!(tab("t2").expect("there").w < whole && close("t2").is_some());

    width.set(220.0);
    settle(&mut rig, &mut app, &mut view);
    assert!(close("t1").is_some() && close("t2").is_none(), "only the active one has a close control left");
    assert!(tab("t3").is_some_and(|r| r.right() <= 220.5), "{:?}", tab("t3"));
    assert!(rect_of(trigger).is_none(), "no menu while every tab fits");

    width.set(170.0);
    settle(&mut rig, &mut app, &mut view);
    assert!(rect_of(trigger).is_some(), "appears once a tab is out of reach");
    assert!(tab("t3").is_none());
    click(&mut rig, &mut app, &mut view, trigger);
    settle(&mut rig, &mut app, &mut view);
    click(&mut rig, &mut app, &mut view, hash_key(("page-tab-row", "bar", "t3")));
    assert_eq!(log.selected.borrow().as_slice(), ["t3"]);
}
