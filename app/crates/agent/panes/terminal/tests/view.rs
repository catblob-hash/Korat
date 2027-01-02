//! What the side panel gets of the terminals: the rows that open another, and the tabs with the field that renames one.

use std::cell::Cell;
use std::sync::{Arc, Mutex, MutexGuard};

use fluent::el::{hash_key, rect_of, render, set_theme, set_window_size, theme};
use fluent::ui::{Input, Key, KeyPress, NoClipboard, UiMemory};
use fluent::{Scene, TextCtx, Theme, Ui};
use agent_client::prelude::*;
use agent_client::{i18n, App, StartOptions};
use agent_pane_terminal::*;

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
    let dir = std::env::temp_dir().join(format!("korat-terminal-view-{}-{n:x}", std::process::id()));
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

fn menu(workspaces: Vec<(&str, Vec<TerminalShell>)>, disabled: bool) -> NewTerminalMenu {
    let workspaces = workspaces.into_iter().map(|(path, shells)| TerminalWorkspace { path: path.to_owned(), title: None, machine_icon: "Folder", shells }).collect();
    NewTerminalMenu { workspaces, selected: 1, disabled }
}

#[test]
fn a_machine_with_no_shells_has_no_row_and_a_lifecycle_operation_disables_every_row() {
    let empty = new_terminal_items(menu(vec![("/w/a", Vec::new())], false), "c", Rc::new(|_| {}));
    assert!(empty.is_empty());
    let busy = new_terminal_items(menu(vec![("/w/a", vec![TerminalShell::Zsh])], true), "c", Rc::new(|_| {}));
    assert!(busy[0].disabled);
}

#[test]
fn one_workspace_offers_its_shells_and_several_a_row_for_each_shell_of_each() {
    let (_rig, mut app) = start();
    let labels = |items: &[agent_ui_common::popover_menu::PopoverMenuItem]| items.iter().map(|item| (item.label.clone(), item.hint.clone())).collect::<Vec<_>>();
    let one = new_terminal_items(menu(vec![("/w/a", vec![TerminalShell::Zsh, TerminalShell::Bash])], false), "c", Rc::new(|_| {}));
    assert_eq!(labels(&one), [("zsh".to_owned(), None), ("bash".to_owned(), None)]);

    let opened = Rc::new(Cell::new(false));
    let told = opened.clone();
    let two = new_terminal_items(menu(vec![("/w/a", vec![TerminalShell::Zsh]), ("/w/b", vec![TerminalShell::Zsh, TerminalShell::Bash])], false), "c", Rc::new(move |_| told.set(true)));
    let row = |path: &str, shell: &str| (path.to_owned(), Some(shell.to_owned()));
    assert_eq!(labels(&two), [row("/w/a", "zsh"), row("/w/b", "zsh"), row("/w/b", "bash")]);
    two[2].on_select.clone().expect("a row that opens one")(&mut app);
    assert!(opened.get(), "the pane opens with the new terminal");
    let layout = store(&mut app).tabs.layout("c");
    assert_eq!(layout.tabs[0].launch, Some(TerminalLaunchChoice { workspace: Some(2), shell: Some(TerminalShell::Bash) }), "the workspace's number and its shell");
}

#[test]
fn renaming_commits_on_enter_and_keeps_the_old_name_on_escape_or_when_nothing_changed() {
    let (mut rig, mut app) = start();
    store(&mut app).tabs.apply(TerminalTabsAction::Add { conversation_id: "c".into(), launch: Some(TerminalLaunchChoice { workspace: None, shell: Some(TerminalShell::Zsh) }) });
    let id = terminal_tabs(&mut app, "c", None)[0].0.id.clone();
    let label = |app: &mut App| terminal_tabs(app, "c", None)[0].0.label.clone();
    let mut view = |app: &mut App| -> E { col().child(row().h(32.0).child(terminal_rename_field(app, "c").map(|(_, field)| field))) };
    let press = |rig: &mut Rig, key: Key| rig.input.keys.push(KeyPress { key, shift: false, cmd: false, alt: false, ctrl: false });
    let mut rename = |rig: &mut Rig, app: &mut App, typed: &str, key: Key| {
        rename_terminal(app, "c", &id);
        settle(rig, app, &mut view);
        assert!(rect_of(hash_key(("field", "terminal-rename-field"))).is_some());
        // The field holds what the tab showed, and has the focus.
        rig.input.text = typed.into();
        frame(rig, app, &mut view);
        press(rig, key);
        settle(rig, app, &mut view);
        assert!(terminal_rename_field(app, "c").is_none());
    };
    rename(&mut rig, &mut app, "", Key::Enter);
    assert_eq!(store(&mut app).tabs.layout("c").tabs[0].name, None, "the name it shows is no name of its own");
    rename(&mut rig, &mut app, "-x", Key::Enter);
    assert_eq!(label(&mut app), "zsh-x");
    rename(&mut rig, &mut app, "nope", Key::Escape);
    assert_eq!(label(&mut app), "zsh-x", "Escape keeps the old name");
}
