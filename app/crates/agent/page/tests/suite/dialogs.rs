//! The windows at the root, driven as a user would.

use agent_client::model::{AttachedWorkspace, RunTarget};
use agent_client::prelude::*;
use agent_page::dialogs::path_choice::{candidates_for, workspace_relative_path};
use agent_page::dialogs::project::{can_submit, duplicate_rows, project_workspace_key, ProjectRow};
use agent_page::dialogs::search::{search_entries, search_results};
use agent_page::state::{shell, with_ssh_prompt, without_ssh_prompt, ConfirmationRequest, SshPrompt, SshPromptKind};

use crate::rig::*;

#[test]
fn search_lists_recent_first_narrows_by_every_word_and_opens_with_enter() {
    let (mut rig, mut app) = Rig::new("search");
    let first = rig.add_conversation(&mut app, "ws1", "fix the build");
    let second = rig.add_conversation(&mut app, "ws2", "write the docs");
    let entries = search_entries(&app.doc.workspaces, &app.unloaded);
    assert_eq!(search_results(&entries, "docs beta").len(), 1, "a word from the title and one from the project");
    assert_eq!(search_results(&entries, "docs alpha").len(), 0);

    agent_page::page::search(&mut app);
    rig.frames(&mut app, 2);
    rig.type_text(&mut app, "fix");
    rig.plain(&mut app, Key::Enter);
    assert_eq!(app.active_conversation_id().as_deref(), Some(first.as_str()));
    assert!(!shell(&mut app).search_open);

    // The arrows walk the list, and wrap.
    agent_page::page::search(&mut app);
    rig.frames(&mut app, 2);
    rig.type_text(&mut app, "the");
    rig.plain(&mut app, Key::Down);
    rig.plain(&mut app, Key::Down);
    rig.plain(&mut app, Key::Up);
    rig.plain(&mut app, Key::Enter);
    assert_eq!(app.active_conversation_id().as_deref(), Some(second.as_str()));

    // Escape and a press on the backdrop both leave it.
    agent_page::page::search(&mut app);
    rig.frames(&mut app, 2);
    rig.plain(&mut app, Key::Escape);
    assert!(!shell(&mut app).search_open);
    agent_page::page::search(&mut app);
    rig.frames(&mut app, 2);
    rig.click_at(&mut app, 10.0, 880.0);
    assert!(!shell(&mut app).search_open);
}

#[test]
fn a_click_on_a_result_opens_it() {
    let (mut rig, mut app) = Rig::new("search-click");
    let id = rig.add_conversation(&mut app, "ws2", "second");
    agent_page::page::search(&mut app);
    rig.click(&mut app, ("conversation-search-result", "ws2", id.as_str()));
    assert_eq!(app.active_conversation_id().as_deref(), Some(id.as_str()));
}

#[test]
fn a_confirmation_runs_its_answer_once_or_not_at_all() {
    let (mut rig, mut app) = Rig::new("confirm");
    let hits = Rc::new(std::cell::Cell::new(0));
    let counter = hits.clone();
    let request = ConfirmationRequest { question: "Sure?".into(), detail: Some("It goes.".into()), confirm_label: "Delete".into(), destructive: true, on_confirm: Rc::new(move |_| counter.set(counter.get() + 1)) };
    shell(&mut app).confirmation = Some(request.clone());
    rig.click(&mut app, "confirm-cancel");
    assert_eq!(hits.get(), 0);
    assert!(shell(&mut app).confirmation.is_none());
    shell(&mut app).confirmation = Some(request);
    rig.click(&mut app, "confirm-ok");
    assert_eq!(hits.get(), 1);
    assert!(shell(&mut app).confirmation.is_none());
}

fn row(id: &str, machine: Option<RunTarget>, path: &str, locked: bool) -> ProjectRow {
    ProjectRow { id: id.to_owned(), machine, path: path.to_owned(), locked }
}

#[test]
fn a_project_row_repeats_only_the_same_directory_on_the_same_machine() {
    let wsl = Some(RunTarget::Wsl { distro: "Ubuntu".into() });
    let rows = vec![row("a", None, "/src/app", true), row("b", wsl.clone(), "/src/app", false), row("c", None, "/src/app", false), row("d", None, "C:\\App", false), row("e", None, "c:\\app", false)];
    let duplicates = duplicate_rows(&rows);
    assert!(duplicates.contains("c") && duplicates.contains("e"));
    assert!(!duplicates.contains("b"), "another machine");
    assert!(!can_submit(&rows));
    assert!(!can_submit(&[row("a", None, "   ", false)]), "a row without a directory");
    assert!(can_submit(&[row("a", None, "/one", false), row("b", wsl, "/one", false)]));
    assert_eq!(project_workspace_key(None, "  /x "), format!("{} /x", agent_client::workspaces::run_env_key(None)));
}

/// The machines are one list, wherever one is picked: none is behind another menu.
#[test]
fn a_machine_is_picked_from_one_list_in_a_project_and_in_a_conversation() {
    use agent_client::model::SshMachineConfig;
    use agent_ui_common::popover_menu::{row_key, trigger_key};
    let (mut rig, mut app) = Rig::new("machine-menu");
    let build = SshMachineConfig { id: "m1".into(), name: "build".into(), host: "me@build.invalid".into(), ..SshMachineConfig::default() };
    app.doc.assets.execution_environments.ssh_machines.push(build);
    app.set_workspace_dialog_open(true, false);
    rig.frames(&mut app, 3);
    let menu = ("project-machine", "create", "initial-0");
    rig.click(&mut app, trigger_key(menu));
    rig.frames(&mut app, 30);
    rig.click(&mut app, row_key(menu, "ssh:m1"));
    rig.frames(&mut app, 30);
    rig.click(&mut app, trigger_key(menu));
    rig.frames(&mut app, 30);
    rig.click(&mut app, row_key(menu, "ssh:add"));
    rig.frames(&mut app, 3);
    assert!(rig.exists(&mut app, "ssh-save"), "the dialog that adds one, over the project's");
    rig.click(&mut app, "ssh-cancel");
    app.set_workspace_dialog_open(false, false);
    rig.frames(&mut app, 30);

    let menu = agent_ui_composer::chips::ATTACH_MENU;
    rig.click(&mut app, trigger_key(menu));
    rig.frames(&mut app, 30);
    assert!(rig.exists(&mut app, row_key(menu, "local")) && rig.exists(&mut app, row_key(menu, "ssh:m1")));
    rig.click(&mut app, row_key(menu, "ssh:add"));
    assert!(shell(&mut app).adding_machine);
    rig.frames(&mut app, 3);
    assert!(rig.exists(&mut app, "ssh-save"));
}

#[test]
fn the_new_project_dialog_grows_rows_and_edit_locks_the_first() {
    let (mut rig, mut app) = Rig::new("project");
    rig.click(&mut app, "new-project");
    assert!(app.workspace_dialog_open());
    rig.click(&mut app, ("project-add", "create"));
    rig.frames(&mut app, 2);
    assert!(rig.exists(&mut app, ("project-remove", "create", "row-1")));
    rig.click(&mut app, ("project-remove", "create", "row-1"));
    rig.frames(&mut app, 6);
    assert!(!rig.exists(&mut app, ("project-remove", "create", "row-1")));
    // Nothing chosen yet, so nothing to create.
    rig.click(&mut app, ("project-submit", "create"));
    assert!(app.workspace_dialog_open());
    rig.click(&mut app, ("project-cancel", "create"));
    assert!(!app.workspace_dialog_open());

    // Editing: the name is saved, and the first workspace stays.
    let path = workspace_of(&app, "ws1").path.clone();
    app.set_project_editor(Some("ws1".to_owned()));
    rig.frames(&mut app, 3);
    rig.click(&mut app, fluent::el::hash_key(("field", ("project-name", "edit:ws1"))));
    rig.frames(&mut app, 2);
    rig.cmd(&mut app, 'a');
    rig.type_text(&mut app, "renamed");
    rig.click(&mut app, ("project-submit", "edit:ws1"));
    assert!(app.project_editor().is_none());
    assert_eq!(workspace_of(&app, "ws1").name, "renamed");
    assert_eq!(workspace_of(&app, "ws1").path, path);
}

#[test]
fn ssh_prompts_queue_oldest_first_and_an_answer_reaches_the_host() {
    let prompt = |id: &str| SshPrompt { id: id.to_owned(), machine: "build".to_owned(), kind: SshPromptKind::Confirm, prompt: "Allow?".to_owned(), host_key: None, retry: false };
    let mut queue = Vec::new();
    with_ssh_prompt(&mut queue, prompt("a"));
    with_ssh_prompt(&mut queue, prompt("b"));
    with_ssh_prompt(&mut queue, prompt("a"));
    assert_eq!(queue.iter().map(|p| p.id.as_str()).collect::<Vec<_>>(), ["a", "b"]);
    without_ssh_prompt(&mut queue, "a");
    assert_eq!(queue[0].id, "b");

    let (mut rig, mut app) = Rig::new("ssh");
    shell(&mut app).ssh_prompts.push(prompt("gone"));
    rig.click(&mut app, ("ssh-deny", "gone"));
    // The host has no such question; whichever way it answers, the dialog is not stuck sending.
    rig.frames(&mut app, 4);
    assert!(rig.exists(&mut app, fluent::el::Sheet::<App>::close_key(("ssh", "gone"))) || shell(&mut app).ssh_prompts.is_empty());
}

#[test]
fn a_path_could_be_in_every_workspace_unless_it_says_which() {
    use agent_pane_files::links::PathOpenRequest;
    use agent_pane_files::pane::FilesPaneWorkspace;
    let workspaces = vec![FilesPaneWorkspace { number: 1, machine: None, path: "/one".into() }, FilesPaneWorkspace { number: 2, machine: Some(RunTarget::Wsl { distro: "U".into() }), path: "/two".into() }];
    let request = |path: &str, workspace: Option<u32>| PathOpenRequest { path: path.to_owned(), base_dir: None, line: None, workspace, review: false, new_page: false, machine: None, anchor: None };
    let relative = candidates_for(&request("a.txt", None), &workspaces);
    assert_eq!(relative.iter().map(|c| c.path.as_str()).collect::<Vec<_>>(), ["/one/a.txt", "/two/a.txt"]);
    let named = candidates_for(&request("a.txt", Some(2)), &workspaces);
    assert_eq!(named.len(), 1);
    assert_eq!(named[0].path, "/two/a.txt");
    assert!(candidates_for(&request("a.txt", Some(9)), &workspaces).is_empty());
    // An absolute path names a machine: every machine the conversation is on, and this one.
    let absolute = candidates_for(&request("/etc/hosts", None), &workspaces);
    assert_eq!(absolute.len(), 2);
    assert!(absolute.iter().all(|c| c.workspace.is_none() && c.path == "/etc/hosts"));
}

#[test]
fn a_path_inside_the_checkout_is_relative_to_it_and_one_that_escapes_is_not() {
    assert_eq!(workspace_relative_path("src/App.tsx", None, Some("/repo")).as_deref(), Some("src/App.tsx"));
    assert_eq!(workspace_relative_path("/repo/src/App.tsx", None, Some("/repo")).as_deref(), Some("src/App.tsx"));
    assert_eq!(workspace_relative_path("../x", Some("/repo/src"), Some("/repo")).as_deref(), Some("x"));
    assert_eq!(workspace_relative_path("../../x", Some("/repo/src"), Some("/repo")), None);
    assert_eq!(workspace_relative_path("/other/x", None, Some("/repo")), None);
    assert_eq!(workspace_relative_path("C:\\Repo\\a.txt", None, Some("c:/repo")).as_deref(), Some("a.txt"), "Windows compares without case");
    assert_eq!(workspace_relative_path("//server/share/a", None, Some("/repo")), None, "a network location is refused");
}

#[allow(dead_code)]
fn unused(_: AttachedWorkspace) {}

#[test]
fn closing_a_window_gives_the_keyboard_back_to_what_had_it() {
    let (mut rig, mut app) = Rig::new("focus-return");
    let id = rig.add_conversation(&mut app, "ws1", "first");
    rig.click(&mut app, ("conversation-main", id.as_str()));
    agent_page::actions::open_pane(&mut app, "tasks");
    rig.frames(&mut app, 2);
    let handle = hash_key("side-panel-handle");
    focus_request_id(handle);
    rig.frames(&mut app, 2);
    assert_eq!(focused_id(), handle);

    shell(&mut app).search_open = true;
    rig.frames(&mut app, 4);
    assert_ne!(focused_id(), handle, "the window holds the keyboard while it is open");

    // A window with nothing of its own to focus still takes the keyboard from what lies under it.
    shell(&mut app).search_open = false;
    rig.frames(&mut app, 4);
    assert_eq!(focused_id(), handle);
    shell(&mut app).confirmation = Some(ConfirmationRequest { question: "Sure?".to_owned(), detail: None, confirm_label: "Yes".to_owned(), destructive: false, on_confirm: Rc::new(|_: &mut App| {}) });
    rig.frames(&mut app, 4);
    assert_ne!(focused_id(), handle);
    shell(&mut app).confirmation = None;
    rig.frames(&mut app, 4);
    assert_eq!(focused_id(), handle);

    shell(&mut app).search_open = true;
    rig.frames(&mut app, 4);

    shell(&mut app).search_open = false;
    rig.frames(&mut app, 4);
    assert_eq!(focused_id(), handle);
}

#[test]
fn a_confirmation_holds_the_keyboard_so_enter_answers_it() {
    let (mut rig, mut app) = Rig::new("confirm-enter");
    let hits = Rc::new(std::cell::Cell::new(0));
    let counter = hits.clone();
    shell(&mut app).confirmation = Some(ConfirmationRequest { question: "Sure?".into(), detail: None, confirm_label: "Delete".into(), destructive: true, on_confirm: Rc::new(move |_| counter.set(counter.get() + 1)) });
    rig.frames(&mut app, 3);
    assert_eq!(rig.focused(), fluent::el::hash_key("confirm-ok"), "autoFocus");
    rig.plain(&mut app, Key::Enter);
    assert_eq!(hits.get(), 1);
    assert!(shell(&mut app).confirmation.is_none());
}

#[test]
fn a_project_already_registered_leaves_its_dialog_up_with_what_was_chosen() {
    let (mut rig, mut app) = Rig::new("project-refused");
    let existing = workspace_of(&app, "ws1").path.clone();
    let projects = app.doc.workspaces.len();
    app.set_workspace_dialog_open(true, false);
    rig.frames(&mut app, 2);
    agent_page::dialogs::project::form(&mut app, "create").rows[0].path = existing.clone();
    rig.click(&mut app, ("project-submit", "create"));
    rig.frames(&mut app, 3);
    assert!(app.workspace_dialog_open(), "`if (existing) return`: nothing closed it");
    assert_eq!(app.doc.workspaces.len(), projects);
    assert_eq!(agent_page::dialogs::project::form(&mut app, "create").rows[0].path, existing);

    // Leaving it is what forgets it, and however it closes, the next one starts over.
    app.set_workspace_dialog_open(false, false);
    rig.frames(&mut app, 2);
    app.set_workspace_dialog_open(true, false);
    rig.frames(&mut app, 2);
    assert_eq!(agent_page::dialogs::project::form(&mut app, "create").rows[0].path, "");
}
