//! What the side panel's strip shows of the terminals: a tab for each shell, named after what it runs or as the user likes,
//! and one for the read-only page. A double click on a shell's tab renames it in place.

use agent_client::prelude::*;
use agent_ui_common::page_tabs::PageTab;

use crate::api::TerminalPhase;
use crate::pane::terminal_tab_label;
use crate::panel::store;
use crate::path::path_text;
use crate::shell_task::ShellTaskView;
use crate::tabs::{TerminalTabsAction, READ_ONLY_TERMINAL_TAB_ID};

/// The conversation's tabs, and whether a command runs in each: the read-only page, for as long as the host keeps what it shows,
/// then the shells. One that is being ended has none any more: it comes back only if its shell would not go.
pub fn terminal_tabs(app: &mut App, owner_id: &str, read_only_task: Option<&ShellTaskView>) -> Vec<(PageTab, bool)> {
    let layout = store(app).tabs.layout(owner_id);
    let mut tabs = Vec::new();
    if let Some(task) = read_only_task.filter(|_| layout.read_only.is_some()) {
        let mut tab = PageTab::new(READ_ONLY_TERMINAL_TAB_ID, task.title());
        tab.title = Some(task.command.clone());
        tab.content = task.directory().map(|directory| path_text(directory, format!("{}:", task.tool_name), CAPTION, None).flex1());
        tab.icon = Some("Eye".into());
        tabs.push((tab, false));
    }
    for shell in &layout.tabs {
        let session = store(app).controller.session(owner_id, &shell.id);
        if session.as_ref().is_some_and(|session| session.phase == TerminalPhase::Closing) {
            continue;
        }
        let mut tab = PageTab::new(shell.id.clone(), terminal_tab_label(shell));
        tab.icon = Some("SquareTerminal".into());
        tabs.push((tab, session.is_some_and(|session| session.busy)));
    }
    tabs
}

/// Shows one of the conversation's terminals, or its read-only page. The caller shows the pane.
pub fn activate_terminal(app: &mut App, owner_id: &str, terminal_id: &str) {
    store(app).tabs.apply(TerminalTabsAction::Activate { conversation_id: owner_id.to_owned(), terminal_id: terminal_id.to_owned() });
    repaint();
}

#[derive(Default)]
struct Renaming(Option<Rename>);

struct Rename {
    owner: String,
    id: String,
    draft: String,
    /// The field has had focus, so losing it means the reader has gone elsewhere.
    focused: bool,
}

const FIELD: &str = "terminal-rename-field";

/// Starts renaming a shell in its tab, from what the tab shows. The read-only page is named after the command it shows.
pub fn rename_terminal(app: &mut App, owner_id: &str, terminal_id: &str) {
    let Some(draft) = store(app).tabs.layout(owner_id).tabs.iter().find(|tab| tab.id == terminal_id).map(terminal_tab_label) else { return };
    app.local::<Renaming>().0 = Some(Rename { owner: owner_id.to_owned(), id: terminal_id.to_owned(), draft, focused: false });
    focus_request(("field", FIELD));
}

fn commit(app: &mut App) {
    let Some(Rename { owner, id, draft, .. }) = app.local::<Renaming>().0.take() else { return };
    let tabs = &mut store(app).tabs;
    // Submitting the name the terminal already shows is not a rename: it keeps following the derived one.
    let same = tabs.layout(&owner).tabs.iter().find(|tab| tab.id == id).is_some_and(|tab| draft.trim() == terminal_tab_label(tab));
    tabs.apply(TerminalTabsAction::Rename { conversation_id: owner, terminal_id: id, name: if same { String::new() } else { draft } });
    repaint();
}

/// The field in place of the label of the conversation's shell that is being renamed: its id, and the field.
pub fn terminal_rename_field(app: &mut App, owner_id: &str) -> Option<(String, E)> {
    let (id, draft) = app.local::<Renaming>().0.as_ref().filter(|rename| rename.owner == owner_id).map(|rename| (rename.id.clone(), rename.draft.clone()))?;
    if !store(app).tabs.layout(owner_id).tabs.iter().any(|tab| tab.id == id) {
        return None;
    }
    let label = t("重命名终端", "Rename terminal");
    let input = field(FIELD, draft)
        .placeholder(label)
        .ty(CAPTION)
        .on_change(|app: &mut App, value| {
            if let Some(rename) = &mut app.local::<Renaming>().0 {
                rename.draft = value;
            }
        })
        .on_submit(|app: &mut App, _| commit(app))
        .build()
        .flex1()
        .h(24.0)
        .aria_label(label);
    // Blur commits: a leaf that looks, each frame, at whether the field still holds the focus.
    let blur_watch: E = custom(|app: &mut App, ui: &mut Ui<'_>, _| {
        let focused = ui.mem.focus == hash_key(("field", FIELD));
        let Some(rename) = &mut app.local::<Renaming>().0 else { return };
        if focused {
            rename.focused = true;
        } else if rename.focused {
            commit(app);
        }
    })
    .size(1.0, 1.0)
    .absolute()
    .pass_through();
    let editor: E = row()
        .w(128.0)
        .h(24.0)
        .shrink0()
        .on_key_global(|app: &mut App, press| press.key == Key::Escape && app.local::<Renaming>().0.take().is_some())
        .child(input)
        .child(blur_watch);
    Some((id, editor))
}
