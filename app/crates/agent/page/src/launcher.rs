//! What the side panel can open. One list of it: a menu under the `+` after the tabs, and the page of a panel with no tab. What
//! the conversation has nothing for (a review without a Git repository, a shell where none was found) is not in it. What there
//! is one of at most is gone to when it is open already.

use agent_client::prelude::*;
use agent_client::shortcuts::shortcut_text;
use agent_client::side_panes::{HISTORY, SETTINGS, TASKS};
use agent_client::workspaces::workspace_location_title;

use crate::actions;
use crate::effects;
use crate::menu::{MenuItem, MenuSection, PopoverMenu, Submenu};
use crate::panes::{files_pane_workspaces, new_terminal_menu, pane_icon, pane_title, preview_workspace_menu_items, PaneContext};
use crate::side_panel::icon_with_dot;
use crate::widgets::machine_icon_name;

/// The list's width on a panel with no tab.
const WIDTH: f32 = 232.0;
const ROW: f32 = 32.0;

/// The rows, in order. One with several places to open in, or several shells to start, has them as its own rows.
pub fn rows(app: &mut App, cx: &PaneContext, tasks_running: bool) -> Vec<MenuItem> {
    let shortcuts = app.doc.global_settings.shortcuts.clone();
    let row = |pane: &'static str, command: &str| MenuItem::new(pane, pane_title(pane)).icon(pane_icon(pane)).maybe_hint(shortcut_text(&shortcuts, command));
    let own = |pane: &'static str, command: &str| row(pane, command).on(move |app: &mut App| actions::open_pane(app, pane));
    let workspaces = effects::terminal_workspaces(app);
    let ssh_machines = app.doc.assets.execution_environments.ssh_machines.clone();
    // A row for a workspace, which says where it is.
    let place = |member: usize, open: Handler<App>| {
        let workspace = &workspaces[member - 1];
        let mut item = MenuItem::new(format!("workspace:{member}"), workspace.path.clone()).icon(machine_icon_name(workspace.machine.as_ref())).title(workspace_location_title(&workspace.path, workspace.machine.as_ref(), &ssh_machines));
        item.label_is_path = true;
        item.on_select = Some(open);
        item
    };

    let mut tasks = own(TASKS, "panel.tasks.toggle");
    if tasks_running {
        tasks.icon = None;
        tasks.leading = Some(icon_with_dot(pane_icon(TASKS), 14.0));
    }
    let mut rows = vec![tasks];
    let repositories = effects::review_pages(app).into_iter().map(|page| page.member).filter(|member| *member <= workspaces.len()).map(|member| place(member, Rc::new(move |app: &mut App| actions::open_git_review(app, Some(member))))).collect();
    rows.extend(choice(row("review", "panel.review.toggle"), repositories));
    let busy = effects::lifecycle_operation_running(app);
    let mut preview = row("preview", "panel.browser.toggle");
    preview = if workspaces.len() > 1 { preview.children(preview_workspace_menu_items(app, busy)) } else { preview.on(|app: &mut App| actions::open_preview_page(app, 1)) };
    rows.push(preview);
    // (numbered as the conversation's workspaces are; one without a folder yet has no files to show)
    let folders: Vec<_> = files_pane_workspaces(app).into_iter().map(|workspace| (workspace.number as usize, (workspace.machine, workspace.path))).filter(|(member, _)| *member <= workspaces.len()).collect();
    rows.extend(match folders.len() {
        0 => None,
        1 => Some(row("files", "panel.files.toggle").on(|app: &mut App| actions::open_files_page(app, None))),
        _ => Some(row("files", "panel.files.toggle").children(folders.into_iter().map(|(member, at)| place(member, Rc::new(move |app: &mut App| actions::open_files_page(app, Some(at.clone()))))).collect())),
    });
    let shells = agent_pane_terminal::new_terminal_items(new_terminal_menu(app), &cx.host_id, Rc::new(|app: &mut App| actions::open_pane(app, "terminal")));
    rows.extend(choice(row("terminal", "panel.terminal.toggle"), shells));
    // (a conversation that hasn't begun has none)
    if !cx.draft {
        rows.push(own(HISTORY, "panel.history.toggle"));
    }
    rows.push(own(SETTINGS, "app.conversation_settings.open"));
    rows
}

/// A row with these choices: none of it without one, and with only one, that one itself.
fn choice(row: MenuItem, mut choices: Vec<MenuItem>) -> Option<MenuItem> {
    match choices.len() {
        0 => None,
        1 => {
            let only = choices.remove(0);
            Some(MenuItem { on_select: only.on_select, disabled: only.disabled, ..row })
        }
        _ => Some(row.children(choices)),
    }
}

/// The `+` after the tabs.
pub fn add_menu(conversation: &str, rows: Vec<MenuItem>) -> E {
    let label = t("打开标签页", "Open a tab");
    let key = conversation.to_owned();
    PopoverMenu::new("side-panel-add", label, move |_| crate::widgets::tool_button(("side-panel-add-look", key.as_str()), "Plus", label, 24.0, 14.0)).menu_label(label).sections(move || vec![MenuSection::new("views").items(rows)]).dense().submenu(Submenu::Flyout).build()
}

/// `.key(...)` of a row of the page.
pub fn row_key(id: &str) -> u64 {
    hash_key(("side-panel-open", id))
}

/// The page of a panel with no tab: the same rows, down its middle.
pub fn page(rows: Vec<MenuItem>) -> E {
    let list = rows.into_iter().fold(col().w_full().max_w(WIDTH), |list, row| list.child(page_row(row)));
    col().key("side-panel-launcher").role(Role::Group).aria_label(t("打开标签页", "Open a tab")).w_full().h_full().center().px(24.0).arrives().child(list)
}

fn page_row(item: MenuItem) -> E {
    let MenuItem { id, label, icon: name, leading, hint, disabled, children, on_select, .. } = item;
    let t_ = theme();
    let look = {
        let label = label.clone();
        move |open: bool| {
            let mut look: E = row().w_full().h(ROW).px(10.0).gap(10.0).items_center().radius(6.0).hover_bg(t_.subtle_hover).press_bg(t_.subtle_pressed).when(open, |look| look.bg(t_.subtle_hover));
            look = look.child(leading).children(name.map(|name| icon(name, 14.0).color(t_.text_secondary)));
            look.child(text(label).ty(CAPTION).color(if disabled { t_.text_disabled } else { t_.text_primary }).flex1().ellipsis()).children(hint.map(|hint| text(hint).ty(FINE).color(t_.text_tertiary).nowrap().shrink0()))
        }
    };
    if !children.is_empty() {
        return PopoverMenu::new(("side-panel-open", id.as_str()), label.clone(), look).menu_label(label).sections(move || vec![MenuSection::new("places").items(children)]).dense().build().w_full();
    }
    let row = look(false).key(row_key(&id)).role(Role::Button).aria_label(label);
    match on_select {
        Some(open) if !disabled => row.on_click(move |app: &mut App| open(app)),
        _ => row.disabled(true),
    }
}
