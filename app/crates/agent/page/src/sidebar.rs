//! `Sidebar.tsx` and `WorkspaceOptionsMenu.tsx`: the projects and their conversations.

use std::collections::HashSet;

use agent_client::drafts::visible_conversations;
use agent_client::model::{RunTarget, Workspace};
use agent_client::prelude::*;
use agent_client::runs::ConversationStatus;
use agent_client::ui_store::{SIDEBAR_DEFAULT_WIDTH, SIDEBAR_MAX_WIDTH, SIDEBAR_MIN_WIDTH};
use agent_client::workspaces::{is_reserved_workspace, is_temporary_workspace, registered_project_workspaces, workspace_location_title};

use crate::menu::{menu_is_open, open_menu_at, MenuItem, MenuSection, PopoverMenu};
use crate::state::shell;
use crate::widgets::{confirm_delete_button, tool_button, tool_button_disabled};

/// `--sidebar-row`.
const ROW: f32 = 28.0;
/// `--sidebar-row-button`.
const ROW_BUTTON: f32 = 22.0;
/// `clampSidebarWidth`.
pub fn clamp_sidebar_width(width: f64) -> f64 {
    width.round().clamp(SIDEBAR_MIN_WIDTH, SIDEBAR_MAX_WIDTH)
}

/// The dragging of the list's rows: a conversation among those of its project, a project among the projects.
fn order() -> Sort {
    sort("sidebar")
}

fn project_id(workspace_id: &str) -> String {
    format!("project {workspace_id}")
}

/// What a row held looks like: whole, over the others.
fn held(e: E) -> E {
    let t_ = theme();
    let ground = crate::side_panel::ground();
    let line = if t_.field_stroke.a > 0 { t_.field_stroke } else { t_.divider };
    e.bg(Color { a: 255, ..ground }.over(t_.subtle_pressed)).hairline(line)
}

/// Whether a row or a project is being dragged: `pointer-sort-active`, which shows `grabbing` wherever the pointer strays.
pub fn sort_drag_active() -> bool {
    order().dragging()
}

/// The sidebar closes by leaving the frame, and what it folded is not to be forgotten for that.
pub fn keep_state_while_closed() {
    let _ = use_state("sidebar-collapsed", HashSet::<String>::new);
}

#[derive(Clone, Debug)]
struct RenameDraft {
    workspace_id: String,
    conversation_id: String,
    original: String,
    value: String,
}

fn group_key(workspace_id: &str) -> u64 {
    hash_key(("workspace-group", workspace_id))
}

fn heading_key(workspace_id: &str) -> u64 {
    hash_key(("workspace-heading", workspace_id))
}

fn conversation_key(conversation_id: &str) -> u64 {
    hash_key(("conversation-row", conversation_id))
}

const LIST_KEY: &str = "workspace-list";

/// What the pinned conversations' group goes by where a project goes by its id.
const PINNED: &str = "pinned";

/// A conversation's light in the list: none while idle, then one for running, for waiting on the user and for a run finished unseen.
pub fn conversation_status_mark(status: ConversationStatus) -> E {
    let t_ = theme();
    let label = match status {
        ConversationStatus::Running => Some(t("正在进行", "In progress")),
        ConversationStatus::Blocked => Some(t("等待你处理", "Waiting for you")),
        ConversationStatus::Completed => Some(t("已完成", "Finished")),
        ConversationStatus::Idle => None,
    };
    let dot = |color: Color| -> E { div().size(7.0, 7.0).radius(3.5).bg(color) };
    let mark = match status {
        ConversationStatus::Idle => return row().size(14.0, 12.0).shrink0(),
        ConversationStatus::Running => dot(t_.success),
        ConversationStatus::Blocked => dot(t_.caution),
        ConversationStatus::Completed => dot(t_.text_secondary),
    };
    let mut holder: E = row().size(14.0, 12.0).center().shrink0().child(mark);
    if let Some(label) = label {
        holder = holder.role(Role::Image).aria_label(label).tooltip(label);
    }
    holder
}

fn workspace_display_name(workspace: &Workspace) -> String {
    if is_temporary_workspace(workspace) { t("临时项目", "Temporary project").to_owned() } else { workspace.name.clone() }
}

/// `WorkspaceOptionsMenu`: what can be set for a project, or nothing where nothing can.
fn workspace_options_menu(workspace: &Workspace, name: &str, disabled: bool, reserved: bool, presets: &[(String, String)], templates: &[(String, String)]) -> Option<E> {
    let t_ = theme();
    let label = tf("{name} 的更多选项", "More options for {name}", &[("name", &name)]);
    let selected_id = presets.iter().find(|(id, _)| *id == workspace.default_conversation_preset_id).map(|(id, _)| id.clone());
    let workspace_id = workspace.id.clone();
    let mut items = Vec::new();
    if !reserved {
        let id = workspace_id.clone();
        items.push(MenuItem::new("edit-project", t("编辑项目…", "Edit project…")).icon("Pencil").on(move |app: &mut App| app.set_project_editor(Some(id.clone()))));
    }
    // Nothing to choose from means nothing to follow; the workspace keeps reusing its most recent settings.
    let mut children = Vec::new();
    {
        let id = workspace_id.clone();
        // No preset of its own: a new task starts from the settings the project last used.
        children.push(MenuItem::new("last-used", t("上一次", "Last used")).description(t("沿用项目上次用的设置", "Reuse the project's last settings")).checked(selected_id.is_none()).on(move |app: &mut App| app.set_workspace_default_preset(&id, "")));
    }
    for (preset_id, preset_name) in presets {
        let (id, preset) = (workspace_id.clone(), preset_id.clone());
        let shown = if preset_name.is_empty() { t("未命名预设", "Untitled preset").to_owned() } else { preset_name.clone() };
        children.push(MenuItem::new(preset_id.clone(), shown).checked(selected_id.as_ref() == Some(preset_id)).on(move |app: &mut App| app.set_workspace_default_preset(&id, &preset)));
    }
    if !presets.is_empty() {
        items.push(MenuItem::new("default-preset", t("默认对话预设", "Default conversation preset")).children(children));
    }
    // What its new tasks open with is its own choice, whatever the preset. A conversation can do without a template, so none is one too.
    let chosen = workspace.default_conversation_template_id.as_deref().filter(|id| id.is_empty() || templates.iter().any(|(template, _)| template == id));
    let template_item = |key: String, shown: String, choice: Option<String>| {
        let (id, checked) = (workspace_id.clone(), chosen == choice.as_deref());
        MenuItem::new(key, shown).checked(checked).on(move |app: &mut App| app.set_workspace_default_template(&id, choice.as_deref()))
    };
    let mut children = vec![
        template_item("template-last-used".to_owned(), t("上一次", "Last used").to_owned(), None).description(t("沿用项目上次套用的模板", "Reuse the template last applied in the project")),
        template_item("template-none".to_owned(), t("不使用", "None").to_owned(), Some(String::new())),
    ];
    children.extend(templates.iter().map(|(id, name)| template_item(format!("template:{id}"), name.clone(), Some(id.clone()))));
    if !templates.is_empty() {
        items.push(MenuItem::new("default-template", t("默认对话模板", "Default conversation template")).children(children));
    }
    if items.is_empty() {
        return None;
    }
    let key = ("workspace-options", workspace.id.as_str());
    let trigger_label = label.clone();
    let menu = PopoverMenu::new(key, label.clone(), move |open| row().center().size(ROW_BUTTON, ROW_BUTTON).radius(6.0).shrink0().hover_bg(t_.subtle_pressed).tooltip(trigger_label).child(icon("MoreVertical", 15.0).color(if disabled { t_.text_disabled } else { t_.text_secondary })).when(open, |e| e.bg(t_.subtle_pressed)))
        .menu_label(label)
        .sections(move || vec![MenuSection::new("workspace").items(items)])
        .dense()
        .anchor_to_pointer()
        .disabled(disabled)
        .build();
    // (the whole menu is what the heading reveals: a trigger inside it would wait for the pointer to be on it)
    Some(menu.reveal_unless(menu_is_open(key)))
}

/// What can be done with a conversation, from its `⋮` or a right click on it.
fn conversation_menu(app: &mut App, workspace_id: &str, conversation_id: &str, title: &str, pinned: bool, disabled: bool, rename: &Local<Option<RenameDraft>>) -> E {
    let t_ = theme();
    let label = tf("{title} 的更多选项", "More options for {title}", &[("title", &title)]);
    // The one on the page has nothing to be beside.
    let on_page = app.main_conversation_id().as_deref() == Some(conversation_id);
    let (beside, pin) = (conversation_id.to_owned(), conversation_id.to_owned());
    let (start, workspace_id, id, title) = (rename.clone(), workspace_id.to_owned(), conversation_id.to_owned(), title.to_owned());
    let trigger_label = label.clone();
    PopoverMenu::new(("conversation-options", conversation_id), label.clone(), move |open| row().center().size(ROW_BUTTON, ROW_BUTTON).radius(6.0).shrink0().hover_bg(t_.subtle_pressed).tooltip(trigger_label).child(icon("MoreVertical", 15.0).color(if disabled { t_.text_disabled } else { t_.text_secondary })).when(open, |e| e.bg(t_.subtle_pressed)))
        .menu_label(label)
        .sections(move || {
            let open_beside = (!on_page).then(|| MenuItem::new("open-beside", t("在侧边栏打开", "Open in side panel")).icon("PanelRight").on(move |app: &mut App| crate::actions::open_beside(app, &beside)));
            vec![MenuSection::new("conversation").items(open_beside.into_iter().chain([
                MenuItem::new("pin", if pinned { t("取消置顶", "Unpin") } else { t("置顶", "Pin") }).icon("Pin").on(move |app: &mut App| app.pin_conversation(&pin, !pinned)),
                MenuItem::new("rename", t("重命名", "Rename")).icon("Pencil").on(move |_: &mut App| {
                    start.set(Some(RenameDraft { workspace_id: workspace_id.clone(), conversation_id: id.clone(), original: title.clone(), value: title.clone() }));
                    focus_request(("field", ("conversation-rename", id.as_str())));
                }),
            ]))]
        })
        .dense()
        .anchor_to_pointer()
        .disabled(disabled)
        .build()
}

/// What the list draws of a project: the project without its conversations, and those by id and title. The sidebar is built every frame,
/// and a copy of the projects as they are would copy every message of every conversation loaded.
struct Group {
    workspace: Workspace,
    /// The conversations shown, as id and title.
    listed: Vec<(String, String)>,
    /// Whether it has others, which are among the pinned ones.
    has_pinned: bool,
    /// Every conversation in it, shown or not.
    conversation_ids: Vec<String>,
}

impl Group {
    /// The project, and what it has among the pinned ones, as id and title.
    fn of(workspace: &Workspace, unloaded: &HashSet<String>, pinned: &[String]) -> (Self, Vec<(String, String)>) {
        let (pins, listed): (Vec<_>, Vec<_>) = visible_conversations(&workspace.conversations, unloaded).iter().map(|conversation| (conversation.id.clone(), conversation.title.clone())).partition(|(id, _)| pinned.contains(id));
        let conversation_ids = workspace.conversations.iter().map(|conversation| conversation.id.clone()).collect();
        // Every field by name, so that one added later has to be thought about here.
        let Workspace { id, name, kind, path, machine, additional_workspaces, created_at, default_conversation_preset_id, last_conversation_settings, default_conversation_template_id, last_conversation_template_id, draft_conversation, conversations: _ } = workspace;
        let workspace = Workspace {
            id: id.clone(),
            name: name.clone(),
            kind: *kind,
            path: path.clone(),
            machine: machine.clone(),
            additional_workspaces: additional_workspaces.clone(),
            created_at: created_at.clone(),
            default_conversation_preset_id: default_conversation_preset_id.clone(),
            last_conversation_settings: last_conversation_settings.clone(),
            default_conversation_template_id: default_conversation_template_id.clone(),
            last_conversation_template_id: last_conversation_template_id.clone(),
            draft_conversation: draft_conversation.clone(),
            conversations: Vec::new(),
        };
        (Self { workspace, listed, has_pinned: !pins.is_empty(), conversation_ids }, pins)
    }
}

/// A group's heading: its icon, its name and the arrow. A press folds the group away or brings it back.
fn group_toggle(id: &str, mark: IconRef, name: &str, state: &ListState, is_collapsed: bool) -> E {
    let t_ = theme();
    let (toggled, collapsed, swallow) = (id.to_owned(), state.collapsed.clone(), state.drag.clone());
    row()
        .key(("workspace-toggle", id))
        .flex1()
        .min_w(0.0)
        .h(ROW)
        .items_center()
        .gap(7.0)
        .px(7.0)
        .radius(7.0)
        .aria_expanded(!is_collapsed)
        .aria_controls(("workspace-conversations", id))
        .child(icon(mark, 14.0).color(t_.text_secondary))
        .child(text(name.to_owned()).ty(CAPTION_STRONG).color(t_.text_primary).ellipsis().with_style(|s| s.flex_shrink = 1.0))
        .child(icon("ChevronRight", 13.0).color(t_.text_tertiary).ml(-3.0).rotate(if is_collapsed { 0.0 } else { 90.0 }))
        .on_click(move |_: &mut App| {
            if swallow.swallows_click() {
                return;
            }
            collapsed.update(|set| {
                if !set.remove(&toggled) {
                    set.insert(toggled.clone());
                }
            });
        })
}

/// The row a group's heading is in.
fn group_heading(id: &str) -> E {
    row().key(heading_key(id)).h(ROW).shrink0().items_center().gap(1.0).radius(7.0).hover_bg(theme().subtle_hover)
}

/// The conversations of a group. Opens and closes at once: a project is a list to scan, not a panel to reveal.
fn group_list(id: &str, is_collapsed: bool) -> E {
    col().key(("workspace-conversations", id)).role(Role::List).aria_hidden(is_collapsed)
}

/// A pinned conversation, and the project it is in.
struct Pinned {
    workspace_id: String,
    conversation_id: String,
    title: String,
}

/// The pinned conversations of every project, over the projects. Nothing is made in it and it has no settings.
fn pinned_group(app: &mut App, pins: &[Pinned], state: &ListState, order: &Rc<Vec<String>>, active: &Active) -> E {
    let is_collapsed = state.collapsed.with(|set| set.contains(PINNED));
    let heading = group_heading(PINNED).child(group_toggle(PINNED, "Pin".into(), t("置顶", "Pinned"), state, is_collapsed));
    let mut list = group_list(PINNED, is_collapsed);
    if !is_collapsed {
        for pin in pins {
            let locked = app.workspace_is_deleting(&pin.workspace_id);
            list = list.child(conversation_row(app, &pin.workspace_id, &pin.conversation_id, &pin.title, true, locked, state, order, active));
        }
    }
    col().key(group_key(PINNED)).shrink0().radius(8.0).child(heading).child(list)
}

/// One project's heading and its conversations.
fn workspace_group(app: &mut App, group: &Group, state: &ListState, pinned: &Rc<Vec<String>>, presets: &[(String, String)], templates: &[(String, String)], active: &Active) -> E {
    let ListState { collapsed, drag, .. } = state;
    let Group { workspace, listed, has_pinned, conversation_ids } = group;
    let temporary = is_temporary_workspace(workspace);
    let reserved = is_reserved_workspace(workspace);
    let name = workspace_display_name(workspace);
    let id = workspace.id.clone();
    let is_collapsed = collapsed.with(|set| set.contains(&id));
    let running = conversation_ids.iter().any(|conversation| app.conversation_is_busy(conversation));
    let deleting = app.workspace_is_deleting(&id);
    let delete_blocked = running || deleting;
    // The temporary project is pinned to the bottom of the list.
    let sortable = !deleting && !temporary;

    let being_dragged = drag.lifted(&project_id(&id));

    // The heading.
    let mark: IconRef = if temporary {
        "FolderClock".into()
    } else {
        match &workspace.machine {
            None => "Folder".into(),
            Some(RunTarget::Wsl { .. }) => "SquareTerminal".into(),
            Some(RunTarget::Ssh { .. }) => "Server".into(),
        }
    };
    let ssh_machines = app.doc.assets.execution_environments.ssh_machines.clone();
    let title = if temporary { name.clone() } else { registered_project_workspaces(Some(workspace)).iter().map(|entry| workspace_location_title(&entry.path, entry.machine.as_ref(), &ssh_machines)).collect::<Vec<_>>().join("\n") };
    let mut toggle = group_toggle(&id, mark, &name, state, is_collapsed).full_text(title).when(!temporary, |e| e.aria_keyshortcuts("Alt+ArrowUp Alt+ArrowDown"));
    if sortable {
        // (the temporary project is pinned to the bottom, and is no place to go)
        let projects = |app: &App| app.doc.workspaces.iter().filter(|w| !is_temporary_workspace(w)).filter_map(|w| Some((project_id(&w.id), rect_of(group_key(&w.id))?))).collect();
        let put_id = id.clone();
        toggle = toggle.on_pointer(drag.handle(&project_id(&id), LIST_KEY, projects, move |app: &mut App, next, after| {
            app.reorder_workspace(&put_id, next.trim_start_matches("project "), after);
            announce(t("项目顺序已更新", "Project order updated"));
        }));
        let move_id = id.clone();
        toggle = toggle.focusable().on_key(move |app: &mut App, press: &KeyPress| move_workspace_by_keyboard(app, &move_id, press));
    }
    let new_task_id = id.clone();
    let new_task_label = tf("在 {name} 新建任务", "Create a task in {name}", &[("name", &name)]);
    let new_task = if deleting { tool_button_disabled(("workspace-new-task", id.as_str()), "Plus", new_task_label, ROW_BUTTON, 14.0).disabled_reason(t("项目正在删除", "Project is being deleted")) } else { tool_button(("workspace-new-task", id.as_str()), "Plus", new_task_label, ROW_BUTTON, 14.0).on_click(move |app: &mut App| {
        app.open_draft_conversation(Some(&new_task_id));
    }) }.reveal_on_parent_hover();
    let mut heading = group_heading(&id).child(toggle).child(workspace_options_menu(workspace, &name, deleting, reserved, presets, templates)).child(new_task);
    if !deleting {
        let menu_id = id.clone();
        heading = heading.on_context_menu(move |_: &mut App, e: PointerEvent| open_menu_at(("workspace-options", menu_id.as_str()), e.x, e.y));
    }
    if !reserved {
        let delete_id = id.clone();
        let title = if deleting {
            Some(t("项目正在删除", "Project is being deleted").to_owned())
        } else if running {
            Some(t("当前操作结束后才能删除项目", "Wait for the current operation to finish before deleting the project").to_owned())
        } else {
            None
        };
        // An armed delete must not vanish from under the pointer that armed it.
        let armed = use_state(("confirm-delete", hash_key(("workspace-delete", id.as_str()))), || false).get();
        let delete_button =
            confirm_delete_button(
                ("workspace-delete", id.as_str()),
                tf("删除项目 {name}", "Delete project {name}", &[("name", &name)]),
                tf("确认永久删除项目 {name} 及其所有任务（目录里的文件不受影响）", "Confirm deleting project {name} and all its tasks for good (files in its directories stay)", &[("name", &name)]),
                title,
                delete_blocked,
                13.0,
                ROW_BUTTON,
                move |app: &mut App| app.delete_workspace(&delete_id),
            );
        heading = heading.child(if armed { delete_button } else { delete_button.reveal_on_parent_hover() }.mr(3.0));
    } else {
        heading = heading.pr(3.0);
    }

    let mut list = group_list(&id, is_collapsed);
    if !is_collapsed {
        for (conversation_id, conversation_title) in listed {
            list = list.child(conversation_row(app, &id, conversation_id, conversation_title, false, deleting, state, pinned, active));
        }
        if listed.is_empty() && !has_pinned {
            list = list.child(row().h(ROW).pl(28.0).items_center().child(text(t("还没有任务", "No tasks yet")).ty(FINE).color(theme().text_tertiary)));
        }
    }

    let mut group: E = col().key(group_key(&id)).shrink0().radius(8.0).child(heading).child(list);
    if being_dragged {
        group = held(group);
    }
    drag.place(&project_id(&id), group)
}

/// `moveWorkspaceByKeyboard`.
fn move_workspace_by_keyboard(app: &mut App, workspace_id: &str, press: &KeyPress) -> bool {
    if !press.alt || !matches!(press.key, Key::Up | Key::Down) {
        return false;
    }
    let up = press.key == Key::Up;
    let workspaces = &app.doc.workspaces;
    let Some(index) = workspaces.iter().position(|workspace| workspace.id == workspace_id) else { return true };
    let next = if up { index.checked_sub(1) } else { Some(index + 1) };
    let Some(target) = next.and_then(|i| workspaces.get(i)) else { return true };
    if is_temporary_workspace(&workspaces[index]) || is_temporary_workspace(target) {
        return true;
    }
    let target_id = target.id.clone();
    app.reorder_workspace(workspace_id, &target_id, !up);
    announce(if up { t("项目已向上移动", "Project moved up") } else { t("项目已向下移动", "Project moved down") });
    true
}

/// `moveConversationByKeyboard`: among the pinned ones, or among those of its project that are not.
fn move_conversation_by_keyboard(app: &mut App, workspace_id: &str, conversation_id: &str, press: &KeyPress) -> bool {
    if !press.alt || !matches!(press.key, Key::Up | Key::Down) {
        return false;
    }
    let up = press.key == Key::Up;
    let pinned = app.pinned_conversations();
    let is_pinned = pinned.iter().any(|id| id == conversation_id);
    let Some(workspace) = app.workspace(workspace_id) else { return true };
    let ids: Vec<String> = if is_pinned { pinned } else { workspace.conversations.iter().map(|conversation| conversation.id.clone()).filter(|id| !pinned.contains(id)).collect() };
    let Some(index) = ids.iter().position(|id| id == conversation_id) else { return true };
    let next = if up { index.checked_sub(1) } else { Some(index + 1) };
    let Some(target_id) = next.and_then(|i| ids.get(i)) else { return true };
    put_conversation(app, workspace_id, conversation_id, target_id, !up, is_pinned);
    announce(if up { t("对话已向上移动", "Conversation moved up") } else { t("对话已向下移动", "Conversation moved down") });
    true
}

fn put_conversation(app: &mut App, workspace_id: &str, conversation_id: &str, target_id: &str, after: bool, pinned: bool) {
    if pinned {
        app.reorder_pinned_conversation(conversation_id, target_id, after);
    } else {
        app.reorder_sidebar_conversation(workspace_id, conversation_id, target_id, after);
    }
}

/// The conversation on the page, and its project.
struct Active {
    workspace: Option<String>,
    conversation: Option<String>,
}

/// A conversation's row, in its project's group or among the pinned ones (`in_pins`). `pins`: every pinned one, in order.
#[allow(clippy::too_many_arguments)]
fn conversation_row(app: &mut App, workspace_id: &str, conversation_id: &str, title: &str, in_pins: bool, locked: bool, state: &ListState, pins: &Rc<Vec<String>>, active: &Active) -> E {
    let t_ = theme();
    let ListState { rename, drag, .. } = state;
    let is_active = active.workspace.as_deref() == Some(workspace_id) && active.conversation.as_deref() == Some(conversation_id);
    let renaming = rename.with(|draft| draft.as_ref().is_some_and(|d| d.workspace_id == workspace_id && d.conversation_id == conversation_id));
    let running = locked || app.conversation_is_busy(conversation_id);
    // Reordering touches only the project's order, never the conversation, so a running one moves like any other.
    let sortable = !locked;
    let status = app.sidebar_conversation_status(conversation_id);
    let (workspace_id_owned, conversation_id_owned) = (workspace_id.to_owned(), conversation_id.to_owned());

    let mut row_el: E = row().key(conversation_key(conversation_id)).role(Role::ListItem).h(ROW).my(1.0).shrink0().items_center().radius(7.0).at_once().hover_bg(t_.subtle_hover);
    if is_active {
        row_el = row_el.bg(t_.subtle_pressed);
    }
    if drag.lifted(conversation_id) {
        row_el = held(row_el);
    }
    row_el = row_el.child(conversation_status_mark(status).absolute().left(7.0).top(8.0).pass_through());

    if renaming {
        let field_key = ("conversation-rename", conversation_id);
        let raw_focus = hash_key(("field", field_key));
        let value = rename.with(|draft| draft.as_ref().map_or_else(String::new, |d| d.value.clone()));
        let (change, submit, keys, blur) = (rename.clone(), rename.clone(), rename.clone(), rename.clone());
        let input = field::<App>(field_key, value)
            .ty(CAPTION)
            .select_on_focus(true)
            .on_change(move |_, value| change.update(|draft| {
                if let Some(d) = draft {
                    d.value = value;
                }
            }))
            .on_submit(move |app, _| finish_rename(app, &submit))
            .on_key(move |_, press| {
                if press.key == Key::Escape {
                    keys.set(None);
                    return true;
                }
                false
            })
            .on_blur(move |app, _| finish_rename(app, &blur))
            .build()
            .aria_label(tf("重命名 {title}", "Rename {title}", &[("title", &title)]))
            .flex1()
            .h(22.0);
        let _ = raw_focus;
        row_el = row_el.pl(25.0).child(input);
    } else {
        let (select_workspace, select_conversation, swallow) = (workspace_id_owned.clone(), conversation_id_owned.clone(), drag.clone());
        let mut main: E = row().key(("conversation-main", conversation_id)).aria_keyshortcuts("Alt+ArrowUp Alt+ArrowDown").flex1().min_w(0.0).h(ROW).pl(28.0).pr(7.0).items_center().child(text(title.to_owned()).ty(CAPTION).color(t_.text_primary).ellipsis().flex1()).on_click(move |app: &mut App| {
            if swallow.swallows_click() {
                return;
            }
            app.select_conversation(&select_workspace, &select_conversation);
        });
        if sortable {
            // (among those of its group only: it does not leave it)
            let (of, moved_in, moved, pins) = (workspace_id_owned.clone(), workspace_id_owned.clone(), conversation_id_owned.clone(), pins.clone());
            let rows = move |app: &App| {
                let ids: Vec<String> = if in_pins { pins.to_vec() } else { app.workspace(&of).map(|w| w.conversations.iter().map(|c| c.id.clone()).filter(|id| !pins.contains(id)).collect()).unwrap_or_default() };
                ids.into_iter().filter_map(|id| rect_of(conversation_key(&id)).map(|r| (id, r))).collect()
            };
            main = main.on_pointer(drag.handle(conversation_id, LIST_KEY, rows, move |app: &mut App, next, after| {
                put_conversation(app, &moved_in, &moved, next, after, in_pins);
                announce(t("对话顺序已更新", "Conversation order updated"));
            }));
            let (key_workspace, key_conversation) = (workspace_id_owned.clone(), conversation_id_owned.clone());
            main = main.focusable().on_key(move |app: &mut App, press: &KeyPress| move_conversation_by_keyboard(app, &key_workspace, &key_conversation, press));
        }
        row_el = row_el.child(main);
    }

    // The actions.
    let menu_key = ("conversation-options", conversation_id);
    let menu = conversation_menu(app, workspace_id, conversation_id, title, in_pins, renaming || locked, rename);
    if !renaming && !locked {
        let menu_id = conversation_id_owned.clone();
        row_el = row_el.on_context_menu(move |_: &mut App, e: PointerEvent| open_menu_at(("conversation-options", menu_id.as_str()), e.x, e.y));
    }
    let (delete_workspace, delete_conversation) = (workspace_id_owned.clone(), conversation_id_owned.clone());
    let delete_button = confirm_delete_button(
        ("conversation-delete", conversation_id),
        tf("删除 {title}", "Delete {title}", &[("title", &title)]),
        tf("确认删除 {title}", "Confirm deleting {title}", &[("title", &title)]),
        running.then(|| t("当前操作结束后才能删除", "Wait for the current operation to finish before deleting").to_owned()),
        running,
        13.0,
        ROW_BUTTON,
        move |app: &mut App| app.delete_conversation(&delete_workspace, &delete_conversation),
    );
    let actions: E = row().items_center().gap(1.0).mr(3.0).shrink0().child(menu).child(delete_button);
    // A row being renamed and one whose menu is open keep them lit; the rest show on hover, and a row's armed delete must not vanish
    // from under it.
    let armed = use_state(("confirm-delete", hash_key(("conversation-delete", conversation_id))), || false).get();
    row_el = row_el.child(if renaming || armed || menu_is_open(menu_key) { actions } else { actions.reveal_on_parent_hover() });

    drag.place(conversation_id, row_el)
}

/// `finishRename`.
fn finish_rename(app: &mut App, rename: &Local<Option<RenameDraft>>) {
    let Some(draft) = rename.update(Option::take) else { return };
    let title = draft.value.trim();
    if !title.is_empty() && title != draft.original {
        app.rename_conversation(&draft.workspace_id, &draft.conversation_id, title);
    }
}

/// The resize handle: drag, arrow keys, and a double click for the default.
fn resize_handle(app: &mut App) -> E {
    let t_ = theme();
    let width = app.sidebar_width();
    let session = use_state("sidebar-resize-start", || None::<f64>);
    let resizing = shell(app).sidebar_resizing;
    let press = session.clone();
    let mut handle: E = div()
        .key("sidebar-resize-handle")
        .role(Role::Splitter)
        .aria_label(t("调整侧栏宽度", "Resize sidebar"))
        .aria_orientation(Orientation::Vertical)
        .aria_value(width, SIDEBAR_MIN_WIDTH, SIDEBAR_MAX_WIDTH)
        .absolute()
        .top(0.0)
        .right(0.0)
        .w(8.0)
        .h_full()
        .cursor(CursorKind::ColResize)
        .tooltip(t("拖动调整侧栏宽度；双击恢复默认宽度", "Drag to resize the sidebar; double-click to restore the default width"))
        .focusable()
        .on_pointer(move |app: &mut App, e| match e.phase {
            Phase::Down => {
                let start = app.sidebar_width();
                press.set(Some(start));
                shell(app).sidebar_resizing = true;
            }
            Phase::Move => {
                if let Some(start) = press.get() {
                    app.update_sidebar_width(clamp_sidebar_width(start + f64::from(e.dx)));
                }
            }
            Phase::Up => {
                press.set(None);
                shell(app).sidebar_resizing = false;
                repaint();
            }
        })
        .on_double_click(|app: &mut App| {
            app.update_sidebar_width(SIDEBAR_DEFAULT_WIDTH);
        })
        .on_key(move |app: &mut App, press: &KeyPress| {
            let step = if press.shift { 24.0 } else { 12.0 };
            let next = match press.key {
                Key::Left => width - step,
                Key::Right => width + step,
                Key::Home => SIDEBAR_MIN_WIDTH,
                Key::End => SIDEBAR_MAX_WIDTH,
                _ => return false,
            };
            app.update_sidebar_width(clamp_sidebar_width(next));
            true
        });
    if a11y_active() {
        handle = handle.aria_value_text(tf("{width} 像素", "{width} pixels", &[("width", &width)]));
    }
    if resizing {
        handle = handle.child(div().absolute().top(0.0).right(0.0).w(2.0).h_full().bg(t_.accent.with_alpha(0.72)).pass_through());
        // Escape puts the width back.
        let cancel = session.clone();
        handle = handle.on_key_global(move |app: &mut App, press| {
            if press.key != Key::Escape {
                return false;
            }
            if let Some(start) = cancel.update(Option::take) {
                app.update_sidebar_width(start);
                shell(app).sidebar_resizing = false;
            }
            true
        });
    }
    handle
}

/// What the list keeps between frames.
struct ListState {
    collapsed: Local<HashSet<String>>,
    rename: Local<Option<RenameDraft>>,
    drag: Sort,
}

impl ListState {
    fn get() -> Self {
        Self { collapsed: use_state("sidebar-collapsed", HashSet::<String>::new), rename: use_state("sidebar-rename", || None::<RenameDraft>), drag: order() }
    }
}

/// The projects and their conversations, which scroll.
fn projects_list(app: &mut App, state: &ListState) -> E {
    let presets: Vec<(String, String)> = workspace_preset_options(app);
    let templates: Vec<(String, String)> = app.conversation_templates().into_iter().filter(|template| !template.name.is_empty()).map(|template| (template.id, template.name)).collect();
    let active = Active { workspace: app.active_workspace_id(), conversation: app.active_conversation_id() };
    let pinned = Rc::new(app.pinned_conversations());
    let mut pins: Vec<Pinned> = Vec::new();
    let groups: Vec<Group> = app
        .doc
        .workspaces
        .iter()
        .map(|workspace| {
            let (group, taken) = Group::of(workspace, &app.unloaded, &pinned);
            pins.extend(taken.into_iter().map(|(conversation_id, title)| Pinned { workspace_id: workspace.id.clone(), conversation_id, title }));
            group
        })
        .collect();
    pins.sort_by_key(|pin| pinned.iter().position(|id| *id == pin.conversation_id));
    state.drag.step();
    let mut list: E = col().key(LIST_KEY).role(Role::Navigation).aria_label(t("对话列表", "Conversation list")).flex1().min_h(0.0).scroll_y().pb(12.0).gap(6.0);
    if !pins.is_empty() {
        list = list.child(pinned_group(app, &pins, state, &pinned, &active));
    }
    for group in &groups {
        list = list.child(workspace_group(app, group, state, &pinned, &presets, &templates, &active));
    }
    list
}

fn new_project_button(size: f32, icon_size: f32) -> E {
    tool_button("new-project", "FolderPlus", t("新建项目", "New project"), size, icon_size).on_click(|app: &mut App| app.set_workspace_dialog_open(true, false))
}

/// A new conversation, over the list: lit while the one on the page is one nothing was sent in yet, which the list does not show.
fn new_conversation_row(app: &mut App) -> E {
    let t_ = theme();
    let is_active = app.draft_is_active();
    row()
        .key("new-task")
        .h(ROW)
        .mx(6.0)
        .shrink0()
        .items_center()
        .gap(7.0)
        .px(7.0)
        .radius(7.0)
        .at_once()
        .hover_bg(t_.subtle_hover)
        .when(is_active, |e| e.bg(t_.subtle_pressed))
        .aria_keyshortcuts("Meta+N")
        .child(icon("MessageSquarePlus", 14.0).color(t_.text_secondary))
        .child(text(t("新对话", "New conversation")).ty(CAPTION).color(t_.text_primary).ellipsis().flex1())
        .on_click(crate::page::new_task)
}

/// The list of conversations: the page's first part, a line on its right, put away and brought back from its head.
pub fn list_panel(app: &mut App, width: f32) -> E {
    use crate::page::{GAP, HEAD};
    let t_ = theme();
    let state = ListState::get();
    let head: E = row()
        .key("sidebar-head")
        .h(HEAD)
        .shrink0()
        .px(GAP)
        .gap(2.0)
        .items_center()
        // (where the conversation's head has it while the list is away)
        .child(crate::page::list_button(true))
        .child(text(t("对话", "Conversations")).role(Role::Heading).aria_level(2).ty(BODY_STRONG).color(t_.text_primary).nowrap().ellipsis().flex1().ml(4.0))
        .child(crate::page::search_button())
        .child(new_project_button(26.0, 15.0));
    let new_conversation = new_conversation_row(app);
    let list = projects_list(app, &state).px(6.0).pt(6.0);
    let handle = resize_handle(app);
    let panel: E = col()
        .key("sidebar")
        .role(Role::Complementary)
        .aria_label(t("项目和对话", "Projects and conversations"))
        .w(width)
        .shrink0()
        .bg(crate::side_panel::ground())
        .border_right(t_.divider)
        .clip()
        // (it lies over the conversation in a narrow window: a press on it is not one on that)
        .on_click(|_: &mut App| {})
        .child(head)
        .child(new_conversation)
        .child(list)
        .child(handle);
    state.drag.escapes(panel)
}

/// `workspacePresetOptions`: the presets a project can default to, in display order.
fn workspace_preset_options(app: &App) -> Vec<(String, String)> {
    app.doc.presets.conversation_presets.clone().into_iter().map(|preset| (preset.id, preset.name)).collect()
}
