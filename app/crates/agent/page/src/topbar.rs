//! The top bar: the head of the main column. The conversation's title, its project,
//! a save that failed, and at its end the side panel's toggle while the panel is away.

use agent_client::doc::DocumentSaveStatus;
use agent_client::prelude::*;
use agent_client::workspaces::is_temporary_workspace;

use crate::page::{away_buttons, GAP, HEAD};
use crate::state::{shell, TitleDraft};

/// `saveStatusChip`, for a save that failed; one that goes well says nothing.
fn save_failed_chip(app: &mut App) -> Option<E> {
    // `@media (max-width: 720px)`: the toolbar needs the room.
    if window_size().0 <= 720.0 || app.save_status() != DocumentSaveStatus::Error {
        return None;
    }
    let color = theme().critical;
    let mut chip: E = row().aria_live(Live::Polite).h(26.0).shrink0().items_center().gap(4.0).px(5.0).child(icon("CircleAlert", 12.0).color(color)).child(text(t("保存失败", "Save failed")).ty(FINE).color(color).nowrap());
    if let Some(reason) = app.save_failure_reason() {
        chip = chip.tooltip(reason.clone()).child(text(reason).ty(FINE).color(color).ellipsis().max_w(240.0));
    }
    Some(chip)
}

/// `finishTitleRename`.
fn finish_title_rename(app: &mut App) {
    let Some(draft) = shell(app).title_draft.take() else { return };
    let title = draft.value.trim().to_owned();
    let Some(workspace) = app.active_workspace_id() else { return };
    let current = app.find_conversation(&workspace, &draft.conversation_id).map(|c| c.title.clone());
    if app.active_conversation_id().as_deref() == Some(draft.conversation_id.as_str())
        && let Some(current) = current
        && !title.is_empty()
        && title != current
    {
        app.rename_conversation(&workspace, &draft.conversation_id, &title);
    }
    repaint();
}

/// The conversation's title and its project.
fn conversation_title(app: &mut App, conversation_id: &str, title: &str) -> E {
    let t_ = theme();
    // A draft has no conversation to rename yet, and a project being deleted takes no edits.
    let locked = app.draft_is_active() || crate::effects::active_workspace_deleting(app);
    let project = app.active_workspace().map(|workspace| if is_temporary_workspace(workspace) { t("临时项目", "Temporary project").to_owned() } else { workspace.name.clone() }).unwrap_or_else(|| t("未选择项目", "No project selected").to_owned());
    let draft = shell(app).title_draft.clone().filter(|draft| draft.conversation_id == conversation_id);
    let title_type = fluent::TypeStyle { size: 13.5, line: 20.0, weight: fluent::Weight::Semibold, mono: false, italic: false, serif: false };
    let heading: E = match draft {
        Some(draft) => {
            let field_key = ("conversation-title", conversation_id);
            let sizer_text = draft.value.clone();
            let input = field::<App>(field_key, draft.value)
                .ty(title_type)
                .select_on_focus(true)
                .on_change(|app, value| {
                    if let Some(draft) = &mut shell(app).title_draft {
                        draft.value = value;
                    }
                })
                .on_submit(|app, _| finish_title_rename(app))
                .on_key(|app, press| {
                    if press.key == Key::Escape {
                        shell(app).title_draft = None;
                        return true;
                    }
                    false
                })
                .on_blur(|app, _| finish_title_rename(app))
                .build()
                .aria_label(t("对话标题", "Conversation title"));
            // Grows with what it holds, up to a limit. What sizes it is the same text, drawn clear beside the field.
            let sizer = row().px(12.0).opacity(0.0).pass_through().child(text(sizer_text).ty(title_type).nowrap());
            div().key("conversation-title-field").min_w(120.0).max_w(420.0).h(26.0).child(sizer).child(div().absolute().inset(0.0).child(input))
        }
        None => {
            let mut name: E = row().key("conversation-title-name").h(26.0).px(6.0).radius(6.0).items_center().min_w(0.0).with_style(|s| s.flex_shrink = 1.0).child(text(title.to_owned()).ty(title_type).ellipsis());
            if !locked {
                let (id, value) = (conversation_id.to_owned(), title.to_owned());
                name = name.hover_bg(t_.subtle_hover).cursor(CursorKind::Text).tooltip(t("点击重命名", "Click to rename")).on_click(move |app: &mut App| {
                    shell(app).title_draft = Some(TitleDraft { conversation_id: id.clone(), value: value.clone() });
                    focus_request(("field", ("conversation-title", id.as_str())));
                });
            }
            if a11y_active() {
                name = name.role(Role::Button).aria_disabled(locked).aria_label(if locked { title.to_owned() } else { tf("对话标题：{title}，点击重命名", "Conversation title: {title}. Click to rename", &[("title", &title)]) });
            }
            name
        }
    };
    // `<h1>`, around the button or the field.
    let heading: E = row().role(Role::Heading).aria_level(1).aria_label(title).min_w(0.0).with_style(|s| s.flex_shrink = 1.0).child(heading);
    row().min_w(0.0).ml(-6.0).items_center().gap(3.0).child(heading).child(text(project).ty(CAPTION).color(t_.text_tertiary).ellipsis().with_style(|s| s.flex_shrink = 1.0))
}

/// The bar. `end` is its last button. While the list of conversations is away its buttons are here, as far from the edge as the panel's
/// are at the other end.
pub fn topbar(app: &mut App, list_open: bool, end: Option<E>) -> E {
    let conversation = app.active_conversation_id();
    let title = app.with_active_conversation(|_, conversation| conversation.map(|conversation| conversation.title.clone()));
    let title: E = match (&conversation, &title) {
        (Some(id), Some(title)) => conversation_title(app, id, title),
        _ => row(),
    };
    let leading = if list_open { title } else { row().min_w(0.0).items_center().gap(12.0).child(away_buttons()).child(title) };
    let actions: E = row().shrink0().items_center().gap(7.0).child(save_failed_chip(app)).child(end);
    row().key("topbar").shrink0().h(HEAD).pl(if list_open { 12.0 } else { GAP }).pr(GAP).items_center().justify_between().gap(12.0).child(row().flex1().min_w(0.0).items_center().gap(7.0).child(leading)).child(actions)
}
