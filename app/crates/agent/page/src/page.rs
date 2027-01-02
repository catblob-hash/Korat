//! The Agent's page and what the rest of the app does with it. Its parts (the list of conversations, the conversation, the
//! side panel) lie on one ground, a line between each two, their heads on one line. Its settings are not on it: they are
//! pages of the settings window (`settings_*` here), and whatever opens them in here opens them there.

use fluent::Theme;
use agent_client::prelude::*;
use agent_client::runs::ConversationStatus;

use crate::state::shell;

/// What the heads of the parts keep from the page's edges.
pub const GAP: f32 = 6.0;
/// The first row of each part of the page, all on one line: as high as the bars of the other pages.
pub const HEAD: f32 = 36.0;
/// The buttons in the heads.
const BUTTON: f32 = 26.0;

/// Something the page asks for that is done elsewhere in the app.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ask {
    /// Show where language models are put to work.
    Services,
}

#[derive(Default)]
struct Page {
    asked: Option<Ask>,
    /// another page is on show
    away: bool,
    /// the window is covered or minimized
    covered: bool,
    /// The page has no room for the list beside the conversation. It is then shown over it, when asked for.
    narrow: bool,
    /// Asked for, over this conversation: opening another puts it away.
    over: Option<Option<String>>,
}

/// The app is in another language: the conversations' tools are described in it from now on.
pub fn follow_language(app: &mut App) {
    app.mirror_language();
}

/// The app's theme with the user's colours for code on it.
pub fn theme(app: &App, base: Theme) -> Theme {
    agent_settings_global::with_code_theme(base, &app.doc.global_settings.appearance)
}

/// Asks the app for something, and what was asked since the last time this was looked at.
pub fn ask(app: &mut App, what: Ask) {
    app.local::<Page>().asked = Some(what);
    repaint();
}

pub fn take_asked(app: &mut App) -> Option<Ask> {
    app.local::<Page>().asked.take()
}

/// Whether the shell's page is the one the app shows. Away, its native pages (the browser's) are parked under the window's
/// drawing, and what polls for a window that can be seen rests.
pub fn set_shown(app: &mut App, shown: bool) {
    if std::mem::replace(&mut app.local::<Page>().away, !shown) == !shown {
        return;
    }
    if !shown {
        agent_pane_browser::unmount_all(app);
    }
    seen(app);
}

/// The window was covered, minimized or came back (`WindowEvent::Occluded`), for what draws and asks only while it is seen.
pub fn set_window_visible(app: &mut App, visible: bool) {
    app.local::<Page>().covered = !visible;
    agent_pane_browser::set_window_visible(app, visible);
    seen(app);
}

/// The window has the keyboard again: what may have changed in another app's window is asked for once more.
pub fn window_refocused(app: &mut App) {
    agent_settings_global::window_refocused(app);
    agent_pane_git::git_polling_wake(app);
}

/// Puts the native pages where the frame just made draws their panes (`agent_pane_browser::place_pages`).
pub use agent_pane_browser::place_pages;

#[cfg(all(debug_assertions, target_os = "macos"))]
pub use agent_pane_browser::placed as page_placed;

/// Debug builds: the side panel's width as its divider would set it (`KORAT_DEV_RESIZE`).
#[cfg(debug_assertions)]
pub fn set_side_flex(app: &mut App, side_flex: f64) {
    if let Some(conversation_id) = app.active_conversation_id() {
        app.dispatch_side_panes(agent_client::side_panes::SidePanesAction::SetSideFlex { conversation_id, side_flex });
        repaint();
    }
}

fn seen(app: &mut App) {
    let e = app.local::<Page>();
    let visible = !e.away && !e.covered;
    agent_pane_git::git_polling_set_visible(app, visible);
}

/// What the conversations have to say all together: one waits for the user before one at work, before one that finished unseen.
pub fn status(app: &mut App) -> ConversationStatus {
    let ids: Vec<String> = app.doc.workspaces.iter().flat_map(|workspace| workspace.conversations.iter().map(|conversation| conversation.id.clone())).collect();
    let rank = |status: ConversationStatus| match status {
        ConversationStatus::Idle => 0,
        ConversationStatus::Completed => 1,
        ConversationStatus::Running => 2,
        ConversationStatus::Blocked => 3,
    };
    ids.iter().map(|id| app.sidebar_conversation_status(id)).max_by_key(|status| rank(*status)).unwrap_or(ConversationStatus::Idle)
}

// ---------------------------------------------------------------- the page's own buttons

/// The list's toggle: `open`, it puts the list away.
pub(crate) fn list_button(open: bool) -> E {
    let label = if open { t("收起对话列表", "Hide the conversations") } else { t("对话列表", "Conversations") };
    crate::widgets::tool_button("list-toggle", "PanelLeft", label, BUTTON, 16.0).aria_expanded(open).on_click(toggle_list)
}

/// A new conversation, from the conversation's head: what the list's first row does, while the list is away.
fn new_task_button() -> E {
    crate::widgets::tool_button("new-task", "Plus", t("新对话（⌘N）", "New conversation (⌘N)"), BUTTON, 16.0).on_click(new_task)
}

pub(crate) fn search_button() -> E {
    crate::widgets::tool_button("search-open", "Search", t("搜索对话", "Search conversations"), BUTTON, 15.0).on_click(search)
}

/// What the conversation's head starts with while the list is away: the list back, a new conversation, the search.
pub(crate) fn away_buttons() -> E {
    row().key("list-away-buttons").gap(2.0).items_center().shrink0().child(list_button(false)).child(new_task_button()).child(search_button())
}

// ---------------------------------------------------------------- what the page's buttons do

pub fn list_is_open(app: &mut App) -> bool {
    if app.local::<Page>().narrow { app.local::<Page>().over.is_some() } else { !shell(app).sidebar_closed }
}

pub fn toggle_list(app: &mut App) {
    if app.local::<Page>().narrow {
        let over = match app.local::<Page>().over {
            Some(_) => None,
            None => Some(app.active_conversation_id()),
        };
        app.local::<Page>().over = over;
    } else {
        let state = shell(app);
        state.sidebar_closed = !state.sidebar_closed;
    }
    repaint();
}

/// Whether the list is shown on a page that has room for it beside the conversation, or has not.
pub(crate) fn list_shown(app: &mut App, narrow: bool) -> bool {
    let active = app.active_conversation_id();
    let state = app.local::<Page>();
    state.narrow = narrow;
    if !narrow || state.over.as_ref().is_some_and(|over| *over != active) {
        state.over = None;
    }
    list_is_open(app)
}

pub fn new_task(app: &mut App) {
    app.open_draft_conversation(None);
    repaint();
}

pub fn search(app: &mut App) {
    shell(app).search_open = true;
    repaint();
}

pub fn open_settings(app: &mut App) {
    crate::actions::open_global_settings(app, "providers");
    repaint();
}

// ---------------------------------------------------------------- the settings, in the app's

pub use agent_settings_global::SettingsView;

/// The page of the settings that is open: one the app shows (`show_settings`), or one asked for in here (the model
/// providers, when a task has no model), which the app is to show.
pub fn settings_open(app: &mut App) -> Option<SettingsView> {
    agent_settings_global::current_view(app)
}

/// The app shows one of the pages: it is opened, or the one open is left for it.
pub fn show_settings(app: &mut App, view: SettingsView) {
    match agent_settings_global::current_view(app) {
        None => agent_settings_global::open(app, view),
        Some(now) if now != view => agent_settings_global::select_view(app, view),
        Some(_) => {}
    }
}

/// The app no longer shows any: the open one is left, and its state goes with it.
pub fn leave_settings(app: &mut App) {
    if agent_settings_global::is_open(app) {
        agent_settings_global::close(app);
    }
}

/// A page, as it scrolls, for the app's own window.
pub fn settings_page(app: &mut App, view: SettingsView) -> E {
    agent_settings_global::page_body(app, view)
}

/// The Claude Agent provider: the document's one row of it, which runs the Claude Code CLI with the login on this machine.
/// The app lists it among its providers; the others are the app's own (`crate::offers::take_api`).
pub fn claude_agent(app: &App) -> Option<&agent_client::model::ApiProvider> {
    app.doc.assets.api_providers.iter().find(|p| p.family == agent_client::model::ProviderFamily::ClaudeAgent)
}

/// Its side of the providers page, as it is drawn here (the CLI, its login, its models), for the app's own list.
pub fn claude_agent_page(app: &mut App) -> E {
    match claude_agent(app).map(|p| p.id.clone()) {
        Some(id) => agent_settings_global::provider_body(app, &id),
        None => div(),
    }
}

// ---------------------------------------------------------------- the empty page

/// A task nothing was sent in yet: what is missing before anything can be, and where to get it.
pub fn landing(app: &mut App) -> E {
    let t_ = fluent::el::theme();
    let panel = t_.card;
    let has_model = app.doc.assets.api_providers.iter().any(|provider| provider.enabled && !provider.models.is_empty());
    // In the middle of what the timeline scrolls in, which has no height of its own to fill.
    let room = app.active_conversation_id().and_then(|id| rect_of(hash_key(("context-scroll", id.as_str())))).map(|r| r.h);
    if room.is_none() {
        repaint();
    }
    let page: E = col().key("draft-landing").h((room.unwrap_or(0.0) - 60.0).max(200.0)).center().gap(8.0).px(24.0);
    if has_model {
        return page.child(text(t("要做什么？", "What's the task?")).role(Role::Heading).aria_level(2).ty(SUBTITLE).color(t_.text_primary));
    }
    page.child(text(t("还没有模型可用", "No model to use yet")).role(Role::Heading).aria_level(2).ty(SUBTITLE).color(t_.text_primary))
        .child(text(t("开一个 LLM 服务，或者接入别家的模型。", "Start an LLM service, or connect a provider's models.")).ty(CAPTION).color(t_.text_secondary))
        .child(
            row()
                .mt(12.0)
                .gap(8.0)
                .child(accent_button(t("LLM 服务", "LLM services")).key("landing-services").h(32.0).px(16.0).on_click(|app: &mut App| ask(app, Ask::Services)))
                .child(button(t("添加提供商", "Add a provider")).key("landing-providers").h(32.0).px(16.0).bg(panel).hover_bg(panel.over(t_.subtle_hover)).press_bg(panel.over(t_.subtle_pressed)).on_click(open_settings)),
        )
}
