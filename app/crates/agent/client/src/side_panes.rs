//! Each conversation's side panel (lib/sidePanes.ts, reshaped): one panel beside the chat, a strip of tabs over one page
//! at a time. Everything (the conversation's tasks, its settings, its history, a shell, a workspace under review, a preview
//! page, a page of files, the plan, an agent) opens as a tab and closes again; with none open the panel offers what there
//! is to open. The panel comes out and goes away without closing any tab, and can be maximized over the chat. Each
//! conversation keeps its preview pages here too.
//!
//! Tabs are of two layers here, though the strip only ever shows one. A *pane* is what draws a sort of page and keeps its
//! state: `terminal` holds every shell, `files` every page of files. A *tab* is one page of a pane, with an id of its own
//! ([`tab_id`]): `terminal:<shell>`, `files:<page>`, `review:<workspace>`, `subagent:<agent>`, `preview:<session>`; the
//! tasks, the settings, a history, the plan and another conversation (`conversation:<id>`) are pane and tab in one, so
//! there is one of each at most. What a pane holds is the pane's to say; the order of the strip, across all of them, is
//! kept here ([`SidePaneLayout::strip`]).
//!
//! Upstream's reducer told "unchanged" by handing back the same object. Here [`side_panes_reducer`] returns `None`.

use std::collections::BTreeMap;

use serde_json::Value;

use crate::ui_store::UiStore;
use crate::App;

/// A pane: `tasks`, `settings`, `history`, `terminal`, `review`, `files`, `plan`, `subagent`, `history:<agent>`,
/// `preview:<session>` or `conversation:<id>`.
pub type SidePaneId = String;

/// What sort of pane or tab an id is: the part before its colon.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SidePaneKind {
    Terminal,
    Review,
    Preview,
    Files,
    Tasks,
    Plan,
    /// The conversation's own, or with a target one agent's.
    History,
    Settings,
    Subagent,
    /// Another conversation, beside the one the panel is of.
    Conversation,
    /// An id none of the above; upstream's types rule it out, so only a bug makes one. Such a tab is never opened.
    Unknown,
}

impl SidePaneKind {
    /// The name upstream's ids use.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Terminal => "terminal",
            Self::Review => "review",
            Self::Preview => "preview",
            Self::Files => "files",
            Self::Tasks => TASKS,
            Self::Plan => "plan",
            Self::History => HISTORY,
            Self::Settings => SETTINGS,
            Self::Subagent => "subagent",
            Self::Conversation => "conversation",
            Self::Unknown => "unknown",
        }
    }
}

/// The tab of the conversation's tasks.
pub const TASKS: &str = "tasks";

/// The tab of the conversation's own settings.
pub const SETTINGS: &str = "settings";

/// The tab of what happened to the conversation.
pub const HISTORY: &str = "history";

/// One conversation's side panel.
#[derive(Clone, Debug, PartialEq)]
pub struct SidePaneLayout {
    /// The panes that are open.
    pub panes: Vec<SidePaneId>,
    /// The pane on show: one of `panes`, or `None` while there are none.
    pub active: Option<SidePaneId>,
    /// The tabs in strip order, whatever pane each is of: as the last frame found them.
    pub strip: Vec<String>,
    /// The tab the last frame showed. When it has gone by the next one, its neighbour in the strip takes over. `None` after
    /// something was opened or selected, which is then what shows.
    pub shown: Option<String>,
    /// Whether the panel is out. Putting it away closes nothing.
    pub open: bool,
    /// The panel takes the chat's room as well. Never while it is away.
    pub expanded: bool,
    /// The agents the `subagent` tab shows, in their order in the strip, where each has a tab of its own. Empty exactly
    /// while that tab is closed: closing it drops them, and the last one leaving closes it.
    pub subagent_tabs: Vec<String>,
    /// The agent the `subagent` tab shows: one of `subagent_tabs`, or `None` while there are none.
    pub active_subagent: Option<String>,
    /// The workspaces (1-based, the model's numbering) under review, each a tab. Empty exactly while `review` is closed.
    pub review_tabs: Vec<usize>,
}

impl Default for SidePaneLayout {
    fn default() -> Self {
        EMPTY_LAYOUT.clone()
    }
}

/// Every conversation's side panel. Held by the app as `app.local::<SidePanesState>()`; see [`App::side_panes`].
#[derive(Clone, Debug, PartialEq)]
pub struct SidePanesState {
    pub layout_by_conversation: BTreeMap<String, SidePaneLayout>,
    /// Each conversation's preview pages, in tab order. A page is a native browser session: the conversation's own page
    /// is keyed by the conversation id, every further page by `<conversation>#<token>`.
    pub preview_sessions: BTreeMap<String, Vec<String>>,
    /// Which of its conversation's workspaces (1-based, the model's numbering) each page belongs to, by session id: the
    /// workspace whose `.korat/launch.json` its start page lists and whose servers it runs. Absent is workspace 1.
    pub preview_workspaces: BTreeMap<String, u32>,
    /// The panel's width weight against the chat's [`CHAT_TILE_FLEX`]. One for every conversation, as the panel is one
    /// panel wherever it is opened: the last width it was dragged to. The only thing that outlives the app.
    pub side_flex: f64,
}

impl Default for SidePanesState {
    fn default() -> Self {
        Self { layout_by_conversation: BTreeMap::new(), preview_sessions: BTreeMap::new(), preview_workspaces: BTreeMap::new(), side_flex: DEFAULT_SIDE_FLEX }
    }
}

/// What can happen to the side panel.
#[derive(Clone, Debug, PartialEq)]
pub enum SidePanesAction {
    /// Shows a tab: opens it after the others unless it is there already, selects it and brings the panel out.
    Open { conversation_id: String, pane: SidePaneId },
    /// [`Self::Open`], unless the tab is already the one on show: then it closes.
    Toggle { conversation_id: String, pane: SidePaneId },
    /// Closes a tab. The one on show passes to its right-hand neighbour, or off the end to its left.
    Close { conversation_id: String, pane: SidePaneId },
    /// Closes the tab on show, or puts the panel away when it has none: `panel.close`. Nothing while it is away.
    CloseLast { conversation_id: String },
    /// Selects a tab that is there, leaving the panel out or away as it is.
    Select { conversation_id: String, pane: SidePaneId },
    /// Brings the panel out or puts it away. Away, it is no longer maximized.
    SetOpen { conversation_id: String, open: bool },
    /// Maximizes the panel over the chat, bringing it out, or gives the chat its room back.
    ToggleExpand { conversation_id: String },
    /// The panel's width. Every conversation's: the action's conversation is only where the drag happened.
    SetSideFlex { conversation_id: String, side_flex: f64 },
    /// The tabs there are and their order, and the one on show: what a frame found, or what they were dragged into.
    SetStrip { conversation_id: String, tabs: Vec<String>, shown: Option<String> },
    /// Puts a workspace under review: a tab for it unless it has one, and brings the review out. Which one the review shows is
    /// `App::review_page_member`'s to say.
    OpenReview { conversation_id: String, member: usize },
    /// Takes a workspace's review away; closing the last one closes `review`.
    CloseReview { conversation_id: String, member: usize },
    /// Shows an agent's transcript: gives it a tab after the others unless it has one already, selects that tab, and
    /// opens the `subagent` tab if it isn't open yet.
    OpenSubagent { conversation_id: String, subagent_id: String },
    /// Takes an agent's tab away. Closing the shown one shows the one to its right, or to its left off the end; closing
    /// the last one closes the `subagent` tab.
    CloseSubagent { conversation_id: String, subagent_id: String },
    /// Points an agent's tab at the id the agent turned out to go by, a call id settling into the stable name id, in the
    /// same place in the strip. When the new id has a tab already, the old one only closes.
    RetargetSubagent { conversation_id: String, from: String, to: String },
    /// Adds a page to the conversation's roster. `workspace` records which workspace it belongs to; without one a page
    /// keeps what it had, and a new page belongs to workspace 1.
    RegisterPreview { conversation_id: String, session_id: String, workspace: Option<u32> },
    ForgetPreview { conversation_id: String, session_id: String },
    /// Moves a page to another workspace: the one whose server it turned out to be showing.
    SetPreviewWorkspace { conversation_id: String, session_id: String, workspace: u32 },
    /// Moves the panel a draft accumulated under its placeholder id onto the real conversation it just became, the way
    /// the composer's text and attachments move. Without it a tab opened in a draft is dropped on send and left behind to
    /// reappear, unasked, in the next draft. The draft's preview roster comes along too: its page is already named after
    /// the conversation it became.
    AdoptConversation { conversation_id: String, from: String },
    RemoveConversation { conversation_id: String },
}

impl SidePanesAction {
    /// The conversation the action is about.
    pub fn conversation_id(&self) -> &str {
        match self {
            Self::Open { conversation_id, .. }
            | Self::Toggle { conversation_id, .. }
            | Self::Close { conversation_id, .. }
            | Self::CloseLast { conversation_id }
            | Self::Select { conversation_id, .. }
            | Self::SetOpen { conversation_id, .. }
            | Self::ToggleExpand { conversation_id }
            | Self::SetSideFlex { conversation_id, .. }
            | Self::SetStrip { conversation_id, .. }
            | Self::OpenReview { conversation_id, .. }
            | Self::CloseReview { conversation_id, .. }
            | Self::OpenSubagent { conversation_id, .. }
            | Self::CloseSubagent { conversation_id, .. }
            | Self::RetargetSubagent { conversation_id, .. }
            | Self::RegisterPreview { conversation_id, .. }
            | Self::ForgetPreview { conversation_id, .. }
            | Self::SetPreviewWorkspace { conversation_id, .. }
            | Self::AdoptConversation { conversation_id, .. }
            | Self::RemoveConversation { conversation_id } => conversation_id,
        }
    }
}

pub const CHAT_TILE_FLEX: f64 = 2.0;
pub const MIN_SIDE_FLEX: f64 = 0.25;
pub const MAX_SIDE_FLEX: f64 = 8.0;
/// The panel's width before it was ever dragged: a little under half of what it shares with the chat.
pub const DEFAULT_SIDE_FLEX: f64 = 1.5;

static EMPTY_LAYOUT: SidePaneLayout = SidePaneLayout { panes: Vec::new(), active: None, strip: Vec::new(), shown: None, open: false, expanded: false, subagent_tabs: Vec::new(), active_subagent: None, review_tabs: Vec::new() };
const STORAGE_KEY: &str = "korat.sidePanes.sideFlex";
const KINDS: [SidePaneKind; 10] = [
    SidePaneKind::Terminal,
    SidePaneKind::Review,
    SidePaneKind::Preview,
    SidePaneKind::Files,
    SidePaneKind::Tasks,
    SidePaneKind::Plan,
    SidePaneKind::History,
    SidePaneKind::Settings,
    SidePaneKind::Subagent,
    SidePaneKind::Conversation,
];

/// The state nothing has happened to yet.
pub fn initial_side_panes_state() -> SidePanesState {
    SidePanesState::default()
}

/// A conversation's panel. No conversation, and one nothing has happened to, share the empty one.
pub fn side_pane_layout_for<'a>(state: &'a SidePanesState, conversation_id: Option<&str>) -> &'a SidePaneLayout {
    conversation_id.filter(|id| !id.is_empty()).and_then(|id| state.layout_by_conversation.get(id)).unwrap_or(&EMPTY_LAYOUT)
}

/// A conversation's preview pages, in tab order.
pub fn preview_sessions_for<'a>(state: &'a SidePanesState, conversation_id: Option<&str>) -> &'a [String] {
    conversation_id.filter(|id| !id.is_empty()).and_then(|id| state.preview_sessions.get(id)).map_or(&[], Vec::as_slice)
}

/// The workspace a page belongs to, 1-based. A page nobody placed belongs to workspace 1.
pub fn preview_workspace_of(state: &SidePanesState, session_id: &str) -> u32 {
    state.preview_workspaces.get(session_id).copied().filter(|workspace| *workspace >= 1).unwrap_or(1)
}

/// What sort of tab an id is.
pub fn pane_kind(id: &str) -> SidePaneKind {
    let name = id.split(':').next().unwrap_or(id);
    KINDS.into_iter().find(|kind| kind.as_str() == name).unwrap_or(SidePaneKind::Unknown)
}

/// What a tab is of: everything after the first colon, or `None` for a tab without one.
pub fn pane_target(id: &str) -> Option<&str> {
    id.split_once(':').map(|(_, target)| target)
}

/// The tab of a preview page.
pub fn preview_pane_id(session_id: &str) -> SidePaneId {
    format!("preview:{session_id}")
}

/// The tab of one page of a pane: a shell of `terminal`, an agent of `subagent`.
pub fn tab_id(pane: SidePaneKind, page: impl std::fmt::Display) -> String {
    format!("{}:{page}", pane.as_str())
}

/// The tab of an agent's history.
pub fn subagent_history_pane_id(agent: &str) -> SidePaneId {
    tab_id(SidePaneKind::History, agent)
}

/// Whether a tab is in the strip: opened, and not closed since.
pub fn pane_is_open(layout: &SidePaneLayout, id: &str) -> bool {
    layout.panes.iter().any(|pane| pane == id)
}

/// The tab the panel shows when it is out. `None`: it has none, and offers what there is to open.
pub fn shown_tab(layout: &SidePaneLayout) -> Option<&str> {
    layout.active.as_deref().filter(|active| pane_is_open(layout, active)).or(layout.panes.last().map(String::as_str))
}

/// The tab on screen: the one shown, while the panel is out.
pub fn visible_pane(layout: &SidePaneLayout) -> Option<&str> {
    layout.open.then(|| shown_tab(layout)).flatten()
}

/// Whether a tab is the one on screen.
pub fn pane_is_visible(layout: &SidePaneLayout, id: &str) -> bool {
    visible_pane(layout) == Some(id)
}

/// The agent whose transcript the `subagent` tab shows, or `None` while that tab is closed. Whether it is on screen is
/// [`pane_is_visible`]'s to say.
pub fn shown_subagent(layout: &SidePaneLayout) -> Option<&str> {
    if pane_is_open(layout, "subagent") { layout.active_subagent.as_deref() } else { None }
}

/// The session of the open preview tab, on screen or not.
pub fn open_preview_session(layout: &SidePaneLayout) -> Option<&str> {
    layout.panes.iter().find(|id| pane_kind(id) == SidePaneKind::Preview).and_then(|pane| pane_target(pane))
}

/// The session of the preview tab, while it is the one on screen: the only time the native page should be.
pub fn visible_preview_session(layout: &SidePaneLayout) -> Option<&str> {
    visible_pane(layout).filter(|pane| pane_kind(pane) == SidePaneKind::Preview).and_then(pane_target)
}

/// The conversation of the tab on screen, while that is another conversation's.
pub fn visible_conversation(layout: &SidePaneLayout) -> Option<&str> {
    visible_pane(layout).filter(|pane| pane_kind(pane) == SidePaneKind::Conversation).and_then(pane_target)
}

/// An id safe anywhere one is needed, unique per tab: its code points in base 36.
pub fn side_pane_dom_id(id: &str) -> String {
    let encoded: Vec<String> = id.chars().map(|character| base_36(u32::from(character))).collect();
    format!("side-pane-{}", encoded.join("-"))
}

fn base_36(mut value: u32) -> String {
    let mut digits = Vec::new();
    loop {
        digits.push(char::from_digit(value % 36, 36).expect("under 36"));
        value /= 36;
        if value == 0 {
            return digits.iter().rev().collect();
        }
    }
}

/// The session of a further page of a conversation.
pub fn preview_tab_session_id(conversation_id: &str, token: &str) -> String {
    format!("{conversation_id}#{token}")
}

/// The session a new page opens under: the owner's own page when the roster doesn't hold it, as that's the page the
/// model's preview tools drive and so the first to fill, and otherwise a fresh tab. `owner_id` is the host identity the
/// pages are named after (for the draft, the id it will materialize as), not always the key its roster is filed under.
/// `token` is only consulted for a tab, and has to be one the host accepts after `#`: letters, digits, `-` and `_`.
pub fn new_preview_page_session_id(roster: &[String], owner_id: &str, token: &str) -> String {
    if !roster.iter().any(|session| session == owner_id) {
        return owner_id.to_owned();
    }
    preview_tab_session_id(owner_id, token)
}

/// The tab that takes over from `gone` in `strip`: the next one along that `is_there`, as a browser's tabs do, and back from the
/// end. `None` when it was the last.
pub fn tab_after<'a>(strip: &'a [String], gone: &str, is_there: impl Fn(&str) -> bool) -> Option<&'a str> {
    let at = strip.iter().position(|tab| tab == gone).unwrap_or(strip.len());
    let after = strip.iter().skip(at + 1);
    let before = strip.iter().take(at).rev();
    after.chain(before).map(String::as_str).find(|tab| is_there(tab))
}

/// Whether a session is one of a conversation's pages.
pub fn preview_session_belongs_to_conversation(session_id: &str, conversation_id: &str) -> bool {
    session_id.strip_prefix(conversation_id).is_some_and(|rest| rest.is_empty() || rest.starts_with('#'))
}

/// Whether a session is the conversation's own page.
pub fn is_primary_preview_session(session_id: &str, conversation_id: &str) -> bool {
    session_id == conversation_id
}

/// A width weight kept inside the range the layout can draw.
pub fn clamp_flex(value: f64) -> f64 {
    if value.is_nan() { MIN_SIDE_FLEX } else { value.max(MIN_SIDE_FLEX).min(MAX_SIDE_FLEX) }
}

/// Takes a tab out of the strip, and the one on show over to a neighbour if it was that one.
fn remove_pane(layout: &mut SidePaneLayout, pane: &str) {
    let Some(index) = layout.panes.iter().position(|id| id == pane) else { return };
    let shown = shown_tab(layout) == Some(pane);
    layout.panes.remove(index);
    if shown {
        layout.active = layout.panes.get(index).or(layout.panes.last()).cloned();
    }
    // The agents are the pane's: they go with it, and opening it again starts from the one asked for. So are the workspaces.
    if pane == "subagent" {
        layout.subagent_tabs.clear();
        layout.active_subagent = None;
    } else if pane == "review" {
        layout.review_tabs.clear();
    }
}

/// Gives `from`'s place in the strip, and on show, to `to`, which must not be open.
fn rename_pane(layout: &mut SidePaneLayout, from: &str, to: &str) {
    let rename = |id: &mut SidePaneId| {
        if id == from {
            to.clone_into(id);
        }
    };
    layout.panes.iter_mut().for_each(rename);
    layout.active.iter_mut().for_each(rename);
}

/// Stores a conversation's panel. False when that's what it already has.
fn set_layout(state: &mut SidePanesState, conversation_id: &str, layout: SidePaneLayout) -> bool {
    if *side_pane_layout_for(state, Some(conversation_id)) == layout {
        return false;
    }
    state.layout_by_conversation.insert(conversation_id.to_owned(), layout);
    true
}

fn open(state: &mut SidePanesState, conversation_id: &str, pane: &str) -> bool {
    let kind = pane_kind(pane);
    if kind == SidePaneKind::Unknown {
        return false;
    }
    let mut next = side_pane_layout_for(state, Some(conversation_id)).clone();
    // A subagent pane without an agent has no transcript to show, and a review none of a workspace no diff: `OpenSubagent` and
    // `OpenReview` open them.
    if (pane == "subagent" && next.subagent_tabs.is_empty()) || (pane == "review" && next.review_tabs.is_empty()) {
        return false;
    }
    let registered = kind == SidePaneKind::Preview && register_preview(state, conversation_id, pane_target(pane).unwrap_or_default(), None);
    if !pane_is_open(&next, pane) {
        // A conversation shows one page at a time, so a second one takes the first one's tab.
        let previous = if kind == SidePaneKind::Preview { next.panes.iter().find(|id| pane_kind(id) == SidePaneKind::Preview).cloned() } else { None };
        match previous {
            Some(previous) => rename_pane(&mut next, &previous, pane),
            None => next.panes.push(pane.to_owned()),
        }
    }
    next.active = Some(pane.to_owned());
    next.shown = None;
    next.open = true;
    set_layout(state, conversation_id, next) || registered
}

fn close(state: &mut SidePanesState, conversation_id: &str, pane: &str) -> bool {
    let mut layout = side_pane_layout_for(state, Some(conversation_id)).clone();
    if !pane_is_open(&layout, pane) {
        return false;
    }
    remove_pane(&mut layout, pane);
    set_layout(state, conversation_id, layout)
}

fn set_open(state: &mut SidePanesState, conversation_id: &str, open: bool) -> bool {
    let layout = side_pane_layout_for(state, Some(conversation_id)).clone();
    if layout.open == open {
        return false;
    }
    set_layout(state, conversation_id, SidePaneLayout { open, expanded: layout.expanded && open, ..layout })
}

fn set_preview_workspace(state: &mut SidePanesState, session_id: &str, workspace: u32) -> bool {
    if workspace < 1 || state.preview_workspaces.get(session_id) == Some(&workspace) {
        return false;
    }
    state.preview_workspaces.insert(session_id.to_owned(), workspace);
    true
}

fn register_preview(state: &mut SidePanesState, conversation_id: &str, session_id: &str, workspace: Option<u32>) -> bool {
    let placed = workspace.is_some_and(|workspace| set_preview_workspace(state, session_id, workspace));
    let sessions = preview_sessions_for(state, Some(conversation_id));
    if sessions.iter().any(|session| session == session_id) {
        return placed;
    }
    let mut sessions = sessions.to_vec();
    sessions.push(session_id.to_owned());
    state.preview_sessions.insert(conversation_id.to_owned(), sessions);
    true
}

/// Applies an action in place, and says whether it changed anything.
fn reduce(state: &mut SidePanesState, action: &SidePanesAction) -> bool {
    use SidePanesAction as Action;
    let conversation_id = action.conversation_id();
    let layout = side_pane_layout_for(state, Some(conversation_id)).clone();
    match action {
        Action::Open { pane, .. } => open(state, conversation_id, pane),
        Action::Toggle { pane, .. } => {
            if pane_is_visible(&layout, pane) {
                close(state, conversation_id, pane)
            } else {
                open(state, conversation_id, pane)
            }
        }
        Action::Close { pane, .. } => close(state, conversation_id, pane),
        Action::CloseLast { .. } => match visible_pane(&layout) {
            None => set_open(state, conversation_id, false),
            Some(pane) => close(state, conversation_id, pane),
        },
        Action::Select { pane, .. } => {
            if !pane_is_open(&layout, pane) || (shown_tab(&layout) == Some(pane) && layout.shown.is_none()) {
                return false;
            }
            set_layout(state, conversation_id, SidePaneLayout { active: Some(pane.clone()), shown: None, ..layout })
        }
        Action::SetOpen { open, .. } => set_open(state, conversation_id, *open),
        Action::ToggleExpand { .. } => {
            let expanded = !layout.expanded;
            set_layout(state, conversation_id, SidePaneLayout { expanded, open: layout.open || expanded, ..layout })
        }
        Action::SetSideFlex { side_flex, .. } => {
            let side_flex = clamp_flex(*side_flex);
            if state.side_flex == side_flex {
                return false;
            }
            state.side_flex = side_flex;
            true
        }
        Action::SetStrip { tabs, shown, .. } => set_layout(state, conversation_id, SidePaneLayout { strip: tabs.clone(), shown: shown.clone(), ..layout }),
        Action::OpenReview { member, .. } => {
            let mut next = layout;
            let added = !next.review_tabs.contains(member);
            if added {
                next.review_tabs.push(*member);
                set_layout(state, conversation_id, next);
            }
            open(state, conversation_id, "review") || added
        }
        Action::CloseReview { member, .. } => {
            let mut next = layout;
            let Some(index) = next.review_tabs.iter().position(|tab| tab == member) else { return false };
            next.review_tabs.remove(index);
            if next.review_tabs.is_empty() {
                return close(state, conversation_id, "review");
            }
            set_layout(state, conversation_id, next)
        }
        Action::OpenSubagent { subagent_id, .. } => {
            let known = layout.subagent_tabs.contains(subagent_id);
            let mut selected = false;
            if !known || layout.active_subagent.as_ref() != Some(subagent_id) {
                let mut next = layout;
                if !known {
                    next.subagent_tabs.push(subagent_id.clone());
                }
                next.active_subagent = Some(subagent_id.clone());
                selected = set_layout(state, conversation_id, next);
            }
            open(state, conversation_id, "subagent") || selected
        }
        Action::CloseSubagent { subagent_id, .. } => {
            let Some(index) = layout.subagent_tabs.iter().position(|id| id == subagent_id) else { return false };
            let mut next = layout;
            next.subagent_tabs.retain(|id| id != subagent_id);
            if next.subagent_tabs.is_empty() {
                return close(state, conversation_id, "subagent");
            }
            // Focus falls to the right, as a browser's does, and to the left off the end.
            if next.active_subagent.as_ref() == Some(subagent_id) {
                next.active_subagent = Some(next.subagent_tabs[index.min(next.subagent_tabs.len() - 1)].clone());
            }
            set_layout(state, conversation_id, next)
        }
        Action::RetargetSubagent { from, to, .. } => {
            if from == to || !layout.subagent_tabs.contains(from) {
                return false;
            }
            let mut next = layout;
            let (old, new) = (tab_id(SidePaneKind::Subagent, from), tab_id(SidePaneKind::Subagent, to));
            if next.shown.as_ref() == Some(&old) {
                next.shown = Some(new.clone());
            }
            if next.subagent_tabs.contains(to) {
                next.subagent_tabs.retain(|id| id != from);
                next.strip.retain(|id| *id != old);
            } else {
                next.strip.iter_mut().filter(|id| **id == old).for_each(|id| id.clone_from(&new));
                for id in &mut next.subagent_tabs {
                    if id == from {
                        id.clone_from(to);
                    }
                }
            }
            if next.active_subagent.as_ref() == Some(from) {
                next.active_subagent = Some(to.clone());
            }
            let (old, new) = (subagent_history_pane_id(from), subagent_history_pane_id(to));
            if pane_is_open(&next, &new) {
                remove_pane(&mut next, &old);
            } else if pane_is_open(&next, &old) {
                rename_pane(&mut next, &old, &new);
                next.strip.iter_mut().chain(&mut next.shown).filter(|id| **id == old).for_each(|id| id.clone_from(&new));
            }
            set_layout(state, conversation_id, next)
        }
        Action::RegisterPreview { session_id, workspace, .. } => register_preview(state, conversation_id, session_id, *workspace),
        Action::ForgetPreview { session_id, .. } => {
            let closed = close(state, conversation_id, &preview_pane_id(session_id));
            let sessions = preview_sessions_for(state, Some(conversation_id));
            if !sessions.contains(session_id) && !state.preview_workspaces.contains_key(session_id) {
                return closed;
            }
            let remaining: Vec<String> = sessions.iter().filter(|session| *session != session_id).cloned().collect();
            if remaining.is_empty() {
                state.preview_sessions.remove(conversation_id);
            } else {
                state.preview_sessions.insert(conversation_id.to_owned(), remaining);
            }
            state.preview_workspaces.remove(session_id);
            true
        }
        Action::SetPreviewWorkspace { session_id, workspace, .. } => set_preview_workspace(state, session_id, *workspace),
        Action::AdoptConversation { from, .. } => {
            if from == conversation_id {
                return false;
            }
            let Some(adopted) = state.layout_by_conversation.remove(from) else { return false };
            // The draft's page is keyed by the id it materializes as, so its tab follows. A session id minted under the
            // placeholder id names nothing the conversation owns and stays behind.
            let follows = |session: &str| preview_session_belongs_to_conversation(session, conversation_id);
            let mut carried = SidePaneLayout { expanded: false, ..adopted };
            for pane in carried.panes.clone() {
                if pane_kind(&pane) == SidePaneKind::Preview && !follows(pane_target(&pane).unwrap_or_default()) {
                    remove_pane(&mut carried, &pane);
                }
            }
            state.layout_by_conversation.insert(conversation_id.to_owned(), carried);
            let roster: Vec<String> = preview_sessions_for(state, Some(from)).iter().filter(|session| follows(session)).cloned().collect();
            state.preview_sessions.remove(from);
            if !roster.is_empty() {
                let mut sessions: Vec<String> = preview_sessions_for(state, Some(conversation_id)).iter().filter(|session| !roster.contains(session)).cloned().collect();
                sessions.extend(roster);
                state.preview_sessions.insert(conversation_id.to_owned(), sessions);
            }
            true
        }
        Action::RemoveConversation { .. } => {
            let tab = tab_id(SidePaneKind::Conversation, conversation_id);
            let mut beside = false;
            for layout in state.layout_by_conversation.values_mut().filter(|layout| layout.panes.contains(&tab)) {
                remove_pane(layout, &tab);
                beside = true;
            }
            if !state.layout_by_conversation.contains_key(conversation_id) && !state.preview_sessions.contains_key(conversation_id) {
                return beside;
            }
            for session in preview_sessions_for(state, Some(conversation_id)).to_vec() {
                state.preview_workspaces.remove(&session);
            }
            state.layout_by_conversation.remove(conversation_id);
            state.preview_sessions.remove(conversation_id);
            true
        }
    }
}

/// The state after an action, or `None` when it changes nothing (upstream's returning the same object).
pub fn side_panes_reducer(state: &SidePanesState, action: SidePanesAction) -> Option<SidePanesState> {
    let mut next = state.clone();
    reduce(&mut next, &action).then_some(next)
}

/// The state a start begins from: only the panel's width outlives the app. A missing or malformed entry reads as none.
pub fn load_side_panes_state(store: &UiStore) -> SidePanesState {
    let side_flex = store.get_json::<Value>(STORAGE_KEY).and_then(|value| value.as_f64()).filter(|flex| !flex.is_nan()).map_or(DEFAULT_SIDE_FLEX, clamp_flex);
    SidePanesState { side_flex, ..SidePanesState::default() }
}

/// Stores the panel's width.
pub fn persist_side_panes_state(store: &mut UiStore, state: &SidePanesState) {
    let side_flex = if state.side_flex.is_nan() { DEFAULT_SIDE_FLEX } else { clamp_flex(state.side_flex) };
    store.set_json(STORAGE_KEY, &side_flex);
}

/// Whether [`App::side_panes`] has read the store yet.
#[derive(Default)]
struct SidePanesLoaded(bool);

impl App {
    /// The side panels' state, read from the store the first time.
    pub fn side_panes(&mut self) -> &SidePanesState {
        if !self.local::<SidePanesLoaded>().0 {
            self.local::<SidePanesLoaded>().0 = true;
            let loaded = load_side_panes_state(self.ui_store());
            *self.local::<SidePanesState>() = loaded;
        }
        self.local::<SidePanesState>()
    }

    /// `dispatchSidePanes`: applies an action, persisting only when the panel's width changed. Consecutive dispatches
    /// observe each other. Asks for no frame: a handler already gets one, and anywhere else the caller asks.
    pub fn dispatch_side_panes(&mut self, action: SidePanesAction) {
        self.side_panes();
        let state = self.local::<SidePanesState>();
        let width = state.side_flex;
        if !reduce(state, &action) || state.side_flex == width {
            return;
        }
        let widths = SidePanesState { side_flex: state.side_flex, ..SidePanesState::default() };
        self.ui_store_update(|store| persist_side_panes_state(store, &widths));
    }
}

#[cfg(test)]
mod tests;
