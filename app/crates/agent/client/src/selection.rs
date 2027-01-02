//! What's selected: the active project and conversation (`activeWorkspaceId`, `activeConversationId`), back and forward
//! through what was opened, and the per-conversation choices `App.tsx` keeps beside them.
//!
//! "Unseen completions" and the run half of `conversationStatus` live in `runs` (`App::conversation_status`,
//! `RunsState::unseen_completions`), which sees runs end; this module tells it what opened.

use std::collections::{HashMap, HashSet};

use crate::drafts::is_draft_conversation_id;
use crate::model::{AttachedWorkspace, Conversation, Workspace};
use crate::runs::ConversationStatus;
use crate::workspaces::{conversation_workspaces, project_workspaces, registered_project_workspaces};
use crate::App;

#[derive(Default)]
pub(crate) struct SelectionState {
    active_workspace_id: Option<String>,
    active_conversation_id: Option<String>,
    beside: Option<String>,
    /// `contextScrollRef`: where each timeline was left.
    context_scroll: HashMap<String, f32>,
    /// `selectedWorkspaceMembers`: the composer's workspace chip, 1-based, per conversation.
    pub selected_workspace_members: HashMap<String, usize>,
    /// `reviewPageMembers`: the review pane's open page, per conversation.
    pub review_page_members: HashMap<String, usize>,
    /// The conversation whose activation effects last ran, so they run once per opening.
    activated: Option<String>,
}

fn selection(app: &mut App) -> &mut SelectionState {
    app.local::<SelectionState>()
}

/// Selection.
impl App {
    /// `activeWorkspaceId`.
    pub fn active_workspace_id(&mut self) -> Option<String> {
        if let Some(acting) = &self.acting {
            return Some(acting.workspace_id.clone());
        }
        selection(self).active_workspace_id.clone()
    }

    /// `activeConversationId`: a real conversation's id, or a draft's placeholder.
    pub fn active_conversation_id(&mut self) -> Option<String> {
        if let Some(acting) = &self.acting {
            return Some(acting.conversation_id.clone());
        }
        self.main_conversation_id()
    }

    /// The conversation the page is about, also for what runs as the side panel's one (`acting.rs`).
    pub fn main_conversation_id(&mut self) -> Option<String> {
        selection(self).active_conversation_id.clone()
    }

    /// The conversation the side panel has on screen: its body stays loaded, and what it finishes is seen.
    pub fn conversation_beside(&mut self) -> Option<String> {
        selection(self).beside.clone()
    }

    /// Says which conversation the side panel has on screen. Whether it is another than before.
    pub fn set_conversation_beside(&mut self, conversation_id: Option<&str>) -> bool {
        let state = selection(self);
        if state.beside.as_deref() == conversation_id {
            return false;
        }
        state.beside = conversation_id.map(str::to_owned);
        if let Some(id) = conversation_id {
            self.touch_conversation_body(id);
            self.note_conversation_activated(id);
            if self.is_body_unloaded(id) && !self.conversation_body_is_loading(id) {
                self.load_active_body(id);
            }
        }
        self.schedule_doc_effects();
        true
    }

    /// `setActiveWorkspaceId` and `setActiveConversationId`: moves the selection, with no more said about it.
    pub fn set_active(&mut self, workspace_id: Option<&str>, conversation_id: Option<&str>) {
        // Whoever asked for it, from here on this is what the page is about.
        self.acting = None;
        fluent::el::leave_scope();
        let state = selection(self);
        state.active_workspace_id = workspace_id.map(str::to_owned);
        state.active_conversation_id = conversation_id.map(str::to_owned);
        // TODO: the stand-in `runs` reads until its seam calls `active_workspace_id`.
        self.set_runs_active_conversation(workspace_id, conversation_id);
        self.schedule_doc_effects();
        crate::prelude::repaint();
    }

    /// `selectConversation`. The draft, its composer text included, waits where it is: the next new task returns to it.
    pub fn select_conversation(&mut self, workspace_id: &str, conversation_id: &str) {
        self.set_active(Some(workspace_id), Some(conversation_id));
        self.close_editors();
    }

    /// `selectConversation` knowing only the conversation, for what doesn't have its project at hand.
    pub fn open_conversation(&mut self, conversation_id: &str) {
        if let Some(workspace_id) = self.workspace_of_conversation(conversation_id).map(|workspace| workspace.id.clone()) {
            self.select_conversation(&workspace_id, conversation_id);
        }
    }

    /// `contextScrollRef[activeConversationId] = scrollTop`: the timeline saves this as it's left.
    pub fn set_context_scroll(&mut self, conversation_id: &str, top: f32) {
        selection(self).context_scroll.insert(conversation_id.to_owned(), top);
    }

    /// The timeline was left on its end, and is to be found there.
    pub fn forget_context_scroll(&mut self, conversation_id: &str) {
        selection(self).context_scroll.remove(conversation_id);
    }

    /// `contextScrollRef[conversationId]`: where to restore a timeline to; `None` means its end.
    pub fn context_scroll(&mut self, conversation_id: &str) -> Option<f32> {
        selection(self).context_scroll.get(conversation_id).copied()
    }

    /// The active workspace, `activeWorkspace`: a draft's project when a draft is on screen.
    pub fn active_workspace(&mut self) -> Option<&Workspace> {
        let id = self.active_workspace_id()?;
        self.workspace(&id)
    }

    /// `activeConversation`: the persisted conversation, or the draft projected as one, so the normal timeline, composer
    /// and settings surfaces render unchanged. A clone: use [`App::find_conversation`] in a view that runs every frame
    /// on a long timeline, once it knows it isn't a draft.
    pub fn active_conversation_view(&mut self) -> Option<Conversation> {
        let id = self.active_conversation_id()?;
        if is_draft_conversation_id(&id) {
            return self.draft_conversation(&id, crate::drafts::untitled()).map(|conversation| (*conversation).clone());
        }
        let workspace_id = self.active_workspace_id()?;
        self.find_conversation(&workspace_id, &id).cloned()
    }

    /// [`Self::active_conversation_view`] lent rather than copied, for what runs every frame: a stored conversation carries every
    /// message, and copying it costs as much as the timeline it holds. A draft is still projected, which is cheap.
    pub fn with_active_conversation<R>(&mut self, f: impl FnOnce(&App, Option<&Conversation>) -> R) -> R {
        let Some(id) = self.active_conversation_id() else { return f(self, None) };
        if is_draft_conversation_id(&id) {
            let draft = self.draft_conversation(&id, crate::drafts::untitled());
            return f(self, draft.as_deref());
        }
        let workspace_id = self.active_workspace_id();
        let app: &App = self;
        f(app, workspace_id.and_then(|workspace_id| app.find_conversation(&workspace_id, &id)))
    }

    /// `draftActive`.
    pub fn draft_is_active(&mut self) -> bool {
        self.active_conversation_id().is_some_and(|id| self.is_open_draft(&id))
    }

    /// `activeBodyUnloaded`: the conversation on screen is waiting for its body.
    pub fn active_body_unloaded(&mut self) -> bool {
        !self.draft_is_active() && self.active_conversation_id().is_some_and(|id| self.is_body_unloaded(&id))
    }

    /// `composerIsUnsentTask`: whether the composer belongs to a task that has never been sent. Mostly the draft, but a
    /// real conversation can be just as empty, and it's still withheld from the sidebar and still the same empty desk.
    pub fn composer_is_unsent_task(&mut self) -> bool {
        if self.draft_is_active() {
            return true;
        }
        let (Some(workspace_id), Some(id)) = (self.active_workspace_id(), self.active_conversation_id()) else { return false };
        let Some(workspace) = self.workspace(&workspace_id) else { return false };
        let Some(conversation) = workspace.conversations.iter().find(|conversation| conversation.id == id) else { return false };
        let has_children = workspace.conversations.iter().any(|candidate| candidate.parent_conversation_id.as_deref() == Some(id.as_str()));
        crate::drafts::is_unsent_conversation(conversation, has_children, &self.unloaded)
    }

    /// `activeConversationStarted`: whether the conversation has started. The project it belongs to is settled from
    /// then on, so the composer stops offering to change it.
    pub fn active_conversation_started(&mut self) -> bool {
        if self.draft_is_active() {
            return false;
        }
        let (Some(workspace_id), Some(id)) = (self.active_workspace_id(), self.active_conversation_id()) else { return false };
        self.find_conversation(&workspace_id, &id).is_some_and(|conversation| !self.conversation_has_no_contexts(conversation))
    }

    /// `activeProjectWorkspaces`: the project's own workspaces as this conversation uses them: its worktree of each stands in for it.
    pub fn active_project_workspaces(&mut self) -> Vec<AttachedWorkspace> {
        let workspace_id = self.active_workspace_id();
        self.with_active_conversation(|app, conversation| {
            let worktrees = conversation.map_or(&[][..], |conversation| &conversation.worktrees);
            project_workspaces(workspace_id.as_deref().and_then(|id| app.workspace(id)), worktrees)
        })
    }

    /// `activeRegisteredWorkspaces`: the project's workspaces as registered: what worktrees are made from, and named after.
    pub fn active_registered_workspaces(&mut self) -> Vec<AttachedWorkspace> {
        registered_project_workspaces(self.active_workspace())
    }

    /// `conversationWorkspaces(activeWorkspace, activeConversation)`: in the order the model addresses them.
    pub fn active_conversation_workspaces(&mut self) -> Vec<AttachedWorkspace> {
        let workspace_id = self.active_workspace_id();
        self.with_active_conversation(|app, conversation| conversation_workspaces(workspace_id.as_deref().and_then(|id| app.workspace(id)), conversation))
    }

    /// `activeWorkspaceMember`: the project workspace the composer's workspace chip has selected, 1-based. A selection
    /// past the end, a workspace removed from the project since, falls back to the first.
    pub fn active_workspace_member(&mut self) -> usize {
        let count = self.active_project_workspaces().len();
        let selected = self.active_conversation_id().and_then(|id| selection(self).selected_workspace_members.get(&id).copied()).unwrap_or(1);
        if selected >= 1 && selected <= count { selected } else { 1 }
    }

    /// `setSelectedWorkspaceMembers`.
    pub fn select_workspace_member(&mut self, conversation_id: &str, member: usize) {
        selection(self).selected_workspace_members.insert(conversation_id.to_owned(), member);
        crate::prelude::repaint();
    }

    /// `reviewPageMembers[id]`: the page the reader opened in the review pane.
    pub fn review_page_member(&mut self, conversation_id: &str) -> Option<usize> {
        selection(self).review_page_members.get(conversation_id).copied()
    }

    /// `setReviewPageMembers`.
    pub fn set_review_page_member(&mut self, conversation_id: &str, member: usize) {
        selection(self).review_page_members.insert(conversation_id.to_owned(), member);
        crate::prelude::repaint();
    }

    pub(crate) fn forget_selection_of(&mut self, conversation_id: &str) {
        let state = selection(self);
        state.context_scroll.remove(conversation_id);
        state.selected_workspace_members.remove(conversation_id);
        state.review_page_members.remove(conversation_id);
    }

    /// `adoptDraftConversationId`'s part: the workspace chip's choice is where the draft's terminals and Git surface were
    /// pointed, and the review pane's page and page order are the reader's; all three carry over.
    pub(crate) fn adopt_selection_of(&mut self, draft_id: &str, conversation_id: &str) {
        let state = selection(self);
        if let Some(member) = state.selected_workspace_members.remove(draft_id) {
            state.selected_workspace_members.insert(conversation_id.to_owned(), member);
        }
        if let Some(member) = state.review_page_members.remove(draft_id) {
            state.review_page_members.insert(conversation_id.to_owned(), member);
        }
    }

    /// `pinnedBodyIds`, `conversationBodies.sync`, and the touch and load on opening. Conversation bodies that must stay loaded: the one on screen, and every one with a run in flight,
    /// whose settlement splices into the body it started from.
    pub(crate) fn selection_effects(&mut self) {
        let draft_active = self.draft_is_active();
        let active = self.active_conversation_id();
        let mut pinned: HashSet<String> = self.runs().controller.summaries().keys().cloned().collect();
        if let (false, Some(id)) = (draft_active, &active) {
            pinned.insert(id.clone());
        }
        pinned.extend(self.conversation_beside());
        self.sync_conversation_bodies(&pinned);
        let opened = selection(self).activated.as_ref() != active.as_ref();
        if opened {
            selection(self).activated = active.clone();
            if let (false, Some(id)) = (draft_active, &active) {
                // Opening a conversation is what counts as using its body.
                self.touch_conversation_body(id);
                self.note_conversation_activated(id);
                // Opening one that failed before tries again.
                if self.is_body_unloaded(id) && !self.conversation_body_is_loading(id) {
                    self.load_active_body(id);
                }
            }
        } else if let (false, Some(id)) = (draft_active, &active) {
            // A body that became unloaded under the one on screen; a failure waits for the retry button.
            if self.is_body_unloaded(id) && !self.conversation_body_is_loading(id) && self.body_load_failure(id).is_none() {
                self.load_active_body(id);
            }
        }
    }
}

/// History.
impl App {
    /// `stepConversation` of the shortcut table: next or previous in the project, wrapping, because these commands move
    /// to the next conversation rather than stopping at either end.
    pub fn step_conversation(&mut self, delta: isize) {
        let (Some(workspace_id), Some(active)) = (self.active_workspace_id(), self.active_conversation_id()) else { return };
        let Some(workspace) = self.workspace(&workspace_id) else { return };
        let count = workspace.conversations.len() as isize;
        if count < 2 {
            return;
        }
        let Some(index) = workspace.conversations.iter().position(|conversation| conversation.id == active) else { return };
        let next = workspace.conversations[(index as isize + delta + count).rem_euclid(count) as usize].id.clone();
        self.select_conversation(&workspace_id, &next);
    }

    /// `conversationStatus`: the sidebar's mark: blocked on the user, running (a model run or anything the panes report
    /// through [`DocHooks::live_activity`](crate::doc::DocHooks)), a run that finished unseen, or idle.
    pub fn sidebar_conversation_status(&mut self, conversation_id: &str) -> ConversationStatus {
        let hooks = self.doc_hooks().live_activity.clone();
        let other = hooks.iter().any(|active| active(self, conversation_id));
        self.conversation_status(conversation_id, other)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::doc::test_support::{app_with, conversation, pump_until, text};
    use serde_json::Value;
    use std::sync::Arc;

    fn app(tag: &str) -> App {
        app_with(Arc::new(|_, _| Ok(Value::Null)), tag)
    }

    fn with_conversations(app: &mut App, ids: &[&str]) -> String {
        for id in ids.iter().rev() {
            let mut c = conversation(id);
            c.contexts = vec![text(&format!("{id}-u"), "user")];
            app.doc.workspaces[0].conversations.insert(0, c.into());
        }
        app.doc.workspaces[0].id.clone()
    }

    fn settle(app: &mut App) {
        for _ in 0..3 {
            app.tick();
        }
    }

    #[test]
    fn stepping_through_a_project_wraps_at_either_end() {
        let mut app = app("step");
        let workspace = with_conversations(&mut app, &["a", "b"]);
        app.select_conversation(&workspace, "b");
        app.step_conversation(1);
        assert_eq!(app.active_conversation_id().as_deref(), Some("a"));
        app.step_conversation(-1);
        assert_eq!(app.active_conversation_id().as_deref(), Some("b"));
    }

    #[test]
    fn opening_an_unloaded_conversation_loads_its_body() {
        let mut stored = conversation("c");
        stored.contexts = vec![text("u", "user")];
        let reply = serde_json::to_value(&stored).unwrap();
        let mut app = app_with(Arc::new(move |command, _| if command == "load_conversation" { Ok(reply.clone()) } else { Ok(Value::Null) }), "open-unloaded");
        app.doc.workspaces[0].conversations.insert(0, conversation("c").into());
        app.unloaded.insert("c".into());
        let workspace = app.doc.workspaces[0].id.clone();
        app.select_conversation(&workspace, "c");
        assert!(app.active_body_unloaded());
        pump_until(&mut app, "the body", |app| !app.is_body_unloaded("c"));
        assert_eq!(app.conversation("c").unwrap().contexts.len(), 1);
    }

    #[test]
    fn opening_a_conversation_that_failed_to_load_tries_again() {
        let fail = Arc::new(std::sync::Mutex::new(true));
        let failing = fail.clone();
        let reply = serde_json::to_value(conversation("c")).unwrap();
        let mut app = app_with(Arc::new(move |command, _| {
            if command != "load_conversation" {
                return Ok(Value::Null);
            }
            if *failing.lock().unwrap() { Err("gone".to_owned()) } else { Ok(reply.clone()) }
        }), "reopen-after-failure");
        let workspace = with_conversations(&mut app, &["other"]);
        app.doc.workspaces[0].conversations.insert(0, conversation("c").into());
        app.unloaded.insert("c".into());
        app.select_conversation(&workspace, "c");
        pump_until(&mut app, "the failure", |app| app.body_load_failure("c").is_some());
        // Staying on it doesn't hammer the host: the retry button is for that.
        settle(&mut app);
        assert!(app.body_load_failure("c").is_some());
        app.select_conversation(&workspace, "other");
        settle(&mut app);
        *fail.lock().unwrap() = false;
        app.select_conversation(&workspace, "c");
        pump_until(&mut app, "the retried body", |app| !app.is_body_unloaded("c"));
        assert_eq!(app.body_load_failure("c"), None);
    }

    #[test]
    fn a_selection_past_the_end_falls_back_to_the_first_workspace() {
        let mut app = app("member");
        let workspace = with_conversations(&mut app, &["a"]);
        app.doc.workspaces[0].kind = crate::model::WorkspaceKind::Directory;
        app.doc.workspaces[0].id = "project".into();
        let _ = workspace;
        app.select_conversation("project", "a");
        app.select_workspace_member("a", 5);
        assert_eq!(app.active_workspace_member(), 1);
        app.doc.workspaces[0].additional_workspaces = vec![AttachedWorkspace { machine: None, path: "/two".into() }];
        app.select_workspace_member("a", 2);
        assert_eq!(app.active_workspace_member(), 2);
    }
}
