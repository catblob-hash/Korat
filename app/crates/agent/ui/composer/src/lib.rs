//! The composer and the cards docked on it: [`composer`], drawn every frame the conversation is on screen. It reads the active
//! conversation (draft or persisted) itself; `ComposerProps` carries what only the page knows. `attach::attach_ports` replaces the
//! file dialog and the system clipboard for tests.

pub mod approval_dock;
pub mod attach;
pub mod chips;
pub mod editor;
pub mod element_chips;
pub mod feedback;
pub mod footer;
pub mod image_strip;
pub mod meter;
pub mod question_dock;
pub mod queued;
mod rolling;
#[cfg(test)]
mod tests;

pub use chips::attach_workspace;
pub use editor::{focus_composer, put_mention_in_composer};
pub use footer::composer_add_files;
pub use image_strip::{image_strip, ImageStripProps};

use approval_dock::{tool_approval_dock, DockStack};
use attach::{watch_drag, DropZoneState};
use element_chips::{images_without_element_crops, selected_element_chips};
use feedback::attachment_drop_overlay;
use agent_client::model::{ApiProvider, AttachedWorkspace, ContextItem, ConversationSettings, ConversationWorktree, ModelProfile, QueuedMessage, RunTarget, WorkspaceKind};
use agent_client::acting::ByConversation;
use agent_client::prelude::*;
use agent_client::runs::capabilities::contexts_contain_projected_images;
use agent_client::runs::{ComposerFile, ContextUsage, ElementPick};
use agent_client::workspaces::{project_workspaces, registered_project_workspaces, worktree_for};
use agent_ui_common::popover_menu::probe::say;
use question_dock::question_dock;
use queued::queued_message_list;

/// What only the shell knows. The default fits a composer alone on screen.
#[derive(Clone)]
pub struct ComposerProps {
    /// `approvalDockOwner === "composer"`. Exactly one surface owns the pending card; the composer takes it only when no open pane
    /// claims it: the plan page for a plan card, or the asking agent's tab while it is the one shown.
    pub owns_tool_prompt: bool,
    /// `gitReviewPanelOpen && activeReviewMember === activeWorkspaceMember`.
    pub git_review_open: bool,
    /// `openGitReview(member)`.
    pub on_open_git_review: Option<Rc<dyn Fn(&mut App, usize)>>,
    /// `setMachineSettings`: opens a machine's settings, `None` being this one.
    pub on_configure_machine: Option<Rc<dyn Fn(&mut App, Option<RunTarget>)>>,
    /// `setWorkspaceSettings`: opens a workspace's settings, by its machine and the directory it is registered at.
    pub on_configure_workspace: Option<Rc<dyn Fn(&mut App, Option<RunTarget>, String)>>,
    /// `setRemoteWorkspacePicker`: opens the remote directory browser for a machine, by its display name. Its pick goes to
    /// [`attach_workspace`].
    pub on_browse_machine: Option<Rc<dyn Fn(&mut App, RunTarget, String)>>,
    /// Asks for an SSH machine to register, then browses it as [`Self::on_browse_machine`] does.
    pub on_add_machine: Option<Rc<dyn Fn(&mut App)>>,
    /// `hasNativeWorkspacePicker()`.
    pub has_native_workspace_picker: bool,
    /// Whether a terminal of this workspace is busy, which holds a Git write back. TODO(panes/terminal): the shell fills this from
    /// `terminalController` with `session.busy && ownerWorksIn(...)`.
    pub workspace_terminal_busy: Option<Rc<dyn Fn(&mut App, &str) -> bool>>,
}

impl Default for ComposerProps {
    fn default() -> Self {
        Self { owns_tool_prompt: true, git_review_open: false, on_open_git_review: None, on_configure_machine: None, on_configure_workspace: None, on_browse_machine: None, on_add_machine: None, has_native_workspace_picker: true, workspace_terminal_busy: None }
    }
}

/// `@media (max-width: 720px)`: the composer's row and footer tighten up.
pub(crate) fn narrow_window() -> bool {
    window_size().0 <= 720.0
}

/// `.composer-wrap`'s side padding, which the floating context row keeps to as well.
pub(crate) fn wrap_padding() -> f32 {
    if narrow_window() { 10.0 } else { 24.0 }
}

/// The selected model and its provider: `activeModelChoice`.
pub struct ModelChoice {
    pub provider: ApiProvider,
    pub model: ModelProfile,
}

/// `activeModelChoice`: the document-wide selection, if it names an enabled model.
pub fn active_model_choice(app: &App) -> Option<ModelChoice> {
    let (provider, model) = agent_client::doc::model_choice(&app.doc);
    let (provider, model) = (provider?, model?);
    provider.enabled.then(|| ModelChoice { provider: provider.clone(), model: model.clone() })
}

/// What the composer reads about the conversation on screen. Fields, not the conversation: a long timeline is not to be copied every
/// frame.
pub(crate) struct Active {
    pub id: String,
    pub workspace_id: Option<String>,
    pub workspace_kind: Option<WorkspaceKind>,
    pub is_draft: bool,
    pub settings: ConversationSettings,
    pub attached_workspaces: Vec<AttachedWorkspace>,
    pub queued_messages: Vec<QueuedMessage>,
    pub project_workspaces: Vec<AttachedWorkspace>,
    pub registered_workspaces: Vec<AttachedWorkspace>,
    pub member: usize,
    pub worktree: Option<ConversationWorktree>,
    pub draft_worktree_members: Vec<u32>,
    /// A draft's hand-written timeline; a persisted conversation's is read where it lies.
    pub draft_contexts: Option<Vec<ContextItem>>,
    pub started: bool,
    pub model_running: bool,
    pub lifecycle_running: bool,
    pub image_input: bool,
}

/// `active_workspace_member` copies the whole conversation to answer, so its answer is kept until something it depends on changes.
/// TODO(agent-client): drop this when the selection module can answer without the copy.
#[derive(Default)]
struct MemberMemo {
    count: usize,
    member: usize,
    /// Asked again now and then all the same, for a selection some other surface moved.
    age: u32,
}

pub(crate) fn forget_member_memo(app: &mut App) {
    app.local::<ByConversation<MemberMemo>>().clear();
}

fn workspace_member(app: &mut App, conversation_id: &str, count: usize) -> usize {
    let memo = app.local::<ByConversation<MemberMemo>>().of(conversation_id);
    memo.age += 1;
    if memo.member > 0 && memo.count == count && memo.age < 120 {
        return memo.member;
    }
    let member = app.active_workspace_member();
    *app.local::<ByConversation<MemberMemo>>().of(conversation_id) = MemberMemo { count, member, age: 0 };
    member
}

fn read_active(app: &mut App, chosen: Option<&ModelChoice>) -> Option<Active> {
    let id = app.active_conversation_id()?;
    let workspace_id = app.active_workspace_id();
    let draft = app.draft_named(&id);
    let is_draft = draft.is_some();
    let (draft_worktree_members, draft_contexts) = draft.map_or_else(Default::default, |draft| (draft.worktree_members.clone(), Some(draft.contexts.clone())));
    let (settings, attached_workspaces, queued_messages, worktrees) = match draft {
        Some(draft) => (draft.settings.clone(), draft.attached_workspaces.clone(), Vec::new(), Vec::new()),
        None => {
            let conversation = workspace_id.as_deref().and_then(|workspace| app.find_conversation(workspace, &id))?;
            (conversation.settings.clone(), conversation.attached_workspaces.clone(), conversation.queued_messages.clone(), conversation.worktrees.clone())
        }
    };
    let workspace = workspace_id.as_deref().and_then(|workspace| app.workspace(workspace));
    let workspace_kind = workspace.map(|workspace| workspace.kind);
    let project = project_workspaces(workspace, &worktrees);
    let registered = registered_project_workspaces(workspace);
    let member = workspace_member(app, &id, project.len());
    // The worktree standing in for the workspace the chip has selected; a temporary project's conversation has its scratch directory
    // as workspace 1, and a draft none yet.
    let worktree = if is_draft { None } else { registered.get(member.saturating_sub(1)).and_then(|registered| worktree_for(&worktrees, member, registered)).cloned() };
    let summaries = app.model_run_summaries();
    let summary = summaries.iter().find(|(conversation, _)| *conversation == id).map(|(_, summary)| summary.clone());
    let model_running = summary.is_some();
    let queued_messages = match &summary {
        Some(summary) => queued_messages.into_iter().filter(|message| !summary.steered_message_ids.contains(&message.id)).collect(),
        None => queued_messages,
    };
    let started = app.active_conversation_started();
    let deleting = workspace_id.as_deref().is_some_and(|workspace| app.workspace_is_deleting(workspace));
    let mut peers: Vec<String> = workspace_id.as_deref().and_then(|workspace| app.workspace(workspace)).map(|workspace| workspace.conversations.iter().map(|conversation| conversation.id.clone()).collect()).unwrap_or_default();
    if let Some(workspace) = workspace_id.as_deref()
        && app.draft_works_in(workspace)
    {
        peers.push(agent_client::drafts::draft_conversation_id(workspace));
    }
    let git_running = {
        let controller = agent_pane_git::git_controller(app);
        controller.any_mutation_is_active() && peers.iter().any(|peer| controller.mutation_is_active(peer))
    };
    Some(Active {
        draft_worktree_members,
        draft_contexts,
        id,
        workspace_id,
        workspace_kind,
        is_draft,
        settings,
        attached_workspaces,
        queued_messages,
        project_workspaces: project,
        registered_workspaces: registered,
        member,
        worktree,
        started,
        model_running,
        lifecycle_running: deleting || git_running,
        image_input: chosen.is_some_and(|choice| agent_client::model_capabilities::supports_vision(&choice.model)),
    })
}

/// `activeContextUsage`, kept until the timeline or the run changes: estimating walks the whole timeline.
#[derive(Default)]
struct UsageMemo {
    key: Option<(String, String, usize, u64, Option<String>, Option<String>)>,
    usage: ContextUsage,
}

pub(crate) fn context_usage_of(app: &mut App, active: &Active, chosen: Option<&ModelChoice>) -> ContextUsage {
    let target = chosen.map(|choice| (&choice.provider, &choice.model));
    if let Some(contexts) = &active.draft_contexts {
        let view = agent_client::runs::wire_view(contexts, target);
        return ContextUsage { tokens: agent_client::runs::estimate_wire_tokens(view), estimated: true, unprojectable: false, provider_id: chosen.map(|choice| choice.provider.id.clone()), family: chosen.map(|choice| choice.provider.family) };
    }
    let (updated_at, count) = app.conversation(&active.id).map_or((String::new(), 0), |conversation| (conversation.updated_at.clone(), conversation.contexts.len()));
    let revision = app.run_view(&active.id).map_or(0, |run| run.revision);
    let key = (active.id.clone(), updated_at, count, revision, chosen.map(|choice| choice.provider.id.clone()), chosen.map(|choice| choice.model.id.clone()));
    let memo = app.local::<ByConversation<UsageMemo>>().of(&active.id);
    if memo.key.as_ref() == Some(&key) {
        return memo.usage.clone();
    }
    let usage = app.context_usage_view(&active.id);
    *app.local::<ByConversation<UsageMemo>>().of(&active.id) = UsageMemo { key: Some(key), usage: usage.clone() };
    usage
}

/// `selectedAgentRoleCount` of the document's catalog.
pub(crate) fn selected_role_count(app: &App, agent_ids: &[String], workspace_keys: &[String]) -> usize {
    let reachable = |location: Option<&str>| location.is_none_or(|key| key.is_empty() || workspace_keys.iter().any(|known| known == key));
    let known: std::collections::HashSet<&str> = app.doc.capabilities.agents.iter().filter(|agent| reachable(agent.descriptor.workspace_key.as_deref())).map(|agent| agent.descriptor.id.as_str()).collect();
    agent_ids.iter().map(String::as_str).filter(|id| known.contains(id)).collect::<std::collections::HashSet<_>>().len()
}

/// `activeCompactNowBlocked`: why "compact now" is out of reach for the conversation on screen: a run is going, or nothing has been
/// answered since it was last compacted, so the host would have nothing new to compact.
pub(crate) fn compact_now_blocked(app: &mut App, active: &Active, chosen: Option<&ModelChoice>) -> Option<String> {
    if active.is_draft {
        return Some(t("对话还没有可压缩的内容", "There is nothing in this conversation to compact yet").to_owned());
    }
    if app.model_run_is_active(&active.id) {
        return Some(t("对话正在运行，停下后才能压缩", "The conversation is running; stop it to compact").to_owned());
    }
    let target = chosen.map(|choice| (&choice.provider, &choice.model));
    let contexts = app.conversation(&active.id).map_or(&[][..], |conversation| conversation.contexts.as_slice());
    let answered = agent_client::runs::wire_view(contexts, target).contexts.iter().any(|context| matches!(context, ContextItem::Assistant { .. } | ContextItem::Reasoning { .. } | ContextItem::Tool { .. }));
    (!answered).then(|| t("上次压缩之后还没有新的内容可以压缩", "Nothing has been added since the last compaction").to_owned())
}

pub fn send_button_key() -> u64 {
    hash_key("composer-send")
}

pub fn stop_button_key() -> u64 {
    hash_key("composer-stop")
}

pub fn composer_box_key() -> u64 {
    hash_key("composer-box")
}

/// What the primary button is doing, and the standing stop control beside it when queuing has repurposed it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SendButtonState {
    /// A running conversation must retain a visible stop control while the primary button queues.
    pub separate_stop: bool,
    /// The primary button stops instead of sending.
    pub primary_stops: bool,
    pub primary_disabled: bool,
}

/// The inputs of the send button's logic, by upstream's names.
#[derive(Clone, Copy, Debug, Default)]
pub struct SendInputs {
    pub model_running: bool,
    pub queues_message: bool,
    pub stopping: bool,
    pub image_loading: bool,
    pub lifecycle_running: bool,
    pub has_model: bool,
}

pub fn send_button_state(inputs: SendInputs) -> SendButtonState {
    let stops_run = !inputs.queues_message && inputs.model_running;
    SendButtonState {
        separate_stop: inputs.model_running && inputs.queues_message,
        primary_stops: stops_run,
        primary_disabled: inputs.stopping || (inputs.image_loading && !stops_run) || (!inputs.model_running && (inputs.lifecycle_running || !inputs.has_model)),
    }
}

fn send_button_label(inputs: SendInputs, question_pending: bool, workspace_deleting: bool) -> &'static str {
    if inputs.queues_message {
        if question_pending { t("发送", "Send") } else { t("加入排队消息", "Queue message") }
    } else if inputs.model_running {
        if inputs.stopping { t("正在停止生成", "Stopping generation") } else { t("停止生成", "Stop generating") }
    } else if workspace_deleting {
        t("项目删除中", "Project deletion in progress")
    } else {
        t("发送", "Send")
    }
}

fn stop_mark(color: Color) -> E {
    div().size(10.0, 10.0).radius(3.0).bg(color).pass_through()
}

/// `onElementPicked`: the crop rides the ordinary attachment path, so it passes the same vision, size and budget gates as any
/// dragged-in image. It just never shows up as one: the chip is what the user made, so the chip is the only thing the composer draws,
/// and recording the attachment on the pick is what lets the chip take it away. `crop` is the picture's file name and bytes.
pub fn stage_element_pick(app: &mut App, conversation_id: &str, block: String, crop: Option<(String, Vec<u8>)>) {
    let mut picks = app.composer().element_picks.get(conversation_id).cloned().unwrap_or_default();
    picks.push(ElementPick { block, screenshot_image_id: None });
    let index = picks.len() - 1;
    app.set_composer_element_picks(conversation_id, picks);
    let Some((name, bytes)) = crop else { return };
    let conversation = conversation_id.to_owned();
    app.add_composer_images(conversation_id, vec![ComposerFile { name, media_type: "image/png".to_owned(), bytes }], move |app, added| {
        let Some(image) = added.first() else { return };
        let mut picks = app.composer().element_picks.get(&conversation).cloned().unwrap_or_default();
        if let Some(pick) = picks.get_mut(index) {
            pick.screenshot_image_id = Some(image.id.clone());
        }
        app.set_composer_element_picks(&conversation, picks);
    });
}

/// The zone's state, as the drag leaf left it for this frame.
#[derive(Default)]
struct ComposerDrop(DropZoneState);

/// The composer of the conversation on screen.
pub fn composer(app: &mut App, props: ComposerProps) -> E {
    let chosen = active_model_choice(app);
    let Some(active) = read_active(app, chosen.as_ref()) else { return div() };
    if app.composer().focus_pending.take_if(|id| *id == active.id).is_some() {
        focus_composer();
    }
    let t_ = theme();
    let id = active.id.clone();

    // ---- docks
    let prompt = app.active_tool_prompt(&id);
    let stack = prompt.as_ref().map(|(_, index, total)| DockStack { index: *index, total: *total });
    let owned = prompt.as_ref().filter(|_| props.owns_tool_prompt).map(|(prompt, _, _)| prompt.clone());
    let question_pending = app.question_is_pending(&id);
    let approval = tool_approval_dock(app, &id, owned.as_ref(), stack);
    let question = question_dock(app, &id, owned.as_ref(), stack, active.lifecycle_running);
    let queued = queued_message_list(app, active.workspace_id.as_deref().unwrap_or(""), &id, &active.queued_messages);
    let context_row = chips::composer_context(app, &active, &props);

    // ---- the box
    let composer_state = app.composer();
    let draft = composer_state.drafts.get(&id).cloned().unwrap_or_default();
    let images = composer_state.image_drafts.get(&id).cloned().unwrap_or_default();
    let files = composer_state.file_drafts.get(&id).cloned().unwrap_or_default();
    let picks = composer_state.element_picks.get(&id).cloned().unwrap_or_default();
    let image_loading = composer_state.image_loading_ids.contains(&id);
    let visible_images = images_without_element_crops(&images, &picks);
    let has_payload = !draft.trim().is_empty() || !images.is_empty() || !files.is_empty();
    let queues_message = has_payload && (active.model_running || !active.queued_messages.is_empty());
    let stopping = app.model_is_stopping(&id);
    let workspace_deleting = active.workspace_id.as_deref().is_some_and(|workspace| app.workspace_is_deleting(workspace));
    // Images can outlive the model that accepted them: attach under a vision model, switch to a text-only one, and the request still
    // carries them. Sending says why it does not.
    let images_unsupported = chosen.as_ref().is_some_and(|choice| {
        !agent_client::model_capabilities::supports_vision(&choice.model)
            && (!images.is_empty()
                || match &active.draft_contexts {
                    Some(contexts) => contexts_contain_projected_images(contexts),
                    None => app.conversation(&id).is_some_and(|conversation| contexts_contain_projected_images(&conversation.contexts)),
                })
    });
    let inputs = SendInputs { model_running: active.model_running, queues_message, stopping, image_loading, lifecycle_running: active.lifecycle_running, has_model: chosen.is_some() };
    let send_state = send_button_state(inputs);
    let reads_documents = chosen.as_ref().is_some_and(|choice| agent_client::model_capabilities::reads_pdf_documents(choice.provider.family, agent_client::model_capabilities::supports_vision(&choice.model)));

    let drop_state = app.local::<ByConversation<ComposerDrop>>().of(&id).0.clone();
    let placeholder = if question_pending { t("发送消息会先交回卡片上已填的回答…", "Sending hands back the card's answers first…") } else { t("向 Agent 发送消息…", "Message the Agent…") };
    say(placeholder);
    let appearance = &app.doc.global_settings.appearance;
    let (send_binding, newline_binding, spell_check) = (appearance.send_shortcut.clone(), appearance.newline_shortcut.clone(), appearance.spell_check);
    let card = owned.as_ref().filter(|prompt| prompt.kind == agent_client::runs::PromptKind::Question).map(|prompt| question_dock::dock_key(&prompt.prompt_id));
    let area = editor::composer_text_area(&id, draft, placeholder, active.lifecycle_running, spell_check, send_binding, newline_binding, card);

    let mut box_children: Vec<E> = Vec::new();
    if let Some(overlay) = attachment_drop_overlay(&drop_state, active.image_input) {
        box_children.push(overlay);
    }
    // A failure that reached a turn is read in the timeline, where it happened. One with no turn to land on, a send refused before the run started, is said here.
    if let Some(error) = app.model_run_error(&id).filter(|error| error.request_id.is_none() && !active.model_running) {
        toast_error(error.message);
        app.dismiss_model_run_error(&id);
    }
    // (a send says it by itself, but a queue goes by itself and would only stand there)
    let stuck = images_unsupported && !active.model_running && !active.queued_messages.is_empty();
    toast_while(("queue-stuck", id.as_str()), stuck.then(|| agent_client::runs::images_not_taken(false)));
    if let Some(chips) = selected_element_chips(&id, &picks) {
        box_children.push(chips);
    }
    let (removing_image, removing_file) = (id.clone(), id.clone());
    if let Some(strip) = image_strip(app, ImageStripProps {
        key: format!("composer:{id}"),
        images: visible_images,
        files,
        compact: true,
        busy: image_loading,
        on_remove: Some(Rc::new(move |app, image| app.remove_composer_image(&removing_image, image))),
        on_remove_file: Some(Rc::new(move |app, file| app.remove_composer_file(&removing_file, file))),
        reads_documents,
    }) {
        box_children.push(strip.mb(8.0));
    }

    // ---- send
    let mut send_row: E = row().shrink0().items_center().gap(6.0);
    if send_state.separate_stop {
        // Queuing repurposes the primary button, but a running conversation must retain a visible stop control.
        let label = if stopping { t("正在停止生成", "Stopping generation") } else { t("停止生成", "Stop generating") };
        say(label);
        let stopping_id = id.clone();
        let stop: E = row().key(stop_button_key()).center().size(29.0, 29.0).radius(7.0).tooltip(label).child(stop_mark(if stopping { t_.text_disabled } else { t_.text_primary }));
        send_row = send_row.child(if stopping { stop.disabled(true).on_click(|_: &mut App| {}) } else { stop.hover_bg(t_.subtle_hover).on_click(move |app: &mut App| app.cancel_run(&stopping_id, |_, _| {})) });
    }
    let primary_label = send_button_label(inputs, question_pending, workspace_deleting);
    say(primary_label);
    let primary_color = if send_state.primary_disabled { t_.text_disabled } else { t_.text_primary };
    let primary: E = row().key(send_button_key()).center().size(29.0, 29.0).radius(7.0).tooltip(primary_label).child(if send_state.primary_stops { stop_mark(primary_color) } else { icon("ArrowUp", 17.0).color(primary_color) });
    let stopping_id = id.clone();
    let primary_stops = send_state.primary_stops;
    send_row = send_row.child(if send_state.primary_disabled {
        primary.disabled(true).on_click(|_: &mut App| {}).when(workspace_deleting && !inputs.queues_message && !inputs.model_running, |e| e.disabled_reason(primary_label))
    } else {
        primary.hover_bg(t_.subtle_hover).keep_focus().on_click(move |app: &mut App| {
            if primary_stops {
                app.cancel_run(&stopping_id, |_, _| {});
            } else {
                app.send_message();
            }
        })
    });

    box_children.push(row().items_end().gap(8.0).child(area.element).child(send_row).child(area.menu));

    // The drag's state for next frame, read where the input and the box's rectangle both are.
    let (drag_id, image_input, drag_disabled) = (id.clone(), active.image_input, active.lifecycle_running);
    box_children.push(
        custom(move |app: &mut App, ui: &mut Ui<'_>, _: Rect| {
            let zone = rect_of(composer_box_key()).unwrap_or(rect(0.0, 0.0, 0.0, 0.0));
            let next = watch_drag(app, ui, zone, &drag_id, image_input, drag_disabled);
            let slot = app.local::<ByConversation<ComposerDrop>>().of(&drag_id);
            if slot.0 != next {
                slot.0 = next;
                repaint();
            }
        })
        .w(0.0)
        .h(0.0)
        .pass_through(),
    );

    // (files dragged over the window: this is where they go)
    let wanted = drop_state.dragging && !drop_state.over;
    let composer_box: E = col().key(composer_box_key()).w_full().max_w(820.0).mx_auto().px(12.0).py(8.0).field_box(false).radius(14.0).bg(t_.card).when(wanted, |e| e.hairline(t_.control_strong_stroke)).children(box_children);

    let footer = footer::composer_footer(app, &active, chosen.as_ref());

    let wrap: E = col().key("composer-wrap").w_full().shrink0().px(wrap_padding()).pb(12.0).child(approval).child(question).child(queued).child(context_row);
    wrap.child(composer_box).child(footer)
}
