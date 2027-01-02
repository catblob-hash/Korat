//! Command layer for conversation data. Every conversation change the window
//! makes passes through this module.
//!
//! The host is the sole writer of conversations. The window creates, deletes and
//! reorders them, and hands over an edit as what it changed
//! ([`crate::conversation_edit`]), which is made here to the stored conversation.
//!
//! Every command follows this fixed order:
//! 1. Write SQLite (`conversation_store`) so data is durable on return.
//! 2. Update the `DocumentStore` memory snapshot from the database's authoritative
//!    result so host readers and the renderer observe the same state. The
//!    snapshot keeps the conversation's metadata and settings; its body is
//!    recorded for attachment reclamation and stripped (`attachment_refs`).
//!
//! Bodies are read with [`load`], which serves them from the shared memory pool
//! and falls back to the database when the pool has unloaded them.

use std::collections::HashSet;
use std::path::Path;

use crate::{
    attachment_refs::AttachmentRefs,
    conversation_store::{self, ConversationStore},
    conversation_edit::ConversationEdit,
    model::{AppDocument, Conversation, Shared},
    state::AppState,
};

/// Gets the conversation store for this application data directory.
pub(crate) fn store(path: &Path) -> Result<std::sync::Arc<ConversationStore>, String> {
    conversation_store::store_for(path)
}

/// Writes the database-authoritative conversation into the memory snapshot.
/// `None` means the conversation was deleted.
pub(crate) fn sync_snapshot(
    state: &AppState,
    path: &Path,
    workspace_id: &str,
    conversation_id: &str,
    conversation: Option<Shared<Conversation>>,
) -> Result<(), String> {
    let (current, current_refs) = state.document_store.snapshot_with_refs(path)?;
    let mut document = (*current).clone();
    let mut refs = (*current_refs).clone();
    // The database's body is authoritative even when empty, which a stripped
    // conversation could not say for itself.
    let has_conversation = conversation.is_some();
    if let Some(conversation) = &conversation {
        refs.record(conversation);
    }
    patch_conversation(&mut document, workspace_id, conversation_id, conversation);
    refs.hollow(&mut document);
    reconcile_conversation_subdata(path, (&current, &current_refs), (&document, &refs));
    let rebound = crate::terminal_lifecycle::invalidated_conversations(&current, &document);
    let stored = has_conversation;
    state.document_store.commit_with_refs(path, document, refs)?;
    invalidate_rebound_conversations(state, &rebound);
    if stored {
        // A hand edit lands here; mirror it into the conversation's projection.
        crate::wire_history::on_conversation_committed(path, conversation_id);
    }
    Ok(())
}

/// A moved or deleted conversation leaves terminals and MCP sessions bound to
/// its original cwd and workspace coordination key. Invalidate them here because
/// conversation ownership changes only at this layer.
///
/// Call only after the snapshot commit succeeds; otherwise ownership is unchanged
/// and closing sessions would lose live state.
fn invalidate_rebound_conversations(state: &AppState, rebound: &HashSet<String>) {
    if rebound.is_empty() {
        return;
    }
    state
        .terminals
        .close_conversations(rebound.iter().map(String::as_str));
    state
        .mcp_sessions
        .evict_conversations(rebound.iter().map(String::as_str));
}

/// Reclaims conversation-owned image and file attachments and workflow run
/// directories. It must run at conversation write boundaries so deleted
/// conversations do not retain their attachments or run records.
fn reconcile_conversation_subdata(
    path: &Path,
    (previous, previous_refs): (&AppDocument, &AttachmentRefs),
    (next, next_refs): (&AppDocument, &AttachmentRefs),
) {
    let Some(app_data) = path.parent() else {
        return;
    };
    match template_image_ids(path) {
        // Template bodies are the one set of references no document names, so
        // reclaiming without them would read a template's own images as orphans.
        Err(error) => {
            eprintln!("The conversation was updated, but the images templates refer to could not be read; no image attachments are reclaimed this time: {error}");
        }
        Ok(pinned) => {
            let mut referenced = next_refs.image_ids(next);
            referenced.extend(pinned);
            if let Err(error) = crate::image_attachments::ImageAttachmentStore::new(app_data)
                .reconcile_referenced(&previous_refs.image_ids(previous), &referenced)
            {
                eprintln!("The conversation was updated, but quarantined image attachments are reclaimed on the next save or start: {error}");
            }
        }
    }
    match template_file_ids(path) {
        Err(error) => {
            eprintln!("The conversation was updated, but the files templates refer to could not be read; no file attachments are reclaimed this time: {error}");
        }
        Ok(pinned) => {
            let mut referenced = next_refs.file_ids(next);
            referenced.extend(pinned);
            if let Err(error) = crate::file_attachments::FileAttachmentStore::new(app_data)
                .reconcile_referenced(&previous_refs.file_ids(previous), &referenced)
            {
                eprintln!("The conversation was updated, but quarantined file attachments are reclaimed on the next save or start: {error}");
            }
        }
    }
    crate::workflow_store::remove_removed_conversation_runs(app_data, previous, next);
}

/// Image ids held by stored conversation templates, which live outside the document.
pub(crate) fn template_image_ids(path: &Path) -> Result<HashSet<String>, String> {
    store(path)?.template_image_ids()
}

/// File attachment ids held by stored conversation templates.
pub(crate) fn template_file_ids(path: &Path) -> Result<HashSet<String>, String> {
    store(path)?.template_file_ids()
}

/// Replaces, inserts, or removes a conversation in the memory document. Remove
/// it globally by ID first because a moved conversation may not be in
/// `workspace_id`.
fn patch_conversation(
    document: &mut AppDocument,
    workspace_id: &str,
    conversation_id: &str,
    conversation: Option<Shared<Conversation>>,
) {
    for workspace in &mut document.workspaces {
        workspace
            .conversations
            .retain(|candidate| candidate.id != conversation_id);
    }
    let Some(conversation) = conversation else {
        return;
    };
    if let Some(workspace) = document
        .workspaces
        .iter_mut()
        .find(|workspace| workspace.id == workspace_id)
    {
        workspace.conversations.push(conversation);
    }
}

fn shells(store: &ConversationStore, workspace_id: &str) -> Result<Vec<Shared<Conversation>>, String> {
    Ok(store.workspace_conversation_shells(workspace_id)?.into_iter().map(Shared::from).collect())
}

/// Reorders a workspace's conversations in the memory document to match the
/// database order.
fn resync_workspace(state: &AppState, path: &Path, workspace_id: &str) -> Result<(), String> {
    let store = store(path)?;
    // Shells: a reorder or deletion changes ownership and parent pointers, not
    // bodies, and the snapshot keeps no bodies anyway.
    let conversations = shells(&store, workspace_id)?;
    let current = state.document_store.current_snapshot(path)?;
    let mut document = (*current).clone();
    let moved = conversations
        .iter()
        .map(|conversation| conversation.id.clone())
        .collect::<HashSet<_>>();
    for workspace in &mut document.workspaces {
        if workspace.id == workspace_id {
            continue;
        }
        if workspace
            .conversations
            .iter()
            .any(|conversation| moved.contains(&conversation.id))
        {
            workspace.conversations = shells(&store, &workspace.id)?;
        }
    }
    if let Some(workspace) = document
        .workspaces
        .iter_mut()
        .find(|workspace| workspace.id == workspace_id)
    {
        workspace.conversations = conversations;
    }
    // Workspace moves occur through target-workspace reordering, so invalidate
    // the conversations whose old bindings changed on this path.
    let rebound = crate::terminal_lifecycle::invalidated_conversations(&current, &document);
    state.document_store.commit(path, document)?;
    invalidate_rebound_conversations(state, &rebound);
    Ok(())
}

/// Creates a conversation, including a fork target.
pub(crate) fn create(
    state: &AppState,
    path: &Path,
    workspace_id: &str,
    conversation: &Conversation,
) -> Result<Shared<Conversation>, String> {
    create_with_fork_start(state, path, workspace_id, conversation, None)
}

pub(crate) fn create_with_fork_start(
    state: &AppState,
    path: &Path,
    workspace_id: &str,
    conversation: &Conversation,
    prompt_context_id: Option<&str>,
) -> Result<Shared<Conversation>, String> {
    let store = store(path)?;
    if store.conversation(&conversation.id)?.is_some() {
        return Err(format!("Conversation {} already exists", conversation.id));
    }
    let mut next = conversation.clone();
    validate_incoming(state, path, workspace_id, &mut next, None)?;
    if let Some(prompt_context_id) = prompt_context_id {
        store.put_fork_conversation(workspace_id, &next, prompt_context_id)?;
    } else {
        store.put_conversation(workspace_id, &next)?;
    }
    if !next.settings.agent_ids.is_empty() {
        // The roles a conversation offers are security authorization and must
        // be durably stored before becoming in-memory authority.
        store.flush_durable()?;
    }
    let stored = store
        .conversation_shared(&next.id)?
        .map(Shared::<Conversation>::from)
        .ok_or_else(|| format!("Conversation {} could not be read back after it was written", conversation.id))?;
    sync_snapshot(
        state,
        path,
        workspace_id,
        &conversation.id,
        Some(stored.clone()),
    )?;
    Ok(stored)
}

/// Deletes a conversation and all of its dependent data. Its children are
/// re-parented to its parent by the store, so the workspace is re-read
/// afterwards to carry those pointers into the snapshot.
pub(crate) fn delete(
    state: &AppState,
    path: &Path,
    workspace_id: &str,
    conversation_id: &str,
) -> Result<(), String> {
    let store = store(path)?;
    store.delete_conversation(conversation_id)?;
    state.retire_conversation_tasks(conversation_id);
    if let Some(app_data) = path.parent() {
        crate::handoff::remove_notebook(app_data, conversation_id);
    }
    sync_snapshot(state, path, workspace_id, conversation_id, None)?;
    resync_workspace(state, path, workspace_id)
}

/// Makes the window's edits to the stored conversation, in order, and answers
/// with it.
///
/// While a run is writing the timeline, an edit that reaches the timeline is not
/// made at all, and the answer shows that it was not: writing the timeline
/// replaces its rows, which would delete a card the run stored after they were
/// read. The caller holds `storage_lock` throughout, and a run registers under
/// it before it writes, so when none is active at the check, the rows read next
/// are exactly the ones replaced.
pub(crate) fn edit(
    state: &AppState,
    path: &Path,
    workspace_id: &str,
    conversation_id: &str,
    edits: &[ConversationEdit],
) -> Result<Shared<Conversation>, String> {
    let store = store(path)?;
    let run_active = state.conversation_model_run_active(conversation_id);
    let current = store
        .conversation_shared(conversation_id)?
        .ok_or_else(|| format!("Conversation {conversation_id} does not exist"))?;
    let mut writes_body = false;
    let mut made = 0;
    let mut next = (*current).clone();
    for edit in edits {
        let touches_body = edit.touches_body();
        if touches_body && run_active {
            continue;
        }
        writes_body |= touches_body;
        made += 1;
        edit.apply(&mut next);
    }
    if made == 0 {
        return Ok(current.into());
    }
    validate_incoming(state, path, workspace_id, &mut next, Some(&current))?;
    let definitions_changed =
        crate::storage::conversation_agent_ids_differ(Some(&current), &next);
    if writes_body {
        store.put_conversation(workspace_id, &next)?;
    } else {
        store.put_conversation_metadata(workspace_id, &next)?;
    }
    if definitions_changed {
        store.flush_durable()?;
    }
    let stored = store
        .conversation_shared(conversation_id)?
        .ok_or_else(|| format!("Conversation {conversation_id} could not be read back after it was written"))?;
    // The user may pick another level at any time — while a turn streams and
    // while an approval card waits included — and it takes effect at once: the
    // conversation's live cell is what the running turn, its children and any
    // worker left from an earlier turn read.
    if let Some(live) = state.live_security_level(conversation_id) {
        if live.get() != stored.settings.security_level {
            live.set(stored.settings.security_level);
        }
    }
    // The plan-mode switch on the same terms: switched on or off mid-turn, the
    // next round boundary appends the guidance or the note that it ended, and
    // `exit_plan_mode` answers by the switch as it stands.
    if let Some(live) = state.live_plan_mode(conversation_id) {
        live.set(stored.settings.plan_mode_enabled);
    }
    let stored = Shared::<Conversation>::from(stored);
    sync_snapshot(state, path, workspace_id, conversation_id, Some(stored.clone()))?;
    Ok(stored)
}

/// Reorders and, when needed, moves a workspace's conversations.
pub(crate) fn reorder(
    state: &AppState,
    path: &Path,
    workspace_id: &str,
    conversation_ids: &[String],
) -> Result<(), String> {
    let store = store(path)?;
    store.set_workspace_order(workspace_id, conversation_ids)?;
    resync_workspace(state, path, workspace_id)
}

/// Reads authoritative conversation prose: from memory when the shared pool
/// holds the body, otherwise from the database. What it answers is the pool's own
/// object, not a copy.
pub(crate) fn load(path: &Path, conversation_id: &str) -> Result<Option<Shared<Conversation>>, String> {
    Ok(store(path)?.conversation_shared(conversation_id)?.map(Shared::from))
}

/// Validates a proposed conversation before writing: this gate rejects invalid
/// IDs and out-of-catalog tools. `previous` is the stored conversation when
/// there is one.
fn validate_incoming(
    state: &AppState,
    path: &Path,
    workspace_id: &str,
    conversation: &mut Conversation,
    previous: Option<&Conversation>,
) -> Result<(), String> {
    let current = state.document_store.current_snapshot(path)?;
    normalize_parent_pointer(&current, workspace_id, conversation);
    crate::storage::validate_incoming_conversation(
        &current,
        workspace_id,
        conversation,
        previous,
        state,
    )
}

/// A parent pointer is a sidebar hint, not authority, so a bad one is dropped
/// rather than refused: pointing at itself, at a conversation the document
/// does not hold, or into a cycle all become "top level". A pointer at a
/// conversation that is itself a child is rewritten to that child's own root,
/// which holds the sidebar to two levels. The tree builder in the renderer
/// applies the same rules, so both sides agree on what they draw.
fn normalize_parent_pointer(
    document: &AppDocument,
    workspace_id: &str,
    conversation: &mut Conversation,
) {
    let Some(parent) = conversation.parent_conversation_id.as_deref() else {
        return;
    };
    let parent_of = |id: &str| -> Option<Option<String>> {
        document
            .workspaces
            .iter()
            .filter(|workspace| workspace.id == workspace_id)
            .flat_map(|workspace| workspace.conversations.iter())
            .find(|candidate| candidate.id == id)
            .map(|candidate| candidate.parent_conversation_id.clone())
    };
    let limit = document
        .workspaces
        .iter()
        .map(|w| w.conversations.len())
        .sum::<usize>();
    // The last id the walk confirmed present: once the walk runs out of parents
    // this is the topmost ancestor, which is the level the sidebar draws.
    let mut root = parent.to_owned();
    let mut cursor = Some(parent.to_owned());
    let mut hops = 0usize;
    while let Some(id) = cursor {
        if id == conversation.id || hops > limit {
            conversation.parent_conversation_id = None;
            return;
        }
        match parent_of(&id) {
            None => {
                conversation.parent_conversation_id = None;
                return;
            }
            Some(next) => {
                root = id;
                cursor = next;
            }
        }
        hops += 1;
    }
    conversation.parent_conversation_id = Some(root);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::default_document;
    use crate::conversation_store::ContextStatus;
    use crate::model::ContextItem;

    fn document_with_chain() -> (AppDocument, Conversation) {
        let mut document = default_document();
        let template = document.workspaces[0].conversations[0].clone();
        let mut root = template.clone();
        root.id = "conv_root".into();
        root.parent_conversation_id = None;
        let mut middle = template.clone();
        middle.id = "conv_middle".into();
        middle.parent_conversation_id = Some("conv_root".into());
        document.workspaces[0].conversations = vec![root, middle];
        (document, template.into_inner())
    }

    #[test]
    fn reorder_refreshes_source_parent_edges_and_rejects_cross_workspace_updates() {
        let directory = tempfile::tempdir().unwrap();
        let (state, anchor, source_id, parent) = seeded(directory.path());
        let mut document = (*state.document_store.current_snapshot(&anchor).unwrap()).clone();
        let mut destination = document.workspaces[0].clone();
        destination.id = "workspace_destination".into();
        destination.conversations.clear();
        let destination_id = destination.id.clone();
        document.workspaces.push(destination);
        let mut child = parent.clone();
        child.id = "conv_child_move".into();
        child.parent_conversation_id = Some(parent.id.clone());
        document.workspaces[0].conversations.push(child.clone().into());
        state.document_store.commit(&anchor, document).unwrap();
        store(&anchor)
            .unwrap()
            .put_conversation(&source_id, &child)
            .unwrap();
        reorder(&state, &anchor, &destination_id, &[parent.id.clone()]).unwrap();
        let snapshot = state.document_store.current_snapshot(&anchor).unwrap();
        let source = snapshot
            .workspaces
            .iter()
            .find(|w| w.id == source_id)
            .unwrap();
        assert_eq!(source.conversations.len(), 1);
        assert_eq!(source.conversations[0].parent_conversation_id, None);
        let mut stale = child.clone();
        normalize_parent_pointer(&snapshot, &source_id, &mut stale);
        assert_eq!(stale.parent_conversation_id, None);
        let orphan = Conversation { parent_conversation_id: None, ..child.clone() };
        let stored = change(&state, &anchor, &source_id, &orphan, &child);
        assert_eq!(stored.parent_conversation_id, None);
    }

    #[test]
    fn a_parent_that_is_itself_a_child_collapses_to_the_root() {
        let (document, template) = document_with_chain();

        // Pointing at a root keeps the pointer as written.
        let mut child = template.clone();
        child.id = "conv_child".into();
        child.parent_conversation_id = Some("conv_root".into());
        normalize_parent_pointer(&document, &document.workspaces[0].id, &mut child);
        assert_eq!(child.parent_conversation_id.as_deref(), Some("conv_root"));

        // Pointing at a child rewrites to that child's root, holding the sidebar
        // to two levels however long the proposed chain is.
        let mut leaf = template.clone();
        leaf.id = "conv_leaf".into();
        leaf.parent_conversation_id = Some("conv_middle".into());
        normalize_parent_pointer(&document, &document.workspaces[0].id, &mut leaf);
        assert_eq!(leaf.parent_conversation_id.as_deref(), Some("conv_root"));
    }

    #[test]
    fn a_missing_self_or_cyclic_parent_becomes_top_level() {
        let (mut document, template) = document_with_chain();

        let mut dangling = template.clone();
        dangling.id = "conv_dangling".into();
        dangling.parent_conversation_id = Some("conv_gone".into());
        normalize_parent_pointer(&document, &document.workspaces[0].id, &mut dangling);
        assert_eq!(dangling.parent_conversation_id, None);

        let mut selfish = template.clone();
        selfish.id = "conv_self".into();
        selfish.parent_conversation_id = Some("conv_self".into());
        normalize_parent_pointer(&document, &document.workspaces[0].id, &mut selfish);
        assert_eq!(selfish.parent_conversation_id, None);

        // root -> middle already; proposing root under middle closes a loop.
        document.workspaces[0].conversations[1].parent_conversation_id = Some("conv_root".into());
        let mut root = document.workspaces[0].conversations[0].clone();
        root.parent_conversation_id = Some("conv_middle".into());
        normalize_parent_pointer(&document, &document.workspaces[0].id, &mut root);
        assert_eq!(root.parent_conversation_id, None);
    }

    /// A real store beside an anchor, holding the default document's first
    /// conversation; returns it as the store reads it back.
    fn seeded(directory: &Path) -> (AppState, std::path::PathBuf, String, Conversation) {
        let state = AppState::default();
        let document = default_document();
        let anchor = directory.join("document.v1.json");
        state
            .document_store
            .acquire_process_authority(&anchor)
            .unwrap();
        state
            .document_store
            .commit(&anchor, document.clone())
            .unwrap();
        let store = store(&anchor).unwrap();
        let workspace = &document.workspaces[0];
        let source = &workspace.conversations[0];
        store.put_conversation(&workspace.id, source).unwrap();
        let stored = store.conversation(&source.id).unwrap().unwrap();
        (state, anchor, workspace.id.clone(), stored)
    }

    /// One edit, from the conversation as the window saw it to the one it made of it.
    fn change(state: &AppState, anchor: &Path, workspace_id: &str, before: &Conversation, after: &Conversation) -> Shared<Conversation> {
        let made = ConversationEdit { before: before.clone().into(), after: after.clone().into() };
        edit(state, anchor, workspace_id, &after.id, &[made]).unwrap()
    }

    /// A card the user rewrote by hand is stored as they left it.
    #[test]
    fn a_hand_edited_card_is_saved_as_written() {
        let directory = tempfile::tempdir().unwrap();
        let (state, anchor, workspace_id, seen) = seeded(directory.path());
        let mut conversation = seen.clone();
        let card = conversation.contexts.iter_mut().find_map(|context| match context {
            ContextItem::Tool { input, requested_input, result, .. } => Some((input, requested_input, result)),
            _ => None,
        });
        let (input, requested_input, result) = card.expect("the seed holds a tool card");
        input.insert("path".into(), serde_json::json!("typed-by-hand"));
        *requested_input = None;
        result.output = "typed by hand".into();
        let saved = change(&state, &anchor, &workspace_id, &seen, &conversation);
        assert_eq!(saved.contexts, conversation.contexts);
        assert_eq!(load(&anchor, &conversation.id).unwrap().unwrap().contexts, conversation.contexts);
    }

    /// The user may move the level at any time: a write during a run lands at
    /// once and reaches the cell the running turn and its children read, and a
    /// write after it reaches workers that outlived the turn.
    #[test]
    fn a_settings_write_moves_the_level_during_and_between_runs() {
        let directory = tempfile::tempdir().unwrap();
        let (state, anchor, workspace_id, stored) = seeded(directory.path());
        let cell = state
            .live_security_level_for_run(&stored.id, crate::model::SecurityLevel::RequestApproval);
        let (cancel, _) = state.begin_model_run("run-level", &stored.id).unwrap();

        let mut proposal = stored.clone();
        proposal.settings.security_level = crate::model::SecurityLevel::AllowEdits;
        let written = change(&state, &anchor, &workspace_id, &stored, &proposal);
        assert_eq!(
            written.settings.security_level,
            crate::model::SecurityLevel::AllowEdits
        );
        assert_eq!(cell.get(), crate::model::SecurityLevel::AllowEdits);

        state.finish_model_run("run-level", &cancel);
        proposal.settings.security_level = crate::model::SecurityLevel::FullAccess;
        let written = change(&state, &anchor, &workspace_id, &stored, &proposal);
        assert_eq!(
            written.settings.security_level,
            crate::model::SecurityLevel::FullAccess
        );
        assert_eq!(cell.get(), crate::model::SecurityLevel::FullAccess);
    }

    #[test]
    fn deleting_a_conversation_retires_only_its_runtime() {
        let directory = tempfile::tempdir().unwrap();
        let (state, anchor, workspace_id, stored) = seeded(directory.path());
        let old = state.conversation_tasks(&stored.id);
        let other = state.conversation_tasks("other-conversation");
        let (cancel, _) = state.begin_model_run("deleted-run", &stored.id).unwrap();
        let surface = std::sync::Arc::new(crate::state::TaskSurface {
            sink: std::sync::Arc::new(|_| Ok(())),
            approve: std::sync::Arc::new(|_, _, _, _| Ok(false)),
        });
        state.register_task_surface(&stored.id, surface.clone());
        assert!(state.task_surface(&stored.id).is_some());

        delete(&state, &anchor, &workspace_id, &stored.id).unwrap();

        assert!(state.task_surface(&stored.id).is_none());
        state.register_task_surface(&stored.id, surface);
        assert!(state.task_surface(&stored.id).is_none());
        assert!(state.existing_conversation_tasks(&stored.id).is_none());
        assert!(cancel.load(std::sync::atomic::Ordering::Acquire));
        assert!(std::sync::Arc::ptr_eq(
            &other,
            &state
                .existing_conversation_tasks("other-conversation")
                .unwrap()
        ));
        // A late old run cannot recreate the map entry, even when it still owns
        // the previous runtime. Repeating the durable delete is harmless.
        drop(old);
        let _late = state.conversation_tasks(&stored.id);
        assert!(state.existing_conversation_tasks(&stored.id).is_none());
        assert!(state.begin_model_run("late-run", &stored.id).is_err());
        delete(&state, &anchor, &workspace_id, &stored.id).unwrap();
        assert!(!state.wake_pending_conversations().contains(&stored.id));
    }

    #[test]
    fn durable_delete_retires_runtime_even_when_snapshot_is_unavailable() {
        let directory = tempfile::tempdir().unwrap();
        let anchor = directory.path().join("document.v1.json");
        let state = AppState::default();
        let document = default_document();
        let workspace = &document.workspaces[0];
        let conversation = &workspace.conversations[0];
        let store = store(&anchor).unwrap();
        store.put_conversation(&workspace.id, conversation).unwrap();
        let _tasks = state.conversation_tasks(&conversation.id);
        assert!(state.document_store.current_snapshot(&anchor).is_err());
        assert!(delete(&state, &anchor, &workspace.id, &conversation.id).is_err());
        assert!(store.conversation(&conversation.id).unwrap().is_none());
        assert!(state
            .existing_conversation_tasks(&conversation.id)
            .is_none());
    }

    #[test]
    fn document_removal_retires_workspace_tasks_but_not_moved_conversations() {
        let state = AppState::default();
        let previous = default_document();
        let removed_id = previous.workspaces[0].conversations[0].id.clone();
        let removed = state.conversation_tasks(&removed_id);
        let mut next = previous.clone();
        next.workspaces.clear();
        state.retire_removed_conversation_tasks(&previous, &next);
        assert!(state.existing_conversation_tasks(&removed_id).is_none());
        drop(removed);

        let state = AppState::default();
        let moved = state.conversation_tasks(&removed_id);
        let mut next = previous.clone();
        next.workspaces[0].id = "new-workspace".into();
        state.retire_removed_conversation_tasks(&previous, &next);
        assert!(std::sync::Arc::ptr_eq(
            &moved,
            &state.existing_conversation_tasks(&removed_id).unwrap()
        ));
    }

    fn assistant(id: &str, content: &str, round: usize) -> ContextItem {
        ContextItem::Assistant {
            id: id.into(),
            content: content.into(),
            round: Some(round),
            model_turn_id: Some(format!("turn-{round}")),
            interrupted: false,
            sources: Vec::new(),
            created_at: "2026-09-05T00:00:01.000Z".into(),
        }
    }

    fn context_ids(conversation: &Conversation) -> Vec<String> {
        conversation
            .contexts
            .iter()
            .map(|context| context.id().to_owned())
            .collect()
    }

    /// While a run owns the timeline, a changed setting lands and the rows the
    /// run has persisted stay as they are — including a row the window never saw
    /// and a row that is still streaming. An edit to the timeline is not made at
    /// all, its title no more than its rows.
    #[test]
    fn an_edit_during_a_run_never_rewrites_the_timeline_rows() {
        let directory = tempfile::tempdir().unwrap();
        let (state, anchor, workspace_id, stored) = seeded(directory.path());
        let store = store(&anchor).unwrap();
        let (_cancellation, _inbox) = state.begin_model_run("run-1", &stored.id).unwrap();

        // The edits are built from the timeline as the window knew it; the run
        // persists more after that, and one of its rows is still streaming.
        let mut renamed = stored.clone();
        renamed.title = "renamed mid-run".into();
        renamed.settings.allow_roleless_subagents = true;
        let mut extended = renamed.clone();
        extended.title = "named after the message".into();
        extended.contexts.push(assistant("ctx_edit", "appended by the window", 1));
        store
            .upsert_contexts(
                &stored.id,
                &[assistant("ctx_after_snapshot", "done", 1)],
                ContextStatus::Settled,
            )
            .unwrap();
        store
            .upsert_contexts(
                &stored.id,
                &[assistant("ctx_live", "half written", 2)],
                ContextStatus::Streaming,
            )
            .unwrap();

        let edits = [
            ConversationEdit { before: stored.clone().into(), after: renamed.clone().into() },
            ConversationEdit { before: renamed.into(), after: extended.into() },
        ];
        let returned = edit(&state, &anchor, &workspace_id, &stored.id, &edits).unwrap();

        assert_eq!(returned.title, "renamed mid-run");
        assert!(returned.settings.allow_roleless_subagents);
        let mut expected = context_ids(&stored);
        expected.extend(["ctx_after_snapshot".to_owned(), "ctx_live".to_owned()]);
        assert_eq!(context_ids(&returned), expected);
        // A full rewrite would have re-filed the streaming row as settled prose
        // and, with it, the run's claim to replace it in place or mark it
        // interrupted. Its status is what tells the two writes apart.
        assert_eq!(store.reconcile_streaming_in(&stored.id).unwrap(), 1);
        // The snapshot carries the new metadata and no body; the body the
        // window loads carries the same timeline.
        let snapshot = state.document_store.current_snapshot(&anchor).unwrap();
        let mirrored = snapshot
            .workspaces
            .iter()
            .flat_map(|workspace| workspace.conversations.iter())
            .find(|conversation| conversation.id == stored.id)
            .unwrap();
        assert!(mirrored.contexts.is_empty());
        assert_eq!(mirrored.title, "renamed mid-run");
        let loaded = load(&anchor, &stored.id).unwrap().unwrap();
        assert_eq!(context_ids(&loaded), expected);
    }

    /// With no run active, an edit reaches the timeline, whatever the host wrote
    /// to it since the window last looked: that stays, and so does the title it
    /// gave the conversation.
    #[test]
    fn an_idle_edit_changes_the_timeline_and_keeps_what_the_host_wrote_since() {
        let directory = tempfile::tempdir().unwrap();
        let (state, anchor, workspace_id, seen) = seeded(directory.path());
        let store = store(&anchor).unwrap();
        store
            .upsert_contexts(
                &seen.id,
                &[assistant("ctx_host", "host wrote this", 1)],
                ContextStatus::Settled,
            )
            .unwrap();
        let mut named = store.conversation(&seen.id).unwrap().unwrap();
        named.title = "named by the host".into();
        store.put_conversation_metadata(&workspace_id, &named).unwrap();
        let mut extended = seen.clone();
        extended.contexts.push(assistant("ctx_edit", "appended by the window", 1));

        let returned = change(&state, &anchor, &workspace_id, &seen, &extended);

        assert_eq!(returned.title, "named by the host");
        let mut expected = context_ids(&seen);
        expected.extend(["ctx_host".to_owned(), "ctx_edit".to_owned()]);
        assert_eq!(context_ids(&returned), expected);
    }
}
