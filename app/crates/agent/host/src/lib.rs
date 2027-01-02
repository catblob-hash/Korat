#![cfg_attr(test, allow(dead_code))]

mod agent_roles;
mod agents;
mod api;
// The host's side of the model layer (`aisdk-rs`): its frames, its lifecycle, and what its events mean here.
mod aisdk;
mod main_window;
mod app_exit;
#[cfg(not(test))]
pub mod native;
mod approval;
mod attachment_refs;
mod browser;
mod browser_file_preview;
// Like `browser`, this needs a Chromium page (WebView2 or CEF); elsewhere it compiles but is
// never reached.
#[cfg_attr(not(any(windows, target_os = "macos")), allow(dead_code))]
mod browser_profile_data;
mod browser_renderer_mount;
mod browser_webview_lifecycle;
mod browser_window_region;
mod builtin_schemas;
mod cancel;
mod capabilities;
mod capability_edit;
mod catalog;
#[cfg(debug_assertions)]
pub use catalog::tool_words;
/// Reads `.korat` configuration files alike: an optional byte-order mark, keys in written order.
mod config_file;
#[cfg(target_os = "macos")]
mod page_engine;
mod child_environment;
mod chromium_capability;
mod components;
pub mod codex_oauth;
#[cfg(target_os = "macos")]
mod credential_vault;
mod console_text;
mod content_store;
pub mod conversation_edit;
mod conversation_fork;
mod conversation_store;
mod conversation_template;
mod conversations;
mod document_store;
mod dropped_files;
mod environment_prompt;
mod environment_tools;
mod external_open;
mod favicon;
mod file_attachments;
mod file_browser;
mod file_read_state;
mod file_sandbox;
mod fork_requests;
mod git;
mod git_flight;
mod handoff;
mod helper_model;
mod hooks;
mod host_platform;
mod http_util;
mod image_attachments;
mod instance_activation;
mod json_edit;
mod kernel_shadow;
/// The `lsp` tool: nine code-navigation operations, ported from Claude Code.
mod lsp;
/// `lsp.json` plus the built-in language-server presets.
mod lsp_config;
/// Language-server processes and the LSP base protocol.
mod lsp_servers;
mod machine_shells;
mod mcp;
mod mcp_config;
pub mod workflow_tools;
pub mod outside_keys;
pub mod ssh_machine;
mod memory_archive_file;
mod memory_locations;
mod memory_pool;
mod korat_memory;
pub mod model;
pub use browser::page_label as browser_page_label;
mod model_discovery;
mod model_registry;
mod open_with;
mod operation_coordinator;
mod orchestration;
mod path_guard;
mod ask_user;
mod plan_mode;
mod powershell_host;
/// Resolves a `.korat/launch.json` entry into a running dev server.
mod preview;
/// Reads and validates `.korat/launch.json`.
mod preview_launch_config;
/// Dev servers of a workspace on an SSH machine, run there through its agent.
mod preview_remote;
mod preview_servers;
/// The network a page of a remote workspace uses: its machine's, tunnelled over the agent link.
mod preview_tunnel;
#[cfg(unix)]
mod process_groups;
mod project_memory;
mod prompt_profile;
mod push_events;
mod remote_directory;
mod remote_files;
/// Skills, MCP servers and hooks of a workspace on another machine, read and run there.
mod remote_capabilities;
mod remote_git;
mod remote_instructions;
mod remote_link;
mod remote_lsp;
mod remote_memory;
mod remote_powershell;
mod remote_regex;
mod remote_shell;
mod remote_terminal;
mod reveal_path;
mod run_environment;
mod run_stream;
mod search_scope;
mod security;
mod shell_backend;
mod shell_snapshot;
mod shell_task_store;
mod shell_tasks;
mod skills;
/// What an SSH connection asks the user — a password, a passphrase, a new host key — asked in the app.
mod ssh_askpass;
mod state;
mod storage;
mod subagent_ledger;
mod subagent_prompt;
mod subagent_schema;
mod terminal;
mod terminal_lifecycle;
mod token_ledger;
mod token_statistics;
mod async_tools;
mod host_append;
mod native_compaction;
mod opencode_gateway;
mod system_append;
mod system_permissions;
mod tool_append;
mod tool_executor;
mod tool_mentions;
mod tool_output;
mod tool_prompt;
mod tool_surface;
mod ui_text;
mod web_search;
mod wire_history;
mod history;
mod workflow;
mod workflow_store;
mod workspace_dirs;
mod workspace_lookup;
mod workspace_set;

#[cfg(not(test))]
use std::path::{Path, PathBuf};

#[cfg(not(test))]
use std::{collections::HashSet, sync::Arc, time::Duration};

#[cfg(not(test))]
use base64::Engine as _;
#[cfg(not(test))]
use model::{
    ApiKeyStatus, ApiProvider, AppDocument, CapabilityCatalog, ContextItem, Conversation,
    ConversationWorktree, ModelProfile, ModelStreamEvent, RunModelRequest, RunModelResponse,
    SecurityLevel, Shared, ToolCategory, ToolDescriptor, ToolExecutionRequest,
    ToolExecutionResponse, Workspace, WorkspaceKind,
};
#[cfg(not(test))]
use operation_coordinator::WorkspaceKey;
#[cfg(not(test))]
use state::AppState;
#[cfg(not(test))]
use tauri::{ipc::Channel, AppHandle, Manager, State};
#[cfg(not(test))]
use tauri_plugin_dialog::{DialogExt, MessageDialogButtons, MessageDialogKind};
#[cfg(not(test))]
use ui_text::ui_text;
#[cfg(not(test))]
use workspace_lookup::GitTarget;


#[cfg(not(test))]
fn is_memory_tool_name(name: &str) -> bool {
    korat_memory::is_memory_tool(name)
}

/// The document a renderer loads: every conversation without its contexts,
/// and which of them have contexts it has yet to load.
///
/// Bodies are data the shared memory pool manages, on both sides of the IPC:
/// the renderer loads one when it opens the conversation (`load_conversation`,
/// read through the host's pool) and may unload it again under its own cap. A
/// conversation named in `unloaded_conversation_ids` is not empty, however it
/// looks — the sidebar hides empty ones.
#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct LoadedDocument {
    #[serde(flatten)]
    document: std::sync::Arc<crate::model::AppDocument>,
    unloaded_conversation_ids: Vec<String>,
}

#[cfg(not(test))]
#[tauri::command]
fn load_document(app: AppHandle, state: State<'_, AppState>) -> Result<LoadedDocument, String> {
    let _guard = state
        .storage_lock
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let path = document_path(&app)?;
    let mut document = (*state.document_store.read(&path)?).clone();
    // Conversation lists, metadata and queues come from the store, not the
    // snapshot: a run writes its rows, and drops the queued messages it took,
    // straight to the store without committing a snapshot.
    let mut unloaded_conversation_ids =
        storage::refresh_conversation_shells(&path, &mut document)
            .into_iter()
            .collect::<Vec<_>>();
    unloaded_conversation_ids.sort();
    let document = std::sync::Arc::new(document);
    let app_data = path
        .parent()
        .ok_or_else(|| "The data document has no parent app data directory".to_owned())?;
    // A load is also how a live renderer refetches the authority, so a draft's
    // shell may still be sitting in its scratch directory.
    if let Err(error) = workspace_dirs::reconcile_temporary_workspaces(
        app_data,
        &document,
        &state.terminals.draft_bindings(),
    ) {
        eprintln!("Could not synchronize temporary workspaces while loading the document; retrying on the next save or load: {error}");
    }
    Ok(LoadedDocument {
        document,
        unloaded_conversation_ids,
    })
}

/// Copies a conversation's history through `throughContextId` into a branch, every id renewed
/// ([`conversation_fork`]). The caller persists the returned contexts as part of an ordinary
/// conversation update.
#[cfg(not(test))]
#[tauri::command]
fn fork_conversation_contexts(
    app: AppHandle,
    state: State<'_, AppState>,
    workspace_id: String,
    source_conversation_id: String,
    target_conversation_id: String,
    through_context_id: String,
) -> Result<Vec<crate::model::ContextItem>, String> {
    let _guard = state
        .storage_lock
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let path = document_path(&app)?;
    let document = state.document_store.read(&path)?;
    let workspace = document
        .workspaces
        .iter()
        .find(|candidate| candidate.id == workspace_id)
        .ok_or_else(|| format!("Workspace {workspace_id} does not exist"))?;
    // The renderer flushes the newly created branch before calling us, because
    // we copy from the committed document. So an existing-but-empty target is
    // the expected state, not a duplicate-creation attempt. Whether it is empty
    // is the store's to say: the snapshot carries no bodies.
    let target = if workspace
        .conversations
        .iter()
        .any(|candidate| candidate.id == target_conversation_id)
    {
        conversations::load(&path, &target_conversation_id)?
    } else {
        None
    };
    conversation_fork::validate_fork_target(target.as_deref(), &target_conversation_id)?;
    if !workspace
        .conversations
        .iter()
        .any(|candidate| candidate.id == source_conversation_id)
    {
        return Err(format!("The source conversation {source_conversation_id} does not exist"));
    }
    // Use the same authoritative source as model runs.
    let source = authoritative_body(
        conversations::load(&path, &source_conversation_id),
        &source_conversation_id,
    )?;

    let forked = conversation_fork::fork_contexts(
        &source.contexts,
        &through_context_id,
        conversation_fork::fork_id,
    )?;
    // A continuation's notes are read from its own notebook, which the copied
    // index points at; the branch gets a copy of it.
    if let Some(app_data) = path.parent() {
        if let (Some(source), Some(target)) = (
            handoff::Notebook::for_conversation(app_data, &source_conversation_id),
            handoff::Notebook::for_conversation(app_data, &target_conversation_id),
        ) {
            source.copy_into(&target)?;
        }
    }
    Ok(forked)
}

/// Lists saved conversation templates without their bodies.
#[cfg(not(test))]
#[tauri::command]
fn list_conversation_templates(
    app: AppHandle,
) -> Result<Vec<crate::conversation_store::ConversationTemplateSummary>, String> {
    let path = document_path(&app)?;
    conversations::store(&path)?.templates()
}

/// Instantiates a template for a conversation, every id renewed, returning contexts the caller
/// persists through an ordinary conversation update.
#[cfg(not(test))]
#[tauri::command]
fn apply_conversation_template(
    app: AppHandle,
    state: State<'_, AppState>,
    template_id: String,
) -> Result<Vec<crate::model::ContextItem>, String> {
    let _guard = state
        .storage_lock
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let path = document_path(&app)?;
    conversation_template::instantiate(&conversations::store(&path)?.template_contexts(&template_id)?)
}

/// Reads a template's body for display, exactly as it was stored.
///
/// The ids that come back are the stored ones; [`apply_conversation_template`] renews them.
///
/// An unknown id is an empty body rather than an error, matching every other
/// reader of a template id: a dangling id everywhere means "no template".
#[cfg(not(test))]
#[tauri::command]
fn preview_conversation_template(
    app: AppHandle,
    template_id: String,
) -> Result<Vec<crate::model::ContextItem>, String> {
    let path = document_path(&app)?;
    conversations::store(&path)?.template_contexts(&template_id)
}

/// Writes a renderer-edited body onto a template, creating it if that id has no
/// row yet.
///
/// A preset binds at most one template, by id, and that id is the renderer's to
/// choose, so the first write onto a freshly bound id is an ordinary edit rather
/// than an error. An unknown id reads as an empty body everywhere, which is the
/// whole of the evidence there is no row.
///
/// `name` is what a template listed by itself is called: the conversation
/// settings' template page lists the named ones. A body a preset or a role opens
/// with is written without one, and stays out of that list.
#[cfg(not(test))]
#[tauri::command]
fn update_conversation_template(
    app: AppHandle,
    state: State<'_, AppState>,
    template_id: String,
    contexts: Vec<crate::model::ContextItem>,
    name: Option<String>,
) -> Result<crate::conversation_store::ConversationTemplateSummary, String> {
    let name = template_name(name)?;
    let _guard = state
        .storage_lock
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let path = document_path(&app)?;
    let store = conversations::store(&path)?;
    // An unknown id reads as an empty body, and that empty read is what tells a
    // row that has never been written from one that merely lost its body.
    let stored = store.template_contexts(&template_id)?;
    if contexts.is_empty() {
        return Err(ui_text::pick("对话模板至少要保留一条消息", "A conversation template must keep at least one message").into());
    }
    crate::storage::validate_template_contexts(&contexts)?;
    match name {
        // `put_template` is the only writer of a name, and the only one that can
        // create a row. It keeps the place and creation time of one that exists.
        Some(name) => store.put_template(&template_id, &name, &contexts),
        None if stored.is_empty() => store.put_template(&template_id, "", &contexts),
        None => store.put_template_contexts(&template_id, &contexts),
    }
}

/// A template's name as it is stored. None given is a body that belongs to a
/// preset or a role; a blank one is a mistake, since it would hide the template
/// from the only page that lists it.
#[cfg(not(test))]
fn template_name(name: Option<String>) -> Result<Option<String>, String> {
    match name.map(|name| name.trim().to_owned()) {
        Some(name) if name.is_empty() => Err(ui_text::pick("对话模板的名称不能为空", "A conversation template's name cannot be empty").into()),
        name => Ok(name),
    }
}

/// Saves a conversation's history as a new template, under the id the renderer
/// minted: for the preset it is about to bind it to, or, with a `name`, for a
/// template of its own (see [`update_conversation_template`]).
///
/// The body is read from the host's own committed conversation; the renderer
/// only names what to copy.
///
/// The id must be unwritten: capture creates a template, it never overwrites
/// one, so a mistaken id cannot replace a body some other owner opens with.
#[cfg(not(test))]
#[tauri::command]
fn capture_conversation_template(
    app: AppHandle,
    state: State<'_, AppState>,
    workspace_id: String,
    conversation_id: String,
    template_id: String,
    name: Option<String>,
) -> Result<crate::conversation_store::ConversationTemplateSummary, String> {
    let name = template_name(name)?;
    let _guard = state
        .storage_lock
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if template_id.trim().is_empty() {
        return Err("The conversation template's ID cannot be empty".into());
    }
    let path = document_path(&app)?;
    let document = state.document_store.read(&path)?;
    let workspace = document
        .workspaces
        .iter()
        .find(|candidate| candidate.id == workspace_id)
        .ok_or_else(|| format!("Workspace {workspace_id} does not exist"))?;
    if !workspace
        .conversations
        .iter()
        .any(|candidate| candidate.id == conversation_id)
    {
        return Err(format!("Conversation {conversation_id} does not exist"));
    }
    let source = authoritative_body(
        conversations::load(&path, &conversation_id),
        &conversation_id,
    )?;
    let contexts = conversation_template::capture(&source.contexts)?;
    crate::storage::validate_template_contexts(&contexts)?;
    let store = conversations::store(&path)?;
    if !store.template_contexts(&template_id)?.is_empty() {
        return Err(format!("Conversation template {template_id} already exists"));
    }
    store.put_template(&template_id, name.as_deref().unwrap_or(""), &contexts)
}

/// Deletes a template. Citing ids are left to dangle, which everywhere resolves
/// as "no template" rather than as an error.
#[cfg(not(test))]
#[tauri::command]
fn delete_conversation_template(
    app: AppHandle,
    state: State<'_, AppState>,
    template_id: String,
) -> Result<(), String> {
    let _guard = state
        .storage_lock
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let path = document_path(&app)?;
    conversations::store(&path)?.delete_template(&template_id)
}

/// Creates a conversation. The host is the sole writer of conversation bodies,
/// so creation is an explicit command rather than a whole-document save.
#[cfg(not(test))]
#[tauri::command]
fn create_conversation(
    app: AppHandle,
    state: State<'_, AppState>,
    workspace_id: String,
    conversation: Conversation,
) -> Result<Shared<Conversation>, String> {
    let _guard = state
        .storage_lock
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let path = document_path(&app)?;
    conversations::create(&state, &path, &workspace_id, &conversation)
}

#[cfg(not(test))]
#[tauri::command]
fn delete_conversation(
    app: AppHandle,
    state: State<'_, AppState>,
    workspace_id: String,
    conversation_id: String,
) -> Result<(), String> {
    let _guard = state
        .storage_lock
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let path = document_path(&app)?;
    conversations::delete(&state, &path, &workspace_id, &conversation_id)?;
    // A fork card whose source is gone can no longer be performed.
    fork_requests::retract_requests_for_conversation(&state, &conversation_id);
    Ok(())
}

/// Makes the window's edits to a conversation and answers with it as stored.
#[cfg(not(test))]
fn edit_conversation(
    app: &AppHandle,
    workspace_id: &str,
    conversation_id: &str,
    edits: &[conversation_edit::ConversationEdit],
) -> Result<Shared<Conversation>, String> {
    let state = app.state::<AppState>();
    let _guard = state
        .storage_lock
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let path = document_path(app)?;
    conversations::edit(&state, &path, workspace_id, conversation_id, edits)
}

#[cfg(not(test))]
#[tauri::command]
fn reorder_conversations(
    app: AppHandle,
    state: State<'_, AppState>,
    workspace_id: String,
    conversation_ids: Vec<String>,
) -> Result<(), String> {
    let _guard = state
        .storage_lock
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let path = document_path(&app)?;
    conversations::reorder(&state, &path, &workspace_id, &conversation_ids)
}

/// The conversation as the store holds it, body included.
#[cfg(not(test))]
#[tauri::command]
fn load_conversation(
    app: AppHandle,
    state: State<'_, AppState>,
    conversation_id: String,
) -> Result<Option<Shared<Conversation>>, String> {
    let _guard = state
        .storage_lock
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let path = document_path(&app)?;
    conversations::load(&path, &conversation_id)
}

/// Loads the plan document the plan panel renders. `None` means the
/// conversation has never had one written.
#[cfg(not(test))]
#[tauri::command]
fn load_conversation_plan(
    app: AppHandle,
    state: State<'_, AppState>,
    conversation_id: String,
) -> Result<Option<model::ConversationPlan>, String> {
    let _guard = state
        .storage_lock
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let path = document_path(&app)?;
    conversations::store(&path)?.conversation_plan(&conversation_id)
}

/// Lists one owner's history entries, oldest first and without bodies: every request put on the
/// wire, every response, hook decision, tool call and result, and — for the conversation's own
/// trunk — every change to its timeline.
///
/// `owners` picks whose: absent is the conversation's own trunk, and a list of child-agent
/// addresses is those agents'.
#[cfg(not(test))]
#[tauri::command]
fn list_history_entries(
    app: AppHandle,
    state: State<'_, AppState>,
    conversation_id: String,
    owners: Option<Vec<String>>,
) -> Result<Vec<conversation_store::HistoryEntry>, String> {
    let _guard = state
        .storage_lock
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let path = document_path(&app)?;
    conversations::store(&path)?.history_entries(&conversation_id, owners.as_deref())
}

/// Loads one history entry with its body: a request's envelope and every part it carried in wire
/// order, a trunk change's steps with each row before and after, any other entry's own body.
#[cfg(not(test))]
#[tauri::command]
fn load_history_entry(
    app: AppHandle,
    state: State<'_, AppState>,
    conversation_id: String,
    seq: i64,
) -> Result<Option<conversation_store::HistoryEntryDetail>, String> {
    let _guard = state
        .storage_lock
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let path = document_path(&app)?;
    conversations::store(&path)?.history_entry(&conversation_id, seq)
}

/// Returns built-in gateway usage statistics. Activity is aggregated from the
/// conversation database and token usage from the ledger, both in UTC-hour bins.
///
/// Runs in `spawn_blocking` because historical SQLite scans must not block the
/// synchronous invoke handler.
#[cfg(not(test))]
#[tauri::command]
async fn token_usage_statistics(
    app: AppHandle,
) -> Result<crate::token_statistics::UsageStatistics, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let path = document_path(&app)?;
        Ok(crate::token_statistics::collect(&path))
    })
    .await
    .map_err(|error| format!("The background task that reads usage statistics failed: {error}"))?
}

/// Backfills historical usage. Events carry derived idempotency keys; the host
/// drops events beyond the cutoff and `token_ledger` enforces the entry limit.
#[cfg(not(test))]
#[tauri::command]
async fn backfill_token_usage(
    app: AppHandle,
    events: Vec<crate::token_ledger::UsageEvent>,
) -> Result<usize, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let path = document_path(&app)?;
        crate::token_statistics::backfill(&path, &events)
    })
    .await
    .map_err(|error| format!("The background task that fills in past usage failed: {error}"))?
}

#[cfg(not(test))]
#[tauri::command]
async fn save_document(
    app: AppHandle,
    state: State<'_, AppState>,
    document: AppDocument,
    durable: Option<bool>,
) -> Result<(), String> {
    let state = state.inner().clone();
    tauri::async_runtime::spawn_blocking(move || {
        save_document_blocking(app, state, document, durable.unwrap_or(false))
    })
    .await
    .map_err(|error| format!("The background task that saves the document failed: {error}"))?
}

/// Durability barrier: resolves after every commit so far is on disk. The
/// desktop flow relies on the exit hook; tests and the browser-dev harness use
/// this to assert on-disk state deterministically.
#[cfg(not(test))]
#[tauri::command]
async fn flush_document_saves(state: State<'_, AppState>) -> Result<(), String> {
    let store = state.document_store.clone();
    tauri::async_runtime::spawn_blocking(move || store.flush(std::time::Duration::from_secs(30)))
        .await
        .map_err(|error| format!("The background task that waits for the document to be written failed: {error}"))?
}

/// The renderer's single long-lived push-event subscription (see
/// `push_events`): called once per renderer document load, latest wins.
#[cfg(not(test))]
#[tauri::command]
fn subscribe_app_events(
    state: State<'_, AppState>,
    on_event: Channel<push_events::AppPushEvent>,
) -> Result<(), String> {
    state.push_events.subscribe(on_event);
    Ok(())
}

/// Bridges document-store background write transitions onto the push-event
/// hub so a failing disk reaches the renderer immediately instead of on its
/// next save. Installed once per process by both runtime setups.
#[cfg(not(test))]
fn install_background_write_failure_reporting(state: &AppState) {
    let hub = state.push_events.clone();
    state
        .document_store
        .set_write_failure_observer(Box::new(move |failure| {
            hub.publish(match failure {
                Some(message) => push_events::AppPushEvent::DocumentWriteFailure { message },
                None => push_events::AppPushEvent::DocumentWriteRecovered,
            });
        }));
    // A shell command starts because the model ran a tool, never because the
    // renderer asked for one, so the same hub is the only way its row can reach
    // the task sidebar while it is still running.
    state.shell_tasks.attach_events(state.push_events.clone());
    // Same argument for a dev server, plus one the shell rows do not have: a
    // server also *ends* without the renderer asking — `preview_stop`, a crash,
    // a supervisor noticing the process is gone — and the preview page showing
    // it has to come down with it.
    let preview_hub = state.push_events.clone();
    state
        .preview_servers
        .set_change_listener(std::sync::Arc::new(move |stopped: &[String]| {
            preview_hub.publish(push_events::AppPushEvent::PreviewServersChanged {
                stopped: stopped.to_vec(),
            });
        }));
}

#[cfg(not(test))]
fn save_document_blocking(
    app: AppHandle,
    state: AppState,
    document: AppDocument,
    durable: bool,
) -> Result<(), String> {
    let _guard = state
        .storage_lock
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let path = document_path(&app)?;
    let previous = state.document_store.read(&path)?;
    // A save never carries bodies (the renderer sends none and the host keeps
    // its own), so what the bodies reference is the same on both sides of it.
    let (_, body_refs) = state.document_store.snapshot_with_refs(&path)?;
    let app_data = path
        .parent()
        .ok_or_else(|| "The data document has no parent app data directory".to_owned())?;
    let retained = document
        .assets
        .api_providers
        .iter()
        .map(|provider| provider.id.trim())
        .collect::<HashSet<_>>();
    // Credential bindings are hashed and cannot be enumerated after a provider
    // row disappears, so retain IDs of deleted providers.
    let removed = previous
        .assets
        .api_providers
        .iter()
        .filter(|provider| !retained.contains(provider.id.trim()))
        .map(|provider| provider.id.trim().to_owned())
        .collect::<Vec<_>>();
    // Renderer payloads contain no conversation bodies. Determine lost workspace
    // bindings from `previous`; comparing payload conversations would mark every
    // save as invalid and make the exclusive fence permanently true.
    let workspace_lifecycle_requires_exclusive =
        terminal_lifecycle::requires_exclusive_workspace_lifecycle_fence(&previous, &document);
    let invalidated_terminal_conversations =
        terminal_lifecycle::workspace_rebound_conversations(&previous, &document);
    // This non-blocking reservation is taken while document authority is
    // locked, so workspace-bound operations cannot cross a transition that
    // invalidates an existing owner. Purely adding a conversation to an
    // unchanged workspace, or adding a new workspace, has no existing owner to
    // invalidate and deliberately stays concurrent with unrelated runs.
    let _workspace_lifecycle_operation = workspace_lifecycle_requires_exclusive
        .then(|| state.begin_mutation())
        .transpose()
        .map_err(|_| {
            ui_text::pick("仍有模型、工具、终端命令或 Agent 管理操作正在进行；工作区变更已取消，请稍后重试", "A model, tool, terminal command or agent operation is still in progress. The workspace change was cancelled; try again later")
                .to_owned()
        })?;

    // The returned canonical document is what gets committed below, so the
    // persisted bytes always match what was validated here.
    let canonical = storage::prepare_save_transition(&previous, &document, &state)?;
    // Every save takes the named-agent write fence (even when the renderer
    // believes definitions are unchanged), so no concurrent named-agent
    // hook/tool/provider read can cross the document publication boundary.
    let definition_authority = match state.definition_authority_lock.write() {
        Ok(authority) => authority,
        Err(_) => return Err("The lock over named agent definitions is damaged; the document was not saved".to_owned()),
    };
    // Which roles a preset or conversation offers is a selection anywhere in
    // the document, so "did any role selection change" is asked of all of it.
    let definitions_changed = crate::storage::agent_ids_differ(&previous, &canonical);
    // The canonical document was fully validated above; commit swaps the in-memory
    // authority synchronously and persists (serialize + fsync) on the background
    // writer so the renderer's save await no longer pays the disk pipeline. An
    // error here means an EARLIER background write failed — this commit is
    // applied and queued regardless, and the error is surfaced at the end so
    // the renderer retries persistence.
    let deferred_write_error = match state.document_store.commit(&path, canonical.clone()) {
        Ok(()) => None,
        Err(error) => {
            // `commit` may report an older deferred writer failure after
            // installing this snapshot, but lease/path failures happen before
            // that swap. Confirm which case occurred before treating this
            // snapshot as the published one.
            let committed = state.document_store.read(&path).map_err(|read_error| {
                format!("The document commit failed and the in-memory snapshot could not be confirmed: {error}; {read_error}")
            })?;
            if committed.as_ref() != &canonical {
                return Err(format!("The document commit failed and the new snapshot did not become the in-memory authority: {error}"));
            }
            Some(error)
        }
    };
    let durability_error = if definitions_changed || durable {
        // Definition identity is always security authority. Selected workflow
        // transitions (such as queued-message promotion) also request this
        // barrier so no model run starts from a snapshot that exists only in
        // process memory. A successful flush supersedes an older deferred
        // writer error because this exact canonical snapshot is already the
        // in-memory authority and every commit through it is now on disk.
        state
            .document_store
            .flush(std::time::Duration::from_secs(30))
            .err()
            .map(|error| {
                if definitions_changed {
                    format!(
                        "The named agent definitions became the in-memory authority but could not be written safely to disk; this save is refused and retried in the background: {error}"
                    )
                } else {
                    format!(
                        "The document became the in-memory authority but its durable save did not finish; this workflow does not continue: {error}"
                    )
                }
            })
    } else {
        None
    };
    drop(definition_authority);
    // The committed snapshot is now authoritative in memory, but its disk
    // write is intentionally asynchronous. Move removed attachment references
    // only into the reversible quarantine: an older on-disk snapshot or an
    // already-running model/tool request can still restore the bytes by ID.
    // Template bodies live outside the document and are pinned explicitly; a
    // reclaim that cannot read them is skipped rather than run half-informed.
    match conversations::template_image_ids(&path) {
        Err(error) => {
            eprintln!("The document was saved, but the images templates refer to could not be read; no image attachments are reclaimed this time: {error}");
        }
        Ok(pinned) => {
            let mut referenced = body_refs.image_ids(&canonical);
            referenced.extend(pinned);
            if let Err(error) = image_attachments::ImageAttachmentStore::new(app_data)
                .reconcile_referenced(&body_refs.image_ids(&previous), &referenced)
            {
                eprintln!("The document was saved, but quarantined image attachments are reclaimed on the next save or start: {error}");
            }
        }
    }
    match conversations::template_file_ids(&path) {
        Err(error) => {
            eprintln!("The document was saved, but the files templates refer to could not be read; no file attachments are reclaimed this time: {error}");
        }
        Ok(pinned) => {
            let mut referenced = body_refs.file_ids(&canonical);
            referenced.extend(pinned);
            if let Err(error) = file_attachments::FileAttachmentStore::new(app_data)
                .reconcile_referenced(&body_refs.file_ids(&previous), &referenced)
            {
                eprintln!("The document was saved, but quarantined file attachments are reclaimed on the next save or start: {error}");
            }
        }
    }
    state.retire_removed_conversation_tasks(&previous, &canonical);
    // Workflow records belong to their conversation; delete their directories
    // with removed conversations. Startup cleanup handles failed deletions.
    workflow_store::remove_removed_conversation_runs(app_data, &previous, &canonical);

    // Terminal shells retain the cwd and workspace coordinator key captured when they were
    // launched. Invalidate only owners whose persisted workspace binding changed or disappeared;
    // otherwise a moved conversation could continue writing in its former workspace after this
    // lifecycle fence is released.
    state.terminals.close_conversations(
        invalidated_terminal_conversations
            .iter()
            .map(String::as_str),
    );
    state.mcp_sessions.evict_conversations(
        invalidated_terminal_conversations
            .iter()
            .map(String::as_str),
    );
    // A draft's shells — the renderer's new task, opened under the id it will materialize as —
    // belong to no conversation here yet. They leave with their project when it is removed or
    // moved, and are otherwise kept until the conversation they are waiting to become arrives.
    let conversation_ids = canonical
        .workspaces
        .iter()
        .flat_map(|workspace| workspace.conversations.iter())
        .map(|conversation| conversation.id.as_str())
        .collect::<HashSet<_>>();
    let rebound_projects = terminal_lifecycle::rebound_workspaces(&previous, &canonical);
    let draft_terminals = state.terminals.settle_drafts(
        |owner| conversation_ids.contains(owner),
        |workspace_id| {
            rebound_projects.contains(workspace_id)
                || !canonical
                    .workspaces
                    .iter()
                    .any(|workspace| workspace.id == workspace_id)
        },
    );
    // Defense in depth for malformed legacy documents: no process-local terminal may outlive its
    // owning conversation even if a future binding projection fails to classify that removal.
    state.terminals.close_missing(
        conversation_ids
            .iter()
            .copied()
            .chain(draft_terminals.keys().map(String::as_str)),
    );
    // Finished shell commands are retained so the task sidebar can answer "did that build pass".
    // A conversation that no longer exists is the one thing that makes that question meaningless.
    state.shell_tasks.try_forget_missing(
        canonical
            .workspaces
            .iter()
            .flat_map(|workspace| workspace.conversations.iter())
            .map(|conversation| conversation.id.as_str()),
    )?;
    // The same event retires the shell session — its snapshot file and its
    // remembered directory — for a conversation that no longer exists.
    state.forget_shell_sessions(
        canonical
            .workspaces
            .iter()
            .flat_map(|workspace| workspace.conversations.iter())
            .map(|conversation| conversation.id.as_str()),
    );
    // And what its model had read: the file write guards' record is as
    // process-local as the shell session and goes with the conversation.
    state.file_read_state.retain_conversations(
        &canonical
            .workspaces
            .iter()
            .flat_map(|workspace| workspace.conversations.iter())
            .map(|conversation| conversation.id.clone())
            .collect(),
    );

    let temporary_workspace_result =
        workspace_dirs::reconcile_temporary_workspaces(app_data, &canonical, &draft_terminals);
    for provider_id in removed {
        if let Err(error) = api::delete_api_key(&provider_id) {
            eprintln!("The provider was deleted, but its API key could not be cleared ({provider_id}): {error}");
        }
        // A Codex row also owns an encrypted token file; the master key above is
        // gone, so the file is garbage either way, but do not leave it behind.
        if let Err(error) = codex_oauth::host().remove(&provider_id) {
            eprintln!("The provider was deleted, but its Codex sign-in could not be cleared ({provider_id}): {error}");
        }
    }
    // Do not remove search-provider keys on save: disabling a catalog entry does
    // not change its credential identity. Remove keys only explicitly or on reset.
    if durable {
        if let Err(error) = temporary_workspace_result {
            eprintln!("The document was saved durably, but temporary workspaces could not be synchronized; retrying on the next load or save: {error}");
        }
    } else {
        temporary_workspace_result.map_err(|error| {
            format!("The document was saved, but temporary workspaces could not be synchronized; retrying on the next load or save: {error}")
        })?;
    }
    if (definitions_changed || durable) && durability_error.is_none() {
        if let Some(error) = deferred_write_error {
            eprintln!("A durable save recovered from the earlier background write error: {error}");
        }
        return Ok(());
    }
    match (durability_error, deferred_write_error) {
        (Some(definition_error), Some(deferred_error)) => {
            Err(format!("{definition_error}；{deferred_error}"))
        }
        (Some(error), None) | (None, Some(error)) => Err(error),
        (None, None) => Ok(()),
    }
}
#[cfg(not(test))]
#[tauri::command]
fn reset_document(app: AppHandle, state: State<'_, AppState>) -> Result<AppDocument, String> {
    // Acquire the operation fence before storage_lock. Every competing operation uses a
    // non-blocking gate, so reset can then retain exclusivity through process termination,
    // runtime cleanup, document commit and directory reconciliation without a TOCTOU window.
    let _operation = state
        .begin_mutation()
        .map_err(|_| ui_text::pick("仍有模型、工具、终端命令或 Agent 管理操作正在进行；重置已取消", "A model, tool, terminal command or agent operation is still in progress. The reset was cancelled"))?;
    let _guard = state
        .storage_lock
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let path = document_path(&app)?;
    // Only its providers are read, so the bodies are not kept.
    let previous = storage::read_document_scanned(&path)
        .ok()
        .map(|loaded| loaded.document);
    let app_data = path
        .parent()
        .ok_or_else(|| "The data document has no parent app data directory".to_owned())?;
    state.terminals.close_all();
    // Reset replaces every workspace record, so the worktrees these servers are
    // keyed under are about to stop existing as far as the document is concerned.
    state.preview_servers.stop_all();
    // Language servers are keyed by the roots they index, and reset is about to
    // replace those roots too. Their diagnostics ledger goes with them: it names
    // conversations that will not exist after this.
    state.lsp_servers.stop_all();
    state.mcp_sessions.clear();
    // Reset must remove only bodies known to the loaded baseline and wait for old
    // writers to drain; otherwise old writes can restore data after the seed.
    state
        .document_store
        .flush(std::time::Duration::from_secs(30))?;
    storage::purge_conversation_bodies(&path)?;
    let mut document = catalog::default_document();
    // The default document has none of this machine's parts yet.
    storage::install_builtin_preset(&path, &mut document)?;
    let started = agent_roles::scan_generation(&state.agent_roles);
    let discovered = capabilities::discover_document(&document);
    document.capabilities = discovered.catalog;
    // Reset is the recovery path: commit through the store so the in-memory
    // authority is replaced too, and block until the default document is
    // durably on disk before reporting success.
    let _definition_authority = state
        .definition_authority_lock
        .write()
        .map_err(|_| "The lock over named agent definitions is damaged; the reset was not committed".to_owned())?;
    // The role files the scan read, published under the fence just taken —
    // unless a role was saved or deleted while it ran.
    state
        .agent_roles
        .write()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .replace_levels_since(started, &discovered.role_levels, discovered.agent_roles);
    state.document_store.commit(&path, document.clone())?;
    state
        .document_store
        .flush(std::time::Duration::from_secs(30))?;
    state.clear_grants();
        let image_attachment_result =
        image_attachments::ImageAttachmentStore::new(app_data).purge_all();
    let file_attachment_result = file_attachments::FileAttachmentStore::new(app_data).purge_all();
    // `close_all` above took every draft's shells too.
    let temporary_workspace_result = workspace_dirs::reconcile_temporary_workspaces(
        app_data,
        &document,
        &std::collections::HashMap::new(),
    );
    if let Some(previous) = previous {
        let retained = document
            .assets
            .api_providers
            .iter()
            .map(|provider| provider.id.as_str())
            .collect::<HashSet<_>>();
        for provider in previous
            .assets
            .api_providers
            .iter()
            .filter(|provider| !retained.contains(provider.id.as_str()))
        {
            if let Err(error) = api::delete_api_key(&provider.id) {
                eprintln!("Could not clear an API key after the document was reset ({}): {error}", provider.id);
            }
            if let Err(error) = codex_oauth::host().remove(&provider.id) {
                eprintln!(
                    "Could not clear a Codex sign-in after the document was reset ({}): {error}",
                    provider.id
                );
            }
        }
        // Reset every credential slot for every catalog search provider; keys are
        // not stored in the document.
        for kind in crate::model::SearchProviderKind::CATALOG.iter().copied() {
            for slot in web_search::CredentialSlot::ALL.iter().copied() {
                // Only SearXNG has a Basic Auth slot; rejection for other
                // providers is expected.
                if slot == web_search::CredentialSlot::BasicAuthPassword
                    && kind != crate::model::SearchProviderKind::Searxng
                {
                    continue;
                }
                if let Err(error) = web_search::delete_provider_api_key(kind.slug(), slot.slug()) {
                    eprintln!(
                        "Could not clear a search provider's credentials after the document was reset ({}/{}): {error}",
                        kind.slug(),
                        slot.slug()
                    );
                }
            }
        }
    }
    temporary_workspace_result
        .map_err(|error| format!("The document was reset, but temporary workspaces could not be cleaned up; retrying on the next load: {error}"))?;
    image_attachment_result.map_err(|error| format!("The document was reset, but image attachments could not be cleaned up: {error}"))?;
    file_attachment_result.map_err(|error| format!("The document was reset, but file attachments could not be cleaned up: {error}"))?;
    Ok(document)
}

#[cfg(not(test))]
#[tauri::command]
async fn discover_capabilities(
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<CapabilityCatalog, String> {
    let (document, _) = capability_document(&app, &state)?;
    let state = state.inner().clone();
    // A workspace on another machine is read there, which waits on it: never
    // under the storage lock, and never on the thread that draws the window.
    // The scan runs when Korat opens and whenever the catalog is refreshed,
    // which is nobody connecting to a machine: one that needs a password is
    // left unread rather than asking for it.
    blocking_capability_task(move || {
        let _asking = ssh_askpass::unattended();
        let started = agent_roles::scan_generation(&state.agent_roles);
        let discovered = capabilities::discover_document(&document);
        // The role files it read are what spawns resolve against from now on,
        // published under the named-agent fence; a level it could not read
        // keeps the roles it had, and a save or delete since it started wins.
        agent_roles::publish_scan(
            &state.definition_authority_lock,
            &state.agent_roles,
            started,
            &discovered.role_levels,
            discovered.agent_roles,
        );
        Ok(discovered.catalog)
    })
    .await
}

/// Writes a subagent role file and returns its id: over the file of the role
/// `target.id` names, as a fresh scan finds it, or as a new file in the level
/// `target.workspace_key` names (`None`: `~/.korat/agent/agents`). The scan, and
/// anything else that waits on another machine, happens before the
/// named-agent write fence is taken; under it the
/// file is written and the registry spawns resolve against takes the role at
/// once, so no child validates against a half-published role
/// (`agent_roles::save_role_fenced`). The caller rescans the catalog.
#[cfg(not(test))]
#[tauri::command]
async fn save_agent_role(
    app: AppHandle,
    state: State<'_, AppState>,
    target: agent_roles::SaveAgentRoleTarget,
    role: agent_roles::AgentRoleFile,
) -> Result<String, String> {
    let (document, _) = capability_document(&app, &state)?;
    let state = state.inner().clone();
    blocking_capability_task(move || {
        // A machine that needs a password is not logged in to for this: the
        // save fails with the reason instead of waiting on a prompt.
        let _asking = ssh_askpass::unattended();
        agent_roles::save_role_fenced(
            &capabilities::all_levels(&document),
            &target,
            role,
            &state.definition_authority_lock,
            &state.agent_roles,
        )
    })
    .await
}

/// Deletes a subagent role file, found by a fresh scan, and takes it out of
/// the registry spawns resolve against under the named-agent write fence: a
/// child bound to it is refused at its next fence. The scan happens before
/// the fence is taken (`agent_roles::delete_role_fenced`). The caller rescans
/// the catalog.
#[cfg(not(test))]
#[tauri::command]
async fn delete_agent_role(
    app: AppHandle,
    state: State<'_, AppState>,
    role_id: String,
) -> Result<(), String> {
    let (document, _) = capability_document(&app, &state)?;
    let state = state.inner().clone();
    blocking_capability_task(move || {
        let _asking = ssh_askpass::unattended();
        agent_roles::delete_role_fenced(
            &capabilities::all_levels(&document),
            &role_id,
            &state.definition_authority_lock,
            &state.agent_roles,
        )
    })
    .await
}

/// What the settings page's memory windows ask for: the documents of the global
/// folder, or of a workspace's own, read and written where they are each time.
/// The document says only how to reach the machine a workspace is on.
#[cfg(not(test))]
async fn on_user_memory<T: Send + 'static>(
    app: AppHandle,
    state: State<'_, AppState>,
    workspace: Option<model::AttachedWorkspace>,
    work: impl FnOnce(&korat_memory::MemoryRoot) -> Result<T, String> + Send + 'static,
) -> Result<T, String> {
    let (document, _) = capability_document(&app, &state)?;
    blocking_capability_task(move || {
        let _asking = ssh_askpass::unattended();
        work(&korat_memory::root_of_level(&capabilities::level_at(&document, workspace.as_ref())?)?)
    })
    .await
}

#[cfg(not(test))]
#[tauri::command]
async fn list_memories(app: AppHandle, state: State<'_, AppState>, workspace: Option<model::AttachedWorkspace>) -> Result<korat_memory::MemoryListing, String> {
    on_user_memory(app, state, workspace, korat_memory::list_for_user).await
}

#[cfg(not(test))]
#[tauri::command]
async fn open_memory(app: AppHandle, state: State<'_, AppState>, workspace: Option<model::AttachedWorkspace>, name: String) -> Result<korat_memory::OpenedMemory, String> {
    on_user_memory(app, state, workspace, move |root| korat_memory::open_for_user(root, &name)).await
}

#[cfg(not(test))]
#[tauri::command]
async fn add_memory(app: AppHandle, state: State<'_, AppState>, workspace: Option<model::AttachedWorkspace>, name: String, description: String, content: String) -> Result<korat_memory::OpenedMemory, String> {
    on_user_memory(app, state, workspace, move |root| korat_memory::add_for_user(root, &name, &description, &content)).await
}

#[cfg(not(test))]
#[tauri::command]
async fn save_memory(
    app: AppHandle,
    state: State<'_, AppState>,
    workspace: Option<model::AttachedWorkspace>,
    name: String,
    fingerprint: String,
    new_name: String,
    description: String,
    content: String,
) -> Result<korat_memory::OpenedMemory, String> {
    on_user_memory(app, state, workspace, move |root| {
        korat_memory::save_for_user(root, &name, &fingerprint, korat_memory::TypedMemory { name: &new_name, description: &description, content: &content })
    })
    .await
}

#[cfg(not(test))]
#[tauri::command]
async fn delete_memory(app: AppHandle, state: State<'_, AppState>, workspace: Option<model::AttachedWorkspace>, name: String, fingerprint: String) -> Result<(), String> {
    on_user_memory(app, state, workspace, move |root| korat_memory::delete_for_user(root, &name, &fingerprint)).await
}

/// The document capability commands work from, and the application data
/// directory beside it, taken under the storage lock and then let go of: the
/// work that follows may wait on another machine.
#[cfg(not(test))]
fn capability_document(
    app: &AppHandle,
    state: &State<'_, AppState>,
) -> Result<(std::sync::Arc<model::AppDocument>, PathBuf), String> {
    let _guard = state
        .storage_lock
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let path = document_path(app)?;
    let app_data = path
        .parent()
        .ok_or_else(|| {
            ui_text::pick(
                "数据文档没有应用数据父目录",
                "The data document has no application data folder",
            )
            .to_owned()
        })?
        .to_path_buf();
    Ok((state.document_store.read(&path)?, app_data))
}

/// Runs a capability command's work off the window's thread.
#[cfg(not(test))]
async fn blocking_capability_task<T: Send + 'static>(
    task: impl FnOnce() -> Result<T, String> + Send + 'static,
) -> Result<T, String> {
    tauri::async_runtime::spawn_blocking(task).await.map_err(|error| {
        ui_text::ui_text!(
            "配置目录的后台任务失败：{error}",
            "The background task reading the configuration folders failed: {error}"
        )
    })?
}

/// A summary of the configuration files discovery reads, which changes when any
/// of them does (`capabilities::fingerprint`). The settings pane polls it while
/// it is open and rescans when it moves.
#[cfg(not(test))]
#[tauri::command]
async fn capability_fingerprint(app: AppHandle, state: State<'_, AppState>) -> Result<String, String> {
    let (document, _) = capability_document(&app, &state)?;
    // Polled while the settings pane is open; nobody is connecting to anything.
    blocking_capability_task(move || {
        let _asking = ssh_askpass::unattended();
        Ok(capabilities::fingerprint(&document))
    })
    .await
}

/// Deletes one hook from the `hooks.json` it was discovered in.
///
/// The id names a handler by what it runs, so the scan below finds that handler
/// wherever it now sits in the file, and its address there is what is cut. The
/// catalog is not rewritten here; the caller rescans.
#[cfg(not(test))]
#[tauri::command]
async fn delete_hook(app: AppHandle, state: State<'_, AppState>, hook_id: String) -> Result<(), String> {
    let (document, _) = capability_document(&app, &state)?;
    blocking_capability_task(move || capabilities::delete_hook(&document, &hook_id)).await
}

/*
 * 工具描述文件没有任何写盘 IPC：应用只在 `discover_capabilities` 里发现它们、
 * 在对话/预设里保存被选中的资源 ID、并在构建可信请求时由
 * `capabilities::resolve_prompt_profile` 从磁盘重读正文。文件内容由用户在
 * 应用外维护，因此这里既没有 read/save/delete 命令，也没有对应的渲染层类型。
 */

/// Result of one MCP connectivity probe.
///
/// The probe performs a real connection, handshake, and resource listing before
/// disconnecting. It must not reuse a conversation-owned session-pool connection.
#[cfg(not(test))]
#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct McpProbeReport {
    ok: bool,
    /// Negotiated MCP protocol version; empty on probe failure.
    protocol_version: String,
    /// Remote `serverInfo.name` and `serverInfo.version`; empty on probe failure.
    server_name: String,
    server_version: String,
    tools: Vec<McpProbeTool>,
    prompts: Vec<McpProbePrompt>,
    resources: Vec<McpProbeResource>,
    /// Child-process stderr, including failure details.
    logs: Vec<String>,
    error: String,
}

#[cfg(not(test))]
#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct McpProbeTool {
    /// Remote tool name, without the model-visible prefix.
    name: String,
    title: String,
    description: String,
    /// Whether the remote server requires manual confirmation for each call.
    requires_user_interaction: bool,
    input_schema: serde_json::Value,
}

#[cfg(not(test))]
#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct McpProbePrompt {
    name: String,
    title: String,
    description: String,
    arguments: Vec<McpProbePromptArgument>,
}

#[cfg(not(test))]
#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct McpProbePromptArgument {
    name: String,
    description: String,
    required: bool,
}

#[cfg(not(test))]
#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct McpProbeResource {
    uri: String,
    name: String,
    title: String,
    description: String,
    mime_type: String,
    size: u64,
}

/// Probes a discovered MCP server for a single dial: the server is looked up
/// in a fresh scan of `mcp.json` by id, so the renderer names a server and
/// never describes one — executable configuration only ever comes off disk.
#[cfg(not(test))]
#[tauri::command]
async fn mcp_probe_server(
    app: AppHandle,
    state: State<'_, AppState>,
    server_id: String,
) -> Result<McpProbeReport, String> {
    let (document, _) = capability_document(&app, &state)?;
    tauri::async_runtime::spawn_blocking(move || {
        let runtime = match capabilities::mcp_probe_server(&document, &server_id) {
            Ok(runtime) => runtime,
            Err(error) => {
                return McpProbeReport {
                    ok: false,
                    protocol_version: String::new(),
                    server_name: String::new(),
                    server_version: String::new(),
                    tools: Vec::new(),
                    prompts: Vec::new(),
                    resources: Vec::new(),
                    logs: Vec::new(),
                    error,
                };
            }
        };
        // Use production timeout and schema limits so probe results match runs.
        let outcome = match mcp::probe_server_for_settings(&runtime) {
            Ok(outcome) => outcome,
            Err((error, logs)) => {
                return McpProbeReport {
                    ok: false,
                    protocol_version: String::new(),
                    server_name: String::new(),
                    server_version: String::new(),
                    tools: Vec::new(),
                    prompts: Vec::new(),
                    resources: Vec::new(),
                    logs,
                    error: error.to_string(),
                };
            }
        };
        McpProbeReport {
            ok: true,
            protocol_version: outcome.protocol_version,
            server_name: outcome.server_name,
            server_version: outcome.server_version,
            tools: outcome
                .tools
                .into_iter()
                .map(|binding| McpProbeTool {
                    name: binding.remote_name,
                    title: binding.title,
                    description: binding.description,
                    requires_user_interaction: binding.requires_user_interaction,
                    input_schema: binding.input_schema,
                })
                .collect(),
            prompts: outcome
                .prompts
                .into_iter()
                .map(|prompt| McpProbePrompt {
                    name: prompt.name,
                    title: prompt.title,
                    description: prompt.description,
                    arguments: prompt
                        .arguments
                        .into_iter()
                        .map(|argument| McpProbePromptArgument {
                            name: argument.name,
                            description: argument.description,
                            required: argument.required,
                        })
                        .collect(),
                })
                .collect(),
            resources: outcome
                .resources
                .into_iter()
                .map(|resource| McpProbeResource {
                    uri: resource.uri,
                    name: resource.name,
                    title: resource.title,
                    description: resource.description,
                    mime_type: resource.mime_type,
                    size: resource.size,
                })
                .collect(),
            logs: outcome.diagnostics,
            error: String::new(),
        }
    })
    .await
    .map_err(|error| format!("The background task that probes MCP failed: {error}"))
}

/// Deletes a discovered skill's folder — under `~/.korat/agent/skills` or a
/// workspace's `.korat/skills`, whichever the scan found it in.
///
/// Skills, MCP servers and hooks are all files the user owns, so each delete is
/// a host command that rewrites or removes the file, and the caller rescans.
#[cfg(not(test))]
#[tauri::command]
async fn delete_skill(
    app: AppHandle,
    state: State<'_, AppState>,
    skill_id: String,
) -> Result<(), String> {
    let (document, _) = capability_document(&app, &state)?;
    blocking_capability_task(move || capabilities::delete_skill(&document, &skill_id)).await
}

/// Removes a discovered MCP server from the `mcp.json` it was read from, and
/// ends the processes conversations still had of it.
#[cfg(not(test))]
#[tauri::command]
async fn delete_mcp_server(
    app: AppHandle,
    state: State<'_, AppState>,
    server_id: String,
) -> Result<(), String> {
    let (document, _) = capability_document(&app, &state)?;
    let sessions = state.mcp_sessions.clone();
    blocking_capability_task(move || {
        capabilities::delete_mcp_server(&document, &server_id)?;
        sessions.evict_servers([server_id.as_str()]);
        Ok(())
    })
    .await
}

/// A skill's folder and manifest as the settings pane's form shows them.
#[cfg(not(test))]
#[tauri::command]
async fn read_skill_form(app: AppHandle, state: State<'_, AppState>, skill_id: String) -> Result<capability_edit::SkillForm, String> {
    let (document, _) = capability_document(&app, &state)?;
    blocking_capability_task(move || {
        let _asking = ssh_askpass::unattended();
        capability_edit::read_skill_form(&capabilities::all_levels(&document), document.global_settings.app_language, &skill_id)
    })
    .await
}

/// Writes a skill the settings pane created or edited, and says the id it is
/// listed under. The caller rescans.
#[cfg(not(test))]
#[tauri::command]
async fn save_skill(
    app: AppHandle,
    state: State<'_, AppState>,
    target: capability_edit::SaveTarget,
    form: capability_edit::SkillForm,
    original: Option<capability_edit::SkillForm>,
) -> Result<String, String> {
    let (document, _) = capability_document(&app, &state)?;
    blocking_capability_task(move || {
        let _asking = ssh_askpass::unattended();
        capability_edit::save_skill(&capabilities::all_levels(&document), document.global_settings.app_language, &target, &form, original.as_ref())
    })
    .await
}

/// One `mcp.json` entry as written, `${VAR}` references and all.
#[cfg(not(test))]
#[tauri::command]
async fn read_mcp_server_form(app: AppHandle, state: State<'_, AppState>, server_id: String) -> Result<capability_edit::McpServerForm, String> {
    let (document, _) = capability_document(&app, &state)?;
    blocking_capability_task(move || {
        let _asking = ssh_askpass::unattended();
        capability_edit::read_mcp_form(&capabilities::all_levels(&document), document.global_settings.app_language, &server_id)
    })
    .await
}

/// Writes an MCP server the settings pane created or edited, and ends the
/// processes conversations still had of the old one, so the next call starts
/// what the file now says. The caller rescans.
#[cfg(not(test))]
#[tauri::command]
async fn save_mcp_server(
    app: AppHandle,
    state: State<'_, AppState>,
    target: capability_edit::SaveTarget,
    form: capability_edit::McpServerForm,
    original: Option<capability_edit::McpServerForm>,
) -> Result<String, String> {
    let (document, _) = capability_document(&app, &state)?;
    let sessions = state.mcp_sessions.clone();
    blocking_capability_task(move || {
        let _asking = ssh_askpass::unattended();
        let id = capability_edit::save_mcp(&capabilities::all_levels(&document), document.global_settings.app_language, &target, &form, original.as_ref())?;
        if let Some(old) = &target.id {
            sessions.evict_servers([old.as_str()]);
        }
        Ok(id)
    })
    .await
}

/// One `hooks.json` handler as written.
#[cfg(not(test))]
#[tauri::command]
async fn read_hook_form(app: AppHandle, state: State<'_, AppState>, hook_id: String) -> Result<capability_edit::HookForm, String> {
    let (document, _) = capability_document(&app, &state)?;
    blocking_capability_task(move || {
        let _asking = ssh_askpass::unattended();
        capability_edit::read_hook_form(&capabilities::all_levels(&document), document.global_settings.app_language, &hook_id)
    })
    .await
}

/// Writes a hook the settings pane created or edited, and says the id it is
/// listed under, which is a new one when what it runs or when changed. The
/// caller rescans.
#[cfg(not(test))]
#[tauri::command]
async fn save_hook(
    app: AppHandle,
    state: State<'_, AppState>,
    target: capability_edit::SaveTarget,
    form: capability_edit::HookForm,
    original: Option<capability_edit::HookForm>,
) -> Result<String, String> {
    let (document, _) = capability_document(&app, &state)?;
    blocking_capability_task(move || {
        let _asking = ssh_askpass::unattended();
        capability_edit::save_hook(&capabilities::all_levels(&document), document.global_settings.app_language, &target, &form, original.as_ref())
    })
    .await
}

/// A folder on another machine for the renderer to show in the Files pane.
#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct RemoteRevealLocation {
    machine: model::RunTarget,
    path: String,
}

/// Opens the place one kind of capability is configured at — the global
/// `~/.korat/agent` or one workspace's `.korat` — creating the directory when it
/// does not exist yet so a first-time user lands somewhere rather than nowhere.
/// On this computer the OS file manager opens it; a workspace on WSL or an SSH
/// machine has it created there, and the answer names it for the renderer to
/// open in the Files pane. The `toolDescriptions` kind is global only: it opens
/// `~/.korat/agent/tool-descriptions` and is refused with a workspace key.
#[cfg(not(test))]
#[tauri::command]
async fn reveal_capability_location(
    app: AppHandle,
    state: State<'_, AppState>,
    kind: capabilities::CapabilityKind,
    workspace_key: Option<String>,
) -> Result<Option<RemoteRevealLocation>, String> {
    let document = {
        let _guard = state
            .storage_lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let path = document_path(&app)?;
        state.document_store.read(&path)?
    };
    tauri::async_runtime::spawn_blocking(move || {
        match capabilities::capability_location_to_reveal(&document, kind, workspace_key.as_deref())? {
            capabilities::RevealTarget::Local(target) => {
                reveal_path::reveal(&reveal_path::resolve_reveal_path(
                    &target.to_string_lossy(),
                    None,
                )?)?;
                Ok(None)
            }
            capabilities::RevealTarget::Remote { machine, path } => {
                Ok(Some(RemoteRevealLocation { machine, path }))
            }
        }
    })
    .await
    .map_err(|error| {
        ui_text::ui_text!(
            "打开配置位置的后台任务失败：{error}",
            "The background task opening the configuration folder failed: {error}"
        )
    })?
}

/// Enumerates installed WSL distributions for the run-location selector.
/// Results are never persisted because the list is machine state; missing WSL,
/// enumeration failure, and timeouts all return an empty list.
#[cfg(not(test))]
#[tauri::command]
async fn list_wsl_distros() -> Result<Vec<run_environment::WslDistro>, String> {
    tauri::async_runtime::spawn_blocking(run_environment::list_wsl_distros)
        .await
        .map_err(|error| format!("The background task that lists WSL distributions failed: {error}"))
}

/// Whether a machine — `None` for this one — can run a workspace's commands in
/// a sandbox, as the agent Korat runs there reports it; starting or reaching
/// that agent if it is not running. The machine is resolved from the saved
/// catalog, like a probe of its shells.
#[cfg(not(test))]
#[tauri::command]
async fn machine_sandbox_support(
    app: AppHandle,
    state: State<'_, AppState>,
    machine: Option<model::RunTarget>,
) -> Result<remote_agent::protocol::SandboxSupport, String> {
    let assets = execution_environment_assets(&app, state.inner())?;
    let runner = run_environment::resolve_shell_runner(&assets, machine.as_ref(), None)?;
    tauri::async_runtime::spawn_blocking(move || remote_link::sandbox_support(&runner))
        .await
        .map_err(|error| format!("The background task that checks sandbox availability failed: {error}"))?
}

/// Whether a workspace's directory is on a file system that ignores case,
/// where the Linux sandbox protects files such as `.envrc` incompletely
/// (`remote_link::sandbox_ignores_case`). Asked by the workspace's sandbox
/// settings, only for a machine whose sandbox is bubblewrap.
#[cfg(not(test))]
#[tauri::command]
async fn workspace_sandbox_ignores_case(
    app: AppHandle,
    state: State<'_, AppState>,
    machine: Option<model::RunTarget>,
    path: String,
) -> Result<bool, String> {
    let assets = execution_environment_assets(&app, state.inner())?;
    let runner = run_environment::resolve_shell_runner(&assets, machine.as_ref(), None)?;
    tauri::async_runtime::spawn_blocking(move || remote_link::sandbox_ignores_case(&runner, &path))
        .await
        .map_err(|error| format!("The background task that checks the workspace's file system failed: {error}"))?
}

/// Sets this computer up for the sandbox (Windows only, one UAC prompt) and
/// returns what the agent reports afterwards.
#[cfg(not(test))]
#[tauri::command]
async fn setup_local_sandbox() -> Result<remote_agent::protocol::SandboxSupport, String> {
    tauri::async_runtime::spawn_blocking(remote_link::setup_local_sandbox)
        .await
        .map_err(|error| format!("The background task that sets up the sandbox failed: {error}"))?
}

/// Probes environment dependencies from built-in presets and persisted custom
/// entries. Executable names must not come from parameters because they select
/// processes to start.
#[cfg(not(test))]
#[tauri::command]
async fn environment_tool_snapshots(
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<Vec<environment_tools::EnvironmentToolSnapshot>, String> {
    let tools = environment_tool_definitions(&app, &state)?;
    tauri::async_runtime::spawn_blocking(move || environment_tools::probe(&tools))
        .await
        .map_err(|error| format!("The background task that probes dependencies failed: {error}"))
}

/// Opens the directory of an environment dependency in the system file manager.
/// The parameter must be a known executable name; the host resolves its path.
#[cfg(not(test))]
#[tauri::command]
async fn reveal_environment_tool(
    app: AppHandle,
    state: State<'_, AppState>,
    executable: String,
) -> Result<(), String> {
    let tools = environment_tool_definitions(&app, &state)?;
    if !environment_tools::is_known_executable(&executable, &tools) {
        return Err(format!("{executable} is not a registered dependency"));
    }
    tauri::async_runtime::spawn_blocking(move || {
        let resolved = environment_tools::resolve_on_path(&executable)
            .ok_or_else(|| format!("{executable} was not found on PATH"))?;
        let directory = resolved
            .parent()
            .ok_or_else(|| "The executable has no parent directory".to_owned())?;
        reveal_directory(directory)
    })
    .await
    .map_err(|error| format!("The background task that opens a folder failed: {error}"))?
}

/// Opens an external URL in the operating system's default browser.
///
/// All external UI and Markdown links use this command because the application
/// WebView does not navigate across sites. Host-side validation protects this
/// boundary because model and remote-catalog data can reach the parameter.
#[cfg(not(test))]
#[tauri::command]
async fn open_external_url(url: String) -> Result<(), String> {
    tauri::async_runtime::spawn_blocking(move || external_open::open_in_default_browser(&url))
        .await
        .map_err(|error| format!("The background task that opens an external link failed: {error}"))?
}

/// Shows a path in the operating system's file manager.
///
/// Paths detected in model replies reach this command, so `reveal_path`
/// validates the parameter and proves the target exists. A file is selected in
/// its containing folder rather than opened, which keeps the command from
/// starting a program.
#[cfg(not(test))]
#[tauri::command]
async fn reveal_path_in_file_manager(path: String, base_dir: Option<String>) -> Result<(), String> {
    tauri::async_runtime::spawn_blocking(move || {
        reveal_path::reveal(&reveal_path::resolve_reveal_path(
            &path,
            base_dir.as_deref(),
        )?)
    })
    .await
    .map_err(|error| format!("The background task that opens a file's location failed: {error}"))?
}

/// The document's global settings as the host last saved them.
#[cfg(not(test))]
fn current_global_settings(app: &AppHandle, state: &AppState) -> Result<model::GlobalSettings, String> {
    let path = document_path(app)?;
    Ok(state.document_store.current_snapshot(&path)?.global_settings.clone())
}

/// Install and runtime status. Never waits for the model: the runtime's part
/// is what its thread last published.
#[cfg(not(test))]
#[tauri::command]
async fn local_model_status(state: State<'_, AppState>) -> Result<helper_model::Status, String> {
    let state = state.inner().clone();
    tauri::async_runtime::spawn_blocking(move || state.helper_model.status())
        .await
        .map_err(|error| {
            ui_text!(
                "读取本地模型状态的后台任务失败: {error}",
                "Reading the local model's state failed: {error}"
            )
        })
}

#[cfg(not(test))]
fn local_model_variant(variant: &str) -> Result<helper_model::VariantId, String> {
    helper_model::VariantId::parse(variant).ok_or_else(|| {
        ui_text!(
            "未知的本地模型版本：{variant}",
            "Unknown build of the local model: {variant}"
        )
    })
}

/// Starts downloading one build of the local helper model, from the mirrors
/// in mainland China with `china_mirror`; progress arrives as
/// `localModelChanged` push events.
#[cfg(not(test))]
#[tauri::command]
async fn local_model_install(
    app: AppHandle,
    state: State<'_, AppState>,
    variant: String,
    china_mirror: bool,
) -> Result<helper_model::Status, String> {
    let variant = local_model_variant(&variant)?;
    let state = state.inner().clone();
    tauri::async_runtime::spawn_blocking(move || {
        let settings = current_global_settings(&app, &state)?;
        state.helper_model.install(variant, china_mirror, state.push_events.clone(), settings)?;
        Ok(state.helper_model.status())
    })
    .await
    .map_err(|error| {
        ui_text!(
            "开始下载本地模型的后台任务失败: {error}",
            "Starting the local model's download failed: {error}"
        )
    })?
}

/// Switches the local helper model to another installed build.
#[cfg(not(test))]
#[tauri::command]
async fn local_model_activate(
    app: AppHandle,
    state: State<'_, AppState>,
    variant: String,
) -> Result<helper_model::Status, String> {
    let variant = local_model_variant(&variant)?;
    let state = state.inner().clone();
    tauri::async_runtime::spawn_blocking(move || {
        let settings = current_global_settings(&app, &state)?;
        state.helper_model.activate(variant, state.push_events.clone(), settings)?;
        Ok(state.helper_model.status())
    })
    .await
    .map_err(|error| {
        ui_text!(
            "切换本地模型的后台任务失败: {error}",
            "Switching the local model failed: {error}"
        )
    })?
}

#[cfg(not(test))]
#[tauri::command]
async fn local_model_cancel_install(state: State<'_, AppState>) -> Result<(), String> {
    state.helper_model.cancel_install();
    Ok(())
}

#[cfg(not(test))]
#[tauri::command]
async fn local_model_remove(state: State<'_, AppState>, variant: String) -> Result<helper_model::Status, String> {
    let variant = local_model_variant(&variant)?;
    let state = state.inner().clone();
    tauri::async_runtime::spawn_blocking(move || {
        state.helper_model.remove(variant, &state.push_events)?;
        Ok(state.helper_model.status())
    })
    .await
    .map_err(|error| {
        ui_text!(
            "删除本地模型的后台任务失败: {error}",
            "Deleting the local model failed: {error}"
        )
    })?
}

/// Reports the token count and prefix state (KV cache) size of `prompt`, or
/// of the prompt in effect for `task`. A state already cached is read from
/// disk; otherwise only `build` caches one, which may load the model first.
#[cfg(not(test))]
#[tauri::command]
async fn local_model_prompt_info(
    app: AppHandle,
    state: State<'_, AppState>,
    task: String,
    prompt: Option<String>,
    build: Option<bool>,
) -> Result<helper_model::PromptReport, String> {
    let task = match task.as_str() {
        "title" => local_model::prompts::Task::Title,
        "shell" => local_model::prompts::Task::Shell,
        "error" => local_model::prompts::Task::Error,
        _ => {
            return Err(ui_text!(
                "未知的本地模型用途",
                "Unknown use of the local model"
            ))
        }
    };
    let settings = current_global_settings(&app, &state)?;
    let prompt = prompt
        .filter(|text| !text.trim().is_empty())
        .unwrap_or_else(|| helper_model::prompt_for(&settings, task));
    let state = state.inner().clone();
    let build = build.unwrap_or(false);
    tauri::async_runtime::spawn_blocking(move || {
        let report = state.helper_model.prompt_report(&prompt, build)?;
        if build {
            state.helper_model.prune_prompt_caches(&settings);
        }
        Ok(report)
    })
    .await
    .map_err(|error| format!("The background task that computes the prompt cache failed: {error}"))?
}

#[cfg(not(test))]
#[tauri::command]
async fn local_model_default_prompts(
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<helper_model::DefaultPrompts, String> {
    let state = state.inner().clone();
    tauri::async_runtime::spawn_blocking(move || Ok(helper_model::default_prompts(&current_global_settings(&app, &state)?)))
        .await
        .map_err(|error| format!("The background task that reads the default prompts failed: {error}"))?
}

/// The user named the conversation: its title is final and the local helper
/// model will not replace it.
#[cfg(not(test))]
#[tauri::command]
fn settle_conversation_title(app: AppHandle, state: State<'_, AppState>, conversation_id: String) -> Result<(), String> {
    let path = document_path(&app)?;
    let _guard = state.storage_lock.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    conversations::store(&path)?.set_title_settled(&conversation_id, true)
}

/// What the local helper model wrote about a conversation's tool cards.
#[cfg(not(test))]
#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct ToolExplanations {
    /// Shell command descriptions and subagent titles, by tool card id.
    explanations: std::collections::HashMap<String, String>,
    /// Why each failed call failed, by tool card id.
    errors: std::collections::HashMap<String, String>,
}

#[cfg(not(test))]
#[tauri::command]
fn get_tool_explanations(app: AppHandle, conversation_id: String) -> Result<ToolExplanations, String> {
    let store = conversations::store(&document_path(&app)?)?;
    Ok(ToolExplanations {
        explanations: store.tool_explanations(&conversation_id)?,
        errors: store.tool_error_explanations(&conversation_id)?,
    })
}

/// What the main window does with a navigation it is about to commit.
/// Takes the system title bar off the main window on macOS and Windows; the renderer draws the
/// window's top row itself, and `src/lib/windowChrome.ts` makes the same platform split.
///
/// macOS keeps its traffic lights, over a transparent title bar the content runs under: they
/// sit in the sidebar's first row, centred on its 44 px (`--topbar-height`), and the renderer
/// leaves room for them (`--shell-nav-inset` in `chrome.css`). Windows drops the frame
/// altogether: the content runs to the top edge the same way, and the renderer draws the
/// caption buttons over the top row's right end (`--window-caption-width`); the system still
/// resizes the frameless window from its edges and keeps its shadow. Anywhere else the frame
/// stays.
///

#[cfg(not(test))]
fn environment_tool_definitions(
    app: &AppHandle,
    state: &State<'_, AppState>,
) -> Result<Vec<model::EnvironmentToolDefinition>, String> {
    let _guard = state
        .storage_lock
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let path = document_path(app)?;
    let document = state.document_store.read(&path)?;
    Ok(document.global_settings.environment_tools.clone())
}

#[cfg(all(not(test), windows))]
fn reveal_directory(directory: &std::path::Path) -> Result<(), String> {
    use std::os::windows::process::CommandExt as _;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    // explorer.exe returns nonzero when the directory is already open; only
    // process-start success matters.
    std::process::Command::new("explorer.exe")
        .arg(directory)
        .creation_flags(CREATE_NO_WINDOW)
        .spawn()
        .map(|_| ())
        .map_err(|error| format!("Could not open the folder: {error}"))
}

#[cfg(all(not(test), not(windows)))]
fn reveal_directory(directory: &std::path::Path) -> Result<(), String> {
    // Which command opens a folder here is the host's to answer, and it answers
    // for all three platforms in one place. Windows never reaches this build of
    // the function: `explorer.exe` is the sibling above.
    let opener = host_platform::host_platform()
        .desktop_opener()
        .ok_or_else(|| "This platform has no way to open a folder".to_owned())?;
    std::process::Command::new(opener)
        .arg(directory)
        .spawn()
        .map(|_| ())
        .map_err(|error| format!("Could not open the folder: {error}"))
}

#[cfg(not(test))]
#[tauri::command]
async fn execute_tool(
    app: AppHandle,
    state: State<'_, AppState>,
    request: ToolExecutionRequest,
    approval_nonce: Option<String>,
) -> Result<ToolExecutionResponse, String> {
    let state = state.inner().clone();
    tauri::async_runtime::spawn_blocking(move || {
        execute_tool_blocking(app, state, request, approval_nonce)
    })
    .await
    .map_err(|error| format!("The background task that runs a tool failed: {error}"))?
}

#[cfg(not(test))]
fn execute_tool_blocking(
    app: AppHandle,
    state: AppState,
    mut request: ToolExecutionRequest,
    approval_nonce: Option<String>,
) -> Result<ToolExecutionResponse, String> {
    let _operation = state.begin_operation()?;
    let policy = trusted_conversation_policy(&app, &state, &request.conversation_id, "tool request")?;
    request.workspace_path = policy.workspace_path.clone();
    if !policy.enabled_tools.contains(&request.tool_name) {
        return Err(format!("Tool {} is not enabled in this conversation", request.tool_name));
    }
    let descriptor = policy
        .tools
        .iter()
        .find(|tool| tool.name == request.tool_name)
        .ok_or_else(|| format!("Unknown tool: {}", request.tool_name))?;
    if descriptor.category == ToolCategory::Memory {
        return Err(format!(
            "Long-term memory tool {} runs only inside a model run, where the host supplies the model's identity; it cannot be run by hand",
            request.tool_name
        ));
    }
    let app_data = app
        .path()
        .app_data_dir()
        .map_err(|error| format!("Could not resolve the app data directory: {error}"))?;
    let decision = security::classify_in_workspaces(
        policy.security_level,
        &policy.workspaces,
        Path::new(&request.workspace_path),
        app_data.as_path(),
        &policy.additional_directories,
        &request,
    )?;
    if decision.requires_approval {
        let nonce = approval_nonce
            .as_deref()
            .ok_or_else(|| "This tool operation needs a one-time approval first".to_owned())?;
        state.consume_tool_approval(nonce, &request, &policy.run_environment.fingerprint())?;
    }
    Ok(tool_executor::execute_with_scope_and_attachments(
        request,
        &state,
        decision.scope,
        Some(&app_data),
        &policy.workspaces,
        &policy.prompt_profile,
    ))
}

#[cfg(not(test))]
#[tauri::command]
async fn request_tool_approval(
    app: AppHandle,
    state: State<'_, AppState>,
    mut request: ToolExecutionRequest,
) -> Result<approval::ToolApprovalGrant, String> {
    let policy =
        trusted_conversation_policy(&app, state.inner(), &request.conversation_id, "tool request")?;
    request.workspace_path = policy.workspace_path.clone();
    if !policy.enabled_tools.contains(&request.tool_name) {
        return Err(format!("Tool {} is not enabled in this conversation", request.tool_name));
    }
    let descriptor = policy
        .tools
        .iter()
        .find(|tool| tool.name == request.tool_name)
        .ok_or_else(|| format!("Unknown tool: {}", request.tool_name))?;
    let app_data = app
        .path()
        .app_data_dir()
        .map_err(|error| format!("Could not resolve the app data directory: {error}"))?;
    // The sandbox ranks before the security level: a call it would refuse is
    // refused here, before the card asks about it.
    if let Some(refusal) =
        tool_executor::sandbox_refusal(&request, &policy.workspaces, Some(app_data.as_path()))
    {
        return Err(refusal);
    }
    let decision = security::classify_in_workspaces(
        policy.security_level,
        &policy.workspaces,
        Path::new(&request.workspace_path),
        app_data.as_path(),
        &policy.additional_directories,
        &request,
    )?;
    if !decision.requires_approval {
        return Ok(approval::ToolApprovalGrant::not_required());
    }
    if !decision.mandatory_prompt
        && state.tool_prompts().is_always_allowed(
            &request.conversation_id,
            &request.tool_name,
            decision.risk_level,
        )
    {
        return state.issue_tool_approval(&request, &policy.run_environment.fingerprint());
    }

    // No card is drawn here: this call has no run to stream through, so the
    // renderer is told which prompt to draw and answers with
    // `resolve_tool_prompt`. The classified request stays host-side until
    // then, so the arguments that get a nonce are the ones that were judged.
    let prompt_id = state
        .tool_prompts()
        .open_manual(&request, decision.risk_level)?;
    Ok(approval::ToolApprovalGrant::pending(
        tool_prompt::PendingToolPrompt {
            prompt_id,
            tool_name: request.tool_name.clone(),
            kind: tool_prompt::PromptKind::Tool,
            label: tool_prompt::card_label(descriptor, policy.ui_language),
            summary: tool_prompt::summarize_tool_input(
                &request.tool_name,
                &api::public_tool_input(&request.tool_name, &request.input),
                policy.ui_language,
            ),
            risk_level: decision.risk_level.label(policy.ui_language).to_owned(),
            reason: decision.reason.text(policy.ui_language).into_owned(),
            requester: None,
            // Renderer-initiated calls have no subagent origin.
            source_agent: None,
            source_call_id: None,
            allow_always_offered: !decision.mandatory_prompt
                && !tool_prompt::never_blanket_allowed(&request.tool_name),
            mandatory: decision.mandatory_prompt,
            questions: None,
        },
    ))
}

/// Answers one approval card. Both prompt shapes land here: a model prompt
/// wakes its blocked worker, and a manual prompt mints the nonce for the
/// request that was classified when the card was raised.
///
/// `feedback` is the prose the plan cards collect. It is trimmed and capped
/// here because it is renderer-supplied text that ends up in a tool result the
/// model reads.
#[cfg(not(test))]
#[tauri::command]
fn resolve_tool_prompt(
    app: AppHandle,
    state: State<'_, AppState>,
    prompt_id: String,
    decision: tool_prompt::ToolPromptDecision,
    feedback: Option<String>,
    question: Option<tool_prompt::QuestionResponse>,
) -> Result<approval::ToolApprovalGrant, String> {
    // A question card's answers travel as a structured response; the worker
    // blocked on it turns them into the tool result.
    if let Some(response) = question {
        state.tool_prompts().resolve_question(&prompt_id, response)?;
        return Ok(approval::ToolApprovalGrant::not_required());
    }
    let feedback = tool_prompt::sanitize_prompt_feedback(feedback);
    match state
        .tool_prompts()
        .resolve(&prompt_id, decision, feedback)?
    {
        tool_prompt::PromptResolution::Model => Ok(approval::ToolApprovalGrant::not_required()),
        tool_prompt::PromptResolution::Manual { request, decision } => {
            if !decision.allows() {
                return Err("The user denied this tool run".into());
            }
            // Fingerprint the trusted environment at approval time. Nonce
            // consumption re-resolves it, invalidating approval after a target or
            // environment-variable change.
            let policy = trusted_conversation_policy(
                &app,
                state.inner(),
                &request.conversation_id,
                "tool request",
            )?;
            state.issue_tool_approval(&request, &policy.run_environment.fingerprint())
        }
    }
}

#[cfg(not(test))]
#[tauri::command]
async fn pick_workspace_directory(
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<Option<String>, String> {
    let dialog_app = app.clone();
    let selected = tauri::async_runtime::spawn_blocking(move || {
        dialog_app
            .dialog()
            .file()
            .set_title(ui_text::pick("选择工作区文件夹", "Choose a workspace folder"))
            .blocking_pick_folder()
    })
    .await
    .map_err(|error| format!("Could not open the system folder picker: {error}"))?;
    let Some(selected) = selected else {
        return Ok(None);
    };
    let path = selected
        .into_path()
        .map_err(|error| format!("The system folder picker returned an invalid result: {error}"))?;
    state.authorize_workspace(&path).map(Some)
}

/// Reads one level of a machine that is not this one, for the remote workspace
/// browser.
///
/// Read-only and unprivileged by construction: the command is fixed, the only
/// thing the renderer supplies is the directory being looked at, and looking
/// grants nothing — [`authorize_remote_workspace`] is what records a grant.
#[cfg(not(test))]
#[tauri::command]
async fn list_remote_directory(
    app: AppHandle,
    state: State<'_, AppState>,
    machine: model::RunTarget,
    path: String,
) -> Result<remote_directory::RemoteDirectoryListing, String> {
    let assets = execution_environment_assets(&app, state.inner())?;
    tauri::async_runtime::spawn_blocking(move || {
        remote_directory::list_directory(&assets, &machine, &path)
    })
    .await
    .map_err(|error| {
        ui_text!(
            "读取远端目录失败: {error}",
            "Reading the folder on that machine failed: {error}"
        )
    })?
}

/// Every machine's last shell probe, keyed by its environment key (`local`,
/// `wsl:<distro>`, `ssh:<id>`). This machine is probed first if nothing has
/// asked yet, so the answer always covers it. An SSH machine's probe is left
/// out once the catalog no longer has the machine at the address it was
/// probed at.
#[cfg(not(test))]
#[tauri::command]
async fn list_machine_shells(
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<std::collections::BTreeMap<String, machine_shells::MachineShells>, String> {
    let assets = execution_environment_assets(&app, state.inner())?;
    tauri::async_runtime::spawn_blocking(move || {
        machine_shells::local();
        machine_shells::all(&assets)
    })
    .await
    .map_err(|error| format!("Could not read the machine's shell probe: {error}"))
}

/// Probes one machine for its shell backends now — the button in a machine's
/// settings, and what the renderer calls right after a machine is added — and
/// records the answer. `machine` absent is this machine. The machine is looked
/// up in the persisted catalog, like every other remote operation, so the
/// renderer cannot name an endpoint that is not registered.
#[cfg(not(test))]
#[tauri::command]
async fn probe_machine_shells(
    app: AppHandle,
    state: State<'_, AppState>,
    machine: Option<model::RunTarget>,
) -> Result<machine_shells::MachineShells, String> {
    let assets = execution_environment_assets(&app, state.inner())?;
    let runner = run_environment::resolve_shell_runner(&assets, machine.as_ref(), None)?;
    // Asked for from the machine's settings: a question the user turned down
    // for this machine may be asked again.
    if let run_environment::ShellRunner::Ssh {
        host,
        port,
        identity_file,
        ..
    } = &runner
    {
        ssh_askpass::forget_declines(host, *port, identity_file);
    }
    tauri::async_runtime::spawn_blocking(move || machine_shells::probe(machine.as_ref(), &runner))
        .await
        .map_err(|error| format!("Could not probe the machine's shell: {error}"))?
}

/// The questions SSH connections are waiting on the user for, for a renderer
/// that just (re)connected; new ones arrive as `SshPromptRequested`.
#[cfg(not(test))]
#[tauri::command]
fn list_ssh_prompts() -> Vec<ssh_askpass::SshPrompt> {
    ssh_askpass::pending()
}

/// The user's answer to an SSH connection's question: the password or
/// passphrase typed, any value to accept a host key, `None` to turn it down.
/// The answer is kept in memory only.
#[cfg(not(test))]
#[tauri::command]
fn answer_ssh_prompt(id: String, answer: Option<String>) -> Result<(), String> {
    ssh_askpass::answer(&id, answer)
}

/// Probes every registered SSH machine behind `runner`'s endpoint: what the
/// link hub asks for the first time this process reaches it.
#[cfg(not(test))]
fn probe_ssh_endpoint(app: &AppHandle, runner: &run_environment::ShellRunner) {
    let Some(endpoint) = machine_shells::Endpoint::of(runner) else {
        return;
    };
    // Follows a link that has just logged in, on nobody's behalf.
    let _asking = ssh_askpass::unattended();
    let Ok(assets) = execution_environment_assets(app, app.state::<AppState>().inner()) else {
        return;
    };
    for machine in assets.ssh_machines.iter().filter(|machine| machine_shells::Endpoint::of_machine(machine) == endpoint) {
        let target = model::RunTarget::Ssh {
            machine_id: machine.id.clone(),
        };
        let probed = run_environment::resolve_shell_runner(&assets, Some(&target), None)
            .and_then(|runner| machine_shells::probe(Some(&target), &runner));
        if let Err(error) = probed {
            eprintln!("[machine-shells] {}: probe failed: {error}", machine.name);
        }
    }
}

/// Confirms a directory on another machine and records it as granted this
/// session, returning the path that machine's shell resolved.
///
/// The remote half of `pick_workspace_directory`: the renderer may name a
/// workspace in a saved document only when a picker of the host's own returned
/// it, and this is the picker for a machine with no native dialog.
#[cfg(not(test))]
#[tauri::command]
async fn authorize_remote_workspace(
    app: AppHandle,
    state: State<'_, AppState>,
    machine: model::RunTarget,
    path: String,
) -> Result<String, String> {
    let assets = execution_environment_assets(&app, state.inner())?;
    let machine_key = run_environment::env_key(Some(&machine));
    let resolved = {
        let machine = machine.clone();
        tauri::async_runtime::spawn_blocking(move || {
            remote_directory::resolve_directory(&assets, &machine, &path)
        })
        .await
        .map_err(|error| format!("Could not resolve the remote folder: {error}"))??
    };
    state.authorize_remote_workspace(&machine_key, &resolved);
    Ok(resolved)
}

/// The machine catalog, read from the persisted document under its lock.
///
/// Read here rather than taken from the renderer for the same reason the run
/// environment is: an endpoint the renderer could assert is an endpoint it could
/// invent.
#[cfg(not(test))]
fn execution_environment_assets(
    app: &AppHandle,
    state: &AppState,
) -> Result<model::ExecutionEnvironmentAssets, String> {
    let _guard = state
        .storage_lock
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let path = document_path(app)?;
    Ok(state
        .document_store
        .read(&path)?
        .assets
        .execution_environments
        .clone())
}

/// The card's verbatim display fields (requester, label) go through the same
/// bidi/zero-width neutralization as its summary. There is one
/// implementation — `tool_prompt::escape_display_text` — and this module keeps
/// the guarantee under test from the approval side.
#[cfg(test)]
mod approval_prompt_tests {
    use crate::tool_prompt::escape_display_text as escape_approval_display_text;

    /// A right-to-left override or an isolate could otherwise make a displayed
    /// requester or label read as the reverse of what it is.
    #[test]
    fn display_text_escaping_neutralizes_invisible_direction_controls() {
        let dangerous = "safe\u{202e}spoof\u{2066}tail";
        let escaped = escape_approval_display_text(dangerous);

        assert!(!escaped.contains('\u{202e}'));
        assert!(!escaped.contains('\u{2066}'));
        assert!(escaped.contains("\\u{202E}"));
        assert!(escaped.contains("\\u{2066}"));
        // Only the invisible controls change; the visible text is untouched.
        assert!(escaped.starts_with("safe"));
        assert!(escaped.ends_with("tail"));
    }

    /// `list_pending_tool_prompts` entries must be flat, matching push-channel
    /// and run-stream cards. The renderer has one card renderer for all three
    /// projections.
    #[test]
    fn a_pending_prompt_entry_is_flat_on_the_wire() {
        let entry = crate::PendingToolPromptEntry {
            conversation_id: "conv-1".into(),
            prompt: crate::tool_prompt::PendingToolPrompt {
                prompt_id: "prompt-1".into(),
                tool_name: "write".into(),
                kind: crate::tool_prompt::PromptKind::Tool,
                label: "写入文件".into(),
                summary: "notes.md".into(),
                risk_level: "中".into(),
                reason: "请求批准模式要求确认所有写入操作".into(),
                requester: Some("ws1".into()),
                source_agent: Some("ws1".into()),
                source_call_id: Some("call-7".into()),
                allow_always_offered: true,
                mandatory: false,
                questions: None,
            },
        };
        let wire = serde_json::to_value(&entry).unwrap();
        assert_eq!(wire["conversationId"], "conv-1");
        assert_eq!(wire["promptId"], "prompt-1");
        assert_eq!(wire["toolName"], "write");
        assert_eq!(wire["sourceAgent"], "ws1");
        assert_eq!(wire["sourceCallId"], "call-7");
        assert_eq!(wire["allowAlwaysOffered"], true);
        assert!(wire.get("prompt").is_none(), "the card must not be wrapped once more: {wire}");
    }
}

#[cfg(not(test))]
#[tauri::command]
async fn save_search_api_key(
    state: State<'_, AppState>,
    provider_kind: String,
    slot: String,
    api_key: String,
) -> Result<ApiKeyStatus, String> {
    let state = state.inner().clone();
    tauri::async_runtime::spawn_blocking(move || {
        let _guard = state
            .storage_lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let api_key = zeroize::Zeroizing::new(api_key);
        web_search::save_provider_api_key(&provider_kind, &slot, &api_key)
    })
    .await
    .map_err(|error| {
        ui_text!(
            "保存搜索提供商 API Key 的后台任务失败: {error}",
            "Saving the search provider's API key failed: {error}"
        )
    })?
}

#[cfg(not(test))]
#[tauri::command]
async fn get_search_key_status(
    state: State<'_, AppState>,
    provider_kind: String,
    slot: String,
) -> Result<ApiKeyStatus, String> {
    let state = state.inner().clone();
    tauri::async_runtime::spawn_blocking(move || {
        let _guard = state
            .storage_lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        web_search::get_provider_key_status(&provider_kind, &slot)
    })
    .await
    .map_err(|error| {
        ui_text!(
            "读取搜索提供商 API Key 状态的后台任务失败: {error}",
            "Reading whether the search provider has an API key failed: {error}"
        )
    })?
}

#[cfg(not(test))]
#[tauri::command]
async fn reveal_search_api_key(
    state: State<'_, AppState>,
    provider_kind: String,
    slot: String,
) -> Result<String, String> {
    let state = state.inner().clone();
    tauri::async_runtime::spawn_blocking(move || {
        let _guard = state
            .storage_lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let _prompt = api::allow_credential_prompt();
        web_search::reveal_provider_api_key(&provider_kind, &slot)
    })
    .await
    .map_err(|error| {
        ui_text!(
            "读取搜索提供商 API Key 的后台任务失败: {error}",
            "Reading the search provider's API key failed: {error}"
        )
    })?
}

#[cfg(not(test))]
#[tauri::command]
async fn delete_search_api_key(
    state: State<'_, AppState>,
    provider_kind: String,
    slot: String,
) -> Result<ApiKeyStatus, String> {
    let state = state.inner().clone();
    tauri::async_runtime::spawn_blocking(move || {
        let _guard = state
            .storage_lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        web_search::delete_provider_api_key(&provider_kind, &slot)
    })
    .await
    .map_err(|error| {
        ui_text!(
            "删除搜索提供商 API Key 的后台任务失败: {error}",
            "Deleting the search provider's API key failed: {error}"
        )
    })?
}

#[cfg(not(test))]
#[tauri::command]
async fn save_api_key(
    app: AppHandle,
    state: State<'_, AppState>,
    provider: ApiProvider,
    api_key: String,
) -> Result<ApiKeyStatus, String> {
    let state = state.inner().clone();
    tauri::async_runtime::spawn_blocking(move || {
        let _guard = state
            .storage_lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let document = state.document_store.read(&document_path(&app)?)?;
        // Providers must already be persisted because their ID hashes the
        // credential binding; otherwise the encrypted entry would be orphaned.
        let stored = document
            .assets
            .api_providers
            .iter()
            .find(|stored| stored.id == provider.id)
            .ok_or_else(|| provider_not_saved(&provider.id))?;
        api::refuse_api_key_command(stored.family, api::ApiKeyCommand::Save)?;
        api::save_api_key(&stored.id, &api_key)
    })
    .await
    .map_err(|error| {
        ui_text!(
            "保存 API Key 的后台任务失败: {error}",
            "Saving the API key failed: {error}"
        )
    })?
}

#[cfg(not(test))]
#[tauri::command]
async fn reveal_api_key(
    app: AppHandle,
    state: State<'_, AppState>,
    provider: ApiProvider,
) -> Result<Option<String>, String> {
    let state = state.inner().clone();
    tauri::async_runtime::spawn_blocking(move || {
        let _guard = state
            .storage_lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let document = state.document_store.read(&document_path(&app)?)?;
        let stored = document
            .assets
            .api_providers
            .iter()
            .find(|stored| stored.id == provider.id)
            .ok_or_else(|| provider_not_saved(&provider.id))?;
        api::refuse_api_key_command(stored.family, api::ApiKeyCommand::Reveal)?;
        let _prompt = api::allow_credential_prompt();
        api::stored_api_key(&stored.id)
    })
    .await
    .map_err(|error| {
        ui_text!(
            "读取 API Key 的后台任务失败: {error}",
            "Reading the API key failed: {error}"
        )
    })?
}

#[cfg(not(test))]
#[tauri::command]
async fn delete_api_key(
    app: AppHandle,
    state: State<'_, AppState>,
    provider: ApiProvider,
) -> Result<ApiKeyStatus, String> {
    let state = state.inner().clone();
    tauri::async_runtime::spawn_blocking(move || {
        let _guard = state
            .storage_lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let document = state.document_store.read(&document_path(&app)?)?;
        let stored = document
            .assets
            .api_providers
            .iter()
            .find(|stored| stored.id == provider.id)
            .ok_or_else(|| provider_not_saved(&provider.id))?;
        api::refuse_api_key_command(stored.family, api::ApiKeyCommand::Delete)?;
        api::delete_api_key(&stored.id)
    })
    .await
    .map_err(|error| {
        ui_text!(
            "删除 API Key 的后台任务失败: {error}",
            "Deleting the API key failed: {error}"
        )
    })?
}

/// A provider row the renderer named that the saved document does not have yet.
#[cfg(not(test))]
fn provider_not_saved(id: &str) -> String {
    ui_text!(
        "API 提供商 {id} 尚未保存",
        "Provider {id} has not been saved yet"
    )
}

/// The renderer's copy of a provider ran ahead of the saved one.
#[cfg(not(test))]
fn provider_not_yet_saved_as_shown() -> String {
    ui_text!(
        "提供商协议或 API 地址与后端已保存配置不一致；请等待设置保存后重试",
        "The provider's API format or address differs from what was saved; wait for the settings to save and try again"
    )
}

/// The persisted Codex row for an OAuth command. Destination and credential
/// identity come from the saved document, never from renderer values, and a
/// non-Codex row is refused before any token or listener is touched.
#[cfg(not(test))]
fn trusted_codex_provider(
    app: &AppHandle,
    state: &State<'_, AppState>,
    requested: &ApiProvider,
) -> Result<ApiProvider, String> {
    let provider = trusted_provider(app, state, requested)?;
    if provider.family != crate::model::ProviderFamily::OpenaiCodex {
        let name = &provider.name;
        return Err(ui_text!(
            "提供商 {name} 不是 OpenAI Codex，不能用 ChatGPT 登录",
            "Provider {name} is not OpenAI Codex and cannot sign in with ChatGPT"
        ));
    }
    Ok(provider)
}

/// Run the browser sign-in for the built-in Codex row. Resolves when the
/// loopback callback completed, the user cancelled, or the ten-minute wait
/// expired; the renderer meanwhile keeps its own "signing in" state.
#[cfg(not(test))]
#[tauri::command]
async fn codex_oauth_sign_in(
    app: AppHandle,
    state: State<'_, AppState>,
    provider: ApiProvider,
) -> Result<codex_oauth::CodexOauthStatus, String> {
    let provider = trusted_codex_provider(&app, &state, &provider)?;
    tauri::async_runtime::spawn_blocking(move || {
        codex_oauth::host().sign_in(&provider.id, &|url: &str| {
            external_open::open_in_default_browser(url)
        })
    })
    .await
    .map_err(|error| {
        ui_text!(
            "ChatGPT 登录的后台任务失败: {error}",
            "Signing in with ChatGPT failed: {error}"
        )
    })?
}

#[cfg(not(test))]
#[tauri::command]
async fn codex_oauth_cancel_sign_in(
    app: AppHandle,
    state: State<'_, AppState>,
    provider: ApiProvider,
) -> Result<(), String> {
    let provider = trusted_codex_provider(&app, &state, &provider)?;
    codex_oauth::host().cancel_sign_in(&provider.id)
}

#[cfg(not(test))]
#[tauri::command]
async fn codex_oauth_status(
    app: AppHandle,
    state: State<'_, AppState>,
    provider: ApiProvider,
) -> Result<codex_oauth::CodexOauthStatus, String> {
    let provider = trusted_codex_provider(&app, &state, &provider)?;
    tauri::async_runtime::spawn_blocking(move || codex_oauth::host().status(&provider.id))
        .await
        .map_err(|error| {
            ui_text!(
                "读取 ChatGPT 登录状态的后台任务失败: {error}",
                "Reading the ChatGPT sign-in failed: {error}"
            )
        })?
}

#[cfg(not(test))]
#[tauri::command]
async fn codex_oauth_sign_out(
    app: AppHandle,
    state: State<'_, AppState>,
    provider: ApiProvider,
) -> Result<codex_oauth::CodexOauthStatus, String> {
    let provider = trusted_codex_provider(&app, &state, &provider)?;
    tauri::async_runtime::spawn_blocking(move || codex_oauth::host().sign_out(&provider.id))
        .await
        .map_err(|error| {
            ui_text!(
                "退出 ChatGPT 登录的后台任务失败: {error}",
                "Signing out of ChatGPT failed: {error}"
            )
        })?
}

/// The persisted Claude Agent row for a login command. Same rule as the Codex
/// pair: the family comes from the saved document, so a renderer row cannot make
/// an arbitrary provider claim a Claude Code login. The executable is no longer
/// part of that question — the host finds it — but the check still keeps the
/// two commands answering only for a genuine Claude Agent row.
#[cfg(not(test))]
fn trusted_claude_agent_provider(
    app: &AppHandle,
    state: &State<'_, AppState>,
    requested: &ApiProvider,
) -> Result<ApiProvider, String> {
    let provider = trusted_provider(app, state, requested)?;
    if provider.family != crate::model::ProviderFamily::ClaudeAgent {
        let name = &provider.name;
        return Err(ui_text!(
            "提供商 {name} 不是 Claude Agent，没有本机 Claude Code 登录",
            "Provider {name} is not Claude Agent and has no Claude Code sign-in"
        ));
    }
    Ok(provider)
}

#[cfg(not(test))]
#[tauri::command]
async fn claude_agent_login_status(
    app: AppHandle,
    state: State<'_, AppState>,
    provider: ApiProvider,
) -> Result<aisdk::agent::ClaudeAgentLoginStatus, String> {
    let provider = trusted_claude_agent_provider(&app, &state, &provider)?;
    // The host finds the executable, so the row contributes nothing but the
    // family check above. Checked with the server, because the stored login is
    // not proof it still works. With no CLI this fails with the message that
    // says what to do about it.
    drop(provider);
    tauri::async_runtime::spawn_blocking(aisdk::agent::checked_login_status)
        .await
        .map_err(|error| {
            ui_text!(
                "读取 Claude Code 登录状态的后台任务失败: {error}",
                "Reading Claude Code's sign-in failed: {error}"
            )
        })?
}

/// When the Claude Code login is first checked after Korat starts, and how
/// often after that. Claude Code renews its access token, which lasts hours,
/// only on a request of its own; this has it renew one about to lapse while
/// Korat sits idle, so the refresh token never runs out unused.
#[cfg(not(test))]
const CLAUDE_AGENT_KEEPALIVE_FIRST: Duration = Duration::from_secs(60);
#[cfg(not(test))]
const CLAUDE_AGENT_KEEPALIVE_PERIOD: Duration = Duration::from_secs(60 * 60);

/// Keeps the user's Claude Code login alive for as long as Korat runs and has
/// an enabled Claude Agent provider ([`aisdk::agent::keep_login_alive`], which
/// passes quietly while there is no usable Claude Code).
#[cfg(not(test))]
fn start_claude_agent_login_keepalive(app: &AppHandle) {
    let app = app.clone();
    let started = std::thread::Builder::new()
        .name("claude-agent-login".into())
        .spawn(move || {
            std::thread::sleep(CLAUDE_AGENT_KEEPALIVE_FIRST);
            loop {
                if claude_agent_provider_enabled(&app) {
                    if let Err(error) = aisdk::agent::keep_login_alive() {
                        eprintln!("[claude-agent] keeping the sign-in alive failed: {error}");
                    }
                }
                std::thread::sleep(CLAUDE_AGENT_KEEPALIVE_PERIOD);
            }
        });
    if let Err(error) = started {
        eprintln!("[claude-agent] cannot start the sign-in keep-alive: {error}");
    }
}

#[cfg(not(test))]
fn claude_agent_provider_enabled(app: &AppHandle) -> bool {
    let state = app.state::<AppState>();
    let Ok(path) = document_path(app) else {
        return false;
    };
    state.document_store.current_snapshot(&path).is_ok_and(|document| {
        document.assets.api_providers.iter().any(|provider| {
            provider.enabled && provider.family == crate::model::ProviderFamily::ClaudeAgent
        })
    })
}

/// Open a terminal running `claude auth login`. Resolves as soon as the terminal
/// starts: the exchange happens in the CLI, and the renderer learns the outcome
/// by re-reading the status.
#[cfg(not(test))]
#[tauri::command]
async fn claude_agent_open_login(
    app: AppHandle,
    state: State<'_, AppState>,
    provider: ApiProvider,
) -> Result<(), String> {
    let provider = trusted_claude_agent_provider(&app, &state, &provider)?;
    drop(provider);
    tauri::async_runtime::spawn_blocking(aisdk::agent::open_login)
        .await
        .map_err(|error| {
            ui_text!(
                "打开 Claude Code 登录的后台任务失败: {error}",
                "Opening Claude Code's sign-in failed: {error}"
            )
        })?
}

/// The user's `claude` as the provider page shows it, looked up afresh: installing
/// or updating it and pressing Re-check is all it takes.
#[cfg(not(test))]
#[tauri::command]
async fn claude_agent_cli_status() -> Result<aisdk::agent::cli::ClaudeCliStatus, String> {
    tauri::async_runtime::spawn_blocking(aisdk::agent::cli::status)
        .await
        .map_err(|error| {
            ui_text!(
                "查找 Claude Code 的后台任务失败: {error}",
                "Looking for Claude Code failed: {error}"
            )
        })
}

#[cfg(not(test))]
#[tauri::command]
async fn fetch_models(
    app: AppHandle,
    state: State<'_, AppState>,
    provider: ApiProvider,
) -> Result<Vec<ModelProfile>, String> {
    let provider = trusted_provider(&app, &state, &provider)?;
    tauri::async_runtime::spawn_blocking(move || api::fetch_models(&provider))
        .await
        .map_err(|error| {
            ui_text!(
                "获取模型列表的后台任务失败: {error}",
                "Fetching the model list failed: {error}"
            )
        })?
}

#[cfg(not(test))]
#[tauri::command]
async fn run_model(
    app: AppHandle,
    state: State<'_, AppState>,
    request: RunModelRequest,
    request_id: String,
    on_event: Channel<ModelStreamEvent>,
    fork_prompt_context_id: Option<String>,
    compact_now: Option<bool>,
) -> Result<RunModelResponse, String> {
    if request_id.is_empty() || request_id.len() > 128 || request_id.chars().any(char::is_control) {
        return Err("The model run ID is invalid".into());
    }
    let fork_store = conversations::store(&document_path(&app)?)?;
    let operation = state.begin_operation()?;
    let (cancellation, steer_inbox) =
        state.begin_model_run(&request_id, &request.conversation_id)?;
    // Recheck task wake-ups on every exit path. A task that settles during
    // registration must be delivered either by the active round or this recheck.
    let wake_conversation_id = request.conversation_id.clone();
    let mut request = match trusted_run_request(&app, &state, &request_id, request) {
        Ok(request) => request,
        Err(error) => {
            state.finish_model_run(&request_id, &cancellation);
            state.recheck_task_wake(&wake_conversation_id);
            return Err(error);
        }
    };
    request = match attach_remote_memory(request).await {
        Ok(request) => request,
        Err(error) => {
            state.finish_model_run(&request_id, &cancellation);
            state.recheck_task_wake(&wake_conversation_id);
            return Err(error);
        }
    };
    request.steer_mailbox = agents::AgentMailboxHandle(Some(steer_inbox));
    // The user's "compact now": the run compacts at its first boundary and
    // ends there (`native_compaction.rs`).
    request.compact_now = compact_now.unwrap_or(false);
    // Carry this run's cancellation flag after trusted reconstruction because
    // serde-skipped fields are rebuilt by value. Settlement and sync legs must
    // observe this flag, not a conversation-level current-run lookup.
    request.run_cancel = crate::cancel::CancelSignal::from_flag(cancellation.clone());
    if let Err(error) = confirm_run_hooks(&app, &request).await {
        let cleanup = state.finish_model_run_checked(&request_id, &cancellation);
        state.recheck_task_wake(&wake_conversation_id);
        return Err(match cleanup {
            Ok(()) => error,
            Err(cleanup_error) => {
                format!("{error}; the cleanup of the model run's turn could not be confirmed either: {cleanup_error}")
            }
        });
    }
    // Native dialogs do not observe cancellation. Exit immediately after they
    // close if the user stopped the run while one was open.
    if cancellation.load(std::sync::atomic::Ordering::Acquire) {
        let cleanup = state.finish_model_run_checked(&request_id, &cancellation);
        state.recheck_task_wake(&wake_conversation_id);
        let error = "The model run was stopped".to_owned();
        return Err(match cleanup {
            Ok(()) => error,
            Err(cleanup_error) => {
                format!("{error}; the cleanup of the model run's turn could not be confirmed either: {cleanup_error}")
            }
        });
    }
    // The host owns runs from here: buffer events in the hub and deliver them to
    // the current subscriber when possible. A reloaded renderer reattaches and
    // replays the buffer.
    let attach_request = serde_json::to_value(&request)
        .map_err(|error| format!("Could not serialize a copy of the run request: {error}"))?;
    let acceptance = fork_store.accept_fork_start(
        &request.conversation_id,
        fork_prompt_context_id.as_deref(),
        || {
            let initial_subscriber = on_event.clone();
            state.run_streams().begin(
                &request.conversation_id,
                &request_id,
                attach_request,
                Box::new(move |event| {
                    initial_subscriber
                        .send(event)
                        .map_err(|error| format!("The model stream channel is closed: {error}"))
                }),
            );
        },
    );
    if let Err(error) = acceptance {
        state
            .run_streams()
            .discard(&request.conversation_id, &request_id);
        state.finish_model_run(&request_id, &cancellation);
        state.recheck_task_wake(&wake_conversation_id);
        return Err(error);
    }
    if let Ok(settings) = current_global_settings(&app, &state) {
        helper_model::uses::on_run_started(
            &state,
            Path::new(&request.app_data_path),
            &request.conversation_id,
            &request.contexts,
            &settings,
        );
    }
    let settle_conversation_id = request.conversation_id.clone();
    let state = state.inner().clone();
    // Task workers publish through the conversation-level surface. It publishes
    // only while a run is unsettled and must never fail when subscribers disconnect.
    // Each new run replaces the registration with current safety and workspace data.
    //
    // Keep approval behavior in `api::session_task_approval`, the shared command
    // and test implementation; this function is excluded from test builds.

    // The level this run executes under, from here on. A renderer settings
    // write moves it, mid-turn included; every gate after this point reads the
    // cell rather than the snapshot `trusted_run_request` took.
    let live_security_level =
        state.live_security_level_for_run(&request.conversation_id, request.security_level);
    request.live_security_level = Some(Arc::clone(&live_security_level));
    let surface_approve = api::session_task_approval(
        &state,
        request.conversation_id.clone(),
        Arc::clone(&live_security_level),
        request.app_data_path.clone(),
        request.additional_directories.clone(),
        request.workspaces.clone(),
    );
    let surface_sink: Arc<api::OwnedModelEventSink> = {
        let sink_state = state.clone();
        let sink_conversation_id = request.conversation_id.clone();
        let sink_run_scope = request.request_id.clone();
        Arc::new(move |event: ModelStreamEvent| {
            let event =
                api::stamp_announced_context_id(event, &sink_conversation_id, &sink_run_scope);
            api::publish_task_surface_event(&sink_state, &sink_conversation_id, event);
            Ok(())
        })
    };
    state.register_task_surface(
        &request.conversation_id,
        Arc::new(crate::state::TaskSurface {
            sink: surface_sink,
            approve: Arc::clone(&surface_approve),
        }),
    );
    // Pass this run's cancellation flag to the approval callback. It must not
    // resolve cancellation by looking up the conversation's current run.
    let run_approve: Arc<api::OwnedDangerousToolApproval> = {
        let surface_approve = Arc::clone(&surface_approve);
        let approve_cancellation = cancellation.clone();
        Arc::new(move |request, descriptor, requester| {
            surface_approve(request, descriptor, requester, Some(&approve_cancellation))
        })
    };
    let worker_state = state.clone();
    let worker_cancellation = cancellation.clone();
    let sink_conversation_id = request.conversation_id.clone();
    let sink_run_scope = request.request_id.clone();
    let sink_state = state.clone();
    let worker_result = tauri::async_runtime::spawn_blocking(move || {
        let _operation = operation;
        let event_sink = move |event: ModelStreamEvent| {
            if worker_cancellation.load(std::sync::atomic::Ordering::Acquire) {
                return Err("The model run was stopped".into());
            }
            // Stream parsers announce a call without knowing which
            // conversation they are streaming into, but the timeline id has to
            // be derived from it. Stamping the id here — the one place every
            // announcement passes through with the conversation in scope —
            // means the renderer's streaming row and the host's persisted card
            // carry the same id, instead of each side inventing one and
            // disagreeing at save time.
            let event =
                api::stamp_announced_context_id(event, &sink_conversation_id, &sink_run_scope);
            // Hub delivery failure means a subscriber disconnected; cancellation
            // is the only sink error that ends a turn.
            sink_state
                .run_streams()
                .publish(&sink_conversation_id, event);
            Ok(())
        };
        // The approval card rides past the cancellation check above rather
        // than the sink: a card must still be answerable once the sink starts
        // refusing, and the sink refuses as soon as the run is cancelling —
        // which is exactly when the outstanding card needs to be retracted.
        api::run_model(request, &worker_state, &event_sink, &*run_approve)
    })
    .await;
    let worker_result = match worker_result {
        Ok(result) => result,
        Err(error) => Err(format!("The background task of the model run failed: {error}")),
    };
    let cleanup_result = state.finish_model_run_checked(&request_id, &cancellation);
    let outcome = match (worker_result, cleanup_result) {
        (Ok(response), Ok(())) => Ok(response),
        (Err(error), Ok(())) => Err(error),
        (Ok(_), Err(cleanup_error)) => Err(cleanup_error),
        (Err(error), Err(cleanup_error)) => Err(format!(
            "{error}; the cleanup of the model run's turn could not be confirmed either: {cleanup_error}"
        )),
    };
    // Settle in the hub and broadcast `RunConcluded`. The invoking renderer and
    // reattached renderers consume the same idempotent settlement.
    state.run_streams().settle(
        &settle_conversation_id,
        &request_id,
        match &outcome {
            Ok(response) => crate::run_stream::RunSettlement::Completed(Box::new(response.clone())),
            Err(error) => crate::run_stream::RunSettlement::Failed(error.clone()),
        },
    );
    // Recheck after settlement: tasks completing after the final-round decision
    // cannot be delivered by that round. Early exits run the same recheck.
    state.recheck_task_wake(&settle_conversation_id);
    outcome
}

#[cfg(not(test))]
#[tauri::command]
fn cancel_model_run(state: State<'_, AppState>, request_id: String) -> Result<bool, String> {
    state.cancel_model_run(&request_id)
}

/// Cancels the current run by conversation identity. This remains valid after a
/// renderer reload and is idempotent.
#[cfg(not(test))]
#[tauri::command]
fn cancel_conversation_run(
    state: State<'_, AppState>,
    conversation_id: String,
) -> Result<bool, String> {
    state.cancel_conversation_model_run(&conversation_id)
}

/// IPC result for `attach_model_run`: `running` has replayed and attached the
/// stream, `finished` returns claimed settlement, and `none` has no resumable run.
#[derive(serde::Serialize)]
#[serde(
    rename_all = "camelCase",
    tag = "status",
    rename_all_fields = "camelCase"
)]
enum AttachRunResult {
    Running {
        request_id: String,
        request: serde_json::Value,
        dropped_events: u64,
    },
    Finished {
        request_id: String,
        request: serde_json::Value,
        settlement: RunSettlementPayload,
    },
    None,
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct RunSettlementPayload {
    #[serde(skip_serializing_if = "Option::is_none")]
    response: Option<Box<model::RunModelResponse>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
}

#[cfg(not(test))]
fn settlement_payload(settlement: run_stream::RunSettlement) -> RunSettlementPayload {
    match settlement {
        run_stream::RunSettlement::Completed(response) => RunSettlementPayload {
            response: Some(response),
            error: None,
        },
        run_stream::RunSettlement::Failed(error) => RunSettlementPayload {
            response: None,
            error: Some(error),
        },
    }
}

/// Takes over a conversation run stream by replaying buffered events and
/// installing `on_event` as the current subscriber. Finished runs return settlement.
#[cfg(not(test))]
#[tauri::command]
fn attach_model_run(
    state: State<'_, AppState>,
    conversation_id: String,
    on_event: Channel<ModelStreamEvent>,
) -> Result<AttachRunResult, String> {
    let outcome = state.run_streams().attach(
        &conversation_id,
        Box::new(move |event| {
            on_event
                .send(event)
                .map_err(|error| format!("The model stream channel is closed: {error}"))
        }),
    );
    Ok(match outcome {
        run_stream::AttachOutcome::Running {
            request_id,
            request,
            dropped_events,
        } => AttachRunResult::Running {
            request_id,
            request: *request,
            dropped_events,
        },
        run_stream::AttachOutcome::Finished {
            request_id,
            request,
            settlement,
        } => AttachRunResult::Finished {
            request_id,
            request: *request,
            settlement: settlement_payload(settlement),
        },
        run_stream::AttachOutcome::NotFound => AttachRunResult::None,
    })
}

/// Claims settlement announced by `RunConcluded`; only reattached runs need this
/// because the invoking renderer receives the same result from its promise.
#[cfg(not(test))]
#[tauri::command]
fn take_run_settlement(
    state: State<'_, AppState>,
    conversation_id: String,
) -> Result<Option<RunSettlementPayload>, String> {
    Ok(state
        .run_streams()
        .take_settlement(&conversation_id)
        .map(|(_, settlement)| settlement_payload(settlement)))
}

/// Stops a task, identified by subagent name, `workflow:<runId>`, or `shell:<id>`.
/// Tasks outlive model runs. A stopped task settles like any other terminal
/// result: it folds into the timeline and wakes an idle conversation, and its
/// result says the user closed it.
#[cfg(not(test))]
#[tauri::command]
fn stop_conversation_task(
    state: State<'_, AppState>,
    conversation_id: String,
    task: String,
) -> Result<bool, String> {
    // The same act the model's `task_stop` performs, so the two stops settle
    // alike; only the origin differs, and with it the sentence the result carries.
    let tasks = state.existing_conversation_tasks(&conversation_id);
    Ok(crate::agents::stop_task_by_address(
        tasks.as_ref().map(|tasks| &*tasks.pool),
        &state.shell_tasks,
        &conversation_id,
        &task,
        crate::agents::StopOrigin::User,
    ))
}

/// Restores level-triggered task wake-ups. `TaskSettled` is an edge event and
/// renderer reloads lose in-memory accounting, so scan deliverable results in
/// conversations without active runs.
#[cfg(not(test))]
#[tauri::command]
fn list_wake_pending_conversations(state: State<'_, AppState>) -> Result<Vec<String>, String> {
    Ok(state.wake_pending_conversations())
}

/// One approval card that is still waiting for an answer, addressed to the
/// conversation it belongs to.
#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PendingToolPromptEntry {
    pub conversation_id: String,
    #[serde(flatten)]
    pub prompt: tool_prompt::PendingToolPrompt,
}

/// Re-lists every unanswered approval card so a renderer that just started (or
/// just reloaded) can draw them again.
///
/// Cards raised inside a live run come back with that run's `attach` replay.
/// Cards raised by a background task do not: an S11 task can outlive every open
/// run stream, and the push event that first announced its card may already be
/// delivered. Re-listing prevents a worker from waiting behind an invisible card
/// until the 30-minute timeout.
#[cfg(not(test))]
#[tauri::command]
fn list_pending_tool_prompts(
    state: State<'_, AppState>,
) -> Result<Vec<PendingToolPromptEntry>, String> {
    Ok(state
        .tool_prompts()
        .all_pending_cards()
        .into_iter()
        .map(|(conversation_id, prompt)| PendingToolPromptEntry {
            conversation_id,
            prompt,
        })
        .collect())
}

/// Re-lists every open fork request so a renderer that just started (or just
/// reloaded) can draw the tray again. The push event that first announced a
/// card is long delivered by then, and the request does not die with any run.
#[cfg(not(test))]
#[tauri::command]
fn list_pending_fork_requests(
    state: State<'_, AppState>,
) -> Result<Vec<fork_requests::PendingForkRequest>, String> {
    Ok(state.fork_requests().pending_cards())
}

#[cfg(not(test))]
#[tauri::command]
fn list_pending_fork_starts(
    app: AppHandle,
) -> Result<Vec<conversation_store::PendingForkStart>, String> {
    conversations::store(&document_path(&app)?)?.pending_fork_starts()
}

/// Every answered fork request a conversation raised, oldest first, for the
/// task bar. The model never sees these: they are not tasks of the run.
#[cfg(not(test))]
#[tauri::command]
fn list_fork_decisions(
    app: AppHandle,
    conversation_id: String,
) -> Result<Vec<fork_requests::ForkDecisionRecord>, String> {
    conversations::store(&document_path(&app)?)?.fork_decisions(&conversation_id)
}

/// Answers one fork card. Approval creates the child conversation and returns
/// it; the `forkResolved` push event goes out on both answers so every surface
/// takes the card down, and it — not this return value — is what starts the
/// child's run and carries the decision the task bar records.
#[cfg(not(test))]
#[tauri::command]
fn resolve_fork_request(
    app: AppHandle,
    state: State<'_, AppState>,
    fork_id: String,
    approved: bool,
) -> Result<Option<Shared<Conversation>>, String> {
    let path = document_path(&app)?;
    fork_requests::resolve_fork_request(&state, &path, &fork_id, approved)
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct ResumableRunRow {
    conversation_id: String,
    request_id: String,
    running: bool,
}

/// Lists runs with live streams or unclaimed settlement so the renderer can
/// restore its streaming interface after startup or document loading.
#[cfg(not(test))]
#[tauri::command]
fn list_resumable_runs(state: State<'_, AppState>) -> Result<Vec<ResumableRunRow>, String> {
    Ok(state
        .run_streams()
        .list()
        .into_iter()
        .map(|run| ResumableRunRow {
            conversation_id: run.conversation_id,
            request_id: run.request_id,
            running: run.running,
        })
        .collect())
}

#[cfg(not(test))]
#[tauri::command]
fn steer_model_run(
    state: State<'_, AppState>,
    request_id: String,
    message_id: String,
    content: String,
    images: Option<Vec<model::ImageAttachment>>,
    files: Option<Vec<model::FileAttachment>>,
    created_at: String,
) -> Result<(), String> {
    state.steer_model_run(
        &request_id,
        message_id,
        content,
        images.unwrap_or_default(),
        files.unwrap_or_default(),
        created_at,
    )
}

#[cfg(not(test))]
#[tauri::command]
fn workflow_step_control(
    state: State<'_, AppState>,
    conversation_id: String,
    run_id: String,
    step_index: usize,
    action: String,
) -> Result<(), String> {
    if conversation_id.is_empty()
        || conversation_id.len() > 128
        || conversation_id.chars().any(char::is_control)
    {
        return Err(ui_text::pick("对话 ID 无效", "Invalid conversation ID").to_owned());
    }
    if run_id.is_empty() || run_id.len() > 128 || run_id.chars().any(char::is_control) {
        return Err(ui_text::pick("工作流运行 ID 无效", "Invalid workflow run ID").to_owned());
    }
    state.workflow_step_control(&conversation_id, &run_id, step_index, &action)
}

/// Fetches the complete record for an externalized workflow step on demand.
/// Timeline `workflow_step` contexts contain only previews and fingerprints;
/// missing files are a valid result when their conversation or record was removed.
#[cfg(not(test))]
#[tauri::command]
fn workflow_step_record(
    app: AppHandle,
    conversation_id: String,
    run_id: String,
    step_index: u32,
) -> Result<Option<serde_json::Value>, String> {
    let app_data = app
        .path()
        .app_data_dir()
        .map_err(|error| format!("Could not resolve the app data directory: {error}"))?;
    workflow_store::read_step_record(&app_data, &conversation_id, &run_id, step_index)
}

#[cfg(not(test))]
const BROWSER_RENDERER_MOUNT_ERROR: &str = "The browser page's write permission is invalid or has expired; wait for the interface to recover and try again";
#[cfg(not(test))]
const BROWSER_RENDERER_MOUNT_MAIN_LABEL: &str = "main";

#[cfg(not(test))]
const BROWSER_RENDERER_MOUNT_HEARTBEAT_TIMEOUT: Duration = Duration::from_secs(12);
#[cfg(not(test))]
const BROWSER_RENDERER_MOUNT_WATCHDOG_POLL: Duration = Duration::from_secs(4);
/// How long a launch that found the app-data lease taken keeps trying to either
/// wake the holder or take over its lease before reporting the conflict.
#[cfg(not(test))]
const PROCESS_LEASE_HANDOVER_WAIT: Duration = Duration::from_secs(5);

#[cfg(not(test))]
fn browser_renderer_mount_error(
    _error: browser_renderer_mount::BrowserRendererMountError,
) -> String {
    BROWSER_RENDERER_MOUNT_ERROR.to_owned()
}


#[cfg(not(test))]
fn with_validated_browser_renderer_mutation<T>(
    state: &AppState,
    renderer_mount_id: &str,
    renderer_mount_generation: u64,
    mutation: impl FnOnce() -> T,
) -> Result<T, String> {
    state
        .browser_renderer_mounts
        .with_validated_mutation(renderer_mount_id, renderer_mount_generation, mutation)
        .map_err(browser_renderer_mount_error)
}

#[cfg(not(test))]
fn hide_invalidated_browser_renderer_presentations(
    mounts: &browser_renderer_mount::BrowserRendererMountRegistry,
    browser: &browser::BrowserRuntime,
) -> Result<(), String> {
    // `latest_generation` may be zero before the first renderer lease. Zero is
    // still useful: it hides an unowned legacy/orphan presentation without
    // granting authority to any renderer.
    let hide_through_generation = mounts
        .latest_generation()
        .map_err(browser_renderer_mount_error)?;
    browser.fail_safe_hide_renderer_presentations_through(hide_through_generation)?;

    while let Some(action) = mounts
        .pending_presentation_orphan_action()
        .map_err(browser_renderer_mount_error)?
    {
        if action.hide_through_generation > hide_through_generation {
            break;
        }
        mounts
            .acknowledge_presentation_orphan_action(action.hide_through_generation)
            .map_err(browser_renderer_mount_error)?;
    }
    Ok(())
}

/// Re-runs the presentation fail-safe for an invalidation that landed while a
/// renderer-origin mutation authorized by the invalidated mount was still
/// running.
///
/// The registry lock is no longer held across those mutations (it cannot be —
/// they wait on the main thread, which also takes that lock), so a mutation may
/// bind a native presentation just after the invalidating fail-safe ran. This
/// closes that window once the mutation settles.
#[cfg(not(test))]
fn settle_browser_renderer_presentation_fence(
    mounts: &browser_renderer_mount::BrowserRendererMountRegistry,
    browser: &browser::BrowserRuntime,
) {
    match mounts.take_settled_presentation_fence() {
        Ok(false) => {}
        Ok(true) => {
            if let Err(error) = hide_invalidated_browser_renderer_presentations(mounts, browser) {
                eprintln!(
                    "The delayed presentation fail-safe after a lost browser renderer mount failed: {error}"
                );
                // The fence is still owed. Put it back so the watchdog retries
                // instead of leaving an orphaned presentation visible.
                if mounts.mark_presentation_fence_dirty().is_err() {
                    eprintln!("Could not register the pending browser presentation fail-safe again");
                }
            }
        }
        Err(_) => eprintln!("Could not read the presentation fail-safe state of the browser renderer mount"),
    }
}

#[cfg(not(test))]
fn start_browser_renderer_mount_watchdog(state: &AppState) -> Result<(), String> {
    let mounts = Arc::downgrade(&state.browser_renderer_mounts);
    let browser = state.browser.clone();
    std::thread::Builder::new()
        .name("korat-browser-renderer-mount-watchdog".to_owned())
        .spawn(move || loop {
            std::thread::sleep(BROWSER_RENDERER_MOUNT_WATCHDOG_POLL);
            let Some(mounts) = mounts.upgrade() else {
                break;
            };
            match mounts.invalidate_stale_mount(BROWSER_RENDERER_MOUNT_HEARTBEAT_TIMEOUT) {
                Ok(true) => {
                    if let Err(error) =
                        hide_invalidated_browser_renderer_presentations(&mounts, &browser)
                    {
                        eprintln!(
                            "The presentation fail-safe after a lost browser renderer heartbeat failed: {error}"
                        );
                    }
                }
                Ok(false) => {}
                Err(_) => {
                    eprintln!("The browser renderer heartbeat monitor could not read the lease state");
                    break;
                }
            }
            // Backstop for any invalidation that raced an in-flight mutation.
            // `browser_open` settles its own fence immediately; this covers the
            // rest within one poll.
            settle_browser_renderer_presentation_fence(&mounts, &browser);
        })
        .map(|_| ())
        .map_err(|error| format!("Could not start the browser renderer heartbeat monitor: {error}"))
}

#[cfg(not(test))]
fn image_attachment_store(
    app: &AppHandle,
) -> Result<image_attachments::ImageAttachmentStore, String> {
    let app_data = app
        .path()
        .app_data_dir()
        .map_err(|error| format!("Could not resolve the app data directory: {error}"))?;
    Ok(image_attachments::ImageAttachmentStore::new(&app_data))
}

#[cfg(not(test))]
fn reconcile_image_attachments_on_startup(app: &AppHandle) -> Result<(), String> {
    let state = app.state::<AppState>();
    let _guard = state
        .storage_lock
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let path = document_path(app)?;
    let app_data = path
        .parent()
        .ok_or_else(|| "The data document has no parent app data directory".to_owned())?;
    let image_store = image_attachments::ImageAttachmentStore::new(app_data);
    let file_store = file_attachments::FileAttachmentStore::new(app_data);
    // Reconcile stale pending bodies before loading or starting any run; otherwise
    // newly created streaming rows could be misclassified as interrupted.
    match conversation_store::store_for(&path) {
        Ok(store) => match store.reconcile_streaming() {
            Ok(0) => {}
            Ok(count) => eprintln!("Marked {count} contents cut off in the last session as interrupted"),
            Err(error) => eprintln!("Could not reclaim unsettled contents: {error}"),
        },
        Err(error) => eprintln!("The conversation store is unavailable: {error}"),
    }
    if let Err(error) = state.shell_tasks.install_store(app_data) {
        use tauri_plugin_dialog::DialogExt;
        app.dialog()
            .message(ui_text!("命令历史加载失败；原始记录未清空。\n\n{error}", "Shell history could not be loaded; existing records were not cleared.\n\n{error}"))
            .title(ui_text::pick("Korat — 历史恢复失败", "Korat — History recovery failed"))
            .kind(tauri_plugin_dialog::MessageDialogKind::Error)
            .blocking_show();
        return Err(error);
    }
    state
        .document_store
        .initialize_with_startup_reconciliation(&path, |document, body_refs| {
            state.shell_tasks.try_forget_missing(
                document
                    .workspaces
                    .iter()
                    .flat_map(|workspace| workspace.conversations.iter())
                    .map(|conversation| conversation.id.as_str()),
            )?;
            // This is the pass that physically deletes, so template bodies —
            // the references no document carries — must be in hand before it
            // runs. Unreadable means skip, not "nothing is referenced".
            match conversations::template_image_ids(&path) {
                Err(error) => {
                    eprintln!("Could not read the images templates refer to at startup; no image attachments are reclaimed this time: {error}");
                }
                Ok(pinned) => {
                    let mut referenced = body_refs.image_ids(document);
                    referenced.extend(pinned);
                    if let Err(error) = image_store.reconcile_startup_referenced(&referenced) {
                        // Attachment cleanup is recoverable; startup continues and the
                        // reconciliation retries on the next launch.
                        eprintln!("Could not reclaim image attachments at startup; retrying on the next start: {error}");
                    }
                }
            }
            match conversations::template_file_ids(&path) {
                Err(error) => {
                    eprintln!("Could not read the files templates refer to at startup; no file attachments are reclaimed this time: {error}");
                }
                Ok(pinned) => {
                    let mut referenced = body_refs.file_ids(document);
                    referenced.extend(pinned);
                    if let Err(error) = file_store.reconcile_startup_referenced(&referenced) {
                        eprintln!("Could not reclaim file attachments at startup; retrying on the next start: {error}");
                    }
                }
            }
            // Normal deletion occurs in the save transaction; remove only
            // orphaned workflow directories left by an interrupted deletion.
            let reaped = workflow_store::reap_conversation_orphans(app_data, document);
            if reaped > 0 {
                eprintln!("Cleaned up {reaped} orphaned workflow run directories");
            }
            // Claim manifests left in `running` state as interrupted. Deliver
            // their notices at the conversation's next run boundary; manifest
            // state preserves both claim and delivery across another crash.
            let interrupted = workflow_store::sweep_interrupted_runs(app_data, document);
            if !interrupted.is_empty() {
                eprintln!(
                    "Found {} workflow runs interrupted when the app exited; queued their recovery notices",
                    interrupted.len()
                );
                state.seed_workflow_restart_notices(interrupted);
            }
            // Subagents whose worker died with the previous process before their result
            // reached the model: tell it at the conversation's next run boundary, the same
            // way. Their ledger entries stay until that delivery is confirmed.
            //
            // One whose final reply the history holds had finished: the reply goes
            // back on its card now, before anything reads the conversation, and reaches the
            // model as its completed result at the next run — without waking it.
            let mut lost = subagent_ledger::sweep_lost_subagents(app_data, document);
            if !lost.is_empty() {
                let ledger = conversation_store::store_for(&path).ok();
                let mut recovered = 0usize;
                for agent in &mut lost {
                    let Some(store) = ledger.as_deref() else {
                        break;
                    };
                    agent.recovered = subagent_ledger::recover_final_reply(store, agent);
                    if agent.recovered.is_some() {
                        recovered += 1;
                        if !api::reattach_recovered_subagent(store, agent) {
                            eprintln!(
                                "The final reply of subagent {} was recovered but could not be written back to its card",
                                agent.name
                            );
                        }
                    }
                }
                eprintln!(
                    "Found {} subagents that had not delivered their results when the app exited ({recovered} had finished and their final replies were attached); queued their delivery",
                    lost.len()
                );
                state.seed_subagent_restart_notices(lost);
            }
            Ok(())
        })?;
    Ok(())
}

/// Stores a picture attached to a message, shrunk the way Claude Code shrinks
/// a prompt image (`image_attachments::ImageAttachmentStore::import_compressed`).
///
/// Decoding up to 64 megapixels and a JPEG quality search run on a blocking
/// worker rather than on the thread the window's event loop lives on.
#[cfg(not(test))]
#[tauri::command]
async fn image_attachment_upload(
    app: AppHandle,
    name: String,
    data: String,
) -> Result<model::ImageAttachment, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let max_encoded = image_attachments::MAX_IMAGE_UPLOAD_BYTES
            .saturating_mul(4)
            .div_ceil(3)
            .saturating_add(4);
        if data.len() > max_encoded {
            return Err(ui_text!(
                "图片 base64 超过 {} MiB 原始字节限制",
                "The image exceeds the limit of {} MiB",
                image_attachments::MAX_IMAGE_UPLOAD_BYTES / 1024 / 1024
            ));
        }
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(data.as_bytes())
            .map_err(|error| format!("The image's base64 is invalid: {error}"))?;
        image_attachment_store(&app)?.import_compressed(&name, &bytes)
    })
    .await
    .map_err(|error| format!("The image upload task failed: {error}"))?
}

/// An image attachment's full bytes, for the viewer: low-priority data in the
/// shared memory pool. Verifying the digest and decoding runs on a blocking
/// worker, off the window's event loop.
#[cfg(not(test))]
#[tauri::command]
async fn image_attachment_data(app: AppHandle, image_id: String) -> Result<String, String> {
    tauri::async_runtime::spawn_blocking(move || {
        image_attachment_store(&app)?
            .pooled_data_url_by_id(&image_id)
            .map(|url| (*url).clone())
    })
    .await
    .map_err(|error| format!("The image read task failed: {error}"))?
}

/// The small picture an image's timeline chip shows: high-priority data in the
/// shared memory pool, made and stored on first request.
#[cfg(not(test))]
#[tauri::command]
async fn image_attachment_thumbnail(app: AppHandle, image_id: String) -> Result<String, String> {
    tauri::async_runtime::spawn_blocking(move || {
        image_attachment_store(&app)?
            .pooled_thumbnail_data_url_by_id(&image_id)
            .map(|url| (*url).clone())
    })
    .await
    .map_err(|error| format!("The thumbnail read task failed: {error}"))?
}

#[cfg(not(test))]
fn file_attachment_store(app: &AppHandle) -> Result<file_attachments::FileAttachmentStore, String> {
    let app_data = app
        .path()
        .app_data_dir()
        .map_err(|error| format!("Could not resolve the app data directory: {error}"))?;
    Ok(file_attachments::FileAttachmentStore::new(&app_data))
}

/// Stores a non-image attachment. `format` is `text` or `pdf`; a PDF also
/// carries the text the renderer extracted from it and its page count.
///
/// Decoding, hashing and writing up to 10 MiB runs on a blocking worker rather
/// than on the thread the window's event loop lives on.
#[cfg(not(test))]
#[tauri::command]
async fn file_attachment_upload(
    app: AppHandle,
    name: String,
    data: String,
    format: String,
    text: Option<String>,
    pages: Option<u32>,
) -> Result<model::FileAttachment, String> {
    tauri::async_runtime::spawn_blocking(move || {
        import_file_attachment(&app, &name, &data, &format, text.as_deref(), pages)
    })
    .await
    .map_err(|error| format!("The attachment upload task failed: {error}"))?
}

#[cfg(not(test))]
fn import_file_attachment(
    app: &AppHandle,
    name: &str,
    data: &str,
    format: &str,
    text: Option<&str>,
    pages: Option<u32>,
) -> Result<model::FileAttachment, String> {
    let format = match format {
        "text" => model::FileAttachmentFormat::Text,
        "pdf" => model::FileAttachmentFormat::Pdf,
        other => return Err(format!("Unsupported attachment format: {other}")),
    };
    // Bound the encoded form before decoding: the PDF limit is the larger of
    // the two, and `import` applies the per-format one.
    let max_encoded = file_attachments::MAX_FILE_ATTACHMENT_PDF_BYTES
        .saturating_mul(4)
        .div_ceil(3)
        .saturating_add(4);
    if data.len() > max_encoded {
        return Err(ui_text!(
            "附件 base64 超过 {} MiB 原始字节限制",
            "The attachment exceeds the limit of {} MiB",
            file_attachments::MAX_FILE_ATTACHMENT_PDF_BYTES / 1024 / 1024
        ));
    }
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(data.as_bytes())
        .map_err(|error| format!("The attachment's base64 is invalid: {error}"))?;
    file_attachment_store(app)?.import(name, &bytes, format, text, pages)
}

#[cfg(not(test))]
#[tauri::command]
async fn file_attachment_data(app: AppHandle, file_id: String) -> Result<String, String> {
    tauri::async_runtime::spawn_blocking(move || {
        file_attachment_store(&app)?
            .pooled_data_url_by_id(&file_id)
            .map(|url| (*url).clone())
    })
    .await
    .map_err(|error| format!("The attachment read task failed: {error}"))?
}

/// Classifies paths of the drag currently over the main window. Only paths the
/// window itself reported for that drag are answered.
#[cfg(not(test))]
#[tauri::command]
fn dropped_paths_probe(
    state: State<'_, AppState>,
    paths: Vec<String>,
) -> Result<Vec<dropped_files::DroppedPathProbe>, String> {
    dropped_files::probe_paths(&state.drag_drop, &paths)
}

/// Reads one file of the last drop onto the main window, off the event loop's thread.
#[cfg(not(test))]
#[tauri::command]
async fn dropped_file_read(
    app: AppHandle,
    path: String,
) -> Result<dropped_files::DroppedFile, String> {
    tauri::async_runtime::spawn_blocking(move || {
        dropped_files::read_dropped(&app.state::<AppState>().drag_drop, &path)
    })
    .await
    .map_err(|error| format!("The task that reads a dropped file failed: {error}"))?
}

/// Site icon for one web-search source, as a `data:` URL.
///
/// The renderer cannot fetch it itself — the CSP allows `img-src 'self' data:`
/// and no outbound `connect-src` — so the host does it. Returning `None` rather
/// than an error is the point: a site without a usable icon is ordinary, and the
/// card draws a lettered placeholder instead.
///
/// The renderer passes a source URL rather than a bare host so it cannot name a
/// fetch target of its own; only the host part is used, and only for a public
/// name.
#[cfg(not(test))]
#[tauri::command]
async fn web_source_icon(app: AppHandle, url: String) -> Result<Option<String>, String> {
    let Some(host) = favicon::icon_host(&url) else {
        return Ok(None);
    };
    let app_data = app
        .path()
        .app_data_dir()
        .map_err(|error| format!("Could not resolve the app data directory: {error}"))?;
    // Blocking network and disk work; keep it off the async runtime's threads.
    tauri::async_runtime::spawn_blocking(move || favicon::site_icon(&app_data, &host))
        .await
        .map_err(|error| format!("The site icon lookup failed: {error}"))
}

#[cfg(not(test))]
#[tauri::command]
async fn browser_open(
    state: State<'_, AppState>,
    session_id: String,
    url: Option<String>,
    lifecycle_epoch: u64,
    renderer_mount_id: String,
    renderer_mount_generation: u64,
) -> Result<browser::BrowserStatus, String> {
    let runtime = state.browser.clone();
    let mounts = state.browser_renderer_mounts.clone();
    tauri::async_runtime::spawn_blocking(move || {
        let opened = mounts
            .with_validated_mutation(&renderer_mount_id, renderer_mount_generation, || {
                runtime.show_with_renderer_mount_intent(
                    &session_id,
                    url.as_deref(),
                    lifecycle_epoch,
                    renderer_mount_generation,
                )
            })
            .map_err(browser_renderer_mount_error);
        // Opening is the only renderer-origin mutation that binds a native
        // presentation to a mount generation, so it must not leave a visible
        // page behind if its mount was invalidated while the page was opening.
        settle_browser_renderer_presentation_fence(&mounts, &runtime);
        opened?
    })
    .await
    .map_err(|error| format!("The background task that opens the built-in browser failed: {error}"))?
}

#[cfg(not(test))]
#[tauri::command]
async fn browser_status(
    state: State<'_, AppState>,
    session_id: String,
    renderer_mount_id: String,
    renderer_mount_generation: u64,
) -> Result<browser::BrowserStatus, String> {
    // This is the most frequent browser command. Reading a status touches the
    // native page (url/size/scale), so it must not run on the main thread: a
    // synchronous command would spend main-thread time on every poll and would
    // queue behind whatever native work is in flight.
    let runtime = state.browser.clone();
    let mounts = state.browser_renderer_mounts.clone();
    tauri::async_runtime::spawn_blocking(move || {
        mounts
            .with_validated_mutation(&renderer_mount_id, renderer_mount_generation, || {
                runtime.status(&session_id)
            })
            .map_err(browser_renderer_mount_error)
    })
    .await
    .map_err(|error| format!("The background task that reads the built-in browser's state failed: {error}"))?
}

#[cfg(not(test))]
#[tauri::command]
async fn browser_set_panel_bounds(
    state: State<'_, AppState>,
    session_id: String,
    bounds: browser::BrowserPanelBounds,
    lifecycle_epoch: u64,
    renderer_mount_id: String,
    renderer_mount_generation: u64,
) -> Result<browser::BrowserStatus, String> {
    let runtime = state.browser.clone();
    let mounts = state.browser_renderer_mounts.clone();
    tauri::async_runtime::spawn_blocking(move || {
        mounts
            .with_validated_mutation(&renderer_mount_id, renderer_mount_generation, || {
                runtime.set_panel_bounds_with_renderer_mount_intent(
                    &session_id,
                    bounds,
                    lifecycle_epoch,
                    renderer_mount_generation,
                )
            })
            .map_err(browser_renderer_mount_error)?
    })
    .await
    .map_err(|error| format!("The background task that synchronizes the browser side panel's layout failed: {error}"))?
}

#[cfg(not(test))]
#[tauri::command]
async fn browser_navigate(
    state: State<'_, AppState>,
    session_id: String,
    url: String,
    renderer_mount_id: String,
    renderer_mount_generation: u64,
) -> Result<browser::BrowserStatus, String> {
    let runtime = state.browser.clone();
    let mounts = state.browser_renderer_mounts.clone();
    tauri::async_runtime::spawn_blocking(move || {
        mounts
            .with_validated_mutation(&renderer_mount_id, renderer_mount_generation, || {
                runtime.session(&session_id)?.navigate_as_user(&url)
            })
            .map_err(browser_renderer_mount_error)?
    })
    .await
    .map_err(|error| format!("The browser navigation background task failed: {error}"))?
}

/// Returns the visible page as a base64 PNG so the pane can paint or draw on it.
///
/// This leaves page ownership alone. The projection loop calls it every second or so while the
/// pane is visible, so claiming the page for the user here kept every agent preview tool waiting
/// for a permission the user never meant to withhold. Annotate needs no claim of its own either:
/// its drawing layer covers the pane, and covering already holds the page for the user until it
/// closes.
#[cfg(not(test))]
#[tauri::command]
async fn browser_capture_page(
    state: State<'_, AppState>,
    session_id: String,
    renderer_mount_id: String,
    renderer_mount_generation: u64,
) -> Result<Option<browser::BrowserPageCapture>, String> {
    let runtime = state.browser.clone();
    let mounts = state.browser_renderer_mounts.clone();
    tauri::async_runtime::spawn_blocking(move || {
        mounts
            .with_validated_mutation(&renderer_mount_id, renderer_mount_generation, || {
                runtime.session(&session_id)?.capture_page()
            })
            .map_err(browser_renderer_mount_error)?
    })
    .await
    .map_err(|error| format!("The background task that captures the browser page failed: {error}"))?
}

/// Drains the element the user picked in the built-in browser, if one is waiting.
///
/// `Ok(None)` is the ordinary answer: the pane's poll asks on every tick and a click is rare. The
/// payload is carried here rather than on `browser_status` because two independent pollers read
/// that status every 700 ms, and a cropped PNG has no business riding either of them.
#[cfg(not(test))]
#[tauri::command]
async fn browser_take_selected_element(
    state: State<'_, AppState>,
    session_id: String,
    renderer_mount_id: String,
    renderer_mount_generation: u64,
) -> Result<Option<browser::SelectedElement>, String> {
    let runtime = state.browser.clone();
    let mounts = state.browser_renderer_mounts.clone();
    tauri::async_runtime::spawn_blocking(move || {
        mounts
            .with_validated_mutation(&renderer_mount_id, renderer_mount_generation, || {
                let session = runtime.session(&session_id)?;
                session.with_user_control(|| session.take_selected_element())
            })
            .map_err(browser_renderer_mount_error)?
    })
    .await
    .map_err(|error| format!("The background task that fetches the element selected in the browser failed: {error}"))?
}

/// Opens the system file picker and displays the chosen file in the built-in browser.
///
/// There is deliberately no `path` parameter: the picker *is* the authorization, and a
/// renderer-supplied path would make that a lie. `None` means the user cancelled.
#[cfg(not(test))]
#[tauri::command]
async fn browser_open_local_file(
    app: AppHandle,
    state: State<'_, AppState>,
    session_id: String,
    target: Option<GitTarget>,
    renderer_mount_id: String,
    renderer_mount_generation: u64,
) -> Result<Option<browser::BrowserStatus>, String> {
    // The reference opens this picker with no owner window at all, and that is what makes it work
    // in a host that has none — the browser-dev backend clears them. An owner is still used when
    // there is one, because an ownerless dialog is one Windows may leave behind the application
    // window, which is indistinguishable from a dead menu item.
    let parent = app.get_webview_window(BROWSER_RENDERER_MOUNT_MAIN_LABEL);
    // Where the picker opens, mirroring the reference's `defaultPath`. A workspace that will not
    // resolve is not a failure here: the dialog just starts wherever the system last left it.
    let starting_directory = match target {
        Some(target) => {
            let state = state.inner().clone();
            let resolve_app = app.clone();
            tauri::async_runtime::spawn_blocking(move || {
                trusted_target_workspace_operation(
                    &resolve_app,
                    &state,
                    &target,
                    "local file preview",
                    TrustedWorkspaceAccess::Shared,
                    None,
                )
                .ok()
                .map(|operation| operation.workspace_path)
            })
            .await
            .ok()
            .flatten()
        }
        None => None,
    };
    let Some(path) = pick_previewable_file(&app, parent.as_ref(), starting_directory).await? else {
        return Ok(None);
    };
    preview_local_file_in_browser(
        app,
        session_id,
        path,
        renderer_mount_id,
        renderer_mount_generation,
    )
    .await
}

/// Runs the system file picker and waits for its answer without blocking a runtime worker.
///
/// The plugin's blocking variant discards the error from its own main-thread dispatch and then
/// waits on a rendezvous channel nobody will ever send to, so a host that cannot raise a dialog
/// hangs the command forever rather than reporting it. Owning the channel here turns that case
/// into a dropped sender, which is a sentence the user can read.
#[cfg(not(test))]
async fn pick_previewable_file(
    app: &AppHandle,
    parent: Option<&tauri::WebviewWindow>,
    starting_directory: Option<std::path::PathBuf>,
) -> Result<Option<std::path::PathBuf>, String> {
    let (sender, receiver) = tokio::sync::oneshot::channel();
    let mut builder = app
        .dialog()
        .file()
        .set_title(ui_text::pick("选择要预览的文件", "Choose a file to preview"))
        .add_filter("Previewable", &browser_file_preview::PREVIEWABLE_EXTENSIONS);
    if let Some(parent) = parent {
        builder = builder.set_parent(parent);
    }
    if let Some(directory) = starting_directory {
        builder = builder.set_directory(directory);
    }
    builder.pick_file(move |selected| {
        let _ = sender.send(selected);
    });
    let Some(selected) = receiver
        .await
        .map_err(|_| {
            ui_text::pick(
                "此宿主无法打开系统文件选择器",
                "This host cannot open the system file picker",
            )
            .to_owned()
        })?
    else {
        return Ok(None);
    };
    selected
        .into_path()
        .map(Some)
        .map_err(|error| {
            ui_text::ui_text!(
                "系统文件选择结果无效：{error}",
                "The system file picker returned an unusable choice: {error}"
            )
        })
}

#[cfg(not(test))]
async fn preview_local_file_in_browser(
    app: AppHandle,
    session_id: String,
    path: std::path::PathBuf,
    renderer_mount_id: String,
    renderer_mount_generation: u64,
) -> Result<Option<browser::BrowserStatus>, String> {
    let (browser, mounts) = {
        let state = app.state::<AppState>();
        (state.browser.clone(), state.browser_renderer_mounts.clone())
    };
    tauri::async_runtime::spawn_blocking(move || {
        mounts
            .with_validated_mutation(&renderer_mount_id, renderer_mount_generation, || {
                browser.session(&session_id)?.preview_local_file(&path)
            })
            .map_err(browser_renderer_mount_error)?
    })
    .await
    .map_err(|error| {
        ui_text::ui_text!(
            "本地文件预览后台任务失败：{error}",
            "Opening the local file failed in the background: {error}"
        )
    })?
    .map(Some)
}

/// Publishes the Closed lifecycle intent inside the caller's renderer-mount critical section.
///
/// Publishing synchronously is what keeps a newer Open from slipping between mount validation
/// and the blocking task that performs native teardown.
#[cfg(not(test))]
fn begin_browser_close(
    browser: &browser::BrowserRuntime,
    session_id: &str,
    lifecycle_epoch: u64,
) -> Result<(), browser::BrowserCloseDisposition> {
    browser
        .with_close_intent_fence(session_id, lifecycle_epoch, || Ok::<(), String>(()))
        .map_err(|error| browser::BrowserCloseDisposition::rejected_lifecycle(&error))
}

#[cfg(not(test))]
#[tauri::command]
async fn browser_close(
    state: State<'_, AppState>,
    session_id: String,
    lifecycle_epoch: u64,
    renderer_mount_id: String,
    renderer_mount_generation: u64,
) -> Result<browser::BrowserCloseDisposition, String> {
    let browser = state.browser.clone();
    if let Err(disposition) = with_validated_browser_renderer_mutation(
        state.inner(),
        &renderer_mount_id,
        renderer_mount_generation,
        || begin_browser_close(&browser, &session_id, lifecycle_epoch),
    )? {
        return Ok(disposition);
    }
    let task_browser = browser.clone();
    Ok(tauri::async_runtime::spawn_blocking(move || {
        task_browser.close_after_accepted_intent(&session_id, lifecycle_epoch)
    })
    .await
    .unwrap_or_else(|_| browser::BrowserCloseDisposition::internal_failure()))
}

#[cfg(not(test))]
#[tauri::command]
async fn browser_action(
    app: AppHandle,
    state: State<'_, AppState>,
    session_id: String,
    action: String,
    value: Option<serde_json::Value>,
    lifecycle_epoch: Option<u64>,
    renderer_mount_id: String,
    renderer_mount_generation: u64,
) -> Result<browser::BrowserStatus, String> {
    let browser = state.browser.clone();
    if action == "close" {
        let lifecycle_epoch = lifecycle_epoch
            .ok_or_else(|| "Closing the built-in browser needs a lifecycle epoch issued by the trusted UI".to_owned())?;
        with_validated_browser_renderer_mutation(
            state.inner(),
            &renderer_mount_id,
            renderer_mount_generation,
            || begin_browser_close(&browser, &session_id, lifecycle_epoch),
        )?
        .map_err(|disposition| {
            disposition
                .message
                .unwrap_or_else(|| "The request to close the built-in browser was refused".to_owned())
        })?;
        let disposition = tauri::async_runtime::spawn_blocking(move || {
            browser.close_after_accepted_intent(&session_id, lifecycle_epoch)
        })
        .await
        .unwrap_or_else(|_| browser::BrowserCloseDisposition::internal_failure());
        return if disposition.cleanup_complete {
            Ok(browser::BrowserStatus::default())
        } else {
            Err(disposition
                .message
                .unwrap_or_else(|| "Closing the built-in browser has not finished cleaning up".to_owned()))
        };
    }
    if action == "hide" {
        let lifecycle_epoch = lifecycle_epoch
            .ok_or_else(|| "Collapsing the built-in browser needs a lifecycle epoch issued by the trusted UI".to_owned())?;
        let mounts = state.browser_renderer_mounts.clone();
        return tauri::async_runtime::spawn_blocking(move || {
            mounts
                .with_validated_mutation(&renderer_mount_id, renderer_mount_generation, || {
                    browser.hide_with_intent(&session_id, lifecycle_epoch)
                })
                .map_err(browser_renderer_mount_error)?
        })
        .await
        .map_err(|error| format!("The browser operation's background task failed: {error}"))?;
    }
    if lifecycle_epoch.is_some() {
        return Err("A browser lifecycle epoch can only be used to open, collapse, close or lay out".to_owned());
    }
    let mounts = state.browser_renderer_mounts.clone();
    tauri::async_runtime::spawn_blocking(move || {
        mounts
            .with_validated_mutation(
                &renderer_mount_id,
                renderer_mount_generation,
                || {
                    // Ahead of the session lookup: a pane reopening a closed tab declares where
                    // its page belongs before the open that lifts the close fence.
                    if action == "project" {
                        let projected = value
                            .as_ref()
                            .and_then(serde_json::Value::as_bool)
                            .ok_or_else(|| "browser_action project needs a boolean value".to_owned())?;
                        return browser.set_projected(&session_id, projected);
                    }
                    let runtime = browser.session(&session_id)?;
                    if matches!(action.as_str(), "back" | "forward" | "reload") {
                        return browser.navigate_history_as_user(&session_id, &action);
                    }
                    let takes_user_control = matches!(
                        action.as_str(),
                        "stop"
                            | "devtools"
                            | "screenshot"
                            | "zoom_in"
                            | "zoom_out"
                            | "zoom_reset"
                            | "clear_data"
                            | "find"
                            | "print"
                            | "select_element"
                            | "zoom"
                            | "viewport"
                    );
                    let execute = || -> Result<browser::BrowserStatus, String> {
                        match action.as_str() {
                            "stop" => return runtime.stop(),
                            "devtools" => {
                                runtime.devtools(true)?;
                            }
                            "screenshot" => {
                                let directory = app
                                    .path()
                                    .app_data_dir()
                                    .map_err(|error| {
                                        format!("Could not resolve the app data directory: {error}")
                                    })?
                                    .join("browser-screenshots");
                                std::fs::create_dir_all(&directory).map_err(|error| {
                                    format!("Could not create the browser screenshot directory: {error}")
                                })?;
                                let filename = format!(
                                    "browser-{}-{}.png",
                                    chrono::Utc::now().format("%Y%m%dT%H%M%S%.3fZ"),
                                    uuid::Uuid::new_v4().simple()
                                );
                                runtime.screenshot(&directory.join(filename), false)?;
                            }
                            "zoom_in" => {
                                let factor = (runtime.status().zoom + 0.1).min(5.0);
                                runtime.set_zoom(factor)?;
                            }
                            "zoom_out" => {
                                let factor = (runtime.status().zoom - 0.1).max(0.25);
                                runtime.set_zoom(factor)?;
                            }
                            "zoom_reset" => {
                                runtime.set_zoom(1.0)?;
                            }
                            "clear_data" => {
                                runtime.clear_data()?;
                            }
                            "find" => {
                                let query = value
                                    .as_ref()
                                    .and_then(serde_json::Value::as_str)
                                    .ok_or_else(|| {
                                        "browser_action find needs a string value".to_owned()
                                    })?;
                                runtime.find_text(query)?;
                            }
                            "print" => {
                                runtime.print_page()?;
                            }
                            "select_element" => {
                                let armed = value
                                    .as_ref()
                                    .and_then(serde_json::Value::as_bool)
                                    .ok_or_else(|| {
                                        "browser_action select_element needs a boolean value".to_owned()
                                    })?;
                                runtime.arm_element_picker(armed)?;
                            }
                            "occlude" => {
                                let occluded = value
                                    .as_ref()
                                    .and_then(serde_json::Value::as_bool)
                                    .ok_or_else(|| {
                                        "browser_action occlude needs a boolean value".to_owned()
                                    })?;
                                return runtime.set_occluded(occluded);
                            }
                            // `theme_resync` is the pane showing the page after it was closed: the
                            // page drops a colour scheme the model forced on it.
                            "theme" | "theme_resync" => {
                                let theme = value
                                    .as_ref()
                                    .and_then(serde_json::Value::as_str)
                                    .ok_or_else(|| {
                                        "browser_action theme needs the string value day or night"
                                            .to_owned()
                                    })?;
                                return browser.set_app_theme(
                                    &session_id,
                                    theme,
                                    action == "theme_resync",
                                );
                            }
                            "locale" => {
                                let language = value
                                    .as_ref()
                                    .and_then(serde_json::Value::as_str)
                                    .ok_or_else(|| {
                                        "browser_action locale needs a language string as its value"
                                            .to_owned()
                                    })?;
                                return runtime.set_ui_language(language);
                            }
                            "dialog" => {
                                let answer = value.as_ref().ok_or_else(|| {
                                    "browser_action dialog needs a {id, accept, text} value".to_owned()
                                })?;
                                let id = answer
                                    .get("id")
                                    .and_then(serde_json::Value::as_u64)
                                    .ok_or_else(|| "browser_action dialog needs a numeric id".to_owned())?;
                                let accept = answer
                                    .get("accept")
                                    .and_then(serde_json::Value::as_bool)
                                    .unwrap_or(false);
                                let text = answer.get("text").and_then(serde_json::Value::as_str);
                                return runtime.answer_dialog_from_pane(id, accept, text);
                            }
                            // The pane's answers to the model asking for the page. Both take the
                            // automation lock themselves, so neither runs under
                            // `with_user_control`, which holds it already.
                            "take_control" => {
                                return Ok(runtime.take_user_control());
                            }
                            "handoff_agent" => {
                                return Ok(runtime.handoff_to_agent());
                            }
                            "suspend" => {
                                return browser.suspend(&session_id);
                            }
                            "zoom" => {
                                let factor = value
                                    .as_ref()
                                    .and_then(serde_json::Value::as_f64)
                                    .ok_or_else(|| {
                                        "browser_action zoom needs a numeric value".to_owned()
                                    })?;
                                runtime.set_zoom(factor)?;
                            }
                            "viewport" => {
                                // The pane's "Responsive" entry sends null, which clears the
                                // emulation; the source has no desktop preset.
                                let size = browser::parse_browser_viewport_action(
                                    value.as_ref(),
                                )?;
                                return runtime.set_emulated_viewport(size);
                            }
                            _ => return Err(format!("Unknown browser action: {action}")),
                        }
                        Ok(runtime.status())
                    };
                    if takes_user_control {
                        runtime.with_user_control(execute)
                    } else {
                        execute()
                    }
                },
            )
            .map_err(browser_renderer_mount_error)?
    })
    .await
    .map_err(|error| format!("The browser operation's background task failed: {error}"))?
}

/// Where a Git request's checkout is, held for as long as this lives.
#[cfg(not(test))]
enum GitPlace {
    /// A checkout on this filesystem, under its workspace lease.
    Local(TrustedWorkspaceOperation),
    /// A checkout on another machine, reached through its agent. The lease
    /// orders this host's own reads and writes of it, as the local lease does;
    /// the machine's Git orders them against everything else there.
    Remote {
        checkout: remote_git::RemoteCheckout,
        _lease: Box<dyn Send>,
    },
}

#[cfg(not(test))]
impl GitPlace {
    /// The key [`git_flight`] shares this checkout's status reads under.
    fn flight_key(&self) -> String {
        match self {
            Self::Local(operation) => format!("local|{}", operation.canonical_path.display()),
            Self::Remote { checkout, .. } => format!("{}|{}", checkout.machine_key, checkout.root),
        }
    }
}

/// Resolves a Git read's checkout — on this machine or another — under a
/// shared lease.
#[cfg(not(test))]
fn trusted_git_read_place(
    app: &AppHandle,
    state: &AppState,
    target: &GitTarget,
    request_label: &str,
) -> Result<GitPlace, String> {
    trusted_git_place(
        app,
        state,
        target,
        request_label,
        TrustedWorkspaceAccess::Shared,
        None,
    )
}

/// Entry point for Git writes: the checkout under an exclusive lease, refused
/// while a model run may be writing the same checkout.
///
/// The conflict is evaluated before the lease is taken, under the same storage
/// lock as the resolution, so the coordinator cannot mask the actual conflict.
#[cfg(not(test))]
fn trusted_git_write_place(
    app: &AppHandle,
    state: &AppState,
    target: &GitTarget,
    request_label: &str,
    surface: &'static str,
) -> Result<GitPlace, String> {
    trusted_git_place(
        app,
        state,
        target,
        request_label,
        TrustedWorkspaceAccess::Exclusive,
        Some(surface),
    )
}

/// Whether a Git write conflicts with a model run writing the same checkout:
/// the conversation the request is made for, and every conversation working in
/// that checkout rather than in a worktree of its own.
#[cfg(not(test))]
fn reject_git_write_during_model_run(
    state: &AppState,
    checkout: &ResolvedCheckout,
    surface: &str,
) -> Result<(), String> {
    let blocked = checkout
        .attribution
        .iter()
        .chain(&checkout.writers)
        .any(|conversation_id| state.conversation_model_run_active(conversation_id));
    if blocked {
        return Err(ui_text!(
            "模型或 Agent 正在运行，{surface} 写操作已锁定；请等本轮结束后重试",
            "A model or agent is running, so {surface} is read-only; try again when this round ends"
        ));
    }
    Ok(())
}

/// Resolves a Git request's checkout on whichever machine it is, and takes the
/// lease `access` asks for.
#[cfg(not(test))]
fn trusted_git_place(
    app: &AppHandle,
    state: &AppState,
    target: &GitTarget,
    request_label: &str,
    access: TrustedWorkspaceAccess,
    write_surface: Option<&str>,
) -> Result<GitPlace, String> {
    // The storage lock binds the persisted mapping to the lease acquisition, as
    // for a local checkout (`trusted_target_workspace_operation`).
    let _guard = state
        .storage_lock
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let document = state.document_store.read(&document_path(app)?)?;
    let app_data = app
        .path()
        .app_data_dir()
        .map_err(|error| format!("Could not resolve the app data directory: {error}"))?;
    let checkout = resolve_checkout(&document, &app_data, target, request_label)?;
    let Some(machine) = checkout.machine.clone() else {
        return lease_local_checkout(state, checkout, access, write_surface)
            .map(GitPlace::Local);
    };
    if let Some(surface) = write_surface {
        reject_git_write_during_model_run(state, &checkout, surface)?;
    }
    // The machine's variables are the registered directory's, as a shell there
    // would have them: a worktree runs with the variables of what it came from.
    let runner = run_environment::resolve_shell_runner(
        &document.assets.execution_environments,
        Some(&machine),
        Some(&checkout.registered.path),
    )?;
    let machine_key = run_environment::env_key(Some(&machine));
    let key = WorkspaceKey::new(format!("{machine_key}|{}", checkout.root));
    let gate = state.operation_gate();
    let lease: Box<dyn Send> = match access {
        TrustedWorkspaceAccess::Shared => {
            Box::new(gate.begin_workspace_operation(key, checkout.attribution.clone())?)
        }
        TrustedWorkspaceAccess::Exclusive => {
            Box::new(gate.begin_workspace_mutation(key, checkout.attribution.clone())?)
        }
    };
    Ok(GitPlace::Remote {
        checkout: remote_git::RemoteCheckout {
            runner,
            machine_key,
            root: checkout.root,
        },
        _lease: lease,
    })
}

#[cfg(not(test))]
#[tauri::command]
async fn get_git_workspace_summary(
    app: AppHandle,
    state: State<'_, AppState>,
    target: GitTarget,
    known_revision: Option<String>,
) -> Result<git::GitWorkspaceSummaryResult, String> {
    let state = state.inner().clone();
    tauri::async_runtime::spawn_blocking(move || {
        // The summary is polled for as long as a conversation is open, whether
        // or not anyone looks at it: never the reason to ask for a password.
        let _asking = ssh_askpass::unattended();
        let place = trusted_git_read_place(&app, &state, &target, "Git summary request")?;
        let key = place.flight_key();
        git_flight::summary(&key, known_revision.as_deref(), || match &place {
            GitPlace::Local(operation) => {
                git_flight::outcome(git::workspace_summary(&operation.workspace_path, None))
            }
            GitPlace::Remote { checkout, .. } => {
                git_flight::outcome(remote_git::summary(checkout, None))
            }
        })
    })
    .await
    .map_err(|error| format!("The background task that reads the Git summary failed: {error}"))?
}

#[cfg(not(test))]
#[tauri::command]
async fn get_git_change_page(
    app: AppHandle,
    state: State<'_, AppState>,
    target: GitTarget,
    request: git::GitChangePageRequest,
) -> Result<git::GitChangePageResult, String> {
    let state = state.inner().clone();
    tauri::async_runtime::spawn_blocking(move || {
        match trusted_git_read_place(&app, &state, &target, "Git changes request")? {
            GitPlace::Local(operation) => git::change_page(&operation.workspace_path, request),
            GitPlace::Remote { checkout, .. } => remote_git::change_page(&checkout, request),
        }
    })
    .await
    .map_err(|error| format!("The background task that reads the Git changes page failed: {error}"))?
}

#[cfg(not(test))]
#[tauri::command]
async fn get_git_diff(
    app: AppHandle,
    state: State<'_, AppState>,
    target: GitTarget,
    request: git::GitDiffRequest,
) -> Result<git::GitDiffResponse, String> {
    let state = state.inner().clone();
    tauri::async_runtime::spawn_blocking(move || {
        match trusted_git_read_place(&app, &state, &target, "Git diff request")? {
            GitPlace::Local(operation) => git::diff(&operation.workspace_path, request),
            GitPlace::Remote { checkout, .. } => remote_git::diff(&checkout, request),
        }
    })
    .await
    .map_err(|error| format!("The background task that reads the Git diff failed: {error}"))?
}

/// The machine a file pane request names. This computer needs nothing from the
/// document; another machine is looked up in the persisted catalog, so the
/// renderer cannot name an endpoint that is not registered.
#[cfg(not(test))]
fn browse_machine(
    app: &AppHandle,
    state: &AppState,
    machine: Option<&model::RunTarget>,
) -> Result<file_browser::Machine, String> {
    match machine {
        None => Ok(file_browser::Machine::Local),
        Some(_) => file_browser::Machine::resolve(&execution_environment_assets(app, state)?, machine),
    }
}

/// Runs one file pane request on a blocking thread: a remote one waits on its
/// machine's link.
#[cfg(not(test))]
async fn browse_blocking<T: Send + 'static>(
    app: AppHandle,
    state: AppState,
    machine: Option<model::RunTarget>,
    work: impl FnOnce(&file_browser::Machine) -> Result<T, String> + Send + 'static,
) -> Result<T, String> {
    tauri::async_runtime::spawn_blocking(move || work(&browse_machine(&app, &state, machine.as_ref())?))
        .await
        .map_err(|error| format!("The background task that reads a file failed: {error}"))?
}

/// One directory on any machine the user can browse. The file pane is the
/// user's own file manager, so this is not confined to a workspace; see
/// `file_browser`.
#[cfg(not(test))]
#[tauri::command]
async fn browse_list_directory(
    app: AppHandle,
    state: State<'_, AppState>,
    machine: Option<model::RunTarget>,
    path: String,
) -> Result<remote_agent::files::Listing, String> {
    browse_blocking(app, state.inner().clone(), machine, move |machine| {
        file_browser::list(machine, path)
    })
    .await
}

#[cfg(not(test))]
#[tauri::command]
async fn browse_read_file(
    app: AppHandle,
    state: State<'_, AppState>,
    machine: Option<model::RunTarget>,
    path: String,
) -> Result<remote_agent::files::TextFile, String> {
    browse_blocking(app, state.inner().clone(), machine, move |machine| {
        file_browser::read_text(machine, path)
    })
    .await
}

#[cfg(not(test))]
#[tauri::command]
async fn browse_read_file_bytes(
    app: AppHandle,
    state: State<'_, AppState>,
    machine: Option<model::RunTarget>,
    path: String,
) -> Result<remote_agent::files::FileBytes, String> {
    browse_blocking(app, state.inner().clone(), machine, move |machine| {
        file_browser::read_bytes(machine, path)
    })
    .await
}

#[cfg(not(test))]
#[tauri::command]
async fn browse_search_files(
    app: AppHandle,
    state: State<'_, AppState>,
    machine: Option<model::RunTarget>,
    root: String,
    query: String,
    limit: usize,
) -> Result<remote_agent::files::SearchResults, String> {
    browse_blocking(app, state.inner().clone(), machine, move |machine| {
        file_browser::search(machine, root, query, limit)
    })
    .await
}

/// What is at each target, every machine asked at once: where a path the
/// transcript names lives when the conversation has several workspaces.
#[cfg(not(test))]
#[tauri::command]
async fn browse_probe_paths(
    app: AppHandle,
    state: State<'_, AppState>,
    targets: Vec<file_browser::ProbeTarget>,
    patient: Option<bool>,
) -> Result<Vec<file_browser::ProbeResult>, String> {
    let state = state.inner().clone();
    tauri::async_runtime::spawn_blocking(move || {
        // Probing this computer alone needs nothing from the document.
        let assets = if targets.iter().any(|target| target.machine.is_some()) {
            execution_environment_assets(&app, &state)?
        } else {
            model::ExecutionEnvironmentAssets::default()
        };
        file_browser::probe(&assets, targets, patient.unwrap_or(false))
    })
    .await
    .map_err(|error| format!("The background task that looks up a file's location failed: {error}"))?
}

#[cfg(not(test))]
#[tauri::command]
async fn browse_rename_path(
    app: AppHandle,
    state: State<'_, AppState>,
    machine: Option<model::RunTarget>,
    path: String,
    name: String,
) -> Result<remote_agent::files::Changed, String> {
    browse_blocking(app, state.inner().clone(), machine, move |machine| {
        file_browser::rename(machine, path, name)
    })
    .await
}

/// Deletes from the file pane: to the Trash on this computer, for good on
/// another machine (the pane says which before it asks).
#[cfg(not(test))]
#[tauri::command]
async fn browse_delete_path(
    app: AppHandle,
    state: State<'_, AppState>,
    machine: Option<model::RunTarget>,
    path: String,
) -> Result<file_browser::Deleted, String> {
    browse_blocking(app, state.inner().clone(), machine, move |machine| {
        file_browser::delete(machine, path)
    })
    .await
}

#[cfg(not(test))]
#[tauri::command]
async fn browse_create_directory(
    app: AppHandle,
    state: State<'_, AppState>,
    machine: Option<model::RunTarget>,
    parent: String,
    name: String,
) -> Result<remote_agent::files::Changed, String> {
    browse_blocking(app, state.inner().clone(), machine, move |machine| {
        file_browser::create_directory(machine, parent, name)
    })
    .await
}

/// Shows a path on this computer in its file manager: a folder opened, a file
/// selected in its folder.
#[cfg(not(test))]
#[tauri::command]
async fn browse_open_in_file_manager(path: String) -> Result<(), String> {
    tauri::async_runtime::spawn_blocking(move || open_with::open_in_file_manager(&path))
        .await
        .map_err(|error| format!("The background task that opens a file's location failed: {error}"))?
}

/// The programs this computer offers for a file, for the pane's "Open with".
#[cfg(not(test))]
#[tauri::command]
async fn browse_open_with_choices(path: String) -> Result<open_with::OpenWithChoices, String> {
    tauri::async_runtime::spawn_blocking(move || open_with::choices(&path))
        .await
        .map_err(|error| format!("The background task that reads the ways to open a file failed: {error}"))?
}

/// Opens a file on this computer in one of the programs the system offered for
/// it, or in its default program when `app` is absent.
#[cfg(not(test))]
#[tauri::command]
async fn browse_open_with(path: String, app: Option<String>) -> Result<(), String> {
    tauri::async_runtime::spawn_blocking(move || open_with::open_with(&path, app.as_deref()))
        .await
        .map_err(|error| format!("The background task that opens a file failed: {error}"))?
}

/// The system's own "Open with" chooser for a file, where it has one.
#[cfg(not(test))]
#[tauri::command]
async fn browse_open_with_chooser(path: String) -> Result<(), String> {
    tauri::async_runtime::spawn_blocking(move || open_with::choose(&path))
        .await
        .map_err(|error| format!("The background task that opens a file failed: {error}"))?
}

/// Where a preview target's workspace is: a directory on this computer, held
/// shared for as long as the command runs so a Git write or a worktree release
/// cannot cross it, or a directory on an SSH machine, reached through its agent.
#[cfg(not(test))]
enum PreviewPlace {
    Local {
        root: PathBuf,
        _lease: Box<dyn Send>,
    },
    Remote {
        machine: preview_remote::RemoteMachine,
        root: String,
    },
}

/// The conversation a preview target addresses, with every workspace it can
/// address, numbered the way the model and the terminal number them.
///
/// Resolved from the trusted document exactly as a terminal is — a draft by the
/// project it is aimed at, a conversation by its own workspace set — so a
/// preview page and a terminal opened for "workspace 2" are the same directory
/// on the same machine.
#[cfg(not(test))]
fn preview_workspaces(
    app: &AppHandle,
    state: &AppState,
    target: &preview::PreviewTarget,
) -> Result<crate::workspace_set::WorkspaceSet, String> {
    let _guard = state
        .storage_lock
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let document = state.document_store.read(&document_path(app)?)?;
    let owner = TerminalOwner::resolve(
        &document,
        &target.conversation_id,
        target.draft_workspace_id.as_deref(),
    )?;
    let app_data = app.path().app_data_dir().map_err(|error| {
        ui_text::ui_text!(
            "无法解析应用数据目录：{error}",
            "Could not resolve the app data folder: {error}"
        )
    })?;
    let anchor = owner.anchor(&app_data)?;
    owner.workspace_set(&document, &anchor)
}

/// One workspace of the target, where it is. A workspace on a WSL distribution
/// has no preview yet: its servers would need a way into the distribution's
/// network this host does not have.
#[cfg(not(test))]
fn preview_place(
    state: &AppState,
    target: &preview::PreviewTarget,
    entry: &crate::workspace_set::ResolvedWorkspace,
    request_label: &str,
    lease: bool,
) -> Result<PreviewPlace, String> {
    match &entry.machine {
        None => {
            let root = PathBuf::from(&entry.root);
            let lease: Box<dyn Send> = if lease {
                let canonical = std::fs::canonicalize(&root).map_err(|error| {
                    ui_text::ui_text!(
                        "{request_label}的工作区路径不存在或无法访问（{}）：{error}",
                        "{request_label}: the workspace folder does not exist or cannot be opened ({}): {error}",
                        root.display()
                    )
                })?;
                Box::new(state.operation_gate().begin_workspace_operation(
                    WorkspaceKey::new(canonical),
                    Some(target.conversation_id.clone()),
                )?)
            } else {
                Box::new(())
            };
            Ok(PreviewPlace::Local {
                root,
                _lease: lease,
            })
        }
        Some(machine @ model::RunTarget::Ssh { .. }) => Ok(PreviewPlace::Remote {
            machine: preview_remote::RemoteMachine::new(
                entry.runner.clone(),
                run_environment::env_key(Some(machine)),
                if entry.machine_label.trim().is_empty() {
                    "the remote machine".to_owned()
                } else {
                    entry.machine_label.clone()
                },
            ),
            root: entry.root.clone(),
        }),
        Some(model::RunTarget::Wsl { distro }) => Err(ui_text::ui_text!(
            "{request_label}：工作区 {} 在 WSL（{distro}）上，预览暂不支持 WSL 工作区",
            "{request_label}: workspace {} is in WSL ({distro}), and WSL workspaces have no previews yet",
            entry.index
        )),
    }
}

/// The one workspace a target names — workspace 1 when it names none.
#[cfg(not(test))]
fn preview_target_place(
    app: &AppHandle,
    state: &AppState,
    target: &preview::PreviewTarget,
    request_label: &str,
    lease: bool,
) -> Result<PreviewPlace, String> {
    let workspaces = preview_workspaces(app, state, target)?;
    let entry = workspaces.select(target.workspace).map_err(|_| {
        ui_text::ui_text!(
            "{request_label}的对话没有工作区 {}（共 {} 个）",
            "{request_label}: the conversation has no workspace {} (it has {})",
            target.workspace.unwrap_or(1),
            workspaces.len()
        )
    })?;
    preview_place(state, target, entry, request_label, lease)
}

/// Everything `.korat/launch.json` configures, and what is wrong with it.
///
/// The preview commands deliberately take no renderer-mount lease. That fence
/// exists to stop a native child WebView outliving the renderer document that
/// asked for it; a dev server is an OS process keyed by worktree that is supposed
/// to survive a renderer reload, and binding it to a mount generation would kill
/// it on every reload — the opposite of what the list is for. A workspace on this
/// computer is held shared while it is read, because launch.json is workspace
/// data and spawning a process out of it is privileged; one on an SSH machine is
/// read there, and a machine that is away is reported rather than waited on — the
/// pane asks again on its next tick.
#[cfg(not(test))]
#[tauri::command]
async fn preview_list_configurations(
    app: AppHandle,
    state: State<'_, AppState>,
    target: preview::PreviewTarget,
) -> Result<preview::PreviewConfigurationList, String> {
    let state = state.inner().clone();
    tauri::async_runtime::spawn_blocking(move || {
        let label = ui_text::pick("预览服务器配置", "Dev server configuration");
        match preview_target_place(&app, &state, &target, label, true)? {
            PreviewPlace::Local { root, _lease } => Ok(preview::configurations(&root)),
            PreviewPlace::Remote { machine, root } => preview::remote_configurations(
                &machine.with_patience(preview_remote::POLL_PATIENCE),
                &root,
            ),
        }
    })
    .await
    .map_err(|error| {
        ui_text::ui_text!(
            "读取预览服务器配置的后台任务失败：{error}",
            "Reading the dev server configuration failed in the background: {error}"
        )
    })?
}

/// The dev servers running for one workspace, whichever chat started them — or,
/// with no workspace in the target, for every workspace of the conversation, each
/// carrying its number. Read from this host's registry alone, so a machine that
/// is away does not hold the list up: its servers are listed as they were last
/// known, and one that ended while the link was down leaves once the link says so.
#[cfg(not(test))]
#[tauri::command]
async fn preview_list_servers(
    app: AppHandle,
    state: State<'_, AppState>,
    target: preview::PreviewTarget,
) -> Result<Vec<preview_servers::PreviewServerSnapshot>, String> {
    let state = state.inner().clone();
    tauri::async_runtime::spawn_blocking(move || {
        let workspaces = preview_workspaces(&app, &state, &target)?;
        let entries: Vec<&crate::workspace_set::ResolvedWorkspace> = match target.workspace {
            Some(index) => vec![workspaces.select(Some(index))?],
            None => workspaces.entries().iter().collect(),
        };
        let spans = target.workspace.is_none();
        let mut servers = Vec::new();
        for entry in entries {
            let listed = preview::registry_key(entry)
                .map(|key| state.preview_servers.servers_for_worktree(&key))
                .unwrap_or_default();
            servers.extend(listed.into_iter().map(|mut server| {
                if spans {
                    server.workspace = Some(entry.index);
                }
                server
            }));
        }
        Ok(servers)
    })
    .await
    .map_err(|error| {
        ui_text::ui_text!(
            "读取预览服务器列表的后台任务失败：{error}",
            "Listing the dev servers failed in the background: {error}"
        )
    })?
}

/// Starts the configured server `name` addresses, or returns the one already
/// answering it — on whichever machine the target's workspace is.
///
/// Shared rather than exclusive workspace access: a dev server reads the checkout
/// and serves it, it does not write it, and demanding exclusivity would refuse
/// every start made while a model run holds the same workspace — which is exactly
/// when a preview is wanted.
///
/// The server belongs to the target's conversation — for the draft, the id it
/// will materialize as, the one its shells are opened under — so its servers
/// carry over to the conversation it becomes.
#[cfg(not(test))]
#[tauri::command]
async fn preview_start_server(
    app: AppHandle,
    state: State<'_, AppState>,
    target: preview::PreviewTarget,
    name: Option<String>,
) -> Result<preview::PreviewStartOutcome, String> {
    let state = state.inner().clone();
    tauri::async_runtime::spawn_blocking(move || {
        let owner = Some(target.conversation_id.as_str());
        let label = ui_text::pick("启动预览服务器", "Starting the dev server");
        // A workspace the pane cannot preview at all is the pane's to say, not a start to fix.
        let place = preview_target_place(&app, &state, &target, label, true)?;
        let started = match place {
            PreviewPlace::Local { root, _lease } => preview::start(
                &state.preview_servers,
                &root,
                name.as_deref(),
                owner,
            ),
            PreviewPlace::Remote { machine, root } => preview::start_remote(
                &state.preview_servers,
                &machine,
                &root,
                name.as_deref(),
                owner,
            ),
        };
        // The pane shows a failed start; the conversation's model is told it too, so the user
        // can ask it to fix the configuration.
        let name = name.as_deref().unwrap_or_default();
        match &started {
            Ok(_) => state
                .preview_servers
                .forget_start_failure(&target.conversation_id, name),
            Err(error) => {
                state
                    .preview_servers
                    .record_start_failure(&target.conversation_id, name, error)
            }
        }
        started
    })
    .await
    .map_err(|error| {
        ui_text::ui_text!(
            "启动预览服务器的后台任务失败：{error}",
            "Starting the dev server failed in the background: {error}"
        )
    })?
}

/// Puts a preview page on the network of the workspace it belongs to.
///
/// A page of a workspace on an SSH machine opens every connection from that
/// machine — its `localhost` is the machine's, and so is every name it resolves —
/// through the machine's tunnel ([`preview_tunnel`]); a page of a workspace here,
/// or with no workspace at all, uses this computer's own network. The renderer
/// binds a page before it opens it, so its first request already leaves from the
/// right machine, and again whenever the page moves to another workspace.
///
/// No renderer-mount lease: this creates no native surface, it only decides what
/// network the next one — or the live one — uses.
#[cfg(not(test))]
#[tauri::command]
async fn browser_set_page_network(
    app: AppHandle,
    state: State<'_, AppState>,
    session_id: String,
    target: Option<preview::PreviewTarget>,
) -> Result<(), String> {
    let state = state.inner().clone();
    tauri::async_runtime::spawn_blocking(move || {
        let network = match target {
            None => None,
            Some(target) => match preview_target_place(
                &app,
                &state,
                &target,
                ui_text::pick("预览页面网络", "The preview page's network"),
                false,
            )? {
                PreviewPlace::Local { .. } => None,
                PreviewPlace::Remote { machine, .. } => Some(browser::PageNetwork {
                    proxy: preview_tunnel::proxy_for(&machine)?,
                    machine: machine.key().to_owned(),
                }),
            },
        };
        state.browser.set_network(&session_id, network)
    })
    .await
    .map_err(|error| {
        ui_text::ui_text!(
            "设置预览页面网络的后台任务失败：{error}",
            "Setting the preview page's network failed in the background: {error}"
        )
    })?
}

/// Stops one dev server and forgets it, buffered output included.
///
/// Addressed by the registry's handle alone, like `stop_shell_task` — not by the server id the
/// model uses, which is a launch.json name and needs a workspace beside it. A stop must keep
/// working after the workspace record it was started from has been deleted, and resolving a
/// target first is exactly what would make an orphaned server unstoppable until the application
/// exits.
#[cfg(not(test))]
#[tauri::command]
async fn preview_stop_server(
    state: State<'_, AppState>,
    handle: String,
) -> Result<bool, String> {
    let registry = state.preview_servers.clone();
    tauri::async_runtime::spawn_blocking(move || registry.stop(&handle))
        .await
        .map_err(|error| format!("The background task that stops the preview server failed: {error}"))
}

/// One dev server's buffered output, filtered the way `preview_logs` filters it.
#[cfg(not(test))]
#[tauri::command]
fn preview_server_logs(
    state: State<'_, AppState>,
    handle: String,
    errors_only: Option<bool>,
    search: Option<String>,
    lines: Option<u32>,
) -> String {
    preview::logs(
        &state.preview_servers,
        &handle,
        &preview_servers::PreviewLogQuery {
            errors_only: errors_only.unwrap_or(false),
            search,
            lines,
        },
    )
}

#[cfg(not(test))]
#[tauri::command]
async fn get_git_branches(
    app: AppHandle,
    state: State<'_, AppState>,
    target: GitTarget,
) -> Result<git::GitBranchesResult, String> {
    let state = state.inner().clone();
    tauri::async_runtime::spawn_blocking(move || {
        match trusted_git_read_place(&app, &state, &target, "Git branches request")? {
            GitPlace::Local(operation) => git::branches(&operation.workspace_path),
            GitPlace::Remote { checkout, .. } => remote_git::branches(&checkout),
        }
    })
    .await
    .map_err(|error| format!("The background task that reads the Git branches failed: {error}"))?
}

/// The short name a conversation's worktree is created under: the first eight
/// characters of its id's random part. A name already taken in the repository
/// — another workspace of the same repository, a worktree the user kept — is
/// stepped past by the creation itself (`<name>-2`, …).
#[cfg(not(test))]
fn conversation_worktree_name(conversation_id: &str) -> String {
    let random = conversation_id
        .strip_prefix("conv_")
        .unwrap_or(conversation_id)
        .chars()
        .filter(|ch| ch.is_ascii_alphanumeric())
        .take(8)
        .collect::<String>();
    if random.is_empty() {
        "conversation".to_owned()
    } else {
        random
    }
}

/// A conversation, one of its project's workspaces as registered, and the
/// worktree it records for that workspace, read under the storage lock with
/// the registered directory leased exclusively: creating and releasing a
/// worktree are writes to the repository at that directory.
#[cfg(not(test))]
struct WorktreeOperation {
    conversation_id: String,
    registered: model::AttachedWorkspace,
    existing: Option<ConversationWorktree>,
    place: GitPlace,
    /// The recorded worktree's own directory, held exclusively for a release:
    /// a terminal or a dev server still running in it holds it shared, and
    /// removing a directory out from under them is what this refuses.
    _worktree_lease: Option<Box<dyn Send>>,
}

#[cfg(not(test))]
fn worktree_operation(
    app: &AppHandle,
    state: &AppState,
    conversation_id: &str,
    member: Option<u32>,
    request_label: &str,
    hold_worktree: bool,
) -> Result<WorktreeOperation, String> {
    let (conversation, registered, existing, target) = {
        let _guard = state
            .storage_lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let document = state.document_store.read(&document_path(app)?)?;
        let (workspace, conversation) =
            trusted_workspace_and_conversation(&document, conversation_id, request_label)?;
        if workspace.kind != WorkspaceKind::Directory {
            return Err("Only directory workspaces can use isolated worktrees".into());
        }
        let target = GitTarget::Workspace {
            workspace_id: workspace.id.clone(),
            member,
        };
        let (position, registered) =
            match workspace_lookup::resolve_git_target(&document, &target, request_label)? {
                workspace_lookup::ResolvedGitTarget::Workspace {
                    member: Some(member),
                    ..
                } => (member.position, member.workspace.clone()),
                _ => (1, primary_location(workspace)),
            };
        let existing = conversation.worktree_for(position, &registered).cloned();
        (conversation.id.clone(), registered, existing, target)
    };
    // The registered directory itself, held exclusively on behalf of the
    // conversation: a worktree is made from, and released into, its repository.
    let place = trusted_git_place(
        app,
        state,
        &target,
        request_label,
        TrustedWorkspaceAccess::Exclusive,
        None,
    )?;
    let worktree_key = match (&place, &existing) {
        (_, None) => None,
        _ if !hold_worktree => None,
        (GitPlace::Local(_), Some(worktree)) => std::fs::canonicalize(&worktree.path)
            .ok()
            .map(WorkspaceKey::new),
        (GitPlace::Remote { checkout, .. }, Some(worktree)) => Some(WorkspaceKey::new(format!(
            "{}|{}",
            checkout.machine_key, worktree.path
        ))),
    };
    let worktree_lease = match worktree_key {
        Some(key) => Some(Box::new(
            state
                .operation_gate()
                .begin_workspace_mutation(key, Some(conversation.clone()))?,
        ) as Box<dyn Send>),
        None => None,
    };
    Ok(WorktreeOperation {
        conversation_id: conversation,
        registered,
        existing,
        place,
        _worktree_lease: worktree_lease,
    })
}

/// Creates an isolated worktree of one of a conversation's project workspaces
/// — on whichever machine it is — and returns its record. The caller persists
/// the record on the conversation, because the document and the worktree's
/// existence on disk are separate facts.
///
/// `member` is the project workspace, 1-based; absent is workspace 1.
#[cfg(not(test))]
#[tauri::command]
async fn create_conversation_worktree(
    app: AppHandle,
    state: State<'_, AppState>,
    conversation_id: String,
    member: Option<u32>,
    from_branch: Option<String>,
) -> Result<ConversationWorktree, String> {
    let state = state.inner().clone();
    tauri::async_runtime::spawn_blocking(move || {
        let operation = worktree_operation(
            &app,
            &state,
            &conversation_id,
            member,
            "isolated worktree creation request",
            false,
        )?;
        let from_branch = from_branch.filter(|value| !value.trim().is_empty());
        let name = conversation_worktree_name(&operation.conversation_id);
        let created = match &operation.place {
            GitPlace::Local(_) => {
                if let Some(worktree) = operation.existing {
                    if Path::new(&worktree.path).is_dir() {
                        // Reuse an existing worktree. Re-creation only fails because
                        // its branch already exists and provides no useful signal.
                        return Ok(worktree);
                    }
                }
                git::create_conversation_worktree(
                    Path::new(&operation.registered.path),
                    &name,
                    from_branch.as_deref(),
                )?
            }
            GitPlace::Remote { checkout, .. } => {
                // A record for a remote workspace is trusted rather than checked
                // (see `usable_worktree`), so it is handed back as it is.
                if let Some(worktree) = operation.existing {
                    return Ok(worktree);
                }
                remote_git::create_conversation_worktree(checkout, &name, from_branch)?
            }
        };
        git_flight::forget(&operation.place.flight_key());
        // The record the renderer saves next names this directory as where the
        // conversation's tools run; only a worktree made here may be saved so.
        match &operation.place {
            GitPlace::Local(_) => {
                state.authorize_workspace(Path::new(&created.path))?;
            }
            GitPlace::Remote { checkout, .. } => {
                state.authorize_remote_workspace(&checkout.machine_key, &created.path);
            }
        }
        Ok(ConversationWorktree {
            path: created.path,
            branch: created.branch,
            base_oid: created.base_oid,
            base_branch: created.base_branch,
            workspace: Some(operation.registered),
        })
    })
    .await
    .map_err(|error| format!("The background task that creates an isolated worktree failed: {error}"))?
}

/// Releases a conversation's isolated worktree of one of its project
/// workspaces.
///
/// `true` means the worktree and branch were removed. `false` preserves
/// uncommitted changes or extra commits on disk; in both cases the caller
/// clears the record.
#[cfg(not(test))]
#[tauri::command]
async fn release_conversation_worktree(
    app: AppHandle,
    state: State<'_, AppState>,
    conversation_id: String,
    member: Option<u32>,
) -> Result<bool, String> {
    let state = state.inner().clone();
    tauri::async_runtime::spawn_blocking(move || {
        let operation = worktree_operation(
            &app,
            &state,
            &conversation_id,
            member,
            "isolated worktree release request",
            true,
        )?;
        // No registered worktree means there is nothing to release; this is not
        // an error.
        let Some(worktree) = operation.existing else {
            return Ok(true);
        };
        let released = match &operation.place {
            GitPlace::Local(_) => git::release_conversation_worktree(
                Path::new(&operation.registered.path),
                &worktree,
            )?,
            GitPlace::Remote { checkout, .. } => remote_git::release_worktree(checkout, &worktree)?,
        };
        git_flight::forget(&operation.place.flight_key());
        Ok(released)
    })
    .await
    .map_err(|error| format!("The background task that releases an isolated worktree failed: {error}"))?
}

/// A worktree deleting a task left on disk, and why, for the renderer to tell
/// the user.
#[cfg(not(test))]
#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct KeptWorktree {
    path: String,
    /// Why it could not be released; `None` when it holds uncommitted changes
    /// or new commits, which is the user's work and never removed.
    error: Option<String>,
}

/// Releases the worktrees that deleting these conversations leaves no
/// conversation using, as unticking worktree releases one: removed with its
/// branch when it holds no uncommitted change and no new commit, kept on disk
/// otherwise. One still shared by a fork or a continuation stays for the last
/// of them (see [`workspace_lookup::worktrees_released_by_deleting`]).
///
/// The renderer calls this for a task or a whole project just before it
/// deletes them, while their records are still in the saved document: the
/// host releases only worktrees its own document records, never a path the
/// renderer names. Returns the worktrees that stayed on disk.
#[cfg(not(test))]
#[tauri::command]
async fn release_worktrees_of_deleted_conversations(
    app: AppHandle,
    state: State<'_, AppState>,
    conversation_ids: Vec<String>,
) -> Result<Vec<KeptWorktree>, String> {
    let state = state.inner().clone();
    tauri::async_runtime::spawn_blocking(move || {
        let document = {
            let _guard = state
                .storage_lock
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            state.document_store.read(&document_path(&app)?)?
        };
        let deleted = conversation_ids.iter().map(String::as_str).collect();
        let mut kept = Vec::new();
        for owned in workspace_lookup::worktrees_released_by_deleting(&document, &deleted) {
            match release_owned_worktree(&state, &document, &owned) {
                Ok(true) => {}
                Ok(false) => kept.push(KeptWorktree {
                    path: owned.worktree.path,
                    error: None,
                }),
                Err(error) => kept.push(KeptWorktree {
                    path: owned.worktree.path,
                    error: Some(error),
                }),
            }
        }
        Ok(kept)
    })
    .await
    .map_err(|error| format!("The background task that releases an isolated worktree failed: {error}"))?
}

/// Releases one worktree from the repository it was checked out from, on
/// whichever machine that is. The worktree's own directory is held
/// exclusively — removing it under a terminal or a server still running there
/// is what that refuses — and the repository's directory only shared: the
/// release touches the worktree and its branch, not the files other tasks of
/// the project are working on.
#[cfg(not(test))]
fn release_owned_worktree(
    state: &AppState,
    document: &AppDocument,
    owned: &workspace_lookup::OwnedWorktree,
) -> Result<bool, String> {
    let gate = state.operation_gate();
    let workspace_lookup::OwnedWorktree { registered, worktree } = owned;
    match &registered.machine {
        None => {
            let canonical = std::fs::canonicalize(&registered.path).map_err(|error| {
                ui_text::ui_text!(
                    "工作树来自的目录 {} 无法访问：{error}",
                    "The directory the worktree came from, {}, cannot be reached: {error}",
                    registered.path
                )
            })?;
            let _repository = gate.begin_workspace_operation(WorkspaceKey::new(canonical.clone()), None)?;
            let _worktree = match std::fs::canonicalize(&worktree.path) {
                Ok(path) => Some(gate.begin_workspace_mutation(WorkspaceKey::new(path), None)?),
                Err(_) => None,
            };
            let released = git::release_conversation_worktree(Path::new(&registered.path), worktree)?;
            git_flight::forget(&format!("local|{}", canonical.display()));
            Ok(released)
        }
        Some(machine) => {
            let runner = run_environment::resolve_shell_runner(
                &document.assets.execution_environments,
                Some(machine),
                Some(&registered.path),
            )?;
            let machine_key = run_environment::env_key(Some(machine));
            let _repository = gate.begin_workspace_operation(
                WorkspaceKey::new(format!("{machine_key}|{}", registered.path)),
                None,
            )?;
            let _worktree = gate.begin_workspace_mutation(
                WorkspaceKey::new(format!("{machine_key}|{}", worktree.path)),
                None,
            )?;
            let checkout = remote_git::RemoteCheckout {
                runner,
                machine_key,
                root: registered.path.clone(),
            };
            let released = remote_git::release_worktree(&checkout, worktree)?;
            git_flight::forget(&format!("{}|{}", checkout.machine_key, checkout.root));
            Ok(released)
        }
    }
}

#[cfg(not(test))]
#[tauri::command]
async fn prepare_git_discard(
    app: AppHandle,
    state: State<'_, AppState>,
    target: GitTarget,
    paths: Vec<String>,
    include_untracked: bool,
) -> Result<git::GitDiscardPreparation, String> {
    let state = state.inner().clone();
    tauri::async_runtime::spawn_blocking(move || {
        match trusted_git_read_place(&app, &state, &target, "Git discard confirmation request")? {
            GitPlace::Local(operation) => {
                git::prepare_discard(&operation.workspace_path, &paths, include_untracked)
            }
            GitPlace::Remote { checkout, .. } => {
                remote_git::prepare_discard(&checkout, paths, include_untracked)
            }
        }
    })
    .await
    .map_err(|error| format!("The background task that prepares a Git discard failed: {error}"))?
}

#[cfg(not(test))]
#[tauri::command]
async fn execute_git_action(
    app: AppHandle,
    state: State<'_, AppState>,
    target: GitTarget,
    action: git::GitAction,
) -> Result<git::GitActionResult, String> {
    let state = state.inner().clone();
    tauri::async_runtime::spawn_blocking(move || {
        // Resolve trust and acquire the workspace writer while holding the
        // storage lock. A model/tool start racing this action therefore loses
        // atomically at the same coordinator rather than slipping through a
        // check/start gap.
        let place = trusted_git_write_place(&app, &state, &target, "Git 操作请求", "Git")?;
        let result = match &place {
            GitPlace::Local(operation) => git::execute_action(&operation.workspace_path, action),
            GitPlace::Remote { checkout, .. } => remote_git::execute_action(checkout, action),
        };
        // A failed write may still have changed the checkout part of the way.
        git_flight::forget(&place.flight_key());
        result
    })
    .await
    .map_err(|error| format!("The background task that runs a Git operation failed: {error}"))?
}

/// Opens (or reattaches to) an interactive terminal for a conversation.
///
/// `workspace` is the conversation's 1-based workspace address — the same
/// numbering the model's tools use: workspace 1, the project's further
/// workspaces, then the conversation's attached ones. Absent means workspace 1.
/// `shell` picks the shell program; absent is that machine's default.
///
/// `draft_workspace_id` is present when the renderer is asking for its draft —
/// a new task that has no row yet — and names the project the draft is aimed
/// at, the temporary one included. The draft's shells are opened under
/// `conversation_id`, the id it will materialize as. Once the document holds
/// that conversation the parameter is ignored.
// The arguments are the IPC contract's named fields, not a grouping choice.
#[allow(clippy::too_many_arguments)]
#[cfg(not(test))]
#[tauri::command]
fn open_terminal(
    app: AppHandle,
    state: State<'_, AppState>,
    conversation_id: String,
    terminal_id: String,
    cols: u16,
    rows: u16,
    workspace: Option<u32>,
    shell: Option<terminal::TerminalShell>,
    draft_workspace_id: Option<String>,
    on_event: Channel<terminal::TerminalEvent>,
) -> Result<terminal::TerminalOpenResponse, String> {
    let plan = terminal_launch_plan(
        &app,
        state.inner(),
        &conversation_id,
        draft_workspace_id.as_deref(),
        workspace,
        shell,
    )?;
    let opened = state.terminals.open(
        &conversation_id,
        &terminal_id,
        plan.launch,
        cols,
        rows,
        on_event,
        plan.startup_lease,
        plan.command_leases,
    );
    if opened.is_err() && plan.draft {
        state.terminals.release_idle_draft(&conversation_id);
    }
    opened
}

/// Whose terminal is being opened, resolved from the trusted document.
#[cfg(not(test))]
enum TerminalOwner<'a> {
    Conversation {
        project: &'a Workspace,
        conversation: &'a Conversation,
    },
    /// The renderer's draft: no conversation yet, only the project it is aimed
    /// at and the id it will materialize as. It has no worktree — one is made
    /// only once it is real — and no attached workspaces the host knows of.
    Draft { project: &'a Workspace, id: &'a str },
}

#[cfg(not(test))]
impl<'a> TerminalOwner<'a> {
    fn resolve(
        document: &'a AppDocument,
        conversation_id: &'a str,
        draft_workspace_id: Option<&str>,
    ) -> Result<Self, String> {
        let materialized = document.workspaces.iter().any(|workspace| {
            workspace
                .conversations
                .iter()
                .any(|conversation| conversation.id == conversation_id)
        });
        if let Some(workspace_id) = draft_workspace_id.filter(|_| !materialized) {
            let project = document
                .workspaces
                .iter()
                .find(|workspace| workspace.id == workspace_id)
                .ok_or_else(|| "The terminal request's project is not in the document the backend saved".to_owned())?;
            if project.kind == WorkspaceKind::Unsupported {
                return Err("The terminal request's project type is not supported".into());
            }
            return Ok(Self::Draft {
                project,
                id: conversation_id,
            });
        }
        let (project, conversation) =
            trusted_workspace_and_conversation(document, conversation_id, "terminal request")?;
        Ok(Self::Conversation {
            project,
            conversation,
        })
    }

    fn project(&self) -> &'a Workspace {
        match self {
            Self::Conversation { project, .. } | Self::Draft { project, .. } => project,
        }
    }

    /// The directory workspace 1 runs in: the conversation's effective one, or
    /// for a draft the one its conversation will have before any worktree.
    fn anchor(&self, app_data: &Path) -> Result<String, String> {
        match self {
            Self::Conversation {
                project,
                conversation,
            } => effective_workspace_path(app_data, project, conversation),
            Self::Draft { project, id } => workspace_anchor_path(app_data, project, id, None),
        }
    }

    fn workspace_set(
        &self,
        document: &AppDocument,
        anchor: &str,
    ) -> Result<crate::workspace_set::WorkspaceSet, String> {
        match self {
            Self::Conversation {
                project,
                conversation,
            } => conversation_workspace_set(document, project, conversation, anchor),
            Self::Draft { project, .. } => project_workspace_set(
                document,
                project,
                None,
                project.member_workspaces(),
                anchor,
            ),
        }
    }
}

/// A terminal's launch and leases, resolved from one read of the document.
#[cfg(not(test))]
struct TerminalLaunchPlan {
    launch: terminal::TerminalLaunch,
    startup_lease: terminal::TerminalCommandLease,
    command_leases: terminal::TerminalCommandLeaseFactory,
    /// The owner is a draft, now bound to its project in `state.terminals`.
    draft: bool,
}

/// Resolves where a terminal runs and what it holds while it does.
///
/// Workspace `index >= 2` is an entry of the owner's trusted workspace set — a
/// project's further workspace, or one the conversation attached — resolved
/// from the same document read a model run resolves its own set from, so
/// terminal workspace 3 is the directory the model's workspace 3 is. Otherwise
/// it is workspace 1: on another machine, that machine's shell anchored locally
/// at the owner's own directory; on this one, the owner's effective directory.
///
/// A directory on this machine gets a startup lease, taken before the storage
/// lock is released, which binds the resolved directory to the coordinator
/// acquisition the way `trusted_target_workspace_operation` does; every command
/// then holds the workspace shared, attributed to the owner, so a Git write or a
/// worktree release cannot cross it. A remote directory has no checkout here,
/// so its leases are no-ops: the mutex they guard exists for Git operations on
/// this filesystem.
///
/// A draft is bound to its project here, under the same lock, so no save can
/// see its shell before it sees what the shell belongs to.
#[cfg(not(test))]
fn terminal_launch_plan(
    app: &AppHandle,
    state: &AppState,
    conversation_id: &str,
    draft_workspace_id: Option<&str>,
    workspace: Option<u32>,
    shell: Option<terminal::TerminalShell>,
) -> Result<TerminalLaunchPlan, String> {
    let _guard = state
        .storage_lock
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let document = state.document_store.read(&document_path(app)?)?;
    let owner = TerminalOwner::resolve(&document, conversation_id, draft_workspace_id)?;
    let project = owner.project();
    let app_data = app
        .path()
        .app_data_dir()
        .map_err(|error| format!("Could not resolve the app data directory: {error}"))?;
    let anchor = owner.anchor(&app_data)?;
    let (launch, startup_lease, command_leases) = if let Some(index) =
        workspace.filter(|index| *index != 1)
    {
        let workspaces = owner.workspace_set(&document, &anchor)?;
        let entry = workspaces.get(index).ok_or_else(|| {
            let count = workspaces.len();
            ui_text!(
                "终端请求的对话没有工作区 {index}（共 {count} 个）",
                "The terminal's conversation has no workspace {index} (it has {count})"
            )
        })?;
        if entry.is_local() {
            host_terminal_launch(
                state,
                conversation_id,
                &PathBuf::from(&entry.root),
                shell,
                &ui_text!("终端请求的工作区 {index} ", "The terminal's workspace {index}"),
                entry.runner.env(),
            )?
        } else {
            (
                terminal::TerminalLaunch::remote(
                    &entry.runner,
                    &entry.root,
                    Path::new(&anchor),
                    shell,
                )?,
                Box::new(()) as terminal::TerminalCommandLease,
                no_op_terminal_command_leases(),
            )
        }
    } else if project.machine.is_some() && project.kind == WorkspaceKind::Directory {
        // Workspace 1 on another machine: its entry in the set is the
        // conversation's worktree there, or the recorded root.
        let workspaces = owner.workspace_set(&document, &anchor)?;
        let entry = workspaces.primary().ok_or_else(|| {
            ui_text!(
                "终端请求的对话没有工作区 1",
                "The terminal's conversation has no workspace 1"
            )
        })?;
        (
            terminal::TerminalLaunch::remote(&entry.runner, &entry.root, Path::new(&anchor), shell)?,
            Box::new(()) as terminal::TerminalCommandLease,
            no_op_terminal_command_leases(),
        )
    } else {
        // Workspace 1 on this machine, or a temporary workspace, which has no
        // variables of its own.
        let env = owner
            .workspace_set(&document, &anchor)
            .ok()
            .and_then(|workspaces| workspaces.primary().map(|primary| primary.runner.env().clone()))
            .unwrap_or_default();
        host_terminal_launch(
            state,
            conversation_id,
            &PathBuf::from(&anchor),
            shell,
            ui_text::pick("终端请求的工作区", "The terminal's workspace"),
            &env,
        )?
    };
    let draft = matches!(owner, TerminalOwner::Draft { .. });
    if draft {
        state.terminals.bind_draft(conversation_id, &project.id);
    }
    Ok(TerminalLaunchPlan {
        launch,
        startup_lease,
        command_leases,
        draft,
    })
}

/// A shell in `root`, a directory on this machine, with its startup lease and
/// command leases attributed to `owner`.
#[cfg(not(test))]
fn host_terminal_launch(
    state: &AppState,
    owner: &str,
    root: &Path,
    shell: Option<terminal::TerminalShell>,
    label: &str,
    env: &std::collections::BTreeMap<String, String>,
) -> Result<
    (
        terminal::TerminalLaunch,
        terminal::TerminalCommandLease,
        terminal::TerminalCommandLeaseFactory,
    ),
    String,
> {
    let canonical = std::fs::canonicalize(root).map_err(|error| {
        let path = root.display();
        ui_text!(
            "{label}路径不存在或无法访问（{path}）: {error}",
            "{label} does not exist or cannot be opened ({path}): {error}"
        )
    })?;
    let workspace_key = WorkspaceKey::new(canonical);
    let startup_lease: terminal::TerminalCommandLease = Box::new(
        state
            .operation_gate()
            .begin_workspace_operation(workspace_key.clone(), Some(owner.to_owned()))?,
    );
    let launch = terminal::TerminalLaunch::host(root, shell)?.with_workspace_env(env);
    Ok((
        launch,
        startup_lease,
        terminal_command_leases(state, workspace_key, owner.to_owned()),
    ))
}

/// Command leases for a terminal whose directory is not a checkout on this
/// filesystem. The workspace mutex exists for Git operations here, so there is
/// nothing for a remote shell's commands to hold.
#[cfg(not(test))]
fn no_op_terminal_command_leases() -> terminal::TerminalCommandLeaseFactory {
    Arc::new(|| Ok(Box::new(()) as terminal::TerminalCommandLease))
}

/// Command leases for a terminal in a directory on this machine: every command
/// the user runs holds that workspace shared, attributed to the conversation,
/// so a Git write or a worktree release cannot cross it.
#[cfg(not(test))]
fn terminal_command_leases(
    state: &AppState,
    workspace_key: WorkspaceKey,
    conversation_id: String,
) -> terminal::TerminalCommandLeaseFactory {
    let operation_gate = state.operation_gate();
    Arc::new(move || {
        operation_gate
            .begin_workspace_operation(workspace_key.clone(), Some(conversation_id.clone()))
            .map(|operation| Box::new(operation) as terminal::TerminalCommandLease)
    })
}

#[cfg(not(test))]
#[tauri::command]
fn write_terminal(
    state: State<'_, AppState>,
    conversation_id: String,
    terminal_id: String,
    session_id: String,
    data: String,
) -> Result<(), String> {
    state
        .terminals
        .write(&conversation_id, &terminal_id, &session_id, &data)
}

#[cfg(not(test))]
#[tauri::command]
fn resize_terminal(
    state: State<'_, AppState>,
    conversation_id: String,
    terminal_id: String,
    session_id: String,
    cols: u16,
    rows: u16,
) -> Result<(), String> {
    state
        .terminals
        .resize(&conversation_id, &terminal_id, &session_id, cols, rows)
}

#[cfg(not(test))]
#[tauri::command]
fn detach_terminal(
    state: State<'_, AppState>,
    conversation_id: String,
    terminal_id: String,
    session_id: String,
) -> bool {
    state
        .terminals
        .detach(&conversation_id, &terminal_id, &session_id)
}

#[cfg(not(test))]
#[tauri::command]
fn close_terminal(
    state: State<'_, AppState>,
    conversation_id: String,
    terminal_id: String,
) -> bool {
    state.terminals.close(&conversation_id, &terminal_id)
}

/// How many of a conversation's terminals still have a shell running — a
/// draft's included, under the id it will materialize as. The renderer only
/// observes the terminals on screen, so this is what it asks before ending the
/// rest.
#[cfg(not(test))]
#[tauri::command]
fn live_terminal_count(state: State<'_, AppState>, conversation_id: String) -> usize {
    state
        .terminals
        .task_snapshots(&conversation_id)
        .iter()
        .filter(|terminal| terminal.alive)
        .count()
}

/// Asks one running `bash` / `powershell` tool call to stop. Returns false when
/// the command already finished — the row is about to disappear on its own — or
/// when it belongs to another conversation.
#[cfg(not(test))]
#[tauri::command]
fn stop_shell_task(
    state: State<'_, AppState>,
    conversation_id: String,
    shell_task_id: String,
) -> bool {
    state.shell_tasks.request_stop(
        &conversation_id,
        &shell_task_id,
        crate::agents::StopOrigin::User,
    )
}

/// Every shell command this conversation is running right now. Push events carry
/// the live changes; this is how the renderer recovers the set it missed while it
/// had no subscription — a browser-dev reconnect, or a document reload mid-run.
#[cfg(not(test))]
#[tauri::command]
fn list_shell_tasks(
    state: State<'_, AppState>,
    conversation_id: String,
) -> Vec<shell_tasks::ShellTaskSnapshot> {
    state.shell_tasks.task_snapshots(&conversation_id)
}

/// Starts watching one shell command's live output.
///
/// Returns everything retained so far and installs the channel the rest arrives on, both inside
/// one registry critical section — reading the buffer and subscribing as two calls would drop
/// whatever the command printed in between. A command that has already finished answers with its
/// buffer and `live: false`.
#[cfg(not(test))]
#[tauri::command]
fn open_shell_task_output(
    state: State<'_, AppState>,
    conversation_id: String,
    shell_task_id: String,
    on_event: Channel<shell_tasks::ShellOutputEvent>,
) -> Result<shell_tasks::ShellTaskOutputHandle, String> {
    state
        .shell_tasks
        .subscribe_output(&conversation_id, &shell_task_id, on_event)
        .ok_or_else(|| ui_text::pick("该命令已不在任务列表中", "The command is no longer in the task list").to_owned())
}

/// Stops watching. False means the command was already gone, which is not an error: the page that
/// asked has simply outlived its task.
#[cfg(not(test))]
#[tauri::command]
fn detach_shell_task_output(
    state: State<'_, AppState>,
    conversation_id: String,
    shell_task_id: String,
    subscription_id: Option<u64>,
) -> bool {
    state
        .shell_tasks
        .detach_output(&conversation_id, &shell_task_id, subscription_id)
}

/// Reads the memories of a workspace on another machine here, where
/// waiting on that machine holds up nothing else; `trusted_run_request` left it
/// out.
#[cfg(not(test))]
async fn attach_remote_memory(request: RunModelRequest) -> Result<RunModelRequest, String> {
    if !request.memory_enabled() || !api::memory_is_on_another_machine(&request) {
        return Ok(request);
    }
    tauri::async_runtime::spawn_blocking(move || {
        let mut request = request;
        if let Some(prompt) =
            api::run_memory_roots(&request).render_context(&request.prompt_profile)
        {
            request.memory_context_id =
                push_ephemeral_user_context(&mut request, "model_memory", prompt);
        }
        request
    })
    .await
    .map_err(|error| {
        ui_text!(
            "读取另一台机器上的项目记忆失败: {error}",
            "Reading the project memory on another machine failed: {error}"
        )
    })
}

#[cfg(not(test))]
async fn confirm_run_hooks(app: &AppHandle, request: &RunModelRequest) -> Result<(), String> {
    if request.effective_security_level() == SecurityLevel::FullAccess {
        return Ok(());
    }
    // The run's own hooks, then those of each role that chooses its own: a
    // child spawned this turn runs only hooks allowed here
    // (`api::apply_role_capabilities`). Each is listed once, with the roles
    // that bring it when the run does not.
    let mut listed = capabilities::place_hooks(&request.workspaces, request.active_hooks.clone())
        .into_iter()
        .filter(|hook| hook.enabled)
        .map(|hook| (Vec::<&str>::new(), hook))
        .collect::<Vec<_>>();
    for (name, hooks) in &request.role_basis.confirmed_role_hooks {
        let own = hooks
            .iter()
            .filter(|hook| hook.enabled && api::hook_runs_in_subagent(hook.event))
            .cloned()
            .collect();
        for hook in capabilities::place_hooks(&request.workspaces, own) {
            match listed.iter_mut().find(|(_, listed)| listed.id == hook.id) {
                Some((roles, _)) if roles.is_empty() => {}
                Some((roles, _)) => roles.push(name.as_str()),
                None => listed.push((vec![name.as_str()], hook)),
            }
        }
    }
    if listed.is_empty() {
        return Ok(());
    }
    let mut details = String::new();
    for (roles, hook) in &listed {
        let roles = if roles.is_empty() {
            String::new()
        } else {
            let roles = roles.join(", ");
            ui_text::ui_text!(" · 子代理角色 {roles}", " · subagent role {roles}")
        };
        details.push_str(&format!(
            "\n[{}] {}{}{}\n{}{}\n",
            hooks::event_label(hook.event),
            hook.name,
            roles,
            hook.matcher
                .as_deref()
                .map(|matcher| format!(" · matcher={matcher}"))
                .unwrap_or_default(),
            hook.command,
            hook.command_windows
                .as_deref()
                .map(|command| format!("\nWindows: {command}"))
                .unwrap_or_default()
        ));
        // Where it runs, which the person allowing the turn has to see: a
        // workspace's hook in that workspace's folder, on its machine; a
        // global one in the run's own folder here.
        match (&hook.on_machine, &hook.local_place) {
            (Some(place), _) => details.push_str(&ui_text::ui_text!(
                "运行于 {}：{}\n",
                "Runs on {}: {}\n",
                remote_capabilities::machine_label(&place.runner),
                place.cwd
            )),
            (None, Some(place)) => details.push_str(&ui_text::ui_text!(
                "运行于：{}\n",
                "Runs in: {}\n",
                place.cwd
            )),
            (None, None) => details.push_str(&ui_text::ui_text!(
                "运行于：{}\n",
                "Runs in: {}\n",
                request.workspace_path
            )),
        }
    }
    if details.chars().count() > 12_000 {
        return Err(ui_text!(
            "钩子列表超过原生确认框的 12,000 字符上限；请少选一些钩子",
            "The hook list runs past the confirmation dialog's 12,000-character limit; select fewer hooks"
        ));
    }
    let prompt = ui_text!(
        "本轮将按生命周期执行以下钩子命令，每条都写明在哪里运行。模型不能修改这些命令；请核对后仅批准本轮。钩子的输出只保存在本机；只有钩子明确返回的附加上下文（additionalContext，或 SessionStart/UserPromptSubmit 成功时输出的纯文本）会加入模型上下文。\n{details}",
        "This turn runs the hook commands below as its lifecycle reaches them, each where it says. The model cannot change them; check them, then allow this turn only. Hook output stays on this computer; only context a hook explicitly returns (additionalContext, or plain text a successful SessionStart or UserPromptSubmit hook prints) is added to the model's context.\n{details}"
    );
    let title = ui_text::pick("确认本轮生命周期钩子", "Confirm this turn's lifecycle hooks");
    let allow = ui_text::pick("允许本轮", "Allow this turn");
    let cancel = ui_text::pick("取消", "Cancel");
    let dialog_app = app.clone();
    let confirmed = tauri::async_runtime::spawn_blocking(move || {
        dialog_app
            .dialog()
            .message(prompt)
            .title(title)
            .kind(MessageDialogKind::Warning)
            .buttons(MessageDialogButtons::OkCancelCustom(
                allow.into(),
                cancel.into(),
            ))
            .blocking_show()
    })
    .await
    .map_err(|error| {
        ui_text!(
            "打开钩子确认框失败: {error}",
            "Could not open the hook confirmation dialog: {error}"
        )
    })?;
    if confirmed {
        Ok(())
    } else {
        Err(ui_text!(
            "用户取消了本轮生命周期钩子",
            "You cancelled this turn's lifecycle hooks"
        ))
    }
}

/// Composes the host-owned environment and runtime capability sections, without
/// an empty leading separator.
///
/// The environment block leads: where the run happens frames everything the
/// capability sections go on to describe.
fn assemble_system_prompt(environment: &str, runtime_addendum: &str) -> String {
    let mut prompt = String::new();
    append_system_prompt_section(&mut prompt, environment);
    if !runtime_addendum.is_empty() {
        append_system_prompt_section(&mut prompt, runtime_addendum);
    }
    prompt
}

/// A run's environment block: the `# Environment` section unless the
/// conversation turned it off, and the section saying the host's own messages
/// come as user messages when the run's prompt says it.
///
/// What the host's own messages are travels with the environment, so every
/// run's prompt that says it — a child's and a role's included, which are
/// built from this part — says it in the same place. Only user messages need
/// saying, and only to a prompt assembled for a tool that can start a
/// background task ([`host_messages_in_prompt`]): in `box`, the tool's own
/// description says what its results are, and a producer enabled later is
/// told at the point it joins.
fn run_environment_block(
    profile: &prompt_profile::PromptProfile,
    facts: &environment_prompt::EnvironmentFacts,
    environment: bool,
    host_messages_in_user: bool,
) -> String {
    let mut block = if environment {
        environment_prompt::environment_section(profile, facts)
    } else {
        String::new()
    };
    if host_messages_in_user {
        append_system_prompt_section(
            &mut block,
            profile.text(prompt_profile::PromptKey::SystemHostMessages),
        );
    }
    block
}

/// Whether a run's system prompt says how the host's messages and background
/// results arrive (`system.host_messages`): where they come as user messages,
/// and the prompt was assembled for a tool that can start a background task.
///
/// The prompt is what every earlier round was answered against, so what it
/// was assembled for is the conversation's tool-lock pin, set by its first run
/// (`ConversationToolLock::prompt_task_tools`); a conversation with no pin
/// reads the tools it enables now. A producer enabled after the prompt opened
/// without one is told at the round it joins instead
/// (`host_append::host_messages_owed`), so the prompt — and the cache behind
/// it — stays as it was.
fn host_messages_in_prompt(
    container: model::HostMessageContainer,
    pin: Option<bool>,
    enabled_tools: &[String],
) -> bool {
    container == model::HostMessageContainer::User
        && pin.unwrap_or_else(|| enabled_tools.iter().any(|name| agents::produces_tasks(name)))
}

fn append_system_prompt_section(prompt: &mut String, section: &str) {
    if section.trim().is_empty() {
        return;
    }
    if !prompt.trim().is_empty() {
        prompt.push_str("\n\n---\n\n");
    }
    prompt.push_str(section);
}

#[cfg(not(test))]
fn push_ephemeral_user_context(
    request: &mut RunModelRequest,
    label: &str,
    content: String,
) -> Option<String> {
    if content.trim().is_empty() {
        return None;
    }
    let id = format!("ctx_ephemeral_{label}_{}", uuid::Uuid::new_v4().simple());
    request.ephemeral_contexts.push(ContextItem::User {
        id: id.clone(),
        content,
        images: Vec::new(),
        files: Vec::new(),
        created_at: chrono::Utc::now().to_rfc3339(),
    });
    Some(id)
}

#[cfg(test)]
mod prompt_tests {
    use super::assemble_system_prompt;
    use crate::model::ToolDescriptionEntry;
    use crate::prompt_profile::PromptProfile;

    fn profile_with(
        entries: Vec<ToolDescriptionEntry>,
        language: korat_lang::Lang,
    ) -> PromptProfile {
        PromptProfile::from_file(
            "test".into(),
            "Test".into(),
            language,
            Default::default(),
            entries,
        )
    }

    #[test]
    fn system_prompt_joins_environment_and_capabilities_in_order() {
        assert_eq!(
            assemble_system_prompt("# Environment", "SKILL\n---\nMCP\n---\nHOOK"),
            "# Environment\n\n---\n\nSKILL\n---\nMCP\n---\nHOOK"
        );
        assert_eq!(assemble_system_prompt("", "SKILL"), "SKILL");
        assert_eq!(assemble_system_prompt("# Environment", ""), "# Environment");
    }

    #[test]
    fn empty_host_sections_contribute_nothing() {
        assert_eq!(assemble_system_prompt("", ""), "");
        assert_eq!(assemble_system_prompt(" ", "  \n "), "");
        assert_eq!(assemble_system_prompt("", "ADDENDUM"), "ADDENDUM");
    }

    /// The note on the host's messages belongs to a prompt assembled for a
    /// tool that can start a background task, and only where host messages
    /// come as user messages. The conversation's pin, once its first run set
    /// it, decides over the tools enabled now.
    #[test]
    fn the_host_message_note_follows_the_tools_the_prompt_was_assembled_for() {
        use crate::model::HostMessageContainer::{Box, User};
        let tools = |names: &[&str]| names.iter().map(|name| (*name).to_owned()).collect::<Vec<_>>();
        assert!(!super::host_messages_in_prompt(User, None, &tools(&["read", "edit", "web_search"])));
        for producer in ["bash", "powershell", "pwsh", "agent_spawn", "workflow", "preview_start"] {
            assert!(super::host_messages_in_prompt(User, None, &tools(&["read", producer])), "{producer}");
        }
        assert!(!super::host_messages_in_prompt(User, Some(false), &tools(&["bash"])));
        assert!(super::host_messages_in_prompt(User, Some(true), &tools(&["read"])));
        assert!(!super::host_messages_in_prompt(Box, None, &tools(&["bash"])));
        assert!(!super::host_messages_in_prompt(Box, Some(true), &tools(&["bash"])));
    }

    /// The environment switch takes the whole `# Environment` section out and
    /// nothing else: the note on the host's messages stays where it applies.
    #[test]
    fn the_environment_switch_drops_the_section_but_not_the_host_message_note() {
        let profile = PromptProfile::builtin();
        let facts = crate::environment_prompt::EnvironmentFacts {
            working_directory: "/work/repo".into(),
            platform: "linux".into(),
            date: "2026-10-17".into(),
            ..Default::default()
        };
        let section = crate::environment_prompt::environment_section(&profile, &facts);
        let note = profile.text(crate::prompt_profile::PromptKey::SystemHostMessages);
        assert!(section.starts_with("# Environment"), "{section}");

        assert_eq!(super::run_environment_block(&profile, &facts, true, false), section);
        assert_eq!(
            super::run_environment_block(&profile, &facts, true, true),
            format!("{section}\n\n---\n\n{note}")
        );
        assert_eq!(super::run_environment_block(&profile, &facts, false, false), "");
        assert_eq!(super::run_environment_block(&profile, &facts, false, true), note);
    }

    /// The model-visible description of `name` under `profile`: the root of the
    /// schema it would actually receive.
    fn wire_description(profile: &PromptProfile, name: &str) -> String {
        let tools = crate::catalog::tool_catalog_for_language(profile.language);
        let descriptor = tools.iter().find(|tool| tool.name == name).unwrap();
        crate::aisdk::tools::tool_schema(
            descriptor,
            crate::tool_surface::ToolVariant::Standard,
            profile,
            &Default::default(),
        )["description"]
            .as_str()
            .unwrap_or_default()
            .to_owned()
    }

    /// `description` names the slot that holds "what this tool is", which is the
    /// root of its schema. Overriding it has to *replace* the built-in wording —
    /// arriving beside it would leave the model reading both.
    #[test]
    fn trusted_tool_descriptions_replace_the_model_visible_description() {
        // A tool whose built-in description says something: the file and
        // shell tools say nothing, so they could not show it being replaced.
        let canonical = crate::catalog::tool_catalog()
            .into_iter()
            .find(|tool| tool.name == "web_fetch")
            .unwrap();
        let entries = [ToolDescriptionEntry {
            tool_name: " web_fetch ".into(),
            variant: String::new(),
            description: "CUSTOM MODEL DESCRIPTION".into(),
        }];
        let profile = profile_with(entries.to_vec(), korat_lang::Lang::ZH);
        let tools = crate::catalog::tool_catalog_for_language(profile.language);
        let overridden = tools.iter().find(|tool| tool.name == "web_fetch").unwrap();

        assert_eq!(
            wire_description(&profile, "web_fetch"),
            "CUSTOM MODEL DESCRIPTION"
        );
        // The built-in wording is gone, not merely preceded by the override.
        let builtin = wire_description(&PromptProfile::builtin(), "web_fetch");
        assert!(!builtin.is_empty());
        assert!(!wire_description(&profile, "web_fetch").contains(&builtin));
        // The descriptor's own description stays empty: the override lives in
        // the schema root alone.
        assert_eq!(overridden.description, "");
        assert_eq!(overridden.label, canonical.label);
        assert_eq!(overridden.category, canonical.category);
        assert_eq!(overridden.dangerous, canonical.dangerous);
        assert_eq!(overridden.parameters, canonical.parameters);
        // Only the named tool moves.
        assert_eq!(
            wire_description(&profile, "write"),
            wire_description(&PromptProfile::builtin(), "write")
        );
    }

    /// A tool has one slot, `description`, and a blank one is no override. A
    /// profile never gives a built-in descriptor a description of its own: the
    /// schema root is the only place the model reads what a tool is.
    #[test]
    fn blank_descriptions_override_nothing_and_no_descriptor_gains_a_description() {
        let entries = [
            ToolDescriptionEntry {
                tool_name: "read".into(),
                variant: String::new(),
                description: "  ".into(),
            },
            ToolDescriptionEntry {
                tool_name: "write".into(),
                variant: String::new(),
                description: "SCHEMA ONLY".into(),
            },
        ];
        let profile = profile_with(entries.to_vec(), korat_lang::Lang::ZH);

        assert_eq!(
            wire_description(&profile, "read"),
            wire_description(&PromptProfile::builtin(), "read")
        );
        assert_eq!(wire_description(&profile, "write"), "SCHEMA ONLY");
        for tool in crate::catalog::tool_catalog_for_language(profile.language) {
            assert_eq!(tool.description, "", "{} carries its own description", tool.name);
        }
    }

    /// The defect this whole slot exists for: selecting a different profile has
    /// to change what the model is told the tools are. The file below has no
    /// `tools[]` entries, only `prompts`, so if a description did not come from
    /// the registry it would read the same as the built-in's and selecting the
    /// file would do nothing.
    #[test]
    fn a_selected_profile_changes_every_tool_description() {
        let builtin = PromptProfile::builtin();
        let overrides = crate::catalog::tool_catalog()
            .iter()
            .map(|tool| {
                let key = crate::prompt_profile::PromptKey::for_tool_description(
                    &tool.name,
                    crate::tool_surface::ToolVariant::Standard,
                )
                .unwrap_or_else(|| panic!("{} has no description key", tool.name));
                (key, format!("FILE {}", tool.name))
            })
            .collect();
        let file = PromptProfile::from_file(
            "test".into(),
            "Test".into(),
            korat_lang::Lang::EN,
            overrides,
            Vec::new(),
        );
        assert!(builtin.tools.is_empty() && file.tools.is_empty());
        for tool in crate::catalog::tool_catalog() {
            let shipped = wire_description(&builtin, &tool.name);
            let selected = wire_description(&file, &tool.name);
            // The built-in says what its key says, which may be nothing.
            let key = crate::prompt_profile::PromptKey::for_tool_description(
                &tool.name,
                crate::tool_surface::ToolVariant::Standard,
            )
            .unwrap();
            assert_eq!(
                shipped,
                builtin.text(key),
                "{} does not read its built-in description key",
                tool.name
            );
            assert_ne!(selected, shipped, "{} ignores the selected file", tool.name);
            assert!(
                selected.contains(&format!("FILE {}", tool.name)),
                "{}: {selected}",
                tool.name
            );
        }
    }

    #[test]
    fn trusted_tool_catalog_uses_the_resolved_description_language_before_overrides() {
        let english = crate::catalog::tool_catalog_for_language(
            PromptProfile::builtin().language,
        );
        let read = english.iter().find(|tool| tool.name == "read").unwrap();
        // A descriptor's own description is empty in every language; locale
        // changes affect only UI labels.
        assert_eq!(read.description, "");
        assert_eq!(read.label, "Read file");

        let entries = [ToolDescriptionEntry {
            tool_name: "read".into(),
            variant: String::new(),
            description: "CUSTOM ENGLISH DEFAULT".into(),
        }];
        let profile = profile_with(entries.to_vec(), korat_lang::Lang::EN);
        assert_eq!(wire_description(&profile, "read"), "CUSTOM ENGLISH DEFAULT");
        // A file overriding one tool leaves the rest on the built-in.
        assert_eq!(
            wire_description(&profile, "write"),
            wire_description(&PromptProfile::builtin(), "write")
        );
    }
}

/// The body a run or fork works from, as [`conversations::load`] reads it:
/// from the shared memory pool, or from the database when the pool has
/// unloaded it.
///
/// Streaming writes go straight to the database through
/// `api::ConversationSink`, so this is also how a wake run sees the task
/// dispatches that preceded it. Settings still come from the document snapshot,
/// which only commands modify. The snapshot carries no bodies, so there is
/// nothing to fall back to: a body that cannot be read stops the run rather
/// than handing the model an empty history.
fn authoritative_body(
    stored: Result<Option<crate::model::Shared<crate::model::Conversation>>, String>,
    conversation_id: &str,
) -> Result<crate::model::Shared<crate::model::Conversation>, String> {
    match stored {
        Ok(Some(stored)) if stored.id == conversation_id => Ok(stored),
        Ok(_) => Err(format!("The contents of conversation {conversation_id} do not exist")),
        Err(error) => Err(format!("Could not read the contents of conversation {conversation_id}: {error}")),
    }
}

#[cfg(test)]
mod authoritative_body_tests {
    use super::authoritative_body;
    use crate::model::{ContextItem, Conversation};

    fn conversation(id: &str, contexts: Vec<ContextItem>) -> Conversation {
        Conversation {
            id: id.into(),
            title: "t".into(),
            created_at: "2026-08-26T00:00:00.000Z".into(),
            updated_at: "2026-08-26T00:00:00.000Z".into(),
            settings: serde_json::from_value(serde_json::json!({
                "enabledTools": [],
            }))
            .expect("settings"),
            contexts,
            queued_messages: Vec::new(),
            branches: Vec::new(),
            user_aborted_tasks: Vec::new(),
            queue_paused: false,
            worktrees: Vec::new(),
            run_target: None,
            additional_directories: Vec::new(),
            parent_conversation_id: None,
            fork_of: None,
            handoff_of: None,
            preset_id: String::new(),
            template_id: String::new(),
            attached_workspaces: Vec::new(),
        }
    }

    fn user(id: &str) -> ContextItem {
        ContextItem::User {
            id: id.into(),
            content: "hi".into(),
            images: Vec::new(),
            files: Vec::new(),
            created_at: "2026-08-26T00:00:01.000Z".into(),
        }
    }

    fn ids(contexts: &[ContextItem]) -> Vec<String> {
        contexts
            .iter()
            .map(|context| context.id().to_owned())
            .collect()
    }

    /// The stored body is the run's history, whatever its length.
    #[test]
    fn the_stored_body_is_the_history() {
        let stored = conversation("c1", vec![user("a"), user("b"), user("c")]);
        let body = authoritative_body(Ok(Some(stored.into())), "c1").unwrap();
        assert_eq!(ids(&body.contexts), ["a", "b", "c"]);
    }

    /// Nothing stands in for a body that cannot be read: an empty history
    /// would have the model answer a conversation it cannot see.
    #[test]
    fn a_missing_or_unreadable_body_stops_the_run() {
        assert!(authoritative_body(Ok(None), "c1").is_err());
        assert!(authoritative_body(Err("disk".into()), "c1").is_err());
    }

    /// A body for another conversation never substitutes.
    #[test]
    fn a_row_for_another_conversation_never_substitutes() {
        let stored = conversation("other", vec![user("x")]);
        assert!(authoritative_body(Ok(Some(stored.into())), "c1").is_err());
    }
}

/// Renders a resolved workspace set as the `# Environment` block states it.
///
/// The block and the selector read the same list, so the numbers a model is
/// shown are the numbers [`workspace_set::WorkspaceSet::select`] resolves. The
/// machine is carried as a named variant rather than a rendered phrase because
/// the wording belongs to the prompt profile, which is what translates it.
#[cfg(not(test))]
fn environment_workspaces(
    workspaces: &workspace_set::WorkspaceSet,
) -> Vec<environment_prompt::EnvironmentWorkspace> {
    workspaces
        .entries()
        .iter()
        .map(|workspace| environment_prompt::EnvironmentWorkspace {
            number: workspace.index,
            path: workspace.root.clone(),
            machine: environment_machine(workspace),
        })
        .collect()
}

fn environment_machine(
    workspace: &workspace_set::ResolvedWorkspace,
) -> environment_prompt::EnvironmentMachine {
    match &workspace.machine {
        None => environment_prompt::EnvironmentMachine::Host,
        Some(model::RunTarget::Wsl { distro }) => {
            environment_prompt::EnvironmentMachine::Wsl(distro.clone())
        }
        // The catalog name when the machine is still registered; the host
        // address is not a substitute, because a machine the user renamed
        // is the one they recognize by its name. Its OS follows once a probe
        // has found it: the host's own platform, stated below, says nothing
        // about a Windows machine reached over SSH, and which shell tools can
        // name the workspace depends on it.
        Some(model::RunTarget::Ssh { .. }) => environment_prompt::EnvironmentMachine::Ssh(
            match workspace.os {
                Some(os) => format!("{}, {}", workspace.machine_label, os.display_name()),
                None => workspace.machine_label.clone(),
            },
        ),
    }
}

/// The `# Environment` facts for one run.
///
/// A primary workspace on this machine is read from disk. One on another
/// machine is stated from the record alone: `request.workspace_path` is then
/// only the host-side anchor, and nothing about it — its Git status least of
/// all — describes where the model is working.
#[cfg(not(test))]
fn environment_facts(request: &RunModelRequest) -> environment_prompt::EnvironmentFacts {
    let workspaces = environment_workspaces(&request.workspaces);
    // The set says whether workspace 1 is a worktree after the same fallbacks
    // the calls take: a recorded worktree whose directory is gone resolved to
    // the workspace root, and the block must not claim otherwise.
    let is_worktree = request
        .workspaces
        .primary()
        .is_some_and(|primary| primary.is_worktree);
    match request.workspaces.primary() {
        Some(primary) if !primary.is_local() => environment_prompt::EnvironmentFacts::collect_remote(
            &primary.root,
            environment_machine(primary),
            is_worktree,
            workspaces,
        ),
        _ => environment_prompt::EnvironmentFacts::collect(
            Path::new(&request.workspace_path),
            is_worktree,
            workspaces,
        ),
    }
}

#[cfg(not(test))]
fn trusted_run_request(
    app: &AppHandle,
    state: &State<'_, AppState>,
    request_id: &str,
    mut request: RunModelRequest,
) -> Result<RunModelRequest, String> {
    // The run ID comes only from `run_model`'s parameter. Accepting one in the
    // request body would let callers claim another run's turn.
    request.request_id = request_id.to_owned();
    // The registry generation this run's scan of the role files starts at,
    // taken before any of them is read (`agent_roles::publish_scan`).
    let roles_started = agent_roles::scan_generation(&state.agent_roles);
    // Each workspace on another machine provides its own skills, servers and
    // hooks, read there. That read waits on the machine, so it happens before
    // the storage lock is taken, not under it; the files are the machine's
    // either way.
    let remote_capabilities = prefetch_remote_capabilities(app, state, &request.conversation_id);
    let _guard = state
        .storage_lock
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let anchor = document_path(app)?;
    let document = state.document_store.read(&anchor)?;
    let provider = document
        .assets
        .api_providers
        .iter()
        .find(|provider| provider.id == request.provider.id)
        .cloned()
        .ok_or_else(|| provider_not_saved(&request.provider.id))?;
    if !provider.enabled {
        let name = &provider.name;
        return Err(ui_text!(
            "API 提供商 {name} 已停用",
            "Provider {name} is turned off"
        ));
    }
    if provider.family != request.provider.family
        || provider.base_url.trim_end_matches('/')
            != request.provider.base_url.trim_end_matches('/')
    {
        return Err(provider_not_yet_saved_as_shown());
    }
    let (workspace, conversation) =
        trusted_workspace_and_conversation(&document, &request.conversation_id, "model request")?;
    // The provider and model must match the persisted provider's selected model;
    // renderer request bodies cannot expand this authority.
    let model = {
        let active_model_id = provider
            .active_model_id
            .as_deref()
            .ok_or_else(|| {
                let name = &provider.name;
                ui_text!(
                    "API 提供商 {name} 尚未选择模型",
                    "Provider {name} has no model chosen"
                )
            })?;
        if request.model.id != active_model_id {
            let requested = &request.model.id;
            return Err(ui_text!(
                "请求模型 {requested} 与提供商已保存的当前模型 {active_model_id} 不一致；请等待设置保存后重试",
                "The model asked for, {requested}, differs from the provider's saved model {active_model_id}; wait for the settings to save and try again"
            ));
        }
        provider
            .models
            .iter()
            .find(|model| model.id == active_model_id)
            .cloned()
            .ok_or_else(|| {
                ui_text!(
                    "当前模型 {active_model_id} 不在已保存的提供商配置中",
                    "The current model {active_model_id} is not in the saved provider settings"
                )
            })?
    };
    let app_data = app
        .path()
        .app_data_dir()
        .map_err(|error| format!("Could not resolve the app data directory: {error}"))?;
    // The prompt profile decides every host-authored text in this run: the
    // conversation's selected file, or the built-in English profile.
    let profile = capabilities::resolve_prompt_profile(&document, conversation, &app_data);
    let mut runtime =
        capabilities::runtime_context_with(&document, conversation, &profile, &remote_capabilities)?;
    // The role files this scan read are what this run's children resolve
    // their roles against; a level it could not read keeps the roles it had.
    // Published at the end, off the storage lock.
    let role_levels = std::mem::take(&mut runtime.role_levels);
    let scanned_roles = std::mem::take(&mut runtime.agent_roles);
    let app_data_path = app_data.to_string_lossy().into_owned();
    let workspace_path = effective_workspace_path(&app_data, workspace, conversation)?;
    // The profile does not touch these descriptors: a tool's description is the
    // root of its JSON Schema, where `PromptProfile::from_file` has already
    // folded the file's `description` over the built-in wording.
    let tools = catalog::tool_catalog_for_language(profile.language);
    let available_tool_names = tools
        .iter()
        .map(|tool| tool.name.as_str())
        .collect::<HashSet<_>>();

    request.provider = provider;
    // The effective web-search view combines conversation behavior with the
    // persisted external-service catalog and selection. The family decides what
    // the conversation's own model can do for itself, which is what a `Native`
    // selection is resolved against.
    request.web_search = model::WebSearchSettings::effective(
        &conversation.settings.web_search,
        &document.assets.web_search,
        request.provider.family.native_web(),
    );
    request.model = model;
    request.workspace_id = workspace.id.clone();
    request.workspace_path = workspace_path;
    // Extra directories widen this run's filesystem boundary, so they are taken
    // from the persisted project and conversation rather than from the request
    // the renderer sent. Every entry was authorized through the host's directory
    // picker, and `storage::validate_workspace_authorizations` re-checks that on
    // each save.
    //
    // The numbered workspaces this run addresses: the project's workspace 1, its
    // further workspaces, then the conversation's attached ones. Resolved here,
    // from the same atomic read of the document, so the machine catalog a call
    // dispatches to cannot change between this snapshot and the calls the turn
    // makes. A deleted SSH machine fails the resolution explicitly rather than
    // silently running locally.
    request.workspaces =
        conversation_workspace_set(&document, workspace, conversation, &request.workspace_path)?
            .with_imports(state.instruction_imports(&conversation.id));
    // The run's own shell environment is workspace 1's machine. The persisted
    // `run_target` is no longer read: its picker is gone from the composer, so a
    // stale value — one naming a deleted SSH machine, say — would fail every run
    // with nothing left in the interface to clear it.
    request.run_environment = request.workspaces.primary_runner();
    // The local path guard trusts every workspace on this machine. A workspace on
    // another machine is not a path in this filesystem, so it never widens the
    // local boundary — the tool that reaches it goes through that machine's shell.
    request.additional_directories = request.workspaces.local_roots();
    request.ephemeral_contexts.clear();
    request.enabled_tools = conversation
        .settings
        .enabled_tools
        .iter()
        .filter(|name| available_tool_names.contains(name.as_str()))
        .cloned()
        .collect();
    // Dynamic conversation settings and preset selection are trusted from the same atomic
    // persisted snapshot as provider/model/workspace policy, rather than renderer-supplied data.
    // Host-rendered sections are stable for the run; timeline system cards are
    // appended separately by the wire layer as dynamic context.
    let environment_facts = environment_facts(&request);
    let environment_enabled = conversation.settings.environment_prompt_enabled;
    // Read off the conversation's own list, before the host derives anything
    // from it: no derived tool starts a task.
    let host_messages_in_user = host_messages_in_prompt(
        conversation.settings.host_message_container,
        conversation
            .settings
            .tool_lock
            .as_ref()
            .and_then(|lock| lock.prompt_task_tools),
        &request.enabled_tools,
    );
    request.host_messages_in_prompt = host_messages_in_user;
    let environment = run_environment_block(
        &profile,
        &environment_facts,
        environment_enabled,
        host_messages_in_user,
    );
    request.assembled_system_prompt = assemble_system_prompt(&environment, &runtime.addendum);
    // A role with skills, servers or hooks of its own is resolved when it is
    // spawned, against this run's half of them; one with a tool-description
    // file of its own words this run's facts in it.
    request.role_basis = std::sync::Arc::new(capabilities::RoleBasis {
        environment,
        prompt_profile_id: profile.id.clone(),
        environment_facts,
        environment_enabled,
        host_messages_in_user,
        skill_ids: conversation.settings.skill_ids.clone(),
        mcp_ids: conversation.settings.mcp_ids.clone(),
        hook_ids: conversation.settings.hook_ids.clone(),
        skill_tool: conversation.settings.skill_tool_enabled,
        confirmed_role_hooks: runtime.role_hooks,
    });
    request.prompt_profile = std::sync::Arc::new(profile);
    // A nonempty `runtime_context` means skill bodies were withheld from the
    // system prompt and must be loaded through the `skill` tool.
    request.skills = runtime.skills;
    // Skills selected after this conversation's prompt was opened. `run_model`
    // turns each into one system message, once.
    request.added_skills = runtime.added_skills;

    // The two memory tiers are per-conversation switches, hydrated here from
    // the same trusted persisted snapshot as provider/model/workspace policy.
    // The renderer never asserts them and the model never sees them as
    // arguments.
    request.global_memory_enabled = conversation.settings.global_memory_enabled;
    request.project_memory_enabled = conversation.settings.project_memory_enabled;
    request.memory_context_id = None;
    request.project_memory_context_id = None;
    request.agent_definition_binding = None;
    request.inherits_parent_model_memory = false;
    request.fork_model_binding = None;
    // Read bodies from the conversation store because streaming persistence
    // bypasses command-layer snapshot refreshes, and the snapshot carries no
    // bodies anyway; wake runs have no user turn to advance it.
    let stored = authoritative_body(
        conversations::load(&anchor, &request.conversation_id),
        &request.conversation_id,
    )?;
    let mut reserved_subagent_names = api::subagent_names_in_contexts(&stored.contexts);
    for branch in &stored.branches {
        reserved_subagent_names.extend(api::subagent_names_in_contexts(&branch.contexts));
    }
    request.subagent_reserved_names = reserved_subagent_names.into_iter().collect();
    request.subagent_reserved_names.sort();
    request.memory_run_id = Some(request_id.to_owned());
    request.context_load_actor_name = None;

    // Memory tools never come from the conversation's enabled-tool list; the
    // switches derive them. Strip all six first so a stale persisted name can
    // never survive a tier the user turned off, then re-add exactly the three
    // that each enabled tier owns.
    request
        .enabled_tools
        .retain(|name| !is_memory_tool_name(name));
    if request.memory_enabled() {
        // Both tiers come from host-trusted directories: the platform home for
        // global memory and this run's own workspace for project memory. A
        // tier with no directory simply contributes nothing, and a tier the
        // conversation left off is never read at all. Project memory on
        // another machine is read by `attach_remote_memory` instead,
        // off this lock.
        if !api::memory_is_on_another_machine(&request) {
            let roots = api::run_memory_roots(&request);
            if let Some(prompt) = roots.render_context(&request.prompt_profile) {
                request.memory_context_id =
                    push_ephemeral_user_context(&mut request, "model_memory", prompt);
            }
        }
        for tier in [
            korat_memory::MemoryTier::Global,
            korat_memory::MemoryTier::Project,
        ] {
            if !request.memory_tier_access().allows(tier) {
                continue;
            }
            request.enabled_tools.extend(
                korat_memory::tool_names_for_tier(tier)
                    .iter()
                    .map(|name| (*name).to_owned()),
            );
        }
    }
    // The two task-runtime tools follow the same rule as memory: never taken
    // from the persisted list, always re-derived. See
    // `agents::apply_task_runtime_tools` for the strip-then-derive rule itself.
    // What the host's own messages come in, which `box` follows: the
    // conversation's setting, never a renderer-supplied request field.
    request.host_message_container = conversation.settings.host_message_container;
    agents::apply_task_runtime_tools(&mut request.enabled_tools, request.host_message_container);
    // Same rule for `send_message`, driven by the conversation's
    // subagent-communication switch and by `agent_spawn` being among the tools
    // the conversation itself enables (`request.enabled_tools` holds nothing
    // the host derived about `agent_spawn`, and a stale `send_message` in the
    // persisted list cannot make the answer yes). The answer rides on the
    // request: it is what the run's children copy
    // (`api::agent_child_template`) to decide whether they hold
    // `subagent_update`. Never taken from the request the renderer sent.
    request.subagent_messaging = agents::subagent_messaging_granted(
        conversation.settings.subagent_messaging_enabled,
        &request.enabled_tools,
    );
    agents::apply_subagent_messaging_tool(&mut request.enabled_tools, request.subagent_messaging);
    // Same rule for the two web tools, driven by the conversation's single
    // web-access switch rather than by two checkboxes. Which of the pair this
    // grants depends on the backend that just resolved above, so it has to run
    // after `request.web_search`.
    request.web_search_enabled = conversation.settings.web_search_enabled;
    crate::web_search::apply_web_tools(
        &mut request.enabled_tools,
        request.web_search_enabled,
        &request.web_search,
    );
    // Same rule for the plan tools, except that there is nothing to derive
    // here: their availability follows the plan-mode switch and the transcript
    // (`plan_tools` below), so `aisdk::tools::enabled_tools` derives them per
    // step and this list only has to stop carrying a stale name.
    request
        .enabled_tools
        .retain(|name| !plan_mode::is_plan_mode_tool_name(name));
    // And for the handoff tools, which the run derives from the conversation's
    // notebook and its threshold (`handoff::HandoffRun`).
    request
        .enabled_tools
        .retain(|name| !handoff::is_handoff_tool_name(name));
    // Same rule again for `skill`, and it must run after the filter above:
    // `skill` IS in the catalog, so a stale persisted name would otherwise
    // survive `available_tool_names` into a conversation that turned the switch
    // back off.
    capabilities::apply_skill_tool(&mut request.enabled_tools, request.skills.len());
    // `tool_search` follows the same strip-then-derive rule, but the deriving
    // half cannot happen here: it is conditioned on tools whose names only
    // exist once the MCP servers answer, which is `api::attach_mcp_tools`. So
    // this half only guarantees a stale persisted name cannot survive into a
    // run that has nothing to withhold.
    request
        .enabled_tools
        .retain(|name| name != capabilities::TOOL_SEARCH_TOOL);
    // Whether this run withholds MCP tool schemas: the conversation's switch,
    // which the settings panel guards against rewriting a warm cache. Never on
    // a model that cannot take a tool mid-conversation: a schema `tool_search`
    // hands out joins the tool set mid-run, which such a model's protocol has
    // no way to append (`tool_append::appends_tools`). Every MCP schema is
    // declared up front there instead.
    request.mcp_tool_discovery = conversation.settings.mcp_tool_discovery_enabled
        && crate::tool_append::appends_tools(&request.provider, &request.model);
    // The file write guards follow the conversation's switch; the read record
    // a top-level run consults is the conversation's own scope.
    request.file_guard = model::FileGuard {
        enabled: conversation.settings.file_write_guards_enabled,
        scope: String::new(),
        parent_scope: None,
    };
    request.reasoning_effort = conversation.settings.reasoning_effort;
    request.security_level = conversation.settings.security_level;
    let plan_mode = conversation.settings.plan_mode_enabled;
    // Conversation history is provider input, not presentation data. Bind the
    // run to the same committed snapshot that supplied provider, model,
    // workspace and approval policy. A compromised renderer may display or
    // propose edits, but it cannot inject an unsaved/forged tool success
    // receipt directly into the next provider request.
    //
    request.contexts = stored.contexts.clone();
    // Plan mode as the switch stands now, in the cell every later boundary
    // reads: the user may flip it mid-turn, and an approved plan turns it off.
    // The pair is offered while it is on, and stays once the transcript has
    // had it (`plan_mode::derived_tools`).
    request.live_plan_mode = Some(state.live_plan_mode_for_run(&request.conversation_id, plan_mode));
    request.plan_tools = plan_mode || plan_mode::transcript_offered_tools(&request.contexts);
    request.app_data_path = app_data_path;
    // The servers to dial were resolved with the skills and hooks above, from
    // the same workspace-scoped scan of `mcp.json`.
    request.mcp_servers = runtime.mcp_servers;
    request.mcp_prompt_section = runtime.mcp_section;
    request.mcp_bindings.clear();
    request.active_hooks = runtime.hooks;
    capabilities::place_in_workspace(&mut request, workspace.kind == model::WorkspaceKind::Directory);
    // Tool descriptors are executable policy, not presentation data. Start from the canonical
    // catalog and apply only the separately persisted model-facing description override; never
    // trust a renderer-supplied descriptor that could relabel PowerShell or change its schema.
    request.tools = tools;
    workflow_tools::call::attach(&mut request, &conversation.settings.workflow_tools);
    request.closed_tools = crate::tool_append::closed_tools(&request, &conversation.settings);
    // The role files go to the registry under the named-agent fence, which
    // waits for any child between validating its role and acting on it — so
    // only once the storage lock is let go, which nothing of that wait needs.
    // This run's children are spawned after it returns, so they resolve
    // against what it read (unless a role was saved or deleted meanwhile,
    // which then wins).
    drop(_guard);
    agent_roles::publish_scan(
        &state.definition_authority_lock,
        &state.agent_roles,
        roles_started,
        &role_levels,
        scanned_roles,
    );
    Ok(request)
}

/// Reads the levels of `conversation_id`'s capabilities that are on another
/// machine (those of its workspaces on WSL or an SSH machine), holding the
/// storage lock only to look them up. Nothing to read, or a
/// conversation the document no longer has, reads as nothing: the trusted
/// request that follows refuses what needs refusing.
#[cfg(not(test))]
fn prefetch_remote_capabilities(
    app: &AppHandle,
    state: &State<'_, AppState>,
    conversation_id: &str,
) -> capabilities::RemoteReads {
    let levels = {
        let _guard = state
            .storage_lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let Ok(anchor) = document_path(app) else {
            return Default::default();
        };
        let Ok(document) = state.document_store.read(&anchor) else {
            return Default::default();
        };
        let Some(conversation) = document
            .workspaces
            .iter()
            .flat_map(|workspace| workspace.conversations.iter())
            .find(|conversation| conversation.id == conversation_id)
        else {
            return Default::default();
        };
        capabilities::levels_for_conversation(&document, conversation)
    };
    capabilities::read_remote_levels(&levels, remote_capabilities::RUN_TIMEOUT, false)
}

/// Replaces a renderer-supplied provider with its persisted version.
///
/// `fetch_models` relies on this trust boundary: request destination, protocol,
/// and credential identity come only from the host snapshot. `enabled` is
/// intentionally not checked because this is a configuration action;
/// conversation requests enforce enabled status separately.
#[cfg(not(test))]
fn trusted_provider(
    app: &AppHandle,
    state: &State<'_, AppState>,
    requested: &ApiProvider,
) -> Result<ApiProvider, String> {
    let _guard = state
        .storage_lock
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let document = state.document_store.read(&document_path(app)?)?;
    let stored = document
        .assets
        .api_providers
        .iter()
        .find(|provider| provider.id == requested.id)
        .ok_or_else(|| provider_not_saved(&requested.id))?;
    if stored.family != requested.family
        || stored.base_url.trim_end_matches('/') != requested.base_url.trim_end_matches('/')
    {
        return Err(provider_not_yet_saved_as_shown());
    }
    Ok(stored.clone())
}

#[cfg(not(test))]
struct TrustedConversationPolicy {
    workspace_path: String,
    /// Extra directories this conversation was granted. They widen the
    /// filesystem boundary exactly as the workspace does, so a manually executed
    /// tool card is classified against the same set a model run is.
    additional_directories: Vec<String>,
    security_level: SecurityLevel,
    enabled_tools: Vec<String>,
    tools: Vec<ToolDescriptor>,
    /// Trusted shell environment of workspace 1's machine, taken from
    /// `workspaces`; it is never supplied in the renderer request body.
    run_environment: crate::run_environment::ShellRunner,
    /// The numbered workspaces this conversation addresses, resolved from the
    /// same persisted record a model run reads. A manually executed tool card
    /// carries a `workspace` argument like any other call, and it must select
    /// from exactly the set the model was offered.
    workspaces: crate::workspace_set::WorkspaceSet,
    /// The conversation's selected profile. A manually executed tool card writes
    /// its result into the same conversation a model run would, so it has to be
    /// worded by the same profile; resolving it here keeps the IPC path from
    /// silently falling back to the built-in English wording.
    prompt_profile: prompt_profile::PromptProfile,
    /// The app's UI language, which words the approval card. The profile above
    /// is the model's language and may differ.
    ui_language: korat_lang::Lang,
}

#[cfg(not(test))]
#[derive(Clone, Copy)]
enum TrustedWorkspaceAccess {
    Shared,
    Exclusive,
}

#[cfg(not(test))]
struct TrustedWorkspaceOperation {
    workspace_path: PathBuf,
    /// The canonical form the lease is keyed by.
    canonical_path: PathBuf,
    /// Held, never read: the operation owns the workspace for as long as it lives.
    _lease: Box<dyn Send>,
}

/// A Git or file request's checkout, as the trusted document places it.
#[cfg(not(test))]
struct ResolvedCheckout {
    /// Machine the checkout is on; `None` for this one.
    machine: Option<model::RunTarget>,
    /// Its root on that machine: the conversation's worktree of the workspace
    /// when it has a usable one, the registered directory otherwise.
    root: String,
    /// The project workspace the checkout belongs to, as registered.
    registered: model::AttachedWorkspace,
    /// The conversation the request is made for, which a lease is attributed to.
    attribution: Option<String>,
    /// Conversations whose model runs may be writing this checkout — every one
    /// working in the registered directory rather than a worktree of its own —
    /// which a Git write has to wait for.
    writers: Vec<String>,
}

/// Where the project's workspace 1 is registered.
#[cfg(not(test))]
fn primary_location(workspace: &Workspace) -> model::AttachedWorkspace {
    model::AttachedWorkspace {
        machine: workspace.machine.clone(),
        path: workspace.path.clone(),
    }
}

/// The worktree that stands in for the project workspace at 1-based
/// `position`, registered at `registered`, when it can.
///
/// On this machine its directory must still exist: a stale record falls back
/// to the registered directory rather than make the conversation unusable. On
/// another machine the record is trusted — checking would put a round trip to
/// the machine in front of every tool call — and a worktree that has gone is
/// reported by the first thing run in it, and released like any other.
#[cfg(not(test))]
fn usable_worktree<'a>(
    conversation: &'a Conversation,
    position: usize,
    registered: &model::AttachedWorkspace,
) -> Option<&'a ConversationWorktree> {
    conversation
        .worktree_for(position, registered)
        .filter(|worktree| registered.machine.is_some() || Path::new(&worktree.path).is_dir())
}

/// The conversations of `workspace` working in the project workspace at
/// `position` itself rather than in a worktree of it.
#[cfg(not(test))]
fn conversations_at_registered_root(
    workspace: &Workspace,
    position: usize,
    registered: &model::AttachedWorkspace,
) -> Vec<String> {
    workspace
        .conversations
        .iter()
        .filter(|conversation| usable_worktree(conversation, position, registered).is_none())
        .map(|conversation| conversation.id.clone())
        .collect()
}

/// Places a Git or file target's checkout from the trusted document.
///
/// A conversation target is the conversation's own checkout of the project
/// workspace it names — its worktree when it has one — and a workspace target
/// the workspace's registered directory. A temporary project has only its
/// conversation's scratch directory.
#[cfg(not(test))]
fn resolve_checkout(
    document: &AppDocument,
    app_data: &Path,
    target: &GitTarget,
    request_label: &str,
) -> Result<ResolvedCheckout, String> {
    use workspace_lookup::ResolvedGitTarget;
    let resolved = workspace_lookup::resolve_git_target(document, target, request_label)?;
    let (workspace, conversation, position, registered) = match resolved {
        ResolvedGitTarget::Conversation {
            workspace,
            conversation,
            member,
        } => match member {
            Some(member) => (
                workspace,
                Some(conversation),
                member.position,
                member.workspace.clone(),
            ),
            None => (workspace, Some(conversation), 1, primary_location(workspace)),
        },
        ResolvedGitTarget::Workspace { workspace, member } => match member {
            Some(member) => (workspace, None, member.position, member.workspace.clone()),
            None => (workspace, None, 1, primary_location(workspace)),
        },
    };
    if workspace.kind != WorkspaceKind::Directory {
        // Only a conversation target reaches a temporary project; its checkout
        // is the conversation's own scratch directory on this machine.
        let conversation = conversation.ok_or_else(|| format!("The {request_label} can only address directory workspaces"))?;
        return Ok(ResolvedCheckout {
            machine: None,
            root: effective_workspace_path(app_data, workspace, conversation)?,
            registered,
            attribution: Some(conversation.id.clone()),
            writers: Vec::new(),
        });
    }
    let worktree = conversation.and_then(|conversation| usable_worktree(conversation, position, &registered));
    let writers = match worktree {
        Some(_) => Vec::new(),
        None => conversations_at_registered_root(workspace, position, &registered),
    };
    Ok(ResolvedCheckout {
        machine: registered.machine.clone(),
        root: worktree
            .map(|worktree| worktree.path.clone())
            .unwrap_or_else(|| registered.path.clone()),
        attribution: conversation.map(|conversation| conversation.id.clone()),
        writers,
        registered,
    })
}

/// A checkout on this machine under the lease `access` asks for.
#[cfg(not(test))]
fn lease_local_checkout(
    state: &AppState,
    checkout: ResolvedCheckout,
    access: TrustedWorkspaceAccess,
    write_surface: Option<&str>,
) -> Result<TrustedWorkspaceOperation, String> {
    let workspace_path = PathBuf::from(&checkout.root);
    // Evaluate before leasing under the storage lock to avoid missing a run that
    // will write next and to preserve the specific conflict reason.
    if let Some(surface) = write_surface {
        reject_git_write_during_model_run(state, &checkout, surface)?;
    }
    let canonical_path = std::fs::canonicalize(&workspace_path).map_err(|error| {
        ui_text!(
            "工作区路径不存在或无法访问（{}）：{error}",
            "The workspace folder does not exist or cannot be opened ({}): {error}",
            workspace_path.display()
        )
    })?;
    let workspace_key = WorkspaceKey::new(canonical_path.clone());
    let operation_gate = state.operation_gate();
    let lease: Box<dyn Send> = match access {
        TrustedWorkspaceAccess::Shared => Box::new(
            operation_gate.begin_workspace_operation(workspace_key, checkout.attribution.clone())?,
        ),
        TrustedWorkspaceAccess::Exclusive => Box::new(
            operation_gate.begin_workspace_mutation(workspace_key, checkout.attribution.clone())?,
        ),
    };
    Ok(TrustedWorkspaceOperation {
        workspace_path,
        canonical_path,
        _lease: lease,
    })
}

/// A checkout on this filesystem, for what can only act on one: the file
/// pane and the browser's file picker.
#[cfg(not(test))]
fn trusted_target_workspace_operation(
    app: &AppHandle,
    state: &AppState,
    target: &GitTarget,
    request_label: &str,
    access: TrustedWorkspaceAccess,
    write_surface: Option<&str>,
) -> Result<TrustedWorkspaceOperation, String> {
    // The storage lock binds the persisted conversation/workspace mapping to
    // the coordinator acquisition. A concurrent save/reset can therefore only
    // happen wholly before this operation or after its lease has been stored.
    let _guard = state
        .storage_lock
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let document = state.document_store.read(&document_path(app)?)?;
    let app_data = app
        .path()
        .app_data_dir()
        .map_err(|error| format!("Could not resolve the app data directory: {error}"))?;
    let checkout = resolve_checkout(&document, &app_data, target, request_label)?;
    // A workspace on another machine has no checkout here, and resolving its
    // path locally would act on whatever sits at the same spelling on this host.
    if let Some(machine) = &checkout.machine {
        return Err(format!(
            "The workspace of the {request_label} is on another machine ({}); file operations on this computer cannot reach it",
            workspace_machine_label(&document.assets.execution_environments, machine)
        ));
    }
    lease_local_checkout(state, checkout, access, write_surface)
}

/// The name a message shows for a machine: the distribution, or the SSH
/// machine's catalog name — its id when the catalog no longer has it.
#[cfg(not(test))]
fn workspace_machine_label(
    assets: &model::ExecutionEnvironmentAssets,
    machine: &model::RunTarget,
) -> String {
    match machine {
        model::RunTarget::Wsl { distro } => format!("WSL: {distro}"),
        model::RunTarget::Ssh { machine_id } => format!(
            "SSH: {}",
            assets
                .ssh_machines
                .iter()
                .find(|candidate| candidate.id == *machine_id)
                .map(|candidate| candidate.name.as_str())
                .unwrap_or(machine_id)
        ),
    }
}

#[cfg(not(test))]
fn trusted_conversation_policy(
    app: &AppHandle,
    state: &AppState,
    requested_conversation: &str,
    request_label: &str,
) -> Result<TrustedConversationPolicy, String> {
    let _guard = state
        .storage_lock
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let document = state.document_store.read(&document_path(app)?)?;
    trusted_conversation_policy_from_document(app, &document, requested_conversation, request_label)
}

#[cfg(not(test))]
fn trusted_conversation_policy_from_document(
    app: &AppHandle,
    document: &AppDocument,
    requested_conversation: &str,
    request_label: &str,
) -> Result<TrustedConversationPolicy, String> {
    let (workspace, conversation) =
        trusted_workspace_and_conversation(document, requested_conversation, request_label)?;
    let app_data = app
        .path()
        .app_data_dir()
        .map_err(|error| format!("Could not resolve the app data directory: {error}"))?;
    let workspace_path = effective_workspace_path(&app_data, workspace, conversation)?;
    let prompt_profile = capabilities::resolve_prompt_profile(document, conversation, &app_data);
    let tools = catalog::tool_catalog_for_language(prompt_profile.language);
    let available_tool_names = tools
        .iter()
        .map(|tool| tool.name.as_str())
        .collect::<HashSet<_>>();
    let enabled_tools = conversation
        .settings
        .enabled_tools
        .iter()
        .filter(|name| available_tool_names.contains(name.as_str()))
        .cloned()
        .collect();
    // Resolved exactly as `trusted_run_request` resolves a model run's set, so a
    // manually executed tool card addresses the same numbered list.
    let workspaces = conversation_workspace_set(document, workspace, conversation, &workspace_path)?
        .with_imports(app.state::<AppState>().instruction_imports(&conversation.id));
    let run_environment = workspaces.primary_runner();
    Ok(TrustedConversationPolicy {
        workspace_path,
        additional_directories: workspaces.local_roots(),
        security_level: conversation.settings.security_level,
        enabled_tools,
        tools,
        run_environment,
        workspaces,
        prompt_profile,
        ui_language: document.global_settings.app_language,
    })
}

#[cfg(not(test))]
fn trusted_workspace_and_conversation<'a>(
    document: &'a AppDocument,
    conversation_id: &str,
    request_label: &str,
) -> Result<(&'a Workspace, &'a Conversation), String> {
    workspace_lookup::find_workspace_for_conversation(document, conversation_id, request_label)
}

#[cfg(not(test))]
fn effective_workspace_path(
    app_data: &Path,
    workspace: &Workspace,
    conversation: &Conversation,
) -> Result<String, String> {
    workspace_anchor_path(
        app_data,
        workspace,
        &conversation.id,
        conversation.worktree_for(1, &primary_location(workspace)),
    )
}

/// [`effective_workspace_path`] for an owner that may not be a conversation yet:
/// `owner_id` keys the scratch directories, and `worktree` is the owner's
/// isolated checkout, if it has one.
#[cfg(not(test))]
fn workspace_anchor_path(
    app_data: &Path,
    workspace: &Workspace,
    owner_id: &str,
    worktree: Option<&model::ConversationWorktree>,
) -> Result<String, String> {
    match workspace.kind {
        WorkspaceKind::Directory => {
            if workspace.path.trim().is_empty() {
                return Err(format!("The path of workspace {} is empty", workspace.id));
            }
            // A directory on another machine is not a path in this filesystem.
            // The host still needs a local directory for its own subsystems —
            // preview, LSP, image staging, the shell's cwd file — so such a
            // conversation anchors in its own scratch directory, and the
            // remote root — or the worktree standing in for it — reaches the
            // tools, the instruction files and project memory through the
            // workspace set instead.
            if workspace.machine.is_some() {
                return workspace_dirs::ensure_remote_workspace_anchor(app_data, owner_id)
                    .map(|path| path.to_string_lossy().into_owned());
            }
            // An isolated worktree is this conversation's trusted directory; all
            // of its tool calls must resolve there.
            //
            // Fall back to the workspace root when a registered directory no
            // longer exists; stale records must not make conversations unusable.
            if let Some(worktree) = worktree {
                let path = Path::new(&worktree.path);
                if path.is_dir() {
                    return Ok(worktree.path.clone());
                }
            }
            Ok(workspace.path.clone())
        }
        WorkspaceKind::Temporary => {
            if workspace.id != "__temporary__" {
                return Err("The temporary workspace's conversation is not in the reserved temporary workspace".into());
            }
            workspace_dirs::ensure_temporary_workspace(app_data, owner_id)
                .map(|path| path.to_string_lossy().into_owned())
        }
        WorkspaceKind::Unsupported => Err(format!("The type of workspace {} is not supported", workspace.id)),
    }
}

/// A conversation's numbered workspaces, resolved from one read of the document.
///
/// `anchor` is what [`effective_workspace_path`] returned. Every project
/// workspace the conversation has a worktree of is that worktree, with the
/// variables and the sandbox of the directory it was checked out from.
#[cfg(not(test))]
fn conversation_workspace_set(
    document: &AppDocument,
    workspace: &Workspace,
    conversation: &model::Conversation,
    anchor: &str,
) -> Result<crate::workspace_set::WorkspaceSet, String> {
    Ok(project_workspace_set(
        document,
        workspace,
        Some(conversation),
        &workspace.conversation_workspaces_after_primary(conversation),
        anchor,
    )?
    .sandboxed(&document.assets.execution_environments, &conversation.id))
}

/// [`conversation_workspace_set`] with the workspaces after workspace 1 given
/// directly, for an owner that may not be a conversation yet — a draft, which
/// has no worktrees.
///
/// `anchor` is what [`effective_workspace_path`] returned. For a workspace on
/// this machine it is the directory the calls act in — the worktree when the
/// conversation has one — and it is entry 1 verbatim. For a workspace on
/// another machine it is only the host-side scratch directory, and entry 1 is
/// the conversation's worktree there, or the recorded remote root.
#[cfg(not(test))]
fn project_workspace_set(
    document: &AppDocument,
    workspace: &Workspace,
    conversation: Option<&model::Conversation>,
    after_primary: &[model::AttachedWorkspace],
    anchor: &str,
) -> Result<crate::workspace_set::WorkspaceSet, String> {
    use crate::workspace_set::WorkspaceEntry;
    let stand_in = |position: usize, registered: &model::AttachedWorkspace| {
        conversation
            .and_then(|conversation| usable_worktree(conversation, position, registered))
            .map(|worktree| WorkspaceEntry {
                workspace: model::AttachedWorkspace {
                    machine: registered.machine.clone(),
                    path: worktree.path.clone(),
                },
                env_path: registered.path.clone(),
                is_worktree: true,
            })
    };
    let primary = match (&workspace.kind, &workspace.machine) {
        (WorkspaceKind::Directory, Some(_)) => {
            let registered = primary_location(workspace);
            stand_in(1, &registered).unwrap_or_else(|| WorkspaceEntry::registered(registered))
        }
        // On this machine the anchor already is the worktree when there is one.
        (WorkspaceKind::Directory, None) => WorkspaceEntry {
            workspace: model::AttachedWorkspace {
                machine: None,
                path: anchor.to_owned(),
            },
            env_path: workspace.path.clone(),
            is_worktree: anchor != workspace.path,
        },
        _ => WorkspaceEntry::registered(model::AttachedWorkspace {
            machine: None,
            path: anchor.to_owned(),
        }),
    };
    let members = workspace.member_workspaces().len();
    let entries = std::iter::once(primary)
        .chain(after_primary.iter().enumerate().map(|(offset, attached)| {
            // The project's own workspaces come first; a conversation's attached
            // ones never have worktrees.
            (offset < members)
                .then(|| stand_in(offset + 2, attached))
                .flatten()
                .unwrap_or_else(|| WorkspaceEntry::registered(attached.clone()))
        }))
        .collect::<Vec<_>>();
    let set = crate::workspace_set::WorkspaceSet::resolve_entries(
        &document.assets.execution_environments,
        &entries,
    )?;
    // A WSL distribution is probed for its shells the first time this process
    // runs something for a workspace on it. SSH machines are probed when their
    // link first connects; this machine at startup.
    for entry in set.entries() {
        if let Some(target @ model::RunTarget::Wsl { .. }) = &entry.machine {
            machine_shells::refresh_in_background(Some(target.clone()), entry.runner.clone());
        }
    }
    Ok(set)
}

/// Installs what reaches other machines: the agent link hub — SSH machines
/// through the agent Korat keeps on them, and the agent it starts in a WSL
/// distribution or a sandbox cell here — and the probe of each machine's
/// shells. The installer carries this computer's own agent as a resource; the
/// builds other machines need are fetched into the components folder the first
/// time one does, so [`components::initialize`] must have run. The desktop app
/// and the browser-dev backend both run it, so a remote workspace works the
/// same in each.
#[cfg(not(test))]
fn install_machine_links(app: &AppHandle, app_data: &Path) {
    let mut agent_dirs = Vec::new();
    if let Ok(resources) = app.path().resource_dir() {
        agent_dirs.push(resources.join("remote-agents"));
    }
    if let Some(exe_dir) = std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(Path::to_path_buf))
    {
        agent_dirs.push(exe_dir.join("remote-agents"));
    }
    // Builds fetched for another agent source belong to another Korat.
    components::remote_agents::prune_other_sources();
    agent_dirs.extend(components::remote_agents::cache_dir());
    let push_events = app.state::<AppState>().push_events.clone();
    remote_link::install(
        app_data,
        agent_dirs,
        Some(Box::new(move |host, status| {
            use remote_agent::client::LinkStatus;
            let (state, detail) = match status {
                LinkStatus::Connecting => (push_events::RemoteLinkState::Connecting, None),
                LinkStatus::Connected { .. } => (push_events::RemoteLinkState::Connected, None),
                LinkStatus::Reconnecting { error, .. } => (
                    push_events::RemoteLinkState::Reconnecting,
                    Some(error.clone()).filter(|error| !error.is_empty()),
                ),
                LinkStatus::Lost { error } => {
                    (push_events::RemoteLinkState::Lost, Some(error.clone()))
                }
                LinkStatus::Unavailable { error } => {
                    (push_events::RemoteLinkState::Unavailable, Some(error.clone()))
                }
                LinkStatus::Closed => return,
            };
            push_events.publish(push_events::AppPushEvent::RemoteLinkChanged {
                host: host.to_owned(),
                state,
                detail,
            });
        })),
    );
    // What a connection to one of those machines asks the user reaches the
    // renderer the same way.
    let prompt_events = app.state::<AppState>().push_events.clone();
    ssh_askpass::install(move |event| {
        prompt_events.publish(match event {
            ssh_askpass::PromptEvent::Requested(prompt) => {
                push_events::AppPushEvent::SshPromptRequested { prompt }
            }
            ssh_askpass::PromptEvent::Settled(id) => push_events::AppPushEvent::SshPromptSettled { id },
        })
    });
    // Each machine's shell backends: this one now, an SSH machine the first
    // time this process reaches it, a WSL distribution the first time
    // something runs there.
    let shells_events = app.state::<AppState>().push_events.clone();
    let shells_app = app.clone();
    machine_shells::install(
        app_data,
        Some(Box::new(move |key, endpoint, shells| {
            // A probe that was still reaching an address the machine has since
            // been moved off describes nothing the renderer shows.
            if endpoint.is_some()
                && !execution_environment_assets(&shells_app, shells_app.state::<AppState>().inner())
                    .is_ok_and(|assets| machine_shells::describes(&assets, key, endpoint))
            {
                return;
            }
            shells_events.publish(push_events::AppPushEvent::MachineShellsChanged {
                key: key.to_owned(),
                shells: shells.clone(),
            });
        })),
    );
    std::thread::spawn(|| {
        machine_shells::local();
    });
    let reach_app = app.clone();
    remote_link::on_first_reach(Box::new(move |runner| {
        probe_ssh_endpoint(&reach_app, &runner);
    }));
}

#[cfg(not(test))]
fn document_path(app: &AppHandle) -> Result<PathBuf, String> {
    app.path()
        .app_data_dir()
        .map(|directory| directory.join("document.v1.json"))
        .map_err(|error| format!("Could not resolve the app data directory: {error}"))
}

/// Runs a bounded pre-exit barrier away from Tauri's main event loop, then exits.
///
/// The caller must synchronously invoke `prevent_exit` before calling this helper. The barrier runs
/// on a worker while Tauri's main message pump is still alive, which is what a barrier waiting on
/// native WebView callbacks needs. It returns the effective process exit code, so a failed release
/// can replace a code the caller intended to mean "controlled exit" with a failure code.
///
/// While the drain runs this process stops answering second-launch activations: a launch that
/// arrives now must wait for the lease and start on its own rather than wake a process that is
/// leaving. An abandoned drain resumes them.
#[cfg(not(test))]
pub(crate) fn request_deferred_exit_with_barrier(
    app_handle: AppHandle,
    coordinator: app_exit::AppExitCoordinator,
    exit_code: i32,
    barrier: impl FnOnce(&AppHandle, i32) -> i32 + Send + 'static,
) {
    if !coordinator.try_begin_draining() {
        return;
    }
    if let Some(listener) = app_handle.try_state::<instance_activation::ActivationListener>() {
        listener.pause();
    }

    let spawn_failure_coordinator = coordinator.clone();
    let spawn_failure_app = app_handle.clone();
    let spawn_result = std::thread::Builder::new()
        .name("korat-deferred-exit".to_owned())
        .spawn(move || {
            let drained = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let result = coordinator.finish_draining(|| {
                    let state = app_handle.state::<AppState>();
                    state.prose_journals.flush_for_exit()?;
                    state.shell_tasks.flush()?;
                    state
                        .document_store
                        .flush(std::time::Duration::from_secs(30))?;
                    let anchor = document_path(&app_handle)?;
                    conversation_store::store_for(&anchor)?.reconcile_streaming()?;
                    Ok(barrier(&app_handle, exit_code))
                });
                match result {
                    Ok(effective_exit_code) => app_handle.exit(effective_exit_code),
                    Err(error) => {
                        use tauri_plugin_dialog::DialogExt;
                        eprintln!("Could not persist on exit; the app was kept open: {error}");
                        resume_instance_activation(&app_handle);
                        // The window may be hidden; the retained application must be visible.
                        main_window::show();
                        app_handle
                            .dialog()
                            .message(ui_text!(
                                "退出前保存失败，Korat 仍在运行。请解决存储问题后再退出一次。\n\n{error}",
                                "Saving before quitting failed, so Korat is still open. Fix the storage problem, then quit again.\n\n{error}"
                            ))
                            .title(ui_text::pick("Korat — 保存失败", "Korat — Save failed"))
                            .kind(tauri_plugin_dialog::MessageDialogKind::Error)
                            .blocking_show();
                    }
                }
            }));

            if drained.is_err() {
                coordinator.abort_draining();
                resume_instance_activation(&app_handle);
                eprintln!("The exit barrier failed; this exit was cancelled");
            }
        });

    if let Err(error) = spawn_result {
        spawn_failure_coordinator.abort_draining();
        resume_instance_activation(&spawn_failure_app);
        eprintln!("Could not start the exit barrier's thread; the app was kept open: {error}");
    }
}

/// What a second Korat is told while another one keeps the Agent's data.
fn still_running_hint(language: korat_lang::Lang) -> &'static str {
    ui_text::pick_for(
        language,
        "Agent 的数据正被另一个打开着的 Korat 使用：退出它后再启动。",
        "Another open Korat is using the Agent's data: quit it, then start again.",
    )
}

#[cfg(not(test))]
fn resume_instance_activation(app_handle: &AppHandle) {
    if let Some(listener) = app_handle.try_state::<instance_activation::ActivationListener>() {
        if let Err(error) = listener.resume() {
            eprintln!("The instance activation listener did not recover; a second start only says the app is already running: {error}");
        }
    }
}

#[cfg(not(test))]
fn finalize_app_shutdown(app_handle: &AppHandle, coordinator: &app_exit::AppExitCoordinator) {
    if !coordinator.begin_cleanup() {
        return;
    }
    let state = app_handle.state::<AppState>();
    // An exit that never passed the barrier still gets its writes, best effort,
    // in the barrier's order. On macOS that is every quit no menu item sees —
    // Dock → Quit, logout, an AppleScript `quit` — since tao reports
    // `applicationWillTerminate:` only as this event, and nothing can keep the
    // application open any more.
    let bypassed_barrier = !coordinator.is_ready();
    if bypassed_barrier {
        if let Err(error) = state.prose_journals.flush_for_exit() {
            eprintln!("Could not write the draft log before exiting: {error}");
        }
        if let Err(error) = state.shell_tasks.flush() {
            eprintln!("Could not write the shell tasks before exiting: {error}");
        }
    }
    if let Err(error) = state
        .document_store
        .flush(std::time::Duration::from_secs(30))
    {
        eprintln!("Could not write the document before exiting: {error}");
    }
    if bypassed_barrier {
        let reconciled = document_path(app_handle)
            .and_then(|anchor| conversation_store::store_for(&anchor))
            .and_then(|store| store.reconcile_streaming());
        if let Err(error) = reconciled {
            eprintln!("Could not finish the streaming sessions before exiting: {error}");
        }
    }
    chromium_capability::begin_exit();
    state.browser.shutdown_all();
    // The pages are gone; now the Chromium they ran in. The engine only exists on macOS, and
    // only once a page was opened.
    state.terminals.close_all();
    // A dev server is a detached child in its own job object, so nothing else in
    // this teardown reaches it. Leaving one behind would hold its port against the
    // next launch.
    state.preview_servers.stop_all();
    // Same reasoning, and one more: a language server holds an index lock on the
    // project it was started in, so one left behind makes the next launch's
    // server fail to start rather than merely leak.
    state.lsp_servers.stop_all();
    // Every SSH machine's agent is told the host is leaving, so what it ran
    // for this host ends now rather than after its orphan time.
    remote_link::shutdown();
    // The AI SDK sidecar is a resident Node process. Windows Job Objects only
    // cover forced parent termination, so normal exit must explicitly stop it.
    crate::aisdk::process::shutdown_sidecar();
    // Whatever else Korat started as its own process group — the shell tool's
    // commands, background ones included, and managed MCP servers — ends with
    // it, as its kill-on-close job object ends it on Windows.
    #[cfg(unix)]
    process_groups::terminate_all();
}

/// Keeps `~/.korat/agent` owner-only.
///
/// It holds the global memory, skills, hooks and agent definitions the user
/// wrote, beside the sealed credential and Codex stores. Created with the
/// default umask it is readable by every local account in the user's group —
/// `staff` on a Mac, whose home folder that group may traverse — so it is
/// created, or narrowed, to 0700 before anything writes into it. Windows
/// profile ACLs already keep it private.
#[cfg(all(unix, not(test)))]
fn restrict_user_data_directory() {
    use std::os::unix::fs::{DirBuilderExt, MetadataExt, PermissionsExt};
    let Some(directory) = std::env::home_dir().map(|home| home.join(".korat").join("agent")) else {
        return;
    };
    let result = match std::fs::symlink_metadata(&directory) {
        // Only a real directory that is ours; anything else is left for the
        // modules that use it to refuse.
        Ok(metadata)
            if metadata.is_dir()
                && metadata.uid() == unsafe { libc::geteuid() }
                && metadata.mode() & 0o077 != 0 =>
        {
            std::fs::set_permissions(&directory, std::fs::Permissions::from_mode(0o700))
        }
        Ok(_) => Ok(()),
        // `~/.korat` itself is the backend's home as well, so it is made as anything makes a folder.
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => std::fs::create_dir_all(directory.parent().unwrap_or(&directory))
            .and_then(|()| std::fs::DirBuilder::new().mode(0o700).create(&directory)),
        Err(error) => Err(error),
    };
    if let Err(error) = result {
        eprintln!("Could not make {} accessible to its owner only: {error}", directory.display());
    }
}

/// When `ssh` started this process to ask the user something (`SSH_ASKPASS`), asks Korat and
/// returns the exit code; `None` for an ordinary launch. `main` asks before anything else. See
/// `ssh_askpass`.
pub fn askpass_main() -> Option<i32> {
    ssh_askpass::askpass_main()
}
