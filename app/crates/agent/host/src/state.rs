use sha2::{Digest, Sha256};
use std::{
    collections::{HashMap, HashSet},
    path::Path,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex, RwLock,
    },
};

use crate::{
    agents::{AgentMailbox, MailboxMessage},
    approval::{ApprovalRegistry, ToolApprovalGrant},
    browser::BrowserRuntime,
    browser_renderer_mount::BrowserRendererMountRegistry,
    document_store::DocumentStore,
    file_attachments::validate_file_list,
    image_attachments::validate_image_list,
    model::{FileAttachment, ImageAttachment, ToolExecutionRequest},
    operation_coordinator::{OperationCoordinator, OperationLease, WorkspaceKey},
    push_events::AppEventHub,
    terminal::TerminalManager,
    tool_prompt::ToolPromptRegistry,
};

#[derive(Clone)]
pub struct AppState {
    pub storage_lock: Arc<Mutex<()>>,
    pub document_store: DocumentStore,
    /// Backend-initiated renderer notifications (background write failures and
    /// future push-only signals). One subscriber, bounded backlog; see
    /// `push_events`.
    pub push_events: AppEventHub,
    pub browser: BrowserRuntime,
    /// Process-local authority for the one trusted main renderer document that may mutate browser
    /// presentation or start new browser-owned operations.
    pub(crate) browser_renderer_mounts: Arc<BrowserRendererMountRegistry>,
    pub terminals: Arc<TerminalManager>,
    /// In-flight `bash` / `powershell` tool calls. A shell command's runtime is unpredictable, so
    /// each one registers here for the duration of its call: that is what puts it in the task
    /// sidebar and gives it a stop button of its own, separate from cancelling the model run.
    pub shell_tasks: crate::shell_tasks::ShellTaskRegistry,
    /// Dev servers started from `.korat/launch.json`, keyed by worktree. Owned by
    /// the host rather than a renderer document or a conversation on purpose: a
    /// dev server has to survive a renderer reload and a turn ending, and the
    /// registry is what the pane recovers the list from afterwards.
    pub preview_servers: crate::preview_servers::PreviewServerRegistry,
    /// Language servers, keyed by the root they index and the name they were
    /// configured under. Host-owned for the same reason dev servers are, and
    /// for one more: a cold `rust-analyzer` costs seconds of indexing, so every
    /// conversation in a workspace shares one rather than paying it again.
    pub lsp_servers: crate::lsp_servers::LspRegistry,
    pub(crate) prose_journals: crate::api::ProseJournalRegistry,
    /// The tool set each conversation's last request offered, which is what
    /// tells a tool that just joined from one the declared list already had
    /// (`tool_append.rs`).
    pub(crate) offered_tools: crate::tool_append::OfferedToolRegistry,
    /// Process-local, per-conversation MCP sessions. Connections and resolved
    /// secrets never cross renderer IPC or persistence.
    pub mcp_sessions: crate::mcp::McpSessionManager,
    /// Serializes named-agent definition publication with provider attempts,
    /// lifecycle hooks, and tool side effects. General document I/O keeps its
    /// own mutex; this gate covers only capability authority.
    pub(crate) definition_authority_lock: Arc<RwLock<()>>,
    /// The subagent role files the host last read, by id: what a spawn
    /// resolves a conversation's selected roles against. Refreshed by every
    /// capability scan, every top-level run start and the two role commands,
    /// which write it under `definition_authority_lock`.
    pub(crate) agent_roles: Arc<RwLock<crate::agent_roles::AgentRoleRegistry>>,

    approvals: Arc<ApprovalRegistry>,
    /// Outstanding in-app approval cards, and the per-conversation "always
    /// allow" grants, which are saved with their conversations.
    tool_prompts: Arc<ToolPromptRegistry>,
    /// Model-raised `fork` requests awaiting the user's decision. Process-local
    /// like the approval cards; nothing about a request is worth persisting.
    fork_requests: Arc<crate::fork_requests::ForkRequestRegistry>,
    /// request_id → (cancellation flag, owning conversation, steer inbox). The
    /// inbox is deliberately process-local and never crosses persistence or
    /// provider boundaries.
    model_runs: Arc<Mutex<HashMap<String, (Arc<AtomicBool>, String, Arc<AgentMailbox>)>>>,
    /// `(conversation_id, subagent_name)` to the bound execution-mode digest.
    /// A name may use only one execution mode per conversation. Reusing the same mode is idempotent;
    /// a different mode is rejected so an address never silently changes its recipient.
    /// This is process-local because subagents are live process-local objects.
    subagent_execution_modes: Arc<Mutex<HashMap<(String, String), String>>>,
    /// Live workflow runs that accept per-step control, keyed by
    /// `(conversation_id, run_id)`.
    ///
    /// A run outlives the round that started it, and so do its controls: they
    /// stay open for as long as the driver runs, whichever round (if any) is on
    /// screen. A run id names one run for its conversation's whole life (names
    /// are reserved for good, and a resume keeps its run's id), so the pair
    /// cannot reach a different run. The value is the steps the renderer has
    /// asked to skip or retry, which the driver drains.
    workflow_step_controls: Arc<Mutex<HashMap<(String, String), Arc<WorkflowStepControl>>>>,
    /// Host-owned run event hub with a bounded backlog, replay, and settlement slot. A run outlives
    /// individual renderer channels; see the `run_stream` module documentation.
    run_streams: Arc<crate::run_stream::RunStreamHub>,
    hook_sessions: Arc<Mutex<HashSet<String>>>,
    operation_gate: OperationGate,
    /// Per-conversation task runtime, retained across turns until its owner is deleted.
    conversation_tasks: Arc<Mutex<HashMap<String, Arc<ConversationTasks>>>>,
    /// Tombstones also serialize publication and runtime acquisition with deletion.
    /// IDs are unique; a late run must never resurrect a deleted owner's runtime.
    retired_conversations: Arc<Mutex<HashSet<String>>>,
    /// Per-conversation task surface containing sink and approval entry points. Each top-level run
    /// replaces it so detached workers lazily use the latest security level and workspace settings.
    task_surfaces: Arc<Mutex<HashMap<String, Arc<TaskSurface>>>>,
    /// The security level each live top-level run is executing under. Registered
    /// at run start and removed when that run finishes, so a renderer settings
    /// write can move a running turn to a different level without waiting for
    /// it to end.
    live_security_levels: Arc<Mutex<HashMap<String, Arc<crate::model::LiveSecurityLevel>>>>,
    /// Each conversation's plan-mode switch as it stands now, on the same terms
    /// as `live_security_levels`: a renderer write moves it at once, and an
    /// approved plan turns it off in the middle of the turn that asked.
    live_plan_modes: Arc<Mutex<HashMap<String, Arc<crate::model::LivePlanMode>>>>,
    /// The files each conversation's instruction files import, which count as
    /// files of its workspaces ([`crate::workspace_set::InstructionImports`]).
    instruction_imports:
        Arc<Mutex<HashMap<String, Arc<crate::workspace_set::InstructionImports>>>>,
    /// Interrupted workflow notifications claimed at startup, keyed by conversation. Memory holds
    /// only a delivery queue; the manifest's `crashNoticeDelivered` field remains authoritative.
    workflow_restart_notices:
        Arc<Mutex<HashMap<String, Vec<crate::workflow_store::InterruptedRun>>>>,
    /// Subagents the previous process was still owed a result by, claimed at startup and keyed by
    /// conversation. As with workflows, memory holds only the delivery queue; the ledger file in
    /// `subagent_ledger` stays authoritative until the notice is confirmed in the timeline.
    subagent_restart_notices:
        Arc<Mutex<HashMap<String, Vec<crate::subagent_ledger::LostSubagent>>>>,
    /// Top-level agents this process started and recorded in `subagent_ledger`, keyed by
    /// conversation, whose ledger entries are not settled yet.
    ledgered_subagents: Arc<Mutex<HashMap<String, std::collections::HashSet<String>>>>,
    /// Per-conversation shell session: the snapshot each new Bash sources and,
    /// for each workspace, the directory its last successful call ended in.
    /// There is no shell
    /// process behind this — every call spawns a fresh interpreter — so this map
    /// is the entirety of what continues between calls, and it is deliberately
    /// process-local: a restart starts again at the workspace, exactly as Claude
    /// Code does.
    shell_sessions: Arc<Mutex<HashMap<String, ShellSessionState>>>,
    /// What each conversation's model has read, as the file write guards
    /// remember it. Saved with the conversation once the store is attached, so
    /// a read before a restart still counts after it (`file_read_state`).
    pub file_read_state: Arc<crate::file_read_state::FileReadRegistry>,
    /// The local helper model (conversation titles, shell explanations).
    pub helper_model: Arc<crate::helper_model::HelperModel>,
    /// Paths of the current native drag onto the main window, recorded from the
    /// window's own events. The drop commands answer only for these, so reading
    /// a dropped file never becomes reading any file the renderer names.
    pub drag_drop: Arc<Mutex<crate::dropped_files::DragDropSession>>,
}

/// What one conversation's shell calls carry forward. See [`AppState::shell_sessions`].
#[derive(Default)]
struct ShellSessionState {
    /// The generated snapshot, once built. `None` after a failed attempt too —
    /// `snapshot_attempted` is what stops a broken rc file being re-run on every
    /// single call.
    snapshot: Option<std::path::PathBuf>,
    snapshot_attempted: bool,
    /// Where each workspace's next call starts: the directory its last
    /// successful call ended in, already validated to lie inside it. Keyed by
    /// [`crate::tool_executor::shell_cwd_key`], so two workspaces of one
    /// conversation — on one machine or several — never share a directory.
    /// A host path for this machine, the machine's own spelling for another.
    cwds: HashMap<String, String>,
}

/// Per-conversation task runtime containing a top-level task pool and kernel shadow.
pub struct ConversationTasks {
    pub pool: Arc<crate::agents::AgentPool>,
    pub shadow: Arc<crate::kernel_shadow::KernelShadow>,
}

/// Per-conversation bridge between detached workers and current or future runs. The sink publishes
/// only while a run is unsettled and never fails; worker lifetime is controlled only by task stop.
/// When no run is active, approval cards use the app push channel and wait for an answer. The
/// approval closure receives the caller's own stop flag and must not look one up by conversation.
pub struct TaskSurface {
    pub sink: Arc<crate::api::OwnedModelEventSink>,
    pub approve: Arc<crate::api::OwnedTaskApproval>,
}

/// Process-local skip requests for one live workflow run.
///
/// Skip and Retry for the steps of one live run.
///
/// Both act on a running step only, and neither reopens a plan position: the
/// script has not received the step's result yet. Skip ends the step and hands
/// the script `null`. Retry stops the step and starts it again from scratch in
/// the same slot, so the result the script eventually gets is the new attempt's
/// — `PlanSource` slots still move Pending → InFlight → Done exactly once.
#[derive(Default)]
pub struct WorkflowStepControl {
    skipped: Mutex<HashSet<usize>>,
    retried: Mutex<HashSet<usize>>,
}

impl WorkflowStepControl {
    fn request_skip(&self, step_index: usize) {
        self.skipped
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert(step_index);
    }

    fn request_retry(&self, step_index: usize) {
        self.retried
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert(step_index);
    }

    /// True once, for a step the renderer asked to retry. Drained like
    /// [`Self::take_skip`].
    pub fn take_retry(&self, step_index: usize) -> bool {
        self.retried
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .remove(&step_index)
    }

    /// True once, for a step the renderer asked to skip.
    ///
    /// Draining rather than peeking keeps the driver's own bookkeeping the only
    /// record of what it acted on: a request that arrives after the step has
    /// already settled is consumed and dropped, not retained to fire against
    /// whatever occupies that index later.
    pub fn take_skip(&self, step_index: usize) -> bool {
        self.skipped
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .remove(&step_index)
    }
}

impl Default for AppState {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Clone, Default)]
pub struct OperationGate {
    coordinator: OperationCoordinator,
}

/// Keeps an IPC/model operation visible to document lifecycle commands until
/// every early-return and async completion path has finished.
#[must_use = "the guard must stay alive for the complete operation"]
pub struct OperationGuard {
    _lease: OperationLease,
}

#[must_use = "the guard must stay alive for the complete mutation"]
pub struct MutationGuard {
    _lease: OperationLease,
}

impl OperationGate {
    /// Entry point for model/tool operations that do not have a workspace
    /// identity. It coexists with workspace readers but blocks every writer.
    pub fn begin_operation(&self) -> Result<OperationGuard, String> {
        self.coordinator
            .try_global_shared(None)
            .map(|lease| OperationGuard { _lease: lease })
            .map_err(|error| crate::ui_text::ui_text!("共享状态正在变更；新的操作已取消: {error}", "Shared state is changing; the new operation was cancelled: {error}"))
    }

    pub fn begin_workspace_operation(
        &self,
        workspace: impl Into<WorkspaceKey>,
        conversation_id: Option<String>,
    ) -> Result<OperationGuard, String> {
        self.coordinator
            .try_workspace_shared(workspace, conversation_id)
            .map(|lease| OperationGuard { _lease: lease })
            .map_err(|error| crate::ui_text::ui_text!("工作区正在变更；新的操作已取消: {error}", "The workspace is changing; the new operation was cancelled: {error}"))
    }

    pub fn begin_mutation(&self) -> Result<MutationGuard, String> {
        self.coordinator
            .try_global_exclusive(None)
            .map(|lease| MutationGuard { _lease: lease })
            .map_err(|error| crate::ui_text::ui_text!("仍有模型、工具或 Agent 操作正在进行；变更已取消: {error}", "A model, tool or agent operation is still in progress; the change was cancelled: {error}"))
    }

    pub fn begin_workspace_mutation(
        &self,
        workspace: impl Into<WorkspaceKey>,
        conversation_id: Option<String>,
    ) -> Result<MutationGuard, String> {
        self.coordinator
            .try_workspace_exclusive(workspace, conversation_id)
            .map(|lease| MutationGuard { _lease: lease })
            .map_err(|error| crate::ui_text::ui_text!("工作区仍有活动操作；写操作已取消: {error}", "The workspace still has an active operation; the write was cancelled: {error}"))
    }

    /// Nothing in the running application polls for activity — callers acquire a guard and act on
    /// the result — so this stays as the lease-cleanup assertion used by the gate tests.
    #[cfg(test)]
    pub fn has_active_operations(&self) -> bool {
        !self.coordinator.is_idle()
    }
}

impl AppState {
    fn new() -> Self {
        Self {
            storage_lock: Arc::default(),
            document_store: DocumentStore::default(),
            push_events: AppEventHub::default(),
            browser: BrowserRuntime::default(),
            browser_renderer_mounts: Arc::default(),
            terminals: Arc::default(),
            shell_tasks: crate::shell_tasks::ShellTaskRegistry::default(),
            preview_servers: crate::preview_servers::PreviewServerRegistry::default(),
            lsp_servers: crate::lsp_servers::LspRegistry::default(),
            prose_journals: crate::api::ProseJournalRegistry::default(),
            offered_tools: crate::tool_append::OfferedToolRegistry::default(),
            mcp_sessions: crate::mcp::McpSessionManager::default(),
            definition_authority_lock: Arc::default(),
            agent_roles: Arc::default(),

            approvals: Arc::default(),
            tool_prompts: Arc::default(),
            fork_requests: Arc::default(),
            model_runs: Arc::default(),
            subagent_execution_modes: Arc::default(),
            workflow_step_controls: Arc::default(),
            run_streams: Arc::default(),
            hook_sessions: Arc::default(),
            operation_gate: OperationGate::default(),
            conversation_tasks: Arc::default(),
            retired_conversations: Arc::default(),
            task_surfaces: Arc::default(),
            live_security_levels: Arc::default(),
            live_plan_modes: Arc::default(),
            instruction_imports: Arc::default(),
            workflow_restart_notices: Arc::default(),
            subagent_restart_notices: Arc::default(),
            ledgered_subagents: Arc::default(),
            shell_sessions: Arc::default(),
            file_read_state: Arc::default(),
            helper_model: Arc::default(),
            drag_drop: Arc::default(),
        }
    }

    pub fn operation_gate(&self) -> OperationGate {
        self.operation_gate.clone()
    }

    pub fn begin_operation(&self) -> Result<OperationGuard, String> {
        self.operation_gate.begin_operation()
    }

    /// Gets or creates a live owner's runtime. Deleted owners get an inert,
    /// unregistered runtime so an already-dispatched run cannot resurrect them.
    pub fn conversation_tasks(&self, conversation_id: &str) -> Arc<ConversationTasks> {
        let retired = self
            .retired_conversations
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        if retired.contains(conversation_id) {
            let pool = Arc::new(crate::agents::AgentPool::new());
            pool.retire();
            return Arc::new(ConversationTasks {
                shadow: Arc::new(crate::kernel_shadow::KernelShadow::new()),
                pool,
            });
        }
        let mut map = self
            .conversation_tasks
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(tasks) = map.get(conversation_id) {
            return Arc::clone(tasks);
        }
        let pool = Arc::new(crate::agents::AgentPool::new());
        let shadow = Arc::new(crate::kernel_shadow::KernelShadow::new());
        let hub = self.push_events.clone();
        let runs = Arc::clone(&self.model_runs);
        let cid = conversation_id.to_owned();
        let retired_owners = Arc::clone(&self.retired_conversations);
        pool.set_settle_observer(Arc::new(move |_name, _status| {
            let retired = retired_owners.lock().unwrap_or_else(|p| p.into_inner());
            if retired.contains(&cid) {
                return;
            }
            // Every terminal result is deliverable, whatever ended the task, so
            // no status filter belongs here: a task the user closed wakes the
            // conversation exactly like one that finished on its own.
            let active = runs
                .lock()
                .map(|map| map.values().any(|(_, owner, _)| owner == &cid))
                .unwrap_or(true);
            if !active {
                hub.publish(crate::push_events::AppPushEvent::TaskSettled {
                    conversation_id: cid.clone(),
                });
            }
        }));
        let tasks = Arc::new(ConversationTasks { pool, shadow });
        map.insert(conversation_id.to_owned(), Arc::clone(&tasks));
        tasks
    }

    /// Idempotently destroys a conversation's process-local task owner. Call
    /// immediately after durable deletion, even if snapshot synchronization fails.
    /// Ordinary TurnEnd/TurnCancel and workspace moves must never use this path.
    pub(crate) fn retire_conversation_tasks(&self, conversation_id: &str) {
        let mut retired = self
            .retired_conversations
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        retired.insert(conversation_id.to_owned());
        let tasks = self
            .conversation_tasks
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .remove(conversation_id);
        self.task_surfaces
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .remove(conversation_id);
        self.live_security_levels
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .remove(conversation_id);
        self.live_plan_modes
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .remove(conversation_id);
        self.instruction_imports
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .remove(conversation_id);
        self.workflow_restart_notices
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .remove(conversation_id);
        self.subagent_restart_notices
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .remove(conversation_id);
        self.ledgered_subagents
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .remove(conversation_id);
        self.file_read_state.retire_conversation(conversation_id);
        // The map lock is already released. Cancellation only sets owned flags;
        // it never waits for worker completion (which may itself try to publish).
        if let Some(tasks) = tasks {
            tasks.pool.retire();
        }
        let _ = self.cancel_conversation_model_run(conversation_id);
    }

    /// Retires only deleted IDs, not conversations moved between workspaces.
    pub(crate) fn retire_removed_conversation_tasks(
        &self,
        previous: &crate::model::AppDocument,
        next: &crate::model::AppDocument,
    ) {
        let remaining: HashSet<&str> = next
            .workspaces
            .iter()
            .flat_map(|workspace| &workspace.conversations)
            .map(|conversation| conversation.id.as_str())
            .collect();
        for conversation in previous
            .workspaces
            .iter()
            .flat_map(|workspace| &workspace.conversations)
        {
            if !remaining.contains(conversation.id.as_str()) {
                self.retire_conversation_tasks(&conversation.id);
            }
        }
    }

    /// Returns an existing task runtime without creating one. Wake checks and task stops need no
    /// empty pool for a conversation without tasks.
    pub fn existing_conversation_tasks(
        &self,
        conversation_id: &str,
    ) -> Option<Arc<ConversationTasks>> {
        self.conversation_tasks
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get(conversation_id)
            .cloned()
    }

    /// Rechecks whether an idle conversation needs a `TaskSettled` wake. Every run exit path must
    /// invoke this because a result can settle after the final round decision. Duplicate wakes are
    /// harmless because the renderer deduplicates by conversation.
    pub fn recheck_task_wake(&self, conversation_id: &str) {
        let retired = self
            .retired_conversations
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        if retired.contains(conversation_id) {
            return;
        }
        let Some(tasks) = self.existing_conversation_tasks(conversation_id) else {
            return;
        };
        if tasks.pool.has_undrained_foldable_results()
            && !self.conversation_model_run_active(conversation_id)
        {
            self.push_events
                .publish(crate::push_events::AppPushEvent::TaskSettled {
                    conversation_id: conversation_id.to_owned(),
                });
        }
    }

    /// Recovers level-triggered wakes after renderer adoption. `TaskSettled` is an evictable edge
    /// event, so rescan idle pools with deliverable results. Pending restart notices also require a wake.
    pub fn wake_pending_conversations(&self) -> Vec<String> {
        let retired = self
            .retired_conversations
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let entries: Vec<(String, Arc<ConversationTasks>)> = self
            .conversation_tasks
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .iter()
            .map(|(conversation_id, tasks)| (conversation_id.clone(), Arc::clone(tasks)))
            .collect();
        let mut pending: Vec<String> = entries
            .into_iter()
            .filter(|(conversation_id, tasks)| {
                tasks.pool.has_undrained_foldable_results()
                    && !self.conversation_model_run_active(conversation_id)
            })
            .map(|(conversation_id, _)| conversation_id)
            .collect();
        for conversation_id in self.conversations_with_restart_notices() {
            if !pending.contains(&conversation_id)
                && !self.conversation_model_run_active(&conversation_id)
            {
                pending.push(conversation_id);
            }
        }
        pending.retain(|conversation_id| !retired.contains(conversation_id));
        pending
    }

    /// The Bash snapshot this conversation's shells source, building it on first
    /// use. A failed build is remembered so a broken rc file is not re-run on
    /// every call; the caller then falls back to a login shell.
    ///
    /// Only Bash has one. PowerShell needs no snapshot: `-NoProfile` is Claude
    /// Code's choice there and there is nothing to replay.
    pub(crate) fn shell_snapshot(
        &self,
        conversation_id: &str,
        app_data: &Path,
        shell_path: &str,
    ) -> Option<std::path::PathBuf> {
        {
            let sessions = self
                .shell_sessions
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if let Some(session) = sessions.get(conversation_id) {
                if session.snapshot_attempted {
                    // A snapshot that was deleted underneath us is worse than
                    // none: `source` would fail and the shell would silently run
                    // without the user's aliases. Rebuild instead.
                    match &session.snapshot {
                        Some(path) if path.is_file() => return Some(path.clone()),
                        None => return None,
                        Some(_) => {}
                    }
                }
            }
        }
        // Built outside the lock: it spawns a login shell that runs the user's
        // rc file, and holding the map across that would stall every other
        // conversation's shell call.
        let built = crate::shell_snapshot::build(app_data, shell_path);
        let mut sessions = self
            .shell_sessions
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let session = sessions.entry(conversation_id.to_owned()).or_default();
        session.snapshot_attempted = true;
        session.snapshot = built.clone();
        built
    }

    /// Where the next shell call in one of this conversation's workspaces
    /// starts, or `None` when it starts at the workspace root: before its first
    /// successful call, and after a call that ended outside it.
    pub(crate) fn shell_cwd(&self, conversation_id: &str, workspace_key: &str) -> Option<String> {
        self.shell_sessions
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get(conversation_id)
            .and_then(|session| session.cwds.get(workspace_key).cloned())
    }

    /// Adopts the directory a call in that workspace reported, or with `None`
    /// sends the workspace's next call back to its root. The caller validates
    /// the directory first; this only records it.
    pub(crate) fn set_shell_cwd(&self, conversation_id: &str, workspace_key: &str, cwd: Option<String>) {
        let mut sessions = self
            .shell_sessions
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let session = sessions.entry(conversation_id.to_owned()).or_default();
        match cwd {
            Some(cwd) => {
                session.cwds.insert(workspace_key.to_owned(), cwd);
            }
            None => {
                session.cwds.remove(workspace_key);
            }
        }
    }

    /// Drops the shell session of every conversation not in `retained`, and
    /// deletes the snapshots they owned. Called after a document save, the one
    /// event that can make a conversation go away.
    pub(crate) fn forget_shell_sessions<'a>(&self, retained: impl IntoIterator<Item = &'a str>) {
        let retained = retained.into_iter().collect::<HashSet<_>>();
        let dropped: Vec<std::path::PathBuf> = {
            let mut sessions = self
                .shell_sessions
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let mut dropped = Vec::new();
            sessions.retain(|conversation_id, session| {
                if retained.contains(conversation_id.as_str()) {
                    return true;
                }
                if let Some(path) = session.snapshot.take() {
                    dropped.push(path);
                }
                false
            });
            dropped
        };
        // Removed after the lock: a snapshot is a small generated file and a
        // failed unlink is not worth holding every other conversation for.
        for path in dropped {
            let _ = std::fs::remove_file(path);
        }
    }

    /// Queues startup-recovered interrupted workflow notifications by conversation.
    pub fn seed_workflow_restart_notices(
        &self,
        notices: Vec<crate::workflow_store::InterruptedRun>,
    ) {
        if notices.is_empty() {
            return;
        }
        let mut map = self
            .workflow_restart_notices
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        for notice in notices {
            map.entry(notice.conversation_id.clone())
                .or_default()
                .push(notice);
        }
    }

    /// Drains all pending interruption notices once for round-boundary delivery. A failed delivery
    /// is recovered from the manifest on the next startup scan.
    pub fn take_workflow_restart_notices(
        &self,
        conversation_id: &str,
    ) -> Vec<crate::workflow_store::InterruptedRun> {
        self.workflow_restart_notices
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .remove(conversation_id)
            .unwrap_or_default()
    }

    /// Lists conversations with pending interruption notices — workflow runs or subagents — as part
    /// of wake-level recovery.
    ///
    /// A subagent whose final reply was recovered does not count. It finished and only its
    /// delivery was lost; the reply is already back on its card, and it reaches the model at the
    /// conversation's next run rather than starting one on a launch nobody asked to act.
    pub fn conversations_with_restart_notices(&self) -> Vec<String> {
        let mut conversations = self
            .workflow_restart_notices
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .iter()
            .filter(|(_, notices)| !notices.is_empty())
            .map(|(conversation_id, _)| conversation_id.clone())
            .collect::<Vec<_>>();
        for (conversation_id, notices) in self
            .subagent_restart_notices
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .iter()
        {
            if notices.iter().any(|notice| notice.recovered.is_none())
                && !conversations.contains(conversation_id)
            {
                conversations.push(conversation_id.clone());
            }
        }
        conversations
    }

    /// Queues the startup-claimed subagents the previous process never delivered, by conversation.
    pub fn seed_subagent_restart_notices(&self, lost: Vec<crate::subagent_ledger::LostSubagent>) {
        if lost.is_empty() {
            return;
        }
        let mut map = self
            .subagent_restart_notices
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        for agent in lost {
            map.entry(agent.conversation_id.clone())
                .or_default()
                .push(agent);
        }
    }

    /// Drains a conversation's pending subagent restart notices once for round-boundary delivery.
    /// A delivery that is not confirmed is claimed again from the ledger on the next startup.
    pub fn take_subagent_restart_notices(
        &self,
        conversation_id: &str,
    ) -> Vec<crate::subagent_ledger::LostSubagent> {
        self.subagent_restart_notices
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .remove(conversation_id)
            .unwrap_or_default()
    }

    /// Remembers that `name` has a ledger entry this process must settle once its result is
    /// durably delivered.
    pub fn note_ledgered_subagent(&self, conversation_id: &str, name: &str) {
        self.ledgered_subagents
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .entry(conversation_id.to_owned())
            .or_default()
            .insert(name.to_owned());
    }

    /// Removes and returns the ledgered agents of `conversation_id` that `settled` accepts.
    ///
    /// `settled` probes agent state, so it runs on a snapshot with this map unlocked.
    pub fn take_ledgered_subagents(
        &self,
        conversation_id: &str,
        mut settled: impl FnMut(&str) -> bool,
    ) -> Vec<String> {
        let snapshot = self
            .ledgered_subagents
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get(conversation_id)
            .map(|names| names.iter().cloned().collect::<Vec<_>>())
            .unwrap_or_default();
        let taken = snapshot
            .into_iter()
            .filter(|name| settled(name))
            .collect::<Vec<_>>();
        if taken.is_empty() {
            return taken;
        }
        let mut map = self
            .ledgered_subagents
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(names) = map.get_mut(conversation_id) {
            for name in &taken {
                names.remove(name);
            }
            if names.is_empty() {
                map.remove(conversation_id);
            }
        }
        taken
    }

    /// Registers or replaces a conversation task surface. Detached workers lazily resolve it and
    /// therefore use the latest security level and workspace configuration.
    pub fn register_task_surface(&self, conversation_id: &str, surface: Arc<TaskSurface>) {
        let retired = self
            .retired_conversations
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        if retired.contains(conversation_id) {
            return;
        }
        self.task_surfaces
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert(conversation_id.to_owned(), surface);
    }

    /// Returns the current task surface for a conversation, if one exists.
    pub fn task_surface(&self, conversation_id: &str) -> Option<Arc<TaskSurface>> {
        self.task_surfaces
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get(conversation_id)
            .cloned()
    }

    /// The conversation's live security-level cell, moved to the level a run is
    /// starting under. One cell per conversation for as long as the conversation
    /// exists, not one per run: task workers that outlive the turn which spawned
    /// them hold the same `Arc`, so a settings write made after that turn still
    /// reaches them.
    pub fn live_security_level_for_run(
        &self,
        conversation_id: &str,
        level: crate::model::SecurityLevel,
    ) -> Arc<crate::model::LiveSecurityLevel> {
        let cell = Arc::clone(
            self.live_security_levels
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .entry(conversation_id.to_owned())
                .or_insert_with(|| Arc::new(crate::model::LiveSecurityLevel::new(level))),
        );
        cell.set(level);
        cell
    }

    /// The conversation's live security-level cell, if any run has started in
    /// it since the conversation was created or the app launched. `None` means
    /// nothing is executing under a level that could move, and the persisted
    /// setting is the whole truth.
    pub fn live_security_level(
        &self,
        conversation_id: &str,
    ) -> Option<Arc<crate::model::LiveSecurityLevel>> {
        self.live_security_levels
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get(conversation_id)
            .cloned()
    }

    /// The conversation's live plan-mode cell, set to what the persisted
    /// switch says as a run starts. One cell per conversation, like the
    /// security level's, so a write made while any run of it is live reaches
    /// that run.
    pub fn live_plan_mode_for_run(
        &self,
        conversation_id: &str,
        enabled: bool,
    ) -> Arc<crate::model::LivePlanMode> {
        let cell = Arc::clone(
            self.live_plan_modes
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .entry(conversation_id.to_owned())
                .or_insert_with(|| Arc::new(crate::model::LivePlanMode::new(enabled))),
        );
        cell.set(enabled);
        cell
    }

    /// The conversation's live plan-mode cell, if a run has started in it.
    pub fn live_plan_mode(&self, conversation_id: &str) -> Option<Arc<crate::model::LivePlanMode>> {
        self.live_plan_modes
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get(conversation_id)
            .cloned()
    }

    /// The files the conversation's instruction files import. One cell per
    /// conversation, like its live security level: the workspaces of every run
    /// of it, and of a call the user runs again from the timeline, share it.
    /// Empty until a run of the conversation has read its instructions.
    pub fn instruction_imports(
        &self,
        conversation_id: &str,
    ) -> Arc<crate::workspace_set::InstructionImports> {
        Arc::clone(
            self.instruction_imports
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .entry(conversation_id.to_owned())
                .or_default(),
        )
    }

    pub fn begin_mutation(&self) -> Result<MutationGuard, String> {
        self.operation_gate.begin_mutation()
    }

    /// Mirrors [`OperationGate::has_active_operations`] for the state-level tests.
    #[cfg(test)]
    pub fn has_active_operations(&self) -> bool {
        self.operation_gate.has_active_operations()
    }

    /// Returns true exactly once per in-process conversation session.
    pub fn begin_hook_session(&self, conversation_id: &str) -> bool {
        self.hook_sessions
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert(conversation_id.to_owned())
    }

    pub fn begin_model_run(
        &self,
        request_id: &str,
        conversation_id: &str,
    ) -> Result<(Arc<AtomicBool>, Arc<AgentMailbox>), String> {
        let retired = self
            .retired_conversations
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        if retired.contains(conversation_id) {
            return Err("The conversation was deleted; no model run can start".into());
        }
        let cancellation = Arc::new(AtomicBool::new(false));
        let steer_inbox = Arc::new(AgentMailbox::default());
        let mut runs = self
            .model_runs
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if runs.contains_key(request_id) {
            return Err("The model run ID is already in use".into());
        }
        if runs.values().any(|(_, owner, _)| owner == conversation_id) {
            return Err(crate::ui_text::pick("这个对话已有模型运行正在进行", "This conversation already has a model run in progress").into());
        }
        runs.insert(
            request_id.to_owned(),
            (
                cancellation.clone(),
                conversation_id.to_owned(),
                steer_inbox.clone(),
            ),
        );
        Ok((cancellation, steer_inbox))
    }

    pub fn cancel_model_run(&self, request_id: &str) -> Result<bool, String> {
        let run = self
            .model_runs
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get(request_id)
            .map(|(cancellation, _, _)| cancellation.clone());
        let Some(cancellation) = run else {
            return Ok(false);
        };
        // Set only this run's flag. Its synchronous legs receive the same `Arc` at dispatch and
        // poll it before and during execution. Do not sweep conversation command rows: they can
        // belong to background commands, cross-turn tasks, or manually rerun commands.
        cancellation.store(true, Ordering::Release);
        Ok(true)
    }

    /// This run's own stop flag, for a leg that has to watch it directly rather
    /// than receive it at dispatch. Absent once the run is unregistered, which
    /// is not an error: a card raised with no flag is still bounded by the
    /// prompt timeout.
    pub fn model_run_cancellation_flag(&self, request_id: &str) -> Option<Arc<AtomicBool>> {
        self.model_runs
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get(request_id)
            .map(|(cancellation, _, _)| cancellation.clone())
    }

    /// Cancels the current run addressed by conversation rather than request ID, so reloads do not
    /// disable the stop button. Repeated cancellation is idempotent.
    pub fn cancel_conversation_model_run(&self, conversation_id: &str) -> Result<bool, String> {
        let request_id = self
            .model_runs
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .iter()
            .find(|(_, (_, owner, _))| owner == conversation_id)
            .map(|(request_id, _)| request_id.clone());
        match request_id {
            Some(request_id) => self.cancel_model_run(&request_id),
            None => Ok(false),
        }
    }

    /// Run event hub for buffering, subscription, and settlement.
    pub fn run_streams(&self) -> &crate::run_stream::RunStreamHub {
        &self.run_streams
    }

    /// True while any model run owned by this conversation is alive.
    pub fn conversation_model_run_active(&self, conversation_id: &str) -> bool {
        self.model_runs
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .values()
            .any(|(_, owner, _)| owner == conversation_id)
    }

    pub fn steer_model_run(
        &self,
        request_id: &str,
        message_id: String,
        content: String,
        images: Vec<ImageAttachment>,
        files: Vec<FileAttachment>,
        created_at: String,
    ) -> Result<(), String> {
        let content = content.trim();
        if message_id.trim().is_empty() || message_id.len() > 128 {
            return Err("The queued message's ID is invalid".into());
        }
        if content.is_empty() && images.is_empty() && files.is_empty() {
            return Err("A steering message needs text, an image or a file".into());
        }
        if content.chars().count() > 100_000 {
            return Err(crate::ui_text::pick("引导消息不能超过 100000 个字符", "A steering message cannot exceed 100000 characters").into());
        }
        chrono::DateTime::parse_from_rfc3339(&created_at)
            .map_err(|_| "The queued message's time is invalid".to_owned())?;
        validate_image_list(&images, "The steering message")?;
        validate_file_list(&files, "The steering message")?;
        let inbox = self
            .model_runs
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get(request_id)
            .map(|(_, _, inbox)| inbox.clone())
            .ok_or_else(|| crate::ui_text::pick("模型回合已经结束；消息仍保留在队列中", "The model's round has already ended; the message stays in the queue").to_owned())?;
        inbox.push_message(MailboxMessage {
            id: Some(message_id),
            content: content.to_owned(),
            images,
            files,
            created_at: Some(created_at),
        });
        Ok(())
    }

    /// Opens a live workflow run to per-step control for as long as it drives.
    ///
    /// The driver holds the returned handle and unregisters on the way out, so
    /// a command naming a finished run finds nothing and says so, instead of
    /// parking a skip that no one will ever drain.
    pub fn register_workflow_run(
        &self,
        conversation_id: &str,
        run_id: &str,
    ) -> Arc<WorkflowStepControl> {
        let control = Arc::new(WorkflowStepControl::default());
        self.workflow_step_controls
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert((conversation_id.to_owned(), run_id.to_owned()), control.clone());
        control
    }

    /// Closes the run to control. Identity-checked against the handle the
    /// driver was given: a run that has already been replaced under the same
    /// key belongs to a newer driver, and removing it would silence that one.
    pub fn unregister_workflow_run(
        &self,
        conversation_id: &str,
        run_id: &str,
        control: &Arc<WorkflowStepControl>,
    ) {
        let key = (conversation_id.to_owned(), run_id.to_owned());
        let mut controls = self
            .workflow_step_controls
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if controls
            .get(&key)
            .is_some_and(|current| Arc::ptr_eq(current, control))
        {
            controls.remove(&key);
        }
    }

    /// Records a renderer's request to skip or retry one step of a live
    /// workflow run.
    ///
    /// Refuses rather than no-ops when the run is not live: a panel left on
    /// screen after the run ended must learn that its buttons no longer address
    /// anything, not watch a click disappear.
    pub fn workflow_step_control(
        &self,
        conversation_id: &str,
        run_id: &str,
        step_index: usize,
        action: &str,
    ) -> Result<(), String> {
        let retry = match action {
            "skip" => false,
            "retry" => true,
            other => {
                return Err(crate::ui_text::ui_text!(
                    "不支持的步骤操作：{other}",
                    "Unsupported step action: {other}"
                ))
            }
        };
        if step_index >= workflow_core::MAX_LIFETIME_STEPS {
            return Err(crate::ui_text::pick(
                "步骤下标超出运行上限",
                "The step index is past the run's limit",
            )
            .to_owned());
        }
        let control = self
            .workflow_step_controls
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get(&(conversation_id.to_owned(), run_id.to_owned()))
            .cloned()
            .ok_or_else(|| {
                crate::ui_text::pick(
                    "这次工作流运行已经结束，步骤无法再跳过或重试",
                    "This workflow run has ended, so its steps can no longer be skipped or retried",
                )
                .to_owned()
            })?;
        if retry {
            control.request_retry(step_index);
        } else {
            control.request_skip(step_index);
        }
        Ok(())
    }

    /// Binds a subagent name to an execution mode, or verifies its existing binding.
    /// Reuse with the same mode is idempotent; a different mode is rejected because names are
    /// addressable identities. Store a digest because `canonical_mode` may be 2 MiB.
    pub fn reserve_subagent_execution_mode(
        &self,
        conversation_id: &str,
        name: &str,
        canonical_mode: &str,
    ) -> Result<(), String> {
        if conversation_id.is_empty()
            || conversation_id.trim() != conversation_id
            || conversation_id.len() > 256
            || conversation_id.chars().any(char::is_control)
        {
            return Err("The session identifier of the subagent's execution identity is invalid".into());
        }
        let mut name_chars = name.chars();
        if name.len() > 32
            || !name_chars
                .next()
                .is_some_and(|value| value.is_ascii_lowercase())
            || !name_chars.all(|value| {
                value.is_ascii_lowercase() || value.is_ascii_digit() || "_-".contains(value)
            })
        {
            return Err("The name of the subagent's execution identity is invalid".into());
        }
        if canonical_mode.is_empty() || canonical_mode.len() > 2 * 1024 * 1024 {
            return Err("The subagent's execution mode payload exceeds the host's limit".into());
        }
        let digest = format!("{:x}", Sha256::digest(canonical_mode.as_bytes()));
        let mut reservations = self
            .subagent_execution_modes
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        match reservations.entry((conversation_id.to_owned(), name.to_owned())) {
            std::collections::hash_map::Entry::Occupied(existing) => {
                if existing.get() != &digest {
                    return Err(format!(
                        "In this session, the subagent name {name} is already bound to another execution mode"
                    ));
                }
            }
            std::collections::hash_map::Entry::Vacant(slot) => {
                slot.insert(digest);
            }
        }
        Ok(())
    }

    /// Lists every subagent name reserved during this conversation.
    /// Derived naming must include these in-process reservations: a run can end before its tool
    /// result persists, leaving a name absent from durable and branch-level reservation records.
    pub fn reserved_subagent_names(&self, conversation_id: &str) -> Vec<String> {
        self.subagent_execution_modes
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .keys()
            .filter(|(owner, _)| owner == conversation_id)
            .map(|(_, name)| name.clone())
            .collect()
    }

    pub fn finish_model_run(&self, request_id: &str, cancellation: &Arc<AtomicBool>) {
        let mut runs = self
            .model_runs
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let conversation_id = if runs
            .get(request_id)
            .is_some_and(|(current, _, _)| Arc::ptr_eq(current, cancellation))
        {
            runs.remove(request_id)
                .map(|(_, conversation_id, _)| conversation_id)
        } else {
            None
        };
        drop(runs);
        // A card raised by this run can no longer be honoured. A prompt can
        // already be open — approval is requested before execution, not after.
        // Scoped to this run's own cards: see `finish_model_run_checked`.
        if let Some(conversation_id) = conversation_id.as_deref() {
            self.tool_prompts
                .cancel_run_prompts(conversation_id, request_id);
        }
        // `run_model` uses `finish_model_run_checked`, which removes this
        // registry entry only for the matching generation. This generic path is
        // reserved for failures that occur before a turn is under way, so it
        // must not consume a bounded finished-turn tombstone.
        let _ = conversation_id;
    }

    /// Natural model completion uses a synchronous, generation-bound cleanup
    /// receipt. The registry entry stays live until cleanup has been attempted,
    /// preventing a new same-conversation run from publishing authority while an
    /// old cleanup is still in flight.
    pub fn finish_model_run_checked(
        &self,
        request_id: &str,
        cancellation: &Arc<AtomicBool>,
    ) -> Result<(), String> {
        let conversation_id = self
            .model_runs
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get(request_id)
            .and_then(|(current, conversation_id, _)| {
                Arc::ptr_eq(current, cancellation).then(|| conversation_id.clone())
            });
        let Some(conversation_id) = conversation_id else {
            return Err("The model run's generation changed; refusing to confirm the turn's cleanup".into());
        };

        let mut runs = self
            .model_runs
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if runs
            .get(request_id)
            .is_some_and(|(current, _, _)| Arc::ptr_eq(current, cancellation))
        {
            runs.remove(request_id);
        }
        drop(runs);

        // A card this run raised on its own thread has nothing left to
        // authorize once the run is over, and that thread is already unwinding.
        // Retract those — and only those.
        //
        // An S11 task (workflow step, subagent, or pooled tool) outlives the
        // turn that may have started it. Its card ends only with an answer, its
        // own stop flag, or the timeout; another turn ending must not signal a
        // fabricated user rejection to its still-running worker.
        self.tool_prompts
            .cancel_run_prompts(&conversation_id, request_id);

        Ok(())
    }

    pub fn issue_tool_approval(
        &self,
        request: &ToolExecutionRequest,
        run_environment: &str,
    ) -> Result<ToolApprovalGrant, String> {
        self.approvals.issue_tool_approval(request, run_environment)
    }

    /// The in-app approval card's registry. Prompts live here rather than in
    /// `ApprovalRegistry` because they are transient UI state, not a nonce
    /// that authorizes an execution.
    pub fn tool_prompts(&self) -> &Arc<ToolPromptRegistry> {
        &self.tool_prompts
    }

    /// The tray of model-raised fork requests; see `fork_requests`.
    pub fn fork_requests(&self) -> &Arc<crate::fork_requests::ForkRequestRegistry> {
        &self.fork_requests
    }

    pub fn consume_tool_approval(
        &self,
        nonce: &str,
        request: &ToolExecutionRequest,
        run_environment: &str,
    ) -> Result<(), String> {
        self.approvals
            .consume_tool_approval(nonce, request, run_environment)
    }

    pub fn authorize_workspace(&self, path: &Path) -> Result<String, String> {
        self.approvals.authorize_workspace(path)
    }

    pub fn require_workspace_authorization(&self, path: &Path) -> Result<(), String> {
        self.approvals.require_workspace_authorization(path)
    }

    pub fn authorize_remote_workspace(&self, machine_key: &str, path: &str) {
        self.approvals.authorize_remote_workspace(machine_key, path);
    }

    pub fn require_remote_workspace_authorization(
        &self,
        machine_key: &str,
        path: &str,
    ) -> Result<(), String> {
        self.approvals
            .require_remote_workspace_authorization(machine_key, path)
    }

    pub fn workspace_key(path: &Path) -> Option<String> {
        ApprovalRegistry::workspace_key(path)
    }

    /// Drops every grant and every hook session, for a document that starts over.
    pub fn clear_grants(&self) {
        self.approvals.clear();
        self.tool_prompts.clear();
        self.hook_sessions
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_run_cancellation_is_scoped_and_cleaned_up() {
        let state = AppState::default();
        let (cancellation, steer_inbox) = state.begin_model_run("run-a", "conversation-a").unwrap();

        assert!(!cancellation.load(Ordering::Acquire));
        assert!(state.conversation_model_run_active("conversation-a"));
        assert!(!state.conversation_model_run_active("conversation-b"));
        state
            .steer_model_run(
                "run-a",
                "queued-1".into(),
                "  补充要求  ".into(),
                Vec::new(),
                Vec::new(),
                "2026-07-24T00:00:00Z".into(),
            )
            .unwrap();
        assert_eq!(
            steer_inbox.drain(),
            [MailboxMessage {
                id: Some("queued-1".into()),
                content: "补充要求".into(),
                images: Vec::new(),
                files: Vec::new(),
                created_at: Some("2026-07-24T00:00:00Z".into()),
            }]
        );
        assert!(state.cancel_model_run("run-a").unwrap());
        assert!(cancellation.load(Ordering::Acquire));
        assert!(!state.cancel_model_run("run-b").unwrap());

        state.finish_model_run("run-a", &cancellation);
        assert!(!state.cancel_model_run("run-a").unwrap());
        assert!(!state.conversation_model_run_active("conversation-a"));
    }

    #[test]
    fn steer_model_run_takes_any_number_of_images_but_validates_each() {
        fn image(index: usize, bytes: u64, width: u32, height: u32) -> ImageAttachment {
            ImageAttachment {
                id: format!("{:064x}", index + 1),
                name: format!("steer-{index}.png"),
                mime: "image/png".into(),
                width,
                height,
                bytes,
                short_id: None,
            }
        }

        let state = AppState::default();
        let (_, inbox) = state
            .begin_model_run("run-image-budget", "conversation-image-budget")
            .unwrap();
        // Past the old per-message budget of 20 images, 20 MiB and 64 MP.
        let many = (0..25)
            .map(|index| {
                image(
                    index,
                    crate::image_attachments::MAX_IMAGE_ATTACHMENT_BYTES as u64,
                    4096,
                    4096,
                )
            })
            .collect::<Vec<_>>();
        state
            .steer_model_run(
                "run-image-budget",
                "queued-many-images".into(),
                String::new(),
                many.clone(),
                Vec::new(),
                "2026-07-24T00:00:00Z".into(),
            )
            .unwrap();
        assert_eq!(inbox.drain()[0].images, many);

        let error = state
            .steer_model_run(
                "run-image-budget",
                "queued-empty-image".into(),
                String::new(),
                vec![image(0, 0, 1, 1)],
                Vec::new(),
                "2026-07-24T00:00:00Z".into(),
            )
            .unwrap_err();
        assert!(
            error.contains("The steering message has an invalid image attachment"),
            "{error}"
        );
        assert!(inbox.drain().is_empty());
    }

    #[test]
    fn steer_model_run_delivers_files_and_validates_them_before_delivery() {
        fn file(index: usize) -> FileAttachment {
            FileAttachment {
                id: format!("{:064x}", index + 1),
                name: format!("steer-{index}.md"),
                format: crate::model::FileAttachmentFormat::Text,
                bytes: 10,
                tokens: 3,
                pages: None,
            }
        }

        let state = AppState::default();
        let (_, inbox) = state
            .begin_model_run("run-files", "conversation-files")
            .unwrap();
        // Files alone are a message.
        state
            .steer_model_run(
                "run-files",
                "queued-files".into(),
                "   ".into(),
                Vec::new(),
                vec![file(0), file(1)],
                "2026-07-24T00:00:00Z".into(),
            )
            .unwrap();
        assert_eq!(
            inbox.drain(),
            [MailboxMessage {
                id: Some("queued-files".into()),
                content: String::new(),
                images: Vec::new(),
                files: vec![file(0), file(1)],
                created_at: Some("2026-07-24T00:00:00Z".into()),
            }]
        );

        let steer = |id: &str, files: Vec<FileAttachment>| {
            state.steer_model_run(
                "run-files",
                id.into(),
                String::new(),
                Vec::new(),
                files,
                "2026-07-24T00:00:00Z".into(),
            )
        };
        assert!(steer("queued-empty", Vec::new())
            .unwrap_err()
            .contains("needs text, an image or a file"));
        let many = (0..25).map(file).collect::<Vec<_>>();
        steer("queued-many", many.clone()).unwrap();
        assert_eq!(inbox.drain()[0].files, many);
        assert!(steer("queued-duplicate", vec![file(0), file(0)]).is_err());
        let mut forged = file(0);
        forged.pages = Some(1);
        assert!(steer("queued-forged", vec![forged]).is_err());
        assert!(inbox.drain().is_empty());
    }

    #[test]
    fn retirement_racing_runtime_acquisition_never_resurrects_the_mapping() {
        for _ in 0..16 {
            let state = AppState::default();
            let start = Arc::new(std::sync::Barrier::new(2));
            let worker_state = state.clone();
            let worker_start = Arc::clone(&start);
            let worker = std::thread::spawn(move || {
                worker_start.wait();
                worker_state.conversation_tasks("retired-owner")
            });
            start.wait();
            state.retire_conversation_tasks("retired-owner");
            let _old_runtime = worker.join().unwrap();
            assert!(state.existing_conversation_tasks("retired-owner").is_none());
            assert!(state.begin_model_run("late-run", "retired-owner").is_err());
        }
    }

    #[test]
    fn model_runs_reject_duplicate_ids_and_parallel_owners() {
        let state = AppState::default();
        let (first, _) = state.begin_model_run("run-a", "conversation-a").unwrap();

        assert!(state
            .begin_model_run("run-a", "conversation-b")
            .err()
            .unwrap()
            .contains("ID"));
        assert!(state
            .begin_model_run("run-b", "conversation-a")
            .err()
            .unwrap()
            .contains("已有"));
        assert!(state.begin_model_run("run-b", "conversation-b").is_ok());

        state.finish_model_run("run-a", &first);
        assert!(state.begin_model_run("run-c", "conversation-a").is_ok());
    }

    #[test]
    fn model_run_cancellation_publishes_the_stop_without_unregistering_the_generation() {
        let state = AppState::default();
        let (cancellation, _) = state.begin_model_run("run-a", "conversation-a").unwrap();

        assert!(state.conversation_model_run_active("conversation-a"));
        assert!(state.cancel_model_run("run-a").unwrap());
        assert!(cancellation.load(Ordering::Acquire));
        // A cancellation acknowledgement only publishes the stop request. The
        // generation remains registered until its worker has actually exited.
        assert!(state.conversation_model_run_active("conversation-a"));
        state.finish_model_run("run-a", &cancellation);
        assert!(!state.conversation_model_run_active("conversation-a"));
    }

    /// Cancelling a run sets only that run's flag and does not sweep conversation command rows.
    /// Those rows may belong to background commands, cross-turn tasks, or manual reruns. Each
    /// run's own synchronous legs stop through `RunModelRequest::round_cancellation`.
    #[test]
    fn cancelling_a_run_does_not_sweep_the_conversations_command_rows() {
        let state = AppState::default();
        let (_cancellation, _) = state.begin_model_run("run-a", "conversation-a").unwrap();
        let sync_row = state
            .shell_tasks
            .register("conversation-a", "bash", "sleep 20", false);
        let background_row =
            state
                .shell_tasks
                .register("conversation-a", "bash", "npm run watch", true);

        assert!(state.cancel_model_run("run-a").unwrap());
        assert!(
            !sync_row.stop_requested(),
            "a synchronously registered row is not swept by a run's cancel: it may belong to a live task or a manual rerun"
        );
        assert!(!background_row.stop_requested(), "and a row registered in the background even less so");
    }

    #[test]
    fn operation_guards_track_nested_activity_and_early_drops() {
        let state = AppState::default();
        assert!(!state.has_active_operations());

        let first = state.begin_operation().unwrap();
        assert!(state.has_active_operations());
        {
            let cloned_state = state.clone();
            let _second = cloned_state.begin_operation().unwrap();
            assert!(state.has_active_operations());
        }
        assert!(state.has_active_operations());
        assert!(state.begin_mutation().is_err());

        drop(first);
        assert!(!state.has_active_operations());

        let mutation = state.begin_mutation().unwrap();
        assert!(state.has_active_operations());
        assert!(state.begin_operation().is_err());
        assert!(state.begin_mutation().is_err());
        drop(mutation);
        assert!(!state.has_active_operations());
        drop(state.begin_operation().unwrap());
    }

    #[test]
    fn workspace_guards_allow_independent_repositories_but_block_legacy_writers() {
        let gate = OperationGate::default();
        let global_reader = gate.begin_operation().unwrap();
        let workspace_reader = gate
            .begin_workspace_operation(
                WorkspaceKey::from("workspace-a"),
                Some("conversation-a".into()),
            )
            .unwrap();
        assert!(gate
            .begin_workspace_mutation(WorkspaceKey::from("workspace-b"), None)
            .is_err());
        drop(global_reader);
        drop(workspace_reader);

        let first_writer = gate
            .begin_workspace_mutation(WorkspaceKey::from("workspace-a"), None)
            .unwrap();
        let second_writer = gate
            .begin_workspace_mutation(WorkspaceKey::from("workspace-b"), None)
            .unwrap();
        assert!(gate.begin_operation().is_err());
        assert!(gate
            .begin_workspace_operation(WorkspaceKey::from("workspace-a"), None)
            .is_err());
        drop(first_writer);
        drop(second_writer);
        assert!(!gate.has_active_operations());
    }
}
