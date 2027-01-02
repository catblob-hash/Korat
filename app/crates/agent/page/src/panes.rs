//! `renderPane` of `App.tsx`: every pane of the side panel, wired to its crate, as a `SidePane` page. A pane whose
//! subject has gone renders nothing; the effects close it, and returning `None` keeps the panel from showing an empty page.

use std::collections::HashMap;

use agent_client::model::RunTarget;
use agent_client::prelude::*;
use agent_client::runs::PromptKind;
use agent_client::side_panes::{is_primary_preview_session, pane_kind, pane_target, preview_sessions_for, preview_workspace_of, shown_subagent, side_pane_layout_for, subagent_history_pane_id, visible_pane, SidePaneKind, SidePaneLayout};
use agent_client::workspaces::{host_is_windows, workspace_location_title, worktree_for, worktree_name};
use agent_pane_browser::controller::BrowserController;
use agent_pane_browser::{browser_pane, BrowserPaneProps};
use agent_pane_files::pane::{FilesPaneProps, FilesPaneWorkspace};
use agent_pane_files::pane_view::files_pane;
use agent_pane_git::{git_controller, git_review_panel, git_review_snapshot_cache_key, git_snapshot_broadcast_ids, git_snapshots_after_workspace_mutation, GitReviewCheckout, GitReviewHooks, GitReviewProps, ReviewInputs};
use agent_pane_tasks::fork_tray;
use agent_pane_tasks::history_pane::{history_pane, HistoryPaneProps};
use agent_pane_tasks::shell_tasks::ShellTaskStore;
use agent_pane_tasks::subagent_panel::{streamed_subagent_panel, StreamedSubagentPanelProps};
use agent_pane_tasks::subagents::find_openable_subagent_view;
use agent_pane_tasks::task_container::{BrowserSession, TaskSources};
use agent_pane_tasks::tasks_pane::{tasks_pane, workflow_progress_by_run, workflow_run_ids_by_run, StoppingTasks, TasksPaneProps};
use agent_pane_tasks::{sources as task_sources, workflow_panel};
use agent_pane_terminal::{terminal_pane, terminal_workspace, NewTerminalMenu, ShellTaskOutcome, ShellTaskView, TerminalPaneProps, TerminalPhase};

use crate::actions::{self, close_pane, open_subagent_panel};
use crate::effects::{self, active_subagents, begin_git_mutation, git_mutation_disabled_reason, terminal_workspaces, workspace_git_mutation_running};
use crate::menu::{MenuItem, MenuSection};
use crate::side_pane::SidePane;
use crate::side_panel::BUTTON as BAR_BUTTON;
use crate::state::shell;
use crate::widgets::{machine_icon_name, spinner, tool_button};

/// What every pane is told about the conversation.
pub struct PaneContext {
    pub conversation_id: String,
    pub host_id: String,
    pub draft: bool,
    pub draft_workspace_id: Option<String>,
    pub layout: SidePaneLayout,
    /// The pane on screen, while the panel is out.
    pub visible: Option<String>,
}

impl PaneContext {
    pub fn of(app: &mut App) -> Option<Self> {
        let conversation_id = app.active_conversation_id()?;
        let host_id = app.host_conversation_id(&conversation_id);
        let draft = app.draft_is_active();
        let draft_workspace_id = if draft { Some(app.draft_named(&conversation_id).map_or(agent_client::workspaces::TEMPORARY_WORKSPACE_ID, |d| &d.workspace_id).to_owned()) } else { None };
        let layout = side_pane_layout_for(app.side_panes(), Some(&conversation_id)).clone();
        let visible = visible_pane(&layout).map(str::to_owned);
        Some(Self { conversation_id, host_id, draft, draft_workspace_id, layout, visible })
    }

    /// Whether a pane is the one on screen.
    pub fn is_visible(&self, pane: &str) -> bool {
        self.visible.as_deref() == Some(pane)
    }
}

/// What the files crate keeps a conversation's pages under.
pub fn files_pane_id(conversation_id: &str) -> String {
    format!("files:{conversation_id}")
}

/// The icon a kind of tab goes by in the strip.
pub fn pane_icon(pane: &str) -> &'static str {
    match pane_kind(pane) {
        SidePaneKind::Terminal => "SquareTerminal",
        SidePaneKind::Review => "GitCompareArrows",
        SidePaneKind::Preview => "Globe",
        SidePaneKind::Files => "Folder",
        SidePaneKind::Tasks => "ListChecks",
        SidePaneKind::Plan => "NotebookText",
        SidePaneKind::History => "History",
        SidePaneKind::Settings => "SlidersHorizontal",
        SidePaneKind::Subagent => "Bot",
        SidePaneKind::Conversation => "MessageSquare",
        SidePaneKind::Unknown => "File",
    }
}

/// What a pane is called, where what it shows has no name of its own.
pub fn pane_title(pane: &str) -> &'static str {
    match pane_kind(pane) {
        SidePaneKind::Terminal => t("终端", "Terminal"),
        SidePaneKind::Review => t("审阅", "Review"),
        SidePaneKind::Preview => t("预览", "Preview"),
        SidePaneKind::Files => t("文件", "Files"),
        SidePaneKind::Tasks => t("任务", "Tasks"),
        SidePaneKind::Plan => t("实施计划", "Implementation plan"),
        SidePaneKind::History => t("历史记录", "History"),
        SidePaneKind::Settings => t("对话设置", "Conversation settings"),
        SidePaneKind::Subagent => t("子代理", "Subagent"),
        SidePaneKind::Conversation => t("对话", "Conversation"),
        SidePaneKind::Unknown => "",
    }
}

/// Whether a pane is drawn only while it is on show: one that has nothing going on out of sight.
pub fn only_in_sight(pane: &str) -> bool {
    matches!(pane_kind(pane), SidePaneKind::Tasks | SidePaneKind::Settings | SidePaneKind::History)
}

/// `newTerminalMenu`, as the terminal crate takes it.
pub fn new_terminal_menu(app: &mut App) -> NewTerminalMenu {
    let workspaces = terminal_workspaces(app);
    let workspaces = workspaces.iter().map(|workspace| terminal_workspace(app, workspace)).collect();
    NewTerminalMenu { workspaces, selected: app.active_workspace_member() as u32, disabled: effects::lifecycle_operation_running(app) }
}

/// The terminal stays mounted while its pane is closed. Unmounting it would run the panel's teardown, which reports the
/// session idle, and a still-running shell would vanish from the task rows and from every terminal-busy guard that reads
/// them. Called every frame; the elements it returns are only used while the pane is open.
fn terminal_view(app: &mut App, cx: &PaneContext) -> E {
    // Open, as the terminal means it, is drawn: a tab out of sight takes no keys and no focus.
    let pane_open = cx.is_visible("terminal");
    let read_only_task = active_read_only_task(app, cx);
    let stopping = read_only_task.as_ref().is_some_and(|task| app.local::<StoppingTasks>().for_conversation(&cx.conversation_id).contains(&task.shell_task_id));
    let input_disabled_reason = workspace_git_mutation_running(app).then(|| t("Git 写操作进行中，完成后才能在终端输入", "A Git write is running. Wait for it to finish before typing in the terminal."));
    let conversation_id = cx.conversation_id.clone();
    let draft_workspace = cx.draft_workspace_id.clone();
    terminal_pane(
        app,
        TerminalPaneProps {
            owner_id: &cx.host_id,
            draft_workspace_id: cx.draft_workspace_id.as_deref(),
            pane_open,
            input_disabled_reason,
            read_only_task,
            read_only_stopping: stopping,
            on_stop_task: Some(Rc::new(|app: &mut App, task: &ShellTaskView| {
                agent_pane_tasks::shell_tasks::stop_shell_task(app, &task.conversation_id, &task.shell_task_id, |_, result| {
                    if let Err(error) = result {
                        eprintln!("Failed to stop task: {error}");
                    }
                });
            })),
            command_gate: {
                let conversation = conversation_id.clone();
                Rc::new(move |app: &mut App| !workspace_git_mutation_running(app) && !app.conversation_deletion_is_active(&conversation))
            },
            before_open: draft_workspace.map(|workspace| -> Arc<dyn Fn(&Task) + Send + Sync> {
                Arc::new(move |task: &Task| {
                    // A project the draft was just aimed at may still be on its way to the host.
                    let workspace = workspace.clone();
                    task.update(move |app| app.await_workspace_at_host(&workspace, |_, _| {}));
                })
            }),
            on_last_tab_closed: Rc::new(actions::last_terminal_closed),
        },
    )
}

/// The command the read-only page shows, found among the conversation's shell tasks.
pub(crate) fn active_read_only_task(app: &mut App, cx: &PaneContext) -> Option<ShellTaskView> {
    let read_only = agent_pane_terminal::store(app).tabs.layout(&cx.host_id).read_only?;
    let task = app.local::<ShellTaskStore>().tasks.iter().find(|task| task.shell_task_id == read_only)?.clone();
    let outcome = task.outcome.map(|outcome| match outcome {
        agent_pane_tasks::shell_tasks::ShellTaskOutcome::Succeeded => ShellTaskOutcome::Succeeded,
        agent_pane_tasks::shell_tasks::ShellTaskOutcome::Failed => ShellTaskOutcome::Failed,
        agent_pane_tasks::shell_tasks::ShellTaskOutcome::Stopped => ShellTaskOutcome::Stopped,
    });
    Some(ShellTaskView { shell_task_id: task.shell_task_id, conversation_id: task.conversation_id, tool_name: task.tool_name, command: task.command, stopping: task.stopping, outcome, exit_code: task.exit_code.map(i64::from), workspace_root: task.workspace_root, cwd: task.cwd })
}

/// Called every frame a conversation is on screen, whether or not the terminal pane is open. `None`: it has no tab in the
/// side panel, and nothing in it to keep.
pub fn keep_terminal_mounted(app: &mut App, cx: &PaneContext) -> Option<E> {
    let kept = agent_pane_terminal::store(app).tabs.layout(&cx.host_id);
    let empty = kept.tabs.is_empty() && kept.read_only.is_none();
    let tab = cx.layout.panes.iter().any(|pane| pane_kind(pane) == SidePaneKind::Terminal);
    (tab || !empty).then(|| terminal_view(app, cx))
}

/// `renderPane`: a pane's page.
pub fn render_pane(app: &mut App, cx: &PaneContext, pane: &str, terminal: &mut Option<E>) -> Option<SidePane> {
    match pane_kind(pane) {
        SidePaneKind::Terminal => Some(SidePane::new(pane, pane_title(pane), terminal.take()?)),
        SidePaneKind::Preview => preview_pane(app, cx, pane),
        SidePaneKind::Review => review_pane(app, cx, pane),
        SidePaneKind::Files => Some(files_pane_view(app, cx, pane)),
        SidePaneKind::Tasks => Some(tasks_page(app, cx, pane)),
        SidePaneKind::Plan => plan_pane(app, cx, pane),
        SidePaneKind::History => history_page(app, cx, pane),
        SidePaneKind::Subagent => subagent_pane(app, cx, pane),
        SidePaneKind::Conversation => conversation_pane(app, cx, pane),
        SidePaneKind::Settings => {
            let body = agent_settings_conv::conversation_settings_pane(app)?;
            Some(SidePane::new(pane, pane_title(pane), body))
        }
        SidePaneKind::Unknown => None,
    }
}

/// The workspaces a page may be opened for: `previewWorkspaceMenuItems`.
pub fn preview_workspace_menu_items(app: &mut App, disabled: bool) -> Vec<MenuItem> {
    let ssh_machines = app.doc.assets.execution_environments.ssh_machines.clone();
    terminal_workspaces(app)
        .iter()
        .enumerate()
        .map(|(index, workspace)| {
            let member = index as u32 + 1;
            let mut item = MenuItem::new(format!("workspace:{member}"), workspace.path.clone()).icon(machine_icon_name(workspace.machine.as_ref())).disabled(disabled);
            // A disabled row's title is taken for why it is disabled, and this one only says where the workspace is.
            if !disabled {
                item = item.title(workspace_location_title(&workspace.path, workspace.machine.as_ref(), &ssh_machines));
            }
            item.label_is_path = true;
            item.on(move |app: &mut App| actions::open_preview_page(app, member))
        })
        .collect()
}

fn preview_pane(app: &mut App, cx: &PaneContext, pane: &str) -> Option<SidePane> {
    // A session another conversation minted has no pane here; this guard covers the window where the layout and the
    // registry disagree.
    let target = pane_target(pane)?.to_owned();
    if !preview_sessions_for(app.side_panes(), Some(&cx.conversation_id)).iter().any(|session| *session == target) {
        return None;
    }
    let summary = app.model_run_summaries().into_iter().find(|(id, _)| *id == cx.conversation_id).map(|(_, summary)| summary);
    let automation_tool = summary.and_then(|summary| summary.browser_automation_tool.clone());
    let stopping = shell(app).automation_stopping.contains(&cx.conversation_id);
    let automation_holds = is_primary_preview_session(&target, &cx.host_id) && (automation_tool.is_some() || stopping);
    let page_workspace = preview_workspace_of(app.side_panes(), &target);
    let workspaces = terminal_workspaces(app);
    let page_machine = workspaces.get(page_workspace.saturating_sub(1) as usize).and_then(|workspace| workspace.machine.clone());
    let preview_target = actions::preview_target_for_page(app, &target);
    let link_notice = app.remote_link_notice(page_machine.as_ref());
    let initial = app.local::<BrowserController>().statuses.get(&target).cloned();
    // Out of sight, the native page goes: it would otherwise lie over whatever the panel shows instead.
    let active = cx.is_visible(pane);
    let file_target = primary_git_target_value(app);
    let background_sessions = {
        let sessions: Vec<String> = preview_sessions_for(app.side_panes(), Some(&cx.conversation_id)).to_vec();
        let controller = app.local::<BrowserController>();
        sessions.into_iter().filter(|session| *session != target && (is_primary_preview_session(session, &cx.host_id) || !controller.statuses.contains_key(session))).collect()
    };
    let conversation = cx.conversation_id.clone();
    let conversation_for_attach = conversation.clone();
    let opener = target.clone();
    let view = browser_pane(
        app,
        BrowserPaneProps {
            session_id: Some(target.clone()),
            background_sessions,
            active,
            target: preview_target,
            file_target,
            link_notice,
            trusted_overlay_rect: None,
            initial_status: initial,
            on_attach_image: Some(Rc::new(move |app: &mut App, name: String, png: Vec<u8>| crate::composer::attach_image(app, &conversation_for_attach, name, png))),
            on_element_picked: Some(Rc::new(move |app: &mut App, element| crate::composer::element_picked(app, &conversation, element))),
            on_open_page: Some(Rc::new(move |app: &mut App, url, done| actions::open_browser_tab(app, Some(&opener), url, done))),
            bottom_corner_radius: 0.0,
        },
    );
    let mut page = SidePane::new(pane, pane_title(pane), view.body);
    page.header = Some(view.toolbar);
    if automation_holds {
        let label = if stopping { t("正在停止页面操作", "Stopping page automation") } else { t("停止页面操作", "Stop page automation") };
        let conversation = cx.conversation_id.clone();
        page.trailing = Some(if stopping { row().size(BAR_BUTTON, BAR_BUTTON).center().tooltip(label).child(spinner(12.0)) } else { tool_button(("preview-stop-automation", cx.conversation_id.as_str()), "Square", label, BAR_BUTTON, 10.0).on_click(move |app: &mut App| actions::stop_automation(app, &conversation)) });
    }
    Some(page)
}

/// `activePrimaryGitTarget`: the conversation's own checkout when it is on this host.
fn primary_git_target_value(app: &mut App) -> Option<Value> {
    if app.active_workspace().is_some_and(|workspace| workspace.machine.is_some()) {
        return None;
    }
    effects::git_target_for_member(app, 1).and_then(|target| serde_json::to_value(target).ok())
}

fn review_pane(app: &mut App, cx: &PaneContext, pane: &str) -> Option<SidePane> {
    app.active_workspace_id()?;
    let pages = effects::review_pages(app);
    let member = crate::strip::shown_review(app, cx)?;
    let page = pages.into_iter().find(|entry| entry.member == member)?;
    let conversation = cx.conversation_id.clone();
    let reveal_request = shell(app).review_request.as_ref().filter(|(id, entry_member, _)| *id == conversation && *entry_member == page.member).map(|(_, _, request)| request.clone());
    let mutation_disabled_reason = git_mutation_disabled_reason(app, &conversation, page.member as u32);
    let checkout = GitReviewCheckout { worktree_name: page.worktree.as_ref().map(worktree_name), base_branch: page.worktree.as_ref().and_then(|w| w.base_branch.clone()), base_oid: page.worktree.as_ref().map(|w| w.base_oid.clone()).filter(|oid| !oid.is_empty()) };
    let key = format!("{}:{}:{}", conversation, page.member, git_review_snapshot_cache_key(&page.snapshot));
    let hooks = {
        let member = page.member as u32;
        let (snapshot_conversation, surface_key, has_worktree, registered) = (conversation.clone(), page.surface_key.clone(), page.worktree.is_some(), page.registered.clone());
        let (start_conversation, end_conversation, mention_conversation) = (conversation.clone(), conversation.clone(), conversation.clone());
        GitReviewHooks {
            on_snapshot_change: Rc::new(move |app: &mut App, next| {
                // Broadcast Git snapshots only to conversations using the same checkout. Drafts use the workspace root; worktree
                // conversations do not.
                let mut peers: Vec<(String, bool)> = app.active_workspace().map(|workspace| workspace.conversations.iter().map(|peer| (peer.id.clone(), worktree_for(&peer.worktrees, member as usize, &registered).is_some())).collect()).unwrap_or_default();
                if let Some(workspace) = app.active_workspace_id()
                    && app.draft_works_in(&workspace)
                {
                    peers.push((agent_client::drafts::draft_conversation_id(&workspace), false));
                }
                let ids: Vec<String> = git_snapshot_broadcast_ids(&peers, &snapshot_conversation, has_worktree).into_iter().map(|id| agent_pane_git::git_snapshot_key(&id, member)).collect();
                let surface = surface_key.clone();
                git_controller(app).update_snapshots(move |current| {
                    git_snapshots_after_workspace_mutation(current, &ids, &surface, next.as_ref());
                    true
                });
                repaint();
            }),
            on_mutation_start: Rc::new(move |app: &mut App| begin_git_mutation(app, &start_conversation, member)),
            on_mutation_end: Rc::new(move |app: &mut App| git_controller(app).release_mutation_lease(&end_conversation)),
            on_reveal_handled: Rc::new(|app: &mut App, nonce| {
                let state = shell(app);
                if state.review_request.as_ref().is_some_and(|(_, _, request)| request.nonce == nonce) {
                    state.review_request = None;
                }
            }),
            on_mention_line: Some(Rc::new(move |app: &mut App, path: &str, line| actions::mention_file_in_composer(app, &mention_conversation, &agent_client::file_mention::FileMention { path: path.to_owned(), workspace: Some(member), line }))),
        }
    };
    let view = git_review_panel(app, GitReviewProps { key, inputs: ReviewInputs { target: page.target.clone(), snapshot: page.snapshot.clone(), active: cx.is_visible(pane), checkout, reveal_request, mutation_disabled_reason }, hooks });
    let mut side = SidePane::new(pane, pane_title(pane), view.body);
    side.header = Some(view.header);
    side.menu_sections = view.menu_sections.into_iter().map(convert_git_section).collect();
    Some(side)
}

fn convert_git_section(section: agent_pane_git::MenuSection) -> MenuSection {
    let mut converted = MenuSection::new(section.id);
    converted.label = section.label;
    converted.items = section
        .items
        .into_iter()
        .map(|item| {
            let mut row = MenuItem::new(item.id, item.label);
            row.description = item.description;
            row.hint = item.hint;
            row.icon = item.icon.map(Into::into);
            row.checked = item.checked;
            row.disabled = item.disabled;
            row.on_select = item.on_select;
            row
        })
        .collect();
    converted
}

/// `filesPaneWorkspaces`: the conversation's workspaces as the file pane offers them, numbered the way the model addresses
/// them. A draft knows its project's workspaces and nothing it attached; one aimed at no project has none yet.
pub fn files_pane_workspaces(app: &mut App) -> Vec<FilesPaneWorkspace> {
    if app.draft_is_active() && effects::git_target_for_member(app, 1).is_none() {
        return Vec::new();
    }
    terminal_workspaces(app)
        .into_iter()
        .enumerate()
        // A temporary project's scratch directory is the host's to name; the renderer has no path for it.
        .filter(|(_, workspace)| !workspace.path.trim().is_empty())
        .map(|(index, workspace)| FilesPaneWorkspace { number: index as u32 + 1, machine: workspace.machine, path: workspace.path })
        .collect()
}

fn files_pane_view(app: &mut App, cx: &PaneContext, pane: &str) -> SidePane {
    let conversation = cx.conversation_id.clone();
    let workspaces = files_pane_workspaces(app);
    let ssh_machines = app.doc.assets.execution_environments.ssh_machines.clone();
    let open_request = shell(app).files_request.as_ref().filter(|(id, _)| *id == conversation).map(|(_, request)| request.clone());
    let mention_conversation = conversation.clone();
    let view = files_pane(
        app,
        FilesPaneProps {
            pane_id: files_pane_id(&conversation),
            workspaces,
            ssh_machines,
            host_windows: host_is_windows(agent_client::machine_shells::host_platform()),
            active: cx.is_visible(pane),
            open_request,
            on_open_request_handled: Some(Rc::new(|app: &mut App, nonce| {
                let state = shell(app);
                if state.files_request.as_ref().is_some_and(|(_, request)| request.nonce == nonce) {
                    state.files_request = None;
                }
            })),
            on_mention: Some(Rc::new(move |app: &mut App, mention| actions::mention_file_in_composer(app, &mention_conversation, &mention))),
        },
    );
    let mut page = SidePane::new(pane, pane_title(pane), view.body);
    page.menu_sections = view.menu_sections;
    page
}

/// `taskSources`.
pub fn task_sources_of(app: &mut App, cx: &PaneContext, agents: Vec<Rc<agent_pane_tasks::subagents::SubagentView>>) -> TaskSources {
    let conversation = cx.conversation_id.clone();
    let terminals: Vec<task_sources::TerminalSessionState> = agent_pane_terminal::store(app).controller.current().values().filter(|session| session.conversation_id == cx.host_id && session.phase == TerminalPhase::Running && (session.busy || session.has_history)).cloned().collect();
    let shell_tasks = app.local::<ShellTaskStore>().for_conversation(&conversation);
    let sessions: Vec<String> = preview_sessions_for(app.side_panes(), Some(&conversation)).to_vec();
    let browser_sessions: Vec<BrowserSession> = sessions.iter().filter_map(|session| app.local::<BrowserController>().statuses.get(session).map(|status| BrowserSession { session_id: session.clone(), status: status.clone() })).collect();
    let beside = app.is_beside();
    let state = shell(app);
    let preview_servers: Vec<task_sources::PreviewServerSnapshot> = if beside { state.preview_servers_of.get(&conversation).cloned().unwrap_or_default() } else { state.preview_servers.clone() };
    let summary = app.model_run_summaries().into_iter().find(|(id, _)| *id == conversation).map(|(_, summary)| summary);
    let plan = app.conversation_plan(&conversation);
    let prompt = app.active_tool_prompt(&conversation);
    let user_aborted_tasks = app.conversation(&conversation).map(|c| c.user_aborted_tasks.clone()).unwrap_or_default();
    TaskSources {
        conversation_id: Some(conversation.clone()),
        agents,
        terminals,
        shell_tasks,
        browser: None,
        preview_servers,
        browser_session_id: Some(conversation.clone()),
        browser_sessions: Some(browser_sessions),
        browser_automation_tool: summary.as_ref().and_then(|summary| summary.browser_automation_tool.clone()),
        browser_automation_stopping: shell(app).automation_stopping.contains(&conversation),
        model_request_id: summary.map(|summary| summary.request_id.clone()),
        user_aborted_tasks,
        plan,
        plan_awaiting_approval: prompt.is_some_and(|(prompt, _, _)| prompt.kind == PromptKind::PlanExit),
        plan_drafting: false,
        fork_decisions: app.fork_decisions(&conversation),
        inherited_model_id: agent_ui_composer::active_model_choice(app).map(|choice| choice.model.id),
        tool_explanation: None,
        now: None,
    }
}

/// The conversation's tasks.
fn tasks_page(app: &mut App, cx: &PaneContext, pane: &str) -> SidePane {
    let conversation = cx.conversation_id.clone();
    let (_, _, agents) = active_subagents(app, &conversation);
    let sources = task_sources_of(app, cx, agents.clone());
    let mut props = TasksPaneProps::new(sources, |app: &mut App, agent: &str| open_subagent_panel(app, agent), |app: &mut App, item| actions::stop_item(app, item));
    props.selected_agent_id = shown_subagent(&cx.layout).map(str::to_owned);
    props.selected_row_id = selected_task_row(app, cx);
    props.stopping_ids = app.local::<StoppingTasks>().for_conversation(&conversation);
    let (progress, run_ids) = workflow_tables(app, &conversation, &agents);
    props.workflow_progress = progress;
    props.workflow_run_ids = run_ids;
    let step_conversation = conversation.clone();
    props.on_workflow_step_control = Some(Rc::new(move |app: &mut App, run: &str, step, action| workflow_panel::control_workflow_step(app, &step_conversation, run, step, action)));
    props.on_open_item = Some(Rc::new(|app: &mut App, item| actions::open_task_item_page(app, item)));
    SidePane::new(pane, pane_title(pane), tasks_pane(app, props))
}

/// What happened to the conversation, or with a target, to that agent.
fn history_page(app: &mut App, cx: &PaneContext, pane: &str) -> Option<SidePane> {
    let conversation = cx.conversation_id.clone();
    let agent = match pane_target(pane) {
        Some(agent) => Some(history_agent(app, &conversation, agent)?),
        None => None,
    };
    let streaming = app.model_run_is_active(&conversation);
    // (an edit leaves the number of messages as it is)
    let revision = app.conversation(&conversation).map_or(0, |conversation| hash_key((conversation.contexts.len(), conversation.updated_at.as_str())));
    let mut props = HistoryPaneProps::new(conversation, revision, streaming);
    // An agent's entries go by its name, a workflow step's by the address the host publishes. One with neither has none, rather than
    // the conversation's own.
    props.owners = agent.as_ref().map(|agent| agent.ledger_owner.clone().into_iter().collect());
    let title = agent.as_ref().map_or_else(|| pane_title(pane).to_owned(), history_agent_title);
    Some(SidePane::new(pane, title, history_pane(app, props)))
}

/// The agent a history is of, while there is one.
pub fn history_agent(app: &mut App, conversation: &str, agent: &str) -> Option<Rc<agent_pane_tasks::subagents::SubagentView>> {
    let (_, _, agents) = active_subagents(app, conversation);
    find_openable_subagent_view(&agents, Some(agent)).cloned()
}

pub fn history_agent_title(agent: &Rc<agent_pane_tasks::subagents::SubagentView>) -> String {
    tf("{label} 的历史记录", "{label} · history", &[("label", &agent.label)])
}

/// `workflowProgressByRun` and `workflowRunIdsByRun`: from the run, or with no run from what a workflow that outlived the last
/// one has streamed since.
fn workflow_tables(app: &mut App, conversation: &str, agents: &[Rc<agent_pane_tasks::subagents::SubagentView>]) -> (HashMap<String, agent_pane_tasks::workflow_progress::WorkflowProgressView>, HashMap<String, String>) {
    if let Some(run) = app.run_view(conversation) {
        return (workflow_progress_by_run(agents, run.workflow_progress_by_call.as_ref()), workflow_run_ids_by_run(agents, &run.workflow_run_id_by_call));
    }
    match app.task_overlay(conversation) {
        Some(overlay) => (workflow_progress_by_run(agents, overlay.workflow_progress_by_call.as_ref()), workflow_run_ids_by_run(agents, &overlay.workflow_run_id_by_call)),
        None => (HashMap::new(), HashMap::new()),
    }
}

/// `selectedTaskRowId`: the task row the tab last on show belongs to, so the task list marks it as current.
fn selected_task_row(app: &mut App, cx: &PaneContext) -> Option<String> {
    let focused = cx.layout.active.as_deref()?;
    match pane_kind(focused) {
        SidePaneKind::Subagent => shown_subagent(&cx.layout).map(str::to_owned),
        SidePaneKind::Preview => Some(focused.to_owned()),
        // A command's row is marked while the terminal pane shows its output.
        SidePaneKind::Terminal => agent_pane_terminal::active_read_only_shell_task(app, &cx.host_id),
        SidePaneKind::Plan => Some("plan".to_owned()),
        SidePaneKind::History => pane_target(focused).map(str::to_owned),
        _ => None,
    }
}

/// The approval card, for a pane that owns it (`approvalDockOwner`).
fn owned_dock(app: &mut App, conversation: &str, owner: effects::DockOwner) -> Option<E> {
    if effects::approval_dock_owner(app, conversation) != owner {
        return None;
    }
    let (prompt, index, total) = app.active_tool_prompt(conversation)?;
    // `.tool-approval-dock`'s `calc(100% - 48px)`, which only the composer's own padding stands in for. Its `margin-bottom` is 10 px
    // under an agent's transcript.
    let foot = if owner == effects::DockOwner::Subagent { 8.0 } else { 0.0 };
    agent_ui_composer::approval_dock::tool_approval_dock(app, conversation, Some(&prompt), Some(agent_ui_composer::approval_dock::DockStack { index, total })).map(|dock| div().w_full().px(24.0).pb(foot).child(dock))
}

/// What the plan's tab is called, while there is a plan.
pub fn plan_title(app: &mut App, conversation: &str) -> Option<String> {
    let plan = app.conversation_plan(conversation)?;
    Some(agent_ui_chat::plan_page::plan_title(&plan.markdown).unwrap_or_else(|| pane_title("plan").to_owned()))
}

/// Whether the plan waits for an answer.
pub fn plan_awaits(app: &mut App, conversation: &str) -> bool {
    app.active_tool_prompt(conversation).is_some_and(|(prompt, _, _)| prompt.kind == PromptKind::PlanExit)
}

fn plan_pane(app: &mut App, cx: &PaneContext, pane: &str) -> Option<SidePane> {
    let t_ = theme();
    let plan = app.conversation_plan(&cx.conversation_id)?;
    let awaiting = plan_awaits(app, &cx.conversation_id);
    let title = plan_title(app, &cx.conversation_id)?;
    let status = text(agent_ui_chat::plan_page::plan_status_label(Some(&plan), awaiting)).ty(FINE).color(t_.text_secondary).nowrap().mr(4.0);
    // The exit card is answered here, beside the plan it is about.
    let dock = owned_dock(app, &cx.conversation_id, effects::DockOwner::Plan);
    let single_dollar_math = app.doc.global_settings.appearance.single_dollar_math;
    let mut page = SidePane::new(pane, title, agent_ui_chat::plan_page::plan_pane(("plan", cx.conversation_id.as_str()), Some(&plan), single_dollar_math, dock));
    page.trailing = Some(status);
    Some(page)
}

/// Another conversation, as it is on the page itself: its timeline over its composer. Out of sight it is not drawn at all; what it was
/// left at is kept for it as for any conversation (`effects::follow_conversation_beside`).
fn conversation_pane(app: &mut App, cx: &PaneContext, pane: &str) -> Option<SidePane> {
    let id = pane_target(pane)?;
    let title = app.conversation(id)?.title.clone();
    let body = if cx.is_visible(pane) && app.conversation_beside().as_deref() == Some(id) {
        app.as_conversation(id, |app| {
            let cx = PaneContext::of(app)?;
            let (_, _, agents) = active_subagents(app, id);
            let running = crate::chat::running_tasks(&task_sources_of(app, &cx, agents));
            Some(crate::chat::chat_view(app, id, running))
        })??
    } else {
        div()
    };
    Some(SidePane::new(pane, title, body))
}

fn subagent_pane(app: &mut App, cx: &PaneContext, pane: &str) -> Option<SidePane> {
    let conversation = cx.conversation_id.clone();
    let (contexts, revision, agents) = active_subagents(app, &conversation);
    let selected = shown_subagent(&cx.layout)?.to_owned();
    let view = find_openable_subagent_view(&agents, Some(&selected))?.clone();
    // Each agent is a tab of its own in the strip, so the page has no tabs of its own.
    let path_base_dir = crate::chat::timeline_path_base_dir(app);
    let close_pane_id = pane.to_owned();
    let dock = owned_dock(app, &conversation, effects::DockOwner::Subagent);
    let body = streamed_subagent_panel(
        app,
        StreamedSubagentPanelProps {
            conversation_id: conversation,
            rendered_contexts: &contexts,
            revision,
            selected_subagent_id: Some(view.id.clone()),
            on_select_agent: Rc::new(|app: &mut App, id: &str| open_subagent_panel(app, id)),
            on_close: Rc::new(move |app: &mut App| close_pane(app, &close_pane_id)),
            chromeless: true,
            path_base_dir,
            // Approval cards on subagent panes, so their source-navigation target remains visible and actionable.
            dock,
            transcript: &crate::chat::subagent_transcript,
        },
    )?;
    let mut page = SidePane::new(pane, view.label.clone(), body);
    // What happened to it is a tab of its own.
    page.trailing = view.ledger_owner.is_some().then(|| {
        let history = subagent_history_pane_id(&view.id);
        tool_button(("subagent-history", view.id.as_str()), "History", history_agent_title(&view), BAR_BUTTON, 15.0).on_click(move |app: &mut App| actions::open_pane(app, &history))
    });
    Some(page)
}

/// The agents the `subagent` tab has, as the strip draws them: one tab each. A tab still filed under the call id its agent
/// has since left resolves to the agent's view, and the effects move it over; until then the two must not draw twice.
pub fn subagent_tab_views(app: &mut App, cx: &PaneContext) -> Vec<Rc<agent_pane_tasks::subagents::SubagentView>> {
    if cx.layout.subagent_tabs.is_empty() {
        return Vec::new();
    }
    let (_, _, agents) = active_subagents(app, &cx.conversation_id);
    let mut views: Vec<Rc<agent_pane_tasks::subagents::SubagentView>> = Vec::new();
    for id in &cx.layout.subagent_tabs {
        if let Some(agent) = find_openable_subagent_view(&agents, Some(id))
            && !views.iter().any(|existing| existing.id == agent.id)
        {
            views.push(agent.clone());
        }
    }
    views
}

/// Keeps a machine's icon for what the menus show. Local until the composer's chips are published.
pub fn machine_label(app: &App, machine: Option<&RunTarget>) -> String {
    app.machine_label(machine).unwrap_or_else(|| t("本机", "This machine").to_owned())
}

/// The fork tray, a child of the window's root.
pub fn fork_tray_view(app: &mut App) -> Option<E> {
    let requests = app.local::<fork_tray::ForkStore>().requests.clone();
    let on_decide: fork_tray::ForkDecide = Rc::new(|app: &mut App, id: &str, approved| fork_tray::decide_fork_request(app, id, approved));
    let on_open: fork_tray::ForkOpenSource = Rc::new(|app: &mut App, workspace: &str, conversation: &str| app.select_conversation(workspace, conversation));
    let tray = fork_tray::fork_request_tray(&requests, crate::page::HEAD, on_decide, Some(on_open))?;
    // `useFloatingSurface`: lifted out of the tree, so a native browser page under it makes room as it does for a menu. The tray's
    // own width and offsets, and nothing a press or Escape could dismiss.
    let (window_w, _) = window_size();
    let width = 360f32.min(window_w - 24.0);
    Some(tray.overlay_at(window_w - width - 12.0, crate::page::HEAD + 12.0))
}
