//! The side panel's strip. Every page the panel can show is a tab of its own, whatever pane draws it: a shell, a page of files, a
//! workspace under review, a browser page, an agent. None of them has tabs inside. What there is to show is each pane's to
//! say; this puts it in one row, and carries what is done to a tab to the pane it is of.

use agent_client::prelude::*;
use agent_client::runs::ConversationStatus;
use agent_client::side_panes::{pane_is_open, pane_kind, pane_target, preview_sessions_for, preview_workspace_of, shown_tab, tab_after, tab_id, SidePaneKind, SidePaneLayout, SidePanesAction};
use agent_client::workspaces::{workspace_location_title, worktree_name};
use agent_pane_browser::controller::BrowserController;
use agent_pane_files::pane as files;
use agent_pane_files::pane_view::{file_rename_field, file_tabs};
use agent_pane_git::{git_controller, git_review_page_label, git_snapshot_for_workspace};
use agent_pane_terminal::{activate_terminal, close_terminal_tab, rename_terminal, terminal_rename_field, terminal_tabs};
use agent_ui_common::context_menu::{context_menu, ContextMenuAnchor, ContextMenuProps, ContextMenuSection};
use agent_ui_common::page_tabs::PageTab;

use crate::actions;
use crate::effects::{automation_holds, git_members, terminal_workspaces};
use crate::panes::{active_read_only_task, files_pane_id, pane_icon, pane_title, subagent_tab_views, PaneContext};
use crate::side_panel::PanelTab;
use crate::state::shell;

/// The tabs, in the strip's order: the ones it has a place for, then what has opened since.
pub fn tabs(app: &mut App, cx: &PaneContext, tasks_running: bool) -> Vec<PanelTab> {
    let mut tabs = Vec::new();
    // (a page's own id becomes its tab's)
    let of = |kind: SidePaneKind, mut tab: PageTab, activity: bool| {
        tab.id = tab_id(kind, &tab.id);
        PanelTab { tab, activity }
    };
    // A shell has a tab for as long as it runs, whoever started it.
    let read_only = active_read_only_task(app, cx);
    tabs.extend(terminal_tabs(app, &cx.host_id, read_only.as_ref()).into_iter().map(|(tab, busy)| of(SidePaneKind::Terminal, tab, busy)));
    if pane_is_open(&cx.layout, "files") {
        tabs.extend(file_tabs(app, &files_pane_id(&cx.conversation_id)).into_iter().map(|tab| of(SidePaneKind::Files, tab, false)));
    }
    tabs.extend(review_tabs(app, &cx.layout).into_iter().map(|(tab, dirty)| of(SidePaneKind::Review, tab, dirty)));
    tabs.extend(preview_tabs(app, cx).into_iter().map(|(tab, driven)| of(SidePaneKind::Preview, tab, driven)));
    if pane_is_open(&cx.layout, "subagent") {
        for view in subagent_tab_views(app, cx) {
            let mut tab = PageTab::new(view.id.clone(), view.label.clone());
            tab.icon = Some(pane_icon("subagent").into());
            tabs.push(of(SidePaneKind::Subagent, tab, false));
        }
    }
    // The panes that are a tab of their own.
    for pane in &cx.layout.panes {
        let page = match (pane_kind(pane), pane_target(pane)) {
            (SidePaneKind::Tasks, _) => Some((pane_title(pane).to_owned(), tasks_running)),
            (SidePaneKind::Settings, _) | (SidePaneKind::History, None) => Some((pane_title(pane).to_owned(), false)),
            (SidePaneKind::History, Some(agent)) => crate::panes::history_agent(app, &cx.conversation_id, agent).map(|agent| (crate::panes::history_agent_title(&agent), false)),
            (SidePaneKind::Plan, _) => crate::panes::plan_title(app, &cx.conversation_id).map(|title| (title, crate::panes::plan_awaits(app, &cx.conversation_id))),
            (SidePaneKind::Conversation, Some(id)) => app.conversation(id).map(|conversation| conversation.title.clone()).map(|title| (title, matches!(app.sidebar_conversation_status(id), ConversationStatus::Running | ConversationStatus::Blocked))),
            _ => None,
        };
        let Some((title, activity)) = page else { continue };
        let mut tab = PageTab::new(pane.clone(), title);
        tab.icon = Some(pane_icon(pane).into());
        tabs.push(PanelTab { tab, activity });
    }
    let place = |tab: &PanelTab| cx.layout.strip.iter().position(|id| *id == tab.tab.id).unwrap_or(usize::MAX);
    tabs.sort_by_key(place);
    tabs
}

/// The workspaces under review. With only one in the conversation there is nothing to tell apart; with more, a tab is named after
/// what it reviews: the workspace, the branch (the one a worktree was forked from, which is what its changes are read against)
/// and the worktree itself.
fn review_tabs(app: &mut App, layout: &SidePaneLayout) -> Vec<(PageTab, bool)> {
    if layout.review_tabs.is_empty() {
        return Vec::new();
    }
    let members = git_members(app);
    let ssh_machines = app.doc.assets.execution_environments.ssh_machines.clone();
    let mut tabs = Vec::new();
    for member in &layout.review_tabs {
        let Some(entry) = members.iter().find(|entry| entry.member == *member) else { continue };
        let snapshot = git_snapshot_for_workspace(git_controller(app).snapshots.get(&entry.key), Some(entry.surface_key.as_str())).flatten().cloned();
        let mut tab = PageTab::new(member.to_string(), t("审阅", "Review"));
        tab.icon = Some(pane_icon("review").into());
        let mut title = vec![workspace_location_title(&entry.registered.path, entry.registered.machine.as_ref(), &ssh_machines)];
        title.extend(entry.worktree.as_ref().map(|worktree| worktree.path.clone()));
        if let Some(reason) = shell(app).git_surface_failures.get(&entry.key) {
            title.push(tf("最近一次读取失败，显示的是上次的状态：{reason}", "The last read failed; this is the state from before: {reason}", &[("reason", reason)]));
            tab.icon = Some("CircleAlert".into());
        }
        tab.title = Some(title.join("\n"));
        if members.len() > 1 {
            let head = |snapshot: &agent_pane_git::git::GitWorkspaceSnapshot| snapshot.branch.clone().or_else(|| snapshot.head.as_ref().map(|head| head.chars().take(8).collect()));
            let branch = entry.worktree.as_ref().and_then(|worktree| worktree.base_branch.clone()).or_else(|| snapshot.as_ref().and_then(head)).unwrap_or_else(|| t("尚无提交", "No commits yet").to_owned());
            let worktree = entry.worktree.as_ref().map(worktree_name);
            tab.label = [Some(entry.registered.path.clone()), Some(branch.clone()), worktree.clone()].into_iter().flatten().collect::<Vec<_>>().join(" → ");
            tab.content = Some(git_review_page_label(&entry.registered.path, &branch, worktree.as_deref()));
        }
        tabs.push((tab, snapshot.is_some_and(|snapshot| !snapshot.is_clean)));
    }
    tabs
}

/// The conversation's browser pages, and whether the model is driving each. One showing nothing is a page the user opened to go
/// somewhere from; one the user has not opened, which waits for the model's tools to fill it, has no tab before they do.
fn preview_tabs(app: &mut App, cx: &PaneContext) -> Vec<(PageTab, bool)> {
    let sessions = preview_sessions_for(app.side_panes(), Some(&cx.conversation_id)).to_vec();
    if sessions.is_empty() {
        return Vec::new();
    }
    let workspaces = terminal_workspaces(app);
    let ssh_machines = app.doc.assets.execution_environments.ssh_machines.clone();
    let driven = automation_holds(app, &cx.conversation_id);
    let mut tabs = Vec::new();
    for session in sessions {
        let id = tab_id(SidePaneKind::Preview, &session);
        let controller = app.local::<BrowserController>();
        if controller.close_in_flight(&session) || (controller.page_is_blank(&session) && !cx.layout.panes.contains(&id) && !cx.layout.strip.contains(&id)) {
            continue;
        }
        let url = controller.page_url(&session).unwrap_or_default().to_owned();
        let name = controller.statuses.get(&session).and_then(|status| status.title.as_deref()).map(str::trim).filter(|title| !title.is_empty()).map(str::to_owned);
        let member = preview_workspace_of(app.side_panes(), &session);
        let workspace = workspaces.get(member.saturating_sub(1) as usize).filter(|_| workspaces.len() > 1);
        let mut tab = PageTab::new(session.clone(), t("新页面", "New page"));
        tab.icon = Some(pane_icon("preview").into());
        // Several workspaces tell their pages apart by number, and a page with nothing on it yet by where it would start.
        tab.badge = workspace.map(|_| member.to_string());
        if let Some(host) = url_host(&url) {
            tab.label = name.unwrap_or(host);
            tab.title = Some(url);
        } else if let Some(workspace) = workspace {
            tab.label = workspace.path.clone();
            tab.content = Some(agent_pane_terminal::path_text(workspace.path.clone(), "", CAPTION, None));
            tab.title = Some(workspace_location_title(&workspace.path, workspace.machine.as_ref(), &ssh_machines));
        }
        tabs.push((tab, driven && session == cx.host_id));
    }
    tabs
}

/// `splitBrowserAddress`'s host.
fn url_host(url: &str) -> Option<String> {
    let rest = url.split_once("://").map_or(url, |(_, rest)| rest);
    let host = rest.split(['/', '?', '#']).next().unwrap_or("");
    (!host.is_empty() && host != "about:blank").then(|| host.to_owned())
}

/// The workspace the review shows: the one last chosen, while it is among those under review.
pub fn shown_review(app: &mut App, cx: &PaneContext) -> Option<usize> {
    let tabs = &cx.layout.review_tabs;
    app.review_page_member(&cx.conversation_id).filter(|member| tabs.contains(member)).or_else(|| tabs.first().copied())
}

/// The tab the panel shows when it is out. `None`: it has none.
pub fn shown(app: &mut App, cx: &PaneContext) -> Option<String> {
    let pane = shown_tab(&cx.layout)?;
    let page = match pane_kind(pane) {
        SidePaneKind::Terminal => agent_pane_terminal::store(app).tabs.layout(&cx.host_id).active_id,
        SidePaneKind::Files => files::pane(app, &files_pane_id(&cx.conversation_id)).and_then(|state| state.active_page.clone()),
        SidePaneKind::Review => shown_review(app, cx).map(|member| member.to_string()),
        SidePaneKind::Subagent => cx.layout.active_subagent.clone(),
        _ => None,
    };
    Some(page.map_or_else(|| pane.to_owned(), |page| tab_id(pane_kind(pane), page)))
}

/// Shows a tab, leaving the panel out or away as it is.
pub fn select(app: &mut App, tab: &str) {
    let Some(cx) = PaneContext::of(app) else { return };
    let conversation_id = cx.conversation_id;
    let action = match (pane_kind(tab), pane_target(tab)) {
        (SidePaneKind::Subagent, Some(agent)) => SidePanesAction::OpenSubagent { conversation_id: conversation_id.clone(), subagent_id: agent.to_owned() },
        (kind, page) => {
            let pane = match (kind, page) {
                (SidePaneKind::Terminal, Some(shell)) => {
                    activate_terminal(app, &cx.host_id, shell);
                    "terminal"
                }
                (SidePaneKind::Files, Some(page)) => {
                    files::show_page(app, &files_pane_id(&conversation_id), page);
                    "files"
                }
                (SidePaneKind::Review, Some(member)) => {
                    if let Ok(member) = member.parse() {
                        app.set_review_page_member(&conversation_id, member);
                    }
                    "review"
                }
                // (its native page comes up with the next frame: `effects::keep_native_surface`)
                _ => tab,
            };
            SidePanesAction::Open { conversation_id: conversation_id.clone(), pane: pane.to_owned() }
        }
    };
    app.dispatch_side_panes(action);
    if !cx.layout.open {
        app.dispatch_side_panes(SidePanesAction::SetOpen { conversation_id, open: false });
    }
    repaint();
}

/// Closes a tab, and what is on it: a shell ends, a browser page is gone. Its neighbour takes over with the next frame
/// ([`follow`]).
pub fn close(app: &mut App, tab: &str) {
    let Some(cx) = PaneContext::of(app) else { return };
    let conversation_id = cx.conversation_id;
    match (pane_kind(tab), pane_target(tab)) {
        (SidePaneKind::Terminal, Some(shell)) => close_terminal_tab(app, &cx.host_id, shell, Rc::new(actions::last_terminal_closed)),
        (SidePaneKind::Files, Some(page)) => files::close_pages(app, &files_pane_id(&conversation_id), |entry| entry.id == page),
        (SidePaneKind::Review, Some(member)) => {
            if let Ok(member) = member.parse() {
                app.dispatch_side_panes(SidePanesAction::CloseReview { conversation_id, member });
            }
        }
        (SidePaneKind::Preview, Some(session)) => actions::close_preview_session(app, &conversation_id, session),
        (SidePaneKind::Subagent, Some(agent)) => app.dispatch_side_panes(SidePanesAction::CloseSubagent { conversation_id, subagent_id: agent.to_owned() }),
        _ => actions::close_pane(app, tab),
    }
    repaint();
}

/// The order the tabs were dragged into.
pub fn arrange(app: &mut App, tabs: Vec<String>) {
    let Some(cx) = PaneContext::of(app) else { return };
    app.dispatch_side_panes(SidePanesAction::SetStrip { conversation_id: cx.conversation_id, tabs, shown: cx.layout.shown });
    repaint();
}

/// A double click: a shell takes another name, and a page of files that was only being looked at stays.
pub fn double_click(app: &mut App, tab: &str) {
    let Some(cx) = PaneContext::of(app) else { return };
    match (pane_kind(tab), pane_target(tab)) {
        (SidePaneKind::Terminal, Some(shell)) => rename_terminal(app, &cx.host_id, shell),
        (SidePaneKind::Files, Some(page)) => files::keep_page(app, &files_pane_id(&cx.conversation_id), page),
        _ => {}
    }
}

/// The field in place of a tab's label while what it shows is being renamed there: the tab, and the field.
pub fn rename_field(app: &mut App, cx: &PaneContext) -> Option<(String, E)> {
    if let Some((shell, field)) = terminal_rename_field(app, &cx.host_id) {
        return Some((tab_id(SidePaneKind::Terminal, shell), field));
    }
    file_rename_field(app, &files_pane_id(&cx.conversation_id)).map(|(page, field)| (tab_id(SidePaneKind::Files, page), field))
}

/// The menu of a tab that was clicked with the other button.
pub struct TabMenu {
    at: (f32, f32),
    sections: Vec<ContextMenuSection>,
    serial: u64,
}

pub fn open_menu(app: &mut App, tab: &str, at: (f32, f32)) {
    let Some(cx) = PaneContext::of(app) else { return };
    let (SidePaneKind::Files, Some(page)) = (pane_kind(tab), pane_target(tab)) else { return };
    let Some(sections) = files::pane(app, &files_pane_id(&cx.conversation_id)).map(|state| files::tab_menu(state, page)) else { return };
    let state = shell(app);
    state.request_nonce += 1;
    state.tab_menu = Some(TabMenu { at, sections, serial: state.request_nonce });
    repaint();
}

pub fn menu(app: &mut App) -> Option<E> {
    let menu = shell(app).tab_menu.as_ref()?;
    let anchor = ContextMenuAnchor::Point { x: menu.at.0, y: menu.at.1 };
    Some(context_menu(("side-panel-tab-menu", menu.serial), ContextMenuProps::new(anchor, t("标签页", "Tab"), |app: &mut App| shell(app).tab_menu = None, menu.sections.clone())))
}

/// Keeps the strip in step with what there is, before a frame is drawn: what opened goes to its end, what is gone leaves it. When
/// that was the tab on show, the one beside it takes over, whatever pane that is of: the panes only know their own pages. Unless
/// its pane went on to a page that wasn't there before, which is then what the reader asked for.
pub fn follow(app: &mut App) {
    let Some(mut cx) = PaneContext::of(app) else { return };
    // A pane goes with the last of its pages.
    if pane_is_open(&cx.layout, "files") && files::has_no_pages(app, &files_pane_id(&cx.conversation_id)) {
        actions::close_pane(app, "files");
        let Some(now) = PaneContext::of(app) else { return };
        cx = now;
    }
    let tabs: Vec<String> = tabs(app, &cx, false).into_iter().map(|tab| tab.tab.id).collect();
    let is_there = |tab: &str| tabs.iter().any(|there| there == tab);
    let mut on_show = shown(app, &cx);
    let just_opened = on_show.as_deref().is_some_and(|tab| is_there(tab) && !cx.layout.strip.iter().any(|known| known == tab));
    let next = match cx.layout.shown.as_deref().filter(|tab| !just_opened && !is_there(tab)) {
        Some(gone) => tab_after(&cx.layout.strip, gone, is_there),
        // (a shell or a browser page the model opened has a tab nobody chose: it is what there is to see)
        None if on_show.is_none() => tabs.last().map(String::as_str),
        None => None,
    };
    if let Some(next) = next.filter(|next| on_show.as_deref() != Some(*next)) {
        select(app, next);
        on_show = Some(next.to_owned());
    }
    let on_show = on_show.filter(|tab| is_there(tab));
    if tabs != cx.layout.strip || on_show != cx.layout.shown {
        app.dispatch_side_panes(SidePanesAction::SetStrip { conversation_id: cx.conversation_id, tabs, shown: on_show });
    }
}
