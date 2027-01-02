//! The side panel around real pages: its tabs, its divider, its toggle and its maximize button.

use agent_client::prelude::*;
use agent_client::side_panes::{preview_sessions_for, side_pane_layout_for, visible_pane, SidePaneLayout, SidePanesAction};
use agent_pane_browser::browser::BrowserStatus;
use agent_pane_browser::controller::BrowserController;
use agent_pane_terminal::TerminalTabsAction;
use agent_page::actions::{open_files_page, open_pane};
use agent_page::page::HEAD;
use agent_page::panes::PaneContext;
use agent_page::side_panel::{flex_for, split_main, MIN_CHAT_WIDTH, MIN_PANEL_WIDTH};
use agent_page::strip;

use crate::rig::*;

fn layout(app: &mut App) -> SidePaneLayout {
    let id = app.active_conversation_id();
    side_pane_layout_for(app.side_panes(), id.as_deref()).clone()
}

/// The tab on show.
fn shown(app: &mut App) -> String {
    let cx = PaneContext::of(app).expect("a conversation");
    strip::shown(app, &cx).expect("a tab")
}

fn row(id: &str) -> u64 {
    agent_page::launcher::row_key(id)
}

/// The tabs that are of one pane.
fn tabs_of(app: &mut App, pane: &str) -> Vec<String> {
    layout(app).strip.into_iter().filter(|tab| tab.split(':').next() == Some(pane)).collect()
}

fn tab(id: &str) -> u64 {
    hash_key(("page-tab", "side-panel-tabs", id))
}

fn tab_close(id: &str) -> (&'static str, &'static str, &str) {
    ("page-tab-close", "side-panel-tabs", id)
}

#[test]
fn the_main_area_splits_by_weight_until_a_minimum_wins_and_has_room_for_both_or_neither() {
    assert_eq!(split_main(1200.0, 2.0), Some((600.0, 600.0)));
    let (chat, panel) = split_main(800.0, 0.25).unwrap();
    assert_eq!((chat, panel), (800.0 - MIN_PANEL_WIDTH, MIN_PANEL_WIDTH), "a panel below its floor takes from the chat");
    let (chat, _) = split_main(700.0, 8.0).unwrap();
    assert_eq!(chat, MIN_CHAT_WIDTH);
    assert_eq!(split_main(MIN_CHAT_WIDTH + MIN_PANEL_WIDTH - 1.0, 1.0), None, "too narrow for both: the panel takes it all");
    // The weight that puts the divider somewhere puts it back there.
    let flex = flex_for(1000.0, 700.0);
    assert!((flex - 300.0 / 700.0 * 2.0).abs() < 1e-6);
    assert_eq!(split_main(1000.0, flex).map(|(chat, _)| chat.round()), Some(700.0));
    assert_eq!(flex_for(1000.0, 10_000.0), flex_for(1000.0, 1000.0 - MIN_PANEL_WIDTH), "the panel's floor");
    assert_eq!(flex_for(1000.0, -10_000.0), flex_for(1000.0, MIN_CHAT_WIDTH), "and the chat's");
}

#[test]
fn tabs_open_in_one_panel_beside_the_chat_and_close_again() {
    let (mut rig, mut app) = Rig::new("panel");
    let id = rig.add_conversation(&mut app, "ws1", "first");
    rig.click(&mut app, ("conversation-main", id.as_str()));
    assert!(!rig.exists(&mut app, "side-panel"), "a conversation starts with the panel away");
    open_pane(&mut app, "files");
    open_pane(&mut app, "settings");
    rig.frames(&mut app, 3);
    let (column, panel) = (rig.rect(&mut app, "main-column"), rig.rect(&mut app, "side-panel"));
    assert_eq!(panel.x, column.right(), "flat against the chat, no gutter");
    assert!((panel.right() - rig.win.0).abs() < 1.0, "and out to the window's edge: {panel:?}");
    assert_eq!(panel.y, 0.0, "its bar is the window's top row, beside the top bar");
    assert!(!rig.exists(&mut app, tab("tasks")), "only what was opened has a tab");
    let files = tabs_of(&mut app, "files").pop().expect("the page of files' own tab");
    assert!(rig.exists(&mut app, tab(&files)));
    assert_eq!(visible_pane(&layout(&mut app)), Some("settings"));
    // The page out of sight keeps its place, drawn nowhere.
    assert!(rig.exists(&mut app, ("side-panel-page", "files")));

    rig.click(&mut app, tab(&files));
    assert_eq!(visible_pane(&layout(&mut app)), Some("files"));
    rig.click(&mut app, tab_close(&files));
    rig.frames(&mut app, 2);
    assert_eq!(layout(&mut app).panes, ["settings"]);
    assert_eq!(visible_pane(&layout(&mut app)), Some("settings"), "the tab beside it takes over");
    rig.click(&mut app, tab_close("settings"));
    rig.frames(&mut app, 2);
    assert!(layout(&mut app).open && layout(&mut app).panes.is_empty(), "the last one leaves the panel out");
    assert!(rig.exists(&mut app, "side-panel-launcher"));
}

#[test]
fn a_panel_with_no_tab_offers_what_there_is_to_open_and_a_row_opens_its_tab() {
    let (mut rig, mut app) = Rig::new("launcher");
    let id = rig.add_conversation(&mut app, "ws1", "first");
    rig.click(&mut app, ("conversation-main", id.as_str()));
    rig.click(&mut app, "side-panel-toggle");
    let plus = agent_page::menu::trigger_key("side-panel-add");
    assert!(rig.exists(&mut app, "side-panel-launcher") && !rig.exists(&mut app, plus), "the list itself, and no button for it");
    assert!(!rig.exists(&mut app, row("review")), "no repository, no review");
    let mut last = 0.0;
    for id in ["tasks", "preview", "files", "terminal", "history", "settings"] {
        let key = if rig.exists(&mut app, row(id)) { row(id) } else { agent_page::menu::trigger_key(("side-panel-open", id)) };
        let at = rig.rect(&mut app, key);
        assert!(at.y > last, "{id} below the one before: {at:?}");
        last = at.y;
    }
    for pane in ["history", "settings", "tasks"] {
        rig.click(&mut app, row(pane));
        rig.frames(&mut app, 2);
        assert!(!rig.exists(&mut app, "side-panel-launcher") && rig.exists(&mut app, plus));
        assert_eq!(layout(&mut app).strip, [pane]);
        assert!(rig.exists(&mut app, ("side-panel-page", pane)));
        rig.click(&mut app, tab_close(pane));
        rig.frames(&mut app, 2);
        assert!(rig.exists(&mut app, "side-panel-launcher"));
    }
    // A conversation not begun has no history.
    app.open_draft_conversation(Some("ws1"));
    agent_page::actions::set_panel_open(&mut app, true);
    rig.frames(&mut app, 3);
    assert!(rig.exists(&mut app, row("tasks")) && !rig.exists(&mut app, row("history")));
}

#[test]
fn the_plus_goes_to_the_tab_of_what_there_is_one_of() {
    let (mut rig, mut app) = Rig::new("plus-jumps");
    let id = rig.add_conversation(&mut app, "ws1", "first");
    rig.click(&mut app, ("conversation-main", id.as_str()));
    for pane in ["tasks", "history", "settings"] {
        open_pane(&mut app, pane);
    }
    rig.frames(&mut app, 2);
    for pane in ["tasks", "settings", "history"] {
        rig.click(&mut app, agent_page::menu::trigger_key("side-panel-add"));
        rig.click(&mut app, agent_page::menu::row_key("side-panel-add", pane));
        rig.frames(&mut app, 2);
        assert_eq!(shown(&mut app), pane);
        assert_eq!(layout(&mut app).strip, ["tasks", "history", "settings"], "no second one");
    }
}

#[test]
fn a_panels_shortcut_brings_its_page_out_and_puts_the_panel_away_from_it() {
    let (mut rig, mut app) = Rig::new("panel-shortcuts");
    let id = rig.add_conversation(&mut app, "ws1", "first");
    rig.click(&mut app, ("conversation-main", id.as_str()));
    let shifted = |letter: char| KeyPress { key: Key::Char(letter), shift: true, cmd: true, alt: false, ctrl: false };
    for (press, pane) in [(shifted('j'), "tasks"), (shifted('f'), "files"), (shifted('h'), "history"), (KeyPress { shift: false, ..shifted('j') }, "terminal")] {
        rig.key(&mut app, press);
        rig.frames(&mut app, 2);
        assert_eq!(visible_pane(&layout(&mut app)), Some(pane));
        rig.key(&mut app, press);
        assert_eq!(visible_pane(&layout(&mut app)), None, "{pane} again");
    }
    assert_eq!(layout(&mut app).panes, ["tasks", "files", "history", "terminal"], "away, nothing closes");
    rig.key(&mut app, shifted('d'));
    assert_eq!(visible_pane(&layout(&mut app)), None, "nothing to review");
}

#[test]
fn the_toggle_stays_under_the_pointer_and_puts_the_panel_away_with_its_tabs_as_they_were() {
    let (mut rig, mut app) = Rig::new("panel-toggle");
    let id = rig.add_conversation(&mut app, "ws1", "first");
    rig.click(&mut app, ("conversation-main", id.as_str()));
    let away = rig.rect(&mut app, "side-panel-toggle");
    let bar = rig.rect(&mut app, "topbar");
    assert!((away.right() - bar.right()).abs() < 16.0, "the top bar's last button: {away:?} {bar:?}");
    rig.click(&mut app, "side-panel-toggle");
    assert!(layout(&mut app).open);
    assert!(rig.exists(&mut app, "side-panel"));
    let out = rig.rect(&mut app, "side-panel-toggle");
    assert_eq!((out.x, out.y), (away.x, away.y), "the panel's own bar's last, in the same spot");
    assert!(rig.exists(&mut app, "side-panel-launcher"), "a panel nothing was opened in comes out on what there is to open");

    open_pane(&mut app, "files");
    rig.click(&mut app, "side-panel-toggle");
    assert!(!rig.exists(&mut app, "side-panel"));
    assert_eq!(layout(&mut app).panes, ["files"], "away, nothing closes");
    assert_eq!(rig.rect(&mut app, "main-column").right(), rig.win.0, "and the chat has its room back");
    rig.click(&mut app, "side-panel-toggle");
    assert_eq!(visible_pane(&layout(&mut app)), Some("files"));
}

#[test]
fn a_pages_own_buttons_are_in_the_bar_only_while_it_is_on_show() {
    let (mut rig, mut app) = Rig::new("panel-actions");
    let id = rig.add_conversation(&mut app, "ws1", "first");
    rig.click(&mut app, ("conversation-main", id.as_str()));
    open_pane(&mut app, "files");
    rig.frames(&mut app, 3);
    let trigger = agent_page::menu::trigger_key("side-panel-menu");
    assert!(rig.exists(&mut app, trigger), "the files page's menu");
    let menu = rig.rect(&mut app, trigger);
    let expand = rig.rect(&mut app, "side-panel-expand");
    let toggle = rig.rect(&mut app, "side-panel-toggle");
    assert!(menu.right() <= expand.x && expand.right() <= toggle.x, "the page's, then maximize, then the toggle: {menu:?} {expand:?} {toggle:?}");
    open_pane(&mut app, "settings");
    assert!(!rig.exists(&mut app, trigger), "gone with the page");
    assert!(rig.exists(&mut app, "side-panel-expand"));
}

#[test]
fn the_plus_is_right_after_the_last_tab() {
    let (mut rig, mut app) = Rig::new("panel-plus");
    let id = rig.add_conversation(&mut app, "ws1", "first");
    rig.click(&mut app, ("conversation-main", id.as_str()));
    open_pane(&mut app, "settings");
    rig.frames(&mut app, 30);
    let plus = agent_page::menu::trigger_key("side-panel-add");
    let mut last = rig.rect(&mut app, tab("settings"));
    let mut at = rig.rect(&mut app, plus);
    assert!(at.x >= last.right() && at.x - last.right() < 12.0, "{at:?} after {last:?}");
    let before = at.x;
    open_files_page(&mut app, None);
    rig.frames(&mut app, 30);
    let files = tabs_of(&mut app, "files").pop().unwrap();
    (last, at) = (rig.rect(&mut app, tab(&files)), rig.rect(&mut app, plus));
    assert!(at.x > before && at.x >= last.right() && at.x - last.right() < 12.0, "{at:?} after {last:?}");
    // With more than there is room for it stays in the bar.
    for _ in 0..12 {
        open_files_page(&mut app, None);
        rig.frames(&mut app, 3);
    }
    rig.frames(&mut app, 30);
    let (at, expand) = (rig.rect(&mut app, plus), rig.rect(&mut app, "side-panel-expand"));
    assert!(at.right() <= expand.x, "{at:?} {expand:?}");
}

/// Where the button with one of these names is.
fn place_of(rig: &mut Rig, app: &mut App, names: &[&str]) -> accesskit::Rect {
    set_a11y_active(true);
    rig.frames(app, 4);
    let tree = take_a11y_update().expect("a client gets the tree").nodes;
    set_a11y_active(false);
    tree.iter().find(|(_, node)| node.label().is_some_and(|name| names.contains(&name))).and_then(|(_, node)| node.bounds()).unwrap_or_else(|| panic!("none of {names:?}"))
}

#[test]
fn every_page_leaves_the_panels_line_and_has_its_columns_toggle_in_one_place() {
    let (mut rig, mut app) = Rig::new("panel-line");
    let run = |args: &[&str]| std::process::Command::new("git").args(args).current_dir(&rig.project).output().unwrap();
    run(&["init", "-q"]);
    std::fs::write(rig.project.join("a.txt"), "hello\n").unwrap();
    let id = rig.add_conversation(&mut app, "ws1", "first");
    rig.click(&mut app, ("conversation-main", id.as_str()));
    rig.until(&mut app, "Git to answer", |app| !agent_page::effects::review_pages(app).is_empty());
    // (a second one, for the page of a conversation)
    let other = rig.add_conversation(&mut app, "ws1", "second");
    let mut toggles = Vec::new();
    for pane in ["tasks", "settings", "history", "files", "review", "terminal", "conversation"] {
        match pane {
            "conversation" => agent_page::actions::open_beside(&mut app, &other),
            "review" => agent_page::actions::open_git_review(&mut app, None),
            _ => open_pane(&mut app, pane),
        }
        rig.frames(&mut app, 12);
        let panel = rig.rect(&mut app, "side-panel");
        let shown = visible_pane(&layout(&mut app)).unwrap().to_owned();
        assert_eq!(shown.split(':').next(), Some(pane));
        let page = rig.rect(&mut app, ("side-panel-page", shown.as_str()));
        assert_eq!(page.x, panel.x + 1.0, "{pane} begins beside the line: {page:?} in {panel:?}");
        match pane {
            "files" => toggles.push(place_of(&mut rig, &mut app, &["Collapse file tree", "Expand file tree"])),
            "review" => toggles.push(place_of(&mut rig, &mut app, &["Hide files", "Show files"])),
            _ => {}
        }
    }
    assert_eq!(toggles[0], toggles[1], "the pages of files and of Git");
}

#[test]
fn dragging_the_divider_changes_the_split_everywhere_and_escape_puts_it_back() {
    let (mut rig, mut app) = Rig::new("divider");
    let id = rig.add_conversation(&mut app, "ws1", "first");
    rig.click(&mut app, ("conversation-main", id.as_str()));
    open_pane(&mut app, "tasks");
    rig.frames(&mut app, 3);
    let handle = rig.rect(&mut app, "side-panel-handle");
    let chat_before = rig.rect(&mut app, "main-column").w;
    let start = (handle.x + handle.w / 2.0, handle.y + 200.0);
    rig.press_and_move(&mut app, start, (start.0 - 100.0, start.1));
    rig.frames(&mut app, 2);
    let chat_after = rig.rect(&mut app, "main-column").w;
    assert!((chat_before - 100.0 - chat_after).abs() < 1.0, "the divider stays under the pointer: {chat_before} {chat_after}");
    assert!(rig.exists(&mut app, "resize-cursor"), "the drag keeps its cursor wherever the pointer goes");
    rig.plain(&mut app, Key::Escape);
    rig.frames(&mut app, 2);
    assert!(!rig.exists(&mut app, "resize-cursor"));
    assert!((rig.rect(&mut app, "main-column").w - chat_before).abs() < 1.0);
    rig.release(&mut app);

    // The width is the panel's, not the conversation's.
    rig.press_and_move(&mut app, start, (start.0 - 100.0, start.1));
    rig.release(&mut app);
    let other = rig.add_conversation(&mut app, "ws1", "second");
    rig.click(&mut app, ("conversation-main", other.as_str()));
    open_pane(&mut app, "tasks");
    assert!((rig.rect(&mut app, "main-column").w - chat_after).abs() < 1.0);
}

#[test]
fn a_maximized_panel_takes_the_area_and_leaves_nothing_of_the_chat_on_screen() {
    let (mut rig, mut app) = Rig::new("maximize");
    let id = rig.add_conversation(&mut app, "ws1", "first");
    rig.click(&mut app, ("conversation-main", id.as_str()));
    open_pane(&mut app, "tasks");
    rig.frames(&mut app, 2);
    let column = rig.rect(&mut app, "main-column");
    // The lower half of the chat, where the composer is and the panel is not.
    let in_lower_chat = |rig: &Rig| rig.glyphs().iter().filter(|(x, y)| *x >= column.x && *x < column.right() && *y > column.y + column.h / 2.0).count();
    assert!(in_lower_chat(&rig) > 0);

    rig.click(&mut app, "side-panel-expand");
    rig.frames(&mut app, 2);
    assert!(layout(&mut app).expanded);
    let panel = rig.rect(&mut app, "side-panel");
    assert_eq!((panel.x, panel.right()), (column.x, rig.win.0), "{panel:?}");
    assert_eq!(in_lower_chat(&rig), 0);
    assert!(rig.exists(&mut app, "main-column"), "the chat stays mounted, with its box");

    rig.click(&mut app, "side-panel-expand");
    rig.frames(&mut app, 2);
    assert!(!layout(&mut app).expanded);
    assert!(in_lower_chat(&rig) > 0, "the chat comes back as it was");
}

#[test]
fn the_top_bar_is_the_head_of_the_main_column_on_the_chats_ground() {
    let (mut rig, mut app) = Rig::new("flat");
    let id = rig.add_conversation(&mut app, "ws1", "first");
    rig.click(&mut app, ("conversation-main", id.as_str()));
    let (column, bar, chat) = (rig.rect(&mut app, "main-column"), rig.rect(&mut app, "topbar"), rig.rect(&mut app, "chat-surface"));
    assert_eq!((column.x, column.y), (bar.x, 0.0));
    assert_eq!(bar.w, column.w);
    assert_eq!((chat.x, chat.y, chat.w), (column.x, HEAD, column.w), "the chat right under it, edge to edge");
    assert_eq!(chat.bottom(), rig.win.1);
}

#[test]
fn the_conversation_tile_is_the_chat_timeline_and_its_questions_are_windows_of_the_root() {
    use agent_ui_chat::handlers::{delete_context, TimelineEdits};
    let (mut rig, mut app) = Rig::new("timeline");
    let id = rig.add_conversation(&mut app, "ws1", "first");
    rig.click(&mut app, ("conversation-main", id.as_str()));
    rig.frames(&mut app, 4);
    assert!(rig.exists(&mut app, hash_key(("context-scroll", id.as_str()))), "the timeline's scroller");

    let item = app.conversation(&id).unwrap().contexts[0].clone();
    agent_page::chat::edit_context(&mut app, item.id());
    rig.frames(&mut app, 2);
    assert!(app.local::<TimelineEdits>().editor.is_some(), "the edit shortcut opens the editor on that message");
    app.local::<TimelineEdits>().editor = None;

    // A delete that asks first asks in a window at the root, and Cancel leaves the message where it was.
    app.update_document_if(|doc| {
        doc.global_settings.appearance.confirm_message_delete = true;
        true
    });
    rig.frames(&mut app, 2);
    delete_context(&mut app, &item, false);
    rig.frames(&mut app, 2);
    assert!(app.local::<TimelineEdits>().confirmation.is_some());
    rig.click(&mut app, "timeline-confirm-cancel");
    assert!(app.local::<TimelineEdits>().confirmation.is_none());
    assert_eq!(app.conversation(&id).unwrap().contexts.len(), 1);
}

#[test]
fn a_subagents_pane_draws_its_transcript_on_the_same_surface_read_only() {
    let (mut rig, mut app) = Rig::new("transcript");
    let id = rig.add_conversation(&mut app, "ws1", "first");
    rig.click(&mut app, ("conversation-main", id.as_str()));
    let call: agent_client::model::ContextItem = serde_json::from_value(json!({
        "id": "tool-subagent", "kind": "tool", "toolName": "subagent", "input": { "task": "Check the routes", "name": "checker" },
        "result": { "success": true, "output": "done", "executedAt": "2026-07-14T01:31:00Z", "durationMs": 1 },
        "subagent": { "task": "Check the routes", "status": "completed", "updates": [], "contexts": [{ "id": "child-answer", "kind": "assistant", "content": "The routes are fine", "createdAt": "2026-07-14T01:31:00Z" }] },
        "createdAt": "2026-07-14T01:30:00Z"
    }))
    .expect("a subagent call");
    let conversation = id.clone();
    app.update_document_if(move |doc| {
        let conversation = doc.workspaces.iter_mut().flat_map(|workspace| workspace.conversations.iter_mut()).find(|item| item.id == conversation).expect("the conversation");
        conversation.contexts.push(call.clone());
        true
    });
    rig.frames(&mut app, 3);
    let (_, _, agents) = agent_page::effects::active_subagents(&mut app, &id);
    let agent = agents.first().expect("the agent the call started").id.clone();
    agent_page::actions::open_subagent_panel(&mut app, &agent);
    rig.frames(&mut app, 4);
    assert!(rig.exists(&mut app, ("side-panel-page", "subagent")), "its page");
    assert!(rig.exists(&mut app, tab(&format!("subagent:{agent}"))), "under a tab of its own");
    // A transcript's timeline goes by its first context.
    let timeline = format!("transcript:{}", agents[0].contexts[0].id());
    assert!(rig.exists(&mut app, hash_key(("context-scroll", timeline.as_str()))), "and the transcript in it");
}

#[test]
fn a_timeline_comes_back_where_it_was_left_and_a_new_one_opens_on_its_end() {
    let (mut rig, mut app) = Rig::new("scroll-memory");
    let long = |id: String| -> Vec<agent_client::model::ContextItem> {
        (0..120).map(|n| serde_json::from_value(json!({ "kind": "user", "id": format!("{id}-{n}"), "content": format!("message {n}"), "createdAt": "2026-01-01T00:00:00.000Z" })).unwrap()).collect()
    };
    let first = rig.add_conversation(&mut app, "ws1", "first");
    let second = rig.add_conversation(&mut app, "ws1", "second");
    let (one, two) = (first.clone(), second.clone());
    let (fill_one, fill_two) = (long(one.clone()), long(two.clone()));
    app.update_document_if(move |doc| {
        for conversation in doc.workspaces.iter_mut().flat_map(|workspace| workspace.conversations.iter_mut()) {
            if conversation.id == one {
                conversation.contexts = fill_one.clone();
            } else if conversation.id == two {
                conversation.contexts = fill_two.clone();
            }
        }
        true
    });
    let scroller = |id: &str| hash_key(("context-scroll", id));
    rig.click(&mut app, ("conversation-main", first.as_str()));
    rig.frames(&mut app, 12);
    let (top, content, viewport) = scroll_state(scroller(&first)).expect("the first timeline");
    assert!(content > viewport * 2.0, "long enough to scroll: {content} {viewport}");
    assert!((top - (content - viewport)).abs() < 2.0, "it opens on its end: {top} of {content} in {viewport}");

    scroll_request(scroller(&first), ScrollRequest::To(200.0));
    rig.frames(&mut app, 120);
    let left_at = scroll_state(scroller(&first)).expect("the first timeline").0;
    assert!(left_at < content - viewport - 50.0, "scrolled away from the end: {left_at}");

    rig.click(&mut app, ("conversation-main", second.as_str()));
    rig.frames(&mut app, 12);
    let (top, content, viewport) = scroll_state(scroller(&second)).expect("the second timeline");
    assert!((top - (content - viewport)).abs() < 2.0, "the other one opens on its end: {top} of {content} in {viewport}");

    rig.click(&mut app, ("conversation-main", first.as_str()));
    rig.frames(&mut app, 12);
    let back = scroll_state(scroller(&first)).expect("the first timeline").0;
    assert!((back - left_at).abs() < 2.0, "and the first comes back where it was: {back} {left_at}");
}

#[test]
fn a_session_showing_nothing_has_a_tab_only_once_it_was_opened_and_keeps_it() {
    let (mut rig, mut app) = Rig::new("blank-pages");
    let id = rig.add_conversation(&mut app, "ws1", "first");
    rig.click(&mut app, ("conversation-main", id.as_str()));
    let owner = app.host_conversation_id(&id);
    let (loaded, waiting) = (format!("{owner}#loaded"), format!("{owner}#waiting"));
    for session in [&owner, &loaded, &waiting] {
        app.dispatch_side_panes(SidePanesAction::RegisterPreview { conversation_id: id.clone(), session_id: session.clone(), workspace: None });
    }
    let page = BrowserStatus { url: "http://localhost:5173/".to_owned(), title: Some("Shop".to_owned()), has_page: true, ..BrowserStatus::default() };
    let controller = app.local::<BrowserController>();
    controller.statuses.insert(loaded.clone(), page);
    controller.statuses.insert(owner.clone(), BrowserStatus::default());
    rig.frames(&mut app, 2);
    // The conversation's own page is what the model's tools fill, and one not heard from yet may be about to show something.
    assert_eq!(tabs_of(&mut app, "preview"), [format!("preview:{loaded}")], "only what shows something has a tab");
    // One left where it was stays: the reader opened it, and closes it.
    let kept = layout(&mut app).strip.into_iter().chain([format!("preview:{waiting}")]).collect();
    app.dispatch_side_panes(SidePanesAction::SetStrip { conversation_id: id.clone(), tabs: kept, shown: None });
    rig.frames(&mut app, 2);
    assert_eq!(tabs_of(&mut app, "preview"), [format!("preview:{loaded}"), format!("preview:{waiting}")]);
    assert_eq!(preview_sessions_for(app.side_panes(), Some(&id)), [owner, loaded, waiting]);
}

#[test]
fn every_shell_and_page_of_files_is_a_tab_of_the_one_strip() {
    let (mut rig, mut app) = Rig::new("one-strip");
    let id = rig.add_conversation(&mut app, "ws1", "first");
    rig.click(&mut app, ("conversation-main", id.as_str()));
    let owner = app.host_conversation_id(&id);
    open_pane(&mut app, "terminal");
    rig.frames(&mut app, 2);
    open_files_page(&mut app, None);
    rig.frames(&mut app, 2);
    agent_pane_terminal::store(&mut app).tabs.apply(TerminalTabsAction::Add { conversation_id: owner.clone(), launch: None });
    open_pane(&mut app, "terminal");
    rig.frames(&mut app, 2);
    open_files_page(&mut app, None);
    rig.frames(&mut app, 2);
    let (shells, pages) = (tabs_of(&mut app, "terminal"), tabs_of(&mut app, "files"));
    assert_eq!((shells.len(), pages.len()), (2, 2), "{:?}", layout(&mut app).strip);
    let opened = [shells[0].clone(), pages[0].clone(), shells[1].clone(), pages[1].clone()];
    assert_eq!(layout(&mut app).strip, opened, "in the order they were opened, whatever pane they are of");
    assert_eq!(shown(&mut app), pages[1], "the last one opened");
    for tab_id in &opened {
        assert!(rig.exists(&mut app, tab(tab_id)), "{tab_id}");
    }

    // Each is one click away, and shows its own page of the pane it is of.
    rig.click(&mut app, tab(&shells[0]));
    assert_eq!((visible_pane(&layout(&mut app)).map(str::to_owned), shown(&mut app)), (Some("terminal".to_owned()), shells[0].clone()));
    rig.click(&mut app, tab(&pages[0]));
    assert_eq!((visible_pane(&layout(&mut app)).map(str::to_owned), shown(&mut app)), (Some("files".to_owned()), pages[0].clone()));

    // One closed hands over to the next along, which here is of another pane.
    rig.click(&mut app, tab_close(&pages[0]));
    rig.frames(&mut app, 2);
    assert_eq!(shown(&mut app), shells[1]);
    assert_eq!(layout(&mut app).strip, [shells[0].clone(), shells[1].clone(), pages[1].clone()]);

    // Any order the reader likes, across the panes.
    strip::arrange(&mut app, vec![pages[1].clone(), shells[1].clone(), shells[0].clone()]);
    rig.frames(&mut app, 2);
    assert_eq!(layout(&mut app).strip, [pages[1].clone(), shells[1].clone(), shells[0].clone()]);
    assert_eq!(shown(&mut app), shells[1], "the same one on show");

    // The last page of a pane takes the pane with it.
    rig.click(&mut app, tab(&pages[1]));
    rig.click(&mut app, tab_close(&pages[1]));
    rig.frames(&mut app, 2);
    assert_eq!(shown(&mut app), shells[1]);
    assert_eq!(layout(&mut app).panes, ["terminal"]);
}

#[test]
fn a_tab_of_the_strip_takes_a_name_and_a_menu_where_its_page_has_them() {
    let (mut rig, mut app) = Rig::new("strip-tab-menu");
    let id = rig.add_conversation(&mut app, "ws1", "first");
    rig.click(&mut app, ("conversation-main", id.as_str()));
    let owner = app.host_conversation_id(&id);
    open_pane(&mut app, "files");
    rig.frames(&mut app, 2);
    open_pane(&mut app, "terminal");
    rig.frames(&mut app, 2);
    let (shell, page) = (tabs_of(&mut app, "terminal").remove(0), tabs_of(&mut app, "files").remove(0));

    rig.double_click(&mut app, tab(&shell));
    rig.frames(&mut app, 2);
    assert!(rig.exists(&mut app, hash_key(("field", "terminal-rename-field"))), "the name is typed in the tab");
    rig.type_text(&mut app, "build");
    rig.plain(&mut app, Key::Enter);
    rig.frames(&mut app, 2);
    assert!(!rig.exists(&mut app, hash_key(("field", "terminal-rename-field"))));
    assert!(agent_pane_terminal::store(&mut app).tabs.layout(&owner).tabs[0].name.as_deref().is_some_and(|name| name.ends_with("build")));

    let middle = |rig: &mut Rig, app: &mut App, id: &str| {
        let rect = rig.rect(app, tab(id));
        (rect.x + rect.w / 2.0, rect.y + rect.h / 2.0)
    };
    let at = middle(&mut rig, &mut app, &shell);
    rig.right_click_at(&mut app, at.0, at.1);
    assert!(strip::menu(&mut app).is_none(), "a shell's tab has nothing to offer there");
    let at = middle(&mut rig, &mut app, &page);
    rig.right_click_at(&mut app, at.0, at.1);
    rig.frames(&mut app, 3);
    let serial = agent_page::state::shell(&mut app).request_nonce;
    rig.click(&mut app, agent_ui_common::context_menu::menu_row_key(("side-panel-tab-menu", serial), &[], "close"));
    rig.frames(&mut app, 2);
    assert!(tabs_of(&mut app, "files").is_empty(), "{:?}", layout(&mut app).strip);
    assert!(strip::menu(&mut app).is_none());
}
