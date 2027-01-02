//! A conversation in the side panel, beside the one on the page: opened there from the list, talked to there, and apart from the other in
//! what it holds and in what comes of it.

use agent_client::prelude::*;
use agent_client::side_panes::{side_pane_layout_for, visible_conversation, visible_pane, SidePaneLayout};
use agent_client::model::ContextItem;
use agent_page::menu::{row_key, trigger_key};
use agent_page::panes::PaneContext;
use agent_page::strip;
use agent_ui_composer::editor::textarea_key;

use crate::rig::*;
use crate::run::with_provider;

fn layout(app: &mut App, id: &str) -> SidePaneLayout {
    side_pane_layout_for(app.side_panes(), Some(id)).clone()
}

fn tab(id: &str) -> u64 {
    hash_key(("page-tab", "side-panel-tabs", format!("conversation:{id}").as_str()))
}

/// Two conversations of one project, the first on the page and the second opened beside it from its row's menu.
fn pair(rig: &mut Rig, app: &mut App) -> (String, String) {
    let first = rig.add_conversation(app, "ws1", "first");
    let second = rig.add_conversation(app, "ws1", "second");
    rig.click(app, ("conversation-main", first.as_str()));
    open_from_the_list(rig, app, &second);
    assert_eq!(app.active_conversation_id().as_deref(), Some(first.as_str()), "the page stays where it was");
    assert_eq!(visible_conversation(&layout(app, &first)), Some(second.as_str()));
    (first, second)
}

fn open_from_the_list(rig: &mut Rig, app: &mut App, id: &str) {
    let menu = ("conversation-options", id);
    rig.click(app, trigger_key(menu));
    rig.click(app, row_key(menu, "open-beside"));
    rig.frames(app, 6);
}

/// Where the side conversation has what the page has under the same key.
fn beside(app: &mut App, id: &str, key: fn() -> u64) -> Rect {
    app.as_conversation(id, |_| rect_of(key())).expect("the conversation").expect("it is on screen")
}

fn click_beside(rig: &mut Rig, app: &mut App, id: &str, key: fn() -> u64) {
    rig.frames(app, 2);
    let r = beside(app, id, key);
    rig.click_at(app, r.x + r.w / 2.0, r.y + r.h / 2.0);
}

fn users(app: &App, id: &str) -> Vec<String> {
    app.conversation(id).unwrap().contexts.iter().filter_map(|c| if let ContextItem::User { content, .. } = c { Some(content.clone()) } else { None }).collect()
}

#[test]
fn a_message_typed_beside_goes_to_that_conversation_and_the_page_keeps_its_own_words() {
    let (mut rig, mut app) = Rig::new("beside-send");
    let mock = with_provider(&mut rig, &mut app);
    let (first, second) = pair(&mut rig, &mut app);
    let panel = rig.rect(&mut app, "side-panel");
    let (own, other) = (rig.rect(&mut app, textarea_key()), beside(&mut app, &second, textarea_key));
    assert!(own.right() <= panel.x && other.x >= panel.x, "a composer each: {own:?} {other:?}");

    rig.click(&mut app, textarea_key());
    rig.type_text(&mut app, "for the page");
    click_beside(&mut rig, &mut app, &second, textarea_key);
    rig.type_text(&mut app, "for the side");
    assert_eq!((app.composer_draft(&first), app.composer_draft(&second)), ("for the page".to_owned(), "for the side".to_owned()));
    click_beside(&mut rig, &mut app, &second, agent_ui_composer::send_button_key);
    rig.until(&mut app, "the model to be asked", |_| !mock.requests.lock().unwrap().is_empty());
    let id = second.clone();
    rig.until(&mut app, "the reply", move |app| !app.model_run_is_active(&id) && app.conversation(&id).unwrap().contexts.iter().any(|c| matches!(c, ContextItem::Assistant { .. })));
    assert_eq!(users(&app, &second), ["hello", "for the side"]);
    assert_eq!(users(&app, &first), ["hello"]);
    assert_eq!(app.composer_draft(&first), "for the page");
    assert_eq!(app.active_conversation_id().as_deref(), Some(first.as_str()));
    // What it finished was seen, there on screen.
    assert_eq!(app.sidebar_conversation_status(&second), agent_client::runs::ConversationStatus::Idle);
}

#[test]
fn its_tab_goes_by_its_title_and_leaves_with_it() {
    let (mut rig, mut app) = Rig::new("beside-tab");
    let (first, second) = pair(&mut rig, &mut app);
    let short = rig.rect(&mut app, tab(&second));
    app.rename_conversation("ws1", &second, "a longer name than before");
    rig.frames(&mut app, 30);
    assert!(rig.rect(&mut app, tab(&second)).w > short.w + 20.0, "the tab has the new name");
    // Opened again, it is the same tab.
    open_from_the_list(&mut rig, &mut app, &second);
    assert_eq!(layout(&mut app, &first).strip, [format!("conversation:{second}")]);
    app.delete_conversation("ws1", &second);
    let gone = second.clone();
    rig.until(&mut app, "the conversation to leave", move |app| app.conversation(&gone).is_none());
    assert!(layout(&mut app, &first).strip.is_empty() && !rig.exists(&mut app, tab(&second)));
    assert_eq!(app.active_conversation_id().as_deref(), Some(first.as_str()));
}

#[test]
fn on_the_page_itself_it_is_in_one_place() {
    let (mut rig, mut app) = Rig::new("beside-page");
    let (first, second) = pair(&mut rig, &mut app);
    // The one on the page is not to be opened beside itself.
    let menu = ("conversation-options", first.as_str());
    rig.click(&mut app, trigger_key(menu));
    assert!(rect_of(row_key(menu, "pin")).is_some() && rect_of(row_key(menu, "open-beside")).is_none());
    rig.plain(&mut app, Key::Escape);
    assert_eq!(layout(&mut app, &first).strip.len(), 1);
    // The one beside, opened from the list, comes to the page, with a panel of its own.
    rig.click(&mut app, ("conversation-main", second.as_str()));
    rig.frames(&mut app, 4);
    assert_eq!(app.active_conversation_id().as_deref(), Some(second.as_str()));
    assert!(layout(&mut app, &second).strip.is_empty());
    assert!(app.conversation_beside().is_none());
    rig.click(&mut app, ("conversation-main", first.as_str()));
    rig.frames(&mut app, 4);
    assert_eq!(app.conversation_beside().as_deref(), Some(second.as_str()), "and it is there again with the other");
}

#[test]
fn a_page_opened_from_it_opens_beside_it_and_a_file_beside_the_page() {
    let (mut rig, mut app) = Rig::new("beside-panes");
    let (first, second) = pair(&mut rig, &mut app);
    std::fs::write(rig.project.join("a.txt"), "hello\n").unwrap();
    let path = rig.project.join("a.txt").to_string_lossy().into_owned();
    app.as_conversation(&second, |app| agent_page::actions::show_in_files(app, None, path.clone(), None, false, false));
    rig.frames(&mut app, 4);
    assert_eq!(app.active_conversation_id().as_deref(), Some(first.as_str()));
    assert_eq!(visible_pane(&layout(&mut app, &first)), Some("files"));
    assert_eq!(layout(&mut app, &first).strip.len(), 2, "beside its tab");

    app.as_conversation(&second, |app| agent_page::actions::open_pane(app, "tasks"));
    rig.frames(&mut app, 4);
    assert_eq!(app.active_conversation_id().as_deref(), Some(second.as_str()), "its tasks are a page beside it");
    let cx = PaneContext::of(&mut app).unwrap();
    assert_eq!(strip::shown(&mut app, &cx).as_deref(), Some("tasks"));
}

#[test]
fn each_is_scrolled_and_asked_about_on_its_own() {
    use agent_ui_chat::handlers::{delete_context, edits};
    let (mut rig, mut app) = Rig::new("beside-scroll");
    let (first, second) = pair(&mut rig, &mut app);
    for id in [first.clone(), second.clone()] {
        app.update_document_if(move |doc| {
            let conversation = doc.workspaces.iter_mut().flat_map(|w| w.conversations.iter_mut()).find(|c| c.id == id).unwrap();
            conversation.contexts = (0..120).map(|n| serde_json::from_value(json!({ "kind": "user", "id": format!("{id}-{n}"), "content": format!("message {n}"), "createdAt": "2026-01-01T00:00:00.000Z" })).unwrap()).collect();
            true
        });
    }
    app.update_document_if(|doc| {
        doc.global_settings.appearance.confirm_message_delete = true;
        true
    });
    rig.frames(&mut app, 12);
    let own = hash_key(("context-scroll", first.as_str()));
    let other = app.as_conversation(&second, |_| hash_key(("context-scroll", second.as_str()))).unwrap();
    let at = |app: &mut App, id: &str, key: u64| if id == second { app.as_conversation(id, |_| scroll_state(key)).unwrap() } else { scroll_state(key) }.expect("a timeline").0;
    let before = at(&mut app, &first, own);
    app.as_conversation(&second, |_| scroll_request(other, ScrollRequest::To(200.0)));
    rig.frames(&mut app, 120);
    let left_at = at(&mut app, &second, other);
    assert!(left_at < before - 50.0, "scrolled: {left_at} of {before}");
    assert!((at(&mut app, &first, own) - before).abs() < 2.0, "the page's stays");
    // Away and back, it is where it was left.
    agent_page::actions::open_pane(&mut app, "tasks");
    rig.frames(&mut app, 12);
    strip::select(&mut app, &format!("conversation:{second}"));
    rig.frames(&mut app, 12);
    let back = at(&mut app, &second, other);
    assert!((back - left_at).abs() < 2.0, "{back} {left_at}");

    // A question about one of its messages is asked for it, and answered about it.
    let item = app.conversation(&second).unwrap().contexts[3].clone();
    app.as_conversation(&second, |app| delete_context(app, &item, false));
    rig.frames(&mut app, 2);
    assert!(edits(&mut app).confirmation.is_none() && app.as_conversation(&second, |app| edits(app).confirmation.is_some()).unwrap());
    let accept = app.as_conversation(&second, |_| rect_of("timeline-confirm-accept")).unwrap().expect("a window that asks");
    rig.click_at(&mut app, accept.x + accept.w / 2.0, accept.y + accept.h / 2.0);
    rig.frames(&mut app, 4);
    assert_eq!((app.conversation(&second).unwrap().contexts.len(), app.conversation(&first).unwrap().contexts.len()), (119, 120));
}
