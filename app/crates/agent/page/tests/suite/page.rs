//! The page in the app's window: its look, its list, what it asks of the app.

use agent_client::i18n;
use agent_client::prelude::*;
use agent_client::runs::ConversationStatus;
use agent_page::page::{self, Ask};

use crate::rig::*;

fn drawn(rig: &Rig, color: Color) -> bool {
    rig.scene.layers.iter().flat_map(|layer| layer.rects.iter()).any(|rect| rect.fill == color)
}

#[test]
fn the_page_lies_on_the_apps_ground() {
    let (mut rig, mut app) = Rig::new("page-look");
    assert!(rig.exists(&mut app, "sidebar-head"));
    assert!(drawn(&rig, Theme::dark().mica_base));
}

#[test]
fn the_apps_language_is_in_use_from_the_first_frame() {
    let (mut rig, mut app) = Rig::new("page-language");
    for language in [i18n::Lang::ZH, i18n::Lang::EN, i18n::Lang::ZH] {
        i18n::set(language);
        page::follow_language(&mut app);
        rig.frames(&mut app, 3);
        assert_eq!((i18n::current(), app.doc.global_settings.app_language), (language, language));
    }
}

#[test]
fn with_no_model_the_empty_page_leads_to_the_apps_services() {
    let (mut rig, mut app) = Rig::new("page-landing");
    page::new_task(&mut app);
    rig.click(&mut app, "landing-services");
    assert_eq!(page::take_asked(&mut app), Some(Ask::Services));
    assert_eq!(page::take_asked(&mut app), None, "asked once");
}

#[test]
fn the_list_stands_beside_the_conversation_and_lies_over_it_where_there_is_no_room() {
    let (mut rig, mut app) = Rig::new("page-list");
    let first = rig.add_conversation(&mut app, "ws1", "first");
    let second = rig.add_conversation(&mut app, "ws1", "second");
    rig.click(&mut app, ("conversation-main", first.as_str()));
    assert!(page::list_is_open(&mut app), "there is room: opening a conversation leaves it");

    rig.win.0 = 700.0;
    assert!(!rig.exists(&mut app, "sidebar-head"), "no room: not before it is asked for");
    page::toggle_list(&mut app);
    rig.click(&mut app, ("conversation-main", second.as_str()));
    assert_eq!(app.active_conversation_id().as_deref(), Some(second.as_str()));
    assert!(!rig.exists(&mut app, "sidebar-head"), "what was looked for is open");

    page::toggle_list(&mut app);
    assert!(rig.exists(&mut app, "sidebar-head"));
    rig.click_at(&mut app, 690.0, 400.0);
    assert!(!rig.exists(&mut app, "sidebar-head"), "a press beside it puts it away");

    rig.win.0 = WIN.0;
    assert!(rig.exists(&mut app, "sidebar-head"), "with the room back it is as it was left");
    page::toggle_list(&mut app);
    assert!(!rig.exists(&mut app, "sidebar-head"));
}

#[test]
fn the_pages_own_buttons_put_the_list_away_and_bring_it_back() {
    let (mut rig, mut app) = Rig::new("page-buttons");
    assert!(rig.exists(&mut app, "sidebar-head"), "its head");
    assert!(!rig.exists(&mut app, "list-away-buttons"), "the list's head has them");
    rig.click(&mut app, "list-toggle");
    assert!(!rig.exists(&mut app, "sidebar-head") && rig.exists(&mut app, "list-away-buttons"), "the conversation's head has them");
    rig.click(&mut app, "list-toggle");
    assert!(rig.exists(&mut app, "sidebar-head") && !rig.exists(&mut app, "list-away-buttons"));
}

#[test]
fn the_lists_head_begins_with_its_toggle_and_a_new_conversation_is_the_row_under_it() {
    let (mut rig, mut app) = Rig::new("page-head");
    let id = rig.add_conversation(&mut app, "ws1", "first");
    let (head, toggle, search, row) = (rig.rect(&mut app, "sidebar-head"), rig.rect(&mut app, "list-toggle"), rig.rect(&mut app, "search-open"), rig.rect(&mut app, "new-task"));
    assert!(toggle.x < head.x + 10.0 && toggle.right() < search.x, "{toggle:?} {search:?}");
    let list = rig.rect(&mut app, "sidebar");
    assert!(row.y >= head.bottom() && row.w > list.w - 20.0, "a row of its own: {row:?} in {list:?}");
    assert!(row.bottom() <= rig.rect(&mut app, ("workspace-toggle", "ws1")).y, "over the projects");

    // Lit while a draft is on the page, and only then.
    let lit = |rig: &mut Rig, app: &mut App| {
        rig.input.pointer = None;
        rig.frames(app, 30);
        let r = rect_of("new-task").unwrap();
        rig.scene.layers.iter().flat_map(|layer| layer.rects.iter()).any(|rect| rect.fill == Theme::dark().subtle_pressed && rect.rect == [r.x, r.y, r.w, r.h])
    };
    rig.click(&mut app, ("conversation-main", id.as_str()));
    assert!(!app.draft_is_active() && !lit(&mut rig, &mut app));
    rig.click(&mut app, "new-task");
    assert!(app.draft_is_active() && lit(&mut rig, &mut app));
    assert_eq!(app.active_workspace_id().as_deref(), Some("ws1"), "of the project it was in");
    assert_eq!(app.active_conversation_view().unwrap().title, t("新对话", "New conversation"), "called what the row says");

    // Away and back, the toggle is under the pointer all the time.
    rig.click(&mut app, "list-toggle");
    assert_eq!(rig.rect(&mut app, "list-toggle"), toggle);
}

#[test]
fn at_rest_there_is_nothing_for_the_apps_light() {
    let (mut rig, mut app) = Rig::new("page-status");
    rig.add_conversation(&mut app, "ws1", "first");
    rig.frames(&mut app, 2);
    assert!(page::status(&mut app) == ConversationStatus::Idle);
}

#[test]
fn the_settings_are_asked_of_the_app_and_drawn_by_it() {
    let (mut rig, mut app) = Rig::new("page-settings");
    page::open_settings(&mut app);
    assert_eq!(page::settings_open(&mut app), Some(page::SettingsView::Providers), "asked for in here");
    assert!(!rig.exists(&mut app, "settings-close"), "no window of its own");
    page::show_settings(&mut app, page::SettingsView::Usage);
    assert_eq!(page::settings_open(&mut app), Some(page::SettingsView::Usage));
    page::leave_settings(&mut app);
    assert_eq!(page::settings_open(&mut app), None);
}

/// A window with nothing happening in it draws nothing, and one drawn again for something else works out no layout.
/// A task not sent yet has its tools as a conversation has, so a call can be placed in it.
#[test]
fn a_new_task_offers_the_tools_it_has_on_under_a_right_click() {
    use agent_ui_common::context_menu::menu_row_key;
    let (mut rig, mut app) = Rig::new("page-draft-tools");
    page::new_task(&mut app);
    rig.frames(&mut app, 3);
    let id = app.active_conversation_id().expect("the draft is open");
    assert!(app.conversation(&id).is_none(), "nothing is saved yet");
    let on = app.draft_named(&id).expect("a draft").settings.enabled_tools.clone();
    assert!(on.iter().any(|name| name == "read"), "{on:?}");
    let scroller = hash_key(("context-scroll", id.as_str()));
    let ground = rect_of(scroller).expect("the timeline");
    rig.right_click_at(&mut app, ground.x + 12.0, ground.y + 12.0);
    let row = |path: &[&str], id: &str| menu_row_key(("tl-menu", scroller), path, id);
    let tool = rig.rect(&mut app, row(&[], "tool"));
    rig.click_at(&mut app, tool.x + 20.0, tool.y + tool.h * 0.5);
    assert!(rig.exists(&mut app, row(&["tool"], "Filesystem")), "its tools, by what they are for");
}

#[test]
fn a_page_at_rest_asks_for_no_frame_and_lays_nothing_out() {
    let (mut rig, mut app) = Rig::new("page-rest");
    let id = rig.add_conversation(&mut app, "ws1", "first");
    rig.click(&mut app, ("conversation-main", id.as_str()));
    let mut asked = Vec::new();
    for _ in 0..200 {
        rig.time += 0.1;
        fluent::el::take_repaint_request();
        rig.frame(&mut app);
        asked.push((rig.asked, fluent::el::last_render_phases().laid_out, fluent::el::take_repaint_request()));
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    let rest = ((false, None, None), 0, false);
    assert!(asked[150..].iter().all(|asked| *asked == rest), "{:?}", &asked[190..]);
}
