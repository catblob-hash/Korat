//! `Sidebar.tsx` driven by the pointer, over a real document.

use fluent::el::hash_key;
use agent_client::prelude::*;
use agent_client::runs::ConversationStatus;
use agent_page::menu::{row_key, trigger_key};
use agent_page::sidebar::*;

use crate::rig::*;

#[test]
fn a_click_on_a_row_opens_that_conversation() {
    let (mut rig, mut app) = Rig::new("select");
    let first = rig.add_conversation(&mut app, "ws1", "first");
    let second = rig.add_conversation(&mut app, "ws2", "second");
    rig.click(&mut app, ("conversation-main", first.as_str()));
    assert_eq!(app.active_conversation_id().as_deref(), Some(first.as_str()));
    assert_eq!(app.active_workspace_id().as_deref(), Some("ws1"));
    rig.click(&mut app, ("conversation-main", second.as_str()));
    assert_eq!(app.active_conversation_id().as_deref(), Some(second.as_str()));
    assert_eq!(app.active_workspace_id().as_deref(), Some("ws2"));
}

#[test]
fn a_project_folds_at_once_and_new_task_opens_its_draft() {
    let (mut rig, mut app) = Rig::new("fold");
    let id = rig.add_conversation(&mut app, "ws1", "first");
    assert!(rig.exists(&mut app, ("conversation-main", id.as_str())));
    rig.click(&mut app, ("workspace-toggle", "ws1"));
    rig.frames(&mut app, 6);
    assert!(!rig.exists(&mut app, ("conversation-main", id.as_str())));
    rig.click(&mut app, ("workspace-toggle", "ws1"));
    assert!(rig.exists(&mut app, ("conversation-main", id.as_str())));
    // The row's own new-task button is only painted while the row is hovered, but it is there to press.
    rig.click(&mut app, ("workspace-new-task", "ws2"));
    assert!(app.draft_is_active());
    assert_eq!(app.active_workspace_id().as_deref(), Some("ws2"));
}

#[test]
fn a_projects_menu_picks_what_its_new_tasks_open_with_apart_from_its_preset() {
    let (mut rig, mut app) = Rig::new("default-template");
    for (id, name) in [("t1", "Review"), ("t2", "Report"), ("of_a_preset", "")] {
        let mut request = json!({ "templateId": id, "contexts": [{ "kind": "user", "id": "u", "createdAt": "2026-01-01T00:00:00.000Z", "content": id }] });
        if !name.is_empty() {
            request["name"] = json!(name);
        }
        app.host.invoke_blocking("update_conversation_template", request).unwrap();
    }
    app.refresh_conversation_templates();
    rig.until(&mut app, "the templates", |app| app.conversation_templates().len() == 3);
    let menu = ("workspace-options", "ws1");
    let pick = |rig: &mut Rig, app: &mut App, id: &str| {
        rig.click(app, trigger_key(menu));
        rig.click(app, row_key(menu, "default-template"));
        rig.frames(app, 6);
        assert!(!rig.exists(app, row_key(menu, "template:of_a_preset")), "it belongs to its preset");
        rig.click(app, row_key(menu, id));
        rig.frames(app, 6);
    };
    let opens_with = |app: &mut App| app.active_conversation_view().unwrap().template_id;
    app.open_draft_conversation(Some("ws1"));
    let preset = workspace_of(&app, "ws1").default_conversation_preset_id.clone();
    pick(&mut rig, &mut app, "template:t2");
    rig.until(&mut app, "its messages", |app| opens_with(app) == "t2");
    pick(&mut rig, &mut app, "template-none");
    assert_eq!(opens_with(&mut app), "");
    assert_eq!(workspace_of(&app, "ws1").default_conversation_template_id.as_deref(), Some(""));
    pick(&mut rig, &mut app, "template-last-used");
    assert_eq!(workspace_of(&app, "ws1").default_conversation_template_id, None);
    assert_eq!(workspace_of(&app, "ws1").default_conversation_preset_id, preset);
    assert_eq!(workspace_of(&app, "ws2").default_conversation_template_id, None);
}

/// Through the row's menu, as a pointer would.
fn choose(rig: &mut Rig, app: &mut App, id: &str, what: &str) {
    let menu = ("conversation-options", id);
    rig.click(app, trigger_key(menu));
    rig.click(app, row_key(menu, what));
    rig.frames(app, 3);
}

fn rename(rig: &mut Rig, app: &mut App, id: &str) {
    choose(rig, app, id, "rename");
}

/// How much is drawn inside this.
fn drawn_in(rig: &Rig, r: Rect) -> usize {
    rig.glyphs().iter().filter(|(x, y)| r.contains(*x, *y)).count()
}

#[test]
fn a_conversations_menu_is_the_same_from_its_dots_and_from_a_right_click() {
    let (mut rig, mut app) = Rig::new("conversation-menu");
    let id = rig.add_conversation(&mut app, "ws1", "first");
    let above = rig.add_conversation(&mut app, "ws1", "second");
    let menu = ("conversation-options", id.as_str());
    let there = |rig: &mut Rig, app: &mut App, id: &str| -> Vec<Rect> { ["open-beside", "pin", "rename"].iter().map(|row| rig.rect(app, row_key(("conversation-options", id), row))).collect() };
    rig.click(&mut app, trigger_key(menu));
    rig.frames(&mut app, 12);
    let from_dots = there(&mut rig, &mut app, &id);
    assert!(from_dots.windows(2).all(|pair| pair[0].bottom() <= pair[1].y + 0.5), "in this order: {from_dots:?}");
    rig.plain(&mut app, Key::Escape);
    rig.frames(&mut app, 12);
    assert!(!rig.exists(&mut app, row_key(menu, "pin")));

    let active = app.active_conversation_id();
    // (the second while the menu of the first is still open, which gives way to it)
    for id in [&id, &above] {
        let row = rig.rect(&mut app, ("conversation-main", id.as_str()));
        let at = (row.x + 40.0, row.y + 10.0);
        rig.right_click_at(&mut app, at.0, at.1);
        rig.frames(&mut app, 12);
        let first = there(&mut rig, &mut app, id)[0];
        assert!((first.x - at.0).abs() < 12.0 && first.y >= at.1 && first.y - at.1 < 14.0, "at the pointer: {first:?} for {at:?}");
    }
    assert!(!rig.exists(&mut app, row_key(menu, "pin")));
    assert_eq!(app.active_conversation_id(), active, "which opens nothing");
}

#[test]
fn a_projects_dots_come_up_wherever_the_pointer_is_on_its_heading_and_a_right_click_opens_them() {
    let (mut rig, mut app) = Rig::new("project-menu");
    let menu = ("workspace-options", "ws1");
    let (heading, dots) = (rig.rect(&mut app, hash_key(("workspace-heading", "ws1"))), rig.rect(&mut app, trigger_key(menu)));
    rig.input.pointer = None;
    rig.frames(&mut app, 3);
    assert_eq!(drawn_in(&rig, dots), 0, "at rest");
    for x in [heading.x + 10.0, heading.x + heading.w / 2.0, heading.right() - 6.0] {
        rig.point(&mut app, x, heading.y + heading.h / 2.0);
        rig.frames(&mut app, 2);
        assert!(drawn_in(&rig, dots) > 0, "the pointer at {x} of {heading:?}");
    }
    rig.right_click_at(&mut app, heading.x + 40.0, heading.y + 10.0);
    rig.frames(&mut app, 12);
    let first = rig.rect(&mut app, row_key(menu, "edit-project"));
    assert!((first.x - heading.x - 40.0).abs() < 12.0, "at the pointer: {first:?}");
    // The dots stay while their menu is open, wherever the pointer went.
    rig.point(&mut app, 900.0, 500.0);
    assert!(drawn_in(&rig, dots) > 0);
}

#[test]
fn pinned_conversations_have_a_group_of_their_own_in_the_order_they_are_put_in() {
    let (mut rig, mut app) = Rig::new("pins");
    let first = rig.add_conversation(&mut app, "ws1", "first");
    let second = rig.add_conversation(&mut app, "ws1", "second");
    let other = rig.add_conversation(&mut app, "ws2", "other");
    let group = |id: &str| hash_key(("workspace-group", id));
    assert!(!rig.exists(&mut app, group("pinned")), "there with the first one");
    let alone = rig.rect(&mut app, group("ws2"));
    choose(&mut rig, &mut app, &other, "pin");
    choose(&mut rig, &mut app, &second, "pin");
    assert_eq!(app.pinned_conversations(), [other.clone(), second.clone()]);
    let row = |id: &str| hash_key(("conversation-row", id));
    let (pins, one, two) = (rig.rect(&mut app, group("pinned")), rig.rect(&mut app, group("ws1")), rig.rect(&mut app, group("ws2")));
    assert!(pins.bottom() <= one.y && one.bottom() <= two.y, "over the projects");
    let inside = |rig: &mut Rig, app: &mut App, id: &str, of: Rect| { let r = rig.rect(app, row(id)); r.y >= of.y && r.bottom() <= of.bottom() };
    assert!(inside(&mut rig, &mut app, &other, pins) && inside(&mut rig, &mut app, &second, pins) && inside(&mut rig, &mut app, &first, one));
    // Nothing is made in it and it has no settings; and a project whose conversations are all up there is not one with none.
    assert!(!rig.exists(&mut app, ("workspace-new-task", "pinned")) && !rig.exists(&mut app, trigger_key(("workspace-options", "pinned"))));
    assert!(two.h < alone.h - 20.0, "only its heading: {two:?}, was {alone:?}");

    // They open from there, and are dragged among themselves only.
    rig.click(&mut app, ("conversation-main", other.as_str()));
    assert_eq!((app.active_conversation_id(), app.active_workspace_id()), (Some(other.clone()), Some("ws2".to_owned())));
    let (top, last) = (rig.rect(&mut app, row(&other)), rig.rect(&mut app, row(&first)));
    rig.drag(&mut app, (top.x + 40.0, top.y + 10.0), (last.x + 40.0, last.bottom() + 40.0));
    assert_eq!(app.pinned_conversations(), [second.clone(), other.clone()]);
    assert_eq!(conversation_order(&app, "ws1"), ["second", "first"], "the projects keep their own order");

    // Folded like a project; there again after the app was closed; and gone from it when unpinned or deleted.
    std::thread::sleep(std::time::Duration::from_millis(400));
    rig.click(&mut app, ("workspace-toggle", "pinned"));
    assert!(!rig.exists(&mut app, row(&second)));
    rig.click(&mut app, ("workspace-toggle", "pinned"));
    let mut app = rig.restart(app);
    rig.frames(&mut app, 4);
    assert_eq!(app.pinned_conversations(), [second.clone(), other.clone()]);
    choose(&mut rig, &mut app, &second, "pin");
    let one = rig.rect(&mut app, group("ws1"));
    rig.until(&mut app, "it to be back in its project", |_| rect_of(row(&second)).is_some_and(|r| r.y >= one.y && r.bottom() <= one.bottom()));
    app.delete_conversation("ws2", &other);
    let gone = other.clone();
    rig.until(&mut app, "the conversation to leave", move |app| app.conversation(&gone).is_none());
    assert!(app.pinned_conversations().is_empty() && !rig.exists(&mut app, group("pinned")));
}

#[test]
fn a_conversation_is_renamed_in_place_and_escape_drops_the_edit() {
    let (mut rig, mut app) = Rig::new("rename");
    let id = rig.add_conversation(&mut app, "ws1", "old name");
    rename(&mut rig, &mut app, &id);
    assert!(rig.exists(&mut app, hash_key(("field", ("conversation-rename", id.as_str())))));
    rig.key(&mut app, KeyPress { key: Key::Char('a'), shift: false, cmd: true, alt: false, ctrl: false });
    rig.type_text(&mut app, "new name");
    rig.plain(&mut app, Key::Enter);
    assert_eq!(conversation_order(&app, "ws1"), ["new name"]);
    rig.frames(&mut app, 6);
    assert!(!rig.exists(&mut app, hash_key(("field", ("conversation-rename", id.as_str())))));

    rename(&mut rig, &mut app, &id);
    rig.frames(&mut app, 2);
    rig.type_text(&mut app, "thrown away");
    rig.plain(&mut app, Key::Escape);
    assert_eq!(conversation_order(&app, "ws1"), ["new name"]);
}

#[test]
fn delete_arms_then_confirms_and_a_press_elsewhere_disarms_it() {
    let (mut rig, mut app) = Rig::new("delete");
    let id = rig.add_conversation(&mut app, "ws1", "doomed");
    let key = hash_key(("confirm-delete-button", hash_key(("conversation-delete", id.as_str()))));
    rig.click(&mut app, key);
    let armed_w = rig.rect(&mut app, key).w;
    assert!(armed_w > 22.0, "armed, it gives up the fixed width for the word: {armed_w}");
    // A press on nothing in particular disarms it.
    rig.click_at(&mut app, 700.0, 500.0);
    rig.frames(&mut app, 2);
    assert_eq!(rig.rect(&mut app, key).w, 22.0);
    assert!(app.conversation(&id).is_some());
    // Armed and pressed again, it goes, through the host.
    rig.click(&mut app, key);
    rig.click(&mut app, key);
    rig.until(&mut app, "the conversation to leave", |app| app.conversation(&id).is_none());
}

#[test]
fn dragging_a_row_reorders_conversations_and_a_project_reorders_projects() {
    let (mut rig, mut app) = Rig::new("reorder");
    let first = rig.add_conversation(&mut app, "ws1", "first");
    let second = rig.add_conversation(&mut app, "ws1", "second");
    rig.frames(&mut app, 3);
    // New conversations open the list.
    assert_eq!(conversation_order(&app, "ws1"), ["second", "first"]);
    let (top, bottom) = (rig.rect(&mut app, ("conversation-main", second.as_str())), rig.rect(&mut app, ("conversation-main", first.as_str())));
    rig.drag(&mut app, (top.x + 40.0, top.y + top.h / 2.0), (bottom.x + 40.0, bottom.bottom() - 2.0));
    assert_eq!(conversation_order(&app, "ws1"), ["first", "second"]);
    // The click that ended the drag opened nothing.
    assert_ne!(app.active_conversation_id().as_deref(), Some(second.as_str()), "selection is what it was");

    // The temporary project stays pinned: a project dropped below it lands just above it.
    let order = |app: &App| app.doc.workspaces.iter().map(|workspace| workspace.id.clone()).collect::<Vec<_>>();
    assert_eq!(&order(&app)[..2], ["ws1", "ws2"]);
    let (a, b) = (rig.rect(&mut app, ("workspace-toggle", "ws1")), rig.rect(&mut app, ("workspace-toggle", "ws2")));
    rig.drag(&mut app, (a.x + 40.0, a.y + a.h / 2.0), (b.x + 40.0, b.bottom() - 2.0));
    assert_eq!(&order(&app)[..2], ["ws2", "ws1"]);
}

#[test]
fn a_row_held_follows_the_pointer_and_does_not_leave_its_project() {
    let (mut rig, mut app) = Rig::new("reorder-bounds");
    let first = rig.add_conversation(&mut app, "ws1", "first");
    let second = rig.add_conversation(&mut app, "ws1", "second");
    let other = rig.add_conversation(&mut app, "ws2", "other");
    rig.frames(&mut app, 3);
    let row = |id: &str| hash_key(("conversation-row", id));
    let (top, bottom) = (rig.rect(&mut app, row(&second)), rig.rect(&mut app, row(&first)));
    let from = (top.x + 40.0, top.y + top.h / 2.0);
    // Halfway: under the pointer, up and down only.
    rig.press_and_move(&mut app, from, (from.0 + 90.0, from.1 + 9.0));
    let held = rig.rect(&mut app, row(&second));
    assert!((held.y - top.y - 9.0).abs() < 0.5 && held.x == top.x, "{held:?} from {top:?}");
    // Over another project's row: at the end of its own, whose other row made room.
    let far = rig.rect(&mut app, row(&other));
    rig.point(&mut app, far.x + 40.0, far.bottom() + 60.0);
    rig.frames(&mut app, 2);
    assert!((rig.rect(&mut app, row(&second)).y - bottom.y).abs() < 0.5);
    rig.release(&mut app);
    assert_eq!((conversation_order(&app, "ws1"), conversation_order(&app, "ws2")), (vec!["first".to_owned(), "second".to_owned()], vec!["other".to_owned()]));
    rig.until(&mut app, "everything to be in its place", |_| rect_of(row(&first)).is_some_and(|r| (r.y - top.y).abs() < 0.5) && rect_of(row(&second)).is_some_and(|r| (r.y - bottom.y).abs() < 0.5));
}

#[test]
fn the_handle_resizes_clamps_restores_and_double_clicks_home() {
    let (mut rig, mut app) = Rig::new("resize");
    let handle = "sidebar-resize-handle";
    let r = rig.rect(&mut app, handle);
    let at = (r.x + 4.0, 300.0);
    rig.drag(&mut app, at, (at.0 + 40.0, 300.0));
    assert_eq!(app.sidebar_width(), 304.0);
    let r = rig.rect(&mut app, handle);
    let at = (r.x + 4.0, 300.0);
    rig.drag(&mut app, at, (at.0 + 1000.0, 300.0));
    assert_eq!(app.sidebar_width(), 420.0);
    // Escape in the middle of a drag puts it back.
    let r = rig.rect(&mut app, handle);
    let at = (r.x + 4.0, 300.0);
    rig.press_and_move(&mut app, at, (at.0 - 100.0, 300.0));
    assert_eq!(app.sidebar_width(), 320.0);
    rig.plain(&mut app, Key::Escape);
    assert_eq!(app.sidebar_width(), 420.0);
    rig.release(&mut app);
    rig.double_click(&mut app, handle);
    assert_eq!(app.sidebar_width(), 264.0);
    assert_eq!(clamp_sidebar_width(100.0), 220.0);
}

#[test]
fn a_conversation_at_rest_has_no_light() {
    let (mut rig, mut app) = Rig::new("status");
    let id = rig.add_conversation(&mut app, "ws1", "first");
    assert_eq!(app.sidebar_conversation_status(&id), ConversationStatus::Idle);
}

#[test]
fn escape_ends_a_drag_where_it_began_and_the_release_opens_nothing() {
    let (mut rig, mut app) = Rig::new("drag-escape");
    let first = rig.add_conversation(&mut app, "ws1", "first");
    let second = rig.add_conversation(&mut app, "ws1", "second");
    rig.frames(&mut app, 3);
    let active = app.active_conversation_id();
    let (top, bottom) = (rig.rect(&mut app, ("conversation-main", second.as_str())), rig.rect(&mut app, ("conversation-main", first.as_str())));
    rig.press_and_move(&mut app, (top.x + 40.0, top.y + top.h / 2.0), (bottom.x + 40.0, bottom.bottom() - 2.0));
    assert!(sort_drag_active(), "the drag is on");
    rig.plain(&mut app, Key::Escape);
    assert!(!sort_drag_active(), "Escape ended it");
    // Back over the row it started on, which is a click if nothing stops it.
    rig.point(&mut app, top.x + 40.0, top.y + top.h / 2.0);
    rig.release(&mut app);
    assert_eq!(conversation_order(&app, "ws1"), ["second", "first"]);
    assert_eq!(app.active_conversation_id(), active, "the release opened nothing");
}

#[test]
fn a_drag_let_go_over_something_else_does_not_eat_the_next_click() {
    let (mut rig, mut app) = Rig::new("drag-click");
    let first = rig.add_conversation(&mut app, "ws1", "first");
    let second = rig.add_conversation(&mut app, "ws1", "second");
    rig.frames(&mut app, 3);
    let (top, bottom) = (rig.rect(&mut app, ("conversation-main", second.as_str())), rig.rect(&mut app, ("conversation-main", first.as_str())));
    rig.drag(&mut app, (top.x + 40.0, top.y + top.h / 2.0), (bottom.x + 40.0, bottom.bottom() - 2.0));
    assert_eq!(conversation_order(&app, "ws1"), ["first", "second"]);
    // The temporary project's row takes no drags, so nothing resets the watch but the time it runs for.
    std::thread::sleep(std::time::Duration::from_millis(400));
    let temporary = agent_client::workspaces::TEMPORARY_WORKSPACE_ID;
    let unfolded = rig.rect(&mut app, hash_key(("workspace-group", temporary))).h;
    rig.click(&mut app, ("workspace-toggle", temporary));
    rig.frames(&mut app, 3);
    let folded = rig.rect(&mut app, hash_key(("workspace-group", temporary))).h;
    assert!(folded < unfolded, "the click folded the project: {folded} of {unfolded}");
}

#[test]
fn what_a_project_folded_outlasts_the_sidebar_closing() {
    let (mut rig, mut app) = Rig::new("fold-close");
    let id = rig.add_conversation(&mut app, "ws1", "first");
    rig.click(&mut app, ("workspace-toggle", "ws1"));
    rig.frames(&mut app, 3);
    assert!(!rig.exists(&mut app, ("conversation-main", id.as_str())));
    rig.click(&mut app, "list-toggle");
    rig.frames(&mut app, 8);
    rig.click(&mut app, "list-toggle");
    rig.frames(&mut app, 3);
    assert!(rig.exists(&mut app, ("workspace-toggle", "ws1")));
    assert!(!rig.exists(&mut app, ("conversation-main", id.as_str())), "still folded");
}

#[test]
fn a_title_cut_short_comes_up_whole_on_hover_and_a_short_one_does_not() {
    let long = "a-conversation-title-long-enough-that-no-sidebar-could-ever-hold-all-of-it-on-one-line";
    let (mut rig, mut app) = Rig::new("hover-title");
    let cut = rig.add_conversation(&mut app, "ws1", long);
    let short = rig.add_conversation(&mut app, "ws1", "ok");
    assert_eq!(rig.rest_on(&mut app, ("conversation-main", short.as_str())), 0);
    assert_eq!(rig.rest_on(&mut app, ("conversation-main", cut.as_str())), long.chars().count());
}

#[test]
fn a_row_button_says_nothing_of_itself_on_hover() {
    let (mut rig, mut app) = Rig::new("hover-reason");
    let id = rig.add_conversation(&mut app, "ws1", "first");
    rig.click(&mut app, ("conversation-main", id.as_str()));
    assert_eq!(rig.rest_on(&mut app, ("workspace-new-task", "ws1")), 0, "a name is not a reason");
}
