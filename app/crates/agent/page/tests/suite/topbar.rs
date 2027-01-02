//! The top row: the title, the side panel's `+`, and the shortcuts. Then what is drawn over what, in every scene.

use agent_client::prelude::*;
use agent_client::side_panes::{pane_is_open, pane_is_visible, side_pane_layout_for};
use agent_page::state::shell;

use crate::rig::*;

fn pane_open(app: &mut App, pane: &str) -> bool {
    let id = app.active_conversation_id();
    pane_is_open(side_pane_layout_for(app.side_panes(), id.as_deref()), pane)
}

fn pane_visible(app: &mut App, pane: &str) -> bool {
    let id = app.active_conversation_id();
    pane_is_visible(side_pane_layout_for(app.side_panes(), id.as_deref()), pane)
}

#[test]
fn the_title_renames_in_place_commits_on_enter_and_keeps_on_escape() {
    let (mut rig, mut app) = Rig::new("title");
    let id = rig.add_conversation(&mut app, "ws1", "old");
    rig.click(&mut app, ("conversation-main", id.as_str()));
    rig.click(&mut app, "conversation-title-name");
    assert!(shell(&mut app).title_draft.is_some());
    rig.frames(&mut app, 2);
    rig.cmd(&mut app, 'a');
    rig.type_text(&mut app, "new");
    rig.plain(&mut app, Key::Enter);
    assert_eq!(app.conversation(&id).unwrap().title, "new");
    assert!(shell(&mut app).title_draft.is_none());

    rig.click(&mut app, "conversation-title-name");
    rig.frames(&mut app, 2);
    rig.type_text(&mut app, "dropped");
    rig.plain(&mut app, Key::Escape);
    assert_eq!(app.conversation(&id).unwrap().title, "new");
}

#[test]
fn a_draft_has_no_title_to_rename() {
    let (mut rig, mut app) = Rig::new("draft-title");
    app.open_draft_conversation(Some("ws1"));
    rig.frames(&mut app, 2);
    rig.click(&mut app, "conversation-title-name");
    assert!(shell(&mut app).title_draft.is_none());
}

/// Opens a toolbar menu and presses one of its rows, as a pointer would.
fn pick(rig: &mut Rig, app: &mut App, menu: &str, section: &str, row: &str) {
    let _ = section;
    rig.click(app, agent_page::menu::trigger_key(menu));
    rig.click(app, agent_page::menu::row_key(menu, row));
}

#[test]
fn the_plus_opens_another_tab_every_time() {
    let (mut rig, mut app) = Rig::new("add-tab");
    let id = rig.add_conversation(&mut app, "ws1", "first");
    rig.click(&mut app, ("conversation-main", id.as_str()));
    rig.click(&mut app, "side-panel-toggle");
    rig.click(&mut app, agent_page::launcher::row_key("files"));
    assert!(pane_visible(&mut app, "files"));
    assert!(rig.exists(&mut app, ("side-panel-page", "files")));
    // The machine has more than one shell, or one: a row for each, or the terminal's own row that starts it.
    rig.click(&mut app, agent_page::menu::trigger_key("side-panel-add"));
    rig.click(&mut app, agent_page::menu::row_key("side-panel-add", "terminal"));
    rig.frames(&mut app, 2);
    let shells = app.terminal_shells_on(None);
    if shells.len() > 1 {
        rig.click(&mut app, agent_page::menu::row_key("side-panel-add", &agent_pane_terminal::api::terminal_shell_wire_name(shells[0])));
        rig.frames(&mut app, 2);
    }
    assert!(pane_visible(&mut app, "terminal"));
    assert!(rig.exists(&mut app, ("side-panel-page", "terminal")));
    pick(&mut rig, &mut app, "side-panel-add", "views", "files");
    assert!(pane_visible(&mut app, "files"));
    let id = app.active_conversation_id();
    let layout = side_pane_layout_for(app.side_panes(), id.as_deref()).clone();
    assert_eq!(layout.panes, ["files", "terminal"]);
    let kinds: Vec<&str> = layout.strip.iter().filter_map(|tab| tab.split(':').next()).collect();
    assert_eq!(kinds, ["files", "terminal", "files"], "a second page of files is a tab of its own");
}

#[test]
fn there_is_no_review_row_outside_a_repository() {
    let (mut rig, mut app) = Rig::new("review");
    let id = rig.add_conversation(&mut app, "ws1", "first");
    rig.click(&mut app, ("conversation-main", id.as_str()));
    agent_page::actions::open_pane(&mut app, "tasks");
    rig.click(&mut app, agent_page::menu::trigger_key("side-panel-add"));
    assert!(rig.exists(&mut app, agent_page::menu::row_key("side-panel-add", "files")));
    assert!(!rig.exists(&mut app, agent_page::menu::row_key("side-panel-add", "review")));
}

#[test]
fn a_real_repository_gets_a_review_tab() {
    let (mut rig, mut app) = Rig::new("repo");
    let run = |args: &[&str]| std::process::Command::new("git").args(args).current_dir(&rig.project).output().unwrap();
    run(&["init", "-q"]);
    std::fs::write(rig.project.join("a.txt"), "hello\n").unwrap();
    let id = rig.add_conversation(&mut app, "ws1", "first");
    rig.click(&mut app, ("conversation-main", id.as_str()));
    rig.until(&mut app, "Git to answer", |app| !agent_page::effects::review_pages(app).is_empty());
    rig.click(&mut app, "side-panel-toggle");
    rig.click(&mut app, agent_page::launcher::row_key("review"));
    assert!(pane_visible(&mut app, "review"));
    assert!(rig.exists(&mut app, ("side-panel-page", "review")));
    let id = app.active_conversation_id();
    assert_eq!(side_pane_layout_for(app.side_panes(), id.as_deref()).strip, ["review:1"]);
}

#[test]
fn global_shortcuts_reach_their_commands() {
    let (mut rig, mut app) = Rig::new("shortcuts");
    let first = rig.add_conversation(&mut app, "ws1", "first");
    let second = rig.add_conversation(&mut app, "ws1", "second");
    rig.click(&mut app, ("conversation-main", first.as_str()));
    // Control+Tab, on every platform, as switching tabs is.
    rig.key(&mut app, KeyPress { key: Key::Tab, shift: false, cmd: false, alt: false, ctrl: true });
    assert_ne!(app.active_conversation_id().as_deref(), Some(first.as_str()));
    let _ = second;
    rig.cmd(&mut app, 'n');
    assert!(app.draft_is_active());
    rig.key(&mut app, KeyPress { key: Key::Char(','), shift: true, cmd: true, alt: false, ctrl: false });
    assert!(pane_visible(&mut app, "settings"));
}

#[test]
fn a_fork_card_floats_where_a_native_page_makes_room_for_it() {
    use agent_client::runs::PendingForkRequest;
    use agent_pane_tasks::fork_tray::ForkStore;
    let (mut rig, mut app) = Rig::new("fork-tray");
    let request = PendingForkRequest { fork_id: "f1".into(), workspace_id: "ws1".into(), source_conversation_id: "c1".into(), source_title: "Source".into(), prompt: "Try the other way".into(), requested_at: "2026-11-01T00:00:00.000Z".into() };
    app.local::<ForkStore>().requests.push(request);
    rig.frames(&mut app, 3);
    let tray = rig.rect(&mut app, "fork-request-tray");
    let (window_w, _) = window_size();
    assert!((tray.right() - (window_w - 12.0)).abs() < 1.0, "against the window's right edge: {tray:?}");
    assert!((tray.y - (agent_page::page::HEAD + 12.0)).abs() < 1.0, "under the top bar: {tray:?}");
    assert!(overlay_rects().iter().any(|rect| *rect == tray), "and among what a native page cuts itself by");
}

#[test]
fn the_title_field_grows_with_what_it_holds_up_to_a_limit() {
    let (mut rig, mut app) = Rig::new("title-width");
    let id = rig.add_conversation(&mut app, "ws1", "first");
    rig.click(&mut app, ("conversation-main", id.as_str()));
    rig.click(&mut app, "conversation-title-name");
    assert!(rig.exists(&mut app, "conversation-title-field"));
    let short = rig.rect(&mut app, "conversation-title-field").w;
    shell(&mut app).title_draft.as_mut().expect("the rename").value = "a title of a good many words that goes on".to_owned();
    let longer = rig.rect(&mut app, "conversation-title-field").w;
    assert!(longer > short + 50.0, "{short} {longer}");
    shell(&mut app).title_draft.as_mut().expect("the rename").value = "w".repeat(400);
    assert_eq!(rig.rect(&mut app, "conversation-title-field").w, 420.0);
}

#[test]
fn a_bare_shortcut_yields_to_a_field_and_not_to_a_focused_row() {
    let (mut rig, mut app) = Rig::new("shortcut-focus");
    let id = rig.add_conversation(&mut app, "ws1", "first");
    app.update_global_settings(|doc| {
        doc.global_settings.shortcuts.insert("conversation.create".to_owned(), agent_client::model::ShortcutPreference { binding: vec!["Shift".to_owned(), "KeyN".to_owned()], enabled: true });
    });
    let shift_n = KeyPress { key: Key::Char('n'), shift: true, cmd: false, alt: false, ctrl: false };
    rig.click(&mut app, ("conversation-main", id.as_str()));
    assert_ne!(rig.focused(), 0, "the row took the keyboard");
    rig.key(&mut app, shift_n);
    assert!(app.draft_is_active(), "a row is not typed into");
    // The draft's composer is.
    rig.click(&mut app, ("conversation-main", id.as_str()));
    rig.frames(&mut app, 2);
    agent_ui_composer::focus_composer();
    rig.frames(&mut app, 2);
    rig.key(&mut app, shift_n);
    assert!(!app.draft_is_active(), "Shift+N is a capital in a text box");
}

#[test]
fn a_plan_card_takes_the_reader_to_the_plan_once() {
    let (mut rig, mut app) = Rig::new("plan-card");
    let id = rig.add_conversation(&mut app, "ws1", "first");
    rig.click(&mut app, ("conversation-main", id.as_str()));
    rig.frames(&mut app, 3);
    let plan: agent_client::model::ConversationPlan = serde_json::from_value(serde_json::json!({ "conversationId": id, "markdown": "# Plan", "status": "draft", "createdAt": "2026-01-01T00:00:00Z", "updatedAt": "2026-01-01T00:00:00Z" })).unwrap();
    app.runs().plans.insert(id.clone(), Some(plan));
    let card: agent_client::runs::PendingToolPrompt = serde_json::from_value(serde_json::json!({ "promptId": "plan-1", "toolName": "exit_plan_mode", "kind": "plan_exit", "label": "Plan", "summary": "", "riskLevel": "low", "reason": "", "allowAlwaysOffered": false })).unwrap();
    app.runs().tool_prompts.insert(id.clone(), vec![card]);
    rig.frames(&mut app, 3);
    assert!(pane_open(&mut app, "plan"), "the answer is read beside the plan");
    assert_eq!(agent_page::effects::approval_dock_owner(&mut app, &id), agent_page::effects::DockOwner::Plan);
    agent_page::actions::close_pane(&mut app, "plan");
    rig.frames(&mut app, 3);
    assert!(!pane_open(&mut app, "plan"), "once: closing it is the reader's to do");
}

#[test]
fn a_narrow_window_floats_the_sidebar_over_the_main_column() {
    let (mut rig, mut app) = Rig::new("narrow");
    let id = rig.add_conversation(&mut app, "ws1", "first");
    rig.click(&mut app, ("conversation-main", id.as_str()));
    rig.frames(&mut app, 3);
    let wide = rig.rect(&mut app, "main-column");
    let sidebar = rig.rect(&mut app, "sidebar");
    assert_eq!(wide.x, sidebar.right(), "flat against it");

    rig.win = (800.0, 700.0);
    rig.frames(&mut app, 3);
    assert!(!rig.exists(&mut app, "sidebar"), "away until it is asked for");
    rig.click(&mut app, "list-toggle");
    rig.frames(&mut app, 3);
    let chat = rig.rect(&mut app, "main-column");
    let sidebar = rig.rect(&mut app, "sidebar");
    assert_eq!((chat.x, chat.right()), (0.0, 800.0), "the column runs to the window's left edge under it");
    assert_eq!(sidebar.x, 0.0);
    assert!(sidebar.w > 200.0, "still there, over them: {sidebar:?}");

    // A press on the sidebar is the sidebar's, whatever lies under it.
    rig.click(&mut app, "new-task");
    assert!(app.draft_is_active());

    // Another conversation puts it away, and it takes nothing: the top bar has the list's buttons.
    rig.frames(&mut app, 3);
    assert!(!rig.exists(&mut app, "sidebar"));
    let chat = rig.rect(&mut app, "main-column");
    assert_eq!((chat.x, chat.right()), (0.0, 800.0));
}

/// Whatever is drawn over the page must stand on something solid of its own, or the page shows through it. Answers what does not: a
/// translucent box, or a word or picture with nothing solid under it, in any layer above the page.
fn blends_over_the_page(rig: &Rig) -> Vec<String> {
    // Corners aside, which an opaque box antialiases over the page as any shape does.
    fn inside(inner: [f32; 4], outer: [f32; 4]) -> bool {
        inner[0] >= outer[0] - 1.0 && inner[1] >= outer[1] - 1.0 && inner[0] + inner[2] <= outer[0] + outer[2] + 1.0 && inner[1] + inner[3] <= outer[1] + outer[3] + 1.0
    }
    fn seen(r: [f32; 4], clip: [f32; 4]) -> Option<[f32; 4]> {
        let (x0, y0, x1, y1) = (r[0].max(clip[0]), r[1].max(clip[1]), (r[0] + r[2]).min(clip[2]), (r[1] + r[3]).min(clip[3]));
        (x1 > x0 && y1 > y0).then_some([x0, y0, x1 - x0, y1 - y0])
    }
    let mut solid: Vec<[f32; 4]> = Vec::new();
    let mut found = Vec::new();
    for layer in rig.scene.layers.over_the_page() {
        for inst in &layer.rects {
            let Some(r) = seen(inst.rect, inst.clip) else { continue };
            let opaque = inst.fill.a == 255 && inst.fill2.a == 255;
            if !solid.iter().any(|under| inside(r, *under)) && !opaque {
                found.push(format!("box {:?} fill {:?} kind {}", inst.rect, inst.fill, inst.params[2]));
            }
            if opaque {
                solid.push(r);
            }
        }
        for draw in &layer.images {
            let Some(r) = seen(draw.inst.rect, draw.inst.clip) else { continue };
            if !solid.iter().any(|under| inside(r, *under)) {
                found.push(format!("picture {:?}", draw.inst.rect));
            }
        }
        for glyph in &layer.glyphs {
            let (x, y) = (glyph.pos[0], glyph.pos[1]);
            let clip = glyph.clip.map(f32::from);
            let Some(r) = seen([x, y, f32::from(glyph.size[0]), f32::from(glyph.size[1])], clip) else { continue };
            if !solid.iter().any(|under| inside(r, *under)) {
                found.push(format!("glyph at {x},{y}"));
            }
        }
    }
    found
}

#[test]
fn nothing_drawn_over_the_page_lets_the_page_through() {
    use agent_client::model::ThemePreference;
    use agent_page::scenes::{apply, SCENES};
    for scene in SCENES.iter().filter(|scene| **scene != "page") {
        for scheme in [ThemePreference::Day, ThemePreference::Night] {
            let (mut rig, mut app) = Rig::new("opaque-overlays");
            app.doc.global_settings.theme = scheme;
            assert!(apply(&mut app, scene), "{scene}");
            rig.frames(&mut app, 20);
            let found = blends_over_the_page(&rig);
            assert!(found.is_empty(), "{scene}: {} things blend over the page, as {:?}", found.len(), &found[..found.len().min(6)]);
        }
    }
}

/// One thing a pixel is drawn with, and whether it certainly replaces all that is under it there. The shader's own distance, worked out
/// here apart from what the culling assumes.
#[derive(Clone, Debug, PartialEq)]
struct DrawnAt {
    what: String,
    covers: bool,
}

fn round_box_distance(px: f32, py: f32, r: [f32; 4], radii: [f32; 4]) -> f32 {
    let (hw, hh) = (r[2] * 0.5, r[3] * 0.5);
    let (x, y) = (px - r[0] - hw, py - r[1] - hh);
    let radius = if x > 0.0 && y < 0.0 {
        radii[1]
    } else if x > 0.0 && y > 0.0 {
        radii[2]
    } else if x < 0.0 && y > 0.0 {
        radii[3]
    } else {
        radii[0]
    };
    let (qx, qy) = (x.abs() - hw + radius, y.abs() - hh + radius);
    qx.max(qy).min(0.0) + (qx.max(0.0).powi(2) + qy.max(0.0).powi(2)).sqrt() - radius
}

/// All that a pixel is drawn with, in the order it is drawn.
fn drawn_at(rig: &Rig, x: f32, y: f32) -> Vec<DrawnAt> {
    use fluent::gpu::{KIND_ACRYLIC, KIND_RECT};
    let (px, py) = (x + 0.5, y + 0.5);
    let inside = |r: [f32; 4], grow: f32, clip: [f32; 4]| px >= r[0] - grow && py >= r[1] - grow && px < r[0] + r[2] + grow && py < r[1] + r[3] + grow && px >= clip[0] && py >= clip[1] && px < clip[2] && py < clip[3];
    let mut drawn = Vec::new();
    for layer in rig.scene.layers.iter() {
        for inst in layer.rects.iter().filter(|inst| inside(inst.rect, 1.0, inst.clip)) {
            let kind = inst.params[2];
            let solid = (kind == KIND_RECT || kind == KIND_ACRYLIC) && inst.fill.a == 255 && inst.fill2.a == 255;
            drawn.push(DrawnAt { what: format!("box {:?} {:?} {:?} {:?} {kind}", inst.rect, inst.fill, inst.fill2, inst.border), covers: solid && round_box_distance(px, py, inst.rect, inst.radii) <= -0.5 });
        }
        for draw in layer.images.iter().filter(|draw| inside(draw.inst.rect, 0.0, draw.inst.clip)) {
            drawn.push(DrawnAt { what: format!("picture {:?} {:?}", draw.image, draw.inst.rect), covers: false });
        }
        for glyph in &layer.glyphs {
            if inside([glyph.pos[0], glyph.pos[1], f32::from(glyph.size[0]), f32::from(glyph.size[1])], 0.0, glyph.clip.map(f32::from)) {
                drawn.push(DrawnAt { what: format!("glyph {:?} {:?} {:?}", glyph.pos, glyph.uv, glyph.color), covers: false });
            }
        }
    }
    drawn
}

/// A grid over the window, and every corner of every large solid box, which is where a mistake in the arithmetic would show.
fn points_to_look_at(rig: &Rig) -> Vec<(f32, f32)> {
    let mut points = Vec::new();
    let (mut y, height) = (0.0, rig.win.1);
    while y < height {
        let mut x = 0.0;
        while x < rig.win.0 {
            points.push((x, y));
            x += 37.0;
        }
        y += 37.0;
    }
    for inst in rig.scene.layers.iter().flat_map(|layer| &layer.rects).filter(|inst| inst.fill.a == 255 && inst.rect[2] >= 48.0 && inst.rect[3] >= 48.0) {
        let [x, y, w, h] = inst.rect;
        for step in 0..10 {
            let s = step as f32;
            for (cx, cy) in [(x + s, y + s), (x + w - 1.0 - s, y + s), (x + s, y + h - 1.0 - s), (x + w - 1.0 - s, y + h - 1.0 - s), (x - s, y + h * 0.5), (x + w + s, y + h * 0.5), (x + w * 0.5, y - s), (x + w * 0.5, y + h + s)] {
                points.push((cx, cy));
            }
        }
    }
    points
}

/// Every pixel looked at keeps what it was drawn with, in order, but for what lies under something solid that is still drawn there.
fn nothing_shown_was_culled(scene: &str, before: &[DrawnAt], after: &[DrawnAt], at: (f32, f32)) {
    let mut next = 0;
    for draw in before {
        if after.get(next) == Some(draw) {
            next += 1;
        } else {
            assert!(after[next..].iter().any(|over| over.covers), "{scene} at {at:?}: {} went with nothing over it. Left there: {after:?}", draw.what);
        }
    }
    assert_eq!(next, after.len(), "{scene} at {at:?}: something new or out of order. Before: {before:?} after: {after:?}");
}

/// The pixels the GPU is asked to shade, in windows.
fn shaded(rig: &Rig) -> f32 {
    let (win_x, win_y) = rig.win;
    let seen = |x0: f32, y0: f32, x1: f32, y1: f32, clip: [f32; 4]| (x1.min(clip[2]) - x0.max(clip[0])).max(0.0) * (y1.min(clip[3]) - y0.max(clip[1])).max(0.0);
    let mut total = if rig.scene.ground_covered { 0.0 } else { win_x * win_y };
    for layer in rig.scene.layers.iter() {
        total += layer.rects.iter().map(|inst| seen(inst.rect[0] - 1.0, inst.rect[1] - 1.0, inst.rect[0] + inst.rect[2] + 1.0, inst.rect[1] + inst.rect[3] + 1.0, inst.clip)).sum::<f32>();
        total += layer.images.iter().map(|draw| seen(draw.inst.rect[0], draw.inst.rect[1], draw.inst.rect[0] + draw.inst.rect[2], draw.inst.rect[1] + draw.inst.rect[3], draw.inst.clip)).sum::<f32>();
    }
    total / (win_x * win_y)
}

#[test]
fn culling_takes_only_what_is_certainly_covered_from_any_scene() {
    use agent_client::model::ThemePreference;
    use agent_page::scenes::{apply, SCENES};
    let mut report = Vec::new();
    for scene in SCENES.iter().filter(|scene| **scene != "page") {
        for scheme in [ThemePreference::Day, ThemePreference::Night] {
            let (mut rig, mut app) = Rig::new("culling");
            app.doc.global_settings.theme = scheme;
            assert!(apply(&mut app, scene), "{scene}");
            rig.frames(&mut app, 20);
            let points = points_to_look_at(&rig);
            let before: Vec<_> = points.iter().map(|&(x, y)| drawn_at(&rig, x, y)).collect();
            let shaded_before = shaded(&rig);
            let size = (rig.win.0 as u32, rig.win.1 as u32);
            rig.scene.cull_occluded(size);
            for (at, was) in points.iter().zip(&before) {
                nothing_shown_was_culled(scene, was, &drawn_at(&rig, at.0, at.1), *at);
            }
            let shaded_after = shaded(&rig);
            assert!(shaded_after <= shaded_before, "{scene}: {shaded_before} became {shaded_after}");
            assert!(rig.scene.ground_covered, "{scene}: the window's ground rect covers the ground");
            report.push(format!("{scene}: {shaded_before:.2} -> {shaded_after:.2}"));
        }
    }
    eprintln!("windows' worth of pixels shaded per frame:\n{}", report.join("\n"));
}
