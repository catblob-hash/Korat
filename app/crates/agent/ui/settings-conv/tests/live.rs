//! The surface through a real host: a real `.korat` folder shows up, toggling it changes `ConversationSettings`, and that survives a save and a restart.

mod support;

use agent_client::prelude::*;
use fluent::el::rect_of;
use agent_settings_conv::catalog::{catalog_row_key, row_menu_key};
use agent_ui_common::popover_menu::{row_key, trigger_key};
use agent_settings_conv::capability_editor::add_button_key;
use agent_settings_conv::logic::capability_workspace_key;
use agent_settings_conv::templates::{name_key, window_key};
use agent_settings_conv::{conversation_settings_pane, CatalogKind, Page};
use support::*;

fn settings_of(app: &mut App) -> model::ConversationSettings {
    app.active_conversation_view().expect("conversation").settings
}

fn view(app: &mut App) -> E {
    conversation_settings_pane(app).unwrap_or_else(|| div())
}

/// Opens a ⋯ menu and picks `action` in it.
fn menu_pick(rig: &mut Rig, app: &mut App, menu: impl std::hash::Hash + Clone, action: &str) {
    rig.click(app, &view, trigger_key(menu.clone()));
    rig.click(app, &view, row_key(menu, action));
}

/// Deletes a catalog entry of `page` from its row's menu, through the dialog that asks first.
fn delete_entry(rig: &mut Rig, app: &mut App, scope: &str, page: &str, resource: &model::ResourceDescriptor) {
    menu_pick(rig, app, row_menu_key(&format!("catalog:{scope}:{page}"), &resource.id), "delete");
    rig.click(app, &view, ("delete-confirm", fluent::el::hash_key(("capability-delete", format!("catalog:{scope}:{page}")))));
}

fn discovered(app: &App) -> bool {
    app.doc.capabilities.skills.iter().any(|s| s.name == "demo-skill")
}

/// The first run, in a process of its own: only a process's end lets go of the data folder, so that is what a restart is.
#[test]
#[ignore = "run through a_real_korat_folder_shows_up_toggles_and_survives_a_restart"]
fn phase_toggle_everything() {
    let (mut rig, mut app) = Rig::open(Rig::seeded_from_env());
    init_live(&mut app);
    create_conversation(&mut app, "conv1");
    let key = capability_workspace_key(None, rig.project.to_str().unwrap());

    // Opening the pane is one of the moments discovery runs.
    rig.until(&mut app, &view, "the project's skill", |app| app.doc.capabilities.skills.iter().any(|s| s.name == "demo-skill"));
    let skill = app.doc.capabilities.skills.iter().find(|s| s.name == "demo-skill").unwrap().clone();
    assert_eq!(skill.workspace_key.as_deref(), Some(key.as_str()));
    let mcp = app.doc.capabilities.mcps.iter().find(|s| s.name.contains("demo-mcp")).expect("mcp.json").clone();
    let hook = app.doc.capabilities.hooks.iter().find(|s| s.workspace_key.as_deref() == Some(key.as_str())).expect("hooks.json").clone();
    let role = app.doc.capabilities.agents.iter().find(|s| s.descriptor.name == "reviewer").expect("agents/reviewer.json").descriptor.clone();

    let conv = "conv1";
    rig.click(&mut app, &view, ("nav", conv, Page::Skills));
    assert!(rig.shows("demo-skill"), "{:?}", rig.said());
    assert!(!settings_of(&mut app).skill_ids.contains(&skill.id));
    rig.click(&mut app, &view, catalog_row_key(&format!("catalog:{conv}:skills:{key}"), &skill.id));
    assert!(settings_of(&mut app).skill_ids.contains(&skill.id));

    rig.click(&mut app, &view, ("nav", conv, Page::Mcp));
    assert!(rig.shows(&mcp.name));
    rig.click(&mut app, &view, catalog_row_key(&format!("catalog:{conv}:mcp:{key}"), &mcp.id));
    assert!(settings_of(&mut app).mcp_ids.contains(&mcp.id));

    rig.click(&mut app, &view, ("nav", conv, Page::Hooks));
    rig.click(&mut app, &view, catalog_row_key(&format!("catalog:{conv}:hooks:{key}"), &hook.id));
    assert!(settings_of(&mut app).hook_ids.contains(&hook.id));

    rig.click(&mut app, &view, ("nav", conv, Page::Agents));
    assert!(rig.shows("reviewer"));
    rig.click(&mut app, &view, catalog_row_key(&format!("catalog:{conv}:roles:{key}"), &role.id));
    assert!(settings_of(&mut app).agent_ids.contains(&role.id));

    // Every one of those has to reach the host and its store before this process ends.
    rig.settle(&mut app, &view);
    std::fs::write(rig.dir.join("expected.json"), serde_json::to_vec(&json!({ "skill": skill.id, "mcp": mcp.id, "hook": hook.id, "role": role.id })).unwrap()).unwrap();
    app.host.finalize();
}

#[test]
#[ignore = "run through a_real_korat_folder_shows_up_toggles_and_survives_a_restart"]
fn phase_read_it_back() {
    let (rig, mut app) = Rig::open(Rig::seeded_from_env());
    init_live(&mut app);
    let expected: Value = serde_json::from_slice(&std::fs::read(rig.dir.join("expected.json")).unwrap()).unwrap();
    let after = app.find_conversation("ws1", "conv1").expect("still there").clone();
    assert_eq!(after.settings.skill_ids, vec![expected["skill"].as_str().unwrap().to_owned()]);
    assert_eq!(after.settings.mcp_ids, vec![expected["mcp"].as_str().unwrap().to_owned()]);
    assert_eq!(after.settings.hook_ids, vec![expected["hook"].as_str().unwrap().to_owned()]);
    assert!(after.settings.agent_ids.contains(&expected["role"].as_str().unwrap().to_owned()));
    assert_eq!(after.title, "demo");
    app.host.finalize();
}

#[test]
fn a_real_korat_folder_shows_up_toggles_and_survives_a_restart() {
    let seeded = seed("live");
    Rig::in_new_process("phase_toggle_everything", &seeded);
    Rig::in_new_process("phase_read_it_back", &seeded);
    seeded.remove();
}

#[test]
fn follows_the_disk_while_open_and_deletes_a_skill_through_the_host() {
    let (mut rig, mut app) = Rig::new("live-disk");
    init_live(&mut app);
    create_conversation(&mut app, "conv1");
    rig.until(&mut app, &view, "discovery", |app| discovered(app));
    let key = capability_workspace_key(None, rig.project.to_str().unwrap());
    let list = "catalog:conv1:skills";
    rig.click(&mut app, &view, ("nav", "conv1", Page::Skills));

    // The watch only reacts to a change from what it read first, two seconds in.
    let opened = std::time::Instant::now();
    rig.until(&mut app, &view, "the first look at the disk", move |_| opened.elapsed().as_millis() > 2500);

    // A new skill folder shows up by itself shortly after.
    let extra = rig.project.join(".korat/skills/extra-skill");
    std::fs::create_dir_all(&extra).unwrap();
    std::fs::write(extra.join("SKILL.md"), "---\nname: extra-skill\ndescription: Added while open\n---\nBody\n").unwrap();
    rig.until(&mut app, &view, "the new skill to appear unasked", |app| app.doc.capabilities.skills.iter().any(|s| s.name == "extra-skill"));
    assert!(rig.shows("extra-skill"));

    // Deleted: the folder goes, and the row leaves because the rescan says so, not because this crate removed it.
    let doomed = app.doc.capabilities.skills.iter().find(|s| s.name == "extra-skill").unwrap().clone();
    let _ = (&key, list);
    delete_entry(&mut rig, &mut app, "conv1", "skills", &doomed);
    rig.until(&mut app, &view, "the row to leave", |app| !app.doc.capabilities.skills.iter().any(|s| s.name == "extra-skill"));
    assert!(!extra.exists());
    assert!(!rig.shows("extra-skill"));
}

#[test]
fn deletes_a_hook_and_a_server_out_of_their_files() {
    let (mut rig, mut app) = Rig::new("live-delete");
    init_live(&mut app);
    create_conversation(&mut app, "conv1");
    rig.until(&mut app, &view, "discovery", |app| discovered(app));
    let key = capability_workspace_key(None, rig.project.to_str().unwrap());
    let hook = app.doc.capabilities.hooks.iter().find(|h| h.workspace_key.as_deref() == Some(key.as_str())).unwrap().clone();
    let mcp = app.doc.capabilities.mcps.iter().find(|m| m.name.contains("demo-mcp")).unwrap().clone();
    rig.click(&mut app, &view, ("nav", "conv1", Page::Hooks));
    delete_entry(&mut rig, &mut app, "conv1", "hooks", &hook);
    rig.until(&mut app, &view, "the hook to leave", |app| !app.doc.capabilities.hooks.iter().any(|h| h.id == hook.id));
    rig.click(&mut app, &view, ("nav", "conv1", Page::Mcp));
    delete_entry(&mut rig, &mut app, "conv1", "mcp", &mcp);
    rig.until(&mut app, &view, "the server to leave", |app| !app.doc.capabilities.mcps.iter().any(|m| m.id == mcp.id));
    assert!(!std::fs::read_to_string(rig.project.join(".korat/mcp.json")).unwrap().contains("demo-mcp"));
}

#[test]
fn says_when_a_delete_fails() {
    let (mut rig, mut app) = Rig::new("live-delete-fail");
    init_live(&mut app);
    create_conversation(&mut app, "conv1");
    rig.until(&mut app, &view, "discovery", |app| discovered(app));
    let skill = app.doc.capabilities.skills.iter().find(|s| s.name == "demo-skill").unwrap().clone();
    let mut gone = skill.clone();
    gone.id = "skill_that_is_not_there".into();
    rig.click(&mut app, &view, ("nav", "conv1", Page::Skills));
    agent_settings_conv::ops::delete_capability(&mut app, CatalogKind::Skills, gone, Box::new(|_, removed| assert!(!removed)));
    rig.until(&mut app, &view, "the error", |_| !toast_words().is_empty());
}

#[test]
fn tests_a_real_server_that_is_not_one_and_reports_the_failure() {
    let (mut rig, mut app) = Rig::new("live-probe");
    init_live(&mut app);
    create_conversation(&mut app, "conv1");
    rig.until(&mut app, &view, "discovery", |app| discovered(app));
    let mcp = app.doc.capabilities.mcps.iter().find(|m| m.name.contains("demo-mcp")).unwrap().clone();
    rig.click(&mut app, &view, ("nav", "conv1", Page::Mcp));
    menu_pick(&mut rig, &mut app, row_menu_key("catalog:conv1:mcp", &mcp.id), "probe");
    let start = std::time::Instant::now();
    loop {
        rig.frame(&mut app, &view);
        if rig.shows("连接失败") {
            break;
        }
        assert!(start.elapsed().as_secs() < 60, "{:?}", rig.said());
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
}

#[test]
fn writes_a_new_role_as_a_real_file_selects_it_and_edits_it_in_place() {
    let (mut rig, mut app) = Rig::new("live-role");
    init_live(&mut app);
    create_conversation(&mut app, "conv1");
    rig.until(&mut app, &view, "discovery", |app| discovered(app));
    rig.click(&mut app, &view, ("nav", "conv1", Page::Agents));
    rig.click(&mut app, &view, ("agent-role-add", "catalog:conv1:roles"));
    rig.type_into(&mut app, &view, ("role-name", "new-role"), "Tester");
    let key = agent_settings_conv::logic::capability_workspace_key(None, rig.project.to_str().unwrap());
    rig.click(&mut app, &view, agent_settings_conv::location::location_key("agents"));
    rig.click(&mut app, &view, agent_settings_conv::location::location_row_key("agents", &key));
    rig.click(&mut app, &view, ("role-save", "new-role"));
    let found = |app: &App| app.doc.capabilities.agents.iter().find(|a| a.descriptor.name == "Tester").map(|a| a.descriptor.id.clone());
    rig.until(&mut app, &view, "the role in the catalog", |app| found(app).is_some());
    let id = found(&app).unwrap();
    rig.until(&mut app, &view, "the role selected", |app| settings_of(app).agent_ids.contains(&id));
    let files: Vec<String> = std::fs::read_dir(rig.project.join(".korat/agents")).unwrap().map(|e| std::fs::read_to_string(e.unwrap().path()).unwrap()).collect();
    assert!(files.iter().any(|f| f.contains("Tester")), "{files:?}");

    menu_pick(&mut rig, &mut app, row_menu_key("catalog:conv1:roles", &id), "configure");
    rig.type_into(&mut app, &view, ("role-description", id.as_str()), "Runs the tests");
    rig.click(&mut app, &view, ("role-save", id.as_str()));
    let project = rig.project.clone();
    rig.until(&mut app, &view, "the description on disk", move |_| std::fs::read_dir(project.join(".korat/agents")).unwrap().any(|e| std::fs::read_to_string(e.unwrap().path()).unwrap().contains("Runs the tests")));
    // The file did not move: the id still names it.
    assert_eq!(found(&app).as_deref(), Some(id.as_str()));
    assert!(settings_of(&mut app).agent_ids.contains(&id));
}

/// Opens the presets page and asks to save the settings as they are.
fn save_current(rig: &mut Rig, app: &mut App, scope: &str) {
    rig.click(app, &view, ("nav", scope, Page::Presets));
    rig.click(app, &view, agent_settings_conv::presets::save_current_key(&format!("catalog:{scope}:presets")));
}

fn user_context(id: &str, content: &str) -> Value {
    json!({ "kind": "user", "id": id, "createdAt": "2026-01-01T00:00:00.000Z", "content": content })
}

#[test]
fn saves_a_preset_with_its_timeline_captured_by_the_host_and_lays_it_over_another_conversation() {
    let (mut rig, mut app) = Rig::new("live-template");
    init_live(&mut app);
    create_conversation(&mut app, "conv1");
    set_timeline(&mut app, "conv1", json!([user_context("c1", "first"), user_context("c2", "second")]));
    rig.until(&mut app, &view, "discovery", |app| discovered(app));

    save_current(&mut rig, &mut app, "conv1");
    rig.click(&mut app, &view, ("save-as-capture", "conv1"));
    rig.type_into(&mut app, &view, "save-as-name:conv1", "Captured");
    rig.click(&mut app, &view, ("save-as-confirm", "conv1"));
    let preset_named = |app: &App| app.doc.presets.conversation_presets.iter().find(|p| p.name == "Captured").cloned();
    rig.until(&mut app, &view, "the preset", |app| preset_named(app).is_some());
    let preset = preset_named(&app).unwrap();
    assert!(!preset.template_id.is_empty());
    // Its body is what the conversation held, read back through the host.
    let body = app.host.invoke_blocking("preview_conversation_template", json!({ "templateId": preset.template_id })).unwrap();
    assert_eq!(body.as_array().unwrap().len(), 2, "{body}");
    rig.frame(&mut app, &view);
    rig.frame(&mut app, &view);
    menu_pick(&mut rig, &mut app, row_menu_key("catalog:conv1:presets", &preset.id), "open");
    rig.click(&mut app, &view, ("nav", format!("preset:{}", preset.id), Page::Template));
    let second = agent_ui_chat::frame::unit_key(0, body[1]["id"].as_str().unwrap());
    rig.until(&mut app, &view, "its messages in its window", |_| rect_of(second).is_some());
    rig.click(&mut app, &view, ("settings-window-close", fluent::el::hash_key(("preset-window", preset.id.as_str()))));

    // Another conversation, with work of its own: the preset's queue asks before it replaces it.
    create_conversation(&mut app, "conv2");
    set_timeline(&mut app, "conv2", json!([user_context("o1", "my own work")]));
    rig.frame(&mut app, &view);
    rig.click(&mut app, &view, ("nav", "conv2", Page::Presets));
    rig.click(&mut app, &view, catalog_row_key("catalog:conv2:presets", &preset.id));
    assert!(rig.shows("套用这份预设？"), "{:?}", rig.said());
    assert_eq!(app.active_conversation_view().unwrap().contexts.len(), 1);
    rig.click(&mut app, &view, "template-switch-replace");
    rig.until(&mut app, &view, "the queue laid in", |app| app.active_conversation_view().unwrap().contexts.len() == 2);
    let after = app.active_conversation_view().unwrap();
    assert_eq!(after.preset_id, preset.id, "the preset applied");
    assert_eq!(after.template_id, preset.template_id);
    rig.frame(&mut app, &view);
    assert!(rig.shows(&format!("applied:{}", preset.name)));
}

#[test]
fn an_edit_that_moves_a_preset_owned_field_forgets_the_preset_it_came_from() {
    let (mut rig, mut app) = Rig::new("live-trace");
    init_live(&mut app);
    create_conversation(&mut app, "conv1");
    rig.until(&mut app, &view, "discovery", |app| discovered(app));
    let carried = app.active_conversation_view().unwrap().preset_id;
    assert!(!carried.is_empty());
    rig.click(&mut app, &view, ("nav", "conv1", Page::Memory));
    let before = settings_of(&mut app).global_memory_enabled;
    rig.click(&mut app, &view, ("switch", "conv1:global-memory"));
    assert_eq!(settings_of(&mut app).global_memory_enabled, !before);
    assert_eq!(app.active_conversation_view().unwrap().preset_id, "", "a preset is a template, not a tether");
    // Nothing says what it was before or how far it has moved, and changing it back does not make it the preset again.
    rig.click(&mut app, &view, ("switch", "conv1:global-memory"));
    rig.click(&mut app, &view, ("nav", "conv1", Page::Presets));
    assert!(!rig.shows_containing("applied:"), "{:?}", rig.said());
    rig.click(&mut app, &view, catalog_row_key("catalog:conv1:presets", &carried));
    assert!(rig.shows_containing("applied:"), "{:?}", rig.said());
    rig.settle(&mut app, &view);
    app.host.finalize();
}

#[test]
fn what_a_preset_names_that_is_not_there_is_said_once_as_it_is_applied() {
    let (mut rig, mut app) = Rig::new("live-preset-gaps");
    init_live(&mut app);
    create_conversation(&mut app, "conv1");
    rig.until(&mut app, &view, "discovery", |app| discovered(app));
    let skill = app.doc.capabilities.skills.iter().find(|s| s.name == "demo-skill").unwrap().id.clone();
    app.update_document(|doc| {
        let mut preset = doc.presets.conversation_presets[0].clone();
        (preset.id, preset.name) = ("preset_gaps".into(), "Gaps".into());
        preset.settings.skill_ids = vec![skill.clone()];
        preset.settings.mcp_ids = vec!["mcp_user_github_0123abcd".into()];
        preset.settings.hook_ids = vec!["hook_user_guard_0123abcd".into()];
        doc.presets.conversation_presets.push(preset);
    });
    rig.click(&mut app, &view, ("nav", "conv1", Page::Presets));
    assert_eq!(toast_words(), Vec::<String>::new(), "nothing beforehand");
    rig.click(&mut app, &view, catalog_row_key("catalog:conv1:presets", "preset_gaps"));
    rig.until(&mut app, &view, "the preset", |app| app.active_conversation_view().unwrap().preset_id == "preset_gaps");
    assert_eq!(toast_words(), ["这里没有，已略过：MCP github、钩子 guard"]);
    let settings = app.active_conversation_view().unwrap().settings.clone();
    assert_eq!((settings.skill_ids, settings.mcp_ids.len(), settings.hook_ids.len()), (vec![skill], 0, 0), "and it has none of them");
    clear_toasts();
    for _ in 0..20 {
        rig.frame(&mut app, &view);
    }
    assert_eq!(toast_words(), Vec::<String>::new());
    assert!(!rig.shows("已失效"), "{:?}", rig.said());
}

#[test]
fn writes_a_preset_template_and_deletes_it_with_the_preset() {
    let (mut rig, mut app) = Rig::new("live-preset");
    init_live(&mut app);
    create_conversation(&mut app, "conv1");
    rig.until(&mut app, &view, "discovery", |app| discovered(app));
    save_current(&mut rig, &mut app, "conv1");
    rig.type_into(&mut app, &view, "save-as-name:conv1", "Mine");
    rig.click(&mut app, &view, ("save-as-confirm", "conv1"));
    let preset_named = |app: &App| app.doc.presets.conversation_presets.iter().find(|p| p.name == "Mine").cloned();
    rig.until(&mut app, &view, "the preset", |app| preset_named(app).is_some());
    // Its opening messages are written in its window.
    let saved = preset_named(&app).unwrap().id;
    menu_pick(&mut rig, &mut app, row_menu_key("catalog:conv1:presets", &saved), "open");
    rig.click(&mut app, &view, ("nav", format!("preset:{saved}"), Page::Template));
    place_user_message(&mut rig, &mut app, &view, "template:unsaved", "开局");
    rig.until(&mut app, &view, "the minted id bound at once", |app| preset_named(app).is_some_and(|p| !p.template_id.is_empty()));
    let preset = preset_named(&app).unwrap();
    let body = app.host.invoke_blocking("preview_conversation_template", json!({ "templateId": preset.template_id })).unwrap();
    assert_eq!(body.as_array().unwrap().len(), 1);
    let listed: Vec<Value> = serde_json::from_value(app.host.invoke_blocking("list_conversation_templates", json!({})).unwrap()).unwrap();
    assert!(listed.iter().any(|t| t["id"] == json!(preset.template_id) && t["messageCount"] == json!(1)), "{listed:?}");

    rig.click(&mut app, &view, ("settings-window-close", fluent::el::hash_key(("preset-window", preset.id.as_str()))));
    menu_pick(&mut rig, &mut app, row_menu_key("catalog:conv1:presets", &preset.id), "delete");
    rig.click(&mut app, &view, ("delete-confirm", fluent::el::hash_key(("preset-delete", "catalog:conv1:presets"))));
    rig.settle(&mut app, &view);
    assert!(preset_named(&app).is_none());
    let body = app.host.invoke_blocking("preview_conversation_template", json!({ "templateId": preset.template_id })).unwrap_or(json!([]));
    assert_eq!(body.as_array().unwrap().len(), 0, "nothing else cites the body, so it goes too");
}

fn draft_scope() -> String {
    agent_client::drafts::draft_conversation_id("ws1")
}

#[test]
#[ignore = "run through a_draft_keeps_its_settings_across_a_restart"]
fn phase_draft_toggle() {
    let (mut rig, mut app) = Rig::open(Rig::seeded_from_env());
    init_live(&mut app);
    app.open_draft_conversation(Some("ws1"));
    rig.until(&mut app, &view, "discovery", |app| discovered(app));
    let skill = app.doc.capabilities.skills.iter().find(|s| s.name == "demo-skill").unwrap().clone();
    let scope = draft_scope();
    let key = capability_workspace_key(None, rig.project.to_str().unwrap());
    rig.click(&mut app, &view, ("nav", scope.as_str(), Page::Skills));
    rig.click(&mut app, &view, catalog_row_key(&format!("catalog:{scope}:skills:{key}"), &skill.id));
    assert!(settings_of(&mut app).skill_ids.contains(&skill.id));
    // A draft has no timeline to capture, and its settings are its own.
    save_current(&mut rig, &mut app, &scope);
    assert!(rig.exists(("save-as-confirm", scope.as_str())) && !rig.exists(("save-as-capture", scope.as_str())));
    rig.settle(&mut app, &view);
    std::fs::write(rig.dir.join("expected.json"), serde_json::to_vec(&json!({ "skill": skill.id })).unwrap()).unwrap();
    app.host.finalize();
}

#[test]
#[ignore = "run through a_draft_keeps_its_settings_across_a_restart"]
fn phase_draft_read_back() {
    let (rig, mut app) = Rig::open(Rig::seeded_from_env());
    init_live(&mut app);
    let expected: Value = serde_json::from_slice(&std::fs::read(rig.dir.join("expected.json")).unwrap()).unwrap();
    app.open_draft_conversation(Some("ws1"));
    assert!(settings_of(&mut app).skill_ids.contains(&expected["skill"].as_str().unwrap().to_owned()), "{:?}", settings_of(&mut app).skill_ids);
    app.host.finalize();
}

#[test]
fn a_draft_keeps_its_settings_across_a_restart() {
    let seeded = seed("live-draft");
    Rig::in_new_process("phase_draft_toggle", &seeded);
    Rig::in_new_process("phase_draft_read_back", &seeded);
    seeded.remove();
}

#[test]
fn a_draft_given_a_preset_with_a_template_becomes_a_conversation() {
    let (mut rig, mut app) = Rig::new("live-redeem");
    init_live(&mut app);
    app.open_draft_conversation(Some("ws1"));
    rig.until(&mut app, &view, "discovery", |app| discovered(app));
    app.host.invoke_blocking("update_conversation_template", json!({ "templateId": "template_x", "contexts": [user_context("t1", "from the template")] })).expect("written");
    let mut settings = agent_client::presets::empty_conversation_preset_settings();
    settings.skill_tool_enabled = true;
    let preset = model::ConversationPreset { id: "preset_x".into(), name: "X".into(), description: String::new(), template_id: "template_x".into(), settings };
    app.update_document(|doc| doc.presets.conversation_presets.push(preset));
    let scope = draft_scope();
    app.refresh_conversation_templates();
    rig.settle(&mut app, &view);
    rig.click(&mut app, &view, ("nav", scope.as_str(), Page::Presets));
    rig.click(&mut app, &view, catalog_row_key(&format!("catalog:{scope}:presets"), "preset_x"));
    let conv = |app: &App| app.doc.workspaces.iter().find(|w| w.id == "ws1").and_then(|w| w.conversations.first()).cloned();
    rig.until(&mut app, &view, "the redeemed conversation", |app| conv(app).is_some_and(|c| c.contexts.len() == 1));
    let c = conv(&app).unwrap();
    assert_eq!(c.preset_id, "preset_x");
    assert!(c.settings.skill_tool_enabled);
    assert_eq!(c.template_id, "template_x");
}

/// The template of this name, as the client lists it.
fn template_named(app: &mut App, name: &str) -> Option<agent_settings_conv::ops::TemplateSummary> {
    app.conversation_templates().into_iter().find(|template| template.name == name)
}

fn said_by(app: &mut App) -> Vec<String> {
    app.active_conversation_view().unwrap().contexts.iter().map(|context| serde_json::to_value(context).unwrap()["content"].as_str().unwrap_or_default().to_owned()).collect()
}

#[test]
fn writes_a_template_and_opens_a_draft_with_it() {
    let (mut rig, mut app) = Rig::new("live-templates");
    init_live(&mut app);
    app.open_draft_conversation(Some("ws1"));
    rig.until(&mut app, &view, "discovery", |app| discovered(app));
    let list = format!("catalog:{}:templates", draft_scope());
    rig.click(&mut app, &view, ("nav", draft_scope(), Page::Templates));
    assert!(rig.shows("还没有对话模板"), "{:?}", rig.said());

    rig.click(&mut app, &view, add_button_key(&list));
    rig.click(&mut app, &view, window_key("new", "save"));
    assert!(rig.shows("名称不能为空。"), "{:?}", rig.said());
    rig.type_into(&mut app, &view, name_key("new"), "评审");
    rig.click(&mut app, &view, window_key("new", "save"));
    assert!(rig.shows("模板至少要保留一条消息。"), "{:?}", rig.said());
    place_user_message(&mut rig, &mut app, &view, "template:unsaved", "请审查这段改动");
    // Closing what is not saved asks first.
    rig.click(&mut app, &view, window_key("new", "cancel"));
    assert!(rig.shows("有未保存的修改，要放弃吗？"));
    rig.click(&mut app, &view, window_key("new", "keep"));
    rig.click(&mut app, &view, window_key("new", "save"));
    rig.until(&mut app, &view, "the template listed", |app| template_named(app, "评审").is_some());
    rig.frame(&mut app, &view);
    assert!(!rig.exists(window_key("new", "save")), "the window closed");
    let template = template_named(&mut app, "评审").unwrap();
    assert_eq!(template.message_count, 1);

    // Prose alone leaves the draft a draft.
    rig.click(&mut app, &view, catalog_row_key(&list, &template.id));
    rig.until(&mut app, &view, "the messages laid in", |app| !said_by(app).is_empty());
    assert_eq!(said_by(&mut app), ["请审查这段改动"]);
    let on = app.active_conversation_view().unwrap();
    assert_eq!((on.id.as_str(), on.template_id.as_str()), (draft_scope().as_str(), template.id.as_str()));

    // Editing renames it and changes what it says, in place.
    menu_pick(&mut rig, &mut app, row_menu_key(&list, &template.id), "edit");
    rig.until(&mut app, &view, "its messages read", |_| rect_of(window_key(&template.id, "save")).is_some());
    rig.type_into(&mut app, &view, name_key(&template.id), "代码");
    place_user_message(&mut rig, &mut app, &view, &template.id, "再看一遍测试");
    rig.click(&mut app, &view, window_key(&template.id, "save"));
    rig.until(&mut app, &view, "the new name", |app| app.conversation_templates().iter().any(|t| t.id == template.id && t.name != "评审" && t.message_count == 2));
    assert_eq!(app.conversation_templates().len(), 1);

    menu_pick(&mut rig, &mut app, row_menu_key(&list, &template.id), "delete");
    rig.click(&mut app, &view, ("delete-confirm", fluent::el::hash_key(("template-delete", list.as_str()))));
    rig.until(&mut app, &view, "the template gone", |app| app.conversation_templates().is_empty());
    let refused = app.host.invoke_blocking("update_conversation_template", json!({ "templateId": "template_y", "contexts": [user_context("t1", "x")], "name": "  " }));
    assert!(refused.is_err(), "a blank name would hide the template from the only page that lists it");
}

#[test]
fn takes_a_conversation_as_a_template_and_asks_before_it_replaces_another() {
    let (mut rig, mut app) = Rig::new("live-templates-take");
    init_live(&mut app);
    create_conversation(&mut app, "conv1");
    set_timeline(&mut app, "conv1", json!([user_context("c1", "first"), user_context("c2", "second")]));
    rig.until(&mut app, &view, "discovery", |app| discovered(app));
    rig.click(&mut app, &view, ("nav", "conv1", Page::Templates));
    rig.click(&mut app, &view, add_button_key("catalog:conv1:templates"));
    // What was written comes back when the box is cleared again.
    place_user_message(&mut rig, &mut app, &view, "template:unsaved", "written here");
    rig.click(&mut app, &view, window_key("new", "take"));
    assert!(!rig.shows("written here"));
    rig.click(&mut app, &view, window_key("new", "take"));
    rig.click(&mut app, &view, window_key("new", "take"));
    rig.type_into(&mut app, &view, name_key("new"), "Taken");
    rig.click(&mut app, &view, window_key("new", "save"));
    rig.until(&mut app, &view, "the template listed", |app| template_named(app, "Taken").is_some());
    let template = template_named(&mut app, "Taken").unwrap();
    let body = app.host.invoke_blocking("preview_conversation_template", json!({ "templateId": template.id })).unwrap();
    assert_eq!(body.as_array().unwrap().iter().map(|c| c["content"].as_str().unwrap()).collect::<Vec<_>>(), ["first", "second"]);

    create_conversation(&mut app, "conv2");
    set_timeline(&mut app, "conv2", json!([user_context("o1", "my own work")]));
    let settings = settings_of(&mut app);
    rig.click(&mut app, &view, ("nav", "conv2", Page::Templates));
    rig.click(&mut app, &view, catalog_row_key("catalog:conv2:templates", &template.id));
    assert!(rig.shows("套用这个模板？"), "{:?}", rig.said());
    assert_eq!(said_by(&mut app), ["my own work"]);
    rig.click(&mut app, &view, "template-switch-replace");
    rig.until(&mut app, &view, "the messages laid in", |app| said_by(app).len() == 2);
    assert_eq!(app.active_conversation_view().unwrap().template_id, template.id);
    assert_eq!(settings_of(&mut app), settings, "a template is messages, never settings");

    // The project's next new task opens with it, still a draft.
    app.open_draft_conversation(Some("ws1"));
    rig.until(&mut app, &view, "the new task's messages", |app| said_by(app).len() == 2);
    let opened = app.active_conversation_view().unwrap();
    assert_eq!((opened.id.as_str(), opened.template_id.as_str()), (draft_scope().as_str(), template.id.as_str()));
}
