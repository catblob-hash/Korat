//! Pictures of the pane and the template editor for a person to look at: `cargo test -p agent-settings-conv --test shots -- --ignored`, with `KORAT_SHOTS` naming a folder.

mod support;

use std::path::PathBuf;

use fluent::el::hash_key;
use agent_client::model::{ContextItem, ToolDescriptor};
use agent_client::prelude::*;
use agent_settings_conv::capability_editor::{add_button_key, button_key, edit_button_key, field_key};
use agent_settings_conv::{conversation_settings_pane, CatalogKind, Page, TemplateEditor};
use agent_ui_chat::frame::unit_key;
use agent_ui_chat::inline_tool_editor::{arg_field_key, result_field_key};
use agent_ui_common::popover_menu::trigger_key;
use support::*;

#[test]
#[ignore = "draws pictures"]
fn pane_pages() {
    let out = PathBuf::from(std::env::var("KORAT_SHOTS").expect("KORAT_SHOTS"));
    std::fs::create_dir_all(&out).unwrap();
    let (mut rig, mut app) = Rig::new("shots");
    app.doc.tools = vec![tool("read", "读取文件", "filesystem", false), tool("write", "写入文件", "filesystem", true), tool("bash", "Bash", "shell", true), tool("preview_click", "点击", "web", false), tool("agent_spawn", "子代理", "orchestration", false)];
    select_model(&mut app, provider("p1", "Claude", "anthropic", &[("m1", &["tool_append"])]));
    init_live(&mut app);
    create_conversation(&mut app, "conv1");
    let view = |app: &mut App| -> E { conversation_settings_pane(app).unwrap_or_else(|| div()) };
    rig.until(&mut app, &view, "discovery", |app| app.doc.capabilities.skills.iter().any(|s| s.name == "demo-skill"));
    for (page, name) in [(Page::Overview, "overview"), (Page::Tools, "tools"), (Page::Web, "web"), (Page::Memory, "memory"), (Page::Agents, "agents"), (Page::Skills, "skills"), (Page::Prompt, "prompt")] {
        rig.click(&mut app, &view, ("nav", "conv1", page));
        rig.shot(&mut app, &view, &out.join(format!("{name}.png")));
    }
    // The advanced page's controls: a web leg's menu, the leg off, and the width a side pane leaves it.
    let menu = ("web-backend-menu", "conv1:search-provider");
    rig.click(&mut app, &view, ("nav", "conv1", Page::Web));
    rig.click(&mut app, &view, trigger_key(menu));
    rig.shot(&mut app, &view, &out.join("advanced-menu.png"));
    rig.click(&mut app, &view, trigger_key(menu));
    rig.click(&mut app, &view, ("switch", "conv1:web-search"));
    rig.shot(&mut app, &view, &out.join("advanced-off.png"));
    rig.click(&mut app, &view, ("switch", "conv1:web-search"));
    let narrow = |app: &mut App| -> E { row().size(1400.0, 1000.0).child(row().size(460.0, 1000.0).child(conversation_settings_pane(app).unwrap_or_else(|| div()))) };
    rig.shot(&mut app, &narrow, &out.join("advanced-narrow.png"));
    // The template editor where it lives: a preset's window, whose own Save stands in for the page's.
    let preset = app.doc.presets.conversation_presets.first().expect("the built-in preset").id.clone();
    // One of the user's own, applied, and one that names things of other days and places.
    for (id, name) in [("preset_mine", "写代码"), ("preset_old", "代码评审")] {
        let mut own = app.doc.presets.conversation_presets[0].clone();
        (own.id, own.name) = (id.into(), name.into());
        if id == "preset_old" {
            own.settings.mcp_ids = vec!["mcp_user_github_0123abcd".into()];
            own.settings.skill_ids = vec!["skill_user_code_review_0123abcd".into()];
        }
        app.update_document(|doc| doc.presets.conversation_presets.push(own));
    }
    rig.click(&mut app, &view, ("nav", "conv1", Page::Presets));
    rig.click(&mut app, &view, agent_settings_conv::catalog::catalog_row_key("catalog:conv1:presets", "preset_mine"));
    rig.shot(&mut app, &view, &out.join("presets.png"));
    rig.right_click(&mut app, &view, agent_settings_conv::catalog::catalog_row_key("catalog:conv1:presets", "preset_old"));
    rig.shot(&mut app, &view, &out.join("presets-menu.png"));
    rig.press(&mut app, &view, Key::Escape, false);
    rig.shot(&mut app, &narrow, &out.join("presets-narrow.png"));
    rig.click(&mut app, &view, ("nav", "conv1", Page::Overview));
    rig.shot(&mut app, &view, &out.join("overview-preset.png"));
    rig.click(&mut app, &view, ("nav", "conv1", Page::Presets));
    rig.click(&mut app, &view, add_button_key("catalog:conv1:presets"));
    rig.shot(&mut app, &view, &out.join("preset-new.png"));
    rig.click(&mut app, &view, ("save-as-cancel", "conv1"));
    let menu = agent_settings_conv::catalog::row_menu_key("catalog:conv1:presets", &preset);
    rig.click(&mut app, &view, trigger_key(menu.clone()));
    rig.click(&mut app, &view, agent_ui_common::popover_menu::row_key(menu, "open"));
    rig.click(&mut app, &view, ("nav", format!("preset:{preset}"), Page::Template));
    rig.shot(&mut app, &view, &out.join("preset-template-empty.png"));
    place_user_message(&mut rig, &mut app, &view, "template:unsaved", "Please review this change.");
    rig.shot(&mut app, &view, &out.join("preset-template.png"));
    rig.click(&mut app, &view, ("settings-window-close", hash_key(("preset-window", preset.as_str()))));
    // (the built-in's messages are held in its window: closing asks)
    rig.click(&mut app, &view, ("preset-window-discard", preset.as_str()));
    rig.click(&mut app, &view, agent_settings_conv::presets::save_current_key("catalog:conv1:presets"));
    rig.shot(&mut app, &view, &out.join("save-as.png"));
    rig.click(&mut app, &view, ("save-as-cancel", "conv1"));
    rig.click(&mut app, &view, ("nav", "conv1", Page::Agents));
    rig.click(&mut app, &view, ("agent-role-add", "catalog:conv1:roles"));
    rig.shot(&mut app, &view, &out.join("role-window.png"));
    let key = agent_settings_conv::logic::capability_workspace_key(None, rig.project.to_str().unwrap());
    rig.click(&mut app, &view, agent_settings_conv::location::location_key("agents"));
    rig.click(&mut app, &view, agent_settings_conv::location::location_row_key("agents", &key));
    rig.shot(&mut app, &view, &out.join("role-window-project.png"));
    rig.click(&mut app, &view, ("nav", "role:new-role", agent_settings_conv::roles::RolePage::Advanced));
    rig.shot(&mut app, &view, &out.join("role-advanced.png"));
}

/// What a warm cache looks like: nothing but the controls' own colour.
#[test]
#[ignore = "draws pictures"]
fn warm_cache() {
    let out = PathBuf::from(std::env::var("KORAT_SHOTS").expect("KORAT_SHOTS"));
    std::fs::create_dir_all(&out).unwrap();
    let (mut rig, mut app) = Rig::new("shots-warm");
    app.doc.tools = vec![tool("read", "读取文件", "filesystem", false), tool("write", "写入文件", "filesystem", true), tool("bash", "Bash", "shell", true)];
    select_model(&mut app, provider("p1", "Claude", "anthropic", &[("m1", &["tool_append"])]));
    init_live(&mut app);
    create_conversation(&mut app, "conv1");
    app.update_active_conversation(|conversation| {
        conversation.settings.enabled_tools = vec!["read".to_owned()];
        conversation.settings.web_search_enabled = true;
        conversation.settings.web_search.exclude_domains = vec!["*://a.example/*".to_owned(), "*://b.example/*".to_owned()];
        conversation.settings.tool_lock = Some(model::ConversationToolLock { tools: vec!["read".to_owned()], web_search: true, global_memory: conversation.settings.global_memory_enabled, project_memory: conversation.settings.project_memory_enabled, file_write_guards: Some(conversation.settings.file_write_guards_enabled), host_message_container: Some(conversation.settings.host_message_container), search_backend: Some(conversation.settings.web_search.provider.clone()), ..warm_lock("p1", "m1") });
    });
    let view = |app: &mut App| -> E { conversation_settings_pane(app).unwrap_or_else(|| div()) };
    rig.click(&mut app, &view, ("nav", "conv1", Page::Web));
    rig.shot(&mut app, &view, &out.join("warm-web.png"));
    rig.click(&mut app, &view, ("switch", "conv1:web-search"));
    rig.shot(&mut app, &view, &out.join("warm-banner.png"));
    rig.click(&mut app, &view, ("nav", "conv1", Page::Tools));
    rig.shot(&mut app, &view, &out.join("warm-tools.png"));
}

fn shot_body() -> Vec<ContextItem> {
    let items = json!([
        { "kind": "system", "id": "s1", "createdAt": "", "content": "You review changes before they land. Say what you would change, and why." },
        { "kind": "user", "id": "u1", "createdAt": "", "content": "Please review this change.\n\nIt moves the template editor onto the ordinary conversation view." },
        { "kind": "reasoning", "id": "r1", "createdAt": "", "form": "plaintext", "content": "Start with what the surface withholds: a template has nothing to execute against." },
        { "kind": "tool", "id": "t1", "toolName": "ls", "input": { "path": "crates/ui/settings-conv/src" }, "result": { "success": true, "output": "lib.rs\npane.rs\ntemplate_editor.rs", "executedAt": "2026-09-15T00:00:01.000Z", "durationMs": 4 }, "createdAt": "" },
        { "kind": "tool", "id": "t2", "toolName": "bash", "input": { "command": "cargo test -p agent-settings-conv" }, "result": { "success": true, "output": "test result: ok. 41 passed", "executedAt": "", "durationMs": 0 }, "createdAt": "" },
        { "kind": "assistant", "id": "a1", "createdAt": "", "content": "**Looks right.** A placed card starts with the result you type, and a rewritten one drops the arguments the model sent." },
        { "kind": "tool", "id": "q1", "toolName": "ask_user", "input": { "questions": [{ "question": "Which should land first?", "header": "Order", "multiSelect": false, "options": [{ "label": "The view", "description": "Swap the list for the timeline" }, { "label": "The tests", "description": "Move the tests first" }] }] }, "result": { "success": true, "output": "", "executedAt": "", "durationMs": 0 }, "createdAt": "" },
        { "kind": "user", "id": "qa", "createdAt": "", "content": "User has answered your questions: \"Which should land first?\"=\"The view\"" },
    ]);
    serde_json::from_value(items).unwrap()
}

fn shot_tools() -> Rc<Vec<ToolDescriptor>> {
    let taking = |name: &str, label: &str, category: &str, parameter: &str, parameter_label: &str| -> ToolDescriptor { serde_json::from_value(json!({ "name": name, "label": label, "description": "", "category": category, "dangerous": false, "parameters": [{ "name": parameter, "label": parameter_label, "type": "string", "required": true }] })).unwrap() };
    Rc::new(vec![taking("ls", "列出目录", "filesystem", "path", "路径"), taking("bash", "运行命令", "shell", "command", "命令"), tool("ask_user", "提问", "orchestration", false)])
}

#[test]
#[ignore = "draws pictures"]
fn template_editor() {
    let out = PathBuf::from(std::env::var("KORAT_SHOTS").expect("KORAT_SHOTS"));
    std::fs::create_dir_all(&out).unwrap();
    let (mut rig, mut app) = Rig::new("shots-template");
    const ID: &str = "template_shot";
    let view = |app: &mut App| -> E {
        TemplateEditor { key: "shot".into(), template_id: ID.into(), contexts: Some(shot_body()), tools: shot_tools(), enabled_tools: vec!["ls".to_owned(), "bash".to_owned(), "ask_user".to_owned()], editable: true, image_input_supported: true, autosave: false, on_save: Some(Rc::new(|app, _, done| done(app, Ok(())))), on_enable_tools: None }.view(app)
    };
    rig.shot(&mut app, &view, &out.join("template-page.png"));
    rig.right_click(&mut app, &view, unit_key(0, "a1"));
    rig.click(&mut app, &view, timeline_menu_row(ID, &[], "tool"));
    rig.click(&mut app, &view, timeline_menu_row(ID, &["tool"], "Shell"));
    rig.shot(&mut app, &view, &out.join("template-menu.png"));
    rig.click(&mut app, &view, timeline_menu_row(ID, &["tool", "Shell"], "bash"));
    let placed = hash_key(("tl-tool-insert", "bash"));
    rig.type_into(&mut app, &view, arg_field_key(placed, "command"), "npm test");
    rig.type_into(&mut app, &view, result_field_key(placed), "全部通过");
    rig.shot(&mut app, &view, &out.join("template-place.png"));
    rig.click(&mut app, &view, ("tool-editor-cancel", placed));
    rig.click(&mut app, &view, ("tl-edit", 0u64, "t1"));
    rig.shot(&mut app, &view, &out.join("template-tool-edit.png"));
    rig.click(&mut app, &view, ("tool-editor-cancel", hash_key(("tl-tool-edit", 0u64, "t1"))));
    rig.click(&mut app, &view, ("tl-edit", 0u64, "u1"));
    rig.shot(&mut app, &view, &out.join("template-text-edit.png"));
    rig.click(&mut app, &view, ("text-editor-cancel", hash_key(("tl-text-edit", 0u64, "u1"))));
    rig.click(&mut app, &view, ("question-edit", "q1"));
    rig.shot(&mut app, &view, &out.join("template-question-edit.png"));
}

/// The pages with their new and edit buttons, and the windows those open, empty, filled in, read from a file and complaining.
#[test]
#[ignore = "draws pictures"]
fn capability_windows() {
    let out = PathBuf::from(std::env::var("KORAT_SHOTS").expect("KORAT_SHOTS"));
    std::fs::create_dir_all(&out).unwrap();
    let (mut rig, mut app) = Rig::new("shots-capabilities");
    std::fs::write(rig.project.join(".korat/mcp.json"), r#"{"mcpServers":{"demo-mcp":{"command":"npx","args":["-y","@modelcontextprotocol/server-filesystem"],"env":{"TOKEN":"${DEMO_TOKEN:-x}","LOG_LEVEL":"info"},"description":"The project's files"},"needs-token":{"type":"http","url":"https://example.com/mcp","headers":{"Authorization":"Bearer ${DEMO_TOKEN_NOT_SET}"}}}}"#).unwrap();
    init_live(&mut app);
    create_conversation(&mut app, "conv1");
    let view = |app: &mut App| -> E { conversation_settings_pane(app).unwrap_or_else(|| div()) };
    rig.until(&mut app, &view, "discovery", |app| app.doc.capabilities.mcps.len() == 2);
    let (skills, mcp, hooks) = ("catalog:conv1:skills", "catalog:conv1:mcp", "catalog:conv1:hooks");

    rig.click(&mut app, &view, ("nav", "conv1", Page::Skills));
    rig.shot(&mut app, &view, &out.join("skills-page.png"));
    rig.click(&mut app, &view, add_button_key(skills));
    rig.shot(&mut app, &view, &out.join("skill-new.png"));
    rig.click(&mut app, &view, button_key(CatalogKind::Skills, "new", "save"));
    rig.shot(&mut app, &view, &out.join("skill-new-complaints.png"));
    rig.click(&mut app, &view, button_key(CatalogKind::Skills, "new", "cancel"));

    rig.click(&mut app, &view, ("nav", "conv1", Page::Mcp));
    rig.shot(&mut app, &view, &out.join("mcp-page.png"));
    rig.click(&mut app, &view, add_button_key(mcp));
    rig.shot(&mut app, &view, &out.join("mcp-new.png"));
    rig.click(&mut app, &view, ("capability-transport", "new", "http"));
    rig.shot(&mut app, &view, &out.join("mcp-new-http.png"));
    rig.click(&mut app, &view, button_key(CatalogKind::Mcp, "new", "cancel"));
    rig.click(&mut app, &view, button_key(CatalogKind::Mcp, "new", "discard"));
    let server = app.doc.capabilities.mcps.iter().find(|r| r.name == "demo-mcp").unwrap().id.clone();
    rig.click(&mut app, &view, trigger_key(agent_settings_conv::catalog::row_menu_key(mcp, &server)));
    rig.click(&mut app, &view, edit_button_key(mcp, &server));
   
    rig.settle(&mut app, &view);
    rig.shot(&mut app, &view, &out.join("mcp-edit.png"));
    rig.replace_in(&mut app, &view, field_key(CatalogKind::Mcp, &server, "name"), "renamed");
    rig.click(&mut app, &view, Sheet::<App>::close_key(("capability-editor", CatalogKind::Mcp.wire(), server.as_str())));
    rig.shot(&mut app, &view, &out.join("mcp-edit-discard.png"));
    rig.click(&mut app, &view, button_key(CatalogKind::Mcp, &server, "discard"));

    // The pointer resting on a row's ⋯.
    rig.hover(&mut app, &view, trigger_key(agent_settings_conv::catalog::row_menu_key(mcp, &server)));
    rig.shot(&mut app, &view, &out.join("mcp-hover-menu.png"));

    // Resting on its name instead, it says where the row lives.
    let place = agent_settings_conv::logic::capability_workspace_key(None, rig.project.to_str().unwrap());
    rig.hover(&mut app, &view, agent_settings_conv::catalog::catalog_row_key(&format!("{mcp}:{place}"), &server));
    assert!(rig.tooltip_layer_glyphs() > 0);
    rig.shot(&mut app, &view, &out.join("mcp-hover-name.png"));

    rig.click(&mut app, &view, ("nav", "conv1", Page::Hooks));
    rig.shot(&mut app, &view, &out.join("hooks-page.png"));
    rig.click(&mut app, &view, add_button_key(hooks));
    rig.shot(&mut app, &view, &out.join("hook-new.png"));
    rig.click(&mut app, &view, ("select-box-anchor", "capability-event:new"));
    rig.shot(&mut app, &view, &out.join("hook-new-event.png"));
    rig.click(&mut app, &view, ("select-box-anchor", "capability-event:new"));
    rig.click(&mut app, &view, button_key(CatalogKind::Hooks, "new", "cancel"));
    let hook = app.doc.capabilities.hooks[0].id.clone();
    rig.click(&mut app, &view, trigger_key(agent_settings_conv::catalog::row_menu_key(hooks, &hook)));
    rig.click(&mut app, &view, edit_button_key(hooks, &hook));
    rig.settle(&mut app, &view);
    rig.shot(&mut app, &view, &out.join("hook-edit.png"));
    rig.click(&mut app, &view, button_key(CatalogKind::Hooks, &hook, "cancel"));

    // A short window: the buttons stay on screen and the fields scroll behind them.
    rig.size = (900.0, 500.0);
    rig.click(&mut app, &view, add_button_key(hooks));
    rig.shot(&mut app, &view, &out.join("hook-new-short.png"));
}

/// The page of the templates and its window: empty, written, listed, and as narrow as a side pane leaves it.
#[test]
#[ignore = "draws pictures"]
fn templates() {
    use agent_settings_conv::templates::{name_key, window_key};
    let out = PathBuf::from(std::env::var("KORAT_SHOTS").expect("KORAT_SHOTS"));
    std::fs::create_dir_all(&out).unwrap();
    let (mut rig, mut app) = Rig::new("shots-templates");
    init_live(&mut app);
    create_conversation(&mut app, "conv1");
    set_timeline(&mut app, "conv1", json!([{ "kind": "user", "id": "c1", "createdAt": "2026-01-01T00:00:00.000Z", "content": "看看这段代码" }, { "kind": "assistant", "id": "c2", "createdAt": "2026-01-01T00:00:00.000Z", "content": "好，发给我吧。" }]));
    let view = |app: &mut App| -> E { conversation_settings_pane(app).unwrap_or_else(|| div()) };
    let narrow = |app: &mut App| -> E { row().size(1400.0, 1000.0).child(row().size(400.0, 1000.0).child(conversation_settings_pane(app).unwrap_or_else(|| div()))) };
    rig.click(&mut app, &view, ("nav", "conv1", Page::Templates));
    rig.shot(&mut app, &view, &out.join("templates-empty.png"));
    rig.click(&mut app, &view, add_button_key("catalog:conv1:templates"));
    rig.shot(&mut app, &view, &out.join("template-window-empty.png"));
    rig.type_into(&mut app, &view, name_key("new"), "代码评审");
    place_user_message(&mut rig, &mut app, &view, "template:unsaved", "请审查这段改动。");
    rig.shot(&mut app, &view, &out.join("template-window.png"));
    rig.click(&mut app, &view, window_key("new", "take"));
    rig.shot(&mut app, &view, &out.join("template-window-taken.png"));
    rig.click(&mut app, &view, window_key("new", "save"));
    rig.until(&mut app, &view, "the template", |app| !app.conversation_templates().is_empty());
    for (id, name) in [("t1", "写周报"), ("t2", "Rust 重构")] {
        app.host.invoke_blocking("update_conversation_template", json!({ "templateId": id, "name": name, "contexts": [{ "kind": "user", "id": "u", "createdAt": "2026-01-01T00:00:00.000Z", "content": name }] })).unwrap();
    }
    app.refresh_conversation_templates();
    rig.until(&mut app, &view, "all three", |app| app.conversation_templates().len() == 3);
    app.update_active_conversation(|c| c.template_id = "t1".into());
    rig.shot(&mut app, &view, &out.join("templates.png"));
    rig.click(&mut app, &view, ("nav", "conv1", Page::Overview));
    rig.shot(&mut app, &view, &out.join("templates-overview.png"));
    rig.click(&mut app, &view, ("nav", "conv1", Page::Templates));
    rig.shot(&mut app, &narrow, &out.join("templates-narrow.png"));
    // A new role: where it goes in a project of two workspaces, and starting its template from one of these.
    use agent_settings_conv::location::location_key;
    use agent_settings_conv::roles::{import_template_menu_key, RolePage};
    let second = rig.home.join("backend");
    std::fs::create_dir_all(second.join(".korat/skills/deploy")).unwrap();
    std::fs::write(second.join(".korat/skills/deploy/SKILL.md"), "# Deploy\n\nPuts it online.\n").unwrap();
    let project = app.doc.workspaces.iter_mut().find(|w| w.id == "ws1").expect("seeded");
    project.additional_workspaces.push(model::AttachedWorkspace { machine: None, path: second.to_string_lossy().into_owned() });
    rig.click(&mut app, &view, ("nav", "conv1", Page::Agents));
    rig.click(&mut app, &view, ("agent-role-add", "catalog:conv1:roles"));
    rig.click(&mut app, &view, location_key("agents"));
    rig.shot(&mut app, &view, &out.join("role-location.png"));
    rig.click(&mut app, &view, agent_settings_conv::location::location_row_key("agents", &agent_settings_conv::logic::capability_workspace_key(None, second.to_str().unwrap())));
    rig.click(&mut app, &view, ("nav", "role:new-role", RolePage::Skills));
    rig.shot(&mut app, &view, &out.join("role-skills.png"));
    rig.click(&mut app, &view, ("nav", "role:new-role", RolePage::Template));
    rig.click(&mut app, &view, trigger_key(import_template_menu_key("new-role").as_str()));
    rig.shot(&mut app, &view, &out.join("role-import-menu.png"));
    rig.click(&mut app, &view, agent_ui_common::popover_menu::row_key(import_template_menu_key("new-role").as_str(), "t1"));
    rig.until(&mut app, &view, "the import", |_| fluent::el::rect_of(unit_key(0, "u")).is_some());
    rig.shot(&mut app, &view, &out.join("role-imported.png"));
    rig.click(&mut app, &view, trigger_key(import_template_menu_key("new-role").as_str()));
    rig.click(&mut app, &view, agent_ui_common::popover_menu::row_key(import_template_menu_key("new-role").as_str(), "t2"));
    rig.shot(&mut app, &view, &out.join("role-import-ask.png"));
}

/// The page of the workflows' tools: as offered, with some picked, one of them changed since the model was told of it and
/// one deleted, in the pane's own width too, and in English.
#[test]
#[ignore = "draws pictures"]
fn workflow_tools() {
    use agent_client::workflow_tools::{declared, offer, offered, NodeTool, Offered, ToolParam, ToolSpec, Workflow};
    let out = PathBuf::from(std::env::var("KORAT_SHOTS").expect("KORAT_SHOTS"));
    std::fs::create_dir_all(&out).unwrap();
    let (mut rig, mut app) = Rig::new("shots-workflow-tools");
    select_model(&mut app, provider("p1", "Claude", "anthropic", &[("m1", &["tool_append"])]));
    init_live(&mut app);
    create_conversation(&mut app, "conv1");
    let view = |app: &mut App| -> E { conversation_settings_pane(app).unwrap_or_else(|| div()) };
    let narrow = |app: &mut App| -> E { row().size(1400.0, 1000.0).child(row().size(400.0, 1000.0).child(conversation_settings_pane(app).unwrap_or_else(|| div()))) };
    let tool = |node: u64, id: &str, about: &str, params: &[&str]| NodeTool { node, spec: ToolSpec { id: id.into(), about: about.into(), params: params.iter().map(|p| ToolParam { name: (*p).into(), kind: "text".into(), schema: json!({ "type": "string" }), ..Default::default() }).collect() }, on: true };
    let workflow = |instance: u64, instance_name: &str, id: u64, name: &str, open: bool, tools: Vec<NodeTool>| Workflow { instance, instance_name: instance_name.into(), id, saved: String::new(), name: name.into(), open, tools };
    let all = |changed: bool| {
        let mut poster = vec![tool(3, "make_poster", "按一句话画一张海报，可以给参考图", if changed { &["prompt", "image", "size"] } else { &["prompt", "image"] }), NodeTool { on: false, ..tool(4, "upscale", "放大四倍", &["image"]) }];
        if !changed {
            poster.push(tool(5, "cut_out", "把主体抠出来", &["image"]));
        }
        Offered {
            workflows: vec![workflow(1, "9070 XT", 10, "海报", true, poster), workflow(1, "9070 XT", 11, "模型", true, vec![tool(3, "make_3d", "一张图做成带贴图的 3D 模型（GLB）", &["image"])]), workflow(1, "9070 XT", 12, "旧海报", false, vec![tool(3, "old_poster", "", &["prompt"])]), workflow(2, "无引擎", 20, "配乐", false, vec![tool(5, "make_audio", "给一段文字配乐", &["prompt", "seconds"]), tool(6, "to_midi", "把一段旋律转成 MIDI", &["audio"])])],
            library: Vec::new(),
        }
    };
    offer(all(false));
    rig.click(&mut app, &view, ("nav", "conv1", Page::Workflows));
    rig.shot(&mut app, &view, &out.join("workflow-tools.png"));
    let row = |workflow: usize, node: u64| hash_key(("workflow-tool", "conv1", workflow, node));
    rig.click(&mut app, &view, ("workflow-tools", "conv1", "无引擎/配乐"));
    for (w, n) in [(0, 3), (0, 5), (1, 3), (3, 5)] {
        rig.click(&mut app, &view, row(w, n));
    }
    rig.shot(&mut app, &view, &out.join("workflow-tools-picked.png"));
    app.update_active_conversation(|c| c.settings.workflow_tools = declared(&c.settings.workflow_tools, offered().as_deref()));
    offer(all(true));
    rig.shot(&mut app, &view, &out.join("workflow-tools-gone.png"));
    rig.shot(&mut app, &narrow, &out.join("workflow-tools-narrow.png"));
    rig.click(&mut app, &view, ("nav", "conv1", Page::Overview));
    rig.shot(&mut app, &view, &out.join("workflow-tools-overview.png"));
    agent_client::i18n::set(agent_client::i18n::Lang::EN);
    rig.shot(&mut app, &view, &out.join("workflow-tools-overview-en.png"));
    rig.click(&mut app, &view, ("nav", "conv1", Page::Workflows));
    rig.shot(&mut app, &view, &out.join("workflow-tools-en.png"));
}
