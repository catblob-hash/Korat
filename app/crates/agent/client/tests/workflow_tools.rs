//! The workflows' tools of conversations and presets, against a real host. What the workflows register is said to the whole
//! process, so this is one of its own.

use std::sync::Arc;
use std::time::{Duration, Instant};

use agent_client::model::{ContextItem, Conversation, ConversationPreset};
use agent_client::tool_lock::{with_run_tool_lock, ToolLockRequestContext};
use agent_client::workflow_tools::{names_on, offer, offered, taken_out, NodeTool, Offered, Standing, ToolParam, ToolSpec, Workflow, WorkflowTool};
use agent_client::{App, StartOptions};
use serde_json::json;

fn start() -> App {
    let dir = std::env::temp_dir().join(format!("agent-client-workflow-tools-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let options = StartOptions { identifier: "korat.workflow-tools.test".into(), version: "0.0.0".into(), data_dir: dir, resource_dir: None, wake: Arc::new(|| {}), exit: Arc::new(|_| {}), show_window: Arc::new(|| {}) };
    App::start(options).map_err(|e| format!("{e:?}")).expect("the host starts")
}

fn pump_until(app: &mut App, what: &str, mut done: impl FnMut(&mut App) -> bool) {
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        app.tick();
        if done(app) {
            return;
        }
        assert!(Instant::now() < deadline, "timed out waiting for {what}");
        std::thread::sleep(Duration::from_millis(5));
    }
}

fn spec(id: &str, params: &[&str]) -> ToolSpec {
    let param = |name: &&str| ToolParam { name: (*name).into(), kind: "text".into(), schema: json!({ "type": "string" }), ..Default::default() };
    ToolSpec { id: id.into(), about: String::new(), params: params.iter().map(param).collect() }
}

/// One workflow with two tools of one ID, by its tab and the name it is saved under.
fn workflow(tab: u64, saved: &str, params: &[&str]) -> Offered {
    let tools = [3, 4].map(|node| NodeTool { node, spec: spec("draw", params), on: true }).into();
    Offered { workflows: vec![Workflow { instance: 1, instance_name: "Main".into(), id: tab, saved: saved.into(), name: "Cats".into(), open: true, tools }], library: Vec::new() }
}

fn on(tools: &[WorkflowTool]) -> Vec<(&str, u64)> {
    tools.iter().filter(|t| t.on).map(|t| (t.name.as_str(), t.place.node)).collect()
}

/// A message, a call of each of `tools`, and a message.
fn history(tools: &[&str]) -> Vec<ContextItem> {
    let at = "2026-07-20T00:00:00Z";
    let mut out = vec![json!({ "id": "ctx_first", "kind": "user", "content": "draw", "createdAt": at })];
    for (n, name) in tools.iter().enumerate() {
        out.push(json!({ "id": format!("ctx_call_{n}"), "kind": "tool", "toolName": name, "modelTurnId": format!("turn_{n}"), "input": {}, "result": { "success": true, "output": "1.png", "executedAt": at, "durationMs": 1 }, "createdAt": at }));
    }
    out.push(json!({ "id": "ctx_last", "kind": "user", "content": "again", "createdAt": at }));
    out.into_iter().map(|item| serde_json::from_value(item).unwrap()).collect()
}

/// `conversation` as a request leaves it.
fn ran(conversation: &mut Conversation) {
    let context = ToolLockRequestContext { web_fetch: false, native_searched: false, provider_id: "p".into(), model_id: "m".into(), at: agent_client::doc::now_iso() };
    let own = conversation.settings.enabled_tools.clone();
    conversation.settings = with_run_tool_lock(&conversation.settings, &own, &context).into_owned();
}

#[test]
fn conversations_and_presets_agree_on_the_tools_of_workflows() {
    let mut app = start();
    offer(workflow(7, "", &["prompt"]));
    let project = app.doc.workspaces[0].id.clone();
    let source = app.create_conversation(Default::default()).unwrap();
    let project = app.active_workspace_id().unwrap_or(project);

    // Two tools picked and told to the model, one of them taken out since: `draw_2` is the one that is left.
    app.update_active_conversation(|conversation| {
        let now = offered().unwrap();
        let tools = now.pick(&now.pick(&[], &now.workflows[0], 3), &now.workflows[0], 4);
        conversation.settings.workflow_tools = tools;
        conversation.contexts = history(&["draw", "draw_2"]);
        ran(conversation);
        conversation.settings.workflow_tools = taken_out(&conversation.settings.workflow_tools, "draw");
    });
    let settings = app.find_conversation(&project, &source).unwrap().settings.clone();
    assert_eq!(on(&settings.workflow_tools), [("draw_2", 4)]);

    // A fork has the same calls in it, so it has the same tools, under the same names.
    app.fork_conversation_at(4);
    let forked = app.active_conversation_id().unwrap();
    assert_ne!(forked, source);
    let of_fork = app.find_conversation(&project, &forked).unwrap().settings.clone();
    assert_eq!(of_fork.workflow_tools, settings.workflow_tools);
    pump_until(&mut app, "the forked history", |app| app.find_conversation(&project, &forked).is_some_and(|c| c.contexts.len() == 4));

    // A preset made with the messages keeps the names they call; one made without them has no need to.
    app.select_conversation(&project, &source);
    let made: Arc<std::sync::Mutex<Vec<ConversationPreset>>> = Arc::default();
    for (name, with_messages) in [("with", true), ("without", false)] {
        let (into, before) = (made.clone(), made.lock().unwrap().len());
        app.create_conversation_preset(name, with_messages, move |_, preset| into.lock().unwrap().push(preset.unwrap()));
        pump_until(&mut app, "the preset", |_| made.lock().unwrap().len() > before);
    }
    let [with, without] = <[ConversationPreset; 2]>::try_from(made.lock().unwrap().clone()).unwrap();
    assert!(!with.template_id.is_empty() && without.template_id.is_empty());
    assert_eq!((on(&with.settings.workflow_tools), on(&without.settings.workflow_tools)), (vec![("draw_2", 4)], vec![("draw", 4)]));
    // Saved again from the settings, it still does.
    let again = agent_client::presets::capture_conversation_preset_settings(&settings);
    app.save_conversation_preset(&with.id, again);
    let kept = |app: &App, id: &str| app.doc.presets.conversation_presets.iter().find(|p| p.id == id).unwrap().settings.workflow_tools.clone();
    assert_eq!(kept(&app, &with.id), with.settings.workflow_tools);

    // The workflow is saved, closed, and opened again from the library under another number, its tools changed: every one that
    // was only noted finds it, and the project's remembered settings are nobody's but the user's.
    offer(workflow(7, "cats", &["prompt"]));
    let remembered = app.workspace(&project).unwrap().last_conversation_settings.as_ref().map(|s| names_on(&s.workflow_tools).count());
    app.tick();
    offer(workflow(9, "cats", &["prompt", "size"]));
    app.tick();
    let now = offered().unwrap();
    for id in [&with.id, &without.id] {
        assert_eq!(kept(&app, id).iter().filter(|t| t.on).map(|t| (t.place.workflow, now.standing(t))).collect::<Vec<_>>(), [(9, Standing::Open)]);
    }
    assert_eq!(app.workspace(&project).unwrap().last_conversation_settings.as_ref().map(|s| names_on(&s.workflow_tools).count()), remembered);
    let told = app.find_conversation(&project, &source).unwrap().settings.workflow_tools.clone();
    assert!(told.iter().all(|t| t.place.workflow == 9 && now.standing(t) == Standing::Gone), "found, and not the tool the model was told of");

    // Applied to the conversation that has the old version, a preset brings the one that can be called.
    app.apply_preset_to_active_conversation(&without.id);
    let after = app.find_conversation(&project, &source).unwrap().settings.workflow_tools.clone();
    let live: Vec<&WorkflowTool> = after.iter().filter(|t| t.on).collect();
    assert_eq!(live.len(), 1);
    assert_eq!((live[0].name.as_str(), live[0].spec.params.len(), now.standing(live[0])), ("draw_3", 2, Standing::Open));

    // A preset with its messages replaces the timeline, and the tools are called what those call them.
    let other = app.create_conversation(Default::default()).unwrap();
    app.apply_preset_to_active_conversation(&with.id);
    pump_until(&mut app, "the preset's messages", |app| app.find_conversation(&project, &other).is_some_and(|c| c.contexts.len() == 4));
    assert_eq!(on(&app.find_conversation(&project, &other).unwrap().settings.workflow_tools), [("draw_2", 4)]);
}
