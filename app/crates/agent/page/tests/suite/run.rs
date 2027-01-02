//! A whole run through everything: the composer on screen, the host, the Rust model layer, a socket and back to the timeline.

use agent_client::model::{ContextItem, Conversation};
use agent_client::prelude::*;
use serde_json::Value;

use crate::mock::{serve, Mock};
use crate::rig::*;

pub fn with_provider(rig: &mut Rig, app: &mut App) -> Mock {
    let _ = rig;
    let mock = serve(0);
    // A loopback address needs no key, which keeps this out of the machine's credential store.
    let provider = serde_json::from_value(json!({
        "id": "mock", "name": "Mock", "enabled": true, "family": "openai_chat", "baseUrl": mock.address,
        "models": [{ "id": "mock-model", "name": "", "group": "", "capabilities": [], "reasoningContent": "plaintext" }], "activeModelId": "mock-model"
    }))
    .unwrap();
    app.update_document(move |doc| {
        doc.assets.api_providers.push(provider);
        doc.global_settings.active_provider_id = Some("mock".to_owned());
    });
    mock
}

fn stored(app: &mut App, id: &str) -> Conversation {
    let value = app.host.invoke_blocking("load_conversation", json!({ "conversationId": id })).expect("load_conversation");
    serde_json::from_value::<Option<Conversation>>(value).unwrap().expect("the host has it")
}

fn send(rig: &mut Rig, app: &mut App, message: &str) {
    rig.click(app, agent_ui_composer::editor::textarea_key());
    rig.type_text(app, message);
    rig.click(app, agent_ui_composer::send_button_key());
}

fn tool_names(mock: &Mock) -> Vec<String> {
    let requests = mock.requests.lock().unwrap();
    let Some(first) = requests.iter().find(|body| body["tools"].is_array()) else { return Vec::new() };
    first["tools"].as_array().unwrap().iter().filter_map(|tool: &Value| tool["function"]["name"].as_str().map(str::to_owned)).collect()
}

/// A new task with these tools, on the mock, with the composer on screen.
fn new_task(rig: &mut Rig, app: &mut App, tools: &[&str]) -> Mock {
    let mock = with_provider(rig, app);
    rig.frames(app, 4);
    rig.click(app, ("workspace-new-task", "ws1"));
    rig.frames(app, 4);
    let names: Vec<String> = tools.iter().map(|name| (*name).to_owned()).collect();
    if !names.is_empty() {
        app.update_active_conversation_settings(move |settings| settings.enabled_tools.extend(names));
    }
    rig.frames(app, 2);
    mock
}

fn asked(rig: &mut Rig, app: &mut App, mock: &Mock, times: usize) -> String {
    rig.until(app, "the model to be asked", |_| mock.requests.lock().unwrap().len() >= times);
    app.active_conversation_id().expect("the send made a conversation")
}

fn replies_of(conversation: &Conversation) -> Vec<String> {
    conversation.contexts.iter().filter_map(|c| if let ContextItem::Assistant { content, .. } = c { Some(content.clone()) } else { None }).collect()
}

fn users_of(conversation: &Conversation) -> Vec<String> {
    conversation.contexts.iter().filter_map(|c| if let ContextItem::User { content, .. } = c { Some(content.clone()) } else { None }).collect()
}

fn finished(rig: &mut Rig, app: &mut App, id: &str, what: &str) {
    let id = id.to_owned();
    rig.until(app, what, move |app| !app.model_run_is_active(&id) && app.active_tool_prompt(&id).is_none());
}

#[test]
fn a_message_typed_in_the_composer_comes_back_on_the_timeline_and_on_disk() {
    let (mut rig, mut app) = Rig::new("run-send");
    let mock = new_task(&mut rig, &mut app, &[]);
    send(&mut rig, &mut app, "hello there");
    let id = asked(&mut rig, &mut app, &mock, 1);
    let check = id.clone();
    rig.until(&mut app, "the reply", move |app| !app.model_run_is_active(&check) && app.conversation(&check).is_some_and(|c| !replies_of(&c).is_empty()));
    eprintln!("tools in the catalogue: {:?}", app.doc.tools.iter().map(|tool| tool.name.clone()).collect::<Vec<_>>());
    eprintln!("tools offered: {:?}", tool_names(&mock));
    let saved = stored(&mut app, &id);
    assert_eq!(users_of(&saved), ["hello there"]);
    assert!(replies_of(&saved).iter().any(|reply| reply.contains("# Result")), "{:?}", saved.contexts);
    // What the timeline drew from it, and it came through the host's own conversion: the model saw the words typed here.
    let last = mock.requests.lock().unwrap().iter().find(|body| body["tools"].is_array()).cloned().unwrap();
    assert!(last["messages"].to_string().contains("hello there"));
}

#[test]
fn a_tool_call_runs_and_its_result_goes_back_to_the_model() {
    let (mut rig, mut app) = Rig::new("run-read");
    std::fs::write(rig.project.join("README.md"), "the words in the file\n").unwrap();
    let mock = new_task(&mut rig, &mut app, &[]);
    send(&mut rig, &mut app, "[read] please");
    let id = asked(&mut rig, &mut app, &mock, 1);
    let check = id.clone();
    rig.until(&mut app, "the answer after the tool", move |app| app.conversation(&check).is_some_and(|c| replies_of(&c).iter().any(|reply| reply.contains("The tool said"))));
    finished(&mut rig, &mut app, &id, "the run to end");
    let saved = stored(&mut app, &id);
    let tool = saved.contexts.iter().find(|c| matches!(c, ContextItem::Tool { .. })).expect("the call is on the timeline");
    assert!(serde_json::to_string(tool).unwrap().contains("the words in the file"), "{tool:?}");
    assert!(mock.requests.lock().unwrap().iter().any(|body| body["messages"].to_string().contains("the words in the file")));
}

#[test]
fn a_dangerous_tool_waits_for_approval_and_a_click_lets_it_run() {
    let (mut rig, mut app) = Rig::new("run-approve");
    let mock = new_task(&mut rig, &mut app, &["write"]);
    send(&mut rig, &mut app, "[write] please");
    let id = asked(&mut rig, &mut app, &mock, 1);
    let check = id.clone();
    rig.until(&mut app, "the approval card", move |app| app.active_tool_prompt(&check).is_some());
    let prompt = app.active_tool_prompt(&id).unwrap().0;
    assert!(!rig.project.join("written.txt").exists(), "nothing runs before the click");
    rig.click(&mut app, agent_ui_composer::approval_dock::allow_key(&prompt.prompt_id));
    finished(&mut rig, &mut app, &id, "the run to end");
    assert_eq!(std::fs::read_to_string(rig.project.join("written.txt")).unwrap(), "from the model\n");
}

#[test]
fn a_denied_tool_does_not_run_and_the_model_hears_so() {
    let (mut rig, mut app) = Rig::new("run-deny");
    let mock = new_task(&mut rig, &mut app, &["write"]);
    send(&mut rig, &mut app, "[write] please");
    let id = asked(&mut rig, &mut app, &mock, 1);
    let check = id.clone();
    rig.until(&mut app, "the approval card", move |app| app.active_tool_prompt(&check).is_some());
    let prompt = app.active_tool_prompt(&id).unwrap().0;
    rig.click(&mut app, agent_ui_composer::approval_dock::deny_key(&prompt.prompt_id));
    finished(&mut rig, &mut app, &id, "the run to end");
    assert!(!rig.project.join("written.txt").exists());
}

#[test]
fn a_question_is_answered_on_its_card_and_the_answer_reaches_the_model() {
    let (mut rig, mut app) = Rig::new("run-ask");
    let mock = new_task(&mut rig, &mut app, &["ask_user"]);
    send(&mut rig, &mut app, "[ask] please");
    let id = asked(&mut rig, &mut app, &mock, 1);
    let check = id.clone();
    rig.until(&mut app, "the question", move |app| app.active_tool_prompt(&check).is_some());
    let prompt = app.active_tool_prompt(&id).unwrap().0;
    use agent_ui_composer::question_dock::{row_key, submit_key};
    rig.click(&mut app, row_key(&prompt.prompt_id, 0, 0));
    rig.frames(&mut app, 4);
    if fluent::el::rect_of(submit_key(&prompt.prompt_id)).is_some() {
        rig.click(&mut app, submit_key(&prompt.prompt_id));
    }
    finished(&mut rig, &mut app, &id, "the run to end");
    assert!(mock.requests.lock().unwrap().iter().any(|body| body["messages"].to_string().contains("Left")), "the answer went back");
}

/// Enter on a card that has only just taken the keyboard answers nothing, however close the pointer mark is; the arrows and Enter do.
#[test]
fn a_question_is_answered_from_the_keyboard_and_not_by_an_enter_already_on_its_way() {
    let (mut rig, mut app) = Rig::new("run-ask-keys");
    let mock = new_task(&mut rig, &mut app, &["ask_user"]);
    send(&mut rig, &mut app, "[ask] please");
    let id = asked(&mut rig, &mut app, &mock, 1);
    let check = id.clone();
    rig.until(&mut app, "the question", move |app| app.active_tool_prompt(&check).is_some());
    let prompt = app.active_tool_prompt(&id).unwrap().0;
    rig.frames(&mut app, 4);
    let enter = KeyPress { key: Key::Enter, shift: false, cmd: false, alt: false, ctrl: false };
    rig.key(&mut app, enter);
    rig.frames(&mut app, 10);
    assert!(app.active_tool_prompt(&id).is_some(), "the card still waits");
    assert!(!agent_ui_composer::question_dock::dock_state(&mut app, &prompt.prompt_id).unwrap().responded);
    rig.key(&mut app, KeyPress { key: Key::Down, ..enter });
    rig.frames(&mut app, 2);
    rig.key(&mut app, enter);
    finished(&mut rig, &mut app, &id, "the run to end");
    let saved = stored(&mut app, &id);
    let Some(ContextItem::Tool { input, .. }) = saved.contexts.iter().find(|c| matches!(c, ContextItem::Tool { .. })) else { panic!("the call is on the timeline") };
    assert_eq!(input["answers"]["Which one?"], "Right", "the row the arrows moved to, not the first");
}

/// A call the host refused reads as failed on its row and opens to the arguments and the error, and its raw data is the same call.
#[test]
fn a_denied_call_reads_as_failed_on_its_row_and_opens_to_what_it_was_asked_and_answered() {
    let (mut rig, mut app) = Rig::new("run-deny-card");
    let mock = new_task(&mut rig, &mut app, &["write"]);
    send(&mut rig, &mut app, "[write] please");
    let id = asked(&mut rig, &mut app, &mock, 1);
    let check = id.clone();
    rig.until(&mut app, "the approval card", move |app| app.active_tool_prompt(&check).is_some());
    let prompt = app.active_tool_prompt(&id).unwrap().0;
    rig.click(&mut app, agent_ui_composer::approval_dock::deny_key(&prompt.prompt_id));
    finished(&mut rig, &mut app, &id, "the run to end");
    let saved = stored(&mut app, &id);
    let card = saved.contexts.iter().find(|c| matches!(c, ContextItem::Tool { .. })).expect("the call is on the timeline");
    let item = agent_ui_chat::item::Item::settled(card);
    let tool = item.tool().expect("a tool card");
    assert!(!tool.result.success);
    let presentation = agent_ui_chat::tool_view::get_tool_presentation_in(&tool, None, agent_client::i18n::Lang::EN, None, None);
    assert!(presentation.title.starts_with("Failed to write file: "), "the phrase, then why: {}", presentation.title);
    assert_eq!(presentation.target.as_deref(), Some("written.txt"));
    assert!(presentation.subject.is_none(), "a file it never wrote is not a link");
    let detail = agent_ui_chat::tool_view::tool_detail_model_in(&tool, None, agent_client::i18n::Lang::EN);
    let card = detail.kv().expect("the shared card, not a diff of nothing");
    assert_eq!(card.get("path"), Some("written.txt"));
    assert_eq!(card.result.as_deref(), Some(tool.result.output.as_str()));
    let raw = agent_ui_chat::tool_view::raw_data_text(&tool);
    assert!(raw.starts_with("{\n  \"tool\": \"write\""), "{raw}");
}

#[test]
fn stop_ends_a_live_run_and_the_conversation_stays_usable() {
    let (mut rig, mut app) = Rig::new("run-stop");
    let mock = new_task(&mut rig, &mut app, &[]);
    mock.hold.store(true, std::sync::atomic::Ordering::SeqCst);
    send(&mut rig, &mut app, "[slow] take your time");
    let id = asked(&mut rig, &mut app, &mock, 1);
    let check = id.clone();
    rig.until(&mut app, "the run to be live", move |app| app.model_run_is_active(&check));
    rig.frames(&mut app, 10);
    rig.click(&mut app, agent_ui_composer::send_button_key());
    let check = id.clone();
    rig.until(&mut app, "the stop to settle", move |app| !app.model_run_is_active(&check));
    mock.hold.store(false, std::sync::atomic::Ordering::SeqCst);
    // The same box sends again.
    send(&mut rig, &mut app, "again");
    let check = id.clone();
    rig.until(&mut app, "the second reply", move |app| !app.model_run_is_active(&check) && app.conversation(&check).is_some_and(|c| replies_of(&c).iter().any(|reply| reply.contains("# Result"))));
    assert!(users_of(&stored(&mut app, &id)).iter().any(|said| said == "again"));
}

/// The command was cut, not undone: its row stays, and the model hears that it was stopped and what it had printed.
#[test]
fn a_command_running_when_the_run_is_stopped_stays_on_the_timeline_and_in_the_history() {
    let (mut rig, mut app) = Rig::new("run-stop-command");
    let mock = new_task(&mut rig, &mut app, &["bash"]);
    app.update_active_conversation_settings(|settings| settings.security_level = agent_client::model::SecurityLevel::FullAccess);
    send(&mut rig, &mut app, "[long] please");
    let id = asked(&mut rig, &mut app, &mock, 1);
    let started = rig.project.join("started.txt");
    rig.until(&mut app, "the command to start", move |_| started.exists());
    app.cancel_run(&id, |_, _| {});
    finished(&mut rig, &mut app, &id, "the run to stop");
    let calls = |c: &Conversation| c.contexts.iter().filter_map(|c| if let ContextItem::Tool { result, .. } = c { Some(result.output.clone()) } else { None }).collect::<Vec<_>>();
    let cut = calls(&stored(&mut app, &id));
    assert_eq!(cut.len(), 2, "{cut:?}");
    assert!(cut[0].starts_with("<error>Command was aborted before completion</error>") && cut[0].contains("begun"), "{cut:?}");
    assert_eq!(cut[1], "[Request interrupted by user for tool use]", "the call that never started");
    assert_eq!(calls(&app.conversation(&id).unwrap()), cut);
    let before = mock.requests.lock().unwrap().len();
    send(&mut rig, &mut app, "again");
    asked(&mut rig, &mut app, &mock, before + 1);
    let said = mock.requests.lock().unwrap().last().unwrap()["messages"].clone();
    assert!(said.to_string().contains("aborted before completion") && said.to_string().contains("begun"), "{said}");
    let id = id.clone();
    finished(&mut rig, &mut app, &id, "the second run to end");
}

/// The card of a workflow keeps the script's fingerprint and not the script. The client once wrote the script back onto
/// it, the host refused the card, and with it every later save: no message went out until the workflow was over.
#[test]
fn a_message_goes_out_while_a_workflow_runs_in_the_background() {
    let (mut rig, mut app) = Rig::new("run-workflow");
    let mock = new_task(&mut rig, &mut app, &["workflow"]);
    app.update_active_conversation_settings(|settings| settings.security_level = agent_client::model::SecurityLevel::FullAccess);
    mock.hold.store(true, std::sync::atomic::Ordering::SeqCst);
    send(&mut rig, &mut app, "[flow] please");
    let id = asked(&mut rig, &mut app, &mock, 3);
    finished(&mut rig, &mut app, &id, "the first run to end");
    let card = |c: &Conversation| c.contexts.iter().find(|c| matches!(c, ContextItem::Tool { tool_name, .. } if tool_name == "workflow")).cloned().expect("the workflow's card");
    let (held, kept) = (card(&app.conversation(&id).unwrap()), card(&stored(&mut app, &id)));
    assert_eq!(held, kept, "one card, the host's");
    send(&mut rig, &mut app, "meanwhile");
    asked(&mut rig, &mut app, &mock, 4);
    finished(&mut rig, &mut app, &id, "the second run to end");
    assert_eq!(users_of(&stored(&mut app, &id)), ["[flow] please", "meanwhile"]);
    mock.hold.store(false, std::sync::atomic::Ordering::SeqCst);
}

/// A child given the conversation starts from it, and its answer comes back.
#[test]
fn a_child_agent_can_be_given_the_conversation() {
    let (mut rig, mut app) = Rig::new("run-spawn");
    let mock = new_task(&mut rig, &mut app, &["agent_spawn"]);
    app.update_active_conversation_settings(|settings| {
        settings.security_level = agent_client::model::SecurityLevel::FullAccess;
        settings.allow_roleless_subagents = true;
    });
    send(&mut rig, &mut app, "[spawn] please");
    // The call, its result, the child's own request, and the turn its answer wakes.
    let id = asked(&mut rig, &mut app, &mock, 4);
    finished(&mut rig, &mut app, &id, "the last run to end");
    let requests = mock.requests.lock().unwrap().clone();
    assert!(requests.iter().any(|body| { let sent = body["messages"].to_string(); sent.contains("[spawn] please") && sent.contains("Look around.") && !sent.contains("agent_spawn") }), "the child reads the conversation it was given");
    assert!(requests.iter().any(|body| body["messages"].to_string().contains("task-notification")), "its answer is delivered");
}

/// A reply that breaks off reads as a whole one, unless it says so.
#[test]
fn a_reply_that_was_cut_says_why() {
    for (asks, why) in [("[filtered] please", "The reply is cut off: the provider's safety filter ended it."), ("[cut] please", "The reply is cut off: the model reached its output or context limit.")] {
        let (mut rig, mut app) = Rig::new("run-cut");
        let mock = new_task(&mut rig, &mut app, &[]);
        send(&mut rig, &mut app, asks);
        let id = asked(&mut rig, &mut app, &mock, 1);
        finished(&mut rig, &mut app, &id, "the run to end");
        rig.frames(&mut app, 6);
        let turn = app.conversation_turns(&id).pop().expect("the turn");
        assert_eq!(turn.error.map(|error| error.message).as_deref(), Some(why), "{asks}");
        assert!(rig.exists(&mut app, ("tl-turn-error", turn.id.as_str())), "{asks}");
    }
}

#[test]
fn a_message_sent_during_a_run_waits_its_turn() {
    let (mut rig, mut app) = Rig::new("run-queue");
    let mock = new_task(&mut rig, &mut app, &[]);
    mock.hold.store(true, std::sync::atomic::Ordering::SeqCst);
    send(&mut rig, &mut app, "[slow] first");
    let id = asked(&mut rig, &mut app, &mock, 1);
    let check = id.clone();
    rig.until(&mut app, "the run to be live", move |app| app.model_run_is_active(&check));
    rig.frames(&mut app, 6);
    send(&mut rig, &mut app, "second");
    let check = id.clone();
    rig.until(&mut app, "the queue", move |app| app.conversation(&check).is_some_and(|c| c.queued_messages.len() == 1));
    mock.hold.store(false, std::sync::atomic::Ordering::SeqCst);
    let check = id.clone();
    rig.until(&mut app, "both turns", move |app| !app.model_run_is_active(&check) && app.conversation(&check).is_some_and(|c| users_of(&c).len() == 2 && c.queued_messages.is_empty() && replies_of(&c).len() == 2));
    assert_eq!(users_of(&stored(&mut app, &id)), ["[slow] first", "second"]);
}

#[test]
fn a_provider_error_is_shown_and_the_run_ends() {
    let (mut rig, mut app) = Rig::new("run-fail");
    let mock = new_task(&mut rig, &mut app, &[]);
    send(&mut rig, &mut app, "[fail] now");
    let id = asked(&mut rig, &mut app, &mock, 1);
    let check = id.clone();
    rig.until(&mut app, "the error", move |app| app.model_run_error(&check).is_some());
    let error = app.model_run_error(&id).unwrap();
    assert!(format!("{error:?}").contains("the mock was told to fail"), "{error:?}");
    assert!(!app.model_run_is_active(&id));
}

#[test]
fn a_conversation_survives_quitting_and_opens_again_with_its_reply() {
    let (mut rig, mut app) = Rig::new("run-restart");
    let mock = new_task(&mut rig, &mut app, &[]);
    send(&mut rig, &mut app, "keep this");
    let id = asked(&mut rig, &mut app, &mock, 1);
    let check = id.clone();
    rig.until(&mut app, "the reply", move |app| !app.model_run_is_active(&check) && app.conversation(&check).is_some_and(|c| !replies_of(&c).is_empty()));
    let mut app = rig.restart(app);
    rig.frames(&mut app, 8);
    rig.click(&mut app, ("conversation-main", id.as_str()));
    let check = id.clone();
    rig.until(&mut app, "the body to load", move |app| app.conversation(&check).is_some_and(|c| !c.contexts.is_empty()));
    let conversation = app.conversation(&id).unwrap();
    assert_eq!(users_of(&conversation), ["keep this"]);
    assert!(replies_of(&conversation).iter().any(|reply| reply.contains("# Result")));
    app.host.finalize();
}

/// Edits reach the host a moment after they are made; quitting inside that moment must not lose one.
#[test]
fn what_was_changed_just_before_quitting_is_there_afterwards() {
    let (mut rig, mut app) = Rig::new("run-leave");
    let mock = new_task(&mut rig, &mut app, &[]);
    send(&mut rig, &mut app, "keep this");
    let id = asked(&mut rig, &mut app, &mock, 1);
    finished(&mut rig, &mut app, &id, "the run to end");
    app.update_active_conversation_settings(|settings| settings.enabled_tools = vec!["ls".to_owned()]);
    app.update_document(|doc| doc.workspaces[0].name = "renamed".to_owned());
    let mut app = rig.restart(app);
    assert_eq!(stored(&mut app, &id).settings.enabled_tools, ["ls"]);
    assert_eq!(app.doc.workspaces[0].name, "renamed");
    app.host.finalize();
}

/// Two exchanges in a task: a message to come back to, with one before it.
fn two_exchanges(rig: &mut Rig, app: &mut App, mock: &Mock) -> String {
    send(rig, app, "first");
    let id = asked(rig, app, mock, 1);
    let check = id.clone();
    rig.until(app, "the first reply", move |app| !app.model_run_is_active(&check) && app.conversation(&check).is_some_and(|c| !replies_of(&c).is_empty()));
    send(rig, app, "second");
    let check = id.clone();
    rig.until(app, "the second reply", move |app| !app.model_run_is_active(&check) && app.conversation(&check).is_some_and(|c| replies_of(&c).len() == 2));
    id
}

#[test]
fn branching_from_a_message_carries_what_came_before_and_puts_it_back_in_the_box() {
    let (mut rig, mut app) = Rig::new("run-branch");
    let mock = new_task(&mut rig, &mut app, &[]);
    let source = two_exchanges(&mut rig, &mut app, &mock);
    let second = app.conversation(&source).unwrap().contexts.iter().find(|c| matches!(c, ContextItem::User { content, .. } if content == "second")).cloned().unwrap();
    app.branch_from_user_context(&second);
    let check = source.clone();
    rig.until(&mut app, "the new conversation", move |app| app.active_conversation_id().is_some_and(|id| id != check) && app.active_conversation_id().and_then(|id| app.conversation(&id)).is_some_and(|c| users_of(&c) == ["first"]));
    let branch = app.active_conversation_id().unwrap();
    assert_eq!(app.composer_draft(&branch), "second", "the branched message waits to be edited");
    assert_eq!(users_of(&app.conversation(&source).unwrap()), ["first", "second"], "the source keeps its own");
    // The box has the caret, and sending goes on from what was carried over.
    rig.frames(&mut app, 2);
    rig.click(&mut app, agent_ui_composer::send_button_key());
    let check = branch.clone();
    rig.until(&mut app, "the branch's reply", move |app| !app.model_run_is_active(&check) && app.conversation(&check).is_some_and(|c| replies_of(&c).len() == 2));
    assert_eq!(users_of(&stored(&mut app, &branch)), ["first", "second"]);
    let last = mock.requests.lock().unwrap().last().cloned().unwrap();
    assert!(last["messages"].to_string().contains("first"), "the model saw the history");
}

#[test]
fn forking_takes_the_timeline_through_that_point_into_a_conversation_of_its_own() {
    let (mut rig, mut app) = Rig::new("run-fork");
    let mock = new_task(&mut rig, &mut app, &[]);
    let source = two_exchanges(&mut rig, &mut app, &mock);
    let through = app.conversation(&source).unwrap().contexts.iter().position(|c| matches!(c, ContextItem::User { content, .. } if content == "second")).unwrap();
    app.fork_conversation_at(through);
    let check = source.clone();
    rig.until(&mut app, "the fork", move |app| app.active_conversation_id().is_some_and(|id| id != check) && app.active_conversation_id().and_then(|id| app.conversation(&id)).is_some_and(|c| users_of(&c) == ["first"]));
    assert_eq!(users_of(&app.conversation(&source).unwrap()), ["first", "second"]);
}

/// Sends `message`, waits for the run it starts to end, and gives back the conversation and the last request of that run.
fn exchange(rig: &mut Rig, app: &mut App, mock: &Mock, message: &str) -> (String, Value) {
    let turns = |mock: &Mock| mock.requests.lock().unwrap().iter().filter(|body| body["tools"].is_array()).count();
    let before = turns(mock);
    send(rig, app, message);
    rig.until(app, "the model to be asked", |_| turns(mock) > before);
    let id = app.active_conversation_id().expect("the send made a conversation");
    finished(rig, app, &id, "the run to end");
    let last = mock.requests.lock().unwrap().iter().rev().find(|body| body["tools"].is_array()).cloned().unwrap();
    (id, last)
}

fn offers(body: &Value, tool: &str) -> bool {
    body["tools"].as_array().unwrap().iter().any(|entry| entry["function"]["name"] == tool)
}

/// Flips a tool's switch, once, and waits until the host has it: also when a run ends in that moment and what it wrote
/// is read back.
fn set_tool(rig: &mut Rig, app: &mut App, id: &str, tool: &'static str, on: bool) {
    app.update_active_conversation_settings(move |settings| {
        settings.enabled_tools.retain(|name| name != tool);
        if on {
            settings.enabled_tools.push(tool.to_owned());
        }
    });
    let id = id.to_owned();
    rig.until(app, "the switch to reach the host", move |app| {
        let holds = |settings: &agent_client::model::ConversationSettings| settings.enabled_tools.iter().any(|name| name == tool) == on;
        assert!(app.conversation(&id).is_some_and(|c| holds(&c.settings)), "the switch moved back by itself");
        holds(&stored(app, &id).settings)
    });
}

/// The window goes on being used while the model answers. Every switch moved and name given holds from the moment it is made,
/// whatever the host writes and sends back meanwhile, and in the end the window shows the conversation the host has.
#[test]
fn edits_made_all_through_runs_hold_and_the_window_ends_on_what_the_host_has() {
    let (mut rig, mut app) = Rig::new("run-edits-throughout");
    std::fs::write(rig.project.join("README.md"), "the words in the file\n").unwrap();
    let mock = new_task(&mut rig, &mut app, &[]);
    send(&mut rig, &mut app, "[read] first");
    let id = asked(&mut rig, &mut app, &mock, 1);
    finished(&mut rig, &mut app, &id, "the first run");
    let mut edits = 0;
    for round in 1..=4 {
        send(&mut rig, &mut app, &format!("[read] round {round}"));
        let (mut ran, mut after) = (false, 0);
        while !ran || after < 40 {
            rig.frame(&mut app);
            let conversation = app.conversation(&id).unwrap();
            if edits > 0 {
                assert_eq!(conversation.title, format!("name {edits}"), "an edit was taken back");
                assert_eq!(conversation.settings.enabled_tools.iter().any(|name| name == "grep"), edits % 2 == 1, "a switch moved back by itself");
            }
            edits += 1;
            app.update_conversation("ws1", &id, |conversation| {
                conversation.title = format!("name {edits}");
                conversation.settings.enabled_tools.retain(|name| name != "grep");
                if edits % 2 == 1 {
                    conversation.settings.enabled_tools.push("grep".to_owned());
                }
            });
            if app.model_run_is_active(&id) {
                (ran, after) = (true, 0);
            } else {
                after += 1;
            }
            // Now and then a pause, for some of them to leave in the middle of the run.
            std::thread::sleep(std::time::Duration::from_millis(if edits % 9 == 0 { 260 } else { 3 }));
        }
    }
    let settled = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let done = settled.clone();
    app.flush_conversation_sync(move |_| done.store(true, std::sync::atomic::Ordering::SeqCst));
    rig.until(&mut app, "every edit to be stored", move |_| settled.load(std::sync::atomic::Ordering::SeqCst));
    let saved = stored(&mut app, &id);
    assert_eq!(saved.title, format!("name {edits}"));
    assert_eq!(users_of(&saved).len(), 5);
    assert_eq!(&saved, app.conversation(&id).unwrap());
}

/// The cards registering `tool`.
fn registrations(conversation: &Conversation, tool: &str) -> Vec<String> {
    conversation.contexts.iter().filter(|c| matches!(c, ContextItem::System { tools_added, .. } if tools_added.iter().any(|name| name == tool))).map(|c| c.id().to_owned()).collect()
}

#[test]
fn a_tool_turned_off_leaves_what_the_model_is_shown_and_comes_back_without_being_appended() {
    let (mut rig, mut app) = Rig::new("run-tool-closed");
    std::fs::write(rig.project.join("README.md"), "the words in the file\n").unwrap();
    let mock = new_task(&mut rig, &mut app, &[]);
    let (id, body) = exchange(&mut rig, &mut app, &mock, "[read] please");
    assert!(body["messages"].to_string().contains("call_read"), "{body}");

    set_tool(&mut rig, &mut app, &id, "read", false);
    let (_, body) = exchange(&mut rig, &mut app, &mock, "and now");
    assert!(!offers(&body, "read"));
    assert!(!body["messages"].to_string().contains("call_read"), "{}", body["messages"]);
    let card = |conversation: &Conversation| conversation.contexts.iter().any(|c| matches!(c, ContextItem::Tool { tool_name, .. } if tool_name == "read"));
    assert!(card(&stored(&mut app, &id)), "the transcript keeps the call");

    set_tool(&mut rig, &mut app, &id, "read", true);
    let (_, body) = exchange(&mut rig, &mut app, &mock, "and again");
    assert!(offers(&body, "read"));
    assert!(body["messages"].to_string().contains("call_read"), "{}", body["messages"]);
    let saved = stored(&mut app, &id);
    assert!(card(&saved));
    assert!(registrations(&saved, "read").is_empty(), "its calls came back; it was not appended: {:?}", saved.contexts);
}

#[test]
fn a_tool_appended_again_keeps_one_registration_on_disk_and_on_screen() {
    let (mut rig, mut app) = Rig::new("run-tool-again");
    let mock = new_task(&mut rig, &mut app, &[]);
    app.update_active_conversation_settings(|settings| settings.enabled_tools.retain(|name| name != "grep"));
    rig.frames(&mut app, 2);
    let (id, body) = exchange(&mut rig, &mut app, &mock, "one");
    assert!(!offers(&body, "grep"));

    set_tool(&mut rig, &mut app, &id, "grep", true);
    let (_, body) = exchange(&mut rig, &mut app, &mock, "two");
    assert!(offers(&body, "grep"));
    let first = registrations(&stored(&mut app, &id), "grep");
    assert_eq!(first.len(), 1, "with no call of it, it was appended");

    set_tool(&mut rig, &mut app, &id, "grep", false);
    let (_, body) = exchange(&mut rig, &mut app, &mock, "three");
    assert!(!offers(&body, "grep"));
    assert_eq!(registrations(&stored(&mut app, &id), "grep"), first, "turning it off leaves the transcript alone");

    set_tool(&mut rig, &mut app, &id, "grep", true);
    let (_, body) = exchange(&mut rig, &mut app, &mock, "four");
    assert!(offers(&body, "grep"));
    let last = registrations(&stored(&mut app, &id), "grep");
    assert_eq!(last.len(), 1, "the old registration is gone from the store");
    assert_ne!(last, first);
    let check = id.clone();
    let expected = last.clone();
    rig.until(&mut app, "the read model to follow the store", move |app| app.conversation(&check).is_some_and(|c| registrations(&c, "grep") == expected));
}
