//! States to draw for a picture, from `--scene NAME`: every dialog and pane arrangement, reachable headless.

use agent_client::model::RunTarget;
use agent_client::prelude::*;

use crate::actions::{open_pane, show_tasks};
use crate::state::{shell, ConfirmationRequest, RemoteWorkspacePicker, SshHostKey, SshPrompt, SshPromptKind};

pub const SCENES: &[&str] = &["landing", "chat", "long", "stream", "panel", "history", "panes", "tabs", "terminal", "solo", "page", "tasks", "search", "confirm", "new-project", "edit-project", "ssh-hostkey", "ssh-secret", "ssh-confirm", "remote-picker", "path-choice", "machine", "ssh-machine", "korat-machine", "add-machine", "add-machine-advanced", "add-machine-new", "add-machine-locked", "add-machine-off", "settings", "providers", "permissions"];

/// Conversations to draw, in the document's first project: made through the host, as a stored one would have been.
fn ensure_demo(app: &mut App) {
    let Some(workspace) = app.doc.workspaces.first().map(|workspace| workspace.id.clone()) else { return };
    if !app.doc.workspaces[0].conversations.is_empty() || app.doc.presets.conversation_presets.is_empty() {
        if let Some(id) = app.doc.workspaces[0].conversations.first().map(|conversation| conversation.id.clone()) {
            app.set_active(Some(&workspace), Some(&id));
        }
        return;
    }
    let preset = app.doc.presets.conversation_presets[0].clone();
    let Ok(settings) = serde_json::from_value::<agent_client::model::ConversationSettings>(json!({ "enabledTools": [] })) else { return };
    let settings = agent_client::presets::apply_conversation_preset_settings(&settings, &preset.settings, &agent_client::reach::Reach::default());
    let mut last = None;
    for (id, title, user, reply) in [("scene-3", "Write the release notes", "Draft the notes for this week.", "Here is a first pass."), ("scene-2", "Fix the flaky upload test", "It times out on CI once in ten runs.", "The retry never resets its deadline."), ("scene-1", "Port the sidebar to Rust", "Start with the status marks.", "The mark is a template image with four states.")] {
        let contexts = json!([{ "kind": "user", "id": format!("{id}-u"), "content": user, "createdAt": "2026-11-01T00:00:00.000Z" }, { "kind": "assistant", "id": format!("{id}-a"), "content": reply, "createdAt": "2026-11-01T00:00:01.000Z" }]);
        let conversation = json!({ "id": id, "title": title, "createdAt": "2026-11-01T00:00:00.000Z", "updatedAt": "2026-11-01T00:00:00.000Z", "settings": settings, "contexts": contexts, "presetId": preset.id });
        let Ok(created) = app.host.invoke_blocking("create_conversation", json!({ "workspaceId": workspace, "conversation": conversation })) else { continue };
        let Ok(created) = serde_json::from_value::<agent_client::model::Conversation>(created) else { continue };
        let target = workspace.clone();
        last = Some(created.id.clone());
        app.update_document(move |doc| {
            if let Some(entry) = doc.workspaces.iter_mut().find(|entry| entry.id == target) {
                entry.conversations.insert(0, created.into());
            }
        });
    }
    if let Some(id) = last {
        app.set_active(Some(&workspace), Some(&id));
    }
}

/// What an answer is made of, on the conversation in view: thought, tools, a list, a table and code. Only drawn, never saved.
fn long_answer(app: &mut App) {
    let at = "2026-11-01T00:00:00.000Z";
    let tool = |id: &str, name: &str, input: serde_json::Value, output: &str| json!({ "kind": "tool", "id": id, "toolName": name, "round": 1, "input": input, "result": { "success": true, "output": output, "executedAt": at, "durationMs": 120 }, "createdAt": at });
    let answer = "The deadline is set **once**, before the loop, so a retry starts with whatever the first try left of it.\n\n- `send` gets `deadline`, not a fresh one\n- the third try has about 40 ms\n\n```rust\nfn upload(file: &Path, tries: u32) -> Result<()> {\n    for n in 0..tries {\n        let deadline = Instant::now() + LIMIT; // was above the loop\n        if send(file, deadline).is_ok() {\n            return Ok(());\n        }\n        warn!(\"try {n} failed\");\n    }\n    bail!(\"gave up\")\n}\n```\n\n| Run | Before | After |\n| --- | --- | --- |\n| 1 | 12 s | 11 s |\n| 2 | failed | 14 s |\n\n> Nothing else in the suite reads that deadline.";
    let contexts = json!([
        { "kind": "user", "id": "chat-1", "content": "The upload test fails on CI once in ten runs. Why?", "createdAt": at },
        { "kind": "reasoning", "id": "chat-2", "content": "The retry loop is the first suspect.", "round": 1, "durationMs": 4200, "tokens": 310, "createdAt": at },
        tool("chat-3", "grep", json!({ "pattern": "deadline", "path": "src" }), "src/upload.rs:41: let deadline = Instant::now() + LIMIT;"),
        tool("chat-4", "read_file", json!({ "path": "src/upload.rs" }), "41  let deadline = Instant::now() + LIMIT;"),
        { "kind": "assistant", "id": "chat-5", "content": answer, "round": 2, "createdAt": at },
        { "kind": "user", "id": "chat-6", "content": "Fix it and run the suite.", "createdAt": at },
        { "kind": "assistant", "id": "chat-7", "content": "Done: 214 passed.", "round": 1, "createdAt": at },
    ]);
    let (Some(id), Ok(contexts)) = (app.active_conversation_id(), serde_json::from_value(contexts)) else { return };
    if let Some(conversation) = app.doc.workspaces.iter_mut().flat_map(|workspace| workspace.conversations.iter_mut()).find(|conversation| conversation.id == id) {
        conversation.contexts = contexts;
    }
}

/// The contexts of `turns` exchanges, each a question, thought, two tools (`tools`) and an answer with one of everything.
fn many_turns(turns: usize, tools: bool) -> serde_json::Value {
    let at = "2026-11-01T00:00:00.000Z";
    let tool = |id: String, name: &str, input: serde_json::Value, output: String| json!({ "kind": "tool", "id": id, "toolName": name, "round": 1, "input": input, "result": { "success": true, "output": output, "executedAt": at, "durationMs": 120 }, "createdAt": at });
    let mut contexts = Vec::new();
    for n in 0..turns {
        let answer = format!("Turn {n}: the deadline is set **once**, before the loop, so a retry starts with whatever the first try left of it. That holds for every caller in `src/upload_{n}.rs`, the ones the queue starts too.\n\n- `send` gets `deadline`, not a fresh one\n- the third try has about {} ms\n\n```rust\nfn upload_{n}(file: &Path, tries: u32) -> Result<()> {{\n    for n in 0..tries {{\n        let deadline = Instant::now() + LIMIT; // was above the loop\n        if send(file, deadline).is_ok() {{\n            return Ok(());\n        }}\n    }}\n    bail!(\"gave up\")\n}}\n```\n\n| Run | Before | After |\n| --- | --- | --- |\n| {n} | 12 s | 11 s |\n| 2 | failed | 14 s |\n\n> Nothing else in the suite reads that deadline.", n + 40);
        let output: String = (0..40).map(|line| format!("src/upload_{n}.rs:{}: let deadline = Instant::now() + LIMIT;\n", line * 7 + 41)).collect();
        contexts.extend([
            json!({ "kind": "user", "id": format!("long-{n}-u"), "content": format!("The upload test {n} fails on CI once in ten runs. Why?"), "createdAt": at }),
            json!({ "kind": "reasoning", "id": format!("long-{n}-r"), "content": "The retry loop is the first suspect.", "round": 1, "durationMs": 4200, "tokens": 310, "createdAt": at }),
        ]);
        if tools {
            contexts.push(tool(format!("long-{n}-t"), "grep", json!({ "pattern": "deadline", "path": "src" }), output.clone()));
            contexts.push(tool(format!("long-{n}-v"), "read", json!({ "path": format!("src/upload_{n}.rs") }), output));
        }
        contexts.push(json!({ "kind": "assistant", "id": format!("long-{n}-a"), "content": answer, "round": 2, "createdAt": at }));
    }
    serde_json::Value::Array(contexts)
}

/// A conversation of many turns (`KORAT_SCENE_TURNS`, else 40) in view, kept by the host as any is. For measuring. Its tool
/// calls are only drawn: the host takes none it did not run itself, so they go in after it has the rest.
fn long_conversation(app: &mut App, tools: bool) {
    let turns = std::env::var("KORAT_SCENE_TURNS").ok().and_then(|turns| turns.parse().ok()).unwrap_or(40);
    let Some(workspace) = app.doc.workspaces.first().map(|workspace| workspace.id.clone()) else { return };
    let Some(settings) = app.active_conversation_id().and_then(|id| app.conversation(&id)).map(|conversation| conversation.settings.clone()) else { return };
    let conversation = json!({ "id": "scene-long", "title": "A long one", "createdAt": "2026-11-01T00:00:00.000Z", "updatedAt": "2026-11-01T00:00:00.000Z", "settings": settings, "contexts": many_turns(turns, false) });
    let created = match app.host.invoke_blocking("create_conversation", json!({ "workspaceId": workspace, "conversation": conversation })) {
        Ok(created) => created,
        Err(error) => return eprintln!("scene long: {error}"),
    };
    let Ok(mut created) = serde_json::from_value::<agent_client::model::Conversation>(created) else { return };
    if tools && let Ok(contexts) = serde_json::from_value(many_turns(turns, true)) {
        created.contexts = contexts;
    }
    let (target, id) = (workspace.clone(), created.id.clone());
    app.update_document(move |doc| {
        if let Some(entry) = doc.workspaces.iter_mut().find(|entry| entry.id == target) {
            entry.conversations.insert(0, created.into());
        }
    });
    app.set_active(Some(&workspace), Some(&id));
}

/// The long conversation asks the model at `KORAT_SCENE_MODEL` (an OpenAI-compatible address), whose answer then streams in.
fn ask_model(app: &mut App) {
    let Ok(address) = std::env::var("KORAT_SCENE_MODEL") else { return eprintln!("scene stream: KORAT_SCENE_MODEL names no model") };
    let provider = json!({ "id": "scene", "name": "Scene", "enabled": true, "family": "openai_chat", "baseUrl": address, "models": [{ "id": "scene-model", "name": "", "group": "", "capabilities": [], "reasoningContent": "plaintext" }], "activeModelId": "scene-model" });
    let Ok(provider) = serde_json::from_value(provider) else { return };
    app.update_document(move |doc| {
        doc.assets.api_providers.push(provider);
        doc.global_settings.active_provider_id = Some("scene".to_owned());
    });
    if let Some(id) = app.active_conversation_id() {
        app.set_composer_draft(&id, "Go on.");
        // (once the host has the document it was just given)
        app.spawn(|task| {
            std::thread::sleep(std::time::Duration::from_millis(1500));
            task.post(|app| app.send_message());
        });
    }
}

/// Commands of the conversation on show, some at work and some done. Only drawn, never saved.
fn tasks(app: &mut App) {
    use agent_pane_tasks::shell_tasks::{ShellTaskOutcome, ShellTaskSnapshot, ShellTaskStore};
    let Some(id) = app.active_conversation_id() else { return };
    let now = agent_client::doc::now_iso();
    let task = |name: &str, command: &str, explanation: &str, outcome: Option<ShellTaskOutcome>| ShellTaskSnapshot { shell_task_id: name.to_owned(), conversation_id: id.clone(), tool_name: "bash".to_owned(), command: command.to_owned(), started_at: now.clone(), ended_at: outcome.map(|_| now.clone()), outcome, background: true, duration_ms: outcome.map(|_| 42_000), explanation: Some(explanation.to_owned()), ..Default::default() };
    app.local::<ShellTaskStore>().tasks = vec![task("scene-a", "cargo test --workspace", "Run the whole suite", None), task("scene-b", "npm run dev", "Serve the page", None), task("scene-c", "cargo build --release", "Build the release", Some(ShellTaskOutcome::Succeeded)), task("scene-d", "cargo clippy", "Lint", Some(ShellTaskOutcome::Failed))];
}

/// A rebuilt copy, the state that has the most to say. Written in rather than asked for, so a picture looks the same anywhere.
fn permission_answers(app: &mut App) {
    use agent_settings_global::permissions_page::{state, DiskAccess, KeychainAccess, PermissionsSnapshot};
    let s = state(app);
    s.started = true;
    s.snapshot = Some(PermissionsSnapshot { full_disk_access: DiskAccess::Denied, keychain: KeychainAccess::NeedsPermission, app_bundle: Some("/Applications/Korat.app".to_owned()), ad_hoc_signed: true });
}

/// Sets the state up. Called once, after `init`, and answers whether it knew the name.
pub fn apply(app: &mut App, name: &str) -> bool {
    if name != "landing" {
        ensure_demo(app);
    }
    match name {
        "landing" => {}
        "chat" => long_answer(app),
        "long" => long_conversation(app, true),
        "stream" => {
            long_conversation(app, false);
            ask_model(app);
        }
        "panel" => crate::actions::set_panel_open(app, true),
        "history" => open_pane(app, "history"),
        "panes" => {
            open_pane(app, "files");
            open_pane(app, "settings");
        }
        // A tab each for what the panel can show several of: two shells, two pages of files, three browser pages.
        "tabs" => {
            open_pane(app, "terminal");
            let Some(conversation_id) = app.active_conversation_id() else { return true };
            let owner = app.host_conversation_id(&conversation_id);
            for (page, title, url) in [("", "Korat docs", "http://localhost:8000/docs"), ("#shop", "Shop", "http://localhost:5173/"), ("#issue", "A retry starts with an old deadline · Issue 218", "https://example.com/issues/218")] {
                let session = format!("{owner}{page}");
                let status = agent_pane_browser::browser::BrowserStatus { url: url.to_owned(), title: Some(title.to_owned()), has_page: true, ..Default::default() };
                app.local::<agent_pane_browser::controller::BrowserController>().statuses.insert(session.clone(), status);
                app.dispatch_side_panes(agent_client::side_panes::SidePanesAction::RegisterPreview { conversation_id: conversation_id.clone(), session_id: session, workspace: None });
            }
            after_a_frame(app, |app| {
                crate::actions::open_files_page(app, None);
                after_a_frame(app, |app| {
                    crate::actions::open_files_page(app, None);
                    let launch = crate::actions::default_terminal_launch(app);
                    if let Some(launch) = launch.and_then(|launch| Some((launch.workspace?, launch.shell?)))
                        && let Some(owner) = app.active_conversation_id().map(|id| app.host_conversation_id(&id))
                    {
                        agent_pane_terminal::open_terminal_in(app, &owner, launch.0, launch.1);
                        open_pane(app, "terminal");
                    }
                });
            });
        }
        "terminal" => open_pane(app, "terminal"),
        // The side panel maximized over the conversation, which stays mounted under it.
        "solo" => {
            open_pane(app, "settings");
            open_pane(app, "tasks");
            if let Some(conversation_id) = app.active_conversation_id() {
                app.dispatch_side_panes(agent_client::side_panes::SidePanesAction::ToggleExpand { conversation_id });
            }
        }
        // A real page in the preview pane, at `KORAT_SCENE_URL`. Pages need a window, so this is one to run without `--headless`.
        "page" => {
            let url = std::env::var("KORAT_SCENE_URL").ok();
            crate::actions::open_browser_tab(app, None, url, |_, result| {
                if let Err(error) = result {
                    eprintln!("scene page: {error}");
                }
            });
        }
        "tasks" => {
            show_tasks(app);
            tasks(app);
            // Again and again: the host answers what the frames ask it, and this stands in for its answers.
            app.spawn(|task| {
                for _ in 0..20 {
                    std::thread::sleep(std::time::Duration::from_millis(100));
                    task.post(tasks);
                }
            });
        }
        "search" => shell(app).search_open = true,
        "confirm" => {
            shell(app).confirmation = Some(ConfirmationRequest { question: t("删除这条消息？", "Delete this message?").to_owned(), detail: Some(t("这条消息和它之后的内容都会从时间线上移除。", "This message and what follows it leave the timeline.").to_owned()), confirm_label: t("删除", "Delete").to_owned(), destructive: true, on_confirm: Rc::new(|_| {}) });
        }
        "new-project" => app.set_workspace_dialog_open(true, false),
        "edit-project" => {
            let project = app.doc.workspaces.first().map(|workspace| workspace.id.clone());
            app.set_project_editor(project);
        }
        "ssh-hostkey" => push_prompt(app, SshPromptKind::HostKey, "The authenticity of host 'build' can't be established.", Some(SshHostKey { host: "build.example".into(), key_type: "ED25519".into(), fingerprint: "SHA256:u6F0p3bT4qWm3l9oH2n7hXk1bZ8yE5rA".into() })),
        "ssh-secret" => push_prompt(app, SshPromptKind::Secret, "me@build's password:", None),
        "ssh-confirm" => push_prompt(app, SshPromptKind::Confirm, "Allow use of key?", None),
        "remote-picker" => shell(app).remote_picker = Some(RemoteWorkspacePicker { machine: RunTarget::Wsl { distro: "Ubuntu".into() }, name: "Ubuntu".into() }),
        "path-choice" => {
            let row = |id: &str, path: &str, is_directory: bool| crate::state::PathChoiceRow { id: id.to_owned(), label: path.to_owned(), label_is_path: true, description: path.to_owned(), is_directory, machine: None, path: path.to_owned(), line: None, new_page: false };
            let rows = vec![row("a", "/work/one/src/main.rs", false), row("b", "/work/two/package.json", false), row("c", "/work/three/src", true)];
            // After the first frame, whose activating the conversation closes any menu of this kind. Draw it with `--frames 60`.
            app.spawn(move |task| {
                std::thread::sleep(std::time::Duration::from_millis(100));
                task.post(move |app| crate::dialogs::path_choice::show_path_choice(app, crate::state::PathChoiceAnchor::Point(320.0, 160.0), rows, Some(t("在哪个工作区打开", "Open in which workspace").to_owned())));
            });
        }
        "machine" => shell(app).machine_settings = Some(None),
        "ssh-machine" => {
            let machine: agent_client::model::SshMachineConfig = serde_json::from_value(serde_json::json!({ "id": "sshm_scene", "name": "build", "host": "me@build.example", "port": 2222, "identityFile": "~/.ssh/id_ed25519", "createdAt": "2026-01-01T00:00:00.000Z", "updatedAt": "2026-01-01T00:00:00.000Z" })).expect("the scene's machine");
            let id = machine.id.clone();
            app.doc.assets.execution_environments.ssh_machines.push(machine);
            shell(app).machine_settings = Some(Some(RunTarget::Ssh { machine_id: id }));
        }
        "korat-machine" => {
            // (one its instances brought)
            let id = app.doc.assets.execution_environments.ssh_machines.first().map(|machine| machine.id.clone());
            shell(app).machine_settings = id.map(|machine_id| Some(RunTarget::Ssh { machine_id }));
        }
        scene if scene.starts_with("add-machine") => {
            shell(app).adding_machine = true;
            let (host, advanced) = match scene {
                "add-machine-advanced" => ("me@box", true),
                "add-machine-new" => ("me@new", false),
                "add-machine-locked" => ("me@locked", false),
                "add-machine-off" => ("me@off", false),
                _ => ("", false),
            };
            after_a_frame(app, move |app| agent_settings_global::ssh_machine_dialogs::type_host(app, host, advanced));
        }
        "settings" => crate::actions::open_global_settings(app, "appearance"),
        "permissions" => {
            permission_answers(app);
            crate::actions::open_global_settings(app, "permissions");
        }
        // Opens on Claude Agent, the seed's first row. `KORAT_CLAUDE_BIN` picks what its panel finds.
        "providers" => crate::actions::open_global_settings(app, "providers"),
        "spell" => {
            app.doc.global_settings.appearance.spell_check = true;
            if let Some(id) = app.active_conversation_id() {
                app.set_composer_draft(&id, "This sentense has teh mispelled words, and 拼写 is left alone.\nA secnd line, and one still being writen".to_owned());
            }
        }
        _ => return false,
    }
    repaint();
    true
}

/// Does `f` when what the scene opened has been drawn once, which is when a dialog's own state starts.
fn after_a_frame(app: &mut App, f: impl FnOnce(&mut App) + Send + 'static) {
    app.spawn(move |task| {
        std::thread::sleep(std::time::Duration::from_millis(100));
        task.post(f);
    });
}

fn push_prompt(app: &mut App, kind: SshPromptKind, prompt: &str, host_key: Option<SshHostKey>) {
    shell(app).ssh_prompts.push(SshPrompt { id: "scene".into(), machine: "build".into(), kind, prompt: prompt.to_owned(), host_key, retry: false });
}
