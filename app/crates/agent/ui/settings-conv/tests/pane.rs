//! `ConversationSettings.test.tsx`, where it tests logic or interaction. The handlers here are in memory, as upstream's mocks are; `live.rs` runs the real ones.

mod support;

use std::cell::RefCell;

use fluent::el::hash_key;
use agent_client::model::{Conversation, ConversationSettings, ConversationToolLock, FetchProviderSelection, HostMessageContainer, ResourceSource, SearchProviderKind, SearchProviderSelection, ToolDescriptor};
use agent_client::prelude::*;
use agent_client::workflow_tools::{declared, names_on, offer, NodeTool, Offered, ToolParam, ToolSpec, Workflow};
use agent_settings_conv::catalog::{catalog_row_key, row_menu_key};
use agent_settings_conv::logic::reset_cache_break_warnings;
use agent_settings_conv::ops::{Done, Handlers, McpProbeReport, SettingsPatch, TemplateHandlers, TemplateSummary};
use agent_settings_conv::presets::save_current_key;
use agent_settings_conv::tools::tool_row_key;
use agent_settings_conv::{conversation_settings, CapabilityWorkspace, CatalogKind, ConversationSettingsProps, Mode, Page};
use agent_ui_common::popover_menu::{row_key, trigger_key};
use support::*;

const CONV: &str = "conv1";

/// `vi.fn()`s, and a conversation held the way the owner would.
#[derive(Clone)]
struct Fx {
    conv: Rc<RefCell<Conversation>>,
    calls: Rc<RefCell<Vec<String>>>,
    tools: Rc<Vec<ToolDescriptor>>,
    role_tools: Rc<Vec<ToolDescriptor>>,
    workspaces: Rc<RefCell<Option<Vec<CapabilityWorkspace>>>>,
    templates: Rc<RefCell<Vec<TemplateSummary>>>,
    fail_create: Rc<RefCell<Option<String>>>,
    fail_save_role: Rc<RefCell<Option<String>>>,
    template_store: Rc<RefCell<Vec<ContextBody>>>,
    deletes_fail: Rc<RefCell<bool>>,
    probe: Rc<RefCell<Option<Result<McpProbeReport, String>>>>,
    /// Whether the owner routes deletes at all.
    routes_delete: Rc<RefCell<bool>>,
}

type ContextBody = (String, Vec<model::ContextItem>);

fn fixture_tools() -> Vec<ToolDescriptor> {
    vec![
        tool("read", "读取", "filesystem", false),
        tool("write", "写入", "filesystem", true),
        tool("bash", "Bash", "shell", true),
        tool("agent_spawn", "子代理", "orchestration", false),
        tool("task_wait", "等任务", "orchestration", false),
        tool("skill", "技能工具", "orchestration", false),
        tool("read_global_memory", "读记忆", "memory", false),
        tool("web_search", "搜索", "web", false),
        tool("preview_click", "点击", "web", false),
        tool("preview_start", "启动预览", "web", false),
        tool("preview_stop", "停止预览", "web", false),
        tool("preview_list", "预览列表", "web", false),
    ]
}

impl Fx {
    fn new(settings: impl FnOnce(&mut ConversationSettings)) -> Self {
        let mut s: ConversationSettings = serde_json::from_value(json!({ "enabledTools": ["read"] })).unwrap();
        settings(&mut s);
        let conversation: Conversation = serde_json::from_value(json!({ "id": CONV, "title": "demo", "createdAt": "", "updatedAt": "", "settings": s, "contexts": [] })).unwrap();
        Self {
            conv: Rc::new(RefCell::new(conversation)),
            calls: Rc::default(),
            tools: Rc::new(fixture_tools()),
            role_tools: Rc::new(fixture_tools()),
            workspaces: Rc::new(RefCell::new(Some(Vec::new()))),
            templates: Rc::default(),
            fail_create: Rc::default(),
            fail_save_role: Rc::default(),
            template_store: Rc::default(),
            deletes_fail: Rc::default(),
            probe: Rc::default(),
            routes_delete: Rc::new(RefCell::new(true)),
        }
    }

    fn settings(&self) -> ConversationSettings {
        self.conv.borrow().settings.clone()
    }

    fn called(&self, what: &str) -> bool {
        self.calls.borrow().iter().any(|c| c == what)
    }

    fn call_count(&self, prefix: &str) -> usize {
        self.calls.borrow().iter().filter(|c| c.starts_with(prefix)).count()
    }

    fn handlers(&self) -> Handlers {
        let (c1, c2, log) = (self.conv.clone(), self.conv.clone(), self.calls.clone());
        let l = |prefix: &'static str, log: &Rc<RefCell<Vec<String>>>| -> Rc<dyn Fn(&mut App, String)> {
            let log = log.clone();
            Rc::new(move |_, v| log.borrow_mut().push(format!("{prefix}:{v}")))
        };
        let (l1, l2, l3, l4, l5, l6, l7, l8, l9) = (log.clone(), log.clone(), log.clone(), log.clone(), log.clone(), log.clone(), log.clone(), log.clone(), log.clone());
        let (store1, store2) = (self.template_store.clone(), self.template_store.clone());
        let (fail_create, fail_role, deletes_fail, probe, c3, routes) = (self.fail_create.clone(), self.fail_save_role.clone(), self.deletes_fail.clone(), self.probe.clone(), self.conv.clone(), *self.routes_delete.borrow());
        let on_delete: Rc<dyn Fn(&mut App, CatalogKind, model::ResourceDescriptor, Box<dyn FnOnce(&mut App, bool)>)> = Rc::new(move |app, kind, r, done| {
            l6.borrow_mut().push(format!("delete:{}:{}", kind.wire(), r.id));
            done(app, !*deletes_fail.borrow());
        });
        Handlers {
            on_change: Rc::new(move |_, next| c1.borrow_mut().settings = next),
            on_change_conversation_only: Rc::new(move |_, patch: SettingsPatch| {
                patch(&mut c2.borrow_mut().settings);
                l1.borrow_mut().push("conversation-only".into());
            }),
            on_apply_preset: l("apply", &log),
            on_rename_preset: Some(Rc::new(move |_, id, name| l2.borrow_mut().push(format!("rename:{id}:{name}")))),
            on_delete_preset: Some(l("delete-preset", &log)),
            on_save_preset: Some(Rc::new(move |_, id, body| l3.borrow_mut().push(format!("save-preset:{id}:{}", body.enabled_tools.join(","))))),
            on_save_preset_copy: Some(Rc::new(move |_, id, _, body| l4.borrow_mut().push(format!("save-copy:{id}:{}", body.map_or(-1, |b| b.len() as i64))))),
            on_bind_preset_template: Some(Rc::new(move |_, id, template| l5.borrow_mut().push(format!("bind:{id}:{template}")))),
            on_read_template: Rc::new(move |app, id, done: Done<Vec<model::ContextItem>>| {
                let body = store1.borrow().iter().find(|(k, _)| *k == id).map(|(_, b)| b.clone()).unwrap_or_default();
                done(app, Ok(body));
            }),
            templates: Some(TemplateHandlers {
                on_apply: l("template", &log),
                on_save: Rc::new(|app, id, _, _, done| done(app, Ok(id))),
                on_delete: l("template-delete", &log),
                current: Rc::new(|_| Vec::new()),
            }),
            on_write_template: Rc::new(move |app, id, body, done: Done<String>| {
                let id = if id.is_empty() { "template_minted".to_owned() } else { id };
                let mut s = store2.borrow_mut();
                s.retain(|(k, _)| *k != id);
                s.push((id.clone(), body));
                drop(s);
                done(app, Ok(id));
            }),
            on_delete_capability: routes.then_some(on_delete),
            on_save_agent_role: Some(Rc::new(move |app, target, role, done: Done<String>| {
                l7.borrow_mut().push(format!("save-role:{}:{}:{}", target.id.clone().unwrap_or_default(), target.workspace_key.clone().unwrap_or_default(), role.name));
                match fail_role.borrow().clone() {
                    Some(reason) => done(app, Err(reason)),
                    None => done(app, Ok(target.id.unwrap_or_else(|| format!("agent_{}", role.name)))),
                }
            })),
            on_rescan: Some(Rc::new(move |_| l8.borrow_mut().push("rescan".into()))),
            on_fingerprint: None,
            on_reveal: Some(Rc::new(move |_, kind, key| l9.borrow_mut().push(format!("reveal:{}:{}", kind.wire(), key.unwrap_or_default())))),
            on_probe: Some(Rc::new(move |app, _, done| {
                let answer = probe.borrow().clone().unwrap_or_else(|| Err("no answer".into()));
                done(app, answer);
            })),
            on_overwrite_preset: Some(l("overwrite", &log)),
            on_new_preset: Some(Rc::new(|app, name| app.create_blank_conversation_preset(&name))),
            on_create_preset: Some(Rc::new(move |app, name, capture, done: Done<model::ConversationPreset>| {
                if let Some(reason) = fail_create.borrow().clone() {
                    done(app, Err(reason));
                    return;
                }
                let settings = agent_client::presets::capture_conversation_preset_settings(&c3.borrow().settings);
                let preset = model::ConversationPreset { id: format!("preset_{name}"), name, description: String::new(), template_id: if capture { "template_captured".into() } else { String::new() }, settings };
                app.doc.presets.conversation_presets.push(preset.clone());
                done(app, Ok(preset));
            })),
            on_read_capability: None,
            on_save_capability: None,
            on_save_as_preset: None,
        }
    }

    fn props(&self, initial: Page) -> ConversationSettingsProps {
        ConversationSettingsProps {
            conversation: (&*self.conv.borrow()).into(),
            tools: self.tools.clone(),
            role_tools: self.role_tools.clone(),
            handlers: self.handlers(),
            templates: self.templates.borrow().clone(),
            workspaces: self.workspaces.borrow().clone(),
            mode: Mode::Conversation,
            preset_id: None,
            initial_view: initial,
            window_title: None,
        }
    }

    fn view(&self, initial: Page) -> impl Fn(&mut App) -> E + use<> {
        let fx = self.clone();
        move |app: &mut App| conversation_settings(app, fx.props(initial))
    }
}

fn rig_rect(key: impl std::hash::Hash) -> fluent::Rect {
    fluent::el::rect_of(key).expect("drawn")
}

fn start(tag: &str) -> (Rig, App) {
    let (rig, mut app) = Rig::new(tag);
    empty_catalog(&mut app);
    reset_cache_break_warnings(&mut app);
    (rig, app)
}

fn global_list(page: &str) -> String {
    format!("catalog:{CONV}:{page}:global")
}

fn row_of(page: &str, id: &str) -> u64 {
    catalog_row_key(&global_list(page), id)
}

/// Opens a row's ⋯ menu and picks `action` in it.
fn row_action(rig: &mut Rig, app: &mut App, view: View, list: &str, id: &str, action: &str) {
    let menu = row_menu_key(list, id);
    rig.click(app, view, trigger_key(menu.clone()));
    rig.click(app, view, row_key(menu, action));
}

/// A preset row's ⋯ menu, on the presets page.
fn preset_action(rig: &mut Rig, app: &mut App, view: View, id: &str, action: &str) {
    row_action(rig, app, view, &format!("catalog:{CONV}:presets"), id, action);
}

/// "Save current", on the presets page.
fn save_as(rig: &mut Rig, app: &mut App, view: View) {
    rig.click(app, view, save_current_key(&format!("catalog:{CONV}:presets")));
}

/// The banner said once a change has moved what the warm cache was built from.
const REBUILDS: &str = "下一条消息会重建缓存";

// ---------------------------------------------------------------- the frame

#[test]
fn lists_its_pages_by_what_they_answer_and_opens_on_the_overview() {
    let (mut rig, mut app) = start("pages");
    let fx = Fx::new(|_| {});
    let view = fx.view(Page::Overview);
    rig.frame(&mut app, &view);
    for page in ["概览", "工具", "联网", "记忆", "代理", "技能", "MCP", "钩子", "提示词构造", "对话预设", "对话模板", "能力", "扩展", "专家"] {
        assert!(rig.shows(page), "{page} missing from {:?}", rig.said());
    }
    // The sandbox belongs to each workspace.
    for absent in ["沙箱", "高级工具", "工具描述"] {
        assert!(!rig.shows(absent), "{absent}");
    }
    assert!(rig.shows("已开 1 / 4 个"), "the overview counts what the tools page draws: {:?}", rig.said());
    // Each line of the overview opens its page.
    rig.click(&mut app, &view, ("overview", CONV, Page::Web));
    assert!(rig.exists(("switch-row", "conv1:web-search")));
}

fn template(id: &str, name: &str, messages: u64) -> TemplateSummary {
    TemplateSummary { id: id.into(), name: name.into(), message_count: messages, created_at: String::new(), updated_at: String::new() }
}

#[test]
fn lists_the_named_templates_and_applies_one_by_a_press_on_its_row() {
    let (mut rig, mut app) = start("templates");
    let fx = Fx::new(|_| {});
    *fx.templates.borrow_mut() = vec![template("t1", "代码评审", 3), template("t2", "写周报", 1), template("t3", "", 2)];
    let view = fx.view(Page::Overview);
    rig.frame(&mut app, &view);
    assert!(rig.shows("未套用"));
    rig.click(&mut app, &view, ("overview", CONV, Page::Templates));
    let list = format!("catalog:{CONV}:templates");
    let row = |id: &str| catalog_row_key(&list, id);
    assert!(rig.exists(row("t1")) && rig.exists(row("t2")));
    assert!(!rig.exists(row("t3")), "what a preset or a role opens with is not listed");
    // Its ⋯ is the one place that does something else.
    rig.click(&mut app, &view, trigger_key(row_menu_key(&list, "t2")));
    assert!(rig.exists(row_key(row_menu_key(&list, "t2"), "edit")));
    rig.press(&mut app, &view, Key::Escape, false);
    assert!(!fx.called("template:t2"));
    rig.click(&mut app, &view, row("t2"));
    assert!(fx.called("template:t2"), "{:?}", fx.calls.borrow());
    assert!(!rig.shows("applied:写周报"));
    fx.conv.borrow_mut().template_id = "t2".into();
    rig.frame(&mut app, &view);
    assert!(rig.shows("applied:写周报"));
    // The search over the pane finds one by its name.
    rig.type_into(&mut app, &view, ("settings-search", CONV.to_owned()), "评审");
    assert!(rig.shows("代码评审") && !rig.shows("写周报"), "{:?}", rig.said());
}

#[test]
fn asks_before_it_deletes_a_template() {
    let (mut rig, mut app) = start("templates-delete");
    let fx = Fx::new(|_| {});
    *fx.templates.borrow_mut() = vec![template("t1", "代码评审", 3)];
    let view = fx.view(Page::Templates);
    let list = format!("catalog:{CONV}:templates");
    row_action(&mut rig, &mut app, &view, &list, "t1", "delete");
    assert!(rig.shows("删除「代码评审」？"));
    assert!(!fx.called("template-delete:t1"));
    rig.click(&mut app, &view, ("delete-confirm", hash_key(("template-delete", list.as_str()))));
    assert!(fx.called("template-delete:t1"));
}

#[test]
fn counts_only_catalog_tools_and_never_shows_host_derived_ones() {
    let (mut rig, mut app) = start("counts");
    let fx = Fx::new(|s| s.enabled_tools = vec!["read".into(), "gone_tool".into(), "web_search".into(), "preview_start".into()]);
    let view = fx.view(Page::Tools);
    rig.frame(&mut app, &view);
    // Only `read` is a row: web search follows its switch, the lifecycle tools follow the other preview tools, and a vanished one counts for nothing.
    assert!(rig.shows("工具 1"), "{:?}", rig.said());
    for hidden in ["搜索已关闭", "技能工具已关闭", "读记忆已关闭", "等任务已关闭", "启动预览已关闭", "停止预览已关闭"] {
        assert!(!rig.shows(hidden), "{hidden}");
    }
    assert!(rig.shows("点击已关闭"));
}

#[test]
fn words_the_panes_one_line_descriptions_in_english() {
    let (mut rig, mut app) = start("english");
    agent_client::i18n::set(agent_client::i18n::Lang::EN);
    let fx = Fx::new(|_| {});
    let view = fx.view(Page::Tools);
    rig.frame(&mut app, &view);
    assert!(rig.shows("Prompt assembly"));
    assert!(rig.shows("Capabilities"));
    assert!(rig.shows("File write guards"));
    assert!(rig.shows("Conversation presets"), "{:?}", rig.said());
    agent_client::i18n::set(agent_client::i18n::Lang::ZH);
}

// ---------------------------------------------------------------- the switches on the advanced page

#[test]
fn switches_the_file_write_guards_on_until_told_otherwise() {
    let (mut rig, mut app) = start("guards");
    let fx = Fx::new(|_| {});
    assert!(fx.settings().file_write_guards_enabled);
    // Under the tools they guard.
    let view = fx.view(Page::Tools);
    rig.frame(&mut app, &view);
    assert!(rig.shows("文件写入保护已开启"));
    rig.click(&mut app, &view, ("switch", "conv1:file-write-guards"));
    assert!(!fx.settings().file_write_guards_enabled);
    assert!(rig.shows("文件写入保护已关闭"));
}

#[test]
fn switches_the_environment_section_and_subagent_communication() {
    let (mut rig, mut app) = start("env");
    let fx = Fx::new(|_| {});
    let view = fx.view(Page::Prompt);
    rig.frame(&mut app, &view);
    assert!(rig.shows("环境信息已拼接"));
    rig.click(&mut app, &view, ("switch", "conv1:environment-prompt"));
    assert!(!fx.settings().environment_prompt_enabled);
    // Messaging is the agents' own business, beside the tools that spawn them.
    rig.click(&mut app, &view, ("nav", CONV, Page::Agents));
    assert!(rig.shows("子代理通信已关闭"));
    assert!(rig.shows("子代理已关闭"), "the orchestration tools are on the agents page: {:?}", rig.said());
    rig.click(&mut app, &view, ("switch", "conv1:subagent-messaging"));
    assert!(fx.settings().subagent_messaging_enabled);
    assert!(rig.shows("子代理通信已开启"));
}

#[test]
fn chooses_what_host_messages_come_in_each_choice_saying_what_it_costs() {
    let (mut rig, mut app) = start("host-messages");
    let fx = Fx::new(|_| {});
    let view = fx.view(Page::Prompt);
    rig.frame(&mut app, &view);
    assert!(rig.shows("作为 user 消息，Claude Code 的做法；模型可能当成是你说的。"));
    assert!(rig.shows("作为 box 工具的结果；模型可能以为是自己调用的。"));
    assert!(rig.shows("用户消息") && rig.shows("工具结果"), "the buttons say what each is, not its wire name");
    let (user, boxed) = (rig_rect(("host-message", "conv1", "user")), rig_rect(("host-message", "conv1", "box")));
    assert!((user.y - boxed.y).abs() < 0.5 && user.right() <= boxed.x, "side by side: {user:?} {boxed:?}");
    rig.click(&mut app, &view, ("host-message", "conv1", "box"));
    assert_eq!(fx.settings().host_message_container, HostMessageContainer::Box);
}

fn warm(app: &mut App, appends: bool) -> ConversationToolLock {
    let caps: &[&str] = if appends { &["tool_append"] } else { &[] };
    select_model(app, provider("p1", "Provider", "anthropic", &[("m1", caps)]));
    warm_lock("p1", "m1")
}

#[test]
fn locks_a_guard_while_warm_and_says_what_moving_it_costs_with_a_way_back() {
    let (mut rig, mut app) = start("guards-warm");
    let lock = ConversationToolLock { file_write_guards: Some(true), ..warm(&mut app, true) };
    let fx = Fx::new(move |s| s.tool_lock = Some(lock));
    let view = fx.view(Page::Tools);
    rig.frame(&mut app, &view);
    assert!(rig.shows("cache-lock"), "{:?}", rig.said());
    assert!(rig.shows_containing("缓存还热 · 约"), "the page says the cache is warm, and for how long");
    assert!(rig.said().iter().any(|line| line.ends_with("缓存还热：改动这一项会让它失效。")), "what the lock means is on hover");
    assert!(!rig.shows(REBUILDS));
    rig.click(&mut app, &view, ("switch", "conv1:file-write-guards"));
    // Nothing asks first: the change lands, and the banner says what the next message will cost.
    assert!(!fx.settings().file_write_guards_enabled);
    assert!(rig.shows(REBUILDS));
    rig.click(&mut app, &view, ("cache-undo", CONV));
    assert!(fx.settings().file_write_guards_enabled, "undo goes back to before the first change");
    assert!(!rig.shows(REBUILDS));
}

#[test]
fn locks_subagent_communication_only_with_agent_spawn_in_both() {
    let (mut rig, mut app) = start("messaging-warm");
    let base = warm(&mut app, true);
    let lock_without = ConversationToolLock { subagent_messaging: Some(false), ..base.clone() };
    let fx = Fx::new(move |s| {
        s.tool_lock = Some(lock_without);
        s.enabled_tools = vec!["read".into()];
    });
    let view = fx.view(Page::Agents);
    rig.click(&mut app, &view, ("switch", "conv1:subagent-messaging"));
    assert!(!rig.shows(REBUILDS), "without agent_spawn the switch changes nothing on the wire");
    assert!(fx.settings().subagent_messaging_enabled);

    let lock_with = ConversationToolLock { subagent_messaging: Some(false), tools: vec!["agent_spawn".into()], ..base };
    let fx = Fx::new(move |s| {
        s.tool_lock = Some(lock_with);
        s.enabled_tools = vec!["agent_spawn".into()];
    });
    fx.conv.borrow_mut().id = "conv2".into();
    let view = fx.view(Page::Agents);
    rig.click(&mut app, &view, ("switch", "conv2:subagent-messaging"));
    assert!(rig.shows(REBUILDS));
}

#[test]
fn moves_the_host_message_container_at_once_and_undoes_it_from_the_banner() {
    let (mut rig, mut app) = start("container-warm");
    let lock = ConversationToolLock { host_message_container: Some(HostMessageContainer::User), ..warm(&mut app, false) };
    let fx = Fx::new(move |s| s.tool_lock = Some(lock));
    let view = fx.view(Page::Prompt);
    rig.click(&mut app, &view, ("host-message", "conv1", "box"));
    assert_eq!(fx.settings().host_message_container, HostMessageContainer::Box);
    assert!(rig.shows(REBUILDS));
    rig.click(&mut app, &view, ("cache-undo", CONV));
    assert_eq!(fx.settings().host_message_container, HostMessageContainer::User);
}

#[test]
fn stops_the_banner_anywhere_once_told_not_to_show_it_again_and_keeps_the_locks() {
    let (mut rig, mut app) = start("never");
    let lock = ConversationToolLock { global_memory: true, ..warm(&mut app, true) };
    let lock2 = lock.clone();
    let fx = Fx::new(move |s| {
        s.global_memory_enabled = true;
        s.tool_lock = Some(lock);
    });
    let view = fx.view(Page::Memory);
    rig.click(&mut app, &view, ("switch", "conv1:global-memory"));
    assert!(rig.shows(REBUILDS));
    rig.click(&mut app, &view, ("cache-never", CONV));
    assert!(!rig.shows(REBUILDS));
    assert!(!fx.settings().global_memory_enabled, "waving the banner off keeps the change");
    // Another conversation, the same warm lock: the lock still marks the row, and nothing is said after.
    let other = Fx::new(move |s| {
        s.global_memory_enabled = true;
        s.tool_lock = Some(lock2);
    });
    other.conv.borrow_mut().id = "conv2".into();
    let view2 = other.view(Page::Memory);
    rig.frame(&mut app, &view2);
    assert!(rig.shows("cache-lock"));
    rig.click(&mut app, &view2, ("switch", "conv2:global-memory"));
    assert!(!rig.shows(REBUILDS));
    assert!(!other.settings().global_memory_enabled);
}

#[test]
fn got_it_waves_the_banner_off_for_this_change_alone() {
    let (mut rig, mut app) = start("got-it");
    let lock = ConversationToolLock { global_memory: true, project_memory: true, ..warm(&mut app, true) };
    let fx = Fx::new(move |s| {
        s.global_memory_enabled = true;
        s.project_memory_enabled = true;
        s.tool_lock = Some(lock);
    });
    let view = fx.view(Page::Memory);
    rig.click(&mut app, &view, ("switch", "conv1:global-memory"));
    rig.click(&mut app, &view, ("cache-ok", CONV));
    assert!(!rig.shows(REBUILDS));
    // A second change under the same lock is the same cost, already acknowledged.
    rig.click(&mut app, &view, ("switch", "conv1:project-memory"));
    assert!(!rig.shows(REBUILDS));
    assert!(!fx.settings().project_memory_enabled);
}

#[test]
fn drops_the_lock_once_the_cache_has_gone_cold_or_for_another_model() {
    let (mut rig, mut app) = start("cold");
    let cold = ConversationToolLock { global_memory: true, last_request: Some(model::ToolLockRequest { provider_id: "p1".into(), model_id: "m1".into(), at: "2020-01-01T00:00:00.000Z".into() }), ..warm(&mut app, true) };
    let fx = Fx::new(move |s| {
        s.global_memory_enabled = true;
        s.tool_lock = Some(cold);
    });
    let view = fx.view(Page::Memory);
    rig.frame(&mut app, &view);
    assert!(!rig.shows("cache-lock"));
    assert!(!rig.shows_containing("缓存还热"));
    rig.click(&mut app, &view, ("switch", "conv1:global-memory"));
    assert!(!fx.settings().global_memory_enabled);
    assert!(!rig.shows(REBUILDS), "a cold cache has nothing to lose");

    let warm_elsewhere = ConversationToolLock { global_memory: true, ..warm_lock("other", "m9") };
    let fx = Fx::new(move |s| {
        s.global_memory_enabled = true;
        s.tool_lock = Some(warm_elsewhere);
    });
    fx.conv.borrow_mut().id = "conv3".into();
    let view = fx.view(Page::Memory);
    rig.frame(&mut app, &view);
    assert!(!rig.shows("cache-lock"), "the selected model is not the one that holds the cache");
}

// ---------------------------------------------------------------- the tools of workflows

fn tool_spec(id: &str, params: &[&str]) -> ToolSpec {
    ToolSpec { id: id.into(), about: format!("{id} something"), params: params.iter().map(|p| ToolParam { name: (*p).into(), kind: "text".into(), schema: json!({ "type": "string" }), ..Default::default() }).collect() }
}

/// Two instances: one open, with an open tab, a closed one and one without tools; another that is not.
fn offered(draw: ToolSpec) -> Offered {
    let node = |node, spec| NodeTool { node, spec, on: true };
    let workflow = |instance: u64, name: &str, id, title: &str, open, tools| Workflow { instance, instance_name: name.into(), id, saved: String::new(), name: title.into(), open, tools };
    Offered {
        workflows: vec![
            workflow(1, "画图机", 10, "海报", true, vec![node(3, draw), NodeTool { on: false, ..node(4, tool_spec("resize", &["image"])) }]),
            workflow(1, "画图机", 11, "草稿", true, Vec::new()),
            workflow(1, "画图机", 12, "旧海报", false, vec![node(3, tool_spec("old_poster", &["prompt"]))]),
            workflow(2, "音乐机", 20, "配乐", false, vec![node(5, tool_spec("sing", &["words"]))]),
        ],
        library: Vec::new(),
    }
}

/// What the app offers is the process's own, so the page's whole story is one test.
#[test]
fn a_workflows_tool_is_ticked_greys_when_it_changes_and_goes_when_unticked() {
    let (mut rig, mut app) = start("workflow-tools");
    let fx = Fx::new(|_| {});
    let view = fx.view(Page::Workflows);
    rig.frame(&mut app, &view);
    assert!(!rig.shows_containing("MCP 工具节点"), "nothing is said before the app has said what there is");
    offer(Offered::default());
    rig.frame(&mut app, &view);
    assert!(rig.shows_containing("MCP 工具节点"));

    offer(offered(tool_spec("draw", &["prompt"])));
    rig.frame(&mut app, &view);
    for shown in ["画图机", "海报", "旧海报", "音乐机", "配乐", "draw", "resize", "节点已停用"] {
        assert!(rig.shows(shown), "{shown}: {:?}", rig.said());
    }
    assert!(!rig.shows("草稿"), "a workflow with no tool is not there");
    assert!(!rig.shows("sing"), "one that is not open is folded");
    rig.click(&mut app, &view, ("workflow-tools", CONV, "音乐机/配乐"));
    assert!(rig.shows("sing"));

    // Ticked, one of a closed workflow too.
    let row = |workflow: usize, node: u64| hash_key(("workflow-tool", CONV, workflow, node));
    let gone = hash_key(("workflow-tool-gone", CONV, "海报", "draw"));
    rig.click(&mut app, &view, row(0, 3));
    rig.click(&mut app, &view, row(3, 5));
    let on = |fx: &Fx| names_on(&fx.settings().workflow_tools).map(str::to_owned).collect::<Vec<_>>();
    assert_eq!(on(&fx), ["draw", "sing"]);
    assert!(rig.shows("工作流工具") && rig.shows("海报 1 / 2"), "{:?}", rig.said());
    // Unticked before a message: as if it had never been there.
    rig.click(&mut app, &view, row(3, 5));
    assert_eq!(fx.settings().workflow_tools.len(), 1);

    // A message told the model of it; then its workflow changes.
    let told = declared(&fx.settings().workflow_tools, agent_client::workflow_tools::offered().as_deref());
    fx.conv.borrow_mut().settings.workflow_tools = told.clone();
    offer(offered(tool_spec("draw", &["prompt", "size"])));
    rig.frame(&mut app, &view);
    assert!(rig.shows("已失效"), "{:?}", rig.said());
    assert_eq!(fx.settings().workflow_tools, told, "left ticked, nothing of the conversation moves");
    // The one it is now is there to tick beside it, under a name of its own.
    rig.click(&mut app, &view, row(0, 3));
    assert_eq!(on(&fx), ["draw", "draw_2"]);
    rig.click(&mut app, &view, gone);
    assert_eq!(on(&fx), ["draw_2"]);
    assert!(!rig.shows("已失效"));

    // Deleted with its workflow: grey in a group of its own, and gone with a tick.
    fx.conv.borrow_mut().settings.workflow_tools = told;
    offer(Offered { workflows: offered(tool_spec("draw", &[])).workflows.split_off(2), library: Vec::new() });
    rig.frame(&mut app, &view);
    assert!(rig.shows("海报") && rig.shows("已失效"), "{:?}", rig.said());
    let tree = a11y_tree(&mut rig, &mut app, &view);
    assert_eq!(a11y_unnamed(&tree), Vec::<String>::new());
    set_a11y_active(false);
    rig.click(&mut app, &view, gone);
    assert!(on(&fx).is_empty() && !rig.shows("已失效"));

    // A preset with a tool deleted since: the conversation made from it has none, and nobody changed anything there.
    offer(offered(tool_spec("draw", &["prompt"])));
    let now = agent_client::workflow_tools::offered().unwrap();
    add_preset(&mut app, "preset_a", "Alpha", "");
    let body = &mut app.doc.presets.conversation_presets.iter_mut().find(|p| p.id == "preset_a").unwrap().settings;
    body.workflow_tools = now.pick(&[], &now.workflows[0], 3);
    let body = body.clone();
    let plain = fx.settings();
    let reach = || agent_client::reach::Reach::default().with_offered(agent_client::workflow_tools::offered());
    fx.conv.borrow_mut().settings = agent_client::presets::apply_conversation_preset_settings(&plain, &body, &reach());
    fx.conv.borrow_mut().preset_id = "preset_a".into();
    assert_eq!(on(&fx), ["draw"]);
    let mut deleted = offered(ToolSpec::default());
    deleted.workflows[0].tools.remove(0);
    offer(deleted);
    fx.conv.borrow_mut().settings = agent_client::presets::apply_conversation_preset_settings(&plain, &body, &reach());
    assert!(on(&fx).is_empty());
    rig.click(&mut app, &view, ("nav", CONV, Page::Presets));
    assert!(rig.shows("applied:Alpha"), "{:?}", rig.said());
    rig.click(&mut app, &view, ("nav", CONV, Page::Workflows));

    // While the cache is warm, undoing brings back the very tools it was built with: here both versions of one.
    offer(offered(tool_spec("draw", &["prompt"])));
    let old = agent_client::workflow_tools::offered().unwrap();
    let told = declared(&old.pick(&[], &old.workflows[0], 3), Some(&old));
    offer(offered(tool_spec("draw", &["prompt", "size"])));
    let new = agent_client::workflow_tools::offered().unwrap();
    let both = declared(&new.pick(&told, &new.workflows[0], 3), Some(&new));
    let lock = ConversationToolLock { tools: vec!["draw".into(), "draw_2".into()], ..warm(&mut app, false) };
    fx.conv.borrow_mut().settings = plain;
    fx.conv.borrow_mut().settings.workflow_tools = both.clone();
    fx.conv.borrow_mut().settings.tool_lock = Some(lock);
    rig.frame(&mut app, &view);
    rig.click(&mut app, &view, row(0, 3));
    assert_eq!(on(&fx), ["draw"]);
    rig.click(&mut app, &view, ("cache-undo", CONV));
    assert_eq!(fx.settings().workflow_tools, both);

    // Found by the pane's own search.
    offer(offered(tool_spec("draw", &["prompt"])));
    rig.type_into(&mut app, &view, ("settings-search", CONV.to_owned()), "sing");
    assert!(rig.shows("音乐机 / 配乐"), "{:?}", rig.said());
}

// ---------------------------------------------------------------- web

#[test]
fn edits_search_provider_behavior_as_a_conversation_only_patch() {
    let (mut rig, mut app) = start("web-patch");
    select_model(&mut app, provider("p1", "Provider", "anthropic", &[("m1", &[])]));
    app.doc.assets.web_search = serde_json::from_value(json!({ "providers": [{ "kind": "tavily", "enabled": true }] })).unwrap();
    let fx = Fx::new(|s| s.web_search_enabled = true);
    let view = fx.view(Page::Web);
    rig.click(&mut app, &view, trigger_key(("web-backend-menu", "conv1:search-provider")));
    rig.click(&mut app, &view, row_key(("web-backend-menu", "conv1:search-provider"), "tavily"));
    assert!(fx.called("conversation-only"));
    assert_eq!(fx.settings().web_search.provider, SearchProviderSelection::Explicit { provider_kind: SearchProviderKind::Tavily });
}

#[test]
fn opens_the_native_rows_into_the_messages_tool_versions_on_a_messages_model() {
    let (mut rig, mut app) = start("web-versions");
    select_model(&mut app, provider("p1", "Provider", "anthropic", &[("m1", &[])]));
    let fx = Fx::new(|s| s.web_search_enabled = true);
    let view = fx.view(Page::Web);
    rig.frame(&mut app, &view);
    assert!(rig.shows("web_search_20250305"), "the menu names the version actually sent: {:?}", rig.said());
    rig.click(&mut app, &view, trigger_key(("web-backend-menu", "conv1:search-provider")));
    rig.click(&mut app, &view, row_key(("web-backend-menu", "conv1:search-provider"), "native"));
    rig.click(&mut app, &view, row_key(("web-backend-menu", "conv1:search-provider"), "web_search_20260209"));
    assert_eq!(fx.settings().web_search.native_search_tool, model::NativeSearchTool::WebSearch20260209);
    assert_eq!(fx.settings().web_search.provider, SearchProviderSelection::Native);
}

#[test]
fn says_plain_native_off_messages_and_keeps_the_chosen_versions() {
    let (mut rig, mut app) = start("web-plain");
    select_model(&mut app, provider("p1", "Provider", "openai_responses", &[("m1", &[])]));
    let fx = Fx::new(|s| {
        s.web_search_enabled = true;
        s.web_search.native_search_tool = model::NativeSearchTool::WebSearch20260209;
    });
    let view = fx.view(Page::Web);
    rig.click(&mut app, &view, trigger_key(("web-backend-menu", "conv1:search-provider")));
    // The versions can be chosen whatever the model: the settings are for any.
    rig.click(&mut app, &view, row_key(("web-backend-menu", "conv1:search-provider"), "native"));
    rig.click(&mut app, &view, row_key(("web-backend-menu", "conv1:search-provider"), "web_search_20260209"));
    assert_eq!(fx.settings().web_search.native_search_tool, model::NativeSearchTool::WebSearch20260209);
}

#[test]
fn pins_both_native_backends_once_they_have_been_used() {
    let (mut rig, mut app) = start("web-pin");
    let lock = ConversationToolLock { search_provider: Some(SearchProviderSelection::Native), fetch_provider: Some(FetchProviderSelection::Native), ..warm(&mut app, true) };
    let fx = Fx::new(move |s| {
        s.web_search_enabled = true;
        s.tool_lock = Some(lock);
    });
    let view = fx.view(Page::Web);
    rig.frame(&mut app, &view);
    assert!(rig.shows_containing("本对话已经用原生后端跑过了"), "{:?}", rig.said());
    // A settled switch is held with the selector under it.
    rig.click(&mut app, &view, ("switch", "conv1:web-search"));
    assert!(fx.settings().web_search_enabled);
    assert_eq!(fx.settings().web_search.provider, SearchProviderSelection::Native);
    rig.click(&mut app, &view, trigger_key(("web-backend-menu", "conv1:fetch-provider")));
    assert!(!rig.exists(row_key(("web-backend-menu", "conv1:fetch-provider"), "native")));
}

#[test]
fn moves_a_host_run_backend_while_warm_and_says_what_it_costs() {
    let (mut rig, mut app) = start("web-cache");
    app.doc.assets.web_search = serde_json::from_value(json!({ "providers": [{ "kind": "tavily", "enabled": true }, { "kind": "exa", "enabled": true }] })).unwrap();
    let tavily = SearchProviderSelection::Explicit { provider_kind: SearchProviderKind::Tavily };
    let lock = ConversationToolLock { web_search: true, search_backend: Some(tavily.clone()), ..warm(&mut app, true) };
    let fx = Fx::new(move |s| {
        s.web_search_enabled = true;
        s.web_search.provider = tavily;
        s.tool_lock = Some(lock);
    });
    let view = fx.view(Page::Web);
    rig.click(&mut app, &view, trigger_key(("web-backend-menu", "conv1:search-provider")));
    rig.click(&mut app, &view, row_key(("web-backend-menu", "conv1:search-provider"), "exa"));
    assert_eq!(fx.settings().web_search.provider, SearchProviderSelection::Explicit { provider_kind: SearchProviderKind::Exa });
    assert!(rig.shows(REBUILDS));
    assert!(fx.called("conversation-only"), "the web backends are written the conversation-only way");
}

#[test]
fn flips_web_access_with_the_legs_in_one_conversation_only_patch() {
    let (mut rig, mut app) = start("web-flip");
    select_model(&mut app, provider("p1", "Provider", "anthropic", &[("m1", &[])]));
    let fx = Fx::new(|s| s.web_search_enabled = false);
    let view = fx.view(Page::Web);
    rig.click(&mut app, &view, ("switch", "conv1:web-search"));
    let s = fx.settings();
    assert!(s.web_search_enabled);
    assert_eq!(s.web_search.provider, SearchProviderSelection::Native);
    assert_eq!(s.web_search.fetch_provider, FetchProviderSelection::Disabled, "the other leg must not quietly come back with it");
    assert_eq!(fx.call_count("conversation-only"), 1);
    // Off with the last leg that names a backend, leaving that backend in place.
    rig.click(&mut app, &view, ("switch", "conv1:web-search"));
    assert!(!fx.settings().web_search_enabled);
    assert_eq!(fx.settings().web_search.provider, SearchProviderSelection::Native);
}

/// The same settings on three kinds of model: the switches stand where they were left, and the word beside each says who does it.
#[test]
fn a_model_changes_nothing_on_the_web_page_but_who_does_it() {
    let (mut rig, mut app) = start("web-any-model");
    app.doc.assets.web_search = serde_json::from_value(json!({ "providers": [{ "kind": "exa-mcp", "enabled": true }, { "kind": "jina", "enabled": true }] })).unwrap();
    let fx = Fx::new(|s| s.web_search_enabled = true);
    let before = fx.settings();
    let view = fx.view(Page::Web);
    for (family, said) in [("anthropic", ["web_search_20250305", "web_fetch_20250910"]), ("openai_responses", ["原生用模型自带的搜索；模型没有的，由已启用的提供商代替。", "这个模型在搜索时自己读网页。"]), ("openai_chat", ["这个模型没有自带的，由 ExaMCP 代替。", "这个模型没有自带的，由 Jina 代替。"])] {
        select_model(&mut app, provider(family, "Provider", family, &[("m1", &[])]));
        rig.frame(&mut app, &view);
        assert!(rig.shows("网页搜索已开启") && rig.shows("网页抓取已开启"), "{family}: {:?}", rig.said());
        for words in said {
            assert!(rig.shows(words), "{family}: {words} missing from {:?}", rig.said());
        }
    }
    assert!(rig.shows("原生 · ExaMCP") && rig.shows("原生 · Jina"), "who does it is on the page: {:?}", rig.said());
    assert_eq!(fx.settings(), before);
    // Off and on again on a model that has none of its own is native still.
    rig.click(&mut app, &view, ("switch", "conv1:web-fetch"));
    assert_eq!(fx.settings().web_search.fetch_provider, FetchProviderSelection::Disabled);
    rig.click(&mut app, &view, ("switch", "conv1:web-fetch"));
    assert_eq!(fx.settings().web_search.fetch_provider, FetchProviderSelection::Native);
    // With nobody to do it, it says so.
    app.doc.assets.web_search = serde_json::from_value(json!({ "providers": [] })).unwrap();
    rig.frame(&mut app, &view);
    assert!(rig.shows_containing("也没有启用能代替的提供商"), "{:?}", rig.said());
}

#[test]
fn asks_for_a_repair_when_the_chosen_provider_is_off_or_unknown() {
    let (mut rig, mut app) = start("web-repair");
    select_model(&mut app, provider("p1", "Provider", "anthropic", &[("m1", &[])]));
    let fx = Fx::new(|s| {
        s.web_search_enabled = true;
        s.web_search.provider = SearchProviderSelection::Explicit { provider_kind: SearchProviderKind::Tavily };
        s.web_search.fetch_provider = FetchProviderSelection::Unavailable;
    });
    let view = fx.view(Page::Web);
    rig.frame(&mut app, &view);
    assert!(rig.shows("请修复搜索提供商"));
    assert!(rig.shows("请修复抓取提供商"));
}

#[test]
fn shows_a_stored_count_through_the_backends_ceiling_and_clamps_what_is_typed() {
    let (mut rig, mut app) = start("web-numbers");
    select_model(&mut app, provider("p1", "Provider", "anthropic", &[("m1", &[])]));
    app.doc.assets.web_search = serde_json::from_value(json!({ "providers": [{ "kind": "tavily", "enabled": true }] })).unwrap();
    let fx = Fx::new(|s| {
        s.web_search_enabled = true;
        s.web_search.provider = SearchProviderSelection::Explicit { provider_kind: SearchProviderKind::Tavily };
        s.web_search.max_results = 30;
    });
    let view = fx.view(Page::Web);
    rig.frame(&mut app, &view);
    assert!(rig.shows("20"), "shown through the ceiling: {:?}", rig.said());
    assert!(!rig.shows("搜索结果压缩"), "Tavily has no content-length parameter");
    assert_eq!(fx.settings().web_search.max_results, 30, "and not rewritten");
    rig.type_into(&mut app, &view, ("number", "conv1:max-results"), "7");
    // The field held "20", so typing appends: 207 clamps to the ceiling.
    assert_eq!(fx.settings().web_search.max_results, 20);
}

#[test]
fn shows_jinas_floor_on_a_smaller_stored_compression_and_never_lifts_zero() {
    let (mut rig, mut app) = start("web-floor");
    select_model(&mut app, provider("p1", "Provider", "openai_responses", &[("m1", &[])]));
    app.doc.assets.web_search = serde_json::from_value(json!({ "providers": [{ "kind": "jina", "enabled": true }] })).unwrap();
    let jina = SearchProviderSelection::Explicit { provider_kind: SearchProviderKind::Jina };
    let fx = Fx::new(move |s| {
        s.web_search_enabled = true;
        s.web_search.provider = jina;
        s.web_search.compression_cutoff = 100;
    });
    let view = fx.view(Page::Web);
    rig.frame(&mut app, &view);
    assert!(rig.shows("500"), "{:?}", rig.said());
    assert!(rig.shows("搜索结果压缩"));
    fx.conv.borrow_mut().settings.web_search.compression_cutoff = 0;
    rig.frame(&mut app, &view);
    assert!(rig.shows("0"));
}

#[test]
fn draws_the_domain_filter_only_while_either_leg_is_on_and_edits_each_list() {
    let (mut rig, mut app) = start("web-domains");
    select_model(&mut app, provider("p1", "Provider", "anthropic", &[("m1", &[])]));
    let fx = Fx::new(|s| s.web_search_enabled = false);
    let view = fx.view(Page::Web);
    rig.frame(&mut app, &view);
    assert!(!rig.shows("域名过滤"));
    fx.conv.borrow_mut().settings.web_search_enabled = true;
    rig.frame(&mut app, &view);
    assert!(rig.shows("域名过滤"));
    rig.click(&mut app, &view, ("domain-edit", "conv1"));
    assert!(rig.shows("域名名单"));
    assert!(rig.shows("黑名单"));
    rig.type_into(&mut app, &view, ("domain-rules", "conv1", agent_settings_conv::advanced::DomainList::Exclude), "*://ads.example/*\n\n  *://b.example/*  ");
    assert_eq!(fx.settings().web_search.exclude_domains, vec!["*://ads.example/*", "*://b.example/*"]);
    assert!(fx.settings().web_search.include_domains.is_empty());
    assert_eq!(fx.settings().web_search.domain_filter, model::SearchDomainFilterMode::Off, "writing a list chooses nothing");
    rig.click(&mut app, &view, ("domain-list", "conv1", "include"));
    rig.type_into(&mut app, &view, ("domain-rules", "conv1", agent_settings_conv::advanced::DomainList::Include), "/x/");
    assert_eq!(fx.settings().web_search.include_domains, vec!["/x/"]);
    rig.frame(&mut app, &view);
    assert!(!rig.shows("过滤 2 / 允许 1"), "nothing counts the rules beside the title: {:?}", rig.said());
}

#[test]
fn a_title_stays_where_it_is_when_its_control_goes_to_a_line_of_its_own_or_grows() {
    use agent_settings_conv::widgets::{name, setting_row};
    let (mut rig, mut app) = start("title-line");
    let mut at = |width: f32, control: (f32, f32)| {
        let view = move |_: &mut App| col().child(col().w(width).child(setting_row("row", row().child(name("Title").key("title")), div().key("control").size(control.0, control.1))));
        rig.frame(&mut app, &view);
        (rig_rect("title").y - rig_rect("row").y, rig_rect("title").h, rig_rect("control"), rig_rect("row"))
    };
    let (beside, line, control, row_) = at(600.0, (240.0, 28.0));
    assert_eq!((row_.h, beside + line * 0.5), (44.0, 22.0), "beside its control, both in the middle of the row");
    assert_eq!(control.y + control.h * 0.5, row_.y + 22.0);
    let (_, _, control, row_) = at(300.0, (240.0, 28.0));
    assert_eq!((row_.h, control.y + control.h * 0.5), (44.0, row_.y + 22.0), "there is room for both, so they share the line");
    let (wrapped, _, control, row_) = at(260.0, (240.0, 28.0));
    assert_eq!(wrapped, beside, "the control went down, the title stayed");
    assert!(control.y >= row_.y + wrapped + line && row_.h > 60.0, "{control:?} {row_:?}");
    assert_eq!(at(600.0, (240.0, 70.0)).0, beside, "nor does a higher control beside it move it");
}

#[test]
fn picks_the_domain_filter_with_three_buttons_side_by_side() {
    let (mut rig, mut app) = start("web-domain-mode");
    select_model(&mut app, provider("p1", "Provider", "anthropic", &[("m1", &[])]));
    let fx = Fx::new(|s| s.web_search_enabled = true);
    let view = fx.view(Page::Web);
    rig.click(&mut app, &view, ("domain-filter", "conv1", "include"));
    assert_eq!(fx.settings().web_search.domain_filter, model::SearchDomainFilterMode::Include);
    rig.click(&mut app, &view, ("domain-filter", "conv1", "exclude"));
    assert_eq!(fx.settings().web_search.domain_filter, model::SearchDomainFilterMode::Exclude);
    rig.click(&mut app, &view, ("domain-filter", "conv1", "off"));
    assert_eq!(fx.settings().web_search.domain_filter, model::SearchDomainFilterMode::Off);
    let (edit, count_row, exclude, off) = (rig_rect(("domain-edit", "conv1")), rig_rect(("domain-row", "conv1")), rig_rect(("domain-filter", "conv1", "exclude")), rig_rect(("domain-filter", "conv1", "off")));
    assert!(edit.right() <= exclude.x, "the way in to the lists sits to the left of the buttons: {edit:?} {exclude:?}");
    assert!((exclude.y - off.y).abs() < 0.5, "side by side");
    assert!(off.right() <= count_row.right());
}

#[test]
fn names_a_legs_backend_beside_its_switch_and_goes_dark_with_it() {
    let (mut rig, mut app) = start("web-word");
    select_model(&mut app, provider("p1", "Provider", "anthropic", &[("m1", &[])]));
    app.doc.assets.web_search = serde_json::from_value(json!({ "providers": [{ "kind": "tavily", "enabled": true }] })).unwrap();
    let tavily = SearchProviderSelection::Explicit { provider_kind: SearchProviderKind::Tavily };
    let chosen = tavily.clone();
    let fx = Fx::new(move |s| {
        s.web_search_enabled = true;
        s.web_search.provider = chosen;
    });
    let view = fx.view(Page::Web);
    let menu = ("web-backend-menu", "conv1:search-provider");
    rig.frame(&mut app, &view);
    rig.frame(&mut app, &view);
    assert!(rig_rect(trigger_key(menu)).right() <= rig_rect(("switch", "conv1:web-search")).x, "the word is to the left of the switch");
    assert!(!rig.shows("搜索提供商"), "no second layer under the switch");
    // Off, it still names what would come back, and opens nothing.
    rig.click(&mut app, &view, ("switch", "conv1:web-search"));
    assert_eq!(fx.settings().web_search.provider, SearchProviderSelection::Disabled);
    rig.frame(&mut app, &view);
    assert!(rig.shows("Tavily"), "{:?}", rig.said());
    rig.click(&mut app, &view, trigger_key(menu));
    assert!(!rig.exists(row_key(menu, "tavily")));
    // On again, the same word opens its menu.
    rig.click(&mut app, &view, ("switch", "conv1:web-search"));
    assert_eq!(fx.settings().web_search.provider, tavily);
    rig.click(&mut app, &view, trigger_key(menu));
    assert!(rig.exists(row_key(menu, "tavily")));
}

#[test]
fn stacks_the_items_of_a_settings_page_with_a_hairline_between() {
    let (mut rig, mut app) = start("advanced-gaps");
    // (one that takes tools as it goes, which the row of their discovery is for)
    select_model(&mut app, provider("p1", "Provider", "anthropic", &[("m1", &["tool_append"])]));
    app.doc.assets.web_search = serde_json::from_value(json!({ "providers": [{ "kind": "jina", "enabled": true }] })).unwrap();
    let fx = Fx::new(|s| {
        s.web_search_enabled = true;
        s.web_search.provider = SearchProviderSelection::Explicit { provider_kind: SearchProviderKind::Jina };
    });
    let view = fx.view(Page::Web);
    let check = |rows: Vec<fluent::Rect>| {
        for pair in rows.windows(2) {
            assert!((pair[1].y - pair[0].bottom()).abs() < 0.5, "{:?} {:?}", pair[0], pair[1]);
        }
    };
    rig.frame(&mut app, &view);
    rig.frame(&mut app, &view);
    check(vec![
        rig_rect(("switch-row", "conv1:web-search")),
        rig_rect(("number-row", "conv1:max-results")),
        rig_rect(("number-row", "conv1:search-compression")),
        rig_rect(("switch-row", "conv1:web-fetch")),
        rig_rect(("number-row", "conv1:fetch-compression")),
        rig_rect(("domain-row", "conv1")),
    ]);
    rig.click(&mut app, &view, ("nav", CONV, Page::Memory));
    check(vec![rig_rect(("switch-row", "conv1:global-memory")), rig_rect(("switch-row", "conv1:project-memory"))]);
    rig.click(&mut app, &view, ("nav", CONV, Page::Prompt));
    check(vec![rig_rect(("switch-row", "conv1:environment-prompt")), rig_rect(("host-message-row", "conv1")), rig_rect(("switch-row", "conv1:skill-tool")), rig_rect(("switch-row", "conv1:tool-discovery"))]);
}

// ---------------------------------------------------------------- tool descriptions

fn with_profiles(app: &mut App) {
    app.doc.capabilities.tool_description_files = vec![builtin("tooldesc_builtin_concise_en_us", "Korat concise"), builtin("tooldesc_builtin_en_us", "Korat guided"), resource("file_a", "Mine A", None), resource("file_b", "Mine B", None)];
}

#[test]
fn picks_one_tool_description_file_at_a_time_and_lists_no_row_for_the_builtin() {
    let (mut rig, mut app) = start("profiles");
    with_profiles(&mut app);
    let fx = Fx::new(|_| {});
    let view = fx.view(Page::Prompt);
    rig.frame(&mut app, &view);
    assert!(!rig.shows("Korat concise"), "selecting none already is it");
    assert!(rig.shows("radio:off") && !rig.shows("radio:on"), "one of a list: radio dots");
    rig.click(&mut app, &view, row_of("toolDescriptions", "file_a"));
    assert_eq!(fx.settings().tool_description_file_id.as_deref(), Some("file_a"));
    rig.click(&mut app, &view, row_of("toolDescriptions", "file_b"));
    assert_eq!(fx.settings().tool_description_file_id.as_deref(), Some("file_b"));
    rig.click(&mut app, &view, row_of("toolDescriptions", "file_b"));
    assert_eq!(fx.settings().tool_description_file_id, None);
    assert!(!rig.shows("radio:on"));
}

#[test]
fn reads_a_conversation_naming_the_builtin_or_the_retired_one_as_having_picked_nothing() {
    let (mut rig, mut app) = start("profiles-retired");
    with_profiles(&mut app);
    for id in ["tooldesc_builtin_concise_en_us", "tooldesc_builtin_en_us"] {
        let fx = Fx::new(|s| s.tool_description_file_id = Some(id.to_owned()));
        let view = fx.view(Page::Prompt);
        rig.frame(&mut app, &view);
        assert!(!rig.shows("radio:on"));
        assert!(!rig.shows("已失效"));
    }
}

#[test]
fn locks_every_tool_description_row_while_warm_and_says_what_changing_it_costs() {
    let (mut rig, mut app) = start("profiles-warm");
    with_profiles(&mut app);
    let lock = ConversationToolLock { prompt_profile: Some("tooldesc_builtin_concise_en_us".into()), ..warm(&mut app, true) };
    let fx = Fx::new(move |s| s.tool_lock = Some(lock));
    let view = fx.view(Page::Prompt);
    rig.frame(&mut app, &view);
    assert!(rig.shows("cache-lock"));
    rig.click(&mut app, &view, row_of("toolDescriptions", "file_a"));
    assert_eq!(fx.settings().tool_description_file_id.as_deref(), Some("file_a"));
    assert!(rig.shows(REBUILDS));
}

#[test]
fn keeps_a_tool_description_id_the_catalog_lost_as_a_dangling_row_that_unticks_without_asking() {
    let (mut rig, mut app) = start("profiles-dangling");
    with_profiles(&mut app);
    let lock = ConversationToolLock { prompt_profile: Some("file_gone".into()), ..warm(&mut app, true) };
    let fx = Fx::new(move |s| {
        s.tool_description_file_id = Some("file_gone".into());
        s.tool_lock = Some(lock);
    });
    let view = fx.view(Page::Prompt);
    rig.frame(&mut app, &view);
    assert!(rig.shows("已失效"));
    assert!(rig.shows_containing("运行时用的是内置的 Korat concise"));
    rig.click(&mut app, &view, catalog_row_key("", "file_gone"));
    assert!(!rig.shows(REBUILDS));
    assert_eq!(fx.settings().tool_description_file_id, None);
}

#[test]
fn says_a_selected_tool_description_file_with_nothing_usable_falls_back_to_the_builtin() {
    let (mut rig, mut app) = start("profiles-unusable");
    let mut broken = resource("file_x", "Broken", None);
    broken.available = false;
    app.doc.capabilities.tool_description_files = vec![broken];
    let fx = Fx::new(|s| s.tool_description_file_id = Some("file_x".into()));
    let view = fx.view(Page::Prompt);
    rig.frame(&mut app, &view);
    assert!(rig.shows_containing("已选择，但文件里没有可用条目"), "{:?}", rig.said());
    assert!(rig.shows("不可用"));
}

#[test]
fn draws_only_the_global_section_on_the_tool_descriptions_page_and_opens_its_folder() {
    let (mut rig, mut app) = start("profiles-global");
    with_profiles(&mut app);
    let fx = Fx::new(|_| {});
    *fx.workspaces.borrow_mut() = Some(vec![CapabilityWorkspace { number: 1, key: "local|/w/a".into(), machine: None, path: "/w/a".into() }]);
    let view = fx.view(Page::Prompt);
    rig.frame(&mut app, &view);
    assert!(!rig.shows("/w/a"));
    rig.click(&mut app, &view, ("reveal", "catalog:conv1:toolDescriptions", "global"));
    assert!(fx.called("reveal:toolDescriptions:"));
}

// ---------------------------------------------------------------- capability pages

fn skills_catalog(app: &mut App) {
    app.doc.capabilities.skills = vec![resource("skill_a", "Alpha", None), resource("skill_b", "Beta", Some("local|/w/a")), resource("skill_other", "Other", Some("local|/w/other"))];
}

fn workspace_a() -> Vec<CapabilityWorkspace> {
    vec![CapabilityWorkspace { number: 1, key: "local|/w/a".into(), machine: None, path: "/w/a".into() }]
}

#[test]
fn divides_a_capability_page_into_the_global_level_and_each_workspace() {
    let (mut rig, mut app) = start("sections");
    skills_catalog(&mut app);
    let fx = Fx::new(|s| s.skill_ids = vec!["skill_a".into()]);
    *fx.workspaces.borrow_mut() = Some(workspace_a());
    let view = fx.view(Page::Skills);
    rig.frame(&mut app, &view);
    assert!(rig.shows("全局"));
    assert!(rig.shows("~/.korat/agent"));
    assert!(rig.shows("/w/a"));
    assert!(rig.shows("Alpha"));
    assert!(rig.shows("Beta"));
    assert!(!rig.shows("Other"), "a workspace this conversation does not have is not its to pick");
    assert!(rig.shows("技能 1"), "the rail counts what is ticked: {:?}", rig.said());
}

#[test]
fn offers_a_draft_with_no_project_the_global_level_alone() {
    let (mut rig, mut app) = start("sections-draft");
    skills_catalog(&mut app);
    let fx = Fx::new(|s| s.skill_ids = vec!["skill_b".into()]);
    let view = fx.view(Page::Skills);
    rig.frame(&mut app, &view);
    assert!(rig.shows("Alpha"));
    assert!(!rig.shows("Beta"));
    assert!(rig.shows("已失效"), "selected in a workspace this draft does not have");
}

#[test]
fn searches_a_catalog_by_name_description_and_path() {
    let (mut rig, mut app) = start("search");
    skills_catalog(&mut app);
    let fx = Fx::new(|_| {});
    *fx.workspaces.borrow_mut() = Some(workspace_a());
    let view = fx.view(Page::Skills);
    rig.type_into(&mut app, &view, ("capability-search", "catalog:conv1:skills"), "somewhere/beta");
    assert!(rig.shows("Beta"));
    assert!(!rig.shows("Alpha"));
    assert!(!rig.shows("全局"), "a level with no match is not drawn");
    // Toggling what the search shows works, and no drag-sort is on while it does.
    rig.click(&mut app, &view, catalog_row_key(&format!("catalog:{CONV}:skills:local|/w/a"), "skill_b"));
    assert_eq!(fx.settings().skill_ids, vec!["skill_b"]);
    let fx2 = Fx::new(|_| {});
    fx2.conv.borrow_mut().id = "conv-empty".into();
    let view2 = fx2.view(Page::Skills);
    rig.type_into(&mut app, &view2, ("capability-search", "catalog:conv-empty:skills"), "nothing-like-this");
    assert!(rig.shows("没有匹配的条目"));
}

#[test]
fn keeps_a_selected_capability_that_has_vanished_from_the_catalog() {
    let (mut rig, mut app) = start("dangling");
    let fx = Fx::new(|s| {
        s.skill_ids = vec!["gone".into()];
        s.hook_ids = vec!["gone_hook".into()];
    });
    let view = fx.view(Page::Skills);
    rig.frame(&mut app, &view);
    assert!(rig.shows("gone"));
    assert!(rig.shows("已失效"));
    assert!(rig.shows_containing("已不存在，会略过它。点一下就清掉。"));
    // (a hook is no other: what is gone is gone without)
    rig.click(&mut app, &view, ("nav", CONV, Page::Hooks));
    assert!(rig.shows("已失效") && rig.shows_containing("已不存在，会略过它。点一下就清掉。"), "{:?}", rig.said());
}

#[test]
fn unticks_a_dangling_mcp_row_on_a_model_that_cannot_append_from_the_lock_as_well_without_asking() {
    let (mut rig, mut app) = start("dangling-lock");
    let lock = ConversationToolLock { mcp_ids: vec!["gone".into(), "kept".into()], ..warm(&mut app, false) };
    let fx = Fx::new(move |s| {
        s.mcp_ids = vec!["gone".into()];
        s.tool_lock = Some(lock);
    });
    let view = fx.view(Page::Mcp);
    rig.click(&mut app, &view, catalog_row_key("", "gone"));
    assert!(!rig.shows(REBUILDS));
    let s = fx.settings();
    assert!(s.mcp_ids.is_empty());
    assert_eq!(s.tool_lock.unwrap().mcp_ids, vec!["kept"], "nothing the cache was built from any more");
}

#[test]
fn locks_a_skill_the_warm_cache_holds_and_says_what_dropping_it_costs() {
    let (mut rig, mut app) = start("skill-warm");
    app.doc.capabilities.skills = vec![resource("skill_a", "Alpha", None), resource("skill_b", "Beta", None)];
    let lock = ConversationToolLock { skill_ids: vec!["skill_a".into()], ..warm(&mut app, true) };
    let fx = Fx::new(move |s| {
        s.skill_ids = vec!["skill_a".into()];
        s.tool_lock = Some(lock);
    });
    let view = fx.view(Page::Skills);
    rig.frame(&mut app, &view);
    assert!(rig.shows("cache-lock"));
    // An entry the last request carried is not deleted out from under it: its delete is held, and says why.
    row_action(&mut rig, &mut app, &view, &format!("catalog:{CONV}:skills"), "skill_a", "delete");
    assert!(!rig.shows("删除「Alpha」？"));
    assert!(rig.shows("上一次请求还带着它，缓存凉了再删。"), "{:?}", rig.said());
    rig.press(&mut app, &view, Key::Escape, false);
    // Adding a skill arrives as a host notice, so it costs nothing.
    rig.click(&mut app, &view, row_of("skills", "skill_b"));
    assert!(!rig.shows(REBUILDS));
    assert_eq!(fx.settings().skill_ids, vec!["skill_a", "skill_b"]);
    rig.click(&mut app, &view, row_of("skills", "skill_a"));
    assert!(rig.shows(REBUILDS));
    assert_eq!(fx.settings().skill_ids, vec!["skill_b"]);
}

#[test]
fn offers_the_skill_delivery_switch_below_the_list_whether_or_not_a_skill_is_selected() {
    let (mut rig, mut app) = start("skill-delivery");
    let fx = Fx::new(|_| {});
    let view = fx.view(Page::Skills);
    rig.frame(&mut app, &view);
    assert!(rig.shows("尚未发现技能"), "{:?}", rig.said());
    assert!(rig.shows("技能按需加载"));
    assert!(rig.shows("拼进提示词"));
    rig.click(&mut app, &view, ("switch", "conv1:skill-tool"));
    assert!(fx.settings().skill_tool_enabled);
    assert!(rig.shows("按需加载"));
}

#[test]
fn offers_tool_discovery_on_every_model_and_says_what_one_that_takes_no_tool_midway_gets() {
    let (mut rig, mut app) = start("discovery");
    select_model(&mut app, provider("p1", "Provider", "openai_chat", &[("m1", &[])]));
    let fx = Fx::new(|s| s.mcp_tool_discovery_enabled = true);
    let view = fx.view(Page::Mcp);
    rig.frame(&mut app, &view);
    assert!(rig.shows("MCP 工具按需加载") && rig.shows("按需取回"), "{:?}", rig.said());
    let midway = "现在用的模型不能中途加工具";
    assert!(rig.shows_containing(midway));
    select_model(&mut app, provider("p2", "Claude", "anthropic", &[("m2", &["tool_append"])]));
    rig.frame(&mut app, &view);
    assert!(rig.shows("MCP 工具按需加载") && !rig.shows_containing(midway), "{:?}", rig.said());
    assert!(fx.settings().mcp_tool_discovery_enabled, "not rewritten");
}

#[test]
fn offers_tool_discovery_and_locks_it_once_a_request_went_out_with_it() {
    let (mut rig, mut app) = start("discovery-warm");
    let lock = ConversationToolLock { mcp_tool_discovery: true, ..warm(&mut app, true) };
    let fx = Fx::new(move |s| {
        s.mcp_tool_discovery_enabled = true;
        s.tool_lock = Some(lock);
    });
    let view = fx.view(Page::Mcp);
    rig.click(&mut app, &view, ("switch", "conv1:tool-discovery"));
    assert!(!fx.settings().mcp_tool_discovery_enabled);
    assert!(rig.shows(REBUILDS));
}

#[test]
fn locks_the_whole_tool_surface_on_a_model_that_cannot_append_and_leaves_skills_free() {
    let (mut rig, mut app) = start("whole-surface");
    app.doc.capabilities.skills = vec![resource("skill_a", "Alpha", None)];
    let lock = warm(&mut app, false);
    let fx = Fx::new(move |s| {
        s.enabled_tools = vec![];
        s.tool_lock = Some(lock);
    });
    let view = fx.view(Page::Tools);
    rig.click(&mut app, &view, tool_row_key(CONV, "read"));
    assert!(rig.shows(REBUILDS), "adding one rewrites the declared list here");
    assert_eq!(fx.settings().enabled_tools, vec!["read"]);
    rig.click(&mut app, &view, ("cache-undo", CONV));
    assert!(fx.settings().enabled_tools.is_empty());
    rig.click(&mut app, &view, ("nav", CONV, Page::Skills));
    rig.click(&mut app, &view, row_of("skills", "skill_a"));
    assert!(!rig.shows(REBUILDS), "skills are not tools");
    assert_eq!(fx.settings().skill_ids, vec!["skill_a"]);
}

#[test]
fn locks_the_tools_the_warm_cache_holds_where_they_stand() {
    let (mut rig, mut app) = start("tools-warm");
    let lock = ConversationToolLock { tools: vec!["read".into()], ..warm(&mut app, true) };
    let fx = Fx::new(move |s| {
        s.enabled_tools = vec!["read".into()];
        s.tool_lock = Some(lock);
    });
    let view = fx.view(Page::Tools);
    rig.frame(&mut app, &view);
    assert!(rig.shows("cache-lock"));
    assert!(rig.shows("checkbox:on"), "the lock leaves the check box to say it is on");
    rig.click(&mut app, &view, tool_row_key(CONV, "write"));
    assert!(!rig.shows(REBUILDS), "adding on a model that appends tools costs nothing");
    rig.click(&mut app, &view, tool_row_key(CONV, "read"));
    assert!(rig.shows(REBUILDS));
}

#[test]
fn draws_a_tool_that_is_off_orange_while_the_transcript_holds_its_calls() {
    let (mut rig, mut app) = start("tools-called");
    let lock = ConversationToolLock { tools: vec!["read".into()], ..warm(&mut app, true) };
    let fx = Fx::new(move |s| {
        s.enabled_tools = vec!["read".into()];
        s.tool_lock = Some(lock);
    });
    let card: model::ContextItem = serde_json::from_value(json!({
        "kind": "tool",
        "id": "card_write",
        "toolName": "write",
        "modelTurnId": "turn_1",
        "input": {},
        "result": { "success": true, "output": "", "executedAt": "", "durationMs": 0 },
        "createdAt": "",
    }))
    .unwrap();
    fx.conv.borrow_mut().contexts.push(card);
    let view = fx.view(Page::Tools);
    rig.click(&mut app, &view, tool_row_key(CONV, "write"));
    assert!(rig.shows(REBUILDS), "its calls would come back into the prefix");
    assert!(fx.settings().enabled_tools.contains(&"write".to_owned()));
}

#[test]
fn tones_the_hooks_the_warm_cache_was_built_from_and_ignores_a_lock_that_never_recorded_them() {
    let (mut rig, mut app) = start("hooks-warm");
    app.doc.capabilities.hooks = vec![resource("hook_a", "Hook A", None)];
    let lock = ConversationToolLock { hook_ids: Some(vec!["hook_a".into()]), ..warm(&mut app, true) };
    let older = ConversationToolLock { hook_ids: None, ..lock.clone() };
    let fx = Fx::new(move |s| {
        s.hook_ids = vec!["hook_a".into()];
        s.tool_lock = Some(lock);
    });
    let view = fx.view(Page::Hooks);
    rig.click(&mut app, &view, row_of("hooks", "hook_a"));
    assert!(rig.shows(REBUILDS));
    let fx = Fx::new(move |s| {
        s.hook_ids = vec!["hook_a".into()];
        s.tool_lock = Some(older);
    });
    fx.conv.borrow_mut().id = "conv-old".into();
    let view = fx.view(Page::Hooks);
    rig.click(&mut app, &view, catalog_row_key("catalog:conv-old:hooks:global", "hook_a"));
    assert!(!rig.shows(REBUILDS));
    assert!(fx.settings().hook_ids.is_empty());
}

#[test]
fn rescans_on_mount_and_from_the_toolbar_of_every_capability_page() {
    let (mut rig, mut app) = start("rescan");
    let fx = Fx::new(|_| {});
    let view = fx.view(Page::Skills);
    rig.frame(&mut app, &view);
    rig.frame(&mut app, &view);
    assert_eq!(fx.call_count("rescan"), 1, "once per mounted pane");
    rig.click(&mut app, &view, ("rescan", "catalog:conv1:skills"));
    assert_eq!(fx.call_count("rescan"), 2);
    rig.click(&mut app, &view, ("nav", CONV, Page::Hooks));
    rig.click(&mut app, &view, ("rescan", "catalog:conv1:hooks"));
    assert_eq!(fx.call_count("rescan"), 3);
}

#[test]
fn opens_the_global_or_this_workspaces_config_folder() {
    let (mut rig, mut app) = start("reveal");
    let fx = Fx::new(|_| {});
    *fx.workspaces.borrow_mut() = Some(workspace_a());
    let view = fx.view(Page::Mcp);
    rig.click(&mut app, &view, ("reveal", "catalog:conv1:mcp", "global"));
    assert!(fx.called("reveal:mcp:"));
    rig.click(&mut app, &view, ("reveal", "catalog:conv1:mcp", "local|/w/a"));
    assert!(fx.called("reveal:mcp:local|/w/a"));
}

#[test]
fn tests_an_mcp_servers_connection_from_its_row_and_reports_what_came_back() {
    let (mut rig, mut app) = start("probe");
    let mut unavailable = resource("mcp_off", "Off", None);
    unavailable.available = false;
    app.doc.capabilities.mcps = vec![resource("mcp_a", "Alpha", None), unavailable];
    let fx = Fx::new(|_| {});
    *fx.probe.borrow_mut() = Some(Ok(McpProbeReport { ok: true, server_name: Some("srv".into()), server_version: Some("1.2".into()), tools: vec![json!({}), json!({})], ..Default::default() }));
    let view = fx.view(Page::Mcp);
    // An unavailable entry already carries the reason it cannot connect, so it offers no test.
    let off = row_menu_key(&format!("catalog:{CONV}:mcp"), "mcp_off");
    rig.click(&mut app, &view, trigger_key(off.clone()));
    assert!(!rig.exists(row_key(off, "probe")));
    rig.press(&mut app, &view, Key::Escape, false);
    row_action(&mut rig, &mut app, &view, &format!("catalog:{CONV}:mcp"), "mcp_a", "probe");
    assert!(rig.shows("2 个工具"), "{:?}", rig.said());
    assert!(rig.shows_containing("srv 1.2"), "who answered is said to a reader");
    // A re-test replaces the last result rather than layering onto it.
    *fx.probe.borrow_mut() = Some(Ok(McpProbeReport { ok: false, error: Some("refused".into()), logs: vec!["1".into(), "2".into(), "3".into(), "4".into(), "5".into(), "6".into()], ..Default::default() }));
    row_action(&mut rig, &mut app, &view, &format!("catalog:{CONV}:mcp"), "mcp_a", "probe");
    assert!(rig.shows("连接失败"));
    assert!(!rig.shows("2 个工具"));
    assert!(rig.shows_containing("refused\n2\n3\n4\n5\n6"), "the last few stderr lines: {:?}", rig.said());
}

#[test]
fn says_why_a_remote_workspaces_entries_are_missing() {
    let (mut rig, mut app) = start("unreadable");
    app.doc.capabilities.unreadable_levels = vec![model::UnreadableLevel { workspace_key: "ssh:m1|/srv".into(), message: "the machine did not answer".into() }];
    let fx = Fx::new(|_| {});
    *fx.workspaces.borrow_mut() = Some(vec![CapabilityWorkspace { number: 1, key: "ssh:m1|/srv".into(), machine: Some(model::RunTarget::Ssh { machine_id: "m1".into() }), path: "/srv".into() }]);
    let view = fx.view(Page::Skills);
    rig.frame(&mut app, &view);
    assert!(rig.shows("the machine did not answer"));
    assert!(rig.shows("已删除的机器"), "no such machine in the catalogue: {:?}", rig.said());
}

#[test]
fn deletes_a_catalog_entry_after_saying_what_goes_and_never_a_builtin() {
    let (mut rig, mut app) = start("delete");
    app.doc.capabilities.skills = vec![resource("skill_a", "Alpha", None), builtin("skill_sdk", "Korat SDK")];
    let fx = Fx::new(|_| {});
    let view = fx.view(Page::Skills);
    rig.frame(&mut app, &view);
    assert!(!rig.exists(trigger_key(row_menu_key(&format!("catalog:{CONV}:skills"), "skill_sdk"))), "a built-in has no copy of its own to remove, and nothing else to do to it");
    let dialog = hash_key(("capability-delete", "catalog:conv1:skills"));
    row_action(&mut rig, &mut app, &view, &format!("catalog:{CONV}:skills"), "skill_a", "delete");
    assert!(rig.shows("删除「Alpha」？"));
    assert!(rig.shows_containing("所有选了它的对话都会失去它"));
    rig.click(&mut app, &view, ("delete-cancel", dialog));
    assert!(!rig.shows("删除「Alpha」？"));
    assert_eq!(fx.call_count("delete:"), 0);
    row_action(&mut rig, &mut app, &view, &format!("catalog:{CONV}:skills"), "skill_a", "delete");
    rig.click(&mut app, &view, ("delete-confirm", dialog));
    assert!(fx.called("delete:skills:skill_a"));
    assert!(!rig.shows("删除「Alpha」？"));
    assert_eq!(app.doc.capabilities.skills[1].source, ResourceSource::Builtin);
}

#[test]
fn offers_no_delete_on_a_catalog_row_when_the_owner_cannot_route_one() {
    let (mut rig, mut app) = start("no-delete");
    app.doc.capabilities.skills = vec![resource("skill_a", "Alpha", None)];
    let fx = Fx::new(|_| {});
    *fx.routes_delete.borrow_mut() = false;
    let view = fx.view(Page::Skills);
    rig.frame(&mut app, &view);
    assert!(!rig.exists(trigger_key(row_menu_key(&format!("catalog:{CONV}:skills"), "skill_a"))), "nothing to do to it here but tick it");
}

#[test]
fn narrows_a_catalog_to_what_is_selected() {
    let (mut rig, mut app) = start("only-selected");
    app.doc.capabilities.skills = vec![resource("skill_a", "Alpha", None), resource("skill_b", "Beta", None)];
    let fx = Fx::new(|s| s.skill_ids = vec!["skill_b".into()]);
    let view = fx.view(Page::Skills);
    rig.click(&mut app, &view, ("capability-only-selected", "catalog:conv1:skills"));
    assert!(rig.shows("Beta"));
    assert!(!rig.shows("Alpha"));
    rig.click(&mut app, &view, row_of("skills", "skill_b"));
    assert!(rig.shows("还没有选中任何条目"), "{:?}", rig.said());
    rig.click(&mut app, &view, ("capability-only-selected", "catalog:conv1:skills"));
    assert!(rig.shows("Alpha") && rig.shows("Beta"));
}

#[test]
fn reorders_rows_by_drag_and_keyboard_keeps_them_within_their_level_and_remembers() {
    let (mut rig, mut app) = start("reorder");
    app.doc.capabilities.skills = vec![resource("a", "A", None), resource("b", "B", None), resource("c", "C", None)];
    let fx = Fx::new(|_| {});
    let view = fx.view(Page::Skills);
    let order = |app: &mut App| agent_settings_conv::logic::catalog_order(app, agent_settings_conv::logic::OrderScope::Skills);
    rig.drag(&mut app, &view, row_of("skills", "c"), row_of("skills", "a"), true);
    assert_eq!(order(&mut app), vec!["c", "a", "b"]);
    assert!(fx.settings().skill_ids.is_empty(), "a drag never ends in a click");
    // The other way a row moves: the keyboard, from the row itself.
    rig.click(&mut app, &view, row_of("skills", "c"));
    assert_eq!(fx.settings().skill_ids, vec!["c"], "a click turns it, and focuses the row");
    rig.press(&mut app, &view, Key::Down, true);
    assert_eq!(order(&mut app), vec!["a", "c", "b"]);
}

// ---------------------------------------------------------------- presets

fn add_preset(app: &mut App, id: &str, name: &str, template: &str) {
    let settings = agent_client::presets::empty_conversation_preset_settings();
    app.doc.presets.conversation_presets.push(model::ConversationPreset { id: id.into(), name: name.into(), description: String::new(), template_id: template.into(), settings });
}

fn preset_row(id: &str) -> u64 {
    catalog_row_key(&format!("catalog:{CONV}:presets"), id)
}

#[test]
fn a_new_preset_starts_as_the_built_in_one_and_opens_to_be_set_up() {
    let (mut rig, mut app) = start("new-preset");
    let fx = Fx::new(|_| {});
    let view = fx.view(Page::Presets);
    rig.click(&mut app, &view, agent_settings_conv::capability_editor::add_button_key(&format!("catalog:{CONV}:presets")));
    assert!(rig.shows("新建对话预设"), "{:?}", rig.said());
    rig.type_into(&mut app, &view, "save-as-name:conv1", "审查");
    rig.click(&mut app, &view, ("save-as-confirm", CONV));
    let presets = &app.doc.presets.conversation_presets;
    let (new, builtin) = (presets.iter().find(|p| p.name == "审查").expect("made"), presets.iter().find(|p| p.id == "preset_korat").unwrap());
    assert_eq!(new.settings, builtin.settings);
    assert!(rig.shows("保存预设"), "its window: {:?}", rig.said());
}

#[test]
fn the_whole_row_applies_but_not_while_a_reply_would_be_written_over_or_its_name_is_typed() {
    let (mut rig, mut app) = start("preset-rows");
    add_preset(&mut app, "preset_a", "Alpha", "");
    let fx = Fx::new(|_| {});
    let view = fx.view(Page::Presets);
    // A press at its far end, where the badge would be, as well as on its name.
    let r = { rig.frame(&mut app, &view); rect_of(preset_row("preset_a")).unwrap() };
    rig.click_at(&mut app, &view, r.x + 12.0, r.y + r.h / 2.0);
    rig.click_at(&mut app, &view, r.x + r.w - 60.0, r.y + r.h / 2.0);
    assert_eq!(fx.call_count("apply:preset_a"), 2, "{:?}", fx.calls.borrow());
    // Typing its name, a press beside the field ends that and applies nothing.
    preset_action(&mut rig, &mut app, &view, "preset_a", "rename");
    rig.click_at(&mut app, &view, r.x + 12.0, r.y + r.h / 2.0);
    assert_eq!(fx.call_count("apply:preset_a"), 2);
}

#[test]
fn a_right_click_on_a_row_opens_its_menu_where_the_pointer_is() {
    let (mut rig, mut app) = start("row-right-click");
    add_preset(&mut app, "preset_a", "Alpha", "");
    app.doc.capabilities.skills = vec![resource("skill_a", "Alpha", None)];
    let fx = Fx::new(|_| {});
    *fx.templates.borrow_mut() = vec![template("t1", "代码评审", 3)];
    let view = fx.view(Page::Presets);
    for (page, list, id, row, action) in [
        (Page::Presets, "presets", "preset_a", preset_row("preset_a"), "open"),
        (Page::Templates, "templates", "t1", catalog_row_key(&format!("catalog:{CONV}:templates"), "t1"), "edit"),
        (Page::Skills, "skills", "skill_a", row_of("skills", "skill_a"), "delete"),
    ] {
        rig.click(&mut app, &view, ("nav", CONV, page));
        let r = rect_of(row).unwrap();
        let at = (r.x + 90.0, r.y + r.h / 2.0);
        rig.right_click_at(&mut app, &view, at.0, at.1);
        let menu = row_menu_key(&format!("catalog:{CONV}:{list}"), id);
        rig.frame(&mut app, &view);
        rig.frame(&mut app, &view);
        assert!(rig.exists(row_key(menu.clone(), action)), "{page:?}");
        let panel = rect_of(agent_ui_common::popover_menu::panel_key(menu)).unwrap();
        assert!((panel.x - at.0).abs() < 1.0 && ((panel.y - at.1).abs() < 1.0 || (panel.y + panel.h - at.1).abs() < 1.0), "{panel:?} at {at:?}");
        rig.press(&mut app, &view, Key::Escape, false);
    }
    assert_eq!(fx.call_count("apply"), 0, "{:?}", fx.calls.borrow());
    assert_eq!(fx.call_count("template"), 0);
    assert!(fx.settings().skill_ids.is_empty());
}

#[test]
fn applying_a_preset_while_the_cache_is_warm_can_be_taken_back_like_any_change() {
    let (mut rig, mut app) = start("preset-warm");
    add_preset(&mut app, "preset_a", "Alpha", "");
    let lock = ConversationToolLock { tools: vec!["read".into()], ..warm(&mut app, true) };
    let fx = Fx::new(move |s| s.tool_lock = Some(lock));
    let before = fx.settings();
    let view = {
        let fx = fx.clone();
        move |app: &mut App| {
            let mut props = fx.props(Page::Presets);
            let conv = fx.conv.clone();
            props.handlers.on_apply_preset = Rc::new(move |app, id| {
                let body = app.doc.presets.conversation_presets.iter().find(|p| p.id == id).unwrap().settings.clone();
                let mut conv = conv.borrow_mut();
                conv.settings = agent_client::presets::apply_conversation_preset_settings(&conv.settings, &body, &agent_client::reach::Reach::default());
            });
            conversation_settings(app, props)
        }
    };
    rig.click(&mut app, &view, preset_row("preset_a"));
    assert!(fx.settings().enabled_tools.is_empty() && rig.shows(REBUILDS), "{:?}", rig.said());
    rig.click(&mut app, &view, ("cache-undo", CONV));
    assert_eq!(fx.settings().enabled_tools, before.enabled_tools);
    assert!(!rig.shows(REBUILDS));
}

#[test]
fn a_preset_is_overwritten_with_the_settings_as_they_are_after_a_yes() {
    let (mut rig, mut app) = start("preset-overwrite");
    add_preset(&mut app, "preset_a", "Alpha", "");
    let fx = Fx::new(|_| {});
    let view = fx.view(Page::Presets);
    preset_action(&mut rig, &mut app, &view, "preset_a", "overwrite");
    assert!(rig.shows("覆盖「Alpha」？") && !fx.called("overwrite:preset_a"), "{:?}", rig.said());
    rig.click(&mut app, &view, ("preset-overwrite-confirm", format!("catalog:{CONV}:presets")));
    assert!(fx.called("overwrite:preset_a"));
}

#[test]
fn a_preset_that_names_what_is_gone_is_a_row_like_any_other() {
    let (mut rig, mut app) = start("preset-gaps");
    app.capabilities_were_read();
    app.doc.capabilities.skills = vec![resource("skill_a", "Alpha skill", None), resource("skill_o", "Other", Some("local|/w/other"))];
    add_preset(&mut app, "preset_a", "Alpha", "");
    let body = &mut app.doc.presets.conversation_presets.iter_mut().find(|p| p.id == "preset_a").unwrap().settings;
    body.skill_ids = vec!["skill_a".into(), "skill_o".into()];
    body.mcp_ids = vec!["mcp_user_github_0123abcd".into()];
    let fx = Fx::new(|_| {});
    let view = fx.view(Page::Presets);
    rig.frame(&mut app, &view);
    assert!(!rig.shows_containing("用不了") && !rig.shows_containing("github"), "{:?}", rig.said());
    // In its window the dead one is a row to clear, by its name.
    preset_action(&mut rig, &mut app, &view, "preset_a", "open");
    rig.click(&mut app, &view, ("nav", "preset:preset_a", Page::Mcp));
    assert!(rig.shows("github") && rig.shows("已失效"), "{:?}", rig.said());
}

#[test]
fn a_presets_window_has_every_shell_and_speaks_of_no_model() {
    let (mut rig, mut app) = start("preset-any-machine");
    select_model(&mut app, provider("p1", "Provider", "openai_chat", &[("m1", &[])]));
    add_preset(&mut app, "preset_a", "Alpha", "");
    let body = &mut app.doc.presets.conversation_presets.iter_mut().find(|p| p.id == "preset_a").unwrap().settings;
    (body.web_search_enabled, body.mcp_tool_discovery_enabled) = (true, true);
    let fx = Fx::new(|_| {});
    let view = {
        let fx = fx.clone();
        move |app: &mut App| {
            let mut props = fx.props(Page::Presets);
            // A project whose machines have no shell at all.
            props.tools = Rc::new(props.tools.iter().filter(|tool| tool.name != "bash").cloned().collect());
            conversation_settings(app, props)
        }
    };
    preset_action(&mut rig, &mut app, &view, "preset_a", "open");
    rig.click(&mut app, &view, ("nav", "preset:preset_a", Page::Tools));
    assert!(rig.exists(tool_row_key("preset:preset_a", "bash")), "{:?}", rig.said());
    rig.click(&mut app, &view, ("nav", "preset:preset_a", Page::Web));
    assert!(rig.shows("web_search_20250305") && !rig.shows_containing("这个模型"), "{:?}", rig.said());
    rig.click(&mut app, &view, ("nav", "preset:preset_a", Page::Mcp));
    assert!(rig.shows("MCP 工具按需加载") && !rig.shows_containing("现在用的模型"), "{:?}", rig.said());
}

#[test]
fn saves_the_settings_as_they_are_as_a_preset_under_a_name() {
    let (mut rig, mut app) = start("save-as");
    let fx = Fx::new(|_| {});
    let view = fx.view(Page::Presets);
    save_as(&mut rig, &mut app, &view);
    assert!(rig.exists(("save-as-confirm", CONV)));
    // A preset can only open with a timeline the conversation has.
    assert!(!rig.exists(("save-as-capture", CONV)));
    rig.click(&mut app, &view, ("save-as-confirm", CONV));
    assert!(rig.exists(("save-as-confirm", CONV)), "no name, nothing saved");
    assert_eq!(app.doc.presets.conversation_presets.iter().filter(|p| p.id.starts_with("preset_")).count(), app.doc.presets.conversation_presets.iter().filter(|p| p.id.starts_with("preset_korat")).count());
    rig.type_into(&mut app, &view, "save-as-name:conv1", "审查");
    rig.click(&mut app, &view, ("save-as-confirm", CONV));
    // It is done with that: the row is there, and no window to go through.
    assert!(rig.shows("审查") && !rig.exists(("save-as-confirm", CONV)), "{:?}", rig.said());
    assert!(!rig.shows("保存预设"));
}

#[test]
fn saves_a_preset_with_the_timeline_as_its_template_when_asked() {
    let (mut rig, mut app) = start("save-as-template");
    let fx = Fx::new(|_| {});
    fx.conv.borrow_mut().contexts = vec![serde_json::from_value(json!({ "kind": "user", "id": "ctx1", "createdAt": "", "content": "hello" })).unwrap()];
    let view = fx.view(Page::Presets);
    save_as(&mut rig, &mut app, &view);
    rig.click(&mut app, &view, ("save-as-capture", CONV));
    rig.type_into(&mut app, &view, "save-as-name:conv1", "带模板");
    rig.click(&mut app, &view, ("save-as-confirm", CONV));
    let preset = app.doc.presets.conversation_presets.iter().find(|p| p.name == "带模板").expect("saved");
    assert_eq!(preset.template_id, "template_captured");
}

#[test]
fn keeps_the_save_as_dialog_open_with_the_reason_when_saving_fails() {
    let (mut rig, mut app) = start("save-as-fail");
    let fx = Fx::new(|_| {});
    *fx.fail_create.borrow_mut() = Some("disk full".into());
    let view = fx.view(Page::Presets);
    save_as(&mut rig, &mut app, &view);
    rig.type_into(&mut app, &view, "save-as-name:conv1", "x");
    rig.click(&mut app, &view, ("save-as-confirm", CONV));
    assert!(rig.shows("disk full"));
    assert!(rig.exists(("save-as-confirm", CONV)), "still open");
}

#[test]
fn applies_a_preset_names_the_one_a_conversation_carries_and_forgets_a_deleted_one() {
    let (mut rig, mut app) = start("apply");
    add_preset(&mut app, "preset_a", "Alpha", "");
    let fx = Fx::new(|_| {});
    fx.conv.borrow_mut().preset_id = "preset_a".into();
    let view = fx.view(Page::Presets);
    rig.frame(&mut app, &view);
    assert!(rig.shows("applied:Alpha"));
    rig.click(&mut app, &view, preset_row("preset_a"));
    assert!(fx.called("apply:preset_a"));
    fx.conv.borrow_mut().preset_id = "preset_gone".into();
    rig.frame(&mut app, &view);
    assert!(!rig.shows_containing("applied:"), "a dangling id reads as an unnamed draft");
}

#[test]
fn shows_a_fallback_for_a_blank_preset_name_and_offers_no_rename_or_delete_for_the_builtin() {
    let (mut rig, mut app) = start("preset-builtin");
    add_preset(&mut app, "preset_blank", "", "");
    let fx = Fx::new(|_| {});
    let view = fx.view(Page::Presets);
    rig.frame(&mut app, &view);
    assert!(rig.shows("未命名预设"));
    assert!(rig.shows_containing("内置预设，随 Korat 版本更新"));
    // Said once, by the preset that can be: the built-in one can only be opened.
    for action in ["action:重命名", "action:删除…"] {
        assert_eq!(rig.said().iter().filter(|said| *said == action).count(), 1, "{action}");
    }
    assert!(rig.shows("action:查看预设…"));
}

#[test]
fn renames_a_saved_preset_in_the_row_committing_when_the_field_is_left() {
    let (mut rig, mut app) = start("rename");
    add_preset(&mut app, "preset_a", "Alpha", "");
    let fx = Fx::new(|_| {});
    let view = fx.view(Page::Presets);
    preset_action(&mut rig, &mut app, &view, "preset_a", "rename");
    assert!(rig.shows("重命名预设 Alpha"));
    let field_key = ("preset-rename", format!("catalog:{CONV}:presets"), "preset_a");
    rig.type_into(&mut app, &view, field_key, " Two");
    assert_eq!(fx.call_count("rename:"), 0, "no write while typing");
    // Pressing elsewhere leaves the field.
    rig.click_at(&mut app, &view, 900.0, 900.0);
    assert!(fx.called("rename:preset_a:Alpha Two"), "{:?}", fx.calls.borrow());
    assert!(!rig.shows_containing("重命名预设"));
}

#[test]
fn renaming_to_nothing_or_the_same_writes_nothing_and_escape_cancels() {
    let (mut rig, mut app) = start("rename-none");
    add_preset(&mut app, "preset_a", "Alpha", "");
    let fx = Fx::new(|_| {});
    let view = fx.view(Page::Presets);
    preset_action(&mut rig, &mut app, &view, "preset_a", "rename");
    rig.click_at(&mut app, &view, 900.0, 900.0);
    assert_eq!(fx.call_count("rename:"), 0);
    assert!(!rig.shows_containing("重命名预设"));
    preset_action(&mut rig, &mut app, &view, "preset_a", "rename");
    let field_key = ("preset-rename", format!("catalog:{CONV}:presets"), "preset_a");
    rig.type_into(&mut app, &view, field_key, "x");
    rig.press(&mut app, &view, Key::Escape, false);
    assert!(!rig.shows_containing("重命名预设"));
    assert_eq!(fx.call_count("rename:"), 0);
}

#[test]
fn deletes_a_saved_conversation_preset_from_its_own_row() {
    let (mut rig, mut app) = start("delete-preset");
    add_preset(&mut app, "preset_a", "Alpha", "");
    let fx = Fx::new(|_| {});
    let view = fx.view(Page::Presets);
    preset_action(&mut rig, &mut app, &view, "preset_a", "delete");
    assert!(rig.shows("删除「Alpha」？"));
    assert!(rig.shows_containing("已经套用过它的对话不受影响"));
    rig.click(&mut app, &view, ("delete-confirm", hash_key(("preset-delete", format!("catalog:{CONV}:presets")))));
    assert!(fx.called("delete-preset:preset_a"));
}

#[test]
fn opens_a_preset_into_the_whole_pane_and_saves_it_back_without_touching_the_conversation() {
    let (mut rig, mut app) = start("preset-open");
    add_preset(&mut app, "preset_a", "Alpha", "");
    let lock = warm(&mut app, true);
    let fx = Fx::new(move |s| {
        s.enabled_tools = vec!["read".into()];
        s.tool_lock = Some(lock);
    });
    let view = fx.view(Page::Presets);
    preset_action(&mut rig, &mut app, &view, "preset_a", "open");
    assert!(rig.shows("保存预设"));
    assert!(rig.shows("对话模板"));
    rig.click(&mut app, &view, ("nav", "preset:preset_a", Page::Tools));
    // A preset has run nothing and cached nothing, so nothing asks.
    rig.click(&mut app, &view, tool_row_key("preset:preset_a", "write"));
    assert!(!rig.shows(REBUILDS));
    assert_eq!(fx.settings().enabled_tools, vec!["read"], "the conversation is untouched");
    assert_eq!(fx.call_count("save-preset"), 0);
    rig.click(&mut app, &view, ("settings-save", "preset:preset_a"));
    assert!(fx.called("save-preset:preset_a:write"), "{:?}", fx.calls.borrow());
    assert!(!rig.shows("保存预设"), "saving closes the window");
}

#[test]
fn offers_the_tool_descriptions_page_in_a_preset_window_and_saves_the_chosen_file() {
    let (mut rig, mut app) = start("preset-profile");
    with_profiles(&mut app);
    add_preset(&mut app, "preset_a", "Alpha", "");
    let fx = Fx::new(|_| {});
    let saved: Rc<RefCell<Option<Option<String>>>> = Rc::default();
    let saved2 = saved.clone();
    let view = {
        let fx = fx.clone();
        move |app: &mut App| {
            let mut props = fx.props(Page::Presets);
            let s = saved2.clone();
            props.handlers.on_save_preset = Some(Rc::new(move |_, _, body| *s.borrow_mut() = Some(body.tool_description_file_id)));
            conversation_settings(app, props)
        }
    };
    preset_action(&mut rig, &mut app, &view, "preset_a", "open");
    rig.click(&mut app, &view, ("nav", "preset:preset_a", Page::Prompt));
    rig.click(&mut app, &view, catalog_row_key("catalog:preset:preset_a:toolDescriptions:global", "file_a"));
    rig.click(&mut app, &view, ("settings-save", "preset:preset_a"));
    assert_eq!(*saved.borrow(), Some(Some("file_a".to_owned())));
}

#[test]
fn saves_an_edited_builtin_preset_as_a_new_preset_never_in_place() {
    let (mut rig, mut app) = start("preset-builtin-copy");
    let fx = Fx::new(|_| {});
    let view = fx.view(Page::Presets);
    preset_action(&mut rig, &mut app, &view, "preset_korat", "open");
    assert!(rig.shows("另存为新预设"));
    rig.click(&mut app, &view, ("settings-save", "preset:preset_korat"));
    assert_eq!(fx.call_count("save-preset"), 0);
    assert!(fx.called("save-copy:preset_korat:-1"), "{:?}", fx.calls.borrow());
}

#[test]
fn shows_the_whole_catalog_in_a_preset_window_which_belongs_to_no_workspace() {
    let (mut rig, mut app) = start("preset-catalog");
    skills_catalog(&mut app);
    add_preset(&mut app, "preset_a", "Alpha", "");
    let fx = Fx::new(|_| {});
    let view = fx.view(Page::Presets);
    preset_action(&mut rig, &mut app, &view, "preset_a", "open");
    rig.click(&mut app, &view, ("nav", "preset:preset_a", Page::Skills));
    assert!(rig.shows("Other"), "{:?}", rig.said());
    assert!(rig.shows("/w/other"));
}

#[test]
fn opens_the_presets_own_message_queue_and_writes_the_edited_body_back_binding_the_minted_id() {
    let (mut rig, mut app) = start("preset-template");
    add_preset(&mut app, "preset_a", "Alpha", "");
    let fx = Fx::new(|_| {});
    let view = fx.view(Page::Presets);
    preset_action(&mut rig, &mut app, &view, "preset_a", "open");
    rig.click(&mut app, &view, ("nav", "preset:preset_a", Page::Template));
    place_user_message(&mut rig, &mut app, &view, "template:unsaved", "开局一句话");
    rig.frame(&mut app, &view);
    let stored = fx.template_store.borrow();
    assert_eq!(stored.len(), 1, "autosave writes each committed edit");
    assert_eq!(stored[0].0, "template_minted");
    assert!(fx.called("bind:preset_a:template_minted"), "bound at once, not on the window's save");
}

#[test]
fn edits_the_builtin_presets_template_in_its_window_and_carries_the_edit_into_the_copy() {
    let (mut rig, mut app) = start("preset-builtin-template");
    let fx = Fx::new(|_| {});
    let view = fx.view(Page::Presets);
    preset_action(&mut rig, &mut app, &view, "preset_korat", "open");
    rig.click(&mut app, &view, ("nav", "preset:preset_korat", Page::Template));
    place_user_message(&mut rig, &mut app, &view, "template:unsaved", "held");
    rig.frame(&mut app, &view);
    assert!(fx.template_store.borrow().is_empty(), "the built-in cannot change");
    assert!(rig.shows("对话模板 1"), "the rail counts what is held: {:?}", rig.said());
    rig.click(&mut app, &view, ("settings-save", "preset:preset_korat"));
    assert!(fx.called("save-copy:preset_korat:1"), "{:?}", fx.calls.borrow());
}

#[test]
fn a_preset_window_closes_from_its_backdrop_and_asks_first_when_something_was_changed() {
    let (mut rig, mut app) = start("preset-backdrop");
    add_preset(&mut app, "preset_a", "Alpha", "");
    let fx = Fx::new(|_| {});
    let view = fx.view(Page::Presets);
    let window = ("settings-page", "preset:preset_a");
    preset_action(&mut rig, &mut app, &view, "preset_a", "open");
    rig.click_at(&mut app, &view, 1.0, 1.0);
    assert!(!rig.exists(window), "looked at and closed");
    preset_action(&mut rig, &mut app, &view, "preset_a", "open");
    rig.click(&mut app, &view, ("nav", "preset:preset_a", Page::Tools));
    rig.click(&mut app, &view, tool_row_key("preset:preset_a", "write"));
    let close = ("settings-window-close", hash_key(("preset-window", "preset_a")));
    rig.click(&mut app, &view, close);
    assert!(rig.exists(window) && rig.shows("关闭「Alpha」？"), "{:?}", rig.said());
    // Going on with it, then letting it go.
    rig.click(&mut app, &view, Sheet::<App>::close_key(("preset-window-unsaved", "preset_a")));
    assert!(rig.exists(window) && !rig.shows("关闭「Alpha」？"));
    rig.click(&mut app, &view, close);
    rig.click(&mut app, &view, ("preset-window-discard", "preset_a"));
    assert!(!rig.exists(window));
    assert_eq!(fx.call_count("save-preset"), 0, "closing a preset's window is not saving it");
    // Or saving it on the way out.
    preset_action(&mut rig, &mut app, &view, "preset_a", "open");
    rig.click(&mut app, &view, ("nav", "preset:preset_a", Page::Tools));
    rig.click(&mut app, &view, tool_row_key("preset:preset_a", "write"));
    rig.click(&mut app, &view, close);
    rig.click(&mut app, &view, ("preset-window-save", "preset_a"));
    assert!(fx.called("save-preset:preset_a:write") && !rig.exists(window), "{:?}", fx.calls.borrow());
}

#[test]
fn a_run_that_lands_after_a_change_ends_the_banner() {
    let (mut rig, mut app) = start("in-flight");
    let lock = ConversationToolLock { global_memory: true, ..warm(&mut app, true) };
    let fx = Fx::new(move |s| {
        s.global_memory_enabled = true;
        s.tool_lock = Some(lock);
    });
    let view = fx.view(Page::Memory);
    rig.click(&mut app, &view, ("switch", "conv1:global-memory"));
    assert!(rig.shows(REBUILDS));
    // A run lands and records what it sent: the cache is warm again from these settings, so the cost has been paid.
    let later = warm_lock("p1", "m1");
    fx.conv.borrow_mut().settings.tool_lock = Some(ConversationToolLock { global_memory: false, skill_ids: vec!["from-the-run".into()], ..later });
    rig.frame(&mut app, &view);
    assert!(!rig.shows(REBUILDS));
    assert!(!fx.settings().global_memory_enabled);
}

#[test]
fn a_role_saved_later_lands_on_the_settings_as_they_are_by_then() {
    let (mut rig, mut app) = start("role-late");
    let fx = Fx::new(|_| {});
    let view = fx.view(Page::Agents);
    rig.click(&mut app, &view, ("agent-role-add", format!("catalog:{CONV}:roles")));
    rig.type_into(&mut app, &view, ("role-name", "new-role"), "R");
    fx.conv.borrow_mut().settings.agent_ids = vec!["agent_other".into()];
    rig.click(&mut app, &view, ("role-save", "new-role"));
    assert_eq!(fx.settings().agent_ids, vec!["agent_other", "agent_R"]);
}

// feedback.css, settings.css and ConversationSettings.css: a window's rail is the settings windows' own, the side pane keeps its compact one.
#[test]
fn a_window_takes_the_settings_layout_and_the_pane_keeps_its_own_rail() {
    let (mut rig, mut app) = start("rails");
    add_preset(&mut app, "preset_a", "Alpha", "");
    let fx = Fx::new(|_| {});
    let view = fx.view(Page::Presets);
    rig.settle(&mut app, &view);
    let side_item = rect_of(("nav", CONV, Page::Tools)).unwrap();
    assert!(side_item.w <= 136.0, "150 px, less its padding: {side_item:?}");
    assert_eq!(side_item.h, 30.0);
    preset_action(&mut rig, &mut app, &view, "preset_a", "open");
    let item = rect_of(("nav", "preset:preset_a", Page::Tools)).unwrap();
    assert!(item.w > 136.0 && item.w <= 172.0, "190 px, less its padding: {item:?}");
    assert_eq!(item.h, 36.0);
    let next = rect_of(("nav", "preset:preset_a", Page::Web)).unwrap();
    assert_eq!(item.x, next.x, "down the left edge");
    // At 720 px the rail is a strip across the top, with the page under it.
    rig.size = (700.0, 520.0);
    rig.settle(&mut app, &view);
    let item = rect_of(("nav", "preset:preset_a", Page::Tools)).unwrap();
    let next = rect_of(("nav", "preset:preset_a", Page::Web)).unwrap();
    assert!(next.x > item.x, "side by side: {item:?} {next:?}");
}

// The pane dragged towards its floor has no room for a rail: the overview lists the pages, and a page has the way back in its head.
#[test]
fn a_pane_dragged_narrow_goes_through_its_overview() {
    let (mut rig, mut app) = start("narrow-pane");
    let fx = Fx::new(|_| {});
    let inner = fx.view(Page::Tools);
    let view = |app: &mut App| -> E { row().child(row().size(400.0, 1000.0).child(inner(app))) };
    rig.frame(&mut app, &view);
    rig.frame(&mut app, &view);
    assert!(rect_of(("nav", CONV, Page::Tools)).is_none(), "no rail");
    rig.click(&mut app, &view, ("settings-back", CONV));
    assert!(rect_of(("settings-back", CONV)).is_none(), "the overview is where back leads");
    rig.click(&mut app, &view, ("overview", CONV, Page::Web));
    assert!(rect_of(("settings-back", CONV)).is_some());
}

#[test]
fn a_dialog_has_its_way_out_in_the_corner() {
    let (mut rig, mut app) = start("dialog-close");
    let fx = Fx::new(|_| {});
    let view = fx.view(Page::Presets);
    save_as(&mut rig, &mut app, &view);
    assert!(rig.exists(("save-as-confirm", CONV)));
    rig.click(&mut app, &view, Sheet::<App>::close_key(("save-as", CONV)));
    assert!(!rig.exists(("save-as-confirm", CONV)));
}

// ---------------------------------------------------------------- accessibility

/// Every page with a client listening: everything a person can reach has a name, Tab goes round all of it, and the rail says where they are.
#[test]
fn every_page_names_every_control_it_has() {
    let (mut rig, mut app) = start("a11y-sweep");
    let fx = Fx::new(|s| {
        s.skill_ids = vec!["gone-skill".into()];
    });
    app.doc.capabilities.skills.push(resource("s1", "Skill one", None));
    app.doc.capabilities.mcps.push(resource("m1", "Server one", None));
    app.doc.capabilities.hooks.push(resource("h1", "Hook one", None));
    for page in [Page::Overview, Page::Tools, Page::Workflows, Page::Web, Page::Memory, Page::Agents, Page::Skills, Page::Mcp, Page::Hooks, Page::Prompt, Page::Presets] {
        let view = fx.view(page);
        let tree = a11y_tree(&mut rig, &mut app, &view);
        assert_eq!(a11y_unnamed(&tree), Vec::<String>::new(), "{page:?}");
        a11y_is(&tree, Role::Navigation, t("对话设置分类", "Conversation settings categories"));
        let stops = a11y_tab_stops(&mut rig, &mut app, &view);
        assert!(stops.len() >= 8, "{page:?}: the search, the rail and the preset bar at least: {stops:#?}");
        assert!(stops.iter().all(|stop| !stop.ends_with("\"\"") && !stop.starts_with("Window")), "{page:?}: {stops:#?}");
        // The next page's walk starts from the top too.
        rig.press(&mut app, &view, Key::Escape, false);
    }
    set_a11y_active(false);
}

#[test]
fn the_rail_says_which_page_is_up_and_a_tools_row_is_a_check_box() {
    let (mut rig, mut app) = start("a11y-tools");
    let fx = Fx::new(|_| {});
    let view = fx.view(Page::Tools);
    let tree = a11y_tree(&mut rig, &mut app, &view);
    assert!(a11y_is(&tree, Role::Button, "工具 1").aria_current().is_some(), "the open page is the current one");
    assert!(a11y_is(&tree, Role::Button, "联网").aria_current().is_none());
    let group = a11y_is(&tree, Role::Button, "文件与搜索");
    assert_eq!(group.is_expanded(), Some(true));
    assert_eq!(group.controls().len(), 1, "the disclosure says what it opens");
    assert_eq!(a11y_is(&tree, Role::CheckBox, "全选文件与搜索").toggled(), Some(accesskit::Toggled::False), "half of it on: the box fills all of it");
    assert_eq!(a11y_is(&tree, Role::CheckBox, "读取已启用").toggled(), Some(accesskit::Toggled::True));
    assert_eq!(a11y_is(&tree, Role::CheckBox, "写入已关闭").toggled(), Some(accesskit::Toggled::False));
    a11y_is(&tree, Role::TextInput, "搜索工具");
    a11y_is(&tree, Role::TextInput, "搜索设置");
    set_a11y_active(false);
}

#[test]
fn the_settings_pages_name_their_switches_by_state_and_their_choices_as_radios() {
    let (mut rig, mut app) = start("a11y-advanced");
    let fx = Fx::new(|s| s.web_search_enabled = true);
    let view = fx.view(Page::Web);
    let tree = a11y_tree(&mut rig, &mut app, &view);
    a11y_is(&tree, Role::Switch, "网页搜索已开启");
    a11y_is(&tree, Role::RadioGroup, "域名过滤");
    assert_eq!(a11y_is(&tree, Role::RadioButton, "黑名单").toggled().is_some(), true);
    let backend = tree.iter().map(|(_, node)| node).find(|node| a11y_name(node).starts_with("搜索提供商：")).expect("the picker says what it picks and what it is set to");
    assert_eq!(backend.has_popup(), Some(accesskit::HasPopup::Menu));
    rig.click(&mut app, &view, ("nav", CONV, Page::Memory));
    let tree = a11y_tree(&mut rig, &mut app, &view);
    a11y_is(&tree, Role::Switch, "全局记忆已关闭");
    rig.click(&mut app, &view, ("nav", CONV, Page::Prompt));
    let tree = a11y_tree(&mut rig, &mut app, &view);
    a11y_is(&tree, Role::RadioGroup, "通知的送达方式");
    a11y_is(&tree, Role::RadioButton, "用户消息");
    a11y_is(&tree, Role::RadioButton, "工具结果");
    set_a11y_active(false);
}

#[test]
fn the_save_as_dialog_is_named_and_its_check_box_is_one_stop() {
    let (mut rig, mut app) = start("a11y-dialogs");
    let fx = Fx::new(|_| {});
    fx.conv.borrow_mut().contexts = vec![serde_json::from_value(json!({ "kind": "user", "id": "ctx1", "createdAt": "", "content": "hello" })).unwrap()];
    let view = fx.view(Page::Presets);
    save_as(&mut rig, &mut app, &view);
    let tree = a11y_tree(&mut rig, &mut app, &view);
    assert!(a11y_is(&tree, Role::Dialog, "把当前设置存成预设").is_modal());
    a11y_is(&tree, Role::TextInput, "预设名称");
    assert_eq!(a11y_is(&tree, Role::CheckBox, "把当前上下文存作开局消息").toggled(), Some(accesskit::Toggled::False));
    assert_eq!(a11y_unnamed(&tree), Vec::<String>::new());
    set_a11y_active(false);
}

#[test]
fn the_domain_lists_are_a_named_dialog() {
    let (mut rig, mut app) = start("a11y-windows");
    let fx = Fx::new(|s| s.web_search_enabled = true);
    let view = fx.view(Page::Web);
    rig.click(&mut app, &view, ("domain-edit", CONV));
    let tree = a11y_tree(&mut rig, &mut app, &view);
    a11y_is(&tree, Role::Dialog, "域名名单");
    a11y_is(&tree, Role::MultilineTextInput, "黑名单");
    assert_eq!(a11y_unnamed(&tree), Vec::<String>::new());
    set_a11y_active(false);
}

#[test]
fn a_presets_window_is_named_for_it_with_a_rail_and_tab_goes_round_it() {
    let (mut rig, mut app) = start("a11y-preset");
    let fx = Fx::new(|_| {});
    let view = fx.view(Page::Presets);
    rig.frame(&mut app, &view);
    let preset = app.doc.presets.conversation_presets.first().expect("the built-in").id.clone();
    preset_action(&mut rig, &mut app, &view, &preset, "open");
    let tree = a11y_tree(&mut rig, &mut app, &view);
    assert!(tree.iter().any(|(_, node)| node.role() == Role::Dialog && !a11y_name(node).is_empty()));
    a11y_is(&tree, Role::Region, "预设设置");
    a11y_is(&tree, Role::Navigation, "对话设置分类");
    assert_eq!(a11y_unnamed(&tree), Vec::<String>::new());
    let stops = a11y_tab_stops(&mut rig, &mut app, &view);
    assert!(stops.len() >= 8 && stops.iter().all(|stop| !stop.ends_with("\"\"")), "{stops:#?}");
    set_a11y_active(false);
}

// ---------------------------------------------------------------- the overview and the pane's search

#[test]
fn the_overview_says_what_each_page_holds() {
    let (mut rig, mut app) = start("overview");
    app.doc.capabilities.skills = vec![resource("skill_a", "Alpha", None)];
    let fx = Fx::new(|s| s.skill_ids = vec!["skill_a".into(), "gone".into()]);
    let view = fx.view(Page::Overview);
    rig.frame(&mut app, &view);
    assert!(rig.shows("Alpha"), "{:?}", rig.said());
    assert!(!rig.shows_containing("失效") && !rig.shows_containing("!"), "{:?}", rig.said());
    assert!(rig.shows("搜索：关 · 抓取：关"));
    assert!(rig.shows("全局记忆关 · 项目记忆关"));
    rig.click(&mut app, &view, ("overview", CONV, Page::Skills));
    assert!(rig.exists(catalog_row_key(&format!("catalog:{CONV}:skills:global"), "skill_a")));
}

#[test]
fn the_overview_names_the_preset_last_applied_and_nothing_of_what_was_changed_since() {
    let (mut rig, mut app) = start("preset-overview");
    add_preset(&mut app, "preset_a", "Alpha", "");
    let fx = Fx::new(|_| {});
    fx.conv.borrow_mut().preset_id = "preset_a".into();
    let view = fx.view(Page::Overview);
    rig.frame(&mut app, &view);
    assert!(rig.shows("Alpha"), "{:?}", rig.said());
    fx.conv.borrow_mut().preset_id = String::new();
    fx.conv.borrow_mut().settings.enabled_tools = vec!["write".into()];
    rig.frame(&mut app, &view);
    assert!(!rig.shows("Alpha") && rig.shows("未套用"), "{:?}", rig.said());
    rig.click(&mut app, &view, ("overview", CONV, Page::Presets));
    assert!(rig.shows("Alpha") && !rig.shows_containing("applied:"), "{:?}", rig.said());
    // The search over the pane finds one by its name.
    rig.type_into(&mut app, &view, ("settings-search", CONV.to_owned()), "alph");
    rig.click(&mut app, &view, ("search-hit", CONV, 0));
    assert!(rig.exists(preset_row("preset_a")) && !rig.exists(preset_row("preset_korat")));
}

#[test]
fn finds_a_setting_a_tool_or_an_entry_from_any_page_and_opens_where_it_lives() {
    let (mut rig, mut app) = start("search-all");
    app.doc.capabilities.skills = vec![resource("skill_a", "Alpha", None), resource("skill_b", "Beta", None)];
    let fx = Fx::new(|_| {});
    let view = fx.view(Page::Overview);
    rig.type_into(&mut app, &view, ("settings-search", CONV.to_owned()), "全局记忆");
    assert!(rig.shows("设置 · 记忆"), "{:?}", rig.said());
    rig.click(&mut app, &view, ("search-hit", CONV, 0));
    assert!(rig.exists(("switch-row", "conv1:global-memory")), "the page it lives on");

    // An entry of a list: its page opens narrowed to it.
    rig.type_into(&mut app, &view, ("settings-search", CONV.to_owned()), "beta");
    rig.click(&mut app, &view, ("search-hit", CONV, 0));
    assert!(rig.shows("Beta"));
    assert!(!rig.shows("Alpha"));

    // A tool: the tools page, its list narrowed to it.
    rig.type_into(&mut app, &view, ("settings-search", CONV.to_owned()), "bash");
    rig.click(&mut app, &view, ("search-hit", CONV, 0));
    assert!(rig.shows("Bash已关闭"), "{:?}", rig.said());
    assert!(!rig.shows("读取已启用"));

    rig.type_into(&mut app, &view, ("settings-search", CONV.to_owned()), "zzzz");
    assert!(rig.shows("没有找到「zzzz」"));
}
