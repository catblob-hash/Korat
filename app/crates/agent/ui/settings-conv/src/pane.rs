//! `ConversationSettings.tsx`: the pane itself. Its rail lists what a conversation can do rather than where each answer is stored, and opens on an
//! overview of all of it. Above every page sits, while the prompt cache is warm, what the changes made here cost. A search over every page finds a
//! setting, a tool or an entry by name. Naming a new preset, and a preset opened in a window of this same pane, are here too.
//!
//! What a page offers does not depend on the model the conversation runs on: the settings say what is wanted, and a model that has it in no way of its
//! own gets it in another, which the row says.

use std::rc::Weak;

use agent_client::model::{ContextItem, Conversation, ConversationPreset, ConversationSettings as Settings, NativeWeb, FetchProviderSelection, HostMessageContainer, ResourceDescriptor, SearchDomainFilterMode, SearchProviderSelection, ToolCategory, ToolDescriptor};
use agent_client::doc::TemplateSwitch;
use agent_client::prelude::*;

use crate::advanced::{environment_row, guards_row, host_message_row, memory_rows, messaging_row, remembered_legs, settled_backend_hint, BackendLock, Flag, WebPatch, WebSection, WebSubject};
use crate::capability_editor::editable_capability_page;
use crate::catalog::{catalog_row_key, Badge, CapabilityPage, CatalogKind};
use crate::lock::*;
use crate::logic::*;
use crate::memory::{manage_button, MemoryWindow};
use crate::ops::{self, Handlers, SettingsPatch, TemplateSummary};
use crate::presets::{preset_name, PresetsPage};
use crate::roles::RolesPage;
use crate::template_editor::TemplateEditor;
use crate::templates::{listed, TemplatesPage};
use crate::tools::{grouped_tools, tool_matches, tool_query_key, tool_row_key, ToolGroups};
use crate::web::{search_providers, web_leg_on, WebLeg};
use crate::widgets::*;
use crate::workflows::{self, WorkflowsPage};

/// The pages of the pane. Each answers one question about the conversation, whichever store the answer lives in: web search is a switch and a
/// pair of backends, memory two switches, the agents page the orchestration tools beside the roles they spawn.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Page {
    Overview,
    Tools,
    /// The tools the user's workflows register.
    Workflows,
    Web,
    Memory,
    Agents,
    Skills,
    Mcp,
    Hooks,
    /// How the prompt is put together: tool wording, the environment section, where Korat's notices go, how skills and MCP tools are delivered.
    Prompt,
    /// The templates saved by themselves: a conversation picks the messages it opens with.
    Templates,
    /// A preset's own opening messages: only a preset has them.
    Template,
    /// The saved presets.
    Presets,
}

const NAVIGATION: [(Page, &str); 13] = [
    (Page::Overview, "Home"),
    (Page::Tools, "Wrench"),
    (Page::Workflows, "Workflow"),
    (Page::Web, "Globe2"),
    (Page::Memory, "Database"),
    (Page::Agents, "Bot"),
    (Page::Skills, "Box"),
    (Page::Mcp, "Blocks"),
    (Page::Hooks, "FolderCog"),
    (Page::Prompt, "ScrollText"),
    (Page::Presets, "SlidersHorizontal"),
    (Page::Templates, "FileText"),
    (Page::Template, "FileText"),
];

fn page_icon(page: Page) -> &'static str {
    NAVIGATION.iter().find(|(p, _)| *p == page).map_or("Box", |(_, icon)| icon)
}

/// The group a page is listed under on the rail.
fn page_section(page: Page) -> Option<&'static str> {
    match page {
        Page::Overview => None,
        Page::Tools | Page::Workflows | Page::Web | Page::Memory | Page::Agents => Some(t("能力", "Capabilities")),
        Page::Skills | Page::Mcp | Page::Hooks => Some(t("扩展", "Extensions")),
        Page::Prompt | Page::Presets | Page::Templates => Some(t("专家", "Expert")),
        Page::Template => Some(t("预设", "Preset")),
    }
}

/// What this pane is editing. `Preset` is the same pane opened from the presets page on a saved preset, so the two can never drift apart: it drops
/// what describes a live conversation (the presets, the cache), gains the page only a preset has, and its save writes in place.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Conversation,
    Preset,
}

/// How often the open pane asks whether the capability files changed.
const CAPABILITY_WATCH_INTERVAL: std::time::Duration = std::time::Duration::from_millis(2_000);

#[derive(Clone)]
pub struct ConversationSettingsProps {
    pub conversation: PaneConversation,
    /// The tools this conversation can run: the catalogue narrowed to the shells its machines have.
    pub tools: Rc<Vec<ToolDescriptor>>,
    /// The whole trusted catalogue, for the role window. A role is an asset any conversation may select, so what it may hold is not bounded by the machines of whoever opened it.
    pub role_tools: Rc<Vec<ToolDescriptor>>,
    pub handlers: Handlers,
    pub templates: Vec<TemplateSummary>,
    /// The conversation's workspaces. `Some(vec![])` is a draft with no project yet, which sees the global level alone. `None` means no narrowing: the preset editor, which points at nothing in particular.
    pub workspaces: Option<Vec<CapabilityWorkspace>>,
    pub mode: Mode,
    /// In preset mode, the preset this pane is a window onto.
    pub preset_id: Option<String>,
    pub initial_view: Page,
    /// In a window the pane takes the settings layout: a wide rail with the window's title.
    pub window_title: Option<String>,
}

/// What the pane reads of a conversation: not its messages, which it asks for two things only.
#[derive(Clone)]
pub struct PaneConversation {
    pub id: String,
    pub settings: Rc<Settings>,
    pub preset_id: String,
    pub template_id: String,
    pub has_messages: bool,
    /// The tools its model turns called.
    pub called_tools: Vec<String>,
}

impl From<&Conversation> for PaneConversation {
    fn from(c: &Conversation) -> Self {
        Self { id: c.id.clone(), settings: Rc::new(c.settings.clone()), preset_id: c.preset_id.clone(), template_id: c.template_id.clone(), has_messages: !c.contexts.is_empty(), called_tools: agent_client::tool_lock::called_tools(&c.contexts) }
    }
}

#[derive(Clone)]
struct PresetDraft {
    id: String,
    settings: Settings,
    view: Option<Page>,
}

/// A preset about to be made: its name is asked first.
#[derive(Clone, Default)]
struct SaveAs {
    /// A new one, rather than one of the settings of this conversation.
    blank: bool,
    name: String,
    capture_template: bool,
    saving: bool,
}

struct PaneState {
    view: Page,
    preset_draft: Option<PresetDraft>,
    /// The open preset's body, read once the user asks for that page. Reading it on the chance the page is opened would slow down opening a preset for everyone who never looks.
    template_body: Option<Vec<ContextItem>>,
    template_read_for: Option<String>,
    /// The built-in preset's opening messages as edited in its window. The built-in cannot change, so the edits are held here and go with the copy that saving makes.
    held_template: Option<Vec<ContextItem>>,
    save_as: Option<SaveAs>,
    /// The preset's window was asked to close with changes in it.
    asking_to_discard: bool,
    rescanned: bool,
    /// Lives exactly as long as the pane is on screen; the watch below holds a weak copy.
    watch_token: Rc<()>,
    watching: bool,
    /// The moment the cache runs out, already scheduled to redraw.
    armed_until: Option<i64>,
    /// The next whole minute of the cache's countdown, already scheduled to redraw.
    armed_minute: Option<i64>,
}

impl PaneState {
    fn new(view: Page) -> Self {
        Self { view, preset_draft: None, template_body: None, template_read_for: None, held_template: None, save_as: None, asking_to_discard: false, rescanned: false, watch_token: Rc::new(()), watching: false, armed_until: None, armed_minute: None }
    }
}

// While the pane is open the lists follow the disk: a saved `mcp.json` or a new skill folder shows up by itself shortly after. Only the cheap summary is polled; a full rescan runs when it moves.

struct Watched {
    alive: Weak<()>,
    handlers: Handlers,
    id: u64,
    last: Option<String>,
    busy: bool,
}

#[derive(Default)]
struct Watch {
    panes: Vec<Watched>,
    armed: bool,
    next: u64,
}

fn watch_pane(app: &mut App, token: &Rc<()>, handlers: Handlers) {
    let watch = app.local::<Watch>();
    watch.next += 1;
    let id = watch.next;
    watch.panes.push(Watched { alive: Rc::downgrade(token), handlers, id, last: None, busy: false });
    if !std::mem::replace(&mut watch.armed, true) {
        app.set_timer(CAPABILITY_WATCH_INTERVAL, watch_tick);
    }
}

fn watch_tick(app: &mut App) {
    let watch = app.local::<Watch>();
    watch.panes.retain(|p| p.alive.strong_count() > 0);
    if watch.panes.is_empty() {
        watch.armed = false;
        return;
    }
    let due: Vec<(u64, Handlers)> = watch.panes.iter_mut().filter(|p| !p.busy).map(|p| {
        p.busy = true;
        (p.id, p.handlers.clone())
    }).collect();
    for (id, handlers) in due {
        let Some(read) = handlers.on_fingerprint.clone() else { continue };
        read(app, Box::new(move |app, result| {
            let mut changed = false;
            if let Some(p) = app.local::<Watch>().panes.iter_mut().find(|p| p.id == id) {
                p.busy = false;
                if let Ok(current) = result {
                    changed = p.last.as_ref().is_some_and(|last| *last != current);
                    p.last = Some(current);
                }
            }
            if changed && let Some(rescan) = handlers.on_rescan.clone() {
                rescan(app);
            }
        }));
    }
    app.set_timer(CAPABILITY_WATCH_INTERVAL, watch_tick);
}

fn page_title(page: Page) -> &'static str {
    match page {
        Page::Overview => t("概览", "Overview"),
        Page::Tools => t("工具", "Tools"),
        Page::Workflows => t("工作流工具", "Workflow tools"),
        Page::Web => t("联网", "Web"),
        Page::Memory => t("记忆", "Memory"),
        Page::Agents => t("代理", "Agents"),
        Page::Skills => t("技能", "Skills"),
        Page::Mcp => "MCP",
        Page::Hooks => t("钩子", "Hooks"),
        Page::Prompt => t("提示词构造", "Prompt assembly"),
        Page::Templates => t("对话模板", "Conversation templates"),
        Page::Template => t("对话模板", "Conversation template"),
        Page::Presets => t("对话预设", "Conversation presets"),
    }
}

/// The pane with the wiring upstream's `App` gives the active conversation or draft. `None` while nothing is active.
pub fn conversation_settings_pane(app: &mut App) -> Option<E> {
    // (its settings are what they were, next to always: one copy of them serves until they differ)
    let kept = ops::live(app).settings.take();
    let (conversation, attached) = app.with_active_conversation(|_, conversation| {
        let c = conversation?;
        let settings = kept.filter(|kept| **kept == c.settings).unwrap_or_else(|| Rc::new(c.settings.clone()));
        Some((PaneConversation { id: c.id.clone(), settings, preset_id: c.preset_id.clone(), template_id: c.template_id.clone(), has_messages: !c.contexts.is_empty(), called_tools: agent_client::tool_lock::called_tools(&c.contexts) }, c.attached_workspaces.clone()))
    })?;
    ops::live(app).settings = Some(conversation.settings.clone());
    let role_tools = ops::localized_tools(app);
    let tools = ops::active_conversation_tools(app, &role_tools);
    let workspaces = capability_workspaces(app.active_workspace(), &attached);
    let props = ConversationSettingsProps {
        conversation,
        tools,
        role_tools,
        handlers: Handlers::live(),
        templates: app.conversation_templates(),
        workspaces: Some(workspaces),
        mode: Mode::Conversation,
        preset_id: None,
        initial_view: Page::Overview,
        window_title: None,
    };
    let pane = conversation_settings(app, props);
    Some(col().flex1().min_h(0.0).min_w(0.0).child(pane).child(template_switch_prompt(app)))
}

/// `App`'s dialog: the messages on this timeline will be replaced by the preset's opening queue, or by a template's.
pub fn template_switch_prompt(app: &mut App) -> Option<E> {
    let switch = app.template_switch_prompt()?;
    let (title, words) = match &switch {
        TemplateSwitch::Preset(_) => (t("套用这份预设？", "Apply this preset?"), t("当前时间线上的消息会被这份预设的开局消息整体替换，不会保留。", "The messages on this timeline are replaced by the preset's opening messages and are not kept.")),
        TemplateSwitch::Template(_) => (t("套用这个模板？", "Apply this template?"), t("当前时间线上的消息会被这个模板的消息整体替换，不会保留。", "The messages on this timeline are replaced by the template's messages and are not kept.")),
    };
    say(words);
    let foot = vec![
        btn("template-switch-cancel", Look::Standard, t("取消", "Cancel")).on_click(|app: &mut App| app.dismiss_template_switch_prompt()),
        btn("template-switch-replace", Look::Accent, t("替换", "Replace")).on_click(move |app: &mut App| {
            app.dismiss_template_switch_prompt();
            match &switch {
                TemplateSwitch::Preset(id) => {
                    let preset = app.doc.presets.conversation_presets.iter().find(|p| p.id == *id).cloned();
                    if let Some(preset) = preset {
                        app.apply_preset_body(preset);
                    }
                }
                TemplateSwitch::Template(id) => app.apply_template_body(id),
            }
        }),
    ];
    Some(conv_sheet("template-switch", 420.0, title, Rc::new(|app: &mut App| app.dismiss_template_switch_prompt())).child([sheet_words(words)]).foot(foot).build())
}

pub fn conversation_settings(app: &mut App, props: ConversationSettingsProps) -> E {
    let t_ = theme();
    let scope = props.conversation.id.clone();
    let state = use_state(("conversation-settings", scope.as_str()), || PaneState::new(props.initial_view));
    let settings = props.conversation.settings.clone();
    let editing_preset = props.mode == Mode::Preset;
    // The pane's own search, over every page. While it holds anything, its answers stand in for the page.
    let query = use_state(("settings-search", scope.as_str()), String::new);
    let view = state.with(|s| s.view);
    let handlers = props.handlers.clone();

    // Opening the pane is one of the moments discovery runs, so the catalog it draws is what is on disk now rather than what startup saw. Once per mounted pane.
    if !state.with(|s| s.rescanned) {
        state.borrow_mut().rescanned = true;
        if let Some(rescan) = handlers.on_rescan.clone() {
            rescan(app);
        }
    }
    if handlers.on_fingerprint.is_some() && handlers.on_rescan.is_some() && !state.with(|s| s.watching) {
        state.borrow_mut().watching = true;
        let token = state.with(|s| s.watch_token.clone());
        watch_pane(app, &token, handlers.clone());
    }

    let kept = ops::kept_catalog(app);
    let (catalog, presets) = (&kept.catalog, &kept.presets);
    let image_input = model_choice_of(&app.doc).1.is_some_and(supports_vision);
    // (a preset is for any model, so its window speaks of none)
    let lock_model = (!editing_preset).then(|| {
        let (provider, model) = model_choice_of(&app.doc);
        tool_lock_model_of(provider, model)
    }).flatten();
    let native_web = lock_model.as_ref().map(|model| model.family.native_web());
    let now = now_ms();
    let lock_state = Rc::new(tool_lock_state(&settings, lock_model.as_ref(), now).with_called(props.conversation.called_tools.clone()));
    // Redraw when the cache goes cold, so the locks go with it, and at each whole minute of its countdown. Nothing renders while idle, so the moments have to be asked for.
    if lock_state.warm
        && let Some(until) = lock_state.warm_until
    {
        if state.with(|s| s.armed_until) != Some(until) {
            state.borrow_mut().armed_until = Some(until);
            let delay = std::time::Duration::from_millis((until - now).max(0) as u64 + 250);
            app.set_timer(delay, |_| repaint());
        }
        let minute = (until - now).max(0) / 60_000;
        if state.with(|s| s.armed_minute) != Some(minute) {
            state.borrow_mut().armed_minute = Some(minute);
            let delay = std::time::Duration::from_millis(((until - now).max(0) % 60_000) as u64 + 50);
            app.set_timer(delay, |_| repaint());
        }
    }
    let lock = Rc::new(lock_state.lock.clone());

    // What the rail counts. Host-derived tools and the preview lifecycle ones follow switches, so they are not counted, and the orchestration tools are the agents page's.
    let tool_groups = grouped_tools(&props.tools);
    let (mut tools_on, mut tools_total, mut orchestration_on, mut orchestration_total) = (0, 0, 0, 0);
    let mut group_counts: Vec<(ToolCategory, usize, usize)> = Vec::new();
    for (category, group) in &tool_groups {
        let on = group.iter().filter(|tool| settings.enabled_tools.contains(&tool.name)).count();
        if *category == ToolCategory::Orchestration {
            orchestration_on += on;
            orchestration_total += group.len();
        } else {
            tools_on += on;
            tools_total += group.len();
            group_counts.push((*category, on, group.len()));
        }
    }
    let agents = &kept.agents;
    let workspace_keys: Option<Vec<String>> = props.workspaces.as_ref().map(|w| w.iter().map(|x| x.key.clone()).collect());
    let role_count = selected_agent_role_count(agents, &settings.agent_ids, workspace_keys.as_deref());
    // The tool-description page lists every profile but the built-in: that one is what selecting none means, so its id, or the retired guided one's, reads as no selection.
    let tool_description_files = &kept.tool_description_files;
    let tool_description_ids: Vec<String> = settings.tool_description_file_id.iter().filter(|id| !is_builtin_prompt_profile_id(Some(id.as_str()))).cloned().collect();
    let agent_descriptors = &kept.agent_descriptors;
    let workflow_tools_on = workflows::names(&settings.workflow_tools);

    let builtin_preset = editing_preset && props.preset_id.as_deref().is_some_and(is_builtin_conversation_preset);
    // A deleted preset leaves a dangling id, which reads as an unnamed draft.
    let applied_id = if presets.iter().any(|p| p.id == props.conversation.preset_id) { props.conversation.preset_id.clone() } else { String::new() };
    let open_template_id = if editing_preset { props.conversation.template_id.clone() } else { String::new() };

    // Read the body the first time the page is opened, and only then: the editor holds the draft, so re-reading would be a second chance to lose unsaved edits, not a refresh.
    if view == Page::Template && state.with(|s| s.template_read_for.as_deref() != Some(open_template_id.as_str())) {
        let id = open_template_id.clone();
        state.update(|s| {
            s.template_read_for = Some(id.clone());
            s.template_body = if id.is_empty() { Some(Vec::new()) } else { None };
        });
        if !id.is_empty() {
            let st = state.clone();
            let read = handlers.on_read_template.clone();
            // An unreadable body is an empty one to work from: the page still has to open, and saving overwrites whatever is there regardless.
            read(app, id, Box::new(move |_app, result| st.update(|s| s.template_body = Some(result.unwrap_or_default()))));
        }
    }

    let templates = if editing_preset { Vec::new() } else { listed(&props.templates) };
    let held_len = state.with(|s| s.held_template.as_ref().map(Vec::len));
    let template_count = held_len.unwrap_or_else(|| props.templates.iter().find(|x| x.id == open_template_id).map_or(0, |x| x.message_count as usize));
    let count_of = |page: Page| -> Option<usize> {
        match page {
            Page::Tools => Some(tools_on),
            Page::Workflows => Some(workflow_tools_on.len()),
            Page::Agents => Some(role_count),
            Page::Skills => Some(settings.skill_ids.len()),
            Page::Mcp => Some(settings.mcp_ids.len()),
            Page::Hooks => Some(settings.hook_ids.len()),
            Page::Template => Some(template_count),
            _ => None,
        }
    };
    // A preset's window has its own opening messages where a conversation has the presets and the templates.
    let has_templates = !editing_preset && handlers.templates.is_some();
    let pages: Vec<Page> = NAVIGATION
        .iter()
        .map(|(p, _)| *p)
        .filter(|p| match p {
            Page::Presets => !editing_preset,
            Page::Templates => has_templates,
            Page::Template => editing_preset,
            _ => true,
        })
        .collect();

    let commit: Rc<dyn Fn(&mut App, SettingsPatch, bool)> = {
        let (on_change, on_only, settings) = (handlers.on_change.clone(), handlers.on_change_conversation_only.clone(), settings.clone());
        Rc::new(move |app, patch, conversation_only| {
            if conversation_only {
                on_only(app, patch);
            } else {
                let mut next = (*settings).clone();
                patch(&mut next);
                on_change(app, next);
            }
        })
    };
    // Every change lands at once. One that moves what the warm cache was built from first notes the settings it moved away from, so the banner
    // can say what the next message will cost and undo it all in one press.
    let changed: Rc<dyn Fn(&mut App, SettingsPatch, bool)> = {
        let (commit, lock_state, settings, id) = (commit.clone(), lock_state.clone(), settings.clone(), scope.clone());
        Rc::new(move |app, patch, conversation_only| {
            if lock_state.warm {
                let mut after = (*settings).clone();
                patch(&mut after);
                if lock_touch(&lock_state, &settings, &after) {
                    take_cache_baseline(app, &id, &lock_state.lock, &settings);
                }
            }
            commit(app, patch, conversation_only);
        })
    };
    let update = {
        let changed = changed.clone();
        move |app: &mut App, patch: SettingsPatch| changed(app, patch, false)
    };
    let untick_dangling = {
        let (on_change, settings) = (handlers.on_change.clone(), settings.clone());
        move |kind: DanglingSelectionKind| -> Rc<dyn Fn(&mut App, String)> {
            let (on_change, settings) = (on_change.clone(), settings.clone());
            // Straight through: a dangling selection fails every run, so clearing it is never a cache question.
            Rc::new(move |app, id| on_change(app, without_dangling_selection(&settings, kind, &id)))
        }
    };
    let list_id = |page: &str| format!("catalog:{scope}:{page}");
    let on_delete_of = |kind: CatalogKind| -> Option<Rc<dyn Fn(&mut App, ResourceDescriptor)>> {
        handlers.on_delete_capability.clone().map(|f| -> Rc<dyn Fn(&mut App, ResourceDescriptor)> { Rc::new(move |app, resource| f(app, kind, resource, Box::new(|_, _| {}))) })
    };
    let ssh_machines = app.doc.assets.execution_environments.ssh_machines.clone();
    let unreadable = catalog.unreadable_levels.clone();

    let capability = |kind: CatalogKind, wire: &str, resources: Vec<ResourceDescriptor>, selected: Vec<String>, tone_of: Rc<dyn Fn(&str, bool) -> Option<LockTone>>, on_change: Rc<dyn Fn(&mut App, Vec<String>)>, dangling: Rc<dyn Fn(&mut App, String)>| CapabilityPage {
        kind,
        list_id: list_id(wire),
        resources,
        selected_ids: selected,
        single: false,
        tone_of: Some(tone_of),
        on_change,
        on_untick_dangling: Some(dangling),
        on_delete: on_delete_of(kind),
        unreadable_levels: unreadable.clone(),
        dangling_detail: None,
        selected_unavailable_detail: None,
        search_label: String::new(),
        empty_title: String::new(),
        add: None,
        footer: None,
        workspaces: props.workspaces.clone(),
        ssh_machines: ssh_machines.clone(),
        on_rescan: handlers.on_rescan.clone(),
        on_reveal: handlers.on_reveal.clone(),
        on_probe: None,
        row_actions: None,
        row_detail: None,
        row_badge: None,
    };
    let tone_list = |kind: LockedSettingKind, last: Vec<String>| -> Rc<dyn Fn(&str, bool) -> Option<LockTone>> {
        let lock_state = lock_state.clone();
        Rc::new(move |id: &str, selected: bool| lock_tone(&lock_state, kind, last.iter().any(|x| x == id), selected))
    };
    let flag = |enabled: bool, tone: Option<LockTone>, write: fn(&mut Settings, bool)| -> Flag {
        let changed = changed.clone();
        Flag { enabled, tone, on_change: Rc::new(move |app, v| changed(app, Rc::new(move |s| write(s, v)), false)) }
    };

    // A new entry is written to be used here, so it is selected, the way a new role is. An edit that made it another entry to the host takes this selection along. They land on the settings as they are once the save has rescanned.
    let select_saved = |field: fn(&mut Settings) -> &mut Vec<String>| -> Rc<dyn Fn(&mut App, Option<String>, String)> {
        let changed = changed.clone();
        Rc::new(move |app, old, new| {
            if old.as_ref() == Some(&new) {
                return;
            }
            let patch: SettingsPatch = {
                let (old, new) = (old.clone(), new.clone());
                Rc::new(move |s| {
                    let ids = field(s);
                    match &old {
                        Some(old) => {
                            if let Some(slot) = ids.iter_mut().find(|id| *id == old) {
                                slot.clone_from(&new);
                            }
                        }
                        None if ids.contains(&new) => {}
                        None => ids.push(new.clone()),
                    }
                })
            };
            changed(app, patch, true);
        })
    };

    let skill_switch = {
        let u = update.clone();
        let on = settings.skill_tool_enabled;
        SkillDelivery { scope: scope.clone(), on, tone: lock_tone(&lock_state, LockedSettingKind::SkillTool, lock.skill_tool, on), on_change: Rc::new(move |app, v| u(app, Rc::new(move |s| s.skill_tool_enabled = v))) }
    };
    let discovery_switch = {
        let u = update.clone();
        let on = settings.mcp_tool_discovery_enabled;
        Discovery { scope: scope.clone(), on, taken: lock_model.as_ref().is_none_or(|m| m.appends_tools), tone: lock_tone(&lock_state, LockedSettingKind::Discovery, lock.mcp_tool_discovery, on), on_change: Rc::new(move |app, v| u(app, Rc::new(move |s| s.mcp_tool_discovery_enabled = v))) }
    };
    let tool_tone_of: Rc<dyn Fn(&str, bool) -> Option<LockTone>> = {
        let (lock_state, last) = (lock_state.clone(), lock.tools.clone());
        Rc::new(move |id: &str, selected: bool| tool_tone(&lock_state, id, last.iter().any(|x| x == id), selected))
    };
    let tool_groups_of = |orchestration: bool, searchable: bool| -> E {
        let u = update.clone();
        ToolGroups {
            scope: scope.clone(),
            tools: props.tools.clone(),
            enabled_tools: settings.enabled_tools.clone(),
            on_change: Rc::new(move |app, tools| u(app, Rc::new(move |s| s.enabled_tools = tools.clone()))),
            expansion_key: scope.clone(),
            tone_of: Some(tool_tone_of.clone()),
            categories: Some(Rc::new(move |c| (c == ToolCategory::Orchestration) == orchestration)),
            searchable,
        }
        .view()
    };

    let needle = query.with(|q| q.trim().to_lowercase());
    let go: Rc<dyn Fn(&mut App, Page)> = {
        let (st, q) = (state.clone(), query.clone());
        Rc::new(move |_, page| {
            q.set(String::new());
            st.update(|s| s.view = page);
        })
    };

    let page_body: E = if !needle.is_empty() {
        let lists: Vec<(Page, CatalogKind, String, Vec<ResourceDescriptor>)> = vec![
            (Page::Skills, CatalogKind::Skills, list_id("skills"), scoped_resources(&catalog.skills, workspace_keys.as_deref())),
            (Page::Mcp, CatalogKind::Mcp, list_id("mcp"), scoped_resources(&catalog.mcps, workspace_keys.as_deref())),
            (Page::Hooks, CatalogKind::Hooks, list_id("hooks"), scoped_resources(&catalog.hooks, workspace_keys.as_deref())),
            (Page::Agents, CatalogKind::Agents, list_id("roles"), scoped_resources(agent_descriptors, workspace_keys.as_deref())),
            (Page::Prompt, CatalogKind::ToolDescriptions, list_id("toolDescriptions"), tool_description_files.clone()),
        ];
        let hits = search_hits(&scope, &needle, &pages, &tool_groups, &settings.workflow_tools, &lists, (&list_id("templates"), &templates), (&list_id("presets"), presets), &go);
        search_results(&scope, &query.get(), hits)
    } else {
        match view {
            Page::Overview => {
                let web = &settings.web_search;
                let search_on = web_leg_on(WebLeg::Search, Some(settings.web_search_enabled), web);
                let fetch_on = web_leg_on(WebLeg::Fetch, Some(settings.web_search_enabled), web);
                let on_off = |on: bool| if on { t("开", "on") } else { t("关", "off") };
                let mut web_line = tf("搜索：{search} · 抓取：{fetch}", "Search: {search} · Fetch: {fetch}", &[("search", &if search_on { search_backend_label(&web.provider) } else { t("关", "off").to_owned() }), ("fetch", &if fetch_on { fetch_backend_label(&web.fetch_provider) } else { t("关", "off").to_owned() })]);
                if search_on || fetch_on {
                    match web.domain_filter {
                        SearchDomainFilterMode::Exclude if !web.exclude_domains.is_empty() => web_line.push_str(&tf(" · 黑名单 {n} 条", " · blocklist of {n}", &[("n", &web.exclude_domains.len())])),
                        SearchDomainFilterMode::Include => web_line.push_str(&tf(" · 白名单 {n} 条", " · allowlist of {n}", &[("n", &web.include_domains.len())])),
                        _ => {}
                    }
                }
                let groups_line = group_counts.iter().map(|(c, on, total)| format!("{} {on}/{total}", crate::tools::group_label(*c))).collect::<Vec<_>>().join(" · ");
                let list = |found: &[&str]| match found.len() {
                    0 => t("未选", "none selected").to_owned(),
                    n if n <= 3 => found.join("、"),
                    n => tf("{names} 等 {n} 个", "{names} and {more} more", &[("names", &found[..3].join("、")), ("n", &n), ("more", &(n - 3))]),
                };
                let names = |resources: &[ResourceDescriptor], selected: &[String]| -> String { list(&selected.iter().filter_map(|id| resources.iter().find(|r| r.id == *id).map(|r| r.name.as_str())).collect::<Vec<_>>()) };
                let profile = tool_description_ids.first().map_or_else(|| t("内置 Korat concise", "built-in Korat concise").to_owned(), |id| tool_description_files.iter().find(|r| r.id == *id).map_or_else(|| id.clone(), |r| r.name.clone()));
                let mut rows = vec![
                    OverviewRow { page: Page::Tools, lines: vec![tf("已开 {on} / {total} 个", "{on} of {total} on", &[("on", &tools_on), ("total", &tools_total)]), groups_line] },
                    OverviewRow { page: Page::Workflows, lines: vec![list(&workflow_tools_on.iter().map(String::as_str).collect::<Vec<_>>())] },
                    OverviewRow { page: Page::Web, lines: vec![web_line] },
                    OverviewRow { page: Page::Memory, lines: vec![tf("全局记忆{g} · 项目记忆{p}", "Global memory {g} · project memory {p}", &[("g", &on_off(settings.global_memory_enabled)), ("p", &on_off(settings.project_memory_enabled))])] },
                    OverviewRow {
                        page: Page::Agents,
                        lines: vec![tf("{roles} 个角色 · 编排工具 {on}/{total} · 互发消息{m}", "{roles} roles · orchestration tools {on}/{total} · messaging {m}", &[("roles", &role_count), ("on", &orchestration_on), ("total", &orchestration_total), ("m", &on_off(settings.subagent_messaging_enabled))])],
                    },
                    OverviewRow { page: Page::Skills, lines: vec![names(&catalog.skills, &settings.skill_ids)] },
                    OverviewRow { page: Page::Mcp, lines: vec![names(&catalog.mcps, &settings.mcp_ids)] },
                    OverviewRow { page: Page::Hooks, lines: vec![names(&catalog.hooks, &settings.hook_ids)] },
                    OverviewRow {
                        page: Page::Prompt,
                        lines: vec![tf(
                            "工具说明：{profile} · 环境信息{env} · 通知作为{host}",
                            "Tool wording: {profile} · environment {env} · notices as {host}",
                            &[("profile", &profile), ("env", &on_off(settings.environment_prompt_enabled)), ("host", &if settings.host_message_container == HostMessageContainer::Box { t("工具结果", "tool results") } else { t("用户消息", "user messages") })],
                        )],
                    },
                ];
                if !editing_preset {
                    let applied = presets.iter().find(|preset| preset.id == applied_id);
                    rows.push(OverviewRow { page: Page::Presets, lines: vec![applied.map_or_else(|| t("未套用", "none applied").to_owned(), preset_name)] });
                }
                if has_templates {
                    let applied = templates.iter().find(|template| template.id == props.conversation.template_id);
                    rows.push(OverviewRow { page: Page::Templates, lines: vec![applied.map_or_else(|| t("未套用", "none applied").to_owned(), |template| template.name.clone())] });
                }
                if editing_preset {
                    rows.push(OverviewRow { page: Page::Template, lines: vec![tf("{n} 条开局消息", "{n} opening messages", &[("n", &template_count)])] });
                }
                overview_page(&scope, rows, go.clone())
            }
            Page::Tools => {
                let guards = flag(settings.file_write_guards_enabled, file_write_guards_tone(&lock_state, &settings), |s, v| s.file_write_guards_enabled = v);
                col().min_w(0.0).child(tool_groups_of(false, true)).child(guards_row(&scope, guards).border_top_faded(t_.divider))
            }
            Page::Workflows => {
                let u = update.clone();
                WorkflowsPage {
                    scope: scope.clone(),
                    tools: settings.workflow_tools.clone(),
                    lock: lock_state.clone(),
                    on_change: Rc::new(move |app, change| u(app, Rc::new(move |s| s.workflow_tools = change(&s.workflow_tools)))),
                }
                .view()
            }
            Page::Web => {
                let remembered = remembered_legs(app, &format!("conversation:{scope}"));
                web_section(&scope, &settings, &lock_state, &changed, native_web, app.doc.assets.web_search.clone(), remembered).view()
            }
            Page::Memory => {
                let global = flag(settings.global_memory_enabled, lock_tone(&lock_state, LockedSettingKind::Memory, lock.global_memory, settings.global_memory_enabled), |s, v| s.global_memory_enabled = v);
                let project = flag(settings.project_memory_enabled, lock_tone(&lock_state, LockedSettingKind::Memory, lock.project_memory, settings.project_memory_enabled), |s, v| s.project_memory_enabled = v);
                // Which of the two windows is open: the project's, or the global one.
                let open = use_state(("memory-open", scope.as_str()), || None::<bool>);
                // The project's own workspaces, by the project as it is now: a folder attached to the conversation alone is no part of it.
                let workspaces = props.workspaces.is_some().then(|| capability_workspaces(app.active_workspace(), &[])).filter(|w| !w.is_empty());
                let rows = memory_rows(&scope, global, project, Some(manage_button(&scope, false, &open)), workspaces.is_some().then(|| manage_button(&scope, true, &open)));
                let shown = open.get().filter(|project| !project || workspaces.is_some()).map(|project| MemoryWindow {
                    scope: scope.clone(),
                    workspaces: workspaces.filter(|_| project),
                    ssh_machines: ssh_machines.clone(),
                    on_close: Rc::new(move |_| open.set(None)),
                });
                let window = shown.map(|w| w.view(app));
                col().min_w(0.0).child(rows).child(window)
            }
            Page::Agents => {
                let (u1, u2) = (update.clone(), update.clone());
                let on_only = handlers.on_change_conversation_only.clone();
                let messaging = flag(settings.subagent_messaging_enabled, subagent_messaging_tone(&lock_state, &settings), |s, v| s.subagent_messaging_enabled = v);
                let roles = RolesPage {
                    list_id: list_id("roles"),
                    agent_ids: settings.agent_ids.clone(),
                    allow_roleless: settings.allow_roleless_subagents,
                    on_select: Rc::new(move |app, ids| u1(app, Rc::new(move |s| s.agent_ids = ids.clone()))),
                    on_allow_roleless: Rc::new(move |app, v| u2(app, Rc::new(move |s| s.allow_roleless_subagents = v))),
                    // A role written from here is meant to be used here: creating one also selects it. The save resolves after a rescan, so this has to land on the settings as they are by then,
                    // not as they were when Save was pressed: hence a patch. Roles take part in no lock, so nothing about this is a cache question.
                    on_created: Rc::new(move |app, id| {
                        on_only(app, Rc::new(move |s| {
                            s.agent_ids.retain(|e| *e != id);
                            s.agent_ids.push(id.clone());
                        }));
                    }),
                    on_untick_dangling: Some(untick_dangling(DanglingSelectionKind::Agents)),
                    role_tools: props.role_tools.clone(),
                    workspaces: props.workspaces.clone(),
                    project: if props.workspaces.is_some() { capability_workspaces(app.active_workspace(), &[]) } else { Vec::new() },
                    handlers: handlers.clone(),
                    templates: props.templates.clone(),
                            }
                .view(app);
                col().min_w(0.0).child(tool_groups_of(true, false)).child(messaging_row(&scope, messaging).border_top_faded(t_.divider)).child(section_heading(t("角色", "Roles")).border_top_faded(t_.divider)).child(roles)
            }
            Page::Skills => {
                let u = update.clone();
                let page = CapabilityPage {
                    search_label: t("搜索技能", "Search skills").to_owned(),
                    empty_title: t("尚未发现技能", "No skills discovered").to_owned(),
                    footer: Some(skill_switch.view()),
                    ..capability(CatalogKind::Skills, "skills", catalog.skills.clone(), settings.skill_ids.clone(), tone_list(LockedSettingKind::Skill, lock.skill_ids.clone()), Rc::new(move |app, ids| u(app, Rc::new(move |s| s.skill_ids = ids.clone()))), untick_dangling(DanglingSelectionKind::Skills))
                };
                editable_capability_page(app, page, &handlers, t("新建技能", "New skill"), select_saved(|s| &mut s.skill_ids))
            }
            Page::Mcp => {
                let u = update.clone();
                let page = CapabilityPage {
                    search_label: t("搜索 MCP Server", "Search MCP servers").to_owned(),
                    empty_title: t("尚未发现 MCP Server", "No MCP servers discovered").to_owned(),
                    footer: Some(discovery_switch.view()),
                    on_probe: handlers.on_probe.clone(),
                    ..capability(CatalogKind::Mcp, "mcp", catalog.mcps.clone(), settings.mcp_ids.clone(), tone_list(LockedSettingKind::Mcp, lock.mcp_ids.clone()), Rc::new(move |app, ids| u(app, Rc::new(move |s| s.mcp_ids = ids.clone()))), untick_dangling(DanglingSelectionKind::Mcp))
                };
                editable_capability_page(app, page, &handlers, t("新建 MCP Server", "New MCP server"), select_saved(|s| &mut s.mcp_ids))
            }
            Page::Hooks => {
                let u = update.clone();
                // The system prompt lists the selected hooks. A lock from before they were recorded knows nothing to tone.
                let tone: Rc<dyn Fn(&str, bool) -> Option<LockTone>> = match lock.hook_ids.clone() {
                    None => Rc::new(|_, _| None),
                    Some(last) => tone_list(LockedSettingKind::Hook, last),
                };
                let page = CapabilityPage {
                    search_label: t("搜索钩子", "Search hooks").to_owned(),
                    empty_title: t("尚未发现钩子", "No hooks discovered").to_owned(),
                    ..capability(CatalogKind::Hooks, "hooks", catalog.hooks.clone(), settings.hook_ids.clone(), tone, Rc::new(move |app, ids| u(app, Rc::new(move |s| s.hook_ids = ids.clone()))), untick_dangling(DanglingSelectionKind::Hooks))
                };
                editable_capability_page(app, page, &handlers, t("新建钩子", "New hook"), select_saved(|s| &mut s.hook_ids))
            }
            // One file words the whole run, so the list picks one: another row replaces it, and unticking it goes back to Korat concise. There is no workspace level: the files are read from ~/.korat/agent alone.
            Page::Prompt => {
                let environment = flag(settings.environment_prompt_enabled, environment_prompt_tone(&lock_state, &settings), |s, v| s.environment_prompt_enabled = v);
                let host = {
                    let changed = changed.clone();
                    host_message_row(&scope, settings.host_message_container, host_message_container_tone(&lock_state, &settings), Rc::new(move |app, value: HostMessageContainer| changed(app, Rc::new(move |s| s.host_message_container = value), false)))
                };
                let u = update.clone();
                let (ls, s2) = (lock_state.clone(), settings.clone());
                let (on_change, s3) = (handlers.on_change.clone(), settings.clone());
                // Whichever row is clicked, the profile the cache was worded with changes, so the lock marks every row alike.
                let tone: Rc<dyn Fn(&str, bool) -> Option<LockTone>> = Rc::new(move |_, _| prompt_profile_tone(&ls, &s2));
                let files = CapabilityPage {
                    kind: CatalogKind::ToolDescriptions,
                    list_id: list_id("toolDescriptions"),
                    resources: tool_description_files.clone(),
                    selected_ids: tool_description_ids.clone(),
                    single: true,
                    tone_of: Some(tone),
                    on_change: Rc::new(move |app, ids| u(app, Rc::new(move |s| s.tool_description_file_id = ids.first().cloned()))),
                    // A dangling file was never read: the host already worded the run with Korat concise, so going back to it rewrites nothing.
                    on_untick_dangling: Some(Rc::new(move |app, _| {
                        let mut next = (*s3).clone();
                        next.tool_description_file_id = None;
                        on_change(app, next);
                    })),
                    on_delete: None,
                    unreadable_levels: Vec::new(),
                    dangling_detail: Some(t("目录中已不存在；运行时用的是内置的 Korat concise", "No longer in the catalog. Runs use the built-in Korat concise instead.").to_owned()),
                    selected_unavailable_detail: Some(t("已选择，但文件里没有可用条目；运行时用的是内置的 Korat concise", "Selected, but the file has no usable entries. Runs use the built-in Korat concise instead.").to_owned()),
                    search_label: t("搜索工具说明文件", "Search tool-description files").to_owned(),
                    empty_title: t("尚未发现工具说明文件", "No tool-description files discovered").to_owned(),
                    add: None,
                    footer: None,
                    workspaces: Some(Vec::new()),
                    ssh_machines: Vec::new(),
                    on_rescan: handlers.on_rescan.clone(),
                    on_reveal: handlers.on_reveal.clone(),
                    on_probe: None,
                    row_actions: None,
                    row_detail: None,
                    row_badge: Some(Rc::new(|r| (r.source == agent_client::model::ResourceSource::Builtin).then(|| Badge::plain(t("内置", "Built-in"))))),
                }
                .view(app);
                col()
                    .min_w(0.0)
                    .child(lined([environment_row(&scope, environment), host, skill_switch.view(), discovery_switch.view()]))
                    .child(section_heading(t("工具说明文件", "Tool-description file")).border_top_faded(t_.divider))
                    .child(files)
            }
            Page::Templates => match handlers.templates.clone() {
                Some(template_handlers) => TemplatesPage {
                    list_id: list_id("templates"),
                    templates,
                    applied_id: props.conversation.template_id.clone(),
                    busy: app.conversation_is_busy(&scope),
                    has_messages: props.conversation.has_messages,
                    tools: props.tools.clone(),
                    enabled_tools: settings.enabled_tools.clone(),
                    image_input_supported: image_input,
                    handlers: template_handlers,
                    on_read: handlers.on_read_template.clone(),
                }
                .view(app),
                None => div(),
            },
            // The preset's own message queue. Each edit is written back as it lands, and saving mints the id when the preset has none and binds it immediately: the body is already on disk by then,
            // so deferring the binding to the window's Save would be a moment in which abandoning the window stranded it.
            Page::Template => {
                let contexts = state.with(|s| s.held_template.clone().or_else(|| s.template_body.clone()));
                let u = update.clone();
                let enabled = Rc::new(settings.enabled_tools.clone());
                let on_save: Rc<dyn Fn(&mut App, Vec<ContextItem>, ops::Done<()>)> = if builtin_preset {
                    let st = state.clone();
                    Rc::new(move |app, contexts, done| {
                        st.update(|s| s.held_template = Some(contexts));
                        done(app, Ok(()));
                    })
                } else {
                    let (st, write, bind, preset_id, id_now) = (state.clone(), handlers.on_write_template.clone(), handlers.on_bind_preset_template.clone(), props.preset_id.clone(), open_template_id.clone());
                    Rc::new(move |app, contexts: Vec<ContextItem>, done| {
                        let (st, bind, preset_id, id_now2, held) = (st.clone(), bind.clone(), preset_id.clone(), id_now.clone(), contexts.clone());
                        write(app, id_now.clone(), contexts, Box::new(move |app, result| match result {
                            Ok(saved) => {
                                st.update(|s| {
                                    s.template_body = Some(held);
                                    s.template_read_for = Some(saved.clone());
                                });
                                if saved != id_now2
                                    && let (Some(p), Some(bind)) = (preset_id, bind)
                                {
                                    bind(app, p, saved);
                                }
                                done(app, Ok(()));
                            }
                            Err(reason) => done(app, Err(reason)),
                        }));
                    })
                };
                TemplateEditor {
                    key: format!("pane:{scope}"),
                    template_id: open_template_id.clone(),
                    contexts,
                    tools: props.tools.clone(),
                    enabled_tools: settings.enabled_tools.clone(),
                    editable: true,
                    image_input_supported: image_input,
                    autosave: true,
                    on_save: Some(on_save),
                    on_enable_tools: Some(Rc::new(move |app, names| {
                        let mut all = (*enabled).clone();
                        for n in names {
                            if !all.contains(&n) {
                                all.push(n);
                            }
                        }
                        u(app, Rc::new(move |s| s.enabled_tools = all.clone()));
                    })),
                }
                .view(app)
            }
            Page::Presets => {
                let (rename, delete, overwrite) = (handlers.on_rename_preset.clone(), handlers.on_delete_preset.clone(), handlers.on_overwrite_preset.clone());
                let (st, all, conv_settings) = (state.clone(), presets.clone(), settings.clone());
                let name_one = |blank: bool| -> Rc<dyn Fn(&mut App)> {
                    let (st, key) = (state.clone(), format!("save-as-name:{scope}"));
                    Rc::new(move |_| {
                        st.update(|s| s.save_as = Some(SaveAs { blank, ..SaveAs::default() }));
                        focus_request(("field", key.as_str()));
                    })
                };
                let with_messages: std::collections::HashSet<String> = presets.iter().filter(|preset| app.preset_template(preset).is_some()).map(|preset| preset.id.clone()).collect();
                // Applying one moves the settings as changing them by hand does, so the banner says what that costs and takes it back; not where the messages go
                // too, which no undoing brings back.
                let on_apply: Rc<dyn Fn(&mut App, String)> = {
                    let (apply, lock_state, settings, id_now, replaces) = (handlers.on_apply_preset.clone(), lock_state.clone(), settings.clone(), scope.clone(), with_messages.clone());
                    Rc::new(move |app, id| {
                        if lock_state.warm && !replaces.contains(&id) {
                            take_cache_baseline(app, &id_now, &lock_state.lock, &settings);
                        }
                        apply(app, id);
                    })
                };
                PresetsPage {
                    list_id: list_id("presets"),
                    presets: presets.clone(),
                    applied_id: applied_id.clone(),
                    busy: app.conversation_is_busy(&scope),
                    with_messages,
                    on_apply,
                    on_open: Rc::new(move |_, id| {
                        let Some(preset) = all.iter().find(|p| p.id == id) else { return };
                        st.update(|s| s.preset_draft = Some(PresetDraft { id: preset.id.clone(), settings: preset_body_as_settings(preset, &conv_settings), view: None }));
                    }),
                    on_rename: Rc::new(move |app, id, name| {
                        if let Some(f) = &rename {
                            f(app, id, name);
                        }
                    }),
                    on_delete: Rc::new(move |app, id| {
                        if let Some(f) = &delete {
                            f(app, id);
                        }
                    }),
                    on_overwrite: Rc::new(move |app, id| {
                        if let Some(f) = &overwrite {
                            f(app, id);
                        }
                    }),
                    on_new: name_one(true),
                    on_save_current: name_one(false),
                }
                .view(app)
            }
        }
    };

    // The template page is a timeline, which brings its own scroller and its own edges, so that page gets the body flush.
    let flush = view == Page::Template && needle.is_empty();
    let nav_items: Vec<NavItem<Page>> = pages.iter().map(|p| NavItem { id: *p, icon: page_icon(*p), label: page_title(*p).to_owned(), count: count_of(*p), section: page_section(*p) }).collect();
    let in_window = props.window_title.is_some();
    // A preset's window saves from the foot of its rail.
    let save_btn = editing_preset.then(|| {
        let (st, on_save_as) = (state.clone(), handlers.on_save_as_preset.clone());
        let label_text = if builtin_preset { t("另存为新预设", "Save as new preset") } else { t("保存预设", "Save preset") };
        nav_action(btn(("settings-save", scope.as_str()), Look::Subtle, label_text), in_window).on_click(move |app: &mut App| {
            let held = if builtin_preset { st.with(|s| s.held_template.clone()) } else { None };
            if let Some(f) = &on_save_as {
                f(app, held);
            }
        })
    });
    let st_nav = state.clone();
    // The pane can be dragged down to the side column's floor, far narrower than a window: there the overview is the list of pages, a page is opened over it, and a way back is in its head.
    let pane_rect = rect_of(("conversation-settings-pane", scope.as_str()));
    if pane_rect.is_none() {
        // Its width is known from the first frame on, and nothing else would ask for the frame that uses it.
        repaint();
    }
    let narrow = !in_window && pane_rect.is_some_and(|r| r.w <= 430.0);
    let nav_style = if in_window {
        NavStyle::Window
    } else {
        NavStyle::Pane
    };
    let search = search_box(("settings-search", scope.clone()), &query, t("搜索设置", "Search settings"));
    let q_nav = query.clone();
    let (search, rail_search) = if narrow { (Some(search), None) } else { (None, Some(row().pb(4.0).min_w(0.0).child(search))) };
    let nav = settings_nav(&scope, t("对话设置分类", "Conversation settings categories"), nav_items, needle.is_empty().then_some(view), nav_style, props.window_title.clone(), rail_search, Rc::new(move |_, p| {
        q_nav.set(String::new());
        st_nav.update(|s| s.view = p);
    }), save_btn);

    // What stands above every page: what the warm cache makes of the changes made here.
    let banner = if !editing_preset && lock_state.warm && cache_banner_enabled(app) {
        cache_baseline(app, &scope, &lock_state.lock).filter(|b| !b.dismissed && lock_touch(&lock_state, &b.settings, &settings)).map(|b| cache_banner(&scope, b, &settings, handlers.on_change.clone()))
    } else {
        None
    };
    let warm_chip = (!editing_preset && lock_state.warm).then(|| warm_chip(lock_state.warm_until.map(|until| (until - now).max(0))));

    let page = if in_window {
        // In a window the page is a global settings page: it spans the page's column as theirs do, with no measure of its own.
        window_page(("settings-page-scroll", scope.as_str(), view), None, page_body, flush)
    } else {
        let edge = if narrow { 10.0 } else { 14.0 };
        let measure = |e: E| col().w_full().max_w(680.0).mx_auto().min_w(0.0).child(e);
        // (narrow: what the rail would hold)
        let at_root = view == Page::Overview || !needle.is_empty();
        let back = (narrow && !at_root).then(|| {
            let go = go.clone();
            row().gap(6.0).items_center().ml(-6.0).child(icon_btn(("settings-back", scope.as_str()), "ArrowLeft", t("返回", "Back")).size(28.0, 28.0).on_click(move |app: &mut App| go(app, Page::Overview))).child(name(page_title(view)))
        });
        let first = (back.is_some() || warm_chip.is_some()).then(|| row().items_center().gap(10.0).min_w(0.0).child(back.unwrap_or_else(div).flex1()).child(warm_chip.map(|c| c.h(28.0))));
        let search = search.filter(|_| at_root).map(|s| row().min_w(0.0).child(s));
        let lines: Vec<E> = [search, first, banner].into_iter().flatten().map(measure).collect();
        let head = (!lines.is_empty()).then(|| col().shrink0().child(col().px(edge).py(8.0).gap(8.0).children(lines)).child(sheet_line()));
        let stack = if flush { col().flex1().min_h(0.0).min_w(0.0).child(page_body) } else { col().flex1().min_h(0.0).min_w(0.0).scroll_y().key(("settings-page-scroll", scope.as_str(), view)).px(edge).pt(8.0).pb(20.0).child(col().w_full().max_w(680.0).mx_auto().min_w(0.0).child(page_body)) };
        col().flex1().min_w(0.0).min_h(0.0).child(head).child(stack)
    };

    let frame = if in_window && window_strip() { col() } else { row() };
    let page = if in_window && window_strip() { page.border_top(t_.divider) } else { page };
    let mut pane = frame.key(("conversation-settings-pane", scope.as_str())).flex1().min_w(0.0).min_h(0.0).when(in_window, |e| e.role(Role::Region).aria_label(if editing_preset { t("预设设置", "Preset settings") } else { t("对话设置", "Conversation settings") })).when(!narrow, |e| e.child(nav)).child(page.key(("settings-page", scope.as_str())).turns(view));
    pane = pane.child(save_as_dialog(&state, &scope, &props, list_id("presets")));
    pane = pane.child(preset_window(app, &state, &props, presets));
    pane
}

/// The entries a conversation may select: the global level and each of its workspaces. `None` is a preset's window, which sees every level.
fn scoped_resources(resources: &[ResourceDescriptor], workspace_keys: Option<&[String]>) -> Vec<ResourceDescriptor> {
    resources.iter().filter(|r| r.workspace_key.as_ref().is_none_or(|k| workspace_keys.is_none_or(|ws| ws.contains(k)))).cloned().collect()
}

fn search_backend_label(selection: &SearchProviderSelection) -> String {
    match selection {
        SearchProviderSelection::Explicit { provider_kind } => search_providers().iter().find(|p| p.kind == *provider_kind).map_or_else(|| t("未知提供商", "unknown provider").to_owned(), |p| p.label.to_owned()),
        _ => t("原生", "native").to_owned(),
    }
}

fn fetch_backend_label(selection: &FetchProviderSelection) -> String {
    match selection {
        FetchProviderSelection::Explicit { provider_kind } => search_providers().iter().find(|p| p.kind == *provider_kind).map_or_else(|| t("未知提供商", "unknown provider").to_owned(), |p| p.label.to_owned()),
        _ => t("原生", "native").to_owned(),
    }
}

// ---------------------------------------------------------------- the overview

/// One line of the overview: a page, and what it holds put in a sentence.
struct OverviewRow {
    page: Page,
    lines: Vec<String>,
}

/// The page the pane opens on: every other page in a line, each a way into it. Nothing here changes anything, so nothing here can surprise.
fn overview_page(scope: &str, rows: Vec<OverviewRow>, go: Rc<dyn Fn(&mut App, Page)>) -> E {
    let t_ = theme();
    lined(rows.into_iter().map(|row_| {
        let (go, page) = (go.clone(), row_.page);
        let title = page_title(page);
        say(title);
        let lines: Vec<String> = row_.lines.into_iter().filter(|l| !l.is_empty()).inspect(|l| say(l)).collect();
        row()
            .key(("overview", scope, page))
            .items_center()
            .gap(10.0)
            .min_w(0.0)
            .min_h(44.0)
            .px(4.0)
            .hover_bg(t_.subtle_hover)
            .role(Role::Link)
            .aria_label(title)
            .on_click(move |app: &mut App| go(app, page))
            .child(icon(page_icon(page), 16.0).color(t_.text_secondary).shrink0())
            .child(text(title).ty(BODY_SMALL).nowrap().w(84.0).shrink0())
            .child(text(lines.join(" · ")).ty(CAPTION).color(t_.text_tertiary).ellipsis().flex1().min_w(0.0))
            .child(icon("ChevronRight", 14.0).color(t_.text_tertiary).shrink0())
    }))
}

// ---------------------------------------------------------------- switches drawn on two pages

/// How skills reach the model: listed, with bodies on demand, or written into the prompt. On the skills page below the list, and with the other prompt choices.
struct SkillDelivery {
    scope: String,
    on: bool,
    tone: Option<LockTone>,
    on_change: Rc<dyn Fn(&mut App, bool)>,
}

impl SkillDelivery {
    fn view(&self) -> E {
        SwitchRow {
            key: format!("{}:skill-tool", self.scope),
            title: t("技能按需加载", "Load skills on demand").to_owned(),
            description: t("只给模型技能清单，需要时再取正文；关掉则全部拼进提示词。", "Shows the model a list of skills and loads a body when needed; off, every body goes into the prompt.").to_owned(),
            checked: self.on,
            label: if self.on { t("按需加载", "On demand") } else { t("拼进提示词", "In the prompt") }.to_owned(),
            tone: self.tone,
            disabled: false,
            disabled_note: None,
            control: None,
            on_change: self.on_change.clone(),
        }
        .view()
    }
}

/// Whether MCP tools are declared up front or only named, their schemas fetched when used.
struct Discovery {
    scope: String,
    on: bool,
    /// Whether the model at hand takes a tool in the middle of a conversation, which a fetched schema is. One that does not is told every tool up front.
    taken: bool,
    tone: Option<LockTone>,
    on_change: Rc<dyn Fn(&mut App, bool)>,
}

impl Discovery {
    fn view(&self) -> E {
        let what = t("只告诉模型工具名，用到时再取回参数说明；关掉则一开始就全部声明。", "Tells the model only the tool names and fetches a schema when one is used; off, every tool is declared up front.");
        let here = (self.on && !self.taken).then(|| t("现在用的模型不能中途加工具，对它一开始就全部声明。", "The model in use cannot take tools mid-conversation, so it is told them all up front."));
        SwitchRow {
            key: format!("{}:tool-discovery", self.scope),
            title: t("MCP 工具按需加载", "Load MCP tools on demand").to_owned(),
            description: [Some(what), here].into_iter().flatten().collect::<Vec<_>>().join("\n"),
            checked: self.on,
            label: if self.on { t("按需取回", "On demand") } else { t("全部声明", "All declared") }.to_owned(),
            tone: self.tone,
            disabled: false,
            disabled_note: None,
            control: None,
            on_change: self.on_change.clone(),
        }
        .view()
    }
}

/// The web page, as a conversation or a preset's window answers it. `native`: what the model at hand does by itself, if one is.
fn web_section(scope: &str, settings: &Settings, lock_state: &Rc<ToolLockState>, changed: &Rc<dyn Fn(&mut App, SettingsPatch, bool)>, native: Option<NativeWeb>, assets: agent_client::model::WebSearchAssets, remembered: crate::web::RememberedWebLegs) -> WebSection {
    let lock = &lock_state.lock;
    let backend_lock = |leg: WebLeg, current: WebBackendChoice| -> Option<BackendLock> {
        if backend_pinned(lock, leg) {
            return Some(BackendLock::Settled { note: settled_backend_hint().to_owned() });
        }
        backend_tone(lock_state, leg, current).map(|tone| BackendLock::Cache { note: lock_hint(tone).to_owned() })
    };
    let web = &settings.web_search;
    let access = Some(settings.web_search_enabled);
    let g = changed.clone();
    let on_web: Rc<dyn Fn(&mut App, WebPatch)> = Rc::new(move |app, patch: WebPatch| g(app, Rc::new(move |s| patch(&mut s.web_search)), true));
    let g2 = changed.clone();
    let write_access: Rc<dyn Fn(&mut App, bool, crate::web::WebLegPatch)> = Rc::new(move |app, enabled, patch| {
        g2(app, Rc::new(move |s| {
            s.web_search_enabled = enabled;
            patch.apply(&mut s.web_search);
        }), true);
    });
    WebSection {
        scope: scope.to_owned(),
        value: web.clone(),
        on_change: on_web,
        web_access: Some((settings.web_search_enabled, write_access)),
        web_search_assets: assets,
        subject: WebSubject::Conversation,
        native,
        search_lock: backend_lock(WebLeg::Search, WebBackendChoice::from(&web.provider)),
        fetch_lock: backend_lock(WebLeg::Fetch, WebBackendChoice::from(&web.fetch_provider)),
        search_tone: web_leg_tone(lock_state, WebLeg::Search, web_leg_on(WebLeg::Search, access, web)),
        fetch_tone: web_leg_tone(lock_state, WebLeg::Fetch, web_leg_on(WebLeg::Fetch, access, web)),
        remember_key: Some(format!("conversation:{scope}")),
        remembered,
    }
}

// ---------------------------------------------------------------- the warm cache

/// How long the cache stays warm, beside the page's line: what the locks on the rows are about.
fn warm_chip(remaining_ms: Option<i64>) -> E {
    let t_ = theme();
    let minutes = remaining_ms.map_or(0, |ms| (ms + 59_999) / 60_000);
    let said = tf("缓存还热 · 约 {n} 分钟", "Cache warm · about {n} min", &[("n", &minutes)]);
    say(&said);
    row()
        .items_center()
        .gap(4.0)
        .shrink0()
        .child(icon("Lock", 12.0).color(t_.cache_warm))
        .child(text(tf("{n} 分钟", "{n} min", &[("n", &minutes)])).ty(CAPTION).color(t_.text_secondary).nowrap())
        .tip(format!("{said}\n{}", t("带锁的设置在上一条请求的缓存里：改动它们，下一条消息会重建缓存。", "Settings with a lock are in the last request's cache: change one and the next message rebuilds it.")))
}

/// Said once the changes made here have moved what the warm cache was built from: the next message pays for the whole conversation again. The
/// change is already made, so this is not a question; undoing goes back to the settings before the first such change, in one press.
fn cache_banner(scope: &str, baseline: CacheBaseline, settings: &Settings, on_change: Rc<dyn Fn(&mut App, Settings)>) -> E {
    let t_ = theme();
    let (id_undo, id_ok, id_off) = (scope.to_owned(), scope.to_owned(), scope.to_owned());
    let restored = Settings {
        workflow_tools: agent_client::workflow_tools::put_back(&settings.workflow_tools, &baseline.settings.workflow_tools),
        ..apply_conversation_preset_settings(settings, &capture_conversation_preset_settings(&baseline.settings), &agent_client::reach::Reach::default())
    };
    let title_ = t("下一条消息会重建缓存", "The next message rebuilds the cache");
    say(title_);
    let body = t("这里改动了上一条请求缓存里的设置，整段对话会按未缓存重新计费一次。撤销就能保住缓存。", "A setting the last request cached has changed here, so the whole conversation is billed uncached once. Undo to keep the cache.");
    // One line, over the page: what happens, the way back, the ways out.
    row()
        .key(("cache-banner", scope))
        .wrap()
        .items_center()
        .gap(6.0)
        .role(Role::Status)
        .child(row().items_center().gap(6.0).flex1().min_w(160.0).child(icon("Lock", 14.0).color(t_.cache_warm)).child(text(title_).ty(BODY_SMALL).min_w(0.0)).tip(body))
        .child(btn(("cache-undo", scope), Look::Standard, t("撤销改动", "Undo changes")).h(28.0).tooltip(t("回到第一次改动前的设置。", "Back to the settings before the first change.")).on_click(move |app: &mut App| {
            on_change(app, restored.clone());
            drop_cache_baseline(app, &id_undo);
        }))
        .child(btn(("cache-never", scope), Look::Subtle, t("不再提示", "Don't show again")).h(28.0).on_click(move |app: &mut App| {
            turn_off_cache_banner(app);
            dismiss_cache_baseline(app, &id_off);
        }))
        .child(icon_btn(("cache-ok", scope), "X", t("知道了", "Got it")).size(28.0, 28.0).on_click(move |app: &mut App| dismiss_cache_baseline(app, &id_ok)))
}

// ---------------------------------------------------------------- the pane's search

/// One answer to the pane's search: where it is, and what taking it does: open the page, narrow that page's list to it, and light its row.
struct Hit {
    page: Page,
    icon: &'static str,
    title: String,
    detail: String,
    open: Rc<dyn Fn(&mut App)>,
}

/// The rows a search can land on that are not entries of a list, with words to find them by in either language.
fn setting_entries(scope: &str) -> Vec<(Page, &'static str, &'static str, Option<u64>)> {
    let row_of = |id: &str| Some(hash_key(("switch-row", format!("{scope}:{id}"))));
    vec![
        (Page::Web, t("网页搜索", "Web search"), "web search 网页搜索 联网 搜索提供商 search provider native 原生", row_of("web-search")),
        (Page::Web, t("网页抓取", "Web fetch"), "web fetch 网页抓取 读取网页 fetch provider 抓取提供商", row_of("web-fetch")),
        (Page::Web, t("域名过滤", "Domain filter"), "domain filter 域名过滤 黑名单 白名单 blocklist allowlist", Some(hash_key(("domain-row", scope)))),
        (Page::Web, t("搜索结果数", "Search result count"), "max results 搜索结果数 结果数量", Some(hash_key(("number-row", format!("{scope}:max-results"))))),
        (Page::Web, t("结果压缩", "Result compression"), "compression tokens 压缩 token", None),
        (Page::Memory, t("全局记忆", "Global memory"), "global memory 全局记忆 记住", row_of("global-memory")),
        (Page::Memory, t("项目记忆", "Project memory"), "project memory 项目记忆", row_of("project-memory")),
        (Page::Tools, t("文件写入保护", "File write guards"), "file write guards 文件写入保护 防误写 先读后写", row_of("file-write-guards")),
        (Page::Agents, t("子代理互发消息", "Subagent messaging"), "subagent messaging communication 子代理通信 互发消息", row_of("subagent-messaging")),
        (Page::Agents, t("允许无角色子代理", "Allow role-less subagents"), "roleless role-less 无角色子代理 角色", Some(hash_key(("switch-row", format!("catalog:{scope}:roles:roleless"))))),
        (Page::Prompt, t("告诉模型运行环境", "Tell the model its environment"), "environment prompt 环境信息 工作目录 日期 系统", row_of("environment-prompt")),
        (Page::Prompt, t("Korat 通知的送达方式", "How Korat's notices arrive"), "host message container user box 宿主消息容器 通知", Some(hash_key(("host-message-row", scope)))),
        (Page::Prompt, t("技能按需加载", "Load skills on demand"), "skill tool delivery 技能按需加载 技能交付", row_of("skill-tool")),
        (Page::Prompt, t("工具说明文件", "Tool-description file"), "tool description prompt profile 工具描述 工具说明 concise", None),
        (Page::Prompt, t("MCP 工具按需加载", "Load MCP tools on demand"), "tool discovery mcp 工具发现 按需", row_of("tool-discovery")),
    ]
}

/// What the search finds, in the order a person scans for it: pages, then settings, then tools, then entries of the lists.
#[allow(clippy::too_many_arguments)]
fn search_hits(scope: &str, needle: &str, pages: &[Page], tools: &[(ToolCategory, Vec<&ToolDescriptor>)], workflow_tools: &[agent_client::workflow_tools::WorkflowTool], lists: &[(Page, CatalogKind, String, Vec<ResourceDescriptor>)], (templates_list, templates): (&str, &[TemplateSummary]), (presets_list, presets): (&str, &[ConversationPreset]), go: &Rc<dyn Fn(&mut App, Page)>) -> Vec<Hit> {
    let matches = |hay: &[&str]| hay.iter().any(|h| h.to_lowercase().contains(needle));
    let mut hits = Vec::new();
    let to_page = |page: Page, flash_key: Option<u64>| -> Rc<dyn Fn(&mut App)> {
        let go = go.clone();
        Rc::new(move |app: &mut App| {
            go(app, page);
            if let Some(id) = flash_key {
                flash_id(app, id);
            }
        })
    };
    for page in pages {
        if matches(&[page_title(*page)]) {
            hits.push(Hit { page: *page, icon: page_icon(*page), title: page_title(*page).to_owned(), detail: t("页面", "Page").to_owned(), open: to_page(*page, None) });
        }
    }
    for (page, title, words, key) in setting_entries(scope) {
        if pages.contains(&page) && matches(&[title, words]) {
            hits.push(Hit { page, icon: page_icon(page), title: title.to_owned(), detail: tf("设置 · {page}", "Setting · {page}", &[("page", &page_title(page))]), open: to_page(page, key) });
        }
    }
    let tool_query = use_state(tool_query_key(scope), String::new);
    for (category, group) in tools {
        for tool in group.iter().filter(|tool| tool_matches(tool, needle)) {
            let page = if *category == ToolCategory::Orchestration { Page::Agents } else { Page::Tools };
            let (go, tq, label_, row_key) = (go.clone(), tool_query.clone(), tool.label.clone(), tool_row_key(scope, &tool.name));
            hits.push(Hit {
                page,
                icon: "Wrench",
                title: tool.label.clone(),
                detail: tf("工具 · {group}", "Tool · {group}", &[("group", &crate::tools::group_label(*category))]),
                open: Rc::new(move |app: &mut App| {
                    go(app, page);
                    // The tools page narrows its own list to the tool; the agents page has few enough rows to show them all.
                    if page == Page::Tools {
                        tq.set(label_.clone());
                    }
                    flash(app, row_key);
                }),
            });
        }
    }
    if let Some(offered) = agent_client::workflow_tools::offered() {
        let query = use_state(workflows::query_key(scope), String::new);
        for group in workflows::groups(&offered, workflow_tools) {
            for entry in group.entries.iter().filter(|e| matches(&[&e.name, &e.about, &group.name])) {
                let (go, tq, name, row_key) = (go.clone(), query.clone(), entry.name.clone(), workflows::row_key(scope, &group, entry));
                hits.push(Hit {
                    page: Page::Workflows,
                    icon: page_icon(Page::Workflows),
                    title: entry.name.clone(),
                    detail: format!("{} / {}", group.instance, group.name),
                    open: Rc::new(move |app: &mut App| {
                        go(app, Page::Workflows);
                        tq.set(name.clone());
                        flash_id(app, row_key);
                    }),
                });
            }
        }
    }
    for (page, kind, list_id, resources) in lists {
        if !pages.contains(page) {
            continue;
        }
        let capability_query = use_state(("capability-query", list_id.as_str()), String::new);
        for resource in resources.iter().filter(|r| matches(&[&r.name, &r.description])) {
            let (go, cq, name, row_key, page) = (go.clone(), capability_query.clone(), resource.name.clone(), catalog_row_key(list_id, &resource.id), *page);
            hits.push(Hit {
                page,
                icon: kind.icon(),
                title: resource.name.clone(),
                detail: page_title(page).to_owned(),
                open: Rc::new(move |app: &mut App| {
                    go(app, page);
                    cq.set(name.clone());
                    flash(app, row_key);
                }),
            });
        }
    }
    let named = templates.iter().filter(|template| matches(&[&template.name])).map(|template| (Page::Templates, templates_list, &template.id, template.name.clone()));
    let saved = presets.iter().filter(|p| matches(&[&preset_name(p), &p.description])).map(|preset| (Page::Presets, presets_list, &preset.id, preset_name(preset)));
    for (page, list, id, name) in saved.chain(named).filter(|(page, ..)| pages.contains(page)) {
        let (go, narrow, title, row_key) = (go.clone(), use_state(("capability-query", list), String::new), name.clone(), catalog_row_key(list, id));
        hits.push(Hit {
            page,
            icon: page_icon(page),
            title,
            detail: page_title(page).to_owned(),
            open: Rc::new(move |app: &mut App| {
                go(app, page);
                narrow.set(name.clone());
                flash(app, row_key);
            }),
        });
    }
    hits
}

/// The answers, in place of the page. Each opens where it lives.
fn search_results(scope: &str, query: &str, hits: Vec<Hit>) -> E {
    let t_ = theme();
    if hits.is_empty() {
        let none = tf("没有找到「{q}」", "Nothing found for “{q}”", &[("q", &query.trim())]);
        return row().h(120.0).center().child(small(none).ty(CAPTION));
    }
    let mut list = col().gap(1.0).min_w(0.0).role(Role::List);
    for (i, hit) in hits.into_iter().take(60).enumerate() {
        say(&hit.title);
        say(&hit.detail);
        let open = hit.open.clone();
        list = list.child(
            row()
                .key(("search-hit", scope, i))
                .items_center()
                .gap(10.0)
                .min_h(44.0)
                .px(4.0)
                .min_w(0.0)
                .hover_bg(t_.subtle_hover)
                .role(Role::Link)
                .aria_label(hit.title.clone())
                .on_click(move |app: &mut App| open(app))
                .child(icon(hit.icon, 14.0).color(t_.text_secondary))
                .child(col().flex1().min_w(0.0).child(text(hit.title).ty(CAPTION_STRONG).ellipsis()).child(text(hit.detail).ty(FINE).color(t_.text_tertiary).ellipsis()))
                .child(text(page_title(hit.page).to_owned()).ty(FINE).color(t_.text_tertiary).nowrap())
                .child(icon("ChevronRight", 12.0).color(t_.text_tertiary)),
        );
    }
    list
}

/// A new preset asks for a name, and one of this conversation's settings also whether its timeline is what the preset opens with. The new one opens in its window to
/// be set up; the other is done, and its row lights up.
fn create_preset_now(app: &mut App, state: &Local<PaneState>, props: &ConversationSettingsProps, list_id: &str) {
    let Some(request) = state.with(|s| s.save_as.clone()).filter(|r| !r.saving) else { return };
    let name = request.name.trim().to_owned();
    if name.is_empty() {
        return;
    }
    if request.blank {
        let Some(on_new) = props.handlers.on_new_preset.clone() else { return };
        let preset = on_new(app, name);
        let settings = preset_body_as_settings(&preset, &props.conversation.settings);
        return state.update(|s| {
            s.save_as = None;
            s.preset_draft = Some(PresetDraft { id: preset.id.clone(), settings, view: None });
        });
    }
    let Some(on_create) = props.handlers.on_create_preset.clone() else { return };
    let capture = request.capture_template && props.conversation.has_messages;
    state.update(|s| {
        if let Some(r) = &mut s.save_as {
            r.saving = true;
        }
    });
    let (st, list_id) = (state.clone(), list_id.to_owned());
    on_create(app, name, capture, Box::new(move |app, result: Result<ConversationPreset, String>| match result {
        Ok(preset) => {
            st.update(|s| s.save_as = None);
            flash(app, catalog_row_key(&list_id, &preset.id));
        }
        Err(reason) => {
            st.update(|s| {
                if let Some(r) = &mut s.save_as {
                    r.saving = false;
                }
            });
            fail(reason);
        }
    }));
}

fn save_as_dialog(state: &Local<PaneState>, scope: &str, props: &ConversationSettingsProps, list_id: String) -> Option<E> {
    let request = state.with(|s| s.save_as.clone())?;
    let name_key = format!("save-as-name:{scope}");
    let (st_name, st_check, st_close1, st_close2) = (state.clone(), state.clone(), state.clone(), state.clone());
    let create: Rc<dyn Fn(&mut App)> = {
        let (st, props) = (state.clone(), props.clone());
        Rc::new(move |app| create_preset_now(app, &st, &props, &list_id))
    };
    let submit = create.clone();
    let name_field = field(name_key.as_str(), request.name.clone())
        .placeholder(t("例如：代码评审", "e.g. Code review"))
        .on_change(move |_, v| st_name.update(|s| {
            if let Some(r) = &mut s.save_as {
                r.name = v;
            }
        }))
        .on_submit(move |app, _| submit(app))
        .build()
        .aria_label(t("预设名称", "Preset name"));
    // (a preset can only open with a timeline the conversation has)
    let check = (!request.blank && props.conversation.has_messages).then(|| check_row(("save-as-capture", scope), request.capture_template, t("把当前上下文存作开局消息", "Keep the current context as its opening messages"), move |_| st_check.update(|s| {
        if let Some(r) = &mut s.save_as {
            r.capture_template = !r.capture_template;
        }
    })));
    let disabled = request.name.trim().is_empty() || request.saving;
    let foot = vec![
        btn(("save-as-cancel", scope), Look::Standard, t("取消", "Cancel")).on_click(move |_| st_close1.update(|s| s.save_as = None)),
        btn(("save-as-confirm", scope), Look::Accent, if request.blank { t("新建", "Create") } else { t("保存", "Save") }).disabled(disabled).on_click(move |app: &mut App| create(app)),
    ];
    let title = if request.blank { t("新建对话预设", "New conversation preset") } else { t("把当前设置存成预设", "Save current settings as a preset") };
    let sheet = conv_sheet(("save-as", scope), 480.0, title, Rc::new(move |_| st_close2.update(|s| s.save_as = None)));
    Some(sheet.child([field_block(t("名称", "Name"), name_field, None)]).child(check.map(sheet_under)).foot(foot).build())
}

/// A preset opens into this same pane rather than a second editor: they would otherwise have to be kept in step by hand forever. It is handed no workspaces and every
/// tool there is: a preset is reusable and points at no project, no machine and no model in particular. Closing it with changes asks first.
fn preset_window(app: &mut App, state: &Local<PaneState>, props: &ConversationSettingsProps, presets: &[ConversationPreset]) -> Option<E> {
    let draft = state.with(|s| s.preset_draft.clone())?;
    let opened = presets.iter().find(|p| p.id == draft.id)?;
    let h = &props.handlers;
    let (st_change, st_only, st_save) = (state.clone(), state.clone(), state.clone());
    let draft_id = draft.id.clone();
    let (on_save_preset, on_save_copy) = (h.on_save_preset.clone(), h.on_save_preset_copy.clone());
    let handlers = Handlers {
        on_change: Rc::new(move |_, next| st_change.update(|s| {
            if let Some(d) = &mut s.preset_draft {
                d.settings = next;
            }
        })),
        on_change_conversation_only: Rc::new(move |_, patch| st_only.update(|s| {
            if let Some(d) = &mut s.preset_draft {
                patch(&mut d.settings);
            }
        })),
        on_create_preset: None,
        on_new_preset: None,
        on_overwrite_preset: None,
        on_fingerprint: None,
        on_rename_preset: None,
        on_delete_preset: None,
        on_save_preset: None,
        on_save_preset_copy: None,
        on_save_as_preset: Some(Rc::new(move |app, template_body| {
            let Some(settings) = st_save.with(|s| s.preset_draft.as_ref().map(|d| d.settings.clone())) else { return };
            let body = capture_conversation_preset_settings(&settings);
            if is_builtin_conversation_preset(&draft_id) {
                if let Some(f) = &on_save_copy {
                    f(app, draft_id.clone(), body, template_body);
                }
            } else if let Some(f) = &on_save_preset {
                f(app, draft_id.clone(), body);
            }
            st_save.update(|s| {
                s.preset_draft = None;
                s.asking_to_discard = false;
            });
        })),
        ..h.clone()
    };
    let save = handlers.on_save_as_preset.clone();
    let mut conversation = props.conversation.clone();
    conversation.id = format!("preset:{}", draft.id);
    conversation.preset_id = String::new();
    // The preset's own binding, read live rather than from the draft: saving a body binds the id at once, so the draft is not where that fact lives.
    conversation.template_id = opened.template_id.clone();
    conversation.settings = Rc::new(draft.settings.clone());
    let title = preset_name(opened);
    let changed = !same_conversation_preset_settings(&capture_conversation_preset_settings(&draft.settings), &capture_conversation_preset_settings(&preset_body_as_settings(opened, &draft.settings)));
    let inner_state = use_state(("conversation-settings", conversation.id.as_str()), || PaneState::new(draft.view.unwrap_or(Page::Overview)));
    let changed = changed || inner_state.with(|s| s.held_template.is_some());
    let inner = conversation_settings(
        app,
        ConversationSettingsProps {
            conversation,
            handlers,
            workspaces: None,
            tools: props.role_tools.clone(),
            mode: Mode::Preset,
            preset_id: Some(draft.id.clone()),
            initial_view: draft.view.unwrap_or(Page::Overview),
            window_title: Some(title.clone()),
            ..props.clone()
        },
    );
    let close: Rc<dyn Fn(&mut App)> = {
        let st = state.clone();
        Rc::new(move |_| st.update(|s| {
            if changed {
                s.asking_to_discard = true;
            } else {
                s.preset_draft = None;
            }
        }))
    };
    let question = state.with(|s| s.asking_to_discard).then(|| {
        let (stay, leave) = (state.clone(), state.clone());
        let words = t("有未保存的修改。", "There are unsaved changes.");
        say(words);
        let foot = vec![
            btn(("preset-window-discard", draft.id.as_str()), Look::Danger, t("放弃", "Discard")).on_click(move |_: &mut App| leave.update(|s| {
                s.preset_draft = None;
                s.asking_to_discard = false;
            })),
            btn(("preset-window-save", draft.id.as_str()), Look::Accent, if is_builtin_conversation_preset(&draft.id) { t("另存为新预设", "Save as new preset") } else { t("保存预设", "Save preset") }).on_click(move |app: &mut App| {
                let held = inner_state.with(|s| s.held_template.clone());
                if let Some(save) = &save {
                    save(app, held);
                }
            }),
        ];
        conv_sheet(("preset-window-unsaved", draft.id.as_str()), 420.0, tf("关闭「{name}」？", "Close “{name}”?", &[("name", &title)]), Rc::new(move |_: &mut App| stay.update(|s| s.asking_to_discard = false))).child([sheet_words(words)]).foot(foot).build()
    });
    let window = settings_window(("preset-window", draft.id.as_str()), &title, 1040.0, true, false, close, div(), inner);
    Some(div().child(window).child(question))
}
