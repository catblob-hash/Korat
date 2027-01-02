//! `AgentRolesPage` from `ConversationSettingsPages.tsx`, and `AgentRoleEditor.tsx`.
//!
//! A role is a file like a skill is, so its page is the same catalog page and the row's switch means the same thing: this conversation offers that role to the model.
//! Roles take part in no lock: a role's settings are no part of the calling conversation's prompt cache, so a change simply reaches the next subagent.

use std::collections::HashSet;

use agent_client::model::{AgentModelSelection, ApiProvider, CapabilityCatalog, ContextItem, ReasoningEffort, ResourceDescriptor, ToolCategory, ToolDescriptor, WebSearchAssets};
use agent_client::prelude::*;
use agent_client::tool_lock::{BUILTIN_PROMPT_PROFILE_ID, RETIRED_GUIDED_PROMPT_PROFILE_ID};

use crate::advanced::{remembered_legs, AdvancedPage, WebPatch, WebSection, WebSubject};
use crate::catalog::{Badge, CapabilityPage, CatalogKind};
use crate::location::LocationField;
use crate::logic::*;
use crate::ops::{Done, Handlers, SaveAgentRoleTarget, TemplateSummary};
use crate::template_editor::TemplateEditor;
use crate::templates::listed;
use crate::tools::ToolGroups;
use crate::widgets::*;
use agent_ui_common::popover_menu::{PopoverMenu, PopoverMenuItem, PopoverMenuSection};

// ---------------------------------------------------------------- the roles page

pub struct RolesPage {
    pub list_id: String,
    pub agent_ids: Vec<String>,
    pub allow_roleless: bool,
    pub on_select: Rc<dyn Fn(&mut App, Vec<String>)>,
    pub on_allow_roleless: Rc<dyn Fn(&mut App, bool)>,
    pub on_created: Rc<dyn Fn(&mut App, String)>,
    pub on_untick_dangling: Option<Rc<dyn Fn(&mut App, String)>>,
    /// The whole trusted tool catalogue, never a conversation's own list: a role is a global or project asset every conversation may select.
    pub role_tools: Rc<Vec<ToolDescriptor>>,
    /// `None` for a preset's window, which points at no workspace.
    pub workspaces: Option<Vec<CapabilityWorkspace>>,
    /// The project's own among them. Together they are the project's level: a role of any of them may name what is in all of them.
    pub project: Vec<CapabilityWorkspace>,
    pub handlers: Handlers,
    pub templates: Vec<TemplateSummary>,
}

/// Which role window is open over the page. An edit holds the entry as it was opened: a rescan that no longer finds it must not close the window under the user.
#[derive(Clone)]
enum OpenRoleEditor {
    Create,
    Edit(Rc<AgentRoleResource>),
}

impl RolesPage {
    pub fn view(self, app: &mut App) -> E {
        let editor = use_state(("role-editor-open", self.list_id.as_str()), || None::<OpenRoleEditor>);
        let catalog = app.doc.capabilities.clone();
        let providers: Rc<Vec<ApiProvider>> = Rc::new(app.doc.assets.api_providers.clone());
        let agents = Rc::new(agent_resources(&catalog));
        let workspace_keys: Option<Vec<String>> = self.workspaces.as_ref().map(|w| w.iter().map(|x| x.key.clone()).collect());
        let has_usable = has_usable_agent_role(&agents, &self.agent_ids, &providers, workspace_keys.as_deref());
        let resources: Vec<ResourceDescriptor> = agents.iter().map(|a| a.descriptor.clone()).collect();

        let (detail_agents, detail_providers) = (agents.clone(), providers.clone());
        let (badge_agents, badge_providers) = (agents.clone(), providers.clone());
        let (action_agents, action_editor) = (agents.clone(), editor.clone());
        let on_delete = self.handlers.on_delete_capability.clone().map(|f| -> Rc<dyn Fn(&mut App, ResourceDescriptor)> {
            Rc::new(move |app, resource: ResourceDescriptor| {
                let id = resource.id.clone();
                // A draft of a role whose file is gone would reopen on nothing, but only once it is known to be gone: a refused delete leaves the half-written edit in place.
                f(
                    app,
                    CatalogKind::Agents,
                    resource,
                    Box::new(move |app, removed| {
                        if removed {
                            forget_agent_role_draft(app, &id);
                        }
                    }),
                );
            })
        });
        let new_editor = editor.clone();
        let (allow, on_allow) = (self.allow_roleless, self.on_allow_roleless.clone());
        let hint = if has_usable { t("不指定角色的子代理沿用本对话的模型。", "A subagent with no role uses this conversation's model.") } else { t("当前没有可用角色，开关暂不生效。", "No usable role yet, so this switch has no effect.") };
        let add = icon_btn(("agent-role-add", self.list_id.as_str()), "Plus", t("新建角色", "New role")).size(28.0, 28.0).on_click(move |_| new_editor.set(Some(OpenRoleEditor::Create)));
        let footer = col()
            .child(
                SwitchRow {
                    key: format!("{}:roleless", self.list_id),
                    title: t("允许无角色子代理", "Allow role-less subagents").to_owned(),
                    description: hint.to_owned(),
                    checked: allow,
                    label: if allow { t("角色可选", "Role optional") } else { t("角色必填", "Role required") }.to_owned(),
                    tone: None,
                    disabled: false,
                    disabled_note: None,
                    control: None,
                    on_change: Rc::new(move |app, on| on_allow(app, on)),
                }
                .view(),
            );
        let page = CapabilityPage {
            kind: CatalogKind::Agents,
            list_id: self.list_id.clone(),
            resources,
            selected_ids: self.agent_ids.clone(),
            single: false,
            tone_of: None,
            on_change: self.on_select.clone(),
            on_untick_dangling: self.on_untick_dangling.clone(),
            on_delete,
            unreadable_levels: catalog.unreadable_levels.clone(),
            dangling_detail: None,
            selected_unavailable_detail: None,
            search_label: t("搜索角色", "Search roles").to_owned(),
            empty_title: t("尚未发现角色", "No roles discovered").to_owned(),
            add: Some(add),
            footer: Some(footer),
            workspaces: self.workspaces.clone(),
            ssh_machines: app.doc.assets.execution_environments.ssh_machines.clone(),
            on_rescan: self.handlers.on_rescan.clone(),
            on_reveal: self.handlers.on_reveal.clone(),
            on_probe: None,
            row_detail: Some(Rc::new(move |r| detail_agents.iter().find(|a| a.descriptor.id == r.id)?.role.as_ref().map(|role| agent_role_model_label(&role.model_selection, &detail_providers)))),
            row_badge: Some(Rc::new(move |r| {
                let role = badge_agents.iter().find(|a| a.descriptor.id == r.id)?.role.as_ref()?;
                (!agent_model_selection_is_available(&role.model_selection, &badge_providers)).then(|| Badge::warning(t("模型不可用", "No model")))
            })),
            // An unreadable file has no body to open; its reason is under its name, and the file is fixed where it lives.
            row_actions: Some(Rc::new(move |r| {
                let Some(agent) = action_agents.iter().find(|a| a.descriptor.id == r.id).filter(|a| a.role.is_some()) else { return Vec::new() };
                let (ed, res) = (action_editor.clone(), Rc::new(agent.clone()));
                vec![RowAction::new("configure", t("设置角色…", "Configure role…"), "Settings2", move |_| ed.set(Some(OpenRoleEditor::Edit(res.clone()))))]
            })),
        };
        let mut out = col().min_w(0.0).child(page.view(app));
        if let Some(open) = editor.get() {
            let closer = editor.clone();
            let on_created = self.on_created.clone();
            out = out.child(
                RoleEditor {
                    resource: match open {
                        OpenRoleEditor::Create => None,
                        OpenRoleEditor::Edit(r) => Some(r),
                    },
                    catalog: Rc::new(catalog),
                    providers,
                    tools: self.role_tools.clone(),
                    conversation_image_input_supported: model_choice_of(&app.doc).1.is_some_and(supports_vision),
                    web_search_assets: app.doc.assets.web_search.clone(),
                    templates: self.templates.clone(),
                    workspaces: self.workspaces.clone(),
                    project: self.project.clone(),
                    ssh_machines: app.doc.assets.execution_environments.ssh_machines.clone(),
                    handlers: self.handlers.clone(),
                    on_created: Some(on_created),
                    on_close: Rc::new(move |_| closer.set(None)),
                }
                .view(app),
            );
        }
        out
    }
}

// ---------------------------------------------------------------- the role window

/// The pages the role window lists down its left edge. Laid out the way a preset's window is, because it is the same kind of thing: one reusable body, opened to be edited.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RolePage {
    Role,
    Tools,
    Advanced,
    Skills,
    Mcp,
    Hooks,
    Template,
}

/// A role window's state, as `editorDrafts` keeps it.
#[derive(Clone, Debug, PartialEq)]
pub struct DraftState {
    /// The body the window opened on, `None` for a new role. The concurrency check.
    pub original: Option<AgentRole>,
    /// The level a new role is written at; `None` is the global `~/.korat/agent`.
    pub workspace_key: Option<String>,
    pub draft: AgentRole,
}

/// The role windows left open in mid-edit, by role. Deliberately not persisted: a draft that survived a restart would be an unsaved edit the user could no longer tell apart from a
/// saved one. Keyed by the role's catalog id, because a role belongs to no conversation, and `new:<level>` for the one not written yet.
#[derive(Default)]
struct RoleDrafts(Vec<(String, DraftState)>);

/// A ceiling, so a long session cannot accumulate drafts without bound.
const MAX_EDITOR_DRAFTS: usize = 64;
const NEW_ROLE_DRAFT_PREFIX: &str = "new:";

fn draft_key_of(resource: Option<&AgentRoleResource>, level: Option<&str>) -> String {
    match resource {
        Some(r) => r.descriptor.id.clone(),
        None => format!("{NEW_ROLE_DRAFT_PREFIX}{}", level.unwrap_or("global")),
    }
}

fn forget_new_role_draft(app: &mut App) {
    app.local::<RoleDrafts>().0.retain(|(k, _)| !k.starts_with(NEW_ROLE_DRAFT_PREFIX));
}

fn remember_draft(app: &mut App, key: String, state: DraftState) {
    // A new role's level is part of its key, so a change of level must not leave the old key behind as a second, stale copy.
    if key.starts_with(NEW_ROLE_DRAFT_PREFIX) {
        forget_new_role_draft(app);
    }
    let drafts = &mut app.local::<RoleDrafts>().0;
    drafts.retain(|(k, _)| *k != key);
    // Re-inserting moves the key to the end, so eviction drops the least recently touched draft.
    drafts.push((key, state));
    while drafts.len() > MAX_EDITOR_DRAFTS {
        drafts.remove(0);
    }
}

/// Drops a role's draft: its file is gone, and a draft of it would reopen on a role that no longer exists.
pub fn forget_agent_role_draft(app: &mut App, role_id: &str) {
    app.local::<RoleDrafts>().0.retain(|(k, _)| k != role_id);
}

fn level_of(resource: &ResourceDescriptor) -> Option<String> {
    resource.workspace_key.clone()
}

pub struct RoleEditor {
    /// The role being edited as the catalog listed it when opened; `None` creates one.
    pub resource: Option<Rc<AgentRoleResource>>,
    /// The live catalog: its roles answer the duplicate-name and concurrency checks, and its skills, servers and hooks are what the role's pages pick out of.
    pub catalog: Rc<CapabilityCatalog>,
    pub providers: Rc<Vec<ApiProvider>>,
    /// The whole trusted tool catalogue.
    pub tools: Rc<Vec<ToolDescriptor>>,
    pub conversation_image_input_supported: bool,
    pub web_search_assets: WebSearchAssets,
    /// The named ones are offered on the template page, to copy over the role's own.
    pub templates: Vec<TemplateSummary>,
    /// Where a new role may be written besides the global level. `None` is a preset's window, which offers the global level alone.
    pub workspaces: Option<Vec<CapabilityWorkspace>>,
    /// The project's own among them (`RolesPage::project`).
    pub project: Vec<CapabilityWorkspace>,
    /// For naming the SSH machine a level is on.
    pub ssh_machines: Vec<agent_client::model::SshMachineConfig>,
    pub handlers: Handlers,
    /// A save that wrote a new file. The opener selects it.
    pub on_created: Option<Rc<dyn Fn(&mut App, String)>>,
    pub on_close: Rc<dyn Fn(&mut App)>,
}

struct RoleWindow {
    editor: DraftState,
    page: RolePage,
    saving: bool,
    name_checked: bool,
    /// Every role opens on its own settings page, with the name ready to type: the one thing a new role cannot be saved without.
    focus_name: bool,
    template_body: Option<Vec<ContextItem>>,
    /// The id whose body `template_body` already holds: re-reading a body this editor just wrote would be a chance to lose what was typed since.
    held_template_id: Option<String>,
    template_generation: u64,
    /// The template to be copied over messages the role already has, once that is agreed to.
    pending_import: Option<TemplateSummary>,
    importing: bool,
}

/// Withheld from the role's picker. `orchestration`: the host strips it from every child, so ticking one could only make the role worse. By category rather than by name deliberately: a
/// second copy of the host's name list would drift in the dangerous direction. `memory`: availability derives from the switches, never from a tool list.
pub fn selectable_role_tools(tools: &[ToolDescriptor]) -> Vec<ToolDescriptor> {
    tools.iter().filter(|tool| tool.category != ToolCategory::Orchestration && tool.category != ToolCategory::Memory).cloned().collect()
}

/// What a new role may call: every row the picker draws, with the preview lifecycle tools brought along. The same set the host materialises for a file that names no tools.
pub fn every_selectable_tool_name(selectable: &[ToolDescriptor]) -> Vec<String> {
    let set: HashSet<String> = selectable.iter().map(|t| t.name.clone()).collect();
    let rows: Vec<String> = selectable.iter().map(|t| t.name.clone()).filter(|n| !is_host_derived_tool_name(n) && !is_preview_lifecycle_tool_name(n)).collect();
    canonical_agent_tool_names(&with_preview_lifecycle_tools(&rows, &set))
}

/// The workspaces whose skills, servers and hooks a role kept at `level` may name. The project's are one level spread over its folders, so a role in any of them reaches all of them;
/// a workspace that is not the project's stands by itself, and a global role reaches none: naming one workspace's skill would dangle, and fail its spawn, everywhere else.
pub fn reach_of(level: Option<&str>, project: &[CapabilityWorkspace], workspaces: &[CapabilityWorkspace]) -> Vec<CapabilityWorkspace> {
    let Some(level) = level else { return Vec::new() };
    if project.iter().any(|w| w.key == level) {
        return project.to_vec();
    }
    vec![workspaces.iter().find(|w| w.key == level).cloned().unwrap_or_else(|| {
        let (machine, path) = parse_capability_workspace_key(level);
        CapabilityWorkspace { number: 1, key: level.to_owned(), machine, path }
    })]
}

/// The role without the picks it cannot reach: the built-ins, the global level and `reach` stay.
pub fn with_reachable_picks(role: &AgentRole, reach: &[CapabilityWorkspace], catalog: &CapabilityCatalog) -> AgentRole {
    let reachable = |resources: &[ResourceDescriptor], ids: &[String]| -> Vec<String> {
        let in_scope: HashSet<&str> = resources.iter().filter(|e| e.source == agent_client::model::ResourceSource::Builtin || e.workspace_key.as_ref().is_none_or(|key| reach.iter().any(|w| w.key == *key))).map(|e| e.id.as_str()).collect();
        ids.iter().filter(|id| in_scope.contains(id.as_str())).cloned().collect()
    };
    let mut next = role.clone();
    next.skill_ids = reachable(&catalog.skills, &role.skill_ids);
    next.mcp_ids = reachable(&catalog.mcps, &role.mcp_ids);
    next.hook_ids = reachable(&catalog.hooks, &role.hook_ids);
    next
}

/// What a window opens on: a draft left open unless the file moved underneath it, in which case the file wins.
fn initial_state(app: &mut App, this: &RoleEditor, selectable: &[ToolDescriptor]) -> DraftState {
    let blank = |tools: Vec<String>| DraftState { original: None, workspace_key: None, draft: AgentRole { model_selection: AgentModelSelection::Inherit, tools, web_search: default_agent_role_web_search(), ..AgentRole::default() } };
    match &this.resource {
        None => {
            let remembered = app.local::<RoleDrafts>().0.iter().find(|(k, _)| k.starts_with(NEW_ROLE_DRAFT_PREFIX)).map(|(_, s)| s.clone());
            match remembered {
                None => blank(every_selectable_tool_name(selectable)),
                // A draft begun from another conversation may be for a workspace this one does not have: back to the global level, without what it can no longer name.
                Some(r) => {
                    let level = r.workspace_key.filter(|key| this.workspaces.iter().flatten().any(|w| w.key == *key));
                    DraftState { draft: with_reachable_picks(&r.draft, &this.reach(level.as_deref()), &this.catalog), workspace_key: level, original: r.original }
                }
            }
        }
        Some(resource) => {
            let id = &resource.descriptor.id;
            let remembered = app.local::<RoleDrafts>().0.iter().find(|(k, _)| k == id).map(|(_, s)| s.clone());
            if let (Some(r), Some(role)) = (&remembered, &resource.role)
                && r.original.as_ref().is_some_and(|o| same_agent_role(o, role))
            {
                return r.clone();
            }
            if remembered.is_some() {
                forget_agent_role_draft(app, id);
            }
            DraftState { original: resource.role.clone(), workspace_key: level_of(&resource.descriptor), draft: resource.role.clone().unwrap_or_else(|| blank(every_selectable_tool_name(selectable)).draft) }
        }
    }
}

fn explicit_model_options(providers: &[ApiProvider]) -> Vec<(String, String, String)> {
    let mut out = Vec::new();
    for p in providers.iter().filter(|p| p.enabled) {
        for m in &p.models {
            out.push((p.id.clone(), p.name.clone(), m.id.clone()));
        }
    }
    out
}

impl RoleEditor {
    fn reach(&self, level: Option<&str>) -> Vec<CapabilityWorkspace> {
        reach_of(level, &self.project, self.workspaces.as_deref().unwrap_or_default())
    }

    pub fn view(self, app: &mut App) -> E {
        let this = Rc::new(self);
        let resource_id = this.resource.as_ref().map_or_else(|| "new-role".to_owned(), |r| r.descriptor.id.clone());
        let selectable: Rc<Vec<ToolDescriptor>> = Rc::new(selectable_role_tools(&this.tools));
        // A different role is a different window: nothing typed into one may leak into the next.
        let window = use_state(("role-window", resource_id.as_str()), || {
            let editor = initial_state(app, &this, &selectable);
            // A remembered draft has already been typed into, and an existing role arrives with a valid name, so both answer for it at once.
            let name_checked = this.resource.is_some() || !editor.draft.name.trim().is_empty();
            RoleWindow { editor, page: RolePage::Role, saving: false, name_checked, focus_name: true, template_body: None, held_template_id: None, template_generation: 0, pending_import: None, importing: false }
        });
        if window.update(|w| std::mem::take(&mut w.focus_name)) {
            focus_request(("field", ("role-name", resource_id.as_str())));
        }
        let (page, draft, saving, name_checked) = window.with(|w| (w.page, w.editor.draft.clone(), w.saving, w.name_checked));
        let role_level: Option<String> = match &this.resource {
            Some(r) => level_of(&r.descriptor),
            None => window.with(|w| w.editor.workspace_key.clone()),
        };

        let draft_name = draft.name.trim().to_owned();
        let name_error = validate_agent_type_name(&draft_name);
        let agents = agent_resources(&this.catalog);
        // Two roles may share a name across levels, a workspace's own shadowing the global one, but not within one, where the model could not tell them apart.
        let duplicate_name = agents.iter().any(|e| Some(&e.descriptor.id) != this.resource.as_ref().map(|r| &r.descriptor.id) && e.descriptor.workspace_key == role_level && e.role.as_ref().map_or(e.descriptor.name.as_str(), |r| r.name.as_str()).trim() == draft_name);
        let show_name_error = name_checked && (name_error.is_some() || duplicate_name);

        // The template page: the body is read the first time it is opened and kept across leaving it, since every edit on it is already written through.
        let editor_template_id = draft.template_id.clone().unwrap_or_default();
        if page == RolePage::Template && window.with(|w| w.held_template_id.as_deref() != Some(editor_template_id.as_str())) {
            let id = editor_template_id.clone();
            window.update(|w| {
                w.held_template_id = Some(id.clone());
                w.template_body = if id.is_empty() { Some(Vec::new()) } else { None };
            });
            if !id.is_empty() {
                let w = window.clone();
                let read = this.handlers.on_read_template.clone();
                read(
                    app,
                    id,
                    // An unreadable body is an empty one to work from: the page still has to open, and the next save overwrites whatever is there regardless.
                    Box::new(move |_app, result| w.update(|w| w.template_body = Some(result.unwrap_or_default()))),
                );
            }
        }
        let template_count = window.with(|w| w.template_body.as_ref().map(Vec::len)).unwrap_or_else(|| this.templates.iter().find(|s| s.id == editor_template_id).map_or(0, |s| s.message_count as usize));

        let selectable_names: HashSet<&str> = selectable.iter().map(|t| t.name.as_str()).collect();
        // A file may name tools the picker does not offer; they are inert and left alone, but must not be counted.
        let visible_selected = draft.tools.iter().filter(|n| selectable_names.contains(n.as_str()) && !is_host_derived_tool_name(n) && !is_preview_lifecycle_tool_name(n)).count();

        let titles = |p: RolePage| match p {
            RolePage::Role => t("角色设置", "Role settings"),
            RolePage::Tools => t("工具", "Tools"),
            RolePage::Advanced => t("高级工具", "Advanced tools"),
            RolePage::Skills => t("技能", "Skills"),
            RolePage::Mcp => "MCP",
            RolePage::Hooks => t("钩子", "Hooks"),
            RolePage::Template => t("对话模板", "Conversation template"),
        };
        let nav_items = [
            (RolePage::Role, "Bot", None),
            (RolePage::Tools, "Wrench", Some(visible_selected)),
            (RolePage::Advanced, "SlidersHorizontal", None),
            (RolePage::Skills, "Box", Some(draft.skill_ids.len())),
            (RolePage::Mcp, "Blocks", Some(draft.mcp_ids.len())),
            (RolePage::Hooks, "FolderCog", Some(draft.hook_ids.len())),
            (RolePage::Template, "FileText", Some(template_count)),
        ]
        .into_iter()
        .map(|(id, ic, count)| NavItem { id, icon: ic, label: titles(id).to_owned(), count, section: None })
        .collect();

        let title = match &this.resource {
            // The name as it was opened: the title is how the user knows which role this window is, and should not change under them mid-rename.
            Some(r) => r.role.as_ref().map(|x| x.name.clone()).filter(|n| !n.is_empty()).unwrap_or_else(|| r.descriptor.name.clone()),
            None => t("新建角色", "New role").to_owned(),
        };
        let title = if title.is_empty() { t("角色设置", "Role settings").to_owned() } else { title };

        let save_this = this.clone();
        let save_window = window.clone();
        let footer = col()
            .gap(6.0)
            .child(nav_action(btn(("role-save", resource_id.as_str()), Look::Subtle, t("保存角色", "Save role")), true).disabled(saving).on_click(move |app: &mut App| save_editor(app, &save_this, &save_window)));
        let w_nav = window.clone();
        let nav = settings_nav(&format!("role:{resource_id}"), t("角色设置分类", "Role settings categories"), nav_items, Some(page), NavStyle::Window, Some(title.clone()), None, Rc::new(move |_, p| w_nav.update(|w| w.page = p)), Some(footer));

        let heading_action = match page {
            RolePage::Template => import_template_menu(app, &this, &window, &resource_id, template_count),
            _ => None,
        };
        let body = match page {
            RolePage::Role => role_page(&this, &window, &draft, show_name_error, name_error, duplicate_name, &draft_name),
            RolePage::Tools => {
                let w = window.clone();
                let this2 = this.clone();
                ToolGroups { scope: format!("role:{resource_id}"), tools: selectable.clone(), enabled_tools: draft.tools.clone(), on_change: Rc::new(move |app, tools| replace_draft(app, &this2, &w, |d| d.tools = tools)), expansion_key: resource_id.clone(), tone_of: None, categories: None, searchable: true }.view()
            }
            RolePage::Advanced => role_advanced(app, &this, &window, &draft, &resource_id),
            RolePage::Skills | RolePage::Mcp | RolePage::Hooks => role_capability_page(app, &this, &window, &draft, page, &resource_id, role_level.as_deref()),
            RolePage::Template => {
                let (body, generation) = window.with(|w| (w.template_body.clone(), w.template_generation));
                let run_reads_images = role_reads_images(&this, &draft);
                let role_tools: Vec<String> = draft.tools.iter().filter(|n| selectable_names.contains(n.as_str())).cloned().collect();
                let (w_enable, t_enable) = (window.clone(), this.clone());
                let (w_save, t_save, id_now) = (window.clone(), this.clone(), editor_template_id.clone());
                TemplateEditor {
                    key: format!("role:{resource_id}:{generation}"),
                    template_id: editor_template_id.clone(),
                    contexts: body,
                    tools: selectable.clone(),
                    enabled_tools: role_tools,
                    editable: true,
                    image_input_supported: run_reads_images,
                    autosave: true,
                    // A template that calls a tool the role lacks widens the role's own list, on Save like every other edit here.
                    on_enable_tools: Some(Rc::new(move |app, names| {
                        replace_draft(app, &t_enable, &w_enable, |d| {
                            for n in names {
                                if !d.tools.contains(&n) {
                                    d.tools.push(n);
                                }
                            }
                        });
                    })),
                    on_save: Some(Rc::new(move |app, contexts, done| write_role_template(app, &t_save, &w_save, id_now.clone(), contexts, done))),
                }
                .view(app)
            }
        };
        let flush = page == RolePage::Template;
        let page_el = window_page(("role-page-scroll", resource_id.as_str(), page), heading_action, body, flush).role(Role::Region).aria_label(t("角色设置", "Role settings"));

        // Deliberately not dismissible on its backdrop: a stray click would discard an in-progress role. The close button is a decision, and keeps the draft: nothing has been written either way.
        let w_close = window.clone();
        let close = this.on_close.clone();
        let win = settings_window(("role-window", resource_id.as_str()), &title, 1040.0, false, window_strip(), Rc::new(move |app: &mut App| {
            w_close.update(|w| w.pending_import = None);
            close(app);
        }), nav, page_el);
        let mut out = col().child(win);
        if let Some(template) = window.with(|w| w.pending_import.clone()) {
            let (cancel, accept, leave, th) = (window.clone(), window.clone(), window.clone(), this.clone());
            let words = tf("这个角色已有的 {count} 条消息会被「{name}」替换掉，不能撤销。", "The {count} messages this role already has are replaced by “{name}”. This cannot be undone.", &[("count", &template_count), ("name", &template.name)]);
            say(&words);
            let foot = vec![
                btn(("role-import-cancel", resource_id.as_str()), Look::Standard, t("取消", "Cancel")).on_click(move |_| cancel.update(|w| w.pending_import = None)),
                btn(("role-import-ok", resource_id.as_str()), Look::Danger, t("替换", "Replace")).on_click(move |app: &mut App| import_template(app, &th, &accept, template.clone())),
            ];
            let close = Rc::new(move |_: &mut App| leave.update(|w| w.pending_import = None));
            out = out.child(conv_sheet(("role-import", resource_id.as_str()), 440.0, t("替换对话模板？", "Replace the conversation template?"), close).child([sheet_words(words)]).foot(foot).build());
        }
        out
    }
}

/// Every edit lands in the draft cache as well as in state, so closing the window needs no save of its own.
fn replace_editor(app: &mut App, this: &Rc<RoleEditor>, window: &Local<RoleWindow>, change: impl FnOnce(&mut DraftState)) {
    let next = window.update(|w| {
        change(&mut w.editor);
        w.editor.clone()
    });
    remember_draft(app, draft_key_of(this.resource.as_deref(), next.workspace_key.as_deref()), next);
}

fn replace_draft(app: &mut App, this: &Rc<RoleEditor>, window: &Local<RoleWindow>, change: impl FnOnce(&mut AgentRole)) {
    replace_editor(app, this, window, |e| change(&mut e.draft));
}

fn name_error_text(duplicate: bool, error: Option<AgentTypeNameError>) -> Option<String> {
    if duplicate {
        return Some(t("同一位置已有同名的角色。", "A role with this name already exists at this location.").to_owned());
    }
    Some(match error? {
        AgentTypeNameError::Required => t("角色名称不能为空。", "A role name is required.").to_owned(),
        AgentTypeNameError::TooLong => tf("角色名称最多 {count} 个字符。", "A role name can contain at most {count} characters.", &[("count", &MAX_AGENT_TYPE_CHARS)]),
        AgentTypeNameError::Characters => t("角色名称不能包含换行或其它控制字符。", "A role name cannot contain newlines or other control characters.").to_owned(),
    })
}

fn role_page(this: &Rc<RoleEditor>, window: &Local<RoleWindow>, draft: &AgentRole, show_name_error: bool, name_error: Option<AgentTypeNameError>, duplicate: bool, draft_name: &str) -> E {
    let t_ = theme();
    let rid = this.resource.as_ref().map_or_else(|| "new-role".to_owned(), |r| r.descriptor.id.clone());
    let (w1, th1) = (window.clone(), this.clone());
    // Typing a name is the user taking up the question, so from the first keystroke the field answers live. Clearing it again does not put the complaint back.
    let name_field = field(("role-name", rid.as_str()), draft.name.clone()).on_change(move |app: &mut App, v| {
        if !v.trim().is_empty() {
            w1.update(|w| w.name_checked = true);
        }
        replace_draft(app, &th1, &w1, |d| d.name = v);
    });
    let name_hint = if show_name_error { name_error_text(duplicate, name_error).map(Hint::error) } else { None };
    let (w2, th2) = (window.clone(), this.clone());
    let description = field(("role-description", rid.as_str()), draft.description.clone())
        .placeholder(t("对抗式审查：负责证伪既有结论、挑错，不产出主线方案。", "Adversarial review: refutes existing conclusions and finds faults; does not produce the main proposal."))
        .multiline(88.0, 200.0)
        .on_change(move |app: &mut App, v| replace_draft(app, &th2, &w2, |d| d.description = v))
        .build();
    let renaming = this.resource.is_some() && window.with(|w| w.editor.original.as_ref().is_some_and(|o| o.name.trim() != draft_name));
    let identity = col()
        .gap(10.0)
        .child(field_block(t("名称", "Name"), name_field.build().aria_label(t("角色名称", "Role name")).aria_invalid(show_name_error), name_hint))
        .child(field_block(t("描述", "Description"), description.aria_label(t("子代理描述", "Subagent description")), Some(Hint::new(t("告诉主代理何时选用这个角色。", "Tells the main agent when to pick this role.")))))
        .child(renaming.then(|| small(t("改名不会换文件，选着它的对话仍然选着它；但已经按旧名称在跑的子代理不会自动跟随新名称。", "Renaming keeps the file, so conversations that select this role still do; a subagent already running under the old name does not follow the new one.")).color(t_.caution)));

    // Model selection. No option carries a dead binding, so the trigger says what the role is bound to rather than falling through to a working model the role does not have.
    let selection = draft.model_selection.clone();
    let unavailable = !agent_model_selection_is_available(&selection, &this.providers);
    let options = explicit_model_options(&this.providers);
    let trigger = match &selection {
        AgentModelSelection::Inherit => t("跟随对话模型", "Follow the conversation's model").to_owned(),
        AgentModelSelection::Explicit { provider_id, model_id } => {
            let label_text = this.providers.iter().find(|p| p.id == *provider_id).map_or_else(|| model_id.clone(), |p| format!("{} · {model_id}", p.name));
            if unavailable { tf("{model}（不可用）", "{model} (unavailable)", &[("model", &label_text)]) } else { label_text }
        }
        AgentModelSelection::Unavailable => t("请选择执行模型", "Choose an execution model").to_owned(),
    };
    let (w3, th3) = (window.clone(), this.clone());
    let mut rows = vec![SelectRow::new("inherit", t("跟随对话模型", "Follow the conversation's model"), move |app: &mut App| replace_draft(app, &th3, &w3, |d| d.model_selection = AgentModelSelection::Inherit)).checked(selection == AgentModelSelection::Inherit)];
    for (i, (provider_id, provider_name, model_id)) in options.into_iter().enumerate() {
        let on = matches!(&selection, AgentModelSelection::Explicit { provider_id: p, model_id: m } if *p == provider_id && *m == model_id);
        let (w, th) = (window.clone(), this.clone());
        rows.push(SelectRow::new(format!("model-{i}"), format!("{provider_name} · {model_id}"), move |app: &mut App| {
            let (provider_id, model_id) = (provider_id.clone(), model_id.clone());
            replace_draft(app, &th, &w, |d| d.model_selection = AgentModelSelection::Explicit { provider_id, model_id });
        }).checked(on));
    }
    let model_hint = if unavailable {
        if matches!(selection, AgentModelSelection::Explicit { .. }) {
            t("这个模型现在取不到——提供商还没拉取模型、被停用，或者这一行已经不在了。角色暂时不能被调用，但绑定会一直留着，模型回来就自动恢复。", "This model cannot be resolved right now — the provider has not fetched its models, is disabled, or the row is gone. The role cannot be called for now, but the binding is kept and recovers by itself once the model is back.")
        } else {
            t("这个角色现在没有可用的模型（旧版本记下的失效绑定）；请选择跟随对话或另一个可用模型。", "This role has no model to run on right now (a broken binding an older build recorded). Choose the conversation's model or another available one.")
        }
    } else {
        t("只列出已启用提供商的模型。", "Only models from enabled providers.")
    };
    let model_box = SelectBox { error: unavailable, ..SelectBox::new(format!("role:{rid}:model"), trigger, rows) };

    let effort = draft.effort;
    let (w4, th4) = (window.clone(), this.clone());
    let mut effort_rows = vec![SelectRow::new("inherit", t("跟随对话", "Follow the conversation"), move |app: &mut App| replace_draft(app, &th4, &w4, |d| d.effort = None)).checked(effort.is_none())];
    for level in REASONING_EFFORTS {
        let (w, th) = (window.clone(), this.clone());
        effort_rows.push(SelectRow::new(effort_label(level), effort_label(level), move |app: &mut App| replace_draft(app, &th, &w, |d| d.effort = Some(level))).checked(effort == Some(level)));
    }
    let effort_trigger: String = effort.map_or_else(|| t("跟随对话", "Follow the conversation").to_owned(), |e: ReasoningEffort| effort_label(e).to_owned());
    let effort_box = SelectBox::new(format!("role:{rid}:effort"), effort_trigger, effort_rows);

    // The built-in is a row here, unlike the conversation's page where "none picked" already is it: "Korat concise" pins the default even under a caller on another file. A choice the catalog
    // lost stays a visible option, or the closed select would show "follow" for a role that is not following.
    let choice = match draft.tool_description_file_id.as_deref() {
        Some(RETIRED_GUIDED_PROMPT_PROFILE_ID) => Some(BUILTIN_PROMPT_PROFILE_ID.to_owned()),
        other => other.map(str::to_owned),
    };
    let dangling = choice.clone().filter(|c| !c.is_empty() && !this.catalog.tool_description_files.iter().any(|f| f.id == *c));
    let (w5, th5) = (window.clone(), this.clone());
    let mut profile_rows = vec![SelectRow::new("", t("跟随调用方", "Follow the caller"), move |app: &mut App| replace_draft(app, &th5, &w5, |d| d.tool_description_file_id = None)).checked(choice.as_deref().is_none_or(str::is_empty))];
    for file in &this.catalog.tool_description_files {
        let (w, th, id) = (window.clone(), this.clone(), file.id.clone());
        profile_rows.push(SelectRow::new(file.id.clone(), file.name.clone(), move |app: &mut App| {
            let id = id.clone();
            replace_draft(app, &th, &w, |d| d.tool_description_file_id = Some(id));
        }).checked(choice.as_deref() == Some(file.id.as_str())));
    }
    if let Some(id) = &dangling {
        let (w, th, id2) = (window.clone(), this.clone(), id.clone());
        profile_rows.push(SelectRow::new(id.clone(), tf("不可用：{id}", "Unavailable: {id}", &[("id", id)]), move |app: &mut App| {
            let id = id2.clone();
            replace_draft(app, &th, &w, |d| d.tool_description_file_id = Some(id));
        }).checked(true));
    }
    let profile_trigger = match &choice {
        None => t("跟随调用方", "Follow the caller").to_owned(),
        Some(c) if c.is_empty() => t("跟随调用方", "Follow the caller").to_owned(),
        Some(c) => this.catalog.tool_description_files.iter().find(|f| f.id == *c).map_or_else(|| tf("不可用：{id}", "Unavailable: {id}", &[("id", c)]), |f| f.name.clone()),
    };
    let profile_box = SelectBox::new(format!("role:{rid}:profile"), profile_trigger, profile_rows);

    let location: Option<E> = match &this.resource {
        Some(r) => {
            say(&r.descriptor.location);
            let place = text(r.descriptor.location.clone()).ty(CAPTION).color(theme().text_secondary).tooltip(r.descriptor.location.clone());
            Some(field_block(t("位置", "Location"), row().child(place), None))
        }
        None => {
            let level = window.with(|w| w.editor.workspace_key.clone());
            let (w, th) = (window.clone(), this.clone());
            LocationField {
                scope: "agents",
                folder: "agents",
                workspaces: this.workspaces.as_deref().unwrap_or_default(),
                ssh_machines: &this.ssh_machines,
                level: level.as_deref(),
                // A new role that moves drops what it had picked and can no longer reach.
                on_pick: Rc::new(move |app, level| replace_editor(app, &th, &w, |e| {
                    e.draft = with_reachable_picks(&e.draft, &th.reach(level.as_deref()), &th.catalog);
                    e.workspace_key = level;
                })),
            }
            .view()
        }
    };
    let row_of = |id: &str, title: &str, hint: Hint, control: E| field_block(title.to_owned(), row().child(control), Some(hint)).key(("role-row", rid.as_str(), id));
    let picker = |select: SelectBox, name: &str| select.view().w(240.0).aria_label(name);
    identity
        .child(row_of("model", t("执行模型", "Model"), if unavailable { Hint::error(model_hint) } else { Hint::new(model_hint) }, picker(model_box, t("执行模型", "Execution model"))))
        .child(row_of("effort", t("思考程度", "Effort"), Hint::default(), picker(effort_box, t("思考程度", "Reasoning effort"))))
        .child(row_of("profile", t("工具描述", "Tool wording"), Hint::new(t("决定子代理的工具与提示词措辞。", "Sets the wording of the subagent's tools and prompts.")), picker(profile_box, t("工具描述", "Tool descriptions"))))
        .child(location)
}

/// The provider the role's own runs go through, when it is bound to one. A role that follows its caller runs on whichever model that is.
fn run_family(this: &RoleEditor, selection: &AgentModelSelection) -> Option<agent_client::model::ProviderFamily> {
    match selection {
        AgentModelSelection::Explicit { provider_id, .. } => this.providers.iter().find(|p| p.id == *provider_id).map(|p| p.family),
        AgentModelSelection::Inherit | AgentModelSelection::Unavailable => None,
    }
}

/// Whether a message written into this role's template can carry an image. A bound pair is asked directly; "inherit" is whatever the conversation runs on.
fn role_reads_images(this: &RoleEditor, draft: &AgentRole) -> bool {
    match &draft.model_selection {
        AgentModelSelection::Explicit { provider_id, model_id } => this.providers.iter().find(|p| p.enabled && p.id == *provider_id).and_then(|p| p.models.iter().find(|m| m.id == *model_id)).is_some_and(supports_vision),
        AgentModelSelection::Inherit => this.conversation_image_input_supported,
        AgentModelSelection::Unavailable => false,
    }
}

/// The preset's own advanced page with what a role has no field for left out: nothing on it follows the calling conversation.
fn role_advanced(app: &mut App, this: &Rc<RoleEditor>, window: &Local<RoleWindow>, draft: &AgentRole, resource_id: &str) -> E {
    let family = run_family(this, &draft.model_selection);
    let remember_key = this.resource.as_ref().map(|r| format!("role:{}", r.descriptor.id));
    let remembered = remembered_legs(app, remember_key.as_deref().unwrap_or(&format!("page:role:{resource_id}")));
    let (w, th) = (window.clone(), this.clone());
    AdvancedPage {
        scope: format!("role:{resource_id}"),
        web: WebSection {
            scope: format!("role:{resource_id}"),
            value: draft.web_search.clone(),
            on_change: Rc::new(move |app, patch: WebPatch| replace_draft(app, &th, &w, |d| patch(&mut d.web_search))),
            web_access: None,
            web_search_assets: this.web_search_assets.clone(),
            // The native backends are the role's own model's, not the conversation's the hints otherwise speak of.
            subject: WebSubject::Role,
            native: family.map(|family| family.native_web()),
            search_lock: None,
            fetch_lock: None,
            search_tone: None,
            fetch_tone: None,
            remember_key,
            remembered,
        },
        memory: None,
        file_write_guards: None,
        subagent_messaging: None,
        environment_prompt: None,
        host_messages: None,
    }
    .view()
}

/// The catalog pages a conversation's skills, servers and hooks are picked on, over the role's own lists, scoped to what the role can reach where it is kept. Not toned, and no delivery switch.
fn role_capability_page(app: &mut App, this: &Rc<RoleEditor>, window: &Local<RoleWindow>, draft: &AgentRole, page: RolePage, resource_id: &str, role_level: Option<&str>) -> E {
    let (kind, resources, selected, search, empty): (CatalogKind, Vec<ResourceDescriptor>, Vec<String>, &str, &str) = match page {
        RolePage::Skills => (CatalogKind::Skills, this.catalog.skills.clone(), draft.skill_ids.clone(), t("搜索技能", "Search skills"), t("尚未发现技能", "No skills discovered")),
        RolePage::Mcp => (CatalogKind::Mcp, this.catalog.mcps.clone(), draft.mcp_ids.clone(), t("搜索 MCP Server", "Search MCP servers"), t("尚未发现 MCP Server", "No MCP servers discovered")),
        _ => (CatalogKind::Hooks, this.catalog.hooks.clone(), draft.hook_ids.clone(), t("搜索钩子", "Search hooks"), t("尚未发现钩子", "No hooks discovered")),
    };
    let (w, th) = (window.clone(), this.clone());
    CapabilityPage {
        kind,
        list_id: format!("role:{resource_id}:{}", kind.wire()),
        resources,
        selected_ids: selected,
        single: false,
        tone_of: None,
        on_change: Rc::new(move |app, ids| {
            replace_draft(app, &th, &w, |d| match kind {
                CatalogKind::Skills => d.skill_ids = ids,
                CatalogKind::Mcp => d.mcp_ids = ids,
                _ => d.hook_ids = ids,
            });
        }),
        on_untick_dangling: None,
        on_delete: None,
        unreadable_levels: this.catalog.unreadable_levels.clone(),
        dangling_detail: None,
        selected_unavailable_detail: None,
        search_label: search.to_owned(),
        empty_title: empty.to_owned(),
        add: None,
        footer: None,
        workspaces: Some(this.reach(role_level)),
        ssh_machines: app.doc.assets.execution_environments.ssh_machines.clone(),
        on_rescan: this.handlers.on_rescan.clone(),
        on_reveal: this.handlers.on_reveal.clone(),
        on_probe: if kind == CatalogKind::Mcp { this.handlers.on_probe.clone() } else { None },
        row_actions: None,
        row_detail: None,
        row_badge: None,
    }
    .view(app)
}

/// Writes a body under the role's template and makes sure the draft cites it: the host mints the id on a first write, and the draft is the only place the role will ever learn it from.
fn write_role_template(app: &mut App, this: &Rc<RoleEditor>, window: &Local<RoleWindow>, template_id: String, contexts: Vec<ContextItem>, done: Done<()>) {
    let (th, w) = (this.clone(), window.clone());
    let held = contexts.clone();
    let write = this.handlers.on_write_template.clone();
    write(
        app,
        template_id.clone(),
        contexts,
        Box::new(move |app, result| match result {
            Ok(saved) => {
                w.update(|x| {
                    x.held_template_id = Some(saved.clone());
                    x.template_body = Some(held);
                });
                if saved != template_id {
                    replace_draft(app, &th, &w, |d| d.template_id = Some(saved));
                }
                done(app, Ok(()));
            }
            Err(reason) => done(app, Err(reason)),
        }),
    );
}

/// Copies a conversation template's messages over the role's own. They are written at once, as every other edit on this page is; the editor then starts again on them.
/// A copy: neither follows the other afterwards.
fn import_template(app: &mut App, this: &Rc<RoleEditor>, window: &Local<RoleWindow>, template: TemplateSummary) {
    window.update(|w| {
        w.pending_import = None;
        w.importing = true;
    });
    let (th, w) = (this.clone(), window.clone());
    let read = this.handlers.on_read_template.clone();
    read(
        app,
        template.id,
        Box::new(move |app, result| {
            let done = |w: &Local<RoleWindow>, result: Result<(), String>| {
                w.update(|x| {
                    x.importing = false;
                    match result {
                        Ok(()) => x.template_generation += 1,
                        Err(reason) => fail(reason),
                    }
                });
            };
            let contexts = match result {
                Ok(contexts) if contexts.is_empty() => return done(&w, Err(t("这个对话模板已经不在了。", "This conversation template is gone.").to_owned())),
                Ok(contexts) => contexts,
                Err(reason) => return done(&w, Err(reason)),
            };
            let id = w.with(|x| x.editor.draft.template_id.clone().unwrap_or_default());
            let w2 = w.clone();
            write_role_template(app, &th, &w, id, contexts, Box::new(move |_, result| done(&w2, result)));
        }),
    );
}

/// On the template page: the conversation templates, in the order their own page has them, to start this role's from. Nothing while there are none.
fn import_template_menu(app: &mut App, this: &Rc<RoleEditor>, window: &Local<RoleWindow>, resource_id: &str, template_count: usize) -> Option<E> {
    let named = listed(&this.templates);
    if named.is_empty() {
        return None;
    }
    let t_ = theme();
    let label_text = t("导入对话模板", "Import a template");
    let importing = window.with(|w| w.importing);
    let order = catalog_order(app, OrderScope::Templates);
    let items: Vec<PopoverMenuItem> = sort_by_order(&named, &order, |template| template.id.as_str())
        .into_iter()
        .map(|template| {
            let (th, w) = (this.clone(), window.clone());
            PopoverMenuItem::new(template.id.clone(), template.name.clone()).on(move |app: &mut App| {
                // (nothing to lose in an empty one)
                if template_count > 0 {
                    w.update(|x| x.pending_import = Some(template.clone()));
                } else {
                    import_template(app, &th, &w, template.clone());
                }
            })
        })
        .collect();
    let menu = PopoverMenu::new(import_template_menu_key(resource_id), label_text, move |_| {
        let fg = if importing { t_.text_disabled } else { t_.text_primary };
        button::<App>("").h(26.0).px(9.0).gap(5.0).child(icon("CopyPlus", 14.0).color(fg)).child(text(label_text).ty(CAPTION).color(fg).nowrap()).child(icon("ChevronDown", 12.0).color(t_.text_tertiary))
    });
    Some(menu.disabled(importing).menu_label(label_text).align_end().sections(move || vec![PopoverMenuSection::new("templates").items(items)]).build())
}

/// The key the template page's import menu goes by.
pub fn import_template_menu_key(resource_id: &str) -> String {
    format!("role:{resource_id}:import-template")
}

/// Save: the file this window opened has to be the file still there. Another window, a text editor or the host's own migration may have rewritten it since, and writing this draft over that
/// would silently undo it. A dead model binding is deliberately not a blocker: the role arrives in that state on its own, and refusing would trap every other edit behind fixing it.
fn save_editor(app: &mut App, this: &Rc<RoleEditor>, window: &Local<RoleWindow>) {
    if window.with(|w| w.saving) {
        return;
    }
    window.update(|w| w.name_checked = true);
    let catalog_now = agent_resources(&app.doc.capabilities);
    if let Some(resource) = &this.resource {
        let current = catalog_now.iter().find(|e| e.descriptor.id == resource.descriptor.id).and_then(|e| e.role.clone());
        let original = window.with(|w| w.editor.original.clone());
        if !matches!((&current, &original), (Some(c), Some(o)) if same_agent_role(c, o)) {
            return fail(t("此角色的文件已在别处变化。请关闭后重新打开再编辑。", "This role's file changed elsewhere. Close and reopen it before editing."));
        }
    }
    let (draft, key) = window.with(|w| (w.editor.draft.clone(), w.editor.workspace_key.clone()));
    let name = draft.name.trim().to_owned();
    let role_level = match &this.resource {
        Some(r) => level_of(&r.descriptor),
        None => key,
    };
    let duplicate = catalog_now.iter().any(|e| Some(&e.descriptor.id) != this.resource.as_ref().map(|r| &r.descriptor.id) && e.descriptor.workspace_key == role_level && e.role.as_ref().map_or(e.descriptor.name.as_str(), |r| r.name.as_str()).trim() == name);
    if let Some(complaint) = name_error_text(duplicate, validate_agent_type_name(&name)) {
        // The marked field is on the role page; a refusal read from any other page would point at something the user cannot see.
        window.update(|w| w.page = RolePage::Role);
        return fail(complaint);
    }
    // Lists canonical the way the host keeps them, so a reorder is not a change: tools sorted, the three id lists de-duplicated in the order they were picked.
    let dedup = |ids: &[String]| {
        let mut seen = HashSet::new();
        ids.iter().filter(|i| seen.insert(i.as_str())).cloned().collect::<Vec<_>>()
    };
    let body = AgentRole { name, tools: canonical_agent_tool_names(&draft.tools), disallowed_tools: canonical_agent_tool_names(&draft.disallowed_tools), skill_ids: dedup(&draft.skill_ids), mcp_ids: dedup(&draft.mcp_ids), hook_ids: dedup(&draft.hook_ids), ..clone_agent_role(&draft) };
    let target = match &this.resource {
        Some(r) => SaveAgentRoleTarget { id: Some(r.descriptor.id.clone()), workspace_key: r.descriptor.workspace_key.clone() },
        None => SaveAgentRoleTarget { id: None, workspace_key: role_level },
    };
    window.update(|w| {
        w.saving = true;
    });
    let (th, w) = (this.clone(), window.clone());
    let save = this.handlers.on_save_agent_role.clone().unwrap_or_else(|| Rc::new(crate::ops::save_agent_role));
    save(
        app,
        target,
        body,
        Box::new(move |app, result| {
            let saved = match result {
                Ok(id) => id,
                Err(reason) => {
                    w.update(|x| x.saving = false);
                    return fail(reason);
                }
            };
            // The draft has become the file, so it stops being a draft.
            match &th.resource {
                Some(r) => forget_agent_role_draft(app, &r.descriptor.id),
                None => {
                    forget_new_role_draft(app);
                    if let Some(f) = &th.on_created {
                        f(app, saved);
                    }
                }
            }
            w.update(|x| {
                x.saving = false;
                x.pending_import = None;
            });
            (th.on_close)(app);
        }),
    );
}
