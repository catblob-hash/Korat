//! What a conversation can use, which is what a preset is held against when it is put into one.
//!
//! A preset is kept by itself and used in any project, so what it names may not be there: a skill that was deleted, a server that belongs to another
//! project, a workflow's tool whose node is gone, a shell none of the project's machines has. There is one rule for all of it. The preset keeps the name,
//! since what is missing here may be there elsewhere, or come back; a conversation is given what it can use and never starts out with a dead name; and
//! [`Reach::gaps`] says what stays out, which is said once as it is applied ([`left_out_words`]). A name that merely could not be looked up (nothing was scanned yet, a machine did
//! not answer) is not a dead one, and goes in: a run leaves out what turns out to be missing.
//!
//! Shells are the other way round: a preset that has one means "with a shell", and which that is depends on the machine. Each machine without any of the
//! preset's gets the one it prefers.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use crate::machine_shells::{backend_of_tool, host_platform, known_shells, shell_backends_by_os, KnownShells, SHELL_BACKENDS};
use crate::model::{AppDocument, AttachedWorkspace, CapabilityCatalog, ConversationPresetSettings, Workspace};
use crate::task_tools::{is_host_derived_tool_name, unique_names};
use crate::tool_lock::is_builtin_prompt_profile_id;
use crate::workflow_tools::{self, Offered, WorkflowTool};
use crate::workspaces::{capability_workspaces, conversation_workspaces, ShellClone};
use crate::{t, tf, App};

/// What kind of thing a preset names.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GapKind {
    Skill,
    Mcp,
    Hook,
    Role,
    ToolDescriptions,
    WorkflowTool,
}

/// Something a preset names that a conversation does not get.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Gap {
    pub kind: GapKind,
    pub name: String,
}

/// The entries of the catalog, as one conversation sees them.
#[derive(Clone, Debug, Default)]
struct Entries {
    here: HashSet<String>,
    /// The ones of workspaces the conversation does not have, by name.
    elsewhere: HashMap<String, String>,
    /// Every level was read, so an entry that is in neither is nowhere.
    whole: bool,
}

/// Where something a preset names is.
enum Place<'a> {
    Here,
    Elsewhere(&'a str),
    Gone,
}

/// What a conversation can use. The default narrows nothing: every name goes in as it is.
#[derive(Clone, Debug, Default)]
pub struct Reach {
    /// The tools this build has.
    tools: Option<HashSet<String>>,
    entries: Option<Entries>,
    machines: Vec<KnownShells>,
    offered: Option<Arc<Offered>>,
}

impl Reach {
    /// A reach of these tools alone.
    pub fn of_tools(tools: HashSet<String>) -> Self {
        Self { tools: Some(tools), ..Self::default() }
    }

    /// The same with the entries of `catalog`, of which a conversation has the global ones and those of the workspaces `keys` (`None`: of every one).
    pub fn with_catalog(mut self, catalog: &CapabilityCatalog, keys: Option<&[String]>) -> Self {
        let mut entries = Entries { whole: catalog.unreadable_levels.is_empty(), ..Entries::default() };
        let all = catalog.skills.iter().chain(&catalog.mcps).chain(&catalog.hooks).chain(&catalog.tool_description_files).chain(catalog.agents.iter().map(|role| &role.descriptor));
        for entry in all {
            if entry.workspace_key.as_ref().is_none_or(|key| keys.is_none_or(|keys| keys.contains(key))) {
                entries.here.insert(entry.id.clone());
            } else {
                entries.elsewhere.insert(entry.id.clone(), entry.name.clone());
            }
        }
        self.entries = Some(entries);
        self
    }

    /// The same on these machines.
    pub fn with_machines(mut self, machines: Vec<KnownShells>) -> Self {
        self.machines = machines;
        self
    }

    /// The same with what the workflows register.
    pub fn with_offered(mut self, offered: Option<Arc<Offered>>) -> Self {
        self.offered = offered;
        self
    }

    fn place(&self, id: &str) -> Place<'_> {
        let Some(entries) = &self.entries else { return Place::Here };
        if entries.here.contains(id) {
            return Place::Here;
        }
        match entries.elsewhere.get(id) {
            Some(name) => Place::Elsewhere(name),
            None if entries.whole => Place::Gone,
            None => Place::Here,
        }
    }

    /// The ids that can be used, each once.
    fn usable(&self, ids: &[String]) -> Vec<String> {
        unique_names(ids.iter().filter(|id| matches!(self.place(id), Place::Here)).cloned())
    }

    /// De-duplicated tool names, without vanished and host-derived ones, and with a shell on every machine if there is one at all.
    fn tools(&self, names: &[String]) -> Vec<String> {
        let known = |name: &str| self.tools.as_ref().is_none_or(|tools| tools.contains(name));
        let mut tools: Vec<String> = unique_names(names.iter().cloned()).into_iter().filter(|name| known(name) && !is_host_derived_tool_name(name)).collect();
        if !tools.iter().any(|name| backend_of_tool(name).is_some()) {
            return tools;
        }
        for machine in &self.machines {
            if machine.backends.iter().any(|backend| tools.iter().any(|name| name == backend.as_str())) {
                continue;
            }
            let ranked = machine.os.map_or(&SHELL_BACKENDS[..], shell_backends_by_os);
            if let Some(shell) = ranked.iter().find(|backend| machine.backends.contains(backend) && known(backend.as_str())) {
                tools.push(shell.as_str().to_owned());
            }
        }
        tools
    }

    /// `settings` as a conversation gets them, but the workflows' tools, which depend on the ones it has.
    pub fn narrowed(&self, settings: &ConversationPresetSettings) -> ConversationPresetSettings {
        ConversationPresetSettings {
            enabled_tools: self.tools(&settings.enabled_tools),
            skill_ids: self.usable(&settings.skill_ids),
            mcp_ids: self.usable(&settings.mcp_ids),
            hook_ids: self.usable(&settings.hook_ids),
            agent_ids: self.usable(&settings.agent_ids),
            tool_description_file_id: settings.tool_description_file_id.clone().filter(|id| is_builtin_prompt_profile_id(Some(id.as_str())) || matches!(self.place(id), Place::Here)),
            ..settings.clone()
        }
    }

    /// A conversation's workflow tools once a preset's are applied to it, each as its workflow has it now ([`workflow_tools::applied`]).
    pub fn workflow_tools(&self, current: &[WorkflowTool], preset: &[WorkflowTool]) -> Vec<WorkflowTool> {
        workflow_tools::applied(current, preset, self.offered.as_deref())
    }

    /// What `settings` names that a conversation would not get, kind by kind.
    pub fn gaps(&self, settings: &ConversationPresetSettings) -> Vec<Gap> {
        let mut gaps = Vec::new();
        let profile: Vec<String> = settings.tool_description_file_id.iter().filter(|id| !is_builtin_prompt_profile_id(Some(id.as_str()))).cloned().collect();
        for (kind, ids) in [(GapKind::Role, &settings.agent_ids), (GapKind::Skill, &settings.skill_ids), (GapKind::Mcp, &settings.mcp_ids), (GapKind::Hook, &settings.hook_ids), (GapKind::ToolDescriptions, &profile)] {
            for id in unique_names(ids.iter().cloned()) {
                match self.place(&id) {
                    Place::Here => {}
                    Place::Elsewhere(name) => gaps.push(Gap { kind, name: name.to_owned() }),
                    Place::Gone => gaps.push(Gap { kind, name: name_in_id(&id) }),
                }
            }
        }
        if let Some(offered) = &self.offered {
            let gone = settings.workflow_tools.iter().filter(|tool| tool.on && offered.at(&tool.place).is_none());
            gaps.extend(gone.map(|tool| Gap { kind: GapKind::WorkflowTool, name: tool.name.clone() }));
        }
        gaps
    }
}

/// The names said of what was left out; the rest is a number.
const NAMED: usize = 3;

/// What the preset just applied could not bring, in a line.
pub fn left_out_words(gaps: &[Gap]) -> String {
    let kind = |kind: GapKind| match kind {
        GapKind::Skill => t("技能", "skill"),
        GapKind::Mcp => "MCP",
        GapKind::Hook => t("钩子", "hook"),
        GapKind::Role => t("角色", "role"),
        GapKind::ToolDescriptions => t("工具说明文件", "tool-description file"),
        GapKind::WorkflowTool => t("工作流工具", "workflow tool"),
    };
    let names = gaps.iter().take(NAMED).map(|gap| format!("{} {}", kind(gap.kind), gap.name)).collect::<Vec<_>>().join(t("、", ", "));
    if gaps.len() > NAMED {
        tf("这里没有，已略过：{names} 等 {n} 项", "Not here, left out: {names} and {more} more", &[("names", &names), ("n", &gaps.len()), ("more", &(gaps.len() - NAMED))])
    } else {
        tf("这里没有，已略过：{names}", "Not here, left out: {names}", &[("names", &names)])
    }
}

/// The name in a catalog id (`skill_user_code_review_0123abcd`), which is all that is left of an entry that is gone. An id of another make is its own name.
pub fn name_in_id(id: &str) -> String {
    let named = id.rsplit_once('_').filter(|(_, hash)| hash.len() == 8 && hash.bytes().all(|b| b.is_ascii_hexdigit())).map(|(rest, _)| rest);
    let name = named.and_then(|rest| {
        let rest = ["skill_", "mcp_", "hook_", "agent_", "tooldesc_"].iter().find_map(|kind| rest.strip_prefix(kind))?;
        ["user_", "workspace_"].iter().find_map(|level| rest.strip_prefix(level))
    });
    // (a name with nothing an id can hold)
    name.filter(|name| !name.is_empty() && *name != "resource").unwrap_or(id).to_owned()
}

/// The names of the tools a document has.
pub fn tool_names(doc: &AppDocument) -> HashSet<String> {
    doc.tools.iter().map(|tool| tool.name.clone()).collect()
}

impl App {
    /// What a conversation of `workspace` can use, with these workspaces of its own attached.
    pub fn reach_in(&mut self, workspace: Option<&Workspace>, attached: &[AttachedWorkspace]) -> Reach {
        // (no workspace at all is this machine, as the host resolves it)
        let mut places = conversation_workspaces(workspace, None);
        places.extend(attached.iter().cloned());
        if places.is_empty() {
            places.push(AttachedWorkspace { machine: None, path: String::new() });
        }
        let probes = self.machine_shells();
        let machines = places.iter().map(|place| known_shells(place.machine.as_ref(), probes, host_platform())).collect();
        let reach = Reach::of_tools(tool_names(&self.doc)).with_machines(machines).with_offered(workflow_tools::offered());
        if !self.capabilities_read() {
            return reach;
        }
        let keys: Vec<String> = capability_workspaces(workspace, attached).into_iter().map(|workspace| workspace.key).collect();
        reach.with_catalog(&self.doc.capabilities, Some(&keys))
    }

    /// What the conversation on screen can use.
    pub fn active_reach(&mut self) -> Reach {
        let workspace = self.active_workspace().map(Workspace::shell_clone);
        let attached = self.with_active_conversation(|_, conversation| conversation.map(|c| c.attached_workspaces.clone()).unwrap_or_default());
        self.reach_in(workspace.as_ref(), &attached)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::machine_shells::{MachineOs, ShellBackend};
    use crate::presets::empty_conversation_preset_settings;
    use serde_json::json;

    fn ids(names: &[&str]) -> Vec<String> {
        names.iter().map(|name| (*name).to_owned()).collect()
    }

    fn catalog(entries: &[(&str, &str, Option<&str>)], unread: bool) -> CapabilityCatalog {
        let row = |(id, name, key): &(&str, &str, Option<&str>)| json!({ "id": id, "name": name, "description": "", "location": "", "source": if key.is_some() { "workspace" } else { "user" }, "available": true, "workspaceKey": key });
        let of = |kind: &str| entries.iter().filter(|(id, ..)| id.starts_with(kind)).map(row).collect::<Vec<_>>();
        let unread = if unread { json!([{ "workspaceKey": "ssh:box:/srv", "message": "no answer" }]) } else { json!([]) };
        serde_json::from_value(json!({ "skills": of("skill"), "mcps": of("mcp"), "hooks": of("hook"), "toolDescriptionFiles": of("tooldesc"), "agents": of("agent"), "unreadableLevels": unread })).unwrap()
    }

    fn preset() -> ConversationPresetSettings {
        ConversationPresetSettings {
            skill_ids: ids(&["skill_user_mine_00000001", "skill_user_code_review_00000002", "skill_workspace_theirs_00000003"]),
            mcp_ids: ids(&["mcp_user_github_00000004"]),
            hook_ids: ids(&["hook_user_stop_00000005"]),
            agent_ids: ids(&["agent_user_scout_00000006"]),
            tool_description_file_id: Some("tooldesc_user_terse_00000007".into()),
            ..empty_conversation_preset_settings()
        }
    }

    #[test]
    fn a_conversation_gets_what_it_can_use_and_the_rest_is_named() {
        let catalog = catalog(&[("skill_user_mine_00000001", "Mine", None), ("skill_workspace_theirs_00000003", "Theirs", Some("elsewhere"))], false);
        let reach = Reach::default().with_catalog(&catalog, Some(&ids(&["here"])));
        let preset = preset();
        let narrowed = reach.narrowed(&preset);
        assert_eq!(narrowed.skill_ids, ids(&["skill_user_mine_00000001"]));
        assert!(narrowed.mcp_ids.is_empty() && narrowed.hook_ids.is_empty() && narrowed.agent_ids.is_empty());
        assert_eq!(narrowed.tool_description_file_id, None);
        let said: Vec<_> = reach.gaps(&preset).into_iter().map(|gap| (gap.kind, gap.name)).collect();
        assert_eq!(said, [
            (GapKind::Role, "scout".to_owned()),
            (GapKind::Skill, "code_review".to_owned()),
            (GapKind::Skill, "Theirs".to_owned()),
            (GapKind::Mcp, "github".to_owned()),
            (GapKind::Hook, "stop".to_owned()),
            (GapKind::ToolDescriptions, "terse".to_owned()),
        ]);
        // In the project it is of, the other one is there.
        assert_eq!(Reach::default().with_catalog(&catalog, Some(&ids(&["elsewhere"]))).narrowed(&preset).skill_ids.len(), 2);
        assert_eq!(Reach::default().with_catalog(&catalog, None).gaps(&preset).len(), 5);
    }

    #[test]
    fn a_name_that_could_not_be_looked_up_is_not_a_dead_one() {
        let preset = preset();
        assert_eq!(Reach::default().narrowed(&preset), preset);
        assert!(Reach::default().gaps(&preset).is_empty());
        // One machine did not answer: whatever is not found may be there. What is known to be another project's still is.
        let reach = Reach::default().with_catalog(&catalog(&[("skill_workspace_theirs_00000003", "Theirs", Some("elsewhere"))], true), Some(&[]));
        assert_eq!(reach.narrowed(&preset).mcp_ids, preset.mcp_ids);
        assert_eq!(reach.narrowed(&preset).skill_ids.len(), 2);
        assert_eq!(reach.gaps(&preset).len(), 1);
    }

    #[test]
    fn the_built_in_wording_is_never_missing() {
        let reach = Reach::default().with_catalog(&catalog(&[], false), Some(&[]));
        for id in [None, Some(crate::tool_lock::BUILTIN_PROMPT_PROFILE_ID), Some(crate::tool_lock::RETIRED_GUIDED_PROMPT_PROFILE_ID)] {
            let settings = ConversationPresetSettings { tool_description_file_id: id.map(str::to_owned), ..empty_conversation_preset_settings() };
            assert!(reach.gaps(&settings).is_empty());
            assert_eq!(reach.narrowed(&settings).tool_description_file_id.as_deref(), id);
        }
    }

    #[test]
    fn a_preset_with_a_shell_has_one_on_every_machine() {
        use ShellBackend::*;
        let mac = KnownShells { os: Some(MachineOs::Macos), backends: vec![Bash, Zsh, Sh] };
        let windows = KnownShells { os: Some(MachineOs::Windows), backends: vec![Pwsh, Powershell] };
        let unknown = KnownShells { os: None, backends: vec![Bash] };
        let on = |machines: &[&KnownShells], tools: &[&str]| Reach::default().with_machines(machines.iter().map(|m| (*m).clone()).collect()).tools(&ids(tools));
        assert_eq!(on(&[&mac], &["read", "zsh"]), ids(&["read", "zsh"]));
        // Saved on a Mac, used on Windows: the name stays, for a Mac workspace added later.
        assert_eq!(on(&[&windows], &["read", "zsh"]), ids(&["read", "zsh", "pwsh"]));
        assert_eq!(on(&[&mac, &windows, &windows], &["zsh"]), ids(&["zsh", "pwsh"]));
        assert_eq!(on(&[&mac], &["powershell"]), ids(&["powershell", "zsh"]));
        assert_eq!(on(&[&unknown], &["pwsh"]), ids(&["pwsh", "bash"]));
        // One without a shell is without one anywhere, and a machine with none gets none.
        assert_eq!(on(&[&mac, &windows], &["read"]), ids(&["read"]));
        assert_eq!(on(&[&KnownShells { os: Some(MachineOs::Linux), backends: Vec::new() }], &["zsh"]), ids(&["zsh"]));
    }

    #[test]
    fn a_name_is_read_out_of_an_id() {
        assert_eq!(name_in_id("skill_user_code_review_0123abcd"), "code_review");
        assert_eq!(name_in_id("mcp_workspace_github_0123abcd"), "github");
        assert_eq!(name_in_id("skill_user_resource_0123abcd"), "skill_user_resource_0123abcd");
        assert_eq!(name_in_id("my-own-id"), "my-own-id");
        assert_eq!(name_in_id("gone"), "gone");
    }
}
