//! The tools the user's workflows register: every "MCP 工具" node of a workflow is one, and they are Korat's own, called
//! in this process with no server and no gateway between.
//!
//! The app says what the workflows of its instances register ([`offer`]) and runs the calls ([`Runner`]). A
//! conversation holds the ones picked for it (`ConversationSettings::workflow_tools`), each as its model was told of it
//! ([`WorkflowTool::spec`]): the declaration is made of that and never of what the workflow says today, so a workflow
//! being edited does not move a conversation's context. What the workflow says today only decides where the tool stands
//! ([`Standing`]): its workflow is open, it is closed (a call fails until it is opened), or the tool is gone, because it
//! was deleted or because its call is not the one the model was told any more. A tool that is gone stays declared until
//! the user takes it out, and every call of it fails; taken out, it and its calls leave the model's context
//! (`tool_append::closed_tools`).

use std::path::Path;
use std::sync::{Arc, OnceLock, RwLock};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::model::JsonObject;

pub(crate) mod call;

pub use call::{place_numbered, OUTPUT_DIR, WORKSPACE};

/// Where a tool is registered: the tool node of a workflow (a tab of an instance, by its id, or by the name it is saved
/// under once that tab is gone).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct ToolPlace {
    pub instance: u64,
    pub workflow: u64,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub saved: String,
    pub node: u64,
}

impl ToolPlace {
    /// Whether two are one node: a tab closed and opened again from its saved workflow is another tab of the same one.
    pub fn same(&self, other: &ToolPlace) -> bool {
        self.instance == other.instance && self.node == other.node && (self.workflow == other.workflow || (!self.saved.is_empty() && self.saved == other.saved))
    }
}

pub use korat_parts::tools::{ToolParam, ToolSpec};

/// A tool picked for a conversation.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct WorkflowTool {
    /// What the model calls it, the conversation's own: no other tool of the conversation has it, or ever had it.
    pub name: String,
    pub place: ToolPlace,
    pub spec: ToolSpec,
    /// Its instance and its workflow by name, for the settings to show once those are gone.
    pub instance: String,
    pub workflow: String,
    /// Off: taken out again. It is kept, because the transcript may hold its calls, which every request leaves out.
    pub on: bool,
    /// Whether a request has declared it. Until one has, it follows its workflow.
    pub sent: bool,
}

/// The tool of one node.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct NodeTool {
    pub node: u64,
    pub spec: ToolSpec,
    /// Whether its node is switched on.
    pub on: bool,
}

/// A workflow, with the tools its nodes register.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Workflow {
    pub instance: u64,
    pub instance_name: String,
    pub id: u64,
    /// The name it is saved under, if it is.
    pub saved: String,
    pub name: String,
    /// Whether it is open: a tab of the instance that is open.
    pub open: bool,
    pub tools: Vec<NodeTool>,
}

/// What the workflows of every instance register.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Offered {
    /// The tabs of every instance, the open ones and the ones closed.
    pub workflows: Vec<Workflow>,
    /// The saved workflows, by name: where a tool is still when no tab of its workflow is left.
    pub library: Vec<(String, Vec<NodeTool>)>,
}

/// Where a tool of a conversation stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Standing {
    /// Its workflow is open: a call runs it.
    Open,
    /// Its workflow is not open, or its node is switched off: a call fails, until it is.
    Closed,
    /// Deleted, or not the tool the model was told of any more: a call fails.
    Gone,
}

impl Offered {
    /// The workflow a place is in, among the tabs: that tab, else the one that has its saved workflow open (or had).
    pub fn tab(&self, place: &ToolPlace) -> Option<&Workflow> {
        let here = || self.workflows.iter().filter(|w| w.instance == place.instance);
        let same = |w: &&Workflow| !place.saved.is_empty() && w.saved == place.saved;
        here().find(|w| w.id == place.workflow).or_else(|| here().find(|w| w.open && same(w))).or_else(|| here().find(same))
    }

    /// The tool at a place as it is now, and its tab if it has one.
    pub fn at(&self, place: &ToolPlace) -> Option<(&NodeTool, Option<&Workflow>)> {
        if let Some(w) = self.tab(place) {
            return w.tools.iter().find(|t| t.node == place.node).map(|t| (t, Some(w)));
        }
        let known = self.workflows.iter().any(|w| w.instance == place.instance);
        let (_, tools) = self.library.iter().find(|(name, _)| known && !place.saved.is_empty() && *name == place.saved)?;
        tools.iter().find(|t| t.node == place.node).map(|t| (t, None))
    }

    /// Where `tool` stands. One no request has declared yet is whatever its workflow has there.
    pub fn standing(&self, tool: &WorkflowTool) -> Standing {
        match self.at(&tool.place) {
            Some((now, tab)) if !tool.sent || tool.spec.same_call(&now.spec) => {
                if now.on && tab.is_some_and(|w| w.open) { Standing::Open } else { Standing::Closed }
            }
            _ => Standing::Gone,
        }
    }

    /// The one of a conversation's tools that is the tool at `node` of `workflow` as it is now, on or taken out.
    pub fn held<'a>(&self, tools: &'a [WorkflowTool], workflow: &Workflow, node: u64) -> Option<&'a WorkflowTool> {
        let now = &workflow.tools.iter().find(|t| t.node == node)?.spec;
        let there = |t: &&WorkflowTool| t.place.node == node && self.tab(&t.place).is_some_and(|w| (w.instance, w.id) == (workflow.instance, workflow.id));
        let mine = || tools.iter().filter(there);
        mine().find(|t| t.on && (!t.sent || t.spec.same_call(now))).or_else(|| mine().find(|t| !t.on && t.spec.still(now)))
    }

    /// The tools with the one at `node` of `workflow` put in: the one taken out before if it is still that tool (its
    /// calls come back with it), else as a new one under a name of its own.
    pub fn pick(&self, tools: &[WorkflowTool], workflow: &Workflow, node: u64) -> Vec<WorkflowTool> {
        let mut tools = tools.to_vec();
        if let Some(name) = self.held(&tools, workflow, node).map(|t| t.name.clone()) {
            for t in tools.iter_mut().filter(|t| t.name == name) {
                t.on = true;
            }
        } else if let Some(NodeTool { spec, .. }) = workflow.tools.iter().find(|t| t.node == node) {
            let place = ToolPlace { instance: workflow.instance, workflow: workflow.id, saved: workflow.saved.clone(), node };
            let name = free_name(&spec.id, &tools);
            tools.push(WorkflowTool { name, place, spec: spec.clone(), instance: workflow.instance_name.clone(), workflow: workflow.name.clone(), on: true, sent: false });
        }
        tools
    }
}

/// The tools without `name`: forgotten when no request ever declared it, else kept as taken out.
pub fn taken_out(tools: &[WorkflowTool], name: &str) -> Vec<WorkflowTool> {
    let mut tools = tools.to_vec();
    tools.retain(|t| t.name != name || t.sent);
    for t in tools.iter_mut().filter(|t| t.name == name) {
        t.on = false;
    }
    tools
}

/// Brings where each tool is found up to date: the number of its tab, which is another one once the workflow is opened
/// again, and the name it is saved under, by which it is found then. One no request has declared yet takes its new tool ID
/// too. Answers whether anything moved.
pub fn follow(tools: &mut [WorkflowTool], offered: &Offered) -> bool {
    let mut moved = false;
    for i in 0..tools.len() {
        let Some((now, tab)) = offered.at(&tools[i].place) else { continue };
        let mut t = tools[i].clone();
        if let Some(w) = tab {
            (t.place.workflow, t.place.saved) = (w.id, w.saved.clone());
            (t.instance, t.workflow) = (w.instance_name.clone(), w.name.clone());
        }
        if !t.sent && t.spec.id != now.spec.id {
            let others: Vec<WorkflowTool> = tools.iter().enumerate().filter(|(k, _)| *k != i).map(|(_, o)| o.clone()).collect();
            (t.name, t.spec) = (free_name(&now.spec.id, &others), now.spec.clone());
        }
        if t != tools[i] {
            tools[i] = t;
            moved = true;
        }
    }
    moved
}

/// The tools as a request made now has them (`offered`: `None` while the app has not said yet). One not declared yet is
/// taken as its workflow has it now, and left out when it is gone; one that was declared stays as it was declared, and
/// only where it is found is brought up to date.
pub fn settled(tools: &[WorkflowTool], offered: Option<&Offered>) -> Vec<WorkflowTool> {
    let Some(offered) = offered else { return tools.to_vec() };
    let mut out: Vec<WorkflowTool> = tools.iter().filter(|t| t.sent).cloned().collect();
    for t in tools.iter().filter(|t| !t.sent && t.on) {
        let Some((NodeTool { spec, .. }, _)) = offered.at(&t.place) else { continue };
        let name = if t.spec.id == spec.id && usable(&t.name) && !out.iter().any(|o| o.name == t.name) { t.name.clone() } else { free_name(&spec.id, &out) };
        out.push(WorkflowTool { name, spec: spec.clone(), ..t.clone() });
    }
    follow(&mut out, offered);
    out
}

/// [`settled`], and every tool that is on declared from now on. While the app has not said what the workflows have, one
/// never declared waits for a later request: what is known of it may be long out of date.
pub fn declared(tools: &[WorkflowTool], offered: Option<&Offered>) -> Vec<WorkflowTool> {
    let mut tools = settled(tools, offered);
    if offered.is_some() {
        for t in tools.iter_mut().filter(|t| t.on) {
            t.sent = true;
        }
    }
    tools
}

/// The tools that are on, one a node: of a version the model was told of and the one that replaced it, the latter.
fn picks(tools: &[WorkflowTool]) -> Vec<&WorkflowTool> {
    let mut out: Vec<&WorkflowTool> = Vec::new();
    for t in tools.iter().filter(|t| t.on) {
        match out.iter_mut().find(|o| o.place.same(&t.place)) {
            Some(older) => *older = t,
            None => out.push(t),
        }
    }
    out
}

/// The tools of a conversation that starts with another's, or a preset's, and none of its history: those that are on,
/// not declared yet, so each is taken as its workflow has it then (the version the model was told of and the one that
/// replaced it are one).
pub fn fresh(tools: &[WorkflowTool]) -> Vec<WorkflowTool> {
    let mut out: Vec<WorkflowTool> = Vec::new();
    for t in picks(tools) {
        let name = free_name(&t.spec.id, &out);
        out.push(WorkflowTool { name, sent: false, ..t.clone() });
    }
    out
}

/// [`fresh`], for a preset that opens with the conversation's messages: they hold calls by these names, so every tool
/// keeps its own, and one taken out is kept as that, its calls being left out there too.
pub fn fresh_with_history(tools: &[WorkflowTool]) -> Vec<WorkflowTool> {
    let on: Vec<String> = picks(tools).into_iter().map(|t| t.name.clone()).collect();
    let mut out = tools.to_vec();
    for t in out.iter_mut() {
        t.on = on.contains(&t.name);
        t.sent = !t.on;
    }
    out
}

/// A conversation's tools once a preset's are applied to it: the preset's are on and no other, each as its workflow has it
/// now. One the conversation has stays under its name, one taken out comes back with its calls if it is still that tool,
/// and one whose workflow changed since the model was told of it gives way to a new one. A tool of the preset that was
/// deleted stays where the conversation has it, and is not put into one that has not.
pub fn applied(tools: &[WorkflowTool], preset: &[WorkflowTool], offered: Option<&Offered>) -> Vec<WorkflowTool> {
    let mut out: Vec<WorkflowTool> = tools.iter().map(|t| WorkflowTool { on: false, ..t.clone() }).collect();
    let mut missing = Vec::new();
    for p in picks(preset) {
        let now = offered.and_then(|o| o.at(&p.place)).map(|(t, _)| &t.spec);
        let has = |on: bool, fits: &dyn Fn(&WorkflowTool) -> bool| tools.iter().rposition(|t| t.on == on && t.place.same(&p.place) && fits(t));
        let on = has(true, &|t| !t.sent || now.is_none_or(|now| t.spec.same_call(now)));
        let deleted = offered.is_some() && now.is_none();
        match on.or_else(|| has(false, &|t| !deleted && t.sent && t.spec.still(now.unwrap_or(&p.spec)))) {
            Some(i) => out[i].on = true,
            None if deleted => {}
            None => missing.push(WorkflowTool { sent: false, spec: now.unwrap_or(&p.spec).clone(), ..p.clone() }),
        }
    }
    out.retain(|t| t.sent || t.on);
    for p in missing {
        let name = free_name(&p.spec.id, &out);
        out.push(WorkflowTool { name, ..p });
    }
    out
}

/// A conversation's tools put back to `before`, how it had them a while ago: the very ones that were on, and no other.
pub fn put_back(tools: &[WorkflowTool], before: &[WorkflowTool]) -> Vec<WorkflowTool> {
    let same = |a: &WorkflowTool, b: &WorkflowTool| a.name == b.name && a.place.same(&b.place);
    let mut out = tools.to_vec();
    for t in out.iter_mut() {
        t.on = before.iter().any(|b| b.on && same(b, t));
    }
    out.retain(|t| t.sent || t.on);
    for b in before.iter().filter(|b| b.on) {
        if !out.iter().any(|t| same(t, b)) {
            let name = if out.iter().any(|t| t.name == b.name) { free_name(&b.spec.id, &out) } else { b.name.clone() };
            out.push(WorkflowTool { name, ..b.clone() });
        }
    }
    out
}

/// Whether two lists have the same tools on.
pub fn same_picks(a: &[WorkflowTool], b: &[WorkflowTool]) -> bool {
    let has = |list: &[WorkflowTool], t: &WorkflowTool| list.iter().any(|o| o.on && o.place.same(&t.place));
    a.iter().filter(|t| t.on).all(|t| has(b, t)) && b.iter().filter(|t| t.on).all(|t| has(a, t))
}

/// The names the model calls the tools that are on by.
pub fn names_on(tools: &[WorkflowTool]) -> impl Iterator<Item = &str> {
    tools.iter().filter(|t| t.on).map(|t| t.name.as_str())
}

/// Those of them that a request has declared.
pub fn names_declared(tools: &[WorkflowTool]) -> impl Iterator<Item = &str> {
    tools.iter().filter(|t| t.on && t.sent).map(|t| t.name.as_str())
}

/// The longest name every protocol takes.
const NAME_CHARS: usize = 64;

/// Whether no tool of the Agent's own has this name, or could.
fn usable(name: &str) -> bool {
    !name.is_empty() && name.len() <= NAME_CHARS && !name.starts_with("mcp__") && !crate::catalog::is_own_tool_name(name)
}

/// `id` as the name of one more tool: as it is, else with the first number that makes it one no other has.
fn free_name(id: &str, tools: &[WorkflowTool]) -> String {
    let id = if id.is_empty() { "tool" } else { id.strip_prefix("mcp__").unwrap_or(id) };
    let free = |name: &String| usable(name) && !tools.iter().any(|t| t.name == *name);
    let numbered = |k: usize| {
        let end = format!("_{k}");
        format!("{}{end}", id.chars().take(NAME_CHARS - end.len()).collect::<String>())
    };
    std::iter::once(id.to_owned()).chain((2..).map(numbered)).find(free).unwrap_or_default()
}

// ---------------------------------------------------------------- the app

/// What a tool made: what the model reads of it (texts, and where each file is), and the pictures, which it sees.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Made {
    pub text: String,
    pub pictures: Vec<Vec<u8>>,
}

pub use korat_parts::tools::Given;

/// The files of a call's workspace, whichever machine that is on.
pub trait Files: Sync {
    /// The file a path names, a relative one in the workspace; or one of the conversation's pictures (`[Image #3]`).
    fn open(&self, path: &str) -> Result<Given, String>;
    /// Puts a file of `ext` into the folder a call names (relative: in the workspace), or into the workspace's
    /// `.korat/output`, as `<n>.<ext>`; where it is then.
    fn save(&self, folder: Option<&str>, file: &Path, ext: &str) -> Result<String, String>;
}

pub struct Call<'a> {
    pub tool: &'a WorkflowTool,
    pub input: &'a JsonObject,
    /// The conversation's tool-description file, whose words the answer is in ([`profile_texts`]).
    pub profile: &'a str,
    pub files: &'a dyn Files,
    pub cancelled: &'a (dyn Fn() -> bool + Sync),
}

/// The app, which has the workflows.
pub trait Runner: Send + Sync {
    /// A tool's description and the schema of its arguments, in the words of the tool-description file `profile`.
    fn declare(&self, spec: &ToolSpec, profile: &str) -> (String, Value);
    /// Whether a call of it can run now; what keeps it from running is the error, which the model reads.
    fn ready(&self, tool: &WorkflowTool, profile: &str) -> Result<(), String>;
    /// Runs a call to its end, with the same errors.
    fn call(&self, call: Call<'_>) -> Result<Made, String>;
}

static RUNNER: OnceLock<Box<dyn Runner>> = OnceLock::new();
static OFFERED: RwLock<Option<Arc<Offered>>> = RwLock::new(None);

/// The app that runs the tools, once, as it starts.
pub fn set_runner(runner: Box<dyn Runner>) {
    let _ = RUNNER.set(runner);
}

pub(crate) fn runner() -> Option<&'static dyn Runner> {
    RUNNER.get().map(|r| &**r)
}

/// What the workflows register now.
pub fn offer(offered: Offered) {
    *OFFERED.write().unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(Arc::new(offered));
}

/// What they registered last (`None`: the app has not said yet).
pub fn offered() -> Option<Arc<Offered>> {
    OFFERED.read().unwrap_or_else(|poisoned| poisoned.into_inner()).clone()
}

/// What the tool-description file `id` has under the app's keys, those starting with `prefix` (`korat.`): the host's
/// registry has none of them, the app has its own text for each. The built-in's, an unknown id's or an unreadable
/// file's: none.
pub fn profile_texts(id: &str, prefix: &str) -> std::collections::HashMap<String, String> {
    crate::capabilities::app_prompt_texts(id, prefix)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn param(name: &str, kind: &str) -> ToolParam {
        ToolParam { name: name.into(), kind: kind.into(), schema: json!({ "type": "string" }), ..Default::default() }
    }

    fn spec(id: &str, params: &[&str]) -> ToolSpec {
        ToolSpec { id: id.into(), about: String::new(), params: params.iter().map(|p| param(p, "text")).collect() }
    }

    fn workflow(id: u64, open: bool, tools: &[(u64, ToolSpec)]) -> Workflow {
        Workflow { instance: 1, instance_name: "Main".into(), id, name: format!("w{id}"), open, tools: nodes(tools), ..Default::default() }
    }

    fn nodes(tools: &[(u64, ToolSpec)]) -> Vec<NodeTool> {
        tools.iter().map(|(node, spec)| NodeTool { node: *node, spec: spec.clone(), on: true }).collect()
    }

    fn offering(workflows: Vec<Workflow>) -> Offered {
        Offered { workflows, library: Vec::new() }
    }

    fn sent(tools: Vec<WorkflowTool>, offered: &Offered) -> Vec<WorkflowTool> {
        declared(&tools, Some(offered))
    }

    #[test]
    fn a_tool_follows_its_workflow_until_a_request_declares_it() {
        let before = offering(vec![workflow(7, true, &[(3, spec("draw", &["prompt"]))])]);
        let picked = before.pick(&[], &before.workflows[0], 3);
        assert_eq!((picked[0].name.as_str(), picked[0].on, picked[0].sent), ("draw", true, false));

        // Edited before the first message: the model is told the tool as it is by then.
        let after = offering(vec![workflow(7, true, &[(3, spec("paint", &["prompt", "size"]))])]);
        assert_eq!(after.standing(&picked[0]), Standing::Open);
        let told = sent(picked, &after);
        assert_eq!((told[0].name.as_str(), told[0].spec.params.len(), told[0].sent), ("paint", 2, true));

        // Edited after it: the conversation keeps what it told, and the tool is gone for it.
        assert_eq!(before.standing(&told[0]), Standing::Gone);
        assert_eq!(sent(told.clone(), &before), told);
        // Put back as it was, it is the tool again.
        assert_eq!(after.standing(&told[0]), Standing::Open);
    }

    #[test]
    fn only_the_call_itself_counts_as_changed() {
        let told = ToolSpec { about: "Draws".into(), ..spec("draw", &["prompt"]) };
        let mut now = told.clone();
        now.about = "Draws a cat".into();
        now.params[0].schema = json!({ "type": "string", "default": "a cat" });
        now.params[0].required = true;
        assert!(told.same_call(&now));
        assert!(!told.same_call(&spec("paint", &["prompt"])));
        assert!(!told.same_call(&spec("draw", &["prompt", "size"])));
        assert!(!told.same_call(&spec("draw", &["text"])));
        now.params[0].kind = "image".into();
        assert!(!told.same_call(&now));
    }

    #[test]
    fn a_new_version_never_takes_the_name_of_the_old_one() {
        let old = offering(vec![workflow(7, true, &[(3, spec("draw", &["prompt"]))])]);
        let tools = sent(old.pick(&[], &old.workflows[0], 3), &old);
        let new = offering(vec![workflow(7, true, &[(3, spec("draw", &["prompt", "size"]))])]);
        assert!(!new.held(&tools, &new.workflows[0], 3).is_some_and(|t| t.on), "the new version is not picked with the old one");

        let both = new.pick(&tools, &new.workflows[0], 3);
        assert_eq!(names_on(&both).collect::<Vec<_>>(), ["draw", "draw_2"]);
        let left = taken_out(&both, "draw");
        assert_eq!(names_on(&left).collect::<Vec<_>>(), ["draw_2"]);
        assert!(left.iter().any(|t| t.name == "draw" && !t.on), "its calls are in the transcript");

        // One never declared leaves nothing.
        assert!(taken_out(&new.pick(&[], &new.workflows[0], 3), "draw").is_empty());
    }

    #[test]
    fn taken_out_and_put_in_again_it_is_the_same_tool() {
        let offered = offering(vec![workflow(7, true, &[(3, spec("draw", &["prompt"]))])]);
        let tools = sent(offered.pick(&[], &offered.workflows[0], 3), &offered);
        let out = taken_out(&tools, "draw");
        assert!(!offered.held(&out, &offered.workflows[0], 3).is_some_and(|t| t.on));
        assert_eq!(offered.pick(&out, &offered.workflows[0], 3), tools);
    }

    #[test]
    fn a_closed_workflow_keeps_its_tools_and_a_deleted_one_does_not() {
        let open = offering(vec![workflow(7, true, &[(3, spec("draw", &["prompt"]))])]);
        let tools = sent(open.pick(&[], &open.workflows[0], 3), &open);
        let closed = offering(vec![workflow(7, false, &[(3, spec("draw", &["prompt"]))])]);
        assert_eq!(closed.standing(&tools[0]), Standing::Closed);
        let mut off = open.clone();
        off.workflows[0].tools[0].on = false;
        assert_eq!(off.standing(&tools[0]), Standing::Closed, "its node is switched off, not gone");
        assert_eq!(offering(vec![workflow(7, true, &[])]).standing(&tools[0]), Standing::Gone);
        assert_eq!(offering(vec![]).standing(&tools[0]), Standing::Gone);
    }

    #[test]
    fn a_saved_workflow_is_found_by_its_name_once_its_tab_is_gone() {
        let saved = |id, open, tools: &[(u64, ToolSpec)]| Workflow { saved: "cats".into(), ..workflow(id, open, tools) };
        let draw = [(3, spec("draw", &["prompt"]))];
        let first = offering(vec![saved(7, true, &draw)]);
        let tools = sent(first.pick(&[], &first.workflows[0], 3), &first);

        let again = offering(vec![saved(9, true, &draw)]);
        assert_eq!(again.standing(&tools[0]), Standing::Open);
        assert!(again.held(&tools, &again.workflows[0], 3).is_some_and(|t| t.on));
        assert_eq!(settled(&tools, Some(&again))[0].place.workflow, 9);

        let library = Offered { workflows: vec![workflow(8, true, &[])], library: vec![("cats".into(), nodes(&draw))] };
        assert_eq!(library.standing(&tools[0]), Standing::Closed);
        // The tab it is in has the last word, whatever the library still has.
        let deleted = Offered { workflows: vec![saved(7, true, &[])], library: vec![("cats".into(), nodes(&draw))] };
        assert_eq!(deleted.standing(&tools[0]), Standing::Gone);
    }

    #[test]
    fn a_conversation_without_history_takes_the_tools_as_they_are() {
        let old = offering(vec![workflow(7, true, &[(3, spec("draw", &["prompt"])), (4, spec("draw", &[])), (5, spec("sing", &[]))])]);
        let mut tools = Vec::new();
        for node in [3, 4, 5] {
            tools = old.pick(&tools, &old.workflows[0], node);
        }
        let tools = taken_out(&sent(tools, &old), "draw");
        assert_eq!(names_on(&tools).collect::<Vec<_>>(), ["draw_2", "sing"]);

        // One was deleted, one changed: a continuation has the other as it is now, and nothing of what was taken out.
        let now = offering(vec![workflow(7, true, &[(4, spec("draw", &["size"]))])]);
        let next = sent(fresh(&tools), &now);
        assert_eq!(next.len(), 1);
        assert_eq!((next[0].name.as_str(), next[0].spec.params.len()), ("draw", 1));
    }

    #[test]
    fn the_old_version_and_the_new_one_go_on_as_one() {
        let old = offering(vec![workflow(7, true, &[(3, spec("draw", &["prompt"]))])]);
        let new = offering(vec![workflow(7, true, &[(3, spec("draw", &["prompt", "size"]))])]);
        let tools = sent(new.pick(&sent(old.pick(&[], &old.workflows[0], 3), &old), &new.workflows[0], 3), &new);
        assert_eq!(names_on(&tools).collect::<Vec<_>>(), ["draw", "draw_2"]);
        let next = sent(fresh(&tools), &new);
        assert_eq!(next.iter().map(|t| (t.name.as_str(), t.spec.params.len())).collect::<Vec<_>>(), [("draw", 2)]);
        assert!(same_picks(&tools, &next));
    }

    #[test]
    fn a_preset_moves_only_what_is_on() {
        let offered = offering(vec![workflow(7, true, &[(3, spec("draw", &[])), (4, spec("sing", &[]))])]);
        let tools = sent(offered.pick(&[], &offered.workflows[0], 3), &offered);
        let preset = offered.pick(&[], &offered.workflows[0], 4);
        let after = applied(&tools, &preset, Some(&offered));
        assert_eq!(names_on(&after).collect::<Vec<_>>(), ["sing"]);
        assert!(same_picks(&after, &preset));
        assert!(after.iter().any(|t| t.name == "draw" && !t.on));
        for offered in [Some(&offered), None] {
            assert_eq!(applied(&tools, &fresh(&tools), offered), tools);
            assert_eq!(applied(&after, &tools, offered), tools_then(&after, "draw"));
        }
    }

    /// A preset holds a tool as it was when the preset was saved; what a conversation gets of it is the tool of today.
    #[test]
    fn a_preset_brings_the_tool_its_workflow_has_now() {
        let old = offering(vec![workflow(7, true, &[(3, spec("draw", &["prompt"]))])]);
        let new = offering(vec![workflow(7, true, &[(3, spec("draw", &["prompt", "size"]))])]);
        let preset = old.pick(&[], &old.workflows[0], 3);
        let told = sent(preset.clone(), &old);
        let on = |tools: &[WorkflowTool]| tools.iter().filter(|t| t.on).map(|t| (t.name.clone(), t.spec.params.len())).collect::<Vec<_>>();

        // The version the model was told of cannot be called any more: the new one takes its place, under a name of its own.
        let after = applied(&told, &preset, Some(&new));
        assert_eq!(on(&after), [("draw_2".to_owned(), 2)]);
        assert_eq!(new.standing(&after[1]), Standing::Open);
        // Neither does a preset bring back the old one after the user took it out.
        assert_eq!(on(&applied(&taken_out(&told, "draw"), &preset, Some(&new))), [("draw_2".to_owned(), 2)]);
        // One taken out that is the tool of today comes back itself, though the preset still has the old version.
        let today = sent(new.pick(&[], &new.workflows[0], 3), &new);
        assert_eq!(applied(&taken_out(&today, "draw"), &preset, Some(&new)), today);
        // Applied again, nothing moves.
        assert_eq!(applied(&after, &preset, Some(&new)), after);

        // Deleted since: it stays where the model knows it, and is not put where it does not.
        let gone = offering(vec![workflow(7, true, &[])]);
        assert_eq!(applied(&told, &preset, Some(&gone)), told);
        assert!(applied(&[], &preset, Some(&gone)).is_empty());
        assert_eq!(on(&applied(&taken_out(&told, "draw"), &preset, Some(&gone))), []);
    }

    /// Undoing a change is not applying a preset: both versions of a tool come back if both were on.
    #[test]
    fn put_back_is_exactly_what_was_there() {
        let old = offering(vec![workflow(7, true, &[(3, spec("draw", &["prompt"])), (4, spec("sing", &[]))])]);
        let new = offering(vec![workflow(7, true, &[(3, spec("draw", &["prompt", "size"])), (4, spec("sing", &[]))])]);
        let both = sent(new.pick(&sent(old.pick(&[], &old.workflows[0], 3), &old), &new.workflows[0], 3), &new);
        assert_eq!(names_on(&both).collect::<Vec<_>>(), ["draw", "draw_2"]);
        for name in ["draw", "draw_2"] {
            let changed = new.pick(&taken_out(&both, name), &new.workflows[0], 4);
            assert_eq!(names_on(&changed).count(), 2);
            assert_eq!(put_back(&changed, &both), both);
        }
        // One never declared, forgotten when it was taken out.
        let more = new.pick(&both, &new.workflows[0], 4);
        assert_eq!(put_back(&taken_out(&more, "sing"), &more), more);
    }

    /// A workflow saved after its tool was picked, closed, and opened again from the library, is a tab of another number.
    #[test]
    fn a_tool_is_found_again_under_the_name_its_workflow_was_saved_by() {
        let draw = [(3, spec("draw", &["prompt"]))];
        let unsaved = offering(vec![workflow(7, true, &draw)]);
        let saved = |id| offering(vec![Workflow { saved: "cats".into(), ..workflow(id, true, &draw) }]);
        let mut preset = unsaved.pick(&[], &unsaved.workflows[0], 3);
        assert_eq!(saved(9).standing(&preset[0]), Standing::Gone, "nothing says it is the same workflow");
        assert!(follow(&mut preset, &saved(7)));
        assert!(!follow(&mut preset, &saved(7)), "nothing moved since");
        assert_eq!(saved(9).standing(&preset[0]), Standing::Open);
        // A new tool ID reaches a tool no model was told of, and no other.
        let renamed = offering(vec![Workflow { saved: "cats".into(), ..workflow(7, true, &[(3, spec("paint", &["prompt"]))]) }]);
        let mut told = sent(preset.clone(), &saved(7));
        assert!(follow(&mut preset, &renamed) && !follow(&mut told, &renamed));
        assert_eq!((preset[0].name.as_str(), told[0].name.as_str()), ("paint", "draw"));
    }

    /// Before the app has said what the workflows have, a tool that was only picked is not told to a model.
    #[test]
    fn nothing_is_declared_before_the_workflows_are_read() {
        let old = offering(vec![workflow(7, true, &[(3, spec("draw", &["prompt"])), (4, spec("sing", &[]))])]);
        let tools = old.pick(&sent(old.pick(&[], &old.workflows[0], 3), &old), &old.workflows[0], 4);
        let early = declared(&tools, None);
        assert_eq!(early, tools);
        assert_eq!(names_declared(&early).collect::<Vec<_>>(), ["draw"]);
        assert_eq!(names_declared(&declared(&early, Some(&old))).collect::<Vec<_>>(), ["draw", "sing"]);
    }

    /// The messages a preset opens with call its tools by the names they had in the conversation they are from.
    #[test]
    fn a_preset_with_messages_keeps_the_names_they_call() {
        let offered = offering(vec![workflow(7, true, &[(3, spec("draw", &["prompt"])), (4, spec("draw", &[]))])]);
        let tools = offered.pick(&offered.pick(&[], &offered.workflows[0], 3), &offered.workflows[0], 4);
        let tools = taken_out(&sent(tools, &offered), "draw");
        assert_eq!(fresh(&tools)[0].name, "draw", "without messages the name is free");
        let kept = fresh_with_history(&tools);
        assert_eq!(kept.iter().map(|t| (t.name.as_str(), t.on, t.sent)).collect::<Vec<_>>(), [("draw", false, true), ("draw_2", true, false)]);
        assert_eq!(names_on(&sent(kept, &offered)).collect::<Vec<_>>(), ["draw_2"]);
    }

    /// `tools` with only `name` on, those never declared gone.
    fn tools_then(tools: &[WorkflowTool], name: &str) -> Vec<WorkflowTool> {
        tools.iter().filter(|t| t.sent).map(|t| WorkflowTool { on: t.name == name, ..t.clone() }).collect()
    }

    #[test]
    fn a_name_is_never_one_of_the_agents_own() {
        assert_eq!(free_name("read", &[]), "read_2");
        assert_eq!(free_name("mcp__x__draw", &[]), "x__draw");
        let long = "a".repeat(64);
        let taken = [WorkflowTool { name: long.clone(), ..Default::default() }];
        assert_eq!(free_name(&long, &taken), format!("{}_2", "a".repeat(62)));
    }
}
