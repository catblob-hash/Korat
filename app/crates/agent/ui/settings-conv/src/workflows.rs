//! The tools the user's workflows register (`agent_client::workflow_tools`), by instance and workflow. A green dot says
//! a workflow is open: its tools run now; those of the others can be picked all the same. A tool a conversation has that
//! is not there any more, or not the one its model was told of, stays in its place, grey, until it is taken out.

use std::collections::HashMap;
use std::sync::Arc;

use agent_client::prelude::*;
use agent_client::workflow_tools::{self, Offered, Standing, WorkflowTool};

use crate::lock::{lock_tone, tool_tone, LockTone, LockedSettingKind, ToolLockState};
use crate::widgets::*;

/// What a row stands for.
#[derive(Clone, Debug, PartialEq)]
pub enum Of {
    /// The tool of a node of a workflow (its place in [`Offered::workflows`]), as it is now.
    Node { workflow: usize, node: u64 },
    /// One the conversation still has, by the name its model calls it; it is gone.
    Gone { name: String },
}

/// A tool, as the page lists it.
#[derive(Clone, Debug, PartialEq)]
pub struct Entry {
    pub of: Of,
    /// What the model calls it, or would.
    pub name: String,
    pub about: String,
    /// Picked for the conversation.
    pub picked: bool,
    /// Its node is switched off.
    pub off: bool,
}

/// A workflow, with its tools.
#[derive(Clone, Debug, PartialEq)]
pub struct Group {
    pub instance: String,
    pub name: String,
    pub open: bool,
    pub entries: Vec<Entry>,
}

/// The page's groups: every workflow that has a tool, by instance; the tools that are gone at the end of theirs, one
/// that has no workflow left in a group of its own.
pub fn groups(offered: &Offered, tools: &[WorkflowTool]) -> Vec<Group> {
    // (with the instance and the workflow each is of, by number)
    let mut out: Vec<(u64, u64, Group)> = Vec::new();
    for (i, w) in offered.workflows.iter().enumerate() {
        let entries = w
            .tools
            .iter()
            .map(|t| {
                let held = offered.held(tools, w, t.node);
                Entry { of: Of::Node { workflow: i, node: t.node }, name: held.filter(|h| h.on).map_or_else(|| t.spec.id.clone(), |h| h.name.clone()), about: t.spec.about.clone(), picked: held.is_some_and(|h| h.on), off: !t.on }
            })
            .collect();
        out.push((w.instance, w.id, Group { instance: w.instance_name.clone(), name: w.name.clone(), open: w.open, entries }));
    }
    for t in tools.iter().filter(|t| t.on && offered.standing(t) == Standing::Gone) {
        let entry = Entry { of: Of::Gone { name: t.name.clone() }, name: t.name.clone(), about: t.spec.about.clone(), picked: true, off: false };
        let there = offered.tab(&t.place).map_or((t.place.instance, t.place.workflow), |w| (w.instance, w.id));
        if let Some((_, _, group)) = out.iter_mut().find(|(i, w, _)| (*i, *w) == there) {
            group.entries.push(entry);
            continue;
        }
        let group = Group { instance: t.instance.clone(), name: t.workflow.clone(), open: false, entries: vec![entry] };
        let at = out.iter().rposition(|(i, _, _)| *i == there.0).map_or(out.len(), |last| last + 1);
        out.insert(at, (there.0, there.1, group));
    }
    out.retain(|(_, _, g)| !g.entries.is_empty());
    out.into_iter().map(|(_, _, g)| g).collect()
}

/// The key of the page's search, for the pane's own to fill in.
pub fn query_key(scope: &str) -> (&'static str, String) {
    ("workflow-tool-query", scope.to_owned())
}

pub fn row_key(scope: &str, group: &Group, entry: &Entry) -> u64 {
    match &entry.of {
        Of::Node { workflow, node } => hash_key(("workflow-tool", scope, workflow, node)),
        Of::Gone { name } => hash_key(("workflow-tool-gone", scope, &group.name, name)),
    }
}

pub struct WorkflowsPage {
    pub scope: String,
    pub tools: Vec<WorkflowTool>,
    pub lock: Rc<ToolLockState>,
    /// Changes the list as it is by then.
    pub on_change: Rc<dyn Fn(&mut App, Rc<dyn Fn(&[WorkflowTool]) -> Vec<WorkflowTool>>)>,
}

/// Which groups are folded: decided when a group is first seen, and by the user from then on, so taking the last tool
/// out never folds the group it is in.
type Folded = HashMap<String, bool>;

impl WorkflowsPage {
    pub fn view(self) -> E {
        let t_ = theme();
        // (nothing is said before the app has: there may well be some)
        let Some(offered) = workflow_tools::offered() else { return div() };
        let groups = groups(&offered, &self.tools);
        if groups.is_empty() {
            return small(t("还没有带 MCP 工具节点的工作流。", "No workflow has an MCP tool node yet.")).px(4.0).py(8.0);
        }
        let scope = self.scope.clone();
        let query = use_state(query_key(&scope), String::new);
        let folded = use_state(("workflow-tools-folded", scope.as_str()), Folded::default);
        let needle = query.with(|q| q.trim().to_lowercase());
        let mut out = col().min_w(0.0).child(row().pb(8.0).min_w(0.0).child(search_box(("workflow-tool-search", scope.clone()), &query, t("搜索工具", "Search tools"))));
        let mut instance: Option<&str> = None;
        let mut drawn = 0;
        for group in &groups {
            let found = |e: &&Entry| needle.is_empty() || [&e.name, &e.about, &group.name, &group.instance].iter().any(|hay| hay.to_lowercase().contains(&needle));
            let shown: Vec<&Entry> = group.entries.iter().filter(found).collect();
            if shown.is_empty() {
                continue;
            }
            if instance != Some(group.instance.as_str()) {
                instance = Some(&group.instance);
                out = out.child(section_heading(&group.instance).when(drawn > 0, |e| e.border_top_faded(t_.divider)));
            }
            drawn += 1;
            let on = group.entries.iter().filter(|e| e.picked).count();
            let id = format!("{}/{}", group.instance, group.name);
            let fold = *folded.borrow_mut().entry(id.clone()).or_insert(!group.open && on == 0);
            let expanded = !needle.is_empty() || !fold;
            out = out.child(self.heading(group, &id, on, expanded, &folded));
            if expanded {
                let rows: Vec<E> = shown.into_iter().map(|entry| self.row(&offered, group, entry)).collect();
                out = out.child(col().key(("workflow-tools-region", scope.as_str(), id.as_str())).min_w(0.0).pb(4.0).role(Role::Group).children(rows));
            }
        }
        if drawn == 0 {
            out = out.child(small(t("没有匹配的工具。搜索会匹配名称和说明。", "No matching tool. Search matches names and descriptions.")).px(4.0).py(8.0));
        }
        out
    }

    fn heading(&self, group: &Group, id: &str, on: usize, expanded: bool, folded: &Local<Folded>) -> E {
        let t_ = theme();
        let total = group.entries.len();
        say(&group.name);
        say(&format!("{} {on} / {total}", group.name));
        let state = if group.open { t("已打开", "Open") } else { t("没打开：它的工具会调用失败", "Not open: calls of its tools fail") };
        say(state);
        let (folded, id_) = (folded.clone(), id.to_owned());
        row()
            .key(("workflow-tools", self.scope.as_str(), id))
            .items_center()
            .w_full()
            .min_w(0.0)
            .min_h(32.0)
            .gap(7.0)
            .pl(4.5)
            .pr(4.0)
            .radius(6.0)
            .aria_label(format!("{} · {state}", group.name))
            .aria_expanded(expanded)
            .aria_controls(("workflow-tools-region", self.scope.as_str(), id))
            .on_click(move |_: &mut App| {
                folded.update(|f| {
                    f.insert(id_.clone(), expanded);
                })
            })
            .child(icon("Workflow", 14.0).color(t_.text_secondary))
            .child(text(group.name.clone()).ty(CAPTION_STRONG).ellipsis().min_w(0.0).with_style(|s| s.flex_shrink = 1.0))
            .child(group.open.then(|| div().size(7.0, 7.0).radius(3.5).bg(t_.success).shrink0().tooltip(state)))
            .child(div().flex1())
            .child(text(format!("{on} / {total}")).ty(FINE).color(t_.text_tertiary).nowrap())
            .child(icon("ChevronRight", 14.0).color(t_.text_tertiary).rotate(if expanded { 90.0 } else { 0.0 }))
    }

    fn row(&self, offered: &Arc<Offered>, group: &Group, entry: &Entry) -> E {
        let t_ = theme();
        let gone = matches!(entry.of, Of::Gone { .. });
        let picked = entry.picked;
        let note = if gone {
            Some(t("已失效", "Gone"))
        } else if entry.off {
            Some(t("节点已停用", "Node switched off"))
        } else {
            None
        };
        let tip = if gone {
            t("这个工具被删了，或者它的参数改了，模型调用它会报错。留着，模型的上下文不变；取消勾选，它和它的调用都从模型的上下文里去掉。", "This tool was deleted or its parameters changed, and a call of it fails. Kept, the model's context stays as it is; unticked, it leaves the model's context, its calls with it.").to_owned()
        } else {
            entry.about.clone()
        };
        let state_label = if picked { tf("{label}已启用", "{label} enabled", &[("label", &entry.name)]) } else { tf("{label}已关闭", "{label} disabled", &[("label", &entry.name)]) };
        say(&entry.name);
        say(&state_label);
        let key = row_key(&self.scope, group, entry);
        let tone = self.tone(offered, entry);
        let change: Rc<dyn Fn(&[WorkflowTool]) -> Vec<WorkflowTool>> = match &entry.of {
            Of::Node { workflow, node } if !picked => {
                let (offered, workflow, node) = (offered.clone(), *workflow, *node);
                Rc::new(move |tools| offered.pick(tools, &offered.workflows[workflow], node))
            }
            _ => {
                let name = entry.name.clone();
                Rc::new(move |tools| workflow_tools::taken_out(tools, &name))
            }
        };
        let on_change = self.on_change.clone();
        let ink = if gone { t_.text_disabled } else { t_.text_primary };
        row()
            .key(key)
            .items_center()
            .gap(9.0)
            .min_w(0.0)
            .min_h(28.0)
            .py(4.0)
            .pl(4.5)
            .pr(4.0)
            .radius(7.0)
            .hover_bg(t_.subtle_hover)
            .when(flashing(key), |e| e.bg(t_.selection))
            .role(Role::CheckBox)
            .aria_checked(picked)
            .aria_label(state_label)
            .when(!tip.is_empty(), |e| e.tooltip(tip))
            .on_click(move |app: &mut App| on_change(app, change.clone()))
            .child(check_glyph(if picked { Check::On } else { Check::Off }).when(gone, |e| e.opacity(0.5)))
            .child(text(entry.name.clone()).ty(CAPTION).color(ink).nowrap())
            .child(lock_mark(tone))
            .child(text(entry.about.lines().next().unwrap_or("").to_owned()).ty(FINE).color(if gone { t_.text_disabled } else { t_.text_tertiary }).ellipsis().flex1().min_w(0.0))
            .child(note.map(|note| {
                say(note);
                text(note).ty(FINE).color(if gone { t_.caution } else { t_.text_tertiary }).nowrap()
            }))
    }

    /// What changing it costs the warm cache: the transcript may hold calls of a tool taken out, which come back with it.
    fn tone(&self, offered: &Offered, entry: &Entry) -> Option<LockTone> {
        let held = match &entry.of {
            Of::Gone { name } => self.tools.iter().find(|t| t.name == *name),
            Of::Node { workflow, node } => offered.held(&self.tools, &offered.workflows[*workflow], *node),
        };
        match held {
            Some(t) => tool_tone(&self.lock, &t.name, self.lock.lock.tools.contains(&t.name), t.on),
            None => lock_tone(&self.lock, LockedSettingKind::Tool, false, false),
        }
    }
}

/// The names of the tools that are on, as the settings list them.
pub fn names(tools: &[WorkflowTool]) -> Vec<String> {
    workflow_tools::names_on(tools).map(str::to_owned).collect()
}
