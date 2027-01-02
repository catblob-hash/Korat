//! `ToolSelectionGroups.tsx`: the tool picker, grouped by category, shared by a conversation, a preset and a role.

use std::collections::{HashMap, HashSet};

use agent_client::model::{ToolCategory, ToolDescriptor};
use agent_client::prelude::*;

use crate::lock::LockTone;
use crate::logic::{is_host_derived_tool_name, is_preview_lifecycle_tool_name, with_preview_lifecycle_tools};
use crate::widgets::*;

/// Render order.
const GROUPS: [ToolCategory; 6] = [ToolCategory::Filesystem, ToolCategory::Shell, ToolCategory::Web, ToolCategory::Orchestration, ToolCategory::Memory, ToolCategory::Mcp];

fn group_icon(category: ToolCategory) -> &'static str {
    match category {
        ToolCategory::Filesystem => "FileCode2",
        ToolCategory::Shell => "Command",
        ToolCategory::Web => "Globe2",
        ToolCategory::Orchestration => "BrainCircuit",
        ToolCategory::Memory => "Database",
        _ => "Plug",
    }
}

pub fn group_label(category: ToolCategory) -> &'static str {
    match category {
        ToolCategory::Filesystem => t("文件与搜索", "Files and search"),
        // What is left of the network category once web search has its own page: the in-app browser the model drives.
        ToolCategory::Web => t("浏览器预览", "Browser preview"),
        ToolCategory::Memory => t("长期记忆", "Long-term memory"),
        ToolCategory::Mcp => "MCP",
        ToolCategory::Orchestration => t("代理编排", "Agent orchestration"),
        _ => "Shell",
    }
}

/// A stable name for a category, for keys.
pub fn category_key(category: ToolCategory) -> &'static str {
    match category {
        ToolCategory::Filesystem => "filesystem",
        ToolCategory::Shell => "shell",
        ToolCategory::Web => "web",
        ToolCategory::Orchestration => "orchestration",
        ToolCategory::Memory => "memory",
        ToolCategory::Mcp => "mcp",
        _ => "unknown",
    }
}

/// The rows the picker can draw, grouped. Memory, task-runtime and skill tools are host-derived and cannot be individually toggled, and the
/// preview lifecycle tools follow the other preview tools, so none has a row.
pub fn grouped_tools(tools: &[ToolDescriptor]) -> Vec<(ToolCategory, Vec<&ToolDescriptor>)> {
    let mut seen = HashSet::new();
    let pickable: Vec<&ToolDescriptor> = tools.iter().filter(|tool| seen.insert(tool.name.as_str())).filter(|tool| tool.category != ToolCategory::Memory && !is_host_derived_tool_name(&tool.name) && !is_preview_lifecycle_tool_name(&tool.name)).collect();
    GROUPS.iter().copied().filter(|c| *c != ToolCategory::Memory).map(|c| (c, pickable.iter().copied().filter(|tool| tool.category == c).collect::<Vec<_>>())).filter(|(_, g)| !g.is_empty()).collect()
}

/// Whether a tool answers a search: its name as shown, its wire name, or its description.
pub fn tool_matches(tool: &ToolDescriptor, needle: &str) -> bool {
    needle.is_empty() || [&tool.label, &tool.name, &tool.description].iter().any(|hay| hay.to_lowercase().contains(needle))
}

/// The key of the picker's search, for a caller that fills it in: the pane's own search, landing on a tool.
pub fn tool_query_key(scope: &str) -> (&'static str, String) {
    ("tool-query", scope.to_owned())
}

pub struct ToolGroups {
    pub scope: String,
    pub tools: Rc<Vec<ToolDescriptor>>,
    pub enabled_tools: Vec<String>,
    pub on_change: Rc<dyn Fn(&mut App, Vec<String>)>,
    /// Collapse state is forgotten when this changes.
    pub expansion_key: String,
    /// How the conversation's lock draws a row: the lock beside its name. The row still moves; what that costs is the pane's to say.
    pub tone_of: Option<Rc<dyn Fn(&str, bool) -> Option<LockTone>>>,
    /// Which groups this picker draws. `None` draws them all; a page that owns one group elsewhere leaves it out here.
    pub categories: Option<Rc<dyn Fn(ToolCategory) -> bool>>,
    /// A search field over the rows.
    pub searchable: bool,
}

#[derive(Default)]
struct Collapse {
    key: String,
    closed: HashMap<&'static str, bool>,
}

pub fn tool_row_key(scope: &str, name: &str) -> u64 {
    hash_key(("tool-row", scope, name))
}

impl ToolGroups {
    pub fn view(self) -> E {
        let t_ = theme();
        let scope = self.scope.clone();
        let collapse = use_state(("tool-groups", scope.as_str()), Collapse::default);
        let query = use_state(tool_query_key(&scope), String::new);
        let needle = query.with(|q| q.trim().to_lowercase());
        // Collapse state changes only by user action, so disabling the final tool does not hide the group needed to re-enable it.
        collapse.update(|c| {
            if c.key != self.expansion_key {
                c.key = self.expansion_key.clone();
                c.closed.clear();
            }
        });
        let available: Rc<HashSet<String>> = Rc::new(self.tools.iter().map(|t| t.name.clone()).collect());
        let enabled = Rc::new(self.enabled_tools.clone());
        let on_change = self.on_change.clone();
        // Every list the picker writes keeps the preview lifecycle tools in step with the rows it shows.
        let write: Rc<dyn Fn(&mut App, Vec<String>)> = Rc::new(move |app, next| on_change(app, with_preview_lifecycle_tools(&next, &available)));
        let mut out = col().min_w(0.0);
        if self.searchable {
            out = out.child(row().pb(8.0).min_w(0.0).child(search_box(("tool-search", scope.clone()), &query, t("搜索工具", "Search tools"))));
        }
        let groups: Vec<(ToolCategory, Vec<&ToolDescriptor>)> = grouped_tools(&self.tools).into_iter().filter(|(c, _)| self.categories.as_ref().is_none_or(|f| f(*c))).collect();
        let mut drawn = 0;
        for (category, group) in groups {
            let label_text = group_label(category);
            let cat = category_key(category);
            // While searching, a group shows only the rows that answer, opened whatever it was left as; one with none is not drawn.
            let shown: Vec<&ToolDescriptor> = group.iter().copied().filter(|tool| tool_matches(tool, &needle)).collect();
            if shown.is_empty() {
                continue;
            }
            let expanded = !needle.is_empty() || !collapse.with(|c| c.closed.get(cat).copied().unwrap_or(false));
            let enabled_count = group.iter().filter(|tool| enabled.contains(&tool.name)).count();
            let total = group.len();
            let names: Rc<Vec<String>> = Rc::new(group.iter().map(|tool| tool.name.clone()).collect());
            let toggle_group: Rc<dyn Fn(&mut App)> = {
                let collapse = collapse.clone();
                Rc::new(move |_| collapse.update(|c| {
                    let v = c.closed.entry(cat).or_insert(false);
                    *v = !*v;
                }))
            };
            say(label_text);
            say(&format!("{label_text} {enabled_count} / {total}"));
            let all_on = enabled_count == total;
            let state = if all_on { Check::On } else if enabled_count == 0 { Check::Off } else { Check::Mixed };
            // The group's box answers for all of it: full clears it, anything less fills it.
            let group_name = if all_on { tf("全不选{label}", "Clear all in {label}", &[("label", &label_text)]) } else { tf("全选{label}", "Select all in {label}", &[("label", &label_text)]) };
            let on_group = {
                let (enabled, names, write, collapse) = (enabled.clone(), names.clone(), write.clone(), collapse.clone());
                move |app: &mut App| {
                    if all_on {
                        write(app, enabled.iter().filter(|n| !names.contains(n)).cloned().collect());
                        return;
                    }
                    // Turning a group on is also a way of asking to see it: a collapsed group would otherwise report a new count with nothing to show for it.
                    collapse.update(|c| {
                        c.closed.insert(cat, false);
                    });
                    let mut next = (*enabled).clone();
                    for n in names.iter() {
                        if !next.contains(n) {
                            next.push(n.clone());
                        }
                    }
                    write(app, next);
                }
            };
            let tg = toggle_group;
            say(&group_name);
            let group_box = row().key(("tool-group-check", scope.as_str(), cat)).center().size(22.0, 22.0).radius(5.0).shrink0().hover_bg(t_.subtle_hover).role(Role::CheckBox).aria_checked(all_on).aria_label(group_name.clone()).tooltip(group_name).on_click(on_group).child(check_glyph(state));
            let heading = row()
                .items_center()
                .w_full()
                .min_h(35.0)
                .gap(5.0)
                .px(1.0)
                .child(group_box)
                .child(
                    row()
                        .key(("tool-group", scope.as_str(), cat))
                        .items_center()
                        .flex1()
                        .min_w(0.0)
                        .gap(6.0)
                        .min_h(35.0)
                        .pr(4.0)
                        .radius(6.0)
                        .aria_label(label_text)
                        .aria_expanded(expanded)
                        .aria_controls(("tool-group-region", scope.as_str(), cat))
                        .on_click(move |app: &mut App| tg(app))
                        .child(icon(group_icon(category), 14.0).color(t_.text_secondary))
                        .child(text(label_text).ty(CAPTION_STRONG).ellipsis().flex1().min_w(0.0))
                        .child(text(format!("{enabled_count} / {total}")).ty(FINE).color(t_.text_tertiary).nowrap())
                        .child(icon("ChevronRight", 14.0).color(t_.text_tertiary).rotate(if expanded { 90.0 } else { 0.0 })),
                );
            // Rules between groups only: the page's own edges already bound the list.
            let mut group_el = col().min_w(0.0).when(drawn > 0, |e| e.border_top_faded(t_.divider)).child(heading);
            drawn += 1;
            if expanded {
                let mut region = col().key(("tool-group-region", scope.as_str(), cat)).min_w(0.0).pb(4.0).role(Role::Group);
                for tool in shown {
                    let on = enabled.contains(&tool.name);
                    let tone = self.tone_of.as_ref().and_then(|f| f(&tool.name, on));
                    let (name, enabled, write) = (tool.name.clone(), enabled.clone(), write.clone());
                    region = region.child(tool_pick_row(&scope, tool, on, tone, move |app: &mut App| {
                        let next: Vec<String> = if on {
                            enabled.iter().filter(|n| **n != name).cloned().collect()
                        } else {
                            let mut next = (*enabled).clone();
                            if !next.contains(&name) {
                                next.push(name.clone());
                            }
                            next
                        };
                        write(app, next);
                    }));
                }
                group_el = group_el.child(region);
            }
            out = out.child(group_el);
        }
        if drawn == 0 && !needle.is_empty() {
            out = out.child(small(t("没有匹配的工具。搜索会匹配名称和说明。", "No matching tool. Search matches names and descriptions.")).px(4.0).py(8.0));
        }
        out
    }
}

/// One pickable tool: a check box, and its name. The whole row takes the click. A tool the
/// warm cache holds carries the lock beside its name and still clicks.
fn tool_pick_row(scope: &str, tool: &ToolDescriptor, on: bool, tone: Option<LockTone>, toggle: impl Fn(&mut App) + 'static) -> E {
    let t_ = theme();
    let state_label = if on { tf("{label}已启用", "{label} enabled", &[("label", &tool.label)]) } else { tf("{label}已关闭", "{label} disabled", &[("label", &tool.label)]) };
    say(&state_label);
    let row_key = tool_row_key(scope, &tool.name);
    let mut label = row().items_center().gap(6.0).flex1().min_w(0.0).child(text(tool.label.clone()).ty(CAPTION).ellipsis().min_w(0.0).with_style(|s| s.flex_shrink = 1.0));
    if tool.dangerous {
        let mark = t("需批准", "Asks first");
        say(mark);
        label = label.child(text(mark).ty(FINE).color(t_.caution).px(4.0).py(1.0).radius(4.0).nowrap().tooltip(t("安全级别要求审批时，每次调用前会先问你。", "Asks you before each call when the security level requires approval.")));
    }
    label = label.child(lock_mark(tone)).child(div().flex1());
    // The check box sits where the group's box does, so a tool and its group read down one column.
    row()
        .key(row_key)
        .items_center()
        .gap(9.0)
        .min_w(0.0)
        .min_h(28.0)
        .py(4.0)
        .pl(4.5)
        .pr(4.0)
        .radius(7.0)
        .hover_bg(t_.subtle_hover)
        .when(flashing(row_key), |e| e.bg(t_.selection))
        .role(Role::CheckBox)
        .aria_checked(on)
        .aria_label(state_label)
        .on_click(toggle)
        .child(check_glyph(if on { Check::On } else { Check::Off }))
        .child(label)
}
