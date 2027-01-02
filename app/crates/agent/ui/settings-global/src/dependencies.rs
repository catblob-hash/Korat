//! `DependencySettings/index.tsx`: checks whether command line tools are on PATH.
//!
//! Nothing here installs anything: upstream detects only.

use std::collections::HashSet;

use agent_client::model::EnvironmentToolDefinition;
use agent_client::prelude::*;
use agent_ui_common::sheet::sheet;
use serde::Deserialize;

use crate::logic::store;
use crate::logic::workspace_env::{compact_url_label, is_tool_name};
use crate::widgets::*;

#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct EnvironmentToolSnapshot {
    pub name: String,
    pub executable: String,
    #[serde(default)]
    pub path: String,
    #[serde(default)]
    pub version: String,
    #[serde(default)]
    pub error: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub repo_url: String,
    #[serde(default)]
    pub homepage: String,
    #[serde(default)]
    pub builtin: bool,
}

#[derive(Default)]
pub struct AddToolDraft {
    pub name: String,
    pub executable: String,
    pub version_args: String,
    pub name_touched: bool,
}

#[derive(Default)]
pub struct DependenciesState {
    pub generation: u64,
    pub snapshots: Option<Vec<EnvironmentToolSnapshot>>,
    pub probing: bool,
    /// Whether the button says that it is probing. Coming back to a page whose tools are known looks again untold.
    pub told: bool,
    pub probe_error: Option<String>,
    pub add: Option<AddToolDraft>,
    pub request: u64,
    pub signature: Option<String>,
}

fn page_state(app: &mut App) -> &mut DependenciesState {
    app.local::<DependenciesState>()
}

/// What was found stays: the page comes up with it the next time, and looks again behind it.
pub fn unmount(app: &mut App) {
    let s = page_state(app);
    let (generation, snapshots) = (s.generation + 1, s.snapshots.take());
    *s = DependenciesState { generation, snapshots, ..Default::default() };
}

pub fn probe(app: &mut App) {
    look(app, true);
}

fn look(app: &mut App, told: bool) {
    let s = page_state(app);
    s.told = told;
    s.request += 1;
    let (request, generation) = (s.request, s.generation);
    s.probing = true;
    s.probe_error = None;
    app.invoke::<Vec<EnvironmentToolSnapshot>>("environment_tool_snapshots", json!({}), move |app, result| {
        let s = page_state(app);
        if s.generation != generation || s.request != request {
            return;
        }
        s.probing = false;
        match result {
            Ok(next) => s.snapshots = Some(next),
            Err(_) => s.probe_error = Some(t("环境依赖检测失败。", "Dependency detection failed.").to_owned()),
        }
    });
}

/// Empty when the name can be added.
pub fn tool_name_error(name: &str, known: &HashSet<String>) -> &'static str {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        t("请输入名称。", "Enter a name.")
    } else if !is_tool_name(trimmed) {
        t("名称必须以字母开头，并且只能包含字母、数字、下划线或连字符。", "The name must start with a letter and contain only letters, numbers, underscores, or hyphens.")
    } else if known.contains(&trimmed.to_lowercase()) {
        t("已有同名工具。", "A tool with this name already exists.")
    } else {
        ""
    }
}

fn add_tool_dialog(app: &mut App, known: HashSet<String>) -> E {
    let draft = page_state(app).add.as_ref().expect("the caller checked");
    let error = tool_name_error(&draft.name, &known);
    let touched = draft.name_touched;
    let valid = error.is_empty() && !draft.executable.trim().is_empty();
    let (name, executable, version_args) = (draft.name.clone(), draft.executable.clone(), draft.version_args.clone());
    let edit = |f: fn(&mut AddToolDraft, String)| move |app: &mut App, v: String| {
        if let Some(d) = page_state(app).add.as_mut() {
            f(d, v);
        }
    };
    let name_field = field::<App>("tool-name", name)
        .on_change(edit(|d, v| {
            if !v.is_empty() {
                d.name_touched = true;
            }
            d.name = v;
        }))
        .on_blur(|app, _| {
            if let Some(d) = page_state(app).add.as_mut() {
                d.name_touched = true;
            }
        })
        .on_submit(|app, _| submit_tool(app))
        .build()
        .aria_label(t("名称", "Name"))
        .aria_invalid(touched && !error.is_empty());
    toast_while("tool-name-error", (touched && !error.is_empty()).then_some(error.as_ref()));
    let rows = [
        field_row(t("名称", "Name"), name_field),
        // One form: Enter in any of its fields submits it.
        field_row(t("可执行文件", "Executable"), field::<App>("tool-executable", executable).on_change(edit(|d, v| d.executable = v)).on_submit(|app, _| submit_tool(app)).build().aria_label(t("可执行文件名", "Executable name"))),
        field_row(t("版本参数", "Version arguments"), field::<App>("tool-version-args", version_args).placeholder("--version").on_change(edit(|d, v| d.version_args = v)).on_submit(|app, _| submit_tool(app)).build().aria_label(t("版本参数", "Version arguments"))),
    ];
    let close = |app: &mut App| page_state(app).add = None;
    let foot = vec![button::<App>(t("取消", "Cancel")).key("tool-cancel").on_click(close), accent_button::<App>(t("添加", "Add")).key("tool-submit").disabled(!valid).on_click(|app: &mut App| submit_tool(app))];
    sheet("add-tool", 480.0, t("添加工具", "Add tool"), close).child(rows).foot(foot).build()
}

fn known_names(app: &mut App) -> HashSet<String> {
    let mut names: HashSet<String> = app.doc.global_settings.environment_tools.iter().map(|t| t.name.trim().to_lowercase()).collect();
    for snapshot in page_state(app).snapshots.iter().flatten() {
        names.insert(snapshot.name.trim().to_lowercase());
    }
    names
}

pub fn submit_tool(app: &mut App) {
    let known = known_names(app);
    let Some(draft) = page_state(app).add.as_mut() else { return };
    draft.name_touched = true;
    let error = tool_name_error(&draft.name, &known);
    if !error.is_empty() {
        return toast_error(error);
    }
    if draft.executable.trim().is_empty() {
        return;
    }
    let tool = EnvironmentToolDefinition { name: draft.name.trim().to_owned(), executable: draft.executable.trim().to_owned(), version_args: draft.version_args.split_whitespace().map(str::to_owned).collect() };
    page_state(app).add = None;
    store::change(app, move |doc| doc.global_settings.environment_tools.push(tool));
    // The catalog is what the host probes, so what was just typed has to reach it first.
    store::flush(app, |app, _| probe(app));
}

fn remove_tool(app: &mut App, name: &str) {
    let target = name.trim().to_lowercase();
    store::change(app, move |doc| doc.global_settings.environment_tools.retain(|t| t.name.trim().to_lowercase() != target));
    store::flush(app, |app, _| probe(app));
}

fn tool_card(snapshot: &EnvironmentToolSnapshot) -> E {
    let t_ = theme();
    let installed = !snapshot.path.is_empty();
    let name = snapshot.name.clone();
    let mut copy = col().min_w(0.0).gap(4.0).child(row().gap(4.0).items_baseline().wrap().child(text(snapshot.name.clone()).ty(BODY_SMALL_STRONG)).child(text(tf("（{executable}）", "({executable})", &[("executable", &snapshot.executable)])).ty(FINE).color(t_.text_tertiary)));
    if installed {
        let badge = |s: String, tip: Option<String>, color: Color| row().h(18.0).px(6.0).gap(3.0).items_center().radius(3.0).bg(t_.subtle_pressed).when(tip.is_some(), |e| e.tooltip(tip.clone().unwrap_or_default())).child(text(s).ty(FINE).color(color).nowrap());
        copy = copy.child(
            row()
                .gap(4.0)
                .wrap()
                .child((!snapshot.version.is_empty()).then(|| badge(tf("v{version}", "v{version}", &[("version", &snapshot.version)]), None, t_.text_secondary)))
                .child(badge(t("系统", "System").to_owned(), Some(snapshot.path.clone()), t_.text_secondary))
                .child((!snapshot.error.is_empty()).then(|| row().h(18.0).px(6.0).gap(3.0).items_center().radius(3.0).bg(t_.critical_bg).tooltip(snapshot.error.clone()).child(icon("AlertTriangle", 10.0).color(t_.critical)).child(text(t("版本检测失败", "Version check failed")).ty(FINE).color(t_.critical).nowrap()))),
        );
    }
    copy = copy.child(text(if snapshot.description.is_empty() { t("没有描述。", "No description.").to_owned() } else { snapshot.description.clone() }).ty(CAPTION).color(t_.text_secondary));
    let delete = (!snapshot.builtin).then(|| icon_button::<App>("Trash2", tf("删除 {name}", "Delete {name}", &[("name", &snapshot.name)])).key(("tool-delete", snapshot.name.as_str())).on_click(move |app: &mut App| remove_tool(app, &name)));
    let mut links = row().gap(7.0).wrap().flex1().min_w(0.0);
    if !snapshot.repo_url.is_empty() {
        links = links.child(link(("tool-repo", snapshot.name.as_str()), compact_url_label(&snapshot.repo_url), snapshot.repo_url.clone()).max_w(130.0).tooltip(tf("打开 {name} 的代码仓库", "Open the {name} repository", &[("name", &snapshot.name)])));
    }
    if !snapshot.homepage.is_empty() {
        links = links.child(link(("tool-home", snapshot.name.as_str()), compact_url_label(&snapshot.homepage), snapshot.homepage.clone()).max_w(130.0).tooltip(tf("打开 {name} 的主页", "Open the {name} homepage", &[("name", &snapshot.name)])));
    }
    let executable = snapshot.executable.clone();
    let reveal = installed.then(|| {
        row()
            .key(("tool-reveal", snapshot.name.as_str()))
            .gap(4.0)
            .items_center()
            .shrink0()
            .on_click(move |app: &mut App| {
                app.invoke::<Value>("reveal_environment_tool", json!({ "executable": executable }), |_, result| {
                    if let Err(e) = result {
                        eprintln!("Failed to reveal environment tool: {e}");
                    }
                });
            })
            .child(icon("FolderOpen", 12.0).color(t_.text_secondary))
            .child(text(t("打开所在目录", "Open containing folder")).ty(FINE).color(t_.text_secondary).nowrap())
    });
    // (one not found says so where its version would be)
    let missing = (!installed).then(|| row().gap(6.0).items_center().wrap().child(text(t("未检测到", "Not detected")).ty(FINE_STRONG).color(t_.text_secondary).nowrap().shrink0()).child(help(t("请自行安装，然后重启应用再检测。", "Install it yourself, then restart the app and detect again.")).min_w(0.0)));
    // A row on the page's ground: whether it is there, what it is, where it comes from, what can be done with it.
    row()
        .key(("tool-card", snapshot.name.as_str()))
        .min_w(0.0)
        .py(12.0)
        .gap(12.0)
        .items_start()
        .child(row().h(20.0).w(20.0).shrink0().center().child(icon("Package", 16.0).color(if installed { t_.success } else { t_.text_tertiary })))
        .child(col().flex1().min_w(0.0).gap(6.0).child(copy).child(missing).child(row().min_h(20.0).gap(8.0).items_center().child(links).child(reveal)))
        .child(delete)
}

/// One under the other, a faded hairline between each two.
fn two_columns(cards: Vec<E>) -> E {
    let t_ = theme();
    col().mt(4.0).children(cards.into_iter().enumerate().map(|(i, c)| c.when(i > 0, |e| e.border_top_faded(t_.divider))))
}

/// The page.
pub fn dependency_settings(app: &mut App) -> E {
    let t_ = theme();
    // Probes on mount and when the catalog changes, keyed on what it holds rather than on identity.
    let signature = serde_json::to_string(&app.doc.global_settings.environment_tools.iter().map(|t| (&t.name, &t.executable, &t.version_args)).collect::<Vec<_>>()).unwrap_or_default();
    if page_state(app).signature.as_deref() != Some(signature.as_str()) {
        page_state(app).signature = Some(signature);
        let told = page_state(app).snapshots.is_none();
        look(app, told);
    }
    let total = app.doc.global_settings.environment_tools.len();
    let s = page_state(app);
    let total = s.snapshots.as_ref().map_or(total, Vec::len);
    let (probing, probe_error) = (s.probing && s.told, s.probe_error.clone());
    let snapshots = s.snapshots.clone();
    let adding = s.add.is_some();
    let title = row().gap(6.0).items_baseline().child(page_title(t("环境依赖", "Dependencies"))).child(text(total.to_string()).ty(CAPTION).color(t_.text_tertiary).nowrap());
    let refresh_glyph = if probing { spinner(15.0) } else { icon("RefreshCw", 15.0).color(t_.text_secondary) };
    let actions = row()
        .gap(6.0)
        .items_center()
        .shrink0()
        .child(row().key("tool-refresh").center().size(28.0, 28.0).radius(CONTROL_RADIUS).hover_bg(t_.subtle_hover).tooltip(t("刷新", "Refresh")).disabled(probing).aria_busy(probing).on_click(probe).child(refresh_glyph))
        .child(with_icon(icon("Plus", 14.0).color(t_.text_on_accent), t("添加工具", "Add tool"), true).key("tool-add").on_click(|app: &mut App| {
            page_state(app).add = Some(AddToolDraft::default());
            focus_request(("field", "tool-name"));
        }));
    toast_while("tool-probe-error", probe_error.as_deref());
    let grid = snapshots.map(|found| two_columns(found.iter().map(tool_card).collect()).key("tool-cards").arrives());
    let known = known_names(app);
    page()
        .child(page_heading(Some(title), help(t("检测这些命令行工具是否在 PATH 上。", "Checks whether these tools are on PATH.")), Some(actions)))
        .child(grid)
        .child(adding.then(|| add_tool_dialog(app, known)))
}

#[cfg(test)]
mod tests {
    use super::*;

    // DependencySettings.test.tsx
    #[test]
    fn names_are_checked_as_identifiers_and_case_insensitively_against_what_exists() {
        let _language = crate::language_for_test(false);
        let known: HashSet<String> = ["node".to_owned()].into_iter().collect();
        assert_eq!(tool_name_error("NODE", &known), "已有同名工具。");
        assert_eq!(tool_name_error("bad name", &known), "名称必须以字母开头，并且只能包含字母、数字、下划线或连字符。");
        assert_eq!(tool_name_error(" ", &known), "请输入名称。");
        assert_eq!(tool_name_error("custom-cli", &known), "");
    }
}
