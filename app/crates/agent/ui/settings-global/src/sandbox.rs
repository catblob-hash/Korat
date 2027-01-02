//! `SandboxSettings/index.tsx`: the sandbox one workspace's commands run in, asked of the agent on that machine.

use agent_client::model::{RunTarget, SandboxNetworkMode, SandboxSettings};
use agent_client::prelude::*;
use agent_client::workspaces::run_env_key;
use serde::Deserialize;

use crate::widgets::*;

#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct SandboxSupport {
    #[serde(default)]
    pub backend: String,
    #[serde(default)]
    pub available: bool,
    #[serde(default)]
    pub detail: String,
    #[serde(default)]
    pub setup: bool,
}

#[derive(Default)]
pub struct SandboxPageState {
    /// What was asked for, so an equal target rebuilt on each render asks once.
    pub asked_for: Option<String>,
    pub support: Option<SandboxSupport>,
    pub loading: bool,
    pub ignores_case: bool,
    pub setting_up: bool,
    pub setup_error: Option<String>,
    pub token: u64,
}

fn page_state(app: &mut App) -> &mut SandboxPageState {
    app.local::<SandboxPageState>()
}

pub fn unmount(app: &mut App) {
    let token = page_state(app).token + 1;
    *page_state(app) = SandboxPageState { token, ..Default::default() };
}

fn ask_ignores_case(app: &mut App, machine: Option<RunTarget>, path: String, token: u64) {
    app.invoke::<Option<bool>>("workspace_sandbox_ignores_case", json!({ "machine": machine, "path": path }), move |app, result| {
        // Nothing to point out when the directory cannot be asked.
        if page_state(app).token == token {
            page_state(app).ignores_case = matches!(result, Ok(Some(true)));
        }
    });
}

fn ask_support(app: &mut App, machine: Option<RunTarget>, path: String) {
    let s = page_state(app);
    s.token += 1;
    let token = s.token;
    s.loading = true;
    s.support = None;
    s.ignores_case = false;
    let (m2, p2) = (machine.clone(), path);
    app.invoke::<Option<SandboxSupport>>("machine_sandbox_support", json!({ "machine": machine }), move |app, result| {
        let s = page_state(app);
        if s.token != token {
            return;
        }
        s.loading = false;
        let support = match result {
            Ok(v) => v.unwrap_or_default(),
            Err(e) => SandboxSupport { backend: String::new(), available: false, detail: e, setup: false },
        };
        // Only bubblewrap protects a file by its name, so only there does a directory that ignores case weaken it.
        let bubblewrap = support.available && support.backend == "bubblewrap";
        s.support = Some(support);
        if bubblewrap {
            ask_ignores_case(app, m2, p2, token);
        }
    });
}

fn backend_name(backend: &str) -> String {
    match backend {
        "seatbelt" => "Seatbelt".to_owned(),
        "bubblewrap" => "bubblewrap".to_owned(),
        "srt-win" => t("Windows 沙箱", "Windows sandbox").to_owned(),
        other => other.to_owned(),
    }
}

/// The status line, led by the machine's name: the answer is that machine's, whichever computer shows it.
pub fn status_text(machine_name: &str, support: Option<&SandboxSupport>) -> String {
    let what = match support {
        None => t("浏览器预览中无法检查。", "Cannot be checked in the browser preview.").to_owned(),
        Some(s) if s.available => tf("可以使用：{backend}", "Available: {backend}", &[("backend", &backend_name(&s.backend))]),
        Some(s) => {
            let detail = if s.detail.is_empty() { backend_name(&s.backend) } else { s.detail.clone() };
            tf("不可用：{detail}", "Not available: {detail}", &[("detail", &detail)])
        }
    };
    format!("{machine_name} · {what}")
}

fn list_field(key: &'static str, scope: u64, name: &str, label: &str, about: &str, value: &[String], placeholder: &str, tool: Option<E>, on_change: impl Fn(&mut App, Vec<String>) + 'static) -> E {
    // Parsed on every keystroke, so it can't render the parse: a blank line being typed between two rules would vanish.
    let draft = use_state(("sandbox-list-draft", key, scope), || None::<String>);
    let shown = draft.get().unwrap_or_else(|| value.join("\n"));
    let change_draft = draft.clone();
    let field_el = field::<App>(("sandbox-list", key, scope), shown)
        .multiline(84.0, 168.0)
        .ty(MONO_BODY)
        .placeholder(placeholder.to_owned())
        .on_change(move |app, v| {
            let parsed = v.split('\n').map(str::trim).filter(|s| !s.is_empty()).map(str::to_owned).collect();
            change_draft.set(Some(v));
            on_change(app, parsed);
        })
        .on_blur(move |_, _| draft.set(None))
        .build()
        .aria_label(label)
        .tooltip(about);
    sheet_item(name, if tool.is_some() { row().gap(8.0).items_start().child(field_el.flex1().min_w(0.0)).child(tool) } else { field_el })
}

/// The workspace's sandbox, as rows of its dialog. `on_change` gets the whole value, since it goes into a keyed table of
/// the document.
pub fn sandbox_settings(app: &mut App, machine: Option<RunTarget>, machine_name: &str, path: &str, settings: Option<SandboxSettings>, on_change: Rc<dyn Fn(&mut App, SandboxSettings)>) -> Vec<E> {
    let t_ = theme();
    let current = settings.unwrap_or_default();
    let ask_key = format!("{}|{path}", run_env_key(machine.as_ref()));
    let scope = hash_key(&ask_key);
    if page_state(app).asked_for.as_deref() != Some(ask_key.as_str()) {
        page_state(app).asked_for = Some(ask_key);
        ask_support(app, machine.clone(), path.to_owned());
    }
    let s = page_state(app);
    let (loading, support, ignores_case, setting_up, setup_error) = (s.loading, s.support.clone(), s.ignores_case, s.setting_up, s.setup_error.clone());
    // (said once it is known)
    let status = (!loading).then(|| text(status_text(machine_name, support.as_ref())).key("sandbox-status").arrives());
    let unavailable = support.as_ref().is_some_and(|s| !s.available);
    // Only this computer's setup can be started from here: an SSH machine's needs an administrator at that machine.
    let needs_setup = unavailable && support.as_ref().is_some_and(|s| s.setup) && machine.is_none();
    // What a change of one thing does: the rest as it is.
    let with = |change: fn(&mut SandboxSettings, Vec<String>)| {
        let (current, on_change) = (current.clone(), on_change.clone());
        move |app: &mut App, lines: Vec<String>| {
            let mut next = current.clone();
            change(&mut next, lines);
            on_change(app, next);
        }
    };
    let toggled = with(|s, _| s.enabled = !s.enabled);
    let on = labeled_switch("sandbox-enabled", current.enabled, false, move |app| toggled(app, Vec::new())).aria_label(t("在沙箱中运行命令", "Run commands in the sandbox")).tooltip(t(
        "沙箱里的命令只能写这个工作区、临时目录和包缓存，读不到 SSH 密钥、令牌等凭据，看不到沙箱外的进程，只能按下面的规则联网。",
        "Sandboxed commands write only to this workspace, temp folders and package caches, cannot read credentials such as SSH keys and tokens, cannot see processes outside, and reach the network by the rules below.",
    ));
    let mut rows = vec![sheet_item(t("沙箱", "Sandbox"), row().gap(12.0).items_center().child(row().flex1().min_w(0.0).child(status.map(|s| s.ty(BODY_SMALL).color(if unavailable { t_.critical } else { t_.text_tertiary }).min_w(0.0)))).child(on))];
    if ignores_case {
        rows.push(sheet_under(text(t("这个目录不区分大小写，.envrc、.mcp.json、.git/config 这类文件保护不完整。", "This directory ignores case, so files such as .envrc, .mcp.json and .git/config are not fully protected.")).ty(CAPTION).color(t_.caution).role(Role::Note).tooltip(t(
            "Linux 沙箱只能按确切的名字保护文件。要完整保护，把工作区放到 Linux 自己的文件系统里，例如 WSL 的主目录下。",
            "The Linux sandbox can protect a file only by its exact name. For full protection, keep the workspace on a Linux file system, such as your home directory in WSL.",
        ))));
    }
    if needs_setup {
        let set_up = accent_button::<App>(t("设置 Windows 沙箱", "Set up the Windows sandbox")).key("sandbox-setup").h(32.0).tooltip(t("一次性设置，需要管理员批准。", "One-time setup; needs administrator approval.")).disabled(setting_up).on_click(|app: &mut App| {
            let s = page_state(app);
            s.setting_up = true;
            s.setup_error = None;
            app.invoke::<SandboxSupport>("setup_local_sandbox", json!({}), |app, result| {
                let s = page_state(app);
                s.setting_up = false;
                match result {
                    Ok(next) => s.support = Some(next),
                    Err(e) => s.setup_error = Some(e),
                }
            });
        });
        toast_while("sandbox-setup-error", setup_error.as_deref());
        rows.push(sheet_under(row().child(set_up)));
    }

    let modes = [SandboxNetworkMode::Allowlist, SandboxNetworkMode::Open, SandboxNetworkMode::Off];
    let mode_options: Vec<Arc<str>> = vec![Arc::from(t("只允许白名单", "Allowlist only")), Arc::from(t("任意公网主机", "Any public host")), Arc::from(t("不联网", "No network"))];
    let mode_index = modes.iter().position(|m| *m == current.network.mode).unwrap_or(0);
    let mode_select = {
        let (current, on_change) = (current.clone(), on_change.clone());
        select::<App>("sandbox-network-mode", mode_options, mode_index, move |app, i| {
            let mut next = current.clone();
            next.network.mode = modes[i];
            on_change(app, next);
        })
        .aria_label(t("网络", "Network"))
    };
    rows.push(sheet_item(t("网络", "Network"), mode_select));
    if current.network.mode == SandboxNetworkMode::Allowlist {
        let restore = with(|s, _| s.network.allow = SandboxSettings::default().network.allow);
        let restore = icon_button::<App>("RotateCcw", t("恢复默认白名单", "Restore the default allowlist")).key("sandbox-restore-allow").on_click(move |app: &mut App| restore(app, Vec::new()));
        rows.push(list_field("allow", scope, t("白名单", "Allowlist"), t("白名单", "Allowlist"), t("一行一个主机，可通配子域、可加端口。", "One host per line; subdomain wildcards and ports allowed."), &current.network.allow, "github.com\n*.npmjs.org\nlocalhost:5432", Some(restore), with(|s, lines| s.network.allow = lines)));
    }
    if current.network.mode != SandboxNetworkMode::Off {
        rows.push(list_field("deny", scope, t("黑名单", "Blocklist"), t("黑名单", "Blocklist"), t("任何模式下都不放行，先于白名单判断。", "Never allowed, in any mode; checked before the allowlist."), &current.network.deny, "*.example.com", None, with(|s, lines| s.network.deny = lines)));
    }
    rows.push(list_field("writable", scope, t("可写目录", "Writable"), t("额外可写目录", "Further writable directories"), t("工作区所在机器上的绝对路径或 ~ 路径。", "Absolute or ~ paths on the workspace's machine."), &current.writable, "~/shared-data", None, with(|s, lines| s.writable = lines)));
    rows.push(list_field("deny-read", scope, t("禁读路径", "Unreadable"), t("额外禁读路径", "Further unreadable paths"), t("内置凭据位置之外，沙箱也读不到这些。", "Also unreadable, beyond the built-in credential locations."), &current.deny_read, "~/secrets", None, with(|s, lines| s.deny_read = lines)));
    rows
}

#[cfg(test)]
mod tests {
    use super::*;

    // SandboxSettings.test.tsx
    #[test]
    fn the_status_leads_with_the_machine_and_says_what_it_can_do() {
        let _language = crate::language_for_test(true);
        let seatbelt = SandboxSupport { backend: "seatbelt".into(), available: true, detail: String::new(), setup: false };
        assert_eq!(status_text("This machine", Some(&seatbelt)), "This machine · Available: Seatbelt");
        let refused = SandboxSupport { backend: "bubblewrap".into(), available: false, detail: "WSL 1".into(), setup: false };
        assert_eq!(status_text("WSL: Ubuntu", Some(&refused)), "WSL: Ubuntu · Not available: WSL 1");
        let unnamed = SandboxSupport { backend: "srt-win".into(), available: false, detail: String::new(), setup: true };
        assert_eq!(status_text("X", Some(&unnamed)), "X · Not available: Windows sandbox");
    }
}
