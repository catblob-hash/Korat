//! A machine's settings, opened from the gear beside it wherever machines are listed. This machine and a WSL distribution
//! are found, not registered, so theirs says what they are; an SSH machine's is [`crate::ssh_machine_dialogs`]'s.
//! Environment variables and the sandbox are never here: they belong to each workspace.

use agent_client::machine_shells::{effective_agent_shell, machine_os_label, shell_backend_label, ShellBackend};
use agent_client::model::{RunTarget, SshMachineConfig};
use agent_client::prelude::*;
use agent_client::workspaces::run_env_key;
use serde::Deserialize;

use agent_ui_common::path_text::{path_text_with, PathTextOptions};

use agent_ui_common::sheet::sheet;

use crate::ssh_machine_dialogs::{ssh_machine_window, SshWindow};
use crate::widgets::*;

#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct WslDistro {
    pub name: String,
    pub version: u32,
    #[serde(default)]
    pub is_default: bool,
}

#[derive(Default)]
struct DialogState {
    /// Counts the dialogs opened, so a probe still out when its dialog closes has nobody left to tell.
    mount: u64,
    probing: bool,
    probe_error: Option<String>,
    distros: Option<Vec<WslDistro>>,
}

fn dialog_state(app: &mut App) -> &mut DialogState {
    app.local::<DialogState>()
}

/// Whether this is the first frame of this dialog on screen, which is when upstream's component mounts and its state starts over.
/// `use_state` forgets what a view stopped asking for, so closing a dialog is what makes the next one new.
pub(crate) fn just_opened(key: &str) -> bool {
    let seen = use_state(("machine-dialog-open", key), || false);
    !std::mem::replace(&mut *seen.borrow_mut(), true)
}

fn probe(app: &mut App, machine: Option<RunTarget>) {
    let s = dialog_state(app);
    s.probing = true;
    s.probe_error = None;
    let mount = s.mount;
    app.probe_machine_shells(machine, move |app, result| {
        let s = dialog_state(app);
        if s.mount != mount {
            return;
        }
        s.probing = false;
        if let Err(e) = result {
            s.probe_error = Some(e);
        }
    });
}

/// A machine's shell backends, a dialog's rows: its system, the shells the last probe found with the button that probes
/// again, the one its agent runs in.
fn machine_shells_section(app: &mut App, machine: Option<RunTarget>, agent_shell: Option<(Option<ShellBackend>, Rc<dyn Fn(&mut App, ShellBackend)>)>) -> Vec<E> {
    let t_ = theme();
    let key = run_env_key(machine.as_ref());
    let probed = app.machine_shells().get(&key).cloned();
    let s = dialog_state(app);
    let (probing, error) = (s.probing, s.probe_error.clone());
    let found: Vec<ShellBackend> = probed.as_ref().map_or_else(Vec::new, |p| p.shells.iter().map(|s| s.backend).collect());
    let again: E = if probing { row().size(28.0, 28.0).center().shrink0().child(spinner(14.0)) } else { icon_button::<App>("RefreshCw", t("重新探测", "Probe again")).on_click(move |app: &mut App| probe(app, machine.clone())) };
    let mut rows = Vec::new();
    let said = |words: &str| row().min_h(32.0).items_center().child(text(words.to_owned()).ty(BODY_SMALL).color(t_.text_tertiary));
    let shells = match (&error, &probed) {
        (Some(e), _) => said(e),
        (None, None) if probing => row(),
        (None, None) => said(t("没探测过", "Not probed yet")),
        (None, Some(p)) if p.shells.is_empty() => said(t("没有能用的", "None that can be used")),
        (None, Some(p)) => col().gap(6.0).py(7.0).children(p.shells.iter().map(|s| {
            let path = path_text_with(("machine-shell-path", shell_backend_label(s.backend)), s.path.clone(), MONO_SMALL, t_.text_tertiary, PathTextOptions { title: Some(String::new()), ..PathTextOptions::default() });
            row().gap(10.0).items_baseline().min_w(0.0).tooltip(s.path.clone()).child(text(shell_backend_label(s.backend)).ty(BODY_SMALL).nowrap().w(76.0).shrink0()).child(path.flex1())
        })),
    };
    if let Some(p) = &probed {
        rows.push(sheet_item(t("系统", "System"), text(machine_os_label(p.os)).ty(BODY_SMALL)));
    }
    rows.push(sheet_item("Shell", row().gap(8.0).items_start().child(shells.flex1().min_w(0.0)).child(again.key("machine-probe"))));
    // (chosen among what was found there)
    if let Some((chosen, on_change)) = agent_shell.filter(|_| !found.is_empty()) {
        rows.push(agent_shell_item(found, chosen, probing, on_change));
    }
    rows
}

/// The shell a machine's agent runs in, chosen among those `found` there.
pub(crate) fn agent_shell_item(found: Vec<ShellBackend>, chosen: Option<ShellBackend>, busy: bool, on_change: Rc<dyn Fn(&mut App, ShellBackend)>) -> E {
    let options: Vec<Arc<str>> = found.iter().map(|b| Arc::from(shell_backend_label(*b))).collect();
    let selected = chosen.and_then(|c| found.iter().position(|b| *b == c)).unwrap_or(0);
    let pick = select::<App>("machine-agent-shell", options, selected, move |app, i| {
        if let Some(v) = found.get(i) {
            on_change(app, *v);
        }
    });
    sheet_item(t("代理 shell", "Agent shell"), pick.disabled(busy).aria_label(t("代理 shell", "Agent shell")).tooltip(t("这台机器上的代理用它运行自己的脚本：远程文件工具与语言服务器。", "The shell this machine's agent runs its own scripts in: the remote file tools and language servers.")))
}

pub struct MachineSettingsProps {
    /// `None` is this computer.
    pub machine: Option<RunTarget>,
    pub ssh_machines: Vec<SshMachineConfig>,
    pub projects: usize,
    pub conversations: usize,
    /// The names of the instances that are on this SSH machine, of the app Korat is part of: it registered the machine for
    /// them, and it follows them. `None` is a machine registered here.
    pub instances: Option<Vec<String>>,
    /// Chosen in the window of a machine that has no form to save.
    pub on_set_agent_shell: Rc<dyn Fn(&mut App, ShellBackend)>,
    pub on_save_ssh_machine: Rc<dyn Fn(&mut App, SshMachineConfig)>,
    pub on_delete_ssh_machine: Rc<dyn Fn(&mut App, String)>,
    pub on_close: Rc<dyn Fn(&mut App)>,
}

/// The window.
pub fn machine_settings_dialog(app: &mut App, props: MachineSettingsProps) -> E {
    let MachineSettingsProps { machine, ssh_machines, projects, conversations, instances, on_set_agent_shell, on_save_ssh_machine, on_delete_ssh_machine, on_close } = props;
    let in_use = projects > 0 || conversations > 0;
    let usage_text = if in_use { tf("{projects} 个项目、{conversations} 个对话在这台机器上有工作区", "{projects} projects and {conversations} conversations have workspaces on this machine", &[("projects", &projects), ("conversations", &conversations)]) } else { t("还没有工作区在这台机器上", "No workspace is on this machine yet").to_owned() };
    let distro_name = match &machine {
        Some(RunTarget::Wsl { distro }) => Some(distro.clone()),
        _ => None,
    };
    let ssh = match &machine {
        Some(RunTarget::Ssh { machine_id }) => ssh_machines.iter().find(|m| &m.id == machine_id).cloned(),
        _ => None,
    };
    if let Some(machine) = ssh {
        let in_use_note = in_use.then_some(usage_text);
        return ssh_machine_window(app, SshWindow { machine, registered: ssh_machines, in_use_note, usage: (projects, conversations), instances, on_set_agent_shell, on_save: on_save_ssh_machine, on_delete: on_delete_ssh_machine, on_close });
    }
    let window_key = run_env_key(machine.as_ref());
    if just_opened(&format!("window:{window_key}")) {
        let s = dialog_state(app);
        let mount = s.mount + 1;
        *s = DialogState { mount, ..DialogState::default() };
        // Distributions are machine state, so they are enumerated live rather than stored.
        if distro_name.is_some() {
            app.invoke::<Vec<WslDistro>>("list_wsl_distros", json!({}), move |app, result| {
                let s = dialog_state(app);
                if s.mount == mount
                    && let Ok(list) = result
                {
                    s.distros = Some(list);
                }
            });
        }
    }
    let title = match &machine {
        None => t("本机", "This machine").to_owned(),
        Some(RunTarget::Wsl { distro }) => distro.clone(),
        Some(RunTarget::Ssh { .. }) => t("已删除的机器", "Deleted machine").to_owned(),
    };
    let distro = distro_name.as_ref().and_then(|name| dialog_state(app).distros.as_ref().and_then(|l| l.iter().find(|d| &d.name == name).cloned()));
    let kind = match &machine {
        None => t("本机", "This machine").to_owned(),
        Some(RunTarget::Wsl { .. }) => match &distro {
            Some(d) if d.is_default => tf("WSL {version} · 默认", "WSL {version} · default", &[("version", &d.version)]),
            Some(d) => tf("WSL {version}", "WSL {version}", &[("version", &d.version)]),
            None => "WSL".to_owned(),
        },
        Some(RunTarget::Ssh { .. }) => "SSH".to_owned(),
    };
    let shells = matches!(machine, None | Some(RunTarget::Wsl { .. })).then(|| {
        let chosen = {
            let probes = app.machine_shells().clone();
            effective_agent_shell(machine.as_ref(), &app.doc.assets.execution_environments, &probes)
        };
        let agent = matches!(machine, Some(RunTarget::Wsl { .. })).then(|| (chosen, on_set_agent_shell));
        machine_shells_section(app, machine.clone(), agent)
    });
    let fact = |name: &'static str, is: String| sheet_item(name, text(is).ty(BODY_SMALL));
    sheet("machine-settings", 480.0, title, move |a| on_close(a)).child((machine.is_some()).then(|| fact(t("类型", "Kind"), kind))).child([fact(t("工作区", "Workspaces"), usage_text)]).child(shells.into_iter().flatten()).build()
}
