//! An SSH machine's dialogs, as the app asks for one where it makes an instance: the hosts of ~/.ssh/config to pick from or
//! one typed, how `ssh` logs in under the advanced options, and what the machine is as soon as it was looked at, or the one
//! step its login still needs (its host key trusted, this computer's key let in with the password). The look is the app's
//! own ([`agent_client::ssh_machine`]).
//!
//! A machine one of the app's instances is on is registered by itself and follows the instance, so its window says what it is
//! and has nothing to type.

use agent_client::machine_shells::{effective_agent_shell, Endpoint, MachineShells, Reach, ShellBackend};
use agent_client::model::{RunTarget, SshMachineConfig};
use agent_client::prelude::*;
use agent_client::ssh_machine;
use agent_ui_common::sheet::sheet;

use crate::logic::codex_provider::create_id;
use crate::logic::workspace_env::{validate_ssh_machine, MAX_MACHINE_NAME_CHARS};
use crate::machine_dialogs::{agent_shell_item, just_opened};
use crate::widgets::*;

const WIDTH: f32 = 480.0;
const TILE_GAP: f32 = 8.0;
/// Three in a row.
const TILE_W: f32 = (WIDTH - 2.0 * SHEET_X - 2.0 * TILE_GAP) / 3.0 - 0.5;

/// What the open dialog holds. There is one at a time, and it starts over each time one opens.
#[derive(Default)]
struct Form {
    /// Counts the dialogs opened, so an answer still out when its dialog closes has nobody left to tell.
    mount: u64,
    hosts: Vec<String>,
    at: Endpoint,
    /// The ssh command as it is being typed; what it says is in `at`.
    command: Option<String>,
    name: String,
    advanced: bool,
    /// Counts the looks asked for: the answer to an older one is dropped.
    looks: u64,
    looking: bool,
    look: Option<Result<MachineShells, Reach>>,
    password: String,
    adding_key: bool,
    /// The key could not be let in.
    key_error: Option<String>,
    agent_shell: Option<ShellBackend>,
    asks_delete: bool,
}

fn form(app: &mut App) -> &mut Form {
    app.local::<Form>()
}

/// Starts over for `machine`, or one to add: what is known of it already, else a look at it.
fn open(app: &mut App, machine: Option<&SshMachineConfig>, registered: &[SshMachineConfig]) {
    let target = machine.map(|m| RunTarget::Ssh { machine_id: m.id.clone() });
    let probes = app.machine_shells().clone();
    let agent_shell = target.as_ref().and_then(|target| effective_agent_shell(Some(target), &app.doc.assets.execution_environments, &probes));
    let known = target.as_ref().and_then(|target| probes.get(&agent_client::workspaces::run_env_key(Some(target))).cloned());
    let hosts = if machine.is_none() { ssh_machine::hosts().into_iter().filter(|host| !registered.iter().any(|m| m.host.trim() == host)).collect() } else { Vec::new() };
    let s = form(app);
    *s = Form { mount: s.mount + 1, looks: s.looks + 1, hosts, at: machine.map(Endpoint::of_machine).unwrap_or_default(), name: machine.map(|m| m.name.clone()).unwrap_or_default(), agent_shell, look: known.map(Ok), ..Form::default() };
    if machine.is_some() && s.look.is_none() {
        look(app, false);
    }
}

/// Changes how the machine is reached: what was seen of it was of another.
fn change(app: &mut App, f: impl FnOnce(&mut Endpoint)) {
    let s = form(app);
    f(&mut s.at);
    (s.look, s.key_error, s.looking) = (None, None, false);
    s.password.clear();
    s.looks += 1;
}

fn look(app: &mut App, trust_new: bool) {
    let s = form(app);
    if s.at.host.trim().is_empty() || s.at.host.trim().starts_with('-') {
        return;
    }
    s.looks += 1;
    (s.looking, s.key_error) = (true, None);
    let (at, asked) = (s.at.clone(), s.looks);
    app.look_at_ssh_machine(at.clone(), trust_new, move |app, seen| {
        let s = form(app);
        if s.looks != asked {
            return;
        }
        s.looking = false;
        let ok = seen.is_ok();
        s.look = Some(seen);
        // One registered so has the answer kept.
        let same = app.doc.assets.execution_environments.ssh_machines.iter().find(|m| Endpoint::of_machine(m) == at).map(|m| m.id.clone());
        if let Some(machine_id) = same.filter(|_| ok) {
            app.probe_machine_shells(Some(RunTarget::Ssh { machine_id }), |_, _| {});
        }
    });
}

/// Leaving a field, or Return in it: looks, unless what is there was looked at.
fn look_typed(app: &mut App) {
    let s = form(app);
    s.command = None;
    if s.look.is_none() && !s.looking {
        look(app, false);
    }
}

/// Types a host and leaves the field, in the dialog that is open: for a picture of it.
pub fn type_host(app: &mut App, host: &str, advanced: bool) {
    let host = host.to_owned();
    change(app, move |at| at.host = host);
    form(app).advanced = advanced;
    look_typed(app);
}

fn add_key(app: &mut App) {
    let s = form(app);
    if s.password.is_empty() || s.adding_key {
        return;
    }
    (s.adding_key, s.key_error) = (true, None);
    let (at, password, mount) = (s.at.clone(), std::mem::take(&mut s.password), s.mount);
    app.add_ssh_key(at, password, move |app, added| {
        let s = form(app);
        if s.mount != mount {
            return;
        }
        s.adding_key = false;
        match added {
            Ok(()) => look(app, false),
            Err(e) => s.key_error = Some(e),
        }
    });
}

/// The name a machine goes by unless one is given: its host, with the account where another has that name.
fn default_name(at: &Endpoint, others: &[&SshMachineConfig]) -> String {
    let host = at.host.trim();
    let short = host.rsplit('@').next().unwrap_or(host);
    let name = if others.iter().any(|m| m.name == short) { host } else { short };
    name.chars().take(MAX_MACHINE_NAME_CHARS).collect()
}

// ---------------------------------------------------------------- what the machine is

fn problem(why: &Reach, host: &str) -> String {
    match why {
        Reach::HostKey => tf("第一次连 {host}：还没记下它的主机密钥", "First time to {host}: its host key is not known yet", &[("host", &host)]),
        Reach::Auth => tf("{host} 要密码登录", "{host} wants a password", &[("host", &host)]),
        Reach::BadHost(e) => tf("找不到主机 {host}（{e}）", "Cannot find the host {host} ({e})", &[("host", &host), ("e", e)]),
        Reach::Unreachable(e) => tf("连不上 {host}：{e}", "Cannot reach {host}: {e}", &[("host", &host), ("e", e)]),
        Reach::Other(e) => e.clone(),
    }
}

fn line(name: &'static str, color: Color, words: String) -> E {
    row().w_full().min_h(28.0).gap(8.0).items_center().child(icon(name, 15.0).color(color)).child(text(words).ty(BODY_SMALL).color(theme().text_primary).flex1().min_w(0.0).selectable())
}

/// How the look went, once it has: what the machine is, or what its login needs. The dialogs have it last, and room for it
/// ([`Sheet::steady`](agent_ui_common::sheet::Sheet::steady)): a look starts as a field is left, which is as a button is pressed, and the
/// button must not move from under it.
fn seen(app: &mut App) -> Option<E> {
    let t_ = theme();
    let s = form(app);
    let host = s.at.host.trim().to_owned();
    let looking = s.looking;
    let again = || icon_button::<App>("RefreshCw", t("重新探测", "Probe again")).key("machine-probe").disabled(looking).on_click(|app: &mut App| look(app, false));
    let is = match s.look.as_ref()? {
        Ok(shells) if shells.shells.is_empty() => line("TriangleAlert", t_.caution, format!("{} · {}", shells.words(), t("没有能用的 shell", "no shell that can be used"))).child(again()),
        Ok(shells) => line("CircleCheck", t_.success, shells.words()).child(again()),
        Err(why @ Reach::HostKey) => {
            let trust = accent_button::<App>(t("信任这台机器", "Trust this machine")).key("ssh-trust").disabled(looking).on_click(|app: &mut App| look(app, true));
            line("TriangleAlert", t_.caution, problem(why, &host)).child(trust)
        }
        Err(why @ Reach::Auth) => {
            let password = field::<App>("ssh-password", s.password.clone())
                .placeholder(t("密码（只用这一次，不保存）", "Password (used once, never saved)"))
                .obscure(true)
                .on_change(|app, v| {
                    let s = form(app);
                    (s.password, s.key_error) = (v, None);
                })
                .on_submit(|app, _| add_key(app))
                .build()
                .aria_label(t("密码", "Password"));
            let can = !s.password.is_empty() && !s.adding_key && !looking;
            let let_in = accent_button::<App>(t("设置免密登录", "Set up a key")).key("ssh-add-key").disabled(!can).on_click(add_key);
            let help = line("TriangleAlert", t_.caution, problem(why, &host));
            let row_ = row().w_full().gap(8.0).items_center().child(password.flex1().min_w(0.0)).child(if s.adding_key { row().size(28.0, 28.0).center().child(spinner(14.0)) } else { let_in });
            toast_while("ssh-key-error", s.key_error.as_deref());
            col().w_full().gap(6.0).child(help).child(row_)
        }
        Err(why) => line("CircleAlert", t_.critical, problem(why, &host)).child(again()),
    };
    Some(is.key("ssh-seen").arrives())
}

/// What is looked at, turning at its end while it is.
fn looked_at(app: &mut App, what: E) -> E {
    let mark = form(app).looking.then(|| div().absolute().right(9.0).top(9.0).pass_through().child(spinner(14.0)));
    div().w_full().child(what).child(mark)
}

/// The shells the last look found.
fn found(app: &mut App) -> Vec<ShellBackend> {
    match &form(app).look {
        Some(Ok(shells)) => shells.shells.iter().map(|shell| shell.backend).collect(),
        _ => Vec::new(),
    }
}

// ---------------------------------------------------------------- how it is reached

fn tile(host: &str, on: bool) -> E {
    let t_ = theme();
    let (key, picked) = (("ssh-host", host.to_owned()), host.to_owned());
    row()
        .key(key)
        .w(TILE_W)
        .h(36.0)
        .px(10.0)
        .gap(8.0)
        .items_center()
        .radius(8.0)
        .bg(if on { t_.accent.fade(0.16) } else { t_.control_fill })
        .border(if on { t_.accent.fade(0.7) } else { t_.card_stroke })
        .when(!on, |e| e.hover_bg(t_.control_fill_hover))
        .role(Role::RadioButton)
        .aria_checked(on)
        .tooltip(host.to_owned())
        .child(icon("Server", 14.0).color(if on { t_.accent } else { t_.text_secondary }))
        .child(text(host.to_owned()).ty(CAPTION).color(t_.text_primary).ellipsis().flex1().min_w(0.0))
        .on_click(move |app: &mut App| {
            let host = picked.clone();
            change(app, move |at| *at = Endpoint { host, ..Endpoint::default() });
            look(app, false);
        })
}

fn host_field(at: &Endpoint) -> E {
    field::<App>(("ssh", "host"), at.host.clone())
        .placeholder("user@host")
        .on_change(|app, v| change(app, move |at| at.host = v))
        .on_submit(|app, _| look_typed(app))
        .on_blur(|app, _| look_typed(app))
        .build()
        .aria_label(t("主机", "Host"))
}

/// A path under this user's home as `~/…`.
fn tilde(path: &std::path::Path) -> String {
    let home = std::env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" }).map(std::path::PathBuf::from).unwrap_or_default();
    match path.strip_prefix(&home) {
        Ok(rest) if !home.as_os_str().is_empty() => format!("~/{}", rest.display()),
        _ => path.display().to_string(),
    }
}

fn pick_key(app: &mut App) {
    let home = std::env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" }).map(std::path::PathBuf::from).unwrap_or_default();
    let mut dialog = rfd::FileDialog::new();
    let start = home.join(".ssh");
    if start.is_dir() {
        dialog = dialog.set_directory(start);
    }
    if let Some(path) = dialog.pick_file() {
        change(app, move |at| at.identity_file = tilde(&path));
        look(app, false);
        repaint();
    }
}

/// The advanced options, as words that show or hide them.
fn advanced(app: &mut App, name_shown: String) -> Vec<E> {
    let s = form(app);
    let on = s.advanced;
    let words = text(t("高级选项", "Advanced options")).key("ssh-advanced").ty(CAPTION).color(theme().accent).role(Role::Button).aria_expanded(on).on_click(|app: &mut App| {
        let s = form(app);
        s.advanced = !s.advanced;
    });
    let mut rows = vec![row().w_full().child(words)];
    if on {
        let name = field::<App>(("ssh", "name"), s.name.clone()).placeholder(name_shown).on_change(|app, v| {
            let s = form(app);
            s.name = v;
        });
        let key = field::<App>(("ssh", "identity"), s.at.identity_file.clone()).placeholder(t("默认", "Default")).on_change(|app, v| change(app, move |at| at.identity_file = v)).on_submit(|app, _| look_typed(app)).on_blur(|app, _| look_typed(app));
        let pick = icon_button::<App>("FolderOpen", t("选择密钥…", "Choose a key…")).key("ssh-pick-key").on_click(pick_key);
        let command = field::<App>(("ssh", "command"), s.command.clone().unwrap_or_else(|| s.at.command()))
            .placeholder("ssh -p 2222 user@host")
            .on_change(|app, v| {
                let at = Endpoint::of_command(&v);
                change(app, move |a| *a = at);
                form(app).command = Some(v);
            })
            .on_submit(|app, _| look_typed(app))
            .on_blur(|app, _| look_typed(app));
        rows.push(sheet_item(t("名称", "Name"), name.build().aria_label(t("名称", "Name"))));
        rows.push(sheet_item(t("密钥位置", "Key"), row().w_full().gap(6.0).items_center().child(key.build().aria_label(t("密钥位置", "Key")).flex1().min_w(0.0)).child(pick)));
        rows.push(sheet_item(t("ssh 命令", "ssh command"), command.build().aria_label(t("ssh 命令", "ssh command"))));
    }
    rows
}

// ---------------------------------------------------------------- the dialogs

/// What the form says as a machine to register, `was` as it is changed; refused in words.
fn record(app: &mut App, was: Option<&SshMachineConfig>, registered: &[SshMachineConfig]) -> Result<SshMachineConfig, String> {
    let others: Vec<&SshMachineConfig> = registered.iter().filter(|m| was.is_none_or(|was| was.id != m.id)).collect();
    let s = form(app);
    let at = Endpoint { host: s.at.host.trim().to_owned(), identity_file: s.at.identity_file.trim().to_owned(), ..s.at.clone() };
    if let Some(same) = others.iter().find(|m| Endpoint::of_machine(m).place() == at.place()) {
        // (added again, it is the one there is)
        return if was.is_none() { Ok((*same).clone()) } else { Err(tf("“{name}”就是这台机器", "“{name}” is this machine already", &[("name", &same.name)])) };
    }
    let name = if s.name.trim().is_empty() { default_name(&at, &others) } else { s.name.trim().to_owned() };
    validate_ssh_machine(&name, &at, was.is_none(), registered.len())?;
    let now = chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Millis, true);
    // (the host's own shell type isn't reachable from here: a choice made crosses as it is written)
    let agent_shell = s.agent_shell.and_then(|b| serde_json::to_value(b).ok()).and_then(|b| serde_json::from_value(b).ok()).or_else(|| was.and_then(|m| m.agent_shell.clone()));
    let mut machine = was.cloned().unwrap_or_else(|| SshMachineConfig { id: create_id("sshm"), created_at: now.clone(), ..SshMachineConfig::default() });
    (machine.name, machine.host, machine.port, machine.identity_file, machine.options, machine.updated_at) = (name, at.host, at.port, at.identity_file, at.options, now);
    machine.agent_shell = agent_shell;
    Ok(machine)
}

fn save_button(words: &'static str, can: bool, was: Option<SshMachineConfig>, registered: Vec<SshMachineConfig>, on_save: Rc<dyn Fn(&mut App, SshMachineConfig)>) -> E {
    accent_button::<App>(words).key("ssh-save").disabled(!can).on_click(move |app: &mut App| match record(app, was.as_ref(), &registered) {
        Ok(machine) => on_save(app, machine),
        Err(e) => toast_error(e),
    })
}

/// The dialog that registers a machine.
pub fn add_ssh_machine_dialog(app: &mut App, registered: &[SshMachineConfig], on_save: Rc<dyn Fn(&mut App, SshMachineConfig)>, on_close: Rc<dyn Fn(&mut App)>) -> E {
    if just_opened("new") {
        open(app, None, registered);
    }
    let s = form(app);
    let (at, hosts) = (s.at.clone(), s.hosts.clone());
    // (with a line or two of answer)
    let height = 232.0 + 44.0 * hosts.len().div_ceil(3) as f32;
    let tiles = (!hosts.is_empty()).then(|| row().w_full().gap(TILE_GAP).wrap().children(hosts.iter().map(|host| tile(host, at.host.trim() == host))));
    let can = !at.host.trim().is_empty();
    let name = if can { default_name(&at, &registered.iter().collect::<Vec<_>>()) } else { String::new() };
    let rows = advanced(app, name);
    let state = seen(app);
    let host = looked_at(app, host_field(&at));
    let cancel = on_close.clone();
    let foot = vec![button::<App>(t("取消", "Cancel")).key("ssh-cancel").on_click(move |a: &mut App| cancel(a)), save_button(t("添加", "Add"), can, None, registered.to_vec(), on_save)];
    sheet("ssh-machine", WIDTH, t("添加 SSH 机器", "Add SSH machine"), move |a| on_close(a)).child(tiles).child([host]).child(rows).child(state).foot(foot).steady(height).build()
}

pub(crate) struct SshWindow {
    pub machine: SshMachineConfig,
    pub registered: Vec<SshMachineConfig>,
    /// What still uses the machine, in words, and how many projects and conversations do.
    pub in_use_note: Option<String>,
    pub usage: (usize, usize),
    pub instances: Option<Vec<String>>,
    pub on_set_agent_shell: Rc<dyn Fn(&mut App, ShellBackend)>,
    pub on_save: Rc<dyn Fn(&mut App, SshMachineConfig)>,
    pub on_delete: Rc<dyn Fn(&mut App, String)>,
    pub on_close: Rc<dyn Fn(&mut App)>,
}

/// A registered machine's window.
pub(crate) fn ssh_machine_window(app: &mut App, w: SshWindow) -> E {
    let SshWindow { machine, registered, in_use_note, usage, instances, on_set_agent_shell, on_save, on_delete, on_close } = w;
    if just_opened(&machine.id) {
        open(app, Some(&machine), &registered);
    }
    if form(app).asks_delete {
        return delete_dialog(&machine, in_use_note.is_some(), usage, on_delete, on_close);
    }
    let device = seen(app).map(|is| sheet_item(t("设备", "Machine"), is));
    let found = found(app);
    let looking = form(app).looking;
    // (what its agent runs in: once it is known what there is)
    let shell = |chosen, pick| (!found.is_empty()).then(|| agent_shell_item(found, chosen, looking, pick).key("ssh-agent-shell").arrives());
    if let Some(instances) = instances {
        let at = Endpoint::of_machine(&machine);
        let plain = at.identity_file.is_empty() && at.option_words().is_empty();
        let host = text(if plain { at.host.clone() } else { at.command() }).ty(BODY_SMALL).selectable();
        let probes = app.machine_shells().clone();
        let chosen = effective_agent_shell(Some(&RunTarget::Ssh { machine_id: machine.id.clone() }), &app.doc.assets.execution_environments, &probes);
        let mut dialog = sheet("ssh-machine", WIDTH, machine.name.clone(), move |a| on_close(a)).steady(258.0).child([sheet_item(t("主机", "Host"), looked_at(app, host))]);
        if !instances.is_empty() {
            dialog = dialog.child([sheet_item(t("实例", "Instances"), text(instances.join(t("、", ", "))).ty(BODY_SMALL))]);
        }
        return dialog.child(device).child(shell(chosen, on_set_agent_shell)).build();
    }
    let s = form(app);
    let (at, chosen) = (s.at.clone(), s.agent_shell);
    let host = sheet_item(t("主机", "Host"), looked_at(app, host_field(&at)));
    let pick: Rc<dyn Fn(&mut App, ShellBackend)> = Rc::new(|app: &mut App, v| form(app).agent_shell = Some(v));
    let shell = shell(chosen, pick);
    let others: Vec<&SshMachineConfig> = registered.iter().filter(|m| m.id != machine.id).collect();
    let rows = advanced(app, default_name(&at, &others));
    let (cancel, saved) = (on_close.clone(), on_close.clone());
    let on_save: Rc<dyn Fn(&mut App, SshMachineConfig)> = Rc::new(move |app, machine| {
        on_save(app, machine);
        saved(app);
    });
    let delete = subtle_button::<App>(t("删除", "Delete")).key("ssh-delete").h(32.0).when(in_use_note.is_some(), |e| e.tooltip(in_use_note.clone().unwrap_or_default())).on_click(|app: &mut App| form(app).asks_delete = true);
    let foot = vec![button::<App>(t("取消", "Cancel")).key("ssh-cancel").on_click(move |a: &mut App| cancel(a)), save_button(t("保存", "Save"), !at.host.trim().is_empty(), Some(machine.clone()), registered.clone(), on_save)];
    sheet("ssh-machine", WIDTH, machine.name.clone(), move |a| on_close(a)).child([host]).child(rows).child(device).child(shell).foot_start([delete]).foot(foot).steady(290.0).build()
}

fn delete_dialog(machine: &SshMachineConfig, in_use: bool, (projects, conversations): (usize, usize), on_delete: Rc<dyn Fn(&mut App, String)>, on_close: Rc<dyn Fn(&mut App)>) -> E {
    let id = machine.id.clone();
    let keep = |app: &mut App| form(app).asks_delete = false;
    let yes = danger_button::<App>(t("删除", "Delete")).key("ssh-delete-confirm").on_click(move |app: &mut App| {
        form(app).asks_delete = false;
        on_delete(app, id.clone());
        on_close(app);
    });
    let foot = vec![button::<App>(t("取消", "Cancel")).key("ssh-delete-cancel").on_click(keep), yes];
    let copy = if in_use {
        tf(
            "{projects} 个项目、{conversations} 个对话仍在使用这台机器。删除后，它们在这台机器上的工作区（包括项目的第一个工作区）都会显示「已删除的机器」并停止工作，直到在「编辑项目…」里或重新附加时为它们重新选择机器和目录；这些工作区的环境变量和沙箱设置也会一并删除。",
            "{projects} projects and {conversations} conversations still use this machine. Their workspaces on it, a project's first workspace included, will show Deleted machine and stop working until a machine and directory are chosen for them again in Edit project… or by attaching them again; those workspaces' environment variables and sandbox settings are deleted too.",
            &[("projects", &projects), ("conversations", &conversations)],
        )
    } else {
        t("没有项目或对话在使用这台机器。", "No project or conversation uses this machine.").to_owned()
    };
    sheet("ssh-delete", 420.0, tf("删除 SSH 机器“{name}”？", "Delete SSH machine “{name}”?", &[("name", &machine.name)]), keep).child([sheet_words(copy)]).foot(foot).build()
}
