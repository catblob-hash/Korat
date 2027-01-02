//! Making an instance, in three steps: the machine (this computer or an SSH host, looked at as soon as it is picked;
//! what it needs first, trusting its host key or a key instead of a password, is offered right there; the system and
//! the devices found on it in one line; the ssh key and the whole ssh command under Advanced options), the backend (a version of
//! the release index, the newest stable one unless another is picked; its kernel library, by architecture then
//! version, the newest one for the machine's GPU unless another is picked; the folder it is installed in), then an
//! overview under the name ("host · device" until another is typed). An instance there is has its details in the same
//! dialog (`details`). Every package comes from the release index, and every instance gets a backend of its own
//! installed for it (deleting the instance deletes it): nothing is shared with another instance, so nothing is offered
//! as installed already. The dialog keeps one height: what does not fit scrolls between the steps and the buttons.

use std::rc::Rc;

use super::el::*;
use fluent::theme::*;

use crate::app::{App, Dialog};
use crate::conn::{ConnSettings, Mode};
use crate::machine::{self, Browse, PathFor, Probe, Reach, Setup, Source};
use crate::releases::{self, Offer};

use super::widgets::{E, cascade_select, prow, spinner, tool};

const WIDTH: f32 = 540.0;
/// The new-instance dialog's height (less when the window is smaller).
const HEIGHT: f32 = 480.0;
const PAD: f32 = 20.0;
const STEPS: [&str; 3] = ["机器", "服务端", "总览"];

/// The steps a new instance goes through: with no engine there is no backend to choose.
fn steps(d: &ConnSettings) -> &'static [u8] {
    if d.engine() { &[0, 1, 2] } else { &[0, 2] }
}

fn fresh_setup(app: &mut App) {
    let generation = app.setup.generation + 1;
    // (the index read at start; asked for again when the dialog looks at a machine and has none)
    let releases = app.releases.clone().filter(|r| r.is_ok());
    let instance = app.editing.and_then(|_| app.draft.as_ref().map(|d| d.name.clone()));
    app.setup = Setup { generation, hosts: korat_parts::ssh::hosts(), releases, instance, ..Setup::default() };
}

/// The dialog for a new instance.
pub fn open_new(app: &mut App) {
    app.editing = None;
    app.draft = Some(ConnSettings::default());
    app.draft_name = String::new();
    app.dialog = Some(Dialog::Instance);
    fresh_setup(app);
    repaint();
}

/// The dialog of an instance's details (it looks at the instance's machine right away).
pub fn open_details(app: &mut App, id: u64) {
    let Some(inst) = app.instance(id).cloned() else {
        return;
    };
    app.editing = Some(id);
    app.draft = Some(inst.conn);
    app.draft_name = inst.name;
    app.dialog = Some(Dialog::Instance);
    fresh_setup(app);
    if app.draft.as_ref().is_some_and(ConnSettings::has_backend) {
        machine::look(app, false);
    }
    repaint();
}

pub fn close(app: &mut App) {
    app.dialog = None;
    app.draft = None;
    app.editing = None;
    app.setup.generation += 1;
    app.setup.busy = false;
    repaint();
}

/// A change to how the machine is reached: what was found out about the old one no longer holds.
fn forget_machine(app: &mut App) {
    app.setup.generation += 1;
    app.setup.probe = None;
    app.setup.busy = false;
    app.setup.error = None;
    app.setup.note = None;
    app.setup.pick_new = None;
}

/// Machine `host` (an SSH host, filled into the host field; "" with `Mode::Local`: this computer), looked at; none
/// at all with `Mode::NoEngine`.
fn pick_machine(app: &mut App, mode: Mode, host: String) {
    app.setup.typed = host.clone();
    if let Some(d) = app.draft.as_mut() {
        d.mode = mode;
        d.host = host;
    }
    forget_machine(app);
    if mode != Mode::NoEngine {
        machine::look(app, false);
    }
    repaint();
}

/// The name a new instance has until one is typed.
fn default_name(app: &App, d: &ConnSettings) -> String {
    if d.engine() { app.setup.default_name(d) } else { crate::instances::fresh_name(app) }
}

pub fn go(app: &mut App, step: u8) {
    if step == 2 && !app.setup.name_edited {
        if let Some(d) = app.draft.clone() {
            app.setup.new_name = default_name(app, &d);
        }
    }
    app.setup.step = step;
    app.setup.error = None;
    app.setup.note = None;
    repaint();
}

/// A field of how the machine is reached: a change forgets what was found there, leaving the field looks again.
fn draft_field(key: &'static str, value: &str, placeholder: &str, set: impl Fn(&mut ConnSettings, String) + 'static) -> E {
    let relook = |app: &mut App| {
        let host = app.draft.as_ref().is_some_and(|d| d.mode == Mode::Local || !d.host.trim().is_empty());
        if host && app.setup.probe.is_none() && !app.setup.busy {
            machine::look(app, false);
        }
    };
    field::<App>(("korat-conn", key), value.to_owned())
        .ph(placeholder.to_owned())
        .ty(CAPTION)
        .on_change(move |app, v| {
            if let Some(d) = app.draft.as_mut() {
                set(d, v);
            }
            forget_machine(app);
            repaint();
        })
        .on_submit(move |app, _| relook(app))
        .on_blur(move |app, _| relook(app))
        .build()
}

/// The primary action as an icon.
fn accent_icon(key: &'static str, name: &'static str, tip: &str, enabled: bool, act: impl Fn(&mut App) + 'static) -> E {
    let t = theme();
    let b = accent_button("").key(key).w(36.0).px(0.0).tip(tip.to_owned()).child(icon(name, 16.0).color(t.text_on_accent));
    if enabled { b.on_click(act) } else { b.disabled(true) }
}

/// The dialog's own action: its icon turns while the machine is worked on.
fn go_icon(app: &App, key: &'static str, name: &'static str, tip: &str, enabled: bool, act: impl Fn(&mut App) + 'static) -> E {
    if app.setup.busy && app.setup.probe.is_some() {
        return accent_button("").key(key).w(36.0).px(0.0).tip(tip.to_owned()).child(spinner(16.0)).disabled(true);
    }
    accent_icon(key, name, tip, enabled, act)
}

/// A plain action as an icon.
pub(super) fn plain_icon(key: impl std::hash::Hash, name: &'static str, tip: &str, enabled: bool, act: impl Fn(&mut App) + 'static) -> E {
    let t = theme();
    let b = button("").key(key).w(36.0).px(0.0).tip(tip.to_owned()).child(icon(name, 16.0).color(t.text_primary));
    if enabled { b.on_click(act) } else { b.disabled(true) }
}

/// The dialog's size, whatever is in it: a new instance's, or the details of one.
fn size(app: &App) -> (f32, f32) {
    if app.editing.is_some() { (super::details::WIDTH, super::details::height()) } else { (WIDTH, HEIGHT.min(window_size().1 - 60.0)) }
}

pub fn instance_dialog(app: &mut App) -> E {
    let d = app.draft.clone().unwrap_or_default();
    let body = if app.setup.browse.is_some() {
        browse_body(app, &d)
    } else if app.editing.is_none() {
        new_body(app, &d)
    } else {
        super::details::body(app)
    };
    super::widgets::sheet(size(app).0, body, Some(Rc::new(|app: &mut App| if app.setup.browse.is_some() { close_browse(app) } else { close(app) })))
}

fn header(title: String, steps: Option<E>) -> E {
    let t = theme();
    let mut r = row().w_full().gap(12.0).items_center().child(text(title).ty(SUBTITLE).color(t.text_primary).flex1().min_w(0.0).ellipsis());
    if let Some(s) = steps {
        r = r.child(s);
    }
    r.child(tool("korat-conn-close", "X", "关闭", 28.0, 14.0).on_click(close))
}

/// 1 Machine — 2 Backend — 3 Summary; a step done can be gone back to.
fn step_marks(app: &App, steps: &'static [u8]) -> E {
    let t = theme();
    let at = steps.iter().position(|s| *s == app.setup.step).unwrap_or(0);
    let idle = !app.setup.busy;
    let mut r = row().gap(6.0).items_center();
    for (i, &step) in steps.iter().enumerate() {
        let name = STEPS[step as usize];
        if i > 0 {
            r = r.child(div().w(14.0).h(1.0).bg(if i <= at { t.accent.fade(0.6) } else { t.divider }));
        }
        let (done, cur) = (i < at, i == at);
        let mark = row().size(18.0, 18.0).radius(9.0).center().when(done || cur, |e| e.bg(t.accent)).when(!done && !cur, |e| e.border(t.control_strong_stroke)).child(if done {
            icon("Check", 11.0).color(t.text_on_accent)
        } else {
            text((i + 1).to_string()).ty(FINE).color(if cur { t.text_on_accent } else { t.text_tertiary })
        });
        let mut item = row().key(("korat-step", i)).gap(5.0).items_center().child(mark).child(text(name).ty(CAPTION).color(if cur { t.text_primary } else { t.text_tertiary }));
        if done && idle {
            item = item.role(Role::Button).on_click(move |app: &mut App| go(app, step));
        }
        r = r.child(item);
    }
    r
}

/// The steps on top and the buttons at the bottom stay; what is between scrolls, its bar in the right margin.
fn new_body(app: &mut App, d: &ConnSettings) -> E {
    let step = app.setup.step;
    let steps = steps(d);
    let at = steps.iter().position(|s| *s == step).unwrap_or(0);
    let (before, after) = (at.checked_sub(1).map(|k| steps[k]), steps.get(at + 1).copied());
    let head = header("新建实例".into(), Some(step_marks(app, steps))).px(PAD).pt(PAD).pb(14.0).shrink0();
    let (page, ready) = match step {
        0 => machine_step(app, d),
        1 => backend_step(app),
        _ => overview_step(app, d),
    };
    let middle = col().key(("korat-conn-page", step)).w_full().flex1().min_h(0.0).scroll_y().child(col().w_full().px(PAD).py(2.0).gap(14.0).child(page).child(work_state(app)));
    let idle = !app.setup.busy;
    let mut foot = row().w_full().gap(8.0).items_center().justify_end().px(PAD).pt(14.0).pb(PAD).shrink0();
    if let Some(s) = before {
        foot = foot.child(plain_icon("korat-conn-back", "ArrowLeft", "上一步", idle, move |app| go(app, s)));
    }
    foot = match after {
        Some(s) => foot.child(accent_icon("korat-conn-next", "ArrowRight", "下一步", ready && idle, move |app| go(app, s))),
        None => foot.child(go_icon(app, "korat-conn-create", "Check", "创建", ready && idle, machine::create)),
    };
    col().w_full().h(HEIGHT.min(window_size().1 - 60.0)).child(head).child(middle).child(foot)
}

/// Advanced options as words, no box: a click shows the machine's advanced options below it, another hides them.
fn advanced_toggle(app: &App) -> E {
    let t = theme();
    let on = app.setup.advanced;
    let words = text("高级选项").key("korat-conn-advanced").ty(CAPTION).color(t.accent).role(Role::Button).aria_expanded(on).on_click(move |app: &mut App| {
        app.setup.advanced = !app.setup.advanced;
        repaint();
    });
    row().w_full().child(words)
}

/// How much of a package has moved, and how the last piece of work went.
pub(super) fn work_state(app: &App) -> E {
    let t = theme();
    let s = &app.setup;
    let mut c = col().w_full().gap(8.0);
    if let Some((sent, total)) = s.progress.filter(|_| s.busy) {
        let mb = |b: u64| b as f64 / 1048576.0;
        let f = if total > 0 { sent as f32 / total as f32 } else { 0.0 };
        let bar = div().flex1().h(4.0).radius(2.0).bg(t.control_fill).child(div().w_pct(f * 100.0).h_full().radius(2.0).bg(t.accent).slides());
        c = c.child(row().w_full().gap(10.0).items_center().child(bar).child(text(format!("{:.0} / {:.0} MB", mb(sent), mb(total))).ty(FINE).color(t.text_tertiary).nowrap()));
    }
    toast_while("korat-setup-error", s.error.as_deref());
    c
}

/// Something about the machine that is good to know, on a line of its own.
fn remark(words: String) -> E {
    let t = theme();
    row().w_full().gap(8.0).items_start().child(icon("Info", 14.0).color(t.text_tertiary).mt(1.0).shrink0()).child(text(words).ty(CAPTION).color(t.text_secondary).flex1().min_w(0.0).selectable())
}

// ---------------------------------------------------------------- 1 the machine

const TILE_GAP: f32 = 8.0;
const TILE_W: f32 = (WIDTH - 2.0 * PAD - 2.0 * TILE_GAP) / 3.0 - 0.5;

fn tile(key: &str, ic: &'static str, name: String, on: bool, looking: bool, pick: impl Fn(&mut App) + 'static) -> E {
    let t = theme();
    row()
        .key(("korat-machine", key))
        .w(TILE_W)
        .h(36.0)
        .px(10.0)
        .gap(8.0)
        .items_center()
        .radius(8.0)
        .bg(if on { t.accent.fade(0.16) } else { t.control_fill })
        .border(if on { t.accent.fade(0.7) } else { t.card_stroke })
        .when(!on, |e| e.hover_bg(t.control_fill_hover))
        .role(Role::RadioButton)
        .aria_checked(on)
        .tip(name.clone())
        .child(if looking { spinner(14.0) } else { icon(ic, 14.0).color(if on { t.accent } else { t.text_secondary }) })
        .child(text(name).ty(CAPTION).color(t.text_primary).ellipsis().flex1().min_w(0.0))
        .on_click(pick)
}

/// Looks at the machine typed in, unless it was looked at already (leaving the field, or Return).
fn look_typed(app: &mut App) {
    let host = app.setup.typed.trim().to_owned();
    let seen = app.setup.probed.as_ref().is_some_and(|p| p.host.trim() == host) && app.setup.probe.is_some();
    if !host.is_empty() && !seen && !app.setup.busy {
        machine::look(app, false);
    }
}

/// The machines to pick from (this computer when it can run the backend, the hosts of ~/.ssh/config, one typed in),
/// and what the one picked is; whether it can go on.
fn machine_step(app: &mut App, d: &ConnSettings) -> (E, bool) {
    let t = theme();
    let looking = app.setup.busy && app.setup.probe.is_none();
    let mut grid = row().w_full().gap(TILE_GAP).wrap();
    if cfg!(any(target_os = "linux", windows)) {
        let on = d.mode == Mode::Local;
        grid = grid.child(tile("local", "Monitor", "这台电脑".into(), on, on && looking, |app| pick_machine(app, Mode::Local, String::new())));
    }
    let hosts = app.setup.hosts.clone();
    for h in hosts {
        let on = d.mode == Mode::Ssh && d.host.trim() == h;
        let name = h.clone();
        grid = grid.child(tile(&h, "Server", h.clone(), on, on && looking, move |app| pick_machine(app, Mode::Ssh, name.clone())));
    }
    grid = grid.child(tile("none", "Workflow", "无引擎".into(), !d.engine(), false, |app| pick_machine(app, Mode::NoEngine, String::new())));
    let typed = field::<App>(("korat-conn", "host"), app.setup.typed.clone())
        .ph("user@host")
        .ty(CAPTION)
        .on_change(|app, v| {
            app.setup.typed = v.clone();
            if let Some(d) = app.draft.as_mut() {
                d.mode = Mode::Ssh;
                d.host = v;
            }
            forget_machine(app);
            repaint();
        })
        .on_submit(|app, _| look_typed(app))
        .on_blur(|app, _| look_typed(app))
        .build();
    let mut c = col().w_full().gap(10.0).child(grid).child(typed);
    if d.mode == Mode::Ssh {
        c = c.child(advanced_toggle(app));
        if app.setup.advanced {
            c = c.child(ssh_advanced(app, d));
        }
    }
    let mut ready = !d.engine();
    match app.setup.probe.clone() {
        None => {}
        Some(Err(reach)) => c = c.child(reach_help(app, reach, d)),
        Some(Ok(probe)) => {
            let problems = probe.problems();
            let idle = !app.setup.busy;
            let relook = tool("korat-relook", "RefreshCw", "重新检测", 24.0, 13.0);
            let relook = if idle { relook.on_click(|app: &mut App| machine::look(app, false)) } else { relook };
            let (ic, color) = if problems.is_empty() { ("CircleCheck", t.success) } else { ("TriangleAlert", t.caution) };
            c = c.child(row().w_full().gap(8.0).items_center().child(icon(ic, 15.0).color(color)).child(text(probe.summary()).ty(CAPTION).color(t.text_primary).flex1().min_w(0.0).selectable()).child(relook));
            for pr in problems {
                c = c.child(remark(pr));
            }
            ready = probe.hosts();
        }
    }
    (c, ready)
}

/// What to do when the login itself failed, as one action.
pub(super) fn reach_help(app: &App, reach: Reach, d: &ConnSettings) -> E {
    let idle = !app.setup.busy;
    let host = d.host.trim().to_owned();
    let words = reach.words(&host);
    // (these two are asked about in place; anything else is a failure, and what is left of it here is the way to try again)
    let asks = matches!(reach, Reach::HostKey | Reach::Auth);
    toast_while("korat-reach-error", (!asks).then_some(words.as_str()));
    let words = remark(words);
    match reach {
        Reach::HostKey => row().w_full().gap(8.0).items_center().child(div().flex1().min_w(0.0).child(words)).child(accent_icon("korat-trust", "ShieldCheck", "信任这台机器", idle, |app| machine::look(app, true))),
        Reach::Auth => {
            let pw = field::<App>("korat-conn-password", app.setup.password.clone())
                .ph("密码（仅用一次，不保存）")
                .ty(CAPTION)
                .obscure(true)
                .on_change(|app, v| app.setup.password = v)
                .on_submit(|app, _| {
                    if !app.setup.password.is_empty() {
                        machine::add_key(app);
                    }
                })
                .build();
            let can = idle && !app.setup.password.is_empty();
            col().w_full().gap(8.0).child(words).child(row().w_full().gap(8.0).items_center().child(div().flex1().min_w(0.0).child(pw)).child(accent_icon("korat-add-key", "KeyRound", "设置免密登录", can, machine::add_key)))
        }
        _ => row().child(plain_icon("korat-retry", "RefreshCw", "重试", idle, |app| machine::look(app, false))),
    }
}

// ---------------------------------------------------------------- 2 the backend

/// The release index's versions for the machine, as (version, "0.5.0 · 稳定版").
fn version_choices(offers: &[Offer]) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = offers.iter().map(|o| (o.version().to_owned(), o.label())).collect();
    out.sort_by(|a, b| releases::version_key(&b.0).cmp(&releases::version_key(&a.0)));
    out
}

/// A dropdown of versions: `versions` as (value, label), the selected one by value.
pub(super) fn version_select(key: &'static str, versions: &[(String, String)], selected: &str, on_pick: impl Fn(&mut App, String) + 'static) -> E {
    let labels: Vec<std::sync::Arc<str>> = versions.iter().map(|(_, l)| l.as_str().into()).collect();
    let at = versions.iter().position(|(v, _)| v == selected).unwrap_or(0);
    let list: Vec<String> = versions.iter().map(|(v, _)| v.clone()).collect();
    select(key, labels, at, move |app: &mut App, i| {
        if let Some(v) = list.get(i) {
            on_pick(app, v.clone());
        }
        repaint();
    })
}

/// The release index as it stands, when it is not simply there or on its way: failed (with retry), nothing for this machine.
fn index_state(app: &App, probe: &Probe, offers: &[Offer]) -> Option<E> {
    toast_while("korat-index-error", app.setup.releases.as_ref().and_then(|r| r.as_ref().err()).map(String::as_str));
    match &app.setup.releases {
        None if app.setup.releases_busy || app.demo => None,
        None | Some(Err(_)) => Some(row().child(plain_icon("korat-load-index", "RefreshCw", "读取版本列表", !app.setup.releases_busy, machine::load_releases))),
        Some(Ok(_)) if offers.is_empty() => {
            let mut gpus = probe.gfx();
            gpus.extend(probe.nvidia.iter().map(|(n, _)| n.clone()));
            Some(remark(format!("没有适合这台机器的服务端（{} · {}）", probe.arch, if gpus.is_empty() { "没有显卡".into() } else { gpus.join("、") })))
        }
        Some(Ok(_)) => None,
    }
}

/// What sets the version (and the kernel library that goes with it) a new instance gets, or (`editing`) an instance moves to,
/// by name; and what is to be said of the release index.
pub(super) fn version_controls(app: &App, probe: &Probe, editing: bool) -> (Option<E>, Vec<(&'static str, E)>) {
    let offers = app.setup.offers();
    toast_while("korat-ls-error", probe.ls_error.as_deref());
    let state = index_state(app, probe, &offers);
    let mut choices = version_choices(&offers);
    let target = if editing { app.setup.target() } else { app.setup.picked() };
    let shown = target.as_ref().map(|s| s.version().to_owned()).unwrap_or_default();
    // (what an instance runs now, or the machine's own build a new one would get without an index)
    if !shown.is_empty() && !choices.iter().any(|(v, _)| *v == shown) {
        choices.insert(0, (shown.clone(), shown.clone()));
    }
    let mut all = Vec::new();
    if !choices.is_empty() {
        all.push(("服务端版本", version_select("korat-ver", &choices, &shown, |app, v| app.setup.pick_new = Some(v))));
    }
    if let Some(menu) = target.as_ref().and_then(|src| module_select(app, src)) {
        all.push(("Kernel 库", menu));
    }
    (state, all)
}

fn version_rows(app: &App, probe: &Probe) -> E {
    let (state, controls) = version_controls(app, probe, false);
    col().w_full().gap(8.0).child(state).children(controls.into_iter().map(|(name, control)| prow(name, None, control)))
}

/// The kernel libraries the version can run on, by architecture then version (newest first); the one it gets picked.
fn module_select(app: &App, src: &Source) -> Option<E> {
    let t = theme();
    let opts = app.setup.module_options(src)?;
    let current = app.setup.module_of(src).map(|m| m.info.id);
    let infos: Vec<&releases::Module> = opts.iter().map(|m| &m.info).collect();
    let groups = releases::by_device(&infos);
    if groups.is_empty() {
        return Some(text("这个版本没有Kernel 库").ty(CAPTION).color(t.caution));
    }
    let mut selected = None;
    let items: Vec<(String, Vec<(String, String)>)> = groups
        .iter()
        .enumerate()
        .map(|(gi, (device, mods))| {
            let list = mods
                .iter()
                .enumerate()
                .map(|(ii, m)| {
                    if current.as_deref() == Some(m.id.as_str()) {
                        selected = Some((gi, ii));
                    }
                    let words = m.deps();
                    (if words.is_empty() { m.id.clone() } else { words }, m.id.clone())
                })
                .collect();
            (device.clone(), list)
        })
        .collect();
    Some(cascade_select("korat-module", items, selected, |app, id| app.setup.pick_module = Some(id)))
}

/// A folder picked from this computer's folder dialog (opening at `current` when it is a folder here), as `~/…` under
/// the home: only for a backend on this computer (an SSH machine's paths are picked with `browse_body`).
fn pick_folder(current: &str) -> Option<String> {
    let mut dlg = crate::pick::FileDialog::new();
    let start = machine::expand_home(current.trim());
    if !current.trim().is_empty() && start.is_dir() {
        dlg = dlg.set_directory(start);
    }
    dlg.pick_folder().map(|p| machine::tilde(&p))
}

/// A path field's folder button. The path is used on the backend's machine: this computer's own folder dialog when
/// the backend runs here, else a browser of the SSH machine's folders (opening at `current`, or the nearest folder
/// above it that is there).
pub(super) fn pick_path(app: &mut App, target: PathFor, current: String) {
    if app.draft.as_ref().is_some_and(|d| d.mode == Mode::Local) {
        if let Some(path) = pick_folder(&current) {
            set_path(app, target, path);
        }
        return;
    }
    app.setup.browse = Some(Browse { target, listing: None, typed: current.clone(), busy: false, error: None, generation: 0 });
    browse_to(app, current);
}

/// The folder picked into its field (the install directory: the machine looked at again with it).
fn set_path(app: &mut App, target: PathFor, path: String) {
    match target {
        PathFor::Home => {
            if let Some(d) = app.draft.as_mut() {
                d.home = path;
            }
            // (one that is there already is looked at where it is)
            if app.editing.is_some() {
                return repaint();
            }
            forget_machine(app);
            machine::look(app, false);
        }
        PathFor::ModelDir(i) => app.setup.set_model_dir(i, path),
    }
    repaint();
}

/// The new instance's model directories: a path on the machine each, a folder picker, one more, one fewer.
fn model_dir_rows(app: &App, d: &ConnSettings) -> E {
    let idle = !app.setup.busy;
    let rows = app.setup.model_dir_rows();
    let n = rows.len();
    let mut c = col().w_full().gap(6.0);
    for (i, value) in rows.into_iter().enumerate() {
        let current = value.clone();
        let f = field::<App>(("korat-model-dir", i), value)
            .ph(if i == 0 { default_models(d) } else { String::new() })
            .ty(CAPTION)
            .on_change(move |app, v| {
                app.setup.set_model_dir(i, v);
                repaint();
            })
            .build();
        let start = if current.trim().is_empty() { default_models(d) } else { current };
        let pick = plain_icon(("korat-pick-model-dir", i), "FolderOpen", "选择文件夹…", idle, move |app| pick_path(app, PathFor::ModelDir(i), start.clone()));
        let mut r = row().w_full().gap(6.0).items_center().child(div().flex1().min_w(0.0).child(f)).child(pick);
        if n > 1 {
            r = r.child(plain_icon(("korat-drop-model-dir", i), "X", "移除", idle, move |app| {
                app.setup.drop_model_dir(i);
                repaint();
            }));
        }
        c = c.child(prow(if i == 0 { "模型目录" } else { "" }, None, r));
    }
    c.child(prow(
        "",
        None,
        row().child(plain_icon("korat-add-model-dir", "Plus", "添加模型目录", idle, |app| {
            app.setup.add_model_dir();
            repaint();
        })),
    ))
}

/// The model directory of an instance not given one: models/ in the install directory.
pub(super) fn default_models(d: &ConnSettings) -> String {
    let home = d.home.trim().trim_end_matches(['/', '\\']);
    format!("{}/models", if home.is_empty() { "~/.korat" } else { home })
}

fn backend_step(app: &mut App) -> (E, bool) {
    let d = app.draft.clone().unwrap_or_default();
    match app.setup.probe.clone() {
        Some(Ok(probe)) => {
            let idle = !app.setup.busy;
            let field = row().w_full().gap(6.0).items_center().child(div().flex1().min_w(0.0).child(draft_field("home", &d.home, "~/.korat", |c, v| c.home = v))).child(plain_icon("korat-pick-home", "FolderOpen", "选择文件夹…", idle, |app| {
                let current = app.draft.as_ref().map(|d| d.home.trim().to_owned()).filter(|h| !h.is_empty()).unwrap_or_else(|| "~/.korat".into());
                pick_path(app, PathFor::Home, current)
            }));
            let home = prow("安装位置", None, field);
            let c = col().w_full().gap(10.0).child(version_rows(app, &probe)).child(home).child(model_dir_rows(app, &d));
            let ready = app.setup.picked().is_some_and(|src| app.setup.module_of(&src).is_some());
            (c, ready)
        }
        Some(Err(reach)) => (reach_help(app, reach, &d), false),
        None => (col(), false),
    }
}

// ---------------------------------------------------------------- folders on the machine

/// Lists folder `path` of the machine in the browser (in the background).
fn browse_to(app: &mut App, path: String) {
    let Some(s) = app.draft.clone() else { return };
    let demo = app.demo;
    let Some(b) = app.setup.browse.as_mut() else { return };
    if demo {
        return;
    }
    b.generation += 1;
    b.busy = true;
    b.error = None;
    let (generation, home) = (b.generation, b.target == PathFor::Home);
    repaint();
    app.spawn(move |task| {
        let r = machine::list_dir(&s, &path, home);
        task.post(move |app| {
            let Some(b) = app.setup.browse.as_mut().filter(|b| b.generation == generation) else { return };
            b.busy = false;
            match r {
                Ok(l) => {
                    b.typed = l.shown(&l.path);
                    b.listing = Some(l);
                }
                Err(e) => b.error = Some(e),
            }
            repaint();
        });
    });
}

/// The path typed in, listed (unless it is the folder shown).
fn browse_typed(app: &mut App) {
    let Some(b) = app.setup.browse.as_ref() else { return };
    let typed = b.typed.trim().to_owned();
    let shown = b.listing.as_ref().map(|l| l.shown(&l.path)).unwrap_or_default();
    if !typed.is_empty() && typed != shown && !b.busy {
        browse_to(app, typed);
    }
}

fn close_browse(app: &mut App) {
    app.setup.browse = None;
    repaint();
}

/// The folder shown, into the field the browser is for.
fn choose_browsed(app: &mut App) {
    let Some(b) = app.setup.browse.take() else { return };
    if let Some(l) = b.listing.filter(|l| !l.path.is_empty()) {
        set_path(app, b.target, l.shown(&l.path));
    }
    repaint();
}

fn size_words(bytes: u64) -> String {
    let gb = bytes as f64 / 1073741824.0;
    if gb >= 1.0 { format!("{gb:.1} GB") } else { format!("{:.0} MB", bytes as f64 / 1048576.0) }
}

/// The machine's folders: up, home and the path on top; the sub-folders (a click goes in) and the model files in
/// the folder; back and Choose at the bottom.
fn browse_body(app: &mut App, d: &ConnSettings) -> E {
    let t = theme();
    let Some(b) = app.setup.browse.as_ref() else { return col() };
    let listing = b.listing.clone();
    let idle = !b.busy;
    // (the folder shown stays until the next one is read)
    let mark = if b.busy { spinner(15.0) } else { icon("Server", 15.0).color(t.text_secondary) };
    let mut head = row().w_full().gap(8.0).items_center().child(mark).child(text(app.setup.host_label(d)).ty(SUBTITLE).color(t.text_primary).flex1().min_w(0.0).ellipsis());
    head = head.child(tool("korat-browse-close", "X", "返回", 28.0, 14.0).on_click(close_browse));
    let up = listing.as_ref().filter(|l| l.path != "/").map(|l| l.parent());
    let up_btn = plain_icon("korat-browse-up", "ArrowUp", "上一级", idle && up.is_some(), move |app| {
        if let Some(p) = up.clone() {
            browse_to(app, p);
        }
    });
    let home_btn = plain_icon("korat-browse-home", "Home", "主目录", idle, |app| browse_to(app, "~".into()));
    let path = field::<App>("korat-browse-path", b.typed.clone())
        .ty(CAPTION)
        .on_change(|app, v| {
            if let Some(b) = app.setup.browse.as_mut() {
                b.typed = v;
            }
        })
        .on_submit(|app, _| browse_typed(app))
        .on_blur(|app, _| browse_typed(app))
        .build();
    let bar = row().w_full().gap(6.0).items_center().child(up_btn).child(home_btn).child(div().flex1().min_w(0.0).child(path));
    let top = col().w_full().gap(12.0).px(PAD).pt(PAD).pb(10.0).shrink0().child(head).child(bar);

    let mut list = col().w_full().px(PAD - 8.0).gap(1.0);
    toast_while("korat-browse-error", b.error.as_deref());
    if let Some(l) = &listing {
        if l.denied {
            list = list.child(div().px(8.0).child(remark(format!("无法读取 {}", l.shown(&l.path)))));
        }
        for (i, name) in l.dirs.iter().enumerate() {
            let to = l.child(name);
            let hidden = name.starts_with('.');
            let r = row()
                .key(("korat-browse-dir", i))
                .w_full()
                .h(30.0)
                .px(8.0)
                .gap(8.0)
                .items_center()
                .radius(6.0)
                .hover_bg(t.control_fill_hover)
                .role(Role::Button)
                .child(icon("Folder", 14.0).color(if hidden { t.text_tertiary } else { t.accent }))
                .child(text(name.clone()).ty(CAPTION).color(if hidden { t.text_tertiary } else { t.text_primary }).flex1().min_w(0.0).ellipsis());
            list = list.child(if idle { r.on_click(move |app: &mut App| browse_to(app, to.clone())) } else { r });
        }
        for (name, bytes) in &l.files {
            list = list.child(
                row()
                    .w_full()
                    .h(26.0)
                    .px(8.0)
                    .gap(8.0)
                    .items_center()
                    .child(icon("File", 13.0).color(t.text_tertiary))
                    .child(text(name.clone()).ty(CAPTION).color(t.text_tertiary).flex1().min_w(0.0).ellipsis())
                    .child(text(size_words(*bytes)).ty(FINE).color(t.text_tertiary)),
            );
        }
    }
    let middle = col().key("korat-browse-list").w_full().flex1().min_h(0.0).scroll_y().child(list);
    let can = idle && listing.as_ref().is_some_and(|l| !l.path.is_empty() && !l.denied);
    let foot = row().w_full().gap(8.0).items_center().justify_end().px(PAD).pt(12.0).pb(PAD).shrink0().child(accent_icon("korat-browse-choose", "Check", "选择此文件夹", can, choose_browsed));
    col().w_full().h(size(app).1).child(top).child(middle).child(foot)
}

// ---------------------------------------------------------------- 3 the overview

fn fact(label: &str, words: String) -> E {
    let t = theme();
    prow(label.to_owned(), None, text(words).ty(CAPTION).color(t.text_primary).selectable())
}

fn overview_step(app: &mut App, d: &ConnSettings) -> (E, bool) {
    let t = theme();
    let placeholder = default_name(app, d);
    let name = field::<App>("korat-new-name", app.setup.new_name.clone())
        .ph(placeholder)
        .ty(BODY)
        .on_change(|app, v| {
            app.setup.new_name = v;
            app.setup.name_edited = true;
        })
        .on_submit(|app, _| {
            if !app.setup.busy {
                machine::create(app);
            }
        })
        .build();
    // (with no engine its name is all there is to it)
    if !d.engine() {
        return (name, true);
    }
    let Some(Ok(probe)) = app.setup.probe.clone() else {
        return (col(), false);
    };
    let picked = app.setup.picked();
    let mut facts = col().w_full().p(12.0).gap(2.0).radius(10.0).bg(t.card).border(t.card_stroke);
    facts = facts.child(fact("机器", app.setup.host_label(d)));
    facts = facts.child(fact("设备", probe.summary()));
    if let Some(src) = &picked {
        let v = match src {
            Source::Release(o) => o.label(),
            s => s.version().to_owned(),
        };
        facts = facts.child(fact("服务端", v));
        if let Some(m) = app.setup.module_of(src) {
            facts = facts.child(fact("Kernel 库", m.info.words()));
        }
    }
    facts = facts.child(fact("安装位置", if d.home.trim().is_empty() { "~/.korat".into() } else { d.home.trim().to_owned() }));
    let dirs = app.setup.model_dirs_arg();
    facts = facts.child(fact("模型目录", if dirs.is_empty() { default_models(d) } else { dirs.join("\n") }));
    let bytes = app.setup.download_bytes();
    if bytes > 0 {
        facts = facts.child(fact("下载", format!("{:.0} MB", bytes as f64 / 1048576.0)));
    }
    let c = col().w_full().gap(12.0).child(name).child(facts);
    (c, picked.is_some())
}

// ---------------------------------------------------------------- advanced

/// The ssh key picked from a file dialog (opening in ~/.ssh), the machine looked at again with it.
fn pick_key(app: &mut App) {
    let current = app.draft.as_ref().map(|d| d.key.trim().to_owned()).unwrap_or_default();
    let mut dlg = crate::pick::FileDialog::new();
    let start = if current.is_empty() { machine::expand_home("~/.ssh") } else { machine::expand_home(&current).parent().map(|p| p.to_path_buf()).unwrap_or_default() };
    if start.is_dir() {
        dlg = dlg.set_directory(start);
    }
    if let Some(path) = dlg.pick_file() {
        if let Some(d) = app.draft.as_mut() {
            d.key = machine::tilde(&path);
        }
        forget_machine(app);
        machine::look(app, false);
        repaint();
    }
}

/// How ssh logs in, when ~/.ssh/config does not say: the key, and the whole ssh command (the host and the key in it
/// are the fields' own; a change to either shows here).
fn ssh_advanced(app: &App, d: &ConnSettings) -> E {
    let idle = !app.setup.busy;
    let key = row().w_full().gap(6.0).items_center().child(div().flex1().min_w(0.0).child(draft_field("key", &d.key, "默认", |c, v| c.key = v))).child(plain_icon("korat-pick-key", "FolderOpen", "选择密钥…", idle, pick_key));
    let relook = |app: &mut App| {
        if app.draft.as_ref().is_some_and(|d| !d.host.trim().is_empty()) && app.setup.probe.is_none() && !app.setup.busy {
            machine::look(app, false);
        }
    };
    let cmd = field::<App>(("korat-conn", "ssh_command"), d.ssh_command())
        .ph("ssh -p 2222 user@host")
        .ty(CAPTION)
        .on_change(|app, v| {
            let (host, key, options) = korat_parts::ssh::split_command(&v);
            if let Some(d) = app.draft.as_mut() {
                d.mode = Mode::Ssh;
                (d.host, d.key, d.ssh_options) = (host.clone(), key, options);
            }
            app.setup.typed = host;
            forget_machine(app);
            repaint();
        })
        .on_submit(move |app, _| relook(app))
        .on_blur(move |app, _| relook(app))
        .build();
    col().w_full().gap(2.0).child(prow("密钥位置", None, key)).child(prow("ssh 命令", None, cmd))
}
