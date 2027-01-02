//! The Agent: a page of this app, with its host (`agent_client`) run by this window's event loop. There is one for the
//! whole app, on a page of the bar: it belongs to no instance, and is there with none open.
//!
//! The host starts the first time the page opens, not with the app, and stays: its conversations go on while another
//! page or a graph is shown. What the instances offer reaches it whichever of them is open: the LLM services of every
//! instance through the Agent's gateway (a provider named Korat, set in place here, which no file holds; a request
//! starts the instance it is for), and the MCP tool nodes of every workflow as tools of its own (`workflow_tools`).
//! Other agent programs take a gateway's address from its node.
//!
//! The SSH machines the instances are on are the Agent's too, whatever the instances offer (`sync_machines`), and it looks
//! at any machine with this app's own probe (`agent_client::ssh_machine`): one program, one answer.
//!
//! Its other providers are those of this app's API settings, with the language models kept there (`media::llm::for_agent`):
//! they are its whole list, which it has no page of its own for, and their keys stay in this app's credential store, read
//! when it asks (`agent_client::outside_keys`); a ChatGPT account's sign-in stays this app's too, and the Agent asks it as
//! Codex (`agent_client::codex_oauth::set_outside`).
//!
//! Its Appearance page sets the whole app's theme and language (`agent_client::look`: said in `dress`, taken in `tick`).
//! Its model's prompt is its host's own: nothing of the rest of the app is added to it, and the tools are only what
//! their nodes and `tool_words` say of them.

use std::sync::Arc;

use agent_client::look::{self, Look};
use agent_client::runs::ConversationStatus;
use agent_client::ssh_machine;
use agent_client::{App as Host, StartError, StartOptions};
use agent_page::offers::{self, At, Machine};
use agent_page::page;
use fluent::Color;
use fluent::el::*;

use crate::app::{App, Place};
use crate::brand::palette;
use crate::conn::{ConnSettings, Mode};
use crate::services::{self, ForAgent};

type E = El<App>;

/// The host's name for itself: its single-instance lock and its keychain entries are under it.
const IDENTIFIER: &str = "dev.korat.agent";

#[derive(Default)]
pub struct Agent {
    pub app: Option<Box<Host>>,
    /// why it did not start
    pub failed: Option<String>,
    /// what it was told last, and when (`services::for_agent_since`)
    told: Option<ForAgent>,
    /// the instances on SSH machines it was told last: their names and logins
    machines_told: Option<Vec<(String, ConnSettings)>>,
    /// the providers of the API settings it was told last
    api_told: Option<(usize, Vec<crate::media::llm::ForAgent>)>,
    /// The settings (and whether in English: its names are) `api_told` was last made from.
    api_from: Option<(crate::i18n::Lang, crate::media::Settings)>,
    /// and the keys they are asked with
    pub keys: crate::media::llm::AgentKeys,
    seen: u64,
    /// the page was on screen last frame
    shown: bool,
    /// and the settings, at the last tick (`ui::settings::follow_agent`)
    pub settings_shown: bool,
    /// a state of the page to draw for a picture (`--agent-scene`), once the host is there
    pub scene: Option<String>,
    /// how the host asks for [`between_frames`], from any of its threads (the window sets it before the host starts;
    /// without it every job of the host's takes a frame)
    pub quiet_wake: Option<Arc<dyn Fn() + Send + Sync>>,
}

/// The host, when it is there (the views' lens).
pub fn host(app: &mut App) -> Option<&mut Host> {
    app.agent.app.as_deref_mut()
}

/// Starts the host, once.
pub fn start(app: &mut App) {
    if app.agent.app.is_some() || app.agent.failed.is_some() {
        return;
    }
    let wake = app.waker();
    let (keys, accounts) = (app.agent.keys.clone(), app.agent.keys.clone());
    agent_client::outside_keys::set(Arc::new(move |id: &str| crate::media::llm::agent_key(&keys, id)));
    agent_client::codex_oauth::set_outside(Arc::new(move |id: &str| crate::media::llm::agent_session(&accounts, id)));
    ssh_machine::set(Arc::new(Machines { dir: app.data_dir.clone(), demo: app.demo }));
    agent_client::workflow_tools::set_runner(Box::new(crate::workflow_tools::Desk(app.task())));
    // (the host's tasks wait on the network and on tools: two threads, not one a core)
    agent_client::set_host_threads(2);
    let options = StartOptions {
        identifier: IDENTIFIER.into(),
        version: env!("CARGO_PKG_VERSION").into(),
        data_dir: app.data_dir.join("agent"),
        resource_dir: None,
        wake: wake.clone(),
        // (the host leaves only when the app does)
        exit: Arc::new(|_| {}),
        show_window: wake,
    };
    match Host::start(options) {
        Ok(mut m) => {
            m.system_dark = app.system_dark;
            m.native_view = native_view();
            if let Some(wake) = app.agent.quiet_wake.clone() {
                m.set_quiet_waker(wake);
            }
            agent_page::root::init(&mut m);
            app.agent.app = Some(Box::new(m));
            (app.agent.told, app.agent.seen, app.agent.api_told, app.agent.machines_told) = (None, u64::MAX, None, None);
            dress(app);
            sync(app);
            sync_machines(app);
            sync_api(app);
            if let (Some(scene), Some(m)) = (app.agent.scene.take(), app.agent.app.as_deref_mut())
                && !agent_page::scenes::apply(m, &scene)
            {
                eprintln!("--agent-scene: none is named {scene}; there are {:?}", agent_page::scenes::SCENES);
            }
        }
        Err(StartError::AnotherInstanceAnswered) => app.agent.failed = Some("Agent 的数据文件夹被另一个 Korat 占着".into()),
        Err(StartError::Unavailable(e)) => app.agent.failed = Some(e),
    }
}

/// The app is leaving: the Agent's last writes, and the end of what it runs. It is not there after this.
pub fn leave(app: &mut App) {
    if let Some(mut m) = app.agent.app.take() {
        m.leave();
    }
}

/// Runs what the host's threads left that draws nothing by itself: a reply's words as they come, kept until they are shown
/// together, ten times a second. Answers whether one of them asked for a frame after all, with the views (a question to
/// answer). With anything else among it, it all waits for the frame that asked for.
pub fn between_frames(app: &mut App) -> bool {
    app.agent.app.as_deref_mut().is_some_and(Host::run_quiet_jobs) && fluent::el::take_repaint_request()
}

/// Waits a moment, until `until` at most, for what a page of the Agent's just opened asked its host for and has nothing to show
/// without. Answers whether anything was waited for: the views then have more to show than they did.
pub fn await_page(app: &mut App, until: std::time::Instant) -> bool {
    app.agent.app.as_deref_mut().is_some_and(|m| m.await_held(until))
}

/// Runs what the host's threads left for this one, and tells it what changed here. Answers whether that changed
/// anything on screen.
pub fn tick(app: &mut App) -> bool {
    let Some(m) = app.agent.app.as_deref_mut() else { return false };
    m.system_dark = app.system_dark;
    let loud = m.tick();
    let asked = page::take_asked(m);
    // (the theme or the language, chosen on the Appearance page)
    if let Some(chosen) = look::take_chosen() {
        take_look(app, chosen);
    }
    if let Some(asked) = asked {
        match asked {
            // (services are nodes of a graph: into the open instance, else to the instances)
            page::Ask::Services => match app.open {
                Some(id) => crate::instances::open(app, id),
                None => crate::ui::go(app, Place::Instances),
            },
        }
        return true;
    }
    dress(app);
    sync(app);
    sync_machines(app);
    sync_api(app);
    // (its settings are pages of this app's: one it opened in there is shown here, one left here is left there)
    crate::ui::settings::follow_agent(app);
    loud
}

/// The app's look and language, for its pages.
fn dress(app: &mut App) {
    look::set(look_of(app));
    if let Some(m) = app.agent.app.as_deref_mut() {
        page::follow_language(m);
    }
}

fn look_of(app: &App) -> Look {
    use agent_client::model::ThemePreference;
    let theme = match app.saved.theme.as_str() {
        "light" => ThemePreference::Day,
        "dark" => ThemePreference::Night,
        _ => ThemePreference::System,
    };
    let language = crate::i18n::Lang::of(&app.saved.lang);
    Look { theme, language, code: [crate::brand::of(false).card, crate::brand::of(true).card] }
}

/// What was chosen on the Appearance page, for the whole app.
fn take_look(app: &mut App, look: Look) {
    use agent_client::model::ThemePreference;
    let theme = match look.theme {
        ThemePreference::Day => "light",
        ThemePreference::Night => "dark",
        ThemePreference::System => "system",
    };
    let lang = look.language.map_or("", crate::i18n::Lang::code);
    if app.saved.theme == theme && app.saved.lang == lang {
        return;
    }
    app.saved.theme = theme.to_owned();
    if app.saved.lang != lang {
        app.saved.lang = lang.to_owned();
        crate::i18n::set(crate::i18n::of_setting(lang));
    }
    app.save();
    fluent::el::repaint();
}

/// The theme its page (and its pages of the settings) are drawn in: this app's, with the colours for code chosen in the
/// Agent's settings. Its code lies on cards and on the ground as well as on tiles, so it takes a shade seen on all of them.
pub fn theme(app: &App) -> fluent::Theme {
    let mut base = app.theme();
    let p = crate::brand::of(base.dark);
    if !base.dark {
        base.code_bg = p.tile;
    }
    match app.agent.app.as_deref() {
        Some(m) => page::theme(m, base),
        None => base,
    }
}

/// The light on its place in the bar: green while a conversation is at work, amber while one waits for an answer, grey when one
/// finished that was not looked at since.
pub fn light(app: &mut App) -> Option<Color> {
    let (p, m) = (palette(), app.agent.app.as_deref_mut()?);
    match page::status(m) {
        ConversationStatus::Idle => None,
        ConversationStatus::Completed => Some(p.sub),
        ConversationStatus::Running => Some(p.eye),
        ConversationStatus::Blocked => Some(p.amber),
    }
}

/// Tells the host the gateway's models (every instance's), when they are not what it was told.
fn sync(app: &mut App) {
    // (looked at every frame: nothing more than a number, unless the gateway was told something)
    let Some((seen, now)) = services::for_agent_since(app.agent.seen) else { return };
    app.agent.seen = seen;
    if app.agent.told.as_ref() == Some(&now) {
        return;
    }
    // (as the provider Korat)
    if let (Some((port, key)), Some(m)) = (&now.gateway, app.agent.app.as_deref_mut()) {
        let models = now.models.iter().map(|v| offers::Model { id: v["id"].as_str().unwrap_or("").into(), max_model_len: v["max_model_len"].as_u64(), max_output_tokens: v["max_output_tokens"].as_u64(), sees: v["input_modalities"].as_array().map(|l| l.iter().any(|x| x == "image")) }).collect();
        let served = offers::Served { base_url: format!("http://127.0.0.1:{port}"), api_key: key.clone(), models };
        offers::take(m, served);
    }
    app.agent.told = Some(now);
}

/// Tells the host the SSH machines the instances are on, when they are not what it was told: they are machines of the
/// Agent's too, with nothing offered by any instance and with none open.
fn sync_machines(app: &mut App) {
    let App { agent, saved, .. } = app;
    let now = || saved.instances.iter().filter(|i| i.conn.mode == Mode::Ssh).map(|i| (&i.name, &i.conn));
    if agent.machines_told.as_ref().is_some_and(|told| told.iter().map(|(name, conn)| (name, conn)).eq(now())) {
        return;
    }
    let Some(m) = agent.app.as_deref_mut() else { return };
    let machines: Vec<Machine> = now().map(|(name, s)| Machine { at: At { local: false, host: s.host.trim().into(), key: s.key.trim().into(), options: s.ssh_options.trim().into() }, instances: vec![name.clone()] }).collect();
    let told = now().map(|(name, conn)| (name.clone(), conn.clone())).collect();
    offers::take_machines(m, &machines);
    agent.machines_told = Some(told);
}

/// How the Agent looks at a machine: with this app's own probe, and its one-time steps of a login.
struct Machines {
    dir: std::path::PathBuf,
    /// (a picture is of the demo's machine, whatever its address)
    demo: bool,
}

impl ssh_machine::Machines for Machines {
    fn look(&self, at: &ssh_machine::Endpoint, trust_new: bool) -> Result<ssh_machine::Seen, ssh_machine::Reach> {
        use crate::machine::Reach;
        let seen = if self.demo { crate::demo::probed(&at.host, trust_new) } else { crate::machine::probe(&login(at), trust_new) };
        let p = seen.map_err(|why| match why {
            Reach::HostKey => ssh_machine::Reach::HostKey,
            Reach::Auth => ssh_machine::Reach::Auth,
            Reach::BadHost(e) => ssh_machine::Reach::BadHost(e),
            Reach::Unreachable(e) => ssh_machine::Reach::Unreachable(e),
            Reach::Other(e) => ssh_machine::Reach::Other(crate::i18n::tr(&e).to_string()),
        })?;
        let about = crate::i18n::Lang::all().map(|l| (l, p.summary_in(l))).collect();
        Ok(ssh_machine::Seen { os: p.os, shells: p.shells, about })
    }

    fn add_key(&self, at: &ssh_machine::Endpoint, password: &str) -> Result<(), String> {
        if self.demo {
            return Ok(());
        }
        crate::machine::let_in(&login(at), password, &self.dir).map_err(|e| crate::i18n::tr(&e).to_string())
    }
}

/// A login of the Agent's as this app has one.
fn login(at: &ssh_machine::Endpoint) -> ConnSettings {
    ConnSettings { mode: Mode::Ssh, host: at.host.clone(), key: at.identity_file.clone(), ssh_options: at.option_words(), ..ConnSettings::default() }
}

/// Tells the host the providers of the API settings, when they are not what it was told.
fn sync_api(app: &mut App) {
    let lang = crate::i18n::lang();
    if app.agent.api_told.is_some() && app.agent.api_from.as_ref().is_some_and(|(l, from)| *l == lang && *from == app.saved.media) {
        return;
    }
    app.agent.api_from = Some((lang, app.saved.media.clone()));
    let all = crate::media::llm::for_agent(&app.saved);
    let now = (crate::media::llm::before_claude(&app.saved, all.iter().map(|f| &f.provider)), all);
    if app.agent.api_told.as_ref() == Some(&now) {
        return;
    }
    let Some(m) = app.agent.app.as_deref_mut() else { return };
    crate::media::llm::set_agent_keys(&app.agent.keys, &now.1);
    let providers = crate::media::llm::filled(&now.1);
    let claude_at = crate::media::llm::before_claude(&app.saved, providers.iter());
    offers::take_api(m, providers, claude_at);
    app.agent.api_told = Some(now);
}

/// Whether the page is the one on screen, every frame before the views: away, the host's native pages (the browser's)
/// go under the window's drawing, and its polling rests.
pub fn shown(app: &mut App, on: bool) {
    if app.agent.shown == on || app.agent.app.is_none() {
        return;
    }
    app.agent.shown = on;
    if let Some(m) = app.agent.app.as_deref_mut() {
        page::set_shown(m, on);
    }
}

/// Puts the Agent's native pages (the browser's) where the frame just made draws their panes: between making a frame and
/// showing it. Answers whether there are any to be seen.
pub fn place_pages(app: &mut App) -> bool {
    let shown = app.agent.shown;
    app.agent.app.as_deref_mut().is_some_and(|agent| page::place_pages(agent, shown))
}

/// The window has the keyboard again.
pub fn window_refocused(app: &mut App) {
    if let Some(m) = app.agent.app.as_deref_mut() {
        page::window_refocused(m);
    }
}

/// The window was covered or came back.
pub fn window_visible(app: &mut App, visible: bool) {
    if let Some(m) = app.agent.app.as_deref_mut() {
        page::set_window_visible(m, visible);
    }
}

/// The page, `size` large.
pub fn page(app: &mut App, size: (f32, f32)) -> E {
    start(app);
    match app.agent.app.as_deref_mut() {
        Some(m) => {
            m.window_zoom = 1.0;
            m.frame_no += 1;
            agent_page::root::page(m, size).lens(host)
        }
        None => crate::ui::agent_failed(app),
    }
}

// ---------------------------------------------------------------- the window's view, for native pages

static VIEW: std::sync::atomic::AtomicPtr<std::ffi::c_void> = std::sync::atomic::AtomicPtr::new(std::ptr::null_mut());

/// The window's content view, which the host's pages go into.
pub fn set_native_view(v: *mut std::ffi::c_void) {
    VIEW.store(v, std::sync::atomic::Ordering::Relaxed);
}

fn native_view() -> *mut std::ffi::c_void {
    VIEW.load(std::sync::atomic::Ordering::Relaxed)
}
