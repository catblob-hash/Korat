//! Reaching an instance: a backend on this machine (Local) or on another one over SSH, known by the machine and its
//! name there. Opening an instance starts it (`korat-serve start`, the backend decides how), opens an `ssh -L` tunnel
//! to its studio port (over SSH) and reads `/studio/info`; closing it (another opened, or the window closed) stops it. The app never uses the
//! inference API: it works like ComfyUI, every job naming its own models.
//!
//! Pictures and their parameters stay on this machine.

use std::collections::HashMap;
#[cfg(not(feature = "phone"))]
use std::io::Read;
use std::process::Child;
#[cfg(not(feature = "phone"))]
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use fluent::el::repaint;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::app::{App, Task};
use crate::hold::{self, Grip};
use crate::machine;
use crate::net::Endpoint;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    Local,
    /// A local instance using the backend shipped with the app, without a model engine.
    #[serde(rename = "none")]
    NoEngine,
    #[default]
    Ssh,
}

/// How to reach an instance: the machine, the instance's name there and the folder the backend is installed in; how
/// ssh logs in when ~/.ssh/config does not say. The backend program is always the one installed there.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(from = "RawConn")]
pub struct ConnSettings {
    pub mode: Mode,
    /// SSH: `host` as in ~/.ssh/config, or `user@host`
    pub host: String,
    /// the instance's name on that machine
    pub name: String,
    /// the ssh key to log in with (`-i`), when not ssh's own choice
    pub key: String,
    /// other ssh options, e.g. `-p 2222` (shown as part of the ssh command, see `ssh_command`)
    pub ssh_options: String,
    /// the folder the backend is installed in there ($KORAT_HOME), when not ~/.korat
    pub home: String,
    /// The options its backend starts with, as on a command line (`korat-serve` with none lists them).
    pub args: String,
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct RawConn {
    mode: Mode,
    host: String,
    name: String,
    key: String,
    ssh_options: String,
    home: String,
    args: String,
}

impl From<RawConn> for ConnSettings {
    fn from(r: RawConn) -> Self {
        let (key, ssh_options) = if r.key.trim().is_empty() { split_key(&r.ssh_options) } else { (r.key.trim().to_owned(), r.ssh_options) };
        ConnSettings { mode: r.mode, host: r.host.trim().to_owned(), name: r.name.trim().to_owned(), key, ssh_options, home: r.home, args: r.args }
    }
}

/// ssh options as (the key of their `-i`, the rest).
fn split_key(options: &str) -> (String, String) {
    let words: Vec<&str> = options.split_whitespace().collect();
    let mut key = String::new();
    let mut rest = Vec::new();
    let mut i = 0;
    while i < words.len() {
        match words[i] {
            "-i" if key.is_empty() && i + 1 < words.len() => {
                key = words[i + 1].to_owned();
                i += 2;
                continue;
            }
            w if key.is_empty() && w.len() > 2 && w.starts_with("-i") => key = w[2..].to_owned(),
            w => rest.push(w),
        }
        i += 1;
    }
    (key, rest.join(" "))
}

/// A command line's words: apart at spaces, together in quotes.
pub fn words(line: &str) -> Vec<String> {
    let (mut all, mut word, mut quote) = (Vec::new(), None::<String>, None::<char>);
    for c in line.chars() {
        match (quote, c) {
            (Some(q), _) if c == q => quote = None,
            (None, '"' | '\'') => {
                quote = Some(c);
                word.get_or_insert_default();
            }
            (None, _) if c.is_whitespace() => all.extend(word.take()),
            _ => word.get_or_insert_default().push(c),
        }
    }
    all.extend(word);
    all
}

impl ConnSettings {
    /// What starts the instance's backend.
    pub fn start_words(&self) -> Vec<String> {
        [vec!["start".to_owned(), self.name.clone()], words(&self.args)].concat()
    }

    /// Those of an instance with no engine.
    pub fn no_engine() -> ConnSettings {
        ConnSettings { mode: Mode::NoEngine, ..ConnSettings::default() }
    }

    /// Instance IDs belong to a data folder. Give each local plugin directory a stable,
    /// filesystem-safe name even when two profiles both have an instance 1.
    pub fn identify(&mut self, data: &std::path::Path, id: u64) {
        if self.mode == Mode::NoEngine && self.name.is_empty() {
            // The iOS app has its own home. Its container UUID can change on upgrade.
            #[cfg(target_os = "ios")]
            let data = std::path::Path::new(data.file_name().unwrap_or_default());
            let profile = crate::imgops::fnv64(data.as_os_str().as_encoded_bytes());
            self.name = format!("local-{profile:016x}-{id}");
        }
    }

    pub fn plugins_directory(&self) -> Option<String> {
        let opt = crate::options::GROUPS.iter().flat_map(|g| g.1).find(|o| o.flag == "--plugins-directory")?;
        crate::options::value(&self.args, opt).filter(|s| !s.is_empty())
    }

    /// Local workflows run inside the client, including on phones.
    pub fn has_backend(&self) -> bool {
        self.engine()
    }

    /// Whether this backend also runs a model engine.
    pub fn engine(&self) -> bool {
        self.mode != Mode::NoEngine
    }

    /// The ssh command that logs in: `ssh -i <key> <options> <host>`.
    pub fn ssh_command(&self) -> String {
        let mut c = String::from("ssh");
        if !self.key.trim().is_empty() {
            c.push_str(" -i ");
            c.push_str(self.key.trim());
        }
        if !self.ssh_options.trim().is_empty() {
            c.push(' ');
            c.push_str(&self.ssh_options.split_whitespace().collect::<Vec<_>>().join(" "));
        }
        if !self.host.trim().is_empty() {
            c.push(' ');
            c.push_str(self.host.trim());
        }
        c
    }

    /// The machine as words: the host, or this computer.
    pub fn machine(&self) -> String {
        match self.mode {
            Mode::Local => "这台电脑".into(),
            Mode::NoEngine => "无引擎".into(),
            Mode::Ssh if self.host.trim().is_empty() => "（没填主机）".into(),
            Mode::Ssh => self.host.trim().to_owned(),
        }
    }

    /// Which machine, for telling stops and starts of the same instance apart.
    pub fn key(&self) -> String {
        format!("{:?}|{}|{}|{}", self.mode, self.host.trim(), self.home.trim(), self.name)
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub enum Link {
    #[default]
    Idle,
    Connecting,
    Online,
    /// Something to do about the machine first (install a backend, a login step): the manager's dialog does it.
    NeedsSetup(String),
    /// It did not come up, or went away (with `Conn::log` when the backend left one).
    Down(String),
}

/// The connection as it stands.
#[derive(Default)]
pub struct Conn {
    pub link: Link,
    pub endpoint: Option<Endpoint>,
    /// `/studio/info`: the instance, every family's description (`families`), the machine's model files.
    pub info: Value,
    /// The model files by what they are: {kind: [{name, family, ...}]}.
    pub models: Lists,
    pub models_busy: bool,
    /// A setup (by its JSON) as `/studio/describe` checked it, or why it does not go.
    pub described: HashMap<String, Result<Value, String>>,
    /// The end of the backend's log, after it did not start (or when asked for).
    pub log: Option<String>,
    /// The backend version the instance runs.
    pub backend_version: String,
    /// It was given language model services (see `services`): the connection asks how they are doing.
    pub serving: Arc<AtomicBool>,
    generation: Arc<AtomicU64>,
    tunnel: Arc<Mutex<Option<(Line, u16)>>>,
    /// Whose the instance is, and what sees to it that one a front end started stops there when this app is gone.
    hold: Arc<Mutex<Grip>>,
    /// This end of the tunnel, kept when the instance is connected to anew: a run under way goes on asking there.
    port: Option<u16>,
}

impl Conn {
    fn live(&self) -> Live {
        Live { generation: self.generation.clone(), at: self.generation.load(Ordering::SeqCst) }
    }
}

/// A connection loop's ticket: it goes on while no newer one was handed out.
#[derive(Clone)]
struct Live {
    generation: Arc<AtomicU64>,
    at: u64,
}

impl Live {
    fn current(&self) -> bool {
        self.generation.load(Ordering::SeqCst) == self.at
    }
}

/// What a connection is kept by: a program (`ssh`, the app's own backend), or on a phone, which starts none, a channel of its own login.
pub enum Line {
    Program(Child),
    #[cfg(feature = "phone")]
    Far(crate::far::Held),
}

impl Line {
    pub fn up(&mut self) -> bool {
        match self {
            Line::Program(c) => matches!(c.try_wait(), Ok(None)),
            #[cfg(feature = "phone")]
            Line::Far(h) => h.up(),
        }
    }

    pub fn end(&mut self) {
        match self {
            Line::Program(c) => {
                let _ = c.kill();
                let _ = c.wait();
            }
            #[cfg(feature = "phone")]
            Line::Far(h) => h.end(),
        }
    }
}

fn kill(tunnel: &Mutex<Option<(Line, u16)>>) {
    if let Some((mut l, _)) = tunnel.lock().unwrap_or_else(|p| p.into_inner()).take() {
        l.end();
    }
}

/// How often [`poke`] was called, and who waits for it.
static POKES: (Mutex<u64>, Condvar) = (Mutex::new(0), Condvar::new());

/// What waits before it looks at a connection again looks now: the app is in front again, or there is a network again.
#[cfg_attr(not(feature = "phone"), allow(dead_code))]
pub fn poke() {
    *POKES.0.lock().unwrap_or_else(|p| p.into_inner()) += 1;
    POKES.1.notify_all();
}

/// Sleeps this long, or until [`poke`] (not at all if this thread was at something else when it came).
pub fn nap(time: Duration) {
    thread_local!(static SEEN: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) });
    let now = POKES.0.lock().unwrap_or_else(|p| p.into_inner());
    let seen = SEEN.get().unwrap_or(*now);
    let (now, _) = POKES.1.wait_timeout_while(now, time, |n| *n == seen).unwrap_or_else(|p| p.into_inner());
    SEEN.set(Some(*now));
}

/// Lets go of the connection: its loop ends, its tunnel closes (the backend keeps running; for a moment only, one a
/// front end started, unless one comes back to it).
pub fn shutdown(app: &mut App) {
    app.conn.generation.fetch_add(1, Ordering::SeqCst);
    kill(&app.conn.tunnel);
    let held = std::mem::take(&mut *app.conn.hold.lock().unwrap_or_else(|p| p.into_inner()));
    drop(held);
}

/// Whether the open instance is this app's to stop by itself, leaving or going to another: not one on another machine
/// that no front end started (by hand, a service).
pub fn ours(app: &App) -> bool {
    app.conn_settings().is_none_or(|s| app.conn.hold.lock().unwrap_or_else(|p| p.into_inner()).ours(&s))
}

/// (Re)connects to the open instance: starts it when it is not running. A loop for an older connection stops at its
/// next turn.
pub fn connect(app: &mut App) {
    if app.demo {
        return;
    }
    #[cfg(target_family = "wasm")]
    return crate::web::ask_connect();
    #[cfg(not(target_family = "wasm"))]
    connect_here(app);
}

#[cfg(not(target_family = "wasm"))]
fn connect_here(app: &mut App) {
    let Some(s) = app.conn_settings() else { return };
    shutdown(app);
    if !s.has_backend() {
        app.conn.endpoint = None;
        app.conn.log = None;
        app.conn.described.clear();
        return crate::nodes::here(app);
    }
    let live = app.conn.live();
    let (tunnel, hold) = (app.conn.tunnel.clone(), app.conn.hold.clone());
    app.conn.info = Value::Null;
    app.conn.described.clear();
    app.conn.endpoint = None;
    app.conn.log = None;
    app.conn.link = Link::Connecting;
    let serving = app.conn.serving.clone();
    let data_dir = app.data_dir.clone();
    if s.mode == Mode::Ssh {
        app.conn.port = app.conn.port.filter(|p| std::net::TcpListener::bind(("127.0.0.1", *p)).is_ok()).or_else(crate::net::free_port);
    }
    let port = app.conn.port;
    app.spawn(move |task| connection_loop(task, s, live, tunnel, hold, port, serving, data_dir));
    repaint();
}

/// A page: the server is connected to the backend at `base` (for the `times`th time), and so is this. (What it asks goes by way of the server.)
#[cfg(target_family = "wasm")]
pub fn follow(app: &mut App, base: String, times: u64) {
    if app.conn.generation.swap(times, Ordering::SeqCst) == times && matches!(app.conn.link, Link::Online | Link::Connecting) {
        return;
    }
    let live = app.conn.live();
    let data_dir = app.data_dir.clone();
    app.conn.link = Link::Connecting;
    app.spawn(move |task| {
        let endpoint = Endpoint { base, key: String::new() };
        let up = endpoint.get_json("/studio/info").and_then(|info| Ok((crate::nodes::of_backend(&data_dir, &endpoint, info["nodes"].as_str().unwrap_or(""))?, info)));
        task.post(move |app| {
            if !live.current() {
                return;
            }
            match up {
                Ok((library, info)) => {
                    crate::nodes::put(app, library);
                    app.conn.models = info["models"].clone().into();
                    (app.conn.info, app.conn.endpoint, app.conn.link) = (info, Some(endpoint), Link::Online);
                }
                Err(e) => app.conn.link = Link::Down(e),
            }
            repaint();
        });
    });
    repaint();
}

#[cfg_attr(target_family = "wasm", allow(dead_code))]
fn set_link(task: &Task, live: &Live, link: Link) {
    let live = live.clone();
    task.post(move |app| {
        if live.current() {
            app.conn.link = link;
            repaint();
        }
    });
}

/// Where the instance is, as the machine's backend program says (`ls`).
pub enum Found {
    /// (studio port, the backend version it runs, its model directories there)
    Running(u16, String, Vec<String>),
    Stopped,
    Missing(Link),
}

pub fn find(s: &ConnSettings) -> Found {
    // (a backend somebody else keeps running: where its studio interface is, `127.0.0.1:8300`)
    if let Some(port) = std::env::var("KORAT_STUDIO").ok().filter(|_| s.mode == Mode::Local).and_then(|at| at.rsplit(':').next()?.parse().ok()) {
        return Found::Running(port, String::new(), Vec::new());
    }
    let ls = match machine::backend_json(s, &["ls"], Duration::from_secs(30)) {
        Ok(v) => v,
        Err(e) if e == machine::NOT_INSTALLED => return Found::Missing(Link::NeedsSetup(if cfg!(feature = "web") { "这台机器上没有服务端".into() } else { format!("{} 上没有服务端了：在实例列表里新建一个实例", s.machine()) })),
        Err(e) if e == machine::OLD_BACKEND => return Found::Missing(Link::NeedsSetup(e)),
        Err(e) if e.contains("要密码登录") || e.contains("主机密钥") => return Found::Missing(Link::NeedsSetup(e)),
        Err(e) => return Found::Missing(Link::Down(e)),
    };
    if !ls["api"].as_u64().is_some_and(crate::releases::api_ok) {
        let newer = ls["api"].as_u64().is_some_and(|a| a > crate::releases::API_MAX);
        return Found::Missing(Link::NeedsSetup(if newer {
            format!("{} 上的服务端（{}）比这个 app 新：更新 app", s.machine(), ls["version"].as_str().unwrap_or("?"))
        } else {
            let old = ls["version"].as_str().unwrap_or("?");
            // (a page has no list of them)
            if cfg!(feature = "web") { format!("这台机器上的服务端（{old}）太旧：装一个新版本") } else { format!("{} 上的服务端（{old}）太旧：在实例列表里给它换一个新版本", s.machine()) }
        }));
    }
    let list = ls["instances"].as_array().cloned().unwrap_or_default();
    match list.iter().find(|d| d["name"].as_str() == Some(s.name.as_str())) {
        None => Found::Missing(Link::NeedsSetup(format!("{} 上没有叫 {} 的实例了（被删掉了？）", s.machine(), s.name))),
        Some(d) if d["error"].is_string() => Found::Missing(Link::Down(format!("实例 {} 的设置文件有错：{}", s.name, d["error"].as_str().unwrap_or("")))),
        Some(d) if d["running"].as_bool() == Some(true) => match d["port"].as_u64() {
            Some(p) => Found::Running(p as u16, d["version"].as_str().unwrap_or("").to_owned(), d["model_dirs"].as_array().into_iter().flatten().filter_map(|m| m["path"].as_str().map(str::to_owned)).collect()),
            None => Found::Missing(Link::Down(format!("实例 {} 在运行，但没开给前端用的接口（studio）", s.name))),
        },
        Some(_) => Found::Stopped,
    }
}

fn log_tail(s: &ConnSettings) -> Option<String> {
    let r = machine::backend_run(s, &["log", &s.name, "60"], Duration::from_secs(20)).ok()?;
    let t = r.out.trim();
    (!t.is_empty()).then(|| t.to_owned())
}

#[allow(clippy::too_many_arguments)]
fn connection_loop(task: Task, s: ConnSettings, live: Live, tunnel: Arc<Mutex<Option<(Line, u16)>>>, hold: Arc<Mutex<Grip>>, local: Option<u16>, serving: Arc<AtomicBool>, data_dir: std::path::PathBuf) {
    if s.mode == Mode::Ssh && s.host.trim().is_empty() {
        return set_link(&task, &live, Link::NeedsSetup("这个实例没填主机".into()));
    }
    // (a stop of this instance still under way: it was closed a moment ago)
    wait_stop(&s);
    // over ssh the local end stays put while the port there may change (a restart)
    let local_port = match s.mode {
        Mode::Ssh => match local {
            Some(p) => p,
            None => return set_link(&task, &live, Link::Down("本机找不到空闲端口".into())),
        },
        Mode::Local | Mode::NoEngine => 0,
    };
    let ssh_err = Arc::new(Mutex::new(String::new()));
    let mut starts = 0;
    // (once something went wrong its words stay until it is up again, however often it is tried)
    let mut trying = true;
    while live.current() {
        if std::mem::take(&mut trying) {
            set_link(&task, &live, Link::Connecting);
        }
        let port = match find(&s) {
            Found::Running(p, version, dirs) => {
                if let Err(e) = hold::running(&s, &hold) {
                    set_link(&task, &live, Link::Down(e));
                    nap(Duration::from_secs(3));
                    continue;
                }
                let l = live.clone();
                task.post(move |app| {
                    if l.current() {
                        app.conn.backend_version = version;
                        if let Some(i) = app.open.and_then(|id| app.instance_mut(id)).filter(|i| i.model_dirs != dirs) {
                            i.model_dirs = dirs;
                            app.save();
                        }
                    }
                });
                p
            }
            Found::Stopped if starts >= 3 => {
                let log = log_tail(&s);
                let l = live.clone();
                task.post(move |app| {
                    if l.current() {
                        app.conn.log = log;
                        app.conn.link = Link::Down("服务端起来又停了（日志在下面）".into());
                        repaint();
                    }
                });
                return;
            }
            // (closed while it was looked for)
            Found::Stopped if !live.current() => return,
            Found::Stopped => {
                starts += 1;
                if let Err(e) = hold::start(&s, &hold) {
                    // (a phone: the app was left while it started, and the connection with it. It is looked at again.)
                    if cfg!(feature = "phone") && machine::unreached(&e) {
                        starts -= 1;
                        set_link(&task, &live, Link::Down(e));
                        nap(Duration::from_secs(2));
                        continue;
                    }
                    let log = log_tail(&s);
                    let l = live.clone();
                    task.post(move |app| {
                        if l.current() {
                            app.conn.log = log;
                            app.conn.link = Link::Down(format!("启动失败：{}", e.trim()));
                            repaint();
                        }
                    });
                    return;
                }
                continue;
            }
            Found::Missing(link) => {
                let setup = matches!(link, Link::NeedsSetup(_));
                set_link(&task, &live, link);
                if setup {
                    return;
                }
                nap(Duration::from_secs(5));
                continue;
            }
        };
        let endpoint = Endpoint { base: format!("http://127.0.0.1:{}", if s.mode == Mode::Ssh { local_port } else { port }), key: String::new() };
        let mut tunnel_since = None;
        if s.mode == Mode::Ssh {
            let mut slot = tunnel.lock().unwrap_or_else(|p| p.into_inner());
            let alive = slot.as_mut().is_some_and(|(l, p)| *p == port && l.up());
            if !alive {
                if let Some((mut l, _)) = slot.take() {
                    l.end();
                }
                drop(slot);
                match open_tunnel(&s, local_port, port, ssh_err.clone()) {
                    Ok(line) => {
                        *tunnel.lock().unwrap_or_else(|p| p.into_inner()) = Some((line, port));
                        tunnel_since = Some(Instant::now());
                    }
                    Err(e) => {
                        set_link(&task, &live, Link::Down(e));
                        nap(Duration::from_secs(3));
                        continue;
                    }
                }
            }
        }
        // the interface answers (a fresh tunnel takes a moment)
        let mut answer = endpoint.get_json("/studio/info");
        while answer.is_err() && live.current() && tunnel_since.is_some_and(|t: Instant| t.elapsed() < Duration::from_secs(8)) {
            nap(Duration::from_millis(250));
            answer = endpoint.get_json("/studio/info");
        }
        match answer {
            Ok(info) => {
                let library = match crate::nodes::of_backend(&data_dir, &endpoint, info["nodes"].as_str().unwrap_or("")) {
                    Ok(lib) => lib,
                    Err(e) => {
                        set_link(&task, &live, Link::Down(e));
                        nap(Duration::from_secs(5));
                        continue;
                    }
                };
                let (l, ep) = (live.clone(), endpoint.clone());
                task.post(move |app| {
                    if l.current() {
                        crate::nodes::put(app, library);
                        app.conn.models = info["models"].clone().into();
                        app.conn.info = info;
                        app.conn.endpoint = Some(ep);
                        app.conn.link = Link::Online;
                        repaint();
                    }
                });
                // still there? (a backend that went away is started again, a few times at most: counted anew once it stayed
                // up for a while, as one does that stopped because this computer slept)
                let up = Instant::now();
                let mut services = Value::Null;
                while live.current() {
                    nap(Duration::from_secs(3));
                    if !live.current() || !endpoint.answers() && !endpoint.answers() {
                        break;
                    }
                    // (how its language model services are doing, while it has any)
                    if serving.load(Ordering::Relaxed)
                        && let Ok(v) = endpoint.get_json("/studio/services")
                        && v != services
                    {
                        services = v.clone();
                        let l = live.clone();
                        task.post(move |app| {
                            if l.current() {
                                crate::services::answered(app, &v);
                            }
                        });
                    }
                }
                if !live.current() {
                    return;
                }
                if up.elapsed() > Duration::from_secs(60) {
                    starts = 0;
                }
                set_link(&task, &live, Link::Down("连接断了，正在重连".into()));
                nap(Duration::from_millis(500));
            }
            Err(e) => {
                let up = tunnel.lock().unwrap_or_else(|p| p.into_inner()).as_mut().is_some_and(|(l, _)| l.up());
                // (a phone's stays, whatever becomes of its login: it says what was wrong)
                let tunnel_down = s.mode == Mode::Ssh && (!up || cfg!(feature = "phone") && !ssh_err.lock().unwrap_or_else(|p| p.into_inner()).is_empty());
                let link = if tunnel_down {
                    let err = ssh_err.lock().unwrap_or_else(|p| p.into_inner()).trim().to_owned();
                    Link::Down(if err.is_empty() { format!("SSH 隧道断了：{e}") } else { format!("SSH：{err}") })
                } else {
                    Link::Down(format!("实例 {} 在端口 {port} 上不回答（{e}）", s.name))
                };
                set_link(&task, &live, link);
                nap(Duration::from_secs(2));
            }
        }
    }
}

// ---------------------------------------------------------------- stopping

/// Stops under way, by instance: closing an instance stops it in the background; opening it again (or
/// quitting) waits for that.
fn stops() -> &'static Mutex<Vec<(String, std::thread::JoinHandle<()>)>> {
    static S: Mutex<Vec<(String, std::thread::JoinHandle<()>)>> = Mutex::new(Vec::new());
    &S
}

/// Stops the instance on its machine (its engine goes with it and frees the GPU), in the background.
pub fn stop_instance(s: ConnSettings) {
    on_machine(s, "stop");
}

/// Deletes the instance on its machine with its backend (stopped first; the models stay), in the background.
pub fn remove_instance(s: ConnSettings) {
    on_machine(s, "rm");
}

fn on_machine(s: ConnSettings, what: &'static str) {
    if !s.has_backend() {
        return;
    }
    let key = s.key();
    let h = std::thread::spawn(move || {
        let _ = machine::backend_json(&s, &[what, &s.name], Duration::from_secs(45));
        if what == "rm" && cfg!(windows) && s.mode == Mode::Local {
            // (its program could not delete the folder it ran from)
            crate::local::drop_backend(&s, &s.name);
        }
    });
    stops().lock().unwrap_or_else(|p| p.into_inner()).push((key, h));
}

pub fn wait_stop(s: &ConnSettings) {
    let key = s.key();
    let mine: Vec<std::thread::JoinHandle<()>> = {
        let mut all = stops().lock().unwrap_or_else(|p| p.into_inner());
        let (m, rest): (Vec<_>, Vec<_>) = std::mem::take(&mut *all).into_iter().partition(|(k, _)| *k == key);
        *all = rest;
        m.into_iter().map(|(_, h)| h).collect()
    };
    for h in mine {
        let _ = h.join();
    }
}

/// Before the app leaves: the stops under way finish (a while at most; one on another machine a shorter one: with the network
/// gone nothing comes of it, and it is seen to there, see `hold`).
pub fn finish_stops(limit: Duration) {
    /// (a stop gives requests under way five seconds)
    const THERE: Duration = Duration::from_secs(9);
    let elsewhere = format!("{:?}|", Mode::Ssh);
    crate::services::quit();
    let t0 = Instant::now();
    while t0.elapsed() < limit {
        let short = t0.elapsed() > THERE && limit <= LEAVING;
        if stops().lock().unwrap_or_else(|p| p.into_inner()).iter().all(|(key, h)| h.is_finished() || short && key.starts_with(&elsewhere)) {
            return;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// How long the window's app waits for them.
pub const LEAVING: Duration = Duration::from_secs(20);

// ---------------------------------------------------------------- ssh

#[cfg(feature = "phone")]
pub fn open_tunnel(s: &ConnSettings, local: u16, remote: u16, err: Arc<Mutex<String>>) -> Result<Line, String> {
    crate::far::tunnel(s, local, remote, err).map(Line::Far)
}

#[cfg(not(feature = "phone"))]
pub fn open_tunnel(s: &ConnSettings, local: u16, remote: u16, err: Arc<Mutex<String>>) -> Result<Line, String> {
    let mut c = machine::ssh(s, false);
    c.args(["-T", "-o", "ExitOnForwardFailure=yes", "-o", "ControlMaster=no", "-o", "ControlPath=none", "-L"]);
    c.arg(format!("127.0.0.1:{local}:127.0.0.1:{remote}"));
    // (there as long as this app is, and no longer)
    c.arg(s.host.trim()).arg(hold::wait_command());
    c.stdin(Stdio::piped()).stdout(Stdio::null()).stderr(Stdio::piped());
    let mut child = c.spawn().map_err(|e| format!("启动 ssh 失败：{e}"))?;
    hold::keep_open(&mut child);
    if let Some(mut stderr) = child.stderr.take() {
        err.lock().unwrap_or_else(|p| p.into_inner()).clear();
        std::thread::spawn(move || {
            let mut buf = [0u8; 1024];
            while let Ok(n) = stderr.read(&mut buf) {
                if n == 0 {
                    break;
                }
                let mut e = err.lock().unwrap_or_else(|p| p.into_inner());
                e.push_str(&String::from_utf8_lossy(&buf[..n]));
                if e.len() > 4000 {
                    let cut = e.len() - 2000;
                    let at = (cut..e.len()).find(|i| e.is_char_boundary(*i)).unwrap_or(e.len());
                    e.drain(..at);
                }
            }
        });
    }
    Ok(Line::Program(child))
}

/// A word for the remote shell: quoted, with a leading `~/` left to it.
pub fn sh_quote(s: &str) -> String {
    let q = |t: &str| format!("'{}'", t.replace('\'', "'\\''"));
    match s.strip_prefix("~/") {
        Some(rest) => format!("\"$HOME\"/{}", q(rest)),
        None if s == "~" => "\"$HOME\"".to_owned(),
        None => q(s),
    }
}

// ---------------------------------------------------------------- the studio interface

/// The model files again (after new ones were copied in, say).
pub fn load_models(app: &mut App) {
    #[cfg(not(target_family = "wasm"))]
    if let Some(i) = app.current().filter(|i| !i.conn.has_backend()) {
        app.conn.models = crate::nodes::models(&i.conn).into();
        repaint();
        return;
    }
    let Some(ep) = app.conn.endpoint.clone() else { return };
    if app.demo || app.conn.models_busy {
        return;
    }
    app.conn.models_busy = true;
    let live = app.conn.live();
    app.spawn(move |task| {
        let r = ep.get_json("/studio/models");
        task.post(move |app| {
            app.conn.models_busy = false;
            if live.current()
                && let Ok(v) = r
            {
                app.conn.models = v.into();
            }
            repaint();
        });
    });
}

/// The end of the instance's log.
pub fn load_log(app: &mut App) {
    let Some(s) = app.conn_settings().filter(|s| s.has_backend()) else { return };
    app.conn.log = Some("…".into());
    repaint();
    app.spawn(move |task| {
        let host = s.machine();
        let r = machine::backend_run(&s, &["log", &s.name, "200"], Duration::from_secs(20)).map_err(|e| e.words(&host));
        task.post(move |app| {
            app.conn.log = Some(match r {
                Ok(t) if (t.out.trim().is_empty() && t.err.trim().is_empty()) => "（日志是空的）".into(),
                Ok(t) if t.ok => t.out,
                Ok(t) => format!("取不到日志：{}{}", t.out, t.err),
                Err(e) => format!("取不到日志：{e}"),
            });
            repaint();
        });
    });
}

/// Cancels a generation on the backend; with the connection lost, once it is back (blocking, a few minutes at most: after
/// that the backend is gone too).
pub fn cancel_remote(endpoint: &Endpoint, id: &str) {
    let since = Instant::now();
    while endpoint.post_json(&format!("/studio/generations/{id}/cancel"), &json!({})).is_err() && !endpoint.answers() && since.elapsed() < LOST {
        std::thread::sleep(Duration::from_secs(2));
    }
}

/// How long what is under way on a backend waits for a lost connection to come back: longer than a held instance does. (A phone's app
/// sleeps while something else is looked at, and the instance goes on with its work.)
pub const LOST: Duration = Duration::from_secs(if cfg!(feature = "phone") { 3600 } else { 240 });

/// The model lists as the backend told them, and which telling this is: what was worked out from them stands for as long as the number does
/// (see `graph::refresh_families`).
#[derive(Clone, Debug, Default)]
pub struct Lists {
    told: Value,
    /// 0: nothing told yet.
    pub state: u64,
    /// The compressed ones, by list and name (asked for with every frame a loader is drawn in).
    compressed: std::collections::HashSet<(String, String)>,
}

impl Lists {
    fn next_state() -> u64 {
        static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        LAST.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1
    }

    /// Whether one of these lists has the model of that name compressed.
    pub fn compressed(&self, lists: &[&str], name: &str) -> bool {
        !self.compressed.is_empty() && lists.iter().any(|l| self.compressed.contains(&((*l).to_owned(), name.to_owned())))
    }
}

impl From<Value> for Lists {
    fn from(told: Value) -> Self {
        let of = |(list, all): (&String, &Value)| all.as_array().into_iter().flatten().filter(|m| m["compressed"] == true).filter_map(|m| Some((list.clone(), m["name"].as_str()?.to_owned()))).collect::<Vec<_>>();
        let compressed = told.as_object().into_iter().flatten().flat_map(of).collect();
        Self { told, state: Self::next_state(), compressed }
    }
}

impl std::ops::Deref for Lists {
    type Target = Value;
    fn deref(&self) -> &Value {
        &self.told
    }
}

impl std::ops::DerefMut for Lists {
    fn deref_mut(&mut self) -> &mut Value {
        self.state = Self::next_state();
        &mut self.told
    }
}

/// The model lists, once per connection (the pickers ask when they are shown).
pub fn want_models(app: &mut App) {
    if app.demo || app.conn.models.is_object() || app.conn.models_busy || app.conn.link != Link::Online {
        return;
    }
    load_models(app);
}

// ---------------------------------------------------------------- the model lists

// The backend lists model files by what they are, read from their headers (wherever in ComfyUI's folders they sit):
// {diffusion_models: [{name, folder, role: dit, family, blocks, format, ..}], text_encoders, vae (role vae or
// audio_vae), loras (kind "" or control), other (files it cannot use)}.

/// The language model a service with none chosen runs, as the backend takes it: the first that it lists for them that runs.
pub fn first_llm(models: &Value) -> Option<&Value> {
    let entry = |n| model_entry(models, "llm", n).or_else(|| model_entry(models, "text_encoders", n));
    models["fit"]["language"].as_array()?.iter().filter_map(Value::as_str).filter_map(entry).find(|m| m["error"].is_null())
}

/// A model file's entry.
pub fn model_entry<'a>(models: &'a Value, kind: &str, name: &str) -> Option<&'a Value> {
    models[kind].as_array()?.iter().find(|m| m["name"].as_str() == Some(name))
}

/// The listed file a model name of before stands for (one relative to a ComfyUI folder, "x.safetensors" for
/// "diffusion_models/x.safetensors"; one of a file moved to a sub-folder): the one whose path ends with it, else the
/// one of its file name. None: listed as it is, or not there.
pub fn listed_name(models: &Value, kind: &str, name: &str) -> Option<String> {
    if name.is_empty() || model_entry(models, kind, name).is_some() {
        return None;
    }
    let names: Vec<&str> = entries(models, kind).filter_map(|m| m["name"].as_str()).collect();
    let file = |n: &str| n.rsplit('/').next().unwrap_or("").to_owned();
    let tail = format!("/{name}");
    names.iter().find(|n| n.ends_with(&tail)).or_else(|| names.iter().find(|n| file(n) == file(name))).map(|n| n.to_string())
}

fn entries<'a>(models: &'a Value, kind: &str) -> impl Iterator<Item = &'a Value> {
    models[kind].as_array().into_iter().flatten()
}

/// "MOSS-Image · int8 · 42 块": what a picker shows beside a file.
pub fn entry_words(m: &Value) -> String {
    // (a language model folder that does not run: why)
    if let Some(e) = m["error"].as_str() {
        return crate::i18n::from_backend(e);
    }
    let fam = m["family"].as_str().unwrap_or("");
    let mut parts: Vec<String> = Vec::new();
    if m["role"].as_str() == Some("llm") && !m["format"].as_str().unwrap_or("").contains("korat-llm") {
        parts.push("korat-llm".to_owned());
    }
    match m["family_name"].as_str() {
        // (for its videos as well as its pictures)
        _ if fam == "h3" && m["role"] == "lora" => parts.push("MiniMax H3".to_owned()),
        Some(n) if !n.is_empty() && n != "unknown" => parts.push(n.to_owned()),
        _ if !fam.is_empty() => parts.push(crate::form::family_display(fam).to_owned()),
        _ => {}
    }
    if m["role"].as_str() == Some("audio_vae") || fam == "h3a" {
        parts.push("音频".to_owned());
    }
    if m["kind"].as_str() == Some("control") {
        parts.push("颜色 / 深度控制".to_owned());
    }
    if fam == "h3v" && m["role"] == "vae" && m["name"].as_str().is_some_and(|n| n.to_lowercase().contains("-x2-")) {
        parts.push("输出 2 倍尺寸".to_owned());
    }
    match (fam, m["kind"].as_str()) {
        ("h3v", Some("first")) => parts.push("首尾帧".to_owned()),
        ("h3v", Some("ref")) => parts.push("参考生视频".to_owned()),
        _ => {}
    }
    if let Some(f) = m["format"].as_str().filter(|f| !f.is_empty()) {
        parts.push(f.to_owned());
    }
    if let Some(b) = m["blocks"].as_u64().filter(|b| *b > 0) {
        parts.push(format!("{b} 块"));
    }
    if m["pe"].as_bool() == Some(true) || m["extra"]["pe"].as_bool() == Some(true) {
        parts.push("可做提示词增强".to_owned());
    }
    parts.join(" · ")
}

#[cfg(test)]
mod tests {
    use super::{ConnSettings, words};

    #[test]
    fn options_are_a_command_lines_words() {
        assert_eq!(words("  --port 8200 --models-directory '/a b/c' --x=\"d e\" ''"), ["--port", "8200", "--models-directory", "/a b/c", "--x=d e", ""]);
        let s = ConnSettings { name: "a".into(), args: "--disable-metadata".into(), ..ConnSettings::default() };
        assert_eq!(s.start_words(), ["start", "a", "--disable-metadata"]);
        assert_eq!(serde_json::from_value::<ConnSettings>(serde_json::to_value(&s).unwrap()).unwrap(), s);
    }

    /// None chosen: the first that runs of those the backend lists for texts (its `nodes::facts`), a folder before a file; one that does not says why.
    #[test]
    fn the_first_language_model_that_runs() {
        let mut m = serde_json::json!({
            "llm": [{"name": "Qwen4-35B-A3B", "dir": "/m/llm", "role": "llm"}, {"name": "qwen3.5-9b", "dir": "/m/llm", "role": "llm"}],
            "text_encoders": [{"name": "qwen3.5_9b_int8.safetensors", "dir": "/m/text_encoders", "pe": true}, {"name": "qwen3vl_4b.safetensors", "dir": "/m/text_encoders", "pe": false}],
            "fit": {"language": ["Qwen4-35B-A3B", "qwen3.5-9b", "qwen3.5_9b_int8.safetensors"]}
        });
        assert_eq!(super::first_llm(&m).unwrap()["name"], "Qwen4-35B-A3B");
        m["llm"][0]["error"] = serde_json::json!("its architecture llama is not supported");
        assert_eq!(super::first_llm(&m).unwrap()["name"], "qwen3.5-9b");
        assert_eq!(super::entry_words(&m["llm"][0]), "不支持它的架构 llama");
        m["llm"] = serde_json::json!([]);
        assert_eq!(super::first_llm(&m).unwrap()["name"], "qwen3.5_9b_int8.safetensors");
    }

    use super::*;

    #[test]
    fn who_waits_can_be_woken() {
        let t = Instant::now();
        nap(Duration::from_millis(30));
        assert!(t.elapsed() >= Duration::from_millis(30));
        let waits = std::thread::spawn(|| nap(Duration::from_secs(20)));
        std::thread::sleep(Duration::from_millis(200));
        poke();
        waits.join().unwrap();
        // (it came while this was at something else)
        nap(Duration::from_secs(20));
        assert!(t.elapsed() < Duration::from_secs(10));
    }

    /// The whole way with a phone's own ssh, to a machine with an instance called `far` that nothing else uses: KORAT_FAR_AT is
    /// `user@host:port`, KORAT_FAR_HOME its folder there, KORAT_FAR_KEY the file of a key it lets in.
    #[test]
    #[cfg(feature = "phone")]
    #[ignore = "needs a machine with an instance"]
    fn an_instance_over_a_phones_ssh() {
        let var = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("{k}"));
        let dir = std::env::temp_dir().join(format!("korat-phone-{}", std::process::id()));
        crate::far::keep_in(&dir);
        let at = var("KORAT_FAR_AT");
        let (host, port) = at.rsplit_once(':').unwrap();
        let s = ConnSettings { host: host.into(), ssh_options: format!("-p {port}"), key: var("KORAT_FAR_KEY"), home: var("KORAT_FAR_HOME"), name: "far".into(), ..ConnSettings::default() };
        assert_eq!(machine::probe(&s, false).err(), Some(machine::Reach::HostKey));
        assert!(machine::probe(&s, true).ok().unwrap().instance("far").is_some());
        let there = |script: &str| machine::run_script(&s, &format!("cd {} && {script}", sh_quote(&s.home)), None, Duration::from_secs(20), false, |_, _| {}).ok().unwrap().out.trim().to_owned();
        let mut app = App::new(dir, Arc::new(|| {}));
        #[track_caller]
        fn until(app: &mut App, what: &str, secs: u64, done: impl Fn(&App) -> bool) {
            let t = Instant::now();
            while !done(app) {
                app.tick();
                assert!(t.elapsed() < Duration::from_secs(secs), "{what}: {:?}", app.conn.link);
                std::thread::sleep(Duration::from_millis(5));
            }
            println!("{what}: {:.2} s", t.elapsed().as_secs_f32());
        }
        let online = |app: &App| app.conn.link == Link::Online && app.conn.endpoint.is_some();
        let id = crate::instances::add(&mut app, "far".into(), s.clone());
        crate::instances::open(&mut app, id);
        until(&mut app, "started and open", 60, online);
        assert!(ours(&app));
        let pid = there("cat run/far.pid");
        // (the app was away for a moment: its sockets are dead)
        let (held, base) = (there("cat run/far.hold"), app.conn.endpoint.clone().unwrap().base);
        crate::far::reset();
        poke();
        assert!(app.conn.endpoint.as_ref().unwrap().answers());
        until(&mut app, "held anew", 10, |_| there("cat run/far.hold") != held);
        until(&mut app, "still open", 10, online);
        assert_eq!(app.conn.endpoint.clone().unwrap().base, base);
        // (gone for longer than a window would be waited for: it runs on, and is this one's again)
        shutdown(&mut app);
        app.conn.link = Link::Idle;
        std::thread::sleep(Duration::from_secs(45));
        assert_eq!(there("cat run/far.pid"), pid);
        connect(&mut app);
        until(&mut app, "open again", 20, online);
        assert!(ours(&app) && there("cat run/far.pid") == pid && there("tr '\\0' ' ' < /proc/$(cat run/far.pid)/cmdline").contains("far.toml"));
        // (stopped, and left again and again while it starts)
        stop_instance(s.clone());
        finish_stops(Duration::from_secs(60));
        connect(&mut app);
        for _ in 0..15 {
            std::thread::sleep(Duration::from_millis(70));
            app.tick();
            crate::far::reset();
            poke();
        }
        until(&mut app, "started in between", 60, online);
        until(&mut app, "and held", 20, ours);
        assert!(there("cat run/far.pid") != pid && !there("cat run/far.pid").is_empty());
        shutdown(&mut app);
        stop_instance(s.clone());
        finish_stops(Duration::from_secs(60));
        assert!(matches!(find(&s), Found::Stopped));
    }

    #[test]
    fn remote_words_are_quoted() {
        assert_eq!(sh_quote("~/Korat/x y"), "\"$HOME\"/'Korat/x y'");
        assert_eq!(sh_quote("it's"), "'it'\\''s'");
    }

    #[test]
    fn current_settings_only() {
        let remote: ConnSettings = serde_json::from_str(r#"{"ssh_host":"box","deployment":"unused"}"#).unwrap();
        assert!(remote.host.is_empty() && remote.name.is_empty());
        assert!(serde_json::from_str::<ConnSettings>(r#"{"mode":"api"}"#).is_err());
        let new = ConnSettings { host: "ubuntu".into(), name: "moss".into(), ..ConnSettings::default() };
        let back: ConnSettings = serde_json::from_str(&serde_json::to_string(&new).unwrap()).unwrap();
        assert_eq!(back, new);
    }

    #[test]
    fn key_out_of_the_ssh_options() {
        let read = |j: &str| -> (String, String) {
            let c: ConnSettings = serde_json::from_str(j).unwrap();
            (c.key, c.ssh_options)
        };
        let pair = |k: &str, o: &str| (k.to_owned(), o.to_owned());
        assert_eq!(read(r#"{"host": "b", "ssh_options": "-p 2222 -i ~/.ssh/box"}"#), pair("~/.ssh/box", "-p 2222"));
        assert_eq!(read(r#"{"host": "b", "ssh_options": "-i~/k -o IdentitiesOnly=yes"}"#), pair("~/k", "-o IdentitiesOnly=yes"));
        assert_eq!(read(r#"{"host": "b", "key": "~/a", "ssh_options": "-i ~/b"}"#), pair("~/a", "-i ~/b"));
        assert_eq!(read(r#"{"host": "b", "ssh_options": "-p 22"}"#), pair("", "-p 22"));
        // the ssh command, made and read back
        let c: ConnSettings = serde_json::from_str(r#"{"host": "me@box", "key": "~/.ssh/box", "ssh_options": "-p 2222  -J jump"}"#).unwrap();
        assert_eq!(c.ssh_command(), "ssh -i ~/.ssh/box -p 2222 -J jump me@box");
        let t = |h: &str, k: &str, o: &str| (h.to_owned(), k.to_owned(), o.to_owned());
        assert_eq!(korat_parts::ssh::split_command(&c.ssh_command()), t("me@box", "~/.ssh/box", "-p 2222 -J jump"));
        assert_eq!(korat_parts::ssh::split_command("ssh -p2222 -v box uptime"), t("box", "", "-p2222 -v"));
        assert_eq!(korat_parts::ssh::split_command("-o StrictHostKeyChecking=no -i~/k u@h"), t("u@h", "~/k", "-o StrictHostKeyChecking=no"));
        assert_eq!(korat_parts::ssh::split_command("ssh"), t("", "", ""));
    }
}
