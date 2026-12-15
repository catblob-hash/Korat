//! Reaching an instance: a backend on this machine (Local) or on another one over SSH, known by the machine and its
//! name there. Opening an instance starts it (`korat-serve start`, the backend decides how), opens an `ssh -L` tunnel
//! to its studio port (over SSH) and reads `/studio/info`; closing it (another opened, or the window closed) stops it. The app never uses the
//! inference API: it works like ComfyUI, every job naming its own models.
//!
//! Pictures and their parameters stay on this machine.

use std::collections::HashMap;
use std::io::Read;
use std::process::{Child, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use fluent::el::repaint;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::app::{App, Task};
use crate::machine;
use crate::net::{self, Endpoint};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    Local,
    /// (settings from before, with the API mode, read as SSH)
    #[default]
    #[serde(other)]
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
}

/// Settings as files of any version have them.
#[derive(Default, Deserialize)]
#[serde(default)]
struct RawConn {
    mode: Mode,
    host: Option<String>,
    name: Option<String>,
    /// (what an instance was called before: a deployment)
    deployment: Option<String>,
    key: String,
    ssh_options: String,
    home: String,
    // ---- before the backend had a home: every path and port was the app's to know
    ssh_host: String,
    ssh_bin: String,
    ssh_config: String,
    ssh_service: String,
    local_bin: String,
    local_config: String,
    local_service: String,
}

/// A file path given for an instance: its file's stem.
fn stem_of(d: &str) -> String {
    let d = d.trim();
    if d.contains('/') || d.ends_with(".toml") { std::path::Path::new(d).file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default() } else { d.to_owned() }
}

impl From<RawConn> for ConnSettings {
    fn from(r: RawConn) -> Self {
        let ssh = r.mode == Mode::Ssh;
        let pick = |a: &str, b: &str| if ssh { a.trim().to_owned() } else { b.trim().to_owned() };
        // (the backend program an instance named once is not kept: an instance runs the one installed)
        let service = pick(&r.ssh_service, &r.local_service);
        let old_dep = match pick(&r.ssh_config, &r.local_config) {
            c if !c.is_empty() => c,
            _ => service.strip_prefix("korat-serve@").map(|s| s.trim_end_matches(".service").to_owned()).unwrap_or_default(),
        };
        // (a key was one of the ssh options before it had a field)
        let (key, ssh_options) = if r.key.trim().is_empty() { split_key(&r.ssh_options) } else { (r.key.trim().to_owned(), r.ssh_options) };
        ConnSettings { mode: r.mode, host: r.host.unwrap_or(r.ssh_host).trim().to_owned(), name: stem_of(&r.name.or(r.deployment).unwrap_or(old_dep)), key, ssh_options, home: r.home }
    }
}

/// ssh's options that take a value (`-p 2222`, `-p2222`).
const SSH_VALUED: &str = "BbcDEeFIiJLlmOoPpQRSWw";

/// An ssh command line as (host, key, the other options): `ssh -p 2222 -i ~/.ssh/box user@box` -> ("user@box",
/// "~/.ssh/box", "-p 2222"). A remote command after the host is dropped.
pub fn parse_ssh_command(cmd: &str) -> (String, String, String) {
    let words: Vec<&str> = cmd.split_whitespace().collect();
    let mut i = usize::from(words.first().is_some_and(|w| *w == "ssh" || w.ends_with("/ssh")));
    let (mut host, mut key, mut rest) = (String::new(), String::new(), Vec::new());
    while i < words.len() {
        let w = words[i];
        i += 1;
        if let Some(flags) = w.strip_prefix('-').filter(|f| !f.is_empty()) {
            let c = flags.chars().next().unwrap_or(' ');
            if SSH_VALUED.contains(c) {
                let value = if flags.len() > 1 {
                    flags[c.len_utf8()..].to_owned()
                } else {
                    i += 1;
                    words.get(i - 1).map(|v| (*v).to_owned()).unwrap_or_default()
                };
                if c == 'i' && key.is_empty() {
                    key = value;
                } else if flags.len() > 1 {
                    rest.push(w.to_owned());
                } else {
                    rest.push(format!("{w} {value}").trim().to_owned());
                }
            } else {
                rest.push(w.to_owned());
            }
            continue;
        }
        if host.is_empty() {
            host = w.to_owned();
        } else {
            break;
        }
    }
    (host, key, rest.join(" "))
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

impl ConnSettings {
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
            Mode::Ssh if self.host.trim().is_empty() => "（没填主机）".into(),
            Mode::Ssh => self.host.trim().to_owned(),
        }
    }

    /// Which machine, for telling stops and starts of the same instance apart.
    fn key(&self) -> String {
        format!("{:?}|{}|{}|{}", self.mode, self.host.trim(), self.home.trim(), self.name)
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub enum Link {
    #[default]
    Idle,
    /// What is being done.
    Connecting(String),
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
    pub models: Value,
    pub models_busy: bool,
    /// A setup (by its JSON) as `/studio/describe` checked it, or why it does not go.
    pub described: HashMap<String, Result<Value, String>>,
    /// The end of the backend's log, after it did not start (or when asked for).
    pub log: Option<String>,
    /// The backend version the instance runs.
    pub backend_version: String,
    generation: Arc<AtomicU64>,
    tunnel: Arc<Mutex<Option<(Child, u16)>>>,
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

fn kill(tunnel: &Mutex<Option<(Child, u16)>>) {
    if let Some((mut c, _)) = tunnel.lock().unwrap_or_else(|p| p.into_inner()).take() {
        let _ = c.kill();
        let _ = c.wait();
    }
}

/// Lets go of the connection: its loop ends, its tunnel closes (the backend keeps running).
pub fn shutdown(app: &mut App) {
    app.conn.generation.fetch_add(1, Ordering::SeqCst);
    kill(&app.conn.tunnel);
}

/// (Re)connects to the open instance: starts it when it is not running. A loop for an older connection stops at its
/// next turn.
pub fn connect(app: &mut App) {
    if app.demo {
        return;
    }
    let Some(s) = app.conn_settings() else { return };
    shutdown(app);
    let live = app.conn.live();
    let tunnel = app.conn.tunnel.clone();
    app.conn.info = Value::Null;
    app.conn.described.clear();
    app.conn.endpoint = None;
    app.conn.log = None;
    app.conn.link = Link::Connecting("连接中".into());
    app.spawn(move |task| connection_loop(task, s, live, tunnel));
    repaint();
}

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
enum Found {
    /// (studio port, the backend version it runs)
    Running(u16, String),
    Stopped,
    Missing(Link),
}

fn find(s: &ConnSettings) -> Found {
    let ls = match machine::backend_json(s, &["ls"], Duration::from_secs(30)) {
        Ok(v) => v,
        Err(e) if e == machine::NOT_INSTALLED => return Found::Missing(Link::NeedsSetup(format!("{} 上没有后端了：在实例列表里新建一个实例", s.machine()))),
        Err(e) if e == machine::OLD_BACKEND => return Found::Missing(Link::NeedsSetup(e)),
        Err(e) if e.contains("要密码登录") || e.contains("主机密钥") => return Found::Missing(Link::NeedsSetup(e)),
        Err(e) => return Found::Missing(Link::Down(e)),
    };
    if !ls["api"].as_u64().is_some_and(crate::releases::api_ok) {
        let newer = ls["api"].as_u64().is_some_and(|a| a > crate::releases::API_MAX);
        return Found::Missing(Link::NeedsSetup(if newer {
            format!("{} 上的后端（{}）比这个 app 新：更新 app", s.machine(), ls["version"].as_str().unwrap_or("?"))
        } else {
            format!("{} 上的后端（{}）太旧：在实例列表里给它换一个新版本", s.machine(), ls["version"].as_str().unwrap_or("?"))
        }));
    }
    let list = ls["instances"].as_array().cloned().unwrap_or_default();
    match list.iter().find(|d| d["name"].as_str() == Some(s.name.as_str())) {
        None => Found::Missing(Link::NeedsSetup(format!("{} 上没有叫 {} 的实例了（被删掉了？）", s.machine(), s.name))),
        Some(d) if d["error"].is_string() => Found::Missing(Link::Down(format!("实例 {} 的设置文件有错：{}", s.name, d["error"].as_str().unwrap_or("")))),
        Some(d) if d["running"].as_bool() == Some(true) => match d["port"].as_u64() {
            Some(p) => Found::Running(p as u16, d["version"].as_str().unwrap_or("").to_owned()),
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

fn connection_loop(task: Task, s: ConnSettings, live: Live, tunnel: Arc<Mutex<Option<(Child, u16)>>>) {
    if s.mode == Mode::Ssh && s.host.trim().is_empty() {
        return set_link(&task, &live, Link::NeedsSetup("这个实例没填主机".into()));
    }
    // (a stop of this instance still under way: it was closed a moment ago)
    wait_stop(&s);
    // over ssh the local end stays put while the port there may change (a restart)
    let local_port = match s.mode {
        Mode::Ssh => match net::free_port() {
            Some(p) => p,
            None => return set_link(&task, &live, Link::Down("本机找不到空闲端口".into())),
        },
        Mode::Local => 0,
    };
    let ssh_err = Arc::new(Mutex::new(String::new()));
    let mut starts = 0;
    while live.current() {
        set_link(&task, &live, Link::Connecting(format!("在 {} 上找实例 {}", s.machine(), s.name)));
        let port = match find(&s) {
            Found::Running(p, version) => {
                let l = live.clone();
                task.post(move |app| {
                    if l.current() {
                        app.conn.backend_version = version;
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
                        app.conn.link = Link::Down("后端起来又停了（日志在下面）".into());
                        repaint();
                    }
                });
                return;
            }
            Found::Stopped => {
                starts += 1;
                set_link(&task, &live, Link::Connecting(format!("启动 {} 上的实例 {}", s.machine(), s.name)));
                if let Err(e) = machine::backend_json(&s, &["start", &s.name], Duration::from_secs(180)) {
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
                std::thread::sleep(Duration::from_secs(5));
                continue;
            }
        };
        let endpoint = Endpoint { base: format!("http://127.0.0.1:{}", if s.mode == Mode::Ssh { local_port } else { port }), key: String::new() };
        let mut tunnel_since = None;
        if s.mode == Mode::Ssh {
            let mut slot = tunnel.lock().unwrap_or_else(|p| p.into_inner());
            let alive = slot.as_mut().is_some_and(|(c, p)| *p == port && matches!(c.try_wait(), Ok(None)));
            if !alive {
                if let Some((mut c, _)) = slot.take() {
                    let _ = c.kill();
                    let _ = c.wait();
                }
                drop(slot);
                set_link(&task, &live, Link::Connecting(format!("打开到 {} 的 SSH 隧道", s.host.trim())));
                match open_tunnel(&s, local_port, port, ssh_err.clone()) {
                    Ok(child) => {
                        *tunnel.lock().unwrap_or_else(|p| p.into_inner()) = Some((child, port));
                        tunnel_since = Some(Instant::now());
                    }
                    Err(e) => {
                        set_link(&task, &live, Link::Down(e));
                        std::thread::sleep(Duration::from_secs(3));
                        continue;
                    }
                }
            }
        }
        // the interface answers (a fresh tunnel takes a moment)
        let mut answer = endpoint.get_json("/studio/info");
        while answer.is_err() && live.current() && tunnel_since.is_some_and(|t: Instant| t.elapsed() < Duration::from_secs(8)) {
            std::thread::sleep(Duration::from_millis(250));
            answer = endpoint.get_json("/studio/info");
        }
        match answer {
            Ok(info) => {
                let (l, ep) = (live.clone(), endpoint.clone());
                task.post(move |app| {
                    if l.current() {
                        app.conn.models = info["models"].clone();
                        app.conn.info = info;
                        app.conn.endpoint = Some(ep);
                        app.conn.link = Link::Online;
                        repaint();
                    }
                });
                // still there? (a backend that went away is started again, a few times at most)
                while live.current() {
                    std::thread::sleep(Duration::from_secs(3));
                    if !live.current() || endpoint.get_json("/health").is_err() {
                        break;
                    }
                }
                if !live.current() {
                    return;
                }
                set_link(&task, &live, Link::Connecting("后端断开了，重新连接".into()));
                std::thread::sleep(Duration::from_millis(500));
            }
            Err(e) => {
                let tunnel_down = s.mode == Mode::Ssh && !tunnel.lock().unwrap_or_else(|p| p.into_inner()).as_mut().is_some_and(|(c, _)| matches!(c.try_wait(), Ok(None)));
                let link = if tunnel_down {
                    let err = ssh_err.lock().unwrap_or_else(|p| p.into_inner()).trim().to_owned();
                    Link::Down(if err.is_empty() { format!("SSH 隧道断了：{e}") } else { format!("SSH：{err}") })
                } else {
                    Link::Down(format!("实例 {} 在端口 {port} 上不回答（{e}）", s.name))
                };
                set_link(&task, &live, link);
                std::thread::sleep(Duration::from_secs(2));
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
    let key = s.key();
    let h = std::thread::spawn(move || {
        let _ = machine::backend_json(&s, &[what, &s.name], Duration::from_secs(60));
        if what == "rm" && machine::native(&s) {
            // (its program could not delete the folder it ran from)
            crate::local::drop_backend(&s, &s.name);
        }
    });
    stops().lock().unwrap_or_else(|p| p.into_inner()).push((key, h));
}

fn wait_stop(s: &ConnSettings) {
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

/// Before the app leaves: the stops under way finish (a while at most).
pub fn finish_stops(limit: Duration) {
    let t0 = Instant::now();
    while t0.elapsed() < limit {
        if stops().lock().unwrap_or_else(|p| p.into_inner()).iter().all(|(_, h)| h.is_finished()) {
            return;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

// ---------------------------------------------------------------- ssh

fn open_tunnel(s: &ConnSettings, local: u16, remote: u16, err: Arc<Mutex<String>>) -> Result<Child, String> {
    let mut c = machine::ssh(s, false);
    c.args(["-N", "-o", "ExitOnForwardFailure=yes", "-o", "ControlMaster=no", "-o", "ControlPath=none", "-L"]);
    c.arg(format!("127.0.0.1:{local}:127.0.0.1:{remote}"));
    c.arg(s.host.trim());
    c.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::piped());
    let mut child = c.spawn().map_err(|e| format!("启动 ssh 失败：{e}"))?;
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
    Ok(child)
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
                app.conn.models = v;
            }
            repaint();
        });
    });
}

/// The end of the instance's log.
pub fn load_log(app: &mut App) {
    let Some(s) = app.conn_settings() else { return };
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

/// Cancels a generation on the backend.
pub fn cancel_remote(endpoint: &Endpoint, id: &str) {
    let _ = endpoint.post_json(&format!("/studio/generations/{id}/cancel"), &json!({}));
}

/// The model lists, once per connection (the pickers ask when they are shown).
pub fn want_models(app: &mut App) {
    if app.demo || app.conn.models.is_object() || app.conn.models_busy || app.conn.link != Link::Online {
        return;
    }
    load_models(app);
}

// ---------------------------------------------------------------- the model lists

/// The file names of a kind of model (of a family, `None` = all).
pub fn model_names(models: &Value, kind: &str, family: Option<&str>) -> Vec<String> {
    models[kind].as_array().map(|a| a.iter().filter(|m| family.is_none_or(|f| m["family"].as_str() == Some(f) || (f == "h3v" && m["family"].as_str() == Some("h3")))).filter_map(|m| m["name"].as_str().map(str::to_owned)).collect()).unwrap_or_default()
}

/// The text encoders a family takes, as korat-serve's `te_fits` matches them (Ideogram 4.6 reads Qwen-Image 2.1's
/// Qwen3-VL-8B, MiniMax H3 audio-video H3's; "" = all).
pub fn te_names(models: &Value, family: &str) -> Vec<String> {
    let want = match family {
        "ideogram" => "qwen",
        "h3v" => "h3",
        f => f,
    };
    model_names(models, "text_encoders", (!want.is_empty()).then_some(want))
}

/// The language models the backend generates text with: the model folders it runs on korat-llm (its LLM engine),
/// then the text encoders with their lm_head (on the image engine; these see pictures) but the files of those folders
/// (the folder stands for them).
pub fn llm_names(models: &Value) -> Vec<String> {
    let folders: Vec<&Value> = entries(models, "llm").collect();
    let inside = |m: &Value| folders.iter().any(|f| f["dir"] == m["dir"] && m["name"].as_str().zip(f["name"].as_str()).is_some_and(|(n, d)| n.starts_with(&format!("{d}/"))));
    let mut v: Vec<String> = folders.iter().filter_map(|m| name_of(m)).collect();
    v.extend(entries(models, "text_encoders").filter(|m| (m["pe"] == true || m["extra"]["pe"] == true) && !inside(m)).filter_map(name_of));
    v
}

pub fn model_family(models: &Value, kind: &str, name: &str) -> String {
    models[kind].as_array().and_then(|a| a.iter().find(|m| m["name"].as_str() == Some(name))).and_then(|m| m["family"].as_str()).unwrap_or("").to_owned()
}

// The backend lists model files by what they are, read from their headers (wherever in ComfyUI's folders they sit):
// {diffusion_models: [{name, folder, role: dit, family, blocks, format, ..}], text_encoders, vae (role vae or
// audio_vae), loras (kind "" or control), other (files it cannot use)}.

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

fn name_of(m: &Value) -> Option<String> {
    m["name"].as_str().map(str::to_owned)
}

/// Diffusion models the engine runs (a family it knows).
pub fn dit_names(models: &Value) -> Vec<String> {
    entries(models, "diffusion_models").filter(|m| m["role"].as_str().is_none_or(|r| r == "dit") && m["family"].as_str().is_some_and(|f| !f.is_empty())).filter_map(name_of).collect()
}

/// Diffusion models and refiners the engine runs (a family it knows): what a Load Model offers.
pub fn diffusion_names(models: &Value) -> Vec<String> {
    entries(models, "diffusion_models").filter(|m| m["role"].as_str().is_none_or(|r| r == "dit" || r == "refiner") && m["family"].as_str().is_some_and(|f| !f.is_empty())).filter_map(name_of).collect()
}

/// The family of the VAE a model family decodes with (korat-serve's `vae_family_for`: Ideogram uses MOSS-Image's
/// FLUX.2 VAE, Vidu S3 Wan2.2's).
pub fn vae_family_for(family: &str) -> &str {
    match family {
        "ideogram" => "moss",
        "vidu" => "wan22",
        f => f,
    }
}

/// The image VAEs of a family (not the audio VAE of MiniMax H3; "" = every image VAE).
pub fn vae_names(models: &Value, family: &str) -> Vec<String> {
    let want = vae_family_for(family);
    entries(models, "vae").filter(|m| m["role"].as_str() != Some("audio_vae") && !matches!(m["family"].as_str(), Some("h3a" | "dac" | "lightvae")) && (want.is_empty() || m["family"].as_str() == Some(want))).filter_map(name_of).collect()
}

/// What a Load VAE offers for a family: its VAEs, then the audio VAE, LightVAE decoder and audio encoder it also uses
/// ("" = every VAE and audio encoder).
pub fn vae_choices(models: &Value, family: &str) -> Vec<String> {
    let extra: &[&str] = match family {
        "h3v" => &["h3a"],
        "vidu" => &["lightvae", "dac", "w2v"],
        _ => &[],
    };
    let mut v = vae_names(models, family);
    let fits = |m: &&Value| family.is_empty() || m["family"].as_str().is_some_and(|f| extra.contains(&f));
    for kind in ["vae", "audio_encoders"] {
        for n in entries(models, kind).filter(fits).filter_map(name_of) {
            if !v.contains(&n) {
                v.push(n);
            }
        }
    }
    v
}

/// LoRA files of a family a model loader can take ("" = all), the colour / depth control LoRA among them (a colour or
/// depth map into the encoder needs it).
pub fn lora_files(models: &Value, family: &str) -> Vec<String> {
    entries(models, "loras").filter(|m| family.is_empty() || m["family"].as_str().is_none_or(|f| f.is_empty() || f == family)).filter_map(name_of).collect()
}

/// "MOSS-Image · int8 · 42 块": what a picker shows beside a file.
pub fn entry_words(m: &Value) -> String {
    let fam = m["family"].as_str().unwrap_or("");
    let mut parts: Vec<String> = Vec::new();
    if m["role"].as_str() == Some("llm") && !m["format"].as_str().unwrap_or("").contains("korat-llm") {
        parts.push("korat-llm".to_owned());
    }
    match m["family_name"].as_str() {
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
    /// What a model loader offers per family, on the families the backend gives real files (a ComfyUI-Shared folder):
    /// every VAE of a family is there (the Qwen-Image 2.1 VAE has Wan2.2's keys: the backend tells it apart).
    /// Text generation lists the language model folders first, then the files with their lm_head outside them.
    #[test]
    fn language_models_folders_first() {
        let m = serde_json::json!({
            "llm": [{"name": "Qwen4-35B-A3B", "dir": "/m/llm", "role": "llm"}, {"name": "qwen3.5-9b", "dir": "/m/llm", "role": "llm"}],
            "text_encoders": [
                {"name": "qwen3.5_9b_int8.safetensors", "dir": "/m/text_encoders", "pe": true},
                {"name": "qwen3vl_4b.safetensors", "dir": "/m/text_encoders", "pe": false},
                {"name": "Qwen4-35B-A3B/model.safetensors.index.json", "dir": "/m/llm", "extra": {"pe": true}},
                {"name": "qwen3.5-9b/model.safetensors", "dir": "/m/llm", "pe": true},
                {"name": "qwen3.5-9b/model.safetensors", "dir": "/other/text_encoders", "pe": true}
            ]
        });
        assert_eq!(super::llm_names(&m), ["Qwen4-35B-A3B", "qwen3.5-9b", "qwen3.5_9b_int8.safetensors", "qwen3.5-9b/model.safetensors"]);
    }

    #[test]
    fn pickers_per_family() {
        let e = |name: &str, role: &str, family: &str| serde_json::json!({"name": name, "role": role, "family": family});
        let models = serde_json::json!({
            "text_encoders": [e("qwen3.5_9b.safetensors", "te", "moss"), e("qwen3vl_8b.safetensors", "te", "qwen"), e("qwen3vl_32b_h3.safetensors", "te", "h3"), e("pe_27b.safetensors", "te", "")],
            "vae": [e("h3_video_vae.safetensors", "vae", "h3v"), e("h3_audio_vae.safetensors", "audio_vae", "h3a"), e("qwen_2.1_vae.safetensors", "vae", "qwen"),
                    e("flux2-vae.safetensors", "vae", "moss"), e("h3_image_vae.safetensors", "vae", "h3")],
        });
        assert_eq!(super::te_names(&models, "ideogram"), ["qwen3vl_8b.safetensors"]);
        assert_eq!(super::te_names(&models, "h3v"), ["qwen3vl_32b_h3.safetensors"]);
        assert_eq!(super::te_names(&models, "moss"), ["qwen3.5_9b.safetensors"]);
        assert_eq!(super::te_names(&models, "").len(), 4);
        assert_eq!(super::vae_choices(&models, "qwen"), ["qwen_2.1_vae.safetensors"]);
        assert_eq!(super::vae_choices(&models, "ideogram"), ["flux2-vae.safetensors"]);
        assert_eq!(super::vae_choices(&models, "moss"), ["flux2-vae.safetensors"]);
        assert_eq!(super::vae_choices(&models, "h3"), ["h3_image_vae.safetensors"]);
        assert_eq!(super::vae_choices(&models, "h3v"), ["h3_video_vae.safetensors", "h3_audio_vae.safetensors"]);
        assert_eq!(super::vae_choices(&models, "").len(), 5);
    }

    use super::*;

    #[test]
    fn remote_words_are_quoted() {
        assert_eq!(sh_quote("~/Korat/x y"), "\"$HOME\"/'Korat/x y'");
        assert_eq!(sh_quote("it's"), "'it'\\''s'");
    }

    #[test]
    fn settings_of_before() {
        let old: ConnSettings =
            serde_json::from_str(r#"{"mode": "ssh", "ssh_host": "ubuntu", "ssh_port": "8330", "ssh_key": "k", "ssh_bin": "~/MewfyUI-accel2/target/release/korat-serve", "ssh_config": "~/accel2/serve/moss.toml", "local_bin": "korat-serve"}"#).unwrap();
        assert_eq!((old.host.as_str(), old.name.as_str()), ("ubuntu", "moss"));
        let default_bin: ConnSettings = serde_json::from_str(r#"{"ssh_host": "box", "ssh_bin": "~/MewfyUI/target/release/mewfy-serve", "ssh_service": "korat-serve@qwen"}"#).unwrap();
        assert_eq!(default_bin.name.as_str(), "qwen");
        let dep: ConnSettings = serde_json::from_str(r#"{"mode": "ssh", "host": "ubuntu", "deployment": "korat", "api_key": ""}"#).unwrap();
        assert_eq!(dep.name, "korat");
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
        assert_eq!(parse_ssh_command(&c.ssh_command()), t("me@box", "~/.ssh/box", "-p 2222 -J jump"));
        assert_eq!(parse_ssh_command("ssh -p2222 -v box uptime"), t("box", "", "-p2222 -v"));
        assert_eq!(parse_ssh_command("-o StrictHostKeyChecking=no -i~/k u@h"), t("u@h", "~/k", "-o StrictHostKeyChecking=no"));
        assert_eq!(parse_ssh_command("ssh"), t("", "", ""));
    }
}
