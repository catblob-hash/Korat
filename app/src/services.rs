//! What the instances offer on their gateways ("网关" nodes): language models ("LLM 服务" nodes), for the Agent and for
//! other programs on this computer, and pieces of graphs as MCP tools ("MCP 工具" nodes), for other programs: to
//! Korat's own Agent those are tools of its own, with no gateway between (`workflow_tools`).
//!
//! A service node is on while it is in one of its instance's tabs and a language model's loader is wired to it: that says all of the model (its file, its LoRAs, its line of options). The open
//! instance is told its set (POST /studio/services) when it comes up and whenever the nodes change. A gateway node's port answers for what is on it: `/v1` its models, each in the API protocol its
//! service has (OpenAI's Chat Completions or Responses, Anthropic's Messages, or all of them), `/mcp` its tools.
//!
//! The Agent is one for the whole app, whichever instance is open. The LLM services of every instance, open or not, on a gateway or on none, in any protocol,
//! are behind one address of its own (`Gate::All`), on a port of its own with a key made new at every start, which
//! the Agent is told (`for_agent`), in a header as these APIs have it or as the first part of the path (`/<key>/v1/…`).
//! A request goes to the instance whose service it names; one that is not open starts in the background for it, and
//! stops again when nothing has asked for a while. The instances of one machine take turns on its GPU, requests and the
//! open instance's runs alike (`Turn`). A tool runs a piece of a graph the window has loaded, so only the open
//! instance's are on their ports.
//!
//! A gateway's name (名称) and a tool's ID (工具 ID) are typed in letters, digits, `_` and `-` only (their fields take
//! no other, and the input method types Latin letters there), and used as typed; a gateway without one is
//! `korat`, a tool without one is named by what it makes (`make_image`). The second tool of an ID on one gateway gets
//! `_2`. None is refused: the node shows the name a gateway or a tool has where it is not what was typed
//! (`shown_server`, `shown_name`). A tool's description is its node's tool description (工具描述); everything else a
//! tool says (its parameters' descriptions, its results, why a call could not run) is in `tool_words`. The gateway
//! nodes' ports have no key, as other local model servers; a request a web page makes (its `Origin` or `Host` is
//! another site's) is turned away everywhere.
//!
//! What a tool makes is kept in Korat's outputs folder (`outputs/mcp/<n>.<ext>`, shown under 资产) and put besides in
//! the folder the call names (`output_dir`), else in the caller's workspace as `.<app>/output`: a client that tells
//! its workspaces (MCP roots) is asked for them on the stream of its call, and named by what it said it is at its
//! `initialize`.

use std::collections::{HashMap, HashSet, VecDeque};
use std::io::{ErrorKind, Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use korat_parts::tools::ToolSpec;
use fluent::el::repaint;
use serde_json::{Value, json};

use crate::app::{App, Instance, Task};
use crate::conn::{self, ConnSettings, Found, Link, Mode};
use crate::graph::tool::{Caller, Piece};
use crate::graph::{self, ServiceNode, State};
use crate::hold::{self, Grip};
use crate::net::{self, Endpoint};
use crate::tool_words::{self, Words};

/// An instance started for a request stops after this long without another.
const IDLE: Duration = Duration::from_secs(600);
/// The longest a request waits for its instance to come up.
const PATIENCE: Duration = Duration::from_secs(600);
/// While other instances of the machine wait, the one whose turn it is keeps the GPU until it has had nothing to do for
/// this long (an agent's tool runs, the next step follows) …
const LINGER: Duration = Duration::from_millis(1500);
/// … and takes in new work for this long: moving from one's models to another's costs seconds.
const SLICE: Duration = Duration::from_secs(60);
/// The largest request taken (pictures are in it).
const MOST: usize = 256 << 20;

const TOO_OLD: &str = "这个实例的服务端还不支持 LLM 服务：在实例列表里给它换一个新版本";

// ---------------------------------------------------------------- what is offered

/// A service, of any instance.
#[derive(Clone, Debug, PartialEq)]
pub struct Offer {
    pub instance: u64,
    pub tab: u64,
    pub node: u64,
    /// the gateway node it is on (0: none)
    pub gateway: u64,
    /// the one protocol it answers other programs in (none: all there are)
    pub only: Option<Api>,
    /// what its instance calls it
    pub name: String,
    /// what the gateway calls it: its name, with the instance's where two instances have the same
    pub id: String,
    /// its gateway's port
    pub port: Option<u16>,
    /// as /studio/services takes it
    pub body: Value,
    /// what its model takes: ["text", "image", ..], as its instance says (null: not known now)
    pub modalities: Value,
}

/// A protocol language models are asked in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Api {
    Chat,
    Responses,
    Messages,
}

/// The protocols, as a service's option names them.
const APIS: [(&str, Api); 3] = [("OpenAI Chat Completions", Api::Chat), ("OpenAI Responses", Api::Responses), ("Anthropic Messages", Api::Messages)];

impl Api {
    /// The one a request is in.
    fn of(method: &str, path: &str) -> Option<Api> {
        match (method, path) {
            ("POST", "/v1/chat/completions" | "/v1/completions") => Some(Api::Chat),
            ("POST", "/v1/messages" | "/v1/messages/count_tokens") => Some(Api::Messages),
            ("POST", "/v1/responses") => Some(Api::Responses),
            // (an answer that was kept, by its id)
            ("GET" | "DELETE", p) if p.strip_prefix("/v1/responses/").is_some_and(|id| !id.is_empty() && !id.contains('/')) => Some(Api::Responses),
            _ => None,
        }
    }

    fn name(self) -> &'static str {
        APIS.iter().find(|a| a.1 == self).map_or("", |a| a.0)
    }
}

/// Under `_meta`: what a tool is, and the files a call made (`[{path, kind}]`, a kind as in `graph::Ty::key`).
const META_TOOL: &str = "korat/tool";
const META_FILES: &str = "korat/files";

/// An MCP tool node of an instance, on a gateway.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ToolOffer {
    pub instance: u64,
    pub tab: u64,
    pub node: u64,
    /// the gateway node it is on, and its port
    pub gateway: u64,
    pub port: u16,
    /// the MCP server it is on, its gateway (the instance's port): that gateway's name (as yet: its node's name as
    /// typed)
    pub server: String,
    /// what MCP calls it (one of its gateway's names)
    pub name: String,
    pub spec: ToolSpec,
    /// what its parameters are called on the canvas, in their order, and the kinds of what it gives back
    pub labels: Vec<String>,
    pub returns: Vec<&'static str>,
}

impl ToolOffer {
    /// What a program that shows the tool to somebody (Blender's add-on, `integrations/blender`) needs besides what a model is told: a client
    /// that does not know it passes over it, as MCP's `_meta` is there for. The parameters are in the order of the node's outputs (a schema's
    /// are in none).
    fn meta(&self) -> Value {
        let one = |(p, label): (&korat_parts::tools::ToolParam, &String)| json!({"name": p.name, "label": label, "kind": p.kind, "file": p.file});
        json!({META_TOOL: {"params": self.spec.params.iter().zip(&self.labels).map(one).collect::<Vec<_>>(), "returns": self.returns}})
    }
}

/// The tool nodes of a tab that are on and on a gateway, as yet with the names they would have alone.
fn tools_of(g: &graph::Graph) -> Vec<ToolOffer> {
    let port = |id: u64| g.node(id).filter(|n| graph::is_service(n.op, graph::Service::Gateway)).map(|n| n.num("port").unwrap_or(8000.0).clamp(0.0, 65535.0) as u16);
    let server = |id: u64| g.node(id).map(|n| graph::tool::id_of(&n.text("name"))).unwrap_or_default();
    let on = g.nodes.iter().filter(|n| graph::is_service(n.op, graph::Service::Tool) && n.flag("enabled"));
    on.filter_map(|n| {
        let (gateway, port) = g.wires.iter().filter(|w| w.to == n.id && w.port == 0).find_map(|w| Some((w.from, port(w.from)?)))?;
        let spec = graph::tool::spec(g, n);
        Some(ToolOffer { instance: g.instance, tab: g.tab, node: n.id, gateway, port, server: server(gateway), name: spec.id.clone(), spec, labels: graph::tool::params(g, n.id).into_iter().map(|p| p.label).collect(), returns: graph::tool::returns(g, n).into_iter().map(graph::Ty::key).collect() })
    })
    .collect()
}

/// Names the gateways and tells apart the tools on each, in the order they come (the tabs'): a gateway, a port, is
/// named by the first of its nodes that has a name (none has: `korat`); the second tool of an ID on it gets `_2`.
fn name_tools(tools: &mut [ToolOffer]) {
    let mut typed: HashMap<u16, String> = HashMap::new();
    for t in tools.iter().filter(|t| !t.server.is_empty()) {
        typed.entry(t.port).or_insert_with(|| t.server.clone());
    }
    let mut taken: HashSet<(u16, String)> = HashSet::new();
    for t in tools {
        t.server = typed.get(&t.port).cloned().unwrap_or_else(|| "korat".into());
        t.name = std::iter::once(t.name.clone()).chain((2..).map(|k| format!("{}_{k}", t.name))).find(|n| !taken.contains(&(t.port, n.clone()))).unwrap_or_default();
        taken.insert((t.port, t.name.clone()));
    }
}

/// What a tool node of the tab in view is called in MCP, where that is not its tool ID as typed: one on a gateway as it
/// is offered (told apart from the others on its gateway), another as it would be alone.
pub fn shown_name(app: &App, n: &graph::Node) -> Option<String> {
    let g = &app.graph;
    let name = match app.services.tools.iter().find(|t| t.instance == g.instance && t.tab == g.tab && t.node == n.id) {
        Some(t) => t.name.clone(),
        None => graph::tool::tool_name(g, n),
    };
    (name != graph::tool::typed_id(n)).then_some(name)
}

/// What a gateway node of the tab in view is called as an MCP server, where that is not its name as typed: one with
/// tools as it is offered, another as it would be alone.
pub fn shown_server(app: &App, n: &graph::Node) -> Option<String> {
    let g = &app.graph;
    let typed = n.text("name").trim().to_owned();
    let name = match app.services.tools.iter().find(|t| t.instance == g.instance && t.tab == g.tab && t.gateway == n.id) {
        Some(t) => t.server.clone(),
        None if typed.is_empty() => return None,
        None => Some(graph::tool::id_of(&typed)).filter(|s| !s.is_empty()).unwrap_or_else(|| "korat".into()),
    };
    (name != typed).then_some(name)
}

/// A model file as a service's name: its file's, or (a model.safetensors) its folder's.
fn stem(model: &str) -> String {
    let mut parts = model.rsplit(['/', '\\']);
    let file = parts.next().unwrap_or("");
    let s = file.split(".safetensors").next().unwrap_or(file).trim_end_matches(".gguf");
    if s == "model" { parts.next().unwrap_or(s).to_owned() } else { s.to_owned() }
}

/// The line of options of a language model's loader (read by its backend: `backend/src/llm_params.rs`).
const ARGS: &str = "args";
/// The longest conversation of a service that does not say, as its backend has it.
const CTX: u64 = 65536;

/// A whole number of a model's line, by the option's names: what /v1/models says of a service whose instance is not open. (The last one holds, remarks do not count.)
fn said(line: &str, names: &[&str]) -> Option<u64> {
    let words: Vec<&str> = line.lines().flat_map(|l| l.split_whitespace().take_while(|w| !w.starts_with('#'))).collect();
    let after = |(i, w): (usize, &&str)| {
        let (name, v) = w.split_once('=').map_or((*w, words.get(i + 1).copied()), |(n, v)| (n, Some(v)));
        names.contains(&name).then(|| v?.trim_matches(['"', '\'']).parse().ok()).flatten()
    };
    words.iter().enumerate().filter_map(after).last()
}

/// The services by instance as offers: their names told apart. `first`: the language model an instance takes when none
/// is chosen, as far as it is known.
fn offers(all: &[(&Instance, &[ServiceNode])], first: &dyn Fn(u64) -> String) -> Vec<Offer> {
    let mut v: Vec<Offer> = Vec::new();
    for (inst, nodes) in all {
        if !inst.conn.has_backend() { continue; }
        let mut taken: HashSet<String> = HashSet::new();
        for n in *nodes {
            // (what its loader says; of a service of before its own values, which a backend of before still wants as they are)
            let p = &n.llm;
            let words = |k: &str| p.get(k).and_then(Value::as_str).unwrap_or("").trim().to_owned();
            let own = |k: &str| n.params.get(k).and_then(Value::as_str).unwrap_or("").trim().to_owned();
            let base = [own("name"), n.title.trim().to_owned(), stem(&n.model), stem(&first(inst.id)), "LLM".to_owned()].into_iter().find(|s| !s.is_empty()).unwrap_or_default();
            let name = std::iter::once(base.clone()).chain((2..).map(|k| format!("{base}-{k}"))).find(|s| !taken.contains(s)).unwrap_or_default();
            taken.insert(name.clone());
            let num = |k: &str| p.get(k).and_then(Value::as_f64);
            let whole = |k: &str| num(k).map(|x| x.max(0.0) as u64);
            let line = words(ARGS);
            let mut llm = p.get("llm").cloned().unwrap_or_default();
            let loras = graph::loras_sent(p);
            if !loras.is_empty() {
                llm["loras"] = json!(loras);
            }
            let body = json!({
                "name": name, "model": n.model, "ctx": said(&line, &["--ctx", "--ctx-size", "-c"]).or(whole("ctx")).unwrap_or(CTX), "precision": p.get("precision"), "llm": llm,
                "rounding": p.get("rounding").and_then(Value::as_bool).unwrap_or(false), "args": line, "effort": words("effort"),
                "max_tokens": said(&line, &["--max-tokens", "--n-predict", "--predict", "-n"]).or(whole("max_tokens")), "temperature": num("temperature"), "top_p": num("top_p"), "top_k": whole("top_k"),
            });
            let port = n.gateway.map(|g| g.1).filter(|x| *x > 0);
            let only = APIS.iter().find(|a| a.0 == own("protocol")).map(|a| a.1);
            v.push(Offer { instance: inst.id, tab: n.tab, node: n.node, gateway: n.gateway.map_or(0, |g| g.0), only, id: name.clone(), name, port, body, modalities: Value::Null });
        }
    }
    let mut of: HashMap<String, HashSet<u64>> = HashMap::new();
    for o in &v {
        of.entry(o.name.clone()).or_default().insert(o.instance);
    }
    for o in v.iter_mut().filter(|o| of[&o.name].len() > 1) {
        let inst = all.iter().find(|(i, _)| i.id == o.instance).map(|(i, _)| i.name.as_str()).unwrap_or("");
        o.id = format!("{}@{inst}", o.name);
    }
    v
}

/// No longer a conversation than the service's model takes, as far as its backend says (`ctx` of the model's entry).
fn within(o: &mut Offer, models: &Value) {
    let name = o.body["model"].as_str().unwrap_or("");
    let m = if name.is_empty() { conn::first_llm(models) } else { conn::model_entry(models, "llm", name) };
    if let (Some(most), Some(ctx)) = (m.and_then(|m| m["ctx"].as_u64()), o.body["ctx"].as_u64())
        && ctx > most
    {
        o.body["ctx"] = json!(most);
    }
}

/// What a service's model takes, from its instance's answer (`status`; a backend of before says only whether it sees).
fn modalities(status: Option<&Value>) -> Value {
    let Some(s) = status.filter(|s| s["error"].is_null()) else { return Value::Null };
    match s["vision"].as_bool() {
        _ if s["input_modalities"].is_array() => s["input_modalities"].clone(),
        Some(true) => json!(["text", "image"]),
        Some(false) => json!(["text"]),
        None => Value::Null,
    }
}

// ---------------------------------------------------------------- the window's side

/// What the window knows of the services.
#[derive(Default)]
pub struct Desk {
    /// every instance's
    pub offers: Vec<Offer>,
    /// the open instance's tools
    pub tools: Vec<ToolOffer>,
    /// the open instance's, by name, as it answered last
    pub status: HashMap<String, Value>,
    /// the instances, and the one open, when the others' files were last read
    seen: (Vec<Instance>, Option<u64>),
    /// the services in the workflow files of the instances
    files: Vec<(u64, Vec<ServiceNode>)>,
    /// what the open instance has: where, and its set
    sent: Option<(String, Vec<Value>)>,
    sending: bool,
    /// the open instance's turn on its machine while it has runs, and whether one is waited for
    turn: Option<Held>,
    /// (set: no longer wanted)
    waiting: Option<Arc<AtomicBool>>,
}

/// Looks for what changed, every time the window does something: the nodes, the instances, the connection.
pub fn look(app: &mut App) {
    // (a page's are the server's to run)
    if app.demo || cfg!(target_family = "wasm") {
        return;
    }
    let hub = hub();
    hub.lock().task.get_or_insert_with(|| app.task());
    hub.lock().outputs = app.outputs_dir().join("mcp");
    if app.services.turn.is_some() && graph::running_tab(app).is_none() {
        app.services.turn = None;
    }
    if app.services.waiting.is_some()
        && !graph::queued(app)
        && let Some(w) = app.services.waiting.take()
    {
        w.store(true, Ordering::SeqCst);
        hub.1.notify_all();
    }
    if app.services.seen.0 != app.saved.instances || app.services.seen.1 != app.open {
        app.services.seen = (app.saved.instances.clone(), app.open);
        read_files(app);
    }
    let online = app.conn.link == Link::Online && app.conn.info.is_object();
    let able = app.conn.info["services"] == true;
    let mut live: Vec<ServiceNode> = Vec::new();
    if app.open.is_some() {
        // (in the order of the tabs)
        for t in app.current().map(|i| i.tabs.iter().map(|t| t.id).collect::<Vec<_>>()).unwrap_or_default() {
            if app.graph.tab == t && app.graph.loaded && !app.graph.fresh {
                live.extend(graph::services_of(&app.graph));
            } else if let Some(g) = app.parked.get(&t).filter(|g| g.loaded && !g.fresh) {
                live.extend(graph::services_of(g));
            } else {
                // (not read yet: as its file has it)
                let of = app.services.files.iter().filter(|(i, _)| app.open == Some(*i)).flat_map(|(_, v)| v);
                live.extend(of.filter(|n| n.tab == t).cloned());
            }
        }
    }
    let mut now = {
        let none: &[ServiceNode] = &[];
        let nodes_of = |id: u64| if app.open == Some(id) { &live[..] } else { app.services.files.iter().find(|(i, _)| *i == id).map(|(_, v)| &v[..]).unwrap_or(none) };
        let all: Vec<(&Instance, &[ServiceNode])> = app.saved.instances.iter().map(|i| (i, nodes_of(i.id))).filter(|(_, v)| !v.is_empty()).collect();
        if all.is_empty() { Vec::new() } else { offers(&all, &|id| if app.open == Some(id) { conn::first_llm(&app.conn.models).and_then(|m| m["name"].as_str()).unwrap_or("").to_owned() } else { String::new() }) }
    };
    for o in now.iter_mut().filter(|o| app.open == Some(o.instance)) {
        within(o, &app.conn.models);
        o.modalities = modalities(app.services.status.get(&o.name));
    }
    let mut tools: Vec<ToolOffer> = Vec::new();
    for t in app.current().into_iter().flat_map(|i| &i.tabs) {
        let g = if app.graph.tab == t.id { Some(&app.graph) } else { app.parked.get(&t.id) };
        tools.extend(g.filter(|g| g.loaded && !g.fresh).into_iter().flat_map(tools_of));
    }
    name_tools(&mut tools);
    let changed = now != app.services.offers || tools != app.services.tools;
    if changed {
        app.services.offers = now;
        app.services.tools = tools;
    }
    // ---- the open instance has its set
    let mine: Vec<Value> = app.services.offers.iter().filter(|o| app.open == Some(o.instance)).map(|o| o.body.clone()).collect();
    let at = app.conn.endpoint.clone().filter(|_| online);
    let want = at.as_ref().map(|e| (e.base.clone(), mine));
    match &want {
        None => {
            app.services.sent = None;
            app.services.status.clear();
        }
        // (an instance starts with none)
        Some((_, v)) if v.is_empty() && app.services.sent.is_none() => app.services.sent = want.clone(),
        Some(_) if able && app.services.sent != want && !app.services.sending => {
            app.services.sending = true;
            // (a name being typed, a number dragged: once it rests)
            let wait = if app.services.sent.is_some() { 400 } else { 0 };
            app.spawn(move |task| {
                std::thread::sleep(Duration::from_millis(wait));
                task.post(send);
            });
        }
        Some(_) => {}
    }
    app.conn.serving.store(able && want.as_ref().is_some_and(|(_, v)| !v.is_empty()), Ordering::Relaxed);
    // ---- what the gateway knows
    let ready = at.filter(|_| able && app.services.sent == want);
    let down = match &app.conn.link {
        Link::Down(e) | Link::NeedsSetup(e) => Some(e.clone()),
        Link::Online if online && !able && app.conn_settings().is_some_and(|s| s.has_backend()) => Some(TOO_OLD.to_owned()),
        _ => None,
    };
    let open = app.open.map(|id| Open { id, ready, at: app.conn.endpoint.clone().filter(|_| online), down });
    if changed || hub.lock().open != open {
        hub.set(&app.services.offers, &app.services.tools, &app.saved.instances, open);
        mark(app);
    }
}

/// Reads the services in the workflow files of the instances.
fn read_files(app: &App) {
    let (dir, open, insts) = (app.data_dir.clone(), app.open, app.saved.instances.clone());
    app.spawn(move |task| {
        // (one closed a moment ago: its tabs are on their way to the disk)
        crate::app::flush_writes();
        let found: Vec<(u64, Vec<ServiceNode>)> =
            insts.iter().filter(|i| i.conn.engine()).map(|i| (i.id, i.tabs.iter().flat_map(|t| graph::services_in(&graph::tab_path(&dir, i.id, t.id), t.id)).collect::<Vec<_>>())).filter(|(_, v)| !v.is_empty()).collect();
        task.post(move |app| {
            if app.services.seen.1 == open {
                app.services.files = found;
                repaint();
            }
        });
    });
}

/// Tells the open instance its services.
fn send(app: &mut App) {
    let Some(ep) = app.conn.endpoint.clone().filter(|_| app.conn.link == Link::Online) else {
        app.services.sending = false;
        return;
    };
    let set: Vec<Value> = app.services.offers.iter().filter(|o| app.open == Some(o.instance)).map(|o| o.body.clone()).collect();
    app.spawn(move |task| {
        let r = ep.post_json("/studio/services", &json!({"services": set}));
        if r.is_err() {
            std::thread::sleep(Duration::from_secs(3));
        }
        task.post(move |app| {
            app.services.sending = false;
            if let Ok(v) = r
                && app.conn.endpoint.as_ref().is_some_and(|e| e.base == ep.base)
            {
                app.services.sent = Some((ep.base, set));
                answered(app, &v);
            }
            repaint();
        });
    });
}

/// How the open instance's services are doing, as it says.
pub fn answered(app: &mut App, v: &Value) {
    app.services.status = v["services"].as_array().into_iter().flatten().filter_map(|s| Some((s["id"].as_str()?.to_owned(), s.clone()))).collect();
    mark(app);
}

/// The nodes show how their services are doing.
fn mark(app: &mut App) {
    let taken = hub().lock().port_errors.clone();
    let too_old = app.conn.link == Link::Online && app.conn.info.is_object() && app.conn.info["services"] != true;
    let mut want: HashMap<(u64, u64), State> = HashMap::new();
    for o in app.services.offers.iter().filter(|o| app.open == Some(o.instance)) {
        let s = app.services.status.get(&o.name).unwrap_or(&Value::Null);
        let state = if too_old {
            State::Failed(TOO_OLD.into())
        } else if let Some(e) = s["error"].as_str() {
            State::Failed(crate::i18n::from_backend(e))
        } else if s["busy"].as_u64().unwrap_or(0) > 0 {
            State::Running
        } else {
            State::Idle
        };
        want.insert((o.tab, o.node), state);
    }
    for g in std::iter::once(&mut app.graph).chain(app.parked.values_mut()) {
        let tab = g.tab;
        for id in graph::unserved(g) {
            want.insert((tab, id), State::Failed("「LLM」要直接接「加载 LLM」，它的启动参数只能手写或者接一个文本节点".into()));
        }
        for n in g.nodes.iter_mut().filter(|n| graph::is_service(n.op, graph::Service::Llm)) {
            n.state = want.remove(&(tab, n.id)).unwrap_or_default();
        }
        // (a gateway: whether it has its port)
        for n in g.nodes.iter_mut().filter(|n| graph::is_service(n.op, graph::Service::Gateway)) {
            let port = n.num("port").unwrap_or(8000.0) as u16;
            let used = app.services.offers.iter().any(|o| o.instance == app.open.unwrap_or(0) && o.gateway == n.id) || app.services.tools.iter().any(|t| t.tab == tab && t.gateway == n.id);
            n.state = match taken.get(&port) {
                Some(e) if used => State::Failed(e.clone()),
                _ => State::Idle,
            };
        }
    }
    repaint();
}

/// Whether a run of the open instance waits for the Agent's requests on its machine.
pub fn in_line(app: &App) -> bool {
    app.services.waiting.is_some()
}

/// Before a run of the open instance: whether it has its turn on its machine. Otherwise it waits for what the Agent's
/// requests to other instances there have under way, and the runs waiting are looked at again when it has come.
pub fn my_turn(app: &mut App) -> bool {
    let Some(id) = app.open.filter(|_| !app.demo) else { return true };
    let hub = hub();
    if let Some(t) = app.services.turn.take() {
        if t.id == id && !hub.yields(&t) {
            app.services.turn = Some(t);
            return true;
        }
        drop(t);
    }
    if app.services.waiting.is_some() {
        return false;
    }
    if let Some(t) = hub.turn_now(id, app.conn_settings()) {
        app.services.turn = Some(t);
        return true;
    }
    let off = Arc::new(AtomicBool::new(false));
    app.services.waiting = Some(off.clone());
    app.spawn(move |task| {
        let t = loop {
            match hub.turn(id, true, &|| off.load(Ordering::SeqCst)) {
                // (it waited for longer than a request would: in line again)
                Err(_) if !off.load(Ordering::SeqCst) && !hub.lock().quitting => {}
                t => break t,
            }
        };
        task.post(move |app| {
            if app.services.waiting.as_ref().is_some_and(|w| Arc::ptr_eq(w, &off)) {
                app.services.waiting = None;
            }
            if let Ok(t) = t
                && app.open == Some(t.id)
            {
                app.services.turn = Some(t);
                graph::go_on(app);
            }
        });
    });
    false
}

/// Whether an instance that is not open was started for requests, and runs.
pub fn has(id: u64) -> bool {
    HUB.get().is_some_and(|hub| hub.lock().back.contains_key(&id))
}

/// Stops one that was (its settings change, or its user says so); a request starts it again.
pub fn let_go(id: u64) {
    if let Some(hub) = HUB.get() {
        hub.stop_back(id);
    }
}

/// The app leaves: what it started for the Agent stops.
pub fn quit() {
    let Some(hub) = HUB.get() else { return };
    let ids = {
        let mut h = hub.lock();
        h.quitting = true;
        hub.1.notify_all();
        h.back.keys().copied().collect::<Vec<_>>()
    };
    for id in ids {
        hub.stop_back(id);
    }
}

// ---------------------------------------------------------------- the gateway

/// The open instance, as the gateway needs it.
#[derive(Clone, Debug, PartialEq)]
struct Open {
    id: u64,
    /// It is up and has its services.
    ready: Option<Endpoint>,
    /// It is up.
    at: Option<Endpoint>,
    /// It will not come up by itself.
    down: Option<String>,
}

/// An instance started for requests while it is not the open one.
struct Back {
    id: u64,
    conn: ConnSettings,
    state: Mutex<Up>,
    active: AtomicUsize,
    used: Mutex<Instant>,
    tunnel: Mutex<Option<conn::Line>>,
    /// (as the open instance's, `Conn`)
    hold: Mutex<Grip>,
    /// The window opened it: it is not ours to stop.
    handed: AtomicBool,
}

enum Up {
    Starting,
    Ready(Endpoint),
    Failed(String, Instant),
}

impl Back {
    fn close_tunnel(&self) {
        if let Some(mut c) = self.tunnel.lock().unwrap_or_else(|p| p.into_inner()).take() {
            c.end();
        }
    }
}

/// A request's hold on the instance it runs on.
struct Lease {
    at: Endpoint,
    back: Option<Arc<Back>>,
    _turn: Held,
}

/// Who has a machine's GPU. One instance at a time: its requests and runs go on side by side, those of the others wait in
/// line, and whoever is next has the models of the one before unloaded first.
#[derive(Default)]
struct Turn {
    holder: Option<u64>,
    /// the holder's requests and runs under way
    active: usize,
    since: Option<Instant>,
    /// when the last of them ended
    rested: Option<Instant>,
    /// the GPU is changing hands
    moving: bool,
    /// ticket, instance, whether it is a run: the user's runs stand before requests and wait for no slice
    line: VecDeque<(u64, u64, bool)>,
}

impl Turn {
    /// How long until the one with this ticket may go, as far as that is known (None: something has to end first).
    fn wait(&self, ticket: u64, id: u64) -> Option<Duration> {
        let first = self.line.front().is_none_or(|l| l.0 == ticket);
        let run = self.line.front().is_some_and(|l| l.2);
        let left = |from: Option<Instant>, d: Duration| from.map(|t| d.saturating_sub(t.elapsed())).unwrap_or_default();
        let had = left(self.since, SLICE);
        if self.moving {
            None
        } else if self.holder == Some(id) {
            (first || !run && !had.is_zero()).then_some(Duration::ZERO)
        } else if self.active > 0 || !first {
            None
        } else if self.holder.is_none() || run {
            Some(Duration::ZERO)
        } else {
            Some(left(self.rested, LINGER).min(had))
        }
    }
}

/// A hold on a machine's GPU for an instance, for as long as it lives.
struct Held {
    hub: Arc<Hub>,
    machine: String,
    id: u64,
}

impl Drop for Held {
    fn drop(&mut self) {
        let mut h = self.hub.lock();
        if let Some(t) = h.turns.get_mut(&self.machine) {
            t.active = t.active.saturating_sub(1);
            if t.active == 0 {
                t.rested = Some(Instant::now());
            }
        }
        drop(h);
        self.hub.1.notify_all();
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        if let Some(b) = &self.back {
            *b.used.lock().unwrap_or_else(|p| p.into_inner()) = Instant::now();
            if b.active.fetch_sub(1, Ordering::SeqCst) == 1 && b.handed.load(Ordering::SeqCst) {
                b.close_tunnel();
            }
            hub().wake();
        }
    }
}

#[derive(Default)]
pub struct Inner {
    offers: Vec<Offer>,
    tools: Vec<ToolOffer>,
    /// counts what `set` was told, for who looks at it every frame (`for_agent`)
    told: u64,
    insts: Vec<(u64, String, ConnSettings)>,
    open: Option<Open>,
    back: HashMap<u64, Arc<Back>>,
    /// by machine (`place`)
    turns: HashMap<String, Turn>,
    ticket: u64,
    /// the ports nodes opened: what stops each
    ports: HashMap<u16, Arc<AtomicBool>>,
    port_errors: HashMap<u16, String>,
    /// the gateway's port and key
    gateway: Option<(u16, String)>,
    task: Option<Task>,
    /// Korat's outputs folder, where the results go of a call by who does not tell its workspaces
    outputs: PathBuf,
    quitting: bool,
    /// MCP clients, by the session each was given
    clients: HashMap<String, Client>,
    /// what was asked of MCP clients and not answered yet, by the id it was asked with: where the answer goes
    asked: HashMap<String, std::sync::mpsc::Sender<Value>>,
    asks: u64,
}

/// An MCP client, from its `initialize` on (its `Mcp-Session-Id`).
#[derive(Clone, Debug, Default)]
struct Client {
    app: String,
    /// whether it tells its workspaces (MCP roots)
    roots: bool,
    used: Option<Instant>,
}

impl Client {
    /// Its folder in a workspace: `.<app>/output`.
    fn folder(&self) -> String {
        format!(".{}/output", self.app)
    }
}

#[derive(Default)]
pub struct Hub(Mutex<Inner>, Condvar);

static HUB: OnceLock<Arc<Hub>> = OnceLock::new();

fn hub() -> Arc<Hub> {
    HUB.get_or_init(Default::default).clone()
}

/// The machine of an instance.
fn place(s: &ConnSettings) -> String {
    if s.mode == Mode::Local { String::new() } else { s.host.trim().to_owned() }
}

/// What a listener answers for.
#[derive(Clone)]
enum Gate {
    /// every service, to who has the key
    All(String),
    /// the service of a port
    Port(u16),
}

impl Hub {
    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.0.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// The window shows what changed.
    fn wake(&self) {
        let t = self.lock().task.clone();
        if let Some(t) = t {
            t.post(|_| repaint());
        }
    }

    fn set(self: &Arc<Self>, offers: &[Offer], tools: &[ToolOffer], insts: &[Instance], open: Option<Open>) {
        let mut h = self.lock();
        h.quitting = false;
        h.told += 1;
        h.offers = offers.to_vec();
        h.tools = tools.to_vec();
        h.insts = insts.iter().map(|i| (i.id, i.name.clone(), i.conn.clone())).collect();
        h.open = open;
        // (the window took over an instance started here: its own connection now; requests under way end on this one)
        if let Some(b) = h.open.as_ref().map(|o| o.id).and_then(|id| h.back.remove(&id)) {
            b.handed.store(true, Ordering::SeqCst);
            if b.active.load(Ordering::SeqCst) == 0 {
                b.close_tunnel();
            }
        }
        // ---- the ports (one wanted twice: the open instance's)
        let want: HashSet<u16> = h.offers.iter().filter_map(|o| o.port).chain(h.tools.iter().map(|t| t.port)).collect();
        let gone: Vec<u16> = h.ports.keys().copied().filter(|p| !want.contains(p)).collect();
        for p in gone {
            if let Some(stop) = h.ports.remove(&p) {
                stop.store(true, Ordering::SeqCst);
                // (the listener waits for a connection: one that tells it to look)
                let _ = TcpStream::connect(("127.0.0.1", p));
            }
        }
        h.port_errors.clear();
        for p in want {
            if h.ports.contains_key(&p) {
                continue;
            }
            match TcpListener::bind(("127.0.0.1", p)) {
                Ok(l) => {
                    let stop = Arc::new(AtomicBool::new(false));
                    h.ports.insert(p, stop.clone());
                    self.listen(l, Gate::Port(p), stop);
                }
                Err(e) if e.kind() == ErrorKind::AddrInUse => drop(h.port_errors.insert(p, format!("端口 {p} 已经有别的程序在用"))),
                Err(e) => drop(h.port_errors.insert(p, format!("用不了端口 {p}：{e}"))),
            }
        }
        // ---- the Agent's gateway, from the first service on
        if h.gateway.is_none() && !h.offers.is_empty() {
            let mut key = [0u8; 24];
            if getrandom::fill(&mut key).is_ok()
                && let Ok(l) = TcpListener::bind(("127.0.0.1", 0))
                && let Ok(at) = l.local_addr()
            {
                let key: String = key.iter().map(|b| format!("{b:02x}")).collect();
                h.gateway = Some((at.port(), key.clone()));
                self.listen(l, Gate::All(key), Arc::default());
            }
        }
    }

    fn listen(self: &Arc<Self>, l: TcpListener, gate: Gate, stop: Arc<AtomicBool>) {
        let hub = self.clone();
        std::thread::spawn(move || {
            for c in l.incoming() {
                if stop.load(Ordering::SeqCst) {
                    return;
                }
                let Ok(c) = c else {
                    std::thread::sleep(Duration::from_millis(50));
                    continue;
                };
                let (hub, gate) = (hub.clone(), gate.clone());
                std::thread::spawn(move || hub.handle(c, &gate));
            }
        });
    }

    // ---- a request

    fn handle(self: &Arc<Self>, mut c: TcpStream, gate: &Gate) {
        let _ = c.set_nodelay(true);
        let _ = c.set_read_timeout(Some(Duration::from_secs(60)));
        let r = match Request::read(&mut c) {
            Ok(Some(r)) => r,
            Ok(None) => return,
            Err((code, e)) => return answer(&mut c, code, &fault(false, "invalid_request_error", &e)),
        };
        let mut path = r.path.split('?').next().unwrap_or("").trim_end_matches('/').to_owned();
        // (the key as the first part of the path: the Agent's way, which then needs no credential of it)
        let mut known = false;
        if let Gate::All(key) = gate
            && let Some(rest) = path.strip_prefix('/').and_then(|p| p.strip_prefix(key.as_str())).filter(|p| p.starts_with('/'))
        {
            (path, known) = (rest.to_owned(), true);
        }
        let anthropic = path.starts_with("/v1/messages") || r.header("anthropic-version").is_some();
        if !r.local() {
            return answer(&mut c, 403, &fault(anthropic, "permission_error", "requests from web pages are not taken"));
        }
        if let Gate::All(key) = gate {
            let said = r.header("authorization").and_then(|v| v.strip_prefix("Bearer ")).or(r.header("x-api-key")).unwrap_or("");
            if !known && said.trim() != key {
                return answer(&mut c, 401, &fault(anthropic, "authentication_error", "wrong or missing API key"));
            }
        }
        match (r.method.as_str(), path.as_str()) {
            ("GET", "/health") => answer(&mut c, 200, &json!({"status": "ok"})),
            ("GET", "/v1/models") => {
                let data: Vec<Value> = self.offered(gate).iter().map(|o| self.lock().listed(o)).collect();
                answer(&mut c, 200, &json!({"object": "list", "data": data}))
            }
            (method, p) if let Some(api) = Api::of(method, p) => {
                let all = self.offered(gate);
                if all.is_empty() {
                    return answer(&mut c, 503, &fault(anthropic, "api_error", "no LLM service is on this gateway"));
                }
                // (the protocol is what other programs get it in: Korat's own Agent has all of them)
                let speaks = |o: &&Offer| matches!(gate, Gate::All(_)) || o.only.is_none_or(|a| a == api);
                let some: Vec<&Offer> = all.iter().filter(speaks).collect();
                // (by its name; a gateway with one service takes any. An answer that was kept is asked for by its id: its instance has it, whichever service made it)
                let model = serde_json::from_slice::<Value>(&r.body).ok().and_then(|b| b["model"].as_str().map(str::to_owned)).unwrap_or_default();
                let named = |l: &[&Offer]| l.iter().find(|o| o.id == model).or_else(|| l.iter().find(|o| o.name == model)).map(|o| (*o).clone());
                let o = match named(&some) {
                    Some(o) => o,
                    None if !some.is_empty() && (method != "POST" || some.len() == 1 && matches!(gate, Gate::Port(_))) => some[0].clone(),
                    None => {
                        let why = match named(&all.iter().collect::<Vec<_>>()).or(all.first().filter(|_| some.is_empty()).cloned()) {
                            Some(Offer { id, only: Some(a), .. }) => format!("`{id}` is served here as {}, not as {}.", a.name(), api.name()),
                            _ => format!("The model `{model}` does not exist."),
                        };
                        return answer(&mut c, 404, &fault(anthropic, "not_found_error", &why));
                    }
                };
                // (one that gives up while it waits is out of the line)
                let left = c.try_clone().ok();
                let gone = move || left.as_ref().is_some_and(closed);
                match self.reach(&o, &gone) {
                    Ok(lease) => pass(c, &r, &path, &lease.at, &o.name, anthropic),
                    Err(e) => answer(&mut c, 503, &fault(anthropic, "api_error", &e)),
                }
            }
            ("POST", "/mcp") if let Gate::Port(port) = gate => self.mcp(c, &r, *port),
            // (a client that is done)
            ("DELETE", "/mcp") => {
                if let Some(s) = r.header("mcp-session-id") {
                    self.lock().clients.remove(s);
                }
                answer(&mut c, 200, &json!({}))
            }
            // (no stream of the server's own: a client asks, the answer comes back)
            ("GET", "/mcp") => answer(&mut c, 405, &json!({"error": "Korat's MCP server answers POST only"})),
            _ => answer(&mut c, 404, &fault(anthropic, "not_found_error", &format!("{} {path}: there is nothing here", r.method))),
        }
    }

    /// MCP over Streamable HTTP: one JSON-RPC message a POST, answered as JSON (a tool's call, which takes as long as its
    /// run, as a stream that says it is still there until the result).
    fn mcp(self: &Arc<Self>, mut c: TcpStream, r: &Request, port: u16) {
        let Ok(msg) = serde_json::from_slice::<Value>(&r.body) else { return answer(&mut c, 400, &rpc_fault(Value::Null, -32700, "the body is not JSON")) };
        // (the client's answer to what it was asked: to who waits for it)
        if msg.get("method").is_none() {
            let waits = msg["id"].as_str().and_then(|id| self.lock().asked.remove(id));
            if let Some(tx) = waits {
                let _ = tx.send(msg);
            }
            return accepted(&mut c);
        }
        // (a notification: nothing to answer)
        let Some(id) = msg.get("id").cloned() else { return accepted(&mut c) };
        let params = &msg["params"];
        let tools: Vec<ToolOffer> = self.lock().tools.iter().filter(|t| t.port == port).cloned().collect();
        let words = Words::builtin();
        match msg["method"].as_str().unwrap_or("") {
            "initialize" => {
                let asked = params["protocolVersion"].as_str().unwrap_or("");
                let version = if ["2025-06-18", "2025-03-26", "2024-11-05"].contains(&asked) { asked } else { "2025-06-18" };
                let server = tools.first().map(|t| t.server.clone()).unwrap_or_else(|| "korat".into());
                let info = json!({"name": server, "version": env!("CARGO_PKG_VERSION")});
                let app = app_folder(params["clientInfo"]["name"].as_str().unwrap_or(""));
                let session = self.welcome(Client { app, roots: params["capabilities"]["roots"].is_object(), used: Some(Instant::now()) });
                let v = rpc_ok(id, json!({"protocolVersion": version, "capabilities": {"tools": {"listChanged": false}}, "serverInfo": info}));
                answer_with(&mut c, 200, &v, &format!("Mcp-Session-Id: {session}\r\n"))
            }
            "ping" => answer(&mut c, 200, &rpc_ok(id, json!({}))),
            "tools/list" => {
                let client = self.client(r.header("mcp-session-id"));
                let folder = if client.roots { client.folder() } else { self.lock().outputs.display().to_string() };
                let to = Caller::Program { folder: &folder, workspaces: client.roots };
                let list: Vec<Value> = tools
                    .iter()
                    .map(|t| {
                        let mut v = json!({"name": t.name, "inputSchema": graph::tool::schema(&t.spec.params, to, &words), "_meta": t.meta()});
                        let about = graph::tool::about(&t.spec, &words);
                        if !about.is_empty() {
                            v["description"] = json!(about);
                        }
                        v
                    })
                    .collect();
                answer(&mut c, 200, &rpc_ok(id, json!({"tools": list})))
            }
            "tools/call" => {
                let name = params["name"].as_str().unwrap_or("");
                let Some(t) = tools.into_iter().find(|t| t.name == name) else { return answer(&mut c, 200, &rpc_fault(id, -32602, &format!("no tool `{name}` on this gateway"))) };
                let args = if params["arguments"].is_object() { params["arguments"].clone() } else { json!({}) };
                let stream = r.header("accept").is_some_and(|a| a.contains("text/event-stream"));
                let client = self.client(r.header("mcp-session-id"));
                self.call(c, id, t, args, stream, client, words);
            }
            m => answer(&mut c, 200, &rpc_fault(id, -32601, &format!("no method `{m}`"))),
        }
    }

    /// A client from its `initialize` on: the session it was given, which is kept until it says it is done (the ones not
    /// heard from longest go past a few dozen).
    fn welcome(&self, client: Client) -> String {
        let mut b = [0u8; 16];
        let _ = getrandom::fill(&mut b);
        let session: String = b.iter().map(|x| format!("{x:02x}")).collect();
        let mut h = self.lock();
        while h.clients.len() >= 64 {
            let Some(old) = h.clients.iter().min_by_key(|(_, c)| c.used).map(|(k, _)| k.clone()) else { break };
            h.clients.remove(&old);
        }
        h.clients.insert(session.clone(), client);
        session
    }

    /// The client of a session (one not known, from before Korat started: nothing is known of it).
    fn client(&self, session: Option<&str>) -> Client {
        let mut h = self.lock();
        let Some(c) = session.and_then(|s| h.clients.get_mut(s)) else { return Client::default() };
        c.used = Some(Instant::now());
        c.clone()
    }

    /// Asks the client `method` on the stream of its request; its answer comes in a request of its own, to the receiver
    /// (and the id it was asked with, to forget it by).
    fn ask(&self, c: &mut TcpStream, method: &str) -> Option<(String, std::sync::mpsc::Receiver<Value>)> {
        let (tx, rx) = std::sync::mpsc::channel();
        let id = {
            let mut h = self.lock();
            h.asks += 1;
            let id = format!("korat-{}", h.asks);
            h.asked.insert(id.clone(), tx);
            id
        };
        let m = json!({"jsonrpc": "2.0", "id": id, "method": method});
        if c.write_all(format!("event: message\ndata: {m}\n\n").as_bytes()).is_err() {
            self.lock().asked.remove(&id);
            return None;
        }
        Some((id, rx))
    }

    /// Runs a tool: its arguments made what its outputs carry, its run queued in its tab, its results as MCP has them,
    /// their files kept (see the top of this file).
    fn call(self: &Arc<Self>, mut c: TcpStream, id: Value, t: ToolOffer, args: Value, stream: bool, client: Client, words: Words) {
        let Some(task) = self.lock().task.clone() else { return answer(&mut c, 200, &rpc_fault(id, -32603, "Korat is not ready")) };
        // (what the parameters are, from the graph as it is now)
        let (tx, rx) = std::sync::mpsc::channel();
        let (tab, node) = (t.tab, t.node);
        task.post(move |app| {
            let (temp, kept) = (app.data_dir.join("tool-inputs"), app.outputs_dir().join("mcp"));
            let _ = tx.send(app.in_tab(tab, |app| graph::tool::params(&app.graph, node)).map(|p| (p, temp, kept)));
        });
        let Ok(Some((params, temp, kept))) = rx.recv_timeout(Duration::from_secs(30)) else { return answer(&mut c, 200, &rpc_ok(id, tool_fault(&words.text(tool_words::ERROR_GONE, "")))) };
        // (where else the results go: the folder asked for, one not absolute in the client's workspace)
        let roots = client.roots && stream;
        let asked = args.get(graph::tool::OUTPUT_DIR).and_then(Value::as_str).map(str::trim).filter(|d| !d.is_empty()).map(home_path);
        if asked.as_ref().is_some_and(|d| d.is_relative()) && !roots {
            return answer(&mut c, 200, &rpc_ok(id, tool_fault(&words.text(tool_words::ERROR_OUTPUT_DIR, ""))));
        }
        let values = match graph::tool::values(&params, &args, &temp, &graph::tool::open_here, &words) {
            Ok(v) => v,
            Err(e) => return answer(&mut c, 200, &rpc_ok(id, tool_fault(&e))),
        };
        let (reply, results) = std::sync::mpsc::channel();
        let (number, no) = std::sync::mpsc::channel();
        let (workflow, origin) = std::sync::mpsc::channel();
        task.post(move |app| {
            let no = app.in_tab(tab, |app| {
                let _ = workflow.send(graph::origin_of(app));
                graph::enqueue_tool(app, node, values, reply)
            });
            let _ = number.send(no.unwrap_or_default());
        });
        // (it hung up: nobody waits for its run)
        let left = || {
            task.post(move |app| {
                app.in_tab(tab, |app| graph::withdraw(app, no.recv().unwrap_or_default()));
            })
        };
        if stream {
            let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
            if c.write_all(head.as_bytes()).is_err() {
                return left();
            }
        }
        // (its workspace, asked while the run goes on)
        let workspace = if roots && asked.as_ref().is_none_or(|d| d.is_relative()) { self.ask(&mut c, "roots/list") } else { None };
        let got = loop {
            match results.recv_timeout(Duration::from_secs(10)) {
                Ok(r) => break r,
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                    if stream && c.write_all(b": still working\n\n").is_err() {
                        return left();
                    }
                }
                Err(_) => break Err(words.text(tool_words::ERROR_STOPPED, "")),
            }
        };
        let root = workspace.and_then(|(ask, rx)| {
            let answer = rx.recv_timeout(Duration::from_secs(5)).ok();
            self.lock().asked.remove(&ask);
            answer
        });
        let root = root.as_ref().and_then(|m| m["result"]["roots"].as_array()?.iter().find_map(|r| file_path(r["uri"].as_str()?)));
        let dir = match (asked, root) {
            (Some(d), _) if d.is_absolute() => Some(d),
            (Some(d), root) => root.map(|r| r.join(d)),
            (None, root) => root.map(|r| r.join(client.folder())),
        };
        let result = match got {
            Ok(data) => tool_result(&data, &kept, dir.as_deref(), origin.try_recv().ok().flatten().as_deref(), &words),
            Err(e) => tool_fault(&e),
        };
        let v = rpc_ok(id, result);
        if stream {
            let _ = c.write_all(format!("event: message\ndata: {v}\n\n").as_bytes());
            let _ = c.shutdown(Shutdown::Both);
        } else {
            answer(&mut c, 200, &v);
        }
    }

    /// The services a listener is for.
    fn offered(&self, gate: &Gate) -> Vec<Offer> {
        let h = self.lock();
        match gate {
            Gate::All(_) => h.offers.clone(),
            // (two instances' gateways at one port: the open one's, else the first's)
            Gate::Port(p) => {
                let open = h.open.as_ref().map(|o| o.id);
                let mine: Vec<&Offer> = h.offers.iter().filter(|o| o.port == Some(*p)).collect();
                let inst = mine.iter().find(|o| Some(o.instance) == open).or(mine.first()).map(|o| o.instance);
                mine.into_iter().filter(|o| Some(o.instance) == inst).cloned().collect()
            }
        }
    }

    /// The turn of an instance on its machine, waited for; whoever had it has its models unloaded.
    fn turn(self: &Arc<Self>, id: u64, run: bool, gone: &dyn Fn() -> bool) -> Result<Held, String> {
        let t0 = Instant::now();
        let mut h = self.lock();
        let Some(machine) = h.insts.iter().find(|i| i.0 == id).map(|i| place(&i.2)) else { return Err("its instance is gone".into()) };
        h.ticket += 1;
        let ticket = h.ticket;
        let line = &mut h.turns.entry(machine.clone()).or_default().line;
        line.insert(if run { line.iter().take_while(|l| l.2).count() } else { line.len() }, (ticket, id, run));
        loop {
            let quitting = h.quitting;
            let t = h.turns.entry(machine.clone()).or_default();
            let wait = t.wait(ticket, id);
            let over = if quitting {
                Some("Korat is closing")
            } else if t0.elapsed() > PATIENCE {
                Some("the machine is busy with another instance")
            } else if gone() {
                Some("the client left")
            } else {
                None
            };
            if over.is_some() || wait.is_some_and(|w| w.is_zero()) {
                t.line.retain(|l| l.0 != ticket);
            }
            if let Some(e) = over {
                drop(h);
                self.1.notify_all();
                return Err(e.into());
            }
            if wait.is_some_and(|w| w.is_zero()) {
                t.active += 1;
                let moves = t.holder != Some(id);
                if moves {
                    (t.holder, t.since, t.moving) = (Some(id), Some(Instant::now()), true);
                }
                drop(h);
                let held = Held { hub: self.clone(), machine: machine.clone(), id };
                if moves {
                    self.unload_others(id, &machine);
                    if let Some(t) = self.lock().turns.get_mut(&machine) {
                        (t.moving, t.since) = (false, Some(Instant::now()));
                    }
                }
                self.1.notify_all();
                return Ok(held);
            }
            h = self.1.wait_timeout(h, wait.unwrap_or(Duration::from_millis(500)).min(Duration::from_millis(500))).unwrap_or_else(|p| p.into_inner()).0;
        }
    }

    /// The turn of the open instance if it can have it without waiting for anything.
    fn turn_now(self: &Arc<Self>, id: u64, conn: Option<ConnSettings>) -> Option<Held> {
        let machine = place(&conn?);
        let mut h = self.lock();
        let others = h.back.values().any(|b| b.id != id && place(&b.conn) == machine);
        let t = h.turns.entry(machine.clone()).or_default();
        if !t.wait(0, id)?.is_zero() || t.holder != Some(id) && others {
            return None;
        }
        if t.holder != Some(id) {
            (t.holder, t.since) = (Some(id), Some(Instant::now()));
        }
        t.active += 1;
        Some(Held { hub: self.clone(), machine, id })
    }

    /// Whether a turn held on to should go to who waits in line.
    fn yields(&self, held: &Held) -> bool {
        self.lock().turns.get(&held.machine).is_some_and(|t| t.line.iter().any(|l| l.1 != held.id) && t.since.is_none_or(|s| s.elapsed() > SLICE))
    }

    /// The other instances of a machine give its GPU back: the open one after what it has queued, one started here that
    /// does not answer stops.
    fn unload_others(&self, id: u64, machine: &str) {
        let (open, back) = {
            let h = self.lock();
            let here = |x: u64| h.insts.iter().any(|i| i.0 == x && place(&i.2) == machine);
            let open = h.open.as_ref().filter(|o| o.id != id && here(o.id)).and_then(|o| o.at.clone());
            let back: Vec<(u64, Option<Endpoint>)> =
                h.back.values().filter(|b| b.id != id && place(&b.conn) == machine).map(|b| (b.id, if let Up::Ready(at) = &*b.state.lock().unwrap_or_else(|p| p.into_inner()) { Some(at.clone()) } else { None })).collect();
            (open, back)
        };
        // (answers once its turn in the instance's queue has come)
        let free = |at: &Endpoint| net::agent_to(PATIENCE).post(format!("{}/studio/free", at.base)).send_json(json!({})).is_ok();
        if let Some(at) = open {
            free(&at);
        }
        for (id, at) in back {
            if !at.is_some_and(|at| free(&at)) {
                self.stop_back(id);
            }
        }
    }

    /// The instance of a service, up, with its services and its turn on its machine: the open one, or one started for it.
    fn reach(self: &Arc<Self>, o: &Offer, gone: &dyn Fn() -> bool) -> Result<Lease, String> {
        if let Some(Open { down: Some(e), .. }) = self.lock().open.as_ref().filter(|x| x.id == o.instance) {
            return Err(crate::i18n::tr(e).to_string());
        }
        let turn = self.turn(o.instance, false, gone)?;
        let t0 = Instant::now();
        while t0.elapsed() < PATIENCE {
            let start = {
                let mut h = self.lock();
                if h.quitting {
                    return Err("Korat is closing".into());
                }
                match h.open.as_ref().filter(|x| x.id == o.instance) {
                    Some(Open { ready: Some(at), .. }) => return Ok(Lease { at: at.clone(), back: None, _turn: turn }),
                    Some(Open { down: Some(e), .. }) => return Err(crate::i18n::tr(e).to_string()),
                    Some(_) => None,
                    None => match h.back.get(&o.instance).cloned() {
                        Some(b) => {
                            let state = b.state.lock().unwrap_or_else(|p| p.into_inner());
                            match &*state {
                                Up::Ready(at) => {
                                    b.active.fetch_add(1, Ordering::SeqCst);
                                    let at = at.clone();
                                    drop(state);
                                    return Ok(Lease { at, back: Some(b), _turn: turn });
                                }
                                Up::Failed(e, when) if when.elapsed() < Duration::from_secs(5) => return Err(crate::i18n::tr(e).to_string()),
                                Up::Failed(..) => {
                                    h.back.remove(&o.instance);
                                    None
                                }
                                Up::Starting => None,
                            }
                        }
                        None => {
                            let Some((id, _, conn)) = h.insts.iter().find(|i| i.0 == o.instance).cloned() else { return Err("its instance is gone".into()) };
                            let b = Arc::new(Back { id, conn, state: Mutex::new(Up::Starting), active: AtomicUsize::new(0), used: Mutex::new(Instant::now()), tunnel: Mutex::new(None), hold: Mutex::default(), handed: AtomicBool::new(false) });
                            h.back.insert(id, b.clone());
                            Some(b)
                        }
                    },
                }
            };
            match start {
                Some(b) => {
                    self.wake();
                    let up = match self.start(&b) {
                        Ok(at) => Up::Ready(at),
                        Err(e) => {
                            b.close_tunnel();
                            Up::Failed(e, Instant::now())
                        }
                    };
                    *b.state.lock().unwrap_or_else(|p| p.into_inner()) = up;
                    self.wake();
                }
                None => std::thread::sleep(Duration::from_millis(150)),
            }
        }
        Err("its instance did not come up in time".into())
    }

    /// Starts an instance for requests and gives it its services.
    fn start(self: &Arc<Self>, b: &Arc<Back>) -> Result<Endpoint, String> {
        let s = &b.conn;
        // (it was closed a moment ago: it stops first)
        conn::wait_stop(s);
        let mut started = false;
        let port = loop {
            match conn::find(s) {
                Found::Running(p, ..) => {
                    hold::running(s, &b.hold)?;
                    break p;
                }
                Found::Stopped if started => return Err("服务端起来又停了（日志在下面）".into()),
                Found::Stopped => {
                    hold::start(s, &b.hold).map_err(|e| format!("启动失败：{}", e.trim()))?;
                    started = true;
                }
                Found::Missing(Link::Down(e) | Link::NeedsSetup(e)) => return Err(e),
                Found::Missing(_) => return Err("连不上".into()),
            }
        };
        self.watch_idle();
        let err = Arc::new(Mutex::new(String::new()));
        let local = match s.mode {
            Mode::Local | Mode::NoEngine => port,
            Mode::Ssh => {
                let local = net::free_port().ok_or("本机找不到空闲端口")?;
                *b.tunnel.lock().unwrap_or_else(|p| p.into_inner()) = Some(conn::open_tunnel(s, local, port, err.clone())?);
                local
            }
        };
        let at = Endpoint { base: format!("http://127.0.0.1:{local}"), key: String::new() };
        let t0 = Instant::now();
        let info = loop {
            match at.get_json("/studio/info") {
                Ok(v) => break v,
                Err(e) if t0.elapsed() > Duration::from_secs(15) => {
                    let ssh = err.lock().unwrap_or_else(|p| p.into_inner()).trim().to_owned();
                    return Err(if ssh.is_empty() { e } else { format!("SSH：{ssh}") });
                }
                Err(_) => std::thread::sleep(Duration::from_millis(250)),
            }
        };
        if info["services"] != true {
            return Err(TOO_OLD.into());
        }
        let set: Vec<Value> = self.lock().offers.iter().filter(|o| o.instance == b.id).map(|o| o.body.clone()).collect();
        at.post_json("/studio/services", &json!({"services": set}))?;
        Ok(at)
    }

    /// Stops an instance started here.
    fn stop_back(&self, id: u64) {
        let Some(b) = self.lock().back.remove(&id) else { return };
        b.close_tunnel();
        // (one that ran already, and that no front end started, goes on)
        if hold::let_go(&b.conn, &b.hold) {
            conn::stop_instance(b.conn.clone());
        }
        self.wake();
    }

    /// Instances started here stop once nothing has asked for them for a while.
    fn watch_idle(self: &Arc<Self>) {
        let hub = self.clone();
        std::thread::spawn(move || {
            loop {
                std::thread::sleep(Duration::from_secs(15));
                let idle: Vec<u64> = {
                    let h = hub.lock();
                    if h.back.is_empty() {
                        return;
                    }
                    h.back.values().filter(|b| b.active.load(Ordering::SeqCst) == 0 && b.used.lock().unwrap_or_else(|p| p.into_inner()).elapsed() > IDLE).map(|b| b.id).collect()
                };
                for id in idle {
                    hub.stop_back(id);
                }
            }
        });
    }
}

impl Inner {
    /// A service's entry in /v1/models.
    fn listed(&self, o: &Offer) -> Value {
        let inst = self.insts.iter().find(|i| i.0 == o.instance).map(|i| i.1.as_str()).unwrap_or("");
        let mut v = json!({"id": o.id, "object": "model", "owned_by": "korat", "type": "chat", "display_name": o.id, "instance": inst, "root": o.body["model"], "max_model_len": o.body["ctx"], "max_output_tokens": o.body["max_tokens"]});
        if o.modalities.is_array() {
            v["input_modalities"] = o.modalities.clone();
        }
        v
    }
}

// ---------------------------------------------------------------- MCP's words

fn rpc_ok(id: Value, result: Value) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "result": result})
}

fn rpc_fault(id: Value, code: i64, e: &str) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": e}})
}

/// A tool that could not do it: said as its result, which the model reads.
fn tool_fault(e: &str) -> Value {
    json!({"content": [{"type": "text", "text": e}], "isError": true})
}

/// What a tool made, as MCP content (`graph::tool::results`), put in `dir` too when there is one.
fn tool_result(data: &[graph::Data], kept: &Path, dir: Option<&Path>, origin: Option<&str>, w: &Words) -> Value {
    let mut put = |file: &Path, ext: &str| {
        if let Some(text) = origin {
            crate::origin::mark(file, text);
        }
        let placed = crate::outputs::place_numbered(dir?, ext, |to| std::fs::copy(file, to).map(|_| ()));
        Some(placed.map(|p| p.display().to_string()).map_err(|e| e.to_string()))
    };
    let mut files = Vec::new();
    let content: Vec<Value> = graph::tool::results(data, kept, &mut put, w)
        .into_iter()
        .map(|piece| match piece {
            Piece::Text(t) => json!({"type": "text", "text": t}),
            Piece::File { said, path, kind } => {
                files.push(json!({"path": path, "kind": kind}));
                json!({"type": "text", "text": said})
            }
            Piece::Picture(png) => json!({"type": "image", "mimeType": "image/png", "data": base64_simd::STANDARD.encode_to_string(&png)}),
        })
        .collect();
    json!({"content": content, "isError": false, "_meta": {META_FILES: files}})
}

/// What an MCP client's folder in its workspace is called (`.<this>/output`): the app's short name, from the name it
/// says it has (`claude-code`: claude, `codex-mcp-client`: codex, `cursor-vscode`: cursor, `Visual Studio Code`: vscode …).
fn app_folder(client: &str) -> String {
    const KNOWN: [&str; 11] = ["claude", "codex", "cursor", "windsurf", "gemini", "copilot", "cline", "zed", "goose", "opencode", "korat"];
    let c = client.to_ascii_lowercase();
    if let Some(k) = KNOWN.iter().find(|k| c.contains(*k)) {
        return (*k).into();
    }
    if c.contains("visual studio code") || c.contains("vscode") {
        return "vscode".into();
    }
    let word = c.split(|ch: char| !ch.is_ascii_alphanumeric()).find(|w| !w.is_empty() && *w != "mcp").unwrap_or("");
    if word.is_empty() { "agent".into() } else { word.chars().take(32).collect() }
}

/// A path the way it was given, `~/` the home folder.
fn home_path(s: &str) -> PathBuf {
    match s.strip_prefix("~/").or(s.strip_prefix("~\\")) {
        Some(rest) => std::env::home_dir().unwrap_or_default().join(rest),
        None => PathBuf::from(s),
    }
}

/// The folder a `file://` URI names (an MCP root), when it is one of this computer.
fn file_path(uri: &str) -> Option<PathBuf> {
    let rest = uri.strip_prefix("file://")?;
    let rest = rest.strip_prefix("localhost").unwrap_or(rest);
    let mut bytes = Vec::with_capacity(rest.len());
    let mut it = rest.bytes();
    while let Some(b) = it.next() {
        if b != b'%' {
            bytes.push(b);
            continue;
        }
        let hex = [it.next()?, it.next()?];
        bytes.push(u8::from_str_radix(std::str::from_utf8(&hex).ok()?, 16).ok()?);
    }
    let s = String::from_utf8(bytes).ok()?;
    // (Windows: /C:/…)
    let s = match s.strip_prefix('/') {
        Some(drive) if cfg!(windows) && drive.as_bytes().get(1) == Some(&b':') => drive.to_owned(),
        _ => s,
    };
    let p = PathBuf::from(s);
    p.is_absolute().then_some(p)
}

fn accepted(c: &mut TcpStream) {
    let _ = c.write_all(b"HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
}

/// What the Agent in this window is told: the gateway its models are behind (its port and key), and those models.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ForAgent {
    pub gateway: Option<(u16, String)>,
    pub models: Vec<Value>,
}

/// The same, when the gateway was told something since `seen` (what this answered last, with what it answers now).
pub fn for_agent_since(seen: u64) -> Option<(u64, ForAgent)> {
    let told = HUB.get()?.lock().told;
    (told != seen).then(|| (told, for_agent()))
}

pub fn for_agent() -> ForAgent {
    hub().for_agent()
}

impl Hub {
    /// What the Agent is told: every instance's models (open or not, behind its own gateway).
    fn for_agent(&self) -> ForAgent {
        let h = self.lock();
        ForAgent { gateway: h.gateway.clone(), models: h.offers.iter().map(|o| h.listed(o)).collect() }
    }
}

// ---------------------------------------------------------------- HTTP, as much as it takes

struct Request {
    method: String,
    path: String,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl Request {
    /// None: the client left without asking anything.
    fn read(c: &mut TcpStream) -> Result<Option<Request>, (u16, String)> {
        let bad = |e: &str| (400, e.to_owned());
        let lost = |e: std::io::Error| (400, e.to_string());
        let mut buf = Vec::new();
        let mut chunk = [0u8; 16 << 10];
        let end = loop {
            if let Some(i) = find(&buf, b"\r\n\r\n") {
                break i;
            }
            if buf.len() > 64 << 10 {
                return Err((431, "the headers are too long".into()));
            }
            let n = c.read(&mut chunk).map_err(lost)?;
            if n == 0 {
                return if buf.is_empty() { Ok(None) } else { Err(bad("the request ends early")) };
            }
            buf.extend_from_slice(&chunk[..n]);
        };
        let head = std::str::from_utf8(&buf[..end]).map_err(|_| bad("the headers are not text"))?.to_owned();
        let mut lines = head.split("\r\n");
        let mut first = lines.next().unwrap_or("").split(' ');
        let (method, path) = (first.next().unwrap_or("").to_owned(), first.next().unwrap_or("").to_owned());
        let headers: Vec<(String, String)> = lines.filter_map(|l| l.split_once(':')).map(|(k, v)| (k.trim().to_ascii_lowercase(), v.trim().to_owned())).collect();
        let mut r = Request { method, path, headers, body: buf.split_off(end + 4) };
        if r.header("expect").is_some_and(|v| v.eq_ignore_ascii_case("100-continue")) {
            c.write_all(b"HTTP/1.1 100 Continue\r\n\r\n").map_err(lost)?;
        }
        if r.header("transfer-encoding").is_some_and(|v| v.to_ascii_lowercase().contains("chunked")) {
            let mut raw = std::mem::take(&mut r.body);
            let mut at = 0;
            loop {
                let mut more = |raw: &mut Vec<u8>, upto: usize| -> Result<(), (u16, String)> {
                    while raw.len() < upto {
                        let n = c.read(&mut chunk).map_err(lost)?;
                        if n == 0 {
                            return Err(bad("the body ends early"));
                        }
                        raw.extend_from_slice(&chunk[..n]);
                    }
                    Ok(())
                };
                let eol = loop {
                    if let Some(i) = find(&raw[at..], b"\r\n") {
                        break at + i;
                    }
                    let l = raw.len();
                    if l - at > 1024 {
                        return Err(bad("a chunk without a size"));
                    }
                    more(&mut raw, l + 1)?;
                };
                let size = std::str::from_utf8(&raw[at..eol]).ok().and_then(|s| usize::from_str_radix(s.split(';').next().unwrap_or("").trim(), 16).ok()).ok_or_else(|| bad("a chunk without a size"))?;
                if size > MOST || r.body.len() + size > MOST {
                    return Err((413, "the request is too large".into()));
                }
                if size == 0 {
                    break;
                }
                more(&mut raw, eol + 2 + size + 2)?;
                r.body.extend_from_slice(&raw[eol + 2..eol + 2 + size]);
                raw.drain(..eol + 2 + size + 2);
                at = 0;
            }
        } else if let Some(v) = r.header("content-length") {
            let n: usize = v.parse().map_err(|_| bad("Content-Length is not a number"))?;
            if n > MOST {
                return Err((413, "the request is too large".into()));
            }
            while r.body.len() < n {
                let k = c.read(&mut chunk).map_err(lost)?;
                if k == 0 {
                    return Err(bad("the body ends early"));
                }
                r.body.extend_from_slice(&chunk[..k]);
            }
            r.body.truncate(n);
        } else {
            r.body.clear();
        }
        Ok(Some(r))
    }

    fn header(&self, k: &str) -> Option<&str> {
        self.headers.iter().find(|(n, _)| n == k).map(|(_, v)| v.as_str())
    }

    /// Asked by a program on this computer, not by a web page of somewhere else (its Origin), also not by way of a name
    /// that leads here (its Host).
    fn local(&self) -> bool {
        let here = |at: &str| {
            let name = match at.strip_prefix('[') {
                Some(v6) => v6.split(']').next().unwrap_or(""),
                None => at.split(':').next().unwrap_or(""),
            };
            matches!(name.to_ascii_lowercase().as_str(), "127.0.0.1" | "localhost" | "::1")
        };
        self.header("host").is_none_or(here) && self.header("origin").is_none_or(|o| o.split_once("://").is_some_and(|(_, at)| here(at)))
    }
}

fn find(hay: &[u8], what: &[u8]) -> Option<usize> {
    hay.windows(what.len()).position(|w| w == what)
}

/// An error in the words of the API that was asked.
fn fault(anthropic: bool, kind: &str, e: &str) -> Value {
    if anthropic { json!({"type": "error", "error": {"type": kind, "message": e}}) } else { json!({"error": {"message": e, "type": kind, "param": null, "code": null}}) }
}

fn answer(c: &mut TcpStream, code: u16, v: &Value) {
    answer_with(c, code, v, "");
}

/// The same, with more headers (each ending in CRLF).
fn answer_with(c: &mut TcpStream, code: u16, v: &Value, headers: &str) {
    let body = v.to_string();
    let words = match code {
        200 => "OK",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        413 => "Content Too Large",
        503 => "Service Unavailable",
        502 => "Bad Gateway",
        _ => "Bad Request",
    };
    let _ = c.write_all(format!("HTTP/1.1 {code} {words}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n{headers}Connection: close\r\n\r\n{body}", body.len()).as_bytes());
    let _ = c.shutdown(Shutdown::Write);
}

/// A name as a header can hold it.
fn percent(s: &str) -> String {
    s.bytes().map(|b| if b.is_ascii_alphanumeric() || b"-._~".contains(&b) { (b as char).to_string() } else { format!("%{b:02X}") }).collect()
}

/// Hands a request on to an instance and its answer back as it comes. A client that leaves ends its generation.
/// Whether the other side closed the connection (nothing is read off it).
fn closed(c: &TcpStream) -> bool {
    if c.set_nonblocking(true).is_err() {
        return true;
    }
    let mut b = [0u8; 1];
    let r = c.peek(&mut b);
    let _ = c.set_nonblocking(false);
    match r {
        Ok(n) => n == 0,
        Err(e) => e.kind() != ErrorKind::WouldBlock,
    }
}

fn pass(mut c: TcpStream, r: &Request, path: &str, at: &Endpoint, service: &str, anthropic: bool) {
    let host = at.base.trim_start_matches("http://");
    let up = host.parse().map_err(|_| std::io::Error::other("no address")).and_then(|a| TcpStream::connect_timeout(&a, Duration::from_secs(10)));
    let mut up = match up {
        Ok(u) => u,
        Err(e) => return answer(&mut c, 502, &fault(anthropic, "api_error", &format!("the instance does not answer: {e}"))),
    };
    let _ = up.set_nodelay(true);
    let mut head = format!("{} {path} HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\nContent-Length: {}\r\nX-Korat-Service: {}\r\n", r.method, r.body.len(), percent(service));
    for k in ["content-type", "accept", "anthropic-version", "user-agent"] {
        if let Some(v) = r.header(k) {
            head.push_str(&format!("{k}: {v}\r\n"));
        }
    }
    head.push_str("\r\n");
    if let Err(e) = up.write_all(head.as_bytes()).and_then(|_| up.write_all(&r.body)) {
        return answer(&mut c, 502, &fault(anthropic, "api_error", &format!("the instance does not answer: {e}")));
    }
    let gone = match (c.try_clone(), up.try_clone()) {
        (Ok(mut c2), Ok(up2)) => {
            let _ = c2.set_read_timeout(None);
            Some(std::thread::spawn(move || {
                let mut b = [0u8; 1024];
                while matches!(c2.read(&mut b), Ok(n) if n > 0) {}
                let _ = up2.shutdown(Shutdown::Both);
            }))
        }
        _ => None,
    };
    let mut buf = vec![0u8; 64 << 10];
    let mut any = false;
    loop {
        match up.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                any = true;
                if c.write_all(&buf[..n]).is_err() {
                    break;
                }
            }
            Err(e) if e.kind() == ErrorKind::Interrupted => {}
            Err(_) => break,
        }
    }
    if !any {
        answer(&mut c, 502, &fault(anthropic, "api_error", "the instance ended the connection without an answer"));
    }
    let _ = up.shutdown(Shutdown::Both);
    // (what was written still goes out; then the thread above sees the end)
    let _ = c.shutdown(Shutdown::Both);
    if let Some(t) = gone {
        let _ = t.join();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;

    fn node(id: u64, model: &str, p: Value) -> ServiceNode {
        // (on a gateway at the port it says, if it says one)
        let port = p["port"].as_f64().filter(|_| p["expose"] == true).map(|x| x as u16).unwrap_or(0);
        let params: graph::Params = serde_json::from_value(p).unwrap();
        ServiceNode { tab: 1, node: id, llm: params.clone(), params, title: String::new(), model: model.into(), gateway: Some((9, port)) }
    }

    fn inst(id: u64, name: &str) -> Instance {
        Instance { id, name: name.into(), ..Default::default() }
    }

    #[test]
    fn names_are_told_apart() {
        let (a, b) = (inst(1, "Krea"), inst(2, "LLM 机"));
        let first = [node(5, "llm/Qwen4-35B-A3B", json!({"effort": "低", "ctx": 32768.0, "top_k": 20.0})), node(6, "Qwen4-35B-A3B", json!({"expose": true, "port": 8000.0})), node(7, "", json!({}))];
        let second = [node(5, "Qwen4-35B-A3B", json!({"name": " mine "})), node(6, "qwen3.5-9b/model.safetensors", json!({"expose": false, "port": 8000.0})), node(8, "Qwen4-35B-A3B", json!({}))];
        let v = offers(&[(&a, &first), (&b, &second)], &|id| if id == 1 { "te/qwen3.5_9b_int8.safetensors".into() } else { String::new() });
        let ids: Vec<(&str, &str, Option<u16>)> = v.iter().map(|o| (o.name.as_str(), o.id.as_str(), o.port)).collect();
        assert_eq!(
            ids,
            [
                ("Qwen4-35B-A3B", "Qwen4-35B-A3B@Krea", None),
                ("Qwen4-35B-A3B-2", "Qwen4-35B-A3B-2", Some(8000)),
                ("qwen3.5_9b_int8", "qwen3.5_9b_int8", None),
                ("mine", "mine", None),
                ("qwen3.5-9b", "qwen3.5-9b", None),
                ("Qwen4-35B-A3B", "Qwen4-35B-A3B@LLM 机", None),
            ]
        );
        assert_eq!((v[0].body["effort"].clone(), v[0].body["ctx"].clone(), v[0].body["top_k"].clone()), (json!("低"), json!(32768), json!(20)));
    }

    /// A service's line goes to its backend as it is written, with its LoRAs; what /v1/models says is read here too, for one whose instance is not open.
    #[test]
    fn a_service_goes_with_its_line_and_loras() {
        let a = inst(1, "Krea");
        let of = |p: Value| offers(&[(&a, &[node(5, "Qwen4-35B-A3B", p)])], &|_| String::new()).remove(0).body;
        let line = "--temp 0.7 --ctx 9000 # --ctx 1\n-n 512 --ctx=32768 --spec mtp:3";
        let b = of(json!({"args": line, "loras": [["a.gguf", 0.5], ["b", 1.0, {"merged": true}], ["c.gguf", 2.0, {}], ["", 1.0]]}));
        assert_eq!((b["args"].as_str(), b["ctx"].as_u64(), b["max_tokens"].as_u64()), (Some(line), Some(32768), Some(512)));
        assert_eq!(b["llm"], json!({"loras": [["a.gguf", 0.5], {"file": "b", "strength": 1.0, "merged": true}, ["c.gguf", 2.0]]}));
        let b = of(json!({}));
        assert_eq!((b["args"].as_str(), b["ctx"].as_u64(), b["max_tokens"].clone(), b["llm"].clone()), (Some(""), Some(65536), Value::Null, Value::Null));
        // (one of before, with a dialog's settings)
        assert_eq!(of(json!({"llm": {"slots": 8}, "loras": [["a.gguf", 1.0]]}))["llm"], json!({"slots": 8, "loras": [["a.gguf", 1.0]]}));
    }

    /// A stand-in for an instance: answers each request with what it got; a body with "slow" is streamed until the
    /// client leaves, which it tells.
    fn fake_instance(left: mpsc::Sender<()>) -> Endpoint {
        let l = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let at = l.local_addr().unwrap();
        std::thread::spawn(move || {
            for c in l.incoming() {
                let (mut c, left) = (c.unwrap(), left.clone());
                std::thread::spawn(move || {
                    let Ok(Some(r)) = Request::read(&mut c) else { return };
                    if r.path == "/studio/free" {
                        let _ = left.send(());
                    }
                    if find(&r.body, b"slow").is_some() {
                        let _ = c.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n");
                        while c.write_all(b"data: {}\n\n").is_ok() {
                            std::thread::sleep(Duration::from_millis(5));
                        }
                        let _ = left.send(());
                        return;
                    }
                    answer(&mut c, 200, &json!({"path": r.path, "service": r.header("x-korat-service"), "key": r.header("authorization"), "body": String::from_utf8_lossy(&r.body)}));
                });
            }
        });
        Endpoint { base: format!("http://{at}"), key: String::new() }
    }

    fn ask(port: u16, raw: &str) -> (u16, Value) {
        let mut c = TcpStream::connect(("127.0.0.1", port)).unwrap();
        c.write_all(raw.as_bytes()).unwrap();
        let mut s = String::new();
        c.read_to_string(&mut s).unwrap();
        let (head, body) = s.split_once("\r\n\r\n").unwrap();
        (head.split(' ').nth(1).unwrap().parse().unwrap(), serde_json::from_str(body).unwrap_or(Value::Null))
    }

    #[test]
    fn a_conversation_is_no_longer_than_the_model_takes() {
        let insts = [inst(1, "Krea")];
        let models = json!({"llm": [{"name": "Phi", "error": "no"}, {"name": "Tiny", "ctx": 2048}, {"name": "Old"}], "fit": {"language": ["Phi", "Tiny", "Old"]}});
        let ctx = |model: &str, ctx: f64| {
            let mut v = offers(&[(&insts[0], &[node(5, model, json!({"ctx": ctx}))])], &|_| String::new());
            within(&mut v[0], &models);
            v[0].body["ctx"].as_u64()
        };
        assert_eq!([ctx("Tiny", 65536.0), ctx("Tiny", 1024.0), ctx("", 65536.0), ctx("Old", 65536.0), ctx("gone", 4096.0)], [Some(2048), Some(1024), Some(2048), Some(65536), Some(4096)]);
    }

    #[test]
    fn what_a_service_takes_is_what_its_instance_says() {
        assert_eq!(modalities(None), Value::Null);
        assert_eq!(modalities(Some(&json!({"error": "gone"}))), Value::Null);
        assert_eq!(modalities(Some(&json!({"vision": true}))), json!(["text", "image"]));
        assert_eq!(modalities(Some(&json!({"vision": true, "input_modalities": ["text", "image", "video"]}))), json!(["text", "image", "video"]));
        let insts = [inst(1, "Krea")];
        let mut v = offers(&[(&insts[0], &[node(5, "Qwen3.5-9B", json!({}))])], &|_| String::new());
        let inner = Inner::default();
        assert!(inner.listed(&v[0]).get("input_modalities").is_none(), "an instance that is not open says nothing");
        v[0].modalities = json!(["text"]);
        assert_eq!(inner.listed(&v[0])["input_modalities"], json!(["text"]));
    }

    #[test]
    fn the_gateway_hands_requests_on() {
        let (tx, left) = mpsc::channel();
        let at = fake_instance(tx);
        let insts = [inst(1, "Krea"), inst(2, "other")];
        let port = net::free_port().unwrap();
        let of = |v: Value| offers(&[(&insts[0], &[node(5, "Qwen4", json!({"name": "猫", "expose": true, "port": v}))])], &|_| String::new());
        let hub = Arc::new(Hub::default());
        hub.set(&of(json!(port)), &[], &insts, Some(Open { id: 1, ready: Some(at.clone()), at: Some(at.clone()), down: None }));
        let (gate, key) = hub.lock().gateway.clone().expect("the Agent's gateway is up");
        let key = key.as_str();
        // the key, and who asks
        assert_eq!(ask(gate, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n").0, 401);
        assert_eq!(ask(gate, &format!("GET /v1/models HTTP/1.1\r\nHost: localhost:{gate}\r\nx-api-key: {key}\r\n\r\n")).1["data"][0]["id"], "猫");
        assert_eq!(ask(gate, &format!("GET /{key}/v1/models HTTP/1.1\r\nHost: localhost:{gate}\r\n\r\n")).1["data"][0]["id"], "猫");
        assert_eq!(ask(gate, &format!("GET /{key}x/v1/models HTTP/1.1\r\nHost: localhost:{gate}\r\n\r\n")).0, 401);
        assert_eq!(ask(gate, &format!("GET /{key}/v1/models HTTP/1.1\r\nHost: localhost\r\nOrigin: https://evil.example\r\n\r\n")).0, 403);
        assert_eq!(ask(port, "GET /v1/models HTTP/1.1\r\nHost: evil.example\r\n\r\n").0, 403);
        assert_eq!(ask(port, "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: https://evil.example\r\n\r\n").0, 403);
        assert_eq!(ask(port, "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: null\r\n\r\n").0, 403);
        assert_eq!(ask(port, "GET /v1/models HTTP/1.1\r\nHost: [::1]:80\r\nOrigin: http://localhost:3000\r\n\r\n").0, 200);
        // by its name, by any name at its own port, and by one nobody has
        let chat = |model: &str| json!({"model": model, "messages": []}).to_string();
        let req = |b: &str| format!("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {key}\r\nContent-Length: {}\r\n\r\n{b}", b.len());
        let (code, v) = ask(gate, &req(&chat("猫")));
        assert_eq!((code, v["service"].clone(), v["key"].clone(), v["body"].clone()), (200, json!("%E7%8C%AB"), Value::Null, json!(chat("猫"))));
        assert_eq!(ask(gate, &req(&chat("gpt-5"))).0, 404);
        assert_eq!(ask(port, &req(&chat("gpt-5"))).1["service"], "%E7%8C%AB");
        // a body in chunks
        let (code, v) = ask(port, "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n7;x=y\r\n, world\r\n0\r\n\r\n");
        assert_eq!((code, v["body"].clone(), v["path"].clone()), (200, json!("hello, world"), json!("/v1/messages")));
        // a client that leaves ends it at the instance
        let mut c = TcpStream::connect(("127.0.0.1", port)).unwrap();
        c.write_all(req("slow").as_bytes()).unwrap();
        let mut b = [0u8; 64];
        assert!(c.read(&mut b).unwrap() > 0);
        drop(c);
        left.recv_timeout(Duration::from_secs(5)).expect("the instance saw the client leave");
        // the port closes with its node; another program's port is said
        let held = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let taken = held.local_addr().unwrap().port();
        hub.set(&of(json!(taken)), &[], &insts, Some(Open { id: 1, ready: Some(at.clone()), at: Some(at), down: None }));
        assert!(hub.lock().port_errors[&taken].contains(&taken.to_string()) && !hub.lock().ports.contains_key(&port));
        std::thread::sleep(Duration::from_millis(50));
        assert!(TcpStream::connect(("127.0.0.1", port)).is_err());
        // one that cannot come up says why
        hub.set(&of(json!(port)), &[], &insts, Some(Open { id: 1, ready: None, at: None, down: Some("no".into()) }));
        assert_eq!(ask(port, &req("{}")), (503, json!({"error": {"message": "no", "type": "api_error", "param": null, "code": null}})));
    }

    /// A service answers other programs in the protocol it has, Korat's own Agent in any. One on no gateway is the Agent's alone.
    #[test]
    fn a_service_speaks_the_protocol_it_was_given() {
        let at = fake_instance(mpsc::channel().0);
        let insts = [inst(1, "Krea")];
        let port = net::free_port().unwrap();
        let service = |id: u64, name: &str, protocol: &str, on: bool| ServiceNode { gateway: on.then_some((9, port)), ..node(id, "Qwen4", json!({"name": name, "protocol": protocol})) };
        let set = |nodes: &[ServiceNode]| {
            let hub = Arc::new(Hub::default());
            hub.set(&offers(&[(&insts[0], nodes)], &|_| String::new()), &[], &insts, Some(Open { id: 1, ready: Some(at.clone()), at: Some(at.clone()), down: None }));
            hub
        };
        let hub = set(&[service(1, "chat", "OpenAI Chat Completions", true), service(2, "claude", "Anthropic Messages", true), service(3, "answers", "OpenAI Responses", true), service(4, "all", "全部", true), service(5, "own", "全部", false)]);
        let (gate, key) = hub.lock().gateway.clone().unwrap();
        let post = |port: u16, path: &str, model: &str| {
            let b = json!({"model": model}).to_string();
            ask(port, &format!("POST {path} HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {key}\r\nContent-Length: {}\r\n\r\n{b}", b.len()))
        };
        let paths = ["/v1/chat/completions", "/v1/completions", "/v1/messages", "/v1/messages/count_tokens", "/v1/responses"];
        for (model, takes) in [("chat", [true, true, false, false, false]), ("claude", [false, false, true, true, false]), ("answers", [false, false, false, false, true]), ("all", [true; 5]), ("own", [false; 5])] {
            assert_eq!(paths.map(|p| post(port, p, model).0 == 200), takes, "{model}");
            // (the Agent has every one of them, in whatever it asks in)
            assert_eq!(paths.map(|p| post(gate, p, model).0), [200; 5], "{model}");
        }
        assert_eq!(post(port, "/v1/messages", "chat").1["error"]["message"], "`chat` is served here as OpenAI Chat Completions, not as Anthropic Messages.");
        assert_eq!(post(port, "/v1/chat/completions", "own").1["error"]["message"], "The model `own` does not exist.");
        let ids = |port: u16| ask(port, &format!("GET /v1/models HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {key}\r\n\r\n")).1["data"].as_array().unwrap().iter().map(|m| m["id"].as_str().unwrap().to_owned()).collect::<Vec<_>>();
        assert_eq!((ids(port), ids(gate)), (["chat", "claude", "answers", "all"].map(str::to_owned).to_vec(), ["chat", "claude", "answers", "all", "own"].map(str::to_owned).to_vec()));
        // (an answer that was kept, by its id; another path of that API is nothing here)
        let get = |path: &str| ask(port, &format!("GET {path} HTTP/1.1\r\nHost: localhost\r\n\r\n"));
        assert_eq!((get("/v1/responses/resp_1").1["path"].clone(), get("/v1/responses/a/b").0, get("/v1/chat/completions").0), (json!("/v1/responses/resp_1"), 404, 404));
        // (alone on its gateway it takes any name, in its protocol alone)
        hub.set(&[], &[], &insts, None);
        std::thread::sleep(Duration::from_millis(50));
        let hub = set(&[service(2, "claude", "Anthropic Messages", true)]);
        assert_eq!((post(port, "/v1/messages", "claude-opus-5").0, post(port, "/v1/chat/completions", "gpt-5").1["error"]["message"].clone()), (200, json!("`claude` is served here as Anthropic Messages, not as OpenAI Chat Completions.")));
        hub.set(&[], &[], &insts, None);
    }

    /// The Agent is the whole app's: it is told every instance's models, with none open or one.
    #[test]
    fn the_agent_is_told_every_instances_models() {
        let insts = [inst(1, "Krea"), inst(2, "LLM 机")];
        let all = offers(&[(&insts[0], &[node(5, "Qwen4", json!({"name": "猫"}))]), (&insts[1], &[node(6, "Qwen3.5", json!({"name": "狗"}))])], &|_| String::new());
        let hub = Arc::new(Hub::default());
        hub.set(&all, &[], &insts, None);
        let none_open = hub.for_agent();
        let names = |t: &ForAgent| t.models.iter().map(|m| (m["id"].as_str().unwrap_or("").to_owned(), m["instance"].as_str().unwrap_or("").to_owned())).collect::<Vec<_>>();
        assert!(none_open.gateway.is_some());
        assert_eq!(names(&none_open), [("猫".to_owned(), "Krea".to_owned()), ("狗".to_owned(), "LLM 机".to_owned())]);
        hub.set(&all, &[], &insts, Some(Open { id: 2, ready: None, at: None, down: None }));
        assert_eq!(hub.for_agent(), none_open);
        // (its gateway is for its models: another program's tools do not need one)
        let hub = Arc::new(Hub::default());
        let tool = ToolOffer { instance: 2, tab: 1, node: 3, gateway: 9, port: net::free_port().unwrap(), name: "make_image".into(), ..Default::default() };
        hub.set(&[], &[tool], &insts, Some(Open { id: 2, ready: None, at: None, down: None }));
        assert_eq!(hub.for_agent(), ForAgent::default());
        hub.set(&[], &[], &insts, None);
    }

    /// A gateway with tools answers MCP at /mcp: what it is (by its name), its tools (another gateway's are not there),
    /// and no more.
    #[test]
    fn a_gateway_lists_its_tools_over_mcp() {
        let insts = [inst(1, "Krea")];
        let (port, other) = (net::free_port().unwrap(), net::free_port().unwrap());
        let prompt =
            korat_parts::tools::ToolParam { name: "prompt".into(), kind: "text".into(), file: false, schema: json!({"type": "string"}), required: true, node: "Text".into(), key: "korat.input.text.text".into(), input: "Text".into() };
        let spec = |name: &str| ToolSpec { id: name.into(), about: format!("{name}!"), params: vec![prompt.clone()] };
        let tool = |node: u64, port: u16, name: &str| ToolOffer { instance: 1, tab: 1, node, gateway: 9, port, server: "poster".into(), name: name.into(), spec: spec(name), labels: vec!["提示词".into()], returns: vec!["image"] };
        let hub = Arc::new(Hub::default());
        hub.set(&[], &[tool(3, port, "make_image"), tool(4, other, "make_video")], &insts, Some(Open { id: 1, ready: None, at: None, down: None }));
        hub.lock().outputs = "/kept/mcp".into();
        let rpc = |port: u16, body: Value| {
            let b = body.to_string();
            ask(port, &format!("POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nAccept: application/json, text/event-stream\r\nContent-Length: {}\r\n\r\n{b}", b.len()))
        };
        let (code, v) = rpc(port, json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "t", "version": "0"}}}));
        assert_eq!((code, v["id"].clone(), v["result"]["protocolVersion"].clone(), v["result"]["serverInfo"]["name"].clone()), (200, json!(1), json!("2025-03-26"), json!("poster")));
        assert!(v["result"]["capabilities"]["tools"].is_object());
        assert_eq!(rpc(port, json!({"jsonrpc": "2.0", "method": "notifications/initialized"})).0, 202);
        let (_, v) = rpc(port, json!({"jsonrpc": "2.0", "id": "a", "method": "tools/list"}));
        assert_eq!(v["result"]["tools"], json!([{
            "name": "make_image", "description": "make_image!", "inputSchema": graph::tool::schema(std::slice::from_ref(&prompt), Caller::Program { folder: "/kept/mcp", workspaces: false }, &Words::builtin()),
            "_meta": {"korat/tool": {"params": [{"name": "prompt", "label": "提示词", "kind": "text", "file": false}], "returns": ["image"]}},
        }]));
        assert_eq!(v["result"]["tools"][0]["inputSchema"]["properties"]["prompt"]["description"], "Text · Text");
        // (where the results go: what this client can be given)
        assert!(v["result"]["tools"][0]["inputSchema"]["properties"]["output_dir"]["description"].as_str().unwrap().contains("/kept/mcp"));
        assert_eq!(rpc(other, json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})).1["result"]["tools"][0]["name"], "make_video");
        assert_eq!(rpc(port, json!({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "make_video", "arguments": {}}})).1["error"]["code"], -32602);
        assert_eq!(rpc(port, json!({"jsonrpc": "2.0", "id": 4, "method": "resources/list"})).1["error"]["code"], -32601);
        assert_eq!(ask(port, "GET /mcp HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n").0, 405);
        // (a web page is turned away)
        assert_eq!(ask(port, "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: https://evil.example\r\nContent-Length: 2\r\n\r\n{}").0, 403);
        // the tools go with their nodes: the port closes
        hub.set(&[], &[], &insts, None);
        std::thread::sleep(Duration::from_millis(50));
        assert!(TcpStream::connect(("127.0.0.1", port)).is_err());
    }

    /// A gateway, a port, is named by its first node that has a name (none: `korat`); of two tools of one ID on it the
    /// second gets a number.
    #[test]
    fn tools_are_named_on_their_gateway() {
        let t = |port: u16, server: &str, name: &str| ToolOffer { instance: 1, port, server: server.into(), name: name.into(), ..Default::default() };
        let mut v = [t(8000, "", "make_image"), t(8000, "", "make_image"), t(8001, "poster", "make_image"), t(8002, "", "make_image"), t(8000, "main", "make_video")];
        name_tools(&mut v);
        let named = v.iter().map(|t| (t.server.as_str(), t.name.as_str())).collect::<Vec<_>>();
        assert_eq!(named, [("main", "make_image"), ("main", "make_image_2"), ("poster", "make_image"), ("korat", "make_image"), ("main", "make_video")]);
    }

    /// What a tool made, as MCP content: every file kept in the outputs folder, put in the folder asked for too, and
    /// named there by a short number; the model told where each is.
    #[test]
    fn tool_results_are_mcp_content() {
        use graph::{Data, Px};
        let root = std::env::temp_dir().join(format!("korat-tool-result-{}", fastrand::u64(..)));
        let (kept, ws) = (root.join("outputs").join("mcp"), root.join("ws").join(".claude").join("output"));
        let src = root.join("a.mp4");
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(&src, b"video").unwrap();
        let px = Px::rgba(image::RgbaImage::from_pixel(2, 1, image::Rgba([255, 0, 0, 255])));
        let made = [Data::Image(vec![px]), Data::Text(vec!["hi".into()]), Data::Video(vec![(src.clone(), 1)]), Data::Number(vec![2.5])];
        let v = tool_result(&made, &kept, Some(&ws), None, &Words::builtin());
        let c = v["content"].as_array().unwrap();
        assert_eq!((c[0]["type"].clone(), c[0]["mimeType"].clone()), (json!("image"), json!("image/png")));
        let png = base64_simd::STANDARD.decode_to_vec(c[0]["data"].as_str().unwrap()).unwrap();
        assert_eq!(image::load_from_memory(&png).unwrap().to_rgba8().get_pixel(1, 0).0, [255, 0, 0, 255]);
        assert_eq!(c[1]["text"], json!(ws.join("1.png").display().to_string()));
        assert_eq!(std::fs::read(ws.join("1.png")).unwrap(), png);
        assert_eq!(std::fs::read(kept.join("1.png")).unwrap(), png);
        assert_eq!(c[2], json!({"type": "text", "text": "hi"}));
        assert_eq!(c[3]["text"], json!(ws.join("2.mp4").display().to_string()));
        assert_eq!((std::fs::read(kept.join("2.mp4")).unwrap(), std::fs::read(ws.join("2.mp4")).unwrap()), (b"video".to_vec(), b"video".to_vec()));
        assert_eq!((c[4]["text"].clone(), v["isError"].clone(), c.len()), (json!("2.5"), json!(false), 5));
        // (the same places for a program, which has no sentence to read)
        let at = |k: &str| ws.join(k).display().to_string();
        assert_eq!(v["_meta"]["korat/files"], json!([{"path": at("1.png"), "kind": "image"}, {"path": at("2.mp4"), "kind": "video"}]));
        // no folder asked for: the kept one is said; numbers go on
        let v = tool_result(&[Data::Video(vec![(src, 1)])], &kept, None, None, &Words::builtin());
        assert_eq!(v["content"][0]["text"], json!(kept.join("3.mp4").display().to_string()));
        assert_eq!(tool_result(&[], &kept, None, None, &Words::builtin())["content"][0]["text"], "done (the tool's results are not wired)");
        // (in a tool-description file's words)
        let theirs = Words::with(&[(tool_words::RESULT_NOTHING, "Nothing came back."), (tool_words::RESULT_FILE, "Saved: {path}")]);
        assert_eq!(tool_result(&[], &kept, None, None, &theirs)["content"][0]["text"], "Nothing came back.");
        let v = tool_result(&[Data::Text(vec!["x".into()]), Data::Image(vec![Px::rgba(image::RgbaImage::new(1, 1))])], &kept, None, None, &theirs);
        assert_eq!(v["content"][2]["text"], json!(format!("Saved: {}", kept.join("4.png").display())));
        // (a picture of light: seen in 8 bits, handed over whole)
        let l = crate::light::tests::sunny(16, 8);
        let v = tool_result(&[Data::Image(vec![Px::lit(l)])], &kept, Some(&ws), None, &Words::builtin());
        let path = v["_meta"]["korat/files"][0]["path"].as_str().unwrap();
        assert!(v["content"][0]["mimeType"] == "image/png" && path.ends_with(".exr") && v["content"][1]["text"] == path);
        assert_eq!(crate::light::read(&std::fs::read(path).unwrap()).unwrap().unwrap().img[(8, 2)][0], 5000.0);
        let _ = std::fs::remove_dir_all(&root);
    }

    /// An MCP client is known by the session it is given: what it is called, whether it tells its workspaces; what it
    /// is asked on the stream of a call comes back in a request of its own, to who asked.
    #[test]
    fn mcp_clients_are_known_and_answer_what_they_are_asked() {
        let insts = [inst(1, "Krea")];
        let port = net::free_port().unwrap();
        let tool = ToolOffer { instance: 1, tab: 1, node: 3, gateway: 9, port, name: "make_image".into(), ..Default::default() };
        let hub = Arc::new(Hub::default());
        hub.set(&[], &[tool], &insts, Some(Open { id: 1, ready: None, at: None, down: None }));
        let post = |path: &str, extra: &str, body: Value| {
            let b = body.to_string();
            let mut c = TcpStream::connect(("127.0.0.1", port)).unwrap();
            c.write_all(format!("POST {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n{extra}Content-Length: {}\r\n\r\n{b}", b.len()).as_bytes()).unwrap();
            let mut s = String::new();
            c.read_to_string(&mut s).unwrap();
            s
        };
        let init = |client: &str, roots: bool| json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18", "capabilities": if roots { json!({"roots": {}}) } else { json!({}) }, "clientInfo": {"name": client, "version": "1"}}});
        let session = |reply: &str| reply.lines().find_map(|l| l.strip_prefix("Mcp-Session-Id: ")).map(str::to_owned).expect("a session");
        let claude = session(&post("/mcp", "", init("claude-code", true)));
        let mine = session(&post("/mcp", "", init("Korat", true)));
        let other = session(&post("/mcp", "", init("Some Agent", false)));
        assert_ne!(claude, mine);
        let known = |s: &str| hub.client(Some(s));
        assert_eq!((known(&claude).app, known(&claude).roots), ("claude".to_owned(), true));
        assert_eq!((known(&mine).app, known(&other).app, known(&other).roots), ("korat".to_owned(), "some".to_owned(), false));
        assert_eq!(hub.client(Some("from-before")).roots, false);
        // asked on a stream; answered in a request of its own
        let l = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let mut theirs = TcpStream::connect(l.local_addr().unwrap()).unwrap();
        let (mut ours, _) = l.accept().unwrap();
        let (ask, rx) = hub.ask(&mut ours, "roots/list").unwrap();
        drop(ours);
        let mut got = String::new();
        theirs.read_to_string(&mut got).unwrap();
        let asked: Value = serde_json::from_str(got.strip_prefix("event: message\ndata: ").unwrap().trim()).unwrap();
        assert_eq!((asked["id"].as_str(), asked["method"].as_str()), (Some(ask.as_str()), Some("roots/list")));
        let reply = post("/mcp", &format!("Mcp-Session-Id: {claude}\r\n"), json!({"jsonrpc": "2.0", "id": ask, "result": {"roots": [{"uri": "file:///Users/me/my%20site", "name": "my site"}]}}));
        assert!(reply.starts_with("HTTP/1.1 202"));
        let answer = rx.recv_timeout(Duration::from_secs(1)).unwrap();
        assert_eq!(answer["result"]["roots"][0]["uri"], "file:///Users/me/my%20site");
        assert!(hub.lock().asked.is_empty());
        // a client that is done
        let mut c = TcpStream::connect(("127.0.0.1", port)).unwrap();
        c.write_all(format!("DELETE /mcp HTTP/1.1\r\nHost: 127.0.0.1\r\nMcp-Session-Id: {claude}\r\n\r\n").as_bytes()).unwrap();
        let mut s = String::new();
        c.read_to_string(&mut s).unwrap();
        assert!(s.starts_with("HTTP/1.1 200") && !hub.lock().clients.contains_key(&claude));
        hub.set(&[], &[], &insts, None);
    }

    #[test]
    fn workspaces_and_apps_as_folders() {
        assert_eq!(file_path("file:///Users/me/my%20site").unwrap(), PathBuf::from("/Users/me/my site"));
        assert_eq!(file_path("file://localhost/tmp/%E7%8C%AB").unwrap(), PathBuf::from("/tmp/猫"));
        assert!(file_path("https://example.com/x").is_none() && file_path("file:///bad%2").is_none() && file_path("file://relative").is_none());
        let apps = ["claude-code", "codex-mcp-client", "Visual Studio Code", "cursor-vscode", "Korat", "gemini-cli-mcp-client", "mcp-inspector", "", "!!"].map(app_folder);
        assert_eq!(apps, ["claude", "codex", "vscode", "cursor", "korat", "gemini", "inspector", "agent", "agent"]);
        assert_eq!(home_path("~/x"), std::env::home_dir().unwrap().join("x"));
    }

    /// The instances of a machine have its GPU in turns.
    #[test]
    fn one_instance_of_a_machine_works_at_a_time() {
        let (tx, freed) = mpsc::channel();
        let at = fake_instance(tx);
        let mut insts = [inst(1, "open"), inst(2, "other"), inst(3, "elsewhere")];
        insts[2].conn.host = "elsewhere".into();
        let hub = Arc::new(Hub::default());
        hub.set(&[], &[], &insts, Some(Open { id: 1, ready: Some(at.clone()), at: Some(at), down: None }));
        let first = hub.turn_now(1, Some(insts[0].conn.clone())).expect("nobody has it");
        let (tx, came) = mpsc::channel();
        let other = {
            let hub = hub.clone();
            std::thread::spawn(move || {
                let t = hub.turn(2, false, &|| false);
                let _ = tx.send(());
                t
            })
        };
        std::thread::sleep(Duration::from_millis(100));
        // more of the same goes on beside it, another machine does not care, one that gives up is out of the line
        let second = hub.turn(1, false, &|| false).unwrap();
        drop(hub.turn(3, false, &|| false).unwrap());
        assert!(hub.turn(2, false, &|| true).is_err());
        drop(first);
        assert!(came.recv_timeout(Duration::from_millis(300)).is_err() && freed.try_recv().is_err(), "one of its requests is still under way");
        drop(second);
        came.recv_timeout(LINGER + Duration::from_secs(5)).expect("then it is the other's turn");
        freed.try_recv().expect("which has the models of the first unloaded");
        let held = other.join().unwrap().unwrap();
        assert!(hub.turn_now(1, Some(insts[0].conn.clone())).is_none() && !hub.yields(&held));
        // after its slice the holder stands in line as well
        hub.lock().turns.values_mut().for_each(|t| {
            t.since = Some(Instant::now() - SLICE * 2);
            t.line.push_back((7, 1, false));
        });
        assert!(hub.yields(&held));
        assert_eq!(hub.lock().turns[""].wait(99, 2), None);
        // a run goes before the requests that wait and before new ones of the holder
        let mut h = hub.lock();
        let t = h.turns.get_mut("").unwrap();
        (t.since, t.active, t.rested) = (Some(Instant::now()), 0, Some(Instant::now()));
        assert!(t.wait(99, 2) == Some(Duration::ZERO) && t.wait(7, 1) > Some(Duration::ZERO));
        t.line.push_front((8, 1, true));
        assert_eq!((t.wait(99, 2), t.wait(7, 1), t.wait(8, 1)), (None, None, Some(Duration::ZERO)));
    }
}
