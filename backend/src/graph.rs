//! Graph execution, as ComfyUI does it: a front end sends the generation nodes of a workflow, and each node does what
//! it is given. The nodes of picture and video models (loaders, encoders, latents, the sampler, decoders) are the crate's that knows
//! those models (pictures.rs); here are the runner, and the nodes that are about none. What a node
//! makes is kept, by what went into it (its type, its literal inputs and the keys of the nodes wired into it): a node
//! whose inputs did not change is not run again, in this request or a later one.
//!
//! Text conditionings and latents stay in the engine (values by id, engine.h); a cache entry frees them when it goes.
//! What flows on a wire is a list: a node works on each item, and where two lists meet the shorter one cycles.
//!
//!   POST /studio/prompt {"protocol": 1, "nodes": {id: {"type", "inputs": {name: literal | [node id, output]}}},
//!                        "outputs": [[node id, output], ...], "preview": bool}
//!   events (the job's, as a generation's): node {node, type, cached} (it starts, or what it made is kept), stage,
//!   step {node, step, total, preview}, node_done {node, type, ms}, output {node, output, index, file, width, height},
//!   done; files at /studio/generations/{id}/files/{k}

use crate::engine::Engine;
use crate::images;
use crate::instance;
use crate::jobs::Output;
use crate::llm::Effort;
use crate::models;
use crate::prompt::Prompter;
use crate::state::App;
use anyhow::{anyhow, bail, Context, Result};
use base64::Engine as _;
use image::RgbaImage;
use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

#[derive(Debug, Clone, Default, Deserialize)]
pub struct Node {
    #[serde(rename = "type")]
    pub ty: String,
    /// The model family it goes by, where the front end says (a node of the library's: nodes/engine.rs).
    #[serde(default)]
    pub family: String,
    /// ... and which of the family's models it is, as the model lists say (`kind`).
    #[serde(default)]
    pub kind: String,
    #[serde(default)]
    pub inputs: Map<String, Value>,
}

#[derive(Debug, Clone, Deserialize, Default)]
pub struct Prompt {
    pub nodes: BTreeMap<String, Node>,
    #[serde(default)]
    pub outputs: Vec<(String, usize)>,
    #[serde(default)]
    pub preview: bool,
    /// The node library version the client used to build this graph.
    #[serde(default)]
    pub protocol: u64,
    /// models its loaders have compressed before they are loaded: (kind, name, whether the original goes)
    #[serde(skip)]
    pub compress: Vec<(&'static str, String, bool)>,
}
// ------------------------------------------------------------------ values

/// A value in the engine (a text conditioning or a latent), freed when the last holder lets go.
pub struct EVal {
    pub id: String,
    epoch: u64,
    engine: Arc<Engine>,
}

impl Drop for EVal {
    fn drop(&mut self) {
        let (engine, id, epoch) = (self.engine.clone(), std::mem::take(&mut self.id), self.epoch);
        if let Ok(rt) = tokio::runtime::Handle::try_current() {
            rt.spawn(async move { engine.free_values(vec![id], epoch).await });
        }
    }
}



/// A text encoder or a language model (path None: the first on the machine that fits what uses it).
pub struct FileItem {
    pub path: Option<PathBuf>,
    pub precision: Value,
    /// what a language model's loader has besides: its line of options, its adapters ({"args", "loras"})
    pub llm: Value,
}


#[derive(Clone)]
pub enum Item {
    Clip(Arc<FileItem>),
    /// what the picture models' nodes hand each other: a model, a VAE, a conditioning, a latent
    Held(Arc<crate::pictures::Held>),
    Image(Arc<RgbaImage>),
    Text(Arc<str>),
    /// a video or audio file the front end handed in, as a data URL (ffmpeg reads what it is)
    Media(Arc<str>),
    /// a video made (an MP4)
    Video(Arc<Output>),
    /// a vision model (vision.rs), another file made (a sound, a mask as a grey picture)
    Vision(Arc<crate::vision::VisionModel>),
    File(Arc<Output>),
    /// a speech model (speech.rs), who speaks (voices.rs)
    Speech(Arc<crate::speech::SpeechModel>),
    /// a model that makes music, with its parts (music.rs)
    Music(Arc<crate::music::MusicModel>),
    Voice(Arc<crate::voices::Voice>),
}

impl Item {
    pub(crate) fn kind(&self) -> &'static str {
        match self {
            Item::Clip(_) => "a text encoder",
            Item::Held(h) => h.kind(),
            Item::Image(_) => "an image",
            Item::Text(_) => "a text",
            Item::Media(_) => "an audio / video file",
            Item::Video(_) => "a video",
            Item::Vision(_) => "a vision model",
            Item::File(_) => "a file",
            Item::Speech(_) => "a speech model",
            Item::Music(_) => "a music model",
            Item::Voice(_) => "a voice",
        }
    }
}

type Outputs = Arc<Vec<Vec<Item>>>;

// ------------------------------------------------------------------ cache

struct Entry {
    outputs: Outputs,
    run: u64,
    epoch: u64,
}

/// What nodes made, by their keys, and the tokenizers.
#[derive(Default)]
pub struct State {
    cache: Mutex<(HashMap<u64, Entry>, u64)>,
    prompters: Mutex<HashMap<PathBuf, Arc<Prompter>>>,
    /// GGUF language models found to use their tokenizer
    vocab_ok: Mutex<std::collections::HashSet<PathBuf>>,
    running: Mutex<HashMap<String, Running>>,
}

/// A graph job under way: its cancel flag, the engine command it waits for, how long those before it took, and what its nodes said of what they made.
#[derive(Default)]
struct Running {
    flag: Arc<AtomicBool>,
    op: Option<String>,
    timings: Map<String, Value>,
    said: Map<String, Value>,
}

/// Entries no run used in this many runs go (their engine values with them): `--cache-lru`.
pub static KEEP_RUNS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(4);

impl State {
    /// (a tokenizer's file is read with this held: one that breaks the reading does not take the others along)
    fn read(&self) -> std::sync::MutexGuard<'_, HashMap<PathBuf, Arc<Prompter>>> {
        self.prompters.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// A tokenizer without the Qwen chat specials, read once.
    pub(crate) fn prompter_plain(&self, path: &Path) -> Result<Arc<Prompter>> {
        let mut g = self.read();
        if let Some(p) = g.get(path) {
            return Ok(p.clone());
        }
        let p = Arc::new(Prompter::load_plain(path).with_context(|| format!("tokenizer {} (scripts/install.sh downloads it)", path.display()))?);
        g.insert(path.to_owned(), p.clone());
        Ok(p)
    }

    /// The one a model's own file has, read once.
    pub(crate) fn of_file(&self, te: &Path, read: impl FnOnce() -> Result<tokenizers::Tokenizer>) -> Result<Arc<Prompter>> {
        let mut g = self.read();
        if let Some(p) = g.get(te) {
            return Ok(p.clone());
        }
        let p = Arc::new(Prompter::from_tokenizer(read()?));
        g.insert(te.to_owned(), p.clone());
        Ok(p)
    }

    /// One with the chat specials, read once.
    pub(crate) fn prompter(&self, path: &Path) -> Result<Arc<Prompter>> {
        let mut g = self.read();
        if let Some(p) = g.get(path) {
            return Ok(p.clone());
        }
        let p = Arc::new(Prompter::load(path).with_context(|| format!("tokenizer {}", path.display()))?);
        g.insert(path.to_owned(), p.clone());
        Ok(p)
    }

    fn get(&self, key: u64, epoch: u64, run: u64) -> Option<Outputs> {
        let mut g = self.cache.lock().unwrap();
        match g.0.get_mut(&key) {
            Some(e) if e.epoch == epoch => {
                e.run = run;
                Some(e.outputs.clone())
            }
            Some(_) => {
                g.0.remove(&key);
                None
            }
            None => None,
        }
    }

    fn put(&self, key: u64, outputs: Outputs, epoch: u64, run: u64) {
        self.cache.lock().unwrap().0.insert(key, Entry { outputs, run, epoch });
    }

    /// A job is over, however it ended.
    pub(crate) fn gone(&self, id: &str) {
        self.running.lock().unwrap().remove(id);
    }

    /// Nothing is kept of what ran before.
    #[cfg(test)]
    pub(crate) fn clear(&self) {
        self.cache.lock().unwrap().0.clear();
    }

    fn begin_run(&self) -> u64 {
        let mut g = self.cache.lock().unwrap();
        g.1 += 1;
        g.1
    }

    fn end_run(&self, run: u64) {
        let mut g = self.cache.lock().unwrap();
        let keep = KEEP_RUNS.load(Ordering::Relaxed);
        g.0.retain(|_, e| e.run + keep > run);
    }
}

/// Cancels a running graph job: true when it is one.
pub async fn cancel(app: &Arc<App>, id: &str) -> bool {
    let op = {
        let g = app.graph.running.lock().unwrap();
        let Some(r) = g.get(id) else { return false };
        r.flag.store(true, Ordering::SeqCst);
        r.op.clone()
    };
    if let Some(op) = op {
        let _ = app.engine.cancel(&op).await;
    }
    true
}

// ------------------------------------------------------------------ keys

pub(crate) fn hash(bytes: &[u8]) -> u64 {
    fnv(0xcbf2_9ce4_8422_2325, bytes)
}

fn fnv(h: u64, bytes: &[u8]) -> u64 {
    let mut h = h;
    for b in bytes {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

/// A link: [node id, output].
fn link(v: &Value) -> Option<(String, usize)> {
    let a = v.as_array()?;
    if a.len() != 2 {
        return None;
    }
    let id = match &a[0] {
        Value::String(s) => s.clone(),
        Value::Number(n) => n.to_string(),
        _ => return None,
    };
    Some((id, a[1].as_u64()? as usize))
}

/// A graph with a node that may run on korat-llm (None: it has none), without its pictures and sounds.
pub(crate) fn outline(p: &Prompt) -> Option<Prompt> {
    p.nodes.values().any(|n| n.ty == "text-gen").then(|| {
        let slim = |v: &Value| match v {
            Value::String(s) => s.len() < 4096,
            Value::Array(_) => link(v).is_some(),
            _ => true,
        };
        let nodes = p.nodes.iter().map(|(id, n)| (id.clone(), Node { ty: n.ty.clone(), inputs: n.inputs.iter().filter(|(_, v)| slim(v)).map(|(k, v)| (k.clone(), v.clone())).collect(), ..Node::default() })).collect();
        Prompt { nodes, ..Prompt::default() }
    })
}

/// Whether one of its nodes does run there, which ends the engine's process and with it all that runs on it: such a job runs alone (queue.rs). Reads the
/// models' headers.
pub(crate) fn wants_llm(app: &App, p: &Prompt) -> bool {
    let dirs = app.inst().dirs();
    // (what the loader wired to an input names)
    let named = |n: &Node, input: &str, key: &str| n.inputs.get(input).and_then(link).and_then(|(src, _)| p.nodes.get(&src)?.inputs.get(key).map(num_text)).unwrap_or_default();
    p.nodes.values().any(|n| match n.ty.as_str() {
        "text-gen" => match named(n, "te", "te").as_str() {
            "" => crate::llm::first(&dirs).is_some(),
            name => dirs.resolve("text_encoders", name).is_none(),
        },
        _ => false,
    })
}

/// So many nodes behind one another are a mistake (and the walk through them has a stack to keep to).
const DEEPEST: usize = 1000;

/// The nodes the outputs need, inputs first.
fn order(p: &Prompt) -> Result<Vec<String>> {
    let mut out = Vec::new();
    let mut state: HashMap<String, u8> = HashMap::new(); // 1 visiting, 2 done
    fn visit(p: &Prompt, id: &str, state: &mut HashMap<String, u8>, out: &mut Vec<String>, deep: usize) -> Result<()> {
        if deep > DEEPEST {
            bail!("more than {DEEPEST} nodes behind one another");
        }
        match state.get(id) {
            Some(2) => return Ok(()),
            Some(_) => bail!("the graph has a loop through node {id}"),
            None => {}
        }
        let n = p.nodes.get(id).ok_or_else(|| anyhow!("no node {id}"))?;
        state.insert(id.to_owned(), 1);
        for v in n.inputs.values() {
            if let Some((src, _)) = link(v) {
                visit(p, &src, state, out, deep + 1)?;
            }
        }
        state.insert(id.to_owned(), 2);
        out.push(id.to_owned());
        Ok(())
    }
    for (id, _) in &p.outputs {
        visit(p, id, &mut state, &mut out, 0)?;
    }
    Ok(out)
}

/// A node's key: its type, its literal inputs, the keys of the outputs wired into it, and which of its outputs are
/// used (an output nothing takes is not made).
fn node_key(n: &Node, keys: &HashMap<String, u64>, used: &[usize]) -> u64 {
    let mut h = fnv(0xcbf2_9ce4_8422_2325, n.ty.as_bytes());
    for u in used {
        h = fnv(h, &(*u as u64).to_le_bytes());
    }
    let mut names: Vec<&String> = n.inputs.keys().collect();
    names.sort();
    for k in names {
        h = fnv(h, k.as_bytes());
        let v = &n.inputs[k];
        match link(v) {
            Some((src, slot)) => {
                h = fnv(h, &keys.get(&src).copied().unwrap_or(0).to_le_bytes());
                h = fnv(h, &(slot as u64).to_le_bytes());
            }
            None => h = fnv(h, v.to_string().as_bytes()),
        }
        h = fnv(h, b"\x1f");
    }
    h
}

/// A node's line of options, as far as it is known before anything runs: as it is written there, or the text wired in (several are one line). None: another node makes it.
pub(crate) fn line_of(of: &Map<String, Value>, all: &BTreeMap<String, Node>) -> Option<String> {
    let said = |v: &Value| match v {
        Value::Array(a) => a.iter().map(num_text).collect::<Vec<_>>().join("\n"),
        Value::Null => String::new(),
        v => num_text(v),
    };
    match of.get("args").map(|v| (link(v), v)) {
        None => Some(String::new()),
        Some((None, v)) => Some(said(v)),
        Some((Some((from, _)), _)) => all.get(&from).filter(|x| x.ty == "text").and_then(|x| x.inputs.get("value")).map(said),
    }
}

/// Whether a text generation draws its answer anew at every run: nobody set its seed, and it draws at all (a temperature of 0 takes the likeliest token each time). A line of options that is only
/// known once another node has run may say so or not: then it does.
fn drawn(n: &Node, all: &BTreeMap<String, Node>) -> bool {
    if n.ty != "text-gen" {
        return false;
    }
    let loader = n.inputs.get("te").and_then(link).and_then(|(id, _)| all.get(&id)).filter(|l| l.ty == "load-llm");
    let (Some(own), Some(its)) = (line_of(&n.inputs, all), loader.map_or(Some(String::new()), |l| line_of(&l.inputs, all))) else { return true };
    let said = |l: &str| crate::llm_params::read(l).unwrap_or_default();
    let said = said(&own).over(said(&its)).body;
    let own = |k: &str| n.inputs.get(k).filter(|v| !v.is_null());
    let seed = said.contains_key("seed") || own("seed").is_some();
    let temperature = said.get("temperature").or(own("temperature")).and_then(Value::as_f64);
    !seed && temperature != Some(0.0)
}

// ------------------------------------------------------------------ running

/// What a node sees while it runs.
pub struct Ctx<'a> {
    pub app: &'a Arc<App>,
    pub job: &'a str,
    pub scratch: &'a Path,
    pub preview: bool,
    pub(crate) flag: Arc<AtomicBool>,
    pub(crate) names: Names,
}

/// What a node's values, files and events are called by.
#[derive(Clone)]
pub(crate) struct Names {
    job: Arc<str>,
    node: Arc<str>,
    scratch: Arc<Path>,
    seq: Arc<std::sync::atomic::AtomicU64>,
    /// its events do not say whose they are
    quiet: bool,
}

impl Names {
    fn next(&self) -> u64 {
        self.seq.fetch_add(1, Ordering::SeqCst)
    }

    pub(crate) fn new_id(&self, what: &str) -> String {
        format!("{}.{}.{what}{}", self.job, self.node, self.next())
    }

    pub(crate) fn file(&self, name: &str) -> PathBuf {
        self.scratch.join(format!("{}-{}-{name}", self.node.replace(['/', '\\'], "_"), self.next()))
    }

    /// An event of this node's.
    pub(crate) fn tell(&self, app: &App, mut ev: Value) {
        // (what a node says of what it makes, for who asked for it)
        if ev["event"] == "said" {
            if let (Some(r), Value::Object(o)) = (app.graph.running.lock().unwrap().get_mut(&*self.job), ev) {
                r.said.extend(o.into_iter().filter(|(k, _)| k != "event"));
            }
            return;
        }
        ev["id"] = json!(self.job);
        if !self.node.is_empty() && !self.quiet {
            ev["node"] = json!(self.node);
        }
        app.job_event(&self.job, ev);
    }
}

/// Keeps a job where a cancel finds it, while it lives.
pub(crate) struct Watched<'a>(&'a Arc<App>, &'a str);
impl Drop for Watched<'_> {
    fn drop(&mut self) {
        self.0.graph.running.lock().unwrap().remove(self.1);
    }
}

/// The same for a job whose one engine command has its name.
pub(crate) fn watch<'a>(app: &'a Arc<App>, job: &'a str) -> (Arc<AtomicBool>, Watched<'a>) {
    let flag = Arc::new(AtomicBool::new(false));
    app.graph.running.lock().unwrap().insert(job.to_owned(), Running { flag: flag.clone(), op: Some(job.to_owned()), ..Default::default() });
    (flag, Watched(app, job))
}

impl Ctx<'_> {
    pub(crate) fn event(&self, ev: Value) {
        self.names.tell(self.app, ev);
    }

    pub(crate) fn cancelled(&self) -> Result<()> {
        if self.flag.load(Ordering::SeqCst) {
            bail!("cancelled");
        }
        Ok(())
    }

    pub(crate) fn new_id(&self, what: &str) -> String {
        self.names.new_id(what)
    }

    pub(crate) fn file(&self, name: &str) -> PathBuf {
        self.names.file(name)
    }

    /// Runs an engine command (its id set), stage / step events passed on.
    pub(crate) async fn engine(&self, cmd: Value) -> Result<Value> {
        self.engine_heard(cmd, None).await
    }

    /// Samples [from, ..) of the sound this job makes, told as they come: 16 bits, one channel.
    pub(crate) fn sound(&self, x: &[f32], from: usize, rate: u32) {
        self.sound_of(x, from, rate, 1);
    }
    /// ... of several channels, a value of each in turn; `from` and `samples` count what one of them has.
    pub(crate) fn sound_of(&self, x: &[f32], from: usize, rate: u32, channels: usize) {
        if !x.is_empty() {
            let audio = base64::engine::general_purpose::STANDARD.encode(crate::pcm::s16(x));
            self.event(json!({"event": "sound", "from": from, "samples": x.len() / channels, "sample_rate": rate, "channels": channels, "audio": audio}));
        }
    }

    /// ... and what a command with "stream" writes, while it does: the new samples, whose piece they are, whether that is all of it.
    pub(crate) async fn engine_heard(&self, mut cmd: Value, hear: Option<crate::speech::Hear<'_>>) -> Result<Value> {
        self.cancelled()?;
        let op = self.new_id("op");
        cmd["id"] = json!(op);
        let what = cmd["cmd"].as_str().unwrap_or("").to_owned();
        self.set_op(Some(op.clone()));
        let preview = self.preview;
        let growing = cmd.get("stream").and(cmd["output"].as_str()).map(PathBuf::from);
        let channels = cmd["channels"].as_u64().unwrap_or(1) as usize;
        let mut heard = 0usize;
        let r = self
            .app
            .engine
            .run(cmd, |ev| match ev["event"].as_str() {
                Some("stage") => self.event(json!({"event": "stage", "stage": ev["stage"]})),
                Some("step") => {
                    let mut e = json!({"event": "step", "step": ev["step"], "total": ev["total"], "ms": ev["ms"]});
                    if let (Some(pp), Some(pw), Some(ph)) = (ev["preview"].as_str(), ev["preview_w"].as_u64(), ev["preview_h"].as_u64()) {
                        if preview {
                            if let Some(png) = std::fs::read(pp).ok().and_then(|rgb| images::encode_png_rgb(pw as u32, ph as u32, &rgb).ok()) {
                                e["preview"] = json!(format!("data:image/png;base64,{}", base64::engine::general_purpose::STANDARD.encode(png)));
                            }
                        }
                        let _ = std::fs::remove_file(pp);
                    }
                    self.event(e);
                }
                Some("segment") => self.event(json!({"event": "segment", "segment": ev["segment"], "total": ev["total"]})),
                Some("sound") => {
                    // (the file grows while it is spoken)
                    let upto = ev["samples"].as_u64().unwrap_or(0) as usize * channels;
                    let (piece, end) = (ev["piece"].as_u64().unwrap_or(0) as usize, ev["end"].as_bool().unwrap_or(false));
                    if let (Some(hear), Some(p)) = (hear, growing.as_deref()) {
                        let x = if upto > heard { crate::speech::part(p, heard, upto).unwrap_or_default() } else { Vec::new() };
                        heard += x.len();
                        hear(&x, piece, end);
                    }
                }
                _ => {}
            })
            .await;
        if let Some(run) = self.app.graph.running.lock().unwrap().get_mut(self.job) {
            run.op = None;
            if let Ok(done) = &r {
                add_up(&mut run.timings, &what, &done["timings"]);
            }
        }
        r
    }

    /// Sends the engine something that is waited for later, as [`Ctx::set_op`] has to be told: its number, and it.
    pub(crate) async fn engine_begin(&self, mut cmd: Value) -> Result<(String, crate::engine::Begun)> {
        self.cancelled()?;
        let op = self.new_id("op");
        cmd["id"] = json!(op);
        Ok((op, self.app.engine.begin(cmd).await?))
    }

    /// The engine job under way (what a cancel of the graph job cancels).
    pub(crate) fn set_op(&self, op: Option<String>) {
        if let Some(r) = self.app.graph.running.lock().unwrap().get_mut(self.job) {
            r.op = op;
        }
    }
}

/// A value a command has just made in the engine.
pub(crate) fn value(app: &App, id: String) -> Arc<EVal> {
    Arc::new(EVal { id, epoch: app.engine.epoch(), engine: app.engine.clone() })
}

/// What a command says it took, added to what a job's others did. (A command that is one thing says so itself, or only how long it took.)
fn add_up(all: &mut Map<String, Value>, what: &str, one: &Value) {
    let Some(one) = one.as_object() else { return };
    for (k, v) in one {
        match (all.get(k).and_then(Value::as_f64), v.as_f64()) {
            (Some(a), Some(b)) => all.insert(k.clone(), json!(a + b)),
            _ => all.insert(k.clone(), v.clone()),
        };
    }
    let own = format!("{what}_ms");
    if let (true, Some(t)) = (matches!(what, "vae_decode" | "vae_encode") && !one.contains_key(&own), one.get("total_ms").and_then(Value::as_f64)) {
        let was = all.get(&own).and_then(Value::as_f64).unwrap_or(0.0);
        all.insert(own, json!(was + t));
    }
}

/// Ends when a cancelled job (its flag set) can be let go of: at once while it reads, scales or writes files or loads a language model (what it was doing goes
/// with it: ffmpeg is ended, its folder removed), with its command where the engine has one of it, which is told to stop, however early the cancel came.
pub(crate) async fn let_go(app: &Arc<App>, id: &str, flag: &AtomicBool) {
    let mut told = None;
    loop {
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        if !flag.load(Ordering::SeqCst) {
            continue;
        }
        let op = app.graph.running.lock().unwrap().get(id).and_then(|r| r.op.clone());
        match op.filter(|o| app.engine.has(o)) {
            None => return,
            Some(o) => {
                if told.as_ref() != Some(&o) {
                    let _ = app.engine.cancel(&o).await;
                    told = Some(o);
                }
            }
        }
    }
}

/// Who wants what a graph makes: a front end, for which it becomes files and events; or a generation of the inference API, which takes the one thing itself.
enum For<'a> {
    FrontEnd,
    /// `told`: its events say which node is at work
    Api { told: bool, made: &'a mut Option<Made> },
}

/// What a generation made, how long the engine's commands took together, and what the nodes said of it.
pub struct Made {
    pub item: Item,
    pub timings: Value,
    pub said: Value,
}

/// [`run`], which a cancel ends wherever it is.
async fn watched(app: &Arc<App>, id: &str, p: &Prompt, failed: &mut Option<(String, String, String)>, to: For<'_>) -> Result<usize> {
    let flag = Arc::new(AtomicBool::new(false));
    app.graph.running.lock().unwrap().insert(id.to_owned(), Running { flag: flag.clone(), ..Default::default() });
    let _seen = Watched(app, id);
    tokio::select! {
        r = run(app, id, p, flag.clone(), failed, to) => r,
        _ = let_go(app, id, &flag) => Err(anyhow!("cancelled")),
    }
}

/// Runs a graph job of the queue.
pub async fn run_job(app: &Arc<App>, id: &str, p: Prompt) {
    app.job_event(id, json!({"event": "started", "id": id, "object": "prompt"}));
    let t0 = std::time::Instant::now();
    let mut failed = None;
    let r = watched(app, id, &p, &mut failed, For::FrontEnd).await;
    match r {
        Ok(n) => app.job_event(id, json!({"event": "done", "id": id, "object": "prompt", "outputs": n, "total_ms": t0.elapsed().as_millis() as u64})),
        Err(e) => {
            let msg = format!("{e:#}");
            let cancelled = msg == "cancelled" || msg.ends_with(": cancelled");
            if let Some(j) = app.jobs.lock().unwrap().get_mut(id) {
                j.error = Some(msg.clone());
            }
            let mut ev = json!({"event": if cancelled { "cancelled" } else { "error" }, "id": id, "message": msg});
            // (the node it failed in, and its own message)
            if let Some((node, ty, detail)) = failed {
                ev["node"] = json!(node);
                ev["type"] = json!(ty);
                ev["detail"] = json!(detail);
            }
            app.job_event(id, ev);
        }
    }
}

/// The inputs a node type cannot do without, each a wire: (input, what the messages call it).
fn required(ty: &str) -> &'static [(&'static str, &'static str)] {
    if let Some(r) = crate::vision::required(ty).or_else(|| crate::speech::required(ty)).or_else(|| crate::pictures::required(ty)).or_else(|| crate::music::required(ty)).or_else(|| crate::song::required(ty)) {
        return r;
    }
    match ty {
        "text-gen" => &[("te", "a text encoder")],
        "compress-image" => &[("image", "image")],
        "video-rate" => &[("video", "video")],
        _ => &[],
    }
}

/// Checks a prompt before any of its nodes runs, as ComfyUI validates one: a node the outputs need that lacks a
/// required wire fails the whole prompt at once (not after the nodes before it ran). Err: (node, type, message).
fn validate(p: &Prompt, order: &[String]) -> std::result::Result<(), (String, String, String)> {
    for id in order {
        let n = &p.nodes[id];
        let not_wired = |name: &str| !n.inputs.get(name).is_some_and(|v| link(v).is_some());
        if let Some((_, what)) = required(&n.ty).iter().find(|(name, _)| not_wired(name)) {
            return Err((id.clone(), n.ty.clone(), format!("\"{what}\" is not connected")));
        }
    }
    Ok(())
}

async fn run(app: &Arc<App>, id: &str, p: &Prompt, flag: Arc<AtomicBool>, failed: &mut Option<(String, String, String)>, to: For<'_>) -> Result<usize> {
    let quiet = matches!(to, For::Api { told: false, .. });
    let tell = |ev: Value| if !quiet { app.job_event(id, ev) };
    let order = order(p)?;
    if let Err((nid, ty, msg)) = validate(p, &order) {
        let e = anyhow!("{msg}").context(format!("{} ({nid})", title(&ty)));
        *failed = Some((nid, ty, msg));
        return Err(e);
    }
    let scratch = app.inst().scratch().join(id);
    tokio::fs::create_dir_all(&scratch).await?;
    struct Rm(PathBuf);
    impl Drop for Rm {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let _rm = Rm(scratch.clone());
    let st = &app.graph;
    let run = st.begin_run();
    // the outputs something takes (another node, or the front end)
    let mut used: HashMap<String, Vec<usize>> = HashMap::new();
    for n in p.nodes.values() {
        for v in n.inputs.values() {
            if let Some((src, slot)) = link(v) {
                used.entry(src).or_default().push(slot);
            }
        }
    }
    for (id, slot) in &p.outputs {
        used.entry(id.clone()).or_default().push(*slot);
    }
    for u in used.values_mut() {
        u.sort();
        u.dedup();
    }
    let mut keys: HashMap<String, u64> = HashMap::new();
    let mut made: HashMap<String, Outputs> = HashMap::new();
    let result: Result<usize> = async {
        for nid in &order {
            let n = &p.nodes[nid];
            let uses = used.get(nid).cloned().unwrap_or_default();
            let key = node_key(n, &keys, &uses) ^ if matches!(n.ty.as_str(), "speak" | "voice" | "keep-voice") { crate::voices::stamp(&app.inst().dirs()) } else { 0 };
            // (what is drawn anew is of this run alone)
            let key = if drawn(n, &p.nodes) { fnv(key, &run.to_le_bytes()) } else { key };
            keys.insert(nid.clone(), key);
            let epoch = app.engine.epoch();
            if let Some(o) = st.get(key, epoch, run) {
                tell(json!({"event": "node", "id": id, "node": nid, "type": n.ty, "cached": true}));
                made.insert(nid.clone(), o);
                continue;
            }
            tell(json!({"event": "node", "id": id, "node": nid, "type": n.ty, "cached": false}));
            let ctx = Ctx { app, job: id, scratch: &scratch, preview: p.preview, flag: flag.clone(), names: Names { job: id.into(), node: nid.as_str().into(), scratch: scratch.as_path().into(), seq: Default::default(), quiet } };
            ctx.cancelled()?;
            let ins = Inputs { node: n, made: &made, used: &uses };
            let t0 = std::time::Instant::now();
            let out = match run_node(&ctx, n, &ins).await {
                Ok(o) => o,
                Err(e) => {
                    *failed = Some((nid.clone(), n.ty.clone(), format!("{e:#}")));
                    return Err(e.context(format!("{} ({nid})", title(&n.ty))));
                }
            };
            tell(json!({"event": "node_done", "id": id, "node": nid, "type": n.ty, "ms": t0.elapsed().as_millis() as u64}));
            let out: Outputs = Arc::new(out);
            // (made on another engine process than it started on: not kept)
            if app.engine.epoch() == epoch {
                st.put(key, out.clone(), epoch, run);
            }
            made.insert(nid.clone(), out);
        }
        if let For::Api { made: to, .. } = to {
            let item = p.outputs.first().and_then(|(nid, slot)| made.get(nid)?.get(*slot)?.first().cloned());
            if let (Some((nid, slot)), Some((w, h, mime))) = (p.outputs.first(), item.as_ref().and_then(size_of)) {
                tell(json!({"event": "output", "id": id, "node": nid, "output": slot, "index": 0, "file": 0, "width": w, "height": h, "mime_type": mime, "ext": crate::jobs::ending(mime)}));
            }
            let mut g = st.running.lock().unwrap();
            let (timings, said) = g.get_mut(id).map(|r| (std::mem::take(&mut r.timings), std::mem::take(&mut r.said))).unwrap_or_default();
            *to = item.map(|item| Made { item, timings: Value::Object(timings), said: Value::Object(said) });
            return Ok(1);
        }
        // ---- what the front end asked for ----
        let mut k = 0;
        for (nid, slot) in &p.outputs {
            let items = made.get(nid).and_then(|o| o.get(*slot)).cloned().unwrap_or_default();
            for (i, it) in items.iter().enumerate() {
                let o = match it {
                    Item::Image(img) => {
                        let img = img.clone();
                        let (w, h) = (img.width(), img.height());
                        let png = tokio::task::spawn_blocking(move || images::encode_png(&img, &[])).await??;
                        Arc::new(Output { bytes: png, mime: "image/png", width: w, height: h, seed: 0, params: json!({}), timings: json!({}) })
                    }
                    Item::Video(o) | Item::File(o) => o.clone(),
                    // (text comes back in the event itself)
                    Item::Text(t) => {
                        app.job_event(id, json!({"event": "output", "id": id, "node": nid, "output": slot, "index": i, "text": &**t}));
                        continue;
                    }
                    _ => bail!("output {nid}:{slot} is {}, not a picture, a video, a file or a text", it.kind()),
                };
                let (w, h, mime) = (o.width, o.height, o.mime);
                if let Some(j) = app.jobs.lock().unwrap().get_mut(id) {
                    j.files.push(o);
                }
                app.job_event(id, json!({"event": "output", "id": id, "node": nid, "output": slot, "index": i, "file": k, "width": w, "height": h, "mime_type": mime, "ext": crate::jobs::ending(mime)}));
                k += 1;
            }
        }
        Ok(k)
    }
    .await;
    drop(made);
    st.end_run(run);
    result
}

/// A picture's or a film's size, and what kind of file it is.
fn size_of(it: &Item) -> Option<(u32, u32, &'static str)> {
    match it {
        Item::Image(im) => Some((im.width(), im.height(), "image/png")),
        Item::Video(o) | Item::File(o) => Some((o.width, o.height, o.mime)),
        _ => None,
    }
}

/// A node's inputs: literals and the lists wired in.
pub struct Inputs<'a> {
    pub(crate) node: &'a Node,
    made: &'a HashMap<String, Outputs>,
    pub(crate) used: &'a [usize],
}

impl Inputs<'_> {
    /// Whether output `slot` is used.
    pub(crate) fn uses(&self, slot: usize) -> bool {
        self.used.contains(&slot)
    }

    /// The list wired into `name` (empty: nothing wired).
    pub(crate) fn list(&self, name: &str) -> Vec<Item> {
        let Some(v) = self.node.inputs.get(name) else { return vec![] };
        let Some((src, slot)) = link(v) else { return vec![] };
        self.made.get(&src).and_then(|o| o.get(slot)).cloned().unwrap_or_default()
    }

    pub(crate) fn wired(&self, name: &str) -> bool {
        self.node.inputs.get(name).and_then(link).is_some()
    }

    pub(crate) fn lit(&self, name: &str) -> Option<&Value> {
        self.node.inputs.get(name).filter(|v| link(v).is_none() && !v.is_null())
    }

    pub(crate) fn str_(&self, name: &str) -> String {
        match self.lit(name) {
            Some(Value::String(s)) => s.clone(),
            Some(v) => crate::graph::num_text(v),
            None => String::new(),
        }
    }

    pub(crate) fn f(&self, name: &str) -> Option<f64> {
        match self.lit(name)? {
            Value::Number(n) => n.as_f64(),
            Value::String(s) => s.trim().parse().ok(),
            Value::Bool(b) => Some(*b as u8 as f64),
            _ => None,
        }
    }

    pub(crate) fn b(&self, name: &str, def: bool) -> bool {
        match self.lit(name) {
            Some(Value::Bool(b)) => *b,
            Some(Value::Number(n)) => n.as_f64().unwrap_or(0.0) != 0.0,
            Some(Value::String(s)) => !matches!(s.trim(), "false" | "0" | "off" | "no" | ""),
            _ => def,
        }
    }

    /// A text input: the wired texts, else the literal.
    pub(crate) fn texts(&self, name: &str) -> Vec<String> {
        if self.wired(name) {
            return self.list(name).iter().filter_map(|i| if let Item::Text(t) = i { Some(t.to_string()) } else { None }).collect();
        }
        vec![self.str_(name)]
    }

    pub(crate) fn one<T>(&self, name: &str, what: &str, pick: impl Fn(&Item) -> Option<T>) -> Result<T> {
        let l = self.list(name);
        let first = l.first().ok_or_else(|| anyhow!("\"{what}\" is not connected"))?;
        pick(first).ok_or_else(|| anyhow!("\"{what}\" is connected to {}", first.kind()))
    }
}

/// One mask for each picture of the ones of its objects (`masks`), which `told` counts, a text a picture: a picture nothing was found in has an
/// empty one. Cheap: the model that found them does not run again for it.
fn join_masks(ins: &Inputs<'_>) -> Result<Vec<Vec<Item>>> {
    let masks: Vec<Arc<Output>> = ins.list("masks").into_iter().filter_map(|m| if let Item::File(f) = m { Some(f) } else { None }).collect();
    let mut rest = &masks[..];
    let mut out = Vec::new();
    for t in ins.texts("told") {
        let found = serde_json::from_str::<Value>(&t).ok().and_then(|v| Some(v["objects"].as_array()?.len())).unwrap_or(1).max(1);
        let (Some((first, more)), true) = (rest.get(..found).and_then(<[_]>::split_first), rest.len() >= found) else { bail!("fewer masks than objects") };
        rest = &rest[found..];
        if more.is_empty() {
            out.push(Item::File(first.clone()));
            continue;
        }
        let mut all = image::load_from_memory(&first.bytes)?.to_luma8();
        for m in more {
            let m = image::load_from_memory(&m.bytes)?.to_luma8();
            if m.dimensions() == all.dimensions() {
                all.iter_mut().zip(m.iter()).for_each(|(a, b)| *a = (*a).max(*b));
            }
        }
        let (w, h) = all.dimensions();
        let f = Output { bytes: images::encode_png_grey(w, h, &all)?, mime: "image/png", width: w, height: h, seed: 0, params: Value::Null, timings: Value::Null };
        out.push(Item::File(Arc::new(f)));
    }
    if !rest.is_empty() {
        bail!("more masks than objects");
    }
    Ok(vec![out])
}

/// The pictures wired into `name`.
pub(crate) fn image_list(ins: &Inputs<'_>, name: &str) -> Result<Vec<Arc<RgbaImage>>> {
    ins.list(name).into_iter().map(|it| if let Item::Image(im) = it { Ok(im) } else { bail!("\"{name}\" is connected to {}", it.kind()) }).collect()
}

pub(crate) fn num_text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Number(n) => n.to_string(),
        Value::Bool(b) => b.to_string(),
        _ => String::new(),
    }
}

/// The node types, as the front end names them.
fn title(ty: &str) -> &str {
    if let Some(t) = crate::vision::title(ty).or_else(|| crate::speech::title(ty)).or_else(|| crate::pictures::title(ty)).or_else(|| crate::music::title(ty)).or_else(|| crate::song::title(ty)) {
        return t;
    }
    match ty {
        "image" => "Image",
        "text" => "Text",
        "load-te" => "Load Text Encoder",
        "load-llm" => "Load LLM",
        "video-rate" => "Frame Rate",
        "media" => "Media File",
        "compress-image" => "Compress Image",
        "text-gen" => "Text Generation",
        t => t,
    }
}

/// Items `i` of lists that cycle.
pub(crate) fn at<T: Clone>(l: &[T], i: usize) -> Option<T> {
    if l.is_empty() { None } else { Some(l[i % l.len()].clone()) }
}

async fn run_node(ctx: &Ctx<'_>, n: &Node, ins: &Inputs<'_>) -> Result<Vec<Vec<Item>>> {
    if let Some(h) = crate::plugins::is_here(&n.ty) {
        return crate::plugins::run(ctx, n, ins, h).await;
    }
    if crate::pictures::title(&n.ty).is_some() {
        return crate::pictures::run(ctx, &n.ty, ins).await;
    }
    match n.ty.as_str() {
        // ---- what the front end hands in
        // (several lists of pictures as one, in the order of their names)
        "join-images" => {
            Ok(vec![(1..=10).flat_map(|k| ins.list(&format!("image_{k}"))).collect()])
        }
        "join-masks" => join_masks(ins),
        // (a video's frames are what they are: how fast they play is set behind the VAE, which does not run again for it)
        "video-rate" => {
            let (fps, pitch) = (ins.f("fps").filter(|f| *f > 0.0), ins.b("keep_pitch", true));
            let mut out = Vec::new();
            for v in ins.list("video") {
                // (0: as it was made)
                out.push(match (v, fps) {
                    (Item::Video(v), Some(fps)) if v.params["fps"].as_f64() != Some(fps) => Item::Video(Arc::new(crate::jobs::played_at(&v, fps, pitch, (ctx.file("from.mp4"), ctx.file("to.mp4"))).await?)),
                    (v, _) => v,
                });
            }
            Ok(vec![out])
        }
        "image" => {
            let mut out = Vec::new();
            let data: Vec<Value> = match ins.lit("data") {
                Some(Value::Array(a)) => a.clone(),
                Some(v) => vec![v.clone()],
                None => vec![],
            };
            // (all of them stay in memory: 4 GB)
            let mut room = 1u64 << 30;
            for d in data {
                let s = d.as_str().ok_or_else(|| anyhow!("image data must be base64 strings"))?.to_owned();
                let (img, left) = tokio::task::spawn_blocking(move || -> Result<_> {
                    let img = images::decode_in(&crate::jobs::decode_b64(&s).context("image is not valid base64")?, &mut room)?;
                    Ok((img, room))
                })
                .await??;
                room = left;
                out.push(Item::Image(Arc::new(img)));
            }
            Ok(vec![out])
        }
        "media" => {
            // (one file, or a list of them)
            let data: Vec<String> = match ins.lit("data") {
                Some(Value::Array(a)) => a.iter().map(num_text).collect(),
                _ => vec![ins.str_("data")],
            };
            if data.is_empty() || data.iter().any(String::is_empty) {
                bail!("no file");
            }
            Ok(vec![data.into_iter().map(|d| Item::Media(d.into())).collect()])
        }
        "text" => {
            let l = match ins.lit("value") {
                Some(Value::Array(a)) => a.iter().map(|v| Item::Text(num_text(v).into())).collect(),
                Some(v) => vec![Item::Text(num_text(v).into())],
                None => vec![],
            };
            Ok(vec![l])
        }
        // ---- loaders
        "load-te" => {
            let (name, dirs) = (ins.str_("te"), ctx.app.inst().dirs());
            // (a text encoder loader also takes a language model folder: text generation runs it on korat-llm)
            let found = || dirs.resolve("text_encoders", &name).or_else(|| dirs.resolve_llm(&name)).ok_or_else(|| anyhow!("{name} is not in the model folders"));
            let path = if name.is_empty() { None } else { Some(found()?) };
            Ok(vec![vec![Item::Clip(Arc::new(FileItem { path, precision: ins.lit("precision").cloned().unwrap_or(Value::Null), llm: Value::Null }))]])
        }
        // (what it is decides which engine runs it: Qwen3-VL the image engine, the others korat-llm)
        "load-llm" => {
            let (name, dirs) = (ins.str_("model"), ctx.app.inst().dirs());
            let path = if name.is_empty() { None } else { Some(dirs.resolve_llm(&name).or_else(|| dirs.resolve("text_encoders", &name)).ok_or_else(|| anyhow!("{name} is not in the model folders"))?) };
            let line = ins.texts("args").join("\n");
            crate::llm_params::read(&line).map_err(|e| anyhow!(e))?;
            Ok(vec![vec![Item::Clip(Arc::new(FileItem { path, precision: Value::Null, llm: json!({"args": line, "loras": ins.lit("loras")}) }))]])
        }
        "compress-image" => {
            let crf = ins.f("crf").unwrap_or(18.0).clamp(0.0, 51.0) as u32;
            let mut out = Vec::new();
            for im in image_list(ins, "image")? {
                ctx.cancelled()?;
                // (H.264 has whole pairs of pixels: an odd edge stays as it was, and the picture as large as its mask)
                let (mut whole, made) = (images::opaque(&im), crate::raw::compressed(&im, crf, ctx.scratch).await?);
                image::imageops::replace(&mut whole, &made, 0, 0);
                out.push(Item::Image(Arc::new(whole)));
            }
            Ok(vec![out])
        }
        "text-gen" => text_gen(ctx, ins).await,
        t => match (crate::vision::run_node(ctx, t, ins).await?, t) {
            (Some(o), _) => Ok(o),
            (None, "write-score" | "hear-score" | "edit-score") => crate::song::run_node(ctx, t, ins).await?.ok_or_else(|| anyhow!("no \"{t}\" node")),
            (None, "load-music" | "make-sound") => crate::music::run_node(ctx, t, ins).await?.ok_or_else(|| anyhow!("no \"{t}\" node")),
            (None, t) => crate::speech::run_node(ctx, t, ins).await?.ok_or_else(|| anyhow!("this backend has no \"{t}\" node")),
        },
    }
}

// ------------------------------------------------------------------ text generation

/// The prompt-enhancer precision of a text encoder loader's: its "te" (or "pe") stage drives the language model, its
/// "vision" stage the vision tower; what it does not say stays at the prompt enhancer's default.
pub(crate) fn pe_precision(over: &Value) -> crate::pe::PePrecision {
    let mut p = crate::pe::PePrecision::default();
    let Some(nested) = nested_precision(&[over]) else { return p };
    let stage = |v: Option<&Value>, base: &korat_pictures::precision::StagePrec| -> korat_pictures::precision::StagePrec {
        let mut s = base.clone();
        if let Some(o) = v.and_then(Value::as_object) {
            if let Some(w) = o.get("w").and_then(Value::as_str) {
                s.w = w.to_owned();
            }
            if let Some(a) = o.get("a").and_then(Value::as_str) {
                s.a = a.to_owned();
            }
            if let Some(r) = o.get("rounding").and_then(Value::as_str) {
                s.rounding = r.to_owned();
            }
        }
        s
    };
    p.pe = stage(nested.get("te").or(nested.get("pe")), &p.pe);
    p.vision = stage(nested.get("vision"), &p.vision);
    p
}

/// The tokenizer of a language model the engine generates text with (a GGUF one checked to use it: once per file).
pub(crate) fn pe_prompter(app: &App, pm: &instance::PeModel) -> Result<Arc<Prompter>> {
    let inst = app.inst();
    let prompter = app.graph.prompter(&if pm.qwen35 { inst.tokenizer_qwen35() } else { inst.tokenizer_qwen3vl() })?;
    if pm.gguf && !app.graph.vocab_ok.lock().unwrap().contains(&pm.path) {
        let path = &pm.path;
        let tokens = models::gguf_tokens(path).ok_or_else(|| anyhow!("{}: no tokenizer.ggml.tokens in the GGUF header", path.display()))?;
        prompter.check_vocab(&tokens).with_context(|| format!("{} does not use the {} tokenizer", path.display(), if pm.qwen35 { "Qwen3.5" } else { "Qwen3-VL" }))?;
        app.graph.vocab_ok.lock().unwrap().insert(path.clone());
    }
    Ok(prompter)
}

/// Text generation (ComfyUI's TextGenerate): a language model answers each prompt; its thinking and its reply are
/// the two outputs. While it generates, the text streams as "text" events {output, index, delta}; the node ends (and
/// what it feeds runs) when every item is done. The model, from a text encoder loader (none named: the first language
/// model folder, else the first file with an lm_head):
/// - one described by a language plugin, a folder, a GGUF file or one of safetensors: every item at once (continuous batching);
/// - Qwen3-VL, in any of these forms: on the image engine's language model, one item after another.
/// It looks at the pictures given: item i of each of image_1..4 with prompt i, all of `images` with every prompt; a
/// model folder's that takes them also at a `video`.
async fn text_gen(ctx: &Ctx<'_>, ins: &Inputs<'_>) -> Result<Vec<Vec<Item>>> {
    if let Some(why) = crate::language::missing() {
        bail!(why);
    }
    let te = ins.one("te", "text encoder", |i| if let Item::Clip(c) = i { Some(c.clone()) } else { None })?;
    let inst = ctx.app.inst();
    let path = match &te.path {
        Some(p) => crate::llm::whole(p.clone()),
        None => {
            let dirs = inst.dirs();
            crate::llm::first(&dirs)
                .or_else(|| dirs.first("text_encoders", |p| models::te_caps(p).lm_head).map(|f| f.1))
                .ok_or_else(|| anyhow!("no language model in the model folders (a Hugging Face folder of a Qwen model, or a Qwen3.5 / Qwen3-VL file with its lm_head)"))?
        }
    };
    // (what it says itself, and its loader)
    let line = |t: &str| crate::llm_params::read(t).map_err(|e| anyhow!(e));
    let said = crate::llm_params::answer(&ins.texts("args").join("\n")).map_err(|e| anyhow!(e))?.over(line(te.llm["args"].as_str().unwrap_or_default())?);
    if path.is_dir() || crate::llm::model_type(&path).is_some() {
        return text_gen_llm(ctx, ins, said, &path, &te).await;
    }
    if let Some(k) = ["schema", "regex", "choices"].into_iter().find(|k| ins.texts(k).iter().any(|t| !t.trim().is_empty())) {
        bail!("{k}: only a model korat-llm runs holds its answers to a form, not {}", path.display());
    }
    let precision = said.on_image_engine(&path, &te.precision).map_err(|e| anyhow!(e))?;
    let pm = instance::pe_model_at(&path)?;
    let prompter = pe_prompter(ctx.app, &pm)?;
    let prompts = ins.texts("prompt");
    let systems = ins.texts("system");
    let (pictures, all) = pictures_of(ins)?;
    if !ins.list("video").is_empty() {
        bail!("{}: it takes no videos (the models korat-llm runs do)", path.display());
    }
    if !(pictures.is_empty() && all.is_empty()) && !pm.vision {
        bail!("{} cannot see pictures (a GGUF language model needs its mmproj GGUF in the same folder)", path.display());
    }
    let n = pictures.iter().map(Vec::len).chain([prompts.len(), systems.len(), 1]).max().unwrap_or(1);
    let f = |k: &str| said.body.get(k).and_then(Value::as_f64).or_else(|| ins.f(k));
    let seed = f("seed").map(|s| s.max(0.0) as u64).unwrap_or_else(|| rand::random::<u32>() as u64);
    let thinking = said.effort.or_else(|| effort_of(ins)) != Some(Effort::Off);
    // (Qwen's model cards)
    let (temperature, top_p) = if pm.qwen35 && thinking { (1.0, 0.95) } else { (0.7, 0.8) };
    let mut req = crate::pe::PeRequest {
        thinking: Some(thinking),
        precision: pe_precision(&precision),
        max_tokens: f("max_tokens").map_or(ANSWER, |v| v.clamp(1.0, 131072.0) as u32),
        temperature: f("temperature").unwrap_or(temperature) as f32,
        top_p: f("top_p").unwrap_or(top_p) as f32,
        top_k: f("top_k").unwrap_or(20.0) as i32,
        min_p: f("min_p").unwrap_or(0.0) as f32,
        presence_penalty: f("presence_penalty").unwrap_or(0.0) as f32,
        repetition_penalty: f("repetition_penalty").unwrap_or(1.0) as f32,
        ..Default::default()
    };
    let opened = !crate::pe::assistant_prefix(&pm, Some(thinking)).is_empty() && thinking;
    let (mut thoughts, mut replies) = (Vec::new(), Vec::new());
    ctx.event(json!({"event": "stage", "stage": "pe_generate"}));
    for i in 0..n {
        req.prompt = at(&prompts, i).unwrap_or_default();
        req.system_prompt = at(&systems, i).unwrap_or_default();
        let imgs: Vec<RgbaImage> = pictures.iter().filter_map(|l| at(l, i)).chain(all.iter().cloned()).map(|a| (*a).clone()).collect();
        if req.prompt.trim().is_empty() && imgs.is_empty() {
            bail!("the prompt is empty");
        }
        req.seed = Some(seed.wrapping_add(i as u64));
        ctx.cancelled()?;
        let job = ctx.new_id("llm");
        ctx.set_op(Some(job.clone()));
        let mut split = crate::pe::ThinkSplit::new(opened);
        let r = crate::pe::run_builtin(&ctx.app.engine, &prompter, &pm, &job, ctx.scratch.to_owned(), &req, &imgs, |t| {
            for (k, d) in split.push(t) {
                ctx.event(json!({"event": "text", "output": k, "index": i, "delta": d}));
            }
        })
        .await;
        ctx.set_op(None);
        ctx.cancelled()?;
        r?;
        let (think, reply) = split.finish();
        thoughts.push(Item::Text(think.into()));
        replies.push(Item::Text(reply.into()));
    }
    Ok(vec![thoughts, replies])
}

/// The most tokens of an answer where nothing is said.
const ANSWER: u32 = 4096;

/// How much a text generation thinks: its `effort`, else `thinking` (on or off). None: neither is said, the model's own way.
fn effort_of(ins: &Inputs<'_>) -> Option<Effort> {
    ins.lit("effort").and_then(Effort::read).or_else(|| ins.lit("thinking").map(|_| if ins.b("thinking", true) { Effort::DEFAULT } else { Effort::Off }))
}

/// The pictures of a text generation: the lists of image_1..4 that are there, and `images`.
#[allow(clippy::type_complexity)]
fn pictures_of(ins: &Inputs<'_>) -> Result<(Vec<Vec<Arc<RgbaImage>>>, Vec<Arc<RgbaImage>>)> {
    let list = |k: &str| ins.list(k).into_iter().map(|it| if let Item::Image(im) = it { Ok(im) } else { bail!("{k} is connected to {}", it.kind()) }).collect::<Result<Vec<_>>>();
    let each = (1..=4).map(|k| list(&format!("image_{k}"))).collect::<Result<Vec<_>>>()?;
    Ok((each.into_iter().filter(|l| !l.is_empty()).collect(), list("images")?))
}

/// What a text generation asks of its model, as a chat's request says it: the node's inputs (`schema`, a JSON schema, `regex`, `choices`, one a line, are what the answers are held to), what its
/// line of options says over them, and how strong its model's adapters are.
fn asked_of(ins: &Inputs<'_>, said: &crate::llm_params::Said, adapters: &[(String, f64)]) -> Result<crate::openai::ChatOpts> {
    let line = |k: &str| ins.texts(k).into_iter().next().filter(|t| !t.trim().is_empty());
    let mut b = Map::new();
    for k in ["max_tokens", "temperature", "top_p", "top_k", "seed"] {
        // (whole ones as whole ones: a front end's numbers have a point)
        if let Some(v) = ins.f(k) {
            b.insert(k.into(), if matches!(k, "temperature" | "top_p") { json!(v) } else { json!(v.max(0.0) as u64) });
        }
    }
    if let Some(s) = line("schema") {
        b.insert("json_schema".into(), json!(s));
    }
    if let Some(r) = line("regex") {
        b.insert("guided_regex".into(), json!(r));
    }
    if let Some(c) = line("choices") {
        b.insert("guided_choice".into(), c.lines().map(str::trim).filter(|l| !l.is_empty()).collect());
    }
    if let Some(n) = ins.f("thinking_budget").filter(|n| *n > 0.0) {
        b.insert("thinking_token_budget".into(), json!(n as u32));
    }
    if !adapters.is_empty() {
        b.insert("lora".into(), adapters.iter().map(|(n, x)| json!({"name": n, "strength": x})).collect());
    }
    let o = said.opts(b).map_err(|e| anyhow!(e))?;
    Ok(crate::openai::ChatOpts { effort: said.effort.or_else(|| effort_of(ins)).or(o.effort), ..o })
}

/// Text generation on korat-llm (see [`text_gen`]).
async fn text_gen_llm(ctx: &Ctx<'_>, ins: &Inputs<'_>, said: crate::llm_params::Said, path: &Path, loader: &FileItem) -> Result<Vec<Vec<Item>>> {
    use crate::openai::ChatMsg;
    use crate::sight::{self, Bit, Film};
    let prompts = ins.texts("prompt");
    let systems = ins.texts("system");
    // what it is shown: bits, and which of them go with each item
    let (each, all) = pictures_of(ins)?;
    let mut bits: Vec<Bit> = Vec::new();
    let each: Vec<Vec<usize>> = each.into_iter().map(|l| l.into_iter().map(|p| { bits.push(Bit::Picture(p)); bits.len() - 1 }).collect()).collect();
    let first = bits.len();
    bits.extend(all.into_iter().map(Bit::Picture));
    for it in ins.list("video") {
        bits.push(Bit::Video(Film::File(match &it {
            Item::Media(s) => Arc::new(crate::jobs::decode_b64(s).map_err(|_| anyhow!("the video is not valid base64"))?),
            Item::Video(o) | Item::File(o) => Arc::new(o.bytes.clone()),
            _ => bail!("\"video\" is connected to {}", it.kind()),
        })));
    }
    let shown: Vec<usize> = (first..bits.len()).collect();
    let n = each.iter().map(Vec::len).chain([prompts.len(), systems.len(), 1]).max().unwrap_or(1);
    let items: Vec<(String, String)> = (0..n).map(|i| (at(&systems, i).unwrap_or_default(), at(&prompts, i).unwrap_or_default())).collect();
    if bits.is_empty() && items.iter().any(|(_, p)| p.trim().is_empty()) {
        bail!("the prompt is empty");
    }
    // (the node's precision and speed-ups: korat-llm's options, a change starts it again; its vision encoder's was set on
    // the loader, as a file's is)
    // (a loader's activations are for weights of 8 bits and fewer: 16-bit ones run in their own type)
    // (NF4 and other codes of four bits: the language model's kernels take either, a vision encoder's weights are 16 bits where they run)
    let own_type = |k: &str| {
        let vision = k.starts_with("vision.");
        k.ends_with(".a") && loader.precision[k] == "int8" && match crate::llm::stored(path, vision).as_deref() {
            Some(w) if crate::llm::FOURS.contains(&w) => vision,
            w => matches!(w, Some("bf16" | "fp16") | None),
        }
    };
    let vision = loader.precision.as_object().into_iter().flatten().filter(|(k, _)| k.starts_with("vision.") && !own_type(k));
    let mut precision = ins.lit("precision").cloned();
    for (k, v) in vision {
        precision.get_or_insert_with(|| json!({}))[k.as_str()] = v.clone();
    }
    // (Load Text Encoder's types are those of the layers)
    for (k, to) in [("te.w", "dense.w"), ("te.a", "dense.a")] {
        if let Some(v) = loader.precision.get(k).filter(|_| path.extension().is_some_and(|x| x.eq_ignore_ascii_case("safetensors")) && !own_type(k)) {
            let p = precision.get_or_insert_with(|| json!({}));
            if p.get(to).is_none() {
                p[to] = v.clone();
            }
        }
    }
    let mut own = ins.lit("llm").cloned();
    if loader.llm["loras"].as_array().is_some_and(|l| !l.is_empty()) {
        own.get_or_insert_with(|| json!({}))["loras"] = loader.llm["loras"].clone();
    }
    let (precision, own) = said.settings(path, precision, own).map_err(|e| anyhow!(e))?;
    let (opts, adapters) = crate::llm::with_adapters(&ctx.app.inst().dirs(), own.as_ref(), true)?;
    let mut args = crate::llm::options(path, precision.as_ref(), opts.as_ref())?;
    args.extend(said.engine.iter().cloned());
    let o = asked_of(ins, &said, &adapters)?;
    let seed = o.seed.unwrap_or_else(|| rand::random::<u32>() as u64);
    let max_tokens = o.max_tokens.map_or(ANSWER, |v| v.clamp(1, 131072));
    let stops = o.stop.clone();
    // the prompts in the model's chat format, before anything has to stop for it (the tokenizer is a few MB of JSON the
    // first time)
    let folder = path.to_owned();
    let words = tokio::task::spawn_blocking(move || crate::llm::Words::cached(&folder)).await??;
    let takes = words.sight.as_ref().map(|s| s.takes).unwrap_or_default();
    bits.iter().filter_map(Bit::what).try_for_each(|w| takes.check(w)).with_context(|| path.display().to_string())?;
    // (one file for each, however many items look at it)
    let files = if bits.is_empty() { None } else { Some(sight::Files::new(ctx.scratch)?) };
    let laid = match (&words.sight, &files) {
        (Some(s), Some(f)) => s.lay(f.dir(), bits.clone(), &Default::default()).await?,
        _ => Vec::new(),
    };
    ctx.cancelled()?;
    let (w, longest) = (words.clone(), items.iter().map(|(s, p)| s.len() + p.len()).max().unwrap_or(0) as u32);
    let chats = tokio::task::spawn_blocking(move || -> Result<_> {
        let mut chats = Vec::new();
        for (i, (system, prompt)) in items.into_iter().enumerate() {
            let mut msgs = Vec::new();
            if !system.trim().is_empty() {
                msgs.push(ChatMsg { role: "system".into(), text: system, ..Default::default() });
            }
            let mine: Vec<usize> = each.iter().filter_map(|l| at(l, i)).chain(shown.iter().copied()).collect();
            let mut parts: Vec<Bit> = mine.iter().map(|k| bits[*k].clone()).collect();
            if !parts.is_empty() && !prompt.trim().is_empty() {
                parts.push(Bit::Text(prompt.clone()));
            }
            msgs.push(ChatMsg { role: "user".into(), text: prompt, parts, ..Default::default() });
            let media: Vec<sight::Laid> = mine.iter().map(|k| laid[*k].clone()).collect();
            let (ids, cache_at, opened) = w.prompt(&msgs, &o, &media)?;
            let names: Vec<String> = adapters.iter().map(|a| a.0.clone()).collect();
            let more = o.asked.fields(&w, &[], opened, &names).map_err(|e| anyhow!(e))?;
            let sampling = crate::llm::Sampling { seed: Some(seed.wrapping_add(i as u64)), ..o.sampling(&w.defaults(opened), more, max_tokens, false) };
            chats.push((ids, cache_at, opened, media, sampling));
        }
        Ok(chats)
    })
    .await??;
    // (a context for the longest: its bytes bound its tokens, plus the chat format's)
    let need = max_tokens.saturating_add(longest).saturating_add(256);
    let need = chats.iter().filter(|c| !c.3.is_empty()).map(|c| (c.0.len() + sight::more(&c.3)) as u32 + max_tokens).max().unwrap_or(0).max(need).max(said.ctx.unwrap_or(0));
    if let Some(most) = crate::llm::longest(path).filter(|m| chats.iter().any(|c| !c.3.is_empty() && c.0.len() + sight::more(&c.3) >= *m as usize)) {
        bail!("the prompt with its pictures is longer than the {most} tokens this model takes");
    }
    ctx.cancelled()?;
    let lease = ctx.app.engine.llm(path, &args, need, || ctx.event(json!({"event": "stage", "stage": "load_llm"}))).await?;
    let e = lease.engine.clone();
    ctx.event(json!({"event": "stage", "stage": "pe_generate"}));
    // every item started, their events into one channel
    struct Gen {
        id: String,
        split: crate::pe::ThinkSplit,
        told: crate::told::Told,
        // (in its reply, not in its thinking)
        stop: crate::openai::Stopper,
        done: bool,
    }
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<(usize, Option<Value>)>();
    let mut gens = Vec::new();
    for (i, (ids, cache_at, opened, media, sampling)) in chats.into_iter().enumerate() {
        let id = ctx.new_id("llm");
        let mut events = e.generate(&id, &ids, &sampling, &cache_at, &media).await;
        let tx = tx.clone();
        tokio::spawn(async move {
            while let Some(v) = events.recv().await {
                let _ = tx.send((i, Some(v)));
            }
            let _ = tx.send((i, None));
        });
        gens.push(Gen { id, split: words.split(opened), told: Default::default(), stop: crate::openai::Stopper::new(stops.clone(), false), done: false });
    }
    drop(tx);
    // (any way out before the end cancels what still runs)
    struct CancelRest<'a>(&'a crate::llm::LlmEngine, Vec<String>);
    impl Drop for CancelRest<'_> {
        fn drop(&mut self) {
            for id in &self.1 {
                self.0.cancel(id);
            }
        }
    }
    let mut rest = CancelRest(&e, gens.iter().map(|g| g.id.clone()).collect());
    while gens.iter().any(|g| !g.done) {
        ctx.cancelled()?;
        let Ok(got) = tokio::time::timeout(std::time::Duration::from_millis(200), rx.recv()).await else { continue };
        let Some((i, v)) = got else { break };
        let g = &mut gens[i];
        let Some(v) = v else {
            if !g.done {
                bail!("korat-llm went away (its log has why)");
            }
            continue;
        };
        if let Some(t) = v.get("tokens").and_then(|t| t.as_array()) {
            if let Some(delta) = g.told.more(t.iter().filter_map(|x| x.as_u64()).map(|x| x as u32), |t| e.decode(t)) {
                for (k, d) in g.split.push(&delta) {
                    // (a call nobody offered: as it is written)
                    let k = k.min(crate::pe::REPLY);
                    let d = if k == crate::pe::REPLY { g.stop.push(&d) } else { d };
                    if !d.is_empty() {
                        ctx.event(json!({"event": "text", "output": k, "index": i, "delta": d}));
                    }
                }
            }
        }
        // (a stop string: the engine is told, and what it still says is not read)
        if g.stop.hit.is_some() && !g.done {
            e.cancel(&g.id);
            g.done = true;
            rest.1.retain(|id| *id != g.id);
        }
        if let Some(err) = v.get("error").filter(|_| !g.done) {
            bail!("korat-llm: {}", err.as_str().map(str::to_owned).unwrap_or_else(|| err.to_string()));
        }
        if v.get("done").is_some() {
            g.done = true;
            rest.1.retain(|id| *id != g.id);
        }
    }
    let (mut thoughts, mut replies) = (Vec::new(), Vec::new());
    for g in gens {
        let (think, mut reply) = g.split.finish();
        if let Some(at) = stops.iter().filter(|s| !s.is_empty()).filter_map(|s| reply.find(s.as_str())).min() {
            reply.truncate(at);
        }
        thoughts.push(Item::Text(think.into()));
        replies.push(Item::Text(reply.into()));
    }
    Ok(vec![thoughts, replies])
}

/// A front end's flat precision ({"dit.w": "int8", "attn": "int8"}) nested ({"dit": {"w": "int8"}, ...}), these
/// loaders' merged.
pub(crate) fn nested_precision(over: &[&Value]) -> Option<Value> {
    let mut out = Map::new();
    for v in over {
        let Some(o) = v.as_object() else { continue };
        for (k, val) in o {
            match k.split_once('.') {
                Some((stage, part)) => {
                    let e = out.entry(stage.to_owned()).or_insert_with(|| json!({}));
                    e[part] = val.clone();
                }
                None => {
                    out.insert(k.clone(), val.clone());
                }
            }
        }
    }
    (!out.is_empty()).then_some(Value::Object(out))
}

/// Runs a request as a graph and hands out the one thing it makes. `told`: its events say which node is at work.
pub async fn run_for(app: &Arc<App>, id: &str, p: Prompt, told: bool) -> Result<Made> {
    let mut made = None;
    let r = watched(app, id, &p, &mut None, For::Api { told, made: &mut made }).await;
    r.map_err(|e| if e.to_string() == "cancelled" || format!("{e:#}").ends_with(": cancelled") { anyhow!("cancelled") } else { e })?;
    made.ok_or_else(|| anyhow!("the job made nothing"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn prompt(v: Value) -> Prompt {
        serde_json::from_value(v).unwrap()
    }

    #[test]
    fn an_answer_is_drawn_anew_unless_its_seed_is_set() {
        let of = |inputs: Value| {
            let p: Prompt = serde_json::from_value(json!({"nodes": {"w": {"type": "text", "inputs": {"value": "--top-k 5 --seed 3"}}, "l": {"type": "text", "inputs": {"value": ["--top-k 5", "--seed 3"]}}, "e": {"type": "text", "inputs": {}}, "s": {"type": "load-llm", "inputs": {"args": "--ctx 9000 --seed 3"}}, "z": {"type": "load-llm", "inputs": {"args": "--temp 0"}}, "x": {"type": "text-gen", "inputs": {}}, "g": {"type": "text-gen", "inputs": inputs}}, "outputs": [["g", 1]]})).unwrap();
            drawn(&p.nodes["g"], &p.nodes)
        };
        for (inputs, anew) in [
            (json!({}), true), (json!({"args": ""}), true), (json!({"args": "--temp 0.7 --top-k 20"}), true), (json!({"args": "--seed 7"}), false), (json!({"args": "--seed 7 --seed -1"}), true),
            (json!({"te": ["s", 0]}), false), (json!({"te": ["s", 0], "args": "--seed -1"}), true), (json!({"te": ["z", 0]}), false), (json!({"te": ["z", 0], "args": "--temp 1"}), true),
            (json!({"args": "--temp 0"}), false), (json!({"args": ["w", 0]}), false), (json!({"args": ["l", 0]}), false), (json!({"args": ["e", 0]}), true), (json!({"args": ["x", 1]}), true), (json!({"seed": 0}), false), (json!({"temperature": 0}), false), (json!({"seed": ["x", 1]}), false),
        ] {
            assert_eq!(of(inputs.clone()), anew, "{inputs}");
        }
        let p: Prompt = serde_json::from_value(json!({"nodes": {"e": {"type": "encode-qwen", "inputs": {}}}, "outputs": [["e", 0]]})).unwrap();
        assert!(!drawn(&p.nodes["e"], &p.nodes));
    }

    #[test]
    fn order_and_keys() {
        let p = prompt(json!({
            "nodes": {
                "1": {"type": "load-model", "inputs": {"dit": "a.safetensors"}},
                "2": {"type": "empty-latent", "inputs": {"width": 512, "height": 512}},
                "3": {"type": "sample", "inputs": {"model": ["1", 0], "latent": ["2", 0], "seed": 1}},
                "4": {"type": "vae-decode", "inputs": {"latent": ["3", 0], "vae": ["5", 0]}},
                "5": {"type": "load-vae", "inputs": {"vae": ""}},
                "9": {"type": "load-te", "inputs": {}}
            },
            "outputs": [["4", 0]]
        }));
        let o = order(&p).unwrap();
        let pos = |id: &str| o.iter().position(|x| x == id).unwrap();
        assert!(pos("1") < pos("3") && pos("2") < pos("3") && pos("3") < pos("4") && pos("5") < pos("4"));
        assert!(!o.contains(&"9".to_owned()), "a node no output needs does not run");
        // keys: a change upstream changes every key below it, and only those
        let keys = |p: &Prompt| {
            let mut k = HashMap::new();
            for id in order(p).unwrap() {
                let v = node_key(&p.nodes[&id], &k, &[0]);
                k.insert(id, v);
            }
            k
        };
        let k1 = keys(&p);
        let mut p2 = p.clone();
        p2.nodes.get_mut("2").unwrap().inputs.insert("width".into(), json!(768));
        let k2 = keys(&p2);
        assert_eq!(k1["1"], k2["1"]);
        assert_eq!(k1["5"], k2["5"]);
        assert_ne!(k1["2"], k2["2"]);
        assert_ne!(k1["3"], k2["3"]);
        assert_ne!(k1["4"], k2["4"]);
        // a loop is an error
        let lp = prompt(json!({"nodes": {"1": {"type": "sample", "inputs": {"latent": ["2", 0]}}, "2": {"type": "sample", "inputs": {"latent": ["1", 0]}}}, "outputs": [["1", 0]]}));
        assert!(order(&lp).is_err());
    }

    #[test]
    fn missing_wires_fail_before_anything_runs() {
        let p = prompt(json!({
            "nodes": {
                "1": {"type": "load-model", "inputs": {"dit": "a.safetensors"}},
                "2": {"type": "empty-latent", "inputs": {"width": 512, "height": 512}},
                "3": {"type": "sample", "inputs": {"model": ["1", 0], "positive": ["6", 0], "latent": ["2", 0], "seed": 1}},
                "4": {"type": "vae-decode", "inputs": {"latent": ["3", 0]}},
                "5": {"type": "load-te", "inputs": {}},
                "6": {"type": "encode-moss", "inputs": {"te": ["5", 0], "prompt": "a cat"}}
            },
            "outputs": [["4", 0]]
        }));
        let o = order(&p).unwrap();
        let (node, ty, msg) = validate(&p, &o).unwrap_err();
        assert_eq!((node.as_str(), ty.as_str(), msg.as_str()), ("4", "vae-decode", "\"VAE\" is not connected"));
        // wired, it passes; a literal where a wire goes is no wire
        let mut ok = p.clone();
        ok.nodes.get_mut("4").unwrap().inputs.insert("vae".into(), json!(["7", 0]));
        ok.nodes.insert("7".into(), serde_json::from_value(json!({"type": "load-vae", "inputs": {}})).unwrap());
        assert!(validate(&ok, &order(&ok).unwrap()).is_ok());
        let mut lit = p.clone();
        lit.nodes.get_mut("4").unwrap().inputs.insert("vae".into(), json!("ae.safetensors"));
        assert!(validate(&lit, &order(&lit).unwrap()).is_err());
        // the first node in run order that lacks one is named
        let mut two = p.clone();
        two.nodes.get_mut("3").unwrap().inputs.remove("model");
        assert_eq!(validate(&two, &order(&two).unwrap()).unwrap_err().0, "3");
    }

    #[test]
    fn lists_cycle() {
        assert_eq!(at(&[1, 2], 3), Some(2));
        assert_eq!(at::<i32>(&[], 0), None);
    }

    /// What the app offers beside a LoRA is what the sampler takes.
    #[test]
    fn loras_of_the_families() {
        let families = crate::nodes::engine::families();
        for (f, v) in families.as_object().unwrap() {
            assert_eq!((v["lora_blocks"] == true, v["lora_range"] == true), (korat_pictures::instance::block_strengths(f), korat_pictures::instance::lora_range(f)), "{f}");
        }
    }
}
