//! Graph execution, as ComfyUI does it: a front end sends the generation nodes of a workflow, and each node does what
//! it is given. Loaders name model files; a family's encoder runs its text encoder (and its VAE on the reference
//! pictures) and hands on conditionings; Empty Latent / VAE Encode / Latent Mask make latents; the Sampler samples one
//! (its latent can go into another sampler: hires fix, a refiner, another model); VAE Decode makes pictures. A family
//! the engine runs whole (Kandinsky Upscale, H3 Audio-Video, Vidu S3) is one node, run as a studio generation is. What a node
//! makes is kept, by what went into it (its type, its literal inputs and the keys of the nodes wired into it): a node
//! whose inputs did not change is not run again, in this request or a later one.
//!
//! Text conditionings and latents stay in the engine (values by id, engine.h); a cache entry frees them when it goes.
//! What flows on a wire is a list: a node works on each item, and where two lists meet the shorter one cycles.
//!
//!   POST /studio/prompt {"nodes": {id: {"type", "inputs": {name: literal | [node id, output]}}},
//!                        "outputs": [[node id, output], ...], "preview": bool}
//!   events (the job's, as a generation's): node {node, type, cached}, stage, step {node, step, total, preview},
//!   output {node, output, index, file, width, height}, done; files at /studio/generations/{id}/files/{k}

use crate::engine::Engine;
use crate::images;
use crate::instance;
use crate::jobs::Output;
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

#[derive(Debug, Clone, Deserialize)]
pub struct Node {
    #[serde(rename = "type")]
    pub ty: String,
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

/// A diffusion model and how it runs (Load Model).
#[derive(Clone)]
pub struct ModelItem {
    pub path: PathBuf,
    pub family: &'static str,
    pub blocks: u32,
    pub loras: Vec<(PathBuf, f32)>,
    /// a preset name or an acceleration object (accel.rs), Null = the family's default
    pub accel: Value,
    /// {"dit": {"w", "a"}, "attn": ...} over the family's default
    pub precision: Value,
    /// the family's params over its defaults ({"shift": 12.0}: ModelSamplingMiniMaxH3)
    pub params: Value,
}

/// A text encoder or a VAE (path None: the first on the machine that fits the family that uses it).
pub struct FileItem {
    pub path: Option<PathBuf>,
    pub precision: Value,
}

/// MOSS-Image colour / depth control: the maps as pictures (made the latent's size, then VAE-encoded, by the sampler).
#[derive(Clone)]
pub struct Control {
    pub color: Option<Arc<RgbaImage>>,
    pub depth: Option<Arc<RgbaImage>>,
    pub strength: f32,
    pub start: f32,
    pub end: f32,
    pub vae: PathBuf,
}

/// A layout prompt waits for the size it is written for (the sampler's latent): what encoding it takes.
#[derive(Clone)]
pub struct LayoutText {
    pub prompt: String,
    pub meta: String,
    pub boxes: Vec<crate::jobs::LayoutBox>,
    pub te: PathBuf,
    pub precision: Value,
    pub te_images: Vec<(PathBuf, u32, u32)>,
}

/// What an encoder made for one side of the guidance.
#[derive(Clone)]
pub struct CondItem {
    pub family: &'static str,
    /// the text encoder's output (None: a layout prompt, encoded by the sampler)
    pub text: Option<Arc<EVal>>,
    pub layout: Option<LayoutText>,
    /// reference latents (w, h in pixels)
    pub refs: Vec<(Arc<EVal>, u32, u32)>,
    /// the reference pictures as they came (a sampler with no latent generates at their size)
    pub pictures: Vec<Arc<RgbaImage>>,
    /// Ideogram: an edit at the first reference's size gets the pixels it did not change back (official snapback)
    pub snapback: bool,
    pub ref_mode: String,
    pub image_strength: f32,
    pub control: Option<Control>,
    /// a prompt alone (CLIPTextEncode): encoded by the sampler for its model's family (`family` ""), once per family
    pub lazy: Option<LazyText>,
}

/// A prompt and the text encoder for it, encoded when a sampler says for which family.
#[derive(Clone)]
pub struct LazyText {
    pub prompt: String,
    pub te: Arc<FileItem>,
    memo: Arc<Mutex<HashMap<&'static str, Arc<EVal>>>>,
}

pub enum LatentSrc {
    /// noise of this size (the sampler's model decides the format)
    Empty,
    /// a picture (`pixels`) through this VAE: encoded when a sampler says in which format (each model prepares a
    /// picture its own way; a loader with no VAE chosen gives that model's first)
    Pixels(Arc<FileItem>),
    Value(Arc<EVal>),
}

pub struct LatentItem {
    pub src: LatentSrc,
    /// the latent's format ("" for an empty one): flux2, ...
    pub format: &'static str,
    /// its size in pixels
    pub w: u32,
    pub h: u32,
    /// the picture it was encoded from (Latent Mask's composite)
    pub pixels: Option<Arc<RgbaImage>>,
    /// inpainting: per 16x16 token u8 (255 = regenerate)
    pub mask: Option<Arc<Vec<u8>>>,
    /// decoding pastes these pixels back outside the feathered mask
    pub composite: Option<(Arc<RgbaImage>, Arc<Vec<f32>>)>,
    /// decoding resizes the picture to this (MiniMax H3 generates small canvases larger, as the official pipeline)
    pub resize_to: Option<(u32, u32)>,
    /// Ideogram edits at a reference's size: resized back bicubic, then (if on) the pixels the edit did not change
    /// restored from this picture
    pub snap: Option<(Arc<RgbaImage>, bool)>,
    /// a video's length (Empty Latent's, for MiniMax H3 audio-video)
    pub seconds: Option<f32>,
    /// its index in a batch (EmptyLatentImage's batch_size): its seed is the sampler's plus this
    pub batch: u32,
}

#[derive(Clone)]
pub enum Item {
    Model(Arc<ModelItem>),
    Clip(Arc<FileItem>),
    Vae(Arc<FileItem>),
    Cond(Arc<CondItem>),
    Latent(Arc<LatentItem>),
    Image(Arc<RgbaImage>),
    Text(Arc<str>),
    /// a video or audio file the front end handed in, as a data URL (ffmpeg reads what it is)
    Media(Arc<str>),
    /// a video made (an MP4)
    Video(Arc<Output>),
}

impl Item {
    pub(crate) fn kind(&self) -> &'static str {
        match self {
            Item::Model(_) => "a model",
            Item::Clip(_) => "a text encoder",
            Item::Vae(_) => "VAE",
            Item::Cond(_) => "a conditioning",
            Item::Latent(_) => "Latent",
            Item::Image(_) => "an image",
            Item::Text(_) => "a text",
            Item::Media(_) => "an audio / video file",
            Item::Video(_) => "a video",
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
    /// running graph jobs: their cancel flag and the engine command under way
    running: Mutex<HashMap<String, (Arc<AtomicBool>, Option<String>)>>,
}

/// Entries no run used in this many runs go (their engine values with them).
const KEEP_RUNS: u64 = 4;

impl State {
    fn prompter(&self, path: &Path) -> Result<Arc<Prompter>> {
        let mut g = self.prompters.lock().unwrap();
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

    fn begin_run(&self) -> u64 {
        let mut g = self.cache.lock().unwrap();
        g.1 += 1;
        g.1
    }

    fn end_run(&self, run: u64) {
        let mut g = self.cache.lock().unwrap();
        g.0.retain(|_, e| e.run + KEEP_RUNS > run);
    }
}

/// Cancels a running graph job: true when it is one.
pub async fn cancel(app: &Arc<App>, id: &str) -> bool {
    let op = {
        let g = app.graph.running.lock().unwrap();
        let Some((flag, op)) = g.get(id) else { return false };
        flag.store(true, Ordering::SeqCst);
        op.clone()
    };
    if let Some(op) = op {
        let _ = app.engine.cancel(&op).await;
    }
    true
}

// ------------------------------------------------------------------ keys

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

/// The nodes the outputs need, inputs first.
fn order(p: &Prompt) -> Result<Vec<String>> {
    let mut out = Vec::new();
    let mut state: HashMap<String, u8> = HashMap::new(); // 1 visiting, 2 done
    fn visit(p: &Prompt, id: &str, state: &mut HashMap<String, u8>, out: &mut Vec<String>) -> Result<()> {
        match state.get(id) {
            Some(2) => return Ok(()),
            Some(_) => bail!("the graph has a loop through node {id}"),
            None => {}
        }
        let n = p.nodes.get(id).ok_or_else(|| anyhow!("no node {id}"))?;
        state.insert(id.to_owned(), 1);
        for v in n.inputs.values() {
            if let Some((src, _)) = link(v) {
                visit(p, &src, state, out)?;
            }
        }
        state.insert(id.to_owned(), 2);
        out.push(id.to_owned());
        Ok(())
    }
    for (id, _) in &p.outputs {
        visit(p, id, &mut state, &mut out)?;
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

// ------------------------------------------------------------------ running

/// What a node sees while it runs.
pub struct Ctx<'a> {
    pub app: &'a Arc<App>,
    pub job: &'a str,
    pub node: &'a str,
    pub scratch: &'a Path,
    pub preview: bool,
    flag: Arc<AtomicBool>,
    seq: std::sync::atomic::AtomicU64,
}

impl Ctx<'_> {
    pub(crate) fn event(&self, mut ev: Value) {
        ev["id"] = json!(self.job);
        ev["node"] = json!(self.node);
        self.app.job_event(self.job, ev);
    }

    pub(crate) fn cancelled(&self) -> Result<()> {
        if self.flag.load(Ordering::SeqCst) {
            bail!("cancelled");
        }
        Ok(())
    }

    fn new_id(&self, what: &str) -> String {
        let n = self.seq.fetch_add(1, Ordering::SeqCst);
        format!("{}.{}.{what}{n}", self.job, self.node)
    }

    pub(crate) fn file(&self, name: &str) -> PathBuf {
        let n = self.seq.fetch_add(1, Ordering::SeqCst);
        self.scratch.join(format!("{}-{n}-{name}", self.node.replace(['/', '\\'], "_")))
    }

    /// Runs an engine command (its id set), stage / step events passed on.
    pub(crate) async fn engine(&self, mut cmd: Value) -> Result<Value> {
        self.cancelled()?;
        let op = self.new_id("op");
        cmd["id"] = json!(op);
        if let Some(r) = self.app.graph.running.lock().unwrap().get_mut(self.job) {
            r.1 = Some(op.clone());
        }
        let preview = self.preview;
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
                _ => {}
            })
            .await;
        if let Some(r) = self.app.graph.running.lock().unwrap().get_mut(self.job) {
            r.1 = None;
        }
        r
    }

    /// The engine job under way (what a cancel of the graph job cancels).
    fn set_op(&self, op: Option<String>) {
        if let Some(r) = self.app.graph.running.lock().unwrap().get_mut(self.job) {
            r.1 = op;
        }
    }

    fn eval(&self, id: String) -> Arc<EVal> {
        Arc::new(EVal { id, epoch: self.app.engine.epoch(), engine: self.app.engine.clone() })
    }
}

/// Runs a graph job of the queue.
pub async fn run_job(app: &Arc<App>, id: &str, p: Prompt) {
    app.job_event(id, json!({"event": "started", "id": id, "object": "prompt"}));
    let flag = Arc::new(AtomicBool::new(false));
    app.graph.running.lock().unwrap().insert(id.to_owned(), (flag.clone(), None));
    let t0 = std::time::Instant::now();
    let mut failed = None;
    let r = run(app, id, &p, flag, &mut failed).await;
    app.graph.running.lock().unwrap().remove(id);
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
    match ty {
        "lora" | "model-accel" | "model-params" | "video-h3" | "video-vidu" => &[("model", "a model")],
        "moss-control" => &[("vae", "VAE")],
        "clip-text" | "text-gen" | "encode-moss" | "encode-qwen" | "encode-krea" | "encode-ideogram" | "encode-h3" => &[("te", "a text encoder")],
        "vae-encode" => &[("image", "image"), ("vae", "VAE")],
        "latent-mask" => &[("latent", "Latent"), ("mask", "mask")],
        "sample" => &[("model", "a model"), ("positive", "positive")],
        "vae-decode" => &[("latent", "Latent"), ("vae", "VAE")],
        "upscale-ksr" => &[("image", "image")],
        _ => &[],
    }
}

/// Checks a prompt before any of its nodes runs, as ComfyUI validates one: a node the outputs need that lacks a
/// required wire fails the whole prompt at once (not after the nodes before it ran). Err: (node, type, message).
fn validate(p: &Prompt, order: &[String]) -> std::result::Result<(), (String, String, String)> {
    for id in order {
        let n = &p.nodes[id];
        if let Some((_, what)) = required(&n.ty).iter().find(|(name, _)| !n.inputs.get(*name).is_some_and(|v| link(v).is_some())) {
            return Err((id.clone(), n.ty.clone(), format!("\"{what}\" is not connected")));
        }
    }
    Ok(())
}

async fn run(app: &Arc<App>, id: &str, p: &Prompt, flag: Arc<AtomicBool>, failed: &mut Option<(String, String, String)>) -> Result<usize> {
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
            let key = node_key(n, &keys, &uses);
            keys.insert(nid.clone(), key);
            let epoch = app.engine.epoch();
            if let Some(o) = st.get(key, epoch, run) {
                app.job_event(id, json!({"event": "node", "id": id, "node": nid, "type": n.ty, "cached": true}));
                made.insert(nid.clone(), o);
                continue;
            }
            app.job_event(id, json!({"event": "node", "id": id, "node": nid, "type": n.ty, "cached": false}));
            let ctx = Ctx { app, job: id, node: nid, scratch: &scratch, preview: p.preview, flag: flag.clone(), seq: Default::default() };
            ctx.cancelled()?;
            let ins = Inputs { node: n, made: &made, used: &uses };
            let out = match run_node(&ctx, n, &ins).await {
                Ok(o) => o,
                Err(e) => {
                    *failed = Some((nid.clone(), n.ty.clone(), format!("{e:#}")));
                    return Err(e.context(format!("{} ({nid})", title(&n.ty))));
                }
            };
            let out: Outputs = Arc::new(out);
            // (made on another engine process than it started on: not kept)
            if app.engine.epoch() == epoch {
                st.put(key, out.clone(), epoch, run);
            }
            made.insert(nid.clone(), out);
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
                    Item::Video(o) => o.clone(),
                    // (text comes back in the event itself)
                    Item::Text(t) => {
                        app.job_event(id, json!({"event": "output", "id": id, "node": nid, "output": slot, "index": i, "text": &**t}));
                        continue;
                    }
                    _ => bail!("output {nid}:{slot} is {}, not a picture, a video or a text", it.kind()),
                };
                let (w, h) = (o.width, o.height);
                if let Some(j) = app.jobs.lock().unwrap().get_mut(id) {
                    j.files.push(o);
                }
                app.job_event(id, json!({"event": "output", "id": id, "node": nid, "output": slot, "index": i, "file": k, "width": w, "height": h}));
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

/// A node's inputs: literals and the lists wired in.
pub struct Inputs<'a> {
    pub(crate) node: &'a Node,
    made: &'a HashMap<String, Outputs>,
    used: &'a [usize],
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
    match ty {
        "image" => "Image",
        "text" => "Text",
        "load-model" => "Load Model",
        "load-te" => "Load Text Encoder",
        "load-vae" => "Load VAE",
        "encode-moss" => "MOSS Encoder",
        "empty-latent" => "Empty Latent",
        "vae-encode" => "VAE Encode",
        "latent-mask" => "Latent Mask",
        "sample" => "Sampler",
        "vae-decode" => "VAE Decode",
        "media" => "Media File",
        "upscale-ksr" => "Kandinsky Upscale",
        "video-h3" => "H3 Audio-Video",
        "video-vidu" => "Vidu S3",
        "text-gen" => "Text Generation",
        t => t,
    }
}

/// Items `i` of lists that cycle.
pub(crate) fn at<T: Clone>(l: &[T], i: usize) -> Option<T> {
    if l.is_empty() { None } else { Some(l[i % l.len()].clone()) }
}

async fn run_node(ctx: &Ctx<'_>, n: &Node, ins: &Inputs<'_>) -> Result<Vec<Vec<Item>>> {
    let inst = ctx.app.inst();
    let dirs = inst.dirs();
    match n.ty.as_str() {
        // ---- what the front end hands in
        "image" => {
            let mut out = Vec::new();
            let data: Vec<Value> = match ins.lit("data") {
                Some(Value::Array(a)) => a.clone(),
                Some(v) => vec![v.clone()],
                None => vec![],
            };
            for d in data {
                let s = d.as_str().ok_or_else(|| anyhow!("image data must be base64 strings"))?.to_owned();
                let img = tokio::task::spawn_blocking(move || crate::jobs::decode_image(&s)).await??;
                out.push(Item::Image(Arc::new(img)));
            }
            Ok(vec![out])
        }
        "media" => {
            let data = ins.str_("data");
            if data.is_empty() {
                bail!("no file");
            }
            Ok(vec![vec![Item::Media(data.into())]])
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
        "load-model" => {
            let name = ins.str_("dit");
            if name.is_empty() {
                bail!("no model chosen");
            }
            let path = dirs.resolve("diffusion_models", &name).ok_or_else(|| anyhow!("model {name} is not in the model folders"))?;
            let family = models::family("diffusion_models", &path);
            if family.is_empty() {
                bail!("{name} is not a diffusion model this backend knows");
            }
            let mut loras = Vec::new();
            if let Some(Value::Array(a)) = ins.lit("loras") {
                for l in a {
                    let (file, s) = match l {
                        Value::Array(p) => (p.first().map(num_text).unwrap_or_default(), p.get(1).and_then(|v| v.as_f64()).unwrap_or(1.0)),
                        Value::Object(o) => (o.get("file").map(num_text).unwrap_or_default(), o.get("strength").and_then(|v| v.as_f64()).unwrap_or(1.0)),
                        v => (num_text(v), 1.0),
                    };
                    if file.is_empty() {
                        continue;
                    }
                    let p = dirs.resolve("loras", &file).ok_or_else(|| anyhow!("LoRA {file} is not in the model folders"))?;
                    loras.push((p, s as f32));
                }
            }
            let accel = match ins.lit("accel") {
                Some(Value::String(s)) => match s.as_str() {
                    // (the app's preset names, as its workflow files keep them)
                    "" | "默认" => Value::Null,
                    "关" => json!("off"),
                    "轻" => json!("light"),
                    "中" => json!("medium"),
                    "强" => json!("strong"),
                    other => json!(other),
                },
                Some(v) => v.clone(),
                None => Value::Null,
            };
            let m = ModelItem { blocks: models::dit_blocks(&path), path, family, loras, accel, precision: ins.lit("precision").cloned().unwrap_or(Value::Null), params: Value::Null };
            Ok(vec![vec![Item::Model(Arc::new(m))]])
        }
        "lora" => {
            // (LoraLoaderModelOnly: the model with one more LoRA)
            let m = ins.one("model", "a model", |i| if let Item::Model(m) = i { Some(m.clone()) } else { None })?;
            let file = ins.str_("lora");
            let s = ins.f("strength").unwrap_or(1.0) as f32;
            let mut m = (*m).clone();
            if !file.is_empty() && s != 0.0 {
                let p = dirs.resolve("loras", &file).ok_or_else(|| anyhow!("LoRA {file} is not in the model folders"))?;
                m.loras.push((p, s));
            }
            Ok(vec![vec![Item::Model(Arc::new(m))]])
        }
        "model-accel" => {
            let m = ins.one("model", "a model", |i| if let Item::Model(m) = i { Some(m.clone()) } else { None })?;
            let mut m = (*m).clone();
            m.accel = match ins.str_("preset").as_str() {
                "" | "default" => Value::Null,
                p => json!(p),
            };
            Ok(vec![vec![Item::Model(Arc::new(m))]])
        }
        "model-params" => {
            // (ModelSamplingMiniMaxH3: the family's params set on the model)
            let m = ins.one("model", "a model", |i| if let Item::Model(m) = i { Some(m.clone()) } else { None })?;
            let mut m = (*m).clone();
            let mut p = m.params.as_object().cloned().unwrap_or_default();
            for (k, v) in &n.inputs {
                if k != "model" && link(v).is_none() && !v.is_null() {
                    p.insert(k.clone(), v.clone());
                }
            }
            m.params = Value::Object(p);
            Ok(vec![vec![Item::Model(Arc::new(m))]])
        }
        "moss-control" => {
            // (MOSSImageControl: the colour / depth maps added to both sides' conditionings)
            let vae = ins.one("vae", "VAE", |i| if let Item::Vae(v) = i { Some(v.clone()) } else { None })?;
            let pic = |name: &str| -> Result<Option<Arc<RgbaImage>>> {
                match ins.list(name).first() {
                    Some(Item::Image(im)) => Ok(Some(im.clone())),
                    Some(o) => bail!("\"{name}\" is connected to {}", o.kind()),
                    None => Ok(None),
                }
            };
            let (color, depth) = (pic("color")?, pic("depth")?);
            let d = defaults("moss", "");
            let mut out = Vec::new();
            for side in ["positive", "negative"] {
                let mut l = Vec::new();
                for it in ins.list(side) {
                    let Item::Cond(c) = it else { bail!("\"{side}\" is connected to {}", it.kind()) };
                    if c.lazy.is_none() && c.family != "moss" {
                        bail!("colour / depth control is for MOSS-Image only");
                    }
                    let mut c = (*c).clone();
                    if color.is_some() || depth.is_some() {
                        c.control = Some(Control {
                            color: color.clone(),
                            depth: depth.clone(),
                            strength: ins.f("strength").or(param(&d, "control_strength")).unwrap_or(1.0) as f32,
                            start: ins.f("start").or(param(&d, "control_start")).unwrap_or(0.0) as f32,
                            end: ins.f("end").or(param(&d, "control_end")).unwrap_or(1.0) as f32,
                            vae: vae_path(ctx, &vae, "moss")?,
                        });
                    }
                    l.push(Item::Cond(Arc::new(c)));
                }
                out.push(l);
            }
            Ok(out)
        }
        "load-audio-encoder" => {
            let name = ins.str_("name");
            let path = if name.is_empty() { None } else { Some(dirs.resolve("audio_encoders", &name).ok_or_else(|| anyhow!("{name} is not in the model folders"))?) };
            Ok(vec![vec![Item::Clip(Arc::new(FileItem { path, precision: Value::Null }))]])
        }
        "clip-text" => {
            // (CLIPTextEncode: the prompt, encoded by the sampler in its model's way)
            let te = ins.one("te", "a text encoder", |i| if let Item::Clip(c) = i { Some(c.clone()) } else { None })?;
            let l = ins
                .texts("prompt")
                .into_iter()
                .map(|prompt| {
                    Item::Cond(Arc::new(CondItem {
                        family: "",
                        text: None,
                        layout: None,
                        refs: Vec::new(),
                        pictures: Vec::new(),
                        snapback: false,
                        ref_mode: String::new(),
                        image_strength: 1.0,
                        control: None,
                        lazy: Some(LazyText { prompt, te: te.clone(), memo: Default::default() }),
                    }))
                })
                .collect();
            Ok(vec![l])
        }
        "load-te" | "load-vae" => {
            let (key, kind) = if n.ty == "load-te" { ("te", "text_encoders") } else { ("vae", "vae") };
            let name = ins.str_(key);
            // (a text encoder loader also takes a language model folder: text generation runs it on korat-llm)
            let found = |name: &str| dirs.resolve(kind, name).or_else(|| if n.ty == "load-te" { dirs.resolve_llm(name) } else { None });
            let path = if name.is_empty() { None } else { Some(found(&name).ok_or_else(|| anyhow!("{name} is not in the model folders"))?) };
            let f = Arc::new(FileItem { path, precision: ins.lit("precision").cloned().unwrap_or(Value::Null) });
            Ok(vec![vec![if n.ty == "load-te" { Item::Clip(f) } else { Item::Vae(f) }]])
        }
        // ---- encoders
        "encode-moss" => moss_encode(ctx, ins).await,
        "encode-qwen" => encode(ctx, "qwen", ins).await,
        "encode-krea" => encode(ctx, "krea", ins).await,
        "encode-ideogram" => encode(ctx, "ideogram", ins).await,
        "encode-h3" => encode(ctx, "h3", ins).await,
        // ---- latents
        "empty-latent" => {
            let w = ins.f("width").unwrap_or(1024.0).max(16.0) as u32;
            let h = ins.f("height").unwrap_or(1024.0).max(16.0) as u32;
            let seconds = ins.f("seconds").map(|v| v as f32);
            // (a batch: that many latents, each its own seed)
            let n = ins.f("batch_size").unwrap_or(1.0).clamp(1.0, 4096.0) as u32;
            let l = (0..n).map(|batch| Item::Latent(Arc::new(LatentItem { src: LatentSrc::Empty, format: "", w, h, pixels: None, mask: None, composite: None, resize_to: None, snap: None, seconds, batch }))).collect();
            Ok(vec![l])
        }
        "repeat-latent" => {
            // (RepeatLatentBatch: each latent `amount` times, the copies numbered on in the batch)
            let lat = ins.list("latent");
            let amount = ins.f("amount").unwrap_or(1.0).clamp(1.0, 64.0) as u32;
            let n = lat.len() as u32;
            let mut out = Vec::new();
            for k in 0..amount {
                for it in &lat {
                    let Item::Latent(l) = it else { bail!("\"Latent\" is connected to {}", it.kind()) };
                    let src = match &l.src {
                        LatentSrc::Value(v) => LatentSrc::Value(v.clone()),
                        LatentSrc::Pixels(p) => LatentSrc::Pixels(p.clone()),
                        LatentSrc::Empty => LatentSrc::Empty,
                    };
                    let batch = l.batch + k * n;
                    out.push(Item::Latent(Arc::new(LatentItem {
                        src,
                        format: l.format,
                        w: l.w,
                        h: l.h,
                        pixels: l.pixels.clone(),
                        mask: l.mask.clone(),
                        composite: l.composite.clone(),
                        resize_to: l.resize_to,
                        snap: l.snap.clone(),
                        seconds: l.seconds,
                        batch,
                    })));
                }
            }
            Ok(vec![out])
        }
        "vae-encode" => {
            let vae = ins.one("vae", "VAE", |i| if let Item::Vae(v) = i { Some(v.clone()) } else { None })?;
            let pics = ins.list("image");
            if pics.is_empty() {
                bail!("\"image\" is not connected");
            }
            if let Some(path) = &vae.path {
                if matches!(vae_kind(path)?, "h3" | "h3v") {
                    bail!("MiniMax H3's VAE only decodes");
                }
            }
            let mut out = Vec::new();
            for p in pics {
                let Item::Image(img) = p else { bail!("\"image\" is connected to {}", p.kind()) };
                out.push(Item::Latent(pixels_latent(&vae, &img).await?));
            }
            Ok(vec![out])
        }
        "latent-mask" => {
            let lat = ins.list("latent");
            let masks = ins.list("mask");
            if lat.is_empty() {
                bail!("\"Latent\" is not connected");
            }
            if masks.is_empty() {
                bail!("\"mask\" is not connected");
            }
            let (grow, blur) = (ins.f("mask_grow").unwrap_or(0.0) as f32, ins.f("mask_blur").unwrap_or(8.0) as f32);
            let comp = ins.b("mask_composite", true);
            let n = lat.len().max(masks.len());
            let mut out = Vec::new();
            for i in 0..n {
                let (Some(Item::Latent(l)), Some(Item::Image(m))) = (at(&lat, i), at(&masks, i)) else { bail!("\"Latent\" or \"mask\" is connected to the wrong type") };
                if matches!(l.src, LatentSrc::Empty) {
                    bail!("inpainting needs the latent of a picture (from VAE Encode), not an empty latent");
                }
                let (w, h) = (l.w, l.h);
                let mm = m.clone();
                let (weights, tokens) = tokio::task::spawn_blocking(move || {
                    let wts = images::mask_weights(&mm, w, h, grow, blur);
                    let tok = images::mask_tokens(&wts, w, h, 16);
                    (wts, tok)
                })
                .await?;
                let composite = match (&l.pixels, comp) {
                    (Some(px), true) => Some((px.clone(), Arc::new(weights))),
                    _ => None,
                };
                let src = match &l.src {
                    LatentSrc::Value(v) => LatentSrc::Value(v.clone()),
                    LatentSrc::Pixels(p) => LatentSrc::Pixels(p.clone()),
                    LatentSrc::Empty => LatentSrc::Empty,
                };
                let (resize_to, snap, seconds, batch) = (l.resize_to, l.snap.clone(), l.seconds, l.batch);
                out.push(Item::Latent(Arc::new(LatentItem { src, format: l.format, w, h, pixels: l.pixels.clone(), mask: Some(Arc::new(tokens)), composite, resize_to, snap, seconds, batch })));
            }
            Ok(vec![out])
        }
        "sample" => sample(ctx, ins).await,
        "vae-decode" => {
            let vae = ins.one("vae", "VAE", |i| if let Item::Vae(v) = i { Some(v.clone()) } else { None })?;
            let lat = ins.list("latent");
            if lat.is_empty() {
                bail!("\"Latent\" is not connected");
            }
            let (mut pics, mut videos) = (Vec::new(), Vec::new());
            for l in lat {
                let Item::Latent(l) = l else { bail!("\"Latent\" is connected to {}", l.kind()) };
                if l.format == "h3av" {
                    // (one VAE input: H3's audio VAE wired there is the audio's, the video's is then the model
                    // folders'; an audio_vae input is of front ends before)
                    let wired_audio = vae.path.as_deref().is_some_and(|p| models::family("vae", p) == "h3a");
                    let audio = if ins.wired("audio_vae") {
                        Some(ins.one("audio_vae", "audio VAE", |i| if let Item::Vae(v) = i { Some(v.clone()) } else { None })?)
                    } else if wired_audio {
                        Some(vae.clone())
                    } else {
                        None
                    };
                    let video = if wired_audio { Arc::new(FileItem { path: None, precision: Value::Null }) } else { vae.clone() };
                    videos.push(Item::Video(Arc::new(av_decode(ctx, &video, audio.as_deref(), &l).await?)));
                } else {
                    pics.push(Item::Image(Arc::new(vae_decode(ctx, &vae, &l).await?)));
                }
            }
            Ok(vec![pics, videos])
        }
        "upscale-ksr" | "video-h3" | "video-vidu" => whole(ctx, &n.ty, ins).await,
        "text-gen" => text_gen(ctx, ins).await,
        t => bail!("this backend has no \"{t}\" node"),
    }
}

// ------------------------------------------------------------------ text generation

/// The prompt-enhancer precision of a text encoder loader's: its "te" (or "pe") stage drives the language model, its
/// "vision" stage the vision tower; what it does not say stays at the prompt enhancer's default.
fn pe_precision(over: &Value) -> crate::pe::PePrecision {
    let mut p = crate::pe::PePrecision::default();
    let Some(nested) = nested_precision(&[over]) else { return p };
    let stage = |v: Option<&Value>, base: &crate::precision::StagePrec| -> crate::precision::StagePrec {
        let mut s = base.clone();
        if let Some(o) = v.and_then(Value::as_object) {
            if let Some(w) = o.get("w").and_then(Value::as_str) {
                s.w = w.to_owned();
            }
            if let Some(a) = o.get("a").and_then(Value::as_str) {
                s.a = a.to_owned();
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
/// - a language model folder (Qwen3.5 / Qwen3.5-MoE / Qwen4, a Hugging Face folder or a korat-llm store) runs on
///   korat-llm, the LLM engine `serve` uses: every item at once (continuous batching), text only;
/// - a single file with its lm_head (Qwen3.5 / Qwen3-VL, safetensors or GGUF) runs on the image engine's language
///   model, one item after another, looking at the pictures given (image_1..4, item i of each).
async fn text_gen(ctx: &Ctx<'_>, ins: &Inputs<'_>) -> Result<Vec<Vec<Item>>> {
    let te = ins.one("te", "text encoder", |i| if let Item::Clip(c) = i { Some(c.clone()) } else { None })?;
    let inst = ctx.app.inst();
    let path = match &te.path {
        Some(p) => p.clone(),
        None => {
            let dirs = inst.dirs();
            dirs.llm_folders()
                .into_iter()
                .next()
                .map(|(_, d, n)| d.join(n))
                .or_else(|| dirs.first("text_encoders", |p| models::te_caps(p).lm_head).map(|f| f.1))
                .ok_or_else(|| anyhow!("no language model in the model folders (a Qwen3.5 / Qwen4 model folder, or a Qwen3.5 / Qwen3-VL file with its lm_head)"))?
        }
    };
    if path.is_dir() {
        return text_gen_llm(ctx, ins, &path).await;
    }
    let pm = instance::pe_model_at(&path)?;
    let prompter = pe_prompter(ctx.app, &pm)?;
    let prompts = ins.texts("prompt");
    let systems = ins.texts("system");
    let mut pictures: Vec<Vec<Arc<RgbaImage>>> = Vec::new();
    for k in 1..=4 {
        let l = ins.list(&format!("image_{k}"));
        let l = l.into_iter().map(|it| if let Item::Image(im) = it { Ok(im) } else { bail!("image_{k} is connected to {}", it.kind()) }).collect::<Result<Vec<_>>>()?;
        if !l.is_empty() {
            pictures.push(l);
        }
    }
    if !pictures.is_empty() && !pm.vision {
        bail!("{} cannot see pictures (a GGUF language model needs its mmproj GGUF in the same folder)", path.display());
    }
    let n = pictures.iter().map(Vec::len).chain([prompts.len(), systems.len(), 1]).max().unwrap_or(1);
    let seed = ins.f("seed").map(|s| s.max(0.0) as u64).unwrap_or_else(|| rand::random::<u32>() as u64);
    let thinking = ins.b("thinking", true);
    let mut req = crate::pe::PeRequest { thinking: Some(thinking), precision: pe_precision(&te.precision), ..Default::default() };
    if let Some(v) = ins.f("max_tokens") {
        req.max_tokens = v.clamp(1.0, 131072.0) as u32;
    }
    if let Some(v) = ins.f("temperature") {
        req.temperature = v as f32;
    }
    if let Some(v) = ins.f("top_p") {
        req.top_p = v as f32;
    }
    if let Some(v) = ins.f("top_k") {
        req.top_k = v as i32;
    }
    let opened = !crate::pe::assistant_prefix(&pm, Some(thinking)).is_empty() && thinking;
    let (mut thoughts, mut replies) = (Vec::new(), Vec::new());
    ctx.event(json!({"event": "stage", "stage": "pe_generate"}));
    for i in 0..n {
        req.prompt = at(&prompts, i).unwrap_or_default();
        req.system_prompt = at(&systems, i).unwrap_or_default();
        let imgs: Vec<RgbaImage> = pictures.iter().filter_map(|l| at(l, i)).map(|a| (*a).clone()).collect();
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

/// Text generation on korat-llm (see [`text_gen`]).
async fn text_gen_llm(ctx: &Ctx<'_>, ins: &Inputs<'_>, path: &Path) -> Result<Vec<Vec<Item>>> {
    use crate::openai::{ChatMsg, ChatOpts};
    if (1..=4).any(|k| !ins.list(&format!("image_{k}")).is_empty()) {
        bail!("{}: a language model folder runs on korat-llm, which does not see pictures (a Qwen3.5 / Qwen3-VL file with its vision tower does)", path.display());
    }
    let prompts = ins.texts("prompt");
    let systems = ins.texts("system");
    let n = [prompts.len(), systems.len(), 1].into_iter().max().unwrap_or(1);
    let seed = ins.f("seed").map(|s| s.max(0.0) as u64).unwrap_or_else(|| rand::random::<u32>() as u64);
    let thinking = ins.b("thinking", true);
    let max_tokens = ins.f("max_tokens").map(|v| v.clamp(1.0, 131072.0) as u32).unwrap_or(4096);
    let items: Vec<(String, String)> = (0..n).map(|i| (at(&systems, i).unwrap_or_default(), at(&prompts, i).unwrap_or_default())).collect();
    if items.iter().any(|(_, p)| p.trim().is_empty()) {
        bail!("the prompt is empty");
    }
    // (a context for the longest: its bytes bound its tokens, plus the chat format's)
    let longest = items.iter().map(|(s, p)| s.len() + p.len()).max().unwrap_or(0) as u32;
    let need = max_tokens.saturating_add(longest).saturating_add(256);
    // (the node's precision and speed-ups: korat-llm's options, a change starts it again)
    let moe = crate::llm::model_type(path).is_some_and(|t| t.contains("moe"));
    let args = crate::llm::llm_args(ins.lit("precision"), ins.lit("llm"), moe)?;
    ctx.cancelled()?;
    let lease = ctx.app.engine.llm(path, &args, need, || ctx.event(json!({"event": "stage", "stage": "load_llm"}))).await?;
    let e = lease.engine.clone();
    ctx.event(json!({"event": "stage", "stage": "pe_generate"}));
    let sampling = |i: usize| crate::llm::Sampling {
        max_tokens,
        temperature: ins.f("temperature").map(|v| v as f32).unwrap_or(if thinking { 1.0 } else { 0.7 }),
        top_p: ins.f("top_p").map(|v| v as f32).unwrap_or(if thinking { 0.95 } else { 0.8 }),
        top_k: ins.f("top_k").map(|v| v as i32).unwrap_or(20),
        min_p: 0.0,
        presence_penalty: 0.0,
        repetition_penalty: 1.0,
        seed: Some(seed.wrapping_add(i as u64)),
        ignore_eos: false,
    };
    // every item started, their events into one channel
    struct Gen {
        id: String,
        split: crate::pe::ThinkSplit,
        toks: Vec<u32>,
        text_len: usize,
        done: bool,
    }
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<(usize, Option<Value>)>();
    let mut gens = Vec::new();
    for (i, (system, prompt)) in items.into_iter().enumerate() {
        let mut msgs = Vec::new();
        if !system.trim().is_empty() {
            msgs.push(ChatMsg { role: "system".into(), text: system, reasoning: None, images: Vec::new() });
        }
        msgs.push(ChatMsg { role: "user".into(), text: prompt, reasoning: None, images: Vec::new() });
        let (text, opened, marks) = e.render(&msgs, &ChatOpts { thinking: Some(thinking), ..ChatOpts::default() })?;
        let (ids, cache_at) = e.tokens(&text, &marks)?;
        let id = ctx.new_id("llm");
        let mut events = e.generate(&id, &ids, &sampling(i), &cache_at).await;
        let tx = tx.clone();
        tokio::spawn(async move {
            while let Some(v) = events.recv().await {
                let _ = tx.send((i, Some(v)));
            }
            let _ = tx.send((i, None));
        });
        gens.push(Gen { id, split: crate::pe::ThinkSplit::new(opened), toks: Vec::new(), text_len: 0, done: false });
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
            g.toks.extend(t.iter().filter_map(|x| x.as_u64()).map(|x| x as u32));
            let text = e.decode(&g.toks);
            if !text.ends_with('\u{fffd}') && text.len() > g.text_len && text.is_char_boundary(g.text_len) {
                let delta = text[g.text_len..].to_owned();
                g.text_len = text.len();
                for (k, d) in g.split.push(&delta) {
                    ctx.event(json!({"event": "text", "output": k, "index": i, "delta": d}));
                }
            }
        }
        if let Some(err) = v.get("error") {
            bail!("korat-llm: {}", err.as_str().map(str::to_owned).unwrap_or_else(|| err.to_string()));
        }
        if v.get("done").is_some() {
            g.done = true;
            rest.1.retain(|id| *id != g.id);
        }
    }
    let (mut thoughts, mut replies) = (Vec::new(), Vec::new());
    for g in gens {
        let (think, reply) = g.split.finish();
        thoughts.push(Item::Text(think.into()));
        replies.push(Item::Text(reply.into()));
    }
    Ok(vec![thoughts, replies])
}

// ------------------------------------------------------------------ families the engine runs whole

/// A front end's flat precision ({"dit.w": "int8", "attn": "int8"}) nested ({"dit": {"w": "int8"}, ...}), these
/// loaders' merged.
fn nested_precision(over: &[&Value]) -> Option<Value> {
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

fn png_data_url(img: &RgbaImage) -> Result<String> {
    Ok(format!("data:image/png;base64,{}", base64::engine::general_purpose::STANDARD.encode(images::encode_png(img, &[])?)))
}

/// Kandinsky Upscale, H3 Audio-Video, Vidu S3: the node's models checked as a studio setup, each item of its lists one
/// generation (pictures: one per item; the shorter lists cycle).
async fn whole(ctx: &Ctx<'_>, ty: &str, ins: &Inputs<'_>) -> Result<Vec<Vec<Item>>> {
    let fam = match ty {
        "upscale-ksr" => "ksr",
        "video-h3" => "h3v",
        _ => "vidu",
    };
    let model_in = |name: &str, what: &str| -> Result<Option<Arc<ModelItem>>> {
        if !ins.wired(name) {
            return Ok(None);
        }
        let m = ins.one(name, what, |i| if let Item::Model(m) = i { Some(m.clone()) } else { None })?;
        if m.family != fam {
            bail!("\"{what}\" is a {} model; this needs {}", instance::family_name(m.family), instance::family_name(fam));
        }
        Ok(Some(m))
    };
    let file_in = |name: &str, what: &str| -> Result<Option<Arc<FileItem>>> {
        if !ins.wired(name) {
            return Ok(None);
        }
        Ok(Some(ins.one(name, what, |i| match i {
            Item::Clip(f) | Item::Vae(f) => Some(f.clone()),
            _ => None,
        })?))
    };
    let model = model_in("model", "a model")?;
    let refiner = model_in("refiner", "refiner")?;
    let (te, vae, audio_vae, speech, light) = (file_in("te", "a text encoder")?, file_in("vae", "VAE")?, file_in("audio_vae", "audio VAE")?, file_in("speech", "speech encoder")?, file_in("lightvae", "LightVAE decoder")?);
    let name_of = |p: &Path| p.to_string_lossy().into_owned();
    let file_name_of = |f: &Option<Arc<FileItem>>| f.as_ref().and_then(|f| f.path.as_deref()).map(name_of).unwrap_or_default();
    let pics = |name: &str| -> Result<Vec<Arc<RgbaImage>>> {
        ins.list(name).into_iter().map(|it| if let Item::Image(im) = it { Ok(im) } else { bail!("\"{name}\" is connected to {}", it.kind()) }).collect()
    };
    let media = |name: &str| -> Result<Vec<Arc<str>>> {
        ins.list(name).into_iter().map(|it| if let Item::Media(m) = it { Ok(m) } else { bail!("\"{name}\" is connected to {}", it.kind()) }).collect()
    };
    let (audio, video) = (media("audio")?, media("video")?);
    let task = match fam {
        "ksr" => "upscale",
        "h3v" => "text-to-video",
        _ => match (audio.is_empty(), video.is_empty()) {
            (false, true) => "avatar",
            (true, false) => "video-edit",
            (false, false) => bail!("connect audio or video, not both: audio with a portrait makes a talking video, a video gets edited"),
            (true, true) => bail!("Vidu S3 needs speech (talking video) or a source video (video edit)"),
        },
    };
    let dit = match &model {
        Some(m) => name_of(&m.path),
        None if fam == "ksr" => first_of(ctx, "diffusion_models", "ksr").map(|p| name_of(&p)).ok_or_else(|| anyhow!("no Kandinsky ImageSR in the model folders"))?,
        None => bail!("\"model\" is not connected"),
    };
    let setup = crate::studio::Setup {
        task: task.to_owned(),
        models: instance::ModelSet {
            dit,
            te: file_name_of(&te),
            vae: file_name_of(&vae),
            audio_vae: file_name_of(&audio_vae),
            refiner: refiner.as_ref().map(|m| name_of(&m.path)).unwrap_or_default(),
            lightvae: file_name_of(&light),
            wav2vec: file_name_of(&speech),
            loras: Vec::new(),
        },
        loras: Vec::new(),
        pe: String::new(),
    };
    let a = crate::studio::active_for(ctx.app, &setup).await?;
    let prec: Vec<&Value> = [model.as_ref().map(|m| &m.precision), refiner.as_ref().map(|m| &m.precision), te.as_ref().map(|f| &f.precision), vae.as_ref().map(|f| &f.precision)].into_iter().flatten().collect();
    let precision = nested_precision(&prec);
    let accel = model.as_ref().map(|m| m.accel.clone()).filter(|v| !v.is_null());
    let seed = ins.f("seed").unwrap_or(0.0).max(0.0) as u64;
    // the lists: pictures (Kandinsky: the one picture; Vidu: image_1 the portrait, image_2 / image_3 references)
    let image = pics("image")?;
    let refs: Vec<Vec<Arc<RgbaImage>>> = (1..=3).map(|k| pics(&format!("image_{k}"))).collect::<Result<_>>()?;
    let prompts = ins.texts("prompt");
    let n = [image.len(), prompts.len(), audio.len(), video.len()].into_iter().chain(refs.iter().map(Vec::len)).max().unwrap_or(0).max(1);
    if fam == "ksr" && image.is_empty() {
        bail!("\"image\" is not connected");
    }
    let mut out = Vec::new();
    for i in 0..n {
        let mut req = crate::jobs::GenerateRequest { seed: Some(seed), precision: precision.clone(), accel: accel.clone(), ..Default::default() };
        let mut params = Map::new();
        match fam {
            "ksr" => {
                let scale: u64 = ins.str_("scale").trim().parse().unwrap_or(2);
                params.insert("scale".into(), json!(scale));
                if let Some(c) = ins.f("creativity") {
                    params.insert("creativity".into(), json!(c.max(0.0) as u64));
                }
                let im = at(&image, i).unwrap();
                req.inputs.image = Some(tokio::task::spawn_blocking(move || png_data_url(&im)).await??);
            }
            "h3v" => {
                req.inputs.prompt = at(&prompts, i).unwrap_or_default();
                req.inputs.seconds = ins.f("seconds").map(|v| v as f32);
                req.width = ins.f("width").map(|v| v as u32);
                req.height = ins.f("height").map(|v| v as u32);
                if req.width.is_none() != req.height.is_none() {
                    bail!("set width and height together");
                }
                req.steps = ins.f("steps").map(|v| v as u32);
            }
            _ => {
                req.inputs.prompt = at(&prompts, i).unwrap_or_default();
                req.inputs.seconds = ins.f("seconds").map(|v| v as f32);
                if let Some(p) = Some(ins.str_("preset")).filter(|p| !p.is_empty() && p != "默认") {
                    params.insert("preset".into(), json!(p));
                }
                let mut pictures: Vec<Arc<RgbaImage>> = refs.iter().filter_map(|l| at(l, i)).collect();
                if task == "avatar" {
                    if pictures.is_empty() {
                        bail!("a talking video needs a portrait: connect it to image_1");
                    }
                    let portrait = pictures.remove(0);
                    req.inputs.image = Some(tokio::task::spawn_blocking(move || png_data_url(&portrait)).await??);
                    req.inputs.audio = at(&audio, i).map(|m| m.to_string());
                } else {
                    req.inputs.video = at(&video, i).map(|m| m.to_string());
                }
                req.inputs.images = tokio::task::spawn_blocking(move || pictures.iter().map(|p| png_data_url(p)).collect::<Result<Vec<_>>>()).await??;
            }
        }
        req.params = params;
        ctx.cancelled()?;
        let op = ctx.new_id("op");
        if let Some(r) = ctx.app.graph.running.lock().unwrap().get_mut(ctx.job) {
            r.1 = Some(op.clone());
        }
        let preview = ctx.preview;
        let r = crate::jobs::generate(&a, &ctx.app.engine, &op, req, |p| match p {
            crate::jobs::Progress::Stage(s) => ctx.event(json!({"event": "stage", "stage": s})),
            crate::jobs::Progress::Step { step, total, ms, preview: pv } => {
                let mut e = json!({"event": "step", "step": step, "total": total, "ms": ms});
                if let (true, Some(png)) = (preview, pv) {
                    e["preview"] = json!(format!("data:image/png;base64,{}", base64::engine::general_purpose::STANDARD.encode(png)));
                }
                ctx.event(e);
            }
        })
        .await;
        if let Some(r) = ctx.app.graph.running.lock().unwrap().get_mut(ctx.job) {
            r.1 = None;
        }
        let o = r?;
        if o.mime.starts_with("video/") {
            out.push(Item::Video(Arc::new(o)));
        } else {
            let img = tokio::task::spawn_blocking(move || image::load_from_memory(&o.bytes).map(|i| i.to_rgba8())).await??;
            out.push(Item::Image(Arc::new(img)));
        }
    }
    Ok(vec![out])
}

// ------------------------------------------------------------------ VAE

/// The latent format a family samples in ("" for the families the engine runs whole).
fn family_format(fam: &str) -> &'static str {
    match fam {
        "moss" => "flux2",
        "qwen" => "qwen",
        "krea" => "krea",
        "ideogram" => "ideogram",
        "h3" => "h3",
        "h3v" => "h3av",
        _ => "",
    }
}

/// The family a latent format is made for, and the family of the VAE that encodes / decodes it.
fn format_family(format: &str) -> &'static str {
    match format {
        "flux2" => "moss",
        "qwen" => "qwen",
        "krea" => "krea",
        "ideogram" => "ideogram",
        "h3" => "h3",
        "h3av" => "h3v",
        _ => "",
    }
}

fn format_vae(format: &str) -> &'static str {
    models::vae_family_for(format_family(format))
}

/// Pixels per latent token.
fn token_px(format: &str) -> u32 {
    if matches!(format, "h3" | "h3av") { 32 } else { 16 }
}

/// Which VAE a file is (the family whose VAE it is), if the engine encodes / decodes it on its own.
fn vae_kind(path: &Path) -> Result<&'static str> {
    Ok(match models::family("vae", path) {
        k @ ("moss" | "qwen" | "krea" | "h3" | "h3v") => k,
        "" => bail!("{} is not a VAE this backend knows", path.display()),
        other => bail!("{}'s VAE does not encode / decode on its own (its own node uses it)", instance::family_name(other)),
    })
}

/// A VAE item's file: the one named, else the first VAE of `family` (else the first the engine can use alone).
fn vae_path(ctx: &Ctx<'_>, v: &FileItem, family: &str) -> Result<PathBuf> {
    if let Some(p) = &v.path {
        return Ok(p.clone());
    }
    if family.is_empty() {
        let dirs = ctx.app.inst().dirs();
        return dirs.first("vae", |p| vae_kind(p).is_ok_and(|k| !matches!(k, "h3" | "h3v"))).map(|f| f.1).ok_or_else(|| anyhow!("Load VAE has no VAE chosen"));
    }
    first_of(ctx, "vae", family).ok_or_else(|| anyhow!("no VAE for {} in the model folders", instance::family_name(family)))
}

/// The first file of a family among a kind's files (a diffusion model also among the upscale models).
fn first_of(ctx: &Ctx<'_>, kind: &str, family: &str) -> Option<PathBuf> {
    let dirs = ctx.app.inst().dirs();
    let kinds: &[&str] = if kind == "diffusion_models" { &["diffusion_models", "upscale_models"] } else { std::slice::from_ref(&kind) };
    kinds.iter().flat_map(|k| dirs.entries(k)).map(|(_, d, n)| d.join(n)).find(|p| models::family(kind, p) == family)
}

/// VAE Encode: the picture (whole 16-pixel tokens: its middle, as ComfyUI crops to whole latent cells), encoded later.
async fn pixels_latent(vae: &Arc<FileItem>, img: &Arc<RgbaImage>) -> Result<Arc<LatentItem>> {
    let (w, h) = (img.width() / 16 * 16, img.height() / 16 * 16);
    if w < 16 || h < 16 {
        bail!("picture too small ({}x{})", img.width(), img.height());
    }
    let src = img.clone();
    let pixels = tokio::task::spawn_blocking(move || {
        if (w, h) == (src.width(), src.height()) { (*src).clone() } else { image::imageops::crop_imm(&*src, (src.width() - w) / 2, (src.height() - h) / 2, w, h).to_image() }
    })
    .await?;
    Ok(Arc::new(LatentItem { src: LatentSrc::Pixels(vae.clone()), format: "", w, h, pixels: Some(Arc::new(pixels)), mask: None, composite: None, resize_to: None, snap: None, seconds: None, batch: 0 }))
}

/// A picture's latent value in a format.
async fn encode_pixels(ctx: &Ctx<'_>, vae: &Path, img: &Arc<RgbaImage>, format: &str) -> Result<Arc<EVal>> {
    let (w, h) = (img.width(), img.height());
    let (src, file) = (img.clone(), ctx.file("enc.rgba"));
    let f2 = file.clone();
    tokio::task::spawn_blocking(move || images::write_raw(&f2, &src)).await??;
    let vid = ctx.new_id("lat");
    ctx.engine(json!({"cmd": "vae_encode", "format": format, "vae": vae, "image": {"path": file, "w": w, "h": h}, "value": vid})).await?;
    Ok(ctx.eval(vid))
}

/// A latent as a value in `format` (a VAE-encoded picture is encoded now, the model's way).
async fn latent_in(ctx: &Ctx<'_>, l: &LatentItem, format: &'static str) -> Result<Arc<EVal>> {
    let name = |f: &str| instance::family_name(format_family(f));
    match &l.src {
        LatentSrc::Empty => bail!("the empty latent has not been sampled"),
        LatentSrc::Value(v) if l.format == format => Ok(v.clone()),
        LatentSrc::Value(v) => {
            // the same VAE's latent, packed another way (MOSS-Image <-> Ideogram): converted in the engine
            if format_vae(l.format) != format_vae(format) {
                bail!("this latent was sampled by {} and {} cannot use it: VAE Decode it to a picture, then VAE Encode that", name(l.format), name(format));
            }
            let vae = first_of(ctx, "vae", format_vae(format)).ok_or_else(|| anyhow!("no VAE for {} in the model folders", name(format)))?;
            let vid = ctx.new_id("lat");
            ctx.engine(json!({"cmd": "latent_convert", "latent": {"value": v.id}, "format": format, "vae": vae, "value": vid})).await?;
            Ok(ctx.eval(vid))
        }
        LatentSrc::Pixels(vae) => {
            let path = vae_path(ctx, vae, format_vae(format))?;
            if vae_kind(&path)? != format_vae(format) {
                bail!("the VAE of VAE Encode is not the one {} uses", name(format));
            }
            encode_pixels(ctx, &path, l.pixels.as_ref().ok_or_else(|| anyhow!("the latent has no picture"))?, format).await
        }
    }
}

async fn vae_decode(ctx: &Ctx<'_>, vae: &FileItem, l: &LatentItem) -> Result<RgbaImage> {
    let (format, v) = match &l.src {
        LatentSrc::Empty => bail!("the empty latent has not been sampled: put a Sampler in between"),
        LatentSrc::Value(v) => (l.format, v.clone()),
        LatentSrc::Pixels(f) => {
            // (straight from VAE Encode: through the VAE and back, in its own format)
            let p = vae_path(ctx, f, "")?;
            let format = match vae_kind(&p)? {
                "moss" => "flux2",
                "h3" | "h3v" => bail!("MiniMax H3's VAE only decodes"),
                k => k,
            };
            (format, encode_pixels(ctx, &p, l.pixels.as_ref().ok_or_else(|| anyhow!("the latent has no picture"))?, format).await?)
        }
    };
    let path = vae_path(ctx, vae, format_vae(format))?;
    if vae_kind(&path)? != format_vae(format) {
        bail!("this latent needs the VAE of {} to decode", instance::family_name(format_vae(format)));
    }
    let prec = precision(format_family(format), &[&vae.precision])?;
    let out = ctx.file("dec.rgba");
    ctx.engine(json!({"cmd": "vae_decode", "format": format, "vae": path, "precision": prec, "latent": {"value": v.id}, "output": out})).await?;
    let (w, h, comp, to, snap) = (l.w, l.h, l.composite.clone(), l.resize_to, l.snap.clone());
    tokio::task::spawn_blocking(move || -> Result<RgbaImage> {
        let mut img = images::read_raw(&out, w, h)?;
        let _ = std::fs::remove_file(&out);
        if let Some((tw, th)) = to.filter(|&t| t != (w, h)) {
            img = if snap.is_some() { images::resize_bicubic(&img, tw, th) } else { images::resize(&img, tw, th) };
        }
        if let Some((reference, true)) = &snap {
            if (reference.width(), reference.height()) == (img.width(), img.height()) {
                img = images::ideogram_snapback(&img, reference);
            }
        }
        if let Some((orig, m)) = comp {
            if (orig.width(), orig.height()) == (img.width(), img.height()) {
                images::composite(&mut img, &orig, &m);
            }
        }
        Ok(img)
    })
    .await?
}

/// MiniMax H3 audio-video latents: the frames through the video VAE and the sound through the audio VAE (the one wired,
/// else the first in the model directories; none: a silent clip), muxed into an MP4 as the whole-pipeline job.
async fn av_decode(ctx: &Ctx<'_>, vae: &FileItem, audio: Option<&FileItem>, l: &LatentItem) -> Result<Output> {
    let LatentSrc::Value(v) = &l.src else { bail!("the empty latent has not been sampled: put a Sampler in between") };
    let path = vae_path(ctx, vae, "h3v")?;
    if vae_kind(&path)? != "h3v" {
        bail!("this latent needs the VAE of {} to decode", instance::family_name("h3v"));
    }
    let avae = match audio {
        Some(f) => {
            let p = f.path.clone().or_else(|| first_of(ctx, "vae", "h3a")).ok_or_else(|| anyhow!("no H3 audio VAE in the model folders"))?;
            if models::family("vae", &p) != "h3a" {
                bail!("{} is not MiniMax H3's audio VAE", p.display());
            }
            Some(p)
        }
        None => first_of(ctx, "vae", "h3a"),
    };
    let prec = precision("h3v", &[&vae.precision])?;
    let (rgb, f32s) = (ctx.file("av.rgb"), ctx.file("av.f32"));
    let mut cmd = json!({"cmd": "vae_decode", "format": "h3av", "vae": path, "precision": prec, "latent": {"value": v.id}, "output": rgb});
    if let Some(a) = &avae {
        cmd["audio_vae"] = json!(a);
        cmd["output_audio"] = json!(f32s);
    }
    let done = ctx.engine(cmd).await?;
    let (w, h) = (done["width"].as_u64().unwrap_or(l.w as u64) as u32, done["height"].as_u64().unwrap_or(l.h as u64) as u32);
    let frames = done["frames"].as_u64().unwrap_or(0);
    let audio_in = (done["audio_samples"].as_u64().unwrap_or(0) > 0).then_some((f32s.as_path(), done["sample_rate"].as_u64().unwrap_or(32000)));
    let params = json!({"video": true, "width": w, "height": h, "frames": frames, "fps": 24, "seconds": frames as f64 / 24.0});
    let bytes = crate::jobs::mux_video(&rgb, audio_in, &ctx.file("av.mp4"), w, h, frames, false, &params).await?;
    for f in [&rgb, &f32s] {
        let _ = tokio::fs::remove_file(f).await;
    }
    Ok(Output { bytes, mime: "video/mp4", width: w, height: h, seed: 0, timings: done["timings"].clone(), params })
}

// ------------------------------------------------------------------ MOSS-Image

/// The family defaults of a model (the instance's over the family's).
fn defaults(family: &str, dit: &str) -> Value {
    let mut inst = crate::instance::Instance::default();
    inst.models.dit = dit.to_owned();
    instance::effective_defaults(&inst, family)
}

fn param(d: &Value, k: &str) -> Option<f64> {
    d["params"].get(k).and_then(|v| v.as_f64())
}

fn te_path(ctx: &Ctx<'_>, te: &FileItem, family: &str) -> Result<PathBuf> {
    if let Some(p) = &te.path {
        let caps = models::te_caps(p);
        if !models::te_fits(family, &caps) {
            bail!("text encoder {} is not the one {} uses", p.display(), instance::family_name(family));
        }
        return Ok(p.clone());
    }
    let dirs = ctx.app.inst().dirs();
    dirs.first("text_encoders", |p| models::te_fits(family, &models::te_caps(p)))
        .map(|f| f.1)
        .ok_or_else(|| anyhow!("no text encoder for {} in the model folders", instance::family_name(family)))
}

/// Precision for the engine: {"te": {...}, "vision": ..., "dit": ...} of the family's default with `over` on top
/// (`over` may also be the front end's flat {"dit.w": "int8", "attn": "int8"}).
fn precision(family: &str, over: &[&Value]) -> Result<Value> {
    let mut p = crate::precision::Precision::default_for(family);
    for v in over {
        if let Some(nested) = nested_precision(&[v]) {
            p.overlay(&nested)?;
        }
    }
    p.check()?;
    Ok(p.engine())
}

async fn moss_encode(ctx: &Ctx<'_>, ins: &Inputs<'_>) -> Result<Vec<Vec<Item>>> {
    let clip = ins.one("te", "a text encoder", |i| if let Item::Clip(c) = i { Some(c.clone()) } else { None })?;
    let te = te_path(ctx, &clip, "moss")?;
    let d = defaults("moss", "");
    let prompter = ctx.app.graph.prompter(&ctx.app.inst().tokenizer_qwen35())?;
    let fmt = match ins.str_("edit_format").as_str() {
        "" | "默认" => d["params"]["edit_format"].as_str().unwrap_or("moss_edit").to_owned(),
        f => f.to_owned(),
    };
    if !["moss_edit", "aitk", "aitk_joint"].contains(&fmt.as_str()) {
        bail!("the edit format must be moss_edit, aitk or aitk_joint");
    }
    let aitk = fmt != "moss_edit";
    let image_strength = ins.f("image_strength").or(param(&d, "image_strength")).unwrap_or(1.0) as f32;
    // references image_1 … image_10 (each a list; one picture per item)
    let mut pics: Vec<Arc<RgbaImage>> = Vec::new();
    for k in 1..=10 {
        let l = ins.list(&format!("image_{k}"));
        if let Some(it) = l.first() {
            let Item::Image(im) = it else { bail!("image_{k} is connected to {}", it.kind()) };
            pics.push(im.clone());
        }
    }
    let vae = if ins.wired("vae") { Some(ins.one("vae", "VAE", |i| if let Item::Vae(v) = i { Some(v.clone()) } else { None })?) } else { None };
    let need_vae = !pics.is_empty() || ins.wired("color") || ins.wired("depth");
    let vae_file = match (&vae, need_vae) {
        (Some(v), true) => Some(vae_path(ctx, v, "moss")?),
        (None, true) => bail!("reference and control pictures go through a VAE: connect \"VAE\""),
        _ => None,
    };
    let (ref_max_edge, ref_max_px, te_px) = (
        param(&d, "ref_max_edge").unwrap_or(1024.0) as u32,
        param(&d, "ref_max_pixels").unwrap_or(1048576.0),
        param(&d, "te_image_pixels").unwrap_or(147456.0),
    );
    let mut refs = Vec::new();
    let mut te_files: Vec<(PathBuf, u32, u32)> = Vec::new();
    for im in &pics {
        let (iw, ih) = (im.width() as f64, im.height() as f64);
        let (rw, rh) = if aitk {
            let budget = ref_max_px.max(256.0 * 256.0);
            let (nw, nh) = if iw * ih > budget { let k = (budget / (iw * ih)).sqrt(); (iw * k, ih * k) } else { (iw, ih) };
            (((nw / 16.0).round() as u32).max(1) * 16, ((nh / 16.0).round() as u32).max(1) * 16)
        } else {
            let limit = (ref_max_edge.max(16) / 16 * 16) as f64;
            let k = (limit / iw.max(ih)).min(1.0);
            let al = |v: f64| (((v * k / 16.0 + 0.5).floor() as u32) * 16).clamp(16, limit as u32);
            (al(iw), al(ih))
        };
        let (src, file) = (im.clone(), ctx.file("ref.rgba"));
        let f2 = file.clone();
        tokio::task::spawn_blocking(move || images::write_raw(&f2, &images::resize(&src, rw, rh))).await??;
        let vid = ctx.new_id("ref");
        ctx.engine(json!({"cmd": "vae_encode", "format": "flux2", "vae": vae_file.as_ref().unwrap(), "image": {"path": file, "w": rw, "h": rh}, "value": vid}))
            .await?;
        refs.push((ctx.eval(vid), rw, rh));
        if aitk && image_strength > 0.0 {
            let budget = te_px.max(32.0 * 32.0);
            let k = (budget / (iw * ih)).sqrt().min(1.0);
            let tw = (((iw * k).round() / 32.0).round() as u32).max(1) * 32;
            let th = (((ih * k).round() / 32.0).round() as u32).max(1) * 32;
            let (src, file) = (im.clone(), ctx.file("te.rgba"));
            let f2 = file.clone();
            tokio::task::spawn_blocking(move || images::write_raw(&f2, &images::resize_bicubic(&src, tw, th))).await??;
            te_files.push((file, tw, th));
        }
    }
    let te_sizes: Vec<(u32, u32)> = te_files.iter().map(|f| (f.1, f.2)).collect();
    let ref_mode = if refs.is_empty() { "none" } else { match fmt.as_str() { "aitk" => "isolated", "aitk_joint" => "in_sequence", _ => "isolated_text_start" } };
    let control = if ins.wired("color") || ins.wired("depth") {
        let pic = |name: &str| -> Result<Option<Arc<RgbaImage>>> {
            match ins.list(name).first() {
                Some(Item::Image(im)) => Ok(Some(im.clone())),
                Some(o) => bail!("\"{name}\" is connected to {}", o.kind()),
                None => Ok(None),
            }
        };
        Some((pic("color")?, pic("depth")?))
    } else {
        None
    };
    let prec = precision("moss", &[&clip.precision])?;
    let te_json: Vec<Value> = te_files.iter().map(|(p, w, h)| json!({"path": p, "w": w, "h": h})).collect();
    let layout: Vec<crate::jobs::LayoutBox> = ins.lit("layout").and_then(|v| serde_json::from_value(v.clone()).ok()).unwrap_or_default();
    let meta = ins.str_("layout_meta");
    // one conditioning per prompt (the prompt input may carry a list)
    let encode = |text: String| {
        let te = te.clone();
        let te_json = te_json.clone();
        let prec = prec.clone();
        let te_sizes = te_sizes.clone();
        let prompter = prompter.clone();
        async move {
            let tokens = prompter.moss_tokens(&text, &te_sizes)?;
            let vid = ctx.new_id("txt");
            ctx.engine(json!({"cmd": "text", "family": "moss", "te": te, "precision": prec, "tokens": tokens, "te_images": te_json, "value": vid})).await?;
            anyhow::Ok(ctx.eval(vid))
        }
    };
    let mut pos = Vec::new();
    let mut neg = Vec::new();
    let make = |text: Option<Arc<EVal>>, layout_text: Option<LayoutText>| -> Arc<CondItem> {
        Arc::new(CondItem {
            family: "moss",
            text,
            layout: layout_text,
            refs: refs.clone(),
            pictures: pics.clone(),
            snapback: false,
            ref_mode: ref_mode.to_owned(),
            image_strength,
            control: control.as_ref().map(|(c, dp)| Control {
                color: c.clone(),
                depth: dp.clone(),
                strength: ins.f("control_strength").or(param(&d, "control_strength")).unwrap_or(1.0) as f32,
                start: ins.f("control_start").or(param(&d, "control_start")).unwrap_or(0.0) as f32,
                end: ins.f("control_end").or(param(&d, "control_end")).unwrap_or(1.0) as f32,
                vae: vae_file.clone().unwrap_or_default(),
            }),
            lazy: None,
        })
    };
    for p in ins.texts("prompt") {
        if layout.iter().any(|b| b.x1 > b.x0 && b.y1 > b.y0) {
            let lt = LayoutText { prompt: p.clone(), meta: meta.clone(), boxes: layout.clone(), te: te.clone(), precision: prec.clone(), te_images: te_files.clone() };
            pos.push(Item::Cond(make(None, Some(lt))));
        } else {
            let v = encode(p.clone()).await?;
            pos.push(Item::Cond(make(Some(v), None)));
        }
    }
    // (the negative only when something takes it)
    if ins.uses(1) {
        for p in ins.texts("negative") {
            let v = encode(p.clone()).await?;
            neg.push(Item::Cond(make(Some(v), None)));
        }
    }
    Ok(vec![pos, neg])
}

// ------------------------------------------------------------------ Qwen-Image, Krea 2, Ideogram 4.6, MiniMax H3

/// The pictures on image_1 … image_n (the first item of each).
fn ref_pictures(ins: &Inputs<'_>, n: usize) -> Result<Vec<Arc<RgbaImage>>> {
    let mut pics = Vec::new();
    for k in 1..=n {
        if let Some(it) = ins.list(&format!("image_{k}")).first() {
            let Item::Image(im) = it else { bail!("image_{k} is connected to {}", it.kind()) };
            pics.push(im.clone());
        }
    }
    Ok(pics)
}

/// Qwen-Image / Krea 2 / Ideogram / H3 encoders: the prompts' conditionings (and the references', through the text
/// encoder for Qwen-Image and the VAE), each family as its official pipeline prepares them.
async fn encode(ctx: &Ctx<'_>, fam: &'static str, ins: &Inputs<'_>) -> Result<Vec<Vec<Item>>> {
    let clip = ins.one("te", "a text encoder", |i| if let Item::Clip(c) = i { Some(c.clone()) } else { None })?;
    let te = te_path(ctx, &clip, fam)?;
    let d = defaults(fam, "");
    let prompter = ctx.app.graph.prompter(&ctx.app.inst().tokenizer_qwen3vl())?;
    let prec = precision(fam, &[&clip.precision])?;
    let pics = match fam {
        "qwen" => ref_pictures(ins, 16)?,
        "ideogram" => ref_pictures(ins, 4)?,
        _ => {
            if !ref_pictures(ins, 100)?.is_empty() {
                bail!("{} takes no reference pictures here", instance::family_name(fam));
            }
            Vec::new()
        }
    };
    // (Qwen-Image: references at about resolution² pixels; 0: each at its own size, whole 32-pixel cells)
    let resolution = ins.f("resolution").unwrap_or_else(|| d["resolution"].as_f64().unwrap_or(1024.0));
    let vae_file = if pics.is_empty() {
        None
    } else {
        let v = if ins.wired("vae") { ins.one("vae", "VAE", |i| if let Item::Vae(v) = i { Some(v.clone()) } else { None })? } else { bail!("reference pictures go through a VAE: connect \"VAE\"") };
        let p = vae_path(ctx, &v, models::vae_family_for(fam))?;
        if vae_kind(&p)? != models::vae_family_for(fam) {
            bail!("{} is not the VAE {} uses", p.display(), instance::family_name(fam));
        }
        Some(p)
    };
    // references: Qwen-Image at the generation area (Lanczos), Ideogram snapped to its 32-pixel grid (bicubic,
    // alpha dropped); each VAE-encoded the model's way, Qwen-Image's also seen by the text encoder
    let mut refs = Vec::new();
    let mut te_files: Vec<Value> = Vec::new();
    let mut ntok = 0u64;
    for (i, im) in pics.iter().enumerate() {
        let (rw, rh) = if fam == "qwen" {
            if resolution > 0.0 {
                images::calc_dims(resolution.powi(2), im.width() as f64 / im.height() as f64)
            } else {
                let r = |v: u32| ((v as f64 / 32.0).round() as u32 * 32).max(32);
                (r(im.width()), r(im.height()))
            }
        } else {
            let (rw, rh) = crate::jobs::ideogram_snap(im.width(), im.height());
            crate::jobs::ideogram_size_ok(&format!("image_{} ({}x{})", i + 1, im.width(), im.height()), rw, rh)?;
            ntok += (rw / 32) as u64 * (rh / 32) as u64;
            (rw, rh)
        };
        let (src, file) = (im.clone(), ctx.file("ref.rgba"));
        let f2 = file.clone();
        let bicubic = fam == "ideogram";
        tokio::task::spawn_blocking(move || {
            let r = if bicubic { images::resize_bicubic(&images::opaque(&src), rw, rh) } else { images::resize(&src, rw, rh) };
            images::write_raw(&f2, &r)
        })
        .await??;
        let vid = ctx.new_id("ref");
        ctx.engine(json!({"cmd": "vae_encode", "format": family_format(fam), "vae": vae_file.as_ref().unwrap(), "image": {"path": file, "w": rw, "h": rh}, "value": vid}))
            .await?;
        refs.push((ctx.eval(vid), rw, rh));
        if fam == "qwen" {
            te_files.push(json!({"path": file, "w": rw, "h": rh}));
        }
    }
    if ntok > 20480 {
        bail!("the reference pictures are {ntok} tokens; Ideogram 4.6 takes at most 20480");
    }
    let sizes: Vec<(u32, u32)> = refs.iter().map(|r| (r.1, r.2)).collect();
    let has_refs = !refs.is_empty();
    let text = |prompt: String| {
        let (te, prec, prompter, te_files, sizes) = (te.clone(), prec.clone(), prompter.clone(), te_files.clone(), sizes.clone());
        async move {
            let mut cmd = json!({"cmd": "text", "family": fam, "te": te, "precision": prec});
            match fam {
                "qwen" => {
                    let (tokens, drop) = prompter.te_tokens(&prompt, &sizes)?;
                    cmd["tokens"] = json!(tokens);
                    cmd["drop"] = json!(drop);
                    cmd["te_images"] = json!(te_files);
                }
                "krea" => {
                    let (tokens, drop) = prompter.krea_tokens(&prompt)?;
                    cmd["tokens"] = json!(tokens);
                    cmd["drop"] = json!(drop);
                }
                "ideogram" => cmd["tokens"] = json!(prompter.ideogram_tokens(&prompt, has_refs)?),
                _ => {
                    let mut t = prompter.encode(&prompt)?;
                    t.truncate(4096);
                    if t.is_empty() {
                        bail!("the prompt is empty");
                    }
                    cmd["tokens"] = json!(t);
                }
            }
            let vid = ctx.new_id("txt");
            cmd["value"] = json!(vid);
            ctx.engine(cmd).await?;
            anyhow::Ok(ctx.eval(vid))
        }
    };
    let snapback = fam == "ideogram" && ins.b("snapback", true);
    let make = |t: Arc<EVal>| {
        Item::Cond(Arc::new(CondItem {
            family: fam,
            text: Some(t),
            layout: None,
            refs: refs.clone(),
            pictures: pics.clone(),
            snapback,
            ref_mode: String::new(),
            image_strength: 1.0,
            control: None,
            lazy: None,
        }))
    };
    let mut pos = Vec::new();
    for p in ins.texts("prompt") {
        pos.push(make(text(p).await?));
    }
    let mut neg = Vec::new();
    if matches!(fam, "qwen" | "krea") && ins.uses(1) {
        for p in ins.texts("negative") {
            neg.push(make(text(p).await?));
        }
    }
    // the latent to sample in (TextEncodeQwenImage21's, MiniMaxH3ImageConditioning's): the references' size as the
    // sampler would take it, else the size asked for
    let mut lat = Vec::new();
    if ins.uses(2) {
        let mut dd = d.clone();
        dd["resolution"] = json!(resolution);
        let l = if !pics.is_empty() {
            ref_latent(fam, &pics, snapback, &dd)?
        } else {
            let side = if fam == "h3" { 2048.0 } else if resolution > 0.0 { resolution } else { 1024.0 };
            let (w, h) = (ins.f("width").filter(|v| *v > 0.0).unwrap_or(side) as u32, ins.f("height").filter(|v| *v > 0.0).unwrap_or(side) as u32);
            LatentItem { src: LatentSrc::Empty, format: "", w, h, pixels: None, mask: None, composite: None, resize_to: None, snap: None, seconds: None, batch: 0 }
        };
        lat.push(Item::Latent(Arc::new(l)));
    }
    Ok(vec![pos, neg, lat])
}

/// A prompt alone in a family's way (as its encoder node does with no reference pictures), once per family.
async fn lazy_text(ctx: &Ctx<'_>, lt: &LazyText, fam: &'static str) -> Result<Arc<EVal>> {
    let fam = if fam == "h3v" { "h3" } else { fam };
    if let Some(v) = lt.memo.lock().unwrap().get(fam) {
        return Ok(v.clone());
    }
    let te = te_path(ctx, &lt.te, fam)?;
    let prec = precision(fam, &[&lt.te.precision])?;
    let mut cmd = json!({"cmd": "text", "family": fam, "te": te, "precision": prec});
    match fam {
        "moss" => {
            let prompter = ctx.app.graph.prompter(&ctx.app.inst().tokenizer_qwen35())?;
            cmd["tokens"] = json!(prompter.moss_tokens(&lt.prompt, &[])?);
            cmd["te_images"] = json!([]);
        }
        _ => {
            let prompter = ctx.app.graph.prompter(&ctx.app.inst().tokenizer_qwen3vl())?;
            match fam {
                "qwen" => {
                    let (tokens, drop) = prompter.te_tokens(&lt.prompt, &[])?;
                    cmd["tokens"] = json!(tokens);
                    cmd["drop"] = json!(drop);
                    cmd["te_images"] = json!([]);
                }
                "krea" => {
                    let (tokens, drop) = prompter.krea_tokens(&lt.prompt)?;
                    cmd["tokens"] = json!(tokens);
                    cmd["drop"] = json!(drop);
                }
                "ideogram" => cmd["tokens"] = json!(prompter.ideogram_tokens(&lt.prompt, false)?),
                "h3" => {
                    let mut t = prompter.encode(&lt.prompt)?;
                    t.truncate(4096);
                    if t.is_empty() {
                        bail!("the prompt is empty");
                    }
                    cmd["tokens"] = json!(t);
                }
                f => bail!("{} takes no text conditioning", instance::family_name(f)),
            }
        }
    }
    let vid = ctx.new_id("txt");
    cmd["value"] = json!(vid);
    ctx.engine(cmd).await?;
    let v = ctx.eval(vid);
    lt.memo.lock().unwrap().insert(fam, v.clone());
    Ok(v)
}

/// The text value of a conditioning, at a latent size (a layout prompt is written for it and encoded now; a prompt
/// alone in the sampler's family's way).
async fn cond_text(ctx: &Ctx<'_>, c: &CondItem, w: u32, h: u32, fam: &'static str) -> Result<Arc<EVal>> {
    if let Some(t) = &c.text {
        return Ok(t.clone());
    }
    if let Some(lt) = &c.lazy {
        return lazy_text(ctx, lt, fam).await;
    }
    let lt = c.layout.as_ref().ok_or_else(|| anyhow!("the conditioning has no text"))?;
    let prompter = ctx.app.graph.prompter(&ctx.app.inst().tokenizer_qwen35())?;
    let text = crate::jobs::moss_layout_prompt(&lt.prompt, &lt.meta, &lt.boxes, w, h);
    let sizes: Vec<(u32, u32)> = lt.te_images.iter().map(|f| (f.1, f.2)).collect();
    let tokens = prompter.moss_tokens(&text, &sizes)?;
    let te_json: Vec<Value> = lt.te_images.iter().map(|(p, w, h)| json!({"path": p, "w": w, "h": h})).collect();
    let vid = ctx.new_id("txt");
    ctx.engine(json!({"cmd": "text", "family": "moss", "te": lt.te, "precision": lt.precision, "tokens": tokens, "te_images": te_json, "value": vid})).await?;
    Ok(ctx.eval(vid))
}

// ------------------------------------------------------------------ sampler

/// A sampler with no latent: noise at the size the family's edit takes from its references when none is given, as
/// the whole-pipeline job (MOSS-Image / Qwen-Image: the last reference's aspect at the generation area; Ideogram: the
/// first reference's snapped size, back at its exact size when decoded, the unchanged pixels restored if asked).
fn ref_latent(fam: &str, pictures: &[Arc<RgbaImage>], snapback: bool, d: &Value) -> Result<LatentItem> {
    let (Some(first), Some(last)) = (pictures.first(), pictures.last()) else { bail!("\"Latent\" is not connected (and there is no reference picture to take the size from)") };
    let empty = |w, h| LatentItem { src: LatentSrc::Empty, format: "", w, h, pixels: None, mask: None, composite: None, resize_to: None, snap: None, seconds: None, batch: 0 };
    Ok(match fam {
        "ideogram" => {
            let (rw, rh) = crate::jobs::ideogram_snap(first.width(), first.height());
            LatentItem { resize_to: Some((first.width(), first.height())), snap: Some((Arc::new(images::opaque(first)), snapback)), ..empty(rw / 16 * 16, rh / 16 * 16) }
        }
        _ => {
            let res = d["resolution"].as_f64().unwrap_or(1024.0);
            let (w, h) = if res > 0.0 {
                images::calc_dims(res.powi(2), last.width() as f64 / last.height() as f64)
            } else {
                let r = |v: u32| ((v as f64 / 32.0).round() as u32 * 32).max(32);
                (r(last.width()), r(last.height()))
            };
            empty(w, h)
        }
    })
}

async fn sample(ctx: &Ctx<'_>, ins: &Inputs<'_>) -> Result<Vec<Vec<Item>>> {
    let model = ins.one("model", "a model", |i| if let Item::Model(m) = i { Some(m.clone()) } else { None })?;
    let fam = model.family;
    let format = family_format(fam);
    if format.is_empty() {
        bail!("{} does not go through a Sampler: use its own node", instance::family_name(fam));
    }
    let mut d = defaults(fam, &model.path.to_string_lossy());
    if let Some(o) = model.params.as_object() {
        for (k, v) in o {
            d["params"][k] = v.clone();
        }
    }
    let pos = ins.list("positive");
    let neg = ins.list("negative");
    let lat = ins.list("latent");
    if pos.is_empty() {
        bail!("\"positive\" is not connected");
    }
    let num = |k: &str, dv: f64| ins.f(k).or(d.get(k).and_then(|v| v.as_f64())).unwrap_or(dv);
    let steps = num("steps", 30.0).clamp(1.0, 1000.0) as u32;
    let cfg = num("cfg", 1.0) as f32;
    let eta = num("eta", 1.0) as f32;
    let denoise = num("denoise", 1.0) as f32;
    if !(denoise > 0.0 && denoise <= 1.0) {
        bail!("denoise must be in (0, 1]");
    }
    // guidance: MOSS-Image at any cfg but 1, Qwen-Image / Krea 2 above 1; Ideogram and H3 have none
    let use_cfg = match fam {
        "moss" => (cfg - 1.0).abs() > 1e-6,
        "qwen" | "krea" => cfg > 1.0,
        _ => false,
    };
    let sampled = instance::sampled_family(fam);
    let sampler = Some(ins.str_("sampler")).filter(|s| !s.is_empty() && s != "默认").unwrap_or_else(|| d["sampler"].as_str().unwrap_or("euler").to_owned());
    let scheduler = Some(ins.str_("scheduler")).filter(|s| !s.is_empty() && s != "默认").unwrap_or_else(|| d["scheduler"].as_str().unwrap_or("flowmatch").to_owned());
    let sigmas: Option<Vec<f32>> = {
        let s = ins.str_("sigmas");
        let v: Vec<f32> = s.split(|c: char| c == ',' || c.is_whitespace()).filter_map(|t| t.trim().parse().ok()).collect();
        if v.is_empty() || !sampled { None } else { Some(v) }
    };
    if sampled {
        if !["euler", "euler_ancestral", "heun", "dpmpp_2m", "lcm"].contains(&sampler.as_str()) {
            bail!("no sampler {sampler}");
        }
        if sigmas.is_none() && !instance::schedulers(fam).contains(&scheduler.as_str()) {
            bail!("no scheduler {scheduler}");
        }
    }
    let count = ins.f("count").unwrap_or(1.0).clamp(1.0, 64.0) as u64;
    let seed0 = ins.f("seed").unwrap_or(0.0).max(0.0) as u64;
    let prec = precision(fam, &[&d["precision"], &model.precision])?;
    let mut accel = crate::accel::Accel::from_default(d.get("accel"))?;
    if !model.accel.is_null() {
        accel.overlay(&model.accel)?;
    }
    accel.check()?;
    accel.check_blocks(model.blocks)?;
    let accel_json = accel.engine(fam, use_cfg);
    let loras: Vec<Value> = model.loras.iter().map(|(p, s)| json!({"path": p, "strength": s})).collect();
    let has_control_lora = model.loras.iter().any(|(p, s)| *s != 0.0 && models::classify(p).kind == "control");
    let px = token_px(format);
    let n = pos.len().max(lat.len()).max(if use_cfg { neg.len() } else { 0 });
    // Every latent's job is made first, then they go to the engine as one command, their steps stacked (engine.h
    // samples); the values they read (conditionings, init latents) live until it is done.
    let (mut jobs, mut made, mut keep) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..n {
        let Some(Item::Cond(pc)) = at(&pos, i) else { bail!("\"positive\" is connected to the wrong type") };
        let l = match at(&lat, i) {
            Some(Item::Latent(l)) => l,
            Some(o) => bail!("\"Latent\" is connected to {}", o.kind()),
            None => Arc::new(ref_latent(fam, &pc.pictures, pc.snapback, &d)?),
        };
        let nc = if use_cfg {
            match at(&neg, i) {
                Some(Item::Cond(c)) => Some(c),
                Some(o) => bail!("\"negative\" is connected to {}", o.kind()),
                None => None,
            }
        } else {
            None
        };
        // (H3 audio-video takes H3's conditionings: the same text encoder)
        let cond_fam = if fam == "h3v" { "h3" } else { fam };
        // (a prompt alone fits any family)
        let fits = |c: &CondItem| c.lazy.is_some() || c.family == cond_fam;
        if !fits(&pc) || nc.as_ref().is_some_and(|c| !fits(c)) {
            let f = if fits(&pc) { nc.as_ref().unwrap().family } else { pc.family };
            bail!("the conditioning is from the {} encoder, the model is {}", instance::family_name(f), instance::family_name(fam));
        }
        if let Some(c) = &nc {
            // (the sampler takes the positive's references; a negative of another encoder must have as many, as large)
            if c.lazy.is_none() && c.refs.iter().map(|r| &r.0.id).ne(pc.refs.iter().map(|r| &r.0.id)) && c.refs.iter().map(|r| (r.1, r.2)).ne(pc.refs.iter().map(|r| (r.1, r.2))) {
                bail!("positive and negative need the same reference pictures");
            }
        }
        let (w, h) = (l.w / px * px, l.h / px * px);
        if !(64..=8192).contains(&w) || !(64..=8192).contains(&h) {
            bail!("size {w}x{h} is out of range (64 to 8192)");
        }
        if fam == "ideogram" {
            crate::jobs::ideogram_size_ok("Latent", w, h)?;
        }
        // MiniMax H3: canvases below min_area^2 generate larger at the same aspect ratio, resized back when decoded
        let (cw, ch) = if fam == "h3" {
            let min_area = (param(&d, "min_area").unwrap_or(2048.0).clamp(32.0, 4096.0)).powi(2);
            let scale = (min_area / (w as f64 * h as f64)).sqrt().max(1.0);
            let r32 = |v: f64| (((v / 32.0).round() as u32) * 32).max(32);
            (r32(w as f64 * scale), r32(h as f64 * scale))
        } else {
            (w, h)
        };
        let text = cond_text(ctx, &pc, w, h, fam).await?;
        let utext = match &nc {
            Some(c) => Some(cond_text(ctx, c, w, h, fam).await?),
            None => None,
        };
        let ref_values: Vec<Value> = pc.refs.iter().map(|r| json!({"value": r.0.id})).collect();
        let mut base = json!({
            "cmd": "sample", "model": fam,
            "models": {"dit": model.path, "loras": loras},
            "cond": {"value": text.id},
            "width": cw, "height": ch, "precision": prec,
        });
        if sampled {
            base["sampler"] = json!(sampler);
            base["scheduler"] = json!(scheduler);
            base["steps"] = json!(steps);
            base["eta"] = json!(eta);
        }
        match fam {
            "moss" => {
                base["images"] = json!(ref_values);
                // (a prompt alone: as the MOSS encoder with no reference pictures)
                if pc.lazy.is_some() {
                    base["ref_mode"] = json!("none");
                    base["image_strength"] = json!(param(&d, "image_strength").unwrap_or(1.0) as f32);
                } else {
                    base["ref_mode"] = json!(pc.ref_mode);
                    base["image_strength"] = json!(pc.image_strength);
                }
                base["cfg"] = json!(cfg);
                base["shift"] = json!(param(&d, "shift").unwrap_or(5.0));
                base["uncond_skip"] = d["params"]["uncond_skip"].clone();
                let slg: Vec<i64> = d["params"]["slg_layers"].as_array().map(|a| a.iter().filter_map(|v| v.as_i64()).collect()).unwrap_or_default();
                if !slg.is_empty() && param(&d, "slg_scale").unwrap_or(0.0) > 0.0 {
                    base["slg"] = json!({"layers": slg, "scale": param(&d, "slg_scale"), "start": param(&d, "slg_start"), "end": param(&d, "slg_end")});
                }
            }
            "qwen" => {
                base["images"] = json!(ref_values);
                base["cfg"] = json!(cfg);
                base["shift_terminal"] = json!(param(&d, "shift_terminal").unwrap_or(0.02));
                if let Some(mu) = param(&d, "mu") {
                    base["mu"] = json!(mu);
                }
            }
            "krea" => {
                base["cfg"] = json!(cfg);
                base["distilled"] = json!(match d["params"].get("distilled") {
                    Some(Value::Bool(b)) => *b,
                    _ => instance::krea_distilled_name(&model.path.to_string_lossy()),
                });
                if let Some(mu) = param(&d, "mu") {
                    base["mu"] = json!(mu);
                }
            }
            "ideogram" => {
                base["refs"] = json!(ref_values);
                base["mu"] = json!(param(&d, "mu").unwrap_or(1.25));
                base["std"] = json!(param(&d, "std").unwrap_or(2.25));
                base["alpha"] = json!(param(&d, "alpha").unwrap_or(0.25));
            }
            "h3v" => {
                // text-to-video+audio: frames from the length (24 fps, snapped up to 17n + 5), two shifted schedules
                let seconds = l.seconds.map(|v| v as f64).or(param(&d, "seconds")).unwrap_or(5.0).max(1.0).clamp(1.0, 20.0);
                let mut frames = (seconds * 24.0).round() as u32;
                while frames % 17 != 5 {
                    frames += 1;
                }
                base["model"] = json!("h3");
                base["models"] = json!({"dit": model.path});
                base["frames"] = json!(frames);
                base["steps"] = json!(steps.max(1));
                base["shift"] = json!(param(&d, "shift").unwrap_or(12.0));
                base["audio_shift"] = json!(param(&d, "audio_shift").unwrap_or(3.0));
            }
            _ => {
                base["models"] = json!({"dit": model.path});
            }
        }
        if let Some(u) = &utext {
            base["uncond"] = json!({"value": u.id});
        }
        if let Some(sg) = &sigmas {
            base["sigmas"] = json!(sg);
        }
        if !accel_json.is_null() {
            base["accel"] = accel_json.clone();
        }
        if let Some(c) = &pc.control {
            if !has_control_lora {
                bail!("colour / depth maps need MOSS's control LoRA in Load Model");
            }
            let mut cj = json!({"strength": c.strength, "start": c.start, "end": c.end});
            for (key, pic) in [("color", &c.color), ("depth", &c.depth)] {
                let Some(pic) = pic else { continue };
                // (the latent's size: colour regions nearest, depth Lanczos, as the whole-pipeline job)
                let (src, file, k2) = (pic.clone(), ctx.file(&format!("{key}.rgba")), key);
                let f2 = file.clone();
                tokio::task::spawn_blocking(move || {
                    let r = if k2 == "color" { images::resize_nearest(&src, w, h) } else { images::resize(&src, w, h) };
                    images::write_raw(&f2, &r)
                })
                .await??;
                cj[key] = json!({"path": file, "w": w, "h": h});
            }
            base["control"] = cj;
            base["models"]["vae"] = json!(c.vae);
        }
        keep.push(text.clone());
        keep.extend(utext.clone());
        if !matches!(l.src, LatentSrc::Empty) {
            if matches!(fam, "h3" | "h3v") {
                bail!("MiniMax H3 only draws from an empty latent");
            }
            if (l.w, l.h) != (w, h) {
                bail!("the latent is {}x{}, not a multiple of 16", l.w, l.h);
            }
            let v = latent_in(ctx, &l, format).await?;
            base["init"] = json!({"value": v.id});
            keep.push(v);
            base["denoise"] = json!(denoise);
            if let Some(m) = &l.mask {
                let file = ctx.file("mask.u8");
                tokio::fs::write(&file, m.as_slice()).await?;
                base["mask"] = json!({"path": file, "w": w / 16, "h": h / 16});
            }
        } else if l.mask.is_some() {
            bail!("a mask goes on the latent of a picture");
        }
        for k in 0..count {
            let mut job = base.clone();
            let vid = ctx.new_id("lat");
            job["seed"] = json!(seed0.wrapping_add(l.batch as u64).wrapping_add(k));
            job["output_value"] = json!(vid);
            if ctx.preview && sampled {
                job["preview_path"] = json!(ctx.file("preview"));
                job["preview_every"] = json!(1);
            }
            jobs.push(job);
            made.push((vid, l.clone(), (cw, ch), (w, h)));
        }
    }
    match jobs.len() {
        1 => ctx.engine(jobs.pop().unwrap()).await?,
        _ => ctx.engine(json!({"cmd": "samples", "jobs": jobs})).await?,
    };
    drop(keep);
    let out = made
        .into_iter()
        .map(|(vid, l, (cw, ch), (w, h))| {
            Item::Latent(Arc::new(LatentItem {
                src: LatentSrc::Value(ctx.eval(vid)),
                format,
                w: cw,
                h: ch,
                pixels: l.pixels.clone(),
                mask: l.mask.clone(),
                composite: l.composite.clone(),
                resize_to: if (cw, ch) != (w, h) { Some((w, h)) } else { l.resize_to },
                snap: l.snap.clone(),
                seconds: l.seconds,
                batch: l.batch,
            }))
        })
        .collect();
    Ok(vec![out])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn prompt(v: Value) -> Prompt {
        serde_json::from_value(v).unwrap()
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

    #[test]
    fn latent_formats_follow_the_families() {
        for fam in ["moss", "qwen", "krea", "ideogram", "h3", "h3v"] {
            let f = family_format(fam);
            assert_eq!(format_family(f), fam);
            assert_eq!(format_vae(f), models::vae_family_for(fam), "{fam}: its latents are its VAE's");
        }
        // the families the engine runs whole have no latents
        for fam in ["ksr", "vidu"] {
            assert_eq!(family_format(fam), "");
        }
        // MOSS-Image and Ideogram latents are one VAE's (converted), the others' are not
        assert_eq!(format_vae("flux2"), format_vae("ideogram"));
        assert_ne!(format_vae("qwen"), format_vae("krea"));
        assert_eq!((token_px("h3"), token_px("h3av")), (32, 32));
        assert_eq!(token_px("qwen"), 16);
    }

    #[test]
    fn flat_precision() {
        let p = precision("moss", &[&json!({"dit.w": "int8", "dit.a": "int8", "attn": "int8"})]).unwrap();
        assert_eq!(p["dit"]["w"], "int8");
        assert_eq!(p["dit"]["attn"], "int8");
    }
}
