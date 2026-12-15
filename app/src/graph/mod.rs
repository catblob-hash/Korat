//! A workflow (one tab of an instance): nodes, typed wires, the queue of runs. Generation is ComfyUI's (loaders → a
//! family's encoder → Sampler → VAE Decode, see `remote`): the generation nodes hand on pieces of the backend's graph, the
//! nodes that make pictures (or a video) send theirs to the backend, which runs it node by node. Local nodes work on
//! this machine. Slots carry lists (Image, Mask, Text, Video, Audio, Conditioning, Latent): a node works on each item.
//!
//! As in ComfyUI: a wire joins equal types only; Run queues the graph as it is at that moment (a snapshot of every
//! widget), seeds then move on by their control after generate; a run makes the nodes that lead to an output node in dependency
//! order, and a node whose widgets and inputs are what they were keeps its result. A decoder's jobs name the chain's
//! task and models themselves (the backend loads what each job names). One run at a time per instance (the backend is
//! one machine): a tab's queue waits while another tab of the instance runs.
//!
//! A Load Image's mask and an encoder's layout boxes are edited in a modal that reuses the page painters: [`open_editor`] swaps
//! the picture (or boxes) into that page's state, [`close_editor`] swaps them back. The loaders read a file of the
//! inputs folder, as ComfyUI's: what is uploaded, dropped or pasted is copied there and chosen.

mod defs;
mod expr;
mod file;
mod history;
mod items;
mod local;
mod more;
mod n_image;
mod n_media;
mod n_text;
pub mod remote;
mod run;

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use fluent::el::repaint;
use fluent::{Rect, rect};
use image::{GrayImage, RgbaImage};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::app::{App, InImage, Media, Paint};
use crate::conn;
use crate::form::{self, Dep, LayoutBox, Page, family_without_te};
use crate::imgops;
use crate::jobs;
use crate::pics::{self, Pic};

pub use defs::*;
pub use file::{add_chain, copy_items, delete_tab_file, is_clip, is_workflow, load_tab, paste_items, save, save_auto, tab_path, trash_tab_file, workflow_bytes};
pub use history::{History, mark_of, redo, settle, undo};
#[cfg(test)]
pub use history::history_start_for_tests;
pub use items::*;
pub use more::{icon as more_icon, lazy_ports, option_lines, picked_ports};
pub use run::{clear_queue, enqueue, node_spec, running_tab, stop};

// ---------------------------------------------------------------- what flows

/// Pixels: RGBA for an image, one byte a pixel for a mask (255 = masked, as ComfyUI's 1.0).
#[derive(Clone, Debug)]
pub struct Px {
    pub w: u32,
    pub h: u32,
    pub px: Arc<Vec<u8>>,
    pub hash: u64,
}

impl Px {
    fn of(w: u32, h: u32, px: Vec<u8>) -> Px {
        let mut hash = imgops::fnv64(&px);
        hash ^= ((w as u64) << 32 | h as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        Px { w, h, px: Arc::new(px), hash }
    }
    pub fn rgba(img: RgbaImage) -> Px {
        let (w, h) = img.dimensions();
        Px::of(w, h, img.into_raw())
    }
    pub fn gray(img: GrayImage) -> Px {
        let (w, h) = img.dimensions();
        Px::of(w, h, img.into_raw())
    }
    pub fn to_rgba(&self) -> RgbaImage {
        RgbaImage::from_raw(self.w, self.h, self.px.to_vec()).unwrap_or_else(|| RgbaImage::new(1, 1))
    }
    pub fn to_gray(&self) -> GrayImage {
        GrayImage::from_raw(self.w, self.h, self.px.to_vec()).unwrap_or_else(|| GrayImage::new(1, 1))
    }
}

/// The models a decoder's requests run on ("" = the first that fits, the backend picks), the LoRA files turned on and
/// the lossy acceleration (the request's `accel`; Null = the family's default). The audio VAE, refiner, LightVAE and
/// wav2vec2 are MiniMax H3's and Vidu S3's.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct ModelSpec {
    pub dit: String,
    pub te: String,
    pub vae: String,
    pub loras: Vec<(String, f64)>,
    pub accel: Value,
    pub audio_vae: String,
    pub refiner: String,
    pub lightvae: String,
    pub wav2vec: String,
}

/// What a slot carries: a list of its type (a model, a text encoder or a VAE: one).
#[derive(Clone, Debug)]
pub enum Data {
    Image(Vec<Px>),
    Mask(Vec<Px>),
    Text(Vec<String>),
    Video(Vec<(PathBuf, u64)>),
    Audio(Vec<(PathBuf, u64)>),
    Number(Vec<f64>),
    Bool(Vec<bool>),
    /// (the backend's: see `remote`)
    Model(Arc<remote::Remote>),
    Clip(Arc<remote::Remote>),
    Vae(Arc<remote::Remote>),
    Cond(Arc<remote::Remote>),
    Latent(Arc<remote::Remote>),
}

impl Data {
    pub fn ty(&self) -> Ty {
        match self {
            Data::Image(_) => Ty::Image,
            Data::Mask(_) => Ty::Mask,
            Data::Text(_) => Ty::Text,
            Data::Video(_) => Ty::Video,
            Data::Audio(_) => Ty::Audio,
            Data::Number(_) => Ty::Number,
            Data::Bool(_) => Ty::Bool,
            Data::Model(_) => Ty::Model,
            Data::Clip(_) => Ty::Clip,
            Data::Vae(_) => Ty::Vae,
            Data::Cond(_) => Ty::Cond,
            Data::Latent(_) => Ty::Latent,
        }
    }
    pub fn len(&self) -> usize {
        match self {
            Data::Image(v) | Data::Mask(v) => v.len(),
            Data::Text(v) => v.len(),
            Data::Video(v) | Data::Audio(v) => v.len(),
            Data::Number(v) => v.len(),
            Data::Bool(v) => v.len(),
            // (a list of the backend's: as long as it makes it)
            Data::Model(_) | Data::Clip(_) | Data::Vae(_) | Data::Cond(_) | Data::Latent(_) => 1,
        }
    }
    pub fn hash(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mut mix = |x: u64| h = (h ^ x).wrapping_mul(0x0000_0100_0000_01B3);
        match self {
            Data::Image(v) | Data::Mask(v) => v.iter().for_each(|p| mix(p.hash)),
            Data::Text(v) => v.iter().for_each(|s| mix(imgops::fnv64(s.as_bytes()))),
            Data::Video(v) | Data::Audio(v) => v.iter().for_each(|(_, x)| mix(*x)),
            Data::Number(v) => v.iter().for_each(|x| mix(x.to_bits())),
            Data::Bool(v) => v.iter().for_each(|x| mix(u64::from(*x) + 7)),
            Data::Model(r) | Data::Clip(r) | Data::Vae(r) | Data::Cond(r) | Data::Latent(r) => mix(r.hash),
        }
        mix(self.ty() as u64);
        mix(self.len() as u64);
        h
    }
}

impl Data {
    /// What it is as an input of type `to` takes it (see [`Ty::fits`]): numbers and true / false written out into a
    /// text, true / false as 1 or 0 into a number; `None`: it does not fit.
    pub fn convert(self, to: Ty) -> Option<Data> {
        match (self, to) {
            (x, t) if x.ty() == t || t == Ty::Any => Some(x),
            (Data::Number(v), Ty::Text) => Some(Data::Text(v.iter().map(|x| number_text(*x)).collect())),
            (Data::Bool(v), Ty::Text) => Some(Data::Text(v.iter().map(|b| b.to_string()).collect())),
            (Data::Bool(v), Ty::Number) => Some(Data::Number(v.iter().map(|b| f64::from(u8::from(*b))).collect())),
            _ => None,
        }
    }

    /// Each item as a JSON value (numbers, texts, true / false; other kinds: their type's name), for what shows a
    /// value or works on any kind (Preview as text, Compare).
    pub fn words(&self) -> Vec<String> {
        match self {
            Data::Text(v) => v.clone(),
            Data::Number(v) => v.iter().map(|x| number_text(*x)).collect(),
            Data::Bool(v) => v.iter().map(|b| b.to_string()).collect(),
            Data::Image(v) | Data::Mask(v) => v.iter().map(|p| format!("{} {}×{}", self.ty().name(), p.w, p.h)).collect(),
            Data::Video(v) | Data::Audio(v) => v.iter().map(|(p, _)| p.file_name().map(|f| f.to_string_lossy().into_owned()).unwrap_or_default()).collect(),
            _ => vec![self.ty().name().to_owned()],
        }
    }
}

// ---------------------------------------------------------------- nodes

#[derive(Clone, Debug, Default, PartialEq)]
pub enum State {
    #[default]
    Idle,
    /// In the run under way, not reached yet.
    Waiting,
    Running,
    Done,
    /// Nothing it depends on changed: last time's result.
    Cached,
    Failed(String),
}

pub type Params = BTreeMap<String, Value>;

/// The picture of a Load Image node: its file under `inputs/` and the mask painted on it.
pub struct Loaded {
    pub input: InImage,
    pub file: String,
    pub mask: Option<Paint>,
}

pub struct Node {
    pub id: u64,
    pub op: Op,
    pub x: f32,
    pub y: f32,
    /// The size the user dragged it to (0 = what its parts need).
    pub w: f32,
    pub h: f32,
    /// "" = the kind's title.
    pub title: String,
    pub params: Params,
    /// The encoder's layout boxes (MOSS-Image).
    pub layout: Vec<LayoutBox>,
    /// Load Image's picture (its `image` widget's file, loaded).
    pub images: Vec<Loaded>,
    /// Which inputs / outputs have a wire (bit per slot; see [`refresh_families`]): a slot its family does not use
    /// still shows while wired.
    pub wired_in: u64,
    pub wired_out: u64,
    /// What each output carries, once made.
    pub outs: Vec<Option<Data>>,
    /// The jobs whose pictures (or videos) the node shows: its results, or what it was given to show.
    pub shown: Vec<u64>,
    /// Text it shows (Output with a Text input).
    pub texts: Vec<String>,
    pub made_from: u64,
    /// The pack it is in (0: the workflow itself).
    pub pack: u64,
    /// Shown as its title bar only (ComfyUI's collapsed node).
    pub collapsed: bool,
    pub state: State,
    /// The job under way, the jobs of the node's run under way, and how far they are (done, all).
    pub job: Option<u64>,
    pub pending: Vec<u64>,
    pub progress: (usize, usize),
    pub ms: Option<u64>,
}

impl Node {
    fn new(id: u64, op: Op, x: f32, y: f32) -> Self {
        let mut params = Params::new();
        for w in &def(op).widgets {
            let v = match w.key() {
                // (a float, as every seed the queue moves on: an integer one would read as another request once)
                "seed" => json!(fastrand::u64(0..1u64 << 48) as f64),
                _ => w.default_value(),
            };
            if !matches!(w, W::Button { .. }) {
                params.insert(w.key().to_owned(), v);
            }
        }
        // (a seed stays as it is unless its dice is on)
        if def(op).widgets.iter().any(|w| w.key() == "seed") {
            params.insert(SEED_CONTROL.into(), json!(SEED_FIXED));
        }
        // (a sampler starts on the widgets' own values: the first family it follows puts its own in)
        if op == Op::Sample {
            params.insert(DEFAULTS_OF.into(), json!(""));
        }
        Node {
            id,
            op,
            x,
            y,
            w: 0.0,
            h: 0.0,
            title: String::new(),
            params,
            layout: Vec::new(),
            images: Vec::new(),
            wired_in: 0,
            wired_out: 0,
            outs: Vec::new(),
            shown: Vec::new(),
            texts: Vec::new(),
            made_from: 0,
            pack: 0,
            collapsed: false,
            state: State::Idle,
            job: None,
            pending: Vec::new(),
            progress: (0, 0),
            ms: None,
        }
    }

    pub fn name(&self) -> String {
        if self.title.trim().is_empty() { def(self.op).title.to_owned() } else { self.title.trim().to_owned() }
    }

    pub fn num(&self, key: &str) -> Option<f64> {
        self.params.get(key).and_then(Value::as_f64)
    }

    pub fn text(&self, key: &str) -> String {
        self.params.get(key).map(form::num_text).unwrap_or_default()
    }

    pub fn flag(&self, key: &str) -> bool {
        self.params.get(key).and_then(Value::as_bool).unwrap_or(false)
    }

    /// Whether its seed is drawn anew after each run.
    pub fn seed_random(&self) -> bool {
        self.text(SEED_CONTROL) == SEED_RANDOM
    }

    /// The LoRA rows of a Load Model: (file, strength).
    pub fn loras(&self) -> Vec<(String, f64)> {
        lora_list(&self.params)
    }

    /// The model family it follows ("" = not known: every slot and widget shows).
    pub fn family(&self) -> String {
        self.text(FAM_KEY)
    }

    fn wired(&self, i: usize) -> bool {
        self.wired_in >> i.min(63) & 1 == 1
    }

    /// Whether input `i` shows: something is wired to it, or its family uses it (an image_2 … once the one before
    /// is wired; a widget's input with its widget).
    pub fn shows_input(&self, i: usize) -> bool {
        let d = def(self.op);
        let Some(s) = d.inputs.get(i) else {
            return false;
        };
        if self.wired(i) {
            return true;
        }
        if !s.used_by(&self.family()) || (s.grow && i > 0 && !self.wired(i - 1)) {
            return false;
        }
        s.widget.is_none_or(|w| d.shows(w, &self.params) && d.shows_wired(w, self.wired_in))
    }

    /// Whether a widget's value comes from a wire into its input.
    pub fn widget_wired(&self, key: &str) -> bool {
        widget_input(self.op, key).is_some_and(|i| self.wired(i))
    }

    /// Whether input `i` is a widget's input with no wire: it has no dot (one shows while a wire is let go over its
    /// widget, see the canvas's `wire_snap`) and a press there is the widget's.
    pub fn idle_socket(&self, i: usize) -> bool {
        def(self.op).inputs.get(i).is_some_and(|s| s.widget.is_some()) && !self.wired(i)
    }

    /// The file a loader reads (in the inputs folder; "" = none chosen).
    pub fn input_file(&self) -> String {
        loader_key(self.op).map(|k| self.text(k)).unwrap_or_default()
    }

    pub fn shows_output(&self, i: usize) -> bool {
        def(self.op).outputs.get(i).is_some_and(|s| s.used_by(&self.family())) || self.wired_out >> i.min(63) & 1 == 1
    }
}

/// The input that feeds a widget (ComfyUI's widget input).
pub fn widget_input(op: Op, key: &str) -> Option<usize> {
    def(op).inputs.iter().position(|s| s.widget == Some(key))
}

/// The widget naming a loader's file.
pub fn loader_key(op: Op) -> Option<&'static str> {
    match op {
        Op::LoadImage => Some("image"),
        Op::LoadVideo => Some("video"),
        Op::LoadAudio => Some("audio"),
        _ => None,
    }
}

pub fn lora_list(p: &Params) -> Vec<(String, f64)> {
    p.get("loras").and_then(Value::as_array).map(|a| a.iter().filter_map(|r| Some((r.get(0)?.as_str()?.to_owned(), r.get(1).and_then(Value::as_f64).unwrap_or(1.0)))).collect()).unwrap_or_default()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Wire {
    pub from: u64,
    /// Which output of `from`.
    #[serde(default)]
    pub out: usize,
    pub to: u64,
    pub port: usize,
}

// ---------------------------------------------------------------- the graph

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Wait {
    None,
    Work,
}

/// A node's widgets as they were when its run was queued.
#[derive(Clone, Debug)]
pub struct Snap {
    pub params: Params,
    pub layout: Vec<LayoutBox>,
}

pub struct Queued {
    pub no: u64,
    pub label: String,
    pub order: Vec<u64>,
    pub snap: HashMap<u64, Snap>,
    pub force: HashSet<u64>,
}

pub struct Run {
    pub no: u64,
    pub label: String,
    pub order: Vec<u64>,
    pub snap: HashMap<u64, Snap>,
    pub force: HashSet<u64>,
    pub at: usize,
    pub wait: Wait,
    /// How many times the node at hand asked the backend to check its setup (a few at most).
    pub switches: u8,
    pub started: Instant,
    pub made: usize,
    /// Nodes of the order that only a switch's branch needs (its lazy inputs, ComfyUI's): passed over unless the
    /// switch picks them, when they are put in before it.
    pub deferred: HashSet<u64>,
}

pub struct Finished {
    pub no: u64,
    pub label: String,
    pub words: String,
    pub ok: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EditorKind {
    Mask,
    Layout,
    /// A loader's precision (and a Load Model's acceleration down to each block and step).
    Advanced,
}

/// A node's mask or boxes in the page painter's state, in a modal over the canvas.
pub struct Editor {
    pub node: u64,
    pub kind: EditorKind,
    pub page: Page,
    /// Which of Load Image's pictures.
    pub image: usize,
    stash_text: Option<form::PageText>,
    stash_media: Option<Media>,
}

/// A press on the canvas being dragged.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Drag {
    #[default]
    None,
    Pan {
        start: (f32, f32),
    },
    Move {
        id: u64,
        start: (f32, f32),
    },
    /// A node, pack or group resized by its edges (see [`edges`]); `start`: its rectangle when pressed.
    Resize {
        id: u64,
        start: (f32, f32, f32, f32),
        edges: u8,
    },
    /// A wire from an output (`from`: node, output) or to an input (`to`), its loose end at `at` (window); `snap`:
    /// the slot it would go into if let go now (a node's or a pack's, and which).
    Wire {
        from: Option<(u64, usize)>,
        to: Option<(u64, usize)>,
        at: (f32, f32),
        snap: Option<(u64, usize)>,
    },
    /// A selection box from the press to the pointer; `add`: onto what is selected already.
    Box {
        add: bool,
    },
    /// A number widget dragged sideways (`row`: a LoRA's strength); let go without moving, it opens for typing.
    Number {
        id: u64,
        key: &'static str,
        row: usize,
        start: f64,
        moved: bool,
    },
    /// A button, a combo's middle or a LoRA's name, acted on at the release.
    Press {
        id: u64,
        key: &'static str,
        row: usize,
    },
}

/// A node's menu or the canvas's, at a point of the window.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Menu {
    pub x: f32,
    pub y: f32,
    pub gx: f32,
    pub gy: f32,
    pub node: Option<u64>,
    /// A picture of Load Image under the press.
    pub cell: Option<usize>,
    /// A row of the open pack's input panel (`false`) or output panel under the press.
    pub io: Option<(bool, usize)>,
}

/// The node search (the canvas menu, or a wire let go over nothing).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Search {
    pub x: f32,
    pub y: f32,
    pub gx: f32,
    pub gy: f32,
    /// A loose wire: the new node takes it (output node + output, or input node + input).
    pub from: Option<(u64, usize)>,
    pub to: Option<(u64, usize)>,
}

/// A combo's list, open under it. For the LoRA list `row` is the row it replaces (`None`: a new row).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ComboOpen {
    pub id: u64,
    pub key: &'static str,
    pub row: Option<usize>,
    pub x: f32,
    pub y: f32,
}

pub struct Graph {
    /// The tab it is (its file is `workflows/<instance>/<tab>.json`).
    pub tab: u64,
    pub instance: u64,
    pub nodes: Vec<Node>,
    pub wires: Vec<Wire>,
    /// Where the canvas's origin is, from the view's top-left corner.
    pub pan: (f32, f32),
    pub zoom: f32,
    /// How far a trackpad has pushed on past 100% while the zoom rests there (log scale, signed).
    pub zoom_hold: f32,
    /// What is selected (nodes, packs, groups), the last one pressed last.
    pub sel: Vec<u64>,
    pub packs: Vec<Pack>,
    pub groups: Vec<Group>,
    /// The pack open on the canvas (0: the workflow), and the packs opened on the way in with the view each had.
    pub view: u64,
    pub views: Vec<(u64, (f32, f32), f32)>,
    /// What moves with the item dragged, and from where.
    pub moving: Vec<(u64, f32, f32)>,
    /// The canvas view's top-left corner in the window, and the pointer on the canvas (for pasting where it is).
    pub origin: (f32, f32),
    pub hover: (f32, f32),
    pub queue: VecDeque<Queued>,
    pub run: Option<Run>,
    pub done: Vec<Finished>,
    /// Runs queued per press of Run.
    pub batch: u32,
    pub editor: Option<Editor>,
    pub drag: Drag,
    pub menu: Option<Menu>,
    pub search: Option<Search>,
    pub combo: Option<ComboOpen>,
    /// A widget open for typing: (node, widget key; "" = the title, LoRA row).
    pub typing: Option<(u64, &'static str, usize)>,
    /// What it held before (Escape puts it back), where the caret starts, and which opening it is (a field of its own).
    pub typing_was: Value,
    pub typing_caret: Option<usize>,
    pub typing_seq: u64,
    /// The press on the canvas under way (window), for drags and a double click.
    pub press: (f32, f32),
    pub note: Option<String>,
    pub loaded: bool,
    /// The acceleration editor's brush: the threshold it paints, and how (0 the brush value, 1 the height, 2 zero).
    pub brush: f64,
    pub brush_mode: u8,
    /// Undo and redo.
    pub history: History,
    next: u64,
    next_run: u64,
}

impl Default for Graph {
    fn default() -> Self {
        Graph {
            tab: 0,
            instance: 0,
            nodes: Vec::new(),
            wires: Vec::new(),
            pan: (40.0, 40.0),
            zoom: 1.0,
            zoom_hold: 0.0,
            sel: Vec::new(),
            packs: Vec::new(),
            groups: Vec::new(),
            view: 0,
            views: Vec::new(),
            moving: Vec::new(),
            origin: (0.0, 0.0),
            hover: (0.0, 0.0),
            queue: VecDeque::new(),
            run: None,
            done: Vec::new(),
            batch: 1,
            editor: None,
            drag: Drag::None,
            menu: None,
            search: None,
            combo: None,
            typing: None,
            typing_was: Value::Null,
            typing_caret: None,
            typing_seq: 0,
            press: (0.0, 0.0),
            note: None,
            loaded: false,
            brush: 0.12,
            brush_mode: 0,
            history: History::default(),
            next: 0,
            next_run: 0,
        }
    }
}

impl Graph {
    /// An empty tab's graph.
    pub fn new(tab: u64, instance: u64) -> Graph {
        let mut g = Graph { tab, instance, loaded: true, ..Graph::default() };
        history::start(&mut g);
        g
    }

    pub fn node(&self, id: u64) -> Option<&Node> {
        self.nodes.iter().find(|n| n.id == id)
    }

    pub fn node_mut(&mut self, id: u64) -> Option<&mut Node> {
        self.nodes.iter_mut().find(|n| n.id == id)
    }

    pub fn add(&mut self, op: Op, x: f32, y: f32) -> u64 {
        let id = self.fresh_id();
        self.nodes.push(Node::new(id, op, x, y));
        id
    }

    /// What feeds `to`'s input `port`: (node, output).
    pub fn input_of(&self, to: u64, port: usize) -> Option<(u64, usize)> {
        self.wires.iter().find(|w| w.to == to && w.port == port).map(|w| (w.from, w.out))
    }

    /// Whether `target` is downstream of `from` (or is it).
    pub fn reaches(&self, from: u64, target: u64) -> bool {
        let mut seen = HashSet::new();
        let mut stack = vec![from];
        while let Some(x) = stack.pop() {
            if x == target {
                return true;
            }
            if seen.insert(x) {
                stack.extend(self.wires.iter().filter(|w| w.from == x).map(|w| w.to));
            }
        }
        false
    }

    /// Wires `from`'s output `out` into `to`'s input `port`, in place of what was there; the types must be the same.
    pub fn connect(&mut self, from: u64, out: usize, to: u64, port: usize) -> Result<(), String> {
        let (Some(a), Some(b)) = (self.node(from), self.node(to)) else {
            return Err("节点不在了".into());
        };
        let (Some(o), Some(i)) = (def(a.op).outputs.get(out), def(b.op).inputs.get(port)) else {
            return Err("没有这个接口".into());
        };
        if !o.ty.fits(i.ty) {
            return Err(format!("{}接不到{}上", o.ty.name(), i.ty.name()));
        }
        if self.reaches(to, from) {
            return Err("这样会连成一个环".into());
        }
        self.wires.retain(|w| !(w.to == to && w.port == port));
        self.wires.push(Wire { from, out, to, port });
        self.sync_wired();
        Ok(())
    }

    pub fn disconnect(&mut self, to: u64, port: usize) {
        self.wires.retain(|w| !(w.to == to && w.port == port));
        self.sync_wired();
    }

    /// Which slots of each node have wires (what [`Node::shows_input`] reads), from the wires.
    pub fn sync_wired(&mut self) {
        let bits = |it: &mut dyn Iterator<Item = usize>| it.fold(0u64, |b, i| b | 1u64 << i.min(63));
        let all: Vec<(u64, u64)> = self.nodes.iter().map(|n| (bits(&mut self.wires.iter().filter(|w| w.to == n.id).map(|w| w.port)), bits(&mut self.wires.iter().filter(|w| w.from == n.id).map(|w| w.out)))).collect();
        for (n, (i, o)) in self.nodes.iter_mut().zip(all) {
            (n.wired_in, n.wired_out) = (i, o);
        }
    }

    /// The input of `to` a `ty` would go into: the first free shown one of that type, else the first shown one.
    pub fn input_for(&self, to: u64, ty: Ty) -> Option<usize> {
        let n = self.node(to)?;
        let ins = &def(n.op).inputs;
        let fits: Vec<usize> = (0..ins.len()).filter(|p| ty.fits(ins[*p].ty) && n.shows_input(*p)).collect();
        fits.iter().copied().find(|p| self.input_of(to, *p).is_none()).or(fits.first().copied())
    }

    /// The (shown) output of `from` of type `ty`.
    pub fn output_for(&self, from: u64, ty: Ty) -> Option<usize> {
        let n = self.node(from)?;
        def(n.op).outputs.iter().enumerate().position(|(i, o)| o.ty.fits(ty) && n.shows_output(i))
    }

    /// Draws `id` (a node or a pack) last, over the others.
    pub fn raise(&mut self, id: u64) {
        if let Some(i) = self.nodes.iter().position(|n| n.id == id) {
            let n = self.nodes.remove(i);
            self.nodes.push(n);
        } else if let Some(i) = self.packs.iter().position(|p| p.id == id) {
            let p = self.packs.remove(i);
            self.packs.push(p);
        }
    }

    /// The nodes a run of `target` makes (for `None`: what leads to an output node), each after what it takes from;
    /// ready nodes go in the order the canvas reads, left to right.
    pub fn order(&self, target: Option<u64>) -> Vec<u64> {
        let roots: Vec<u64> = match target {
            Some(t) => vec![t],
            None => self.nodes.iter().filter(|n| def(n.op).output_node).map(|n| n.id).collect(),
        };
        let mut set = HashSet::new();
        let mut stack = roots;
        while let Some(x) = stack.pop() {
            if set.insert(x) {
                stack.extend(self.wires.iter().filter(|w| w.to == x).map(|w| w.from));
            }
        }
        let mut reading: Vec<&Node> = self.nodes.iter().filter(|n| set.contains(&n.id)).collect();
        reading.sort_by(|a, b| a.x.total_cmp(&b.x).then(a.y.total_cmp(&b.y)));
        let mut pending: HashMap<u64, usize> = set.iter().map(|&id| (id, 0)).collect();
        for w in self.wires.iter().filter(|w| set.contains(&w.from) && set.contains(&w.to)) {
            *pending.entry(w.to).or_default() += 1;
        }
        let mut out = Vec::new();
        let mut done = HashSet::new();
        while let Some(n) = reading.iter().find(|n| !done.contains(&n.id) && pending.get(&n.id) == Some(&0)) {
            let id = n.id;
            done.insert(id);
            out.push(id);
            for w in self.wires.iter().filter(|w| w.from == id && set.contains(&w.to)) {
                if let Some(c) = pending.get_mut(&w.to) {
                    *c = c.saturating_sub(1);
                }
            }
        }
        out
    }
}

// ---------------------------------------------------------------- geometry (shared by drawing and hit testing)

pub const TITLE_H: f32 = 30.0;
pub const SLOT_H: f32 = 20.0;
pub const WIDGET_H: f32 = 20.0;
pub const WIDGET_GAP: f32 = 4.0;
pub const TEXT_H: f32 = 64.0;
pub const PREVIEW_H: f32 = 210.0;
pub const MIN_W: f32 = 180.0;
/// Where a widget's arrows are, from either end.
pub const ARROW_W: f32 = 18.0;
/// The dice button at the right end of a seed widget.
pub const DICE_W: f32 = 24.0;
/// A LoRA row's strength box and remove button, from its right end.
pub const LORA_STRENGTH_W: f32 = 92.0;
pub const LORA_REMOVE_W: f32 = 18.0;
/// Where a widget's input dot is, from the node's left edge: outside the widget (which starts at [`WIDGET_X`]).
pub const WIDGET_DOT_X: f32 = 6.0;
/// Where the widgets start and end, from the node's edges.
pub const WIDGET_X: f32 = 12.0;

/// A node's parts on the canvas.
#[derive(Clone, Debug, PartialEq)]
pub struct Geom {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    pub inputs: Vec<(f32, f32)>,
    pub outputs: Vec<(f32, f32)>,
    /// (widget index, its rectangle), the shown ones only
    pub widgets: Vec<(usize, Rect)>,
    pub preview: Option<Rect>,
}

pub fn width_of(n: &Node) -> f32 {
    if n.w > 0.0 { n.w.max(MIN_W) } else { def(n.op).width }
}

fn widget_height(n: &Node, w: &W) -> f32 {
    match w {
        W::Text { multiline: true, .. } => TEXT_H,
        W::Loras { .. } => {
            let rows = n.loras().len() as f32 + 1.0;
            rows * WIDGET_H + (rows - 1.0) * WIDGET_GAP
        }
        _ => WIDGET_H,
    }
}

/// The height a node's parts need (a node is never shorter).
pub fn need_h(n: &Node) -> f32 {
    layout(n).1
}

pub fn geom(n: &Node) -> Geom {
    layout(n).0
}

/// Where a hidden slot is (nowhere: drawing and hit testing pass over it).
pub const HIDDEN: (f32, f32) = (f32::NAN, f32::NAN);

/// How wide a collapsed node is: its title (as shown) and the icon before it, at most as wide as it is open.
pub fn collapsed_w(n: &Node) -> f32 {
    let name = crate::i18n::tr(&n.name()).to_string();
    let text: f32 = name.chars().map(|c| if (c as u32) >= 0x2E80 { 13.0 } else { 7.4 }).sum();
    (text + 44.0).clamp(96.0, width_of(n).max(96.0))
}

fn layout(n: &Node) -> (Geom, f32) {
    let d = def(n.op);
    if n.collapsed {
        // (its title bar only: wires meet it at the middle of its left and right ends)
        let w = collapsed_w(n);
        let mid = n.y + TITLE_H * 0.5;
        let inputs = (0..d.inputs.len()).map(|i| if n.shows_input(i) || n.wired(i) { (n.x, mid) } else { HIDDEN }).collect();
        let outputs = (0..d.outputs.len()).map(|i| if n.shows_output(i) { (n.x + w, mid) } else { HIDDEN }).collect();
        return (Geom { x: n.x, y: n.y, w, h: TITLE_H, inputs, outputs, widgets: Vec::new(), preview: None }, TITLE_H);
    }
    let w = width_of(n);
    let top = n.y + TITLE_H + 4.0;
    // (the slots its family uses, stacked; the others are hidden)
    let place = |count: usize, shows: &dyn Fn(usize) -> bool, x: f32| {
        let mut k = 0;
        let v: Vec<(f32, f32)> = (0..count)
            .map(|i| {
                if !shows(i) {
                    return HIDDEN;
                }
                k += 1;
                (x, top + SLOT_H * (k as f32 - 0.5))
            })
            .collect();
        (v, k)
    };
    // (a widget's input is on its row, below)
    let (mut inputs, ni) = place(d.inputs.len(), &|i| n.shows_input(i) && d.inputs[i].widget.is_none(), n.x + 10.0);
    let (outputs, no) = place(d.outputs.len(), &|i| n.shows_output(i), n.x + w - 10.0);
    let rows = ni.max(no);
    let mut y = top + rows as f32 * SLOT_H + if rows > 0 { 4.0 } else { 0.0 };
    let mut widgets = Vec::new();
    for (i, wd) in d.widgets.iter().enumerate() {
        let bound = widget_input(n.op, wd.key());
        // (fed by a wire: one row, whatever it is)
        let fed = bound.is_some_and(|b| n.wired(b));
        if !fed && (!d.shows(wd.key(), &n.params) || !d.shows_wired(wd.key(), n.wired_in)) {
            continue;
        }
        let h = if fed { WIDGET_H } else { widget_height(n, wd) };
        // (its input's dot is left of it, by its middle: the widget keeps its width)
        widgets.push((i, rect(n.x + WIDGET_X, y, w - WIDGET_X * 2.0, h)));
        if let Some(b) = bound.filter(|b| n.shows_input(*b)) {
            inputs[b] = (n.x + WIDGET_DOT_X, y + h * 0.5);
        }
        y += h + WIDGET_GAP;
    }
    let need = y - n.y + 6.0 + if d.preview { PREVIEW_H } else { 0.0 };
    let h = n.h.max(need);
    let preview = d.preview.then(|| rect(n.x + 8.0, y, w - 16.0, n.y + h - y - 8.0));
    // (a node made taller than it needs gives the room to its pictures, else to its first multiline text)
    if !d.preview
        && h > need
        && let Some(k) = widgets.iter().position(|(i, _)| matches!(d.widgets[*i], W::Text { multiline: true, .. }) && !n.widget_wired(d.widgets[*i].key()))
    {
        let extra = h - need;
        for (j, (i, r)) in widgets.iter_mut().enumerate() {
            let by = if j == k {
                r.h += extra;
                extra * 0.5
            } else if j > k {
                r.y += extra;
                extra
            } else {
                continue;
            };
            if let Some(b) = widget_input(n.op, d.widgets[*i].key()).filter(|b| !inputs[*b].0.is_nan()) {
                inputs[b].1 += by;
            }
        }
    }
    (Geom { x: n.x, y: n.y, w, h, inputs, outputs, widgets, preview }, need)
}

/// The rows of a LoRA widget: one per LoRA, then the row that adds one.
pub fn lora_row_rects(r: Rect, rows: usize) -> Vec<Rect> {
    (0..=rows).map(|i| rect(r.x, r.y + i as f32 * (WIDGET_H + WIDGET_GAP), r.w, WIDGET_H)).collect()
}

/// A LoRA row's parts: its name, its strength box, its remove button.
pub fn lora_parts(row: Rect) -> (Rect, Rect, Rect) {
    let remove = rect(row.right() - LORA_REMOVE_W, row.y, LORA_REMOVE_W, row.h);
    let strength = rect(remove.x - 4.0 - LORA_STRENGTH_W, row.y, LORA_STRENGTH_W, row.h);
    let name = rect(row.x, row.y, (strength.x - 4.0 - row.x).max(10.0), row.h);
    (name, strength, remove)
}

/// How many cells a node's picture area has: a loader's file, a result per job.
pub fn cell_count(n: &Node) -> usize {
    match n.op {
        Op::LoadImage => n.images.len().min(1),
        Op::LoadVideo | Op::LoadAudio => usize::from(!n.input_file().is_empty()),
        _ => n.shown.len(),
    }
}

/// `count` cells over an area: as square as the area allows, rows filled left to right.
pub fn cells(count: usize, area: Rect) -> Vec<Rect> {
    if count == 0 {
        return Vec::new();
    }
    if count == 1 {
        return vec![area];
    }
    let mut best = (1usize, 0.0f32);
    for cols in 1..=count {
        let rows = count.div_ceil(cols);
        let side = (area.w / cols as f32).min(area.h / rows as f32);
        if side > best.1 {
            best = (cols, side);
        }
    }
    let cols = best.0;
    let rows = count.div_ceil(cols);
    let (cw, ch) = (area.w / cols as f32, area.h / rows as f32);
    (0..count).map(|i| rect(area.x + (i % cols) as f32 * cw, area.y + (i / cols) as f32 * ch, cw, ch).inset(2.0)).collect()
}

/// Which part of a widget a point is on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    Dec,
    Inc,
    Body,
    /// A seed's dice (random after each run, or not).
    Dice,
}

/// Whether a widget has a dice button (a seed).
pub fn has_dice(w: &W) -> bool {
    matches!(w, W::Int { key: "seed", .. })
}

/// A widget's value box: all of it, but a seed's dice.
pub fn value_rect(w: &W, r: Rect) -> Rect {
    if has_dice(w) { rect(r.x, r.y, (r.w - DICE_W - 4.0).max(10.0), r.h) } else { r }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoraPart {
    Name,
    Dec,
    Inc,
    Strength,
    Remove,
    Add,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hit {
    Input(u64, usize),
    Output(u64, usize),
    Widget(u64, usize, Part),
    /// A LoRA widget's row (widget index, row; the add row is `rows`).
    Lora(u64, usize, usize, LoraPart),
    /// A picture (or result, or a loader's file) in the node's picture area.
    Cell(u64, usize),
    /// An edge or a corner of a node, pack or group (see [`edges`]).
    Resize(u64, u8),
    Title(u64),
    Node(u64),
    /// A group's title bar.
    Group(u64),
    /// A row of the open pack's input panel (`false`) or output panel.
    Io(bool, usize),
    Empty,
}

impl Hit {
    pub fn node(self) -> Option<u64> {
        match self {
            Hit::Input(id, _) | Hit::Output(id, _) | Hit::Widget(id, ..) | Hit::Lora(id, ..) | Hit::Cell(id, _) | Hit::Resize(id, _) | Hit::Title(id) | Hit::Node(id) | Hit::Group(id) => Some(id),
            Hit::Io(..) | Hit::Empty => None,
        }
    }
}

impl Graph {
    /// What is at a point of the canvas (of the pack in view); slots within `tol` of it, edges within half of it.
    pub fn hit(&self, gx: f32, gy: f32, tol: f32) -> Hit {
        let band = tol * 0.5;
        let near = |(x, y): (f32, f32)| (x - gx).abs() <= tol && (y - gy).abs() <= SLOT_H * 0.5;
        let reach = |g: &Geom, out: f32| gx >= g.x - out && gx <= g.x + g.w + out && gy >= g.y - band && gy <= g.y + g.h + band;
        let inside = |g: &Geom| gx >= g.x && gx <= g.x + g.w && gy >= g.y && gy <= g.y + g.h;
        // (the open pack's input and output panels)
        if let Some(p) = self.pack(self.view) {
            for out in [false, true] {
                let g = io_geom(p, out);
                let dots = if out { &g.inputs } else { &g.outputs };
                if !reach(&g, tol) {
                    continue;
                }
                if let Some(k) = dots.iter().position(|d| near(*d)) {
                    return Hit::Io(out, k);
                }
                if !inside(&g) {
                    continue;
                }
                let id = if out { IO_OUT } else { IO_IN };
                if gy <= g.y + TITLE_H {
                    return Hit::Title(id);
                }
                let row = ((gy - g.y - TITLE_H - 4.0) / SLOT_H).floor();
                if row >= 0.0 && (row as usize) < dots.len() {
                    return Hit::Io(out, row as usize);
                }
                return Hit::Node(id);
            }
        }
        for p in self.packs.iter().rev().filter(|p| p.parent == self.view) {
            let g = pack_geom(p);
            if !reach(&g, tol.max(band)) {
                continue;
            }
            if let Some(o) = g.outputs.iter().position(|q| near(*q)) {
                return Hit::Output(p.id, o);
            }
            if let Some(i) = g.inputs.iter().position(|q| near(*q)) {
                return Hit::Input(p.id, i);
            }
            let e = edges(rect(g.x, g.y, g.w, g.h), gx, gy, band) & (L | R);
            if e != 0 {
                return Hit::Resize(p.id, e);
            }
            if !inside(&g) {
                continue;
            }
            return if gy <= g.y + TITLE_H { Hit::Title(p.id) } else { Hit::Node(p.id) };
        }
        for n in self.nodes.iter().rev().filter(|n| n.pack == self.view) {
            let g = geom(n);
            if !reach(&g, tol.max(band)) {
                continue;
            }
            // (collapsed: its title bar is all of it, no slot or edge to take)
            if n.collapsed {
                if inside(&g) {
                    return Hit::Title(n.id);
                }
                continue;
            }
            if let Some(o) = g.outputs.iter().position(|p| near(*p)) {
                return Hit::Output(n.id, o);
            }
            // (a widget's input with no wire is the widget's: a loose wire finds it, see `wire_snap`)
            if let Some(i) = g.inputs.iter().enumerate().position(|(i, p)| near(*p) && !n.idle_socket(i)) {
                return Hit::Input(n.id, i);
            }
            let e = edges(rect(g.x, g.y, g.w, g.h), gx, gy, band);
            if e != 0 {
                return Hit::Resize(n.id, e);
            }
            if !inside(&g) {
                continue;
            }
            if gy <= g.y + TITLE_H {
                return Hit::Title(n.id);
            }
            let d = def(n.op);
            if let Some((i, r)) = g.widgets.iter().find(|(_, r)| r.contains(gx, gy)) {
                if let W::Loras { .. } = d.widgets[*i] {
                    let rows = n.loras().len();
                    let Some(row) = lora_row_rects(*r, rows).iter().position(|rr| rr.contains(gx, gy)) else {
                        return Hit::Node(n.id);
                    };
                    if row == rows {
                        return Hit::Lora(n.id, *i, row, LoraPart::Add);
                    }
                    let (name, strength, remove) = lora_parts(lora_row_rects(*r, rows)[row]);
                    let part = if remove.contains(gx, gy) {
                        LoraPart::Remove
                    } else if strength.contains(gx, gy) {
                        if gx <= strength.x + ARROW_W {
                            LoraPart::Dec
                        } else if gx >= strength.right() - ARROW_W {
                            LoraPart::Inc
                        } else {
                            LoraPart::Strength
                        }
                    } else if name.contains(gx, gy) {
                        LoraPart::Name
                    } else {
                        return Hit::Node(n.id);
                    };
                    return Hit::Lora(n.id, *i, row, part);
                }
                let wd = &d.widgets[*i];
                let v = value_rect(wd, *r);
                let part = if has_dice(wd) && gx > v.right() {
                    Part::Dice
                } else if gx <= v.x + ARROW_W {
                    Part::Dec
                } else if gx >= v.x + v.w - ARROW_W {
                    Part::Inc
                } else {
                    Part::Body
                };
                return Hit::Widget(n.id, *i, part);
            }
            if let Some(area) = g.preview
                && area.contains(gx, gy)
            {
                let cs = cells(cell_count(n), area);
                if let Some(c) = cs.iter().position(|c| c.contains(gx, gy)) {
                    return Hit::Cell(n.id, c);
                }
            }
            return Hit::Node(n.id);
        }
        // (a group is pressed by its title bar and its edges; inside it is the canvas)
        for gr in self.groups.iter().rev().filter(|gr| gr.parent == self.view) {
            let r = rect(gr.x, gr.y, gr.w, gr.h);
            let e = edges(r, gx, gy, band);
            if e != 0 {
                return Hit::Resize(gr.id, e);
            }
            if r.contains(gx, gy) && gy <= gr.y + GROUP_TITLE_H {
                return Hit::Group(gr.id);
            }
        }
        Hit::Empty
    }

    /// The canvas point under a window point, for a view whose top-left corner is `origin`.
    pub fn to_canvas(&self, origin: (f32, f32), x: f32, y: f32) -> (f32, f32) {
        ((x - origin.0 - self.pan.0) / self.zoom, (y - origin.1 - self.pan.1) / self.zoom)
    }

    /// Pan and zoom so every node shows in a view `w` by `h`.
    pub fn fit(&mut self, w: f32, h: f32) {
        let (mut x0, mut y0, mut x1, mut y1) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
        // (in a pack, its panels too)
        for r in self.visible().into_iter().chain([IO_IN, IO_OUT]).filter_map(|id| self.item_rect(id)) {
            x0 = x0.min(r.x);
            y0 = y0.min(r.y);
            x1 = x1.max(r.right());
            y1 = y1.max(r.bottom());
        }
        if x0 > x1 {
            self.pan = (40.0, 40.0);
            self.zoom = 1.0;
            return;
        }
        let pad = 40.0;
        let z = ((w - pad * 2.0) / (x1 - x0).max(1.0)).min((h - pad * 2.0) / (y1 - y0).max(1.0)).clamp(0.1, 1.25);
        self.zoom = z;
        self.pan = ((w - (x1 - x0) * z) * 0.5 - x0 * z, (h - (y1 - y0) * z) * 0.5 - y0 * z);
    }
}

// ---------------------------------------------------------------- widgets' values

/// The samplers the engine has (what `/studio/info` lists, before it is read).
pub const SAMPLERS: &[&str] = &["euler", "euler_ancestral", "heun", "dpmpp_2m", "lcm"];
/// The schedulers of the families that take one (what `/studio/info` lists, before it is read).
pub const SCHEDULERS: &[&str] = &["simple", "normal", "flowmatch", "sgm_uniform", "beta", "karras", "exponential", "linear_quadratic", "moss", "krea", "ideogram"];

/// A list every family's description has (`samplers`, `schedulers`), all of them once, in order; `fallback` while
/// the backend has not said.
fn every_family(app: &App, key: &str, fallback: &[&str]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    if let Some(fams) = app.conn.info["families"].as_object() {
        for d in fams.values() {
            for s in Dep(d).list(key) {
                if !out.iter().any(|o| o == s) {
                    out.push(s.to_owned());
                }
            }
        }
    }
    if out.is_empty() { fallback.iter().map(|s| (*s).to_owned()).collect() } else { out }
}

/// The choices of a combo. Samplers and schedulers: the family's (every family's while the node follows none yet).
/// Model pickers list what fits the family the node's chain follows (every one while it is not known), "" (Auto) first
/// for a text encoder and a VAE: diffusion models and refiners, text encoders, VAEs (with the audio VAEs and audio
/// encoders), LoRA files (not the control LoRA, which control maps add themselves).
pub fn choices(app: &App, src: Src, n: &Node) -> Vec<String> {
    let fam = node_family(app, n);
    let dep = Dep(app.family_desc(&fam));
    let models = &app.conn.models;
    let with_default = |list: Vec<String>| std::iter::once(String::new()).chain(list).collect::<Vec<_>>();
    let listed = |key: &str, fallback: &[&str]| {
        let own: Vec<String> = dep.list(key).into_iter().map(str::to_owned).collect();
        if own.is_empty() { every_family(app, key, fallback) } else { own }
    };
    match src {
        Src::Fixed(list) => list.iter().map(|s| (*s).to_owned()).collect(),
        Src::Samplers => listed("samplers", SAMPLERS),
        Src::Schedulers => listed("schedulers", SCHEDULERS),
        // (a Load Model lists every family's: choosing one is what sets the chain's family)
        Src::Dit => conn::diffusion_names(models),
        Src::Te => {
            let family = n.family();
            // (a loader for a text generation: the language models)
            let for_text = app.graph.wires.iter().any(|w| w.from == n.id && app.graph.node(w.to).is_some_and(|t| t.op == Op::TextGen));
            if for_text {
                with_default(conn::llm_names(models))
            } else if family_without_te(&family) {
                vec![String::new()]
            } else {
                with_default(conn::te_names(models, &family))
            }
        }
        Src::Vae => with_default(conn::vae_choices(models, &n.family())),
        Src::Lora => conn::lora_files(models, &node_family(app, n)),
        Src::Lines(key) => option_lines(&n.text(key)),
        Src::Folders => {
            let dir = app.inputs_dir();
            let mut v: Vec<String> = std::fs::read_dir(&dir).map(|r| r.filter_map(|e| e.ok()).filter(|e| e.file_type().is_ok_and(|t| t.is_dir())).map(|e| e.file_name().to_string_lossy().into_owned()).filter(|f| !f.starts_with('.')).collect()).unwrap_or_default();
            v.sort_by_key(|f| f.to_lowercase());
            v
        }
        Src::Inputs(kind) => {
            let mut v = input_files(&app.inputs_dir(), kind);
            v.extend(crate::outputs::assets(&app.outputs_dir(), true).into_iter().filter(|a| asset_kind(a) == kind).map(|a| a.value));
            v
        }
    }
}

/// Which loader reads an asset: "image", "video" or "audio".
pub fn asset_kind(a: &crate::outputs::Asset) -> &'static str {
    if a.video {
        "video"
    } else if a.audio {
        "audio"
    } else {
        "image"
    }
}

/// How a loader names a file of the outputs folder (ComfyUI's `name [output]`).
pub const OUTPUT_MARK: &str = " [output]";

/// Where a loader's file is: the inputs folder's, or (named `… [output]`) the outputs folder's.
pub fn input_path(app: &App, file: &str) -> PathBuf {
    match file.strip_suffix(OUTPUT_MARK) {
        Some(rel) => crate::outputs::under(&app.outputs_dir(), rel),
        None => app.inputs_dir().join(crate::app::safe_name(file)),
    }
}

/// The files of a kind ("image", "video", "audio") in the inputs folder, by name (not the masks painted on pictures).
pub fn input_files(dir: &std::path::Path, kind: &str) -> Vec<String> {
    let exts = exts_of(kind);
    let mut v: Vec<String> = std::fs::read_dir(dir).map(|r| r.filter_map(|e| e.ok()).filter(|e| e.file_type().is_ok_and(|t| t.is_file())).map(|e| e.file_name().to_string_lossy().into_owned()).collect()).unwrap_or_default();
    v.retain(|f| !f.starts_with('.') && !f.starts_with("mask_") && has_ext(std::path::Path::new(f), exts));
    v.sort_by_key(|f| f.to_lowercase());
    v
}

/// The model family a node follows: the one worked out from the graph ("" while not known).
pub fn node_family(app: &App, n: &Node) -> String {
    let f = n.family();
    if !f.is_empty() {
        return f;
    }
    if n.op == Op::LoadModel {
        let dit = n.text("dit");
        if !dit.is_empty() {
            return conn::model_family(&app.conn.models, "diffusion_models", &dit);
        }
    }
    String::new()
}

/// Model files named as before (relative to a ComfyUI folder) renamed to the files the model directories list.
fn rename_to_listed(app: &mut App) {
    let models = &app.conn.models;
    let mut changes: Vec<(u64, &'static str, Value)> = Vec::new();
    for n in &app.graph.nodes {
        let one = |key: &'static str, kinds: &[&str]| kinds.iter().find_map(|k| conn::listed_name(models, k, &n.text(key))).map(|l| (n.id, key, json!(l)));
        match n.op {
            Op::LoadModel => {
                changes.extend(one("dit", &["diffusion_models"]));
                let rows = lora_list(&n.params);
                if rows.iter().any(|(f, _)| conn::listed_name(models, "loras", f).is_some()) {
                    let rows: Vec<Value> = rows.into_iter().map(|(f, s)| json!([conn::listed_name(models, "loras", &f).unwrap_or(f), s])).collect();
                    changes.push((n.id, "loras", json!(rows)));
                }
            }
            // (a language model folder is listed as it is)
            Op::LoadTe if conn::model_entry(models, "llm", &n.text("te")).is_none() => changes.extend(one("te", &["text_encoders"])),
            Op::LoadVae => changes.extend(one("vae", &["vae", "audio_encoders"])),
            _ => {}
        }
    }
    for (id, key, v) in changes {
        if let Some(n) = app.graph.node_mut(id) {
            n.params.insert(key.into(), v);
        }
    }
}

/// Works out the family each generation node follows (kept in its `_fam`, which its widgets' `when` reads) and which
/// slots have wires. An encoder and a node that runs a family whole: its own; a Load Model: its model's; a Sampler: its
/// model's (else its encoder's); VAE Decode: the sampler it is fed by; Empty Latent, VAE Encode and Latent Mask: the sampler
/// they feed; a text-encoder or VAE loader: the node it feeds. A Load Model that feeds a sampler and has no model chosen
/// gets the machine's first diffusion model of the family of the encoders it works with (else the first), as
/// ComfyUI's loaders start on their list's first.
pub fn refresh_families(app: &mut App) -> bool {
    let before: Vec<(u64, String)> = app.graph.nodes.iter().map(|n| (n.id, n.family())).collect();
    rename_to_listed(app);
    let models = &app.conn.models;
    let g = &app.graph;
    let from = |to: u64, port: usize| g.input_of(to, port).map(|(f, _)| f);
    let mut fam: HashMap<u64, String> = HashMap::new();
    for n in &g.nodes {
        let own = op_family(n.op);
        if !own.is_empty() {
            fam.insert(n.id, own.to_owned());
        }
    }
    // (an empty loader: the first model of the family its sampler's encoders are of)
    let mut chosen = Vec::new();
    for n in g.nodes.iter().filter(|n| n.op == Op::LoadModel && n.text("dit").is_empty()) {
        let fed: Vec<&Node> = g.wires.iter().filter(|w| w.from == n.id).filter_map(|w| g.node(w.to)).collect();
        if fed.is_empty() {
            continue;
        }
        let want = fed.iter().find_map(|t| {
            let enc = if t.op == Op::Sample { from(t.id, smp::POS).and_then(|e| fam.get(&e)) } else { fam.get(&t.id) };
            enc.cloned()
        });
        let names = conn::dit_names(models);
        let pick = match &want {
            Some(f) => names.into_iter().find(|d| &conn::model_family(models, "diffusion_models", d) == f),
            None => names.into_iter().next(),
        };
        if let Some(d) = pick {
            chosen.push((n.id, d));
        }
    }
    for (id, d) in chosen {
        if let Some(n) = app.graph.node_mut(id) {
            n.params.insert("dit".into(), json!(d));
        }
    }
    let models = &app.conn.models;
    let g = &app.graph;
    let from = |to: u64, port: usize| g.input_of(to, port).map(|(f, _)| f);
    for n in g.nodes.iter().filter(|n| n.op == Op::LoadModel) {
        let dit = n.text("dit");
        fam.insert(n.id, if dit.is_empty() { String::new() } else { conn::model_family(models, "diffusion_models", &dit) });
    }
    for n in g.nodes.iter().filter(|n| n.op == Op::Sample) {
        let m = from(n.id, smp::MODEL).and_then(|m| fam.get(&m)).filter(|f| !f.is_empty()).cloned();
        let e = from(n.id, smp::POS).and_then(|e| fam.get(&e)).cloned();
        fam.insert(n.id, m.or(e).unwrap_or_default());
    }
    // (the sampler a latent goes to, past Latent Mask and other samplers)
    let sampler_of = |id: u64| {
        let mut at = id;
        for _ in 0..6 {
            let next = g.wires.iter().filter(|w| w.from == at).find_map(|w| g.node(w.to).filter(|t| matches!(t.op, Op::Sample | Op::LatentMask)))?;
            if next.op == Op::Sample {
                return Some(next.id);
            }
            at = next.id;
        }
        None
    };
    for n in g.nodes.iter().filter(|n| matches!(n.op, Op::VaeDecode | Op::EmptyLatent | Op::VaeEncode | Op::LatentMask)) {
        let f = match n.op {
            Op::VaeDecode => {
                // (back through Latent Mask to the sampler that made it)
                let mut at = from(n.id, dec::LATENT);
                let mut f = String::new();
                for _ in 0..6 {
                    let Some(a) = at.and_then(|a| g.node(a)) else { break };
                    if a.op == Op::Sample {
                        f = fam.get(&a.id).cloned().unwrap_or_default();
                        break;
                    }
                    at = from(a.id, 0);
                }
                f
            }
            _ => sampler_of(n.id).and_then(|s| fam.get(&s)).cloned().unwrap_or_default(),
        };
        fam.insert(n.id, f);
    }
    for n in g.nodes.iter().filter(|n| matches!(n.op, Op::LoadTe | Op::LoadVae)) {
        let f = g.wires.iter().filter(|w| w.from == n.id).find_map(|w| fam.get(&w.to).filter(|f| !f.is_empty())).cloned().unwrap_or_default();
        fam.insert(n.id, f);
    }
    app.graph.sync_wired();
    for (id, f) in fam {
        if let Some(n) = app.graph.node_mut(id)
            && n.text(FAM_KEY) != f
        {
            n.params.insert(FAM_KEY.into(), json!(f));
        }
    }
    let filled = fill_sampler_defaults(app);
    filled || app.graph.nodes.iter().map(|n| (n.id, n.family())).ne(before)
}

/// The param a sampler keeps whose starting values its widgets hold: a family's ("krea:raw" for a Krea 2 Raw model),
/// "" for the widgets' own; none in a file of before.
pub const DEFAULTS_OF: &str = "_dfam";

/// Whether a Krea 2 model file is a Raw checkpoint (korat-serve's `krea_distilled_name`: the others are Turbo).
fn krea_raw(dit: &str) -> bool {
    std::path::Path::new(dit).file_name().is_some_and(|f| f.to_string_lossy().to_lowercase().contains("raw"))
}

/// The sampler's keys a family puts its own values in.
pub(super) const SAMPLER_DEFAULTS: [&str; 4] = ["steps", "cfg", "sampler", "scheduler"];

/// What a sampler starts on for a family (`/studio/info`'s defaults; a Krea 2 Raw model 28 steps, CFG 5.5, as the
/// backend's); `None` while the backend has not said.
fn family_defaults(app: &App, key: &str) -> Option<Params> {
    let (fam, raw) = match key.split_once(':') {
        Some((f, r)) => (f, r == "raw"),
        None => (key, false),
    };
    let d = &app.family_desc(fam)["defaults"];
    if !d.is_object() {
        return None;
    }
    let mut p: Params = SAMPLER_DEFAULTS.iter().filter_map(|k| d.get(*k).filter(|v| !v.is_null()).map(|v| ((*k).to_owned(), v.clone()))).collect();
    if raw {
        p.insert("steps".into(), json!(28));
        p.insert("cfg".into(), json!(5.5));
    }
    Some(p)
}

/// The sampler widgets' own values.
fn widget_defaults() -> Params {
    def(Op::Sample).widgets.iter().filter(|w| SAMPLER_DEFAULTS.contains(&w.key())).map(|w| (w.key().to_owned(), w.default_value())).collect()
}

fn same_value(a: &Value, b: &Value) -> bool {
    match (a.as_f64(), b.as_f64()) {
        (Some(x), Some(y)) => (x - y).abs() < 1e-9,
        _ => form::num_text(a) == form::num_text(b),
    }
}

/// A sampler that follows a family whose values it does not hold yet takes them: the steps, CFG, sampler and
/// scheduler still at the values it started on (or of the family it followed before) become the new family's, and a
/// sampler or scheduler that family does not have too. What the user set stays. Whether anything changed.
fn fill_sampler_defaults(app: &mut App) -> bool {
    let mut changes: Vec<(u64, Vec<(String, Value)>, String)> = Vec::new();
    let g = &app.graph;
    for n in g.nodes.iter().filter(|n| n.op == Op::Sample) {
        let fam = n.family();
        if fam.is_empty() {
            continue;
        }
        let dit = g.input_of(n.id, smp::MODEL).and_then(|(m, _)| g.node(m)).filter(|m| m.op == Op::LoadModel).map(|m| m.text("dit")).unwrap_or_default();
        let key = if fam == "krea" && krea_raw(&dit) { "krea:raw".to_owned() } else { fam.clone() };
        let had = n.params.get(DEFAULTS_OF).map(form::num_text);
        if had.as_deref() == Some(key.as_str()) {
            continue;
        }
        let Some(new) = family_defaults(app, &key) else { continue };
        let old = had.filter(|k| !k.is_empty()).and_then(|k| family_defaults(app, &k)).unwrap_or_else(widget_defaults);
        let dep = Dep(app.family_desc(&fam));
        let mut set = Vec::new();
        for (k, v) in &new {
            let cur = n.params.get(k);
            let untouched = cur.is_none_or(|c| c.is_null() || c.as_str().is_some_and(|s| s.is_empty() || s == "默认") || old.get(k).is_some_and(|o| same_value(o, c)));
            let list = match k.as_str() {
                "sampler" => dep.list("samplers"),
                "scheduler" => dep.list("schedulers"),
                _ => Vec::new(),
            };
            let foreign = !list.is_empty() && !cur.is_some_and(|c| list.contains(&form::num_text(c).as_str()));
            if untouched || foreign {
                set.push((k.clone(), v.clone()));
            }
        }
        changes.push((n.id, set, key));
    }
    let changed = !changes.is_empty();
    for (id, set, key) in changes {
        if let Some(n) = app.graph.node_mut(id) {
            n.params.extend(set);
            n.params.insert(DEFAULTS_OF.into(), json!(key));
        }
    }
    changed
}

/// A short line about a model file in a picker: its family and format (and the folder it sits in when not its own).
pub fn choice_hint(app: &App, src: Src, choice: &str) -> Option<String> {
    let kind = match src {
        Src::Dit => "diffusion_models",
        Src::Te => "text_encoders",
        Src::Vae => "vae",
        Src::Lora => "loras",
        _ => return None,
    };
    let models = &app.conn.models;
    conn::model_entry(models, kind, choice).or_else(|| if kind == "text_encoders" { conn::model_entry(models, "llm", choice) } else { None }).map(conn::entry_words)
}

/// Blocks of the diffusion model a Load Model loads (0 = not known: the model lists are not read yet).
pub fn node_blocks(app: &App, id: u64) -> usize {
    let Some(n) = app.graph.node(id) else {
        return 0;
    };
    let dit = n.text("dit");
    conn::model_entry(&app.conn.models, "diffusion_models", &dit).and_then(|e| e["blocks"].as_u64()).unwrap_or(0) as usize
}

/// The steps a Load Model's model samples: those of the first sampler it feeds, else its family's default.
pub fn node_steps(app: &App, id: u64) -> usize {
    let Some(n) = app.graph.node(id) else {
        return 1;
    };
    let g = &app.graph;
    let sampler = g.wires.iter().filter(|w| w.from == id).find_map(|w| g.node(w.to).filter(|t| t.op == Op::Sample));
    if let Some(s) = sampler.unwrap_or(n).num("steps").filter(|s| *s >= 1.0) {
        return s as usize;
    }
    let fam = node_family(app, n);
    let dep = Dep(app.family_desc(&fam));
    if dep.default_steps() > 0 { dep.default_steps() } else { form::family_default_steps(&fam) }
}

/// The acceleration a Load Model asks for, put over its family's default and presets ({preset, cache, cfg}).
pub fn node_accel(app: &App, id: u64) -> Value {
    let Some(n) = app.graph.node(id) else {
        return Value::Null;
    };
    crate::accel::resolve(app.family_desc(&node_family(app, n)), &node_spec(&n.params).accel)
}

/// What a node's grouped acceleration fields (over its preset) stand for, without its finest values.
pub fn grouped_accel(app: &App, id: u64) -> Value {
    let Some(n) = app.graph.node(id) else {
        return Value::Null;
    };
    let mut p = n.params.clone();
    for k in ACCEL_FINE_KEYS {
        p.remove(*k);
    }
    crate::accel::resolve(app.family_desc(&node_family(app, n)), &node_spec(&p).accel)
}

/// The acceleration fields a Load Model keeps (grouped, then the finest).
pub const ACCEL_GROUPED_KEYS: &[&str] = &["cache.threshold", "cache.front", "cache.back", "cache.start", "cache.end", "cache.max_run", "cfg.start", "cfg.end", "cfg.every"];
pub const ACCEL_FINE_KEYS: &[&str] = &["cache.blocks", "cache.steps", "cfg.steps"];

/// Whether a node has precision or acceleration settings beyond the preset.
pub fn has_advanced(n: &Node) -> bool {
    let set = |k: &&str| n.params.get(*k).is_some_and(|v| !v.is_null() && v.as_str() != Some("") && v.as_array().is_none_or(|a| !a.is_empty()));
    ACCEL_GROUPED_KEYS.iter().chain(ACCEL_FINE_KEYS).any(set) || ["precision", "llm"].iter().any(|k| n.params.get(*k).and_then(Value::as_object).is_some_and(|o| !o.is_empty()))
}

/// What a button shows: the advanced one says when it has values.
pub fn button_label(n: &Node, w: &W) -> String {
    match w {
        W::Button { key: "advanced", label } if has_advanced(n) => format!("{}（已设）", label.trim_end_matches('…')),
        W::Button { key: "layout", .. } if !n.layout.is_empty() => {
            format!("编辑布局框（{} 个）", n.layout.len())
        }
        _ => w.label().to_owned(),
    }
}

/// What a value shows as (a number not set yet: its widget's own).
pub fn shown_value(w: &W, v: Option<&Value>) -> String {
    let v = match v {
        Some(v) if !v.is_null() => v,
        _ => &w.default_value(),
    };
    match w {
        W::Float { step, .. } => match v.as_f64() {
            Some(f) if *step >= 1.0 => format!("{f:.0}"),
            Some(f) if *step >= 0.1 => format!("{f:.1}"),
            Some(f) => format!("{f:.2}"),
            None => form::num_text(v),
        },
        W::Int { .. } => v.as_f64().map(|f| format!("{}", f as i64)).unwrap_or_default(),
        W::Combo { src, .. } => {
            let s = form::num_text(v);
            match (s.is_empty(), src) {
                (true, Src::Te | Src::Vae) => "自动".into(),
                (true, Src::Dit | Src::Lora | Src::Inputs(_)) => "—".into(),
                (true, _) => form::num_text(&w.default_value()),
                _ => s,
            }
        }
        W::Toggle { .. } => if v.as_bool().unwrap_or(false) { "开" } else { "关" }.into(),
        W::Text { .. } => form::num_text(v),
        W::Button { .. } | W::Loras { .. } => String::new(),
    }
}

/// What a combo shows on its node: as [`shown_value`], none for the text encoder of a family that has none.
pub fn combo_text(app: &App, n: &Node, w: &W) -> String {
    if let W::Combo { src: Src::Te, key, .. } = w
        && n.text(key).is_empty()
        && family_without_te(&node_family(app, n))
    {
        return "不用".into();
    }
    shown_value(w, n.params.get(w.key()))
}

/// A number widget moved by `steps` of its step (from its own value when it has none).
pub fn stepped(w: &W, v: Option<&Value>, steps: f64) -> Value {
    let (min, max, step, def) = match *w {
        W::Int { min, max, step, def, .. } | W::Float { min, max, step, def, .. } => (min, max, step, def),
        _ => return v.cloned().unwrap_or(Value::Null),
    };
    let base = v.and_then(Value::as_f64).unwrap_or(def);
    let f = ((base + steps * step) / step).round() * step;
    let f = f.clamp(min, max);
    if matches!(w, W::Int { .. }) { json!(f.round()) } else { json!((f * 1000.0).round() / 1000.0) }
}

/// A LoRA strength moved by `steps` of 0.05.
pub fn lora_stepped(v: f64, steps: f64) -> f64 {
    (((v + steps * 0.05) / 0.05).round() * 0.05 * 1000.0).round().clamp(-4000.0, 4000.0) / 1000.0
}

/// A typed number, clamped; "" back to the widget's own value.
pub fn typed(w: &W, s: &str) -> Option<Value> {
    let s = s.trim();
    if s.is_empty() {
        return Some(w.default_value());
    }
    let f: f64 = s.parse().ok()?;
    match *w {
        W::Int { min, max, .. } => Some(json!(f.round().clamp(min, max))),
        W::Float { min, max, .. } => Some(json!(f.clamp(min, max))),
        _ => None,
    }
}

// ---------------------------------------------------------------- editing on the graph

/// The view of the canvas on screen.
pub fn view_rect() -> Option<Rect> {
    fluent::el::rect_of(crate::ui::GRAPH_CANVAS)
}

/// The grid a dragged node's corner (or a resized node's size) snaps to, when snapping is on.
pub fn snap(v: f32, grid: f32) -> f32 {
    if grid >= 1.0 { (v / grid).round() * grid } else { v }
}

/// Adds a node where the view's middle is (or at `at` on the canvas), selected.
pub fn add_node(app: &mut App, op: Op, at: Option<(f32, f32)>) -> u64 {
    let grid = app.grid();
    let g = &mut app.graph;
    let (x, y) = at.unwrap_or_else(|| {
        let (w, h) = view_rect().map(|r| (r.w, r.h)).unwrap_or((900.0, 600.0));
        let c = ((w * 0.45 - g.pan.0) / g.zoom - def(op).width * 0.5, (h * 0.35 - g.pan.1) / g.zoom - 80.0);
        let k = g.nodes.iter().filter(|n| n.pack == g.view && (n.x - c.0).abs() < 30.0 && (n.y - c.1).abs() < 30.0).count() as f32;
        (c.0 + k * 28.0, c.1 + k * 28.0)
    });
    // (a new node is placed, as a drag would place it, in the pack open)
    let id = g.add(op, snap(x, grid), snap(y, grid));
    let view = g.view;
    if let Some(n) = g.node_mut(id) {
        n.pack = view;
    }
    g.select(id);
    save(app);
    repaint();
    id
}

pub fn remove_node(app: &mut App, id: u64) {
    drop_node(app, id);
    app.graph.prune();
    save(app);
    repaint();
}

/// Takes a node away with its wires (unsaved: see [`remove_node`]).
pub fn drop_node(app: &mut App, id: u64) {
    if app.graph.editor.as_ref().is_some_and(|e| e.node == id) {
        close_editor(app);
    }
    if app.graph.run.as_ref().is_some_and(|r| r.order.get(r.at) == Some(&id)) {
        stop(app);
    }
    let Some(i) = app.graph.nodes.iter().position(|n| n.id == id) else {
        return;
    };
    let n = app.graph.nodes.remove(i);
    app.graph.wires.retain(|w| w.from != id && w.to != id);
    app.graph.sync_wired();
    app.graph.sel.retain(|s| *s != id);
    history::keep_mask(&mut app.graph, &n);
    release_node(app, n);
}

/// What a node holds on the GPU (its pictures, its results), let go.
pub fn release_node(app: &mut App, mut n: Node) {
    for j in std::mem::take(&mut n.shown) {
        release_shown(app, Some(j));
    }
    for l in n.images.drain(..) {
        l.input.release();
        if let Some(m) = l.mask {
            m.release();
        }
    }
}

/// A copy of what is selected beside it, wires between the copies kept (not its results; Load Image reads the same file,
/// with its mask).
pub fn duplicate(app: &mut App) {
    let ids = app.graph.sel.clone();
    let Some(text) = copy_items(app, &ids) else { return };
    let grid = app.grid().max(30.0);
    let at = app.graph.sel_rect().map(|r| (r.x + grid, r.y + grid));
    paste_items(app, &text, at, false);
}

pub fn set_param(app: &mut App, id: u64, key: &str, v: Value) {
    // (a loader's file: read it)
    if app.graph.node(id).is_some_and(|n| loader_key(n.op) == Some(key))
        && let Some(f) = v.as_str()
    {
        choose_file(app, id, f.to_owned());
        return;
    }
    if let Some(n) = app.graph.node_mut(id) {
        n.params.insert(key.to_owned(), v);
    }
    repaint();
}

/// Sets a LoRA row (`None` row: adds one) to a file, keeping its strength.
pub fn set_lora(app: &mut App, id: u64, row: Option<usize>, file: String) {
    let Some(n) = app.graph.node_mut(id) else {
        return;
    };
    let mut rows = n.loras();
    match row {
        Some(r) if r < rows.len() => rows[r].0 = file,
        _ => rows.push((file, 1.0)),
    }
    n.params.insert("loras".into(), json!(rows.iter().map(|(f, s)| json!([f, s])).collect::<Vec<_>>()));
    repaint();
}

pub fn set_lora_strength(app: &mut App, id: u64, row: usize, v: f64) {
    let Some(n) = app.graph.node_mut(id) else {
        return;
    };
    let mut rows = n.loras();
    if let Some(r) = rows.get_mut(row) {
        r.1 = (v * 1000.0).round() / 1000.0;
    }
    n.params.insert("loras".into(), json!(rows.iter().map(|(f, s)| json!([f, s])).collect::<Vec<_>>()));
    repaint();
}

pub fn remove_lora(app: &mut App, id: u64, row: usize) {
    let Some(n) = app.graph.node_mut(id) else {
        return;
    };
    let mut rows = n.loras();
    if row < rows.len() {
        rows.remove(row);
    }
    n.params.insert("loras".into(), json!(rows.iter().map(|(f, s)| json!([f, s])).collect::<Vec<_>>()));
    save(app);
    repaint();
}

// ---------------------------------------------------------------- the loaders' files

const IMAGE_EXTS: &[&str] = &["png", "jpg", "jpeg", "webp", "bmp", "gif"];
const VIDEO_EXTS: &[&str] = &["mp4", "mov", "webm", "mkv", "avi", "m4v"];
const AUDIO_EXTS: &[&str] = &["wav", "mp3", "flac", "m4a", "aac", "ogg", "opus"];

fn exts_of(kind: &str) -> &'static [&'static str] {
    match kind {
        "video" => VIDEO_EXTS,
        "audio" => AUDIO_EXTS,
        _ => IMAGE_EXTS,
    }
}

pub(crate) fn has_ext(path: &std::path::Path, exts: &[&str]) -> bool {
    path.extension().and_then(|e| e.to_str()).is_some_and(|e| exts.contains(&e.to_ascii_lowercase().as_str()))
}

fn is_video(path: &std::path::Path) -> bool {
    has_ext(path, VIDEO_EXTS)
}

fn is_audio(path: &std::path::Path) -> bool {
    has_ext(path, AUDIO_EXTS)
}

/// The loader of a kind of file.
fn loader_of(path: &std::path::Path) -> Option<Op> {
    if crate::app::is_image(path) {
        Some(Op::LoadImage)
    } else if is_video(path) {
        Some(Op::LoadVideo)
    } else if is_audio(path) {
        Some(Op::LoadAudio)
    } else {
        None
    }
}

/// A name for a file put in the inputs folder: its own (made safe); taken by another file, with " (2)", " (3)" …
/// added. The same bytes under that name: that file.
fn free_name(dir: &std::path::Path, name: &str, same: impl Fn(&std::path::Path) -> bool) -> String {
    let safe = crate::app::safe_name(name.trim());
    let safe = if safe.is_empty() { "input.png".to_owned() } else { safe };
    let (stem, ext) = match safe.rsplit_once('.') {
        Some((s, e)) if !s.is_empty() => (s.to_owned(), format!(".{e}")),
        _ => (safe.clone(), String::new()),
    };
    for k in 1.. {
        let candidate = if k == 1 { safe.clone() } else { format!("{stem} ({k}){ext}") };
        let path = dir.join(&candidate);
        if !path.exists() || same(&path) {
            return candidate;
        }
    }
    unreachable!()
}

/// Whether two files hold the same bytes.
fn same_file(a: &std::path::Path, b: &std::path::Path) -> bool {
    use std::io::Read;
    let (Ok(ma), Ok(mb)) = (std::fs::metadata(a), std::fs::metadata(b)) else {
        return false;
    };
    if ma.len() != mb.len() {
        return false;
    }
    let (Ok(mut fa), Ok(mut fb)) = (std::fs::File::open(a), std::fs::File::open(b)) else {
        return false;
    };
    let (mut ba, mut bb) = (vec![0u8; 1 << 20], vec![0u8; 1 << 20]);
    loop {
        let n = match fa.read(&mut ba) {
            Ok(0) => return true,
            Ok(n) => n,
            Err(_) => return false,
        };
        if fb.read_exact(&mut bb[..n]).is_err() || ba[..n] != bb[..n] {
            return false;
        }
    }
}

/// Puts bytes in the inputs folder under (about) `name`; the file's name there.
pub fn store_input(dir: &std::path::Path, bytes: &[u8], name: &str) -> Result<String, String> {
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    let file = free_name(dir, name, |p| std::fs::metadata(p).is_ok_and(|m| m.len() == bytes.len() as u64) && std::fs::read(p).is_ok_and(|b| b == bytes));
    let path = dir.join(&file);
    if !path.exists() {
        std::fs::write(&path, bytes).map_err(|e| e.to_string())?;
        crate::outputs::touch();
    }
    Ok(file)
}

/// Copies a file into the inputs folder (a clone where the disk can); the name it has there. One already there stays.
pub fn import_file(dir: &std::path::Path, path: &std::path::Path) -> Result<String, String> {
    if path.parent() == Some(dir) {
        return Ok(path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default());
    }
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let file = free_name(dir, &name, |p| same_file(p, path));
    let to = dir.join(&file);
    if !to.exists() {
        std::fs::copy(path, &to).map_err(|e| e.to_string())?;
        crate::outputs::touch();
    }
    Ok(file)
}

/// Load Image reads `file` of the inputs folder (with this mask painted on it, if any): its picture replaces the one
/// it had.
pub fn load_image(app: &mut App, id: u64, file: String, mask: Option<GrayImage>) {
    let path = input_path(app, &file);
    let tab = app.graph.tab;
    if let Some(n) = app.graph.node_mut(id) {
        n.params.insert("image".into(), json!(file));
    }
    app.spawn(move |task| {
        let made = std::fs::read(&path).map_err(|e| e.to_string()).and_then(|bytes| pics::texture(&bytes, pics::CANVAS).map(|(pic, natural)| InImage { name: file.clone(), bytes: Arc::new(bytes), natural, pic: Some(pic) }));
        task.post(move |app| {
            app.in_tab(tab, move |app| {
                match (made, app.graph.node(id).filter(|n| n.input_file() == file).is_some()) {
                    (Ok(input), true) => {
                        if app.graph.editor.as_ref().is_some_and(|e| e.node == id) {
                            close_editor(app);
                        }
                        let mask = mask.map(|m| {
                            let (w, h) = m.dimensions();
                            jobs::new_mask(w, h, m.into_raw())
                        });
                        let Some(n) = app.graph.node_mut(id) else { return };
                        let old = std::mem::replace(&mut n.images, vec![Loaded { input, file, mask }]);
                        n.state = State::Idle;
                        for l in old {
                            l.input.release();
                            if let Some(m) = l.mask {
                                m.release();
                            }
                        }
                        save_auto(app);
                    }
                    // (another file was chosen meanwhile)
                    (Ok(input), false) => input.release(),
                    (Err(e), _) => app.graph.note = Some(format!("{file}：{e}")),
                }
                repaint();
            });
        });
    });
}

/// A loader reads another file of the inputs folder.
pub fn choose_file(app: &mut App, id: u64, file: String) {
    let Some(op) = app.graph.node(id).map(|n| n.op) else { return };
    match op {
        Op::LoadImage => load_image(app, id, file, None),
        _ => {
            if let (Some(k), Some(n)) = (loader_key(op), app.graph.node_mut(id)) {
                n.params.insert(k.into(), json!(file));
                n.state = State::Idle;
            }
        }
    }
    save(app);
    repaint();
}

/// A picture's bytes (pasted, dropped) into the inputs folder, and a Load Image reads it.
pub fn put_image(app: &mut App, id: u64, bytes: Arc<Vec<u8>>, name: String) {
    let dir = app.inputs_dir();
    let tab = app.graph.tab;
    app.spawn(move |task| {
        let stored = store_input(&dir, &bytes, &name);
        task.post(move |app| {
            app.in_tab(tab, move |app| match stored {
                Ok(file) => choose_file(app, id, file),
                Err(e) => {
                    app.graph.note = Some(format!("{name}：{e}"));
                    repaint();
                }
            });
        });
    });
}

/// A file (uploaded, dropped) into the inputs folder, and the loader `id` reads it.
pub fn put_file(app: &mut App, id: u64, path: PathBuf) {
    let dir = app.inputs_dir();
    let tab = app.graph.tab;
    app.spawn(move |task| {
        let stored = import_file(&dir, &path);
        task.post(move |app| {
            app.in_tab(tab, move |app| match stored {
                Ok(file) => choose_file(app, id, file),
                Err(e) => {
                    app.graph.note = Some(format!("{}：{e}", path.display()));
                    repaint();
                }
            });
        });
    });
}

/// Takes the mask off a Load Image's picture.
pub fn clear_mask(app: &mut App, id: u64) {
    if app.graph.editor.as_ref().is_some_and(|e| e.node == id) {
        close_editor(app);
    }
    if let Some(l) = app.graph.node_mut(id).and_then(|n| n.images.first_mut())
        && let Some(m) = l.mask.take()
    {
        m.release();
    }
    save(app);
    repaint();
}

/// Files dropped on the window: each into a loader of its kind, the selected one for the first (else new ones,
/// side by side).
pub fn drop_files(app: &mut App, paths: Vec<PathBuf>) {
    let mut selected = app.graph.selected().and_then(|id| app.graph.node(id).map(|n| (id, n.op)));
    let mut k = 0.0;
    for path in paths {
        let Some(op) = loader_of(&path) else { continue };
        let id = match selected {
            Some((id, o)) if o == op => {
                selected = None;
                id
            }
            _ => {
                let at = add_spot(app, op).map(|(x, y)| (x + k * 32.0, y + k * 32.0));
                k += 1.0;
                add_node(app, op, at)
            }
        };
        put_file(app, id, path);
    }
    repaint();
}

/// Where [`add_node`] would put a node (the view's middle).
fn add_spot(app: &App, op: Op) -> Option<(f32, f32)> {
    let g = &app.graph;
    let (w, h) = view_rect().map(|r| (r.w, r.h)).unwrap_or((900.0, 600.0));
    Some(((w * 0.45 - g.pan.0) / g.zoom - def(op).width * 0.5, (h * 0.35 - g.pan.1) / g.zoom - 80.0))
}

/// The file dialog of a loader (Upload): the file chosen goes into the inputs folder and the loader reads it.
pub fn upload(app: &mut App, id: u64) {
    let op = app.graph.node(id).map(|n| n.op);
    let tab = app.graph.tab;
    app.spawn(move |task| {
        let dialog = match op {
            Some(Op::LoadVideo) => rfd::FileDialog::new().add_filter("视频", VIDEO_EXTS),
            Some(Op::LoadAudio) => rfd::FileDialog::new().add_filter("音频", AUDIO_EXTS),
            _ => rfd::FileDialog::new().add_filter("图片", IMAGE_EXTS),
        };
        if let Some(path) = dialog.pick_file() {
            task.post(move |app| {
                app.in_tab(tab, move |app| put_file(app, id, path));
            });
        }
    });
}

/// ⌘V: nodes copied (⌘C, here or in another window) where the pointer is; else the clipboard's picture into the
/// selected Load Image, or a new one. `keep_inputs` (⌘⇧V): the copies keep the wires coming into them, as ComfyUI's;
/// `at`: where on the canvas (the pointer, for `None`).
pub fn paste(app: &mut App, keep_inputs: bool, at: Option<(f32, f32)>) {
    let into = app.graph.selected().filter(|id| app.graph.node(*id).is_some_and(|n| n.op == Op::LoadImage));
    let tab = app.graph.tab;
    app.spawn(move |task| {
        let mut clip = arboard::Clipboard::new().ok();
        let text = clip.as_mut().and_then(|c| c.get_text().ok()).filter(|t| is_clip(t));
        let got = if text.is_some() { None } else { clip.as_mut().and_then(|c| c.get_image().ok()).map(|img| imgops::png_rgba(img.width as u32, img.height as u32, &img.bytes)) };
        task.post(move |app| {
            app.in_tab(tab, move |app| match (text, got) {
                (Some(text), _) => {
                    let at = at.unwrap_or(app.graph.hover);
                    paste_items(app, &text, Some(at), keep_inputs);
                }
                (None, Some(png)) => {
                    let id = into.unwrap_or_else(|| add_node(app, Op::LoadImage, None));
                    let name = format!("粘贴 {}.png", jobs::timestamp());
                    put_image(app, id, Arc::new(png), name);
                }
                (None, None) => {
                    app.graph.note = Some("剪贴板里没有节点或图片".into());
                    repaint();
                }
            });
        });
    });
}

/// ⌘C: what is selected, onto the clipboard as text (⌘V puts it in any workflow).
pub fn copy(app: &mut App) {
    let ids = app.graph.sel.clone();
    let Some(text) = copy_items(app, &ids) else { return };
    app.spawn(move |_| {
        if let Ok(mut c) = arboard::Clipboard::new() {
            let _ = c.set_text(text);
        }
    });
}

/// A button widget pressed.
pub fn press_button(app: &mut App, id: u64, key: &str) {
    match key {
        "upload" => upload(app, id),
        "layout" => open_editor(app, id, EditorKind::Layout),
        "advanced" => open_editor(app, id, EditorKind::Advanced),
        _ => {}
    }
}

// ---------------------------------------------------------------- the modal editors

/// A Load Image picture's mask (while it is in the editor: on that page).
pub fn mask_of<'a>(app: &'a App, n: &'a Node, index: usize) -> Option<&'a Paint> {
    match &app.graph.editor {
        Some(e) if e.node == n.id && e.kind == EditorKind::Mask && e.image == index => app.media.get(&e.page).and_then(|m| m.mask.as_ref()),
        _ => n.images.get(index).and_then(|l| l.mask.as_ref()),
    }
}

pub fn layout_of(app: &App, n: &Node) -> Vec<LayoutBox> {
    match &app.graph.editor {
        Some(e) if e.node == n.id && e.kind == EditorKind::Layout => app.text_of(e.page).layout,
        _ => n.layout.clone(),
    }
}

/// Opens a picture's mask (Load Image), an encoder's boxes or a loader's precision and acceleration.
pub fn open_editor(app: &mut App, id: u64, kind: EditorKind) {
    close_editor(app);
    let Some(n) = app.graph.node_mut(id) else {
        return;
    };
    match (kind, n.op) {
        (EditorKind::Mask, Op::LoadImage) => {
            let index = 0;
            let Some(l) = n.images.get_mut(index) else {
                app.graph.note = Some("先选一张图，再涂遮罩".into());
                repaint();
                return;
            };
            if l.mask.is_none() {
                let (w, h) = imgops::canvas_size(l.input.natural, 1024);
                let px = imgops::mask_from_alpha(&l.input.bytes, w, h).unwrap_or_else(|| vec![0; (w * h) as usize]);
                l.mask = Some(jobs::new_mask(w, h, px));
            }
            let media = Media { init: Some(l.input.clone()), mask: l.mask.take(), ..Media::fresh() };
            let page = Page::Inpaint;
            let stash_media = app.media.insert(page, media);
            app.graph.editor = Some(Editor { node: id, kind, page, image: index, stash_text: None, stash_media });
        }
        (EditorKind::Layout, Op::EncodeMoss) => {
            let boxes = std::mem::take(&mut n.layout);
            let page = Page::Layout;
            let mut text = app.text_of(page);
            let stash = text.clone();
            text.layout = boxes;
            app.saved.pages.insert(page, text);
            let stash_media = app.media.insert(page, Media::fresh());
            app.graph.editor = Some(Editor { node: id, kind, page, image: 0, stash_text: Some(stash), stash_media });
        }
        // (its values live on the node: nothing to swap)
        (EditorKind::Advanced, Op::LoadModel | Op::LoadTe | Op::LoadVae | Op::TextGen) => app.graph.editor = Some(Editor { node: id, kind, page: Page::Text, image: 0, stash_text: None, stash_media: None }),
        _ => return,
    }
    app.graph.select(id);
    repaint();
}

/// Puts what the editor changed back in the node, and the page's own state back on the page.
pub fn close_editor(app: &mut App) {
    let Some(e) = app.graph.editor.take() else {
        return;
    };
    if e.kind == EditorKind::Advanced {
        save(app);
        repaint();
        return;
    }
    let mut media = app.media.remove(&e.page).unwrap_or_else(Media::fresh);
    if let Some(m) = e.stash_media {
        app.media.insert(e.page, m);
    }
    let boxes = e.stash_text.map(|stash| std::mem::replace(app.text(e.page), stash).layout);
    // (the picture is the node's own: shared, not released)
    media.init = None;
    match (e.kind, app.graph.node_mut(e.node)) {
        (EditorKind::Mask, Some(n)) => match n.images.get_mut(e.image) {
            Some(l) => l.mask = media.mask.take(),
            None => {}
        },
        (EditorKind::Layout, Some(n)) => n.layout = boxes.unwrap_or_default(),
        _ => {}
    }
    release_media(media);
    save(app);
    repaint();
}

// ---------------------------------------------------------------- letting go of pictures

fn release_job(j: crate::app::Job) {
    if let Some(p) = j.image {
        p.release();
    }
    if let Some(p) = j.preview {
        p.release();
    }
}

pub fn release_shown(app: &mut App, job: Option<u64>) {
    let Some(job) = job else { return };
    if app.viewer == Some(crate::app::ViewTarget::Job(job)) {
        app.viewer = None;
    }
    if let Some(j) = app.jobs.remove(&job) {
        release_job(j);
    }
}

fn release_media(m: Media) {
    for r in m.refs {
        r.release();
    }
    for i in [m.init, m.color_source, m.depth].into_iter().flatten() {
        i.release();
    }
    for p in [m.mask, m.color].into_iter().flatten() {
        p.release();
    }
}

/// A finished job to show a picture made here (a local node's), its PNG and the file it went to.
pub fn show_job(app: &mut App, pic: Pic, natural: (u32, u32), png: Arc<Vec<u8>>, file: Option<PathBuf>, ms: u64) -> u64 {
    let job = app.next_key();
    app.jobs.insert(job, crate::app::Job { state: "done".into(), image: Some(pic), natural: Some(natural), bytes: Some(png), file, total_ms: Some(ms), ..crate::app::Job::default() });
    job
}

#[cfg(test)]
mod tests;
