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

mod ability;
mod arrange;
mod before;
mod bypass;
mod defs;
mod expr;
mod file;
mod follow;
mod history;
mod items;
pub mod library;
pub mod local;
pub use local::ffmpeg;
pub use n_doc::words;
pub use n_media::{Pcm, load_pcm, mp4_bytes, wav_bytes};
pub mod marks;
#[cfg(feature = "web")]
pub mod mirror;
mod more;
pub mod n_api;
pub mod n_custom;
mod n_doc;
mod n_image;
pub mod n_media;
pub(crate) mod n_mesh;
mod n_save;
mod n_text;
mod names;
pub mod needs;
pub mod own;
pub mod remote;
pub mod rules;
mod run;
pub mod shapes;
pub mod tool;

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;
use std::time::Instant;

use fluent::el::repaint;
use fluent::{Rect, rect};
use image::{GrayImage, RgbaImage};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::app::{App, InImage, Media, Paint};
use crate::conn;
use crate::form::{self, LayoutBox, Page};
use crate::imgops;
use crate::jobs;
use crate::light::{Img, Light};
use crate::pics::{self, Pic};

pub use ability::Do;
pub use arrange::{Arrange, TIDY_MOST, Tidied, align_sel, can_align, tidy, tidy_gap};
pub use bypass::{toggle_bypass, toggle_bypass_sel};
pub use defs::*;
pub use follow::{file_of, label_of, model_of, name_of, option_for, refresh_families};
pub use marks::{path_of, set_path};
#[cfg(test)]
pub use before::is as is_before;
#[cfg(test)]
pub use file::WAITS;
pub use file::{unserved, ServiceNode, add_chain, closed_path, copy_items, delete_tab_file, is_clip, is_workflow, load_tab, outline_of, paste_items, origin_of, renewed, start_fresh, save, save_auto, services_in, services_of, tab_path, trash_tab_file, workflow_bytes};
#[cfg(any(feature = "desktop", test))]
pub use file::tools_graph_in;
#[cfg(test)]
pub use history::history_start_for_tests;
pub use history::{History, can_in_editor, go_in_editor, mark_of, redo, settle, undo};
pub use items::*;
pub use more::option_lines;
pub use run::{clear_done, clear_queue, enqueue, enqueue_to, enqueue_tool, go_on, queued, running_tab, stop, withdraw};
pub use tool::slot_label;

// ---------------------------------------------------------------- what flows

/// Pixels: RGBA for an image, one byte a pixel for a mask (255 = masked, as ComfyUI's 1.0).
#[derive(Clone, Debug)]
pub struct Px {
    pub w: u32,
    pub h: u32,
    pub px: Arc<Vec<u8>>,
    pub hash: u64,
    /// Of an image of light (HDR) what it is; `px` is how it is shown then, which is what everything has that works in 8 bits.
    pub light: Option<Arc<Light>>,
}

impl Px {
    fn of(w: u32, h: u32, px: Vec<u8>) -> Px {
        Px::shared(w, h, Arc::new(px))
    }
    pub fn rgba(img: RgbaImage) -> Px {
        let (w, h) = img.dimensions();
        Px::of(w, h, img.into_raw())
    }
    /// RGBA pixels already held elsewhere (a result's, kept for showing it), shared.
    pub fn shared(w: u32, h: u32, px: Arc<Vec<u8>>) -> Px {
        let hash = imgops::hash64(&px) ^ ((w as u64) << 32 | h as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        Px { w, h, px, hash, light: None }
    }
    pub fn lit(l: Light) -> Px {
        let (w, h) = l.size();
        let look = l.look(0.0);
        let hash = imgops::hash64(bytemuck::cast_slice(l.img.as_raw())) ^ u64::from(l.gain.to_bits());
        Px { hash: Px::rgba(look.clone()).hash ^ hash.rotate_left(17), light: Some(Arc::new(l)), w, h, px: Arc::new(look.into_raw()) }
    }
    pub fn of_img(img: Img) -> Px {
        match img {
            Img::Byte(i) => Px::rgba(i),
            Img::Light(l) => Px::lit(l),
        }
    }
    /// As it is: of light, or in 8 bits.
    pub fn img(&self) -> Img {
        self.light.as_ref().map_or_else(|| Img::Byte(self.to_rgba()), |l| Img::Light((**l).clone()))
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

/// What a slot carries: a list of its type (a model, a text encoder or a VAE: one).
#[derive(Clone, Debug)]
pub enum Data {
    Image(Vec<Px>),
    Mask(Vec<Px>),
    Text(Vec<String>),
    Video(Vec<(PathBuf, u64)>),
    Audio(Vec<(PathBuf, u64)>),
    /// Files of one of the other kinds ([`Ty::is_files`]), and hashes of what is in them.
    Files(Ty, Vec<(PathBuf, u64)>),
    Number(Vec<f64>),
    Bool(Vec<bool>),
    /// What stays in the backend, of one of the library's types (see `remote`).
    Held(&'static str, Arc<remote::Remote>),
}

impl Data {
    pub fn ty(&self) -> Ty {
        match self {
            Data::Image(_) => Ty::Image,
            Data::Mask(_) => Ty::Mask,
            Data::Text(_) => Ty::Text,
            Data::Video(_) => Ty::Video,
            Data::Audio(_) => Ty::Audio,
            Data::Files(t, _) => *t,
            Data::Number(_) => Ty::Number,
            Data::Bool(_) => Ty::Bool,
            Data::Held(t, _) => Ty::Held(t),
        }
    }
    pub fn len(&self) -> usize {
        match self {
            Data::Image(v) | Data::Mask(v) => v.len(),
            Data::Text(v) => v.len(),
            Data::Video(v) | Data::Audio(v) | Data::Files(_, v) => v.len(),
            Data::Number(v) => v.len(),
            Data::Bool(v) => v.len(),
            // (a list of the backend's: as long as it makes it)
            Data::Held(..) => 1,
        }
    }
    pub fn hash(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mut mix = |x: u64| h = (h ^ x).wrapping_mul(0x0000_0100_0000_01B3);
        match self {
            Data::Image(v) | Data::Mask(v) => v.iter().for_each(|p| mix(p.hash)),
            Data::Text(v) => v.iter().for_each(|s| mix(imgops::fnv64(s.as_bytes()))),
            Data::Video(v) | Data::Audio(v) | Data::Files(_, v) => v.iter().for_each(|(_, x)| mix(*x)),
            Data::Number(v) => v.iter().for_each(|x| mix(x.to_bits())),
            Data::Bool(v) => v.iter().for_each(|x| mix(u64::from(*x) + 7)),
            Data::Held(_, r) => mix(r.hash),
        }
        mix(imgops::fnv64(self.ty().key().as_bytes()));
        mix(self.len() as u64);
        h
    }
}

impl Data {
    /// The output of a backend node it stands for (a model, a conditioning, a latent, ...).
    pub fn remote(&self) -> Option<&remote::Remote> {
        match self {
            Data::Held(_, r) => Some(r),
            _ => None,
        }
    }

    /// What it is as an input of type `to` takes it (see [`Ty::fits`]): numbers and true / false written out into a
    /// text, true / false as 1 or 0 into a number; `None`: it does not fit.
    pub fn convert(self, to: Ty) -> Option<Data> {
        match (self, to) {
            (x, t) if x.ty() == t || t == Ty::Any => Some(x),
            (Data::Number(v), Ty::Text) => Some(Data::Text(v.iter().map(|x| number_text(*x)).collect())),
            (Data::Bool(v), Ty::Text) => Some(Data::Text(v.iter().map(|b| b.to_string()).collect())),
            (Data::Video(v) | Data::Audio(v) | Data::Files(_, v), Ty::File) => Some(Data::Files(Ty::File, v)),
            (Data::Mask(v), Ty::Image) => Some(Data::Image(v.iter().map(|p| Px::rgba(crate::ops::mask_to_image(&p.to_gray()))).collect())),
            (Data::Bool(v), Ty::Number) => Some(Data::Number(v.iter().map(|b| f64::from(u8::from(*b))).collect())),
            _ => None,
        }
    }

    /// Each item in words (numbers, texts, true / false as they are; of what the backend makes: what is known of it), for
    /// what shows a value or works on any kind (Preview, Preview as text, Compare).
    pub fn words(&self) -> Vec<String> {
        match self {
            Data::Text(v) => v.clone(),
            Data::Number(v) => v.iter().map(|x| number_text(*x)).collect(),
            Data::Bool(v) => v.iter().map(|b| b.to_string()).collect(),
            Data::Image(v) | Data::Mask(v) => v.iter().map(|p| format!("{} {}×{}{}", self.ty().name(), p.w, p.h, if p.light.is_some() { " HDR" } else { "" })).collect(),
            Data::Video(v) | Data::Audio(v) | Data::Files(_, v) => v.iter().map(|(p, _)| p.file_name().map(|f| f.to_string_lossy().into_owned()).unwrap_or_default()).collect(),
            Data::Held(_, r) => r.told(self.ty()),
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

/// A node's values, by name, and which state of them this is: every change makes a new one, so that what was worked out from
/// them stands for as long as the number does (see [`geom`]).
#[derive(Clone, Debug, Default)]
pub struct Params {
    values: BTreeMap<String, Value>,
    /// 0: none of them ever.
    state: u64,
}

impl Params {
    pub fn new() -> Self {
        Self::default()
    }

    fn next_state() -> u64 {
        static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        LAST.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1
    }
}

impl std::ops::Deref for Params {
    type Target = BTreeMap<String, Value>;
    fn deref(&self) -> &Self::Target {
        &self.values
    }
}

impl std::ops::DerefMut for Params {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.state = Self::next_state();
        &mut self.values
    }
}

impl PartialEq for Params {
    fn eq(&self, other: &Self) -> bool {
        self.state == other.state || self.values == other.values
    }
}

impl From<BTreeMap<String, Value>> for Params {
    fn from(values: BTreeMap<String, Value>) -> Self {
        Self { values, state: Self::next_state() }
    }
}

impl FromIterator<(String, Value)> for Params {
    fn from_iter<I: IntoIterator<Item = (String, Value)>>(values: I) -> Self {
        BTreeMap::from_iter(values).into()
    }
}

impl IntoIterator for Params {
    type Item = (String, Value);
    type IntoIter = std::collections::btree_map::IntoIter<String, Value>;
    fn into_iter(self) -> Self::IntoIter {
        self.values.into_iter()
    }
}

impl<'a> IntoIterator for &'a Params {
    type Item = (&'a String, &'a Value);
    type IntoIter = std::collections::btree_map::Iter<'a, String, Value>;
    fn into_iter(self) -> Self::IntoIter {
        self.values.iter()
    }
}

impl Serialize for Params {
    fn serialize<S: serde::Serializer>(&self, to: S) -> Result<S::Ok, S::Error> {
        self.values.serialize(to)
    }
}

impl<'de> Deserialize<'de> for Params {
    fn deserialize<D: serde::Deserializer<'de>>(from: D) -> Result<Self, D::Error> {
        BTreeMap::deserialize(from).map(Self::from)
    }
}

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
    /// What the file it came from said of its plugin and its models.
    pub from: Arc<needs::From>,
    /// The encoder's layout boxes (MOSS-Image).
    pub layout: Vec<LayoutBox>,
    /// Its inputs, options and outputs that are not there now: by the library's rules, or (an API node's) because its provider has nothing
    /// for them (see [`refresh_families`]).
    pub lacks: Arc<HashSet<&'static str>>,
    /// What the library's rules say of it besides, and the model it goes by (see `follow`).
    pub told: Arc<follow::Told>,
    pub model: follow::Model,
    /// Load Image's picture (its `image` widget's file, loaded).
    pub images: Vec<Loaded>,
    /// That picture is being read from its file.
    pub reading: bool,
    /// Which inputs / outputs have a wire (bit per slot; see [`refresh_families`]): a slot its family does not use
    /// still shows while wired.
    pub wired_in: Wired,
    pub wired_out: Wired,
    /// What each output carries, once made.
    pub outs: Vec<Option<Data>>,
    /// The jobs whose pictures (or videos) the node shows: its results, or what it was given to show.
    pub shown: Vec<u64>,
    /// Text it shows (Output with a Text input).
    pub texts: Vec<String>,
    /// What was last answered to the request the user wrote in it, as its settings show it.
    pub said: Option<Arc<Value>>,
    pub made_from: u64,
    /// The pack it is in (0: the workflow itself).
    pub pack: u64,
    /// Shown as its title bar only (ComfyUI's collapsed node).
    pub collapsed: bool,
    /// A run goes past it (ComfyUI's bypassed node, see `bypass`).
    pub bypassed: bool,
    pub state: State,
    /// The job under way, the jobs of the node's run under way, and how far they are (done, all).
    pub job: Option<u64>,
    pub pending: Vec<u64>,
    pub progress: (usize, usize),
    pub ms: Option<u64>,
    /// `korat-web`: the picture and the mask it was last asked to read (the server), the files it is about to show (the page). See [`mirror`].
    #[cfg(feature = "web")]
    pub read_as: String,
    #[cfg(feature = "web")]
    pub coming: Vec<PathBuf>,
    /// Where its parts were found to be, and what of the node that was worked out from ([`geom`]).
    placed: std::cell::RefCell<Option<(Placing, Rc<Geom>, f32)>>,
}

/// A bit a slot: whether it has a wire.
pub type Wired = u128;

/// All that says where a node's parts are, open: compared before what was worked out from it is taken again.
#[derive(Clone)]
struct Placing {
    op: Op,
    at: [f32; 4],
    params: u64,
    wired: (Wired, Wired),
    lacks: Arc<HashSet<&'static str>>,
}

impl Placing {
    fn holds(&self, n: &Node) -> bool {
        self.op == n.op && self.at == [n.x, n.y, n.w, n.h] && self.params == n.params.state && self.wired == (n.wired_in, n.wired_out) && Arc::ptr_eq(&self.lacks, &n.lacks)
    }
}

impl Node {
    fn new(id: u64, op: Op, x: f32, y: f32) -> Self {
        let mut params = Params::new();
        for w in &def(op).widgets {
            let v = match w.key() {
                // (a float, as every seed the queue moves on: an integer one would read as another request once)
                "seed" => json!(new_seed(op)),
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
        params.extend(own::started(op).map(|v| (own::KEY.to_owned(), v)));
        Node {
            id,
            op,
            x,
            y,
            w: 0.0,
            h: 0.0,
            title: String::new(),
            params,
            from: Arc::default(),
            layout: Vec::new(),
            lacks: Arc::default(),
            told: Arc::default(),
            model: follow::Model::default(),
            images: Vec::new(),
            reading: false,
            wired_in: 0,
            wired_out: 0,
            outs: Vec::new(),
            shown: Vec::new(),
            texts: Vec::new(),
            said: None,
            made_from: 0,
            pack: 0,
            collapsed: false,
            bypassed: false,
            state: State::Idle,
            job: None,
            pending: Vec::new(),
            progress: (0, 0),
            ms: None,
            #[cfg(feature = "web")]
            read_as: String::new(),
            #[cfg(feature = "web")]
            coming: Vec::new(),
            placed: Default::default(),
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
        self.fam().to_owned()
    }

    fn fam(&self) -> &str {
        self.params.get(FAM_KEY).and_then(Value::as_str).unwrap_or("")
    }

    fn wired(&self, i: usize) -> bool {
        self.wired_in >> i.min(127) & 1 == 1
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
        if self.lacks.contains(s.key) || (s.grow && i > 0 && !self.wired(i - 1)) {
            return false;
        }
        s.widget.is_none_or(|w| self.shows_widget(w))
    }

    /// Whether it cannot run without an input: one that is there and not optional.
    pub fn needs(&self, s: &SlotDef) -> bool {
        !s.optional && !self.lacks.contains(s.key)
    }

    /// Whether a widget shows with the node's values and wires.
    pub fn shows_widget(&self, key: &str) -> bool {
        !self.lacks.contains(key) && n_api::shows(self, key)
    }

    /// Whether an option is put away: one of the advanced ones while these are not open. One that is not as it starts, one that was set since they were
    /// closed and one with a wire are there all the same: nothing that matters is out of sight.
    pub fn tucks(&self, w: &W) -> bool {
        let key = w.key();
        if !def(self.op).more(key).is_some_and(|m| m.advanced) || self.widget_wired(key) {
            return false;
        }
        match self.params.get(REST) {
            Some(Value::Bool(true)) => return false,
            Some(Value::Array(l)) if l.iter().any(|k| k == key) => return false,
            _ => {}
        }
        let start = own::on(self, w).default_value();
        self.params.get(key).is_none_or(|v| own::same(v, &start))
    }

    /// Whether its advanced options are open.
    pub fn rest_open(&self) -> bool {
        self.params.get(REST) == Some(&Value::Bool(true))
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
        let out = |k: usize| self.wired_out >> k.min(127) & 1 == 1;
        def(self.op).outputs.get(i).is_some_and(|s| !self.lacks.contains(s.key) && s.with.is_none_or(|p| self.wired(p)) && (!s.grow || i == 0 || out(i - 1))) || out(i)
    }
}

/// A seed drawn for a node: one its model takes, as a float (every seed the queue moves on is one: an integer would read
/// as another request once).
pub fn new_seed(op: Op) -> f64 {
    let most = def(op).widgets.iter().find_map(|w| if let W::Int { key: "seed", max, .. } = w { Some(*max) } else { None }).unwrap_or(SEED_MAX);
    fastrand::u64(0..(most as u64).saturating_add(1).min(1 << 48)) as f64
}

/// The input that feeds a widget (ComfyUI's widget input).
pub fn widget_input(op: impl Made, key: &str) -> Option<usize> {
    def(op).inputs.iter().position(|s| s.widget == Some(key))
}

/// The loaders that hand on their file as it is (all but Load Image).
pub fn loads_file(op: Op) -> bool {
    matches!(def(op).ability(), Some(Do::LoadVideo | Do::LoadAudio | Do::LoadMesh | Do::Load3d | Do::LoadFile))
}

/// The widget naming a loader's file.
pub fn loader_key(op: Op) -> Option<&'static str> {
    let d = def(op);
    d.ability()?;
    d.widgets.iter().find_map(|w| if let W::Combo { key, src: Src::Inputs(_), .. } = w { Some(*key) } else { None })
}

pub fn lora_list(p: &Params) -> Vec<(String, f64)> {
    p.get("loras").and_then(Value::as_array).map(|a| a.iter().filter_map(|r| Some((r.get(0)?.as_str()?.to_owned(), r.get(1).and_then(Value::as_f64).unwrap_or(1.0)))).collect()).unwrap_or_default()
}

/// The LoRA rows whole: [file, strength, {what else it has}].
fn lora_rows(p: &Params) -> Vec<Value> {
    p.get("loras").and_then(Value::as_array).map(|a| a.iter().filter(|r| r[0].is_string()).cloned().collect()).unwrap_or_default()
}

/// The LoRAs of a language model service as its backend takes them: [file, strength], or by name with what else is set.
pub fn loras_sent(p: &Params) -> Vec<Value> {
    let one = |r: Value| match r[2].as_object().filter(|o| !o.is_empty()) {
        Some(more) => {
            let mut o = json!({"file": r[0], "strength": r[1].as_f64().unwrap_or(1.0)});
            o.as_object_mut().into_iter().for_each(|o| o.extend(more.clone()));
            o
        }
        None => json!([r[0], r[1].as_f64().unwrap_or(1.0)]),
    };
    lora_rows(p).into_iter().filter(|r| r[0] != "").map(one).collect()
}

/// What a LoRA has besides its strength.
pub fn lora_has<'a>(n: &'a Node, row: usize, key: &str) -> &'a Value {
    n.params.get("loras").map_or(&Value::Null, |l| &l[row][2][key])
}

/// Sets something of a LoRA's (null: as it starts).
pub fn set_lora_has(app: &mut App, id: u64, row: usize, key: &str, v: Value) {
    let Some(n) = app.graph.node_mut(id) else { return };
    let mut rows = lora_rows(&n.params);
    if let Some(r) = rows.get_mut(row).and_then(Value::as_array_mut) {
        r.resize(3, json!({}));
        match r[2].as_object_mut() {
            Some(o) if v.is_null() => drop(o.remove(key)),
            Some(o) => drop(o.insert(key.to_owned(), v)),
            None => {}
        }
    }
    n.params.insert("loras".into(), json!(rows));
    repaint();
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
    /// The picture of the loader at hand is still being read (the workflow was opened a moment ago).
    Picture,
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
    pub tool: Option<ToolCall>,
    /// The workflow as it was when this was queued, for the files it makes ([`origin_of`]).
    pub origin: Option<Arc<str>>,
}

/// What a tool's run answers: its results, or why there are none.
pub type ToolReply = std::sync::mpsc::Sender<Result<Vec<Data>, String>>;

/// A call of an MCP tool node: its parameters' values, and who waits for the results. One that goes without an answer
/// was stopped here (its run, the queue, its tab): who waits sees nobody is left to answer.
pub struct ToolCall {
    pub node: u64,
    pub values: Vec<Option<Data>>,
    pub reply: Option<ToolReply>,
}

impl ToolCall {
    pub fn answer(&mut self, r: Result<Vec<Data>, String>) {
        if let Some(tx) = self.reply.take() {
            let _ = tx.send(r);
        }
    }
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
    /// The run is a tool's call.
    pub tool: Option<ToolCall>,
    pub origin: Option<Arc<str>>,
}

#[derive(Clone, Debug)]
pub struct Finished {
    pub no: u64,
    pub label: String,
    pub words: String,
    pub ok: bool,
    /// It did not end by itself: somebody stopped it.
    pub stopped: bool,
    /// The files of what it showed and saved, in the order it made them.
    pub made: Vec<PathBuf>,
    /// Where it went wrong.
    pub wrong: Option<Wrong>,
    /// The how-manieth of all runs of all tabs it was to end.
    pub ended: u64,
}

impl Finished {
    /// What the notice says of it.
    pub fn told(&self) -> String {
        format!("#{} {}", self.no, self.words)
    }
}

/// What a run failed of: the node, what it is called, and all that was said.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Wrong {
    pub node: u64,
    pub name: String,
    pub why: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EditorKind {
    Mask,
    Layout,
    /// The precision an encoder, a sampler or a decoder runs at and a sampler's acceleration, a text generation node's korat-llm settings, or
    /// the request a Custom API node sends.
    Advanced,
    /// The points and boxes on Segment's picture or video (`ui/marks.rs`).
    Marks,
    /// The path of a motion on the ground (`ui/path.rs`).
    Path,
    /// What each LoRA of a loader has besides its strength.
    Loras,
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
    /// What the marks are set on.
    pub marking: Option<Box<crate::ui::marks::Marking>>,
    /// Where a painter's picture is seen from.
    pub sight: crate::ui::painter::Sight,
    /// The layout's boxes, step by step.
    pub boxes: crate::ui::painter::Steps<Vec<LayoutBox>>,
    /// How many of the workflow's steps were taken since it was opened, and how many of them were gone back by: an editor of a node's own
    /// values goes no further back than that.
    steps: (usize, usize),
}

impl Editor {
    fn of(node: u64, kind: EditorKind, page: Page) -> Editor {
        Editor { node, kind, page, image: 0, stash_text: None, stash_media: None, marking: None, sight: Default::default(), boxes: Default::default(), steps: (0, 0) }
    }
}

/// A press on the canvas being dragged.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Drag {
    #[default]
    None,
    /// The view, from the ground between the nodes. `keeps`: what is selected stays so when it is let go (it was dragged, or
    /// ⇧ is held); a click lets go of the selection.
    Pan {
        start: (f32, f32),
        keeps: bool,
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
    /// What [`refresh_families`] last found settled.
    refreshed: Option<u64>,
    /// Where each node was in `nodes` when it was last asked for ([`Graph::node`]).
    at: std::cell::RefCell<fluent::text::FxMap<u64, usize>>,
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
    /// While the slider of how far apart what is selected is tidied to is up.
    pub tidied: Option<Tidied>,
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
    /// A value is being dragged in an editor or the colour picker: where it ends is the step.
    pub held: bool,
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
    /// The library of its instance is not known yet: its file is read when it is ([`file::start_fresh`]), and is not written until then. (With
    /// another library its nodes would be ones that are not there.)
    pub fresh: bool,
    /// What the next box drawn in a layout is: object, character or text.
    pub box_label: &'static str,
    /// Undo and redo.
    pub history: History,
    /// What a text being typed in let go of.
    pub let_go: shapes::LetGo,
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
            refreshed: None,
            at: Default::default(),
            view: 0,
            views: Vec::new(),
            tidied: None,
            moving: Vec::new(),
            origin: (0.0, 0.0),
            hover: (0.0, 0.0),
            queue: VecDeque::new(),
            run: None,
            done: Vec::new(),
            batch: 1,
            editor: None,
            drag: Drag::None,
            held: false,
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
            fresh: false,
            box_label: "object",
            history: History::default(),
            let_go: Default::default(),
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
        // (asked several times a wire: where it was last found, if it still is there)
        let mut at = self.at.borrow_mut();
        if let Some(n) = at.get(&id).and_then(|i| self.nodes.get(*i)).filter(|n| n.id == id) {
            return Some(n);
        }
        let i = self.nodes.iter().position(|n| n.id == id)?;
        at.insert(id, i);
        Some(&self.nodes[i])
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

    /// Whether `target` is downstream of `from` (or is it), by the wires that make a node wait.
    pub fn reaches(&self, from: u64, target: u64) -> bool {
        let mut seen = HashSet::new();
        let mut stack = vec![from];
        while let Some(x) = stack.pop() {
            if x == target {
                return true;
            }
            // (an MCP tool's parameters do not wait for its results: a wire into it leads no further)
            if seen.insert(x) {
                stack.extend(self.wires.iter().filter(|w| w.from == x && self.binds(w)).map(|w| w.to));
            }
        }
        false
    }

    /// Whether a node is an MCP tool: its outputs (the parameters) come before its inputs (the results).
    /// Whether a wire from `from` into `to` closes a ring (one into a tool, or out of a gateway, is not one a run
    /// follows: it closes none).
    pub fn rings(&self, from: u64, to: u64) -> bool {
        let wire = Wire { from, out: 0, to, port: 0 };
        self.binds(&wire) && self.reaches(to, from)
    }

    pub fn is_tool(&self, id: u64) -> bool {
        self.node(id).is_some_and(|n| is_service(n.op, Service::Tool))
    }

    /// Whether a wire makes its node wait for the node it comes from: not one into a tool (its results), nor a
    /// gateway's.
    pub fn binds(&self, w: &Wire) -> bool {
        !self.is_tool(w.to) && self.node(w.from).is_none_or(|n| !is_service(n.op, Service::Gateway))
    }

    /// Wires `from`'s output `out` into `to`'s input `port`, in place of what was there; the types must be the same.
    pub fn connect(&mut self, from: u64, out: usize, to: u64, port: usize) -> Result<(), String> {
        let (Some(a), Some(b)) = (self.node(from), self.node(to)) else {
            return Err("节点不在了".into());
        };
        let (Some(o), Some(i)) = (self.out_kinds((a.id, out)), def(b.op).inputs.get(port)) else {
            return Err("没有这个接口".into());
        };
        if !o.go_into(i) {
            let o = o.first();
            return Err(if i.also.is_empty() { format!("{}接不到{}上", o.name(), i.ty.name()) } else { format!("「{}」不接{}", i.name, o.name()) });
        }
        if self.rings(from, to) {
            return Err("这样会连成一个环".into());
        }
        self.wires.retain(|w| !(w.to == to && w.port == port));
        self.wires.push(Wire { from, out, to, port });
        self.drop_misfits(to);
        self.sync_wired();
        Ok(())
    }

    /// Wires many at once. What an output carries can go by a wire further down the list: what does not fit is tried again while others went in.
    pub fn connect_all(&mut self, mut wires: Vec<Wire>) {
        loop {
            let left = wires.len();
            wires.retain(|w| self.connect(w.from, w.out, w.to, w.port).is_err());
            if wires.is_empty() || wires.len() == left {
                return;
            }
        }
    }

    pub fn disconnect(&mut self, to: u64, port: usize) {
        self.wires.retain(|w| !(w.to == to && w.port == port));
        self.sync_wired();
    }

    /// Which slots of each node have wires (what [`Node::shows_input`] reads), from the wires.
    pub fn sync_wired(&mut self) {
        let bits = |it: &mut dyn Iterator<Item = usize>| it.fold(0, |b: Wired, i| b | 1 << i.min(127));
        let all: Vec<(Wired, Wired)> = self.nodes.iter().map(|n| (bits(&mut self.wires.iter().filter(|w| w.to == n.id).map(|w| w.port)), bits(&mut self.wires.iter().filter(|w| w.from == n.id).map(|w| w.out)))).collect();
        for (n, (i, o)) in self.nodes.iter_mut().zip(all) {
            (n.wired_in, n.wired_out) = (i, o);
        }
    }

    /// The input of `to` a `ty` would go into: the first free shown one of that type, else the first free one that takes it, else the first shown one.
    pub fn input_for(&self, to: u64, ty: Ty) -> Option<usize> {
        let n = self.node(to)?;
        let ins = &def(n.op).inputs;
        let mut fits: Vec<usize> = (0..ins.len()).filter(|p| ins[*p].takes(ty) && n.shows_input(*p)).collect();
        fits.sort_by_key(|p| !ins[*p].is_for(ty));
        fits.iter().copied().find(|p| self.input_of(to, *p).is_none()).or(fits.first().copied())
    }

    /// The (shown) output of `from` that goes into `slot`.
    pub fn output_for(&self, from: u64, slot: &SlotDef) -> Option<usize> {
        let n = self.node(from)?;
        (0..def(n.op).outputs.len()).find(|i| n.shows_output(*i) && self.out_kinds((from, *i)).is_some_and(|k| k.go_into(slot)))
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

    /// The nodes a run of `target` makes (for `None`: what leads to an output node): see [`Graph::order_to`].
    pub fn order(&self, target: Option<u64>) -> Vec<u64> {
        self.order_to(target.as_slice())
    }

    /// The nodes a run of `targets` makes (with none: what leads to an output node), each after what it takes from;
    /// ready nodes go in the order the canvas reads, left to right. What is bypassed is not among them.
    pub fn order_to(&self, targets: &[u64]) -> Vec<u64> {
        let roots: Vec<u64> = match targets {
            [] => self.nodes.iter().filter(|n| def(n.op).output_node).map(|n| n.id).collect(),
            _ => targets.to_vec(),
        };
        let wires = self.run_wires();
        let mut set = HashSet::new();
        let mut stack: Vec<u64> = roots.into_iter().filter(|id| !self.is_bypassed(*id)).collect();
        while let Some(x) = stack.pop() {
            // (a tool asked for: what makes its results; one met on the way: only its parameters, which it has)
            if set.insert(x) {
                stack.extend(wires.iter().filter(|w| w.to == x && (self.binds(w) || targets.contains(&x) && self.node(w.from).is_some_and(|n| !is_service(n.op, Service::Gateway)))).map(|w| w.from));
            }
        }
        let mut reading: Vec<&Node> = self.nodes.iter().filter(|n| set.contains(&n.id)).collect();
        reading.sort_by(|a, b| a.x.total_cmp(&b.x).then(a.y.total_cmp(&b.y)));
        let mut pending: HashMap<u64, usize> = set.iter().map(|&id| (id, 0)).collect();
        for w in wires.iter().filter(|w| set.contains(&w.from) && set.contains(&w.to) && self.binds(w)) {
            *pending.entry(w.to).or_default() += 1;
        }
        let mut out = Vec::new();
        let mut done = HashSet::new();
        while let Some(n) = reading.iter().find(|n| !done.contains(&n.id) && pending.get(&n.id) == Some(&0)) {
            let id = n.id;
            done.insert(id);
            out.push(id);
            for w in wires.iter().filter(|w| w.from == id && set.contains(&w.to)) {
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
pub const WIDGET_H: f32 = 22.0;
pub const TEXT_H: f32 = 66.0;
/// The line over a text box's words with its name, on the nodes whose names are the user's.
pub const TEXT_NAME_H: f32 = 16.0;
pub const PREVIEW_H: f32 = 210.0;
pub const MIN_W: f32 = 180.0;
/// Where a widget's arrows are, from either end.
pub const ARROW_W: f32 = 14.0;
/// The dice button at the right end of a seed widget.
pub const DICE_W: f32 = 24.0;
/// A LoRA row's strength box, at its right end, and its remove button, at the end of its name.
pub const LORA_STRENGTH_W: f32 = 68.0;
pub const LORA_REMOVE_W: f32 = 22.0;
/// The room between a node's sides and bottom and what is in it: there only for its edges to be dragged by, as wide as
/// the band that resizes it inside them.
pub const PAD: f32 = 6.0;
/// Where a node's words start from its left edge, and end before its right one: its name and how it is doing, its slots'
/// names, its options' names and values (these 8 into their option).
pub const TITLE_X: f32 = PAD + 8.0;
/// The room between a node's options and its pictures.
const PREVIEW_GAP: f32 = 4.0;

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
        W::Text { multiline: true, .. } if n_custom::written_label(w) => TEXT_H + TEXT_NAME_H,
        W::Text { multiline: true, .. } => TEXT_H,
        W::Loras { .. } => (n.loras().len() as f32 + 1.0) * WIDGET_H,
        _ => WIDGET_H,
    }
}

/// The height a node's parts need (a node is never shorter).
pub fn need_h(n: &Node) -> f32 {
    placed(n).1
}

pub fn geom(n: &Node) -> Rc<Geom> {
    placed(n).0
}

/// [`layout`], worked out again only when something of the node that it goes by has changed.
fn placed(n: &Node) -> (Rc<Geom>, f32) {
    if !n.collapsed
        && let Some((by, geom, need)) = &*n.placed.borrow()
        && by.holds(n)
    {
        return (geom.clone(), *need);
    }
    let (geom, need) = layout(n);
    let geom = Rc::new(geom);
    if !n.collapsed {
        // (a collapsed one goes by its name and the language as well, and is a few numbers)
        let by = Placing { op: n.op, at: [n.x, n.y, n.w, n.h], params: n.params.state, wired: (n.wired_in, n.wired_out), lacks: n.lacks.clone() };
        *n.placed.borrow_mut() = Some((by, geom.clone(), need));
    }
    (geom, need)
}

/// Where a hidden slot is (nowhere: drawing and hit testing pass over it).
pub const HIDDEN: (f32, f32) = (f32::NAN, f32::NAN);

/// How wide a collapsed node is: its title (as shown) and the icon before it, at most as wide as it is open.
pub fn collapsed_w(n: &Node) -> f32 {
    let name = crate::i18n::tr(&n.name()).to_string();
    let text: f32 = name.chars().map(|c| if (c as u32) >= 0x2E80 { 13.0 } else { 7.4 }).sum();
    (text + TITLE_X * 2.0 + 6.0).clamp(96.0, width_of(n).max(96.0))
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
    let (mut inputs, ni) = place(d.inputs.len(), &|i| n.shows_input(i) && d.inputs[i].widget.is_none(), n.x);
    let (outputs, no) = place(d.outputs.len(), &|i| n.shows_output(i), n.x + w);
    let rows = ni.max(no);
    let mut y = top + rows as f32 * SLOT_H + if rows > 0 { 4.0 } else { 0.0 };
    let mut widgets = Vec::new();
    for (i, wd) in d.widgets.iter().enumerate() {
        let bound = widget_input(n.op, wd.key());
        // (fed by a wire: one row, whatever it is)
        let fed = bound.is_some_and(|b| n.wired(b));
        if !fed && (!n.shows_widget(wd.key()) || n.tucks(wd)) {
            continue;
        }
        let h = if fed { WIDGET_H } else { widget_height(n, wd) };
        // (one under another, nothing between them; its input is on the node's edge, by its middle)
        widgets.push((i, rect(n.x + PAD, y, w - PAD * 2.0, h)));
        if let Some(b) = bound.filter(|b| n.shows_input(*b)) {
            inputs[b] = (n.x, y + h * 0.5);
        }
        y += h;
    }
    let need = y - n.y + PAD + if d.preview { PREVIEW_GAP + PREVIEW_H } else { 0.0 };
    let h = n.h.max(need);
    let preview = d.preview.then(|| rect(n.x + PAD, y + PREVIEW_GAP, w - PAD * 2.0, n.y + h - PAD - y - PREVIEW_GAP));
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
    (0..=rows).map(|i| rect(r.x, r.y + i as f32 * WIDGET_H, r.w, WIDGET_H)).collect()
}

/// A LoRA row's parts: its name, its strength box beside it, its remove button (over the end of the name).
pub fn lora_parts(row: Rect) -> (Rect, Rect, Rect) {
    let strength = rect(row.right() - LORA_STRENGTH_W, row.y, LORA_STRENGTH_W, row.h);
    let name = rect(row.x, row.y, (strength.x - row.x).max(10.0), row.h);
    let remove = rect(name.right() - LORA_REMOVE_W, row.y, LORA_REMOVE_W, row.h);
    (name, strength, remove)
}

/// How many cells a node's picture area has: a loader's file, a result per job.
pub fn cell_count(n: &Node) -> usize {
    match n.op {
        Op::LoadImage => n.images.len().min(1),
        op if loads_file(op) => usize::from(!n.input_file().is_empty()),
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
    if has_dice(w) { rect(r.x, r.y, (r.w - DICE_W).max(10.0), r.h) } else { r }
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
    /// What is at a point of the canvas (of the pack in view); slots within `tol` of it, edges within half of it outside
    /// a node and its [`PAD`] inside.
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
            let e = node_edges(rect(g.x, g.y, g.w, g.h), gx, gy, band) & (L | R);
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
            let e = node_edges(rect(g.x, g.y, g.w, g.h), gx, gy, band);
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

/// A scheduler as a file of before names it: the per-family ones (and "" / 默认) are the official one.
pub fn scheduler_of(name: &str) -> &str {
    match name.trim() {
        "" | "默认" | "flowmatch" | "moss" | "krea" | "ideogram" => "official",
        s => s,
    }
}

/// A model file as it is shown: one that is called as every such file is ("model.safetensors", an adapter's, the parts of a whole folder of diffusers') by the folder it lies in.
pub fn file_label(name: &str) -> &str {
    const PLAIN: [&str; 10] = ["model", "adapter_model", "lora_weights", "lora_adapter", "adapter", "weights", "diffusion_pytorch_model", "pytorch_model", "pytorch_lora_weights", "consolidated"];
    let Some((folder, file)) = name.rsplit_once('/') else { return name };
    let stem = file.split_once('.').map_or(file, |f| f.0);
    // ("model-00001-of-00004")
    let stem = stem.split_once("-0").map_or(stem, |s| s.0);
    if !PLAIN.contains(&stem) || !["safetensors", "bin", "pt", "pth", "ckpt", "json", "onnx"].iter().any(|e| file.ends_with(e)) {
        return name;
    }
    folder.rsplit_once('/').filter(|(_, part)| matches!(*part, "transformer" | "dit" | "onnx")).map_or(folder, |f| f.0)
}

/// How an option's choice reads (before the interface's language).
pub fn choice_label(n: &Node, key: &str, choice: &str) -> String {
    if let Some(said) = n.told.called.get(key).and_then(|c| c.iter().find(|(is, _)| *is == choice)) {
        return said.1.to_owned();
    }
    // (a part of a file that has a whole model in it: FILE#prefix)
    match choice.split_once('#').filter(|(file, _)| file.ends_with(".safetensors")) {
        Some((file, part)) => format!("{file} · {}", if part.starts_with("vae") || part.starts_with("first_stage") { Arc::from("VAE") } else { crate::i18n::tr("文本编码器") }),
        None if def(n.op).more(key).is_some_and(|m| !m.lists.is_empty()) => file_label(choice).to_owned(),
        None => choice.to_owned(),
    }
}

/// ... with what the backend says of the file: whether it is compressed.
pub fn choice_words(app: &App, n: &Node, key: &str, choice: &str) -> String {
    let said = choice_label(n, key, choice);
    if compressed(app, n, key, choice) && !said.is_empty() { crate::compress::marked(said) } else { said }
}

/// Whether an option names a compressed model.
pub fn compressed(app: &App, n: &Node, key: &str, choice: &str) -> bool {
    def(n.op).more(key).is_some_and(|m| app.conn.models.compressed(m.lists, choice.split_once('#').map_or(choice, |c| c.0)))
}

/// The choices of an option: what is written in the library, what the library's rule finds in the backend's lists of models, the files of a
/// folder here, the keys an API node can be asked with.
pub fn choices(app: &App, key: &str, n: &Node) -> Vec<String> {
    let Some(W::Combo { src, .. } | W::Loras { src, .. }) = def(n.op).widget(key) else { return Vec::new() };
    match *src {
        Src::Fixed(list) if matches!(def(n.op).does(), Does::Api(_)) => n_api::offered(app, n, list),
        Src::Fixed(_) | Src::Said(_) => follow::said(app, n, key),
        Src::Keys => n_api::keys(app, n),
        Src::Lines(key) => option_lines(&n.text(key)),
        Src::Folders => {
            let dir = app.inputs_dir();
            let mut v: Vec<String> =
                std::fs::read_dir(&dir).map(|r| r.filter_map(|e| e.ok()).filter(|e| e.file_type().is_ok_and(|t| t.is_dir())).map(|e| e.file_name().to_string_lossy().into_owned()).filter(|f| !f.starts_with('.')).collect()).unwrap_or_default();
            v.sort_by_key(|f| f.to_lowercase());
            v
        }
        Src::Inputs(kind) => {
            let mut v = input_files(&app.inputs_dir(), kind);
            v.extend(crate::outputs::assets(&app.outputs_dir(), true).into_iter().filter(|a| asset_kind(a) == kind || kind == "file" && crate::light::is_named(&a.path)).map(|a| a.value));
            v
        }
    }
}

/// Which loader reads an asset: "image", "video", "audio", "mesh" or "file".
pub fn asset_kind(a: &crate::outputs::Asset) -> &'static str {
    if a.video {
        "video"
    } else if a.audio {
        "audio"
    } else {
        match a.kind {
            Some(Ty::Mesh) => "mesh",
            Some(Ty::File) if is_image(&a.path) => "image",
            Some(_) => "file",
            None => "image",
        }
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

/// The files of a kind ("image", "video", "audio", "mesh", "file") in the inputs folder, by name (not the masks painted on pictures).
pub fn input_files(dir: &std::path::Path, kind: &str) -> Vec<String> {
    let exts = exts_of(kind);
    let fits = |f: &str| match kind {
        // (one of light is a picture, and a file for what takes it as one)
        "file" if is_image(std::path::Path::new(f)) && !crate::light::is_named(std::path::Path::new(f)) => false,
        "mesh" | "file" => crate::outputs::kind_of_file(&dir.join(f)).is_some_and(|t| (t == Ty::Mesh) == (kind == "mesh")),
        _ => has_ext(std::path::Path::new(f), exts),
    };
    let mut v: Vec<String> = std::fs::read_dir(dir).map(|r| r.filter_map(|e| e.ok()).filter(|e| e.file_type().is_ok_and(|t| t.is_file())).map(|e| e.file_name().to_string_lossy().into_owned()).collect()).unwrap_or_default();
    v.retain(|f| !f.starts_with('.') && !f.starts_with("mask_") && fits(f));
    v.sort_by_key(|f| f.to_lowercase());
    v
}

/// A short line about a model file in a picker: its family and format (and the folder it sits in when not its own).
pub fn choice_hint(app: &App, n: &Node, key: &str, choice: &str) -> Option<String> {
    file_of(app, n, key, choice).map(|(_, m)| conn::entry_words(m))
}

/// Whether a language model has settings of its own.
pub fn has_advanced(n: &Node) -> bool {
    ["precision", "llm"].iter().any(|k| n.params.get(*k).and_then(Value::as_object).is_some_and(|o| !o.is_empty()))
}

/// What a button shows: the advanced one says when it has values.
pub fn button_label(n: &Node, w: &W) -> String {
    let label = label_of(n, w);
    match def(n.op).more(w.key()).and_then(|m| m.opens) {
        Some(Opens::Precision) if has_advanced(n) => format!("{}（已设）", label.trim_end_matches('…')),
        Some(Opens::Layout) if !n.layout.is_empty() => format!("编辑布局框（{} 个）", n.layout.len()),
        Some(Opens::Regions) if !n.layout.is_empty() => format!("编辑区域（{} 个）", n.layout.len()),
        Some(Opens::Link) => n.told.links.iter().find(|l| l.0 == w.key()).map(|l| l.1.clone()).unwrap_or_default(),
        Some(Opens::Marks) => match marks::marks_of(&n.params, w.key()).len() {
            0 => label.to_owned(),
            k => format!("{}（{k} 处）", label.trim_end_matches('…')),
        },
        Some(Opens::Path) => match path_of(n, w.key()).len() {
            0 => label.to_owned(),
            k => format!("绘制路径（{k} 个点）"),
        },
        Some(Opens::Pick) => crate::plugins::name_of(n.text(w.key()).as_str()).unwrap_or(label).to_owned(),
        Some(Opens::Address) => format!("{}/v1", service_address(n)),
        Some(Opens::McpAddress) => format!("{}/mcp", service_address(n)),
        _ => label.to_owned(),
    }
}

/// Where a gateway answers on this computer.
pub fn service_address(n: &Node) -> String {
    format!("127.0.0.1:{}", n.num("port").unwrap_or(8000.0) as u16)
}

/// What a value shows as (a number not set yet: its widget's own).
pub fn shown_value(w: &W, v: Option<&Value>) -> String {
    let v = match v {
        Some(v) if !v.is_null() => v,
        _ => &w.default_value(),
    };
    match w {
        W::Float { step: AS_WRITTEN, .. } => form::num_text(v),
        W::Float { step, .. } => match v.as_f64() {
            // (as many places as its step has, and more where the value was given more: 0.35 is not shown as 0.3)
            Some(f) => {
                let least = if *step >= 1.0 {
                    0
                } else if *step >= 0.1 {
                    1
                } else {
                    2
                };
                let places = (least..4).find(|p| (f - format!("{f:.p$}").parse::<f64>().unwrap_or(f)).abs() < 5e-7).unwrap_or(4);
                format!("{f:.places$}")
            }
            None => form::num_text(v),
        },
        W::Int { .. } => v.as_f64().map(|f| format!("{}", f as i64)).unwrap_or_default(),
        W::Combo { .. } => form::num_text(v),
        W::Toggle { .. } => if v.as_bool().unwrap_or(false) { "开" } else { "关" }.into(),
        W::Text { .. } | W::Color { .. } => form::num_text(v),
        W::Button { .. } | W::Loras { .. } => String::new(),
    }
}

/// What a combo shows on its node: as [`shown_value`], none for the text encoder of a family that has none.
pub fn combo_text(app: &App, n: &Node, w: &W) -> String {
    let W::Combo { key, src, .. } = w else { return shown_value(w, n.params.get(w.key())) };
    if *src == Src::Keys {
        return n_api::combo_shown(app, n);
    }
    if let Some(s) = n_api::shown(app, n, w) {
        return s;
    }
    let v = shown_value(w, n.params.get(*key));
    let said = choice_label(n, key, &v);
    if !said.is_empty() {
        return said;
    }
    // (none chosen: the backend takes its own, or there has to be one)
    if def(n.op).more(key).is_some_and(|m| m.auto) { "自动" } else { "—" }.into()
}

/// A number widget moved by `steps` of its step (from its own value when it has none).
pub fn stepped(w: &W, v: Option<&Value>, steps: f64) -> Value {
    let (min, max, step, def) = match *w {
        W::Int { min, max, step, def, .. } | W::Float { min, max, step, def, .. } => (min, max, step, def),
        _ => return v.cloned().unwrap_or(Value::Null),
    };
    let base = v.and_then(Value::as_f64).unwrap_or(def);
    if step == AS_WRITTEN {
        // (a whole number by ones, another by its last place: by hundredths at least, or 0.39 would go on to 0.4 and then 0.5)
        let whole = |x: f64| (x - x.round()).abs() < 1e-6;
        let places = (0..=6).find(|p| whole(base * 10f64.powi(*p))).unwrap_or(6);
        let k = 10f64.powi(if places == 0 { 0 } else { places.max(2) });
        return json!((((base * k).round() + steps) / k).clamp(min, max));
    }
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

/// The kinds there are to add: the library's, but those it only knows for old files.
pub fn offered() -> impl Iterator<Item = &'static Def> {
    // (what a phone cannot run is not offered there; a workflow that has it keeps it)
    defs().iter().filter(|d| !d.cat.is_empty() && !(cfg!(feature = "phone") && d.lost.is_some()))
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
    // (names in it are the node's inputs)
    if app.graph.node(id).is_some_and(|n| shapes::writes(n.op, key)) {
        shapes::write(&mut app.graph, id, &form::num_text(&v));
        repaint();
        return;
    }
    if let Some(n) = app.graph.node_mut(id) {
        // (one that is set does not go from under the hand once it is back at what it starts at)
        if !n.rest_open() && def(n.op).more(key).is_some_and(|m| m.advanced) {
            let mut there = n.params.get(REST).and_then(Value::as_array).cloned().unwrap_or_default();
            if !there.iter().any(|k| k == key) {
                there.push(json!(key));
                n.params.insert(REST.into(), json!(there));
            }
        }
        n.params.insert(key.to_owned(), v);
    }
    repaint();
}

/// Sets a LoRA row (`None` row: adds one) to a file, keeping its strength.
pub fn set_lora(app: &mut App, id: u64, row: Option<usize>, file: String) {
    let Some(n) = app.graph.node_mut(id) else {
        return;
    };
    let mut rows = lora_rows(&n.params);
    match row {
        Some(r) if r < rows.len() => rows[r][0] = json!(file),
        _ => rows.push(json!([file, 1.0])),
    }
    n.params.insert("loras".into(), json!(rows));
    repaint();
}

pub fn set_lora_strength(app: &mut App, id: u64, row: usize, v: f64) {
    let Some(n) = app.graph.node_mut(id) else {
        return;
    };
    let mut rows = lora_rows(&n.params);
    if let Some(r) = rows.get_mut(row) {
        r[1] = json!((v * 1000.0).round() / 1000.0);
    }
    n.params.insert("loras".into(), json!(rows));
    repaint();
}

pub fn remove_lora(app: &mut App, id: u64, row: usize) {
    let Some(n) = app.graph.node_mut(id) else {
        return;
    };
    let mut rows = lora_rows(&n.params);
    if row < rows.len() {
        rows.remove(row);
    }
    n.params.insert("loras".into(), json!(rows));
    save(app);
    repaint();
}

// ---------------------------------------------------------------- the loaders' files

/// What Load Image opens (`decode`): what this app reads, what the system or ffmpeg reads for it, a PDF's pages.
const IMAGE_EXTS: &[&str] = &["png", "jpg", "jpeg", "jfif", "webp", "bmp", "gif", "heic", "heif", "avif", "jxl", "jp2", "tif", "tiff", "ico", "hdr", "exr", "pdf"];

fn exts_of(kind: &str) -> &'static [&'static str] {
    match kind {
        "video" => crate::outputs::VIDEO,
        "audio" => crate::outputs::AUDIO,
        _ => IMAGE_EXTS,
    }
}

pub(crate) fn has_ext(path: &std::path::Path, exts: &[&str]) -> bool {
    path.extension().and_then(|e| e.to_str()).is_some_and(|e| exts.contains(&e.to_ascii_lowercase().as_str()))
}

/// Whether a file is a picture of a kind Load Image opens.
fn is_pdf(path: &std::path::Path) -> bool {
    has_ext(path, &["pdf"])
}

fn is_image(path: &std::path::Path) -> bool {
    has_ext(path, IMAGE_EXTS) && !is_pdf(path)
}

fn is_video(path: &std::path::Path) -> bool {
    has_ext(path, crate::outputs::VIDEO)
}

fn is_audio(path: &std::path::Path) -> bool {
    has_ext(path, crate::outputs::AUDIO)
}

/// The loader of a kind of file.
fn loader_of(path: &std::path::Path) -> Option<Op> {
    let what = if is_image(path) {
        Do::LoadImage
    } else if is_video(path) {
        Do::LoadVideo
    } else if is_audio(path) {
        Do::LoadAudio
    } else {
        crate::outputs::kind_of_file(path).map(|t| if t == Ty::Mesh { Do::Load3d } else { Do::LoadFile })?
    };
    // (a library of before the four kinds of data has the loader of then)
    library::active().that_does(what).or_else(|| (what == Do::Load3d).then(|| library::active().that_does(Do::LoadMesh)).flatten())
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
        crate::outputs::copy(path, &to).map_err(|e| e.to_string())?;
        crate::outputs::touch();
    }
    #[cfg(target_family = "wasm")]
    crate::web::taken_in(path);
    Ok(file)
}

/// Load Image reads `file` of the inputs folder (with this mask painted on it, if any): its picture replaces the one
/// it had. A run that comes to it meanwhile waits.
pub fn load_image(app: &mut App, id: u64, file: String, mask: Option<GrayImage>) {
    let path = input_path(app, &file);
    let tab = app.graph.tab;
    if let Some(n) = app.graph.node_mut(id) {
        n.params.insert("image".into(), json!(file));
        n.reading = true;
    }
    app.spawn(move |task| {
        let made = std::fs::read(&path).map_err(|e| e.to_string()).and_then(|bytes| pics::texture(&bytes, pics::FULL).map(|(pic, natural)| InImage::new(file.clone(), Arc::new(bytes), natural, Some(pic))));
        task.post(move |app| {
            app.in_tab(tab, move |app| {
                let wanted = app.graph.node(id).filter(|n| n.input_file() == file).is_some();
                match (made, wanted) {
                    (Ok(input), true) => {
                        if app.graph.editor.as_ref().is_some_and(|e| e.node == id) {
                            close_editor(app);
                        }
                        let mask = mask.map(|m| {
                            let (w, h) = m.dimensions();
                            Paint::new(w, h, m.into_raw(), input.pic)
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
                if wanted {
                    run::read_in(app, id);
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

/// Files dropped on the window (`at`: where on the canvas, when that is known): the first into the loader of its kind it was dropped on, else
/// the selected one; the others into new ones, side by side. One file on nothing that takes it opens the workflow it was made with, when it
/// remembers one (as ComfyUI does).
pub fn drop_files(app: &mut App, paths: Vec<PathBuf>, at: Option<(f32, f32)>) {
    let g = &app.graph;
    let under = at.and_then(|(x, y)| g.nodes.iter().rev().filter(|n| n.pack == g.view).find(|n| {
        let r = geom(n);
        rect(r.x, r.y, r.w, r.h).contains(x, y)
    }));
    let mut into: Vec<(u64, Op)> = under.into_iter().chain(g.selected().and_then(|id| g.node(id))).map(|n| (n.id, n.op)).collect();
    let mut k = 0.0;
    // (a PDF: its pages, where pictures are loaded)
    let takes = |o: Op, path: &std::path::Path| loader_of(path) == Some(o) || does(o, Do::LoadImage) && is_pdf(path);
    if let [path] = &paths[..]
        && !into.iter().any(|(_, o)| takes(*o, path))
        && crate::library::import(app, path)
    {
        return repaint();
    }
    for path in paths {
        let Some(op) = loader_of(&path) else { continue };
        let id = match into.iter().find(|(_, o)| takes(*o, &path)).copied() {
            Some((id, _)) => {
                into.clear();
                id
            }
            None => {
                let at = at.or_else(|| add_spot(app, op)).map(|(x, y)| (x + k * 32.0, y + k * 32.0));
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
            Some(Op::LoadVideo) => crate::pick::FileDialog::new().add_filter("视频", crate::outputs::VIDEO),
            Some(Op::LoadAudio) => crate::pick::FileDialog::new().add_filter("音频", crate::outputs::AUDIO),
            Some(Op::LoadMesh) => crate::pick::FileDialog::new().add_filter("3D 模型", crate::outputs::MESH),
            Some(Op::LoadFile) => crate::pick::FileDialog::new(),
            _ => crate::pick::FileDialog::new().add_filter("图片", IMAGE_EXTS),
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
        let clip = crate::pick::clip();
        let text = clip.text.filter(|t| is_clip(t));
        let got = if text.is_some() { None } else { clip.png };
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
    copy_text(app, text);
}

/// Text onto the clipboard.
pub fn copy_text(app: &App, text: String) {
    app.spawn(move |_| {
        crate::pick::put_text(text);
    });
}

/// A button widget pressed.
pub fn press_button(app: &mut App, id: u64, key: &str) {
    let Some(opens) = app.graph.node(id).and_then(|n| def(n.op).more(key)?.opens) else { return };
    match opens {
        Opens::Upload => upload(app, id),
        Opens::Pick => crate::plugins::pick(app, id, key),
        Opens::Layout | Opens::Regions => open_editor(app, id, EditorKind::Layout),
        Opens::Site => {}
        Opens::Link => {
            if let Some(why) = app.graph.node(id).and_then(|n| crate::plugins::off(app, def(n.op).key)) {
                crate::ui::el::toast_error(why);
            } else if let Some(l) = app.graph.node(id).and_then(|n| n.told.links.iter().find(|l| l.0 == key)) {
                crate::jobs::open_url(&l.2);
            }
        }
        Opens::Marks => open_editor(app, id, EditorKind::Marks),
        Opens::Path => open_editor(app, id, EditorKind::Path),
        Opens::Precision | Opens::Request => open_editor(app, id, EditorKind::Advanced),
        Opens::Loras => open_editor(app, id, EditorKind::Loras),
        Opens::Rest => {
            if let Some(n) = app.graph.node_mut(id) {
                if n.rest_open() { drop(n.params.remove(REST)) } else { drop(n.params.insert(REST.into(), json!(true))) }
            }
            save(app);
            repaint();
        }
        Opens::Address | Opens::McpAddress => {
            if let Some(n) = app.graph.node(id) {
                let at = format!("http://{}/{}", service_address(n), if opens == Opens::Address { "v1" } else { "mcp" });
                crate::ui::el::toast_note(format!("已复制 {at}"));
                copy_text(app, at);
                repaint();
            }
        }
    }
}

// ---------------------------------------------------------------- the modal editors

/// The style tags of an encoder's layout, beside its boxes.
pub const LAYOUT_META: &str = "layout_meta";

/// A Load Image picture's mask (while it is in the editor: on that page).
pub fn mask_of<'a>(app: &'a App, n: &'a Node, index: usize) -> Option<&'a Paint> {
    match &app.graph.editor {
        Some(e) if e.node == n.id && e.kind == EditorKind::Mask && e.image == index => app.media.get(&e.page).and_then(|m| m.mask.as_ref()),
        _ => n.images.get(index).and_then(|l| l.mask.as_ref()),
    }
}

/// The mask that comes out of a Load Image: what is painted on its picture, or nothing at all where the picture's own see-through parts were
/// taken off it (`None`: the picture's own).
pub fn painted_on<'a>(app: &'a App, n: &'a Node, index: usize) -> Option<&'a Paint> {
    let own = n.images.get(index)?.input.pic.is_some_and(|p| !pics::opaque(p));
    mask_of(app, n, index).filter(|m| own || m.painted())
}

pub fn layout_of(app: &App, n: &Node) -> Vec<LayoutBox> {
    match &app.graph.editor {
        Some(e) if e.node == n.id && e.kind == EditorKind::Layout => app.text_of(e.page).layout,
        _ => n.layout.clone(),
    }
}

/// Opens a picture's mask (Load Image), an encoder's boxes, a node's precision or acceleration, or the request it sends.
pub fn open_editor(app: &mut App, id: u64, kind: EditorKind) {
    close_editor(app);
    // (what changed before is the canvas's to go back by, not the editor's)
    app.graph.held = false;
    history::settle(&mut app.graph);
    let Some(n) = app.graph.node_mut(id) else {
        return;
    };
    let d = def(n.op);
    match kind {
        EditorKind::Mask if d.ability() == Some(Do::LoadImage) => {
            let Some(l) = n.images.first_mut() else {
                app.graph.note = Some("先加载一张图像，再编辑遮罩".into());
                repaint();
                return;
            };
            let (w, h) = imgops::canvas_size(l.input.natural, pics::FULL);
            match &l.mask {
                Some(m) if (m.w, m.h) == (w, h) => {}
                // (one painted at another size, or on another picture: at this one's from here on)
                Some(m) => {
                    let px = GrayImage::from_raw(m.w, m.h, m.px.clone()).map(|m| local::fitted(&m, w, h).into_raw());
                    m.release();
                    l.mask = Some(Paint::new(w, h, px.unwrap_or_else(|| vec![0; (w * h) as usize]), l.input.pic));
                }
                None => {
                    // (what is see-through is masked, as it comes out of the node with nothing painted)
                    let seen = match l.input.pic {
                        Some(pic) => pics::alpha(pic).filter(|a| (a.0, a.1) == (w, h)).map(|a| a.2.iter().map(|v| 255 - v).collect()),
                        None => imgops::mask_from_alpha(&l.input.bytes, w, h),
                    };
                    l.mask = Some(Paint::new(w, h, seen.unwrap_or_else(|| vec![0; (w * h) as usize]), l.input.pic));
                }
            }
            let media = Media { init: Some(l.input.clone()), mask: l.mask.take(), ..Media::fresh() };
            let page = Page::Inpaint;
            let stash_media = app.media.insert(page, media);
            app.graph.editor = Some(Editor { stash_media, ..Editor::of(id, kind, page) });
        }
        EditorKind::Layout if d.boxes().is_some() => {
            let (boxes, meta) = (std::mem::take(&mut n.layout), n.text(LAYOUT_META));
            let page = Page::Layout;
            let mut text = app.text_of(page);
            let stash = text.clone();
            (text.layout, text.layout_meta) = (boxes, meta);
            app.saved.pages.insert(page, text);
            let first = (d.boxes().is_some_and(|b| b.1) && !app.text_of(page).layout.is_empty()).then_some(0);
            let stash_media = app.media.insert(page, Media { selected_box: first, ..Media::fresh() });
            app.graph.editor = Some(Editor { stash_text: Some(stash), stash_media, ..Editor::of(id, kind, page) });
        }
        // (its values live on the node: nothing to swap)
        EditorKind::Advanced if d.opens(Opens::Precision).is_some() || d.does() == Does::Custom => app.graph.editor = Some(Editor::of(id, kind, Page::Text)),
        EditorKind::Loras if d.opens(Opens::Loras).is_some() => app.graph.editor = Some(Editor::of(id, kind, Page::Text)),
        EditorKind::Path if d.opens(Opens::Path).is_some() => app.graph.editor = Some(Editor::of(id, kind, Page::Text)),
        EditorKind::Marks if d.opens(Opens::Marks).is_some() => app.graph.editor = Some(Editor { marking: Some(Box::default()), ..Editor::of(id, kind, Page::Text) }),
        _ => return,
    }
    app.graph.select(id);
    repaint();
}

/// Puts what the editor changed back in the node, and the page's own state back on the page.
pub fn close_editor(app: &mut App) {
    let Some(mut e) = app.graph.editor.take() else {
        return;
    };
    app.graph.held = false;
    if let Some(m) = e.marking.take() {
        m.release();
    }
    if matches!(e.kind, EditorKind::Advanced | EditorKind::Marks | EditorKind::Path | EditorKind::Loras) {
        save(app);
        repaint();
        return;
    }
    let mut media = app.media.remove(&e.page).unwrap_or_else(Media::fresh);
    if let Some(m) = e.stash_media {
        app.media.insert(e.page, m);
    }
    let boxes = e.stash_text.map(|stash| std::mem::replace(app.text(e.page), stash));
    // (the picture is the node's own: shared, not released)
    media.init = None;
    match (e.kind, app.graph.node_mut(e.node)) {
        (EditorKind::Mask, Some(n)) => match n.images.get_mut(e.image) {
            Some(l) => l.mask = media.mask.take(),
            None => {}
        },
        (EditorKind::Layout, Some(n)) => {
            let boxes = boxes.unwrap_or_default();
            n.layout = boxes.layout;
            match boxes.layout_meta.trim() {
                "" => drop(n.params.remove(LAYOUT_META)),
                meta => drop(n.params.insert(LAYOUT_META.into(), json!(meta))),
            }
        }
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
    if let Some(i) = m.init {
        i.release();
    }
    if let Some(p) = m.mask {
        p.release();
    }
}

/// A finished job to show a picture made here (a local node's), its PNG and the file it went to.
pub fn show_job(app: &mut App, pic: Pic, natural: (u32, u32), png: Arc<Vec<u8>>, file: Option<PathBuf>) -> u64 {
    let job = app.next_key();
    app.jobs.insert(job, crate::app::Job { state: "done".into(), image: Some(pic), natural: Some(natural), bytes: Some(png), file, ..crate::app::Job::default() });
    job
}

#[cfg(test)]
pub(crate) mod tests;
#[cfg(test)]
mod h3_tests;
#[cfg(test)]
mod library_tests;
#[cfg(test)]
mod whole_tests;
