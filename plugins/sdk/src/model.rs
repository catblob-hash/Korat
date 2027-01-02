//! Models on Korat's own engine: a plugin is the model executor, the kernel library does the computing, and the engine's data path brings the weights and finds the room
//! (`docs/kernels.md`).
//!
//! Declare ops in dependency order, with buffers for their inputs and outputs. The library chooses kernels and may keep an intermediate inside a fused dispatch.
//! [`Plan::fuse`] is optional. The data path gets initial decode times from the kernel library.
//!
//! ```ignore
//! let engine = call.engine()?;
//! let model = engine.model("small", |m| { m.conv1d("in", &w, [out, inner, 3], 1); m.padded("in.b", &b); Ok(()) })?;
//! let mut p = Plan::new();
//! let (x, y) = (p.input(&samples), p.buffer(out * n));
//! let v = p.buffer(out * n);
//! p.conv1d(x, "in", Some("in.b".into()), &v, Conv::same(n, 3, 1));
//! p.leaky_relu(&v, &y, out * n, 0.2);
//! p.read(&y, out * n);
//! let samples = engine.run(&model, p)?.remove(0);
//! ```

use std::cell::Cell;
use std::collections::BTreeMap;
use std::rc::Rc;

use crate::{Error, Json, Result, bail, json};

/// What carries a request to the engine and its answer back: in a plugin Korat itself; in a test whatever talks to an engine.
pub trait Carrier {
    /// Sends a request with the numbers that go with it: what to wait for. Requests are done in the order in which they are sent.
    fn send(&self, what: &Json, with: &[u8]) -> Result<u64>;
    /// -> (the answer, the numbers that come with it)
    fn wait(&self, sent: u64) -> Result<(Json, Vec<u8>)>;
    fn ask(&self, what: &Json, with: &[u8]) -> Result<(Json, Vec<u8>)> {
        self.wait(self.send(what, with)?)
    }
}

/// The engine of the machine the function runs on ([`Call::engine`](crate::Call::engine)): of one on the backend.
pub struct Engine<'a> {
    carrier: Box<dyn Carrier + 'a>,
    free: Cell<bool>,
    plans: Cell<u64>,
    /// sent, and nobody waits for them in particular
    loose: std::cell::RefCell<Vec<u64>>,
}

fn floats(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}
fn raw<T: Copy>(v: &[T]) -> &[u8] {
    const { assert!(size_of::<T>() == 4) };
    // SAFETY: plain 32-bit numbers, and bytes have no alignment
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), size_of_val(v)) }
}

/// A model file in any format the engine reads (safetensors, GGUF, a torch file, ONNX, one Korat compressed): its tensors by the names their makers gave them, whoever wrote the file.
///
/// Every path of a model file, here and in the calls below, can be one of these: `FILE`; `FILE|SECOND`, a model in two files (llama.cpp's pairs: a language model, and an mmproj with the rest),
/// whose tensors are then one file's; and behind either of them `#PREFIX`: of a package with several networks the one whose tensors' names begin so, under their names without that.
pub struct Tensors {
    path: String,
    pub gguf: bool,
    /// Those of the file's own words that were asked for.
    pub meta: BTreeMap<String, String>,
    /// The config.json a file has in it, or the one its words and shapes stand for, as far as its network needs one; null: it lies beside the file.
    pub config: Json,
    pub shapes: BTreeMap<String, Vec<usize>>,
}
impl Tensors {
    pub fn has(&self, name: &str) -> bool {
        self.shapes.contains_key(name)
    }
    pub fn shape(&self, name: &str) -> Result<&[usize]> {
        self.shapes.get(name).map(|s| &s[..]).ok_or_else(|| Error::new(format!("{}: no tensor {name}", self.path)))
    }
}

/// A model that lies on the card: its name with the engine, and what its plugin keeps on this side for it.
pub struct Model {
    key: String,
    /// What [`Maker::host`] was given when the model was made.
    pub about: Json,
    pub host: Vec<f32>,
}

/// What a model is made of, while it is put together.
#[derive(Default)]
pub struct Maker {
    weights: serde_json::Map<String, Json>,
    data: serde_json::Map<String, Json>,
    all: Vec<u8>,
    host: Option<(Json, Vec<f32>)>,
    /// what the engine takes from files by itself
    from: serde_json::Map<String, Json>,
}
/// How a matrix lies in its file.
#[derive(Clone, Copy, Debug, Default)]
pub struct Lies {
    /// a gate and an up matrix, for [`Ops::mlp`]
    pub glu: bool,
    /// stored `[inputs][outputs]`
    pub turned: bool,
    pub bias: bool,
    /// kept and multiplied as its file has it, whatever [`Maker::precision`] says
    pub own: bool,
    /// `own`, and for the steps of a network ([`Plan::step`])
    pub steps: bool,
    /// ... with so many outputs at least, zeros behind its own: the decode kernel takes no fewer than 32
    pub room: usize,
    /// rows of zeros behind it, to a multiple of so many outputs: a head of an odd number of tokens is multiplied in tiles
    pub tall: usize,
}
/// How a convolution is taken from its file.
#[derive(Clone, Copy, Debug)]
pub struct Convolved {
    pub transposed: bool,
    pub stride: usize,
    /// it and its bias times so much; its input still lacks a factor
    pub by: f32,
    pub of_x: f32,
    /// a matrix, over planes a convolution of one tap: files may leave out that there is one
    pub linear: bool,
}
impl Default for Convolved {
    fn default() -> Convolved {
        Convolved { transposed: false, stride: 1, by: 1.0, of_x: 1.0, linear: false }
    }
}
/// A level of a residual quantiser: its entries, and the matrices in front of it and behind it.
#[derive(Clone, Debug)]
pub struct Level {
    pub entries: Entries,
    pub before: Option<String>,
    pub behind: Option<String>,
}
#[derive(Clone, Debug)]
pub enum Entries {
    Table(String),
    /// kept as sums and how many went into each
    Kept { sum: String, count: String },
}
#[derive(Clone, Copy, Debug, Default)]
pub struct Search {
    /// the nearest by angle
    pub cosine: bool,
}
impl Maker {
    /// One thing more of a part of the model that the engine takes from its files, in the words of `engine/src/pipeline/plan.h`.
    pub fn put_in(&mut self, part: &str, name: &str, v: Json) {
        self.from.entry(part).or_insert_with(|| json!({}))[name] = v;
    }
    /// Something the engine makes of a file by itself that has no method here, by its kind (`engine/src/pipeline/plan_parts.h`): "file" in it is one of [`Maker::file`]'s names.
    pub fn part(&mut self, kind: &str, name: &str, mut v: Json) {
        v["kind"] = json!(kind);
        self.put_in("matrices", name, v);
    }
    /// 32-bit numbers that go with such a part: where they lie, for its description.
    pub fn numbers<T: Copy>(&mut self, v: &[T]) -> Json {
        json!([self.put(v), v.len()])
    }
    /// A model file the engine reads itself (its path as [`Tensors`] has them), by a name for the calls below: a large model never passes through the sandbox. `loras`: files and strengths
    /// ([`Call::loras`](crate::Call::loras)), which are added to its matrices; their modules may lack one of `under` in front of the file's names.
    pub fn file(&mut self, name: &str, path: &str, loras: &[(String, f32)], under: &[&str]) {
        let l: Vec<Json> = loras.iter().map(|(p, s)| json!({"path": p, "strength": s})).collect();
        self.put_in("files", name, json!({"path": path, "loras": l, "lora_prefixes": under}));
    }
    /// What its matrices are kept in and multiplied with: `{"w": "int8", "a": "bf16"}`, by the names of the engine's precisions; null or "auto": as the file has them.
    pub fn precision(&mut self, p: Json) {
        if p.is_object() {
            self.from.insert("precision".into(), p);
        }
    }
    /// Matrices of a file, one behind the other (their names without `.weight`), for the ops over rows.
    pub fn matrix(&mut self, name: &str, file: &str, of: &[&str], lies: Lies) {
        let mut m = json!({"file": file, "of": of, "glu": lies.glu, "turned": lies.turned, "bias": lies.bias, "own": lies.own});
        if lies.tall > 0 { m["tall"] = json!(lies.tall); }
        if lies.steps { m["steps"] = json!(true); m["room"] = json!(lies.room); }
        self.put_in("matrices", name, m);
    }
    /// A matrix whose n outputs are the sum of so many pieces of its input, each as wide as they.
    pub fn ones(&mut self, name: &str, n: usize, times: usize) {
        self.put_in("matrices", name, json!({"ones": [n, times]}));
    }
    /// ... told whole, with what [`Maker::matrix`] does not say: rows of a tensor, a precision of its own, LoRAs pair by pair, another layout (`engine/src/pipeline/plan_linears.h`).
    pub fn matrix_told(&mut self, name: &str, what: Json) {
        self.put_in("matrices", name, what);
    }
    /// A tensor in fp32, with room for so many values at least (zeros behind it).
    pub fn vector(&mut self, name: &str, file: &str, of: &str, room: usize) {
        self.put_in("vectors", name, json!({"file": file, "of": of, "room": room}));
    }
    /// ... for the ops over planes.
    pub fn planes(&mut self, name: &str, file: &str, of: &str) {
        self.put_in("vectors", name, json!({"file": file, "of": of, "planes": true}));
    }
    /// Convolutions of a file (their names without `.weight`; weight norms are folded in; several of the same inputs one behind the other) as a weight for [`Ops::conv1d`] or
    /// [`Ops::conv_transpose1d`]; their bias, if they have one, is called `<name>.b`.
    pub fn conv_of(&mut self, name: &str, file: &str, of: &[&str], c: Convolved) {
        self.put_in("convs", name, json!({"file": file, "of": of, "transposed": c.transposed, "stride": c.stride.max(1), "by": c.by, "of_x": c.of_x, "linear": c.linear}));
    }
    /// A depthwise convolution for [`Ops::depthwise1d`], its bias `<name>.b`.
    pub fn depthwise(&mut self, name: &str, file: &str, of: &str) {
        self.put_in("depthwise", name, json!({"file": file, "of": of}));
    }
    /// The alphas of a Snake (and the betas beside them) for [`Ops::snake`].
    pub fn snake(&mut self, name: &str, file: &str, alpha: &str) {
        self.put_in("snakes", name, json!({"file": file, "of": alpha}));
    }
    /// The levels of a residual quantiser. Looked up: a table for [`Ops::code_sum1d`] with all that stands behind the levels multiplied out, and its bias `<name>.b`; searched: what
    /// [`Ops::code_search1d`] reads.
    pub fn books(&mut self, name: &str, file: &str, levels: &[Level], post: Option<&str>, search: Option<Search>) {
        let of: Vec<Json> = levels.iter().map(|l| {
            let mut j = match &l.entries { Entries::Table(t) => json!({"table": t}), Entries::Kept { sum, count } => json!({"sum": sum, "count": count}) };
            if let Some(p) = &l.before { j["in"] = json!(p); }
            if let Some(p) = &l.behind { j["out"] = json!(p); }
            j
        }).collect();
        self.put_in("books", name, json!({"file": file, "of": of, "post": post, "search": search.is_some(), "cosine": search.is_some_and(|s| s.cosine)}));
    }
    /// Tables of rows, one behind the other, in 16 bits; through a matrix of the model's where one is named.
    pub fn table(&mut self, name: &str, file: &str, of: &[&str], through: Option<&str>) {
        let mut t = json!({"file": file, "of": of});
        if let Some(m) = through {
            t["through"] = json!(m);
        }
        self.put_in("tables", name, t);
    }
    fn put<T: Copy>(&mut self, v: &[T]) -> usize {
        self.all.extend_from_slice(raw(v));
        self.all.len() - size_of_val(v)
    }
    /// What the plugin itself needs of the model on every call, beside what the kernels read: a description, and numbers. A call begins with nothing in memory, so this is kept for it as long as the
    /// model lies on the card ([`Model::about`], [`Model::host`]).
    pub fn host(&mut self, about: Json, v: &[f32]) {
        self.host = Some((about, v.to_vec()));
    }
    /// Numbers as they are: biases, norms, tables.
    pub fn data(&mut self, name: &str, v: &[f32]) {
        let at = self.put(v);
        self.data.insert(name.into(), json!([at, v.len()]));
    }
    /// ... of a kind the kernels read by whole groups of channels: zeros behind them.
    pub fn padded(&mut self, name: &str, v: &[f32]) {
        let mut v = v.to_vec();
        v.resize(v.len() + PAD, 0.0);
        self.data(name, &v);
    }
    /// A weight of a kind of the kernel library's: the plain matrix, and its shape (`korat-engine`'s `kernels` lists the kinds).
    pub fn weight(&mut self, name: &str, kind: &str, w: &[f32], shape: &[usize]) {
        let at = self.put(w);
        self.weights.insert(name.into(), json!({"kind": kind, "shape": shape, "at": at}));
    }
    /// A Conv1d's `[out][in][taps]`.
    pub fn conv1d(&mut self, name: &str, w: &[f32], [out, inner, taps]: [usize; 3], stride: usize) {
        self.weight(name, "conv1d", w, &[out, inner, taps, stride]);
    }
    /// A ConvTranspose1d's `[in][out][taps]`.
    pub fn conv_transpose1d(&mut self, name: &str, w: &[f32], [inner, out, taps]: [usize; 3], stride: usize) {
        self.weight(name, "conv_transpose1d", w, &[inner, out, taps, stride]);
    }
    /// A linear's `[out][in]`, over planes: a convolution of one tap.
    pub fn linear(&mut self, name: &str, w: &[f32], [out, inner]: [usize; 2]) {
        self.conv1d(name, w, [out, inner, 1], 1);
    }
}

/// Values behind a vector that kernels read by whole groups of channels.
pub const PAD: usize = 32;

/// What a buffer, an input or a value is called: by its number, or by a name somebody gave it.
#[derive(Clone, Debug, PartialEq)]
enum Name {
    /// (the kind of thing: a buffer, an input, a value between ops)
    Made(u8, u32),
    Own(Rc<str>),
}

/// Something a step reads or writes: a buffer from some value on, an input, a part of the model by its name, or a value of a group.
#[derive(Clone, Debug, PartialEq)]
pub struct At {
    name: Name,
    from: usize,
}
impl At {
    /// ... from `n` values further on.
    pub fn at(&self, n: usize) -> At {
        At { name: self.name.clone(), from: self.from + n }
    }
}
impl From<&At> for At {
    fn from(a: &At) -> At {
        a.clone()
    }
}
impl From<&str> for At {
    fn from(name: &str) -> At {
        At { name: Name::Own(name.into()), from: 0 }
    }
}
impl From<&String> for At {
    fn from(name: &String) -> At {
        At::from(name.as_str())
    }
}

/// What a field of an op is given.
pub enum Field<'a> {
    At(At),
    /// a prepared weight of the model's
    Weight(&'a str),
    Int(i64),
    Float(f64),
    /// (it is left out)
    None,
}
impl From<At> for Field<'_> {
    fn from(a: At) -> Self {
        Field::At(a)
    }
}
impl From<&At> for Field<'_> {
    fn from(a: &At) -> Self {
        Field::At(a.clone())
    }
}
impl From<Option<At>> for Field<'_> {
    fn from(a: Option<At>) -> Self {
        a.map_or(Field::None, Field::At)
    }
}
impl<'a> From<&'a str> for Field<'a> {
    fn from(name: &'a str) -> Self {
        Field::Weight(name)
    }
}
impl From<usize> for Field<'_> {
    fn from(n: usize) -> Self {
        Field::Int(n as i64)
    }
}
impl From<u32> for Field<'_> {
    fn from(n: u32) -> Self {
        Field::Int(n.into())
    }
}
impl From<bool> for Field<'_> {
    fn from(on: bool) -> Self {
        Field::Int(on.into())
    }
}
impl From<f32> for Field<'_> {
    fn from(v: f32) -> Self {
        Field::Float(v.into())
    }
}

/// A convolution's numbers.
#[derive(Clone, Copy, Debug)]
pub struct Conv {
    /// times of x
    pub l: usize,
    pub dilation: usize,
    /// zeros in front of x and behind it
    pub before: usize,
    pub after: usize,
    /// y as rows, a time after the other
    pub rows: bool,
}
impl Default for Conv {
    fn default() -> Conv {
        Conv { l: 0, dilation: 1, before: 0, after: 0, rows: false }
    }
}
impl Conv {
    pub fn of(l: usize) -> Conv {
        Conv { l, ..Conv::default() }
    }
    /// y as long as x, for so many taps (an odd number).
    pub fn same(l: usize, taps: usize, dilation: usize) -> Conv {
        let p = dilation * (taps - 1) / 2;
        Conv { l, dilation, before: p, after: p, rows: false }
    }
}

/// One direction of a sequence that goes through an LSTM.
#[derive(Clone, Copy, Debug)]
pub struct Unit {
    /// its rows of g
    pub first: usize,
    pub rows: usize,
    pub back: bool,
    /// which of the matrices, and of g's columns
    pub matrix: usize,
    /// where its planes `[h][rows]` begin in y
    pub y: usize,
}

/// Where the rows of a linear go, and how far apart they are (0: as far as they are wide): 16-bit ones, fp32, added to fp32 ones.
#[derive(Clone, Copy, Debug)]
pub enum To {
    Half(usize),
    Full(usize),
    Onto(usize),
}
/// What lies behind a linear.
#[derive(Clone, Copy, Debug, Default)]
pub enum Act {
    #[default]
    None = 0,
    GeluTanh = 1,
    Gelu = 2,
    Silu = 3,
    Relu = 4,
}
/// The rows `[q | k | v]` of [`Ops::keep_rows`]: 16-bit ones, or fp32 ones with the bias they still lack.
pub enum Qkv {
    Half(At),
    Full(At, At),
}
/// ... and the norms of the heads of q and k: their weights, their eps.
pub struct Keep {
    pub x: Qkv,
    pub norms: Option<(At, At, f32)>,
}
/// The heads of an attention. window: a row sees itself and so many - 1 before it (0: all).
#[derive(Clone, Copy, Debug)]
pub struct Heads {
    pub heads: usize,
    pub kv: usize,
    pub d: usize,
    pub window: usize,
}
/// What a pass of [`Plan::pass`] is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pass {
    Step = 0,
    Prompt = 1,
    Part = 2,
}
/// Positions a page of K and V has.
pub const PAGE: usize = 64;
/// A layer's K and V in pages: `[pages][heads of k and v][64][d]` in 16 bits each. table `[slots][most]`: the pages of every sequence.
#[derive(Clone, Debug)]
pub struct Paged {
    pub k: At,
    pub v: At,
    pub table: At,
    pub pages: usize,
    pub slots: usize,
    pub most: usize,
}
/// The rows of a pass. First those that are a sequence's only one, `steps` of them; then runs of several of a sequence's.
#[derive(Clone, Debug)]
pub struct Rows {
    pub rows: usize,
    pub steps: usize,
    /// `[rows]`: which sequence, at which position
    pub slot: At,
    pub pos: At,
    /// `[steps]`: how many positions such a row sees, its own with them
    pub len: Option<At>,
    /// `[rows][d / 2]` (cos, sin)
    pub cs: At,
    /// `[n][4]`: the sequence, the run's first row, its rows, the first one's position; and n
    pub runs: Option<(At, usize)>,
}
/// Rows of tables by codes: `codes [n][apart]`, of each row the first `books`; book b's table begins at row `off[b]` of `tables [tall][h]`, in 16 bits.
pub struct Codes {
    pub tables: At,
    pub tall: usize,
    pub off: At,
    pub codes: At,
    pub books: usize,
    pub apart: usize,
}
/// What [`Ops::sum_rows`] adds up. add: fp32 rows, how many there are, and which of them (none: the first, for all).
#[derive(Default)]
pub struct Sum {
    pub codes: Option<Codes>,
    pub add: Option<(At, usize, Option<At>)>,
}
/// How a token is drawn, in the order of transformers' logits processors: the repetition penalty, 1 / temperature, top-k, top-p, min-p; then the token whose share of `[0, 1)` holds the row's number.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct Draw {
    /// 1 / temperature; 0: the largest logit
    pub sharp: f32,
    /// 0: all
    pub top_k: i32,
    /// 1 - top_p; 0: all
    pub tail: f32,
    /// min_p
    pub least: f32,
    /// the penalty of tokens that came, and its reciprocal
    pub repeat: [f32; 2],
    /// one more token of the row, behind the others: an end; -1: none
    pub extra: i32,
    pub zero: i32,
}
impl Default for Draw {
    fn default() -> Draw {
        Draw { sharp: 1.0, top_k: 0, tail: 0.0, least: 0.0, repeat: [1.0; 2], extra: -1, zero: 0 }
    }
}
impl Draw {
    pub fn words(l: &[Draw]) -> Vec<i32> {
        l.iter().flat_map(|d| [d.sharp.to_bits() as i32, d.top_k, d.tail.to_bits() as i32, d.least.to_bits() as i32, d.repeat[0].to_bits() as i32, d.repeat[1].to_bits() as i32, d.extra, d.zero]).collect()
    }
}

/// Ops written one after the other: a plan's, or those of a group.
pub trait Ops {
    /// An op of the kernel library with its fields.
    fn op(&mut self, name: &str, fields: &[(&str, Field)]);
    fn table(&mut self, v: &[i32]) -> At;

    fn conv1d(&mut self, x: impl Into<At>, w: &str, b: Option<At>, y: impl Into<At>, c: Conv) {
        let rows = if c.rows { Field::Int(1) } else { Field::None };
        self.op("conv1d", &[("x", x.into().into()), ("w", w.into()), ("b", b.into()), ("y", y.into().into()), ("l", c.l.into()), ("dilation", c.dilation.into()), ("before", c.before.into()), ("after", c.after.into()), ("rows", rows)]);
    }
    fn conv_transpose1d(&mut self, x: impl Into<At>, w: &str, b: Option<At>, y: impl Into<At>, l: usize, padding: usize) {
        self.op("conv_transpose1d", &[("x", x.into().into()), ("w", w.into()), ("b", b.into()), ("y", y.into().into()), ("l", l.into()), ("padding", padding.into())]);
    }
    fn add(&mut self, a: impl Into<At>, b: impl Into<At>, y: impl Into<At>, n: usize) {
        self.op("add", &[("a", a.into().into()), ("b", b.into().into()), ("y", y.into().into()), ("n", n.into())]);
    }
    fn leaky_relu(&mut self, x: impl Into<At>, y: impl Into<At>, n: usize, slope: f32) {
        self.op("leaky_relu", &[("x", x.into().into()), ("y", y.into().into()), ("n", n.into()), ("slope", slope.into())]);
    }
    fn gelu_tanh(&mut self, x: impl Into<At>, y: impl Into<At>, n: usize) {
        self.op("gelu_tanh", &[("x", x.into().into()), ("y", y.into().into()), ("n", n.into())]);
    }
    /// `ab`: `[alpha | 1 / alpha]`, a value a channel each.
    fn snake(&mut self, x: impl Into<At>, ab: impl Into<At>, y: impl Into<At>, [c, t]: [usize; 2]) {
        self.op("snake", &[("x", x.into().into()), ("ab", ab.into().into()), ("y", y.into().into()), ("c", c.into()), ("t", t.into())]);
    }
    fn layer_norm1d(&mut self, x: impl Into<At>, w: impl Into<At>, b: impl Into<At>, y: impl Into<At>, [c, t]: [usize; 2], eps: f32) {
        self.op("layer_norm1d", &[("x", x.into().into()), ("w", w.into().into()), ("b", b.into().into()), ("y", y.into().into()), ("c", c.into()), ("t", t.into()), ("eps", eps.into())]);
    }
    fn instance_norm1d(&mut self, x: impl Into<At>, w: impl Into<At>, b: impl Into<At>, y: impl Into<At>, [c, t]: [usize; 2], eps: f32) {
        self.op("instance_norm1d", &[("x", x.into().into()), ("w", w.into().into()), ("b", b.into().into()), ("y", y.into().into()), ("c", c.into()), ("t", t.into()), ("eps", eps.into())]);
    }
    /// Over planes `[heads d][t]`.
    fn attention1d(&mut self, [q, k, v]: [At; 3], o: impl Into<At>, t: usize, heads: usize, d: usize, scale: f32) {
        self.op("attention1d", &[("q", q.into()), ("k", k.into()), ("v", v.into()), ("o", o.into().into()), ("t", t.into()), ("heads", heads.into()), ("d", d.into()), ("scale", scale.into())]);
    }
    /// `g` `[rows][wide]`: what the inputs and biases give the gates (in torch's order i f g o) of every matrix side by side; `w` `[matrices][4 h][h]`.
    fn lstm1d(&mut self, g: impl Into<At>, w: impl Into<At>, units: &[Unit], y: impl Into<At>, h: usize, rows: usize, wide: usize) {
        let two = |v: usize| [v as u32 as i32, (v as u64 >> 32) as i32];
        let u: Vec<i32> = units.iter().flat_map(|u| [[u.first as i32, u.rows as i32], [u.back as i32, u.matrix as i32], two(u.y), two(u.rows)].concat()).collect();
        let at = self.table(&u);
        self.op("lstm1d", &[("g", g.into().into()), ("w", w.into().into()), ("units", at.into()), ("y", y.into().into()), ("u", units.len().into()), ("h", h.into()), ("rows", rows.into()), ("wide", wide.into())]);
    }
    /// `y[c][i] = x[c][at[i]]`, `at` a table of n places.
    fn gather1d(&mut self, x: impl Into<At>, at: impl Into<At>, y: impl Into<At>, [c, t]: [usize; 2], n: usize) {
        self.op("gather1d", &[("x", x.into().into()), ("at", at.into().into()), ("y", y.into().into()), ("c", c.into()), ("t", t.into()), ("n", n.into())]);
    }
    fn rms_norm1d(&mut self, x: impl Into<At>, w: impl Into<At>, y: impl Into<At>, [c, t]: [usize; 2], eps: f32) {
        self.op("rms_norm1d", &[("x", x.into().into()), ("w", w.into().into()), ("y", y.into().into()), ("c", c.into()), ("t", t.into()), ("eps", eps.into())]);
    }
    /// Every channel with taps of its own, `w [taps][c]`; y as long as x, `before` zeros in front.
    #[allow(clippy::too_many_arguments)]
    fn depthwise1d(&mut self, x: impl Into<At>, w: impl Into<At>, b: Option<At>, y: impl Into<At>, [c, t]: [usize; 2], taps: usize, dilation: usize, before: usize) {
        self.op("depthwise1d", &[("x", x.into().into()), ("w", w.into().into()), ("b", b.into()), ("y", y.into().into()), ("c", c.into()), ("t", t.into()), ("taps", taps.into()), ("dilation", dilation.into()), ("before", before.into())]);
    }
    /// The exact one.
    fn gelu(&mut self, x: impl Into<At>, y: impl Into<At>, n: usize) {
        self.op("gelu", &[("x", x.into().into()), ("y", y.into().into()), ("n", n.into())]);
    }
    fn elu(&mut self, x: impl Into<At>, y: impl Into<At>, n: usize) {
        self.op("elu", &[("x", x.into().into()), ("y", y.into().into()), ("n", n.into()), ("slope", 1f32.into())]);
    }
    fn tanh(&mut self, x: impl Into<At>, y: impl Into<At>, n: usize) {
        self.op("tanh", &[("x", x.into().into()), ("y", y.into().into()), ("n", n.into())]);
    }
    /// `y = r + s x`, s a value a channel.
    fn scale_add1d(&mut self, x: impl Into<At>, s: impl Into<At>, r: impl Into<At>, y: impl Into<At>, [c, t]: [usize; 2]) {
        self.op("scale_add1d", &[("x", x.into().into()), ("s", s.into().into()), ("r", r.into().into()), ("y", y.into().into()), ("c", c.into()), ("t", t.into())]);
    }
    /// Planes `[heads][d][t]` turned in place, a head's halves by `cs`: `[d / 2][t]` cosines, then as many sines.
    fn rope1d(&mut self, x: impl Into<At>, cs: impl Into<At>, heads: usize, d: usize, t: usize) {
        self.op("rope1d", &[("x", x.into().into()), ("cs", cs.into().into()), ("heads", heads.into()), ("d", d.into()), ("t", t.into())]);
    }
    /// `y [f][t] = (g sigmoid(g)) v` of `x [g | v]`.
    fn swiglu1d(&mut self, x: impl Into<At>, y: impl Into<At>, [f, t]: [usize; 2]) {
        self.op("swiglu1d", &[("x", x.into().into()), ("y", y.into().into()), ("f", f.into()), ("t", t.into())]);
    }
    /// [`Ops::attention1d`] whose times see `back` before them and `ahead` behind them.
    #[allow(clippy::too_many_arguments)]
    fn attention1d_near(&mut self, [q, k, v]: [At; 3], o: impl Into<At>, t: usize, heads: usize, d: usize, scale: f32, back: usize, ahead: usize) {
        self.op("attention1d", &[("q", q.into()), ("k", k.into()), ("v", v.into()), ("o", o.into().into()), ("t", t.into()), ("heads", heads.into()), ("d", d.into()), ("scale", scale.into()), ("back", back.into()), ("ahead", ahead.into())]);
    }
    /// `y [d][t]` = the sum over the levels of the entries `codes [t][q]` name in `table [q][v][d]`, + bias.
    fn code_sum1d(&mut self, codes: impl Into<At>, table: impl Into<At>, bias: Option<At>, y: impl Into<At>, t: usize, [q, v, d]: [usize; 3]) {
        self.op("code_sum1d", &[("codes", codes.into().into()), ("table", table.into().into()), ("bias", bias.into()), ("y", y.into().into()), ("t", t.into()), ("q", q.into()), ("v", v.into()), ("d", d.into())]);
    }
    /// Codes `[t][q]` of planes y by the books of [`Maker::books`] called `of`. cross: they have a table of what levels make of each other; apart: y has planes for every level.
    #[allow(clippy::too_many_arguments)]
    fn code_search1d(&mut self, y: impl Into<At>, of: &str, cross: bool, apart: bool, codes: impl Into<At>, t: usize, [q, v, k]: [usize; 3]) {
        let (half, x) = (At::from(format!("{of}.half").as_str()), cross.then(|| At::from(format!("{of}.cross").as_str())));
        self.op("code_search1d", &[("y", y.into().into()), ("books", At::from(of).into()), ("half", half.into()), ("cross", x.into()), ("codes", codes.into().into()), ("t", t.into()), ("q", q.into()), ("v", v.into()), ("k", k.into()), ("apart", apart.into())]);
    }
    /// Planes with their ends drawn out: the last value again, or (mirror) mirrored about it.
    fn pad1d(&mut self, x: impl Into<At>, y: impl Into<At>, [c, t]: [usize; 2], left: usize, right: usize, mirror: bool) {
        self.op("pad1d", &[("x", x.into().into()), ("y", y.into().into()), ("c", c.into()), ("t", t.into()), ("left", left.into()), ("right", right.into()), ("mirror", mirror.into())]);
    }
    fn lerp1d(&mut self, x: impl Into<At>, y: impl Into<At>, [c, t]: [usize; 2], up: usize) {
        self.op("lerp1d", &[("x", x.into().into()), ("y", y.into().into()), ("c", c.into()), ("t", t.into()), ("up", up.into())]);
    }
    /// The first `head` and the last `tail` of y's n values times f, in place.
    fn scale_ends1d(&mut self, y: impl Into<At>, f: impl Into<At>, n: usize, head: usize, tail: usize) {
        self.op("scale_ends1d", &[("y", y.into().into()), ("f", f.into().into()), ("n", n.into()), ("head", head.into()), ("tail", tail.into())]);
    }
    /// Every channel normed over its times, then `w x + b` (and the exact gelu of that).
    fn channel_norm1d(&mut self, x: impl Into<At>, [w, b]: [At; 2], y: impl Into<At>, [c, t]: [usize; 2], eps: f32, gelu: bool) {
        self.op("channel_norm1d", &[("x", x.into().into()), ("w", w.into()), ("b", b.into()), ("y", y.into().into()), ("c", c.into()), ("t", t.into()), ("eps", eps.into()), ("gelu", gelu.into())]);
    }
    /// `y [2][c]`: the means of the channels, then their deviations, over times that weigh softmax(a), or alike.
    fn channel_stats1d(&mut self, x: impl Into<At>, a: Option<At>, y: impl Into<At>, [c, t]: [usize; 2]) {
        self.op("channel_stats1d", &[("x", x.into().into()), ("a", a.into()), ("y", y.into().into()), ("c", c.into()), ("t", t.into())]);
    }
    /// Rows of a matrix on one vector, `y [rows] = (w [rows][k] . x [k] + b) + plus`: what a style says to the norms behind it.
    fn dots1d(&mut self, w: impl Into<At>, x: impl Into<At>, b: impl Into<At>, plus: Option<At>, y: impl Into<At>, [rows, k]: [usize; 2]) {
        self.op("dots1d", &[("w", w.into().into()), ("x", x.into().into()), ("b", b.into().into()), ("plus", plus.into()), ("y", y.into().into()), ("rows", rows.into()), ("k", k.into())]);
    }
    /// `y [rows][out] = x [rows][in]` through a matrix. With a norm x are fp32 rows, taken by their RMSNorm (its weight, its eps), else 16-bit ones.
    fn linear(&mut self, x: impl Into<At>, norm: Option<(At, f32)>, w: &str, y: impl Into<At>, rows: usize, to: To) {
        let (norm, eps) = norm.map_or((Field::None, Field::None), |n| (n.0.into(), n.1.into()));
        let (mode, ld) = match to { To::Half(ld) => (0usize, ld), To::Full(ld) => (1, ld), To::Onto(ld) => (2, ld) };
        self.op("linear", &[("x", x.into().into()), ("norm", norm), ("w", w.into()), ("y", y.into().into()), ("rows", rows.into()), ("ldy", ld.into()), ("eps", eps), ("mode", mode.into())]);
    }
    /// `y = act(x w + bias)` of 16-bit rows, as fp32 rows or 16-bit ones.
    fn dense(&mut self, x: impl Into<At>, w: &str, y: impl Into<At>, rows: usize, act: Act, full: bool) {
        self.op("dense", &[("x", x.into().into()), ("w", w.into()), ("y", y.into().into()), ("rows", rows.into()), ("act", (act as usize).into()), ("full", full.into())]);
    }
    /// `y += down (silu(gate x) up x)`, x as [`Ops::linear`]'s; y may be x.
    fn mlp(&mut self, x: impl Into<At>, norm: Option<(At, f32)>, [up, down]: [&str; 2], y: impl Into<At>, rows: usize) {
        let (norm, eps) = norm.map_or((Field::None, Field::None), |n| (n.0.into(), n.1.into()));
        self.op("mlp", &[("x", x.into().into()), ("norm", norm), ("up", up.into()), ("down", down.into()), ("y", y.into().into()), ("rows", rows.into()), ("eps", eps)]);
    }
    /// 16-bit rows `[q | k | v]`: q as [`Ops::attend`] reads it, normed and rotated, k and v into the pages of their sequence.
    fn keep_rows(&mut self, x: Keep, q: impl Into<At>, r: &Rows, h: Heads, p: &Paged) {
        let (bf, full, bias) = match x.x { Qkv::Half(x) => (Some(x), None, None), Qkv::Full(x, b) => (None, Some(x), Some(b)) };
        let (qn, kn, eps) = x.norms.map_or((None, None, Field::None), |n| (Some(n.0), Some(n.1), n.2.into()));
        self.op("keep_rows", &[
            ("x", bf.into()), ("xf", full.into()), ("bias", bias.into()), ("q_norm", qn.into()), ("k_norm", kn.into()), ("cs", (&r.cs).into()), ("slot", (&r.slot).into()), ("pos", (&r.pos).into()),
            ("table", (&p.table).into()), ("k", (&p.k).into()), ("v", (&p.v).into()), ("q", q.into().into()), ("rows", r.rows.into()), ("heads", h.heads.into()), ("kv_heads", h.kv.into()), ("d", h.d.into()),
            ("pages", p.pages.into()), ("slots", p.slots.into()), ("most", p.most.into()), ("eps", eps), ("window", h.window.into()),
        ]);
    }
    /// Attention of rows q over the pages of their sequences: o as wide as q.
    fn attend(&mut self, q: impl Into<At>, o: impl Into<At>, r: &Rows, h: Heads, p: &Paged) {
        let step = |a: &At| if r.steps > 0 { Field::At(a.clone()) } else { Field::None };
        let runs = r.runs.clone();
        self.op("attend", &[
            ("q", q.into().into()), ("k", (&p.k).into()), ("v", (&p.v).into()), ("table", (&p.table).into()), ("slot", step(&r.slot)), ("len", r.len.as_ref().map_or(Field::None, step)),
            ("runs", runs.map(|x| x.0).into()), ("o", o.into().into()), ("steps", r.steps.into()), ("runs_n", r.runs.as_ref().map_or(0, |x| x.1).into()), ("rows", r.rows.into()), ("heads", h.heads.into()),
            ("kv_heads", h.kv.into()), ("d", h.d.into()), ("pages", p.pages.into()), ("slots", p.slots.into()), ("most", p.most.into()), ("window", h.window.into()),
        ]);
    }
    /// `y` 16 bits = the RMSNorm of fp32 rows `[rows][h]`.
    fn norm_rows(&mut self, x: impl Into<At>, w: impl Into<At>, y: impl Into<At>, [rows, h]: [usize; 2], eps: f32) {
        self.op("norm_rows", &[("x", x.into().into()), ("w", w.into().into()), ("y", y.into().into()), ("rows", rows.into()), ("h", h.into()), ("eps", eps.into())]);
    }
    /// `x += add`; `y` 16 bits = the LayerNorm of x.
    fn ln_rows(&mut self, x: impl Into<At>, add: Option<At>, [w, b]: [Option<At>; 2], y: impl Into<At>, [rows, h]: [usize; 2], eps: f32) {
        self.op("ln_rows", &[("x", x.into().into()), ("add", add.into()), ("w", w.into()), ("b", b.into()), ("y", y.into().into()), ("rows", rows.into()), ("h", h.into()), ("eps", eps.into())]);
    }
    /// 16-bit rows as fp32.
    fn wide_rows(&mut self, x: impl Into<At>, y: impl Into<At>, [rows, h]: [usize; 2]) {
        self.op("wide_rows", &[("x", x.into().into()), ("y", y.into().into()), ("rows", rows.into()), ("h", h.into())]);
    }
    /// `y[i]` = the sum of the rows its codes name in the tables of its books, and of a row more.
    fn sum_rows(&mut self, s: Sum, y: impl Into<At>, [n, h]: [usize; 2]) {
        let (add, all, row) = s.add.map_or((None, 0, None), |a| (Some(a.0), a.1, a.2));
        let (t, tall, off, codes, books, ldc) = s.codes.map_or((None, 0, None, None, 0, 0), |c| (Some(c.tables), c.tall, Some(c.off), Some(c.codes), c.books, c.apart));
        self.op("sum_rows", &[
            ("t", t.into()), ("off", off.into()), ("codes", codes.into()), ("add", add.into()), ("add_row", row.into()), ("y", y.into().into()), ("n", n.into()), ("h", h.into()), ("books", books.into()), ("ldc", ldc.into()),
            ("tall", tall.into()), ("all", all.into()),
        ]);
    }
    /// A token of each row of logits `[n][wide]`, of the first `v` of a row and of the one more its [`Draw`] may name.
    fn draw_rows(&mut self, logits: impl Into<At>, wide: usize, v: usize, how: impl Into<At>, u: (At, usize), seen: Option<(At, usize)>, out: (At, usize), n: usize) {
        let (seen, lds) = seen.map_or((None, 0), |s| (Some(s.0), s.1));
        self.op("draw_rows", &[
            ("logits", logits.into().into()), ("p", how.into().into()), ("u", u.0.into()), ("seen", seen.into()), ("out", out.0.into()), ("n", n.into()), ("v", v.into()), ("ldl", wide.into()), ("ldu", u.1.into()),
            ("lds", lds.into()), ("ldo", out.1.into()),
        ]);
    }
    fn copy(&mut self, x: impl Into<At>, y: impl Into<At>, n: usize) {
        self.op("copy", &[("x", x.into().into()), ("y", y.into().into()), ("n", n.into())]);
    }
}

/// What a plan is sent as: numbers of any size in groups of seven bits (the lowest first), and words by their place among all words. `engine/src/pipeline/plan.h` says what stands where.
#[derive(Default)]
struct Bytes(Vec<u8>);
impl Bytes {
    fn n(&mut self, mut v: u64) {
        while v > 127 {
            self.0.push(v as u8 | 128);
            v >>= 7;
        }
        self.0.push(v as u8);
    }
}
const BUFFER: u8 = 0;
const INPUT: u8 = 1;
const VALUE: u8 = 2;
/// (a name somebody gave: what is kept, a part of the model)
const OWN: u8 = 3;
const INT: u8 = 4;
const FLOAT: u8 = 5;
/// ... of a thing, from some value on
const FROM: u8 = 8;

/// The words of a plan, each once.
#[derive(Default)]
struct Words {
    of: BTreeMap<Rc<str>, u32>,
    all: Bytes,
}
impl Words {
    fn at(&mut self, w: &str) -> u64 {
        if let Some(i) = self.of.get(w) {
            return (*i).into();
        }
        let i = self.of.len() as u32;
        self.of.insert(w.into(), i);
        self.all.n(w.len() as u64);
        self.all.0.extend_from_slice(w.as_bytes());
        i.into()
    }
}

/// What a stage of a model does.
#[derive(Default)]
pub struct Plan {
    words: Words,
    /// (how many there are, and they)
    buffers: (u64, Bytes),
    inputs: (u64, Bytes),
    steps: (u64, Bytes),
    read: (u64, Bytes),
    keep: (u64, Bytes),
    gone: (u64, Bytes),
    sizes: Vec<usize>,
    all: Vec<u8>,
    /// where the inputs lie in it
    came: Vec<(usize, usize)>,
    names: [u32; 3],
    whole: bool,
}
impl Plan {
    pub fn new() -> Plan {
        Plan::default()
    }
    fn name(&mut self, kind: u8) -> At {
        self.names[kind as usize] += 1;
        At { name: Name::Made(kind, self.names[kind as usize] - 1), from: 0 }
    }
    /// Memory for n values. It is there from the first step that has it to the last; what is read before it was written is zeros.
    pub fn buffer(&mut self, n: usize) -> At {
        self.buffers.0 += 1;
        self.buffers.1.n(n as u64);
        self.name(BUFFER)
    }
    /// ... that lives on under this name, for the next runs of this call: what comes back means it in their plans as well.
    pub fn kept(&mut self, name: &str, n: usize) -> At {
        self.buffer(n);
        let w = self.words.at(name);
        self.keep.0 += 1;
        self.keep.1.n(self.names[BUFFER as usize] as u64 - 1);
        self.keep.1.n(w);
        name.into()
    }
    /// Gives up what a run before kept under this name, once this one has been done with it. Plans that were made for a loop go with it: they are made anew.
    pub fn let_go(&mut self, name: &str) {
        let w = self.words.at(name);
        self.gone.0 += 1;
        self.gone.1.n(w);
    }
    /// Numbers that come with this run.
    pub fn input<T: Copy>(&mut self, v: &[T]) -> At {
        self.inputs.0 += 1;
        self.inputs.1.n(self.all.len() as u64);
        self.inputs.1.n(v.len() as u64);
        self.came.push((self.all.len(), size_of_val(v)));
        self.all.extend_from_slice(raw(v));
        self.name(INPUT)
    }
    /// Optional boundary for a region. The library chooses how to split it. See [`Plan::whole_groups`] for requiring a single dispatch.
    pub fn fuse(&mut self, f: impl FnOnce(&mut Group)) {
        let steps = std::mem::take(&mut self.steps);
        f(&mut Group { plan: self });
        // (how many ops, twice, and what kind of a group: 0 is one nobody drew)
        let (n, ops) = std::mem::replace(&mut self.steps, steps);
        self.steps.0 += 1;
        self.steps.1.n(n * 4 + if self.whole { 2 } else { 1 });
        self.steps.1.0.extend_from_slice(&ops.0);
    }
    /// A step of a network with so many rows (a row or a few of every sequence; at most 64): what stands in it queues, and as much of it as the decode kernel has stages for - all of a transformer
    /// from its rows to the token that is drawn - is one launch. The bits are those of the ops one by one.
    pub fn step(&mut self, rows: usize, f: impl FnOnce(&mut Plan)) {
        self.pass(rows, Pass::Step, false, f);
    }
    /// ... that is a step, a prompt's rows (of a few rows what can queue does), or a part of a pass that is neither, as its head. recurrent: of a network with Gated DeltaNets, whose stages have
    /// kernels of their own.
    pub fn pass(&mut self, rows: usize, what: Pass, recurrent: bool, f: impl FnOnce(&mut Plan)) {
        assert!(rows < 1 << 20);
        let steps = std::mem::take(&mut self.steps);
        f(self);
        let (n, ops) = std::mem::replace(&mut self.steps, steps);
        self.steps.0 += 1 + n;
        self.steps.1.n(n * 4 + 3);
        self.steps.1.n(rows as u64 | ((what as u64) + if recurrent { 4 } else { 0 }) << 20);
        self.steps.1.0.extend_from_slice(&ops.0);
    }
    /// From here on a group has to be one kernel, or the run fails: for tests of a plan that was made for the kernels there are.
    pub fn whole_groups(&mut self, on: bool) {
        self.whole = on;
    }
    /// Asks for n values of a buffer when all is done.
    pub fn read(&mut self, a: &At, n: usize) {
        self.read.0 += 1;
        let mut to = std::mem::take(&mut self.read.1);
        self.thing(&mut to, a);
        to.n(n as u64);
        self.read.1 = to;
        self.sizes.push(n);
    }
    fn thing(&mut self, to: &mut Bytes, a: &At) {
        let (kind, n) = match &a.name {
            Name::Made(kind, n) => (*kind, u64::from(*n)),
            Name::Own(w) => (OWN, self.words.at(w)),
        };
        to.0.push(if a.from > 0 { kind | FROM } else { kind });
        to.n(n);
        if a.from > 0 {
            to.n(a.from as u64);
        }
    }
    fn write(&mut self, name: &str, fields: &[(&str, Field)]) {
        let mut to = std::mem::take(&mut self.steps.1);
        to.n(self.words.at(name));
        to.n(fields.iter().filter(|f| !matches!(f.1, Field::None)).count() as u64);
        for (k, v) in fields {
            if matches!(v, Field::None) {
                continue;
            }
            to.n(self.words.at(k));
            match v {
                Field::At(a) => self.thing(&mut to, a),
                Field::Weight(w) => {
                    to.0.push(OWN);
                    to.n(self.words.at(w));
                }
                Field::Int(n) => {
                    to.0.push(INT);
                    to.0.extend_from_slice(&n.to_le_bytes());
                }
                Field::Float(v) => {
                    to.0.push(FLOAT);
                    to.0.extend_from_slice(&v.to_le_bytes());
                }
                Field::None => {}
            }
        }
        self.steps.1 = to;
    }
    fn bytes(&self) -> Vec<u8> {
        let mut b = Bytes(vec![FORM]);
        b.n(self.words.of.len() as u64);
        b.0.extend_from_slice(&self.words.all.0);
        for (n, l) in [&self.buffers, &self.keep, &self.gone, &self.inputs, &self.steps, &self.read] {
            b.n(*n);
            b.0.extend_from_slice(&l.0);
        }
        b.0
    }
}
/// Plans nobody waits for that are under way at most.
const LOOSE: usize = 8;
/// The form a plan is written in.
const FORM: u8 = 1;
impl Ops for Plan {
    fn op(&mut self, name: &str, fields: &[(&str, Field)]) {
        self.steps.0 += 1;
        self.steps.1.n(4);
        self.write(name, fields);
    }
    fn table(&mut self, v: &[i32]) -> At {
        self.input(v)
    }
}

/// The ops of a group ([`Plan::fuse`]).
pub struct Group<'a> {
    plan: &'a mut Plan,
}
impl Group<'_> {
    /// What one op of the group hands to the next. It has no memory where one kernel does both.
    pub fn value(&mut self) -> At {
        self.plan.name(VALUE)
    }
}
impl Ops for Group<'_> {
    fn op(&mut self, name: &str, fields: &[(&str, Field)]) {
        self.plan.steps.0 += 1;
        self.plan.write(name, fields);
    }
    fn table(&mut self, v: &[i32]) -> At {
        self.plan.input(v)
    }
}

/// A plan that was sent and is at work, or waits for the one before it ([`Engine::start`]).
#[must_use = "what a plan gives comes when it is waited for"]
pub struct Running {
    sent: u64,
    sizes: Vec<usize>,
}

/// A plan that runs again and again with other inputs, a loop's: it is written and sent once ([`Engine::made`]).
pub struct Made {
    key: String,
    id: u64,
    plan: Option<Vec<u8>>,
    all: Vec<u8>,
    came: Vec<(usize, usize)>,
    sizes: Vec<usize>,
}
impl Made {
    /// What an input is the next time: as many numbers as it was made with.
    pub fn set<T: Copy>(&mut self, input: &At, v: &[T]) {
        let Name::Made(INPUT, n) = input.name else { panic!("only an input can be set") };
        let (at, n) = self.came[n as usize];
        self.all[at..at + n].copy_from_slice(raw(v));
    }
}

/// What a run took.
#[derive(Clone, Debug, Default)]
pub struct Took {
    pub ops: u64,
    pub launches: u64,
    pub ms: f64,
    pub peak_mb: f64,
}

impl<'a> Engine<'a> {
    pub fn new(carrier: Box<dyn Carrier + 'a>) -> Engine<'a> {
        Engine { carrier, free: Cell::new(false), plans: Cell::new(0), loose: Default::default() }
    }
    /// Lets kernels round in another order where that is faster (off at first). Before a model is made: its weights are laid out for it.
    pub fn free_rounding(&self, on: bool) {
        self.free.set(on);
    }
    /// The kernel library that is there: its version, ops, fields and kinds of weights.
    pub fn kernels(&self) -> Result<Json> {
        Ok(self.carrier.ask(&json!({"cmd": "kernels"}), &[])?.0)
    }
    /// The tensors of a model file ([`Call::open`](crate::Call::open)'s paths, and what [`Tensors`] says of them), and those of its own words that are asked for.
    pub fn tensors(&self, path: &str, meta: &[&str]) -> Result<Tensors> {
        let (a, _) = self.carrier.ask(&json!({"cmd": "tensors", "path": path, "meta": meta}), &[])?;
        let f = &a["files"][0];
        Ok(Tensors { path: path.into(), gguf: f["gguf"] == true, meta: serde_json::from_value(f["meta"].clone())?, config: f["config"].clone(), shapes: serde_json::from_value(f["tensors"].clone())? })
    }
    /// Rows of tables of a file, in fp32, a list for each: a table of words is large, and a text needs few of its rows.
    pub fn rows(&self, path: &str, of: &[(&str, &[usize])]) -> Result<Vec<Vec<f32>>> {
        let tables: Vec<Json> = of.iter().map(|(n, r)| json!({"name": n, "rows": r})).collect();
        let (_, b) = self.carrier.ask(&json!({"cmd": "tensor_rows", "path": path, "tables": tables}), &[])?;
        let all: usize = of.iter().map(|t| t.1.len()).sum();
        let mut out = Vec::new();
        let mut at = 0;
        // (all tables of one call are as wide as each other, or asked for on their own)
        let wide = if all == 0 { 0 } else { b.len() / 4 / all };
        for (_, r) in of {
            out.push(floats(b.get(at..at + r.len() * wide * 4).ok_or_else(|| Error::new("the engine gave less than was asked for"))?));
            at += r.len() * wide * 4;
        }
        Ok(out)
    }
    /// Values of some tensors in fp32, in the order of the names.
    pub fn values(&self, t: &Tensors, names: &[&str]) -> Result<Vec<Vec<f32>>> {
        let (a, b) = self.carrier.ask(&json!({"cmd": "tensor_values", "path": t.path, "names": names}), &[])?;
        cut(&b, a["values"].as_array().into_iter().flatten().filter_map(|n| n.as_u64()).map(|n| n as usize), names.len())
    }
    /// The model of this name, made now if it does not lie on the card (any more). The name has to say all that it is made of: a file's hash or date, its options.
    pub fn model(&self, key: &str, make: impl FnOnce(&mut Maker) -> Result) -> Result<Model> {
        let key = format!("{key}{}", if self.free.get() { "|free" } else { "" });
        let (there, kept) = self.carrier.ask(&json!({"cmd": "plan_model", "key": key}), &[])?;
        if there["loaded"] == true {
            return Ok(Model { key, about: there["about"].clone(), host: floats(&kept) });
        }
        let mut m = Maker::default();
        make(&mut m)?;
        let (about, host) = m.host.take().unwrap_or_default();
        // (the numbers of this side behind those of the card)
        let card = m.all.len();
        m.all.extend_from_slice(raw(&host));
        let mut what = json!({"cmd": "plan_model", "key": key, "weights": m.weights, "data": m.data, "about": about, "host": card});
        for (k, v) in m.from {
            what[k] = v;
        }
        self.carrier.ask(&self.asked(what), &m.all)?;
        Ok(Model { key, about, host })
    }
    fn asked(&self, mut j: Json) -> Json {
        if self.free.get() {
            j["rounding"] = json!("free");
        }
        j
    }
    /// Runs a plan: what it asked for, one list each.
    pub fn run(&self, m: &Model, p: Plan) -> Result<Vec<Vec<f32>>> {
        self.end(self.start(m, p)?)
    }
    /// Sends a plan and goes on: the next one can be made while this one is at work, and the card does not wait for it. Plans run in the order in which they are started.
    pub fn start(&self, m: &Model, mut p: Plan) -> Result<Running> {
        let (at, plan) = (p.all.len(), p.bytes());
        p.all.extend_from_slice(&plan);
        let what = self.asked(json!({"cmd": "plan_run", "key": m.key, "plan": [at, plan.len()]}));
        Ok(Running { sent: self.carrier.send(&what, &p.all)?, sizes: p.sizes })
    }
    /// Sends a plan nobody waits for: it stands in front of those sent after it, and if it goes wrong the next one that is waited for says so.
    pub fn send(&self, m: &Model, p: Plan) -> Result {
        let r = self.start(m, p)?;
        self.loose.borrow_mut().push(r.sent);
        // (only so many are under way at once: the first ones are waited for where there are more)
        let first = { let mut l = self.loose.borrow_mut(); if l.len() > LOOSE { Some(l.remove(0)) } else { None } };
        first.map_or(Ok(()), |s| self.carrier.wait(s).map(|_| ()))
    }
    /// A plan for a loop. It keeps nothing under a new name; what it reads and writes for the next time is there already ([`Plan::kept`] of a plan before it).
    pub fn made(&self, m: &Model, p: Plan) -> Made {
        self.plans.set(self.plans.get() + 1);
        Made { key: m.key.clone(), id: self.plans.get(), plan: Some(p.bytes()), all: p.all, came: p.came, sizes: p.sizes }
    }
    /// Starts it with the inputs it has now.
    pub fn again(&self, m: &mut Made) -> Result<Running> {
        let what = match m.plan.take() {
            None => json!({"cmd": "plan_run", "key": m.key, "made": m.id}),
            Some(plan) => {
                let what = json!({"cmd": "plan_run", "key": m.key, "plan": [m.all.len(), plan.len()], "as": m.id});
                let sent = self.carrier.send(&self.asked(what), &[&m.all[..], &plan].concat())?;
                return Ok(Running { sent, sizes: m.sizes.clone() });
            }
        };
        Ok(Running { sent: self.carrier.send(&self.asked(what), &m.all)?, sizes: m.sizes.clone() })
    }
    /// What a plan that was started asked for.
    pub fn end(&self, r: Running) -> Result<Vec<Vec<f32>>> {
        self.timed(r).map(|r| r.0)
    }
    /// ... and what it took.
    pub fn timed(&self, Running { sent, sizes }: Running) -> Result<(Vec<Vec<f32>>, Took)> {
        let before: Vec<u64> = {
            let mut l = self.loose.borrow_mut();
            let n = l.partition_point(|s| *s < sent);
            l.drain(..n).collect()
        };
        for s in before {
            self.carrier.wait(s)?;
        }
        let (a, b) = self.carrier.wait(sent)?;
        if a["gone"] == true {
            bail!("the model gave its place on the card to another one: run it again");
        }
        let took = Took { ops: a["ops"].as_u64().unwrap_or(0), launches: a["launches"].as_u64().unwrap_or(0), ms: a["timings"]["total_ms"].as_f64().unwrap_or(0.0), peak_mb: a["peak_mb"].as_f64().unwrap_or(0.0) };
        let n = sizes.len();
        Ok((cut(&b, sizes.into_iter(), n)?, took))
    }
}
fn cut(b: &[u8], sizes: impl Iterator<Item = usize>, many: usize) -> Result<Vec<Vec<f32>>> {
    let (mut at, mut out) = (0, Vec::new());
    for n in sizes {
        out.push(floats(b.get(at..at + n * 4).ok_or_else(|| Error::new("the engine gave less than was asked for"))?));
        at += n * 4;
    }
    if out.len() != many {
        bail!("the engine gave less than was asked for");
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;


    #[test]
    fn a_plan_says_what_runs() {
        let mut p = Plan::new();
        let (x, y) = (p.input(&[1f32, 2.0]), p.kept("state", 300));
        p.fuse(|g| {
            let v = g.value();
            g.add(&x, &x, &v, 2);
            g.leaky_relu(&v, &y, 2, 0.5);
        });
        p.copy("table", y.at(200), 1);
        p.read(&y.at(1), 1);
        let words = ["state", "add", "a", "b", "y", "n", "leaky_relu", "x", "slope", "copy", "table"];
        let mut want = vec![1, words.len() as u8];
        words.iter().for_each(|w| { want.push(w.len() as u8); want.extend_from_slice(w.as_bytes()); });
        let (int, float) = (|v: i64| [&[4u8][..], &v.to_le_bytes()].concat(), |v: f64| [&[5u8][..], &v.to_le_bytes()].concat());
        want.extend([1, 0xac, 2, /* kept */ 1, 0, 0, /* let go of */ 0, /* inputs */ 1, 0, 2, /* steps */ 2, 2 * 4 + 1]);
        want.extend([&[1, 4, 2, 1, 0, 3, 1, 0, 4, 2, 0, 5][..], &int(2)].concat());
        want.extend([&[6, 4, 7, 2, 0, 4, 3, 0, 5][..], &int(2), &[8], &float(0.5)].concat());
        want.extend([&[4, 9, 3, 7, 3, 10, 4, 11, 0, 200, 1, 5][..], &int(1)].concat());
        want.extend([1, 11, 0, 1, 1]);
        assert_eq!(p.bytes(), want);
        assert_eq!((p.all.len(), p.sizes), (8, vec![1]));
    }

    /// A model is asked for by its name and made where it is not there; plans are sent one behind the other, and what each gives is its own.
    #[test]
    fn a_model_is_made_once() {
        #[derive(Default)]
        struct Told(std::cell::RefCell<Vec<Json>>);
        impl Carrier for &Told {
            fn send(&self, what: &Json, with: &[u8]) -> Result<u64> {
                self.0.borrow_mut().push(json!([what["cmd"], what["key"], with.len()]));
                Ok(self.0.borrow().len() as u64)
            }
            fn wait(&self, sent: u64) -> Result<(Json, Vec<u8>)> {
                Ok((json!({"loaded": sent > 1}), raw(&[sent as f32]).to_vec()))
            }
        }
        let t = Told::default();
        let e = Engine::new(Box::new(&t));
        e.model("a", |m| { m.linear("w", &[1.0; 6], [2, 3]); Ok(()) }).unwrap();
        let m = e.model("a", |_| panic!("it is there")).unwrap();
        assert_eq!(json!(*t.0.borrow()), json!([["plan_model", "a", 0], ["plan_model", "a", 24], ["plan_model", "a", 0]]));
        let plan = || { let mut p = Plan::new(); let y = p.buffer(1); p.read(&y, 1); p };
        let (one, two) = (e.start(&m, plan()).unwrap(), e.start(&m, plan()).unwrap());
        assert_eq!((e.end(two).unwrap(), e.end(one).unwrap()), (vec![vec![5.0]], vec![vec![4.0]]));
    }
}
