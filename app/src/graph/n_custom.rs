//! The API node whose request the user writes (`media::run::custom`), in its settings: what is written there makes the
//! node. Each value of the body is an input named by its key, each result asked for an output. The key, which brings its
//! provider's address, is picked as on the other API nodes.
//!
//! What a node is made of is its kind's ([`Def`]), so every shape such a node takes is a kind of its own, made when it is
//! first met and kept: the kind has its number. The files have only the request; a node read from one is of the
//! shape that is read of it ([`op_for`]).

use std::collections::HashMap;
use std::sync::{LazyLock, RwLock};

use serde_json::json;

use super::local::LocalOut;
use super::*;
use crate::formats;
use crate::media::run::custom;
use crate::media::run::custom::request::{self, Asked, Kind};
use crate::media::{self, File};

/// The parts of the request, and the last of it that could be read (what the node goes by while something in it is
/// being typed).
const PARTS: [&str; 5] = [custom::PATH, custom::HEADERS, custom::BODY, custom::QUERY, custom::OUTPUTS];
const GOOD: &str = "read";

/// The values such a node keeps in a file besides its widgets'.
pub(super) const KEPT: [&str; 6] = [custom::PATH, custom::HEADERS, custom::BODY, custom::QUERY, custom::OUTPUTS, GOOD];

/// The kind of node a request makes.
fn shape(op: Op, plain: &Def, inputs: &[(String, Kind, bool)], outputs: &[String]) -> Def {
    let word = |s: &str| -> &'static str { s.to_owned().leak() };
    let mut widgets = plain.widgets.clone();
    let mut slots = Vec::new();
    for (name, kind, grow) in inputs {
        let name = word(name);
        let key = word(&widget_key(name, *kind));
        let (w, ty) = match kind {
            Kind::Text { lines } => (Some(W::Text { key, label: name, multiline: *lines, def: "" }), Ty::Any),
            Kind::Int => (Some(W::Int { key, label: name, min: -SEED_MAX, max: SEED_MAX, step: 1.0, def: 0.0 }), Ty::Number),
            Kind::Seed { large } => (Some(W::Int { key, label: name, min: -1.0, max: if *large { SEED_MAX } else { 2_147_483_647.0 }, step: 1.0, def: 0.0 }), Ty::Number),
            Kind::Float => (Some(W::Float { key, label: name, min: -NUM_MAX, max: NUM_MAX, step: 0.1, def: 0.0 }), Ty::Number),
            Kind::Bool => (Some(W::Toggle { key, label: name, def: false }), Ty::Bool),
            Kind::Wire | Kind::File => (None, Ty::Any),
        };
        slots.push(SlotDef { optional: true, grow: *grow, widget: w.map(|_| key), socket: w.is_some(), key: name, ..slot_of(name, ty) });
        widgets.extend(w);
    }
    let outputs = if outputs.is_empty() { plain.outputs.clone() } else { outputs.iter().map(|n| SlotDef { key: word(n), ..slot_of(word(n), Ty::Any) }).collect() };
    Def { op, inputs: slots, outputs, widgets, ..plain.clone() }
}

/// What the widget of an input is called among the node's values: a name of the user's, told from the node's own. (A seed
/// has the dice of every seed.)
fn widget_key(name: &str, kind: Kind) -> String {
    if name == "seed" && matches!(kind, Kind::Seed { .. }) { "seed".into() } else { format!("{}{name}", custom::INPUT) }
}

/// Whether a slot of a kind of node is named by the user: shown as it is written, in every language.
pub fn as_written(op: Op, s: &SlotDef) -> bool {
    number(op).is_some() && !s.key.is_empty() && !s.key.starts_with(OUT)
}

/// The same of a widget.
pub fn written_label(w: &W) -> bool {
    w.key().starts_with(custom::INPUT)
}

/// A name of the user's in the letters MCP takes (`None`: it has none of them).
pub fn mcp_name(s: &str) -> Option<String> {
    let name: String = s.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' { c } else { '_' }).take(64).collect();
    let name = name.trim_matches('_');
    (!name.is_empty()).then(|| name.to_owned())
}

/// Whether an input of such a node is a file by how it is written (`{base64}`, `{url}`).
pub fn slot_takes_file(op: Op, port: usize) -> bool {
    let Some(k) = number(op) else { return false };
    SHAPES.read().is_ok_and(|s| s.all.get(k).is_some_and(|(_, files)| files.contains(&port)))
}

// ---------------------------------------------------------------- the shapes

type Shape = (Vec<(String, Kind, bool)>, Vec<String>);

#[derive(Default)]
struct Shapes {
    /// Each with which of its inputs are files.
    all: Vec<(&'static Def, Vec<usize>)>,
    at: HashMap<(usize, Shape), Op>,
}

static SHAPES: LazyLock<RwLock<Shapes>> = LazyLock::new(Default::default);
/// Between the kind's name and a shape's number.
const SHAPE: char = '\u{3}';

/// Which shape of such a node a kind is (`None`: the plain one, or another sort of node).
fn number(op: Op) -> Option<usize> {
    op.0.split_once(SHAPE)?.1.parse().ok()
}

pub(super) fn def_of(op: Op) -> Option<&'static Def> {
    SHAPES.read().ok()?.all.get(number(op)?).map(|(d, _)| *d)
}

fn op_of_shape(plain: Op, shape: Shape) -> Op {
    if shape == Shape::default() {
        return plain;
    }
    let base = def(plain);
    let at = (std::ptr::from_ref(base) as usize, shape);
    let Ok(mut s) = SHAPES.write() else { return plain };
    if let Some(op) = s.at.get(&at) {
        return *op;
    }
    let op = Op(library::word(&format!("{}{SHAPE}{}", base.key, s.all.len())));
    let files = at.1.0.iter().enumerate().filter(|(_, (_, kind, _))| *kind == Kind::File).map(|(i, _)| i).collect();
    s.all.push((Box::leak(Box::new(self::shape(op, base, &at.1.0, &at.1.1))), files));
    s.at.insert(at, op);
    op
}

fn text_of(p: &Params, k: &str) -> String {
    p.get(k).and_then(Value::as_str).unwrap_or_default().to_owned()
}

/// The request of a node, read; else what is wrong with it.
pub fn asked(p: &Params) -> Result<Asked, String> {
    request::read(&text_of(p, custom::PATH), &text_of(p, custom::HEADERS), &text_of(p, custom::BODY))
}

/// The request a node goes by: as it is written, else as it last could be read.
fn asked_last(p: &Params) -> Asked {
    asked(p)
        .or_else(|_| {
            let was = |k: &str| p.get(GOOD).and_then(|g| g[k].as_str()).unwrap_or_default();
            request::read(was(custom::PATH), was(custom::HEADERS), was(custom::BODY))
        })
        .unwrap_or_default()
}

fn shape_of(plain: Op, a: &Asked, p: &Params) -> Op {
    let inputs = a.inputs.iter().map(|i| (i.name.clone(), i.kind, i.grow)).collect();
    op_of_shape(plain, (inputs, request::outputs(&text_of(p, custom::OUTPUTS)).into_iter().map(|o| o.name).collect()))
}

/// The kind of node that a file calls `key`, with these values; one whose request the user writes gets the values it has
/// none of.
pub(super) fn op_for(key: &str, p: &mut Params) -> Option<Op> {
    let plain = super::op_of(key).or_else(|| Some(Op::named(key)).filter(|op| super::before::is(*op)))?;
    if def(plain).does() != Does::Custom {
        return Some(plain);
    }
    let a = asked_last(p);
    let op = shape_of(plain, &a, p);
    for i in a.inputs.iter().filter(|i| has_widget(i.kind)) {
        let k = widget_key(&i.name, i.kind);
        if !p.contains_key(&k) {
            p.insert(k, i.start.clone());
        }
    }
    Some(op)
}

fn has_widget(k: Kind) -> bool {
    !matches!(k, Kind::Wire | Kind::File)
}

/// Where each of some names is among others now: the same name, or, when one is new and one is gone, that one, called
/// something else (a key being typed over).
fn moved(was: &[&str], now: &[&str], alike: impl Fn(usize, usize) -> bool) -> Vec<Option<usize>> {
    let mut to: Vec<Option<usize>> = was.iter().map(|n| now.iter().position(|x| x == n)).collect();
    let new: Vec<usize> = (0..now.len()).filter(|k| !to.contains(&Some(*k))).collect();
    let gone: Vec<usize> = (0..was.len()).filter(|k| to[*k].is_none()).collect();
    if let ([k], [g]) = (&new[..], &gone[..])
        && alike(*g, *k)
    {
        to[*g] = Some(*k);
    }
    to
}

/// Writes a part of a node's request, and makes the node what it now is: wires and values stay with the inputs they are
/// of. While it cannot be read, the node stays as it was.
pub fn write(app: &mut App, id: u64, part: &'static str, text: String) {
    let g = &mut app.graph;
    let Some(n) = g.node_mut(id).filter(|n| def(n.op).does() == Does::Custom) else { return };
    if text_of(&n.params, part) == text {
        return;
    }
    let was = asked_last(&n.params);
    let good = json!({custom::PATH: text_of(&n.params, custom::PATH), custom::HEADERS: text_of(&n.params, custom::HEADERS), custom::BODY: text_of(&n.params, custom::BODY)});
    let could = asked(&n.params).is_ok();
    n.params.insert(part.into(), json!(text));
    let now = match asked(&n.params) {
        Ok(a) => {
            n.params.remove(GOOD);
            a
        }
        Err(_) => {
            if could {
                n.params.insert(GOOD.into(), good);
            }
            asked_last(&n.params)
        }
    };
    let (from, to) = (def(n.op), shape_of(Op(n.op.key()), &now, &n.params));
    // the values: one that was not touched is what is written now
    fn names(a: &Asked) -> Vec<&str> {
        a.inputs.iter().map(|i| i.name.as_str()).collect()
    }
    let ty = |op: Op, k: usize| def(op).inputs.get(k).map(|s| s.ty);
    let ins = moved(&names(&was), &names(&now), |a, b| from.inputs.get(a).map(|s| s.ty) == ty(to, b));
    let mut had: HashMap<usize, Value> = HashMap::new();
    for (k, i) in was.inputs.iter().enumerate().filter(|(_, i)| has_widget(i.kind)) {
        let v = n.params.remove(&widget_key(&i.name, i.kind));
        if let (Some(v), Some(to)) = (v.filter(|v| !request::same(v, &i.start)), ins[k]) {
            had.insert(to, v);
        }
    }
    for (k, i) in now.inputs.iter().enumerate().filter(|(_, i)| has_widget(i.kind)) {
        let alike = |v: &Value| (v.is_string(), v.is_number(), v.is_boolean()) == (i.start.is_string(), i.start.is_number(), i.start.is_boolean());
        n.params.insert(widget_key(&i.name, i.kind), had.remove(&k).filter(alike).unwrap_or_else(|| i.start.clone()));
    }
    if n.params.contains_key("seed") {
        n.params.entry(SEED_CONTROL.into()).or_insert_with(|| json!(SEED_FIXED));
    } else {
        n.params.remove(SEED_CONTROL);
    }
    if n.op == to {
        repaint();
        return;
    }
    // what is wired to it, and what it made
    // (the one there is while none is written goes on as the first)
    let label = |d: &Def| d.outputs.iter().map(|s| s.name).collect::<Vec<_>>();
    let found = |d: &Def| d.outputs[0].key.starts_with(OUT);
    let mut outs = moved(&label(from), &label(def(to)), |_, _| true);
    if found(from) != found(def(to)) {
        outs[0] = Some(0);
    }
    let made = std::mem::take(&mut n.outs);
    if !made.is_empty() {
        n.outs = vec![None; def(to).outputs.len()];
        for (d, k) in made.into_iter().zip(&outs) {
            if let Some(k) = k {
                n.outs[*k] = d;
            }
        }
    }
    n.op = to;
    let at = |list: &[Option<usize>], k: usize| list.get(k).copied().flatten();
    let wires = std::mem::take(&mut g.wires);
    for mut w in wires {
        if w.from == id {
            let Some(o) = at(&outs, w.out) else { continue };
            w.out = o;
        }
        if w.to == id {
            let Some(p) = at(&ins, w.port).filter(|p| g.out_ty((w.from, w.out)).zip(ty(to, *p)).is_some_and(|(a, b)| a.fits(b))) else { continue };
            w.port = p;
        }
        g.wires.push(w);
    }
    for p in &mut g.packs {
        let moved = |list: &mut Vec<(u64, usize)>, to: &[Option<usize>]| {
            *list = list.iter().filter_map(|(n, k)| if *n == id { Some((*n, at(to, *k)?)) } else { Some((*n, *k)) }).collect();
        };
        moved(&mut p.ins, &ins);
        moved(&mut p.outs, &outs);
    }
    g.sync_wired();
    repaint();
}

/// Another output of a node: what is at this place of its answers.
pub fn add_output(app: &mut App, id: u64, place: &str) {
    let Some(n) = app.graph.node(id) else { return };
    let now = text_of(&n.params, custom::OUTPUTS);
    if now.lines().any(|l| l.trim() == place || l.trim().ends_with(&format!(": {place}"))) {
        return;
    }
    let text = if now.trim().is_empty() { place.to_owned() } else { format!("{}\n{place}", now.trim_end()) };
    write(app, id, custom::OUTPUTS, text);
    save(app);
}

/// A node back from a step before, in the shape it then had.
pub(super) fn turn(n: &mut Node, op: Op) {
    if n.op != op {
        n.op = op;
        n.outs.clear();
    }
}

// ---------------------------------------------------------------- a run

/// The requests of a node: one per item of what is wired in (the shorter lists cycle).
pub(super) fn items(n: &Node, p: &Params, ins: &[Option<Data>]) -> Result<Vec<media::Item>, String> {
    enum One {
        Is(Value),
        File(File),
    }
    let a = asked(p)?;
    let d = def(n.op);
    let mut lists: Vec<(String, Vec<One>)> = Vec::new();
    for i in &a.inputs {
        let key = format!("{}{}", custom::INPUT, i.name);
        let wired = d.inputs.iter().position(|s| s.key == i.name).and_then(|k| ins.get(k)?.as_ref());
        let Some(data) = wired else {
            let v = p.get(&widget_key(&i.name, i.kind)).filter(|_| has_widget(i.kind)).unwrap_or(&i.start);
            lists.push((key, vec![One::Is(v.clone())]));
            continue;
        };
        let files = |v: &[(std::path::PathBuf, u64)]| v.iter().cloned().map(|(p, h)| One::File(File::Path(p, h))).collect();
        let all: Vec<One> = match data {
            Data::Image(v) => v.iter().cloned().map(|p| One::File(File::Image(p))).collect(),
            Data::Mask(v) => v.iter().cloned().map(|p| One::File(File::Mask(p))).collect(),
            Data::Video(v) | Data::Audio(v) | Data::Files(_, v) => files(v),
            Data::Text(v) => v.iter().map(|s| One::Is(json!(s))).collect(),
            Data::Number(v) => v.iter().map(|x| One::Is(if x.fract() == 0.0 && x.abs() < 9e15 { json!(*x as i64) } else { json!(x) })).collect(),
            Data::Bool(v) => v.iter().map(|b| One::Is(json!(b))).collect(),
            other => return Err(format!("「{}」放不进请求里", other.ty().name())),
        };
        if all.is_empty() {
            return Err(format!("「{}」接进来的是空的", i.name));
        }
        lists.push((key, all));
    }
    let many = lists.iter().map(|(_, v)| v.len()).max().unwrap_or(1);
    let mut items = Vec::new();
    for k in 0..many {
        let mut item = media::Item::default();
        for key in PARTS {
            let s = text_of(p, key);
            if !s.trim().is_empty() {
                item.values.insert(key.to_owned(), json!(s));
            }
        }
        for (name, v) in &lists {
            match &v[k % v.len()] {
                One::Is(x) => drop(item.values.insert(name.clone(), x.clone())),
                One::File(f) => drop(item.files.insert(name.clone(), vec![f.clone()])),
            }
        }
        items.push(item);
    }
    Ok(items)
}

/// What is asked at the address itself has to say something of what it asks.
pub(super) fn wanting(items: &[media::Item]) -> Option<String> {
    items.iter().any(|i| !i.values.contains_key(custom::PATH) && !i.values.contains_key(custom::BODY)).then(|| "还没写请求".to_owned())
}

/// What came back as the node hands it on, each of its outputs: texts, or files by their kind.
pub(super) fn outs_of(op: Op, made: Vec<media::run::Got>) -> Result<LocalOut, String> {
    let mut outs: Vec<Vec<(Data, std::path::PathBuf, u64)>> = vec![Vec::new(); def(op).outputs.len()];
    for g in made {
        let (k, words) = custom::out_of(&g);
        let hash = crate::imgops::hash64(&g.bytes);
        let file = || vec![(g.file.clone(), hash)];
        let ext = g.file.extension().and_then(|e| e.to_str()).unwrap_or_default().to_lowercase();
        let one = if words {
            Data::Text(vec![String::from_utf8_lossy(&g.bytes).into_owned()])
        } else {
            match formats::ty_of(&ext, &g.bytes) {
                Ty::Image if let Ok(img) = crate::decode::open(&g.bytes) => Data::Image(vec![Px::of_img(img)]),
                Ty::Audio => Data::Audio(file()),
                Ty::Video => Data::Video(file()),
                ty => Data::Files(if ty.is_files() { ty } else { Ty::File }, file()),
            }
        };
        if let Some(o) = outs.get_mut(k) {
            o.push((one, g.file.clone(), hash));
        }
    }
    let outs = outs
        .into_iter()
        .map(|v| {
            // (things of several kinds in one place: files, all of them)
            let one_kind = v.iter().all(|(d, ..)| d.ty() == v[0].0.ty());
            match v.len() {
                0 => Ok(None),
                _ if one_kind => Data::concat(v.into_iter().map(|(d, ..)| d).collect()).map(Some),
                _ => Ok(Some(Data::Files(Ty::File, v.into_iter().map(|(_, f, h)| (f, h)).collect()))),
            }
        })
        .collect::<Result<_, String>>()?;
    Ok(LocalOut { outs, shown: Vec::new(), texts: Vec::new() })
}

/// Demo scenes and tests ask no one.
pub(super) fn made_up(op: Op, count: usize, key: u64) -> LocalOut {
    let pictures: Vec<Px> = (0..count).filter_map(|i| image::load_from_memory(&crate::demo::synthetic(512, 512, (key.wrapping_add(i as u64) % 628) as f32 / 100.0)).ok()).map(|i| Px::rgba(i.to_rgba8())).collect();
    let mut outs = vec![Some(Data::Text(vec!["2026".into()])); def(op).outputs.len()];
    outs[0] = Some(Data::Image(pictures));
    LocalOut { outs, shown: Vec::new(), texts: Vec::new() }
}
