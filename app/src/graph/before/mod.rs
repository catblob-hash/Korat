//! The nodes of before: a workflow file may still have them, nothing else does. Their slots and widgets are kept here (no words: they are never
//! shown), for a file's wires and values to be read by, and [`renew`] puts the nodes of now in their place. They are in no category, so in
//! no list, and nothing runs them.
//!
//! A node whose slots change gets a new key, and what it was comes here: a wire in a file is a number, which would lead somewhere else.
//! An option whose choices are called something else keeps its key; [`Renamed`] says what was called what.

use std::sync::OnceLock;

use super::*;

mod gen_nodes;
mod image;
pub(super) mod line;
pub(super) mod loader;
pub(super) mod made;
mod media;
mod models;
pub(super) mod solid;
pub(super) mod old;
pub(super) mod panel;
mod text;
pub(super) mod then;

use old::{EDIT_FORMATS, VIDU_PRESETS, encoder_family, pictures};

/// The choices of an option that are called something else now: the node, the option, (then, now).
pub(super) type Renamed = (Op, &'static str, &'static [(&'static str, &'static str)]);

/// Options a node of now had, which a file's values are still read for: what they said is said another way.
pub(super) type Gone = (Op, &'static [&'static str]);

pub(super) fn gone(op: Op) -> impl Iterator<Item = &'static str> {
    [gen_nodes::GONE].into_iter().flatten().filter(move |g| g.0 == op).flat_map(|g| g.1.iter().copied()).chain(loader::gone(op).iter().copied()).chain(line::gone(op).iter().copied()).chain(solid::gone(op).iter().copied())
}

pub(super) fn defs(v: &mut Vec<Def>) {
    for defs in [old::defs, gen_nodes::defs, made::defs, image::defs, text::defs, media::defs, models::defs] {
        defs(v);
    }
}

/// An input of a node of now that a file tells by what it was called: what it is called now (else what the file says).
pub(super) fn input_now<'a>(op: Op, said: &'a str) -> &'a str {
    image::INPUTS.iter().chain(made::INPUTS).find(|(o, then, _)| *o == op && *then == said).map_or(said, |(_, _, now)| *now)
}

/// Inputs that showed one by one: the first, then the next once the one before was wired.
fn growing(names: &[&'static str], ty: Ty, first_required: bool) -> Vec<SlotDef> {
    names.iter().enumerate().map(|(i, n)| SlotDef { optional: i > 0 || !first_required, grow: i > 0, ..slot_of(n, ty) }).collect()
}

/// A node of before as far as a file is read by it.
fn was(op: Op, key: &'static str, inputs: Vec<SlotDef>, outputs: Vec<SlotDef>, widgets: Vec<W>) -> Def {
    Def { key, title: "", inputs, outputs, widgets, width: 260.0, lost: Some("旧版节点：重新打开这个工作流"), ..Def::bare(op) }
}

/// Whether a kind of node is one of before.
pub fn is(op: Op) -> bool {
    all().contains_key(op.0)
}

fn all() -> &'static HashMap<&'static str, Def> {
    static ALL: OnceLock<HashMap<&'static str, Def>> = OnceLock::new();
    ALL.get_or_init(|| {
        let mut v = Vec::new();
        defs(&mut v);
        for d in &mut v {
            sockets(d, &|_| false);
        }
        v.into_iter().map(|d| (d.op.0, d)).collect()
    })
}

pub(super) fn def_of(op: Op) -> Option<&'static Def> {
    all().get(op.0)
}

/// Puts the nodes of now in place of those of before, wires, values, places and names kept. Nothing happens to a graph with none.
pub(super) fn renew(g: &mut Graph) {
    for n in &mut g.nodes {
        let now: Vec<(String, Value)> = n.params.iter().filter_map(|(key, v)| Some((key.clone(), choice_now(n.op, key, v)?))).collect();
        if !now.is_empty() {
            n.params.extend(now);
        }
    }
    // (twice, and the media nodes first: some put another's node of before beside their own)
    for _ in 0..2 {
        for renew in [media::renew, gen_nodes::renew, made::renew, image::renew, text::renew, models::renew] {
            renew(g);
        }
    }
    panel::renew(g);
    loader::renew(g);
    line::renew(g);
    g.sync_wired();
}

/// The inputs of a kind of node that keeps its key, by what they go by, as they stood while a file told a wire's input by its number alone (up to
/// 12-24), where its options are in another order now.
pub(super) fn inputs_then(op: Op) -> Option<&'static [&'static str]> {
    models::inputs_then(op).or_else(|| media::THEN.iter().find(|(o, _)| *o == op).map(|(_, ids)| *ids))
}

/// Whether an option did not show for a family's model in a file that does not say what its nodes were given by themselves ([`own::KEY`]): what the file
/// has is nobody's.
pub(super) fn did_not_show(op: Op, key: &str, family: &str) -> bool {
    (op, key, family) == (Op::Sample, "steps", "h3")
}

/// What a choice of an option is called now (`None`: as it was).
pub(super) fn choice_now(op: Op, key: &str, v: &Value) -> Option<Value> {
    let renamed = [gen_nodes::RENAMED, image::RENAMED, text::RENAMED, media::RENAMED, models::RENAMED];
    let (.., names) = renamed.into_iter().flatten().find(|(o, k, _)| (*o, *k) == (op, key))?;
    let is = crate::form::num_text(v);
    names.iter().find(|(then, _)| *then == is).map(|(_, now)| json!(now))
}

/// An option's value as it is called now.
#[cfg(test)]
pub(super) fn called_now(op: Op, key: &str, v: Value) -> Value {
    choice_now(op, key, &v).unwrap_or(v)
}

/// The nodes of a kind.
fn of(g: &Graph, op: Op) -> Vec<u64> {
    g.nodes.iter().filter(|n| n.op == op).map(|n| n.id).collect()
}

/// What an input goes by: its key, its name where it has none.
fn slot_id(s: &SlotDef) -> &'static str {
    if s.key.is_empty() { s.name } else { s.key }
}

fn input_at(op: Op, id: &str) -> Option<usize> {
    file::input_called(op, id)
}

/// What is wired into a node's input.
fn source(g: &Graph, id: u64, input: &str) -> Option<(u64, usize)> {
    g.input_of(id, input_at(g.node(id)?.op, input)?)
}

/// Wires an output into an input told by what it goes by. (What does not go together any more is left loose.)
fn wire(g: &mut Graph, (from, out): (u64, usize), to: u64, input: &str) {
    if let Some(p) = g.node(to).and_then(|n| input_at(n.op, input)) {
        let _ = g.connect(from, out, to, p);
    }
}

/// Where an output's wires go.
fn goes_to(g: &Graph, id: u64, out: usize) -> Vec<(u64, usize)> {
    g.wires.iter().filter(|w| w.from == id && w.out == out).map(|w| (w.to, w.port)).collect()
}

/// A node beside another: in its pack, some way off it.
fn beside(g: &mut Graph, id: u64, op: Op, (dx, dy): (f32, f32)) -> u64 {
    let (x, y, pack) = g.node(id).map_or((0.0, 0.0, 0), |n| (n.x, n.y, n.pack));
    let new = g.add(op, x + dx, y + dy);
    if let Some(i) = g.nodes.iter().position(|n| n.id == new) {
        let n = g.nodes.remove(i);
        g.nodes.insert(i, Node { pack, ..line::unsaid(n) });
    }
    new
}

/// Sets values of a node.
fn set(g: &mut Graph, id: u64, values: &[(&str, Value)]) {
    if let Some(n) = g.node_mut(id) {
        n.params.extend(values.iter().map(|(k, v)| ((*k).to_owned(), v.clone())));
    }
}

/// Makes a node one of `op`, in its place, by its name and id. The values of options both have are kept, then `values` sees what it had
/// and what it has now. An input's wire goes into the one that goes by the same name, or as `ins` says (then, now; "" nowhere); an
/// output's as `outs` says, or into the same one where that says nothing.
fn turn(g: &mut Graph, id: u64, op: Op, ins: &[(&str, &str)], outs: &[(usize, usize)], values: impl FnOnce(&Params, &mut Params)) {
    let Some(i) = g.nodes.iter().position(|n| n.id == id) else { return };
    let (from, to) = (def(g.nodes[i].op), def(op));
    let port = |p: usize| {
        let was = slot_id(from.inputs.get(p)?);
        let now = ins.iter().find(|(then, _)| *then == was).map_or(was, |(_, now)| *now);
        input_at(op, now)
    };
    let out = |o: usize| outs.iter().find(|(then, _)| *then == o).map(|(_, now)| *now).or(if outs.is_empty() { Some(o) } else { None }).filter(|o| *o < to.outputs.len());
    let mut n = line::unsaid(Node::new(id, op, g.nodes[i].x, g.nodes[i].y));
    let mut old = std::mem::replace(&mut g.nodes[i], Node::new(id, op, 0.0, 0.0));
    let kept: Vec<&str> = to.widgets.iter().map(W::key).chain([SEED_CONTROL, FAM_KEY, "precision"]).chain(loader::gone(op).iter().copied()).collect();
    n.params.extend(old.params.iter().filter(|(k, _)| kept.contains(&k.as_str())).map(|(k, v)| (k.clone(), v.clone())));
    values(&old.params, &mut n.params);
    (n.w, n.title, n.pack, n.collapsed, n.bypassed) = (old.w, std::mem::take(&mut old.title), old.pack, old.collapsed, old.bypassed);
    (n.layout, n.images, n.shown, n.texts) = (std::mem::take(&mut old.layout), std::mem::take(&mut old.images), std::mem::take(&mut old.shown), std::mem::take(&mut old.texts));
    g.nodes[i] = n;
    // (all of them out first, then in again: a wire that no longer fits is left out. What comes in before what goes out, which can be of its kind)
    let (mut mine, others): (Vec<Wire>, Vec<Wire>) = std::mem::take(&mut g.wires).into_iter().partition(|w| w.from == id || w.to == id);
    g.wires = others;
    mine.sort_by_key(|w| w.from == id);
    for w in mine {
        let (o, p) = (if w.from == id { out(w.out) } else { Some(w.out) }, if w.to == id { port(w.port) } else { Some(w.port) });
        if let (Some(o), Some(p)) = (o, p) {
            let _ = g.connect(w.from, o, w.to, p);
        }
    }
    for pack in &mut g.packs {
        // (two slots that are one now are let out once)
        let now = |list: &[(u64, usize)], at: &dyn Fn(usize) -> Option<usize>| {
            let mut had = HashSet::new();
            list.iter().filter_map(|&(n, s)| Some((n, if n == id { at(s)? } else { s }))).filter(|s| had.insert(*s)).collect()
        };
        (pack.ins, pack.outs) = (now(&pack.ins, &port), now(&pack.outs, &out));
    }
}

/// Takes a node out, what came into its input `input` going on to where its output `out` went.
fn bridge(g: &mut Graph, id: u64, input: &str, out: usize) {
    let (from, to) = (source(g, id, input), goes_to(g, id, out));
    g.wires.retain(|w| w.from != id && w.to != id);
    g.nodes.retain(|n| n.id != id);
    if let Some((f, o)) = from {
        for (n, p) in to {
            let _ = g.connect(f, o, n, p);
        }
    }
}
