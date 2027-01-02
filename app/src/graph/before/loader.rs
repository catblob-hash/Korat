//! What a model computes in stood on the nodes that run it (up to 12-26); it stands on the loader of the model now, where the library in use has it there. And
//! a latent's length was in seconds: it is a number of frames, as its width and height are numbers of pixels. Whether a language model's kernels may
//! round otherwise was one of the settings of the node that ran it (`llm`): it is an option of its loader, or of the LLM service itself.

use super::*;

const KIND: &str = "activation";
const BLOCKS: &str = "activation_blocks";

const SONG: Op = Op("make-song");

/// The nodes that run a model: the input its loader is wired to, and the parts of the model they run.
const RAN: [(Op, &str, &[&str]); 12] = [
    (Op::Encode, "te", &["te", "vision"]),
    (Op::TextH3, "te", &["te", "vision"]),
    (Op::TextLtx, "te", &["te", "vision"]),
    (Op::EncodeAudio, "te", &["te", "vision"]),
    (Op::Sample, "model", &["dit"]),
    (Op::VaeDecode, "vae", &["vae"]),
    (Op::VaeDecodeVideo, "vae", &["vae"]),
    (Op::Upscale, "model", &["dit"]),
    (Op::MoveFigure, "model", &["dit"]),
    (Op::VisionSegment, "model", &["vision"]),
    (Op::Speak, "model", &["speech"]),
    (SONG, "model", &["planner", "dit"]),
];

/// Pictures a second of what the video models make: a latent's length was told in seconds of these.
const FPS: f64 = 24.0;

/// Whether the library in use has the type a model computes in on the model's loader, this node no longer.
fn moved(op: Op) -> bool {
    def(op).activation().is_none() && is_loader(Op::LoadModel)
}

fn is_loader(op: Op) -> bool {
    line::stages(op).is_some() || def(op).activation().is_some_and(|m| m.on.is_empty())
}

/// The input and the parts of the model of a node that said what they compute in.
pub(super) fn said_of(op: Op) -> Option<(&'static str, &'static [&'static str])> {
    RAN.iter().find(|r| r.0 == op && !r.2.is_empty() && moved(op)).map(|r| (r.1, r.2))
}

/// The options a file's nodes still have of it.
pub(super) fn gone(op: Op) -> &'static [&'static str] {
    match op {
        Op::EmptyLatent if def(op).widget("length").is_some() => &["seconds"],
        op if said_of(op).is_some() => &[KIND, BLOCKS],
        _ => &[],
    }
}

/// What a node says its model computes in, taken off it: the type, and those written for the blocks (`None`: it has neither, as one of now).
fn taken(p: &mut Params, parts: &[&str]) -> Option<(String, String)> {
    let (kind, blocks) = (p.remove(KIND), p.remove(BLOCKS));
    let before = p.remove("precision");
    let panel = || before.as_ref().and_then(|p| parts.iter().filter_map(|s| p[format!("{s}.a")].as_str()).find(|a| !matches!(*a, "" | "auto")).map(str::to_owned));
    if kind.is_none() && blocks.is_none() && before.is_none() {
        return None;
    }
    let text = |v: Option<Value>| v.map(|v| form::num_text(&v).trim().to_owned()).unwrap_or_default();
    let kind = Some(text(kind)).filter(|k| !matches!(k.as_str(), "" | "默认")).or_else(panel).unwrap_or_default();
    Some((kind, text(blocks)))
}

/// The loaders whose model comes into a node's input, also past a Switch or a list; whether it is wired straight to one.
fn loaders(g: &Graph, id: u64, input: &str) -> (Vec<u64>, bool) {
    let Some((first, _)) = source(g, id, input) else { return Default::default() };
    if g.node(first).is_some_and(|n| is_loader(n.op)) {
        return (vec![first], true);
    }
    let (mut left, mut seen, mut found) = (vec![first], HashSet::from([first]), Vec::new());
    while let Some(at) = left.pop() {
        if g.node(at).is_some_and(|n| is_loader(n.op)) {
            found.push(at);
            continue;
        }
        left.extend(g.wires.iter().filter(|w| w.to == at).map(|w| w.from).filter(|f| seen.insert(*f)));
    }
    (found, false)
}

/// Sets on a loader what its model computes in ("": as it has it).
fn put(g: &mut Graph, id: u64, (kind, blocks): &(String, String)) {
    let Some(n) = g.node_mut(id) else { return };
    // (one with a line has them there: `line`)
    let has = |key: &str| def(n.op).widget(key).is_some() || line::gone(n.op).contains(&key);
    let set: Vec<(&str, &String)> = [(KIND, kind), (BLOCKS, blocks)].into_iter().filter(|(k, v)| !v.is_empty() && has(k)).collect();
    n.params.extend(set.into_iter().map(|(k, v)| (k.to_owned(), json!(v))));
}

/// The option of a loader: its model's kernels may round otherwise than their baseline; and what it was among a language model's settings.
const ROUNDING: &str = "rounding";
const GDN: &str = "gdn-fp16";

/// Takes the switch off the settings of a node that runs a language model (whether it was on). What is left empty goes with it.
fn switched(p: &mut Params) -> bool {
    let Some(own) = p.get_mut("llm").and_then(Value::as_object_mut) else { return false };
    let Some(l) = own.get_mut("lossy").and_then(Value::as_array_mut) else { return false };
    let n = l.len();
    l.retain(|x| x != GDN);
    let (was, none) = (l.len() < n, l.is_empty());
    if was && none {
        own.remove("lossy");
        if own.is_empty() {
            p.remove("llm");
        }
    }
    was
}

/// The switch of a language model's settings as its loader has it. A loader of several nodes, of which not all had it on: another one for those
/// that had.
fn roundings(g: &mut Graph) {
    let has = |g: &Graph, id: u64| g.node(id).is_some_and(|n| def(n.op).widget(ROUNDING).is_some());
    for id in of(g, Op::LlmServe) {
        if has(g, id) && g.node_mut(id).is_some_and(|n| switched(&mut n.params)) {
            put_on(g, id);
        }
    }
    let mut by: Vec<(u64, Vec<u64>)> = Vec::new();
    for id in of(g, Op::TextGen) {
        let (from, straight) = loaders(g, id, "te");
        // (none it can go to: it stays, and holds)
        if from.is_empty() || !from.iter().all(|l| has(g, *l)) || !g.node_mut(id).is_some_and(|n| switched(&mut n.params)) {
            continue;
        }
        if !straight {
            from.into_iter().for_each(|l| put_on(g, l));
            continue;
        }
        match by.iter_mut().find(|b| b.0 == from[0]) {
            Some(b) => b.1.push(id),
            None => by.push((from[0], vec![id])),
        }
    }
    for (loader, ids) in by {
        let others = g.wires.iter().any(|w| w.from == loader && !ids.contains(&w.to) && g.node(w.to).is_some_and(|n| n.op == Op::TextGen));
        if !others {
            put_on(g, loader);
            continue;
        }
        let Some(own) = models::again(g, loader, 150.0) else { continue };
        put_on(g, own);
        for id in ids {
            if let Some((_, out)) = source(g, id, "te") {
                wire(g, (own, out), id, "te");
            }
        }
    }
}

fn put_on(g: &mut Graph, id: u64) {
    if let Some(n) = g.node_mut(id) {
        n.params.insert(ROUNDING.into(), json!(true));
    }
}

pub(super) fn renew(g: &mut Graph) {
    lengths(g);
    roundings(g);
    // each loader wired straight to nodes that run its model: which, and what they said
    let mut by: Vec<(u64, Vec<(u64, &'static str, Option<(String, String)>)>)> = Vec::new();
    for (op, input, parts) in RAN {
        for id in of(g, op) {
            if !moved(op) {
                continue;
            }
            let said = g.node_mut(id).and_then(|n| taken(&mut n.params, parts));
            let (from, straight) = loaders(g, id, input);
            if !straight {
                // (one behind a Switch is several nodes' in ways only a run tells: it computes as the last of them said)
                if let Some(said) = &said {
                    from.into_iter().for_each(|l| put(g, l, said));
                }
                continue;
            }
            match by.iter_mut().find(|b| b.0 == from[0]) {
                Some(b) => b.1.push((id, input, said)),
                None => by.push((from[0], vec![(id, input, said)])),
            }
        }
    }
    for (loader, nodes) in by {
        if nodes.iter().all(|n| n.2.is_none()) {
            continue;
        }
        // (nodes that said different things of one loader's model: a loader for each, which only names the same file once more)
        let mut ways: Vec<((String, String), Vec<(u64, &str)>)> = Vec::new();
        for (id, input, said) in nodes {
            let said = said.unwrap_or_default();
            match ways.iter_mut().find(|w| w.0 == said) {
                Some(w) => w.1.push((id, input)),
                None => ways.push((said, vec![(id, input)])),
            }
        }
        for (k, (said, nodes)) in ways.iter().enumerate().rev() {
            if k == 0 {
                put(g, loader, said);
                continue;
            }
            let Some(own) = models::again(g, loader, 150.0 * k as f32) else { continue };
            put(g, own, said);
            for (id, input) in nodes {
                if let Some((_, out)) = source(g, *id, input) {
                    wire(g, (own, out), *id, input);
                }
            }
        }
    }
}

/// A latent's seconds as frames, on the grid of the model it is for.
fn lengths(g: &mut Graph) {
    if def(Op::EmptyLatent).widget("length").is_none() {
        return;
    }
    for n in g.nodes.iter_mut().filter(|n| n.op == Op::EmptyLatent) {
        let family = n.family();
        if let Some(s) = n.params.remove("seconds").and_then(|v| v.as_f64()) {
            n.params.insert("length".into(), json!(frames(s, library::active().families[&family]["group"] == "ltx")));
        }
    }
}

fn frames(seconds: f64, ltx: bool) -> f64 {
    let n = (seconds * FPS).round().max(0.0) as u32;
    // (LTX: 8 n + 1, 0 as long as what the prompt says; MiniMax H3: the next 17 n + 5)
    f64::from(match ltx {
        true if n == 0 => 0,
        true => n / 8 * 8 + 1,
        false => { let n = n.max(22); n + (22 - n % 17) % 17 }
    })
}

/// Whether a file's node of this kind can have a wire into an option that is not there any more, or is a loader one goes to.
pub(in crate::graph) fn concerns(op: Op) -> bool {
    !gone(op).is_empty() || !line::gone(op).is_empty() || is_loader(op)
}

/// Where a wire of a file into an option that is not there any more goes now.
pub(in crate::graph) enum Now {
    /// into this option of the loader
    Loader(u64, &'static str),
    /// into the latent's length, times the pictures a second
    Frames,
    /// into a text that is written like this, and that into the line ([`line::ARGS`]) of this node (none: its own)
    Line(Option<u64>, String),
}

/// `from`: what is wired into the node's input of this name.
pub(in crate::graph) fn wired(op: Op, input: &str, from: &dyn Fn(&str) -> Option<(u64, Op)>) -> Option<Now> {
    if op == Op::EmptyLatent && input == "seconds" && gone(op).contains(&"seconds") {
        return Some(Now::Frames);
    }
    if let Some(piece) = line::wired(op, input) {
        return Some(Now::Line(None, piece));
    }
    let key = [KIND, BLOCKS].into_iter().find(|k| *k == input)?;
    let (loader, kind) = from(said_of(op)?.0)?;
    if let Some(piece) = line::wired(kind, key) {
        return Some(Now::Line(Some(loader), piece));
    }
    (is_loader(kind) && def(kind).widget(key).is_some()).then_some(Now::Loader(loader, key))
}

/// The expression that makes frames of seconds.
pub(in crate::graph) const TIMES: &str = "a * 24";

#[cfg(test)]
#[path = "loader_tests.rs"]
mod tests;
