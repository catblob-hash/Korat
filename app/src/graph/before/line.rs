//! What a loader's model computes in, what a text generation asked its model for, what an LLM service's requests got and what korat-llm was started with were options of these nodes and a dialog
//! (up to 12-28). They are lines now, as on a command line (`args`, read by the backend: startup.rs, llm_params.rs), where the library in use has them. And a language model has a loader of its own
//! (加载 LLM), which a text generation and an LLM service are wired to: it came out of a Load Text Encoder ([`super::super::file`] leads those wires), or the service named it itself.

use super::*;

pub(in crate::graph) const ARGS: &str = "args";
/// The input a language model's loader is wired into.
pub(in crate::graph) const LLM: &str = "llm";

/// The loaders of the other models, and the parts of the model each has.
const LOADERS: [(Op, &[&str]); 6] =
    [(Op::LoadModel, &["dit"]), (Op::LoadTe, &["te", "vision"]), (Op::LoadVae, &["vae"]), (Op::LoadVision, &["vision"]), (Op::LoadSpeech, &["speech"]), (Op("load-music-model"), &["planner", "dit"])];
/// The options they had, and what each is on their line.
const HAD: [(&str, &str); 4] = [("activation", "--act"), ("activation_blocks", "--act-blocks"), ("attention", "--attn"), ("rounding", FREE)];
const FREE: &str = "--free-rounding";

/// The options a text generation and an LLM service had: what each is on a line, and whether it is a whole number.
const THEN: [(&str, &str, bool); 11] = [
    ("ctx", "--ctx", true),
    ("effort", "--reasoning-effort", false),
    ("max_tokens", "--max-tokens", true),
    ("thinking_budget", "--reasoning-budget", true),
    ("temperature", "--temp", false),
    ("top_p", "--top-p", false),
    ("top_k", "--top-k", true),
    ("seed", "--seed", true),
    ("schema", "--json-schema", false),
    ("regex", "--regex", false),
    ("choices", "--choice", false),
];
/// ... and the dialog's.
const DIALOG: [&str; 2] = ["precision", "llm"];
const EFFORTS: [(&str, &str); 7] = [("关", "off"), ("无", "off"), ("低", "low"), ("中", "medium"), ("高", "high"), ("开", "high"), ("极高", "xhigh")];
/// What a text generation asks for where nobody says anything, and how long a service's conversations are: as before.
const ANSWER: f64 = 4096.0;
const CTX: f64 = 65536.0;

fn has_line(op: Op) -> bool {
    def(op).widget(ARGS).is_some()
}

/// A node out of a file (or put in for one): its line says what the file says, "" where that is nothing. What new loaders have on it (`--compress`) is not for models
/// that were loaded as they lay.
pub(in crate::graph) fn unsaid(mut n: Node) -> Node {
    if has_line(n.op) {
        n.params.insert(ARGS.into(), json!(""));
    }
    n
}

/// Whether a kind of node is wired to a language model's loader, in the library in use.
pub(in crate::graph) fn takes_llm(op: Op) -> bool {
    matches!(op, Op::TextGen | Op::LlmServe) && def(op).inputs.iter().any(|s| s.key == LLM)
}

/// The parts of its model a loader has a line for.
pub(super) fn stages(op: Op) -> Option<&'static [&'static str]> {
    LOADERS.iter().find(|l| l.0 == op && has_line(op)).map(|l| l.1)
}

/// The options a file's nodes still have of it.
pub(in crate::graph) fn gone(op: Op) -> &'static [&'static str] {
    const ALL: [&str; 16] = ["ctx", "effort", "max_tokens", "thinking_budget", "temperature", "top_p", "top_k", "seed", "schema", "regex", "choices", DIALOG[0], DIALOG[1], "model", "loras", "rounding"];
    match op {
        Op::TextGen if takes_llm(op) => &ALL[..13],
        Op::LlmServe if takes_llm(op) => &ALL,
        Op::LoadLlm if has_line(op) => &["activation", "rounding"],
        Op::LoadModel if stages(op).is_some() => &["activation", "activation_blocks", "attention", "rounding"],
        _ if stages(op).is_some() => &["activation", "rounding"],
        _ => &[],
    }
}

/// What a wire into one of these options is on the line, in a text whose inputs are the names in it.
pub(super) fn wired(op: Op, input: &str) -> Option<String> {
    if !gone(op).contains(&input) {
        return None;
    }
    if stages(op).is_some() || op == Op::LoadLlm && input == "rounding" {
        let name = HAD.iter().find(|h| h.0 == input)?.1;
        // (types with commas between them, or none)
        return Some(if input == "activation_blocks" { format!("{name} '{{{input}}}'") } else { format!("{name} {{{input}}}") });
    }
    let (key, name, whole) = THEN.into_iter().find(|t| op == Op::TextGen && t.0 == input)?;
    Some(match key {
        // (a number that came over a wire was made a whole one)
        _ if whole => format!("{name} {{{key}:.0f}}"),
        "regex" | "choices" => format!("{name} '{{{key}}}'"),
        _ => format!("{name} {{{key}}}"),
    })
}

/// A value as one word of the line.
fn word(v: &str) -> String {
    let plain = !v.is_empty() && !v.starts_with('-') && !v.contains(|c: char| c.is_whitespace() || matches!(c, '\'' | '"' | '#' | '\\' | '\u{2018}' | '\u{201c}'));
    if plain { v.to_owned() } else { format!("'{}'", v.replace('\'', r"'\''")) }
}

/// The dialog's settings: the types of the model's parts, and korat-llm's own. (Of one file, on the image engine, only the types: its layers are "te".)
fn dialog(precision: &Value, own: &Value, one_file: bool) -> Vec<String> {
    let mut line = Vec::new();
    let said = |v: &Value| v.as_str().filter(|s| !matches!(*s, "" | "auto")).map(str::to_owned);
    for part in ["dense", "experts", "head", "vision"] {
        let of = match part {
            "dense" if one_file => "te",
            "vision" => part,
            _ if one_file => continue,
            _ => part,
        };
        line.extend(match (said(&precision[format!("{of}.w")]), said(&precision[format!("{of}.a")])) {
            (Some(w), Some(a)) => Some(format!("--{part} {w}/{a}")),
            (Some(w), None) => Some(format!("--{part} {w}")),
            // (the weights as the file has them. Of a GGUF's encoder of pictures alone: that was its loader's)
            (None, Some(a)) if part != "vision" || one_file => Some(format!("--{part} file/{a}")),
            _ => None,
        });
    }
    if one_file {
        return line;
    }
    for (v, name) in [(&precision["kv.w"], "--kv"), (&own["kv"], "--kv"), (&own["spec"], "--spec"), (&own["spec_file"], "--spec-file")] {
        line.extend(said(v).map(|v| format!("{name} {}", word(&v))));
    }
    // (one of the speed-ups only rounds otherwise: that is a word of its own)
    let (free, lossy): (Vec<&str>, Vec<&str>) = own["lossy"].as_array().into_iter().flatten().filter_map(Value::as_str).partition(|l| matches!(*l, "gdn-fp16" | "rounding"));
    if !lossy.is_empty() {
        line.push(format!("--lossy {}", lossy.join(",")));
    }
    line.extend(free.first().map(|_| FREE.to_owned()));
    for (key, name) in [("slots", "--slots"), ("chunk", "--chunk"), ("decode_chunk", "--decode-chunk")] {
        line.extend(own[key].as_f64().map(|v| format!("{name} {v:.0}")));
    }
    line
}

/// What a node of before asked for, its options taken off it. What the backend does by itself is not said; what models do in ways of their own is, as the node had it.
fn taken(op: Op, one_file: bool, p: &mut Params) -> Vec<String> {
    let random = p.remove(SEED_CONTROL).is_some_and(|c| c == SEED_RANDOM);
    let mut line = Vec::new();
    for (key, name, whole) in THEN {
        let Some(v) = p.remove(key) else { continue };
        let said = form::num_text(&v);
        let v = match key {
            // (a seed drawn anew after each run: none is written)
            "seed" if random => continue,
            "max_tokens" if op == Op::TextGen && v.as_f64() == Some(ANSWER) => continue,
            "ctx" if one_file || v.as_f64() == Some(CTX) => continue,
            "thinking_budget" if one_file || v.as_f64() == Some(0.0) => continue,
            "effort" => EFFORTS.iter().find(|e| e.0 == said.trim()).map_or(said, |e| e.1.to_owned()),
            _ if whole => v.as_f64().map_or(said, |v| format!("{v:.0}")),
            _ => said,
        };
        let v = v.trim();
        if v.is_empty() {
            continue;
        }
        // (JSON needs no quotes)
        let json = key == "schema" && serde_json::from_str::<Value>(v).is_ok_and(|v| v.is_object());
        line.push(format!("{name} {}", if json { v.to_owned() } else { word(v) }));
    }
    line
}

/// Puts these behind a node's line. What came over wires is a text in front of it already ([`wired`]): they go there then, but for those it has (a wire is what holds, not what the node said).
fn add(g: &mut Graph, id: u64, mut more: Vec<String>) {
    let front = source(g, id, ARGS).map(|(from, _)| from).filter(|from| g.node(*from).is_some_and(|n| shapes::alike(n.op, Op::TextBox)));
    let had = match front {
        Some(text) => g.node(text).map(|n| n.text("text")),
        None => g.node(id).map(|n| n.text(ARGS)),
    }
    .unwrap_or_default();
    more.retain(|l| l.split(' ').next().is_none_or(|name| !had.split_whitespace().any(|w| w == name)));
    if more.is_empty() {
        return;
    }
    let more = more.join(" ");
    let all = |more: &str| if had.is_empty() { more.to_owned() } else { format!("{had} {more}") };
    match front {
        Some(text) => set(g, text, &[("text", json!(all(&more.replace('{', "{{").replace('}', "}}"))))]),
        None => set(g, id, &[(ARGS, json!(all(&more)))]),
    }
}

/// What a loader said of its model, its options taken off it. (`llm`: a language model's, which was a text encoder's then.)
fn loads(n: &mut Node, llm: bool) -> Vec<String> {
    let mut line = Vec::new();
    for (key, name) in HAD {
        let Some(v) = n.params.remove(key) else { continue };
        let v = form::num_text(&v).trim().to_owned();
        match key {
            "rounding" if v == "true" => line.push(FREE.to_owned()),
            "rounding" => {}
            _ if matches!(v.as_str(), "" | "默认") => {}
            // (one file, on the image engine: a folder's was not asked for there)
            _ if llm => line.extend(n.text("model").ends_with(".safetensors").then(|| format!("--dense file/{v} --vision file/{v}"))),
            "activation_blocks" => line.push(format!("{name} {}", v.split([',', '，']).map(str::trim).filter(|t| !t.is_empty()).collect::<Vec<_>>().join(","))),
            _ => line.push(format!("{name} {}", word(&v))),
        }
    }
    line
}

pub(super) fn renew(g: &mut Graph) {
    let has = |n: &Node| gone(n.op).iter().any(|k| n.params.contains_key(*k));
    for (op, llm) in LOADERS.into_iter().map(|l| (l.0, false)).chain([(Op::LoadLlm, true)]) {
        for id in of(g, op) {
            let Some(line) = g.node_mut(id).filter(|n| has(n)).map(|n| loads(n, llm)) else { continue };
            add(g, id, line);
        }
    }
    if takes_llm(Op::TextGen) {
        texts(g);
    }
    // The frontend can have a service before its model plugin is installed.
    // Keep old inline settings intact until there is a loader to wire them to.
    if crate::graph::library::active().op_of("load-llm").is_none() {
        return;
    }
    for id in of(g, Op::LlmServe) {
        let one_file = |n: &Node| n.text("model").ends_with(".safetensors");
        let Some(n) = g.node_mut(id).filter(|n| takes_llm(n.op) && has(n)) else { continue };
        let one = one_file(n);
        let mut line = taken(n.op, one, &mut n.params);
        let [precision, own] = DIALOG.map(|k| n.params.remove(k).unwrap_or_default());
        line.extend(dialog(&precision, &own, one));
        if n.params.remove("rounding") == Some(json!(true)) && !line.iter().any(|l| l == FREE) {
            line.push(FREE.to_owned());
        }
        let model = ["model", "loras"].map(|k| (k, n.params.remove(k).unwrap_or_default()));
        if source(g, id, LLM).is_some() {
            continue;
        }
        let loader = beside(g, id, Op::LoadLlm, (-360.0, 180.0));
        set(g, loader, &model.into_iter().filter(|(_, v)| !v.is_null()).collect::<Vec<_>>());
        add(g, loader, line);
        wire(g, (loader, 0), id, LLM);
    }
}

/// The text generations: what they asked for is their line, what their model was started with that of its loader. Of several that share a loader and said different things each has one of its own,
/// which only names the same file once more.
fn texts(g: &mut Graph) {
    let mut by: Vec<(u64, Vec<(u64, Vec<String>)>)> = Vec::new();
    for id in of(g, Op::TextGen) {
        let from = source(g, id, LLM).map(|(from, _)| from);
        let one_file = from.and_then(|from| g.node(from)).is_some_and(|n| n.text("model").ends_with(".safetensors"));
        let loader = from.filter(|from| g.node(*from).is_some_and(|n| n.op == Op::LoadLlm));
        let Some(n) = g.node_mut(id) else { continue };
        let line = taken(n.op, one_file, &mut n.params);
        let [precision, own] = DIALOG.map(|k| n.params.remove(k).unwrap_or_default());
        let its = dialog(&precision, &own, one_file);
        add(g, id, line);
        // (past a Switch it is several nodes' in ways only a run tells)
        let Some(loader) = loader else { continue };
        match by.iter_mut().find(|b| b.0 == loader) {
            Some(b) => b.1.push((id, its)),
            None => by.push((loader, vec![(id, its)])),
        }
    }
    for (loader, nodes) in by {
        let mut ways: Vec<(Vec<String>, Vec<u64>)> = Vec::new();
        for (id, its) in nodes {
            match ways.iter_mut().find(|w| w.0 == its) {
                Some(w) => w.1.push(id),
                None => ways.push((its, vec![id])),
            }
        }
        for (k, (its, ids)) in ways.into_iter().enumerate().rev() {
            if k == 0 {
                add(g, loader, its);
                continue;
            }
            let Some(own) = models::again(g, loader, 150.0 * k as f32) else { continue };
            add(g, own, its);
            for id in ids {
                wire(g, (own, 0), id, LLM);
            }
        }
    }
}

#[cfg(test)]
#[path = "line_tests.rs"]
mod tests;
