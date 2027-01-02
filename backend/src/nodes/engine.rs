//! The library's engine nodes as the runner has them (graph.rs): a node of the library can be another one there for each family of models,
//! or several, and says its choices in the interface's words. A request comes in the library's nodes ([`expand`]) and goes back in them
//! ([`Names`]): a front end knows nothing of this.

use crate::graph::{line_of, Node, Prompt};
use korat_pictures::library::{self, link, precision_of, scales, thresholds, One, PART};
pub use korat_pictures::library::Refused;
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, HashMap, HashSet};
pub(crate) use korat_pictures::lower::families;

#[path = "../../../plugins/official/speech/src/voice_names.rs"]
pub mod words;

use words::{tongue, word, LANGUAGES, TRAITS};

/// The runner's names for what a request asked for, and back.
#[derive(Debug, Clone, Default)]
pub struct Names {
    /// (the runner's node, slot) -> (the request's node, output)
    outputs: HashMap<(String, usize), (String, usize)>,
}

impl Names {
    /// An event of the runner's in the request's names.
    pub fn told(&self, ev: &mut Value) {
        let Some(node) = ev["node"].as_str().map(str::to_owned) else { return };
        if let Some(slot) = ev["output"].as_u64() {
            if let Some((n, k)) = self.outputs.get(&(node.clone(), slot as usize)) {
                (ev["node"], ev["output"]) = (json!(n), json!(k));
                return;
            }
        }
        if let Some((own, _)) = node.split_once(PART) {
            ev["node"] = json!(own);
        }
    }
}

/// The input whose loader is asked for what a node sets of its model (its acceleration, what a request written by hand says of its precision).
fn runs(key: &str) -> Option<&'static str> {
    Some(match key {
        k if library::encodes(k) => "te",
        "sample" | "upscale" | "move-figure" | "segmentation" | "text-to-speech" | "make-song" => "model",
        "vae-decode" | "vae-decode-video" => "vae",
        _ => return None,
    })
}

/// The parts of its model a loader's line of options (startup.rs) is for. (A language model's has options of its own: llm_params.rs.)
fn loads(key: &str) -> Option<&'static [&'static str]> {
    Some(match key {
        "load-model" => &["dit"],
        "load-te" => &["te", "vision"],
        "load-vae" => &["vae"],
        "load-vision" => &["vision"],
        "load-speech" => &["speech"],
        "load-music-model" => &["planner", "dit"],
        _ => return None,
    })
}

/// The model files a loader names: (the list each is of, its name).
fn files_of(key: &str, of: &Map<String, Value>) -> Vec<(&'static str, String)> {
    let is: &[(&str, &'static str)] = match key {
        "load-model" => &[("dit", "diffusion_models")],
        "load-te" => &[("te", "text_encoders")],
        "load-vae" => &[("vae", "vae")],
        "load-llm" => &[("model", "llm")],
        "load-vision" => &[("model", "vision_models")],
        "load-speech" => &[("model", "speech_models")],
        "load-music-model" => &[("model", "music_models"), ("vae", "music_models")],
        _ => &[],
    };
    is.iter().filter_map(|(k, kind)| Some((*kind, of.get(*k)?.as_str().filter(|n| !n.is_empty())?.to_owned()))).collect()
}

/// Why a loader's line cannot be read: what is loaded is known before anything runs.
const LATE: &str = "启动参数接的文本要在运行前就知道：接一个文本节点，不要接运行时才写出来的文本";

/// The effort a language model is asked to think with, in the engine's words (as it was typed, where it is none of the nodes').
pub fn effort(v: &str) -> String {
    super::facts::EFFORTS.iter().find(|e| e.1 == v.trim()).map_or(v.trim(), |e| e.0).to_owned()
}

/// What says whose voice it is, as the runner reads it: its traits, a name or a description are the one `voice`, how it speaks `instructions`, a language
/// goes by its code.
fn voice(n: &mut One<'_>) {
    let mut voice: Vec<String> = TRAITS.iter().map(|(k, list)| word(list, &n.take(k))).collect();
    if n.take("whisper") == "true" {
        voice.push("whisper".into());
    }
    voice.extend([n.take("named"), n.take("described")]);
    voice.retain(|w| !w.trim().is_empty() && w != "自动");
    n.put("voice", json!(voice.join(", ")));
    n.rename("manner", "instructions");
    let language = n.take("language");
    n.put("language", json!(tongue(&language)));
}

fn one(n: &mut One<'_>, nodes: &BTreeMap<String, Node>) -> Result<(), Refused> {
    #[cfg(test)]
    if library::one(n)? {
        return Ok(());
    }
    match n.key {
        "load-llm" | "load-vision" | "load-speech" | "compress-image" => {
            let ty = n.key.to_owned();
            n.whole(&ty, &[0]);
        }
        "text-gen" => {
            // (a line that cannot be read is said before anything is loaded, also one that came over a wire)
            if let Err(why) = crate::llm_params::answer(&line_of(&n.of, nodes).unwrap_or_default()) {
                return n.refuse(why);
            }
            n.rename("llm", "te");
            if n.of.remove("together") == Some(json!(true)) {
                // (every picture of every wire in one question)
                let all: Vec<Value> = ["image_1", "image_2", "image_3", "image_4"].iter().filter_map(|k| n.of.remove(*k)).collect();
                match &all[..] {
                    [] => {}
                    [one] => n.put("images", one.clone()),
                    _ => {
                        let of = all.into_iter().enumerate().map(|(i, v)| (format!("image_{}", i + 1), v)).collect();
                        let id = n.is("pictures", "join-images", of, &[]);
                        n.put("images", json!([id, 0]));
                    }
                }
            }
            n.whole("text-gen", &[0, 1]);
        }
        "segmentation" => {
            let film = n.film("image");
            let merge = n.of.remove("merge") != Some(json!(false));
            if film {
                // (examples are a picture's; a video's masks are joined where they are made: each would be a video)
                n.rename("image", "video");
                n.of.remove("like");
                n.put("merge", json!(merge));
                n.whole("vision-segment", &[1, 2, 3]);
            } else {
                // (one mask of each object, whichever is asked for: to join them the model does not run again)
                n.put("merge", json!(false));
                if merge {
                    let of = std::mem::take(&mut n.of);
                    let found = n.is("found", "vision-segment", of, &[]);
                    let of = json!({"masks": [found, 0], "told": [found, 2]});
                    n.is("", "join-masks", of.as_object().cloned().unwrap_or_default(), &[0]);
                    n.outs.extend([(found.clone(), 2), (found, 3)]);
                } else {
                    n.whole("vision-segment", &[0, 2, 3]);
                }
            }
        }
        "text-to-speech" => {
            voice(n);
            // (a text is cut where the model wants, never, or into pieces of so many seconds)
            match n.take("split").as_str() {
                "不分段" => n.put("piece", json!(0)),
                "前瞻" => {
                    n.of.remove("piece");
                    n.put("look_ahead", json!(true));
                }
                "按时长" => {}
                _ => drop(n.of.remove("piece")),
            }
            n.zeros(&["steps", "duration", "min_seconds", "max_seconds", "sample_rate", "temperature", "top_k", "top_p", "min_p", "repetition_penalty", "sub_temperature", "sub_top_k", "sub_top_p"]);
            n.call("sampling", &[("自动", "")]);
            n.whole("speak", &[0, 1]);
        }
        "create-voice" => {
            voice(n);
            n.whole("voice", &[0]);
        }
        "load-voice" => {
            n.rename("voice", "kept");
            n.whole("voice", &[0]);
        }
        "save-voice" => n.whole("keep-voice", &[0]),
        "change-voice" => {
            n.zeros(&["steps"]);
            n.whole("change-voice", &[0]);
        }
        "load-music-model" => {
            // (its loader knows them by "name")
            let said = |l: &Value| json!({"name": l[0].as_str().or(l["file"].as_str()), "strength": l[1].as_f64().or(l["strength"].as_f64()).unwrap_or(1.0)});
            if let Some(Value::Array(l)) = n.of.remove("loras") {
                n.of.insert("loras".into(), l.iter().map(said).collect());
            }
            n.whole("load-music", &[0]);
        }
        "make-song" => {
            for (k, list) in [("task", super::facts::TASKS), ("mode", super::facts::MODES)] {
                let said = n.take(k);
                n.put(k, json!(list.iter().find(|x| x.1 == said).map_or("", |x| x.0).trim_start_matches("text")));
            }
            let (key, language) = (n.take("key").replace(" 大调", " major").replace(" 小调", " minor"), n.take("language"));
            n.put("key", json!(key.trim_start_matches("自动")));
            n.put("language", json!(word(LANGUAGES, &language)));
            for k in ["meter", "solver"] {
                n.call(k, &[("自动", "")]);
            }
            n.zeros(&["seconds", "start", "bpm", "steps", "guidance", "lyrics_guidance", "hum_at", "temperature", "top_p", "top_k", "repetition"]);
            n.whole("make-sound", &[0, 1, 2]);
        }
        "write-score" => {
            let chords = n.of.remove("chords") != Some(json!(false));
            n.put("mode", json!(if chords { "full" } else { "melody" }));
            n.zeros(&["temperature", "top_p", "top_k", "repetition"]);
            for k in ["temperature", "top_p", "top_k", "repetition"] {
                n.rename(k, &format!("score_{k}"));
            }
            n.whole("write-score", &[0]);
        }
        "hear-score" => n.whole("hear-score", &[0]),
        "edit-score" => {
            n.call("melody", &[("全部", "both"), ("人声", "vocal"), ("乐器", "instrument"), ("人声改为乐器", "played")]);
            // (from the first bar to the last: all of it)
            if n.of.get("from").and_then(Value::as_f64) == Some(1.0) && n.of.get("bars").is_none_or(|b| b.as_f64() == Some(0.0)) {
                n.of.remove("from");
            }
            n.zeros(&["bars", "transpose", "bpm"]);
            n.whole("edit-score", &[0]);
        }
        "speak-again" | "mend-speech" => {
            n.rename("manner", "instructions");
            n.zeros(&["temperature", "top_p", "top_k"]);
            // (its end is a moment of the recording for the runner)
            let (from, long) = (n.of.get("from").and_then(Value::as_f64).unwrap_or(0.0), n.of.remove("seconds").and_then(|s| s.as_f64()).unwrap_or(0.0));
            if long > 0.0 {
                n.put("to", json!(from + long));
            }
            n.whole("speak", &[0]);
        }
        k => return n.refuse(format!("服务端没有「{k}」这个节点")),
    }
    Ok(())
}

/// The nodes of a front end's that are the runner's as they are: what it made itself.
const GIVEN: [&str; 3] = ["image", "text", "media"];

/// A request in the library's nodes as the runner takes it.
pub fn expand(mut p: Prompt) -> Result<(Prompt, Names), Refused> {
    use crate::plugins::pictures;
    // (a plugin's node that runs a step of this backend's is that step)
    for (id, n) in &mut p.nodes {
        if let Some(step) = crate::plugins::step_of(&n.ty) {
            n.ty = step.to_owned();
        } else if let Some((_, owner)) = crate::plugins::MOVED.iter().find(|m| m.0 == n.ty) {
            if !cfg!(test) {
                return Err(Refused { node: id.clone(), why: format!("Install or enable the {owner} plugin to run this node") });
            }
        }
    }
    let mut nodes: BTreeMap<String, Node> = BTreeMap::new();
    let mut outs: HashMap<String, Vec<(String, usize)>> = HashMap::new();
    let mut asks: Vec<(String, &'static str, Map<String, Value>)> = Vec::new();
    let mut compress = Vec::new();
    let all: BTreeMap<String, library::Node> = p.nodes.iter().map(|(id, n)| (id.clone(), pictures::context(&n.ty, &n.inputs))).collect();
    let plugin = pictures::installed();
    let mut pending = BTreeMap::new();
    for (id, n) in &p.nodes {
        if id.contains(PART) {
            return Err(Refused { node: id.clone(), why: format!("a node's id has no {PART}") });
        }
        if GIVEN.contains(&n.ty.as_str()) {
            let mut n = n.clone();
            n.inputs.remove("kind");
            nodes.insert(id.clone(), n);
            continue;
        }
        // (a plugin's: one node, with the outputs its definition has)
        if let Some(h) = crate::plugins::is_here(&n.ty) {
            nodes.insert(id.clone(), n.clone());
            outs.insert(id.clone(), (0..h.outs.len()).map(|k| (id.clone(), k)).collect());
            continue;
        }
        if !crate::kernels::enabled() {
            return Err(Refused { node: id.clone(), why: format!("{} is unavailable without an engine", n.ty) });
        }
        let mut of = n.inputs.clone();
        let no = |why| Refused { node: id.clone(), why };
        if let Some(stages) = loads(&n.ty) {
            let line = line_of(&of, &p.nodes).ok_or_else(|| no(LATE.into()))?;
            of.remove("args");
            let mut said = crate::startup::loads(&line, stages).map_err(no)?;
            if let Some(replace) = crate::startup::compress(&mut said) {
                compress.extend(files_of(&n.ty, &of).into_iter().map(|(kind, name)| (kind, name, replace)));
            }
            if said.contains_key("vae.a") && families().get(&n.family).is_some_and(|f| f["vae_precision"] != true) {
                return Err(no("--act 用不上：这个系列的 VAE 只有一种激活值格式".into()));
            }
            if !said.is_empty() {
                let mut p = precision_of(&mut of);
                p.extend(said);
                of.insert("precision".into(), Value::Object(p));
            }
        }
        if n.ty == "load-llm" {
            let line = line_of(&of, &p.nodes).ok_or_else(|| no(LATE.into()))?;
            let said = crate::llm_params::read(&line).map_err(no)?;
            if let Some(replace) = said.compress {
                compress.extend(files_of(&n.ty, &of).into_iter().map(|(kind, name)| (kind, name, replace)));
            }
            of.insert("args".into(), json!(line));
        }
        // (what a node sets of its model is asked of the model's loader)
        let mut to_loader = Map::new();
        if let Some(on) = runs(&n.ty).filter(|on| of.get(*on).and_then(link).is_some()) {
            let p = precision_of(&mut of);
            scales(&mut of).map_err(no)?;
            if !p.is_empty() {
                to_loader.insert("precision".into(), Value::Object(p));
            }
            let cache = thresholds(&mut of).map_err(no)?;
            if let Some(a) = of.remove("accel").or(cache) {
                to_loader.insert("accel".into(), a);
            }
            if !to_loader.is_empty() {
                asks.push((id.clone(), on, to_loader));
            }
        }
        if pictures::has(&n.ty) {
            if plugin.is_some() {
                pending.insert(id.clone(), korat_pictures::lower::Asked { family: n.family.clone(), kind: n.kind.clone(), inputs: of });
                continue;
            }
            #[cfg(not(test))]
            return Err(no(pictures::MISSING.into()));
        }
        let mut one = One { id, key: &n.ty, family: n.family.as_str(), kind: n.kind.as_str(), families: families(), of, all: &all, made: Vec::new(), asks: Vec::new(), outs: Vec::new() };
        self::one(&mut one, &p.nodes)?;
        outs.insert(id.clone(), one.outs);
        asks.extend(one.asks.into_iter().map(|(on, set)| (id.clone(), on, set)));
        nodes.extend(one.made.into_iter().map(|(id, n)| (id, Node { ty: n.ty, inputs: n.inputs, ..Node::default() })));
    }
    if let Some(plugin) = plugin.filter(|_| !pending.is_empty()) {
        for (id, parts) in pictures::lower(plugin, all, pending)? {
            outs.insert(id.clone(), parts.outs);
            // Only the text encoder's precision can be inherited here (region prompts).
            asks.extend(parts.asks.into_iter().map(|(_, set)| (id.clone(), "te", set)));
            nodes.extend(parts.made.into_iter().map(|(id, n)| (id, Node { ty: n.ty, inputs: n.inputs, ..Node::default() })));
        }
    }
    // the wires to where those outputs are now
    let was: HashSet<String> = p.nodes.keys().cloned().collect();
    for n in nodes.values_mut() {
        for v in n.inputs.values_mut() {
            let Some((from, k)) = link(v).filter(|(from, _)| was.contains(*from)).map(|(f, k)| (f.to_owned(), k)) else { continue };
            if let Some((id, slot)) = outs.get(&from).and_then(|o| o.get(k)) {
                *v = json!([id, slot]);
            }
        }
    }
    // each setting asked for is a loader of its own (a loader only names its file: nothing is loaded twice for it)
    for (id, on, set) in asks {
        let parts: Vec<String> = nodes.keys().filter(|k| k.split(PART).next() == Some(id.as_str())).cloned().collect();
        for part in parts {
            // (a wire between two of its own parts leads to no loader)
            let Some((from, slot)) = nodes[&part].inputs.get(on).and_then(link).filter(|(f, _)| f.split(PART).next() != Some(id.as_str())).map(|(f, s)| (f.to_owned(), s)) else { continue };
            let Some(mut loader) = nodes.get(&from).cloned() else { continue };
            let mut set = set.clone();
            // (what the node says of the precision goes over what stands on the loader)
            if let (Some(Value::Object(own)), Some(Value::Object(p))) = (loader.inputs.get("precision"), set.get_mut("precision")) {
                let said = std::mem::replace(p, own.clone());
                p.extend(said);
            }
            loader.inputs.extend(set);
            let own = format!("{from}{PART}{id}");
            nodes.insert(own.clone(), loader);
            nodes.get_mut(&part).expect("it is there").inputs.insert(on.into(), json!([own, slot]));
        }
    }
    let mut names = Names::default();
    let mut outputs = Vec::new();
    for (id, k) in p.outputs {
        let Some(at) = outs.get(&id).and_then(|o| o.get(k)).cloned() else { return Err(Refused { node: id, why: format!("no output {k}") }) };
        names.outputs.insert(at.clone(), (id, k));
        outputs.push(at);
    }
    Ok((Prompt { nodes, outputs, preview: p.preview, compress, ..Prompt::default() }, names))
}

#[cfg(test)]
mod tests;
