//! The node library a front end shows (docs/node-protocol.md): the definitions in `backend/nodes`, put together once. `basic` is in every
//! backend. Instances with an engine also advertise the model nodes. Plugin steps use the same graph runner on both.

use serde_json::{json, Map, Value};
use std::sync::RwLock;

pub mod engine;
pub mod facts;

/// The version of the contract with the front end.
pub const PROTOCOL: u64 = 1;

macro_rules! files {
    ($folder:literal: $($name:literal),*) => { &[$(($name, include_str!(concat!("../nodes/", $folder, "/", $name, ".json")))),*] };
}
const BASIC: &[(&str, &str)] = files!("basic": "library", "api", "audio", "file", "image", "io", "list", "logic", "mask", "mesh", "number", "service", "text", "video");
const ENGINE: &[(&str, &str)] = files!("engine": "library", "model", "models", "sampling", "sound", "vision");
/// Korat's own workflows, one for each thing people come for, with the models it recommends: what these name is what Korat holds (docs/node-protocol.md). library.json has them in their order.
const WORKFLOWS: &[(&str, &str)] = files!("workflows": "image", "edit", "inpaint", "upscale", "video", "video-from-image", "figure", "describe");
/// Its texts in other languages.
const WORDS: &[(&str, &str)] = files!("words": "en");

include!(concat!(env!("OUT_DIR"), "/api_models.rs"));

fn put(all: &mut Value, files: &[(&str, &str)]) {
    for (name, text) in files {
        let v: Value = serde_json::from_str(text).unwrap_or_else(|e| panic!("nodes/{name}.json: {e}"));
        match (*name, v) {
            ("library", Value::Object(o)) => o.into_iter().for_each(|(k, v)| all[k] = v),
            // (where the models' files are published)
            ("models", v) => all["models"] = v,
            (_, Value::Array(l)) => all["nodes"].as_array_mut().expect("a list").extend(l),
            _ => panic!("nodes/{name}.json: a list of nodes"),
        }
    }
}

/// The models behind APIs and who runs them, a file each.
fn api() -> Value {
    let list = |files: &[(&str, &str)]| files.iter().map(|(name, text)| serde_json::from_str::<Value>(text).unwrap_or_else(|e| panic!("nodes/api/{name}.json: {e}"))).collect::<Value>();
    json!({"models": list(API_MODELS), "providers": list(API_PROVIDERS), "words": serde_json::from_str::<Value>(include_str!("../nodes/api/words.json")).expect("nodes/api/words.json")})
}

/// A library as it is served, and its id.
pub struct Library {
    pub id: String,
    pub text: String,
}

fn made(with_api: bool) -> Library {
    let mut all = json!({"protocol": PROTOCOL, "nodes": []});
    put(&mut all, BASIC);
    if crate::kernels::enabled() {
        put(&mut all, ENGINE);
        all["families"] = engine::families().clone();
        #[cfg(test)]
        if crate::plugins::pictures::installed().is_none() {
            all["nodes"].as_array_mut().unwrap().extend(crate::plugins::pictures::definitions());
        }
    }
    let words: Map<String, Value> = WORDS.iter().map(|(l, t)| ((*l).to_owned(), serde_json::from_str(t).unwrap_or_else(|e| panic!("nodes/words/{l}.json: {e}")))).collect();
    all["words"] = Value::Object(words);
    if with_api {
        all["api"] = api();
    } else {
        // (the node whose request the user writes is one of them)
        let nodes = all["nodes"].as_array_mut().expect("a list");
        nodes.retain(|n| n["run"]["api"].is_null());
    }
    let whole = |name: &Value| -> Value {
        let text = WORKFLOWS.iter().find(|w| name == w.0).unwrap_or_else(|| panic!("no nodes/workflows/{name}.json")).1;
        serde_json::from_str(text).unwrap_or_else(|e| panic!("nodes/workflows/{name}.json: {e}"))
    };
    all["workflows"] = all["workflows"].as_array().into_iter().flatten().map(whole).collect();
    #[cfg(test)]
    {
        let (nodes, words) = crate::plugins::fixture_nodes();
        all["nodes"].as_array_mut().expect("a list").extend(nodes);
        for (k, v) in words {
            all["words"]["en"].as_object_mut().expect("words").entry(k).or_insert(v);
        }
    }
    crate::plugins::put(&mut all, crate::plugins::found());
    let id = format!("{:016x}", fnv(all.to_string().as_bytes()));
    all["id"] = json!(id);
    Library { id, text: all.to_string() }
}

fn fnv(b: &[u8]) -> u64 {
    b.iter().fold(0xcbf2_9ce4_8422_2325, |h, x| (h ^ u64::from(*x)).wrapping_mul(0x0000_0100_0000_01B3))
}

static ALL: RwLock<[Option<&'static Library>; 2]> = RwLock::new([None; 2]);

/// The library (`api`: with the nodes that ask a provider for something, which `--disable-api-nodes` leaves out).
pub fn library(api: bool) -> &'static Library {
    let now = ALL.read().unwrap_or_else(|p| p.into_inner())[usize::from(api)];
    now.unwrap_or_else(|| ALL.write().unwrap_or_else(|p| p.into_inner())[usize::from(api)].get_or_insert_with(|| Box::leak(Box::new(made(api)))))
}

/// The plugins are others now: it is put together again when it is next asked for.
pub fn forget() {
    *ALL.write().unwrap_or_else(|p| p.into_inner()) = [None; 2];
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{BTreeMap, HashSet};

    fn all() -> Value {
        serde_json::from_str(&library(true).text).unwrap()
    }

    fn list(v: &Value) -> impl Iterator<Item = &Value> {
        v.as_array().into_iter().flatten()
    }

    fn str_of<'a>(v: &'a Value, k: &str) -> &'a str {
        v[k].as_str().unwrap_or("")
    }

    /// Every definition says what a front end needs: a key of its own, a category that is there, slots and options told apart; what it names
    /// is there; an ability is one the app has, with inputs and options it has.
    #[test]
    fn the_library_holds_together() {
        let lib = all();
        let abilities: BTreeMap<String, Value> = serde_json::from_str(include_str!("../../app/abilities.json")).unwrap();
        let categories: Vec<&str> = list(&lib["categories"]).filter_map(Value::as_str).collect();
        let carried = ["image", "mask", "text", "video", "audio", "number", "bool", "any", "gateway", "mesh", "rig", "splat", "motion", "midi", "file"];
        let mut seen = HashSet::new();
        for n in list(&lib["nodes"]) {
            let key = str_of(n, "key");
            assert!(!key.is_empty() && seen.insert(key.to_owned()), "{key:?} twice, or none");
            assert!(categories.contains(&str_of(n, "category")), "{key}: category {}", n["category"]);
            assert!(!str_of(n, "title").is_empty() && !str_of(n, "about").is_empty(), "{key}: no words");
            let options: Vec<&str> = list(&n["options"]).map(|o| str_of(o, "key")).collect();
            for side in ["in", "out"] {
                let keys: Vec<&str> = list(&n[side]).map(|s| str_of(s, "key")).collect();
                assert_eq!(keys.iter().collect::<HashSet<_>>().len(), keys.len(), "{key}: two slots of one name");
                for s in list(&n[side]) {
                    let ty = &s["type"];
                    for t in ty.as_array().map_or_else(|| vec![ty], |l| l.iter().collect()) {
                        let t = t.as_str().unwrap_or("");
                        assert!(carried.contains(&t) || lib["types"][t].is_object(), "{key}: type {t:?}");
                    }
                    assert!(s["option"].is_null() || options.contains(&str_of(s, "option")), "{key}: option {}", s["option"]);
                }
            }
            for o in list(&n["options"]) {
                assert!(o["kind"] != "choice" || o["of"].is_array() || o["from"].is_string(), "{key}: {} has no choices", o["key"]);
                if let (Some(of), Some(start)) = (o["of"].as_array(), o["start"].as_str()) {
                    assert!(of.iter().any(|c| c == start), "{key}: {start} is no choice of {}", o["key"]);
                }
            }
            for step in n["run"].as_array().map_or_else(|| vec![&n["run"]], |l| l.iter().collect()) {
                let Some(name) = step["app"].as_str() else { continue };
                let a = abilities.get(name).unwrap_or_else(|| panic!("{key}: the app has no {name}"));
                for (what, side) in [("in", "in"), ("with", "options")] {
                    for k in step[what].as_object().into_iter().flatten().map(|x| x.0) {
                        assert!(list(&a[side]).any(|x| x["key"] == **k), "{key}: {name} has no {k}");
                    }
                }
                // (a choice of the node's goes to the ability as it is written)
                for o in list(&n["options"]).filter(|o| o["of"].is_array()) {
                    let Some(theirs) = list(&a["options"]).find(|x| x["key"] == o["key"] && step["with"][str_of(x, "key")].is_null()) else { continue };
                    for c in list(&o["of"]) {
                        assert!(list(&theirs["of"]).any(|x| x == c), "{key}: {name} does not know {c} of {}", o["key"]);
                    }
                }
            }
        }
        for f in list(&lib["files"]) {
            assert!(seen.contains(str_of(f, "node")), "{f}");
        }
    }

    /// The catalogue of models: each said whole, once, in a list there is.
    #[test]
    fn the_models_are_known_by_their_hashes() {
        let lib = all();
        let mut seen = HashSet::new();
        for m in list(&lib["models"]) {
            let m = korat_plugin_host::source::Model::whole(m).unwrap();
            assert!(seen.insert(m.name.to_lowercase()), "{} twice", m.name);
            assert!(crate::models::FOLDERS.contains(&m.folder.as_str()), "{}: {}", m.name, m.folder);
            assert!(m.bytes > 1 << 20, "{}", m.name);
        }
        assert!(seen.len() > 100);
    }

    /// A text of a definition in every language there is a file of: the English one has all of them. (The media models' texts have their own.)
    #[test]
    fn every_text_in_english() {
        fn texts<'a>(v: &'a Value, all: &mut Vec<&'a str>) {
            match v {
                Value::Array(l) => l.iter().for_each(|x| texts(x, all)),
                Value::Object(m) => {
                    for (k, x) in m {
                        match (k.as_str(), x) {
                            // (a name may go by the model: `[[expression, text], …, text]`)
                            ("name" | "title" | "about" | "category" | "say", Value::String(s)) => all.push(s),
                            ("name", Value::Array(l)) => all.extend(l.iter().filter_map(|x| x.as_str().or_else(|| x[1].as_str()))),
                            ("of" | "categories", Value::Array(l)) => all.extend(l.iter().filter_map(Value::as_str)),
                            ("called", Value::Array(l)) => all.extend(l.iter().filter_map(Value::as_object).flat_map(|m| m.values().filter_map(Value::as_str))),
                            _ => texts(x, all),
                        }
                    }
                }
                _ => {}
            }
        }
        let mut lib = all();
        let words = lib["words"]["en"].take();
        lib["api"] = Value::Null;
        let mut said = Vec::new();
        texts(&lib, &mut said);
        assert!(said.len() > 1000, "{}", said.len());
        let has_han = |s: &str| s.chars().any(|c| ('\u{4e00}'..='\u{9fff}').contains(&c));
        let miss: std::collections::BTreeSet<&str> = said.into_iter().filter(|s| has_han(s) && words[*s].is_null()).collect();
        assert!(miss.is_empty(), "no English in nodes/words/en.json: {miss:#?}");
    }

    /// Korat's workflows are whole: every node, input, output and option there is, every wire between two of one type, every input that has to be wired wired; and every model in one is known to the
    /// catalogue by its hash, under a licence that has a name.
    #[test]
    fn the_workflows_hold_together() {
        let lib = all();
        let def = |op: &str| list(&lib["nodes"]).find(|n| n["key"] == op).unwrap_or_else(|| panic!("no node {op}"));
        let types = |s: &Value| s["type"].as_array().map_or_else(|| vec![s["type"].clone()], Clone::clone);
        let slot = |op: &str, side: &str, key: &str| list(&def(op)[side]).find(|s| s["key"] == key).unwrap_or_else(|| panic!("{op}: no {side} {key}")).clone();
        assert_eq!(list(&lib["workflows"]).count(), WORKFLOWS.len());
        for w in list(&lib["workflows"]) {
            let (title, f) = (str_of(w, "title"), &w["workflow"]);
            assert!(!str_of(w, "about").is_empty(), "{title}");
            let node = |id: &Value| list(&f["nodes"]).find(|n| n["id"] == *id).unwrap_or_else(|| panic!("{title}: no node {id}"));
            for n in list(&f["nodes"]) {
                let (op, wired) = (str_of(n, "op"), n["ins"].as_array().cloned().unwrap_or_default());
                for (k, v) in n["params"].as_object().into_iter().flatten() {
                    assert!(list(&def(op)["options"]).any(|o| o["key"] == *k), "{title}: {op} has no option {k}");
                    let named = v.as_str().map(|s| vec![s.to_owned()]).unwrap_or_else(|| list(v).filter_map(|l| l[0].as_str().map(str::to_owned)).collect());
                    let beside = list(&n["models"]).filter_map(|m| m["name"].as_str().map(str::to_owned));
                    for name in named.into_iter().chain(beside).filter(|s| s.ends_with(".safetensors") || s.ends_with(".gguf")) {
                        let m = list(&lib["models"]).find(|m| m["name"] == name).unwrap_or_else(|| panic!("{title}: the catalogue has no {name}"));
                        assert!(str_of(m, "sha256").len() == 64 && !["", "not stated"].contains(&str_of(m, "licence")), "{title}: {m}");
                    }
                }
                for s in list(&def(op)["in"]).filter(|s| s["optional"] != true) {
                    assert!(wired.contains(&s["key"]), "{title}: {op}: nothing comes into {}", s["key"]);
                }
                for (k, _) in wired.iter().enumerate() {
                    assert_eq!(list(&f["wires"]).filter(|x| x["to"] == n["id"] && x["port"] == k).count(), 1, "{title}: {op}: input {k}");
                }
            }
            for x in list(&f["wires"]) {
                let (a, b) = (node(&x["from"]), node(&x["to"]));
                let (o, i) = (a["outs"][x["out"].as_u64().unwrap() as usize].as_str().unwrap(), b["ins"][x["port"].as_u64().unwrap() as usize].as_str().unwrap());
                let from = slot(str_of(a, "op"), "out", o);
                // (one that gives what came in, of whatever kind that was)
                let gives = types(&from).into_iter().chain(list(&from["as"]).flat_map(|k| types(&slot(str_of(a, "op"), "in", k.as_str().unwrap())))).collect::<Vec<_>>();
                let takes = types(&slot(str_of(b, "op"), "in", i));
                assert!(takes.iter().any(|t| t == "any" || gives.contains(t)), "{title}: {o} into {i}: {gives:?}, {takes:?}");
            }
        }
    }

    /// Without the API nodes it is another library, of another id, with nothing of them.
    #[test]
    fn the_api_nodes_can_be_left_out() {
        let (with, without) = (library(true), library(false));
        assert_ne!(with.id, without.id);
        let v: Value = serde_json::from_str(&without.text).unwrap();
        assert!(v["api"].is_null() && list(&v["nodes"]).all(|n| n["run"]["api"].is_null()));
        assert!(list(&all()["api"]["models"]).count() > 10 && list(&all()["api"]["providers"]).count() > 10);
    }
}
