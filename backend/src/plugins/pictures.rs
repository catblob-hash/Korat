//! Official picture workflows. A module gets one call for the picture part of a graph,
//! with no engine, model directory, network or scratch storage. Files, previews, the
//! native implementations of its operations and all GPU work remain on this side.

use super::{Plugin, found};
use korat_pictures::library::{Node, Refused, PART, link};
use korat_pictures::lower::{Answer, Asked, Parts, Workflow};
use korat_plugin_host as host;
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashSet};
use std::sync::LazyLock;
use std::time::{Duration, Instant};

include!("../../../plugins/manager/src/pictures.rs");

pub fn installed() -> Option<&'static Plugin> {
    found().plugins.iter().find(|p| p.name == NAME)
}

fn call(p: &Plugin, workflow: &Workflow) -> Result<Answer, String> {
    let options = [("workflow".to_owned(), Value::String(serde_json::to_string(workflow).map_err(|e| e.to_string())?))].into_iter().collect();
    let task = host::Task { node: "lower".into(), calls: vec![host::Call { options, inputs: Default::default() }], ..Default::default() };
    let plugin = host::Plugin::load(&p.bytes, &p.id)?;
    let start = Instant::now();
    let mut result = plugin.run(&task, &|| start.elapsed() > Duration::from_secs(10))?.pop().unwrap_or_default();
    let Some(host::Value::Text(answer)) = result.remove("answer").and_then(|mut a| a.pop()) else { return Err("pictures.lower: missing answer".into()) };
    serde_json::from_str(&answer).map_err(|e| format!("pictures.lower: {e}"))
}

/// Of nodes outside the plugin, a reference to a video is distinguished from other wires.
pub fn context(ty: &str, inputs: &serde_json::Map<String, Value>) -> Node {
    if has(ty) {
        return Node { ty: ty.into(), inputs: inputs.clone() };
    }
    let mut node = Node::default();
    if ty == "media" {
        node.ty = ty.into();
        node.inputs.extend(inputs.get("kind").map(|k| ("kind".to_owned(), k.clone())));
    }
    node
}

pub fn lower(p: &Plugin, context: BTreeMap<String, Node>, nodes: BTreeMap<String, Asked>) -> Result<BTreeMap<String, Parts>, Refused> {
    let workflow = Workflow { context, nodes };
    let no = |why| Refused { node: workflow.nodes.keys().next().cloned().unwrap_or_default(), why };
    let answer = call(p, &workflow).map_err(no)?;
    if !answer.keys().eq(workflow.nodes.keys()) {
        return Err(no("pictures.lower: wrong set of nodes".into()));
    }
    answer.into_iter().map(|(id, result)| {
        let no = |why| Refused { node: id.clone(), why };
        let parts = result.map_err(no)?;
        check(&workflow, &id, &parts).map_err(|why| no(format!("pictures.lower: {why}")))?;
        Ok((id, parts))
    }).collect()
}

/// A node may break into several picture operations. Its private names, links to earlier
/// parts and all public output slots must stay within that node. Outside it, only wires
/// already connected to its inputs or to the condition or latent it extends are visible.
fn check(workflow: &Workflow, id: &str, parts: &Parts) -> Result<(), &'static str> {
    let key = workflow.context[id].ty.as_str();
    let inputs = &workflow.nodes[id].inputs;
    let mut links = HashSet::new();
    let mut sources = vec![inputs];
    while let Some(of) = sources.pop() {
        for (name, value) in of {
            if let Some((from, slot)) = link(value) {
                if links.insert((from, slot)) && matches!(name.as_str(), "positive" | "latent") {
                    if let Some(n) = workflow.context.get(from) {
                        sources.push(&n.inputs);
                    }
                }
            }
        }
    }
    let mut made = HashSet::new();
    for (name, n) in &parts.made {
        if name != id && !name.split_once(PART).is_some_and(|(owner, part)| owner == id && !part.is_empty() && !part.contains(PART)) {
            return Err("a part of another node");
        }
        if !korat_pictures::graph::NODES.iter().any(|s| s.0 == n.ty) && !matches!(n.ty.as_str(), "load-te" | "video-rate") {
            return Err("not a picture operation");
        }
        if matches!(n.ty.as_str(), "load-model" | "load-te" | "load-vae") {
            if name == id {
                if n.ty != key || n.inputs != *inputs { return Err("changed loader"); }
            } else if n.ty == "load-model" || !n.inputs.is_empty() {
                return Err("added a file");
            }
        }
        for (from, slot) in n.inputs.values().filter_map(link) {
            if !(links.contains(&(from, slot)) || made.contains(from) && slot <= 2) {
                return Err("unknown wire");
            }
        }
        if !made.insert(name.as_str()) { return Err("duplicate part"); }
    }
    let outputs = nodes().iter().find(|n| n["key"] == key).and_then(|n| n["out"].as_array()).ok_or("unknown node")?;
    if !made.contains(id) || parts.outs.len() != outputs.len() || parts.outs.iter().any(|(name, k)| !made.contains(name.as_str()) || *k > 2) {
        return Err("wrong output");
    }
    for (on, set) in &parts.asks {
        if key != "region-prompt" || on != "te" || set.len() != 1 || !set.get("precision").is_some_and(Value::is_object) {
            return Err("unknown loader setting");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn workflows_keep_their_keys_and_the_bare_library_has_no_steps() {
        let manifest: Value = serde_json::from_str(include_str!("../../../plugins/official/picture-and-video/plugin.json")).unwrap();
        let load = |s: &Value, engine| super::super::of(vec![("pictures.wasm".into(), Ok(super::super::tests::wasm(s)))], engine);
        let stock = load(&manifest, true);
        assert!(stock.wrong.is_empty(), "{:?}", stock.wrong);
        let defs = &stock.plugins[0].nodes;
        assert_eq!(defs, &definitions().collect::<Vec<_>>());
        assert_eq!(defs.len(), 26);
        assert!(defs.iter().any(|n| n["key"] == "keep-unedited" && n["run"] == json!({"backend":"snapback"})));
        let bare = load(&manifest, false);
        assert!(bare.wrong.is_empty() && bare.plugins[0].nodes.is_empty() && bare.plugins[0].left.len() == defs.len());
        let mut wrong = manifest;
        wrong["nodes"][0]["run"] = json!({"pictures":"speak"});
        assert!(!load(&wrong, true).wrong.is_empty());
    }

    #[test]
    fn only_picture_operations_follow_the_original_wires() {
        let node = |ty: &str, inputs: Value| Node { ty: ty.into(), inputs: inputs.as_object().unwrap().clone() };
        let all = BTreeMap::<String, _>::from([
            ("f".into(), node("media", json!({"kind":"video", "data":"private"}))),
            ("other".into(), node("text", json!({"value":"private"}))),
            ("v".into(), node("vae-decode-video", json!({"latent":["l",0], "fps":30}))),
        ]);
        let workflow = Workflow {
            context: all.iter().map(|(k, n)| (k.clone(), context(&n.ty, &n.inputs))).collect(),
            nodes: BTreeMap::from([("v".into(), Asked { family: "ltx25".into(), kind: String::new(), inputs: all["v"].inputs.clone() })]),
        };
        assert!(!serde_json::to_string(&workflow).unwrap().contains("private"));
        assert_eq!(workflow.context["f"].inputs["kind"], "video");
        let mut parts = Parts {
            made: vec![("v/film".into(), node("vae-decode", json!({"latent":["l",0]}))), ("v".into(), node("video-rate", json!({"video":["v/film",1],"fps":30})))],
            outs: vec![("v".into(),0),("v/film".into(),2)],
            asks: vec![],
        };
        check(&workflow, "v", &parts).unwrap();
        parts.made[0].1.inputs.insert("audio".into(), json!(["other",0]));
        assert_eq!(check(&workflow, "v", &parts), Err("unknown wire"));
        parts.made[0].1 = node("load-model", json!({"dit":"other.safetensors"}));
        assert_eq!(check(&workflow, "v", &parts), Err("added a file"));
        parts.made[0].1 = node("text-gen", json!({}));
        assert_eq!(check(&workflow, "v", &parts), Err("not a picture operation"));
        parts.made[0].0 = "other".into();
        assert_eq!(check(&workflow, "v", &parts), Err("a part of another node"));
    }
}
