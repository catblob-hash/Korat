//! What the backend runs. Such a node does not run here: it hands on a piece of the backend's graph (its own node, with what is wired into
//! it), as ComfyUI's front end hands its prompt to its server. A node that makes something for this machine sends the piece that leads to
//! it, and gets back what it made. The backend keeps what each node made, by what went into it: a piece sent again runs only what
//! changed (a new seed: the sampler and the decoder).
//!
//! A node goes as it stands in the library, with the values it shows: what that is to the engine is the backend's to know. Pictures, masks
//! and texts made here go in as nodes of their own (`image`, `text`, `media`); every node's id is a hash of what it is, so the same
//! piece always has the same ids.

use std::collections::{BTreeMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;

use serde_json::{Map, Value, json};

use super::{Data, LAYOUT_META, Op, Opens, Params, Px, Ty, W, def};
use crate::form::LayoutBox;
use crate::imgops;

/// A node of the backend's graph, or what a node here hands in.
#[derive(Debug)]
pub enum RNode {
    /// {"type", "inputs"}
    Node(Value),
    /// pictures (masks: one byte a pixel)
    Pictures(Vec<Px>, bool),
    Texts(Vec<String>),
    /// a file on this machine, and what it is
    Media(PathBuf, Ty),
}

/// An output of a node of the backend's graph, with the nodes it is made from.
#[derive(Debug)]
pub struct Remote {
    pub nodes: BTreeMap<String, Arc<RNode>>,
    pub out: (String, usize),
    pub hash: u64,
}

impl Remote {
    /// What is known of it here: the nodes it is made by with what they are set to, the last of them first.
    pub fn told(&self, ty: Ty) -> Vec<String> {
        let tr = crate::i18n::tr;
        let short = |s: &str| {
            let one = s.split_whitespace().collect::<Vec<_>>().join(" ");
            if one.chars().count() > 120 { format!("{}…", one.chars().take(120).collect::<String>()) } else { one }
        };
        let mut out = vec![tr(ty.name()).to_string()];
        let (mut todo, mut seen) = (vec![self.out.0.clone()], std::collections::HashSet::new());
        while let Some(id) = todo.pop() {
            if !seen.insert(id.clone()) || out.len() > 60 {
                continue;
            }
            let node = match self.nodes.get(&id).map(|n| &**n) {
                Some(RNode::Node(v)) => v,
                Some(RNode::Pictures(v, mask)) => {
                    out.extend(v.iter().take(8).map(|p| format!("{} {} × {}", tr(if *mask { "遮罩" } else { "图" }), p.w, p.h)));
                    continue;
                }
                Some(RNode::Texts(v)) => {
                    out.extend(v.iter().take(8).map(|t| short(t)));
                    continue;
                }
                Some(RNode::Media(p, _)) => {
                    out.push(p.file_name().map(|f| f.to_string_lossy().into_owned()).unwrap_or_default());
                    continue;
                }
                None => continue,
            };
            let d = node["type"].as_str().and_then(super::op_of).map(def);
            out.push(String::new());
            out.push(d.map_or_else(|| node["type"].as_str().unwrap_or_default().to_owned(), |d| tr(d.title).to_string()));
            for (k, v) in node["inputs"].as_object().into_iter().flatten() {
                match v {
                    Value::Array(a) if a.len() == 2 && a[0].as_str().is_some_and(|i| self.nodes.contains_key(i)) => todo.push(a[0].as_str().unwrap_or_default().to_owned()),
                    Value::Array(_) | Value::Object(_) | Value::Null => {}
                    v => {
                        let label = d.and_then(|d| d.widgets.iter().find(|w| w.key() == k)).map_or_else(|| k.clone(), |w| tr(w.label()).to_string());
                        out.push(format!("{label}  {}", short(&crate::form::num_text(v))));
                    }
                }
            }
        }
        vec![out.join("\n")]
    }
}

fn hex(h: u64) -> String {
    format!("{h:016x}")
}

fn mix(h: u64, x: u64) -> u64 {
    (h ^ x).wrapping_mul(0x0000_0100_0000_01B3).rotate_left(7)
}

/// What of a node's values goes: those of the options that show and have no wire (`lacks`: what does not show), and what its buttons keep.
fn literals(op: Op, p: &Params, layout: &[LayoutBox], wired: &dyn Fn(&str) -> bool, lacks: &HashSet<&'static str>) -> Map<String, Value> {
    let d = def(op);
    let mut m = Map::new();
    for w in d.widgets.iter().filter(|w| !lacks.contains(w.key()) && !wired(w.key())) {
        let key = w.key();
        // (how the request is followed: not an input)
        if d.step_preview == Some(key) {
            continue;
        }
        let v = match (w, d.more(key).and_then(|m| m.opens)) {
            (W::Loras { .. }, _) => {
                let of = d.more(key).map_or(&[][..], |m| m.row);
                let one = |(row, (f, s)): (usize, (String, f64))| {
                    // (what of it is set, and has a meaning for this model)
                    let has: Map<String, Value> = of.iter().filter(|(_, m)| !lacks.contains(super::of_row(m.key))).filter_map(|(_, m)| Some((m.key.to_owned(), p.get(key)?[row][2].get(m.key)?.clone()))).filter(|(_, v)| v.as_str() != Some("")).collect();
                    if has.is_empty() { return json!([f, s]) }
                    let mut o = json!({"file": f, "strength": s});
                    o.as_object_mut().into_iter().for_each(|o| o.extend(has.clone()));
                    o
                };
                super::lora_list(p).into_iter().enumerate().filter(|(_, (f, _))| !f.is_empty()).map(one).collect()
            }
            (_, Some(Opens::Precision)) => {
                // (what a language model runs at, and its own settings)
                for part in ["precision", "llm"] {
                    if let Some(v) = p.get(part).filter(|v| v.as_object().is_some_and(|o| !o.is_empty())) {
                        m.insert(part.into(), v.clone());
                    }
                }
                continue;
            }
            (_, Some(Opens::Layout | Opens::Regions)) => {
                if layout.iter().any(|b| b.x1 > b.x0 && b.y1 > b.y0) {
                    m.insert(key.to_owned(), json!(layout));
                    if let Some(meta) = p.get(LAYOUT_META).and_then(Value::as_str).filter(|t| !t.is_empty()) {
                        m.insert(LAYOUT_META.into(), json!(meta));
                    }
                }
                continue;
            }
            (W::Button { .. }, None | Some(Opens::Rest | Opens::Loras | Opens::Link | Opens::Site | Opens::Pick)) => continue,
            (W::Int { .. }, _) => match p.get(key).and_then(Value::as_f64) {
                Some(x) => json!(x.round() as i64),
                None => continue,
            },
            _ => p.get(key).cloned().unwrap_or(Value::Null),
        };
        if !v.is_null() && v.as_str() != Some("") && v.as_array().is_none_or(|a| !a.is_empty()) {
            m.insert(key.to_owned(), v);
        }
    }
    m
}

/// What a node's own values go out as, nothing wired.
#[cfg(test)]
pub fn sent(op: Op, p: &Params, layout: &[LayoutBox]) -> Map<String, Value> {
    literals(op, p, layout, &|_| false, &HashSet::new())
}

pub(super) fn node_id(node: &Value) -> String {
    format!("n{}", hex(imgops::fnv64(node.to_string().as_bytes())))
}

/// One value for the whole node from a wire into an option: all of its items have to be the same.
fn one<'a, T: PartialEq>(v: &'a [T], name: &str) -> Result<&'a T, String> {
    let first = v.first().ok_or_else(|| format!("「{name}」接进来的是空的"))?;
    if v.iter().any(|x| x != first) {
        return Err(format!("「{name}」接进来 {} 个不一样的值，这个节点只能用一个", v.len()));
    }
    Ok(first)
}

/// Beside a node's values while it is asked for: which of its family's models it goes by, as the model lists say (`kind`).
pub const KIND_KEY: &str = "_kind";

/// A node's piece of the backend's graph: its id and the nodes (its own last), from its widgets and what is wired in. `key`: what the
/// library calls the backend's node; `lacks`: what of it does not show.
pub fn build(op: Op, key: &str, p: &Params, layout: &[LayoutBox], ins: &[Option<Data>], lacks: &HashSet<&'static str>) -> Result<(String, BTreeMap<String, Arc<RNode>>), String> {
    let d = def(op);
    let mut nodes: BTreeMap<String, Arc<RNode>> = BTreeMap::new();
    let mut inputs = Map::new();
    // (of a plugin's node, what its functions handed on comes behind its inputs)
    for (s, data) in d.inputs.iter().chain(&d.between).zip(ins) {
        let Some(data) = data else { continue };
        // (what its model has no use for: a text encoder's loader still wired when the model became one that reads the prompt itself, …)
        if lacks.contains(s.key) || s.widget.is_some_and(|w| lacks.contains(w)) {
            continue;
        }
        // (a value wired into a widget: the widget's value, one for the whole node, as typed)
        if let Some(w) = s.widget.and_then(|w| d.widget(w)) {
            let v = match data {
                Data::Number(v) => {
                    let x = super::wired_number(&super::own::by(op, p, w), *one(v, s.name)?)?;
                    if matches!(w, W::Int { .. }) { json!(x as i64) } else { json!(x) }
                }
                Data::Bool(v) => json!(one(v, s.name)?),
                Data::Text(v) if s.socket => json!(one(v, s.name)?),
                _ => Value::Null,
            };
            if !v.is_null() {
                inputs.insert(w.key().to_owned(), v);
                continue;
            }
        }
        let link = match data {
            Data::Number(_) | Data::Bool(_) => return Err(format!("「{}」不接{}", s.name, data.ty().name())),
            Data::Held(_, r) => {
                nodes.extend(r.nodes.iter().map(|(k, v)| (k.clone(), v.clone())));
                json!([r.out.0, r.out.1])
            }
            Data::Image(v) | Data::Mask(v) => {
                let mask = matches!(data, Data::Mask(_));
                let id = format!("px{}", hex(v.iter().fold(mask as u64 + 1, |h, p| mix(h, p.hash))));
                nodes.entry(id.clone()).or_insert_with(|| Arc::new(RNode::Pictures(v.clone(), mask)));
                json!([id, 0])
            }
            Data::Text(v) => {
                let id = format!("tx{}", hex(v.iter().fold(3, |h, t| mix(h, imgops::fnv64(t.as_bytes())))));
                nodes.entry(id.clone()).or_insert_with(|| Arc::new(RNode::Texts(v.clone())));
                json!([id, 0])
            }
            Data::Video(v) | Data::Audio(v) | Data::Files(_, v) => {
                let Some((path, h)) = v.first() else { continue };
                let id = format!("md{}", hex(*h));
                nodes.entry(id.clone()).or_insert_with(|| Arc::new(RNode::Media(path.clone(), data.ty())));
                json!([id, 0])
            }
        };
        inputs.insert(s.key.to_owned(), link);
    }
    let wired = |widget: &str| d.inputs.iter().zip(ins).any(|(s, x)| s.widget == Some(widget) && x.is_some());
    inputs.extend(literals(op, p, layout, &wired, lacks));
    let mut node = json!({"type": key, "inputs": inputs});
    // (the family it goes by, as its slots do: the backend has another node for one or another)
    if let Some(f) = p.get(super::FAM_KEY).and_then(Value::as_str).filter(|f| !d.goes_by.is_empty() && !f.is_empty()) {
        node["family"] = json!(f);
        if let Some(k) = p.get(KIND_KEY).and_then(Value::as_str).filter(|k| !k.is_empty()) {
            node["kind"] = json!(k);
        }
    }
    let id = node_id(&node);
    nodes.insert(id.clone(), Arc::new(RNode::Node(node)));
    Ok((id, nodes))
}

/// What a node hands on: each output, the backend's node and its slot.
pub fn outputs(op: Op, id: &str, nodes: &BTreeMap<String, Arc<RNode>>) -> Vec<Option<Data>> {
    let one = |(k, s): (usize, &super::SlotDef)| {
        let Ty::Held(t) = s.ty else { return None };
        Some(Data::Held(t, Arc::new(Remote { nodes: nodes.clone(), out: (id.to_owned(), k), hash: mix(imgops::fnv64(id.as_bytes()), k as u64) })))
    };
    def(op).outputs.iter().enumerate().map(one).collect()
}

/// The type of a media file by its name (the backend hands it to ffmpeg, which reads what it is anyway).
fn media_mime(path: &std::path::Path) -> &'static str {
    match path.extension().and_then(|e| e.to_str()).map(str::to_ascii_lowercase).as_deref() {
        Some("wav") => "audio/wav",
        Some("mp3") => "audio/mpeg",
        Some("flac") => "audio/flac",
        Some("m4a" | "aac") => "audio/aac",
        Some("ogg" | "opus") => "audio/ogg",
        Some("mp4" | "m4v") => "video/mp4",
        Some("mov") => "video/quicktime",
        Some("webm") => "video/webm",
        Some("mkv") => "video/x-matroska",
        _ => "application/octet-stream",
    }
}

/// The request for the backend's `/studio/prompt`: the nodes (pictures and files put in), the outputs wanted and
/// whether each step's picture comes back. Off the UI thread: it encodes the pictures.
pub fn request(nodes: &BTreeMap<String, Arc<RNode>>, outputs: &[(String, usize)], preview: bool) -> Result<Value, String> {
    let mut out = Map::new();
    for (id, n) in nodes {
        let v = match &**n {
            RNode::Node(v) => v.clone(),
            RNode::Pictures(v, mask) => {
                let data: Vec<Value> = v.iter().map(|p| json!(imgops::data_url(&if *mask { imgops::png_gray(p.w, p.h, &p.px) } else { imgops::png_rgba(p.w, p.h, &p.px) }))).collect();
                json!({"type": "image", "inputs": {"data": data}})
            }
            RNode::Texts(v) => json!({"type": "text", "inputs": {"value": v}}),
            RNode::Media(path, ty) => {
                let bytes = std::fs::read(path).map_err(|e| format!("{}：{e}", path.display()))?;
                json!({"type": "media", "inputs": {"kind": ty.key(), "data": format!("data:{};base64,{}", media_mime(path), base64_simd::STANDARD.encode_to_string(&bytes))}})
            }
        };
        out.insert(id.clone(), v);
    }
    Ok(json!({"protocol": super::library::PROTOCOL, "nodes": out, "outputs": outputs.iter().map(|(id, k)| json!([id, k])).collect::<Vec<_>>(), "preview": preview}))
}
