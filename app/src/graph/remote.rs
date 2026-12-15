//! What the backend runs. A generation node does not run here: it hands on a piece of the backend's graph (its own
//! node, with what is wired into it), as ComfyUI's front end hands its prompt to its server. A node that makes
//! something for this machine (VAE Decode, Kandinsky Upscale, the video nodes) sends the piece that leads to it, and gets
//! back what it made. The backend keeps what each node made, by what went into it: a piece sent again runs only what
//! changed (a new seed: the sampler and the decoder).
//!
//! Pictures, masks and texts made here go in as nodes of their own (`image`, `text`, `media`); every node's id is a
//! hash of what it is, so the same piece always has the same ids.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

use serde_json::{Map, Value, json};

use super::{Data, Op, Params, Px, STEP_PREVIEW, Ty, W, def};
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
    /// a video or audio file on this machine
    Media(PathBuf),
}

/// An output of a node of the backend's graph, with the nodes it is made from.
#[derive(Debug)]
pub struct Remote {
    pub nodes: BTreeMap<String, Arc<RNode>>,
    pub out: (String, usize),
    pub hash: u64,
}

fn hex(h: u64) -> String {
    format!("{h:016x}")
}

fn mix(h: u64, x: u64) -> u64 {
    (h ^ x).wrapping_mul(0x0000_0100_0000_01B3).rotate_left(7)
}

/// What the backend takes from a node's widgets: the ones that show (a widget its family does not use, or the
/// setting of an input that is not wired, is left out).
fn literals(op: Op, p: &Params, layout: &[LayoutBox], wired: &dyn Fn(&str) -> bool, wired_in: u64) -> Map<String, Value> {
    let d = def(op);
    let mut m = Map::new();
    for w in &d.widgets {
        let key = w.key();
        // (preview each step: how the request is followed, not an input)
        if matches!(w, W::Button { .. }) || key == STEP_PREVIEW || wired(key) || !d.shows(key, p) || !d.shows_wired(key, wired_in) {
            continue;
        }
        let Some(v) = p.get(key) else { continue };
        let v = match (w, key) {
            (W::Loras { .. }, _) => json!(super::lora_list(p).into_iter().filter(|(f, _)| !f.is_empty()).map(|(f, s)| json!([f, s])).collect::<Vec<_>>()),
            (_, "accel") if op == Op::LoadModel => super::run::node_spec(p).accel,
            // (a seed: a whole number)
            (_, "seed") => match v.as_f64() {
                Some(s) => json!(s.max(0.0) as u64),
                None => continue,
            },
            _ if v.is_null() || v.as_str() == Some("") => continue,
            _ => v.clone(),
        };
        if !v.is_null() {
            m.insert(key.to_owned(), v);
        }
    }
    // (a loader's precision; a text generation node's korat-llm precision and options)
    for key in ["precision", "llm"] {
        if let Some(o) = p.get(key).and_then(Value::as_object).filter(|o| !o.is_empty()) {
            m.insert(key.into(), Value::Object(o.clone()));
        }
    }
    if op == Op::EncodeMoss && layout.iter().any(|b| b.x1 > b.x0 && b.y1 > b.y0) {
        m.insert("layout".into(), json!(layout));
    }
    m
}

/// A node's piece of the backend's graph: its id and the nodes (its own last), from its widgets and what is wired in.
pub fn build(op: Op, p: &Params, layout: &[LayoutBox], ins: &[Option<Data>]) -> Result<(String, BTreeMap<String, Arc<RNode>>), String> {
    let d = def(op);
    let mut nodes: BTreeMap<String, Arc<RNode>> = BTreeMap::new();
    let mut inputs = Map::new();
    for (i, s) in d.inputs.iter().enumerate() {
        let Some(Some(data)) = ins.get(i) else { continue };
        // (a number wired into a widget: the widget's value, one for the whole node)
        if let (Data::Number(v), Some(key)) = (data, s.widget) {
            let w = d.widgets.iter().find(|w| w.key() == key).ok_or_else(|| format!("「{}」不接数值", s.name))?;
            let first = v.first().copied().ok_or_else(|| format!("「{}」接进来的数值是空的", s.name))?;
            if v.iter().any(|x| *x != first) {
                return Err(format!("「{}」接进来 {} 个不一样的数，这个节点只能用一个", s.name, v.len()));
            }
            // (as the widget's own value goes: the same number, the same request)
            let x = super::wired_number(w, first)?;
            inputs.insert(key.to_owned(), if key == "seed" { json!(x.max(0.0) as u64) } else { json!(x) });
            continue;
        }
        // (a true / false wired into a switch: its value)
        if let (Data::Bool(v), Some(key)) = (data, s.widget) {
            let first = *v.first().ok_or_else(|| format!("「{}」接进来的是空的", s.name))?;
            if v.iter().any(|x| *x != first) {
                return Err(format!("「{}」接进来 {} 个不一样的值，这个节点只能用一个", s.name, v.len()));
            }
            inputs.insert(key.to_owned(), json!(first));
            continue;
        }
        // (a text wired into a widget's own input: the widget's value, as typed)
        if let (Data::Text(v), Some(key), true) = (data, s.widget, s.socket) {
            let first = v.first().ok_or_else(|| format!("「{}」接进来的文本是空的", s.name))?;
            if v.iter().any(|x| x != first) {
                return Err(format!("「{}」接进来 {} 条不一样的文本，这个节点只能用一条", s.name, v.len()));
            }
            inputs.insert(key.to_owned(), json!(first));
            continue;
        }
        let link = match data {
            Data::Number(_) | Data::Bool(_) => return Err(format!("「{}」不接{}", s.name, data.ty().name())),
            Data::Model(r) | Data::Clip(r) | Data::Vae(r) | Data::Cond(r) | Data::Latent(r) => {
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
            Data::Video(v) | Data::Audio(v) => {
                let Some((path, h)) = v.first() else { continue };
                let id = format!("md{}", hex(*h));
                nodes.entry(id.clone()).or_insert_with(|| Arc::new(RNode::Media(path.clone())));
                json!([id, 0])
            }
        };
        if s.key.is_empty() {
            return Err(format!("「{}」不能接到后端", s.name));
        }
        inputs.insert(s.key.to_owned(), link);
    }
    let wired = |widget: &str| d.inputs.iter().enumerate().any(|(i, s)| s.widget == Some(widget) && matches!(ins.get(i), Some(Some(_))));
    let wired_in = ins.iter().enumerate().filter(|(_, x)| x.is_some()).fold(0u64, |b, (i, _)| b | 1u64 << i.min(63));
    inputs.extend(literals(op, p, layout, &wired, wired_in));
    let node = json!({"type": d.key, "inputs": inputs});
    let id = format!("n{}", hex(imgops::fnv64(node.to_string().as_bytes())));
    nodes.insert(id.clone(), Arc::new(RNode::Node(node)));
    Ok((id, nodes))
}

/// What a node hands on: each output, the backend's node and its slot.
pub fn outputs(op: Op, id: &str, nodes: &BTreeMap<String, Arc<RNode>>) -> Vec<Option<Data>> {
    def(op)
        .outputs
        .iter()
        .enumerate()
        .map(|(k, s)| {
            let r = Arc::new(Remote { nodes: nodes.clone(), out: (id.to_owned(), k), hash: mix(imgops::fnv64(id.as_bytes()), k as u64) });
            Some(match s.ty {
                Ty::Model => Data::Model(r),
                Ty::Clip => Data::Clip(r),
                Ty::Vae => Data::Vae(r),
                Ty::Cond => Data::Cond(r),
                Ty::Latent => Data::Latent(r),
                _ => return None,
            })
        })
        .collect()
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
            RNode::Media(path) => {
                let bytes = std::fs::read(path).map_err(|e| format!("{}：{e}", path.display()))?;
                json!({"type": "media", "inputs": {"data": format!("data:{};base64,{}", media_mime(path), base64_simd::STANDARD.encode_to_string(&bytes))}})
            }
        };
        out.insert(id.clone(), v);
    }
    Ok(json!({"nodes": out, "outputs": outputs.iter().map(|(id, k)| json!([id, k])).collect::<Vec<_>>(), "preview": preview}))
}

/// A request as the history keeps it: the nodes, pictures and files left out.
pub fn kept(nodes: &BTreeMap<String, Arc<RNode>>, outputs: &[(String, usize)]) -> Value {
    let mut out = Map::new();
    for (id, n) in nodes {
        let v = match &**n {
            RNode::Node(v) => v.clone(),
            RNode::Pictures(v, mask) => json!({"type": "image", "inputs": {"pictures": v.len(), "mask": mask}}),
            RNode::Texts(v) => json!({"type": "text", "inputs": {"value": v}}),
            RNode::Media(path) => json!({"type": "media", "inputs": {"file": path.display().to_string()}}),
        };
        out.insert(id.clone(), v);
    }
    json!({"nodes": out, "outputs": outputs.iter().map(|(id, k)| json!([id, k])).collect::<Vec<_>>()})
}

/// The words a request's pictures go into the history with: the first prompt of an encoder in it.
pub fn prompt_of(nodes: &BTreeMap<String, Arc<RNode>>) -> String {
    nodes
        .values()
        .find_map(|n| match &**n {
            RNode::Node(v) if v["type"].as_str().is_some_and(|t| t.starts_with("encode-") || t.starts_with("video-")) => v["inputs"]["prompt"].as_str().map(str::to_owned),
            _ => None,
        })
        .unwrap_or_default()
}
