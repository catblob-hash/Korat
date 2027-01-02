//! A tab's workflow is stored at workflows/<instance>/<tab>.json. Explicit file imports can translate\n//! end-to-end generation nodes (`gen-*`, before\n//! the split into loaders / encoder / sampler / decoder) become a chain each, their settings spread over it. Version 3's
//! nodes with a Method become the node of that way (Size → Scale / Crop / Pad …, Mask → Image to Mask / Adjust Mask …), its
//! encoder's reference / start image become image_1 (and image_2), its Output becomes Preview or Save, its loaders read their first
//! file. Before version 5 there was one encoder (a Mode per family, its image_1 encoded into its latent) and one
//! decoder: they become the family's encoder with a VAE Encode (or Empty Latent) for the latent, and VAE Decode (see
//! [`upgrade_old`]); a chain of a family the engine runs whole becomes that family's node. Version 5's Sampler had a
//! count (now Empty Latent's batch) and a control after generate (now the seed's randomize or not), numbers could be left Default and Preview had an
//! input per kind (see [`upgrade_v5`]). Version 6's loaders had the precision of what they load; it is set on the
//! encoder, sampler and decoder now (see [`upgrade_v6`]). Version 7's Load Model had the lossy acceleration, the
//! Sampler's now, and text generation's thinking was on or off (see [`upgrade_v7`]). Version 8's Sampler named each
//! family's official schedule by the family (`flowmatch`, `moss`, `krea`, `ideogram`): it is `official` now (see
//! [`upgrade_v8`]). Version 12 has fewer kinds of node: what is one thing is one node; the kinds of before are turned into those
//! of now as they are read (see [`super::before`]).

use std::path::{Path, PathBuf};

use super::before::old::*;
use super::before::panel::ACCEL;
use super::*;

#[derive(Default, Serialize, Deserialize)]
#[serde(default)]
struct FileImage {
    file: String,
    name: String,
    /// The painted mask: a PNG under `inputs/`.
    mask: Option<String>,
}

#[derive(Default, Serialize, Deserialize)]
#[serde(default)]
struct FileVideo {
    path: PathBuf,
    name: String,
}

#[derive(Default, Serialize, Deserialize)]
#[serde(default)]
struct FileNode {
    id: u64,
    op: String,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    title: String,
    params: Params,
    layout: Vec<LayoutBox>,
    images: Vec<FileImage>,
    videos: Vec<FileVideo>,
    /// The pictures it showed: files. (Version 2 had one, or null.)
    #[serde(deserialize_with = "those_shown")]
    shown: Vec<PathBuf>,
    texts: Vec<String>,
    /// The pack it is in (0: none).
    pack: u64,
    /// Shown as its title bar only.
    collapsed: bool,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    bypassed: bool,
    /// Its inputs by name ([`input_id`]), as far as they are wired: kinds of node get more of them over time, and a wire only has a number.
    /// (Up to 12-24 an API node's, a Sampler's, a Text Generation's, the Wan encoder's and the figures' alone.)
    #[serde(skip_serializing_if = "Vec::is_empty")]
    ins: Vec<String>,
    /// Its outputs by name, as far as they are wired (since version 13).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    outs: Vec<String>,
    /// The plugin it is of, and the model files it names, with what is known of them ([`needs`]).
    #[serde(skip_serializing_if = "Option::is_none", deserialize_with = "in_order")]
    plugin: Option<FilePlugin>,
    #[serde(skip_serializing_if = "Vec::is_empty", deserialize_with = "in_order")]
    models: Vec<Value>,
    /// Whether its inputs' names are not the file's, which has only numbers ([`tell_names`]).
    #[serde(skip)]
    numbered: bool,
    // ---- version 2: one picture per Load Image, one shown picture
    source: Option<String>,
    mask: Option<String>,
}

#[derive(Clone, Default, Serialize, Deserialize)]
#[serde(default)]
struct FilePlugin {
    name: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    version: String,
}

/// What a file says besides, if it says it as it should: nothing else of the file is lost with it.
fn in_order<'de, D: serde::Deserializer<'de>, T: Default + serde::de::DeserializeOwned>(d: D) -> Result<T, D::Error> {
    Ok(serde_json::from_value(Value::deserialize(d)?).unwrap_or_default())
}

impl FileNode {
    /// What it says of where its plugin and its models come from.
    fn from(&self) -> Arc<needs::From> {
        let plugin = self.plugin.as_ref().filter(|p| library::active().plugin_of(&self.op) == Some(&p.name)).map(|p| (p.name.clone(), p.version.chars().filter(|c| !c.is_control()).take(40).collect()));
        let models: Vec<_> = self.models.iter().filter_map(korat_plugin_host::source::Model::of).take(64).collect();
        if plugin.is_none() && models.is_empty() { Arc::default() } else { needs::From { plugin, models }.into() }
    }
}

#[derive(Default, Serialize, Deserialize)]
#[serde(default)]
struct FileGraph {
    version: u32,
    nodes: Vec<FileNode>,
    wires: Vec<Wire>,
    pan: (f32, f32),
    zoom: f32,
    batch: u32,
    packs: Vec<Pack>,
    groups: Vec<Group>,
    /// Whether its 3D models have a wire for each kind of data ([`before::solid`]).
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    solid: bool,
}

fn those_shown<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Vec<PathBuf>, D::Error> {
    Ok(match Value::deserialize(d)? {
        Value::Array(v) => v.iter().filter_map(Value::as_str).map(PathBuf::from).collect(),
        Value::String(s) => vec![s.into()],
        _ => Vec::new(),
    })
}

/// A node as the file has it; a painted mask goes into the inputs folder (into `masks`, to be written, when not there).
fn file_node(app: &App, n: &Node, masks: &mut Vec<(PathBuf, Vec<u8>)>) -> FileNode {
    let inputs = app.inputs_dir();
    let images = n
        .images
        .iter()
        .enumerate()
        .map(|(i, l)| {
            let mask = painted_on(app, n, i).map(|m| {
                let name = format!("mask_{:016x}.png", m.hash());
                let path = inputs.join(&name);
                if !path.exists() {
                    masks.push((path, imgops::png_gray(m.w, m.h, &m.px)));
                }
                name
            });
            FileImage { file: l.file.clone(), name: l.input.name.clone(), mask }
        })
        .collect();
    let from = needs::of(app, n);
    FileNode {
        plugin: from.plugin.map(|(name, version)| FilePlugin { name, version }),
        models: from.models.iter().map(korat_plugin_host::source::Model::says).collect(),
        id: n.id,
        op: def(n.op).key.to_owned(),
        x: n.x,
        y: n.y,
        w: n.w,
        h: n.h,
        title: n.title.clone(),
        params: n.params.clone(),
        layout: layout_of(app, n),
        images,
        shown: n.shown.iter().filter_map(|j| app.jobs.get(j)).filter_map(|j| j.file.clone()).collect(),
        texts: n.texts.clone(),
        pack: n.pack,
        collapsed: n.collapsed,
        bypassed: n.bypassed,
        ins: {
            let packs = app.graph.packs.iter().flat_map(|p| &p.ins).filter(|(to, _)| *to == n.id).map(|(_, p)| *p);
            let last = app.graph.wires.iter().filter(|w| w.to == n.id).map(|w| w.port).chain(packs).max();
            let ids: Vec<&str> = def(n.op).inputs.iter().take(last.map_or(0, |p| p + 1)).map(input_id).collect();
            // (an MCP tool's results all have one name: by their numbers)
            let told_apart = ids.iter().enumerate().all(|(i, id)| !ids[..i].contains(id));
            if told_apart { ids.into_iter().map(str::to_owned).collect() } else { Vec::new() }
        },
        outs: {
            let packs = app.graph.packs.iter().flat_map(|p| &p.outs).filter(|(from, _)| *from == n.id).map(|(_, o)| *o);
            let last = app.graph.wires.iter().filter(|w| w.from == n.id).map(|w| w.out).chain(packs).max();
            def(n.op).outputs.iter().take(last.map_or(0, |o| o + 1)).map(|s| output_id(s).to_owned()).collect()
        },
        ..FileNode::default()
    }
}

/// What a file tells an input by: its key, its name where it has none.
fn input_id(d: &SlotDef) -> &'static str {
    if d.key.is_empty() { d.name } else { d.key }
}

/// What a file tells an output by.
fn output_id(d: &SlotDef) -> &'static str {
    d.key.strip_prefix(OUT).unwrap_or(input_id(d))
}

/// The input a file calls this: by its key, or by the name it had while it had no key (files up to version 12); or by its number, where a
/// file had no name of it and the library had no such node.
pub(super) fn input_called(op: Op, id: &str) -> Option<usize> {
    input_called_as(op, id, 0)
}

/// The same, of several with one name (a tool's results had one, and no keys): the one after this many.
fn input_called_as(op: Op, id: &str, after: usize) -> Option<usize> {
    let d = def(op);
    let of = |key: &str| d.inputs.iter().position(|s| s.key == key);
    let named = || before::then::def_of(d.key)?.inputs.iter().filter(|s| s.name == id).nth(after).and_then(|s| of(s.key));
    of(id).or_else(named).or_else(|| d.inputs.iter().position(|s| s.key.is_empty() && s.name == id)).or_else(|| library::unnamed_at(id).filter(|i| *i < d.inputs.len()))
}

/// The output a file calls this.
fn output_called(op: Op, id: &str) -> Option<usize> {
    let outs = &def(op).outputs;
    outs.iter().position(|s| output_id(s) == id).or_else(|| before::solid::output_now(op, id)).or_else(|| library::unnamed_at(id).filter(|i| *i < outs.len()))
}

/// The names of a node's slots, where its file has only their numbers (up to version 12): those they had then. A Sampler without them is
/// one of before its low-noise CFG, a Text Generation one of before its picture list, video and sound, an Upscale (most likely) one of
/// before it took videos.
fn tell_names(f: &mut FileNode, op: Op, wires: &[Wire]) {
    let then = before::then::def_of(op.0).filter(|d| d.written.is_none());
    if f.outs.is_empty() {
        f.outs = then.map(|d| d.outputs.iter().map(|s| output_id(s).to_owned()).collect()).unwrap_or_default();
    }
    if !f.ins.is_empty() {
        return;
    }
    let takes_videos = || f.params.get(FAM_KEY).and_then(Value::as_str).is_some_and(|fam| UP_VIDEOS.contains(&fam)) || wires.iter().any(|w| w.to == f.id && w.port > 5);
    let new: &[&str] = match op {
        Op::Sample => &["layers", "cfg_low", "audio_cfg", "latent_upscaler", "refine_audio", "shift", "audio_shift"],
        Op::TextGen => &["images", "video", "audio", TOGETHER],
        Op::OldUpscale if !takes_videos() => &["video"],
        _ => &[],
    };
    let ids: Vec<&str> = match op {
        // (Wan's encoder of when it took a first frame alone)
        Op::EncodeWan => vec!["te", "vae", "image_1", "prompt", "negative"],
        // (Latent Mask had its feather before how much it grows)
        Op::LatentMask => vec!["latent", "mask", "mask_blur", "mask_grow", "mask_composite"],
        // (a kind whose options were in another order while a file had the inputs' numbers alone)
        op => match before::inputs_then(op) {
            Some(ids) => ids.to_vec(),
            None => then.or_else(|| before::is(op).then(|| def(op))).map(|d| d.inputs.iter().map(input_id).filter(|k| !new.contains(k)).collect()).unwrap_or_default(),
        },
    };
    f.ins = ids.into_iter().map(str::to_owned).collect();
    f.numbered = true;
}

/// The family of a diffusion model file: the model lists say, or its name while they are not known.
fn family_of_file(models: &Value, dit: &str) -> String {
    match conn::model_entry(models, "diffusion_models", dit).and_then(|m| m["family"].as_str()) {
        Some(f) => f.to_owned(),
        None if family_by_name(dit) == "h3" && !dit.to_lowercase().contains("image") => "h3v".to_owned(),
        None => family_by_name(dit).to_owned(),
    }
}

/// Whether a model file makes videos that begin with a picture, not by references: the model lists say, or its name while they are not known.
fn begins_with_a_frame(models: &Value, dit: &str) -> bool {
    family_of_file(models, dit) == "ltx25" || conn::model_entry(models, "diffusion_models", dit).map_or_else(|| dit.to_lowercase().contains("fl2va"), |m| m["kind"] == "first")
}

/// Whether a VAE file is an audio VAE: the model lists say, or its name while they are not known.
fn is_audio_vae(models: &Value, name: &str) -> bool {
    match conn::model_entry(models, "vae", name) {
        Some(m) => m["role"] == "audio_vae",
        None => name.to_lowercase().contains("audio"),
    }
}

/// The kind a node of a file is: the library's (by its name, or one it had before), one of before, else one that is not there (or that this
/// app cannot read), with the slots the file tells.
fn kind_in_file(f: &mut FileNode, wires: &[Wire], packs: &[Pack]) -> Op {
    let was = library::active().was.get(f.op.as_str()).copied();
    let there = shapes::op_for(was.unwrap_or(&f.op), &mut f.params);
    tell_names(f, there.unwrap_or_else(|| Op::named(&f.op)), wires);
    let there = there.map(|op| {
        let takes = |k: &str| wires.iter().any(|w| w.to == f.id && f.ins.get(w.port).map_or(f.numbered && w.port == OLD_AUDIO_VAE && k == "audio_vae", |i| i == k));
        let gives = |k: &str| wires.iter().filter(|w| w.from == f.id).map(|w| w.out).chain(packs.iter().flat_map(|p| &p.outs).filter(|s| s.0 == f.id).map(|s| s.1)).any(|o| f.outs.get(o).is_some_and(|i| i == k));
        before::made::with_maps(before::made::now(op, f.params.get(FAM_KEY).and_then(Value::as_str).unwrap_or(""), &takes, &gives), &takes)
    });
    if let Some(op) = there.filter(|op| def(*op).lost.is_none() || before::is(*op)) {
        return op;
    }
    let last = |of: &dyn Fn(&Wire) -> Option<usize>, io: &dyn Fn(&Pack) -> &[(u64, usize)]| wires.iter().filter_map(of).chain(packs.iter().flat_map(io).filter(|s| s.0 == f.id).map(|s| s.1)).max().map_or(0, |l| l + 1);
    let slots = |told: &[String], used: usize| (0..used).map(|i| told.get(i).cloned().unwrap_or_else(|| library::unnamed(i))).collect::<Vec<_>>();
    let ins = slots(&f.ins, last(&|w| (w.to == f.id).then_some(w.port), &|p| &p.ins));
    let outs = slots(&f.outs, last(&|w| (w.from == f.id).then_some(w.out), &|p| &p.outs));
    // (one whose slots are known all the same: from its definition, or from when this app had it)
    let known = there.or_else(|| before::then::def_of(&f.op).filter(|d| d.written.is_none()).map(|d| d.op));
    let has = |op: Op| ins.iter().all(|k| input_called(op, before::input_now(op, k)).is_some()) && outs.iter().all(|k| output_called(op, k).is_some());
    known.filter(|op| has(*op)).unwrap_or_else(|| library::missing_op(&f.op, &ins, &outs))
}

/// Where the inputs of a saved node are now (`None`: gone), its kind known ([`kind_in_file`]) and its names told.
fn ports_now(f: &FileNode, op: Op) -> Option<Vec<Option<usize>>> {
    if f.ins.is_empty() {
        return None;
    }
    let before_it = |i: usize| f.ins[..i].iter().filter(|k| **k == f.ins[i]).count();
    let mut now: Vec<Option<usize>> = f.ins.iter().enumerate().map(|(i, k)| input_called_as(op, before::input_now(op, k), before_it(i))).collect();
    // (a number past the names is that of an input even older: what becomes of it is said below)
    if f.numbered {
        now.extend((now.len()..64).map(Some));
    }
    Some(now)
}

/// Where its outputs are now.
fn outs_of(f: &FileNode, op: Op) -> Option<Vec<Option<usize>>> {
    if f.outs.is_empty() {
        return before::solid::outputs_then(op);
    }
    Some(f.outs.iter().map(|k| output_called(op, k)).collect())
}

/// The workflow files' version.
pub(super) const VERSION: u32 = 13;

/// The widget values a node of `op` keeps from a file (of `version`): its widgets', the precision (a loader's of before: for
/// [`upgrade_v6`]) and korat-llm's options, the seed's control, what [`upgrade_v7`] and [`super::before::panel`] read; ones gone are dropped.
fn kept_keys(op: Op, version: u32) -> HashSet<&'static str> {
    let whole = op == Op::EncodeWhole;
    let op = if whole { Op::Encode } else { op };
    def(op)
        .widgets
        .iter()
        .map(W::key)
        .chain(before::made::MAPS_SET.iter().map(|m| m.0).filter(|_| whole))
        .chain(ACCEL)
        .chain([SEED_CONTROL])
        .chain(def(op).opens(Opens::Rest).is_some().then_some(REST))
        // (what it last went by: how it is shown until the backend says which models it has)
        .chain((!def(op).goes_by.is_empty()).then_some(FAM_KEY))
        .chain((version < 7 || precision_stages(op).is_some()).then_some("precision"))
        .chain(def(op).opens(Opens::Precision).is_some().then_some("llm"))
        .chain((version < 6).then_some("count"))
        .chain((version < 8).then_some("thinking"))
        .chain((version < 10 && op == Op::LlmServe).then_some(["expose", "port"]).into_iter().flatten())
        .chain(super::before::gone(op))
        .chain(super::own::has(op).then_some(super::own::KEY))
        .chain((def(op).does() == Does::Custom).then_some(n_custom::KEPT).into_iter().flatten())
        .collect()
}

pub fn tab_path(data_dir: &Path, instance: u64, tab: u64) -> PathBuf {
    data_dir.join("workflows").join(instance.to_string()).join(format!("{tab}.json"))
}

/// Where a closed tab's file waits.
pub fn closed_path(data_dir: &Path, instance: u64, tab: u64) -> PathBuf {
    data_dir.join("workflows").join(instance.to_string()).join(".closed").join(format!("{tab}.json"))
}

/// A language model service node: its tab and id, its widgets, its title, the language model of the loader wired to it ("": the first there is), and the gateway it is on (its node and port).
#[derive(Clone)]
pub struct ServiceNode {
    pub tab: u64,
    pub node: u64,
    pub params: Params,
    pub title: String,
    pub model: String,
    /// the values of the loader wired to it (a service of before named its model itself: its own)
    pub llm: Params,
    /// none: Korat's own Agent has it, other programs do not
    pub gateway: Option<(u64, u16)>,
}

/// The gateway an input of a service node is wired to: (its node, its port).
fn gateway_of(wires: &[Wire], id: u64, port: &dyn Fn(u64) -> Option<u16>) -> Option<(u64, u16)> {
    wires.iter().filter(|w| w.to == id && w.port == 0).find_map(|w| Some((w.from, port(w.from)?)))
}

fn port_number(v: Option<&Value>) -> u16 {
    v.and_then(Value::as_f64).map(|p| p.clamp(0.0, 65535.0) as u16).unwrap_or(8000)
}

/// The services of a tab that is open: those that are on and have a model.
pub fn services_of(g: &Graph) -> Vec<ServiceNode> {
    let port = |id: u64| g.node(id).filter(|n| is_service(n.op, Service::Gateway)).map(|n| port_number(n.params.get("port")));
    let on = g.nodes.iter().filter(|n| is_service(n.op, Service::Llm) && n.flag("enabled"));
    on.filter_map(|n| {
        let llm = if before::line::takes_llm(n.op) { llm_of(g, n)? } else { n.params.clone() };
        let model = llm.get("model").map(form::num_text).unwrap_or_default();
        Some(ServiceNode { tab: g.tab, node: n.id, params: n.params.clone(), title: n.title.clone(), model, llm, gateway: gateway_of(&g.wires, n.id, &port) })
    })
    .collect()
}

/// The values of the loader a service is wired to. (No run works out what comes into its line: a text that is written there does.)
fn llm_of(g: &Graph, n: &Node) -> Option<Params> {
    let fed = |id: u64, op: Op, key: &str| g.input_of(id, port(op, key)?).and_then(|(from, _)| g.node(from));
    let loader = fed(n.id, n.op, before::line::LLM).filter(|l| l.op == Op::LoadLlm)?;
    let mut p = loader.params.clone();
    if let Some(text) = fed(loader.id, loader.op, before::line::ARGS) {
        let written = shapes::alike(text.op, Op::TextBox) && !g.wires.iter().any(|w| w.to == text.id);
        p.insert(before::line::ARGS.into(), json!(written.then(|| text.text("text"))?));
    }
    Some(p)
}

/// The services that are on and wired to something no model can be told of.
pub fn unserved(g: &Graph) -> Vec<u64> {
    let on = g.nodes.iter().filter(|n| is_service(n.op, Service::Llm) && n.flag("enabled") && before::line::takes_llm(n.op));
    on.filter(|n| port(n.op, before::line::LLM).is_some_and(|p| g.input_of(n.id, p).is_some()) && llm_of(g, n).is_none()).map(|n| n.id).collect()
}

/// Which service a node of a file is, by its name there.
fn service_of(key: &str) -> Option<Service> {
    match def(op_of(key)?).does() {
        Does::Service(s) => Some(s),
        _ => None,
    }
}

/// The services of a tab's file (one of before: as it will read).
pub fn services_in(path: &Path, tab: u64) -> Vec<ServiceNode> {
    let Some(g) = std::fs::read(path).ok().and_then(|b| serde_json::from_slice::<FileGraph>(&b).ok()) else { return Vec::new() };
    if g.version < 10 {
        return Vec::new();
    }
    let port = |id: u64| g.nodes.iter().find(|n| n.id == id && service_of(&n.op) == Some(Service::Gateway)).map(|n| port_number(n.params.get("port")));
    let on = g.nodes.iter().filter(|n| service_of(&n.op) == Some(Service::Llm) && n.params.get("enabled").and_then(Value::as_bool).unwrap_or(true));
    // (by the inputs' names: a file of now has them)
    let fed = |n: &FileNode, key: &str| g.wires.iter().find(|w| w.to == n.id && n.ins.get(w.port).is_some_and(|i| i == key)).and_then(|w| g.nodes.iter().find(|n| n.id == w.from));
    on.filter_map(|n| {
        let llm = match fed(n, before::line::LLM) {
            Some(loader) if loader.op == Op::LoadLlm.0 => {
                let mut p = loader.params.clone();
                if let Some(text) = fed(loader, before::line::ARGS) {
                    let written = text.op == Op::TextBox.0 && !g.wires.iter().any(|w| w.to == text.id);
                    p.insert(before::line::ARGS.into(), json!(written.then(|| text.params.get("text").map(form::num_text).unwrap_or_default())?));
                }
                p
            }
            Some(_) => return None,
            // (one of now with nothing wired to it, or one of before)
            None if n.params.contains_key("protocol") => return None,
            None => n.params.clone(),
        };
        let model = llm.get("model").map(form::num_text).unwrap_or_default();
        Some(ServiceNode { tab, node: n.id, params: n.params.clone(), title: n.title.clone(), model, llm, gateway: gateway_of(&g.wires, n.id, &port) })
    })
    .collect()
}

/// The graph of a tab's file as far as its MCP tools need it (their nodes, what they are wired to and those nodes'
/// widgets), without loading anything else; `None` when it has no tool node (a file of before has none).
pub fn tools_graph_in(path: &Path, instance: u64, tab: u64) -> Option<Graph> {
    let file = std::fs::read(path).ok().and_then(|b| serde_json::from_slice::<FileGraph>(&b).ok())?;
    if !(11..=VERSION).contains(&file.version) || !file.nodes.iter().any(|n| service_of(&n.op) == Some(Service::Tool)) {
        return None;
    }
    Some(seen(file, instance, tab))
}

/// The wires of a file into options that stand somewhere else now ([`before::loader`]), led there.
fn lead_wires(nodes: &mut Vec<FileNode>, wires: &mut Vec<Wire>, version: u32) {
    if version < 3 {
        return;
    }
    lead_llms(nodes, wires);
    for n in nodes.iter_mut().filter(|n| before::loader::concerns(Op::named(&n.op))) {
        let op = Op::named(&n.op);
        tell_names(n, op, wires);
    }
    let ops: HashMap<u64, Op> = nodes.iter().map(|n| (n.id, Op::named(&n.op))).collect();
    let names: HashMap<u64, Vec<String>> = nodes.iter().map(|n| (n.id, n.ins.clone())).collect();
    let name = |w: &Wire| names.get(&w.to).and_then(|l| l.get(w.port)).map(String::as_str);
    let from = |to: u64, input: &str| wires.iter().find(|w| w.to == to && name(w) == Some(input)).and_then(|w| Some((w.from, *ops.get(&w.from)?)));
    let led: Vec<(usize, before::loader::Now)> = wires.iter().enumerate().filter_map(|(k, w)| Some((k, before::loader::wired(*ops.get(&w.to)?, name(w)?, &|i| from(w.to, i))?))).collect();
    let mut next = nodes.iter().map(|n| n.id).max().unwrap_or(0);
    let mut lines: HashMap<u64, u64> = HashMap::new();
    for (k, now) in led {
        match now {
            before::loader::Now::Loader(id, key) => {
                let Some(n) = nodes.iter_mut().find(|n| n.id == id) else { continue };
                // (two nodes that had it wired: the first one's)
                if n.ins.iter().any(|i| i == key) || n.ins.is_empty() && wires.iter().any(|w| w.to == id) {
                    continue;
                }
                n.ins.push(key.to_owned());
                (wires[k].to, wires[k].port) = (id, n.ins.len() - 1);
            }
            before::loader::Now::Frames => {
                next += 1;
                let Some(n) = nodes.iter_mut().find(|n| n.id == wires[k].to) else { continue };
                let (port, to) = (wires[k].port, n.id);
                n.ins[port] = "length".into();
                let of = FileNode { id: next, op: Op::Formula.0.into(), x: n.x - 300.0, y: n.y, pack: n.pack, params: Params::from_iter([("expression".to_owned(), json!(before::loader::TIMES))]), ins: vec!["a".into()], outs: vec!["number".into()], ..FileNode::default() };
                nodes.push(of);
                (wires[k].to, wires[k].port) = (next, 0);
                wires.push(Wire { from: next, out: 0, to, port });
            }
            before::loader::Now::Line(node, piece) => {
                let to = node.unwrap_or(wires[k].to);
                // (the wire is what holds, not what is written on the node)
                let key = nodes.iter_mut().find(|n| n.id == wires[k].to).and_then(|n| {
                    let key = n.ins.get(wires[k].port).cloned()?;
                    n.params.remove(&key);
                    Some(key)
                });
                // (two nodes that had it wired: the first one's)
                let had = lines.get(&to).and_then(|at| nodes.iter().find(|n| n.id == *at)).is_some_and(|t| t.ins.iter().any(|i| Some(i) == key.as_ref()));
                let (Some(key), false) = (key, had) else { continue };
                let Some(n) = nodes.iter_mut().find(|n| n.id == to) else { continue };
                // (one text for all of a node's: made at the first)
                let at = match lines.get(&to) {
                    Some(at) => *at,
                    None => {
                        next += 1;
                        n.ins.push(before::line::ARGS.into());
                        wires.push(Wire { from: next, out: 0, to, port: n.ins.len() - 1 });
                        let text = FileNode { id: next, op: Op::TextBox.0.into(), x: n.x - 360.0, y: n.y, pack: n.pack, outs: vec!["text".into()], ..Default::default() };
                        nodes.push(text);
                        lines.insert(to, next);
                        next
                    }
                };
                let Some(text) = nodes.iter_mut().find(|n| n.id == at) else { continue };
                let had = text.params.get("text").and_then(Value::as_str).map(|t| format!("{t} ")).unwrap_or_default();
                text.params.insert("text".into(), json!(had + &piece));
                text.ins.push(key);
                (wires[k].to, wires[k].port) = (at, text.ins.len() - 1);
            }
        }
    }
}

/// A text generation's model came out of a Load Text Encoder: a language model has a loader of its own, where the library in use has that. One that encoders read too stays for them.
fn lead_llms(nodes: &mut Vec<FileNode>, wires: &mut [Wire]) {
    if !before::line::takes_llm(Op::TextGen) {
        return;
    }
    let is = |n: &FileNode, op: Op| Op::named(&n.op) == op;
    for n in nodes.iter_mut().filter(|n| is(n, Op::TextGen) || is(n, Op::LoadTe)) {
        let op = Op::named(&n.op);
        tell_names(n, op, wires);
    }
    let asks: Vec<usize> = (0..wires.len()).filter(|k| nodes.iter().any(|n| n.id == wires[*k].to && is(n, Op::TextGen) && n.ins.get(wires[*k].port).is_some_and(|i| i == "te"))).collect();
    let now = |list: &mut Vec<String>, then: &str, now: &str| list.iter_mut().filter(|i| *i == then).for_each(|i| *i = now.into());
    nodes.iter_mut().filter(|n| is(n, Op::TextGen)).for_each(|n| now(&mut n.ins, "te", before::line::LLM));
    let kind = |id: u64| nodes.iter().find(|n| n.id == id).map(|n| Op::named(&n.op));
    // (what a Switch hands on is of any kind)
    let reads = |w: &Wire| nodes.iter().find(|n| n.id == w.to).is_some_and(|n| def(Op::named(&n.op)).inputs.iter().any(|s| matches!(s.ty, Ty::Held(_)) && n.ins.get(w.port).map_or(s.key == "te", |i| i == s.key)));
    let (mut turned, mut shared): (HashSet<u64>, Vec<(u64, Vec<usize>)>) = Default::default();
    for &k in &asks {
        // the loaders behind it, and whether each is for language models alone
        let (mut left, mut seen, mut found) = (vec![wires[k].from], HashSet::new(), Vec::new());
        while let Some(at) = left.pop().filter(|at| seen.insert(*at)) {
            match kind(at) {
                Some(Op::LoadTe) => found.push(at),
                _ => left.extend(wires.iter().filter(|w| w.to == at).map(|w| w.from)),
            }
        }
        for loader in found {
            let (mut left, mut seen, mut alone) = (vec![loader], HashSet::from([loader]), true);
            while let Some(at) = left.pop() {
                for (_, w) in wires.iter().enumerate().filter(|(i, w)| w.from == at && !asks.contains(i)) {
                    alone &= !reads(w);
                    if seen.insert(w.to) {
                        left.push(w.to);
                    }
                }
            }
            if alone {
                turned.insert(loader);
            } else if wires[k].from == loader {
                match shared.iter_mut().find(|s| s.0 == loader) {
                    Some(s) => s.1.push(k),
                    None => shared.push((loader, vec![k])),
                }
            }
        }
    }
    let turn = |n: &mut FileNode| {
        n.op = Op::LoadLlm.0.into();
        now(&mut n.ins, "te", "model");
        now(&mut n.outs, "text_encoder", before::line::LLM);
        if let Some(te) = n.params.remove("te") {
            n.params.insert("model".into(), te);
        }
    };
    nodes.iter_mut().filter(|n| turned.contains(&n.id)).for_each(turn);
    let mut next = nodes.iter().map(|n| n.id).max().unwrap_or(0);
    for (loader, asks) in shared {
        let Some(n) = nodes.iter().find(|n| n.id == loader) else { continue };
        next += 1;
        let mut own = FileNode { id: next, op: n.op.clone(), x: n.x + 40.0, y: n.y + 150.0, title: n.title.clone(), pack: n.pack, params: n.params.clone(), outs: n.outs.clone(), ..Default::default() };
        turn(&mut own);
        nodes.push(own);
        asks.into_iter().for_each(|k| wires[k].from = next);
    }
}

/// The nodes of a file with their values and wires, and nothing loaded. (One older than version 11: as it is written.)
fn seen(mut file: FileGraph, instance: u64, tab: u64) -> Graph {
    lead_wires(&mut file.nodes, &mut file.wires, file.version);
    let mut g = Graph { packs: file.packs.clone(), ..Graph::new(tab, instance) };
    let mut ports: HashMap<u64, Vec<Option<usize>>> = HashMap::new();
    let mut outs: HashMap<u64, Vec<Option<usize>>> = HashMap::new();
    for mut f in file.nodes {
        let op = kind_in_file(&mut f, &file.wires, &file.packs);
        if let Some(p) = ports_now(&f, op) {
            ports.insert(f.id, p);
        }
        if let Some(o) = outs_of(&f, op) {
            outs.insert(f.id, o);
        }
        let mut n = before::line::unsaid(Node::new(f.id, op, f.x, f.y));
        n.from = f.from();
        (n.w, n.h, n.title, n.pack, n.collapsed, n.bypassed) = (f.w, f.h, f.title, f.pack, f.collapsed, f.bypassed);
        let keys = kept_keys(op, file.version);
        n.params.extend(f.params.into_iter().filter(|(k, _)| keys.contains(k.as_str())));
        g.next = g.next.max(f.id);
        g.nodes.push(n);
    }
    let now = |table: &HashMap<u64, Vec<Option<usize>>>, id: u64, k: usize| table.get(&id).map_or(Some(k), |t| t.get(k).copied().flatten());
    g.connect_all(file.wires.iter().filter_map(|w| Some(Wire { port: now(&ports, w.to, w.port)?, out: now(&outs, w.from, w.out)?, ..*w })).collect());
    if file.version >= 11 {
        super::before::renew(&mut g);
    }
    g
}

/// A workflow file's nodes, wires, packs and groups with nothing loaded, and the picture and the mask each Load Image reads (`mirror::adopt`).
#[cfg(feature = "web")]
#[allow(clippy::type_complexity)]
pub(super) fn nodes_of(bytes: &[u8], instance: u64, tab: u64) -> Result<(Graph, Vec<(u64, String, Option<String>)>), String> {
    let file: FileGraph = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
    if file.version != VERSION {
        return Err(format!("a workflow of version {}, not {VERSION}: the page is another version's, load it again", file.version));
    }
    let mut layouts: HashMap<u64, Vec<LayoutBox>> = file.nodes.iter().filter(|n| !n.layout.is_empty()).map(|n| (n.id, n.layout.clone())).collect();
    let mut masks: HashMap<u64, (String, Option<String>)> = file.nodes.iter().filter_map(|n| n.images.first().map(|i| (n.id, (i.file.clone(), i.mask.clone())))).collect();
    let groups = file.groups.clone();
    let mut g = seen(file, instance, tab);
    g.groups = groups;
    let mut loads = Vec::new();
    for n in &mut g.nodes {
        n.layout = layouts.remove(&n.id).unwrap_or_default();
        if n.op == Op::LoadImage {
            let wanted = n.input_file();
            let mask = masks.remove(&n.id).filter(|(f, _)| *f == wanted).and_then(|(_, m)| m);
            loads.push((n.id, wanted, mask));
        }
    }
    Ok((g, loads))
}

/// Writes the tab in view (in the background): a change of the user's, a step to undo.
pub fn save(app: &App) {
    app.graph.history.changed(true);
    write(app);
}

/// Writes the tab in view after a change the app made itself (part of the step it follows, see `history`).
pub fn save_auto(app: &App) {
    app.graph.history.changed(false);
    write(app);
}

fn write(app: &App) {
    if app.demo || app.guest || !app.graph.loaded || app.graph.fresh {
        return;
    }
    let Some((bytes, masks)) = file_bytes(app, true) else { return };
    crate::app::write_later(tab_path(&app.data_dir, app.graph.instance, app.graph.tab), bytes, masks);
}

/// The tab in view as a file (with what it showed, or without: a saved workflow), and the painted masks it needs
/// that are not in the inputs folder yet.
pub(super) fn file_bytes(app: &App, shown: bool) -> Option<(Vec<u8>, Vec<(PathBuf, Vec<u8>)>)> {
    let (file, masks) = file_graph(app, shown);
    Some((serde_json::to_vec_pretty(&file).ok()?, masks))
}

fn file_graph(app: &App, shown: bool) -> (FileGraph, Vec<(PathBuf, Vec<u8>)>) {
    let g = &app.graph;
    let mut masks: Vec<(PathBuf, Vec<u8>)> = Vec::new();
    let nodes = g.nodes.iter().map(|n| file_node(app, n, &mut masks)).map(|n| if shown { n } else { FileNode { shown: Vec::new(), texts: Vec::new(), ..n } }).collect();
    // (the workflow's own view, also while a pack is open)
    let (pan, zoom) = g.views.first().map_or((g.pan, g.zoom), |v| (v.1, v.2));
    let file = FileGraph { version: VERSION, nodes, wires: g.wires.clone(), pan, zoom, batch: g.batch, packs: g.packs.clone(), groups: g.groups.clone(), solid: before::solid::there() };
    (file, masks)
}

/// The workflow of the tab in view as the files made in it remember it (nothing of keys, nor which one a node uses). `None`: the backend was
/// started without.
pub fn origin_of(app: &App) -> Option<std::sync::Arc<str>> {
    if app.demo || app.conn.info["metadata"] == false {
        return None;
    }
    let (mut file, _) = file_graph(app, false);
    for n in &mut file.nodes {
        n.params.remove(n_api::KEY);
    }
    Some(crate::origin::text_of(&serde_json::to_value(&file).ok()?).into())
}

/// Puts a library in use, and every open tab's nodes are read anew as it has them. A run under way ends; what was made is made again.
pub fn renewed(app: &mut App, l: &'static library::Library) {
    // (a saved workflow that nobody changed is as it was saved, with whatever its nodes have now)
    let as_saved: Vec<u64> = app.current().into_iter().flat_map(|i| &i.tabs).filter(|t| !t.saved.is_empty() && !crate::library::changed(app, t)).map(|t| t.id).collect();
    let tabs: Vec<u64> = std::iter::once(&app.graph).chain(app.parked.values()).filter(|g| g.tab != 0 && !g.fresh).map(|g| g.tab).collect();
    let files: Vec<_> = tabs
        .into_iter()
        .filter_map(|t| {
            app.in_tab(t, |app| {
                close_editor(app);
                // (a page's runs are the server's)
                if !cfg!(target_family = "wasm") {
                    stop(app);
                }
                let (file, masks) = file_graph(app, true);
                for (path, bytes) in masks {
                    let _ = std::fs::write(path, bytes);
                }
                for n in std::mem::take(&mut app.graph.nodes) {
                    release_node(app, n);
                }
                (t, app.graph.instance, file)
            })
        })
        .collect();
    library::activate(l);
    for (tab, instance, file) in files {
        let g = of_file(app, instance, tab, file);
        if as_saved.contains(&tab)
            && let Some(t) = app.instance_mut(instance).and_then(|i| i.tabs.iter_mut().find(|t| t.id == tab))
        {
            t.saved_mark = g.history.mark();
        }
        if app.graph.tab == tab {
            app.graph = g;
        } else {
            app.parked.insert(tab, g);
        }
    }
    repaint();
}

/// The tab in view as a saved workflow's file (what it made left out), and the masks to write with it.
pub fn workflow_bytes(app: &App) -> Option<(Vec<u8>, Vec<(PathBuf, Vec<u8>)>)> {
    file_bytes(app, false)
}

/// Whether bytes are a workflow file of this app's.
pub fn is_workflow(bytes: &[u8]) -> bool {
    serde_json::from_slice::<FileGraph>(bytes).is_ok_and(|f| f.version >= 3)
}

/// The outline of a workflow file (`None`: no such file, a tab not opened yet, which starts with what a new one has).
pub fn outline_of(app: &App, bytes: Option<&[u8]>) -> Vec<Rect> {
    let Some(file) = bytes.and_then(|b| serde_json::from_slice::<FileGraph>(b).ok()).or_else(starter) else { return Vec::new() };
    let mut g = seen(file, 0, 0);
    super::follow::look_at(app, &mut g);
    g.outline().into_iter().map(|(_, r)| r).collect()
}

/// Moves a closed tab's file aside (`.closed/`), where reopening finds it.
pub fn trash_tab_file(data_dir: &Path, instance: u64, tab: u64) {
    crate::app::move_later(tab_path(data_dir, instance, tab), closed_path(data_dir, instance, tab));
}

/// A tab's file, gone for good (its instance was deleted).
pub fn delete_tab_file(data_dir: &Path, instance: u64, tab: u64) {
    let _ = std::fs::remove_file(tab_path(data_dir, instance, tab));
}

/// How a node of an older file comes in: its kind, settings to add, where its old inputs go (`None`: where they
/// were; an entry `None`: nowhere).
struct Migrated {
    op: Op,
    extra: Params,
    ports: Option<Vec<Option<usize>>>,
}

/// A node of a file of `version` (before 4) as it is now (`None`: gone).
fn migrate(key: &str, p: &Params, version: u32) -> Option<Migrated> {
    let s = |k: &str| p.get(k).map(form::num_text).unwrap_or_default();
    let mut extra = Params::new();
    let mut ports = None;
    let op = match key {
        // (version 2)
        "load-image" | "load-images" => Op::LoadImage,
        "save-image" => Op::Save,
        "preview-image" => Op::Preview,
        // (version 3)
        "load-videos" => Op::LoadVideo,
        "output" if p.get("save").and_then(Value::as_bool).unwrap_or(false) => {
            ports = Some(vec![Some(0), None, Some(1), Some(2)]);
            Op::Save
        }
        "output" => Op::Preview,
        "transform" => match s("mode").as_str() {
            "按系数缩放" => Op::ScaleBy,
            "按总像素" => Op::ScalePixels,
            "最长边" => Op::ScaleSide,
            "裁剪" => Op::Crop,
            "扩边" => Op::Pad,
            _ => Op::Scale,
        },
        "composite" if s("mode") == "贴上" => Op::Composite,
        "composite" => Op::Blend,
        "mask" => match s("source").as_str() {
            "纯色" => {
                ports = Some(vec![None, None, None]);
                Op::SolidMask
            }
            "输入遮罩" | "" => match s("combine").as_str() {
                "" | "不合并" => {
                    ports = Some(vec![Some(0), None, None]);
                    Op::MaskAdjust
                }
                c => {
                    extra.insert("operation".into(), json!(c));
                    ports = Some(vec![Some(0), None, Some(1)]);
                    Op::MaskCombine
                }
            },
            channel => {
                extra.insert("channel".into(), json!(if channel == "图像亮度" { "亮度" } else { channel }));
                ports = Some(vec![None, Some(0), None]);
                Op::ImageToMask
            }
        },
        "video-frames" => {
            let (start, every, max) = match s("mode").as_str() {
                "最后一帧" => (-1.0, 1.0, 1.0),
                "每隔 N 帧" => (0.0, p.get("every").and_then(Value::as_f64).unwrap_or(24.0), p.get("max").and_then(Value::as_f64).unwrap_or(16.0)),
                _ => (0.0, 1.0, 1.0),
            };
            extra.extend([("start".to_owned(), json!(start)), ("every".to_owned(), json!(every)), ("max".to_owned(), json!(max))]);
            Op::VideoFrames
        }
        "control-map" => return None,
        k if version < 3 && k == "output" => Op::Preview,
        // (as far as anything is known of it: the library's, one of before, or one the library in use does not have)
        k => Some(Op::named(k)).filter(|op| op_of(k).is_some() || before::is(*op) || before::then::def_of(k).is_some())?,
    };
    Some(Migrated { op, extra, ports })
}

/// Wires what a decoder of before had into the one it is now: its latent, its VAE and its audio VAE (where that has no input: into the VAE's while nothing else is
/// there), and what its video went to.
fn decode_now(g: &mut Graph, id: u64, latent: Option<(u64, usize)>, vae: Option<(u64, usize)>, audio: Option<(u64, usize)>, video: Vec<(u64, usize)>) {
    let Some(op) = g.node(id).map(|n| n.op) else { return };
    let own = super::port(op, "audio_vae");
    let vae = if own.is_some() { vae } else { vae.or(audio) };
    for (from, p) in [(latent, super::port(op, "latent")), (vae, super::port(op, "vae")), (audio, own)] {
        if let (Some((f, o)), Some(p)) = (from, p) {
            let _ = g.connect(f, o, id, p);
        }
    }
    if let Some(out) = output_called(op, "video") {
        for (to, p) in video {
            let _ = g.connect(id, out, to, p);
        }
    }
}

/// Where a version-3 encoder's input goes: reference → image_1 (image_2 when start image is wired too), start image → image_1;
/// Mask, colour map and depth map nowhere.
fn encoder_port(port: usize, init_wired: bool) -> Option<usize> {
    match port {
        2 => Some(if init_wired { old_enc::IMAGE + 1 } else { old_enc::IMAGE }),
        3 => Some(old_enc::IMAGE),
        4..=6 => None,
        p => Some(p),
    }
}

#[cfg(test)]
thread_local! {
    /// Whether tabs wait for a library in this test, as they do in the app.
    pub static WAITS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether the library in use is the instance's own (as it last was).
fn library_known(app: &App, instance: u64) -> bool {
    #[cfg(test)]
    if !WAITS.get() {
        return true;
    }
    app.demo || app.instance(instance).is_some_and(|i| !i.nodes.is_empty())
}

/// Reads a tab's workflow from its own path. Pictures
/// load in the background, into this tab wherever it is by then.
pub fn load_tab(app: &mut App, instance: u64, tab: u64) -> Graph {
    if !library_known(app, instance) {
        return Graph { fresh: true, ..Graph::new(tab, instance) };
    }
    let path = tab_path(&app.data_dir, instance, tab);
    let read = |p: &Path| std::fs::read(p).ok().and_then(|b| serde_json::from_slice::<FileGraph>(&b).ok());
    let file = read(&path);
    // (one that cannot be read is put aside: the tab writes another in its place)
    let aside = path.with_extension("unreadable.json");
    let broken = file.is_none() && path.exists() && std::fs::rename(&path, &aside).is_ok();
    // (a new tab: what the library starts with, where it has something)
    let mut g = match file.or_else(|| starter().filter(|_| !broken)) {
        Some(file) => of_file(app, instance, tab, file),
        None => Graph::new(tab, instance),
    };
    if broken {
        g.note = Some(format!("这个工作流文件读不了，原样留在 {}", aside.display()));
    }
    g
}

/// Reads the tabs that waited for their instance's library.
pub fn start_fresh(app: &mut App) {
    let fresh: Vec<u64> = std::iter::once(&app.graph).chain(app.parked.values()).filter(|g| g.fresh).map(|g| g.tab).collect();
    for tab in fresh {
        app.in_tab(tab, |app| {
            let g = load_tab(app, app.graph.instance, tab);
            // (what was put into it meanwhile stays, where there was nothing)
            if app.graph.nodes.is_empty() && app.graph.packs.is_empty() || !g.nodes.is_empty() {
                app.graph = g;
            }
            app.graph.fresh = false;
        });
    }
}

/// A tab's graph from a file.
fn of_file(app: &mut App, instance: u64, tab: u64, mut file: FileGraph) -> Graph {
    lead_wires(&mut file.nodes, &mut file.wires, file.version);
    let mut g = Graph::new(tab, instance);
    let old = file.version < 3;
    let version = file.version;
    g.pan = file.pan;
    g.zoom = if file.zoom > 0.05 { file.zoom } else { 1.0 };
    g.batch = file.batch.max(1);
    let inputs = app.inputs_dir();
    let mut ports: HashMap<u64, Vec<Option<usize>>> = HashMap::new();
    let mut outs_now: HashMap<u64, Vec<Option<usize>>> = HashMap::new();
    let mut shift: HashMap<u64, i64> = HashMap::new();
    let mut v3_encoders: HashSet<u64> = HashSet::new();
    let mut olds = Vec::new();
    let mut numbered: HashSet<u64> = HashSet::new();
    let told: HashSet<u64> = file.nodes.iter().filter(|f| before::made::told(Op::named(&f.op))).map(|f| f.id).collect();
    let had: HashMap<u64, HashSet<String>> = file.nodes.iter().map(|f| (f.id, f.params.keys().cloned().collect())).collect();
    for mut f in file.nodes {
        let old_page = old_gen_page(&f.op);
        // (version 2's generation nodes had a model input first)
        let (op, extra) = if old_page.is_some() {
            shift.insert(f.id, if old { -1 } else { 0 });
            (Op::OldDecode, Params::new())
        } else if version < 4 {
            let Some(m) = migrate(&f.op, &f.params, version) else {
                continue;
            };
            if let Some(p) = m.ports {
                ports.insert(f.id, p);
            }
            if m.op == Op::OldEncode && version == 3 {
                v3_encoders.insert(f.id);
            }
            tell_names(&mut f, m.op, &file.wires);
            (m.op, m.extra)
        } else {
            (kind_in_file(&mut f, &file.wires, &file.packs), Params::new())
        };
        if g.node(f.id).is_some() {
            continue;
        }
        if let Some(p) = ports_now(&f, op) {
            ports.entry(f.id).or_insert(p);
        }
        if f.numbered {
            numbered.insert(f.id);
        }
        if let Some(o) = outs_of(&f, op) {
            outs_now.insert(f.id, o);
        }
        if let Some(page) = old_page {
            olds.push(OldGen { id: f.id, page, x: f.x, y: f.y, params: f.params.clone() });
        }
        let mut n = before::line::unsaid(Node::new(f.id, op, f.x, f.y));
        n.from = f.from();
        (n.w, n.h, n.title, n.layout, n.pack, n.collapsed, n.bypassed) = (f.w, f.h, f.title, f.layout, f.pack, f.collapsed, f.bypassed);
        if def(op).preview {
            n.texts = f.texts;
        } else if version < 11 && !def(op).widgets.iter().any(|w| matches!(w, W::Text { multiline: true, .. })) {
            // (made taller for the pictures it showed)
            n.h = 0.0;
        }
        // (widgets added since keep their defaults; ones gone are dropped)
        let keys = kept_keys(op, version);
        // (one that is not there has the values the file tells and no others)
        if def(op).lost.is_some() && !before::is(op) {
            n.params.clear();
        }
        n.params.extend(f.params.into_iter().filter(|(k, _)| keys.contains(k.as_str()) || def(op).lost.is_some() && !before::is(op)));
        n.params.extend(extra);
        // (Auto is gone: the model's family, worked out when the graph is next looked at)
        if op == Op::OldEncode && mode_family(&n.text("mode")).is_empty() {
            n.params.remove("mode");
        }
        // (a loader of before kept files anywhere: its first comes into the inputs folder)
        if let (Some(k), Some(v)) = (loader_key(op), f.videos.first())
            && op != Op::LoadImage
        {
            match super::import_file(&inputs, &v.path) {
                Ok(file) => {
                    n.params.insert(k.into(), json!(file));
                }
                Err(e) => app.graph.note = Some(format!("{}：{e}", v.path.display())),
            }
        }
        g.next = g.next.max(f.id);
        let id = f.id;
        // the picture (a loader of before kept several: the first)
        let mut images: Vec<FileImage> = f.images;
        if let Some(source) = f.source {
            images.push(FileImage { file: source.clone(), name: source, mask: f.mask });
        }
        let first = images.into_iter().next().filter(|i| !i.file.is_empty());
        if op == Op::LoadImage
            && n.input_file().is_empty()
            && let Some(first) = &first
        {
            n.params.insert("image".into(), json!(first.file));
        }
        let wanted = n.input_file();
        // (the mask was painted on that file)
        let mask = first.filter(|i| i.file == wanted).and_then(|i| i.mask).map(|m| inputs.join(crate::app::safe_name(&m)));
        n.reading = op == Op::LoadImage && !wanted.is_empty();
        let reading = n.reading;
        g.nodes.push(n);
        if reading {
            let path = input_path(app, &wanted);
            app.spawn(move |task| {
                let read = std::fs::read(&path).ok().and_then(|bytes| Some((pics::texture(&bytes, pics::FULL).ok()?, bytes)));
                let mask = mask.filter(|_| read.is_some()).and_then(|p| std::fs::read(p).ok()).and_then(|b| image::load_from_memory(&b).ok()).map(|i| i.to_luma8());
                task.post(move |app| {
                    app.in_tab(tab, move |app| {
                        if let Some(((pic, natural), bytes)) = read {
                            match app.graph.node_mut(id).filter(|n| n.input_file() == wanted) {
                                Some(n) => {
                                    let mask = mask.map(|m| {
                                        let (w, h) = m.dimensions();
                                        Paint::new(w, h, m.into_raw(), Some(pic))
                                    });
                                    n.images = vec![Loaded { input: InImage::new(wanted.clone(), Arc::new(bytes), natural, Some(pic)), file: wanted, mask }];
                                    repaint();
                                }
                                None => pic.release(),
                            }
                        }
                        super::run::read_in(app, id);
                    });
                });
            });
        }
        // (what a node made showed on it before)
        let shown: Vec<PathBuf> = if def(op).preview { f.shown } else { Vec::new() };
        if !shown.is_empty() {
            app.spawn(move |task| {
                for path in shown {
                    // (what is drawn from its file wherever it is shown)
                    if let Some(ty) = crate::outputs::played(&path).filter(|t| *t == Ty::Audio).or_else(|| crate::outputs::kind_of_file(&path)) {
                        if path.is_file() {
                            task.post(move |app| {
                                app.in_tab(tab, move |app| {
                                    let job = super::run::file_job(app, ty, path);
                                    match app.graph.node_mut(id) {
                                        Some(n) => n.shown.push(job),
                                        None => release_shown(app, Some(job)),
                                    }
                                    repaint();
                                });
                            });
                        }
                        continue;
                    }
                    let Ok(bytes) = std::fs::read(&path) else {
                        continue;
                    };
                    let video = crate::outputs::plays(&path);
                    let made = if video { None } else { pics::texture(&bytes, pics::FULL).ok() };
                    if !video && made.is_none() {
                        continue;
                    }
                    task.post(move |app| {
                        app.in_tab(tab, move |app| {
                            let job = app.next_key();
                            let (image, natural) = match made {
                                Some((pic, natural)) => (Some(pic), Some(natural)),
                                None => (None, None),
                            };
                            app.jobs.insert(job, crate::app::Job { state: "done".into(), image, natural, video, bytes: Some(Arc::new(bytes)), file: Some(path), ..crate::app::Job::default() });
                            match app.graph.node_mut(id) {
                                Some(n) => n.shown.push(job),
                                None => release_shown(app, Some(job)),
                            }
                            repaint();
                        });
                    });
                }
            });
        }
    }
    upgrade_v9(&mut g, version, &file.wires);
    let (ins, outs) = expand_old(&mut g, olds);
    let init_wired: HashSet<u64> = file.wires.iter().filter(|w| v3_encoders.contains(&w.to) && w.port == 3).map(|w| w.to).collect();
    let mut resolved = Vec::new();
    for w in file.wires {
        let port = if v3_encoders.contains(&w.to) {
            encoder_port(w.port, init_wired.contains(&w.to))
        } else if let Some(table) = ports.get(&w.to) {
            table.get(w.port).copied().flatten()
        } else {
            usize::try_from(w.port as i64 + shift.get(&w.to).copied().unwrap_or(0)).ok()
        };
        let Some(port) = port else { continue };
        let (to, port) = ins.get(&(w.to, port)).copied().unwrap_or((w.to, port));
        let out = match outs_now.get(&w.from) {
            Some(table) => {
                let Some(o) = table.get(w.out).copied().flatten() else { continue };
                o
            }
            None => outs.get(&(w.from, w.out)).copied().unwrap_or(w.out),
        };
        resolved.push((w.from, out, to, port));
    }
    // (Preview had an input per kind: the first of them wired is its one input)
    let previews: HashSet<u64> = g.nodes.iter().filter(|n| n.op == Op::Preview).map(|n| n.id).collect();
    let mut first: HashMap<u64, usize> = HashMap::new();
    for &(_, _, to, port) in resolved.iter().filter(|r| previews.contains(&r.2)) {
        let p = first.entry(to).or_insert(port);
        *p = (*p).min(port);
    }
    // (VAE Decode's audio VAE had a number, no name, in files of long ago. Where the library has no node with such an input it goes into the VAE's, unless a VAE is there)
    let decoders: HashSet<u64> = g.nodes.iter().filter(|n| n.op == Op::VaeDecode && numbered.contains(&n.id)).map(|n| n.id).collect();
    let vae_wired: HashSet<u64> = resolved.iter().filter(|r| decoders.contains(&r.2) && r.3 == dec::vae()).map(|r| r.2).collect();
    let mut wires = Vec::new();
    for (from, out, to, port) in resolved {
        let port = match first.get(&to) {
            Some(&p) if p == port => 0,
            Some(_) => continue,
            None if decoders.contains(&to) && port == OLD_AUDIO_VAE && vae_wired.contains(&to) => continue,
            None if decoders.contains(&to) && port == OLD_AUDIO_VAE => dec::vae(),
            None => port,
        };
        wires.push(Wire { from, out, to, port });
    }
    g.connect_all(wires);
    let models = app.conn.models.clone();
    upgrade_old(&mut g, &|dit: &str| conn::model_entry(&models, "diffusion_models", dit).and_then(|m| m["family"].as_str()).unwrap_or("").to_owned());
    upgrade_v5(&mut g, version);
    upgrade_v6(&mut g, version);
    upgrade_v7(&mut g, version);
    upgrade_v8(&mut g, version);
    // packs and groups (a node in a pack that is not there is in none)
    g.packs = file.packs;
    for p in &mut g.packs {
        p.ins = p.ins.iter().filter_map(|&(n, s)| Some((n, ports.get(&n).map_or(Some(s), |t| t.get(s).copied().flatten())?))).collect();
        p.outs = p.outs.iter().filter_map(|&(n, s)| Some((n, outs_now.get(&n).map_or(Some(s), |t| t.get(s).copied().flatten())?))).collect();
    }
    g.groups = file.groups;
    let packs: HashSet<u64> = g.packs.iter().map(|p| p.id).collect();
    for n in g.nodes.iter_mut().filter(|n| n.pack != 0 && !packs.contains(&n.pack)) {
        n.pack = 0;
    }
    for p in g.packs.iter_mut().filter(|p| p.parent != 0 && !packs.contains(&p.parent)) {
        p.parent = 0;
    }
    for q in g.groups.iter_mut().filter(|q| q.parent != 0 && !packs.contains(&q.parent)) {
        q.parent = 0;
    }
    super::before::renew(&mut g);
    if !file.solid {
        before::solid::renew(&mut g);
    }
    before::made::settle(&mut g, &|id| !told.contains(&id), &|dit| family_of_file(&models, dit));
    let turned: Vec<u64> = g.nodes.iter().filter(|n| before::made::told(n.op) && !told.contains(&n.id)).map(|n| n.id).collect();
    before::made::first_frames(&mut g, &turned, &|dit| begins_with_a_frame(&models, dit));
    before::made::with_sound(&mut g, &turned, &|f| is_audio_vae(&models, f));
    g.sync_wired();
    // (what a file of before has is somebody's, not what its nodes were given by themselves)
    for n in g.nodes.iter_mut().filter(|n| super::own::has(n.op)) {
        let has = |k: &str| had.get(&n.id).is_some_and(|h| h.contains(k));
        let (says, unset) = (has(super::own::KEY), super::own::unset(n.op, has));
        super::own::of_a_file(n, says, &unset);
    }
    g.prune();
    super::history::start(&mut g);
    g
}

/// Version 5 → 6: Sampler's count becomes its Empty Latent's batch; control after generate the seed's randomize (randomize stays, the rest are a
/// fixed seed); numbers left Default (empty) take the node's value; Vidu S3's duration
/// left empty was the whole speech.
pub(super) fn upgrade_v5(g: &mut Graph, version: u32) {
    if version >= 6 {
        return;
    }
    let ids: Vec<u64> = g.nodes.iter().map(|n| n.id).collect();
    for id in ids {
        let Some(n) = g.node(id) else { continue };
        let op = n.op;
        let count = n.params.get("count").and_then(Value::as_f64).unwrap_or(1.0);
        if op == Op::Sample && count > 1.0 {
            let lat = g.wires.iter().filter(|w| w.to == id).map(|w| w.from).find(|f| g.node(*f).is_some_and(|m| m.op == Op::EmptyLatent));
            if let Some(m) = lat.and_then(|l| g.node_mut(l)) {
                let b = m.params.get("batch_size").and_then(Value::as_f64).unwrap_or(1.0);
                m.params.insert("batch_size".into(), json!(b.max(count).min(64.0)));
            }
        }
        let Some(n) = g.node_mut(id) else { continue };
        n.params.remove("count");
        if op == Op::VideoVidu {
            let whole = !n.params.get("seconds").is_some_and(Value::is_number);
            n.params.insert("whole".into(), json!(whole));
        }
        if n.params.contains_key(SEED_CONTROL) {
            let random = n.text(SEED_CONTROL) == SEED_RANDOM;
            n.params.insert(SEED_CONTROL.into(), json!(if random { SEED_RANDOM } else { SEED_FIXED }));
        }
        for w in &def(op).widgets {
            match *w {
                W::Int { key, def, .. } | W::Float { key, def, .. } => {
                    if n.params.get(key).is_some_and(Value::is_null) {
                        n.params.insert(key.into(), json!(def));
                    }
                }
                W::Combo { key, .. } => {
                    if let Some(d) = combo_default_of(key)
                        && matches!(n.text(key).as_str(), "" | "默认")
                    {
                        n.params.insert(key.into(), json!(d));
                    }
                }
                _ => {}
            }
        }
    }
}

/// Version 6 → 7: a loader's precision goes to the nodes that run what it loads (also past a Switch or a list), each
/// its own stages; one into Vidu S3's refiner input is the refiner's.
pub(super) fn upgrade_v6(g: &mut Graph, version: u32) {
    if version >= 7 {
        return;
    }
    let mut loaders = Vec::new();
    for n in g.nodes.iter_mut().filter(|n| matches!(n.op, Op::LoadModel | Op::LoadTe | Op::LoadVae)) {
        if let Some(Value::Object(p)) = n.params.remove("precision") {
            loaders.push((n.id, p));
        }
    }
    for (id, precision) in loaders {
        for (to, port) in fed_by(g, id) {
            let Some(n) = g.node_mut(to) else { continue };
            let Some((_, stages)) = precision_stages(n.op) else { continue };
            let refiner = def(n.op).inputs.get(port).is_some_and(|s| s.key == "refiner");
            let mut p = n.params.get("precision").and_then(Value::as_object).cloned().unwrap_or_default();
            for (k, v) in &precision {
                let k = match k.strip_prefix("dit.") {
                    Some(part) if refiner => format!("refiner.{part}"),
                    _ => k.clone(),
                };
                if stages.contains(&k.split('.').next().unwrap_or(&k)) {
                    p.entry(k).or_insert_with(|| v.clone());
                }
            }
            if !p.is_empty() {
                n.params.insert("precision".into(), Value::Object(p));
            }
        }
    }
}

/// The backend's nodes a loader feeds and the inputs it goes into, also past a Switch or a list.
fn fed_by(g: &Graph, id: u64) -> Vec<(u64, usize)> {
    let (mut from, mut seen, mut fed) = (vec![id], HashSet::from([id]), Vec::new());
    while let Some(f) = from.pop() {
        for w in g.wires.iter().filter(|w| w.from == f) {
            match g.node(w.to) {
                // (what a switch hands on is of any kind)
                Some(n) if def(n.op).inputs.get(w.port).is_some_and(|s| matches!(s.ty, Ty::Held(_))) => fed.push((w.to, w.port)),
                Some(_) if seen.insert(w.to) => from.push(w.to),
                _ => {}
            }
        }
    }
    fed
}

/// Version 8 → 9: a Sampler's scheduler named by its family (or left Default) is the official one.
/// Version 9 → 10: an LLM service names its model itself (the choice of the Load Text Encoder wired to it, also past
/// a Switch) and is on a gateway: one for the tab's services, at the port one of them had (else 8000).
pub(super) fn upgrade_v9(g: &mut Graph, version: u32, wires: &[Wire]) {
    if version >= 10 {
        return;
    }
    let services: Vec<u64> = g.nodes.iter().filter(|n| n.op == Op::LlmServe).map(|n| n.id).collect();
    if services.is_empty() {
        return;
    }
    for &id in &services {
        // (none wired: the first there is)
        if let Some(n) = g.node_mut(id) {
            n.params.entry("model".into()).or_insert_with(|| json!(""));
        }
        let mut seen = HashSet::new();
        let mut from: Vec<u64> = wires.iter().filter(|w| w.to == id && w.port == 0).map(|w| w.from).collect();
        let mut model = None;
        while let Some(f) = from.pop() {
            if !seen.insert(f) {
                continue;
            }
            if let Some(n) = g.node(f).filter(|n| n.op == Op::LoadTe) {
                model = Some(n.text("te"));
                break;
            }
            from.extend(wires.iter().filter(|w| w.to == f).map(|w| w.from));
        }
        if let (Some(m), Some(n)) = (model, g.node_mut(id)) {
            n.params.insert("model".into(), json!(m));
        }
    }
    let port = services.iter().filter_map(|id| g.node(*id)).find(|n| n.flag("expose")).and_then(|n| n.num("port")).unwrap_or(8000.0);
    let (x, y) = services.iter().filter_map(|id| g.node(*id)).fold((f32::MAX, f32::MAX), |a, n| (a.0.min(n.x), a.1.min(n.y)));
    let gw = g.add(Op::Gateway, x - 340.0, y);
    if let Some(n) = g.node_mut(gw) {
        n.params.insert("port".into(), json!(port));
    }
    for id in services {
        if let Some(n) = g.node_mut(id) {
            n.params.remove("expose");
            n.params.remove("port");
        }
        let _ = g.connect(gw, 0, id, 0);
    }
}

pub(super) fn upgrade_v8(g: &mut Graph, version: u32) {
    if version >= 9 {
        return;
    }
    for n in g.nodes.iter_mut().filter(|n| n.op == Op::Sample) {
        let s = scheduler_of(&n.text("scheduler")).to_owned();
        n.params.insert("scheduler".into(), json!(s));
    }
}

/// Version 7 → 8: a Load Model's lossy acceleration goes to the samplers it feeds (two models into one through a
/// Switch: the first's); a text generation's thinking, on or off, is its effort.
pub(super) fn upgrade_v7(g: &mut Graph, version: u32) {
    if version >= 8 {
        return;
    }
    let mut loaders = Vec::new();
    for n in &mut g.nodes {
        match n.op {
            Op::LoadModel => {
                let accel: Vec<(&str, Value)> = ACCEL.into_iter().filter_map(|k| n.params.remove(k).map(|v| (k, v))).collect();
                if !accel.is_empty() {
                    loaders.push((n.id, accel));
                }
            }
            Op::TextGen => {
                if let Some(v) = n.params.remove("thinking") {
                    n.params.insert("effort".into(), json!(if v.as_bool() == Some(false) { "关" } else { "高" }));
                }
            }
            _ => {}
        }
    }
    let mut given = HashSet::new();
    for (id, accel) in loaders {
        for (to, _) in fed_by(g, id) {
            if let Some(n) = g.node_mut(to).filter(|n| n.op == Op::Sample)
                && given.insert(to)
            {
                n.params.extend(accel.iter().map(|(k, v)| ((*k).to_owned(), v.clone())));
            }
        }
    }
}

// ---------------------------------------------------------------- the generation chain

/// A generation chain's nodes.
pub struct Chain {
    pub model: u64,
    pub te: u64,
    pub vae: u64,
    /// the audio VAE's loader, where the family's videos have a sound
    #[cfg_attr(not(test), allow(dead_code))]
    pub audio_vae: Option<u64>,
    pub enc: u64,
    pub lat: u64,
    pub smp: u64,
    pub dec: u64,
}

/// How far right of its start a chain's decoder is (what a migrated generation node makes room for).
const CHAIN_W: f32 = 1060.0;

/// Adds a generation chain of a family at (x, y), wired: Load Model → Sampler, Load Text Encoder → the family's encoder →
/// Sampler → VAE Decode, Empty Latent → Sampler, Load VAE → VAE Decode (and the encoder, for its pictures).
pub fn add_chain(g: &mut Graph, x: f32, y: f32, family: &str) -> Chain {
    let has = |fact: &str| library::active().families[family][fact] == true;
    let model = g.add(Op::LoadModel, x, y);
    let te = g.add(Op::LoadTe, x, y + 210.0);
    let vae = g.add(Op::LoadVae, x, y + 340.0);
    let audio_vae = has("audio_vae").then(|| g.add(Op::LoadVae, x, y + 470.0));
    let enc = g.add(before::made::encoder(family), x + 340.0, y);
    if let Some(n) = g.node_mut(enc) {
        n.params.insert(FAM_KEY.into(), json!(family));
    }
    // (an encoder for videos has more inputs)
    let lat = g.add(Op::EmptyLatent, x + 340.0, y + if audio_vae.is_some() { 560.0 } else { 420.0 });
    let smp = g.add(Op::Sample, x + 720.0, y);
    let dec = g.add(before::made::decoder(family), x + CHAIN_W, y);
    let mut wire = |from: u64, out: usize, to: u64, key: &str| {
        if let Some(p) = g.node(to).and_then(|n| port(n.op, key)) {
            let _ = g.connect(from, out, to, p);
        }
    };
    wire(model, 0, smp, "model");
    wire(te, 0, enc, "te");
    if has("encoder_vae") {
        wire(vae, 0, enc, "vae");
    }
    wire(enc, 0, smp, "positive");
    if has("negative") {
        wire(enc, 1, smp, "negative");
    }
    wire(lat, 0, smp, "latent");
    wire(smp, 0, dec, "latent");
    wire(vae, 0, dec, "vae");
    if let Some(a) = audio_vae {
        wire(a, 0, enc, "audio_vae");
        wire(a, 0, dec, "audio_vae");
    }
    Chain { model, te, vae, audio_vae, enc, lat, smp, dec }
}

/// An old chain (old encoder and decoder, which [`upgrade_old`] turns into today's): what a generation node of before
/// becomes first. `dec`: an existing decoder to end it with (moved into place), else a new one.
struct OldChain {
    model: u64,
    te: u64,
    vae: u64,
    enc: u64,
    smp: u64,
}

fn add_old_chain(g: &mut Graph, x: f32, y: f32, dec: u64) -> OldChain {
    let model = g.add(Op::LoadModel, x, y);
    let te = g.add(Op::LoadTe, x, y + 210.0);
    let vae = g.add(Op::LoadVae, x, y + 340.0);
    for id in [model, te, vae] {
        let i = g.nodes.iter().position(|n| n.id == id).expect("it was just put in");
        let n = g.nodes.remove(i);
        g.nodes.insert(i, before::line::unsaid(n));
    }
    let enc = g.add(Op::OldEncode, x + 340.0, y);
    let smp = g.add(Op::Sample, x + 720.0, y);
    if let Some(n) = g.node_mut(dec) {
        (n.x, n.y) = (x + CHAIN_W, y);
    }
    for (from, out, to, port) in
        [(model, 0, smp, smp::model()), (te, 0, enc, old_enc::CLIP), (vae, 0, enc, old_enc::VAE), (enc, 0, smp, smp::pos()), (enc, 1, smp, smp::neg()), (enc, 2, smp, smp::latent()), (smp, 0, dec, old_dec::LATENT), (vae, 0, dec, old_dec::VAE)]
    {
        let _ = g.connect(from, out, to, port);
    }
    OldChain { model, te, vae, enc, smp }
}

/// The Mode an old encoder named a family by.
fn mode_label(family: &str) -> &'static str {
    FAMILIES.iter().find(|(k, _)| *k == family).map(|(_, l)| *l).unwrap_or("")
}

/// A family from a model's file name, when the model lists are not read yet.
fn family_by_name(dit: &str) -> &'static str {
    let d = dit.to_lowercase();
    [("moss", "moss"), ("krea", "krea"), ("anima", "anima"), ("ideogram", "ideogram"), ("imagesr", "ksr"), ("kandinsky", "ksr"), ("h3", "h3"), ("z_image", "zimage"), ("z-image", "zimage"), ("ltx-2.5", "ltx25"), ("qwen", "qwen")].iter().find(|(k, _)| d.contains(k)).map(|(_, f)| *f).unwrap_or("")
}

/// A node of today in place of an old one: same id, place and title, the settings it still has.
fn replace_op(g: &mut Graph, id: u64, op: Op, extra: &[(&str, Value)]) {
    let Some(i) = g.nodes.iter().position(|n| n.id == id) else { return };
    let old = &g.nodes[i];
    let mut n = before::line::unsaid(Node::new(id, op, old.x, old.y));
    n.title = old.title.clone();
    let keys: HashSet<&str> = def(op).widgets.iter().map(W::key).collect();
    for (k, v) in &old.params {
        if keys.contains(k.as_str()) {
            n.params.insert(k.clone(), v.clone());
        }
    }
    for (k, v) in extra {
        if keys.contains(k) && !v.is_null() {
            n.params.insert((*k).to_owned(), v.clone());
        }
    }
    if op == Op::Encode {
        n.layout = old.layout.clone();
    }
    n.shown = std::mem::take(&mut g.nodes[i].shown);
    n.texts = std::mem::take(&mut g.nodes[i].texts);
    g.nodes[i] = n;
}

/// Turns the old encoder and decoder into the nodes of now (see the module's notes). Its image_1 was encoded into its
/// latent: a VAE Encode of it goes where the latent went (without pictures: an Empty Latent); it was a reference too where
/// the sampler made a new picture of it (denoise 1, no mask), as an edit.
pub(super) fn upgrade_old(g: &mut Graph, family_of: &dyn Fn(&str) -> String) {
    let src = |g: &Graph, to: u64, port: usize| g.input_of(to, port);
    let dsts = |g: &Graph, from: u64, out: usize| -> Vec<(u64, usize)> { g.wires.iter().filter(|w| w.from == from && w.out == out).map(|w| (w.to, w.port)).collect() };
    let old_encs: Vec<u64> = g.nodes.iter().filter(|n| n.op == Op::OldEncode).map(|n| n.id).collect();
    for e in old_encs {
        let Some(en) = g.node(e) else { continue };
        let (ex, ey) = (en.x, en.y);
        let eparams = en.params.clone();
        // the sampler it feeds (past a Latent Mask), the decoder that sampler feeds
        let mut masked = false;
        let mut sampler = None;
        for out in 0..3 {
            for (to, _) in dsts(g, e, out) {
                match g.node(to).map(|n| n.op) {
                    Some(Op::Sample) => sampler = sampler.or(Some(to)),
                    Some(Op::LatentMask) => {
                        masked = true;
                        sampler = sampler.or(dsts(g, to, 0).into_iter().map(|d| d.0).find(|t| g.node(*t).is_some_and(|n| n.op == Op::Sample)));
                    }
                    _ => {}
                }
            }
        }
        let decoder = sampler.and_then(|s| dsts(g, s, 0).into_iter().map(|d| d.0).find(|t| g.node(*t).is_some_and(|n| n.op == Op::OldDecode)));
        let mut fam = mode_family(&en.text("mode")).to_owned();
        if fam.is_empty() {
            let dit = sampler.and_then(|s| src(g, s, smp::model())).and_then(|(m, _)| g.node(m)).map(|m| m.text("dit")).unwrap_or_default();
            fam = if dit.is_empty() { String::new() } else { family_of(&dit) };
            if fam.is_empty() {
                fam = family_by_name(&dit).to_owned();
            }
        }
        if fam.is_empty() {
            fam = "qwen".into();
        }
        let pics: Vec<(u64, usize)> = (0..old_enc::IMAGES).filter_map(|i| src(g, e, old_enc::IMAGE + i)).collect();
        let ins = |p: usize| src(g, e, p);
        let (te, vae, prompt, negative) = (ins(old_enc::CLIP), ins(old_enc::VAE), ins(old_enc::PROMPT), ins(old_enc::NEGATIVE));
        let (video, audio, audio_vae, speech) = (ins(old_enc::VIDEO), ins(old_enc::AUDIO), ins(old_enc::AUDIO_VAE), ins(old_enc::SPEECH));
        let outs: Vec<Vec<(u64, usize)>> = (0..3).map(|o| dsts(g, e, o)).collect();
        g.wires.retain(|w| w.from != e && w.to != e);
        // (H3 audio-video's audio VAE is its decoder's now)
        if let (true, Some((f, o)), Some(d)) = (fam == "h3v", audio_vae, decoder) {
            let _ = g.connect(f, o, d, old_dec::AUDIO_VAE);
        }
        if encodes(&fam) {
            let op = before::made::encoder(&fam);
            let denoise = sampler.and_then(|s| g.node(s)).and_then(|n| n.num("denoise")).unwrap_or(1.0);
            let init = !pics.is_empty() && (masked || denoise < 1.0 || fam == "krea");
            replace_op(g, e, op, &[]);
            if let Some(n) = g.node_mut(e) {
                n.params.insert(FAM_KEY.into(), json!(fam));
            }
            let wire = |g: &mut Graph, from: Option<(u64, usize)>, key: &str| {
                if let (Some((f, o)), Some(p)) = (from, port(op, key)) {
                    let _ = g.connect(f, o, e, p);
                }
            };
            wire(g, te, "te");
            wire(g, vae, "vae");
            wire(g, prompt, "prompt");
            wire(g, negative, "negative");
            let refs = if init { &pics[1..] } else { &pics[..] };
            for (i, r) in refs.iter().enumerate() {
                wire(g, Some(*r), &format!("image_{}", i + 1));
            }
            for (to, p) in &outs[0] {
                let _ = g.connect(e, 0, *to, *p);
            }
            if has_negative(&fam) {
                for (to, p) in &outs[1] {
                    let _ = g.connect(e, 1, *to, *p);
                }
            }
            if !outs[2].is_empty() {
                let lat = match pics.first() {
                    Some((f, o)) => {
                        let v = g.add(Op::VaeEncode, ex, ey + 460.0);
                        let _ = g.connect(*f, *o, v, venc::image());
                        if let Some((vf, vo)) = vae {
                            let _ = g.connect(vf, vo, v, venc::vae());
                        }
                        v
                    }
                    None => {
                        let l = g.add(Op::EmptyLatent, ex, ey + 460.0);
                        if let (Some(s), Some(n)) = (eparams.get("seconds").filter(|v| !v.is_null()), g.node_mut(l)) {
                            n.params.insert("seconds".into(), s.clone());
                        }
                        l
                    }
                };
                for (to, p) in &outs[2] {
                    let _ = g.connect(lat, 0, *to, *p);
                }
            }
            continue;
        }
        // a family the engine runs whole: its node in the decoder's place
        let whole = if fam == "vidu" && video.is_some() { Some(Op::EditVideo) } else { whole_of(&fam) };
        let (Some(op), Some(s), Some(d)) = (whole, sampler, decoder) else {
            g.nodes.retain(|n| n.id != e);
            continue;
        };
        let sp = g.node(s).map(|n| n.params.clone()).unwrap_or_default();
        // (its size or length was an empty latent's)
        let empty = src(g, s, smp::latent()).map(|l| l.0).filter(|l| g.node(*l).is_some_and(|n| n.op == Op::EmptyLatent) && dsts(g, *l, 0).len() == 1);
        let lp = empty.and_then(|l| g.node(l)).map(|n| n.params.clone()).unwrap_or_default();
        let d_ins: Vec<Option<(u64, usize)>> = (0..5).map(|p| src(g, d, p)).collect();
        let model = src(g, s, smp::model());
        let d_outs: Vec<(u64, usize)> = dsts(g, d, 0).into_iter().chain(dsts(g, d, 1)).collect();
        g.wires.retain(|w| w.from != d && w.to != d && w.from != s && w.to != s);
        let extra: Vec<(&str, Value)> = ["prompt", "scale", "seconds", "preset"]
            .iter()
            .map(|k| (*k, eparams.get(*k).cloned().unwrap_or(Value::Null)))
            .chain(["seed", "control", "steps", "creativity"].iter().map(|k| (*k, sp.get(*k).cloned().unwrap_or(Value::Null))))
            .chain(["width", "height", "seconds"].iter().map(|k| (*k, lp.get(*k).cloned().unwrap_or(Value::Null))))
            .collect();
        replace_op(g, d, op, &extra);
        let wire = |g: &mut Graph, from: Option<(u64, usize)>, key: &str| {
            if let (Some((f, o)), Some(p)) = (from, port(op, key)) {
                let _ = g.connect(f, o, d, p);
            }
        };
        wire(g, model, "model");
        wire(g, te, "te");
        wire(g, vae.or(d_ins[old_dec::VAE]), "vae");
        wire(g, audio_vae.or(d_ins[old_dec::AUDIO_VAE]), "audio_vae");
        wire(g, speech, "speech");
        wire(g, d_ins[old_dec::REFINER], "refiner");
        wire(g, d_ins[old_dec::LIGHT_VAE], "lightvae");
        wire(g, video, "video");
        wire(g, audio, "audio");
        wire(g, prompt, "prompt");
        wire(g, pics.first().copied(), "image");
        for (i, p) in pics.iter().enumerate() {
            wire(g, Some(*p), &format!("image_{}", i + 1));
        }
        for (to, p) in d_outs {
            let _ = g.connect(d, 0, to, p);
        }
        g.wires.retain(|w| Some(w.from) != empty);
        g.nodes.retain(|n| n.id != e && n.id != s && Some(n.id) != empty);
    }
    let old_decs: Vec<u64> = g.nodes.iter().filter(|n| n.op == Op::OldDecode).map(|n| n.id).collect();
    for d in old_decs {
        let (latent, vae, audio_vae) = (src(g, d, old_dec::LATENT), src(g, d, old_dec::VAE), src(g, d, old_dec::AUDIO_VAE));
        let (pictures, video) = (dsts(g, d, 0), dsts(g, d, 1));
        g.wires.retain(|w| w.from != d && w.to != d);
        // (whose latent it is: its sampler's encoder says)
        let fam = latent.and_then(|(s, _)| src(g, s, smp::pos())).and_then(|(e, _)| g.node(e)).map(|n| n.family()).unwrap_or_default();
        let op = if video.is_empty() && audio_vae.is_none() { before::made::decoder(&fam) } else { before::made::decoder("h3v") };
        replace_op(g, d, op, &[]);
        decode_now(g, d, latent, vae, audio_vae, video);
        for (to, p) in pictures.into_iter().filter(|_| op == Op::VaeDecode) {
            let _ = g.connect(d, 0, to, p);
        }
    }
    // H3 Audio-Video of before: a chain of today in its place (H3 Encoder → Sampler → VAE Decode, its size and length an Empty
    // Latent's), the decoder where it was
    let videos: Vec<u64> = g.nodes.iter().filter(|n| n.op == Op::VideoH3).map(|n| n.id).collect();
    for v in videos {
        let Some(n) = g.node(v) else { continue };
        let (x, y, p) = (n.x, n.y, n.params.clone());
        let from = |g: &Graph, key: &str| port(Op::VideoH3, key).and_then(|i| src(g, v, i));
        let (model, te, vae, audio_vae, prompt) = (from(g, "model"), from(g, "te"), from(g, "vae"), from(g, "audio_vae"), from(g, "prompt"));
        let outs = dsts(g, v, 0);
        g.wires.retain(|w| w.from != v && w.to != v);
        replace_op(g, v, before::made::decoder("h3v"), &[]);
        let enc = g.add(before::made::encoder("h3v"), x - 720.0, y);
        if let Some(n) = g.node_mut(enc) {
            n.params.insert(FAM_KEY.into(), json!("h3v"));
        }
        let lat = g.add(Op::EmptyLatent, x - 720.0, y + 260.0);
        let smp = g.add(Op::Sample, x - 340.0, y);
        let keep = |g: &mut Graph, id: u64, keys: &[&str]| {
            if let Some(n) = g.node_mut(id) {
                for k in keys {
                    if let Some(val) = p.get(*k).filter(|v| !v.is_null()) {
                        n.params.insert((*k).to_owned(), val.clone());
                    }
                }
            }
        };
        keep(g, enc, &["prompt"]);
        keep(g, lat, &["width", "height", "seconds"]);
        keep(g, smp, &["steps", "seed", "control"]);
        let of_enc = |k: &str| port(before::made::encoder("h3v"), k);
        let (te_port, prompt_port) = (of_enc("te"), of_enc("prompt"));
        let wires = [
            (model, smp, Some(smp::model())),
            (te, enc, te_port),
            (prompt, enc, prompt_port),
            (Some((enc, 0)), smp, Some(smp::pos())),
            (Some((lat, 0)), smp, Some(smp::latent())),
        ];
        for (from, to, p) in wires {
            if let (Some((f, o)), Some(p)) = (from, p) {
                let _ = g.connect(f, o, to, p);
            }
        }
        decode_now(g, v, Some((smp, 0)), vae, audio_vae, outs);
    }
    g.sync_wired();
}

/// The end-to-end generation nodes of before (`gen-*`): their page.
fn old_gen_page(key: &str) -> Option<Page> {
    Some(match key {
        "gen-text" => Page::Text,
        "gen-img2img" => Page::Img2Img,
        "gen-inpaint" => Page::Inpaint,
        "gen-edit" => Page::Edit,
        "gen-control" => Page::Control,
        "gen-layout" => Page::Layout,
        "gen-upscale" => Page::Upscale,
        "gen-video" => Page::Video,
        _ => return None,
    })
}

/// An end-to-end generation node read from a file: it becomes a chain whose decoder keeps its id (and its results).
struct OldGen {
    id: u64,
    page: Page,
    x: f32,
    y: f32,
    params: Params,
}

/// Where its inputs go on the encoder, in the old order (pictures, then the prompt when it has one; `None`: an
/// inpainting's mask, which goes to a Latent Mask, and control maps, which go nowhere).
fn old_gen_ports(page: Page) -> Vec<Option<usize>> {
    let mut v = match page {
        Page::Img2Img | Page::Upscale | Page::Edit => vec![Some(old_enc::IMAGE)],
        Page::Inpaint => vec![Some(old_enc::IMAGE), None],
        Page::Control => vec![None, None],
        _ => vec![],
    };
    if page.has_prompt() {
        v.push(Some(old_enc::PROMPT));
    }
    v
}

/// Nowhere: an input of before that has no place now.
const NOWHERE: (u64, usize) = (0, usize::MAX);

/// Makes the chains of the old generation nodes, room for them made by moving what is right of each; returns where
/// their wires go now: (old node, old port) → (node, port), and (old node, old output) → output.
fn expand_old(g: &mut Graph, olds: Vec<OldGen>) -> (HashMap<(u64, usize), (u64, usize)>, HashMap<(u64, usize), usize>) {
    let mut ins = HashMap::new();
    let mut outs = HashMap::new();
    let starts: Vec<f32> = olds.iter().map(|o| o.x).collect();
    let moved: Vec<(u64, f32)> = g.nodes.iter().map(|n| (n.id, starts.iter().filter(|x| n.x > **x + 1.0).count() as f32 * CHAIN_W)).collect();
    for (id, dx) in moved {
        if let Some(n) = g.node_mut(id) {
            n.x += dx;
        }
    }
    for o in olds {
        let x = o.x + starts.iter().filter(|s| o.x > **s + 1.0).count() as f32 * CHAIN_W;
        let c = add_old_chain(g, x, o.y, o.id);
        let p = &o.params;
        let set = |g: &mut Graph, id: u64, keys: &[&str]| {
            if let Some(n) = g.node_mut(id) {
                for k in keys {
                    if let Some(v) = p.get(*k) {
                        n.params.insert((*k).to_owned(), v.clone());
                    }
                }
            }
        };
        set(g, c.model, &["dit", "loras"]);
        set(g, c.smp, &ACCEL);
        set(g, c.te, &["te"]);
        set(g, c.vae, &["vae"]);
        set(g, c.enc, &["prompt", "negative", "scale"]);
        set(g, c.smp, &["count", "seed", "control", "steps", "cfg", "sampler", "scheduler", "denoise", "creativity"]);
        // (each loader its own stages' precision, as files up to version 6 have it: `upgrade_v6` hands it on)
        if let Some(prec) = p.get("precision").and_then(Value::as_object) {
            for (id, stages) in [(c.model, &["dit", "attn", "refiner"][..]), (c.te, &["te", "vision"][..]), (c.vae, &["vae"][..])] {
                let mine: serde_json::Map<String, Value> = prec.iter().filter(|(k, _)| stages.iter().any(|s| k.split('.').next() == Some(*s))).map(|(k, v)| (k.clone(), v.clone())).collect();
                if let Some(n) = g.node_mut(id)
                    && !mine.is_empty()
                {
                    n.params.insert("precision".into(), Value::Object(mine));
                }
            }
        }
        // (pages only one family serves keep it; the others take the model's when the graph is next looked at)
        let mode = match o.page {
            Page::Upscale => mode_label("ksr"),
            Page::Video => mode_label("h3v"),
            Page::Control | Page::Layout => mode_label("moss"),
            _ => "",
        };
        if let Some(n) = g.node_mut(c.enc) {
            n.params.insert("mode".into(), json!(mode));
        }
        // (a size or length set: an empty latent of it; an inpainting: a Latent Mask for its mask)
        let sized = ["width", "height", "seconds"].iter().any(|k| p.get(*k).is_some_and(|v| !v.is_null()));
        if sized && matches!(o.page, Page::Text | Page::Video) {
            let e = g.add(Op::EmptyLatent, x + 340.0, o.y + 520.0);
            set(g, e, &["width", "height", "seconds"]);
            let _ = g.connect(e, 0, c.smp, smp::latent());
        }
        let mut mask_to = NOWHERE;
        if o.page == Page::Inpaint {
            let m = g.add(Op::LatentMask, x + 720.0, o.y + 520.0);
            set(g, m, &["mask_blur", "mask_grow", "mask_composite"]);
            let _ = g.connect(c.enc, 2, m, lmask::latent());
            let _ = g.connect(m, 0, c.smp, smp::latent());
            mask_to = (m, lmask::mask());
        }
        let boxes = g.node_mut(o.id).map(|n| std::mem::take(&mut n.layout)).unwrap_or_default();
        if let Some(n) = g.node_mut(c.enc) {
            n.layout = boxes;
        }
        for (old, port) in old_gen_ports(o.page).into_iter().enumerate() {
            let to = match port {
                Some(p) => (c.enc, p),
                None if o.page == Page::Inpaint => mask_to,
                None => NOWHERE,
            };
            ins.insert((o.id, old), to);
        }
        if o.page.video() {
            outs.insert((o.id, 0), 1);
        }
    }
    (ins, outs)
}

/// The first workflow of a new tab: the library's (none: an empty one).
fn starter() -> Option<FileGraph> {
    serde_json::from_value(library::active().starter.clone()).ok().filter(|f: &FileGraph| !f.nodes.is_empty())
}

// ---------------------------------------------------------------- the clipboard

/// What ⌘C puts on the clipboard: the items copied (packs with all in them), the wires between them and those coming
/// into them, the canvas they were on (`level`) and the tab (wires coming in are kept only in the same one).
#[derive(Default, Serialize, Deserialize)]
#[serde(default)]
struct Clip {
    #[serde(rename = "korat-nodes")]
    mark: u32,
    instance: u64,
    tab: u64,
    level: u64,
    nodes: Vec<FileNode>,
    wires: Vec<Wire>,
    packs: Vec<Pack>,
    groups: Vec<Group>,
}

/// Whether clipboard text is nodes copied.
pub fn is_clip(text: &str) -> bool {
    text.trim_start().starts_with('{') && text.contains("\"korat-nodes\"")
}

/// The items `ids` (of the canvas in view) as clipboard text; `None` when none of them is there.
pub fn copy_items(app: &App, ids: &[u64]) -> Option<String> {
    let g = &app.graph;
    let view = g.view;
    let (mut nodes, mut packs, mut groups) = (Vec::new(), Vec::new(), Vec::new());
    for &id in ids {
        if g.node(id).is_some_and(|n| n.pack == view) {
            nodes.push(id);
        } else if g.pack(id).is_some_and(|p| p.parent == view) {
            let inside = g.packs_in(id);
            nodes.extend(g.under(id));
            groups.extend(g.groups.iter().filter(|q| inside.contains(&q.parent)).map(|q| q.id));
            packs.extend(inside);
        } else if g.group(id).is_some_and(|q| q.parent == view) {
            groups.push(id);
        }
    }
    if nodes.is_empty() && packs.is_empty() && groups.is_empty() {
        return None;
    }
    let set: HashSet<u64> = nodes.iter().copied().collect();
    let mut masks = Vec::new();
    let nodes: Vec<FileNode> = nodes.iter().filter_map(|id| g.node(*id)).map(|n| FileNode { shown: Vec::new(), texts: Vec::new(), ..file_node(app, n, &mut masks) }).collect();
    // (the masks are read back when pasted: written now)
    for (path, bytes) in masks {
        let _ = std::fs::write(path, bytes);
    }
    let clip = Clip {
        mark: 1,
        instance: g.instance,
        tab: g.tab,
        level: view,
        nodes,
        wires: g.wires.iter().filter(|w| set.contains(&w.to)).copied().collect(),
        packs: g.packs.iter().filter(|p| packs.contains(&p.id)).cloned().collect(),
        groups: g.groups.iter().filter(|q| groups.contains(&q.id)).cloned().collect(),
    };
    serde_json::to_string(&clip).ok()
}

/// Puts copied items into the canvas in view, their top-left corner at `at` (where they were, for `None`), selected;
/// `keep_inputs`: wires that came into them from nodes not copied are kept (in the tab they were copied from).
pub fn paste_items(app: &mut App, text: &str, at: Option<(f32, f32)>, keep_inputs: bool) -> bool {
    let Ok(mut clip) = serde_json::from_str::<Clip>(text) else { return false };
    if clip.mark == 0 {
        return false;
    }
    lead_wires(&mut clip.nodes, &mut clip.wires, VERSION);
    let grid = app.grid();
    let inputs = app.inputs_dir();
    let same_tab = clip.instance == app.graph.instance && clip.tab == app.graph.tab;
    let models = app.conn.models.clone();
    let g = &mut app.graph;
    let view = g.view;
    let mut map: HashMap<u64, u64> = HashMap::new();
    for id in clip.packs.iter().map(|p| p.id).chain(clip.groups.iter().map(|q| q.id)).chain(clip.nodes.iter().map(|n| n.id)) {
        let fresh = g.fresh_id();
        map.insert(id, fresh);
    }
    let place = |c: u64| if c == clip.level { view } else { map.get(&c).copied().unwrap_or(view) };
    let mut ports: HashMap<u64, Vec<Option<usize>>> = HashMap::new();
    let mut outs: HashMap<u64, Vec<Option<usize>>> = HashMap::new();
    for f in &mut clip.nodes {
        let op = kind_in_file(f, &clip.wires, &clip.packs);
        if let Some(p) = ports_now(f, op) {
            ports.insert(f.id, p);
        }
        if let Some(o) = outs_of(f, op) {
            outs.insert(f.id, o);
        }
    }
    let out_now = |from: u64, o: usize| outs.get(&from).map_or(Some(o), |t| t.get(o).copied().flatten());
    let port_now = |to: u64, p: usize| ports.get(&to).map_or(Some(p), |t| t.get(p).copied().flatten());
    let mut top = Vec::new();
    let mut loads = Vec::new();
    for p in &clip.packs {
        let slots = |l: &[(u64, usize)]| l.iter().filter_map(|(n, s)| map.get(n).map(|m| (*m, *s))).collect();
        let ins: Vec<(u64, usize)> = p.ins.iter().filter_map(|&(n, s)| Some((n, port_now(n, s)?))).collect();
        let gives: Vec<(u64, usize)> = p.outs.iter().filter_map(|&(n, s)| Some((n, out_now(n, s)?))).collect();
        let q = Pack { id: map[&p.id], parent: place(p.parent), ins: slots(&ins), outs: slots(&gives), ..p.clone() };
        if p.parent == clip.level {
            top.push(q.id);
        }
        g.packs.push(q);
    }
    for gr in &clip.groups {
        let q = Group { id: map[&gr.id], parent: place(gr.parent), ..gr.clone() };
        if gr.parent == clip.level {
            top.push(q.id);
        }
        g.groups.push(q);
    }
    let mut turned = Vec::new();
    for mut f in clip.nodes {
        let was = Op::named(&f.op);
        let op = kind_in_file(&mut f, &clip.wires, &clip.packs);
        let id = map[&f.id];
        if op != was && before::made::told(op) {
            turned.push(id);
        }
        let mut n = before::line::unsaid(Node::new(id, op, f.x, f.y));
        n.from = f.from();
        (n.w, n.h, n.title, n.layout, n.pack, n.collapsed, n.bypassed) = (f.w, f.h, f.title, f.layout, place(f.pack), f.collapsed, f.bypassed);
        // (what the one copied was not given by itself, this one is not, either)
        let (says, unset) = (f.params.contains_key(super::own::KEY), super::own::unset(op, |k| f.params.contains_key(k)));
        let keys = kept_keys(op, VERSION);
        if def(op).lost.is_some() && !before::is(op) {
            n.params.clear();
        }
        n.params.extend(f.params.into_iter().filter(|(k, _)| keys.contains(k.as_str()) || def(op).lost.is_some() && !before::is(op)));
        if super::own::has(op) {
            super::own::of_a_file(&mut n, says, &unset);
        }
        if f.pack == clip.level {
            top.push(id);
        }
        g.nodes.push(n);
        if op == Op::LoadImage
            && let Some(img) = f.images.into_iter().next().filter(|i| !i.file.is_empty())
        {
            let mask = img.mask.and_then(|m| image::open(inputs.join(m)).ok()).map(|m| m.to_luma8());
            loads.push((id, img.file, mask));
        }
    }
    let mut wires = Vec::new();
    for w in &clip.wires {
        let from = match map.get(&w.from) {
            Some(f) => *f,
            None if keep_inputs && same_tab && g.node(w.from).is_some() => w.from,
            None => continue,
        };
        if let (Some(&to), Some(port), Some(out)) = (map.get(&w.to), port_now(w.to, w.port), out_now(w.from, w.out)) {
            wires.push(Wire { from, out, to, port });
        }
    }
    g.connect_all(wires);
    // (copied from an app of before: its nodes as they are now, and those put in for them)
    let all: HashSet<u64> = g.nodes.iter().map(|n| n.id).collect();
    super::before::renew(g);
    before::made::settle(g, &|id| turned.contains(&id), &|dit| family_of_file(&models, dit));
    before::made::first_frames(g, &turned, &|dit| begins_with_a_frame(&models, dit));
    before::made::with_sound(g, &turned, &|f| is_audio_vae(&models, f));
    top.extend(g.nodes.iter().filter(|n| !all.contains(&n.id) && n.pack == view).map(|n| n.id));
    top.retain(|id| !all.contains(id) || g.node(*id).is_some());
    // (where the pointer is: the top-left corner of what was copied, on the grid when snapping)
    let shown: Vec<Rect> = top.iter().filter_map(|id| g.item_rect(*id)).collect();
    if let (Some((ax, ay)), Some(x0), Some(y0)) = (at, shown.iter().map(|r| r.x).reduce(f32::min), shown.iter().map(|r| r.y).reduce(f32::min)) {
        let (dx, dy) = (snap(ax, grid) - x0, snap(ay, grid) - y0);
        for id in &top {
            if let Some((x, y)) = g.item_pos(*id) {
                g.set_item_pos(*id, x + dx, y + dy);
            }
        }
    }
    g.prune();
    g.sel = top;
    for (id, file, mask) in loads {
        load_image(app, id, file, mask);
    }
    save(app);
    repaint();
    true
}
