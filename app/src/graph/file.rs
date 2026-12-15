//! A tab's workflow on disk: `workflows/<instance>/<tab>.json` in the data folder; pictures under `inputs/`. The
//! single `graph.json` of before becomes the first instance's first tab (its generation, picture and save / preview
//! nodes; the model-chain and old single-purpose image nodes are gone). End-to-end generation nodes (`gen-*`, before
//! the split into loaders / encoder / sampler / decoder) become a chain each, their settings spread over it. Version 3's
//! nodes with a Method become the node of that way (Size → Scale / Crop / Pad …, Mask → Image to Mask / Adjust Mask …), its
//! encoder's reference / start image become image_1 (and image_2), its Output becomes Preview or Save, its loaders read their first
//! file. Before version 5 there was one encoder (a Mode per family, its image_1 encoded into its latent) and one
//! decoder: they become the family's encoder with a VAE Encode (or Empty Latent) for the latent, and VAE Decode (see
//! [`upgrade_old`]); a chain of a family the engine runs whole becomes that family's node. Version 5's Sampler had a
//! count (now Empty Latent's batch) and a control after generate (now the seed's randomize or not), numbers could be left Default and Preview had an
//! input per kind (see [`upgrade_v5`]).

use std::path::{Path, PathBuf};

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
    /// The pictures it showed: files.
    shown: Vec<PathBuf>,
    texts: Vec<String>,
    /// The pack it is in (0: none).
    pack: u64,
    /// Shown as its title bar only.
    collapsed: bool,
    // ---- version 2: one picture per Load Image, one shown picture
    source: Option<String>,
    mask: Option<String>,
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
}

/// A node as the file has it; a painted mask goes into the inputs folder (into `masks`, to be written, when not there).
fn file_node(app: &App, n: &Node, masks: &mut Vec<(PathBuf, Vec<u8>)>) -> FileNode {
    let inputs = app.inputs_dir();
    let images = n
        .images
        .iter()
        .enumerate()
        .map(|(i, l)| {
            let mask = mask_of(app, n, i).filter(|m| m.px.iter().any(|v| *v > 0)).map(|m| {
                let name = format!("mask_{:016x}.png", imgops::fnv64(&m.px));
                let path = inputs.join(&name);
                if !path.exists() {
                    masks.push((path, imgops::png_gray(m.w, m.h, &m.px)));
                }
                name
            });
            FileImage { file: l.file.clone(), name: l.input.name.clone(), mask }
        })
        .collect();
    FileNode {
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
        ..FileNode::default()
    }
}

/// The widget values a node of `op` keeps from a file (of `version`): its widgets', the acceleration's, the seed's
/// control; ones gone are dropped.
fn kept_keys(op: Op, version: u32) -> HashSet<&'static str> {
    def(op).widgets.iter().map(W::key).chain(ACCEL_GROUPED_KEYS.iter().copied()).chain(ACCEL_FINE_KEYS.iter().copied()).chain(["precision", SEED_CONTROL, DEFAULTS_OF]).chain(if version < 6 { Some("count") } else { None }).collect()
}

pub fn tab_path(data_dir: &Path, instance: u64, tab: u64) -> PathBuf {
    data_dir.join("workflows").join(instance.to_string()).join(format!("{tab}.json"))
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
    if app.demo || !app.graph.loaded {
        return;
    }
    let Some((bytes, masks)) = file_bytes(app, true) else { return };
    crate::app::write_later(tab_path(&app.data_dir, app.graph.instance, app.graph.tab), bytes, masks);
}

/// The tab in view as a file (with what it showed, or without: a saved workflow), and the painted masks it needs
/// that are not in the inputs folder yet.
fn file_bytes(app: &App, shown: bool) -> Option<(Vec<u8>, Vec<(PathBuf, Vec<u8>)>)> {
    let g = &app.graph;
    let mut masks: Vec<(PathBuf, Vec<u8>)> = Vec::new();
    let nodes = g.nodes.iter().map(|n| file_node(app, n, &mut masks)).map(|n| if shown { n } else { FileNode { shown: Vec::new(), texts: Vec::new(), ..n } }).collect();
    // (the workflow's own view, also while a pack is open)
    let (pan, zoom) = g.views.first().map_or((g.pan, g.zoom), |v| (v.1, v.2));
    let file = FileGraph { version: 6, nodes, wires: g.wires.clone(), pan, zoom, batch: g.batch, packs: g.packs.clone(), groups: g.groups.clone() };
    Some((serde_json::to_vec_pretty(&file).ok()?, masks))
}

/// The tab in view as a saved workflow's file (what it made left out), and the masks to write with it.
pub fn workflow_bytes(app: &App) -> Option<(Vec<u8>, Vec<(PathBuf, Vec<u8>)>)> {
    file_bytes(app, false)
}

/// Whether bytes are a workflow file of this app's.
pub fn is_workflow(bytes: &[u8]) -> bool {
    serde_json::from_slice::<FileGraph>(bytes).is_ok_and(|f| f.version >= 3)
}

/// Moves a closed tab's file aside (`.closed/`), where reopening finds it.
pub fn trash_tab_file(data_dir: &Path, instance: u64, tab: u64) {
    let to = data_dir.join("workflows").join(instance.to_string()).join(".closed").join(format!("{tab}.json"));
    crate::app::move_later(tab_path(data_dir, instance, tab), to);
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
        k => op_of(k)?,
    };
    Some(Migrated { op, extra, ports })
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

/// Reads a tab's workflow (`path`; with none, `fallback` is read as a version-2 graph, else a first graph). Pictures
/// load in the background, into this tab wherever it is by then.
pub fn load_tab(app: &mut App, instance: u64, tab: u64, fallback: Option<&Path>) -> Graph {
    let mut g = Graph::new(tab, instance);
    let path = tab_path(&app.data_dir, instance, tab);
    let read = |p: &Path| std::fs::read(p).ok().and_then(|b| serde_json::from_slice::<FileGraph>(&b).ok());
    let file = read(&path).or_else(|| fallback.and_then(read).filter(|f| f.version == 2));
    let Some(file) = file else {
        starter(&mut g);
        super::history::start(&mut g);
        return g;
    };
    let old = file.version < 3;
    let version = file.version;
    g.pan = file.pan;
    g.zoom = if file.zoom > 0.05 { file.zoom } else { 1.0 };
    g.batch = file.batch.max(1);
    let inputs = app.inputs_dir();
    let mut ports: HashMap<u64, Vec<Option<usize>>> = HashMap::new();
    let mut shift: HashMap<u64, i64> = HashMap::new();
    let mut v3_encoders: HashSet<u64> = HashSet::new();
    let mut olds = Vec::new();
    for f in file.nodes {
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
            (m.op, m.extra)
        } else {
            match op_of(&f.op) {
                Some(op) => (op, Params::new()),
                None => continue,
            }
        };
        if g.node(f.id).is_some() {
            continue;
        }
        if let Some(page) = old_page {
            olds.push(OldGen { id: f.id, page, x: f.x, y: f.y, params: f.params.clone() });
        }
        let mut n = Node::new(f.id, op, f.x, f.y);
        (n.w, n.h, n.title, n.layout, n.texts, n.pack, n.collapsed) = (f.w, f.h, f.title, f.layout, f.texts, f.pack, f.collapsed);
        // (widgets added since keep their defaults; ones gone are dropped)
        let keys = kept_keys(op, version);
        n.params.extend(f.params.into_iter().filter(|(k, _)| keys.contains(k.as_str())));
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
        g.nodes.push(n);
        if op == Op::LoadImage && !wanted.is_empty() {
            let path = input_path(app, &wanted);
            app.spawn(move |task| {
                let Ok(bytes) = std::fs::read(&path) else {
                    return;
                };
                let Ok((pic, natural)) = pics::texture(&bytes, pics::CANVAS) else {
                    return;
                };
                let mask = mask.and_then(|p| std::fs::read(p).ok()).and_then(|b| image::load_from_memory(&b).ok()).map(|i| i.to_luma8());
                task.post(move |app| {
                    app.in_tab(tab, move |app| match app.graph.node_mut(id).filter(|n| n.input_file() == wanted) {
                        Some(n) => {
                            let mask = mask.map(|m| {
                                let (w, h) = m.dimensions();
                                jobs::new_mask(w, h, m.into_raw())
                            });
                            n.images = vec![Loaded { input: InImage { name: wanted.clone(), bytes: Arc::new(bytes), natural, pic: Some(pic) }, file: wanted, mask }];
                            repaint();
                        }
                        None => pic.release(),
                    });
                });
            });
        }
        let shown: Vec<PathBuf> = f.shown;
        if !shown.is_empty() {
            app.spawn(move |task| {
                for path in shown {
                    let Ok(bytes) = std::fs::read(&path) else {
                        continue;
                    };
                    let video = path.extension().is_some_and(|e| e == "mp4");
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
        let out = outs.get(&(w.from, w.out)).copied().unwrap_or(w.out);
        resolved.push((w.from, out, to, port));
    }
    // (Preview had an input per kind: the first of them wired is its one input)
    let previews: HashSet<u64> = g.nodes.iter().filter(|n| n.op == Op::Preview).map(|n| n.id).collect();
    let mut first: HashMap<u64, usize> = HashMap::new();
    for &(_, _, to, port) in resolved.iter().filter(|r| previews.contains(&r.2)) {
        let p = first.entry(to).or_insert(port);
        *p = (*p).min(port);
    }
    // (VAE Decode had an audio VAE input: what was wired there goes into its one VAE input, unless a VAE is there)
    let decoders: HashSet<u64> = g.nodes.iter().filter(|n| n.op == Op::VaeDecode).map(|n| n.id).collect();
    let vae_wired: HashSet<u64> = resolved.iter().filter(|r| decoders.contains(&r.2) && r.3 == dec::VAE).map(|r| r.2).collect();
    for (from, out, to, port) in resolved {
        let port = match first.get(&to) {
            Some(&p) if p == port => 0,
            Some(_) => continue,
            None if decoders.contains(&to) && port == dec::OLD_AUDIO_VAE => {
                if vae_wired.contains(&to) {
                    continue;
                }
                dec::VAE
            }
            None => port,
        };
        let _ = g.connect(from, out, to, port);
    }
    let models = app.conn.models.clone();
    upgrade_old(&mut g, &|dit: &str| conn::model_family(&models, "diffusion_models", dit));
    upgrade_v5(&mut g, version);
    // packs and groups (a node in a pack that is not there is in none)
    g.packs = file.packs;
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
    g.prune();
    super::history::start(&mut g);
    g
}

/// Version 5 → 6: Sampler's count becomes its Empty Latent's batch; control after generate the seed's randomize (randomize stays, the rest are a
/// fixed seed); numbers left Default (empty) take the node's value (Sampler's own the family's, when known); Vidu S3's duration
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
                W::Int { key, .. } | W::Float { key, .. } if op == Op::Sample && SAMPLER_DEFAULTS.contains(&key) => {}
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

// ---------------------------------------------------------------- the generation chain

/// A generation chain's nodes.
pub struct Chain {
    pub model: u64,
    pub te: u64,
    pub vae: u64,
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
    let model = g.add(Op::LoadModel, x, y);
    let te = g.add(Op::LoadTe, x, y + 210.0);
    let vae = g.add(Op::LoadVae, x, y + 340.0);
    let op = encoder_of(family).unwrap_or(Op::EncodeQwen);
    let enc = g.add(op, x + 340.0, y);
    let lat = g.add(Op::EmptyLatent, x + 340.0, y + 420.0);
    let smp = g.add(Op::Sample, x + 720.0, y);
    let dec = g.add(Op::VaeDecode, x + CHAIN_W, y);
    let _ = g.connect(model, 0, smp, smp::MODEL);
    let _ = g.connect(te, 0, enc, 0);
    if let Some(p) = port(op, "vae") {
        let _ = g.connect(vae, 0, enc, p);
    }
    let _ = g.connect(enc, 0, smp, smp::POS);
    if def(op).outputs.len() > 1 {
        let _ = g.connect(enc, 1, smp, smp::NEG);
    }
    let _ = g.connect(lat, 0, smp, smp::LATENT);
    let _ = g.connect(smp, 0, dec, dec::LATENT);
    let _ = g.connect(vae, 0, dec, dec::VAE);
    Chain { model, te, vae, enc, lat, smp, dec }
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
    let enc = g.add(Op::OldEncode, x + 340.0, y);
    let smp = g.add(Op::Sample, x + 720.0, y);
    if let Some(n) = g.node_mut(dec) {
        (n.x, n.y) = (x + CHAIN_W, y);
    }
    for (from, out, to, port) in
        [(model, 0, smp, smp::MODEL), (te, 0, enc, old_enc::CLIP), (vae, 0, enc, old_enc::VAE), (enc, 0, smp, smp::POS), (enc, 1, smp, smp::NEG), (enc, 2, smp, smp::LATENT), (smp, 0, dec, old_dec::LATENT), (vae, 0, dec, old_dec::VAE)]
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
    [("moss", "moss"), ("krea", "krea"), ("ideogram", "ideogram"), ("vidu", "vidu"), ("imagesr", "ksr"), ("kandinsky", "ksr"), ("h3", "h3"), ("qwen", "qwen")].iter().find(|(k, _)| d.contains(k)).map(|(_, f)| *f).unwrap_or("")
}

/// A node of today in place of an old one: same id, place and title, the settings it still has.
fn replace_op(g: &mut Graph, id: u64, op: Op, extra: &[(&str, Value)]) {
    let Some(i) = g.nodes.iter().position(|n| n.id == id) else { return };
    let old = &g.nodes[i];
    let mut n = Node::new(id, op, old.x, old.y);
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
    if op == Op::EncodeMoss {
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
            let dit = sampler.and_then(|s| src(g, s, smp::MODEL)).and_then(|(m, _)| g.node(m)).map(|m| m.text("dit")).unwrap_or_default();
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
        if let Some(op) = encoder_of(&fam) {
            let denoise = sampler.and_then(|s| g.node(s)).and_then(|n| n.num("denoise")).unwrap_or(1.0);
            let init = !pics.is_empty() && (masked || denoise < 1.0 || fam == "krea");
            replace_op(g, e, op, &[]);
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
            if def(op).outputs.len() > 1 {
                for (to, p) in &outs[1] {
                    let _ = g.connect(e, 1, *to, *p);
                }
            }
            if !outs[2].is_empty() {
                let lat = match pics.first() {
                    Some((f, o)) => {
                        let v = g.add(Op::VaeEncode, ex, ey + 460.0);
                        let _ = g.connect(*f, *o, v, venc::IMAGE);
                        if let Some((vf, vo)) = vae {
                            let _ = g.connect(vf, vo, v, venc::VAE);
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
        let (Some(op), Some(s), Some(d)) = (whole_of(&fam), sampler, decoder) else {
            g.nodes.retain(|n| n.id != e);
            continue;
        };
        let sp = g.node(s).map(|n| n.params.clone()).unwrap_or_default();
        // (its size or length was an empty latent's)
        let empty = src(g, s, smp::LATENT).map(|l| l.0).filter(|l| g.node(*l).is_some_and(|n| n.op == Op::EmptyLatent) && dsts(g, *l, 0).len() == 1);
        let lp = empty.and_then(|l| g.node(l)).map(|n| n.params.clone()).unwrap_or_default();
        let d_ins: Vec<Option<(u64, usize)>> = (0..5).map(|p| src(g, d, p)).collect();
        let model = src(g, s, smp::MODEL);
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
        replace_op(g, d, Op::VaeDecode, &[]);
        // (one VAE input: the audio VAE goes there when no other VAE is wired)
        for (from, p) in [(latent, dec::LATENT), (vae.or(audio_vae), dec::VAE)] {
            if let Some((f, o)) = from {
                let _ = g.connect(f, o, d, p);
            }
        }
        for (out, list) in [(0, pictures), (dec::VIDEO, video)] {
            for (to, p) in list {
                let _ = g.connect(d, out, to, p);
            }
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
        replace_op(g, v, Op::VaeDecode, &[]);
        let enc = g.add(Op::EncodeH3, x - 720.0, y);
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
        let (te_port, prompt_port) = (port(Op::EncodeH3, "te"), port(Op::EncodeH3, "prompt"));
        let wires = [
            (model, smp, Some(smp::MODEL)),
            (te, enc, te_port),
            (prompt, enc, prompt_port),
            (Some((enc, 0)), smp, Some(smp::POS)),
            (Some((lat, 0)), smp, Some(smp::LATENT)),
            (Some((smp, 0)), v, Some(dec::LATENT)),
            (vae.or(audio_vae), v, Some(dec::VAE)),
        ];
        for (from, to, p) in wires {
            if let (Some((f, o)), Some(p)) = (from, p) {
                let _ = g.connect(f, o, to, p);
            }
        }
        for (to, p) in outs {
            let _ = g.connect(v, dec::VIDEO, to, p);
        }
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
        set(g, c.model, &["dit", "loras", "accel"]);
        set(g, c.model, ACCEL_GROUPED_KEYS);
        set(g, c.model, ACCEL_FINE_KEYS);
        set(g, c.te, &["te"]);
        set(g, c.vae, &["vae"]);
        set(g, c.enc, &["prompt", "negative", "scale"]);
        set(g, c.smp, &["count", "seed", "control", "steps", "cfg", "sampler", "scheduler", "denoise", "creativity"]);
        // (each loader keeps its own stages' precision)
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
            let _ = g.connect(e, 0, c.smp, smp::LATENT);
        }
        let mut mask_to = NOWHERE;
        if o.page == Page::Inpaint {
            let m = g.add(Op::LatentMask, x + 720.0, o.y + 520.0);
            set(g, m, &["mask_blur", "mask_grow", "mask_composite"]);
            let _ = g.connect(c.enc, 2, m, lmask::LATENT);
            let _ = g.connect(m, 0, c.smp, smp::LATENT);
            mask_to = (m, lmask::MASK);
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

/// The first graph: a picture made and saved.
fn starter(g: &mut Graph) {
    let c = add_chain(g, 0.0, 0.0, "qwen");
    let out = g.add(Op::Save, CHAIN_W + 380.0, 0.0);
    let _ = g.connect(c.dec, 0, out, 0);
    g.pan = (40.0, 60.0);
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
    let Ok(clip) = serde_json::from_str::<Clip>(text) else { return false };
    if clip.mark == 0 {
        return false;
    }
    let grid = app.grid();
    let inputs = app.inputs_dir();
    let same_tab = clip.instance == app.graph.instance && clip.tab == app.graph.tab;
    let g = &mut app.graph;
    let view = g.view;
    let mut map: HashMap<u64, u64> = HashMap::new();
    for id in clip.packs.iter().map(|p| p.id).chain(clip.groups.iter().map(|q| q.id)).chain(clip.nodes.iter().map(|n| n.id)) {
        let fresh = g.fresh_id();
        map.insert(id, fresh);
    }
    let place = |c: u64| if c == clip.level { view } else { map.get(&c).copied().unwrap_or(view) };
    let mut top = Vec::new();
    let mut loads = Vec::new();
    for p in &clip.packs {
        let slots = |l: &[(u64, usize)]| l.iter().filter_map(|(n, s)| map.get(n).map(|m| (*m, *s))).collect();
        let q = Pack { id: map[&p.id], parent: place(p.parent), ins: slots(&p.ins), outs: slots(&p.outs), ..p.clone() };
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
    for f in clip.nodes {
        let Some(op) = op_of(&f.op) else { continue };
        let id = map[&f.id];
        let mut n = Node::new(id, op, f.x, f.y);
        (n.w, n.h, n.title, n.layout, n.pack, n.collapsed) = (f.w, f.h, f.title, f.layout, place(f.pack), f.collapsed);
        let keys = kept_keys(op, 6);
        n.params.extend(f.params.into_iter().filter(|(k, _)| keys.contains(k.as_str())));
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
    for w in &clip.wires {
        let from = match map.get(&w.from) {
            Some(f) => *f,
            None if keep_inputs && same_tab && g.node(w.from).is_some() => w.from,
            None => continue,
        };
        if let Some(&to) = map.get(&w.to) {
            let _ = g.connect(from, w.out, to, w.port);
        }
    }
    g.sync_wired();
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
