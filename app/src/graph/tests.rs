use std::collections::BTreeSet;
use std::sync::atomic::{AtomicU32, Ordering};

use super::before::old::{dec, lmask, smp, venc, whole_of};
use super::file::Chain;
use super::follow::lacks_with;
use super::*;

static NEXT_DIR: AtomicU32 = AtomicU32::new(0);

/// Where a local run in a test writes (Save's outputs, Preview's temp).
fn dirs(what: &str) -> local::Dirs {
    let d = temp_dir(what);
    local::Dirs { outputs: d.join("output"), temp: d.join("temp"), inputs: d.join("input"), origin: None }
}

fn temp_dir(what: &str) -> PathBuf {
    let n = NEXT_DIR.fetch_add(1, Ordering::SeqCst);
    let dir = std::env::temp_dir().join(format!("korat-{what}-{}-{n}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

/// An app as the demo scenes have it: made-up model families and files, made-up jobs, one tab.
pub(crate) fn demo_app() -> App {
    let mut app = App::new(temp_dir("graph-test"), Arc::new(|| {}));
    app.demo = true;
    app.conn.info = crate::demo::info();
    app.conn.models = crate::demo::machine_models_for_tests().into();
    app.graph = Graph::new(1, 1);
    app
}

/// Lets the queues' threads finish (every tab's).
pub(crate) fn settle(app: &mut App) {
    for _ in 0..1500 {
        app.tick();
        if running_tab(app).is_none() && app.graph.queue.is_empty() && app.parked.values().all(|g| g.queue.is_empty()) {
            app.tick();
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    panic!("the run did not finish: {:?}", app.graph.note);
}

pub(super) fn state(app: &App, id: u64) -> State {
    app.graph.node(id).unwrap().state.clone()
}

pub(super) fn picture(app: &mut App, id: u64, w: u32, h: u32, hue: f32) {
    let bytes = Arc::new(crate::demo::synthetic(w, h, hue));
    app.graph.node_mut(id).unwrap().images.push(Loaded { input: InImage::new("p.png".into(), bytes, (w, h), None), file: "p.png".into(), mask: None });
}

fn out_list(app: &App, id: u64, o: usize) -> Vec<Px> {
    match app.graph.node(id).unwrap().outs.get(o).cloned().flatten() {
        Some(Data::Image(p) | Data::Mask(p)) => p,
        other => panic!("no pictures: {other:?}"),
    }
}

/// A chain of a family, its decoder into a Preview.
pub(super) fn chain_out(g: &mut Graph, x: f32, y: f32, family: &str) -> (Chain, u64) {
    let c = add_chain(g, x, y, family);
    let out = g.add(Op::Preview, x + 1440.0, y);
    g.connect(c.dec, 0, out, 0).unwrap();
    (c, out)
}

pub(super) fn set(app: &mut App, id: u64, key: &str, v: Value) {
    let n = app.graph.node_mut(id).unwrap();
    match v.as_str().filter(|_| shapes::writes(n.op, key)) {
        Some(text) => shapes::write(&mut app.graph, id, text),
        None => drop(n.params.insert(key.into(), v)),
    }
}

fn params(kv: &[(&str, Value)]) -> Params {
    kv.iter().map(|(k, v)| ((*k).to_owned(), v.clone())).collect()
}

/// A local node's outputs on these inputs.
fn local(op: Op, p: &[(&str, Value)], ins: Vec<Option<Data>>) -> Vec<Px> {
    let mut all = params(p);
    for w in &def(op).widgets {
        if let W::Int { key, def: v, .. } | W::Float { key, def: v, .. } = w {
            all.entry((*key).to_owned()).or_insert(json!(v));
        }
        if let W::Combo { key, def: v, .. } = w {
            all.entry((*key).to_owned()).or_insert(json!(v));
        }
    }
    let out = local::run_node(def(op), &all, &ins, local::Own::default(), &dirs("local")).unwrap();
    match out.outs.into_iter().next().flatten() {
        Some(Data::Image(v) | Data::Mask(v)) => v,
        other => panic!("{other:?}"),
    }
}

/// What came into a node in the last run.
pub(super) fn came_in(app: &App, id: u64) -> Vec<Option<Data>> {
    let g = &app.graph;
    let n = g.node(id).unwrap();
    (0..def(n.op).inputs.len()).map(|p| g.input_of(id, p).and_then(|(f, o)| g.node(f).and_then(|f| f.outs.get(o).cloned().flatten()))).collect()
}

/// What a node that asks the backend sent in the last run: its piece of the backend's graph, from what its inputs
/// handed on then, as `/studio/prompt` takes it (and the node's id in it).
pub(super) fn sent(app: &App, id: u64) -> (String, Value) {
    let n = app.graph.node(id).unwrap();
    let ins = came_in(app, id);
    let Does::Backend(key) = def(n.op).does() else { panic!("{} is not the backend's", def(n.op).key) };
    let lacks = lacks_with(app, n, &ins);
    let (nid, nodes) = remote::build(n.op, key, &run::with_its_model(app, n, &n.params), &n.layout, &ins, &lacks).unwrap();
    let asked: Vec<(String, usize)> = run::asked_outputs(n, &lacks).into_iter().map(|k| (nid.clone(), k)).collect();
    let req = remote::request(&nodes, &asked, run::step_preview(&app.graph, id, &n.params)).unwrap();
    (nid, req)
}

/// Why a node does not run: what the run up to it stopped with (`None`: it ran).
pub(super) fn stops(app: &mut App, id: u64) -> Option<String> {
    enqueue(app, Some(id), None, 1);
    settle(app);
    match state(app, id) {
        State::Failed(why) => Some(why),
        _ => None,
    }
}

/// The backend's node a link names: its id and the node.
pub(super) fn linked<'a>(req: &'a Value, link: &Value) -> (String, &'a Value) {
    let id = link[0].as_str().unwrap_or_else(|| panic!("not a link: {link}")).to_owned();
    let n = &req["nodes"][&id];
    assert!(n.is_object(), "{id} is not in the request");
    (id, n)
}

/// A chain run in the demo (made-up pictures), then what its decoder sent.
pub(super) fn run_and_send(app: &mut App, dec: u64) -> (String, Value) {
    enqueue(app, None, None, 1);
    settle(app);
    assert!(app.graph.done.first().is_some_and(|d| d.ok), "{:?}", app.graph.note);
    sent(app, dec)
}

#[test]
fn every_kind_has_a_unique_key_and_sane_widgets() {
    let lib = library::active();
    let mut keys = HashSet::new();
    for d in defs() {
        assert_eq!(d.lost, None, "{}: this app can do all of it", d.key);
        assert!(keys.insert(d.key), "{}", d.key);
        assert!(d.cat.is_empty() || lib.categories.contains(&d.cat), "{}", d.cat);
        assert_eq!(op_of(d.key), Some(d.op));
        let mut wk = HashSet::new();
        for w in &d.widgets {
            assert!(wk.insert(w.key()), "{} {}", d.key, w.key());
        }
        for s in d.inputs.iter().chain(&d.outputs) {
            assert!(!s.name.contains("可选"), "{} {}", d.key, s.name);
        }
        for s in &d.inputs {
            if let Some(w) = s.widget {
                assert!(wk.contains(w), "{}: {} feeds no widget {w}", d.key, s.name);
            }
        }
        // what the backend runs names each input as the backend does, once
        if remote_op(d.op) && !d.cat.is_empty() {
            let mut ik = HashSet::new();
            for s in &d.inputs {
                assert!(!s.key.is_empty() && ik.insert(s.key), "{}: input {} has no backend name of its own", d.key, s.name);
            }
        }
        assert_eq!(asks_backend(d.op), d.output_node && remote_op(d.op), "{}: what asks the backend ends a run", d.key);
    }
    // (an option that is some models' alone shows while the model is not known; what is only one kind's does not: a duration is a video's, the
    // guidance of the sound and the second stage LTX's, the shifts MiniMax H3's, and what one family's encoder has)
    let its_own = [
        ("move-figure", "face_pass"), ("move-figure", "face_denoise"),
        ("sample", "size_doublings"), ("sample", "decode_slots"), ("sample", "hold_seams"),
        ("text-encode", "ref_roles"), ("text-encode", "two_characters"), ("text-encode", "negpip"),
        ("load-te", "loras"),
        ("sample", "start_step"), ("sample", "window_frames"), ("sample", "window_overlap"), ("sample", "window_noise"), ("sample", "window_tile"), ("sample", "window_tile_overlap"), ("sample", "window_fuse"),
        ("text-encode-h3", "audio_strength"), ("vae-encode-audio", "audio_strength"),
        ("vae-encode-video", "part"), ("vae-encode-video", "wider"), ("vae-encode-video", "width"), ("vae-encode-video", "height"), ("vae-encode-video", "start"), ("vae-encode-video", "seconds"),
        ("sample", "streams"), ("sample", "fine_detail"), ("sample", "frame_rate_scale"), ("sample", "slots"), ("sample", "window"), ("sample", "tile"),
        ("sample", "eta"),
        ("text-encode", "image_strength"), ("text-encode", "fidelity"), ("text-encode", "layout_palette"),
        ("text-encode", "ref_boost"), ("text-encode", "ref_boost_before"), ("text-encode", "ref_position"), ("text-encode", "ref_position_before"),
        ("sample", "guidance"), ("sample", "zero_steps"), ("sample", "apg_eta"), ("sample", "apg_momentum"), ("sample", "apg_threshold"), ("sample", "rescale"), ("sample", "norm"),
        ("text-encode", "ref_mode"), ("vae-decode-video", "keep_pitch"), 
        ("empty-latent", "length"), ("sample", "audio_cfg"), ("sample", "latent_upscaler"), ("sample", "refine_audio"), ("sample", "shift"), ("sample", "audio_shift"), ("text-encode", "snapback"), ("text-encode", "edit_format"), ("text-encode", "layout"),
    ];
    let mut bare = demo_app();
    bare.conn.models = json!({}).into();
    let of_models = [
        "load-model", "load-te", "load-vae", "text-encode", "text-encode-h3", "text-encode-ltx", "text-encode-audio", "empty-latent", "vae-encode", "vae-encode-video", "vae-encode-audio", "latent-mask", "sample", "vae-decode",
        "vae-decode-video", "vae-decode-audio",
    ];
    for key in of_models {
        let id = bare.graph.add(op_of(key).unwrap(), 0.0, 0.0);
        refresh_families(&mut bare);
        let n = bare.graph.node(id).unwrap();
        // (what a LoRA has goes by the LoRAs there are, the row of what is seldom touched by what stands behind it)
        for w in def(n.op).widgets.iter().map(W::key).filter(|w| ![EACH, REST].contains(w)) {
            assert_eq!(n.shows_widget(w), !its_own.contains(&(key, w)), "{key} {w}: shows while the family is not known");
        }
    }
    // a family samples, its prompt read by the encoder, or the engine runs it whole, in a node of its own
    let families = lib.families.as_object().unwrap();
    assert!(families.keys().all(|f| before::old::FAMILIES.iter().any(|b| b.0 == f)), "one of before keeps its name: files have it");
    for (f, facts) in families {
        let whole = whole_of(f);
        assert!(facts["encoder"].is_string() != whole.is_some() && facts["makes"].is_string() != whole.is_some(), "{f}");
        // (a node several models share is for one of them until a model is wired)
        let starts = whole.map(|op| def(op).goes_by.iter().find_map(|g| if let Goes::Family(f) = g { Some(*f) } else { None }).unwrap());
        assert!(whole.is_none_or(|op| whole_of(starts.unwrap()) == Some(op)), "{f}");
    }
    // the kinds of before are for reading old files: known by their names, offered nowhere, none of them one of the library's
    let mut then = Vec::new();
    before::defs(&mut then);
    assert!([Op::OldEncode, Op::OldDecode, Op::VideoH3].iter().all(|op| then.iter().any(|d| d.op == *op)));
    for d in &then {
        assert!(before::is(d.op) && !keys.contains(d.key) && def(d.op).key == d.key && def(d.op).cat.is_empty(), "{}", d.key);
    }
    assert!(offered().all(|d| !before::is(d.op)));
    // (an API model nothing can run is not offered, and its nodes in old files still open)
    let of_api = |d: &Def| matches!(d.does(), Does::Api(_));
    for d in defs().iter().filter(|d| of_api(d)) {
        let m = crate::media::catalog::model(d.key.strip_prefix("api-").unwrap()).unwrap();
        assert_eq!(d.cat.is_empty(), m.gone || !crate::media::runnable(lib.api, m), "{}", d.key);
    }
    assert!(defs().iter().filter(|d| d.cat.is_empty()).all(of_api), "nothing else is hidden");
    let api = crate::media::catalog().models.len();
    assert!(defs().iter().rev().take(api).all(|d| of_api(d) && n_api::maker(d.op).is_some()), "the API nodes are the last");
    // every number, text, switch and list of choices that are not files takes a wire, as its node's last inputs (the numbers', the
    // texts', the switches', the choices'), unless the node has an input of its own for it; nothing else is a
    // number's input; the services are not steps of a run, and take none
    for d in defs().iter().filter(|d| !service_op(d.op)) {
        let own = |k: &&str| !d.inputs.iter().any(|s| s.widget == Some(*k) && !s.socket);
        // (the parts of the guidance are one value of the request)
        let guides = |k: &&str| !matches!(d.key, "sample" | "move-figure") || !["guidance", "zero_steps", "apg_eta", "apg_momentum", "apg_threshold", "rescale", "norm"].contains(k);
        let numbers = d.widgets.iter().filter(|w| matches!(w, W::Int { .. } | W::Float { .. })).map(W::key).filter(guides);
        let texts = d.widgets.iter().filter(|w| matches!(w, W::Text { .. } | W::Color { .. }) && w.key() != PAGES).map(W::key).filter(own);
        let flags = d.widgets.iter().filter(|w| matches!(w, W::Toggle { .. }) && w.key() != STEP_PREVIEW).map(W::key).filter(own).filter(guides);
        let files = |w: &W| d.more(w.key()).is_some_and(|m| !m.lists.is_empty());
        // (what is some models' alone to choose from is chosen on the node; a voice's name, of the model's or one kept, can be told)
        let its_models: [(&str, &str); 0] = [];
        let choices = d.widgets.iter().filter(|w| matches!(w, W::Combo { src: Src::Fixed(_) | Src::Said(_), .. }) && (!files(w) || w.key() == "named") && !its_models.contains(&(d.key, w.key()))).map(W::key).filter(own).filter(guides);
        let mut sockets: Vec<&str> = d.inputs.iter().filter(|s| s.socket).map(|s| s.widget.unwrap()).collect();
        let mut wanted = numbers.chain(texts).chain(flags).chain(choices).collect::<Vec<_>>();
        // (their options stand in another order now, their inputs where files have them)
        if matches!(d.op, Op::AddNoise | Op::SolidMask) {
            sockets.sort_unstable();
            wanted.sort_unstable();
        }
        assert_eq!(sockets, wanted, "{}", d.key);
        assert!(d.inputs.iter().filter(|s| s.ty == Ty::Number).all(|s| s.socket || d.cat == "数值" || d.cat.is_empty()), "{}", d.key);
        assert!(d.inputs.iter().filter(|s| s.socket).all(|s| matches!(s.ty, Ty::Number | Ty::Text | Ty::Bool)), "{}", d.key);
        assert!(d.inputs.iter().skip_while(|s| !s.socket).all(|s| s.socket), "{}: the sockets come last", d.key);
        assert!(d.inputs.len() <= 127, "{}: one bit a wired input", d.key);
    }
    // MOSS-Image's colour and depth maps are pictures into the encoder; ControlNets, which are files of their own, have a node
    let names_of = |op: Op| def(op).inputs.iter().filter(|s| !s.socket).map(|s| s.name).collect::<Vec<_>>();
    let names = names_of(Op::Encode);
    assert_eq!(names, ["文本编码器", "VAE", "image_1", "image_2", "image_3", "image_4", "image_5", "image_6", "image_7", "image_8", "image_9", "image_10", "image_11", "image_12", "image_13", "image_14", "image_15", "image_16", "提示词", "负面提示词"]);
    // each encoder and decoder has what goes into the thing it is for; a video model's own what that model reads
    let mut h3 = names_of(Op::TextLtx);
    h3.retain(|n| *n != "前段视频");
    assert_eq!(names_of(Op::TextH3), h3);
    assert_eq!(names_of(Op::TextLtx), ["文本编码器", "视频 VAE", "音频 VAE", "首帧", "尾帧", "参考图1", "参考图2", "参考图3", "参考图4", "参考图5", "参考图6", "参考图7", "参考图8", "参考图9", "参考视频1", "参考视频2", "参考视频3", "参考音频1", "参考音频2", "参考音频3", "前段视频", "跟随音频", "提示词", "负面提示词"]);
    assert_eq!(names_of(Op::EncodeAudio), ["文本编码器", "音频 VAE", "参考音频", "提示词", "负面提示词"]);
    assert_eq!([Op::VaeEncode, Op::VaeEncodeVideo, Op::VaeEncodeAudio].map(names_of), [vec!["图像", "VAE"], vec!["视频", "音频", "视频 VAE", "音频 VAE"], vec!["音频", "音频 VAE", "Latent"]]);
    assert_eq!([Op::VaeDecode, Op::VaeDecodeVideo, Op::VaeDecodeAudio].map(names_of), [vec!["Latent", "VAE"], vec!["Latent", "视频 VAE", "音频 VAE"], vec!["Latent", "音频 VAE"]]);
    // ... whatever the model
    let fixed = [Op::Encode, Op::TextH3, Op::TextLtx, Op::EncodeAudio, Op::VaeEncode, Op::VaeEncodeVideo, Op::VaeEncodeAudio, Op::Sample, Op::VaeDecode, Op::VaeDecodeVideo, Op::VaeDecodeAudio];
    assert!(fixed.iter().all(|op| def(*op).inputs.iter().filter(|s| !s.socket && s.widget.is_none()).all(|s| s.show.is_none())));
    assert!(defs().iter().all(|d| of_api(d) || ["control-net", "map-control"].contains(&d.key) || !d.key.contains("control")));
}

/// Load Image's pages of a PDF, which are its file's: no wire's.
const PAGES: &str = "pdf_pages";

#[test]
fn wires_join_equal_types_only_and_never_loop() {
    let mut g = Graph::default();
    let load = g.add(Op::LoadImage, 0.0, 0.0);
    let c = add_chain(&mut g, 400.0, 0.0, "moss");
    let image_1 = port(Op::Encode, "image_1").unwrap();
    g.connect(load, 1, c.enc, image_1).expect("a mask onto a picture input: a grey picture");
    g.connect(load, 0, c.enc, image_1).unwrap();
    let lm = g.add(Op::LatentMask, 700.0, 400.0);
    assert!(g.connect(load, 0, lm, lmask::mask()).is_err(), "a picture onto a mask input: which of its channels?");
    g.connect(load, 1, lm, lmask::mask()).unwrap();
    assert!(g.connect(load, 0, lm, lmask::latent()).is_err(), "a picture onto a latent");
    assert!(g.connect(c.lat, 0, c.smp, smp::pos()).is_err(), "a latent onto a condition");
    assert!(g.connect(c.te, 0, c.enc, port(Op::Encode, "vae").unwrap()).is_err(), "a text encoder onto a VAE");
    let t = g.add(Op::TextBox, 0.0, 400.0);
    g.connect(t, 0, c.enc, port(Op::Encode, "prompt").unwrap()).unwrap();
    g.connect(t, 0, c.enc, port(Op::Encode, "negative").unwrap()).unwrap();
    assert!(g.connect(c.dec, 0, c.enc, image_1 + 1).is_err(), "a loop");
    // a sampled latent into another sampler (second pass)
    let smp2 = g.add(Op::Sample, 1100.0, 400.0);
    g.connect(c.smp, 0, smp2, smp::latent()).unwrap();
    assert!(g.connect(smp2, 0, c.smp, smp::latent()).is_err(), "a loop");
    let out = g.add(Op::Preview, 1800.0, 0.0);
    g.connect(c.dec, 0, out, 0).unwrap();
    // (Preview takes anything, on its one input)
    assert_eq!(g.input_for(out, Ty::Mask), Some(0));
    assert_eq!(g.input_for(out, Ty::Text), Some(0));
    let t2 = g.add(Op::TextBox, 1500.0, 300.0);
    g.connect(t2, 0, out, 0).unwrap();
    assert_eq!(g.input_of(out, 0), Some((t2, 0)), "a new wire replaces the old");
    assert_eq!(g.input_for(c.enc, Ty::Image), Some(image_1 + 1), "the next picture");
    assert_eq!(g.wires.iter().filter(|w| w.to == c.smp).count(), 4, "model, both conditions, latent");
}

#[test]
fn a_run_makes_only_what_leads_to_an_output() {
    let mut g = Graph::default();
    let load = g.add(Op::LoadImage, 0.0, 0.0);
    let adj = g.add(Op::AdjustColor, 300.0, 0.0);
    let out = g.add(Op::Preview, 600.0, 0.0);
    let stray = g.add(Op::Resize, 300.0, 300.0);
    g.connect(load, 0, adj, 0).unwrap();
    g.connect(adj, 0, out, 0).unwrap();
    g.connect(load, 0, stray, 0).unwrap();
    assert_eq!(g.order(None), vec![load, adj, out]);
    assert_eq!(g.order(Some(stray)), vec![load, stray]);
    // a chain: loaders, encoder and latent before the sampler, the decoder last (it is an output of its own)
    let mut g = Graph::default();
    let c = add_chain(&mut g, 0.0, 0.0, "qwen");
    let o = g.order(None);
    let at = |id: u64| o.iter().position(|x| *x == id).unwrap();
    assert_eq!(o.len(), 7);
    assert!(at(c.te) < at(c.enc) && at(c.enc) < at(c.smp) && at(c.model) < at(c.smp) && at(c.lat) < at(c.smp) && at(c.smp) < at(c.dec));
}

#[test]
fn hits_slots_widgets_lora_rows_and_cells() {
    let mut g = Graph::default();
    let id = g.add(Op::LoadModel, 100.0, 50.0);
    let s = g.add(Op::Sample, 600.0, 50.0);
    g.node_mut(id).unwrap().params.insert("loras".into(), json!([["a.safetensors", 0.8]]));
    let n = g.node(id).unwrap();
    let gm = geom(n);
    assert_eq!(g.hit(gm.outputs[0].0, gm.outputs[0].1, 8.0), Hit::Output(id, 0));
    let sg = geom(g.node(s).unwrap());
    assert_eq!(g.hit(sg.inputs[0].0, sg.inputs[0].1, 8.0), Hit::Input(s, 0));
    assert_eq!(g.hit(gm.x + 50.0, gm.y + 10.0, 8.0), Hit::Title(id));
    let (i, r) = sg.widgets.iter().find(|(i, _)| def(Op::Sample).widgets[*i].key() == "steps").copied().unwrap();
    assert_eq!(g.hit(r.x + 2.0, r.y + 5.0, 8.0), Hit::Widget(s, i, Part::Dec));
    assert_eq!(g.hit(r.right() - 2.0, r.y + 5.0, 8.0), Hit::Widget(s, i, Part::Inc));
    let (li, lr) = gm.widgets.iter().find(|(i, _)| matches!(def(n.op).widgets[*i], W::Loras { .. })).copied().unwrap();
    assert_eq!(lr.h, WIDGET_H * 2.0, "a row per LoRA and one to add, nothing between them");
    let rows = lora_row_rects(lr, 1);
    let (name, strength, remove) = lora_parts(rows[0]);
    assert_eq!(g.hit(name.x + 5.0, name.y + 5.0, 8.0), Hit::Lora(id, li, 0, LoraPart::Name));
    assert_eq!(g.hit(strength.x + 3.0, strength.y + 5.0, 8.0), Hit::Lora(id, li, 0, LoraPart::Dec));
    assert_eq!(g.hit(strength.x + strength.w * 0.5, strength.y + 5.0, 8.0), Hit::Lora(id, li, 0, LoraPart::Strength));
    assert_eq!(g.hit(remove.x + 5.0, remove.y + 5.0, 8.0), Hit::Lora(id, li, 0, LoraPart::Remove));
    assert_eq!(g.hit(rows[1].x + 30.0, rows[1].y + 5.0, 8.0), Hit::Lora(id, li, 1, LoraPart::Add));
    assert_eq!(g.hit(gm.x + gm.w - 3.0, gm.y + gm.h - 3.0, 8.0), Hit::Resize(id, R | B));
    assert_eq!(g.hit(gm.x - 2.0, gm.y + gm.h * 0.5 + 7.0, 8.0), Hit::Resize(id, L), "the left edge, between slots");
    assert_eq!(g.hit(gm.x + gm.w * 0.5, gm.y + gm.h + 2.0, 8.0), Hit::Resize(id, B));
    assert_eq!(g.hit(gm.x + 1.0, gm.y + 1.0, 8.0), Hit::Resize(id, L | T));
    // (inside, the band is the node's padding: its options start where it ends)
    let mid = gm.y + gm.h * 0.5 + 7.0;
    assert_eq!(g.hit(gm.x + PAD - 0.5, mid, 8.0), Hit::Resize(id, L), "the padding is the band");
    assert_eq!(g.hit(gm.x + gm.w - PAD + 0.5, mid, 8.0), Hit::Resize(id, R));
    assert!(!matches!(g.hit(gm.x + PAD + 0.5, mid, 8.0), Hit::Resize(..)), "past the padding: no edge");
    assert_eq!(g.hit(gm.x + gm.w * 0.5, gm.y + gm.h - PAD + 0.5, 8.0), Hit::Resize(id, B));
    assert!(!matches!(g.hit(gm.x + gm.w * 0.5, gm.y + gm.h - PAD - 0.5, 8.0), Hit::Resize(..)));
    let (_, last) = *gm.widgets.last().unwrap();
    assert_eq!(gm.y + gm.h - last.bottom(), PAD, "the room under the options is the padding");
    assert_eq!((last.x - gm.x, gm.x + gm.w - last.right()), (PAD, PAD));
    assert!(!matches!(g.hit(last.x + 1.0, last.bottom() - 1.0, 8.0), Hit::Resize(..)), "a corner reaches no further in than the edges");
    assert_eq!(g.hit(gm.x - 300.0, gm.y, 8.0), Hit::Empty);

    // Load Image: its one picture fills the preview
    let mut app = demo_app();
    let load = app.graph.add(Op::LoadImage, 0.0, 0.0);
    assert_eq!(cell_count(app.graph.node(load).unwrap()), 0);
    picture(&mut app, load, 40, 30, 0.1);
    let n = app.graph.node(load).unwrap();
    let cs = cells(cell_count(n), geom(n).preview.unwrap());
    assert_eq!(cs.len(), 1);
    assert_eq!(app.graph.hit(cs[0].x + cs[0].w * 0.5, cs[0].y + cs[0].h * 0.5, 8.0), Hit::Cell(load, 0));
    // the encoder's prompt box: its input on the node's edge, by its middle, none to press while nothing is wired; wired,
    // the box is one row, as wide as before, the slot by it
    let e = app.graph.add(Op::Encode, 600.0, 400.0);
    let prompt = port(Op::Encode, "prompt").unwrap();
    let gm = geom(app.graph.node(e).unwrap());
    let (pi, pr) = gm.widgets.iter().find(|(i, _)| def(Op::Encode).widgets[*i].key() == "prompt").copied().unwrap();
    let (dx, dy) = gm.inputs[prompt];
    assert!(dx == gm.x && (dy - (pr.y + pr.h * 0.5)).abs() < 0.01, "the slot on the node's edge, by the box's middle");
    assert!(pr.h > WIDGET_H * 2.0);
    assert!(app.graph.node(e).unwrap().idle_socket(prompt));
    assert_ne!(app.graph.hit(dx, dy, 8.0), Hit::Input(e, prompt));
    let t = app.graph.add(Op::TextBox, 0.0, 400.0);
    app.graph.connect(t, 0, e, prompt).unwrap();
    let gm = geom(app.graph.node(e).unwrap());
    let r = gm.widgets.iter().find(|(i, _)| *i == pi).unwrap().1;
    assert_eq!((r.x, r.w, r.h), (pr.x, pr.w, WIDGET_H));
    let (dx, dy) = gm.inputs[prompt];
    assert!((dy - (r.y + r.h * 0.5)).abs() < 0.01);
    assert_eq!(app.graph.hit(dx, dy, 8.0), Hit::Input(e, prompt));
}

#[test]
fn local_nodes_show_their_own_widgets_only() {
    let mut app = demo_app();
    let shown = |app: &mut App, id: u64| {
        refresh_families(app);
        shown_parts(app, id).2
    };
    // (one option says which of the others there are)
    let mut a = app.graph.add(Op::Resize, 0.0, 0.0);
    let with = |app: &mut App, id: u64, key: &str, v: &str| {
        set(app, id, key, json!(v));
        shown(app, id)
    };
    assert_eq!(shown(&mut app, a), ["mode", "width", "height", "fit", "multiple", "method"]);
    assert_eq!(with(&mut app, a, "fit", "填充"), ["mode", "width", "height", "fit", "color", "multiple", "method"]);
    let mask = app.graph.add(Op::SolidMask, -400.0, 0.0);
    app.graph.connect(mask, 0, a, 0).unwrap();
    assert_eq!(shown(&mut app, a), ["mode", "width", "height", "fit", "multiple", "method"], "a mask is filled with black");
    assert_eq!(with(&mut app, a, "mode", "最短边"), ["mode", "side", "multiple", "method"]);
    a = app.graph.add(Op::ImageCrop, 0.0, 150.0);
    assert_eq!(shown(&mut app, a), ["mode", "x", "y", "width", "height"]);
    assert_eq!(with(&mut app, a, "mode", "随机"), ["mode", "width", "height", "seed"]);
    assert_eq!(with(&mut app, a, "mode", "遮罩范围"), ["mode", "padding"]);
    let b = app.graph.add(Op::ExpandCanvas, 0.0, 300.0);
    assert_eq!(shown(&mut app, b), ["mode", "left", "top", "right", "bottom", "fill", "color", "feather"]);
    set(&mut app, b, "fill", json!("镜像"));
    assert_eq!(with(&mut app, b, "mode", "取整到倍数"), ["mode", "multiple", "fill", "feather"]);
    let c = app.graph.add(Op::Preview, 0.0, 600.0);
    assert!(shown(&mut app, c).is_empty());
    let d = app.graph.add(Op::SaveAny, 0.0, 900.0);
    assert_eq!(shown(&mut app, d), ["prefix"]);
    let e = app.graph.add(Op::LoadImage, 0.0, 1200.0);
    assert_eq!(shown(&mut app, e), ["image", "upload"]);
    let f = app.graph.add(Op::VideoSplit, 0.0, 1500.0);
    assert_eq!(shown(&mut app, f), ["pick", "start", "every", "most"]);
}

/// The slots and widgets a node shows.
pub(super) fn shown_parts(app: &App, id: u64) -> (Vec<&'static str>, Vec<&'static str>, Vec<&'static str>) {
    let n = app.graph.node(id).unwrap();
    let d = def(n.op);
    let gm = geom(n);
    // (a number widget's input with no wire has no dot)
    let ins = d.inputs.iter().enumerate().filter(|(i, _)| !gm.inputs[*i].0.is_nan() && !n.idle_socket(*i)).map(|(_, s)| s.name).collect();
    let outs = d.outputs.iter().enumerate().filter(|(i, _)| !gm.outputs[*i].0.is_nan()).map(|(_, s)| s.name).collect();
    let ws = gm.widgets.iter().map(|(i, _)| d.widgets[*i].key()).collect();
    (ins, outs, ws)
}

#[test]
fn each_family_has_its_encoder_and_the_chain_shows_what_it_uses() {
    let mut app = demo_app();
    // MOSS-Image: the loader starts on the family's first model; pictures, colour and depth maps, a negative
    let c = add_chain(&mut app.graph, 0.0, 0.0, "moss");
    refresh_families(&mut app);
    assert_eq!(app.graph.node(c.model).unwrap().text("dit"), "moss_image_sft_int8_convrot.safetensors");
    for id in [c.model, c.te, c.vae, c.enc, c.lat, c.smp, c.dec] {
        assert_eq!(app.graph.node(id).unwrap().family(), "moss", "{:?}", app.graph.node(id).unwrap().op);
    }
    let (ins, outs, ws) = shown_parts(&app, c.enc);
    assert_eq!(ins, ["文本编码器", "VAE", "image_1"]);
    assert_eq!(outs, ["正面条件", "负面条件"]);
    assert_eq!(ws, ["prompt", "negative", "layout", "_advanced"]);
    // a picture wired: the next one's dot, and the edit format
    let load = app.graph.add(Op::LoadImage, -400.0, 0.0);
    app.graph.connect(load, 0, c.enc, port(Op::Encode, "image_1").unwrap()).unwrap();
    refresh_families(&mut app);
    let (ins, _, ws) = shown_parts(&app, c.enc);
    assert_eq!(ins, ["文本编码器", "VAE", "image_1", "image_2"]);
    assert_eq!(ws, ["prompt", "negative", "edit_format", "layout", "_advanced"]);
    let (ins, _, ws) = shown_parts(&app, c.smp);
    assert_eq!(ins, ["模型", "正面条件", "负面条件", "Latent"]);
    assert!(ws.contains(&"cfg") && ws.contains(&"steps") && ws.contains(&"sampler"));
    // (what a model computes in: in its loader's line)
    assert!([c.enc, c.smp, c.dec].iter().all(|id| !shown_parts(&app, *id).2.contains(&"args")));
    assert_eq!((shown_parts(&app, c.te).2, shown_parts(&app, c.vae).2), (vec!["te", REST], vec!["vae", REST]));
    // Krea 2: text, and pictures for its LoRAs
    let k = add_chain(&mut app.graph, 0.0, 900.0, "krea");
    refresh_families(&mut app);
    assert_eq!(app.graph.node(k.model).unwrap().text("dit"), "krea2_turbo_int8_convrot.safetensors");
    let (ins, outs, _) = shown_parts(&app, k.enc);
    assert_eq!((ins, outs), (vec!["文本编码器", "VAE", "image_1"], vec!["正面条件", "负面条件"]));
    assert!(app.graph.input_of(k.enc, 0) == Some((k.te, 0)));
    // Ideogram: boxes in its caption, a negative with CFG
    let i = add_chain(&mut app.graph, 0.0, 1800.0, "ideogram");
    refresh_families(&mut app);
    let (ins, outs, ws) = shown_parts(&app, i.enc);
    assert_eq!((ins, outs, ws), (vec!["文本编码器", "VAE", "image_1"], vec!["正面条件", "负面条件"], vec!["prompt", "negative", "layout", "_advanced"]));
    let (ins, _, ws) = shown_parts(&app, i.smp);
    assert_eq!(ins, ["模型", "正面条件", "负面条件", "Latent"]);
    assert!(ws.contains(&"cfg") && ws.contains(&"steps"));
    // the sampler follows its model: another family's model in the loader, that family's widgets
    set_param(&mut app, i.model, "dit", json!("krea2_turbo_bf16.safetensors"));
    refresh_families(&mut app);
    assert_eq!(app.graph.node(i.smp).unwrap().family(), "krea");
    assert!(shown_parts(&app, i.smp).2.contains(&"cfg"));
    // a figure that moves: SCAIL-2's own inputs, whatever is wired
    let v = app.graph.add(Op::MoveFigure, 0.0, 2700.0);
    refresh_families(&mut app);
    let (ins, outs, _) = shown_parts(&app, v);
    assert_eq!((&ins[..5], outs), (&["模型", "文本编码器", "VAE", "图像", "视频"][..], vec!["视频"]));
    let te = app.graph.add(Op::LoadTe, -400.0, 2900.0);
    app.graph.connect(te, 0, v, port(Op::MoveFigure, "te").unwrap()).unwrap();
    refresh_families(&mut app);
    assert!(def(Op::MoveFigure).widget("args").is_none() && def(Op::LoadModel).widget("args").is_some());
    assert_eq!(choices(&app, "te", app.graph.node(te).unwrap()), vec![String::new(), "umt5_xxl_fp8_e4m3fn_scaled.safetensors".to_owned()]);
}

#[test]
fn a_chain_becomes_the_backends_graph() {
    let mut app = demo_app();
    let (c, out) = chain_out(&mut app.graph, 0.0, 0.0, "moss");
    let words = app.graph.add(Op::TextBox, -400.0, 0.0);
    app.graph.connect(words, 0, c.enc, port(Op::Encode, "prompt").unwrap()).unwrap();
    set(&mut app, words, "text", json!("hills"));
    set(&mut app, c.enc, "prompt", json!("not sent: a text is wired"));
    set(&mut app, c.enc, "negative", json!("blurry"));
    set(&mut app, c.model, "loras", json!([["moss_ink_wash_style.safetensors", 0.8], ["", 1.0]]));
    set(&mut app, c.model, "args", json!("--act fp8"));
    set(&mut app, c.lat, "width", json!(768.0));
    set(&mut app, c.smp, "seed", json!(5.0));
    set(&mut app, c.lat, "batch_size", json!(2.0));
    set(&mut app, c.smp, "steps", json!(8.0));
    refresh_families(&mut app);
    let (dec, req) = run_and_send(&mut app, c.dec);
    assert_eq!(out_list(&app, c.dec, 0).len(), 2, "批量 2");
    assert_eq!(app.graph.node(out).unwrap().shown.len(), 2);
    assert_eq!(req["outputs"], json!([[dec, 0]]), "pictures: its model makes no video");
    assert_eq!(req["preview"], json!(true));
    let d = &req["nodes"][&dec];
    assert_eq!(d["type"], "vae-decode");
    let (_, s) = linked(&req, &d["inputs"]["latent"]);
    let (_, vae) = linked(&req, &d["inputs"]["vae"]);
    assert_eq!((vae["type"].as_str(), vae["inputs"]["vae"].as_str()), (Some("load-vae"), None), "no VAE chosen: the backend's");
    assert_eq!(s["type"], "sample");
    assert_eq!((s["inputs"]["seed"].clone(), s["inputs"]["steps"].clone()), (json!(5), json!(8)));
    assert!(s["inputs"].get("control").is_none() && s["inputs"].get("count").is_none(), "the seed's dice is this machine's; how many is the latent's");
    let (_, m) = linked(&req, &s["inputs"]["model"]);
    assert_eq!(m["inputs"], json!({"dit": "moss_image_sft_int8_convrot.safetensors", "loras": [["moss_ink_wash_style.safetensors", 0.8]], "args": "--act fp8"}), "the file, and what it computes in");
    assert_eq!((s["inputs"].get("args"), s["inputs"].get("cache_blocks"), s["inputs"].get("cache_steps")), (None, None, None));
    let (_, l) = linked(&req, &s["inputs"]["latent"]);
    assert_eq!((l["type"].as_str(), l["inputs"]["width"].clone(), l["inputs"]["batch_size"].clone()), (Some("empty-latent"), json!(768), json!(2)));
    let (pid, pos) = linked(&req, &s["inputs"]["positive"]);
    let (nid, _) = linked(&req, &s["inputs"]["negative"]);
    assert_eq!((pid.clone(), s["inputs"]["positive"][1].clone(), s["inputs"]["negative"][1].clone()), (nid, json!(0), json!(1)), "one encoder, both outputs");
    assert_eq!(pos["type"], "text-encode", "as it stands in the library: which model's it is the backend's to know");
    assert!(pos["inputs"].get("prompt").is_some_and(Value::is_array), "the prompt is the text node's");
    assert_eq!(pos["inputs"]["negative"], json!("blurry"));
    let (_, t) = linked(&req, &pos["inputs"]["prompt"]);
    assert_eq!(t, &json!({"type": "text", "inputs": {"value": ["hills"]}}));
    let (_, te) = linked(&req, &pos["inputs"]["te"]);
    assert_eq!(te["type"], "load-te");
    assert_eq!(req["nodes"].as_object().unwrap().len(), 8, "loaders, text, encoder, latent, sampler, decoder");
    // the same graph is the same request, node for node: the backend makes again only what changed
    let (dec2, again) = sent(&app, c.dec);
    assert_eq!((dec2, &again), (dec.clone(), &req));
    set(&mut app, c.smp, "seed", json!(6.0));
    let (dec3, other) = run_and_send(&mut app, c.dec);
    assert_ne!(dec3, dec);
    let changed: Vec<&String> = other["nodes"].as_object().unwrap().keys().filter(|k| req["nodes"].get(k.as_str()).is_none()).collect();
    assert_eq!(changed.len(), 2, "the sampler and the decoder: {changed:?}");
}

#[test]
fn a_second_sampler_a_mask_and_control_maps_are_composed_from_nodes() {
    let mut app = demo_app();
    let (c, _) = chain_out(&mut app.graph, 0.0, 0.0, "moss");
    // second pass: the sampled latent into a second sampler (another model, half the noise), then decoded
    let smp2 = app.graph.add(Op::Sample, 1100.0, 400.0);
    let model2 = app.graph.add(Op::LoadModel, 700.0, 600.0);
    app.graph.connect(model2, 0, smp2, smp::model()).unwrap();
    app.graph.connect(c.enc, 0, smp2, smp::pos()).unwrap();
    app.graph.connect(c.enc, 1, smp2, smp::neg()).unwrap();
    app.graph.connect(c.smp, 0, smp2, smp::latent()).unwrap();
    app.graph.connect(smp2, 0, c.dec, dec::latent()).unwrap();
    set(&mut app, model2, "dit", json!("MOSS-Image-SFT-FP8.safetensors"));
    set(&mut app, smp2, "denoise", json!(0.5));
    refresh_families(&mut app);
    let (dec, req) = run_and_send(&mut app, c.dec);
    let (_, s2) = linked(&req, &req["nodes"][&dec]["inputs"]["latent"]);
    assert_eq!(s2["inputs"]["denoise"], json!(0.5));
    let (_, s1) = linked(&req, &s2["inputs"]["latent"]);
    assert_eq!(s1["type"], "sample");
    let (_, m1) = linked(&req, &s1["inputs"]["model"]);
    let (_, m2) = linked(&req, &s2["inputs"]["model"]);
    assert_ne!(m1, m2);
    // inpainting: a picture through VAE Encode and Latent Mask; the colour map is a picture into the encoder, the control
    // LoRA is the loader's
    let load = app.graph.add(Op::LoadImage, -400.0, 600.0);
    picture(&mut app, load, 64, 48, 0.3);
    let venc = app.graph.add(Op::VaeEncode, 400.0, 700.0);
    let lm = app.graph.add(Op::LatentMask, 700.0, 800.0);
    let mask = app.graph.add(Op::SolidMask, 400.0, 900.0);
    let g = &mut app.graph;
    g.connect(load, 0, venc, venc::image()).unwrap();
    g.connect(c.vae, 0, venc, venc::vae()).unwrap();
    g.connect(venc, 0, lm, lmask::latent()).unwrap();
    g.connect(mask, 0, lm, lmask::mask()).unwrap();
    g.connect(lm, 0, c.smp, smp::latent()).unwrap();
    // (the colour map: a node between the encoder and the sampler)
    let maps = g.add(Op::MapControl, 300.0, -300.0);
    g.connect(c.enc, 0, maps, port(Op::MapControl, "positive").unwrap()).unwrap();
    g.connect(load, 0, maps, port(Op::MapControl, "color").unwrap()).unwrap();
    g.connect(maps, 0, c.smp, smp::pos()).unwrap();
    g.node_mut(mask).unwrap().params.extend(params(&[("value", json!(1.0)), ("width", json!(64.0)), ("height", json!(48.0))]));
    g.node_mut(maps).unwrap().params.insert("strength".into(), json!(0.7));
    g.node_mut(c.model).unwrap().params.insert("loras".into(), json!([["moss_image_color_depth_control.safetensors", 1.0]]));
    let (dec, req) = run_and_send(&mut app, c.dec);
    let (_, s2) = linked(&req, &req["nodes"][&dec]["inputs"]["latent"]);
    let (_, s1) = linked(&req, &s2["inputs"]["latent"]);
    let (_, lm_n) = linked(&req, &s1["inputs"]["latent"]);
    assert_eq!(lm_n["type"], "latent-mask");
    let (_, v) = linked(&req, &lm_n["inputs"]["latent"]);
    let (_, m) = linked(&req, &lm_n["inputs"]["mask"]);
    assert_eq!(v["type"], "vae-encode");
    let (pid, px) = linked(&req, &v["inputs"]["image"]);
    assert!(pid.starts_with("px") && px["type"] == "image" && px["inputs"]["data"][0].as_str().unwrap().starts_with("data:image/png;base64,"));
    assert_eq!(m["type"], "image", "a mask goes in as a picture");
    let (_, e) = linked(&req, &s1["inputs"]["positive"]);
    let (cid, _) = linked(&req, &e["inputs"]["color"]);
    assert_eq!(cid, pid, "the same picture, one node");
    assert_eq!((&e["type"], &e["inputs"]["strength"]), (&json!("map-control"), &json!(0.7)));
    let (_, ml) = linked(&req, &s1["inputs"]["model"]);
    assert_eq!(ml["inputs"]["loras"], json!([["moss_image_color_depth_control.safetensors", 1.0]]));
}

#[test]
fn nodes_the_engine_runs_whole_ask_the_backend_themselves() {
    let mut app = demo_app();
    let load = app.graph.add(Op::LoadImage, 0.0, 0.0);
    picture(&mut app, load, 40, 30, 0.2);
    let up = app.graph.add(Op::Upscale, 400.0, 0.0);
    let m = app.graph.add(Op::LoadModel, 0.0, 400.0);
    let out = app.graph.add(Op::Preview, 800.0, 0.0);
    app.graph.connect(load, 0, up, port(Op::Upscale, "image").unwrap()).unwrap();
    app.graph.connect(m, 0, up, port(Op::Upscale, "model").unwrap()).unwrap();
    app.graph.connect(up, 0, out, 0).unwrap();
    set(&mut app, up, "scale", json!("4"));
    set(&mut app, up, "seed", json!(3.0));
    set(&mut app, up, "control", json!("固定"));
    refresh_families(&mut app);
    assert_eq!(app.graph.node(m).unwrap().text("dit"), "Kandinsky-ImageSR-2.0-INT8-ConvRot.safetensors");
    let (id, req) = run_and_send(&mut app, up);
    let n = &req["nodes"][&id];
    assert_eq!((n["type"].as_str(), n["inputs"]["scale"].clone(), n["inputs"]["seed"].clone()), (Some("upscale"), json!("4"), json!(3)));
    assert_eq!(linked(&req, &n["inputs"]["model"]).1["inputs"]["dit"], "Kandinsky-ImageSR-2.0-INT8-ConvRot.safetensors");
    assert_eq!(app.graph.node(out).unwrap().shown.len(), 1);
    assert_eq!(out_list(&app, up, 0)[0].w, 80, "the demo's made-up upscale");
}

/// A model for something else wired to it does not go in, and a video is no picture.
#[test]
fn the_upscale_node_takes_pictures() {
    let mut app = demo_app();
    let (up, m, film) = (app.graph.add(Op::Upscale, 400.0, 0.0), app.graph.add(Op::LoadModel, 0.0, 400.0), app.graph.add(Op::LoadVideo, 0.0, 0.0));
    app.graph.connect(m, 0, up, port(Op::Upscale, "model").unwrap()).unwrap();
    refresh_families(&mut app);
    assert!(choices(&app, "dit", app.graph.node(m).unwrap()).len() > 10, "a loader lists all there is");
    assert_eq!(app.graph.node(m).unwrap().text("dit"), "Kandinsky-ImageSR-2.0-INT8-ConvRot.safetensors", "and starts with one that enlarges");
    assert!(app.graph.connect(film, 0, up, port(Op::Upscale, "image").unwrap()).is_err());
    assert_eq!(shown_parts(&app, up), (vec!["模型", "VAE", "图像"], vec!["图像"], vec!["scale", "creativity", "seed", "_advanced"]));
}

#[test]
fn text_generation_streams_into_what_it_feeds_and_hands_on_both_texts() {
    let mut app = demo_app();
    let llm = app.graph.add(Op::LoadLlm, 0.0, 0.0);
    let tg = app.graph.add(Op::TextGen, 400.0, 0.0);
    let (think, reply) = (app.graph.add(Op::Preview, 800.0, 0.0), app.graph.add(Op::Preview, 800.0, 400.0));
    let up = app.graph.add(Op::TextBox, 800.0, 800.0);
    app.graph.connect(llm, 0, tg, port(Op::TextGen, "llm").unwrap()).unwrap();
    app.graph.connect(tg, 0, think, 0).unwrap();
    app.graph.connect(tg, 1, reply, 0).unwrap();
    app.graph.connect(tg, 1, up, 0).unwrap();
    let last = app.graph.add(Op::Preview, 1200.0, 800.0);
    app.graph.connect(up, 0, last, 0).unwrap();
    // (its loader lists the language models: the folders korat-llm runs, then the files with their lm_head)
    assert_eq!(choices(&app, "model", app.graph.node(llm).unwrap()), ["", "Qwen4-35B-A3B", "Qwen3.5-9B", "Qwen3-Coder-Next", "Qwen3-Next-80B-A3B-Thinking", "Qwen3.8-27B-Q4_K_M.gguf", "NemoChonk-Nano-95B", "qwen3vl_8b_int8_convrot.safetensors", "qwen3.5_9b_bf16.safetensors"]);
    assert_eq!(choice_hint(&app, app.graph.node(llm).unwrap(), "model", "Qwen4-35B-A3B").as_deref(), Some("qwen4_moe · korat-llm store"));
    assert_eq!(choice_hint(&app, app.graph.node(llm).unwrap(), "model", "Qwen3.8-27B-Q4_K_M.gguf").as_deref(), Some("文件不完整（没下载完？）"));
    set(&mut app, tg, "prompt", json!("a cat"));
    set(&mut app, llm, "args", json!("--dense int8\n--spec mtp:3"));
    set(&mut app, tg, "args", json!("--temp 0.7"));
    let (id, req) = run_and_send(&mut app, tg);
    let n = &req["nodes"][&id];
    // (the line as it is typed: what is in it is the backend's to know)
    assert_eq!((n["type"].as_str(), n["inputs"]["prompt"].as_str(), n["inputs"]["args"].as_str()), (Some("text-gen"), Some("a cat"), Some("--temp 0.7")));
    let loader = linked(&req, &n["inputs"]["llm"]).1;
    assert_eq!((loader["type"].as_str(), loader["inputs"]["args"].as_str()), (Some("load-llm"), Some("--dense int8\n--spec mtp:3")));
    assert_eq!(n["inputs"].as_object().unwrap().keys().filter(|k| !["llm", "prompt", "system", "args"].contains(&k.as_str())).count(), 0, "{n}");
    let word = app.graph.add(Op::TextBox, 0.0, 800.0);
    app.graph.connect(word, 0, tg, port(Op::TextGen, "args").unwrap()).unwrap();
    set(&mut app, word, "text", json!("--temp 0"));
    let (_, req) = run_and_send(&mut app, tg);
    // (one text wired in goes in as it is typed)
    let of = |req: &Value| req["nodes"].as_object().unwrap().values().find(|n| n["type"] == "text-gen").map(|n| n["inputs"]["args"].clone()).unwrap();
    assert_eq!(of(&req), "--temp 0");
    // (asked at every run: whether the answer would be another one is the backend's to know. What stands behind it goes by the text it got)
    enqueue(&mut app, None, None, 1);
    settle(&mut app);
    assert_eq!((state(&app, tg), state(&app, llm), state(&app, up)), (State::Done, State::Cached, State::Cached));
    // the previews show both texts, whole; what the reply feeds got it once it was all there
    assert_eq!(app.graph.node(think).unwrap().texts, ["Thinking about \"a cat\"."]);
    assert_eq!(app.graph.node(reply).unwrap().texts, ["5 characters."]);
    assert!(matches!(app.graph.node(tg).unwrap().outs.as_slice(), [Some(Data::Text(a)), Some(Data::Text(b))] if a.len() == 1 && b.len() == 1));
    assert_eq!(app.graph.node(last).unwrap().texts, ["5 characters."]);
}

#[test]
fn queue_snapshots_the_widgets_and_seeds_move_on() {
    let mut app = demo_app();
    let (c, _) = chain_out(&mut app.graph, 0.0, 0.0, "moss");
    set(&mut app, c.enc, "prompt", json!("hills"));
    set(&mut app, c.smp, "seed", json!(5.0));
    // (a fixed seed: every run the same)
    enqueue(&mut app, None, None, 2);
    assert_eq!(app.graph.node(c.smp).unwrap().num("seed"), Some(5.0));
    let queued: Vec<Value> = app.graph.queue.iter().map(|q| q.snap[&c.smp].params["seed"].clone()).collect();
    assert_eq!(queued, vec![json!(5.0)]);
    settle(&mut app);
    app.graph.done.clear();
    // (the dice lit: each run its own seed, drawn after it is queued)
    set(&mut app, c.smp, "seed", json!(7.0));
    set(&mut app, c.smp, SEED_CONTROL, json!(SEED_RANDOM));
    enqueue(&mut app, None, None, 3);
    assert_eq!(app.graph.run.as_ref().unwrap().snap[&c.smp].params["seed"], json!(7.0), "the first run: the seed shown when 运行 was pressed");
    let mut seeds: Vec<Value> = app.graph.queue.iter().map(|q| q.snap[&c.smp].params["seed"].clone()).collect();
    seeds.push(json!(app.graph.node(c.smp).unwrap().num("seed")));
    assert!(seeds.iter().all(|s| *s != json!(7.0)), "{seeds:?}");
    seeds.dedup();
    assert_eq!(seeds.len(), 3, "each its own");
    settle(&mut app);
    assert_eq!(app.graph.done.len(), 3);
    assert!(app.graph.done.iter().all(|d| d.ok), "{:?}", app.graph.note);
    // fixed: nothing changed, nothing is made again
    set(&mut app, c.smp, "control", json!("固定"));
    enqueue(&mut app, None, None, 1);
    settle(&mut app);
    enqueue(&mut app, None, None, 1);
    settle(&mut app);
    for id in [c.model, c.enc, c.smp, c.dec] {
        assert_eq!(state(&app, id), State::Cached);
    }
    // a new prompt: the encoder and what follows are made again, the loaders are kept
    set(&mut app, c.enc, "prompt", json!("sea"));
    enqueue(&mut app, None, None, 1);
    settle(&mut app);
    assert_eq!((state(&app, c.model), state(&app, c.enc), state(&app, c.dec)), (State::Cached, State::Done, State::Done));
}

/// VAE Decode's switch for each step's picture.
const STEP_PREVIEW: &str = "step_preview";

#[test]
fn step_preview_is_how_the_decoder_follows_its_request() {
    let mut app = demo_app();
    let (c, _) = chain_out(&mut app.graph, 0.0, 0.0, "moss");
    refresh_families(&mut app);
    let dp = |app: &App| app.graph.node(c.dec).unwrap().params.clone();
    let shown = |app: &App| app.graph.node(c.dec).unwrap().shows_widget(STEP_PREVIEW);
    assert_eq!(dp(&app)[STEP_PREVIEW], json!(true), "on: as before");
    assert!(shown(&app));
    let (on, req) = run_and_send(&mut app, c.dec);
    assert_eq!(req["preview"], json!(true));
    assert!(req["nodes"][&on]["inputs"].get(STEP_PREVIEW).is_none(), "not an input of the backend's node");
    // off: only the end is decoded; the same nodes (the backend's cache), nothing made again
    set(&mut app, c.dec, STEP_PREVIEW, json!(false));
    enqueue(&mut app, None, None, 1);
    settle(&mut app);
    assert_eq!(state(&app, c.dec), State::Cached, "the same result");
    let (off, req) = sent(&app, c.dec);
    assert_eq!((off, req["preview"].clone()), (on, json!(false)));
    // (H3 has no picture of each step: not shown)
    set(&mut app, c.model, "dit", json!("minimax_h3_video_int8_convrot.safetensors"));
    refresh_families(&mut app);
    assert_eq!(app.graph.node(c.dec).unwrap().family(), "h3v");
    assert!(!shown(&app));
    // (the other nodes that ask the backend always show theirs, where there is something to show it)
    let up = app.graph.add(Op::Upscale, 0.0, 2000.0);
    let off = params(&[(STEP_PREVIEW, json!(false))]);
    assert!(!run::step_preview(&app.graph, up, &off));
    let out = app.graph.add(Op::Preview, 400.0, 2000.0);
    app.graph.connect(up, 0, out, 0).unwrap();
    assert!(run::step_preview(&app.graph, up, &off));
}

#[test]
fn pictures_flow_through_local_nodes_into_a_generation() {
    let mut app = demo_app();
    let g = &mut app.graph;
    let load = g.add(Op::LoadImage, 0.0, 0.0);
    let size = g.add(Op::Resize, 300.0, 0.0);
    let mask = g.add(Op::MaskAdjust, 300.0, 300.0);
    let (c, out) = chain_out(g, 600.0, 0.0, "moss");
    let venc = g.add(Op::VaeEncode, 900.0, 400.0);
    let lm = g.add(Op::LatentMask, 900.0, 600.0);
    g.connect(load, 0, size, 0).unwrap();
    g.connect(load, 1, size, 1).unwrap();
    g.connect(size, 1, mask, 0).unwrap();
    g.connect(size, 0, venc, venc::image()).unwrap();
    g.connect(c.vae, 0, venc, venc::vae()).unwrap();
    g.connect(venc, 0, lm, lmask::latent()).unwrap();
    g.connect(mask, 0, lm, lmask::mask()).unwrap();
    g.connect(lm, 0, c.smp, smp::latent()).unwrap();
    g.node_mut(size).unwrap().params.extend([("mode".to_owned(), json!("倍数")), ("factor".to_owned(), json!(0.5))]);
    g.node_mut(mask).unwrap().params.insert("grow".into(), json!(2.0));
    g.node_mut(c.enc).unwrap().params.insert("prompt".into(), json!("a balloon"));
    g.node_mut(c.smp).unwrap().params.insert("control".into(), json!("固定"));
    // the picture has a see-through square: its mask comes from it
    let mut img = RgbaImage::from_pixel(64, 48, image::Rgba([90, 120, 200, 255]));
    for y in 10..20 {
        for x in 30..40 {
            img.put_pixel(x, y, image::Rgba([0, 0, 0, 0]));
        }
    }
    let bytes = Arc::new(imgops::png_rgba(64, 48, img.as_raw()));
    app.graph.node_mut(load).unwrap().images.push(Loaded { input: InImage::new("a.png".into(), bytes, (64, 48), None), file: "a.png".into(), mask: None });
    enqueue(&mut app, None, None, 1);
    settle(&mut app);
    for id in [load, size, mask, venc, lm, c.enc, c.smp, c.dec, out] {
        assert_eq!(state(&app, id), State::Done, "{:?}", app.graph.note);
    }
    let s = out_list(&app, size, 0);
    assert_eq!(s.iter().map(|p| (p.w, p.h)).collect::<Vec<_>>(), [(32, 24)]);
    let m = out_list(&app, mask, 0);
    assert!(m[0].px[7 * 32 + 17] > 0, "inside the see-through square, scaled");
    assert!(m[0].px[0] == 0);
    assert_eq!(out_list(&app, c.dec, 0).len(), 1);
    assert_eq!(app.graph.node(out).unwrap().shown.len(), 1, "the preview shows it");
    // the decoder's request carries the scaled picture and the mask
    let (_, req) = sent(&app, c.dec);
    let pics: Vec<&Value> = req["nodes"].as_object().unwrap().values().filter(|n| n["type"] == "image").collect();
    assert_eq!(pics.len(), 2);

    // the scale changes: it and what follows are made again, the picture is kept
    app.graph.node_mut(size).unwrap().params.insert("factor".into(), json!(0.25));
    enqueue(&mut app, None, None, 1);
    settle(&mut app);
    assert_eq!(state(&app, load), State::Cached);
    assert_eq!(state(&app, size), State::Done);
    assert_eq!(state(&app, c.enc), State::Cached, "the encoder takes no picture here");
    assert_eq!(state(&app, c.dec), State::Done);
    assert_eq!(out_list(&app, size, 0)[0].w, 16);
    // a painted mask replaces the see-through one
    let mut painted = vec![0u8; 64 * 48];
    painted[0] = 255;
    app.graph.node_mut(load).unwrap().images[0].mask = Some(Paint::new(64, 48, painted, None));
    enqueue(&mut app, None, None, 1);
    settle(&mut app);
    assert_eq!(state(&app, load), State::Done);
    let m = out_list(&app, load, 1);
    assert!(m[0].px[0] == 255 && m[0].px[15 * 64 + 35] == 0);
}

#[test]
fn number_widgets_step_type_and_default() {
    let w = W::Int { key: "steps", label: "步数", min: 1.0, max: 200.0, step: 1.0, def: 20.0 };
    assert_eq!(stepped(&w, None, 1.0), json!(21.0));
    assert_eq!(stepped(&w, Some(&json!(200.0)), 1.0), json!(200.0));
    assert_eq!(typed(&w, "12.6"), Some(json!(13.0)));
    assert_eq!(typed(&w, ""), Some(json!(20.0)));
    assert_eq!(typed(&w, "abc"), None);
    assert_eq!(shown_value(&w, None), "20");
    let f = W::Float { key: "f", label: "f", min: 0.0, max: 9.0, step: 0.1, def: 1.0 };
    assert_eq!([1.0, 0.35, 0.123456, 0.1 + 0.2].map(|v| shown_value(&f, Some(&json!(v)))), ["1.0", "0.35", "0.1235", "0.3"]);
    assert_eq!(shown_value(&w, Some(&Value::Null)), "20");
    assert_eq!(lora_stepped(0.8, 1.0), 0.85);
    assert_eq!(lora_stepped(0.0, -1.0), -0.05);
}

#[test]
fn local_nodes_do_what_comfyuis_do() {
    let red = Px::rgba(RgbaImage::from_pixel(8, 4, image::Rgba([200, 10, 10, 255])));
    let blue = Px::rgba(RgbaImage::from_pixel(4, 4, image::Rgba([10, 10, 200, 255])));
    let img = |p: &Px| Some(Data::Image(vec![p.clone()]));
    let msk = |v: u8, w: u32, h: u32| Some(Data::Mask(vec![Px::gray(GrayImage::from_pixel(w, h, image::Luma([v])))]));
    // sizes
    let o = local(Op::Resize, &[("width", json!(4.0)), ("height", json!(4.0))], vec![img(&red), None]);
    assert_eq!((o[0].w, o[0].h), (4, 4));
    let o = local(Op::Resize, &[("mode", json!("最长边")), ("side", json!(16.0))], vec![img(&red), None]);
    assert_eq!((o[0].w, o[0].h), (16, 8));
    let o = local(Op::ImageCrop, &[("width", json!(2.0)), ("height", json!(2.0)), ("x", json!(1.0)), ("y", json!(1.0))], vec![img(&red), None]);
    assert_eq!((o[0].w, o[0].h), (2, 2));
    let out = local::run_node(def(Op::ExpandCanvas), &params(&[("left", json!(2.0))]), &[img(&red), None], local::Own::default(), &dirs("pad")).unwrap();
    let (Some(Data::Image(i)), Some(Data::Mask(m))) = (&out.outs[0], &out.outs[1]) else { panic!() };
    assert_eq!((i[0].w, m[0].px[0], m[0].px[3]), (10, 255, 0), "the new border is masked");
    // Composite
    let o = local(Op::Layer, &[("resize_source", json!(true)), ("opacity", json!(1.0))], vec![img(&red), img(&blue), None]);
    assert_eq!((o[0].w, o[0].px[2]), (8, 200), "the base's size, the top's colour");
    let o = local(Op::Layer, &[("x", json!(4.0)), ("y", json!(0.0)), ("opacity", json!(1.0))], vec![img(&red), img(&blue), None]);
    assert_eq!((o[0].px[0], o[0].px[4 * 4]), (200, 10), "the top pasted at x 4");
    // masks
    let o = local(Op::PictureMask, &[("channel", json!("红"))], vec![img(&red)]);
    assert_eq!(o[0].px[0], 200);
    let o = local(Op::SolidMask, &[("value", json!(0.5)), ("width", json!(3.0)), ("height", json!(2.0))], vec![]);
    assert_eq!((o[0].w, o[0].h, o[0].px[0]), (3, 2, 128));
    let o = local(Op::MaskCombine, &[("operation", json!("相加")), ("x", json!(0.0)), ("y", json!(0.0))], vec![msk(100, 4, 4), msk(100, 4, 4)]);
    assert_eq!(o[0].px[0], 200);
    let o = local(Op::MaskAdjust, &[("invert", json!(true))], vec![msk(255, 4, 4)]);
    assert_eq!(o[0].px[0], 0);
    let o = local(Op::MaskAdjust, &[("threshold", json!(0.5))], vec![msk(100, 4, 4)]);
    assert_eq!(o[0].px[0], 0);
    // a loader with nothing chosen says so
    let e = local::run_node(def(Op::LoadImage), &Params::new(), &[], local::Own::default(), &dirs("load")).err().unwrap();
    assert!(e.starts_with("还没有图"), "{e}");
}

#[test]
fn a_loader_swaps_its_file_and_files_come_into_the_inputs_folder() {
    let mut app = demo_app();
    let dir = app.inputs_dir();
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("a.png"), crate::demo::synthetic(20, 10, 0.1)).unwrap();
    std::fs::write(dir.join("b.png"), crate::demo::synthetic(12, 30, 0.6)).unwrap();
    std::fs::write(dir.join("mask_x.png"), crate::demo::synthetic(4, 4, 0.6)).unwrap();
    std::fs::write(dir.join("clip.mp4"), b"not really").unwrap();
    let load = app.graph.add(Op::LoadImage, 0.0, 0.0);
    assert_eq!(choices(&app, "image", app.graph.node(load).unwrap()), ["a.png", "b.png"], "pictures only, not the masks");
    let read = |app: &mut App| {
        for _ in 0..300 {
            app.tick();
            if app.graph.node(load).unwrap().images.first().is_some_and(|l| l.file == app.graph.node(load).unwrap().input_file()) {
                return app.graph.node(load).unwrap().images[0].input.natural;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        panic!("not read: {:?}", app.graph.note);
    };
    set_param(&mut app, load, "image", json!("a.png"));
    assert_eq!(read(&mut app), (20, 10));
    app.graph.node_mut(load).unwrap().images[0].mask = Some(Paint::new(20, 10, vec![255; 200], None));
    // another file: its picture replaces the first, the mask painted on that one goes
    set_param(&mut app, load, "image", json!("b.png"));
    assert_eq!(read(&mut app), (12, 30));
    let n = app.graph.node(load).unwrap();
    assert_eq!((n.images.len(), n.images[0].mask.is_none()), (1, true));
    // a file from elsewhere is copied in; the same name with other bytes gets a number, the same bytes are that file
    let outside = temp_dir("outside");
    std::fs::create_dir_all(&outside).unwrap();
    std::fs::write(outside.join("a.png"), crate::demo::synthetic(20, 10, 0.9)).unwrap();
    assert_eq!(import_file(&dir, &outside.join("a.png")).unwrap(), "a (2).png");
    assert_eq!(import_file(&dir, &outside.join("a.png")).unwrap(), "a (2).png");
    std::fs::write(outside.join("b.png"), std::fs::read(dir.join("b.png")).unwrap()).unwrap();
    assert_eq!(import_file(&dir, &outside.join("b.png")).unwrap(), "b.png");
    assert_eq!(store_input(&dir, b"xyz", "clip.mp4").unwrap(), "clip (2).mp4");
    // a video loader takes the name only
    let v = app.graph.add(Op::LoadVideo, 0.0, 400.0);
    set_param(&mut app, v, "video", json!("clip.mp4"));
    assert_eq!(app.graph.node(v).unwrap().input_file(), "clip.mp4");
}

#[test]
fn a_missing_input_stops_the_run_and_the_queue_goes_on() {
    let mut app = demo_app();
    let a = app.graph.add(Op::VaeDecode, 0.0, 0.0);
    enqueue(&mut app, None, None, 2);
    settle(&mut app);
    assert_eq!(state(&app, a), State::Failed("输入「Latent」没接".into()));
    assert_eq!(app.graph.done.len(), 2, "both queued runs were tried");
    assert!(app.graph.done.iter().all(|d| !d.ok));
}

#[test]
fn tabs_of_an_instance_run_one_at_a_time_and_results_go_to_their_own_tab() {
    let mut app = demo_app();
    let (a, _) = chain_out(&mut app.graph, 0.0, 0.0, "moss");
    set(&mut app, a.enc, "prompt", json!("hills"));
    let mut other = Graph::new(2, 1);
    // (the same node ids in another tab: callbacks must not mix them up)
    let (b, _) = chain_out(&mut other, 0.0, 0.0, "moss");
    assert_eq!(a.dec, b.dec);
    other.node_mut(b.enc).unwrap().params.insert("prompt".into(), json!("sea"));
    other.node_mut(b.lat).unwrap().params.insert("batch_size".into(), json!(3.0));
    app.parked.insert(2, other);
    enqueue(&mut app, None, None, 1);
    assert_eq!(running_tab(&app), Some(1));
    app.in_tab(2, |app| enqueue(app, None, None, 1));
    assert!(app.parked[&2].run.is_none() && app.parked[&2].queue.len() == 1, "waits for tab 1");
    // the user looks at tab 2 meanwhile
    crate::instances::switch_tab(&mut app, 2);
    assert_eq!(app.graph.tab, 2);
    settle(&mut app);
    let made = |g: &Graph, id: u64| g.node(id).unwrap().outs[0].as_ref().map_or(0, Data::len);
    assert_eq!(made(&app.graph, b.dec), 3, "tab 2 made its three");
    assert_eq!(made(&app.parked[&1], a.dec), 1, "tab 1 made its one, in tab 1");
    assert_eq!(app.parked[&1].done.len(), 1);
    assert_eq!(app.graph.done.len(), 1);
}

/// The line of options of the model's loader and the sampler's two lists of thresholds are options like the sigmas: the same on every model, in the request as they are written.
#[test]
fn what_a_model_computes_in_and_a_sampler_reuses_reaches_the_request() {
    let mut app = demo_app();
    let (c, _) = chain_out(&mut app.graph, 0.0, 0.0, "moss");
    set(&mut app, c.enc, "prompt", json!("a hut"));
    let own = [(c.model, "args"), (c.smp, "cache_blocks"), (c.smp, "cache_steps"), (c.smp, "cfgs")];
    [c.model, c.smp].into_iter().for_each(|id| if !app.graph.node(id).unwrap().rest_open() { press_button(&mut app, id, REST) });
    let files: Vec<String> = app.conn.models["diffusion_models"].as_array().unwrap().iter().filter(|m| ["moss", "qwen", "krea", "anima", "zimage", "ideogram"].contains(&m["family"].as_str().unwrap_or(""))).filter_map(|m| Some(m["name"].as_str()?.to_owned())).collect();
    let mut seen = std::collections::BTreeSet::new();
    for f in files {
        set(&mut app, c.model, "dit", json!(f));
        refresh_families(&mut app);
        assert!(own.iter().all(|(id, k)| shown_parts(&app, *id).2.contains(k)), "{f}");
        seen.insert(app.graph.node(c.smp).unwrap().family());
    }
    assert!(seen.len() >= 5, "{seen:?}");
    set(&mut app, c.model, "dit", json!("moss_image_sft_int8_convrot.safetensors"));
    refresh_families(&mut app);
    let sent = |app: &mut App| {
        let (dec, req) = run_and_send(app, c.dec);
        let (_, s) = linked(&req, &req["nodes"][&dec]["inputs"]["latent"]);
        let (_, m) = linked(&req, &s["inputs"]["model"]);
        assert!(s["inputs"].get("args").is_none(), "the loader's, not the sampler's");
        own.map(|(id, k)| if id == c.model { &m["inputs"][k] } else { &s["inputs"][k] }.clone())
    };
    assert_eq!(sent(&mut app)[1..], [const { Value::Null }; 3]);
    for ((id, k), v) in own.iter().zip(["--act-blocks bf16,int8", "0, 0.1", "0, 0, 0.2", "3, 1"]) {
        set(&mut app, *id, k, json!(v));
    }
    // (what is written by hand goes first: the simple one beside it is put away and not sent, until the field is empty again)
    assert_eq!(sent(&mut app), [json!("--act-blocks bf16,int8"), json!("0, 0.1"), json!("0, 0, 0.2"), json!("3, 1")]);
    let there = |app: &App| shown_parts(app, c.smp).2.contains(&"cfg");
    assert!(!there(&app));
    set(&mut app, c.smp, "cfgs", json!(""));
    refresh_families(&mut app);
    assert!(there(&app) && sent(&mut app)[3].is_null());
}

/// A node's values as a file of before the startup options has them.
fn of_before(n: &Node) -> Params {
    let mut p = n.params.clone();
    p.remove("args");
    p
}

/// A loader's model is compressed before it is loaded: the option is on every new loader, and on none that a file says nothing of it for.
#[test]
fn new_loaders_have_their_models_compressed() {
    let dir = temp_dir("graph-compress");
    let mut app = App::new(dir.clone(), Arc::new(|| {}));
    let inst = crate::instances::add(&mut app, "box".into(), crate::conn::ConnSettings::default());
    let mut g = Graph::new(7, inst);
    let c = add_chain(&mut g, 0.0, 0.0, "moss");
    let llm = g.add(Op::LoadLlm, 0.0, 900.0);
    let all = [c.model, c.te, c.vae, llm];
    assert_eq!(all.map(|id| g.node(id).unwrap().text("args")), ["--compress"; 4]);
    g.node_mut(c.vae).unwrap().params.insert("args".into(), json!(""));
    let mut read = |params: &dyn Fn(&Node) -> Params| {
        let nodes: Vec<Value> = g.nodes.iter().map(|n| json!({"id": n.id, "op": def(n.op).key, "x": n.x, "y": n.y, "params": params(n)})).collect();
        let g = library_tests::opened(&mut app, inst, &json!({"version": 13, "nodes": nodes, "wires": g.wires, "zoom": 1.0}));
        all.map(|id| g.node(id).unwrap().text("args"))
    };
    assert_eq!(read(&|n| n.params.clone()), ["--compress", "--compress", "", "--compress"], "one of now: as it is written");
    assert_eq!(read(&of_before), [""; 4]);
}

/// What was set in the panel of before is in the options now, and stays in the file as it is.
#[test]
fn a_file_keeps_the_acceleration() {
    let dir = temp_dir("graph-accel");
    let mut app = App::new(dir.clone(), Arc::new(|| {}));
    let inst = crate::instances::add(&mut app, "box".into(), crate::conn::ConnSettings::default());
    let path = file::tab_path(&dir, inst, 7);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let mut g = Graph::new(7, inst);
    let c = add_chain(&mut g, 0.0, 0.0, "moss");
    let p = &mut g.node_mut(c.smp).unwrap().params;
    for (k, v) in [("cache.threshold", json!(0.18)), ("cache.max_run", json!(7.0)), ("cache.blocks", json!([0.0, 0.1, 0.25])), ("cfg.end", json!(0.5)), ("precision", json!({"dit.w": "int8", "dit.a": "fp8", "attn": "int8"}))] {
        p.insert(k.into(), v);
    }
    let nodes: Vec<Value> = g.nodes.iter().map(|n| json!({"id": n.id, "op": def(n.op).key, "x": n.x, "y": n.y, "params": of_before(n)})).collect();
    std::fs::write(&path, json!({"version": 13, "nodes": nodes, "wires": g.wires, "zoom": 1.0}).to_string()).unwrap();
    app.graph = file::load_tab(&mut app, inst, 7);
    let right = |g: &Graph| {
        let n = g.node(c.smp).unwrap();
        assert_eq!((g.node(c.model).unwrap().text("args").as_str(), n.text("cache_blocks").as_str(), n.text("cache_steps").as_str()), ("--act fp8", "0, 0.1, 0.25", ""));
        assert!(!n.params.keys().any(|k| k.contains('.') || k == "precision"), "{:?}", n.params);
    };
    right(&app.graph);
    let (bytes, _) = workflow_bytes(&app).unwrap();
    std::fs::write(&path, &bytes).unwrap();
    right(&file::load_tab(&mut app, inst, 7));
}

#[test]
fn pickers_offer_what_the_chain_can_use() {
    let mut app = demo_app();
    let c = add_chain(&mut app.graph, 0.0, 0.0, "moss");
    refresh_families(&mut app);
    // the model loader lists every family's diffusion models
    let dits = choices(&app, "dit", app.graph.node(c.model).unwrap());
    assert!(dits.contains(&"krea2_turbo_bf16.safetensors".to_owned()) && dits.contains(&"Kandinsky-ImageSR-2.0-bf16.safetensors".to_owned()));
    // LoRA files of the loader's family, the control LoRA among them (a colour or depth map needs it)
    let loras = choices(&app, "loras", app.graph.node(c.model).unwrap());
    assert!(loras.contains(&"moss_ink_wash_style.safetensors".to_owned()) && loras.iter().all(|l| l.starts_with("moss_")), "{loras:?}");
    assert!(loras.contains(&"moss_image_color_depth_control.safetensors".to_owned()), "{loras:?}");
    assert_eq!(choices(&app, "te", app.graph.node(c.te).unwrap()), vec![String::new(), "qwen3.5_9b_bf16.safetensors".to_owned()]);
    assert_eq!(choices(&app, "vae", app.graph.node(c.vae).unwrap()), vec![String::new(), "flux2-vae_small.safetensors".to_owned()]);
    // a Krea chain: its LoRAs and its VAE
    let k = add_chain(&mut app.graph, 0.0, 900.0, "krea");
    refresh_families(&mut app);
    assert_eq!(choices(&app, "loras", app.graph.node(k.model).unwrap()), vec!["krea2_darkbrush.safetensors".to_owned()]);
    assert_eq!(choices(&app, "vae", app.graph.node(k.vae).unwrap()), vec![String::new(), "qwen_image_vae.safetensors".to_owned()]);
    // Ideogram decodes with MOSS-Image's FLUX.2 VAE
    let i = add_chain(&mut app.graph, 0.0, 1800.0, "ideogram");
    refresh_families(&mut app);
    assert_eq!(choices(&app, "vae", app.graph.node(i.vae).unwrap()), vec![String::new(), "flux2-vae_small.safetensors".to_owned()]);
    assert_eq!(choice_hint(&app, app.graph.node(c.model).unwrap(), "dit", "krea2_turbo_bf16.safetensors").as_deref(), Some("Krea 2 · bf16 · 28 块"));
}

/// LTX: a distilled model runs its own steps and may have a second stage, the other one is guided.
#[test]
fn ltx_chains_follow_their_model() {
    let mut app = demo_app();
    let list = |app: &App, key: &str, id: u64| choices(app, key, app.graph.node(id).unwrap())[1..].to_vec();
    let d = |app: &App, id: u64, w: &str| app.graph.node(id).unwrap().shows_widget(w);
    let c = add_chain(&mut app.graph, 0.0, 0.0, "ltx25");
    set_param(&mut app, c.model, "dit", json!("ltx-2.5-22b-distilled-transformer-bf16.safetensors"));
    refresh_families(&mut app);
    assert_eq!(app.graph.node(c.enc).unwrap().family(), "ltx25");
    assert_eq!(list(&app, "te", c.te), ["gemma4-12b-with-proj-ltx-2.5-bf16.safetensors"]);
    assert_eq!((list(&app, "vae", c.vae), list(&app, "vae", c.audio_vae.unwrap())), (vec!["ltx-2.5-video-vae-bf16.safetensors".to_owned()], vec!["ltx-2.5-audio-vae-bf16.safetensors".to_owned()]), "each what its input takes");
    assert_eq!(list(&app, "latent_upscaler", c.smp), ["ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"]);
    assert_eq!(app.graph.node(c.dec).unwrap().op, Op::VaeDecodeVideo);
    assert!(d(&app, c.smp, "latent_upscaler") && !d(&app, c.smp, "audio_cfg") && !d(&app, c.smp, "steps") && d(&app, c.lat, "length"));
    // another schedule has the steps asked for
    set_param(&mut app, c.smp, "scheduler", json!("beta"));
    refresh_families(&mut app);
    assert!(d(&app, c.smp, "steps"));
    set_param(&mut app, c.smp, "scheduler", json!("official"));
    set_param(&mut app, c.smp, "latent_upscaler", json!("ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"));
    set(&mut app, c.enc, "prompt", json!("waves"));
    refresh_families(&mut app);
    let (dec, req) = run_and_send(&mut app, c.dec);
    let (_, s) = linked(&req, &req["nodes"][&dec]["inputs"]["latent"]);
    assert_eq!(s["inputs"]["latent_upscaler"], json!("ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"));
    assert!(["steps", "audio_cfg", "_kind", "_plan"].iter().all(|k| s["inputs"].get(*k).is_none()), "{s}");
    assert_eq!(linked(&req, &s["inputs"]["positive"]).1["type"], json!("text-encode-ltx"));
    // the undistilled one: guided
    set_param(&mut app, c.model, "dit", json!("ltx-2.5-22b-dev-transformer-bf16.safetensors"));
    set_param(&mut app, c.smp, "latent_upscaler", json!(""));
    refresh_families(&mut app);
    assert!(d(&app, c.smp, "latent_upscaler") && d(&app, c.smp, "audio_cfg") && d(&app, c.smp, "steps") && !d(&app, c.smp, "refine_audio"), "a sound is made once in one stage");
    let (dec, req) = run_and_send(&mut app, c.dec);
    let (_, s) = linked(&req, &req["nodes"][&dec]["inputs"]["latent"]);
    assert_eq!((&s["inputs"]["audio_cfg"], s["inputs"].get("latent_upscaler")), (&json!(7.0), None));
    // ... in two stages, and LoRAs of its version
    set_param(&mut app, c.smp, "latent_upscaler", json!("ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"));
    refresh_families(&mut app);
    assert!(d(&app, c.smp, "refine_audio"));
    set_param(&mut app, c.smp, "refine_audio", json!(true));
    refresh_families(&mut app);
    assert_eq!(app.conn.models["fit"]["loras"]["ltx25"], json!(["ltx-2.5-22b-distilled-lora-450-bf16.safetensors", "ltx-2.5-style.safetensors", "ltx-2.5-ic-lora-sdr-to-hdr.safetensors"]));
    assert!(app.graph.node(c.model).unwrap().shows_widget("loras"));
    set_param(&mut app, c.model, "loras", json!([["ltx-2.5-style.safetensors", 0.5]]));
    let (dec, req) = run_and_send(&mut app, c.dec);
    let (_, s) = linked(&req, &req["nodes"][&dec]["inputs"]["latent"]);
    assert_eq!((&s["inputs"]["refine_audio"], &linked(&req, &s["inputs"]["model"]).1["inputs"]["loras"]), (&json!(true), &json!([["ltx-2.5-style.safetensors", 0.5]])));
}

/// A Sampler's wires saved before it had a low-noise CFG are on the same settings now, and stay there from file to file.
#[test]
fn a_samplers_wires_keep_their_settings() {
    let dir = temp_dir("graph-sampler-ports");
    let mut app = App::new(dir.clone(), Arc::new(|| {}));
    let inst = crate::instances::add(&mut app, "box".into(), crate::conn::ConnSettings::default());
    let path = file::tab_path(&dir, inst, 5);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    // (its inputs then: model, positive, negative, latent; seed, steps, cfg, denoise; sigmas; sampler, scheduler)
    let file = r#"{"version": 10, "nodes": [
        {"id": 1, "op": "sample", "x": 300, "y": 0, "params": {}},
        {"id": 2, "op": "float", "x": 0, "y": 0, "params": {}},
        {"id": 3, "op": "text", "x": 0, "y": 200, "params": {"text": "euler"}},
        {"id": 4, "op": "empty-latent", "x": 0, "y": 400, "params": {}}
    ], "wires": [
        {"from": 4, "out": 0, "to": 1, "port": 3}, {"from": 2, "out": 0, "to": 1, "port": 6}, {"from": 2, "out": 0, "to": 1, "port": 7},
        {"from": 3, "out": 0, "to": 1, "port": 8}, {"from": 3, "out": 0, "to": 1, "port": 9}, {"from": 3, "out": 0, "to": 1, "port": 10}
    ]}"#;
    std::fs::write(&path, file).unwrap();
    let g = file::load_tab(&mut app, inst, 5);
    let at = |g: &Graph| ["latent", "cfg", "denoise", "sigmas", "sampler", "scheduler"].map(|k| g.input_of(1, port(Op::Sample, k).unwrap()).map(|f| f.0));
    let want = [Some(4), Some(2), Some(2), Some(3), Some(3), Some(3)];
    assert_eq!(at(&g), want);
    let mut app2 = App::new(dir.clone(), Arc::new(|| {}));
    app2.load_instance(inst);
    app2.graph = g;
    app2.graph.tab = 5;
    save(&app2);
    wait_for(&path, |v| v["nodes"].as_array().is_some_and(|a| a.iter().any(|n| n["ins"].as_array().is_some_and(|i| i.contains(&json!("audio_cfg"))))));
    assert_eq!(at(&file::load_tab(&mut app, inst, 5)), want);
}

#[test]
fn model_names_of_before_become_the_listed_files() {
    // a model directory read whole: names are paths in it (a ComfyUI install's models/, a folder of one's own)
    let mut app = demo_app();
    let mut models = crate::demo::machine_models_for_tests();
    for kind in ["diffusion_models", "text_encoders", "vae", "loras"] {
        for m in models[kind].as_array_mut().unwrap() {
            let name = m["name"].as_str().unwrap().to_owned();
            m["name"] = json!(if kind == "vae" { format!("mine/{name}") } else { format!("{kind}/{name}") });
        }
    }
    app.conn.models = models.into();
    // a graph saved when they were named relative to ComfyUI's folders
    let c = add_chain(&mut app.graph, 0.0, 0.0, "moss");
    set_param(&mut app, c.model, "dit", json!("moss_image_sft_int8_convrot.safetensors"));
    app.graph.node_mut(c.model).unwrap().params.insert("loras".into(), json!([["moss_ink_wash_style.safetensors", 0.8], ["gone.safetensors", 1.0]]));
    set_param(&mut app, c.te, "te", json!("qwen3.5_9b_bf16.safetensors"));
    set_param(&mut app, c.vae, "vae", json!("old/folder/flux2-vae_small.safetensors"));
    refresh_families(&mut app);
    let p = |id: u64, k: &str| app.graph.node(id).unwrap().params[k].clone();
    assert_eq!(p(c.model, "dit"), json!("diffusion_models/moss_image_sft_int8_convrot.safetensors"));
    assert_eq!(p(c.model, "loras"), json!([["loras/moss_ink_wash_style.safetensors", 0.8], ["gone.safetensors", 1.0]]), "a file not there stays as it was");
    assert_eq!(p(c.te, "te"), json!("text_encoders/qwen3.5_9b_bf16.safetensors"));
    assert_eq!(p(c.vae, "vae"), json!("mine/flux2-vae_small.safetensors"), "by its file name");
    assert_eq!(app.graph.node(c.smp).unwrap().text(FAM_KEY), "moss");
}

#[test]
fn editors_swap_a_pictures_mask_and_the_boxes_and_back() {
    let mut app = demo_app();
    let load = app.graph.add(Op::LoadImage, 0.0, 0.0);
    picture(&mut app, load, 30, 40, 0.2);
    open_editor(&mut app, load, EditorKind::Mask);
    let m = app.media.get(&Page::Inpaint).unwrap();
    assert_eq!(m.init.as_ref().map(|i| i.natural), Some((30, 40)), "the loader's picture");
    assert!(m.mask.is_some(), "a blank mask to paint on");
    app.media(Page::Inpaint).mask.as_mut().unwrap().px[0] = 255;
    close_editor(&mut app);
    let n = app.graph.node(load).unwrap();
    assert_eq!(n.images[0].mask.as_ref().unwrap().px[0], 255);
    assert!(app.media.get(&Page::Inpaint).is_none_or(|m| m.init.is_none()), "the page has its own state back");
    clear_mask(&mut app, load);
    assert!(app.graph.node(load).unwrap().images[0].mask.is_none());

    app.text(Page::Layout).layout = vec![LayoutBox { caption: "the page's".into(), ..LayoutBox::default() }];
    let lay = app.graph.add(Op::Encode, 0.0, 400.0);
    open_editor(&mut app, lay, EditorKind::Layout);
    assert!(app.text_of(Page::Layout).layout.is_empty());
    app.text(Page::Layout).layout.push(LayoutBox { caption: "a cup".into(), x1: 0.5, y1: 0.5, ..LayoutBox::default() });
    close_editor(&mut app);
    assert_eq!(app.graph.node(lay).unwrap().layout[0].caption, "a cup");
    assert_eq!(app.text_of(Page::Layout).layout[0].caption, "the page's");
}

/// What comes out of a Load Image beside its picture is what its editor showed: as fine as the picture, one of an earlier version brought to
/// that, and nothing at all where all of it was cleared, also of a picture that is see-through somewhere.
#[test]
fn a_mask_comes_out_as_it_was_painted() {
    let mut app = demo_app();
    let load = app.graph.add(Op::LoadImage, 0.0, 0.0);
    let out = app.graph.add(Op::Preview, 600.0, 0.0);
    app.graph.connect(load, 1, out, 0).unwrap();
    let mut img = RgbaImage::from_pixel(1600, 1200, image::Rgba([90, 120, 200, 255]));
    for (x, y, p) in img.enumerate_pixels_mut() {
        if x < 100 && y < 100 {
            *p = image::Rgba([0, 0, 0, 0]);
        }
    }
    let bytes = Arc::new(imgops::png_rgba(1600, 1200, img.as_raw()));
    let (pic, natural) = crate::pics::texture(&bytes, crate::pics::FULL).unwrap();
    // (as an earlier version kept it: at most 1024 a side)
    let small = GrayImage::from_fn(1024, 768, |x, _| image::Luma([if x < 512 { 255 } else { 0 }]));
    let old = Paint::new(1024, 768, small.clone().into_raw(), Some(pic));
    app.graph.node_mut(load).unwrap().images.push(Loaded { input: InImage::new("a.png".into(), bytes, natural, Some(pic)), file: "a.png".into(), mask: Some(old) });
    let made = |app: &mut App| {
        enqueue(app, None, None, 1);
        settle(app);
        out_list(app, load, 1)[0].clone()
    };
    let before = made(&mut app);
    open_editor(&mut app, load, EditorKind::Mask);
    let m = app.media(Page::Inpaint).mask.as_mut().unwrap();
    assert_eq!((m.w, m.h), (1600, 1200));
    // (looked at and left alone it is what it was)
    close_editor(&mut app);
    assert!(made(&mut app).px == before.px);
    open_editor(&mut app, load, EditorKind::Mask);
    let m = app.media(Page::Inpaint).mask.as_mut().unwrap();
    m.press((1200.0, 600.0), 0.5, true);
    m.lift();
    let painted = m.px.clone();
    close_editor(&mut app);
    let now = made(&mut app);
    assert!((now.w, now.h) == (1600, 1200) && *now.px == painted, "to the pixel");
    // cleared: nothing, not what is see-through
    open_editor(&mut app, load, EditorKind::Mask);
    app.media(Page::Inpaint).mask.as_mut().unwrap().all(|px| px.fill(0));
    close_editor(&mut app);
    assert!(made(&mut app).px.iter().all(|v| *v == 0));
    // taken off: the picture's own again, which is where its editor starts too
    clear_mask(&mut app, load);
    let own = made(&mut app);
    assert_eq!((own.px[0], own.px[101], own.px[101 * 1600]), (255, 0, 0));
    open_editor(&mut app, load, EditorKind::Mask);
    assert!(app.media(Page::Inpaint).mask.as_ref().unwrap().px == *own.px);
}

/// The boxes of a layout go out with the tags of the whole; the tags alone are no layout.
#[test]
fn a_layout_is_sent_with_its_tags() {
    let p = params(&[("_fam", json!("moss")), ("prompt", json!("a poster")), (LAYOUT_META, json!("ink, night"))]);
    let boxes = [LayoutBox { label: "text".into(), text: "SALE".into(), x1: 0.5, y1: 0.5, ..LayoutBox::default() }];
    let op = Op::Encode;
    assert_eq!(remote::sent(op, &p, &boxes)["layout_meta"], json!("ink, night"));
    assert!(remote::sent(op, &p, &[]).get("layout_meta").is_none());
}

fn wait_for(path: &std::path::Path, ok: impl Fn(&Value) -> bool) {
    for _ in 0..300 {
        if std::fs::read(path).ok().and_then(|b| serde_json::from_slice::<Value>(&b).ok()).is_some_and(|v| ok(&v)) {
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    panic!("{} not written", path.display());
}

/// Workflows of before 1.2.0 may have the encoder write the prompt anew, which it did with prompts of its own. That is gone: the switch is dropped, the rest is as it was.
#[test]
fn a_rewriter_of_before_is_passed_over() {
    let dir = temp_dir("graph-rewrite");
    let mut app = App::new(dir.clone(), Arc::new(|| {}));
    let inst = crate::instances::add(&mut app, "box".into(), crate::conn::ConnSettings::default());
    let path = file::tab_path(&dir, inst, 7);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let mut g = Graph::new(7, inst);
    let (c, _) = chain_out(&mut g, 0.0, 0.0, "h3");
    let p = &mut g.node_mut(c.enc).unwrap().params;
    p.insert("prompt".into(), json!("a fox"));
    p.insert("rewrite".into(), json!(true));
    let nodes: Vec<Value> = g.nodes.iter().map(|n| json!({"id": n.id, "op": def(n.op).key, "x": n.x, "y": n.y, "params": n.params})).collect();
    std::fs::write(&path, json!({"version": 13, "nodes": nodes, "wires": g.wires, "zoom": 1.0}).to_string()).unwrap();
    app.graph = file::load_tab(&mut app, inst, 7);
    let n = app.graph.node(c.enc).unwrap();
    assert_eq!((n.text("prompt").as_str(), run::missing_input(&app.graph, n), app.graph.wires.len()), ("a fox", None, g.wires.len()));
    let (bytes, _) = workflow_bytes(&app).unwrap();
    assert!(!String::from_utf8_lossy(&bytes).contains("rewrite"), "{}", String::from_utf8_lossy(&bytes));
}

#[test]
fn a_tab_comes_back_from_its_file() {
    let dir = temp_dir("graph-file");
    let mut app = App::new(dir.clone(), Arc::new(|| {}));
    let inst = crate::instances::add(&mut app, "box".into(), crate::conn::ConnSettings::default());
    app.load_instance(inst);
    let tab = app.graph.tab;
    assert_eq!(app.graph.nodes.len(), 8, "the first graph: a chain and a preview");
    let id = app.graph.add(Op::MaskAdjust, 40.0, 500.0);
    app.graph.node_mut(id).unwrap().params.insert("grow".into(), json!(-3.0));
    app.graph.node_mut(id).unwrap().title = "收一点".into();
    let t = app.graph.add(Op::Resize, 40.0, 800.0);
    app.graph.connect(t, 1, id, 0).unwrap();
    app.graph.zoom = 0.7;
    save(&app);
    wait_for(&file::tab_path(&dir, inst, tab), |v| v["nodes"].as_array().is_some_and(|a| a.len() == 10));
    app.save();
    wait_for(&dir.join("settings.json"), |v| v["instances"].as_array().is_some_and(|a| a.len() == 1));
    let mut back = App::new(dir, Arc::new(|| {}));
    back.load_instance(inst);
    assert_eq!(back.open, Some(inst));
    assert_eq!(back.graph.tab, tab);
    assert_eq!(back.graph.nodes.len(), 10);
    assert_eq!(back.graph.wires.len(), 10);
    assert_eq!(back.graph.nodes.iter().filter(|n| n.op == Op::Encode).count(), 1, "a file of now reads as it is");
    let n = back.graph.node(id).unwrap();
    assert_eq!((n.op, n.num("grow"), n.title.as_str()), (Op::MaskAdjust, Some(-3.0), "收一点"));
    assert_eq!(back.graph.input_of(id, 0), Some((t, 1)));
    assert_eq!(back.graph.zoom, 0.7);
}

#[test]
fn old_settings_do_not_create_an_instance_or_move_a_graph() {
    let dir = temp_dir("graph-migrate");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("settings.json"), r#"{"conn":{"mode":"ssh","ssh_host":"ubuntu"},"theme":"dark"}"#).unwrap();
    std::fs::write(dir.join("graph.json"), r#"{"version":2}"#).unwrap();
    let app = App::new(dir.clone(), Arc::new(|| {}));
    assert!(app.saved.instances.is_empty());
    assert_eq!(app.saved.theme, "dark");
    assert_eq!(std::fs::read_to_string(dir.join("graph.json")).unwrap(), r#"{"version":2}"#);
}

/// A page there is none of any more costs nothing else of the settings.
#[test]
fn settings_with_a_page_of_before_are_read() {
    let v = json!({"theme": "dark", "instances": [{"id": 3, "name": "box"}], "pages": {"avatar": {"prompt": "hi"}, "layout": {"layout_meta": "style=ink"}, "video-edit": {}}});
    let s: crate::app::Saved = serde_json::from_value(v).unwrap();
    assert_eq!((s.theme.as_str(), s.instances.len(), s.pages.len()), ("dark", 1, 1));
    assert_eq!(s.pages[&crate::form::Page::Layout].layout_meta, "style=ink");
}

#[test]
fn version_3_generation_nodes_become_todays() {
    let dir = temp_dir("graph-v3");
    let mut app = App::new(dir.clone(), Arc::new(|| {}));
    let inst = crate::instances::add(&mut app, "box".into(), crate::conn::ConnSettings::default());
    let tab = 7;
    let path = file::tab_path(&dir, inst, tab);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    // Text → Text to Video (seconds, precision of three stages) → Output (its video input is port 2)
    std::fs::write(
        &path,
        r#"{"version": 3, "nodes": [
            {"id": 1, "op": "text", "x": 0, "y": 0, "params": {"text": "waves"}},
            {"id": 2, "op": "gen-video", "x": 400, "y": 0, "params": {"seconds": 6, "dit": "h3v.safetensors", "te": "h3te.safetensors", "seed": 9, "precision": {"dit.w": "fp8", "te.a": "bf16", "vae.w": "fp16"}}},
            {"id": 3, "op": "output", "x": 800, "y": 0, "params": {}}],
          "wires": [{"from": 1, "out": 0, "to": 2, "port": 0}, {"from": 2, "out": 0, "to": 3, "port": 2}], "pan": [0, 0], "zoom": 1, "batch": 1}"#,
    )
    .unwrap();
    let g = file::load_tab(&mut app, inst, tab);
    // H3 audio-video is a chain like the others: H3 Encoder → Sampler → VAE Decode, its length an Empty Latent's
    let n = g.node(2).unwrap();
    assert_eq!(n.op, Op::VaeDecodeVideo);
    let at = |k: &str| port(Op::VaeDecodeVideo, k).unwrap();
    let (s, _) = g.input_of(2, at("latent")).unwrap();
    assert_eq!(g.node(s).unwrap().op, Op::Sample);
    assert_eq!(g.node(s).unwrap().num("seed"), Some(9.0));
    let (e, _) = g.input_of(s, smp::pos()).unwrap();
    assert_eq!(g.node(e).unwrap().op, Op::TextH3);
    assert_eq!(g.input_of(e, port(Op::TextH3, "prompt").unwrap()), Some((1, 0)));
    let (l, _) = g.input_of(s, smp::latent()).unwrap();
    assert_eq!((g.node(l).unwrap().op, g.node(l).unwrap().num("length")), (Op::EmptyLatent, Some(158.0)), "the length: 6 s are 144 frames, 158 on the model's grid");
    let (m, _) = g.input_of(s, smp::model()).unwrap();
    let (t, _) = g.input_of(e, port(Op::TextH3, "te").unwrap()).unwrap();
    let (v, _) = g.input_of(2, at("vae")).unwrap();
    assert_eq!(g.node(3).unwrap().op, Op::Preview);
    assert_eq!(g.input_of(3, 0), Some((2, 0)), "the video, on 预览's one input");
    // it had its sound without being told of an audio VAE: one wired now
    let (a, _) = g.input_of(2, at("audio_vae")).unwrap();
    assert!(a != v && g.node(a).unwrap().op == Op::LoadVae && g.node(a).unwrap().text("vae").is_empty());
    assert!(g.nodes.iter().all(|n| !matches!(n.op, Op::VideoH3 | Op::OldEncode | Op::OldDecode)), "{:?}", g.nodes.iter().map(|n| n.op).collect::<Vec<_>>());
    assert_eq!((g.node(m).unwrap().text("dit"), g.node(t).unwrap().text("te")), ("h3v.safetensors".to_owned(), "h3te.safetensors".to_owned()));
    let prec = |id: u64| g.node(id).unwrap().params.get("precision").cloned();
    // (what the weights were to be made into is not asked any more)
    let types = |id: u64| g.node(id).unwrap().text("args");
    assert_eq!((types(m), types(t), types(v)), (String::new(), "--act bf16".to_owned(), String::new()));
    assert!([s, e, 2, m, t, v].iter().all(|id| prec(*id).is_none()));
}

#[test]
fn version_6_loaders_hand_their_precision_on() {
    let dir = temp_dir("graph-v6");
    let mut app = App::new(dir.clone(), Arc::new(|| {}));
    let inst = crate::instances::add(&mut app, "box".into(), crate::conn::ConnSettings::default());
    let path = file::tab_path(&dir, inst, 6);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    // one model into two samplers (the second past a Switch), one text encoder into an encoder and a text generation
    // node with a korat-llm setting of its own, a VAE into a decoder and a VAE Encode; Vidu S3's model and refiner
    let mut g = Graph::new(6, inst);
    let c = add_chain(&mut g, 0.0, 0.0, "h3");
    let (smp2, sw) = (g.add(Op::Sample, 0.0, 900.0), g.add(Op::Switch, 0.0, 1200.0));
    g.connect(c.model, 0, sw, 1).unwrap();
    g.connect(sw, 0, smp2, smp::model()).unwrap();
    let tg = g.add(Op::TextGen, 900.0, 900.0);
    let venc = g.add(Op::VaeEncode, 900.0, 1500.0);
    g.connect(c.vae, 0, venc, venc::vae()).unwrap();
    let (m, r, vidu) = (g.add(Op::LoadModel, 0.0, 2000.0), g.add(Op::LoadModel, 0.0, 2300.0), g.add(Op::VideoVidu, 500.0, 2000.0));
    g.connect(m, 0, vidu, port(Op::VideoVidu, "model").unwrap()).unwrap();
    g.connect(r, 0, vidu, port(Op::VideoVidu, "refiner").unwrap()).unwrap();
    let mut put = |id: u64, v: Value| g.node_mut(id).unwrap().params.insert("precision".into(), v);
    put(c.model, json!({"dit.w": "fp8", "dit.a": "fp8", "attn": "int8"}));
    put(c.te, json!({"te.a": "fp16"}));
    put(c.vae, json!({"vae.a": "bf16"}));
    put(tg, json!({"dense.w": "int8"}));
    put(m, json!({"dit.a": "int8"}));
    put(r, json!({"dit.a": "bf16"}));
    let nodes: Vec<Value> = g.nodes.iter().map(|n| json!({"id": n.id, "op": def(n.op).key, "x": n.x, "y": n.y, "params": of_before(n)})).collect();
    // (a text generation's first input was the text encoder)
    let mut wires = serde_json::to_value(&g.wires).unwrap();
    wires.as_array_mut().unwrap().push(json!({"from": c.te, "out": 0, "to": tg, "port": 0}));
    let write = |version: u32| std::fs::write(&path, json!({"version": version, "nodes": nodes, "wires": wires, "zoom": 1.0}).to_string()).unwrap();
    write(6);
    let g6 = file::load_tab(&mut app, inst, 6);
    let prec = |g: &Graph, id: u64| g.node(id).unwrap().params.get("precision").cloned();
    // (to the nodes, as version 7 had it, and from those back to the loaders)
    assert_eq!([c.model, c.te, c.vae].map(|id| g6.node(id).unwrap().text("args")), ["--act fp8", "--act fp16", "--act bf16"]);
    assert!([c.smp, smp2, c.enc, c.dec].iter().all(|id| !g6.node(*id).unwrap().params.contains_key("activation")));
    assert_eq!((prec(&g6, tg), prec(&g6, venc)), (None, None), "a VAE encodes as it is");
    // (the text encoder stays the encoder's: a language model has a loader of its own, which has what the text generation said of it)
    let line = |g: &Graph| g.input_of(tg, port(Op::TextGen, "llm").unwrap()).and_then(|(from, _)| g.node(from)).map(|n| (n.op, n.id != c.te, n.text("args"))).unwrap();
    assert_eq!(line(&g6), (Op::LoadLlm, true, "--dense int8".to_owned()));
    assert_eq!(prec(&g6, vidu), Some(json!({"dit.a": "int8", "refiner.a": "bf16"})));
    assert!([c.model, c.te, c.vae, m, r].iter().all(|id| prec(&g6, *id).is_none()), "the loaders only load");
    // (a file of now has none on a loader)
    write(7);
    let g7 = file::load_tab(&mut app, inst, 6);
    assert_eq!((prec(&g7, c.model), prec(&g7, c.smp), prec(&g7, tg)), (None, None, None));
    assert_eq!(line(&g7).2, "--dense int8");
}

#[test]
fn version_7_loaders_hand_their_acceleration_on_and_thinking_is_an_effort() {
    let dir = temp_dir("graph-v7");
    let mut app = App::new(dir.clone(), Arc::new(|| {}));
    let inst = crate::instances::add(&mut app, "box".into(), crate::conn::ConnSettings::default());
    let path = file::tab_path(&dir, inst, 7);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    // one model into two samplers (the second past a Switch), another into a third with none set; two text generations,
    // one thinking by its toggle, one by a Boolean wired into it
    let mut g = Graph::new(7, inst);
    let c = add_chain(&mut g, 0.0, 0.0, "moss");
    let (smp2, sw) = (g.add(Op::Sample, 0.0, 900.0), g.add(Op::Switch, 0.0, 1200.0));
    g.connect(c.model, 0, sw, 1).unwrap();
    g.connect(sw, 0, smp2, smp::model()).unwrap();
    let c3 = add_chain(&mut g, 0.0, 3000.0, "moss");
    let (tg, tg2, b) = (g.add(Op::TextGen, 900.0, 900.0), g.add(Op::TextGen, 900.0, 1500.0), g.add(Op::Boolean, 600.0, 1500.0));
    // (the toggle's socket was the last one; the picture list, the video and the switch for all pictures together came later)
    for n in &mut g.nodes {
        n.params.remove("effort");
        n.params.remove("accel");
    }
    let mut put = |id: u64, k: &str, v: Value| g.node_mut(id).unwrap().params.insert(k.into(), v);
    put(c.model, "accel", json!("强"));
    put(c.model, "cache.threshold", json!(0.1));
    put(c.model, "cfg.steps", json!("ffnn"));
    put(c3.model, "accel", json!("默认"));
    put(tg, "thinking", json!(false));
    put(tg2, "thinking", json!(true));
    let nodes: Vec<Value> = g.nodes.iter().map(|n| json!({"id": n.id, "op": def(n.op).key, "x": n.x, "y": n.y, "params": n.params})).collect();
    let mut wires = serde_json::to_value(&g.wires).unwrap();
    wires.as_array_mut().unwrap().push(json!({"from": b, "out": 0, "to": tg2, "port": 12}));
    std::fs::write(&path, json!({"version": 7, "nodes": nodes, "wires": wires, "zoom": 1.0}).to_string()).unwrap();
    let g = file::load_tab(&mut app, inst, 7);
    let p = |id: u64| &g.node(id).unwrap().params;
    for id in [c.smp, smp2] {
        assert_eq!(p(id)["cache_blocks"], json!("0, 0, 0.1"), "strong's, with what was set over it");
    }
    assert!(["accel", "cache.threshold", "cfg.steps"].iter().all(|k| !p(c.model).contains_key(*k) && !p(c3.smp).contains_key(*k)));
    // (an effort is said in the line now; true / false still goes in)
    assert!(g.node(tg).unwrap().text("args").starts_with("--reasoning-effort off"));
    assert!(["thinking", "effort"].iter().all(|k| !p(tg).contains_key(*k)));
    let front = g.input_of(tg2, port(Op::TextGen, "args").unwrap()).unwrap().0;
    assert_eq!((g.input_of(front, 0), g.node(front).unwrap().text("text").starts_with("--reasoning-effort {effort}")), (Some((b, 0)), true));
}

#[test]
fn progress_and_time_are_the_nodes_that_run() {
    let mut app = demo_app();
    let (c, out) = chain_out(&mut app.graph, 0.0, 0.0, "moss");
    set(&mut app, c.enc, "prompt", json!("a hut"));
    set(&mut app, c.lat, "batch_size", json!(3.0));
    refresh_families(&mut app);
    enqueue(&mut app, None, None, 1);
    // while the sampler counts its steps the decoder waits (its picture of each step is the request's)
    let mut seen = Vec::new();
    for _ in 0..1500 {
        app.tick();
        let steps = |id: u64| app.graph.node(id).and_then(|n| (n.state == State::Running).then(|| n.job.and_then(|j| app.jobs.get(&j)).map_or(0, |j| j.total)));
        for id in [c.enc, c.smp, c.dec] {
            if let Some(total) = steps(id)
                && seen.last() != Some(&(id, total))
            {
                seen.push((id, total));
                assert_eq!([c.enc, c.smp, c.dec].iter().filter(|x| state(&app, **x) == State::Running).count(), 1, "one at a time");
                assert!(id == c.dec || state(&app, c.dec) == State::Waiting);
            }
        }
        if running_tab(&app).is_none() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    assert!(seen.contains(&(c.smp, 6)), "{seen:?}");
    assert!(seen.iter().all(|(id, total)| *id == c.smp || *total == 0), "steps only on the sampler: {seen:?}");
    let ms = |id: u64| app.graph.node(id).unwrap().ms;
    assert_eq!((ms(c.enc), ms(c.smp), ms(c.dec)), (Some(5), Some(150), Some(5)), "three pictures: the decoder's own time, once");
    assert_eq!(out_list(&app, c.dec, 0).len(), 3);
    assert!([c.enc, c.smp, c.dec, out].iter().all(|id| state(&app, *id) == State::Done && app.graph.node(*id).unwrap().job.is_none()));
}

#[test]
fn each_loader_has_its_models_precision() {
    let mut app = demo_app();
    // one text encoder, and one model file at two precisions, from two loaders, for two samplers
    let (c, _) = chain_out(&mut app.graph, 0.0, 0.0, "moss");
    let smp2 = app.graph.add(Op::Sample, 1100.0, 400.0);
    let model2 = app.graph.add(Op::LoadModel, 700.0, 600.0);
    for (from, out, to, port) in [(model2, 0, smp2, smp::model()), (c.enc, 0, smp2, smp::pos()), (c.enc, 1, smp2, smp::neg()), (c.smp, 0, smp2, smp::latent()), (smp2, 0, c.dec, dec::latent())] {
        app.graph.connect(from, out, to, port).unwrap();
    }
    set(&mut app, c.enc, "prompt", json!("hills"));
    set(&mut app, c.te, "args", json!("--act fp16"));
    set(&mut app, c.model, "args", json!("--act fp8 --attn int8"));
    set(&mut app, model2, "dit", json!("moss_image_sft_int8_convrot.safetensors"));
    set(&mut app, c.vae, "args", json!("--free-rounding"));
    refresh_families(&mut app);
    let (dec, req) = run_and_send(&mut app, c.dec);
    let (_, s2) = linked(&req, &req["nodes"][&dec]["inputs"]["latent"]);
    let (_, s1) = linked(&req, &s2["inputs"]["latent"]);
    let (_, e) = linked(&req, &s1["inputs"]["positive"]);
    let (m1, m2) = (linked(&req, &s1["inputs"]["model"]).1, linked(&req, &s2["inputs"]["model"]).1);
    assert_eq!((m1["inputs"]["args"].as_str(), m2["inputs"]["args"].as_str().unwrap_or("")), (Some("--act fp8 --attn int8"), "--compress"), "as a new loader has it, where nobody changed it");
    assert_eq!(m1["inputs"]["dit"], m2["inputs"]["dit"], "the same file");
    assert_eq!(linked(&req, &e["inputs"]["te"]).1["inputs"]["args"], json!("--act fp16"));
    assert_eq!(linked(&req, &req["nodes"][&dec]["inputs"]["vae"]).1["inputs"]["args"], json!("--free-rounding"));
    let others: Vec<&Value> = req["nodes"].as_object().unwrap().values().filter(|n| !n["type"].as_str().unwrap().starts_with("load-")).collect();
    assert!(others.iter().all(|n| n["inputs"].get("args").is_none()), "the loaders' alone: {others:?}");
    assert!(app.graph.nodes.iter().filter(|n| matches!(n.op, Op::LoadModel | Op::LoadTe | Op::LoadVae)).all(|n| !has_advanced(n)));
}

#[test]
fn version_3_nodes_with_a_way_become_that_node() {
    let dir = temp_dir("graph-v3-local");
    let mut app = App::new(dir.clone(), Arc::new(|| {}));
    let inst = crate::instances::add(&mut app, "box".into(), crate::conn::ConnSettings::default());
    let path = file::tab_path(&dir, inst, 3);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    // Load Image (two pictures, a mask on the first) → Size (Pad) → Mask (from input mask, grown) → the encoder's Mask;
    // its reference and start image wired; Solid Mask; Output that saves (its text is port 3); a control map
    std::fs::write(
        &path,
        r#"{"version": 3, "nodes": [
            {"id": 1, "op": "load-images", "x": 0, "y": 0, "params": {}, "images": [{"file": "a.png", "name": "a.png", "mask": "mask_a.png"}, {"file": "b.png", "name": "b.png"}]},
            {"id": 2, "op": "transform", "x": 300, "y": 0, "params": {"mode": "扩边", "left": 8}},
            {"id": 3, "op": "mask", "x": 300, "y": 300, "params": {"source": "输入遮罩", "grow": 4}},
            {"id": 4, "op": "encode", "x": 600, "y": 0, "params": {"mode": "自动", "prompt": "p", "control_strength": 0.5}},
            {"id": 5, "op": "mask", "x": 0, "y": 600, "params": {"source": "纯色", "value": 0.3}},
            {"id": 6, "op": "text", "x": 0, "y": 800, "params": {"text": "hi"}},
            {"id": 7, "op": "output", "x": 900, "y": 800, "params": {"save": true, "prefix": "pre"}},
            {"id": 8, "op": "control-map", "x": 0, "y": 1000, "params": {}}],
          "wires": [{"from": 1, "out": 0, "to": 2, "port": 0}, {"from": 2, "out": 1, "to": 3, "port": 0}, {"from": 3, "out": 0, "to": 4, "port": 4},
                    {"from": 2, "out": 0, "to": 4, "port": 3}, {"from": 1, "out": 0, "to": 4, "port": 2}, {"from": 6, "out": 0, "to": 7, "port": 3}],
          "pan": [0, 0], "zoom": 1, "batch": 1}"#,
    )
    .unwrap();
    let g = file::load_tab(&mut app, inst, 3);
    let op = |id: u64| g.node(id).map(|n| n.op);
    assert_eq!([op(1), op(2), op(3), op(4), op(5), op(6), op(7), op(8)], [Some(Op::LoadImage), Some(Op::ExpandCanvas), Some(Op::MaskAdjust), Some(Op::Encode), Some(Op::SolidMask), Some(Op::TextBox), Some(Op::SaveAny), None]);
    assert_eq!(g.node(1).unwrap().text("image"), "a.png", "the first picture");
    assert_eq!((g.node(2).unwrap().num("left"), g.node(3).unwrap().num("grow"), g.node(5).unwrap().num("value")), (Some(8.0), Some(4.0), Some(0.3)));
    assert_eq!(g.input_of(4, port(Op::Encode, "image_1").unwrap()), Some((2, 0)), "起始图: image_1");
    assert_eq!(g.input_of(4, port(Op::Encode, "image_2").unwrap()), Some((1, 0)), "参考图 beside it: image_2");
    assert!(g.wires.iter().all(|w| !(w.to == 4 && w.from == 3)), "the encoder takes no mask");
    assert_eq!(g.input_of(7, 0), Some((6, 0)), "保存's text");
    assert_eq!(g.node(7).unwrap().text("prefix"), "pre");
    assert_eq!(g.node(4).unwrap().text("prompt"), "p");
}

#[test]
fn version_4_encoders_and_decoders_become_todays() {
    let dir = temp_dir("graph-v4");
    let mut app = App::new(dir.clone(), Arc::new(|| {}));
    let inst = crate::instances::add(&mut app, "box".into(), crate::conn::ConnSettings::default());
    let path = file::tab_path(&dir, inst, 4);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    // two chains on one set of loaders: a MOSS-Image edit (image_1 a reference, the latent the encoder's) and a
    // inpainting (image_1 into the latent, through a Latent Mask)
    std::fs::write(
        &path,
        r#"{"version": 4, "nodes": [
            {"id": 1, "op": "load-model", "x": 0, "y": 0, "params": {"dit": "moss_image_sft_int8_convrot.safetensors"}},
            {"id": 2, "op": "load-te", "x": 0, "y": 200, "params": {}},
            {"id": 3, "op": "load-vae", "x": 0, "y": 300, "params": {}},
            {"id": 4, "op": "load-image", "x": 0, "y": 500, "params": {"image": "a.png"}},
            {"id": 5, "op": "encode", "x": 300, "y": 0, "params": {"mode": "MOSS-Image", "prompt": "make it red", "edit_format": "aitk"}},
            {"id": 6, "op": "sample", "x": 600, "y": 0, "params": {"steps": 8}},
            {"id": 7, "op": "decode", "x": 900, "y": 0, "params": {}},
            {"id": 8, "op": "encode", "x": 300, "y": 600, "params": {"mode": "MOSS-Image", "prompt": "a balloon"}},
            {"id": 9, "op": "latent-mask", "x": 600, "y": 800, "params": {}},
            {"id": 10, "op": "sample", "x": 600, "y": 600, "params": {"denoise": 1}},
            {"id": 11, "op": "decode", "x": 900, "y": 600, "params": {}},
            {"id": 12, "op": "preview", "x": 1200, "y": 0, "params": {}}],
          "wires": [{"from": 2, "out": 0, "to": 5, "port": 0}, {"from": 3, "out": 0, "to": 5, "port": 1}, {"from": 4, "out": 0, "to": 5, "port": 2},
                    {"from": 1, "out": 0, "to": 6, "port": 0}, {"from": 5, "out": 0, "to": 6, "port": 1}, {"from": 5, "out": 1, "to": 6, "port": 2}, {"from": 5, "out": 2, "to": 6, "port": 3},
                    {"from": 6, "out": 0, "to": 7, "port": 0}, {"from": 3, "out": 0, "to": 7, "port": 1}, {"from": 7, "out": 0, "to": 12, "port": 0},
                    {"from": 2, "out": 0, "to": 8, "port": 0}, {"from": 3, "out": 0, "to": 8, "port": 1}, {"from": 4, "out": 0, "to": 8, "port": 2},
                    {"from": 8, "out": 2, "to": 9, "port": 0}, {"from": 4, "out": 1, "to": 9, "port": 1},
                    {"from": 1, "out": 0, "to": 10, "port": 0}, {"from": 8, "out": 0, "to": 10, "port": 1}, {"from": 8, "out": 1, "to": 10, "port": 2}, {"from": 9, "out": 0, "to": 10, "port": 3},
                    {"from": 10, "out": 0, "to": 11, "port": 0}, {"from": 3, "out": 0, "to": 11, "port": 1}],
          "pan": [0, 0], "zoom": 1, "batch": 1}"#,
    )
    .unwrap();
    let g = file::load_tab(&mut app, inst, 4);
    let op = |id: u64| g.node(id).unwrap().op;
    assert_eq!([op(5), op(7), op(8), op(11)], [Op::Encode, Op::VaeDecode, Op::Encode, Op::VaeDecode]);
    assert_eq!(g.node(5).unwrap().text("edit_format"), "aitk");
    // the edit: image_1 stays a reference; the latent it made is a VAE Encode of it
    assert_eq!(g.input_of(5, port(Op::Encode, "image_1").unwrap()), Some((4, 0)));
    let (l, _) = g.input_of(6, smp::latent()).unwrap();
    assert_eq!(op(l), Op::VaeEncode);
    assert_eq!((g.input_of(l, venc::image()), g.input_of(l, venc::vae())), (Some((4, 0)), Some((3, 0))));
    assert_eq!((g.input_of(6, smp::pos()), g.input_of(6, smp::neg())), (Some((5, 0)), Some((5, 1))));
    assert_eq!((g.input_of(7, dec::latent()), g.input_of(7, dec::vae()), g.input_of(12, 0)), (Some((6, 0)), Some((3, 0)), Some((7, 0))));
    // the inpainting: image_1 was its start picture only
    assert_eq!(g.input_of(8, port(Op::Encode, "image_1").unwrap()), None);
    let (l, _) = g.input_of(9, lmask::latent()).unwrap();
    assert_eq!((op(l), g.input_of(l, venc::image())), (Op::VaeEncode, Some((4, 0))));
    assert_eq!(g.input_of(9, lmask::mask()), Some((4, 1)));
    assert_eq!(g.input_of(10, smp::latent()), Some((9, 0)));
    // saved again, it is a file of now
    let mut app2 = App::new(dir.clone(), Arc::new(|| {}));
    app2.load_instance(inst);
    app2.graph = g;
    app2.graph.tab = 4;
    save(&app2);
    wait_for(&path, |v| v["version"] == json!(file::VERSION) && v["nodes"].as_array().is_some_and(|a| a.iter().any(|n| n["op"] == "text-encode")));
}

#[test]
fn closing_a_tab_keeps_it_for_reopening() {
    let dir = temp_dir("graph-tabs");
    let mut app = App::new(dir.clone(), Arc::new(|| {}));
    app.demo = false;
    let inst = crate::instances::add(&mut app, "box".into(), crate::conn::ConnSettings::default());
    app.load_instance(inst);
    let first = app.graph.tab;
    crate::instances::new_tab(&mut app);
    let second = app.graph.tab;
    assert_ne!(first, second);
    assert!(app.graph.nodes.is_empty(), "a new tab is empty");
    app.graph.add(Op::TextBox, 0.0, 0.0);
    crate::instances::close_tab(&mut app, second);
    assert_eq!(app.graph.tab, first);
    assert_eq!(crate::instances::tabs(&app).len(), 1);
    crate::instances::reopen_tab(&mut app);
    assert_eq!(app.graph.tab, second);
    assert_eq!(app.graph.nodes.len(), 1, "with what it had");
    // the last tab closed leaves none, and the instance's page in view; the instance stays open
    crate::instances::close_tab(&mut app, second);
    crate::instances::close_tab(&mut app, first);
    assert_eq!((crate::instances::tabs(&app).len(), app.graph.tab, app.open), (0, 0, Some(inst)));
    assert!(app.home && app.place == crate::app::Place::Instances && app.parked.is_empty());
    // the one closed last comes back into it
    crate::instances::reopen_tab(&mut app);
    assert_eq!((app.graph.tab, app.home, app.parked.len()), (first, false, 0));
    // none open is kept as that, and opening the instance again makes an empty one
    crate::instances::close_tab(&mut app, first);
    app.close_instance(false);
    crate::instances::enter(&mut app, inst);
    assert_eq!((crate::instances::tabs(&app).len(), app.graph.tab), (0, 0));
    crate::instances::open(&mut app, inst);
    assert_eq!((crate::instances::tabs(&app).len(), app.graph.nodes.len(), app.parked.len()), (1, 0, 0));
}

/// What this app sends for each family's chains, written to $KORAT_DUMP_REQUESTS (one JSON file per graph) for a
/// check against a real backend: `cargo test dump_requests -- --ignored`.
#[test]
#[ignore]
fn dump_requests() {
    let dir = std::path::PathBuf::from(std::env::var("KORAT_DUMP_REQUESTS").expect("KORAT_DUMP_REQUESTS"));
    std::fs::create_dir_all(&dir).unwrap();
    let write = |name: &str, req: &Value| std::fs::write(dir.join(format!("{name}.json")), serde_json::to_vec_pretty(req).unwrap()).unwrap();
    for fam in ["qwen", "krea", "ideogram", "h3", "moss"] {
        let mut app = demo_app();
        let (c, _) = chain_out(&mut app.graph, 0.0, 0.0, fam);
        set(&mut app, c.enc, "prompt", json!("a red fox sitting in fresh snow, morning light, photo"));
        set(&mut app, c.lat, "width", json!(512.0));
        set(&mut app, c.lat, "height", json!(512.0));
        set(&mut app, c.smp, "seed", json!(7.0));
        set(&mut app, c.smp, "control", json!("固定"));
        refresh_families(&mut app);
        let (_, req) = run_and_send(&mut app, c.dec);
        write(&format!("{fam}-t2i"), &req);
        if fam == "h3" {
            continue;
        }
        // inpainting (VAE Encode -> Latent Mask) and, for the families that edit, the same picture as image_1
        let load = app.graph.add(Op::LoadImage, -400.0, 600.0);
        picture(&mut app, load, 512, 512, 0.3);
        let venc = app.graph.add(Op::VaeEncode, 400.0, 700.0);
        let lm = app.graph.add(Op::LatentMask, 700.0, 800.0);
        let mask = app.graph.add(Op::SolidMask, 400.0, 900.0);
        let g = &mut app.graph;
        g.connect(load, 0, venc, venc::image()).unwrap();
        g.connect(c.vae, 0, venc, venc::vae()).unwrap();
        g.connect(venc, 0, lm, lmask::latent()).unwrap();
        g.connect(mask, 0, lm, lmask::mask()).unwrap();
        g.connect(lm, 0, c.smp, smp::latent()).unwrap();
        if let Some(p) = port(Op::Encode, "image_1") {
            g.connect(load, 0, c.enc, p).unwrap();
        }
        g.node_mut(mask).unwrap().params.extend(params(&[("value", json!(1.0)), ("width", json!(512.0)), ("height", json!(512.0))]));
        g.node_mut(c.smp).unwrap().params.insert("denoise".into(), json!(0.6));
        let (_, req) = run_and_send(&mut app, c.dec);
        write(&format!("{fam}-inpaint-edit"), &req);
    }
}

/// More requests for the real-backend check: edits sized by their reference (no latent; Ideogram's snapback), H3
/// audio-video as a chain, a MOSS-Image latent refined by Ideogram.
#[test]
#[ignore]
fn dump_requests_2() {
    let dir = std::path::PathBuf::from(std::env::var("KORAT_DUMP_REQUESTS").expect("KORAT_DUMP_REQUESTS"));
    std::fs::create_dir_all(&dir).unwrap();
    let write = |name: &str, req: &Value| std::fs::write(dir.join(format!("{name}.json")), serde_json::to_vec_pretty(req).unwrap()).unwrap();
    for fam in ["ideogram", "qwen"] {
        let mut app = demo_app();
        let (c, _) = chain_out(&mut app.graph, 0.0, 0.0, fam);
        set(&mut app, c.enc, "prompt", json!("make it a night scene with stars"));
        set(&mut app, c.smp, "seed", json!(5.0));
        set(&mut app, c.smp, "control", json!("固定"));
        let load = app.graph.add(Op::LoadImage, -400.0, 600.0);
        picture(&mut app, load, 600, 440, 0.3);
        app.graph.connect(load, 0, c.enc, port(Op::Encode, "image_1").unwrap()).unwrap();
        app.graph.disconnect(c.smp, smp::latent());
        app.graph.nodes.retain(|n| n.id != c.lat);
        refresh_families(&mut app);
        let (_, req) = run_and_send(&mut app, c.dec);
        assert!(req["nodes"].as_object().unwrap().values().all(|n| n["type"] != "empty-latent"));
        write(&format!("{fam}-edit-by-reference"), &req);
    }
    // H3 audio-video: the H3 encoder, an Empty Latent with a length, the decoder's video
    let mut app = demo_app();
    let (c, _) = chain_out(&mut app.graph, 0.0, 0.0, "h3v");
    set(&mut app, c.model, "dit", json!("minimax_h3_video_int8_convrot.safetensors"));
    set(&mut app, c.enc, "prompt", json!("ocean waves at sunset, gulls calling"));
    set(&mut app, c.lat, "width", json!(512.0));
    set(&mut app, c.lat, "height", json!(288.0));
    set(&mut app, c.lat, "length", json!(39.0));
    set(&mut app, c.smp, "seed", json!(3.0));
    set(&mut app, c.smp, "control", json!("固定"));
    refresh_families(&mut app);
    assert_eq!(app.graph.node(c.dec).unwrap().family(), "h3v");
    assert!(app.graph.node(c.lat).unwrap().shows_widget("length"), "the length");
    let (dec_id, req) = run_and_send(&mut app, c.dec);
    assert_eq!(req["outputs"], json!([[dec_id, 0]]), "the output it has");
    assert!(matches!(app.graph.node(c.dec).unwrap().outs.first(), Some(Some(Data::Video(v))) if v.len() == 1), "the demo's video on the video output");
    write("h3v-video", &req);
    // a MOSS-Image picture's latent refined by Ideogram (the same VAE's latents, converted)
    let mut app = demo_app();
    let (c, _) = chain_out(&mut app.graph, 0.0, 0.0, "moss");
    set(&mut app, c.enc, "prompt", json!("a lighthouse on a cliff, stormy sea, photo"));
    set(&mut app, c.lat, "width", json!(512.0));
    set(&mut app, c.lat, "height", json!(512.0));
    set(&mut app, c.smp, "seed", json!(11.0));
    set(&mut app, c.smp, "control", json!("固定"));
    let g = &mut app.graph;
    let m2 = g.add(Op::LoadModel, 0.0, 900.0);
    let t2 = g.add(Op::LoadTe, 0.0, 1100.0);
    let e2 = g.add(Op::Encode, 340.0, 900.0);
    let s2 = g.add(Op::Sample, 720.0, 900.0);
    let d2 = g.add(Op::VaeDecode, 1060.0, 900.0);
    g.connect(m2, 0, s2, smp::model()).unwrap();
    g.connect(t2, 0, e2, port(Op::Encode, "te").unwrap()).unwrap();
    g.connect(e2, 0, s2, smp::pos()).unwrap();
    g.connect(c.smp, 0, s2, smp::latent()).unwrap();
    g.connect(s2, 0, d2, dec::latent()).unwrap();
    g.connect(c.vae, 0, d2, dec::vae()).unwrap();
    set(&mut app, m2, "dit", json!("ideogram_4.6_fp8.safetensors"));
    set(&mut app, e2, "prompt", json!("a lighthouse on a cliff, stormy sea, photo"));
    set(&mut app, s2, "denoise", json!(0.45));
    set(&mut app, s2, "seed", json!(12.0));
    set(&mut app, s2, "control", json!("固定"));
    refresh_families(&mut app);
    let (_, req) = run_and_send(&mut app, d2);
    write("moss-then-ideogram", &req);
}

/// Z-Image, Krea 2 and Anima for the real-backend check: from words, by a reference picture, a part of a picture anew. The
/// backend runs the files too (`app_requests` in backend/src/pictures_record.rs).
#[test]
#[ignore]
fn dump_requests_4() {
    let dir = std::path::PathBuf::from(std::env::var("KORAT_DUMP_REQUESTS").expect("KORAT_DUMP_REQUESTS"));
    std::fs::create_dir_all(&dir).unwrap();
    for fam in IMAGE_FAMS {
        for what in ["t2i", "edit", "inpaint"] {
            if what == "edit" && shown_pictures(fam) == 0 {
                continue;
            }
            let mut app = demo_app();
            let c = image_chain(&mut app, fam);
            let load = app.graph.add(Op::LoadImage, -400.0, 600.0);
            match what {
                "edit" => {
                    picture(&mut app, load, 256, 192, 0.3);
                    app.graph.connect(load, 0, c.enc, port(Op::Encode, "image_1").unwrap()).unwrap();
                    app.graph.nodes.retain(|n| n.id != c.lat);
                    app.graph.wires.retain(|w| w.from != c.lat);
                }
                "inpaint" => {
                    picture(&mut app, load, 256, 192, 0.3);
                    let g = &mut app.graph;
                    let (venc, lm, mask) = (g.add(Op::VaeEncode, 400.0, 700.0), g.add(Op::LatentMask, 700.0, 800.0), g.add(Op::SolidMask, 400.0, 900.0));
                    g.connect(load, 0, venc, venc::image()).unwrap();
                    g.connect(c.vae, 0, venc, venc::vae()).unwrap();
                    g.connect(venc, 0, lm, lmask::latent()).unwrap();
                    g.connect(mask, 0, lm, lmask::mask()).unwrap();
                    g.connect(lm, 0, c.smp, smp::latent()).unwrap();
                    g.node_mut(mask).unwrap().params.extend(params(&[("value", json!(1.0)), ("width", json!(256.0)), ("height", json!(192.0))]));
                    set(&mut app, c.smp, "denoise", json!(0.6));
                }
                _ => {}
            }
            refresh_families(&mut app);
            let (_, req) = run_and_send(&mut app, c.dec);
            std::fs::write(dir.join(format!("{fam}-{what}.json")), serde_json::to_vec_pretty(&req).unwrap()).unwrap();
        }
    }
}

/// LTX for the real-backend check: from words and on from a picture, the undistilled model guided, the other in one stage and in two.
#[test]
#[ignore]
fn dump_requests_5() {
    let dir = std::path::PathBuf::from(std::env::var("KORAT_DUMP_REQUESTS").expect("KORAT_DUMP_REQUESTS"));
    std::fs::create_dir_all(&dir).unwrap();
    let (dev, fast) = ("ltx-2.5-22b-dev-transformer-bf16.safetensors", "ltx-2.5-22b-distilled-transformer-bf16.safetensors");
    let up = "ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors";
    for (name, dit, up, picture_in) in [("ltx25-dev-t2v", dev, "", false), ("ltx25-dev-i2v", dev, "", true), ("ltx25-t2v", fast, "", false), ("ltx25-two-stages-i2v", fast, up, true)] {
        let mut app = demo_app();
        let c = add_chain(&mut app.graph, 0.0, 0.0, "ltx25");
        let out = app.graph.add(Op::Preview, 1440.0, 0.0);
        app.graph.connect(c.dec, 0, out, 0).unwrap();
        set_param(&mut app, c.model, "dit", json!(dit));
        refresh_families(&mut app);
        set(&mut app, c.enc, "prompt", json!("a red fox runs through fresh snow, the wind howls"));
        for (k, v) in [("seed", json!(7.0)), ("control", json!("固定")), ("steps", json!(3.0))] {
            set(&mut app, c.smp, k, v);
        }
        if dit == dev {
            set(&mut app, c.smp, "cfg", json!(3.0));
        }
        if !up.is_empty() {
            set_param(&mut app, c.smp, "latent_upscaler", json!(up));
        }
        for (k, v) in [("width", 1280.0), ("height", 704.0), ("seconds", 5.0)] {
            set(&mut app, c.lat, k, json!(v));
        }
        if picture_in {
            let load = app.graph.add(Op::LoadImage, -400.0, 600.0);
            picture(&mut app, load, 600, 440, 0.3);
            app.graph.connect(load, 0, c.enc, port(Op::Encode, "image_1").unwrap()).unwrap();
        }
        refresh_families(&mut app);
        let (_, req) = run_and_send(&mut app, c.dec);
        std::fs::write(dir.join(format!("{name}.json")), serde_json::to_vec_pretty(&req).unwrap()).unwrap();
    }
}

const IMAGE_FAMS: [&str; 3] = ["zimage", "krea", "anima"];

/// A chain of one of them at 256x192, ready to run.
fn image_chain(app: &mut App, fam: &str) -> Chain {
    let c = add_chain(&mut app.graph, 0.0, 0.0, fam);
    let out = app.graph.add(Op::Preview, 1440.0, 0.0);
    app.graph.connect(c.dec, 0, out, 0).unwrap();
    refresh_families(app);
    set(app, c.enc, "prompt", json!("a red fox sitting in fresh snow"));
    for (k, v) in [("seed", json!(7.0)), ("control", json!("固定")), ("steps", json!(4.0)), ("cfg", json!(2.0)), ("sampler", json!("official"))] {
        set(app, c.smp, k, v);
    }
    set(app, c.lat, "width", json!(256.0));
    set(app, c.lat, "height", json!(192.0));
    c
}

#[test]
fn image_model_chains_follow_their_model() {
    let list = |app: &App, key: &str, id: u64| choices(app, key, app.graph.node(id).unwrap());
    let shown = |app: &App, id: u64, key: &str| app.graph.node(id).unwrap().shows_input(port(app.graph.node(id).unwrap().op, key).unwrap());
    let d = |app: &App, id: u64, w: &str| app.graph.node(id).unwrap().shows_widget(w);
    for (fam, dit, te, vae) in [
        ("zimage", "z_image_turbo_bf16.safetensors", "qwen_3_4b.safetensors", "ae.safetensors"),
        ("krea", "krea2_turbo_int8_convrot.safetensors", "qwen3vl_4b_bf16.safetensors", "qwen_image_vae.safetensors"),
        ("anima", "anima_base_v1.safetensors", "qwen_3_06b_base.safetensors", "qwen_image_vae.safetensors"),
    ] {
        let mut app = demo_app();
        let c = image_chain(&mut app, fam);
        assert_eq!(app.graph.node(c.model).unwrap().text("dit"), dit, "an empty loader takes the encoder's family");
        for id in [c.model, c.enc, c.smp, c.dec, c.lat] {
            assert_eq!(app.graph.node(id).unwrap().family(), fam);
        }
        assert_eq!((list(&app, "te", c.te), list(&app, "vae", c.vae)), (vec![String::new(), te.into()], vec![String::new(), vae.into()]), "{fam}");
        assert!(d(&app, c.te, REST) && d(&app, c.model, REST) && d(&app, c.model, "loras"), "{fam}");
        assert!(["sampler", "scheduler", "cfg", "cache_blocks", "denoise"].iter().all(|w| d(&app, c.smp, w)) && shown(&app, c.smp, "negative"), "{fam}");
        assert_eq!(choice_label(app.graph.node(c.smp).unwrap(), "sampler", "official"), "官方");
        // it runs, and what is sent has no more than there is
        let (dec, req) = run_and_send(&mut app, c.dec);
        let (_, s) = linked(&req, &req["nodes"][&dec]["inputs"]["latent"]);
        assert_eq!((&s["inputs"]["sampler"], &s["inputs"]["steps"]), (&json!("official"), &json!(4)));
        let (_, e) = linked(&req, &s["inputs"]["positive"]);
        assert_eq!(e["type"].as_str(), Some("text-encode"));
        // a decoder without its VAE does not run
        app.graph.disconnect(c.dec, dec::vae());
        assert!(run::missing_input(&app.graph, app.graph.node(c.dec).unwrap()).is_some(), "{fam}");
    }
    assert_eq!(["h3", "h3v", "qwen", "moss", "ideogram", "zimage"].map(shown_pictures), [16, 9, 5, 5, 4, 8]);
}

/// The reference pictures a family's encoder takes.
fn shown_pictures(fam: &str) -> usize {
    // (Anima's go through an adapter, which is not loaded)
    let f = &library::active().families[fam];
    if f["pictures_by"].is_string() { 0 } else { f["pictures"].as_u64().unwrap_or(0) as usize }
}

/// The one encoder follows the model that samples: what one takes and another does not goes when the model changes, and the text encoders and LoRAs
/// offered change with it.
#[test]
fn one_encoder_for_every_model() {
    let mut app = demo_app();
    let c = image_chain(&mut app, "qwen");
    let lists = |app: &App| (choices(app, "te", app.graph.node(c.te).unwrap())[1].clone(), choices(app, "loras", app.graph.node(c.model).unwrap()));
    assert_eq!(lists(&app), ("qwen3vl_8b_int8_convrot.safetensors".to_owned(), vec!["Qwen2.1_Anything2RealCharacters.safetensors".to_owned()]));
    let load = app.graph.add(Op::LoadImage, -400.0, 600.0);
    picture(&mut app, load, 256, 192, 0.3);
    app.graph.connect(load, 0, c.enc, port(Op::Encode, "image_1").unwrap()).unwrap();
    let kind = |app: &mut App| {
        let (dec, req) = run_and_send(app, c.dec);
        let (_, s) = linked(&req, &req["nodes"][&dec]["inputs"]["latent"]);
        let e = linked(&req, &s["inputs"]["positive"]).1.clone();
        (app.graph.node(c.enc).unwrap().family(), e["inputs"].get("image_1").is_some(), e["inputs"].get("vae").is_some())
    };
    assert_eq!(kind(&mut app), ("qwen".into(), true, true));
    set_param(&mut app, c.model, "dit", json!("moss_image_sft_int8_convrot.safetensors"));
    refresh_families(&mut app);
    let after = lists(&app);
    assert!(after.0 == "qwen3.5_9b_bf16.safetensors" && after.1.len() == 4, "{after:?}");
    assert_eq!(kind(&mut app), ("moss".into(), true, true));
    // the inputs are the same for every model
    set_param(&mut app, c.model, "dit", json!("z_image_turbo_bf16.safetensors"));
    refresh_families(&mut app);
    let shows = |app: &App, k: &str| app.graph.node(c.enc).unwrap().shows_input(port(Op::Encode, k).unwrap());
    assert!(shows(&app, "image_1") && shows(&app, "image_2"));
    assert_eq!(kind(&mut app), ("zimage".into(), true, true));
    app.graph.disconnect(c.enc, port(Op::Encode, "image_1").unwrap());
    assert_eq!(kind(&mut app), ("zimage".into(), false, true));
    app.graph.disconnect(c.enc, port(Op::Encode, "vae").unwrap());
    refresh_families(&mut app);
    assert!(shows(&app, "image_1") && shows(&app, "vae") && shows(&app, "te"));
    // more pictures than a model reads
    set_param(&mut app, c.model, "dit", json!("Ray Qwen2.1编辑强化 turbo v1 int8convrot.safetensors"));
    for k in 1..=6 {
        app.graph.connect(load, 0, c.enc, port(Op::Encode, &format!("image_{k}")).unwrap()).unwrap();
    }
    refresh_families(&mut app);
    assert_eq!((app.graph.node(c.enc).unwrap().family().as_str(), stops(&mut app, c.enc).as_deref()), ("qwen", Some("这个模型最多读 5 张图像")));
}

/// A data folder for a live run against a running instance (`korat --headless --live --run-graph --data DIR`): an
/// Ideogram edit sized by its reference, an H3 audio-video chain (KORAT_LIVE_H3V names its model), a MOSS-Image picture
/// refined by Ideogram. `KORAT_LIVE_DIR=… KORAT_LIVE_HOST=… KORAT_LIVE_INSTANCE=… [KORAT_LIVE_HOME=…] cargo test
/// make_live_data -- --ignored`
#[test]
#[ignore]
fn make_live_data() {
    let dir = std::path::PathBuf::from(std::env::var("KORAT_LIVE_DIR").expect("KORAT_LIVE_DIR"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("inputs")).unwrap();
    std::fs::write(dir.join("inputs/ref.png"), crate::demo::synthetic(600, 440, 0.3)).unwrap();
    let mut app = App::new(dir.clone(), Arc::new(|| {}));
    let env = |k: &str| std::env::var(k).unwrap_or_default();
    let conn = crate::conn::ConnSettings { host: env("KORAT_LIVE_HOST"), name: env("KORAT_LIVE_INSTANCE"), home: env("KORAT_LIVE_HOME"), ..Default::default() };
    let inst = crate::instances::add(&mut app, env("KORAT_LIVE_INSTANCE"), conn);
    app.load_instance(inst);
    app.graph.nodes.clear();
    app.graph.wires.clear();
    // Ideogram edit at the reference's size (no latent), snapback on
    let c = add_chain(&mut app.graph, 0.0, 0.0, "ideogram");
    let load = app.graph.add(Op::LoadImage, -400.0, 0.0);
    set(&mut app, load, "image", json!("ref.png"));
    app.graph.connect(load, 0, c.enc, port(Op::Encode, "image_1").unwrap()).unwrap();
    app.graph.disconnect(c.smp, smp::latent());
    app.graph.nodes.retain(|n| n.id != c.lat);
    set(&mut app, c.enc, "prompt", json!("make it a night scene with stars"));
    set(&mut app, c.smp, "seed", json!(5.0));
    set(&mut app, c.smp, "control", json!("固定"));
    // H3 audio-video
    if !env("KORAT_LIVE_H3V").is_empty() {
        let v = add_chain(&mut app.graph, 0.0, 900.0, "h3v");
        set(&mut app, v.model, "dit", json!(env("KORAT_LIVE_H3V")));
        set(&mut app, v.enc, "prompt", json!("ocean waves at sunset, gulls calling"));
        set(&mut app, v.lat, "width", json!(512.0));
        set(&mut app, v.lat, "height", json!(288.0));
        set(&mut app, v.lat, "length", json!(39.0));
        set(&mut app, v.smp, "seed", json!(3.0));
        set(&mut app, v.smp, "control", json!("固定"));
    }
    // MOSS-Image, then Ideogram on its latent
    let m = add_chain(&mut app.graph, 0.0, 1800.0, "moss");
    set(&mut app, m.enc, "prompt", json!("a lighthouse on a cliff, stormy sea, photo"));
    set(&mut app, m.lat, "width", json!(512.0));
    set(&mut app, m.lat, "height", json!(512.0));
    set(&mut app, m.smp, "seed", json!(11.0));
    set(&mut app, m.smp, "control", json!("固定"));
    let g = &mut app.graph;
    let m2 = g.add(Op::LoadModel, 0.0, 2700.0);
    let t2 = g.add(Op::LoadTe, 0.0, 2900.0);
    let e2 = g.add(Op::Encode, 340.0, 2700.0);
    let s2 = g.add(Op::Sample, 720.0, 2700.0);
    let d2 = g.add(Op::VaeDecode, 1060.0, 2700.0);
    g.connect(m2, 0, s2, smp::model()).unwrap();
    g.connect(t2, 0, e2, port(Op::Encode, "te").unwrap()).unwrap();
    g.connect(e2, 0, s2, smp::pos()).unwrap();
    g.connect(m.smp, 0, s2, smp::latent()).unwrap();
    g.connect(s2, 0, d2, dec::latent()).unwrap();
    g.connect(m.vae, 0, d2, dec::vae()).unwrap();
    set(&mut app, e2, "prompt", json!("a lighthouse on a cliff, stormy sea, photo"));
    set(&mut app, s2, "denoise", json!(0.45));
    set(&mut app, s2, "seed", json!(12.0));
    set(&mut app, s2, "control", json!("固定"));
    app.graph.loaded = true;
    file::save(&app);
    crate::app::flush_writes();
    app.save();
    crate::app::flush_writes();
}

/// ... one of Korat's own workflows as its user opens it (KORAT_LIVE_WORKFLOW: its title), with a prompt (KORAT_LIVE_PROMPT), a picture and a video (KORAT_LIVE_IMAGE, KORAT_LIVE_VIDEO: files)
/// where it takes them; KORAT_LIVE_SET: values of options besides, `{"sample": {"seed": 5}}`. As [`make_live_data`].
#[test]
#[ignore]
fn make_live_workflow() {
    let env = |k: &str| std::env::var(k).unwrap_or_default();
    let dir = std::path::PathBuf::from(std::env::var("KORAT_LIVE_DIR").expect("KORAT_LIVE_DIR"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("inputs")).unwrap();
    let mut app = App::new(dir.clone(), Arc::new(|| {}));
    let conn = crate::conn::ConnSettings { host: env("KORAT_LIVE_HOST"), name: env("KORAT_LIVE_INSTANCE"), home: env("KORAT_LIVE_HOME"), ..Default::default() };
    let inst = crate::instances::add(&mut app, env("KORAT_LIVE_INSTANCE"), conn);
    app.load_instance(inst);
    crate::library::open(&mut app, &format!("官方:{}", env("KORAT_LIVE_WORKFLOW")));
    let all: Vec<(u64, Op)> = app.graph.nodes.iter().map(|n| (n.id, n.op)).collect();
    let mut said: BTreeMap<String, BTreeMap<String, Value>> = serde_json::from_str(&env("KORAT_LIVE_SET")).unwrap_or_default();
    for (file, node, key) in [("KORAT_LIVE_IMAGE", "load-image", "image"), ("KORAT_LIVE_VIDEO", "load-video", "video")] {
        let from = env(file);
        if !from.is_empty() {
            let name = std::path::Path::new(&from).file_name().unwrap().to_string_lossy().into_owned();
            std::fs::copy(&from, dir.join("inputs").join(&name)).unwrap();
            said.entry(node.into()).or_default().insert(key.into(), json!(name));
        }
    }
    let mut asked = false;
    for (id, op) in all {
        if def(op).widget("prompt").is_some() {
            set(&mut app, id, "prompt", json!(env("KORAT_LIVE_PROMPT")));
            asked = true;
        }
        for (k, v) in said.get(def(op).key).into_iter().flatten() {
            assert!(def(op).widget(k).is_some(), "{} has no {k}", def(op).key);
            set(&mut app, id, Box::leak(k.clone().into_boxed_str()), v.clone());
        }
    }
    assert!(asked || env("KORAT_LIVE_PROMPT").is_empty());
    app.graph.loaded = true;
    file::save(&app);
    crate::app::flush_writes();
    app.save();
    crate::app::flush_writes();
}

/// ... the models of Qwen2.5-VL's line and ERNIE-Image a running instance has (the first listed of each family), as [`image_chain`] makes a chain: a
/// LoRA on Qwen-Image, two pictures into -Edit, three layers, LongCat-Image's prompt written anew. As [`make_live_data`].
#[test]
#[ignore]
fn make_live_images() {
    let env = |k: &str| std::env::var(k).unwrap_or_default();
    let dir = std::path::PathBuf::from(std::env::var("KORAT_LIVE_DIR").expect("KORAT_LIVE_DIR"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("inputs")).unwrap();
    for (k, (w, h)) in [(600, 440), (300, 400)].into_iter().enumerate() {
        std::fs::write(dir.join(format!("inputs/ref{k}.png")), crate::demo::synthetic(w, h, 0.3 + k as f32)).unwrap();
    }
    let mut app = App::new(dir.clone(), Arc::new(|| {}));
    let conn = crate::conn::ConnSettings { host: env("KORAT_LIVE_HOST"), name: env("KORAT_LIVE_INSTANCE"), home: env("KORAT_LIVE_HOME"), ..Default::default() };
    let inst = crate::instances::add(&mut app, env("KORAT_LIVE_INSTANCE"), conn);
    app.load_instance(inst);
    app.graph.nodes.clear();
    app.graph.wires.clear();
    for (k, (fam, dit, pictures)) in [
        ("qwen-image", "qwen_image_2512_bf16.safetensors", 0),
        ("qwen-image-edit", "qwen_image_edit_2511_bf16.safetensors", 2),
        ("qwen-image-layered", "qwen_image_layered_bf16.safetensors", 1),
        ("longcat-image", "longcat_image_bf16.safetensors", 0),
        ("longcat-image-edit", "longcat_image_edit_turbo_bf16.safetensors", 1),
        ("realrestorer", "realrestorer_bf16.safetensors", 1),
        ("ernie-image", "ernie-image-turbo.safetensors", 0),
    ]
    .into_iter()
    .enumerate()
    {
        let y = 700.0 * k as f32;
        let c = add_chain(&mut app.graph, 0.0, y, fam);
        let out = app.graph.add(Op::Preview, 1440.0, y);
        app.graph.connect(c.dec, 0, out, 0).unwrap();
        for i in 0..pictures {
            let load = app.graph.add(Op::LoadImage, -400.0 * (i + 1) as f32, y);
            set(&mut app, load, "image", json!(format!("ref{i}.png")));
            app.graph.connect(load, 0, c.enc, port(Op::Encode, ["image_1", "image_2"][i]).unwrap()).unwrap();
        }
        let lora = if fam == "qwen-image" { json!([["Qwen-Image-Lightning-4steps-V1.0.safetensors", 0.8]]) } else { json!([]) };
        for (n, key, v) in [(c.model, "dit", json!(dit)), (c.model, "loras", lora), (c.enc, "prompt", json!("a red fox with a sign that says 'snow'")), (c.smp, "seed", json!(5.0 + k as f64)),
            (c.smp, "control", json!("固定")), (c.smp, "steps", json!(2.0)), (c.smp, "cfg", json!(2.0)), (c.smp, "sampler", json!("official")), (c.smp, "layers", json!(3.0)), (c.lat, "width", json!(256.0)), (c.lat, "height", json!(192.0))]
        {
            set(&mut app, n, key, v);
        }
    }
    app.graph.loaded = true;
    file::save(&app);
    app.save();
    crate::app::flush_writes();
}

#[test]
fn version_5_counts_seeds_numbers_and_previews_become_todays() {
    let dir = temp_dir("graph-v5");
    let mut app = App::new(dir.clone(), Arc::new(|| {}));
    let inst = crate::instances::add(&mut app, "box".into(), crate::conn::ConnSettings::default());
    let path = file::tab_path(&dir, inst, 5);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let file = format!(
        r#"{{"version": 5, "nodes": [
            {{"id": 1, "op": "empty-latent", "x": 0, "y": 0, "params": {{"width": null, "height": 768, "seconds": null}}}},
            {{"id": 2, "op": "sample", "x": 300, "y": 0, "params": {{"count": 3, "control": "递增", "seed": 4, "steps": null, "denoise": null}}}},
            {{"id": 3, "op": "sample", "x": 300, "y": 300, "params": {{"control": "随机", "seed": 1}}}},
            {{"id": 4, "op": "text", "x": 0, "y": 600, "params": {{"text": "hi"}}}},
            {{"id": 5, "op": "load-image", "x": 0, "y": 800, "params": {{}}}},
            {{"id": 6, "op": "preview", "x": 600, "y": 600, "params": {{}}}},
            {{"id": 7, "op": "video-vidu", "x": 600, "y": 900, "params": {{"seconds": null, "preset": "默认"}}}},
            {{"id": 8, "op": "video-vidu", "x": 600, "y": 1200, "params": {{"seconds": 6}}}}
        ], "wires": [
            {{"from": 1, "out": 0, "to": 2, "port": {lat}}},
            {{"from": 4, "out": 0, "to": 6, "port": 3}},
            {{"from": 5, "out": 0, "to": 6, "port": 0}}
        ]}}"#,
        lat = smp::latent()
    );
    std::fs::write(&path, file).unwrap();
    let g = file::load_tab(&mut app, inst, 5);
    let n = |id: u64| g.node(id).unwrap();
    // Sampler's count is its Empty Latent's batch; numbers left Default take the node's own
    assert_eq!((n(1).num("batch_size"), n(1).num("width"), n(1).num("height"), n(1).num("length")), (Some(3.0), Some(1024.0), Some(768.0), Some(124.0)));
    assert!(!n(2).params.contains_key("count"));
    assert_eq!(n(2).num("denoise"), Some(1.0));
    assert_eq!(n(2).num("steps"), Some(0.0), "the sampler's own: the model's");
    // control after generate: randomize stays random, the rest a fixed seed
    assert_eq!((n(2).text(SEED_CONTROL), n(2).num("seed")), (SEED_FIXED.to_owned(), Some(4.0)));
    assert!(n(3).seed_random());
    // Preview's one input: the first that was wired
    assert_eq!(g.input_of(6, 0), Some((5, 0)));
    assert_eq!(g.wires.iter().filter(|w| w.to == 6).count(), 1);
    // Vidu S3's duration left empty was the whole speech
    assert_eq!((n(7).num("seconds"), n(7).text("preset")), (Some(0.0), "512".to_owned()));
    assert_eq!(n(8).num("seconds"), Some(6.0));
    let mut app2 = App::new(dir.clone(), Arc::new(|| {}));
    app2.load_instance(inst);
    app2.graph = g;
    app2.graph.tab = 5;
    save(&app2);
    wait_for(&path, |v| v["version"] == json!(file::VERSION) && v["nodes"].as_array().is_some_and(|a| a.iter().any(|n| n["params"]["control"] == json!("随机"))));
}

#[test]
fn preview_takes_whatever_there_is() {
    use local::Shown;
    let d = dirs("kinds");
    let run = |x: Data| local::run_node(def(Op::Preview), &Params::new(), &[Some(x)], local::Own::default(), &d).unwrap();
    // what only the backend has: what makes it, the last first, and what that was set to
    let node = |op: Op, v: Value| Arc::new(remote::RNode::Node(json!({"type": def(op).key, "inputs": v})));
    let nodes: std::collections::BTreeMap<_, _> = [
        ("a".to_owned(), node(Op::LoadModel, json!({"model": "some-model.gguf"}))),
        ("b".to_owned(), node(Op::EmptyLatent, json!({"width": 1024, "height": 768}))),
        ("c".to_owned(), node(Op::Sample, json!({"model": ["a", 0], "latent": ["b", 0], "steps": 8}))),
    ]
    .into();
    let r = |out: &str| Arc::new(remote::Remote { nodes: nodes.clone(), out: (out.to_owned(), 0), hash: 1 });
    for (x, first, has) in [
        (Data::Held("latent", r("c")), "Latent", &["1024", "768", "some-model.gguf", "8"][..]),
        (Data::Held("model", r("a")), "模型", &["some-model.gguf"]),
        (Data::Held("text_encoder", r("a")), "文本编码器", &[]),
        (Data::Held("vae", r("a")), "VAE", &[]),
        (Data::Held("conditioning", r("gone")), "条件", &[]),
    ] {
        let o = run(x.clone());
        assert!(o.texts.len() == 1 && o.shown.is_empty() && o.texts[0].starts_with(first) && has.iter().all(|w| o.texts[0].contains(w)), "{:?}", o.texts);
        let op = shapes::of(Op::TextBox, "{x}");
        let t = local::run_node(def(op), &params(&[("text", json!("{x}"))]), &[Some(x)], local::Own::default(), &d).unwrap();
        assert!(matches!(&t.outs[0], Some(Data::Text(v)) if *v == o.texts), "a Text writes anything out");
    }
    assert_eq!(run(Data::Bool(vec![true])).texts.len(), 1);
    // files of several kinds at once, each as what it is; a ZIP of pictures as they, one of all sorts as itself
    std::fs::create_dir_all(&d.inputs).unwrap();
    let file = |name: &str, b: &[u8]| {
        let p = d.inputs.join(name);
        std::fs::write(&p, b).unwrap();
        (p, 1)
    };
    let png = imgops::png_rgba(3, 2, &[1, 2, 3, 255].repeat(6));
    let pics = file("pics.zip", &crate::mesh::zip::write(&[("a/1.png", &png), ("__MACOSX/a/._1.png", b"x"), ("a/2.png", &png)]));
    let all = file("all.zip", &crate::mesh::zip::write(&[("1.png", &png), ("b.txt", b"words")]));
    let o = run(Data::Files(Ty::File, vec![file("a.csv", b"1,2"), file("b.wav", b"RIFF"), file("c.glb", b"glTF"), file("d.unknown", b"?"), file("e.mp4", b"")]));
    let kinds: Vec<Option<Ty>> = o.shown.iter().map(|s| if let Shown::File(t, _) = s { Some(*t) } else { None }).collect();
    assert_eq!(kinds, [Some(Ty::File), Some(Ty::Audio), Some(Ty::Mesh), Some(Ty::File), None]);
    let o = run(Data::Files(Ty::File, vec![pics, all]));
    assert!(matches!(&o.shown[..], [Shown::Picture(_, (3, 2), ..), Shown::Picture(..), Shown::File(Ty::File, p)] if p.ends_with("all.zip")), "{}", o.shown.len());
    // a gateway: where it answers
    let mut app = demo_app();
    let gate = app.graph.add(Op::Gateway, 0.0, 0.0);
    set(&mut app, gate, "port", json!(8123));
    let (a, save) = (app.graph.add(Op::Preview, 600.0, 0.0), app.graph.add(Op::SaveAny, 600.0, 600.0));
    app.graph.connect(gate, 0, a, 0).unwrap();
    assert!(app.graph.connect(gate, 0, save, 0).is_err());
    enqueue(&mut app, Some(a), None, 1);
    settle(&mut app);
    assert!(app.graph.done.first().is_some_and(|d| d.ok), "{:?}", app.graph.note);
    assert!(app.graph.node(a).unwrap().texts[0].contains("http://127.0.0.1:8123/v1"), "{:?}", app.graph.node(a).unwrap().texts);
}

#[test]
fn preview_shows_what_it_is_given_and_save_numbers_its_files() {
    let d = dirs("preview");
    let run = |op: Op, p: Params, ins: Vec<Option<Data>>| local::run_node(def(op), &p, &ins, local::Own::default(), &d);
    let red = Px::rgba(RgbaImage::from_pixel(4, 4, image::Rgba([200, 10, 10, 255])));
    // a text is shown as text, nothing written
    let t = run(Op::Preview, Params::new(), vec![Some(Data::Text(vec!["hi".into()]))]).unwrap();
    assert_eq!((t.texts, t.shown.len()), (vec!["hi".to_owned()], 0));
    // a picture or a mask: a picture, in the temp folder
    let p = run(Op::Preview, Params::new(), vec![Some(Data::Mask(vec![Px::gray(GrayImage::from_pixel(4, 4, image::Luma([255])))]))]).unwrap();
    let Some(local::Shown::Picture(_, _, _, Some(file))) = p.shown.first() else { panic!("a picture") };
    assert!(file.starts_with(&d.temp) && file.exists());
    // audio is played like a video
    let a = run(Op::Preview, Params::new(), vec![Some(Data::Audio(vec![(PathBuf::from("/x/a.wav"), 1)]))]).unwrap();
    assert!(matches!(a.shown.first(), Some(local::Shown::Video(f)) if f.ends_with("a.wav")));
    assert!(run(Op::Preview, Params::new(), vec![None]).is_err());
    // Save: <prefix>_00001_.png, then _00002_, a folder in the prefix a folder of the outputs
    let save = |prefix: &str| {
        let s = run(Op::SaveAny, params(&[("prefix", json!(prefix))]), vec![Some(Data::Image(vec![red.clone()]))]).unwrap();
        match s.shown.first() {
            Some(local::Shown::Picture(_, _, _, Some(f))) => f.clone(),
            _ => panic!("a saved picture"),
        }
    };
    assert_eq!(save("猫"), d.outputs.join("猫_00001_.png"));
    assert_eq!(save("猫"), d.outputs.join("猫_00002_.png"));
    assert_eq!(save("人像/猫"), d.outputs.join("人像").join("猫_00001_.png"));
    assert!(!d.outputs.join("猫_00001_.png.json").exists(), "no files beside it");
}

#[test]
fn a_samplers_values_stay_whatever_model_it_runs() {
    let mut app = demo_app();
    let (c, _) = chain_out(&mut app.graph, 0.0, 0.0, "moss");
    refresh_families(&mut app);
    let d = |app: &App, k: &str| app.graph.node(c.smp).unwrap().params[k].clone();
    let own = |app: &App| ["steps", "cfg", "sampler", "scheduler"].map(|k| d(app, k));
    let start = [json!(0.0), json!(0.0), json!("euler"), json!("official")];
    assert_eq!(own(&app), start, "the widgets' own (0: the model's), not MOSS-Image's");
    // another family's model: nothing moves, the user's values neither
    set_param(&mut app, c.model, "dit", json!("krea2_turbo_bf16.safetensors"));
    refresh_families(&mut app);
    assert_eq!(own(&app), start);
    set(&mut app, c.smp, "scheduler", json!("karras"));
    set_param(&mut app, c.model, "dit", json!("moss_image_sft_int8_convrot.safetensors"));
    refresh_families(&mut app);
    assert_eq!(d(&app, "scheduler"), json!("karras"));
    assert!(!refresh_families(&mut app), "nothing left to change");
    // every family lists the same schedulers; the official one reads 官方
    let n = app.graph.node(c.smp).unwrap();
    let w = def(Op::Sample).widget("scheduler").unwrap();
    assert_eq!(choices(&app, "scheduler", n), ["official", "simple", "normal", "sgm_uniform", "beta", "karras", "exponential", "linear_quadratic"]);
    set(&mut app, c.smp, "scheduler", json!("official"));
    assert_eq!(combo_text(&app, app.graph.node(c.smp).unwrap(), w), "官方");
}

#[test]
fn hand_written_sigmas_take_the_place_of_steps_and_schedule() {
    let mut app = demo_app();
    let (c, _) = chain_out(&mut app.graph, 0.0, 0.0, "moss");
    set(&mut app, c.smp, "steps", json!(30.0));
    refresh_families(&mut app);
    // "0.xx, 0.xx, 0.xx": as many steps as values (a final 0 ends them), steps and scheduler not read
    let shown = |app: &App| ["steps", "scheduler"].map(|k| app.graph.node(c.smp).unwrap().shows_widget(k));
    assert_eq!(shown(&app), [true, true]);
    // (they stay where they are while it is typed, and go when it stands)
    app.graph.typing = Some((c.smp, "sigmas", 0));
    set(&mut app, c.smp, "sigmas", json!("1.0, 0.75, 0.5, 0.25"));
    refresh_families(&mut app);
    assert_eq!(shown(&app), [true, true]);
    app.graph.typing = None;
    refresh_families(&mut app);
    assert_eq!(shown(&app), [false, false]);
    set(&mut app, c.smp, "sigmas", json!(""));
    refresh_families(&mut app);
    assert_eq!(shown(&app), [true, true]);
}

#[test]
fn version_8_schedulers_named_by_family_are_the_official_one() {
    let dir = temp_dir("graph-v8");
    let mut app = App::new(dir.clone(), Arc::new(|| {}));
    let inst = crate::instances::add(&mut app, "box".into(), crate::conn::ConnSettings::default());
    let path = file::tab_path(&dir, inst, 8);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let nodes: Vec<Value> = ["moss", "krea", "ideogram", "flowmatch", "默认", "karras"].iter().enumerate().map(|(i, s)| json!({"id": i + 1, "op": "sample", "x": 0, "y": i * 300, "params": {"scheduler": s, "steps": 9, "_dfam": "moss"}})).collect();
    std::fs::write(&path, json!({"version": 8, "nodes": nodes, "wires": []}).to_string()).unwrap();
    let g = file::load_tab(&mut app, inst, 8);
    let got: Vec<String> = (1..=6).map(|id| g.node(id).unwrap().text("scheduler")).collect();
    assert_eq!(got, ["official", "official", "official", "official", "official", "karras"]);
    assert!(g.nodes.iter().all(|n| n.num("steps") == Some(9.0) && !n.params.contains_key("_dfam")));
}

/// What a local node made: each output's list.
fn local_outs(op: Op, p: &[(&str, Value)], ins: Vec<Option<Data>>) -> Result<Vec<Option<Data>>, String> {
    let mut all = params(p);
    for w in &def(op).widgets {
        if !matches!(w, W::Button { .. }) {
            all.entry(w.key().to_owned()).or_insert(w.default_value());
        }
    }
    // (the number widgets' inputs, unwired, after the node's own)
    let mut ins = ins;
    ins.resize(def(op).inputs.len(), None);
    local::run_node(def(op), &all, &ins, local::Own::default(), &dirs("local")).map(|o| o.outs)
}

fn numbers(d: &Option<Data>) -> Vec<f64> {
    match d {
        Some(Data::Number(v)) => v.clone(),
        other => panic!("no numbers: {other:?}"),
    }
}

fn sizes(d: &Option<Data>) -> Vec<(u32, u32)> {
    match d {
        Some(Data::Image(v) | Data::Mask(v)) => v.iter().map(|p| (p.w, p.h)).collect(),
        other => panic!("no pictures: {other:?}"),
    }
}

#[test]
fn numbers_wire_into_widgets_here_and_on_the_backend() {
    let mut app = demo_app();
    let g = &mut app.graph;
    let load = g.add(Op::LoadImage, 0.0, 0.0);
    let size = g.add(Op::ImageSize, 300.0, 0.0);
    let half = g.add(Op::Formula, 300.0, 300.0);
    shapes::write(g, half, "round(a / 2 / 16) * 16");
    let small = g.add(Op::LoadImage, 0.0, 600.0);
    let scale = g.add(Op::Resize, 600.0, 300.0);
    let shown = g.add(Op::Preview, 900.0, 300.0);
    let (c, _) = chain_out(g, 600.0, 900.0, "moss");
    g.connect(load, 0, size, 0).unwrap();
    // the picture's width into Scale's and Empty Latent's; its height halved, to 16s, into Scale's; as is into Empty Latent's
    g.connect(size, 0, scale, widget_input(Op::Resize, "width").unwrap()).unwrap();
    g.connect(size, 1, half, 0).unwrap();
    g.connect(half, 0, scale, widget_input(Op::Resize, "height").unwrap()).unwrap();
    g.connect(small, 0, scale, 0).unwrap();
    g.connect(scale, 0, shown, 0).unwrap();
    g.connect(size, 0, c.lat, widget_input(Op::EmptyLatent, "width").unwrap()).unwrap();
    g.connect(size, 1, c.lat, widget_input(Op::EmptyLatent, "height").unwrap()).unwrap();
    assert!(g.connect(load, 0, c.lat, widget_input(Op::EmptyLatent, "width").unwrap()).is_err(), "a picture is no number");
    set(&mut app, c.enc, "prompt", json!("a lake"));
    picture(&mut app, load, 640, 480, 0.1);
    picture(&mut app, small, 20, 10, 0.5);
    refresh_families(&mut app);
    assert!(app.graph.node(scale).unwrap().widget_wired("width") && !app.graph.node(scale).unwrap().widget_wired("method"));
    enqueue(&mut app, None, None, 1);
    settle(&mut app);
    assert!(app.graph.done.first().is_some_and(|d| d.ok), "{:?}", app.graph.note);
    assert_eq!(numbers(&app.graph.node(size).unwrap().outs[0]), [640.0]);
    assert_eq!(numbers(&app.graph.node(half).unwrap().outs[0]), [240.0]);
    assert_eq!(out_list(&app, scale, 0).iter().map(|p| (p.w, p.h)).collect::<Vec<_>>(), [(640, 240)]);
    // the backend's Empty Latent gets the numbers as its widgets' values, whole
    let (_, req) = sent(&app, c.dec);
    let lat: Vec<&Value> = req["nodes"].as_object().unwrap().values().filter(|n| n["type"] == "empty-latent").collect();
    assert_eq!((lat[0]["inputs"]["width"].clone(), lat[0]["inputs"]["height"].clone()), (json!(640), json!(480)), "as typed numbers go");
    // the picture changes: its size, and so what follows, is made again
    app.graph.node_mut(load).unwrap().images.clear();
    picture(&mut app, load, 512, 768, 0.2);
    enqueue(&mut app, None, None, 1);
    settle(&mut app);
    assert_eq!(out_list(&app, scale, 0).iter().map(|p| (p.w, p.h)).collect::<Vec<_>>(), [(512, 384)]);
    let (_, req) = sent(&app, c.dec);
    let lat: Vec<&Value> = req["nodes"].as_object().unwrap().values().filter(|n| n["type"] == "empty-latent").collect();
    assert_eq!(lat[0]["inputs"]["width"], json!(512));
    // a backend node takes one number: not two different ones, nor one its widget would not
    let p = app.graph.node(c.lat).unwrap().params.clone();
    let mut ins: Vec<Option<Data>> = vec![None; def(Op::EmptyLatent).inputs.len()];
    let at = widget_input(Op::EmptyLatent, "width").unwrap();
    ins[at] = Some(Data::Number(vec![640.0, 512.0]));
    assert!(remote::build(Op::EmptyLatent, "empty-latent", &p, &[], &ins, &HashSet::new()).unwrap_err().contains("只能用一个"));
    ins[at] = Some(Data::Number(vec![5000.0]));
    assert!(remote::build(Op::EmptyLatent, "empty-latent", &p, &[], &ins, &HashSet::new()).unwrap_err().contains("64–4096"));
    ins[at] = Some(Data::Number(vec![700.4, 700.4]));
    let (id, nodes) = remote::build(Op::EmptyLatent, "empty-latent", &p, &[], &ins, &HashSet::new()).unwrap();
    let remote::RNode::Node(n) = &*nodes[&id] else { panic!() };
    assert_eq!(n["inputs"]["width"], json!(700), "an integer widget's: rounded");
    // the same number wired or typed: the same node, so the backend keeps one result for both
    let mut typed = p.clone();
    typed.insert("width".into(), json!(700.0));
    let (typed_id, _) = remote::build(Op::EmptyLatent, "empty-latent", &typed, &[], &vec![None; def(Op::EmptyLatent).inputs.len()], &HashSet::new()).unwrap();
    assert_eq!(typed_id, id);
}

#[test]
fn numbers_go_item_by_item_and_into_text() {
    let a = Px::rgba(RgbaImage::new(8, 4));
    let b = Px::rgba(RgbaImage::new(2, 6));
    // one width per picture: each picture its own
    let mut ins = vec![Some(Data::Image(vec![a.clone(), b.clone()]))];
    ins.resize(def(Op::Resize).inputs.len(), None);
    ins[widget_input(Op::Resize, "width").unwrap()] = Some(Data::Number(vec![4.0, 6.0]));
    ins[widget_input(Op::Resize, "height").unwrap()] = Some(Data::Number(vec![2.0]));
    let o = local_outs(Op::Resize, &[], ins).unwrap();
    assert_eq!(sizes(&o[0]), [(4, 2), (6, 2)]);
    assert_eq!(sizes(&o[1]), [(4, 2), (6, 2)], "the masks follow");
    // more numbers than pictures: the pictures cycle; a number its widget would not take stops the node
    let mut ins = vec![Some(Data::Image(vec![a.clone()]))];
    ins.resize(def(Op::ImageCrop).inputs.len(), None);
    ins[widget_input(Op::ImageCrop, "width").unwrap()] = Some(Data::Number(vec![1.0, 2.0, 3.0]));
    assert_eq!(sizes(&local_outs(Op::ImageCrop, &[], ins.clone()).unwrap()[0]), [(1, 4), (2, 4), (3, 4)]);
    ins[widget_input(Op::ImageCrop, "width").unwrap()] = Some(Data::Number(vec![-1.0]));
    assert!(local_outs(Op::ImageCrop, &[], ins).unwrap_err().contains("宽度"));
    // a number into a text: written out
    let mut app = demo_app();
    let n = app.graph.add(Op::Formula, 0.0, 0.0);
    let t = app.graph.add(Op::TextBox, 300.0, 0.0);
    let out = app.graph.add(Op::Preview, 600.0, 0.0);
    let num_out = app.graph.add(Op::Preview, 600.0, 300.0);
    set(&mut app, n, "expression", json!("round(1023 / 64) * 64"));
    set(&mut app, t, "text", json!("宽 {宽度} px"));
    app.graph.connect(n, 0, t, 0).unwrap();
    app.graph.connect(t, 0, out, 0).unwrap();
    app.graph.connect(n, 0, num_out, 0).unwrap();
    enqueue(&mut app, None, None, 1);
    settle(&mut app);
    assert!(app.graph.done.first().is_some_and(|d| d.ok), "{:?}", app.graph.note);
    assert_eq!(app.graph.node(out).unwrap().texts, ["宽 1024 px"]);
    assert_eq!(app.graph.node(num_out).unwrap().texts, ["1024"], "预览 shows a number as it is");
}

#[test]
fn common_image_and_number_nodes() {
    let red = Px::rgba(RgbaImage::from_pixel(8, 4, image::Rgba([200, 10, 10, 255])));
    let blue = Px::rgba(RgbaImage::from_pixel(4, 4, image::Rgba([10, 10, 200, 255])));
    let img = |v: &[&Px]| Some(Data::Image(v.iter().map(|p| (*p).clone()).collect()));
    // Get Image Size: each picture's width and height, how many
    let o = local_outs(Op::ImageSize, &[], vec![img(&[&red, &blue])]).unwrap();
    assert_eq!((numbers(&o[0]), numbers(&o[1]), numbers(&o[2])), (vec![8.0, 4.0], vec![4.0, 4.0], vec![2.0]));
    // Rotate / Flip: clockwise, then flipped; the mask with it
    let mut two = RgbaImage::new(2, 1);
    two.put_pixel(0, 0, image::Rgba([255, 0, 0, 255]));
    two.put_pixel(1, 0, image::Rgba([0, 0, 255, 255]));
    let two = Px::rgba(two);
    let m = Px::gray(GrayImage::from_raw(2, 1, vec![255, 0]).unwrap());
    let o = local_outs(Op::RotateFlip, &[("rotate", json!("顺时针 90°"))], vec![img(&[&two]), Some(Data::Mask(vec![m]))]).unwrap();
    let (Some(Data::Image(i)), Some(Data::Mask(mm))) = (&o[0], &o[1]) else { panic!() };
    assert_eq!((i[0].w, i[0].h, i[0].px[0], i[0].px[6]), (1, 2, 255, 255), "red on top, blue below");
    assert_eq!(mm[0].px.as_slice(), [255, 0]);
    let o = local_outs(Op::RotateFlip, &[("flip", json!("水平"))], vec![img(&[&two])]).unwrap();
    let Some(Data::Image(i)) = &o[0] else { panic!() };
    assert_eq!((i[0].px[2], i[0].px[4]), (255, 255), "blue first, then red");
    assert_eq!(sizes(&o[1]), [(2, 1)], "no mask in: an empty one");
    // Solid Image
    let o = local_outs(Op::SolidImage, &[("width", json!(3.0)), ("height", json!(2.0)), ("color", json!("#ff8000"))], vec![]).unwrap();
    let Some(Data::Image(i)) = &o[0] else { panic!() };
    assert_eq!((i[0].w, i[0].h, &i[0].px[..4]), (3, 2, &[255, 128, 0, 255][..]));
    let o = local_outs(Op::SolidImage, &[("width", json!(1.0)), ("height", json!(1.0)), ("color", json!("f80"))], vec![]).unwrap();
    let Some(Data::Image(i)) = &o[0] else { panic!() };
    assert_eq!(&i[0].px[..3], &[255, 136, 0], "#RGB, no #");
    assert!(local_outs(Op::SolidImage, &[("color", json!("red"))], vec![]).unwrap_err().contains("#RRGGBB"));
    // Stitch Images: beside, below; matched or as it is; spacing white
    let stitch = |p: &[(&str, Value)]| local_outs(Op::StitchImages, p, vec![img(&[&red]), img(&[&blue])]).unwrap();
    assert_eq!(sizes(&stitch(&[])[0]), [(12, 4)]);
    let o = stitch(&[("spacing", json!(2.0))]);
    let Some(Data::Image(i)) = &o[0] else { panic!() };
    assert_eq!((i[0].w, &i[0].px[8 * 4..8 * 4 + 4]), (14, &[255, 255, 255, 255][..]));
    assert_eq!(sizes(&stitch(&[("layout", json!("纵向"))])[0]), [(8, 12)], "blue scaled to 8 wide");
    assert_eq!(sizes(&stitch(&[("layout", json!("纵向")), ("match", json!(false))])[0]), [(8, 8)]);
    // Create List / List Slice / Repeat List / Shuffle List
    let o = local_outs(Op::ListMake, &[], vec![img(&[&red]), img(&[&blue, &red])]).unwrap();
    assert_eq!(sizes(&o[0]), [(8, 4), (4, 4), (8, 4)]);
    let three = img(&[&red, &blue, &two]);
    let slice = |start: f64, count: f64| local_outs(Op::ListSlice, &[("start", json!(start)), ("count", json!(count))], vec![three.clone()]);
    assert_eq!(sizes(&slice(-1.0, 1.0).unwrap()[0]), [(2, 1)]);
    assert_eq!(sizes(&slice(1.0, 5.0).unwrap()[0]), [(4, 4), (2, 1)]);
    assert_eq!(sizes(&slice(-2.0, 0.0).unwrap()[0]), [(4, 4), (2, 1)], "0: to the end");
    assert!(slice(3.0, 1.0).unwrap_err().contains("只有 3 项") && slice(-4.0, 1.0).is_err());
    let o = local_outs(Op::ListRepeat, &[("amount", json!(2.0))], vec![Some(Data::Text(vec!["a".into(), "b".into()]))]).unwrap();
    assert_eq!(o[0].as_ref().unwrap().words(), ["a", "b", "a", "b"]);
    let ten = Some(Data::Number((0..10).map(f64::from).collect()));
    let shuffled = |with: Option<Data>| local_outs(Op::ListShuffle, &[("seed", json!(3.0))], vec![ten.clone(), with]).unwrap();
    let o = shuffled(Some(Data::Text((0..5).map(|k| format!("t{k}")).collect())));
    let order = numbers(&o[0]);
    assert!(order != numbers(&ten) && order.iter().map(|x| *x as usize).collect::<BTreeSet<_>>() == (0..10).collect());
    assert_eq!(o[1].as_ref().unwrap().words(), order.iter().map(|x| format!("t{}", *x as usize % 5)).collect::<Vec<_>>(), "each with what was beside it");
    assert!(shuffled(None)[1].is_none());
    // Crop around a mask: where it was cut, and a mask cut by itself
    let mut spot = GrayImage::new(10, 10);
    for (x, y) in [(3, 4), (4, 6)] {
        spot.put_pixel(x, y, image::Luma([40]));
    }
    let bounds = |pad: f64, m: &GrayImage| {
        let o = local_outs(Op::ImageCrop, &[("mode", json!("遮罩范围")), ("padding", json!(pad))], vec![Some(Data::Mask(vec![Px::gray(m.clone())]))]).unwrap();
        let (w, h) = sizes(&o[0])[0];
        [numbers(&o[2])[0], numbers(&o[3])[0], f64::from(w), f64::from(h)]
    };
    assert_eq!(bounds(0.0, &spot), [3.0, 4.0, 2.0, 3.0]);
    assert_eq!(bounds(2.0, &spot), [1.0, 2.0, 6.0, 7.0]);
    assert_eq!(bounds(0.0, &GrayImage::new(10, 6)), [0.0, 0.0, 10.0, 6.0], "nothing masked: all of it");
    // Math Expression, Number
    let math = |text: &str, ins: &[&[f64]]| local_outs(shapes::of(Op::Formula, text), &[("expression", json!(text))], ins.iter().map(|v| Some(Data::Number(v.to_vec()))).collect()).map(|o| (numbers(&o[0]), o[1].clone()));
    assert_eq!(math("a / b", &[&[7.0, 9.0], &[2.0]]).unwrap().0, [3.5, 4.5]);
    let (x, truth) = math("宽度 > 高度", &[&[7.0, 1.0], &[2.0]]).unwrap();
    assert!(x == [1.0, 0.0] && matches!(truth, Some(Data::Bool(v)) if v == [true, false]));
    assert!(math("a / b", &[&[1.0], &[0.0]]).unwrap_err().contains("0"));
    assert_eq!(math("a + b", &[&[1.0]]).unwrap_err(), "输入「b」没接");
    assert_eq!(numbers(&local_outs(Op::Number, &[("value", json!(0.25))], vec![]).unwrap()[0]), [0.25]);
    assert_eq!((number_text(1024.0), number_text(0.1 + 0.2), number_text(-0.0)), ("1024".into(), "0.3".into(), "0".into()));
}

/// A language model service: what its tab offers, open or from its file: on, with a language model's loader wired to it, on a gateway or on none; a run leaves it alone.
#[test]
fn services_of_a_tab_and_of_its_file() {
    let mut app = demo_app();
    app.demo = false;
    app.graph.loaded = true;
    let g = &mut app.graph;
    g.nodes.clear();
    g.wires.clear();
    let (gw, model, line) = (g.add(Op::Gateway, 0.0, 0.0), g.add(Op::LoadLlm, 0.0, 400.0), g.add(Op::LoadLlm, 0.0, 800.0));
    let s = [0.0, 400.0, 800.0, 1200.0, 1600.0].map(|y| g.add(Op::LlmServe, 400.0, y));
    let (text, made, switch) = (g.add(Op::TextBox, -400.0, 0.0), g.add(Op::TextBox, -400.0, 400.0), g.add(Op::Switch, 0.0, 1200.0));
    let llm = port(Op::LlmServe, "llm").unwrap();
    for (from, to, at) in [(gw, s[0], 0), (model, s[0], llm), (gw, s[1], 0), (model, s[1], llm), (line, s[2], llm), (text, line, port(Op::LoadLlm, "args").unwrap()), (model, switch, 1), (switch, s[4], llm)] {
        g.connect(from, 0, to, at).unwrap();
    }
    for (id, key, v) in [
        (gw, "port", json!(8123.0)), (model, "model", json!("Qwen4-35B-A3B")), (model, "args", json!("--experts fp8 --slots 8")), (model, "loras", json!([["a.gguf", 0.5, {"merged": true}]])), (s[1], "enabled", json!(false)),
        (s[0], "protocol", json!("OpenAI Responses")), (line, "args", json!("--slots 1")), (text, "text", json!("--ctx 9000")), (made, "text", json!("--ctx 1")),
    ] {
        g.node_mut(id).unwrap().params.insert(key.into(), v);
    }
    assert!(g.order(None).is_empty(), "not a step of a run");
    let words = |v: Vec<ServiceNode>| v.into_iter().map(|s| (s.node, s.model, s.gateway, s.llm["args"].clone(), loras_sent(&s.llm), s.params["protocol"].clone())).collect::<Vec<_>>();
    let live = words(services_of(g));
    let want = [
        (s[0], "Qwen4-35B-A3B".to_owned(), Some((gw, 8123)), json!("--experts fp8 --slots 8"), vec![json!({"file": "a.gguf", "strength": 0.5, "merged": true})], json!("OpenAI Responses")),
        (s[2], String::new(), None, json!("--ctx 9000"), vec![], json!("全部")),
    ];
    assert_eq!(live, want, "one is off, one has no model, one goes past a Switch");
    assert_eq!(unserved(g), [s[4]]);
    // (a text that a run writes: nothing a service can be told)
    g.connect(made, 0, text, 0).unwrap();
    assert_eq!((services_of(g).len(), unserved(g)), (1, vec![s[2], s[4]]));
    g.disconnect(text, 0);
    save(&app);
    crate::app::flush_writes();
    let path = tab_path(&app.data_dir, app.graph.instance, app.graph.tab);
    assert_eq!(words(services_in(&path, app.graph.tab)), live);
    let (inst, tab) = (app.graph.instance, app.graph.tab);
    let back = load_tab(&mut app, inst, tab);
    assert_eq!(words(services_of(&back)), live);
}

/// An MCP tool of a tab that is not open: its file gives what the tab would (its parameters as the inputs they go
/// into take them, its name); a file with no tool node gives nothing.
#[test]
fn tools_of_a_tabs_file() {
    let mut app = demo_app();
    app.demo = false;
    app.graph.loaded = true;
    let wi = |op: Op, key: &str| widget_input(op, key).unwrap();
    let path = tab_path(&app.data_dir, app.graph.instance, app.graph.tab);
    let g = &mut app.graph;
    g.nodes.clear();
    g.wires.clear();
    let (gw, tool, lat, text) = (g.add(Op::Gateway, 0.0, 0.0), g.add(Op::McpTool, 400.0, 0.0), g.add(Op::EmptyLatent, 800.0, 0.0), g.add(Op::TextBox, 800.0, 400.0));
    g.connect(gw, 0, tool, 0).unwrap();
    g.connect(tool, 0, lat, wi(Op::EmptyLatent, "width")).unwrap();
    g.connect(tool, 1, text, wi(Op::TextBox, "text")).unwrap();
    g.connect(text, 0, tool, 1).unwrap();
    // (typed before the field took letters, digits, `_` and `-` only: the rest is left out, the case kept)
    g.node_mut(tool).unwrap().params.insert("name".into(), json!("Poster 海报!"));
    g.node_mut(lat).unwrap().params.insert("width".into(), json!(768.0));
    let said = |g: &Graph| {
        let n = g.node(tool).unwrap();
        (tool::tool_name(g, n), tool::typed_id(n), tool::params(g, tool).into_iter().map(|p| (p.out, p.is.name, p.is.schema)).collect::<Vec<_>>())
    };
    let live = said(&app.graph);
    assert_eq!((live.0.as_str(), live.1.as_str(), live.2.len()), ("Poster", "Poster 海报!", 2), "{live:?}");
    assert_eq!(live.2[0].2["default"], json!(768.0));
    save(&app);
    crate::app::flush_writes();
    let read = tools_graph_in(&path, app.graph.instance, app.graph.tab).expect("its tool");
    assert_eq!(said(&read), live);
    // (no tool node: nothing to read)
    app.graph.nodes.retain(|n| n.op != Op::McpTool);
    save(&app);
    crate::app::flush_writes();
    assert!(tools_graph_in(&path, app.graph.instance, app.graph.tab).is_none());
}

/// The data folder of a live run of the Agent's side: two instances on KORAT_LIVE_HOST (home KORAT_LIVE_HOME), each with
/// a service. KORAT_LIVE_SERVICES: `instance=model[:port],instance=model`. KORAT_LIVE_PROMPT: what the first one's tab
/// asks its model when it runs.
#[test]
#[ignore]
fn make_live_services() {
    let env = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("{k}"));
    let dir = std::path::PathBuf::from(env("KORAT_LIVE_DIR"));
    std::fs::create_dir_all(&dir).unwrap();
    let mut app = App::new(dir.clone(), Arc::new(|| {}));
    for one in env("KORAT_LIVE_SERVICES").split(',') {
        let (name, model) = one.split_once('=').unwrap();
        let (model, own) = model.split_once(':').unwrap_or((model, ""));
        let conn = crate::conn::ConnSettings { host: env("KORAT_LIVE_HOST"), name: name.into(), home: env("KORAT_LIVE_HOME"), ..Default::default() };
        let inst = crate::instances::add(&mut app, name.into(), conn);
        app.load_instance(inst);
        app.graph.nodes.clear();
        app.graph.wires.clear();
        let (llm, gw, s) = (app.graph.add(Op::LoadLlm, 0.0, 0.0), app.graph.add(Op::Gateway, 0.0, 300.0), app.graph.add(Op::LlmServe, 400.0, 0.0));
        app.graph.connect(llm, 0, s, port(Op::LlmServe, "llm").unwrap()).unwrap();
        app.graph.connect(gw, 0, s, 0).unwrap();
        set(&mut app, llm, "model", json!(model));
        set(&mut app, llm, "args", json!("--ctx 32768"));
        set(&mut app, gw, "port", json!(if own.is_empty() { 8000.0 } else { own.parse::<f64>().unwrap() }));
        // (something to run: the first instance answers a prompt)
        if let Ok(prompt) = std::env::var("KORAT_LIVE_PROMPT")
            && app.saved.instances.len() == 1
        {
            let (tg, show) = (app.graph.add(Op::TextGen, 400.0, 600.0), app.graph.add(Op::Preview, 800.0, 600.0));
            app.graph.connect(llm, 0, tg, port(Op::TextGen, "llm").unwrap()).unwrap();
            app.graph.connect(tg, 1, show, 0).unwrap();
            set(&mut app, tg, "prompt", json!(prompt));
        }
        app.graph.loaded = true;
        file::save(&app);
        crate::app::flush_writes();
    }
    app.save();
    crate::app::flush_writes();
}

/// The same with tools for Blender's add-on (`integrations/blender/tests`): one sizes a 3D model and gives it back, one sends it
/// by itself, one makes a picture of it, one gives a picture back as it is, one turns an HDR panorama, one cuts a picture where there is none and so fails. `korat --headless --live --instance tool --wait 300 --data DIR`.
#[test]
#[ignore]
fn make_blender_tools() {
    let env = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("{k}"));
    let dir = std::path::PathBuf::from(env("KORAT_LIVE_DIR"));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("sky.exr"), crate::light::tests::sunny(256, 128).exr(false).unwrap()).unwrap();
    let mut app = App::new(dir.clone(), Arc::new(|| {}));
    // Local tools use the client’s built-in nodes.
    let conn = crate::conn::ConnSettings { name: "tool".into(), ..crate::conn::ConnSettings::no_engine() };
    let inst = crate::instances::add(&mut app, "tool".into(), conn);
    app.load_instance(inst);
    app.graph.nodes.clear();
    app.graph.wires.clear();
    let gw = app.graph.add(Op::Gateway, 0.0, 0.0);
    set(&mut app, gw, "port", json!(env("KORAT_LIVE_PORT").parse::<f64>().unwrap()));
    let tool = |app: &mut App, y: f32, id: &str, about: &str, op: Op, given: &[&str], end: Option<Op>| {
        let (t, n) = (app.graph.add(Op::McpTool, 400.0, y), app.graph.add(op, 800.0, y));
        app.graph.connect(gw, 0, t, 0).unwrap();
        for (k, key) in given.iter().enumerate() {
            app.graph.connect(t, k, n, port(op, key).unwrap()).unwrap();
        }
        // (a 3D model goes on by its four wires, into what gives a file or a text)
        let last = end.map_or(n, |end| {
            let e = app.graph.add(end, 1200.0, y);
            (0..4).for_each(|k| app.graph.connect(n, k, e, k).unwrap());
            e
        });
        app.graph.connect(last, 0, t, 1).unwrap();
        set(app, t, "name", json!(id));
        set(app, t, "about", json!(about));
        n
    };
    tool(&mut app, 0.0, "place", "Mirrors and sizes a model", Op::MeshTransform, &["mesh", "mirror", "scale"], Some(Op::Save3d));
    tool(&mut app, 600.0, "turn_sky", "转动一张全景图", Op::PanoTurn, &["image", "yaw", "inverse"], None);
    let cut = tool(&mut app, 1200.0, "cut", "", Op::ImageCrop, &["image", "seed"], None);
    set(&mut app, cut, "mode", json!("遮罩范围"));
    tool(&mut app, 1800.0, "look_at", "", Op::Render3d, &["model", "width", "shade", "yaw"], None);
    tool(&mut app, 2400.0, "send", "", Op::MeshTransform, &["mesh"], Some(Op::ToBlender));
    let same = tool(&mut app, 3000.0, "same", "", Op::Resize, &["image", "factor"], None);
    set(&mut app, same, "mode", json!("倍数"));
    set(&mut app, same, "factor", json!(1.0));
    app.graph.loaded = true;
    file::save(&app);
    crate::app::flush_writes();
    app.save();
    crate::app::flush_writes();
}

/// A data folder (`KORAT_LIVE_DIR`) with an instance whose tab has a tool that needs no backend: a picture in, scaled
/// to 64 × 48, back out; on a gateway at `KORAT_LIVE_PORT`. For checking an MCP client against
/// it: `korat --headless --live --instance tool --wait 300 --data DIR` (the instance's machine is one that is nowhere).
#[test]
#[ignore]
fn make_local_tool() {
    let env = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("{k}"));
    let dir = std::path::PathBuf::from(env("KORAT_LIVE_DIR"));
    std::fs::create_dir_all(&dir).unwrap();
    let mut app = App::new(dir.clone(), Arc::new(|| {}));
    let conn = crate::conn::ConnSettings { host: "korat-check.invalid".into(), name: "tool".into(), ..Default::default() };
    let inst = crate::instances::add(&mut app, "tool".into(), conn);
    app.load_instance(inst);
    app.graph.nodes.clear();
    app.graph.wires.clear();
    let (gw, tool, scale) = (app.graph.add(Op::Gateway, 0.0, 0.0), app.graph.add(Op::McpTool, 400.0, 0.0), app.graph.add(Op::Resize, 800.0, 0.0));
    app.graph.connect(gw, 0, tool, 0).unwrap();
    app.graph.connect(tool, 0, scale, 0).unwrap();
    app.graph.connect(scale, 0, tool, 1).unwrap();
    set(&mut app, gw, "port", json!(env("KORAT_LIVE_PORT").parse::<f64>().unwrap()));
    set(&mut app, tool, "name", json!("shrink"));
    set(&mut app, scale, "width", json!(64.0));
    set(&mut app, scale, "height", json!(48.0));
    app.graph.loaded = true;
    file::save(&app);
    app.save();
    crate::app::flush_writes();
}

/// A tool node's parameters are what its outputs go into: a widget's kind, range and value; its results what is wired
/// back. A run of the canvas passes it by (its parameters as unwired: the widgets' values); a call runs up to it.
#[test]
fn a_tool_is_what_its_wires_say() {
    let mut app = demo_app();
    crate::demo::services_scene(&mut app).unwrap();
    let tool = app.graph.nodes.iter().find(|n| n.op == Op::McpTool).map(|n| n.id).unwrap();
    let ps = super::tool::params(&app.graph, tool);
    let spec = super::tool::spec(&app.graph, app.graph.node(tool).unwrap());
    let names: Vec<&str> = spec.params.iter().map(|p| p.name.as_str()).collect();
    assert_eq!(names, ["prompt", "seed", "width"]);
    let words = crate::tool_words::Words::builtin();
    use super::tool::Caller;
    let s = super::tool::schema(&spec.params, Caller::Agent, &words);
    assert_eq!(s["properties"]["prompt"]["type"], "string");
    // (every tool takes a folder for its results, and each caller is told where they go without one)
    let folder = |to: Caller| super::tool::schema(&spec.params, to, &words)["properties"]["output_dir"]["description"].as_str().unwrap().to_owned();
    assert!(folder(Caller::Agent).contains(".korat/output"), "{}", folder(Caller::Agent));
    assert!(folder(Caller::Program { folder: ".zed/output", workspaces: true }).contains(".zed/output"));
    let nowhere = folder(Caller::Program { folder: "/out/mcp", workspaces: false });
    assert!(nowhere.contains("/out/mcp") && nowhere.to_lowercase().contains("absolute"), "{nowhere}");
    assert_eq!(s["required"], json!(["prompt"]), "an empty prompt is one to give");
    assert_eq!((s["properties"]["seed"]["type"].clone(), s["properties"]["width"]["type"].clone()), (json!("integer"), json!("integer")));
    assert!(s["properties"]["width"]["maximum"].as_f64().is_some_and(|m| m >= 1024.0) && s["properties"]["width"]["default"].is_number());
    // (described in the words of the prompt profile: the node, then its input's own key's text)
    assert!(s["properties"]["width"]["description"].as_str().unwrap().ends_with(" · Width"), "{s}");
    assert_eq!(ps[2].is.key, "korat.input.empty-latent.width");
    let theirs = crate::tool_words::Words::with(&[("korat.param", "{input}, of {node}"), ("korat.input.empty-latent.width", "How wide")]);
    assert!(super::tool::schema(&spec.params, Caller::Agent, &theirs)["properties"]["width"]["description"].as_str().unwrap().starts_with("How wide, of "));
    assert_eq!(super::tool::tool_name(&app.graph, app.graph.node(tool).unwrap()), "make_image");
    assert_eq!(super::tool::slot_label(&app.graph, app.graph.node(tool).unwrap(), 1, false).as_deref(), Some("图像"));
    // the values of a call: given ones as wires carry them, the rest left to the widgets; one required and missing is said
    let temp = temp_dir("tool-values");
    let v = super::tool::values(&ps, &json!({"prompt": "a cat", "width": 768}), &temp, &super::tool::open_here, &words).unwrap();
    assert!(matches!(&v[0], Some(Data::Text(t)) if t == &["a cat"]));
    assert!(v[1].is_none());
    assert!(matches!(&v[2], Some(Data::Number(n)) if n == &[768.0]));
    assert_eq!(super::tool::values(&ps, &json!({"width": 768}), &temp, &super::tool::open_here, &words).unwrap_err(), "prompt is required");
    // a run of the canvas: the tool a source, which gives nothing; a call: the tool first (it gives the parameters),
    // then what makes its results
    let all = app.graph.order(None);
    let dec = app.graph.nodes.iter().find(|n| n.op == Op::VaeDecode).map(|n| n.id).unwrap();
    let at = |o: &[u64], id: u64| o.iter().position(|x| *x == id).unwrap();
    assert!(at(&all, tool) < at(&all, dec));
    let call = app.graph.order(Some(tool));
    assert_eq!(call.first(), Some(&tool));
    assert!(call.contains(&dec) && !call.iter().any(|id| app.graph.node(*id).is_some_and(|n| matches!(n.op, Op::Gateway | Op::LlmServe))));
    // nothing closes a ring through a tool, and a wire into one is not refused as one
    assert!(!app.graph.rings(dec, tool) && app.graph.rings(dec, app.graph.nodes.iter().find(|n| n.op == Op::Encode).unwrap().id));
}

/// A tab of version 9: its LLM service names its model itself and is on a gateway, at the port it had.
#[test]
fn a_service_of_before_goes_on_a_gateway() {
    let dir = temp_dir("graph-v9");
    let mut app = App::new(dir.clone(), Arc::new(|| {}));
    let inst = crate::instances::add(&mut app, "box".into(), crate::conn::ConnSettings::default());
    app.load_instance(inst);
    let tab = app.graph.tab;
    app.save();
    wait_for(&dir.join("settings.json"), |v| v["instances"].as_array().is_some_and(|a| a.len() == 1));
    let path = file::tab_path(&dir, inst, tab);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(
        &path,
        r#"{"version": 9, "nodes": [
            {"id": 1, "op": "load-te", "x": 0, "y": 0, "params": {"te": "Qwen4-35B-A3B"}},
            {"id": 2, "op": "llm-serve", "x": 400, "y": 0, "params": {"name": "猫", "expose": true, "port": 8123, "ctx": 4096}},
            {"id": 3, "op": "llm-serve", "x": 400, "y": 500, "params": {"name": "狗"}}],
          "wires": [{"from": 1, "out": 0, "to": 2, "port": 0}],
          "pan": [0, 0], "zoom": 1, "batch": 1}"#,
    )
    .unwrap();
    let mut back = App::new(dir.clone(), Arc::new(|| {}));
    back.load_instance(inst);
    let g = &back.graph;
    let gw = g.nodes.iter().find(|n| n.op == Op::Gateway).expect("a gateway");
    assert_eq!(gw.num("port"), Some(8123.0));
    let cat = g.node(2).unwrap();
    let of = |id: u64| g.input_of(id, port(Op::LlmServe, "llm").unwrap()).and_then(|(from, _)| g.node(from)).unwrap();
    assert_eq!((of(2).op, of(2).text("model"), of(2).text("args"), cat.params.contains_key("port")), (Op::LoadLlm, "Qwen4-35B-A3B".into(), "--ctx 4096".into(), false));
    assert_eq!(of(3).text("model"), "", "none wired: the first there is");
    assert_eq!((g.input_of(2, 0), g.input_of(3, 0)), (Some((gw.id, 0)), Some((gw.id, 0))));
    let on: Vec<(String, Option<(u64, u16)>)> = file::services_of(g).into_iter().map(|s| (s.model, s.gateway)).collect();
    assert_eq!(on, [("Qwen4-35B-A3B".to_owned(), Some((gw.id, 8123))), (String::new(), Some((gw.id, 8123)))]);
}

/// A tool's call runs what makes its results, with what it was called with, and answers them; run from the canvas, it
/// takes the widgets' values where its parameters go.
#[test]
fn a_tool_call_runs_and_answers() {
    let mut app = demo_app();
    app.demo = false;
    app.graph.loaded = true;
    let g = &mut app.graph;
    g.nodes.clear();
    g.wires.clear();
    let (gw, tool, number, math) = (g.add(Op::Gateway, 0.0, 0.0), g.add(Op::McpTool, 300.0, 0.0), g.add(Op::Number, 500.0, 0.0), g.add(Op::Formula, 700.0, 0.0));
    shapes::write(g, math, "a * 2");
    g.connect(gw, 0, tool, 0).unwrap();
    g.connect(tool, 0, number, widget_input(Op::Number, "value").unwrap()).unwrap();
    g.connect(number, 0, math, 0).unwrap();
    g.connect(math, 0, tool, 1).unwrap();
    set(&mut app, number, "value", json!(5.0));
    let ps = super::tool::params(&app.graph, tool);
    assert_eq!(ps.iter().map(|p| p.is.name.as_str()).collect::<Vec<_>>(), ["value"]);
    let values = super::tool::values(&ps, &json!({"value": 21}), &temp_dir("tool-call"), &super::tool::open_here, &crate::tool_words::Words::builtin()).unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    enqueue_tool(&mut app, tool, values, tx);
    settle(&mut app);
    match rx.recv_timeout(std::time::Duration::from_secs(5)).unwrap() {
        Ok(d) => assert!(matches!(&d[..], [Data::Number(n)] if n == &[42.0]), "{d:?}"),
        Err(e) => panic!("{e}"),
    }
    // "run to here" on the tool, from the canvas: the widget's own value where the parameter goes
    enqueue(&mut app, Some(tool), None, 1);
    settle(&mut app);
    assert!(matches!(app.graph.node(math).unwrap().outs.first(), Some(Some(Data::Number(n))) if n == &[10.0]));
    // a call of a tool that is gone is answered
    let (tx, rx) = std::sync::mpsc::channel();
    enqueue_tool(&mut app, 999, Vec::new(), tx);
    assert!(rx.recv().unwrap().is_err());
}

/// An app whose one media provider is a server here that takes BFL's requests; what it was asked is kept there.
fn media_app() -> (App, crate::media::run::tests::Server) {
    use crate::media::{Own, OwnModel, run::tests};
    let s = tests::Server::new(|a, at| match a.path.as_str() {
        "/v1/flux-2-pro" if a.says("\"bad\"") => (422, "application/json", b"{\"detail\": \"not that\"}".to_vec()),
        "/v1/flux-2-pro" => tests::js(json!({"id": "1", "polling_url": format!("{at}/task")})),
        "/task" => tests::js(json!({"status": "Ready", "result": {"sample": format!("{at}/a.png")}})),
        _ => (200, "image/png", tests::png(9)),
    });
    let mut app = App::new(temp_dir("media-graph"), Arc::new(|| {}));
    app.graph = Graph::new(1, 1);
    app.saved.media.own = vec![Own { id: "own-1".into(), name: "Here".into(), protocol: "bfl".into(), base: s.base.clone(), models: vec![OwnModel { key: "flux-2-pro".into(), ..OwnModel::default() }] }];
    // (every provider on, as in settings of before there was a switch)
    app.saved.media.on = None;
    (app, s)
}

#[test]
fn an_api_node_asks_once_per_item_and_hands_the_pictures_on() {
    let (mut app, s) = media_app();
    let op = op_of("api-flux-2-pro").unwrap();
    let words = app.graph.add(Op::TextBox, 0.0, 0.0);
    let node = app.graph.add(op, 400.0, 0.0);
    let more = app.graph.add(Op::Resize, 800.0, 0.0);
    let out = app.graph.add(Op::Preview, 1200.0, 0.0);
    set(&mut app, words, "text", json!("one\ntwo"));
    set(&mut app, words, "split", json!(true));
    app.graph.connect(words, 0, node, port(op, "prompt").unwrap()).unwrap();
    app.graph.connect(node, 0, more, 0).unwrap();
    app.graph.connect(more, 0, out, 0).unwrap();
    enqueue(&mut app, None, None, 1);
    // (the one that can be asked is chosen; it is on this computer and needs no key, so it is chosen by its own id)
    assert_eq!(app.graph.node(node).unwrap().text(n_api::KEY), "own-1");
    settle(&mut app);
    assert_eq!(state(&app, node), State::Done, "{:?}", app.graph.note);
    assert_eq!(out_list(&app, node, 0).iter().map(|p| p.px[0]).collect::<Vec<_>>(), [9, 9]);
    assert_eq!(out_list(&app, node, 0).len(), 2);
    let sent = |s: &crate::media::run::tests::Server| s.log.lock().unwrap().iter().filter(|a| a.path == "/v1/flux-2-pro").map(|a| a.json()["prompt"].as_str().unwrap().to_owned()).collect::<HashSet<_>>();
    assert_eq!(sent(&s), HashSet::from(["one".to_owned(), "two".to_owned()]));
    // (nothing changed: not asked again)
    enqueue(&mut app, None, None, 1);
    settle(&mut app);
    assert_eq!(s.count("/v1/flux-2-pro"), 2);
    // what it says when it goes wrong stands at the node
    set(&mut app, words, "text", json!("bad"));
    enqueue(&mut app, None, None, 1);
    settle(&mut app);
    assert!(matches!(state(&app, node), State::Failed(e) if e.contains("not that")));
    // and a value it has no way to take is not sent as another
    set(&mut app, words, "text", json!(""));
    enqueue(&mut app, None, None, 1);
    settle(&mut app);
    assert!(matches!(state(&app, node), State::Failed(e) if e.contains("提示词")));
    assert_eq!(s.count("/v1/flux-2-pro"), 3);
}

/// A 3D model goes through a run by its four wires: what it has none of (no normal maps, nothing that moves it) stops nothing. A model behind an API is
/// sent all of it as one file, and what comes back is on four wires again, its further movements each a rig for the same mesh.
#[test]
fn a_model_goes_through_a_run_on_four_wires() {
    use crate::media::{Own, OwnModel, run::tests::{Server, js}};
    let dancer = crate::demo::dancer();
    let back = dancer.clone();
    let s = Server::new(move |a, at| match a.path.as_str() {
        "/openapi/v2/rigging" => js(json!({"id": "t"})),
        "/openapi/v2/tasks/t" => js(json!({"id": "t", "status": "SUCCEEDED", "output": {"rigged_character_glb_url": format!("{at}/a.glb"), "basic_animations": {"walking_glb_url": format!("{at}/b.glb"), "running_glb_url": format!("{at}/c.glb")}}})),
        _ => (200, "model/gltf-binary", back.clone()),
    });
    let mut app = App::new(temp_dir("solid-run"), Arc::new(|| {}));
    app.graph = Graph::new(1, 1);
    app.saved.media.own = vec![Own { id: "own-1".into(), name: "Here".into(), protocol: "meshy".into(), base: s.base.clone(), models: vec![OwnModel { key: "meshy-rigging".into(), ..OwnModel::default() }] }];
    app.saved.media.on = None;
    let dir = app.inputs_dir();
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("dancer.glb"), &dancer).unwrap();
    crate::mesh::save(&crate::mesh::shapes::shape(0, [1.0; 3], 4), &dir.join("cube.glb")).unwrap();
    let four = |app: &mut App, from: u64, to: u64, first: usize| (0..4).for_each(|k| app.graph.connect(from, k, to, first + k).unwrap());
    // one with nothing but its shape
    let (cube, seen, kept, posed) = (app.graph.add(Op::LoadMesh, 0.0, 0.0), app.graph.add(Op::Preview3d, 400.0, 0.0), app.graph.add(Op::Save3d, 400.0, 400.0), app.graph.add(Op::Render3d, 800.0, 0.0));
    set(&mut app, cube, "mesh", json!("cube.glb"));
    set(&mut app, posed, "width", json!(64));
    set(&mut app, posed, "height", json!(64));
    [seen, kept, posed].into_iter().for_each(|to| four(&mut app, cube, to, 0));
    let look = app.graph.add(Op::Preview, 1200.0, 0.0);
    app.graph.connect(posed, 0, look, 0).unwrap();
    enqueue(&mut app, None, None, 1);
    settle(&mut app);
    for id in [cube, seen, kept, posed, look] {
        assert!(state(&app, id) == State::Done, "{} {:?}", def(app.graph.node(id).unwrap().op).key, state(&app, id));
    }
    assert!(app.outputs_dir().join("Korat_00001_.glb").is_file(), "{:?}", std::fs::read_dir(app.outputs_dir()).unwrap().flatten().map(|e| e.file_name()).collect::<Vec<_>>());
    // through an API and back
    let node = app.graph.add(op_of("api-meshy-rigging").unwrap(), 400.0, 900.0);
    let (hero, walks) = (app.graph.add(Op::LoadMesh, 0.0, 900.0), app.graph.add(Op::Preview3d, 900.0, 900.0));
    set(&mut app, hero, "mesh", json!("dancer.glb"));
    let to = port(def(app.graph.node(node).unwrap().op).op, "mesh").unwrap();
    four(&mut app, hero, node, to);
    (0..3).for_each(|k| app.graph.connect(node, k, walks, k).unwrap());
    app.graph.connect(node, 4, walks, 3).unwrap();
    enqueue(&mut app, Some(walks), None, 1);
    settle(&mut app);
    assert!(state(&app, node) == State::Done && state(&app, walks) == State::Done, "{:?} {:?} {:?}", state(&app, node), state(&app, walks), s.log.lock().unwrap().iter().map(|a| a.path.clone()).collect::<Vec<_>>());
    // (nothing was changed: the very file it was)
    let sent = s.log.lock().unwrap().iter().find(|a| a.path == "/openapi/v2/rigging").map(|a| a.json()["model_url"].as_str().unwrap().to_owned()).unwrap();
    assert_eq!(crate::pics::data_url_bytes(&sent).unwrap(), dancer);
    let outs = &app.graph.node(node).unwrap().outs;
    let kinds: Vec<(Ty, usize)> = outs.iter().map(|o| o.as_ref().map(|o| (o.ty(), o.len())).unwrap()).collect();
    assert_eq!(kinds[..6], [(Ty::Mesh, 1), (Ty::Image, 1), (Ty::Image, 1), (Ty::Rig, 1), (Ty::Rig, 1), (Ty::Rig, 1)]);
    let _ = std::fs::remove_dir_all(&app.data_dir);
}

/// The node whose request the user writes: its key brings the address, what is wired in goes where it is written, and
/// what comes back goes on as what it is.
#[test]
fn a_request_of_the_users_own_goes_to_its_keys_provider() {
    use crate::media::run::tests::{Server, js, png};
    let s = Server::new(|a, at| match a.path.as_str() {
        "/v1/draw" => js(json!({"images": [{"url": format!("{at}/{}.png", a.json()["n"].as_str().unwrap())}]})),
        "/v1/say" => js(json!({"words": [a.json()["w"], a.json()["image"].as_str().map(str::len)]})),
        "/v1/mesh" => (200, "model/gltf-binary", b"glTF....".to_vec()),
        _ => (200, "image/png", png(9)),
    });
    let mut app = App::new(temp_dir("custom-graph"), Arc::new(|| {}));
    app.graph = Graph::new(1, 1);
    app.saved.media.on = None;
    let own = |id: &str, protocol: &str, base: String| crate::media::Own { id: id.into(), name: id.into(), protocol: protocol.into(), base, ..Default::default() };
    // (whatever its format: only its address and its way of taking a key are asked of it)
    app.saved.media.own = vec![own("own-1", "custom", format!("{}/v1", s.base)), own("own-2", "bfl", "https://api.bfl.ai".into()), own("own-3", "custom", "https://api.far.example".into())];
    app.saved.media.keys.push(crate::media::Key { id: "k-2".into(), provider: "own-2".into(), name: "1".into(), has_key: true, ..Default::default() });
    let node = app.graph.add(Op::Custom, 400.0, 0.0);
    refresh_families(&mut app);
    assert_eq!(app.graph.node(node).unwrap().text(n_api::KEY), "own-1", "the first there is");
    assert_eq!(n_api::key_groups(&app, app.graph.node(node).unwrap()).iter().map(|(p, v)| (p.as_str(), v.len())).collect::<Vec<_>>(), [("own-1", 1), ("own-2", 1), ("own-3", 1)], "one of the user's own way with no key is asked without");
    assert_eq!(n_api::maker(Op::Custom), None);
    enqueue(&mut app, None, None, 1);
    settle(&mut app);
    assert!(matches!(state(&app, node), State::Failed(e) if e.contains("还没写请求")), "{:?}", state(&app, node));
    // a request for each of a list
    let words = app.graph.add(Op::TextBox, 0.0, 0.0);
    set(&mut app, words, "text", json!("one\ntwo"));
    set(&mut app, words, "split", json!(true));
    let write = |app: &mut App, id: u64, part: &'static str, s: &str| n_custom::write(app, id, part, s.into());
    write(&mut app, node, "path", "/draw");
    write(&mut app, node, "body", "{\"n\": \"\"}");
    app.graph.connect(words, 0, node, 0).unwrap();
    let show = app.graph.add(Op::Preview, 1200.0, 0.0);
    let small = app.graph.add(Op::Resize, 800.0, 0.0);
    app.graph.connect(node, 0, small, 0).unwrap();
    app.graph.connect(small, 0, show, 0).unwrap();
    enqueue(&mut app, None, None, 1);
    settle(&mut app);
    assert_eq!(state(&app, node), State::Done, "{:?}", app.graph.note);
    assert_eq!(out_list(&app, node, 0).len(), 2);
    assert_eq!((s.count("/one.png"), s.count("/two.png")), (1, 1));
    // (both are asked at once: whichever answered last)
    let last = app.graph.node(node).unwrap().said.as_ref().unwrap()["images"][0]["url"].as_str().unwrap().to_owned();
    assert!(last.ends_with("/one.png") || last.ends_with("/two.png"), "{last}");
    // words, and a file of another kind; each result out of its own socket
    let next = app.graph.add(Op::Custom, 800.0, 600.0);
    write(&mut app, next, "path", "/say");
    write(&mut app, next, "body", "{\"w\": \"\", \"image\": null}");
    write(&mut app, next, "outputs", "said: words.0\nwords.1");
    app.graph.connect(words, 0, next, 0).unwrap();
    app.graph.connect(node, 0, next, 1).unwrap();
    let last = app.graph.add(Op::Custom, 1200.0, 600.0);
    write(&mut app, last, "path", "mesh");
    enqueue(&mut app, None, None, 1);
    settle(&mut app);
    let n = app.graph.node(next).unwrap();
    assert_eq!(def(n.op).outputs.iter().map(|s| s.name).collect::<Vec<_>>(), ["said", "words.1"]);
    assert!(matches!(&n.outs[..], [Some(Data::Text(v)), Some(Data::Text(l))] if *v == ["one", "two"] && l.len() == 2), "{:?}", state(&app, next));
    assert!(matches!(&app.graph.node(last).unwrap().outs[0], Some(Data::Files(Ty::Mesh, v)) if v.len() == 1), "{:?}", state(&app, last));
    // what the file keeps has no address
    let text = String::from_utf8(workflow_bytes(&app).unwrap().0).unwrap();
    assert!(text.contains("custom-api") && !text.contains(&s.base));
    // nobody to ask
    app.saved.media.own.clear();
    app.saved.media.keys.clear();
    set(&mut app, last, n_api::KEY, json!(""));
    assert_eq!(n_api::trouble(&app, app.graph.node(last).unwrap()).as_deref(), Some("还没有密钥：在设置的 API 里加"));
}

/// One answer with several things of several kinds: each is what it is, all of it is seen, and a program that called the
/// tool finds every one of them in its folder.
#[test]
fn an_answer_of_every_kind_is_told_seen_and_saved() {
    use super::tool::{self, Piece};
    use crate::media::run::tests::{Server, js, png};
    let b64 = |b: &[u8]| base64_simd::STANDARD.encode_to_string(b);
    let person: Vec<f64> = (0..25).flat_map(|i| [f64::from(i) * 10.0 + 1.0, f64::from(i) * 7.0 + 1.0, 1.0]).collect();
    let answer = json!({
        "data": [{"b64_json": b64(&png(5))}, {"b64_json": b64(&png(6))}, {"b64_json": b64(&png(7))}],
        "audio": {"data": b64(&[0xFF, 0x80, 0x00, 0x7F].repeat(800)), "format": "ulaw_8000"},
        "pose": {"version": 1.3, "people": [{"pose_keypoints_2d": person}]},
        "mesh": {"data": b64(&crate::mesh::gltf::write(&crate::mesh::shapes::shape(0, [1.0; 3], 4)))},
        "notes": b64(&[&b"MThd\0\0\0\x06\0\0\0\x01\0\x60MTrk\0\0\0\x54"[..], &b"\0\x90\x3c\x40\x60\x80\x3c\0".repeat(10), b"\0\xff\x2f\0"].concat()),
        "score": 0.5,
    });
    let s = Server::new(move |_, _| js(answer.clone()));
    let dir = temp_dir("custom-kinds");
    let mut app = App::new(dir.clone(), Arc::new(|| {}));
    app.graph = Graph::new(1, 1);
    app.saved.media.on = None;
    app.saved.media.own = vec![crate::media::Own { id: "own-1".into(), name: "own-1".into(), protocol: "custom".into(), base: s.base.clone(), ..Default::default() }];
    let (t, node) = (app.graph.add(Op::McpTool, 0.0, 0.0), app.graph.add(Op::Custom, 400.0, 0.0));
    refresh_families(&mut app);
    n_custom::write(&mut app, node, "path", "/x".into());
    n_custom::write(&mut app, node, "body", r#"{"p": "x"}"#.into());
    n_custom::write(&mut app, node, "outputs", "data.*.b64_json\naudio.data\npose\nmesh.data\nnotes\nscore".into());
    let mut shows = Vec::new();
    for i in 0..6 {
        let show = app.graph.add(Op::Preview, 800.0, 300.0 * i as f32);
        app.graph.connect(node, i, show, 0).unwrap();
        app.graph.connect(node, i, t, i + 1).unwrap();
        shows.push(show);
    }
    enqueue(&mut app, None, None, 1);
    settle(&mut app);
    let outs = &app.graph.node(node).unwrap().outs;
    let is: Vec<(Ty, usize)> = outs.iter().map(|d| d.as_ref().map(|d| (d.ty(), d.len())).unwrap()).collect();
    assert_eq!(is, [(Ty::Image, 3), (Ty::Audio, 1), (Ty::Motion, 1), (Ty::Mesh, 1), (Ty::Midi, 1), (Ty::Text, 1)], "{:?}", state(&app, node));
    let seen: Vec<(usize, usize)> = shows.iter().map(|id| app.graph.node(*id).map(|n| (n.shown.len(), n.texts.len())).unwrap()).collect();
    assert_eq!(seen, [(3, 0), (1, 0), (1, 0), (1, 0), (1, 0), (0, 1)]);
    let (tx, rx) = std::sync::mpsc::channel();
    enqueue_tool(&mut app, t, Vec::new(), tx);
    settle(&mut app);
    let made = rx.recv_timeout(std::time::Duration::from_secs(5)).unwrap().unwrap();
    assert_eq!(s.count("/x"), 1, "asked once for both");
    let words = crate::tool_words::Words::builtin();
    let mut put = |file: &std::path::Path, ext: &str| Some(crate::outputs::place_numbered(&dir.join("ws"), ext, |to| std::fs::copy(file, to).map(|_| ())).map(|p| p.display().to_string()).map_err(|e| e.to_string()));
    let pieces = tool::results(&made, &dir.join("kept"), &mut put, &words);
    let mut ext: Vec<String> = std::fs::read_dir(dir.join("ws")).unwrap().map(|f| f.unwrap().path().extension().unwrap().to_string_lossy().into_owned()).collect();
    ext.sort_unstable();
    assert_eq!(ext, ["glb", "json", "mid", "png", "png", "png", "wav"]);
    assert_eq!(pieces.iter().filter(|p| matches!(p, Piece::Picture(_))).count(), 3);
    assert!(pieces.iter().any(|p| matches!(p, Piece::Text(t) if t == "0.5")), "{pieces:?}");
}

/// What is written in a node's request makes the node, and what is wired to it and typed in it stays where it was.
#[test]
fn a_request_makes_its_node() {
    let mut app = App::new(temp_dir("custom-shape"), Arc::new(|| {}));
    app.graph = Graph::new(1, 1);
    let write = |app: &mut App, id: u64, part: &'static str, s: &str| n_custom::write(app, id, part, s.into());
    let names = |app: &App, id: u64| def(app.graph.node(id).unwrap().op).inputs.iter().filter(|s| !s.grow).map(|s| s.name).collect::<Vec<_>>();
    let wired = |app: &App, id: u64| {
        let d = def(app.graph.node(id).unwrap().op);
        let mut v: Vec<_> = app.graph.wires.iter().filter(|w| w.to == id).map(|w| d.inputs[w.port].name).collect();
        v.sort_unstable();
        v
    };
    let (words, node, show) = (app.graph.add(Op::TextBox, 0.0, 0.0), app.graph.add(Op::Custom, 400.0, 0.0), app.graph.add(Op::Preview, 800.0, 0.0));
    write(&mut app, node, "body", r#"{"model": "m-1", "prompt": "", "size": 512, "hd": false, "image": null, "seed": 5}"#);
    assert_eq!(names(&app, node), ["model", "prompt", "size", "hd", "image", "seed"]);
    let n = app.graph.node(node).unwrap();
    assert_eq!((n.text("in.model"), n.params["in.size"].clone(), n.params["in.hd"].clone(), n.params["seed"].clone()), ("m-1".into(), json!(512), json!(false), json!(5)));
    assert_eq!(def(n.op).inputs.iter().map(|s| s.ty).collect::<Vec<_>>(), [Ty::Any, Ty::Any, Ty::Number, Ty::Bool, Ty::Any, Ty::Number]);
    app.graph.connect(words, 0, node, 1).unwrap();
    app.graph.connect(words, 0, node, 4).unwrap();
    app.graph.connect(node, 0, show, 0).unwrap();
    set(&mut app, node, "in.size", json!(768));
    // while it is no JSON, all of it stays
    let op = app.graph.node(node).unwrap().op;
    write(&mut app, node, "body", r#"{"model": "m-2", "size": 1024, "style": "x", "image": null "#);
    assert!(app.graph.node(node).unwrap().op == op && wired(&app, node) == ["image", "prompt"]);
    let (bytes, _) = workflow_bytes(&app).unwrap();
    assert!(String::from_utf8(bytes).unwrap().contains("m-2"), "saved as it is typed");
    // values not touched are what is written now, the others stay; a key called something else keeps its own
    write(&mut app, node, "body", r#"{"image": null, "text": "", "model": "m-2", "size": 1024, "hd": false, "seed": 5}"#);
    assert_eq!((names(&app, node), wired(&app, node)), (vec!["image", "text", "model", "size", "hd", "seed"], vec!["image", "text"]));
    let n = app.graph.node(node).unwrap();
    assert_eq!((n.text("in.model"), n.params["in.size"].clone(), n.params.contains_key("in.prompt"), n.params.contains_key("read")), ("m-2".into(), json!(768), false, false));
    // (an input that is no more takes its wire with it, one that takes something else now too)
    write(&mut app, node, "body", r#"{"image": 1, "a": 1, "b": 2}"#);
    assert_eq!((names(&app, node), wired(&app, node).len()), (vec!["image", "a", "b"], 0));
    assert!(!app.graph.node(node).unwrap().params.contains_key("seed"));
    // results by their names
    write(&mut app, node, "outputs", "a: x\nb: y");
    assert_eq!(app.graph.wires.iter().find(|w| w.from == node).map(|w| w.out), Some(0), "the one there was, called something else");
    write(&mut app, node, "outputs", "new: z\nb: y\na: x");
    assert_eq!(app.graph.wires.iter().find(|w| w.from == node).map(|w| w.out), Some(2));
    n_custom::add_output(&mut app, node, "data.*.url");
    n_custom::add_output(&mut app, node, "data.*.url");
    assert_eq!(def(app.graph.node(node).unwrap().op).outputs.iter().map(|s| s.name).collect::<Vec<_>>(), ["new", "b", "a", "url"]);
    // from a file it is the same, and as a step back too
    write(&mut app, node, "path", "/files/{file_id}");
    app.graph.connect(words, 0, node, 0).unwrap();
    let (bytes, _) = workflow_bytes(&app).unwrap();
    let op = app.graph.node(node).unwrap().op;
    let path = tab_path(&app.data_dir, 1, 7);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, &bytes).unwrap();
    let same = |app: &App, id: u64| app.graph.node(id).unwrap().op == op && wired(app, id) == ["file_id"] && app.graph.node(id).unwrap().text("body").contains("\"b\": 2");
    let here = std::mem::replace(&mut app.graph, Graph::new(1, 7));
    app.graph = load_tab(&mut app, 1, 7);
    assert!(same(&app, node));
    app.graph = here;
    // a copy, and a step back
    let clip = copy_items(&app, &[words, node]).unwrap();
    assert!(paste_items(&mut app, &clip, Some((0.0, 900.0)), false));
    let copy = app.graph.nodes.iter().find(|n| def(n.op).does() == Does::Custom && n.id != node).unwrap().id;
    assert!(same(&app, copy));
    history::history_start_for_tests(&mut app.graph);
    write(&mut app, node, "body", "{}");
    save(&app);
    history::settle(&mut app.graph);
    assert_eq!(names(&app, node), ["file_id"]);
    undo(&mut app);
    assert!(same(&app, node), "{:?}", names(&app, node));
    // each name once, as a tool's parameter
    assert_eq!((shapes::slot_name(op, 0).as_deref(), shapes::slot_name(Op::TextBox, 0)), (Some("file_id"), None));
    write(&mut app, node, "body", r#"{"input": {"size": 1}, "size": 2, "猫": "", "f": "{base64}"}"#);
    let op = app.graph.node(node).unwrap().op;
    assert_eq!((0..5).map(|i| shapes::slot_name(op, i)).collect::<Vec<_>>(), [Some("file_id".into()), Some("input_size".into()), Some("size".into()), Some(String::new()), Some("f".into())]);
    assert_eq!((0..5).map(|i| n_custom::slot_takes_file(op, i)).collect::<Vec<_>>(), [false, false, false, false, true]);
}

/// A tool whose parameters go into a request of the user's own: named by its keys, and what is given is what the key
/// takes. A file comes back as the file it is, and the caller has it in its folder.
#[test]
fn a_tool_over_a_request_of_the_users_own() {
    use super::tool::{self, Caller, Piece};
    use crate::media::run::tests::{Server, js, png};
    let s = Server::new(|a, at| match a.path.as_str() {
        "/v1/make" => js(json!({"files": [format!("{at}/a.glb"), format!("{at}/b.png")]})),
        "/a.glb" => (200, "application/octet-stream", crate::mesh::gltf::write(&crate::mesh::shapes::shape(0, [1.0; 3], 4))),
        _ => (200, "image/png", png(9)),
    });
    let dir = temp_dir("custom-tool");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("cat.png"), png(5)).unwrap();
    let mut app = App::new(dir.clone(), Arc::new(|| {}));
    app.graph = Graph::new(1, 1);
    app.saved.media.on = None;
    app.saved.media.own = vec![crate::media::Own { id: "own-1".into(), name: "own-1".into(), protocol: "custom".into(), base: format!("{}/v1", s.base), ..Default::default() }];
    let (t, node) = (app.graph.add(Op::McpTool, 0.0, 0.0), app.graph.add(Op::Custom, 400.0, 0.0));
    refresh_families(&mut app);
    n_custom::write(&mut app, node, "path", "/make".into());
    n_custom::write(&mut app, node, "body", r#"{"prompt": "", "steps": 4, "image": "data:{mime};base64,{base64}", "ref": null, "猫": null}"#.into());
    n_custom::write(&mut app, node, "outputs", "files".into());
    for i in 0..5 {
        app.graph.connect(t, i, node, i).unwrap();
    }
    app.graph.connect(node, 0, t, 1).unwrap();
    let ps = tool::params(&app.graph, t);
    assert_eq!(ps.iter().map(|p| (p.is.name.as_str(), p.is.kind.as_str(), p.is.file)).collect::<Vec<_>>(), [("prompt", "text", false), ("steps", "number", false), ("image", "file", true), ("ref", "any", true), ("param_5", "any", true)]);
    let words = crate::tool_words::Words::builtin();
    let told = tool::schema(&tool::spec(&app.graph, app.graph.node(t).unwrap()).params, Caller::Agent, &words);
    assert!(told["properties"]["image"]["description"].as_str().unwrap().contains("[Image #n]"), "{told}");
    let open = |p: &str| if dir.join(p).is_file() { Ok(tool::Given::Here(dir.join(p))) } else { Err(format!("{p} is not a file")) };
    let mut call = |args: Value| {
        let values = tool::values(&ps, &args, &dir.join("tmp"), &open, &words)?;
        let (tx, rx) = std::sync::mpsc::channel();
        enqueue_tool(&mut app, t, values, tx);
        settle(&mut app);
        rx.recv_timeout(std::time::Duration::from_secs(5)).unwrap()
    };
    let made = call(json!({"prompt": "a cat", "image": "cat.png", "ref": "https://example.com/x.png", "param_5": "cat.png"})).unwrap();
    let sent = s.log.lock().unwrap().iter().find(|a| a.path == "/v1/make").unwrap().json();
    let uri = crate::pics::data_url_bytes(sent["image"].as_str().unwrap()).unwrap();
    assert_eq!((sent["prompt"].clone(), sent["steps"].clone(), sent["ref"].clone(), uri), (json!("a cat"), json!(4), json!("https://example.com/x.png"), png(5)));
    assert!(sent["猫"].as_str().is_some_and(|x| x.len() > 40), "a file by its path: {sent}");
    assert_eq!(call(json!({"prompt": "x", "image": "dog.png"})).unwrap_err(), "image: dog.png is not a file");
    // (what came back, by what it is)
    let mut put = |file: &std::path::Path, ext: &str| Some(crate::outputs::place_numbered(&dir.join("ws"), ext, |to| std::fs::copy(file, to).map(|_| ())).map(|p| p.display().to_string()).map_err(|e| e.to_string()));
    let pieces = tool::results(&made, &dir.join("kept"), &mut put, &words);
    let texts: Vec<&str> = pieces.iter().filter_map(|p| if let Piece::File { path, .. } = p { Some(path.as_str()) } else { None }).collect();
    let mut ext: Vec<&str> = texts.iter().filter_map(|t| t.rsplit('.').next()).collect();
    ext.sort_unstable();
    assert_eq!(ext, ["glb", "png"], "{pieces:?}");
    assert!(pieces.iter().any(|p| matches!(p, Piece::Picture(_))) && texts.iter().all(|t| std::path::Path::new(t).is_file()));
}

#[test]
fn an_api_node_without_a_key_asks_no_one_and_is_saved_with_what_it_names() {
    let (mut app, _s) = media_app();
    // (the maker's own address, with no key yet)
    app.saved.media.own.push(crate::media::Own { id: "own-bfl".into(), name: "Black Forest Labs".into(), protocol: "bfl".into(), base: "https://api.bfl.ai".into(), ..Default::default() });
    let op = op_of("api-flux-2-pro").unwrap();
    let node = app.graph.add(op, 0.0, 0.0);
    set(&mut app, node, "prompt", json!("x"));
    // (as a node of an earlier version names its provider: that one, not another that could be asked)
    set(&mut app, node, "provider", json!("own-bfl"));
    enqueue(&mut app, None, None, 1);
    settle(&mut app);
    assert!(matches!(state(&app, node), State::Failed(e) if e.contains("Black Forest Labs 没有密钥")), "{:?}", state(&app, node));
    assert!(n_api::trouble(&app, app.graph.node(node).unwrap()).is_some());
    // (its key, once there is one)
    app.saved.media.keys.push(crate::media::Key { id: "bfl-1".into(), provider: "own-bfl".into(), name: "1".into(), has_key: true, ..Default::default() });
    refresh_families(&mut app);
    let n = app.graph.node(node).unwrap();
    assert_eq!((n.text(n_api::KEY).as_str(), n.text("provider").as_str()), ("bfl-1", ""));
    // a key that is gone is not another one in its place, and the provider is not changed either
    set(&mut app, node, n_api::KEY, json!("gone"));
    enqueue(&mut app, None, None, 1);
    settle(&mut app);
    assert!(matches!(state(&app, node), State::Failed(e) if e.contains("不在了")));
    let (bytes, _) = workflow_bytes(&app).unwrap();
    let text = String::from_utf8(bytes).unwrap();
    assert!(text.contains("api-flux-2-pro") && text.contains("\"gone\""));
    // its inputs come one by one as they are wired
    let n = app.graph.node(node).unwrap();
    let names: Vec<&str> = def(op).inputs.iter().enumerate().filter(|(i, d)| !d.socket && n.shows_input(*i)).map(|(_, d)| d.key).collect();
    assert_eq!(names, ["image_1"]);
    assert!(new_seed(op) <= 4_294_967_295.0);
}

/// A workflow saved before its model had more inputs: every wire is still where it was.
#[test]
fn the_wires_of_an_api_node_are_kept_by_name() {
    let (mut app, _s) = media_app();
    let op = op_of("api-flux-2-pro").unwrap();
    let words = app.graph.add(Op::TextBox, 0.0, 0.0);
    let pic = app.graph.add(Op::LoadImage, 0.0, 300.0);
    let node = app.graph.add(op, 400.0, 0.0);
    let (prompt, image) = (port(op, "prompt").unwrap(), port(op, "image_1").unwrap());
    app.graph.connect(words, 0, node, prompt).unwrap();
    app.graph.connect(pic, 0, node, image).unwrap();
    let (bytes, _) = workflow_bytes(&app).unwrap();
    // as a version of before would have written it: the first picture's input after the prompt's, and one that is gone
    let mut v: Value = serde_json::from_slice(&bytes).unwrap();
    let n = v["nodes"].as_array_mut().unwrap().iter_mut().find(|n| n["op"] == "api-flux-2-pro").unwrap();
    assert_eq!(n["ins"][prompt], "prompt");
    n["ins"] = json!(["gone", "prompt", "image_1"]);
    for w in v["wires"].as_array_mut().unwrap() {
        w["port"] = json!(if w["from"] == json!(words) { 1 } else { 2 });
    }
    let wires = v["wires"].as_array_mut().unwrap();
    wires.push(json!({"from": words, "out": 0, "to": node, "port": 0}));
    let path = tab_path(&app.data_dir, 1, 1);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, v.to_string()).unwrap();
    let g = load_tab(&mut app, 1, 1);
    let mut got: Vec<(u64, usize)> = g.wires.iter().filter(|w| w.to == node).map(|w| (w.from, w.port)).collect();
    got.sort();
    let mut want = vec![(words, prompt), (pic, image)];
    want.sort();
    assert_eq!(got, want);
}

#[test]
fn a_providers_options_are_kept_for_it_and_what_they_change_is_made_anew() {
    use crate::media::{self, Own, OwnModel, catalog};
    let (mut app, _s) = media_app();
    let ark = catalog::provider("volcengine").unwrap();
    let mark = ark.options.iter().find(|o| o.key == "watermark").unwrap();
    let id = app.graph.add(op_of("api-seedream-5-5").unwrap(), 0.0, 0.0);
    let key = |id: &str, provider: &str| crate::media::Key { id: id.into(), provider: provider.into(), name: "1".into(), has_key: true, ..Default::default() };
    app.saved.media.has.insert("volcengine".into(), vec![OwnModel { key: "seedream-5-5".into(), ..OwnModel::default() }]);
    app.saved.media.keys = vec![key("ark-1", "volcengine"), key("own-2-1", "own-2")];
    set(&mut app, id, n_api::KEY, json!("ark-1"));
    let marks = |app: &App| n_api::marks(app, app.graph.node(id).unwrap());
    let before = marks(&app);
    app.set_media_option("volcengine", mark, json!(true));
    assert_ne!(marks(&app), before);

    // one of the user's own that speaks the same protocol has its own
    app.saved.media.own.push(Own { id: "own-2".into(), name: "There".into(), protocol: "volcengine".into(), base: "https://x.example".into(), models: vec![OwnModel { key: "seedream-5-5".into(), ..OwnModel::default() }] });
    set(&mut app, id, n_api::KEY, json!("own-2-1"));
    // (made by another provider: not the same result, though its options are as they started)
    let options = |s: String| s.split_once(' ').map(|(_, o)| o.to_owned()).unwrap_or_default();
    assert!(marks(&app).starts_with("own-2 ") && options(marks(&app)) == options(before.clone()));
    let at = media::options_id("own-2", ark);
    app.set_media_option(&at, mark, json!(true));
    assert_ne!(options(marks(&app)), options(before));
    media::remove_own(&mut app, "own-2");
    assert_eq!(app.saved.media.options.keys().collect::<Vec<_>>(), ["volcengine"]);

    // (back to what the catalogue has: nothing is kept)
    app.set_media_option("volcengine", mark, mark.def.clone());
    assert!(app.saved.media.options.is_empty());
}

/// An instance with no engine reads the same workflow files as one with an engine. What only an engine runs is missing there, and kept: its
/// values, its wires, the packs and groups around it, in the file as well. What is there runs, with no backend anywhere.
#[test]
fn an_instance_with_no_engine_keeps_what_needs_one() {
    let (whole, bare) = (library::active(), library::read(&crate::demo::library(false)).unwrap());
    let mut app = App::new(temp_dir("no-engine"), Arc::new(|| {}));
    let with = crate::instances::add(&mut app, "box".into(), crate::conn::ConnSettings::default());
    let without = crate::instances::add(&mut app, String::new(), crate::conn::ConnSettings::no_engine());
    assert!(app.engine_of(with) && !app.engine_of(without));

    // a workflow of the one with an engine: a chain into a picture scaled, a service and a tool on a gateway
    app.load_instance(with);
    assert!(!app.graph.nodes.is_empty(), "a new one starts with a chain");
    app.graph = Graph::new(app.graph.tab, with);
    let c = add_chain(&mut app.graph, 0.0, 0.0, "moss");
    let g = &mut app.graph;
    let (solid, scale, out) = (g.add(Op::SolidImage, 0.0, 2000.0), g.add(Op::Resize, 400.0, 2000.0), g.add(Op::Preview, 800.0, 2000.0));
    let shown = g.add(Op::Preview, 1500.0, 0.0);
    let (gw, llm, tool) = (g.add(Op::Gateway, 0.0, 3000.0), g.add(Op::LlmServe, 400.0, 3000.0), g.add(Op::McpTool, 400.0, 3600.0));
    // (saved behind the decoder: straight, scaled first, and with a caption that is there anyway)
    let (save, scaled, late, text, both) = (g.add(Op::SaveAny, 1500.0, 400.0), g.add(Op::Resize, 1500.0, 800.0), g.add(Op::SaveAny, 1900.0, 800.0), g.add(Op::TextBox, 1500.0, 1200.0), g.add(Op::SaveAny, 1900.0, 1200.0));
    let _own = g.add(Op::SaveAny, 1900.0, 1600.0);
    for (from, to) in [(solid, scale), (scale, out), (c.dec, shown), (gw, llm), (gw, tool), (c.dec, save), (c.dec, scaled), (scaled, late), (c.dec, both)] {
        g.connect(from, 0, to, 0).unwrap();
    }
    g.connect(text, 0, both, port(Op::SaveAny, "caption").unwrap()).unwrap();
    // (a pack of the encoder alone in a pack with the loaders alone, one with a node of either kind)
    let pack = |id: u64, parent: u64| Pack { id, parent, title: format!("p{id}"), ..Pack::default() };
    g.packs = vec![pack(900, 0), pack(901, 900), pack(902, 0)];
    for (id, p) in [(c.model, 900), (c.te, 900), (c.vae, 900), (c.enc, 901), (c.smp, 902), (scale, 902)] {
        g.node_mut(id).unwrap().pack = p;
    }
    // (a group around the decoder alone, one around a picture that is there, one that is empty)
    let group = |id: u64, r: Rect| Group { id, x: r.x - 20.0, y: r.y - 40.0, w: r.w + 40.0, h: r.h + 60.0, ..Group::default() };
    let around = |id: u64| g.item_rect(id).unwrap();
    g.groups = vec![group(910, around(c.dec)), group(911, around(solid)), group(912, rect(5000.0, 5000.0, 300.0, 200.0))];
    set(&mut app, c.enc, "prompt", json!("hills"));
    set(&mut app, c.smp, "steps", json!(9.0));
    let clip = {
        let all: Vec<u64> = app.graph.nodes.iter().filter(|n| n.pack == 0).map(|n| n.id).chain([900, 902, 910, 911]).collect();
        copy_items(&app, &all).unwrap()
    };
    // what a graph is: its nodes with their values, its wires by the names of what they join, its packs and groups
    let of = |g: &Graph| {
        let name = |s: &SlotDef| s.key.strip_prefix(OUT).unwrap_or(s.key).to_owned();
        let nodes: BTreeMap<u64, (&str, u64, Value)> = g.nodes.iter().map(|n| (n.id, (def(n.op).key, n.pack, json!(n.params)))).collect();
        let slot = |id: u64, p: usize, out: bool| { let d = def(g.node(id).unwrap().op); name(&if out { &d.outputs } else { &d.inputs }[p]) };
        let wires: BTreeSet<(u64, String, u64, String)> = g.wires.iter().map(|w| (w.from, slot(w.from, w.out, true), w.to, slot(w.to, w.port, false))).collect();
        (nodes, wires, g.packs.iter().map(|p| (p.id, p.parent)).collect::<Vec<_>>(), g.groups.iter().map(|q| q.id).collect::<Vec<_>>())
    };
    let had = of(&app.graph);
    assert_eq!((had.0.len(), had.1.len()), (20, 18));
    crate::library::save_as(&mut app, "海报");
    let at = crate::library::path_of(&app.data_dir, "海报");
    let saved = std::fs::read(&at).unwrap();
    app.unload_instance();

    // ---- in the one without
    library::activate(bare);
    app.load_instance(without);
    assert!(app.graph.nodes.is_empty() && !app.engine(), "a new one starts empty");
    assert!(offered().all(|d| !remote_op(d.op)));
    for op in [Op::Resize, Op::Gateway, Op::McpTool, Op::LlmServe, Op::Preview, op_of("api-flux-2-pro").unwrap()] {
        assert!(offered().any(|d| d.op == op), "{op:?}");
    }
    crate::library::open(&mut app, "海报");
    let missing = |g: &Graph| g.nodes.iter().filter(|n| library::is_missing(n.op)).map(|n| n.id).collect::<BTreeSet<_>>();
    let engines = BTreeSet::from([c.model, c.te, c.vae, c.enc, c.lat, c.smp, c.dec]);
    assert_eq!(of(&app.graph), had);
    assert_eq!((missing(&app.graph), app.graph.note.as_deref()), (engines.clone(), None));
    assert!(engines.iter().all(|id| def(app.graph.node(*id).unwrap().op).lost.is_some()), "each says so");
    assert!(!app.graph.history.can_undo(), "no step");
    // (it is that workflow: ⌘S writes over it, and nothing is gone from it)
    let tab = crate::library::meta(&app).unwrap().clone();
    assert_eq!((tab.title.as_str(), tab.saved.as_str()), ("海报", "海报"));
    crate::app::flush_writes();
    assert_eq!(std::fs::read(&at).unwrap(), saved);
    file::save(&app);
    crate::app::flush_writes();
    let again = load_tab(&mut app, without, tab.id);
    assert_eq!((of(&again), missing(&again)), (had.clone(), engines.clone()));
    // what is there runs, with no backend anywhere; what needs what is missing stops there
    assert_eq!(stops(&mut app, out), None);
    assert!(app.graph.done.first().is_some_and(|d| d.ok), "{:?}", app.graph.note);
    assert_eq!(stops(&mut app, shown), None);
    assert!(app.graph.note.as_ref().is_some_and(|n| n.contains("服务端没有这个节点")), "{:?}", app.graph.note);

    // ---- pasted: all of it as well, what was there stays
    crate::instances::new_tab(&mut app);
    let mine = app.graph.add(Op::TextBox, 0.0, 0.0);
    app.graph.groups.push(group(app.graph.nodes[0].id + 50, rect(0.0, 0.0, 9000.0, 9000.0)));
    assert!(paste_items(&mut app, &clip, None, false));
    let kinds = |g: &Graph| {
        let mut v: Vec<&str> = g.nodes.iter().filter(|n| g.tab == tab.id || n.id != mine).map(|n| def(n.op).key).collect();
        v.sort_unstable();
        v
    };
    assert_eq!(kinds(&app.graph), kinds(&again));
    assert_eq!((app.graph.packs.len(), app.graph.groups.len(), app.graph.wires.len()), (3, 3, 18));
    assert!(app.graph.node(mine).is_some() && app.graph.sel.iter().all(|id| app.graph.item_rect(*id).is_some()));
    // ⌘S here, with something changed: the file still has what is missing
    crate::instances::switch_tab(&mut app, tab.id);
    set(&mut app, text, "text", json!("a caption"));
    crate::library::save(&mut app);
    crate::app::flush_writes();
    assert_ne!(std::fs::read(&at).unwrap(), saved);
    app.unload_instance();

    // ---- back in the one with an engine: all of it, linked to its name, and at work
    library::activate(whole);
    app.load_instance(with);
    app.instance_mut(with).unwrap().tabs[0].saved.clear();
    crate::library::open(&mut app, "海报");
    let now = of(&app.graph);
    assert_eq!((&now.1, &now.2, &now.3, missing(&app.graph)), (&had.1, &had.2, &had.3, BTreeSet::new()));
    for (id, node) in &had.0 {
        assert!(*id == text || now.0[id] == *node, "{:?}", now.0[id]);
    }
    assert_eq!((app.graph.nodes.len(), app.graph.node(text).unwrap().text("text")), (20, "a caption".to_owned()));
    assert_eq!(crate::library::meta(&app).unwrap().saved, "海报");
    let _ = std::fs::remove_dir_all(&app.data_dir);
}

/// What a node makes is its outputs, seen in a Preview they are wired to: only loaders (their file) and the nodes that are for seeing or saving show something.
#[test]
fn what_a_node_makes_does_not_show_on_it() {
    for d in defs().iter().filter(|d| d.preview) {
        assert!(d.op == Op::LoadImage || loads_file(d.op) || d.outputs.is_empty() || before::is(d.op) || d.op == Op::Save3d, "{}", d.key);
    }
    let mut app = demo_app();
    let (c, out) = chain_out(&mut app.graph, 0.0, 0.0, "moss");
    refresh_families(&mut app);
    let tall = |app: &App| geom(app.graph.node(c.dec).unwrap()).h;
    let before = tall(&app);
    let _ = run_and_send(&mut app, c.dec);
    let n = app.graph.node(c.dec).unwrap();
    assert!(n.shown.is_empty() && n.outs[0].as_ref().is_some_and(|d| d.len() == 1) && tall(&app) == before);
    assert_eq!(app.graph.node(out).unwrap().shown.len(), 1);
}

/// Every node of the library in both languages: its slots and its widgets (KORAT_DUMP_NODES=file).
#[test]
#[ignore]
fn dump_nodes() {
    use std::fmt::Write;
    let en = |s: &str| crate::i18n::tr_in(korat_lang::Lang::EN, s);
    let mut t = String::new();
    for cat in library::active().categories.iter().copied().chain([""]) {
        for d in defs().iter().filter(|d| d.cat == cat && !matches!(d.does(), Does::Api(_))) {
            writeln!(t, "\n## [{cat}] {} | {} ({})", d.title, en(d.title), d.key).unwrap();
            writeln!(t, "   {} | {}", d.blurb, en(d.blurb)).unwrap();
            for (what, slots) in [("in ", &d.inputs), ("out", &d.outputs)] {
                for s in slots.iter().filter(|s| !s.socket) {
                    let marks = [(s.optional, "opt"), (s.grow, "grow"), (s.every, "every"), (s.show.is_some(), "sometimes")].into_iter().filter(|m| m.0).map(|m| m.1).collect::<Vec<_>>().join(" ");
                    writeln!(t, "   {what} {} | {} : {}{}{} {marks}", s.name, en(s.name), s.ty.name(), if s.key.is_empty() { "" } else { " ." }, s.key).unwrap();
                }
            }
            for w in &d.widgets {
                let what = match w {
                    W::Text { multiline, .. } => format!("text{}", if *multiline { " (many lines)" } else { "" }),
                    W::Int { min, max, step, def, .. } => format!("int {min}..{max} step {step} = {def}"),
                    W::Float { min, max, step, def, .. } => format!("float {min}..{max} step {step} = {def}"),
                    W::Combo { src: Src::Fixed(c), def, .. } => format!("combo [{}] = {def}   en [{}]", c.join(" / "), c.iter().map(|c| en(c)).collect::<Vec<_>>().join(" / ")),
                    W::Combo { src, def, .. } => format!("combo {src:?} = {def}"),
                    W::Toggle { def, .. } => format!("toggle = {def}"),
                    W::Color { def, .. } => format!("color = {def}"),
                    W::Button { .. } => "button".into(),
                    W::Loras { .. } => "loras".into(),
                };
                let when = d.more(w.key()).and_then(|m| m.show).map(|e| format!(" when {e:?}")).unwrap_or_default();
                writeln!(t, "   -   {} | {} .{} {what}{when}", w.label(), en(w.label()), w.key()).unwrap();
            }
        }
    }
    std::fs::write(std::env::var("KORAT_DUMP_NODES").unwrap(), t).unwrap();
}

/// A slot for more than one kind, an output of the kind that came in, one that goes along with an input.
#[test]
fn an_output_is_of_the_kind_that_comes_in() {
    let mut g = Graph::default();
    let (image, video) = (g.add(Op::LoadImage, 0.0, 0.0), g.add(Op::LoadVideo, 0.0, 300.0));
    let (list, pick) = (g.add(Op::ListMake, 300.0, 0.0), g.add(Op::ListSlice, 600.0, 0.0));
    assert_eq!(g.out_ty((pick, 0)), Some(Ty::Any));
    g.connect(list, 0, pick, 0).unwrap();
    g.connect(image, 0, list, 0).unwrap();
    assert_eq!(g.out_ty((pick, 0)), Some(Ty::Image), "through both");
    let trim = g.add(Op::VideoTrim, 900.0, 0.0);
    assert!(g.connect(pick, 0, trim, 0).is_err(), "a list of pictures is no video");
    g.connect(video, 0, list, 0).unwrap();
    g.connect(pick, 0, trim, 0).unwrap();
    // with nothing in yet an output goes where any of its kinds do, and is then of that kind; what comes in later decides
    let (size, size2, out) = (g.add(Op::Resize, 300.0, 600.0), g.add(Op::Resize, 600.0, 600.0), g.add(Op::VideoTrim, 900.0, 600.0));
    let kinds = |g: &Graph, id: u64| g.out_kinds((id, 0)).unwrap().iter().collect::<Vec<_>>();
    g.connect(size, 0, size2, 0).unwrap();
    assert_eq!((kinds(&g, size2), g.out_ty((size2, 0))), (vec![Ty::Image, Ty::Mask, Ty::Video], Some(Ty::Image)));
    g.connect(size2, 0, out, 0).unwrap();
    assert_eq!((g.out_ty((size, 0)), g.out_ty((size2, 0))), (Some(Ty::Video), Some(Ty::Video)), "through both, backwards");
    let mask = g.add(Op::MaskAdjust, 900.0, 900.0);
    assert!(g.connect(size2, 0, mask, 0).is_err(), "a video already");
    g.connect(video, 0, size, 0).unwrap();
    assert_eq!(g.input_of(out, 0), Some((size2, 0)));
    g.connect(image, 0, size, 0).unwrap();
    assert_eq!((g.input_of(out, 0), g.input_of(size2, 0)), (None, Some((size, 0))), "a picture is not trimmed");
    let both = SlotDef { also: &[Ty::Mask, Ty::Video], ..slot_of("图像", Ty::Image) };
    assert!(both.takes(Ty::Video) && both.takes(Ty::Mask) && !both.takes(Ty::Audio));
    assert_eq!((both.as_which(Ty::Mask), slot_of("图像", Ty::Image).as_which(Ty::Mask)), (Ty::Mask, Ty::Image), "a mask stays one where masks go");
}

/// One encoder for every model: it is for the one its sampler runs, straight or past a switch, keeps what it was for when nothing says, and
/// says so when it cannot be for two.
#[test]
fn the_encoder_is_for_the_model_its_sampler_runs() {
    let mut app = demo_app();
    let c = add_chain(&mut app.graph, 0.0, 0.0, "moss");
    refresh_families(&mut app);
    let fam = |app: &App| app.graph.node(c.enc).unwrap().family();
    // another model: the same node, its wires and words as they were
    set(&mut app, c.enc, "prompt", json!("a lighthouse"));
    for (dit, family, first) in [("z_image_turbo_bf16.safetensors", "zimage", Some("image_1")), ("krea2_turbo_bf16.safetensors", "krea", Some("image_1")), ("moss_image_sft_int8_convrot.safetensors", "moss", Some("image_1"))] {
        set_param(&mut app, c.model, "dit", json!(dit));
        refresh_families(&mut app);
        let n = app.graph.node(c.enc).unwrap();
        assert_eq!((fam(&app).as_str(), n.text("prompt")), (family, "a lighthouse".to_owned()));
        let at = port(Op::Encode, "image_1").unwrap();
        assert_eq!(n.shows_input(at).then(|| name_of(n, &def(Op::Encode).inputs[at])), first, "{family}");
        assert_eq!(stops(&mut app, c.enc), None, "{family}");
    }
    // one that makes videos takes the encoder for those, and the other way round
    set_param(&mut app, c.model, "dit", json!("ltx-2.5-22b-dev-transformer-bf16.safetensors"));
    refresh_families(&mut app);
    assert!([(c.enc, "文本编码（LTX-2.5）"), (c.dec, "VAE 解码（视频）")].into_iter().all(|(id, says)| follow::refused(&app, app.graph.node(id).unwrap(), &[]).is_some_and(|w| w.contains(says))));
    set_param(&mut app, c.model, "dit", json!("moss_image_sft_int8_convrot.safetensors"));
    let v = add_chain(&mut app.graph, 0.0, 1800.0, "h3v");
    set_param(&mut app, v.model, "dit", json!("moss_image_sft_int8_convrot.safetensors"));
    refresh_families(&mut app);
    assert!([v.enc, v.dec].into_iter().all(|id| follow::refused(&app, app.graph.node(id).unwrap(), &[]).is_some_and(|w| w.contains("（图像）"))));
    // off its sampler it stays what it was; past a switch it follows
    app.graph.wires.retain(|w| w.from != c.enc);
    refresh_families(&mut app);
    assert_eq!(fam(&app), "moss");
    let switch = app.graph.add(Op::IfElse, 500.0, 0.0);
    app.graph.connect(c.enc, 0, switch, 1).unwrap();
    app.graph.connect(switch, 0, c.smp, smp::pos()).unwrap();
    set_param(&mut app, c.model, "dit", json!("z_image_turbo_bf16.safetensors"));
    refresh_families(&mut app);
    assert_eq!(fam(&app), "zimage");
    // two samplers of two kinds of model
    let k = add_chain(&mut app.graph, 0.0, 900.0, "krea");
    refresh_families(&mut app);
    app.graph.connect(c.enc, 0, k.smp, smp::pos()).unwrap();
    refresh_families(&mut app);
    assert!(stops(&mut app, c.enc).unwrap().contains("两种模型"));
    // a new one, wired to nothing: what every model has, and one picture
    let new = app.graph.add(Op::Encode, 0.0, 2000.0);
    refresh_families(&mut app);
    assert_eq!(shown_parts(&app, new), (vec!["文本编码器", "VAE", "image_1"], vec!["正面条件", "负面条件"], vec!["prompt", "negative"]));
    let te = app.graph.add(Op::LoadTe, -400.0, 2000.0);
    app.graph.connect(te, 0, new, 0).unwrap();
    assert!(stops(&mut app, new).unwrap().contains("还不知道是给哪个模型的"));
}

/// Logic, If / Else, Switch, and what they are asked with.
#[test]
fn only_the_chosen_side_runs() {
    let mut app = demo_app();
    let g = &mut app.graph;
    let (yes, no, flag) = (g.add(Op::TextBox, 0.0, 0.0), g.add(Op::Formula, 0.0, 300.0), g.add(Op::Logic, 0.0, 600.0));
    let (choose, third, out, out2) = (g.add(Op::IfElse, 400.0, 0.0), g.add(Op::Branch, 400.0, 300.0), g.add(Op::Preview, 800.0, 0.0), g.add(Op::Preview, 800.0, 300.0));
    // (what fails if it is run)
    shapes::write(g, yes, "yes");
    shapes::write(g, no, "1 / 0");
    let on = g.add(Op::Boolean, -400.0, 600.0);
    for (from, to, port) in [(yes, choose, 0), (no, choose, 1), (on, flag, 0), (flag, choose, widget_input(Op::IfElse, "condition").unwrap()), (choose, out, 0), (no, third, 0), (yes, third, 2), (third, out2, 0)] {
        g.connect(from, 0, to, port).unwrap();
    }
    assert_eq!(def(Op::IfElse).inputs[..2].iter().map(|s| s.name).collect::<Vec<_>>(), ["为真时", "为假时"]);
    // (what is not there is not asked for: 非 takes one thing)
    refresh_families(&mut app);
    let inputs = |app: &App| (0..more::GROW).filter(|i| app.graph.node(flag).unwrap().shows_input(*i)).count();
    assert_eq!(inputs(&app), 2);
    set(&mut app, flag, "op", json!("非"));
    refresh_families(&mut app);
    assert_eq!(inputs(&app), 1);
    set(&mut app, third, "index", json!(3.0));
    enqueue(&mut app, None, None, 1);
    settle(&mut app);
    assert!(app.graph.done.first().is_some_and(|d| d.ok), "{:?}", app.graph.note);
    assert_eq!((app.graph.node(out).unwrap().texts.clone(), app.graph.node(out2).unwrap().texts.clone()), (vec!["yes".to_owned()], vec!["yes".to_owned()]));
    assert_eq!(state(&app, no), State::Idle);
    set(&mut app, third, "index", json!(2.0));
    enqueue(&mut app, None, None, 1);
    settle(&mut app);
    assert!(app.graph.note.as_ref().is_some_and(|n| n.contains("选中的「输入2」没接")), "{:?}", app.graph.note);
    set(&mut app, on, "value", json!(true));
    set(&mut app, third, "index", json!(3.0));
    enqueue(&mut app, None, None, 1);
    settle(&mut app);
    assert!(app.graph.note.as_ref().is_some_and(|n| n.contains("除数是 0")), "{:?}", app.graph.note);
    // each of Logic's
    let bools = |v: &[bool]| Some(Data::Bool(v.to_vec()));
    let ins = vec![bools(&[true, true, false, false]), bools(&[true, false]), Some(Data::Text(vec!["x".into()]))];
    let logic = |op: &str| local_outs(Op::Logic, &[("op", json!(op))], ins.clone()).unwrap()[0].as_ref().unwrap().words().join(" ");
    assert_eq!(["与", "或", "异或", "非"].map(logic), ["true false false false", "true true true true", "true false false true", "false false false false"]);
    assert!(local_outs(Op::Logic, &[], vec![]).is_err());
}

/// A number stands as it is written, and its arrows move the last place of it.
#[test]
fn a_number_moves_by_how_it_is_written() {
    let w = def(Op::Number).widgets[0];
    let shown = |x: f64| shown_value(&w, Some(&json!(x)));
    assert_eq!([0.0, 512.0, 0.35, -2.5, 0.00001, 1e6].map(shown), ["0", "512", "0.35", "-2.5", "0.00001", "1000000"]);
    let by = |x: f64, steps: f64| stepped(&w, Some(&json!(x)), steps).as_f64().unwrap();
    assert_eq!([by(512.0, 1.0), by(0.0, -3.0), by(0.35, 1.0), by(0.39, 1.0), by(0.4, 1.0), by(1.005, -2.0), by(-2.5, 1.0)], [513.0, -3.0, 0.36, 0.4, 0.41, 1.003, -2.49]);
    assert_eq!(by(NUM_MAX, 1.0), NUM_MAX);
    assert_eq!(typed(&w, "0.1234567"), Some(json!(0.1234567)));
}
