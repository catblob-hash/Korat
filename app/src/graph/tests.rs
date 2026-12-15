use std::sync::atomic::{AtomicU32, Ordering};

use super::file::Chain;
use super::*;

static NEXT_DIR: AtomicU32 = AtomicU32::new(0);

/// Where a local run in a test writes (Save's outputs, Preview's temp).
fn dirs(what: &str) -> local::Dirs {
    let d = temp_dir(what);
    local::Dirs { outputs: d.join("output"), temp: d.join("temp"), inputs: d.join("input") }
}

fn temp_dir(what: &str) -> PathBuf {
    let n = NEXT_DIR.fetch_add(1, Ordering::SeqCst);
    let dir = std::env::temp_dir().join(format!("korat-{what}-{}-{n}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

/// An app as the demo scenes have it: made-up model families and files, made-up jobs, one tab.
fn demo_app() -> App {
    let mut app = App::new(temp_dir("graph-test"), Arc::new(|| {}));
    app.demo = true;
    app.conn.info = crate::demo::info();
    app.conn.models = crate::demo::machine_models_for_tests();
    app.graph = Graph::new(1, 1);
    app
}

/// Lets the queues' threads finish (every tab's).
fn settle(app: &mut App) {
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

fn state(app: &App, id: u64) -> State {
    app.graph.node(id).unwrap().state.clone()
}

fn picture(app: &mut App, id: u64, w: u32, h: u32, hue: f32) {
    let bytes = Arc::new(crate::demo::synthetic(w, h, hue));
    app.graph.node_mut(id).unwrap().images.push(Loaded { input: InImage { name: "p.png".into(), bytes, natural: (w, h), pic: None }, file: "p.png".into(), mask: None });
}

fn out_list(app: &App, id: u64, o: usize) -> Vec<Px> {
    match app.graph.node(id).unwrap().outs.get(o).cloned().flatten() {
        Some(Data::Image(p) | Data::Mask(p)) => p,
        other => panic!("no pictures: {other:?}"),
    }
}

/// A chain of a family, its decoder into a Preview.
fn chain_out(g: &mut Graph, x: f32, y: f32, family: &str) -> (Chain, u64) {
    let c = add_chain(g, x, y, family);
    let out = g.add(Op::Preview, x + 1440.0, y);
    g.connect(c.dec, 0, out, 0).unwrap();
    (c, out)
}

fn set(app: &mut App, id: u64, key: &str, v: Value) {
    app.graph.node_mut(id).unwrap().params.insert(key.into(), v);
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
    let out = local::run_local(op, &all, &ins, local::Own::default(), &dirs("local")).unwrap();
    match out.outs.into_iter().next().flatten() {
        Some(Data::Image(v) | Data::Mask(v)) => v,
        other => panic!("{other:?}"),
    }
}

/// What a node that asks the backend sent in the last run: its piece of the backend's graph, from what its inputs
/// handed on then, as `/studio/prompt` takes it (and the node's id in it).
fn sent(app: &App, id: u64) -> (String, Value) {
    let g = &app.graph;
    let n = g.node(id).unwrap();
    let ins: Vec<Option<Data>> = (0..def(n.op).inputs.len()).map(|p| g.input_of(id, p).and_then(|(f, o)| g.node(f).and_then(|f| f.outs.get(o).cloned().flatten()))).collect();
    let (nid, nodes) = remote::build(n.op, &n.params, &n.layout, &ins).unwrap();
    let req = remote::request(&nodes, &run::asked_outputs(n.op, &nid), run::step_preview(n.op, &n.params)).unwrap();
    (nid, req)
}

/// The backend's node a link names: its id and the node.
fn linked<'a>(req: &'a Value, link: &Value) -> (String, &'a Value) {
    let id = link[0].as_str().unwrap_or_else(|| panic!("not a link: {link}")).to_owned();
    let n = &req["nodes"][&id];
    assert!(n.is_object(), "{id} is not in the request");
    (id, n)
}

/// A chain run in the demo (made-up pictures), then what its decoder sent.
fn run_and_send(app: &mut App, dec: u64) -> (String, Value) {
    enqueue(app, None, None, 1);
    settle(app);
    assert!(app.graph.done.first().is_some_and(|d| d.ok), "{:?}", app.graph.note);
    sent(app, dec)
}

#[test]
fn every_kind_has_a_unique_key_and_sane_widgets() {
    let mut keys = HashSet::new();
    let fams: Vec<&str> = FAMILIES.iter().map(|(k, _)| *k).collect();
    for d in defs() {
        assert!(keys.insert(d.key), "{}", d.key);
        assert!(d.cat.is_empty() || CATEGORIES.contains(&d.cat), "{}", d.cat);
        assert_eq!(op_of(d.key), Some(d.op));
        let mut wk = HashSet::new();
        for w in &d.widgets {
            assert!(wk.insert(w.key()), "{} {}", d.key, w.key());
        }
        for (w, follows, values) in &d.when {
            assert!(wk.contains(w) && (wk.contains(follows) || *follows == FAM_KEY), "{} {w} {follows}", d.key);
            if *follows == FAM_KEY {
                assert!(values.iter().all(|v| v.is_empty() || fams.contains(v)), "{} {w}: {values:?}", d.key);
                // (Empty Latent's duration is a video's only: not shown while it is not known to make one)
                assert!(values.contains(&"") || (d.key, *w) == ("empty-latent", "seconds"), "{} {w}: shows while the family is not known", d.key);
            }
        }
        for (w, slots) in &d.wired {
            assert!(wk.contains(w) && slots.iter().all(|s| *s < d.inputs.len()), "{} {w}", d.key);
        }
        for s in d.inputs.iter().chain(&d.outputs) {
            assert!(s.fams.iter().all(|f| fams.contains(f)), "{} {}", d.key, s.name);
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
    // one encoder per family that samples, one node per family the engine runs whole
    for (f, _) in FAMILIES {
        let enc = encoder_of(f);
        let whole = whole_of(f);
        assert!(enc.is_some() != whole.is_some(), "{f}");
        // (H3 audio-video takes H3's encoder: the same text encoder)
        assert_eq!(op_family(enc.or(whole).unwrap()), if *f == "h3v" { "h3" } else { *f });
    }
    assert_eq!(defs().iter().filter(|d| d.cat.is_empty()).count(), 3, "the old encoder, decoder and H3 音视频, for reading old files");
    assert_eq!(defs().len(), 19 + 31 + 16 + 14 + 35 + 17);
    // every number, text, switch and fixed list of choices takes a wire, as its node's last inputs (the numbers', the
    // texts', the switches', the choices'), unless the node has an input of its own for it; nothing else is a
    // number's input
    for d in defs() {
        let own = |k: &&str| !d.inputs.iter().any(|s| s.widget == Some(*k) && !s.socket);
        let numbers = d.widgets.iter().filter(|w| matches!(w, W::Int { .. } | W::Float { .. })).map(W::key);
        let texts = d.widgets.iter().filter(|w| matches!(w, W::Text { .. })).map(W::key).filter(own);
        let flags = d.widgets.iter().filter(|w| matches!(w, W::Toggle { .. }) && w.key() != STEP_PREVIEW).map(W::key).filter(own);
        let choices = d.widgets.iter().filter(|w| matches!(w, W::Combo { src: Src::Fixed(_) | Src::Samplers | Src::Schedulers, .. }) && w.key() != "accel").map(W::key).filter(own);
        let sockets: Vec<&str> = d.inputs.iter().filter(|s| s.socket).map(|s| s.widget.unwrap()).collect();
        assert_eq!(sockets, numbers.chain(texts).chain(flags).chain(choices).collect::<Vec<_>>(), "{}", d.key);
        assert!(d.inputs.iter().filter(|s| s.ty == Ty::Number).all(|s| s.socket || d.cat == "数值"), "{}", d.key);
        assert!(d.inputs.iter().filter(|s| s.socket).all(|s| matches!(s.ty, Ty::Number | Ty::Text | Ty::Bool)), "{}", d.key);
        assert!(d.inputs.iter().skip_while(|s| !s.socket).all(|s| s.socket), "{}: the sockets come last", d.key);
        assert!(d.inputs.len() <= 64, "{}: one bit a wired input", d.key);
    }
    // no control node: colour and depth maps are pictures into the MOSS-Image encoder
    let names: Vec<&str> = def(Op::EncodeMoss).inputs.iter().filter(|s| !s.socket).map(|s| s.name).collect();
    assert_eq!(names, ["文本编码器", "VAE", "image_1", "image_2", "image_3", "image_4", "image_5", "颜色图", "深度图", "提示词", "负面提示词"]);
    assert!(defs().iter().all(|d| !d.key.contains("control")));
}

#[test]
fn wires_join_equal_types_only_and_never_loop() {
    let mut g = Graph::default();
    let load = g.add(Op::LoadImage, 0.0, 0.0);
    let c = add_chain(&mut g, 400.0, 0.0, "moss");
    let image_1 = port(Op::EncodeMoss, "image_1").unwrap();
    assert!(g.connect(load, 1, c.enc, image_1).is_err(), "a mask onto a picture input");
    g.connect(load, 0, c.enc, image_1).unwrap();
    let lm = g.add(Op::LatentMask, 700.0, 400.0);
    g.connect(load, 1, lm, lmask::MASK).unwrap();
    assert!(g.connect(load, 0, lm, lmask::LATENT).is_err(), "a picture onto a latent");
    assert!(g.connect(c.lat, 0, c.smp, smp::POS).is_err(), "a latent onto a condition");
    assert!(g.connect(c.te, 0, c.enc, port(Op::EncodeMoss, "vae").unwrap()).is_err(), "a text encoder onto a VAE");
    let t = g.add(Op::Text, 0.0, 400.0);
    g.connect(t, 0, c.enc, port(Op::EncodeMoss, "prompt").unwrap()).unwrap();
    g.connect(t, 0, c.enc, port(Op::EncodeMoss, "negative").unwrap()).unwrap();
    assert!(g.connect(c.dec, 0, c.enc, image_1 + 1).is_err(), "a loop");
    // a sampled latent into another sampler (second pass)
    let smp2 = g.add(Op::Sample, 1100.0, 400.0);
    g.connect(c.smp, 0, smp2, smp::LATENT).unwrap();
    assert!(g.connect(smp2, 0, c.smp, smp::LATENT).is_err(), "a loop");
    let out = g.add(Op::Preview, 1800.0, 0.0);
    g.connect(c.dec, 0, out, 0).unwrap();
    // (Preview takes anything, on its one input)
    assert_eq!(g.input_for(out, Ty::Mask), Some(0));
    assert_eq!(g.input_for(out, Ty::Text), Some(0));
    let t2 = g.add(Op::Text, 1500.0, 300.0);
    g.connect(t2, 0, out, 0).unwrap();
    assert_eq!(g.input_of(out, 0), Some((t2, 0)), "a new wire replaces the old");
    assert_eq!(g.input_for(c.enc, Ty::Image), Some(image_1 + 1), "the next picture");
    assert_eq!(g.wires.iter().filter(|w| w.to == c.smp).count(), 4, "model, both conditions, latent");
}

#[test]
fn a_run_makes_only_what_leads_to_an_output() {
    let mut g = Graph::default();
    let load = g.add(Op::LoadImage, 0.0, 0.0);
    let adj = g.add(Op::Adjust, 300.0, 0.0);
    let out = g.add(Op::Preview, 600.0, 0.0);
    let stray = g.add(Op::Scale, 300.0, 300.0);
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
    assert_eq!(lr.h, WIDGET_H * 2.0 + WIDGET_GAP, "a row per LoRA and one to add");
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
    // the encoder's prompt box: its input's dot left of it, by its middle, none to press while nothing is wired; wired,
    // the box is one row, as wide as before, the dot by it
    let e = app.graph.add(Op::EncodeMoss, 600.0, 400.0);
    let prompt = port(Op::EncodeMoss, "prompt").unwrap();
    let gm = geom(app.graph.node(e).unwrap());
    let (pi, pr) = gm.widgets.iter().find(|(i, _)| def(Op::EncodeMoss).widgets[*i].key() == "prompt").copied().unwrap();
    let (dx, dy) = gm.inputs[prompt];
    assert!(dx + 5.0 <= pr.x && dx > gm.x && (dy - (pr.y + pr.h * 0.5)).abs() < 0.01, "the dot left of the box, by its middle");
    assert!(pr.h > WIDGET_H * 2.0);
    assert!(app.graph.node(e).unwrap().idle_socket(prompt));
    assert_ne!(app.graph.hit(dx, dy, 8.0), Hit::Input(e, prompt));
    let t = app.graph.add(Op::Text, 0.0, 400.0);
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
    let mut g = Graph::default();
    let shown = |g: &Graph, id: u64| geom(g.node(id).unwrap()).widgets.iter().map(|(i, _)| def(g.node(id).unwrap().op).widgets[*i].key()).collect::<Vec<_>>();
    let a = g.add(Op::Scale, 0.0, 0.0);
    assert_eq!(shown(&g, a), ["method", "width", "height", "crop"]);
    let b = g.add(Op::Pad, 0.0, 300.0);
    assert_eq!(shown(&g, b), ["left", "top", "right", "bottom", "feathering"]);
    let c = g.add(Op::Preview, 0.0, 600.0);
    assert!(shown(&g, c).is_empty());
    let d = g.add(Op::Save, 0.0, 900.0);
    assert_eq!(shown(&g, d), ["prefix"]);
    let e = g.add(Op::LoadImage, 0.0, 1200.0);
    assert_eq!(shown(&g, e), ["image", "upload"]);
    let f = g.add(Op::VideoFrames, 0.0, 1500.0);
    assert_eq!(shown(&g, f), ["start", "every", "max"]);
}

/// The slots and widgets a node shows.
fn shown_parts(app: &App, id: u64) -> (Vec<&'static str>, Vec<&'static str>, Vec<&'static str>) {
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
    assert_eq!(ins, ["文本编码器", "VAE", "image_1", "颜色图", "深度图"]);
    assert_eq!(outs, ["正条件", "负条件"]);
    assert_eq!(ws, ["prompt", "negative", "layout"]);
    // a picture wired: the next one's dot, and the edit format; a colour map wired: the control's strength and range
    let load = app.graph.add(Op::LoadImage, -400.0, 0.0);
    app.graph.connect(load, 0, c.enc, port(Op::EncodeMoss, "image_1").unwrap()).unwrap();
    app.graph.connect(load, 0, c.enc, port(Op::EncodeMoss, "color").unwrap()).unwrap();
    refresh_families(&mut app);
    let (ins, _, ws) = shown_parts(&app, c.enc);
    assert_eq!(ins, ["文本编码器", "VAE", "image_1", "image_2", "颜色图", "深度图"]);
    assert_eq!(ws, ["prompt", "negative", "edit_format", "layout", "control_strength", "control_start", "control_end"]);
    let (ins, _, ws) = shown_parts(&app, c.smp);
    assert_eq!(ins, ["模型", "正条件", "负条件", "Latent"]);
    assert!(ws.contains(&"cfg") && ws.contains(&"steps") && ws.contains(&"sampler"));
    // Krea 2: text only
    let k = add_chain(&mut app.graph, 0.0, 900.0, "krea");
    refresh_families(&mut app);
    assert_eq!(app.graph.node(k.model).unwrap().text("dit"), "krea2_turbo_int8_convrot.safetensors");
    let (ins, outs, _) = shown_parts(&app, k.enc);
    assert_eq!((ins, outs), (vec!["文本编码器"], vec!["正条件", "负条件"]));
    assert!(app.graph.input_of(k.enc, 0) == Some((k.te, 0)) && app.graph.wires.iter().all(|w| !(w.from == k.vae && w.to == k.enc)), "no VAE into it");
    // Ideogram: no negative, no CFG
    let i = add_chain(&mut app.graph, 0.0, 1800.0, "ideogram");
    refresh_families(&mut app);
    let (ins, outs, ws) = shown_parts(&app, i.enc);
    assert_eq!((ins, outs, ws), (vec!["文本编码器", "VAE", "image_1"], vec!["正条件"], vec!["prompt"]));
    let (ins, _, ws) = shown_parts(&app, i.smp);
    assert_eq!(ins, ["模型", "正条件", "Latent"]);
    assert!(!ws.contains(&"cfg") && ws.contains(&"steps"));
    // the sampler follows its model: another family's model in the loader, that family's widgets
    set_param(&mut app, i.model, "dit", json!("krea2_turbo_bf16.safetensors"));
    refresh_families(&mut app);
    assert_eq!(app.graph.node(i.smp).unwrap().family(), "krea");
    assert!(shown_parts(&app, i.smp).2.contains(&"cfg"));
    // MiniMax H3 Audio-Video and Vidu S3: one node each, the models wired in
    let v = app.graph.add(Op::VideoVidu, 0.0, 2700.0);
    let (ins, outs, ws) = shown_parts(&app, v);
    assert_eq!(ins, ["模型", "精修模型", "文本编码器", "VAE", "音频 VAE", "语音编码器", "轻量解码 VAE", "image_1", "视频", "音频"]);
    assert_eq!((outs, ws), (vec!["视频"], vec!["prompt", "whole", "preset", "seed"]), "时长 only when not the whole speech");
    app.graph.node_mut(v).unwrap().params.insert("whole".into(), json!(false));
    assert_eq!(shown_parts(&app, v).2, vec!["prompt", "whole", "seconds", "preset", "seed"]);
    let m = app.graph.add(Op::LoadModel, -400.0, 2700.0);
    app.graph.connect(m, 0, v, 0).unwrap();
    refresh_families(&mut app);
    assert_eq!(app.graph.node(m).unwrap().text("dit"), "vidu_s3_avatar_mini_int8.safetensors", "an empty loader: the family's first");
    let te = app.graph.add(Op::LoadTe, -400.0, 2900.0);
    app.graph.connect(te, 0, v, port(Op::VideoVidu, "te").unwrap()).unwrap();
    refresh_families(&mut app);
    assert_eq!(choices(&app, Src::Te, app.graph.node(te).unwrap()), vec![String::new(), "t5gemma_vidu.safetensors".to_owned()]);
}

#[test]
fn a_chain_becomes_the_backends_graph() {
    let mut app = demo_app();
    let (c, out) = chain_out(&mut app.graph, 0.0, 0.0, "moss");
    let words = app.graph.add(Op::Text, -400.0, 0.0);
    app.graph.connect(words, 0, c.enc, port(Op::EncodeMoss, "prompt").unwrap()).unwrap();
    set(&mut app, words, "text", json!("hills"));
    set(&mut app, c.enc, "prompt", json!("not sent: a text is wired"));
    set(&mut app, c.enc, "negative", json!("blurry"));
    set(&mut app, c.model, "loras", json!([["moss_ink_wash_style.safetensors", 0.8], ["", 1.0]]));
    set(&mut app, c.model, "precision", json!({"dit.w": "fp8"}));
    set(&mut app, c.lat, "width", json!(768.0));
    set(&mut app, c.smp, "seed", json!(5.0));
    set(&mut app, c.lat, "batch_size", json!(2.0));
    set(&mut app, c.smp, "steps", json!(8.0));
    refresh_families(&mut app);
    let (dec, req) = run_and_send(&mut app, c.dec);
    assert_eq!(app.graph.node(c.dec).unwrap().shown.len(), 2, "批量 2");
    assert_eq!(app.graph.node(out).unwrap().shown.len(), 2);
    assert_eq!(req["outputs"], json!([[dec, 0], [dec, 1]]), "pictures, or a video");
    assert_eq!(req["preview"], json!(true));
    let d = &req["nodes"][&dec];
    assert_eq!(d["type"], "vae-decode");
    let (_, s) = linked(&req, &d["inputs"]["latent"]);
    let (_, vae) = linked(&req, &d["inputs"]["vae"]);
    assert_eq!((vae["type"].as_str(), vae["inputs"]["vae"].as_str()), (Some("load-vae"), None), "no VAE chosen: the backend's");
    assert_eq!(s["type"], "sample");
    assert_eq!((s["inputs"]["seed"].clone(), s["inputs"]["steps"].clone()), (json!(5), json!(8.0)));
    assert!(s["inputs"].get("control").is_none() && s["inputs"].get("count").is_none(), "the seed's dice is this machine's; how many is the latent's");
    let (_, m) = linked(&req, &s["inputs"]["model"]);
    assert_eq!(m["inputs"], json!({"dit": "moss_image_sft_int8_convrot.safetensors", "loras": [["moss_ink_wash_style.safetensors", 0.8]], "precision": {"dit.w": "fp8"}, "accel": {"preset": "off"}}), "有损加速 关, as shown");
    let (_, l) = linked(&req, &s["inputs"]["latent"]);
    assert_eq!((l["type"].as_str(), l["inputs"]["width"].clone(), l["inputs"]["batch_size"].clone()), (Some("empty-latent"), json!(768.0), json!(2.0)));
    let (pid, pos) = linked(&req, &s["inputs"]["positive"]);
    let (nid, _) = linked(&req, &s["inputs"]["negative"]);
    assert_eq!((pid.clone(), s["inputs"]["positive"][1].clone(), s["inputs"]["negative"][1].clone()), (nid, json!(0), json!(1)), "one encoder, both outputs");
    assert_eq!(pos["type"], "encode-moss");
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
    app.graph.connect(model2, 0, smp2, smp::MODEL).unwrap();
    app.graph.connect(c.enc, 0, smp2, smp::POS).unwrap();
    app.graph.connect(c.enc, 1, smp2, smp::NEG).unwrap();
    app.graph.connect(c.smp, 0, smp2, smp::LATENT).unwrap();
    app.graph.connect(smp2, 0, c.dec, dec::LATENT).unwrap();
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
    g.connect(load, 0, venc, venc::IMAGE).unwrap();
    g.connect(c.vae, 0, venc, venc::VAE).unwrap();
    g.connect(venc, 0, lm, lmask::LATENT).unwrap();
    g.connect(mask, 0, lm, lmask::MASK).unwrap();
    g.connect(lm, 0, c.smp, smp::LATENT).unwrap();
    g.connect(load, 0, c.enc, port(Op::EncodeMoss, "color").unwrap()).unwrap();
    g.node_mut(mask).unwrap().params.extend(params(&[("value", json!(1.0)), ("width", json!(64.0)), ("height", json!(48.0))]));
    g.node_mut(c.enc).unwrap().params.insert("control_strength".into(), json!(0.7));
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
    assert_eq!(e["inputs"]["control_strength"], json!(0.7));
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
    assert_eq!((n["type"].as_str(), n["inputs"]["scale"].clone(), n["inputs"]["seed"].clone()), (Some("upscale-ksr"), json!("4"), json!(3)));
    assert_eq!(linked(&req, &n["inputs"]["model"]).1["inputs"]["dit"], "Kandinsky-ImageSR-2.0-INT8-ConvRot.safetensors");
    assert_eq!(app.graph.node(out).unwrap().shown.len(), 1);
    assert_eq!(out_list(&app, up, 0)[0].w, 80, "the demo's made-up upscale");
}

#[test]
fn text_generation_streams_into_what_it_feeds_and_hands_on_both_texts() {
    let mut app = demo_app();
    let te = app.graph.add(Op::LoadTe, 0.0, 0.0);
    let tg = app.graph.add(Op::TextGen, 400.0, 0.0);
    let (think, reply) = (app.graph.add(Op::Preview, 800.0, 0.0), app.graph.add(Op::Preview, 800.0, 400.0));
    let up = app.graph.add(Op::Text, 800.0, 800.0);
    app.graph.connect(te, 0, tg, port(Op::TextGen, "te").unwrap()).unwrap();
    app.graph.connect(tg, 0, think, 0).unwrap();
    app.graph.connect(tg, 1, reply, 0).unwrap();
    app.graph.connect(tg, 1, up, 0).unwrap();
    let last = app.graph.add(Op::Preview, 1200.0, 800.0);
    app.graph.connect(up, 0, last, 0).unwrap();
    // (its loader lists the language models: the folders korat-llm runs, then the files with their lm_head)
    assert_eq!(choices(&app, Src::Te, app.graph.node(te).unwrap()), ["", "Qwen4-35B-A3B", "Qwen3.5-9B", "qwen3vl_8b_int8_convrot.safetensors", "qwen3.5_9b_bf16.safetensors"]);
    assert_eq!(choice_hint(&app, Src::Te, "Qwen4-35B-A3B").as_deref(), Some("qwen4_moe · korat-llm store"));
    set(&mut app, tg, "prompt", json!("a cat"));
    set(&mut app, tg, "seed", json!(5.0));
    set(&mut app, tg, "control", json!("固定"));
    let (id, req) = run_and_send(&mut app, tg);
    let n = &req["nodes"][&id];
    assert_eq!((n["type"].as_str(), n["inputs"]["prompt"].as_str(), n["inputs"]["thinking"].clone(), n["inputs"]["seed"].clone()), (Some("text-gen"), Some("a cat"), json!(true), json!(5)));
    assert_eq!(linked(&req, &n["inputs"]["te"]).1["type"], "load-te");
    assert!(n["inputs"].get("precision").is_none() && n["inputs"].get("llm").is_none(), "nothing set: korat-llm's defaults");
    // (its korat-llm precision and speed-ups go with it; unset ones stay out)
    let mut app2 = demo_app();
    let te2 = app2.graph.add(Op::LoadTe, 0.0, 0.0);
    let tg2 = app2.graph.add(Op::TextGen, 400.0, 0.0);
    app2.graph.connect(te2, 0, tg2, port(Op::TextGen, "te").unwrap()).unwrap();
    set(&mut app2, tg2, "prompt", json!("a dog"));
    set(&mut app2, tg2, "precision", json!({"experts.w": "fp8", "experts.a": "fp8"}));
    set(&mut app2, tg2, "llm", json!({"lossy": ["moe-bf16"], "slots": 8}));
    assert!(super::has_advanced(app2.graph.node(tg2).unwrap()));
    let (id2, req2) = run_and_send(&mut app2, tg2);
    let n2 = &req2["nodes"][&id2];
    assert_eq!((n2["inputs"]["precision"].clone(), n2["inputs"]["llm"].clone()), (json!({"experts.w": "fp8", "experts.a": "fp8"}), json!({"lossy": ["moe-bf16"], "slots": 8})));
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

#[test]
fn step_preview_is_how_the_decoder_follows_its_request() {
    let mut app = demo_app();
    let (c, _) = chain_out(&mut app.graph, 0.0, 0.0, "moss");
    refresh_families(&mut app);
    let dp = |app: &App| app.graph.node(c.dec).unwrap().params.clone();
    assert_eq!(dp(&app)[STEP_PREVIEW], json!(true), "on: as before");
    assert!(def(Op::VaeDecode).shows(STEP_PREVIEW, &dp(&app)));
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
    set(&mut app, c.dec, FAM_KEY, json!("h3v"));
    assert!(!def(Op::VaeDecode).shows(STEP_PREVIEW, &dp(&app)));
    // (the other nodes that ask the backend always show theirs)
    assert!(run::step_preview(Op::Upscale, &params(&[(STEP_PREVIEW, json!(false))])));
}

#[test]
fn pictures_flow_through_local_nodes_into_a_generation() {
    let mut app = demo_app();
    let g = &mut app.graph;
    let load = g.add(Op::LoadImage, 0.0, 0.0);
    let size = g.add(Op::ScaleBy, 300.0, 0.0);
    let mask = g.add(Op::MaskAdjust, 300.0, 300.0);
    let (c, out) = chain_out(g, 600.0, 0.0, "moss");
    let venc = g.add(Op::VaeEncode, 900.0, 400.0);
    let lm = g.add(Op::LatentMask, 900.0, 600.0);
    g.connect(load, 0, size, 0).unwrap();
    g.connect(load, 1, size, 1).unwrap();
    g.connect(size, 1, mask, 0).unwrap();
    g.connect(size, 0, venc, venc::IMAGE).unwrap();
    g.connect(c.vae, 0, venc, venc::VAE).unwrap();
    g.connect(venc, 0, lm, lmask::LATENT).unwrap();
    g.connect(mask, 0, lm, lmask::MASK).unwrap();
    g.connect(lm, 0, c.smp, smp::LATENT).unwrap();
    g.node_mut(size).unwrap().params.insert("scale_by".into(), json!(0.5));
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
    app.graph.node_mut(load).unwrap().images.push(Loaded { input: InImage { name: "a.png".into(), bytes, natural: (64, 48), pic: None }, file: "a.png".into(), mask: None });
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
    assert_eq!(app.graph.node(c.dec).unwrap().shown.len(), 1);
    assert_eq!(app.graph.node(out).unwrap().shown.len(), 1, "the preview shows it");
    // the decoder's request carries the scaled picture and the mask
    let (_, req) = sent(&app, c.dec);
    let pics: Vec<&Value> = req["nodes"].as_object().unwrap().values().filter(|n| n["type"] == "image").collect();
    assert_eq!(pics.len(), 2);

    // the scale changes: it and what follows are made again, the picture is kept
    app.graph.node_mut(size).unwrap().params.insert("scale_by".into(), json!(0.25));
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
    app.graph.node_mut(load).unwrap().images[0].mask = Some(jobs::new_mask(64, 48, painted));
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
    let o = local(Op::Scale, &[("width", json!(4.0)), ("height", json!(4.0)), ("crop", json!(true))], vec![img(&red), None]);
    assert_eq!((o[0].w, o[0].h), (4, 4));
    let o = local(Op::ScaleSide, &[("side", json!(16.0))], vec![img(&red), None]);
    assert_eq!((o[0].w, o[0].h), (16, 8));
    let o = local(Op::Crop, &[("width", json!(2.0)), ("height", json!(2.0)), ("x", json!(1.0)), ("y", json!(1.0))], vec![img(&red), None]);
    assert_eq!((o[0].w, o[0].h), (2, 2));
    let out = local::run_local(Op::Pad, &params(&[("left", json!(2.0)), ("top", json!(0.0)), ("right", json!(0.0)), ("bottom", json!(0.0)), ("feathering", json!(0.0))]), &[img(&red), None], local::Own::default(), &dirs("pad")).unwrap();
    let (Some(Data::Image(i)), Some(Data::Mask(m))) = (&out.outs[0], &out.outs[1]) else { panic!() };
    assert_eq!((i[0].w, m[0].px[0], m[0].px[3]), (10, 255, 0), "the new border is masked");
    // Blend and Composite
    let o = local(Op::Blend, &[("factor", json!(1.0)), ("blend_mode", json!("正常"))], vec![img(&red), img(&blue), None]);
    assert_eq!((o[0].w, o[0].px[2]), (8, 200), "the base's size, the top's colour");
    let o = local(Op::Composite, &[("x", json!(4.0)), ("y", json!(0.0))], vec![img(&red), img(&blue), None]);
    assert_eq!((o[0].px[0], o[0].px[4 * 4]), (200, 10), "the top pasted at x 4");
    // masks
    let o = local(Op::ImageToMask, &[("channel", json!("红"))], vec![img(&red)]);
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
    let e = local::run_local(Op::LoadImage, &Params::new(), &[], local::Own::default(), &dirs("load")).err().unwrap();
    assert!(e.contains("上传"), "{e}");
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
    assert_eq!(choices(&app, Src::Inputs("image"), app.graph.node(load).unwrap()), ["a.png", "b.png"], "pictures only, not the masks");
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
    app.graph.node_mut(load).unwrap().images[0].mask = Some(jobs::new_mask(20, 10, vec![255; 200]));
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
    assert_eq!(app.graph.node(b.dec).unwrap().shown.len(), 3, "tab 2 made its three");
    assert_eq!(app.parked[&1].node(a.dec).unwrap().shown.len(), 1, "tab 1 made its one, in tab 1");
    assert_eq!(app.parked[&1].done.len(), 1);
    assert_eq!(app.graph.done.len(), 1);
}

#[test]
fn acceleration_on_the_model_loader_reaches_the_request() {
    let mut app = demo_app();
    let (c, _) = chain_out(&mut app.graph, 0.0, 0.0, "moss");
    set(&mut app, c.enc, "prompt", json!("a hut"));
    set(&mut app, c.smp, "steps", json!(10.0));
    let id = c.model;
    set(&mut app, id, "dit", json!("moss_image_sft_int8_convrot.safetensors"));
    set(&mut app, id, "accel", json!("中"));
    set(&mut app, id, "cache.threshold", json!(0.1));
    set(&mut app, id, "cfg.end", json!(0.5));
    refresh_families(&mut app);
    assert_eq!(node_blocks(&app, id), 42);
    assert_eq!(node_steps(&app, id), 10, "the sampler's steps");
    let eff = node_accel(&app, id);
    assert_eq!(crate::accel::blocks_of(&eff["cache"], 42).iter().filter(|v| **v == 0.1).count(), 38);
    assert_eq!(crate::accel::cfg_plan(&eff["cfg"], 10), "fffffnnnnn");
    let mut blocks = vec![0.0; 42];
    blocks[5..20].fill(0.15);
    set(&mut app, id, "cache.blocks", json!(blocks));
    assert!(grouped_accel(&app, id)["cache"].get("blocks").is_none());
    assert!(has_advanced(app.graph.node(id).unwrap()));
    let (dec, req) = run_and_send(&mut app, c.dec);
    let (_, s) = linked(&req, &req["nodes"][&dec]["inputs"]["latent"]);
    let (_, m) = linked(&req, &s["inputs"]["model"]);
    let a = &m["inputs"]["accel"];
    assert_eq!(a["preset"], json!("medium"));
    assert_eq!(a["cache"]["blocks"][5], json!(0.15));
    assert_eq!(a["cfg"], json!({"end": 0.5}));
    // Default sends no acceleration at all
    let mut q = Params::new();
    q.insert("accel".into(), json!("默认"));
    assert_eq!(node_spec(&q).accel, Value::Null);
    set(&mut app, id, "accel", json!("默认"));
    for k in ["cache.threshold", "cfg.end", "cache.blocks"] {
        app.graph.node_mut(id).unwrap().params.remove(k);
    }
    let (dec, req) = run_and_send(&mut app, c.dec);
    let (_, s) = linked(&req, &req["nodes"][&dec]["inputs"]["latent"]);
    assert!(linked(&req, &s["inputs"]["model"]).1["inputs"].get("accel").is_none());
}

#[test]
fn pickers_offer_what_the_chain_can_use() {
    let mut app = demo_app();
    let c = add_chain(&mut app.graph, 0.0, 0.0, "moss");
    refresh_families(&mut app);
    // the model loader lists every family's diffusion models and refiners
    let dits = choices(&app, Src::Dit, app.graph.node(c.model).unwrap());
    assert!(dits.contains(&"krea2_turbo_bf16.safetensors".to_owned()) && dits.contains(&"vidu_s3_avatar_refiner.safetensors".to_owned()) && dits.contains(&"Kandinsky-ImageSR-2.0-bf16.safetensors".to_owned()));
    // LoRA files of the loader's family, the control LoRA among them (a colour or depth map needs it)
    let loras = choices(&app, Src::Lora, app.graph.node(c.model).unwrap());
    assert!(loras.contains(&"moss_ink_wash_style.safetensors".to_owned()) && loras.iter().all(|l| l.starts_with("moss_")), "{loras:?}");
    assert!(loras.contains(&"moss_image_color_depth_control.safetensors".to_owned()), "{loras:?}");
    assert_eq!(choices(&app, Src::Te, app.graph.node(c.te).unwrap()), vec![String::new(), "qwen3.5_9b_bf16.safetensors".to_owned()]);
    assert_eq!(choices(&app, Src::Vae, app.graph.node(c.vae).unwrap()), vec![String::new(), "flux2-vae_small.safetensors".to_owned()]);
    // a Krea chain: its LoRAs and its VAE
    let k = add_chain(&mut app.graph, 0.0, 900.0, "krea");
    refresh_families(&mut app);
    assert_eq!(choices(&app, Src::Lora, app.graph.node(k.model).unwrap()), vec!["krea2_darkbrush.safetensors".to_owned()]);
    assert_eq!(choices(&app, Src::Vae, app.graph.node(k.vae).unwrap()), vec![String::new(), "qwen_image_vae.safetensors".to_owned()]);
    // Ideogram decodes with MOSS-Image's FLUX.2 VAE
    let i = add_chain(&mut app.graph, 0.0, 1800.0, "ideogram");
    refresh_families(&mut app);
    assert_eq!(choices(&app, Src::Vae, app.graph.node(i.vae).unwrap()), vec![String::new(), "flux2-vae_small.safetensors".to_owned()]);
    assert_eq!(choice_hint(&app, Src::Dit, "krea2_turbo_bf16.safetensors").as_deref(), Some("Krea 2 · bf16 · 28 块"));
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
    app.conn.models = models;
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
    let lay = app.graph.add(Op::EncodeMoss, 0.0, 400.0);
    open_editor(&mut app, lay, EditorKind::Layout);
    assert!(app.text_of(Page::Layout).layout.is_empty());
    app.text(Page::Layout).layout.push(LayoutBox { caption: "a cup".into(), x1: 0.5, y1: 0.5, ..LayoutBox::default() });
    close_editor(&mut app);
    assert_eq!(app.graph.node(lay).unwrap().layout[0].caption, "a cup");
    assert_eq!(app.text_of(Page::Layout).layout[0].caption, "the page's");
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
    let t = app.graph.add(Op::Scale, 40.0, 800.0);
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
    assert_eq!(back.graph.nodes.iter().filter(|n| n.op == Op::EncodeQwen).count(), 1, "a file of now reads as it is");
    let n = back.graph.node(id).unwrap();
    assert_eq!((n.op, n.num("grow"), n.title.as_str()), (Op::MaskAdjust, Some(-3.0), "收一点"));
    assert_eq!(back.graph.input_of(id, 0), Some((t, 1)));
    assert_eq!(back.graph.zoom, 0.7);
}

#[test]
fn settings_and_graph_of_before_become_the_first_instance() {
    let dir = temp_dir("graph-migrate");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("settings.json"), r#"{"conn": {"mode": "ssh", "ssh_host": "ubuntu", "ssh_port": "8330"}, "page": "text", "graph_open": true, "theme": "dark"}"#).unwrap();
    // version 2: Text to Image (its model input was port 0) → Hires Upscale (its picture was port 1) → Save Image; a Load Model node
    std::fs::write(
        dir.join("graph.json"),
        r#"{"version": 2, "nodes": [
            {"id": 1, "op": "gen-text", "x": 0, "y": 0, "params": {"prompt": "hills", "steps": 8}},
            {"id": 2, "op": "gen-upscale", "x": 400, "y": 0, "params": {"scale": "4"}},
            {"id": 3, "op": "save-image", "x": 800, "y": 0, "params": {"prefix": "x"}},
            {"id": 4, "op": "model", "x": 0, "y": 400, "params": {"dit": "m"}}],
          "wires": [{"from": 1, "out": 0, "to": 2, "port": 1}, {"from": 2, "out": 0, "to": 3, "port": 0}, {"from": 4, "out": 0, "to": 1, "port": 0}],
          "pan": [10, 20], "zoom": 0.8, "batch": 1}"#,
    )
    .unwrap();
    let mut app = App::new(dir, Arc::new(|| {}));
    assert_eq!(app.saved.instances.len(), 1);
    assert_eq!(app.saved.instances[0].conn.host, "ubuntu");
    app.load_instance(app.saved.instances[0].id);
    assert_eq!(app.saved.theme, "dark");
    let g = &app.graph;
    // Text to Image became a chain whose decoder keeps its id; Hires Upscale the upscaler node, in its place; the model node is gone
    assert_eq!((g.node(1).unwrap().op, g.node(2).unwrap().op), (Op::VaeDecode, Op::Upscale));
    assert!(g.nodes.iter().all(|n| !matches!(n.op, Op::OldEncode | Op::OldDecode)));
    assert_eq!(g.node(3).unwrap().op, Op::Save);
    assert_eq!(g.node(3).unwrap().text("prefix"), "x");
    assert_eq!(g.input_of(3, 0), Some((2, 0)));
    let (s1, _) = g.input_of(1, dec::LATENT).unwrap();
    let (e1, _) = g.input_of(s1, smp::POS).unwrap();
    let (l1, _) = g.input_of(s1, smp::LATENT).unwrap();
    assert_eq!((g.node(e1).unwrap().op, g.node(l1).unwrap().op), (Op::EncodeQwen, Op::EmptyLatent));
    assert_eq!(g.node(e1).unwrap().text("prompt"), "hills");
    assert_eq!(g.node(s1).unwrap().num("steps"), Some(8.0));
    assert_eq!(g.input_of(2, port(Op::Upscale, "image").unwrap()), Some((1, 0)), "the upscaler's picture (old port 1)");
    assert_eq!(g.node(2).unwrap().text("scale"), "4");
    let (m2, _) = g.input_of(2, port(Op::Upscale, "model").unwrap()).unwrap();
    assert_eq!(g.node(m2).unwrap().op, Op::LoadModel);
    assert!(g.node(3).unwrap().x > g.node(2).unwrap().x, "room was made");
    assert_eq!(g.zoom, 0.8);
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
    let g = file::load_tab(&mut app, inst, tab, None);
    // H3 audio-video is a chain like the others: H3 Encoder → Sampler → VAE Decode, its length an Empty Latent's
    let n = g.node(2).unwrap();
    assert_eq!(n.op, Op::VaeDecode);
    let (s, _) = g.input_of(2, dec::LATENT).unwrap();
    assert_eq!(g.node(s).unwrap().op, Op::Sample);
    assert_eq!(g.node(s).unwrap().num("seed"), Some(9.0));
    let (e, _) = g.input_of(s, smp::POS).unwrap();
    assert_eq!(g.node(e).unwrap().op, Op::EncodeH3);
    assert_eq!(g.input_of(e, port(Op::EncodeH3, "prompt").unwrap()), Some((1, 0)));
    let (l, _) = g.input_of(s, smp::LATENT).unwrap();
    assert_eq!((g.node(l).unwrap().op, g.node(l).unwrap().num("seconds")), (Op::EmptyLatent, Some(6.0)), "the length");
    let (m, _) = g.input_of(s, smp::MODEL).unwrap();
    let (t, _) = g.input_of(e, port(Op::EncodeH3, "te").unwrap()).unwrap();
    let (v, _) = g.input_of(2, dec::VAE).unwrap();
    assert_eq!(g.node(3).unwrap().op, Op::Preview);
    assert_eq!(g.input_of(3, 0), Some((2, dec::VIDEO)), "the video, on 预览's one input");
    assert!(g.nodes.iter().all(|n| !matches!(n.op, Op::VideoH3 | Op::OldEncode | Op::OldDecode)), "{:?}", g.nodes.iter().map(|n| n.op).collect::<Vec<_>>());
    assert_eq!((g.node(m).unwrap().text("dit"), g.node(t).unwrap().text("te")), ("h3v.safetensors".to_owned(), "h3te.safetensors".to_owned()));
    let prec = |id: u64| g.node(id).unwrap().params["precision"].clone();
    assert_eq!((prec(m), prec(t), prec(v)), (json!({"dit.w": "fp8"}), json!({"te.a": "bf16"}), json!({"vae.w": "fp16"})));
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
    let g = file::load_tab(&mut app, inst, 3, None);
    let op = |id: u64| g.node(id).map(|n| n.op);
    assert_eq!([op(1), op(2), op(3), op(4), op(5), op(6), op(7), op(8)], [Some(Op::LoadImage), Some(Op::Pad), Some(Op::MaskAdjust), Some(Op::EncodeQwen), Some(Op::SolidMask), Some(Op::Text), Some(Op::Save), None]);
    assert_eq!(g.node(1).unwrap().text("image"), "a.png", "the first picture");
    assert_eq!((g.node(2).unwrap().num("left"), g.node(3).unwrap().num("grow"), g.node(5).unwrap().num("value")), (Some(8.0), Some(4.0), Some(0.3)));
    assert_eq!(g.input_of(4, port(Op::EncodeQwen, "image_1").unwrap()), Some((2, 0)), "起始图: image_1");
    assert_eq!(g.input_of(4, port(Op::EncodeQwen, "image_2").unwrap()), Some((1, 0)), "参考图 beside it: image_2");
    assert!(g.wires.iter().all(|w| !(w.to == 4 && w.from == 3)), "the encoder takes no mask");
    assert_eq!(g.input_of(7, 2), Some((6, 0)), "保存's text");
    assert_eq!(g.node(7).unwrap().text("prefix"), "pre");
    assert_eq!(g.node(4).unwrap().text("prompt"), "p");
    assert!(!g.node(4).unwrap().params.contains_key("control_strength"));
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
    let g = file::load_tab(&mut app, inst, 4, None);
    let op = |id: u64| g.node(id).unwrap().op;
    assert_eq!([op(5), op(7), op(8), op(11)], [Op::EncodeMoss, Op::VaeDecode, Op::EncodeMoss, Op::VaeDecode]);
    assert_eq!(g.node(5).unwrap().text("edit_format"), "aitk");
    // the edit: image_1 stays a reference; the latent it made is a VAE Encode of it
    assert_eq!(g.input_of(5, port(Op::EncodeMoss, "image_1").unwrap()), Some((4, 0)));
    let (l, _) = g.input_of(6, smp::LATENT).unwrap();
    assert_eq!(op(l), Op::VaeEncode);
    assert_eq!((g.input_of(l, venc::IMAGE), g.input_of(l, venc::VAE)), (Some((4, 0)), Some((3, 0))));
    assert_eq!((g.input_of(6, smp::POS), g.input_of(6, smp::NEG)), (Some((5, 0)), Some((5, 1))));
    assert_eq!((g.input_of(7, dec::LATENT), g.input_of(7, dec::VAE), g.input_of(12, 0)), (Some((6, 0)), Some((3, 0)), Some((7, 0))));
    // the inpainting: image_1 was its start picture only
    assert_eq!(g.input_of(8, port(Op::EncodeMoss, "image_1").unwrap()), None);
    let (l, _) = g.input_of(9, lmask::LATENT).unwrap();
    assert_eq!((op(l), g.input_of(l, venc::IMAGE)), (Op::VaeEncode, Some((4, 0))));
    assert_eq!(g.input_of(9, lmask::MASK), Some((4, 1)));
    assert_eq!(g.input_of(10, smp::LATENT), Some((9, 0)));
    // saved again, it is a file of now
    let mut app2 = App::new(dir.clone(), Arc::new(|| {}));
    app2.load_instance(inst);
    app2.graph = g;
    app2.graph.tab = 4;
    save(&app2);
    wait_for(&path, |v| v["version"] == json!(6) && v["nodes"].as_array().is_some_and(|a| a.iter().any(|n| n["op"] == "encode-moss")));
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
    app.graph.add(Op::Text, 0.0, 0.0);
    crate::instances::close_tab(&mut app, second);
    assert_eq!(app.graph.tab, first);
    assert_eq!(crate::instances::tabs(&app).len(), 1);
    crate::instances::reopen_tab(&mut app);
    assert_eq!(app.graph.tab, second);
    assert_eq!(app.graph.nodes.len(), 1, "with what it had");
    // the last tab closed leaves an empty one
    crate::instances::close_tab(&mut app, second);
    crate::instances::close_tab(&mut app, first);
    assert_eq!(crate::instances::tabs(&app).len(), 1);
    assert!(app.graph.nodes.is_empty());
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
        g.connect(load, 0, venc, venc::IMAGE).unwrap();
        g.connect(c.vae, 0, venc, venc::VAE).unwrap();
        g.connect(venc, 0, lm, lmask::LATENT).unwrap();
        g.connect(mask, 0, lm, lmask::MASK).unwrap();
        g.connect(lm, 0, c.smp, smp::LATENT).unwrap();
        if let Some(p) = port(def_of_family(fam), "image_1") {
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
        app.graph.connect(load, 0, c.enc, port(def_of_family(fam), "image_1").unwrap()).unwrap();
        app.graph.disconnect(c.smp, smp::LATENT);
        app.graph.nodes.retain(|n| n.id != c.lat);
        refresh_families(&mut app);
        let (_, req) = run_and_send(&mut app, c.dec);
        assert!(req["nodes"].as_object().unwrap().values().all(|n| n["type"] != "empty-latent"));
        write(&format!("{fam}-edit-by-reference"), &req);
    }
    // H3 audio-video: the H3 encoder, an Empty Latent with a length, the decoder's video
    let mut app = demo_app();
    let (c, out) = chain_out(&mut app.graph, 0.0, 0.0, "h3");
    app.graph.disconnect(out, 0);
    app.graph.connect(c.dec, dec::VIDEO, out, 2).unwrap();
    set(&mut app, c.model, "dit", json!("minimax_h3_video_int8_convrot.safetensors"));
    set(&mut app, c.enc, "prompt", json!("ocean waves at sunset, gulls calling"));
    set(&mut app, c.lat, "width", json!(512.0));
    set(&mut app, c.lat, "height", json!(288.0));
    set(&mut app, c.lat, "seconds", json!(1.0));
    set(&mut app, c.smp, "seed", json!(3.0));
    set(&mut app, c.smp, "control", json!("固定"));
    refresh_families(&mut app);
    assert_eq!(app.graph.node(c.dec).unwrap().family(), "h3v");
    assert!(app.graph.node(c.dec).unwrap().shows_output(dec::VIDEO) && !app.graph.node(c.dec).unwrap().shows_output(0), "the video, not pictures");
    assert!(def(Op::EmptyLatent).shows("seconds", &app.graph.node(c.lat).unwrap().params), "the length");
    let (dec_id, req) = run_and_send(&mut app, c.dec);
    assert_eq!(req["outputs"], json!([[dec_id, 0], [dec_id, 1]]), "both outputs asked for");
    assert!(matches!(app.graph.node(c.dec).unwrap().outs.get(dec::VIDEO), Some(Some(Data::Video(v))) if v.len() == 1), "the demo's video on the video output");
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
    let e2 = g.add(Op::EncodeIdeogram, 340.0, 900.0);
    let s2 = g.add(Op::Sample, 720.0, 900.0);
    let d2 = g.add(Op::VaeDecode, 1060.0, 900.0);
    g.connect(m2, 0, s2, smp::MODEL).unwrap();
    g.connect(t2, 0, e2, port(Op::EncodeIdeogram, "te").unwrap()).unwrap();
    g.connect(e2, 0, s2, smp::POS).unwrap();
    g.connect(c.smp, 0, s2, smp::LATENT).unwrap();
    g.connect(s2, 0, d2, dec::LATENT).unwrap();
    g.connect(c.vae, 0, d2, dec::VAE).unwrap();
    set(&mut app, m2, "dit", json!("ideogram_4.6_fp8.safetensors"));
    set(&mut app, e2, "prompt", json!("a lighthouse on a cliff, stormy sea, photo"));
    set(&mut app, s2, "denoise", json!(0.45));
    set(&mut app, s2, "seed", json!(12.0));
    set(&mut app, s2, "control", json!("固定"));
    refresh_families(&mut app);
    let (_, req) = run_and_send(&mut app, d2);
    write("moss-then-ideogram", &req);
}

fn def_of_family(fam: &str) -> Op {
    match fam {
        "qwen" => Op::EncodeQwen,
        "krea" => Op::EncodeKrea,
        "ideogram" => Op::EncodeIdeogram,
        "h3" => Op::EncodeH3,
        _ => Op::EncodeMoss,
    }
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
    app.graph.connect(load, 0, c.enc, port(Op::EncodeIdeogram, "image_1").unwrap()).unwrap();
    app.graph.disconnect(c.smp, smp::LATENT);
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
        set(&mut app, v.lat, "seconds", json!(1.0));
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
    let e2 = g.add(Op::EncodeIdeogram, 340.0, 2700.0);
    let s2 = g.add(Op::Sample, 720.0, 2700.0);
    let d2 = g.add(Op::VaeDecode, 1060.0, 2700.0);
    g.connect(m2, 0, s2, smp::MODEL).unwrap();
    g.connect(t2, 0, e2, port(Op::EncodeIdeogram, "te").unwrap()).unwrap();
    g.connect(e2, 0, s2, smp::POS).unwrap();
    g.connect(m.smp, 0, s2, smp::LATENT).unwrap();
    g.connect(s2, 0, d2, dec::LATENT).unwrap();
    g.connect(m.vae, 0, d2, dec::VAE).unwrap();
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
        lat = smp::LATENT
    );
    std::fs::write(&path, file).unwrap();
    let g = file::load_tab(&mut app, inst, 5, None);
    let n = |id: u64| g.node(id).unwrap();
    // Sampler's count is its Empty Latent's batch; numbers left Default take the node's own
    assert_eq!((n(1).num("batch_size"), n(1).num("width"), n(1).num("height"), n(1).num("seconds")), (Some(3.0), Some(1024.0), Some(768.0), Some(5.0)));
    assert!(!n(2).params.contains_key("count"));
    assert_eq!(n(2).num("denoise"), Some(1.0));
    assert!(n(2).params.get("steps").is_some_and(Value::is_null), "the sampler's own: the family's, once known");
    // control after generate: randomize stays random, the rest a fixed seed
    assert_eq!((n(2).text(SEED_CONTROL), n(2).num("seed")), (SEED_FIXED.to_owned(), Some(4.0)));
    assert!(n(3).seed_random());
    // Preview's one input: the first that was wired
    assert_eq!(g.input_of(6, 0), Some((5, 0)));
    assert_eq!(g.wires.iter().filter(|w| w.to == 6).count(), 1);
    // Vidu S3's duration left empty was the whole speech
    assert_eq!((n(7).flag("whole"), n(7).text("preset")), (true, "512".to_owned()));
    assert_eq!((n(8).flag("whole"), n(8).num("seconds")), (false, Some(6.0)));
    let mut app2 = App::new(dir.clone(), Arc::new(|| {}));
    app2.load_instance(inst);
    app2.graph = g;
    app2.graph.tab = 5;
    save(&app2);
    wait_for(&path, |v| v["version"] == json!(6) && v["nodes"].as_array().is_some_and(|a| a.iter().any(|n| n["params"]["control"] == json!("随机"))));
}

#[test]
fn preview_shows_what_it_is_given_and_save_numbers_its_files() {
    let d = dirs("preview");
    let run = |op: Op, p: Params, ins: Vec<Option<Data>>| local::run_local(op, &p, &ins, local::Own::default(), &d);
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
        let s = run(Op::Save, params(&[("prefix", json!(prefix))]), vec![Some(Data::Image(vec![red.clone()])), None, None]).unwrap();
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
fn a_sampler_takes_its_familys_values_and_keeps_the_users() {
    let mut app = demo_app();
    let (c, _) = chain_out(&mut app.graph, 0.0, 0.0, "moss");
    refresh_families(&mut app);
    let d = |app: &App, k: &str| app.graph.node(c.smp).unwrap().params[k].clone();
    let moss = &app.family_desc("moss")["defaults"];
    assert_eq!((d(&app, "steps"), d(&app, "scheduler")), (moss["steps"].clone(), moss["scheduler"].clone()), "MOSS-Image's");
    // the user's steps stay when the model changes family; what the user did not touch follows
    set(&mut app, c.smp, "steps", json!(13.0));
    set_param(&mut app, c.model, "dit", json!("krea2_turbo_bf16.safetensors"));
    refresh_families(&mut app);
    let krea = &app.family_desc("krea")["defaults"];
    assert_eq!(d(&app, "steps"), json!(13.0));
    assert_eq!(d(&app, "scheduler"), krea["scheduler"].clone());
    assert!(!refresh_families(&mut app), "nothing left to change");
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
    local::run_local(op, &all, &ins, local::Own::default(), &dirs("local")).map(|o| o.outs)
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
    let half = g.add(Op::Math, 300.0, 300.0);
    let small = g.add(Op::LoadImage, 0.0, 600.0);
    let scale = g.add(Op::Scale, 600.0, 300.0);
    let shown = g.add(Op::Preview, 900.0, 300.0);
    let (c, _) = chain_out(g, 600.0, 900.0, "moss");
    g.connect(load, 0, size, 0).unwrap();
    // the picture's width into Scale's and Empty Latent's; its height halved, to 16s, into Scale's; as is into Empty Latent's
    g.connect(size, 0, scale, widget_input(Op::Scale, "width").unwrap()).unwrap();
    g.connect(size, 1, half, widget_input(Op::Math, "a").unwrap()).unwrap();
    g.connect(half, 0, scale, widget_input(Op::Scale, "height").unwrap()).unwrap();
    g.connect(small, 0, scale, 0).unwrap();
    g.connect(scale, 0, shown, 0).unwrap();
    g.connect(size, 0, c.lat, widget_input(Op::EmptyLatent, "width").unwrap()).unwrap();
    g.connect(size, 1, c.lat, widget_input(Op::EmptyLatent, "height").unwrap()).unwrap();
    assert!(g.connect(load, 0, c.lat, widget_input(Op::EmptyLatent, "width").unwrap()).is_err(), "a picture is no number");
    set(&mut app, half, "b", json!(0.5));
    set(&mut app, half, "round", json!("16 的倍数"));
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
    assert_eq!((lat[0]["inputs"]["width"].clone(), lat[0]["inputs"]["height"].clone()), (json!(640.0), json!(480.0)), "as typed numbers go");
    // the picture changes: its size, and so what follows, is made again
    app.graph.node_mut(load).unwrap().images.clear();
    picture(&mut app, load, 512, 768, 0.2);
    enqueue(&mut app, None, None, 1);
    settle(&mut app);
    assert_eq!(out_list(&app, scale, 0).iter().map(|p| (p.w, p.h)).collect::<Vec<_>>(), [(512, 384)]);
    let (_, req) = sent(&app, c.dec);
    let lat: Vec<&Value> = req["nodes"].as_object().unwrap().values().filter(|n| n["type"] == "empty-latent").collect();
    assert_eq!(lat[0]["inputs"]["width"], json!(512.0));
    // a backend node takes one number: not two different ones, nor one its widget would not
    let p = app.graph.node(c.lat).unwrap().params.clone();
    let mut ins: Vec<Option<Data>> = vec![None; def(Op::EmptyLatent).inputs.len()];
    let at = widget_input(Op::EmptyLatent, "width").unwrap();
    ins[at] = Some(Data::Number(vec![640.0, 512.0]));
    assert!(remote::build(Op::EmptyLatent, &p, &[], &ins).unwrap_err().contains("只能用一个"));
    ins[at] = Some(Data::Number(vec![5000.0]));
    assert!(remote::build(Op::EmptyLatent, &p, &[], &ins).unwrap_err().contains("64–4096"));
    ins[at] = Some(Data::Number(vec![700.4, 700.4]));
    let (id, nodes) = remote::build(Op::EmptyLatent, &p, &[], &ins).unwrap();
    let remote::RNode::Node(n) = &*nodes[&id] else { panic!() };
    assert_eq!(n["inputs"]["width"], json!(700.0), "an integer widget's: rounded");
    // the same number wired or typed: the same node, so the backend keeps one result for both
    let mut typed = p.clone();
    typed.insert("width".into(), json!(700.0));
    let (typed_id, _) = remote::build(Op::EmptyLatent, &typed, &[], &vec![None; def(Op::EmptyLatent).inputs.len()]).unwrap();
    assert_eq!(typed_id, id);
}

#[test]
fn numbers_go_item_by_item_and_into_text() {
    let a = Px::rgba(RgbaImage::new(8, 4));
    let b = Px::rgba(RgbaImage::new(2, 6));
    // one width per picture: each picture its own
    let mut ins = vec![Some(Data::Image(vec![a.clone(), b.clone()]))];
    ins.resize(def(Op::Scale).inputs.len(), None);
    ins[widget_input(Op::Scale, "width").unwrap()] = Some(Data::Number(vec![4.0, 6.0]));
    ins[widget_input(Op::Scale, "height").unwrap()] = Some(Data::Number(vec![2.0]));
    let o = local_outs(Op::Scale, &[], ins).unwrap();
    assert_eq!(sizes(&o[0]), [(4, 2), (6, 2)]);
    assert_eq!(sizes(&o[1]), [(4, 2), (6, 2)], "the masks follow");
    // more numbers than pictures: the pictures cycle; a number its widget would not take stops the node
    let mut ins = vec![Some(Data::Image(vec![a.clone()]))];
    ins.resize(def(Op::Crop).inputs.len(), None);
    ins[widget_input(Op::Crop, "width").unwrap()] = Some(Data::Number(vec![1.0, 2.0, 3.0]));
    assert_eq!(sizes(&local_outs(Op::Crop, &[], ins.clone()).unwrap()[0]), [(1, 4), (2, 4), (3, 4)]);
    ins[widget_input(Op::Crop, "width").unwrap()] = Some(Data::Number(vec![0.0]));
    assert!(local_outs(Op::Crop, &[], ins).unwrap_err().contains("宽度"));
    // a number into a text: written out
    let mut app = demo_app();
    let n = app.graph.add(Op::Math, 0.0, 0.0);
    let t = app.graph.add(Op::Text, 300.0, 0.0);
    let out = app.graph.add(Op::Preview, 600.0, 0.0);
    let num_out = app.graph.add(Op::Preview, 600.0, 300.0);
    set(&mut app, n, "a", json!(1023.0));
    set(&mut app, n, "op", json!("A + B"));
    set(&mut app, n, "round", json!("64 的倍数"));
    set(&mut app, t, "text", json!("宽 {1} px"));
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
    let o = local_outs(Op::Rotate, &[("rotate", json!("顺时针 90°"))], vec![img(&[&two]), Some(Data::Mask(vec![m]))]).unwrap();
    let (Some(Data::Image(i)), Some(Data::Mask(mm))) = (&o[0], &o[1]) else { panic!() };
    assert_eq!((i[0].w, i[0].h, i[0].px[0], i[0].px[6]), (1, 2, 255, 255), "red on top, blue below");
    assert_eq!(mm[0].px.as_slice(), [255, 0]);
    let o = local_outs(Op::Rotate, &[("flip", json!("左右"))], vec![img(&[&two])]).unwrap();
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
    // Stitch: beside, below, the other side; matched or as it is; spacing white
    let stitch = |p: &[(&str, Value)]| local_outs(Op::Stitch, p, vec![img(&[&red]), img(&[&blue])]).unwrap();
    assert_eq!(sizes(&stitch(&[])[0]), [(12, 4)]);
    let o = stitch(&[("spacing", json!(2.0))]);
    let Some(Data::Image(i)) = &o[0] else { panic!() };
    assert_eq!((i[0].w, &i[0].px[8 * 4..8 * 4 + 4]), (14, &[255, 255, 255, 255][..]));
    assert_eq!(sizes(&stitch(&[("side", json!("下"))])[0]), [(8, 12)], "blue scaled to 8 wide");
    let o = stitch(&[("side", json!("左")), ("match", json!(false))]);
    let Some(Data::Image(i)) = &o[0] else { panic!() };
    assert_eq!((i[0].w, i[0].h, i[0].px[2]), (12, 4, 200), "blue first");
    // Merge Images / Pick Image
    let o = local_outs(Op::ImageBatch, &[], vec![img(&[&red]), img(&[&blue, &red])]).unwrap();
    assert_eq!(sizes(&o[0]), [(8, 4), (4, 4), (8, 4)]);
    let three = img(&[&red, &blue, &two]);
    assert_eq!(sizes(&local_outs(Op::ImagePick, &[("start", json!(-1.0))], vec![three.clone()]).unwrap()[0]), [(2, 1)]);
    assert_eq!(sizes(&local_outs(Op::ImagePick, &[("start", json!(1.0)), ("count", json!(5.0))], vec![three.clone()]).unwrap()[0]), [(4, 4), (2, 1)]);
    assert!(local_outs(Op::ImagePick, &[("start", json!(3.0))], vec![three]).unwrap_err().contains("只有 3 张"));
    // Mask to Image, Mask Bounds
    let o = local_outs(Op::MaskToImage, &[], vec![Some(Data::Mask(vec![Px::gray(GrayImage::from_pixel(2, 2, image::Luma([255])))]))]).unwrap();
    let Some(Data::Image(i)) = &o[0] else { panic!() };
    assert_eq!(&i[0].px[..4], &[255, 255, 255, 255]);
    let mut spot = GrayImage::new(10, 10);
    for (x, y) in [(3, 4), (4, 6)] {
        spot.put_pixel(x, y, image::Luma([40]));
    }
    let bounds = |pad: f64, m: &GrayImage| {
        let o = local_outs(Op::MaskBounds, &[("padding", json!(pad))], vec![Some(Data::Mask(vec![Px::gray(m.clone())]))]).unwrap();
        o.iter().map(|d| numbers(d)[0]).collect::<Vec<_>>()
    };
    assert_eq!(bounds(0.0, &spot), [3.0, 4.0, 2.0, 3.0]);
    assert_eq!(bounds(2.0, &spot), [1.0, 2.0, 6.0, 7.0]);
    assert_eq!(bounds(0.0, &GrayImage::new(10, 6)), [0.0, 0.0, 10.0, 6.0], "nothing masked: all of it");
    // Math, Int, Float
    let math = |op: &str, a: f64, b: f64, round: &str| local_outs(Op::Math, &[("op", json!(op)), ("a", json!(a)), ("b", json!(b)), ("round", json!(round))], vec![]).map(|o| numbers(&o[0])[0]);
    assert_eq!(math("A ÷ B", 7.0, 2.0, "不取整"), Ok(3.5));
    assert_eq!(math("A ÷ B", 7.0, 2.0, "取整"), Ok(4.0));
    assert_eq!(math("A × B", 1000.0, 1.0, "16 的倍数"), Ok(1008.0));
    assert_eq!(math("较小的", 3.0, -2.0, "不取整"), Ok(-2.0));
    assert_eq!(math("A 的 B 次方", 2.0, 10.0, "不取整"), Ok(1024.0));
    assert_eq!(math("A 除以 B 的余数", -1.0, 8.0, "不取整"), Ok(7.0));
    assert!(math("A ÷ B", 1.0, 0.0, "不取整").unwrap_err().contains("0"));
    assert_eq!(numbers(&local_outs(Op::Int, &[("value", json!(42.0))], vec![]).unwrap()[0]), [42.0]);
    assert_eq!(numbers(&local_outs(Op::Float, &[("value", json!(0.25))], vec![]).unwrap()[0]), [0.25]);
    assert_eq!((number_text(1024.0), number_text(0.1 + 0.2), number_text(-0.0)), ("1024".into(), "0.3".into(), "0".into()));
}
