//! MiniMax H3 on the nodes the models share: what its video models read besides the words, the shifts of their schedules, its steps.

use serde_json::{Value, json};

use super::before::old::smp;
use super::tests::{stops, chain_out, demo_app, linked, picture, run_and_send, shown_parts};
use super::*;

const FIRST: &str = "minimax_h3_fl2va_int8_convrot.safetensors";
const REFS: &str = "minimax_h3_ref2va_int8_convrot.safetensors";
const EITHER: &str = "minimax_h3_video_int8_convrot.safetensors";

fn at(k: &str) -> usize {
    port(Op::TextH3, k).unwrap()
}

/// The LoRAs offered for a family.
fn files(app: &App, family: &str) -> Vec<String> {
    app.conn.models["fit"]["loras"][family].as_array().unwrap().iter().map(|n| n.as_str().unwrap().to_owned()).collect()
}

/// (without the sound it follows, which every one of H3's video models takes)
fn slots(app: &App, id: u64) -> Vec<&'static str> {
    let n = app.graph.node(id).unwrap();
    def(n.op).inputs.iter().enumerate().filter(|(i, s)| n.shows_input(*i) && s.widget.is_none() && s.key != "audio").map(|(_, s)| s.key).collect()
}

/// ... as they are called there.
fn names(app: &App, id: u64) -> Vec<&'static str> {
    let n = app.graph.node(id).unwrap();
    slots(app, id).into_iter().map(|k| name_of(n, &def(n.op).inputs[at(k)])).collect()
}

fn load(app: &mut App, op: Op, file: &str) -> u64 {
    let id = app.graph.add(op, -400.0, 0.0);
    std::fs::create_dir_all(app.inputs_dir()).unwrap();
    std::fs::write(app.inputs_dir().join(file), file).unwrap();
    app.graph.node_mut(id).unwrap().params.insert(loader_key(op).unwrap().into(), json!(file));
    id
}

/// H3's encoder has the same inputs with each of its files; what a file does not read is said before it runs, and which encoder another model takes.
#[test]
fn the_encoder_has_one_set_of_inputs() {
    let mut app = demo_app();
    let c = add_chain(&mut app.graph, 0.0, 0.0, "h3v");
    let e = c.enc;
    let model = |app: &mut App, dit: &str| {
        set_param(app, c.model, "dit", json!(dit));
        refresh_families(app);
    };
    let ltx = "ltx-2.5-22b-dev-transformer-bf16.safetensors";
    for dit in ["", FIRST, REFS, EITHER, ltx, "krea2_turbo_bf16.safetensors"] {
        model(&mut app, dit);
        assert_eq!(slots(&app, e), ["te", "vae", "audio_vae", "first_image", "last_image", "image_1", "video_1", "audio_1"], "{dit}");
        assert_eq!(names(&app, e), ["文本编码器", "视频 VAE", "音频 VAE", "首帧", "尾帧", "参考图1", "参考视频1", "参考音频1"], "{dit}");
    }
    assert!(stops(&mut app, e).is_some_and(|w| w.contains("文本编码（图像）")));
    model(&mut app, ltx);
    assert!(stops(&mut app, e).is_some_and(|w| w.contains("文本编码（LTX-2.5）")));
    model(&mut app, FIRST);
    assert_eq!(shown_parts(&app, e).2, ["prompt", "negative"]);
    assert_eq!(shown_parts(&app, c.smp).2, ["seed", "steps", "cfg", "cfgs", "sampler", "scheduler", "cache_blocks", "cache_steps", "_advanced"]);
    let pic = app.graph.add(Op::LoadImage, 0.0, 0.0);
    picture(&mut app, pic, 64, 48, 0.3);
    let (film, voice) = (load(&mut app, Op::LoadVideo, "walk.mp4"), load(&mut app, Op::LoadAudio, "voice.wav"));
    // each wire alone: which file goes with it, and what the other says
    let reads = |app: &mut App, from: u64, k: &str| {
        app.graph.connect(from, 0, e, at(k)).unwrap();
        let why = [FIRST, REFS, EITHER].map(|dit| {
            model(app, dit);
            stops(app, e)
        });
        app.graph.disconnect(e, at(k));
        why.map(|w| w.map_or("", |w| if w.contains("fl2va") { "fl2va" } else if w.contains("ref2va") { "ref2va" } else { "?" }))
    };
    for k in ["first_image", "last_image"] {
        assert_eq!(reads(&mut app, pic, k), ["", "fl2va", ""], "{k}");
    }
    for (from, k) in [(pic, "image_1"), (film, "video_1"), (voice, "audio_1")] {
        assert_eq!(reads(&mut app, from, k), ["ref2va", "", ""], "{k}");
    }
    // the ends and references together, where the file could be either
    model(&mut app, EITHER);
    for (from, k) in [(pic, "last_image"), (voice, "audio_1")] {
        app.graph.connect(from, 0, e, at(k)).unwrap();
    }
    assert!(stops(&mut app, e).is_some_and(|w| w.contains("不能一起用")));
    for k in ["last_image", "audio_1"] {
        app.graph.disconnect(e, at(k));
    }
    // references, one after the other of each kind
    model(&mut app, REFS);
    for (from, k) in [(pic, "image_1"), (pic, "image_2"), (film, "video_1"), (voice, "audio_1")] {
        app.graph.connect(from, 0, e, at(k)).unwrap();
    }
    refresh_families(&mut app);
    assert_eq!(slots(&app, e)[5..], ["image_1", "image_2", "image_3", "video_1", "video_2", "audio_1", "audio_2"]);
    for k in 3..=9 {
        app.graph.connect(pic, 0, e, at(&format!("image_{k}"))).unwrap();
    }
    refresh_families(&mut app);
    assert!(slots(&app, e).contains(&"image_9") && port(Op::TextH3, "image_10").is_none(), "nine at most");
}

/// H3-Image: sixteen pictures through its VAE, LoRAs, its steps and its shift.
#[test]
fn a_picture_is_edited() {
    let pic_at = |k: &str| port(Op::Encode, k).unwrap();
    let mut app = demo_app();
    let (c, _) = chain_out(&mut app.graph, 0.0, 0.0, "h3");
    refresh_families(&mut app);
    assert_eq!(slots(&app, c.enc), ["te", "vae", "image_1"]);
    assert_eq!(shown_parts(&app, c.enc).2, ["prompt", "negative", "_advanced"]);
    assert_eq!(shown_parts(&app, c.smp).2, ["seed", "steps", "cfg", "cfgs", "sampler", "sigmas", "denoise", "cache_blocks", "cache_steps", "_advanced"]);
    assert_eq!(app.graph.input_of(c.enc, pic_at("vae")), Some((c.vae, 0)), "as the other models that edit");
    let pic = app.graph.add(Op::LoadImage, -400.0, 0.0);
    picture(&mut app, pic, 64, 48, 0.3);
    for k in 1..=16 {
        let k = format!("image_{k}");
        refresh_families(&mut app);
        assert_eq!(slots(&app, c.enc).last().copied(), Some(&*k));
        app.graph.connect(pic, 0, c.enc, pic_at(&k)).unwrap();
    }
    for k in 3..=16 {
        app.graph.disconnect(c.enc, pic_at(&format!("image_{k}")));
    }
    app.graph.disconnect(c.smp, smp::latent());
    app.graph.nodes.retain(|n| n.id != c.lat);
    assert_eq!(files(&app, "h3"), ["minimax_h3_lightx2v_4step.safetensors", "minimax_h3_film_grain.safetensors"]);
    for (id, k, v) in [(c.enc, "prompt", json!("<Picture 2>'s sun in <Picture 1>")), (c.model, "loras", json!([["minimax_h3_lightx2v_4step.safetensors", 0.8]]))] {
        set_param(&mut app, id, k, v);
    }
    refresh_families(&mut app);
    let (dec, req) = run_and_send(&mut app, c.dec);
    let (_, s) = linked(&req, &req["nodes"][&dec]["inputs"]["latent"]);
    let (_, e) = linked(&req, &s["inputs"]["positive"]);
    assert_eq!((e["type"].as_str(), e["inputs"].as_object().unwrap().keys().map(String::as_str).collect::<Vec<_>>()), (Some("text-encode"), vec!["image_1", "image_2", "negpip", "prompt", "te", "vae"]));
    assert_eq!(linked(&req, &e["inputs"]["vae"]).1["type"].as_str(), Some("load-vae"));
    // (0: the model's own, or its LoRA's; what becomes of it is the backend's business)
    assert_eq!(s["inputs"].as_object().unwrap().keys().map(String::as_str).collect::<Vec<_>>(), ["cfg", "denoise", "model", "negative", "positive", "sampler", "seed", "shift", "steps"]);
    assert_eq!(s["inputs"]["steps"].as_f64(), Some(0.0));
    let (_, m) = linked(&req, &s["inputs"]["model"]);
    assert_eq!((m["type"].as_str(), &m["inputs"]["loras"]), (Some("load-model"), &json!([["minimax_h3_lightx2v_4step.safetensors", 0.8]])));
    // ... a shift asked for, on the model
    for (id, k, v) in [(c.smp, "shift", json!(3.0)), (c.smp, "audio_shift", json!(5.0)), (c.smp, "steps", json!(6.0))] {
        set_param(&mut app, id, k, v);
    }
    let (dec, req) = run_and_send(&mut app, c.dec);
    let (_, s) = linked(&req, &req["nodes"][&dec]["inputs"]["latent"]);
    assert_eq!((&s["inputs"]["shift"], s["inputs"]["steps"].as_f64()), (&json!(3.0), Some(6.0)));
    assert!(s["inputs"].get("audio_shift").is_none(), "H3-Image has no sound");
}

/// The encoder's inputs in a request, and what the backend goes by to tell a first frame from a reference.
#[test]
fn a_videos_ends_and_references_go_by_name() {
    let mut app = demo_app();
    let c = add_chain(&mut app.graph, 0.0, 0.0, "h3v");
    let out = app.graph.add(Op::Preview, 1440.0, 0.0);
    app.graph.connect(c.dec, 0, out, 0).unwrap();
    let pic = app.graph.add(Op::LoadImage, -400.0, 0.0);
    picture(&mut app, pic, 64, 48, 0.3);
    let (film, voice) = (load(&mut app, Op::LoadVideo, "walk.mp4"), load(&mut app, Op::LoadAudio, "voice.wav"));
    assert_eq!(files(&app, "h3v").len(), 2, "H3's LoRAs go on both models");
    set_param(&mut app, c.enc, "prompt", json!("the sun sets"));
    let mut asked = |dit: &str, wires: &[(u64, &str)]| {
        set_param(&mut app, c.model, "dit", json!(dit));
        for i in 0..def(Op::TextH3).inputs.len() {
            if !["te", "vae", "audio_vae"].contains(&def(Op::TextH3).inputs[i].key) {
                app.graph.disconnect(c.enc, i);
            }
        }
        for (from, k) in wires {
            app.graph.connect(*from, 0, c.enc, at(k)).unwrap();
        }
        refresh_families(&mut app);
        refresh_families(&mut app);
        let (dec, req) = run_and_send(&mut app, c.dec);
        let (_, s) = linked(&req, &req["nodes"][&dec]["inputs"]["latent"]);
        let (_, e) = linked(&req, &s["inputs"]["positive"]);
        assert_eq!((&e["type"], &e["family"], e["kind"].as_str().unwrap_or("")), (&json!("text-encode-h3"), &json!("h3v"), if dit == FIRST { "first" } else if dit == REFS { "ref" } else { "" }));
        let given = |x: &&String| !["prompt", "negative", "te", "vae", "audio_vae"].contains(&x.as_str());
        let i = e["inputs"].as_object().unwrap();
        for k in i.keys().filter(given) {
            let ty = linked(&req, &i[k]).1["type"].clone();
            assert_eq!(ty, json!(if k.contains("image") { "image" } else { "media" }), "{k}");
        }
        i.keys().filter(given).cloned().collect::<Vec<_>>()
    };
    assert_eq!(asked(FIRST, &[]), [""; 0]);
    assert_eq!(asked(FIRST, &[(pic, "first_image"), (pic, "last_image")]), ["first_image", "last_image"]);
    assert_eq!(asked(FIRST, &[(pic, "last_image")]), ["last_image"]);
    assert_eq!(asked(FIRST, &[(pic, "first_image")]), ["first_image"]);
    assert_eq!(asked(EITHER, &[(pic, "first_image"), (pic, "last_image")]), ["first_image", "last_image"]);
    assert_eq!(asked(EITHER, &[(pic, "image_1")]), ["image_1"]);
    assert_eq!(asked(REFS, &[(pic, "image_1"), (pic, "image_2"), (film, "video_1"), (voice, "audio_1"), (voice, "audio_2")]), ["audio_1", "audio_2", "image_1", "image_2", "video_1"]);
    // both shifts of a video
    for (k, v) in [("shift", 10.0), ("audio_shift", 4.0)] {
        set_param(&mut app, c.smp, k, json!(v));
    }
    let (dec, req) = run_and_send(&mut app, c.dec);
    let (_, s) = linked(&req, &req["nodes"][&dec]["inputs"]["latent"]);
    assert_eq!((&s["inputs"]["shift"], &s["inputs"]["audio_shift"]), (&json!(10.0), &json!(4.0)));
}

/// A file of when H3 had an encoder of its own: of words alone, with the ends of a video, with references.
#[test]
fn an_encoder_of_before_opens_with_what_it_was_given() {
    let wires = |l: &[(u64, &str)]| -> Vec<Value> { l.iter().map(|(from, k)| json!({"from": from, "out": 0, "to": 9, "port": port(Op::EncodeH3, k).unwrap()})).collect() };
    assert_eq!(["te", "prompt"].map(|k| port(Op::EncodeH3, k)), [Some(0), Some(1)], "where they were when it had no others");
    for (dit, fed) in [(FIRST, vec![(1, "te"), (2, "prompt")]), (FIRST, vec![(1, "te"), (3, "vae"), (4, "first_image"), (4, "last_image")]), (REFS, vec![(1, "te"), (2, "prompt"), (4, "image_1"), (4, "image_9"), (5, "video_1"), (5, "video_3"), (6, "audio_1"), (6, "audio_3")])] {
        for named in [false, true] {
            let mut app = demo_app();
            let inst = crate::instances::add(&mut app, "box".into(), crate::conn::ConnSettings::default());
            let path = file::tab_path(&app.data_dir, inst, 5);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            let node = |id: u64, op: &str| json!({"id": id, "op": op, "x": 0, "y": 0, "params": {}});
            let mut enc = node(9, "encode-h3");
            enc["params"] = json!({"prompt": "the sun sets", "precision": {"te.a": "fp16"}});
            if named {
                enc["ins"] = def(Op::EncodeH3).inputs.iter().map(|s| json!(s.key)).collect();
            }
            let mut wires = wires(&fed);
            wires.extend([json!({"from": 9, "out": 0, "to": 8, "port": 1}), json!({"from": 7, "out": 0, "to": 8, "port": 0})]);
            let mut model = node(7, "load-model");
            model["params"] = json!({"dit": dit});
            std::fs::write(&path, json!({"version": 11, "nodes": [node(1, "load-te"), node(2, "text"), node(3, "load-vae"), node(4, "load-image"), node(5, "load-video"), node(6, "load-audio"), model, node(8, "sample"), enc], "wires": wires}).to_string()).unwrap();
            app.graph = file::load_tab(&mut app, inst, 5);
            refresh_families(&mut app);
            refresh_families(&mut app);
            let n = app.graph.node(9).unwrap();
            assert_eq!((n.op, n.family(), n.text("prompt"), app.graph.node(1).unwrap().text("args")), (Op::TextH3, "h3v".to_owned(), "the sun sets".to_owned(), "--act fp16".to_owned()));
            for (from, k) in &fed {
                assert_eq!(app.graph.input_of(9, at(k)).map(|f| f.0), Some(*from), "{k}");
            }
            assert_eq!(app.graph.wires.iter().filter(|w| w.to == 9).count(), fed.len());
            assert_eq!(stops(&mut app, 9), None);
        }
    }
}

/// What the backend says about these reads in Chinese too (its words: plugins/official/picture-and-video/src/h3.rs, graph.rs, ltx.rs).
#[test]
fn the_backends_words_are_translated() {
    for said in [
        "MiniMax H3 goes from a first or last picture, or by references, not both",
        "this file is MiniMax H3's model for references: a first or last picture goes to its other one (transformer, minimax_h3_fl2va_...)",
        "this file is MiniMax H3's model for words and a first or last picture: references go to its other one (transformer_ref, minimax_h3_ref2va_...)",
        "MiniMax H3 takes 9 pictures, 3 videos and 3 sounds at most, 12 in all",
        "MiniMax H3 takes a sound only beside a picture or a video",
        "MiniMax H3 takes shapes from 1:4 to 4:1, not 5000 x 100",
        "a picture of reference is of a shape from 1:4 to 4:1, not 5000 x 100",
        "a video of reference is 1 second long at least",
        "the sound of reference is empty",
        "the text encoder qwen3vl_32b.safetensors does not see: pictures and videos need Qwen3-VL-32B with its vision tower",
        "no VAE for MiniMax H3 audio-video with its encoder in the model folders",
        "no H3 audio VAE with its encoder in the model folders",
        "the second stage of an undistilled LTX model runs on its distillation LoRA: ltx-2.3-22b-distilled-lora-384 belongs in the loras folder (or leave the latent upscaler out)",
        "the latent upscaler ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors is for LTX-2.5, the diffusion model is LTX-2.3",
        "a distilled LTX model runs its two stages without guidance: cfg 1, or leave the latent upscaler out",
        "LoRAs do not go onto a GGUF file of LTX: take a safetensors model",
    ] {
        let zh = crate::i18n::from_backend(said);
        assert!(crate::i18n::has_han(&zh) && !zh.contains(" the ") && !zh.contains(" is "), "{said} -> {zh}");
    }
}

/// A file of when the nodes that run a model said what it computes in: its loader says it, a wire into that too, and seconds wired into a latent are frames.
#[test]
fn a_file_of_before_has_its_formats_on_the_loaders() {
    let mut app = demo_app();
    app.demo = false;
    let inst = crate::instances::add(&mut app, "box".into(), crate::conn::ConnSettings::default());
    let path = file::tab_path(&app.data_dir, inst, 5);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let node = |id: u64, op: &str, params: Value, ins: &[&str], outs: &[&str]| json!({"id": id, "op": op, "x": 0, "y": id * 200, "params": params, "ins": ins, "outs": outs});
    let wire = |(from, to, port): (u64, u64, usize)| json!({"from": from, "out": 0, "to": to, "port": port});
    let nodes = [
        node(1, "load-model", json!({"dit": REFS, "_fam": "h3v"}), &[], &["model"]),
        node(2, "load-te", json!({}), &[], &["text_encoder"]),
        node(3, "load-vae", json!({"vae": "Minimax_H3_bf16_VideoVae.safetensors"}), &[], &["vae"]),
        node(4, "text-box", json!({"text": "fp16"}), &[], &["text"]),
        node(5, "number", json!({"value": 5}), &[], &["number"]),
        node(6, "text-encode-h3", json!({"prompt": "waves", "_fam": "h3v"}), &["te", "vae", "audio_vae", "activation"], &["positive", "negative"]),
        node(7, "empty-latent", json!({"seconds": 9, "_fam": "h3v"}), &["width", "height", "seconds"], &["latent"]),
        node(8, "sample", json!({"steps": 4, "activation": "int8", "activation_blocks": "bf16, int8", "_fam": "h3v"}), &["model", "positive", "negative", "latent"], &["latent"]),
        node(9, "vae-decode-video", json!({"activation": "bf16", "_fam": "h3v"}), &["latent", "vae", "audio_vae"], &["video"]),
    ];
    let wires = [(1, 8, 0), (2, 6, 0), (3, 6, 1), (4, 6, 3), (5, 7, 2), (6, 8, 1), (7, 8, 3), (8, 9, 0), (3, 9, 1)].map(wire);
    std::fs::write(&path, json!({"version": 13, "nodes": nodes, "wires": wires}).to_string()).unwrap();
    for _ in 0..2 {
        app.graph = file::load_tab(&mut app, inst, 5);
        let g = &app.graph;
        let on = |id: u64, k: &str| g.node(id).unwrap().text(k);
        let from = |id: u64, k: &str| g.input_of(id, port(g.node(id).unwrap().op, k).unwrap()).map(|f| f.0);
        assert_eq!((on(1, "args"), on(3, "args")), ("--act int8 --act-blocks bf16,int8".to_owned(), "--act bf16".to_owned()));
        assert_eq!((from(6, "te"), from(8, "model"), from(9, "vae")), (Some(2), Some(1), Some(3)));
        // (a type that came over a wire goes into the loader's line, through a text in front of it)
        let front = from(2, "args").unwrap();
        assert_eq!((on(front, "text"), g.input_of(front, 0).map(|f| f.0)), ("--act {activation}".to_owned(), Some(4)));
        let times = from(7, "length").unwrap();
        assert_eq!((on(times, "expression"), g.input_of(times, 0).map(|f| f.0), g.nodes.len()), ("a * 24".to_owned(), Some(5), 11));
        assert!([6, 7, 8, 9].iter().all(|id| ["activation", "activation_blocks", "seconds"].iter().all(|k| !g.node(*id).unwrap().params.contains_key(*k))));
        std::fs::write(&path, file::workflow_bytes(&app).unwrap().0).unwrap();
    }
}
