use super::*;
use crate::mesh::raster::{self, View};
use crate::mesh::{self, Shade, splat};

/// The inputs of a node with a wire, by what they go by, and where from.
fn fed(g: &Graph, id: u64) -> Vec<(&'static str, u64, usize)> {
    let d = def(g.node(id).unwrap().op);
    (0..d.inputs.len()).filter_map(|p| g.input_of(id, p).map(|(f, o)| (slot_id(&d.inputs[p]), f, o))).collect()
}

fn by_op(g: &Graph, op: Op) -> Vec<u64> {
    g.nodes.iter().filter(|n| n.op == op).map(|n| n.id).collect()
}

/// Nothing of before is left, and a second time changes nothing.
fn renewed(g: &mut Graph) {
    before::renew(g);
    assert!(g.nodes.iter().all(|n| !before::is(n.op)), "{:?}", g.nodes.iter().map(|n| n.op).collect::<Vec<_>>());
    let state = |g: &Graph| (g.nodes.iter().map(|n| (n.id, n.op, n.params.clone())).collect::<Vec<_>>(), g.wires.clone());
    let was = state(g);
    before::renew(g);
    assert!(state(g) == was, "again changes nothing");
}

/// Pictures and videos each go into the one input there is, what came out of the output of their kind comes out of the one there is.
#[test]
fn a_vision_node_sees_what_it_saw() {
    for (old, new, still, film) in APART {
        // (what enlarges takes pictures alone now)
        let kinds = if old == Op::OldUpscale { 1 } else { 2 };
        for (outs, first, loader) in [(still, if old == Op::OldGeometry { "image_1" } else { "image" }, Op::LoadImage), (film, "video", Op::LoadVideo)].into_iter().take(kinds) {
            let mut g = Graph::default();
            let (model, from, node) = (g.add(if old == Op::OldUpscale { Op::LoadModel } else { Op::LoadVision }, 0.0, 0.0), g.add(loader, 0.0, 0.0), g.add(old, 400.0, 0.0));
            wire(&mut g, (model, 0), node, "model");
            wire(&mut g, (from, 0), node, first);
            set(&mut g, node, &[("score", json!(0.7)), ("near", json!("黑")), ("merge", json!(false)), ("marks", json!([{"object": 1, "x": 0.5, "y": 0.5}])), ("precision", json!({"vision.a": "int8", "dit.a": "int8"}))]);
            g.node_mut(node).unwrap().title = "mine".into();
            // (what takes a video alone, and what takes a picture alone)
            let takers: Vec<(usize, u64)> = outs.iter().map(|(k, now)| (*now, g.add(match def(old).outputs[*k].ty { Ty::Video => Op::TrimVideo, Ty::Image => Op::Scale, Ty::Mask => Op::MaskAdjust, _ => Op::Preview }, 800.0, 0.0))).collect();
            for ((k, _), (_, t)) in outs.iter().zip(&takers) {
                g.connect(node, *k, *t, 0).unwrap();
            }
            // (a wire down the list from what its kind goes by)
            g.wires.reverse();
            renewed(&mut g);
            let n = g.node(node).unwrap();
            assert_eq!((n.op, n.title.as_str(), n.text("activation").as_str()), (new, "mine", if def(new).activation().is_some() { "int8" } else { "" }));
            let kept: Vec<&str> = ["score", "near", "merge", "marks"].into_iter().filter(|k| def(new).widgets.iter().any(|w| w.key() == *k)).collect();
            assert!(kept.iter().all(|k| n.params.get(*k).is_some_and(|v| [json!(0.7), json!("黑"), json!(false)].contains(v) || v.is_array())), "{new:?} {:?}", n.params);
            assert_eq!(fed(&g, node), [("model", model, 0), (if old == Op::OldGeometry { "image_1" } else { "image" }, from, 0)]);
            for (now, t) in takers {
                assert_eq!(g.input_of(t, 0), Some((node, now)), "{new:?} {now}");
            }
        }
    }
}

#[test]
fn a_node_that_saw_both_becomes_two() {
    let mut g = Graph::default();
    let (model, photo, film, who, node) = (g.add(Op::LoadVision, 0.0, 0.0), g.add(Op::LoadImage, 0.0, 0.0), g.add(Op::LoadVideo, 0.0, 0.0), g.add(Op::LoadVideo, 0.0, 0.0), g.add(Op::OldMatte, 400.0, 0.0));
    for (from, o, input) in [(model, 0, "model"), (photo, 0, "image"), (photo, 1, "mask"), (film, 0, "video"), (who, 0, "mask_video")] {
        wire(&mut g, (from, o), node, input);
    }
    set(&mut g, node, &[("colours", json!(false))]);
    let seen: Vec<u64> = (0..4).map(|k| { let t = g.add(Op::Preview, 800.0, 0.0); g.connect(node, k, t, 0).unwrap(); t }).collect();
    renewed(&mut g);
    let both = by_op(&g, Op::VisionMatte);
    assert_eq!((both.len(), both[0]), (2, node));
    assert_eq!(fed(&g, node), [("model", model, 0), ("image", photo, 0), ("mask", photo, 1)]);
    assert_eq!(fed(&g, both[1]), [("model", model, 0), ("image", film, 0), ("mask", who, 0)]);
    assert!(both.iter().all(|id| !g.node(*id).unwrap().flag("colours")));
    assert_eq!(seen.iter().map(|t| g.input_of(*t, 0).unwrap()).collect::<Vec<_>>(), [(node, 0), (node, 1), (both[1], 0), (both[1], 1)]);
    // what had something of each is a list of both
    let mut g = Graph::default();
    let (photo, film, node, save) = (g.add(Op::LoadImage, 0.0, 0.0), g.add(Op::LoadVideo, 0.0, 0.0), g.add(Op::OldDepth, 400.0, 0.0), g.add(Op::SaveFile, 800.0, 0.0));
    wire(&mut g, (photo, 0), node, "image");
    wire(&mut g, (film, 0), node, "video");
    g.connect(node, 2, save, 0).unwrap();
    renewed(&mut g);
    let both = by_op(&g, Op::VisionDepth);
    let (list, _) = g.input_of(save, 0).unwrap();
    assert_eq!((g.input_of(list, 0), g.input_of(list, 1), both.len()), (Some((both[0], 1)), Some((both[1], 1)), 2));
}

#[test]
fn a_pack_lets_a_renewed_node_in_and_out() {
    let mut g = Graph::default();
    let (film, node, see) = (g.add(Op::LoadVideo, 0.0, 0.0), g.add(Op::OldPoses, 400.0, 0.0), g.add(Op::Preview, 800.0, 0.0));
    wire(&mut g, (film, 0), node, "video");
    g.connect(node, 1, see, 0).unwrap();
    g.packs.push(Pack { id: 900, ins: vec![(node, 1), (node, 2)], outs: vec![(node, 1), (node, 2)], ..Pack::default() });
    g.node_mut(node).unwrap().pack = 900;
    renewed(&mut g);
    assert_eq!((&g.packs[0].ins, &g.packs[0].outs, g.input_of(see, 0)), (&vec![(node, 1)], &vec![(node, 0), (node, 1)], Some((node, 0))));
}

#[test]
fn a_voice_has_one_option_for_its_steps() {
    for (model, steps, flow, now) in [("OmniVoice/model.safetensors", 32.0, 10.0, 0.0), ("OmniVoice/model.safetensors", 16.0, 10.0, 16.0), ("VoxCPM2/model.safetensors", 32.0, 10.0, 0.0), ("VoxCPM2/model.safetensors", 16.0, 6.0, 6.0), ("", 32.0, 6.0, 6.0)] {
        let mut g = Graph::default();
        let (load, sound, count, say, out) = (g.add(Op::LoadSpeech, 0.0, 0.0), g.add(Op::LoadAudio, 0.0, 0.0), g.add(Op::Seed, 0.0, 0.0), g.add(Op::OldSpeak, 400.0, 0.0), g.add(Op::Preview, 800.0, 0.0));
        set(&mut g, load, &[("model", json!(model)), ("args", json!(""))]);
        set(&mut g, say, &[("steps", json!(steps)), ("flow", json!(flow)), ("described", json!("an old sailor")), ("control", json!(SEED_RANDOM)), ("precision", json!({"speech.a": "int8"}))]);
        for (from, o, input) in [(load, 0, "model"), (sound, 0, "audio"), (count, 0, "seed")] {
            wire(&mut g, (from, o), say, input);
        }
        g.connect(say, 0, out, 0).unwrap();
        renewed(&mut g);
        let n = g.node(say).unwrap();
        assert_eq!((n.op, n.num("steps"), n.text("described").as_str(), n.seed_random(), n.params.contains_key("flow"), g.node(load).unwrap().text("args").as_str()), (Op::Speak, Some(now), "an old sailor", true, false, "--act int8"), "{model} {steps} {flow}");
        assert_eq!((fed(&g, say), g.input_of(out, 0)), (vec![("model", load, 0), ("audio", sound, 0), ("seed", count, 0)], Some((say, 0))));
    }
    // the one that was wired
    let mut g = Graph::default();
    let (count, say) = (g.add(Op::Seed, 0.0, 0.0), g.add(Op::OldSpeak, 400.0, 0.0));
    wire(&mut g, (count, 0), say, "flow");
    renewed(&mut g);
    assert_eq!(fed(&g, say), [("steps", count, 0)]);
}

#[test]
fn a_sound_or_a_video_is_heard() {
    for (loader, input) in [(Op::LoadAudio, "audio"), (Op::LoadVideo, "video")] {
        let mut g = Graph::default();
        let (from, hear, see) = (g.add(loader, 0.0, 0.0), g.add(Op::OldTranscribe, 400.0, 0.0), g.add(Op::Preview, 800.0, 0.0));
        wire(&mut g, (from, 0), hear, input);
        g.connect(hear, 1, see, 0).unwrap();
        set(&mut g, hear, &[("context", json!("Korat")), ("delay", json!("960"))]);
        renewed(&mut g);
        let n = g.node(hear).unwrap();
        assert_eq!((n.op, n.text("context").as_str(), n.text("delay").as_str()), (Op::Transcribe, "Korat", "960"));
        assert_eq!((fed(&g, hear), g.input_of(see, 0)), (vec![("audio", from, 0)], Some((hear, 1))));
    }
}

/// What a generator wrote as another kind of file is written so by what follows.
#[test]
fn a_file_is_of_the_format_it_was() {
    let mut g = Graph::default();
    let (photo, make, save, see) = (g.add(Op::LoadImage, 0.0, 0.0), g.add(Op::OldPictureAsset, 400.0, 0.0), g.add(Op::SaveMesh, 800.0, 0.0), g.add(Op::Preview, 800.0, 400.0));
    wire(&mut g, (photo, 0), make, "image");
    wire(&mut g, (photo, 1), make, "mask");
    g.connect(make, 0, save, 0).unwrap();
    g.connect(make, 1, see, 0).unwrap();
    set(&mut g, make, &[("format", json!("ply")), ("splat_format", json!("spz")), ("steps", json!(12.0)), ("texture", json!("2048")), ("precision", json!({"dit.w": "int8"}))]);
    renewed(&mut g);
    let n = g.node(make).unwrap();
    assert_eq!((n.op, n.num("steps"), n.text("texture").as_str(), n.params.contains_key("format"), n.params.contains_key("precision")), (Op::PictureAsset, Some(12.0), "2048", false, true));
    assert_eq!((fed(&g, make), g.input_of(save, 0)), (vec![("image", photo, 0), ("mask", photo, 1)], Some((make, 0))));
    let (to, _) = g.input_of(see, 0).unwrap();
    assert_eq!((g.node(to).unwrap().op, g.node(to).unwrap().text("format").as_str(), g.input_of(to, 0)), (Op::SplatConvert, "spz", Some((make, 1))));
    assert_eq!((g.node(save).unwrap().op, g.node(save).unwrap().text("mesh_format").as_str()), (Op::SaveAny, "ply"));
}

/// The pictures a node makes with these files.
fn made(g: &Graph, id: u64, ins: Data, d: &local::Dirs) -> Vec<Option<Data>> {
    let n = g.node(id).unwrap();
    let mut all = vec![None; def(n.op).inputs.len()];
    all[0] = Some(ins);
    local::run_node(def(n.op), &n.params, &all, Default::default(), d).unwrap().outs
}

fn hashes(d: &Option<Data>) -> Vec<u64> {
    let Some(Data::Image(v) | Data::Mask(v)) = d else { panic!("{d:?}") };
    v.iter().map(|p| p.hash).collect()
}

/// What rendered renders the same pictures: as the nodes of before made them, from the renderer itself.
#[test]
fn renders_are_the_same_pictures() {
    let d = std::env::temp_dir().join(format!("korat-before-{}-{}", std::process::id(), fastrand::u64(..)));
    let dirs = local::Dirs { outputs: d.join("output"), temp: d.join("temp"), inputs: d.join("input"), origin: None };
    std::fs::create_dir_all(&dirs.temp).unwrap();
    let s = mesh::shapes::shape(4, [1.0, 0.6, 0.8], 24);
    let file = dirs.temp.join("a.glb");
    mesh::save(&s, &file).unwrap();
    let (s, ring) = (mesh::load(&file).unwrap(), Data::Files(Ty::Mesh, vec![(file, 1)]));
    let b = s.ball();
    // one view
    let mut g = Graph::default();
    let (from, node, see) = (g.add(Op::LoadMesh, 0.0, 0.0), g.add(Op::MeshRender, 400.0, 0.0), g.add(Op::Preview, 800.0, 0.0));
    g.connect(from, 0, node, 0).unwrap();
    g.connect(node, 3, see, 0).unwrap();
    set(&mut g, node, &[("width", json!(72)), ("height", json!(48)), ("yaw", json!(-60.0)), ("pitch", json!(30.0)), ("zoom", json!(1.3)), ("shade", json!("白模")), ("backdrop", json!("#204060")), ("flat", json!(true))]);
    renewed(&mut g);
    assert_eq!((g.node(node).unwrap().op, g.input_of(node, 0), g.input_of(see, 0)), (Op::Render3d, Some((from, 0)), Some((node, 3))));
    let got = made(&g, node, ring.clone(), &dirs);
    let v = View { yaw: -60.0, pitch: 30.0, zoom: 1.3, shade: Shade::Clay, flat: true, ..View::default() };
    let look = |v: View, ground: [u8; 3]| Px::rgba(raster::over(&raster::render_in(&s, &v, &b, 72, 48), ground)).hash;
    assert_eq!([&got[0], &got[2], &got[3]].map(hashes), [vec![look(v, [32, 64, 96])], vec![look(View { shade: Shade::Depth, ..v }, [0; 3])], vec![look(View { shade: Shade::Normal, ..v }, [128, 128, 255])]]);
    // six views: each that went somewhere is one of its own
    let mut g = Graph::default();
    let (from, side, node) = (g.add(Op::LoadMesh, 0.0, 0.0), g.add(Op::Seed, 0.0, 0.0), g.add(Op::MeshViews, 400.0, 0.0));
    g.connect(from, 0, node, 0).unwrap();
    wire(&mut g, (side, 0), node, "side");
    let see: Vec<(usize, u64)> = [1, 4].into_iter().map(|k| { let t = g.add(Op::Preview, 800.0, 0.0); g.connect(node, k, t, 0).unwrap(); (k, t) }).collect();
    set(&mut g, node, &[("side", json!(40)), ("shade", json!("线框"))]);
    renewed(&mut g);
    assert_eq!(by_op(&g, Op::Render3d).len(), 2);
    for (k, t) in see {
        let (n, out) = g.input_of(t, 0).unwrap();
        assert_eq!((out, fed(&g, n)), (0, vec![("model", from, 0), ("width", side, 0), ("height", side, 0)]));
        let (yaw, pitch) = [(-90.0, 0.0), (0.0, 90.0)][usize::from(k == 4)];
        let want = raster::render_in(&s, &View { yaw, pitch, shade: Shade::Wire, flat: true, ..View::default() }, &b, 40, 40);
        assert_eq!(hashes(&made(&g, n, ring.clone(), &dirs)[0]), [Px::rgba(want).hash], "{k}");
    }
    // splats
    let dots = splat::Splats { pos: vec![[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]], size: vec![[0.2; 3]; 2], turn: vec![[0.0, 0.0, 0.0, 1.0]; 2], color: vec![[1.0, 0.0, 0.0, 0.95], [0.0, 0.0, 1.0, 0.95]], ..Default::default() };
    let file = dirs.temp.join("a.ply");
    splat::save(&dots, &file).unwrap();
    let dots = splat::load(&file).unwrap();
    for (up, now) in UPS {
        let mut g = Graph::default();
        let (from, node) = (g.add(Op::LoadFile, 0.0, 0.0), g.add(Op::SplatRender, 400.0, 0.0));
        g.connect(from, 0, node, 0).unwrap();
        set(&mut g, node, &[("width", json!(48)), ("height", json!(48)), ("up", json!(up))]);
        renewed(&mut g);
        assert_eq!((g.node(node).unwrap().text("up").as_str(), g.input_of(node, 0)), (*now, Some((from, 0))));
        let s = match *up { "倒过来" => dots.clone().flipped(), "Z 朝上" => dots.clone().upright(), _ => dots.clone() };
        let want = splat::render_in(&s, &View::default(), &s.ball(), 48, 48);
        assert_eq!(hashes(&made(&g, node, Data::Files(Ty::Splat, vec![(file.clone(), 2)]), &dirs)[0]), [Px::rgba(want).hash], "{up}");
    }
    let _ = std::fs::remove_dir_all(d);
}

#[test]
fn films_of_things_that_turn_and_move() {
    let mut g = Graph::default();
    let (ring, walk, side) = (g.add(Op::LoadMesh, 0.0, 0.0), g.add(Op::LoadFile, 0.0, 0.0), g.add(Op::Seed, 0.0, 0.0));
    let (round, walks, cut) = (g.add(Op::MeshTurntable, 400.0, 0.0), g.add(Op::MotionRender, 400.0, 300.0), g.add(Op::TrimVideo, 800.0, 0.0));
    for (from, to) in [(ring, round), (walk, walks), (round, cut)] {
        g.connect(from, 0, to, 0).unwrap();
    }
    wire(&mut g, (side, 0), walks, "side");
    set(&mut g, round, &[("side", json!(256)), ("seconds", json!(2.0)), ("background", json!("#ffffff"))]);
    renewed(&mut g);
    let of = |id: u64, keys: &[&str]| keys.iter().map(|k| g.node(id).unwrap().text(k)).collect::<Vec<_>>();
    assert_eq!(of(round, &["width", "height", "seconds", "yaw", "pitch", "fps", "zoom", "background", "shade"]), ["256", "256", "2", "0", "15", "30", "1", "#ffffff", "贴图"]);
    assert_eq!(of(walks, &["width", "height", "yaw", "pitch", "background"]), ["768", "768", "35", "18", "#000000"]);
    assert_eq!((fed(&g, walks), g.input_of(cut, 0)), (vec![("model", walk, 0), ("width", side, 0), ("height", side, 0)], Some((round, 0))));
}

/// Choices that are called something else, and options that stood in another order while a wire was a number alone.
#[test]
fn a_file_of_before_is_read_as_it_was_meant() {
    let dir = std::env::temp_dir().join(format!("korat-before-file-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut app = App::new(dir.clone(), std::sync::Arc::new(|| {}));
    app.demo = true;
    let node = |id: u64, op: &str, params: Value| json!({"id": id, "op": op, "x": 0.0, "y": 0.0, "params": params});
    let then = |op: Op, key: &str| inputs_then(op).unwrap().iter().position(|k| *k == key).unwrap();
    let file = json!({"version": 11, "zoom": 1.0, "nodes": [
        node(1, "seed", json!({"seed": 7.0})), node(2, "make-music", json!({"task": "重做一段", "steps": 12.0})), node(3, "make-sound", json!({"task": "从头生成"})), node(4, "text-motion", json!({"text": "walks"})),
        node(5, "load-video", json!({"video": "a.mp4"})), node(6, "vision-depth", json!({"near": "黑", "precision": {"vision.w": "int8"}})), node(7, "trim-video", json!({})),
        node(8, "mesh-transform", json!({"mirror": "前后"})), node(9, "mesh-primitive", json!({"shape": "圆环"})),
    ], "wires": [
        {"from": 1, "out": 0, "to": 2, "port": then(Op::MakeMusic, "seed")}, {"from": 1, "out": 0, "to": 3, "port": then(Op::MakeSound, "steps")}, {"from": 1, "out": 0, "to": 4, "port": then(Op::TextMotion, "seed")},
        {"from": 6, "out": 1, "to": 7, "port": 0}, {"from": 5, "out": 0, "to": 6, "port": 2},
    ]});
    let path = tab_path(&dir, 1, 1);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, file.to_string()).unwrap();
    let g = load_tab(&mut app, 1, 1);
    assert_eq!([2, 3, 4].map(|id| fed(&g, id)), [vec![("seed", 1, 0)], vec![("steps", 1, 0)], vec![("seed", 1, 0)]]);
    let text = |id: u64, key: &str| g.node(id).unwrap().text(key);
    assert_eq!((text(2, "task"), text(2, "steps"), text(3, "task"), text(8, "mirror"), text(9, "shape")), ("局部重绘".into(), "12".into(), "文生音效".into(), "Z".into(), "圆环体".into()));
    let depth = g.node(6).unwrap();
    assert_eq!((depth.op, depth.text("near").as_str(), depth.params.contains_key("precision"), fed(&g, 6)), (Op::VisionDepth, "黑", true, vec![("image", 5, 0)]));
    assert_eq!(fed(&g, 7)[0].1, 6, "a video still");
    // written and read again: a wire that goes by one further down the list is not lost
    app.graph = g;
    app.graph.wires.sort_by_key(|w| w.from != 6);
    let (bytes, _) = workflow_bytes(&app).unwrap();
    std::fs::write(&path, bytes).unwrap();
    let g = load_tab(&mut app, 1, 1);
    assert_eq!((fed(&g, 7)[0].1, fed(&g, 2)), (6, vec![("seed", 1, 0)]));
    let _ = std::fs::remove_dir_all(dir);
}

/// The lists of the inputs of then name what there was: every input there is now, no other.
#[test]
fn the_inputs_of_then_are_those_of_now() {
    for op in [Op::MakeMusic, Op::MakeSound, Op::TextMotion] {
        let mut now: Vec<&str> = def(op).inputs.iter().map(slot_id).collect();
        let mut then = inputs_then(op).unwrap().to_vec();
        assert_ne!(now, then, "{op:?} needs no list");
        now.sort_unstable();
        then.sort_unstable();
        assert_eq!(now, then);
    }
}
