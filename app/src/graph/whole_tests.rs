//! The nodes as a whole: every kind of a release reads into today's with its wires and values, and what the names on the nodes say.

use super::tests::demo_app;
use super::*;

/// The kinds of node a release had, as its files name them: each input by its key and type, each output's type, each widget by its key,
/// kind, own value and (a list's) last choice. `named`: the kinds whose inputs its files name.
pub(super) const RELEASES: [(&str, &str); 2] = [("1.0.0", include_str!("testdata/nodes-1.0.0.json")), ("12-23", include_str!("testdata/nodes-20261223.json"))];

/// A file of each release with every kind of node there was, something wired into each input and every value changed.
pub(super) fn files() -> Vec<(&'static str, Value)> {
    let file = |nodes: &str| {
        let list: Value = serde_json::from_str(nodes).unwrap();
        let kinds = list["nodes"].as_array().unwrap();
        let source = |ty: &str| kinds.iter().find_map(|k| Some((&k["op"], k["out"].as_array()?.iter().position(|o| *o == ty)?)));
        let (mut nodes, mut wires, mut id) = (Vec::new(), Vec::new(), 0);
        for k in kinds {
            id += 1;
            let node = id;
            for (port, i) in k["in"].as_array().unwrap().iter().enumerate() {
                let Some((op, out)) = source(i[1].as_str().unwrap()) else { continue };
                id += 1;
                nodes.push(json!({"id": id, "op": op, "x": 0, "y": id * 10, "params": {}}));
                wires.push(json!({"from": id, "out": out, "to": node, "port": port}));
            }
            let params: serde_json::Map<String, Value> = k["w"].as_array().unwrap().iter().map(|w| (w[0].as_str().unwrap().to_owned(), other(w))).collect();
            let names: Vec<&Value> = if list["named"].as_array().unwrap().contains(&k["op"]) { k["in"].as_array().unwrap().iter().map(|i| &i[0]).collect() } else { Vec::new() };
            nodes.push(json!({"id": node, "op": k["op"], "x": 500, "y": node * 10, "params": params, "ins": names}));
        }
        json!({"version": list["version"], "nodes": nodes, "wires": wires})
    };
    RELEASES.iter().map(|(release, nodes)| (*release, file(nodes))).collect()
}

/// Inputs and options of kinds there still are that went with the models that had them.
const UNREAD: [(&str, &str); 6] = [("load-model", "dit_low"), ("sample", "cfg_low"), ("sample", "layers"), ("text-gen", "audio"), ("load-vision", "probe"), ("load-vision", "detector")];

/// A value of a widget that is not its own one.
fn other(w: &Value) -> Value {
    match w[1].as_str().unwrap() {
        "Int" | "Float" => json!(((w[2].as_f64().unwrap() + 1.0) * 1000.0).round() / 1000.0),
        "Toggle" => json!(!w[2].as_bool().unwrap()),
        "Combo" if !w[3].is_null() => w[3].clone(),
        "Combo" if w[0] == "scheduler" => json!("karras"),
        _ => json!("abc"),
    }
}

/// A file with every kind of node of a release, something wired into each input and every value changed: read by this version, all of it
/// is where it was, and is so again when it was saved and read. (A kind that is another now is so as soon as it is read; what becomes of
/// its wires and values is tested where it is turned, in `before`.)
#[test]
fn workflows_of_every_release_keep_their_wires_and_values() {
    for (release, nodes) in RELEASES {
        let list: Value = serde_json::from_str(nodes).unwrap();
        // (the kinds that are others now have tests of their own, in `before`)
        let kinds: Vec<&Value> = list["nodes"].as_array().unwrap().iter().filter(|k| op_of(k["op"].as_str().unwrap()).is_some_and(|op| !def(op).title.is_empty())).collect();
        // (what a wire of a type comes from: the first kind of node that has it)
        let source = |ty: &str| kinds.iter().find_map(|k| Some((k["op"].clone(), k["out"].as_array()?.iter().position(|o| *o == ty)?))).or((ty == "Any").then(|| (json!("text"), 0)));
        let (mut nodes, mut wires, mut wanted) = (Vec::new(), Vec::new(), Vec::new());
        let mut id = 0;
        for k in &kinds {
            id += 1;
            let node = id;
            let params: serde_json::Map<String, Value> = k["w"].as_array().unwrap().iter().map(|w| (w[0].as_str().unwrap().to_owned(), other(w))).collect();
            let mut fed = Vec::new();
            let read = |key: &str| !UNREAD.contains(&(k["op"].as_str().unwrap(), key));
            for (port, i) in k["in"].as_array().unwrap().iter().enumerate().filter(|(_, i)| read(i[0].as_str().unwrap())) {
                let Some((op, out)) = source(i[1].as_str().unwrap()) else { continue };
                id += 1;
                nodes.push(json!({"id": id, "op": op, "x": 0, "y": id * 10, "params": {}}));
                wires.push(json!({"from": id, "out": out, "to": node, "port": port}));
                fed.push((i[0].as_str().unwrap().to_owned(), id));
            }
            let names: Vec<&Value> = if list["named"].as_array().unwrap().contains(&k["op"]) { k["in"].as_array().unwrap().iter().map(|i| &i[0]).collect() } else { Vec::new() };
            nodes.push(json!({"id": node, "op": k["op"], "x": 500, "y": node * 10, "params": params, "ins": names}));
            wanted.push((k["op"].as_str().unwrap().to_owned(), node, fed, params));
        }
        let version = list["version"].as_u64().unwrap();
        let mut app = demo_app();
        app.demo = false;
        let inst = crate::instances::add(&mut app, "box".into(), crate::conn::ConnSettings::default());
        let path = file::tab_path(&app.data_dir, inst, 5);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, json!({"version": version, "nodes": nodes, "wires": wires}).to_string()).unwrap();
        let g = file::load_tab(&mut app, inst, 5);
        let check = |g: &Graph, when: &str| {
            assert!(g.nodes.iter().all(|n| !before::is(n.op)), "{release}, {when}: {:?}", g.nodes.iter().map(|n| def(n.op).key).filter(|k| op_of(k).is_some_and(before::is)).collect::<Vec<_>>());
            for (op, id, fed, params) in wanted.iter().filter(|w| !op_of(&w.0).is_some_and(before::is)) {
                let n = g.node(*id).unwrap_or_else(|| panic!("{release}, {when}: {op} is gone"));
                // (one of before is another now: see `before`)
                if op_of(op).is_some_and(|op| def(op).title.is_empty()) {
                    assert!(!def(n.op).title.is_empty(), "{release}, {when}: {op} is not renewed");
                    continue;
                }
                assert_eq!(def(n.op).key, op);
                for (key, from) in fed {
                    // (thinking was on or off up to 1.0.0, and is a choice now that takes true and false)
                    let key = if (op.as_str(), key.as_str()) == ("text-gen", "thinking") { "effort" } else { key };
                    // (an option that is in a text generation's line now: over a text of its name)
                    if op == "text-gen" && before::line::gone(Op::TextGen).contains(&key) {
                        let front = g.input_of(*id, port(n.op, before::line::ARGS).unwrap()).unwrap().0;
                        let at = port(g.node(front).unwrap().op, key);
                        assert_eq!(at.and_then(|at| g.input_of(front, at)).map(|f| f.0), Some(*from), "{release}, {when}: {key}");
                        continue;
                    }
                    // (a language model has a loader of its own)
                    let key = if (op.as_str(), key) == ("text-gen", "te") { before::line::LLM } else { before::input_now(n.op, key) };
                    // (a latent's length was in seconds: what was wired in goes through an expression that makes frames of them)
                    if (op.as_str(), key) == ("empty-latent", "seconds") {
                        let times = g.input_of(*id, port(n.op, "length").unwrap()).map(|f| f.0).unwrap();
                        assert_eq!((g.node(times).unwrap().text("expression").as_str(), g.input_of(times, 0).map(|f| f.0)), ("a * 24", Some(*from)), "{release}, {when}");
                        continue;
                    }
                    // (what had only a name then has a key now, and is called the same)
                    let at = g.wires.iter().find(|w| w.from == *from).map(|w| &def(n.op).inputs[w.port]);
                    assert!(at.is_some_and(|d| d.key == key || d.name == key), "{release}, {when}: {op}'s input {key} is {:?}", at.map(|d| d.key));
                }
                for (key, v) in params {
                    let (key, v) = match (op.as_str(), key.as_str()) {
                        unread if UNREAD.contains(&unread) => continue,
                        // (the acceleration moved to the samplers the model feeds: none here)
                        ("load-model", "accel") => continue,
                        // (a preset by its name: the thresholds it had)
                        ("sample", "accel") => {
                            assert_eq!(n.text("cache_blocks"), match v.as_str() { Some("轻") => "0, 0, 0.08", Some("中") => "0, 0, 0.12", Some("强") => "0, 0, 0.18", _ => "" }, "{release}, {when}");
                            continue;
                        }
                        // (in its line, or past the wire that holds: `before::line`)
                        ("text-gen" | "llm-serve", key) if key == "thinking" || before::line::gone(n.op).contains(&key) => {
                            assert!(!n.params.contains_key(key), "{release}, {when}: {key}");
                            continue;
                        }
                        ("empty-latent", "seconds") => {
                            assert_eq!(n.num("length").map(|l| (l % 17.0, l >= v.as_f64().unwrap() * 24.0)), Some((5.0, true)), "{release}, {when}");
                            continue;
                        }
                        // (a gateway of its own as the tool's folder parameter is there always now)
                        ("mcp-tool", "output_dir") => continue,
                        (_, key) if super::before::choice_now(n.op, key, v).is_some() => (key, super::before::choice_now(n.op, key, v).unwrap()),
                        (_, key) => (key, v.clone()),
                    };
                    assert_eq!(n.params.get(key), Some(&before::called_now(n.op, key, v)), "{release}, {when}: {op}'s {key}");
                }
            }
        };
        check(&g, "read");
        app.graph = g;
        let (bytes, _) = workflow_bytes(&app).unwrap();
        std::fs::write(&path, bytes).unwrap();
        check(&file::load_tab(&mut app, inst, 5), "saved and read again");
        let _ = std::fs::remove_dir_all(&app.data_dir);
    }
}

/// The nodes of before are read as the releases had them: a wire of theirs is a number into these inputs, by the options' order.
#[test]
fn nodes_of_before_are_as_they_were() {
    let mut other = Vec::new();
    for (release, nodes) in RELEASES {
        let list: Value = serde_json::from_str(nodes).unwrap();
        for k in list["nodes"].as_array().unwrap() {
            let Some(d) = Some(Op::named(k["op"].as_str().unwrap())).filter(|op| before::is(*op)).map(def) else { continue };
            // (these two had fewer inputs in some of them: `file::ports_now`)
            if [Op::EncodeWan, Op::OldUpscale].contains(&d.op) {
                continue;
            }
            let mut same = |what: &str, own: Vec<String>, then: Vec<String>| {
                // (what came after a release came at the end)
                if !own.starts_with(&then) || (what == "outputs" && own != then) {
                    other.push(format!("{release}: {}'s {what}: {own:?}, then {then:?}", d.key));
                }
            };
            let of = |list: &Value, i: usize| list.as_array().unwrap().iter().map(|x| x[i].as_str().unwrap().to_owned()).collect::<Vec<_>>();
            same("inputs", d.inputs.iter().map(|s| if s.key.is_empty() { s.name } else { s.key }.to_owned()).collect(), of(&k["in"], 0));
            same("outputs", d.outputs.iter().map(|s| if s.ty == Ty::Held("conditioning") { "Cond".into() } else { format!("{:?}", s.ty) }).collect(), k["out"].as_array().unwrap().iter().map(|t| t.as_str().unwrap().to_owned()).collect());
            same("options", d.widgets.iter().map(|w| w.key().to_owned()).collect(), of(&k["w"], 0));
        }
    }
    assert!(other.is_empty(), "{}", other.join("\n"));
}

/// An Upscale's wires of a file without its inputs' names: of before it took videos, or since.
#[test]
fn an_upscale_of_before_its_videos() {
    let mut app = demo_app();
    let inst = crate::instances::add(&mut app, "box".into(), crate::conn::ConnSettings::default());
    let path = file::tab_path(&app.data_dir, inst, 5);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let mut read = |fam: &str, wires: Value| {
        let nodes = json!([{"id": 1, "op": "upscale-ksr", "x": 0, "y": 0, "params": {"_fam": fam}}, {"id": 2, "op": "seed", "x": 0, "y": 0, "params": {}}, {"id": 3, "op": "load-video", "x": 0, "y": 0, "params": {}}, {"id": 4, "op": "text", "x": 0, "y": 0, "params": {}}]);
        std::fs::write(&path, json!({"version": 10, "nodes": nodes, "wires": wires}).to_string()).unwrap();
        let g = file::load_tab(&mut app, inst, 5);
        ["image", "creativity", "seed", "scale"].map(|k| g.input_of(1, port(Op::Upscale, k).unwrap()).map(|f| f.0))
    };
    let to = |from: u64, port: usize| json!({"from": from, "out": 0, "to": 1, "port": port});
    assert_eq!(read("ksr", json!([to(2, 4), to(4, 5)])), [None, None, Some(2), Some(4)]);
    // (a video is nothing it takes any more)
    assert_eq!(read("seedvr", json!([to(3, 3), to(2, 5)])), [None, None, Some(2), None]);
    assert_eq!(read("", json!([to(2, 5), to(4, 6)])), [None, None, Some(2), Some(4)]);
}

/// A label's word for 0 or for nothing goes where the value stands, in either language.
#[test]
fn a_label_and_its_word_for_nothing() {
    for (label, name, rest) in [
        ("步数（0 自动）", "步数", Some("自动")),
        ("时长（秒，0 自动）", "时长（秒）", Some("自动")),
        ("面数（0 = 自动）", "面数", Some("自动")),
        ("配哪些（空：由模型定）", "配哪些", Some("由模型定")),
        ("Steps (0: auto)", "Steps", Some("auto")),
        ("Smoothing (frames, 0: none)", "Smoothing (frames)", Some("none")),
        ("Lyrics (empty: no vocals)", "Lyrics", Some("no vocals")),
        ("时长（秒）", "时长（秒）", None),
        ("补洞（最多几条边）", "补洞（最多几条边）", None),
        ("CFG", "CFG", None),
    ] {
        let got = name_and_rest(label);
        assert_eq!((&*got.0, got.1), (name, rest));
    }
    // (what an option says of 0, it says in every node's label alike, and in English as in Chinese)
    for d in defs() {
        for w in &d.widgets {
            let (label, english) = (w.label(), crate::i18n::english(w.label()));
            let (zh, en) = (name_and_rest(label), name_and_rest(&english));
            assert_eq!(zh.1.is_some(), en.1.is_some(), "{}: {label} / {english}", d.key);
            assert!(zh.1.is_none_or(|r| !r.starts_with(['=', '为', '是'])), "{}: {label}", d.key);
        }
    }
}

/// A folder with files of many kinds: each loader lists its own, and every file is some loader's alone (a PDF's pages are pictures too).
#[test]
fn each_loader_lists_its_own_files() {
    let app = demo_app();
    let dir = app.inputs_dir();
    std::fs::create_dir_all(&dir).unwrap();
    let files = ["a.png", "b.heic", "c.mp4", "d.wav", "e.FLAC", "f.glb", "g.fbx", "h.spz", "i.bvh", "j.srt", "k.pdf", "l.mid", "m.txt", "n.tiff"];
    for f in files {
        std::fs::write(dir.join(f), b"x").unwrap();
    }
    std::fs::write(dir.join("o.ply"), b"ply\nproperty float x\n").unwrap();
    std::fs::write(dir.join("p.ply"), b"ply\nproperty float f_dc_0\n").unwrap();
    std::fs::write(dir.join(".DS_Store"), b"x").unwrap();
    let list = |kind: &str| input_files(&dir, kind);
    assert_eq!(list("image"), ["a.png", "b.heic", "k.pdf", "n.tiff"]);
    assert_eq!(list("video"), ["c.mp4"]);
    assert_eq!(list("audio"), ["d.wav", "e.FLAC"]);
    assert_eq!(list("mesh"), ["f.glb", "g.fbx", "o.ply"]);
    assert_eq!(list("file"), ["h.spz", "i.bvh", "j.srt", "k.pdf", "l.mid", "m.txt", "p.ply"]);
    // (and a file dropped on the window goes where it is listed)
    for (kind, op) in [("image", Op::LoadImage), ("video", Op::LoadVideo), ("audio", Op::LoadAudio), ("mesh", Op::LoadMesh), ("file", Op::LoadFile)] {
        for f in list(kind).iter().filter(|f| kind != "image" || !f.ends_with("pdf")) {
            assert_eq!(loader_of(&dir.join(f)), Some(op), "{f}");
        }
    }
    let _ = std::fs::remove_dir_all(&app.data_dir);
}

/// A file dropped on a loader of its kind goes into that one, else into the one selected, else into a new one where it was dropped.
#[test]
fn a_dropped_file_goes_where_it_was_dropped() {
    let mut app = demo_app();
    let from = app.data_dir.join("elsewhere");
    std::fs::create_dir_all(&from).unwrap();
    let put = |f: &str| {
        std::fs::write(from.join(f), f).unwrap();
        from.join(f)
    };
    let (sound, other) = (app.graph.add(Op::LoadAudio, 0.0, 0.0), app.graph.add(Op::LoadAudio, 1000.0, 0.0));
    app.graph.select(other);
    let file = |app: &mut App, id: u64| {
        for _ in 0..200 {
            app.tick();
            if !app.graph.node(id).unwrap().input_file().is_empty() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        app.graph.node(id).unwrap().input_file()
    };
    // (on the first, though the other is selected)
    drop_files(&mut app, vec![put("a.wav")], Some((20.0, 20.0)));
    assert_eq!(file(&mut app, sound), "a.wav");
    // (on the ground: the selected one; and a second file a node of its own, there)
    drop_files(&mut app, vec![put("b.wav"), put("c.wav")], Some((500.0, 700.0)));
    assert_eq!(file(&mut app, other), "b.wav");
    let new = app.graph.nodes.last().unwrap();
    let (id, at) = (new.id, (new.x, new.y));
    assert_eq!((file(&mut app, id).as_str(), at), ("c.wav", (500.0, 700.0)));
    // (a video on a sound's loader: one of its own there)
    app.graph.sel.clear();
    drop_files(&mut app, vec![put("d.mp4")], Some((20.0, 20.0)));
    assert_eq!(app.graph.nodes.last().map(|n| (n.op, n.x)), Some((Op::LoadVideo, 20.0)));
    let _ = std::fs::remove_dir_all(&app.data_dir);
}

/// A model is told a list's choices in English, gives one so (or as the list has it), and the node gets its own.
#[test]
fn a_model_is_told_choices_in_english() {
    let mut app = demo_app();
    let (tool_node, speak) = (app.graph.add(Op::McpTool, 0.0, 0.0), app.graph.add(Op::Speak, 400.0, 0.0));
    app.graph.connect(tool_node, 0, speak, widget_input(Op::Speak, "sex").unwrap()).unwrap();
    let params = tool::params(&app.graph, tool_node);
    assert_eq!(params[0].is.schema, json!({"type": "string", "enum": ["Auto", "Male", "Female"], "default": "Auto"}));
    let given = |v: &str| tool::values(&params, &json!({"sex": v}), &app.data_dir, &|_| Err(String::new()), &crate::tool_words::Words::builtin()).unwrap();
    for v in ["Female", "女"] {
        assert!(matches!(&given(v)[0], Some(Data::Text(t)) if *t == ["女"]), "{v}");
    }
}

/// What the nodes follow is worked out again after every change it goes by, and only then.
#[test]
fn the_families_are_worked_out_after_a_change_alone() {
    let mut app = demo_app();
    let c = add_chain(&mut app.graph, 0.0, 0.0, "moss");
    let (vision, cut) = (app.graph.add(Op::LoadVision, 0.0, 900.0), app.graph.add(Op::VisionSegment, 400.0, 900.0));
    app.graph.connect(vision, 0, cut, 0).unwrap();
    let shown = |app: &App| app.graph.nodes.iter().map(|n| (n.id, n.family(), n.lacks.clone(), n.params.clone())).collect::<Vec<_>>();
    let settled = |app: &mut App, what: &str| {
        for _ in 0..4 {
            refresh_families(app);
        }
        assert!(app.graph.refreshed.is_some(), "{what}: never settles");
        let was = shown(app);
        follow::refresh(app);
        assert_eq!(shown(app), was, "{what}");
    };
    settled(&mut app, "a new graph");
    let state = app.graph.node(c.smp).unwrap().params.state;
    refresh_families(&mut app);
    assert_eq!(app.graph.node(c.smp).unwrap().params.state, state, "nothing changed: nothing is touched");
    set_param(&mut app, c.model, "dit", json!("krea2_turbo_bf16.safetensors"));
    settled(&mut app, "another model");
    assert_eq!(app.graph.node(c.smp).unwrap().family(), "krea");
    let film = app.graph.add(Op::LoadVideo, 0.0, 1200.0);
    app.graph.connect(film, 0, cut, port(Op::VisionSegment, "image").unwrap()).unwrap();
    settled(&mut app, "a wire");
    assert!(!app.graph.node(cut).unwrap().lacks.contains("marks"));
    app.graph.disconnect(cut, port(Op::VisionSegment, "image").unwrap());
    settled(&mut app, "a wire less");
    assert!(app.graph.node(cut).unwrap().lacks.contains("marks"));
    app.conn.models["diffusion_models"] = json!([]);
    settled(&mut app, "other models");
    assert_eq!(app.graph.node(c.smp).unwrap().family(), "krea", "its encoder's, which is what it was last for");
    for op in [Op::Speak, Op::TextGen, Op::MoveFigure, op_of("api-kling-v3").unwrap_or(Op::Upscale)] {
        app.graph.add(op, 0.0, 0.0);
        settled(&mut app, def(op).key);
    }
}

/// Every scene of the demo is there: its nodes' inputs are found by name, and what it wires goes together.
#[test]
fn every_demo_scene_loads() {
    let source = include_str!("../demo.rs");
    let mut names: Vec<&str> = source.split('"').skip(1).step_by(2).filter(|s| s.starts_with("graph") && s.len() < 40 && !s.ends_with('-') && s.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')).collect();
    names.sort_unstable();
    names.dedup();
    assert!(names.len() > 40, "{names:?}");
    let mut wrong = Vec::new();
    for name in names {
        let mut app = demo_app();
        if let Err(e) = crate::demo::load(&mut app, name) {
            wrong.push(format!("{name}: {e}"));
        }
        let _ = std::fs::remove_dir_all(&app.data_dir);
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}
