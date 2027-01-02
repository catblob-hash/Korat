//! Requests in the library's nodes, and what the runner is given.

use super::*;

fn asked(nodes: Value, outputs: &[(&str, usize)]) -> Result<(Prompt, Names), Refused> {
    let outputs: Vec<Value> = outputs.iter().map(|(n, k)| json!([n, k])).collect();
    expand(serde_json::from_value(json!({"protocol": 1, "nodes": nodes, "outputs": outputs})).unwrap())
}

/// A node, asked for these outputs, with what its loader and its pictures or its video are.
fn one(ty: &str, family: &str, inputs: Value, outputs: &[usize]) -> (Prompt, Names) {
    let nodes = json!({
        "n": {"type": ty, "family": family, "inputs": inputs},
        "l": {"type": "load-vision", "inputs": {"model": "x"}},
        "p": {"type": "image", "inputs": {"data": []}},
        "f": {"type": "media", "inputs": {"kind": "video", "data": "data:,"}},
        "a": {"type": "media", "inputs": {"kind": "audio", "data": "data:,"}},
    });
    asked(nodes, &outputs.iter().map(|k| ("n", *k)).collect::<Vec<_>>()).unwrap()
}

/// A node of the runner's as JSON.
fn node(p: &Prompt, id: &str) -> Value {
    let n = p.nodes.get(id).unwrap_or_else(|| panic!("no {id} in {:?}", p.nodes.keys()));
    json!([n.ty, n.inputs])
}

#[test]
fn a_chain_is_the_runners_with_its_models_encoder() {
    let chain = |family: &str| {
        json!({
            "m": {"type": "load-model", "family": family, "inputs": {"dit": "a", "loras": [["l", 0.5]]}},
            "t": {"type": "load-te", "family": family, "inputs": {"te": "b"}},
            "v": {"type": "load-vae", "family": family, "inputs": {}},
            "e": {"type": "text-encode", "family": family, "inputs": {"te": ["t", 0], "prompt": "a cat", "precision": {"te.w": "int8"}}},
            "s": {"type": "sample", "family": family, "inputs": {"model": ["m", 0], "positive": ["e", 0], "seed": 7, "accel": {"preset": "light"}, "precision": {"dit.w": "int4"}}},
            "d": {"type": "vae-decode", "family": family, "inputs": {"latent": ["s", 0], "vae": ["v", 0]}},
        })
    };
    for (family, encoder) in [("qwen", "encode-qwen"), ("moss", "encode-moss"), ("krea", "encode-krea"), ("anima", "encode-anima"), ("ideogram", "encode-ideogram"), ("zimage", "encode-zimage"), ("h3v", "encode-h3"), ("h3", "encode-h3"), ("ltx25", "encode-ltx")] {
        let (p, _) = asked(chain(family), &[("d", 0)]).unwrap();
        assert_eq!(p.nodes["e"].ty, encoder, "{family}");
    }
    let (p, names) = asked(chain("qwen"), &[("d", 0)]).unwrap();
    assert_eq!((p.outputs.clone(), p.protocol), (vec![("d".to_owned(), 0)], 0));
    // (what a node sets of its model goes to a loader of its own, and what else uses the loader keeps it as it was)
    assert_eq!(node(&p, "e"), json!(["encode-qwen", {"te": ["t/e", 0], "prompt": "a cat"}]));
    assert_eq!(node(&p, "t/e"), json!(["load-te", {"te": "b", "precision": {"te.w": "int8"}}]));
    assert_eq!(node(&p, "s"), json!(["sample", {"model": ["m/s", 0], "positive": ["e", 0], "seed": 7}]));
    assert_eq!(node(&p, "m/s"), json!(["load-model", {"dit": "a", "loras": [["l", 0.5]], "accel": {"preset": "light"}, "precision": {"dit.w": "int4"}}]));
    assert_eq!(node(&p, "m"), json!(["load-model", {"dit": "a", "loras": [["l", 0.5]]}]));
    let mut ev = json!({"event": "node", "node": "m/s"});
    names.told(&mut ev);
    assert_eq!(ev["node"], "m");
    // (an encoder that goes nowhere yet)
    let mut lost = chain("qwen");
    lost["e"]["family"] = json!("");
    let why = asked(lost, &[("d", 0)]).unwrap_err();
    assert_eq!(why.node, "e");
}

/// MiniMax H3: the shifts are the model's, asked for before the sampler; a first frame goes by its name from either slot of the model that goes from it,
/// and the other's pictures are references.
/// What a node sets of its model beyond the file: the thresholds as they are written, and what a request written by hand says of its precision.
#[test]
fn a_model_computes_and_reuses_as_its_node_says() {
    let of = |ty: &str, on: &str, more: Value| {
        let mut inputs = json!({on: ["l", 0]});
        inputs.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        asked(json!({"l": {"type": "load-model", "inputs": {}}, "n": {"type": ty, "family": "qwen", "inputs": inputs}}), &[("n", 0)])
    };
    let loader = |ty: &str, on: &str, more: Value| {
        let (p, _) = of(ty, on, more).unwrap();
        let own = p.nodes.iter().find(|(k, n)| k.starts_with("l/") && !n.inputs.is_empty()).map(|(_, n)| json!(n.inputs));
        assert!(!p.nodes.iter().any(|(k, n)| !k.starts_with('l') && ["precision", "cache_blocks", "cache_steps"].iter().any(|x| n.inputs.contains_key(*x))), "{:?}", p.nodes);
        own.unwrap_or(Value::Null)
    };
    // nothing said: the loader as it is
    assert_eq!(loader("sample", "model", json!({"cache_blocks": "", "cache_steps": " "})), Value::Null);
    assert_eq!(loader("sample", "model", json!({"precision": {"dit.a": "int8"}, "cache_blocks": "0, 0.1", "cache_steps": "0，0, .2,"})), json!({"precision": {"dit.a": "int8"}, "accel": {"preset": "off", "cache": {"blocks": [0.0, 0.1], "steps": [0.0, 0.0, 0.2]}}}));
    assert_eq!(loader("sample", "model", json!({"cache_steps": [0, 0.3]})), json!({"accel": {"preset": "off", "cache": {"steps": [0.0, 0.3]}}}));
    let refused = |more: Value| { let r = of("sample", "model", more).unwrap_err(); assert_eq!(r.node, "n"); r.why };
    // the scales of the steps: as many as there are, where that is said
    let scales = |more: Value| of("sample", "model", more).unwrap().0.nodes["n"].inputs.get("cfgs").cloned();
    assert_eq!(scales(json!({"cfgs": "", "steps": 8})), None);
    for fits in [json!({"cfgs": "5, 5, 1", "sigmas": "0.9, 0.6, 0.3"}), json!({"cfgs": "5, 5, 1", "sigmas": "0.9, 0.6, 0.3, 0", "steps": 8}), json!({"cfgs": "5, 5, 1", "steps": 3}), json!({"cfgs": "5, 5, 1", "steps": 0}), json!({"cfgs": "5, 5, 1", "steps": 8, "start_step": 5})] {
        assert_eq!(scales(fits.clone()), Some(json!([5.0, 5.0, 1.0])), "{fits}");
    }
    assert!(refused(json!({"cfgs": "5, 5, 1", "sigmas": "0.9, 0.3"})).contains("3 个值，自定义 Sigmas 是 2 步"));
    assert!(refused(json!({"cfgs": "5, 5", "steps": 8})).contains("步数是 8") && refused(json!({"cfgs": "5; 5"})).contains("「5; 5」"));
    assert_eq!(loader("text-encode", "te", json!({"precision": {"te.w": "int4", "te.a": "fp16"}})), json!({"precision": {"te.w": "int4", "te.a": "fp16"}}));
    for bad in ["0.1, x", "11", "-0.1"] {
        let why = of("sample", "model", json!({"cache_blocks": bad})).unwrap_err();
        assert_eq!((why.node.as_str(), why.why.contains('「') || why.why.contains("10")), ("n", true), "{bad}: {}", why.why);
    }
}

/// What a model computes in is its loader's line of options: for every part it has, the blocks of a DiT, its attention, whether its kernels may round otherwise. What a request by hand says of a node
/// goes over it. A line that cannot be read stops the run before anything is loaded.
#[test]
fn a_loader_says_what_its_model_computes_in() {
    let of = |ty: &str, args: Value| asked(json!({"w": {"type": "text", "inputs": {"value": ["--act fp16", "--free-rounding"]}}, "g": {"type": "text-gen", "inputs": {"llm": ["x", 0]}}, "x": {"type": "load-llm", "inputs": {}},
        "l": {"type": ty, "family": "qwen", "inputs": {"args": args}}}), &[("l", 0)]);
    let loads = |ty: &str, args: Value| node(&of(ty, args).unwrap().0, "l")[1].clone();
    for (ty, parts) in [("load-model", &["dit"][..]), ("load-te", &["te", "vision"]), ("load-vision", &["vision"]), ("load-speech", &["speech"]), ("load-music-model", &["planner", "dit"])] {
        let all: Value = parts.iter().flat_map(|p| [(format!("{p}.a"), json!("fp16")), (format!("{p}.rounding"), json!("free"))]).collect::<Map<_, _>>().into();
        for args in [json!("--act fp16 --free-rounding"), json!(["w", 0])] {
            assert_eq!(loads(ty, args), json!({"precision": all}), "{ty}");
        }
        assert_eq!(loads(ty, json!("")), json!({}), "{ty}");
    }
    assert_eq!(loads("load-model", json!("--act bf16 --act-blocks bf16,INT8 --attn int8")), json!({"precision": {"dit.a": "bf16", "dit.blocks": ["bf16", "int8"], "attn": "int8"}}));
    assert_eq!(loads("load-vae", json!("--free-rounding")), json!({"precision": {"vae.rounding": "free"}}));
    for (ty, args, why) in [
        ("load-model", json!("--act int9"), "--act 只能写"), ("load-te", json!("--attn int8"), "没有 --attn 这个启动参数"), ("load-vae", json!("--act int8"), "VAE 只有一种激活值格式"), ("load-llm", json!("--act int8"), "没有 --act 这个启动参数"),
        ("load-llm", json!(["g", 1]), "要在运行前就知道"), ("load-model", json!(["g", 1]), "要在运行前就知道"),
    ] {
        let e = of(ty, args.clone()).unwrap_err();
        assert!(e.node == "l" && e.why.contains(why), "{ty} {args}: {e:?}");
    }
    let (p, _) = asked(json!({"l": {"type": "load-model", "inputs": {"dit": "a", "args": "--act int8 --attn int8"}}, "s": {"type": "sample", "family": "qwen", "inputs": {"model": ["l", 0], "precision": {"dit.a": "fp16"}}}}), &[("s", 0)]).unwrap();
    assert_eq!(node(&p, "l/s")[1]["precision"], json!({"dit.a": "fp16", "attn": "int8"}));
}

#[test]
fn a_shift_is_the_models_and_a_first_picture_the_first_frame() {
    let of = |family: &str, kind: &str, sample: Value, given: Value| {
        let mut nodes = json!({
            "m": {"type": "load-model", "family": family, "inputs": {"dit": "a", "loras": [["l", 0.8]]}},
            "p": {"type": "image", "inputs": {"data": []}},
            "e": {"type": "text-encode", "family": family, "kind": kind, "inputs": {"te": ["t", 0], "prompt": "the sun sets"}},
            "t": {"type": "load-te", "inputs": {}},
            "s": {"type": "sample", "family": family, "kind": kind, "inputs": {"model": ["m", 0], "positive": ["e", 0], "precision": {"dit.w": "int4"}}},
        });
        nodes["s"]["inputs"].as_object_mut().unwrap().extend(sample.as_object().unwrap().clone());
        nodes["e"]["inputs"].as_object_mut().unwrap().extend(given.as_object().unwrap().clone());
        asked(nodes, &[("s", 0)]).unwrap().0
    };
    let p = of("h3", "", json!({"steps": 0, "shift": 0.0}), json!({"image_1": ["p", 0], "image_2": ["p", 0]}));
    assert_eq!(node(&p, "s"), json!(["sample", {"model": ["m/s", 0], "positive": ["e", 0]}]), "0: its own");
    assert_eq!(node(&p, "e"), json!(["encode-h3", {"te": ["t", 0], "prompt": "the sun sets", "image_1": ["p", 0], "image_2": ["p", 0], "exact": true}]));
    let p = of("h3v", "first", json!({"shift": 10.0, "audio_shift": 4.0}), json!({"image_1": ["p", 0], "last_image": ["p", 0]}));
    assert_eq!(node(&p, "s")[1]["model"], json!(["s/model", 0]));
    // (what the sampler sets of the model, its precision too, is on the one loader behind it)
    assert_eq!(node(&p, "s/model"), json!(["model-params", {"model": ["m/s", 0], "shift": 10.0, "audio_shift": 4.0}]));
    assert_eq!(node(&p, "m/s"), json!(["load-model", {"dit": "a", "loras": [["l", 0.8]], "precision": {"dit.w": "int4"}}]));
    let given = |p: &Prompt| node(p, "e")[1].as_object().unwrap().keys().filter(|k| k.contains("image")).cloned().collect::<Vec<_>>();
    assert_eq!(given(&p), ["first_image", "last_image"]);
    assert_eq!(given(&of("h3v", "first", json!({}), json!({"first_image": ["p", 0]}))), ["first_image"], "wired while the file could have been either");
    assert_eq!(given(&of("h3v", "ref", json!({}), json!({"image_1": ["p", 0], "image_2": ["p", 0]}))), ["image_1", "image_2"]);
    assert_eq!(given(&of("h3v", "", json!({}), json!({"image_1": ["p", 0]}))), ["image_1"]);
}

#[test]
fn what_cannot_be_is_said_with_its_node() {
    let why = |nodes: Value, out: (&str, usize)| asked(nodes, &[out]).unwrap_err();
    assert_eq!(why(json!({"x": {"type": "no-such-node"}}), ("x", 0)).node, "x");
    assert_eq!(why(json!({"s": {"type": "sample", "inputs": {}}}), ("s", 3)).node, "s");
    assert_eq!(why(json!({"s": {"type": "sample", "inputs": {}}}), ("t", 0)).node, "t");
    assert_eq!(why(json!({"a/b": {"type": "sample", "inputs": {}}}), ("a/b", 0)).node, "a/b");
}

/// The masks of a picture are joined after the model: asking for them joined or apart does not run it again.
#[test]
fn segments_are_joined_apart_from_the_model() {
    let of = |input: &str, merge: bool| json!({"model": ["l", 0], "image": [input, 0], "words": "cat", "merge": merge, "like": true});
    let (joined, names) = one("segmentation", "", of("p", true), &[0, 1]);
    let (apart, _) = one("segmentation", "", of("p", false), &[0]);
    assert_eq!(node(&joined, "n/found"), node(&apart, "n"), "the same work");
    assert_eq!(node(&joined, "n"), json!(["join-masks", {"masks": ["n/found", 0], "told": ["n/found", 2]}]));
    assert_eq!(joined.outputs, [("n".to_owned(), 0), ("n/found".to_owned(), 2)]);
    // (what is told of either is told of the one node)
    let told = |mut ev: Value| {
        names.told(&mut ev);
        ev
    };
    assert_eq!(told(json!({"event": "output", "node": "n/found", "output": 2})), json!({"event": "output", "node": "n", "output": 1}));
    assert_eq!(told(json!({"event": "node_done", "node": "n/found", "ms": 5})), json!({"event": "node_done", "node": "n", "ms": 5}));
    let (film, _) = one("segmentation", "", of("f", true), &[0, 1, 2]);
    assert_eq!(node(&film, "n"), json!(["vision-segment", {"model": ["l", 0], "video": ["f", 0], "words": "cat", "merge": true}]));
    assert_eq!(film.outputs.iter().map(|o| o.1).collect::<Vec<_>>(), [1, 2, 3]);
}

#[test]
fn what_enlarges_and_what_moves_a_figure() {
    let of = |ty: &str, family: &str, inputs: Value| node(&one(ty, family, inputs, &[0]).0, "n");
    assert_eq!(of("upscale", "ksr", json!({"image": ["p", 0], "scale": "2"})), json!(["upscale-ksr", {"image": ["p", 0], "scale": "2"}]));
    // (0 is the model's own)
    assert_eq!(of("move-figure", "scail2", json!({"image": ["p", 0], "video": ["f", 0], "seconds": 0.0, "steps": 0, "cfg": 1.0})), json!(["move-figure", {"image": ["p", 0], "video": ["f", 0], "cfg": 1.0, "exact": true}]));
}

#[test]
fn a_language_model_is_told_how_to_think() {
    let of = |v: Value| node(&one("text-gen", "", v, &[0, 1]).0, "n");
    let line = "--temp 0.5 --reasoning-effort off";
    assert_eq!(of(json!({"llm": ["l", 0], "args": line})), json!(["text-gen", {"te": ["l", 0], "args": line}]));
    // (one that cannot be read stops the run before anything is loaded, whether it is written on the node or comes over a wire; what a model is loaded with is its loader's to say)
    let nodes = |loader: &str, args: Value| json!({"l": {"type": "load-llm", "inputs": {"model": "m", "args": loader}}, "w": {"type": "text", "inputs": {"value": "--tmp 1"}}, "g": {"type": "text-gen", "inputs": {"llm": ["l", 0], "prompt": "hi", "args": args}}});
    for (loader, args, at, why) in [
        ("", json!("--tmp 1"), "g", "没有 --tmp 这个启动参数，是不是 --temp？"), ("", json!(["w", 0]), "g", "没有 --tmp 这个启动参数，是不是 --temp？"),
        ("", json!("--spec mtp:3"), "g", "--spec 要写在「加载 LLM」的启动参数里：它是加载模型时定下的"), ("--dense int9", json!(""), "l", "--dense 要写权重格式，或者 权重/激活值：bf16, fp16, int8, fp8, int4；GGUF 的权重不转换写 file"),
    ] {
        let e = asked(nodes(loader, args), &[("g", 1)]).unwrap_err();
        assert_eq!((e.node.as_str(), e.why.as_str()), (at, why));
    }
    // (every picture in one question: one list)
    let (p, _) = one("text-gen", "", json!({"llm": ["l", 0], "together": true, "image_1": ["p", 0], "image_3": ["p", 0]}), &[1]);
    assert_eq!(node(&p, "n"), json!(["text-gen", {"te": ["l", 0], "images": ["n/pictures", 0]}]));
    assert_eq!(node(&p, "n/pictures"), json!(["join-images", {"image_1": ["p", 0], "image_2": ["p", 0]}]));
}

#[test]
fn a_voice_is_one_text() {
    let of = |v: Value| node(&one("text-to-speech", "", v, &[0]).0, "n");
    // (traits, a language's code; 0: the model's own)
    assert_eq!(
        of(json!({"text": "hi", "sex": "女", "age": "自动", "pitch": "低", "accent": "英国口音", "whisper": true, "language": "英语", "steps": 0, "guidance": 2.0, "duration": 0.0, "sample_rate": 0})),
        json!(["speak", {"text": "hi", "voice": "female, low pitch, british accent, whisper", "language": "en", "guidance": 2.0}])
    );
    // (a name, how to speak; a language typed as the models have it)
    assert_eq!(of(json!({"text": "hi", "named": "Vivian", "manner": "softly", "language": "Cebuano", "temperature": 0.9})), json!(["speak", {"text": "hi", "voice": "Vivian", "instructions": "softly", "language": "Cebuano", "temperature": 0.9}]));
    assert_eq!(of(json!({"text": "hi", "named": "自动", "described": "an old sailor", "language": "自动"})), json!(["speak", {"text": "hi", "voice": "an old sailor"}]));
    // (how a long text is cut)
    assert_eq!(of(json!({"text": "hi", "split": "自动", "piece": 30})), json!(["speak", {"text": "hi"}]));
    assert_eq!(of(json!({"text": "hi", "split": "按时长", "piece": 30}))[1]["piece"], 30);
    assert_eq!(of(json!({"text": "hi", "split": "不分段"}))[1]["piece"], 0);
}

/// Voices are nodes of the runner's by other names, and a text for several has them by their numbers.
#[test]
fn voices_are_made_kept_and_found() {
    let (p, names) = asked(json!({
        "m": {"type": "load-speech", "inputs": {"model": "x", "loras": [["l", 0.5]]}},
        "a": {"type": "media", "inputs": {"kind": "audio", "data": "data:,"}},
        "v": {"type": "create-voice", "inputs": {"name": "Alice", "audio": ["a", 0], "ref_text": "hello", "language": "自动"}},
        "w": {"type": "load-voice", "inputs": {"voice": "Bob"}},
        "k": {"type": "save-voice", "inputs": {"voice": ["v", 0], "name": "alice-2"}},
        "s": {"type": "text-to-speech", "inputs": {"model": ["m", 0], "text": "Alice: hi", "voice_1": ["v", 0], "voice_2": ["w", 0]}},
    }), &[("s", 0), ("s", 1), ("k", 0)]).unwrap();
    assert_eq!(node(&p, "m"), json!(["load-speech", {"model": "x", "loras": [["l", 0.5]]}]));
    assert_eq!(node(&p, "v"), json!(["voice", {"name": "Alice", "audio": ["a", 0], "ref_text": "hello"}]));
    assert_eq!((node(&p, "w"), node(&p, "k")), (json!(["voice", {"kept": "Bob"}]), json!(["keep-voice", {"voice": ["v", 0], "name": "alice-2"}])));
    assert_eq!(node(&p, "s"), json!(["speak", {"model": ["m", 0], "text": "Alice: hi", "voice_1": ["v", 0], "voice_2": ["w", 0]}]));
    let mut ev = json!({"event": "output", "node": "s", "output": 1});
    names.told(&mut ev);
    assert_eq!((ev["node"].as_str(), ev["output"].as_u64()), (Some("s"), Some(1)));
}

/// A ControlNet between the encoder and the sampler, Krea 2's pictures, the guidance as one object: what is as it starts is not said.
#[test]
fn nets_and_guidance_as_the_runner_has_them() {
    let of = |ty: &str, family: &str, inputs: Value| node(&one(ty, family, inputs, &[0]).0, "n");
    assert_eq!(of("control-net", "zimage", json!({"positive": ["l", 0], "image": ["p", 0], "control_net": "a", "strength": 0.8})), json!(["control-net", {"positive": ["l", 0], "image": ["p", 0], "control_net": "a", "strength": 0.8, "vae": ["n/vae", 0], "exact": true}]));
    let guided = |v: Value| of("sample", "krea", v)[1].get("guidance").cloned();
    assert_eq!(guided(json!({"cfg": 4.0, "guidance": "CFG", "rescale": 0.0, "norm": false})), None);
    assert_eq!(guided(json!({"cfg": 4.0, "guidance": "CFG", "rescale": 0.7, "norm": true})), Some(json!({"kind": "cfg", "rescale": 0.7, "norm": true})));
    assert_eq!(guided(json!({"cfg": 4.0, "guidance": "CFG-Zero*", "zero_steps": 0})), Some(json!({"kind": "zero_star", "zero_steps": 0})));
    assert_eq!(guided(json!({"cfg": 4.0, "guidance": "APG", "apg_eta": 0.0, "apg_momentum": -0.5, "apg_threshold": 15.0})), Some(json!({"kind": "apg", "momentum": -0.5, "threshold": 15.0})));
    let krea = of("text-encode", "krea", json!({"te": ["l", 0], "image_1": ["p", 0], "ref_mode": "身份编辑", "ref_position": "对齐画面", "ref_position_before": "仅内容", "ref_boost": 1.5}));
    assert_eq!(krea, json!(["encode-krea", {"te": ["l", 0], "image_1": ["p", 0], "ref_mode": "identity", "ref_position": "aligned", "ref_position_before": "bag", "ref_boost": 1.5, "exact": true}]));
}

/// SnapRef's ways to read pictures, Ideogram's prompt writer and what puts the original back, Kandinsky's own noise.
#[test]
fn what_ideogram_and_moss_are_asked_for() {
    let of = |ty: &str, family: &str, inputs: Value| node(&one(ty, family, inputs, &[0]).0, "n");
    let moss = of("text-encode", "moss", json!({"te": ["l", 0], "image_1": ["p", 0], "edit_format": "snapref", "ref_mode": "首张角色，其余画风", "fidelity": 0.8}));
    assert_eq!(moss, json!(["encode-moss", {"te": ["l", 0], "image_1": ["p", 0], "edit_format": "snapref", "ref_mode": "mix", "fidelity": 0.8, "exact": true}]));
    assert_eq!(of("text-encode", "anima", json!({"te": ["l", 0], "ref_mode": "角色和画风"}))[1]["ref_mode"], "cs");
    assert_eq!(of("keep-unedited", "", json!({"image": ["p", 0], "reference": ["p", 0]}))[0], "snapback");
    assert_eq!(of("upscale", "ksr", json!({"image": ["p", 0], "t": 0.0, "overlap": 0.25})), json!(["upscale-ksr", {"image": ["p", 0], "overlap": 0.25}]));
}

/// VAE Encode of a video, a mask on it and the sampler are LTX's video edit on the condition; key frames and references are its own nodes.
#[test]
fn ltx_works_on_a_video_as_the_others_do() {
    let of = |latent: &str, encode: Value, sample: Value| {
        let mut nodes = json!({
            "m": {"type": "load-model", "family": "ltx25", "inputs": {"dit": "a"}},
            "f": {"type": "media", "inputs": {"kind": "video", "data": "data:,"}},
            "p": {"type": "image", "inputs": {"data": []}},
            "t": {"type": "text-encode-ltx", "family": "ltx25", "inputs": {"prompt": "rain", "last_image": ["p", 0], "audio": ["f", 0]}},
            "k": {"type": "key-frame", "family": "ltx25", "inputs": {"positive": ["t", 0], "image": ["p", 0], "time": 2.0, "strength": 0.8, "place": "替换"}},
            "e": {"type": "vae-encode-video", "family": "ltx25", "inputs": {"video": ["f", 0], "vae": ["v", 0], "audio_vae": ["w", 0]}},
            "v": {"type": "load-vae", "inputs": {}},
            "x": {"type": "latent-mask", "family": "ltx25", "inputs": {"latent": ["e", 0], "mask": ["p", 0]}},
            "s": {"type": "sample", "family": "ltx25", "inputs": {"model": ["m", 0], "positive": ["k", 0], "latent": [latent, 0]}},
        });
        nodes["e"]["inputs"].as_object_mut().unwrap().extend(encode.as_object().unwrap().clone());
        nodes["s"]["inputs"].as_object_mut().unwrap().extend(sample.as_object().unwrap().clone());
        asked(nodes, &[("s", 0)]).unwrap().0
    };
    let p = of("x", json!({"part": "画面", "start": 0.0, "seconds": 4.0}), json!({"denoise": 0.6, "streams": "画面和声音", "frame_rate_scale": "2", "tile": 0}));
    assert_eq!(node(&p, "s"), json!(["sample", {"model": ["m", 0], "positive": ["s/edit", 0], "denoise": 0.6, "frame_rate_scale": 2}]));
    assert_eq!(node(&p, "s/edit"), json!(["ltx-edit", {"conditioning": ["k", 0], "video": ["f", 0], "mask": ["p", 0], "part": "video", "seconds": 4.0, "audio_vae": ["w", 0], "exact": true}]));
    assert_eq!(node(&p, "k"), json!(["ltx-key", {"conditioning": ["t", 0], "image": ["p", 0], "start": 2.0, "strength": 0.8, "place": "replace", "exact": true}]));
    // laid into a larger picture: the size is asked for
    let p = of("e", json!({"part": "画面和声音", "wider": true, "width": 1280, "height": 704, "seconds": 0.0}), json!({"streams": "仅声音"}));
    assert_eq!((node(&p, "s")[1]["latent"].clone(), node(&p, "s")[1]["streams"].clone()), (json!(["s/size", 0]), json!("sound")));
    assert_eq!(node(&p, "s/edit"), json!(["ltx-edit", {"conditioning": ["k", 0], "video": ["f", 0], "wider": true, "audio_vae": ["w", 0], "exact": true}]));
}

/// A sound through VAE Encode is what LTX's video follows and MiniMax H3's starts from, in the size and length of the latent it is laid onto; a sound made alone
/// has the voice of the one its encoder is given.
#[test]
fn a_sound_is_encoded_and_decoded_by_itself() {
    let of = |family: &str, ty: &str, encode: Value, sample: Value| {
        let mut nodes = json!({
            "m": {"type": "load-model", "family": family, "inputs": {"dit": "a"}},
            "a": {"type": "media", "inputs": {"kind": "audio", "data": "data:,"}},
            "f": {"type": "media", "inputs": {"kind": "video", "data": "data:,"}},
            "w": {"type": "load-vae", "inputs": {}},
            "t": {"type": ty, "family": family, "inputs": {"prompt": "rain"}},
            "l": {"type": "empty-latent", "family": family, "inputs": {"width": 1280, "height": 704, "seconds": 6.0}},
            "e": {"type": "vae-encode-audio", "family": family, "inputs": {"audio": ["a", 0], "audio_vae": ["w", 0]}},
            "g": {"type": "vae-encode-video", "family": family, "inputs": {"video": ["f", 0], "part": "画面"}},
            "s": {"type": "sample", "family": family, "inputs": {"model": ["m", 0], "positive": ["t", 0], "latent": ["e", 0]}},
            "d": {"type": "vae-decode-audio", "family": family, "inputs": {"latent": ["s", 0], "audio_vae": ["w", 0]}},
        });
        for (id, more) in [("t", encode), ("e", sample)] {
            nodes[id]["inputs"].as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        }
        asked(nodes, &[("d", 0)]).unwrap().0
    };
    let (none, on) = (json!({}), json!({"latent": ["l", 0]}));
    let p = of("ltx25", "text-encode-ltx", none.clone(), none.clone());
    assert_eq!(node(&p, "s"), json!(["sample", {"model": ["m", 0], "positive": ["s/sound", 0]}]), "as long as the sound");
    assert_eq!(node(&p, "s/sound"), json!(["ltx-sound", {"conditioning": ["t", 0], "audio": ["a", 0], "audio_vae": ["w", 0]}]));
    assert_eq!(node(&p, "d"), json!(["vae-decode-audio", {"latent": ["s", 0], "audio_vae": ["w", 0]}]));
    let p = of("ltx25", "text-encode-ltx", none.clone(), on.clone());
    assert_eq!(node(&p, "s")[1], json!({"model": ["m", 0], "positive": ["s/sound", 0], "latent": ["l", 0]}));
    // (onto a video whose picture is made anew)
    let p = of("ltx25", "text-encode-ltx", none.clone(), json!({"latent": ["g", 0]}));
    assert_eq!(node(&p, "s")[1], json!({"model": ["m", 0], "positive": ["s/sound", 0]}));
    assert_eq!((node(&p, "s/sound")[1]["conditioning"].clone(), node(&p, "s/edit")[1]["part"].clone()), (json!(["s/edit", 0]), json!("video")));
    let p = of("h3v", "text-encode-h3", none.clone(), on);
    assert_eq!((node(&p, "s")[1]["latent"].clone(), node(&p, "e")), (json!(["e", 0]), json!(["start-h3", {"audio": ["a", 0], "audio_vae": ["w", 0], "latent": ["l", 0], "long": true}])));
    // whose voice it has
    let p = of("ltx25", "text-encode-audio", json!({"audio": ["a", 0], "audio_vae": ["w", 0]}), none.clone());
    assert_eq!(node(&p, "t"), json!(["ltx-reference", {"conditioning": ["t/words", 0], "reference": ["a", 0], "audio_vae": ["w", 0], "exact": true}]));
    assert_eq!(node(&p, "t/words"), json!(["encode-ltx", {"prompt": "rain", "audio_vae": ["w", 0]}]));
    assert_eq!(node(&of("ltx25", "text-encode-audio", none.clone(), none.clone()), "t"), json!(["encode-ltx", {"prompt": "rain"}]));
}

/// LTX's encoder has the ends of the video; its references go onto the condition in their order, through the audio VAE wired there. A sound beside a video that is
/// worked on is the one it keeps.
#[test]
fn a_video_encoder_reads_references_of_every_kind() {
    let all = json!({"te": ["l", 0], "audio_vae": ["l", 0], "prompt": "rain", "first_image": ["p", 0], "last_image": ["p", 0], "audio_1": ["a", 0], "image_1": ["p", 0], "image_2": ["p", 0], "video_1": ["f", 0]});
    let p = one("text-encode-ltx", "ltx25", all.clone(), &[0, 1]).0;
    assert_eq!(node(&p, "n/words"), json!(["encode-ltx", {"te": ["l", 0], "audio_vae": ["l", 0], "prompt": "rain", "image_1": ["p", 0], "last_image": ["p", 0], "exact": true}]));
    let on = |id: &str| { let n = node(&p, id); assert_eq!((&n[0], &n[1]["audio_vae"]), (&json!("ltx-reference"), &json!(["l", 0]))); (n[1]["conditioning"][0].clone(), n[1]["reference"][0].clone()) };
    assert_eq!(["n/reference0", "n/reference1", "n/reference2", "n"].map(on), [("n/words", "p"), ("n/reference0", "p"), ("n/reference1", "f"), ("n/reference2", "a")].map(|(c, r)| (json!(c), json!(r))));
    assert_eq!(p.outputs, [("n".to_owned(), 0), ("n/words".to_owned(), 1)]);
    // the rate its video is made at goes on last: another one encodes nothing again
    let at = |given: &Value, fps: u32| { let mut of = given.clone(); of["fps"] = json!(fps); one("text-encode-ltx", "ltx25", of, &[0, 1]).0 };
    let p = at(&all, 30);
    assert_eq!((node(&p, "n/reference3")[1]["reference"].clone(), node(&p, "n")), (json!(["a", 0]), json!(["ltx-rate", {"conditioning": ["n/reference3", 0], "fps": 30}])));
    let words = json!({"te": ["l", 0], "prompt": "rain"});
    assert_eq!((node(&at(&words, 24), "n/words"), node(&at(&words, 24), "n")), (json!(["encode-ltx", words]), json!(["ltx-rate", {"conditioning": ["n/words", 0], "fps": 24}])));
    assert_eq!((at(&words, 24).outputs, node(&at(&words, 50), "n/words")), (vec![("n".to_owned(), 0), ("n/words".to_owned(), 1)], node(&at(&words, 24), "n/words")));
    // (MiniMax H3's reads them itself)
    let h3 = node(&one("text-encode-h3", "h3v", all, &[0]).0, "n");
    assert!(h3[0] == "encode-h3" && ["first_image", "image_2", "video_1", "audio_1", "audio_vae"].iter().all(|k| h3[1].get(*k).is_some()), "{h3}");
    let nodes = json!({"m": {"type": "load-model", "family": "ltx25", "inputs": {"dit": "a"}}, "a": {"type": "media", "inputs": {"kind": "audio", "data": "data:,"}}, "f": {"type": "media", "inputs": {"kind": "video", "data": "data:,"}},
        "t": {"type": "text-encode-ltx", "family": "ltx25", "inputs": {"prompt": "rain"}}, "g": {"type": "vae-encode-video", "family": "ltx25", "inputs": {"video": ["f", 0], "audio": ["a", 0], "part": "画面和声音"}},
        "s": {"type": "sample", "family": "ltx25", "inputs": {"model": ["m", 0], "positive": ["t", 0], "latent": ["g", 0]}}});
    let p = asked(nodes, &[("s", 0)]).unwrap().0;
    assert_eq!((node(&p, "s")[1]["positive"].clone(), node(&p, "s/sound"), node(&p, "s/edit")), (json!(["s/sound", 0]), json!(["ltx-sound", {"conditioning": ["s/edit", 0], "audio": ["a", 0]}]), json!(["ltx-edit", {"conditioning": ["t", 0], "video": ["f", 0], "part": "video", "exact": true}])));
}

/// What only some models are led by stands between the encoder and the sampler.
#[test]
fn maps_and_a_reference_mask_go_onto_the_condition() {
    let nodes = |family: &str, ty: &str, more: Value| {
        let mut n = json!({"v": {"type": "load-vae", "inputs": {}}, "p": {"type": "image", "inputs": {"data": []}}, "t": {"type": "text-encode", "family": family, "inputs": {"prompt": "a", "vae": ["v", 0], "image_1": ["p", 0]}}, "n": {"type": ty, "family": family, "inputs": {"positive": ["t", 0]}}});
        n["n"]["inputs"].as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        node(&asked(n, &[("n", 0)]).unwrap().0, "n")
    };
    assert_eq!(nodes("moss", "map-control", json!({"color": ["p", 0], "strength": 0.7, "start": 0.0, "end": 1.0})), json!(["moss-control", {"positive": ["t", 0], "color": ["p", 0], "strength": 0.7, "start": 0.0, "end": 1.0, "vae": ["v", 0], "exact": true}]));
    assert_eq!(nodes("krea", "reference-mask", json!({"mask": ["p", 0]})), json!(["krea-mask", {"positive": ["t", 0], "mask": ["p", 0]}]));
}

/// A video is decoded with the audio VAE wired, and without one has no sound.
#[test]
fn a_video_is_decoded_with_a_sound_or_without() {
    let of = |v: Value| one("vae-decode-video", "h3v", v, &[0, 1]);
    let (p, names) = of(json!({"latent": ["s", 0], "vae": ["l", 0], "audio_vae": ["l", 0]}));
    assert_eq!(node(&p, "n"), json!(["vae-decode", {"latent": ["s", 0], "vae": ["l", 0], "audio_vae": ["l", 0]}]));
    let mut ev = json!({"node": "n", "output": 1});
    names.told(&mut ev);
    assert_eq!(ev["output"], 0, "its video is the first output here");
    assert_eq!(node(&of(json!({"latent": ["s", 0], "vae": ["l", 0]})).0, "n")[1], json!({"latent": ["s", 0], "vae": ["l", 0], "silent": true}));
    // its rate is a step of its own behind the VAE, whose work does not go by it
    let at = |fps: f64| of(json!({"latent": ["s", 0], "vae": ["l", 0], "fps": fps}));
    let (p, names) = at(30.0);
    assert_eq!(node(&p, "n"), json!(["video-rate", {"video": ["n/film", 1], "fps": 30.0}]));
    assert_eq!((node(&p, "n/film"), &p.outputs), (node(&at(12.0).0, "n/film"), &vec![("n".to_owned(), 0), ("n/film".to_owned(), 2)]));
    let mut ev = json!({"node": "n/film", "output": 2});
    names.told(&mut ev);
    assert_eq!((ev["node"].as_str(), ev["output"].as_u64()), (Some("n"), Some(1)), "the EXR frames");
    let kept = of(json!({"latent": ["s", 0], "vae": ["l", 0], "audio_vae": ["l", 0], "fps": 30.0, "keep_pitch": false})).0;
    assert_eq!(node(&kept, "n"), json!(["video-rate", {"video": ["n/film", 1], "fps": 30.0, "keep_pitch": false}]));
    // (0: at the rate it was made at)
    assert_eq!(node(&at(0.0).0, "n"), json!(["vae-decode", {"latent": ["s", 0], "vae": ["l", 0], "silent": true}]));
}

/// What moves a figure in the runner's words: 0 is its own; how large it is what is wired says, whatever an older app sends.
#[test]
fn a_figure_moves_as_it_is_told() {
    let of = |v: Value| { let mut all = json!({"image": ["p", 0], "video": ["f", 0]}); all.as_object_mut().unwrap().extend(v.as_object().unwrap().clone()); let n = node(&one("move-figure", "scail2", all, &[0]).0, "n"); let mut n = n[1].clone(); for k in ["image", "video"] { n.as_object_mut().unwrap().remove(k); } n };
    assert_eq!(of(json!({"people": 0, "start": 0.0, "shift": 0.0, "overlap_frames": 0, "long": "分段", "join": "无", "guidance": "CFG", "rescale": 0.0, "size": "720p", "fps": 0.0, "who": "cat", "figures": "2"})), json!({"long": "segments", "join": "none", "figures": "2", "exact": true}));
    assert_eq!(of(json!({"size": "自定义", "width": 640, "height": 640, "long": "上下文窗口", "cfg": 5.0, "guidance": "CFG-Zero*", "zero_steps": 1})), json!({"long": "windows", "cfg": 5.0, "guidance": {"kind": "zero_star", "zero_steps": 1}, "exact": true}));
}

/// The sound is wired to the encoder and lies in what the sampler starts from; nets, key frames and the larger latent are the runner's own.
#[test]
fn h3_follows_a_sound_and_starts_from_a_video() {
    let nodes = json!({
        "m": {"type": "load-model", "family": "h3v", "inputs": {"dit": "a"}},
        "a": {"type": "media", "inputs": {"kind": "audio", "data": "data:,"}},
        "f": {"type": "media", "inputs": {"kind": "video", "data": "data:,"}},
        "w": {"type": "load-vae", "inputs": {}},
        "t": {"type": "text-encode-h3", "family": "h3v", "kind": "ref", "inputs": {"prompt": "she sings", "audio": ["a", 0], "audio_vae": ["w", 0], "audio_strength": 0.2}},
        "c": {"type": "control-net", "family": "h3v", "inputs": {"positive": ["t", 0], "image": ["f", 0], "control_net": "n"}},
        "k": {"type": "key-frame", "family": "h3v", "inputs": {"positive": ["c", 0], "image": ["f", 0], "time": -1.0}},
        "e": {"type": "empty-latent", "family": "h3v", "inputs": {"width": 960, "seconds": 6.0}},
        "u": {"type": "latent-upscale", "family": "h3v", "inputs": {"latent": ["s", 0], "scale": 2.0}},
        "s": {"type": "sample", "family": "h3v", "inputs": {"model": ["m", 0], "positive": ["k", 0], "latent": ["e", 0], "window_frames": 0, "steps": 0}},
        "z": {"type": "sample", "family": "h3v", "inputs": {"model": ["m", 0], "positive": ["c", 0], "latent": ["u", 0]}},
    });
    let p = asked(nodes, &[("z", 0)]).unwrap().0;
    assert_eq!(node(&p, "t"), json!(["encode-h3", {"prompt": "she sings", "audio_vae": ["w", 0]}]));
    assert_eq!(node(&p, "k"), json!(["guide-h3", {"positive": ["c", 0], "image": ["f", 0], "time": -1.0, "exact": true}]));
    assert_eq!(node(&p, "s"), json!(["sample", {"model": ["m", 0], "positive": ["k", 0], "latent": ["s/sound", 0]}]));
    assert_eq!(node(&p, "s/sound"), json!(["start-h3", {"audio": ["a", 0], "latent": ["e", 0], "audio_vae": ["w", 0], "audio_strength": 0.2}]));
    assert_eq!(node(&p, "u"), json!(["start-h3", {"latent": ["s", 0], "scale": 2.0}]));
}

/// A song in the runner's words; its score written, heard and edited on its own.
#[test]
fn a_song_and_its_score() {
    let of = |ty: &str, v: Value| node(&one(ty, "", v, &[0]).0, "n");
    let song = of("make-song", json!({"model": ["l", 0], "text": "folk", "task": "文生音乐", "mode": "仅旋律", "seconds": 0.0, "steps": 0, "solver": "自动", "takes": 2, "key": "E♭ 小调", "meter": "自动", "language": "普通话"}));
    assert_eq!(song, json!(["make-sound", {"model": ["l", 0], "text": "folk", "mode": "melody", "takes": 2, "key": "E♭ minor", "language": "zh"}]));
    assert_eq!(of("make-song", json!({"model": ["l", 0], "source": ["a", 0], "task": "续写", "start": 40.0}))[1], json!({"model": ["l", 0], "source": ["a", 0], "task": "continue", "start": 40.0}));
    assert_eq!(of("write-score", json!({"model": ["l", 0], "text": "folk", "chords": false, "top_k": 30, "top_p": 0.0})), json!(["write-score", {"model": ["l", 0], "text": "folk", "mode": "melody", "score_top_k": 30}]));
    assert_eq!(of("edit-score", json!({"score": ["l", 0], "from": 1, "bars": 0, "melody": "全部", "chords": true, "transpose": -3, "bpm": 0})), json!(["edit-score", {"score": ["l", 0], "melody": "both", "chords": true, "transpose": -3}]));
    assert_eq!(of("edit-score", json!({"score": ["l", 0], "from": 1, "bars": 8, "melody": "人声改为乐器"}))[1], json!({"score": ["l", 0], "from": 1, "bars": 8, "melody": "played"}));
}

/// Another take and a mended stretch are what the runner calls speaking; a text is cut with the next lines in view.
#[test]
fn another_take_and_a_mended_stretch() {
    let of = |ty: &str, v: Value| node(&one(ty, "", v, &[0]).0, "n");
    assert_eq!(of("speak-again", json!({"model": ["l", 0], "before": ["a", 0], "text": "", "manner": "slower", "seed": 1})), json!(["speak", {"model": ["l", 0], "before": ["a", 0], "text": "", "instructions": "slower", "seed": 1}]));
    assert_eq!(of("mend-speech", json!({"model": ["l", 0], "mend": ["a", 0], "text": "all", "from": 2.0, "seconds": 1.5}))[1], json!({"model": ["l", 0], "mend": ["a", 0], "text": "all", "from": 2.0, "to": 3.5}));
    let play = of("text-to-speech", json!({"model": ["l", 0], "text": "x", "scene": "a kitchen, late", "split": "前瞻", "lines": true, "sampling": "自动"}));
    assert_eq!(play[1], json!({"model": ["l", 0], "text": "x", "scene": "a kitchen, late", "look_ahead": true, "lines": true}));
}

/// A prompt for a part of the picture is read by the encoder it goes behind, at that one's precision; several boxes are regions one behind the other.
#[test]
fn regions_are_read_by_the_prompts_encoder() {
    let of = |region: Value, kind: &str| {
        let nodes = json!({
            "t": {"type": "load-te", "inputs": {"te": "b"}},
            "e": {"type": "text-encode", "family": "anima", "kind": kind, "inputs": {"te": ["t", 0], "prompt": "a street", "negpip": true, "precision": {"te.w": "int8"}}},
            "c": {"type": "control-net", "family": "anima", "inputs": {"positive": ["e", 0], "image": ["p", 0], "control_net": "n"}},
            "p": {"type": "image", "inputs": {"data": []}},
            "r": {"type": "region-prompt", "family": "anima", "kind": kind, "inputs": region},
            "s": {"type": "sample", "family": "anima", "inputs": {"positive": ["r", 0]}},
        });
        asked(nodes, &[("s", 0)]).map(|x| x.0)
    };
    let boxes = json!([{"label": "object", "caption": "a cat", "x0": 0.0, "y0": 0.25, "x1": 0.5, "y1": 1.0}, {"caption": "a dog", "x0": 0.5, "y0": 0.0, "x1": 1.0, "y1": 1.0}]);
    let p = of(json!({"positive": ["c", 0], "regions": boxes, "strength": 1.0, "feather": 10}), "").unwrap();
    assert_eq!(node(&p, "s")[1]["positive"], json!(["r", 0]));
    assert_eq!(node(&p, "r"), json!(["region", {"positive": ["r/region0", 0], "region": ["r/words1", 0], "x": 0.5, "y": 0.0, "width": 0.5, "height": 1.0, "strength": 1.0, "feather": 0.1}]));
    assert_eq!(node(&p, "r/region0"), json!(["region", {"positive": ["c", 0], "region": ["r/words0", 0], "x": 0.0, "y": 0.25, "width": 0.5, "height": 0.75, "strength": 1.0, "feather": 0.1}]));
    assert_eq!(node(&p, "r/words1"), json!(["encode-anima", {"te": ["t/r", 0], "prompt": "a dog", "negpip": true}]));
    assert_eq!(p.nodes["t/r"].inputs, p.nodes["t/e"].inputs, "the same file at the same precision");
    // a shape of one's own; Anima 3.8B's second encoder comes by itself, for every prompt
    let p = of(json!({"positive": ["e", 0], "mask": ["p", 0], "prompt": "a cat", "strength": 0.8, "base_strength": 0.3}), "second").unwrap();
    assert_eq!(node(&p, "r"), json!(["region", {"positive": ["e", 0], "region": ["r/words0", 0], "mask": ["p", 0], "exact": true, "strength": 0.8, "base_strength": 0.3}]));
    assert_eq!((node(&p, "r/words0")[1]["te2"].clone(), node(&p, "e")[1]["te2"].clone()), (json!(["r/te2", 0]), json!(["e/te2", 0])));
    assert_eq!(node(&p, "e/te2"), json!(["load-te", {}]));
    for bad in [json!({"positive": ["e", 0]}), json!({"positive": ["e", 0], "regions": [{"caption": " ", "x1": 1.0, "y1": 1.0}]}), json!({"positive": ["p", 0], "regions": boxes})] {
        assert_eq!(of(bad, "").unwrap_err().node, "r");
    }
}

/// One node makes every latent larger; behind MiniMax H3-Image's upscaler FLUX.2's VAE decodes.
#[test]
fn a_latent_is_made_larger_by_its_models_own() {
    let of = |family: &str, inputs: Value| {
        let nodes = json!({
            "s": {"type": "sample", "family": family, "inputs": {}},
            "u": {"type": "latent-upscale", "family": family, "inputs": inputs},
            "v": {"type": "load-vae", "inputs": {"vae": "own"}},
            "d": {"type": "vae-decode", "family": family, "inputs": {"latent": ["u", 0], "vae": ["v", 0]}},
        });
        asked(nodes, &[("d", 0)]).unwrap().0
    };
    let p = of("moss", json!({"latent": ["s", 0], "upscaler": "steppe", "scale": 2.0, "sharpness": 0.0, "steps": 0, "seed": 4}));
    assert_eq!((node(&p, "u"), node(&p, "d")[1]["vae"].clone()), (json!(["upscale-latent", {"latent": ["s", 0], "upscaler": "steppe", "scale": 2.0, "seed": 4}]), json!(["v", 0])));
    let p = of("h3v", json!({"latent": ["s", 0], "scale": 1.5, "sharpness": 3.0}));
    assert_eq!(node(&p, "u"), json!(["start-h3", {"latent": ["s", 0], "scale": 1.5, "sharpness": 3.0}]));
    let p = of("h3", json!({"latent": ["s", 0], "scale": 2.0}));
    assert_eq!((node(&p, "d")[1]["vae"].clone(), node(&p, "d/vae")), (json!(["d/vae", 0]), json!(["load-vae", {}])));
}

/// A voice's guidance is said where the voice is given and run by the sampler; what is as it starts is left out.
#[test]
fn a_references_voice_guides_the_sampler() {
    let nodes = json!({
        "a": {"type": "media", "inputs": {"kind": "audio", "data": "data:,"}},
        "t": {"type": "text-encode-ltx", "family": "ltx25", "inputs": {"prompt": "she speaks"}},
        "r": {"type": "add-reference", "family": "ltx25", "inputs": {"positive": ["t", 0], "reference": ["a", 0], "strength": 1.0, "identity": 3.0, "identity_start": 0.0, "identity_end": 0.8}},
        "k": {"type": "key-frame", "family": "ltx25", "inputs": {"positive": ["r", 0], "image": ["a", 0], "time": 1.0}},
        "s": {"type": "sample", "family": "ltx25", "inputs": {"positive": ["k", 0], "size_doublings": "2", "frame_rate_scale": "1", "decode_slots": true, "slots": 3}},
    });
    let p = asked(nodes, &[("s", 0)]).unwrap().0;
    assert_eq!(node(&p, "r"), json!(["ltx-reference", {"conditioning": ["t", 0], "reference": ["a", 0], "strength": 1.0, "exact": true}]));
    assert_eq!(node(&p, "s"), json!(["sample", {"positive": ["k", 0], "size_doublings": 2, "decode_slots": true, "slots": 3, "guidance": {"identity": 3.0, "identity_start": 0.0, "identity_end": 0.8}}]));
}

/// LoRAs of a language model go with its loader, those of a music model go by their names there.
#[test]
fn loras_go_where_they_are_read() {
    let loras = json!([["story", 0.8], {"file": "tone", "strength": 1.0, "merged": true}]);
    let nodes = json!({
        "l": {"type": "load-llm", "inputs": {"model": "Qwen", "loras": loras, "args": "--spec off"}},
        "g": {"type": "text-gen", "inputs": {"llm": ["l", 0], "prompt": "hi", "args": ""}},
    });
    let p = asked(nodes, &[("g", 1)]).unwrap().0;
    assert_eq!(node(&p, "l"), json!(["load-llm", {"model": "Qwen", "loras": loras, "args": "--spec off"}]));
    assert_eq!(node(&p, "g"), json!(["text-gen", {"te": ["l", 0], "prompt": "hi", "args": ""}]));
    let song = node(&one("load-music-model", "", json!({"model": "m", "loras": [["hum", 0.5]]}), &[0]).0, "n");
    assert_eq!(song, json!(["load-music", {"model": "m", "loras": [{"name": "hum", "strength": 0.5}]}]));
    let v = node(&one("change-voice", "", json!({"model": ["l", 0], "source": ["a", 0], "audio": ["a", 0], "steps": 0, "seed": 2}), &[0]).0, "n");
    assert_eq!(v, json!(["change-voice", {"model": ["l", 0], "source": ["a", 0], "audio": ["a", 0], "seed": 2}]));
}

#[test]
fn roles_and_languages_in_the_runners_words() {
    let of = |ty: &str, family: &str, v: Value| node(&one(ty, family, v, &[0]).0, "n")[1].clone();
    assert_eq!(of("text-encode", "anima", json!({"ref_mode": "首张角色，其余画风", "ref_roles": "角色, 画风*0.5，角色和画风", "two_characters": false})), json!({"ref_mode": "mix", "ref_roles": "char,style*0.5,cs", "two_characters": false}));
    for (said, is) in [("美式英语", "American English"), ("普通话", "zh"), ("自动", ""), ("tlh", "tlh")] {
        assert_eq!(of("text-to-speech", "", json!({"text": "x", "language": said})).get("language").and_then(Value::as_str).unwrap_or(""), is, "{said}");
    }
}

/// MOSS-Image's subtracted words and a second pass over the faces go to the runner as they are.
#[test]
fn faces_and_negative_words_are_asked_for() {
    let of = |ty: &str, family: &str, v: Value| node(&one(ty, family, v, &[0]).0, "n")[1].clone();
    assert_eq!(of("text-encode", "moss", json!({"te": ["l", 0], "prompt": "(hat:-1)", "negpip": true})), json!({"te": ["l", 0], "prompt": "(hat:-1)", "negpip": true}));
    let v = of("move-figure", "scail2", json!({"image": ["p", 0], "video": ["f", 0], "face_pass": true, "face_denoise": 0.5}));
    assert_eq!((&v["face_pass"], &v["face_denoise"]), (&json!(true), &json!(0.5)));
}

/// What ACE-Music does last, and a language Kokoro has a code for.
#[test]
fn a_songs_loudness_is_asked_for() {
    let of = |ty: &str, v: Value| node(&one(ty, "", v, &[0]).0, "n")[1].clone();
    assert_eq!(of("make-song", json!({"text": "pop", "master": false})), json!({"text": "pop", "master": false}));
    assert_eq!(of("text-to-speech", json!({"text": "Hola", "language": "西班牙语"}))["language"], "es");
}

/// What is wired into an encoder is read as it is; words alone say nothing of it, and no node in front of the encoder is made up.
#[test]
fn encoders_leave_pictures_as_they_are() {
    for (ty, family, slot) in [("text-encode", "qwen", "image_1"), ("text-encode", "moss", "image_1"), ("text-encode", "ideogram", "image_2"), ("text-encode-h3", "h3v", "last_image"), ("text-encode-ltx", "ltx25", "first_image")] {
        let (p, _) = one(ty, family, json!({"te": ["l", 0], "prompt": "a cat", slot: ["p", 0]}), &[0]);
        let n = p.nodes.values().find(|n| n.ty.starts_with("encode-")).unwrap();
        assert_eq!(n.inputs.get("exact"), Some(&json!(true)), "{ty} {family}");
        let (p, _) = one(ty, family, json!({"te": ["l", 0], "prompt": "a cat", "image_strength": 0.5}), &[0]);
        assert!(p.nodes.values().all(|n| !n.inputs.contains_key("exact")), "{ty} {family}");
    }
    let (p, _) = one("compress-image", "", json!({"image": ["p", 0], "crf": 30}), &[0]);
    assert_eq!(node(&p, "n"), json!(["compress-image", {"image": ["p", 0], "crf": 30}]));
}

/// A mask is as large as what it is for, or refused: the nodes ask for that wherever one goes in.
#[test]
fn masks_are_not_resized() {
    let (p, _) = one("latent-mask", "qwen", json!({"latent": ["l", 0], "mask": ["p", 0]}), &[0]);
    assert_eq!(node(&p, "n"), json!(["latent-mask", {"latent": ["l", 0], "mask": ["p", 0], "exact": true}]));
    let of = |inputs: Value| node(&one("keep-unedited", "", inputs, &[0]).0, "n")[1]["exact"].clone();
    assert_eq!((of(json!({"image": ["p", 0], "reference": ["p", 0], "mask": ["p", 0]})), of(json!({"image": ["p", 0], "reference": ["p", 0]}))), (json!(true), Value::Null));
    let (p, _) = one("vae-encode-video", "h3v", json!({"video": ["f", 0], "vae": ["l", 0]}), &[0]);
    assert_eq!(node(&p, "n"), json!(["vae-encode", {"image": ["f", 0], "vae": ["l", 0], "exact": true}]));
}
