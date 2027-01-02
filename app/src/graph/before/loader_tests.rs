use super::*;

fn at(g: &Graph, id: u64, key: &str) -> Option<Value> {
    g.node(id).unwrap().params.get(key).cloned()
}

/// What a loader's line says.
fn said(g: &Graph, id: u64) -> String {
    g.node(id).unwrap().text(line::ARGS)
}

fn renewed(g: &mut Graph) {
    let state = |g: &Graph| (g.nodes.iter().map(|n| (n.id, n.op, n.params.clone())).collect::<Vec<_>>(), g.wires.clone());
    // (they stand for a file's, which say nothing of the line)
    g.nodes = std::mem::take(&mut g.nodes).into_iter().map(|n| if n.text(line::ARGS) == "--compress" { line::unsaid(n) } else { n }).collect();
    super::super::renew(g);
    let was = state(g);
    super::super::renew(g);
    assert!(state(g) == was, "again changes nothing");
}

/// Every node that said what its model computes in: its loader says it, and it has nothing of it left.
#[test]
fn a_loader_has_what_its_node_said() {
    for (op, input, parts) in RAN {
        let loader = match input {
            "te" => Op::LoadTe,
            "vae" => Op::LoadVae,
            _ => match op {
                Op::VisionSegment => Op::LoadVision,
                Op::Speak => Op::LoadSpeech,
                SONG => Op("load-music-model"),
                _ => Op::LoadModel,
            },
        };
        assert_eq!(line::stages(loader), Some(parts), "{op:?}");
        // (as an option, and as the panel of before had it)
        for set in [json!({"activation": "fp16"}), json!({"precision": {format!("{}.a", parts[0]): "fp16", format!("{}.w", parts[0]): "int8"}})] {
            let mut g = Graph::default();
            let (l, n) = (g.add(loader, 0.0, 0.0), g.add(op, 400.0, 0.0));
            wire(&mut g, (l, 0), n, input);
            g.node_mut(n).unwrap().params.extend(set.as_object().unwrap().clone());
            renewed(&mut g);
            assert_eq!((said(&g, l).as_str(), at(&g, n, KIND), at(&g, n, "precision")), ("--act fp16", None, None), "{op:?} {set}");
            assert_eq!((g.nodes.len(), source(&g, n, input)), (2, Some((l, 0))), "{op:?}");
        }
    }
}

/// Two samplers that ran one model in two ways have a loader each; two that agree have the one there was.
#[test]
fn nodes_that_differ_have_a_loader_each() {
    let three = |kinds: [&str; 3]| {
        let mut g = Graph::default();
        let l = g.add(Op::LoadModel, 0.0, 0.0);
        set(&mut g, l, &[("dit", json!("a.safetensors"))]);
        let ids = kinds.map(|k| {
            let s = g.add(Op::Sample, 400.0, 0.0);
            wire(&mut g, (l, 0), s, "model");
            set(&mut g, s, &[(KIND, json!(k)), (BLOCKS, json!(if k == "int8" { "bf16, int8" } else { "" }))]);
            s
        });
        renewed(&mut g);
        let of = ids.map(|s| source(&g, s, "model").unwrap().0);
        assert!(of.iter().all(|l| g.node(*l).unwrap().text("dit") == "a.safetensors"));
        (g.nodes.len() - 4, of.map(|l| said(&g, l)), of[0] == l)
    };
    let both = "--act int8 --act-blocks bf16,int8";
    assert_eq!(three(["int8"; 3]), (0, [(); 3].map(|_| both.to_owned()), true));
    assert_eq!(three(["默认"; 3]), (0, [(); 3].map(|_| String::new()), true));
    assert_eq!(three(["默认", "int8", "默认"]), (1, ["", both, ""].map(str::to_owned), true));
    assert_eq!(three(["bf16", "int8", "fp8"]), (2, ["--act bf16", both, "--act fp8"].map(str::to_owned), true));
}

/// What a VAE encodes with was never said: a loader that feeds both keeps feeding both.
#[test]
fn an_encoder_beside_a_decoder_stays_on_the_loader() {
    let mut g = Graph::default();
    let (l, e, d) = (g.add(Op::LoadVae, 0.0, 0.0), g.add(Op::VaeEncode, 400.0, 0.0), g.add(Op::VaeDecodeVideo, 800.0, 0.0));
    for id in [e, d] {
        wire(&mut g, (l, 0), id, "vae");
    }
    set(&mut g, d, &[(KIND, json!("bf16"))]);
    renewed(&mut g);
    assert_eq!((said(&g, l).as_str(), source(&g, e, "vae"), source(&g, d, "vae")), ("--act bf16", Some((l, 0)), Some((l, 0))));
}

#[test]
fn a_length_is_as_many_frames_as_it_was() {
    for (family, seconds, length) in [("h3v", 5.0, 124.0), ("h3v", 1.0, 39.0), ("h3v", 180.0, 4323.0), ("ltx25", 5.0, 121.0), ("ltx25", 0.0, 0.0), ("ltx25", 120.0, 2881.0)] {
        let mut g = Graph::default();
        let l = g.add(Op::EmptyLatent, 0.0, 0.0);
        set(&mut g, l, &[("seconds", json!(seconds)), (FAM_KEY, json!(family))]);
        renewed(&mut g);
        assert_eq!((at(&g, l, "length"), at(&g, l, "seconds")), (Some(json!(length)), None), "{family} {seconds}");
    }
}
