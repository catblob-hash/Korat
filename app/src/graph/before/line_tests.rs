use super::*;
use crate::graph::library_tests::opened;

fn line(g: &Graph, id: u64) -> String {
    g.node(id).unwrap().text(ARGS)
}

fn renewed(g: &mut Graph) {
    let state = |g: &Graph| (g.nodes.iter().map(|n| (n.id, n.op, n.params.clone())).collect::<Vec<_>>(), g.wires.clone());
    // (they stand for a file's, which say nothing of the line)
    g.nodes = std::mem::take(&mut g.nodes).into_iter().map(|n| if n.text(ARGS) == "--compress" { unsaid(n) } else { n }).collect();
    super::super::renew(g);
    let was = state(g);
    super::super::renew(g);
    assert!(state(g) == was, "again changes nothing");
    assert!(g.nodes.iter().all(|n| gone(n.op).iter().all(|k| !n.params.contains_key(*k))));
}

/// A text generation with these options of before on a language model's loader: its line, and its loader's.
fn now(model: &str, set: Value) -> (String, String) {
    let mut g = Graph::default();
    let (l, a) = (g.add(Op::LoadLlm, 0.0, 0.0), g.add(Op::TextGen, 400.0, 0.0));
    wire(&mut g, (l, 0), a, LLM);
    g.node_mut(l).unwrap().params.insert("model".into(), json!(model));
    g.node_mut(a).unwrap().params.extend(set.as_object().unwrap().clone());
    renewed(&mut g);
    (line(&g, a), line(&g, l))
}

const MODEL: &str = "Qwen4-35B-A3B";

#[test]
fn what_a_text_generation_asked_for_is_its_line() {
    let of = |set: Value| { let (own, loader) = now(MODEL, set); assert_eq!(loader, ""); own };
    // as a new one was: what the backend does by itself is not said
    let new = json!({"prompt": "hi", "effort": "高", "max_tokens": 4096.0, "thinking_budget": 0.0, "temperature": 1.0, "top_p": 0.95, "top_k": 20.0, "seed": 1234567890123.0, "control": "固定", "schema": "", "regex": "", "choices": ""});
    assert_eq!(of(new.clone()), "--reasoning-effort high --temp 1 --top-p 0.95 --top-k 20 --seed 1234567890123");
    // (the dice was lit: no seed is any)
    let mut random = new;
    random["control"] = json!(SEED_RANDOM);
    assert_eq!(of(random), "--reasoning-effort high --temp 1 --top-p 0.95 --top-k 20");
    assert_eq!(of(json!({"effort": "关", "max_tokens": 512.0, "thinking_budget": 1024.0, "temperature": 0.0})), "--reasoning-effort off --max-tokens 512 --reasoning-budget 1024 --temp 0");
    let schema = "{\"type\": \"array\",\n \"items\": {\"enum\": [\"it's\"]}}";
    assert_eq!(of(json!({"schema": schema})), format!("--json-schema {schema}"));
    assert_eq!(of(json!({"regex": r"\d{3} it's"})), r"--regex '\d{3} it'\''s'");
    assert_eq!(of(json!({"choices": "yes\nno"})), "--choice 'yes\nno'");
    assert_eq!(of(json!({})), "");
}

#[test]
fn what_its_dialog_had_is_its_loaders() {
    let of = |model: &str, set: Value| { let (own, loader) = now(model, set); assert_eq!(own, ""); loader };
    let precision = json!({"dense.w": "int8", "dense.a": "fp16", "experts.w": "int4", "head.a": "int8", "vision.w": "int8", "vision.a": "int8", "kv.w": "auto"});
    let own = json!({"spec": "mtp:3", "spec_file": "C:\\models\\a b.gguf", "lossy": ["moe-bf16", "gdn-fp16"], "slots": 8, "chunk": 1024, "decode_chunk": 0, "kv": "ram"});
    assert_eq!(
        of(MODEL, json!({"precision": precision, "llm": own})),
        r"--dense int8/fp16 --experts int4 --head file/int8 --vision int8/int8 --kv ram --spec mtp:3 --spec-file 'C:\models\a b.gguf' --lossy moe-bf16 --free-rounding --slots 8 --chunk 1024 --decode-chunk 0"
    );
    assert_eq!(of(MODEL, json!({"precision": {"kv.w": "bf16"}, "llm": {"spec": "auto", "lossy": ["gdn-fp16"]}})), "--kv bf16 --free-rounding");
    // (one file, on the image engine: its layers are the text encoder's, what only korat-llm has did nothing)
    assert_eq!(of("qwen3vl_8b.safetensors", json!({"precision": {"te.a": "int8", "vision.a": "int8", "dense.w": "int4"}, "llm": {"slots": 8}})), "--dense file/int8 --vision file/int8");
}

/// Two that share a loader and were started with different things have one each; what the loader itself had stays with both.
#[test]
fn text_generations_that_differ_have_a_loader_each() {
    let mut g = Graph::default();
    let (l, a, b, c) = (g.add(Op::LoadLlm, 0.0, 0.0), g.add(Op::TextGen, 400.0, 0.0), g.add(Op::TextGen, 400.0, 600.0), g.add(Op::TextGen, 400.0, 900.0));
    g.node_mut(l).unwrap().params.extend(json!({"model": MODEL, "rounding": true}).as_object().unwrap().clone());
    [a, b, c].into_iter().for_each(|id| wire(&mut g, (l, 0), id, LLM));
    set(&mut g, b, &[("llm", json!({"slots": 8}))]);
    renewed(&mut g);
    let of = |id: u64| { let l = source(&g, id, LLM).unwrap().0; (l, g.node(l).unwrap().text("model"), line(&g, l)) };
    assert_eq!((of(a), of(c)), ((l, MODEL.into(), FREE.into()), (l, MODEL.into(), FREE.into())));
    assert!(of(b).0 != l && (of(b).1.as_str(), of(b).2.as_str()) == (MODEL, "--free-rounding --slots 8"), "{:?}", of(b));
}

/// A service of before named its model itself: a loader stands in front of it now, with all it said of the model and what its requests got.
#[test]
fn a_services_model_comes_from_a_loader() {
    let of = |set: Value| {
        let mut g = Graph::default();
        let s = g.add(Op::LlmServe, 0.0, 0.0);
        g.node_mut(s).unwrap().params.extend(set.as_object().unwrap().clone());
        renewed(&mut g);
        let l = g.node(source(&g, s, LLM).unwrap().0).unwrap();
        assert_eq!((g.nodes.len(), l.op, g.node(s).unwrap().text("name"), g.node(s).unwrap().text("protocol")), (2, Op::LoadLlm, "agent".to_owned(), "全部".to_owned()));
        (l.text("model"), l.params["loras"].clone(), l.text(ARGS))
    };
    let new = json!({"enabled": true, "name": "agent", "model": MODEL, "loras": [["a.gguf", 0.5]], "ctx": 65536.0, "effort": "高", "max_tokens": 32768.0, "temperature": 1.0, "top_p": 0.95, "top_k": 20.0, "rounding": false});
    // (without a word a service's answers go on to the end of its context: the limit it had is said)
    let asks = "--reasoning-effort high --max-tokens 32768 --temp 1 --top-p 0.95 --top-k 20";
    assert_eq!(of(new.clone()), (MODEL.into(), json!([["a.gguf", 0.5]]), asks.into()));
    let mut set = new.clone();
    set.as_object_mut().unwrap().extend(json!({"ctx": 131072.0, "rounding": true, "precision": {"experts.w": "int4", "experts.a": "fp8"}, "llm": {"spec": "mtp:2", "slots": 16}}).as_object().unwrap().clone());
    assert_eq!(of(set).2, format!("--ctx 131072 {asks} --experts int4/fp8 --spec mtp:2 --slots 16 --free-rounding"));
    let mut one = new;
    one.as_object_mut().unwrap().extend(json!({"model": "qwen3vl_8b.safetensors", "ctx": 8192.0, "precision": {"te.a": "int8", "vision.w": "int8", "vision.a": "bf16"}, "llm": {"slots": 16}}).as_object().unwrap().clone());
    assert_eq!(of(one).2, format!("{asks} --dense file/int8 --vision int8/bf16"));
}

/// A file's text generation had its model from a Load Text Encoder: that is a language model's loader now, one of its own where an encoder reads the other, the same one past a Switch.
#[test]
fn a_text_encoder_that_wrote_is_a_language_model() {
    let mut app = crate::graph::tests::demo_app();
    let node = |id: u64, op: &str, params: Value, ins: &[&str], outs: &[&str]| json!({"id": id, "op": op, "x": id * 100, "y": 0, "params": params, "ins": ins, "outs": outs});
    let w = |from: u64, to: u64, port: usize| json!({"from": from, "out": 0, "to": to, "port": port});
    let file = json!({"version": 13, "wires": [w(1, 2, 0), w(3, 4, 0), w(3, 5, 0), w(3, 6, 0), w(7, 8, 1), w(8, 9, 0), w(11, 3, 0)], "nodes": [
        node(1, "load-te", json!({"te": "Qwen3.5-9B", "loras": [["a.gguf", 0.5]], "rounding": true, "activation": "int8"}), &[], &["text_encoder"]), node(2, "text-gen", json!({"prompt": "a", "llm": {"slots": 2}}), &["te"], &["reply"]),
        node(3, "load-te", json!({"te": "qwen3vl_8b.safetensors", "activation": "int8"}), &["rounding"], &["text_encoder"]), node(4, "text-encode", json!({"prompt": "b", "_fam": "qwen"}), &["te"], &[]),
        node(5, "text-gen", json!({"prompt": "c"}), &["te"], &[]), node(6, "text-gen", json!({"prompt": "d", "temperature": 0.5}), &["te"], &[]),
        node(7, "load-te", json!({"te": "Qwen3.5-9B"}), &[], &["text_encoder"]), node(8, "switch", json!({}), &[], &[]), node(9, "text-gen", json!({"prompt": "e"}), &["te"], &[]),
        node(11, "boolean", json!({"value": true}), &[], &[]),
    ]});
    let g = opened(&mut app, 1, &file);
    let fed = |id: u64| source(&g, id, LLM).map(|(from, _)| from).unwrap();
    let is = |id: u64| { let n = g.node(id).unwrap(); (n.op, n.text("model"), n.text(ARGS)) };
    assert_eq!((fed(2), is(1), g.node(1).unwrap().params["loras"].clone()), (1, (Op::LoadLlm, "Qwen3.5-9B".into(), "--free-rounding --slots 2".into()), json!([["a.gguf", 0.5]])));
    // (the encoder keeps its own; the two that wrote with it share another)
    let own = fed(5);
    assert!(own != 3 && fed(6) == own && source(&g, 4, "te") == Some((3, 0)));
    assert_eq!((is(own), g.node(3).unwrap().op, line(&g, 6)), ((Op::LoadLlm, "qwen3vl_8b.safetensors".into(), "--dense file/int8 --vision file/int8".into()), Op::LoadTe, "--temp 0.5".into()));
    let front = source(&g, 3, ARGS).unwrap().0;
    assert_eq!((g.node(front).unwrap().text("text"), source(&g, front, "rounding")), ("--free-rounding {rounding} --act int8".into(), Some((11, 0))));
    assert_eq!((is(7).0, fed(9), g.nodes.len()), (Op::LoadLlm, 8, 12));
}

/// What was wired into these options comes over one text, with what was only written beside it; a wire goes before what the node said.
#[test]
fn wires_into_them_are_a_text_in_front() {
    let file = json!({"version": file::VERSION, "wires": [
            {"from": 2, "out": 0, "to": 1, "port": 0}, {"from": 3, "out": 0, "to": 1, "port": 1}, {"from": 4, "out": 0, "to": 1, "port": 2}, {"from": 5, "out": 0, "to": 1, "port": 3}, {"from": 6, "out": 0, "to": 1, "port": 4}],
        "nodes": [
            {"id": 1, "op": "text-gen", "x": 500, "y": 0, "ins": ["te", "temperature", "top_k", "effort", "regex"],
             "params": {"prompt": "hi", "temperature": 1.0, "top_k": 20.0, "top_p": 0.9, "effort": "高", "seed": 7.0, "control": "固定", "regex": "", "schema": "{\"type\": \"object\"}"}},
            {"id": 2, "op": "load-te", "x": 0, "y": 0, "params": {"te": "Qwen3.5-9B"}},
            {"id": 3, "op": "number", "x": 0, "y": 200, "params": {"value": 0.25}}, {"id": 4, "op": "number", "x": 0, "y": 300, "params": {"value": 40.0}},
            {"id": 5, "op": "boolean", "x": 0, "y": 400, "params": {"value": false}}, {"id": 6, "op": "text", "x": 0, "y": 500, "params": {"text": "[a-z]+"}}]});
    let mut app = crate::graph::tests::demo_app();
    let g = opened(&mut app, 1, &file);
    let (front, out) = source(&g, 1, ARGS).expect("a text is wired in");
    assert_eq!((out, g.nodes.len(), source(&g, 1, LLM)), (0, 7, Some((2, 0))));
    assert_eq!(g.node(front).unwrap().text("text"), "--temp {temperature} --top-k {top_k:.0f} --reasoning-effort {effort} --regex '{regex}' --top-p 0.9 --seed 7 --json-schema {{\"type\": \"object\"}}");
    for (name, from) in [("temperature", 3), ("top_k", 4), ("effort", 5), ("regex", 6)] {
        assert_eq!(source(&g, front, name), Some((from, 0)), "{name}");
    }
    assert!(line(&g, 1).is_empty() && gone(Op::TextGen).iter().all(|k| !g.node(1).unwrap().params.contains_key(*k)));
}
