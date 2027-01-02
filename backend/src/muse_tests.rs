//! Muse Glimmer 1.5 30B as its makers publish it (testdata/muse_files.json, made by muse_files.py: the headers of its files and what lies beside them, no weights): what is said of it, how it
//! is started, its prompts and replies from a request to korat-llm's lines and back. (Its template and its processor: template.rs and sight/tests.rs against transformers.)

use crate::bare_lm;
use crate::chat_tests::{answers, dir, engine, fixture, folder, joined, post, told};
use crate::llm::{self, Words};
use crate::openai::{Served, Serving};
use crate::state::App;
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};
use std::sync::Arc;

const BF16: &str = "Muse-Glimmer-1.5-30B";
const INT4: &str = "Muse-Glimmer-1.5-30B-INT4";
const NVFP4: &str = "Muse-Glimmer-1.5-30B-NVFP4";
const SPECIAL: &[&str] = &["<|begin_of_text|>", "<|end_of_text|>", "<|eot|>", "<|eom|>", "<|start|>", "<|message|>", "<|image_start|>", "<|image_end|>", "<|patch|>", "<|video|>", "<|vid_start|>", "<|vid_frame_separator|>", "<|vid_end|>"];
const START: u32 = 260;
const MESSAGE: u32 = 261;
const EOM: u32 = 259;

fn published(repo: &str) -> Value {
    serde_json::from_str::<Value>(include_str!("../testdata/muse_files.json")).unwrap()[repo].clone()
}

/// The file with all of a repository's tensors, none of their bytes.
fn weights(repo: &str, to: &Path) {
    let mut at = 0;
    let mut h = Map::new();
    let published = published(repo);
    for (k, v) in published["header"].as_object().unwrap() {
        let n = if !k.contains("{}") { 1 } else if k.contains("vision_tower") { 50 } else { 52 };
        let len = v[1].as_array().unwrap().iter().map(|x| x.as_u64().unwrap()).product::<u64>() * match v[0].as_str().unwrap() { "F32" => 4, "BF16" | "F16" => 2, _ => 1 };
        for i in 0..n {
            h.insert(k.replace("{}", &i.to_string()), json!({"dtype": v[0], "shape": v[1], "data_offsets": [at, at + len]}));
            at += len;
        }
    }
    let j = serde_json::to_vec(&h).unwrap();
    std::fs::create_dir_all(to.parent().unwrap()).unwrap();
    std::fs::write(to, [&(j.len() as u64).to_le_bytes()[..], &j].concat()).unwrap();
}

/// A repository's folder, its tokenizer one of bytes.
fn repository(root: &Path, repo: &str) -> PathBuf {
    let d = folder(&root.join(repo), llm_config::MUSE, SPECIAL, Some(&fixture("meta-models/Muse-Glimmer-1.5-30B")));
    let p = published(repo);
    let mut c = published(BF16)["config"].clone();
    c.as_object_mut().unwrap().extend(p["config"].as_object().unwrap().clone());
    for (f, v) in [("config.json", &c), ("generation_config.json", &p["generation_config.json"]), ("processor_config.json", &p["processor_config.json"])] {
        std::fs::write(d.join(f), v.to_string()).unwrap();
    }
    weights(repo, &d.join("model.safetensors"));
    d
}

use crate::llm_config;

fn options(d: &Path, p: Value, o: Value) -> Result<Vec<String>, String> {
    llm::options(d, Some(&p), Some(&o)).map_err(|e| e.to_string())
}

#[test]
fn the_makers_folders() {
    let root = dir("muse-folders");
    for (repo, args) in [(BF16, &[][..] as &[[&str; 2]]), (INT4, &[["--dense", "file/i8"], ["--head", "file/i8"]]), (NVFP4, &[])] {
        let d = repository(&root, repo);
        assert_eq!((llm::model_type(&d).as_deref(), llm::can(&d).experts, llm::refused(&d), llm::longest(&d)), (Some("muse_glimmer"), false, None, Some(1 << 20)), "{repo}");
        let v = llm::describe(&d);
        let want = json!({"thinks": true, "efforts": ["low", "medium", "high", "xhigh"], "tools": true, "experts": false, "modalities": ["image", "video"], "tower": true, "lossy": ["rounding"], "guesses": null, "drafters": null, "error": null, "ctx": 1048576});
        want.as_object().unwrap().iter().for_each(|(k, w)| assert_eq!(v[k], *w, "{repo}: {k}"));
        // (INT4: with 8-bit activations, as the makers run it, where nothing else is said)
        assert_eq!((llm::can(&d).as_made, llm::options(&d, None, None).unwrap().len()), (args.iter().map(|a| a.map(str::to_owned)).collect::<Vec<_>>(), 0), "{repo}");
        let w = Words::cached(&d).unwrap();
        let s = w.defaults(false);
        assert_eq!((s.temperature, s.top_p, s.top_k, s.min_p, s.presence_penalty, s.repetition_penalty), (1.0, 0.95, 64, 0.0, 0.0, 1.0));
        // (<|eom|> ends a message, not the reply)
        assert_eq!((w.ends.contains(&258), w.ends.contains(&EOM)), (true, false), "{:?}", w.ends);
    }
    let (four, nv) = (root.join(INT4), root.join(NVFP4));
    assert_eq!(options(&four, json!({"dense.a": "bf16", "head.a": "bf16"}), json!({})).unwrap(), ["--dense", "file/bf16", "--head", "file/bf16"]);
    assert_eq!(options(&nv, json!({"dense.a": "bf16"}), json!({})).unwrap(), Vec::<String>::new());
    assert_eq!(options(&four, json!({"dense.w": "fp8", "head.w": "bf16", "vision.w": "int8"}), json!({"lossy": ["rounding", "gdn-fp16"]})).unwrap(), ["--dense", "fp8", "--head", "bf16", "--lossy", "rounding", "--vision", "i8"]);
    assert_eq!(options(&nv, json!({"dense.a": "int8"}), json!({})).unwrap(), ["--dense", "file/i8"]);
    assert_eq!(options(&root.join(BF16), json!({"dense.w": "int8", "dense.a": "int8"}), json!({})).unwrap(), ["--dense", "i8/i8"]);
    for (d, what) in [(&four, "W int4 (packed) / A int8"), (&nv, "W nvfp4 / A int8")] {
        assert!(options(d, json!({"vision.a": "int8"}), json!({})).unwrap_err().contains(what));
    }
    let _ = std::fs::remove_dir_all(&root);
}

/// One file of weights under any name, nothing beside it: the same model with the makers' numbers; the tokenizer is the one Korat has.
#[test]
fn weights_alone() {
    let root = dir("muse-bare");
    let small = folder(&root.join("small"), "qwen3_next", SPECIAL, None);
    let own = published(BF16)["config"].clone();
    for (repo, stored) in [(BF16, "bf16"), (INT4, "int4 (packed)"), (NVFP4, "nvfp4")] {
        let p = root.join("llm").join(repo).join("glimmer.safetensors");
        weights(repo, &p);
        let b = bare_lm::known(&p).unwrap_or_else(|| panic!("{repo}"));
        for part in ["text_config", "vision_config"] {
            for (k, v) in own[part].as_object().unwrap().iter().filter(|(k, _)| !matches!(k.as_str(), "attention_dropout" | "initializer_range" | "use_cache" | "bos_token_id" | "pad_token_id")) {
                let is = &b.config[part][k];
                let same = match (v, is) {
                    (Value::Number(a), Value::Number(b)) => a.as_f64() == b.as_f64(),
                    (Value::Array(a), Value::Array(b)) if a.iter().all(Value::is_number) => a.iter().map(Value::as_f64).eq(b.iter().map(Value::as_f64)),
                    (Value::Object(_), Value::Object(_)) => v["rope_theta"].as_f64() == is["rope_theta"].as_f64() && v["rope_type"] == is["rope_type"],
                    _ => v == is,
                };
                assert!(same, "{repo}, {part}.{k}: {v}, here {is}");
            }
        }
        ["image_token_id", "video_token_id", "projector_hidden_size", "out_hidden_size", "projector_hidden_act"].iter().for_each(|k| assert_eq!(b.config[k], own[k], "{k}"));
        assert_eq!((bare_lm::stored(&p, false), llm::model_type(&p).as_deref(), llm::longest(&p)), (Some(stored), Some("muse_glimmer"), Some(1 << 20)));
        // the engine is told the same
        assert_eq!(serde_json::from_str::<Value>(&b.for_engine()).unwrap(), b.config);
        bare_lm::with_data(&root.join("nowhere"), || assert!(bare_lm::refused(&p).unwrap().contains("muse_tokenizer.json, is missing"), "{:?}", bare_lm::refused(&p)));
        std::fs::copy(small.join("tokenizer.json"), root.join("muse_tokenizer.json")).unwrap();
        let w = bare_lm::with_data(&root, || {
            assert_eq!(bare_lm::refused(&p), None);
            Words::by_template(&p).unwrap()
        });
        let (text, ..) = w.render(&[crate::openai::ChatMsg { role: "user".into(), text: "Hi".into(), ..Default::default() }], &Default::default()).unwrap();
        assert!(text.starts_with("<|begin_of_text|><|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.\n\nCurrent date: 2026-12-24.\n\nReasoning strength: 512.\n\n"), "{text}");
        assert!(text.ends_with("<|eot|><|start|>user<|message|>Hi<|eot|><|start|>assistant"));
        let s = w.defaults(false);
        assert_eq!((s.temperature, s.top_p, s.top_k, w.ends.contains(&258), w.sight.is_some()), (1.0, 0.95, 64, true, true));
        // (the first one's weights look the same: its config.json beside them says so)
        let mut first = own.clone();
        first["text_config"]["max_position_embeddings"] = json!(131072);
        std::fs::write(p.with_file_name("glimmer.config.json"), first.to_string()).unwrap();
        assert_eq!(llm::longest(&p), Some(131072));
    }
    // cut short, or without its head: a text encoder at best
    let p = root.join("cut/glimmer.safetensors");
    weights(BF16, &p);
    let all = std::fs::read(&p).unwrap();
    let cut = |from: &str, to: &str| {
        let j = String::from_utf8(all[8..].to_vec()).unwrap().replace(from, to);
        std::fs::write(&p, [&(j.len() as u64).to_le_bytes()[..], j.as_bytes()].concat()).unwrap();
        bare_lm::known(&p).is_some()
    };
    assert!(!cut("\"lm_head.weight\"", "\"other.weight\"") && !cut("language_model.layers.51.pre_feed", "x.y") && !cut("[6656]", "[4096]"));
    assert!(cut("model.language_model.", "language_model.model."));
    let _ = std::fs::remove_dir_all(&root);
}

/// The makers' drafter, a repository of its own: no model by itself, offered where it lies beside the one it is for. (korat-llm finds it itself, and takes it where it pays.)
#[test]
fn a_drafter_beside_it() {
    let root = dir("muse-drafter");
    let llm_dir = root.join("models/llm");
    let d = repository(&llm_dir, INT4);
    let a = llm_dir.join(format!("{INT4}-assistant"));
    std::fs::create_dir_all(&a).unwrap();
    let c = json!({"architectures": ["DFlash2DraftModel"], "model_type": "qwen3", "hidden_size": 6656, "num_hidden_layers": 5, "vocab_size": 202048,
        "dflash_config": {"block_size": 16, "mask_token_id": 201818, "target_layer_ids": [1, 13, 25, 37, 49], "conv_kernel_size": 2, "conv_group_size": 16, "selector_rank": 256, "selector_top_k": 16}});
    std::fs::write(a.join("config.json"), c.to_string()).unwrap();
    std::fs::write(a.join("model.safetensors"), b"\x02\0\0\0\0\0\0\0{}").unwrap();
    let dirs = crate::models::ModelDirs { roots: vec![root.join("models")], yaml: vec![] };
    assert_eq!(dirs.llm_folders().into_iter().map(|f| f.2).collect::<Vec<_>>(), [INT4]);
    assert!(llm::refused(&a).unwrap().contains("a block drafter"));
    let v = llm::describe(&d);
    assert_eq!((&v["guesses"], &v["drafters"]), (&json!(null), &json!([{"name": format!("{INT4}-assistant"), "path": a, "guesses": 15}])));
    let quiet = json!({});
    let file = a.to_str().unwrap();
    assert_eq!(options(&d, quiet.clone(), json!({})).unwrap(), Vec::<String>::new());
    assert_eq!(options(&d, quiet.clone(), json!({"spec": "dflash:15", "spec_file": file})).unwrap(), ["--spec-file", file, "--spec", "dflash:15"]);
    assert_eq!(options(&d, quiet.clone(), json!({"spec": "off"})).unwrap(), ["--spec", "off"]);
    assert!(options(&d, quiet.clone(), json!({"spec": "dflash:16"})).unwrap_err().contains("dflash:15"));
    // its own before those of the other formats, whatever they are called; one in its folder before both
    let other = llm_dir.join("A-assistant");
    std::fs::create_dir_all(&other).unwrap();
    std::fs::copy(a.join("config.json"), other.join("config.json")).unwrap();
    assert_eq!((llm::drafters(&d), llm::drafter(&d, None)), (vec![a.clone(), other.clone()], Some(a.clone())));
    let inside = d.join("x-dflash2");
    std::fs::rename(&other, &inside).unwrap();
    assert_eq!((llm::drafter(&d, None), llm::drafter(&d, Some(&a))), (Some(inside), Some(a)));
    let _ = std::fs::remove_dir_all(&root);
}

/// A GGUF file's metadata as the makers publish them, a vocabulary of bytes.
fn metadata() -> Vec<(String, Value)> {
    let words = crate::gguf_lm::tests::byte_words(&[SPECIAL, &["he", "ll", "hell", "hello"]].concat());
    let mut types = vec![1; words.len()];
    types[256..256 + SPECIAL.len()].fill(3);
    let a = |k: &str| format!("muse-glimmer.{k}");
    let template = fixture("meta-models/Muse-Glimmer-1.5-30B");
    vec![("general.architecture".into(), json!("muse-glimmer")), (a("block_count"), json!(52)), (a("context_length"), json!(1 << 20)), (a("embedding_length"), json!(6656)), (a("feed_forward_length"), json!(19968)),
        (a("attention.head_count"), json!(32)), (a("attention.head_count_kv"), json!(2)), (a("attention.key_length"), json!(128)), (a("attention.layer_norm_rms_epsilon"), json!(1e-5)), (a("attention.sliding_window"), json!(2048)), (a("attention.sliding_window_pattern"), json!((0..52).map(|i| i32::from(i % 4 != 3)).collect::<Vec<_>>())),
        (a("rope.freq_base"), json!(5e5)), (a("logit_scale"), json!(0.196)), ("tokenizer.ggml.model".into(), json!("gpt2")), ("tokenizer.ggml.pre".into(), json!("inkling2")),
        ("tokenizer.ggml.tokens".into(), json!(words)), ("tokenizer.ggml.token_type".into(), json!(types)), ("tokenizer.ggml.merges".into(), json!(["h e", "l l"])), ("tokenizer.ggml.bos_token_id".into(), json!(256)),
        ("tokenizer.ggml.eos_token_id".into(), json!(257)), ("tokenizer.ggml.eot_token_id".into(), json!(258)), ("tokenizer.ggml.eom_token_id".into(), json!(259)), ("tokenizer.ggml.add_bos_token".into(), json!(true)),
        ("tokenizer.chat_template".into(), json!(template))]
}

/// Models of this family for the comparison with the plugin (language/tests.rs).
pub fn made(root: &Path) -> Vec<PathBuf> {
    let mut all: Vec<PathBuf> = [BF16, INT4, NVFP4].iter().map(|r| repository(root, r)).collect();
    let write = |n: &str, kv: &[(String, Value)], t: &[(&str, &[u64], u32)]| {
        crate::gguf_lm::tests::write(&root.join(n), &kv.iter().map(|(k, v)| (k.as_str(), v.clone())).collect::<Vec<_>>(), t);
        root.join(n)
    };
    let tensors: &[(&str, &[u64], u32)] = &[("token_embd.weight", &[6656, 273], 12), ("output.weight", &[6656, 273], 12), ("blk.0.attn_norm.weight", &[6656], 0)];
    all.push(write("alone/Muse-Q4_K.gguf", &metadata(), tensors));
    let mut kv = metadata();
    kv.retain(|(k, _)| k != "tokenizer.chat_template");
    all.push(write("sees/Muse-Q4_K.gguf", &kv, tensors));
    let n = |k: &str, v: u32| (format!("clip.vision.{k}"), json!(v));
    let see = [("general.architecture".to_owned(), json!("clip")), ("general.type".into(), json!("mmproj")), ("clip.vision.projector_type".into(), json!("muse-glimmer-1.5")), n("projection_dim", 6656), n("patch_size", 14), n("spatial_merge_size", 2), n("block_count", 50), n("embedding_length", 1536), n("feed_forward_length", 8960), n("attention.head_count", 16)];
    write("sees/mmproj-Muse.gguf", &see, &[("v.patch_embd.weight", &[14, 14, 3, 1536], 0), ("v.position_embd.weight", &[1536, 1024], 0)]);
    write("sees/dflash-Muse.gguf", &[("general.architecture".into(), json!("dflash")), ("dflash.embedding_length".into(), json!(6656)), ("dflash.block_size".into(), json!(16)), ("dflash.selector_rank".into(), json!(256))], &[("blk.0.attn_norm.weight", &[6656], 0)]);
    all
}

/// The makers' three GGUF files in one folder (their metadata as published, a vocabulary of bytes).
#[test]
fn gguf_files() {
    let root = dir("muse-gguf");
    let mut kv = metadata();
    let write = |n: &str, kv: &[(String, Value)], t: &[(&str, &[u64], u32)]| {
        crate::gguf_lm::tests::write(&root.join(n), &kv.iter().map(|(k, v)| (k.as_str(), v.clone())).collect::<Vec<_>>(), t);
        root.join(n)
    };
    let f = write("Muse-Q4_K.gguf", &kv, &[("token_embd.weight", &[6656, 273], 12), ("output.weight", &[6656, 273], 12), ("blk.0.attn_norm.weight", &[6656], 0)]);
    let v = llm::describe(&f);
    assert_eq!((llm::refused(&f), llm::model_type(&f).as_deref(), &v["modalities"], &v["efforts"], &v["thinks"], &v["tools"]), (None, Some("muse_glimmer"), &json!([]), &json!(["low", "medium", "high", "xhigh"]), &json!(true), &json!(true)), "{v}");
    // the encoder of its pictures and the drafter beside it
    let see = |key: &str, kind: &str| vec![("general.architecture".to_owned(), json!("clip")), ("general.type".into(), json!("mmproj")), (key.into(), json!(kind)), ("clip.vision.projection_dim".into(), json!(6656)), ("clip.vision.patch_size".into(), json!(14)), ("clip.vision.spatial_merge_size".into(), json!(2)),
        ("clip.vision.block_count".into(), json!(50)), ("clip.vision.embedding_length".into(), json!(1536)), ("clip.vision.feed_forward_length".into(), json!(8960)), ("clip.vision.attention.head_count".into(), json!(16))];
    let patches: &[(&str, &[u64], u32)] = &[("v.patch_embd.weight", &[14, 14, 3, 1536], 0), ("v.position_embd.weight", &[1536, 1024], 0)];
    // (the first one's as llama.cpp's converter names it; then 1.5's as it is published; one of another kind is not taken for theirs)
    let m = write("mmproj-Muse.gguf", &see("clip.projector_type", "pixtral"), patches);
    assert_eq!(crate::sight::mmproj(&f), None);
    write("mmproj-Muse.gguf", &see("clip.projector_type", "muse-glimmer"), patches);
    let ratio = || crate::llm_config::Config::read(&f).unwrap().top()["vision_config"].clone();
    assert_eq!((ratio()["patch_size"].as_u64(), ratio()["video_compression_ratio"].as_u64()), (Some(14), None));
    write("mmproj-Muse.gguf", &see("clip.vision.projector_type", "muse-glimmer-1.5"), patches);
    assert_eq!(ratio()["video_compression_ratio"].as_u64(), Some(4));
    let draft = write("dflash-Muse-Q4_K.gguf", &[("general.architecture".into(), json!("dflash")), ("dflash.embedding_length".into(), json!(6656)), ("dflash.block_size".into(), json!(16)), ("dflash.selector_rank".into(), json!(256))], &[("blk.0.attn_norm.weight", &[6656], 0)]);
    assert_eq!((crate::gguf_lm::file(&root), crate::sight::mmproj(&f)), (Some(f.clone()), Some(m)));
    let v = llm::describe(&f);
    assert_eq!((&v["modalities"], &v["tower"], &v["guesses"], &v["drafters"][0]["path"]), (&json!(["image", "video"]), &json!(true), &json!(null), &json!(draft)), "{v}");
    // (korat-llm finds a dflash-*.gguf itself)
    assert_eq!(options(&f, json!({"dense.a": "int8"}), json!({})).unwrap(), ["--dense", "file/i8"]);
    let w = Words::cached(&f).unwrap();
    let s = w.defaults(false);
    assert_eq!((w.ends.clone(), s.temperature, s.top_p, s.top_k), (vec![257, 258], 1.0, 0.95, 64));
    // a word that is a token is that token, whatever the merges make of it; one bos_token, the template's
    assert_eq!(w.encode("hello").unwrap(), [256, 272]);
    let ask = [crate::openai::ChatMsg { role: "user".into(), text: "Hi".into(), ..Default::default() }];
    assert_eq!(w.prompt(&ask, &Default::default(), &[]).unwrap().0.iter().filter(|t| **t == 256).count(), 1);
    // without a template of its own: the makers'
    kv.retain(|(k, _)| k != "tokenizer.chat_template");
    write("Muse-Q4_K.gguf", &kv, &[("token_embd.weight", &[6656, 273], 12), ("blk.0.attn_norm.weight", &[6656], 0)]);
    let own = crate::gguf_lm::template(&f).unwrap().unwrap();
    assert_eq!((own.messages, own.render(&ask, &Default::default(), &|_, n| Some(n)).unwrap().0), (true, w.render(&ask, &Default::default()).unwrap().0));
    let _ = std::fs::remove_dir_all(&root);
}

fn weather() -> Value {
    json!([{"type": "function", "function": {"name": "weather", "description": "d", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}}},
           {"type": "function", "function": {"name": "now", "parameters": {"type": "object", "properties": {}}}}])
}

/// The 1.5 folder on a korat-llm that writes down what it is told.
async fn serve(d: &Path) -> (Arc<App>, Arc<llm::LlmEngine>) {
    let model = repository(d, BF16);
    let program = engine(d);
    let e = llm::LlmEngine::start(&crate::instance::Instance::default().engine_spec(), &program, &model, None, &["--ctx".to_owned(), "16384".into()], false).await.unwrap();
    let serving = Serving { name: "m".into(), root: BF16.into(), what: Served::Llm(e.clone()), origins: vec![], last_task: Default::default() };
    (crate::queue::tests::app_serving(Some(Arc::new(serving))), e)
}

fn call(name: &str, params: &str) -> String {
    format!(" to={name}<|message|><atem:function_calls>\n<atem:invoke name=\"{name}\">\n{params}</atem:invoke>\n</atem:function_calls>")
}

#[tokio::test]
async fn chats_with_functions() {
    let d = dir("muse-chat");
    let (app, e) = serve(&d).await;
    let next = "<|eom|><|start|>assistant";
    answers(&d, &format!(" to=self<|message|>I look — 看.{next} to=commentary<|message|>One moment.{next}{}{next}{}<|eot|>", call("weather", "<atem:parameter name=\"city\">São</atem:parameter>\n<atem:parameter name=\"days\">2</atem:parameter>\n"), call("now", "")), SPECIAL, "stop");
    let ask = json!({"role": "user", "content": "Weather?"});
    let body = json!({"messages": [{"role": "system", "content": "Be brief."}, ask], "tools": weather(), "reasoning_effort": "medium"});
    let (status, all) = post(&app, "/v1/chat/completions", body.clone()).await;
    assert_eq!(status, 200, "{all}");
    let v: Value = serde_json::from_str(&all).unwrap();
    let (c, m) = (&v["choices"][0], &v["choices"][0]["message"]);
    assert_eq!((m["content"].as_str(), m["reasoning_content"].as_str(), c["finish_reason"].as_str()), (Some("One moment."), Some("I look — 看."), Some("tool_calls")), "{all}");
    let f = |i: usize| (m["tool_calls"][i]["function"]["name"].as_str().unwrap(), m["tool_calls"][i]["function"]["arguments"].as_str().unwrap());
    assert_eq!((f(0), f(1), m["tool_calls"].as_array().unwrap().len()), (("weather", "{\"city\":\"São\",\"days\":2}"), ("now", "{}"), 2));
    // what korat-llm was told
    let (prompt, g) = told(&d, SPECIAL);
    assert!(prompt.contains("Reasoning strength: 32.") && prompt.contains("Be brief.") && prompt.contains("\n{\"name\": \"weather\", \"description\": \"d\", \"parameters\": {\"properties\": {\"city\": ") && prompt.ends_with("<|start|>user<|message|>Weather?<|eot|><|start|>assistant"), "{prompt}");
    assert_eq!((g["top_k"].as_i64(), g["stop"].clone(), g["grammar"].is_null(), g["think"].is_null()), (Some(64), json!([200001, 200008, 257, 258]), true, true));
    // the places to keep: behind the system message with its functions (and the head of a question), and in front of the reply
    let ids = g["tokens"].as_array().unwrap();
    let at: Vec<usize> = g["cache_at"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
    assert!(at.len() == 2 && ids[at[0]] == MESSAGE && ids[at[1]] == START && at[1] == ids.len() - 1 - "assistant".len(), "{at:?} of {}", ids.len());
    // streamed: the same; an Anthropic client too
    let mut s = body.clone();
    s["stream"] = json!(true);
    let (think, text, calls, finish) = joined(&post(&app, "/v1/chat/completions", s).await.1);
    assert_eq!((think.as_str(), text.as_str(), finish.as_str()), ("I look — 看.", "One moment.", "tool_calls"));
    assert_eq!(calls.iter().map(|c| (c.1.as_str(), c.2.as_str())).collect::<Vec<_>>(), [("weather", "{\"city\":\"São\",\"days\":2}"), ("now", "{}")]);
    let tools = json!([{"name": "weather", "input_schema": weather()[0]["function"]["parameters"]}]);
    let (_, a) = post(&app, "/v1/messages", json!({"max_tokens": 100, "messages": [ask], "tools": tools})).await;
    let a: Value = serde_json::from_str(&a).unwrap();
    let kinds: Vec<&str> = a["content"].as_array().unwrap().iter().map(|b| b["type"].as_str().unwrap()).collect();
    assert_eq!((kinds, &a["content"][2]["input"], a["stop_reason"].as_str()), (vec!["thinking", "text", "tool_use", "tool_use"], &json!({"city": "São", "days": 2}), Some("tool_use")), "{a}");
    // one call a turn: over at the second; a stop string is for the text alone
    let mut one = body.clone();
    (one["parallel_tool_calls"], one["stop"]) = (json!(false), json!(["São", "ent.X"]));
    let v: Value = serde_json::from_str(&post(&app, "/v1/chat/completions", one).await.1).unwrap();
    assert_eq!((v["choices"][0]["message"]["tool_calls"].as_array().unwrap().len(), v["choices"][0]["message"]["content"].as_str()), (1, Some("One moment.")));
    // the next turn: what it thought, said and called stands as it wrote it, so the kept text goes on to its end
    let mut chat = body["messages"].as_array().unwrap().clone();
    let result = |i: usize, t: &str| json!({"role": "tool", "tool_call_id": m["tool_calls"][i]["id"], "content": t});
    chat.extend([m.clone(), result(0, "sun"), result(1, "9:05")]);
    answers(&d, " to=user<|message|>Sunny.<|eot|>", SPECIAL, "stop");
    let (status, a) = post(&app, "/v1/chat/completions", json!({"messages": chat, "tools": weather(), "reasoning_effort": "medium"})).await;
    let v: Value = serde_json::from_str(&a).unwrap();
    assert_eq!((status, v["choices"][0]["message"]["content"].as_str(), v["choices"][0]["message"]["reasoning_content"].as_str().unwrap_or("")), (200, Some("Sunny."), ""), "{a}");
    let (more, _) = told(&d, SPECIAL);
    let turn = format!("{prompt} to=self<|message|>I look — 看.{next} to=commentary<|message|>One moment.{next}{}{next}{}<|eot|><|start|>tool weather<|message|><tool_output name=\"weather\">\nsun\n</tool_output><|eot|>", call("weather", "<atem:parameter name=\"city\">São</atem:parameter>\n<atem:parameter name=\"days\">2</atem:parameter>\n"), call("now", ""));
    assert!(more.starts_with(&turn), "{more}\n---\n{turn}");
    // no functions offered: what it writes is shown as it is; nothing but its thinking
    answers(&d, &call("now", ""), SPECIAL, "stop");
    let v: Value = serde_json::from_str(&post(&app, "/v1/chat/completions", json!({"messages": [ask]})).await.1).unwrap();
    assert_eq!((v["choices"][0]["message"]["content"].as_str(), v["choices"][0]["finish_reason"].as_str()), (Some("<atem:function_calls>\n<atem:invoke name=\"now\">\n</atem:invoke>\n</atem:function_calls>"), Some("stop")));
    answers(&d, " to=self<|message|>Hm", SPECIAL, "length");
    let v: Value = serde_json::from_str(&post(&app, "/v1/chat/completions", json!({"messages": [ask]})).await.1).unwrap();
    assert_eq!((v["choices"][0]["message"]["reasoning_content"].as_str(), v["choices"][0]["message"]["content"].as_str().unwrap_or(""), v["choices"][0]["finish_reason"].as_str()), (Some("Hm"), "", Some("length")));
    assert!(told(&d, SPECIAL).0.contains("Reasoning strength: 512."));
    e.stop().await;
    let _ = std::fs::remove_dir_all(&d);
}

/// Efforts by both names, what has to be called, forms of the answer, a budget for the thinking: what korat-llm is told.
#[tokio::test]
async fn what_is_asked_of_the_answer() {
    let d = dir("muse-asked");
    let (app, e) = serve(&d).await;
    answers(&d, " to=user<|message|>{\"x\": 1}<|eot|>", SPECIAL, "stop");
    let ask = |more: Value| {
        let mut b = json!({"messages": [{"role": "user", "content": "?"}]});
        b.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        let (app, d) = (app.clone(), d.clone());
        async move {
            let (status, a) = post(&app, "/v1/chat/completions", b).await;
            assert_eq!(status, 200, "{a}");
            told(&d, SPECIAL)
        }
    };
    for (word, n) in [("low", 8), ("medium", 32), ("high", 256), ("xhigh", 512), ("none", 8), ("max", 512)] {
        assert!(ask(json!({"reasoning_effort": word})).await.0.contains(&format!("Reasoning strength: {n}.")), "{word}");
    }
    assert!(ask(json!({"chat_template_kwargs": {"reasoning_effort": "medium", "current_date": "2027-01-02"}})).await.0.contains("Current date: 2027-01-02.\n\nReasoning strength: 32."));
    // calls: the grammar of a reply in messages, by the tokens' numbers
    let text = |g: &Value| g["grammar"]["text"].as_str().unwrap_or_else(|| panic!("{g}")).to_owned();
    let (_, g) = ask(json!({"tools": weather(), "tool_choice": "required"})).await;
    assert!(text(&g).starts_with(&format!("root ::= korat-thinking* (r-1 | r-2) (<[{EOM}]> <[{START}]> \"assistant\" (r-1 | r-2))*\n")) && text(&g).contains(&format!("\" to=weather\" <[{MESSAGE}]> \"<atem:function_calls>")) && g["grammar"].get("after").is_none(), "{}", text(&g));
    let (_, g) = ask(json!({"tools": weather(), "tool_choice": {"type": "function", "function": {"name": "now"}}, "parallel_tool_calls": false})).await;
    assert!(text(&g).starts_with("root ::= korat-thinking* (r-1)\n") && !text(&g).contains("weather"), "{}", text(&g));
    // a schema: held to, and said to the model as its makers have it
    let form = json!({"type": "json_schema", "json_schema": {"name": "n", "schema": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}});
    let (prompt, g) = ask(json!({"response_format": form})).await;
    assert!(text(&g).starts_with(&format!("root ::= korat-thinking* \" to=user\" <[{MESSAGE}]> shaped-answer\n")));
    assert!(prompt.contains("the output must adhere to the following json schema: {\"properties\": {\"x\": {\"type\": \"integer\"}}, \"required\": [\"x\"], \"type\": \"object\"}\n"), "{prompt}");
    let (_, g) = ask(json!({"response_format": form, "tools": weather()})).await;
    assert!(text(&g).contains(&format!(" | \" to=user\" <[{MESSAGE}]> ws ")));
    // a budget: the prompt begins the thinking, so that its tokens can be counted; a form stands behind it
    let (prompt, g) = ask(json!({"thinking_token_budget": 100, "response_format": form})).await;
    assert!(prompt.ends_with("<|eot|><|start|>assistant to=self<|message|>"), "{prompt}");
    assert_eq!((g["think"]["open"].as_i64(), g["think"]["close"].as_u64(), g["think"]["in"].as_bool(), g["think"]["most"].as_u64(), g["think"]["then"].as_array().unwrap().last().unwrap().as_u64()), (Some(-1), Some(EOM.into()), Some(true), Some(100), Some(EOM.into())));
    assert!(g["grammar"]["after"] == EOM && text(&g).starts_with(&format!("root ::= <[{START}]> \"assistant\" korat-thinking* \" to=user\"")), "{g}");
    answers(&d, "Hm.<|eom|><|start|>assistant to=user<|message|>Yes.<|eot|>", SPECIAL, "stop");
    let (_, a) = post(&app, "/v1/messages", json!({"max_tokens": 1000, "thinking": {"type": "enabled", "budget_tokens": 1024}, "messages": [{"role": "user", "content": "?"}]})).await;
    let a: Value = serde_json::from_str(&a).unwrap();
    assert_eq!((a["content"][0]["thinking"].as_str(), a["content"][1]["text"].as_str()), (Some("Hm."), Some("Yes.")), "{a}");
    e.stop().await;
    let _ = std::fs::remove_dir_all(&d);
}

/// Pictures and videos of a request, OpenAI's way and Anthropic's: the marks around them, the files, what they count for.
#[tokio::test]
async fn pictures_and_videos() {
    let d = dir("muse-seen");
    let (app, e) = serve(&d).await;
    answers(&d, " to=user<|message|>A cat.<|eot|>", SPECIAL, "stop");
    let png = |w: u32, h: u32| crate::sight::tests::png(w, h, [9, 8, 7, 255]);
    let seen = async |path: &str, body: Value| {
        let (status, a) = post(&app, path, body).await;
        assert_eq!(status, 200, "{a}");
        let (p, g) = told(&d, SPECIAL);
        (p[p.find("<|start|>user").unwrap()..].to_owned(), g, serde_json::from_str::<Value>(&a).unwrap())
    };
    let film = json!({"type": "video", "video": [png(112, 56), png(112, 56), png(112, 56)], "fps": 2.0});
    let chat = |more: Value| {
        let mut b = json!({"messages": [{"role": "user", "content": [{"type": "text", "text": "<|patch|>?"}, {"type": "image_url", "image_url": {"url": png(56, 84)}}, film]}]});
        b.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        b
    };
    let (p, g, a) = seen("/v1/chat/completions", chat(json!({}))).await;
    assert_eq!(p, "<|start|>user<|message|>< |patch|>?<|image_start|><|patch|><|image_end|><|vid_start|>Time: 0.0s<|video|><|vid_frame_separator|>Time: 1.0s<|video|><|vid_end|><|eot|><|start|>assistant");
    let m = g["media"].as_array().unwrap();
    assert_eq!((m.len(), &m[0]["w"], &m[0]["h"], &m[1]["n"], m[0].get("max_pixels"), m[1].get("max_pixels")), (2, &json!(56), &json!(84), &json!(3), None, None));
    assert_eq!(std::fs::read_to_string(d.join("files")).unwrap().split_whitespace().collect::<Vec<_>>(), [(56 * 84 * 3).to_string(), (112 * 56 * 3 * 3).to_string()]);
    // (6 blocks of 28 pixels; two steps of 2 x 1 blocks of 56: 8 more than the tokens that were sent)
    assert_eq!(a["usage"]["prompt_tokens"].as_u64().unwrap() as usize, g["tokens"].as_array().unwrap().len() + 5 + 2);
    // fewer tokens, by vLLM's names and by pixels (of 1 x 1 and 2 x 1 blocks, as near as each other, the official code takes the first)
    let (_, g, a) = seen("/v1/chat/completions", chat(json!({"mm_processor_kwargs": {"max_image_tokens": 2, "max_video_frame_tokens": 1}}))).await;
    assert_eq!((&g["media"][0]["max_pixels"], &g["media"][1]["max_pixels"]), (&json!(2 * 28 * 28), &json!(56 * 56)));
    assert_eq!(a["usage"]["prompt_tokens"].as_u64().unwrap() as usize, g["tokens"].as_array().unwrap().len());
    let (_, g, _) = seen("/v1/chat/completions", chat(json!({"mm_processor_kwargs": {"max_pixels": 1100}}))).await;
    assert_eq!((&g["media"][0]["max_pixels"], &g["media"][1]["max_pixels"]), (&json!(784), &json!(56 * 56)));
    // (no more than the model was made for)
    let (_, g, _) = seen("/v1/chat/completions", chat(json!({"mm_processor_kwargs": {"max_image_tokens": 100000}}))).await;
    assert!(g["media"][0].get("max_pixels").is_none());
    let source = json!({"type": "base64", "media_type": "image/png", "data": png(56, 84).split_once(',').unwrap().1});
    let (p, ..) = seen("/v1/messages", json!({"max_tokens": 9, "messages": [{"role": "user", "content": [{"type": "image", "source": source}, {"type": "text", "text": "What?"}]}]})).await;
    assert_eq!(p, "<|start|>user<|message|><|image_start|><|patch|><|image_end|>What?<|eot|><|start|>assistant");
    e.stop().await;
    let _ = std::fs::remove_dir_all(&d);
}

/// Load LLM and Text Generation, and a service: how korat-llm is started for the makers' INT4 folder with its drafter beside it, and what it is asked.
#[tokio::test]
async fn the_loader_and_what_uses_it() {
    let d = dir("muse-nodes");
    let llm_dir = d.join("models/llm");
    let model = repository(&llm_dir, INT4);
    let a = llm_dir.join(format!("{INT4}-assistant"));
    std::fs::create_dir_all(&a).unwrap();
    std::fs::write(a.join("config.json"), json!({"model_type": "qwen3", "hidden_size": 6656, "dflash_config": {"block_size": 16, "selector_rank": 256}}).to_string()).unwrap();
    engine(&d);
    answers(&d, " to=self<|message|>hm<|eom|><|start|>assistant to=user<|message|>One. Two. Three.<|eot|>", SPECIAL, "stop");
    let app = crate::queue::tests::app();
    let spec = {
        let mut i = app.inst.write().unwrap();
        i.model_dirs = Some(crate::models::ModelDirs { roots: vec![d.join("models")], yaml: vec![] });
        i.engine = d.join("korat-engine");
        i.engine_spec()
    };
    app.engine.set_spec(spec).await.unwrap();
    let run = async |loader: &str, args: &str| -> Result<(String, String), String> {
        let nodes = json!({"l": {"type": "load-llm", "inputs": {"model": INT4, "args": loader}}, "g": {"type": "text-gen", "inputs": {"te": ["l", 0], "prompt": "Count.", "args": args}}});
        let (id, _seen) = app.new_job("prompt");
        crate::graph::run_job(&app, &id, serde_json::from_value(json!({"nodes": nodes, "outputs": [["g", 0], ["g", 1]]})).unwrap()).await;
        let jobs = app.jobs.lock().unwrap();
        let last = jobs[&id].events.last().unwrap();
        if last["event"] != "done" {
            return Err(last["detail"].as_str().unwrap_or("").to_owned());
        }
        let mut out = jobs[&id].events.iter().filter(|e| e["event"] == "output").map(|e| e["text"].as_str().unwrap().to_owned());
        Ok((out.next().unwrap(), out.next().unwrap()))
    };
    let started = || crate::chat_tests::started(&d);
    let both = |a: &str, b: &str| Ok((a.to_owned(), b.to_owned()));
    assert_eq!(run("", "").await, both("hm", "One. Two. Three."));
    assert!(started().starts_with(&model.display().to_string()) && started().contains(&format!("{INT4} --dense file/i8 --head file/i8 --ctx ")), "{}", started());
    assert!(told(&d, SPECIAL).0.contains("Reasoning strength: 512."));
    assert_eq!(run("--spec off --dense int8 --free-rounding", "--reasoning-effort medium --stop Two --json-schema {\"type\":\"object\"}").await, both("hm", "One. "));
    assert!(started().contains(&format!("{INT4} --head file/i8 --ctx ")) && started().ends_with(" --dense i8 --lossy rounding --spec off serve") , "{}", started());
    let (p, g) = told(&d, SPECIAL);
    assert!(p.contains("Reasoning strength: 32.") && p.contains("adhere to the following json schema: {\"type\": \"object\"}") && g["grammar"]["text"].as_str().unwrap().contains(" to=user"), "{p}");
    run("--spec dflash:15 --dense file/bf16", "").await.unwrap();
    assert!(started().contains(&format!("{INT4} --head file/i8 --ctx ")) && started().ends_with(" --dense file/bf16 --spec dflash:15 serve"), "{}", started());
    for kv in ["--kv int4", "--kv nvfp4"] {
        run(kv, "").await.unwrap();
        assert!(started().contains(&format!(" {kv}")), "{}", started());
    }
    for (line, why) in [("--spec dflash:16", "dflash:15"), ("--spec mtp:2", "没有 MTP 层"), ("--kv fp8", "KV 缓存只能是 bf16、int4 或 nvfp4"), ("--experts int4", "没有专家层"), ("--lossy gdn-fp16", "没有这一项")] {
        let e = run(line, "").await.unwrap_err();
        assert!(e.contains(why), "{line}: {e}");
    }
    let set = json!({"services": [{"name": "agent", "model": INT4, "args": "--reasoning-effort high --ctx 9000"}]});
    let r = crate::services::set(axum::extract::State(app.clone()), axum::Json(set)).await.unwrap_or_else(|_| panic!("set")).0;
    assert_eq!((&r["services"][0]["error"], &r["services"][0]["input_modalities"]), (&Value::Null, &json!(["text", "image", "video"])), "{r}");
    let (status, a) = post(&app, "/v1/chat/completions", json!({"model": "agent", "messages": [{"role": "user", "content": "Count."}]})).await;
    let v: Value = serde_json::from_str(&a).unwrap();
    assert_eq!((status, v["choices"][0]["message"]["reasoning_content"].as_str(), v["choices"][0]["message"]["content"].as_str()), (200, Some("hm"), Some("One. Two. Three.")));
    assert!(told(&d, SPECIAL).0.contains("Reasoning strength: 256."));
    app.engine.stop_llm().await;
    let _ = std::fs::remove_dir_all(&d);
}
