//! NemoChonk's folder as published (params.json, tekken.json, consolidated.safetensors): what is said of it, its prompts against Mistral's own mistral-common
//! (testdata/nemochonk.py), how its replies are read.

use crate::llm::{self, Effort, Words};
use crate::openai::{ChatMsg, ChatOpts};
use crate::sight::{Bit, Wish};
use crate::tools::{Call, Json, Tool};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::Arc;

fn folder(name: &str, sees: bool) -> PathBuf {
    let d = std::env::temp_dir().join(format!("korat-chonk-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    std::fs::write(d.join("params.json"), include_str!("../testdata/nemochonk_params.json")).unwrap();
    std::fs::write(d.join("tekken.json"), include_str!("../testdata/nemochonk_tekken.json")).unwrap();
    let mut map = json!({"layers.0.attention.wq.weight": "consolidated-1.safetensors"});
    if sees {
        map["vision_encoder.patch_conv.weight"] = json!("consolidated-1.safetensors");
    }
    std::fs::write(d.join("consolidated.safetensors.index.json"), json!({"weight_map": map}).to_string()).unwrap();
    std::fs::write(d.join("consolidated-1.safetensors"), [0u8; 16]).unwrap();
    d
}

fn say(role: &str, text: &str) -> ChatMsg {
    ChatMsg { role: role.into(), text: text.into(), ..Default::default() }
}

fn call(id: &str, name: &str, args: Value) -> Call {
    Call::new(id, name, &Json::from(&args))
}

/// The conversations of testdata/nemochonk.py.
fn talk(name: &str) -> (Vec<ChatMsg>, Vec<Json>) {
    let (user, system) = (|t: &str| say("user", t), || say("system", "You are a helpful assistant."));
    let thought = |r: &str, t: &str| ChatMsg { reasoning: Some(r.into()), ..say("assistant", t) };
    let result = |id: &str, t: &str| ChatMsg { call_id: Some(id.into()), ..say("tool", t) };
    // (as text: a request's functions keep the order of their keys)
    let tool = |t: &str| serde_json::from_str::<Json>(t).unwrap();
    let weather = tool(r#"{"type": "function", "function": {"name": "get_weather", "description": "the weather in a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "a city"}, "days": {"type": "integer"}}, "required": ["city"]}}}"#);
    let now = tool(r#"{"type": "function", "function": {"name": "now", "parameters": {}}}"#);
    let pic = |w: u32, h: u32| Bit::Picture(Arc::new(image::RgbaImage::new(w, h)));
    let bits = |parts: Vec<Bit>| ChatMsg { text: parts.iter().filter_map(|b| if let Bit::Text(t) = b { Some(t.as_str()) } else { None }).collect(), parts, ..say("user", "") };
    let t = |s: &str| Bit::Text(s.into());
    match name {
        "one question" => (vec![user("What is the weather?")], vec![]),
        "system, turns" => (vec![system(), user("What is the weather in Paris?"), say("assistant", "sunny"), user("Grüße, 你好，世界 12345 6789")], vec![]),
        "thought" => (vec![user("What?"), thought("thinking about it first", "the weather"), user("today?")], vec![]),
        "tools" => (vec![system(), user("weather in Paris?")], vec![weather, now]),
        "calls" => {
            let calls = vec![call("abcdefgh1", "get_weather", json!({"city": "Paris", "days": 2})), call("abcdefgh2", "now", json!({}))];
            let m = ChatMsg { calls, ..say("assistant", "first") };
            (vec![user("weather in Paris?"), m, result("abcdefgh1", "sunny"), result("abcdefgh2", "12 345"), say("assistant", "It is sunny."), user("and today?")], vec![weather, now])
        }
        "thought and called" => (vec![user("weather?"), ChatMsg { calls: vec![call("abcdefgh1", "get_weather", json!({"city": "Paris"}))], ..thought("about it", "") }, result("abcdefgh1", "warm")], vec![weather]),
        "pictures" => (vec![bits(vec![t("What is in it?"), pic(60, 40), t("and in"), pic(28, 28)])], vec![]),
        "a large picture" => (vec![bits(vec![pic(3000, 1111), t("What?")])], vec![]),
        "a line" => (vec![bits(vec![pic(4000, 3), t("What?")])], vec![]),
        n => panic!("{n}"),
    }
}

#[test]
fn a_published_folder() {
    let d = folder("said", true);
    assert_eq!((llm::model_type(&d).as_deref(), llm::can(&d).experts, llm::refused(&d), llm::longest(&d)), (Some("nemochonk"), true, None, Some(1 << 20)));
    let v = llm::describe(&d);
    assert_eq!((&v["thinks"], &v["efforts"], &v["tools"], &v["experts"], &v["modalities"], &v["tower"]), (&json!(true), &json!(["low", "high", "xhigh"]), &json!(true), &json!(true), &json!(["image"]), &json!(true)), "{v}");
    assert_eq!((&v["kv_formats"], &v["guesses"], &v["lossy"]), (&json!(["fp8", "bf16"]), &json!(3), &json!(["rounding"])));
    let args = |p: Value, o: Value| llm::options(&d, Some(&p), Some(&o)).map_err(|e| e.to_string());
    assert_eq!(args(json!({}), json!({})).unwrap(), Vec::<String>::new());
    assert_eq!(args(json!({"kv.w": "bf16", "dense.w": "int8", "vision.w": "int8"}), json!({"spec": "mtp:2"})).unwrap(), ["--dense", "i8", "--kv", "bf16", "--spec", "mtp:2", "--vision", "i8"]);
    assert_eq!(args(json!({}), json!({"spec": "off"})).unwrap(), ["--spec", "off"]);
    assert!(args(json!({"kv.w": "int4"}), json!({})).unwrap_err().contains("fp8, bf16"));
    let w = Words::cached(&d).unwrap();
    assert_eq!((w.ends.as_slice(), w.defaults(true).min_p, w.defaults(true).temperature, w.defaults(true).top_p, w.defaults(true).top_k), ([2u32].as_slice(), 0.005, 1.0, 1.0, 0));
    // the language model alone; files that are not there; another model's params.json
    let e = folder("deaf", false);
    assert_eq!(llm::describe(&e)["modalities"], json!([]));
    std::fs::remove_file(e.join("consolidated-1.safetensors")).unwrap();
    assert!(llm::refused(&e).unwrap().contains("consolidated-1.safetensors is missing"));
    std::fs::write(e.join("consolidated-1.safetensors"), [0u8; 16]).unwrap();
    std::fs::remove_file(e.join("tekken.json")).unwrap();
    assert!(llm::refused(&e).unwrap().contains("tekken.json"));
    std::fs::write(e.join("params.json"), json!({"dim": 4096, "n_layers": 40}).to_string()).unwrap();
    assert_eq!(llm::model_type(&e), None);
    for p in [d, e] {
        let _ = std::fs::remove_dir_all(p);
    }
}

#[test]
fn prompts_as_mistral_common_writes_them() {
    let d = folder("prompts", true);
    let w = Words::cached(&d).unwrap();
    let all: Value = serde_json::from_str(include_str!("../testdata/nemochonk_prompts.json")).unwrap();
    assert_eq!(all.as_array().unwrap().len(), 9);
    let rt = tokio::runtime::Runtime::new().unwrap();
    for c in all.as_array().unwrap() {
        let name = c["name"].as_str().unwrap();
        let (msgs, tools) = talk(name);
        let effort = match c["effort"].as_str() {
            Some("low") => Some(Effort::Low),
            Some("high") => Some(Effort::High),
            Some("max") => Some(Effort::Xhigh),
            _ => None,
        };
        let tools = tools.into_iter().map(|t| Tool::openai(t).unwrap()).collect::<Vec<_>>();
        let o = ChatOpts { effort, tools: Arc::new(tools), ..Default::default() };
        let media: Vec<Bit> = msgs.iter().flat_map(|m| &m.parts).filter(|b| b.what().is_some()).cloned().collect();
        let tmp = d.join("media");
        std::fs::create_dir_all(&tmp).unwrap();
        let laid = if media.is_empty() { vec![] } else { rt.block_on(w.sight.as_ref().unwrap().lay(&tmp, media, &Wish::default())).unwrap() };
        let (ids, marks, inside) = w.prompt(&msgs, &o, &laid).unwrap();
        // one [IMG] stands for a picture here; there all its rows, a break behind each line, an end behind the last
        let want: Vec<u32> = c["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
        let (mut short, mut left) = (Vec::new(), 0);
        for t in &want {
            match t {
                10 | 12 => left += 1,
                13 => (short.push(10), left = 0).0,
                t => short.push(*t),
            }
        }
        assert_eq!(left, 0);
        assert_eq!(ids, short, "{name}: {}", w.decode(&ids));
        assert_eq!(ids.len() + crate::sight::more(&laid), want.len(), "{name}: the rows of its pictures");
        assert!(!inside && marks.iter().all(|m| *m < ids.len()), "{name}");
    }
    let _ = std::fs::remove_dir_all(&d);
}

/// What the model writes: its thinking between tokens of its own, calls behind the text.
#[test]
fn replies() {
    let d = folder("replies", false);
    let w = Words::cached(&d).unwrap();
    let mut s = w.split(false);
    let mut out = [String::new(), String::new()];
    let mut all: Vec<(usize, String)> = ["[THINK]it is [warm]", "[/THI", "NK]It is warm. ["].iter().flat_map(|p| s.push(p)).collect();
    all.extend(s.rest());
    all.into_iter().for_each(|(k, t)| out[k] += &t);
    let [thought, text] = out;
    assert_eq!((thought.as_str(), text.as_str()), ("it is [warm]", "It is warm. ["));
    // a form asked for stands in the settings, as the makers' has it
    let o = ChatOpts { kwargs: vec![("json_schema".into(), Json::from(&json!({"type": "object"})))], effort: Some(Effort::Low), ..Default::default() };
    assert!(w.render(&[say("user", "What?")], &o).unwrap().0.contains("[MODEL_SETTINGS]{\"json_schema\": {\"type\": \"object\"}, \"reasoning_effort\": \"low\"}[/MODEL_SETTINGS]"));
    let _ = std::fs::remove_dir_all(&d);
}

/// A GGUF file's metadata as the makers publish them.
fn metadata() -> Vec<(String, Value)> {
    // the vocabulary as the converter writes it
    let tok: Value = serde_json::from_str(&crate::tekken::read(include_bytes!("../testdata/nemochonk_tekken.json")).unwrap().to_string(false).unwrap()).unwrap();
    let mut words: Vec<(u64, &String)> = tok["model"]["vocab"].as_object().unwrap().iter().map(|(k, v)| (v.as_u64().unwrap(), k)).collect();
    words.sort();
    let merges: Vec<String> = tok["model"]["merges"].as_array().unwrap().iter().map(|m| m.as_str().map(str::to_owned).unwrap_or_else(|| format!("{} {}", m[0].as_str().unwrap(), m[1].as_str().unwrap()))).collect();
    let template = include_str!("nemochonk.jinja");
    let a = |k: &str| format!("nemochonk.{k}");
    vec![("general.architecture".into(), json!("nemochonk")), (a("block_count"), json!(40)), (a("context_length"), json!(1 << 20)), (a("embedding_length"), json!(3072)), (a("attention.head_count"), json!(16)),
        (a("attention.head_count_kv"), json!((0..40).map(|l| i32::from(l % 3 == 2)).collect::<Vec<_>>())), (a("feed_forward_length"), json!((0..40).map(|l| if l < 3 { 12288 } else { 0 }).collect::<Vec<_>>())),
        (a("expert_feed_forward_length"), json!((0..40).map(|l| if l < 3 { 0 } else { 4096 }).collect::<Vec<_>>())), (a("moe_latent_size"), json!(768)), (a("expert_shared_count"), json!(1)), (a("expert_weights_scale"), json!(3.16)), (a("hyper_connection.count"), json!(3)),
        (a("ssm.group_count"), json!(24)), (a("ssm.time_step_rank"), json!(24)), (a("ssm.state_size"), json!(128)), (a("ssm.inner_size"), json!(1536)), (a("ssm.conv_kernel"), json!(4)), (a("attention.indexer.top_k"), json!(2048)), (a("attention.indexer.head_count"), json!(4)),
        (a("attention.indexer.key_length"), json!(128)), (a("attention.layer_norm_epsilon"), json!(1e-6)), (a("attention.layer_norm_rms_epsilon"), json!(1e-5)), (a("attention.key_length"), json!(256)), (a("expert_count"), json!(512)), (a("expert_used_count"), json!(10)), ("tokenizer.ggml.model".into(), json!("gpt2")), ("tokenizer.ggml.pre".into(), json!("tekken-num3")),
        ("tokenizer.ggml.tokens".into(), json!(words.iter().map(|w| w.1).collect::<Vec<_>>())), ("tokenizer.ggml.token_type".into(), json!(words.iter().map(|w| if w.0 < 1000 { 3 } else { 1 }).collect::<Vec<_>>())), ("tokenizer.ggml.merges".into(), json!(merges)),
        ("tokenizer.ggml.bos_token_id".into(), json!(1)), ("tokenizer.ggml.eos_token_id".into(), json!(2)), ("tokenizer.ggml.add_bos_token".into(), json!(true)), ("tokenizer.chat_template".into(), json!(template))]
}

/// Models of this family for the comparison with the plugin (language/tests.rs).
pub fn made(root: &Path) -> Vec<PathBuf> {
    let mut all = Vec::new();
    for (name, sees) in [("sees", true), ("alone", false)] {
        let d = folder(&format!("made-{name}"), sees);
        std::fs::create_dir_all(root).unwrap();
        std::fs::rename(d, root.join(name)).unwrap();
        all.push(root.join(name));
    }
    let file = |n: &str, kv: &[(String, Value)], t: &[(&str, &[u64], u32)]| crate::gguf_lm::tests::write(&root.join("gguf").join(n), &kv.iter().map(|(k, v)| (k.as_str(), v.clone())).collect::<Vec<_>>(), t);
    file("N.gguf", &metadata(), &[("token_embd.weight", &[3072, 1460], 12), ("blk.0.attn_norm.weight", &[3072], 0), ("blk.40.nextn.eh_proj.weight", &[6144, 3072], 8)]);
    let n = |k: &str, v: u32| (format!("clip.vision.{k}"), json!(v));
    let see = [("general.architecture".to_owned(), json!("clip")), ("general.type".to_owned(), json!("mmproj")), ("clip.projector_type".to_owned(), json!("pixtral")), n("patch_size", 14), n("spatial_merge_size", 2), n("preproc_image_size", 1540), n("block_count", 30), n("embedding_length", 2048), n("feed_forward_length", 6144), n("attention.head_count", 16)];
    file("mmproj-F16.gguf", &see, &[("v.patch_embd.weight", &[14, 14, 3, 2048], 1)]);
    all.push(root.join("gguf/N.gguf"));
    all
}

/// The same model as a GGUF file, its pictures' encoder and its next-token layer beside it: the same prompts.
#[test]
fn a_gguf_file() {
    let d = folder("gguf", false);
    ["params.json", "tekken.json", "consolidated.safetensors.index.json"].iter().for_each(|f| std::fs::remove_file(d.join(f)).unwrap());
    let mut kv = metadata();
    let file = |n: &str, kv: &[(String, Value)], t: &[(&str, &[u64], u32)]| crate::gguf_lm::tests::write(&d.join(n), &kv.iter().map(|(k, v)| (k.as_str(), v.clone())).collect::<Vec<_>>(), t);
    file("NemoChonk-UD-IQ2_XXS.gguf", &kv, &[("token_embd.weight", &[3072, 1460], 12), ("blk.0.attn_norm.weight", &[3072], 0), ("blk.3.ffn_up_exps.weight", &[768, 4096, 512], 16)]);
    let f = d.join("NemoChonk-UD-IQ2_XXS.gguf");
    let v = llm::describe(&f);
    assert_eq!((llm::refused(&f), llm::can(&f).experts, &v["modalities"], &v["guesses"], &v["efforts"]), (None, true, &json!([]), &json!(null), &json!(["low", "high", "xhigh"])), "{v}");
    // the makers' other two files beside it: found, and not taken for the model
    kv.push(("nemochonk.nextn_predict_layers".into(), json!(1)));
    file("mtp-NemoChonk-Q8_0.gguf", &kv, &[("token_embd.weight", &[3072, 1460], 8), ("blk.40.nextn.eh_proj.weight", &[6144, 3072], 8)]);
    let see = [("general.architecture", json!("clip")), ("general.type", json!("mmproj")), ("clip.projector_type", json!("pixtral")), ("clip.vision.patch_size", json!(14)), ("clip.vision.spatial_merge_size", json!(2)), ("clip.vision.preproc_image_size", json!(1540)), ("clip.vision.block_count", json!(30)), ("clip.vision.embedding_length", json!(2048)), ("clip.vision.feed_forward_length", json!(6144)), ("clip.vision.attention.head_count", json!(16))];
    file("mmproj-F16.gguf", &see.map(|(k, v)| (k.to_owned(), v)), &[("v.patch_embd.weight", &[14, 14, 3, 2048], 1)]);
    assert_eq!(crate::gguf_lm::file(&d), Some(f.clone()));
    let v = crate::llm_config::Config::read(&f).unwrap();
    assert_eq!((&v.top()["num_nextn_predict_layers"], &v.top()["vision_config"]["max_image_size"]), (&json!(1), &json!(1540)));
    assert!(crate::models::gguf(&d.join("mtp-NemoChonk-Q8_0.gguf")).unwrap().is_layer());
    let w = Words::cached(&f).unwrap();
    assert_eq!((w.ends.contains(&2), w.sight.is_some()), (true, true));
    let all: Value = serde_json::from_str(include_str!("../testdata/nemochonk_prompts.json")).unwrap();
    for c in all.as_array().unwrap().iter().filter(|c| c["pictures"] == json!([]) && c["effort"] != "low") {
        let (msgs, tools) = talk(c["name"].as_str().unwrap());
        let o = ChatOpts { effort: c["effort"].as_str().map(|e| if e == "max" { Effort::Xhigh } else { Effort::High }), tools: Arc::new(tools.into_iter().map(|t| Tool::openai(t).unwrap()).collect()), ..Default::default() };
        assert_eq!(json!(w.prompt(&msgs, &o, &[]).unwrap().0), c["ids"], "{}", c["name"]);
    }
    let _ = std::fs::remove_dir_all(&d);
}

/// A shape for the answer: this model opens its thinking itself, so the grammar lets it, and holds what follows.
#[test]
fn a_shape_behind_its_thinking() {
    let d = folder("shape", false);
    let w = Words::cached(&d).unwrap();
    let (open, close, _) = w.thinking_tokens().unwrap();
    let b = json!({"response_format": {"type": "json_schema", "json_schema": {"name": "a", "schema": {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}}}});
    let asked = crate::asked::Asked::read(&b, b.to_string().as_bytes()).unwrap();
    let m = asked.fields(&w, &[], false, &[]).unwrap();
    let text = m["grammar"]["text"].as_str().unwrap();
    assert!(text.starts_with(&format!("root ::= (<[{open}]> [^\\x00]* <[{close}]>)? shaped-answer\nshaped-answer ::= ")) && !text.contains("\nroot ::=") && m["grammar"].get("after").is_none(), "{text}");
    // names in texts and classes stay; inside its thinking (a continued answer) it stands behind the token as for other models
    assert_eq!(crate::shape::behind_thinking("root ::= \"root\" [root] x-root root? # root\n", 1, 2), "root ::= (<[1]> [^\\x00]* <[2]>)? shaped-answer\nshaped-answer ::= \"root\" [root] x-root shaped-answer? # root\n");
    assert_eq!(asked.fields(&w, &[], true, &[]).unwrap()["grammar"]["after"], json!(close));
    let _ = std::fs::remove_dir_all(&d);
}

/// Calls that have to be made, or to fit: by its tokens' numbers, the thinking it opens itself in front.
#[test]
fn calls_it_has_to_make() {
    let d = folder("calls", false);
    let w = Words::cached(&d).unwrap();
    let tools = |strict: bool| talk("tools").1.into_iter().map(|t| Tool { strict, ..Tool::openai(t).unwrap() }).collect::<Vec<_>>();
    let (calls, args) = (w.token_of("[TOOL_CALLS]").unwrap(), w.token_of("[ARGS]").unwrap());
    let ask = |b: Value, strict: bool| {
        let (mut a, mut t) = (crate::asked::Asked::read(&b, b.to_string().as_bytes()).unwrap(), tools(strict));
        a.choose(&b["tool_choice"], &mut t).unwrap();
        a.fields(&w, &t, false, &[]).unwrap()
    };
    let text = |m: &serde_json::Map<String, Value>| m["grammar"]["text"].as_str().unwrap().to_owned();
    let any = text(&ask(json!({"tool_choice": "required"}), false));
    assert!(any.contains(&format!("<[{calls}]> (r-")) && any.contains(&format!("\"get_weather\" <[{args}]> ")) && any.contains(&format!("\"now\" <[{args}]> ")), "{any}");
    let one = text(&ask(json!({"tool_choice": {"type": "function", "function": {"name": "now"}}, "parallel_tool_calls": false}), false));
    assert!(one.contains(&format!("\"now\" <[{args}]> ")) && !one.contains("weather") && !one.contains(")*\n"), "{one}");
    // strict functions, nothing forced: held from the token on that begins a call
    let m = ask(json!({}), true);
    assert_eq!(m["grammar"]["after"], json!(calls), "{m:?}");
    assert!(ask(json!({}), false).get("grammar").is_none());
    let _ = std::fs::remove_dir_all(&d);
}
