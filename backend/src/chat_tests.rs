//! Chats from the request to the lines korat-llm gets and back, on model folders made here: a config.json, a tokenizer
//! whose tokens are bytes (and the special ones), a published chat template, no weights. korat-llm is a script that
//! writes down what it is told and answers with the tokens it was given.

use crate::models::ModelDirs;
use crate::openai::{Served, Serving};
use crate::state::App;
use crate::tools::Json as Ordered;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

/// GPT-2's letters for the bytes.
pub(crate) fn letters() -> Vec<char> {
    let own = |b: u32| (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
    let mut next = 256;
    (0..256u32)
        .map(|b| {
            let c = if own(b) { b } else { next };
            next += u32::from(!own(b));
            char::from_u32(c).unwrap()
        })
        .collect()
}

/// A model folder whose tokens are bytes, with these special tokens after them (the first two: bos and eos).
pub(crate) fn folder(dir: &Path, model_type: &str, special: &[&str], template: Option<&str>) -> PathBuf {
    std::fs::create_dir_all(dir).unwrap();
    let vocab: serde_json::Map<String, Value> = letters().iter().enumerate().map(|(i, c)| (c.to_string(), json!(i))).collect();
    let added: Vec<Value> = special.iter().enumerate().map(|(i, s)| json!({"id": 256 + i, "content": s, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true})).collect();
    let bytes = json!({"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false});
    let tokenizer = json!({"version": "1.0", "truncation": null, "padding": null, "added_tokens": added, "normalizer": null, "pre_tokenizer": bytes, "post_processor": null, "decoder": bytes,
        "model": {"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null, "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false, "ignore_merges": false, "vocab": vocab, "merges": []}});
    let write = |f: &str, v: Value| std::fs::write(dir.join(f), v.to_string()).unwrap();
    write("tokenizer.json", tokenizer);
    write("tokenizer_config.json", json!({"bos_token": special[0], "eos_token": special[1], "add_bos_token": special[0] != "<|endoftext|>"}));
    write("config.json", json!({"model_type": model_type, "hidden_size": 1024, "num_attention_heads": 8, "num_key_value_heads": 4, "head_dim": 128, "intermediate_size": 4096, "num_hidden_layers": 2, "vocab_size": 512, "max_position_embeddings": 6000, "sliding_window": null, "eos_token_id": 257}));
    write("generation_config.json", json!({"eos_token_id": [257, 256], "temperature": 0.6, "top_p": 0.95, "top_k": 20, "repetition_penalty": 1.05}));
    if let Some(t) = template {
        std::fs::write(dir.join("chat_template.jinja"), t).unwrap();
    }
    let h = json!({"model.layers.0.self_attn.q_proj.weight": {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]}}).to_string();
    let mut b = (h.len() as u64).to_le_bytes().to_vec();
    b.extend_from_slice(h.as_bytes());
    std::fs::write(dir.join("model.safetensors"), b).unwrap();
    dir.to_owned()
}

pub(crate) fn fixture(name: &str) -> String {
    let all: Ordered = serde_json::from_str(include_str!("../testdata/chat_templates.json")).unwrap();
    let Some(Ordered::List(l)) = all.get("templates") else { panic!() };
    let t = l.iter().find(|t| t.get("name").and_then(Ordered::str) == Some(name)).unwrap();
    t.get("templates").unwrap().get("default").unwrap().str().unwrap().to_owned()
}

/// The stand-in for korat-llm in `dir`: its options go to `args`, each line it gets to `log`, the sizes of the files a
/// line names to `files`, and every generation is answered with the lines of `reply`.
pub(crate) fn engine(dir: &Path) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let p = dir.join("korat-llm");
    let d = dir.display();
    let script = format!("#!/bin/sh\necho \"$@\" >> '{d}/args'\necho '{{\"ready\":true}}'\nwhile IFS= read -r l; do\n  printf '%s\\n' \"$l\" >> '{d}/log'\n  printf '%s\\n' \"$l\" | grep -o '\"\\(image\\|video\\)\":\"[^\"]*\"' | cut -d'\"' -f4 | while IFS= read -r f; do wc -c < \"$f\" >> '{d}/files'; done\n  case \"$l\" in\n  *'\"op\":\"generate\"'*) id=$(printf %s \"$l\" | sed 's/.*\"id\":\"\\([^\"]*\\)\".*/\\1/')\n    while IFS= read -r r; do printf '{{\"id\":\"%s\",%s}}\\n' \"$id\" \"$r\"; done < '{d}/reply';;\n  *'\"quit\"'*) exit 0;;\n  esac\ndone\n");
    std::fs::write(&p, script).unwrap();
    std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755)).unwrap();
    std::fs::write(dir.join("korat-engine"), "").unwrap();
    p
}

/// What it was started with last, but for what the model is (`--config`: said of every model that a plugin describes).
pub(crate) fn started(dir: &Path) -> String {
    let all = std::fs::read_to_string(dir.join("args")).unwrap();
    let last = all.lines().last().unwrap();
    last.split_once(" --config {").map_or(last.to_owned(), |(a, _)| format!("{a} serve"))
}

/// What the engine will answer: `text` in tokens of a few bytes a line (special tokens as they are), then the end.
pub(crate) fn answers(dir: &Path, text: &str, special: &[&str], end: &str) {
    let mut ids: Vec<u32> = Vec::new();
    let mut rest = text;
    while !rest.is_empty() {
        if let Some((i, s)) = special.iter().enumerate().find(|(_, s)| rest.starts_with(**s)) {
            ids.push(256 + i as u32);
            rest = &rest[s.len()..];
        } else {
            ids.push(rest.as_bytes()[0] as u32);
            // (a character of several bytes: byte after byte)
            let c = rest.chars().next().unwrap();
            ids.extend(rest.as_bytes()[1..c.len_utf8()].iter().map(|b| *b as u32));
            rest = &rest[c.len_utf8()..];
        }
    }
    let mut out: String = ids.chunks(3).map(|c| format!("\"tokens\":{}\n", json!(c))).collect();
    out += &format!("\"done\":\"{end}\",\"prompt_tokens\":1,\"cached_tokens\":7,\"completion_tokens\":{}\n", ids.len());
    std::fs::write(dir.join("reply"), out).unwrap();
}

/// The text of the tokens of the last generation the engine was asked for, and the whole request.
pub(crate) fn told(dir: &Path, special: &[&str]) -> (String, Value) {
    let log = std::fs::read_to_string(dir.join("log")).unwrap();
    let v: Value = serde_json::from_str(log.lines().rfind(|l| l.contains("generate")).unwrap()).unwrap();
    let mut b: Vec<u8> = Vec::new();
    for t in v["tokens"].as_array().unwrap() {
        match t.as_u64().unwrap() as usize {
            t if t < 256 => b.push(t as u8),
            t => b.extend_from_slice(special[t - 256].as_bytes()),
        }
    }
    (String::from_utf8(b).unwrap(), v)
}

/// POST `body` to the app's endpoints: the status and the answer's body.
pub(crate) async fn post(app: &Arc<App>, path: &str, body: Value) -> (u16, String) {
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let at = l.local_addr().unwrap();
    let router = crate::openai::routes().with_state(app.clone());
    let server = tokio::spawn(async move { axum::serve(l, router).await });
    let body = body.to_string();
    let mut s = tokio::net::TcpStream::connect(at).await.unwrap();
    // (HTTP/1.0: the answer ends with the connection)
    s.write_all(format!("POST {path} HTTP/1.0\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\r\n{body}", body.len()).as_bytes()).await.unwrap();
    let mut out = String::new();
    tokio::time::timeout(std::time::Duration::from_secs(20), s.read_to_string(&mut out)).await.unwrap().unwrap();
    server.abort();
    let (head, body) = out.split_once("\r\n\r\n").unwrap();
    (head.split(' ').nth(1).unwrap().parse().unwrap(), body.to_owned())
}

/// A streamed answer put together: (thinking, reply, [(id, function, arguments)], finish_reason).
pub(crate) fn joined(sse: &str) -> (String, String, Vec<(String, String, String)>, String) {
    let (mut think, mut text, mut calls, mut finish) = (String::new(), String::new(), Vec::new(), String::new());
    for l in sse.lines().filter_map(|l| l.strip_prefix("data: ")).filter(|l| *l != "[DONE]") {
        let v: Value = serde_json::from_str(l).unwrap();
        let c = &v["choices"][0];
        think += c["delta"]["reasoning_content"].as_str().unwrap_or("");
        text += c["delta"]["content"].as_str().unwrap_or("");
        finish += c["finish_reason"].as_str().unwrap_or("");
        for t in c["delta"]["tool_calls"].as_array().into_iter().flatten() {
            if let Some(n) = t["function"]["name"].as_str() {
                assert_eq!(t["index"].as_u64().unwrap() as usize, calls.len());
                calls.push((t["id"].as_str().unwrap().to_owned(), n.to_owned(), String::new()));
            }
            calls.last_mut().unwrap().2 += t["function"]["arguments"].as_str().unwrap_or("");
        }
    }
    (think, text, calls, finish)
}

pub(crate) fn dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("korat-chat-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

const QWEN: &[&str] = &["<|endoftext|>", "<|im_end|>", "<|im_start|>", "<think>", "</think>", "<tool_call>", "</tool_call>"];
const MISTRAL: &[&str] = &["<s>", "</s>", "[INST]", "[/INST]", "[TOOL_CALLS]", "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]", "[TOOL_RESULTS]", "[/TOOL_RESULTS]"];

fn weather() -> Value {
    json!([{"type": "function", "function": {"name": "weather", "description": "d", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}])
}

/// `korat-serve serve <folder>` of a Qwen3: the prompt, the engine's request, the thinking and the calls of its answer.
#[tokio::test]
async fn a_folder_with_its_own_template_is_served() {
    let d = dir("serve");
    let model = folder(&d.join("Qwen3-8B"), "qwen3_next", QWEN, Some(&fixture("Qwen/Qwen3-8B")));
    let program = engine(&d);
    answers(&d, "<think>\nI look — 看.\n</think>\n\nOne moment.\n<tool_call>\n{\"name\": \"weather\", \"arguments\": {\"city\": \"São\"}}\n</tool_call><|im_end|>", QWEN, "stop");
    let spec = crate::instance::Instance::default().engine_spec();
    let e = crate::llm::LlmEngine::start(&spec, &program, &model, None, &["--ctx".to_owned(), "4096".into()], false).await.unwrap();
    let serving = Serving { name: "q".into(), root: "Qwen3-8B".into(), what: Served::Llm(e.clone()), origins: vec![], last_task: Default::default() };
    assert_eq!(crate::openai::served_models(&serving)["data"][0]["max_model_len"], 4096);
    let app = crate::queue::tests::app_serving(Some(Arc::new(serving)));
    let body = json!({"messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Weather?"}], "tools": weather(), "max_tokens": 50, "seed": 3});
    let (status, all) = post(&app, "/v1/chat/completions", body.clone()).await;
    assert_eq!(status, 200, "{all}");
    let v: Value = serde_json::from_str(&all).unwrap();
    let m = &v["choices"][0];
    assert_eq!((m["message"]["content"].as_str(), m["message"]["reasoning_content"].as_str(), m["finish_reason"].as_str()), (Some("One moment."), Some("I look — 看."), Some("tool_calls")));
    let f = &m["message"]["tool_calls"][0];
    assert_eq!((f["function"]["name"].as_str(), f["function"]["arguments"].as_str()), (Some("weather"), Some("{\"city\": \"São\"}")));
    assert!(f["id"].as_str().unwrap().starts_with("call_"));
    assert_eq!(v["usage"]["prompt_tokens_details"]["cached_tokens"], 7);
    // what the engine was told: serve.cpp's fields; the sampling of generation_config.json where the request is silent
    let (prompt, g) = told(&d, QWEN);
    assert!(prompt.starts_with("<|im_start|>system\nBe brief.\n\n# Tools\n") && prompt.ends_with("<|im_end|>\n<|im_start|>user\nWeather?<|im_end|>\n<|im_start|>assistant\n"), "{prompt}");
    let near = |k: &str, x: f64| assert!((g[k].as_f64().unwrap() - x).abs() < 1e-6, "{k}: {}", g[k]);
    near("temperature", 0.6);
    near("top_p", 0.95);
    near("repetition_penalty", 1.05);
    assert_eq!((g["top_k"].as_i64(), g["max_tokens"].as_u64(), g["seed"].as_u64()), (Some(20), Some(50), Some(3)));
    assert_eq!(g["stop"], json!([257, 256]));
    // the marks: token counts before a special token, the end of the system message and of the question
    let at: Vec<usize> = g["cache_at"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
    assert_eq!(at.len(), 2);
    let ids = g["tokens"].as_array().unwrap();
    assert!(at.iter().all(|i| ids[*i] == 258) && ids[at[1]..].len() == "\0assistant\n".len(), "{at:?}");
    // streamed: the same, put together
    let mut s = body.clone();
    s["stream"] = json!(true);
    let (_, sse) = post(&app, "/v1/chat/completions", s).await;
    let (think, text, calls, finish) = joined(&sse);
    assert_eq!((think.trim(), text.as_str(), finish.as_str()), ("I look — 看.", "One moment.", "tool_calls"));
    assert_eq!((calls.len(), calls[0].1.as_str(), calls[0].2.as_str()), (1, "weather", "{\"city\": \"São\"}"));
    // no thinking: the prompt closes it; a completion goes as it is
    let (_, _) = post(&app, "/v1/chat/completions", json!({"messages": [{"role": "user", "content": "Hi"}], "chat_template_kwargs": {"enable_thinking": false}})).await;
    let (prompt, g) = told(&d, QWEN);
    assert_eq!(prompt, "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
    assert_eq!(g["cache_at"], json!([]));
    answers(&d, " upon <think>a</think> time", QWEN, "length");
    let (_, a) = post(&app, "/v1/completions", json!({"prompt": "Once"})).await;
    assert_eq!(told(&d, QWEN).0, "Once");
    let v: Value = serde_json::from_str(&a).unwrap();
    assert_eq!((v["choices"][0]["text"].as_str(), v["choices"][0]["finish_reason"].as_str()), (Some(" upon <think>a</think> time"), Some("length")));
    // more than the context: refused here, the engine is not asked
    let asked = std::fs::read_to_string(d.join("log")).unwrap().lines().count();
    let (status, e2) = post(&app, "/v1/chat/completions", json!({"messages": [{"role": "user", "content": "x".repeat(5000)}]})).await;
    assert!(status == 400 && e2.contains("maximum context length is 4096 tokens"), "{status} {e2}");
    assert_eq!(std::fs::read_to_string(d.join("log")).unwrap().lines().count(), asked);
    // pictures: refused
    let (status, e2) = post(&app, "/v1/chat/completions", json!({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="}}]}]})).await;
    assert!(status == 400 && e2.contains("does not take pictures"), "{status} {e2}");
    // a pass that failed in the engine is no empty answer
    answers(&d, "", QWEN, "error");
    let (status, a) = post(&app, "/v1/chat/completions", json!({"messages": [{"role": "user", "content": "?"}]})).await;
    assert!(status >= 500 && a.contains("engine failed"), "{status} {a}");
    e.stop().await;
    let _ = std::fs::remove_dir_all(&d);
}

/// A model whose prompt opens the thinking: its reply starts inside it (DeepSeek-R1's distilled ones); streamed too.
#[tokio::test]
async fn a_prompt_that_opens_the_thinking() {
    const R1: &[&str] = &["<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "<｜User｜>", "<｜Assistant｜>", "<think>", "</think>"];
    let d = dir("opened");
    let model = folder(&d.join("R1"), "qwen3_next", R1, Some(&fixture("deepseek-ai/DeepSeek-R1-Distill-Qwen-7B")));
    let program = engine(&d);
    answers(&d, "Two and two.\n</think>\n\nFour.<｜end▁of▁sentence｜>", R1, "stop");
    let e = crate::llm::LlmEngine::start(&crate::instance::Instance::default().engine_spec(), &program, &model, None, &[], false).await.unwrap();
    let serving = Serving { name: "r".into(), root: "R1".into(), what: Served::Llm(e.clone()), origins: vec![], last_task: Default::default() };
    let app = crate::queue::tests::app_serving(Some(Arc::new(serving)));
    let body = |stream: bool| json!({"messages": [{"role": "user", "content": "2+2?"}, {"role": "assistant", "content": "4"}, {"role": "user", "content": "Sure?"}], "stream": stream});
    let (_, a) = post(&app, "/v1/chat/completions", body(false)).await;
    let v: Value = serde_json::from_str(&a).unwrap();
    let m = &v["choices"][0]["message"];
    assert_eq!((m["reasoning_content"].as_str(), m["content"].as_str()), (Some("Two and two."), Some("Four.")), "{a}");
    let (think, text, _, finish) = joined(&post(&app, "/v1/chat/completions", body(true)).await.1);
    assert_eq!((think.trim(), text.as_str(), finish.as_str()), ("Two and two.", "Four.", "stop"));
    // (one bos_token, the template's; the next turn parts from this one before the thinking)
    let (prompt, g) = told(&d, R1);
    assert_eq!(prompt, "<｜begin▁of▁sentence｜><｜User｜>2+2?<｜Assistant｜>4<｜end▁of▁sentence｜><｜User｜>Sure?<｜Assistant｜><think>\n");
    let ids = g["tokens"].as_array().unwrap();
    assert_eq!(g["cache_at"], json!([ids.len() - 2]));
    let (status, a) = post(&app, "/v1/chat/completions", json!({"messages": [{"role": "user", "content": "?"}], "tools": weather()})).await;
    assert!(status == 400 && a.contains("does not call functions"), "{status} {a}");
    e.stop().await;
    let _ = std::fs::remove_dir_all(&d);
}

/// What ends a reply: what each of a folder's files says, and the token its template puts behind one.
#[test]
fn what_ends_a_reply() {
    let d = dir("ends");
    let chatml = fixture("Qwen/Qwen2.5-7B-Instruct");
    let ends = |tokenizer_eos: Option<&str>, eos: Value, template: Option<&str>| {
        let m = folder(&d.join(uuid::Uuid::new_v4().to_string()), "qwen3_next", QWEN, template);
        let edit = |f: &str, k: &str, v: Value| {
            let mut c: Value = serde_json::from_slice(&std::fs::read(m.join(f)).unwrap()).unwrap();
            c[k] = v;
            std::fs::write(m.join(f), c.to_string()).unwrap();
        };
        edit("tokenizer_config.json", "eos_token", json!(tokenizer_eos));
        edit("generation_config.json", "eos_token_id", eos);
        edit("config.json", "eos_token_id", json!(256));
        crate::llm::Words::cached(&m).unwrap().ends.clone()
    };
    // (Yi-1.5-9B-Chat: only the tokenizer's file names the end of a turn)
    assert_eq!(ends(Some("<|im_end|>"), json!(256), None), [256, 257]);
    // (only the template has it)
    assert_eq!(ends(Some("<|endoftext|>"), Value::Null, Some(&chatml)), [256, 257]);
    assert_eq!(ends(None, json!([258, 256]), None), [258, 256]);
    let _ = std::fs::remove_dir_all(&d);
}

/// Folders of an instance by name, through its queue: a Mistral with calls back and forth, a base model without a
/// template, one that is not complete (said before anything starts).
#[tokio::test]
async fn an_instances_folders_answer_by_name() {
    let d = dir("folders");
    let llm = d.join("models/llm");
    folder(&llm.join("Mistral-7B"), "qwen3_next", MISTRAL, Some(&fixture("mistralai/Mistral-7B-Instruct-v0.3")));
    folder(&llm.join("Base"), "qwen3_next", QWEN, None);
    let odd = llm.join("Aodd.gguf");
    crate::gguf_lm::tests::small(&odd, &[]);
    std::fs::OpenOptions::new().write(true).open(&odd).unwrap().set_len(std::fs::metadata(&odd).unwrap().len() - 64).unwrap();
    engine(&d);
    answers(&d, "[TOOL_CALLS] [{\"name\": \"weather\", \"arguments\": {\"city\": \"Oslo\"}}]</s>", MISTRAL, "stop");
    let app = crate::queue::tests::app();
    let spec = {
        let mut i = app.inst.write().unwrap();
        i.model_dirs = Some(ModelDirs { roots: vec![d.join("models")], yaml: vec![] });
        i.engine = d.join("korat-engine");
        i.engine_spec()
    };
    app.engine.set_spec(spec).await.unwrap();
    // the lists: what each can do, or why it does not run
    let all = crate::admin::models_json(&app.inst().dirs(), &["llm".to_owned()], None);
    let of = |n: &str| all["llm"].as_array().unwrap().iter().find(|m| m["name"] == n).unwrap().clone();
    let m = of("Mistral-7B");
    assert_eq!((m["thinks"].as_bool(), m["efforts"].clone(), m["tools"].as_bool(), m["ctx"].as_u64(), m["lossy"].clone()), (Some(false), json!([]), Some(true), Some(6000), json!(["moe-bf16", "rounding", "gdn-fp16", "gemm-split"])));
    assert!(of("Aodd.gguf")["error"].as_str().unwrap().contains("not complete") && of("Aodd.gguf")["thinks"].is_null());
    assert!(of("Base")["tools"] == false);
    assert_eq!(crate::llm::first(&app.inst().dirs()), Some(llm.join("Base")), "the first that runs");
    // a call, with an id its template takes back
    let ask = json!({"role": "user", "content": "Weather?"});
    let (status, a) = post(&app, "/v1/chat/completions", json!({"model": "Mistral-7B", "messages": [ask], "tools": weather()})).await;
    assert_eq!(status, 200, "{a}");
    let v: Value = serde_json::from_str(&a).unwrap();
    let call = v["choices"][0]["message"].clone();
    let id = call["tool_calls"][0]["id"].as_str().unwrap().to_owned();
    assert!(id.len() == 9 && id.bytes().all(|b| b.is_ascii_alphanumeric()) && call["content"].is_null());
    let (prompt, g) = told(&d, MISTRAL);
    assert!(prompt.starts_with("<s>[AVAILABLE_TOOLS] [{\"type\"") && prompt.ends_with("[/AVAILABLE_TOOLS][INST] Weather?[/INST]"), "{prompt}");
    assert_eq!(g["stop"], json!([257, 256]));
    // (no longer than the model takes: its 6000 tokens, not the 65536 of a request by name)
    assert_eq!(started(&d), format!("{} --ctx 6000 serve", llm.join("Mistral-7B").display()));
    assert!(g["max_tokens"].as_u64().unwrap() < 6000);
    answers(&d, " Sunny.</s>", MISTRAL, "stop");
    let (status, a) = post(&app, "/v1/chat/completions", json!({"model": "Mistral-7B", "messages": [ask, call, {"role": "tool", "tool_call_id": id, "content": "sun"}], "tools": weather()})).await;
    assert!(status == 200 && a.contains("\"content\":\"Sunny.\""), "{a}");
    assert!(told(&d, MISTRAL).0.contains(&format!("[TOOL_CALLS] [{{\"name\": \"weather\", \"arguments\": {{\"city\": \"Oslo\"}}, \"id\": \"{id}\"}}]</s>[TOOL_RESULTS] {{\"content\": sun, \"call_id\": \"{id}\"}}[/TOOL_RESULTS]")));
    // a completion starts with the bos_token; a chat needs a template; a refused model says why
    post(&app, "/v1/completions", json!({"model": "Mistral-7B", "prompt": "Once"})).await;
    assert_eq!(told(&d, MISTRAL).0, "<s>Once");
    let (status, a) = post(&app, "/v1/chat/completions", json!({"model": "Base", "messages": [ask]})).await;
    assert!(status == 400 && a.contains("no chat template"), "{status} {a}");
    let (status, a) = post(&app, "/v1/chat/completions", json!({"model": "Aodd.gguf", "messages": [ask]})).await;
    assert!(status >= 400 && a.contains("not complete"), "{status} {a}");
    app.engine.stop_llm().await;
    let _ = std::fs::remove_dir_all(&d);
}

/// Pictures of a conversation on a model folder that sees: what korat-llm gets, the files it reads them from, how many
/// tokens they are, the second turn's marks; Anthropic's form with a picture in a result; what is refused.
#[tokio::test]
async fn pictures_go_to_the_engine() {
    use crate::sight::tests::{folder, model, png};
    let d = dir("pictures");
    let m = model("Qwen/Qwen3.5-9B");
    let special: Vec<String> = match m.get("special") { Some(Ordered::List(l)) => l.iter().map(|s| s.str().unwrap().to_owned()).collect(), _ => panic!() };
    let special: Vec<&str> = special.iter().map(String::as_str).collect();
    let path = folder(&d, &m);
    let program = engine(&d);
    answers(&d, "A door.\n</think>\n\nA door.<|im_end|>", &special, "stop");
    let e = crate::llm::LlmEngine::start(&crate::instance::Instance::default().engine_spec(), &program, &path, None, &["--ctx".to_owned(), "4096".into()], false).await.unwrap();
    let serving = Serving { name: "q".into(), root: "Qwen3.5-9B".into(), what: Served::Llm(e.clone()), origins: vec![], last_task: Default::default() };
    let listed = &crate::openai::served_models(&serving)["data"][0];
    assert_eq!((listed["vision"].as_bool(), &listed["input_modalities"]), (Some(true), &json!(["text", "image", "video"])));
    let app = crate::queue::tests::app_serving(Some(Arc::new(serving)));
    // (a folder of its own: what is left in it at the end is this test's, whoever else runs)
    app.inst.write().unwrap().name = format!("qt-seen-{}", std::process::id());
    let pic = |w: u32, h: u32| json!({"type": "image_url", "image_url": {"url": png(w, h, [5, 6, 7, 255])}});
    let ask = json!({"role": "user", "content": [{"type": "text", "text": "Which is larger, "}, pic(320, 256), {"type": "text", "text": " or "}, pic(640, 480), {"type": "text", "text": "? "}]});
    let (status, a) = post(&app, "/v1/chat/completions", json!({"messages": [{"role": "system", "content": "Be brief."}, ask]})).await;
    assert_eq!(status, 200, "{a}");
    let (prompt, g) = told(&d, &special);
    assert_eq!(prompt, "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nWhich is larger, <|vision_start|><|image_pad|><|vision_end|> or <|vision_start|><|image_pad|><|vision_end|>?<|im_end|>\n<|im_start|>assistant\n<think>\n");
    let media = g["media"].as_array().unwrap();
    assert_eq!(media.iter().map(|m| (m["w"].as_u64().unwrap(), m["h"].as_u64().unwrap())).collect::<Vec<_>>(), [(320, 256), (640, 480)]);
    // (there when it was told of them, gone after the answer)
    assert_eq!(std::fs::read_to_string(d.join("files")).unwrap().split_whitespace().collect::<Vec<_>>(), ["245760", "921600"]);
    assert!(media.iter().all(|m| !Path::new(m["image"].as_str().unwrap()).exists()));
    let v: Value = serde_json::from_str(&a).unwrap();
    let sent = g["tokens"].as_array().unwrap().len();
    assert_eq!(v["usage"]["prompt_tokens"].as_u64().unwrap() as usize, sent - 2 + 10 * 8 + 20 * 15, "every row counts");
    // the next turn: the first one's prompt up to its second mark, the same pictures
    let (status, a) = post(&app, "/v1/chat/completions", json!({"messages": [{"role": "system", "content": "Be brief."}, ask, {"role": "assistant", "content": "The second."}, {"role": "user", "content": "Sure?"}]})).await;
    assert_eq!(status, 200, "{a}");
    let (_, h) = told(&d, &special);
    let at = g["cache_at"].as_array().unwrap().last().unwrap().as_u64().unwrap() as usize;
    assert_eq!((g["tokens"].as_array().unwrap()[..at].to_vec(), h["media"].as_array().unwrap().len()), (h["tokens"].as_array().unwrap()[..at].to_vec(), 2));
    // Anthropic's: a picture in a function's result, before the question's own
    let block = |w: u32, h: u32| json!({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png(w, h, [0, 0, 0, 255]).split_once(',').unwrap().1}});
    let body = json!({"max_tokens": 9, "messages": [{"role": "user", "content": "Look."}, {"role": "assistant", "content": [{"type": "tool_use", "id": "t", "name": "look", "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": [{"type": "text", "text": "Here:"}, block(64, 64)]}, block(96, 64), {"type": "text", "text": "And this?"}]}]});
    let (status, a) = post(&app, "/v1/messages", body).await;
    assert_eq!(status, 200, "{a}");
    let (prompt, g) = told(&d, &special);
    assert!(prompt.contains("<tool_response>\nHere:<|vision_start|><|image_pad|><|vision_end|>\n</tool_response><|im_end|>\n<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>And this?<|im_end|>"), "{prompt}");
    assert_eq!(g["media"][1]["w"], 96);
    // a wish of the request; streamed, with what the pictures come to in its usage
    let (_, sse) = post(&app, "/v1/chat/completions", json!({"messages": [{"role": "user", "content": [pic(640, 480)]}], "stream": true, "stream_options": {"include_usage": true}, "mm_processor_kwargs": {"max_pixels": 65536}})).await;
    assert_eq!(told(&d, &special).1["media"][0]["max_pixels"], 65536);
    assert_eq!(joined(&sse).1, "A door.");
    // refused before the engine hears of it
    let asked = std::fs::read_to_string(d.join("log")).unwrap().lines().count();
    let one = |c: Value| json!({"messages": [{"role": "user", "content": [c]}]});
    for (body, word) in [
        (one(json!({"type": "image_url", "image_url": {"url": "https://example.com/a.png"}})), "not fetched"),
        (one(json!({"type": "video_url", "video_url": {"url": "file:///etc/passwd"}})), "not fetched"),
        (one(json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}})), "picture: "),
        (one(json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,?"}})), "not valid base64"),
        (one(json!({"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}})), "type input_audio are not supported"),
        (one(json!({"type": "file", "file": {}})), "type file are not supported"),
        (json!({"messages": [{"role": "user", "content": [pic(2048, 2048), pic(2048, 2048)]}]}), "for the pictures"),
        (json!({"messages": [{"role": "user", "content": [pic(64, 64)]}], "mm_processor_kwargs": {"max_pixles": 1}}), "max_pixles is not known"),
    ] {
        let (status, a) = post(&app, "/v1/chat/completions", body).await;
        assert!(status == 400 && a.contains(word), "{word}: {status} {a}");
    }
    assert_eq!(std::fs::read_to_string(d.join("log")).unwrap().lines().count(), asked);
    assert!(std::fs::read_dir(app.inst().scratch()).map(|r| r.count()).unwrap_or(0) == 0, "nothing is left behind");
    let _ = std::fs::remove_dir(app.inst().scratch());
    e.stop().await;
    let _ = std::fs::remove_dir_all(&d);
}

/// A folder whose template has its calls as JSON between tags (Qwen3-Next): forced, and strict ones.
#[test]
fn json_calls_it_has_to_make() {
    let d = dir("hermes");
    let w = crate::llm::Words::cached(&folder(&d.join("Next"), "qwen3_next", QWEN, Some(&fixture("Qwen/Qwen3-8B")))).unwrap();
    let ask = |b: Value, strict: bool| {
        let mut t = vec![crate::tools::Tool { strict, ..crate::tools::Tool::openai((&weather()[0]).into()).unwrap() }];
        let mut a = crate::asked::Asked::read(&b, b.to_string().as_bytes()).unwrap();
        a.choose(&b["tool_choice"], &mut t).unwrap();
        a.fields(&w, &t, false, &[]).unwrap()
    };
    let m = ask(json!({"tool_choice": "required"}), false);
    let g = m["grammar"]["text"].as_str().unwrap();
    assert!(g.contains("\"<tool_call>\"") && g.contains("weather") && g.contains("arguments"), "{g}");
    assert_eq!(ask(json!({}), true)["grammar"]["after"], json!(w.token_of("<tool_call>").unwrap()));
    // (keys and values that are read whole have three forms)
    assert_eq!(crate::llm::can(&d.join("Next")).kv, ["bf16", "int4", "nvfp4"]);
    let _ = std::fs::remove_dir_all(&d);
}

/// The lines of options of a language model's loader and of a text generation, up to what korat-llm is started with and asked: a run without a seed asks again, one with a seed does not.
#[tokio::test]
async fn a_text_generation_is_told_by_its_line() {
    let d = dir("line");
    let llm = d.join("models/llm");
    let model = folder(&llm.join("Qwen3-8B"), "qwen3_next", QWEN, Some(&fixture("Qwen/Qwen3-8B")));
    engine(&d);
    answers(&d, "<think>\nhm\n</think>\n\nOne. Two. Three.<|im_end|>", QWEN, "stop");
    let app = crate::queue::tests::app();
    let spec = {
        let mut i = app.inst.write().unwrap();
        i.model_dirs = Some(ModelDirs { roots: vec![d.join("models")], yaml: vec![] });
        i.engine = d.join("korat-engine");
        i.engine_spec()
    };
    app.engine.set_spec(spec).await.unwrap();
    // (as /studio/prompt runs one: the reply, or why there is none)
    let run = async |loader: &str, args: Value| -> Result<String, String> {
        let nodes = json!({"l": {"type": "load-llm", "inputs": {"model": "Qwen3-8B", "args": loader}}, "t": {"type": "text", "inputs": {"value": "--temp 0 --seed 4"}}, "g": {"type": "text-gen", "inputs": {"te": ["l", 0], "prompt": "Count.", "args": args}}});
        let (id, _seen) = app.new_job("prompt");
        crate::graph::run_job(&app, &id, serde_json::from_value(json!({"nodes": nodes, "outputs": [["g", 1]]})).unwrap()).await;
        let jobs = app.jobs.lock().unwrap();
        let last = jobs[&id].events.last().unwrap();
        if last["event"] != "done" {
            return Err(last["detail"].as_str().unwrap_or("").to_owned());
        }
        Ok(jobs[&id].events.iter().find(|e| e["event"] == "output").unwrap()["text"].as_str().unwrap().to_owned())
    };
    let asked = || std::fs::read_to_string(d.join("log")).unwrap_or_default().lines().filter(|l| l.contains("generate")).count();
    let started = || self::started(&d);
    // nothing said: the model's own sampling, a seed drawn anew at every run
    assert_eq!(run("", json!("")).await.unwrap(), "One. Two. Three.");
    let (prompt, g) = told(&d, QWEN);
    assert_eq!(prompt, "<|im_start|>user\nCount.<|im_end|>\n<|im_start|>assistant\n");
    let near = |g: &Value, k: &str, x: f64| assert!((g[k].as_f64().unwrap() - x).abs() < 1e-6, "{k}: {}", g[k]);
    near(&g, "temperature", 0.6);
    assert_eq!((g["max_tokens"].as_u64(), g["top_k"].as_i64()), (Some(4096), Some(20)));
    run("", json!("")).await.unwrap();
    let again = told(&d, QWEN).1;
    assert!(asked() == 2 && again["seed"] != g["seed"], "{} {}", again["seed"], g["seed"]);
    // what is said, and a text the reply ends before; the same again is kept, as its seed is set
    let (loader, line) = ("--slots 3 --ctx 5000 --temp 0.8 --top-k 7 --stop Two", "--temp 0.3 -n 99 # and\n--seed 5 --reasoning-effort off --stop Three");
    for _ in 0..2 {
        assert_eq!(run(loader, json!(line)).await.unwrap(), "One. Two. ");
        assert_eq!(asked(), 3);
    }
    let (prompt, g) = told(&d, QWEN);
    assert!(prompt.ends_with("assistant\n<think>\n\n</think>\n\n"), "{prompt}");
    near(&g, "temperature", 0.3);
    assert_eq!((g["max_tokens"].as_u64(), g["top_k"].as_i64(), g["seed"].as_u64()), (Some(99), Some(7), Some(5)));
    assert!(started().starts_with(&model.display().to_string()) && started().contains("--slots 3"), "{}", started());
    // over a wire
    run("", json!(["t", 0])).await.unwrap();
    let g = told(&d, QWEN).1;
    near(&g, "temperature", 0.0);
    assert_eq!(g["seed"], 4);
    // keys and values in four bits
    run("--kv int4", json!("")).await.unwrap();
    assert!(started().contains(" --kv int4"), "{}", started());
    // what is not known, or what this model has nothing for: said, nothing is asked
    let before = asked();
    for (loader, line, why) in [("", "--topk 3", "是不是 --top-k"), ("", "--spec off", "加载 LLM"), ("--spec mtp:2", "", "没有 MTP 层"), ("--experts int4", "", "没有专家层"), ("--kv fp8", "", "KV 缓存只能是 bf16、int4 或 nvfp4"), ("--kv ram", "", "只能放在显存里"), ("--tmp 1", "", "是不是 --temp")] {
        let e = run(loader, json!(line)).await.unwrap_err();
        assert!(e.contains(why), "{line}: {e}");
    }
    assert_eq!(asked(), before);
    // a service has the same line: its requests get what they do not say
    let set = json!({"services": [{"name": "agent", "model": "Qwen3-8B", "args": "--temp 0.2 --top-k 9 --stop Two --reasoning-effort off --ctx 4000 --slots 2"}]});
    let r = crate::services::set(axum::extract::State(app.clone()), axum::Json(set)).await.unwrap_or_else(|_| panic!("set")).0;
    assert_eq!((r["services"][0]["error"].clone(), r["services"][0]["max_model_len"].as_u64()), (Value::Null, Some(4000)));
    let ask = json!({"model": "agent", "messages": [{"role": "user", "content": "Count."}]});
    let (status, a) = post(&app, "/v1/chat/completions", ask.clone()).await;
    let v: Value = serde_json::from_str(&a).unwrap();
    assert_eq!((status, v["choices"][0]["message"]["content"].as_str()), (200, Some("One. ")), "{a}");
    let (prompt, g) = told(&d, QWEN);
    assert!(prompt.ends_with("<think>\n\n</think>\n\n"), "{prompt}");
    near(&g, "temperature", 0.2);
    assert_eq!(g["top_k"], 9);
    assert!(started().contains("--slots 2"), "{}", started());
    let mut own = ask;
    own.as_object_mut().unwrap().extend(json!({"temperature": 0.9, "stop": ["Three"], "reasoning_effort": "high"}).as_object().unwrap().clone());
    let (_, a) = post(&app, "/v1/chat/completions", own).await;
    assert!(a.contains("One. Two. \""), "{a}");
    let (prompt, g) = told(&d, QWEN);
    assert!(prompt.ends_with("assistant\n"), "{prompt}");
    near(&g, "temperature", 0.9);
    assert_eq!(g["top_k"], 9);
    app.engine.stop_llm().await;
    let _ = std::fs::remove_dir_all(&d);
}
