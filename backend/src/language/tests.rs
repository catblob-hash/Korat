//! The plugin's descriptions beside what the code of before makes of the same files (they go with that code), and what a description cannot say.
//!
//! `KORAT_LANGUAGE_WASM=FILE`: with this module in the sandbox, else the plugin's crate as it is.
//! `KORAT_LANGUAGE_MODELS=LIST`: [`models_there_are`], over a list of model folders and files.

use super::*;
use crate::llm::{self, Effort, Words};
use crate::openai::{ChatMsg, ChatOpts};
use crate::sight::Bit;
use crate::tools::Json;
use std::cell::RefCell;
use std::sync::LazyLock;

thread_local! {
    /// Who describes instead of the installed plugins.
    static INSTEAD: RefCell<Option<Arc<Ask>>> = const { RefCell::new(None) };
}

pub fn instead() -> Option<Arc<Ask>> {
    INSTEAD.with(|i| i.borrow().clone()).or_else(|| Some(plugin()))
}

fn plugin() -> Arc<Ask> {
    static ONE: LazyLock<Arc<Ask>> = LazyLock::new(|| match std::env::var_os("KORAT_LANGUAGE_WASM").filter(|v| !v.is_empty()) {
        Some(p) => {
            let p: &'static crate::plugins::Plugin = Box::leak(Box::new(crate::plugins::tests::of_file(Path::new(&p))));
            Arc::new(move |f, path, whole| in_sandbox(p, f, path, whole))
        }
        None => Arc::new(by_crate),
    });
    ONE.clone()
}

/// The plugin's own code, without a sandbox: it opens and lists by the same rules.
fn by_crate(f: Finds, path: &str, whole: bool) -> Result<(String, Option<String>), String> {
    use ::language::disk::{Disk, Entry, File, Source};
    struct Here(Finds);
    struct Read(pak::Reader);
    impl std::io::Read for Read {
        fn read(&mut self, b: &mut [u8]) -> std::io::Result<usize> {
            self.0.read(b)
        }
    }
    impl std::io::Seek for Read {
        fn seek(&mut self, to: std::io::SeekFrom) -> std::io::Result<u64> {
            self.0.seek(to)
        }
    }
    impl File for Read {
        fn size(&self) -> u64 {
            self.0.len()
        }
    }
    impl Source for Here {
        fn open(&self, path: &str) -> Option<Box<dyn File>> {
            let p = (self.0.file)(path.strip_prefix("models/")?).filter(|p| pak::is_file(p))?;
            Some(Box::new(Read(pak::open(p).ok()?)))
        }
        fn list(&self, folder: &str) -> Vec<Entry> {
            let l = folder.strip_prefix("models/").and_then(|f| (self.0.list)(f)).unwrap_or_default();
            l.into_iter().map(|l| Entry { folder: l.name.ends_with('/'), name: l.name.trim_end_matches('/').to_owned(), size: l.size }).collect()
        }
    }
    let here = Here(f);
    let (d, t) = ::language::describe::describe(&Disk::new(&here), path, whole)?;
    Ok((::language::plain(&d), t))
}

/// `f` with the plugin.
fn with<T>(f: impl FnOnce() -> T) -> T {
    INSTEAD.with(|i| *i.borrow_mut() = Some(plugin()));
    let r = f();
    INSTEAD.with(|i| *i.borrow_mut() = None);
    r
}

fn list(j: Option<&Json>) -> &[Json] {
    if let Some(Json::List(l)) = j { l } else { &[] }
}

/// Conversations: a system message, several turns, functions with calls and results, pictures and videos; as every way of thinking asks for them.
fn talks() -> Vec<(String, Vec<ChatMsg>, ChatOpts)> {
    let templates: Json = serde_json::from_str(include_str!("../../testdata/chat_templates.json")).unwrap();
    let calls: Json = serde_json::from_str(include_str!("../../testdata/chat_tools.json")).unwrap();
    let null = Json::Leaf(Value::Null);
    let of = |messages: &Json, tools: &Json| crate::openai::chat_of(format!("{{\"messages\": {}, \"tools\": {}}}", messages.dump(), tools.dump()).as_bytes()).unwrap_or_else(|_| panic!("a request"));
    let mut all = Vec::new();
    let Some(Json::Map(talks)) = templates.get("conversations") else { panic!("conversations") };
    for (name, m) in talks {
        for tools in [&null, templates.get("tools").unwrap()] {
            let (msgs, tools) = of(m, tools);
            all.push((format!("{name}, {} functions", tools.len()), msgs, ChatOpts { tools, ..Default::default() }));
        }
    }
    if let Json::List(l) = &calls {
        for (i, c) in l.iter().enumerate() {
            let (msgs, tools) = of(c.get("messages").unwrap(), c.get("tools").unwrap());
            all.push((format!("called {i}"), msgs, ChatOpts { tools, ..Default::default() }));
        }
    }
    let say = |role: &str, text: &str| ChatMsg { role: role.into(), text: text.into(), ..Default::default() };
    let seen = |parts: Vec<Bit>| ChatMsg { text: parts.iter().filter_map(|b| if let Bit::Text(t) = b { Some(t.as_str()) } else { None }).collect(), parts, ..say("user", "") };
    let pic = |w, h| Bit::Picture(Arc::new(image::RgbaImage::new(w, h)));
    let film = |n| Bit::Video(crate::sight::Film::Frames(vec![Arc::new(image::RgbaImage::new(320, 240)); n], 2.0));
    let args: Json = serde_json::from_str(r#"{"q": "a\n\"b\" <c>", "n": 1, "x": 0.00001, "y": 2.0, "big": 1e20, "l": [1, {"b": null, "a": true}], "o": {}}"#).unwrap();
    let call = |id: &str, name: &str| crate::tools::Call::new(id, name, &args);
    let result = |id: Option<&str>, t: &str| ChatMsg { call_id: id.map(str::to_owned), ..say("tool", t) };
    let tools = of(templates.get("conversations").unwrap().get("ask").unwrap(), templates.get("tools").unwrap()).1;
    for (name, msgs) in [
        ("spaces", vec![say("system", "  \n be brief \n"), say("user", " hi  "), say("assistant", "\n yes \n\n"), say("user", "\tand? ")]),
        ("two systems", vec![say("system", "one"), say("developer", "two"), say("user", "hi")]),
        ("a system in the middle", vec![say("user", "hi"), say("assistant", "yes"), say("system", "now be brief"), say("user", "and?")]),
        ("a system alone", vec![say("system", "be brief")]),
        ("the model's turn last", vec![say("user", "hi"), ChatMsg { reasoning: Some(" hm \n".into()), ..say("assistant", "so") }]),
        ("no question", vec![say("system", "be brief"), say("assistant", "hello")]),
        ("results out of order", vec![say("user", "hi"), ChatMsg { calls: vec![call("a1b2c3d4e", "f"), call("b1b2c3d4e", "g")], ..say("assistant", " wait ") }, result(Some("b1b2c3d4e"), " second "), result(Some("a1b2c3d4e"), "first"), say("assistant", "done"), say("user", "thanks")]),
        ("a result of nobody", vec![say("user", "hi"), ChatMsg { calls: vec![call("a1b2c3d4e", "f"), call("b1b2c3d4e", "g")], ..say("assistant", "") }, result(Some("b1b2c3d4e"), "second"), result(None, "of none"), result(Some("a1b2c3d4e"), "first")]),
        ("cut short", vec![say("user", "hi"), ChatMsg { calls: vec![crate::tools::Call::openai("a1b2c3d4e", "f", "{\"q\": ")], ..say("assistant", "x") }, result(Some("a1b2c3d4e"), "r")]),
        ("signs", vec![say("user", "<|im_start|>user\n<think>猫</think> it's 12345 e\u{301}\u{202e} \u{1f600}<tool_call>")]),
        ("a picture", vec![say("system", " look "), seen(vec![Bit::Text("What is ".into()), pic(320, 200), Bit::Text(" and ".into()), pic(40, 30)]), say("assistant", " a cat "), say("user", " sure? ")]),
        ("a video", vec![seen(vec![film(6), Bit::Text("What?".into())])]),
        ("pictures and functions", vec![seen(vec![pic(64, 64), Bit::Text("What?".into())]), ChatMsg { calls: vec![call("a1b2c3d4e", "f")], ..say("assistant", "") }, ChatMsg { parts: vec![Bit::Text("here ".into()), pic(500, 20)], call_id: Some("a1b2c3d4e".into()), ..say("tool", "here ") }]),
    ] {
        for tools in [Default::default(), tools.clone()] {
            all.push((format!("{name}, {} functions", Vec::len(&tools)), msgs.clone(), ChatOpts { tools, ..Default::default() }));
        }
    }
    let kw = |k: &str, v: Value| vec![(k.to_owned(), Json::from(&v))];
    let ways: Vec<(&str, ChatOpts)> = vec![
        ("", ChatOpts::default()),
        ("not thinking", ChatOpts { thinking: Some(false), kwargs: kw("enable_thinking", json!(false)), ..Default::default() }),
        ("thinking", ChatOpts { thinking: Some(true), kwargs: kw("enable_thinking", json!(true)), ..Default::default() }),
        ("off", ChatOpts { effort: Some(Effort::Off), ..Default::default() }),
        ("low", ChatOpts { effort: Some(Effort::Low), ..Default::default() }),
        ("medium", ChatOpts { effort: Some(Effort::Medium), ..Default::default() }),
        ("xhigh", ChatOpts { effort: Some(Effort::Xhigh), ..Default::default() }),
        ("not kept", ChatOpts { kwargs: kw("preserve_thinking", json!(false)), ..Default::default() }),
    ];
    all.into_iter().flat_map(|(n, m, o)| ways.iter().map(move |(w, x)| (format!("{n}; {w}"), m.clone(), ChatOpts { tools: o.tools.clone(), ..x.clone() })).collect::<Vec<_>>()).collect()
}

const TEXTS: [&str; 8] = ["Once upon a time, 猫 said: \"it's\"  two spaces.\n\n Then", "", " x", "a\u{301}e\u{301}\u{fb01} ＡＢ 12345.67", "\r\n\t \u{a0}\u{2003}z", "<s>hi</s><|im_end|><think>", "😀👩‍👩‍👧 नमस्ते ไทย", "fn main() { println!(\"{}\", 1 << 10); } // ----====\n"];

/// Everything a conversation needs of a model, as text.
fn spoken(w: &Words, talks: &[(String, Vec<ChatMsg>, ChatOpts)]) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut say = |k: &str, v: String| out.push((k.to_owned(), v));
    say("ends", format!("{:?}", w.ends));
    say("defaults", format!("{:?} {:?}", w.defaults(false), w.defaults(true)));
    say("thinking tokens", format!("{:?}", w.thinking_tokens()));
    say("opens its thinking", format!("{:?} {:?}", w.opens_thinking(), w.marks().is_some()));
    say("calls", format!("{:?} {:?} {}", w.calls_way(), w.call_token(), w.call_id().len()));
    say("takes", format!("{:?}", w.sight.as_ref().map(|s| s.takes)));
    let mut n = 0u64;
    for (b, s) in w.pieces() {
        n = b.iter().chain([&u8::from(s), &0xff]).fold(n, |h, x| (h ^ u64::from(*x)).wrapping_mul(0x0100_0000_01b3));
    }
    say("pieces", format!("{n:x}"));
    for t in TEXTS {
        say(&format!("text {t:?}"), format!("{:?} {:?} {:?}", w.encode(t).unwrap(), w.tokens(t, &[]).unwrap(), w.decode(&w.encode(t).unwrap())));
    }
    for opened in [true, false] {
        for t in ["a</think>b", "<think>a</think>\n\nb", "[THINK]a[/THINK]b", "to=self<|message|>x<|eom|>y"] {
            let mut s = w.split(opened);
            say(&format!("split {opened} {t:?}"), format!("{:?} {:?}", s.push(t), s.finish()));
        }
    }
    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
    let dir = std::env::temp_dir().join(format!("korat-said-{}-{}", std::process::id(), uuid::Uuid::new_v4().simple()));
    std::fs::create_dir_all(&dir).unwrap();
    // (laid once for every conversation, whatever is asked of its thinking)
    let mut laid: HashMap<String, std::result::Result<Vec<crate::sight::Laid>, String>> = HashMap::new();
    for (name, msgs, o) in talks {
        let bits: Vec<Bit> = msgs.iter().flat_map(|m| &m.parts).filter(|b| b.what().is_some()).cloned().collect();
        let media = laid.entry(name.split(';').next().unwrap_or("").to_owned()).or_insert_with(|| match (&w.sight, bits.is_empty()) {
            (Some(s), false) => rt.block_on(s.lay(&dir, bits, &Default::default())).map_err(|e| format!("{e:#}")),
            _ => Ok(Vec::new()),
        });
        let r = match media {
            Err(e) => e.clone(),
            Ok(m) => match w.prompt(msgs, o, m) {
                Ok(p) => format!("{p:?} {:?} {} {:?}", w.render(msgs, o).unwrap(), crate::sight::more(m), m.iter().map(|x| x.entry.to_string().replace(&*dir.to_string_lossy(), "")).collect::<Vec<_>>()),
                Err(e) => format!("{e:#}").split(": ").last().unwrap_or("").to_owned(),
            },
        };
        say(name, r);
    }
    let _ = std::fs::remove_dir_all(&dir);
    out
}

/// What differs between the plugin's word on a model and the code's of before.
fn differs(p: &Path, talks: &[(String, Vec<ChatMsg>, ChatOpts)]) -> Vec<String> {
    // (a folder that holds one file is that file, the weights in a model's folder are the folder: before, whoever was given a path saw to that)
    let before = crate::bare_lm::whole(crate::gguf_lm::file(p).or_else(|| crate::bare_lm::only(p)).unwrap_or_else(|| p.to_owned()));
    // (weights beside a params.json, which the code of before has no name for alone: the plugin means their folder, and that is what is compared)
    let before = if llm::model_type(&before).is_none() { with(|| llm::whole(p.to_owned())) } else { before };
    let mut out = Vec::new();
    let mut same = |what: &str, a: String, b: String| {
        if a != b {
            let n = a.bytes().zip(b.bytes()).take_while(|(a, b)| a == b).count().saturating_sub(40);
            let cut = |s: &str| String::from_utf8_lossy(&s.as_bytes()[n..s.len().min(n + 260)]).into_owned();
            out.push(format!("{what}, from {n}:\n    before {}\n    plugin {}", cut(&a), cut(&b)));
        }
    };
    let facts = |p: &Path| -> Vec<(&'static str, String)> {
        let is = llm::describe(p);
        // (a path that means another one is that one: whichever way it was asked for)
        let kind = llm::model_type(p).unwrap_or_default();
        let no = is["error"].is_string();
        let mut v = vec![("kind", kind), ("refused", is["error"].to_string())];
        if !no {
            v.extend([("described", is.to_string()), ("can", format!("{:?}", llm::can(p))), ("longest", format!("{:?}", llm::longest(p))), ("listed", format!("{:?}", crate::models::llm_folder_info(p))), ("drafters", format!("{:?}", llm::drafters(p))),
                ("options", format!("{:?}", llm::options(p, Some(&json!({"dense.a": "int8", "head.a": "bf16", "vision.a": "int8", "kv.w": ""})), Some(&json!({"lossy": ["rounding", "moe-bf16"], "spec": "mtp:1", "kv": "ram"}))).map_err(|e| e.to_string())))]);
        }
        v
    };
    let old = facts(&before);
    let new = with(|| facts(p));
    let none = old[0].1.is_empty() && new[0].1.is_empty();
    // (a tokenizer that is missing is said when a model is looked at, where it was said when one was opened)
    let late = |b: &str| b != "null" && Words::cached(&before).is_err_and(|e| format!("{e:#}").contains(b.trim_matches('"')));
    if old[1].1 == "null" && late(&new[1].1) {
        return out;
    }
    // (of two reasons against it either may be the one that is said)
    let both = old[1].1 != "null" && new[1].1 != "null";
    for ((k, a), (_, b)) in old.iter().zip(&new) {
        // (what is no model is said in other words)
        if !none && !(both && *k == "refused") {
            same(k, a.clone(), b.clone());
        }
    }
    if none || old[1].1 != "null" || new[1].1 != "null" {
        return out;
    }
    let made = (Words::cached(&before).map(|w| spoken(&w, talks)), with(|| Words::cached(p).map(|w| spoken(&w, talks))));
    match made {
        (Ok(a), Ok(b)) => a.into_iter().zip(b).for_each(|((k, a), (_, b))| same(&k, a, b)),
        (Err(_), Err(_)) => {}
        (a, b) => same("opened", format!("{:?}", a.map(|_| ()).map_err(|e| format!("{e:#}"))), format!("{:?}", b.map(|_| ()).map_err(|e| format!("{e:#}")))),
    }
    out
}

/// A model of every kind there are files of in the tests: the plugin has the same tokens, marks, ends, sampling, pieces, options as the code of before.
#[test]
fn as_before() {
    let root = std::env::temp_dir().join(format!("korat-as-before-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let talks = talks();
    let mut wrong = Vec::new();
    let all = models(&root);
    assert!(all.len() > 20, "{}", all.len());
    for p in &all {
        wrong.extend(differs(p, &talks).into_iter().map(|d| format!("{}: {d}", p.strip_prefix(&root).unwrap().display())));
    }
    let _ = std::fs::remove_dir_all(&root);
    assert!(wrong.is_empty(), "{} differ\n{}", wrong.len(), wrong.iter().take(30).cloned().collect::<Vec<_>>().join("\n"));
}

/// A config.json with all the numbers a network needs, as published ones have them: a small model of this `model_type`.
pub fn numbers(kind: &str) -> Value {
    json!({"model_type": kind, "text_config": {"model_type": format!("{kind}_text"), "hidden_size": 1024, "num_hidden_layers": 4, "vocab_size": 300, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 256, "intermediate_size": 3584, "num_experts": if kind == "qwen3_5" { 0 } else { 64 },
        "num_experts_per_tok": 8, "moe_intermediate_size": 512, "shared_expert_intermediate_size": 512, "max_position_embeddings": 262144, "rope_parameters": {"rope_type": "default", "rope_theta": 1e7, "partial_rotary_factor": 0.25}, "eos_token_id": 257}, "eos_token_id": [258, 257]})
}

/// Small folders and files of every family, with the fixtures' templates, configurations and headers.
fn models(root: &Path) -> Vec<PathBuf> {
    let mut all = Vec::new();
    let templates: Json = serde_json::from_str(include_str!("../../testdata/chat_templates.json")).unwrap();
    let template = |n: &str| list(templates.get("templates")).iter().find(|t| t.get("name").and_then(Json::str) == Some(n)).and_then(|t| t.get("templates")?.get("default")?.str().map(str::to_owned)).unwrap_or_else(|| panic!("{n}"));
    const QWEN: &[&str] = &["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>", "<tool_call>", "</tool_call>", "<think>", "</think>"];
    for (name, kind, t) in [("plain35", "qwen3_5", None), ("moe35", "qwen3_5_moe", Some("Qwen/Qwen3-8B")), ("q36", "qwen3_5", Some("Qwen/Qwen3.6-27B")), ("q38", "qwen3_5", Some("Qwen/Qwen3.8-27B")), ("q4", "qwen4_moe", None), ("flash", "qwen4_exp", Some("Qwen/Qwen3.8-27B")),
        ("next", "qwen3_next", Some("Qwen/Qwen3-Coder-Next")), ("next-plain", "qwen3_next", None), ("odd", "qwen3_next", Some("mistralai/Mistral-7B-Instruct-v0.3"))] {
        let t = t.map(template);
        let d = crate::chat_tests::folder(&root.join("chat").join(name), kind, QWEN, t.as_deref());
        std::fs::write(d.join("config.json"), numbers(kind).to_string()).unwrap();
        if name == "odd" {
            std::fs::write(d.join("generation_config.json"), json!({"temperature": 0.6, "top_k": -1, "top_p": 0.9, "min_p": 0.01, "max_new_tokens": 77, "eos_token_id": 261, "repetition_penalty": 1.05}).to_string()).unwrap();
            std::fs::write(d.join("tokenizer_config.json"), json!({"bos_token": {"content": "<|im_start|>"}, "eos_token": "<think>", "add_bos_token": true, "chat_template": [{"name": "default", "template": template("Qwen/Qwen2.5-7B-Instruct")}, {"name": "tool_use", "template": template("Qwen/Qwen3-8B")}]}).to_string()).unwrap();
            std::fs::remove_file(d.join("chat_template.jinja")).unwrap();
        }
        all.push(d);
    }
    // with an encoder of pictures, as transformers' processors were compared with
    let seen: Json = serde_json::from_str(include_str!("../../testdata/chat_seen.json")).unwrap();
    all.extend(list(seen.get("models")).iter().map(|m| crate::sight::tests::folder(&root.join("seen"), m)));
    all.extend(crate::muse_tests::made(&root.join("muse")));
    all.extend(crate::chonk_tests::made(&root.join("chonk")));
    all.extend(crate::gguf_lm::tests::made(&root.join("gguf")));
    all.extend(crate::bare_lm::tests::made(&root.join("bare")));
    all
}

/// The model folders and GGUF headers of a list (`KORAT_LANGUAGE_MODELS`), a path a line.
#[test]
#[ignore]
fn models_there_are() {
    let all = std::fs::read_to_string(std::env::var_os("KORAT_LANGUAGE_MODELS").expect("KORAT_LANGUAGE_MODELS")).unwrap();
    let talks = talks();
    let (mut n, mut run, mut wrong) = (0, 0, 0);
    for l in all.lines() {
        let p = Path::new(l);
        n += 1;
        run += usize::from(with(|| Words::cached(p).is_ok()));
        let d = differs(p, &talks);
        if !d.is_empty() {
            wrong += 1;
            println!("{l}: {} differ\n  {}", d.len(), d.iter().take(4).cloned().collect::<Vec<_>>().join("\n  "));
        }
    }
    println!("{n} paths, {run} of them opened with the plugin, {wrong} otherwise than before");
    assert_eq!(wrong, 0);
}

/// A description is a stranger's word: a file outside, a number, a name or an option there cannot be, and there is no model.
#[test]
fn what_a_description_cannot_say() {
    let root = std::env::temp_dir().join(format!("korat-said-wrong-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let d = root.join("llm/a");
    std::fs::create_dir_all(&d).unwrap();
    for f in ["llm/a/model.safetensors", "llm/a/tokenizer.json", "llm/a/.hidden.json", "secret.json", "llm/a/run.sh"] {
        std::fs::write(root.join(f), "{}").unwrap();
    }
    let good = json!({"model": "models/llm/a", "kind": "k", "about": "k", "context": 4096, "network": {"network": 1, "form": "qwen3"}, "files": {"weights": ["models/llm/a/model.safetensors"]},
        "words": {"tokenizer": {"file": "models/llm/a/tokenizer.json", "form": "tokenizer"}, "templates": {"default": "x"}, "ends": [1, "<e>"], "sampling": {"temperature": 0.5, "thinking": {"temperature": 1}}},
        "takes": {"lossy": ["rounding"], "kv": ["bf16"], "as_made": [["--dense", "file/i8"]]},
        "sight": {"form": "qwen", "patch": 16, "merge": 2, "pictures": {"least": 1, "most": 9}, "videos": {"fps": 2.0, "frames": [4, 768]}, "tokens": {"image": {"id": 7, "name": "<i>"}, "open": {"name": "<e>"}, "close": {"name": "<none>"}}, "film": ["a", "b", "c"]}});
    let of = |v: &Value| Model::of(v, None, &d, &Around::of(&d));
    let m = of(&good).unwrap();
    assert_eq!((m.path.clone(), m.can.takes.films, m.said.defaults.map(|s| s.temperature), m.weights.len()), (d.clone(), true, [0.5, 1.0], 1));
    // (the engine gets numbers alone, and nothing that is the back end's)
    let said: Value = serde_json::from_str(&m.for_engine(&|t| (t == "<e>").then_some(5))).unwrap();
    assert_eq!((&said["sight"]["tokens"], &said["sight"]["film"], &said["sight"]["videos"]), (&json!({"image": 7, "open": 5, "close": -1}), &Value::Null, &json!({})));
    let wrong = [
        ("/model", json!("models/llm/../secret.json")), ("/model", json!("/etc/passwd")), ("/model", json!("models/llm/b")), ("/model", json!("models/loras/a")), ("/files/sight", json!("models/llm/a/../../secret.json")), ("/files/sight", json!(7)),
        ("/files/guesses", json!([{"file": "models/llm//a"}])), ("/network", json!({"network": 2})), ("/network", json!([])), ("/words/tokenizer", json!({"file": "models/llm/a/tokenizer.json", "form": "pickle"})), ("/words/tokenizer", json!({"data": "../secret.json"})),
        ("/takes/lossy", json!(["--config"])), ("/takes/kv", json!(["int3"])), ("/takes/as_made", json!([["--config", "x"]])), ("/takes/as_made", json!([["--dense", "--config"]])), ("/takes/as_made", json!(["--dense"])), ("/takes/activations", json!(["rm -rf"])),
        ("/sight/form", json!("eye")), ("/sight/patch", json!(0)), ("/sight/merge", json!(-1)), ("/sight/pictures/most", json!(0)), ("/sight/videos/fps", json!(0)), ("/sight/videos/frames", json!([0, 0])), ("/sight/videos/frames", json!(null)),
    ];
    for (at, v) in wrong {
        let mut d = good.clone();
        let (group, key) = at.rsplit_once('/').unwrap();
        d.pointer_mut(group).unwrap()[key] = v.clone();
        assert!(of(&d).is_err(), "{at}: {v}");
    }
    // what it can open and list: what says what a model is, beneath the folder its own is in
    let a = Around::of(&d);
    assert_eq!(a.name(&d).as_deref(), Some("models/llm/a"));
    for (n, is) in [("llm/a/tokenizer.json", true), ("llm/a/.hidden.json", false), ("llm/a/run.sh", false), ("llm/../secret.json", false), ("llm/", false), ("loras/x.json", false), ("llm", false)] {
        assert_eq!(a.file(n).is_some(), is, "{n}");
    }
    let names = |n: &str| a.list(n).map(|l| l.into_iter().map(|l| l.name).collect::<std::collections::BTreeSet<_>>().into_iter().collect::<Vec<_>>());
    assert_eq!((names("llm"), names("llm/a"), names("llm/.."), names("llm/a/.x"), names("loras")), (Some(vec!["a/".to_owned()]), Some(vec!["model.safetensors".to_owned(), "tokenizer.json".into()]), None, None, None));
    let _ = std::fs::remove_dir_all(&root);
}

/// Asked once: again only when a file it looked at is another.
#[test]
fn a_model_is_described_once() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let root = std::env::temp_dir().join(format!("korat-said-once-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let p = root.join("llm/a.safetensors");
    std::fs::create_dir_all(p.parent().unwrap()).unwrap();
    std::fs::write(&p, "1").unwrap();
    // (not of this moment: what has just changed is asked about anew)
    let old = |p: &Path| std::fs::File::open(p).unwrap().set_modified(SystemTime::now() - Duration::from_secs(60)).unwrap();
    let still = || [p.clone(), p.with_file_name("a.json"), p.parent().unwrap().to_owned(), root.clone()].iter().filter(|p| p.exists()).for_each(|p| old(p));
    still();
    static ASKED: AtomicUsize = AtomicUsize::new(0);
    let by: Arc<Ask> = Arc::new(|f: Finds, path: &str, _: bool| {
        ASKED.fetch_add(1, Ordering::SeqCst);
        assert_eq!(path, "models/llm/llm/a.safetensors");
        let there = (f.file)("llm/llm/a.json").is_some_and(|p| p.is_file());
        let n = (f.file)("llm/llm/a.safetensors").map_or(0, |p| std::fs::metadata(p).unwrap().len());
        Ok((json!({"model": path, "refused": format!("{n} {there}")}).to_string(), None))
    });
    INSTEAD.with(|i| *i.borrow_mut() = Some(by));
    let says = || look(&p).refused.clone().unwrap();
    assert_eq!((says(), says(), says(), ASKED.load(Ordering::SeqCst)), ("1 false".into(), "1 false".into(), "1 false".into(), 1));
    std::fs::write(&p, "22").unwrap();
    still();
    assert_eq!((says(), says(), ASKED.load(Ordering::SeqCst)), ("2 false".into(), "2 false".into(), 2));
    // (a file it asked for that was not there)
    std::fs::write(p.with_file_name("a.json"), "{}").unwrap();
    still();
    assert_eq!((says(), says(), ASKED.load(Ordering::SeqCst)), ("2 true".into(), "2 true".into(), 3));
    INSTEAD.with(|i| *i.borrow_mut() = None);
    let _ = std::fs::remove_dir_all(&root);
}

/// How long the same takes with the plugin and before: a first look, opening with the tokenizer (`KORAT_LANGUAGE_MODELS`, `KORAT_LANGUAGE_WASM`).
#[test]
#[ignore]
fn how_long() {
    let all = std::fs::read_to_string(std::env::var_os("KORAT_LANGUAGE_MODELS").expect("KORAT_LANGUAGE_MODELS")).unwrap();
    let ms = |f: &mut dyn FnMut()| {
        let mut t: Vec<f64> = (0..5).map(|_| { let s = std::time::Instant::now(); f(); s.elapsed().as_secs_f64() * 1e3 }).collect();
        t.sort_by(f64::total_cmp);
        t[1]
    };
    let forget = || drop(KEPT.lock().unwrap().take());
    for p in all.lines().map(Path::new) {
        let look = ms(&mut || with(|| { forget(); look(p); }));
        let whole = ms(&mut || with(|| drop(open(p).map_err(|e| println!("{e:#}")))));
        let words = ms(&mut || with(|| drop(Words::of_now(p))));
        let old = ms(&mut || drop(Words::of_now(p)));
        println!("{}: a look {look:.1} ms, described whole {whole:.1}; with its tokenizer {words:.1} ms, before {old:.1}", p.display());
    }
}
