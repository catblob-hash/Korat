//! Against transformers' processors (testdata/chat_seen.json, made by chat_seen.py), and what is refused.

use super::*;
use crate::llm::Words;
use crate::openai::{chat_of, ChatMsg, ChatOpts};
use crate::tools::Json;
use base64::Engine as _;

fn b64(b: &[u8]) -> String {
    base64::engine::general_purpose::STANDARD.encode(b)
}

/// A picture of one colour as a data URL.
pub fn png(w: u32, h: u32, c: [u8; 4]) -> String {
    let p = RgbaImage::from_pixel(w, h, image::Rgba(c));
    format!("data:image/png;base64,{}", b64(&crate::images::encode_png(&p, &[]).unwrap()))
}

fn list(j: Option<&Json>) -> &[Json] {
    if let Some(Json::List(l)) = j { l } else { &[] }
}

fn plain(j: Option<&Json>) -> Value {
    j.map(|j| serde_json::from_str(&j.dump()).unwrap()).unwrap_or(Value::Null)
}

fn fixtures() -> Json {
    serde_json::from_str(include_str!("../../testdata/chat_seen.json")).unwrap()
}

/// A folder of the fixture's model: its configuration, its processor's files, the names of its weights.
pub fn folder(root: &Path, m: &Json) -> PathBuf {
    let special: Vec<String> = list(m.get("special")).iter().map(|s| s.str().unwrap().to_owned()).collect();
    let special: Vec<&str> = special.iter().map(String::as_str).collect();
    let mut config = plain(m.get("config"));
    // (the encoder's numbers, which a processor does not ask for)
    let (kind, v) = (config["model_type"].clone(), &mut config["vision_config"]);
    for (k, x) in if kind == "muse_glimmer" { [("hidden_size", 1536), ("num_hidden_layers", 50), ("num_attention_heads", 16), ("intermediate_size", 8960)] } else { [("hidden_size", 1152), ("depth", 27), ("num_heads", 16), ("intermediate_size", 4304)] } {
        if v[k].is_null() {
            v[k] = json!(x);
        }
    }
    let d = crate::chat_tests::folder(&root.join(m.get("name").unwrap().str().unwrap()), config["model_type"].as_str().unwrap(), &special, m.get("template").and_then(Json::str));
    std::fs::write(d.join("config.json"), config.to_string()).unwrap();
    for (f, v) in plain(m.get("files")).as_object().unwrap() {
        std::fs::write(d.join(f), v.to_string()).unwrap();
    }
    let h: serde_json::Map<String, Value> = list(m.get("names")).iter().map(|n| (n.str().unwrap().to_owned(), json!({"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]}))).collect();
    let h = Value::Object(h).to_string();
    std::fs::write(d.join("model.safetensors"), [&(h.len() as u64).to_le_bytes()[..], h.as_bytes()].concat()).unwrap();
    d
}

pub fn model(name: &str) -> Json {
    list(fixtures().get("models")).iter().find(|m| m.get("name").and_then(Json::str) == Some(name)).unwrap_or_else(|| panic!("{name}")).clone()
}

/// A conversation of the fixture as a request brings it.
fn request(all: &Json, on: &str) -> (Vec<ChatMsg>, ChatOpts) {
    let mut chat = plain(all.get("conversations").unwrap().get(on));
    for m in chat.as_array_mut().unwrap() {
        for b in m["content"].as_array_mut().into_iter().flatten() {
            let n = |k: &str| b[k].as_u64().unwrap() as usize;
            *b = match b["type"].as_str().unwrap() {
                "image" => json!({"type": "image_url", "image_url": {"url": png(n("w") as u32, n("h") as u32, [9, 8, 7, 255])}}),
                "video" => json!({"type": "video", "video": vec![png(n("w") as u32, n("h") as u32, [1, 2, 3, 255]); n("n")], "fps": b["fps"]}),
                _ => b.clone(),
            };
        }
    }
    let tools = if on == "called" { all.get("tools").unwrap().dump() } else { "null".into() };
    let (msgs, tools) = chat_of(format!("{{\"messages\": {chat}, \"tools\": {tools}}}").as_bytes()).unwrap_or_else(|_| panic!("{on}"));
    (msgs, ChatOpts { tools, ..Default::default() })
}

fn bits(msgs: &[ChatMsg]) -> Vec<Bit> {
    msgs.iter().flat_map(|m| &m.parts).filter(|b| b.what().is_some()).cloned().collect()
}

/// The prompts of the official templates and processors: every token (one for each run of a picture's), and how many
/// they are with all of a picture's rows.
#[tokio::test]
async fn as_the_official_processors() {
    assert!(against(fixtures(), "seen").await >= 27);
}

async fn against(all: Json, tag: &str) -> usize {
    let root = crate::chat_tests::dir(tag);
    let mut same = 0;
    for m in list(all.get("models")) {
        let name = m.get("name").unwrap().str().unwrap();
        let d = folder(&root, m);
        assert_eq!(crate::llm::refused(&d), None, "{name}");
        let w = Words::cached(&d).unwrap();
        let s = w.sight.as_ref().unwrap_or_else(|| panic!("{name}"));
        for c in list(m.get("cases")) {
            let on = c.get("on").unwrap().str().unwrap();
            let (msgs, o) = request(&all, on);
            let files = Files::new(&root).unwrap();
            let media = s.lay(files.dir(), bits(&msgs), &o.wish).await.unwrap_or_else(|e| panic!("{name}, {on}: {e:#}"));
            assert_eq!(w.render(&msgs, &o).unwrap_or_else(|e| panic!("{name}, {on}: {e:#}")).0, c.get("text").unwrap().str().unwrap(), "{name}, {on}: the template's text");
            let (ids, at, _) = w.prompt(&msgs, &o, &media).unwrap_or_else(|e| panic!("{name}, {on}: {e:#}"));
            let want: Vec<u32> = serde_json::from_value(plain(c.get("ids"))).unwrap();
            assert_eq!(w.decode(&ids), w.decode(&want), "{name}, {on}");
            assert_eq!(ids, want, "{name}, {on}");
            assert_eq!(ids.len() + more(&media), plain(c.get("n")).as_u64().unwrap() as usize, "{name}, {on}: with the rows");
            // (cut at a special token, so the pieces are tokenised as the whole)
            assert!(at.iter().all(|i| *i < ids.len() && ids[*i] >= 256), "{name}, {on}: {at:?}");
            assert!(at.is_empty() != crate::llm::multi_turn(&msgs), "{name}, {on}: places to keep");
            let raw: Vec<u64> = media.iter().map(|m| std::fs::metadata(m.entry["image"].as_str().or(m.entry["video"].as_str()).unwrap()).unwrap().len()).collect();
            let size: Vec<u64> = plain(all.get("conversations").unwrap().get(on)).as_array().unwrap().iter().flat_map(|x| x["content"].as_array().cloned().unwrap_or_default()).filter(|b| b["type"] != "text").map(|b| b["w"].as_u64().unwrap() * b["h"].as_u64().unwrap() * 3 * b["n"].as_u64().unwrap_or(1)).collect();
            assert_eq!(raw, size, "{name}, {on}: the files");
            let kept = files.dir().to_owned();
            drop(files);
            assert!(!kept.exists());
            same += 1;
        }
        // pictures and videos of many sizes, each alone where its placeholder stands
        for z in list(m.get("sizes")) {
            let (iw, ih, n, want): (u32, u32, u64, usize) = serde_json::from_value(plain(Some(z))).unwrap();
            let film = n > 0;
            let got = s.rows(iw, ih, film.then_some(n), &Wish::default()).ok().map(|rows| {
                let times: Vec<f64> = s.times(&(0..n.max(1)).collect::<Vec<_>>(), 1.0);
                let what = if film { What::Video } else { What::Picture };
                let l = [Laid { what: Some(what), entry: Value::Null, rows, sent: if film { times.len() } else { 1 }, times }];
                let (text, _) = s.write(if film { &s.video } else { &s.image }, &[], &l).unwrap();
                w.encode(&text).unwrap().iter().filter(|t| **t != 256 || text.starts_with("<|endoftext|>")).count() + more(&l)
            });
            assert_eq!(got.unwrap_or(0), want, "{name}: {iw}x{ih}, {n} frames");
        }
        // the frames of a video the processor would look at
        let picks = list(m.get("picks"));
        for (at, want) in list(all.get("samples")).iter().zip(picks) {
            let at: (u64, f64) = serde_json::from_value(plain(Some(at))).unwrap();
            let got = s.pick(at.0, at.1, &Wish::default());
            match plain(Some(want)) {
                Value::Array(v) if v.is_empty() => assert_eq!(got, [0], "{name}, {at:?}"),
                Value::Array(v) => assert_eq!(json!(got), json!(v), "{name}, {at:?}"),
                _ => assert_eq!(got, (0..at.0).collect::<Vec<_>>(), "{name}, {at:?}: all there are"),
            }
        }
    }
    let _ = std::fs::remove_dir_all(&root);
    same
}

/// What a folder's model takes: by its configuration and by what its files have.
#[test]
fn what_a_model_takes() {
    let root = crate::chat_tests::dir("takes");
    let of = |name: &str| {
        let d = folder(&root, &model(name));
        (takes(&d).names(), takes(&d).tower, d)
    };
    let (names, tower, d) = of("Qwen/Qwen3.5-9B");
    assert_eq!((names.as_slice(), tower), (&["image", "video"][..], true));
    assert_eq!(crate::llm::describe(&d)["modalities"], json!(["image", "video"]));
    // (what it is told and says, by its published template)
    let v = crate::llm::describe(&d);
    assert_eq!((v["thinks"].as_bool(), v["tools"].as_bool(), v["error"].is_null()), (Some(true), Some(true), true), "{v}");
    let vision = json!({"vision.w": "int8", "vision.a": "int8", "dense.w": "int8"});
    assert_eq!(crate::llm::options(&d, Some(&vision), None).unwrap(), ["--dense", "i8", "--vision", "i8/i8"]);
    assert!(crate::llm::options(&d, Some(&json!({"vision.w": "bf16", "vision.a": "int8"})), None).is_err());
    // the one with experts, behind the same encoder
    let e = folder(&root.join("experts"), &model("Qwen/Qwen3.5-9B"));
    let mut c: Value = serde_json::from_slice(&std::fs::read(e.join("config.json")).unwrap()).unwrap();
    c["model_type"] = json!("qwen3_5_moe");
    c["text_config"]["model_type"] = json!("qwen3_5_moe_text");
    for (k, n) in [("num_experts", 64), ("num_experts_per_tok", 8), ("moe_intermediate_size", 512)] {
        c["text_config"][k] = json!(n);
    }
    std::fs::write(e.join("config.json"), c.to_string()).unwrap();
    assert_eq!(crate::models::llm_folder_info(&e).1, "qwen3_5_moe");
    let experts = json!({"experts.w": "int4", "vision.w": "int8"});
    assert_eq!(crate::llm::options(&e, Some(&experts), Some(&json!({"lossy": ["moe-bf16"]}))).unwrap(), ["--experts", "i4", "--lossy", "moe-bf16", "--vision", "i8"]);
    // the language model alone, saved from it
    let h = json!({"model.language_model.norm.weight": {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]}}).to_string();
    std::fs::write(d.join("model.safetensors"), [&(h.len() as u64).to_le_bytes()[..], h.as_bytes()].concat()).unwrap();
    assert_eq!(takes(&d), Takes::default());
    assert_eq!(crate::llm::options(&d, Some(&vision), None).unwrap(), ["--dense", "i8"]);
    let _ = std::fs::remove_dir_all(&root);
}

/// Ten frames that last a hundred years each (a few kB of MP4): the frames to look at are as few as of any video.
#[test]
fn a_video_may_say_it_never_ends() {
    let root = crate::chat_tests::dir("endless");
    let w = Words::cached(&folder(&root, &model("Qwen/Qwen3.5-9B"))).unwrap();
    for (frames, fps) in [(10, 3e-10), (10, 1000.0), (1, 3e-10), (100_000_000, 25.0)] {
        let p = w.sight.as_ref().unwrap().pick(frames, fps, &Wish::default());
        assert!(!p.is_empty() && p.len() <= 1000 && p.iter().all(|f| *f < frames), "{}", p.len());
    }
}

#[tokio::test]
async fn what_is_wrong_is_said() {
    let root = crate::chat_tests::dir("wrong");
    let w = Words::cached(&folder(&root, &model("Qwen/Qwen3.5-9B"))).unwrap();
    let chat = |content: Value| chat_of(json!({"messages": [{"role": "user", "content": content}]}).to_string().as_bytes()).unwrap().0;
    let text = |t: &str| json!({"type": "text", "text": t});
    let pic = |w: u32, h: u32| json!({"type": "image_url", "image_url": {"url": png(w, h, [0, 0, 0, 255])}});
    let fail = async |w: &Words, msgs: Vec<ChatMsg>, wish: Wish| -> String {
        let f = Files::new(&root).unwrap();
        match w.sight.as_ref().unwrap().lay(f.dir(), bits(&msgs), &wish).await {
            Err(e) => format!("{e:#}"),
            Ok(m) => format!("{:#}", w.prompt(&msgs, &ChatOpts::default(), &m).err().unwrap_or_else(|| anyhow!("nothing"))),
        }
    };
    for (msgs, wish, word) in [
        (chat(json!([pic(20, 5000), text("?")])), Wish::default(), "more than 200 times"),
        (chat(json!([pic(20, 50), text("say <|image_pad|>")])), Wish::default(), "leave it out"),
        (chat(json!([{"type": "video", "video": [png(20, 50, [0; 4])]}])), Wish::default(), "one frame"),
        (chat(json!([{"type": "video", "video": [png(20, 50, [0; 4]), png(50, 20, [0; 4])]}])), Wish::default(), "one size"),
    ] {
        let e = fail(&w, msgs, wish).await;
        assert!(e.contains(word), "{word}: {e}");
    }
    // (a picture where the prompt has no place for one)
    let (s, f) = (w.sight.as_ref().unwrap(), Files::new(&root).unwrap());
    let m = s.lay(f.dir(), bits(&chat(json!([pic(20, 50)]))), &Wish::default()).await.unwrap();
    assert!(s.write("Hi", &[], &m).unwrap_err().to_string().contains("takes no pictures"));
    assert!(Wish::read(&json!({"max_pixel": 5})).unwrap_err().to_string().contains("max_pixel is not known"));
    assert_eq!(Wish::read(&json!({"size": {"longest_edge": 5000}, "fps": 1, "num_frames": 9})).unwrap(), Wish { max_pixels: Some(5000), fps: Some(1.0), frames: Some(9), ..Default::default() });
    let _ = std::fs::remove_dir_all(&root);
}

/// Muse Glimmer without its processor's file (weights alone, a GGUF file): the numbers of 1.5, or of the first one, by what the configuration says of videos.
#[test]
fn numbers_built_in() {
    let of = |vision: Value| Rules::read(Path::new(""), &Config::of(json!({"model_type": "muse_glimmer", "vision_config": vision})));
    let is = |r: Rules| (r.patch, r.merge, r.cells.map(|c| (c.picture, c.step, c.pool)), r.frames.1, r.fps);
    assert_eq!(is(of(json!({"patch_size": 14, "merge_size": 2, "video_compression_ratio": 4}))), (14, 2, Some((4096, 256, 2)), 600, 2.0));
    assert_eq!(is(of(json!({"patch_size": 14, "merge_size": 2}))), (14, 2, Some((4096, 144, 1)), 96, 2.0));
}

/// Half-transparent pixels as PIL pastes them on white.
#[test]
fn pixels_and_times() {
    let p = RgbaImage::from_fn(4, 1, |x, _| image::Rgba([[10, 20, 30, 255], [10, 20, 30, 0], [0, 100, 255, 128], [200, 3, 7, 77]][x as usize]));
    // (PIL 12: Image.new("RGB", size, "white").paste(p, mask=p.getchannel("A")))
    assert_eq!(rgb(&p), [10, 20, 30, 255, 255, 255, 127, 177, 255, 238, 179, 180]);
    // (a film that would take gigabytes as pixels is read smaller)
    assert_eq!((small_enough(1920, 1080, 60), small_enough(1920, 1080, 768)), ((1920, 1080), (643 / 2 * 2, 362)));
    for (t, s) in [(0.25, "0.2"), (0.75, "0.8"), (0.35, "0.3"), (2.5, "2.5"), (0.05, "0.1"), (1.45, "1.4")] {
        assert_eq!(format!("{t:.1}"), s, "as Python writes it");
    }
}
