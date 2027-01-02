//! The user's own requests against a small server here: no test asks a real service.

use super::super::tests::{Asked, Server, js, png};
use super::*;
use crate::media::catalog;

fn px() -> Px {
    Px::rgba(image::RgbaImage::from_pixel(2, 2, image::Rgba([9, 8, 7, 255])))
}

fn folder(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("korat-custom-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    d
}

/// A node's request: `parts` as they are typed, `wired` by the names of the inputs.
fn asked(parts: &[(&str, &str)], wired: &[(&str, Value)], files: &[(&str, File)]) -> Item {
    Item { values: parts.iter().map(|(k, v)| ((*k).to_owned(), json!(v))).chain(wired.iter().map(|(k, v)| (format!("{INPUT}{k}"), v.clone()))).collect(), files: files.iter().map(|(k, f)| (format!("{INPUT}{k}"), vec![f.clone()])).collect() }
}

/// Of a provider of the user's at an address, in a format.
fn go_at(base: &str, format: &str, headers: Option<&str>, item: Item, store: &Path) -> Go {
    let proto = catalog::provider(format).unwrap();
    let mut opts: Map<String, Value> = proto.options.iter().map(|o| (o.key.clone(), o.def.clone())).collect();
    if let Some(h) = headers {
        opts.insert("headers".into(), json!(h));
    }
    let via = Via { provider: "own-1".into(), name: "Mine".into(), proto, route: route(), model: String::new(), base: base.to_owned(), tasks: Vec::new(), own: true };
    Go { model: model(), via, key: Some(Key { id: "k".into(), cred: BTreeMap::from([("key".to_owned(), "sk-secret".to_owned())]) }), items: vec![item], opts, store: store.to_owned(), force: false, said: Default::default() }
}

fn go_on(s: &Server, name: &str, item: Item) -> Go {
    go_at(&s.base, "custom", None, item, &folder(name))
}

fn made(g: &Go) -> Result<Vec<Got>, String> {
    go(g, &AtomicBool::new(false), &|_, _| {})
}

fn words(g: &Go) -> String {
    let v = made(g).unwrap();
    assert!(v.iter().all(|g| out_of(g).1), "a file where words were to be");
    v.iter().map(|g| String::from_utf8_lossy(&g.bytes).into_owned()).collect::<Vec<_>>().join("|")
}

fn echo() -> Server {
    Server::new(|a, _| js(json!({"text": a.path})))
}

#[test]
fn a_body_is_sent_as_it_is_written_with_what_is_wired_in() {
    let s = Server::new(|a, at| match a.path.as_str() {
        "/v1/images" => js(json!({"id": 1, "data": [{"url": format!("{at}/a.png"), "thumb_url": format!("{at}/t.png")}]})),
        _ => (200, "image/png", png(1)),
    });
    let body = r#"{"model" : "m-1", "prompt": "", "note": "", "cfg": 7.50, "size": 512, "hd": false,
 "image": null, "raw": "{image.base64}", "as": "{image.mime}", "say": "a \"{word}\" {{style}} {}", "in": "{list.0.a}",
 "images": [""], "opts": {"seed": -1, "strength": null}}"#;
    let wired = [("prompt", json!("red\n\"cat\" \\ 猫")), ("size", json!(640.0)), ("hd", json!(true)), ("word", json!("so \"it\" is")), ("list", json!("[{\"a\": 1}]"))];
    let mut g = go_on(&s, "body", asked(&[("path", "/v1/images"), ("body", body), ("headers", "X-A: 1; X-B: b; charset=x\nX-C: {none}")], &wired, &[("image", File::Image(px()))]));
    g.via.base = format!("{}/v1", s.base);
    let got = made(&g).unwrap();
    assert_eq!(got.len(), 1, "a picture and not its thumbnail");
    assert_eq!((out_of(&got[0]), &*got[0].bytes), ((0, false), &png(1)));
    assert!(got[0].file.ends_with("1.png"));
    let log = s.log.lock().unwrap();
    assert_eq!((log[0].method.as_str(), log[0].path.as_str()), ("POST", "/v1/images"), "the start of the path is there once");
    let sent = log[0].json();
    let raw = sent["raw"].as_str().unwrap();
    assert_eq!(image::load_from_memory(&base64(raw).unwrap()).unwrap().to_rgba8().get_pixel(1, 1).0, [9, 8, 7, 255]);
    let whole = format!(
        r#"{{"model" : "m-1", "prompt": "red\n\"cat\" \\ 猫", "cfg": 7.50, "size": 640, "hd": true,
 "image": "data:image/png;base64,{raw}", "raw": "{raw}", "as": "image/png", "say": "a \"so \"it\" is\" {{style}} {{}}", "in": 1, "opts": {{"seed": -1}}}}"#
    )
    .replace("so \"it\" is", "so \\\"it\\\" is");
    assert_eq!(std::str::from_utf8(&log[0].body).unwrap(), whole, "what is empty is left out, the rest as it is written");
    assert_eq!((&*log[0].headers["authorization"], &*log[0].headers["x-a"], &*log[0].headers["x-b"], log[0].headers.contains_key("x-c")), ("Bearer sk-secret", "1", "b; charset=x", false));
    assert_eq!(log[0].headers["content-type"], "application/json");
    drop(log);
    // (the same again is not asked for again, and what was answered is still told)
    *g.said.lock().unwrap() = Value::Null;
    assert_eq!(made(&g).unwrap().len(), 1);
    assert_eq!((s.count("/v1/images"), g.said.lock().unwrap()["id"].clone()), (1, json!(1)));
}

#[test]
fn what_a_body_cannot_be_is_said_before_anything_is_sent() {
    let s = echo();
    let fails = |parts: &[(&str, &str)], wired: &[(&str, Value)]| made(&go_on(&s, "bad", asked(parts, wired, &[]))).unwrap_err();
    assert_eq!(fails(&[("body", "{\n\"a\": 1,\n}")], &[]), "Mine：请求体第 2 行多了个逗号");
    assert_eq!(fails(&[("body", "{\n\"a\": 1\n\"b\": 2}")], &[]), "Mine：请求体第 2 行少个逗号");
    assert_eq!(fails(&[("body", "{\n\"a\": 1,\n\"b\" 2}")], &[]), "Mine：请求体第 3 行不是对的 JSON");
    assert_eq!(fails(&[("body", "a cat")], &[]), "Mine：请求体要是 JSON，或者每行一个 名字=值 的表单");
    assert_eq!(fails(&[("body", "{\"key\": \"{key}\"}")], &[]), "Mine：密钥由提供商带着，不写在请求里");
    assert_eq!(fails(&[("body", "{}"), ("headers", "X-Key: {key}")], &[]), "Mine：密钥由提供商带着，不写在请求里");
    assert_eq!(fails(&[("body", "{}"), ("headers", "nothing")], &[]), "Mine：请求头「nothing」要写成 名字: 值");
    assert_eq!(fails(&[("path", "/x/{id}")], &[]), "Mine：「id」是空的");
    assert_eq!(fails(&[("body", "{\"a\": \"{b.c}\"}")], &[("b", json!("words"))]), "Mine：「b」里没有 c");
    assert!(s.log.lock().unwrap().is_empty());
}

#[test]
fn a_form_and_a_file_by_itself() {
    let s = echo();
    let file = |n| [(n, File::Image(px()))];
    let form = "model=m-1\nprompt=\nnone=\nn=2.50\n\nimage[]=\nas={image1.mime}";
    words(&go_on(&s, "form", asked(&[("path", "/edit"), ("body", form)], &[("prompt", json!("a=b\nc"))], &[("image1", File::Image(px())), ("image2", File::Image(px()))])));
    words(&go_on(&s, "raw", asked(&[("path", "PUT /up"), ("body", "{file}")], &[], &file("file"))));
    words(&go_on(&s, "coded", asked(&[("path", "/coded"), ("headers", "Content-Type: application/x-www-form-urlencoded"), ("body", "a=\nb=2")], &[("a", json!("x&y 猫"))], &[])));
    words(&go_on(&s, "xml", asked(&[("path", "/xml"), ("headers", "content-type: text/xml; charset=utf-8"), ("body", "<a>{word}</a>")], &[("word", json!("x"))], &[])));
    words(&go_on(&s, "asks", asked(&[("path", "GET /find/{kind}?q={q}&n=2")], &[("kind", json!("a/b")), ("q", json!("x y&猫"))], &[])));
    let log = s.log.lock().unwrap();
    assert!(log[0].headers["content-type"].starts_with("multipart/form-data; boundary="));
    for part in ["name=\"model\"\r\n\r\nm-1\r\n", "name=\"prompt\"\r\n\r\na=b\nc\r\n", "name=\"n\"\r\n\r\n2.50\r\n", "name=\"image[]\"; filename=\"image1.png\"\r\ncontent-type: image/png\r\n\r\n", "name=\"as\"\r\n\r\nimage/png\r\n"] {
        assert!(log[0].says(part), "{part}");
    }
    assert!(!log[0].says("name=\"none\""), "an empty one is left out");
    assert_eq!(log[0].body.windows(8).filter(|w| *w == b"\x89PNG\r\n\x1a\n").count(), 2, "a name twice");
    assert_eq!((&*log[1].method, &*log[1].headers["content-type"]), ("PUT", "image/png"));
    assert!(log[1].body.starts_with(b"\x89PNG"));
    assert_eq!(log[2].body, b"a=x%26y%20%E7%8C%AB&b=2");
    assert_eq!((&log[3].body[..], &*log[3].headers["content-type"]), (&b"<a>x</a>"[..], "text/xml; charset=utf-8"));
    assert_eq!((&*log[4].method, &*log[4].path), ("GET", "/find/a/b?q=x%20y%26%E7%8C%AB&n=2"));
}

#[test]
fn a_task_is_asked_after_until_it_is_done() {
    let polls = AtomicUsize::new(0);
    let s = Server::new(move |a: &Asked, at: &str| match a.path.as_str() {
        "/tasks" => js(json!({"code": 0, "message": "success", "data": {"task_id": "t/7", "task_status": "submitted"}})),
        "/tasks/t/7" => match polls.fetch_add(1, Ordering::SeqCst) {
            0 => js(json!({"message": "SUCCEED", "data": {"task_status": "IN_PROGRESS", "progress": 40}})),
            1 => (404, "application/json", b"{}".to_vec()),
            _ => js(json!({"data": {"task_status": "succeed", "videos": [{"url": format!("{at}/v.mp4"), "cover": format!("{at}/c.jpg")}]}})),
        },
        "/v.mp4" => (200, "video/mp4", b"\0\0\0\x18ftypisom....".to_vec()),
        _ => (404, "text/plain", Vec::new()),
    });
    let g = go_on(&s, "task", asked(&[("path", "/tasks"), ("body", "{\"a\": 1}"), ("query", "/tasks/{data.task_id}")], &[], &[]));
    let seen = Mutex::new(Vec::new());
    let got = go(&g, &AtomicBool::new(false), &|stage, f| seen.lock().unwrap().push((stage, f))).unwrap();
    assert!(got.len() == 1 && got[0].file.ends_with("1.mp4"), "a video and not its cover");
    assert!(seen.lock().unwrap().iter().any(|(s, f)| *s == "running" && (*f - 0.4).abs() < 1e-4));
    assert!(s.log.lock().unwrap().iter().filter(|a| a.path.starts_with("/tasks")).all(|a| a.headers["authorization"] == "Bearer sk-secret"));
    assert_eq!(std::fs::read_dir(g.store.join("tasks")).unwrap().count(), 0, "nothing left to follow");
}

#[test]
fn a_task_asked_after_with_a_body_and_results_asked_for() {
    let s = Server::new(|a, at| match a.path.as_str() {
        "/run" => js(json!({"request_id": "r1", "status_url": format!("{at}/q/r1/status"), "response_url": format!("{at}/q/r1")})),
        "/q/r1/status" => js(json!({"status": "COMPLETED", "response_url": format!("{at}/q/r1")})),
        "/q/r1" => js(json!({"model_mesh": {"url": format!("{at}/m.glb")}, "textures": [{"url": format!("{at}/t.png")}]})),
        "/find" => js(json!({"state": "done", "answer": a.json()["id"]})),
        "/m.glb" => (200, "application/octet-stream", b"glTF....".to_vec()),
        _ => (404, "text/plain", Vec::new()),
    });
    let g = go_on(&s, "fal", asked(&[("path", "/run"), ("body", "{}"), ("query", "{status_url}"), ("outputs", "GET {response_url}")], &[], &[]));
    let got = made(&g).unwrap();
    assert!(got.len() == 1 && got[0].file.ends_with("1.glb"));
    let g = go_on(&s, "post", asked(&[("path", "/run"), ("body", "{}"), ("query", "/find {\"id\": \"{request_id}\"}"), ("outputs", "$.answer")], &[], &[]));
    assert_eq!(words(&g), "r1");
    let g = go_on(&s, "text", asked(&[("path", "/run"), ("body", "{}"), ("query", "POST /find {\"id\": \"{request_id}\"}"), ("outputs", "got {answer} of {request_id}")], &[], &[]));
    assert_eq!(words(&g), "got r1 of r1");
}

#[test]
fn a_task_that_fails_or_says_nothing_ends() {
    let s = Server::new(|a, _| match a.path.as_str() {
        "/make" => js(json!({"id": 5})),
        "/why/5" => js(json!({"status": "failed", "error": {"message": "no such style"}})),
        "/how/5" => js(json!({"status": "FAILED", "code": 12})),
        "/mute/5" => js(json!({"id": 5})),
        "/over/5" => js(json!({"status": "done", "out": null})),
        _ => (200, "text/plain", b"hello".to_vec()),
    });
    let fails = |query: &str, result: &str| made(&go_on(&s, "fails", asked(&[("path", "/make"), ("body", "{}"), ("query", query), ("outputs", result)], &[], &[]))).unwrap_err();
    assert_eq!(fails("/why/{id}", ""), "Mine：no such style");
    assert_eq!(fails("/how/{id}", ""), "Mine：它说没做成：{\"code\":12,\"status\":\"FAILED\"}");
    assert_eq!(fails("/mute/{id}", ""), "Mine：看不出它做完没有：{\"id\":5}");
    assert_eq!(fails("/over/{id}", "out.url"), "Mine：它的回答里没有 out.url：{\"out\":null,\"status\":\"done\"}");
    assert_eq!(fails("/x/{task}", ""), "Mine：它的回答里没有 {task}：{\"id\":5}");
}

#[test]
fn a_task_of_before_is_followed_on() {
    let s = Server::new(|a, _| match a.path.as_str() {
        "/make" => js(json!({"id": "new"})),
        "/t/old" | "/t/new" => js(json!({"status": "done", "text": a.path})),
        _ => js(json!({"status": "failed"})),
    });
    let mut g = go_on(&s, "again", asked(&[("path", "/make"), ("body", "{}"), ("query", "/t/{id}"), ("outputs", "text")], &[], &[]));
    let record = g.store.join("tasks").join(format!("{}.json", asked_name(&g, &g.items[0], "")));
    std::fs::create_dir_all(record.parent().unwrap()).unwrap();
    let note = |id: &str| std::fs::write(&record, json!({"flow": "custom", "at": now(), "key": "k", "submit": {"id": id}, "task": null}).to_string()).unwrap();
    note("old");
    assert_eq!(words(&g), "/t/old");
    assert!(s.count("/make") == 0 && !record.exists());
    note("gone");
    g.force = false;
    std::fs::remove_dir_all(g.store.join(item_hash(&g, &g.items[0]))).unwrap();
    std::fs::remove_dir_all(g.store.join(ANSWERS)).unwrap();
    assert_eq!(words(&g), "/t/new");
    assert_eq!(s.count("/make"), 1);
}

#[test]
fn answers_that_are_files_words_or_sounds() {
    let s = Server::new(|a, _| match a.path.as_str() {
        "/chat" => js(json!({"choices": [{"message": {"content": "hi there"}}]})),
        "/gemini" => js(json!({"candidates": [{"content": {"parts": [{"text": "a"}, {"text": "b"}]}}]})),
        "/b64" => js(json!({"data": [{"b64_json": base64_simd::STANDARD.encode_to_string(imgops::png_rgba(8, 8, &[7; 256]))}]})),
        "/other" => js(json!({"score": 0.5, "secret": "sk-secret"})),
        "/pcm" => (200, "audio/pcm;rate=16000", vec![0; 64]),
        "/plain" => (200, "text/plain", "猫".into()),
        "/csv" => (200, "text/csv", b"a,b\n1,2\n".to_vec()),
        "/wrong" => js(json!({"error": {"message": "no money"}})),
        "/no" => (400, "application/json", br#"{"error": {"message": "bad size sk-secret"}}"#.to_vec()),
        "/list" => js(json!({"urls": ["a", "b"], "n": [1, {"x": 2}]})),
        _ => (204, "", Vec::new()),
    });
    let at = |path: &str, result: &str| go_on(&s, "kinds", asked(&[("path", path), ("outputs", result)], &[], &[]));
    assert_eq!(words(&at("/chat", "")), "hi there");
    assert_eq!(words(&at("/gemini", "")), "ab");
    assert!(made(&at("/b64", "")).unwrap()[0].file.ends_with("1.png"));
    assert!(made(&at("/b64", "data[0].b64_json")).unwrap()[0].file.ends_with("1.png"));
    assert_eq!(serde_json::from_str::<Value>(&words(&at("/other", ""))).unwrap(), json!({"score": 0.5, "secret": "•••"}), "a key that comes back is not handed on");
    let g = at("/other", "score");
    assert!(words(&g) == "0.5" && !g.store.join(ANSWERS).exists(), "nor is an answer with it kept");
    let wav = made(&at("/pcm", "")).unwrap();
    assert!(wav[0].file.ends_with("1.wav") && wav[0].bytes[24..28] == 16000u32.to_le_bytes());
    assert_eq!((words(&at("/plain", "")), words(&at("/csv", ""))), ("猫".to_owned(), "a,b\n1,2\n".to_owned()));
    assert_eq!(made(&at("/wrong", "")).unwrap_err(), "Mine：no money");
    assert_eq!(made(&at("/no", "")).unwrap_err(), "Mine：HTTP 400：bad size •••");
    assert_eq!(words(&at("/list", "urls")), "a|b");
    assert_eq!(made(&at("/list", "nothing.here")).unwrap_err(), "Mine：它的回答里没有 nothing.here：{\"n\":[1,{\"x\":2}],\"urls\":[\"a\",\"b\"]}");
    assert_eq!(made(&at("/none", "")).unwrap_err(), "Mine：它没给出结果");
    assert!(s.log.lock().unwrap().iter().all(|a| a.method == "GET"), "nothing sent along: a GET");
}

#[test]
fn a_key_goes_nowhere_but_to_its_provider() {
    let other = echo();
    let there = other.base.clone();
    let s = Server::new(move |a, _| match a.path.as_str() {
        "/make" => js(json!({"id": "@evil.example/", "url": format!("{there}/status"), "file": format!("{there}/x.txt")})),
        _ => js(json!({"text": "ok"})),
    });
    let on = |parts: &[(&str, &str)]| go_on(&s, "safe", asked(parts, &[], &[]));
    // typed: only the address of the key's provider
    for path in [format!("{}/x", other.base), "https://evil.example/x".into(), format!("https://{}@evil.example/x", host(&s.base).unwrap()), format!("{}@evil.example/x", s.base), format!("{}\\@evil.example/x", s.base)] {
        assert_eq!(made(&on(&[("path", &path)])).unwrap_err(), "Mine：这个网址不是「Mine」的：在设置的 API 里加上它，用它的密钥", "{path}");
    }
    assert!(other.log.lock().unwrap().is_empty());
    words(&on(&[("path", &format!("{}/whole", s.base))]));
    words(&on(&[("path", "@evil.example/x")]));
    assert_eq!(s.log.lock().unwrap().iter().map(|a| a.path.clone()).collect::<Vec<_>>(), ["/whole", "/@evil.example/x"]);
    // answered: asked there without the key
    let g = on(&[("path", "/make"), ("body", "{}"), ("query", "{url}"), ("outputs", "text")]);
    assert_eq!(words(&g), "/status");
    assert!(other.log.lock().unwrap().iter().all(|a| !a.headers.contains_key("authorization")));
    // (nor a host that would lead it elsewhere)
    assert_eq!(made(&on(&[("path", "/x"), ("headers", "Host: evil.example")])).unwrap_err(), "Mine：请求头里不能写 host");
    // (nor another way of saying who asks in place of the key)
    words(&on(&[("path", "/auth"), ("headers", "Authorization: Bearer other")]));
    assert_eq!(s.log.lock().unwrap().last().unwrap().headers["authorization"], "Bearer sk-secret");
}

#[test]
fn another_host_under_a_shared_domain_is_not_the_providers() {
    let g = go_at("https://api.us1.maker.ai/v1", "custom", None, asked(&[], &[], &[]), &folder("kin"));
    let cancel = AtomicBool::new(false);
    let trusts = |base: &str, to: &str| {
        let mut g = go_at(base, "custom", None, asked(&[], &[], &[]), &g.store);
        g.key = None;
        let call = Call { g: &g, cancel: &cancel, files: Mutex::default(), record: PathBuf::new() };
        let mut w = Writer::new(&call, &g.items[0]).unwrap();
        w.answers = vec![json!({"to": to})];
        w.next("{to}").map(|(_, t)| t)
    };
    assert_eq!(trusts("https://api.us1.maker.ai/v1", "https://api.maker.ai/tasks/1"), Ok(true));
    assert_eq!(trusts("https://api.maker.ai", "https://maker.ai.evil.example/tasks/1"), Ok(false));
    assert_eq!(trusts("https://dashscope.aliyuncs.com/api/v1", "https://evil.oss-cn-hangzhou.aliyuncs.com/x"), Ok(false));
    assert_eq!(trusts("https://dashscope.aliyuncs.com/api/v1", "https://dashscope.aliyuncs.com/x"), Ok(true));
    assert!(trusts("https://api.maker.ai", "http://api.other.ai/x").is_err());
    assert!(trusts("https://api.maker.ai", "https://api.maker.ai\\@evil.example/x").is_err());
}

#[test]
fn how_a_key_is_sent_is_the_providers() {
    let s = echo();
    let with = |headers: &str, key: bool| {
        let mut g = go_at(&s.base, "custom", Some(headers), asked(&[("path", "/a?b=1")], &[], &[]), &folder("auth"));
        if !key {
            g.key = None;
        }
        words(&g);
        let log = s.log.lock().unwrap();
        let a = log.last().unwrap();
        (a.path.clone(), a.headers.clone())
    };
    let (path, h) = with("X-Api-Key: {key}; X-App: 7", true);
    assert_eq!((&*path, &*h["x-api-key"], &*h["x-app"], h.contains_key("authorization")), ("/a?b=1", "sk-secret", "7", false));
    assert_eq!(with("?key={key}", true).0, "/a?b=1&key=sk-secret");
    let (_, h) = with("Authorization: Bearer {key}; X-App: 7", false);
    assert!(!h.contains_key("authorization") && h["x-app"] == "7", "no key: what names none is still sent");
    // (one of a known format is asked as that is)
    let g = go_at(&s.base, "openai-compatible", None, asked(&[("path", "/b")], &[], &[]), &folder("auth"));
    words(&g);
    assert_eq!(s.log.lock().unwrap().last().unwrap().headers["authorization"], "Bearer sk-secret");
}

#[test]
fn a_file_goes_on_by_the_address_it_came_from() {
    let s = echo();
    let dir = folder("from");
    let bytes = png(77);
    let url = "https://files.example/a.png";
    note_addresses(&dir, &[Piece { bytes: bytes.clone(), from: Some(url.into()), ..Piece::default() }]);
    let pic = Px::rgba(image::load_from_memory(&bytes).unwrap().to_rgba8());
    let body = [("path", "/x"), ("body", "{\"image_url\": \"{url}\"}")];
    let mut g = go_at(&s.base, "custom", None, asked(&body, &[], &[("image_url", File::Image(pic))]), &dir);
    words(&g);
    assert_eq!(s.log.lock().unwrap().last().unwrap().json()["image_url"], url);
    // (an address typed or wired in its place is the value)
    g.items = vec![asked(&body, &[("image_url", json!("https://my.example/b.png"))], &[])];
    words(&g);
    assert_eq!(s.log.lock().unwrap().last().unwrap().json()["image_url"], "https://my.example/b.png");
    g.items = vec![asked(&body, &[], &[("image_url", File::Image(px()))])];
    assert_eq!(made(&g).unwrap_err(), "Mine：「image_url」要的是网址：接刚由 API 节点做出来的文件，「Mine」没有传文件的地方");
}

#[test]
fn what_is_written_is_read() {
    assert_eq!(header_lines("A: 1; b=2; C-D: x\nE: 3;?key={key}"), ["A: 1; b=2", "C-D: x", "E: 3", "?key={key}"]);
    let parts = |s: &'static str| {
        let l = line(s);
        (l.method, l.path, l.body)
    };
    assert_eq!(parts(" post /a/{id} {\"b\": 1} "), ("POST", "/a/{id}", "{\"b\": 1}"));
    assert_eq!((parts("/a"), parts("getter"), parts("")), (("", "/a", ""), ("", "getter", ""), ("", "", "")));
    assert!(asks("/v1/x") && asks("GET {url}") && asks("https://a.b/c") && !asks("data.*.url") && !asks("{data.url}") && !asks(""));
    for (base, path, full) in [
        ("https://a.b/v1", "/v1/images", "https://a.b/v1/images"),
        ("https://a.b/v1/", "images?x=/v1/", "https://a.b/v1/images?x=/v1/"),
        ("https://a.b/api/v1", "/api/v1/x", "https://a.b/api/v1/x"),
        ("https://a.b/api/v1", "/v1/x", "https://a.b/api/v1/x"),
        ("https://a.b/v1", "/v10/x", "https://a.b/v1/v10/x"),
        ("https://a.b", "/v1/x/", "https://a.b/v1/x/"),
        ("https://a.b/v1", "v1", "https://a.b/v1"),
        ("https://a.b/v1", "", "https://a.b/v1"),
        ("https://a.b/x", "?a=1", "https://a.b/x?a=1"),
    ] {
        assert_eq!(joined(base, path), full);
    }
    assert_eq!((dotted("$.data[0]['a'].b"), dotted("data[*].url"), dotted("a.*.b")), ("data.0.a.b".into(), "data.*.url".into(), "a.*.b".into()));
    assert_eq!((addressed("a b/猫&", true), addressed("https://a.b/c?d=1&e=猫", false)), ("a%20b/%E7%8C%AB%26".into(), "https://a.b/c?d=1&e=%E7%8C%AB".into()));
    use request::name_at;
    assert!(name_at("{\"a\": 1}").is_none() && name_at("{}").is_none() && name_at("{a b}").is_none() && name_at("{a.base64}x") == Some(("a.base64", 10)));
}

#[test]
fn how_far_a_task_is() {
    let of = |v: Value, path: Option<&str>| state(&Reply { status: 200, json: v, ..Reply::default() }, &path.map(str::to_owned).into_iter().collect::<Vec<_>>());
    let going = State::Going(-1.0);
    for (v, path, is) in [
        (json!({"status": "success", "data": {"status": "processing"}}), None, going),
        (json!({"status": "JOB_STATE_SUCCEEDED"}), None, State::Done),
        (json!({"done": true, "response": {}}), None, State::Done),
        (json!({"done": true, "error": {"message": "x"}}), None, State::Failed),
        (json!({"done": false}), None, going),
        (json!({"name": "op"}), None, State::Silent),
        (json!({"status": "TEXT_SUCCESS"}), None, going),
        (json!({"data": {"status": 2, "url": "https://a.b/x.png"}}), None, State::Done),
        (json!({"status": "ok-ish", "url": "https://a.b/x.png"}), Some("url"), State::Done),
        (json!({"status": "queued", "url": "https://a.b/x.png"}), Some("url"), going),
        (json!({"state": "cooking"}), None, going),
        (json!({"status": "Pending", "progress": "50%"}), None, State::Going(0.5)),
        (json!({"data": [{"status": "completed"}, {"status": "failed"}]}), None, State::Failed),
    ] {
        assert_eq!(of(v.clone(), path), is, "{v}");
    }
}

#[test]
fn which_of_an_answers_addresses_are_its_results() {
    let of = |v: Value| spots(&v).into_iter().map(|v| v.as_str().unwrap().to_owned()).collect::<Vec<_>>();
    assert_eq!(of(json!({"model_urls": {"glb": "https://a.b/m.glb?x", "fbx": "https://a.b/m.fbx"}, "thumbnail_url": "https://a.b/t.png"})), ["https://a.b/m.glb?x"]);
    assert_eq!(of(json!({"status_url": "https://a.b/s", "urls": {"get": "https://a.b/g", "cancel": "https://a.b/c"}, "id": "x"})), [""; 0]);
    assert_eq!(of(json!({"output": ["https://a.b/1", "https://a.b/2", "https://a.b/1"]})), ["https://a.b/1", "https://a.b/2"]);
    assert_eq!(of(json!({"video": {"url": "https://a.b/v.mp4"}, "cover_url": "https://a.b/c.jpg"})), ["https://a.b/v.mp4"]);
    assert_eq!(of(json!({"image": "https://a.b/1.png", "text": "see https://a.b"})), ["https://a.b/1.png"]);
}

// ---------------------------------------------------------------- the shape of a request

/// The inputs a body makes, each with the kind of thing it takes.
fn inputs(body: &str) -> Vec<String> {
    let a = request::read("", "", body).unwrap();
    let kind = |k: request::Kind| match k {
        request::Kind::Text { lines: true } => "lines",
        request::Kind::Text { .. } => "text",
        request::Kind::Int => "int",
        request::Kind::Float => "float",
        request::Kind::Seed { .. } => "seed",
        request::Kind::Bool => "bool",
        request::Kind::Wire => "wire",
        request::Kind::File => "file",
    };
    a.inputs.iter().filter(|i| !i.grow).map(|i| format!("{} {}{}", i.name, kind(i.kind), if i.start.is_null() || i.start == "" { String::new() } else { format!(" {}", i.start) })).collect()
}

#[test]
fn each_value_of_a_body_is_an_input_named_by_its_key() {
    let body = r#"{"model": "m-1", "prompt": "a cat", "size": "512x512", "steps": 30, "cfg": 7.5, "hd": true, "seed": 7, "mask": null,
        "input": {"size": 2, "voice": {"id": "v"}}, "image_urls": [""], "tags": ["a", "b"], "points": [[1, 2], [3, 4]]}"#;
    let all = [
        "model text \"m-1\"",
        "prompt lines \"a cat\"",
        "size text \"512x512\"",
        "steps int 30",
        "cfg float 7.5",
        "hd bool true",
        "seed seed 7",
        "mask wire",
        "input.size int 2",
        "id text \"v\"",
        "image_urls1 wire",
        "tags1 text \"a\"",
        "tags2 text \"b\"",
        "points text \"[[1, 2], [3, 4]]\"",
    ];
    assert_eq!(inputs(body), all);
    // what says of which kind an entry of a list is, is none
    let chat = r#"{"messages": [{"role": "system", "content": "be brief"}, {"role": "user", "content": [{"type": "text", "text": "Describe {topic}"}, {"type": "image_url", "image_url": {"url": "data:{mime};base64,{base64}"}}]}], "type": "chat"}"#;
    assert_eq!(inputs(chat), ["content lines \"be brief\"", "topic text", "url file", "type text \"chat\""]);
    // (two of one name: as much of the path as tells them apart)
    assert_eq!(inputs(r#"{"parts": [{"text": "a"}, {"text": "b"}], "a": {"x": 1}, "b": {"x": 2}}"#), ["parts.0.text lines \"a\"", "parts.1.text lines \"b\"", "a.x int 1", "b.x int 2"]);
    // a part of another's file is no input, nor what is in braces and no name
    assert_eq!(inputs(r#"{"data": "{base64}", "mime_type": "{data.mime}", "re": "a{3}b", "json": "{\"a\": {{\"b\"}}}"}"#), ["data file", "re text \"a{3}b\"", "json text \"{\\\"a\\\": {{\\\"b\\\"}}}\""]);
    assert_eq!(inputs("model=m\nn=2\nhd=false\nimage=\nfile={base64}\nsay=to {who}"), ["model text \"m\"", "n int 2", "hd bool false", "image text", "file file", "who text"]);
    assert_eq!(inputs("{audio}"), ["audio file"]);
    let a = request::read("/files/{file_id}/x?v={v}", "X-Who: {who}", "").unwrap();
    assert_eq!(a.inputs.iter().map(|i| i.name.as_str()).collect::<Vec<_>>(), ["file_id", "v", "who"]);
}

#[test]
fn what_an_entry_was_to_hold_goes_with_it() {
    let s = echo();
    let body = r#"{"content": [{"type": "text", "text": "hi"}, {"type": "image_url", "image_url": {"url": "data:{mime};base64,{base64}"}}], "tags": ["a", "b", ""], "none": [], "box": {"x": null}}"#;
    let sent = |wired: &[(&str, Value)]| {
        words(&go_on(&s, "entry", asked(&[("path", "/x"), ("body", body)], wired, &[])));
        s.log.lock().unwrap().last().unwrap().json()
    };
    assert_eq!(sent(&[]), json!({"content": [{"type": "text", "text": "hi"}], "tags": ["a", "b"]}));
    let url = json!("https://a.b/c.png");
    assert_eq!(sent(&[("url", url.clone()), ("tags1", json!("")), ("tags5", json!(3)), ("x", json!(1.5))]), json!({"content": [{"type": "text", "text": "hi"}, {"type": "image_url", "image_url": {"url": url}}], "tags": ["b", 3], "box": {"x": 1.5}}));
}

#[test]
fn results_are_called_as_they_are_written() {
    let of = |s: &str| request::outputs(s).into_iter().map(|o| (o.name, o.at)).collect::<Vec<_>>();
    let is = |v: &[(&str, &str)]| v.iter().map(|(a, b)| ((*a).to_owned(), (*b).to_owned())).collect::<Vec<_>>();
    assert_eq!(of("视频: data.*.url\n\n data[0].cover \nGET {response_url}\nhttps://a.b/x\n字: got {id}"), is(&[("视频", "data.*.url"), ("cover", "data[0].cover"), ("response_url", "GET {response_url}"), ("x", "https://a.b/x"), ("字", "got {id}")]));
    assert_eq!(of("a.url\nb.url\n/files/{id}/content"), is(&[("a.url", "a.url"), ("b.url", "b.url"), ("content", "/files/{id}/content")]));
}

// ---------------------------------------------------------------- what an answer holds

#[test]
fn several_results_each_at_its_place() {
    let s = Server::new(|a, at| match a.path.as_str() {
        "/make" => js(json!({"id": "t1", "data": [{"url": format!("{at}/a.png")}, {"url": format!("{at}/b.png")}], "clip": format!("{at}/c"), "seed": 5, "words": ["x", "y"], "more": null})),
        "/files/t1/content" => (200, "model/gltf-binary", b"glTF....".to_vec()),
        "/c" => (200, "video/mp4", b"\0\0\0\x18ftypisom....".to_vec()),
        "/a.png" => (200, "image/png", png(1)),
        "/b.png" => (200, "image/png", png(2)),
        _ => (404, "text/plain", Vec::new()),
    });
    let of = |outputs: &str| {
        let g = go_on(&s, "several", asked(&[("path", "/make"), ("body", "{}"), ("outputs", outputs)], &[], &[]));
        made(&g).map(|v| v.iter().map(|g| (out_of(g), g.file.extension().unwrap().to_str().unwrap().to_owned())).collect::<Vec<_>>())
    };
    let is = |v: &[(usize, bool, &str)]| Ok(v.iter().map(|(a, b, c)| ((*a, *b), (*c).to_owned())).collect::<Vec<_>>());
    assert_eq!(of("图: data.*.url\nclip\n/files/{id}/content\nseed\nwords"), is(&[(0, false, "png"), (0, false, "png"), (1, false, "mp4"), (2, false, "glb"), (3, true, "txt"), (4, true, "txt"), (4, true, "txt")]));
    // (one that is not there this time leaves the others)
    assert_eq!(of("more.url\nseed"), is(&[(1, true, "txt")]));
    assert!(of("more.url").unwrap_err().starts_with("Mine：它的回答里没有 more.url"));
}

#[test]
fn looking_elsewhere_in_an_answer_does_not_ask_again() {
    let s = Server::new(|a, _| match a.path.as_str() {
        "/make" => js(json!({"id": 7})),
        _ => js(json!({"status": "done", "a": "one", "b": "two"})),
    });
    let mut g = go_on(&s, "elsewhere", asked(&[("path", "/make"), ("body", "{}"), ("query", "/t/{id}"), ("outputs", "a")], &[], &[]));
    assert_eq!(words(&g), "one");
    let look = |g: &mut Go, at: &str| drop(g.items[0].values.insert(OUTPUTS.into(), json!(at)));
    look(&mut g, "b\nwhich: number {id}");
    assert_eq!(words(&g), "two|number 7");
    assert_eq!((s.count("/make"), s.count("/t/7")), (1, 1));
    // (one more of the same, asked for: it is new)
    g.force = true;
    assert_eq!(words(&g), "two|number 7");
    assert_eq!((s.count("/make"), s.count("/t/7")), (2, 2));
}

#[test]
fn what_is_said_beside_a_file_tells_what_it_is() {
    let of = |v: Value| match &v {
        Value::Object(o) => Near::of(&[o]),
        _ => Near::default(),
    };
    let is = |mime: &str, ext: &str, rate: Option<u32>, channels: Option<u16>| Near { mime: mime.into(), ext: ext.into(), rate, channels, ..Near::default() };
    assert_eq!(of(json!({"mimeType": "audio/L16;rate=24000", "data": "x"})), is("audio/L16;rate=24000", "", None, None));
    assert_eq!(of(json!({"output_format": "pcm_s16le", "sample_rate": 44100, "channels": 2})), is("audio/pcm", "pcm", Some(44100), Some(2)));
    assert_eq!(of(json!({"format": "ulaw_8000"})), is("audio/basic", "ulaw", Some(8000), None));
    assert_eq!(of(json!({"format": "mp3_44100_128"})), is("", "mp3", Some(44100), None));
    assert_eq!(of(json!({"encoding": "base64", "type": "image", "response_format": "url"})), Near::default());
    assert_eq!(of(json!({"file_name": "walk.bvh"})).name, "walk.bvh");
    let sound = vec![5u8; 300];
    let (b64, hex): (String, String) = (base64_simd::STANDARD.encode_to_string(&sound), sound.iter().map(|b| format!("{b:02x}")).collect());
    let bvh = "HIERARCHY\nROOT Hips\n{\n  OFFSET 0 0 0\n}\nMOTION\nFrames: 0\nFrame Time: 0.03\n";
    let s = Server::new(move |a, at| match a.path.as_str() {
        "/gemini" => js(json!({"candidates": [{"content": {"parts": [{"inlineData": {"mimeType": "audio/L16;codec=pcm;rate=16000", "data": b64}}]}}]})),
        "/hex" => js(json!({"data": {"audio": hex, "status": 2}, "extra_info": {"audio_format": "pcm", "audio_sample_rate": 32000, "audio_channel": 2}})),
        "/plain" => js(json!({"data": b64, "n": 3})),
        "/named" => js(json!({"url": format!("{at}/file"), "content_type": "model/stl"})),
        "/file" => (200, "application/octet-stream", b"solid of someone's".to_vec()),
        "/motion" => js(json!({"motion": bvh})),
        "/data" => js(json!({"svg": "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg'/%3E"})),
        _ => (404, "text/plain", Vec::new()),
    });
    let at = |path: &str| made(&go_on(&s, "beside", asked(&[("path", path)], &[], &[]))).unwrap().remove(0);
    let wav = at("/gemini");
    assert!(wav.file.ends_with("1.wav") && wav.bytes[24..28] == 16000u32.to_le_bytes() && wav.bytes[44..] == [5; 300]);
    let wav = at("/hex");
    assert!(wav.file.ends_with("1.wav") && wav.bytes[24..28] == 32000u32.to_le_bytes() && wav.bytes[22] == 2);
    assert!(out_of(&at("/plain")).1, "a text no one says is a file stays one");
    assert!(at("/named").file.ends_with("1.stl"));
    assert!(at("/data").file.to_str().unwrap().contains("/1."));
}

#[test]
fn an_answer_that_comes_bit_by_bit() {
    let enc = |b: &[u8]| base64_simd::STANDARD.encode_to_string(b);
    let lines = |v: &[Value]| v.iter().map(|v| format!("data: {v}\n\n")).collect::<String>() + "data: [DONE]\n\n";
    let chat = lines(&["Hel", "lo ", "猫"].map(|t| json!({"choices": [{"delta": {"content": t}}]})));
    let speech = lines(&[json!({"type": "delta", "audio": enc(&[1; 300])}), json!({"type": "delta", "audio": enc(&[2; 300])}), json!({"type": "done", "usage": 3})]);
    let mp3 = lines(&[
        json!({"data": {"audio": enc(b"ID3aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa")}}),
        json!({"data": {"audio": enc(&[0xFF, 0xFB, 1, 1])}}),
        json!({"data": {"audio": enc(&[&b"ID3aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"[..], &[0xFF, 0xFB, 1, 1]].concat())}}),
    ]);
    let (one, two) = (enc(&png(1)), enc(&png(2)));
    let better = lines(&[json!({"type": "partial", "b64_json": one}), json!({"type": "completed", "b64_json": two})]);
    let s = Server::new(move |a, at| match a.path.as_str() {
        "/chat" => (200, "text/event-stream", chat.clone().into()),
        "/speech" => (200, "text/event-stream", speech.clone().into()),
        "/mp3" => (200, "text/event-stream", mp3.clone().into()),
        "/better" => (200, "text/event-stream", better.clone().into()),
        "/lines" => (200, "application/x-ndjson", format!("{}\n{}\n", json!({"response": "a"}), json!({"response": "b", "done": true})).into()),
        "/task" => (200, "text/event-stream", lines_of(&[json!({"progress": 50}), json!({"status": "ok", "images": [format!("{at}/a.png")]})]).into()),
        "/a.png" => (200, "image/png", png(9)),
        "/bad" => (200, "text/event-stream", lines_of(&[json!({"error": {"message": "too long"}})]).into()),
        _ => (404, "text/plain", Vec::new()),
    });
    let at = |path: &str, outputs: &str| go_on(&s, "bits", asked(&[("path", path), ("body", "{\"stream\": true}"), ("outputs", outputs)], &[], &[]));
    assert_eq!(words(&at("/chat", "")), "Hello 猫");
    assert_eq!(words(&at("/chat", "choices.0.delta.content")), "Hello 猫");
    assert_eq!(words(&at("/chat", "*.choices.*.delta.content")), "Hello 猫", "as the panel writes it");
    assert_eq!(words(&at("/lines", "")), "ab");
    let one = |g: Go| made(&g).unwrap().remove(0);
    let wav = one(at("/speech", ""));
    assert!(wav.file.ends_with("1.wav") && wav.bytes.len() == 44 + 600 && wav.bytes[44 + 299..44 + 301] == [1, 2], "{:?}", wav.file);
    assert_eq!(one(at("/speech", "audio")).bytes, wav.bytes);
    assert_eq!(one(at("/mp3", "")).bytes.len(), 54, "said once more at the end: once");
    assert_eq!(&*one(at("/better", "")).bytes, &png(2), "the last of those that are whole");
    assert_eq!(&*one(at("/task", "")).bytes, &png(9));
    assert_eq!(made(&at("/bad", "")).unwrap_err(), "Mine：too long");
}

fn lines_of(v: &[Value]) -> String {
    v.iter().map(|v| format!("data: {v}\n\n")).collect()
}

#[test]
fn an_answer_of_several_parts() {
    let s = Server::new(|_, _| {
        let head = "--edge\r\nContent-Disposition: form-data; name=\"about\"\r\nContent-Type: application/json\r\n\r\n{\"seed\": 4}\r\n--edge\r\nContent-Disposition: attachment; name=\"mesh\"; filename=\"cat.stl\"\r\nContent-Type: application/octet-stream\r\n\r\nsolid x\r\n--edge\r\nContent-Type: image/png\r\n\r\n";
        (200, "multipart/mixed; boundary=edge", [head.as_bytes(), &png(3), b"\r\n--edge--\r\n"].concat())
    });
    let of = |outputs: &str| made(&go_on(&s, "parts", asked(&[("path", "/x"), ("outputs", outputs)], &[], &[]))).unwrap();
    let all = of("");
    assert_eq!(all.iter().map(|g| g.file.file_name().unwrap().to_str().unwrap()).collect::<Vec<_>>(), ["1.stl", "2.png"]);
    assert!(*all[0].bytes == *b"solid x" && *all[1].bytes == png(3));
    let some = of("seed\nmesh");
    assert!(out_of(&some[0]) == (0, true) && *some[0].bytes == *b"4" && out_of(&some[1]) == (1, false) && *some[1].bytes == *b"solid x");
}

#[test]
fn a_file_is_called_as_its_answer_says() {
    assert_eq!(file_name("attachment; filename=\"walk one.bvh\""), "walk one.bvh");
    assert_eq!(file_name("attachment; filename=\"a.bin\"; filename*=UTF-8''%E7%8C%AB.glb"), "猫.glb");
    let s = echo();
    let g = go_on(&s, "said", asked(&[("path", "/x")], &[], &[]));
    let call = Call { g: &g, cancel: &AtomicBool::new(false), files: Mutex::default(), record: PathBuf::new() };
    let long = "QUJD".repeat(5000);
    let r = Reply { status: 200, json: json!({"data": long, "who": "sk-secret", "n": 1}), ..Reply::default() };
    let shown = call.shown(&r);
    assert!(shown["data"].as_str().unwrap().chars().count() < 80 && shown["who"] == "•••" && shown["n"] == 1, "{shown}");
}
