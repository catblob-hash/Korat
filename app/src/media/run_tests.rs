//! The requests of `run` against a small server here: no test asks a real service.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;

use super::*;
use crate::media::catalog;

pub(crate) struct Asked {
    pub method: String,
    pub path: String,
    pub headers: HashMap<String, String>,
    pub body: Vec<u8>,
}

impl Asked {
    pub fn json(&self) -> Value {
        serde_json::from_slice(&self.body).unwrap_or(Value::Null)
    }
    pub fn says(&self, s: &str) -> bool {
        self.body.windows(s.len()).any(|w| w == s.as_bytes())
    }
}

pub(crate) type Answer = (u16, &'static str, Vec<u8>);

pub(crate) struct Server {
    pub base: String,
    pub log: Arc<Mutex<Vec<Asked>>>,
}

impl Server {
    /// Answers with `f(the request, the server's address)` until the test ends.
    pub fn new(f: impl Fn(&Asked, &str) -> Answer + Send + Sync + 'static) -> Server {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", l.local_addr().unwrap());
        let log: Arc<Mutex<Vec<Asked>>> = Arc::default();
        let (to, at, f) = (log.clone(), base.clone(), Arc::new(f));
        std::thread::spawn(move || {
            for s in l.incoming().flatten() {
                let (to, at, f) = (to.clone(), at.clone(), f.clone());
                std::thread::spawn(move || {
                    let mut r = BufReader::new(s.try_clone().unwrap());
                    let mut line = String::new();
                    r.read_line(&mut line).unwrap();
                    let mut first = line.split_whitespace();
                    let (method, path) = (first.next().unwrap_or_default().to_owned(), first.next().unwrap_or_default().to_owned());
                    let mut headers = HashMap::new();
                    loop {
                        let mut h = String::new();
                        r.read_line(&mut h).unwrap();
                        let Some((k, v)) = h.trim_end().split_once(':') else { break };
                        headers.insert(k.to_lowercase(), v.trim().to_owned());
                    }
                    let mut body = Vec::new();
                    if let Some(n) = headers.get("content-length").and_then(|n| n.parse().ok()) {
                        body = vec![0; n];
                        r.read_exact(&mut body).unwrap();
                    }
                    let a = Asked { method, path, headers, body };
                    let (status, kind, out) = f(&a, &at);
                    to.lock().unwrap().push(a);
                    let mut s = s;
                    let _ = write!(s, "HTTP/1.1 {status} X\r\ncontent-type: {kind}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n", out.len());
                    let _ = s.write_all(&out);
                });
            }
        });
        Server { base, log }
    }

    pub fn count(&self, path: &str) -> usize {
        self.log.lock().unwrap().iter().filter(|a| a.path == path).count()
    }
}

pub(crate) fn js(v: Value) -> Answer {
    (200, "application/json", v.to_string().into_bytes())
}

pub(crate) fn png(n: u8) -> Vec<u8> {
    imgops::png_rgba(1, 1, &[n, 0, 0, 255])
}

fn b64(b: &[u8]) -> String {
    base64_simd::STANDARD.encode_to_string(b)
}

fn px() -> Px {
    Px::rgba(image::RgbaImage::from_pixel(2, 2, image::Rgba([9, 8, 7, 255])))
}

/// A provider's options as the catalogue has them.
fn defaults(p: &Provider) -> Map<String, Value> {
    p.options.iter().map(|o| (o.key.clone(), o.def.clone())).collect()
}

/// A model and the way one provider runs it, as the catalogue would have them.
fn go_of(s: &Server, model: Value, provider: Value, item: Item, store: &Path) -> Go {
    let model: &'static Model = Box::leak(Box::new(serde_json::from_value(model).unwrap()));
    let mut p = json!({"id": "t", "name": "Test", "base": s.base, "cred": [{"key": "key", "label": "API Key"}], "auth": {"kind": "header", "name": "Authorization", "value": "Bearer {cred.key}"}});
    p.as_object_mut().unwrap().extend(provider.as_object().unwrap().clone());
    let proto: &'static Provider = Box::leak(Box::new(serde_json::from_value(p).unwrap()));
    let route = &proto.routes[0];
    let via = Via { provider: "t".into(), name: "Test".into(), proto, route, model: route.id.clone(), base: s.base.clone(), tasks: Vec::new(), own: false };
    Go { model, via, key: Some(Key { id: "k".into(), cred: BTreeMap::from([("key".to_owned(), "sk-secret".to_owned())]) }), items: vec![item], opts: defaults(proto), store: store.to_owned(), force: false, said: Default::default() }
}

fn picture_model(inputs: Value) -> Value {
    json!({"key": "m", "title": "M", "out": "image", "zh": "", "en": "", "inputs": inputs, "widgets": [{"key": "prompt", "kind": "text", "lines": true}]})
}

fn item(prompt: &str) -> Item {
    Item { values: BTreeMap::from([("prompt".to_owned(), json!(prompt))]), files: BTreeMap::new() }
}

fn folder(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("korat-media-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    d
}

fn run(g: &Go) -> Result<Vec<Got>, String> {
    go(g, &AtomicBool::new(false), &|_, _| {})
}

fn task_provider() -> Value {
    json!({
        "flows": {"std": {"submit": {"method": "POST"}, "task": "id", "poll": {"method": "GET", "path": "/tasks/{task}", "every": 0.01, "status": "status", "done": ["Ready"], "failed": ["Error"], "progress": "p"},
            "cancel": {"method": "DELETE", "path": "/tasks/{task}"}, "result": [{"path": "out.*.url", "as": "url"}], "error": ["why"]}},
        "as": "base64",
        "routes": [{"model": "m", "id": "m-1", "flow": "std", "path": "/make/{model}", "body": {"prompt": "$prompt", "image": "$image"}}]
    })
}

#[test]
fn a_task_is_sent_followed_fetched_and_never_paid_for_twice() {
    let polls = AtomicUsize::new(0);
    let s = Server::new(move |a, at| match a.path.as_str() {
        "/make/m-1" => js(json!({"id": "t7"})),
        "/tasks/t7" if polls.fetch_add(1, Ordering::SeqCst) % 3 < 2 => js(json!({"status": "working", "p": 40})),
        "/tasks/t7" => js(json!({"status": "READY", "out": [{"url": format!("{at}/a.png")}, {"url": format!("{at}/b.png")}]})),
        "/a.png" => (200, "image/png", png(1)),
        _ => (200, "image/png", png(2)),
    });
    let dir = folder("task");
    let mut it = item("a cat");
    it.files.insert("image".into(), vec![File::Image(px())]);
    let mut g = go_of(&s, picture_model(json!([{"key": "image", "ty": "image"}])), task_provider(), it, &dir);
    let seen = Mutex::new(Vec::new());
    let made = go(&g, &AtomicBool::new(false), &|stage, f| seen.lock().unwrap().push((stage, f))).unwrap();
    assert_eq!(made.iter().map(|m| (*m.bytes).clone()).collect::<Vec<_>>(), [png(1), png(2)]);
    assert!(made[0].file.ends_with("1.png") && made[0].file.exists());
    assert!(seen.lock().unwrap().iter().any(|(s, f)| *s == "running" && (*f - 0.4).abs() < 1e-4));
    {
        let log = s.log.lock().unwrap();
        assert_eq!(log[0].headers["authorization"], "Bearer sk-secret");
        let sent = log[0].json();
        assert_eq!(sent["prompt"], "a cat");
        let back = image::load_from_memory(&base64(sent["image"].as_str().unwrap()).unwrap()).unwrap().to_rgba8();
        assert_eq!(back.get_pixel(1, 1).0, [9, 8, 7, 255]);
        // (the files are not the API's: the key stays home)
        assert!(log.iter().filter(|a| a.path.ends_with(".png")).all(|a| !a.headers.contains_key("authorization")));
    }
    // (the same again: nothing is asked; another key: the same thing, kept)
    g.key = Some(Key { id: "other".into(), ..g.key.clone().unwrap() });
    assert_eq!(run(&g).unwrap().len(), 2);
    assert_eq!(s.count("/make/m-1"), 1);
    // (asked for anew, it is)
    g.force = true;
    run(&g).unwrap();
    assert_eq!(s.count("/make/m-1"), 2);
    g.force = false;
    g.items = vec![item("a dog")];
    run(&g).unwrap();
    assert_eq!(s.count("/make/m-1"), 3);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn a_task_sent_before_the_app_left_is_followed_on() {
    let s = Server::new(|a, at| match a.path.as_str() {
        "/tasks/old" => js(json!({"status": "Ready", "out": [{"url": format!("{at}/a.png")}]})),
        "/make/m-1" => js(json!({"id": "new"})),
        "/tasks/new" => js(json!({"status": "Error", "why": "no such thing"})),
        "/tasks/gone" => js(json!({"status": "Error", "why": "expired"})),
        _ => (200, "image/png", png(1)),
    });
    let dir = folder("resume");
    let g = go_of(&s, picture_model(json!([])), task_provider(), item("x"), &dir);
    let record = dir.join("tasks").join(format!("{}.json", item_hash(&g, &g.items[0])));
    std::fs::create_dir_all(record.parent().unwrap()).unwrap();
    let note = |task: &str, key: &str| std::fs::write(&record, json!({"flow": "std", "at": now(), "key": key, "submit": {"id": task}, "task": task}).to_string()).unwrap();
    note("old", "k");
    assert_eq!(run(&g).unwrap().len(), 1);
    assert_eq!(s.count("/make/m-1"), 0);
    assert!(!record.exists());
    // (one that is gone by now, or another account's, is sent anew)
    let _ = std::fs::remove_dir_all(dir.join(item_hash(&g, &g.items[0])));
    note("gone", "k");
    assert!(run(&g).unwrap_err().contains("no such thing"));
    assert_eq!(s.count("/make/m-1"), 1);
    note("old", "someone-else");
    assert!(run(&g).is_err());
    assert_eq!(s.count("/make/m-1"), 2);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn the_first_variant_that_holds_is_sent_as_a_form_with_its_files() {
    let s = Server::new(|_, _| js(json!({"data": [{"b64_json": b64(&png(3))}]})));
    let dir = folder("form");
    let provider = json!({
        "flows": {"now": {"submit": {}, "result": [{"path": "data.*.b64_json", "as": "base64"}]}}, "as": "file", "mask": "alpha",
        "routes": [{"model": "m", "id": "m-1", "flow": "now", "variants": [
            {"if": "image", "path": "/edits", "form": true, "body": {"model": "{model}", "prompt": "$prompt", "image[]": "$image", "mask": "$mask", "n": 1}},
            {"path": "/generations", "body": {"model": "{model}", "prompt": "$prompt"}}]}]
    });
    let model = picture_model(json!([{"key": "image", "ty": "image", "max": 4}, {"key": "mask", "ty": "mask"}]));
    let mut it = item("red");
    it.files.insert("image".into(), vec![File::Image(px()), File::Image(px())]);
    it.files.insert("mask".into(), vec![File::Mask(Px::gray(image::GrayImage::from_pixel(1, 1, image::Luma([255]))))]);
    let g = go_of(&s, model.clone(), provider.clone(), it, &dir);
    assert_eq!(*run(&g).unwrap()[0].bytes, png(3));
    {
        let log = s.log.lock().unwrap();
        let a = &log[0];
        assert_eq!((a.method.as_str(), a.path.as_str()), ("POST", "/edits"));
        assert!(a.headers["content-type"].starts_with("multipart/form-data; boundary="));
        assert!(a.says("name=\"model\"\r\n\r\nm-1\r\n") && a.says("name=\"n\"\r\n\r\n1\r\n") && a.says("name=\"mask\"; filename=\"mask.png\"\r\ncontent-type: image/png"));
        assert_eq!(String::from_utf8_lossy(&a.body).matches("name=\"image[]\"; filename=\"image.png\"").count(), 2);
    }
    let g = go_of(&s, model, provider, item("red"), &dir);
    run(&g).unwrap();
    assert_eq!(s.log.lock().unwrap()[1].json(), json!({"model": "m-1", "prompt": "red"}));
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn a_file_is_put_up_first_where_only_addresses_are_taken() {
    let s = Server::new(|a, at| match a.path.as_str() {
        "/uploads" => js(json!({"put": format!("{at}/bucket/1"), "get": format!("{at}/files/1")})),
        "/make" => js(json!({"url": format!("data:image/png;base64,{}", b64(&png(4)))})),
        _ => js(json!({})),
    });
    let dir = folder("upload");
    let provider = json!({
        "upload": {"start": {"method": "POST", "path": "/uploads", "body": {"type": "{file.mime}", "size": "$file.size"}}, "send": {"method": "PUT", "path": "{up.put}", "auth": false}, "value": "{up.get}", "headers": {"x-resolve": "on"}},
        "flows": {"now": {"submit": {"path": "/make"}, "result": [{"path": "url", "as": "url"}]}}, "as": "url",
        "routes": [{"model": "m", "id": "m-1", "flow": "now", "body": {"image_url": "$image"}}]
    });
    let mut it = item("");
    it.files.insert("image".into(), vec![File::Image(px())]);
    let g = go_of(&s, picture_model(json!([{"key": "image", "ty": "image"}])), provider, it, &dir);
    assert_eq!(*run(&g).unwrap()[0].bytes, png(4));
    let log = s.log.lock().unwrap();
    assert_eq!(log[0].json()["type"], "image/png");
    assert_eq!((log[1].method.as_str(), log[1].headers["content-type"].as_str()), ("PUT", "image/png"));
    assert!(!log[1].headers.contains_key("authorization") && log[1].body.starts_with(b"\x89PNG") && log[0].json()["size"] == log[1].body.len());
    assert_eq!((log[2].json(), log[2].headers["x-resolve"].as_str()), (json!({"image_url": format!("{}/files/1", s.base)}), "on"));
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn a_form_to_put_a_file_up_with_may_come_as_a_text() {
    let s = Server::new(|a, at| match a.path.as_str() {
        "/init" => js(json!({"up": {"id": "i-1", "url": format!("{at}/bucket"), "fields": "{\"policy\": \"p\", \"key\": \"k/1\"}"}})),
        "/make" => js(json!({"url": format!("data:image/png;base64,{}", b64(&png(4)))})),
        _ => (204, "text/plain", Vec::new()),
    });
    let dir = folder("fields");
    let provider = json!({
        "upload": {"start": {"method": "POST", "path": "/init", "body": {"extension": "png"}}, "send": {"method": "POST", "path": "{up.up.url}", "fields": "up.up.fields", "form": {"file": "$file"}, "auth": false}, "value": "{up.up.id}"},
        "flows": {"now": {"submit": {"path": "/make"}, "result": [{"path": "url", "as": "url"}]}}, "as": "url",
        "routes": [{"model": "m", "id": "m-1", "flow": "now", "body": {"image": "$image", "w": "$image.width"}}]
    });
    let mut it = item("");
    it.files.insert("image".into(), vec![File::Image(px())]);
    let g = go_of(&s, picture_model(json!([{"key": "image", "ty": "image"}])), provider, it, &dir);
    run(&g).unwrap();
    let log = s.log.lock().unwrap();
    assert!(log[1].says("name=\"policy\"\r\n\r\np\r\n") && log[1].says("name=\"key\"\r\n\r\nk/1\r\n") && log[1].says("name=\"file\"; filename=\"image.png\""));
    assert_eq!(log[2].json(), json!({"image": "i-1", "w": px().w}));
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn a_file_may_go_up_inside_a_request() {
    let s = Server::new(|a, _| match a.path.as_str() {
        "/up" => js(json!({"data": [{"mediaUUID": "u-1"}]})),
        _ => js(json!({"url": format!("data:image/png;base64,{}", b64(&png(4)))})),
    });
    let dir = folder("inside");
    let provider = json!({
        "upload": {"send": {"method": "POST", "path": "/up", "body": [{"taskType": "mediaStorage", "media": "{file.data}"}]}, "value": "{sent.data.0.mediaUUID}"},
        "flows": {"now": {"submit": {"path": "/make"}, "result": [{"path": "url", "as": "url"}]}}, "as": "url",
        "routes": [{"model": "m", "id": "m-1", "flow": "now", "body": {"images": [{"$each": "image", "$as": {"id": "$item", "tag": "ref{item.n}"}}]}}]
    });
    let mut it = item("");
    it.files.insert("image".into(), vec![File::Image(px()), File::Image(px())]);
    run(&go_of(&s, picture_model(json!([{"key": "image", "ty": "image", "max": 3}])), provider, it, &dir)).unwrap();
    let log = s.log.lock().unwrap();
    assert!(log[0].json()[0]["media"].as_str().unwrap().starts_with("data:image/png;base64,iVBOR"));
    assert_eq!(log.last().unwrap().json(), json!({"images": [{"id": "u-1", "tag": "ref1"}, {"id": "u-1", "tag": "ref2"}]}));
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn what_is_wired_for_nothing_is_said_and_nothing_is_sent() {
    let s = Server::new(|_, _| js(json!({"data": [{"b64_json": b64(&png(3))}]})));
    let dir = folder("idle");
    let provider = json!({
        "flows": {"now": {"submit": {"path": "/make"}, "result": [{"path": "data.*.b64_json", "as": "base64"}]}}, "as": "data",
        "routes": [{"model": "m", "id": "m-1", "flow": "now", "body": {"prompt": "$prompt", "image": "$image.0", "mask": {"$if": "image", "$value": "$mask"}}}]
    });
    let model = picture_model(json!([{"key": "image", "ty": "image", "max": 4}, {"key": "mask", "ty": "mask"}]));
    let mask = || vec![File::Mask(Px::gray(image::GrayImage::from_pixel(1, 1, image::Luma([255]))))];
    let mut it = item("red");
    it.files.insert("mask".into(), mask());
    let e = run(&go_of(&s, model.clone(), provider.clone(), it, &dir)).unwrap_err();
    assert!(e.contains("用不上「遮罩」"), "{e}");
    assert!(s.log.lock().unwrap().is_empty());
    let mut it = item("red");
    it.files.insert("image".into(), vec![File::Image(px())]);
    it.files.insert("mask".into(), mask());
    run(&go_of(&s, model, provider, it, &dir)).unwrap();
    assert!(s.log.lock().unwrap()[0].says("\"mask\":\"data:image/png"));
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn the_types_a_service_takes_are_found_by_input_then_by_kind() {
    let video = File::Path("a.mov".into(), 1);
    let sound = File::Path("a.flac".into(), 1);
    let m = Some(json!({"audio": ["audio/mpeg", "audio/wav"], "extend": "video/mp4", "*": "image/jpeg"}));
    assert_eq!(wants(&m, "voice", &sound), Some(vec!["audio/mpeg", "audio/wav"]));
    assert_eq!(wants(&m, "extend", &video), Some(vec!["video/mp4"]));
    assert_eq!(wants(&m, "video", &video), Some(vec!["image/jpeg"]));
    assert_eq!(wants(&None, "video", &video), None);
    // (one that is taken goes as it is: no ffmpeg needed)
    let dir = folder("types");
    std::fs::create_dir_all(&dir).unwrap();
    let wav = dir.join("a.wav");
    std::fs::write(&wav, pcm_wav(&[1, 0, 2, 0], 8000, 1)).unwrap();
    let r = ready(&File::Path(wav, 1), "voice", &["audio/mpeg", "audio/wav"], "white", None).unwrap();
    assert_eq!((r.mime, r.name.as_str()), ("audio/wav", "voice.wav"));
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn what_goes_wrong_is_said_without_the_key() {
    let n = AtomicUsize::new(0);
    let s = Server::new(move |a, _| match a.path.as_str() {
        // (too many: asked again; about money: not)
        "/busy" if n.fetch_add(1, Ordering::SeqCst) == 0 => (429, "application/json", b"{\"error\": {\"message\": \"slow down\"}}".to_vec()),
        "/busy" => js(json!({"images": [b64(&png(5))]})),
        "/poor" => (429, "application/json", b"{\"error\": {\"message\": \"quota used up\"}}".to_vec()),
        "/denied" => (401, "application/json", b"{\"detail\": \"bad key sk-secret\"}".to_vec()),
        "/soft" => js(json!({"code": 7, "msg": "not like this"})),
        _ => js(json!({"images": []})),
    });
    let dir = folder("wrong");
    let at = |path: &str| {
        let provider = json!({"flows": {"now": {"submit": {"path": path, "ok": if path == "/soft" { json!({"path": "code", "is": [0]}) } else { Value::Null }}, "result": [{"path": "images", "as": "base64"}]}}, "routes": [{"model": "m", "id": "m", "flow": "now", "body": {"p": "$prompt"}}]});
        run(&go_of(&s, picture_model(json!([])), provider, item(path), &dir))
    };
    assert_eq!(*at("/busy").unwrap()[0].bytes, png(5));
    assert_eq!(s.count("/busy"), 2);
    assert!(at("/poor").unwrap_err().contains("quota used up"));
    assert_eq!(s.count("/poor"), 1);
    let denied = at("/denied").unwrap_err();
    assert!(denied.contains("密钥不对") && denied.contains("•••") && !denied.contains("sk-secret"), "{denied}");
    assert!(at("/soft").unwrap_err().contains("not like this"));
    assert!(at("/none").unwrap_err().contains("没给出结果"));
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn a_host_of_a_part_of_the_key_and_its_region_is_written_only_whole() {
    let s = Server::new(|_, _| js(json!({})));
    let dir = folder("workspace");
    let provider = json!({"vars": {"region": "cn-beijing"}, "cred": [{"key": "key", "label": "API Key"}, {"key": "workspace", "label": "业务空间 ID", "optional": true, "plain": true}],
        "flows": {"now": {"submit": {"path": "https://{cred.workspace}.{var.region}.maas.aliyuncs.com/v1/make"}, "result": [{"path": "images", "as": "base64"}]}}, "routes": [{"model": "m", "id": "m", "flow": "now", "body": {"p": "$prompt"}}]});
    let mut g = go_of(&s, picture_model(json!([])), provider, item("a"), &dir);
    assert_eq!(run(&g).unwrap_err(), "Test：先在密钥里填「业务空间 ID」");
    // (what is typed stays a part of the host: the key never goes elsewhere)
    g.key.as_mut().unwrap().cred.insert("workspace".into(), "evil.example/x?".into());
    assert!(run(&g).unwrap_err().contains("不是能放进地址的样子"));
    assert_eq!(s.count("/v1/make"), 0);
    // (the region is the key's)
    let p = catalog::provider("dashscope").unwrap();
    let at = |base: &str| {
        let mut n = Names::default();
        n.set("cred", json!({"workspace": "ws1"}));
        n.set("var", json!(p.vars_at(base)));
        write(&p.flows["workspace"].submit.path, &n).unwrap()
    };
    assert_eq!(at(&p.base), "https://ws1.cn-beijing.maas.aliyuncs.com/api/v1/services/aigc/video-generation/video-synthesis");
    let hosts: Vec<String> = p.regions.iter().map(|r| at(&r.base)).collect();
    assert!(hosts[1].starts_with("https://ws1.ap-southeast-1.maas.") && hosts[2].starts_with("https://ws1.us-east-1.maas.") && hosts[3].starts_with("https://ws1.cn-hongkong.maas."));
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn events_are_read_as_one_answer_and_raw_samples_become_a_wav() {
    let s = Server::new(|a, _| match a.path.as_str() {
        "/sse" => (200, "text/event-stream", format!("event: a\ndata: {{\"type\": \"start\"}}\n\nevent: b\ndata: {{\"audio\": \"{}\"}}\n\ndata: {{\"audio\": \"{}\"}}\n\ndata: [DONE]\n\n", b64(&[1, 2]), b64(&[3, 4])).into_bytes()),
        _ => (200, "audio/pcm", vec![5, 6, 7, 8]),
    });
    let dir = folder("sound");
    let model = json!({"key": "m", "title": "M", "out": "audio", "zh": "", "en": "", "widgets": [{"key": "text", "kind": "text"}]});
    let at = |path: &str, stream: &str, take: Value| {
        let provider = json!({"flows": {"now": {"submit": {"path": path, "stream": stream}, "result": [take]}}, "routes": [{"model": "m", "id": "m", "flow": "now", "body": {"t": path}}]});
        let mut g = go_of(&s, model.clone(), provider, item(path), &dir);
        g.items[0].values = BTreeMap::from([("text".to_owned(), json!(path))]);
        run(&g).unwrap().remove(0)
    };
    let a = at("/sse", "sse", json!({"path": "events.*.audio", "as": "base64", "pcm": 24000}));
    assert!(a.file.ends_with("1.wav") && a.bytes.starts_with(b"RIFF") && a.bytes.ends_with(&[1, 2, 3, 4]) && a.bytes.len() == 48);
    assert_eq!(u32::from_le_bytes(a.bytes[24..28].try_into().unwrap()), 24000);
    let b = at("/raw", "", json!({"as": "binary", "pcm": 16000}));
    assert!(b.bytes.ends_with(&[5, 6, 7, 8]));
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn stopped_means_the_service_is_told_and_nothing_is_kept() {
    let s = Server::new(|a, _| match a.path.as_str() {
        "/make/m-1" => js(json!({"id": "t1"})),
        _ => js(json!({"status": "working"})),
    });
    let dir = folder("stop");
    let g = go_of(&s, picture_model(json!([])), task_provider(), item("x"), &dir);
    let cancel = AtomicBool::new(false);
    let r = std::thread::scope(|t| {
        t.spawn(|| {
            while s.count("/tasks/t1") < 2 {
                std::thread::sleep(Duration::from_millis(5));
            }
            cancel.store(true, Ordering::SeqCst);
        });
        go(&g, &cancel, &|_, _| {})
    });
    assert_eq!(r.unwrap_err(), CANCELLED);
    assert!(s.log.lock().unwrap().iter().any(|a| a.method == "DELETE" && a.path == "/tasks/t1"));
    assert!(std::fs::read_dir(dir.join("tasks")).unwrap().next().is_none());
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn the_store_lets_the_oldest_go() {
    let dir = folder("prune");
    for (i, name) in ["a", "b", "c"].iter().enumerate() {
        let m: Model = serde_json::from_value(json!({"key": "m", "title": "M", "out": "audio", "zh": "", "en": "", "widgets": []})).unwrap();
        keep(&dir.join(name), &m, vec![Piece { bytes: vec![0; 1000], ..Piece::default() }]).unwrap();
        let t = SystemTime::now() - Duration::from_secs(1000 - i as u64 * 100);
        std::fs::File::open(dir.join(name).join("made.json")).unwrap().set_modified(t).unwrap();
    }
    prune(&dir, 2100);
    assert!(!dir.join("a").exists() && dir.join("b").exists() && kept(&dir.join("c")).is_some());
    let _ = std::fs::remove_dir_all(dir);
}

/// An archive of files, as services pack a model with its pictures.
fn zipped(files: &[(&str, &[u8])]) -> Vec<u8> {
    let mut z = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
    for (name, b) in files {
        z.start_file(*name, zip::write::SimpleFileOptions::default()).unwrap();
        z.write_all(b).unwrap();
    }
    z.finish().unwrap().into_inner()
}

/// A triangle, as a file a program here can read.
const OBJ: &str = "mtllib m.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n";

fn with_file(prompt: &str, input: &str, path: &Path, bytes: &[u8]) -> Item {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, bytes).unwrap();
    let mut it = item(prompt);
    it.files.insert(input.into(), vec![File::Path(path.to_owned(), imgops::hash64(bytes))]);
    it
}

#[test]
fn a_3d_task_gives_each_of_its_outputs() {
    let s = Server::new(|a, at| match a.path.as_str() {
        "/make" => js(json!({"id": 5, "keys": ["k1", "k2"]})),
        "/tasks/5" => js(json!({"jobs": [{"status": "Done"}, {"status": "done"}], "files": [
            {"type": "GLB", "url": format!("{at}/f/m.glb?sign=1")}, {"type": "OBJ", "url": format!("{at}/f/m.zip")}, {"type": "IMAGE", "url": format!("{at}/f/atlas.png")}], "bones": 7})),
        "/f/m.glb?sign=1" => (200, "application/octet-stream", b"glTF-model".to_vec()),
        "/f/m.zip" => (200, "application/zip", zipped(&[("out/m.mtl", b"newmtl a"), ("out/m.obj", OBJ.as_bytes()), ("../up.txt", b"no")])),
        _ => (200, "image/png", png(3)),
    });
    let model = json!({"key": "m", "title": "M", "out": "mesh", "zh": "", "en": "", "more": [{"key": "atlas", "ty": "image", "name": "图", "en": "picture"}, {"key": "rig", "ty": "text", "name": "骨架", "en": "rig"}, {"key": "walk", "ty": "mesh", "name": "走路", "en": "walk"}],
        "widgets": [{"key": "prompt", "kind": "text", "lines": true}, {"key": "format", "kind": "choice", "of": ["glb", "obj"], "def": "glb"}]});
    let provider = json!({
        "flows": {"std": {"submit": {"method": "POST", "path": "/make"}, "task": "id", "poll": {"method": "GET", "path": "/tasks/{task}", "every": 0.01, "status": "jobs.*.status", "done": ["done"], "failed": ["failed"]},
            "result": [{"path": "files.?type={format}.url", "as": "zip"}, {"path": "files.?type=image.url", "as": "url", "to": "atlas"}, {"path": "bones", "as": "text", "to": "rig"}, {"path": "walk.url", "as": "url", "to": "walk"}]}},
        "routes": [{"model": "m", "id": "m", "flow": "std", "body": {"prompt": "$prompt"}}]
    });
    let dir = folder("mesh");
    for (format, name, bytes) in [("glb", "1.glb", &b"glTF-model"[..]), ("obj", "1/out/m.obj", OBJ.as_bytes())] {
        let mut it = item("a chair");
        it.values.insert("format".into(), json!(format));
        let g = go_of(&s, model.clone(), provider.clone(), it, &dir);
        for _ in 0..2 {
            // (the second time from the disk)
            let made = run(&g).unwrap();
            assert_eq!(made.iter().map(|g| g.out).collect::<Vec<_>>(), [0, 1, 2], "what is not there carries nothing");
            assert!(made[0].file.ends_with(name) && *made[0].bytes == bytes, "{:?}", made[0].file);
            assert_eq!((made[1].bytes.as_slice(), made[2].bytes.as_slice()), (png(3).as_slice(), &b"7"[..]));
        }
    }
    assert_eq!(s.count("/make"), 2);
    // (an .obj has its materials beside it; nothing gets out of its folder)
    let folder = std::fs::read_dir(&dir).unwrap().flatten().map(|e| e.path().join("1/out/m.mtl")).find(|p| p.exists());
    assert_eq!(std::fs::read(folder.unwrap()).unwrap(), b"newmtl a");
    assert!(!dir.join("up.txt").exists() && !std::env::temp_dir().join("up.txt").exists());
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn a_transcript_comes_with_its_subtitles() {
    let s = Server::new(|a, _| match a.path.as_str() {
        "/hear" => js(json!({"text": "Hi there. Bye.", "words": [{"w": "Hi", "s": 0, "e": 400}, {"w": "there.", "s": 400, "e": 900}, {"w": "Bye.", "s": 2000, "e": 2500}]})),
        _ => (404, "text/plain", Vec::new()),
    });
    let model = json!({"key": "m", "title": "M", "out": "text", "zh": "", "en": "", "inputs": [{"key": "audio", "ty": "audio", "required": true}], "widgets": [],
        "more": [{"key": "srt", "ty": "file", "name": "字幕", "en": "subtitles"}, {"key": "json", "ty": "file", "name": "逐词", "en": "words"}]});
    let provider = json!({
        "flows": {"std": {"submit": {"method": "POST", "path": "/hear", "form": true}, "result": [{"path": "text", "as": "text"},
            {"path": "words.*", "as": "srt", "to": "srt", "cue": {"text": "w", "start": "s", "end": "e", "per": 1000, "words": true}}, {"path": "words", "as": "json", "to": "json"}]}},
        "as": "file",
        "routes": [{"model": "m", "id": "hear-1", "flow": "std", "body": {"model": "{model}", "file": "$audio"}}]
    });
    let dir = folder("hear");
    let g = go_of(&s, model, provider, with_file("", "audio", &dir.join("in/a.mp3"), b"ID3sound"), &dir);
    let made = run(&g).unwrap();
    assert_eq!(made.iter().map(|g| g.file.extension().unwrap().to_str().unwrap()).collect::<Vec<_>>(), ["txt", "srt", "json"]);
    assert_eq!(*made[0].bytes, b"Hi there. Bye.");
    assert_eq!(String::from_utf8_lossy(&made[1].bytes), "1\n00:00:00,000 --> 00:00:00,900\nHi there.\n\n2\n00:00:02,000 --> 00:00:02,500\nBye.\n\n");
    assert_eq!(serde_json::from_slice::<Value>(&made[2].bytes).unwrap()[2]["w"], "Bye.");
    let log = s.log.lock().unwrap();
    assert!(log[0].says("filename=\"audio.mp3\"\r\ncontent-type: audio/mpeg\r\n\r\nID3sound"));
    drop(log);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn a_document_is_put_up_read_and_each_output_asked_for() {
    let s = Server::new(|a, at| match a.path.as_str() {
        "/files" => js(json!({"id": "file-9"})),
        "/read" => js(json!({"id": "j"})),
        "/jobs/j" => js(json!({"status": "ok", "pages": [{"md": "# One"}, {"md": "Two"}]})),
        "/jobs/j/html" => js(json!({"html": "<p>One</p>"})),
        "/jobs/j/pdf" => (404, "text/plain", at.as_bytes().to_vec()),
        _ => (500, "text/plain", Vec::new()),
    });
    let more = |k: &str| json!({"key": k, "ty": "file", "name": k, "en": k});
    let model = json!({"key": "m", "title": "M", "out": "text", "zh": "", "en": "", "inputs": [{"key": "file", "ty": "file", "required": true}], "widgets": [], "more": [more("html"), more("pdf")]});
    let provider = json!({
        "upload": {"send": {"method": "POST", "path": "/files", "form": {"purpose": "ocr", "file": "$file"}}, "value": "{sent.id}"},
        "flows": {"std": {"submit": {"method": "POST", "path": "/read"}, "task": "id", "poll": {"method": "GET", "path": "/jobs/{task}", "every": 0.01, "status": "status", "done": ["ok"]},
            "result": [{"path": "pages.*.md", "as": "text", "join": "\n\n"}, {"get": "/jobs/{task}/html", "path": "html", "as": "text", "to": "html", "ext": "html"}, {"get": "/jobs/{task}/pdf", "as": "binary", "to": "pdf"}]}},
        "as": "url",
        "routes": [{"model": "m", "id": "ocr", "flow": "std", "body": {"file": "$file"}, "mime": {"file": [".pdf", ".docx"]}}]
    });
    let dir = folder("doc");
    let g = go_of(&s, model.clone(), provider.clone(), with_file("", "file", &dir.join("in/a.PDF"), b"%PDF-1.7"), &dir);
    let made = run(&g).unwrap();
    assert_eq!(made.iter().map(|g| (g.out, String::from_utf8_lossy(&g.bytes).into_owned())).collect::<Vec<_>>(), [(0, "# One\n\nTwo".into()), (1, "<p>One</p>".into())]);
    assert!(made[1].file.to_string_lossy().ends_with("2-html.html"));
    let log = s.log.lock().unwrap();
    assert!(log[0].says("name=\"purpose\"\r\n\r\nocr\r\n") && log[0].says("content-type: application/pdf\r\n\r\n%PDF-1.7"));
    assert_eq!(log[1].json(), json!({"file": "file-9"}));
    drop(log);
    // (what it does not read is said here, and nothing is sent)
    let before = s.log.lock().unwrap().len();
    let g = go_of(&s, model, provider, with_file("", "file", &dir.join("in/a.xyz"), b"what"), &dir);
    assert!(run(&g).unwrap_err().contains("它不收 .xyz，只收 .pdf .docx"));
    assert_eq!(s.log.lock().unwrap().len(), before);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn a_mesh_goes_as_the_service_takes_it() {
    let s = Server::new(|a, at| match a.path.as_str() {
        "/make" => js(json!({"url": format!("{at}/f/m.glb")})),
        _ => (200, "application/octet-stream", b"glTF-model".to_vec()),
    });
    let model = json!({"key": "m", "title": "M", "out": "mesh", "zh": "", "en": "", "inputs": [{"key": "mesh", "ty": "mesh"}], "widgets": []});
    let provider = |how: &str, types: Value| {
        json!({
            "flows": {"std": {"submit": {"method": "POST", "path": "/make"}, "result": [{"path": "url", "as": "url"}]}},
            "routes": [{"model": "m", "id": "m", "flow": "std", "body": {"mesh": "$mesh"}, "as": how, "mime": {"mesh": types}}]
        })
    };
    let dir = folder("mesh-in");
    // (one it takes goes as it is; another is made a GLB)
    let glb = go_of(&s, model.clone(), provider("base64", json!([".glb"])), with_file("", "mesh", &dir.join("in/a.glb"), b"glTF-mine"), &dir);
    run(&glb).unwrap();
    assert_eq!(s.log.lock().unwrap()[0].json()["mesh"], b64(b"glTF-mine"));
    let obj = go_of(&s, model.clone(), provider("base64", json!([".glb"])), with_file("", "mesh", &dir.join("in/a.obj"), OBJ.as_bytes()), &dir);
    run(&obj).unwrap();
    let sent = base64(s.log.lock().unwrap().iter().rfind(|a| a.path == "/make").unwrap().json()["mesh"].as_str().unwrap()).unwrap();
    assert!(sent.starts_with(b"glTF"));
    // (a service that takes only addresses: none for a file of this disk)
    let own = go_of(&s, model.clone(), provider("address", json!([".glb"])), with_file("", "mesh", &dir.join("in/own.glb"), b"glTF-own"), &dir);
    assert!(run(&own).unwrap_err().contains("它只收网址"));
    // (that of one a service made: only of those that came over https)
    note_addresses(&dir, &[Piece { bytes: b"glTF-made".to_vec(), from: Some("https://x.test/made.glb".into()), ..Piece::default() }]);
    let made = go_of(&s, model, provider("address", json!([".glb"])), with_file("", "mesh", &dir.join("in/b.glb"), b"glTF-made"), &dir);
    run(&made).unwrap();
    assert_eq!(s.log.lock().unwrap().iter().rfind(|a| a.path == "/make").unwrap().json()["mesh"], "https://x.test/made.glb");
    let _ = std::fs::remove_dir_all(dir);
}

/// One model of a kind, asked of a small provider.
fn made_of(out: &str, more: Value, inputs: Value) -> Value {
    json!({"key": "m", "title": "M", "out": out, "zh": "", "en": "", "more": more, "inputs": inputs, "widgets": [{"key": "prompt", "kind": "text", "lines": true}]})
}

#[test]
fn a_task_named_only_in_a_header_is_followed_and_may_fail_by_a_field() {
    let s = Server::new(|a, _| match a.path.as_str() {
        "/read" => (202, "text/plain\r\noperation-location: https://x.test/results/j-9?v=1", Vec::new()),
        "/results/j-9" => js(json!({"over": true, "text": "# Read"})),
        "/bad" => (202, "text/plain\r\nlocation: /results/j-1", Vec::new()),
        "/results/j-1" => js(json!({"over": true, "error": {"message": "too many pages"}})),
        _ => (500, "text/plain", Vec::new()),
    });
    let provider = |path: &str| {
        json!({
            "auth": {"kind": "basic", "value": "me:{cred.key}"},
            "flows": {"std": {"submit": {"method": "POST", "path": path, "raw": true}, "task": "@id", "poll": {"method": "GET", "path": "/results/{task}", "every": 0.01, "done_if": "over", "failed_if": "error"},
                "result": [{"path": "text", "as": "text"}]}},
            "as": "file",
            "routes": [{"model": "m", "id": "m", "flow": "std", "body": "$file"}]
        })
    };
    let model = made_of("text", json!([]), json!([{"key": "file", "ty": "file", "required": true}]));
    let dir = folder("header");
    let it = || with_file("", "file", &dir.join("in/a.pdf"), b"%PDF-1.7 raw");
    let made = run(&go_of(&s, model.clone(), provider("/read"), it(), &dir)).unwrap();
    assert_eq!(*made[0].bytes, b"# Read");
    {
        // (the body is the file, with its own type and nothing around it)
        let log = s.log.lock().unwrap();
        assert_eq!((log[0].body.as_slice(), log[0].headers["content-type"].as_str()), (&b"%PDF-1.7 raw"[..], "application/pdf"));
        assert_eq!(log[0].headers["authorization"], format!("Basic {}", b64(b"me:sk-secret")));
    }
    assert!(run(&go_of(&s, model, provider("/bad"), it(), &dir.join("bad"))).unwrap_err().contains("too many pages"));
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn a_web_form_and_an_address_without_its_signature() {
    let s = Server::new(|a, at| match a.path.as_str() {
        "/sign" => js(json!({"to": format!("{at}/put/a.mp3?signature=xyz")})),
        "/make" => js(json!({"id": "7"})),
        "/ask" => js(json!({"state": "ok"})),
        p if p.starts_with("/put/") => (200, "text/plain", Vec::new()),
        _ => (500, "text/plain", Vec::new()),
    });
    let provider = json!({
        "upload": {"start": {"method": "POST", "path": "/sign"}, "send": {"method": "PUT", "path": "{up.to}", "auth": false, "headers": {"content-type": ""}}, "value": "{up.to}", "bare": true},
        "flows": {"std": {"submit": {"method": "POST", "path": "/make", "form": "url"}, "task": "id", "poll": {"method": "POST", "path": "/ask", "form": "url", "body": {"task_id": "{task}"}, "every": 0.01, "status": "state", "done": ["ok"]},
            "result": [{"path": "state", "as": "text"}]}},
        "as": "url",
        "routes": [{"model": "m", "id": "m", "flow": "std", "body": {"words": "$prompt", "at": "$audio", "more": {"a": 1}}}]
    });
    let dir = folder("webform");
    let it = with_file("a & b=c 喵", "audio", &dir.join("in/a.mp3"), b"ID3");
    run(&go_of(&s, made_of("text", json!([]), json!([{"key": "audio", "ty": "audio"}])), provider, it, &dir)).unwrap();
    let log = s.log.lock().unwrap();
    let put = log.iter().find(|a| a.path.starts_with("/put/")).unwrap();
    assert!(put.path.ends_with("?signature=xyz") && !put.headers.contains_key("content-type") && !put.headers.contains_key("authorization"));
    let sent = log.iter().find(|a| a.path == "/make").unwrap();
    assert_eq!(sent.headers["content-type"], "application/x-www-form-urlencoded");
    assert!(sent.says("words=a%20%26%20b%3Dc%20%E5%96%B5") || sent.says("words=a+%26+b%3Dc+%E5%96%B5"), "{}", String::from_utf8_lossy(&sent.body));
    assert!(sent.says("a.mp3") && !sent.says("signature") && sent.says("%7B%22a%22%3A1%7D"));
    assert!(log.iter().find(|a| a.path == "/ask").unwrap().says("task_id=7"));
    drop(log);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn a_table_goes_as_numbers_and_sounds_come_out_of_an_archive() {
    let s = Server::new(|a, _| match a.path.as_str() {
        "/forecast" => js(json!({"mean": [4.0]})),
        _ => (200, "application/zip", zipped(&[("song/drums.wav", b"RIFFdrums"), ("song/bass.wav", b"RIFFbass"), ("song/notes.txt", b"n")])),
    });
    let dir = folder("table");
    let flow = |path: &str, take: Value| json!({"std": {"submit": {"method": "POST", "path": path}, "result": [take]}});
    let provider = json!({"flows": flow("/forecast", json!({"path": "mean", "as": "json"})), "as": "table",
        "routes": [{"model": "m", "id": "m", "flow": "std", "body": {"y": "$file.numbers", "x": "$file.columns.temp", "n": "$file.count"}}]});
    let it = with_file("", "file", &dir.join("in/a.csv"), b"day,temp,y\n2026-01-01,20,1\n2026-01-02,21.5,2\n");
    run(&go_of(&s, made_of("file", json!([]), json!([{"key": "file", "ty": "file"}])), provider, it, &dir)).unwrap();
    assert_eq!(s.log.lock().unwrap()[0].json(), json!({"y": [1, 2], "x": [20, 21.5], "n": 2}));
    // (every sound of an archive is a result, not the first alone)
    let provider = json!({"flows": flow("/stems", json!({"as": "zip"})), "routes": [{"model": "m", "id": "m", "flow": "std", "body": {"prompt": "$prompt"}}]});
    let made = run(&go_of(&s, made_of("audio", json!([]), json!([])), provider, item("split"), &dir)).unwrap();
    let mut all: Vec<_> = made.iter().map(|g| String::from_utf8_lossy(&g.bytes).into_owned()).collect();
    all.sort();
    assert_eq!(all, ["RIFFbass", "RIFFdrums"]);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn a_step_after_a_task_may_be_a_task_too() {
    let s = Server::new(|a, _| match (a.method.as_str(), a.path.as_str()) {
        ("POST", "/token") => js(json!({"data": {"accessToken": "tok"}})),
        ("POST", "/one") => js(json!({"id": "a"})),
        ("GET", "/ops/a") => js(json!({"done": true, "frames": [1, 2]})),
        ("POST", "/two") => js(json!({"id": "b"})),
        ("GET", "/ops/b") => js(json!({"done": true, "splat": b64(b"ply\nx")})),
        _ => (500, "text/plain", Vec::new()),
    });
    let poll = json!({"method": "GET", "path": "/ops/{task}", "every": 0.01, "done_if": "done"});
    let provider = json!({
        "auth": {"kind": "oauth", "url": format!("{}/token", s.base), "basic": "me:{cred.key}", "token": "data.accessToken"},
        "flows": {"std": {"submit": {"method": "POST", "path": "/one"}, "task": "id", "poll": poll, "fetch": {"method": "POST", "path": "/two", "body": {"frames": "$poll.frames"}, "task": "id", "poll": poll}, "result": [{"path": "splat", "as": "base64"}]}},
        "routes": [{"model": "m", "id": "m", "flow": "std", "body": {"prompt": "$prompt"}}]
    });
    let model = json!({"key": "m", "title": "M", "out": "splat", "zh": "", "en": "", "widgets": [{"key": "prompt", "kind": "text"}]});
    let dir = folder("steps");
    let g = go_of(&s, model, provider, item("a park"), &dir);
    let made = run(&g).unwrap();
    assert!(made[0].file.to_string_lossy().ends_with(".ply"));
    let log = s.log.lock().unwrap();
    assert_eq!(log[0].headers["authorization"], format!("Basic {}", b64(b"me:sk-secret")));
    assert_eq!(log.iter().find(|a| a.path == "/two").unwrap().json(), json!({"frames": [1, 2]}));
    assert!(log.iter().skip(1).all(|a| a.headers["authorization"] == "Bearer tok"));
    drop(log);
    // (left while the second was under way: the first is not asked for again)
    let name = item_hash(&g, &g.items[0]);
    std::fs::remove_dir_all(dir.join(&name)).unwrap();
    std::fs::write(dir.join("tasks").join(format!("{name}.json")), json!({"flow": "std", "at": now(), "key": "k", "submit": {"id": "a"}, "task": "b", "step": 1}).to_string()).unwrap();
    run(&g).unwrap();
    assert_eq!((s.count("/one"), s.count("/two"), s.count("/ops/b")), (1, 1, 2));
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn addresses_of_one_owner() {
    assert!(kin("https://api.us1.bfl.ai/x", "https://api.bfl.ai"));
    assert!(kin("http://127.0.0.1:80/x", "http://127.0.0.1:80/v1"));
    assert!(!kin("http://127.0.0.2:80/x", "http://127.0.0.1:80/v1"));
    assert!(!kin("https://evil.ai/x", "https://api.bfl.ai"));
    assert!(!kin("https://evil.com.cn/x", "https://good.com.cn"));
}

#[test]
fn float_samples_go_as_whole_ones() {
    let float = {
        let mut b = pcm_wav(&[0.5f32, -2.0].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(), 48000, 1);
        (b[20], b[34]) = (3, 32);
        b
    };
    let whole = whole_samples(float);
    assert_eq!((&whole[..4], whole[20], whole[34], whole.len()), (&b"RIFF"[..], 1, 16, 48));
    assert_eq!([i16::from_le_bytes([whole[44], whole[45]]), i16::from_le_bytes([whole[46], whole[47]])], [16384, -32767]);
    // (one of whole samples already, or anything else, as it is)
    assert_eq!(whole_samples(whole.clone()), whole);
    assert_eq!(whole_samples(b"RIFFxx".to_vec()), b"RIFFxx");
}

#[test]
fn a_token_is_asked_for_once_and_its_file_goes_where_its_kind_does() {
    let s = Server::new(|a, at| match a.path.as_str() {
        "/token" => js(json!({"access_token": "tok", "expires_in": 3600})),
        "/pictures" => js(json!({"url": format!("{at}/p")})),
        _ => js(json!({"images": [b64(&png(6))]})),
    });
    let dir = folder("token");
    let provider = json!({
        "auth": {"kind": "oauth", "url": format!("{}/token", s.base), "form": {"grant_type": "client_credentials", "client_secret": "{cred.key}"}}, "headers": {"x-api-key": "{cred.key}"},
        "uploads": {"image": {"send": {"method": "POST", "path": "/pictures", "form": {"what": "{file.input}", "file": "$file"}}, "value": "{sent.url}"}},
        "flows": {"now": {"submit": {"path": "/make"}, "result": [{"path": "images", "as": "base64"}]}}, "as": "url",
        "routes": [{"model": "m", "id": "m-1", "flow": "now", "body": {"image": "$image", "w": "$image.width", "type": "{image.mime}"}}]
    });
    let mut it = item("");
    it.files.insert("image".into(), vec![File::Image(px())]);
    let g = go_of(&s, picture_model(json!([{"key": "image", "ty": "image"}])), provider, it, &dir);
    assert_eq!(*run(&g).unwrap()[0].bytes, png(6));
    assert_eq!(s.count("/token"), 1);
    let log = s.log.lock().unwrap();
    assert!(log[0].says("grant_type=client_credentials&client_secret=sk-secret") || log[0].says("client_secret=sk-secret&grant_type=client_credentials"));
    assert!(log[1].says("name=\"what\"\r\n\r\nimage\r\n"));
    assert_eq!((log[2].headers["authorization"].as_str(), log[2].headers["x-api-key"].as_str()), ("Bearer tok", "sk-secret"));
    assert_eq!(log[2].json(), json!({"image": format!("{}/p", s.base), "w": 2, "type": "image/png"}));
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn values_go_as_the_api_takes_them() {
    let w = |v: Value| -> Widget { serde_json::from_value(v).unwrap() };
    let c = w(json!({"key": "seconds", "kind": "choice", "of": [null, "auto", 5, 10], "def": null}));
    assert_eq!(typed(&c, Some(&json!("5"))), Some(json!(5)));
    assert_eq!(typed(&c, Some(&json!("auto"))), Some(json!("auto")));
    assert_eq!((typed(&c, Some(&json!("默认"))), typed(&c, None), typed(&c, Some(&json!("7")))), (None, None, None));
    let i = w(json!({"key": "width", "kind": "int", "min": 0, "max": 4096, "def": 0, "omit": 0}));
    assert_eq!((typed(&i, Some(&json!(0.0))), typed(&i, Some(&json!(1024.0)))), (None, Some(json!(1024))));
    let s = w(json!({"key": "seed", "kind": "seed", "max": 100}));
    assert_eq!(typed(&s, Some(&json!(7.0))), Some(json!(7)));
}

/// Every route of the catalogue, with everything wired and set and with nothing but what it must have, makes a request
/// whose address is whole.
#[test]
fn every_route_makes_a_request() {
    let mut wrong = Vec::new();
    for p in &catalog::catalog().providers {
        let cred: Map<String, Value> = p.cred.iter().map(|c| (c.key.clone(), json!("x"))).collect();
        for r in p.routes.iter().filter(|r| r.model != "*") {
            let m = catalog::model(&r.model).unwrap();
            let has = |k: &String| !r.lacks.contains(k);
            for full in [true, false] {
                let mut n = Names::default();
                for (k, v) in [("cred", json!(cred)), ("opt", json!(defaults(p))), ("var", json!(p.vars_at(&p.base))), ("model", json!("m")), ("uuid", json!("u")), ("now", json!(1))] {
                    n.set(k, v);
                }
                for w in m.widgets.iter().filter(|w| has(&w.key)) {
                    let set = if w.kind == Wk::Text && (full || w.required) { Some(json!("1")) } else { None };
                    if let Some(v) = super::super::fits(r, w, typed(w, set.as_ref())) {
                        n.plain.insert(w.key.clone(), catalog::choice_text(&v));
                        n.set(&w.key, v);
                    }
                }
                for i in m.inputs.iter().filter(|i| has(&i.key) && (full || i.required)) {
                    n.set(&i.key, if i.max > 1 { json!(["f"]) } else { json!("f") });
                    n.set(&format!("{}.ext", i.key), json!("x"));
                }
                // (what its rules refuse is never asked)
                if !full && r.rules.iter().any(|x| x.when.is_empty() && !x.needs.is_empty() && !x.needs.iter().any(|k| n.holds(k))) {
                    continue;
                }
                // (no request for what is wired: the node says so, as a service would)
                let Some(a) = r.asks().into_iter().find(|a| n.all_hold(a.when)) else {
                    if full {
                        wrong.push(format!("{}: {}: no request with everything wired", p.id, r.model));
                    }
                    continue;
                };
                let path = if a.path.is_empty() { &p.flows[a.flow].submit.path } else { a.path };
                if write(path, &n).is_none() {
                    wrong.push(format!("{}: {}: the address {path:?} lacks something (full: {full})", p.id, r.model));
                }
                // (with nothing filled in a node says so)
                if full && !a.body.is_null() && fill(a.body, &n).is_none() {
                    wrong.push(format!("{}: {}: an empty request", p.id, r.model));
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

#[test]
fn a_provider_that_only_edits_says_what_to_wire() {
    let s = Server::new(|_, _| js(json!({"data": b64(&png(7))})));
    let provider = json!({
        "flows": {"std": {"submit": {"method": "POST", "path": "/edit"}, "result": [{"path": "data", "as": "base64"}]}},
        "routes": [{"model": "m", "id": "m", "flow": "std", "variants": [{"if": ["image"], "body": {"prompt": "$prompt", "image": "$image"}}]}],
    });
    let mut item = Item::default();
    item.values.insert("prompt".into(), json!("a"));
    let g = go_of(&s, picture_model(json!([{"key": "image", "ty": "image"}])), provider, item, &folder("wanting"));
    let e = go(&g, &AtomicBool::new(false), &|_, _| {}).unwrap_err();
    assert!(e.contains("Test 上要接「"), "{e}");
    assert_eq!(s.count("/edit"), 0);
}

#[test]
fn what_a_provider_wants_together_is_said_before_anything_is_sent() {
    let s = Server::new(|_, _| js(json!({"data": b64(&png(7))})));
    let provider = json!({
        "flows": {"std": {"submit": {"method": "POST", "path": "/make"}, "result": [{"path": "data", "as": "base64"}]}},
        "routes": [{"model": "m", "id": "m", "flow": "std", "body": {"prompt": "$prompt", "a": "$first", "b": "$last"}, "rules": [
            {"if": "last", "needs": "first"},
            {"needs": ["prompt", "words"]},
            {"if": ["first", "!last"], "of": {"size": ["1k", "2k"]}, "range": {"seconds": [1, 10]}},
        ]}],
    });
    let model = json!({"key": "m", "title": "M", "out": "image", "zh": "", "en": "",
        "inputs": [{"key": "first", "ty": "image", "name": "首帧", "en": "First frame"}, {"key": "last", "ty": "image", "name": "尾帧", "en": "Last frame"}],
        "widgets": [{"key": "prompt", "kind": "text", "lines": true}, {"key": "words", "kind": "text", "name": "歌词", "en": "Lyrics"},
            {"key": "size", "kind": "choice", "of": ["1k", "2k", "4k"], "def": "1k"}, {"key": "seconds", "kind": "int", "min": 1, "max": 20, "def": 5}]});
    let g = go_of(&s, model, provider, Item::default(), &folder("rules"));
    let says = |files: &[&str], values: Value| {
        let mut i = Item { values: values.as_object().unwrap().clone().into_iter().collect(), ..Item::default() };
        for f in files {
            i.files.insert((*f).to_owned(), vec![File::Path(PathBuf::from("x.png"), 1)]);
        }
        crate::media::broken(&g.via, g.model, &i)
    };
    assert_eq!(says(&[], json!({"prompt": "a", "size": "4k", "seconds": 20})), None);
    assert_eq!(says(&["last"], json!({"prompt": "a"})).unwrap(), "Test 上要接「首帧」");
    let e = says(&[], json!({"size": "1k"})).unwrap();
    assert!(e.starts_with("Test 上要填「") && e.ends_with("」或「歌词」"), "{e}");
    assert_eq!(says(&["first"], json!({"prompt": "a", "size": "4k", "seconds": 5})).unwrap(), "这样用，Test 的「size」只能是 1k / 2k".replace("size", g.model.widgets[2].label().0));
    let e = says(&["first"], json!({"prompt": "a", "size": "2k", "seconds": 11})).unwrap();
    assert!(e.ends_with("只能是 1–10"), "{e}");
    // (with the other frame the rule is not about it)
    assert_eq!(says(&["first", "last"], json!({"prompt": "a", "size": "4k", "seconds": 11})), None);
    assert_eq!(says(&["first"], json!({"prompt": "a", "size": "2k", "seconds": 10})), None);
}

#[test]
fn a_relay_is_asked_for_its_list_and_nothing_public_gets_the_key() {
    use crate::media::{Own, reach};
    let s = Server::new(|a, _| match a.path.as_str() {
        "/v1/models" => js(json!({"data": [{"id": "flux-2-pro", "supported_endpoint_types": ["flux"]}, {"id": "gpt-image-2", "supported_endpoint_types": ["image-generation"]}]})),
        "/api/pricing" => js(json!({"supported_endpoint": {"flux": {"path": "/bfl/v1/flux-2-pro", "method": "POST"}}})),
        _ => (404, "text/html", b"<html>".to_vec()),
    });
    // (a page of its console typed as its address: the usual places are tried, and the right one said)
    let mut o = Own { base: format!("{}/console", s.base), ..Own::default() };
    let a = reach::ask(&o, "made-up").unwrap();
    assert_eq!(a.list.len(), 2);
    assert_eq!(a.moved, Some((format!("{}/console", s.base), format!("{}/v1", s.base))));
    o.base = s.base.clone();
    let a = reach::ask(&o, "made-up").unwrap();
    assert!(a.moved.is_none());
    assert_eq!(a.paths["flux"], format!("{}/bfl/v1/flux-2-pro", s.base));
    let found = reach::recognise(&o, &a.list, &a.paths);
    let said: Vec<(&str, &str, String)> = found.models.iter().map(|m| (m.key.as_str(), m.protocol.as_str(), m.base.clone())).collect();
    assert_eq!(said, [("flux-2-pro", "bfl", format!("{}/bfl", s.base)), ("gpt-image-2", "", String::new())]);
    // (an address that only answers as another format asks is of that format)
    let gemini = Server::new(|a, _| match a.path.as_str() {
        p if p.starts_with("/v1beta/models") => js(json!({"models": [{"name": "models/gemini-3-pro"}]})),
        _ => (404, "text/html", b"<html>".to_vec()),
    });
    let there = Own { base: gemini.base.clone(), ..Own::default() };
    assert_eq!(reach::identify(&there, "made-up").map(|(format, a)| (format, a.list.len())), Ok(("gemini-compatible".to_owned(), 0)));
    assert_eq!(reach::identify(&o, "made-up").map(|(format, a)| (format, a.list.len())), Ok((crate::media::COMMON.to_owned(), 2)));
    let nothing = Server::new(|_, _| (404, "text/html", b"<html>".to_vec()));
    assert!(reach::identify(&Own { base: nothing.base.clone(), ..Own::default() }, "").is_err());
    for a in s.log.lock().unwrap().iter() {
        let key = a.headers.get("authorization");
        assert_eq!(key.is_some(), a.path != "/api/pricing", "{}", a.path);
    }
}

#[test]
fn a_provider_with_a_name_for_each_use_is_asked_for_the_one_at_hand() {
    let s = Server::new(|_, _| js(json!({"data": b64(&png(7))})));
    let provider = json!({
        "flows": {"std": {"submit": {"method": "POST", "path": "/make"}, "result": [{"path": "data", "as": "base64"}]}},
        "routes": [{"model": "m", "id": "m", "flow": "std", "body": {"model": "$model", "prompt": "$prompt", "image": "$image"}}],
    });
    let mut g = go_of(&s, picture_model(json!([{"key": "image", "ty": "image"}])), provider, item("a"), &folder("uses"));
    let task = |when: &[&str], id: &str| crate::media::Task { when: when.iter().map(|w| (*w).to_owned()).collect(), id: id.into() };
    g.via.tasks = vec![task(&["image"], "m-edit"), task(&[], "m-new")];
    run(&g).unwrap();
    g.items[0].files.insert("image".into(), vec![File::Image(px())]);
    run(&g).unwrap();
    let said: Vec<String> = s.log.lock().unwrap().iter().map(|a| a.json()["model"].as_str().unwrap().to_owned()).collect();
    assert_eq!(said, ["m-new", "m-edit"]);
    // (it has none for this: said, and nothing sent)
    g.via.tasks.remove(1);
    g.items = vec![item("b")];
    assert!(run(&g).unwrap_err().contains("没有能用的"));
    assert_eq!(s.count("/make"), 2);
}

#[test]
fn a_tasks_number_is_found_wherever_its_endpoint_puts_it() {
    for at in ["id", "made"] {
        let s = Server::new(move |r, base| match r.path.as_str() {
            "/make" => js(if at == "id" { json!({"id": "t1"}) } else { json!({"made": {"id": "t1"}}) }),
            "/tasks/t1" => js(json!({"status": "Ready", "url": format!("{base}/p.png")})),
            _ => (200, "image/png", png(7)),
        });
        let provider = json!({
            "flows": {"std": {"submit": {"method": "POST", "path": "/make"}, "task": ["id", "made.id"],
                "poll": {"method": "GET", "path": "/tasks/{task}", "every": 0.01, "status": "status", "done": ["Ready"], "failed": []}, "result": [{"path": "url", "as": "url"}]}},
            "routes": [{"model": "m", "id": "m", "flow": "std", "body": {"prompt": "$prompt"}}],
        });
        let g = go_of(&s, picture_model(json!([])), provider, item("a"), &folder(&format!("number-{at}")));
        assert_eq!(run(&g).unwrap().len(), 1, "{at}");
    }
}

#[test]
fn what_is_set_for_a_provider_goes_with_its_requests() {
    let s = Server::new(|_, _| js(json!({"data": b64(&png(7))})));
    let dir = folder("options");
    let provider = json!({
        "headers": {"X-Mark": {"$if": "!opt.watermark", "$value": "0"}, "X-Keep": {"$if": "!opt.history", "$value": "0"}},
        "options": [{"key": "watermark", "kind": "toggle", "def": true, "changes": true}, {"key": "history", "kind": "toggle", "def": true, "name": "留存", "en": "keep"}],
        "flows": {"std": {"submit": {"method": "POST", "path": "/make"}, "result": [{"path": "data", "as": "base64"}]}},
        "routes": [{"model": "m", "id": "m", "flow": "std", "body": {"prompt": "$prompt", "mark": "$opt.watermark"}}],
    });
    let mut item = Item::default();
    item.values.insert("prompt".into(), json!("a"));
    let mut g = go_of(&s, picture_model(json!([])), provider, item, &dir);
    let run = |g: &Go| go(g, &AtomicBool::new(false), &|_, _| {}).unwrap();
    run(&g);
    {
        let log = s.log.lock().unwrap();
        assert!(!log[0].headers.contains_key("x-mark") && !log[0].headers.contains_key("x-keep") && log[0].says("\"mark\":true"));
    }
    // (it changes what is made: made anew)
    g.opts.insert("watermark".into(), json!(false));
    run(&g);
    {
        let log = s.log.lock().unwrap();
        assert_eq!(log.len(), 2);
        assert!(log[1].headers["x-mark"] == "0" && log[1].says("\"mark\":false"));
    }
    // (this one does not)
    g.opts.insert("history".into(), json!(false));
    run(&g);
    assert_eq!(s.count("/make"), 2);
    g.force = true;
    run(&g);
    assert_eq!(s.log.lock().unwrap()[2].headers["x-keep"], "0");
}

#[test]
fn every_option_of_a_provider_changes_a_request() {
    // (everything its requests are written from, with the options as given; what a node sets is there by its name)
    let written = |p: &'static Provider, opts: &Map<String, Value>| {
        let mut out = Vec::new();
        for r in &p.routes {
            let mut n = Names::default();
            n.set("opt", json!(opts));
            out.push(r.asks().iter().position(|a| a.when.iter().filter(|c| c.contains("opt.")).all(|c| n.holds(c))).map(Value::from).unwrap_or_default());
            for a in r.asks() {
                let flow = &p.flows[a.flow].submit;
                for h in [&p.headers, &flow.headers, a.headers[0], a.headers[1]] {
                    out.extend(h.values().filter_map(|v| fill(v, &n)));
                }
                out.extend(fill(a.body, &n));
            }
        }
        out
    };
    for p in &catalog::catalog().providers {
        let plain = defaults(p);
        let before = written(p, &plain);
        for o in &p.options {
            let others: Vec<Value> = if o.kind == Wk::Toggle { vec![json!(o.def != json!(true))] } else { o.of.iter().filter(|v| **v != o.def).cloned().collect() };
            for v in others {
                let mut now = plain.clone();
                now.insert(o.key.clone(), v.clone());
                assert!(written(p, &now) != before, "{}: {} = {v} changes nothing", p.id, o.key);
            }
        }
    }
}

#[test]
#[ignore = "lists what is wired that a request has no use for"]
fn wired_for_nothing() {
    for p in &catalog::catalog().providers {
        for r in p.routes.iter().filter(|r| r.model != "*") {
            let m = catalog::model(&r.model).unwrap();
            let has = |k: &String| !r.lacks.contains(k);
            let ins: Vec<_> = m.inputs.iter().filter(|i| has(&i.key)).collect();
            let mut said = BTreeSet::new();
            for (x, a) in ins.iter().enumerate() {
                for b in &ins[x..] {
                    let mut n = Names::default();
                    n.set("opt", json!(defaults(p)));
                    for w in m.widgets.iter().filter(|w| has(&w.key)) {
                        let set = if w.kind == Wk::Text { Some(json!("1")) } else { None };
                        if let Some(v) = super::super::fits(r, w, typed(w, set.as_ref())) {
                            n.plain.insert(w.key.clone(), catalog::choice_text(&v));
                            n.set(&w.key, v);
                        }
                    }
                    for i in ins.iter().filter(|i| i.required || i.key == a.key || i.key == b.key) {
                        n.set(&i.key, if i.max > 1 { json!(["there"]) } else { json!("there") });
                    }
                    let wired: Vec<&str> = ins.iter().filter(|i| n.vals.contains_key(&i.key)).map(|i| i.key.as_str()).collect();
                    let Some(ask) = r.asks().into_iter().find(|a| n.all_hold(a.when)) else {
                        if x == 0 || a.key == b.key {
                            said.insert(format!("{wired:?}: no request"));
                        }
                        continue;
                    };
                    for k in &wired {
                        if idle(r, &p.flows, &ask, &n, k) && (a.key == b.key || !said.iter().any(|s: &String| s.starts_with(&format!("[\"{k}\"]")))) {
                            said.insert(format!("{wired:?}: {k} for nothing"));
                        }
                    }
                }
            }
            for s in said {
                println!("IDLE {} {} {s}", p.id, r.model);
            }
        }
    }
}
