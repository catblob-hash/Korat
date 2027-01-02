use super::*;
use crate::graph::{self, Op, needs};
use std::time::Instant;

#[path = "../../../backend/src/store/get/served.rs"]
mod served;

fn app(name: &str) -> App {
    let dir = std::env::temp_dir().join(format!("korat-store-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    App::new(dir, Arc::new(|| {}))
}

#[test]
fn a_cached_official_wordmark_is_replaced_only_for_its_verified_release() {
    let mut index: Value = serde_json::from_str(include_str!("../../../plugins/catalog.json")).unwrap();
    let picture = index["plugins"].as_array_mut().unwrap().iter_mut().find(|p| p["name"] == "picture-and-video-model-executor").unwrap();
    let expected = media(picture);
    picture["sha256"] = picture["versions"][0]["sha256"].clone();
    picture["readme_sha256"] = json!("b".repeat(64));
    picture["preview"] = json!({
        "platform":"github", "repo":picture["project"]["repo"], "version":picture["versions"][0]["version"],
        "wordmark":true, "sha256":"74b47d3f74349dd7d725e0274b844171a48dee93ebc2f4089e8fada97550e248"
    });
    let preview = |p: &Value| offers(&json!({"plugins":[p]})).pop().unwrap().media;
    assert_eq!(preview(picture), expected);
    picture["preview_unavailable"] = true.into();
    assert_eq!(preview(picture).preview, Preview::Unavailable);
    picture["preview_unavailable"] = false.into();
    picture["sha256"] = json!("a".repeat(64));
    assert_eq!(preview(picture).preview, Preview::Unavailable);
}

#[test]
fn artwork_only_uses_pinned_readme_images_and_owner_avatars() {
    let id = "a".repeat(64);
    let dark = "b".repeat(64);
    for row in [json!({}), json!({"preview_unavailable":true}), json!({"preview":{"source":"og:image","sha256":id}}),
                json!({"preview":{"source":"readme","sha256":id,"path":"preview.png"}}),
                json!({"preview":{"source":"owner","sha256":id,"platform":"github","repo":"a/../b"}})] {
        assert_eq!(media(&row).preview, Preview::Unavailable);
    }
    assert_eq!(media(&json!({"preview":{"source":"readme","sha256":id,"dark_sha256":dark}})).preview,
        Preview::Readme { image: id.clone(), dark: Some(dark) });
    assert_eq!(media(&json!({"preview":{"source":"owner","sha256":id,"repo":"user/demo","platform":"github",
        "version":"1.2.0","stars":0}})).preview, Preview::Owner {
        avatar: id, repo: "user/demo".into(), platform: "github".into(), version: "1.2.0".into(), stars: Some(0), forks: None,
    });
}

#[cfg(feature = "web")]
#[test]
fn browser_cannot_open_the_plugin_store() {
    let mut app = app("browser");
    app.demo = true;
    open(&mut app, 1);
    assert!(app.store.shelf.is_none() && app.dialog != Some(Dialog::Plugins));
}

fn index() -> Value {
    json!({"plugins": [
        {"name": "a", "title": "甲", "words": {"en": {"甲": "Alpha"}}, "author": "Korat", "official": true, "version": "1.10.0", "sites": ["https://a.com/x"], "hashes": ["a9", "a10"]},
        {"name": "b", "title": "乙", "author": "Korat", "official": true, "version": "1.0.0", "sites": [], "hashes": ["b1"]},
        {"name": "c", "title": "丙", "author": "somebody", "version": "1.0.0", "sites": [], "hashes": ["c1"]},
        {"name": "d", "title": "丁", "author": "somebody", "needs": 9, "sites": [], "hashes": ["d1"]},
    ]})
}

/// The manager's list: what is there first, each with the one thing to do; official is a file the index has, not one that is called as an official one is.
#[test]
fn each_plugin_has_one_thing_to_do() {
    let list = json!({"plugins": [{"name": "a", "file": "a.wasm", "version": "1.9.0", "enabled": true, "module": "a9"}, {"name": "b", "file": "my_b.wasm", "version": "7.0.0", "enabled": false, "module": "mine"}, {"name": "own", "file": "own.wasm", "version": "1", "enabled": true, "module": "z"}],
        "wrong": [{"file": "x.wasm", "why": "no plugin"}]});
    let s = Shelf { installed: Some(installed(&list)), offers: Some(offers(&index())), ..Shelf::default() };
    let all: Vec<_> = s.lines("").iter().map(|l| (l.called().to_owned(), l.does(), l.official, l.here, l.newer.clone())).collect();
    assert_eq!(all, [
        ("a".into(), Some("update"), true, true, Some("1.10.0".into())),
        // (named as an official one, and another file)
        ("b".into(), Some("enable"), false, true, None),
        ("own".into(), Some("disable"), false, true, None),
        ("x.wasm".into(), None, false, true, None),
        ("c".into(), Some("install"), false, false, None),
    ]);
    let found = |w: &str| s.lines(w).iter().map(|l| l.called().to_owned()).collect::<Vec<_>>();
    assert_eq!((found("somebody"), found("own"), found("nothing")), (vec!["c".to_owned()], vec!["own".to_owned()], vec![]));
    // (before the index is there: what lies in the folder)
    let s = Shelf { offers: None, ..s };
    assert_eq!(s.lines("").iter().map(Line::does).collect::<Vec<_>>(), [Some("disable"), Some("enable"), Some("disable"), None]);
}

/// What the backend says of its tasks and what was asked for since come together; an end is told once.
#[test]
fn a_task_asked_for_is_not_lost() {
    let mut app = app("tasks");
    app.demo = true;
    let t = |id: u64, name: &str, state: &str| json!({"id": id, "what": "install", "name": name, "state": state});
    shelf_with(&mut app, 1, &json!({"plugins": []}), &index());
    app.store.shelf.as_mut().unwrap().busy = vec!["a".into(), "c".into()];
    begun(&mut app, Task::of(&t(5, "a", "queued")));
    begun(&mut app, Task::of(&t(6, "c", "queued")));
    // (told as it was before the second)
    told(&mut app, vec![Task::of(&t(5, "a", "running"))], None);
    let now = |app: &App| app.store.tasks.iter().map(|t| (t.id, t.state.clone())).collect::<Vec<_>>();
    assert_eq!((now(&app), app.store.mine.clone()), (vec![(5, "running".into()), (6, "queued".into())], vec![5, 6]));
    told(&mut app, vec![Task::of(&t(5, "a", "done")), Task::of(&t(6, "c", "failed"))], None);
    assert!(app.store.mine.is_empty() && app.store.shelf.as_ref().unwrap().busy.is_empty());
    assert_eq!(crate::ui::el::toast_words().len(), 1);
    told(&mut app, vec![Task::of(&t(5, "a", "done")), Task::of(&t(6, "c", "failed"))], None);
    assert_eq!(crate::ui::el::toast_words().len(), 1);
    let _ = std::fs::remove_dir_all(&app.data_dir);
}

/// What a plugin had on this computer goes with it, and nothing else, whatever a backend calls it.
#[test]
fn a_removed_plugin_leaves_nothing() {
    let mut app = app("removed");
    let id = crate::instances::add(&mut app, "a".into(), ConnSettings { mode: crate::conn::Mode::Ssh, host: "h".into(), name: "a".into(), ..ConnSettings::default() });
    let dir = crate::plugins::folder(&app, id);
    for d in ["film/kept", "other"] {
        std::fs::create_dir_all(dir.join(d)).unwrap();
    }
    for name in ["", "..", "../plugins", "film/kept", "film.wasm", "film"] {
        removed(&app, id, name);
    }
    assert!(!dir.join("film").exists() && dir.join("other").is_dir());
    let _ = std::fs::remove_dir_all(&app.data_dir);
}

/// Each thing a workflow needs has the button that fits it.
#[test]
fn what_is_missing_says_how_it_comes() {
    let mut app = app("how");
    app.demo = true;
    crate::demo::load(&mut app, "missing").unwrap();
    let w = app.store.wanted.clone().unwrap();
    assert!(w.missing_plugins);
    assert_eq!(app.dialog, Some(Dialog::Missing));
    let of = |app: &App| w.models.iter().map(|m| (m.name.clone(), how_model(app, m))).collect::<Vec<_>>();
    let name = |s: &str| s.to_owned();
    // (one the catalogue knows and Korat does not hold is named, like one nobody knows)
    assert_eq!(of(&app), [(name("qwen_image_2.1_bf16.safetensors"), How::Can("下载")), (name("qwen3vl_8b_bf16.safetensors"), How::Can("下载")), (name("ideogram_4.6_int8_convrot.safetensors"), How::Named), (name("somebody_s_merge_v3.safetensors"), How::Named)]);
    assert!(!w.models[2].sha256.is_empty() && w.models[3].sha256.is_empty() && held(&app, &w.models[0]).unwrap().noncommercial);
    tasks_with(&mut app, &json!([{"id": 1, "what": "model", "name": "qwen_image_2.1_bf16.safetensors", "state": "running", "got": 1, "bytes": 4}, {"id": 2, "what": "model", "name": "qwen3vl_8b_bf16.safetensors", "state": "failed", "error": "HTTP 500"}]));
    assert_eq!((of(&app)[0].1.clone(), of(&app)[1].1.clone(), downloads(&app).count()), (How::Comes(0.25, Some(1)), How::Can("下载"), 2));
    app.conn.models = json!({"diffusion_models": [{"name": "x/qwen_image_2.1_bf16.safetensors"}]}).into();
    assert_eq!(of(&app)[0].1, How::Here);
    let _ = std::fs::remove_dir_all(&app.data_dir);
}

/// A node its plugin does not have: with a newer version of the plugin about, that is offered; else the node says it, and no window comes.
#[test]
fn a_plugin_that_is_here_is_not_missing() {
    let mut app = app("here");
    app.demo = true;
    let mut all = crate::demo::library(false);
    all["plugins"] = json!([{"name": "a", "version": "1.9.0"}]);
    all["id"] = json!("a-library-with-one");
    library::activate(library::read(&all).unwrap());
    let op = library::missing_op("a.new", &["x".to_owned()], &[]);
    app.graph.add(op, 0.0, 0.0);
    assert_eq!((graph::def(op).lost, graph::def(Op::named("b.x")).lost), (Some("服务端没有这个节点"), Some("缺少插件 b")));
    let list = json!({"plugins": [{"name": "a", "version": "1.9.0", "enabled": true}]});
    show_with(&mut app, &list, &json!({"plugins": [{"name": "a", "version": "1.9.0"}]}), &Value::Null);
    assert!(app.store.wanted.is_none() && app.dialog.is_none());
    show_with(&mut app, &list, &index(), &Value::Null);
    assert!(app.store.wanted.is_none());
    assert_eq!(app.dialog, Some(Dialog::Plugins));
    let s = app.store.shelf.as_ref().unwrap();
    assert_eq!(s.page, Page::Missing);
    assert!(s.browse(&app).iter().any(|l| l.missing && l.called() == "a" && l.does() == Some("update")));
    let _ = std::fs::remove_dir_all(&app.data_dir);
}

/// Nodes that were Korat's own and are a plugin's now keep their names: a workflow with one, from whatever time, says which plugin it needs where the backend has not got it.
#[test]
fn a_node_that_moved_into_a_plugin_is_missed_by_it() {
    let mut app = app("moved");
    let whole = crate::demo::library(true);
    let id = "language-model-executor";
    assert_eq!(whole["moved"]["text-gen"], id);
    let mut all = whole.clone();
    all["nodes"].as_array_mut().unwrap().retain(|n| whole["moved"][n["key"].as_str().unwrap()].is_null());
    all["id"] = json!("a-library-without-language");
    library::activate(library::read(&all).unwrap());
    let op = library::missing_op("text-gen", &["prompt".to_owned()], &[]);
    app.graph.add(op, 0.0, 0.0);
    assert_eq!((graph::def(op).lost, graph::needs::missing(&app).plugins), (Some("缺少插件 language-model-executor"), vec![(id.to_owned(), String::new())]));
    // (it is there, and of a plugin that is: nothing is missed)
    let mut all = whole;
    all["plugins"] = json!([{"name": id, "version": "1.0.0"}]);
    all["id"] = json!("a-library-with-language");
    library::activate(library::read(&all).unwrap());
    app.graph.nodes.clear();
    app.graph.add(Op::named("text-gen"), 0.0, 0.0);
    assert!(graph::needs::missing(&app).is_empty());
    let _ = std::fs::remove_dir_all(&app.data_dir);
}

fn until(app: &mut App, what: &str, is: impl Fn(&App) -> bool) {
    let t0 = Instant::now();
    while !is(app) {
        app.tick();
        each_frame(app);
        graph::refresh_families(app);
        assert!(t0.elapsed() < Duration::from_secs(40), "{what}: {:?} {:?} {:?}", app.conn.link, app.store.tasks, crate::ui::el::toast_words());
        std::thread::sleep(Duration::from_millis(20));
    }
}

fn film() -> (Vec<u8>, String) {
    let b = include_bytes!("../../../plugins/examples/film-grain/film_grain.wasm").to_vec();
    let id = korat_plugin_host::id_of(&b);
    (b, id)
}

fn workflow(app: &App, nodes: Value) -> std::path::PathBuf {
    let p = app.data_dir.join("theirs.json");
    std::fs::create_dir_all(&app.data_dir).unwrap();
    std::fs::write(&p, json!({"version": 13, "nodes": nodes, "wires": []}).to_string()).unwrap();
    p
}

/// A workflow is opened whose plugin is not there. Without a server, it is
/// installed from the window, and its node works in the workflow that is open. Then the manager: off, on, removed, and the same while the instance is closed.
#[test]
#[cfg(not(feature = "web"))]
#[ignore = "sets the process-wide KORAT_PLUGINS_INDEX; run in isolation"]
fn live_a_missing_plugin_is_fetched() {
    let (wasm, id) = film();
    // Keep the example's real exports and give the fixture an older release of the same size.
    let mut old = wasm.clone();
    let version = br#""version": "1.0.0""#;
    for (i, _) in wasm.windows(version.len()).enumerate().filter(|(_, part)| *part == version) {
        old[i..i + version.len()].copy_from_slice(br#""version": "0.9.0""#);
    }
    let index = json!({"schema": 2, "plugins": [{"name": "film-grain", "title": "胶片颗粒", "author": "Korat", "licence": "GPL", "official": true, "versions": [
        {"version": "1.0.0", "file": "film.wasm", "sources": [], "sha256": id, "bytes": wasm.len(), "api": 6, "sites": [], "channel": "stable"},
        {"version": "0.9.0", "file": "old.wasm", "sources": [], "sha256": korat_plugin_host::id_of(&old), "bytes": old.len(), "api": 6, "sites": [], "channel": "stable"}
    ]}]});
    let s = served::start(vec![("/plugins.json", 200, String::new(), index.to_string().into_bytes()), ("/film.wasm", 200, String::new(), wasm), ("/old.wasm", 200, String::new(), old)]);
    unsafe { std::env::set_var("KORAT_PLUGINS_INDEX", format!("{}/plugins.json", s.at)) };
    let mut app = app("live");
    let backend = app.data_dir.join("backend");
    let conn = ConnSettings { home: backend.display().to_string(), ..ConnSettings::no_engine() };
    let inst = crate::instances::add(&mut app, "a".into(), conn);
    let conn = app.instance(inst).unwrap().conn.clone();
    let folder = backend.join("plugins").join(&conn.name);
    assert_eq!(crate::plugins::folder(&app, inst), folder);
    crate::instances::open(&mut app, inst);
    until(&mut app, "online", |a| a.conn.link == Link::Online);
    let file = workflow(&app, json!([{"id": 1, "op": "film-grain.grain", "x": 10, "y": 10, "params": {"strength": 0.75, "seed": 5}, "plugin": {"name": "film-grain", "version": "1.0.0"}}]));
    assert!(crate::library::import(&mut app, &file));
    let there = |a: &App| graph::def(a.graph.nodes[0].op).lost.is_none();
    assert!(!there(&app));
    until(&mut app, "the store", |a| a.dialog == Some(Dialog::Plugins));
    let shelf = app.store.shelf.as_ref().unwrap();
    assert_eq!(shelf.page, Page::Missing);
    assert!(shelf.browse(&app).iter().any(|l| l.missing && l.called() == "film-grain"));
    install_version(&mut app, "film-grain", "0.9.0", "");
    until(&mut app, "the node", there);
    assert_eq!(app.conn.info["name"], conn.name);
    assert_eq!(app.conn.info["engine"], false);
    assert!(folder.join("film-grain.wasm").is_file());
    assert!(!app.data_dir.join("plugins").join(inst.to_string()).exists());
    assert_eq!(app.graph.nodes[0].num("strength"), Some(0.75));
    close(&mut app);
    assert!(needs::missing(&app).is_empty());
    // the manager
    open(&mut app, inst);
    let line = |a: &App| a.store.shelf.as_ref().and_then(|s| s.offers.as_ref().and_then(|_| s.catalog(Some(a)).into_iter().find(|l| l.called() == "film-grain")));
    until(&mut app, "the list", |a| line(a).is_some());
    let l = line(&app).unwrap();
    assert_eq!((l.does(), l.official, l.plugin.title.as_str()), (Some("update"), false, "film-grain"));
    assert!(Page::Workflow.includes(&l) && !Page::Missing.includes(&l) && Page::Updates.includes(&l));
    act(&mut app, "disable", "film-grain");
    until(&mut app, "off", |a| line(a).unwrap().does() == Some("enable") && !there(a));
    app.store.shelf.as_mut().unwrap().switch_page(Page::Updates);
    assert!(Page::Missing.includes(&line(&app).unwrap()));
    assert_eq!(app.store.shelf.as_ref().unwrap().browse(&app).len(), 1);
    act(&mut app, "update", "film-grain");
    until(&mut app, "updated", |a| line(a).unwrap().plugin.version == "1.0.0");
    assert!(app.store.shelf.as_ref().unwrap().browse(&app).is_empty());
    app.store.shelf.as_mut().unwrap().switch_page(Page::Missing);
    assert_eq!(app.store.shelf.as_ref().unwrap().browse(&app)[0].does(), Some("enable"));
    act(&mut app, "enable", "film-grain");
    until(&mut app, "on", |a| line(a).unwrap().does() == Some("disable") && there(a));
    assert!(app.store.shelf.as_ref().unwrap().browse(&app).is_empty());
    assert_eq!(app.graph.nodes[0].num("strength"), Some(0.75));
    act(&mut app, "remove", "film-grain");
    until(&mut app, "gone", |a| line(a).unwrap().does() == Some("install") && !there(a));
    // (closed: no service is started)
    crate::instances::close(&mut app);
    open(&mut app, inst);
    until(&mut app, "the list, closed", |a| line(a).is_some());
    act(&mut app, "install", "film-grain");
    until(&mut app, "installed, closed", |a| line(a).unwrap().does() == Some("disable"));
    assert!(folder.join("film-grain.wasm").is_file() && crate::ui::el::toast_words().is_empty(), "{:?}", crate::ui::el::toast_words());
    // Reopen and run all three steps of Develop in the client, including
    // the middle function which reads a colour matrix from plugin_models.
    close(&mut app);
    let models = backend.join("models/plugin_models");
    std::fs::create_dir_all(&models).unwrap();
    let matrix = [0.0_f32, 0., 0., 1., 0., 1., 0., 0., 0., 0., 1., 0.];
    std::fs::write(models.join("red.bin"), matrix.map(f32::to_le_bytes).concat()).unwrap();
    std::fs::create_dir_all(app.outputs_dir()).unwrap();
    std::fs::write(app.outputs_dir().join("a.png"), crate::imgops::png_rgba(16, 16, &[90u8, 90, 90, 255].repeat(256))).unwrap();
    crate::instances::open(&mut app, inst);
    until(&mut app, "reopened", |a| a.conn.link == Link::Online);
    assert!(app.conn.models["plugin_models"].as_array().unwrap().iter().any(|m| m["name"] == "red.bin"));
    crate::instances::new_tab(&mut app);
    let develop = app.graph.add(Op::named("film-grain.develop"), 0., 0.);
    let preview = app.graph.add(Op::named("preview"), 400., 0.);
    app.graph.connect(develop, 0, preview, 0).unwrap();
    graph::set_param(&mut app, develop, "weights", json!("red.bin"));
    graph::set_param(&mut app, develop, "strength", json!(0.0));
    graph::enqueue(&mut app, None, None, 1);
    graph::tests::settle(&mut app);
    let result = app.graph.node(develop).unwrap();
    let Some(Some(graph::Data::Image(images))) = result.outs.first() else {
        panic!("develop: {:?} {:?}", result.state, app.graph.note);
    };
    assert_eq!(&images[0].px[..4], &[255, 90, 90, 255]);
    assert!(app.conn.endpoint.is_none());
    assert!(!backend.join("instances").exists());
    assert!(!app.data_dir.join("nodes/plugins").join(format!("{id}.wasm")).exists());
    crate::instances::delete(&mut app, inst);
    crate::conn::wait_stop(&conn);
    assert!(!folder.exists());
    let _ = std::fs::remove_dir_all(&app.data_dir);
}

/// The same for a model, with an instance that has an engine (a stand-in): `KORAT_LIVE_SERVE` names a debug build of `korat-serve` beside the packaged `official/` folder. The file comes from a
/// server that stands for Hugging Face, breaks off on the way, and the loader has it as soon as it is there.
#[cfg(unix)]
#[test]
#[ignore = "needs KORAT_LIVE_SERVE"]
fn live_a_missing_model_is_fetched() {
    use std::os::unix::fs::PermissionsExt;
    use std::process::{Command, Stdio};
    use std::sync::atomic::Ordering::SeqCst;
    let mut app = app("live-model");
    let dir = app.data_dir.join("machine");
    std::fs::create_dir_all(&dir).unwrap();
    let engine = dir.join("engine.sh");
    let mut ops = serde_json::Map::new();
    let catalog: Value = serde_json::from_str(include_str!("../../../plugins/catalog.json")).unwrap();
    for p in catalog["plugins"].as_array().unwrap() {
        if let Some(needed) = p["versions"][0]["needs"]["ops"].as_object() {
            for (op, version) in needed {
                ops.insert(op.clone(), json!({"version": version}));
            }
        }
    }
    let capabilities = json!({"abi":1, "ops":ops});
    std::fs::write(&engine, format!("#!/bin/sh\nif [ \"$1\" = kernels ]; then\ncat <<'JSON'\n{capabilities}\nJSON\nexit 0\nfi\nwhile read -r l; do :; done\n")).unwrap();
    std::fs::set_permissions(&engine, std::fs::Permissions::from_mode(0o755)).unwrap();
    let head = r#"{"transformer_blocks.0.attn.to_q.lora_down.weight":{"dtype":"BF16","shape":[1,1],"data_offsets":[0,2]}}"#;
    let b: Vec<u8> = (head.len() as u64).to_le_bytes().into_iter().chain(head.bytes()).chain(vec![7; 3_000_000]).collect();
    // Store the safetensors bytes in one raw extent, as the packed model reader expects.
    let original = b.len() as u64;
    let known = korat_plugin_host::id_of(&b);
    let mut packed = Vec::from(*b"KORATPAK");
    packed.extend(1u32.to_le_bytes());
    packed.extend(1u32.to_le_bytes());
    let offset = 4096 + original.next_multiple_of(16);
    for n in [original, 7, 9, 0, offset + 24, offset, 24, 0, 0, 0] {
        packed.extend(n.to_le_bytes());
    }
    packed.extend(1u32.to_le_bytes());
    packed.resize(4096, 0);
    packed.extend(b);
    packed.resize(offset as usize, 0);
    for n in [0, original, 4096] {
        packed.extend(n.to_le_bytes());
    }
    let b = packed;
    let index = json!({"schema": 1, "models": {&known: {"repo": "loras", "file": "their_lora.safetensors.korat", "bytes": b.len(), "sha256": korat_plugin_host::id_of(&b), "licence": "MIT"}}}).to_string().into_bytes();
    let s = served::start(vec![("/huggingface.co/tests/index/resolve/main/models.json", 200, String::new(), index), ("/huggingface.co/tests/loras/resolve/main/their_lora.safetensors.korat", 200, String::new(), b.clone())]);
    (s.cut.store(700_000, SeqCst), s.cuts.store(3, SeqCst));
    let port = crate::net::free_port().unwrap();
    let toml = dir.join("one.toml");
    std::fs::write(&toml, format!("name = \"one\"\nstudio = \"127.0.0.1:{port}\"\nengine = {:?}\nmodel_paths = [{:?}]\n", engine.display().to_string(), dir.join("models").display().to_string())).unwrap();
    let mut serve = Command::new(std::env::var("KORAT_LIVE_SERVE").unwrap()).arg(&toml).env("KORAT_HOME", &dir).env("XDG_RUNTIME_DIR", &dir).env("KORAT_DEV_SITES", &s.at).env("KORAT_DEV_ACCOUNT", "tests").stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).spawn().unwrap();
    unsafe { std::env::set_var("KORAT_STUDIO", format!("127.0.0.1:{port}")) };
    let inst = crate::instances::add(&mut app, "a".into(), ConnSettings { mode: crate::conn::Mode::Local, name: "one".into(), ..ConnSettings::default() });
    crate::instances::enter(&mut app, inst);
    until(&mut app, "online", |a| a.conn.link == Link::Online && a.conn.models.is_object());
    let model = json!({"name": "theirs/their_lora.safetensors", "folder": "loras", "bytes": original, "sha256": known});
    let file = workflow(&app, json!([{"id": 1, "op": "load-model", "params": {"loras": [["theirs/their_lora.safetensors", 0.5]]}, "models": [model]}]));
    assert!(crate::library::import(&mut app, &file));
    until(&mut app, "the window", |a| a.dialog == Some(Dialog::Missing));
    let m = app.store.wanted.as_ref().unwrap().models[0].clone();
    assert_eq!((how_model(&app, &m), held(&app, &m).unwrap().licence.as_str()), (How::Can("下载"), "MIT"));
    fetch_all(&mut app);
    until(&mut app, "the file", |a| how_model(a, &m) == How::Here);
    assert!(std::fs::read(dir.join("models/loras/their_lora.safetensors.korat")).unwrap() == b);
    // (the loader has it, by the name it has here)
    until(&mut app, "the loader", |a| a.graph.nodes[0].op == Op::LoadModel && a.graph.nodes[0].loras() == [("their_lora.safetensors".to_owned(), 0.5)]);
    assert!(needs::missing(&app).is_empty());
    let _ = serve.kill();
    let _ = serve.wait();
    unsafe { std::env::remove_var("KORAT_STUDIO") };
    let _ = std::fs::remove_dir_all(&app.data_dir);
}

#[test]
fn search_across_languages_tags_and_authors() {
    let index = json!({"plugins":[
        {"name":"model-pack","title":"Models","about":"Qwen TTS","author":"Korat","version":"1.0.0"},
        {"name":"qwen-tts","title":"语音合成","words":{"en":{"语音合成":"Speech synthesis"}},"author":"Korat",
         "tags":["Speech","tts"," speech "],"official":true,"version":"1.0.0","hashes":["q1"]},
        {"name":"speech-guide","title":"Speech guide","author":"Author","tags":["guide"],"version":"1.0.0"}
    ]});
    let shelf = Shelf { offers: Some(offers(&index)), ..Shelf::default() };
    let ids = |q| shelf.lines(q).iter().map(|l| l.called().to_owned()).collect::<Vec<_>>();
    assert_eq!(ids("QWEN_tts"), ["qwen-tts", "model-pack"]);
    assert_eq!(ids("ＱＷＥＮ  #speech @korat"), ["qwen-tts"]);
    assert_eq!(ids("  synthesis  #tts "), ["qwen-tts"]);
    assert_eq!(ids("语音合成"), ["qwen-tts"]);
    assert_eq!(ids("#语音"), ["qwen-tts"]);
    assert_eq!(ids("speech @author"), ["speech-guide"]);
    assert!(ids("#guide @korat").is_empty());
    let shown = shelf.lines("#speech");
    assert_eq!(shown[0].tags, ["speech", "tts"]);
    assert!(shown[0].official && !shown[0].here && shown[0].does() == Some("install"));
    let list = json!({"plugins":[{"name":"qwen-tts","version":"1.0.0","enabled":true,"module":"unknown"}]});
    let changed = Shelf { installed: Some(installed(&list)), ..shelf };
    let local = &changed.lines("qwen")[0];
    assert!(local.here && !local.official);
    assert!(changed.lines("#tts").is_empty());
}

#[test]
fn node_search_respects_fields_and_versions() {
    let index = json!({"plugins":[
        {"name":"studio", "title":"Studio", "author":"Korat", "tags":["speech"], "version":"2.0.0",
         "date":"2027-01-01", "bytes":512, "sha256":"v2", "official":true, "versions":[
            {"version":"2.0.0","date":"2027-01-01","channel":"stable","bytes":512,"sha256":"v2","sources":["github"],
             "nodes":[{"key":"studio.speak","title":"语音合成","en":"Speech synthesis"},{"key":"studio.filter","title":"Denoise"}]},
            {"version":"1.0.0","date":"2026-11-11","channel":"stable","bytes":128,"sha256":"v1","sources":["codeberg","github"],
             "nodes":[{"key":"studio.speak","title":"语音合成","en":"Speech synthesis"}]}
         ]},
        {"name":"other","title":"Another","version":"1.0.0","date":"2026-12-12","bytes":1024}
    ]});
    let mut shelf = Shelf { offers: Some(offers(&index)), ..Shelf::default() };
    let all = shelf.lines("synthesis #speech @korat");
    assert_eq!(all.len(), 1);
    assert_eq!(all[0].nodes.len(), 2);
    assert!(all[0].nodes[0].matches("语音 synthesis"));
    assert!(all[0].nodes[0].matches("studio.speak"));
    assert!(!all[0].nodes[1].matches("synthesis"));
    assert_eq!(all[0].versions[0].sources, ["github"]);
    assert_eq!(all[0].versions[1].sources, ["github","codeberg"]);
    assert_eq!(shelf.lines("synthesis").len(), 1);
    assert!(shelf.lines("denoise synthesis").is_empty());
    assert_eq!(shelf.lines("another")[0].called(), "other");
    assert_eq!(shelf.lines("Studio denoise")[0].called(), "studio");
    shelf.sort = Sort::Size;
    assert_eq!(shelf.lines("")[0].called(), "other");
    shelf.sort = Sort::Name;
    assert_eq!(shelf.lines("")[0].called(), "other");
    shelf.sort = Sort::Recent;
    assert_eq!(shelf.lines("")[0].called(), "studio");
    let list = json!({"plugins":[{"name":"studio","module":"v1","enabled":true,"version":"1.0.0","nodes":["studio.speak"]}]});
    shelf.installed = Some(installed(&list));
    let old = &shelf.lines("synthesis")[0];
    assert!(old.official);
    assert_eq!((old.bytes, old.nodes.len(), old.does()), (128, 1, Some("update")));
    assert!(shelf.lines("denoise").is_empty());
}

#[test]
fn bundled_node_labels_require_the_exact_hash() {
    let catalog: Value = serde_json::from_str(include_str!("../../../plugins/catalog.json")).unwrap();
    let item = catalog["plugins"].as_array().unwrap().iter().find(|p| p["name"]=="language-model-executor").unwrap();
    let version = &item["versions"][0];
    let entry = |hash: &str| json!({"plugins":[{"name":"language-model-executor","official":true,"version":version["version"],"sha256":hash}]});
    let shelf = Shelf { offers: Some(offers(&entry(version["sha256"].as_str().unwrap()))), ..Shelf::default() };
    let l = &shelf.lines("text-gen")[0];
    assert!(l.nodes.iter().any(|node| node.key=="text-gen"));
    assert!(l.versions.is_empty());
    let shelf = Shelf { offers: Some(offers(&entry("not-the-official-file"))), ..Shelf::default() };
    assert!(shelf.lines("text-gen").is_empty());
}

#[test]
fn browse_classifies_current_workflow_disabled_and_broken_plugins() {
    let mut app = app("browse");
    app.demo = true;
    app.graph = graph::Graph::new(1, 77);
    for name in ["a.missing","a.missing","b.missing","c.missing","unlisted.x"] {
        app.graph.add(library::missing_op(name, &[], &[]), 0., 0.);
    }
    let list = json!({"plugins":[
        {"name":"b","module":"b1","version":"1.0.0","enabled":false},
        {"name":"local","enabled":true,"node_details":[{"key":"local.image","title":"Picture editor"}]}
    ],"wrong":[{"file":"broken.wasm","why":"invalid file"}]});
    let mut shelf = Shelf { of:77, tag:"unused".into(), installed:Some(installed(&list)), offers:Some(offers(&index())), ..Shelf::default() };
    let all = shelf.browse(&app);
    assert_eq!(all.iter().filter(|l| l.in_workflow).count(), 4);
    assert_eq!(all.iter().filter(|l| l.missing).count(), 4);
    assert_eq!(all.iter().filter(|l| l.here && !l.plugin.enabled && l.plugin.wrong.is_none()).count(), 1);
    assert!(all.iter().any(|l| l.plugin.wrong.is_some() && l.called()=="broken.wasm"));
    assert_eq!(all.iter().find(|l| l.called()=="unlisted").unwrap().does(), None);
    shelf.query = "editor".into();
    assert_eq!(shelf.browse(&app)[0].called(), "local");
    shelf.query.clear();
    shelf.of = 78;
    assert!(!shelf.browse(&app).iter().any(|l| l.in_workflow || l.missing));
    let _ = std::fs::remove_dir_all(&app.data_dir);
}

#[test]
fn only_advertised_versions_can_be_pinned() {
    let mut app = app("pin");
    app.demo = true;
    let index = json!({"plugins":[
        {"name":"studio","version":"2.0.0","versions":[{"version":"1.0.0","sha256":"v1","sources":["github"]}]},
        {"name":"older","version":"1.0.0"}
    ]});
    shelf_with(&mut app, 1, &json!({"plugins":[]}), &index);
    install_version(&mut app, "older", "1.0.0", "github");
    install_version(&mut app, "studio", "2.0.0", "github");
    install_version(&mut app, "studio", "1.0.0", "gitlab");
    assert!(app.store.shelf.as_ref().unwrap().busy.is_empty());
    install_version(&mut app, "studio", "1.0.0", "github");
    assert_eq!(app.store.shelf.as_ref().unwrap().busy, ["studio"]);
    let _ = std::fs::remove_dir_all(&app.data_dir);
}

#[test]
fn a_plugin_name_and_a_node_id_go_together() {
    let registry = json!({"plugins":[{"name":"painter","version":"1.0.0","nodes":["sample","decode"],"tags":["art"]}]});
    let s = Shelf {offers:Some(offers(&registry)),..Shelf::default()};
    assert_eq!(s.lines("painter sample").len(),1);
    assert!(s.lines("sample decode").is_empty());
    assert!(!s.lines("#art")[0].nodes[0].matches("#art"));
}

#[test]
fn catalog_uses_repository_english_for_both_plugins_and_nodes() {
    let old = json!({"plugins":[
        {"name":"film","title":"胶片颗粒","about":"图像","words":{"en":{"胶片颗粒":"Film Grain","图像":"Image","绘画":"Painting"}},
         "nodes":[{"key":"film.draw","title":"绘画"},{"key":"film.other","title":"语音"}],"version":"1.0.0"},
        {"name":"untitled","title":"动画","about":"动画","version":"1.0.0"}
    ]});
    let entries = offers(&old);
    assert_eq!((entries[0].title.as_str(), entries[0].about.as_str()), ("Film Grain", "Image"));
    assert_eq!((entries[0].nodes[0].title.as_str(), entries[0].nodes[1].title.as_str()), ("Painting", "film.other"));
    assert_eq!((entries[1].title.as_str(), entries[1].about.as_str()), ("untitled", ""));
    assert_eq!(installed(&old)[0].nodes[0].title, "Painting");
    assert_eq!(installed(&old)[1].title, "untitled");
}

#[test]
fn download_totals_do_not_double_count_versions_or_assume_missing_counters_are_zero() {
    let v = json!({"plugins":[
        {"name":"test","version":"1.0.0","sha256":"a","readme":"# Project","readme_url":"https://github.com/org/test#readme",
         "repositories":[{"platform":"github","repo":"org/test","downloads":9},{"platform":"codeberg","repo":"org/test"}],
         "versions":[{"version":"1.0.0","sha256":"a","repositories":[{"platform":"github","repo":"org/test","tag":"v1","downloads":4}]}]},
        {"name":"none","version":"1.0.0","readme_url":"javascript:alert(1)","repositories":[{"platform":"codeberg","repo":"org/none"}]},
        {"name":"zero","version":"1.0.0","readme_url":"https://user@evil.example/path","downloads":0}
    ]});
    let list = json!({"plugins":[{"name":"test","module":"a","version":"1.0.0","enabled":true}]});
    let shelf = Shelf { offers:Some(offers(&v)), installed:Some(installed(&list)), ..Default::default() };
    let rows = shelf.lines("");
    assert_eq!((rows[0].downloads,rows[0].downloads_partial), (Some(9),true));
    assert_eq!(rows[0].versions[0].downloads, Some(4));
    assert_eq!(rows[0].repositories.len(), 2);
    assert_eq!((&rows[0].readme[..],&rows[0].readme_url[..]), ("# Project","https://github.com/org/test#readme"));
    assert_eq!((rows[1].downloads,rows[2].downloads), (None,Some(0)));
    assert!(rows[1].readme_url.is_empty() && rows[2].readme_url.is_empty());
}

#[test]
fn download_sort_keeps_unreported_counts_last() {
    let mut s=Shelf {sort:Sort::Downloads, ..Shelf::default()};
    s.offers=Some(offers(&json!({"plugins":[
        {"name":"unknown", "version":"1.0.0"},
        {"name":"zero","version":"1.0.0","downloads":0},
        {"name":"shared","version":"1.0.0","repositories":[{"platform":"github","repo":"x/shared","downloads":13},{"platform":"codeberg","repo":"x/shared","downloads":2}]}
    ]})));
    assert_eq!(s.lines("").iter().map(|l|l.downloads).collect::<Vec<_>>(),[Some(15),Some(0),None]);
}

#[test]
fn tags_count_plugins_once_across_all_repositories() {
    let catalog = json!({"plugins":[
        {"name":"a","version":"1.0.0","sha256":"a1","tags":["Image", "audio", "image"],
         "repositories":[{"platform":"gitlab","repo":"one/a","tags":[" audio ", "mix"]},
                         {"platform":"github","repo":"two/a","tags":["mix","IMAGE",""]}]},
        {"name":"b","version":"1.0.0","tags":["Mix","mix","image"]}
    ]});
    let local = json!({"plugins":[{"name":"a","version":"1.0.0","module":"a1","enabled":true}]});
    let shelf = Shelf { installed: Some(installed(&local)), offers: Some(offers(&catalog)), ..Shelf::default() };
    let lines = shelf.lines("");
    assert_eq!(lines[0].tags, ["image", "audio", "mix"]);
    assert_eq!(Shelf::tag_counts(&lines.iter().collect::<Vec<_>>()), [("image".into(), 2), ("mix".into(), 2), ("audio".into(), 1)]);
    assert_eq!(shelf.lines("#mix").len(), 2);
}

#[test]
fn page_counts_remain_stable_during_search_and_follow_installs_and_updates() {
    let mut app = app("scoped-tags");
    app.demo = true;
    app.graph = graph::Graph::new(1, 77);
    app.graph.add(library::missing_op("a.node", &[], &[]), 0., 0.);
    let catalog = json!({"plugins":[
        {"name":"a","version":"2.0.0","sha256":"a2","hashes":["a1"],"tags":["x","y"],
         "repositories":[{"platform":"github","repo":"one/a","tags":["y","X"]}]},
        {"name":"b","version":"1.0.0","sha256":"b1","tags":["y"]},
        {"name":"c","version":"1.0.0","sha256":"c1","tags":["x","other"]}
    ]});
    let local = json!({"plugins":[
        {"name":"a","version":"1.0.0","enabled":false,"module":"a1"},
        {"name":"b","version":"1.0.0","enabled":true,"module":"b1"}
    ]});
    let mut shelf = Shelf { of:77, installed:Some(installed(&local)), offers:Some(offers(&catalog)), ..Shelf::default() };
    let counts = |s: &Shelf| Shelf::tag_counts(&s.scoped(&s.catalog(Some(&app))));
    shelf.switch_page(Page::Installed);
    shelf.query = "b".into();
    assert_eq!(counts(&shelf), [("y".into(), 2), ("x".into(), 1)]);
    assert_eq!(shelf.browse(&app).len(), 1);
    shelf.query.clear();
    for page in [Page::Missing, Page::Workflow, Page::Updates] {
        shelf.switch_page(page);
        assert!(shelf.tag.is_empty());
        assert_eq!(counts(&shelf), [("x".into(), 1), ("y".into(), 1)]);
        shelf.tag = "x".into();
        assert_eq!(shelf.browse(&app)[0].called(), "a");
    }
    let a = &mut shelf.installed.as_mut().unwrap()[0];
    a.version = "2.0.0".into();
    a.module = "a2".into();
    assert!(shelf.browse(&app).is_empty() && counts(&shelf).is_empty());
    shelf.switch_page(Page::Missing);
    assert_eq!(shelf.browse(&app)[0].does(), Some("enable"));
    shelf.of = 78;
    assert!(shelf.browse(&app).is_empty());
}

#[test]
fn update_hint_tracks_the_latest_selectable_version_even_while_disabled() {
    let entry = json!({"plugins":[{"name":"a","version":"1.0.0","versions":[
        {"version":"1.0.0","sha256":"old","licence":"MIT"},
        {"version":"1.1.0","sha256":"new","channel":"beta","licence":"Apache-2.0"},
        {"version":"1.2.0","sha256":"gone","channel":"withdrawn"}
    ]}]});
    let list = json!({"plugins":[{"name":"a","module":"old","version":"1.0.0","enabled":false}]});
    let shelf = Shelf { installed: Some(installed(&list)), offers: Some(offers(&entry)), ..Shelf::default() };
    let line = &shelf.lines("")[0];
    assert_eq!(line.newer.as_deref(), Some("1.1.0"));
    assert!(line.can_update(shelf.choice.edition(&line.versions)));
    assert!(!line.can_update(line.versions.get(1)));
    assert_eq!(line.licence_for(line.versions.get(1)), "MIT");
}

#[test]
fn default_release_and_host_are_local_to_the_selected_plugin() {
    let entries = json!({"plugins":[{"name":"a","version":"1.10.0","versions":[
        {"version":"1.9.0","sha256":"a9","sources":["codeberg", "gitlab"]},
        {"version":"1.10.0","sha256":"a10","sources":["korat","codeberg", "github", "gitlab","github"]},
        {"version":"3.0.0","sha256":"a3","channel":"withdrawn"}
    ]}]});
    let mut s = Shelf { offers: Some(offers(&entries)), ..Shelf::default() };
    let v = &s.lines("")[0].versions;
    s.select("a");
    assert_eq!(s.choice.edition(v).unwrap().version, "1.10.0");
    assert_eq!(v[0].sources, ["github","gitlab","codeberg"]);
    assert_eq!(s.choice.host(&v[0]), "github");
    s.choice.source = "codeberg".into();
    s.choice.version = "1.9.0".into();
    assert_eq!(s.choice.host(s.choice.edition(v).unwrap()), "codeberg");
    s.choice.source = "github".into();
    assert_eq!(s.choice.host(&v[1]), "gitlab");
    s.select("b");
    assert!(s.choice.source.is_empty() && s.choice.version.is_empty());
}
