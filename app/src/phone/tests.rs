//! The core as the interface has it: asked in JSON, with fingers at points of a screen.

use std::path::PathBuf;
use std::sync::Arc;

use serde_json::{Value, json};

use super::Phone;
use crate::app::App;
use crate::graph;

struct Rig {
    p: Phone,
    dir: PathBuf,
}

/// A phone's screen, in points.
const W: f32 = 428.0;
const H: f32 = 926.0;

impl Rig {
    fn new(name: &str) -> Rig {
        let dir = std::env::temp_dir().join(format!("korat-phone-{name}-{:016x}", fastrand::u64(..)));
        std::fs::create_dir_all(&dir).unwrap();
        let mut p = Phone::new(dir.clone());
        p.resize((W * 3.0) as u32, (H * 3.0) as u32, 3.0);
        Rig { p, dir }
    }

    fn ask(&mut self, what: &str, with: Value) -> Result<Value, String> {
        let mut v = with;
        v["do"] = json!(what);
        let a = self.p.ask(&v);
        match a["error"].as_str() {
            Some(e) => Err(e.to_owned()),
            None => Ok(a["ok"].clone()),
        }
    }

    fn ok(&mut self, what: &str, with: Value) -> Value {
        self.ask(what, with).unwrap_or_else(|e| panic!("{what}: {e}"))
    }

    /// A frame's worth of what the canvas works out, without a graphics card.
    fn frame(&mut self) {
        // (whatever the last one was: this one builds its views)
        self.p.view.pace = Default::default();
        self.p.view.pace.input();
        self.p.view.input.pointer = crate::ui::flow::touch::finger(&self.p.view.app);
        self.p.view.frame(&mut self.p.text, &mut super::NoClipboard);
    }

    /// An instance with no engine, open, with an empty canvas.
    fn open(name: &str) -> Rig {
        let mut r = Rig::new(name);
        r.ok("new", json!({}));
        r.ok("machine", json!({"none": true}));
        r.ok("create", json!({}));
        r.p.tick();
        r.frame();
        assert!(r.p.view.app.open.is_some() && !r.p.view.app.graph.fresh);
        r
    }

    fn app(&self) -> &App {
        &self.p.view.app
    }

    fn add(&mut self, key: &str) -> u64 {
        let id = self.ok("add", json!({"key": key})).as_u64().unwrap();
        self.frame();
        id
    }

    /// Where a slot is on the screen.
    fn slot(&self, id: u64, k: usize, out: bool) -> (f32, f32) {
        let g = &self.app().graph;
        let gm = graph::geom(g.node(id).unwrap());
        let (x, y) = if out { gm.outputs[k] } else { gm.inputs[k] };
        (g.pan.0 + x * g.zoom, g.pan.1 + y * g.zoom)
    }

    fn wires(&self) -> usize {
        self.app().graph.wires.len()
    }
}

impl Drop for Rig {
    fn drop(&mut self) {
        crate::app::flush_writes();
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

#[test]
fn an_instance_with_no_engine_is_there_at_once() {
    let mut r = Rig::open("none");
    let told = r.p.tick();
    assert!(told.as_object().is_some_and(|t| t.len() <= 1), "nothing changed, nothing is told: {told}");
    assert_eq!(crate::phone::state::pieces(r.app()).into_iter().find(|p| p.0 == "link").unwrap().1["how"], "online");
    // what a phone cannot run is not among the nodes there are, and a file that has it keeps it
    let kinds = r.ok("kinds", json!({"q": ""}));
    let has = |k: &str| kinds.as_array().unwrap().iter().any(|x| x["key"] == k);
    assert!(has("resize") && has("preview") && has("load-image"));
    assert!(r.app().conn.endpoint.is_none());
    for key in ["gateway", "mcp-tool", "llm-serve"] {
        assert!(has(key), "{key}");
        assert_eq!(graph::library::active().plugin_of(key), None);
    }
    for gone in ["send-to-blender", "video-split", "video-trim", "concat-video", "burn-subtitles", "create-video"] {
        assert!(graph::defs().iter().any(|d| d.key == gone), "there is no {gone} at all");
        assert!(!has(gone), "{gone}");
    }
    // (no word of a mouse)
    let about = |k: &str| kinds.as_array().unwrap().iter().find(|x| x["key"] == k).unwrap()["about"].as_str().unwrap().to_owned();
    assert_eq!(about("load-video"), "输入文件夹里的一个视频");
    assert!(kinds.as_array().unwrap().iter().all(|k| !k["about"].as_str().unwrap().contains("⌘")));
    let lost: Vec<&str> = graph::defs().iter().filter(|d| d.lost.is_some()).map(|d| d.key).collect();
    assert!(!lost.is_empty() && lost.iter().all(|k| !k.contains("api")), "{lost:?}");
}

#[test]
fn local_service_buttons_and_plugin_choices_on_the_phone() {
    let mut r = Rig::open("local-store");
    r.add("gateway");
    let node = state_node(&r);
    for key in ["address", "mcp_address"] {
        assert!(node["options"].as_array().unwrap().iter().any(|o| o["key"] == key && o["opens"] == "address"));
    }
    r.add("mcp-tool");
    r.add("llm-serve");
    let list = json!({"plugins":[{"name":"film","module":"old","version":"1.0.0","enabled":false}]});
    let index = json!({"plugins":[
        {"name":"film","version":"1.1.0","tags":["Film","film"],"versions":[
            {"version":"1.0.0","sha256":"old","sources":["gitlab","github"]},
            {"version":"1.1.0","sha256":"new","sources":["codeberg","github","gitlab"]}
        ]},
        {"name":"other","version":"1.0.0","tags":["audio"]}
    ]});
    let id = r.app().open.unwrap();
    crate::store::shelf_with(&mut r.p.view.app, id, &list, &index);
    r.ok("plugins.scope", json!({"index":4}));
    r.ok("plugins.select", json!({"value":"film"}));
    let s = super::plugins::state(r.app());
    assert_eq!(s["pages"][4]["count"], 1);
    assert_eq!(s["tags"], json!([["film",1]]));
    let row = &s["rows"][0];
    assert_eq!(row["enabled"], false);
    assert_eq!(row["newer"], "1.1.0");
    assert_eq!(row["detail"]["source"], "github");
    assert_eq!(row["detail"]["update"], true);
    r.ok("plugins.version", json!({"value":"1.0.0"}));
    r.ok("plugins.source", json!({"value":"gitlab"}));
    assert_eq!(super::plugins::state(r.app())["rows"][0]["detail"]["update"], false);
    r.ok("plugins.select", json!({"value":""}));
    r.ok("plugins.select", json!({"value":"film"}));
    let detail = &super::plugins::state(r.app())["rows"][0]["detail"];
    assert_eq!(detail["version"], "1.1.0");
    assert_eq!(detail["source"], "gitlab");
    r.ok("plugins.close", json!({}));
    assert!(r.app().store.shelf.is_none() && r.app().conn.endpoint.is_none());
}

#[test]
fn a_workflow_missing_models_and_plugins_can_still_open_the_missing_scope() {
    let mut r = Rig::open("mixed-missing");
    let app = &mut r.p.view.app;
    app.demo = true; // Keep the catalogue offline for this UI test.
    app.dialog = Some(crate::app::Dialog::Missing);
    app.store.wanted = Some(crate::store::Wanted {
        models: vec![korat_plugin_host::source::Model { name: "red.bin".into(), folder: "plugin_models".into(), ..Default::default() }],
        missing_plugins: true,
        ..Default::default()
    });
    let s = super::plugins::state(r.app());
    assert_eq!(s["models"][0]["name"], "red.bin");
    assert_eq!(s["missingPlugins"], true);
    assert!(s["models"][0]["available"].is_null());
    r.ok("plugins.missing", json!({}));
    assert!(r.app().store.wanted.is_none());
    assert_eq!(super::plugins::state(r.app())["page"], 3);
}

#[test]
fn a_wire_by_two_taps_and_by_a_pull() {
    let mut r = Rig::open("wires");
    let (a, b) = (r.add("load-image"), r.add("resize"));
    r.ok("select", json!({"ids": []}));
    let all = r.ok("whole", json!({}));
    {
        let g = &mut r.p.view.app.graph;
        // (side by side, both in sight)
        g.node_mut(a).unwrap().x = 0.0;
        g.node_mut(a).unwrap().y = 0.0;
        g.node_mut(b).unwrap().x = 360.0;
        g.node_mut(b).unwrap().y = 0.0;
        (g.pan, g.zoom) = ((10.0, 200.0), 0.62);
    }
    assert!(all["zoom"].as_f64().is_some());
    r.frame();
    let port = graph::port(r.app().graph.node(b).unwrap().op, "image").unwrap();
    let (from, to) = (r.slot(a, 0, true), r.slot(b, port, false));
    // a tap on a slot (a little beside it: a finger is), one on the other
    let t = r.ok("tap", json!({"x": from.0 + 6.0, "y": from.1 - 4.0}));
    assert_eq!((t["on"].as_str(), t["out"].as_bool()), (Some("slot"), Some(true)));
    let told = r.p.tick();
    assert_eq!(told["canvas"]["waits"]["out"], true, "{told}");
    // (the view can be moved meanwhile)
    crate::ui::flow::touch::pan(&mut r.p.view.app, 15.0, -8.0);
    r.frame();
    let t = r.ok("tap", json!({"x": to.0 + 15.0 - 5.0, "y": to.1 - 8.0 + 3.0}));
    assert_eq!((t["on"].as_str(), t["ok"].as_bool()), (Some("wired"), Some(true)), "{t}");
    assert_eq!(r.wires(), 1);
    // held at the wired input it comes off; let go over the ground a node is asked for
    crate::ui::flow::touch::pan(&mut r.p.view.app, -15.0, 8.0);
    r.ok("hold", json!({"x": to.0, "y": to.1}));
    assert_eq!(r.wires(), 0);
    crate::ui::flow::touch::pull(&mut r.p.view.app, 210.0, 700.0);
    let end = r.ok("let_go", json!({"x": 210.0, "y": 700.0}));
    assert_eq!(end["did"], "search");
    // (the nodes that take a picture, and the one picked has the wire)
    let some = r.ok("kinds", json!({"wire": true}));
    assert!(some.as_array().unwrap().iter().any(|k| k["key"] == "preview"));
    r.ok("add", json!({"key": "preview", "wire": true}));
    assert_eq!(r.wires(), 1);
    // pulled from the output onto the other node, anywhere on it
    r.frame();
    r.ok("hold", json!({"x": from.0, "y": from.1}));
    assert!(crate::ui::flow::touch::pull(&mut r.p.view.app, to.0 + 60.0, to.1 + 30.0));
    r.ok("let_go", json!({"x": to.0 + 60.0, "y": to.1 + 30.0}));
    assert_eq!(r.wires(), 2);
    // back
    r.frame();
    r.ok("undo", json!({}));
    assert_eq!(r.wires(), 1);
}

#[test]
fn what_is_held_goes_with_the_finger_and_a_call_off_puts_it_back() {
    let mut r = Rig::open("move");
    let a = r.add("resize");
    r.p.view.app.saved.grid_snap = false;
    let (x0, y0) = { let n = r.app().graph.node(a).unwrap(); (n.x, n.y) };
    let g = &r.app().graph;
    let on = (g.pan.0 + (x0 + 100.0) * g.zoom, g.pan.1 + (y0 + 12.0) * g.zoom);
    assert_eq!(r.ok("hold", json!({"x": on.0, "y": on.1}))["on"], "node");
    crate::ui::flow::touch::pull(&mut r.p.view.app, on.0 + 50.0, on.1 + 20.0);
    // (at an edge the view goes along: the node stays under the finger)
    crate::ui::flow::touch::pan(&mut r.p.view.app, -30.0, 0.0);
    let z = r.app().graph.zoom;
    let n = r.app().graph.node(a).unwrap();
    assert!((n.x - (x0 + 80.0 / z)).abs() < 0.01 && (n.y - (y0 + 20.0 / z)).abs() < 0.01, "{} {}", n.x - x0, n.y - y0);
    r.ok("forget", json!({}));
    assert_eq!((r.app().graph.node(a).unwrap().x, r.app().graph.node(a).unwrap().y), (x0, y0));
    // held and let go of where it was: its menu
    r.ok("hold", json!({"x": on.0 - 30.0, "y": on.1}));
    assert_eq!(r.ok("let_go", json!({"x": on.0 - 29.0, "y": on.1}))["did"], "menu");
}

#[test]
fn a_nodes_panel_has_all_of_it() {
    let mut r = Rig::open("panel");
    let a = r.add("resize");
    let told = r.p.tick();
    let n = &told["node"];
    assert_eq!((n["id"].as_u64(), n["kind"].as_str()), (Some(a), Some("node")), "{told}");
    let of = |n: &Value, key: &str| n["options"].as_array().unwrap().iter().find(|o| o["key"] == key).cloned();
    assert_eq!(of(n, "mode").unwrap()["kind"], "choice");
    let choices = r.ok("choices", json!({"id": a, "key": "mode"}));
    let other = choices["all"].as_array().unwrap().iter().find(|c| c["on"] == false).unwrap()["value"].clone();
    r.ok("choose", json!({"id": a, "key": "mode", "value": other}));
    let n = r.p.tick()["node"].clone();
    assert_eq!(of(&n, "mode").unwrap()["value"], other);
    // a number as typed, within its bounds; words are none
    let number = n["options"].as_array().unwrap().iter().find(|o| o["kind"] == "number").unwrap()["key"].as_str().unwrap().to_owned();
    let most = of(&n, &number).unwrap()["max"].as_f64().unwrap();
    r.ok("set", json!({"id": a, "key": number, "value": "1e18"}));
    assert_eq!(of(&r.p.tick()["node"], &number).unwrap()["value"].as_f64(), Some(most));
    r.ok("set", json!({"id": a, "key": number, "value": "cat"}));
    assert_eq!(of(&state_node(&r), &number).unwrap()["value"].as_f64(), Some(most));
    // the slot from the list
    let b = r.add("load-image");
    let k = n["inputs"][0]["k"].clone();
    let from = r.ok("partners", json!({"id": a, "k": k, "out": false}));
    assert_eq!(from[0]["node"], b);
    r.ok("connect", json!({"from": b, "out": from[0]["k"], "to": a, "port": k}));
    assert_eq!(r.wires(), 1);
}

fn state_node(r: &Rig) -> Value {
    crate::ui::flow::touch::told_of(r.app(), r.app().graph.sel[0])
}

#[test]
fn everything_is_brought_into_sight() {
    let mut r = Rig::open("sight");
    let (a, b) = (r.add("load-image"), r.add("preview"));
    r.p.view.app.graph.node_mut(b).unwrap().x = 2400.0;
    r.ok("covered", json!({"top": 110.0, "foot": 460.0}));
    let v = r.ok("whole", json!({}));
    let at = |v: &Value, r: &Rig, id: u64| {
        let q = r.app().graph.item_rect(id).unwrap();
        let (x, y, z) = (v["x"].as_f64().unwrap() as f32, v["y"].as_f64().unwrap() as f32, v["zoom"].as_f64().unwrap() as f32);
        (x + q.x * z, y + q.y * z, x + q.right() * z, y + q.bottom() * z)
    };
    for id in [a, b] {
        let (x0, y0, x1, y1) = at(&v, &r, id);
        assert!(x0 >= 0.0 && x1 <= W && y0 >= 110.0 && y1 <= H - 460.0, "{id}: {x0} {y0} {x1} {y1}");
    }
    // (as little as does it, over the panel)
    let g = &mut r.p.view.app.graph;
    (g.pan, g.zoom) = ((0.0, 0.0), 1.0);
    let d = r.ok("sight", json!({"id": b}));
    assert!(d["x"].as_f64().unwrap() < -1900.0, "{d}");
}

/// The run of a workflow of the phone's own nodes: it ends, its files are there, and the queue says so.
#[test]
fn a_run_on_the_phone_itself() {
    let mut r = Rig::open("run");
    let img = image::RgbaImage::from_fn(64, 32, |x, y| image::Rgba([x as u8 * 4, y as u8 * 8, 90, 255]));
    let file = r.dir.join("in.png");
    img.save(&file).unwrap();
    let (a, b, c) = (r.add("load-image"), r.add("resize"), r.add("preview"));
    r.ok("put_file", json!({"id": a, "path": file}));
    let port = |r: &Rig, id: u64| graph::port(r.app().graph.node(id).unwrap().op, "image").or(Some(0)).unwrap();
    let (pb, pc) = (port(&r, b), port(&r, c));
    r.ok("connect", json!({"from": a, "out": 0, "to": b, "port": pb}));
    r.ok("connect", json!({"from": b, "out": 0, "to": c, "port": pc}));
    let wait = |r: &mut Rig, f: &dyn Fn(&App) -> bool| {
        for _ in 0..600 {
            r.p.tick();
            if f(r.app()) {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        panic!("it did not come to that: {:?}", r.app().graph.done);
    };
    wait(&mut r, &|app| app.graph.node(a).unwrap().images.len() == 1);
    r.ok("run", json!({"count": 1}));
    wait(&mut r, &|app| !app.graph.done.is_empty());
    let q = crate::phone::state::pieces(r.app()).into_iter().find(|p| p.0 == "queue").unwrap().1;
    assert_eq!((q["over"][0]["ok"].as_bool(), q["runs"].as_array().map(Vec::len)), (Some(true), Some(0)), "{q}");
    let made = q["over"][0]["made"][0]["file"].as_str().unwrap();
    assert!(std::path::Path::new(made).is_file());
}

/// Half a second of a view being moved costs no more than it did: what is told is only what changed.
#[test]
fn a_moved_view_tells_nothing() {
    let mut r = Rig::open("quiet");
    for _ in 0..12 {
        r.add("resize");
    }
    r.p.tick();
    for i in 0..30 {
        crate::ui::flow::touch::pan(&mut r.p.view.app, i as f32, 1.0);
        r.frame();
    }
    let told = r.p.tick();
    assert!(told.as_object().is_some_and(serde_json::Map::is_empty), "{told}");
}

#[test]
fn the_logins_keys_and_the_words_are_told() {
    let mut r = Rig::new("words");
    let k = r.ok("ssh_keys", json!({}));
    assert!(k["mine"].as_str().unwrap().starts_with("ssh-ed25519 "), "{k}");
    assert!(r.ok("words", json!({}))["speaks"].is_string());
    assert!(r.ask("no such thing", json!({})).is_err());
}

/// What the canvas looks like, and what its frames cost: `KORAT_SEE_OUT=<folder> cargo test --profile dev-opt --example korat_phone … -- --ignored see_and_measure`.
#[test]
#[ignore]
fn see_and_measure() {
    let out = PathBuf::from(std::env::var_os("KORAT_SEE_OUT").expect("KORAT_SEE_OUT"));
    let mut r = Rig::open("see");
    crate::i18n::set(korat_lang::Lang::ZH);
    let gpu = Arc::new(fluent::Gpu::new(wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle()), None).unwrap());
    let mut renderer = fluent::Renderer::new(gpu.clone());
    let keys = ["load-image", "resize", "adjust-color", "mask-combine", "text-box", "preview", "save-any", "resolution"];
    let mut ids = Vec::new();
    for i in 0..40 {
        let id = r.add(keys[i % keys.len()]);
        let n = r.p.view.app.graph.node_mut(id).unwrap();
        (n.x, n.y) = ((i / 5) as f32 * 360.0, (i % 5) as f32 * 460.0);
        ids.push(id);
    }
    let port = |r: &Rig, id: u64| graph::port(r.app().graph.node(id).unwrap().op, "image").unwrap_or(0);
    for w in [(0, 1), (1, 2), (2, 3), (1, 5), (3, 6)] {
        let p = port(&r, ids[w.1]);
        let _ = r.ask("connect", json!({"from": ids[w.0], "out": 0, "to": ids[w.1], "port": p}));
    }
    r.ok("select", json!({"ids": [ids[1]]}));
    r.ok("covered", json!({"top": 110.0, "foot": 100.0}));
    r.frame();
    let shot = |r: &mut Rig, renderer: &mut fluent::Renderer, name: &str| {
        let (w, h) = r.p.view.size_px;
        let t = gpu.device.create_texture(&wgpu::TextureDescriptor { label: None, size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 }, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format: fluent::gpu::SURFACE_FORMAT, usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC, view_formats: &[] });
        for _ in 0..3 {
            r.p.view.looks = None;
            r.frame();
            let looks = r.p.view.looks.or(Some(crate::view::Looks { theme: r.app().theme(), agent: false, size_px: (w, h), scale: 3.0, atlas: r.p.text.epoch, pixels: 0 })).unwrap();
            r.p.view.draw(&mut r.p.text, renderer, &t.create_view(&Default::default()), looks);
        }
        let row = (w * 4).next_multiple_of(256);
        let b = gpu.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: u64::from(row * h), usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false });
        let mut e = gpu.device.create_command_encoder(&Default::default());
        e.copy_texture_to_buffer(t.as_image_copy(), wgpu::TexelCopyBufferInfo { buffer: &b, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: None } }, wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 });
        gpu.queue.submit([e.finish()]);
        b.map_async(wgpu::MapMode::Read, .., |_| {});
        let _ = gpu.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
        let px = b.get_mapped_range(..).unwrap();
        let img = image::RgbaImage::from_fn(w, h, |x, y| {
            let i = (y * row + x * 4) as usize;
            image::Rgba([px[i + 2], px[i + 1], px[i], 255])
        });
        image::imageops::resize(&img, w / 2, h / 2, image::imageops::FilterType::Triangle).save(out.join(name)).unwrap();
    };
    let v = r.ok("at", json!({"id": ids[1]}));
    let put = |r: &mut Rig, v: &Value| {
        let g = &mut r.p.view.app.graph;
        (g.pan, g.zoom) = ((v["x"].as_f64().unwrap() as f32, v["y"].as_f64().unwrap() as f32), v["zoom"].as_f64().unwrap() as f32);
    };
    put(&mut r, &v);
    shot(&mut r, &mut renderer, "near.png");
    let v = r.ok("whole", json!({}));
    put(&mut r, &v);
    shot(&mut r, &mut renderer, "whole.png");
    r.p.view.app.graph.zoom = 0.3;
    r.p.view.app.graph.pan = (10.0, 130.0);
    shot(&mut r, &mut renderer, "far.png");
    // (a slot tapped: what its wire can go into stands out)
    let v = r.ok("at", json!({"id": ids[1]}));
    put(&mut r, &v);
    r.ok("wait", json!({"id": ids[0], "k": 0, "out": true}));
    shot(&mut r, &mut renderer, "waits.png");
    r.ok("forget", json!({}));
    // what a frame costs this thread: at rest near, all in sight, zoomed all the while
    let (w, h) = r.p.view.size_px;
    let t = gpu.device.create_texture(&wgpu::TextureDescriptor { label: None, size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 }, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format: fluent::gpu::SURFACE_FORMAT, usage: wgpu::TextureUsages::RENDER_ATTACHMENT, view_formats: &[] });
    let to = t.create_view(&Default::default());
    let mut took = |r: &mut Rig, name: &str, f: &dyn Fn(&mut Rig, usize)| {
        let mut all: Vec<(f64, f64)> = (0..240)
            .map(|i| {
                f(r, i);
                let t = std::time::Instant::now();
                r.frame();
                let built = t.elapsed().as_secs_f64() * 1e3;
                let looks = crate::view::Looks { theme: r.app().theme(), agent: false, size_px: (w, h), scale: 3.0, atlas: r.p.text.epoch, pixels: 0 };
                r.p.view.draw(&mut r.p.text, &mut renderer, &to, looks);
                let all = t.elapsed().as_secs_f64() * 1e3;
                let _ = gpu.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
                (built, all)
            })
            .skip(20)
            .collect();
        for (what, by) in [("built", (|t: &(f64, f64)| t.0) as fn(&(f64, f64)) -> f64), ("and drawn", |t| t.1)] {
            all.sort_by(|a, b| by(a).total_cmp(&by(b)));
            println!("{name}, {what}: median {:.2} ms, 95 % {:.2} ms, worst {:.2} ms", by(&all[all.len() / 2]), by(&all[all.len() * 95 / 100]), by(&all[all.len() - 1]));
        }
    };
    let near = r.ok("at", json!({"id": ids[7]}));
    put(&mut r, &near);
    took(&mut r, "pan, near", &|r, i| crate::ui::flow::touch::pan(&mut r.p.view.app, (i as f32 * 0.1).sin() * 9.0, 2.0));
    let all = r.ok("whole", json!({}));
    put(&mut r, &all);
    took(&mut r, "pan, all of 40 nodes", &|r, i| crate::ui::flow::touch::pan(&mut r.p.view.app, (i as f32 * 0.1).sin() * 3.0, 0.5));
    put(&mut r, &near);
    took(&mut r, "zoom, 1.4 to 0.4", &|r, i| crate::ui::flow::touch::zoom(&mut r.p.view.app, if i % 160 < 80 { 0.985 } else { 1.0 / 0.985 }, 214.0, 400.0));
    let t = std::time::Instant::now();
    for _ in 0..200 {
        r.p.tick();
    }
    println!("a tick: {:.2} ms", t.elapsed().as_secs_f64() * 1e3 / 200.0);
}
