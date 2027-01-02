//! The plugins of this instance (docs/plugins.md): the `.wasm` files in its own folder, `$KORAT_HOME/plugins/<instance>`, read at start, and again when the manager
//! (store.rs) changed something there. What their nodes are goes into
//! the node library as if they were Korat's own, under `<plugin>.<node>`; where a node runs, its definition says (`on`): with the front end,
//! which fetches the plugin from here, or here.

use serde_json::{json, Map, Value};
use korat_plugin_host::source;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock, RwLock};

mod brings;
mod bundled;
pub(crate) mod pictures;

// The frontend and server accept the same manifests and register the same workflow keys.
include!("../../plugins/manager/src/manifest.rs");

static OFF: AtomicBool = AtomicBool::new(false);

/// Without plugins (`--disable-plugins`): said before the library is first asked for.
pub fn off() {
    OFF.store(true, Ordering::Relaxed);
}

static FOLDER: OnceLock<PathBuf> = OnceLock::new();

/// Where this instance's are: said once, before the library is first asked for (a program that runs no instance has none).
pub fn at(folder: PathBuf) {
    let _ = FOLDER.set(folder);
}

/// Open an instance after choosing its kernel library. The CLI can also
/// inspect arbitrary plugin directories with at(), without populating them.
pub fn instance_at(folder: PathBuf) -> anyhow::Result<()> {
    if FOLDER.get().is_none() {
        if !is_off() && crate::kernels::enabled() {
            bundled::install(&folder)?;
        }
        at(folder);
    }
    Ok(())
}

pub fn folder() -> Option<&'static std::path::Path> {
    FOLDER.get().map(PathBuf::as_path)
}

pub fn is_off() -> bool {
    OFF.load(Ordering::Relaxed)
}

/// Those in use. (What was in use before stays where it is, for a job that has it: there are few of them.)
static ALL: RwLock<Option<&'static Found>> = RwLock::new(None);

pub fn found() -> &'static Found {
    let now = *ALL.read().unwrap_or_else(|p| p.into_inner());
    now.unwrap_or_else(|| ALL.write().unwrap_or_else(|p| p.into_inner()).get_or_insert_with(|| Box::leak(Box::new(look()))))
}

/// Reads the folder again. Whether anything in it is another than before: then the node library is another too.
pub fn again() -> bool {
    let new = look();
    let ids = |f: &Found| (f.plugins.iter().map(|p| p.id.clone()).collect::<Vec<_>>(), f.wrong.clone());
    if ids(&new) == ids(found()) {
        return false;
    }
    *ALL.write().unwrap_or_else(|p| p.into_inner()) = Some(Box::leak(Box::new(new)));
    crate::nodes::forget();
    get_ready();
    true
}

/// Compiles, beside whatever else goes on, the plugins that run here: the first job with one does not wait for that (a second for a large one).
pub fn get_ready() {
    let _ = std::thread::Builder::new().name("plugins-ready".into()).spawn(|| {
        let f = found();
        for p in f.plugins.iter().filter(|p| p.name == pictures::NAME || f.here.iter().any(|(_, h)| h.plugin == p.id)) {
            if let Err(why) = korat_plugin_host::Plugin::load(&p.bytes, &p.id) {
                tracing::warn!("plugin {}: {why}", p.name);
            }
        }
    });
}

/// What the folder has.
fn look() -> Found {
    // (a test has the library this repository makes, whatever is installed on its machine)
    #[cfg(test)]
    if let Some(path) = std::env::var_os("KORAT_PICTURES_WASM") {
        let f = of(vec![("pictures.wasm".into(), read(std::path::Path::new(&path)))], true);
        assert!(f.wrong.is_empty(), "{:?}", f.wrong);
        assert_eq!(f.plugins[0].name, pictures::NAME);
        return f;
    }
    if cfg!(test) || is_off() {
        return Found::default();
    }
    let files = folder().and_then(|f| std::fs::read_dir(f).ok()).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|e| e == "wasm"));
    let mut files: Vec<(String, std::io::Result<Vec<u8>>)> = files.map(|p| (p.file_name().unwrap_or_default().to_string_lossy().into_owned(), read(&p))).collect();
    files.sort_by(|a, b| a.0.cmp(&b.0));
    let f = of(files, crate::kernels::enabled());
    for p in &f.plugins {
        tracing::info!("plugin {} {} ({} nodes)", p.name, p.says["version"].as_str().unwrap_or(""), p.nodes.len());
    }
    for (file, why) in &f.wrong {
        tracing::warn!("plugin {file}: {why}");
    }
    f
}

/// Whether this backend can use a plugin's file: why not.
pub fn check_in(dir: &std::path::Path, name: &str, bytes: Vec<u8>) -> Result<(), String> {
    parse_files(vec![(format!("{name}.wasm"), Ok(bytes))], crate::kernels::enabled(), false, Some(dir)).wrong.pop().map_or(Ok(()), |w| Err(w.1))
}

fn of(files: Vec<(String, std::io::Result<Vec<u8>>)>, engine: bool) -> Found {
    parse_files(files, engine, false, folder())
}

mod steps;
pub fn step_of(key: &str) -> Option<&'static str> {
    found().steps.iter().find(|s| s.0 == key).map(|s| s.1)
}
#[cfg(test)]
pub use steps::fixture_nodes;

/// `korat-serve plugins`: what is there, those that are switched off too, and what is wrong with the rest.
pub fn list() -> Value {
    let f = found();
    let lies = folder().map(crate::store::folder::all).unwrap_or_default();
    describe(folder(), f, &lies)
}

/// `GET /studio/plugins/{id}`: a plugin's file, for the front end that runs it.
pub async fn file(axum::extract::Path(id): axum::extract::Path<String>) -> axum::response::Response {
    use axum::http::{header, StatusCode};
    use axum::response::IntoResponse;
    match found().plugins.iter().find(|p| p.id == id) {
        Some(p) => ([(header::CONTENT_TYPE, "application/wasm"), (header::CACHE_CONTROL, "max-age=31536000, immutable")], p.bytes.to_vec()).into_response(),
        None => (StatusCode::NOT_FOUND, "no such plugin").into_response(),
    }
}

pub use here::{is_here, run};

/// Running a node here, as one of the graph's.
mod here {
    use super::*;
    use crate::graph::{Ctx, Inputs, Item, Node};
    use anyhow::{anyhow, bail, Result};
    use futures_util::StreamExt;
    use korat_plugin_host as host;
    use std::collections::BTreeMap;

    pub fn is_here(key: &str) -> Option<&'static Here> {
        found().here.iter().find(|(k, _)| k == key).map(|(_, h)| h)
    }

    fn pixels(img: &image::RgbaImage) -> host::Pixels {
        host::Pixels { w: img.width(), h: img.height(), px: Arc::new(img.as_raw().clone()) }
    }

    type Answer = Result<(Value, Vec<u8>), String>;
    type Asked = (Value, Vec<u8>, std::sync::mpsc::Sender<Answer>);

    /// What a plugin keeps on this side for a model that lies on the card: how it described it, its numbers.
    static KEPT: std::sync::Mutex<Kept> = std::sync::Mutex::new(Kept(Vec::new()));
    /// ... the latest last, of all plugins: so much and so many. What went is made anew
    #[derive(Default)]
    struct Kept(Vec<(String, (Value, Arc<Vec<u8>>))>);
    impl Kept {
        const BYTES: usize = 1 << 30;
        const MOST: usize = 512;
        fn insert(&mut self, key: String, v: (Value, Arc<Vec<u8>>)) {
            self.0.retain(|k| k.0 != key);
            self.0.push((key, v));
            let mut all: usize = self.0.iter().map(|k| k.1.1.len()).sum();
            while self.0.len() > 1 && (self.0.len() > Self::MOST || all > Self::BYTES) {
                all -= self.0.remove(0).1.1.len();
            }
        }
        fn get(&mut self, key: &str) -> Option<(Value, Arc<Vec<u8>>)> {
            let i = self.0.iter().position(|k| k.0 == key)?;
            let k = self.0.remove(i);
            self.0.push(k.clone());
            Some(k.1)
        }
    }

    /// A request of a function's to the engine: the sandbox let through what a plugin may ask (host `ENGINE`); the names are made the plugin's own here, and numbers go in files of the job's.
    /// What it gives is waited for apart: requests are sent as they come, so the card has the next one when it is through with this.
    async fn engine<'a>(ctx: &'a Ctx<'_>, h: &Here, session: &str, mut j: Value, with: Vec<u8>) -> Result<(String, impl std::future::Future<Output = Result<(Value, Vec<u8>)>> + 'a)> {
        let cmd = j["cmd"].as_str().unwrap_or("").to_owned();
        let key = format!("{}@{}/{}", h.name, &h.plugin[..h.plugin.len().min(16)], j["key"].as_str().unwrap_or(""));
        let (blob, out) = (ctx.file("plan.in"), ctx.file("plan.out"));
        let mut kept = None;
        if cmd.starts_with("plan_") {
            j["key"] = json!(key);
            let about = j.as_object_mut().and_then(|o| o.remove("about"));
            let card = j.as_object_mut().and_then(|o| o.remove("host")).and_then(|n| n.as_u64()).map_or(with.len(), |n| (n as usize).min(with.len()));
            if cmd == "plan_run" || about.is_some() {
                tokio::fs::write(&blob, &with[..card]).await?;
                j["blob"] = json!(blob);
            }
            kept = about.map(|a| (a, Arc::new(with[card..].to_vec())));
        }
        if cmd == "plan_run" {
            j["session"] = json!(session);
        }
        j["output"] = json!(out);
        let (op, begun) = ctx.engine_begin(j).await?;
        Ok((op, async move {
            let done = begun.end().await;
            let _ = tokio::fs::remove_file(&blob).await;
            let mut done = done?;
            if let Some(k) = kept {
                KEPT.lock().unwrap_or_else(|p| p.into_inner()).insert(key.clone(), k);
            }
            if cmd == "plan_model" && done["loaded"] == true {
                // (kept here, or else it is as good as gone: made anew)
                let k = KEPT.lock().unwrap_or_else(|p| p.into_inner()).get(&key);
                return Ok(match k {
                    Some((about, v)) => { done["about"] = about; (done, v.to_vec()) }
                    None => (json!({"loaded": false}), Vec::new()),
                });
            }
            let numbers = match tokio::fs::read(&out).await { Ok(b) => b, Err(_) => Vec::new() };
            let _ = tokio::fs::remove_file(&out).await;
            // (what is the backend's alone: ids, paths)
            for k in ["id", "event"] {
                done.as_object_mut().map(|o| o.remove(k));
            }
            Ok((done, numbers))
        }))
    }

    pub async fn run(ctx: &Ctx<'_>, n: &Node, ins: &Inputs<'_>, h: &'static Here) -> Result<Vec<Vec<Item>>> {
        if h.dialogue {
            return crate::speech::speak(ctx, ins, Some(h)).await;
        }
        let dirs = ctx.app.inst().dirs();
        let def = found().plugins.iter().flat_map(|p| &p.nodes).find(|d| d["key"] == n.ty.as_str()).ok_or_else(|| anyhow!("no node {}", n.ty))?;
        // (the wires of a node are its own inputs; everything else in its request is an option)
        let mut lists: BTreeMap<String, Vec<host::Value>> = BTreeMap::new();
        // (with what a function in the app handed on; of what only that can use it is sent nothing)
        let sound = |s: &Value| s["type"] == "audio" || s["type"].as_array().is_some_and(|t| t.iter().any(|t| t == "audio"));
        let slots: Vec<(String, bool, bool)> = def["in"].as_array().into_iter().chain(def["between"].as_array()).flatten().map(|s| (s["key"].as_str().unwrap_or("").to_owned(), s["type"] == "mask", sound(s))).collect();
        for (key, mask, sound) in &slots {
            let (key, mask, sound) = (key.as_str(), *mask, *sound);
            let mut l = Vec::new();
            for it in ins.list(key) {
                l.push(match it {
                    Item::Image(img) if mask => host::Value::Mask(host::Pixels { w: img.width(), h: img.height(), px: Arc::new(img.pixels().map(|p| p[0]).collect()) }),
                    Item::Image(img) => host::Value::Image(pixels(&img)),
                    Item::File(f) if f.mime == "image/png" => {
                        let img = image::load_from_memory(&f.bytes)?;
                        if mask { host::Value::Mask(host::Pixels { w: img.width(), h: img.height(), px: Arc::new(img.to_luma8().into_raw()) }) } else { host::Value::Image(pixels(&img.to_rgba8())) }
                    }
                    Item::Text(t) => host::Value::Text(t.to_string()),
                    it if sound => {
                        // (both sides of it, as it was recorded)
                        let (rate, planes) = crate::music::recorded(ctx, &it, key).await?;
                        let mut samples = Vec::with_capacity(planes.len() * planes[0].len());
                        for i in 0..planes[0].len() {
                            for p in &planes {
                                samples.push(p[i]);
                            }
                        }
                        host::Value::Audio(host::Audio { rate, channels: planes.len() as u32, samples })
                    }
                    it => bail!("\"{key}\" is connected to {}", it.kind()),
                });
            }
            if !l.is_empty() {
                lists.insert(key.to_owned(), l);
            }
        }
        let options: Map<String, Value> = n.inputs.iter().filter(|(k, _)| !lists.contains_key(*k) && ins.lit(k).is_some()).map(|(k, v)| (k.clone(), v.clone())).collect();
        let own = folder().unwrap_or(std::path::Path::new("")).join(&h.name);
        let (own2, dirs2) = (own.clone(), dirs.clone());
        let finds = host::Finds {
            whose: own.to_string_lossy().into_owned(),
            file: Some(Arc::new(move |p| match p {
                host::Place::Own(name) => Some(own.join(name)),
                host::Place::Models(list, name) => dirs.for_plugin(list, name),
                // (what is on the user's computer is there)
                host::Place::Inputs(_) | host::Place::Outputs(_) | host::Place::Picked(_) => None,
            })),
            list: Some(Arc::new(move |f| match f {
                host::Folder::Own => Some(host::files_in(&own2)),
                host::Folder::Models(list) => dirs2.list_for_plugin(list),
                host::Folder::Inputs | host::Folder::Outputs => None,
            })),
        };
        let count = lists.iter().filter(|(k, _)| !h.whole.contains(k)).map(|(_, l)| l.len()).max().unwrap_or(1);
        let one = |i: usize| host::Call { options: options.clone(), inputs: lists.iter().map(|(k, l)| (k.clone(), if h.whole.contains(k) { l.clone() } else { vec![l[i % l.len()].clone()] })).collect() };
        let (tell, mut asked) = tokio::sync::mpsc::channel::<Asked>(1);
        // (a sound while it is made, where the request wants that: the node's first)
        let (say, mut said) = tokio::sync::mpsc::unbounded_channel::<(u64, host::Audio)>();
        let listens = ins.f("stream").is_some_and(|n| n > 0.0);
        let first = h.outs.iter().position(|o| o == "audio").map(|_| "audio");
        let hears = first.filter(|_| listens).map(|name| Arc::new(move |call: usize, of: &str, from: u64, a: host::Audio| if call == 0 && of == name { let _ = say.send((from, a)); }) as Arc<dyn Fn(usize, &str, u64, host::Audio) + Send + Sync>);
        let mut works = host::Works {
            hears,
            send: Some(Arc::new(move |j, with| {
                let (back, answer) = std::sync::mpsc::channel();
                tell.blocking_send((j, with, back)).map_err(|_| "stopped".to_owned())?;
                Ok(Box::new(move || answer.recv().map_err(|_| "stopped".to_owned())?) as host::Waiting)
            })),
        };
        if !crate::kernels::enabled() {
            works.send = None;
        }
        let task = host::Task { node: h.function.clone(), bands: h.bands, finds, works, calls: (0..count).map(one).collect(), ..Default::default() };
        let plugin = found().plugins.iter().find(|p| p.id == h.plugin).ok_or_else(|| anyhow!("no such plugin"))?;
        // (dropped when the job is cancelled: whoever asks finds nobody there any more, and the plugin is stopped)
        let there = Arc::new(());
        let gone = Arc::downgrade(&there);
        let mut run = tokio::task::spawn_blocking(move || host::Plugin::load(&plugin.bytes, &plugin.id)?.run(&task, &|| gone.strong_count() == 0));
        // what the function asks of the engine is asked here, as any node's work is: in the job's order, stopped with it
        let session = format!("{}/{}", h.name, ctx.new_id("plan"));
        let mut used_engine = false;
        let mut under_way = futures_util::stream::FuturesUnordered::new();
        // (a cancel of the job stops the one at work; the function hears of it, and with its end the others go)
        let mut ops: Vec<String> = Vec::new();
        let since = std::time::Instant::now();
        let ms = move || since.elapsed().as_micros() as f64 / 1e3;
        let done = loop {
            ctx.set_op(ops.first().cloned());
            tokio::select! {
                done = &mut run => { tracing::debug!("{}.{}: over at {:.1} ms", h.name, h.function, ms()); break done }
                Some((j, with, back)) = asked.recv() => match { tracing::debug!("{}.{}: {:.1} ms: {} with {} bytes", h.name, h.function, ms(), j["cmd"].as_str().unwrap_or(""), with.len()); engine(ctx, h, &session, j, with).await } {
                    Ok((op, end)) => {
                        used_engine = true;
                        ops.push(op.clone());
                        under_way.push(async move {
                            let end = end.await.map_err(|e| format!("{e:#}"));
                            tracing::debug!("{:.1} ms: answered, {}", ms(), end.as_ref().map_or(String::new(), |e| e.0["timings"].to_string()));
                            let _ = back.send(end);
                            op
                        });
                    }
                    Err(e) => drop(back.send(Err(format!("{e:#}")))),
                },
                Some(op) = under_way.next(), if !under_way.is_empty() => ops.retain(|o| *o != op),
                Some((from, a)) = said.recv() => ctx.sound_of(&a.samples, from as usize, a.rate, a.channels as usize),
            }
        };
        while let Ok((from, a)) = said.try_recv() {
            ctx.sound_of(&a.samples, from as usize, a.rate, a.channels as usize);
        }
        drop(under_way);
        ctx.set_op(None);
        if used_engine {
            let _ = ctx.engine(json!({"cmd": "plan_end", "session": session})).await;
        }
        let made = done?.map_err(|e| anyhow!(e))?;
        drop(there);
        let mut out: Vec<Vec<Item>> = vec![Vec::new(); h.outs.len()];
        for mut given in made {
            for (k, to) in h.outs.iter().zip(&mut out) {
                for v in given.remove(k).unwrap_or_default() {
                    to.push(match v {
                        host::Value::Image(p) => Item::Image(Arc::new(image::RgbaImage::from_raw(p.w, p.h, Arc::unwrap_or_clone(p.px)).ok_or_else(|| anyhow!("{k}: no picture"))?)),
                        host::Value::Mask(p) => {
                            let bytes = crate::images::encode_png_grey(p.w, p.h, &p.px)?;
                            Item::File(Arc::new(crate::jobs::Output { bytes, mime: "image/png", width: p.w, height: p.h, seed: 0, params: Value::Null, timings: Value::Null }))
                        }
                        host::Value::Text(t) => Item::Text(t.into()),
                        host::Value::Number(n) => Item::Text(n.to_string().into()),
                        host::Value::Audio(a) => {
                            let channels = u16::try_from(a.channels).map_err(|_| anyhow!("{k}: a sound of {} channels", a.channels))?;
                            let bytes = crate::pcm::wav_of(&a.samples, a.rate, channels);
                            let params = json!({"seconds": a.samples.len() as f64 / f64::from(a.channels) / f64::from(a.rate), "sample_rate": a.rate, "channels": a.channels});
                            Item::File(Arc::new(crate::jobs::Output { bytes, mime: "audio/wav", width: 0, height: 0, seed: 0, params, timings: Value::Null }))
                        }
                        _ => bail!("{k}: a node on the backend gives pictures, masks, sounds, texts and numbers"),
                    });
                }
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A module that only says what it is.
    pub(crate) fn wasm(says: &Value) -> Vec<u8> {
        let body = says.to_string();
        let leb = |mut n: usize| { let mut v = vec![]; loop { let b = (n & 0x7f) as u8; n >>= 7; if n == 0 { v.push(b); return v } v.push(b | 0x80) } };
        let name = b"korat.plugin";
        let inner = [&[name.len() as u8], &name[..], body.as_bytes()].concat();
        [b"\0asm\x01\0\0\0\0", &leb(inner.len())[..], &inner].concat()
    }
    /// A plugin's file as this backend loads it.
    pub(crate) fn of_file(p: &std::path::Path) -> Plugin {
        let mut f = of(vec![("a.wasm".into(), read(p))], true);
        assert!(f.wrong.is_empty(), "{:?}", f.wrong);
        f.plugins.remove(0)
    }
    fn one(node: Value, engine: bool) -> Result<(Value, Option<Here>), String> {
        let mut f = of(vec![("a.wasm".into(), Ok(wasm(&json!({"name": "a", "nodes": [node]}))))], engine);
        match f.wrong.pop() {
            Some(w) => Err(w.1),
            None => Ok((f.plugins.remove(0).nodes.remove(0), f.here.pop().map(|h| h.1))),
        }
    }

    #[test]
    fn official_ids_preserve_workflow_keys() {
        for (plugin, local, wire) in [
            ("language-models", "text-gen", "text-gen"),
            ("picture-and-video", "sample", "sample"),
            ("drama-3", "speak", "drama3.speak"),
            ("qwen3-tts", "speak", "qwen-tts.speak"),
            ("picture-and-video-model-executor", "sample", "sample"),
            ("language-model-executor", "text-gen", "text-gen"),
            ("kokoro-model-executor", "speak", "kokoro.speak"),
            ("community", "speak", "community.speak"),
        ] {
            for key in [local, wire] {
                let mut detail = super::NodeDetail { key: key.into(), title: "Test".into(), en: String::new() };
                assert!(detail.qualify(plugin));
                assert_eq!(detail.key, wire);
            }
        }
    }

    #[test]
    fn a_plugin_s_nodes_stand_beside_korat_s_own() {
        let says = json!({"name": "film", "version": "1.0.0", "words": {"en": {"颗粒": "Grain", "加载图像": "not this"}}, "nodes": [{"key": "grain", "title": "颗粒", "category": "胶片", "in": [{"key": "image", "type": "image"}], "run": {"plugin": "grain", "bands": 2}}]});
        let f = of(vec![("b.wasm".into(), Ok(b"MZ".to_vec())), ("film.wasm".into(), Ok(wasm(&says))), ("film2.wasm".into(), Ok(wasm(&says)))], true);
        assert_eq!(f.wrong.iter().map(|w| w.0.as_str()).collect::<Vec<_>>(), ["b.wasm", "film2.wasm"]);
        let mut all = json!({"nodes": [{"key": "own"}], "categories": ["图像"], "words": {"en": {"加载图像": "Load Image"}}});
        put(&mut all, &f);
        assert_eq!(all["nodes"][1]["key"], "film.grain");
        assert_eq!(all["nodes"][1]["run"], json!({"plugin": "grain", "bands": 2, "module": f.plugins[0].id}));
        assert_eq!((&all["categories"], &all["words"]["en"]), (&json!(["图像", "胶片"]), &json!({"加载图像": "Load Image", "颗粒": "Grain", "插件": "Plugins"})));
        assert_eq!((all["plugins"][0]["name"].as_str(), all["plugins_wrong"].as_array().unwrap().len()), (Some("film"), 2));
        // (without any, a library is what it was)
        let mut bare = json!({"nodes": []});
        put(&mut bare, &Found::default());
        assert_eq!(bare["nodes"], json!([]));
    }

    #[test]
    fn a_node_says_where_it_runs() {
        let n = |more: Value| { let mut n = json!({"key": "x", "title": "X", "in": [{"key": "image", "type": "image"}], "out": [{"key": "image", "type": "image"}], "options": [{"key": "weights", "kind": "choice", "from": "models.plugin_models"}]}); for (k, v) in more.as_object().unwrap() { n[k] = v.clone(); } n };
        let (d, here) = one(n(json!({})), true).unwrap();
        assert!(here.is_none() && d["run"]["plugin"] == "x" && d["category"] == "插件");
        let there = n(json!({"run": {"plugin": "infer", "on": "backend", "whole": ["image"]}}));
        let (d, here) = one(there.clone(), true).unwrap();
        assert_eq!(d["run"], json!({"backend": "a.x"}));
        let here = here.unwrap();
        assert_eq!((here.function.as_str(), here.name.as_str(), &here.whole[..]), ("infer", "a", &["image".to_owned()][..]));
        // both sides in one node: here, there, and here again, with something handed on between them
        let both = n(json!({"between": [{"key": "small", "type": "image"}], "in": [{"key": "film", "type": "video"}], "run": [{"plugin": "prepare", "reads": ["outputs"]}, {"plugin": "infer", "on": "backend", "whole": ["small"]}, {"plugin": "finish", "on": "app", "bands": 2}]}));
        let (d, here) = one(both.clone(), true).unwrap();
        let id = d["run"][0]["module"].clone();
        assert_eq!(d["run"], json!([{"plugin": "prepare", "reads": ["outputs"], "module": id}, {"backend": "a.x"}, {"plugin": "finish", "bands": 2, "module": id}]));
        assert_eq!(here.unwrap().outs, ["image", "small"]);
        // A backend step alone does not require a kernel library.
        let mut z = both;
        z["key"] = json!("z");
        let says = json!({"name": "a", "nodes": [there, z, {"key": "y", "title": "Y", "out": [{"key": "image", "type": "image"}]}]});
        let f = of(vec![("a.wasm".into(), Ok(wasm(&says)))], false);
        assert!(f.wrong.is_empty() && f.here.len() == 2 && f.plugins[0].nodes.len() == 3 && f.plugins[0].left.is_empty(), "{:?}", f.wrong);
        // (a file option is the system's dialog, where there is somebody to pick)
        let picks = json!({"options": [{"key": "f", "name": "F", "kind": "file"}]});
        assert_eq!(one(n(picks.clone()), true).unwrap().0["options"][0], json!({"key": "f", "name": "F", "kind": "button", "opens": "pick"}));
        assert!(one(n(json!({"run": {"plugin": "x", "on": "backend"}, "options": picks["options"]})), true).unwrap_err().contains("user's computer"));
        assert!(one(n(json!({"run": {"plugin": "x", "on": "app"}})), true).unwrap().1.is_none());
        let asks = json!({"in": [], "options": [{"key": "q", "name": "Q", "kind": "text"}], "run": {"plugin": "a", "net": ["https://a.com/x"]}});
        let (made, _) = one(n(asks), true).unwrap();
        assert_eq!((&made["options"][0]["socket"], &made["run"]["net"]), (&json!(false), &json!(["https://a.com/x"])));
        let link = json!({"options": [{"key": "site", "name": "Site", "kind": "link", "url": "https://github.com/korat-org/Korat"}]});
        assert_eq!(one(n(link), true).unwrap().0["options"][0], json!({"key": "site", "name": "Site", "kind": "button", "opens": "link", "url": "https://github.com/korat-org/Korat"}));
        let loras = json!({"options": [{"key": "loras", "name": "LoRA", "kind": "loras", "from": "models.loras"}], "run": {"plugin": "x", "on": "backend"}});
        assert_eq!(one(n(loras.clone()), true).unwrap().0["options"], loras["options"]);
        for (bad, why) in [
            (json!({"options": [{"key": "worn", "kind": "loras", "from": "models.loras"}]}), "is called loras"), (json!({"options": [{"key": "loras", "kind": "loras"}]}), "is called loras"), (json!({"options": [{"key": "loras", "kind": "loras", "from": "models.loras", "row": []}]}), "no row"),
            (json!({"run": {"plugin": "x", "on": "moon"}}), "on: app"), (json!({"run": {"plugin": "x", "on": "agent"}}), "on: app"), (json!({"run": {"plugin": "x", "on": ["app", "backend"]}}), "on: app"),
            // (a node, a plugin is on no side: its functions are)
            (json!({"on": "backend"}), "no on"), (json!({"run": [{"plugin": "x", "on": "backend"}, {"plugin": "y", "on": "backend"}]}), "one step at most"), (json!({"run": [{"plugin": "x", "on": "backend"}, {"backend": "text-gen"}]}), "one step at most"),
            (json!({"run": {"plugin": "x", "on": "backend", "reads": ["outputs"]}}), "with the app"), (json!({"run": {"plugin": "x", "reads": ["models"]}}), "reads: inputs"), (json!({"run": {"plugin": "x", "reads": "outputs"}}), "reads: inputs"), (json!({"between": [{"key": "f", "type": "file"}]}), "gives"), (json!({"title": ""}), "no title"),
            (json!({"run": {"plugin": "x", "whole": ["y"]}}), "no input y"),
            // (data that is a file, which could be anything)
            (json!({"out": [{"key": "v", "type": "video"}]}), "gives"), (json!({"out": [{"key": "v", "type": "file"}]}), "gives"), (json!({"out": [{"key": "v", "type": ["image", "splat"]}]}), "gives"),
            (json!({"run": {"plugin": "x", "data": ["image"]}}), "take a mesh"), (json!({"run": {"plugin": "x", "data": "mesh"}}), "take a mesh"),
            (json!({"run": {"plugin": "x", "bands": 9999}}), "bands"), (json!({"run": {"service": "tool"}}), "run:"), (json!({"run": {"api": "custom"}}), "run:"),
            (json!({"run": [{"plugin": "x"}, {"app": "image.resize"}, {"plugin": "x"}]}), "run:"), (json!({"in": [{"key": "m", "type": "model"}]}), "\"model\""),
            (json!({"run": {"plugin": "x", "on": "backend"}, "in": [{"key": "s", "type": "video"}]}), "on the backend"), (json!({"key": "../x"}), "key"),
            // (ways out other than its outputs)
            (json!({"options": [{"key": "a", "name": "a", "kind": "button", "opens": "link", "link": "v.b"}]}), "no "),
            // (the network, and something of its user's beside it)
            (json!({"in": [{"key": "text", "type": "text"}], "run": {"plugin": "a", "net": ["https://a.com/x"]}}), "sees what is typed"), (json!({"in": [], "run": [{"app": "image.resize"}, {"plugin": "a", "net": ["https://a.com/x"]}]}), "sees what is typed"),
            (json!({"in": [], "written": {"option": "a", "type": "text"}, "options": [{"key": "a", "name": "a", "kind": "text"}], "run": {"plugin": "a", "net": ["https://a.com/x"]}}), "sees what is typed"),
            (json!({"in": [], "options": [{"key": "a", "name": "a", "kind": "file"}], "run": {"plugin": "a", "net": ["https://a.com/x"]}}), "no files"), (json!({"in": [], "options": [{"key": "a", "name": "a", "kind": "choice", "from": "models.loras"}], "run": {"plugin": "a", "net": ["https://a.com/x"]}}), "no files"),
            (json!({"in": [], "options": [{"key": "a", "name": "a", "kind": "text", "socket": true}], "run": {"plugin": "a", "net": ["https://a.com/x"]}}), "no files"), (json!({"run": {"plugin": "a", "on": "backend", "net": ["https://a.com/x"]}}), "with the app"),
            (json!({"run": {"plugin": "a", "net": ["https://a.com/x?y="]}}), "written out"), (json!({"run": {"plugin": "a", "net": ["http://a.com/x"]}}), "written out"), (json!({"run": {"plugin": "a", "net": ["https://192.168.1.1/x"]}}), "written out"), (json!({"run": {"plugin": "a", "net": []}}), "1 to 16"),
            // (a link with something of its user's in it, or in whether it is there)
            (json!({"options": [{"key": "a", "name": "a", "kind": "link", "link": "{'url': v.b}"}]}), "no link"), (json!({"options": [{"key": "a", "name": "a", "kind": "link", "url": "https://a.com", "show": "v.b == 'x'"}]}), "no show"),
            (json!({"options": [{"key": "a", "name": [["v.b", "x"], "y"], "kind": "link", "url": "https://a.com"}]}), "written out"), (json!({"options": [{"key": "a", "name": "a", "kind": "link", "url": "https://github.com@evil.com"}]}), "written out"),
            (json!({"options": [{"key": "a", "name": "a", "kind": "link", "url": "http://a.com"}]}), "written out"), (json!({"options": [{"key": "a", "kind": "link", "url": "https://a.com"}]}), "written out"), (json!({"options": [{"key": "a", "kind": "button"}]}), "not \"button\""),
            (json!({"options": [{"key": "a", "kind": "choice", "from": "keys"}]}), "keys"), (json!({"options": [{"key": "a", "kind": "text", "opens": "address"}]}), "no opens"),
            (json!({"in": [{"key": "g", "type": "any", "every": true}]}), "no every"), (json!({"in": [{"key": "g", "type": "gateway"}]}), "gateway"), (json!({"renews": "loras"}), "no renews"), (json!({"ends": true}), "no ends"),
        ] {
            let e = one(n(bad.clone()), true).unwrap_err();
            assert!(e.contains(why), "{bad}: {e}");
        }
    }
}
