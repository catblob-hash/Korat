//! Compressing a model: asked for with a right click on it in the side panel's list, run by the backend as a job of its queue
//! (`/studio/compress`, backend/src/packing.rs), shown in the queue's panel beside the runs. The model stays what it is, under its own name; only
//! "（已压缩）" stands behind it then, wherever it is named.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use fluent::el::repaint;
use serde_json::{Value, json};

use crate::app::App;
use crate::conn::cancel_remote;
use crate::net::Endpoint;

/// How one goes.
#[derive(Clone, Debug, PartialEq)]
pub enum State {
    Waits,
    /// Since when, and how much of it is done (of 1).
    Runs(std::time::Instant, f32),
    /// The sizes before and after, in bytes.
    Done(u64, u64),
    Stopped,
    Failed(String),
}

#[derive(Clone, Debug)]
pub struct Compression {
    pub no: u64,
    /// The instance whose model it is.
    pub of: Option<u64>,
    pub name: String,
    pub state: State,
    stop: Arc<AtomicBool>,
}

impl Compression {
    pub fn over(&self) -> bool {
        !matches!(self.state, State::Waits | State::Runs(..))
    }
}

/// Those of the instance that is open.
pub fn here(app: &App) -> impl Iterator<Item = &Compression> {
    app.compressions.iter().filter(|c| c.of == app.open)
}

/// Whether a model of a list can be compressed (a backend that does not do it says nothing of it).
pub fn can(entry: &Value) -> bool {
    entry["compressible"] == true
}

/// Whether it is.
pub fn is(entry: &Value) -> bool {
    entry["compressed"] == true
}

/// What stands behind its name then. (By itself where the name may have to be cut short.)
pub fn mark() -> String {
    marked(String::new())
}

pub fn marked(name: String) -> String {
    format!("{name}{}", crate::i18n::tr("（已压缩）"))
}

fn set(app: &mut App, no: u64, state: State) {
    if let Some(c) = app.compressions.iter_mut().find(|c| c.no == no) {
        c.state = state;
    }
    repaint();
}

/// Queues a model (`kind`: the list it is of), and opens the queue's panel.
pub fn start(app: &mut App, kind: &str, name: &str) {
    app.queue_open = true;
    if here(app).any(|c| c.name == name && !c.over()) {
        return repaint();
    }
    let body = json!({"kind": kind, "name": name});
    begin(app, name, move |ep| ep.post_json("/studio/compress", &body).and_then(|v| v["id"].as_str().map(str::to_owned).ok_or_else(|| "服务端的队列没有回答".to_owned())));
}

/// One the backend queued by itself: a model that came as its publisher has it (backend/src/store.rs).
pub fn follow(app: &mut App, name: &str, job: String) {
    begin(app, name, move |_| Ok(job));
}

/// Has it in the panel, and follows the job (`asked`: how that is known).
fn begin(app: &mut App, name: &str, asked: impl FnOnce(&Endpoint) -> Result<String, String> + Send + 'static) {
    let Some(ep) = app.conn.endpoint.clone() else { return };
    let no = app.compressions.iter().map(|c| c.no).max().unwrap_or(0) + 1;
    let stop = Arc::new(AtomicBool::new(false));
    app.compressions.push(Compression { no, of: app.open, name: name.to_owned(), state: State::Waits, stop: stop.clone() });
    repaint();
    app.spawn(move |task| {
        let mut end = None;
        let failed = match asked(&ep) {
            Err(e) => Some(crate::i18n::from_backend(&e)),
            Ok(id) => {
                let told = Arc::new(AtomicBool::new(false));
                // (its stop is asked for from the panel at any time, between two events too)
                let watch = {
                    let (ep, id, told, stop) = (ep.clone(), id.clone(), told.clone(), stop.clone());
                    std::thread::spawn(move || {
                        while !told.load(Ordering::SeqCst) {
                            if stop.load(Ordering::SeqCst) {
                                return cancel_remote(&ep, &id);
                            }
                            std::thread::sleep(std::time::Duration::from_millis(100));
                        }
                    })
                };
                let mut since = None;
                let r = ep.get_sse(&format!("/studio/generations/{id}/events"), |event, data| {
                    let v: Value = serde_json::from_str(data).unwrap_or(Value::Null);
                    match event {
                        "stage" => {
                            let from = *since.get_or_insert_with(std::time::Instant::now);
                            let part = v["done"].as_f64().unwrap_or(0.0) / v["all"].as_f64().unwrap_or(1.0).max(1.0);
                            task.post(move |app| set(app, no, State::Runs(from, part as f32)));
                        }
                        "done" => {
                            let sum = |k: &str| v["files"].as_array().into_iter().flatten().filter_map(|f| f[k].as_u64()).sum::<u64>();
                            end = Some(State::Done(sum("bytes"), sum("packed")));
                        }
                        "cancelled" => end = Some(State::Stopped),
                        "error" => end = Some(State::Failed(v["message"].as_str().map(crate::i18n::from_backend).unwrap_or_else(|| "出错了".to_owned()))),
                        _ => {}
                    }
                    end.is_none()
                });
                told.store(true, Ordering::SeqCst);
                let _ = watch.join();
                end.is_none().then(|| r.err().unwrap_or_else(|| "服务端没给结果就断开了".into()))
            }
        };
        let state = end.or(failed.map(State::Failed)).unwrap_or(State::Stopped);
        task.post(move |app| {
            set(app, no, state);
            crate::conn::load_models(app);
        });
    });
}

pub fn stop(app: &mut App, no: u64) {
    if let Some(c) = app.compressions.iter().find(|c| c.no == no) {
        c.stop.store(true, Ordering::SeqCst);
    }
    repaint();
}

/// Those that are over leave the panel.
pub fn forget(app: &mut App) {
    app.compressions.retain(|c| !c.over());
    repaint();
}

/// One as it is told to be (the demo's, the tests').
pub fn put(app: &mut App, name: &str, state: State) {
    let no = app.compressions.len() as u64 + 1;
    app.compressions.push(Compression { no, of: app.open, name: name.into(), state, stop: Default::default() });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn app() -> App {
        let dir = std::env::temp_dir().join(format!("korat-compress-test-{}-{:?}", std::process::id(), std::thread::current().id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut app = App::new(dir, Arc::new(|| {}));
        app.demo = true;
        crate::demo::load(&mut app, "graph-empty").unwrap();
        app
    }

    /// A compressed model says so behind its name wherever it is shown, and is still chosen by its own.
    #[test]
    fn a_compressed_model_keeps_its_name() {
        let mut app = app();
        app.graph.nodes.clear();
        let entry = |name: &str, k: &str| json!({"name": name, "role": "dit", "family": "qwen", "format": "bf16", k: true});
        app.conn.models = json!({"diffusion_models": [entry("a/one.safetensors", "compressed"), entry("two.safetensors", "compressible")], "loras": [], "vae": [], "text_encoders": []}).into();
        let load = app.graph.add(crate::graph::Op::named("load-model"), 0.0, 0.0);
        let words = |app: &App, v: &str| crate::graph::choice_words(app, app.graph.node(load).unwrap(), "dit", v);
        assert_eq!((words(&app, "a/one.safetensors"), words(&app, "two.safetensors"), words(&app, "")), (marked("a/one.safetensors".into()), "two.safetensors".into(), String::new()));
        assert_eq!(marked("x".into()), if crate::i18n::tr("压缩").as_ref() == "压缩" { "x（已压缩）" } else { "x (compressed)" });
        let l = app.conn.models["diffusion_models"].as_array().unwrap().clone();
        assert_eq!((can(&l[0]), can(&l[1]), is(&l[0]), is(&l[1])), (false, true, true, false));
        assert_eq!(format!("x{}", mark()), marked("x".into()));
        // another telling: another answer
        app.conn.models = json!({"diffusion_models": [entry("two.safetensors", "compressed")]}).into();
        assert_eq!((words(&app, "a/one.safetensors"), words(&app, "two.safetensors")), ("a/one.safetensors".into(), marked("two.safetensors".into())));
    }

    /// In the queue's panel: those of the open instance, counted while they are not over, and cleared away with the runs.
    #[test]
    fn they_are_in_the_queue() {
        let mut app = app();
        let runs = crate::ui::queue::active(&app);
        put(&mut app, "a", State::Waits);
        put(&mut app, "b", State::Runs(std::time::Instant::now(), 0.4));
        put(&mut app, "c", State::Done(20, 13));
        put(&mut app, "d", State::Failed("x".into()));
        app.compressions.push(Compression { no: 9, of: Some(987), name: "another instance's".into(), state: State::Waits, stop: Default::default() });
        assert_eq!((here(&app).count(), crate::ui::queue::active(&app)), (4, runs + 2));
        stop(&mut app, 2);
        assert!(app.compressions[1].stop.load(Ordering::SeqCst) && !app.compressions[0].stop.load(Ordering::SeqCst));
        forget(&mut app);
        assert_eq!(app.compressions.iter().map(|c| c.name.as_str()).collect::<Vec<_>>(), ["a", "b", "another instance's"]);
    }
}
