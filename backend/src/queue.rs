//! The instance's one queue, which both layers of requests share. The local layer (the loopback studio address,
//! reached over an ssh tunnel, and the admin socket) switches to a setup: a task, its models, LoRAs and prompt
//! enhancer. The inference layer (generations, prompt enhancement: the inference API, and the same calls on the
//! loopback address) runs on whatever the queue last switched to. Everything runs in the order it came in:
//!
//! - a switch waits for every job before it to finish, then checks its setup (an error leaves nothing to run on, so
//!   what was queued after it fails instead of running on the models before);
//! - a generation runs on the setup of the last switch before it; in concurrent mode consecutive ones run together
//!   (their steps stacked) up to max_active, in single mode one at a time;
//! - a batch (`push` with several items: a front end's switch and the jobs on it) goes in whole, nothing of another
//!   request between its items.
//!
//! Which models are loaded is the queue's state at run time, never configuration: an instance starts with none.

use crate::api;
use crate::instance::{Instance, Mode};
use crate::jobs::GenerateRequest;
use crate::pe::PeRequest;
use crate::state::{Active, App};
use crate::studio::{self, Setup};
use anyhow::Result;
use image::RgbaImage;
use serde_json::{json, Value};
use std::collections::HashSet;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use tokio::sync::{mpsc, oneshot, Notify};

pub enum Work {
    /// (the local layer's) run what comes after on this setup
    Switch(Setup),
    Generate(GenerateRequest),
    /// (the local layer's) a workflow's generation nodes, run node by node (graph.rs); needs no switch
    Graph(crate::graph::Prompt),
    /// a prompt enhancement by the setup's prompt enhancer: its events go to the channel
    Enhance(PeRequest, Vec<RgbaImage>, mpsc::UnboundedSender<Value>),
    /// a chat (the OpenAI / Anthropic endpoints) on a language model the engine runs; needs no switch
    Chat(crate::openai::PeChat),
    /// a chat on korat-llm (a service, or a language model folder by name); needs no switch. Consecutive ones run
    /// together (korat-llm batches them), whatever max_active is
    Llm(crate::openai::LlmChat),
    /// a model compressed (packing.rs); needs no switch
    Pack(crate::packing::Ask),
    /// let go of loaded models: all | te | dit | vae | cache (the setup stays: the next job loads what it needs)
    Free(String),
    /// (the admin socket's) stop the engine: it starts again with the next job
    StopEngine,
    /// (the admin socket's) new settings for the process: mode, max_active, ...; persisted when asked
    Settings(Instance, bool, oneshot::Sender<Result<Value>>),
}

pub struct Queue {
    tx: mpsc::UnboundedSender<(String, Work)>,
    rx: Mutex<Option<mpsc::UnboundedReceiver<(String, Work)>>>,
    /// queued and not started yet
    waiting: Mutex<HashSet<String>>,
    /// cancelled before they started: dropped when their turn comes
    cancelled: Mutex<HashSet<String>>,
    /// held while a batch goes in
    order: Mutex<()>,
}

impl Default for Queue {
    fn default() -> Self {
        let (tx, rx) = mpsc::unbounded_channel();
        Self { tx, rx: Mutex::new(Some(rx)), waiting: Default::default(), cancelled: Default::default(), order: Mutex::new(()) }
    }
}

impl Queue {
    /// Puts items at the end, in order, as one piece.
    pub fn push(&self, items: Vec<(String, Work)>) {
        let _whole = self.order.lock().unwrap();
        let mut waiting = self.waiting.lock().unwrap();
        for (id, work) in items {
            waiting.insert(id.clone());
            let _ = self.tx.send((id, work));
        }
    }

    /// Takes a job out before it starts: true when it had not started (it will not), false when it has.
    pub fn cancel(&self, id: &str) -> bool {
        // (looked up and marked in one: its turn may come in between)
        let waiting = self.waiting.lock().unwrap();
        let there = waiting.contains(id);
        if there {
            self.cancelled.lock().unwrap().insert(id.to_owned());
        }
        there
    }

    /// Its turn has come: false when it was cancelled.
    fn start(&self, id: &str) -> bool {
        let mut waiting = self.waiting.lock().unwrap();
        waiting.remove(id);
        !self.cancelled.lock().unwrap().remove(id)
    }

    pub fn waiting(&self) -> usize {
        self.waiting.lock().unwrap().len()
    }
}

/// Jobs running, and a wake-up when one ends.
#[derive(Default)]
struct Busy {
    n: AtomicUsize,
    /// those of them that are chats on korat-llm
    llm: AtomicUsize,
    changed: Notify,
}

/// What a job that runs alone counts in `n`: nothing starts beside it.
const ALONE: usize = 1 << 20;

struct Slot(Arc<Busy>, bool, usize);
impl Drop for Slot {
    fn drop(&mut self) {
        if self.1 {
            self.0.llm.fetch_sub(1, Ordering::SeqCst);
        }
        self.0.n.fetch_sub(self.2, Ordering::SeqCst);
        self.0.changed.notify_waiters();
    }
}

impl Busy {
    /// Until `go` holds of how many run, and how many of them are chats on korat-llm.
    async fn until(&self, go: impl Fn(usize, usize) -> bool) {
        loop {
            let ended = self.changed.notified();
            tokio::pin!(ended);
            ended.as_mut().enable();
            if go(self.n.load(Ordering::SeqCst), self.llm.load(Ordering::SeqCst)) {
                return;
            }
            ended.await;
        }
    }

    fn take(self: &Arc<Self>) -> Slot {
        self.n.fetch_add(1, Ordering::SeqCst);
        Slot(self.clone(), false, 1)
    }

    fn take_alone(self: &Arc<Self>) -> Slot {
        self.n.fetch_add(ALONE, Ordering::SeqCst);
        Slot(self.clone(), false, ALONE)
    }

    fn take_llm(self: &Arc<Self>) -> Slot {
        self.llm.fetch_add(1, Ordering::SeqCst);
        self.n.fetch_add(1, Ordering::SeqCst);
        Slot(self.clone(), true, 1)
    }
}

/// The setup the queue runs on.
struct Current {
    key: String,
    setup: Setup,
    active: Arc<Active>,
}

fn key_of(s: &Setup) -> String {
    serde_json::to_string(s).unwrap_or_default()
}

/// Runs the queue (for as long as the instance runs).
pub async fn run(app: Arc<App>) {
    let Some(mut rx) = app.queue.rx.lock().unwrap().take() else { return };
    let busy = Arc::new(Busy::default());
    let mut current: Option<Current> = None;
    // why there is nothing to run on, when a switch failed
    let mut failed: Option<String> = None;
    while let Some((id, work)) = rx.recv().await {
        // (what a job waits for: a free slot for a generation, only its like running for a chat on korat-llm, which
        // has the GPU to itself, nothing running for the rest)
        // (a node on korat-llm ends the engine's process: not under others)
        let alone = match &work {
            Work::Graph(p) => match crate::graph::outline(p) {
                Some(p) => {
                    let app = app.clone();
                    tokio::task::spawn_blocking(move || crate::graph::wants_llm(&app, &p)).await.unwrap_or(false)
                }
                None => false,
            },
            _ => false,
        };
        let alongside = !alone && matches!(work, Work::Generate(_) | Work::Graph(_) | Work::Enhance(..) | Work::Chat(_));
        let k = if alongside { slots(&app) } else { 1 };
        if matches!(work, Work::Llm(_)) {
            busy.until(|n, llm| n == llm).await;
        } else {
            busy.until(|n, llm| llm == 0 && n < k).await;
        }
        if !app.queue.start(&id) {
            match work {
                Work::Enhance(_, _, tx) => {
                    let _ = tx.send(json!({"event": "error", "id": id, "message": "cancelled"}));
                }
                Work::Settings(_, _, reply) => {
                    let _ = reply.send(Err(anyhow::anyhow!("cancelled")));
                }
                Work::Chat(c) => c.cancelled(),
                Work::Llm(c) => c.cancelled(),
                _ => {}
            }
            continue;
        }
        match work {
            Work::Switch(setup) => {
                app.job_event(&id, json!({"event": "started", "id": id}));
                let key = key_of(&setup);
                let r = match &current {
                    Some(c) if c.key == key => Ok(c.active.clone()),
                    _ => studio::active_for(&app, &setup).await,
                };
                match r {
                    Ok(a) => {
                        failed = None;
                        let done = json!({"event": "done", "id": id, "object": "switch", "setup": studio::setup_json(&a), "describe": a.describe()});
                        current = Some(Current { key, setup, active: a });
                        app.job_event(&id, done);
                    }
                    Err(e) => {
                        let msg = format!("{e:#}");
                        tracing::warn!("switch {id} failed: {msg}");
                        current = None;
                        failed = Some(msg.clone());
                        fail(&app, &id, msg);
                    }
                }
            }
            Work::Generate(req) => {
                let Some(a) = current.as_ref().map(|c| c.active.clone()) else {
                    fail(&app, &id, nothing_to_run(&failed));
                    continue;
                };
                let slot = if alone { busy.take_alone() } else { busy.take() };
                let (app2, id2) = (app.clone(), id.clone());
                ended(&app, id, slot, async move { api::run_generation(&app2, a, &id2, req).await });
            }
            Work::Graph(p) => {
                let slot = if alone { busy.take_alone() } else { busy.take() };
                let (app2, id2) = (app.clone(), id.clone());
                ended(&app, id, slot, async move { crate::graph::run_job(&app2, &id2, p).await });
            }
            Work::Pack(ask) => {
                // (the card, the link and the drive are all its own meanwhile)
                let slot = busy.take_alone();
                let (app2, id2) = (app.clone(), id.clone());
                ended(&app, id, slot, async move { crate::packing::run(&app2, &id2, ask).await });
            }
            Work::Enhance(req, imgs, tx) => {
                let Some(a) = current.as_ref().map(|c| c.active.clone()) else {
                    let _ = tx.send(json!({"event": "error", "id": id, "message": nothing_to_run(&failed)}));
                    continue;
                };
                let slot = busy.take();
                let app = app.clone();
                tokio::spawn(async move {
                    api::run_enhance(&app, a, &id, req, imgs, tx).await;
                    drop(slot);
                });
            }
            Work::Chat(c) => {
                let slot = busy.take();
                let app = app.clone();
                tokio::spawn(async move {
                    crate::openai::run_pe_chat(&app, &id, c).await;
                    drop(slot);
                });
            }
            Work::Llm(c) => {
                let slot = busy.take_llm();
                let app = app.clone();
                tokio::spawn(async move {
                    crate::openai::run_llm_chat(&app, c).await;
                    drop(slot);
                });
            }
            Work::Free(what) => {
                app.job_event(&id, json!({"event": "started", "id": id}));
                if what == "all" {
                    // (korat-llm's GPU memory too: it starts again with the next text generation on it)
                    app.engine.stop_llm().await;
                }
                let r = if app.engine.running().await {
                    app.engine.run(json!({"cmd": "unload", "id": id, "what": what}), |_| {}).await.map(|_| ())
                } else {
                    Ok(())
                };
                match r {
                    Ok(()) => app.job_event(&id, json!({"event": "done", "id": id, "object": "free", "unloaded": what})),
                    Err(e) => fail(&app, &id, format!("{e:#}")),
                }
            }
            Work::StopEngine => {
                app.job_event(&id, json!({"event": "started", "id": id}));
                app.engine.stop_llm().await;
                app.engine.stop().await;
                app.job_event(&id, json!({"event": "done", "id": id, "object": "engine", "stopped": true}));
            }
            Work::Settings(inst, persist, reply) => {
                let r = settings(&app, inst, persist).await;
                // the setup again on the new settings (they are part of it: mode, LoRA handling)
                if r.is_ok() {
                    if let Some(c) = current.take() {
                        match studio::active_for(&app, &c.setup).await {
                            Ok(a) => current = Some(Current { active: a, ..c }),
                            Err(e) => failed = Some(format!("{e:#}")),
                        }
                    }
                }
                let _ = reply.send(r);
            }
        }
    }
}

/// Runs a job to its end. One that breaks off (a fault in this program) ends with an error: who waits for it is told, and it does not count as running for ever.
fn ended(app: &Arc<App>, id: String, slot: Slot, work: impl std::future::Future<Output = ()> + Send + 'static) {
    let app = app.clone();
    tokio::spawn(async move {
        let r = tokio::spawn(work).await;
        app.graph.gone(&id);
        if r.is_err() && app.jobs.lock().unwrap().get(&id).is_some_and(|j| j.finished.is_none()) {
            fail(&app, &id, "an internal error (the backend's log has it)".into());
        }
        drop(slot);
    });
}

/// How many generations may run at once.
fn slots(app: &App) -> usize {
    let inst = app.inst();
    if inst.mode == Mode::Concurrent { inst.max_active.max(1) as usize } else { 1 }
}

fn nothing_to_run(failed: &Option<String>) -> String {
    match failed {
        Some(e) => format!("no models to run on: the switch before this job failed ({e})"),
        None => "no models to run on: switch to a setup first (the local interface: POST /studio/switch or /studio/queue, or korat-serve ctl <name> switch)".into(),
    }
}

fn fail(app: &App, id: &str, msg: String) {
    if let Some(j) = app.jobs.lock().unwrap().get_mut(id) {
        j.error = Some(msg.clone());
    }
    app.job_event(id, json!({"event": "error", "id": id, "message": msg}));
}

/// New process settings, with nothing running: checked, the engine told (its loaded models let go when the mode
/// changes), kept (and written to the file when asked).
async fn settings(app: &Arc<App>, inst: Instance, persist: bool) -> Result<Value> {
    let old = app.inst();
    if inst.listen != old.listen || inst.studio != old.studio {
        anyhow::bail!("listen / studio cannot change while running (edit the file and restart it)");
    }
    if inst.name != old.name {
        anyhow::bail!("name cannot change while running (it names the admin socket)");
    }
    if inst.max_active == 0 {
        anyhow::bail!("max_active must be at least 1");
    }
    if inst.mode != old.mode && app.engine.running().await {
        let id = format!("unload-{}", uuid::Uuid::new_v4());
        let _ = app.engine.run(json!({"cmd": "unload", "id": id, "what": "all"}), |_| {}).await;
    }
    app.engine.set_spec(inst.engine_spec()).await?;
    crate::kernels::of_engine(&inst.engine_spec());
    *app.inst.write().unwrap() = inst.clone();
    app.sets.lock().unwrap().clear();
    if persist {
        inst.save(&app.config_path)?;
    }
    tracing::info!("settings: mode {:?}, max_active {}", inst.mode, inst.max_active);
    Ok(json!({"applied": true, "persisted": persist, "instance": inst}))
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::engine::Engine;

    pub fn app() -> Arc<App> {
        app_serving(None)
    }

    /// One that serves a model (`korat-serve serve`).
    pub fn app_serving(serving: Option<Arc<crate::openai::Serving>>) -> Arc<App> {
        let inst = Instance { name: "qt".into(), ..Default::default() };
        let app = Arc::new(App {
            config_path: std::env::temp_dir().join("korat-queue-test.toml"),
            engine: Engine::new(inst.engine_spec()),
            inst: std::sync::RwLock::new(inst),
            sets: Default::default(),
            queue: Default::default(),
            jobs: Default::default(),
            stats: Default::default(),
            graph: Default::default(),
            serving,
            services: Default::default(),
            root_path: String::new(),
        });
        tokio::spawn(run(app.clone()));
        app
    }

    /// Chats on korat-llm run with each other and with nothing else.
    #[tokio::test]
    async fn chats_on_korat_llm_run_together() {
        let b = Arc::new(Busy::default());
        let short = std::time::Duration::from_millis(20);
        let chat = |b: Arc<Busy>| async move { tokio::time::timeout(short, b.until(|n, llm| n == llm)).await.is_ok() };
        let job = |b: Arc<Busy>| async move { tokio::time::timeout(short, b.until(|n, llm| llm == 0 && n < 8)).await.is_ok() };
        let one = b.take_llm();
        assert!(chat(b.clone()).await);
        let two = b.take_llm();
        assert!(!job(b.clone()).await);
        drop(one);
        assert!(!job(b.clone()).await);
        drop(two);
        assert!(job(b.clone()).await);
        let picture = b.take();
        assert!(job(b.clone()).await && !chat(b.clone()).await);
        drop(picture);
        assert!(chat(b.clone()).await);
    }

    /// A job that needs the GPU for korat-llm is alone: nothing starts beside it.
    #[tokio::test]
    async fn a_job_on_korat_llm_is_alone() {
        let b = Arc::new(Busy::default());
        let short = std::time::Duration::from_millis(20);
        let ok = |b: Arc<Busy>, go: fn(usize, usize) -> bool| async move { tokio::time::timeout(short, b.until(go)).await.is_ok() };
        let (job, alone): (fn(usize, usize) -> bool, fn(usize, usize) -> bool) = (|n, llm| llm == 0 && n < 8, |n, llm| llm == 0 && n < 1);
        let one = b.take_alone();
        assert!(!ok(b.clone(), job).await && !ok(b.clone(), alone).await);
        drop(one);
        let picture = b.take();
        assert!(ok(b.clone(), job).await && !ok(b.clone(), alone).await);
        drop(picture);
        assert!(ok(b.clone(), alone).await);
    }

    /// A job that breaks off (a fault in this program) ends with an error: before, who waited for it waited for ever, and it counted against max_queue.
    #[tokio::test]
    async fn a_job_that_breaks_off_ends() {
        let app = app();
        let busy = Arc::new(Busy::default());
        let (id, _) = app.new_job("graph");
        ended(&app, id.clone(), busy.take(), async { panic!("a fault (on purpose)") });
        assert_eq!(end(&app, &id).await["event"], "error");
        tokio::time::timeout(std::time::Duration::from_secs(1), busy.until(|n, _| n == 0)).await.unwrap();
        assert_eq!(app.unfinished(), 0);
    }

    async fn end(app: &App, id: &str) -> Value {
        for _ in 0..200 {
            if let Some(ev) = app.jobs.lock().unwrap().get(id).and_then(|j| j.events.last().cloned()) {
                if matches!(ev["event"].as_str(), Some("done" | "error" | "cancelled")) {
                    return ev;
                }
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        panic!("{id} did not end");
    }

    fn setup(dit: &str) -> Setup {
        Setup { models: crate::instance::ModelSet { dit: dit.into(), ..Default::default() }, ..Default::default() }
    }

    #[tokio::test]
    async fn order_and_failed_switch() {
        let app = app();
        // nothing switched to yet: a generation has nothing to run on
        let (g0, _) = app.new_job("gen");
        app.queue.push(vec![(g0.clone(), Work::Generate(GenerateRequest::default()))]);
        assert!(end(&app, &g0).await["message"].as_str().unwrap().contains("switch to a setup first"));
        // a batch: a switch that fails takes the jobs after it down with it, not onto other models
        let (s1, _) = app.new_job("sw");
        let (g1, _) = app.new_job("gen");
        let (g2, _) = app.new_job("gen");
        app.queue.push(vec![(s1.clone(), Work::Switch(setup("no-such-model.safetensors"))), (g1.clone(), Work::Generate(GenerateRequest::default())), (g2.clone(), Work::Generate(GenerateRequest::default()))]);
        assert_eq!(end(&app, &s1).await["event"], "error");
        for g in [&g1, &g2] {
            assert!(end(&app, g).await["message"].as_str().unwrap().contains("the switch before this job failed"));
        }
    }

    #[tokio::test]
    async fn cancelled_before_its_turn() {
        let q = Queue::default();
        q.push(vec![("a".into(), Work::Free("all".into()))]);
        assert!(q.cancel("a") && !q.start("a") && !q.cancel("a"));
        // (a job that started cannot be taken out of the queue: the engine is asked instead)
        q.push(vec![("b".into(), Work::Free("all".into()))]);
        assert!(q.start("b") && !q.cancel("b"));
    }
}
