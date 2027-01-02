//! Server state: the instance's settings, the setups switched to lately, the queue, the engine, and the jobs.

use crate::instance::{self, Instance, Mode, PeModel};
use crate::engine::Engine;
use crate::jobs::Output;
use crate::pictures::{with, Folders};
use crate::prompt::Prompter;
use anyhow::{Context, Result};
use korat_pictures::instance::{Resolved, Setup};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, RwLock};
use tokio::sync::broadcast;

/// A setup checked (the instance's settings with its task and models in place) with its tokenizers.
pub struct Active {
    pub inst: Instance,
    /// as the picture models' crate has it: its task, its files, looked at
    pub set: korat_pictures::requests::Active,
    pub pe: Option<PeModel>,
    /// Qwen3-VL's tokenizer, Qwen3.5's (prompt enhancers)
    pub prompter: Option<Prompter>,
    pub prompter35: Option<Prompter>,
}

impl Active {
    pub fn new(inst: Instance) -> Result<Self> {
        let (set, res) = looked_at(&inst)?;
        let pe = match &inst.pe {
            Some(pc) if !pc.model.is_empty() => Some(instance::resolve_pe(&inst.dirs(), &pc.model)?),
            _ => None,
        };
        if inst.max_active == 0 {
            anyhow::bail!("max_active must be at least 1");
        }
        let load = |p: PathBuf| match Prompter::load(&p) {
            Ok(t) => Some(t),
            Err(e) => {
                tracing::warn!("tokenizer {}: {e:#}", p.display());
                None
            }
        };
        let (prompter, prompter35) = if pe.is_some() { (load(inst.tokenizer_qwen3vl()), load(inst.tokenizer_qwen35())) } else { (None, None) };
        if pe.as_ref().is_some_and(|p| p.qwen35) && prompter35.is_none() {
            anyhow::bail!("the Qwen3.5 tokenizer {} is missing (scripts/install.sh downloads it)", inst.tokenizer_qwen35().display());
        }
        // a GGUF prompt enhancer carries its own vocabulary: it must be the one the tokenizer here encodes to
        if let Some(pe) = pe.as_ref().filter(|p| p.gguf) {
            let pr = if pe.qwen35 { prompter35.as_ref() } else { prompter.as_ref() };
            if let Some(pr) = pr {
                let tokens = crate::models::gguf_tokens(&pe.path)
                    .ok_or_else(|| anyhow::anyhow!("pe.model {}: no tokenizer.ggml.tokens in the GGUF header", pe.path.display()))?;
                pr.check_vocab(&tokens).with_context(|| format!("pe.model {} does not use the {} tokenizer", pe.path.display(),
                                                                 if pe.qwen35 { "Qwen3.5" } else { "Qwen3-VL" }))?;
            }
        }
        with(Folders::of(&inst), || korat_pictures::instance::words(&res))?;
        let set = korat_pictures::requests::Active { name: inst.name.clone(), concurrent: inst.mode == Mode::Concurrent, set, res };
        Ok(Self { inst, set, pe, prompter, prompter35 })
    }

    pub fn describe(&self) -> Value {
        describe(&self.inst, &self.set.set, &self.set.res, self.pe.as_ref())
    }
}

/// An instance's setup as the picture models' crate has it, and its files, looked at.
pub fn looked_at(inst: &Instance) -> Result<(Setup, Resolved)> {
    let set = Setup { task: inst.task.clone(), models: inst.models.clone(), defaults: inst.defaults.clone() };
    let res = with(Folders::of(inst), || korat_pictures::instance::resolve(&set))?;
    Ok((set, res))
}

/// What a setup takes (`/studio/describe`, a switch's result), and what it runs on.
pub fn describe(inst: &Instance, set: &Setup, res: &Resolved, pe: Option<&PeModel>) -> Value {
    let mut d = with(Folders::of(inst), || instance::describe(set, res));
    let own = json!({
        "name": inst.name,
        // (the program's own version, for a front end to show)
        "backend_version": crate::home::VERSION,
        "mode": inst.mode,
        "max_active": if inst.mode == Mode::Single { 1 } else { inst.max_active },
        "pe": {"available": pe.is_some(), "model": pe.map(|p| instance::file_name(&p.path)), "vision": pe.is_some_and(|p| p.vision)},
    });
    if let (Some(d), Value::Object(own)) = (d.as_object_mut(), own) {
        d.extend(own);
    }
    d
}

pub struct JobRec {
    pub status: String, // queued | running | done | error | cancelled
    pub created: u64,
    pub finished: Option<std::time::Instant>,
    /// every event so far (stream subscribers replay them)
    pub events: Vec<Value>,
    pub tx: broadcast::Sender<Value>,
    pub output: Option<Arc<Output>>,
    /// a graph job's pictures, in the order of its "output" events
    pub files: Vec<Arc<Output>>,
    pub error: Option<String>,
    /// A job in the node library's nodes: their names for the runner's.
    pub names: crate::nodes::engine::Names,
    /// The plugins that have nodes in it: none of them becomes another under it (store.rs).
    pub plugins: Vec<String>,
}

pub struct App {
    pub config_path: PathBuf,
    /// the instance's settings as they stand (the admin socket changes them, through the queue)
    pub inst: RwLock<Instance>,
    /// the setups checked lately, by their JSON (tokenizers read once)
    pub sets: Mutex<Vec<(String, Arc<Active>)>>,
    /// the one ordered queue of both layers of requests
    pub queue: crate::queue::Queue,
    pub engine: Arc<Engine>,
    pub jobs: Mutex<HashMap<String, JobRec>>,
    pub stats: Mutex<Stats>,
    /// graph execution: what nodes made, kept by their keys
    pub graph: crate::graph::State,
    /// `korat-serve serve <model>`: the one model served (None: an instance)
    pub serving: Option<Arc<crate::openai::Serving>>,
    /// the language model services the front end's nodes offer (services.rs)
    pub services: Mutex<Vec<Arc<crate::services::Held>>>,
    /// the path the API is served under (--root-path; "" at the root)
    pub root_path: String,
}

#[derive(Default)]
pub struct Stats {
    pub done: u64,
    pub failed: u64,
    pub busy_ms: f64,
    pub last: std::collections::VecDeque<(std::time::Instant, f64)>, // finish time, job ms
}

impl App {
    pub fn inst(&self) -> Instance {
        self.inst.read().unwrap().clone()
    }

    pub fn unfinished(&self) -> usize {
        self.jobs.lock().unwrap().values().filter(|j| j.status == "queued" || j.status == "running").count()
    }

    /// A record for a job about to be queued (`kind`: gen, sw, free, ...), its "queued" event sent: its id, and its
    /// events from there on.
    pub fn new_job(&self, kind: &str) -> (String, broadcast::Receiver<Value>) {
        let id = format!("{kind}-{}", &uuid::Uuid::new_v4().simple().to_string()[..16]);
        let (tx, _) = broadcast::channel(256);
        let created = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
        let rx = tx.subscribe();
        self.jobs.lock().unwrap().insert(id.clone(), JobRec { status: "queued".into(), created, finished: None, events: vec![], tx, output: None, files: vec![], error: None, names: Default::default(), plugins: vec![] });
        self.job_event(&id, serde_json::json!({"event": "queued", "id": id}));
        (id, rx)
    }

    pub fn job_event(&self, id: &str, mut ev: Value) {
        let mut g = self.jobs.lock().unwrap();
        if let Some(j) = g.get_mut(id) {
            j.names.told(&mut ev);
            if let Some(st) = ev["event"].as_str() {
                match st {
                    "started" => j.status = "running".into(),
                    "done" | "error" | "cancelled" => {
                        j.status = st.into();
                        j.finished = Some(std::time::Instant::now());
                    }
                    _ => {}
                }
            }
            // (sound as it is made goes to who listens now: the whole of it is the job's file)
            if ev["event"] == "sound" {
                let _ = j.tx.send(ev);
                return;
            }
            // keep the replay short: steps only as the latest one
            if ev["event"] == "step" {
                if let Some(last) = j.events.last() {
                    if last["event"] == "step" {
                        j.events.pop();
                    }
                }
            }
            j.events.push(ev.clone());
            let _ = j.tx.send(ev);
        }
    }

    /// Records of finished jobs are kept 10 minutes for GET /v1/generations/{id}.
    pub fn gc(&self) {
        let now = std::time::Instant::now();
        self.jobs.lock().unwrap().retain(|_, j| j.finished.map(|t| now.duration_since(t).as_secs() < 600).unwrap_or(true));
    }
}
