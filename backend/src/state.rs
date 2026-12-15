//! Server state: the instance's settings, the setups switched to lately, the queue, the engine, and the jobs.

use crate::instance::{self, Instance, Resolved};
use crate::engine::Engine;
use crate::jobs::Output;
use crate::prompt::Prompter;
use anyhow::{Context, Result};
use serde_json::Value;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, RwLock};
use tokio::sync::broadcast;

/// A setup checked (the instance's settings with its task and models in place) with its tokenizers.
pub struct Active {
    pub inst: Instance,
    pub res: Resolved,
    /// Qwen3-VL tokenizer (Qwen-Image, MiniMax H3, Qwen3-VL prompt enhancers)
    pub prompter: Option<Prompter>,
    /// Qwen3.5 tokenizer (MOSS-Image, Qwen3.5 prompt enhancers)
    pub prompter35: Option<Prompter>,
    /// Vidu S3: the T5Gemma tokenizer (tokenizer.json next to the text encoder)
    pub prompter_t5: Option<Prompter>,
}

impl Active {
    pub fn new(inst: Instance) -> Result<Self> {
        let res = instance::resolve(&inst)?;
        let load = |p: PathBuf| match Prompter::load(&p) {
            Ok(t) => Some(t),
            Err(e) => {
                tracing::warn!("tokenizer {}: {e:#}", p.display());
                None
            }
        };
        let prompter = load(inst.tokenizer_qwen3vl());
        let prompter35 = load(inst.tokenizer_qwen35());
        let need35 = res.family == "moss" || res.pe.as_ref().is_some_and(|p| p.qwen35);
        if need35 && prompter35.is_none() {
            anyhow::bail!("the Qwen3.5 tokenizer {} is missing (scripts/install.sh downloads it)", inst.tokenizer_qwen35().display());
        }
        // a GGUF prompt enhancer carries its own vocabulary: it must be the one the tokenizer here encodes to
        if let Some(pe) = res.pe.as_ref().filter(|p| p.gguf) {
            let pr = if pe.qwen35 { prompter35.as_ref() } else { prompter.as_ref() };
            if let Some(pr) = pr {
                let tokens = crate::models::gguf_tokens(&pe.path)
                    .ok_or_else(|| anyhow::anyhow!("pe.model {}: no tokenizer.ggml.tokens in the GGUF header", pe.path.display()))?;
                pr.check_vocab(&tokens).with_context(|| format!("pe.model {} does not use the {} tokenizer", pe.path.display(),
                                                                 if pe.qwen35 { "Qwen3.5" } else { "Qwen3-VL" }))?;
            }
        }
        let prompter_t5 = if res.family == "vidu" {
            let tj = res.te.parent().map(|d| d.join("tokenizer.json")).unwrap_or_default();
            Some(Prompter::load_plain(&tj).with_context(|| format!("the T5Gemma tokenizer {} (next to the text encoder)", tj.display()))?)
        } else {
            None
        };
        if res.family != "moss" && res.family != "ksr" && res.family != "vidu" && prompter.is_none() {
            anyhow::bail!("the Qwen3-VL tokenizer {} is missing (scripts/install.sh downloads it)", inst.tokenizer_qwen3vl().display());
        }
        Ok(Self { inst, res, prompter, prompter35, prompter_t5 })
    }

    pub fn describe(&self) -> Value {
        instance::describe(&self.inst, &self.res)
    }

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
        self.jobs.lock().unwrap().insert(id.clone(), JobRec { status: "queued".into(), created, finished: None, events: vec![], tx, output: None, files: vec![], error: None });
        self.job_event(&id, serde_json::json!({"event": "queued", "id": id}));
        (id, rx)
    }

    pub fn job_event(&self, id: &str, ev: Value) {
        let mut g = self.jobs.lock().unwrap();
        if let Some(j) = g.get_mut(id) {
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
