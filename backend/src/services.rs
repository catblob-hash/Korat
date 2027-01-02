//! An instance's language model services: what its front end's service nodes offer under a name (a model, the longest
//! conversation, precision, sampling defaults). The chat endpoints answer for them by that name, and /v1/models lists
//! them.
//!
//! They are run-time state, like everything loaded: the front end sends the whole set (POST /studio/services) when it
//! connects and whenever its nodes change; an instance starts with none, and its file says nothing of them. A
//! service holds no GPU memory of its own. Its requests take their turn in the instance's one queue (queue.rs), and
//! the model loads with the first of them.

use crate::api::{err, ApiResult};
use crate::llm::{self, Effort};
use crate::openai::ChatOpts;
use crate::state::App;
use anyhow::{anyhow, bail, Result};
use axum::{extract::State, http::StatusCode, Json};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

/// The longest conversation of a service that does not say.
pub const CTX: u32 = 65536;
/// The shortest one can ask for, and the longest.
const CTX_RANGE: (u32, u32) = (2048, 1 << 20);

/// A service as the front end describes it.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Service {
    /// what requests give as `model`
    pub name: String,
    /// a language model folder, or a single-file language model, as /studio/models lists them ("": the first there is)
    pub model: String,
    /// the longest conversation, in tokens (0: CTX)
    pub ctx: u32,
    /// as a text generation node's: {"dense.w": "int8", ...} of a folder, {"te.w": ..., "vision.w": ...} of a file
    pub precision: Value,
    /// korat-llm's options (llm::llm_args)
    pub llm: Value,
    /// its kernels may round otherwise than their baseline (llm::rounding)
    pub rounding: bool,
    /// a line of options as on a command line (llm_params.rs): how the model is started, and what a request that does not say gets. It goes before the fields that say the same.
    pub args: String,
    /// what a request that does not say gets
    pub effort: Value,
    pub max_tokens: Option<u32>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<i32>,
}

/// What a service runs on.
#[derive(Debug, Clone)]
pub enum Runs {
    /// a folder on korat-llm, with these options
    Folder { path: PathBuf, args: Vec<String>, ctx: u32 },
    /// a file on the image engine
    File { pm: crate::instance::PeModel, precision: crate::pe::PePrecision },
}

/// A service that was checked.
pub struct Held {
    pub is: Service,
    pub runs: Runs,
    /// what a request that does not say gets
    says: ChatOpts,
    /// what it takes besides text
    pub takes: Vec<&'static str>,
    /// generations queued or running
    pub busy: Arc<AtomicUsize>,
}

impl Runs {
    fn takes(&self) -> Vec<&'static str> {
        match self {
            Runs::Folder { path, .. } => crate::llm::can(path).takes.names(),
            Runs::File { pm, .. } if pm.vision => vec!["image"],
            Runs::File { .. } => Vec::new(),
        }
    }
}

/// Counts a generation for as long as it lives.
pub struct Busy(Arc<AtomicUsize>);

impl Busy {
    pub fn of(h: &Held) -> Self {
        h.busy.fetch_add(1, Ordering::SeqCst);
        Self(h.busy.clone())
    }
}

impl Drop for Busy {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

impl Service {
    /// The service's model and options, checked, and what a request that does not say gets.
    fn check(&self, app: &App) -> Result<(Runs, ChatOpts)> {
        if let Some(why) = crate::language::missing() {
            bail!(why);
        }
        let said = crate::llm_params::read(&self.args).map_err(|e| anyhow!(e))?;
        let says = self.says(&said)?;
        if self.name.trim().is_empty() {
            bail!("a service without a name");
        }
        let dirs = app.inst().dirs();
        let llm = if self.model.is_empty() { llm::first(&dirs) } else { dirs.resolve_llm(&self.model) };
        if let Some(path) = llm {
            if let Some(why) = llm::refused(&path) {
                bail!("{}: korat-llm does not run this model: {why}", self.model);
            }
            let own = if self.rounding { llm::rounding(Some(self.llm.clone())) } else { self.llm.clone() };
            let (precision, own) = said.settings(&path, Some(self.precision.clone()), Some(own)).map_err(|e| anyhow!(e))?;
            let (opts, _) = llm::with_adapters(&dirs, own.as_ref(), false)?;
            let mut args = llm::options(&path, precision.as_ref(), opts.as_ref())?;
            args.extend(said.engine.iter().cloned());
            // (no longer than the model takes)
            let ctx = said.ctx.or(Some(self.ctx).filter(|c| *c > 0)).map_or(CTX, |c| c.clamp(CTX_RANGE.0, CTX_RANGE.1)).min(llm::longest(&path).unwrap_or(u32::MAX));
            return Ok((Runs::Folder { path, args, ctx }, says));
        }
        let path = if self.model.is_empty() {
            dirs.first("text_encoders", |p| crate::models::te_caps(p).lm_head).map(|f| f.1).ok_or_else(|| anyhow!("no language model in the model folders"))?
        } else {
            dirs.resolve("text_encoders", &self.model).ok_or_else(|| anyhow!("{} is not in the model folders", self.model))?
        };
        let precision = said.on_image_engine(&path, &self.precision).map_err(|e| anyhow!(e))?;
        Ok((Runs::File { pm: crate::instance::pe_model_at(&path)?, precision: crate::graph::pe_precision(&precision) }, says))
    }

    /// Its line's defaults, then its fields'.
    fn says(&self, said: &crate::llm_params::Said) -> Result<ChatOpts> {
        let mut o = said.opts(Default::default()).map_err(|e| anyhow!(e))?;
        // (in the nodes' words, or in the engine's)
        let effort = match self.effort.as_str() {
            Some(e) => Effort::read(&crate::nodes::engine::effort(e).into()),
            None => Effort::read(&self.effort),
        };
        o.or(&ChatOpts { effort, max_tokens: self.max_tokens, temperature: self.temperature, top_p: self.top_p, top_k: self.top_k, ..Default::default() });
        Ok(o)
    }
}

impl Held {
    /// A request's options, the service's where it does not say.
    pub fn fill(&self, o: &mut ChatOpts) {
        o.or(&self.says);
    }

    /// Its entry in /v1/models.
    pub fn listed(&self) -> Value {
        let mut v = json!({"id": self.is.name, "object": "model", "owned_by": "korat", "type": "chat", "service": true, "root": self.is.model});
        listed_modalities(&mut v, &self.takes);
        if let Runs::Folder { ctx, .. } = &self.runs {
            v["max_model_len"] = json!(ctx);
        }
        v
    }
}

/// What a model takes besides text, in its entry in /v1/models.
pub fn listed_modalities(v: &mut Value, takes: &[&str]) {
    v["vision"] = json!(takes.contains(&"image"));
    v["input_modalities"] = std::iter::once("text").chain(takes.iter().copied()).collect();
}

/// The service a request names (none named: the first).
pub fn find(app: &App, name: Option<&str>) -> Option<Arc<Held>> {
    let s = app.services.lock().unwrap();
    match name {
        Some(n) => s.iter().find(|h| h.is.name == n).cloned(),
        None => s.first().cloned(),
    }
}

async fn state(app: &App, h: &Held) -> Value {
    let loaded = match &h.runs {
        Runs::Folder { path, args, .. } => app.engine.llm_is(path, args),
        Runs::File { .. } => false,
    };
    let mut v = h.listed();
    v["loaded"] = json!(loaded);
    v["busy"] = json!(h.busy.load(Ordering::SeqCst));
    v
}

/// GET /studio/services: the services as they stand.
pub async fn list(State(app): State<Arc<App>>) -> Json<Value> {
    let all = app.services.lock().unwrap().clone();
    let mut out = Vec::new();
    for h in &all {
        out.push(state(&app, h).await);
    }
    Json(json!({"services": out}))
}

/// POST /studio/services {"services": [...]}: the whole set. Those that do not go are left out, and the answer says
/// why ({"name", "error"}); requests under way on one that is gone run to their end.
pub async fn set(State(app): State<Arc<App>>, Json(b): Json<Value>) -> ApiResult<Json<Value>> {
    let want: Vec<Service> = serde_json::from_value(b["services"].clone()).map_err(|e| err(StatusCode::BAD_REQUEST, format!("services: {e}")))?;
    let app2 = app.clone();
    // (the model folders are walked and headers read)
    let checked = tokio::task::spawn_blocking(move || want.into_iter().map(|s| (s.check(&app2).map_err(|e| format!("{e:#}")), s)).collect::<Vec<_>>()).await.map_err(|e| anyhow!("{e}"))?;
    let mut out = Vec::new();
    // (those whose lines have their models compressed: before anybody asks them something)
    let asked: Vec<(&'static str, String, bool)> = checked.iter().filter(|(r, _)| r.is_ok()).filter_map(|(_, s)| Some(("llm", s.model.clone(), crate::llm_params::read(&s.args).ok()?.compress?))).filter(|a| !a.1.is_empty()).collect();
    if !asked.is_empty() {
        let dirs = app.inst().dirs();
        let packs = tokio::task::spawn_blocking(move || crate::packing::ahead(&dirs, &asked, None)).await.map_err(|e| anyhow!("{e}"))?;
        app.queue.push(packs.into_iter().map(|a| (app.new_job("pack").0, crate::queue::Work::Pack(a))).collect());
    }
    let old = std::mem::take(&mut *app.services.lock().unwrap());
    let mut held: Vec<Arc<Held>> = Vec::new();
    for (r, is) in checked {
        let name = is.name.clone();
        let r = if held.iter().any(|h| h.is.name == name) { Err("another service has this name".to_owned()) } else { r };
        match r {
            Ok((runs, says)) => {
                let busy = old.iter().find(|h| h.is.name == name).map(|h| h.busy.clone()).unwrap_or_default();
                let takes = runs.takes();
                let h = Arc::new(Held { is, runs, says, takes, busy });
                out.push(state(&app, &h).await);
                held.push(h);
            }
            Err(e) => out.push(json!({"id": name, "error": e})),
        }
    }
    tracing::info!("services: {}", if held.is_empty() { "none".to_owned() } else { held.iter().map(|h| format!("{} ({})", h.is.name, h.is.model)).collect::<Vec<_>>().join(", ") });
    *app.services.lock().unwrap() = held;
    Ok(Json(json!({"services": out})))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A service's line: how its model is started, and what its requests get where they do not say. What a line gets wrong, or the model has nothing for, is the service's error.
    #[tokio::test]
    async fn a_service_is_told_by_its_line() {
        let d = std::env::temp_dir().join(format!("korat-services-line-{}", std::process::id()));
        for (name, of) in [("Moe", "qwen4_moe"), ("Dense", "qwen3_next")] {
            std::fs::create_dir_all(d.join("llm").join(name)).unwrap();
            let mut c = crate::language::tests::numbers(of);
            if name == "Dense" {
                c["text_config"]["num_experts"] = json!(0);
            }
            std::fs::write(d.join("llm").join(name).join("config.json"), c.to_string()).unwrap();
            std::fs::write(d.join("llm").join(name).join("tokenizer.json"), "{}").unwrap();
        }
        std::fs::create_dir_all(d.join("loras")).unwrap();
        std::fs::write(d.join("loras/story.gguf"), "").unwrap();
        let app = crate::queue::tests::app();
        app.inst.write().unwrap().model_dirs = Some(crate::models::ModelDirs { roots: vec![d.clone()], yaml: vec![] });
        let set = async |s: Value| set(State(app.clone()), Json(json!({"services": [s]}))).await.unwrap_or_else(|_| panic!("set")).0["services"][0].clone();
        let line = "--experts int4 --slots 3 --lossy moe-bf16 --free-rounding --ctx 9000 --temp 0.3 --top-k 7 -n 99 --min-p 0.1 --seed 5 --stop END --frequency-penalty 0.5 --reasoning-effort off --reasoning-budget 64 --json-schema {\"type\": \"object\"}";
        let r = set(json!({"name": "a", "model": "Moe", "args": line, "ctx": 100000, "temperature": 1.0, "top_p": 0.8, "llm": {"loras": [["story.gguf", 0.5]]}})).await;
        assert_eq!((r["error"].clone(), r["max_model_len"].as_u64()), (Value::Null, Some(9000)));
        let h = find(&app, Some("a")).unwrap();
        let Runs::Folder { args, .. } = &h.runs else { panic!("a folder") };
        let args = args.join(" ");
        for has in ["--experts i4", "--slots 3", "moe-bf16", "rounding", "--lora story.gguf="] {
            assert!(args.contains(has), "{has}: {args}");
        }
        // (a request that says nothing. The line goes before the fields, what only they say holds)
        let mut o = ChatOpts::default();
        h.fill(&mut o);
        assert_eq!((o.temperature, o.top_p, o.top_k, o.min_p, o.max_tokens, o.seed, o.effort), (Some(0.3), Some(0.8), Some(7), Some(0.1), Some(99), Some(5), Some(Effort::Off)));
        assert_eq!((o.stop.clone(), o.asked.budget, o.asked.more["frequency_penalty"].as_f64(), o.asked.shape.is_some()), (vec!["END".to_owned()], Some(64), Some(0.5), true));
        // (one that does: its own, and one form alone)
        let b = json!({"temperature": 0.9, "stop": "X", "frequency_penalty": 0.0, "guided_choice": ["yes", "no"], "chat_template_kwargs": {"enable_thinking": true}});
        let mut o = crate::openai::opts_in(&b, b.to_string().as_bytes()).unwrap();
        h.fill(&mut o);
        assert_eq!((o.temperature, o.top_k, o.stop.clone(), o.effort, o.thinking), (Some(0.9), Some(7), vec!["X".to_owned()], None, Some(true)));
        assert!(o.asked.more["frequency_penalty"] == 0.0 && matches!(&o.asked.shape, Some(crate::asked::Shape::Choice(c)) if c.len() == 2));
        for (model, line, why) in [("Dense", "--topk 3", "是不是 --top-k"), ("Dense", "--experts int4", "没有专家层"), ("Dense", "--spec dflash:3", "没有 DFlash 草稿模型"), ("Moe", "--temp", "后面要写值")] {
            let r = set(json!({"name": "a", "model": model, "args": line})).await;
            assert!(r["error"].as_str().is_some_and(|e| e.contains(why)), "{line}: {r}");
        }
        let _ = std::fs::remove_dir_all(&d);
    }

    #[tokio::test]
    async fn the_set_is_checked_and_listed() {
        let d = std::env::temp_dir().join(format!("korat-services-{}", std::process::id()));
        let m = d.join("llm/Qwen4-35B-A3B");
        std::fs::create_dir_all(&m).unwrap();
        std::fs::write(m.join("config.json"), crate::language::tests::numbers("qwen4_moe").to_string()).unwrap();
        std::fs::write(m.join("tokenizer.json"), "{}").unwrap();
        let app = crate::queue::tests::app();
        app.inst.write().unwrap().model_dirs = Some(crate::models::ModelDirs { roots: vec![d.clone()], yaml: vec![] });
        let post = |v: Value| set(State(app.clone()), Json(json!({"services": v})));
        let r = post(json!([
            {"name": "agent", "model": "Qwen4-35B-A3B", "ctx": 100000, "precision": {"experts.w": "int4"}, "effort": "low", "max_tokens": 9},
            {"name": "agent", "model": "Qwen4-35B-A3B"},
            {"name": "gone", "model": "nothing.safetensors"},
            {"name": "any"},
            {"name": "bad", "model": "Qwen4-35B-A3B", "precision": {"dense.w": "int8", "dense.a": "fp8"}},
        ]))
        .await
        .unwrap_or_else(|_| panic!("set"))
        .0;
        let r = r["services"].as_array().unwrap().clone();
        assert_eq!((r[0]["id"].as_str(), r[0]["max_model_len"].as_u64(), r[0]["loaded"].as_bool(), r[0]["busy"].as_u64()), (Some("agent"), Some(100000), Some(false), Some(0)));
        assert_eq!(r.iter().map(|s| s["error"].is_string()).collect::<Vec<_>>(), [false, true, true, false, true], "{r:?}");
        let h = find(&app, Some("agent")).unwrap();
        assert!(matches!(&h.runs, Runs::Folder { args, .. } if args == &["--experts", "i4"]));
        assert!(matches!(&find(&app, Some("any")).unwrap().runs, Runs::Folder { path, .. } if path.ends_with("Qwen4-35B-A3B")), "none named: the first there is");
        assert!(find(&app, Some("gone")).is_none() && find(&app, None).is_some());
        // what a request says goes before what the service has
        let mut o = ChatOpts { max_tokens: Some(5), ..Default::default() };
        h.fill(&mut o);
        assert_eq!((o.max_tokens, o.effort), (Some(5), Some(Effort::Low)));
        let mut o = ChatOpts { thinking: Some(true), ..Default::default() };
        h.fill(&mut o);
        assert_eq!((o.max_tokens, o.effort), (Some(9), None));
        let said = |e: &str| Service { effort: json!(e), ..h.is.clone() }.says(&Default::default()).unwrap().effort;
        assert_eq!((said("低"), said("关"), said("high")), (Some(Effort::Low), Some(Effort::Off), Some(Effort::High)));
        // the set is replaced whole
        let _ = post(json!([])).await;
        assert!(find(&app, None).is_none());
        let _ = std::fs::remove_dir_all(&d);
    }
}
