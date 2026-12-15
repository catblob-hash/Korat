//! The local interface: what a front end on this machine (or one reaching it through an ssh tunnel) uses, on a loopback
//! address only. It is the inference API (api.rs, the same calls) plus what only the machine's own user may do:
//! switching the instance to a setup. A switch goes into the instance's one queue like any job (queue.rs): the jobs
//! after it run on it. A front end that wants a job on other models sends both at once, as one batch.
//!
//!   GET  /studio/info                       the instance, every family's parameters, the model files
//!   GET  /studio/models                     the model files again (after copying new ones in)
//!   POST /studio/describe {setup}           a setup checked and described (what its jobs take), switching nothing
//!   POST /studio/switch {setup}             queue a switch (the answer: its result, or its id with "async")
//!   POST /studio/queue {items: [{"switch": setup} | {"generate": request} | {"free": true}, ...]}
//!                                           queue them in order, nothing else between them; the answer: their ids
//!   POST /studio/generations {...}          queue a generation (as /v1/generations)
//!   GET  /studio/generations/{id}[/events|/content], POST .../cancel   any queued job (switches too)
//!   POST /studio/free                       queue letting go of every loaded model (GPU memory)
//!   POST /studio/prompt {nodes, outputs}    queue a workflow's generation nodes, run node by node (graph.rs)
//!   GET  /studio/generations/{id}/files/{k} a graph job's k-th picture
//!   /v1/...                                 the inference API, without its key
//!
//! setup = {"task": "image-edit", "models": {"dit", "te", "vae", "audio_vae", "refiner", "lightvae", "wav2vec"},
//!          "loras": ["file", ...], "pe": "file"}: file names as /studio/models lists them; task, and the models a
//!          family needs besides its DiT, are filled in when left out. A request's `loras` turn them on by file name.

use crate::api::{self, err, ApiResult};
use crate::instance::{self, Instance, LoraEntry, ModelSet, PeCfg};
use crate::jobs::GenerateRequest;
use crate::models;
use crate::queue::Work;
use crate::state::{Active, App};
use anyhow::{anyhow, bail, Result};
use axum::{
    extract::{DefaultBodyLimit, State},
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::sync::Arc;

type St = State<Arc<App>>;

pub fn router(app: Arc<App>) -> Router {
    Router::new()
        .route("/studio/info", get(info))
        .route("/studio/models", get(list_models))
        .route("/studio/describe", post(describe))
        .route("/studio/switch", post(switch))
        .route("/studio/queue", post(queue))
        .route("/studio/generations", post(api::create))
        .route("/studio/generations/{id}", get(api::get_job))
        .route("/studio/generations/{id}/events", get(api::job_events))
        .route("/studio/generations/{id}/content", get(api::job_content))
        .route("/studio/generations/{id}/cancel", post(api::cancel))
        .route("/studio/free", post(free))
        .route("/studio/prompt", post(prompt))
        .route("/studio/generations/{id}/files/{k}", get(file))
        .merge(api::routes())
        .layer(DefaultBodyLimit::max(512 << 20))
        .with_state(app)
}

/// What a job runs on.
#[derive(Debug, Clone, Default, Deserialize, serde::Serialize, PartialEq)]
#[serde(default)]
pub struct Setup {
    pub task: String,
    pub models: ModelSet,
    pub loras: Vec<String>,
    pub pe: String,
}

/// The models of every kind, by role, from the model folder.
async fn models_of(app: &Arc<App>) -> Value {
    let dirs = app.inst().dirs();
    let kinds: Vec<String> = models::KINDS.iter().map(|s| s.to_string()).collect();
    tokio::task::spawn_blocking(move || crate::admin::models_json(&dirs, &kinds, None)).await.unwrap_or(Value::Null)
}

async fn info(State(app): St) -> Json<Value> {
    let inst = app.inst();
    let families: serde_json::Map<String, Value> = instance::FAMILIES.iter().map(|f| (f.to_string(), instance::family_describe(f))).collect();
    let models = models_of(&app).await;
    Json(json!({
        "name": inst.name, "version": crate::home::VERSION, "api": crate::home::API, "mode": inst.mode, "device": inst.device,
        "tasks": instance::TASKS, "families": families, "models": models,
    }))
}

async fn list_models(State(app): St) -> Json<Value> {
    Json(models_of(&app).await)
}

/// The instance's settings with a setup's task and models in place.
fn setup_instance(base: &Instance, s: &Setup) -> Result<Instance> {
    let mut d = base.clone();
    let dirs = d.dirs();
    // (one listing of the machine's folders for the whole check)
    d.model_dirs = Some(dirs.clone());
    d.defaults = serde_json::Map::new();
    d.models = ModelSet { loras: Vec::new(), ..s.models.clone() };
    if d.models.dit.is_empty() {
        bail!("setup.models.dit: no diffusion model named");
    }
    let dit = dirs.resolve("diffusion_models", &d.models.dit).ok_or_else(|| anyhow!("{} is not in the model folders", d.models.dit))?;
    let fam = models::family("diffusion_models", &dit);
    if fam.is_empty() {
        bail!("{} is not a diffusion model this engine runs", d.models.dit);
    }
    d.task = instance::TaskCfg::default();
    d.task.kind = if s.task.is_empty() { instance::default_task(fam, &dit).to_string() } else { s.task.clone() };
    // what the family needs besides its DiT, when not named: the first fitting file
    let pick = |kind: &str, want: &dyn Fn(&std::path::Path) -> bool| -> String {
        dirs.first(kind, want).map(|f| f.0).unwrap_or_default()
    };
    if d.models.te.is_empty() && fam != "ksr" {
        d.models.te = pick("text_encoders", &|p| models::te_fits(fam, &models::te_caps(p)));
    }
    if d.models.vae.is_empty() {
        d.models.vae = pick("vae", &|p| models::family("vae", p) == models::vae_family_for(fam));
    }
    if fam == "h3v" && d.models.audio_vae.is_empty() {
        d.models.audio_vae = pick("vae", &|p| models::family("vae", p) == "h3a");
    }
    if fam == "vidu" {
        instance::fill_vidu_parts(&mut d.models, &dirs, d.task.kind == "avatar");
    }
    for f in &s.loras {
        if f.is_empty() || d.models.loras.iter().any(|l| &l.file == f) {
            continue;
        }
        d.models.loras.push(LoraEntry { name: f.clone(), file: f.clone(), strength: 1.0, enabled: false });
    }
    // colour / depth control on MOSS-Image: its LoRA, found on the machine when the setup does not name it
    if d.task.kind == "control" && fam == "moss" {
        let has = d.models.loras.iter().any(|l| dirs.resolve("loras", &l.file).is_some_and(|p| models::classify(&p).kind == "control"));
        if !has {
            let f = pick("loras", &|p| models::family("loras", p) == "moss" && models::classify(p).kind == "control");
            if f.is_empty() {
                bail!("task control needs the MOSS-Image colour / depth control LoRA (moss_image_color_depth_control) in the model folders");
            }
            d.models.loras.push(LoraEntry { name: f.clone(), file: f, strength: 1.0, enabled: false });
        }
    }
    d.pe = (!s.pe.is_empty()).then(|| PeCfg { model: s.pe.clone() });
    Ok(d)
}

/// A setup checked, with its tokenizers (the last few kept).
pub async fn active_for(app: &Arc<App>, s: &Setup) -> Result<Arc<Active>> {
    let key = serde_json::to_string(s)?;
    if let Some(a) = app.sets.lock().unwrap().iter().find(|(k, _)| *k == key).map(|(_, a)| a.clone()) {
        return Ok(a);
    }
    let base = app.inst();
    let s2 = s.clone();
    let a = tokio::task::spawn_blocking(move || -> Result<Active> { Active::new(setup_instance(&base, &s2)?) }).await??;
    let a = Arc::new(a);
    let mut sets = app.sets.lock().unwrap();
    sets.retain(|(k, _)| *k != key);
    sets.insert(0, (key, a.clone()));
    sets.truncate(6);
    Ok(a)
}

/// A checked setup as a front end gives one (with what was filled in).
pub fn setup_json(a: &Active) -> Value {
    json!({"task": a.inst.task.kind, "models": a.inst.models, "loras": a.inst.models.loras.iter().map(|l| &l.file).collect::<Vec<_>>(),
           "pe": a.inst.pe.as_ref().map(|p| p.model.clone()).unwrap_or_default()})
}

fn setup_of(v: Option<&Value>) -> ApiResult<Setup> {
    serde_json::from_value(v.cloned().unwrap_or(Value::Null)).map_err(|e| err(StatusCode::BAD_REQUEST, format!("setup: {e}")))
}

async fn describe(State(app): St, Json(body): Json<Value>) -> ApiResult<Json<Value>> {
    let s = setup_of(body.get("setup"))?;
    let a = active_for(&app, &s).await?;
    let mut d = a.describe();
    d["setup"] = setup_json(&a);
    Ok(Json(d))
}

/// A job with no request body of its own (a switch, freeing memory) queued, answered as a generation is.
async fn queue_one(app: &Arc<App>, kind: &str, work: Work, body: &Value) -> ApiResult<Response> {
    let (id, rx) = app.new_job(kind);
    app.queue.push(vec![(id.clone(), work)]);
    let (stream, async_) = (body["stream"].as_bool() == Some(true), body["async"].as_bool() == Some(true));
    api::respond(app, id, rx, stream, async_).await
}

async fn switch(State(app): St, Json(body): Json<Value>) -> ApiResult<Response> {
    let s = setup_of(body.get("setup"))?;
    queue_one(&app, "sw", Work::Switch(s), &body).await
}

async fn free(State(app): St, body: Option<Json<Value>>) -> ApiResult<Response> {
    let body = body.map(|Json(b)| b).unwrap_or(Value::Null);
    queue_one(&app, "free", Work::Free("all".into()), &body).await
}

/// A batch: every item checked for its form first, then all queued as one piece.
async fn queue(State(app): St, Json(body): Json<Value>) -> ApiResult<Response> {
    let items = body["items"].as_array().ok_or_else(|| err(StatusCode::BAD_REQUEST, "items: a list of {\"switch\": setup}, {\"generate\": request}, {\"free\": true}"))?;
    let mut works = Vec::new();
    for (k, it) in items.iter().enumerate() {
        let w = if let Some(s) = it.get("switch") {
            ("sw", Work::Switch(setup_of(Some(s))?))
        } else if let Some(g) = it.get("generate") {
            let req: GenerateRequest = serde_json::from_value(g.clone()).map_err(|e| err(StatusCode::BAD_REQUEST, format!("items[{k}].generate: {e}")))?;
            ("gen", Work::Generate(req))
        } else if it.get("free").is_some() {
            ("free", Work::Free("all".into()))
        } else {
            return Err(err(StatusCode::BAD_REQUEST, format!("items[{k}]: switch, generate or free")));
        };
        works.push(w);
    }
    let gens = works.iter().filter(|(k, _)| *k == "gen").count();
    api::room_for(&app, gens)?;
    let mut out = Vec::new();
    let mut batch = Vec::new();
    for (kind, w) in works {
        let (id, _) = app.new_job(kind);
        out.push(json!({"id": id, "kind": match kind { "sw" => "switch", "gen" => "generate", _ => "free" }}));
        batch.push((id, w));
    }
    app.queue.push(batch);
    Ok((StatusCode::ACCEPTED, Json(json!({"items": out}))).into_response())
}

async fn prompt(State(app): St, Json(p): Json<crate::graph::Prompt>) -> ApiResult<Response> {
    if p.outputs.is_empty() {
        return Err(err(StatusCode::BAD_REQUEST, "no outputs asked for"));
    }
    let (id, _) = app.new_job("graph");
    app.queue.push(vec![(id.clone(), Work::Graph(p))]);
    Ok((StatusCode::ACCEPTED, Json(json!({"id": id, "object": "prompt", "status": "queued"}))).into_response())
}

async fn file(State(app): St, axum::extract::Path((id, k)): axum::extract::Path<(String, usize)>) -> ApiResult<Response> {
    let o = app.jobs.lock().unwrap().get(&id).and_then(|j| j.files.get(k).cloned());
    let o = o.ok_or_else(|| err(StatusCode::NOT_FOUND, "no such picture"))?;
    Ok(([(axum::http::header::CONTENT_TYPE, o.mime)], axum::body::Body::from(o.bytes.clone())).into_response())
}
