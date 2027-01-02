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
//!   POST /studio/compress {kind, name, replace}   queue compressing a model file (packing.rs), its original deleted then with "replace"
//!   POST /studio/prompt {protocol, nodes, outputs}    queue a workflow's generation nodes, run node by node (graph.rs)
//!   GET  /studio/generations/{id}/files/{k} a graph job's k-th picture
//!   GET, POST /studio/plugins, /studio/downloads   the plugins of the instance and model files, fetched and kept in order (store.rs)
//!   POST /studio/services {services: [..]}  the language model services it offers under a name (services.rs): the
//!                                           whole set; GET: as they stand
//!   /v1/...                                 the inference API, without its key
//!
//! setup = {"task": "image-edit", "models": {"dit", "te", "vae", "audio_vae", "upscaler"},
//!          "loras": ["file", ...], "pe": "file"}: file names as /studio/models lists them; task, and the models a
//!          family needs besides its DiT, are filled in when left out. A request's `loras` turn them on by file name.

use crate::api::{self, err, ApiResult};
use crate::instance::{self, Instance, LoraEntry, ModelSet, PeCfg};
use crate::jobs::GenerateRequest;
use crate::models;
use crate::queue::Work;
use crate::state::{Active, App};
use anyhow::{anyhow, Result};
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

/// What the store asks of an instance.
fn store(app: &Arc<App>) -> crate::store::Host {
    let (jobs, inst, packs) = (app.clone(), app.clone(), app.clone());
    crate::store::Host {
        busy: Arc::new(move |plugin| jobs.jobs.lock().unwrap().values().any(|j| j.finished.is_none() && if plugin.is_empty() { !j.plugins.is_empty() } else { j.plugins.iter().any(|p| p == plugin) })),
        models: Arc::new(move |list| inst.inst().dirs().for_new(list)),
        put: Arc::new(models::put),
        compress: Arc::new(move |name, file| (!packs.inst().no_engine).then(|| crate::packing::came(&packs, name, file)).flatten()),
        api: app.inst().options.api_nodes,
    }
}

pub fn router(app: Arc<App>) -> Router {
    let router = Router::new()
        .route("/studio/info", get(info))
        .route("/studio/nodes", get(library))
        .route("/studio/models", get(list_models))
        .route("/studio/generations/{id}", get(api::get_job))
        .route("/studio/generations/{id}/events", get(api::job_events))
        .route("/studio/generations/{id}/content", get(api::job_content))
        .route("/studio/generations/{id}/cancel", post(api::cancel))
        .route("/studio/prompt", post(prompt))
        .route("/studio/generations/{id}/files/{k}", get(file))
        .route("/studio/plugins/{id}", get(crate::plugins::file));
    let router = if app.inst().no_engine {
        router.route("/health", get(|| async { "ok" }))
    } else {
        router
            .route("/studio/describe", post(describe))
            .route("/studio/switch", post(switch))
            .route("/studio/queue", post(queue))
            .route("/studio/generations", post(api::create))
            .route("/studio/free", post(free))
            .route("/studio/compress", post(crate::packing::compress))
            .route("/studio/services", get(crate::services::list).post(crate::services::set))
            .merge(api::routes())
    };
    router
        .merge(crate::store::routes(store(&app)))
        .layer(axum::middleware::from_fn(local))
        .layer(DefaultBodyLimit::max(app.inst().options.max_upload.unwrap_or(512 << 20)))
        .with_state(app)
}

/// No key guards it, so no page of a website gets in (doors.rs).
async fn local(req: axum::extract::Request, next: axum::middleware::Next) -> Response {
    match crate::doors::studio(req.headers()) {
        Ok(()) => next.run(req).await,
        Err(why) => err(StatusCode::FORBIDDEN, why).into_response(),
    }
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
    // (no loader chooses of clip_vision, but a workflow can be told that it lacks the one it needs)
    let kinds: Vec<String> = models::KINDS.iter().chain(&["clip_vision"]).map(|s| s.to_string()).collect();
    tokio::task::spawn_blocking(move || {
        let mut all = crate::admin::models_json(&dirs, &kinds, None);
        crate::nodes::facts::add(&mut all);
        // (the voices kept: chosen from lists as model files are)
        all["voices"] = crate::voices::listed(&dirs);
        // (what plugins' own models are is theirs to know: every file of their folders)
        all["plugin_models"] = dirs.plugin_models();
        all
    })
    .await
    .unwrap_or(Value::Null)
}

/// The node library of this backend (nodes.rs).
async fn library(State(app): St) -> Response {
    crate::bare::library(app.inst().options.api_nodes).into_response()
}

async fn info(State(app): St) -> Json<Value> {
    let inst = app.inst();
    if inst.no_engine {
        return Json(json!({
            "name": inst.name, "version": crate::home::VERSION, "api": crate::home::API, "engine": false,
            "nodes": crate::nodes::library(inst.options.api_nodes).id, "metadata": inst.options.metadata,
            "families": {}, "models": models_of(&app).await, "store": true
        }));
    }
    let families: serde_json::Map<String, Value> = instance::FAMILIES.iter().map(|f| (f.to_string(), instance::family_describe(f))).collect();
    let models = models_of(&app).await;
    // (plugins that parts of this backend wait for, and what for: a front end can offer them)
    let mut lacks: serde_json::Map<String, Value> = crate::language::missing().map(|why| (crate::language::OFFICIAL.to_owned(), json!(why))).into_iter().collect();
    if crate::plugins::pictures::installed().is_none() {
        lacks.insert(crate::plugins::pictures::NAME.to_owned(), json!(crate::plugins::pictures::MISSING));
    }
    Json(json!({
        "lacks": lacks,
        "name": inst.name, "version": crate::home::VERSION, "api": crate::home::API, "mode": inst.mode, "device": inst.device,
        "tasks": instance::TASKS, "families": families, "models": models, "services": true, "compress": true, "store": true, "vision": true, "speech": true, "music": true,
        "engine": true, "nodes": crate::nodes::library(inst.options.api_nodes).id, "metadata": inst.options.metadata,
    }))
}

async fn list_models(State(app): St) -> Json<Value> {
    Json(models_of(&app).await)
}

/// The instance's settings with a setup's task and models in place: what it leaves out is filled in.
fn setup_instance(base: &Instance, s: &Setup) -> Result<Instance> {
    let mut d = base.clone();
    // (one listing of the machine's folders for the whole check)
    d.model_dirs = Some(d.dirs());
    d.defaults = serde_json::Map::new();
    let loras = s.loras.iter().map(|f| LoraEntry { name: f.clone(), file: f.clone(), strength: 1.0, enabled: false }).collect();
    let asked = korat_pictures::instance::Setup { task: instance::TaskCfg { kind: s.task.clone(), ..Default::default() }, models: ModelSet { loras, ..s.models.clone() }, ..Default::default() };
    let all = crate::pictures::with(crate::pictures::Folders::of(&d), || korat_pictures::instance::filled(&asked))?;
    (d.task, d.models) = (all.task, all.models);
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

async fn prompt(State(app): St, Json(mut p): Json<crate::graph::Prompt>) -> ApiResult<Response> {
    if p.outputs.is_empty() {
        return Err(err(StatusCode::BAD_REQUEST, "no outputs asked for"));
    }
    p.preview &= app.inst().options.previews;
    // (in the library's nodes: as the runner has them, and its answers in theirs)
    if p.protocol != crate::nodes::PROTOCOL {
        return Err(err(StatusCode::BAD_REQUEST, format!("expected node protocol {}", crate::nodes::PROTOCOL)));
    }
    // Keep the owning plugins busy by their public node names. Lowering
    // replaces several of those names with engine operations.
    let plugins: Vec<String> = p.nodes.values().filter_map(|n| {
        if crate::plugins::pictures::has(&n.ty) {
            return Some(crate::plugins::pictures::NAME.to_owned());
        }
        if let Some((_, owner)) = crate::plugins::MOVED.iter().find(|(key, _)| *key == n.ty) {
            return Some((*owner).to_owned());
        }
        n.ty.split_once('.').map(|(owner, _)| korat_plugin_host::source::current_id(owner).to_owned())
    }).collect();
    let (mut p, names) = match crate::nodes::engine::expand(p) {
        Ok(x) => x,
        Err(r) => return Ok((StatusCode::BAD_REQUEST, Json(json!({"error": r.why, "node": r.node}))).into_response()),
    };
    let (id, _) = app.new_job("graph");
    if let Some(j) = app.jobs.lock().unwrap().get_mut(&id) {
        j.names = names;
        j.plugins = plugins;
    }
    // (models whose loaders have them compressed first: jobs of their own, right ahead of it)
    let asked = std::mem::take(&mut p.compress);
    let mut works = Vec::new();
    if !asked.is_empty() {
        let (dirs, job) = (app.inst().dirs(), id.clone());
        let packs = tokio::task::spawn_blocking(move || crate::packing::ahead(&dirs, &asked, Some(&job))).await.map_err(|e| anyhow!("{e}"))?;
        works.extend(packs.into_iter().map(|a| (app.new_job("pack").0, Work::Pack(a))));
    }
    works.push((id.clone(), Work::Graph(p)));
    app.queue.push(works);
    Ok((StatusCode::ACCEPTED, Json(json!({"id": id, "object": "prompt", "status": "queued"}))).into_response())
}

pub(crate) async fn file(State(app): St, axum::extract::Path((id, k)): axum::extract::Path<(String, usize)>) -> ApiResult<Response> {
    let o = app.jobs.lock().unwrap().get(&id).and_then(|j| j.files.get(k).cloned());
    let o = o.ok_or_else(|| err(StatusCode::NOT_FOUND, "no such picture"))?;
    Ok(([(axum::http::header::CONTENT_TYPE, o.mime)], axum::body::Body::from(o.bytes.clone())).into_response())
}
