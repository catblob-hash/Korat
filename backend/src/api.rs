//! The inference API (vLLM-style): /v1/models, /v1/generations (JSON, streamed as server-sent events, or
//! asynchronous), /v1/prompt-enhance, /v1/status. Its jobs go into the instance's one queue (queue.rs) and run on the
//! setup the queue last switched to; nothing here switches it (the local interface does, studio.rs, where these same
//! calls are served too).

use crate::jobs::{self, GenerateRequest, Output};
use crate::pe;
use crate::queue::Work;
use crate::state::{Active, App};
use anyhow::anyhow;
use axum::{
    body::Body,
    extract::{DefaultBodyLimit, Path as AxPath, Request, State},
    http::{header, HeaderMap, StatusCode},
    middleware::{self, Next},
    response::{sse::{Event, KeepAlive, Sse}, IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use base64::Engine as _;
use futures_util::stream::{self, Stream, StreamExt};
use serde_json::{json, Value};
use std::convert::Infallible;
use std::sync::Arc;
use tokio::sync::broadcast;

type St = State<Arc<App>>;

#[derive(Debug)]
pub struct ApiError(pub StatusCode, pub String);
impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.0, Json(json!({"error": {"message": self.1, "code": self.0.as_u16()}}))).into_response()
    }
}
impl<E: Into<anyhow::Error>> From<E> for ApiError {
    fn from(e: E) -> Self {
        ApiError(StatusCode::BAD_REQUEST, format!("{:#}", e.into()))
    }
}
pub(crate) fn err(code: StatusCode, msg: impl Into<String>) -> ApiError {
    ApiError(code, msg.into())
}
pub(crate) type ApiResult<T> = std::result::Result<T, ApiError>;

pub fn router(app: Arc<App>) -> Router {
    let r = routes().layer(middleware::from_fn_with_state(app.clone(), auth)).layer(DefaultBodyLimit::max(app.inst().options.max_upload.unwrap_or(256 << 20))).with_state(app.clone());
    let r = if app.root_path.is_empty() { r } else { Router::new().nest(&app.root_path, r) };
    let own = app.inst().options.cors.clone();
    match app.serving.as_ref().map(|s| s.origins.clone()).or(Some(own)).filter(|o| !o.is_empty()) {
        Some(origins) => r.layer(middleware::from_fn(move |req: Request, next: Next| cors(origins.clone(), req, next))),
        None => r,
    }
}

/// CORS for browsers calling the API from other sites (--allowed-origins): preflights answered here, before the key
/// is asked for.
async fn cors(origins: Vec<String>, req: Request, next: Next) -> Response {
    let origin = req.headers().get(header::ORIGIN).and_then(|v| v.to_str().ok()).map(str::to_owned);
    let allow = origin.filter(|o| origins.iter().any(|a| a == "*" || a == o));
    let preflight = req.method() == axum::http::Method::OPTIONS && req.headers().contains_key(header::ACCESS_CONTROL_REQUEST_METHOD);
    let mut res = if preflight { StatusCode::NO_CONTENT.into_response() } else { next.run(req).await };
    if let Some(o) = allow {
        let h = res.headers_mut();
        let v = |s: &str| header::HeaderValue::from_str(s).unwrap_or(header::HeaderValue::from_static(""));
        h.insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, v(if origins.iter().any(|a| a == "*") { "*" } else { &o }));
        h.insert(header::VARY, header::HeaderValue::from_static("Origin"));
        if preflight {
            h.insert(header::ACCESS_CONTROL_ALLOW_METHODS, header::HeaderValue::from_static("GET, POST, DELETE, OPTIONS"));
            h.insert(header::ACCESS_CONTROL_ALLOW_HEADERS, header::HeaderValue::from_static("authorization, content-type, x-api-key, anthropic-version, openai-organization"));
            h.insert(header::ACCESS_CONTROL_MAX_AGE, header::HeaderValue::from_static("86400"));
        }
    }
    res
}

/// The calls, for the inference API's address (behind its key) and the local interface's.
pub fn routes() -> Router<Arc<App>> {
    Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(models))
        .route("/v1/status", get(status))
        .route("/v1/generations", post(create))
        .route("/v1/generations/{id}", get(get_job))
        .route("/v1/generations/{id}/events", get(job_events))
        .route("/v1/generations/{id}/content", get(job_content))
        .route("/v1/generations/{id}/cancel", post(cancel))
        .route("/v1/prompt-enhance/{id}/cancel", post(cancel))
        .route("/v1/prompt-enhance", post(prompt_enhance))
        .merge(crate::vision::routes())
        .merge(crate::speech::routes())
        .merge(crate::speech_session::routes())
        .merge(crate::music::routes())
        .merge(crate::openai::routes())
}

async fn auth(State(app): St, req: Request, next: Next) -> Response {
    let key = app.inst.read().unwrap().api_key.clone();
    if key.is_empty() {
        let own = app.inst().options.cors.clone();
        let origins = app.serving.as_ref().map(|s| s.origins.as_slice()).filter(|o| !o.is_empty()).unwrap_or(&own);
        if let Err(why) = crate::doors::page(req.headers(), origins) {
            return err(StatusCode::FORBIDDEN, why).into_response();
        }
    }
    if !key.is_empty() && req.uri().path() != "/health" {
        // (OpenAI's Authorization: Bearer, or Anthropic's x-api-key)
        let h = req.headers();
        let bearer = h.get(header::AUTHORIZATION).and_then(|v| v.to_str().ok()).map(|v| v.strip_prefix("Bearer ").unwrap_or(v));
        let x = h.get("x-api-key").and_then(|v| v.to_str().ok());
        // (as long for a near miss as for a far one)
        let same = |k: Option<&str>| k.is_some_and(|k| k.len() == key.len() && k.bytes().zip(key.bytes()).fold(0, |d, (a, b)| d | (a ^ b)) == 0);
        let ok = same(bearer) | same(x);
        if !ok {
            return err(StatusCode::UNAUTHORIZED, "missing or wrong API key").into_response();
        }
    }
    next.run(req).await
}

pub(crate) async fn health(State(app): St) -> Json<Value> {
    Json(json!({"ok": true, "name": app.inst.read().unwrap().name}))
}

/// Under `serve`: the one model served. An instance: the diffusion models in the model folder (the ids a setup names
/// its DiT by) and the language models (chat by name).
async fn models(State(app): St) -> Json<Value> {
    if let Some(s) = &app.serving {
        return Json(crate::openai::served_models(s));
    }
    let dirs = app.inst().dirs();
    let kinds = ["diffusion_models".to_owned(), "llm".to_owned(), "text_encoders".to_owned()];
    let all = tokio::task::spawn_blocking(move || crate::admin::models_json(&dirs, &kinds, None)).await.unwrap_or(Value::Null);
    // (the services first: what its front end offers)
    let mut data: Vec<Value> = app.services.lock().unwrap().iter().map(|h| h.listed()).collect();
    if let Some(a) = all["diffusion_models"].as_array() {
        data.extend(a.iter().map(|m| json!({"id": m["name"], "object": "model", "owned_by": "korat", "family": m["family"], "tasks": m["tasks"]})));
    }
    if let Some(a) = all["llm"].as_array() {
        data.extend(a.iter().filter(|m| m["error"].is_null()).map(|m| {
            let mut v = json!({"id": m["name"], "object": "model", "owned_by": "korat", "type": "chat"});
            if m["ctx"].is_u64() {
                v["max_model_len"] = m["ctx"].clone();
            }
            let takes: Vec<&str> = m["modalities"].as_array().into_iter().flatten().filter_map(Value::as_str).collect();
            crate::services::listed_modalities(&mut v, &takes);
            v
        }));
    }
    if let Some(a) = all["text_encoders"].as_array() {
        data.extend(a.iter().filter(|m| m["pe"] == true).map(|m| json!({"id": m["name"], "object": "model", "owned_by": "korat", "type": "chat"})));
    }
    Json(json!({"object": "list", "data": data}))
}

async fn status(State(app): St) -> ApiResult<Json<Value>> {
    let id = format!("status-{}", uuid::Uuid::new_v4());
    let eng = if app.engine.running().await {
        tokio::time::timeout(std::time::Duration::from_secs(5), app.engine.run(json!({"cmd": "status", "id": id}), |_| {}))
            .await
            .unwrap_or_else(|_| Err(anyhow!("engine status timed out")))
            .unwrap_or_else(|e| json!({"error": format!("{e:#}")}))
    } else {
        json!({"running": false})
    };
    let (queued, running) = {
        let g = app.jobs.lock().unwrap();
        (g.values().filter(|j| j.status == "queued").count(), g.values().filter(|j| j.status == "running").count())
    };
    let st = app.stats.lock().unwrap();
    let now = std::time::Instant::now();
    let recent: Vec<_> = st.last.iter().filter(|(t, _)| now.duration_since(*t).as_secs() < 300).collect();
    let inst = app.inst();
    Ok(Json(json!({
        "name": inst.name, "mode": inst.mode,
        "queued": queued, "running": running, "done": st.done, "failed": st.failed,
        "throughput_5min_per_s": recent.len() as f64 / 300.0,
        "engine": eng,
    })))
}

/// A generation's answer: what it made (`more`: further files behind the first).
pub(crate) fn result_json(id: &str, model: &str, o: &Output, more: &[Arc<Output>]) -> Value {
    let data: Vec<Value> = std::iter::once(o)
        .chain(more.iter().map(|m| &**m))
        .map(|o| json!({"b64_json": base64::engine::general_purpose::STANDARD.encode(&o.bytes), "mime_type": o.mime, "width": o.width, "height": o.height}))
        .collect();
    json!({
        "id": id, "object": "generation", "model": model, "status": "done",
        "data": data,
        "seed": o.seed, "params": o.params, "timings": o.timings,
    })
}

/// Refuses more work than the queue takes (429).
pub(crate) fn room_for(app: &App, more: usize) -> ApiResult<()> {
    let inst = app.inst();
    let limit = inst.max_queue as usize + if inst.mode == crate::instance::Mode::Single { 1 } else { inst.max_active as usize };
    if app.unfinished() + more > limit {
        return Err(err(StatusCode::TOO_MANY_REQUESTS, format!("queue full ({limit} jobs)")));
    }
    Ok(())
}

/// A generation into the queue (on the setup of the last switch before it).
pub(crate) async fn create(State(app): St, Json(body): Json<Value>) -> ApiResult<Response> {
    if body.get("setup").is_some() {
        return Err(err(StatusCode::BAD_REQUEST, "a generation names no setup: switch first (the local interface: /studio/switch, or both at once in /studio/queue)"));
    }
    let req: GenerateRequest = serde_json::from_value(body).map_err(|e| err(StatusCode::BAD_REQUEST, format!("{e}")))?;
    room_for(&app, 1)?;
    let (stream_mode, async_mode) = (req.stream, req.async_);
    let (id, rx) = app.new_job("gen");
    let task = crate::openai::task_of(&app, &req);
    crate::openai::push_jobs(&app, task, vec![(id.clone(), Work::Generate(req))]);
    respond(&app, id, rx, stream_mode, async_mode).await
}

/// A generation whose turn has come, on `a` (detached from the request: a closed connection does not cancel it;
/// POST .../cancel does).
pub(crate) async fn run_generation(app: &Arc<App>, a: Arc<Active>, id: &str, req: GenerateRequest) {
    app.job_event(id, json!({"event": "started", "id": id, "model": a.inst.name}));
    let t0 = std::time::Instant::now();
    match jobs::generate(app, &a, id, req).await {
        Ok(made) => {
            let o = Arc::new(made);
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            {
                let mut st = app.stats.lock().unwrap();
                st.done += 1;
                st.busy_ms += ms;
                st.last.push_back((std::time::Instant::now(), ms));
                while st.last.len() > 2000 {
                    st.last.pop_front();
                }
            }
            if let Some(j) = app.jobs.lock().unwrap().get_mut(id) {
                j.output = Some(o.clone());
            }
            let mut done = result_json(id, &a.inst.name, &o, &[]);
            done["event"] = json!("done");
            app.job_event(id, done);
        }
        Err(e) => {
            let msg = format!("{e:#}");
            let ev = if msg == "cancelled" { "cancelled" } else { "error" };
            if ev == "error" {
                app.stats.lock().unwrap().failed += 1;
                tracing::warn!("job {id} failed: {msg}");
            }
            if let Some(j) = app.jobs.lock().unwrap().get_mut(id) {
                j.error = Some(msg.clone());
            }
            app.job_event(id, json!({"event": ev, "id": id, "message": msg}));
        }
    }
}

/// The answer to a new job: its id at once (`async`), its events as they come (`stream`), or its result at the end.
pub(crate) async fn respond(app: &Arc<App>, id: String, mut rx: broadcast::Receiver<Value>, stream_mode: bool, async_mode: bool) -> ApiResult<Response> {
    if async_mode {
        return Ok((StatusCode::ACCEPTED, Json(json!({"id": id, "object": "generation", "status": "queued"}))).into_response());
    }
    if stream_mode {
        return Ok(sse_for(app, &id).into_response());
    }
    // wait for the end
    loop {
        match rx.recv().await {
            Ok(ev) => match ev["event"].as_str() {
                Some("done") => {
                    let mut v = ev.clone();
                    v.as_object_mut().unwrap().remove("event");
                    return Ok(Json(v).into_response());
                }
                Some("error") => return Err(err(StatusCode::INTERNAL_SERVER_ERROR, ev["message"].as_str().unwrap_or("error"))),
                Some("cancelled") => return Err(err(StatusCode::CONFLICT, "cancelled")),
                _ => {}
            },
            Err(broadcast::error::RecvError::Lagged(_)) => continue,
            Err(_) => return Err(err(StatusCode::INTERNAL_SERVER_ERROR, "job vanished")),
        }
    }
}

/// replay of a job's events so far, then the live ones, as SSE; ends after done / error / cancelled
pub(crate) fn sse_for(app: &Arc<App>, id: &str) -> Sse<impl Stream<Item = Result<Event, Infallible>>> {
    let (past, rx) = {
        let g = app.jobs.lock().unwrap();
        match g.get(id) {
            Some(j) => (j.events.clone(), Some(j.tx.subscribe())),
            None => (vec![json!({"event": "error", "id": id, "message": "no such job"})], None),
        }
    };
    let terminal = |v: &Value| matches!(v["event"].as_str(), Some("done" | "error" | "cancelled"));
    let ended = past.iter().any(terminal);
    let to_event = |v: Value| -> Result<Event, Infallible> {
        Ok(Event::default().event(v["event"].as_str().unwrap_or("message").to_string()).data(v.to_string()))
    };
    let replay = stream::iter(past.into_iter().map(to_event));
    let live = stream::unfold((rx, ended), move |(rx, ended)| async move {
        if ended {
            return None;
        }
        let mut rx = rx?;
        loop {
            match rx.recv().await {
                Ok(v) => {
                    let end = terminal(&v);
                    return Some((to_event(v), (Some(rx), end)));
                }
                Err(broadcast::error::RecvError::Lagged(_)) => continue,
                Err(_) => return None,
            }
        }
    });
    Sse::new(replay.chain(live)).keep_alive(KeepAlive::default())
}

pub(crate) async fn job_events(State(app): St, AxPath(id): AxPath<String>) -> Response {
    sse_for(&app, &id).into_response()
}

pub(crate) async fn get_job(State(app): St, AxPath(id): AxPath<String>) -> ApiResult<Json<Value>> {
    if id.starts_with("vision-") && app.jobs.lock().unwrap().get(&id).is_some_and(|j| j.status == "done") {
        return Ok(Json(crate::vision::result(&app, &id, false)));
    }
    if id.starts_with("music-") && app.jobs.lock().unwrap().get(&id).is_some_and(|j| j.status == "done") {
        return Ok(Json(crate::music::result(&app, &id, false)));
    }
    if id.starts_with("speech-") && app.jobs.lock().unwrap().get(&id).is_some_and(|j| j.status == "done") {
        return Ok(Json(crate::speech::result(&app, &id)));
    }
    let g = app.jobs.lock().unwrap();
    let j = g.get(&id).ok_or_else(|| err(StatusCode::NOT_FOUND, "no such job (finished jobs are kept 10 minutes)"))?;
    if let Some(o) = &j.output {
        return Ok(Json(result_json(&id, o.params["model"].as_str().unwrap_or(""), o, &j.files)));
    }
    let last_step = j.events.iter().rev().find(|e| e["event"] == "step").cloned();
    let stage = j.events.iter().rev().find(|e| e["event"] == "stage").map(|e| e["stage"].clone());
    Ok(Json(json!({"id": id, "object": "generation", "status": j.status, "created": j.created, "error": j.error,
                   "stage": stage, "progress": last_step.map(|s| json!({"step": s["step"], "total": s["total"]}))})))
}

/// What a job made; `?index=N`: the Nth of several.
pub(crate) async fn job_content(State(app): St, AxPath(id): AxPath<String>, q: axum::extract::Query<std::collections::HashMap<String, String>>) -> ApiResult<Response> {
    let k = q.get("index").and_then(|i| i.parse::<usize>().ok()).unwrap_or(0);
    let o = app.jobs.lock().unwrap().get(&id).and_then(|j| if k == 0 { j.output.clone() } else { j.files.get(k - 1).cloned() });
    let o = o.ok_or_else(|| err(StatusCode::NOT_FOUND, "no finished output for this job"))?;
    Ok(([(header::CONTENT_TYPE, o.mime)], Body::from(o.bytes.clone())).into_response())
}

pub(crate) async fn cancel(State(app): St, AxPath(id): AxPath<String>) -> ApiResult<Json<Value>> {
    if !id.starts_with("pe-") && !app.jobs.lock().unwrap().contains_key(&id) {
        return Err(err(StatusCode::NOT_FOUND, "no such job"));
    }
    // (a compression, or the one a job waits for)
    if crate::packing::cancel(&id) {
        return Ok(Json(json!({"id": id, "cancel": "requested"})));
    }
    if crate::graph::cancel(&app, &id).await {
        return Ok(Json(json!({"id": id, "cancel": "requested"})));
    }
    // (not started: it never will)
    if app.queue.cancel(&id) {
        if !id.starts_with("pe-") {
            app.job_event(&id, json!({"event": "cancelled", "id": id, "message": "cancelled"}));
        }
        return Ok(Json(json!({"id": id, "cancel": "done"})));
    }
    // (what is over stays as it is)
    let there = app.engine.has(&id);
    app.engine.cancel(&id).await?;
    Ok(Json(json!({"id": id, "cancel": if there { "requested" } else { "done" }})))
}

/// A prompt enhancement into the queue (by the prompt enhancer of the setup it runs on).
async fn prompt_enhance(State(app): St, headers: HeaderMap, Json(req): Json<pe::PeRequest>) -> ApiResult<Response> {
    let imgs = req.images.iter().map(|s| jobs::decode_image(s)).collect::<anyhow::Result<Vec<_>>>()?;
    let id = format!("pe-{}", &uuid::Uuid::new_v4().simple().to_string()[..16]);
    let want_stream = req.stream || headers.get(header::ACCEPT).and_then(|v| v.to_str().ok()).map(|v| v.contains("text/event-stream")).unwrap_or(false);
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<Value>();
    let _ = tx.send(json!({"event": "queued", "id": id}));
    app.queue.push(vec![(id.clone(), Work::Enhance(req, imgs, tx))]);
    if want_stream {
        let s = stream::unfold(rx, |mut rx| async move {
            let v = rx.recv().await?;
            Some((Ok::<_, Infallible>(Event::default().event(v["event"].as_str().unwrap_or("message").to_string()).data(v.to_string())), rx))
        });
        return Ok(Sse::new(s).keep_alive(KeepAlive::default()).into_response());
    }
    let mut rx = rx;
    let mut last = Value::Null;
    while let Some(v) = rx.recv().await {
        if v["event"] != "delta" {
            last = v;
        }
    }
    match last["event"].as_str() {
        Some("done") => Ok(Json(json!({"id": id, "text": last["text"], "timings": last["timings"]})).into_response()),
        _ => Err(err(StatusCode::INTERNAL_SERVER_ERROR, last["message"].as_str().unwrap_or("prompt enhancement failed"))),
    }
}

/// A prompt enhancement whose turn has come, by `a`'s prompt enhancer; its events go to `tx` (the channel closes at
/// the end).
pub(crate) async fn run_enhance(app: &Arc<App>, a: Arc<Active>, id: &str, req: pe::PeRequest, imgs: Vec<image::RgbaImage>, tx: tokio::sync::mpsc::UnboundedSender<Value>) {
    let fail = |m: &str| {
        let _ = tx.send(json!({"event": "error", "id": id, "message": m}));
    };
    let Some(pm) = a.pe.clone() else {
        return fail("the setup has no prompt enhancer (its pe)");
    };
    let prompter = if pm.qwen35 { a.prompter35.as_ref() } else { a.prompter.as_ref() };
    let Some(prompter) = prompter else {
        return fail("the tokenizer of the prompt enhancer is missing");
    };
    if !imgs.is_empty() && !pm.vision {
        return fail("the prompt enhancer has no vision tower (a GGUF LLM needs its mmproj GGUF in the same folder): send no images");
    }
    let scratch = a.inst.scratch().join(id);
    if let Err(e) = tokio::fs::create_dir_all(&scratch).await {
        return fail(&format!("{e}"));
    }
    let _ = tx.send(json!({"event": "started", "id": id}));
    let (flag, _seen) = crate::graph::watch(app, id);
    let work = pe::run_builtin(&app.engine, prompter, &pm, id, scratch.clone(), &req, &imgs, |t| {
        let _ = tx.send(json!({"event": "delta", "text": t}));
    });
    let r = tokio::select! { r = work => r, _ = crate::graph::let_go(app, id, &flag) => Err(anyhow!("cancelled")) };
    let _ = std::fs::remove_dir_all(&scratch);
    match r {
        Ok((text, timings)) => {
            let _ = tx.send(json!({"event": "done", "id": id, "text": text, "timings": timings}));
        }
        Err(e) => {
            let _ = tx.send(json!({"event": "error", "id": id, "message": format!("{e:#}")}));
        }
    }
}
