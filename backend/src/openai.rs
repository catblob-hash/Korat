//! The OpenAI- and Anthropic-compatible endpoints, as vLLM and SGLang serve them, on the inference API's address:
//!
//!   POST /v1/chat/completions   chat (stream or not; the thinking in `reasoning_content`; pictures for models that
//!                               see them)
//!   POST /v1/completions        plain text completion (no chat template)
//!   POST /v1/messages           Anthropic Messages (thinking blocks, streaming events)
//!   POST /v1/images/generations text to image
//!   POST /v1/images/edits       edit / inpaint / image to image / upscale (multipart, as OpenAI's, or JSON)
//!   POST /v1/videos             a video (OpenAI's Videos API: asynchronous; GET /v1/videos/{id}, .../content)
//!
//! Who answers: under `korat-serve serve <model>` (serve.rs) the one model it serves: a language model folder on
//! korat-llm (continuous batching), a single-file Qwen3.5 / Qwen3-VL language model on the image engine (one
//! generation at a time, through the queue), or a diffusion model (pictures, videos). An instance (an instance file's
//! `listen`) serves its queue's current models for pictures and videos, and any language model of its model folders
//! (by name) for chat.
//!
//! Fields these APIs do not have go in the body as they are (vLLM's extra_body): negative_prompt, seed, steps, cfg,
//! sampler, scheduler, params, precision, accel, loras (the native /v1/generations fields); top_k, min_p,
//! repetition_penalty, chat_template_kwargs.enable_thinking, reasoning_effort for chat.

use crate::api::{err, ApiResult};
use crate::instance::PeModel;
use crate::llm::{LlmEngine, Sampling};
use crate::pe::{self, PeRequest, ThinkSplit};
use crate::queue::Work;
use crate::state::App;
use crate::studio::Setup;
use anyhow::{anyhow, Result};
use axum::{
    body::{Body, Bytes},
    extract::{FromRequest, Multipart, Path as AxPath, Request, State},
    http::{header, HeaderMap, StatusCode},
    response::{sse::{Event, KeepAlive, Sse}, IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use base64::Engine as _;
use image::RgbaImage;
use serde_json::{json, Map, Value};
use std::convert::Infallible;
use std::sync::Arc;
use tokio::sync::{broadcast, mpsc};

type St = State<Arc<App>>;

// ------------------------------------------------------------------ what is served

/// What `korat-serve serve <model>` serves (one model, as vLLM).
pub struct Serving {
    /// the name requests give as `model` (--served-model-name, else the model's file or folder name)
    pub name: String,
    /// the model as it was given (a path or a name in the model folders)
    pub root: String,
    pub what: Served,
    /// CORS: the origins allowed ("*": any)
    pub origins: Vec<String>,
    /// the task of the last switch queued (a request for another task queues a switch first)
    pub last_task: std::sync::Mutex<String>,
}

pub enum Served {
    /// a language model folder on korat-llm
    Llm(Arc<LlmEngine>),
    /// a single-file language model on the image engine
    Pe(PeModel),
    /// a diffusion model: its setup (the task filled per request) and its family
    Media(Setup, &'static str),
}

impl Serving {
    pub fn kind(&self) -> &'static str {
        match self.what {
            Served::Llm(_) | Served::Pe(_) => "chat",
            Served::Media(_, f) if crate::instance::family_tasks(f).iter().any(|t| t.contains("video") || *t == "avatar") => "video",
            Served::Media(..) => "image",
        }
    }
}

pub fn routes() -> Router<Arc<App>> {
    Router::new()
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/completions", post(completions))
        .route("/v1/messages", post(messages))
        .route("/v1/images/generations", post(images_generations))
        .route("/v1/images/edits", post(images_edits))
        .route("/v1/videos", post(videos_create).get(videos_list))
        .route("/v1/videos/{id}", get(video_get).delete(video_delete))
        .route("/v1/videos/{id}/content", get(video_content))
}

/// Queues `items`, after a switch to the served diffusion model's setup for `task` (None: the setup's own) when the
/// last one queued was for another task. (An instance: as they are, on its queue's current setup.)
pub(crate) fn push_jobs(app: &App, task: Option<&str>, mut items: Vec<(String, Work)>) {
    if let Some(Serving { what: Served::Media(setup, _), last_task, .. }) = app.serving.as_deref() {
        let mut last = last_task.lock().unwrap();
        let task = task.unwrap_or(&setup.task).to_owned();
        if *last != task {
            let (sid, _) = app.new_job("sw");
            items.insert(0, (sid, Work::Switch(Setup { task: task.clone(), ..setup.clone() })));
            *last = task;
        }
        app.queue.push(items);
        return;
    }
    app.queue.push(items);
}

/// After a failed job: the next request queues its switch again (the failure may have been the switch's).
pub(crate) fn forget_switch(app: &App) {
    if let Some(s) = app.serving.as_deref() {
        s.last_task.lock().unwrap().clear();
    }
}

/// The task a native /v1/generations request runs as under `serve` (pictures given: an edit where the model edits).
pub(crate) fn task_of(app: &App, r: &crate::jobs::GenerateRequest) -> Option<&'static str> {
    let f = media_family(app)?;
    let tasks = crate::instance::family_tasks(f);
    if !r.inputs.images.is_empty() && tasks.contains(&"image-edit") {
        return Some("image-edit");
    }
    if tasks.contains(&"text-to-image") {
        return Some("text-to-image");
    }
    None
}

/// The answer to GET /v1/models under `serve`: the one model.
pub fn served_models(s: &Serving) -> Value {
    json!({"object": "list", "data": [{"id": s.name, "object": "model", "created": now(), "owned_by": "korat", "root": s.root, "parent": null, "type": s.kind()}]})
}

fn now() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

fn short_id() -> String {
    uuid::Uuid::new_v4().simple().to_string()[..24].to_owned()
}

/// A request's `model`, checked against what is served (vLLM answers 404 for another name).
fn check_model(s: &Serving, model: Option<&str>) -> ApiResult<()> {
    match model {
        Some(m) if !m.is_empty() && m != s.name && m != s.root => Err(err(StatusCode::NOT_FOUND, format!("The model `{m}` does not exist (this server serves `{}`).", s.name))),
        _ => Ok(()),
    }
}

// ------------------------------------------------------------------ chat: what both kinds of language model take

/// A message of a conversation, its pictures decoded.
pub struct ChatMsg {
    pub role: String,
    pub text: String,
    /// an earlier assistant turn's thinking
    pub reasoning: Option<String>,
    pub images: Vec<RgbaImage>,
}

#[derive(Default, Clone, Debug)]
pub struct ChatOpts {
    /// None: the model's default (Qwen3.5 / Qwen4: on)
    pub thinking: Option<bool>,
    /// Qwen4: xhigh | high | low | off
    pub effort: Option<String>,
    pub max_tokens: Option<u32>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<i32>,
    pub min_p: Option<f32>,
    pub presence_penalty: Option<f32>,
    pub repetition_penalty: Option<f32>,
    pub seed: Option<u64>,
    pub stop: Vec<String>,
    pub ignore_eos: bool,
}

/// What a generation gives, as it comes.
#[derive(Debug)]
pub enum Piece {
    Reasoning(String),
    Content(String),
    End { finish: &'static str, stop: Option<String>, prompt: usize, completion: usize, cached: u64 },
    Fail(String),
}

/// A chat generation under way: its pieces, and what cancels it (when the client goes away).
struct Gen {
    rx: mpsc::UnboundedReceiver<Piece>,
    cancel: Cancel,
    model: String,
}

/// Cancels a generation when dropped before `done` (the client went away).
struct Cancel(Option<Box<dyn FnOnce() + Send>>);

impl Cancel {
    fn done(&mut self) {
        self.0 = None;
    }
}

impl Drop for Cancel {
    fn drop(&mut self) {
        if let Some(f) = self.0.take() {
            f();
        }
    }
}

/// Text that may end in a stop string: what can be passed on now (held back while it may be the start of one).
struct Stopper {
    stops: Vec<String>,
    text: String,
    sent: usize,
    hit: Option<String>,
}

impl Stopper {
    fn new(stops: Vec<String>) -> Self {
        Self { stops: stops.into_iter().filter(|s| !s.is_empty()).collect(), text: String::new(), sent: 0, hit: None }
    }

    fn push(&mut self, delta: &str) -> String {
        if self.hit.is_some() {
            return String::new();
        }
        self.text.push_str(delta);
        if let Some((at, s)) = self.stops.iter().filter_map(|s| self.text.find(s.as_str()).map(|i| (i, s.clone()))).min_by_key(|(i, _)| *i) {
            self.hit = Some(s);
            let out = self.text.get(self.sent..at).unwrap_or("").to_owned();
            self.sent = at;
            return out;
        }
        let hold = self.stops.iter().map(|s| (1..s.len()).rev().find(|k| s.is_char_boundary(*k) && self.text.ends_with(&s[..*k])).unwrap_or(0)).max().unwrap_or(0);
        let upto = self.text.len() - hold;
        if upto <= self.sent || !self.text.is_char_boundary(upto) {
            return String::new();
        }
        let out = self.text[self.sent..upto].to_owned();
        self.sent = upto;
        out
    }

    /// What was held back, at the end.
    fn rest(&mut self) -> String {
        if self.hit.is_some() {
            return String::new();
        }
        let out = self.text.get(self.sent..).unwrap_or("").to_owned();
        self.sent = self.text.len();
        out
    }
}

/// Passes pieces on through the stop strings; a stop hit cancels the generation and ends with finish "stop".
fn pass(tx: &mpsc::UnboundedSender<Piece>, stopper: &mut Stopper, k: usize, d: String) -> bool {
    if k == 0 {
        let _ = tx.send(Piece::Reasoning(d));
        return true;
    }
    let out = stopper.push(&d);
    if !out.is_empty() {
        let _ = tx.send(Piece::Content(out));
    }
    stopper.hit.is_none()
}

/// The chat model a request goes to: the served one, else (an instance) a language model of the model folders by
/// name (the first there is when none is named).
fn chat_model(app: &Arc<App>, model: Option<&str>) -> ApiResult<(Either, String)> {
    if let Some(s) = &app.serving {
        check_model(s, model)?;
        return match &s.what {
            Served::Llm(e) => Ok((Either::Llm(e.clone()), s.name.clone())),
            Served::Pe(pm) => Ok((Either::Pe(pm.clone()), s.name.clone())),
            Served::Media(..) => Err(err(StatusCode::BAD_REQUEST, format!("`{}` is a diffusion model: use /v1/images or /v1/videos", s.name))),
        };
    }
    let dirs = app.inst().dirs();
    let path = match model.filter(|m| !m.is_empty()) {
        Some(m) => dirs.resolve("text_encoders", m).ok_or_else(|| err(StatusCode::NOT_FOUND, format!("The model `{m}` does not exist.")))?,
        None => dirs.first("text_encoders", |p| crate::models::te_caps(p).lm_head).map(|f| f.1).ok_or_else(|| err(StatusCode::NOT_FOUND, "no language model in the model folders"))?,
    };
    let pm = crate::instance::pe_model_at(&path).map_err(|e| err(StatusCode::BAD_REQUEST, format!("{e:#}")))?;
    let name = model.map(str::to_owned).unwrap_or_else(|| path.file_name().map(|f| f.to_string_lossy().into_owned()).unwrap_or_default());
    Ok((Either::Pe(pm), name))
}

enum Either {
    Llm(Arc<LlmEngine>),
    Pe(PeModel),
}

/// Starts a chat (or, `raw`, a plain completion of `raw`'s text).
async fn start(app: &Arc<App>, model: Option<&str>, msgs: Vec<ChatMsg>, raw: Option<String>, o: ChatOpts) -> ApiResult<Gen> {
    let (m, name) = chat_model(app, model)?;
    let (tx, rx) = mpsc::unbounded_channel::<Piece>();
    match m {
        Either::Llm(e) => {
            let (ids, cache_at, thinking) = match &raw {
                Some(t) => (e.encode(t)?, Vec::new(), false),
                None => {
                    let (prompt, thinking, marks) = e.render(&msgs, &o).map_err(|e| err(StatusCode::BAD_REQUEST, format!("{e:#}")))?;
                    let (ids, cache_at) = e.tokens(&prompt, &marks)?;
                    (ids, cache_at, thinking)
                }
            };
            let id = format!("llm-{}", short_id());
            let s = Sampling {
                max_tokens: o.max_tokens.unwrap_or(if raw.is_some() { 16 } else { 4096 }),
                temperature: o.temperature.unwrap_or(if thinking { 1.0 } else { 0.7 }),
                top_p: o.top_p.unwrap_or(if thinking { 0.95 } else { 0.8 }),
                top_k: o.top_k.unwrap_or(20),
                min_p: o.min_p.unwrap_or(0.0),
                presence_penalty: o.presence_penalty.unwrap_or(0.0),
                repetition_penalty: o.repetition_penalty.unwrap_or(1.0),
                seed: o.seed,
                ignore_eos: o.ignore_eos,
            };
            let mut events = e.generate(&id, &ids, &s, &cache_at).await;
            let prompt_tokens = ids.len();
            let stops = o.stop.clone();
            let eng = e.clone();
            let id2 = id.clone();
            tokio::spawn(async move {
                let mut split = ThinkSplit::new(thinking);
                let mut stopper = Stopper::new(stops);
                let mut toks: Vec<u32> = Vec::new();
                let mut n = 0usize;
                let mut text_len = 0usize;
                let end = loop {
                    let Some(v) = events.recv().await else { break Piece::Fail("the language model engine went away".into()) };
                    if let Some(t) = v.get("tokens").and_then(|t| t.as_array()) {
                        n += t.len();
                        toks.extend(t.iter().filter_map(|x| x.as_u64()).map(|x| x as u32));
                        let text = eng.decode(&toks);
                        if !text.ends_with('\u{fffd}') && text.len() > text_len && text.is_char_boundary(text_len) {
                            let delta = text[text_len..].to_owned();
                            text_len = text.len();
                            let mut go = true;
                            for (k, d) in split.push(&delta) {
                                go &= pass(&tx, &mut stopper, k, d);
                            }
                            if !go {
                                eng.cancel(&id2);
                                break Piece::End { finish: "stop", stop: stopper.hit.clone(), prompt: prompt_tokens, completion: n, cached: 0 };
                            }
                        }
                    }
                    if let Some(d) = v.get("done").and_then(|d| d.as_str()) {
                        let cached = v.get("cached_tokens").and_then(|x| x.as_u64()).unwrap_or(0);
                        break Piece::End { finish: if d == "length" { "length" } else { "stop" }, stop: None, prompt: prompt_tokens, completion: n, cached };
                    }
                    if let Some(e) = v.get("error") {
                        break Piece::Fail(e.as_str().map(str::to_owned).unwrap_or_else(|| e.to_string()));
                    }
                };
                let rest = stopper.rest();
                if !rest.is_empty() {
                    let _ = tx.send(Piece::Content(rest));
                }
                let _ = tx.send(end);
            });
            let eng = e.clone();
            Ok(Gen { rx, cancel: Cancel(Some(Box::new(move || eng.cancel(&id)))), model: name })
        }
        Either::Pe(pm) => {
            if msgs.iter().any(|m| !m.images.is_empty()) && !pm.vision {
                return Err(err(StatusCode::BAD_REQUEST, "this model does not see pictures (a GGUF language model needs its mmproj GGUF in the same folder)"));
            }
            let id = format!("chat-{}", short_id());
            app.queue.push(vec![(id.clone(), Work::Chat(PeChat { pm, msgs, raw, opts: o, tx }))]);
            let app2 = app.clone();
            let id2 = id.clone();
            Ok(Gen {
                rx,
                cancel: Cancel(Some(Box::new(move || {
                    if !app2.queue.cancel(&id2) {
                        let app = app2.clone();
                        tokio::spawn(async move {
                            let _ = app.engine.cancel(&id2).await;
                        });
                    }
                }))),
                model: name,
            })
        }
    }
}

/// A chat on the image engine's language model (a queue item).
pub struct PeChat {
    pm: PeModel,
    msgs: Vec<ChatMsg>,
    raw: Option<String>,
    opts: ChatOpts,
    tx: mpsc::UnboundedSender<Piece>,
}

impl PeChat {
    pub fn cancelled(self) {
        let _ = self.tx.send(Piece::Fail("cancelled".into()));
    }
}

/// Runs a chat whose turn has come: its engine job is the queue item's id (a cancel of it cancels the job).
pub async fn run_pe_chat(app: &Arc<App>, id: &str, job: PeChat) {
    let PeChat { pm, msgs, raw, opts: o, tx } = job;
    let fail = |m: String| {
        let _ = tx.send(Piece::Fail(m));
    };
    let prompter = match crate::graph::pe_prompter(app, &pm) {
        Ok(p) => p,
        Err(e) => return fail(format!("{e:#}")),
    };
    let scratch = app.inst().scratch().join(id);
    if let Err(e) = tokio::fs::create_dir_all(&scratch).await {
        return fail(e.to_string());
    }
    let r: Result<()> = async {
        let pics: Vec<RgbaImage> = msgs.iter().flat_map(|m| m.images.iter().cloned()).collect();
        let req0 = PeRequest::default();
        let (files, sizes) = pe::prepare_images(&scratch, &pics, req0.image_area)?;
        let thinking = raw.is_none() && pm.qwen35 && o.thinking.unwrap_or(true);
        let tokens = match &raw {
            Some(t) => prompter.encode(t)?,
            None => {
                let turns: Vec<(String, String, usize)> = msgs.iter().map(|m| (m.role.clone(), m.text.clone(), m.images.len())).collect();
                prompter.conversation_tokens(&turns, &sizes, pe::assistant_prefix(&pm, if pm.qwen35 { Some(thinking) } else { None }))?
            }
        };
        let req = PeRequest {
            max_tokens: o.max_tokens.unwrap_or(if raw.is_some() { 16 } else { 4096 }),
            temperature: o.temperature.unwrap_or(if thinking { 1.0 } else { 0.7 }),
            top_p: o.top_p.unwrap_or(if thinking { 0.95 } else { 0.8 }),
            top_k: o.top_k.unwrap_or(20),
            min_p: o.min_p.unwrap_or(0.0),
            presence_penalty: o.presence_penalty.unwrap_or(0.0),
            repetition_penalty: o.repetition_penalty.unwrap_or(1.0),
            seed: o.seed,
            ..req0
        };
        let mut split = ThinkSplit::new(thinking);
        let mut stopper = Stopper::new(o.stop.clone());
        let mut stopped = false;
        let g = pe::generate(&app.engine, &prompter, &pm, id, &req, &tokens, files, |t| {
            if stopped {
                return;
            }
            let pieces = if raw.is_some() { vec![(1, t.to_owned())] } else { split.push(t) };
            for (k, d) in pieces {
                if !pass(&tx, &mut stopper, k, d) {
                    stopped = true;
                    let app = app.clone();
                    let id = id.to_owned();
                    tokio::spawn(async move {
                        let _ = app.engine.cancel(&id).await;
                    });
                    break;
                }
            }
        })
        .await;
        let (finish, completion) = match g {
            Ok(g) => (if g.tokens >= req.max_tokens as usize { "length" } else { "stop" }, g.tokens),
            Err(_) if stopped => ("stop", 0),
            Err(e) => return Err(e),
        };
        let rest = stopper.rest();
        if !rest.is_empty() {
            let _ = tx.send(Piece::Content(rest));
        }
        let _ = tx.send(Piece::End { finish, stop: stopper.hit.clone(), prompt: tokens.len(), completion, cached: 0 });
        Ok(())
    }
    .await;
    let _ = std::fs::remove_dir_all(&scratch);
    if let Err(e) = r {
        fail(format!("{e:#}"));
    }
}

// ------------------------------------------------------------------ request bodies

fn f32_of(v: &Value, k: &str) -> Option<f32> {
    v.get(k).and_then(Value::as_f64).map(|x| x as f32)
}

/// The sampling fields of a chat / completion body (OpenAI's names, and vLLM's extra ones).
fn opts_of(b: &Value) -> ChatOpts {
    let kw = b.get("chat_template_kwargs").cloned().unwrap_or(Value::Null);
    let stop = match b.get("stop").or(b.get("stop_sequences")) {
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(a)) => a.iter().filter_map(|s| s.as_str().map(str::to_owned)).collect(),
        _ => Vec::new(),
    };
    ChatOpts {
        thinking: kw.get("enable_thinking").and_then(Value::as_bool),
        effort: b.get("reasoning_effort").or(kw.get("reasoning_effort")).and_then(Value::as_str).map(str::to_owned),
        max_tokens: b.get("max_completion_tokens").or(b.get("max_tokens")).and_then(Value::as_u64).map(|x| x.min(u32::MAX as u64) as u32),
        temperature: f32_of(b, "temperature"),
        top_p: f32_of(b, "top_p"),
        top_k: b.get("top_k").and_then(Value::as_i64).map(|x| x as i32),
        min_p: f32_of(b, "min_p"),
        presence_penalty: f32_of(b, "presence_penalty"),
        repetition_penalty: f32_of(b, "repetition_penalty"),
        seed: b.get("seed").and_then(Value::as_u64),
        stop,
        ignore_eos: b.get("ignore_eos").and_then(Value::as_bool).unwrap_or(false),
    }
}

/// A picture of a message: a data URL or base64 (pictures by http URL are not fetched).
fn picture(url: &str) -> ApiResult<RgbaImage> {
    if url.starts_with("http://") || url.starts_with("https://") {
        return Err(err(StatusCode::BAD_REQUEST, "pictures by URL are not fetched: send them as data URLs (data:image/png;base64,...)"));
    }
    crate::jobs::decode_image(url).map_err(|e| err(StatusCode::BAD_REQUEST, format!("picture: {e:#}")))
}

/// An OpenAI message's content: its text and pictures (text parts joined, image_url parts decoded).
fn openai_content(c: &Value) -> ApiResult<(String, Vec<RgbaImage>)> {
    match c {
        Value::String(s) => Ok((s.clone(), Vec::new())),
        Value::Array(parts) => {
            let (mut text, mut pics) = (String::new(), Vec::new());
            for p in parts {
                match p["type"].as_str() {
                    Some("text") | Some("input_text") => text.push_str(p["text"].as_str().unwrap_or("")),
                    Some("image_url") => {
                        let u = p["image_url"].get("url").or(p.get("image_url")).and_then(Value::as_str).unwrap_or("");
                        pics.push(picture(u)?);
                    }
                    Some(t) => return Err(err(StatusCode::BAD_REQUEST, format!("content parts of type {t} are not supported"))),
                    None => {}
                }
            }
            Ok((text, pics))
        }
        Value::Null => Ok((String::new(), Vec::new())),
        o => Ok((o.to_string(), Vec::new())),
    }
}

fn openai_messages(b: &Value) -> ApiResult<Vec<ChatMsg>> {
    let Some(a) = b["messages"].as_array() else { return Err(err(StatusCode::BAD_REQUEST, "messages: a list is required")) };
    let mut out = Vec::new();
    for m in a {
        let role = m["role"].as_str().unwrap_or("user").to_owned();
        if role == "tool" || m.get("tool_calls").is_some_and(|t| !t.is_null()) {
            return Err(err(StatusCode::BAD_REQUEST, "tool calls are not supported yet"));
        }
        let (text, images) = openai_content(&m["content"])?;
        let reasoning = m.get("reasoning_content").or(m.get("reasoning")).and_then(Value::as_str).map(str::to_owned);
        out.push(ChatMsg { role, text, reasoning, images });
    }
    if out.is_empty() {
        return Err(err(StatusCode::BAD_REQUEST, "messages is empty"));
    }
    Ok(out)
}

fn no_tools(b: &Value) -> ApiResult<()> {
    if b.get("tools").and_then(Value::as_array).is_some_and(|t| !t.is_empty()) {
        return Err(err(StatusCode::BAD_REQUEST, "tools are not supported yet"));
    }
    if b.get("n").and_then(Value::as_u64).is_some_and(|n| n > 1) {
        return Err(err(StatusCode::BAD_REQUEST, "n > 1 is not supported"));
    }
    Ok(())
}

/// Server-sent events that proxies pass on as they come.
fn sse_response<S>(s: S) -> Response
where
    S: futures_util::Stream<Item = Result<Event, Infallible>> + Send + 'static,
{
    let mut r = Sse::new(s).keep_alive(KeepAlive::default()).into_response();
    r.headers_mut().insert("x-accel-buffering", header::HeaderValue::from_static("no"));
    r.headers_mut().insert(header::CACHE_CONTROL, header::HeaderValue::from_static("no-cache"));
    r
}

/// The events of a stream as they are made (the generation cancelled when the client goes away).
fn event_stream(mut make: impl FnMut(Piece) -> Vec<Event> + Send + 'static, first: Vec<Event>, mut g: Gen) -> Response {
    let (otx, orx) = mpsc::unbounded_channel::<Result<Event, Infallible>>();
    tokio::spawn(async move {
        for e in first {
            if otx.send(Ok(e)).is_err() {
                return;
            }
        }
        while let Some(p) = g.rx.recv().await {
            let end = matches!(p, Piece::End { .. } | Piece::Fail(_));
            for e in make(p) {
                if otx.send(Ok(e)).is_err() {
                    return; // (dropping g cancels the generation)
                }
            }
            if end {
                g.cancel.done();
                return;
            }
        }
    });
    sse_response(tokio_stream::wrappers::UnboundedReceiverStream::new(orx))
}

/// Everything a generation gives, at its end.
struct Whole {
    reasoning: String,
    content: String,
    finish: &'static str,
    stop: Option<String>,
    prompt: usize,
    completion: usize,
    cached: u64,
}

async fn collect(mut g: Gen) -> ApiResult<Whole> {
    let (mut reasoning, mut content) = (String::new(), String::new());
    while let Some(p) = g.rx.recv().await {
        match p {
            Piece::Reasoning(t) => reasoning.push_str(&t),
            Piece::Content(t) => content.push_str(&t),
            Piece::End { finish, stop, prompt, completion, cached } => {
                g.cancel.done();
                return Ok(Whole { reasoning: reasoning.trim().to_owned(), content: content.trim_start().to_owned(), finish, stop, prompt, completion, cached });
            }
            Piece::Fail(m) => {
                g.cancel.done();
                return Err(err(StatusCode::INTERNAL_SERVER_ERROR, m));
            }
        }
    }
    Err(err(StatusCode::INTERNAL_SERVER_ERROR, "the generation ended without an answer"))
}

fn usage(prompt: usize, completion: usize, cached: u64) -> Value {
    json!({"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion, "prompt_tokens_details": {"cached_tokens": cached}})
}

// ------------------------------------------------------------------ OpenAI chat and completions

async fn chat_completions(State(app): St, Json(b): Json<Value>) -> ApiResult<Response> {
    no_tools(&b)?;
    let msgs = openai_messages(&b)?;
    let o = opts_of(&b);
    let g = start(&app, b["model"].as_str(), msgs, None, o).await?;
    let id = format!("chatcmpl-{}", short_id());
    let created = now();
    let model = g.model.clone();
    if b["stream"].as_bool() != Some(true) {
        let w = collect(g).await?;
        let mut msg = json!({"role": "assistant", "content": w.content});
        if !w.reasoning.is_empty() {
            msg["reasoning_content"] = json!(w.reasoning);
        }
        return Ok(Json(json!({"id": id, "object": "chat.completion", "created": created, "model": model,
            "choices": [{"index": 0, "message": msg, "logprobs": null, "finish_reason": w.finish, "stop_reason": w.stop}],
            "usage": usage(w.prompt, w.completion, w.cached)}))
        .into_response());
    }
    let include_usage = b["stream_options"]["include_usage"].as_bool() == Some(true);
    let chunk = {
        let (id, model) = (id.clone(), model.clone());
        move |delta: Value, finish: Value| -> Value {
            json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model, "choices": [{"index": 0, "delta": delta, "logprobs": null, "finish_reason": finish}]})
        }
    };
    let first = vec![Event::default().data(chunk(json!({"role": "assistant", "content": ""}), Value::Null).to_string())];
    let (id2, model2) = (id.clone(), model.clone());
    Ok(event_stream(
        move |p| match p {
            Piece::Reasoning(t) => vec![Event::default().data(chunk(json!({"reasoning_content": t}), Value::Null).to_string())],
            Piece::Content(t) => vec![Event::default().data(chunk(json!({"content": t}), Value::Null).to_string())],
            Piece::End { finish, prompt, completion, cached, .. } => {
                let mut out = vec![Event::default().data(chunk(json!({}), json!(finish)).to_string())];
                if include_usage {
                    out.push(Event::default().data(json!({"id": id2, "object": "chat.completion.chunk", "created": created, "model": model2, "choices": [], "usage": usage(prompt, completion, cached)}).to_string()));
                }
                out.push(Event::default().data("[DONE]"));
                out
            }
            Piece::Fail(m) => vec![Event::default().data(json!({"error": {"message": m, "type": "InternalServerError", "code": 500}}).to_string()), Event::default().data("[DONE]")],
        },
        first,
        g,
    ))
}

async fn completions(State(app): St, Json(b): Json<Value>) -> ApiResult<Response> {
    no_tools(&b)?;
    let prompt = match &b["prompt"] {
        Value::String(s) => s.clone(),
        Value::Array(a) if a.len() == 1 && a[0].is_string() => a[0].as_str().unwrap_or("").to_owned(),
        Value::Array(_) => return Err(err(StatusCode::BAD_REQUEST, "one prompt per request")),
        _ => return Err(err(StatusCode::BAD_REQUEST, "prompt: a string is required")),
    };
    let o = opts_of(&b);
    let g = start(&app, b["model"].as_str(), Vec::new(), Some(prompt), o).await?;
    let id = format!("cmpl-{}", short_id());
    let created = now();
    let model = g.model.clone();
    if b["stream"].as_bool() != Some(true) {
        let w = collect(g).await?;
        return Ok(Json(json!({"id": id, "object": "text_completion", "created": created, "model": model,
            "choices": [{"index": 0, "text": w.content, "logprobs": null, "finish_reason": w.finish, "stop_reason": w.stop}],
            "usage": usage(w.prompt, w.completion, w.cached)}))
        .into_response());
    }
    let chunk = move |text: String, finish: Value| -> Event {
        Event::default().data(json!({"id": id, "object": "text_completion", "created": created, "model": model, "choices": [{"index": 0, "text": text, "logprobs": null, "finish_reason": finish}]}).to_string())
    };
    Ok(event_stream(
        move |p| match p {
            Piece::Reasoning(_) => vec![],
            Piece::Content(t) => vec![chunk(t, Value::Null)],
            Piece::End { finish, .. } => vec![chunk(String::new(), json!(finish)), Event::default().data("[DONE]")],
            Piece::Fail(m) => vec![Event::default().data(json!({"error": {"message": m, "code": 500}}).to_string()), Event::default().data("[DONE]")],
        },
        Vec::new(),
        g,
    ))
}

// ------------------------------------------------------------------ Anthropic Messages

fn ev(name: &str, v: Value) -> Event {
    Event::default().event(name).data(v.to_string())
}

fn anthropic_content(c: &Value) -> ApiResult<(String, Vec<RgbaImage>, Option<String>)> {
    match c {
        Value::String(s) => Ok((s.clone(), Vec::new(), None)),
        Value::Array(blocks) => {
            let (mut text, mut pics, mut thinking) = (String::new(), Vec::new(), None::<String>);
            for b in blocks {
                match b["type"].as_str() {
                    Some("text") => text.push_str(b["text"].as_str().unwrap_or("")),
                    Some("image") => {
                        let src = &b["source"];
                        let url = match src["type"].as_str() {
                            Some("base64") => format!("data:{};base64,{}", src["media_type"].as_str().unwrap_or("image/png"), src["data"].as_str().unwrap_or("")),
                            Some("url") => src["url"].as_str().unwrap_or("").to_owned(),
                            _ => return Err(err(StatusCode::BAD_REQUEST, "image source: base64 or url")),
                        };
                        pics.push(picture(&url)?);
                    }
                    Some("thinking") => thinking = Some(b["thinking"].as_str().unwrap_or("").to_owned()),
                    Some("redacted_thinking") => {}
                    Some(t @ ("tool_use" | "tool_result")) => return Err(err(StatusCode::BAD_REQUEST, format!("{t} blocks: tools are not supported yet"))),
                    Some(t) => return Err(err(StatusCode::BAD_REQUEST, format!("content blocks of type {t} are not supported"))),
                    None => {}
                }
            }
            Ok((text, pics, thinking))
        }
        _ => Ok((String::new(), Vec::new(), None)),
    }
}

async fn messages(State(app): St, Json(b): Json<Value>) -> ApiResult<Response> {
    if b.get("tools").and_then(Value::as_array).is_some_and(|t| !t.is_empty()) {
        return Err(err(StatusCode::BAD_REQUEST, "tools are not supported yet"));
    }
    let mut msgs = Vec::new();
    let system = match &b["system"] {
        Value::String(s) => s.clone(),
        Value::Array(a) => a.iter().filter_map(|x| x["text"].as_str()).collect::<Vec<_>>().join("\n"),
        _ => String::new(),
    };
    if !system.is_empty() {
        msgs.push(ChatMsg { role: "system".into(), text: system, reasoning: None, images: Vec::new() });
    }
    for m in b["messages"].as_array().ok_or_else(|| err(StatusCode::BAD_REQUEST, "messages: a list is required"))? {
        let (text, images, reasoning) = anthropic_content(&m["content"])?;
        msgs.push(ChatMsg { role: m["role"].as_str().unwrap_or("user").to_owned(), text, reasoning, images });
    }
    let mut o = opts_of(&b);
    // (Anthropic: no thinking unless asked for)
    o.thinking = Some(b["thinking"]["type"].as_str() == Some("enabled"));
    if o.max_tokens.is_none() {
        return Err(err(StatusCode::BAD_REQUEST, "max_tokens: required"));
    }
    let g = start(&app, b["model"].as_str(), msgs, None, o).await?;
    let id = format!("msg_{}", short_id());
    let model = g.model.clone();
    let stop_reason = |finish: &str, stop: &Option<String>| if stop.is_some() { "stop_sequence" } else if finish == "length" { "max_tokens" } else { "end_turn" };
    if b["stream"].as_bool() != Some(true) {
        let w = collect(g).await?;
        let mut content = Vec::new();
        if !w.reasoning.is_empty() {
            content.push(json!({"type": "thinking", "thinking": w.reasoning, "signature": ""}));
        }
        content.push(json!({"type": "text", "text": w.content}));
        return Ok(Json(json!({"id": id, "type": "message", "role": "assistant", "model": model, "content": content,
            "stop_reason": stop_reason(w.finish, &w.stop), "stop_sequence": w.stop,
            "usage": {"input_tokens": w.prompt, "output_tokens": w.completion, "cache_read_input_tokens": w.cached}}))
        .into_response());
    }
    let first = vec![
        ev("message_start", json!({"type": "message_start", "message": {"id": id, "type": "message", "role": "assistant", "model": model, "content": [],
            "stop_reason": null, "stop_sequence": null, "usage": {"input_tokens": 0, "output_tokens": 0}}})),
        ev("ping", json!({"type": "ping"})),
    ];
    // (the block open: 0 thinking, 1 text; its index)
    let mut open: Option<(usize, usize)> = None;
    let mut next = 0usize;
    Ok(event_stream(
        move |p| {
            let mut out = Vec::new();
            // (the block of `kind` open: its index, opened after closing another one)
            fn to(kind: usize, open: &mut Option<(usize, usize)>, next: &mut usize, out: &mut Vec<Event>) -> usize {
                match *open {
                    Some((k, i)) if k == kind => i,
                    _ => {
                        if let Some((_, i)) = open.take() {
                            out.push(ev("content_block_stop", json!({"type": "content_block_stop", "index": i})));
                        }
                        let i = *next;
                        *next += 1;
                        let block = if kind == 0 { json!({"type": "thinking", "thinking": "", "signature": ""}) } else { json!({"type": "text", "text": ""}) };
                        out.push(ev("content_block_start", json!({"type": "content_block_start", "index": i, "content_block": block})));
                        *open = Some((kind, i));
                        i
                    }
                }
            }
            match p {
                Piece::Reasoning(t) => {
                    let i = to(0, &mut open, &mut next, &mut out);
                    out.push(ev("content_block_delta", json!({"type": "content_block_delta", "index": i, "delta": {"type": "thinking_delta", "thinking": t}})));
                }
                Piece::Content(t) => {
                    let i = to(1, &mut open, &mut next, &mut out);
                    out.push(ev("content_block_delta", json!({"type": "content_block_delta", "index": i, "delta": {"type": "text_delta", "text": t}})));
                }
                Piece::End { finish, stop, prompt, completion, cached } => {
                    if open.is_none() {
                        to(1, &mut open, &mut next, &mut out);
                    }
                    if let Some((_, i)) = open.take() {
                        out.push(ev("content_block_stop", json!({"type": "content_block_stop", "index": i})));
                    }
                    out.push(ev("message_delta", json!({"type": "message_delta", "delta": {"stop_reason": stop_reason(finish, &stop), "stop_sequence": stop},
                        "usage": {"input_tokens": prompt, "output_tokens": completion, "cache_read_input_tokens": cached}})));
                    out.push(ev("message_stop", json!({"type": "message_stop"})));
                }
                Piece::Fail(m) => out.push(ev("error", json!({"type": "error", "error": {"type": "api_error", "message": m}}))),
            }
            out
        },
        first,
        g,
    ))
}

// ------------------------------------------------------------------ pictures and videos

/// A request body as JSON fields, from JSON or from a multipart form (files as data URLs; a field named `x[]` or
/// given more than once becomes a list).
async fn body_fields(req: Request) -> ApiResult<Map<String, Value>> {
    let multipart = req.headers().get(header::CONTENT_TYPE).and_then(|v| v.to_str().ok()).is_some_and(|c| c.starts_with("multipart/form-data"));
    if !multipart {
        let Json(v): Json<Value> = Json::from_request(req, &()).await.map_err(|e| err(StatusCode::BAD_REQUEST, e.body_text()))?;
        return v.as_object().cloned().ok_or_else(|| err(StatusCode::BAD_REQUEST, "a JSON object is required"));
    }
    let mut mp = Multipart::from_request(req, &()).await.map_err(|e| err(StatusCode::BAD_REQUEST, e.body_text()))?;
    let mut out = Map::new();
    while let Some(f) = mp.next_field().await.map_err(|e| err(StatusCode::BAD_REQUEST, e.body_text()))? {
        let name = f.name().unwrap_or("").trim_end_matches("[]").to_owned();
        let is_file = f.file_name().is_some();
        let mime = f.content_type().unwrap_or("application/octet-stream").to_owned();
        let data: Bytes = f.bytes().await.map_err(|e| err(StatusCode::BAD_REQUEST, e.body_text()))?;
        let v = if is_file {
            json!(format!("data:{mime};base64,{}", base64::engine::general_purpose::STANDARD.encode(&data)))
        } else {
            let s = String::from_utf8_lossy(&data).into_owned();
            // (numbers and JSON objects in form fields: as JSON)
            serde_json::from_str::<Value>(&s).ok().filter(|v| v.is_number() || v.is_object() || v.is_boolean()).unwrap_or(Value::String(s))
        };
        match out.get_mut(&name) {
            Some(Value::Array(a)) => a.push(v),
            Some(old) => *old = json!([old.clone(), v]),
            None => {
                out.insert(name, v);
            }
        }
    }
    Ok(out)
}

/// A picture field: a data URL / base64 string, or OpenAI's {"image_url": ...} / {"b64_json": ...}.
fn pic_str(v: &Value) -> Option<String> {
    match v {
        Value::String(s) => Some(s.clone()),
        Value::Object(o) => o.get("image_url").or(o.get("url")).or(o.get("b64_json")).and_then(|x| x.get("url").or(Some(x))).and_then(Value::as_str).map(str::to_owned),
        _ => None,
    }
}

fn pics_of(v: Option<&Value>) -> Vec<String> {
    match v {
        Some(Value::Array(a)) => a.iter().filter_map(pic_str).collect(),
        Some(v) => pic_str(v).into_iter().collect(),
        None => Vec::new(),
    }
}

/// A picture's width and height, from its header.
fn pic_size(s: &str) -> Option<(u32, u32)> {
    let bytes = crate::jobs::decode_b64(s).ok()?;
    image::ImageReader::new(std::io::Cursor::new(bytes)).with_guessed_format().ok()?.into_dimensions().ok()
}

/// "1024x1536" → (1024, 1536); "auto" / missing → None.
fn size_of(v: Option<&Value>) -> ApiResult<Option<(u32, u32)>> {
    let Some(s) = v.and_then(Value::as_str).filter(|s| !s.is_empty() && *s != "auto") else { return Ok(None) };
    let (w, h) = s.split_once(['x', 'X', '*']).ok_or_else(|| err(StatusCode::BAD_REQUEST, format!("size {s}: WIDTHxHEIGHT or auto")))?;
    let p = |x: &str| x.trim().parse::<u32>().map_err(|_| err(StatusCode::BAD_REQUEST, format!("size {s}: WIDTHxHEIGHT or auto")));
    Ok(Some((p(w)?, p(h)?)))
}

/// The native generation request of a body: OpenAI's fields mapped, the native ones taken as they are.
fn generate_request(b: &Map<String, Value>) -> ApiResult<crate::jobs::GenerateRequest> {
    let mut g = Map::new();
    for k in ["seed", "steps", "cfg", "eta", "denoise", "sampler", "scheduler", "sigmas", "params", "precision", "accel", "loras", "resolution", "aspect_ratio"] {
        if let Some(v) = b.get(k) {
            g.insert(k.into(), v.clone());
        }
    }
    if let Some(v) = b.get("guidance_scale") {
        g.entry("cfg").or_insert(v.clone());
    }
    if let Some(v) = b.get("num_inference_steps") {
        g.entry("steps").or_insert(v.clone());
    }
    if let Some((w, h)) = size_of(b.get("size"))? {
        g.insert("width".into(), json!(w));
        g.insert("height".into(), json!(h));
    }
    let mut inputs = Map::new();
    inputs.insert("prompt".into(), b.get("prompt").cloned().unwrap_or(json!("")));
    if let Some(v) = b.get("negative_prompt") {
        inputs.insert("negative_prompt".into(), v.clone());
    }
    g.insert("inputs".into(), Value::Object(inputs));
    serde_json::from_value(Value::Object(g)).map_err(|e| err(StatusCode::BAD_REQUEST, format!("{e}")))
}

/// Queues `n` generations (on the served model's setup for `task`; an instance: on its queue's current setup) and
/// waits for them: their outputs, in order.
async fn run_jobs(app: &Arc<App>, task: Option<&str>, reqs: Vec<crate::jobs::GenerateRequest>, kind: &str) -> ApiResult<Vec<Arc<crate::jobs::Output>>> {
    crate::api::room_for(app, reqs.len())?;
    let mut items = Vec::new();
    let mut waits = Vec::new();
    for r in reqs {
        let (id, rx) = app.new_job(kind);
        items.push((id.clone(), Work::Generate(r)));
        waits.push((id, rx));
    }
    push_jobs(app, task, items);
    let mut out = Vec::new();
    for (id, rx) in waits {
        match wait_job(app, &id, rx).await {
            Ok(o) => out.push(o),
            Err(e) => {
                forget_switch(app);
                return Err(e);
            }
        }
    }
    Ok(out)
}

async fn wait_job(app: &Arc<App>, id: &str, mut rx: broadcast::Receiver<Value>) -> ApiResult<Arc<crate::jobs::Output>> {
    loop {
        match rx.recv().await {
            Ok(ev) => match ev["event"].as_str() {
                Some("done") => break,
                Some("error") => return Err(err(StatusCode::INTERNAL_SERVER_ERROR, ev["message"].as_str().unwrap_or("error"))),
                Some("cancelled") => return Err(err(StatusCode::CONFLICT, "cancelled")),
                _ => {}
            },
            Err(broadcast::error::RecvError::Lagged(_)) => continue,
            Err(_) => return Err(err(StatusCode::INTERNAL_SERVER_ERROR, "job vanished")),
        }
    }
    app.jobs.lock().unwrap().get(id).and_then(|j| j.output.clone()).ok_or_else(|| err(StatusCode::INTERNAL_SERVER_ERROR, "no output"))
}

/// The address clients reached this server at (behind a proxy: X-Forwarded-Proto / -Host).
fn base_url(h: &HeaderMap, root: &str) -> String {
    let get = |k: &str| h.get(k).and_then(|v| v.to_str().ok()).map(|s| s.split(',').next().unwrap_or("").trim().to_owned());
    let proto = get("x-forwarded-proto").unwrap_or_else(|| "http".into());
    let host = get("x-forwarded-host").or_else(|| get("host")).unwrap_or_else(|| "localhost".into());
    format!("{proto}://{host}{root}")
}

/// OpenAI's image answer: each picture as base64 (in the format asked for) or a URL of it (kept 10 minutes).
async fn image_answer(app: &Arc<App>, h: &HeaderMap, b: &Map<String, Value>, ids_outs: Vec<(String, Arc<crate::jobs::Output>)>) -> ApiResult<Response> {
    let url = b.get("response_format").and_then(Value::as_str) == Some("url");
    let fmt = b.get("output_format").and_then(Value::as_str).unwrap_or("png").to_owned();
    let quality = b.get("output_compression").and_then(Value::as_u64).unwrap_or(90).clamp(1, 100) as u8;
    let root = app.root_path.clone();
    let mut data = Vec::new();
    let mut size = String::new();
    for (id, o) in ids_outs {
        size = format!("{}x{}", o.width, o.height);
        let bytes = match fmt.as_str() {
            "png" => o.bytes.clone(),
            "jpeg" | "jpg" | "webp" => {
                let png = o.bytes.clone();
                let fmt = fmt.clone();
                tokio::task::spawn_blocking(move || -> Result<Vec<u8>> {
                    let img = image::load_from_memory(&png)?;
                    let mut out = std::io::Cursor::new(Vec::new());
                    if fmt == "webp" {
                        img.to_rgba8().write_to(&mut out, image::ImageFormat::WebP)?;
                    } else {
                        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, quality).encode_image(&img.to_rgb8())?;
                    }
                    Ok(out.into_inner())
                })
                .await
                .map_err(|e| anyhow!("{e}"))??
            }
            f => return Err(err(StatusCode::BAD_REQUEST, format!("output_format {f}: png, jpeg or webp"))),
        };
        if url {
            // (the URL serves the job's output: in the format asked for)
            if fmt != "png" {
                let mime = if fmt == "webp" { "image/webp" } else { "image/jpeg" };
                let out = crate::jobs::Output { bytes, mime, width: o.width, height: o.height, seed: o.seed, params: o.params.clone(), timings: o.timings.clone() };
                if let Some(j) = app.jobs.lock().unwrap().get_mut(&id) {
                    j.output = Some(Arc::new(out));
                }
            }
            data.push(json!({"url": format!("{}/v1/generations/{id}/content", base_url(h, &root))}));
            continue;
        }
        data.push(json!({"b64_json": base64::engine::general_purpose::STANDARD.encode(&bytes)}));
    }
    Ok(Json(json!({"created": now(), "data": data, "output_format": fmt, "size": size})).into_response())
}

fn media_family(app: &App) -> Option<&'static str> {
    match app.serving.as_deref() {
        Some(Serving { what: Served::Media(_, f), .. }) => Some(f),
        _ => None,
    }
}

fn check_media(app: &App, b: &Map<String, Value>) -> ApiResult<()> {
    if let Some(s) = app.serving.as_deref() {
        check_model(s, b.get("model").and_then(Value::as_str))?;
        if !matches!(s.what, Served::Media(..)) {
            return Err(err(StatusCode::BAD_REQUEST, format!("`{}` is a language model: use /v1/chat/completions", s.name)));
        }
    }
    Ok(())
}

fn count(b: &Map<String, Value>) -> ApiResult<usize> {
    let n = b.get("n").and_then(Value::as_u64).unwrap_or(1);
    if !(1..=16).contains(&n) {
        return Err(err(StatusCode::BAD_REQUEST, "n: 1 to 16"));
    }
    Ok(n as usize)
}

/// `n` requests: the seeds count up from the one given.
fn repeat(r: crate::jobs::GenerateRequest, n: usize) -> Vec<crate::jobs::GenerateRequest> {
    (0..n)
        .map(|i| {
            let mut r = r.clone();
            r.seed = r.seed.map(|s| s.wrapping_add(i as u64));
            r
        })
        .collect()
}

async fn images_generations(State(app): St, h: HeaderMap, req: Request) -> ApiResult<Response> {
    let b = body_fields(req).await?;
    check_media(&app, &b)?;
    if let Some(f) = media_family(&app) {
        if !crate::instance::family_tasks(f).contains(&"text-to-image") {
            return Err(err(StatusCode::BAD_REQUEST, format!("{} does not make pictures from text", crate::instance::family_name(f))));
        }
    }
    let n = count(&b)?;
    let r = generate_request(&b)?;
    let outs = run_jobs(&app, Some("text-to-image"), repeat(r, n), "img").await?;
    let ids = recent_ids(&app, &outs);
    image_answer(&app, &h, &b, ids).await
}

/// The job ids of outputs (for URLs to them).
fn recent_ids(app: &App, outs: &[Arc<crate::jobs::Output>]) -> Vec<(String, Arc<crate::jobs::Output>)> {
    let g = app.jobs.lock().unwrap();
    outs.iter()
        .map(|o| (g.iter().find(|(_, j)| j.output.as_ref().is_some_and(|x| Arc::ptr_eq(x, o))).map(|(k, _)| k.clone()).unwrap_or_default(), o.clone()))
        .collect()
}

async fn images_edits(State(app): St, h: HeaderMap, req: Request) -> ApiResult<Response> {
    let b = body_fields(req).await?;
    check_media(&app, &b)?;
    let images = pics_of(b.get("image").or(b.get("images")));
    if images.is_empty() {
        return Err(err(StatusCode::BAD_REQUEST, "image: at least one picture is required"));
    }
    let mask = pics_of(b.get("mask")).into_iter().next();
    let n = count(&b)?;
    let mut r = generate_request(&b)?;
    // (inpainting and image to image keep the picture's size unless a size is asked for, as OpenAI's edits do)
    let keep_size = |r: &mut crate::jobs::GenerateRequest| {
        if r.width.is_none() && r.height.is_none() && r.aspect_ratio.is_none() && r.resolution.is_none() {
            if let Some((w, h)) = pic_size(&images[0]) {
                (r.width, r.height) = (Some(w), Some(h));
            }
        }
    };
    let fam = media_family(&app);
    let task = match (fam, &mask) {
        // (Kandinsky ImageSR: an upscale of the first picture)
        (Some("ksr"), _) => {
            r.inputs.image = Some(images[0].clone());
            if let Some(s) = b.get("scale") {
                r.params.insert("scale".into(), s.clone());
            }
            if let Some(c) = b.get("creativity") {
                r.params.insert("creativity".into(), c.clone());
            }
            "upscale"
        }
        (_, Some(m)) => {
            keep_size(&mut r);
            r.inputs.init_image = Some(images[0].clone());
            r.inputs.mask = Some(m.clone());
            "text-to-image"
        }
        (Some(f), None) if !crate::instance::family_tasks(f).contains(&"image-edit") => {
            // (a model that does not edit: image to image)
            keep_size(&mut r);
            r.inputs.init_image = Some(images[0].clone());
            r.denoise = r.denoise.or(Some(0.75));
            "text-to-image"
        }
        _ => {
            r.inputs.images = images;
            "image-edit"
        }
    };
    let outs = run_jobs(&app, Some(task), repeat(r, n), "img").await?;
    let ids = recent_ids(&app, &outs);
    image_answer(&app, &h, &b, ids).await
}

/// OpenAI's video object of a job.
fn video_object(app: &App, id: &str) -> Option<Value> {
    let g = app.jobs.lock().unwrap();
    let j = g.get(id)?;
    let status = match j.status.as_str() {
        "queued" => "queued",
        "running" => "in_progress",
        "done" => "completed",
        _ => "failed",
    };
    let step = j.events.iter().rev().find(|e| e["event"] == "step");
    let progress = match (status, step) {
        ("completed", _) => 100,
        (_, Some(s)) => (s["step"].as_f64().unwrap_or(0.0) / s["total"].as_f64().unwrap_or(1.0).max(1.0) * 100.0).min(99.0) as u64,
        _ => 0,
    };
    let meta = j.events.first().cloned().unwrap_or(Value::Null);
    let mut v = json!({"id": id, "object": "video", "created_at": j.created, "status": status, "progress": progress,
        "model": meta["model"], "seconds": meta["seconds"], "size": meta["size"], "prompt": meta["prompt"]});
    if status == "completed" {
        v["completed_at"] = json!(now());
        v["expires_at"] = json!(now() + 600);
    }
    if let Some(e) = &j.error {
        v["error"] = json!({"code": if j.status == "cancelled" { "cancelled" } else { "generation_failed" }, "message": e});
    }
    Some(v)
}

async fn videos_create(State(app): St, req: Request) -> ApiResult<Response> {
    let b = body_fields(req).await?;
    check_media(&app, &b)?;
    let mut r = generate_request(&b)?;
    let seconds = b.get("seconds").and_then(|v| v.as_f64().or_else(|| v.as_str().and_then(|s| s.parse().ok())));
    r.inputs.seconds = seconds.map(|s| s as f32);
    let reference = pics_of(b.get("input_reference")).into_iter().next();
    let video = b.get("video").and_then(Value::as_str).map(str::to_owned);
    let audio = b.get("audio").and_then(Value::as_str).map(str::to_owned);
    let task = match media_family(&app) {
        Some("vidu") => {
            // (Vidu S3: a talking video from speech and a portrait, or an edit of a video)
            r.inputs.video = video;
            r.inputs.audio = audio;
            r.inputs.image = reference;
            None
        }
        Some("h3v") | None => {
            if reference.is_some() {
                return Err(err(StatusCode::BAD_REQUEST, "this model makes videos from text only: no input_reference"));
            }
            Some("text-to-video")
        }
        Some(f) => return Err(err(StatusCode::BAD_REQUEST, format!("{} does not make videos", crate::instance::family_name(f)))),
    };
    crate::api::room_for(&app, 1)?;
    let (id, _rx) = app.new_job("video");
    // (what the video object reports, kept with the job)
    if let Some(j) = app.jobs.lock().unwrap().get_mut(&id) {
        if let Some(e) = j.events.first_mut() {
            e["model"] = json!(app.serving.as_ref().map(|s| s.name.clone()).or_else(|| b.get("model").and_then(Value::as_str).map(str::to_owned)));
            e["seconds"] = json!(seconds.map(|s| s.to_string()));
            e["size"] = b.get("size").cloned().unwrap_or(Value::Null);
            e["prompt"] = b.get("prompt").cloned().unwrap_or(Value::Null);
        }
    }
    push_jobs(&app, task, vec![(id.clone(), Work::Generate(r))]);
    Ok(Json(video_object(&app, &id).unwrap_or(Value::Null)).into_response())
}

async fn videos_list(State(app): St) -> Json<Value> {
    let ids: Vec<String> = app.jobs.lock().unwrap().keys().filter(|k| k.starts_with("video-")).cloned().collect();
    let mut data: Vec<Value> = ids.iter().filter_map(|id| video_object(&app, id)).collect();
    data.sort_by_key(|v| std::cmp::Reverse(v["created_at"].as_u64().unwrap_or(0)));
    Json(json!({"object": "list", "data": data}))
}

async fn video_get(State(app): St, AxPath(id): AxPath<String>) -> ApiResult<Json<Value>> {
    video_object(&app, &id).map(Json).ok_or_else(|| err(StatusCode::NOT_FOUND, "no such video (finished ones are kept 10 minutes)"))
}

async fn video_delete(State(app): St, AxPath(id): AxPath<String>) -> ApiResult<Json<Value>> {
    if video_object(&app, &id).is_none() {
        return Err(err(StatusCode::NOT_FOUND, "no such video"));
    }
    if !app.queue.cancel(&id) {
        let _ = app.engine.cancel(&id).await;
    }
    app.jobs.lock().unwrap().remove(&id);
    Ok(Json(json!({"id": id, "object": "video.deleted", "deleted": true})))
}

async fn video_content(State(app): St, AxPath(id): AxPath<String>, q: axum::extract::Query<std::collections::HashMap<String, String>>) -> ApiResult<Response> {
    if q.get("variant").is_some_and(|v| v != "video") {
        return Err(err(StatusCode::NOT_FOUND, "only variant=video"));
    }
    let o = app.jobs.lock().unwrap().get(&id).and_then(|j| j.output.clone());
    let o = o.ok_or_else(|| err(StatusCode::NOT_FOUND, "the video is not ready"))?;
    Ok(([(header::CONTENT_TYPE, o.mime)], Body::from(o.bytes.clone())).into_response())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stop_strings_hold_back_and_cut() {
        let mut s = Stopper::new(vec!["END".into()]);
        assert_eq!(s.push("Hello E"), "Hello ");
        assert_eq!(s.push("N"), "");
        assert_eq!(s.push("D more"), "");
        assert_eq!(s.hit.as_deref(), Some("END"));
        assert_eq!(s.rest(), "");
        let mut s = Stopper::new(vec!["END".into()]);
        assert_eq!(s.push("Hello E"), "Hello ");
        assert_eq!(s.push("x"), "Ex");
        assert_eq!(s.push(" E"), " ");
        assert_eq!(s.rest(), "E");
        let mut s = Stopper::new(vec![]);
        assert_eq!(s.push("abc"), "abc");
    }

    #[test]
    fn bodies() {
        let b = json!({"max_tokens": 64, "stop": "\n\n", "chat_template_kwargs": {"enable_thinking": false}, "top_k": 5});
        let o = opts_of(&b);
        assert_eq!((o.max_tokens, o.thinking, o.top_k, o.stop.as_slice()), (Some(64), Some(false), Some(5), ["\n\n".to_owned()].as_slice()));
        let m = json!({"messages": [{"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}]});
        let msgs = openai_messages(&m).unwrap();
        assert_eq!((msgs[0].role.as_str(), msgs[0].text.as_str()), ("user", "ab"));
        assert_eq!(size_of(Some(&json!("1024x768"))).unwrap(), Some((1024, 768)));
        assert_eq!(size_of(Some(&json!("auto"))).unwrap(), None);
        let g = generate_request(json!({"prompt": "cat", "size": "512x512", "guidance_scale": 4.0, "negative_prompt": "dog"}).as_object().unwrap()).unwrap();
        assert_eq!((g.width, g.height, g.cfg, g.inputs.prompt.as_str(), g.inputs.negative_prompt.as_str()), (Some(512), Some(512), Some(4.0), "cat", "dog"));
    }
}
