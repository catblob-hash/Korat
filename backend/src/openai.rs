//! The OpenAI- and Anthropic-compatible endpoints, as vLLM and SGLang serve them, on the inference API's address:
//!
//!   POST /v1/chat/completions   chat (stream or not; the thinking in `reasoning_content`; pictures, videos and
//!                               sounds for models that take them: sight.rs)
//!   POST /v1/completions        plain text completion (no chat template)
//!   POST /v1/messages           Anthropic Messages (thinking blocks, streaming events)
//!                               /count_tokens: how long such a request's prompt is
//!   POST /v1/responses          OpenAI's Responses (responses.rs)
//!   POST /tokenize, /detokenize, /infill   (texts.rs)
//!   POST /v1/images/generations text to image
//!   POST /v1/images/edits       edit / inpaint / image to image / upscale (multipart, as OpenAI's, or JSON)
//!   POST /v1/videos             a video (OpenAI's Videos API: asynchronous; GET /v1/videos/{id}, .../content)
//!
//! Who answers: under `korat-serve serve <model>` (serve.rs) the one model it serves: a language model folder on
//! korat-llm (continuous batching), a single-file Qwen3.5 / Qwen3-VL language model on the image engine (one
//! generation at a time, through the queue), or a diffusion model (pictures, videos). An instance (an instance file's
//! `listen`, and its loopback address) serves its queue's current models for pictures and videos; for chat, its front
//! end's services by their names (services.rs), and any language model of its model folders by its own.
//!
//! Functions (`tools`) work in all chat APIs, streamed or not (tools.rs). The model chooses, unless tool_choice says none, any or one by name: then the grammar of the answer is a call
//! (asked.rs, shape.rs), as it is what `response_format` and its like say.
//!
//! Fields these APIs do not have go in the body as they are (vLLM's extra_body): negative_prompt, seed, steps, cfg,
//! sampler, scheduler, params, precision, accel, loras (the native /v1/generations fields); top_k, min_p,
//! repetition_penalty, chat_template_kwargs (enable_thinking; a model's own chat template gets them all),
//! reasoning_effort for chat; asked.rs has the rarer ones.
//!
//! OpenAI's Responses, the counting of tokens and the filling of a gap in a text: responses.rs, texts.rs.

use crate::api::{err, ApiResult};
use crate::asked::Asked;
use crate::instance::PeModel;
use crate::llm::{Effort, LlmEngine, Sampling, Words};
use crate::pe::{self, PeRequest, ThinkSplit};
use crate::queue::Work;
use crate::services::{self, Held, Runs};
use crate::sight::{self, Bit, Film, Laid, Wish};
use crate::state::App;
use crate::studio::Setup;
use crate::replies::Calls;
use crate::tools::{self, Call, CallSplit, Json as Ordered, Part, Tool};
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
use std::path::PathBuf;
use std::sync::Arc;
use tokio::sync::{broadcast, mpsc, Notify};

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
        .route("/v1/messages/count_tokens", post(count_tokens))
        .merge(crate::responses::routes())
        .merge(crate::texts::routes())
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
    let mut m = json!({"id": s.name, "object": "model", "created": now(), "owned_by": "korat", "root": s.root, "parent": null, "type": s.kind()});
    if let Served::Llm(e) = &s.what {
        m["max_model_len"] = json!(e.ctx);
        crate::services::listed_modalities(&mut m, &e.words().sight.as_ref().map(|s| s.takes.names()).unwrap_or_default());
        // (its adapters, as vLLM lists them)
        let more = e.adapters.iter().map(|a| json!({"id": a, "object": "model", "created": now(), "owned_by": "korat", "parent": s.name, "type": "chat"}));
        return json!({"object": "list", "data": std::iter::once(m.clone()).chain(more).collect::<Vec<_>>()});
    }
    json!({"object": "list", "data": [m]})
}

pub(crate) fn now() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

pub(crate) fn short_id() -> String {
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
#[derive(Default, Clone)]
pub struct ChatMsg {
    /// system | developer | user | assistant | tool (a call's result)
    pub role: String,
    /// all its text
    pub text: String,
    /// its pieces in their order, where they are more than one text (empty: `text` is all there is)
    pub parts: Vec<Bit>,
    /// an earlier assistant turn's thinking
    pub reasoning: Option<String>,
    /// the calls an earlier assistant turn made
    pub calls: Vec<Call>,
    /// a result's: the call it answers
    pub call_id: Option<String>,
    /// a result's: the function, when it is said
    pub name: Option<String>,
}

impl ChatMsg {
    /// Its pictures.
    pub fn pictures(&self) -> impl Iterator<Item = &Arc<RgbaImage>> {
        self.parts.iter().filter_map(|b| if let Bit::Picture(p) = b { Some(p) } else { None })
    }

    /// There is more to it than text.
    pub fn seen(&self) -> bool {
        self.parts.iter().any(|b| b.what().is_some())
    }

    fn add(&mut self, b: Bit) {
        if let Bit::Text(t) = &b {
            self.text += t;
        }
        self.parts.push(b);
    }

    /// (one text alone is no list of pieces)
    fn whole(mut self) -> Self {
        if self.parts.len() < 2 && !self.seen() {
            self.parts.clear();
        }
        self
    }
}

#[derive(Default, Clone, Debug)]
pub struct ChatOpts {
    /// None: the model's default (Qwen3.5 / Qwen4: on; another: what its chat template does)
    pub thinking: Option<bool>,
    /// None: not said (Qwen4: `thinking`'s)
    pub effort: Option<Effort>,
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
    /// the functions the model may call
    pub tools: Arc<Vec<Tool>>,
    /// chat_template_kwargs as they came, for a model's own chat template
    pub kwargs: Vec<(String, Ordered)>,
    /// mm_processor_kwargs: how pictures and videos are cut
    pub wish: Wish,
    /// the rarer fields
    pub asked: Asked,
}

impl ChatOpts {
    /// Whether a model that only thinks or not (Qwen3.5) thinks.
    pub fn thinks(&self) -> bool {
        self.thinking.unwrap_or(true) && self.effort != Some(Effort::Off)
    }

    /// What it does not say as `d` has it. (A form it has, or a call it wants, leaves no room for another form.)
    pub fn or(&mut self, d: &ChatOpts) {
        let thinks = self.effort.is_some() || self.thinking.is_some();
        if !thinks {
            (self.effort, self.thinking) = (d.effort, d.thinking);
        }
        self.max_tokens = self.max_tokens.or(d.max_tokens);
        self.temperature = self.temperature.or(d.temperature);
        self.top_p = self.top_p.or(d.top_p);
        self.top_k = self.top_k.or(d.top_k);
        self.min_p = self.min_p.or(d.min_p);
        self.presence_penalty = self.presence_penalty.or(d.presence_penalty);
        self.repetition_penalty = self.repetition_penalty.or(d.repetition_penalty);
        self.seed = self.seed.or(d.seed);
        self.ignore_eos |= d.ignore_eos;
        if self.stop.is_empty() {
            self.stop = d.stop.clone();
        }
        let more: Vec<_> = d.kwargs.iter().filter(|(k, _)| !(thinks && matches!(k.as_str(), "enable_thinking" | "reasoning_effort")) && !self.kwargs.iter().any(|h| h.0 == *k)).cloned().collect();
        self.kwargs.extend(more);
        self.asked.or(&d.asked);
    }

    /// How the model samples for it: as it says, else the model's own way (`d`). `fields`: the rarer ones ([`Asked::fields`]); `plain`: a text that goes on, no chat.
    pub(crate) fn sampling(&self, d: &crate::language::Defaults, fields: Map<String, Value>, max_tokens: u32, plain: bool) -> Sampling {
        Sampling {
            max_tokens,
            temperature: self.temperature.unwrap_or(d.temperature),
            top_p: self.top_p.unwrap_or(d.top_p),
            top_k: self.top_k.unwrap_or(d.top_k),
            min_p: self.min_p.unwrap_or(d.min_p),
            // (an answer of a given shape says the same words over and over: what a card has against that is not for it)
            presence_penalty: self.presence_penalty.unwrap_or(if fields.contains_key("grammar") || plain { 0.0 } else { d.presence_penalty }),
            repetition_penalty: self.repetition_penalty.unwrap_or(d.repetition_penalty),
            seed: self.seed,
            ignore_eos: self.ignore_eos,
            stop_ids: self.asked.stop_ids.clone(),
            more: fields,
            n: 1,
        }
    }
}

/// A token with the logarithm of its probability (none: a prompt's first), and the likeliest at its place.
#[derive(Debug, Clone)]
pub struct Prob {
    pub token: u32,
    pub log: Option<f64>,
    pub top: Vec<(u32, f64)>,
}

/// What a generation gives, as it comes: in front of a text the probabilities of its tokens.
#[derive(Debug)]
pub enum Piece {
    Probs(Vec<Prob>),
    /// the prompt's tokens
    Prompt(Vec<Prob>),
    Reasoning(String),
    Content(String),
    /// a call begins: its number in the reply, its id, its function
    Call(usize, String, String),
    /// the next piece of a call's arguments
    Args(usize, String),
    /// finish: stop | length | tool_calls; thought: the tokens of its thinking
    End { finish: &'static str, stop: Option<String>, prompt: usize, completion: usize, thought: usize, cached: u64 },
    Fail(String),
}

/// A chat generation under way: its pieces, and what cancels it (when the client goes away).
pub(crate) struct Gen {
    /// each with the number of its answer
    pub rx: mpsc::UnboundedReceiver<(usize, Piece)>,
    pub cancel: Cancel,
    pub model: String,
    /// answers
    pub n: usize,
    /// the texts of tokens (None: a model in one file, which gives no probabilities)
    pub words: Option<Arc<Words>>,
}

/// Cancels a generation when dropped before `done` (the client went away).
pub(crate) struct Cancel(Option<Box<dyn FnOnce() + Send>>);

impl Cancel {
    pub fn done(&mut self) {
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
pub(crate) struct Stopper {
    stops: Vec<String>,
    /// what is hit stays in the text
    keep: bool,
    text: String,
    sent: usize,
    pub(crate) hit: Option<String>,
}

impl Stopper {
    pub(crate) fn new(stops: Vec<String>, keep: bool) -> Self {
        Self { keep, stops: stops.into_iter().filter(|s| !s.is_empty()).collect(), text: String::new(), sent: 0, hit: None }
    }

    pub(crate) fn push(&mut self, delta: &str) -> String {
        if self.hit.is_some() {
            return String::new();
        }
        self.text.push_str(delta);
        if let Some((at, s)) = self.stops.iter().filter_map(|s| self.text.find(s.as_str()).map(|i| (i, s.clone()))).min_by_key(|(i, _)| *i) {
            let at = if self.keep { at + s.len() } else { at };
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
    pub(crate) fn rest(&mut self) -> String {
        if self.hit.is_some() {
            return String::new();
        }
        let out = self.text.get(self.sent..).unwrap_or("").to_owned();
        self.sent = self.text.len();
        out
    }
}

/// Where a generation's text goes: through the stop strings, and through the reading of calls when functions are
/// offered.
struct Sink {
    tx: mpsc::UnboundedSender<(usize, Piece)>,
    /// the number of its answer
    k: usize,
    /// one call a turn: at the second one it is over
    one_call: bool,
    /// ... and it is
    over: bool,
    stopper: Stopper,
    calls: Option<Box<dyn Calls>>,
    /// makes the id of a call
    id: Box<dyn Fn() -> String + Send>,
}

impl Sink {
    fn new(tx: mpsc::UnboundedSender<(usize, Piece)>, k: usize, o: &ChatOpts) -> Self {
        Self { tx, k, one_call: o.asked.one_call, over: false, stopper: Stopper::new(o.stop.clone(), o.asked.keep_stop), calls: (!o.tools.is_empty()).then(|| Box::new(CallSplit::new(o.tools.clone())) as _), id: Box::new(|| format!("call_{}", short_id())) }
    }

    /// For a model on korat-llm: its calls read, and their ids made, as its chat format has them.
    fn of(tx: mpsc::UnboundedSender<(usize, Piece)>, k: usize, o: &ChatOpts, w: &Arc<Words>) -> Self {
        let words = w.clone();
        Self { calls: (!o.tools.is_empty()).then(|| w.reader(o.tools.clone())), id: Box::new(move || words.call_id()), ..Self::new(tx, k, o) }
    }

    fn say(&self, p: Piece) {
        let _ = self.tx.send((self.k, p));
    }

    /// Text of the thinking, of the reply, of a message to a function (pe.rs): false when a stop string ended it, or a second call where there may be one.
    fn pass(&mut self, k: usize, d: String) -> bool {
        if k == pe::THINKING {
            self.say(Piece::Reasoning(d));
            return true;
        }
        if k == pe::CALLED {
            // (stop strings are for what it says: what may have been the start of one is not)
            let rest = self.stopper.rest();
            self.reply(&rest);
            match &mut self.calls {
                Some(c) => {
                    let parts = c.called(&d);
                    self.parts(parts);
                }
                None if !d.is_empty() => self.say(Piece::Content(d)),
                None => {}
            }
            return !self.over;
        }
        let out = self.stopper.push(&d);
        self.reply(&out);
        self.stopper.hit.is_none() && !self.over
    }

    fn reply(&mut self, t: &str) {
        if t.is_empty() {
            return;
        }
        match &mut self.calls {
            None => self.say(Piece::Content(t.to_owned())),
            Some(c) => {
                let parts = c.push(t);
                self.parts(parts);
            }
        }
    }

    fn parts(&mut self, parts: Vec<Part>) {
        for p in parts {
            self.over |= self.one_call && matches!(p, Part::Call(i, _) if i > 0);
            if self.over {
                return;
            }
            self.say(match p {
                Part::Text(t) => Piece::Content(t),
                Part::Call(i, name) => Piece::Call(i, (self.id)(), name),
                Part::Args(i, a) => Piece::Args(i, a),
            });
        }
    }

    /// What was held back, then the end.
    fn end(mut self, mut end: Piece) {
        let rest = self.stopper.rest();
        self.reply(&rest);
        if let Some(mut c) = self.calls.take() {
            let last = c.finish();
            self.parts(last);
            if let Piece::End { finish, .. } = &mut end {
                if c.made() > 0 && *finish == "stop" {
                    *finish = "tool_calls";
                }
            }
        }
        self.say(end);
    }
}

/// The service a request is for, whatever its body calls the model (percent-encoded): the desktop app's gateway says
/// it, for programs that give every model the one name they know.
const SERVICE: &str = "x-korat-service";

/// What a request calls its model.
pub(crate) fn model_of(h: &HeaderMap, b: &Value) -> Option<String> {
    let said = h.get(SERVICE).and_then(|v| v.to_str().ok()).map(|v| percent_encoding::percent_decode_str(v).decode_utf8_lossy().into_owned());
    said.or_else(|| b["model"].as_str().map(str::to_owned))
}

/// The language model a request goes to.
enum Chats {
    /// the served one, on a korat-llm that runs for it alone
    Served(Arc<LlmEngine>),
    /// a folder of the instance's, on the korat-llm that takes turns with the image engine; conversations of up to
    /// `ctx` tokens
    Folder { path: PathBuf, args: Vec<String>, ctx: u32 },
    /// a file, on the image engine
    File(PeModel, pe::PePrecision),
}

/// A request's `model` that is an adapter's name (vLLM's way), or `<model>:<adapter>`: the model it is beside, and the adapter.
fn adapter_of(app: &Arc<App>, model: Option<&str>) -> (Option<String>, Option<String>) {
    let Some(m) = model.filter(|m| !m.is_empty()) else { return (None, None) };
    let mine = |names: &[String], base: &str| {
        let a = m.strip_prefix(base).and_then(|r| r.strip_prefix(':')).unwrap_or(m);
        names.iter().any(|n| n == a).then(|| (Some(base.to_owned()), Some(a.to_owned())))
    };
    let found = match &app.serving {
        Some(s) if m != s.name => if let Served::Llm(e) = &s.what { mine(&e.adapters, &s.name) } else { None },
        Some(_) => None,
        None => {
            // (a copy: the lock is taken again where the model is looked up)
            let all = app.services.lock().unwrap().clone();
            let of = |h: &Arc<Held>| if let Runs::Folder { args, .. } = &h.runs { mine(&crate::llm::adapters(args), &h.is.name) } else { None };
            if all.iter().any(|h| h.is.name == m) { None } else { all.iter().find_map(of) }
        }
    };
    found.unwrap_or_else(|| (Some(m.to_owned()), None))
}

/// The chat model a request goes to: the served one, else (an instance) a service by its name, else a language model
/// of the model folders by name (none named: the first service, else the first file there is). With what its name is,
/// and the service.
fn chat_model(app: &Arc<App>, model: Option<&str>) -> ApiResult<(Chats, String, Option<Arc<Held>>)> {
    if let Some(s) = &app.serving {
        check_model(s, model)?;
        return match &s.what {
            Served::Llm(e) => Ok((Chats::Served(e.clone()), s.name.clone(), None)),
            Served::Pe(pm) => Ok((Chats::File(pm.clone(), Default::default()), s.name.clone(), None)),
            Served::Media(..) => Err(err(StatusCode::BAD_REQUEST, format!("`{}` is a diffusion model: use /v1/images or /v1/videos", s.name))),
        };
    }
    let model = model.filter(|m| !m.is_empty());
    if let Some(h) = services::find(app, model) {
        let m = match &h.runs {
            Runs::Folder { path, args, ctx } => Chats::Folder { path: path.clone(), args: args.clone(), ctx: *ctx },
            Runs::File { pm, precision } => Chats::File(pm.clone(), precision.clone()),
        };
        return Ok((m, h.is.name.clone(), Some(h)));
    }
    if let Some(m) = model.filter(|m| !crate::models::by_name(m)) {
        return Err(err(StatusCode::NOT_FOUND, format!("The model `{m}` does not exist (a model goes by its name in the model folders, as GET /v1/models lists it).")));
    }
    if let Some(why) = crate::language::missing() {
        return Err(err(StatusCode::NOT_FOUND, why));
    }
    let dirs = app.inst().dirs();
    let named = |p: &std::path::Path| p.file_name().map(|f| f.to_string_lossy().into_owned()).unwrap_or_default();
    let llm = match model {
        Some(m) => dirs.resolve_llm(m).map(|p| (m.to_owned(), p)),
        None => crate::llm::first(&dirs).map(|p| (named(&p), p)),
    };
    if let Some((name, path)) = llm {
        let ctx = services::CTX.min(crate::llm::longest(&path).unwrap_or(u32::MAX));
        return Ok((Chats::Folder { path, args: Vec::new(), ctx }, name, None));
    }
    let path = match model {
        Some(m) => dirs.resolve("text_encoders", m).ok_or_else(|| err(StatusCode::NOT_FOUND, format!("The model `{m}` does not exist.")))?,
        None => dirs.first("text_encoders", |p| crate::models::te_caps(p).lm_head).map(|f| f.1).ok_or_else(|| err(StatusCode::NOT_FOUND, "no language model in the model folders"))?,
    };
    let pm = crate::instance::pe_model_at(&path).map_err(|e| err(StatusCode::BAD_REQUEST, format!("{e:#}")))?;
    let name = model.map(str::to_owned).unwrap_or_else(|| named(&path));
    Ok((Chats::File(pm, Default::default()), name, None))
}

/// `seen`: how many of the tokens are its pictures' and videos'.
fn too_long(ctx: u32, tokens: usize, seen: usize) -> crate::api::ApiError {
    let of = if seen > 0 { format!(" ({seen} of them for the pictures and videos)") } else { String::new() };
    err(StatusCode::BAD_REQUEST, format!("This model's maximum context length is {ctx} tokens. However, your messages resulted in {tokens} tokens{of}. Please reduce the length of the messages."))
}

/// A conversation's pictures and videos as files for korat-llm. (What the model does not take is said here.)
async fn lay(app: &App, w: &Words, msgs: &[ChatMsg], wish: &Wish) -> ApiResult<(Vec<Laid>, Option<sight::Files>)> {
    let bits: Vec<Bit> = msgs.iter().flat_map(|m| &m.parts).filter(|b| b.what().is_some()).cloned().collect();
    if bits.is_empty() {
        return Ok((Vec::new(), None));
    }
    let bad = |e: anyhow::Error| err(StatusCode::BAD_REQUEST, format!("{e:#}"));
    let takes = w.sight.as_ref().map(|s| s.takes).unwrap_or_default();
    bits.iter().filter_map(Bit::what).try_for_each(|b| takes.check(b)).map_err(bad)?;
    let Some(s) = &w.sight else { return Ok((Vec::new(), None)) };
    let files = sight::Files::new(&app.inst().scratch())?;
    let media = s.lay(files.dir(), bits, wish).await.map_err(bad)?;
    Ok((media, Some(files)))
}

/// One answer of a run as it comes.
struct Answer {
    /// None: it is at its end
    sink: Option<Sink>,
    split: ThinkSplit,
    told: crate::told::Told,
    /// tokens of its thinking
    thought: usize,
}

/// A line of the engine's probabilities: [[x, [[token, x], ..]], ..], one for each of `ids`.
fn probs(v: &Value, ids: &[u32]) -> Vec<Prob> {
    let at = |v: &Value| Some((v[0].as_u64()? as u32, v[1].as_f64().unwrap_or(f64::MIN)));
    let each = v.as_array().map(Vec::as_slice).unwrap_or_default();
    ids.iter().zip(each).map(|(t, p)| Prob { token: *t, log: p[0].as_f64(), top: p[1].as_array().map(|a| a.iter().filter_map(at).collect()).unwrap_or_default() }).collect()
}

/// A generation on korat-llm, ready to go.
struct LlmRun {
    words: Arc<Words>,
    id: String,
    ids: Vec<u32>,
    cache_at: Vec<usize>,
    /// its pictures, videos and sounds, and the files they are in
    media: Vec<Laid>,
    files: Option<sight::Files>,
    thinking: bool,
    /// a plain completion: the text goes on from the prompt's, whatever it starts with
    plain: bool,
    sampling: Sampling,
    /// where each answer goes
    sinks: Vec<Sink>,
    /// the client went away
    stop: Arc<Notify>,
}

impl LlmRun {
    /// A chat (or, `raw`, a plain completion of `raw`'s text) as tokens; `ctx`: the longest it may get (`fixed`: the
    /// engine's own, which ends a generation there).
    fn new(w: &Arc<Words>, msgs: &[ChatMsg], raw: Option<&Raw>, o: &ChatOpts, adapters: &[String], (ctx, fixed): (u32, bool), tx: mpsc::UnboundedSender<(usize, Piece)>, (media, files): (Vec<Laid>, Option<sight::Files>)) -> ApiResult<Self> {
        let (ids, cache_at, thinking) = match raw {
            Some(Raw::Text(t)) => (w.encode(t)?, Vec::new(), false),
            Some(Raw::Tokens(t)) => (t.clone(), Vec::new(), false),
            None => w.prompt(msgs, o, &media).map_err(|e| err(StatusCode::BAD_REQUEST, format!("{e:#}")))?,
        };
        let more = sight::more(&media);
        let long = ids.len() + more;
        if long + usize::from(!fixed) >= ctx as usize {
            return Err(too_long(ctx, long, more));
        }
        let bad = |e: String| err(StatusCode::BAD_REQUEST, e);
        if ids.is_empty() {
            return Err(bad("an empty prompt".into()));
        }
        if o.asked.prompt_logprobs.is_some() && !media.is_empty() {
            return Err(bad("prompt_logprobs: not with pictures, videos and sounds".into()));
        }
        let room = (!fixed).then(|| ctx - long as u32 - 1);
        let d = w.defaults(thinking);
        let fields = o.asked.fields(w, &o.tools, thinking, adapters).map_err(bad)?;
        let n = o.asked.n.max(1);
        let most = if raw.is_some() { 16 } else { d.max_tokens.or(room).unwrap_or(4096) };
        let sampling = Sampling { n, ..o.sampling(&d, fields, o.max_tokens.unwrap_or(most).min(room.unwrap_or(u32::MAX)), raw.is_some()) };
        Ok(Self { words: w.clone(), id: format!("llm-{}", short_id()), ids, cache_at, media, files, thinking, plain: raw.is_some(), sampling, sinks: (0..n).map(|k| Sink::of(tx.clone(), k, o, w)).collect(), stop: Default::default() })
    }

    /// It does not come to be.
    fn fail(self, why: &str) {
        self.sinks.into_iter().for_each(|s| s.end(Piece::Fail(why.to_owned())));
    }

    /// To its end: its texts into the sinks.
    async fn run(self, e: &LlmEngine) {
        let Self { words, id, ids, cache_at, media, mut files, thinking, plain, sampling, sinks, stop } = self;
        let mut events = e.generate(&id, &ids, &sampling, &cache_at, &media).await;
        let prompt = ids.len() + sight::more(&media);
        let mut all: Vec<Answer> = sinks.into_iter().map(|s| Answer { sink: Some(s), split: words.split(thinking), told: Default::default(), thought: 0 }).collect();
        let name = |k: usize| if k == 0 { id.clone() } else { format!("{id}-{k}") };
        while all.iter().any(|a| a.sink.is_some()) {
            let v = tokio::select! {
                v = events.recv() => v,
                _ = stop.notified() => {
                    all.iter().enumerate().filter(|(_, a)| a.sink.is_some()).for_each(|(k, _)| e.cancel(&name(k)));
                    return;
                }
            };
            let Some(v) = v else {
                all.iter_mut().filter_map(|a| a.sink.take()).for_each(|s| s.end(Piece::Fail("the language model engine went away".into())));
                return;
            };
            // (it has read them)
            drop(files.take());
            let k = v["id"].as_str().and_then(|i| i.strip_prefix(id.as_str())?.strip_prefix('-')?.parse::<usize>().ok()).unwrap_or(0);
            if k == 0 && v.get("error").is_some() && all[0].told.tokens().is_empty() {
                // (it did not come to be: none of its answers did)
                let m = v["error"].as_str().map(str::to_owned).unwrap_or_else(|| v["error"].to_string());
                all.iter_mut().filter_map(|a| a.sink.take()).for_each(|s| s.end(Piece::Fail(m.clone())));
                return;
            }
            let Some(a) = all.get_mut(k) else { continue };
            let Some(sink) = &mut a.sink else { continue };
            if let Some(p) = v.get("prompt_logprobs") {
                let first = ids.first().map(|t| Prob { token: *t, log: None, top: Vec::new() });
                sink.say(Piece::Prompt(first.into_iter().chain(probs(p, ids.get(1..).unwrap_or_default())).collect()));
            }
            let mut end = None;
            if let Some(t) = v.get("tokens").and_then(|t| t.as_array()) {
                let new: Vec<u32> = t.iter().filter_map(|x| x.as_u64()).map(|x| x as u32).collect();
                if let Some(p) = v.get("logprobs") {
                    let mut p = probs(p, &new);
                    p.retain(|p| !words.ends.contains(&p.token));
                    sink.say(Piece::Probs(p));
                }
                let many = new.len();
                if let Some(delta) = a.told.more(new.into_iter(), |toks| if plain { words.decode_after(ids.last().copied(), toks) } else { words.decode(toks) }) {
                    let mut go = true;
                    let pieces = if plain { vec![(1, delta)] } else { a.split.push(&delta) };
                    if pieces.last().is_some_and(|p| p.0 == 0) {
                        a.thought = a.told.tokens().len();
                    }
                    for (k, d) in pieces {
                        go &= sink.pass(k, d);
                    }
                    if !go {
                        e.cancel(&name(k));
                        end = Some(Piece::End { finish: "stop", stop: sink.stopper.hit.clone(), prompt, completion: a.told.tokens().len(), thought: a.thought, cached: 0 });
                    }
                } else if many > 0 && a.thought + many >= a.told.tokens().len() && thinking && a.thought > 0 {
                    // (half a letter: still the thinking)
                    a.thought = a.told.tokens().len();
                }
            }
            if let Some(d) = v.get("done").and_then(|d| d.as_str()).filter(|_| end.is_none()) {
                let cached = v.get("cached_tokens").and_then(|x| x.as_u64()).unwrap_or(0);
                end = Some(Piece::End { finish: if d == "length" { "length" } else { "stop" }, stop: None, prompt, completion: a.told.tokens().len(), thought: a.thought, cached });
            }
            if let Some(e) = v.get("error") {
                end = Some(Piece::Fail(e.as_str().map(str::to_owned).unwrap_or_else(|| e.to_string())));
            }
            let Some(end) = end else { continue };
            if sink.stopper.hit.is_none() && !sink.over {
                a.split.rest().into_iter().for_each(|(k, d)| {
                    sink.pass(k, d);
                });
            }
            if let Some(s) = a.sink.take() {
                s.end(end);
            }
        }
    }
}

/// A chat on the instance's korat-llm (a queue item).
pub struct LlmChat {
    path: PathBuf,
    args: Vec<String>,
    ctx: u32,
    run: LlmRun,
    _busy: Option<services::Busy>,
}

impl LlmChat {
    pub fn cancelled(self) {
        self.run.fail("cancelled");
    }
}

/// Runs a chat whose turn has come, with the others on the same model.
pub async fn run_llm_chat(app: &Arc<App>, job: LlmChat) {
    let LlmChat { path, args, ctx, run, _busy } = job;
    match app.engine.llm(&path, &args, ctx, || {}).await {
        Ok(lease) => run.run(&lease.engine).await,
        Err(e) => run.fail(&format!("{e:#}")),
    }
}

/// Sampling a model cannot be asked for: a number beyond fp32 (1e300 is none to an engine), a penalty that divides by nothing.
fn check_sampling(o: &ChatOpts) -> ApiResult<()> {
    for (k, v) in [("temperature", o.temperature), ("top_p", o.top_p), ("min_p", o.min_p), ("presence_penalty", o.presence_penalty), ("repetition_penalty", o.repetition_penalty)] {
        if v.is_some_and(|v| !v.is_finite()) {
            return Err(err(StatusCode::BAD_REQUEST, format!("{k} is out of range")));
        }
    }
    if o.repetition_penalty.is_some_and(|v| v <= 0.0) {
        return Err(err(StatusCode::BAD_REQUEST, "repetition_penalty must be more than 0"));
    }
    if o.max_tokens == Some(0) {
        return Err(err(StatusCode::BAD_REQUEST, "max_tokens must be at least 1"));
    }
    Ok(())
}

/// What a plain completion goes on from.
#[derive(Clone, Debug, PartialEq)]
pub enum Raw {
    Text(String),
    Tokens(Vec<u32>),
}

/// Starts a chat (or, `raw`, a plain completion of `raw`'s text).
pub(crate) async fn start(app: &Arc<App>, model: Option<&str>, msgs: Vec<ChatMsg>, raw: Option<Raw>, mut o: ChatOpts) -> ApiResult<Gen> {
    let (model, adapter) = adapter_of(app, model);
    if let Some(a) = adapter {
        o.asked.lora = Some(vec![(a, 1.0)]);
    }
    let (m, name, service) = chat_model(app, model.as_deref())?;
    if let Some(h) = &service {
        h.fill(&mut o);
    }
    check_sampling(&o)?;
    let busy = service.as_deref().map(services::Busy::of);
    let (tx, rx) = mpsc::unbounded_channel::<(usize, Piece)>();
    let n = o.asked.n.max(1);
    match m {
        Chats::Served(e) => {
            let media = lay(app, e.words(), &msgs, &o.wish).await?;
            let run = LlmRun::new(e.words(), &msgs, raw.as_ref(), &o, &e.adapters, (e.ctx, true), tx, media)?;
            let (stop, words) = (run.stop.clone(), Some(run.words.clone()));
            tokio::spawn(async move { run.run(&e).await });
            Ok(Gen { rx, cancel: Cancel(Some(Box::new(move || stop.notify_one()))), model: name, n, words })
        }
        Chats::Folder { path, args, ctx } => {
            // (the tokenizer is a few MB of JSON the first time)
            let of = path.clone();
            let w = tokio::task::spawn_blocking(move || Words::cached(&of)).await.map_err(|e| anyhow!("{e}"))??;
            let media = lay(app, &w, &msgs, &o.wish).await?;
            let names = crate::llm::adapters(&args);
            let run = tokio::task::spawn_blocking(move || LlmRun::new(&w, &msgs, raw.as_ref(), &o, &names, (ctx, false), tx, media)).await.map_err(|e| anyhow!("{e}"))??;
            let (stop, words) = (run.stop.clone(), Some(run.words.clone()));
            let id = run.id.clone();
            app.queue.push(vec![(id.clone(), Work::Llm(LlmChat { path, args, ctx, run, _busy: busy }))]);
            let app2 = app.clone();
            Ok(Gen {
                rx,
                cancel: Cancel(Some(Box::new(move || {
                    if !app2.queue.cancel(&id) {
                        stop.notify_one();
                    }
                }))),
                model: name,
                n,
                words,
            })
        }
        Chats::File(pm, precision) => {
            if msgs.iter().any(|m| m.pictures().next().is_some()) && !pm.vision {
                return Err(err(StatusCode::BAD_REQUEST, "this model does not see pictures (a GGUF language model needs its mmproj GGUF in the same folder)"));
            }
            if msgs.iter().flat_map(|m| &m.parts).any(|b| matches!(b, Bit::Video(_))) {
                return Err(err(StatusCode::BAD_REQUEST, "a model in one file takes no videos (a model folder on korat-llm does)"));
            }
            if !pm.qwen35 && (!o.tools.is_empty() || msgs.iter().any(|m| m.role == "tool" || !m.calls.is_empty())) {
                return Err(err(StatusCode::BAD_REQUEST, "this model does not call functions (Qwen3.5 and Qwen4 language models do)"));
            }
            // (the image engine's language model: a generation is a generation)
            let a = &o.asked;
            if n > 1 || a.shape.is_some() || a.must.is_some() || a.logprobs.is_some() || a.prompt_logprobs.is_some() || a.budget.is_some() || !a.more.is_empty() || matches!(raw, Some(Raw::Tokens(_))) {
                return Err(err(StatusCode::BAD_REQUEST, "a model in one file on the image engine takes none of: n, response_format and its like, a tool_choice that asks for a call, logprobs, a thinking budget, logit_bias, frequency_penalty, min_tokens, a prompt of tokens (a model folder, or a GGUF file in one, on korat-llm does)"));
            }
            let raw = raw.map(|r| if let Raw::Text(t) = r { t } else { String::new() });
            let id = format!("chat-{}", short_id());
            app.queue.push(vec![(id.clone(), Work::Chat(PeChat { pm, precision, msgs, raw, opts: o, tx, _busy: busy }))]);
            let app2 = app.clone();
            let id2 = id.clone();
            Ok(Gen {
                rx,
                cancel: Cancel(Some(Box::new(move || {
                    if !app2.queue.cancel(&id2) {
                        let app = app2.clone();
                        tokio::spawn(async move { crate::graph::cancel(&app, &id2).await });
                    }
                }))),
                model: name,
                n: 1,
                words: None,
            })
        }
    }
}

/// A chat on the image engine's language model (a queue item).
pub struct PeChat {
    pm: PeModel,
    precision: pe::PePrecision,
    msgs: Vec<ChatMsg>,
    raw: Option<String>,
    opts: ChatOpts,
    tx: mpsc::UnboundedSender<(usize, Piece)>,
    _busy: Option<services::Busy>,
}

impl PeChat {
    pub fn cancelled(self) {
        let _ = self.tx.send((0, Piece::Fail("cancelled".into())));
    }
}

/// Runs a chat whose turn has come: its engine job is the queue item's id (a cancel of it cancels the job).
pub async fn run_pe_chat(app: &Arc<App>, id: &str, job: PeChat) {
    let PeChat { pm, precision, msgs, raw, opts: o, tx, _busy } = job;
    let fail = |m: String| {
        let _ = tx.send((0, Piece::Fail(m)));
    };
    let prompter = match crate::graph::pe_prompter(app, &pm) {
        Ok(p) => p,
        Err(e) => return fail(format!("{e:#}")),
    };
    let scratch = app.inst().scratch().join(id);
    if let Err(e) = tokio::fs::create_dir_all(&scratch).await {
        return fail(e.to_string());
    }
    let (flag, _seen) = crate::graph::watch(app, id);
    let work = async {
        let pics: Vec<RgbaImage> = msgs.iter().flat_map(|m| m.pictures().map(|p| (**p).clone())).collect();
        let req0 = PeRequest::default();
        let (files, sizes) = pe::prepare_images(&scratch, &pics, req0.image_area)?;
        let thinking = raw.is_none() && pm.qwen35 && o.thinks();
        let tokens = match &raw {
            Some(t) => prompter.encode(t)?,
            None => {
                let turns = if pm.qwen35 { tools::turns35(&msgs, &o.tools) } else { msgs.iter().map(|m| (m.role.clone(), m.text.clone(), m.pictures().count())).collect() };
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
            precision,
            ..req0
        };
        let mut split = ThinkSplit::new(thinking);
        let mut sink = Sink::new(tx.clone(), 0, &o);
        let mut stopped = false;
        let g = pe::generate(&app.engine, &prompter, &pm, id, &req, &tokens, files, |t| {
            if stopped {
                return;
            }
            let pieces = if raw.is_some() { vec![(1, t.to_owned())] } else { split.push(t) };
            for (k, d) in pieces {
                if !sink.pass(k, d) {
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
        if !stopped {
            split.rest().into_iter().for_each(|(k, d)| {
                sink.pass(k, d);
            });
        }
        let stop = sink.stopper.hit.clone();
        sink.end(Piece::End { finish, stop, prompt: tokens.len(), completion, thought: 0, cached: 0 });
        Ok(())
    };
    let r: Result<()> = tokio::select! { r = work => r, _ = crate::graph::let_go(app, id, &flag) => Err(anyhow!("cancelled")) };
    let _ = std::fs::remove_dir_all(&scratch);
    if let Err(e) = r {
        fail(format!("{e:#}"));
    }
}

// ------------------------------------------------------------------ request bodies

fn f32_of(v: &Value, k: &str) -> Option<f32> {
    v.get(k).and_then(Value::as_f64).map(|x| x as f32)
}

/// The sampling fields of a chat / completion body (OpenAI's names, and vLLM's extra ones). `body`: as it came.
pub(crate) fn opts_of(b: &Value, body: &[u8]) -> ApiResult<ChatOpts> {
    opts_in(b, body).map_err(|e| err(StatusCode::BAD_REQUEST, e))
}

/// ... (a text says what is wrong)
pub(crate) fn opts_in(b: &Value, body: &[u8]) -> Result<ChatOpts, String> {
    let kw = b.get("chat_template_kwargs").cloned().unwrap_or(Value::Null);
    let stop = match b.get("stop").or(b.get("stop_sequences")) {
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(a)) => a.iter().filter_map(|s| s.as_str().map(str::to_owned)).collect(),
        _ => Vec::new(),
    };
    Ok(ChatOpts {
        asked: Asked::read(b, body)?,
        thinking: kw.get("enable_thinking").and_then(Value::as_bool),
        effort: b.get("reasoning_effort").or(kw.get("reasoning_effort")).or(b["reasoning"].get("effort")).or(b["output_config"].get("effort")).and_then(Effort::read),
        max_tokens: b.get("max_completion_tokens").or(b.get("max_tokens")).or(b.get("max_output_tokens")).and_then(Value::as_u64).map(|x| x.min(u32::MAX as u64) as u32),
        temperature: f32_of(b, "temperature"),
        top_p: f32_of(b, "top_p"),
        top_k: b.get("top_k").and_then(Value::as_i64).map(|x| x as i32),
        min_p: f32_of(b, "min_p"),
        presence_penalty: f32_of(b, "presence_penalty"),
        repetition_penalty: f32_of(b, "repetition_penalty"),
        seed: b.get("seed").and_then(Value::as_u64),
        stop,
        ignore_eos: b.get("ignore_eos").and_then(Value::as_bool).unwrap_or(false),
        tools: Default::default(),
        wish: Wish::default(),
        kwargs: kw.as_object().map(|o| o.iter().map(|(k, v)| (k.clone(), Ordered::from(v))).collect()).unwrap_or_default(),
    })
}

pub(crate) fn wish_of(b: &Value) -> ApiResult<Wish> {
    Wish::read(&b["mm_processor_kwargs"]).map_err(|e| err(StatusCode::BAD_REQUEST, format!("{e:#}")))
}

/// The form a request wants its answer in (`response_format` json_schema), with the key order of its text: to a chat template that has a
/// place for it (NemoChonk's settings). Nothing holds the model to it.
fn form_of(body: &[u8], o: &mut ChatOpts) {
    let Ok(b) = serde_json::from_slice::<Ordered>(body) else { return };
    let form = b.get("response_format").filter(|f| matches!(f.get("type"), Some(Ordered::Leaf(Value::String(t))) if t == "json_schema"));
    if let Some(s @ Ordered::Map(_)) = form.and_then(|f| f.get("json_schema")?.get("schema")) {
        if !o.kwargs.iter().any(|(k, _)| k == "json_schema") {
            o.kwargs.push(("json_schema".into(), s.clone()));
        }
    }
}

/// The functions a request offers, in the order and with the key order of its text (`body`: the request as it came;
/// the parsed one has sorted keys). tool_choice "none" offers none; what else it says goes to `asked`.
pub(crate) fn tools_of(body: &[u8], anthropic: bool, asked: &mut Asked) -> ApiResult<Arc<Vec<Tool>>> {
    #[derive(serde::Deserialize)]
    struct Offer {
        #[serde(default)]
        tools: Option<Vec<Ordered>>,
        #[serde(default)]
        tool_choice: Option<Value>,
    }
    let bad = |m: String| err(StatusCode::BAD_REQUEST, m);
    let offer: Offer = serde_json::from_slice(body).map_err(|e| bad(format!("tools: {e}")))?;
    let none = offer.tool_choice.as_ref().is_some_and(|c| c == "none" || c["type"] == "none");
    if none {
        return Ok(Default::default());
    }
    let all = offer.tools.unwrap_or_default().into_iter().map(|t| if anthropic { Tool::anthropic(&t) } else { Tool::openai(t) });
    let mut all = all.collect::<Result<Vec<_>, String>>().map_err(bad)?;
    asked.choose(&offer.tool_choice.unwrap_or(Value::Null), &mut all).map_err(bad)?;
    Ok(Arc::new(all))
}

/// A chat request's conversation and functions.
#[cfg(test)]
pub fn chat_of(body: &[u8]) -> Result<(Vec<ChatMsg>, Arc<Vec<Tool>>), ()> {
    let b = body_json(body).map_err(|_| ())?;
    Ok((openai_messages(&b).map_err(|_| ())?, tools_of(body, false, &mut Asked::default()).map_err(|_| ())?))
}

/// A request body as JSON.
pub(crate) fn body_json(body: &[u8]) -> ApiResult<Value> {
    serde_json::from_slice(body).map_err(|e| err(StatusCode::BAD_REQUEST, format!("the request body is not JSON: {e}")))
}

/// The bytes of a data URL or of base64. (This server opens no address a request names: it would open those of its own
/// network too, for whoever asks.)
fn bytes_of(url: &str, what: &str, like: &str) -> ApiResult<Vec<u8>> {
    let bad = |m: String| err(StatusCode::BAD_REQUEST, m);
    if url.split_once("://").is_some_and(|(s, _)| s.len() < 16 && s.bytes().all(|b| b.is_ascii_alphanumeric())) {
        return Err(bad(format!("{what}s by URL are not fetched: send them as data URLs (data:{like};base64,...)")));
    }
    if url.is_empty() {
        return Err(bad(format!("a {what} without data")));
    }
    crate::jobs::decode_b64(url).map_err(|_| bad(format!("{what}: not valid base64")))
}

/// The pixels all pictures of a request may have together (sight.rs has the same bound for what the model gets).
pub(crate) const ROOM: u64 = (1 << 30) / 3;

/// A picture of a message, turned as its EXIF data says. `room`: pixels the request's pictures may still have.
fn picture(url: &str, room: &mut u64) -> ApiResult<Bit> {
    let b = bytes_of(url, "picture", "image/png")?;
    Ok(Bit::Picture(Arc::new(crate::images::decode_in(&b, room).map_err(|e| err(StatusCode::BAD_REQUEST, format!("picture: {e:#}")))?)))
}

/// A video of a message: a file, or frames (a list, or vLLM's `data:video/jpeg;base64,<frame>,<frame>`), `fps` of them
/// a second.
fn video(v: &Value, fps: Option<f64>, room: &mut u64) -> ApiResult<Bit> {
    let one = |s: &str| if let Bit::Picture(p) = picture(s, room)? { Ok(p) } else { unreachable!("a picture") };
    let frames = |v: Vec<&str>| -> ApiResult<Bit> {
        if v.is_empty() {
            return Err(err(StatusCode::BAD_REQUEST, "a video without frames"));
        }
        Ok(Bit::Video(Film::Frames(v.into_iter().map(one).collect::<ApiResult<_>>()?, fps.filter(|f| *f > 0.0 && *f <= 1000.0).unwrap_or(1.0))))
    };
    match v {
        Value::Array(a) => frames(a.iter().map(|f| f.as_str().or(f["url"].as_str()).unwrap_or("")).collect()),
        v => match v.as_str().unwrap_or("") {
            s if s.starts_with("data:video/jpeg;base64,") => frames(s["data:video/jpeg;base64,".len()..].split(',').collect()),
            s => Ok(Bit::Video(Film::File(Arc::new(bytes_of(s, "video", "video/mp4")?)))),
        },
    }
}

/// An OpenAI message's content into its message: vLLM's parts for videos besides.
pub(crate) fn openai_content(c: &Value, m: &mut ChatMsg, room: &mut u64) -> ApiResult<()> {
    match c {
        Value::String(s) => m.text = s.clone(),
        Value::Array(parts) => {
            for p in parts {
                // ({"type": "x", "x": {"url": ..}}, or the address itself)
                let of = |k: &str| p[k].get("url").or(p.get(k)).cloned().unwrap_or(Value::Null);
                let url = |k: &str| of(k).as_str().unwrap_or("").to_owned();
                match p["type"].as_str() {
                    Some("text" | "input_text") => m.add(Bit::Text(p["text"].as_str().unwrap_or("").to_owned())),
                    Some("image_url" | "input_image") => m.add(picture(&url("image_url"), room)?),
                    Some(k @ ("video_url" | "video")) => m.add(video(&of(k), p["fps"].as_f64().or(p[k]["fps"].as_f64()), room)?),
                    Some(t) => return Err(err(StatusCode::BAD_REQUEST, format!("content parts of type {t} are not supported"))),
                    None => {}
                }
            }
        }
        Value::Null => {}
        o => m.text = o.to_string(),
    }
    Ok(())
}

pub(crate) fn openai_messages(b: &Value) -> ApiResult<Vec<ChatMsg>> {
    let Some(a) = b["messages"].as_array() else { return Err(err(StatusCode::BAD_REQUEST, "messages: a list is required")) };
    let (mut out, mut room) = (Vec::new(), ROOM);
    for m in a {
        let role = m["role"].as_str().unwrap_or("user").to_owned();
        let calls = m["tool_calls"]
            .as_array()
            .map(|a| {
                a.iter()
                    .map(|c| {
                        let (id, f) = (c["id"].as_str().unwrap_or(""), &c["function"]);
                        let name = f["name"].as_str().unwrap_or("");
                        match &f["arguments"] {
                            Value::String(s) => Call::openai(id, name, s),
                            v => Call::new(id, name, &Ordered::from(v)),
                        }
                    })
                    .collect()
            })
            .unwrap_or_default();
        let reasoning = m.get("reasoning_content").or(m.get("reasoning")).and_then(Value::as_str).map(str::to_owned);
        let mut me = ChatMsg { role, reasoning, calls, call_id: m["tool_call_id"].as_str().map(str::to_owned), name: m["name"].as_str().map(str::to_owned), ..Default::default() };
        openai_content(&m["content"], &mut me, &mut room)?;
        out.push(me.whole());
    }
    if out.is_empty() {
        return Err(err(StatusCode::BAD_REQUEST, "messages is empty"));
    }
    Ok(out)
}

/// Server-sent events that proxies pass on as they come.
pub(crate) fn sse_response<S>(s: S) -> Response
where
    S: futures_util::Stream<Item = Result<Event, Infallible>> + Send + 'static,
{
    let mut r = Sse::new(s).keep_alive(KeepAlive::default()).into_response();
    r.headers_mut().insert("x-accel-buffering", header::HeaderValue::from_static("no"));
    r.headers_mut().insert(header::CACHE_CONTROL, header::HeaderValue::from_static("no-cache"));
    r
}

/// The events of a stream as they are made (the generation cancelled when the client goes away). `make`: of a piece, the number of its answer, and whether all answers are at their end with it.
pub(crate) fn event_stream(mut make: impl FnMut(usize, Piece, bool) -> Vec<Event> + Send + 'static, first: Vec<Event>, mut g: Gen) -> Response {
    let (otx, orx) = mpsc::unbounded_channel::<Result<Event, Infallible>>();
    tokio::spawn(async move {
        for e in first {
            if otx.send(Ok(e)).is_err() {
                return;
            }
        }
        let mut left = g.n;
        while let Some((k, p)) = g.rx.recv().await {
            if matches!(p, Piece::End { .. } | Piece::Fail(_)) {
                left -= 1;
            }
            let end = left == 0;
            for e in make(k, p, end) {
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

/// Everything an answer has, at its end.
#[derive(Default)]
pub(crate) struct Whole {
    pub reasoning: String,
    pub content: String,
    /// the calls: (id, function, arguments)
    pub calls: Vec<(String, String, String)>,
    pub finish: &'static str,
    pub stop: Option<String>,
    pub prompt: usize,
    pub completion: usize,
    pub thought: usize,
    pub cached: u64,
    pub probs: Vec<Prob>,
    /// the prompt's (the first answer's)
    pub before: Vec<Prob>,
}

/// All answers. `chat`: without the spaces a reply starts with.
pub(crate) async fn collect(g: &mut Gen, chat: bool) -> ApiResult<Vec<Whole>> {
    let mut all: Vec<Whole> = (0..g.n).map(|_| Whole::default()).collect();
    let mut left = g.n;
    while let Some((k, p)) = g.rx.recv().await {
        let w = &mut all[k];
        match p {
            Piece::Probs(p) => w.probs.extend(p),
            Piece::Prompt(p) => w.before = p,
            Piece::Reasoning(t) => w.reasoning.push_str(&t),
            Piece::Content(t) => w.content.push_str(&t),
            Piece::Call(_, id, name) => w.calls.push((id, name, String::new())),
            Piece::Args(_, a) => {
                if let Some(c) = w.calls.last_mut() {
                    c.2.push_str(&a);
                }
            }
            Piece::End { finish, stop, prompt, completion, thought, cached } => {
                (w.finish, w.stop, w.prompt, w.completion, w.thought, w.cached) = (finish, stop, prompt, completion, thought, cached);
                w.reasoning = w.reasoning.trim().to_owned();
                if chat {
                    w.content = w.content.trim_start().to_owned();
                }
                left -= 1;
                if left == 0 {
                    g.cancel.done();
                    return Ok(all);
                }
            }
            Piece::Fail(m) => {
                if left == 1 {
                    g.cancel.done();
                }
                return Err(err(StatusCode::INTERNAL_SERVER_ERROR, m));
            }
        }
    }
    Err(err(StatusCode::INTERNAL_SERVER_ERROR, "the generation ended without an answer"))
}

/// What a request used: the prompt once, the answers together.
#[derive(Default, Clone, Copy)]
pub(crate) struct Used {
    pub prompt: usize,
    pub completion: usize,
    pub thought: usize,
    pub cached: u64,
}

impl Used {
    pub fn add(&mut self, prompt: usize, completion: usize, thought: usize, cached: u64) {
        (self.prompt, self.cached) = (prompt, self.cached.max(cached));
        self.completion += completion;
        self.thought += thought;
    }

    /// The answers to several prompts: `first`, one that brings a prompt of its own.
    fn more(&mut self, first: bool, prompt: usize, completion: usize, thought: usize, cached: u64) {
        let (p, c) = (self.prompt, self.cached);
        self.add(0, completion, thought, 0);
        (self.prompt, self.cached) = if first { (p + prompt, c + cached) } else { (p, c) };
    }

    /// `n` answers a prompt.
    fn each(all: &[Whole], n: usize) -> Self {
        let mut u = Self::default();
        all.iter().enumerate().for_each(|(k, w)| u.more(k % n == 0, w.prompt, w.completion, w.thought, w.cached));
        u
    }

    pub fn of(all: &[Whole]) -> Self {
        Self::each(all, all.len().max(1))
    }

    fn json(self) -> Value {
        json!({"prompt_tokens": self.prompt, "completion_tokens": self.completion, "total_tokens": self.prompt + self.completion,
            "prompt_tokens_details": {"cached_tokens": self.cached}, "completion_tokens_details": {"reasoning_tokens": self.thought}})
    }
}

/// Probabilities as the chat API has them.
pub(crate) fn chat_probs(w: Option<&Arc<Words>>, p: &[Prob]) -> Value {
    let Some(w) = w else { return Value::Null };
    let one = |t: u32, x: f64| {
        let (s, b) = w.token(t);
        json!({"token": s, "logprob": x, "bytes": b})
    };
    let all = p.iter().map(|p| {
        let mut v = one(p.token, p.log.unwrap_or(f64::MIN));
        v["top_logprobs"] = p.top.iter().map(|(t, x)| one(*t, *x)).collect();
        v
    });
    json!({"content": all.collect::<Vec<_>>(), "refusal": null})
}

/// ... and the completions API; `at`: where the first of these tokens begins in the text.
fn text_probs(w: Option<&Arc<Words>>, p: &[Prob], at: &mut usize) -> Value {
    let Some(w) = w else { return Value::Null };
    let mut v = json!({"tokens": [], "token_logprobs": [], "top_logprobs": [], "text_offset": []});
    let mut put = |k: &str, x: Value| v[k].as_array_mut().unwrap().push(x);
    for p in p {
        let t = w.token(p.token).0;
        put("text_offset", json!(*at));
        *at += t.chars().count();
        put("tokens", json!(t));
        put("token_logprobs", json!(p.log));
        put("top_logprobs", if p.log.is_none() { Value::Null } else { Value::Object(p.top.iter().map(|(t, x)| (w.token(*t).0, json!(x))).collect()) });
    }
    v
}

/// The prompt's, as vLLM has them: {token: {logprob, rank, decoded_token}} at each place but the first.
fn prompt_probs(w: Option<&Arc<Words>>, p: &[Prob]) -> Value {
    let Some(w) = w else { return Value::Null };
    let of = |p: &Prob| {
        let Some(x) = p.log else { return Value::Null };
        let mut m = Map::new();
        for (i, (t, x)) in p.top.iter().enumerate() {
            m.insert(t.to_string(), json!({"logprob": x, "rank": i + 1, "decoded_token": w.token(*t).0}));
        }
        m.entry(p.token.to_string()).or_insert_with(|| json!({"logprob": x, "decoded_token": w.token(p.token).0}));
        Value::Object(m)
    };
    p.iter().map(of).collect()
}

// ------------------------------------------------------------------ OpenAI chat and completions

async fn chat_completions(State(app): St, h: HeaderMap, body: Bytes) -> ApiResult<Response> {
    let b = body_json(&body)?;
    // (pictures take their time to decode)
    let (b, msgs) = tokio::task::spawn_blocking(move || openai_messages(&b).map(|m| (b, m))).await.map_err(|e| anyhow!("{e}"))??;
    let mut o = ChatOpts { wish: wish_of(&b)?, ..opts_of(&b, &body)? };
    form_of(&body, &mut o);
    o.tools = tools_of(&body, false, &mut o.asked)?;
    let probed = o.asked.logprobs.is_some();
    let mut g = start(&app, model_of(&h, &b).as_deref(), msgs, None, o).await?;
    let id = format!("chatcmpl-{}", short_id());
    let created = now();
    let model = g.model.clone();
    if b["stream"].as_bool() != Some(true) {
        let all = collect(&mut g, true).await?;
        let words = g.words.as_ref();
        let choice = |(k, w): (usize, &Whole)| {
            let mut msg = json!({"role": "assistant", "content": w.content});
            if !w.reasoning.is_empty() {
                msg["reasoning_content"] = json!(w.reasoning);
            }
            if !w.calls.is_empty() {
                msg["tool_calls"] = w.calls.iter().map(|(id, name, args)| json!({"id": id, "type": "function", "function": {"name": name, "arguments": args}})).collect();
                if w.content.is_empty() {
                    msg["content"] = Value::Null;
                }
            }
            json!({"index": k, "message": msg, "logprobs": if probed { chat_probs(words, &w.probs) } else { Value::Null }, "finish_reason": w.finish, "stop_reason": w.stop})
        };
        let mut v = json!({"id": id, "object": "chat.completion", "created": created, "model": model, "choices": all.iter().enumerate().map(choice).collect::<Vec<_>>(), "usage": Used::of(&all).json()});
        if !all[0].before.is_empty() {
            v["prompt_logprobs"] = prompt_probs(words, &all[0].before);
        }
        return Ok(Json(v).into_response());
    }
    let include_usage = b["stream_options"]["include_usage"].as_bool() == Some(true);
    let words = g.words.clone();
    let chunk = {
        let (id, model) = (id.clone(), model.clone());
        move |k: usize, delta: Value, probs: Value, finish: Value| -> Event {
            Event::default().data(json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model, "choices": [{"index": k, "delta": delta, "logprobs": probs, "finish_reason": finish}]}).to_string())
        }
    };
    let first = (0..g.n).map(|k| chunk(k, json!({"role": "assistant", "content": ""}), Value::Null, Value::Null)).collect();
    // (probabilities go with the next piece of their answer)
    let mut wait: Vec<Vec<Prob>> = vec![Vec::new(); g.n];
    let mut used = Used::default();
    Ok(event_stream(
        move |k, p, last| {
            let delta = match p {
                Piece::Probs(p) => {
                    wait[k].extend(p);
                    return vec![];
                }
                Piece::Prompt(p) => return vec![Event::default().data(json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model, "choices": [], "prompt_logprobs": prompt_probs(words.as_ref(), &p)}).to_string())],
                Piece::Reasoning(t) => json!({"reasoning_content": t}),
                Piece::Content(t) => json!({"content": t}),
                Piece::Call(i, id, name) => json!({"tool_calls": [{"index": i, "id": id, "type": "function", "function": {"name": name, "arguments": ""}}]}),
                Piece::Args(i, a) => json!({"tool_calls": [{"index": i, "function": {"arguments": a}}]}),
                Piece::End { finish, prompt, completion, thought, cached, .. } => {
                    used.add(prompt, completion, thought, cached);
                    let p = std::mem::take(&mut wait[k]);
                    let mut out = vec![chunk(k, json!({}), if p.is_empty() { Value::Null } else { chat_probs(words.as_ref(), &p) }, json!(finish))];
                    if last && include_usage {
                        out.push(Event::default().data(json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model, "choices": [], "usage": used.json()}).to_string()));
                    }
                    if last {
                        out.push(Event::default().data("[DONE]"));
                    }
                    return out;
                }
                Piece::Fail(m) => {
                    let mut out = vec![Event::default().data(json!({"error": {"message": m, "type": "InternalServerError", "code": 500}}).to_string())];
                    if last {
                        out.push(Event::default().data("[DONE]"));
                    }
                    return out;
                }
            };
            let p = std::mem::take(&mut wait[k]);
            vec![chunk(k, delta, if p.is_empty() { Value::Null } else { chat_probs(words.as_ref(), &p) }, Value::Null)]
        },
        first,
        g,
    ))
}

/// A completion's prompts, each a text or its tokens: one, or a list of them.
fn raws_of(b: &Value) -> ApiResult<Vec<Raw>> {
    let one = |v: &Value| match v {
        Value::String(s) => Some(Raw::Text(s.clone())),
        Value::Array(a) if !a.is_empty() => a.iter().map(|t| t.as_u64().filter(|t| *t < 1 << 31).map(|t| t as u32)).collect::<Option<Vec<_>>>().map(Raw::Tokens),
        _ => None,
    };
    let bad = || err(StatusCode::BAD_REQUEST, format!("prompt: a string, a list of tokens, or a list of up to {PROMPTS} of either is required"));
    match &b["prompt"] {
        Value::Array(a) if a.len() <= PROMPTS && a.iter().all(|x| !x.is_number()) => a.iter().map(|p| one(p).ok_or_else(bad)).collect::<ApiResult<Vec<_>>>().and_then(|v| if v.is_empty() { Err(bad()) } else { Ok(v) }),
        p => one(p).map(|p| vec![p]).ok_or_else(bad),
    }
}

/// The prompts one completion may have.
const PROMPTS: usize = 256;

/// Several generations as one: the answers of the first, then those of the second ..
fn merged(mut all: Vec<Gen>) -> Gen {
    if all.len() == 1 {
        return all.remove(0);
    }
    let (tx, rx) = mpsc::unbounded_channel();
    let (each, model, words) = (all[0].n, all[0].model.clone(), all[0].words.clone());
    let n = each * all.len();
    let mut cancels = Vec::new();
    for (i, mut g) in all.into_iter().enumerate() {
        cancels.push(g.cancel);
        let tx = tx.clone();
        tokio::spawn(async move {
            while let Some((k, p)) = g.rx.recv().await {
                let _ = tx.send((i * each + k, p));
            }
        });
    }
    // (dropped with it: each cancels its own; one that is at its end has nothing left to cancel)
    Gen { rx, cancel: Cancel(Some(Box::new(move || drop(cancels)))), model, n, words }
}

async fn completions(State(app): St, h: HeaderMap, body: Bytes) -> ApiResult<Response> {
    let b = body_json(&body)?;
    let mut o = opts_of(&b, &body)?;
    let mut raws = raws_of(&b)?;
    let echo = b["echo"] == true;
    // (nothing but the prompt's own probabilities: what a model is judged by; the engine gives one token, which is left out)
    let none = echo && b["max_tokens"] == 0;
    if none {
        o.max_tokens = Some(1);
    }
    if echo {
        o.asked.prompt_logprobs = o.asked.prompt_logprobs.or(o.asked.logprobs);
    }
    let asked = if echo { raws.clone() } else { Vec::new() };
    if let Some(s) = b["suffix"].as_str().filter(|s| !s.is_empty()) {
        for raw in &mut raws {
            let Raw::Text(p) = &raw else { return Err(err(StatusCode::BAD_REQUEST, "suffix goes with a prompt that is a text")) };
            *raw = Raw::Text(crate::texts::Gap { before: p.clone(), after: s.to_owned(), ..Default::default() }.prompt());
        }
        o.stop.extend(crate::texts::ENDS.iter().map(|s| (*s).to_owned()));
    }
    let probed = o.asked.logprobs.is_some();
    // (answers a prompt)
    let each = o.asked.n.max(1);
    let model = model_of(&h, &b);
    let mut gens = Vec::new();
    for raw in raws {
        gens.push(start(&app, model.as_deref(), Vec::new(), Some(raw), o.clone()).await?);
    }
    let mut g = merged(gens);
    let id = format!("cmpl-{}", short_id());
    let created = now();
    let model = g.model.clone();
    let words = g.words.clone();
    // the prompts again in front of their answers
    let shown: Vec<String> = (0..g.n)
        .map(|k| match asked.get(k / each) {
            Some(Raw::Text(t)) => t.clone(),
            Some(Raw::Tokens(t)) => words.as_ref().map(|w| w.decode(t)).unwrap_or_default(),
            None => String::new(),
        })
        .collect();
    if b["stream"].as_bool() != Some(true) {
        let mut all = collect(&mut g, false).await?;
        if none {
            all.iter_mut().for_each(|w| (w.content, w.probs, w.completion, w.finish) = (String::new(), Vec::new(), 0, "length"));
        }
        let choice = |(k, w): (usize, &Whole)| {
            let before = &all[k / each * each].before;
            let probs = if probed { text_probs(words.as_ref(), &[if echo { &before[..] } else { &[] }, &w.probs[..]].concat(), &mut 0) } else { Value::Null };
            let mut c = json!({"index": k, "text": format!("{}{}", shown[k], w.content), "logprobs": probs, "finish_reason": w.finish, "stop_reason": w.stop});
            if !w.before.is_empty() && !echo {
                c["prompt_logprobs"] = prompt_probs(words.as_ref(), &w.before);
            }
            c
        };
        let v = json!({"id": id, "object": "text_completion", "created": created, "model": model, "choices": all.iter().enumerate().map(choice).collect::<Vec<_>>(), "usage": Used::each(&all, each).json()});
        return Ok(Json(v).into_response());
    }
    let include_usage = b["stream_options"]["include_usage"].as_bool() == Some(true);
    let chunk = {
        let (id, model) = (id.clone(), model.clone());
        move |k: usize, text: String, probs: Value, finish: Value| -> Event {
            Event::default().data(json!({"id": id, "object": "text_completion", "created": created, "model": model, "choices": [{"index": k, "text": text, "logprobs": probs, "finish_reason": finish}]}).to_string())
        }
    };
    let first = if echo { (0..g.n).map(|k| chunk(k, shown[k].clone(), Value::Null, Value::Null)).collect() } else { Vec::new() };
    let mut wait: Vec<Vec<Prob>> = vec![Vec::new(); g.n];
    let mut at: Vec<usize> = shown.iter().map(|s| s.chars().count()).collect();
    let mut used = Used::default();
    Ok(event_stream(
        move |k, p, last| match p {
            Piece::Reasoning(_) | Piece::Call(..) | Piece::Args(..) | Piece::Prompt(_) => vec![],
            Piece::Probs(p) => {
                wait[k].extend(p);
                vec![]
            }
            Piece::Content(_) if none => vec![],
            Piece::Content(t) => {
                let p = std::mem::take(&mut wait[k]);
                vec![chunk(k, t, if p.is_empty() { Value::Null } else { text_probs(words.as_ref(), &p, &mut at[k]) }, Value::Null)]
            }
            Piece::End { finish, prompt, completion, thought, cached, .. } => {
                used.more(k % each == 0, prompt, completion, thought, cached);
                let mut out = vec![chunk(k, String::new(), Value::Null, json!(finish))];
                if last && include_usage {
                    out.push(Event::default().data(json!({"id": id, "object": "text_completion", "created": created, "model": model, "choices": [], "usage": used.json()}).to_string()));
                }
                if last {
                    out.push(Event::default().data("[DONE]"));
                }
                out
            }
            Piece::Fail(m) => vec![Event::default().data(json!({"error": {"message": m, "code": 500}}).to_string()), Event::default().data("[DONE]")],
        },
        first,
        g,
    ))
}

// ------------------------------------------------------------------ Anthropic Messages

fn ev(name: &str, v: Value) -> Event {
    Event::default().event(name).data(v.to_string())
}

/// An Anthropic picture block's source.
fn anthropic_picture(b: &Value, room: &mut u64) -> ApiResult<Bit> {
    let src = &b["source"];
    let url = match src["type"].as_str() {
        Some("base64") => format!("data:{};base64,{}", src["media_type"].as_str().unwrap_or("image/png"), src["data"].as_str().unwrap_or("")),
        Some("url") => src["url"].as_str().unwrap_or("").to_owned(),
        _ => return Err(err(StatusCode::BAD_REQUEST, "image source: base64 or url")),
    };
    picture(&url, room)
}

/// An Anthropic message as the conversation's: the results of calls come first, each a message of its own, then what
/// else it says.
fn anthropic_message(m: &Value, room: &mut u64) -> ApiResult<Vec<ChatMsg>> {
    let mut out = Vec::new();
    let mut me = ChatMsg { role: m["role"].as_str().unwrap_or("user").to_owned(), ..Default::default() };
    let mut said = false;
    match &m["content"] {
        Value::String(s) => {
            me.text = s.clone();
            said = true;
        }
        Value::Array(blocks) => {
            for b in blocks {
                match b["type"].as_str() {
                    Some("tool_result") => {
                        let mut r = ChatMsg { role: "tool".into(), call_id: b["tool_use_id"].as_str().map(str::to_owned), ..Default::default() };
                        match &b["content"] {
                            Value::String(s) => r.text = s.clone(),
                            Value::Array(parts) => {
                                for p in parts {
                                    match p["type"].as_str() {
                                        Some("text") => r.add(Bit::Text(p["text"].as_str().unwrap_or("").to_owned())),
                                        Some("image") => r.add(anthropic_picture(p, room)?),
                                        t => return Err(err(StatusCode::BAD_REQUEST, format!("tool_result content of type {} is not supported", t.unwrap_or("?")))),
                                    }
                                }
                            }
                            _ => {}
                        }
                        out.push(r.whole());
                        continue;
                    }
                    Some("text") => me.add(Bit::Text(b["text"].as_str().unwrap_or("").to_owned())),
                    Some("image") => me.add(anthropic_picture(b, room)?),
                    Some("thinking") => me.reasoning = Some(b["thinking"].as_str().unwrap_or("").to_owned()),
                    Some("redacted_thinking") => {}
                    Some("tool_use") => me.calls.push(Call::new(b["id"].as_str().unwrap_or(""), b["name"].as_str().unwrap_or(""), &Ordered::from(&b["input"]))),
                    Some(t) => return Err(err(StatusCode::BAD_REQUEST, format!("content blocks of type {t} are not supported"))),
                    None => {}
                }
                said = true;
            }
        }
        _ => {}
    }
    if said || out.is_empty() {
        out.push(me.whole());
    }
    Ok(out)
}

/// An Anthropic request's conversation and options.
async fn anthropic_ask(app: &App, body: &Bytes) -> ApiResult<(Value, Vec<ChatMsg>, ChatOpts)> {
    let b = body_json(body)?;
    let wish = wish_of(&b)?;
    let mut msgs = Vec::new();
    let system = match &b["system"] {
        Value::String(s) => s.clone(),
        Value::Array(a) => a.iter().filter_map(|x| x["text"].as_str()).collect::<Vec<_>>().join("\n"),
        _ => String::new(),
    };
    if !system.is_empty() {
        msgs.push(ChatMsg { role: "system".into(), text: system, ..Default::default() });
    }
    // (pictures take their time to decode)
    let (b, said) = tokio::task::spawn_blocking(move || -> ApiResult<_> {
        let (mut said, mut room) = (Vec::new(), ROOM);
        for m in b["messages"].as_array().ok_or_else(|| err(StatusCode::BAD_REQUEST, "messages: a list is required"))? {
            said.extend(anthropic_message(m, &mut room)?);
        }
        Ok((b, said))
    })
    .await
    .map_err(|e| anyhow!("{e}"))??;
    msgs.extend(said);
    let mut o = ChatOpts { wish, ..opts_of(&b, body)? };
    o.asked.n = 1;
    o.tools = tools_of(body, true, &mut o.asked)?;
    // (Anthropic: no thinking unless asked for; a service has its own say in that)
    o.thinking = match b["thinking"]["type"].as_str() {
        Some("enabled" | "adaptive") => Some(true),
        None if app.serving.is_none() || o.effort.is_some() => None,
        _ => Some(false),
    };
    Ok((b, msgs, o))
}

async fn messages(State(app): St, h: HeaderMap, body: Bytes) -> ApiResult<Response> {
    let (b, msgs, o) = anthropic_ask(&app, &body).await?;
    if o.max_tokens.is_none() {
        return Err(err(StatusCode::BAD_REQUEST, "max_tokens: required"));
    }
    let mut g = start(&app, model_of(&h, &b).as_deref(), msgs, None, o).await?;
    let id = format!("msg_{}", short_id());
    let model = g.model.clone();
    let stop_reason = |finish: &str, stop: &Option<String>| match finish {
        _ if stop.is_some() => "stop_sequence",
        "length" => "max_tokens",
        "tool_calls" => "tool_use",
        _ => "end_turn",
    };
    if b["stream"].as_bool() != Some(true) {
        let w = collect(&mut g, true).await?.remove(0);
        let mut content = Vec::new();
        if !w.reasoning.is_empty() {
            content.push(json!({"type": "thinking", "thinking": w.reasoning, "signature": ""}));
        }
        if !w.content.is_empty() || w.calls.is_empty() {
            content.push(json!({"type": "text", "text": w.content}));
        }
        for (id, name, args) in &w.calls {
            // (a call cut short at max_tokens has no whole input)
            content.push(json!({"type": "tool_use", "id": id, "name": name, "input": serde_json::from_str::<Value>(args).unwrap_or_else(|_| json!({}))}));
        }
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
    // (the block open: 0 thinking, 1 text, 2 a call; its index)
    let mut open: Option<(usize, usize)> = None;
    let mut next = 0usize;
    Ok(event_stream(
        move |_, p, _| {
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
                Piece::Probs(_) | Piece::Prompt(_) => {}
                Piece::Reasoning(t) => {
                    let i = to(0, &mut open, &mut next, &mut out);
                    out.push(ev("content_block_delta", json!({"type": "content_block_delta", "index": i, "delta": {"type": "thinking_delta", "thinking": t}})));
                }
                Piece::Content(t) => {
                    let i = to(1, &mut open, &mut next, &mut out);
                    out.push(ev("content_block_delta", json!({"type": "content_block_delta", "index": i, "delta": {"type": "text_delta", "text": t}})));
                }
                Piece::Call(_, id, name) => {
                    if let Some((_, i)) = open.take() {
                        out.push(ev("content_block_stop", json!({"type": "content_block_stop", "index": i})));
                    }
                    let i = next;
                    next += 1;
                    out.push(ev("content_block_start", json!({"type": "content_block_start", "index": i, "content_block": {"type": "tool_use", "id": id, "name": name, "input": {}}})));
                    open = Some((2, i));
                }
                Piece::Args(_, a) => {
                    if let Some((2, i)) = open {
                        out.push(ev("content_block_delta", json!({"type": "content_block_delta", "index": i, "delta": {"type": "input_json_delta", "partial_json": a}})));
                    }
                }
                Piece::End { finish, stop, prompt, completion, cached, .. } => {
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

/// How many tokens a conversation's prompt has.
pub(crate) async fn measure(app: &Arc<App>, model: Option<&str>, msgs: Vec<ChatMsg>, mut o: ChatOpts) -> ApiResult<(Vec<u32>, usize, u32, Arc<Words>)> {
    let (m, _, service) = chat_model(app, model)?;
    if let Some(h) = &service {
        h.fill(&mut o);
    }
    let (w, ctx) = words_of(m).await?;
    let (media, files) = lay(app, &w, &msgs, &o.wish).await?;
    let (ids, ..) = w.prompt(&msgs, &o, &media).map_err(|e| err(StatusCode::BAD_REQUEST, format!("{e:#}")))?;
    let n = ids.len() + sight::more(&media);
    drop(files);
    Ok((ids, n, ctx, w))
}

/// The tokenizer of a model on korat-llm, and its longest sequence.
async fn words_of(m: Chats) -> ApiResult<(Arc<Words>, u32)> {
    match m {
        Chats::Served(e) => Ok((e.words().clone(), e.ctx)),
        Chats::Folder { path, ctx, .. } => Ok((tokio::task::spawn_blocking(move || Words::cached(&path)).await.map_err(|e| anyhow!("{e}"))??, ctx)),
        Chats::File(..) => Err(err(StatusCode::BAD_REQUEST, "a model in one file on the image engine: its tokens are not shown")),
    }
}

/// ... by its name in a request.
pub(crate) async fn words_by(app: &Arc<App>, model: Option<&str>) -> ApiResult<(Arc<Words>, u32)> {
    words_of(chat_model(app, model)?.0).await
}

async fn count_tokens(State(app): St, h: HeaderMap, body: Bytes) -> ApiResult<Json<Value>> {
    let (b, msgs, o) = anthropic_ask(&app, &body).await?;
    let (_, n, ..) = measure(&app, model_of(&h, &b).as_deref(), msgs, o).await?;
    Ok(Json(json!({"input_tokens": n})))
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
async fn image_answer(app: &Arc<App>, h: &HeaderMap, b: &Map<String, Value>, ids_outs: Vec<(String, usize, Arc<crate::jobs::Output>)>) -> ApiResult<Response> {
    let url = b.get("response_format").and_then(Value::as_str) == Some("url");
    let fmt = b.get("output_format").and_then(Value::as_str).unwrap_or("png").to_owned();
    let quality = b.get("output_compression").and_then(Value::as_u64).unwrap_or(90).clamp(1, 100) as u8;
    let root = app.root_path.clone();
    let mut data = Vec::new();
    let mut size = String::new();
    if fmt.starts_with("jp") && ids_outs.iter().any(|o| o.1 > 0) {
        return Err(err(StatusCode::BAD_REQUEST, "output_format jpeg has no transparency, which layers have: png or webp"));
    }
    for (id, k, o) in ids_outs {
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
                    match k {
                        0 => j.output = Some(Arc::new(out)),
                        k => if let Some(f) = j.files.get_mut(k - 1) { *f = Arc::new(out) },
                    }
                }
            }
            let nth = if k > 0 { format!("?index={k}") } else { String::new() };
            data.push(json!({"url": format!("{}/v1/generations/{id}/content{nth}", base_url(h, &root))}));
        } else {
            data.push(json!({"b64_json": base64::engine::general_purpose::STANDARD.encode(&bytes)}));
        }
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

/// Every picture of the jobs whose first ones these are: (the job, which of its pictures, it).
fn recent_ids(app: &App, outs: &[Arc<crate::jobs::Output>]) -> Vec<(String, usize, Arc<crate::jobs::Output>)> {
    let g = app.jobs.lock().unwrap();
    outs.iter()
        .flat_map(|o| {
            let (id, more) = g.iter().find(|(_, j)| j.output.as_ref().is_some_and(|x| Arc::ptr_eq(x, o))).map(|(k, j)| (k.clone(), j.files.clone())).unwrap_or_default();
            std::iter::once(o.clone()).chain(more).enumerate().map(move |(k, o)| (id.clone(), k, o)).collect::<Vec<_>>()
        })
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
        // (a model that only makes pictures larger: the first one)
        (Some(f), _) if crate::instance::family_tasks(f) == ["upscale"] => {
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

/// Files that a body names in a list, or one alone.
fn files_of(v: Option<&Value>) -> Vec<String> {
    match v {
        Some(Value::Array(a)) => a.iter().filter_map(Value::as_str).map(str::to_owned).collect(),
        Some(Value::String(s)) => vec![s.clone()],
        _ => Vec::new(),
    }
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
    let mut b = body_fields(req).await?;
    check_media(&app, &b)?;
    let family = media_family(&app);
    korat_pictures::requests::fields_of_video(family, &mut b);
    let mut r = generate_request(&b)?;
    let seconds = b.get("seconds").and_then(|v| v.as_f64().or_else(|| v.as_str().and_then(|s| s.parse().ok())));
    r.inputs.seconds = seconds.map(|s| s as f32);
    let task = korat_pictures::requests::video(family, &|k| pics_of(b.get(k)), &|k| files_of(b.get(k)), &mut r).map_err(|e| err(StatusCode::BAD_REQUEST, e.to_string()))?;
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
    push_jobs(&app, Some(task), vec![(id.clone(), Work::Generate(r))]);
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
        let mut s = Stopper::new(vec!["END".into()], false);
        assert_eq!(s.push("Hello E"), "Hello ");
        assert_eq!(s.push("N"), "");
        assert_eq!(s.push("D more"), "");
        assert_eq!(s.hit.as_deref(), Some("END"));
        assert_eq!(s.rest(), "");
        let mut s = Stopper::new(vec!["END".into()], false);
        assert_eq!(s.push("Hello E"), "Hello ");
        assert_eq!(s.push("x"), "Ex");
        assert_eq!(s.push(" E"), " ");
        assert_eq!(s.rest(), "E");
        let mut s = Stopper::new(vec!["b".into()], true);
        assert_eq!((s.push("abc"), s.push("d")), ("ab".to_owned(), String::new()));
        let mut s = Stopper::new(vec![], false);
        assert_eq!(s.push("abc"), "abc");
    }

    #[test]
    fn bodies() {
        let b = json!({"max_tokens": 64, "stop": "\n\n", "chat_template_kwargs": {"enable_thinking": false}, "top_k": 5});
        let opts_of = |b: &Value| super::opts_of(b, b.to_string().as_bytes()).ok().unwrap();
        let mut o = opts_of(&b);
        form_of(br#"{"response_format": {"type": "json_schema", "json_schema": {"name": "a", "schema": {"type": "object", "properties": {"z": {}, "a": {}}}}}}"#, &mut o);
        assert_eq!(o.kwargs.last().map(|(k, v)| (k.as_str(), v.dump())), Some(("json_schema", r#"{"type": "object", "properties": {"z": {}, "a": {}}}"#.to_owned())));
        o.kwargs.pop();
        assert_eq!((o.max_tokens, o.thinking, o.top_k, o.stop.as_slice()), (Some(64), Some(false), Some(5), ["\n\n".to_owned()].as_slice()));
        assert!(!o.thinks());
        let effort = |b: Value| opts_of(&b).effort;
        assert_eq!(effort(json!({"reasoning_effort": "Minimal"})), Some(Effort::Low));
        assert_eq!(effort(json!({"chat_template_kwargs": {"reasoning_effort": "none"}})), Some(Effort::Off));
        assert_eq!(effort(json!({"reasoning_effort": "as you like"})), None);
        let m = json!({"messages": [{"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}]});
        let msgs = openai_messages(&m).unwrap();
        assert_eq!((msgs[0].role.as_str(), msgs[0].text.as_str()), ("user", "ab"));
        assert_eq!(size_of(Some(&json!("1024x768"))).unwrap(), Some((1024, 768)));
        assert_eq!(size_of(Some(&json!("auto"))).unwrap(), None);
        let g = generate_request(json!({"prompt": "cat", "size": "512x512", "guidance_scale": 4.0, "negative_prompt": "dog"}).as_object().unwrap()).unwrap();
        assert_eq!((g.width, g.height, g.cfg, g.inputs.prompt.as_str(), g.inputs.negative_prompt.as_str()), (Some(512), Some(512), Some(4.0), "cat", "dog"));
    }
}
