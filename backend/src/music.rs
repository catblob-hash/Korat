//! Music from text: songs with their score by YuE2 (song.rs), songs whose sound comes while they are written by ACE-Music V1 Flash (ace_flash.rs). What stands around a model is here; what one model does is in a file of its own, which gives `recognise`,
//! `can` and `make`. Nodes of the graph (graph.rs), and one call of the inference API that builds such a graph:
//!
//!   load-music  {model, vae, loras, precision} -> the model ("": the first there is, its parts the first that fit)
//!   make-sound  {model, text, lyrics, seconds, seed, takes, steps, guidance; task, source, start, more; what else the model takes stands in its file}
//!               -> [0] a WAV a take; [1] the score each was sung from; [2] ACE-Music: the plan each was made after
//!
//!   POST /v1/audio/generations {"model", "prompt", "lyrics", "seconds", ...}; GET /v1/audio/generations/{id}/files/{k};
//!   GET /v1/audio/generations/models: the official files and what is in the model folders

use crate::api::{err, room_for, ApiResult};
use crate::graph::{Ctx, Inputs, Item, Prompt};
use crate::jobs::Output;
use crate::models::{self, ModelDirs};
use crate::official::{of, Official};
use crate::pcm;
use crate::state::App;
use anyhow::{anyhow, bail, Result};
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use base64::Engine as _;
use serde::Deserialize;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub const KIND: &str = "music_models";
pub(crate) const MOST_TAKES: u64 = 16;

const MUSIC: &[&str] = &["music"];
const PART: &[&str] = &["part"];
const YUE: &str = "CC BY-NC 4.0 (not for commercial use)";
const FLASH: &str = "ACE Music v1 Flash Community License (commercial use free up to USD 500,000 a year; a product for making music needs its own licence)";
const YUE_SA: &str = "CC BY-NC-SA 4.0 (not for commercial use)";

/// The publishers' own files this engine reads, read off their pages on 2026-12-24.
pub const OFFICIAL: &[Official] = &[
    of("YuE2-3B (needs YuE2-Vae)", "https://huggingface.co/m-a-p/YuE2-3B", 7_261_441_640, YUE, MUSIC),
    of("YuE2's decoder and encoder", "https://huggingface.co/m-a-p/YuE2-Vae", 530_512_720, YUE, PART),
    of("YuE2-3B for ComfyUI, with its decoder; int8: 4.0 GB", "https://huggingface.co/Comfy-Org/YuE2/blob/main/checkpoints/yue2_3b_bf16.safetensors", 7_799_983_228, YUE, MUSIC),
    of("SheetSage2 for covers, in one file", "https://huggingface.co/Comfy-Org/YuE2/blob/main/audio_encoders/sheetsage2_bf16.safetensors", 1_386_868_122, YUE, PART),
    of("SheetSage2 for covers, as published (needs MERT-v2-FullSong)", "https://huggingface.co/m-a-p/SheetSage2", 228_738_564, YUE, PART),
    of("MERT-v2-FullSong", "https://huggingface.co/m-a-p/MERT-v2-FullSong", 2_529_812_848, YUE, PART),
    of("YuE2 RS FTW 4.6B v2, a grown YuE2 (goldhub)", "https://huggingface.co/goldhub/YuE2-RS-FTW-4.6B_v2", 9_274_907_648, YUE_SA, MUSIC),
    of("YuE2-VAE-RS x3, a grown decoder (goldhub)", "https://huggingface.co/goldhub/YuE2-VAE-RS-x3", 803_071_384, YUE, PART),
    // ACE-Music V1 Flash: what a song needs of the folder is lm (or a smaller one of its kind), dit and decoder; the drafter is 3.1 GB more. Read on 2026-12-25
    of("ACE-Music V1 Flash", "https://huggingface.co/ACE-Music/ACE-Music-V1-Flash", 10_554_616_846, FLASH, MUSIC),
    of("ACE-Music V1 Flash for ComfyUI, one int8 file", "https://huggingface.co/Comfy-Org/ACE-Music-V1-Flash", 6_916_029_163, FLASH, MUSIC),
    of("What makes ACE-Music's latent of a recording (mcnameface)", "https://huggingface.co/mcnameface/ACE-Music-v1-Flash-MS2-Latent-Encoder", 163_538_001, FLASH, PART),
    of("What reads ACE-Music's tokens from a recording (HoppouAI)", "https://huggingface.co/HoppouAI/ACE-Music-v1-Flash-LM-Audio-Tokenizer", 284_766_062, FLASH, PART),
    of("What reads YuE2's codes from a recording (Mothersuperior; needs MERT-v2-FullSong)", "https://huggingface.co/Mothersuperior/yue2-mothersuperior-realaudio-tokenizer-v4", 171_278_808, YUE, PART),
];

/// A model that makes music, or a part of one, by its tensors' names and shapes (none known: a PyTorch file): role, family, kind.
pub fn recognise(keys: &[&str], shape: &dyn Fn(&str) -> Vec<u64>) -> Option<(&'static str, &'static str, &'static str)> {
    crate::ace_flash::recognise(keys, shape).or_else(|| crate::song::recognise(keys, shape))
}

/// What a model makes and takes, in a listing: for the nodes, which show that and nothing else.
pub fn can(path: &Path, i: &models::Info) -> Value {
    match i.family {
        crate::song::YUE2 => crate::song::can(path),
        crate::ace_flash::FAMILY => crate::ace_flash::can(),
        _ => Value::Null,
    }
}

// ------------------------------------------------------------------ a model's files

/// Load Music Model (a part left None: the first that fits).
pub struct MusicModel {
    pub path: Option<PathBuf>,
    pub vae: Option<PathBuf>,
    /// with their strengths
    pub loras: Vec<(PathBuf, f32)>,
    pub precision: Value,
}

fn kinds_of(role: &str) -> &'static [&'static str] {
    match role {
        "music" => &[KIND, "checkpoints", "diffusion_models"],
        "music_vae" => &[KIND, "vae"],
        "music_ear" => &[KIND, "audio_encoders", "checkpoints"],
        _ => &[KIND, "vae", "checkpoints"],
    }
}

/// A model file by its name in the folders a role's files lie in; its own folder's name does too.
pub(crate) fn named(dirs: &ModelDirs, role: &str, name: &str) -> Result<Option<PathBuf>> {
    if name.is_empty() {
        return Ok(None);
    }
    let inside = ["", "/model.safetensors", "/model.safetensors.index.json", "/dit/weights.safetensors"];
    let found = kinds_of(role).iter().flat_map(|k| inside.iter().map(move |i| (k, i))).find_map(|(k, i)| dirs.resolve(k, &format!("{name}{i}")));
    found.map(Some).ok_or_else(|| anyhow!("{name} is not in the model folders"))
}

/// The first file of a role and family; of several the one that lies nearest to `by`.
pub(crate) fn first(dirs: &ModelDirs, role: &str, family: &str, by: &Path) -> Option<PathBuf> {
    first_that(dirs, role, by, &|i| i.role == role && (family.is_empty() || i.family == family))
}
pub(crate) fn first_that(dirs: &ModelDirs, role: &str, by: &Path, fits: &dyn Fn(&models::Info) -> bool) -> Option<PathBuf> {
    let near = |p: &Path| p.components().zip(by.components()).take_while(|(a, b)| a == b).count();
    let mut best: Option<(usize, PathBuf)> = None;
    for p in kinds_of(role).iter().flat_map(|k| dirs.entries(k)).map(|(_, d, n)| d.join(n)) {
        let i = models::classify(&p);
        if fits(&i) && best.as_ref().is_none_or(|b| near(&p) > b.0) {
            best = Some((near(&p), p));
        }
    }
    best.map(|b| b.1)
}

/// The model's file: the one named, else the first there is.
pub(crate) fn chosen(dirs: &ModelDirs, path: Option<&Path>) -> Result<(PathBuf, models::Info)> {
    let model = match path {
        Some(p) => p.to_owned(),
        None => first(dirs, "music", "", Path::new("")).ok_or_else(|| anyhow!("no model for music (YuE2, ACE-Music V1 Flash) in the {KIND} folder"))?,
    };
    let i = models::classify(&model);
    if i.role != "music" {
        bail!("{} is not a model for music this engine runs (YuE2, ACE-Music V1 Flash){}", model.display(), if i.what.is_empty() { String::new() } else { format!(" ({})", i.what) });
    }
    Ok((model, i))
}

// ------------------------------------------------------------------ sounds

/// Two channels, one after the other.
pub(crate) type Planes = [Vec<f32>; 2];

/// A sound as it was recorded: its rate, its channels (two at most).
pub(crate) async fn recorded(ctx: &Ctx<'_>, it: &Item, what: &str) -> Result<(u32, Vec<Vec<f32>>)> {
    const MOST: usize = 3600;
    let (mut x, mut of) = (vec![Vec::new(); 2], (0, 0));
    crate::media::sound(&crate::speech::given(ctx, it, what).await?.0, what, MOST, |b, ch, rate| {
        of = (ch, rate);
        for (c, x) in x.iter_mut().enumerate().take(ch) {
            x.extend(b.iter().skip(c).step_by(ch));
        }
        if x[0].len() > MOST * rate as usize {
            bail!("{what} is longer than {MOST} seconds");
        }
        Ok(())
    })
    .await?;
    x.truncate(of.0.clamp(1, 2));
    if x[0].is_empty() {
        bail!("{what} has no sound");
    }
    let n = x[0].len();
    x.iter_mut().for_each(|c| c.resize(n, 0.0));
    Ok((of.1, x))
}

/// A sound some node or client gave as the models read it: its first two channels (one: twice), at `rate`, within +-1 where `clamp`.
pub(crate) async fn stereo(ctx: &Ctx<'_>, it: &Item, what: &str, most: usize, rate: u32, clamp: bool) -> Result<Planes> {
    let (mut x, mut of) = (Planes::default(), (0, 0));
    crate::media::sound(&crate::speech::given(ctx, it, what).await?.0, what, most, |b, ch, rate| {
        of = (ch, rate);
        for (c, x) in x.iter_mut().enumerate().take(ch) {
            x.extend(b.iter().skip(c).step_by(ch));
        }
        if x[0].len() > most * rate as usize {
            bail!("{what} is longer than {most} seconds");
        }
        Ok(())
    })
    .await?;
    let ((ch, from), what) = (of, what.to_owned());
    tokio::task::spawn_blocking(move || -> Result<Planes> {
        let mut one = |c: usize| {
            let v = std::mem::take(&mut x[c]);
            let mut v = pcm::resample_kept(&v, from, rate);
            if clamp {
                v.iter_mut().for_each(|s| *s = s.clamp(-1.0, 1.0));
            }
            v
        };
        let left = one(0);
        if left.is_empty() {
            bail!("nothing is to be heard in {what}");
        }
        Ok([left.clone(), if ch > 1 { one(1) } else { left }])
    })
    .await?
}

// ------------------------------------------------------------------ the nodes

pub fn required(ty: &str) -> Option<&'static [(&'static str, &'static str)]> {
    (ty == "make-sound").then_some(&[("model", "a music model")])
}

pub fn title(ty: &str) -> Option<&'static str> {
    Some(match ty {
        "load-music" => "Load Music Model",
        "make-sound" => "Generate Music",
        _ => return None,
    })
}

/// Runs one of this file's nodes (None: another's).
pub async fn run_node(ctx: &Ctx<'_>, ty: &str, ins: &Inputs<'_>) -> Result<Option<Vec<Vec<Item>>>> {
    Ok(Some(match ty {
        "load-music" => {
            let dirs = ctx.app.inst().dirs();
            let m = MusicModel {
                path: named(&dirs, "music", &ins.str_("model"))?,
                vae: named(&dirs, "music_vae", &ins.str_("vae"))?,
                loras: loras(&dirs, ins)?,
                precision: ins.lit("precision").cloned().unwrap_or(Value::Null),
            };
            vec![vec![Item::Music(Arc::new(m))]]
        }
        "make-sound" => make(ctx, ins).await?,
        _ => return Ok(None),
    }))
}

/// The LoRAs of a loader: [{"name", "strength"}], files of the loras folder.
fn loras(dirs: &ModelDirs, ins: &Inputs<'_>) -> Result<Vec<(PathBuf, f32)>> {
    let mut out = Vec::new();
    for l in ins.lit("loras").and_then(Value::as_array).into_iter().flatten() {
        let (name, s) = (l["name"].as_str().or(l["lora"].as_str()).unwrap_or(""), l["strength"].as_f64().unwrap_or(1.0));
        if name.is_empty() || s == 0.0 {
            continue;
        }
        let p = ["loras", KIND].iter().find_map(|k| dirs.resolve(k, name)).ok_or_else(|| anyhow!("LoRA {name} is not in the model folders"))?;
        out.push((p, s as f32));
    }
    Ok(out)
}

async fn make(ctx: &Ctx<'_>, ins: &Inputs<'_>) -> Result<Vec<Vec<Item>>> {
    let m = ins.one("model", "a music model", |i| if let Item::Music(m) = i { Some(m.clone()) } else { None })?;
    let (model, i) = chosen(&ctx.app.inst().dirs(), m.path.as_deref())?;
    match i.family {
        crate::song::YUE2 => crate::song::make(ctx, ins, &m, &model, false).await,
        crate::ace_flash::FAMILY => crate::ace_flash::make(ctx, ins, &m, &model, false).await,
        f => bail!("internal: nothing makes music with {f}"),
    }
}

// ------------------------------------------------------------------ the inference API

pub fn routes() -> Router<Arc<App>> {
    Router::new()
        .route("/v1/audio/generations", post(create))
        .route("/v1/audio/generations/models", get(official))
        .route("/v1/audio/generations/{id}/files/{k}", get(crate::studio::file))
        .merge(crate::song::routes())
}

/// The official files, and what is in the model folders.
async fn official(State(app): State<Arc<App>>) -> Json<Value> {
    let dirs = app.inst().dirs();
    let here = tokio::task::spawn_blocking(move || crate::admin::models_json(&dirs, &[KIND.to_owned()], None)).await.unwrap_or(Value::Null);
    let list: Vec<Value> = OFFICIAL.iter().map(|o| json!({"name": o.name, "url": o.url, "bytes": o.bytes, "licence": o.licence, "tasks": o.tasks})).collect();
    let names: Vec<Value> = here[KIND]
        .as_array()
        .into_iter()
        .flatten()
        .map(|m| json!({"name": m["name"], "folder": m["folder"], "role": m["role"], "family": m["family_name"], "kind": m["kind"], "format": m["format"], "bytes": m["bytes"], "can": m["can"]}))
        .collect();
    Json(json!({"object": "list", "data": names, "official": list}))
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    /// files of the model folders as listed ("": the first that fit)
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub vae: String,
    #[serde(default)]
    pub prompt: String,
    /// at most so long: the song ends where the model ends it
    pub seconds: Option<f64>,
    /// the words to sing, with its marks ([Verse], [Chorus] ..; none: music without a voice)
    #[serde(default)]
    pub lyrics: String,
    /// YuE2: whether it writes a score first, full (with chords) | melody | off; the score to sing ("": its own); LoRAs [{"name", "strength"}]; how close it keeps to the words
    /// (`guidance`: to the style); midpoint | ab2 | heun | euler; how the codes and (score_..) the score are drawn; a hum for a LoRA that hears one, where it begins, how
    /// strongly it counts
    #[serde(default)]
    pub mode: String,
    #[serde(default)]
    pub score: String,
    #[serde(default)]
    pub loras: Vec<Value>,
    pub lyrics_guidance: Option<f64>,
    #[serde(default)]
    pub solver: String,
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub top_k: Option<u32>,
    pub repetition: Option<f64>,
    pub score_temperature: Option<f64>,
    pub score_top_p: Option<f64>,
    pub score_top_k: Option<u32>,
    pub score_repetition: Option<f64>,
    pub hum: Option<String>,
    /// ACE-Music: what is known of the song (else its planner says it); rounds of the planner's middle layers (1 to 3); whether its drafter guesses ahead
    pub bpm: Option<f64>,
    #[serde(default)]
    pub key: String,
    #[serde(default)]
    pub time_signature: String,
    #[serde(default)]
    pub language: String,
    pub rounds: Option<u32>,
    pub drafter: Option<bool>,
    /// ... the song brought to -16 LUFS with a soft limit, as its makers' program does (true); the first sound sooner (false)
    pub master: Option<bool>,
    pub sooner: Option<bool>,
    pub hum_at: Option<f64>,
    pub hum_guidance: Option<f64>,
    /// text | cover | continue | render (a recording sung anew); all but the first with a source (base64, or a data: URL)
    #[serde(default)]
    pub task: String,
    pub source: Option<String>,
    /// continue: from this second of the source on (none: its end); how many more
    pub start: Option<f64>,
    pub more: Option<f64>,
    pub steps: Option<u32>,
    pub guidance: Option<f64>,
    /// (missing: a random one, told with each file)
    pub seed: Option<u64>,
    /// so many, their seeds one after the other
    pub n: Option<u32>,
    /// flac | wav | mp3 | opus | aac | pcm
    pub response_format: Option<String>,
    /// {"dit": {"w", "a"}, "planner": ..}: the half that sounds, the half that writes
    pub precision: Option<Value>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default, rename = "async")]
    pub async_: bool,
}

/// The graph a request stands for.
pub fn graph_of(r: &Request) -> Result<Prompt> {
    for n in [&r.model, &r.vae].into_iter().chain(r.loras.iter().filter_map(|l| if let Value::String(s) = &l["name"] { Some(s) } else { None })) {
        // (a client names files of the folders, not of the machine)
        if !models::by_name(n) {
            bail!("name a model of the model folders, as GET /v1/audio/generations/models lists it");
        }
    }
    if r.prompt.trim().is_empty() && r.lyrics.trim().is_empty() {
        bail!("no prompt: write what is to be heard");
    }
    if r.n.is_some_and(|n| n == 0 || u64::from(n) > MOST_TAKES) {
        bail!("n is 1 to {MOST_TAKES}");
    }
    let format = r.response_format.as_deref().unwrap_or("flac");
    if !crate::speech::known_format(format) {
        bail!("unknown response_format {format:?}: flac, wav, mp3, opus, aac or pcm");
    }
    let from = !matches!(r.task.as_str(), "" | "text");
    if from != r.source.is_some() {
        bail!("{}", if from { format!("the task {} takes a source: a sound as base64", r.task) } else { "a source goes with a task: cover, continue or render".into() });
    }
    let seed = r.seed.unwrap_or_else(|| u64::from(rand::random::<u32>()));
    let mut of = json!({"model": ["m", 0], "text": r.prompt, "seed": seed});
    for (k, v) in [
        ("lyrics", json!(r.lyrics)), ("task", json!(r.task)), ("seconds", json!(r.seconds)), ("start", json!(r.start)), ("more", json!(r.more)), ("steps", json!(r.steps)), ("guidance", json!(r.guidance)), ("takes", json!(r.n)),
        ("mode", json!(r.mode)), ("score", json!(r.score)), ("lyrics_guidance", json!(r.lyrics_guidance)), ("solver", json!(r.solver)), ("temperature", json!(r.temperature)), ("top_p", json!(r.top_p)), ("top_k", json!(r.top_k)),
        ("repetition", json!(r.repetition)), ("score_temperature", json!(r.score_temperature)), ("score_top_p", json!(r.score_top_p)), ("score_top_k", json!(r.score_top_k)), ("score_repetition", json!(r.score_repetition)),
        ("hum_at", json!(r.hum_at)), ("bpm", json!(r.bpm)), ("key", json!(r.key)), ("meter", json!(r.time_signature)), ("language", json!(r.language)), ("rounds", json!(r.rounds)), ("drafter", json!(r.drafter)), ("master", json!(r.master)), ("sooner", json!(r.sooner)), ("stream", json!(r.stream.then_some(1))), ("hum_guidance", json!(r.hum_guidance)),
    ] {
        if !(v.is_null() || v == "") {
            of[k] = v;
        }
    }
    let mut nodes = json!({
        "m": {"type": "load-music", "inputs": {"model": r.model, "vae": r.vae, "precision": r.precision, "loras": r.loras}},
        "f": {"type": "sound-file", "inputs": {"sound": ["s", 0], "format": format}},
    });
    if let Some(a) = &r.source {
        nodes["v"] = json!({"type": "media", "inputs": {"data": a}});
        of["source"] = json!(["v", 0]);
    }
    if let Some(a) = &r.hum {
        nodes["hum"] = json!({"type": "media", "inputs": {"data": a}});
        of["hum"] = json!(["hum", 0]);
    }
    nodes["s"] = json!({"type": "make-sound", "inputs": of});
    Ok(serde_json::from_value(json!({"nodes": nodes, "outputs": [["f", 0]]}))?)
}

async fn create(State(app): State<Arc<App>>, Json(body): Json<Value>) -> ApiResult<Response> {
    let bad = |e: anyhow::Error| err(StatusCode::BAD_REQUEST, format!("{e:#}"));
    let r: Request = serde_json::from_value(body).map_err(|e| bad(e.into()))?;
    let p = graph_of(&r).map_err(bad)?;
    room_for(&app, 1)?;
    let (id, mut rx) = app.new_job("music");
    app.queue.push(vec![(id.clone(), crate::queue::Work::Graph(p))]);
    if r.async_ {
        return Ok((StatusCode::ACCEPTED, Json(json!({"id": id, "object": "audio.generation", "status": "queued"}))).into_response());
    }
    if r.stream {
        return Ok(crate::api::sse_for(&app, &id).into_response());
    }
    loop {
        match rx.recv().await {
            Ok(ev) => match ev["event"].as_str() {
                Some("done") => return Ok(Json(result(&app, &id, true)).into_response()),
                Some("error") => return Err(err(StatusCode::INTERNAL_SERVER_ERROR, ev["message"].as_str().unwrap_or("error"))),
                Some("cancelled") => return Err(err(StatusCode::CONFLICT, "cancelled")),
                _ => {}
            },
            Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
            Err(_) => return Err(err(StatusCode::INTERNAL_SERVER_ERROR, "job vanished")),
        }
    }
}

/// A finished job: its files (their bytes only with `whole`; else by their number at /files/{k}).
pub fn result(app: &App, id: &str, whole: bool) -> Value {
    let g = app.jobs.lock().unwrap();
    let Some(j) = g.get(id) else { return json!({"id": id, "object": "audio.generation", "status": "gone"}) };
    let file = |(k, o): (usize, &Arc<Output>)| {
        let mut f = json!({"file": k, "mime_type": o.mime, "ext": crate::jobs::ending(o.mime), "bytes": o.bytes.len(), "seed": o.params["seed"], "seconds": o.params["seconds"], "sample_rate": o.params["sample_rate"], "channels": o.params["channels"],
            "song": o.params["song"]});
        if whole {
            f["b64_json"] = json!(base64::engine::general_purpose::STANDARD.encode(&o.bytes));
        }
        f
    };
    json!({"id": id, "object": "audio.generation", "status": j.status, "data": j.files.iter().enumerate().map(file).collect::<Vec<_>>()})
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_request_is_a_graph() {
        let g = |v: Value| graph_of(&serde_json::from_value::<Request>(v).unwrap()).map(|p| json!({"nodes": p.nodes.iter().map(|(k, n)| (k.clone(), json!({"type": n.ty, "inputs": n.inputs}))).collect::<serde_json::Map<_, _>>()}));
        let p = g(json!({"prompt": "jazz", "lyrics": "[Verse]\nla", "seed": 7, "n": 2, "mode": "melody", "score_top_k": 9, "loras": [{"name": "a.safetensors", "strength": 0.5}]})).unwrap();
        let (s, m) = (&p["nodes"]["s"]["inputs"], &p["nodes"]["m"]["inputs"]);
        assert_eq!((&s["text"], &s["seed"], &s["takes"], &s["mode"], &s["score_top_k"], &s["steps"]), (&json!("jazz"), &json!(7), &json!(2), &json!("melody"), &json!(9), &Value::Null));
        assert_eq!((&m["loras"][0]["strength"], &p["nodes"]["f"]["inputs"]["format"]), (&json!(0.5), &json!("flac")));
        let p = g(json!({"task": "continue", "source": "AAAA", "prompt": "on", "start": 3.5, "response_format": "wav"})).unwrap();
        assert_eq!((&p["nodes"]["s"]["inputs"]["source"], &p["nodes"]["s"]["inputs"]["start"], &p["nodes"]["v"]["type"]), (&json!(["v", 0]), &json!(3.5), &json!("media")));
        for bad in [json!({}), json!({"prompt": "a", "task": "cover"}), json!({"prompt": "a", "source": "AAAA"}), json!({"prompt": "a", "n": 17}), json!({"prompt": "a", "response_format": "ogg"}), json!({"prompt": "a", "model": "/etc/passwd"})] {
            assert!(g(bad.clone()).is_err(), "{bad}");
        }
        assert!(serde_json::from_value::<Request>(json!({"prompt": "a", "tempo": 90})).is_err());
    }
}
