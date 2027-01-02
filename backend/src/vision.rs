//! The vision models: what is where (SAM 3: vision/segment.rs). They are nodes of the graph (graph.rs), and one call of the inference API that
//! builds such a graph:
//!
//!   load-vision     {model, precision} -> the model ("": the first in the vision_models folder that fits its use)
//!   vision-segment  {model, image | video, words, marks, like, merge, score} -> [0] masks; [1] masks as videos; [2] JSON; [3] the
//!                   picture or the video with them on it
//!
//!   POST /v1/vision {"task": "segment", "model", "images": [..] | "video", ...}
//!   GET /v1/vision/{id}/files/{k}; GET /v1/vision/models: the official files and what is in the model folders

use crate::api::{err, room_for, ApiResult};
use crate::film;
use crate::graph::{Ctx, Inputs, Item, Prompt};
use crate::images;
use crate::jobs::{ending, ffmpeg_out, Output};
use crate::models::{self, ModelDirs};
use crate::official::{of, Official};
use crate::state::App;
use anyhow::{anyhow, bail, Result};
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use base64::Engine as _;
use image::RgbaImage;
use serde::Deserialize;
use serde_json::{json, Value};
use std::ffi::OsStr;
use std::path::PathBuf;
use std::sync::Arc;

pub(crate) mod segment;

pub const KIND: &str = "vision_models";

// ------------------------------------------------------------------ the official files

const SEG: &[&str] = &["segment"];
const SAM: &str = "SAM License";

/// The publishers' own files this engine reads, read off their pages on 2026-12-23.
pub const OFFICIAL: &[Official] = &[
    of("SAM 3", "https://huggingface.co/facebook/sam3", 3_439_938_512, SAM, SEG),
    of("SAM 3.1", "https://huggingface.co/Comfy-Org/sam3.1/blob/main/checkpoints/sam3.1_multiplex_fp16.safetensors", 1_745_546_848, SAM, SEG),
];

// ------------------------------------------------------------------ recognising a file

/// A vision model by its tensors' names, those the engine looks for: role, family, kind.
pub fn recognise(keys: &[&str]) -> Option<(&'static str, &'static str, &'static str)> {
    let has = |k: &str| keys.contains(&k);
    // SAM 3 as its authors name it, and as transformers does: whole, or its detector alone
    let own = "detector.backbone.vision_backbone.";
    if has(&format!("{own}trunk.pos_embed")) {
        let newer = has(&format!("{own}interactive_convs.0.conv_1x1.weight"));
        return Some(("vision", if newer { "sam31" } else { "sam3" }, "video"));
    }
    for (p, kind) in [("detector_model.", "video"), ("", "words")] {
        if has(&format!("{p}vision_encoder.backbone.embeddings.position_embeddings")) && has(&format!("{p}detr_decoder.presence_token.weight")) {
            return Some(("vision", "sam3", kind));
        }
    }
    None
}

/// What a model is used for.
fn fits(task: &str, family: &str, kind: &str) -> bool {
    match task {
        "segment" => matches!(family, "sam3" | "sam31"),
        // (a video is followed by the model's tracker, which the detector alone does not have)
        "segment-video" => matches!(family, "sam3" | "sam31") && kind == "video",
        _ => false,
    }
}

fn needs(task: &str) -> &'static str {
    match task {
        "segment-video" => "SAM 3 with its video part",
        _ => "SAM 3",
    }
}

/// The file a loader stands for, for a task (`task` "segment-video": what a video needs).
fn pick(dirs: &ModelDirs, task: &str, m: &VisionModel) -> Result<PathBuf> {
    if let Some(p) = &m.path {
        let i = models::classify(p);
        if i.role != "vision" {
            bail!("{} is not a vision model this engine runs{}", p.display(), if i.what.is_empty() { String::new() } else { format!(" ({})", i.what) });
        }
        if !fits(task, i.family, i.kind) {
            bail!("{} is not for this: it takes {}", p.display(), needs(task));
        }
        return Ok(p.clone());
    }
    let found = dirs.first(KIND, |p| { let i = models::classify(p); i.role == "vision" && fits(task, i.family, i.kind) });
    found.map(|f| f.1).ok_or_else(|| anyhow!("no {} in the vision_models folder", needs(task)))
}

// ------------------------------------------------------------------ what the nodes hand on

/// Load Vision Model (path None: the first that fits).
#[derive(Default)]
pub struct VisionModel {
    pub path: Option<PathBuf>,
    pub precision: Value,
}

fn made(bytes: Vec<u8>, mime: &'static str, w: u32, h: u32) -> Arc<Output> {
    Arc::new(Output { bytes, mime, width: w, height: h, seed: 0, params: json!({}), timings: json!({}) })
}

// ------------------------------------------------------------------ the nodes

/// The inputs a node cannot do without (graph.rs `required`).
pub fn required(ty: &str) -> Option<&'static [(&'static str, &'static str)]> {
    Some(match ty {
        "vision-segment" => &[("model", "a vision model")],
        _ => return None,
    })
}

pub fn title(ty: &str) -> Option<&'static str> {
    Some(match ty {
        "load-vision" => "Load Vision Model",
        "vision-segment" => "Segment",
        _ => return None,
    })
}

/// Runs one of this file's nodes (None: another's).
pub async fn run_node(ctx: &Ctx<'_>, ty: &str, ins: &Inputs<'_>) -> Result<Option<Vec<Vec<Item>>>> {
    Ok(Some(match ty {
        "load-vision" => {
            let dirs = ctx.app.inst().dirs();
            let name = ins.str_("model");
            let path = if name.is_empty() { None } else { Some(dirs.resolve(KIND, &name).ok_or_else(|| anyhow!("{name} is not in the model folders"))?) };
            vec![vec![Item::Vision(Arc::new(VisionModel { path, precision: ins.lit("precision").cloned().unwrap_or(Value::Null) }))]]
        }
        "vision-segment" => segment::run(ctx, ins).await?,
        _ => return Ok(None),
    }))
}

/// The command for a task: the model wired to its node, checked, and its precision.
async fn command(ctx: &Ctx<'_>, ins: &Inputs<'_>, task: &'static str) -> Result<Value> {
    let m = ins.one("model", "a vision model", |i| if let Item::Vision(m) = i { Some(m.clone()) } else { None })?;
    let dirs = ctx.app.inst().dirs();
    let mut p = korat_pictures::precision::Precision::default();
    if let Some(over) = crate::graph::nested_precision(&[&m.precision]) {
        p.overlay(&over)?;
    }
    p.check()?;
    // (reads headers: a .pt of many GB on a slow disk takes its time)
    let path = tokio::task::spawn_blocking(move || pick(&dirs, task, &m)).await??;
    Ok(json!({"cmd": "vision", "task": task.trim_end_matches("-video"), "model": path, "precision": {"vision": p.vision.json()}}))
}

/// The command for a task on the first model that fits, for another node that has to know where something is (its words and pictures are to be filled in).
pub(crate) async fn finder(ctx: &Ctx<'_>, task: &'static str) -> Result<Value> {
    let dirs = ctx.app.inst().dirs();
    let path = tokio::task::spawn_blocking(move || pick(&dirs, task, &VisionModel::default())).await??;
    let p = korat_pictures::precision::Precision::default();
    Ok(json!({"cmd": "vision", "task": task.trim_end_matches("-video"), "model": path, "precision": {"vision": p.vision.json()}}))
}

async fn write_pictures(ctx: &Ctx<'_>, l: &[Arc<RgbaImage>]) -> Result<Vec<Value>> {
    let mut out = Vec::new();
    for im in l {
        let (f, im) = (ctx.file("in.rgba"), im.clone());
        out.push(json!({"path": f, "w": im.width(), "h": im.height()}));
        tokio::task::spawn_blocking(move || images::write_raw(&f, &im)).await??;
    }
    Ok(out)
}

// ------------------------------------------------------------------ the inference API

pub fn routes() -> Router<Arc<App>> {
    Router::new()
        .route("/v1/vision", post(create))
        .route("/v1/vision/models", get(official))
        .route("/v1/vision/{id}/files/{k}", get(crate::studio::file))
        .route("/v1/vision/video", post(keep_video))
        .route("/v1/vision/video/{id}/{frame}", get(video_frame))
}

/// Videos whose frames a client looks at to put marks on them: the last few, by what is in them.
const VIDEOS_KEPT: usize = 2;

fn videos_dir(app: &App) -> PathBuf {
    app.inst().scratch().join("videos")
}

/// A video (its bytes) to look at frame by frame: {"id", "width", "height", "frames", "fps"}.
async fn keep_video(State(app): State<Arc<App>>, body: axum::body::Bytes) -> ApiResult<Json<Value>> {
    let bad = |e: anyhow::Error| err(StatusCode::BAD_REQUEST, format!("{e:#}"));
    let dir = videos_dir(&app);
    let r = async {
        if body.is_empty() {
            bail!("no video");
        }
        let id = format!("{:016x}", body.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ u64::from(*b)).wrapping_mul(0x0000_0100_0000_01B3)));
        tokio::fs::create_dir_all(&dir).await?;
        let to = dir.join(&id);
        if !tokio::fs::try_exists(&to).await.unwrap_or(false) {
            let tmp = dir.join(format!("{id}.{}", uuid::Uuid::new_v4()));
            tokio::fs::write(&tmp, &body).await?;
            tokio::fs::rename(&tmp, &to).await?;
        }
        let c = film::look_at(to.clone()).await;
        if c.is_err() {
            let _ = tokio::fs::remove_file(&to).await;
        }
        let mut old: Vec<(std::time::SystemTime, PathBuf)> = std::fs::read_dir(&dir)?.flatten().filter_map(|e| Some((e.metadata().ok()?.modified().ok()?, e.path()))).filter(|(_, p)| *p != to).collect();
        old.sort();
        for (_, p) in old.iter().rev().skip(VIDEOS_KEPT - 1) {
            let _ = std::fs::remove_file(p);
        }
        let c = c?;
        Ok(json!({"id": id, "width": c.w, "height": c.h, "frames": c.frames, "fps": c.fps}))
    };
    r.await.map(Json).map_err(bad)
}

/// Frame `frame` (from 0) of a video given before, as a PNG.
async fn video_frame(State(app): State<Arc<App>>, axum::extract::Path((id, frame)): axum::extract::Path<(String, u64)>) -> ApiResult<Response> {
    let src = videos_dir(&app).join(&id);
    if id.len() != 16 || !id.bytes().all(|b| b.is_ascii_hexdigit()) || !src.is_file() {
        return Err(err(StatusCode::NOT_FOUND, "no such video"));
    }
    let vf = format!("select=eq(n\\,{frame})");
    let png = ffmpeg_out(&["-v".as_ref(), "error".as_ref(), "-i".as_ref(), src.as_os_str(), "-an".as_ref(), "-vf".as_ref(), OsStr::new(&vf), "-frames:v".as_ref(), "1".as_ref(), "-f".as_ref(), "image2pipe".as_ref(), "-c:v".as_ref(), "png".as_ref(), "pipe:1".as_ref()]).await;
    match png {
        Ok(b) if !b.is_empty() => Ok(([(axum::http::header::CONTENT_TYPE, "image/png")], b).into_response()),
        _ => Err(err(StatusCode::NOT_FOUND, "the video has no such frame")),
    }
}

/// The official files, and the vision models in the model folders.
async fn official(State(app): State<Arc<App>>) -> Json<Value> {
    let dirs = app.inst().dirs();
    let here = tokio::task::spawn_blocking(move || crate::admin::models_json(&dirs, &[KIND.to_owned()], None)).await.unwrap_or(Value::Null);
    let list: Vec<Value> = OFFICIAL.iter().map(|o| json!({"name": o.name, "url": o.url, "bytes": o.bytes, "licence": o.licence, "tasks": o.tasks})).collect();
    let names: Vec<Value> = here[KIND].as_array().into_iter().flatten().map(|m| json!({"name": m["name"], "role": m["role"], "family": m["family_name"], "kind": m["kind"], "format": m["format"], "bytes": m["bytes"]})).collect();
    Json(json!({"object": "list", "data": names, "official": list}))
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub task: String,
    /// a file of the vision_models folder, as listed ("": the first that fits)
    #[serde(default)]
    pub model: String,
    /// base64, optionally as data: URLs
    #[serde(default)]
    pub images: Vec<String>,
    #[serde(default)]
    pub video: Option<String>,
    /// segment: what to find, a phrase or several; objects pointed at: [{"object", "frame", "x", "y" | "box", "keep"}]; the boxes are
    /// examples of what to find; every object's masks joined; the masks drawn on the picture as well
    pub words: Option<Words>,
    #[serde(default)]
    pub marks: Vec<Value>,
    #[serde(default)]
    pub like: bool,
    pub merge: Option<bool>,
    #[serde(default)]
    pub overlay: bool,
    /// segment: the least score of an object
    pub score: Option<f32>,
    /// {"w", "a"}
    pub precision: Option<Value>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default, rename = "async")]
    pub async_: bool,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum Words {
    One(String),
    Many(Vec<String>),
}

/// The graph a request stands for.
pub fn graph_of(r: &Request) -> Result<Prompt> {
    // (a client names files of the folders, not of the machine)
    if !models::by_name(&r.model) {
        bail!("name a model of the vision_models folder, as GET /v1/vision/models lists it");
    }
    let precision = match &r.precision {
        Some(p) if p.get("vision").is_some() => p.clone(),
        Some(p) => json!({"vision": p}),
        None => Value::Null,
    };
    let mut nodes = json!({"m": {"type": "load-vision", "inputs": {"model": r.model, "precision": precision}}});
    let pictures = || -> Result<Value> {
        if r.images.is_empty() {
            bail!("no images");
        }
        Ok(json!({"type": "image", "inputs": {"data": r.images}}))
    };
    let video = || -> Result<Value> { Ok(json!({"type": "media", "inputs": {"data": r.video.as_deref().ok_or_else(|| anyhow!("no video"))?}})) };
    let mut outputs: Vec<Value> = Vec::new();
    match r.task.as_str() {
        "segment" => {
            if r.video.is_some() && !r.images.is_empty() {
                bail!("give images or a video, not both");
            }
            let film = r.video.is_some();
            nodes["v"] = if film { video()? } else { pictures()? };
            let source = if film { "video" } else { "image" };
            let words = match &r.words {
                Some(Words::One(w)) => w.clone(),
                Some(Words::Many(l)) => l.join("\n"),
                None => String::new(),
            };
            segment::check(&words, &json!(r.marks), r.like)?;
            nodes["s"] = json!({"type": "vision-segment", "inputs": {"model": ["m", 0], source: ["v", 0], "words": words, "marks": r.marks, "like": r.like, "merge": r.merge.unwrap_or(true), "score": r.score.unwrap_or(0.5)}});
            outputs.extend([json!(["s", film as u8]), json!(["s", 2])]);
            if r.overlay {
                outputs.push(json!(["s", 3]));
            }
        }
        t => bail!("unknown task {t:?}: segment"),
    }
    Ok(serde_json::from_value(json!({"nodes": nodes, "outputs": outputs}))?)
}

async fn create(State(app): State<Arc<App>>, Json(body): Json<Value>) -> ApiResult<Response> {
    let bad = |e: anyhow::Error| err(StatusCode::BAD_REQUEST, format!("{e:#}"));
    let r: Request = serde_json::from_value(body).map_err(|e| bad(e.into()))?;
    let p = graph_of(&r).map_err(bad)?;
    room_for(&app, 1)?;
    let (id, mut rx) = app.new_job("vision");
    app.queue.push(vec![(id.clone(), crate::queue::Work::Graph(p))]);
    if r.async_ {
        return Ok((StatusCode::ACCEPTED, Json(json!({"id": id, "object": "vision", "status": "queued"}))).into_response());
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

/// A finished job: what was found, its files (their bytes only with `whole`; else by their number at /files/{k}).
pub fn result(app: &App, id: &str, whole: bool) -> Value {
    let g = app.jobs.lock().unwrap();
    let Some(j) = g.get(id) else { return json!({"id": id, "object": "vision", "status": "gone"}) };
    let mut out = json!({"id": id, "object": "vision", "status": j.status});
    let (mut data, mut told) = (Vec::new(), Vec::new());
    for ev in j.events.iter().filter(|e| e["event"] == "output") {
        if let Some(v) = ev["text"].as_str().and_then(|t| serde_json::from_str::<Value>(t).ok()) {
            // (a picture after the other)
            told.push(v);
        } else if let Some((k, o)) = ev["file"].as_u64().and_then(|k| Some((k, j.files.get(k as usize)?))) {
            let mut f = json!({"file": k, "mime_type": o.mime, "ext": ending(o.mime), "bytes": o.bytes.len()});
            if o.width > 0 {
                f["width"] = json!(o.width);
                f["height"] = json!(o.height);
            }
            if !o.params["fps"].is_null() {
                f["fps"] = o.params["fps"].clone();
            }
            if whole {
                f["b64_json"] = json!(base64::engine::general_purpose::STANDARD.encode(&o.bytes));
            }
            data.push(f);
        }
    }
    if !data.is_empty() {
        out["data"] = json!(data);
    }
    if !told.is_empty() {
        out["found"] = json!(told);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn official_names_are_recognised() {
        assert_eq!(recognise(&["blocks.0.weight"]), None);
        let own = ["detector.backbone.vision_backbone.trunk.pos_embed", "detector.backbone.vision_backbone.interactive_convs.0.conv_1x1.weight"];
        assert_eq!(recognise(&own), Some(("vision", "sam31", "video")));
        assert_eq!(recognise(&own[..1]), Some(("vision", "sam3", "video")));
        let hf = ["detector_model.vision_encoder.backbone.embeddings.position_embeddings", "detector_model.detr_decoder.presence_token.weight"];
        assert_eq!(recognise(&hf), Some(("vision", "sam3", "video")));
        assert_eq!(recognise(&hf.map(|k| k.strip_prefix("detector_model.").unwrap())), Some(("vision", "sam3", "words")));
    }

    #[test]
    fn a_request_is_a_graph() {
        let r = |v: Value| serde_json::from_value::<Request>(v).map_err(anyhow::Error::from).and_then(|r| graph_of(&r));
        let p = r(json!({"task": "segment", "images": ["AA=="], "words": "cat", "precision": {"w": "int8"}})).unwrap();
        assert_eq!(p.nodes["m"].inputs["precision"], json!({"vision": {"w": "int8"}}));
        let p = r(json!({"task": "segment", "images": ["AA=="], "words": ["a cat", "dog"], "overlay": true})).unwrap();
        assert_eq!((p.nodes["s"].inputs["words"].as_str(), p.outputs.iter().map(|o| o.1).collect::<Vec<_>>()), (Some("a cat\ndog"), vec![0, 2, 3]));
        let p = r(json!({"task": "segment", "video": "AA==", "marks": [{"x": 0.5, "y": 0.5}], "merge": false})).unwrap();
        assert_eq!((p.nodes["s"].inputs["merge"].as_bool(), p.outputs[0].1), (Some(false), 1));
        for (v, why) in [
            (json!({"task": "segment", "words": "cat"}), "no images"),
            (json!({"task": "dance"}), "unknown task"),
            (json!({"task": "segment", "images": ["AA=="], "words": "cat", "model": "/etc/passwd"}), "vision_models folder"),
            (json!({"task": "segment", "imagse": []}), "imagse"),
            (json!({"task": "segment", "images": ["AA=="]}), "what to look for"),
            (json!({"task": "segment", "images": ["AA=="], "video": "AA==", "words": "cat"}), "not both"),
            (json!({"task": "segment", "images": ["AA=="], "marks": [{"x": 2, "y": 0}]}), "0 to 1"),
        ] {
            let e = format!("{:#}", r(v).unwrap_err());
            assert!(e.contains(why), "{e}");
        }
    }

    /// The folders: ours and ComfyUI's; a loader's default fits its use.
    #[test]
    fn models_are_found_and_picked() {
        let d = std::env::temp_dir().join(format!("korat-vision-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        let put = |rel: &str, keys: &[&str]| {
            let mut h = serde_json::Map::new();
            for k in keys {
                h.insert(k.to_string(), json!({"dtype": "F16", "shape": [2, 2], "data_offsets": [0, 0]}));
            }
            let text = Value::Object(h).to_string();
            let p = d.join("models").join(rel);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(&p, [&(text.len() as u64).to_le_bytes()[..], text.as_bytes()].concat()).unwrap();
            p
        };
        let trunk = "detector.backbone.vision_backbone.trunk.pos_embed";
        let newer = put("vision_models/sam3.1.safetensors", &[trunk, "detector.backbone.vision_backbone.interactive_convs.0.conv_1x1.weight"]);
        let older = put("vision_models/sam3.safetensors", &[trunk]);
        let alone = put("vision_models/a_words.safetensors", &["vision_encoder.backbone.embeddings.position_embeddings", "detr_decoder.presence_token.weight"]);
        let dirs = ModelDirs::under(&d);
        let m = |path: Option<&PathBuf>| VisionModel { path: path.cloned(), precision: Value::Null };
        assert_eq!(pick(&dirs, "segment", &m(None)).unwrap(), alone);
        assert_eq!(pick(&dirs, "segment-video", &m(None)).unwrap(), newer, "the newer one goes first");
        for f in [&older, &newer] {
            assert!(pick(&dirs, "segment", &m(Some(f))).is_ok() && pick(&dirs, "segment-video", &m(Some(f))).is_ok());
        }
        assert!(pick(&dirs, "segment-video", &m(Some(&alone))).unwrap_err().to_string().contains("with its video part"));
        assert_eq!(dirs.resolve("vision_models", "sam3.safetensors"), Some(older));
        assert_eq!(models::catalog(&dirs).iter().filter(|e| e.info.role == "vision").count(), 3);
        assert!(crate::admin::models_json(&dirs, &[KIND.to_owned()], None)[KIND].as_array().unwrap().iter().any(|e| e["family_name"] == "SAM 3.1" && e["kind"] == "video"));
        let empty = ModelDirs::under(&d.join("none"));
        assert!(pick(&empty, "segment", &m(None)).unwrap_err().to_string().contains("no SAM 3 in the vision_models folder"));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn official_files_are_whole() {
        let mut seen = std::collections::HashSet::new();
        for o in OFFICIAL {
            assert!(seen.insert(o.url) && o.url.starts_with("https://") && o.bytes > 1 << 20 && !o.licence.is_empty() && !o.tasks.is_empty(), "{}", o.name);
        }
    }
}
