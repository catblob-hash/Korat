//! A generation request: validated against its model set's task, completed with defaults, turned into an engine job
//! (tokens, sized reference images / maps), run, and its output encoded (PNG with the parameters, or MP4).

use crate::instance::{self, Mode};
use crate::engine::Engine;
use crate::images;
use crate::accel::Accel;
use crate::precision::Precision;
use crate::state::Active;
use anyhow::{anyhow, bail, Context, Result};
use base64::Engine as _;
use image::RgbaImage;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct LayoutBox {
    pub label: String, // object | character | text
    pub caption: String,
    pub text: String,    // rendered text (label "text")
    pub palette: String, // optional colours, e.g. "#1d3557, #f1faee"
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
}

/// Task inputs. Images: base64 (optionally as a data: URL) of any common format.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct Inputs {
    pub prompt: String,
    pub negative_prompt: String,
    pub images: Vec<String>,
    pub color_map: Option<String>,
    pub depth_map: Option<String>,
    pub layout: Vec<LayoutBox>,
    pub layout_meta: String,
    pub seconds: Option<f32>,
    /// img2img / inpainting start image (resized to the output size)
    pub init_image: Option<String>,
    /// inpainting mask: white = regenerate, black = keep (mean(R,G,B) x alpha); needs init_image
    pub mask: Option<String>,
    /// task upscale: the picture to enhance / enlarge; task avatar: the portrait (the first frame)
    pub image: Option<String>,
    /// task avatar: the speech, any file ffmpeg reads (base64, optionally as a data: URL)
    pub audio: Option<String>,
    /// task video-edit: the source video, any file ffmpeg reads (base64, optionally as a data: URL)
    pub video: Option<String>,
    /// Vidu S3: captions over time instead of `prompt`: [{start, end, prompt}] (also [start, end, prompt] or
    /// {time_range: [start, end], prompt}); video-edit takes one
    pub prompt_timeline: Option<Value>,
    /// task avatar: identity references changing over time (instead of `images`): [{start, images: [up to 3]}]
    pub ref_timeline: Vec<RefChange>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct RefChange {
    pub start: f64,
    pub images: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct GenerateRequest {
    /// the instance's name (optional; refused when it names another model)
    pub model: Option<String>,
    pub inputs: Inputs,
    /// output size (multiples of 16 / 32 by model); without them: `resolution`^2 pixels at `aspect_ratio` or the
    /// last reference image's
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub resolution: Option<u32>,
    /// "16:9" / "1.5"
    pub aspect_ratio: Option<String>,
    pub steps: Option<u32>,
    pub sampler: Option<String>,
    pub scheduler: Option<String>,
    /// explicit sigma schedule (descending, from <= 1 down; a final 0 is appended): replaces scheduler + steps
    pub sigmas: Option<Vec<f32>>,
    pub seed: Option<u64>,
    pub cfg: Option<f32>,
    pub eta: Option<f32>,
    /// with init_image: how much of the schedule runs, in (0, 1] (1 = from pure noise)
    pub denoise: Option<f32>,
    /// per-stage {w, a} (partial: the rest from the defaults), e.g. {"dit": {"w": "int8", "a": "int8"}}
    pub precision: Option<Value>,
    /// lossy acceleration: a preset name (off | light | medium | strong) or {"preset", "cache": {..}, "cfg": {..}}
    /// over the default (see accel.rs)
    pub accel: Option<Value>,
    /// LoRA name -> true / false / strength / {"enabled": bool, "strength": x}; unnamed ones keep their default
    pub loras: serde_json::Map<String, Value>,
    /// model-family parameters (see /studio/describe "params")
    pub params: serde_json::Map<String, Value>,
    /// server-sent events (queued / stage / step / done | error) instead of one JSON answer
    pub stream: bool,
    /// stream: a latent preview PNG with every step
    pub preview: bool,
    /// answer at once with the job id (GET /v1/generations/{id} for the result)
    #[serde(rename = "async")]
    pub async_: bool,
}

pub enum Progress {
    Stage(String),
    Step { step: u64, total: u64, ms: f64, preview: Option<Vec<u8>> },
}

pub struct Output {
    pub bytes: Vec<u8>,
    pub mime: &'static str,
    pub width: u32,
    pub height: u32,
    pub seed: u64,
    pub params: Value,
    pub timings: Value,
}

// ------------------------------------------------------------------ helpers

pub fn decode_image(s: &str) -> Result<RgbaImage> {
    images::decode(&decode_b64(s).context("image is not valid base64")?)
}

/// The bytes of a base64 input (optionally a data: URL).
pub fn decode_b64(s: &str) -> Result<Vec<u8>> {
    let b64 = match s.find(";base64,") {
        Some(i) if s.starts_with("data:") => &s[i + 8..],
        _ => s,
    };
    Ok(base64::engine::general_purpose::STANDARD.decode(b64.trim())?)
}

fn parse_ratio(s: &str) -> Option<f64> {
    let s = s.trim();
    let r = if let Some((a, b)) = s.split_once(':') {
        let (a, b): (f64, f64) = (a.trim().parse().ok()?, b.trim().parse().ok()?);
        a / b
    } else {
        s.parse().ok()?
    };
    (r.is_finite() && r > 0.05 && r < 20.0).then_some(r)
}

fn int_list(v: &Value) -> Vec<i64> {
    match v {
        Value::Array(a) => a.iter().filter_map(|x| x.as_i64()).collect(),
        Value::String(s) => s.split(|c: char| c == ',' || c.is_whitespace()).filter_map(|t| t.trim().parse().ok()).collect(),
        _ => vec![],
    }
}

/// effective run-time settings: request over the instance's defaults over family defaults
struct Settings {
    steps: u32,
    cfg: f32,
    eta: f32,
    denoise: f32,
    sampler: String,
    scheduler: String,
    resolution: u32,
    precision: Precision,
    accel: Accel,
    params: serde_json::Map<String, Value>,
}

impl Settings {
    fn f(&self, k: &str) -> f32 {
        self.params.get(k).and_then(|v| v.as_f64()).unwrap_or(0.0) as f32
    }
    fn u(&self, k: &str) -> u32 {
        self.params.get(k).and_then(|v| v.as_u64()).unwrap_or(0) as u32
    }
    fn s(&self, k: &str) -> String {
        self.params.get(k).and_then(|v| v.as_str()).unwrap_or("").to_string()
    }
}

fn settings(a: &Active, req: &GenerateRequest) -> Result<Settings> {
    let fam = a.res.family;
    let d = instance::effective_defaults(&a.inst, fam);
    let num = |k: &str, dv: f64| d.get(k).and_then(|v| v.as_f64()).unwrap_or(dv);
    let st = |k: &str, dv: &str| d.get(k).and_then(|v| v.as_str()).unwrap_or(dv).to_string();
    let mut precision: Precision = serde_json::from_value(d.get("precision").cloned().unwrap_or(json!({}))).unwrap_or_else(|_| Precision::default_for(fam));
    if let Some(p) = &req.precision {
        precision.overlay(p)?;
    }
    precision.check()?;
    let mut accel = Accel::from_default(d.get("accel"))?;
    if let Some(v) = &req.accel {
        accel.overlay(v)?;
    }
    accel.check()?;
    accel.check_blocks(a.res.blocks)?;
    let mut params = d.get("params").and_then(|v| v.as_object()).cloned().unwrap_or_default();
    let known: Vec<String> = instance::family_defaults(fam)["params"].as_object().map(|o| o.keys().cloned().collect()).unwrap_or_default();
    for (k, v) in &req.params {
        if !known.contains(k) {
            bail!("unknown parameter params.{k} for {} (known: {})", instance::family_name(fam), known.join(", "));
        }
        params.insert(k.clone(), v.clone());
    }
    let s = Settings {
        steps: req.steps.unwrap_or(num("steps", 8.0) as u32).clamp(1, 1000),
        cfg: req.cfg.unwrap_or(num("cfg", 1.0) as f32),
        eta: req.eta.unwrap_or(num("eta", 1.0) as f32),
        denoise: req.denoise.unwrap_or(num("denoise", 1.0) as f32),
        sampler: req.sampler.clone().unwrap_or_else(|| st("sampler", "euler")),
        scheduler: req.scheduler.clone().unwrap_or_else(|| st("scheduler", "flowmatch")),
        resolution: req.resolution.unwrap_or(num("resolution", 1024.0) as u32).clamp(256, 4096),
        precision,
        accel,
        params,
    };
    if instance::sampled_family(fam) {
        if !["euler", "euler_ancestral", "heun", "dpmpp_2m", "lcm"].contains(&s.sampler.as_str()) {
            bail!("unknown sampler {}", s.sampler);
        }
        if req.sigmas.is_none() && !instance::schedulers(fam).contains(&s.scheduler.as_str()) {
            bail!("unknown scheduler {} (or give sigmas)", s.scheduler);
        }
    } else if req.sigmas.is_some() || req.sampler.is_some() || req.scheduler.is_some() {
        bail!("{} runs its fixed official schedule: no sampler / scheduler / sigmas", instance::family_name(fam));
    }
    if let Some(sg) = &req.sigmas {
        if sg.is_empty() || sg.iter().any(|v| !(0.0..=1.0).contains(v)) || sg.windows(2).any(|w| w[1] > w[0]) {
            bail!("sigmas must be a non-empty, non-increasing list in [0, 1]");
        }
    }
    if !(s.denoise > 0.0 && s.denoise <= 1.0) {
        bail!("denoise must be in (0, 1], got {}", s.denoise);
    }
    if req.inputs.init_image.is_some() {
        if s.f("mask_blur") < 0.0 || s.f("mask_blur") > 256.0 {
            bail!("params.mask_blur must be in [0, 256] pixels");
        }
        if s.f("mask_grow").abs() > 256.0 {
            bail!("params.mask_grow must be in [-256, 256] pixels");
        }
    }
    Ok(s)
}

/// The engine's LoRA list for this request: single mode: the LoRAs that are on (merged into the weights where
/// possible); concurrent mode: every LoRA of the setup in order with this request's strength (0 = off).
fn lora_list(a: &Active, req: &GenerateRequest) -> Result<(Vec<Value>, Value)> {
    for k in req.loras.keys() {
        if !a.res.loras.iter().any(|(e, _)| &e.name == k) {
            bail!("unknown LoRA {k} (the setup's: {})", a.res.loras.iter().map(|(e, _)| e.name.as_str()).collect::<Vec<_>>().join(", "));
        }
    }
    let mut list = Vec::new();
    let mut used = serde_json::Map::new();
    for (e, path) in &a.res.loras {
        let s = match req.loras.get(&e.name) {
            None => if e.enabled { e.strength } else { 0.0 },
            Some(Value::Bool(b)) => if *b { e.strength } else { 0.0 },
            Some(Value::Number(n)) => n.as_f64().unwrap_or(0.0) as f32,
            Some(Value::Object(o)) => {
                if o.get("enabled").and_then(|v| v.as_bool()).unwrap_or(true) {
                    o.get("strength").and_then(|v| v.as_f64()).map(|v| v as f32).unwrap_or(e.strength)
                } else {
                    0.0
                }
            }
            Some(v) => bail!("loras.{}: expected true / false / a strength / {{enabled, strength}}, got {v}", e.name),
        };
        if !s.is_finite() || s.abs() > 16.0 {
            bail!("loras.{}: strength {s} out of range", e.name);
        }
        used.insert(e.name.clone(), json!(s));
        if a.inst.mode == Mode::Concurrent || s != 0.0 {
            list.push(json!({"path": path, "strength": s}));
        }
    }
    Ok((list, Value::Object(used)))
}

/// Inputs against the task: what it allows, what it requires.
fn check_inputs(a: &Active, inp: &Inputs) -> Result<()> {
    let task = a.inst.task.kind.as_str();
    let fam = a.res.family;
    let not = |what: &str| -> Result<()> { bail!("task {task} takes no {what}") };
    if task == "avatar" || task == "video-edit" {
        return check_vidu_inputs(task, inp);
    }
    if inp.audio.is_some() || inp.video.is_some() || inp.prompt_timeline.is_some() || !inp.ref_timeline.is_empty() {
        not("audio / video / prompt_timeline / ref_timeline (Vidu S3 inputs)")?;
    }
    if task == "upscale" {
        if inp.image.is_none() {
            bail!("task upscale needs inputs.image");
        }
        if !inp.prompt.is_empty() || !inp.negative_prompt.is_empty() || !inp.images.is_empty() || inp.init_image.is_some()
            || inp.mask.is_some() || inp.color_map.is_some() || inp.depth_map.is_some() || !inp.layout.is_empty() || inp.seconds.is_some()
        {
            bail!("task upscale takes only inputs.image (Kandinsky ImageSR is prompt-free)");
        }
        return Ok(());
    }
    if inp.image.is_some() {
        not("image (that is the upscale / avatar task's input)")?;
    }
    if inp.prompt.trim().is_empty() && task != "image-edit" && task != "control" {
        bail!("inputs.prompt is required");
    }
    if !inp.images.is_empty() && task != "image-edit" {
        not("images")?;
    }
    if task == "image-edit" {
        if inp.images.is_empty() {
            bail!("task image-edit needs inputs.images (1 to {})", a.inst.task.max_images.max(1));
        }
        if inp.images.len() > a.inst.task.max_images.max(1) as usize {
            bail!("at most {} images", a.inst.task.max_images.max(1));
        }
    }
    if (inp.color_map.is_some() || inp.depth_map.is_some()) && task != "control" {
        not("color_map / depth_map")?;
    }
    if task == "control" && inp.color_map.is_none() && inp.depth_map.is_none() {
        bail!("task control needs inputs.color_map and / or inputs.depth_map");
    }
    if (!inp.layout.is_empty() || !inp.layout_meta.is_empty()) && task != "layout" {
        not("layout")?;
    }
    if inp.seconds.is_some() && task != "text-to-video" {
        not("seconds")?;
    }
    if inp.mask.is_some() && inp.init_image.is_none() {
        bail!("inputs.mask needs inputs.init_image (the picture the mask paints on)");
    }
    if inp.init_image.is_some() {
        if !instance::inpaint_family(fam) {
            bail!("{} has no img2img / inpainting (inputs.init_image, inputs.mask)", instance::family_name(fam));
        }
        if !["text-to-image", "image-edit", "control", "layout"].contains(&task) {
            not("init_image")?;
        }
    }
    if !inp.negative_prompt.is_empty() && instance::cfg_free_family(fam) {
        bail!("{} has no negative prompt (guidance-distilled)", instance::family_name(fam));
    }
    Ok(())
}

/// Vidu S3: Avatar takes a portrait (image) and speech (audio), video-edit a source video; both a prompt or a prompt
/// timeline and optional references.
fn check_vidu_inputs(task: &str, inp: &Inputs) -> Result<()> {
    let not = |what: &str| -> Result<()> { bail!("task {task} takes no {what}") };
    if inp.prompt.trim().is_empty() && inp.prompt_timeline.is_none() {
        bail!("inputs.prompt (or inputs.prompt_timeline) is required");
    }
    if !inp.prompt.trim().is_empty() && inp.prompt_timeline.is_some() {
        bail!("give inputs.prompt or inputs.prompt_timeline, not both");
    }
    if !inp.negative_prompt.is_empty() {
        not("negative_prompt (Vidu S3 runs without guidance)")?;
    }
    if inp.init_image.is_some() || inp.mask.is_some() || inp.color_map.is_some() || inp.depth_map.is_some() || !inp.layout.is_empty() {
        not("init_image / mask / control maps / layout")?;
    }
    if task == "avatar" {
        if inp.image.is_none() || inp.audio.is_none() {
            bail!("task avatar needs inputs.image (the portrait) and inputs.audio (the speech)");
        }
        if inp.video.is_some() {
            not("video")?;
        }
        if inp.images.len() > 3 {
            bail!("at most 3 reference images");
        }
        if !inp.images.is_empty() && !inp.ref_timeline.is_empty() {
            bail!("give inputs.images or inputs.ref_timeline, not both");
        }
        let mut prev = -1.0;
        for (i, c) in inp.ref_timeline.iter().enumerate() {
            if !c.start.is_finite() || c.start < 0.0 || c.start <= prev {
                bail!("ref_timeline entry {i} must have a nonnegative, increasing start time");
            }
            if c.images.len() > 3 {
                bail!("ref_timeline entry {i}: up to three images");
            }
            prev = c.start;
        }
    } else {
        if inp.video.is_none() {
            bail!("task video-edit needs inputs.video");
        }
        if inp.image.is_some() || inp.audio.is_some() || !inp.ref_timeline.is_empty() {
            not("image / audio / ref_timeline")?;
        }
        if inp.images.len() > 2 {
            bail!("at most 2 reference images");
        }
    }
    if let Some(sec) = inp.seconds {
        if !(sec > 0.0) || (task == "avatar" && (sec * 2.0).fract() != 0.0) {
            bail!("inputs.seconds must be positive{}", if task == "avatar" { " and a multiple of 0.5" } else { "" });
        }
    }
    if let Some(t) = &inp.prompt_timeline {
        let segs = parse_timeline(t)?;
        if task == "video-edit" && segs.len() != 1 {
            bail!("video-edit uses one prompt; timelines of several segments are for avatar");
        }
    }
    Ok(())
}

/// One caption of a Vidu S3 prompt timeline.
struct Segment {
    start: f64,
    end: f64,
    prompt: String,
}

/// The official timeline.py shapes: [{start, end, prompt}], [{time_range: [s, e], prompt}], [[s, e, prompt]] or one
/// such object; checked like its _validate (finite, increasing, no overlap).
fn parse_timeline(v: &Value) -> Result<Vec<Segment>> {
    let items: Vec<Value> = match v {
        Value::Array(a) => a.clone(),
        Value::Object(_) => vec![v.clone()],
        _ => bail!("prompt_timeline must be a list of {{start, end, prompt}}"),
    };
    if items.is_empty() {
        bail!("prompt_timeline is empty");
    }
    let num = |x: &Value| x.as_f64().ok_or_else(|| anyhow!("prompt_timeline: times must be numbers"));
    let mut out: Vec<Segment> = Vec::new();
    for (i, it) in items.iter().enumerate() {
        let (start, end, prompt) = match it {
            Value::Object(o) if o.contains_key("start") && o.contains_key("end") && o.contains_key("prompt") => {
                (num(&o["start"])?, num(&o["end"])?, o["prompt"].as_str().unwrap_or("").to_string())
            }
            Value::Object(o) if o.contains_key("time_range") => {
                let tr = o["time_range"].as_array().filter(|a| a.len() == 2).ok_or_else(|| anyhow!("prompt_timeline item {i}: time_range [start, end]"))?;
                let mut rest = o.clone();
                rest.remove("time_range");
                let text = if rest.len() == 1 && rest.contains_key("prompt") {
                    rest["prompt"].as_str().unwrap_or("").to_string()
                } else {
                    Value::Object(rest).to_string()  // (the official keeps legacy structured captions as JSON)
                };
                (num(&tr[0])?, num(&tr[1])?, text)
            }
            Value::Array(a) if a.len() == 3 => (num(&a[0])?, num(&a[1])?, a[2].as_str().map(str::to_string).unwrap_or_else(|| a[2].to_string())),
            _ => bail!("prompt_timeline item {i} needs start / end / prompt"),
        };
        if !start.is_finite() || !end.is_finite() || start < 0.0 || end <= start {
            bail!("prompt_timeline item {i} has an invalid range [{start}, {end}]");
        }
        if let Some(p) = out.last() {
            if start < p.end - 1e-6 {
                bail!("prompt_timeline item {i} overlaps the previous segment");
            }
        }
        out.push(Segment { start, end, prompt });
    }
    Ok(out)
}

/// Fit a timeline to a clip: the last segment runs to the end, later ones are dropped (timeline.py _validate).
fn fit_timeline(mut segs: Vec<Segment>, duration: f64) -> Result<Vec<Segment>> {
    if let Some(last) = segs.last_mut() {
        if last.end < duration {
            last.end = duration;
        }
    }
    let segs: Vec<Segment> = segs.into_iter().filter(|s| s.start < duration).map(|s| Segment { end: s.end.min(duration), ..s }).collect();
    if segs.is_empty() {
        bail!("prompt_timeline has no segment within {duration} s");
    }
    Ok(segs)
}

/// Validate a request without running it (fast: before it queues).
pub fn validate(a: &Active, req: &GenerateRequest) -> Result<()> {
    if let Some(m) = &req.model {
        if !m.is_empty() && m != &a.inst.name {
            bail!("this is instance {}, not {m} (models are switched on the local interface, not named in a request)", a.inst.name);
        }
    }
    check_inputs(a, &req.inputs)?;
    settings(a, req)?;
    lora_list(a, req)?;
    Ok(())
}

struct ScratchGuard(PathBuf);
impl Drop for ScratchGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

// ------------------------------------------------------------------ run

pub async fn generate<F>(a: &Arc<Active>, engine: &Arc<Engine>, id: &str, mut req: GenerateRequest, mut on: F) -> Result<Output>
where
    F: FnMut(Progress) + Send,
{
    validate(a, &req)?;
    let t0 = std::time::Instant::now();
    let scratch = a.inst.scratch().join(id);
    tokio::fs::create_dir_all(&scratch).await?;
    let _cleanup = ScratchGuard(scratch.clone());
    let s = settings(a, &req)?;
    let (loras, lora_used) = lora_list(a, &req)?;
    let seed = req.seed.unwrap_or_else(|| rand::random::<u32>() as u64);
    req.seed = Some(seed);
    // decode the inputs off the async threads
    let imgs = std::mem::take(&mut req.inputs.images);
    let (init_src, mask_src) = (req.inputs.init_image.take(), req.inputs.mask.take());
    let up_src = req.inputs.image.take();
    #[allow(clippy::type_complexity)]
    let (refs, init_img, mask_img, up_img) = tokio::task::spawn_blocking(
        move || -> Result<(Vec<RgbaImage>, Option<RgbaImage>, Option<RgbaImage>, Option<RgbaImage>)> {
            let refs = imgs.iter().map(|s| decode_image(s)).collect::<Result<Vec<_>>>()?;
            let init = init_src.as_deref().map(decode_image).transpose().context("inputs.init_image")?;
            let mask = mask_src.as_deref().map(decode_image).transpose().context("inputs.mask")?;
            let up = up_src.as_deref().map(decode_image).transpose().context("inputs.image")?;
            Ok((refs, init, mask, up))
        },
    )
    .await??;
    let built = match a.res.family {
        "qwen" => build_qwen(a, &req, &s, &refs, init_img.as_ref(), &scratch)?,
        "moss" => build_moss(a, &req, &s, &refs, init_img.as_ref(), &scratch)?,
        "krea" => build_krea(a, &req, &s, init_img.as_ref(), &scratch)?,
        "ideogram" => build_ideogram(a, &req, &s, &refs, init_img.as_ref(), &scratch)?,
        "ksr" => build_ksr(a, &s, up_img.as_ref().ok_or_else(|| anyhow!("task upscale needs inputs.image"))?, &scratch)?,
        "h3" => build_h3(a, &req, &s, &scratch)?,
        "h3v" => build_h3v(a, &req, &s, &scratch)?,
        "vidu" => build_vidu(a, &req, &s, &refs, up_img.as_ref(), &scratch).await?,
        f => bail!("unsupported family {f}"),
    };
    let Built { mut job, mut params, w, h, video, snapback } = built;
    // img2img / inpainting: the init image (and mask) at the output size; the pixels kept for the composite
    let mut composite: Option<(RgbaImage, Vec<f32>)> = None;
    if let Some(init) = init_img {
        let (grow, blur) = (s.f("mask_grow"), s.f("mask_blur"));
        let comp_on = match s.params.get("mask_composite") {
            Some(Value::Bool(b)) => *b,
            Some(Value::Number(n)) => n.as_f64().unwrap_or(1.0) != 0.0,
            Some(Value::String(t)) => !matches!(t.trim(), "false" | "0" | "off" | "no"),
            _ => true,
        };
        let has_mask = mask_img.is_some();
        let sc = scratch.clone();
        let (init_file, mask_file, kept) = tokio::task::spawn_blocking(move || prepare_init(&init, mask_img.as_ref(), w, h, grow, blur, &sc)).await??;
        job["init"] = init_file;
        job["denoise"] = json!(s.denoise);
        if let Some(m) = mask_file {
            job["mask"] = m;
        }
        if let (true, Some(k)) = (comp_on, kept) {
            composite = Some(k);
        }
        let p = params.as_object_mut().unwrap();
        p.insert("init_image".into(), json!(true));
        p.insert("denoise".into(), json!(s.denoise));
        p.insert("mask".into(), json!(has_mask));
        if has_mask {
            p.insert("mask_grow".into(), json!(grow));
            p.insert("mask_blur".into(), json!(blur));
            p.insert("mask_composite".into(), json!(comp_on));
        }
    }
    job["id"] = json!(id);
    job["seed"] = json!(seed);
    job["precision"] = s.precision.engine();
    // the cfg schedule only means something for jobs that run an uncond pass
    let uses_cfg = instance::sampled_family(a.res.family) && (s.cfg - 1.0).abs() > 1e-6;
    let accel = s.accel.engine(a.res.family, uses_cfg);
    if !accel.is_null() {
        job["accel"] = accel;
    }
    if instance::sampled_family(a.res.family) {
        job["models"]["loras"] = json!(loras);
        job["sampler"] = json!(s.sampler);
        job["scheduler"] = json!(s.scheduler);
        job["steps"] = json!(s.steps);
        job["eta"] = json!(s.eta);
        if let Some(sg) = &req.sigmas {
            job["sigmas"] = json!(sg);
        }
        if req.preview {
            job["preview_path"] = json!(scratch.join("preview"));
            job["preview_every"] = json!(1);
        }
    }
    let p = params.as_object_mut().unwrap();
    p.insert("model".into(), json!(a.inst.name));
    p.insert("task".into(), json!(a.inst.task.kind));
    p.insert("family".into(), json!(a.res.family));
    p.insert("seed".into(), json!(seed));
    p.insert("precision".into(), json!(s.precision));
    if let Some(acc) = s.accel.summary(a.res.family, uses_cfg) {
        p.insert("accel".into(), acc);
    }
    p.insert("loras".into(), lora_used);
    p.insert("models".into(), json!({"dit": file_name(&a.res.dit), "te": file_name(&a.res.te), "vae": file_name(&a.res.vae)}));
    if a.res.family == "vidu" {
        // every part the job ran, and only the stages Vidu has
        let o = |p: &Option<std::path::PathBuf>| p.as_deref().map(part_name).unwrap_or_default();
        let mut m = json!({"dit": part_name(&a.res.dit), "refiner": o(&a.res.refiner), "te": part_name(&a.res.te),
                           "vae": part_name(&a.res.vae), "lightvae": o(&a.res.lightvae)});
        if a.inst.task.kind == "avatar" {
            m["audio_vae"] = json!(o(&a.res.audio_vae));
            m["wav2vec"] = json!(o(&a.res.wav2vec));
        }
        p.insert("models".into(), m);
        let full = json!(s.precision);
        let mut pr = serde_json::Map::new();
        for k in Precision::stages("vidu").into_iter().chain(["attn"]) {
            if let Some(v) = full.get(k) {
                pr.insert(k.into(), v.clone());
            }
        }
        p.insert("precision".into(), Value::Object(pr));
    }
    if instance::sampled_family(a.res.family) {
        p.insert("sampler".into(), json!(s.sampler));
        if let Some(sg) = &req.sigmas {
            p.insert("sigmas".into(), json!(sg));
        } else {
            p.insert("scheduler".into(), json!(s.scheduler));
            p.insert("steps".into(), json!(s.steps));
        }
        p.insert("cfg".into(), json!(s.cfg));
        p.insert("eta".into(), json!(s.eta));
    }
    on(Progress::Stage("engine".into()));
    // ---- run ----
    let cw = job["width"].as_u64().unwrap_or(w as u64) as u32;
    let ch = job["height"].as_u64().unwrap_or(h as u64) as u32;
    let done = engine
        .run(job.clone(), |ev| match ev["event"].as_str() {
            Some("stage") => on(Progress::Stage(ev["stage"].as_str().unwrap_or("").to_string())),
            Some("decode_frame") => on(Progress::Stage(format!("vae_decode {}/{}", ev["frame"], ev["total"]))),
            Some("step") => {
                let mut preview = None;
                if let (Some(pp), Some(pw), Some(ph)) = (ev["preview"].as_str(), ev["preview_w"].as_u64(), ev["preview_h"].as_u64()) {
                    if let Ok(rgb) = std::fs::read(pp) {
                        preview = images::encode_png_rgb(pw as u32, ph as u32, &rgb).ok();
                    }
                    let _ = std::fs::remove_file(pp);
                }
                on(Progress::Step {
                    step: ev["step"].as_u64().unwrap_or(0),
                    total: ev["total"].as_u64().unwrap_or(0),
                    ms: ev["ms"].as_f64().unwrap_or(0.0),
                    preview,
                });
            }
            _ => {}
        })
        .await?;
    params["timings"] = done["timings"].clone();
    // ---- encode ----
    if video {
        on(Progress::Stage("mux".into()));
        let frames = done["frames"].as_u64().unwrap_or(0);
        let has_audio = done["audio_samples"].as_u64().unwrap_or(0) > 0;
        // (the engine's frame size: Vidu S3 picks its own from the input's aspect ratio)
        let (w, h) = (done["width"].as_u64().map_or(w, |v| v as u32), done["height"].as_u64().map_or(h, |v| v as u32));
        let rate = done["sample_rate"].as_u64().unwrap_or(32000);
        let watermark = done["watermark"].as_bool().unwrap_or(false);
        let (rgb, f32s) = (scratch.join("out.rgb"), scratch.join("out.f32"));
        let audio = has_audio.then_some((f32s.as_path(), rate));
        let bytes = mux_video(&rgb, audio, &scratch.join("out.mp4"), w, h, frames, watermark, &params).await?;
        params["total_ms"] = json!(t0.elapsed().as_millis() as u64);
        return Ok(Output { bytes, mime: "video/mp4", width: w, height: h, seed, timings: params["timings"].clone(), params });
    }
    let raw = scratch.join("out.rgba");
    params["total_ms"] = json!(t0.elapsed().as_millis() as u64);
    let ptxt = params.to_string();
    let png = tokio::task::spawn_blocking(move || -> Result<Vec<u8>> {
        let img = images::read_raw(&raw, cw, ch)?;
        // a job may generate on a larger canvas, resized back like the official H3 pipeline (Ideogram edits: bicubic
        // back to the reference's size, then the unchanged pixels restored from it)
        let mut img = if (cw, ch) == (w, h) {
            img
        } else if snapback.is_some() {
            images::resize_bicubic(&img, w, h)
        } else {
            images::resize(&img, w, h)
        };
        if let Some((reference, true)) = &snapback {
            if (reference.width(), reference.height()) == (w, h) {
                img = images::ideogram_snapback(&img, reference);
            }
        }
        if let Some((orig, m)) = &composite {
            images::composite(&mut img, orig, m);
        }
        images::encode_png(&img, &[("parameters", ptxt)])
    })
    .await??;
    Ok(Output { bytes: png, mime: "image/png", width: w, height: h, seed, timings: params["timings"].clone(), params })
}

/// Raw RGB8 frames (24 fps) and, if any, raw f32 stereo at `audio.1` Hz muxed into an MP4 at `dst` (H.264 CRF 16, AAC
/// cut at the video's end; Vidu S3's visible label and CRF 18 with `watermark`), `comment` in its metadata.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn mux_video(rgb: &Path, audio: Option<(&Path, u64)>, dst: &Path, w: u32, h: u32, frames: u64, watermark: bool, comment: &Value) -> Result<Vec<u8>> {
    let mut cmd = media_tool("ffmpeg");
    cmd.args(["-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", &format!("{w}x{h}"), "-r", "24", "-i"]).arg(rgb);
    if let Some((f, rate)) = audio {
        cmd.args(["-f", "f32le", "-ar", &rate.to_string(), "-ac", "2", "-i"]).arg(f);
    }
    if watermark {
        // Vidu S3's licence: the official save_video's visible label (engine/runtime/encoder.py watermark_filter), CRF 18
        cmd.args(["-vf", &format!("drawtext=text='AI-generated':fontcolor=white@0.15:fontsize={}:x=w-tw-10:y=h-th-10:\
                                   shadowcolor=black@0.10:shadowx=1:shadowy=1", (w / 32).max(18))]);
    }
    cmd.args(["-c:v", "libx264", "-preset", "medium", "-crf", if watermark { "18" } else { "16" }, "-pix_fmt", "yuv420p", "-movflags", "+faststart"]);
    if audio.is_some() {
        // the decoded audio is up to 1/3 frame longer than the video (official: not trimmed); cut it at the video end
        cmd.args(["-c:a", "aac", "-b:a", "256k", "-t", &format!("{:.6}", frames as f64 / 24.0)]);
    }
    cmd.args(["-metadata", &format!("comment={comment}")]).arg(dst);
    let out = cmd.output().await.map_err(|e| anyhow!("ffmpeg: {e}"))?;
    if !out.status.success() {
        bail!("ffmpeg failed: {}", String::from_utf8_lossy(&out.stderr));
    }
    Ok(tokio::fs::read(dst).await?)
}

fn file_name(p: &Path) -> String {
    p.file_name().map(|f| f.to_string_lossy().into_owned()).unwrap_or_default()
}

/// A part's file name, with its folders when the name alone says nothing (model.safetensors[.index.json],
/// model-0000x-of-..., decoder.safetensors: up to three parents, e.g. avatar-mini/backbone/quantized/model...).
fn part_name(p: &Path) -> String {
    let f = file_name(p);
    if !(f.starts_with("model.") || f.starts_with("model-") || f.starts_with("decoder.")) {
        return f;
    }
    let parts: Vec<String> = p.iter().map(|c| c.to_string_lossy().into_owned()).collect();
    parts[parts.len().saturating_sub(4)..].join("/")
}

struct Built {
    job: Value,
    params: Value,
    w: u32,
    h: u32,
    video: bool,
    /// Ideogram 4.6: the first reference (opaque) and whether to snap the output back to it when the sizes match
    snapback: Option<(RgbaImage, bool)>,
}

fn out_size(req: &GenerateRequest, s: &Settings, refs: &[RgbaImage], align: u32) -> Result<(u32, u32)> {
    let area = (s.resolution as f64).powi(2);
    let (w, h) = match (req.width, req.height) {
        (Some(w), Some(h)) => (w / align * align, h / align * align),
        (Some(_), None) | (None, Some(_)) => bail!("give both width and height (or neither)"),
        _ => {
            if let Some(r) = req.aspect_ratio.as_deref().and_then(parse_ratio) {
                images::calc_dims(area, r)
            } else if let Some(im) = refs.last() {
                images::calc_dims(area, im.width() as f64 / im.height() as f64)
            } else {
                images::calc_dims(area, 1.0)
            }
        }
    };
    if w < 64 || h < 64 || w > 8192 || h > 8192 {
        bail!("output size {w}x{h} out of range");
    }
    Ok((w, h))
}

/// The init image, its mask and what the composite keeps: the init at the output size (raw RGBA for the engine), the
/// mask grown / feathered at the output size and averaged per 16x16 latent token (u8, 255 = regenerate), and the
/// original pixels with the feathered mask.
#[allow(clippy::type_complexity)]
fn prepare_init(init: &RgbaImage, mask: Option<&RgbaImage>, w: u32, h: u32, grow: f32, blur: f32, scratch: &Path)
    -> Result<(Value, Option<Value>, Option<(RgbaImage, Vec<f32>)>)> {
    let im = images::resize(init, w, h);
    let p = scratch.join("init.rgba");
    images::write_raw(&p, &im)?;
    let init_file = json!({"path": p, "w": w, "h": h});
    let Some(mask) = mask else { return Ok((init_file, None, None)) };
    let m = images::mask_weights(mask, w, h, grow, blur);
    let (lw, lh) = (w / 16, h / 16);
    let tok = images::mask_tokens(&m, w, h, 16);
    let mp = scratch.join("mask.u8");
    std::fs::write(&mp, &tok)?;
    Ok((init_file, Some(json!({"path": mp, "w": lw, "h": lh})), Some((im, m))))
}

/// Qwen-Image 2.1: references at the output area (official), Qwen3-VL template tokens.
fn build_qwen(a: &Active, req: &GenerateRequest, s: &Settings, refs: &[RgbaImage], init: Option<&RgbaImage>, scratch: &Path) -> Result<Built> {
    let prompter = a.prompter.as_ref().ok_or_else(|| anyhow!("Qwen3-VL tokenizer missing ({})", a.inst.tokenizer_qwen3vl().display()))?;
    let area = (s.resolution as f64).powi(2);
    let mut ref_files = Vec::new();
    let mut ref_sizes = Vec::new();
    for (i, im) in refs.iter().enumerate() {
        let (w, h) = images::calc_dims(area, im.width() as f64 / im.height() as f64);
        let r = images::resize(im, w, h);
        let p = scratch.join(format!("ref{i}.rgba"));
        images::write_raw(&p, &r)?;
        ref_files.push(json!({"path": p, "w": w, "h": h}));
        ref_sizes.push((w, h));
    }
    // the size follows the init image, else the last reference (at its reference size)
    let (w, h) = match (req.width, req.height, init, refs.last()) {
        (None, None, None, Some(_)) if req.aspect_ratio.is_none() => *ref_sizes.last().unwrap(),
        _ => out_size(req, s, init.map(std::slice::from_ref).unwrap_or(refs), 32)?,
    };
    let prompt = &req.inputs.prompt;
    let (cond, drop) = prompter.te_tokens(prompt, &ref_sizes)?;
    let mut job = json!({
        "cmd": "generate", "model": "qwen",
        "models": {"dit": a.res.dit, "te": a.res.te, "vae": a.res.vae},
        "cond": {"tokens": cond, "drop": drop},
        "images": ref_files, "width": w, "height": h,
        "shift_terminal": s.params.get("shift_terminal").and_then(|v| v.as_f64()).unwrap_or(0.02), "cfg": s.cfg,
        "output": scratch.join("out.rgba"),
    });
    if let Some(mu) = s.params.get("mu").and_then(|v| v.as_f64()) {
        job["mu"] = json!(mu);
    }
    if s.cfg > 1.0 {
        job["uncond"] = json!({"tokens": prompter.te_tokens(&req.inputs.negative_prompt, &ref_sizes)?.0, "drop": drop});
    }
    let params = json!({
        "prompt": prompt, "negative_prompt": req.inputs.negative_prompt, "width": w, "height": h,
        "resolution": s.resolution, "images": refs.len(), "params": {"mu": s.params.get("mu"), "shift_terminal": s.params.get("shift_terminal")},
    });
    Ok(Built { job, params, w, h, video: false, snapback: None })
}

/// MOSS-Image layout prompt: the model-facing JSON (abs_centralized, yxyx pixel boxes enclosing each element).
pub(crate) fn moss_layout_prompt(caption: &str, meta: &str, boxes: &[LayoutBox], w: u32, h: u32) -> String {
    let (wf, hf) = (w as f64, h as f64);
    let items: Vec<Value> = boxes
        .iter()
        .filter(|b| b.x1 > b.x0 && b.y1 > b.y0)
        .map(|b| {
            let label = match b.label.as_str() {
                "text" | "character" => b.label.clone(),
                _ => "object".to_string(),
            };
            let c = |v: f32, n: f64, up: bool| {
                let p = (v.clamp(0.0, 1.0) as f64 * n * 1e9).round() / 1e9;
                (if up { p.ceil() } else { p.floor() }) as i64 - (n as i64) / 2
            };
            let mut it = serde_json::Map::new();
            it.insert("label".into(), json!(label));
            it.insert("caption".into(), json!(b.caption.trim()));
            if label == "text" {
                it.insert("text".into(), json!(b.text));
            }
            let pal: Vec<String> = b.palette.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect();
            if !pal.is_empty() {
                it.insert("palette".into(), json!(pal));
            }
            it.insert("bbox".into(), json!([c(b.y0, hf, false), c(b.x0, wf, false), c(b.y1, hf, true), c(b.x1, wf, true)]));
            Value::Object(it)
        })
        .collect();
    if items.is_empty() {
        return caption.to_string();
    }
    let mut summary = serde_json::Map::new();
    let meta: Vec<String> = meta.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect();
    if !meta.is_empty() {
        summary.insert("meta".into(), json!(meta));
        summary.insert("canvas".into(), json!("single"));
    }
    summary.insert("caption".into(), json!(caption.trim()));
    serde_json::to_string(&json!({"summary": Value::Object(summary), "items": items,
                                  "bbox_coord_space": "abs_centralized", "bbox_format": "yxyx"}))
    .unwrap_or_default()
}

/// MOSS-Image: Qwen3.5 tokens (MOSS template), references sized for the edit LoRA format, text-encoder images,
/// colour / depth maps, layout prompt.
fn build_moss(a: &Active, req: &GenerateRequest, s: &Settings, refs: &[RgbaImage], init: Option<&RgbaImage>, scratch: &Path) -> Result<Built> {
    let prompter = a.prompter35.as_ref().ok_or_else(|| anyhow!("Qwen3.5 tokenizer missing ({})", a.inst.tokenizer_qwen35().display()))?;
    let (w, h) = out_size(req, s, init.map(std::slice::from_ref).unwrap_or(refs), 16)?;
    let fmt = s.s("edit_format");
    let fmt = if fmt.is_empty() { "moss_edit".to_string() } else { fmt };
    if !["moss_edit", "aitk", "aitk_joint"].contains(&fmt.as_str()) {
        bail!("params.edit_format must be moss_edit, aitk or aitk_joint");
    }
    let aitk = fmt == "aitk" || fmt == "aitk_joint";
    let image_strength = s.params.get("image_strength").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
    let mut ref_files = Vec::new();
    let mut te_files = Vec::new();
    let mut te_sizes = Vec::new();
    for (i, im) in refs.iter().enumerate() {
        let (iw, ih) = (im.width() as f64, im.height() as f64);
        let (rw, rh) = if aitk {
            let budget = s.u("ref_max_pixels").max(256 * 256) as f64;
            let (nw, nh) = if iw * ih > budget { let k = (budget / (iw * ih)).sqrt(); (iw * k, ih * k) } else { (iw, ih) };
            (((nw / 16.0).round() as u32).max(1) * 16, ((nh / 16.0).round() as u32).max(1) * 16)
        } else {
            let limit = (s.u("ref_max_edge").max(16) / 16 * 16) as f64;
            let k = (limit / iw.max(ih)).min(1.0);
            let al = |v: f64| (((v * k / 16.0 + 0.5).floor() as u32) * 16).clamp(16, limit as u32);
            (al(iw), al(ih))
        };
        let r = images::resize(im, rw, rh);
        let p = scratch.join(format!("ref{i}.rgba"));
        images::write_raw(&p, &r)?;
        ref_files.push(json!({"path": p, "w": rw, "h": rh}));
        if aitk && image_strength > 0.0 {
            let budget = s.u("te_image_pixels").max(32 * 32) as f64;
            let k = (budget / (iw * ih)).sqrt().min(1.0);
            let tw = (((iw * k).round() / 32.0).round() as u32).max(1) * 32;
            let th = (((ih * k).round() / 32.0).round() as u32).max(1) * 32;
            let t = images::resize_bicubic(im, tw, th);
            let p = scratch.join(format!("te{i}.rgba"));
            images::write_raw(&p, &t)?;
            te_files.push(json!({"path": p, "w": tw, "h": th}));
            te_sizes.push((tw, th));
        }
    }
    // colour / depth maps at the output size (colour regions: nearest, depth: Lanczos); the control LoRA must be on
    let mut control = Value::Null;
    if req.inputs.color_map.is_some() || req.inputs.depth_map.is_some() {
        let cl = a.res.control_lora.clone().ok_or_else(|| anyhow!("no control LoRA in the setup (put one in the model folder's loras/)"))?;
        let on = match req.loras.get(&cl) {
            None => a.res.loras.iter().any(|(e, _)| e.name == cl && e.enabled),
            Some(Value::Bool(b)) => *b,
            Some(Value::Number(n)) => n.as_f64().unwrap_or(0.0) != 0.0,
            Some(Value::Object(o)) => o.get("enabled").and_then(|v| v.as_bool()).unwrap_or(true),
            _ => false,
        };
        if !on {
            bail!("colour / depth maps need the control LoRA {cl} on");
        }
        let mut c = json!({"strength": s.f("control_strength"), "start": s.f("control_start"), "end": s.f("control_end")});
        for (key, src) in [("color", &req.inputs.color_map), ("depth", &req.inputs.depth_map)] {
            let Some(src) = src else { continue };
            let im = decode_image(src).with_context(|| format!("inputs.{key}_map"))?;
            let r = if key == "color" { images::resize_nearest(&im, w, h) } else { images::resize(&im, w, h) };
            let p = scratch.join(format!("{key}.rgba"));
            images::write_raw(&p, &r)?;
            c[key] = json!({"path": p, "w": w, "h": h});
        }
        control = c;
    }
    let prompt = &req.inputs.prompt;
    let final_prompt = if req.inputs.layout.is_empty() {
        prompt.clone()
    } else {
        moss_layout_prompt(prompt, &req.inputs.layout_meta, &req.inputs.layout, w, h)
    };
    let cond = prompter.moss_tokens(&final_prompt, &te_sizes)?;
    let use_cfg = (s.cfg - 1.0).abs() > 1e-6;
    let ref_mode = if refs.is_empty() { "none" } else { match fmt.as_str() { "aitk" => "isolated", "aitk_joint" => "in_sequence", _ => "isolated_text_start" } };
    let mut job = json!({
        "cmd": "generate", "model": "moss",
        "models": {"dit": a.res.dit, "te": a.res.te, "vae": a.res.vae},
        "cond": {"tokens": cond},
        "images": ref_files, "te_images": te_files, "ref_mode": ref_mode, "image_strength": image_strength,
        "width": w, "height": h, "shift": s.params.get("shift").and_then(|v| v.as_f64()).unwrap_or(5.0), "cfg": s.cfg,
        "uncond_skip": int_list(s.params.get("uncond_skip").unwrap_or(&json!([22]))),
        "output": scratch.join("out.rgba"),
    });
    if use_cfg {
        job["uncond"] = json!({"tokens": prompter.moss_tokens(&req.inputs.negative_prompt, &te_sizes)?});
    }
    if !control.is_null() {
        job["control"] = control;
    }
    let slg = int_list(s.params.get("slg_layers").unwrap_or(&json!([])));
    if !slg.is_empty() && s.f("slg_scale") > 0.0 {
        job["slg"] = json!({"layers": slg, "scale": s.f("slg_scale"), "start": s.f("slg_start"), "end": s.f("slg_end")});
    }
    let params = json!({
        "prompt": prompt, "final_prompt": final_prompt, "negative_prompt": req.inputs.negative_prompt,
        "width": w, "height": h, "resolution": s.resolution, "images": refs.len(),
        "layout": req.inputs.layout, "layout_meta": req.inputs.layout_meta, "params": s.params,
    });
    Ok(Built { job, params, w, h, video: false, snapback: None })
}

/// Krea 2: the official text template (Qwen3-VL-4B, 12 hidden-state taps fused in the DiT), output sides multiples of 16,
/// Turbo's fixed shift unless the checkpoint is a Raw one (params.distilled overrides).
fn build_krea(a: &Active, req: &GenerateRequest, s: &Settings, init: Option<&RgbaImage>, scratch: &Path) -> Result<Built> {
    let prompter = a.prompter.as_ref().ok_or_else(|| anyhow!("Qwen3-VL tokenizer missing ({})", a.inst.tokenizer_qwen3vl().display()))?;
    let (w, h) = out_size(req, s, init.map(std::slice::from_ref).unwrap_or(&[]), 16)?;
    let prompt = &req.inputs.prompt;
    let (cond, drop) = prompter.krea_tokens(prompt)?;
    let distilled = match s.params.get("distilled") {
        Some(Value::Bool(b)) => *b,
        _ => instance::krea_distilled_name(&a.inst.models.dit),
    };
    let mut job = json!({
        "cmd": "generate", "model": "krea",
        "models": {"dit": a.res.dit, "te": a.res.te, "vae": a.res.vae},
        "cond": {"tokens": cond, "drop": drop},
        "width": w, "height": h, "cfg": s.cfg, "distilled": distilled,
        "output": scratch.join("out.rgba"),
    });
    if let Some(mu) = s.params.get("mu").and_then(|v| v.as_f64()) {
        job["mu"] = json!(mu);
    }
    if s.cfg > 1.0 {
        job["uncond"] = json!({"tokens": prompter.krea_tokens(&req.inputs.negative_prompt)?.0, "drop": drop});
    }
    let params = json!({
        "prompt": prompt, "negative_prompt": req.inputs.negative_prompt, "width": w, "height": h,
        "resolution": s.resolution, "params": {"mu": s.params.get("mu"), "distilled": distilled},
    });
    Ok(Built { job, params, w, h, video: false, snapback: None })
}

/// Ideogram 4.6 sizes (pipeline config): sides 256 .. 8192, at most 4096^2 pixels, aspect ratio at most 6:1.
pub(crate) fn ideogram_size_ok(what: &str, w: u32, h: u32) -> Result<()> {
    let (lo, hi) = (w.min(h), w.max(h));
    if lo < 256 || hi > 8192 || (w as u64) * (h as u64) > 4096 * 4096 || hi as f64 > 6.0 * lo as f64 {
        bail!("{what} is {w}x{h}, outside the sizes Ideogram 4.6 supports: each side from 256 to 8192 pixels, at most \
               4096 x 4096 pixels and an aspect ratio of at most 6:1");
    }
    Ok(())
}

/// A reference image's size on Ideogram's 32-pixel reference token grid (official _snap_reference_size: scaled
/// down to at most 4096^2 pixels, each side floored to a multiple of 32).
pub(crate) fn ideogram_snap(w: u32, h: u32) -> (u32, u32) {
    let scale = (4096.0f64 * 4096.0 / (w as f64 * h as f64)).sqrt().min(1.0);
    let s = |v: u32| (((v as f64 * scale) as u32) / 32 * 32).max(32);
    (s(w), s(h))
}

/// Ideogram 4.6: CFG-free, Qwen3-VL-8B layer taps; references (alpha dropped) snapped to the 32-pixel grid with a
/// bicubic resize; without an explicit size an edit generates at the first reference's snapped size and comes back
/// at its exact size with the unchanged pixels restored (snapback).
fn build_ideogram(a: &Active, req: &GenerateRequest, s: &Settings, refs: &[RgbaImage], init: Option<&RgbaImage>, scratch: &Path) -> Result<Built> {
    let prompter = a.prompter.as_ref().ok_or_else(|| anyhow!("Qwen3-VL tokenizer missing ({})", a.inst.tokenizer_qwen3vl().display()))?;
    let mut ref_files = Vec::new();
    let mut ntok = 0u64;
    for (i, im) in refs.iter().enumerate() {
        let (rw, rh) = ideogram_snap(im.width(), im.height());
        ideogram_size_ok(&format!("reference image {i} ({}x{} before resizing)", im.width(), im.height()), rw, rh)?;
        let r = images::resize_bicubic(&images::opaque(im), rw, rh);
        let p = scratch.join(format!("ref{i}.rgba"));
        images::write_raw(&p, &r)?;
        ref_files.push(json!({"path": p, "w": rw, "h": rh}));
        ntok += (rw / 32) as u64 * (rh / 32) as u64;
    }
    if ntok > 20480 {
        bail!("{} reference image(s) need {ntok} tokens, Ideogram 4.6 takes at most 20480", refs.len());
    }
    // the size: given, else (edits) the first reference's, generated at its snapped size
    let from_ref = req.width.is_none() && req.height.is_none() && req.aspect_ratio.is_none() && init.is_none() && !refs.is_empty();
    let (w, h, cw, ch) = if from_ref {
        let (rw, rh) = ideogram_snap(refs[0].width(), refs[0].height());
        let (cw, ch) = (rw / 16 * 16, rh / 16 * 16);
        (refs[0].width(), refs[0].height(), cw, ch)
    } else {
        let (w, h) = out_size(req, s, init.map(std::slice::from_ref).unwrap_or(&[]), 16)?;
        (w, h, w, h)
    };
    ideogram_size_ok("the output image", cw, ch)?;
    let prompt = &req.inputs.prompt;
    let cond = prompter.ideogram_tokens(prompt, !refs.is_empty())?;
    let num = |k: &str, d: f64| s.params.get(k).and_then(|v| v.as_f64()).unwrap_or(d);
    let job = json!({
        "cmd": "generate", "model": "ideogram",
        "models": {"dit": a.res.dit, "te": a.res.te, "vae": a.res.vae},
        "cond": {"tokens": cond}, "refs": ref_files,
        "width": cw, "height": ch, "mu": num("mu", 1.25), "std": num("std", 2.25), "alpha": num("alpha", 0.25),
        "output": scratch.join("out.rgba"),
    });
    let snap_on = !matches!(s.params.get("snapback"), Some(Value::Bool(false)));
    let params = json!({
        "prompt": prompt, "width": w, "height": h, "canvas_width": cw, "canvas_height": ch, "resolution": s.resolution,
        "images": refs.len(),
        "params": {"mu": num("mu", 1.25), "std": num("std", 2.25), "alpha": num("alpha", 0.25), "snapback": snap_on},
    });
    let snapback = refs.first().map(|r| (images::opaque(r), snap_on));
    Ok(Built { job, params, w, h, video: false, snapback })
}

/// Kandinsky ImageSR 2.0: the picture as raw RGBA, x1 / x2 / x4 with a creativity level (or a raw baked timestep).
fn build_ksr(a: &Active, s: &Settings, src: &RgbaImage, scratch: &Path) -> Result<Built> {
    let scale = s.u("scale");
    if ![1, 2, 4].contains(&scale) {
        bail!("params.scale must be 1, 2 or 4");
    }
    let (iw, ih) = (src.width(), src.height());
    let (w, h) = (iw * scale, ih * scale);
    if iw < 8 || ih < 8 || w > 8192 || h > 8192 {
        bail!("output {w}x{h} out of range (input at least 8 px, output at most 8192 px a side)");
    }
    let p = scratch.join("in.rgba");
    images::write_raw(&p, src)?;
    let mut job = json!({
        "cmd": "generate", "model": "ksr",
        "models": {"dit": a.res.dit, "vae": a.res.vae},
        "image": {"path": p, "w": iw, "h": ih}, "scale": scale,
        "overlap": s.params.get("overlap").and_then(|v| v.as_f64()).unwrap_or(0.25),
        "output": scratch.join("out.rgba"),
    });
    match s.params.get("t").and_then(|v| v.as_f64()) {
        Some(t) => job["t"] = json!(t),
        None => {
            let c = s.u("creativity");
            if c > 8 {
                bail!("params.creativity must be 0 .. 8");
            }
            job["creativity"] = json!(c);
        }
    }
    let params = json!({"width": w, "height": h, "input_width": iw, "input_height": ih, "params": s.params});
    Ok(Built { job, params, w, h, video: false, snapback: None })
}

/// MiniMax-H3-Image: guidance-distilled, fixed 6-step grid; raw prompt tokens. Canvases below min_area^2 generate
/// larger at the same aspect ratio and are resized back (official MiniMaxH3ImagePrepareCanvasStep).
fn build_h3(a: &Active, req: &GenerateRequest, s: &Settings, scratch: &Path) -> Result<Built> {
    let prompter = a.prompter.as_ref().ok_or_else(|| anyhow!("Qwen3-VL tokenizer missing"))?;
    let (w, h) = out_size(req, s, &[], 32)?;
    let min_area = (s.u("min_area").clamp(32, 4096) as f64).powi(2);
    let scale = (min_area / (w as f64 * h as f64)).sqrt().max(1.0);
    let r32 = |v: f64| (((v / 32.0).round() as u32) * 32).max(32);
    let (cw, ch) = (r32(w as f64 * scale), r32(h as f64 * scale));
    let mut tokens = prompter.encode(&req.inputs.prompt)?;
    tokens.truncate(4096);
    let job = json!({
        "cmd": "generate", "model": "h3",
        "models": {"dit": a.res.dit, "te": a.res.te, "vae": a.res.vae},
        "cond": {"tokens": tokens}, "width": cw, "height": ch, "output": scratch.join("out.rgba"),
    });
    let params = json!({"prompt": req.inputs.prompt, "width": w, "height": h, "canvas_width": cw, "canvas_height": ch,
                        "resolution": s.resolution, "steps": 6, "params": s.params});
    Ok(Built { job, params, w, h, video: false, snapback: None })
}

/// MiniMax H3 audio-video, text-to-video+audio (official t2va): short edge 768 (configurable), area capped at
/// 768 x 1344, sides rounded to 32; 24 fps, frames snapped up to 17n + 5.
fn build_h3v(a: &Active, req: &GenerateRequest, s: &Settings, scratch: &Path) -> Result<Built> {
    let prompter = a.prompter.as_ref().ok_or_else(|| anyhow!("Qwen3-VL tokenizer missing"))?;
    let (w, h) = match (req.width, req.height) {
        (Some(w), Some(h)) => (w / 32 * 32, h / 32 * 32),
        _ => {
            let r = req.aspect_ratio.as_deref().and_then(parse_ratio).unwrap_or(16.0 / 9.0).clamp(0.25, 4.0);
            let se = s.u("short_edge").clamp(256, 1536) as f64;
            let (mut fw, mut fh) = if r >= 1.0 { (se * r, se) } else { (se, se / r) };
            let cap = se * (se * 1344.0 / 768.0);
            if fw * fh > cap {
                let k = (cap / (fw * fh)).sqrt();
                fw *= k;
                fh *= k;
            }
            let r32 = |v: f64| (((v / 32.0).round() as u32) * 32).max(32);
            (r32(fw), r32(fh))
        }
    };
    if w < 64 || h < 64 {
        bail!("video size {w}x{h} too small");
    }
    let seconds = req.inputs.seconds.unwrap_or(s.f("seconds").max(1.0)).clamp(1.0, 20.0);
    let mut frames = ((seconds as f64) * 24.0).round() as u32;
    while frames % 17 != 5 {
        frames += 1;
    }
    let mut tokens = prompter.encode(&req.inputs.prompt)?;
    tokens.truncate(4096);
    let job = json!({
        "cmd": "generate", "model": "h3",
        "models": {"dit": a.res.dit, "te": a.res.te, "vae": a.res.vae, "audio_vae": a.res.audio_vae},
        "cond": {"tokens": tokens},
        "width": w, "height": h, "frames": frames, "steps": s.steps.max(1), "shift": s.f("shift"),
        "audio_shift": s.f("audio_shift"), "output_video": scratch.join("out.rgb"), "output_audio": scratch.join("out.f32"),
    });
    let params = json!({"prompt": req.inputs.prompt, "video": true, "width": w, "height": h, "frames": frames, "fps": 24,
                        "seconds": frames as f64 / 24.0, "steps": s.steps, "params": s.params});
    Ok(Built { job, params, w, h, video: true, snapback: None })
}

/// Vidu S3 backbone area presets (validate_transformers.py RESOLUTION_PRESETS).
fn vidu_preset(p: &str) -> Result<u32> {
    Ok(match p {
        "384" => 384,
        "512" => 512,
        "768" => 768,
        "360p" => 480,
        "480p" => 640,
        "540p" => 720,
        "720p" => 960,
        "1080p" => 1440,
        _ => bail!("params.preset must be 384, 512, 768, 360p, 480p, 540p, 720p or 1080p, not {p}"),
    })
}

/// media.py resolve_resolution (Avatar): (height, width) of area side^2 at the image's aspect, sides rounded to 16
/// (Python round: ties to even).
fn vidu_avatar_size(side: u32, iw: u32, ih: u32) -> (u32, u32) {
    let ratio = iw as f64 / ih as f64;
    let height = (side as f64 * side as f64 / ratio).sqrt();
    let width = height * ratio;
    let r16 = |v: f64| (((v / 16.0).round_ties_even() as i64 * 16).max(16)) as u32;
    (r16(height), r16(width))
}

/// media.py editing_resolution (video-edit): sides floored to 16.
fn vidu_edit_size(side: u32, w: u32, h: u32) -> (u32, u32) {
    let scale = (side as f64 * side as f64 / (w as f64 * h as f64)).sqrt();
    let f16 = |v: f64| ((v / 16.0) as i64).max(1) as u32 * 16;
    (f16(h as f64 * scale), f16(w as f64 * scale))
}

/// ffmpeg / ffprobe (Windows: without a console window of their own, which a console program started by a backend
/// that has no console would get).
fn media_tool(name: &str) -> tokio::process::Command {
    #[allow(unused_mut)]
    let mut cmd = tokio::process::Command::new(name);
    #[cfg(windows)]
    cmd.creation_flags(crate::win::CREATE_NO_WINDOW);
    cmd
}

async fn ffmpeg_out(args: &[&std::ffi::OsStr]) -> Result<Vec<u8>> {
    let out = media_tool("ffmpeg").args(args).output().await.map_err(|e| anyhow!("ffmpeg: {e}"))?;
    if !out.status.success() {
        bail!("ffmpeg: {}", String::from_utf8_lossy(&out.stderr).trim());
    }
    Ok(out.stdout)
}

/// Vidu S3: Avatar (a portrait and speech -> a talking video) or video-edit (a source video and up to two reference
/// images -> the edited video), prepared as the official validate_transformers.py does: ffmpeg decodes the speech at its
/// own rate and channels (the engine resamples it to 48 kHz like media.load_audio) and the video at 24 fps
/// (fps=24:round=up, the frame at or before each output time); captions are T5Gemma tokens of the raw text.
async fn build_vidu(a: &Active, req: &GenerateRequest, s: &Settings, refs: &[RgbaImage], portrait: Option<&RgbaImage>,
                    scratch: &Path) -> Result<Built> {
    use std::ffi::OsStr;
    let tok = a.prompter_t5.as_ref().ok_or_else(|| anyhow!("the T5Gemma tokenizer is missing"))?;
    let avatar = a.inst.task.kind == "avatar";
    let preset = match s.params.get("preset") {
        Some(Value::Number(n)) => n.to_string(),
        Some(Value::String(t)) => t.clone(),
        _ => "512".into(),
    };
    let side = vidu_preset(&preset)?;
    let max_seconds = (s.f("max_seconds") as f64).max(0.5);
    let mut job = json!({
        "cmd": "generate", "model": "vidu", "task": if avatar { "avatar" } else { "editing" },
        "models": {"dit": a.res.dit, "refiner": a.res.refiner, "te": a.res.te, "vae": a.res.vae, "lightvae": a.res.lightvae},
        "resolution": preset, "output_video": scratch.join("out.rgb"),
    });
    let write_rgba = |name: String, img: &RgbaImage| -> Result<Value> {
        let p = scratch.join(name);
        images::write_raw(&p, img)?;
        Ok(json!({"path": p, "w": img.width(), "h": img.height()}))
    };
    let (duration, gw, gh, frames);
    if avatar {
        let img = portrait.ok_or_else(|| anyhow!("task avatar needs inputs.image"))?;
        job["image"] = write_rgba("portrait.rgba".into(), img)?;
        // the speech at its own rate and channel count, f32 interleaved
        let src = scratch.join("speech.in");
        tokio::fs::write(&src, decode_b64(req.inputs.audio.as_deref().unwrap_or("")).context("inputs.audio is not valid base64")?).await?;
        let probe = media_tool("ffprobe")
            .args(["-v", "error", "-select_streams", "a:0", "-show_entries", "stream=sample_rate,channels", "-of", "json"])
            .arg(&src).output().await.map_err(|e| anyhow!("ffprobe: {e}"))?;
        let pj: Value = serde_json::from_slice(&probe.stdout).unwrap_or(Value::Null);
        let st = &pj["streams"][0];
        let rate = st["sample_rate"].as_str().and_then(|v| v.parse::<u64>().ok()).unwrap_or(0);
        let ch = st["channels"].as_u64().unwrap_or(0);
        if rate == 0 || ch == 0 {
            bail!("inputs.audio has no audio stream ffmpeg can read");
        }
        let pcm = scratch.join("speech.f32");
        ffmpeg_out(&[OsStr::new("-v"), OsStr::new("error"), OsStr::new("-i"), src.as_os_str(), OsStr::new("-map"), OsStr::new("0:a:0"),
                     OsStr::new("-f"), OsStr::new("f32le"), OsStr::new("-c:a"), OsStr::new("pcm_f32le"), OsStr::new("-y"), pcm.as_os_str()]).await?;
        let n = tokio::fs::metadata(&pcm).await?.len() / 4 / ch;
        let have = n as f64 / rate as f64;
        let dur = match req.inputs.seconds {
            Some(x) => x as f64,
            None => ((have * 2.0).floor() / 2.0).min(max_seconds),
        };
        if dur < 0.5 {
            bail!("the speech is {have:.2} s: Avatar clips are at least 0.5 s");
        }
        if dur > max_seconds {
            bail!("inputs.seconds {dur} is longer than params.max_seconds {max_seconds}");
        }
        // (media.load_audio's resampled length must cover the clip: the official refuses to pad)
        let resampled = if rate == 48000 { n as f64 } else { (n as f64 * 48000.0 / rate as f64).round_ties_even() };
        if resampled < (48000.0 * dur).round_ties_even() {
            bail!("the speech ({have:.2} s) is shorter than inputs.seconds ({dur} s)");
        }
        job["audio"] = json!({"path": pcm, "rate": rate, "channels": ch});
        job["duration"] = json!(dur);
        job["models"]["audio_vae"] = json!(a.res.audio_vae);
        job["models"]["wav2vec"] = json!(a.res.wav2vec);
        job["output_audio"] = json!(scratch.join("out.f32"));
        // identity references: inputs.images from the start, or a timeline (changes at or after the end dropped)
        let mut tl = Vec::new();
        if !req.inputs.ref_timeline.is_empty() {
            for (i, c) in req.inputs.ref_timeline.iter().enumerate() {
                if c.start >= dur {
                    continue;
                }
                let mut imgs = Vec::new();
                for (j, b) in c.images.iter().enumerate() {
                    let img = decode_image(b).with_context(|| format!("inputs.ref_timeline[{i}].images[{j}]"))?;
                    imgs.push(write_rgba(format!("ref{i}_{j}.rgba"), &img)?);
                }
                tl.push(json!({"start": c.start, "images": imgs}));
            }
        } else if !refs.is_empty() {
            let imgs = refs.iter().enumerate().map(|(j, r)| write_rgba(format!("ref0_{j}.rgba"), r)).collect::<Result<Vec<_>>>()?;
            tl.push(json!({"start": 0.0, "images": imgs}));
        }
        if !tl.is_empty() {
            job["ref_timeline"] = json!(tl);
        }
        (gh, gw) = vidu_avatar_size(side, img.width(), img.height());
        frames = (dur * 24.0).round() as u32 + 1;
        duration = dur;
    } else {
        let src = scratch.join("source.in");
        tokio::fs::write(&src, decode_b64(req.inputs.video.as_deref().unwrap_or("")).context("inputs.video is not valid base64")?).await?;
        // the source size from its first decoded frame (rotation applied, as the official reads it)
        let png = ffmpeg_out(&[OsStr::new("-v"), OsStr::new("error"), OsStr::new("-i"), src.as_os_str(), OsStr::new("-an"),
                               OsStr::new("-frames:v"), OsStr::new("1"), OsStr::new("-f"), OsStr::new("image2pipe"),
                               OsStr::new("-c:v"), OsStr::new("png"), OsStr::new("pipe:1")]).await?;
        let first = images::decode(&png).context("inputs.video: no decodable frame")?;
        let (vw, vh) = (first.width(), first.height());
        let (h, w) = vidu_edit_size(side, vw, vh);
        // what the engine holds: every frame at the model size in f32 (and the source frames on disk)
        let fit = ((6u64 << 30) / (w as u64 * h as u64 * 12)).max(9);
        let cap = ((max_seconds * 24.0).round() as u64).min(fit);
        let limit = req.inputs.seconds.map(|x| ((x as f64 * 24.0).round() as u64).max(1));
        if limit.is_some_and(|l| l > cap) {
            bail!("inputs.seconds is longer than this preset allows ({:.1} s)", cap as f64 / 24.0);
        }
        let raw = scratch.join("source.rgb");
        let take = limit.unwrap_or(cap + 1).to_string();
        ffmpeg_out(&[OsStr::new("-v"), OsStr::new("error"), OsStr::new("-xerror"), OsStr::new("-i"), src.as_os_str(), OsStr::new("-an"),
                     OsStr::new("-vf"), OsStr::new("fps=24:round=up"), OsStr::new("-frames:v"), OsStr::new(&take),
                     OsStr::new("-f"), OsStr::new("rawvideo"), OsStr::new("-pix_fmt"), OsStr::new("rgb24"), OsStr::new("-y"), raw.as_os_str()]).await?;
        let fb = vw as u64 * vh as u64 * 3;
        let len = tokio::fs::metadata(&raw).await?.len();
        if len == 0 || len % fb != 0 {
            bail!("inputs.video did not decode to whole {vw}x{vh} frames at 24 fps");
        }
        let nf = len / fb;
        if nf > cap {
            bail!("inputs.video is longer than {:.1} s (params.max_seconds / this preset): pass inputs.seconds to edit its start",
                  cap as f64 / 24.0);
        }
        job["video"] = json!({"path": raw, "w": vw, "h": vh, "frames": nf});
        let rimgs = refs.iter().enumerate().map(|(j, r)| write_rgba(format!("ref{j}.rgba"), r)).collect::<Result<Vec<_>>>()?;
        if !rimgs.is_empty() {
            job["refs"] = json!(rimgs);
        }
        (gh, gw) = (h, w);
        frames = nf as u32;
        duration = nf as f64 / 24.0;
    }
    // captions
    let segs = match &req.inputs.prompt_timeline {
        Some(t) => fit_timeline(parse_timeline(t)?, duration)?,
        None => vec![Segment { start: 0.0, end: duration, prompt: req.inputs.prompt.clone() }],
    };
    if avatar {
        // each 0.5 s chunk takes the caption of its start (the engine refuses a chunk without one)
        let mut t = 0.0;
        while t < duration {
            if !segs.iter().any(|sg| sg.start <= t && t < sg.end) {
                bail!("prompt_timeline leaves {t} s without a caption");
            }
            t += 0.5;
        }
    }
    let mut sj = Vec::new();
    for sg in &segs {
        let mut tokens = tok.encode(&sg.prompt)?;
        if tokens.is_empty() {
            bail!("an empty caption (at {} s)", sg.start);
        }
        tokens.truncate(4096);
        sj.push(json!({"start": sg.start, "end": sg.end, "tokens": tokens}));
    }
    job["segments"] = json!(sj);
    let (w, h) = (2 * gw, 2 * gh);
    let timeline: Vec<Value> = segs.iter().map(|sg| json!({"start": sg.start, "end": sg.end, "prompt": sg.prompt})).collect();
    let params = json!({"prompt": if segs.len() == 1 { json!(segs[0].prompt) } else { json!(timeline) }, "video": true,
                        "width": w, "height": h, "frames": frames, "fps": 24, "seconds": duration, "preset": preset,
                        "params": s.params});
    Ok(Built { job, params, w, h, video: true, snapback: None })
}

#[cfg(test)]
mod vidu_tests {
    use super::*;

    /// (side, w, h, resolve_resolution (h, w), editing_resolution (h, w)) from the official media.py
    const SIZES: &[(u32, u32, u32, (u32, u32), (u32, u32))] = &[
        (384, 1920, 1080, (288, 512), (288, 512)),
        (384, 1080, 1920, (512, 288), (512, 288)),
        (384, 720, 1280, (512, 288), (512, 288)),
        (384, 1000, 1000, (384, 384), (384, 384)),
        (384, 853, 480, (288, 512), (288, 496)),
        (384, 3024, 4032, (448, 336), (432, 320)),
        (384, 500, 333, (320, 464), (304, 464)),
        (384, 1366, 768, (288, 512), (272, 512)),
        (384, 17, 900, (2800, 48), (2784, 48)),
        (384, 2560, 1080, (256, 592), (240, 576)),
        (384, 1000, 1500, (464, 320), (464, 304)),
        (384, 1500, 1000, (320, 464), (304, 464)),
        (512, 1920, 1080, (384, 688), (384, 672)),
        (512, 1080, 1920, (688, 384), (672, 384)),
        (512, 720, 1280, (688, 384), (672, 384)),
        (512, 1000, 1000, (512, 512), (512, 512)),
        (512, 853, 480, (384, 688), (384, 672)),
        (512, 3024, 4032, (592, 448), (576, 432)),
        (512, 500, 333, (416, 624), (416, 624)),
        (512, 1366, 768, (384, 688), (368, 672)),
        (512, 17, 900, (3728, 64), (3712, 64)),
        (512, 2560, 1080, (336, 784), (320, 784)),
        (512, 1000, 1500, (624, 416), (624, 416)),
        (512, 1500, 1000, (416, 624), (416, 624)),
        (768, 1920, 1080, (576, 1024), (576, 1024)),
        (768, 1080, 1920, (1024, 576), (1024, 576)),
        (768, 720, 1280, (1024, 576), (1024, 576)),
        (768, 1000, 1000, (768, 768), (768, 768)),
        (768, 853, 480, (576, 1024), (576, 1008)),
        (768, 3024, 4032, (880, 672), (880, 656)),
        (768, 500, 333, (624, 944), (624, 928)),
        (768, 1366, 768, (576, 1024), (560, 1024)),
        (768, 17, 900, (5584, 112), (5584, 96)),
        (768, 2560, 1080, (496, 1184), (496, 1168)),
        (768, 1000, 1500, (944, 624), (928, 624)),
        (768, 1500, 1000, (624, 944), (624, 928)),
        (480, 1920, 1080, (352, 640), (352, 640)),
        (480, 1080, 1920, (640, 352), (640, 352)),
        (480, 720, 1280, (640, 352), (640, 352)),
        (480, 1000, 1000, (480, 480), (480, 480)),
        (480, 853, 480, (368, 640), (352, 624)),
        (480, 3024, 4032, (560, 416), (544, 400)),
        (480, 500, 333, (384, 592), (384, 576)),
        (480, 1366, 768, (352, 640), (352, 640)),
        (480, 17, 900, (3488, 64), (3488, 64)),
        (480, 2560, 1080, (304, 736), (304, 736)),
        (480, 1000, 1500, (592, 384), (576, 384)),
        (480, 1500, 1000, (384, 592), (384, 576)),
        (640, 1920, 1080, (480, 848), (480, 848)),
        (640, 1080, 1920, (848, 480), (848, 480)),
        (640, 720, 1280, (848, 480), (848, 480)),
        (640, 1000, 1000, (640, 640), (640, 640)),
        (640, 853, 480, (480, 848), (480, 848)),
        (640, 3024, 4032, (736, 560), (736, 544)),
        (640, 500, 333, (528, 784), (512, 784)),
        (640, 1366, 768, (480, 848), (464, 848)),
        (640, 17, 900, (4656, 80), (4656, 80)),
        (640, 2560, 1080, (416, 992), (400, 976)),
        (640, 1000, 1500, (784, 528), (768, 512)),
        (640, 1500, 1000, (528, 784), (512, 768)),
        (720, 1920, 1080, (544, 960), (528, 960)),
        (720, 1080, 1920, (960, 544), (960, 528)),
        (720, 720, 1280, (960, 544), (960, 528)),
        (720, 1000, 1000, (720, 720), (720, 720)),
        (720, 853, 480, (544, 960), (528, 944)),
        (720, 3024, 4032, (832, 624), (816, 608)),
        (720, 500, 333, (592, 880), (576, 880)),
        (720, 1366, 768, (544, 960), (528, 960)),
        (720, 17, 900, (5232, 96), (5232, 96)),
        (720, 2560, 1080, (464, 1104), (464, 1104)),
        (720, 1000, 1500, (880, 592), (880, 576)),
        (720, 1500, 1000, (592, 880), (576, 880)),
        (960, 1920, 1080, (720, 1280), (720, 1280)),
        (960, 1080, 1920, (1280, 720), (1280, 720)),
        (960, 720, 1280, (1280, 720), (1280, 720)),
        (960, 1000, 1000, (960, 960), (960, 960)),
        (960, 853, 480, (720, 1280), (720, 1264)),
        (960, 3024, 4032, (1104, 832), (1104, 816)),
        (960, 500, 333, (784, 1184), (768, 1168)),
        (960, 1366, 768, (720, 1280), (704, 1280)),
        (960, 17, 900, (6992, 128), (6976, 128)),
        (960, 2560, 1080, (624, 1472), (608, 1472)),
        (960, 1000, 1500, (1168, 784), (1168, 768)),
        (960, 1500, 1000, (784, 1168), (768, 1168)),
        (1440, 1920, 1080, (1088, 1920), (1072, 1920)),
        (1440, 1080, 1920, (1920, 1088), (1920, 1072)),
        (1440, 720, 1280, (1920, 1088), (1920, 1072)),
        (1440, 1000, 1000, (1440, 1440), (1440, 1440)),
        (1440, 853, 480, (1088, 1920), (1072, 1904)),
        (1440, 3024, 4032, (1664, 1248), (1648, 1232)),
        (1440, 500, 333, (1168, 1760), (1168, 1760)),
        (1440, 1366, 768, (1072, 1920), (1072, 1920)),
        (1440, 17, 900, (10480, 192), (10464, 192)),
        (1440, 2560, 1080, (928, 2224), (928, 2208)),
        (1440, 1000, 1500, (1760, 1168), (1760, 1168)),
        (1440, 1500, 1000, (1168, 1760), (1168, 1760))
    ];

    #[test]
    fn sizes_match_official() {
        for &(side, w, h, rr, er) in SIZES {
            assert_eq!(vidu_avatar_size(side, w, h), rr, "resolve_resolution {side} {w}x{h}");
            assert_eq!(vidu_edit_size(side, w, h), er, "editing_resolution {side} {w}x{h}");
        }
    }

    #[test]
    fn timeline_shapes() {
        let t = parse_timeline(&json!([{"start": 0, "end": 1, "prompt": "a"}, [1, 2.5, "b"], {"time_range": [3, 4], "prompt": "c"}])).unwrap();
        assert_eq!(t.len(), 3);
        assert_eq!((t[1].start, t[1].end, t[1].prompt.as_str()), (1.0, 2.5, "b"));
        // (timeline.py stretches the list's last segment, then drops what starts at or after the end: b keeps 2.5)
        let f = fit_timeline(t, 3.0).unwrap();
        assert_eq!(f.len(), 2);
        assert_eq!(f[1].end, 2.5);
        assert_eq!(fit_timeline(parse_timeline(&json!([[0, 1, "a"]])).unwrap(), 3.0).unwrap()[0].end, 3.0, "the last runs to the end");
        assert!(parse_timeline(&json!([{"start": 0, "end": 2, "prompt": "a"}, {"start": 1, "end": 3, "prompt": "b"}])).is_err(), "overlap");
        assert!(parse_timeline(&json!([{"start": 1, "end": 1, "prompt": "a"}])).is_err(), "empty range");
        let s = parse_timeline(&json!({"time_range": [0, 2], "Style": "x", "prompt": "y"})).unwrap();
        assert!(s[0].prompt.starts_with('{'), "structured captions stay JSON");
    }
}
