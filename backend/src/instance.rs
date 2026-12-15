//! An instance: one korat-serve process on one GPU, set up by a TOML file that says how the process runs (addresses,
//! GPU, engine, mode) and nothing about models. Its requests come in two layers that share one ordered queue
//! (queue.rs):
//!
//! - the local interface (`studio`, a loopback address only, reached over an ssh tunnel; and the admin socket):
//!   switching to a setup (task, models, LoRAs, prompt enhancer), plus everything the inference API does;
//! - the inference API (`listen`, optional, and on the loopback address too): generations and prompt enhancement, run
//!   on the setup the queue last switched to.
//!
//! What is loaded is the queue's state at run time, never configuration. Model files come from the instance's model
//! directories (`model_paths`; none: $KORAT_HOME/models), each read whole and its files told apart by their headers
//! (models.rs).

use crate::models::{self, ModelDirs};
use crate::precision::Precision;
use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

/// single: one request at a time, LoRAs merged into 16-bit weights where possible (lowest latency; changing the LoRA
/// choice reloads the DiT). concurrent: up to `max_active` requests sample at once and their denoising steps run
/// as stacked batches; LoRAs stay runtime branches so every request picks its own without reloading.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    Single,
    Concurrent,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct LoraEntry {
    /// how requests refer to it
    pub name: String,
    /// file name in model_dirs.loras or an absolute path
    pub file: String,
    /// strength when a request turns it on without giving one
    pub strength: f32,
    /// on when a request does not mention it
    pub enabled: bool,
}

impl Default for LoraEntry {
    fn default() -> Self {
        Self { name: String::new(), file: String::new(), strength: 1.0, enabled: false }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
#[serde(default)]
pub struct ModelSet {
    pub dit: String,
    pub te: String,
    pub vae: String,
    /// MiniMax H3 audio-video: the audio VAE; Vidu S3 Avatar: the DAC audio VAE
    pub audio_vae: String,
    /// Vidu S3: the refiner (of the backbone's task) and the LightVAE decoder
    pub refiner: String,
    pub lightvae: String,
    /// Vidu S3 Avatar: the wav2vec2 speech encoder (audio_encoders)
    pub wav2vec: String,
    pub loras: Vec<LoraEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct TaskCfg {
    /// text-to-image | image-edit | control | layout | text-to-video | upscale | avatar | video-edit
    #[serde(rename = "type")]
    pub kind: String,
    /// image-edit: most reference images per request
    pub max_images: u32,
}

impl Default for TaskCfg {
    fn default() -> Self {
        Self { kind: "text-to-image".into(), max_images: 4 }
    }
}

/// Built-in prompt enhancer (a Qwen3-VL / Qwen3.5 LLM with lm_head run by the engine: safetensors, or a llama.cpp GGUF
/// with its mixed low-bit tensors and the mmproj next to it for images), optional.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
#[serde(default)]
pub struct PeCfg {
    /// file in text_encoders / llm (or any model folder) or an absolute path
    pub model: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct Instance {
    /// the instance's name (default: the config file's stem): the `model` field of inference requests
    pub name: String,
    /// the inference API's address ("" = none: the instance is used through its studio interface only)
    pub listen: String,
    /// the studio interface's address: loopback only ("" = none)
    pub studio: String,
    /// GPU index (Linux: HIP_VISIBLE_DEVICES of the engine; Windows: KORAT_DEVICE, the index among the GPUs its module
    /// supports); -1 = the engine picks the first matching GPU
    pub device: i32,
    /// korat-engine (empty: the version's trunk engine, on the GPU module for this machine's GPU, see home::engine_module)
    pub engine: PathBuf,
    /// tokenizers (qwen3vl_tokenizer.json, qwen35_tokenizer.json) live here (empty: home::default_data_dir)
    pub data_dir: PathBuf,
    /// the model directories, each read whole (sub-folders included, files told apart by their headers): `~` and
    /// $VARS expanded, relative ones under $KORAT_HOME (none: $KORAT_HOME/models). Where models are looked for, not
    /// which are loaded (the queue switches those).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub model_paths: Vec<String>,
    /// local admin socket (default $XDG_RUNTIME_DIR/korat/<name>.sock; Windows: a named pipe, default
    /// \\.\pipe\korat-<name>); only the machine's user can reach it
    pub admin_socket: Option<PathBuf>,
    /// optional bearer token required by the public API
    pub api_key: String,
    pub mode: Mode,
    /// concurrent mode: requests sampling at once
    pub max_active: u32,
    /// concurrent mode: activation rows of one stacked DiT pass (bounds the batch's working memory)
    pub max_batch_rows: u32,
    /// requests waiting beyond this are refused (429)
    pub max_queue: u32,
    // ---- a setup's (a switch puts them in a copy of the settings; never read from or written to the file)
    #[serde(skip)]
    pub task: TaskCfg,
    #[serde(skip)]
    pub models: ModelSet,
    #[serde(skip)]
    pub pe: Option<PeCfg>,
    /// run-time defaults for requests that leave fields out (none: the family's own)
    #[serde(skip)]
    pub defaults: serde_json::Map<String, Value>,
    /// the model directories as taken for a whole check, or a test's (none: `model_paths`)
    #[serde(skip)]
    pub model_dirs: Option<ModelDirs>,
}

impl Default for Instance {
    fn default() -> Self {
        Self {
            name: String::new(),
            listen: String::new(),
            studio: String::new(),
            device: 0,
            engine: PathBuf::new(),
            data_dir: PathBuf::new(),
            model_paths: Vec::new(),
            admin_socket: None,
            api_key: String::new(),
            mode: Mode::Single,
            max_active: 4,
            max_batch_rows: 24576,
            max_queue: 64,
            task: TaskCfg::default(),
            models: ModelSet::default(),
            pe: None,
            defaults: serde_json::Map::new(),
            model_dirs: None,
        }
    }
}

impl Instance {
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        let mut d: Instance = toml::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;
        // (a file of before: its model set is ignored, the queue switches models)
        if let Ok(toml::Value::Table(t)) = toml::from_str::<toml::Value>(&text) {
            let old: Vec<&str> = ["task", "models", "pe", "defaults", "model_dirs"].into_iter().filter(|k| t.contains_key(*k)).collect();
            if !old.is_empty() {
                tracing::warn!("{}: {} ignored (models are switched at run time, not set in the instance file)", path.display(), old.join(", "));
            }
        }
        if d.name.is_empty() {
            d.name = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "korat".into());
        }
        Ok(d)
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        let tmp = path.with_extension("toml.tmp");
        std::fs::write(&tmp, toml::to_string_pretty(self)?)?;
        std::fs::rename(&tmp, path)?;
        Ok(())
    }

    /// The model directories.
    pub fn dirs(&self) -> ModelDirs {
        self.model_dirs.clone().unwrap_or_else(|| ModelDirs::named(&self.model_paths, &crate::home::home()))
    }

    pub fn engine_spec(&self) -> crate::engine::EngineSpec {
        let concurrent = self.mode == Mode::Concurrent;
        // (Unix: the module's and the trunk's lib/ on LD_LIBRARY_PATH; Windows: the trunk's lib\ on PATH and the
        // module's lib\ in KORAT_GPU_MODULE, where the engine loads korat-gpu.dll from)
        #[cfg(unix)]
        let (libs, gpu_module) = (self.engine_libs(), None);
        #[cfg(windows)]
        let (libs, gpu_module) = (self.trunk_lib().into_iter().collect(), self.module_lib());
        crate::engine::EngineSpec {
            path: self.engine_path(),
            libs,
            gpu_module,
            device: self.device,
            configure: json!({
                "max_active": if concurrent { self.max_active } else { 1 },
                "lora_mode": if concurrent { "dynamic" } else { "merge" },
                "max_batch_rows": self.max_batch_rows,
            }),
        }
    }

    pub fn admin_socket(&self) -> PathBuf {
        self.admin_socket.clone().unwrap_or_else(|| default_socket(&self.name))
    }
    pub fn engine_path(&self) -> PathBuf {
        if self.engine.as_os_str().is_empty() { crate::home::default_engine() } else { self.engine.clone() }
    }
    /// The libraries the engine loads first: the lib/ of the GPU module for this machine's GPU (with the GPU runtime it
    /// was built against; checked when the backend starts, see home::engine_module), then the trunk's lib/ next to the
    /// engine (its C++ runtime).
    #[cfg(unix)]
    pub fn engine_libs(&self) -> Vec<PathBuf> {
        let mut libs = Vec::new();
        libs.extend(self.module_lib());
        libs.extend(self.trunk_lib());
        libs
    }
    /// The lib/ of the GPU module for this machine's GPU (None: the engine needs none).
    fn module_lib(&self) -> Option<PathBuf> {
        crate::home::engine_module(None, !self.engine.as_os_str().is_empty(), crate::home::wanted_module().as_deref()).ok().flatten().map(|(_, lib)| lib)
    }
    /// The trunk's lib/ next to the engine, when there is one.
    fn trunk_lib(&self) -> Option<PathBuf> {
        self.engine_path().parent().map(|d| d.join("lib")).filter(|l| l.is_dir())
    }
    pub fn data_path(&self) -> PathBuf {
        if self.data_dir.as_os_str().is_empty() { crate::home::default_data_dir() } else { self.data_dir.clone() }
    }
    pub fn tokenizer_qwen3vl(&self) -> PathBuf {
        self.data_path().join("qwen3vl_tokenizer.json")
    }
    pub fn tokenizer_qwen35(&self) -> PathBuf {
        self.data_path().join("qwen35_tokenizer.json")
    }
    #[cfg(unix)]
    pub fn scratch(&self) -> PathBuf {
        let shm = PathBuf::from("/dev/shm");
        if shm.is_dir() { shm.join(format!("korat-serve-{}", self.name)) } else { self.data_path().join("tmp").join(&self.name) }
    }
    /// (Windows: the user's temp folder)
    #[cfg(windows)]
    pub fn scratch(&self) -> PathBuf {
        std::env::temp_dir().join(format!("korat-serve-{}", self.name))
    }
}

#[cfg(unix)]
pub fn default_socket(name: &str) -> PathBuf {
    let base = std::env::var("XDG_RUNTIME_DIR").map(PathBuf::from).unwrap_or_else(|_| std::env::temp_dir());
    base.join("korat").join(format!("{name}.sock"))
}

/// Windows: where the named pipes are, and the start of the admin pipes' names.
#[cfg(windows)]
pub const PIPE_DIR: &str = r"\\.\pipe\";
#[cfg(windows)]
pub const PIPE_PREFIX: &str = "korat-";

/// Windows: the named pipe \\.\pipe\korat-<name> (a pipe name takes anything but a backslash).
#[cfg(windows)]
pub fn default_socket(name: &str) -> PathBuf {
    PathBuf::from(format!("{PIPE_DIR}{PIPE_PREFIX}{}", name.replace(['\\', '/'], "_")))
}

/// A `ctl` target that is a socket (pipe) path, not an instance name.
pub fn is_socket_path(target: &str) -> bool {
    target.contains('/') || (cfg!(windows) && target.contains('\\'))
}

// ------------------------------------------------------------------ tasks

pub const TASKS: &[&str] = &["text-to-image", "image-edit", "control", "layout", "text-to-video", "upscale", "avatar", "video-edit"];

/// Tasks a model family can serve.
pub fn family_tasks(family: &str) -> &'static [&'static str] {
    match family {
        "qwen" => &["text-to-image", "image-edit"],
        "moss" => &["text-to-image", "image-edit", "control", "layout"],
        "h3" => &["text-to-image"],
        "h3v" => &["text-to-video"],
        "krea" => &["text-to-image"],
        "ideogram" => &["text-to-image", "image-edit"],
        "ksr" => &["upscale"],
        // (a backbone serves the one its checkpoint was trained for: see vidu_task)
        "vidu" => &["avatar", "video-edit"],
        _ => &[],
    }
}

/// The task a diffusion model serves first: Vidu S3 backbones by their kind (Avatar: an audio stream), the rest the
/// family's first.
pub fn default_task(family: &str, dit: &Path) -> &'static str {
    if family == "vidu" {
        return vidu_task(models::classify(dit).kind);
    }
    family_tasks(family).first().copied().unwrap_or("text-to-image")
}

/// The task of a Vidu S3 checkpoint kind (avatar | editing).
pub fn vidu_task(kind: &str) -> &'static str {
    if kind == "avatar" { "avatar" } else { "video-edit" }
}

/// Vidu S3: fills the parts left empty (refiner of the backbone's task, LightVAE, and for Avatar the DAC audio VAE and
/// wav2vec2) with the first fitting files of the model folders.
pub fn fill_vidu_parts(m: &mut ModelSet, dirs: &ModelDirs, avatar: bool) {
    let pick = |kind: &str, want: &dyn Fn(&models::Info) -> bool| -> String {
        dirs.first(kind, |p| want(&models::classify(p))).map(|f| f.0).unwrap_or_default()
    };
    let kind = if avatar { "avatar" } else { "editing" };
    if m.refiner.is_empty() {
        m.refiner = pick("diffusion_models", &|i| i.role == "refiner" && i.kind == kind);
    }
    if m.lightvae.is_empty() {
        m.lightvae = pick("vae", &|i| i.family == "lightvae");
    }
    if avatar {
        if m.audio_vae.is_empty() {
            m.audio_vae = pick("vae", &|i| i.family == "dac");
        }
        if m.wav2vec.is_empty() {
            m.wav2vec = pick("audio_encoders", &|i| i.family == "w2v");
        }
    }
}

pub fn family_name(f: &str) -> &'static str {
    match f {
        "qwen" => "Qwen-Image 2.1",
        "moss" => "MOSS-Image",
        "h3" => "MiniMax-H3-Image",
        "h3v" => "MiniMax H3 audio-video",
        "krea" => "Krea 2",
        "ideogram" => "Ideogram 4.6",
        "ksr" => "Kandinsky ImageSR 2.0",
        "vidu" => "Vidu S3",
        "wan22" => "Wan2.2 VAE",
        "lightvae" => "LightVAE (Wan2.2 decoder)",
        "dac" => "DAC audio VAE",
        "w2v" => "wav2vec2",
        _ => "unknown",
    }
}

/// The inputs a task accepts (what `inputs` of a request may contain).
pub fn task_inputs(task: &TaskCfg, family: &str) -> Value {
    let mut m = serde_json::Map::new();
    if task.kind == "upscale" {
        m.insert("image".into(), json!({"type": "image", "required": true,
                                        "note": "the picture to enhance (x1) or enlarge (params.scale 2 / 4); alpha is dropped"}));
        return Value::Object(m);
    }
    if family == "vidu" {
        m.insert("prompt".into(), json!({"type": "text", "required": true,
                                         "note": "or a timeline in prompt_timeline (Avatar: captions changing at 0.5 s steps)"}));
        m.insert("prompt_timeline".into(), json!({"type": "timeline",
            "note": "[{start, end, prompt}] in seconds (Avatar; the last segment runs to the end), instead of prompt"}));
        m.insert("seconds".into(), json!({"type": "number", "step": 0.5,
            "note": if task.kind == "avatar" { "clip length in 0.5 s steps (default: the audio's length, floored)" }
                    else { "limit on the source length (default: the whole video)" }}));
        if task.kind == "avatar" {
            m.insert("image".into(), json!({"type": "image", "required": true, "note": "the portrait: the first frame (alpha dropped)"}));
            m.insert("audio".into(), json!({"type": "audio", "required": true, "note": "the speech (any ffmpeg-readable file), at least `seconds` long"}));
            m.insert("images".into(), json!({"type": "images", "max": 3, "note": "identity references (optional)"}));
            m.insert("ref_timeline".into(), json!({"type": "timeline",
                "note": "[{start, images: [..up to 3]}]: identity references changing at those times, instead of images"}));
        } else {
            m.insert("video".into(), json!({"type": "video", "required": true, "note": "the source (resampled to 24 fps)"}));
            m.insert("images".into(), json!({"type": "images", "max": 2, "note": "reference images (default: the source's first frame)"}));
        }
        return Value::Object(m);
    }
    m.insert("prompt".into(), json!({"type": "text", "required": true}));
    if family != "h3" && family != "h3v" && family != "ideogram" {
        m.insert("negative_prompt".into(), json!({"type": "text", "note": "used when cfg != 1"}));
    }
    match task.kind.as_str() {
        "image-edit" => {
            m.insert("images".into(), json!({"type": "images", "min": 1, "max": task.max_images.max(1)}));
        }
        "control" => {
            m.insert("color_map".into(), json!({"type": "image", "note": "colour-region map (nearest resize)"}));
            m.insert("depth_map".into(), json!({"type": "image", "note": "depth map; at least one of the two maps"}));
        }
        "layout" => {
            m.insert("layout".into(), json!({"type": "layout", "note": "boxes {label: object|character|text, caption, text, palette, x0, y0, x1, y1} in [0, 1]"}));
            m.insert("layout_meta".into(), json!({"type": "text", "note": "comma separated summary.meta tags"}));
        }
        "text-to-video" => {
            m.insert("seconds".into(), json!({"type": "number", "min": 1, "max": 20}));
        }
        _ => {}
    }
    if inpaint_family(family) && ["text-to-image", "image-edit", "control", "layout"].contains(&task.kind.as_str()) {
        m.insert("init_image".into(), json!({"type": "image", "note": "img2img / inpainting start image (the output size follows it; `denoise` sets how much changes)"}));
        m.insert("mask".into(), json!({"type": "mask", "note": "inpainting: white = regenerate, black = keep (needs init_image)"}));
    }
    Value::Object(m)
}

/// Families whose engine pipeline takes an init image and a mask (img2img / inpainting).
pub fn inpaint_family(family: &str) -> bool {
    family == "qwen" || family == "moss" || family == "krea" || family == "ideogram"
}

/// Families run through the engine's general samplers / schedules (and LoRAs).
pub fn sampled_family(family: &str) -> bool {
    family == "qwen" || family == "moss" || family == "krea" || family == "ideogram"
}

/// Families without classifier-free guidance (one DiT pass per step, no negative prompt).
pub fn cfg_free_family(family: &str) -> bool {
    family == "h3" || family == "h3v" || family == "ideogram" || family == "vidu"
}

/// Family defaults of the run-time parameters (requests override them).
pub fn family_defaults(family: &str) -> Value {
    let prec = Precision::default_for(family);
    match family {
        "qwen" => json!({
            "steps": 8, "cfg": 1.0, "sampler": "euler", "scheduler": "flowmatch", "eta": 1.0, "resolution": 1024, "denoise": 1.0,
            "precision": prec,
            "params": {"mu": null, "shift_terminal": 0.02, "mask_grow": 0, "mask_blur": 8, "mask_composite": true},
        }),
        "moss" => json!({
            "steps": 30, "cfg": 3.0, "sampler": "euler", "scheduler": "moss", "eta": 1.0, "resolution": 1024, "denoise": 1.0,
            "precision": prec,
            "params": {"shift": 5.0, "uncond_skip": [22], "slg_layers": [], "slg_scale": 0.0, "slg_start": 0.0, "slg_end": 1.0,
                       "edit_format": "moss_edit", "ref_max_edge": 1024, "ref_max_pixels": 1048576,
                       "te_image_pixels": 147456, "image_strength": 1.0,
                       "control_strength": 1.0, "control_start": 0.0, "control_end": 1.0,
                       "mask_grow": 0, "mask_blur": 8, "mask_composite": true},
        }),
        // Krea 2 Turbo (distilled: 8 steps, no CFG, fixed shift 1.15); a Raw checkpoint gets 28 steps / cfg 5.5 in
        // effective_defaults. cfg is the standard scale (Krea's guidance_scale g = cfg - 1).
        "krea" => json!({
            "steps": 8, "cfg": 1.0, "sampler": "euler", "scheduler": "krea", "eta": 1.0, "resolution": 1024, "denoise": 1.0,
            "precision": prec,
            "params": {"mu": null, "distilled": null, "mask_grow": 0, "mask_blur": 8, "mask_composite": true},
        }),
        // Ideogram 4.6 dev: CFG-free, the official V4_6_TURBO_12 preset (12 steps of the resolution-aware logit-normal
        // schedule mu 1.25, std 2.25, alpha 0.25); edits restore the unchanged pixels (snapback)
        "ideogram" => json!({
            "steps": 12, "cfg": 1.0, "sampler": "euler", "scheduler": "ideogram", "eta": 1.0, "resolution": 1024, "denoise": 1.0,
            "precision": prec,
            "params": {"mu": 1.25, "std": 2.25, "alpha": 0.25, "snapback": true,
                       "mask_grow": 0, "mask_blur": 8, "mask_composite": true},
        }),
        "ksr" => json!({"precision": prec, "params": {"scale": 4, "creativity": 4, "t": null, "overlap": 0.25}}),
        "h3" => json!({"steps": 6, "resolution": 1024, "precision": prec, "params": {"min_area": 2048}}),
        "h3v" => json!({"steps": 8, "precision": prec,
                        "params": {"seconds": 5.0, "short_edge": 768, "shift": 12.0, "audio_shift": 3.0}}),
        // Vidu S3: fixed few-step schedules (backbone 3 / 2 steps per chunk, refiner one); the official 512 preset
        "vidu" => json!({"precision": prec, "params": {"preset": "512", "max_seconds": 60.0}}),
        _ => json!({}),
    }
}

const MASK_GROW_DOC: &str = "inpainting: grow the mask by this many pixels (negative: shrink)";
const MASK_BLUR_DOC: &str = "inpainting: feather the mask edge over about this many pixels (gaussian, sigma = mask_blur / 2)";
const MASK_COMPOSITE_DOC: &str = "inpainting: paste the original pixels back outside the (feathered) mask after decoding";

/// Descriptions of the family parameters (shown by /studio/describe).
pub fn family_params_doc(family: &str) -> Value {
    match family {
        "qwen" => json!({
            "mu": "exponential time shift of the schedule (null = resolution dependent, official)",
            "shift_terminal": "flowmatch: terminal sigma stretch (0 = off)",
            "mask_grow": MASK_GROW_DOC, "mask_blur": MASK_BLUR_DOC, "mask_composite": MASK_COMPOSITE_DOC,
        }),
        "moss" => json!({
            "shift": "schedule shift (moss scheduler and the static shift of the others)",
            "uncond_skip": "blocks skipped in the negative pass (official [22])",
            "slg_layers": "skip-layer guidance blocks", "slg_scale": "skip-layer guidance scale (0 = off)",
            "slg_start": "SLG from this fraction of the steps", "slg_end": "SLG until this fraction",
            "edit_format": "image-edit reference layout: moss_edit | aitk | aitk_joint",
            "ref_max_edge": "moss_edit: long-edge limit of each reference", "ref_max_pixels": "aitk: area limit of each reference",
            "te_image_pixels": "aitk: area of the images the text encoder sees", "image_strength": "aitk: attention multiplier of those image tokens",
            "control_strength": "control maps strength", "control_start": "control from this fraction", "control_end": "control until this fraction",
            "mask_grow": MASK_GROW_DOC, "mask_blur": MASK_BLUR_DOC, "mask_composite": MASK_COMPOSITE_DOC,
        }),
        "krea" => json!({
            "mu": "exponential time shift of the schedule (null: 1.15 for the distilled Turbo checkpoint, resolution dependent 0.5 .. 1.15 for Raw)",
            "distilled": "Turbo (few-step distilled) schedule: true / false (null = from the checkpoint name)",
            "mask_grow": MASK_GROW_DOC, "mask_blur": MASK_BLUR_DOC, "mask_composite": MASK_COMPOSITE_DOC,
        }),
        "ideogram" => json!({
            "mu": "logit-normal schedule mean at 512 x 512 (official 1.25)",
            "std": "logit-normal schedule spread (official 2.25)",
            "alpha": "mean shift per log of the pixel count relative to 512 x 512 (official 0.25)",
            "snapback": "image-edit at the first reference's size: restore the pixels the edit did not change (official on)",
            "mask_grow": MASK_GROW_DOC, "mask_blur": MASK_BLUR_DOC, "mask_composite": MASK_COMPOSITE_DOC,
        }),
        "ksr" => json!({
            "scale": "1 (enhance at the same size), 2 or 4",
            "creativity": "0 .. 8: how much new detail the one step adds (4 = the official default)",
            "t": "raw timestep instead of creativity (one of the 26 baked values, e.g. 0.15)",
            "overlap": "tile overlap fraction (official 0.25)",
        }),
        "h3" => json!({"min_area": "side of the smallest generation area (official 2048: smaller canvases generate larger and resize back)"}),
        "h3v" => json!({"seconds": "clip length (frames 17n+5 at 24 fps)", "short_edge": "canvas short edge",
                        "shift": "video schedule shift", "audio_shift": "audio schedule shift"}),
        "vidu" => json!({"preset": "backbone area preset: 384 | 512 | 768 | 360p | 480p | 540p | 720p | 1080p (the output has twice its sides)",
                         "max_seconds": "longest clip a request may ask for"}),
        _ => json!({}),
    }
}

// ------------------------------------------------------------------ validation

/// A model set checked against its files: model paths and the family they belong to.
#[derive(Debug, Clone)]
pub struct Resolved {
    pub family: &'static str,
    pub dit: PathBuf,
    /// empty for Kandinsky ImageSR (no text encoder)
    pub te: PathBuf,
    pub vae: PathBuf,
    pub audio_vae: Option<PathBuf>,
    /// Vidu S3: refiner, LightVAE decoder, wav2vec2 (Avatar)
    pub refiner: Option<PathBuf>,
    pub lightvae: Option<PathBuf>,
    pub wav2vec: Option<PathBuf>,
    /// (entry, path) in order: the engine's LoRA slots
    pub loras: Vec<(LoraEntry, PathBuf)>,
    pub pe: Option<PeModel>,
    /// the LoRA that widens the embedder for colour / depth control (MOSS), by name
    pub control_lora: Option<String>,
    /// transformer blocks of the DiT (a per-block acceleration list must have this many; 0 = not known)
    pub blocks: u32,
}

/// The prompt enhancer of a model set.
#[derive(Debug, Clone)]
pub struct PeModel {
    pub path: PathBuf,
    /// Qwen3.5 (its tokenizer and thinking template), else Qwen3-VL
    pub qwen35: bool,
    /// a GGUF LLM
    pub gguf: bool,
    /// GGUF: its vision projector (the mmproj GGUF next to it), named in the engine job
    pub mmproj: Option<PathBuf>,
    /// takes images (safetensors: its vision tower; GGUF: an mmproj was found)
    pub vision: bool,
}

fn file_name(p: &Path) -> String {
    p.file_name().map(|f| f.to_string_lossy().into_owned()).unwrap_or_default()
}

/// The prompt-enhancer model: a Qwen3-VL / Qwen3.5 LLM with an lm_head, looked for in text_encoders, llm and the other
/// model folders; a GGUF one with the mmproj that goes with it (see models::mmproj_for).
pub fn resolve_pe(dirs: &ModelDirs, name: &str) -> Result<PeModel> {
    let p = dirs.resolve("text_encoders", name).ok_or_else(|| anyhow!("pe.model {name} not found"))?;
    pe_model_at(&p).with_context(|| format!("pe.model {name}"))
}

/// A language model file the engine generates text with (a Qwen3-VL / Qwen3.5 with its lm_head; a GGUF one with the
/// mmproj that goes with it).
pub fn pe_model_at(p: &Path) -> Result<PeModel> {
    let c = models::te_caps(p);
    if !c.lm_head {
        if c.gguf {
            let what = models::classify(p).what;
            bail!("{}", if what.is_empty() { "not a GGUF language model the engine runs".to_string() } else { what });
        }
        bail!("{} has no lm_head (not a chat model)", file_name(p));
    }
    let mmproj = if c.gguf { models::mmproj_for(p) } else { None };
    Ok(PeModel { path: p.to_owned(), qwen35: c.qwen35, gguf: c.gguf, mmproj, vision: c.vision })
}

pub fn resolve(d: &Instance) -> Result<Resolved> {
    if !TASKS.contains(&d.task.kind.as_str()) {
        bail!("unknown task type {} (one of {})", d.task.kind, TASKS.join(", "));
    }
    let dirs = &d.dirs();
    let need = |kind: &str, name: &str, what: &str| -> Result<PathBuf> {
        if name.is_empty() {
            bail!("models.{what} is not set");
        }
        dirs.resolve(kind, name).ok_or_else(|| anyhow!("models.{what}: {name} not found in {kind} folders"))
    };
    let dit = need("diffusion_models", &d.models.dit, "dit")?;
    let family = models::family("diffusion_models", &dit);
    if family.is_empty() {
        bail!("{} is not a supported diffusion model (Qwen-Image 2.1, MOSS-Image, MiniMax H3, Krea 2, Ideogram 4.6, Kandinsky ImageSR 2.0, Vidu S3)", file_name(&dit));
    }
    if !family_tasks(family).contains(&d.task.kind.as_str()) {
        bail!("{} ({}) cannot serve task {}; it serves {}", file_name(&dit), family_name(family), d.task.kind,
              family_tasks(family).join(", "));
    }
    let te = if family == "ksr" {
        PathBuf::new()  // prompt-free: the text conditioning is baked into the transformer
    } else {
        let te = need("text_encoders", &d.models.te, "te")?;
        let caps = models::te_caps(&te);
        if !models::te_fits(family, &caps) {
            bail!("text encoder {} does not fit {} ({})", file_name(&te), family_name(family), match family {
                "qwen" | "ideogram" => "needs Qwen3-VL-8B",
                "moss" => "needs Qwen3.5-9B",
                "krea" => "needs Qwen3-VL-4B",
                "vidu" => "needs T5Gemma 9B-9B (its encoder)",
                _ => "needs the 50-layer Qwen3-VL-32B of MiniMax H3 (or a full Qwen3-VL-32B)",
            });
        }
        // edits show the reference images to the text encoder: a llama.cpp GGUF one needs its mmproj next to it
        if d.task.kind == "image-edit" && !caps.vision && family != "ideogram" {
            bail!("text encoder {} has no vision tower for image-edit (a llama.cpp GGUF needs its mmproj GGUF in the same folder)",
                  file_name(&te));
        }
        te
    };
    let vae = need("vae", &d.models.vae, "vae")?;
    let vf = models::family("vae", &vae);
    if vf != models::vae_family_for(family) {
        bail!("VAE {} is {} (needs a {} VAE)", file_name(&vae), if vf.is_empty() { "of no known family" } else { family_name(vf) },
              if family == "ideogram" { "FLUX.2" } else if family == "vidu" { "Wan2.2" } else { family_name(family) });
    }
    let (mut refiner, mut lightvae, mut wav2vec) = (None, None, None);
    if family == "vidu" {
        let kind = models::classify(&dit).kind;
        if d.task.kind != vidu_task(kind) {
            bail!("{} is a Vidu S3 {} backbone: it serves task {}", file_name(&dit), if kind == "avatar" { "Avatar" } else { "Editing" }, vidu_task(kind));
        }
        let r = need("diffusion_models", &d.models.refiner, "refiner")?;
        let ri = models::classify(&r);
        if ri.role != "refiner" || ri.kind != kind {
            bail!("refiner {} is not the Vidu S3 {} refiner", file_name(&r), if kind == "avatar" { "Avatar" } else { "Editing" });
        }
        let l = need("vae", &d.models.lightvae, "lightvae")?;
        if models::family("vae", &l) != "lightvae" {
            bail!("lightvae {} is not the LightVAE Wan2.2 decoder (Vidu-S3 lightvae/decoder.safetensors)", file_name(&l));
        }
        if kind == "avatar" {
            let w = need("audio_encoders", &d.models.wav2vec, "wav2vec")?;
            if models::family("audio_encoders", &w) != "w2v" {
                bail!("wav2vec {} is not a wav2vec2 checkpoint", file_name(&w));
            }
            wav2vec = Some(w);
        }
        refiner = Some(r);
        lightvae = Some(l);
    }
    let audio_vae = if family == "vidu" && wav2vec.is_some() {
        let p = need("vae", &d.models.audio_vae, "audio_vae")?;
        if models::family("vae", &p) != "dac" {
            bail!("audio_vae {} is not the Vidu S3 DAC audio VAE", file_name(&p));
        }
        Some(p)
    } else if family == "h3v" {
        let p = need("vae", &d.models.audio_vae, "audio_vae")?;
        if models::family("vae", &p) != "h3a" {
            bail!("audio_vae {} is not the MiniMax H3 audio VAE", file_name(&p));
        }
        Some(p)
    } else {
        None
    };
    let mut loras = Vec::new();
    let mut control_lora = None;
    let mut names = std::collections::HashSet::new();
    for l in &d.models.loras {
        if family == "h3" || family == "h3v" || family == "ksr" || family == "vidu" {
            bail!("{} has no LoRA support in the engine", family_name(family));
        }
        let mut e = l.clone();
        if e.file.is_empty() {
            bail!("a LoRA entry has no file");
        }
        if e.name.is_empty() {
            e.name = Path::new(&e.file).file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        }
        if !names.insert(e.name.clone()) {
            bail!("two LoRAs are named {}", e.name);
        }
        let p = dirs.resolve("loras", &e.file).ok_or_else(|| anyhow!("LoRA {} not found in the model folders", e.file))?;
        let lf = models::family("loras", &p);
        if !lf.is_empty() && lf != family {
            bail!("LoRA {} is for {}, the diffusion model is {}", e.file, family_name(lf), family_name(family));
        }
        if family == "moss" && models::classify(&p).kind == "control" {
            control_lora = Some(e.name.clone());
        }
        loras.push((e, p));
    }
    if d.task.kind == "control" && control_lora.is_none() {
        bail!("task control needs the MOSS-Image colour-depth control LoRA in models.loras");
    }
    let pe = match &d.pe {
        Some(pc) if !pc.model.is_empty() => Some(resolve_pe(dirs, &pc.model)?),
        _ => None,
    };
    if d.max_active == 0 {
        bail!("max_active must be at least 1");
    }
    let blocks = models::dit_blocks(&dit);
    Ok(Resolved { family, dit, te, vae, audio_vae, refiner, lightvae, wav2vec, loras, pe, control_lora, blocks })
}

/// What a setup takes (`/studio/describe`, a switch's result): the task, the models, the LoRAs and every run-time
/// parameter with its default.
pub fn describe(d: &Instance, r: &Resolved) -> Value {
    let defaults = effective_defaults(d, r.family);
    json!({
        "name": d.name,
        // (the program's own version, for a front end to show)
        "backend_version": crate::home::VERSION,
        "family": r.family,
        "family_name": family_name(r.family),
        "mode": d.mode,
        "max_active": if d.mode == Mode::Single { 1 } else { d.max_active },
        "task": {"type": d.task.kind, "inputs": task_inputs(&d.task, r.family)},
        "models": {
            "dit": file_name(&r.dit), "te": file_name(&r.te), "vae": file_name(&r.vae),
            "audio_vae": r.audio_vae.as_ref().map(|p| file_name(p)),
            "refiner": r.refiner.as_ref().map(|p| file_name(p)),
            "lightvae": r.lightvae.as_ref().map(|p| file_name(p)),
            "wav2vec": r.wav2vec.as_ref().map(|p| file_name(p)),
        },
        "loras": r.loras.iter().map(|(e, p)| json!({"name": e.name, "file": file_name(p), "strength": e.strength,
                                                    "enabled": e.enabled, "control": r.control_lora.as_deref() == Some(e.name.as_str())})).collect::<Vec<_>>(),
        "samplers": ["euler", "euler_ancestral", "heun", "dpmpp_2m", "lcm"],
        "schedulers": schedulers(r.family),
        "custom_sigmas": sampled_family(r.family),
        "features": {"img2img": inpaint_family(r.family), "inpaint": inpaint_family(r.family)},
        "precision": {"types": ["auto", "bf16", "fp16", "int8", "fp8", "int4"], "stages": Precision::stages(r.family),
                      "attention": ["bf16", "int8"]},
        "accel": crate::accel::describe(r.family, r.blocks, defaults["steps"].as_u64().unwrap_or(1) as u32,
                                        &serde_json::from_value(defaults["accel"].clone()).unwrap_or_default()),
        "defaults": defaults,
        "params": family_params_doc(r.family),
        "pe": {"available": r.pe.is_some(), "model": r.pe.as_ref().map(|p| file_name(&p.path)),
               "vision": r.pe.as_ref().is_some_and(|p| p.vision)},
    })
}

/// The diffusion-model families the engine runs.
pub const FAMILIES: &[&str] = &["qwen", "moss", "krea", "ideogram", "h3", "h3v", "ksr", "vidu"];

/// What a family takes and defaults to, without a model set: the studio's model pickers and parameter fields read it
/// (a job's own model set is described by /studio/describe).
pub fn family_describe(family: &str) -> Value {
    let mut defaults = family_defaults(family);
    defaults["accel"] = json!(crate::accel::preset("off").unwrap());
    let steps = defaults["steps"].as_u64().unwrap_or(1) as u32;
    json!({
        "family": family,
        "family_name": family_name(family),
        "tasks": family_tasks(family),
        "samplers": if sampled_family(family) { json!(["euler", "euler_ancestral", "heun", "dpmpp_2m", "lcm"]) } else { json!([]) },
        "schedulers": schedulers(family),
        "custom_sigmas": sampled_family(family),
        "features": {"img2img": inpaint_family(family), "inpaint": inpaint_family(family)},
        "precision": {"types": ["auto", "bf16", "fp16", "int8", "fp8", "int4"], "stages": Precision::stages(family),
                      "attention": ["bf16", "int8"]},
        "accel": crate::accel::describe(family, 0, steps, &serde_json::from_value(defaults["accel"].clone()).unwrap_or_default()),
        "defaults": defaults,
        "params": family_params_doc(family),
    })
}

/// A Krea 2 checkpoint named like the distilled Turbo release (its fixed-shift few-step schedule).
pub fn krea_distilled_name(dit: &str) -> bool {
    let n = Path::new(dit).file_name().map(|f| f.to_string_lossy().to_lowercase()).unwrap_or_default();
    !n.contains("raw")
}

pub fn schedulers(family: &str) -> Vec<&'static str> {
    match family {
        "moss" => vec!["moss", "flowmatch", "simple", "normal", "sgm_uniform", "beta", "karras", "exponential", "linear_quadratic"],
        "qwen" => vec!["flowmatch", "simple", "normal", "sgm_uniform", "beta", "karras", "exponential", "linear_quadratic"],
        "krea" => vec!["krea", "flowmatch", "simple", "normal", "sgm_uniform", "beta", "karras", "exponential", "linear_quadratic"],
        "ideogram" => vec!["ideogram"],
        _ => vec![],
    }
}

/// Family defaults overlaid with a setup's own (params merged key by key).
pub fn effective_defaults(d: &Instance, family: &str) -> Value {
    let mut base = family_defaults(family);
    if family == "krea" && !krea_distilled_name(&d.models.dit) {
        // Krea 2 Raw: the official 28 steps and guidance 4.5 (cfg 5.5 here)
        base["steps"] = json!(28);
        base["cfg"] = json!(5.5);
    }
    for (k, v) in &d.defaults {
        if k == "params" || k == "precision" {
            if let (Some(bo), Some(vo)) = (base.get_mut(k).and_then(|b| b.as_object_mut()), v.as_object()) {
                for (pk, pv) in vo {
                    bo.insert(pk.clone(), pv.clone());
                }
                continue;
            }
        }
        base[k] = v.clone();
    }
    // lossy acceleration default: a preset name or an object, shown resolved (off when invalid)
    base["accel"] = json!(crate::accel::Accel::from_default(base.get("accel")).unwrap_or_else(|_| crate::accel::preset("off").unwrap()));
    base
}
