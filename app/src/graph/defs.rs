//! The node kinds. Generation is ComfyUI's: loaders (Load Model with its LoRAs, Load Text Encoder, Load VAE) hand models
//! on; each model family has its encoder (its words and reference pictures become the positive and negative
//! conditions; colour / depth maps are pictures too); Empty Latent and VAE Encode make latents, Latent Mask puts a mask on
//! one; Sampler samples one (its latent can go into another sampler); VAE Decode makes the pictures. The backend runs these
//! nodes as they are wired (see `remote`). Families the engine runs only as a whole (Kandinsky Upscale, H3 Audio-Video, Vidu S3)
//! have one node each. The sampler and the latent nodes follow the family of the model the sampler runs. The rest are
//! local nodes, ComfyUI's: loaders of a file in the inputs folder, preview and save, scaling, cropping, masks, text,
//! frames. What flows between nodes is a list: a node works on each item.

use std::sync::OnceLock;

use serde_json::{Value, json};

use crate::form;
use crate::ops;

use super::Params;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Ty {
    Image,
    Mask,
    Text,
    Video,
    Audio,
    /// A diffusion model with its LoRAs (Load Model).
    Model,
    /// A text encoder (Load Text Encoder).
    Clip,
    /// A VAE, an audio VAE or an audio encoder (Load VAE).
    Vae,
    /// What an encoder made of the words (and reference pictures) for one side of the guidance.
    Cond,
    Latent,
    /// Numbers (Int, Float, a picture's size…): what a number widget's input takes.
    Number,
    /// True or false (ComfyUI's BOOLEAN): what a switch's input takes.
    Bool,
    /// Anything (Preview's input); as an output, what came in (a switch's: the type of what it picks).
    Any,
}

impl Ty {
    pub fn name(self) -> &'static str {
        match self {
            Ty::Image => "图像",
            Ty::Mask => "遮罩",
            Ty::Text => "文本",
            Ty::Video => "视频",
            Ty::Audio => "音频",
            Ty::Model => "模型",
            Ty::Clip => "文本编码器",
            Ty::Vae => "VAE",
            Ty::Cond => "条件",
            Ty::Latent => "Latent",
            Ty::Number => "数值",
            Ty::Bool => "布尔",
            Ty::Any => "任意",
        }
    }

    /// Whether what an output of type `self` carries can go into an input of type `to`: a number or a true / false into
    /// a text is written out, a true / false into a number is 1 or 0; an output of any type (a switch's) goes anywhere,
    /// what it carries is checked when it runs.
    pub fn fits(self, to: Ty) -> bool {
        self == to || to == Ty::Any || self == Ty::Any || (matches!(self, Ty::Number | Ty::Bool) && to == Ty::Text) || (self == Ty::Bool && to == Ty::Number)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct SlotDef {
    pub name: &'static str,
    pub ty: Ty,
    pub optional: bool,
    /// The model families that use it (empty: every one). A slot of another family is hidden unless something is
    /// wired to it.
    pub fams: &'static [&'static str],
    /// The widget it feeds, drawn on that widget's row (ComfyUI's widget input): wired, the value comes from the wire.
    pub widget: Option<&'static str>,
    /// Shows only once the input before it is wired (image_2 after image_1, …).
    pub grow: bool,
    /// A number or text widget's input made for it (every Int / Float / Text widget has one, see `sockets`). Like
    /// every widget's input, its dot shows only while it is wired or a wire is let go over its widget.
    pub socket: bool,
    /// A generation node's: what the backend's node calls it.
    pub key: &'static str,
}

const fn slot(name: &'static str, ty: Ty) -> SlotDef {
    SlotDef { name, ty, optional: false, fams: &[], widget: None, grow: false, socket: false, key: "" }
}

/// A required input or an output of a type.
pub const fn slot_of(name: &'static str, ty: Ty) -> SlotDef {
    slot(name, ty)
}

/// An input that takes anything, or an output of what came in.
pub const fn slot_any(name: &'static str) -> SlotDef {
    slot(name, Ty::Any)
}

impl SlotDef {
    /// The backend's name of it.
    const fn k(self, key: &'static str) -> SlotDef {
        SlotDef { key, ..self }
    }
}

const fn opt(name: &'static str, ty: Ty) -> SlotDef {
    SlotDef { optional: true, ..slot(name, ty) }
}

const fn opt_in(name: &'static str, ty: Ty, fams: &'static [&'static str]) -> SlotDef {
    SlotDef { optional: true, fams, ..slot(name, ty) }
}

const fn widget_in(name: &'static str, ty: Ty, widget: &'static str, fams: &'static [&'static str]) -> SlotDef {
    SlotDef { optional: true, fams, widget: Some(widget), ..slot(name, ty) }
}

impl SlotDef {
    /// Whether the slot is one family `fam` uses ("" = not known yet: every slot shows).
    pub fn used_by(&self, fam: &str) -> bool {
        fam.is_empty() || self.fams.is_empty() || self.fams.contains(&fam)
    }
}

// ---------------------------------------------------------------- model families

/// The families a generation node can follow: (key, what the old encoder's Mode called it).
pub const FAMILIES: &[(&str, &str)] = &[("qwen", "Qwen-Image 2.1"), ("moss", "MOSS-Image"), ("krea", "Krea 2"), ("ideogram", "Ideogram 4.6"), ("h3", "MiniMax H3 图像"), ("h3v", "MiniMax H3 音视频"), ("vidu", "Vidu S3"), ("ksr", "Kandinsky 放大")];

/// The family an old encoder's Mode names ("" for none).
pub fn mode_family(label: &str) -> &'static str {
    FAMILIES.iter().find(|(_, l)| *l == label).map(|(k, _)| *k).unwrap_or("")
}

/// The family a node is of by its kind (an encoder, or a node that runs a family whole): "" for the others.
pub fn op_family(op: Op) -> &'static str {
    match op {
        Op::EncodeQwen => "qwen",
        Op::EncodeMoss => "moss",
        Op::EncodeKrea => "krea",
        Op::EncodeIdeogram => "ideogram",
        Op::EncodeH3 => "h3",
        Op::Upscale => "ksr",
        Op::VideoH3 => "h3v",
        Op::VideoVidu => "vidu",
        _ => "",
    }
}

/// The encoder of a family (None: the family has none, it runs whole).
pub fn encoder_of(family: &str) -> Option<Op> {
    Some(match family {
        "qwen" => Op::EncodeQwen,
        "moss" => Op::EncodeMoss,
        "krea" => Op::EncodeKrea,
        "ideogram" => Op::EncodeIdeogram,
        "h3" | "h3v" => Op::EncodeH3,
        _ => return None,
    })
}

/// The node that runs a family whole.
pub fn whole_of(family: &str) -> Option<Op> {
    Some(match family {
        "ksr" => Op::Upscale,
        "vidu" => Op::VideoVidu,
        _ => return None,
    })
}

/// Whether a node runs on the backend (it hands on what the backend makes, or asks the backend).
pub fn remote_op(op: Op) -> bool {
    matches!(op, Op::LoadModel | Op::LoadTe | Op::LoadVae | Op::EmptyLatent | Op::VaeEncode | Op::LatentMask | Op::Sample | Op::VaeDecode | Op::TextGen | Op::OldEncode | Op::OldDecode) || !op_family(op).is_empty()
}

/// The nodes that ask the backend: what they make comes to this machine (pictures, a video, texts).
pub fn asks_backend(op: Op) -> bool {
    matches!(op, Op::VaeDecode | Op::Upscale | Op::VideoH3 | Op::VideoVidu | Op::TextGen)
}

/// The input of a node the backend calls `key`.
pub fn port(op: Op, key: &str) -> Option<usize> {
    def(op).inputs.iter().position(|s| s.key == key)
}

/// The param a generation node keeps the family it follows in (worked out from the graph, see `refresh_families`).
pub const FAM_KEY: &str = "_fam";

// Which families use what. The widget lists start with "" (the family is not known yet: the widget shows).
const NEG_FAMS: &[&str] = &["qwen", "moss", "krea"];

const W_NEG: &[&str] = &["", "qwen", "moss", "krea"];
const W_SIZE: &[&str] = &["", "qwen", "moss", "krea", "ideogram", "h3", "h3v"];
/// The families whose latents decode to pictures (H3 audio-video's to a video).
const W_PICTURES: &[&str] = &["qwen", "moss", "krea", "ideogram", "h3"];
const W_VIDEO: &[&str] = &["h3v"];
const W_MASK: &[&str] = &["", "qwen", "moss", "krea", "ideogram"];
// (the engine has LoRAs for these; lossy acceleration (step cache / CFG interval) for these)
const W_LORA: &[&str] = &["", "qwen", "moss", "krea", "ideogram"];
const W_ACCEL: &[&str] = &["", "qwen", "moss", "krea", "h3v"];
const W_STEPS: &[&str] = &["", "qwen", "moss", "krea", "ideogram", "h3v"];
const W_SAMPLED: &[&str] = &["", "qwen", "moss", "krea", "ideogram"];

/// Where a combo's choices come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Src {
    Fixed(&'static [&'static str]),
    Samplers,
    Schedulers,
    /// Diffusion models (backbones and refiners).
    Dit,
    Te,
    /// VAEs, audio VAEs and audio encoders.
    Vae,
    /// LoRA files of the node's model's family.
    Lora,
    /// Files in the inputs folder: "image", "video" or "audio".
    Inputs(&'static str),
    /// The lines of another of the node's widgets (a text: Custom Combo's options).
    Lines(&'static str),
    /// The folders in the inputs folder.
    Folders,
}

/// A widget on a node. Numbers are stored as JSON numbers; every widget has a value from the start.
#[derive(Clone, Copy, Debug)]
pub enum W {
    Text {
        key: &'static str,
        label: &'static str,
        multiline: bool,
    },
    Int {
        key: &'static str,
        label: &'static str,
        min: f64,
        max: f64,
        step: f64,
        def: f64,
    },
    Float {
        key: &'static str,
        label: &'static str,
        min: f64,
        max: f64,
        step: f64,
        def: f64,
    },
    Combo {
        key: &'static str,
        label: &'static str,
        src: Src,
        def: &'static str,
    },
    Toggle {
        key: &'static str,
        label: &'static str,
        def: bool,
    },
    Button {
        key: &'static str,
        label: &'static str,
    },
    /// The LoRAs of a Load Model: a row per LoRA (file, strength, remove) and a row to add one. Stored as
    /// `[[file, strength], ...]`.
    Loras {
        key: &'static str,
    },
}

impl W {
    pub fn key(&self) -> &'static str {
        match *self {
            W::Text { key, .. } | W::Int { key, .. } | W::Float { key, .. } | W::Combo { key, .. } | W::Toggle { key, .. } | W::Button { key, .. } | W::Loras { key } => key,
        }
    }
    pub fn label(&self) -> &'static str {
        match *self {
            W::Text { label, .. } | W::Int { label, .. } | W::Float { label, .. } | W::Combo { label, .. } | W::Toggle { label, .. } | W::Button { label, .. } => label,
            W::Loras { .. } => "LoRA",
        }
    }
    /// What an empty text box shows: its name (a prompt's, positive prompt).
    pub fn placeholder(&self) -> &'static str {
        match self {
            W::Text { key: "prompt", .. } => "正面提示词",
            w => w.label(),
        }
    }
    pub fn default_value(&self) -> Value {
        match *self {
            W::Text { key: "prefix", .. } => json!("Korat"),
            W::Text { key: "color", .. } => json!("#000000"),
            W::Text { key: "expression", .. } => json!("a + b"),
            W::Text { key: "f_string", .. } => json!("{a}"),
            W::Text { key, .. } if super::n_image::default_text(key).is_some() => json!(super::n_image::default_text(key)),
            W::Text { .. } => json!(""),
            W::Int { def, .. } | W::Float { def, .. } => json!(def),
            W::Combo { def, .. } => json!(def),
            W::Toggle { def, .. } => json!(def),
            W::Button { .. } => Value::Null,
            W::Loras { .. } => json!([]),
        }
    }
}

/// Where a seed widget keeps whether it is drawn anew after each run (its dice button): randomize, else fixed.
pub const SEED_CONTROL: &str = "control";
pub const SEED_RANDOM: &str = "随机";
pub const SEED_FIXED: &str = "固定";
pub const SEED_MAX: f64 = 9_007_199_254_740_991.0;
/// VAE Decode's preview each step: the sampler's picture of each step is shown while it runs (else only what is decoded at the
/// end). How a request is followed, not what it makes: not sent as an input, not part of the node's key.
pub const STEP_PREVIEW: &str = "step_preview";
/// The acceleration presets of a Load Model.
pub const ACCEL_CHOICES: &[&str] = &["关", "轻", "中", "强"];

/// Image to Mask's channels (Luminance = the grey of the picture, then `ops::CHANNELS` in its order).
pub const MASK_CHANNELS: &[&str] = &["亮度", "红", "绿", "蓝", "透明度"];
/// Mask Math's operations, `ops::MASK_OPS` in its order.
pub const MASK_COMBINE: &[&str] = &["相乘", "相加", "相减", "与", "或", "异或"];
/// Rotate / Flip's turns (clockwise) and flips.
pub const ROTATIONS: &[&str] = &["不转", "顺时针 90°", "180°", "逆时针 90°"];
pub const FLIPS: &[&str] = &["不翻", "左右", "上下"];
/// Stitch: where the second picture goes.
pub const STITCH_SIDES: &[&str] = &["右", "下", "左", "上"];
/// Math's operations and roundings.
pub const MATH_OPS: &[&str] = &["A + B", "A − B", "A × B", "A ÷ B", "较小的", "较大的", "A 的 B 次方", "A 除以 B 的余数"];
pub const ROUNDINGS: &[&str] = &["不取整", "取整", "8 的倍数", "16 的倍数", "64 的倍数"];
/// The largest number Int / Float / Math hold.
pub const NUM_MAX: f64 = 1e12;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Op {
    LoadModel,
    LoadTe,
    LoadVae,
    EncodeQwen,
    EncodeMoss,
    EncodeKrea,
    EncodeIdeogram,
    EncodeH3,
    EmptyLatent,
    VaeEncode,
    LatentMask,
    Sample,
    VaeDecode,
    Upscale,
    VideoH3,
    VideoVidu,
    /// A language model's answer: its thinking and its reply (ComfyUI's TextGenerate).
    TextGen,
    /// (files of before: the one encoder with a Mode, and the decoder; a file read turns them into the nodes of now)
    OldEncode,
    OldDecode,
    LoadImage,
    Preview,
    Save,
    Scale,
    ScaleBy,
    ScalePixels,
    ScaleSide,
    Crop,
    Pad,
    Adjust,
    Blend,
    Composite,
    ImageToMask,
    SolidMask,
    MaskCombine,
    MaskAdjust,
    Text,
    LoadVideo,
    LoadAudio,
    VideoFrames,
    ImageSize,
    Rotate,
    SolidImage,
    Stitch,
    ImageBatch,
    ImagePick,
    MaskToImage,
    MaskBounds,
    Int,
    Float,
    Math,
    // ---- ComfyUI's model-free core nodes (see `more`)
    Switch,
    Branch,
    Not,
    And,
    Or,
    Boolean,
    Seed,
    Expression,
    NumberConvert,
    Resolution,
    ColorPick,
    PreviewText,
    SaveText,
    ListMake,
    ListPick,
    CustomCombo,
    // ---- text (see `n_text`)
    FormatText,
    TextConcat,
    Substring,
    TextLength,
    TextCase,
    TextTrim,
    TextReplace,
    TextContains,
    TextCompare,
    RegexMatch,
    RegexExtract,
    RegexReplace,
    JsonExtract,
    Truncate,
    // ---- images and masks (see `n_image`)
    ImgInvert,
    ImgBlur,
    ImgSharpen,
    Quantize,
    ColorTransfer,
    Morphology,
    Canny,
    AddNoise,
    RgbToYuv,
    YuvToRgb,
    SdrToHdr,
    ColorSpace,
    SplitAlpha,
    JoinAlpha,
    SplitChannels,
    PorterDuff,
    ResizePad,
    PadImage,
    CropToMask,
    CenterCrop,
    RandomCrop,
    TileSplit,
    TileMerge,
    RepeatImage,
    ImageGrid,
    ShuffleImages,
    Dedup,
    TextOverlay,
    SaveAnimated,
    LoadFolder,
    SaveFolder,
    ColorToMask,
    CropMask,
    FeatherMask,
    MaskBatch,
    // ---- audio and video (see `n_media`)
    TrimAudio,
    SplitAudio,
    JoinAudio,
    ConcatAudio,
    MergeAudio,
    AudioVolume,
    EmptyAudio,
    Equalizer,
    SaveAudio,
    CreateVideo,
    VideoParts,
    TrimVideo,
    ConcatVideo,
    CropVideo,
    SampleFrames,
    FrameRange,
    SaveVideo,
}

/// A widget shown only while another widget has one of some values: (widget, the widget it follows, its values).
pub type When = (&'static str, &'static str, &'static [&'static str]);

pub struct Def {
    pub op: Op,
    /// Stable name in the workflow files.
    pub key: &'static str,
    pub title: &'static str,
    pub cat: &'static str,
    pub blurb: &'static str,
    pub inputs: Vec<SlotDef>,
    pub outputs: Vec<SlotDef>,
    pub widgets: Vec<W>,
    pub when: Vec<When>,
    /// Widgets that show only while one of these inputs has a wire (settings of an input that is not there).
    pub wired: Vec<(&'static str, &'static [usize])>,
    pub width: f32,
    /// Shows pictures (or text) under its widgets.
    pub preview: bool,
    /// A run makes what leads to these.
    pub output_node: bool,
}

impl Def {
    /// Whether a widget shows with these wires (a bit per input).
    pub fn shows_wired(&self, key: &str, wired_in: u64) -> bool {
        self.wired.iter().filter(|(w, _)| *w == key).all(|(_, ports)| ports.iter().any(|p| wired_in >> p & 1 == 1))
    }

    /// Whether a widget shows with these values.
    pub fn shows(&self, key: &str, p: &Params) -> bool {
        self.when.iter().filter(|(w, ..)| *w == key).all(|(_, follows, values)| {
            let v = p.get(*follows).map(form::num_text).unwrap_or_default();
            values.contains(&v.as_str())
        })
    }
}

/// The library's categories, in order.
pub const CATEGORIES: &[&str] = &["模型", "编码器", "采样器", "解码器", "图像", "遮罩", "数值", "逻辑", "文本", "工具", "音视频"];

fn int(key: &'static str, label: &'static str, min: f64, max: f64, step: f64, def: f64) -> W {
    W::Int { key, label, min, max, step, def }
}

fn float(key: &'static str, label: &'static str, min: f64, max: f64, step: f64, def: f64) -> W {
    W::Float { key, label, min, max, step, def }
}

/// The old encoder's inputs (files of before), in order.
pub mod old_enc {
    pub const CLIP: usize = 0;
    pub const VAE: usize = 1;
    pub const IMAGE: usize = 2;
    pub const IMAGES: usize = 5;
    pub const VIDEO: usize = 7;
    pub const AUDIO: usize = 8;
    pub const AUDIO_VAE: usize = 9;
    pub const SPEECH: usize = 10;
    pub const PROMPT: usize = 11;
    pub const NEGATIVE: usize = 12;
}

/// The old decoder's inputs (files of before).
pub mod old_dec {
    pub const LATENT: usize = 0;
    pub const VAE: usize = 1;
    pub const AUDIO_VAE: usize = 2;
    pub const REFINER: usize = 3;
    pub const LIGHT_VAE: usize = 4;
}

/// Latent Mask's inputs.
pub mod lmask {
    pub const LATENT: usize = 0;
    pub const MASK: usize = 1;
}

/// Sampler's inputs.
pub mod smp {
    pub const MODEL: usize = 0;
    pub const POS: usize = 1;
    pub const NEG: usize = 2;
    pub const LATENT: usize = 3;
}

/// VAE Decode's inputs.
pub mod dec {
    pub const LATENT: usize = 0;
    pub const VAE: usize = 1;
    /// (of before: H3 audio-video's audio VAE; it goes into the VAE input now)
    pub const OLD_AUDIO_VAE: usize = 2;
    /// (outputs: pictures, a video)
    pub const VIDEO: usize = 1;
}

/// VAE Encode's inputs.
pub mod venc {
    pub const IMAGE: usize = 0;
    pub const VAE: usize = 1;
}

/// What the edit format of MOSS-Image means (the request's params.edit_format).
pub const EDIT_FORMATS: &[&str] = &["moss_edit", "aitk", "aitk_joint"];
/// Vidu S3's area presets (params.preset).
pub const VIDU_PRESETS: &[&str] = &["384", "512", "768", "360p", "480p", "540p", "720p", "1080p"];
/// What a combo of before held for "the family's own" (Default), as its value now.
pub fn combo_default_of(key: &str) -> Option<&'static str> {
    match key {
        "edit_format" => Some("moss_edit"),
        "preset" => Some("512"),
        "accel" => Some("关"),
        _ => None,
    }
}

/// Reference pictures image_1 … image_n: image_2 on shows once image_1 is wired.
fn pictures(n: usize) -> Vec<SlotDef> {
    const KEYS: [&str; 5] = ["image_1", "image_2", "image_3", "image_4", "image_5"];
    (0..n).map(|i| SlotDef { optional: true, grow: i > 0, ..slot(KEYS[i], Ty::Image) }.k(KEYS[i])).collect()
}

fn generation_defs() -> Vec<Def> {
    use Ty::{Audio as A, Clip as C, Cond as K, Image as I, Latent as L, Mask as M, Model as Mo, Text as T, Vae as V, Video as Vi};
    let gen_def = |op, key, title, cat, blurb, inputs, outputs, widgets, when, width| Def { op, key, title, cat, blurb, inputs, outputs, widgets, when, wired: vec![], width, preview: false, output_node: false };
    let fam_when = |keys: &[&'static str], fams: &'static [&'static str]| -> Vec<When> { keys.iter().map(|k| (*k, FAM_KEY, fams)).collect() };
    let prompt = || W::Text { key: "prompt", label: "提示词", multiline: true };
    let negative = || W::Text { key: "negative", label: "负面提示词", multiline: true };
    let seed = || W::Int { key: "seed", label: "种子", min: 0.0, max: SEED_MAX, step: 1.0, def: 0.0 };
    let te = || slot("文本编码器", C).k("te");
    let vae = || opt("VAE", V).k("vae");
    let p_in = || widget_in("提示词", T, "prompt", &[]).k("prompt");
    let n_in = || widget_in("负面提示词", T, "negative", &[]).k("negative");
    let conds = || vec![slot("正条件", K), slot("负条件", K)];
    let mut v = Vec::new();
    // ---- loaders
    v.push(gen_def(
        Op::LoadModel,
        "load-model",
        "模型载入",
        "模型",
        "扩散模型（主干或精修模型）和它的 LoRA（列出的是这个模型系列的）；有损加速、精度在这里设",
        vec![],
        vec![slot("模型", Mo)],
        vec![
            W::Combo { key: "dit", label: "模型", src: Src::Dit, def: "" },
            W::Loras { key: "loras" },
            W::Combo { key: "accel", label: "有损加速", src: Src::Fixed(ACCEL_CHOICES), def: "关" },
            W::Button { key: "advanced", label: "精度 / 加速细调…" },
        ],
        vec![("loras", FAM_KEY, W_LORA), ("accel", FAM_KEY, W_ACCEL)],
        320.0,
    ));
    v.push(gen_def(
        Op::LoadTe,
        "load-te",
        "文本编码器载入",
        "模型",
        "文本编码器（和它看图用的视觉部分）；精度在这里设",
        vec![],
        vec![slot("文本编码器", C)],
        vec![W::Combo { key: "te", label: "文本编码器", src: Src::Te, def: "" }, W::Button { key: "advanced", label: "精度…" }],
        vec![],
        300.0,
    ));
    v.push(gen_def(
        Op::LoadVae,
        "load-vae",
        "VAE 载入",
        "模型",
        "图像 / 视频 VAE、音频 VAE，或 Vidu 说话视频用的语音编码器（wav2vec2）",
        vec![],
        vec![slot("VAE", V)],
        vec![W::Combo { key: "vae", label: "VAE", src: Src::Vae, def: "" }, W::Button { key: "advanced", label: "精度…" }],
        vec![],
        300.0,
    ));
    // ---- encoders, one per family
    let mut inputs = vec![te(), vae()];
    inputs.extend(pictures(5));
    inputs.extend([p_in(), n_in()]);
    v.push(gen_def(Op::EncodeQwen, "encode-qwen", "Qwen-Image 编码器", "编码器", "提示词和参考图变成正负条件（参考图经文本编码器和 VAE）", inputs, conds(), vec![prompt(), negative()], vec![], 340.0));
    let mut inputs = vec![te(), vae()];
    inputs.extend(pictures(5));
    inputs.extend([opt("颜色图", I).k("color"), opt("深度图", I).k("depth"), p_in(), n_in()]);
    const MOSS_PICTURES: &[usize] = &[2, 3, 4, 5, 6];
    const MOSS_MAPS: &[usize] = &[7, 8];
    v.push(Def {
        wired: vec![("edit_format", MOSS_PICTURES), ("control_strength", MOSS_MAPS), ("control_start", MOSS_MAPS), ("control_end", MOSS_MAPS)],
        ..gen_def(
            Op::EncodeMoss,
            "encode-moss",
            "MOSS-Image 编码器",
            "编码器",
            "提示词、参考图、颜色图 / 深度图变成正负条件（颜色图 / 深度图要模型载入里加控制 LoRA）",
            inputs,
            conds(),
            vec![
                prompt(),
                negative(),
                W::Combo { key: "edit_format", label: "编辑格式", src: Src::Fixed(EDIT_FORMATS), def: "moss_edit" },
                W::Button { key: "layout", label: "编辑布局框" },
                W::Float { key: "control_strength", label: "控制强度", min: 0.0, max: 2.0, step: 0.05, def: 1.0 },
                W::Float { key: "control_start", label: "控制开始", min: 0.0, max: 1.0, step: 0.01, def: 0.0 },
                W::Float { key: "control_end", label: "控制结束", min: 0.0, max: 1.0, step: 0.01, def: 1.0 },
            ],
            vec![],
            340.0,
        )
    });
    v.push(gen_def(Op::EncodeKrea, "encode-krea", "Krea 2 编码器", "编码器", "提示词变成正负条件", vec![te(), p_in(), n_in()], conds(), vec![prompt(), negative()], vec![], 320.0));
    let mut inputs = vec![te(), vae()];
    inputs.extend(pictures(4));
    inputs.push(p_in());
    const IDEO_PICTURES: &[usize] = &[2, 3, 4, 5];
    v.push(Def {
        wired: vec![("snapback", IDEO_PICTURES)],
        ..gen_def(Op::EncodeIdeogram, "encode-ideogram", "Ideogram 编码器", "编码器", "提示词和参考图变成条件", inputs, vec![slot("正条件", K)], vec![prompt(), W::Toggle { key: "snapback", label: "还原没改的地方", def: true }], vec![], 320.0)
    });
    v.push(gen_def(Op::EncodeH3, "encode-h3", "H3 编码器", "编码器", "提示词变成条件（H3 图像和音视频）", vec![te(), p_in()], vec![slot("正条件", K)], vec![prompt()], vec![], 320.0));
    // ---- latents
    v.push(gen_def(
        Op::EmptyLatent,
        "empty-latent",
        "空 Latent",
        "编码器",
        "定大小的空 Latent：从纯噪声画；批量是一次画几张（种子依次加一）",
        vec![],
        vec![slot("Latent", L)],
        vec![
            W::Int { key: "width", label: "宽度", min: 64.0, max: 4096.0, step: 16.0, def: 1024.0 },
            W::Int { key: "height", label: "高度", min: 64.0, max: 4096.0, step: 16.0, def: 1024.0 },
            W::Float { key: "seconds", label: "时长（秒）", min: 1.0, max: 20.0, step: 0.5, def: 5.0 },
            W::Int { key: "batch_size", label: "批量", min: 1.0, max: 64.0, step: 1.0, def: 1.0 },
        ],
        [fam_when(&["width", "height"], W_SIZE), fam_when(&["seconds"], W_VIDEO)].concat(),
        260.0,
    ));
    v.push(gen_def(Op::VaeEncode, "vae-encode", "VAE 编码", "编码器", "图变成 Latent（图生图、局部重绘的起点）", vec![slot("图像", I).k("image"), slot("VAE", V).k("vae")], vec![slot("Latent", L)], vec![], vec![], 240.0));
    v.push(gen_def(
        Op::LatentMask,
        "latent-mask",
        "Latent 遮罩",
        "编码器",
        "局部重绘：只重画遮罩里的地方",
        vec![slot("Latent", L).k("latent"), slot("遮罩", M).k("mask")],
        vec![slot("Latent", L)],
        vec![
            W::Int { key: "mask_blur", label: "羽化", min: 0.0, max: 256.0, step: 1.0, def: 8.0 },
            W::Int { key: "mask_grow", label: "扩展", min: -256.0, max: 256.0, step: 1.0, def: 0.0 },
            W::Toggle { key: "mask_composite", label: "保留遮罩外原图", def: true },
        ],
        fam_when(&["mask_blur", "mask_grow", "mask_composite"], W_MASK),
        260.0,
    ));
    // ---- sampler
    let mut when = fam_when(&["steps"], W_STEPS);
    when.extend(fam_when(&["cfg"], W_NEG));
    when.extend(fam_when(&["sampler", "scheduler", "sigmas"], W_SAMPLED));
    v.push(gen_def(
        Op::Sample,
        "sample",
        "采样器",
        "采样器",
        "用模型和正负条件采样 Latent；采样过的 Latent 可以再接一个采样器（高清修复、换模型精修）；不接 Latent 就照参考图的尺寸画",
        vec![slot("模型", Mo).k("model"), slot("正条件", K).k("positive"), opt_in("负条件", K, NEG_FAMS).k("negative"), opt("Latent", L).k("latent")],
        vec![slot("Latent", L)],
        vec![
            seed(),
            W::Int { key: "steps", label: "步数", min: 1.0, max: 200.0, step: 1.0, def: 20.0 },
            W::Float { key: "cfg", label: "CFG", min: 0.0, max: 30.0, step: 0.1, def: 1.0 },
            W::Combo { key: "sampler", label: "采样器", src: Src::Samplers, def: "euler" },
            W::Combo { key: "scheduler", label: "调度器", src: Src::Schedulers, def: "simple" },
            W::Text { key: "sigmas", label: "手写调度", multiline: false },
            W::Float { key: "denoise", label: "降噪", min: 0.01, max: 1.0, step: 0.01, def: 1.0 },
        ],
        when,
        320.0,
    ));
    v.push(Def {
        preview: true,
        output_node: true,
        ..gen_def(
            Op::VaeDecode,
            "vae-decode",
            "VAE 解码",
            "解码器",
            "Latent 变成图（H3 音视频：带声音的视频）；这里向后端要结果",
            // (one VAE, wired: H3 audio-video's video VAE or its audio VAE, the backend finds the other)
            vec![slot("Latent", L).k("latent"), slot("VAE", V).k("vae")],
            vec![SlotDef { fams: W_PICTURES, ..slot("图像", I) }, SlotDef { fams: W_VIDEO, ..slot("视频", Vi) }],
            vec![W::Toggle { key: STEP_PREVIEW, label: "每步预览", def: true }],
            // (the families whose sampler has a picture of each step)
            fam_when(&[STEP_PREVIEW], W_SAMPLED),
            320.0,
        )
    });
    // ---- families the engine runs whole
    v.push(Def {
        preview: true,
        output_node: true,
        ..gen_def(
            Op::Upscale,
            "upscale-ksr",
            "Kandinsky 放大",
            "采样器",
            "Kandinsky ImageSR 放大一张图",
            vec![opt("模型", Mo).k("model"), vae(), slot("图像", I).k("image")],
            vec![slot("图像", I)],
            vec![W::Combo { key: "scale", label: "倍数", src: Src::Fixed(&["1", "2", "4"]), def: "2" }, W::Int { key: "creativity", label: "创意度", min: 0.0, max: 8.0, step: 1.0, def: 4.0 }, seed()],
            vec![],
            300.0,
        )
    });
    v.push(Def {
        preview: true,
        output_node: true,
        // (of before: a file read turns it into a chain of the nodes above; not in the library)
        ..gen_def(
            Op::VideoH3,
            "video-h3",
            "H3 音视频",
            "",
            "",
            vec![slot("模型", Mo).k("model"), opt("文本编码器", C).k("te"), vae(), opt("音频 VAE", V).k("audio_vae"), p_in()],
            vec![slot("视频", Vi)],
            vec![
                prompt(),
                W::Int { key: "width", label: "宽度", min: 64.0, max: 4096.0, step: 16.0, def: 1024.0 },
                W::Int { key: "height", label: "高度", min: 64.0, max: 4096.0, step: 16.0, def: 1024.0 },
                W::Float { key: "seconds", label: "时长（秒）", min: 0.5, max: 60.0, step: 0.5, def: 5.0 },
                W::Int { key: "steps", label: "步数", min: 1.0, max: 200.0, step: 1.0, def: 8.0 },
                seed(),
            ],
            vec![],
            320.0,
        )
    });
    let mut inputs = vec![slot("模型", Mo).k("model"), opt("精修模型", Mo).k("refiner"), opt("文本编码器", C).k("te"), vae(), opt("音频 VAE", V).k("audio_vae"), opt("语音编码器", V).k("speech"), opt("轻量解码 VAE", V).k("lightvae")];
    inputs.extend(pictures(3));
    inputs.extend([opt("视频", Vi).k("video"), opt("音频", A).k("audio"), p_in()]);
    v.push(Def {
        preview: true,
        output_node: true,
        ..gen_def(
            Op::VideoVidu,
            "video-vidu",
            "Vidu S3",
            "采样器",
            "语音 + 人像做说话视频（image_1 是人像），或编辑一段视频",
            inputs,
            vec![slot("视频", Vi)],
            vec![
                prompt(),
                W::Toggle { key: "whole", label: "用整段音频 / 视频", def: true },
                W::Float { key: "seconds", label: "时长（秒）", min: 0.5, max: 60.0, step: 0.5, def: 5.0 },
                W::Combo { key: "preset", label: "分辨率档", src: Src::Fixed(VIDU_PRESETS), def: "512" },
                seed(),
            ],
            vec![("seconds", "whole", &["false"])],
            340.0,
        )
    });
    // ---- a language model (ComfyUI's TextGenerate): its thinking and its reply; what they feed shows them as they
    // come, and runs once the whole answer is in
    let mut inputs = vec![te()];
    inputs.extend(pictures(4));
    inputs.extend([widget_in("提示词", T, "prompt", &[]).k("prompt"), widget_in("系统提示词", T, "system", &[]).k("system")]);
    v.push(Def {
        output_node: true,
        ..gen_def(
            Op::TextGen,
            "text-gen",
            "文本生成",
            "文本",
            "语言模型回答提示词，思考和回复分两个输出；模型目录（Qwen3.5 / Qwen4）跑在 korat-llm 上，带 lm_head 的单文件（Qwen3.5 / Qwen3-VL）能看图",
            inputs,
            vec![slot("思考", T), slot("回复", T)],
            vec![
                prompt(),
                W::Text { key: "system", label: "系统提示词", multiline: true },
                W::Toggle { key: "thinking", label: "思考", def: true },
                W::Int { key: "max_tokens", label: "最大长度", min: 1.0, max: 131072.0, step: 256.0, def: 4096.0 },
                W::Float { key: "temperature", label: "温度", min: 0.0, max: 2.0, step: 0.05, def: 1.0 },
                W::Float { key: "top_p", label: "Top P", min: 0.0, max: 1.0, step: 0.05, def: 0.95 },
                W::Int { key: "top_k", label: "Top K", min: 0.0, max: 1000.0, step: 1.0, def: 20.0 },
                seed(),
                W::Button { key: "advanced", label: "精度 / 加速…" },
            ],
            vec![],
            340.0,
        )
    });
    // ---- of before (a file read turns them into the nodes above; not in the library)
    v.push(gen_def(
        Op::OldEncode,
        "encode",
        "编码器（旧）",
        "",
        "",
        vec![
            opt("文本编码器", C),
            opt("VAE", V),
            opt("image_1", I),
            opt("image_2", I),
            opt("image_3", I),
            opt("image_4", I),
            opt("image_5", I),
            opt("视频", Vi),
            opt("音频", A),
            opt("音频 VAE", V),
            opt("语音编码器", V),
            widget_in("提示词", T, "prompt", &[]),
            widget_in("负面提示词", T, "negative", &[]),
        ],
        vec![slot("正条件", K), slot("负条件", K), slot("Latent", L)],
        vec![
            W::Combo { key: "mode", label: "模式", src: Src::Fixed(&[]), def: "" },
            prompt(),
            negative(),
            W::Combo { key: "edit_format", label: "编辑格式", src: Src::Fixed(EDIT_FORMATS), def: "moss_edit" },
            W::Combo { key: "scale", label: "倍数", src: Src::Fixed(&["1", "2", "4"]), def: "2" },
            W::Float { key: "seconds", label: "时长（秒）", min: 0.5, max: 60.0, step: 0.5, def: 5.0 },
            W::Combo { key: "preset", label: "分辨率档", src: Src::Fixed(VIDU_PRESETS), def: "512" },
        ],
        vec![],
        340.0,
    ));
    v.push(gen_def(
        Op::OldDecode,
        "decode",
        "解码器（旧）",
        "",
        "",
        vec![slot("Latent", L), opt("VAE", V), opt("音频 VAE", V), opt("精修模型", Mo), opt("轻量解码 VAE", V)],
        vec![slot("图像", I), slot("视频", Vi)],
        vec![W::Toggle { key: "snapback", label: "还原没改的地方", def: true }],
        vec![],
        320.0,
    ));
    v
}

/// The inputs a scaling node takes and gives: a picture and (if any) its mask, which follows it.
fn scaled_io() -> (Vec<SlotDef>, Vec<SlotDef>) {
    (vec![slot("图像", Ty::Image), opt("遮罩", Ty::Mask)], vec![slot("图像", Ty::Image), slot("遮罩", Ty::Mask)])
}

fn build_defs() -> Vec<Def> {
    use Ty::{Audio as A, Image as I, Mask as M, Text as T, Video as V};
    let mut v = generation_defs();
    let local = |op, key, title, cat, blurb, inputs, outputs, widgets| Def { op, key, title, cat, blurb, inputs, outputs, widgets, when: vec![], wired: vec![], width: 280.0, preview: false, output_node: false };
    let loader = |op, key, title, blurb, ty: Ty, kind: &'static str, label| Def {
        preview: true,
        width: 300.0,
        ..local(
            op,
            key,
            title,
            if ty == I { "图像" } else { "音视频" },
            blurb,
            vec![],
            if ty == I { vec![slot("图像", I), slot("遮罩", M)] } else { vec![slot(ty.name(), ty)] },
            vec![W::Combo { key: kind, label, src: Src::Inputs(kind), def: "" }, W::Button { key: "upload", label: "上传…" }],
        )
    };
    v.push(loader(Op::LoadImage, "load-image", "加载图像", "输入文件夹里的一张图；拖进来、⌘V 或上传就换成它；双击图涂遮罩", I, "image", "图像"));
    v.push(Def { preview: true, output_node: true, width: 300.0, ..local(Op::Preview, "preview", "预览", "图像", "看接进来的东西：图、遮罩、视频、音频或文本", vec![slot("输入", Ty::Any)], vec![], vec![]) });
    v.push(Def {
        preview: true,
        output_node: true,
        width: 300.0,
        ..local(
            Op::Save,
            "save",
            "保存",
            "图像",
            "存进输出文件夹，名字是 前缀_00001_.png（前缀里可以写子文件夹，如 人像/Korat）",
            vec![opt("图像", I), opt("视频", V), opt("文本", T)],
            vec![],
            vec![W::Text { key: "prefix", label: "文件名前缀", multiline: false }],
        )
    });
    let method = || W::Combo { key: "method", label: "缩放方法", src: Src::Fixed(&ops::METHODS), def: "lanczos" };
    let (si, so) = scaled_io();
    v.push(local(
        Op::Scale,
        "scale",
        "缩放",
        "图像",
        "缩放到宽高；接了遮罩就跟着变",
        si.clone(),
        so.clone(),
        vec![method(), int("width", "宽度", 0.0, 16384.0, 8.0, 1024.0), int("height", "高度", 0.0, 16384.0, 8.0, 1024.0), W::Toggle { key: "crop", label: "居中裁成这个比例", def: false }],
    ));
    v.push(local(Op::ScaleBy, "scale-by", "按系数缩放", "图像", "按系数缩放", si.clone(), so.clone(), vec![method(), float("scale_by", "系数", 0.01, 8.0, 0.05, 0.5)]));
    v.push(local(Op::ScalePixels, "scale-pixels", "缩放到总像素", "图像", "缩放到这么多百万像素，比例不变", si.clone(), so.clone(), vec![method(), float("megapixels", "百万像素", 0.01, 16.0, 0.05, 1.0)]));
    v.push(local(Op::ScaleSide, "scale-side", "缩放最长边", "图像", "最长边缩放到这么长，比例不变", si.clone(), so.clone(), vec![method(), int("side", "最长边", 8.0, 16384.0, 8.0, 1024.0)]));
    v.push(local(
        Op::Crop,
        "crop",
        "裁剪",
        "图像",
        "从 (X, Y) 裁出宽 × 高",
        si.clone(),
        so.clone(),
        vec![int("width", "宽度", 1.0, 16384.0, 8.0, 512.0), int("height", "高度", 1.0, 16384.0, 8.0, 512.0), int("x", "X", 0.0, 16384.0, 8.0, 0.0), int("y", "Y", 0.0, 16384.0, 8.0, 0.0)],
    ));
    v.push(local(
        Op::Pad,
        "pad",
        "扩边",
        "图像",
        "四边加宽，新地方进遮罩（扩图用）",
        si,
        so,
        vec![int("left", "左", 0.0, 4096.0, 8.0, 0.0), int("top", "上", 0.0, 4096.0, 8.0, 0.0), int("right", "右", 0.0, 4096.0, 8.0, 256.0), int("bottom", "下", 0.0, 4096.0, 8.0, 0.0), int("feathering", "羽化", 0.0, 4096.0, 1.0, 40.0)],
    ));
    v.push(local(
        Op::Adjust,
        "adjust",
        "调整",
        "图像",
        "模糊、锐化、亮度、对比度、饱和度、反色，按这个顺序做；默认值什么都不变",
        vec![slot("图像", I)],
        vec![slot("图像", I)],
        vec![
            float("blur", "模糊", 0.0, 64.0, 0.5, 0.0),
            float("sharpen", "锐化", 0.0, 5.0, 0.05, 0.0),
            float("brightness", "亮度", -1.0, 1.0, 0.02, 0.0),
            float("contrast", "对比度", 0.0, 3.0, 0.02, 1.0),
            float("saturation", "饱和度", 0.0, 3.0, 0.02, 1.0),
            W::Toggle { key: "invert", label: "反色", def: false },
        ],
    ));
    v.push(local(
        Op::Blend,
        "blend",
        "混合",
        "图像",
        "两张图按比例混合；接了遮罩只混遮罩里的地方",
        vec![slot("底图", I), slot("上层", I), opt("遮罩", M)],
        vec![slot("图像", I)],
        vec![W::Combo { key: "blend_mode", label: "混合模式", src: Src::Fixed(&ops::BLEND_MODES), def: "normal" }, float("factor", "上层比例", 0.0, 1.0, 0.01, 0.5)],
    ));
    v.push(local(
        Op::Composite,
        "composite",
        "合成",
        "图像",
        "把上层贴到底图的 (X, Y)，可按遮罩",
        vec![slot("底图", I), slot("上层", I), opt("遮罩", M)],
        vec![slot("图像", I)],
        vec![int("x", "X", -16384.0, 16384.0, 8.0, 0.0), int("y", "Y", -16384.0, 16384.0, 8.0, 0.0), W::Toggle { key: "resize_source", label: "上层缩放到底图大小", def: false }],
    ));
    v.push(local(Op::ImageToMask, "image-to-mask", "图像转遮罩", "遮罩", "图的一个通道当遮罩", vec![slot("图像", I)], vec![slot("遮罩", M)], vec![W::Combo { key: "channel", label: "通道", src: Src::Fixed(MASK_CHANNELS), def: "亮度" }]));
    v.push(local(
        Op::SolidMask,
        "solid-mask",
        "纯色遮罩",
        "遮罩",
        "一整块同样的值",
        vec![],
        vec![slot("遮罩", M)],
        vec![float("value", "值", 0.0, 1.0, 0.01, 1.0), int("width", "宽度", 1.0, 16384.0, 8.0, 1024.0), int("height", "高度", 1.0, 16384.0, 8.0, 1024.0)],
    ));
    v.push(local(
        Op::MaskCombine,
        "mask-combine",
        "遮罩运算",
        "遮罩",
        "遮罩2 放在 (X, Y) 和遮罩做运算",
        vec![slot("遮罩", M), slot("遮罩2", M)],
        vec![slot("遮罩", M)],
        vec![W::Combo { key: "operation", label: "运算", src: Src::Fixed(MASK_COMBINE), def: "相乘" }, int("x", "X", -16384.0, 16384.0, 8.0, 0.0), int("y", "Y", -16384.0, 16384.0, 8.0, 0.0)],
    ));
    v.push(local(
        Op::MaskAdjust,
        "mask-adjust",
        "遮罩处理",
        "遮罩",
        "阈值、扩展、羽化、反转，按这个顺序做；默认值什么都不变",
        vec![slot("遮罩", M)],
        vec![slot("遮罩", M)],
        vec![float("threshold", "阈值", 0.0, 1.0, 0.01, 0.0), int("grow", "扩展", -512.0, 512.0, 1.0, 0.0), float("feather", "羽化", 0.0, 128.0, 0.5, 0.0), W::Toggle { key: "invert", label: "反转", def: false }],
    ));
    v.push(Def {
        width: 320.0,
        ..local(
            Op::Text,
            "text",
            "文本",
            "文本",
            "一段文字；{1} {2} 换成接进来的文本（没写就接在后面）；「每行一条」把每一行变成一条",
            vec![opt("文本1", T), opt("文本2", T)],
            vec![slot("文本", T)],
            vec![W::Text { key: "text", label: "文本", multiline: true }, W::Toggle { key: "split", label: "每行一条", def: false }],
        )
    });
    v.push(loader(Op::LoadVideo, "load-video", "加载视频", "输入文件夹里的一个视频；拖进来或上传就换成它", V, "video", "视频"));
    v.push(loader(Op::LoadAudio, "load-audio", "加载音频", "输入文件夹里的一段音频；拖进来或上传就换成它", A, "audio", "音频"));
    v.push(local(
        Op::VideoFrames,
        "video-frames",
        "视频取帧",
        "音视频",
        "从起始帧起每隔几帧取一帧（起始帧负数从结尾数，-1 = 最后一帧；要 ffmpeg）",
        vec![slot("视频", V)],
        vec![slot("图像", I)],
        vec![int("start", "起始帧", -100000.0, 100000.0, 1.0, 0.0), int("every", "每隔几帧", 1.0, 10000.0, 1.0, 1.0), int("max", "最多几帧", 1.0, 512.0, 1.0, 1.0)],
    ));
    // ---- images, ComfyUI's common ones
    let n = Ty::Number;
    v.push(Def {
        width: 240.0, ..local(Op::ImageSize, "image-size", "获取图像尺寸", "图像", "图的宽、高（每张一个），和一共几张", vec![slot("图像", I)], vec![slot("宽度", n), slot("高度", n), slot("数量", n)], vec![])
    });
    let (si, so) = scaled_io();
    v.push(local(
        Op::Rotate,
        "rotate",
        "旋转 / 翻转",
        "图像",
        "先转再翻；接了遮罩就跟着变",
        si,
        so,
        vec![W::Combo { key: "rotate", label: "旋转", src: Src::Fixed(ROTATIONS), def: "不转" }, W::Combo { key: "flip", label: "翻转", src: Src::Fixed(FLIPS), def: "不翻" }],
    ));
    v.push(local(
        Op::SolidImage,
        "solid-image",
        "纯色图像",
        "图像",
        "一张纯色的图；颜色写 #RRGGBB",
        vec![],
        vec![slot("图像", I)],
        vec![int("width", "宽度", 1.0, 16384.0, 8.0, 1024.0), int("height", "高度", 1.0, 16384.0, 8.0, 1024.0), W::Text { key: "color", label: "颜色", multiline: false }],
    ));
    v.push(local(
        Op::Stitch,
        "stitch",
        "拼接",
        "图像",
        "第二张拼到第一张的一边；对齐尺寸就把它缩放到一样高（左右）或一样宽（上下），空出来的地方是白的",
        vec![slot("图像", I), slot("图像2", I)],
        vec![slot("图像", I)],
        vec![W::Combo { key: "side", label: "拼到", src: Src::Fixed(STITCH_SIDES), def: "右" }, W::Toggle { key: "match", label: "对齐尺寸", def: true }, int("spacing", "间距", 0.0, 1024.0, 2.0, 0.0)],
    ));
    const BATCH: [&str; 5] = ["图像1", "图像2", "图像3", "图像4", "图像5"];
    v.push(Def {
        width: 220.0, ..local(Op::ImageBatch, "image-batch", "合并图像", "图像", "几串图接成一串，按接口的顺序", (0..5).map(|i| SlotDef { optional: i > 0, grow: i > 0, ..slot(BATCH[i], I) }).collect(), vec![slot("图像", I)], vec![])
    });
    v.push(Def {
        width: 240.0,
        ..local(
            Op::ImagePick,
            "image-pick",
            "取出图像",
            "图像",
            "从一串图里取出几张：起始 0 是第一张，负数从结尾数（-1 是最后一张）",
            vec![slot("图像", I)],
            vec![slot("图像", I)],
            vec![int("start", "起始", -4096.0, 4096.0, 1.0, 0.0), int("count", "张数", 1.0, 4096.0, 1.0, 1.0)],
        )
    });
    v.push(Def { width: 220.0, ..local(Op::MaskToImage, "mask-to-image", "遮罩转图像", "遮罩", "遮罩变成黑白图", vec![slot("遮罩", M)], vec![slot("图像", I)], vec![]) });
    v.push(Def {
        width: 240.0,
        ..local(
            Op::MaskBounds,
            "mask-bounds",
            "遮罩范围",
            "遮罩",
            "遮罩盖住的地方的外框（再往外扩几像素）：接到裁剪就能只裁出这块；空遮罩是整张图",
            vec![slot("遮罩", M)],
            vec![slot("X", n), slot("Y", n), slot("宽度", n), slot("高度", n)],
            vec![int("padding", "外扩", 0.0, 4096.0, 8.0, 0.0)],
        )
    });
    // ---- numbers
    v.push(Def { width: 220.0, ..local(Op::Int, "int", "整数", "数值", "一个整数，可以接到多个节点的数值上", vec![], vec![slot("数值", n)], vec![int("value", "值", -NUM_MAX, NUM_MAX, 1.0, 0.0)]) });
    v.push(Def { width: 220.0, ..local(Op::Float, "float", "小数", "数值", "一个小数，可以接到多个节点的数值上", vec![], vec![slot("数值", n)], vec![float("value", "值", -NUM_MAX, NUM_MAX, 0.01, 0.0)]) });
    v.push(Def {
        width: 260.0,
        ..local(
            Op::Math,
            "math",
            "计算",
            "数值",
            "A 和 B 算一下，结果可以取整到倍数（如宽高取 16 的倍数）",
            vec![],
            vec![slot("结果", n)],
            vec![
                float("a", "A", -NUM_MAX, NUM_MAX, 0.01, 0.0),
                float("b", "B", -NUM_MAX, NUM_MAX, 0.01, 1.0),
                W::Combo { key: "op", label: "运算", src: Src::Fixed(MATH_OPS), def: "A × B" },
                W::Combo { key: "round", label: "取整", src: Src::Fixed(ROUNDINGS), def: "不取整" },
            ],
        )
    });
    super::more::defs(&mut v);
    super::n_text::defs(&mut v);
    super::n_image::defs(&mut v);
    super::n_media::defs(&mut v);
    for d in &mut v {
        sockets(d);
    }
    v
}

/// Every number, text, switch and list-of-choices widget an input of its own (ComfyUI's widget inputs), after the
/// node's own inputs: the number sockets, then the text ones, the switches', the choices' (files keep their ports). A
/// value wired in is the widget's (a choice: a text, one of its choices).
fn sockets(d: &mut Def) {
    for pass in 0..4 {
        for w in d.widgets.clone() {
            let (key, label, ty, at) = match w {
                W::Int { key, label, .. } | W::Float { key, label, .. } => (key, label, Ty::Number, 0),
                W::Text { key, label, .. } => (key, label, Ty::Text, 1),
                // (preview each step: how a request is followed, not a value)
                W::Toggle { key, label, .. } if key != STEP_PREVIEW => (key, label, Ty::Bool, 2),
                W::Combo { key, label, src: Src::Fixed(_) | Src::Samplers | Src::Schedulers, .. } if key != "accel" => (key, label, Ty::Text, 3),
                _ => continue,
            };
            if at != pass || d.inputs.iter().any(|s| s.widget == Some(key)) {
                continue;
            }
            d.inputs.push(SlotDef { optional: true, widget: Some(key), socket: true, key, ..slot(label, ty) });
        }
    }
}

/// A number wired into widget `w`: an integer widget's rounded; outside what the widget takes it is refused.
pub fn wired_number(w: &W, v: f64) -> Result<f64, String> {
    let (min, max, int) = match *w {
        W::Int { min, max, .. } => (min, max, true),
        W::Float { min, max, .. } => (min, max, false),
        _ => return Err(format!("「{}」不接数值", w.label())),
    };
    let v = if int { v.round() } else { v };
    if !v.is_finite() || v < min || v > max {
        return Err(format!("「{}」接进来的 {} 不在 {}–{} 里", w.label(), number_text(v), number_text(min), number_text(max)));
    }
    Ok(v)
}

/// A number as it is written out (no trailing zeros; a whole number without a point).
pub fn number_text(v: f64) -> String {
    if !v.is_finite() {
        return v.to_string();
    }
    let r = (v * 1e6).round() / 1e6;
    if r == 0.0 { "0".into() } else { format!("{r}") }
}

pub fn defs() -> &'static [Def] {
    static DEFS: OnceLock<Vec<Def>> = OnceLock::new();
    DEFS.get_or_init(build_defs)
}

pub fn def(op: Op) -> &'static Def {
    defs().iter().find(|d| d.op == op).expect("every op has a definition")
}

pub fn op_of(key: &str) -> Option<Op> {
    defs().iter().find(|d| d.key == key).map(|d| d.op)
}
