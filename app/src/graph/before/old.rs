//! What the readers of old files know of the kinds of node and the model families as they were: the encoder with a Mode and its decoder, the
//! nodes that ran a family whole, and where the inputs of today's sampler, decoder and latent nodes are.

use super::*;

/// The families an old encoder's Mode named: (key, what it was called).
pub(in crate::graph) const FAMILIES: &[(&str, &str)] =
    &[("qwen", "Qwen-Image 2.1"), ("moss", "MOSS-Image"), ("krea", "Krea 2"), ("anima", "Anima"), ("ideogram", "Ideogram 4.6"), ("h3", "MiniMax H3 图像"), ("h3v", "MiniMax H3 音视频"), ("vidu", "Vidu S3"), ("ksr", "Kandinsky 放大"), ("flashvsr", "FlashVSR+"), ("seedvr", "SeedVR2"),
      ("flux2", "FLUX.2 klein 4B"), ("flux2-9b", "FLUX.2 klein 9B"), ("flux3", "FLUX 3 Image Klein"), ("zimage", "Z-Image"), ("hidream-o1", "HiDream-O1-Image"), ("joyimage", "JoyAI-Image"), ("boogu", "Boogu-Image"), ("qwen-image", "Qwen-Image"), ("qwen-image-edit", "Qwen-Image-Edit"), ("qwen-image-layered", "Qwen-Image-Layered"),
      ("longcat-image", "LongCat-Image"), ("longcat-image-edit", "LongCat-Image-Edit"), ("realrestorer", "RealRestorer"), ("ernie-image", "ERNIE-Image"), ("wan", "Wan"), ("wan5b", "Wan 2.2 TI2V-5B"), ("wan14b", "Wan 2.2 T2V-A14B"), ("wan14b-i2v", "Wan 2.2 I2V-A14B"), ("wan21", "Wan 2.1 T2V"), ("wan21-i2v", "Wan 2.1 I2V 14B"),
      ("wan21-flf", "Wan 2.1 FLF2V 14B"), ("skyreels-r2v", "SkyReels V3 R2V 14B"), ("skyreels-v2v", "SkyReels V3 V2V 14B"), ("skyreels-shot", "SkyReels V3 Shot 14B"), ("wan-animate2", "Wan-Animate-2"), ("scail2", "SCAIL-2"), ("longcat-avatar", "LongCat-Video-Avatar"), ("skyreels-a2v", "SkyReels V3 A2V 19B"), ("wan-dancer", "Wan-Dancer"), ("ltx", "LTX"), ("ltx23", "LTX-2.3"), ("ltx25", "LTX-2.5")];

const NEG_FAMS: &[&str] = &["qwen", "moss", "krea", "anima", "flux2", "flux2-9b", "flux3", "zimage", "hidream-o1", "joyimage", "boogu", "qwen-image", "qwen-image-edit", "qwen-image-layered", "longcat-image", "longcat-image-edit", "realrestorer", "ernie-image", "wan", "wan5b", "wan14b", "wan14b-i2v", "wan21", "wan21-i2v", "wan21-flf", "ltx", "ltx23", "ltx25"];

/// The family an old encoder's Mode names ("" for none).
pub(in crate::graph) fn mode_family(label: &str) -> &'static str {
    FAMILIES.iter().find(|(_, l)| *l == label).map(|(k, _)| *k).unwrap_or("")
}

/// The family whose encoder makes a family's conditions, where the backend has one for several models: FLUX.2's both kleins, Qwen-Image's all
/// four, LongCat-Image's two, Wan's all, LTX's versions.
pub(in crate::graph) fn encoder_family(family: &str) -> &str {
    match family {
        "flux2-9b" => "flux2",
        "qwen-image" | "qwen-image-edit" | "qwen-image-layered" => "qwen",
        "longcat-image-edit" => "longcat-image",
        "wan5b" | "wan14b" | "wan14b-i2v" | "wan21" | "wan21-i2v" | "wan21-flf" | "skyreels-r2v" | "skyreels-v2v" | "skyreels-shot" => "wan",
        "ltx23" | "ltx25" => "ltx",
        "h3v" => "h3",
        f => f,
    }
}

/// Whether a family is guided by a negative prompt.
pub(in crate::graph) fn has_negative(family: &str) -> bool {
    NEG_FAMS.contains(&family)
}

/// Whether an encoder made a family's conditions (the others ran whole).
pub(in crate::graph) fn encodes(family: &str) -> bool {
    !matches!(family, "" | "vidu" | "ksr" | "flashvsr" | "seedvr" | "wan-animate2" | "scail2" | "longcat-avatar" | "wan-dancer")
}

/// The node that runs a family whole.
pub(in crate::graph) fn whole_of(family: &str) -> Option<Op> {
    Some(match family {
        "ksr" | "flashvsr" | "seedvr" => Op::Upscale,
        "wan-animate2" | "scail2" => Op::MoveFigure,
        "longcat-avatar" | "skyreels-a2v" | "vidu" => Op::Avatar,
        "wan-dancer" => Op::DanceFigure,
        _ => return None,
    })
}

/// The Upscale node's families that took videos.
pub(in crate::graph) const UP_VIDEOS: &[&str] = &["flashvsr", "seedvr"];

/// The parts of its model a node set the precision of, and the input whose loader had it before.
pub(in crate::graph) fn precision_stages(op: Op) -> Option<(&'static str, &'static [&'static str])> {
    match op {
        Op::VideoVidu => Some(("model", &["te", "dit", "refiner", "attn"])),
        // (the encoders of before: a file's loaders hand their precision on to them)
        _ if is(op) => def(op).key.starts_with("encode-").then_some(("te", &["te", "vision"])),
        _ if loader::said_of(op).is_some() => loader::said_of(op),
        // (a service had its loader wired to it, as a text generation has)
        _ => def(op).activation().or_else(|| def(op).opens(Opens::Precision)).filter(|m| !m.on.is_empty() || op == Op::LlmServe).map(|m| (if m.on.is_empty() { "te" } else { m.on }, m.stages)),
    }
}

/// The old encoder's inputs, in order.
pub(in crate::graph) mod old_enc {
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

/// The old decoder's inputs.
pub(in crate::graph) mod old_dec {
    pub const LATENT: usize = 0;
    pub const VAE: usize = 1;
    pub const AUDIO_VAE: usize = 2;
    pub const REFINER: usize = 3;
    pub const LIGHT_VAE: usize = 4;
}

/// Where an input of a node of now is (none of that name: nowhere, and no wire goes there).
fn at(op: Op, key: &str) -> usize {
    port(op, key).unwrap_or(usize::MAX)
}

macro_rules! ports {
    ($($module:ident, $op:ident: $($name:ident $key:literal),*;)*) => {
        $(pub(in crate::graph) mod $module {
            // (some are the tests' alone)
            $(#[allow(dead_code)]
            pub fn $name() -> usize {
                super::at(super::Op::$op, $key)
            })*
        })*
    };
}
ports! {
    lmask, LatentMask: latent "latent", mask "mask";
    smp, Sample: model "model", pos "positive", neg "negative", latent "latent";
    dec, VaeDecode: latent "latent", vae "vae";
    venc, VaeEncode: image "image", vae "vae";
}

/// The old decoder's third input, H3 audio-video's audio VAE.
pub(in crate::graph) const OLD_AUDIO_VAE: usize = 2;

pub(super) fn defs(v: &mut Vec<Def>) {
    use Ty::{Audio as A, Image as I, Text as T, Video as Vi};
    const C: Ty = Ty::Clip;
    const V: Ty = Ty::Vae;
    const K: Ty = Ty::Cond;
    const L: Ty = Ty::Latent;
    const MO: Ty = Ty::Model;
    let text = |key: &'static str| W::Text { key, label: key, multiline: true, def: "" };
    let words = |name, key| super::super::defs::widget_in(name, T, key);
    let choice = |key, of, def| W::Combo { key, label: key, src: Src::Fixed(of), def };
    let number = |key, max, step, def| W::Float { key, label: key, min: 0.0, max, step, def };
    v.push(was(
        Op::OldEncode,
        "encode",
        vec![opt("文本编码器", C), opt("VAE", V), opt("image_1", I), opt("image_2", I), opt("image_3", I), opt("image_4", I), opt("image_5", I), opt("视频", Vi), opt("音频", A), opt("音频 VAE", V), opt("语音编码器", V), words("提示词", "prompt"), words("负面提示词", "negative")],
        vec![slot_of("正面条件", K), slot_of("负面条件", K), slot_of("Latent", L)],
        vec![choice("mode", &[], ""), text("prompt"), text("negative"), choice("edit_format", &["moss_edit", "aitk", "aitk_joint"], "moss_edit"), choice("scale", &["1", "2", "4"], "2"), number("seconds", 60.0, 0.5, 5.0), choice("preset", VIDU_PRESETS, "512")],
    ));
    v.push(was(Op::OldDecode, "decode", vec![slot_of("Latent", L), opt("VAE", V), opt("音频 VAE", V), opt("精修模型", MO), opt("轻量 VAE", V)], vec![slot_of("图像", I), slot_of("视频", Vi)], vec![W::Toggle { key: "snapback", label: "snapback", def: true }]));
    let named = |key: &'static str, ty| opt(key, ty).k(key);
    v.push(was(
        Op::VideoH3,
        "video-h3",
        vec![named("model", MO), named("te", C), named("vae", V), named("audio_vae", V), words("prompt", "prompt").k("prompt")],
        vec![slot_of("视频", Vi)],
        vec![text("prompt"), number("width", 4096.0, 16.0, 1024.0), number("height", 4096.0, 16.0, 1024.0), number("seconds", 60.0, 0.5, 5.0), number("steps", 200.0, 1.0, 8.0), W::Int { key: "seed", label: "seed", min: 0.0, max: SEED_MAX, step: 1.0, def: 0.0 }],
    ));
}

pub(super) const VIDU_PRESETS: &[&str] = &["384", "512", "768", "360p", "480p", "540p", "720p", "1080p"];
/// What the edit format of MOSS-Image meant.
pub(super) const EDIT_FORMATS: &[&str] = &["moss_edit", "aitk", "aitk_joint"];

/// What a combo of before held for "the family's own" (Default), as its value now.
pub(in crate::graph) fn combo_default_of(key: &str) -> Option<&'static str> {
    match key {
        "edit_format" => Some("moss_edit"),
        "preset" => Some("512"),
        "accel" => Some("关"),
        _ => None,
    }
}

/// The names of the reference pictures' inputs.
const PICTURE_KEYS: [&str; 10] = ["image_1", "image_2", "image_3", "image_4", "image_5", "image_6", "image_7", "image_8", "image_9", "image_10"];

/// Reference pictures image_1 … image_n: image_2 on shows once image_1 is wired.
pub(super) fn pictures(n: usize) -> Vec<SlotDef> {
    PICTURE_KEYS[..n].iter().enumerate().map(|(i, k)| SlotDef { optional: true, grow: i > 0, ..slot_of(k, Ty::Image) }.k(k)).collect()
}
