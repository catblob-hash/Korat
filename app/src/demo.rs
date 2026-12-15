//! Demo scenes for screenshots without a backend: made-up instances and model families, pictures drawn here (or
//! `KORAT_DEMO_IMAGE`), runs made up as they go.
//!
//! Scenes: home (the instance manager), connect (an instance's backend version), setup-* (making an instance, at each
//! step of a new machine), graph (an open instance: tabs, a run half
//! way, LoRAs and several pictures on nodes), graph-run (a run from scratch, to watch it finish), graph-menu (the add
//! menu), graph-search (the node search for a loose wire), graph-edit (a picture's mask in the editor), graph-advanced
//! (a node's precision and acceleration), graph-combo (the LoRA picker), graph-far (zoomed out), graph-empty (a new tab),
//! graph-pack (the second chain packed, the loaders in a group, two nodes selected), graph-pack-open (inside the pack),
//! graph-snap (a loose wire snapped to the input that takes it).

use std::sync::Arc;

use serde_json::{Value, json};

use crate::app::{App, InImage, Instance, Job, TabMeta};
use crate::conn::{ConnSettings, Link, Mode};
use crate::graph::{self, Graph, Op};
use crate::{imgops, jobs, pics};

/// The upscaler as korat-serve describes it: one picture in, no text encoder, no sampling settings, no LoRAs.
fn upscaler() -> Value {
    json!({
        "name": "srtest", "version": 1, "family": "ksr", "family_name": "Kandinsky ImageSR 2.0", "mode": "single", "max_active": 1,
        "task": {"type": "upscale", "inputs": {"image": {"type": "image", "required": true, "note": "the picture to enhance (x1) or enlarge (params.scale 2 / 4); alpha is dropped"}}},
        "features": {"img2img": false, "inpaint": false},
        "models": {"dit": "Kandinsky-ImageSR-2.0-INT8-ConvRot.safetensors", "te": "", "vae": "kandinsky_imagesr2_flux1_vae.safetensors", "audio_vae": null},
        "loras": [],
        "samplers": ["euler", "euler_ancestral", "heun", "dpmpp_2m", "lcm"],
        "schedulers": [],
        "custom_sigmas": false,
        "precision": {"types": ["auto", "bf16", "fp16", "int8", "fp8", "int4"], "stages": ["dit"], "attention": ["bf16", "int8"]},
        "defaults": {"precision": {"dit": {"w": "auto", "a": "auto"}, "attn": "bf16"}, "params": {"scale": 4, "creativity": 4, "t": null, "overlap": 0.25}},
        "params": {"scale": "1 (enhance at the same size), 2 or 4", "creativity": "0 .. 8: how much new detail the one step adds (4 = the official default)",
                   "t": "raw timestep instead of creativity (one of the 26 baked values, e.g. 0.15)", "overlap": "tile overlap fraction (official 0.25)"},
        "pe": {"available": false, "model": null},
    })
}

/// Vidu S3 as korat-serve describes it (Avatar or Editing): its own inputs, no sampling settings, no LoRAs.
fn vidu(task: &str) -> Value {
    let avatar = task == "avatar";
    let mut inputs = json!({"prompt": {"type": "text", "required": true}, "prompt_timeline": {"type": "timeline"}, "seconds": {"type": "number", "step": 0.5}});
    if avatar {
        inputs["image"] = json!({"type": "image", "required": true});
        inputs["audio"] = json!({"type": "audio", "required": true});
        inputs["images"] = json!({"type": "images", "max": 3});
    } else {
        inputs["video"] = json!({"type": "video", "required": true});
        inputs["images"] = json!({"type": "images", "max": 2});
    }
    json!({
        "name": "vidu", "version": 1, "family": "vidu", "family_name": "Vidu S3", "mode": "single", "max_active": 1,
        "task": {"type": task, "inputs": inputs},
        "features": {"img2img": false, "inpaint": false},
        "models": {"dit": if avatar { "vidu_s3_avatar_mini_int8.safetensors" } else { "vidu_s3_edit_mini_int8.safetensors" }, "te": "t5gemma_vidu.safetensors", "vae": "Wan2.2_VAE.safetensors",
                   "audio_vae": if avatar { json!("dac_vidu.safetensors") } else { Value::Null }, "refiner": if avatar { "vidu_s3_avatar_refiner.safetensors" } else { "vidu_s3_edit_refiner.safetensors" },
                   "lightvae": "lightvae_decoder.safetensors", "wav2vec": if avatar { json!("wav2vec2_base.safetensors") } else { Value::Null }},
        "loras": [],
        "samplers": ["euler", "euler_ancestral", "heun", "dpmpp_2m", "lcm"],
        "schedulers": [],
        "custom_sigmas": false,
        "precision": {"types": ["auto", "bf16", "fp16", "int8", "fp8", "int4"], "stages": ["te", "dit", "refiner"], "attention": ["bf16", "int8"]},
        "defaults": {"precision": {"te": {"w": "auto", "a": "bf16"}, "dit": {"w": "auto", "a": "auto"}, "refiner": {"w": "auto", "a": "auto"}, "attn": "bf16"}, "params": {"preset": "512", "max_seconds": 60.0}},
        "params": {"preset": "backbone area preset: 384 | 512 | 768 | 360p | 480p | 540p | 720p | 1080p", "max_seconds": "longest clip accepted"},
        "pe": {"available": false, "model": null},
    })
}

/// What a machine with every family on it lists for the model pickers: the files of its model directories by what
/// they are (the backend reads their headers; the ones it does not run are not listed).
fn machine_models() -> Value {
    let dit = |name: &str, folder: &str, family: &str, fam_name: &str, blocks: u32, format: &str, tasks: Value| json!({"name": name, "folder": folder, "role": "dit", "family": family, "family_name": fam_name, "blocks": blocks, "format": format, "tasks": tasks});
    let file = |name: &str, folder: &str, role: &str, family: &str, fam_name: &str, format: &str| json!({"name": name, "folder": folder, "role": role, "family": family, "family_name": fam_name, "format": format});
    json!({
        "diffusion_models": [
            dit("Ray Qwen2.1编辑强化 turbo v1 int8convrot.safetensors", "diffusion_models", "qwen", "Qwen-Image 2.1", 32, "int8 convrot", json!(["text-to-image", "image-edit"])),
            dit("moss_image_sft_int8_convrot.safetensors", "diffusion_models", "moss", "MOSS-Image", 42, "int8 convrot", json!(["text-to-image", "image-edit", "control", "layout"])),
            dit("MOSS-Image-SFT-FP8.safetensors", "diffusion_models", "moss", "MOSS-Image", 42, "fp8", json!(["text-to-image", "image-edit", "control", "layout"])),
            dit("krea2_turbo_int8_convrot.safetensors", "diffusion_models", "krea", "Krea 2", 28, "int8 convrot", json!(["text-to-image"])),
            dit("krea2_turbo_bf16.safetensors", "diffusion_models", "krea", "Krea 2", 28, "bf16", json!(["text-to-image"])),
            dit("minimax_h3_image_pruned_int8_convrot.safetensors", "diffusion_models", "h3", "MiniMax-H3-Image", 50, "int8 convrot", json!(["text-to-image"])),
            dit("Kandinsky-ImageSR-2.0-INT8-ConvRot.safetensors", "diffusion_models", "ksr", "Kandinsky ImageSR 2.0", 0, "int8 convrot", json!(["upscale"])),
            dit("Kandinsky-ImageSR-2.0-bf16.safetensors", "diffusion_models", "ksr", "Kandinsky ImageSR 2.0", 0, "bf16", json!(["upscale"])),
            dit("Kandinsky-ImageSR-2.0-W4A8-ConvRot.safetensors", "diffusion_models", "ksr", "Kandinsky ImageSR 2.0", 0, "w4a8 convrot", json!(["upscale"])),
            dit("ideogram_4.6_fp8.safetensors", "diffusion_models", "ideogram", "Ideogram 4.6", 48, "fp8", json!(["text-to-image", "image-edit"])),
            dit("minimax_h3_video_int8_convrot.safetensors", "diffusion_models", "h3v", "MiniMax-H3 video", 50, "int8 convrot", json!(["text-to-video"])),
            json!({"name": "vidu_s3_avatar_mini_int8.safetensors", "folder": "diffusion_models", "role": "dit", "kind": "avatar", "family": "vidu", "family_name": "Vidu S3", "blocks": 40, "format": "int8", "tasks": ["avatar"]}),
            json!({"name": "vidu_s3_avatar_refiner.safetensors", "folder": "diffusion_models", "role": "refiner", "kind": "avatar", "family": "vidu", "family_name": "Vidu S3", "blocks": 40, "format": "bf16"}),
            json!({"name": "vidu_s3_edit_mini_int8.safetensors", "folder": "diffusion_models", "role": "dit", "kind": "edit", "family": "vidu", "family_name": "Vidu S3", "blocks": 40, "format": "int8", "tasks": ["video-edit"]}),
            json!({"name": "vidu_s3_edit_refiner.safetensors", "folder": "diffusion_models", "role": "refiner", "kind": "edit", "family": "vidu", "family_name": "Vidu S3", "blocks": 40, "format": "bf16"})
        ],
        "text_encoders": [
            {"name": "qwen3vl_8b_int8_convrot.safetensors", "folder": "text_encoders", "role": "te", "family": "qwen", "family_name": "Qwen-Image 2.1", "format": "int8 convrot", "pe": true, "extra": {"pe": true}},
            {"name": "qwen3.5_9b_bf16.safetensors", "folder": "text_encoders", "role": "te", "family": "moss", "family_name": "MOSS-Image", "format": "bf16", "pe": true, "extra": {"pe": true}},
            {"name": "qwen3vl_4b_bf16.safetensors", "folder": "text_encoders", "role": "te", "family": "krea", "family_name": "Krea 2", "format": "bf16", "pe": false, "extra": {"pe": false}},
            {"name": "t5gemma_vidu.safetensors", "folder": "text_encoders", "role": "te", "family": "vidu", "family_name": "Vidu S3", "format": "bf16", "pe": false, "extra": {"pe": false}}
        ],
        "llm": [
            {"name": "Qwen4-35B-A3B", "folder": "llm", "role": "llm", "family": "", "family_name": "", "format": "qwen4_moe · korat-llm store", "bytes": 47_000_000_000u64},
            {"name": "Qwen3.5-9B", "folder": "llm", "role": "llm", "family": "", "family_name": "", "format": "qwen3_5", "bytes": 19_000_000_000u64}
        ],
        "vae": [
            file("Qwen_Image_2.1_bf16-vae.safetensors", "vae", "vae", "qwen", "Qwen-Image 2.1", "bf16"),
            file("flux2-vae_small.safetensors", "vae", "vae", "moss", "MOSS-Image", "bf16"),
            file("qwen_image_vae.safetensors", "vae", "vae", "krea", "Krea 2", "bf16"),
            file("kandinsky_imagesr2_flux1_vae.safetensors", "vae", "vae", "ksr", "Kandinsky ImageSR 2.0", "bf16"),
            file("Minimax_H3_fp32_AudioVae.safetensors", "vae", "audio_vae", "h3a", "MiniMax H3 audio", "fp32"),
            file("Wan2.2_VAE.safetensors", "vae", "vae", "wan22", "Wan2.2 VAE", "bf16"),
            file("lightvae_decoder.safetensors", "vae", "vae", "lightvae", "LightVAE (Wan2.2 decoder)", "bf16"),
            file("dac_vidu.safetensors", "vae", "audio_vae", "dac", "DAC audio VAE", "fp32")
        ],
        "audio_encoders": [
            file("wav2vec2_base.safetensors", "audio_encoders", "audio_encoder", "w2v", "wav2vec2", "fp32")
        ],
        "loras": [
            {"name": "Qwen2.1_Anything2RealCharacters.safetensors", "folder": "loras", "role": "lora", "family": "qwen", "family_name": "Qwen-Image 2.1", "kind": "", "format": "bf16"},
            {"name": "moss_image_sft_8step_dmd_lora.safetensors", "folder": "loras", "role": "lora", "family": "moss", "family_name": "MOSS-Image", "kind": "", "format": "bf16"},
            {"name": "moss_image_edit_lora_rank_64_bf16.safetensors", "folder": "loras", "role": "lora", "family": "moss", "family_name": "MOSS-Image", "kind": "", "format": "bf16"},
            {"name": "moss_ink_wash_style.safetensors", "folder": "loras", "role": "lora", "family": "moss", "family_name": "MOSS-Image", "kind": "", "format": "fp16"},
            {"name": "moss_image_color_depth_control.safetensors", "folder": "loras", "role": "lora", "family": "moss", "family_name": "MOSS-Image", "kind": "control", "format": "bf16"},
            {"name": "krea2_darkbrush.safetensors", "folder": "loras", "role": "lora", "family": "krea", "family_name": "Krea 2", "kind": "", "format": "bf16"}
        ]
    })
}

#[cfg(test)]
pub(crate) fn machine_models_for_tests() -> Value {
    machine_models()
}

/// What a description says about lossy acceleration (backend accel::describe).
fn accel_info(cfg: bool, blocks: u32) -> Value {
    let p = |t: f64, run: u32, start: f64, end: f64| json!({"cache": {"threshold": t, "front": 2, "back": 2, "start": start, "end": 1.0, "max_run": run}, "cfg": {"start": 0.0, "end": end, "every": 1}});
    json!({
        "cache": true, "cfg": cfg, "preset_names": ["off", "light", "medium", "strong"],
        "presets": {"off": {"preset": "off", "cache": {"threshold": 0.0, "front": 1, "back": 0, "start": 0.0, "end": 1.0, "max_run": 0}, "cfg": {"start": 0.0, "end": 1.0, "every": 1}},
                    "light": p(0.08, 2, 0.2, 0.8), "medium": p(0.12, 3, 0.2, 0.6), "strong": p(0.18, 4, 0.15, 0.5)},
        "blocks": blocks,
        "fields": {"cache.threshold": "relative change below which the middle blocks are reused (0 = off)", "cfg.end": "guidance until this fraction of the steps",
                   "cache.blocks": "a threshold per DiT block (exactly blocks entries)", "cache.steps": "a plan per step: c / a / r", "cfg.steps": "a plan per step: f / r / n"},
        "note": "",
    })
}

/// A setup of a family's on a task, as `/studio/describe` describes it.
pub(crate) fn described(family: &str, task: &str) -> Value {
    if family == "ksr" {
        return upscaler();
    }
    if family == "vidu" {
        return vidu(task);
    }
    let mut inputs = json!({"prompt": {"type": "text", "required": true}, "negative_prompt": {"type": "text"}});
    if family != "h3v" {
        inputs["init_image"] = json!({"type": "image"});
        inputs["mask"] = json!({"type": "mask"});
    }
    match task {
        "image-edit" => inputs["images"] = json!({"type": "images", "min": 1, "max": 4}),
        "control" => {
            inputs["color_map"] = json!({"type": "image"});
            inputs["depth_map"] = json!({"type": "image"});
        }
        "layout" => {
            inputs["layout"] = json!({"type": "layout"});
            inputs["layout_meta"] = json!({"type": "text"});
        }
        "text-to-video" => inputs = json!({"prompt": {"type": "text", "required": true}, "seconds": {"type": "number"}}),
        _ => {}
    }
    let (name, fam_name, dit) = match family {
        "qwen" => ("qwen-edit", "Qwen-Image 2.1", "Ray Qwen2.1编辑强化 turbo v1 int8convrot.safetensors"),
        "h3v" => ("h3-video", "MiniMax H3 audio-video", "dasiwa_minimax_h3_ref2va_v5xs_pruned_graviton_turbo_int8.safetensors"),
        "krea" => ("kreatest", "Krea 2", "krea2_turbo_int8_convrot.safetensors"),
        _ => ("moss", "MOSS-Image", "moss_image_sft_int8_convrot.safetensors"),
    };
    if family == "krea" {
        return json!({
            "name": name, "version": 2, "family": family, "family_name": fam_name, "mode": "single", "max_active": 1,
            "task": {"type": task, "inputs": inputs},
            "features": {"img2img": true, "inpaint": true},
            "models": {"dit": dit, "te": "qwen3vl_4b_bf16.safetensors", "vae": "qwen_image_vae.safetensors", "audio_vae": null},
            "loras": [],
            "samplers": ["euler", "euler_ancestral", "heun", "dpmpp_2m", "lcm"],
            "schedulers": ["krea", "flowmatch", "simple", "normal", "sgm_uniform", "beta", "karras", "exponential", "linear_quadratic"],
            "custom_sigmas": true,
            "precision": {"types": ["auto", "bf16", "fp16", "int8", "fp8", "int4"], "stages": ["te", "dit"], "attention": ["bf16", "int8"]},
            "accel": accel_info(true, 28),
            "defaults": {"steps": 8, "cfg": 1.0, "sampler": "euler", "scheduler": "krea", "eta": 1.0, "resolution": 1024, "denoise": 1.0,
                         "precision": {"te": {"w": "auto", "a": "bf16"}, "dit": {"w": "auto", "a": "auto"}, "attn": "bf16"},
                         "params": {"mu": null, "distilled": null, "mask_grow": 0, "mask_blur": 8, "mask_composite": true}},
            "params": {"mu": "exponential time shift of the schedule (null: 1.15 for the distilled Turbo checkpoint)", "distilled": "Turbo (few-step distilled) schedule: true / false (null = from the checkpoint name)",
                       "mask_grow": "mask grow (px)", "mask_blur": "mask feather (px)", "mask_composite": "paste the original outside the mask"},
            "pe": {"available": false, "model": null},
        });
    }
    json!({
        "name": name, "version": 3, "family": family, "family_name": fam_name, "mode": "single", "max_active": 1,
        "task": {"type": task, "inputs": inputs},
        "features": {"img2img": family != "h3v", "inpaint": family != "h3v"},
        "models": {"dit": dit, "te": "qwen3.5_9b_bf16.safetensors", "vae": "flux2-vae_small.safetensors"},
        "loras": [
            {"name": "dmd", "file": "moss_image_sft_8step_dmd_lora.safetensors", "strength": 1.0, "enabled": true, "control": false},
            {"name": "edit", "file": "moss_image_edit_lora_rank_64_bf16.safetensors", "strength": 1.0, "enabled": task == "image-edit", "control": false},
            {"name": "control", "file": "moss_image_color_depth_control.safetensors", "strength": 1.0, "enabled": false, "control": true}
        ],
        "samplers": ["euler", "euler_ancestral", "heun", "dpmpp_2m", "lcm"],
        "schedulers": ["moss", "flowmatch", "simple", "normal", "sgm_uniform", "beta", "karras"],
        "custom_sigmas": true,
        "precision": {"types": ["auto", "bf16", "fp16", "int8", "fp8", "int4"], "stages": ["te", "dit", "vae"], "attention": ["bf16", "int8"]},
        "accel": accel_info(family != "h3v", if family == "qwen" { 60 } else if family == "h3v" { 50 } else { 42 }),
        "defaults": {"accel": accel_info(false, 0)["presets"]["off"], "steps": 8, "cfg": 1.0, "sampler": "euler", "scheduler": "moss", "eta": 1.0, "resolution": 1024, "denoise": 1.0,
                     "precision": {"te": {"w": "auto", "a": "bf16"}, "dit": {"w": "auto", "a": "auto"}, "vae": {"w": "bf16", "a": "bf16"}, "attn": "bf16"},
                     "params": {"shift": 5.0, "mask_blur": 8, "mask_grow": 0, "mask_composite": true, "control_strength": 1.0, "control_start": 0.0, "control_end": 1.0, "seconds": 5.0}},
        "params": {"shift": "schedule shift", "mask_blur": "mask feather (px)", "mask_grow": "mask grow (px)", "mask_composite": "paste the original outside the mask",
                   "control_strength": "control maps strength", "control_start": "control from this fraction", "control_end": "control until this fraction"},
        "pe": {"available": false},
    })
}

/// A picture to stand in for a photo: a sky, hills, a sun.
pub(crate) fn synthetic(w: u32, h: u32, hue: f32) -> Vec<u8> {
    let mut img = image::RgbaImage::new(w, h);
    for (x, y, p) in img.enumerate_pixels_mut() {
        let (fx, fy) = (x as f32 / w as f32, y as f32 / h as f32);
        let hill = 0.62 + 0.08 * (fx * 7.0 + hue).sin() + 0.05 * (fx * 13.0).cos();
        let sun = ((fx - 0.7).powi(2) + (fy - 0.28).powi(2)).sqrt() < 0.09;
        let c = if sun {
            [255.0, 214.0, 120.0]
        } else if fy > hill {
            let d = (fy - hill) * 2.0;
            [40.0 + 60.0 * d, 110.0 - 30.0 * d + 40.0 * hue.sin(), 70.0]
        } else {
            [90.0 + 120.0 * fy, 140.0 + 80.0 * fy, 220.0 - 40.0 * fy]
        };
        *p = image::Rgba([c[0].clamp(0.0, 255.0) as u8, c[1].clamp(0.0, 255.0) as u8, c[2].clamp(0.0, 255.0) as u8, 255]);
    }
    imgops::png_rgba(w, h, img.as_raw())
}

fn sample_bytes(hue: f32) -> Arc<Vec<u8>> {
    if let Some(path) = std::env::var_os("KORAT_DEMO_IMAGE")
        && let Ok(b) = std::fs::read(path)
    {
        return Arc::new(b);
    }
    Arc::new(synthetic(896, 1152, hue))
}

fn input(app: &mut App, bytes: Arc<Vec<u8>>, name: &str) -> InImage {
    let (pic, natural) = pics::texture(&bytes, pics::CANVAS).expect("demo picture");
    let _ = app;
    InImage { name: name.to_owned(), bytes, natural, pic: Some(pic) }
}

/// What `/studio/info` says: the instance, every family's description, the machine's model files.
pub(crate) fn info() -> Value {
    let families: serde_json::Map<String, Value> = [("qwen", "image-edit"), ("moss", "text-to-image"), ("krea", "text-to-image"), ("h3v", "text-to-video"), ("ksr", "upscale"), ("vidu", "avatar")]
        .iter()
        .map(|(f, t)| {
            let mut d = described(f, t);
            if let Some(o) = d.as_object_mut() {
                for k in ["name", "task", "models", "loras", "mode", "max_active", "version", "pe"] {
                    o.remove(k);
                }
            }
            (f.to_string(), d)
        })
        .collect();
    json!({"name": "moss", "version": "0.5.0", "api": 3, "families": families, "models": machine_models()})
}

/// Three instances (the first open, with three tabs), as the settings would have them.
fn instances(app: &mut App) {
    let ssh = ConnSettings { host: "ubuntu".into(), name: "moss".into(), ..ConnSettings::default() };
    let local = ConnSettings { mode: Mode::Local, name: "korat".into(), ..ConnSettings::default() };
    let qwen = ConnSettings { host: "ubuntu".into(), name: "qwen-edit".into(), ..ConnSettings::default() };
    let tabs = vec![TabMeta { id: 11, title: "海报".into(), saved: String::new(), saved_mark: 0 }, TabMeta { id: 12, title: "局部重绘".into(), saved: String::new(), saved_mark: 0 }, TabMeta { id: 13, title: "批量放大".into(), saved: String::new(), saved_mark: 0 }];
    app.saved.instances = vec![
        Instance { id: 1, name: "显卡机 · MOSS".into(), conn: ssh, tabs, active_tab: 11, closed: Vec::new() },
        Instance { id: 2, name: "显卡机 · Qwen 编辑".into(), conn: qwen, tabs: vec![TabMeta { id: 21, title: "工作流".into(), saved: String::new(), saved_mark: 0 }], active_tab: 21, closed: Vec::new() },
        Instance { id: 3, name: "这台 Mac".into(), conn: local, tabs: vec![TabMeta { id: 31, title: "工作流".into(), saved: String::new(), saved_mark: 0 }], active_tab: 31, closed: Vec::new() },
    ];
    app.open = Some(1);
    app.graph = Graph::new(11, 1);
    for t in [12, 13] {
        app.parked.insert(t, Graph::new(t, 1));
    }
}

/// A finished picture shown on a node (as a done job), and what its output carries.
fn node_results(app: &mut App, id: u64, pics_: &[(u32, u32, f32)]) {
    let mut outs = Vec::new();
    let mut shown = Vec::new();
    for &(w, h, hue) in pics_ {
        let bytes = Arc::new(synthetic(w, h, hue));
        let (pic, natural) = pics::texture(&bytes, pics::FULL).expect("demo picture");
        let rgba = image::load_from_memory(&bytes).expect("demo picture").to_rgba8();
        let job = app.next_key();
        app.jobs.insert(
            job,
            Job {
                state: "done".into(),
                image: Some(pic),
                natural: Some(natural),
                bytes: Some(bytes),
                total_ms: Some(6400),
                params: json!({"prompt": "黄昏的山丘，远处一轮落日，胶片质感", "width": w, "height": h, "seed": 1234, "steps": 8}),
                ..Job::default()
            },
        );
        shown.push(job);
        outs.push(graph::Px::rgba(rgba));
    }
    if let Some(n) = app.graph.node_mut(id) {
        n.shown = shown;
        n.outs = vec![Some(graph::Data::Image(outs))];
        n.state = graph::State::Done;
        n.ms = Some(6400);
    }
}

/// A Vidu S3 talking video: a portrait and speech into its node, with the loaders it takes (audio VAE, wav2vec2,
/// refiner, LightVAE).
fn vidu_scene(app: &mut App) -> Result<(), String> {
    let g = &mut app.graph;
    let model = g.add(Op::LoadModel, 380.0, 0.0);
    let te = g.add(Op::LoadTe, 380.0, 210.0);
    let vae = g.add(Op::LoadVae, 380.0, 340.0);
    let avae = g.add(Op::LoadVae, 380.0, 470.0);
    let w2v = g.add(Op::LoadVae, 380.0, 600.0);
    let refiner = g.add(Op::LoadModel, 380.0, 760.0);
    let light = g.add(Op::LoadVae, 380.0, 980.0);
    let load = g.add(Op::LoadImage, 0.0, 0.0);
    let audio = g.add(Op::LoadAudio, 0.0, 420.0);
    let vidu = g.add(Op::VideoVidu, 760.0, 0.0);
    let out = g.add(Op::Preview, 1180.0, 0.0);
    let p = |k: &str| graph::port(Op::VideoVidu, k).ok_or(format!("no input {k}"));
    for (from, key) in [(model, "model"), (refiner, "refiner"), (te, "te"), (vae, "vae"), (avae, "audio_vae"), (w2v, "speech"), (light, "lightvae"), (load, "image_1"), (audio, "audio")] {
        g.connect(from, 0, vidu, p(key)?)?;
    }
    g.connect(vidu, 0, out, 0)?;
    if let Some(n) = g.node_mut(audio) {
        n.params.insert("audio".into(), json!("speech.wav"));
    }
    set(app, model, "dit", json!("vidu_s3_avatar_mini_int8.safetensors"));
    set(app, refiner, "dit", json!("vidu_s3_avatar_refiner.safetensors"));
    set(app, te, "te", json!("t5gemma_vidu.safetensors"));
    set(app, vae, "vae", json!("Wan2.2_VAE.safetensors"));
    set(app, avae, "vae", json!("dac_vidu.safetensors"));
    set(app, w2v, "vae", json!("wav2vec2_base.safetensors"));
    set(app, light, "vae", json!("lightvae_decoder.safetensors"));
    set(app, vidu, "prompt", json!("她对着镜头讲话，微笑"));
    set(app, vidu, "seconds", json!(6.0));
    set(app, load, "image", json!("demo0.png"));
    load_pictures(app, load, &[0.9]);
    for (id, t) in [(avae, "音频 VAE"), (w2v, "语音编码器"), (refiner, "精修模型"), (light, "LightVAE")] {
        if let Some(n) = app.graph.node_mut(id) {
            n.title = t.into();
        }
    }
    graph::refresh_families(app);
    app.graph.pan = (24.0, 24.0);
    app.graph.zoom = 0.6;
    Ok(())
}

/// A language model folder (Qwen4 MoE; "graph-llm-dense": a dense one) into Text Generation, its korat-llm precision
/// and speed-ups set and their editor open.
fn llm_scene(app: &mut App, scene: &str) -> Result<(), String> {
    let g = &mut app.graph;
    let te = g.add(Op::LoadTe, 0.0, 0.0);
    let tg = g.add(Op::TextGen, 380.0, 0.0);
    let shown = g.add(Op::Preview, 780.0, 0.0);
    g.connect(te, 0, tg, 0)?;
    g.connect(tg, 1, shown, 0)?;
    set(app, te, "te", json!(if scene == "graph-llm-dense" { "Qwen3.5-9B" } else { "Qwen4-35B-A3B" }));
    set(app, tg, "prompt", json!("Name three primary colors."));
    set(app, tg, "precision", json!({"dense.w": "int8", "dense.a": "int8", "experts.w": "int4", "experts.a": "fp8"}));
    set(app, tg, "llm", json!({"lossy": ["moe-bf16"], "slots": 16}));
    graph::refresh_families(app);
    app.graph.pan = (24.0, 24.0);
    app.graph.zoom = 0.8;
    if scene == "graph-llm-said" {
        // (what it wrote, in the preview: long lines, Chinese and English, a word wider than a row, more than fits)
        if let Some(n) = app.graph.node_mut(shown) {
            n.texts = vec![
                "三原色是红、黄、蓝。把它们两两相混，就得到橙、绿、紫这三种间色；再把间色和相邻的原色相混，得到的是复色。\nThe three primary colors are red, yellow and blue. Mixing two of them gives the secondary colors: orange, green and purple.".into(),
                "https://example.com/a/very/long/address/that/has/no/place/to/break/at/all/and/goes/on/and/on/and/on\n\n屏幕上的加色法用的是红、绿、蓝（RGB），印刷的减色法用的是青、品红、黄（CMY）。Additive mixing on a screen starts from red, green and blue; subtractive mixing in print starts from cyan, magenta and yellow, which is why a printer carries those inks and a display those sub-pixels.".into(),
            ];
        }
        return Ok(());
    }
    graph::open_editor(app, tg, graph::EditorKind::Advanced);
    Ok(())
}

/// A picture's size wired into widgets: halved into Scale, as is into Empty Latent, written into a text; Mask Bounds into
/// Crop; Stitch. "graph-numbers" runs it; "graph-numbers-drag" shows a number being wired onto Scale's Height.
fn numbers_scene(app: &mut App, scene: &str) -> Result<(), String> {
    let wi = |op: Op, key: &str| graph::widget_input(op, key).ok_or_else(|| format!("no input for {key}"));
    let g = &mut app.graph;
    let load = g.add(Op::LoadImage, 0.0, 0.0);
    let size = g.add(Op::ImageSize, 380.0, 0.0);
    let half_w = g.add(Op::Math, 680.0, 0.0);
    let half_h = g.add(Op::Math, 680.0, 240.0);
    let scale = g.add(Op::Scale, 1000.0, 0.0);
    let stitch = g.add(Op::Stitch, 1340.0, 0.0);
    let shown = g.add(Op::Preview, 1680.0, 0.0);
    let bounds = g.add(Op::MaskBounds, 380.0, 520.0);
    let crop = g.add(Op::Crop, 680.0, 520.0);
    let cropped = g.add(Op::Preview, 1000.0, 520.0);
    let latent = g.add(Op::EmptyLatent, 1340.0, 520.0);
    let words = g.add(Op::Text, 1340.0, 820.0);
    let said = g.add(Op::Preview, 1680.0, 820.0);
    g.connect(load, 0, size, 0)?;
    g.connect(size, 0, half_w, wi(Op::Math, "a")?)?;
    g.connect(size, 1, half_h, wi(Op::Math, "a")?)?;
    g.connect(load, 0, scale, 0)?;
    g.connect(half_w, 0, scale, wi(Op::Scale, "width")?)?;
    if scene == "graph-numbers" {
        g.connect(half_h, 0, scale, wi(Op::Scale, "height")?)?;
    }
    g.connect(load, 0, stitch, 0)?;
    g.connect(scale, 0, stitch, 1)?;
    g.connect(stitch, 0, shown, 0)?;
    g.connect(load, 1, bounds, 0)?;
    g.connect(load, 0, crop, 0)?;
    for (k, key) in ["x", "y", "width", "height"].iter().enumerate() {
        g.connect(bounds, k, crop, wi(Op::Crop, key)?)?;
    }
    g.connect(crop, 0, cropped, 0)?;
    g.connect(size, 0, latent, wi(Op::EmptyLatent, "width")?)?;
    g.connect(size, 1, latent, wi(Op::EmptyLatent, "height")?)?;
    g.connect(size, 0, words, 0)?;
    g.connect(size, 1, words, 1)?;
    g.connect(words, 0, said, 0)?;
    for id in [half_w, half_h] {
        set(app, id, "b", json!(0.5));
        set(app, id, "round", json!("16 的倍数"));
    }
    set(app, bounds, "padding", json!(32.0));
    set(app, stitch, "spacing", json!(16.0));
    set(app, words, "text", json!("原图 {1} × {2}"));
    set(app, load, "image", json!("demo0.png"));
    load_pictures(app, load, &[0.3]);
    app.graph.pan = (24.0, 24.0);
    app.graph.zoom = 0.62;
    if scene == "graph-numbers" {
        graph::enqueue(app, None, None, 1);
    } else {
        // (the height's number on its way: the number widgets' dots show, Height's takes it)
        let n = app.graph.node(scale).ok_or("no node")?;
        let at = wi(Op::Scale, "height")?;
        let q = graph::geom(n).inputs[at];
        let (z, pan) = (app.graph.zoom, app.graph.pan);
        let pointer = (pan.0 + (q.0 + 120.0) * z, crate::ui::BAR_H + pan.1 + q.1 * z);
        app.graph.drag = graph::Drag::Wire { from: Some((half_h, 0)), to: None, at: pointer, snap: Some((scale, at)) };
    }
    Ok(())
}

/// Some of ComfyUI's core nodes, run: Add Text + Quantize, Canny (collapsed), Resolution into an expression and a
/// format, a boolean switching between them.
fn comfy_scene(app: &mut App) -> Result<(), String> {
    let wi = |op: Op, key: &str| graph::widget_input(op, key).ok_or_else(|| format!("no input for {key}"));
    let g = &mut app.graph;
    let load = g.add(Op::LoadImage, 0.0, 0.0);
    let text = g.add(Op::TextOverlay, 380.0, 0.0);
    let quant = g.add(Op::Quantize, 740.0, 0.0);
    let shown = g.add(Op::Preview, 1080.0, 0.0);
    let canny = g.add(Op::Canny, 380.0, 560.0);
    let edges = g.add(Op::Preview, 740.0, 560.0);
    let res = g.add(Op::Resolution, 1440.0, 0.0);
    let expr = g.add(Op::Expression, 1780.0, 0.0);
    let fmt = g.add(Op::FormatText, 1780.0, 360.0);
    let flag = g.add(Op::Boolean, 1440.0, 420.0);
    let sw = g.add(Op::Switch, 2120.0, 200.0);
    let said = g.add(Op::PreviewText, 2440.0, 200.0);
    g.connect(load, 0, text, 0)?;
    g.connect(text, 0, quant, 0)?;
    g.connect(quant, 0, shown, 0)?;
    g.connect(load, 0, canny, 0)?;
    g.connect(canny, 0, edges, 0)?;
    for (k, to) in [(0, 0), (1, 1)] {
        g.connect(res, k, expr, to)?;
        g.connect(res, k, fmt, to)?;
    }
    g.connect(expr, 0, sw, 0)?;
    g.connect(fmt, 0, sw, 1)?;
    g.connect(flag, 0, sw, wi(Op::Switch, "switch")?)?;
    g.connect(sw, 0, said, 0)?;
    set(app, text, "text", json!("Korat 喵"));
    set(app, text, "font_size", json!(9.0));
    set(app, quant, "colors", json!(6.0));
    set(app, expr, "expression", json!("a * b / 1e6"));
    set(app, fmt, "f_string", json!("{a} × {b}"));
    set(app, flag, "value", json!(true));
    set(app, res, "aspect_ratio", json!("16:9 宽屏"));
    set(app, load, "image", json!("demo0.png"));
    load_pictures(app, load, &[0.3]);
    if let Some(n) = app.graph.node_mut(canny) {
        n.collapsed = true;
    }
    app.graph.pan = (16.0, 24.0);
    app.graph.zoom = 0.6;
    graph::enqueue(app, None, None, 1);
    Ok(())
}

fn set(app: &mut App, id: u64, key: &str, v: Value) {
    if let Some(n) = app.graph.node_mut(id) {
        n.params.insert(key.to_owned(), v);
    }
}

/// Pictures in a Load Image node, each with a stroke of mask.
fn load_pictures(app: &mut App, id: u64, hues: &[f32]) {
    for (k, hue) in hues.iter().enumerate() {
        let bytes = if k == 0 { sample_bytes(*hue) } else { Arc::new(synthetic(896, 1152, *hue)) };
        let input = input(app, bytes, &format!("photo{}.png", k + 1));
        let mask = Some(k).map(|k| {
            let (w, h) = imgops::canvas_size(input.natural, 1024);
            let mut px = vec![0u8; (w * h) as usize];
            let dy = k as f32 * 0.05;
            imgops::stroke((w as f32 * 0.62, h as f32 * (0.22 + dy)), (w as f32 * 0.78, h as f32 * (0.3 + dy)), w as f32 * 0.08, |x, y| imgops::dab_mask(&mut px, w, h, x, y, w as f32 * 0.08, 255));
            jobs::new_mask(w, h, px)
        });
        if let Some(n) = app.graph.node_mut(id) {
            n.images.push(graph::Loaded { input, file: format!("demo{k}.png"), mask });
        }
    }
}

/// A machine as the instance dialog sees it: two instances there, each with a backend of its own (`dev`: the probe for
/// the one being changed, its backend's `ls`).
fn machine_probe(dev: bool) -> crate::machine::Probe {
    let rdna4 = json!([{"id": "rdna4", "vendor": "amd", "gfx": ["gfx1200", "gfx1201"], "device": "RDNA 4", "label": "RDNA 4 Korat+HIP7.1.0", "kernels": "korat", "runtime": "HIP 7.1.0"}]);
    let ls = json!({
        "version": "0.5.0", "api": 4, "current": null, "current_version": null, "versions": [],
        "instances": [
            {"name": "moss", "running": true, "studio": "127.0.0.1:8300", "port": 8300, "version": "0.5.0", "module": "rdna4", "module_choice": "rdna4",
             "backend": "/home/u/.korat/backends/moss", "modules": rdna4},
            {"name": "qwen-edit", "running": false, "studio": "127.0.0.1:8301", "port": 8301, "version": "0.5.0", "module_choice": "rdna4",
             "backend": "/home/u/.korat/backends/qwen-edit", "modules": rdna4},
        ],
    });
    let mut p = crate::machine::parse_probe(&format!("hostname=gpu-box\n{DEVICES}kfd=ok\nhome=/home/u/.korat\nname=moss\nname=qwen-edit\n"));
    if dev {
        p.bin = Some("/home/u/.korat/backends/moss/korat-serve".into());
        p.ls = Some(ls);
    }
    p
}

/// What the probe of the demo machine finds: the system, the CPU, memory, an NVMe drive, an RX 9070 XT and the
/// CPU's integrated GPU.
const DEVICES: &str = "os=Linux\nosname=Ubuntu 26.04.1 LTS\narch=x86_64\ncpu=AMD Ryzen 7 7700 8-Core Processor\nthreads=16\nram=32109547520\nnvme=2048408248320 BIWIN X570 2TB\ngpu=120001 17095983104\ngpu=100306 0\n";

/// A release index as korat.mewrk.dev serves it: a stable backend and a newer beta (each a trunk and device modules: RDNA
/// 4 on Korat's kernels, the beta with a newer HIP too, and RDNA 3 on ROCm), a newer app.
fn release_index() -> crate::releases::Index {
    let trunk = |v: &str| json!({"name": format!("korat-backend-{v}-linux-x86_64.tar.gz"), "kind": "trunk", "path": format!("backend/v{v}/t.tar.gz"), "sha256": "00", "bytes": 13u64 << 20, "os": "linux", "arch": "x86_64"});
    let module = |v: &str, id: &str, gfx: &[&str], kernels: &str, runtime: &str, mb: u64| {
        json!({"name": format!("korat-module-{id}-{v}-linux-x86_64.tar.gz"), "kind": "module", "path": format!("backend/v{v}/{id}.tar.gz"), "sha256": "00", "bytes": mb << 20,
               "os": "linux", "arch": "x86_64", "module": {"id": id, "vendor": "amd", "gfx": gfx, "kernels": kernels, "runtime": runtime}})
    };
    let backend: Vec<serde_json::Value> = [("0.5.1", "beta", "2026-12-20"), ("0.5.0", "stable", "2026-12-18")]
        .iter()
        .map(|(v, ch, date)| {
            let mut files = vec![trunk(v), module(v, "rdna4", &["gfx1200", "gfx1201"], "korat", "HIP 7.1.0", 100), module(v, "rdna3-rocm", &["gfx1100", "gfx1101", "gfx1102"], "", "ROCm 7.2.0", 2100)];
            if *ch == "beta" {
                files.push(module(v, "rdna4-hip72", &["gfx1200", "gfx1201"], "korat", "HIP 7.2.0", 110));
            }
            json!({"version": v, "channel": ch, "date": date, "api": 4, "files": files})
        })
        .collect();
    let (os, arch) = crate::releases::this_platform();
    let idx = json!({"schema": 1, "backend": backend, "app": [
        {"version": "9.9.0", "channel": "stable", "date": "2026-12-20", "files": [{"name": "Korat-9.9.0.dmg", "path": "app/v9.9.0/Korat-9.9.0.dmg", "sha256": "00", "bytes": 30 << 20, "os": os, "arch": arch}]}]});
    crate::releases::parse(idx.to_string().as_bytes(), crate::releases::ORIGIN).unwrap_or_default()
}

pub fn load(app: &mut App, scene: &str) -> Result<(), String> {
    app.demo = true;
    app.conn.link = Link::Online;
    app.conn.info = info();
    app.conn.models = machine_models();
    instances(app);
    match scene {
        // the instance manager; a newer app in the index, and as it is downloaded, ready, or failed
        "home" | "home-downloading" | "home-ready" | "home-failed" => {
            use crate::update::{Staged, State};
            // (the first instance open behind it)
            app.home = true;
            app.releases = Some(Ok(release_index()));
            app.update.state = match scene {
                "home-downloading" => State::Downloading { version: "9.9.0".into(), got: 13 << 20, total: 30 << 20 },
                "home-ready" => State::Ready { version: "9.9.0".into(), staged: Staged::Installer(Default::default()) },
                "home-failed" => State::Failed("Korat-9.9.0.dmg 和版本列表里的校验和对不上".into()),
                _ => State::Idle,
            };
            return Ok(());
        }
        "connect" => {
            app.open = None;
            crate::ui::connect::open_version(app, 1);
            app.setup.probe = Some(Ok(machine_probe(true)));
            app.setup.releases = Some(Ok(release_index()));
            return Ok(());
        }
        // the new-instance dialog at each of its steps
        "setup-new" | "setup-advanced" | "setup-backend" | "setup-dirs" | "setup-browse" | "setup-module" | "setup-overview" | "setup-install" | "setup-hostkey" | "setup-auth" | "setup-render" => {
            app.open = None;
            crate::ui::connect::open_new(app);
            // (as a host picked from ~/.ssh/config: it is in the host field too)
            let host = app.setup.hosts.first().cloned().unwrap_or_else(|| "gpu-box".into());
            app.setup.typed = host.clone();
            if let Some(d) = app.draft.as_mut() {
                d.host = host;
            }
            if scene == "setup-advanced" {
                app.setup.advanced = true;
                if let Some(d) = app.draft.as_mut() {
                    d.key = "~/.ssh/id_ed25519".into();
                    d.ssh_options = "-p 2222".into();
                }
            }
            app.setup.releases = Some(Ok(release_index()));
            app.setup.probe = Some(match scene {
                "setup-hostkey" => Err(crate::machine::Reach::HostKey),
                "setup-auth" => Err(crate::machine::Reach::Auth),
                "setup-render" => Ok(crate::machine::parse_probe(&format!("hostname=gpu-box\n{DEVICES}kfd=denied\nhome=/home/u/.korat\nbin-missing=x\n"))),
                "setup-install" => Ok(crate::machine::parse_probe(&format!("hostname=gpu-box\n{DEVICES}kfd=ok\nhome=/home/u/.korat\nbin-missing=x\n"))),
                _ => Ok(machine_probe(false)),
            });
            match scene {
                "setup-backend" | "setup-module" => crate::ui::connect::go(app, 1),
                "setup-browse" => {
                    // (the second model directory's folder button: a folder of the SSH machine)
                    app.setup.model_dirs = vec!["~/ComfyUI/models".into(), "/data/models".into()];
                    crate::ui::connect::go(app, 1);
                    let l = crate::machine::parse_listing(
                        "home=/home/u\npath=/data/models\nd=moss\nd=qwen-image\nd=Krea 2\nd=loras\nd=.cache\nd=vae\nf=10485760000/moss_image_sft_int8_convrot.safetensors\nf=1395864371/flux2-vae.safetensors\nf=5100000000/qwen3.5-9b-Q4_K_M.gguf\n",
                    );
                    let typed = l.shown(&l.path);
                    app.setup.browse = Some(crate::machine::Browse { target: crate::machine::PathFor::ModelDir(1), listing: Some(l), typed, busy: false, error: None, generation: 1 });
                }
                "setup-dirs" | "setup-overview" => {
                    // (two model directories: one under the home, one on a data disk)
                    app.setup.model_dirs = vec!["~/ComfyUI/models".into(), "/data/models".into()];
                    crate::ui::connect::go(app, if scene == "setup-dirs" { 1 } else { 2 });
                }
                "setup-install" => {
                    crate::ui::connect::go(app, 2);
                    app.setup.busy = Some("新建实例（后端 0.5.0）".into());
                    app.setup.moving = "下载";
                    app.setup.progress = Some((9 << 20, 24 << 20));
                }
                _ => {}
            }
            return Ok(());
        }
        "graph-empty" => {
            app.graph = Graph::new(12, 1);
            app.parked.insert(11, Graph::new(11, 1));
            app.parked.remove(&12);
            return Ok(());
        }
        "graph-vidu" => return vidu_scene(app),
        "graph-numbers" | "graph-numbers-drag" => return numbers_scene(app, scene),
        "graph-comfy" => return comfy_scene(app),
        "graph-llm" | "graph-llm-dense" | "graph-llm-said" => return llm_scene(app, scene),
        s if s.starts_with("graph") => {}
        other => return Err(format!("no demo scene {other}")),
    }
    let g = &mut app.graph;
    // Text → MOSS-Image Encoder's prompt ← Load Model / Load Text Encoder / Load VAE → Sampler (LoRAs, count 2, Empty Latent) → VAE Decode →
    // Preview; Load Image → VAE Encode → Latent Mask (its mask → Adjust Mask) on a second chain on the same loaders (inpainting) → Preview
    let words = g.add(Op::Text, 0.0, 0.0);
    let c = graph::add_chain(g, 380.0, 0.0, "moss");
    let empty = c.lat;
    let out = g.add(Op::Preview, 1820.0, 0.0);
    let prompt = graph::port(Op::EncodeMoss, "prompt").ok_or("no prompt input")?;
    g.connect(words, 0, c.enc, prompt)?;
    g.connect(c.dec, 0, out, 0)?;
    let load = g.add(Op::LoadImage, 0.0, 640.0);
    let mask = g.add(Op::MaskAdjust, 360.0, 980.0);
    let enc2 = g.add(Op::EncodeMoss, 720.0, 640.0);
    let venc = g.add(Op::VaeEncode, 720.0, 1060.0);
    let lm = g.add(Op::LatentMask, 1100.0, 980.0);
    let smp2 = g.add(Op::Sample, 1100.0, 640.0);
    let dec2 = g.add(Op::VaeDecode, 1440.0, 640.0);
    let out2 = g.add(Op::Preview, 1820.0, 640.0);
    g.connect(load, 0, venc, graph::venc::IMAGE)?;
    g.connect(c.vae, 0, venc, graph::venc::VAE)?;
    g.connect(load, 1, mask, 0)?;
    g.connect(venc, 0, lm, graph::lmask::LATENT)?;
    g.connect(mask, 0, lm, graph::lmask::MASK)?;
    g.connect(c.te, 0, enc2, 0)?;
    g.connect(c.model, 0, smp2, graph::smp::MODEL)?;
    g.connect(enc2, 0, smp2, graph::smp::POS)?;
    g.connect(enc2, 1, smp2, graph::smp::NEG)?;
    g.connect(lm, 0, smp2, graph::smp::LATENT)?;
    g.connect(smp2, 0, dec2, graph::dec::LATENT)?;
    g.connect(c.vae, 0, dec2, graph::dec::VAE)?;
    g.connect(dec2, 0, out2, 0)?;
    let (model, enc, smp, lat) = (c.model, c.enc, c.smp, c.lat);
    set(app, words, "text", json!("黄昏的山丘，远处一轮落日，{1}\n雪后的松林，清晨薄雾\n海边的灯塔，暴风雨前"));
    set(app, words, "split", json!(true));
    set(app, model, "dit", json!("moss_image_sft_int8_convrot.safetensors"));
    set(app, model, "loras", json!([["moss_image_sft_8step_dmd_lora.safetensors", 1.0], ["moss_ink_wash_style.safetensors", 0.8]]));
    set(app, model, "accel", json!("中"));
    set(app, smp, "steps", json!(8.0));
    set(app, lat, "batch_size", json!(2.0));
    set(app, smp, graph::SEED_CONTROL, json!(graph::SEED_RANDOM));
    set(app, enc, "prompt", json!("胶片质感，柔和的光"));
    set(app, enc2, "prompt", json!("一只白色的热气球"));
    set(app, smp2, "steps", json!(8.0));
    set(app, mask, "grow", json!(12.0));
    set(app, mask, "feather", json!(4.0));
    if let Some(n) = app.graph.node_mut(dec2) {
        n.title = "重画太阳".into();
    }
    set(app, empty, "width", json!(1024.0));
    set(app, empty, "height", json!(1024.0));
    set(app, load, "image", json!("demo0.png"));
    graph::refresh_families(app);
    load_pictures(app, load, &[0.3]);
    app.graph.pan = (24.0, 24.0);
    app.graph.zoom = 0.6;
    match scene {
        "graph-run" => {
            graph::enqueue(app, None, None, 1);
        }
        "graph-menu" => {
            app.graph.menu = Some(graph::Menu { x: 620.0, y: 430.0, gx: 800.0, gy: 600.0, node: None, cell: None, io: None });
            // (Add Node ▸ Encoder open)
            fluent::el::use_state("korat-tree-path", Vec::<usize>::new).set(vec![0, 1]);
        }
        "graph-pick" | "graph-assets" => {
            // some of each folder's, the picker over Load Image or the media panel
            let (inputs, outputs) = (app.inputs_dir(), app.outputs_dir());
            let _ = (std::fs::create_dir_all(&inputs), std::fs::create_dir_all(outputs.join("人像")));
            for k in 0..5 {
                let _ = std::fs::write(outputs.join(format!("Korat_{:05}_.png", k + 1)), synthetic(512, 640, 0.4 + k as f32 * 0.5));
            }
            let _ = std::fs::write(outputs.join("人像").join("Korat_00001_.png"), synthetic(640, 512, 2.2));
            let _ = std::fs::write(inputs.join("photo1.png"), synthetic(640, 640, 0.9));
            let _ = std::fs::write(inputs.join("speech.wav"), b"RIFF");
            if scene == "graph-assets" {
                app.saved.side = "media".into();
            } else {
                let n = app.graph.node(load).ok_or("no node")?;
                let gm = graph::geom(n);
                let r = gm.widgets.iter().find(|(i, _)| graph::def(Op::LoadImage).widgets[*i].key() == "image").map(|(_, r)| *r).ok_or("no image widget")?;
                let (z, pan) = (app.graph.zoom, app.graph.pan);
                app.graph.combo = Some(graph::ComboOpen { id: load, key: "image", row: None, x: crate::ui::RAIL_W + pan.0 + r.x * z, y: crate::ui::BAR_H + pan.1 + (r.y + r.h) * z + 2.0 });
            }
        }
        "graph-search" => {
            app.graph.search = Some(graph::Search { x: 560.0, y: 420.0, gx: 560.0, gy: 420.0, from: Some((load, 1)), to: None });
        }
        "graph-edit" => {
            graph::open_editor(app, load, graph::EditorKind::Mask);
        }
        "graph-advanced" => {
            let mut blocks = vec![0.0; 2];
            blocks.extend(std::iter::repeat_n(0.08, 10));
            blocks.extend(std::iter::repeat_n(0.12, 20));
            blocks.extend(std::iter::repeat_n(0.2, 8));
            blocks.extend([0.0, 0.0]);
            set(app, model, "cache.blocks", json!(blocks));
            set(app, model, "cfg.end", json!(0.5));
            set(app, model, "precision", json!({"dit.w": "fp8"}));
            graph::open_editor(app, model, graph::EditorKind::Advanced);
        }
        "graph-pack" | "graph-pack-open" => {
            app.graph.sel = vec![mask, enc2, venc, lm, smp2, dec2];
            graph::pack_sel(app);
            let p = app.graph.selected().ok_or("no pack")?;
            if let Some(pk) = app.graph.pack_mut(p) {
                pk.title = "局部重绘".into();
            }
            app.graph.sel = vec![model, c.te, c.vae];
            graph::group_sel(app);
            if let Some(gr) = app.graph.groups.last_mut() {
                gr.title = "加载器".into();
                gr.color = 3;
            }
            app.graph.sel = vec![enc, smp];
            if let Some(n) = app.graph.node_mut(dec2) {
                n.state = graph::State::Failed("显存不够".into());
            }
            if scene == "graph-pack-open" {
                graph::open_pack(app, p);
            }
        }
        "graph-snap" => {
            app.graph.disconnect(c.enc, prompt);
            let n = app.graph.node(c.enc).ok_or("no node")?;
            let q = graph::geom(n).inputs[prompt];
            let (z, pan) = (app.graph.zoom, app.graph.pan);
            let at = (crate::ui::RAIL_W + pan.0 + (q.0 - 50.0) * z, crate::ui::BAR_H + pan.1 + (q.1 + 30.0) * z);
            app.graph.drag = graph::Drag::Wire { from: Some((words, 0)), to: None, at, snap: Some((c.enc, prompt)) };
        }
        "graph-side-workflows" | "graph-side-models" | "graph-side-nodes" | "graph-save" => {
            // the side panel (the library: a few saved workflows), or the name dialog of ⌘S
            // (only in a folder of its own: never the app's)
            let lib = crate::library::dir(&app.data_dir);
            if app.data_dir.starts_with(std::env::temp_dir()) {
                let _ = std::fs::create_dir_all(lib.join("人像"));
                for name in ["海报", "局部重绘", "人像/证件照", "人像/半身"] {
                    let _ = std::fs::write(lib.join(format!("{name}.json")), b"{}");
                }
            }
            if let Some(t) = app.instance_mut(1).and_then(|i| i.tabs.iter_mut().find(|t| t.id == 11)) {
                t.saved = "海报".into();
            }
            match scene {
                "graph-save" => crate::library::ask_name(app, None),
                s => app.saved.side = s.trim_start_matches("graph-side-").into(),
            }
        }
        "graph-overlap" => {
            // nodes over others: over Text's text box and Load Model's widgets, over Load Image's picture
            let a = app.graph.add(Op::Adjust, 200.0, 60.0);
            let b = app.graph.add(Op::ScaleBy, 120.0, 760.0);
            app.graph.sel = vec![a, b];
        }
        "graph-combo" => {
            let n = app.graph.node(model).ok_or("no node")?;
            let gm = graph::geom(n);
            let (i, r) = gm.widgets.iter().find(|(i, _)| matches!(graph::def(Op::LoadModel).widgets[*i], graph::W::Loras { .. })).copied().ok_or("no LoRA widget")?;
            let _ = i;
            let rows = graph::lora_row_rects(r, 2);
            let (z, pan) = (app.graph.zoom, app.graph.pan);
            app.graph.combo = Some(graph::ComboOpen { id: model, key: "loras", row: None, x: crate::ui::RAIL_W + pan.0 + rows[2].x * z, y: crate::ui::BAR_H + pan.1 + (rows[2].y + rows[2].h) * z + 2.0 });
        }
        _ => {
            // a run half way: the pictures made, the second chain's decoder under way
            node_results(app, c.dec, &[(1024, 1024, 1.1), (1024, 1024, 2.1), (1024, 1024, 0.4), (1024, 1024, 2.9), (1024, 1024, 1.7), (1024, 1024, 0.9)]);
            let job = app.next_key();
            let (preview_pic, _) = pics::texture(&synthetic(512, 512, 1.1), 512)?;
            app.jobs.insert(job, Job { state: "running".into(), stage: "sampling".into(), step: 5, total: 12, ms: 410.0, preview: Some(preview_pic), ..Job::default() });
            if let Some(n) = app.graph.node_mut(dec2) {
                n.job = Some(job);
                n.pending = vec![job];
                n.progress = (1, 3);
                n.state = graph::State::Running;
            }
            if let Some(n) = app.graph.node_mut(out2) {
                n.state = graph::State::Waiting;
            }
            for id in [model, c.te, c.vae, enc, empty, smp, enc2, venc, lm, smp2] {
                if let Some(n) = app.graph.node_mut(id) {
                    n.state = graph::State::Done;
                }
            }
            app.graph.select(smp);
            app.graph.batch = 2;
            if scene == "graph-far" {
                app.graph.zoom = 0.3;
            }
        }
    }
    Ok(())
}
