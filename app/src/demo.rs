//! Demo scenes for screenshots without a backend: made-up instances and model families, pictures drawn here (or
//! `KORAT_DEMO_IMAGE`), runs made up as they go.
//!
//! Scenes: home (the home screen, at its instances; home-apps, home-workflows, home-assets, home-settings, home-api,
//! home-api-empty, home-api-edit, home-api-pick, home-api-claude, home-media-<provider>, home-settings-local / -search / -keys / -usage / -deps /
//! -permissions: its other pages), connect (an instance's backend version), setup-* (making an instance, at each
//! step of a new machine), graph (an open instance: tabs, a run half
//! way, LoRAs and several pictures on nodes), graph-run (a run from scratch, to watch it finish), graph-menu (the add
//! menu), graph-search (the node search for a loose wire), graph-edit (a picture's mask in the editor), graph-combo (the LoRA picker), graph-far (zoomed out), graph-live (the run half way, its status in the bar), graph-queue (the same with the queue open: what waits, what was made, stopped and failed; graph-queue-folded, graph-queue-error, graph-queue-file), graph-empty (a new tab),
//! graph-pack (the second chain packed, the loaders in a group, two nodes selected), graph-pack-open (inside the pack),
//! graph-snap (a loose wire snapped to the input that takes it), graph-files (3D models, a motion, splats, MIDI, a
//! drawing and a document on nodes: made here, or `KORAT_DEMO_FILES`'s folder; graph-files-mesh / -motion / -splat /
//! -midi: that one in the viewer; graph-files-assets: in the panel; graph-files-work: nodes at work on them, run),
//! graph-panorama (an HDR panorama as a cube, a view painted over and put back, turned about, brought to 8 bits, run; graph-panorama-flat /
//! -within: it in the viewer, whole and from within; `KORAT_DEMO_FILE`: another one),
//! graph-save (Save with a thing of every kind, run), graph-shelf-N (every node of the add menu's Nth category as it comes from it, at 100 %),
//! nodes-<name> (nodes of one use wired as they are used, their advanced options open: the names in `demo/nodes.json`), graph-many (300 nodes, for measuring), graph-bare (a machine with no model: every loader; graph-bare-N: the Nth one's list open),
//! graph-formats (files of every kind, a gateway and a Latent on previews; graph-formats-previews: they alone; graph-formats-<name>: that file in the viewer).

mod made;
pub use made::{library, made};

use std::collections::HashMap;
use std::sync::Arc;

use serde_json::{Value, json};

use crate::app::{App, InImage, Instance, Job, TabMeta};
use crate::conn::{ConnSettings, Link, Mode};
use crate::graph::{self, Graph, Op};
use crate::{imgops, pics};

/// The upscaler as korat-serve describes it: one picture in, no text encoder, no sampling settings, no LoRAs.
fn upscaler() -> Value {
    json!({
        "name": "srtest", "version": 1, "family": "ksr", "family_name": "Kandinsky ImageSR 2.0", "mode": "single", "max_active": 1,
        "task": {"type": "upscale", "inputs": {"image": {"type": "image", "required": true, "note": "the picture to enhance (x1) or enlarge (params.scale 2 / 4); alpha is dropped"}}},
        "features": {"img2img": false, "inpaint": false},
        "models": {"dit": "Kandinsky-ImageSR-2.0-INT8-ConvRot.safetensors", "te": "", "vae": "ae.safetensors", "audio_vae": null},
        "loras": [],
        "samplers": ["euler", "euler_ancestral", "heun", "dpmpp_2m", "lcm", "er_sde"],
        "schedulers": [],
        "custom_sigmas": false,
        "precision": {"types": ["auto", "bf16", "fp16", "int8", "fp8", "int4"], "stages": ["dit"], "attention": ["bf16", "int8"]},
        "defaults": {"precision": {"dit": {"w": "auto", "a": "auto"}, "attn": "bf16"}, "params": {"scale": 4, "creativity": 4, "t": null, "overlap": 0.25}},
        "params": {"scale": "1 (enhance at the same size), 2 or 4", "creativity": "0 .. 8: how much new detail the one step adds (4 = the official default)",
                   "t": "raw timestep instead of creativity (one of the 26 baked values, e.g. 0.15)", "overlap": "tile overlap fraction (official 0.25)"},
        "pe": {"available": false, "model": null},
    })
}

/// What a machine with every family on it lists for the model pickers: the files of its model directories by what
/// they are, with what the backend adds for the nodes (its `nodes::facts` writes this file).
fn machine_models() -> Value {
    serde_json::from_str(include_str!("demo/models.json")).expect("demo/models.json")
}

#[cfg(test)]
pub(crate) fn machine_models_for_tests() -> Value {
    machine_models()
}

/// A setup of a family's on a task, as `/studio/describe` describes it.
pub(crate) fn described(family: &str, task: &str) -> Value {
    if family == "ksr" {
        return upscaler();
    }
    let sampled = |steps: u32, cfg: f64, sampler: &str, video: bool| {
        json!({
            "family": family, "family_name": crate::form::family_display(family), "task": {"type": task},
            "features": {"img2img": !video, "inpaint": !video},
            "samplers": ["euler", "euler_ancestral", "heun", "dpmpp_2m", "lcm", "er_sde", "unipc"],
            "schedulers": ["official", "simple", "normal", "sgm_uniform", "beta", "karras", "exponential", "linear_quadratic"],
            "custom_sigmas": true,
            "precision": {"types": ["auto", "bf16", "fp16", "int8", "fp8", "int4"], "stages": ["te", "dit"], "attention": ["bf16", "int8"]},
            "defaults": {"steps": steps, "cfg": cfg, "sampler": sampler, "scheduler": "official", "eta": 1.0,
                         "precision": {"te": {"w": "auto", "a": "bf16"}, "dit": {"w": "auto", "a": "auto"}, "attn": "bf16"}},
        })
    };
    // (Z-Image: its own solver first)
    let image = |steps: u32, cfg: f64, stages: &[&str]| {
        let mut d = sampled(steps, cfg, "official", false);
        d["samplers"] = json!(["official", "euler", "euler_ancestral", "heun", "dpmpp_2m", "lcm", "er_sde", "unipc"]);
        d["precision"]["stages"] = json!(stages);
        d
    };
    match family {
        "zimage" => return image(8, 1.0, &["te", "dit"]),
        "scail2" => return sampled(40, 5.0, "unipc", true),
        "ltx25" => return sampled(8, 1.0, "euler_ancestral", true),
        _ => {}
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
            "samplers": ["euler", "euler_ancestral", "heun", "dpmpp_2m", "lcm", "er_sde"],
            "schedulers": ["official", "simple", "normal", "sgm_uniform", "beta", "karras", "exponential", "linear_quadratic"],
            "custom_sigmas": true,
            "precision": {"types": ["auto", "bf16", "fp16", "int8", "fp8", "int4"], "stages": ["te", "dit"], "attention": ["bf16", "int8"]},
            "defaults": {"steps": 8, "cfg": 1.0, "sampler": "euler", "scheduler": "official", "eta": 1.0, "resolution": 1024, "denoise": 1.0,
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
        "samplers": ["euler", "euler_ancestral", "heun", "dpmpp_2m", "lcm", "er_sde"],
        "schedulers": ["official", "simple", "normal", "sgm_uniform", "beta", "karras", "exponential", "linear_quadratic"],
        "custom_sigmas": true,
        "precision": {"types": ["auto", "bf16", "fp16", "int8", "fp8", "int4"], "stages": ["te", "dit", "vae"], "attention": ["bf16", "int8"]},
        "defaults": {"steps": 8, "cfg": 1.0, "sampler": "euler", "scheduler": "official", "eta": 1.0, "resolution": 1024, "denoise": 1.0,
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
    let (pic, natural) = pics::texture(&bytes, pics::FULL).expect("demo picture");
    let _ = app;
    InImage::new(name.to_owned(), bytes, natural, Some(pic))
}

/// What `/studio/info` says: the instance, every family's description, the machine's model files.
pub(crate) fn info() -> Value {
    let families: serde_json::Map<String, Value> = [("qwen", "image-edit"), ("moss", "text-to-image"), ("krea", "text-to-image"), ("h3v", "text-to-video"), ("ksr", "upscale"), ("scail2", "figure-animation"),
        ("zimage", "text-to-image"), ("ltx25", "text-to-video")]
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
    let tabs = vec![
        TabMeta { id: 11, title: "海报".into(), saved: String::new(), saved_mark: 0 },
        TabMeta { id: 12, title: "局部重绘".into(), saved: String::new(), saved_mark: 0 },
        TabMeta { id: 13, title: "批量放大".into(), saved: String::new(), saved_mark: 0 },
    ];
    app.saved.instances = vec![
        Instance { id: 1, name: "显卡机 · MOSS".into(), conn: ssh, tabs, active_tab: 11, closed: Vec::new(), nodes: String::new(), model_dirs: Vec::new() },
        Instance { id: 2, name: "显卡机 · Qwen 编辑".into(), conn: qwen, tabs: vec![TabMeta { id: 21, title: "工作流".into(), saved: String::new(), saved_mark: 0 }], active_tab: 21, closed: Vec::new(), nodes: String::new(), model_dirs: Vec::new() },
        Instance { id: 3, name: "这台 Mac".into(), conn: local, tabs: vec![TabMeta { id: 31, title: "工作流".into(), saved: String::new(), saved_mark: 0 }], active_tab: 31, closed: Vec::new(), nodes: String::new(), model_dirs: Vec::new() },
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
                state: "done".into(), image: Some(pic), natural: Some(natural), bytes: Some(bytes), params: json!({"prompt": "黄昏的山丘，远处一轮落日，胶片质感", "width": w, "height": h, "seed": 1234, "steps": 8}), ..Job::default()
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

/// One family's chain on its first model: "graph-qwen-edit" (Qwen-Image 2.1, two reference pictures), "graph-zimage", "graph-h3v" (MiniMax H3, a video
/// with its sound), "graph-ltx" (LTX-2.5 distilled in two stages, on from a picture), "graph-h3-ends" and
/// "graph-h3-refs" (MiniMax H3 between two pictures, and by references), "graph-h3-edit" (H3-Image: two pictures, a LoRA, the prompt rewritten).
fn family_scene(app: &mut App, scene: &str) -> Result<(), String> {
    let (family, pictures) = match scene {
        "graph-zimage" => ("zimage", 0),
        "graph-h3v" => ("h3v", 0),
        "graph-h3-ends" | "graph-h3-refs" => ("h3v", 2),
        "graph-h3-edit" => ("h3", 2),
        "graph-ltx" => ("ltx25", 1),
        _ => ("qwen", 2),
    };
    let g = &mut app.graph;
    let c = graph::add_chain(g, 340.0, 0.0, family);
    let out = g.add(Op::Preview, 1740.0, 0.0);
    g.connect(c.dec, 0, out, 0)?;
    for k in 0..pictures {
        let g = &mut app.graph;
        let load = g.add(Op::LoadImage, 0.0, 420.0 * k as f32);
        g.connect(load, 0, c.enc, graph::port(g.node(c.enc).ok_or("no encoder")?.op, if matches!(scene, "graph-h3-ends" | "graph-ltx") { ["first_image", "last_image"][k] } else { ["image_1", "image_2"][k] }).ok_or("no picture input")?)?;
        set(app, load, "image", json!(format!("demo{k}.png")));
        load_pictures(app, load, &[0.9 + k as f32]);
    }
    if matches!(scene, "graph-h3-ends" | "graph-h3-refs") {
        let refs = scene == "graph-h3-refs";
        for (id, k, v) in [(c.model, "dit", json!(if refs { "minimax_h3_ref2va_int8_convrot.safetensors" } else { "minimax_h3_fl2va_int8_convrot.safetensors" })), (c.lat, "width", json!(1344)), (c.lat, "height", json!(768))] {
            set(app, id, k, v);
        }
        if refs {
            let (film, voice) = (app.graph.add(Op::LoadVideo, 0.0, 840.0), app.graph.add(Op::LoadAudio, 0.0, 1120.0));
            app.graph.connect(film, 0, c.enc, graph::port(Op::TextH3, "video_1").ok_or("no video input")?)?;
            app.graph.connect(voice, 0, c.enc, graph::port(Op::TextH3, "audio_1").ok_or("no sound input")?)?;
        }
    }
    if scene == "graph-h3-edit" {
        set(app, c.model, "loras", json!([["minimax_h3_lightx2v_4step.safetensors", 1.0]]));
        // (the size of its first picture)
        graph::remove_node(app, c.lat);
    }
    if scene == "graph-ltx" {
        set(app, c.model, "dit", json!("ltx-2.5-22b-distilled-transformer-bf16.safetensors"));
        set(app, c.smp, "sampler", json!("euler_ancestral"));
        set(app, c.smp, "latent_upscaler", json!("ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"));
        set(app, c.lat, "width", json!(1536));
    }
    let words = match scene {
        "graph-h3-refs" => "<Picture 1> 里的山坡，照 <Video 1> 的运镜，配 <Audio 1> 的音乐",
        "graph-h3-edit" => "把 <Picture 2> 的落日放进 <Picture 1> 的天空",
        "graph-h3-ends" => "太阳慢慢落到山后，风吹过草坡",
        _ if pictures == 2 => "让 image_1 里的山坡下起雪",
        _ => "一只狐狸坐在新雪里，晨光",
    };
    set(app, c.enc, "prompt", json!(words));
    graph::refresh_families(app);
    app.graph.pan = (24.0, 84.0);
    app.graph.zoom = 0.6;
    Ok(())
}

/// A language model folder (Qwen4 MoE; "graph-llm-dense": a dense one; "graph-llm-plain": one that does not think,
/// beside one that does or not; "graph-llm-file": a single file instead) into Text Generation, its startup options written and in sight.
fn llm_scene(app: &mut App, scene: &str) -> Result<(), String> {
    let g = &mut app.graph;
    let llm = g.add(Op::LoadLlm, 0.0, 0.0);
    let tg = g.add(Op::TextGen, 380.0, 0.0);
    let shown = g.add(Op::Preview, 780.0, 0.0);
    g.connect(llm, 0, tg, 0)?;
    g.connect(tg, 1, shown, 0)?;
    set(
        app,
        llm,
        "model",
        json!(match scene {
            "graph-llm-dense" => "Qwen3.5-9B",
            "graph-llm-plain" => "Qwen3-Coder-Next",
            "graph-llm-file" => "qwen3vl_8b_int8_convrot.safetensors",
            _ => "Qwen4-35B-A3B",
        }),
    );
    set(app, tg, "prompt", json!("Name three primary colors."));
    set(app, llm, "args", json!("--dense int8 --experts int4/fp8 --lossy moe-bf16\n--ctx 65536 --slots 16 --spec mtp:3"));
    set(app, tg, "args", json!("--temp 0.7 --top-k 20"));
    [llm, tg].into_iter().for_each(|id| graph::press_button(app, id, graph::REST));
    if scene == "graph-llm-plain" {
        let llm = app.graph.add(Op::LoadLlm, 780.0, 420.0);
        let tg = app.graph.add(Op::TextGen, 1160.0, 0.0);
        app.graph.connect(llm, 0, tg, 0)?;
        set(app, llm, "model", json!("Qwen3.5-9B"));
        set(app, tg, "prompt", json!("Name three primary colors."));
    }
    graph::refresh_families(app);
    app.graph.pan = (24.0, 24.0);
    app.graph.zoom = 0.8;
    if scene == "graph-llm-plain" {
        return Ok(());
    }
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
    Ok(())
}

/// Models that see: three pictures in one question, and a picture and a film in another, beside a model that takes text alone.
fn llm_sees_scene(app: &mut App) -> Result<(), String> {
    let dir = app.inputs_dir();
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let add = |app: &mut App, op: Op, x: f32, y: f32| app.graph.add(op, x * 380.0, y);
    let all = add(app, Op::ListMake, 1.0, 180.0);
    let film = add(app, Op::LoadVideo, 1.0, 640.0);
    let mut asks = Vec::new();
    for (k, (model, prompt)) in [("Qwen3.5-9B", "Which of these is the warmest?"), ("Qwen3.5-9B", "Is the picture from the film?"), ("Qwen3-Coder-Next", "Name three primary colors.")].into_iter().enumerate() {
        let (llm, tg) = (add(app, Op::LoadLlm, 1.0 + k as f32, 0.0), add(app, Op::TextGen, 2.0 + k as f32, 120.0));
        asks.push(tg);
        app.graph.connect(llm, 0, tg, 0)?;
        graph::set_param(app, llm, "model", json!(model));
        graph::set_param(app, tg, "prompt", json!(prompt));
    }
    let at = |k: &str| graph::port(Op::TextGen, k).ok_or_else(|| format!("no input {k}"));
    for (i, hue) in [0.9, 1.0, 1.1].into_iter().enumerate() {
        let name = format!("scene{i}.png");
        std::fs::write(dir.join(&name), synthetic(768, 512, hue)).map_err(|e| e.to_string())?;
        let id = app.graph.add(Op::LoadImage, 0.0, i as f32 * 430.0);
        graph::set_param(app, id, "image", json!(name));
        load_pictures(app, id, &[hue]);
        app.graph.connect(id, 0, all, i)?;
        if i == 2 {
            app.graph.connect(id, 0, asks[1], at("image_1")?)?;
        }
    }
    std::fs::write(dir.join("pour.mp4"), []).map_err(|e| e.to_string())?;
    graph::set_param(app, film, "video", json!("pour.mp4"));
    app.graph.connect(all, 0, asks[0], at("image_1")?)?;
    graph::set_param(app, asks[0], graph::TOGETHER, json!(true));
    app.graph.connect(film, 0, asks[1], at("video")?)?;
    graph::refresh_families(app);
    app.graph.pan = (16.0, 90.0);
    app.graph.zoom = 0.62;
    Ok(())
}

/// A gateway with an LLM service (its model from a loader) and an MCP tool on it: the tool's parameters go into a text-to-image chain's prompt,
/// seed and width; the decoded picture is its result.
pub fn services_scene(app: &mut App) -> Result<(), String> {
    let wi = |op: Op, key: &str| graph::widget_input(op, key).ok_or_else(|| format!("no input for {key}"));
    let g = &mut app.graph;
    let gw = g.add(Op::Gateway, 0.0, 0.0);
    let (model, llm) = (g.add(Op::LoadLlm, 0.0, 200.0), g.add(Op::LlmServe, 380.0, -40.0));
    let tool = g.add(Op::McpTool, 380.0, 420.0);
    let c = graph::add_chain(g, 820.0, 300.0, "moss");
    g.connect(gw, 0, llm, 0)?;
    g.connect(model, 0, llm, 1)?;
    g.connect(gw, 0, tool, 0)?;
    g.connect(tool, 0, c.enc, graph::port(Op::Encode, "prompt").ok_or("no prompt input")?)?;
    g.connect(tool, 1, c.smp, wi(Op::Sample, "seed")?)?;
    g.connect(tool, 2, c.lat, wi(Op::EmptyLatent, "width")?)?;
    g.connect(c.dec, 0, tool, 1)?;
    set(app, model, "model", json!("Qwen4-35B-A3B"));
    set(app, tool, "name", json!("make_image"));
    set(app, tool, "about", json!("Makes a picture from a prompt with MOSS-Image."));
    set(app, c.model, "dit", json!("moss_image_sft_int8_convrot.safetensors"));
    graph::refresh_families(app);
    app.graph.pan = (24.0, 60.0);
    app.graph.zoom = 0.7;
    Ok(())
}

/// A picture's size wired into widgets: halved into Resize, as is into Empty Latent, written into a text; a crop around the
/// mask; Stitch Images. "graph-numbers" runs it; "graph-numbers-drag" shows a number being wired onto Resize's Height.
fn numbers_scene(app: &mut App, scene: &str) -> Result<(), String> {
    let wi = |op: Op, key: &str| graph::widget_input(op, key).ok_or_else(|| format!("no input for {key}"));
    let g = &mut app.graph;
    let load = g.add(Op::LoadImage, 0.0, 0.0);
    let size = g.add(Op::ImageSize, 380.0, 0.0);
    let half_w = g.add(Op::Formula, 680.0, 0.0);
    let half_h = g.add(Op::Formula, 680.0, 240.0);
    let scale = g.add(Op::Resize, 1000.0, 0.0);
    let stitch = g.add(Op::StitchImages, 1340.0, 0.0);
    let shown = g.add(Op::Preview, 1680.0, 0.0);
    let crop = g.add(Op::ImageCrop, 680.0, 520.0);
    let cropped = g.add(Op::Preview, 1000.0, 520.0);
    let latent = g.add(Op::EmptyLatent, 1340.0, 520.0);
    let words = g.add(Op::TextBox, 1340.0, 820.0);
    for (id, text) in [(half_w, "round(width / 2 / 16) * 16"), (half_h, "round(height / 2 / 16) * 16"), (words, "原图 {宽度} × {高度}")] {
        graph::shapes::write(g, id, text);
    }
    let said = g.add(Op::Preview, 1680.0, 820.0);
    g.connect(load, 0, size, 0)?;
    g.connect(size, 0, half_w, 0)?;
    g.connect(size, 1, half_h, 0)?;
    g.connect(load, 0, scale, 0)?;
    g.connect(half_w, 0, scale, wi(Op::Resize, "width")?)?;
    if scene == "graph-numbers" {
        g.connect(half_h, 0, scale, wi(Op::Resize, "height")?)?;
    }
    g.connect(load, 0, stitch, 0)?;
    g.connect(scale, 0, stitch, 1)?;
    g.connect(stitch, 0, shown, 0)?;
    g.connect(load, 0, crop, 0)?;
    g.connect(load, 1, crop, 1)?;
    g.connect(crop, 0, cropped, 0)?;
    g.connect(size, 0, latent, wi(Op::EmptyLatent, "width")?)?;
    g.connect(size, 1, latent, wi(Op::EmptyLatent, "height")?)?;
    g.connect(size, 0, words, 0)?;
    g.connect(size, 1, words, 1)?;
    g.connect(words, 0, said, 0)?;
    set(app, crop, "mode", json!("遮罩范围"));
    set(app, crop, "padding", json!(32.0));
    set(app, stitch, "spacing", json!(16.0));
    set(app, load, "image", json!("demo0.png"));
    load_pictures(app, load, &[0.3]);
    app.graph.pan = (24.0, 24.0);
    app.graph.zoom = 0.62;
    if scene == "graph-numbers" {
        graph::enqueue(app, None, None, 1);
    } else {
        // (the height's number on its way: the number widgets' dots show, Height's takes it)
        let n = app.graph.node(scale).ok_or("no node")?;
        let at = wi(Op::Resize, "height")?;
        let q = graph::geom(n).inputs[at];
        let (z, pan) = (app.graph.zoom, app.graph.pan);
        let pointer = (pan.0 + (q.0 + 120.0) * z, crate::ui::BAR_H + pan.1 + q.1 * z);
        app.graph.drag = graph::Drag::Wire { from: Some((half_h, 0)), to: None, at: pointer, snap: Some((scale, at)) };
    }
    Ok(())
}

/// Some of ComfyUI's core nodes, run: Add Text + Quantize, Canny (collapsed), Resolution into an expression and a
/// text, a boolean switching between them.
/// Files to look at: a few turned shapes with a checkered picture on them, their points as splats, a figure walking on
/// the spot, a scale, a drawing.
fn demo_files(dir: &std::path::Path) -> Result<(), String> {
    use crate::mesh::{self, midi, ops, shapes, splat};
    let put = |name: &str, b: &[u8]| std::fs::write(dir.join(name), b).map_err(|e| e.to_string());
    let checks = image::RgbaImage::from_fn(512, 512, |x, y| {
        let c: [u8; 3] = if (x / 32 + y / 32) % 2 == 0 { [236, 120, 74] } else { [250, 226, 190] };
        image::Rgba([c[0], c[1], c[2], 255])
    });
    let mut all = Vec::new();
    for (kind, at, size) in [(4, [0.0, 0.0, 0.0], [1.2, 0.35, 1.2]), (1, [0.0, 0.3, 0.0], [0.6; 3]), (3, [0.9, 0.0, 0.2], [0.5, 0.8, 0.5]), (0, [-0.95, 0.0, 0.1], [0.45; 3])] {
        let mut s = shapes::shape(kind, size, 64);
        ops::transform(&mut s, &mesh::math::moved(at));
        let tex = s.put(mesh::Tex::png("checks", &checks));
        s.materials.push(mesh::Material { base_tex: Some(tex), roughness: 0.5, ..Default::default() });
        let m = s.materials.len() - 1;
        s.parts.iter_mut().for_each(|p| p.material = Some(m));
        all.push(s);
    }
    let scene = ops::merge(&all);
    mesh::save(&scene, &dir.join("shapes.glb"))?;
    put("dancer.glb", &dancer())?;
    let mut cloud = splat::Splats::default();
    for p in &scene.parts {
        for (v, uv) in p.pos.iter().zip(&p.uv) {
            let warm = ((uv[0] * 16.0) as u32 + (uv[1] * 16.0) as u32).is_multiple_of(2);
            cloud.pos.push(*v);
            cloud.size.push([0.012; 3]);
            cloud.turn.push([0.0, 0.0, 0.0, 1.0]);
            cloud.color.push(if warm { [0.35, 0.6, 0.95, 0.9] } else { [0.95, 0.9, 0.75, 0.9] });
        }
    }
    splat::save(&cloud, &dir.join("cloud.splat"))?;
    // a figure walking on the spot
    let mut bvh = String::from("HIERARCHY\nROOT Hips\n{\nOFFSET 0 0 0\nCHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation\n");
    let bone = |name: &str, off: &str, end: &str| format!("JOINT {name}\n{{\nOFFSET {off}\nCHANNELS 3 Zrotation Xrotation Yrotation\nEnd Site\n{{\nOFFSET {end}\n}}\n}}\n");
    let two = |a: &str, off: &str, b: &str, down: &str, end: &str| format!("JOINT {a}\n{{\nOFFSET {off}\nCHANNELS 3 Zrotation Xrotation Yrotation\n{}}}\n", bone(b, down, end));
    bvh += &two("LeftUpLeg", "9 0 0", "LeftLeg", "0 -42 0", "0 -42 0");
    bvh += &two("RightUpLeg", "-9 0 0", "RightLeg", "0 -42 0", "0 -42 0");
    bvh += "JOINT Spine\n{\nOFFSET 0 12 0\nCHANNELS 3 Zrotation Xrotation Yrotation\n";
    bvh += &bone("Head", "0 40 0", "0 20 0");
    bvh += &two("LeftArm", "17 34 0", "LeftForeArm", "4 -28 0", "0 -26 0");
    bvh += &two("RightArm", "-17 34 0", "RightForeArm", "-4 -28 0", "0 -26 0");
    bvh += "}\n}\nMOTION\nFrames: 60\nFrame Time: 0.0333333\n";
    for f in 0..60 {
        let s = (f as f32 / 30.0 * std::f32::consts::TAU).sin();
        let knee = |s: f32| 12.0 + 30.0 * (-s).max(0.0);
        let turns = [[0.0, -30.0 * s, 0.0], [0.0, knee(-s), 0.0], [0.0, 30.0 * s, 0.0], [0.0, knee(s), 0.0], [0.0, 4.0, 6.0 * s], [0.0; 3], [0.0, 28.0 * s, 0.0], [0.0, -25.0, 0.0], [0.0, -28.0 * s, 0.0], [0.0, -25.0, 0.0]];
        bvh += &format!("0 {} 0 0 0 0", 88.0 + 2.0 * s.abs());
        turns.iter().flatten().for_each(|v| bvh += &format!(" {v}"));
        bvh.push('\n');
    }
    put("walk.bvh", bvh.as_bytes())?;
    let notes = (0..48).map(|i| {
        let step = [0, 2, 4, 5, 7, 9, 11, 12][i % 8] as u8;
        let (start, low) = (i as f64 * 0.25, i % 4 == 0);
        midi::Note { start, end: start + if low { 1.0 } else { 0.24 }, key: if low { 36 + step } else { 60 + step }, hard: 0.5 + 0.1 * (i % 5) as f32, channel: low as u8, program: 0, track: low as usize, pan: 0.0 }
    });
    let tune = midi::Midi { notes: notes.collect(), tempos: vec![(0.0, 120.0)], time: (4, 4), scale: None, tracks: vec!["Lead".into(), "Bass".into()], bends: vec![], length: 12.0 };
    put("tune.mid", &midi::write(&tune))?;
    put("logo.svg", br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 80"><circle cx="40" cy="40" r="26" fill="#e87a4a"/><path d="M70 14h36v52H70z" fill="none" stroke="#333" stroke-width="5"/></svg>"##)?;
    put("words.srt", "1\n00:00:00,000 --> 00:00:02,000\n喵。\n".as_bytes())
}

/// A peg with four bones up its middle, which it bends by in two movements.
pub(crate) fn dancer() -> Vec<u8> {
    use crate::mesh::bones::{Bone, Bones, Clip, Hang, Track, Way, What};
    use crate::mesh::{self, gltf, math, shapes};
    let mut s = shapes::shape(1, [0.55, 1.6, 0.55], 48);
    let stripes = image::RgbaImage::from_fn(256, 256, |x, y| {
        let c: [u8; 3] = if y / 24 % 2 == 0 { [86, 132, 220] } else { [244, 238, 226] };
        // (a face, in front)
        let eye = |cx: i32| (x as i32 - cx).pow(2) + (y as i32 - 84).pow(2) < 60;
        image::Rgba(if eye(52) || eye(76) { [30, 30, 40, 255] } else { [c[0], c[1], c[2], 255] })
    });
    let bumps = image::RgbaImage::from_fn(256, 256, |x, _| image::Rgba([(128.0 + 60.0 * (x as f32 * 0.4).sin()) as u8, 128, 235, 255]));
    let (base_tex, normal_tex) = (Some(s.put(mesh::Tex::png("stripes", &stripes))), Some(s.put(mesh::Tex::png("ribs", &bumps))));
    s.materials = vec![mesh::Material { name: "cloth".into(), base_tex, normal_tex, ..Default::default() }];
    s.parts[0].material = Some(0);
    let low = s.bounds().lo[1];
    let whole = [0.0, 0.0, 0.0, 1.0];
    let (mut from, mut pulls) = (vec![0u32], Vec::new());
    for p in &s.parts[0].pos {
        let at = ((p[1] - low) / 0.4).clamp(0.0, 3.0);
        let (k, part) = ((at as u32).min(2), at - (at as u32).min(2) as f32);
        pulls.extend([(k, 1.0 - part), (k + 1, part)].into_iter().filter(|w| w.1 > 0.0));
        from.push(pulls.len() as u32);
    }
    let bones = (0..4).map(|k: usize| Bone { name: format!("spine_{k}"), up: k.checked_sub(1), rest: ([0.0, if k == 0 { low } else { 0.4 }, 0.0], whole, [1.0; 3]) }).collect();
    let bend = |axis: usize, name: &str, by: f32| Clip {
        name: name.into(),
        tracks: (1..4)
            .map(|bone| {
                let values = (0..=8).map(|t| {
                    let half = (by * (t as f32 / 4.0 * std::f32::consts::PI + bone as f32 * 0.5).sin()).to_radians() / 2.0;
                    let mut q = [0.0, 0.0, 0.0, half.cos()];
                    q[axis] = half.sin();
                    q
                });
                Track { bone, what: What::Turn, way: Way::Linear, times: (0..=8).map(|t| t as f32 * 0.25).collect(), values: values.collect() }
            })
            .collect(),
    };
    let skin = (0..4).map(|k| (k, math::moved([0.0, -low - 0.4 * k as f32, 0.0]))).collect();
    let moves = Bones { bones, skins: vec![skin], hangs: vec![Some(Hang { skin: 0, from, pulls })], clips: vec![bend(2, "sway", 28.0), bend(0, "nod", 20.0)] };
    gltf::write_with(&s, Some(&moves))
}

/// The nodes for these files at work, each on what the one before it made.
fn file_work_scene(app: &mut App) -> Result<(), String> {
    let dir = app.inputs_dir();
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    demo_files(&dir)?;
    std::fs::write(dir.join("photo1.png"), synthetic(640, 640, 0.9)).map_err(|e| e.to_string())?;
    let mut add = |op: Op, x: f32, y: f32| app.graph.add(op, x * 340.0, y);
    let (dancer, picture, placed) = (add(Op::LoadMesh, 0.0, 0.0), add(Op::LoadImage, 0.0, 440.0), add(Op::MeshTransform, 1.0, 0.0));
    let (seen, shown) = (add(Op::Render3d, 3.0, 0.0), add(Op::Preview, 4.0, 0.0));
    let (made, dressed, round) = (add(Op::Preview3d, 2.0, 0.0), add(Op::Preview3d, 2.0, 440.0), add(Op::Render3dVideo, 3.0, 440.0));
    let (tune, notes, synth, wave, colours) = (add(Op::LoadFile, 0.0, 840.0), add(Op::MidiInfo, 1.0, 840.0), add(Op::MidiSynth, 1.0, 1320.0), add(Op::Waveform, 2.0, 1320.0), add(Op::Spectrogram, 2.0, 1620.0));
    let (heard, words, lines, said) = (add(Op::Preview, 3.0, 1320.0), add(Op::LoadFile, 4.0, 520.0), add(Op::SubtitleParse, 5.0, 520.0), add(Op::Preview, 6.0, 520.0));
    let (cloud, points, dots) = (add(Op::LoadFile, 4.0, 1060.0), add(Op::Render3d, 5.0, 1060.0), add(Op::Preview, 6.0, 1060.0));
    let (walk, walks, film) = (add(Op::LoadFile, 4.0, 1600.0), add(Op::Render3dVideo, 5.0, 1600.0), add(Op::Preview, 6.0, 1600.0));
    let (heard2, turning) = (add(Op::Preview, 3.0, 1700.0), add(Op::Preview, 3.0, 980.0));
    // (a model goes by four wires: here all of them, there with another picture on it)
    for k in 0..4 {
        for (from, to) in [(dancer, placed), (placed, made), (placed, seen), (placed, round), (dancer, dressed)] {
            app.graph.connect(if to == dressed && k == 1 { picture } else { from }, if to == dressed && k == 1 { 0 } else { k }, to, k)?;
        }
    }
    for (from, out, to, slot) in [
        (seen, 0, shown, 0), (tune, 0, notes, 0), (tune, 0, synth, 0),
        (synth, 0, wave, 0), (synth, 0, colours, 0), (wave, 0, heard, 0), (colours, 0, heard2, 0), (words, 0, lines, 0), (lines, 0, said, 0), (cloud, 0, points, 0), (points, 0, dots, 0), (walk, 0, walks, 0), (walks, 0, film, 0), (round, 0, turning, 0),
    ] {
        app.graph.connect(from, out, to, slot)?;
    }
    for (id, key, v) in [
        (dancer, "mesh", json!("dancer.glb")), (placed, "ry", json!(20.0)), (seen, "time", json!(0.5)), (picture, "image", json!("photo1.png")), (tune, "file", json!("tune.mid")), (words, "file", json!("words.srt")),
        (cloud, "file", json!("cloud.splat")), (walk, "file", json!("walk.bvh")), (round, "width", json!(256)), (round, "height", json!(256)), (walks, "width", json!(256)), (walks, "height", json!(256)),
    ] {
        graph::set_param(app, id, key, v);
    }
    app.graph.pan = (10.0, 10.0);
    app.graph.zoom = 0.5;
    graph::enqueue(app, None, None, 1);
    Ok(())
}

/// A place under the open sky, of light: the sun is some thousand times a white sheet. Posts stand all around, those in front red, to the right
/// green, behind blue, to the left yellow.
fn sky(w: u32) -> crate::light::Light {
    use std::f32::consts::{PI, TAU};
    let sun = [0.45f32, 0.62, 0.64];
    crate::light::Light::exposed(image::Rgba32FImage::from_fn(w, w / 2, |x, y| {
        let (yaw, pitch) = (((x as f32 + 0.5) / w as f32 - 0.5) * TAU, (0.5 - (y as f32 + 0.5) / (w / 2) as f32) * PI);
        let v = [yaw.sin() * pitch.cos(), pitch.sin(), yaw.cos() * pitch.cos()];
        let near = (v[0] * sun[0] + v[1] * sun[1] + v[2] * sun[2]) / sun.iter().map(|c| c * c).sum::<f32>().sqrt();
        let mut c = if pitch > 0.0 {
            let k = (1.0 - v[1]).powi(3);
            [0.25 + 0.75 * k, 0.45 + 0.6 * k, 1.0]
        } else {
            // (squares of two metres on the ground, seen from 1.7 m)
            let far = 1.7 / -v[1];
            let odd = ((v[0] * far / 2.0).floor() + (v[2] * far / 2.0).floor()).rem_euclid(2.0);
            let k = (-far / 60.0).exp();
            [0.10 + 0.12 * odd, 0.13 + 0.13 * odd, 0.07 + 0.06 * odd].map(|c| c * k + 0.7 * (1.0 - k))
        };
        let glow = near.max(0.0).powi(400) * 6.0;
        c = c.map(|v| v + glow);
        if near > 0.9995 {
            c = [9000.0, 7600.0, 5600.0];
        }
        // (a post every 30°)
        let turn = (yaw / TAU * 12.0).round();
        if (yaw - turn * TAU / 12.0).abs() < 0.03 && (-0.35..0.3).contains(&pitch) {
            c = [[0.8, 0.05, 0.03], [0.05, 0.5, 0.08], [0.04, 0.1, 0.8], [0.8, 0.6, 0.02]][((turn / 3.0).round().rem_euclid(4.0)) as usize];
        }
        image::Rgba([c[0], c[1], c[2], 1.0])
    }))
}

fn panorama_scene(app: &mut App, scene: &str) -> Result<(), String> {
    let dir = app.inputs_dir();
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let file = match std::env::var_os("KORAT_DEMO_FILE").map(std::path::PathBuf::from) {
        Some(from) => {
            let to = dir.join(from.file_name().unwrap_or_default());
            std::fs::copy(&from, &to).map_err(|e| e.to_string())?;
            to
        }
        None => {
            let to = dir.join("sky.exr");
            std::fs::write(&to, sky(2048).exr(false)?).map_err(|e| e.to_string())?;
            to
        }
    };
    if scene != "graph-panorama" {
        crate::ui::expose::look_within(scene.ends_with("within"));
        crate::ui::gallery::open_files(app, vec![file]);
        return Ok(());
    }
    let mut add = |op: Op, x: f32, y: f32| app.graph.add(op, x * 330.0, y);
    let (from, cube, sides) = (add(Op::LoadImage, 0.0, 0.0), add(Op::PanoView, 1.0, 0.0), add(Op::Preview, 2.0, 0.0));
    let (view, words, back, whole) = (add(Op::PanoView, 1.0, 420.0), add(Op::TextOverlay, 2.0, 420.0), add(Op::PanoJoin, 3.0, 420.0), add(Op::Preview, 4.0, 420.0));
    let (turn, turned) = (add(Op::PanoTurn, 3.0, 0.0), add(Op::Preview, 4.0, 0.0));
    let (plain, shown) = (add(Op::HdrToSdr, 5.0, 0.0), add(Op::Preview, 6.0, 0.0));
    let kept = add(Op::SaveAny, 5.0, 420.0);
    let base = graph::port(Op::PanoJoin, "base").unwrap_or(2);
    for (a, b, port) in [(from, cube, 0), (cube, sides, 0), (from, view, 0), (view, words, 0), (words, back, 0), (from, back, base), (back, whole, 0), (from, turn, 0), (turn, turned, 0), (from, plain, 0), (plain, shown, 0), (back, kept, 0)] {
        app.graph.connect(a, 0, b, port)?;
    }
    let name = file.file_name().unwrap_or_default().to_string_lossy().into_owned();
    for (id, key, v) in [
        (from, "image", json!(name)), (cube, "views", json!("六面图")), (cube, "side", json!(512)), (view, "yaw", json!(-35)), (view, "fov", json!(60)), (back, "yaw", json!(-35)), (back, "fov", json!(60)),
        (words, "text", json!("Korat")), (words, "font_size", json!(24)), (words, "position", json!("中间")), (words, "align", json!("居中")), (turn, "yaw", json!(180)), (plain, "tone", json!("ACES")), (kept, "image_format", json!("exr")),
    ] {
        graph::set_param(app, id, key, v);
    }
    graph::refresh_families(app);
    app.graph.pan = (16.0, 60.0);
    app.graph.zoom = 0.62;
    graph::enqueue(app, None, None, 1);
    Ok(())
}

/// Save with what it is given: a picture, pictures in one that moves, a video, a sound, a text, a 3D model, a file; all but the video's run.
fn save_scene(app: &mut App) -> Result<(), String> {
    let dir = app.inputs_dir();
    std::fs::create_dir_all(dir.join("set")).map_err(|e| e.to_string())?;
    demo_files(&dir)?;
    more_files(&dir)?;
    for i in 0..4 {
        std::fs::write(dir.join(format!("set/{i}.png")), synthetic(480, 320, 0.2 * i as f32)).map_err(|e| e.to_string())?;
    }
    std::fs::write(dir.join("set/0.txt"), "a quiet valley at dusk").and_then(|()| std::fs::write(dir.join("clip.mp4"), [])).map_err(|e| e.to_string())?;
    let mut add = |op: Op, x: f32, y: f32| app.graph.add(op, x * 340.0, y);
    let (set_of, film, sound, words, shape, tune) = (add(Op::LoadFolder, 0.0, 0.0), add(Op::LoadVideo, 0.0, 200.0), add(Op::LoadAudio, 0.0, 580.0), add(Op::TextBox, 3.0, 0.0), add(Op::MeshPrimitive, 3.0, 420.0), add(Op::LoadFile, 3.0, 700.0));
    let saves = [(1.0, 0.0), (2.0, 0.0), (1.0, 440.0), (2.0, 440.0), (4.0, 0.0), (4.0, 440.0), (5.0, 440.0)].map(|(x, y)| add(Op::SaveAny, x, y));
    for (k, from) in [set_of, set_of, film, sound, words, shape, tune].into_iter().enumerate() {
        app.graph.connect(from, 0, saves[k], 0)?;
    }
    app.graph.connect(set_of, 1, saves[0], graph::port(Op::SaveAny, "caption").unwrap_or(1))?;
    for (id, key, v) in [
        (set_of, "folder", json!("set")), (film, "video", json!("clip.mp4")), (sound, "audio", json!("voice.wav")), (tune, "file", json!("tune.mid")),
        (saves[0], "image_format", json!("jpg")), (saves[1], "image_format", json!("gif")), (saves[2], "video_format", json!("mp4")), (saves[2], "mp4_codec", json!("h264")), (saves[4], "text_format", json!("json")),
    ] {
        graph::set_param(app, id, key, v);
    }
    graph::shapes::write(&mut app.graph, words, "{\"cat\": true}");
    graph::refresh_families(app);
    app.graph.pan = (16.0, 60.0);
    app.graph.zoom = 0.7;
    for id in saves.into_iter().filter(|s| *s != saves[2]) {
        graph::enqueue(app, Some(id), None, 1);
    }
    Ok(())
}

/// Files of the kinds that are no 3D: a sound, a table, a text, JSON, a pose, a picture few read, a ZIP, a part's drawing.
fn more_files(dir: &std::path::Path) -> Result<(), String> {
    let put = |name: &str, b: &[u8]| std::fs::write(dir.join(name), b).map_err(|e| e.to_string());
    let raw = crate::sound::raw_of("audio/pcm;rate=24000", "").ok_or("no such samples")?;
    let voice = (0..24000 * 4).map(|i| i as f32 / 24000.0).map(|t| (t * 1400.0).sin() * (t * 5.5).sin().abs() * (0.25 + 0.75 * (t * 1.3).sin().abs()));
    put("voice.wav", &raw.wav(&voice.flat_map(|v| ((v * 24000.0) as i16).to_le_bytes()).collect::<Vec<_>>()))?;
    put("scores.csv", format!("name,kind,score,note\n{}", (0..40).map(|i| format!("sample {i},{},{:.2},\"a, b\"\n", ["cat", "dog", "owl"][i % 3], 0.4 + (i * 37 % 60) as f32 / 100.0)).collect::<String>()).as_bytes())?;
    put("notes.md", "# 笔记\n\nA few *words* to read.\n\n- one\n- two\n- three\n".as_bytes())?;
    put("answer.json", br#"{"id":"gen-1","status":"done","images":[{"url":"https://example.com/1.png","width":1024,"height":1024}],"seed":42,"timings":{"inference":3.2}}"#)?;
    let at = [(0.5, 0.12), (0.5, 0.25), (0.4, 0.26), (0.33, 0.4), (0.28, 0.52), (0.6, 0.26), (0.69, 0.36), (0.78, 0.24), (0.44, 0.52), (0.42, 0.72), (0.41, 0.92), (0.56, 0.52), (0.6, 0.72), (0.58, 0.92), (0.48, 0.1), (0.52, 0.1), (0.46, 0.11), (0.54, 0.11)];
    let body = |dx: f64, k: f64| at.iter().flat_map(|(x, y)| [json!(x * 512.0 * k + dx), json!(y * 768.0 * k), json!(0.9)]).collect::<Vec<_>>();
    put("pose.json", json!({"canvas_width": 768, "canvas_height": 768, "people": [{"pose_keypoints_2d": body(0.0, 1.0)}, {"pose_keypoints_2d": body(360.0, 0.8)}]}).to_string().as_bytes())?;
    let sky = image::RgbaImage::from_fn(480, 300, |x, y| image::Rgba([(60 + x / 4) as u8, (90 + y / 3) as u8, (200 - y / 3) as u8, 255]));
    sky.save(dir.join("sky.tiff")).map_err(|e| e.to_string())?;
    put("pack.zip", &crate::mesh::zip::write(&[("readme.txt", b"hello"), ("images/1.png", &[0; 48000]), ("images/2.png", &[1; 52000]), ("model/a.bin", &[2; 900])]))?;
    put("bracket.step", b"ISO-10303-21;\nHEADER;\nENDSEC;\nEND-ISO-10303-21;\n")
}

/// The three kinds of Qwen3-TTS, run.
fn qwen_speech_scene(app: &mut App) -> Result<(), String> {
    let dir = app.inputs_dir();
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let tone = made::sound(24_000, (0..96_000).map(|i| 0.2 * (i as f32 * 0.05).sin() * (i as f32 * 0.0004).sin()).collect());
    std::fs::write(dir.join("voice.wav"), tone).map_err(|e| e.to_string())?;
    let mut add = |op: Op, x: f32, y: f32| app.graph.add(op, x, y);
    let kinds = [("CustomVoice", 0.0), ("VoiceDesign", 380.0), ("Base", 1140.0)].map(|(k, x)| (k, add(Op::LoadSpeech, x, 0.0), add(Op::Speak, x, 150.0)));
    let sound = add(Op::LoadAudio, 760.0, 560.0);
    for (kind, load, say) in kinds {
        app.graph.connect(load, 0, say, 0)?;
        graph::set_param(app, load, "model", json!(format!("Qwen3-TTS-1.7B-{kind}/model.safetensors")));
        graph::set_param(app, say, "text", json!("The meeting is at three. Bring your laptop, please."));
        graph::set_param(app, say, "language", json!("英语"));
    }
    wire(&mut app.graph, sound, 0, kinds[2].2, "audio")?;
    for (id, key, v) in [
        (kinds[0].2, "named", json!("serena")),
        (kinds[0].2, "manner", json!("Very happy, a little out of breath.")),
        (kinds[1].2, "described", json!("An old sailor with a deep, rough voice, in no hurry.")),
        (sound, "audio", json!("voice.wav")),
    ] {
        graph::set_param(app, id, key, v);
    }
    graph::refresh_families(app);
    app.graph.pan = (24.0, 90.0);
    app.graph.zoom = 0.72;
    graph::enqueue(app, None, None, 1);
    Ok(())
}

/// Two texts spoken, run: one in a voice picked by its traits, one in that of a recording.
fn speech_scene(app: &mut App) -> Result<(), String> {
    let dir = app.inputs_dir();
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let tone = made::sound(24_000, (0..96_000).map(|i| 0.2 * (i as f32 * 0.05).sin() * (i as f32 * 0.0004).sin()).collect());
    std::fs::write(dir.join("voice.wav"), tone).map_err(|e| e.to_string())?;
    let mut add = |op: Op, x: f32, y: f32| app.graph.add(op, x, y);
    let (model, own, sound, like) = (add(Op::LoadSpeech, 0.0, 0.0), add(Op::Speak, 380.0, 0.0), add(Op::LoadAudio, 0.0, 220.0), add(Op::Speak, 800.0, 0.0));
    for (from, to, key) in [(model, own, "model"), (model, like, "model"), (sound, like, "audio")] {
        wire(&mut app.graph, from, 0, to, key)?;
    }
    for (id, key, v) in [
        (model, "model", json!("OmniVoice/model.safetensors")),
        (own, "text", json!("今天下午三点开会，别忘了带上电脑。[laughter]")),
        (own, "sex", json!("女")),
        (own, "accent", json!("四川话")),
        (sound, "audio", json!("voice.wav")),
        (like, "text", json!("The meeting is at three. Bring your laptop, please.")),
        (like, "ref_text", json!("The weather is lovely today.")),
        (like, "language", json!("英语")),
        (like, "duration", json!(4.0)),
    ] {
        graph::set_param(app, id, key, v);
    }
    graph::refresh_families(app);
    app.graph.pan = (24.0, 90.0);
    app.graph.zoom = 0.72;
    graph::enqueue(app, None, None, 1);
    Ok(())
}

/// Nodes wired as they are used, by columns, some with their advanced options open: `demo/nodes.json`, a scene "nodes-<name>" each.
fn nodes_scene(app: &mut App, scene: &str) -> Result<(), String> {
    let all: serde_json::Value = serde_json::from_str(include_str!("demo/nodes.json")).map_err(|e| e.to_string())?;
    let s = all.get(scene).ok_or_else(|| format!("no scene nodes-{scene}: {}", all.as_object().into_iter().flatten().map(|x| x.0.as_str()).collect::<Vec<_>>().join(", ")))?;
    let dir = app.inputs_dir();
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    for (name, h) in [("a.png", 0.1), ("b.png", 0.6)] {
        std::fs::write(dir.join(name), synthetic(480, 320, h)).map_err(|e| e.to_string())?;
    }
    std::fs::write(dir.join("scene.exr"), [0x76, 0x2F, 0x31, 0x01]).map_err(|e| e.to_string())?;
    let tone = made::sound(24_000, (0..96_000).map(|i| 0.2 * (i as f32 * 0.05).sin() * (i as f32 * 0.0004).sin()).collect());
    std::fs::write(dir.join("voice.wav"), tone).map_err(|e| e.to_string())?;
    let list = |k: &str| s[k].as_array().cloned().unwrap_or_default();
    let word = |v: &serde_json::Value| v.as_str().unwrap_or_default().to_owned();
    let mut ids: HashMap<String, (u64, u64)> = HashMap::new();
    for n in list("nodes") {
        let column = n[2].as_u64().unwrap_or(0);
        ids.insert(word(&n[0]), (app.graph.add(Op::named(&word(&n[1])), column as f32 * 380.0, 0.0), column));
    }
    let of = |name: &str| ids.get(name).map(|x| x.0).ok_or_else(|| format!("no node {name}"));
    // (the models first: what they are decides where a wire may go)
    for n in list("nodes") {
        let id = of(&word(&n[0]))?;
        for (key, v) in n[3].as_object().into_iter().flatten() {
            if key == "_boxes" {
                let boxes = v.as_array().into_iter().flatten().map(|b| {
                    let at = |k: usize| b[k].as_f64().unwrap_or(0.0) as f32;
                    crate::form::LayoutBox { caption: word(&b[0]), x0: at(1), y0: at(2), x1: at(3), y1: at(4), ..Default::default() }
                });
                app.graph.node_mut(id).ok_or("no node")?.layout = boxes.collect();
            } else {
                graph::set_param(app, id, key, v.clone());
            }
        }
    }
    for w in list("wires") {
        let (from, out, to, key) = (of(&word(&w[0]))?, word(&w[1]), of(&word(&w[2]))?, word(&w[3]));
        let slot = app.graph.node(from).and_then(|n| graph::def(n.op).outputs.iter().position(|s| s.key.strip_prefix(graph::OUT) == Some(&*out))).ok_or_else(|| format!("{}: no output {out}", w[0]))?;
        wire(&mut app.graph, from, slot, to, &key).map_err(|e| format!("{} -> {} {key}: {e}", w[0], w[2]))?;
        graph::refresh_families(app);
    }
    for k in list("open") {
        graph::press_button(app, of(&word(&k))?, graph::REST);
    }
    graph::refresh_families(app);
    // (one under another in its column)
    let mut under: HashMap<u64, f32> = HashMap::new();
    for n in list("nodes") {
        let (id, column) = ids[&word(&n[0])];
        let y = under.entry(column).or_insert(0.0);
        if let Some(n) = app.graph.node_mut(id) {
            n.y = *y;
            *y += graph::geom(n).h + 28.0;
        }
    }
    app.graph.pan = (24.0, 90.0);
    app.graph.zoom = s["zoom"].as_f64().unwrap_or(0.9) as f32;
    if let Some(e) = s["editor"].as_array() {
        graph::press_button(app, of(&word(&e[0]))?, &word(&e[1]));
    }
    Ok(())
}

/// Two people talk: a voice cloned and kept, one loaded, a dialogue in both, run. "graph-voices-more": the node's advanced options open.
fn voices_scene(app: &mut App, scene: &str) -> Result<(), String> {
    let dir = app.inputs_dir();
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let tone = made::sound(24_000, (0..96_000).map(|i| 0.2 * (i as f32 * 0.05).sin() * (i as f32 * 0.0004).sin()).collect());
    std::fs::write(dir.join("voice.wav"), tone).map_err(|e| e.to_string())?;
    let mut add = |op: Op, x: f32, y: f32| app.graph.add(op, x * 380.0, y);
    let (sound, model, make) = (add(Op::LoadAudio, 0.0, 0.0), add(Op::LoadSpeech, 1.0, 0.0), add(Op::named("create-voice"), 1.0, 150.0));
    let (keep, load, say) = (add(Op::named("save-voice"), 2.0, 430.0), add(Op::named("load-voice"), 1.0, 480.0), add(Op::Speak, 2.0, 0.0));
    let (heard, titles) = (add(Op::Preview, 3.0, 0.0), add(Op::SaveAny, 3.0, 380.0));
    for (from, out, to, key) in [(model, 0, say, "model"), (sound, 0, make, "audio"), (make, 0, say, "voice_1"), (load, 0, say, "voice_2"), (make, 0, keep, "voice"), (say, 0, heard, "input"), (say, 1, titles, "input")] {
        wire(&mut app.graph, from, out, to, key)?;
    }
    for (id, key, v) in [
        (sound, "audio", json!("voice.wav")),
        (model, "model", json!("VoxCPM2/model.safetensors")),
        (model, "loras", json!([["narrator_zh_voxcpm2.safetensors", 0.8]])),
        (make, "name", json!("小明")),
        (make, "ref_text", json!("今天天气真好，我们出去走走吧。")),
        (load, "voice", json!("旁白")),
        (say, "text", json!("旁白：雨停了，山路上只剩下两个人。\n小明（小声）：你听见了吗？[停顿 1]\n旁白：没有人回答。")),
    ] {
        graph::set_param(app, id, key, v);
    }
    graph::refresh_families(app);
    if scene == "graph-voices-more" {
        graph::press_button(app, say, graph::REST);
        for id in [keep, heard, titles, sound] {
            graph::remove_node(app, id);
        }
    }
    app.graph.pan = (24.0, 90.0);
    app.graph.zoom = 0.9;
    if scene == "graph-voices" {
        graph::enqueue(app, None, None, 1);
    }
    Ok(())
}

/// A picture made larger, run.
fn upscale_scene(app: &mut App) -> Result<(), String> {
    let dir = app.inputs_dir();
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    std::fs::write(dir.join("small.png"), synthetic(480, 320, 0.4)).map_err(|e| e.to_string())?;
    let mut add = |op: Op, x: f32, y: f32| app.graph.add(op, x, y);
    let (sr, vae, photo) = (add(Op::LoadModel, 0.0, 0.0), add(Op::LoadVae, 0.0, 190.0), add(Op::LoadImage, 0.0, 330.0));
    let (still, see) = (add(Op::Upscale, 380.0, 0.0), add(Op::Preview, 760.0, 0.0));
    graph::set_param(app, photo, "image", json!("small.png"));
    load_pictures(app, photo, &[0.4]);
    for (id, key, v) in [(sr, "dit", "Kandinsky-ImageSR-2.0-INT8-ConvRot.safetensors"), (vae, "vae", "ae.safetensors")] {
        graph::set_param(app, id, key, json!(v));
    }
    let port = |key| graph::port(Op::Upscale, key).unwrap_or(1);
    for (from, to, slot) in [(sr, still, 0), (vae, still, port("vae")), (photo, still, port("image")), (still, see, 0)] {
        app.graph.connect(from, 0, to, slot)?;
    }
    graph::refresh_families(app);
    app.graph.pan = (24.0, 90.0);
    app.graph.zoom = 0.72;
    graph::enqueue(app, None, None, 1);
    Ok(())
}

/// A picture's figure put into a video (SCAIL-2, with masks from Segment), run. "graph-figure-ready": before a run.
fn figure_scene(app: &mut App, scene: &str) -> Result<(), String> {
    let dir = app.inputs_dir();
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    std::fs::write(dir.join("small.png"), synthetic(480, 320, 0.4)).map_err(|e| e.to_string())?;
    std::fs::write(dir.join("walk.mp4"), []).map_err(|e| e.to_string())?;
    let mut add = |op: Op, x: f32, y: f32| app.graph.add(op, x * 390.0, y);
    let (photo, film) = (add(Op::LoadImage, 0.0, 0.0), add(Op::LoadVideo, 0.0, 420.0));
    let (sam, seen, moving) = (add(Op::LoadVision, 1.0, 0.0), add(Op::VisionSegment, 1.0, 130.0), add(Op::VisionSegment, 1.0, 620.0));
    let (scail, te, vae) = (add(Op::LoadModel, 2.0, 0.0), add(Op::LoadTe, 2.0, 210.0), add(Op::LoadVae, 2.0, 340.0));
    let (put, see) = (add(Op::MoveFigure, 3.0, 0.0), add(Op::Preview, 4.0, 0.0));
    for (id, key, v) in [
        (photo, "image", json!("small.png")),
        (film, "video", json!("walk.mp4")),
        (scail, "dit", json!("wan2.1_14B_SCAIL_2_int8_convrot.safetensors")),
        (scail, "loras", json!([["wan2.1_SCAIL_2_DPO_lora_bf16.safetensors", 1.0]])),
        (seen, "words", json!("person")),
        (seen, "merge", json!(false)),
        (moving, "words", json!("person")),
        (moving, "merge", json!(false)),
        (put, "prompt", json!("A girl in a red coat walks through a busy street.")),
        (put, "replace", json!(true)),
    ] {
        graph::set_param(app, id, key, v);
    }
    load_pictures(app, photo, &[0.4]);
    let at = |op, key| graph::port(op, key).unwrap_or(0);
    let (mv, seg) = (Op::MoveFigure, Op::VisionSegment);
    for (from, to, slot) in [
        (scail, put, 0), (te, put, at(mv, "te")), (vae, put, at(mv, "vae")), (photo, put, at(mv, "image")), (film, put, at(mv, "video")), (sam, seen, 0), (sam, moving, 0), (photo, seen, at(seg, "image")), (film, moving, at(seg, "image")),
        (seen, put, at(mv, "mask")), (moving, put, at(mv, "mask_video")), (put, see, 0),
    ] {
        app.graph.connect(from, 0, to, slot)?;
    }
    graph::refresh_families(app);
    app.graph.pan = (24.0, 24.0);
    app.graph.zoom = 0.62;
    if scene != "graph-figure-ready" {
        graph::enqueue(app, None, None, 1);
    }
    Ok(())
}

/// What is where: a picture cut by marks and by words, a video by words. "graph-segment-ready": before a run; "graph-segment-marks", "graph-segment-film": the marks'
/// editor on the picture, on a frame of the video.
fn segment_scene(app: &mut App, scene: &str) -> Result<(), String> {
    let dir = app.inputs_dir();
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    std::fs::write(dir.join("street.png"), synthetic(768, 512, 0.9)).map_err(|e| e.to_string())?;
    std::fs::write(dir.join("walk.mp4"), []).map_err(|e| e.to_string())?;
    let mut add = |op: Op, x: f32, y: f32| app.graph.add(op, x * 360.0, y);
    let (photo, film) = (add(Op::LoadImage, 0.0, -200.0), add(Op::LoadVideo, 0.0, 240.0));
    let sam = add(Op::LoadVision, 0.0, -340.0);
    let (marked, named, followed) = (add(Op::VisionSegment, 1.0, -340.0), add(Op::VisionSegment, 2.0, -340.0), add(Op::VisionSegment, 1.0, 330.0));
    let (show, on) = (add(Op::Preview, 3.0, -340.0), add(Op::Preview, 4.0, -340.0));
    graph::set_param(app, photo, "image", json!("street.png"));
    load_pictures(app, photo, &[0.9]);
    let port = |op, key| graph::port(op, key).unwrap_or(1);
    for (from, to, slot) in [
        (sam, marked, 0),
        (sam, named, 0),
        (sam, followed, 0),
        (photo, marked, port(Op::VisionSegment, "image")),
        (photo, named, port(Op::VisionSegment, "image")),
        (film, followed, port(Op::VisionSegment, "image")),
        (named, show, 0),
    ] {
        app.graph.connect(from, 0, to, slot)?;
    }
    app.graph.connect(marked, 2, on, 0)?;
    let marks = json!([{"object": 1, "x": 0.3, "y": 0.56}, {"object": 1, "x": 0.42, "y": 0.8, "keep": false}, {"object": 2, "box": [0.56, 0.3, 0.86, 0.82]}]);
    for (id, key, v) in [
        (sam, "model", json!("sam3/model.safetensors")),
        (film, "video", json!("walk.mp4")),
        (marked, "marks", marks),
        (named, "words", json!("person, red car")),
        (named, "merge", json!(false)),
        (followed, "words", json!("person")),
    ] {
        graph::set_param(app, id, key, v);
    }
    graph::refresh_families(app);
    app.graph.pan = (16.0, 200.0);
    app.graph.zoom = 0.5;
    match scene {
        "graph-segment-ready" => return Ok(()),
        "graph-segment-marks" => graph::open_editor(app, marked, graph::EditorKind::Marks),
        "graph-segment-film" => {
            graph::set_param(app, followed, "words", json!(""));
            graph::marks::set_marks(app, followed, "marks", &[graph::marks::Mark { object: 1, frame: 0, keep: true, at: graph::marks::At::Box([0.2, 0.3, 0.45, 0.8]) }]);
            graph::open_editor(app, followed, graph::EditorKind::Marks);
        }
        _ => graph::enqueue(app, None, None, 1),
    }
    Ok(())
}

fn files_scene(app: &mut App, scene: &str) -> Result<(), String> {
    let dir = app.inputs_dir();
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    match std::env::var_os("KORAT_DEMO_FILES") {
        Some(from) => std::fs::read_dir(from).map_err(|e| e.to_string())?.flatten().for_each(|e| drop(std::fs::copy(e.path(), dir.join(e.file_name())))),
        None => demo_files(&dir)?,
    }
    let every = scene.starts_with("graph-formats");
    if every && std::env::var_os("KORAT_DEMO_FILES").is_none() {
        more_files(&dir)?;
    }
    let mut names: Vec<String> = std::fs::read_dir(&dir).map_err(|e| e.to_string())?.flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect();
    names.sort();
    let mut made = Vec::new();
    for (i, name) in names.iter().enumerate() {
        let path = dir.join(name);
        let Some(ty) = crate::outputs::played(&path).or_else(|| crate::outputs::kind_of_file(&path)) else { continue };
        let op = match ty {
            graph::Ty::Mesh => Op::LoadMesh,
            graph::Ty::Audio => Op::LoadAudio,
            graph::Ty::Video => Op::LoadVideo,
            _ => Op::LoadFile,
        };
        let (x, y) = if every { ((i % 5) as f32 * 330.0, (i / 5) as f32 * 350.0) } else { ((i % 4) as f32 * 340.0, (i / 4) as f32 * 460.0) };
        let id = app.graph.add(op, x, y);
        graph::set_param(app, id, graph::loader_key(op).unwrap_or("file"), json!(name));
        made.push((ty, path, id));
    }
    // (what a run would have made of the first: on a Preview, all of them)
    let out = app.graph.add(Op::Preview, if every { 1720.0 } else { 1380.0 }, 60.0);
    if let Some((_, _, id)) = made.get(3) {
        app.graph.connect(*id, 0, out, 0)?;
    }
    let shown: Vec<u64> = made
        .iter()
        .map(|(ty, path, _)| {
            let job = app.next_key();
            app.jobs.insert(job, Job { state: "done".into(), video: *ty == graph::Ty::Video, kind: Some(*ty), file: Some(path.clone()), ..Job::default() });
            job
        })
        .collect();
    let wanted = [("mesh", graph::Ty::Mesh), ("motion", graph::Ty::Motion), ("splat", graph::Ty::Splat), ("midi", graph::Ty::Midi), ("file", graph::Ty::File)];
    let wanted = wanted.into_iter().find(|(name, _)| scene.strip_prefix("graph-files-") == Some(name)).map(|w| w.1);
    let first = made.iter().zip(&shown).find(|((ty, ..), _)| Some(*ty) == wanted).map(|(_, j)| *j);
    if let Some(n) = app.graph.node_mut(out) {
        (n.shown, n.state) = (shown, graph::State::Done);
    }
    app.viewer = first.map(crate::app::ViewTarget::Job);
    if every {
        // (one file by its name in the viewer; and what is no file at all)
        let one = scene.strip_prefix("graph-formats-").and_then(|w| made.iter().find(|(_, p, _)| p.file_name().is_some_and(|f| f.to_string_lossy().starts_with(w))));
        app.viewer = one.map(|(ty, p, _)| crate::app::ViewTarget::File(*ty, p.clone()));
        let (gate, latent) = (app.graph.add(Op::Gateway, 1720.0, 420.0), app.graph.add(Op::EmptyLatent, 2520.0, 60.0));
        for (k, from) in [gate, latent].into_iter().enumerate() {
            let show = app.graph.add(Op::Preview, [2060.0, 2520.0][k], [420.0, 360.0][k]);
            app.graph.connect(from, 0, show, 0)?;
            graph::enqueue(app, Some(show), None, 1);
        }
    }
    if scene == "graph-files-assets" {
        app.saved.side = "media".into();
    }
    app.graph.pan = (20.0, 20.0);
    app.graph.zoom = if every { 0.62 } else { 0.75 };
    if scene == "graph-formats-previews" {
        (app.graph.pan, app.graph.zoom) = ((-1560.0, 20.0), 0.95);
    }
    Ok(())
}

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
    let expr = g.add(Op::Formula, 1780.0, 0.0);
    let fmt = g.add(Op::TextBox, 1780.0, 360.0);
    let flag = g.add(Op::Boolean, 1440.0, 420.0);
    let sw = g.add(Op::IfElse, 2120.0, 200.0);
    let said = g.add(Op::Preview, 2440.0, 200.0);
    graph::shapes::write(g, expr, "width * height / 1e6");
    graph::shapes::write(g, fmt, "{宽度} × {高度}");
    g.connect(load, 0, text, 0)?;
    g.connect(text, 0, quant, 0)?;
    g.connect(quant, 0, shown, 0)?;
    g.connect(load, 0, canny, 0)?;
    g.connect(canny, 0, edges, 0)?;
    for (k, to) in [(0, 0), (1, 1)] {
        g.connect(res, k, expr, to)?;
        g.connect(res, k, fmt, to)?;
    }
    g.connect(fmt, 0, sw, 0)?;
    g.connect(expr, 0, sw, 1)?;
    g.connect(flag, 0, sw, wi(Op::IfElse, "condition")?)?;
    g.connect(sw, 0, said, 0)?;
    set(app, text, "text", json!("Korat 喵"));
    set(app, text, "font_size", json!(9.0));
    set(app, quant, "colors", json!(6.0));
    set(app, flag, "value", json!(true));
    set(app, res, "aspect_ratio", json!("16:9"));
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
            let (w, h) = imgops::canvas_size(input.natural, pics::FULL);
            let mut px = vec![0u8; (w * h) as usize];
            let dy = k as f32 * 0.05;
            imgops::stroke_mask(&mut px, w, h, (w as f32 * 0.62, h as f32 * (0.22 + dy)), (w as f32 * 0.78, h as f32 * (0.3 + dy)), w as f32 * 0.08, true);
            crate::paint::Paint::new(w, h, px, input.pic)
        });
        if let Some(n) = app.graph.node_mut(id) {
            n.images.push(graph::Loaded { input, file: format!("demo{k}.png"), mask });
        }
    }
}

/// A machine as the instance dialog sees it: two instances there, each with a backend of its own (`dev`: the probe for
/// the one being changed, its backend's `ls`).
fn machine_probe(dev: bool) -> crate::machine::Probe {
    let rdna4 = json!([{"id": "rdna4", "vendor": "amd", "gfx": ["gfx1200", "gfx1201"], "device": "RDNA 4", "label": "RDNA 4 Korat1.5", "kernels": "korat", "korat": "1.5"}]);
    let ls = json!({
        "version": "0.5.0", "api": 4, "current": null, "current_version": null, "versions": [],
        "instances": [
            {"name": "moss", "running": true, "studio": "127.0.0.1:8300", "port": 8300, "version": "0.5.0", "module": "rdna4", "module_choice": "rdna4",
             "backend": "/home/u/.korat/backends/moss", "modules": rdna4, "model_dirs": [{"path": "/home/u/ComfyUI/models", "exists": true}, {"path": "/data/models", "exists": true}]},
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

/// What the Agent's look at a machine answers in a picture: the demo's machine, or for some hosts what a login may still
/// need (`new…`: its host key trusted, `locked…`: a password, `off…`: nothing answers).
pub fn probed(host: &str, trust_new: bool) -> Result<crate::machine::Probe, crate::machine::Reach> {
    use crate::machine::Reach;
    match host.rsplit('@').next().unwrap_or(host) {
        h if h.starts_with("new") && !trust_new => Err(Reach::HostKey),
        h if h.starts_with("locked") => Err(Reach::Auth),
        h if h.starts_with("off") => Err(Reach::Unreachable("Operation timed out".into())),
        _ => Ok(crate::machine::parse_probe(&format!("hostname=gpu-box\n{DEVICES}kfd=ok\nshell=bash /usr/bin/bash\nshell=sh /usr/bin/sh\nhome=/home/u/.korat\n"))),
    }
}

/// What the probe of the demo machine finds: the system, the CPU, memory, an NVMe drive, an RX 9070 XT and the
/// CPU's integrated GPU.
const DEVICES: &str = "os=Linux\nosname=Ubuntu 26.04.1 LTS\narch=x86_64\ncpu=AMD Ryzen 7 7700 8-Core Processor\nthreads=16\nram=32109547520\nnvme=2048408248320 BIWIN X570 2TB\ngpu=120001 17095983104\ngpu=100306 0\n";

/// A release index as getkorat.com serves it: a stable backend and a newer beta (each a trunk and kernel libraries: RDNA
/// 4, the beta with an older one too, and Blackwell), a newer app.
fn release_index() -> crate::releases::Index {
    let trunk = |v: &str| json!({"name": format!("korat-service-{v}-linux-x86_64.tar.gz"), "kind": "service", "path": format!("service/v{v}/t.tar.gz"), "sha256": "00", "bytes": 13u64 << 20, "os": "linux", "arch": "x86_64"});
    let module = |v: &str, id: &str, vendor: &str, gfx: &[&str], korat: &str, mb: u64| {
        json!({"name": format!("korat-{id}-{v}-linux-x86_64.tar.gz"), "kind": "library", "path": format!("service/v{v}/{id}.tar.gz"), "sha256": "00", "bytes": mb << 20,
               "os": "linux", "arch": "x86_64", "library": {"id": id, "vendor": vendor, "gfx": gfx, "kernels": "korat", "korat": korat}})
    };
    let backend: Vec<serde_json::Value> = [("0.5.1", "beta", "2026-12-20"), ("0.5.0", "stable", "2026-12-18")]
        .iter()
        .map(|(v, ch, date)| {
            let mut files = vec![trunk(v), module(v, "rdna4", "amd", &["gfx1200", "gfx1201"], "1.5", 100), module(v, "blackwell", "nvidia", &["sm_120"], "1.0", 40)];
            if *ch == "beta" {
                files.push(module(v, "rdna4-14", "amd", &["gfx1200", "gfx1201"], "1.4", 110));
            }
            json!({"version": v, "channel": ch, "date": date, "api": crate::releases::API_MAX, "files": files})
        })
        .collect();
    let (os, arch) = crate::releases::this_platform();
    let idx = json!({"schema": 1, "service": backend, "app": [
        {"version": "9.9.0", "channel": "stable", "date": "2026-12-20", "files": [{"name": "Korat-9.9.0.dmg", "path": "app/v9.9.0/Korat-9.9.0.dmg", "sha256": "00", "bytes": 30 << 20, "os": os, "arch": arch}]}]});
    crate::releases::parse(idx.to_string().as_bytes(), crate::releases::ORIGIN).unwrap_or_default()
}

/// Keys and own providers of made-up services, the language models kept of some, the page at one of them.
fn media_settings(app: &mut App, scene: &str) {
    use crate::api::{Model, Trial};
    use crate::media::{Key, Own, OwnModel};
    let key = |id: &str, provider: &str, name: &str, has_key| Key { id: id.into(), provider: provider.into(), name: name.into(), has_key, ..Key::default() };
    let model = |key: &str, id: &str| OwnModel { key: key.into(), id: id.into(), ..OwnModel::default() };
    if scene != "home-media-empty" && scene != "home-api-empty" {
        app.saved.media.keys = vec![
            key("k1", "openai", "1", true),
            key("k2", "openai", "工作室", true),
            key("k3", "chatgpt", "cat@example.com", true),
            key("k4", "own-a", "1", true),
            key("k5", "volcengine", "1", true),
            key("k6", "own-k", "1", true),
            key("k7", "anthropic", "1", true),
            key("k8", "moonshot", "1", true),
            key("k9", "dashscope", "1", true),
        ];
        // (keys at another region, one with a workspace)
        let region = |id: &str, i: usize| crate::media::catalog::provider(id).map(|p| p.regions[i].base.clone()).unwrap_or_default();
        app.saved.media.keys[1].region = region("openai", 2);
        app.saved.media.keys[8].region = region("dashscope", 1);
        app.saved.media.keys[8].plain.insert("workspace".into(), "ws-1a2b3c".into());
        let kling = crate::media::catalog::provider("kling").map(|p| p.base.clone()).unwrap_or_default();
        app.saved.media.own = vec![
            Own {
                id: "own-a".into(),
                name: "中转站".into(),
                protocol: crate::media::COMMON.into(),
                base: "https://relay.example/v1".into(),
                models: vec![model("gpt-image-2", ""), OwnModel { protocol: "bfl".into(), base: "https://relay.example/bfl".into(), ..model("flux-2-pro", "black-forest-labs/flux-2-pro") }, model("flux-2-max", "")],
            },
            Own { id: "own-k".into(), name: "Kling AI".into(), protocol: "kling".into(), base: kling, models: Vec::new() },
            Own { id: "own-h".into(), name: "这台电脑".into(), protocol: crate::media::COMMON.into(), base: "http://localhost:11434/v1".into(), models: Vec::new() },
        ];
        if scene.contains("custom") {
            app.saved.media.keys.push(key("kc", "own-c", "1", true));
            app.saved.media.own.push(Own { id: "own-c".into(), name: "新出的那家".into(), protocol: crate::media::CUSTOM.into(), base: "https://api.example.com/v1".into(), models: Vec::new() });
        }
        // (on: those with a key and the user's own, as settings of before the switch are read; one with a key turned off)
        (app.saved.media.on, app.saved.media.on_llm) = (None, None);
        app.saved.media.settle();
        app.saved.media.set_both("moonshot", false);
        // (the media models of the ones built in, as their lists had them)
        let has = |all: &[&str]| all.iter().map(|k| model(k, "")).collect::<Vec<_>>();
        app.saved.media.has = [
            ("openai", has(&["gpt-image-2", "gpt-image-2-5-flare", "gpt-audio-1-5"])),
            ("chatgpt", has(&["gpt-image-2"])),
            ("volcengine", has(&["seedream-5-5", "seedream-5-0-pro", "seedance-2-6", "seedance-2-5"])),
            ("dashscope", has(&["qwen-image-3-0-pro", "qwen-image-3-0", "wan2-7-image"])),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_owned(), v))
        .collect();
        let m = |id: &str, context, vision| Model { id: id.into(), context, vision, ..Model::default() };
        app.saved.media.llm = [
            ("own-a", vec![m("anthropic/claude-opus-5.5", 1_000_000, true), m("anthropic/claude-haiku-5.5", 200_000, true), m("deepseek/deepseek-v4.1", 128_000, false), m("qwen/qwen4-35b-a3b", 262_144, false)]),
            ("anthropic", vec![m("claude-opus-5-5", 1_000_000, true), m("claude-fable-5-2", 1_000_000, true)]),
            ("openai", vec![m("gpt-5.4", 1_000_000, true)]),
            ("moonshot", vec![m("kimi-k3", 262_144, true)]),
            ("chatgpt", vec![m("gpt-5.4-codex", 400_000, true)]),
            ("own-h", vec![m("qwen4-35b-a3b", 262_144, false)]),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_owned(), v))
        .collect();
        app.api.trials.insert(("own-a".into(), "anthropic/claude-opus-5.5".into()), Trial::Done(1240));
        app.api.trials.insert(("own-a".into(), "deepseek/deepseek-v4.1".into()), Trial::Failed("请求太多，或者额度用完了：Rate limit exceeded".into()));
        let list = serde_json::json!(["kling-v2-master", "sora-2-pro", "nano-banana-hd", "wan2.5-i2v-preview", "real-esrgan"]);
        let rest = crate::media::reach::recognise(&app.saved.media.own[0], &crate::media::reach::read(&list), &Default::default()).unknown;
        if scene == "home-media-naming" {
            app.media_desk.naming = rest.first().cloned();
        }
        app.media_desk.unknown.insert("own-a".into(), rest);
        app.media_desk.found.insert("own-a".into(), [&app.saved.media.own[0].models[..], &[model("seedream-5-5", "bytedance/seedream-5.5"), model("kling-3-0", "")]].concat());
    }
    let picked = match scene {
        "home-media-own" | "home-media-pick" | "home-media-pull" | "home-media-model" | "home-media-naming" | "home-api-edit" | "home-api-pick" | "home-media-own-set" | "home-media-own-new" | "home-media-own-delete" => "own-a",
        "home-media-maker" => "own-k",
        "home-media-custom" | "home-media-custom-set" => "own-c",
        "home-media-key-edit" => "dashscope",
        "home-media-key-new" => "openai",
        "home-api" => "anthropic",
        // (the Agent's Claude Agent: its host draws that side)
        "home-api-claude" => "claude-agent",
        _ => scene.strip_prefix("home-media-").filter(|id| crate::media::catalog::provider(id).is_some()).unwrap_or("openai"),
    };
    crate::media::show(app, picked);
    if scene == "home-media-key-edit" {
        crate::media::edit_key(app, "k9");
    }
    if scene == "home-media-key-new" {
        crate::media::new_key(app, "openai");
    }
    match scene {
        "home-media-own-new" => crate::media::new_own(app),
        "home-media-custom-set" => crate::media::set_own(app, "own-c"),
        "home-media-own-set" | "home-media-own-delete" => crate::media::set_own(app, "own-a"),
        _ => {}
    }
    if scene == "home-media-own-delete"
        && let Some(d) = app.media_desk.draft.as_mut()
    {
        d.deleting = true;
    }
    if scene == "home-media-pull" {
        app.dialog = Some(crate::app::Dialog::MediaList);
    }
    if scene == "home-media-model" {
        crate::media::edit_model(app, "own-a", "flux-2-pro");
    }
    if scene == "home-media-pick" || scene == "home-media-naming" {
        app.dialog = Some(crate::app::Dialog::MediaModels);
    }
    if scene == "home-api-edit" {
        crate::ui::api::edit(app, "own-a", Some("anthropic/claude-haiku-5.5"));
    }
    if scene == "home-api-pick" {
        let list = ["anthropic/claude-opus-5.5", "anthropic/claude-sonnet-5.5", "anthropic/claude-haiku-5.5", "deepseek/deepseek-v4.1", "google/gemini-3-pro", "openai/gpt-5.4", "qwen/qwen4-35b-a3b", "qwen/qwen3.5-9b"];
        app.api.found.insert("own-a".into(), list.iter().enumerate().map(|(i, id)| Model { id: (*id).into(), context: 128_000 * (1 + i as u64 % 3), vision: i % 2 == 0, ..Model::default() }).collect());
        app.dialog = Some(crate::app::Dialog::ApiModels);
    }
}

/// Models behind APIs: a picture made from words, changed by another model, then set in motion; one whose provider has
/// no key.
fn api_scene(app: &mut App, scene: &str) -> Result<(), String> {
    media_settings(app, "");
    let op = |key: &str| graph::op_of(&format!("api-{key}")).ok_or_else(|| format!("no model {key}"));
    let (make, change, film, say) = (op("gpt-image-2")?, op("flux-2-pro")?, op("kling-3-0")?, op("eleven-v3")?);
    let g = &mut app.graph;
    let a = g.add(make, 40.0, 60.0);
    let b = g.add(change, 420.0, 60.0);
    let c = g.add(film, 800.0, 60.0);
    let d = g.add(say, 1180.0, 60.0);
    g.connect(a, 0, b, 0)?;
    g.connect(b, 0, c, 0)?;
    for (id, key, words) in [(a, "prompt", "一只三花猫坐在旧书堆上，午后的光"), (b, "prompt", "把书换成唱片，别的不动"), (c, "prompt", "猫慢慢转头看镜头"), (d, "text", "喵。")] {
        set(app, id, key, json!(words));
    }
    set(app, a, graph::n_api::KEY, json!("k2"));
    graph::refresh_families(app);
    app.graph.pan = (10.0, 10.0);
    app.graph.zoom = 0.75;
    match scene {
        "graph-api-key" => app.graph.combo = Some(graph::ComboOpen { id: a, key: graph::n_api::KEY, row: None, x: 60.0, y: 160.0 }),
        "graph-api-add" => {
            app.graph.menu = Some(graph::Menu { x: 60.0, y: 60.0, gx: 80.0, gy: 80.0, node: None, cell: None, io: None });
            let cat = graph::library::active().categories.iter().position(|c| *c == "API").unwrap_or(0);
            fluent::el::use_state("korat-tree-path", Vec::<(usize, bool)>::new).set(vec![(0, true), (cat, true), (2, true), (3, true)]);
        }
        _ => graph::enqueue(app, None, None, 1),
    }
    Ok(())
}

/// Requests the user writes: a picture, one changed with a form, a task that is asked after with two results; an empty one.
fn api_custom_scene(app: &mut App, scene: &str) -> Result<(), String> {
    use crate::media::run::custom;
    media_settings(app, scene);
    let g = &mut app.graph;
    let (words, photo) = (g.add(Op::TextBox, 20.0, 60.0), g.add(Op::LoadImage, 20.0, 330.0));
    let (draw, change, film, new) = (g.add(Op::Custom, 400.0, 60.0), g.add(Op::Custom, 780.0, 60.0), g.add(Op::Custom, 1160.0, 60.0), g.add(Op::Custom, 1540.0, 60.0));
    set(app, words, "text", json!("一只三花猫坐在旧书堆上，午后的光"));
    let picture = graph::store_input(&app.inputs_dir(), &synthetic(640, 480, 0.9), "photo.png")?;
    graph::load_image(app, photo, picture, None);
    for (id, key, v) in [
        (draw, custom::PATH, "/images/generations"),
        (draw, custom::BODY, "{\n  \"model\": \"new-image-1\",\n  \"prompt\": \"\",\n  \"image_urls\": [\"\"],\n  \"parameters\": {\n    \"size\": \"1024x1024\",\n    \"steps\": 30,\n    \"guidance\": 4.5,\n    \"seed\": 7,\n    \"watermark\": false\n  }\n}"),
        (change, custom::PATH, "/images/edits"),
        (change, custom::BODY, "model=new-image-1\nprompt=把书换成唱片\nimage[]=\nn=2\nhd=true"),
        (film, custom::PATH, "/videos"),
        (film, custom::HEADERS, "X-Mode: async"),
        (film, custom::BODY, "{\n  \"model\": \"new-video-1\",\n  \"content\": [\n    {\"type\": \"text\", \"text\": \"\"},\n    {\"type\": \"image\", \"first_frame\": \"data:{mime};base64,{base64}\"}\n  ],\n  \"seconds\": 5,\n  \"format\": \"mp4\"\n}"),
        (film, custom::QUERY, "/videos/{id}"),
        (film, custom::OUTPUTS, "视频: data.*.url\nposes: data.0.landmarks"),
    ] {
        graph::n_custom::write(app, id, key, v.into());
    }
    let port = |app: &App, id: u64, name: &str| app.graph.node(id).and_then(|n| graph::def(n.op).inputs.iter().position(|s| s.name == name)).ok_or_else(|| format!("no input {name}"));
    for (from, to, name) in [(words, draw, "prompt"), (photo, draw, "image_urls1"), (draw, change, "image1"), (change, film, "first_frame"), (words, film, "text")] {
        let p = port(app, to, name)?;
        app.graph.connect(from, 0, to, p)?;
    }
    for id in [draw, change, film, new] {
        set(app, id, graph::n_api::KEY, json!("kc"));
    }
    graph::refresh_families(app);
    app.graph.pan = (10.0, 10.0);
    app.graph.zoom = 0.62;
    if scene == "graph-api-custom-key" {
        app.graph.combo = Some(graph::ComboOpen { id: new, key: graph::n_api::KEY, row: None, x: 950.0, y: 130.0 });
    }
    if scene == "graph-api-custom-near" {
        (app.graph.pan, app.graph.zoom) = ((-380.0, 10.0), 1.0);
    }
    if ["graph-api-custom", "graph-api-custom-near"].contains(&scene) {
        graph::enqueue(app, None, None, 1);
    }
    if let Some(what) = scene.strip_prefix("graph-api-custom-request") {
        if what == "-wrong" {
            graph::n_custom::write(app, draw, custom::BODY, "{\n  \"model\": \"new-image-1\"\n  \"prompt\": \"\"\n}".into());
        }
        let id = match what {
            "" => film,
            "-new" => new,
            _ => draw,
        };
        if let Some(n) = app.graph.node_mut(film) {
            n.said = Some(std::sync::Arc::new(json!({"id": "vid-81f3", "status": "succeeded", "data": [{"url": "https://files.example.com/9c/vid-81f3.mp4", "cover": "https://files.example.com/9c/cover.jpg", "duration": 5.04, "landmarks": [[0.41, 0.22], [0.44, 0.31]]}], "audio": {"data": "SUQzBAAAAAAAI1RTU0UAAAAPAAADTGF2ZjU4Ljc2LjEwMAAAAAAAAAAAAAAA…", "format": "mp3"}, "usage": {"credits": 12}})));
        }
        graph::open_editor(app, id, graph::EditorKind::Advanced);
    }
    Ok(())
}

/// API models of what is no picture: 3D, splats, MIDI, drawings, what is read out of sounds and documents.
fn api_files_scene(app: &mut App, scene: &str) -> Result<(), String> {
    media_settings(app, "");
    for (id, has) in [
        ("meshy", "meshy-7-5"),
        ("tripo", "tripo-h3-5"),
        ("tencent", "tripo-h3-5 hy-3d-3-6"),
        ("elevenlabs", "scribe-v3"),
        ("worldlabs", "atlas-splats"),
        ("klangio", "klangio-transcription"),
        ("mistral", "mistral-ocr-4-1"),
        ("quiver", "arrow-2-5"),
    ] {
        let p = crate::media::catalog::provider(id).ok_or_else(|| format!("no provider {id}"))?;
        let own = format!("own-{id}");
        app.saved.media.keys.push(crate::media::Key { id: format!("kf-{id}"), provider: own.clone(), name: "1".into(), has_key: true, ..Default::default() });
        app.saved.media.own.push(crate::media::Own {
            id: own.clone(),
            name: p.name.clone(),
            protocol: id.into(),
            base: p.base.clone(),
            models: has.split(' ').map(|k| crate::media::OwnModel { key: k.into(), ..Default::default() }).collect(),
        });
        app.saved.media.set_both(&own, true);
    }
    let mut at = Vec::new();
    for (k, key) in ["meshy-7-5", "tripo-h3-5", "hy-3d-3-6", "scribe-v3", "atlas-splats", "klangio-transcription", "mistral-ocr-4-1", "arrow-2-5", "timegpt-2-1"].into_iter().enumerate() {
        let op = graph::op_of(&format!("api-{key}")).ok_or_else(|| format!("no model {key}"))?;
        at.push(app.graph.add(op, 20.0 + (k % 5) as f32 * 350.0, 20.0 + (k / 5) as f32 * 620.0));
    }
    let seen = app.graph.add(Op::Preview3d, 1420.0, 960.0);
    for k in 0..4 {
        app.graph.connect(at[2], k, seen, k)?;
    }
    set(app, at[1], "prompt", json!("一只趴着的三花猫，手办质感"));
    graph::refresh_families(app);
    app.graph.pan = (10.0, 10.0);
    app.graph.zoom = 0.62;
    if scene == "graph-api-files-key" {
        app.graph.combo = Some(graph::ComboOpen { id: at[1], key: graph::n_api::KEY, row: None, x: 330.0, y: 200.0 });
    }
    Ok(())
}

/// The home screen's pages: a newer app in the index (as it is downloaded, ready, or failed, in the settings), saved
/// workflows and made pictures (in a data folder of the scene's own), API providers.
fn home_scene(app: &mut App, scene: &str) -> Result<(), String> {
    use crate::app::{AssetsTab, Place, SettingsTab};
    use crate::media::Side;
    use crate::update::{Staged, State};
    app.home = true;
    app.releases = Some(Ok(release_index()));
    app.update.state = match scene {
        "home-downloading" => State::Downloading { version: "9.9.0".into(), got: 13 << 20, total: 30 << 20 },
        "home-ready" => State::Ready { version: "9.9.0".into(), staged: Staged::Installer(Default::default()) },
        "home-failed" => State::Failed("Korat-9.9.0.dmg 和版本列表里的校验和对不上".into()),
        _ => State::Idle,
    };
    app.place = match scene {
        "home-agent" => Place::Agent,
        "home-workflows" | "home-assets" | "home-models" => Place::Assets,
        "home" | "home-row-menu" | "home-instance-menu" => Place::Instances,
        _ => Place::Settings,
    };
    if app.place == Place::Settings {
        app.settings = if matches!(scene, "home-downloading" | "home-ready" | "home-failed" | "home-about") { SettingsTab::About } else { SettingsTab::Look };
    }
    if let Some(i) = app.instance_mut(1) {
        i.conn.args = "--disable-metadata --cache-lru 8".into();
        i.model_dirs = vec!["/home/u/ComfyUI/models".into(), "/data/models".into()];
    }
    if scene == "home-row-menu" {
        fluent::el::use_state("korat-inst-row-menu", || None::<(u64, f32, f32)>).set(Some((1, 120.0, 110.0)));
    }
    if scene == "home-instance-menu" {
        fluent::el::use_state("korat-inst-menu-open", || false).set(true);
    }
    app.assets_tab = match scene {
        "home-workflows" => AssetsTab::Workflows,
        "home-models" => AssetsTab::Models,
        _ => AssetsTab::Media,
    };
    if scene.starts_with("home-api") || scene.starts_with("home-media") {
        app.settings = SettingsTab::Api(if scene.starts_with("home-api") { Side::Llm } else { Side::Media });
        media_settings(app, scene);
    }
    // (the pages the Agent's host draws: it starts for them; home-settings is at Appearance, which it draws)
    #[cfg(feature = "desktop")]
    if scene == "home-settings" || scene.starts_with("home-settings-") {
        use agent_page::page::SettingsView;
        let tab = match scene.trim_start_matches("home-settings").trim_start_matches('-') {
            "" => SettingsTab::Look,
            "api" => SettingsTab::Api(Side::Llm),
            "media" => SettingsTab::Api(Side::Media),
            "about" => SettingsTab::About,
            "local" => SettingsTab::Agent(SettingsView::LocalModel),
            "search" => SettingsTab::Agent(SettingsView::SearchProviders),
            "keys" => SettingsTab::Agent(SettingsView::Shortcuts),
            "usage" => SettingsTab::Agent(SettingsView::Usage),
            "deps" => SettingsTab::Agent(SettingsView::Dependencies),
            _ => SettingsTab::Agent(SettingsView::Permissions),
        };
        crate::ui::settings::open(app, tab);
    }
    // (the other tabs, and the library in a folder of the scene's own: chains of different sizes)
    let chains = |g: &mut Graph, n: usize| {
        for k in 0..n {
            let c = graph::add_chain(g, 360.0 * (k % 2) as f32, 720.0 * k as f32, "moss");
            let out = g.add(Op::Preview, 1500.0 + 360.0 * (k % 2) as f32, 720.0 * k as f32);
            let _ = g.connect(c.dec, 0, out, 0);
        }
    };
    for (tab, n) in [(12, 2), (13, 1)] {
        if let Some(g) = app.parked.get_mut(&tab) {
            chains(g, n);
            g.add(Op::Resize, 1860.0, 260.0);
        }
    }
    if app.data_dir.starts_with(std::env::temp_dir()) {
        let lib = crate::library::dir(&app.data_dir);
        std::fs::create_dir_all(lib.join("人像")).map_err(|e| e.to_string())?;
        for (i, name) in ["海报", "局部重绘", "换背景", "批量放大", "人像/证件照", "人像/半身"].iter().enumerate() {
            let mut g = Graph::new(0, 1);
            chains(&mut g, 1 + i % 3);
            g.add(Op::LoadImage, -360.0, 200.0 * i as f32);
            std::mem::swap(&mut app.graph, &mut g);
            let bytes = graph::workflow_bytes(app).map(|(b, _)| b).unwrap_or_default();
            std::mem::swap(&mut app.graph, &mut g);
            std::fs::write(lib.join(format!("{name}.json")), bytes).map_err(|e| e.to_string())?;
        }
        let (inputs, outputs) = (app.inputs_dir(), app.outputs_dir());
        std::fs::create_dir_all(&inputs).and(std::fs::create_dir_all(&outputs)).map_err(|e| e.to_string())?;
        for k in 0..9 {
            let (w, h) = [(512, 640), (640, 512), (512, 512)][k % 3];
            let _ = std::fs::write(outputs.join(format!("Korat_{:05}_.png", k + 1)), synthetic(w, h, 0.3 + k as f32 * 0.35));
        }
    }
    Ok(())
}

/// An instance with no engine: a workflow of one that has an engine opened in it ("no-engine"; "no-engine-menu": what
/// there is to add), its page ("no-engine-home"), the question about a plugin and its node ("no-engine-plugin", "no-engine-plugin-on"), making one ("no-engine-setup", "no-engine-name").
fn no_engine_scene(app: &mut App, scene: &str) -> Result<(), String> {
    if matches!(scene, "no-engine-setup" | "no-engine-name") {
        app.open = None;
        app.home = true;
        crate::ui::connect::open_new(app);
        app.draft = Some(ConnSettings::no_engine());
        if scene == "no-engine-name" {
            crate::ui::connect::go(app, 2);
        }
        return Ok(());
    }
    // (it writes files: only in a folder of the scene's own)
    if !app.data_dir.starts_with(std::env::temp_dir()) {
        return Err("this scene is for --headless".into());
    }
    // (a picture made by a model behind an API and scaled here, beside a chain of the engine's)
    let mut g = Graph::new(0, 1);
    graph::add_chain(&mut g, 0.0, 700.0, "moss");
    let api = graph::defs().iter().find(|d| d.cat == "API 图像").map(|d| d.op).ok_or("no API node")?;
    let made = g.add(api, 0.0, 0.0);
    let scaled = g.add(Op::Resize, 420.0, 0.0);
    let out = g.add(Op::SaveAny, 780.0, 0.0);
    g.connect(made, 0, scaled, 0)?;
    g.connect(scaled, 0, out, 0)?;
    std::mem::swap(&mut app.graph, &mut g);
    let bytes = graph::workflow_bytes(app).map(|(b, _)| b).ok_or("no workflow")?;
    std::mem::swap(&mut app.graph, &mut g);
    let file = app.data_dir.join("海报.json");
    std::fs::create_dir_all(&app.data_dir).and_then(|()| std::fs::write(&file, bytes)).map_err(|e| e.to_string())?;
    (app.graph, app.conn) = (Graph::default(), Default::default());
    app.parked.clear();
    // (past the ids the scene's instances and tabs have)
    app.saved.next_id = 100;
    let id = crate::instances::add(app, String::new(), ConnSettings::no_engine());
    app.load_instance(id);
    crate::library::import(app, &file);
    match scene {
        "no-engine-home" => app.home = true,
        "no-engine-menu" => {
            app.graph.menu = Some(graph::Menu { x: 520.0, y: 420.0, gx: 400.0, gy: 400.0, node: None, cell: None, io: None });
            fluent::el::use_state("korat-tree-path", Vec::<(usize, bool)>::new).set(vec![(0, true)]);
        }
        "no-engine-nodes" => app.saved.side = "nodes".into(),
        "no-engine-plugin" | "no-engine-plugin-on" => {
            let mut all = library(true);
            all["nodes"].as_array_mut().ok_or("no nodes")?.push(json!({
                "key": "open-pictures.find", "title": "找图片", "category": "图像", "out": [{"key": "image", "name": "图像", "type": "image"}],
                "options": [{"key": "query", "name": "搜索", "kind": "text", "start": "cat", "socket": false}, {"key": "count", "name": "张数", "kind": "int", "min": 1, "max": 20, "start": 4, "socket": false},
                    {"key": "site", "name": "说明", "kind": "button", "opens": "link", "url": "https://example.com/open-pictures/"}],
                "run": {"plugin": "find", "module": "0".repeat(64), "net": ["https://api.example.com/v2/search", "https://pictures.example.com/files/"]},
            }));
            graph::library::activate(graph::library::read(&all)?);
            app.graph.add(Op::named("open-pictures.find"), 0.0, 270.0);
            if scene == "no-engine-plugin-on" {
                crate::plugins::answer(app, true, true);
            }
        }
        _ => {}
    }
    Ok(())
}

/// The manager of an instance's plugins ("plugins"; "plugins-remove": one asked about, one on its way), and what a workflow that was opened has not got
/// ("missing"; "missing-busy": some of it on its way, some there; "missing-queue": the same in the queue's panel; "missing-models": files alone, one that nobody knows).
fn store_scene(app: &mut App, scene: &str) -> Result<(), String> {
    use crate::store;
    let held = json!({"models": {"89f4158d066cc33906a199fca85634f766892dd78f49b6698dabf187ac86c4bc": {"repo": "demo", "file": "qwen_image_2.1_bf16.safetensors.korat", "bytes": 9463136609u64, "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", "licence": "Qwen Research License", "noncommercial": true}, "68bdc82bc1b66851162ae656225e7e2068166b603db19bd5d5a3b90eb12669a9": {"repo": "demo", "file": "qwen3vl_8b_bf16.safetensors.korat", "bytes": 11660332519u64, "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", "licence": "Apache-2.0", "noncommercial": false}, "afc8e28272cd15db3919bacdb6918ce9c1ed22e96cb12c4d5ed0fba823529e38": {"repo": "demo", "file": "ae.safetensors.korat", "bytes": 221300896u64, "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", "licence": "Apache-2.0", "noncommercial": false}}});
    let index = json!({"plugins": [
        {"about": "把文本念出来：九种语言，几十个音色", "home": "https://github.com/korat-org/Korat", "name": "speaks", "title": "语音合成", "words": {"en": {"语音合成": "Speech"}}, "author": "Korat", "licence": "GPL-3.0-or-later", "official": true, "version": "2.1.0", "bytes": 1_840_000, "sites": [], "hashes": ["a", "b"]},
        {"about": "胶片颗粒和胶片色调", "home": "https://github.com/korat-org/Korat", "name": "film-grain", "title": "胶片颗粒", "words": {"en": {"胶片颗粒": "Film Grain"}}, "author": "Korat", "licence": "GPL-3.0-or-later", "official": true, "version": "1.0.0", "bytes": 336_226, "sites": [], "hashes": ["c"]},
        {"about": "大都会艺术博物馆的公版图片", "home": "https://github.com/korat-org/Korat", "name": "open-pictures", "title": "开放图片", "words": {"en": {"开放图片": "Open pictures"}}, "author": "Korat", "licence": "GPL-3.0-or-later", "official": true, "version": "1.0.0", "bytes": 465_679, "sites": [], "hashes": ["d"]},
        {"about": "Search a stock library and put what it finds on the canvas", "home": "https://github.com/somebody/stock-search", "name": "stock-search", "title": "Stock Search", "author": "somebody", "licence": "MIT", "version": "0.3.2", "bytes": 512_000, "sites": ["https://api.example.com/v2/search", "https://pictures.example.com/files/"], "hashes": ["e"]},
        {"name": "later", "title": "Later", "author": "somebody", "licence": "MIT", "needs": 9, "hashes": ["f"]},
    ]});
    let list = json!({"plugins": [
        {"name": "speaks", "file": "speaks.wasm", "version": "2.0.0", "enabled": true, "module": "a", "sites": []},
        {"name": "film-grain", "file": "film_grain.wasm", "version": "1.0.0", "enabled": false, "module": "c", "sites": []},
        {"name": "my-own", "file": "my_own.wasm", "version": "0.1.0", "enabled": true, "module": "x", "sites": []},
    ], "wrong": [{"file": "notes.wasm", "why": "not a WebAssembly module"}]});
    if scene.starts_with("plugins") {
        app.home = true;
        if scene.starts_with("plugins-official") {
            let mut registry: serde_json::Value = if scene == "plugins-official-fixture-detail" {
                let path = std::env::var_os("KORAT_PLUGINS_INDEX").ok_or("missing local KORAT_PLUGINS_INDEX")?;
                let data = std::fs::read(path).map_err(|e| e.to_string())?;
                serde_json::from_slice(&data)
            } else {
                serde_json::from_str(include_str!("../../plugins/catalog.json"))
            }.map_err(|e| e.to_string())?;
            let workflow = matches!(scene, "plugins-official-workflow" | "plugins-official-missing");
            let mut local = Vec::new();
            for plugin in registry["plugins"].as_array_mut().ok_or("invalid plugin catalog")? {
                if scene == "plugins-official-offline-detail" {
                    plugin["preview"] = serde_json::Value::Null;
                    plugin["preview_unavailable"] = true.into();
                }
                let mut v = plugin["versions"][0].clone();
                for key in ["version","bytes","sha256","sites","date","nodes","sources"] { plugin[key] = v[key].clone(); }
                if workflow && plugin["name"] == "kokoro-model-executor" { continue; }
                if workflow && plugin["name"] == "picture-and-video-model-executor" {
                    // The update test needs an installed older version even when only one release exists.
                    #[cfg(test)]
                    if let Some(versions) = plugin["versions"].as_array_mut().filter(|v| v.len() == 1) {
                        let mut older = versions[0].clone();
                        older["version"] = json!("0.9.0");
                        older["sha256"] = json!("a".repeat(64));
                        older["files"][0]["sha256"] = older["sha256"].clone();
                        older["sources"][0]["tag"] = json!("v0.9.0");
                        versions.push(older);
                    }
                    v = plugin["versions"][1].clone();
                }
                let enabled = !workflow || plugin["name"] != "ace-music-model-executor";
                local.push(json!({"name":plugin["name"],"title":plugin["title"],"author":plugin["author"],
                    "file":v["file"],"version":v["version"],"enabled":enabled,"module":v["sha256"],"nodes":v["nodes"]}));
            }
            if scene.ends_with("detail") { local.retain(|row| row["name"] != "picture-and-video-model-executor"); }
            if workflow {
                app.graph = Graph::new(1, 1);
                for key in ["load-model", "ace-music.sing", "kokoro.speak"] {
                    app.graph.add(Op::named(key), 0., 0.);
                }
            }
            store::shelf_with(app, 1, &json!({"plugins":local}), &registry);
            let shelf = app.store.shelf.as_mut().unwrap();
            if scene.ends_with("mine") { shelf.page = store::Page::Mine; }
            if scene.ends_with("detail") || matches!(scene, "plugins-official-workflow" | "plugins-official-current") {
                shelf.select("picture-and-video-model-executor");
            }
            if scene == "plugins-official-missing" {
                shelf.switch_page(store::Page::Missing);
                shelf.select("kokoro-model-executor");
            }
            return Ok(());
        }
        store::shelf_with(app, 1, &list, &index);
        if scene == "plugins-remove"
            && let Some(s) = app.store.shelf.as_mut()
        {
            s.selected = "film-grain".into();
            s.removing = Some(s.selected.clone());
            s.busy.push("speaks".into());
            store::tasks_with(app, &json!([{"id": 1, "what": "update", "name": "speaks", "state": "running", "got": 1_100_000, "bytes": 1_840_000}]));
        }
        return Ok(());
    }
    let busy = matches!(scene, "missing-busy" | "missing-queue");
    // (a workflow from another machine: a plugin's nodes, and models of the catalogue's and of nobody's)
    let kinds = |n: &str| graph::library::missing_op(n, &["text".to_owned()], &["audio".to_owned()]);
    if scene != "missing-models" {
        for (k, op) in ["speaks.say", "film-grain.grain", "stock-search.find", "later.x", "lost.y"].into_iter().enumerate() {
            app.graph.add(kinds(op), 40.0 + 320.0 * (k % 3) as f32, 40.0 + 260.0 * (k / 3) as f32);
        }
    }
    app.conn.models = json!({"diffusion_models": [], "text_encoders": [], "vae": [{"name": "ae.safetensors", "folder": "vae", "bytes": 335_304_388}], "loras": []}).into();
    for (k, (op, key, file)) in [(Op::LoadModel, "dit", "qwen_image_2.1_bf16.safetensors"), (Op::LoadTe, "te", "qwen3vl_8b_bf16.safetensors"), (Op::LoadVae, "vae", "ae.safetensors"), (Op::LoadModel, "dit", "ideogram_4.6_int8_convrot.safetensors"), (Op::LoadModel, "dit", "somebody_s_merge_v3.safetensors")].into_iter().enumerate() {
        if busy || file != "ae.safetensors" {
            let id = app.graph.add(op, 40.0 + 340.0 * (k % 3) as f32, 620.0 + 220.0 * (k / 3) as f32);
            set(app, id, key, json!(file));
        }
    }
    if busy {
        let here = std::mem::replace(&mut app.conn.models, json!({"diffusion_models": []}).into());
        store::show_with(app, &list, &index, &held);
        app.conn.models = here;
        store::tasks_with(app, &json!([
            {"id": 1, "what": "model", "name": "qwen_image_2.1_bf16.safetensors", "state": "running", "got": 4_120_000_000u64, "bytes": 9_463_136_609u64},
            {"id": 2, "what": "model", "name": "qwen3vl_8b_bf16.safetensors", "state": "queued", "got": 0, "bytes": 11_660_332_519u64},
            {"id": 3, "what": "model", "name": "ae.safetensors", "state": "done", "got": 221_300_896, "bytes": 221_300_896},
            {"id": 4, "what": "model", "name": "krea2_turbo_bf16.safetensors", "state": "failed", "got": 0, "bytes": 17_478_416_184u64, "error": "not enough room in /home/u/ComfyUI/models/diffusion_models: 9.1 GB free, 17.5 GB needed"},
        ]));
        app.queue_open = true;
        if scene == "missing-queue" {
            store::close_wanted(app);
        }
        return Ok(());
    }
    store::show_with(app, &list, &index, &held);
    Ok(())
}

/// A machine with no model on it: every loader ("graph-bare-N": the list of the Nth one's first choice open).
fn bare_scene(app: &mut App, scene: &str) -> Result<(), String> {
    app.conn.models = json!({}).into();
    shelf_scene(app, &format!("graph-shelf-{}", graph::library::active().categories.iter().position(|c| *c == "模型").unwrap_or(0)))?;
    if let Some(n) = scene.rsplit('-').next().and_then(|n| n.parse::<usize>().ok()).and_then(|k| app.graph.nodes.get(k)) {
        let key = graph::def(n.op).widgets.first().map(|w| w.key()).ok_or("nothing to choose")?;
        app.graph.combo = Some(graph::ComboOpen { id: n.id, key, row: None, x: n.x + 60.0, y: n.y + 190.0 });
    }
    Ok(())
}

/// "graph-shelf-N": what the add menu's Nth category has, each as it comes from there, in columns at 100 % (`KORAT_SHELF`: how many).
fn shelf_scene(app: &mut App, scene: &str) -> Result<(), String> {
    let nth: usize = scene.rsplit('-').next().and_then(|n| n.parse().ok()).ok_or("which category?")?;
    let cat = *graph::library::active().categories.get(nth).ok_or("no such category")?;
    let columns = std::env::var("KORAT_SHELF").ok().and_then(|n| n.parse().ok()).unwrap_or(4_usize).max(1);
    let ids: Vec<u64> = graph::offered().filter(|d| d.cat == cat).map(|d| d.op).collect::<Vec<_>>().into_iter().map(|op| app.graph.add(op, 0.0, 0.0)).collect();
    graph::refresh_families(app);
    let mut foot = vec![0.0_f32; columns];
    for id in ids {
        let Some(n) = app.graph.node_mut(id) else { continue };
        let k = (0..columns).min_by(|a, b| foot[*a].total_cmp(&foot[*b])).unwrap_or(0);
        (n.x, n.y) = (k as f32 * 370.0, foot[k]);
        foot[k] += graph::need_h(n) + 24.0;
    }
    println!("{cat}: {:.0} high", foot.iter().fold(0.0_f32, |a, b| a.max(*b)));
    app.graph.pan = (16.0, 64.0);
    app.graph.zoom = 1.0;
    Ok(())
}

/// "graph-many": 300 nodes, every kind in turn, in rows, each wired to the ones before it that fit (what a large workflow costs to draw).
fn many_scene(app: &mut App) -> Result<(), String> {
    let kinds: Vec<Op> = graph::offered().filter(|d| !d.cat.is_empty() && !d.cat.starts_with("API") && !graph::service_op(d.op)).map(|d| d.op).collect();
    let mut last: Vec<u64> = Vec::new();
    for k in 0..300_usize {
        let op = kinds[k % kinds.len()];
        let id = app.graph.add(op, (k % 20) as f32 * 380.0, (k / 20) as f32 * 620.0);
        for port in 0..graph::def(op).inputs.len() {
            let ty = graph::def(op).inputs[port];
            let from = last.iter().rev().take(40).find_map(|f| graph::def(app.graph.node(*f)?.op).outputs.iter().position(|o| ty.takes(o.ty) && !ty.socket).map(|o| (*f, o)));
            if let Some((f, o)) = from {
                let _ = app.graph.connect(f, o, id, port);
            }
        }
        last.push(id);
    }
    graph::refresh_families(app);
    app.graph.zoom = std::env::var("KORAT_ZOOM").ok().and_then(|z| z.parse().ok()).unwrap_or(0.18);
    app.graph.pan = (16.0, 16.0);
    Ok(())
}

pub fn load(app: &mut App, scene: &str) -> Result<(), String> {
    app.demo = true;
    #[cfg(not(test))]
    graph::library::activate(graph::library::read(&library(true))?);
    crate::api::keys::keep_in_memory();
    app.conn.link = Link::Online;
    app.conn.info = info();
    app.conn.models = machine_models().into();
    instances(app);
    match scene {
        // the home screen's pages, the first instance open behind them
        s if s.starts_with("home") => home_scene(app, scene)?,
        // (an instance's details, at each of their pages)
        "connect" | "connect-models" | "connect-options" => {
            app.home = true;
            crate::ui::connect::open_details(app, 1);
            app.setup.probe = Some(Ok(machine_probe(true)));
            app.setup.releases = Some(Ok(release_index()));
            app.setup.model_dirs = vec!["/home/u/ComfyUI/models".into(), "/data/models".into()];
            app.setup.page = match scene {
                "connect-models" => 1,
                "connect-options" => 2,
                _ => 0,
            };
            if let Some(d) = app.draft.as_mut().filter(|_| scene == "connect-options") {
                d.args = "--listen --disable-metadata --cache-lru 8 --preview-method none".into();
            }
            return Ok(());
        }
        // no instance at all: the instances' page
        "no-instances" => {
            app.open = None;
            app.home = true;
            app.saved.instances.clear();
            return Ok(());
        }
        s if s.starts_with("no-engine") => return no_engine_scene(app, scene),
        s if s.starts_with("plugins") || s.starts_with("missing") => return store_scene(app, scene),
        // (graph-made-N: the Nth of Korat's own workflows)
        s if s.starts_with("graph-made-") => {
            let all: Vec<String> = crate::library::made_groups().into_iter().flat_map(|g| g.1).map(|w| w.0).collect();
            let name = s.trim_start_matches("graph-made-").parse::<usize>().ok().and_then(|k| all.get(k)).ok_or("no such workflow")?;
            crate::library::open(app, name);
            app.graph.pan = (260.0, 30.0);
            app.graph.zoom = 0.5;
            app.saved.side = "workflows".into();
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
                    app.setup.busy = true;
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
        "graph-qwen-edit" | "graph-zimage" | "graph-h3v" | "graph-ltx" | "graph-h3-ends" | "graph-h3-refs" | "graph-h3-edit" => return family_scene(app, scene),
        "graph-api" | "graph-api-key" | "graph-api-add" => return api_scene(app, scene),
        "graph-api-files" | "graph-api-files-key" => return api_files_scene(app, scene),
        s if s.starts_with("graph-api-custom") => return api_custom_scene(app, scene),
        "graph-numbers" | "graph-numbers-drag" => return numbers_scene(app, scene),
        "graph-comfy" => return comfy_scene(app),
        "graph-files-work" => return file_work_scene(app),
        "graph-panorama" | "graph-panorama-flat" | "graph-panorama-within" => return panorama_scene(app, scene),
        "graph-save" => return save_scene(app),
        "graph-speech" => return speech_scene(app),
        "graph-segment" | "graph-segment-ready" | "graph-segment-marks" | "graph-segment-film" => return segment_scene(app, scene),
        "graph-speech-qwen" => return qwen_speech_scene(app),
        s if s.starts_with("nodes-") => return nodes_scene(app, &s["nodes-".len()..]),
        "graph-voices" | "graph-voices-more" => return voices_scene(app, scene),
        "graph-upscale" => return upscale_scene(app),
        "graph-figure" | "graph-figure-ready" => return figure_scene(app, scene),
        s if s.starts_with("graph-files") || s.starts_with("graph-formats") => return files_scene(app, scene),
        "graph-llm" | "graph-llm-dense" | "graph-llm-plain" | "graph-llm-file" | "graph-llm-said" => return llm_scene(app, scene),
        "graph-llm-sees" => return llm_sees_scene(app),
        "graph-services" => return services_scene(app),
        s if s.starts_with("graph-shelf-") => return shelf_scene(app, s),
        s if s.starts_with("graph-bare") => return bare_scene(app, s),
        "graph-many" => return many_scene(app),
        // (a tool ID MCP cannot take as typed: the one it gets, dim beside it)
        "graph-services-names" => {
            services_scene(app)?;
            let tool = app.graph.nodes.iter().find(|n| n.op == Op::McpTool).map(|n| n.id).ok_or("no tool")?;
            set(app, tool, "name", json!("make_poster"));
            let gw = app.graph.nodes.iter().find(|n| n.op == Op::Gateway).map(|n| n.id).ok_or("no gateway")?;
            set(app, gw, "name", json!("studio"));
            return Ok(());
        }
        s if s.starts_with("graph") => {}
        other => return Err(format!("no demo scene {other}")),
    }
    let g = &mut app.graph;
    // Text → MOSS-Image Encoder's prompt ← Load Model / Load Text Encoder / Load VAE → Sampler (LoRAs, count 2, Empty Latent) → VAE Decode →
    // Preview; Load Image → VAE Encode → Latent Mask (its mask → Adjust Mask) on a second chain on the same loaders (inpainting) → Preview
    let words = g.add(Op::TextBox, 0.0, 0.0);
    let c = graph::add_chain(g, 380.0, 0.0, "moss");
    let empty = c.lat;
    let out = g.add(Op::Preview, 1820.0, 0.0);
    let prompt = graph::port(Op::Encode, "prompt").ok_or("no prompt input")?;
    g.connect(words, 0, c.enc, prompt)?;
    g.connect(c.dec, 0, out, 0)?;
    let load = g.add(Op::LoadImage, 0.0, 640.0);
    let mask = g.add(Op::MaskAdjust, 360.0, 980.0);
    let enc2 = g.add(Op::Encode, 720.0, 640.0);
    let venc = g.add(Op::VaeEncode, 720.0, 1060.0);
    let lm = g.add(Op::LatentMask, 1100.0, 980.0);
    let smp2 = g.add(Op::Sample, 1100.0, 640.0);
    let dec2 = g.add(Op::VaeDecode, 1440.0, 640.0);
    let out2 = g.add(Op::Preview, 1820.0, 640.0);
    wire(g, load, 0, venc, "image")?;
    wire(g, c.vae, 0, venc, "vae")?;
    g.connect(load, 1, mask, 0)?;
    wire(g, venc, 0, lm, "latent")?;
    wire(g, mask, 0, lm, "mask")?;
    g.connect(c.te, 0, enc2, 0)?;
    wire(g, c.model, 0, smp2, "model")?;
    wire(g, enc2, 0, smp2, "positive")?;
    wire(g, enc2, 1, smp2, "negative")?;
    wire(g, lm, 0, smp2, "latent")?;
    wire(g, smp2, 0, dec2, "latent")?;
    wire(g, c.vae, 0, dec2, "vae")?;
    g.connect(dec2, 0, out2, 0)?;
    let (model, enc, smp, lat) = (c.model, c.enc, c.smp, c.lat);
    set(app, words, "text", json!("黄昏的山丘，远处一轮落日\n雪后的松林，清晨薄雾\n海边的灯塔，暴风雨前"));
    set(app, words, "split", json!(true));
    set(app, model, "dit", json!("moss_image_sft_int8_convrot.safetensors"));
    set(app, model, "loras", json!([["moss_image_sft_8step_dmd_lora.safetensors", 1.0], ["moss_ink_wash_style.safetensors", 0.8]]));
    set(app, smp, "cache_blocks", json!("0, 0, 0.12"));
    set(app, smp, "cache_steps", json!("0, 0, 0.12"));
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
        "graph-sigmas" => {
            // (the second sampler with all that is written by hand: its steps and scheduler dimmed; the first's fields show the forms)
            set(app, smp2, "sigmas", json!("0.9, 0.6, 0.3, 0"));
            set(app, smp2, "cfgs", json!("3.5, 3.5, 1"));
            set(app, model, "args", json!("--act-blocks bf16,bf16,int8"));
            set(app, smp2, "cache_blocks", json!("0, 0, 0.12"));
            set(app, smp2, "cache_steps", json!("0, 0.2"));
            app.graph.zoom = 1.0;
            app.graph.pan = (-1000.0, -560.0);
        }
        "graph-menu" => {
            app.graph.menu = Some(graph::Menu { x: 620.0, y: 430.0, gx: 800.0, gy: 600.0, node: None, cell: None, io: None });
            // (Add Node ▸ Encoder open)
            fluent::el::use_state("korat-tree-path", Vec::<(usize, bool)>::new).set(vec![(0, true), (1, true)]);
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
            app.graph.search = Some(graph::Search { x: 560.0, y: 420.0, gx: 560.0, gy: 420.0, from: Some((load, usize::from(std::env::var_os("KORAT_SHELF").is_none()))), to: None });
        }
        "graph-edit" => {
            graph::open_editor(app, load, graph::EditorKind::Mask);
        }
        // (a colour's picker, under the option of a node; above it one whose colour is nothing)
        "graph-colour" => {
            let colour = |empty: bool| graph::defs().iter().find_map(|d| Some((d.op, d.widgets.iter().find(|w| matches!(w, graph::W::Color { .. }) && graph::name_and_rest(w.label()).1.is_some() == empty && d.more(w.key()).is_some_and(|m| m.show.is_none()))?.key())));
            app.graph.zoom = 1.0;
            app.graph.pan = (-1200.0, -1400.0);
            if let Some((op, _)) = colour(true) {
                app.graph.add(op, 1640.0, 1440.0);
            }
            let (op, key) = colour(false).ok_or("no colour")?;
            let id = app.graph.add(op, 1260.0, 1440.0);
            set(app, id, key, json!("#2a9d8f"));
            app.saved.colours = vec!["#e76f51".into(), "#f4a261".into(), "#264653".into()];
            let n = app.graph.node(id).ok_or("no node")?;
            let gm = graph::geom(n);
            let r = gm.widgets.iter().find(|(i, _)| graph::def(op).widgets[*i].key() == key).map(|(_, r)| *r).ok_or("no colour shows")?;
            let pan = app.graph.pan;
            app.graph.combo = Some(graph::ComboOpen { id, key, row: None, x: crate::ui::RAIL_W + pan.0 + r.x, y: crate::ui::BAR_H + pan.1 + r.y + r.h + 2.0 });
        }
        "graph-layout" => {
            let of = |label: &str, caption: &str, text: &str, [x0, y0, x1, y1]: [f32; 4]| crate::form::LayoutBox { label: label.into(), caption: caption.into(), text: text.into(), x0, y0, x1, y1, ..Default::default() };
            if let Some(n) = app.graph.node_mut(enc) {
                n.layout = vec![of("object", "远处的灯塔", "", [0.62, 0.12, 0.92, 0.6]), of("character", "撑伞的女孩", "", [0.12, 0.3, 0.42, 0.95]), of("text", "手写标题", "海边", [0.08, 0.06, 0.5, 0.2])];
            }
            set(app, empty, "width", json!(1344.0));
            set(app, empty, "height", json!(768.0));
            graph::open_editor(app, enc, graph::EditorKind::Layout);
            app.media(crate::form::Page::Layout).selected_box = Some(2);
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
        // several selected, some of them bypassed: the line around them, their bar, the gap they are tidied to
        "graph-sel" | "graph-sel-tidy" => {
            app.graph.sel = vec![lm, venc];
            graph::toggle_bypass_sel(app);
            app.graph.sel = vec![enc2, venc, lm, smp2, dec2, out2];
            if scene == "graph-sel-tidy" {
                graph::tidy(app, 48.0);
                let over = app.graph.sel_rect().ok_or("nothing is selected")?;
                app.graph.tidied = Some(graph::Tidied { sel: app.graph.sel.clone(), gap: 48.0, over });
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
        "graph-compress" => {
            // the side panel with a compressed model and the menu of one that is not, and the queue with models on their way
            use crate::compress::State;
            let mut told: Value = (*app.conn.models).clone();
            let mut names = Vec::new();
            for (list, all) in told.as_object_mut().into_iter().flatten() {
                for (i, m) in all.as_array_mut().into_iter().flatten().enumerate() {
                    m[if i == 0 { "compressed" } else { "compressible" }] = json!(true);
                    names.extend(m["name"].as_str().filter(|_| list == "diffusion_models").map(str::to_owned));
                }
            }
            app.conn.models = told.into();
            app.saved.side = "models".into();
            app.queue_open = true;
            for (i, s) in [State::Runs(std::time::Instant::now(), 0.42), State::Waits, State::Done(66_289_412_440, 43_909_810_800), State::Failed("硬盘空间不够，没有压缩 krea2.safetensors".into())].into_iter().enumerate() {
                crate::compress::put(app, names.get(i).map_or("krea2.safetensors", |n| n), s);
            }
            // (the first one with a loader of its own, beside the panel)
            let load = app.graph.add(Op::LoadModel, 420.0, 420.0);
            set(app, load, "dit", json!(names.first().cloned().unwrap_or_default()));
            crate::ui::side::open_model_menu("diffusion_models", names.get(1).map_or("", |n| n), 150.0, 180.0);
        }
        "graph-overlap" => {
            // nodes over others: over Text's text box and Load Model's widgets, over Load Image's picture
            let a = app.graph.add(Op::AdjustColor, 200.0, 60.0);
            let b = app.graph.add(Op::Resize, 120.0, 760.0);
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
            // a run half way: the pictures made, the second chain's sampler under way (its decoder shows the steps)
            node_results(app, c.dec, &[(1024, 1024, 1.1), (1024, 1024, 2.1), (1024, 1024, 0.4), (1024, 1024, 2.9), (1024, 1024, 1.7), (1024, 1024, 0.9)]);
            let job = app.next_key();
            let (preview_pic, _) = pics::texture(&synthetic(512, 512, 1.1), 512)?;
            app.jobs.insert(job, Job { state: "running".into(), stage: "sampling".into(), step: 5, total: 12, ms: 410.0, preview: Some(preview_pic), ..Job::default() });
            for (id, state) in [(smp2, graph::State::Running), (dec2, graph::State::Waiting)] {
                if let Some(n) = app.graph.node_mut(id) {
                    n.job = Some(job);
                    n.progress = (0, 1);
                    n.state = state;
                }
            }
            if let Some(n) = app.graph.node_mut(dec2) {
                n.pending = vec![job];
            }
            if let Some(n) = app.graph.node_mut(out2) {
                n.state = graph::State::Waiting;
            }
            for (id, ms) in [(enc, 1400), (smp, 8700), (c.dec, 1100), (enc2, 1600)] {
                if let Some(n) = app.graph.node_mut(id) {
                    n.ms = Some(ms);
                }
            }
            for id in [model, c.te, c.vae, enc, empty, smp, enc2, venc, lm] {
                if let Some(n) = app.graph.node_mut(id) {
                    n.state = graph::State::Done;
                }
            }
            app.graph.select(smp);
            app.graph.batch = 2;
            if scene == "graph-far" {
                app.graph.zoom = 0.3;
            }
            if scene == "graph-viewer" {
                // (the viewer over the first result: `KORAT_DEMO_IMAGE`'s picture when there is one)
                let first = app.graph.nodes.iter().find_map(|n| n.shown.first().copied());
                if let Some(j) = first.and_then(|id| app.jobs.get_mut(&id)) {
                    if std::env::var_os("KORAT_DEMO_IMAGE").is_some() {
                        let bytes = sample_bytes(0.0);
                        let (pic, natural) = pics::texture(&bytes, pics::FULL).map_err(|e| e.to_string())?;
                        if let Some(old) = j.image.replace(pic) {
                            old.release();
                        }
                        (j.natural, j.bytes) = (Some(natural), Some(bytes));
                    }
                    app.viewer = first.map(crate::app::ViewTarget::Job);
                }
            }
            if scene == "graph-live" || scene.starts_with("graph-queue") {
                // (the same with the run itself: the bar's status and its spinner)
                let g = &mut app.graph;
                let order = vec![enc2, smp2, dec2, out2];
                g.run = Some(graph::Run {
                    no: 1,
                    label: "文生图".into(),
                    order,
                    snap: Default::default(),
                    force: Default::default(),
                    at: 1,
                    wait: graph::Wait::Work,
                    switches: 0,
                    started: std::time::Instant::now(),
                    tool: None, origin: None,
                    made: 0,
                    deferred: Default::default(),
                });
            }
            if scene.starts_with("graph-queue") {
                let dir = crate::outputs::temp_dir(&app.data_dir);
                std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
                let made = [(640u32, 640u32, 2.1f32), (512, 768, 0.4)].iter().enumerate().map(|(k, &(w, h, seed))| {
                    let f = dir.join(format!("queue-{k}.png"));
                    std::fs::write(&f, synthetic(w, h, seed)).map(|()| f)
                });
                let made: Vec<std::path::PathBuf> = made.collect::<Result<_, _>>().map_err(|e| e.to_string())?;
                let wrong = graph::Wrong { node: smp2, name: "采样器".into(), why: "out of GPU memory allocating 127.1 MiB (free 0.0 MiB)".into() };
                let g = &mut app.graph;
                if let Some(r) = &mut g.run {
                    (r.no, r.label) = (4, "全部".into());
                }
                g.queue = [5, 6].map(|no| graph::Queued { no, label: "全部".into(), order: vec![enc2, smp2, dec2, out2], snap: Default::default(), force: Default::default(), tool: None, origin: None }).into();
                let over = |no: u64, words: &str| graph::Finished { no, label: "全部".into(), words: words.into(), ok: false, stopped: false, made: Vec::new(), wrong: None, ended: no };
                g.done = vec![
                    graph::Finished { wrong: Some(wrong.clone()), ..over(3, "") },
                    graph::Finished { stopped: true, ..over(2, "已中断") },
                    graph::Finished { ok: true, made, ..over(1, "9 个节点，12.4 秒") },
                ];
                app.queue_open = scene != "graph-queue-folded";
                if scene == "graph-queue-file" {
                    // (`KORAT_DEMO_FILE`, as a run's file is opened from the queue)
                    crate::ui::gallery::open_files(app, std::env::var_os("KORAT_DEMO_FILE").into_iter().map(Into::into).collect());
                }
                if scene == "graph-queue-error" {
                    (app.failed, app.dialog) = (Some((app.graph.tab, wrong)), Some(crate::app::Dialog::RunError));
                }
            }
        }
    }
    Ok(())
}

/// A wire into the input of this name.
fn wire(g: &mut Graph, from: u64, out: usize, to: u64, key: &str) -> Result<(), String> {
    let port = g.node(to).and_then(|n| graph::port(n.op, key)).ok_or_else(|| format!("no input {key}"))?;
    g.connect(from, out, to, port)
}
