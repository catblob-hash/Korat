//! Picture models checked against the published files' headers (testdata/published_headers.json, tools/published_headers.py), and what the engine is asked against its source: a stand-in for the
//! engine writes down the commands it gets.

use crate::images;
use crate::models::{self, classify, ModelDirs};
use anyhow::Result;
use image::RgbaImage;
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};
use std::sync::Arc;

fn data(name: &str) -> Value {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("testdata").join(name);
    serde_json::from_slice(&std::fs::read(&p).unwrap()).unwrap()
}

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("korat-image-models-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// The names a pattern stands for: `layers.{0-29}.attention.to_{q,k}`.
fn names(pattern: &str) -> Vec<String> {
    let Some((a, rest)) = pattern.split_once('{') else { return vec![pattern.to_owned()] };
    let (set, b) = rest.split_once('}').unwrap();
    let nums: Vec<String> = match set.split_once('-') {
        Some((x, y)) => (x.parse::<u32>().unwrap()..=y.parse().unwrap()).map(|n| n.to_string()).collect(),
        None => set.split(',').map(str::to_owned).collect(),
    };
    let tails = names(b);
    nums.iter().flat_map(|n| tails.iter().map(move |t| format!("{a}{n}{t}"))).collect()
}

/// A file with a published one's header and none of its data, at `path` (an index: with one shard next to it).
fn put(path: &Path, published: &Value) -> PathBuf {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let tensors: Vec<(String, &Value, &Value)> = published["t"].as_array().unwrap().iter().flat_map(|t| names(t[0].as_str().unwrap()).into_iter().map(|n| (n, &t[1], &t[2])).collect::<Vec<_>>()).collect();
    if let Some(kv) = published.get("kv") {
        // GGUF v3; the data is a hole of the right size
        let text = |b: &mut Vec<u8>, t: &str| {
            b.extend((t.len() as u64).to_le_bytes());
            b.extend(t.as_bytes());
        };
        let kv = kv.as_object().unwrap();
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend((tensors.len() as u64).to_le_bytes());
        b.extend((kv.len() as u64).to_le_bytes());
        for (k, v) in kv {
            text(&mut b, k);
            match v {
                Value::String(s) => {
                    b.extend(8u32.to_le_bytes());
                    text(&mut b, s);
                }
                Value::Array(a) => {
                    b.extend([9u32, 5].map(u32::to_le_bytes).concat());
                    b.extend((a.len() as u64).to_le_bytes());
                    a.iter().for_each(|x| b.extend((x.as_i64().unwrap() as i32).to_le_bytes()));
                }
                v => {
                    b.extend(4u32.to_le_bytes());
                    b.extend((v.as_u64().unwrap() as u32).to_le_bytes());
                }
            }
        }
        for (n, ty, dims) in &tensors {
            text(&mut b, n);
            let dims = dims.as_array().unwrap();
            b.extend((dims.len() as u32).to_le_bytes());
            dims.iter().for_each(|d| b.extend(d.as_u64().unwrap().to_le_bytes()));
            b.extend((ty.as_u64().unwrap() as u32).to_le_bytes());
            b.extend(0u64.to_le_bytes());
        }
        std::fs::write(path, b).unwrap();
        let end = models::read_gguf(path, &[]).unwrap().data_end();
        std::fs::OpenOptions::new().write(true).open(path).unwrap().set_len(end).unwrap();
        return path.to_owned();
    }
    let marker = published["marker"][1].as_str().unwrap_or("");
    let mut h: Map<String, Value> = tensors
        .iter()
        .map(|(n, dt, shape)| (n.clone(), json!({"dtype": dt, "shape": shape, "data_offsets": if n.ends_with("comfy_quant") { [0, marker.len()] } else { [0, 0] }})))
        .collect();
    if let Some(m) = published.get("meta") {
        h.insert("__metadata__".into(), m.clone());
    }
    let write = |p: &Path| {
        let text = Value::Object(h.clone()).to_string();
        std::fs::write(p, [&(text.len() as u64).to_le_bytes()[..], text.as_bytes(), marker.as_bytes()].concat()).unwrap();
    };
    if models::is_index(path) {
        let shard = path.file_name().unwrap().to_str().unwrap().replace(".safetensors.index.json", "-00001-of-00001.safetensors");
        write(&path.with_file_name(&shard));
        let map: Map<String, Value> = tensors.iter().map(|t| (t.0.clone(), json!(shard))).collect();
        std::fs::write(path, json!({"weight_map": map}).to_string()).unwrap();
    } else {
        write(path);
    }
    path.to_owned()
}

/// The published files where people have them: (fixture, folder and name under models/).
const PUBLISHED: &[(&str, &str)] = &[
    ("z-image-turbo", "diffusion_models/Z-Image-Turbo/transformer/diffusion_pytorch_model.safetensors.index.json"),
    ("z-image", "diffusion_models/Z-Image/transformer/diffusion_pytorch_model.safetensors.index.json"),
    ("z-image-turbo comfy", "diffusion_models/z_image_turbo_bf16.safetensors"),
    ("z-image-turbo comfy int8", "diffusion_models/z_image_turbo_int8_convrot.safetensors"),
    ("z-image-turbo comfy nvfp4", "checkpoints/z_image_turbo_nvfp4.safetensors"),
    ("z-image-turbo kijai fp8", "diffusion_models/z-image-turbo_fp8_scaled_e4m3fn_KJ.safetensors"),
    ("z-image-turbo unsloth fp8", "diffusion_models/Z-Image-Turbo-FP8.safetensors"),
    ("z-image-turbo comfy", "diffusion_models/z_image_bf16.safetensors"),
    ("hidream-o1 comfy mxfp8", "checkpoints/hidream_o1_image_mxfp8.safetensors"),
    ("gguf z-image-turbo", "diffusion_models/z-image-turbo-Q4_K_M.gguf"),
    ("te z-image", "text_encoders/Z-Image-Turbo/text_encoder/model.safetensors.index.json"),
    ("te qwen_3_4b fp8", "text_encoders/qwen_3_4b_fp8_mixed.safetensors"),
    ("te qwen3vl 8b fp8", "text_encoders/qwen3vl_8b_fp8_scaled.safetensors"),
    ("vae ae", "vae/ae.safetensors"),
    ("vae flux1 diffusers", "vae/Z-Image-Turbo/vae/diffusion_pytorch_model.safetensors"),
    ("vae wan21 comfy", "vae/wan_2.1_vae.safetensors"),
    ("vae wan21 comfy", "vae/qwen_image_vae.safetensors"),
    ("lora z-image peft", "loras/pixel_art_style_z_image_turbo.safetensors"),
    ("lora z-image kohya", "loras/Z-Image-Fun-Lora-Distill-8-Steps-2603.safetensors"),
    ("lora hidream-o1", "loras/ClearAnime_HiDreamO1_c1-st6000.safetensors"),
    ("qwen-image comfy", "diffusion_models/qwen_image_2512_bf16.safetensors"),
    ("longcat-image comfy", "diffusion_models/longcat_image_edit_turbo_bf16.safetensors"),
    ("vae layered comfy", "vae/qwen_image_layered_vae.safetensors"),
    ("vae flux2", "vae/flux2-vae.safetensors"),
    ("lora qwen-image lightning", "loras/Qwen-Image-Lightning-4steps-V1.0.safetensors"),
    ("lora qwen-image-2.1", "loras/Qwen-Image-2.1-Natural-Exposure-LoRA-4000.safetensors"),
    ("lora step1x", "loras/step1x-edit_change-step00000500.safetensors"),
];

fn published(d: &Path) -> ModelDirs {
    let all = data("published_headers.json");
    for (what, at) in PUBLISHED {
        assert!(all[*what].is_object(), "{what}");
        put(&d.join("models").join(at), &all[*what]);
    }
    ModelDirs { roots: vec![d.join("models")], yaml: vec![] }
}

#[test]
fn published_files() {
    let d = tmp("files");
    let dirs = published(&d);
    let of = |name: &str| {
        let i = classify(&d.join("models").join(name));
        format!("{} {} {} {} {}", i.role, i.family, i.kind, i.blocks, i.format).split_whitespace().collect::<Vec<_>>().join(" ")
    };
    for (name, want) in [
        ("diffusion_models/Z-Image-Turbo/transformer/diffusion_pytorch_model.safetensors.index.json", "dit zimage turbo 30 fp32"),
        ("diffusion_models/Z-Image/transformer/diffusion_pytorch_model.safetensors.index.json", "dit zimage base 30 bf16"),
        ("diffusion_models/z_image_turbo_bf16.safetensors", "dit zimage turbo 30 bf16"),
        ("diffusion_models/z_image_bf16.safetensors", "dit zimage base 30 bf16"),
        ("diffusion_models/z_image_turbo_int8_convrot.safetensors", "dit zimage turbo 30 int8 convrot"),
        ("diffusion_models/z-image-turbo_fp8_scaled_e4m3fn_KJ.safetensors", "dit zimage turbo 30 fp8"),
        ("diffusion_models/Z-Image-Turbo-FP8.safetensors", "dit zimage turbo 30 fp8"),
        ("checkpoints/z_image_turbo_nvfp4.safetensors", "dit zimage turbo 30 nvfp4"),
        ("diffusion_models/z-image-turbo-Q4_K_M.gguf", "dit zimage turbo 30 gguf Q4_K_M mix"),
        ("text_encoders/Z-Image-Turbo/text_encoder/model.safetensors.index.json", "te flux2 0 bf16"),
        ("text_encoders/qwen_3_4b_fp8_mixed.safetensors", "te flux2 0 fp8"),
        ("text_encoders/qwen3vl_8b_fp8_scaled.safetensors", "te qwen 0 fp8"),
        ("vae/ae.safetensors", "vae flux1 0 fp32"),
        ("vae/Z-Image-Turbo/vae/diffusion_pytorch_model.safetensors", "vae flux1 0 bf16"),
        ("vae/wan_2.1_vae.safetensors", "vae krea 0 bf16"),
        ("loras/pixel_art_style_z_image_turbo.safetensors", "lora zimage 0 bf16"),
        ("loras/Z-Image-Fun-Lora-Distill-8-Steps-2603.safetensors", "lora zimage 0 bf16"),
        ("vae/flux2-vae.safetensors", "vae moss 0 fp32"),
        ("loras/Qwen-Image-2.1-Natural-Exposure-LoRA-4000.safetensors", "lora qwen 0 bf16"),
        // (models that are not run, with names some that are have too: not taken for one, their LoRAs offered for none)
        ("diffusion_models/qwen_image_2512_bf16.safetensors", "0 bf16"),
        ("diffusion_models/longcat_image_edit_turbo_bf16.safetensors", "0 bf16"),
        ("checkpoints/hidream_o1_image_mxfp8.safetensors", "0 mxfp8"),
        // (the network of Anima's VAE with transparency too, which decodes Qwen-Image's latents)
        ("vae/qwen_image_layered_vae.safetensors", "vae krea-rgba 0 bf16"),
        ("loras/Qwen-Image-Lightning-4steps-V1.0.safetensors", "lora other 0 fp32"),
        ("loras/ClearAnime_HiDreamO1_c1-st6000.safetensors", "lora other 0 bf16"),
        ("loras/step1x-edit_change-step00000500.safetensors", "lora other 0 bf16"),
    ] {
        assert_eq!(of(name), want, "{name}");
    }
    // as the app is told of them: an encoder by what it is, the FLUX.1 VAE under the name older apps know
    let told = crate::admin::models_json(&dirs, &["text_encoders".into(), "vae".into()], None);
    let entry = |kind: &str, name: &str| told[kind].as_array().unwrap().iter().find(|e| e["name"] == name).map(|e| (e["family"].clone(), e["family_name"].clone())).unwrap();
    assert_eq!(entry("vae", "ae.safetensors"), (json!("ksr"), json!("FLUX.1")));
    assert_eq!(entry("text_encoders", "qwen_3_4b_fp8_mixed.safetensors"), (json!("flux2"), json!("Qwen3-4B")));
    let listed = models::catalog(&dirs);
    assert_eq!(listed.iter().filter(|e| e.info.role == "dit").count(), PUBLISHED.iter().filter(|p| p.0.contains("z-image") && (p.1.starts_with("diffusion") || p.1.starts_with("checkpoints"))).count());
    // a diffusion model kept among the checkpoints is one like the others
    assert_eq!(listed.iter().find(|e| e.name == "z_image_turbo_nvfp4.safetensors").unwrap().folder, "checkpoints");
    assert_eq!(dirs.resolve("diffusion_models", "z_image_turbo_nvfp4.safetensors"), Some(d.join("models/checkpoints/z_image_turbo_nvfp4.safetensors")));
    // HiDream-O1 has a Qwen3-VL's names with an lm_head: neither a text encoder nor a language model
    let caps = models::te_caps(&d.join("models/checkpoints/hidream_o1_image_mxfp8.safetensors"));
    assert!(!caps.qwen3vl && !caps.lm_head);
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn what_goes_with_which() {
    let d = tmp("parts");
    let dirs = published(&d);
    let te = |f: &str| models::te_first(&dirs, f).map(|t| t.0).unwrap_or_default();
    assert_eq!(te("zimage"), "Z-Image-Turbo/text_encoder/model.safetensors.index.json");
    for f in ["qwen", "ideogram"] {
        assert_eq!(te(f), "qwen3vl_8b_fp8_scaled.safetensors", "{f}");
    }
    let vae = |f: &str| models::vae_first(&dirs, f).map(|t| t.0).unwrap_or_default();
    assert_eq!(vae("krea"), "qwen_image_vae.safetensors");
    let flux1 = "Z-Image-Turbo/vae/diffusion_pytorch_model.safetensors";
    assert_eq!((vae("zimage"), vae("ksr"), vae("ideogram")), (flux1.into(), flux1.into(), "flux2-vae.safetensors".into()));
    let _ = std::fs::remove_dir_all(&d);
}

/// A picture to give.
fn picture(w: u32, h: u32) -> RgbaImage {
    RgbaImage::from_fn(w, h, |x, y| image::Rgba([(x * 255 / (w - 1).max(1)) as u8, (y * 255 / (h - 1).max(1)) as u8, (255 - ((x * 7 / 3 + y * 5 / 4) as i32 % 510 - 255).abs()) as u8, 255]))
}

// ------------------------------------------------------------------ the engine's side

/// Every name the engine's source of a family reads from a command's objects: `x.value("n"`, `x.at("n")`, `x.contains("n")`, `x["n"]`. None where
/// this tree has no such source.
fn read_by_engine(family: &str) -> Option<std::collections::HashSet<String>> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../engine/src/pipeline");
    let own = match family {
        "zimage" => "engine_zimage.cpp",
        f => panic!("{f}"),
    };
    if !dir.join(own).is_file() {
        eprintln!("no {own}: the job's fields not compared");
        return None;
    }
    let mut out = std::collections::HashSet::new();
    for f in [own, "engine_image.cpp", "engine_values.cpp", "engine_util.h", "engine.cpp", "../main.cpp"] {
        let text = std::fs::read_to_string(dir.join(f)).unwrap();
        // (what is read, not the comments that describe it)
        for line in text.lines().filter(|l| !l.trim_start().starts_with("//")) {
            for call in [".value(\"", ".at(\"", ".contains(\"", "[\"", "parse_stage(P, \"", "json::object()), \""] {
                for part in line.split(call).skip(1) {
                    out.insert(part.split('"').next().unwrap().to_owned());
                }
            }
        }
    }
    Some(out)
}

/// Every name in a command.
fn names_in(v: &Value, out: &mut std::collections::BTreeSet<String>) {
    match v {
        Value::Object(o) => o.iter().for_each(|(k, v)| {
            out.insert(k.clone());
            names_in(v, out)
        }),
        Value::Array(a) => a.iter().for_each(|v| names_in(v, out)),
        _ => {}
    }
}

/// Stands in for korat-engine: writes each command down and answers that it is done; a picture asked for is as many zero bytes as `size` says, a text one
/// token.
const STAND_IN: &str = r#"#!/bin/sh
cd "$(dirname "$0")" || exit 1
while IFS= read -r line; do
  printf '%s\n' "$line" >> log
  case "$line" in *'"cmd":"quit"'*) exit 0 ;; esac
  out=$(printf '%s' "$line" | sed -n 's/^.*"output":"\([^"]*\)".*$/\1/p')
  [ -n "$out" ] && head -c "$(cat size)" /dev/zero > "$out"
  id=$(printf '%s' "$line" | sed -n 's/^.*"id":"\([^"]*\)".*$/\1/p')
  [ -n "$id" ] && printf '{"id":"%s","event":"done","timings":{}}\n' "$id"
done
"#;

#[cfg(unix)]
struct Rig {
    dir: PathBuf,
    app: Arc<crate::state::App>,
}

#[cfg(unix)]
impl Rig {
    /// The published files in a models folder, the stand-in as the engine.
    fn new(tag: &str) -> Self {
        use std::os::unix::fs::PermissionsExt;
        let dir = tmp(tag);
        let dirs = published(&dir);
        let engine = dir.join("engine.sh");
        std::fs::write(&engine, STAND_IN).unwrap();
        std::fs::set_permissions(&engine, std::fs::Permissions::from_mode(0o755)).unwrap();
        crate::pictures_record::tokenizers(&dir);
        let inst = crate::instance::Instance { name: format!("rig-{tag}-{}", std::process::id()), engine, data_dir: dir.clone(), model_dirs: Some(dirs), ..Default::default() };
        let app = Arc::new(crate::state::App {
            config_path: dir.join("x.toml"),
            engine: crate::engine::Engine::new(crate::engine::EngineSpec { libs: vec![], gpu_module: None, device: -1, configure: json!({}), path: inst.engine.clone() }),
            inst: std::sync::RwLock::new(inst),
            sets: Default::default(),
            queue: Default::default(),
            jobs: Default::default(),
            stats: Default::default(),
            graph: Default::default(),
            serving: None,
            services: Default::default(),
            root_path: String::new(),
        });
        Self { dir, app }
    }

    /// The commands since the last time (but `configure` and `free`). $KORAT_KEEP_COMMANDS: a folder they are kept in too, one file a run
    /// (tools/replay_commands.py gives them to an engine).
    fn log(&self) -> Vec<Value> {
        let text = std::fs::read_to_string(self.dir.join("log")).unwrap_or_default();
        let _ = std::fs::write(self.dir.join("log"), "");
        if let Some(d) = std::env::var_os("KORAT_KEEP_COMMANDS").map(PathBuf::from).filter(|_| !text.is_empty()) {
            std::fs::create_dir_all(&d).unwrap();
            let n = (0..).find(|n| !d.join(format!("{}-{n:03}.jsonl", self.dir.file_name().unwrap().to_string_lossy())).exists()).unwrap();
            std::fs::write(d.join(format!("{}-{n:03}.jsonl", self.dir.file_name().unwrap().to_string_lossy())), &text).unwrap();
        }
        text.lines().map(|l| serde_json::from_str::<Value>(l).unwrap()).filter(|v| !matches!(v["cmd"].as_str(), Some("configure" | "free"))).collect()
    }

    /// A generation, as /v1/generations makes one: the engine's commands, what came of it.
    async fn whole(&self, task: &str, dit: &str, req: Value, size: (u32, u32)) -> Result<(Vec<Value>, crate::jobs::Output)> {
        std::fs::write(self.dir.join("size"), (size.0 * size.1 * 4).to_string()).unwrap();
        let setup = crate::studio::Setup { task: task.into(), models: crate::instance::ModelSet { dit: dit.into(), ..Default::default() }, ..Default::default() };
        let a = crate::studio::active_for(&self.app, &setup).await?;
        let (id, _) = self.app.new_job("gen");
        self.app.graph.clear();
        let out = crate::jobs::generate(&self.app, &a, &id, serde_json::from_value(req).unwrap()).await?;
        Ok((self.log(), out))
    }

    /// A graph, as /studio/prompt runs one: its commands, or why it failed.
    async fn graph(&self, nodes: Value, output: &str, size: (u32, u32)) -> std::result::Result<Vec<Value>, String> {
        std::fs::write(self.dir.join("size"), (size.0 * size.1 * 4).to_string()).unwrap();
        let (id, _) = self.app.new_job("graph");
        let p = serde_json::from_value(json!({"nodes": nodes, "outputs": [[output, 0]], "preview": true})).unwrap();
        crate::graph::run_job(&self.app, &id, p).await;
        let last = self.app.jobs.lock().unwrap()[&id].events.last().cloned().unwrap();
        let log = self.log();
        if last["event"] == "done" { Ok(log) } else { Err(last["message"].as_str().unwrap_or("").to_owned()) }
    }
}

#[cfg(unix)]
impl Drop for Rig {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
        let _ = std::fs::remove_dir_all(self.app.inst().scratch());
    }
}

fn png(w: u32, h: u32) -> String {
    use base64::Engine as _;
    base64::engine::general_purpose::STANDARD.encode(images::encode_png(&picture(w, h), &[]).unwrap())
}

/// (model, its file)
const RUNS: &[(&str, &str)] = &[("zimage", "z_image_turbo_bf16.safetensors"), ("zimage", "z_image_bf16.safetensors"), ("zimage", "z-image-turbo-Q4_K_M.gguf")];

/// The nodes of a chain, as the app sends them; `sampler`: inputs of the sampler on top.
fn chain(family: &str, dit: &str, prompt: &str, latent: Option<Value>, sampler: Value) -> Value {
    let node = match family {
        "zimage" => "encode-zimage",
        f => panic!("{f}"),
    };
    let mut n = json!({
        "m": {"type": "load-model", "inputs": {"dit": dit}},
        "t": {"type": "load-te", "inputs": {}},
        "v": {"type": "load-vae", "inputs": {}},
        "e": {"type": node, "inputs": {"te": ["t", 0], "prompt": prompt, "negative": ""}},
        "s": {"type": "sample", "inputs": {"model": ["m", 0], "positive": ["e", 0], "negative": ["e", 1], "seed": 7}},
        "d": {"type": "vae-decode", "inputs": {"latent": ["s", 0], "vae": ["v", 0]}},
    });
    if let Some(l) = latent {
        n["l"] = l;
        n["s"]["inputs"]["latent"] = json!(["l", 0]);
    }
    n["s"]["inputs"].as_object_mut().unwrap().extend(sampler.as_object().unwrap().clone());
    n
}

/// The first command of a kind.
fn of<'a>(log: &'a [Value], cmd: &str) -> &'a Value {
    log.iter().find(|c| c["cmd"] == cmd).unwrap_or_else(|| panic!("no {cmd}"))
}

#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn requests_and_nodes_say_the_same() {
    let rig = Rig::new("same");
    // (names of values and places of files are a job's own)
    let bare = |mut v: Value| {
        for k in ["id", "output", "output_value", "value", "preview_path", "cond", "uncond", "latent"] {
            v.as_object_mut().unwrap().remove(k);
        }
        v
    };
    for (family, dit) in RUNS {
        let size = (512, 256);
        let what = format!("{family} {dit}");
        let req = json!({"seed": 7, "preview": true, "width": size.0, "height": size.1, "inputs": {"prompt": what}});
        let (asked, out) = rig.whole("text-to-image", dit, req, size).await.unwrap_or_else(|e| panic!("{what}: {e:#}"));
        assert_eq!((out.width, out.height, out.params["prompt"].as_str()), (size.0, size.1, Some(what.as_str())));
        let latent = json!({"type": "empty-latent", "inputs": {"width": size.0, "height": size.1}});
        rig.app.graph.clear();
        let log = rig.graph(chain(family, dit, &what, Some(latent), json!({})), "d", size).await.unwrap_or_else(|e| panic!("{what}: {e}"));
        assert_eq!(asked.into_iter().map(bare).collect::<Vec<_>>(), log.iter().cloned().map(bare).collect::<Vec<_>>(), "{what}");
        let (sample, decode) = (of(&log, "sample"), of(&log, "vae_decode"));
        assert!(decode["format"] == "flux1" && decode["vae"].as_str().unwrap().ends_with("Z-Image-Turbo/vae/diffusion_pytorch_model.safetensors"), "{what}: {decode}");
        // every name is one the engine reads, and it finds what it cannot do without
        if let Some(known) = read_by_engine(family) {
            for c in &log {
                let mut said = std::collections::BTreeSet::new();
                names_in(c, &mut said);
                let lost: Vec<&String> = said.iter().filter(|n| !known.contains(*n) && n.as_str() != "vae").collect();
                assert!(lost.is_empty(), "{what}: nothing reads {lost:?} of {}", c["cmd"]);
            }
        }
        for k in ["model", "models", "cond", "width", "height", "precision", "sampler", "scheduler", "steps", "seed", "cfg"] {
            assert!(!sample[k].is_null(), "{what}: {k}");
        }
        assert_eq!((&sample["model"], &sample["sampler"], &sample["scheduler"]), (&json!(family), &json!("official"), &json!("official")));
    }
}

#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn edits_of_a_picture_itself() {
    let rig = Rig::new("init");
    for (family, dit, size, cell, format) in [("zimage", "z_image_turbo_bf16.safetensors", (624, 464), 16, "flux1")] {
        let mut n = chain(family, dit, "a cat", Some(json!({"type": "latent-mask", "inputs": {"latent": ["i", 0], "mask": ["k", 0]}})), json!({"denoise": 0.5, "steps": 6}));
        n["i"] = json!({"type": "vae-encode", "inputs": {"image": ["p", 0], "vae": ["v", 0]}});
        n["p"] = json!({"type": "image", "inputs": {"data": [png(630, 470)]}});
        n["k"] = json!({"type": "image", "inputs": {"data": [png(630, 470)]}});
        let log = rig.graph(n, "d", size).await.unwrap_or_else(|e| panic!("{family}: {e}"));
        let of = |cmd: &str| log.iter().find(|c| c["cmd"] == cmd).unwrap_or_else(|| panic!("{family}: no {cmd}"));
        let (e, s) = (of("vae_encode"), of("sample"));
        assert_eq!((&e["format"], &e["image"]["w"], &e["image"]["h"]), (&json!(format), &json!(size.0), &json!(size.1)), "{family}");
        assert_eq!((&s["width"], &s["height"], &s["mask"]["w"], &s["mask"]["h"]), (&json!(size.0), &json!(size.1), &json!(size.0 / cell), &json!(size.1 / cell)), "{family}");
        assert_eq!((&s["denoise"], s["init"]["value"].is_string()), (&json!(0.5), true));
        assert_eq!(of("vae_decode")["format"], format);
        // the same as a request, its size asked for
        let req = json!({"seed": 7, "steps": 6, "denoise": 0.5, "width": size.0, "height": size.1, "inputs": {"prompt": "a cat", "init_image": png(630, 470), "mask": png(630, 470)}});
        let (asked, _) = rig.whole("text-to-image", dit, req, size).await.unwrap();
        assert_eq!((&self::of(&asked, "sample")["mask"]["w"], &self::of(&asked, "sample")["mask"]["h"], &self::of(&asked, "vae_encode")["image"]["w"]), (&s["mask"]["w"], &s["mask"]["h"], &json!(size.0)), "{family}");
    }
}

#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn what_cannot_run_says_so() {
    let rig = Rig::new("no");
    let empty = || Some(json!({"type": "empty-latent", "inputs": {"width": 1024, "height": 1024}}));
    let size = (1024, 1024);
    // a VAE is asked for before anything runs, where one is used
    let mut n = chain("zimage", "z_image_bf16.safetensors", "a cat", empty(), json!({}));
    n["d"]["inputs"].as_object_mut().unwrap().remove("vae");
    assert!(rig.graph(n, "d", size).await.unwrap_err().ends_with("\"VAE\" is not connected"));
    assert!(rig.log().is_empty());
    // the encoder of another family, a sampler there is not
    let mut n = chain("zimage", "z_image_bf16.safetensors", "a cat", empty(), json!({}));
    n["e"]["type"] = json!("encode-ideogram");
    let e = rig.graph(n, "d", size).await.unwrap_err();
    assert!(e.contains("the model is Z-Image"), "{e}");
    let e = rig.graph(chain("zimage", "z_image_bf16.safetensors", "a cat", empty(), json!({"sampler": "flash"})), "d", size).await.unwrap_err();
    assert!(e.contains("no sampler flash for Z-Image"), "{e}");
    // reference pictures need a VAE; the steps asked for go as they are
    let mut n = chain("zimage", "z_image_bf16.safetensors", "a cat", empty(), json!({}));
    n["p"] = json!({"type": "image", "inputs": {"data": png(64, 64)}});
    n["e"]["inputs"]["image_1"] = json!(["p", 0]);
    let e = rig.graph(n, "d", size).await.unwrap_err();
    assert!(e.contains("connect \"VAE\""), "{e}");
    let log = rig.graph(chain("zimage", "z_image_turbo_bf16.safetensors", "a cat", empty(), json!({"sigmas": "0.9, 0.4"})), "d", size).await.unwrap();
    assert_eq!(log.iter().find(|c| c["cmd"] == "sample").unwrap()["sigmas"], json!([0.9f32, 0.4f32]));
    // the model's own sampler is there for every family
    let i = |f: &str| korat_pictures::instance::engine_sampler(f, "official").unwrap();
    assert_eq!((i("qwen"), i("anima"), i("zimage")), ("euler".into(), "er_sde".into(), "official".into()));
    assert!(korat_pictures::instance::engine_sampler("qwen", "flash").is_err());
}

/// Pictures, prompts for parts of the picture and LoRAs for a part of the schedule, as the engine reads them (engine_zimage.cpp, regions.h, dit_controls.h).
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn what_a_job_goes_by() {
    let rig = Rig::new("by");
    let size = (512, 256);
    // over the API a picture is brought to the area asked for, in its own shape; over the nodes it is read as it is
    let (log, _) = rig.whole("image-edit", "z_image_bf16.safetensors", json!({"width": 512, "height": 256, "resolution": 512, "inputs": {"prompt": "x", "images": [png(640, 160), png(64, 64)],
        "regions": [{"prompt": "a dog", "box": [0.5, 0, 0.5, 1], "strength": 0.5}]}}), size).await.unwrap();
    let sizes: Vec<_> = log.iter().filter(|c| c["cmd"] == "vae_encode").map(|c| (c["image"]["w"].as_u64().unwrap(), c["image"]["h"].as_u64().unwrap())).collect();
    assert_eq!(sizes, [(1024, 256), (512, 512)]);
    let job = of(&log, "sample");
    assert_eq!((&job["regions"]["list"][0]["box"], &job["regions"]["base"]), (&json!([0.5, 0.0, 0.5, 1.0]), &json!(0.5)));
    assert!(log.iter().any(|c| c["cmd"] == "text" && c["value"] == job["regions"]["list"][0]["cond"]["value"]));
    let mut n = chain("zimage", "z_image_bf16.safetensors", "a cat", Some(json!({"type": "empty-latent", "inputs": {"width": 512, "height": 256}})), json!({}));
    n["p"] = json!({"type": "image", "inputs": {"data": png(80, 48)}});
    for (k, v) in [("image_1", json!(["p", 0])), ("vae", json!(["v", 0])), ("exact", json!(true))] {
        n["e"]["inputs"][k] = v;
    }
    // the same LoRA twice, each time for a part of its own: a strength that changes on the way
    let l = "pixel_art_style_z_image_turbo.safetensors";
    n["a"] = json!({"type": "lora", "inputs": {"model": ["m", 0], "lora": l, "strength": 1.0, "end": 0.4}});
    n["b"] = json!({"type": "lora", "inputs": {"model": ["a", 0], "lora": l, "strength": 0.3, "start": 0.4}});
    n["s"]["inputs"]["model"] = json!(["b", 0]);
    n["r"] = json!({"type": "clip-text", "inputs": {"te": ["t", 0], "prompt": "a dog"}});
    n["q"] = json!({"type": "image", "inputs": {"data": png(512, 256)}});
    n["g"] = json!({"type": "region", "inputs": {"positive": ["e", 0], "region": ["r", 0], "mask": ["q", 0], "exact": true}});
    n["s"]["inputs"]["positive"] = json!(["g", 0]);
    let log = rig.graph(n, "d", size).await.unwrap();
    let enc = log.iter().find(|c| c["cmd"] == "vae_encode").unwrap();
    assert_eq!((&enc["format"], &enc["image"]["w"], &enc["image"]["h"]), (&json!("flux1"), &json!(80), &json!(48)));
    let s = log.iter().find(|c| c["cmd"] == "sample").unwrap();
    assert_eq!(s["refs"], json!([{"value": enc["value"]}]));
    let parts: Vec<_> = s["models"]["loras"].as_array().unwrap().iter().map(|l| (l["strength"].as_f64().unwrap() as f32, l["start"].as_f64().unwrap() as f32, l["end"].as_f64().unwrap() as f32)).collect();
    assert_eq!(parts, [(1.0, 0.0, 0.4), (0.3, 0.4, 1.0)]);
    let m = &s["regions"]["list"][0]["mask"];
    assert_eq!((&m["w"], &m["h"]), (&json!(32), &json!(16)));
}

/// The part of Krea 2's last reference its strength counts for: a mask on the encoder, and one on a node behind it, are the same to the engine.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn a_reference_mask_behind_the_encoder_is_the_encoders() {
    let rig = Rig::new("krea-mask");
    let fake = |at: &str, name: &str, t: Value| super::fixtures::fake(&rig.dir.join("models").join(at), name, &json!({"meta": {}, "tensors": t}));
    fake("diffusion_models", "krea2.safetensors", json!({"txtfusion.projector.weight": ["BF16", [8, 8]], "blocks.0.attn.to_q.weight": ["BF16", [8, 8]]}));
    fake("text_encoders", "krea_qwen3vl_4b.safetensors", json!({"model.language_model.embed_tokens.weight": ["BF16", [151936, 2560]], "model.language_model.layers.0.self_attn.q_proj.weight": ["BF16", [2560, 2560]],
        "model.language_model.layers.0.self_attn.q_norm.weight": ["BF16", [128]], "model.visual.deepstack_merger_list.0.norm.weight": ["BF16", [4096]], "model.visual.blocks.0.attn.qkv.weight": ["BF16", [3072, 1024]]}));
    let mask = {
        use base64::Engine as _;
        let half = RgbaImage::from_fn(256, 256, |x, _| image::Rgba(if x < 128 { [255; 4] } else { [0, 0, 0, 255] }));
        base64::engine::general_purpose::STANDARD.encode(images::encode_png(&half, &[]).unwrap())
    };
    let run = async |on: &str| {
        let mut n = json!({
            "m": {"type": "load-model", "inputs": {"dit": "krea2.safetensors"}}, "t": {"type": "load-te", "inputs": {"te": "krea_qwen3vl_4b.safetensors"}}, "v": {"type": "load-vae", "inputs": {}},
            "p": {"type": "image", "inputs": {"data": png(256, 256)}}, "w": {"type": "image", "inputs": {"data": mask}},
            "l": {"type": "empty-latent", "inputs": {"width": 256, "height": 256}},
            "e": {"type": "encode-krea", "inputs": {"te": ["t", 0], "vae": ["v", 0], "prompt": "a cat", "image_1": ["p", 0], "ref_mode": "identity", "ref_boost": 2.0}},
            "s": {"type": "sample", "inputs": {"model": ["m", 0], "positive": ["e", 0], "latent": ["l", 0], "seed": 7, "cfg": 1.0}},
            "d": {"type": "vae-decode", "inputs": {"latent": ["s", 0], "vae": ["v", 0]}},
        });
        match on {
            "encoder" => n["e"]["inputs"]["ref_mask"] = json!(["w", 0]),
            "node" => {
                n["k"] = json!({"type": "krea-mask", "inputs": {"positive": ["e", 0], "mask": ["w", 0]}});
                n["s"]["inputs"]["positive"] = json!(["k", 0]);
            }
            _ => {}
        }
        let log = rig.graph(n, "d", (256, 256)).await.unwrap_or_else(|e| panic!("{on}: {e}"));
        let job = log.into_iter().rev().find(|j| j["cmd"] == "sample" || j["cmd"] == "generate").unwrap();
        let refs = ["refs", "references", "images"].iter().find_map(|k| job[*k].as_array().filter(|l| !l.is_empty())).unwrap_or_else(|| panic!("{on}: no references in {job}")).clone();
        refs.into_iter().map(|mut r| { let to = r.get("where").map(|w| (w["w"].clone(), w["h"].clone())); r.as_object_mut().unwrap().retain(|k, _| !matches!(k.as_str(), "path" | "where" | "value")); (r, to) }).collect::<Vec<_>>()
    };
    let (none, encoder, node) = (run("").await, run("encoder").await, run("node").await);
    assert!(none[0].1.is_none() && encoder[0].1.is_some(), "{none:?} {encoder:?}");
    assert_eq!(encoder, node);
}
