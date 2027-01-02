//! What a request comes back with where there is no backend to ask (demo scenes, tests): something of each kind that is asked for, from what
//! came in where that makes sense. And the node library such an app has: the one in the repository.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde_json::{Value, json};

use crate::graph::remote::RNode;
use crate::graph::{Data, Def, Px, Ty};
use crate::jobs::{Made, Ran};
use crate::pics;

#[path = "../../node_data.rs"]
mod node_data;
use node_data::read;

/// The repository's `backend/nodes`: beside these sources; a release, which does not say where it was built, looks from the folder it is run
/// in (the repository's or `app/`).
fn source() -> PathBuf {
    #[cfg(debug_assertions)]
    return Path::new(env!("CARGO_MANIFEST_DIR")).join("../backend/nodes");
    #[cfg(not(debug_assertions))]
    ["backend/nodes", "../backend/nodes"].iter().map(PathBuf::from).find(|p| p.is_dir()).unwrap_or_default()
}

/// The library of `backend/nodes`, put together as the backend does it (`backend/src/nodes.rs`); its id is not the one a backend
/// gives it.
pub fn library(engine: bool) -> Value {
    let root = source();
    let mut all = node_data::compose(&root, engine);
    if engine {
        let plugins = root.join("../../plugins/official");
        all["families"] = read(plugins.join("picture-and-video/families.json"));
        for name in ["picture-and-video", "language-models"] {
            official(&mut all, &read(plugins.join(name).join("plugin.json")));
        }
    }
    all["id"] = json!(format!("{:016x}", crate::imgops::fnv64(all.to_string().as_bytes())));
    all
}

/// The official plugins' workflow keys and backend steps (`backend/src/plugins/{steps,pictures}.rs`).
fn official(all: &mut Value, says: &Value) {
    for n in says["nodes"].as_array().into_iter().flatten() {
        let mut n = n.clone();
        if n["run"]["language"].is_string() {
            n["run"] = json!({"backend": n["key"]});
        } else if n["run"]["pictures"].is_string() {
            n["run"] = json!({"backend": n["run"]["pictures"]});
        }
        for o in n["options"].as_array_mut().into_iter().flatten().filter(|o| o["kind"] == "link") {
            (o["kind"], o["opens"]) = (json!("button"), json!("link"));
        }
        all["moved"][n["key"].as_str().unwrap_or("")] = says["name"].clone();
        all["nodes"].as_array_mut().expect("a list").push(n);
    }
    for (k, v) in says["words"]["en"].as_object().into_iter().flatten() {
        all["words"]["en"][k] = v.clone();
    }
}

/// What a request for these outputs (`slots`) of a node makes. A text is told a few characters at a time (`tell`: output, item, part).
#[allow(clippy::too_many_arguments)]
pub fn made(d: &Def, nodes: &BTreeMap<String, Arc<RNode>>, nid: &str, ins: &[Option<Data>], slots: &[usize], key: u64, temp: &Path, tell: &dyn Fn(usize, usize, String)) -> Result<Ran, String> {
    let node = nodes.get(nid).and_then(|n| if let RNode::Node(v) = &**n { Some(v.clone()) } else { None }).unwrap_or_default();
    let of = &node["inputs"];
    let seen = nodes.values().find_map(|n| if let RNode::Pictures(v, false) = &**n { v.first().cloned() } else { None });
    // (as many as the empty latent's batch: a picture that came in is worked on by itself)
    let batch = nodes.values().filter_map(|n| if let RNode::Node(v) = &**n { v["inputs"]["batch_size"].as_f64() } else { None }).fold(1.0, f64::max) as usize;
    let film = ins.iter().flatten().any(|x| x.ty() == Ty::Video);
    let mut r = Ran { ms: 5, ..Ran::default() };
    let mut put = |at: usize, ext: &str, bytes: Vec<u8>| -> Result<(), String> {
        let file = crate::outputs::next_temp(temp, ext);
        std::fs::write(&file, &bytes).map_err(|e| e.to_string())?;
        let shown = if ext == "png" { pics::texture(&bytes, pics::FULL).ok() } else { None };
        r.made.push(Made { at, bytes: Arc::new(bytes), video: ext == "mp4", file, shown, error: None });
        Ok(())
    };
    let mut texts = Vec::new();
    for (at, k) in slots.iter().enumerate() {
        let Some(s) = d.outputs.get(*k) else { continue };
        let ty = if film && !s.follows.is_empty() { Ty::Video } else { s.ty };
        match ty {
            Ty::Image => {
                for i in 0..batch {
                    put(at, "png", picture(d.key == "upscale", seen.as_ref(), key.wrapping_add(i as u64)))?;
                }
            }
            Ty::Mask => {
                let (w, h) = seen.as_ref().map_or((512, 512), |p| (p.w, p.h));
                let inside = |x: u32, y: u32| ((x as f32 / w as f32 - 0.5) / 0.35).hypot((y as f32 / h as f32 - 0.55) / 0.42) < 1.0;
                let px: Vec<u8> = (0..h).flat_map(|y| (0..w).map(move |x| (x, y))).map(|(x, y)| if inside(x, y) { 255 } else { 0 }).collect();
                put(at, "png", crate::imgops::png_gray(w, h, &px))?;
            }
            Ty::Video => put(at, "mp4", Vec::new())?,
            Ty::Audio => put(at, "wav", crate::graph::wav_bytes(&tone(of["seconds"].as_f64().filter(|s| *s > 0.0).unwrap_or(4.0).min(20.0) as f32)))?,
            Ty::Mesh => {
                let file = crate::outputs::next_temp(temp, "glb");
                crate::mesh::save(&crate::mesh::shapes::shape(1, [1.0, 1.0, 1.0], 24), &file)?;
                put(at, "glb", std::fs::read(&file).map_err(|e| e.to_string())?)?;
                let _ = std::fs::remove_file(file);
            }
            Ty::Text | Ty::Number | Ty::Bool => texts.push((*k, words(d, s.key, of))),
            _ if s.key == "out:subtitles" => put(at, "srt", b"1\n00:00:00,000 --> 00:00:04,000\nHello\n".to_vec())?,
            t => put(at, match t { Ty::Splat => "ply", Ty::Motion => "bvh", Ty::Midi => "mid", _ => "json" }, b"{}".to_vec())?,
        }
    }
    for (k, text) in texts {
        for piece in text.chars().collect::<Vec<_>>().chunks(4) {
            std::thread::sleep(std::time::Duration::from_millis(10));
            tell(k, 0, piece.iter().collect());
        }
        r.texts.insert(k, vec![text]);
    }
    Ok(r)
}

fn words(d: &Def, out: &str, of: &Value) -> String {
    let prompt = of["prompt"].as_str().or(of["words"].as_str()).unwrap_or_default();
    match out {
        "out:thinking" => format!("Thinking about \"{prompt}\"."),
        "out:reply" => format!("{} characters.", prompt.chars().count()),
        _ => format!("{}: {prompt}", d.key),
    }
}

/// A soft tone.
fn tone(seconds: f32) -> crate::graph::Pcm {
    let n = (seconds * 24_000.0) as usize;
    crate::graph::Pcm { rate: 24_000, ch: vec![(0..n).map(|i| (i as f32 / 24_000.0 * 220.0 * std::f32::consts::TAU).sin() * 0.1).collect()] }
}

/// A picture: the one that came in, tinted by the request, so another request makes another picture; larger where it was to be.
fn picture(larger: bool, input: Option<&Px>, key: u64) -> Vec<u8> {
    let Some(mut rgba) = input.map(Px::to_rgba) else {
        return super::synthetic(768, 1024, (key % 628) as f32 / 100.0);
    };
    if larger {
        let (w, h) = rgba.dimensions();
        let k = (2048.0 / w.max(h) as f32).min(2.0);
        rgba = image::imageops::resize(&rgba, (w as f32 * k) as u32, (h as f32 * k) as u32, image::imageops::FilterType::Triangle);
    } else {
        let warm = 16 + (key % 24) as u8;
        for p in rgba.pixels_mut() {
            p[0] = p[0].saturating_add(warm);
            p[2] = p[2].saturating_sub(18);
        }
    }
    let (w, h) = rgba.dimensions();
    crate::imgops::png_rgba(w, h, rgba.as_raw())
}

/// A sound's file from its samples.
pub fn sound(rate: u32, x: Vec<f32>) -> Vec<u8> {
    crate::graph::wav_bytes(&crate::graph::Pcm { rate, ch: vec![x] })
}
