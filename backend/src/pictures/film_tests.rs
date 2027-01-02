//! LTX's nodes (and what MiniMax H3's share with them) from a graph to what the engine is told and back, on model folders of headers alone. The engine is a script that writes down its commands with the sizes of
//! the files they name, and makes empty pictures and sounds of the size it is told in `size`. (Skipped where there is no ffmpeg.)

use crate::graph::Prompt;
use crate::state::App;
use base64::Engine as _;
use serde_json::{json, Value};
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::process::Command;
use std::sync::Arc;

struct Rig {
    dir: PathBuf,
    app: Arc<App>,
}

impl Drop for Rig {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn ffmpeg(args: &[&str]) -> bool {
    Command::new("ffmpeg").args(["-v", "error", "-y"]).args(args).status().is_ok_and(|s| s.success())
}

async fn rig(tag: &str) -> Option<Rig> {
    if !Command::new("ffmpeg").arg("-version").output().is_ok_and(|o| o.status.success()) {
        eprintln!("film_tests: skipped (no ffmpeg)");
        return None;
    }
    let dir = std::env::temp_dir().join(format!("korat-ltx-graph-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    super::fixtures::models_folder(&dir, &[
        ("diffusion_models", "ltx-2.5-22b-distilled-transformer-bf16.safetensors"), ("text_encoders", "gemma4-12b-with-proj-ltx-2.5-bf16.safetensors"), ("vae", "ltx-2.5-video-vae-conv-bf16.safetensors"),
        ("vae", "ltx-2.5-audio-vae-bf16.safetensors"), ("latent_upscale_models", "ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"),
    ]);
    let pair = |more: Value| {
        let mut t = json!({"diffusion_model.transformer_blocks.0.attn1.to_q.lora_A.weight": ["BF16", [16, 4096]], "diffusion_model.transformer_blocks.0.attn1.to_q.lora_B.weight": ["BF16", [4096, 16]],
            "diffusion_model.transformer_blocks.0.audio_to_video_attn.to_q.lora_A.weight": ["BF16", [16, 4096]]});
        t.as_object_mut().unwrap().extend(more.as_object().cloned().unwrap_or_default());
        t
    };
    for (n, meta, more) in [
        ("ltx-2.3-22b-ic-lora-union-control-ref0.5.safetensors", json!({"reference_downscale_factor": "2"}), json!({})),
        ("ltx-2.3-22b-ic-lora-in-outpainting-0.9.safetensors", json!({}), json!({})),
        ("ltx-2.5-22b-ic-lora-sdr-to-hdr-1.0.safetensors", json!({}), json!({})),
        ("msr-v2.safetensors", json!({"reference_downscale_factor": "1"}), json!({"diffusion_model.reference_slot_embedding.frequencies": ["F32", [8]], "diffusion_model.reference_audio_slot_embedding.frequencies": ["F32", [8]]})),
    ] {
        super::fixtures::fake(&dir.join("loras"), n, &json!({"meta": meta, "tensors": pair(more)}));
    }
    super::fixtures::fake(&dir.join("loras"), "ltx-2.5-22b-ic-lora-sdr-to-hdr-1.0-scene-emb.safetensors", &json!({"meta": {}, "tensors": {"video_context": ["F32", [1, 2, 4096]]}}));
    // ---- the engine
    let script = format!(
        r#"#!/bin/sh
cd '{}' || exit 1
while IFS= read -r l; do
  i=$(printf '%s' "$l" | sed -n 's/^.*"id":"\([^"]*\)".*$/\1/p')
  case "$l" in *'"cmd":"quit"'*) exit 0 ;; *'"cmd":"configure"'*) printf '{{"id":"%s","event":"done"}}\n' "$i"; continue ;; esac
  printf '%s\n' "$l" >> log
  for f in $(printf '%s' "$l" | grep -o '"path":"[^"]*"' | cut -d'"' -f4); do printf '%s %s\n' "$f" "$(wc -c < "$f" 2>/dev/null | tr -d ' ')" >> files; done
  more=
  case "$l" in *'"cmd":"vae_decode"'*)
    read -r w h n s < size
    for k in output output_deep output_audio; do
      f=$(printf '%s' "$l" | sed -n "s/^.*\"$k\":\"\([^\"]*\)\".*\$/\1/p")
      [ -z "$f" ] && continue
      case $k in output) b=$((w * h * n * 3)) ;; output_deep) b=$((w * h * n * 6)) ;; output_audio) b=$((s * 8)); more=",\"audio_samples\":$s,\"sample_rate\":48000" ;; esac
      head -c $b /dev/zero > "$f"
    done
    more="$more,\"width\":$w,\"height\":$h,\"frames\":$n,\"fps\":24" ;;
  *'"model":"scail"'*)
    read -r w h n s < size
    rm -rf kept; mkdir kept
    for f in $(printf '%s' "$l" | grep -o '"path":"[^"]*"' | cut -d'"' -f4); do case $f in *driving*|*picture*|*reference*) cp "$f" kept/ ;; esac; done
    head -c $((w * h * n * 3)) /dev/zero > "$(printf '%s' "$l" | sed -n 's/^.*"output_video":"\([^"]*\)".*$/\1/p')"
    more=",\"width\":$w,\"height\":$h,\"frames\":$n,\"fps\":30" ;;
  *'"duration_head"'*) more=',"seconds":3.2' ;; esac
  printf '{{"id":"%s","event":"done"%s}}\n' "$i" "$more"
done
"#,
        dir.display()
    );
    let path = dir.join("korat-engine");
    std::fs::write(&path, script).unwrap();
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
    // ---- what is given: 3 s of video with sound at 30 frames a second, a sound of 2 s
    let at = |n: &str| dir.join(n).to_string_lossy().into_owned();
    assert!(ffmpeg(&["-f", "lavfi", "-i", "testsrc=size=320x192:rate=30:duration=3", "-f", "lavfi", "-i", "sine=frequency=440:duration=3", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", &at("v.mp4")]));
    assert!(ffmpeg(&["-f", "lavfi", "-i", "sine=frequency=330:duration=2:sample_rate=44100", &at("s.wav")]));
    let app = crate::queue::tests::app();
    {
        let mut i = app.inst.write().unwrap();
        i.engine = path;
        i.model_dirs = Some(crate::models::ModelDirs { roots: vec![dir.clone()], yaml: vec![] });
    }
    let spec = app.inst().engine_spec();
    app.engine.set_spec(spec).await.unwrap();
    Some(Rig { dir, app })
}

impl Rig {
    fn url(&self, name: &str, mime: &str) -> Value {
        json!({"type": "media", "inputs": {"data": format!("data:{mime};base64,{}", base64::engine::general_purpose::STANDARD.encode(std::fs::read(self.dir.join(name)).unwrap()))}})
    }

    fn picture(&self, w: u32, h: u32) -> Value {
        let mut b = Vec::new();
        image::RgbaImage::from_pixel(w, h, image::Rgba([255, 255, 255, 255])).write_to(&mut std::io::Cursor::new(&mut b), image::ImageFormat::Png).unwrap();
        json!({"type": "image", "inputs": {"data": format!("data:image/png;base64,{}", base64::engine::general_purpose::STANDARD.encode(b))}})
    }

    /// Runs a graph of the usual loaders and `more`; `size`: what the engine decodes (w h frames samples). -> its output, the job, the sizes of its files.
    async fn run(&self, size: &str, loras: &[&str], more: Value, out: Value) -> Result<(Arc<crate::jobs::Output>, Value, Vec<(String, u64)>), String> {
        std::fs::write(self.dir.join("size"), size).unwrap();
        for f in ["log", "files"] {
            let _ = std::fs::remove_file(self.dir.join(f));
        }
        let mut nodes = json!({
            "m": {"type": "load-model", "inputs": {"dit": "ltx-2.5-22b-distilled-transformer-bf16.safetensors", "loras": loras.iter().map(|l| json!({"file": l, "strength": 1.0})).collect::<Vec<_>>()}},
            "t": {"type": "load-te", "inputs": {"te": "gemma4-12b-with-proj-ltx-2.5-bf16.safetensors"}},
            "v": {"type": "load-vae", "inputs": {"vae": "ltx-2.5-video-vae-conv-bf16.safetensors"}},
            "l": {"type": "empty-latent", "inputs": {"width": 256, "height": 192, "seconds": 2.0}},
            "d": {"type": "vae-decode", "inputs": {"latent": ["s", 0], "vae": ["v", 0]}},
        });
        nodes.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        let p: Prompt = serde_json::from_value(json!({"nodes": nodes, "outputs": [out]})).unwrap();
        let (id, _seen) = self.app.new_job("prompt");
        let made = crate::graph::run_for(&self.app, &id, p, true).await.map_err(|e| format!("{e:#}"))?;
        let o = match made.item {
            crate::graph::Item::Video(o) | crate::graph::Item::File(o) => o,
            crate::graph::Item::Image(im) => Arc::new(crate::jobs::Output { bytes: crate::images::encode_png(&im, &[]).unwrap(), mime: "image/png", width: im.width(), height: im.height(), seed: 0, params: json!({}), timings: json!({}) }),
            o => return Err(format!("the job made {}", o.kind())),
        };
        let log = std::fs::read_to_string(self.dir.join("log")).unwrap_or_default();  // (none: nothing was asked of the engine)
        let job = log.lines().map(|l| serde_json::from_str::<Value>(l).unwrap()).find(|j| matches!(j["cmd"].as_str(), Some("sample" | "generate"))).unwrap_or(Value::Null); // (a latent of before is not made again)
        let files = std::fs::read_to_string(self.dir.join("files")).unwrap_or_default();
        Ok((o, job, files.lines().filter_map(|l| l.rsplit_once(' ')).map(|(p, n)| (p.rsplit('/').next().unwrap().to_owned(), n.parse().unwrap_or(0))).collect()))
    }
}

const FRAME: u64 = 256 * 192 * 3;

fn size_of(files: &[(String, u64)], name: &str) -> u64 {
    files.iter().find(|f| f.0 == name).map_or_else(|| panic!("no {name} among {files:?}"), |f| f.1)
}

#[tokio::test(flavor = "multi_thread")]
async fn ltx_key_frames_and_sounds() {
    let Some(r) = rig("keys").await else { return };
    let (o, j, files) = r
        .run("256 192 49 96000", &[], json!({
            "a": r.picture(400, 300), "b": r.picture(256, 192), "clip": r.url("v.mp4", "video/mp4"), "snd": r.url("s.wav", "audio/wav"),
            "e": {"type": "encode-ltx", "inputs": {"te": ["t", 0], "vae": ["v", 0], "prompt": "a b", "image_1": ["a", 0], "last_image": ["b", 0], "audio": ["snd", 0]}},
            "k": {"type": "ltx-key", "inputs": {"conditioning": ["e", 0], "image": ["b", 0], "start": 1.0, "strength": 0.8}},
            "k2": {"type": "ltx-key", "inputs": {"conditioning": ["k", 0], "image": ["clip", 0], "start": 1.3}},
            "s": {"type": "sample", "inputs": {"model": ["m", 0], "positive": ["k2", 0], "latent": ["l", 0], "seed": 4}},
        }), json!(["d", 1]))
        .await
        .unwrap();
    assert_eq!((&j["frames"], &j["fps"], &j["image"]["w"], &j["sigmas"].as_array().map(Vec::len)), (&json!(49), &json!(24), &json!(256), &Some(9)));
    let k = j["keys"].as_array().unwrap();
    // the picture at a second as a guide, the clip in the video's own place on the grid (17 frames are left behind frame 33: 16), the last frame
    assert_eq!(k.iter().map(|k| (k["at"].as_i64().unwrap(), k["guide"] == true, k["frames"].as_u64())).collect::<Vec<_>>(), [(24, true, None), (33, false, Some(16)), (48, true, None)]);
    assert!((k[0]["strength"].as_f64().unwrap() - 0.8).abs() < 1e-6 && k[1].get("strength").is_none());
    assert_eq!((size_of(&files, "key1.rgb"), size_of(&files, "key0.rgba"), size_of(&files, "sound.f32")), (16 * FRAME, 256 * 192 * 4, 32000 * 8));
    assert_eq!((&j["sound"]["samples"], j["models"]["audio_vae"].is_string(), j["models"]["vae"].is_string()), (&json!(32000), true, true));
    assert_eq!((o.mime, o.width, &o.params["frames"]), ("video/mp4", 256, &json!(49)));
    // the rate the model is told: as many frames of an empty latent, laid out in time as that rate has them; of a length in seconds, as many as it has at that rate
    for (l, fps, frames) in [(json!({"width": 256, "height": 192, "length": 49}), 30, 49), (json!({"width": 256, "height": 192, "seconds": 2.0}), 50, 97)] {
        let (_, j, _) = r.run("256 192 49 0", &[], json!({"b": r.picture(256, 192), "l": {"type": "empty-latent", "inputs": l}, "e": {"type": "encode-ltx", "inputs": {"te": ["t", 0], "vae": ["v", 0], "prompt": "a"}},
            "f": {"type": "ltx-rate", "inputs": {"conditioning": ["e", 0], "fps": fps}}, "k": {"type": "ltx-key", "inputs": {"conditioning": ["f", 0], "image": ["b", 0], "start": 1.0}},
            "s": {"type": "sample", "inputs": {"model": ["m", 0], "positive": ["k", 0], "latent": ["l", 0]}}}), json!(["d", 1])).await.unwrap();
        assert_eq!((&j["fps"], &j["frames"], &j["keys"][0]["at"]), (&json!(fps), &json!(frames), &json!(fps)));
    }
    let e = r.run("256 192 49 0", &[], json!({"e": {"type": "encode-ltx", "inputs": {"te": ["t", 0], "prompt": "a"}}, "f": {"type": "ltx-rate", "inputs": {"conditioning": ["e", 0], "fps": 23.976}},
        "s": {"type": "sample", "inputs": {"model": ["m", 0], "positive": ["f", 0], "latent": ["l", 0]}}}), json!(["d", 1])).await;
    assert!(e.err().unwrap().contains("whole number from 8 to 60"));
    // a video begins with a picture or goes on from a video
    let e = r.run("256 192 49 0", &[], json!({"a": r.picture(8, 8), "clip": r.url("v.mp4", "video/mp4"), "e": {"type": "encode-ltx", "inputs": {"te": ["t", 0], "prompt": "a", "image_1": ["a", 0], "video": ["clip", 0]}},
        "s": {"type": "sample", "inputs": {"model": ["m", 0], "positive": ["e", 0], "latent": ["l", 0]}}}), json!(["d", 1])).await;
    assert!(e.err().unwrap().contains("not both"));
}

#[tokio::test(flavor = "multi_thread")]
async fn ltx_goes_on_and_works_from_references() {
    let Some(r) = rig("refs").await else { return };
    // goes on from the last 25 of the 72 frames at 24 a second: what comes out are the new ones
    let (o, j, files) = r
        .run("256 192 49 96000", &[], json!({"clip": r.url("v.mp4", "video/mp4"), "e": {"type": "encode-ltx", "inputs": {"te": ["t", 0], "vae": ["v", 0], "prompt": "a", "video": ["clip", 0]}},
            "s": {"type": "sample", "inputs": {"model": ["m", 0], "positive": ["e", 0], "latent": ["l", 0]}}}), json!(["d", 1]))
        .await
        .unwrap();
    let k = &j["keys"][0];
    assert_eq!((&k["at"], &k["frames"], size_of(&files, "before.rgb"), &k["sound"]["samples"]), (&json!(0), &json!(25), 25 * FRAME, &json!(16667)));
    assert_eq!(o.params["frames"], json!(24));
    // a guiding video at half the size, as its LoRA says; a picture beside it stands before the video; a voice
    let more = |scale: u32| json!({"clip": r.url("v.mp4", "video/mp4"), "pic": r.picture(64, 64), "voice": r.url("s.wav", "audio/wav"),
        "l": {"type": "empty-latent", "inputs": {"width": 256 * scale / 2, "height": 192, "seconds": 2.0}},
        "e": {"type": "encode-ltx", "inputs": {"te": ["t", 0], "vae": ["v", 0], "prompt": "a"}},
        "x": {"type": "ltx-reference", "inputs": {"conditioning": ["e", 0], "reference": ["clip", 0], "attention": 0.5}},
        "y": {"type": "ltx-reference", "inputs": {"conditioning": ["x", 0], "reference": ["pic", 0]}},
        "z": {"type": "ltx-reference", "inputs": {"conditioning": ["y", 0], "reference": ["voice", 0], "strength": 0.9}},
        "s": {"type": "sample", "inputs": {"model": ["m", 0], "positive": ["z", 0], "latent": ["l", 0], "slots": 2, "streams": "both"}}});
    let (_, j, files) = r.run("256 192 49 96000", &["ltx-2.3-22b-ic-lora-union-control-ref0.5.safetensors"], more(2), json!(["d", 1])).await.unwrap();
    let g = j["guides"].as_array().unwrap();
    assert_eq!((g.len(), &g[0]["w"], &g[0]["space"], &g[0]["frames"], &g[0]["attention"], &g[1]["at"], &j["slots"]), (2, &json!(128), &json!(2), &json!(49), &json!(0.5), &json!(-1), &json!(2)));
    assert_eq!((size_of(&files, "guide0.rgb"), &j["voices"][0]["samples"], j["models"]["loras"].as_array().map(Vec::len)), (49 * FRAME / 4, &json!(32000), Some(1)));
    let e = r.run("256 192 49 0", &["ltx-2.3-22b-ic-lora-union-control-ref0.5.safetensors"], { let mut m = more(2); m["l"]["inputs"]["width"] = json!(288); m }, json!(["d", 1])).await;
    assert!(e.err().unwrap().contains("multiples of 64"));
    // (a size of its own is one such a reference fits)
    let mut m = more(2);
    m["s"]["inputs"].as_object_mut().unwrap().remove("latent");
    m["s"]["inputs"]["latent_upscaler"] = json!("ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors");
    let (_, j, _) = r.run("256 192 49 0", &["ltx-2.3-22b-ic-lora-union-control-ref0.5.safetensors"], m, json!(["d", 1])).await.unwrap();
    assert_eq!((j["width"].as_u64().unwrap() % 128, j["height"].as_u64().unwrap() % 128, j["guides"][0]["w"].as_u64().unwrap() * 2 == j["width"].as_u64().unwrap()), (0, 0, true), "{} x {}", j["width"], j["height"]);
    // subjects by number for the LoRA that has learnt numbers
    let (_, j, _) = r.run("256 192 49 96000", &["msr-v2.safetensors"], more(2), json!(["d", 1])).await.unwrap();
    let g = &j["guides"];
    assert_eq!((&g[1]["slot"], &g[1]["hold"], &g[1]["at"], &j["voices"][0]["slot"]), (&json!(2), &json!(33), &json!(-1), &json!(1)));
}

/// What the nodes hand on (`exact`, asis.rs): nothing is scaled. A picture of reference has a size of its own; what lies on the video has the video's or is refused with it in the words.
#[tokio::test(flavor = "multi_thread")]
async fn ltx_reads_what_it_is_given_as_it_is() {
    let Some(r) = rig("asis").await else { return };
    let odd = r.dir.join("odd.mp4").to_string_lossy().into_owned();
    assert!(ffmpeg(&["-f", "lavfi", "-i", "testsrc=size=330x200:rate=24:duration=3", "-c:v", "libx264", "-pix_fmt", "yuv420p", &odd]));
    let up = "ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors";
    let base = |more: Value, sample: Value| {
        let mut m = json!({"clip": r.url("v.mp4", "video/mp4"), "odd": r.url("odd.mp4", "video/mp4"), "pic": r.picture(350, 200), "fits": r.picture(256, 192), "large": r.picture(384, 288),
            "e": {"type": "encode-ltx", "inputs": {"te": ["t", 0], "vae": ["v", 0], "prompt": "a", "exact": true}},
            "x": {"type": "ltx-reference", "inputs": {"conditioning": ["e", 0], "reference": ["pic", 0], "exact": true}},
            "s": {"type": "sample", "inputs": {"model": ["m", 0], "positive": ["x", 0], "latent": ["l", 0]}}});
        for (k, v) in more.as_object().unwrap() {
            m[k]["inputs"].as_object_mut().unwrap().extend(v.as_object().unwrap().clone());
        }
        m["s"]["inputs"].as_object_mut().unwrap().extend(sample.as_object().unwrap().clone());
        m
    };
    let run = async |loras: &[&str], m: Value| r.run("256 192 49 0", loras, m, json!(["d", 1])).await;
    // a picture of reference: its own whole cells, 32 pixels each, 64 where a first stage halves it; for a LoRA of smaller references and one of numbered ones as well
    let (_, j, files) = run(&[], base(json!({}), json!({}))).await.unwrap();
    let g = &j["guides"][0];
    assert_eq!((&g["w"], &g["h"], &g["own"], &g["at"], size_of(&files, "guide0.rgba")), (&json!(320), &json!(192), &json!(true), &json!(-1), 320 * 192 * 4));
    let (_, j, _) = run(&[], base(json!({}), json!({"latent_upscaler": up}))).await.unwrap();
    assert_eq!((&j["guides"][0]["w"], &j["guides"][0]["h"]), (&json!(320), &json!(192)));
    let (_, j, _) = run(&["ltx-2.3-22b-ic-lora-union-control-ref0.5.safetensors"], base(json!({}), json!({}))).await.unwrap();
    assert_eq!((&j["guides"][0]["w"], &j["guides"][0]["space"], &j["guides"][0]["own"]), (&json!(320), &json!(2), &json!(true)));
    let (_, j, _) = run(&["msr-v2.safetensors"], base(json!({}), json!({}))).await.unwrap();
    assert_eq!((&j["guides"][0]["slot"], &j["guides"][0]["hold"], &j["guides"][0]["w"]), (&json!(1), &json!(33), &json!(320)));
    // a video of reference lies on the one that is made
    let e = run(&[], base(json!({"x": {"reference": ["clip", 0]}}), json!({}))).await.err().unwrap();
    assert!(e.contains("320 x 192 and has to be 256 x 192"), "{e}");
    let (_, j, _) = run(&[], base(json!({"x": {"reference": ["clip", 0]}}), json!({"latent": null}))).await.map_err(|e| format!("no latent: {e}")).unwrap();
    assert_eq!((&j["width"], &j["height"], &j["guides"][0]["w"], j["guides"][0].get("own")), (&json!(320), &json!(192), &json!(320), None), "it says the size of the video");
    // the ends of the video, and a key frame
    for (at, what) in [(json!({"e": {"image_1": ["large", 0]}}), "the first frame"), (json!({"e": {"last_image": ["large", 0]}}), "the last frame")] {
        let e = run(&[], base(at, json!({}))).await.err().unwrap();
        assert!(e.contains(what) && e.contains("384 x 288 and has to be 256 x 192"), "{e}");
    }
    let (_, j, files) = run(&[], base(json!({"e": {"image_1": ["fits", 0], "last_image": ["fits", 0]}}), json!({}))).await.unwrap();
    assert_eq!((&j["image"]["w"], size_of(&files, "key0.rgba")), (&json!(256), 256 * 192 * 4));
    let mut m = base(json!({}), json!({"positive": ["k", 0]}));
    m["k"] = json!({"type": "ltx-key", "inputs": {"conditioning": ["e", 0], "image": ["large", 0], "start": 1.0, "exact": true}});
    assert!(run(&[], m).await.err().unwrap().contains("the key frame"));
    // a video that is made anew: whole cells of its own pixels, and a mask as large as it
    let mut m = base(json!({}), json!({"positive": ["w", 0], "latent": null}));
    m["w"] = json!({"type": "ltx-edit", "inputs": {"conditioning": ["e", 0], "video": ["odd", 0], "exact": true}});
    let (_, j, files) = run(&[], m.clone()).await.unwrap();
    assert_eq!((&j["width"], &j["height"], size_of(&files, "source.rgb")), (&json!(320), &json!(192), j["source"]["frames"].as_u64().unwrap() * 320 * 192 * 3));
    m["w"]["inputs"]["mask"] = json!(["fits", 0]);
    assert!(run(&[], m.clone()).await.err().unwrap().contains("the mask is 256 x 192"));
    (m["white"], m["w"]["inputs"]["mask"]) = (r.picture(330, 200), json!(["white", 0]));
    let (_, _, files) = run(&[], m).await.unwrap();
    assert_eq!(size_of(&files, "mask.u8"), 10 * 6);
    // one frame of H.264, as large as it was
    let mut m = base(json!({}), json!({}));
    (m["p"], m["c"]) = (r.picture(33, 21), json!({"type": "compress-image", "inputs": {"image": ["p", 0], "crf": 40}}));
    let (o, ..) = r.run("256 192 49 0", &[], m, json!(["c", 0])).await.unwrap();
    assert_eq!((o.width, o.height), (33, 21));
}

#[tokio::test(flavor = "multi_thread")]
async fn ltx_edits_a_video() {
    let Some(r) = rig("edit").await else { return };
    let more = |edit: Value, sample: Value| {
        let mut m = json!({"clip": r.url("v.mp4", "video/mp4"), "white": r.picture(256, 192), "e": {"type": "encode-ltx", "inputs": {"te": ["t", 0], "vae": ["v", 0], "prompt": "a"}},
            "x": {"type": "ltx-edit", "inputs": {"conditioning": ["e", 0], "video": ["clip", 0]}}, "s": {"type": "sample", "inputs": {"model": ["m", 0], "positive": ["x", 0], "latent": ["l", 0]}}});
        m["x"]["inputs"].as_object_mut().unwrap().extend(edit.as_object().unwrap().clone());
        m["s"]["inputs"].as_object_mut().unwrap().extend(sample.as_object().unwrap().clone());
        m
    };
    // a second of the picture anew: the sound it had stays
    let (_, j, files) = r.run("256 192 49 96000", &[], more(json!({"start": 0.5, "seconds": 1.0, "part": "video"}), json!({})), json!(["d", 1])).await.unwrap();
    assert_eq!(j["again"], json!({"from": 0.5, "to": 1.5, "video": true, "sound": false}));
    assert_eq!((&j["source"]["frames"], size_of(&files, "source.rgb"), &j["source"]["sound"]["samples"]), (&json!(49), 49 * FRAME, &json!(32667)));
    // a sound for it; a region; video to video
    let (_, j, _) = r.run("256 192 49 96000", &[], more(json!({"part": "audio"}), json!({})), json!(["d", 1])).await.unwrap();
    assert_eq!((&j["again"]["video"], &j["again"]["sound"]), (&json!(false), &json!(true)));
    let (_, j, files) = r.run("256 192 49 96000", &[], more(json!({"mask": ["white", 0]}), json!({})), json!(["d", 1])).await.unwrap();
    assert_eq!((j.get("again"), &j["mask"]["frames"], size_of(&files, "mask.u8")), (None, &json!(1), 48));
    let (_, j, _) = r.run("256 192 49 96000", &[], more(json!({}), json!({"denoise": 0.4})), json!(["d", 1])).await.unwrap();
    assert!((j["denoise"].as_f64().unwrap() - 0.4).abs() < 1e-6 && j["source"]["frames"] == 49);
    // painted by the makers' LoRA: a reference with the part in one colour, in two stages as well; without it there is nothing around a video
    let up = json!({"latent_upscaler": "ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"});
    let (o, j, files) = r.run("256 192 49 96000", &["ltx-2.3-22b-ic-lora-in-outpainting-0.9.safetensors"], more(json!({"wider": true}), up.clone()), json!(["d", 1])).await.unwrap();
    assert_eq!((j.get("source"), &j["guides"][0]["frames"], size_of(&files, "painted.rgb"), &j["sound"]["samples"], o.mime), (None, &json!(49), 49 * FRAME, &json!(32667), "video/mp4"));
    assert!(r.run("256 192 49 0", &[], more(json!({"wider": true}), json!({})), json!(["d", 1])).await.err().unwrap().contains("outpainting"));
    assert!(r.run("256 192 49 0", &[], more(json!({}), up), json!(["d", 1])).await.err().unwrap().contains("one stage"));
}

#[tokio::test(flavor = "multi_thread")]
async fn ltx_makes_hdr_and_sound_alone() {
    let Some(r) = rig("hdr").await else { return };
    let more = json!({"clip": r.url("v.mp4", "video/mp4"), "e": {"type": "encode-ltx", "inputs": {"te": ["t", 0], "vae": ["v", 0], "prompt": "a"}},
        "x": {"type": "ltx-reference", "inputs": {"conditioning": ["e", 0], "reference": ["clip", 0]}}, "s": {"type": "sample", "inputs": {"model": ["m", 0], "positive": ["x", 0], "latent": ["l", 0]}}});
    let hdr = ["ltx-2.5-22b-ic-lora-sdr-to-hdr-1.0.safetensors"];
    let (o, j, files) = r.run("256 192 49 0", &hdr, more.clone(), json!(["d", 1])).await.unwrap();
    assert!(j["cond"]["embeddings"].as_str().unwrap().ends_with("scene-emb.safetensors") && j["streams"] == "video" && j["guides"][0]["bits"] == 16);
    assert_eq!(size_of(&files, "guide0.deep"), 49 * FRAME * 2);
    std::fs::write(r.dir.join("hdr.mp4"), &o.bytes).unwrap();
    let probe = Command::new("ffprobe").args(["-v", "error", "-show_entries", "stream=codec_name,pix_fmt,color_transfer,color_primaries,nb_frames", "-of", "csv=p=0"]).arg(r.dir.join("hdr.mp4")).output().unwrap();
    let said = String::from_utf8_lossy(&probe.stdout).into_owned();
    assert!(said.contains("hevc,yuv420p10le,arib-std-b67,bt2020,49") || said.contains("hevc") && said.contains("yuv420p10le") && said.contains("arib-std-b67") && said.contains("bt2020"), "{said}");
    assert!(said.contains("aac"), "the video's own sound: {said}");
    let (light, _, _) = r.run("256 192 49 0", &hdr, more.clone(), json!(["d", 2])).await.unwrap();
    assert_eq!((light.mime, &light.bytes[..4]), ("application/zip", &b"PK\x03\x04"[..]));
    // of every frame twice every other one is kept
    let mut twice = more.clone();
    twice["s"]["inputs"]["fine_detail"] = json!(true);
    let (o, j, files) = r.run("256 192 97 0", &hdr, twice, json!(["d", 1])).await.unwrap();
    assert_eq!((&j["frames"], size_of(&files, "guide0.deep"), &o.params["frames"]), (&json!(97), 97 * FRAME * 2, &json!(49)));
    // the seams of its segments held: a frame of the reference and a keyframe at each, which the decoder goes by
    let mut seams = more.clone();
    seams["s"]["inputs"]["hold_seams"] = json!(true);
    let (_, j, _) = r.run("256 192 49 0", &hdr, seams, json!(["d", 1])).await.unwrap();
    assert_eq!((&j["slots"], &j["decode_slots"], j["keys"].as_array().unwrap().len()), (&json!([24, 48]), &json!(true), 2));
    let k = &j["keys"][1];
    assert_eq!((&k["at"], &k["from"], &k["guide"], &k["bits"], &k["path"]), (&json!(48), &json!(48), &json!(true), &json!(16), &j["guides"][0]["path"]));
    // EXR frames in place of the video: as they are, one for one, no sound
    let exr = json!({"type": "media", "inputs": {"data": format!("data:application/zip;base64,{}", base64::engine::general_purpose::STANDARD.encode(&light.bytes))}});
    let mut light = more.clone();
    light["clip"] = exr.clone();
    let (_, j, files) = r.run("256 192 49 0", &hdr, light, json!(["d", 1])).await.unwrap();
    assert_eq!((&j["guides"][0]["bits"], size_of(&files, "guide0.deep")), (&json!(16), 49 * FRAME * 2));
    // ... as what an ordinary job goes on from: it is one in HDR then, with its own words and sound
    let on = json!({"clip": exr, "e": {"type": "encode-ltx", "inputs": {"te": ["t", 0], "vae": ["v", 0], "prompt": "a"}}, "x": {"type": "ltx-key", "inputs": {"conditioning": ["e", 0], "image": ["clip", 0]}},
        "y": {"type": "ltx-key", "inputs": {"conditioning": ["x", 0], "image": ["p", 0], "start": 1.0}}, "p": r.picture(64, 48), "s": {"type": "sample", "inputs": {"model": ["m", 0], "positive": ["y", 0], "latent": ["l", 0]}}});
    let (o, j, files) = r.run("256 192 49 96000", &[], on, json!(["d", 1])).await.unwrap();
    assert!(j["cond"].get("embeddings").is_none() && j["keys"][0]["bits"] == 16 && j["keys"][1]["bits"] == 16 && j["keys"][1]["frames"] == 1, "{}", j["keys"]);
    assert_eq!((size_of(&files, "key0.deep"), size_of(&files, "key1.deep"), o.mime), (49 * FRAME * 2, FRAME * 2, "video/mp4"));
    // a sound alone, as long as what the words say is
    super::fixtures::fake(&r.dir.join("text_encoders"), "ltx-2.5-duration-head.safetensors", &json!({"meta": {}, "tensors": {"duration_head.video_input_proj.weight": ["F32", [256, 4096]]}}));
    let (o, j, _) = r
        .run("0 0 0 153600", &[], json!({"l": {"type": "empty-latent", "inputs": {"width": 256, "height": 192, "seconds": 0}}, "e": {"type": "encode-ltx", "inputs": {"te": ["t", 0], "prompt": "a"}},
            "s": {"type": "sample", "inputs": {"model": ["m", 0], "positive": ["e", 0], "latent": ["l", 0], "streams": "sound"}}}), json!(["d", 1]))
        .await
        .unwrap();
    assert_eq!((&j["streams"], &j["frames"], o.mime, &o.params["seconds"]), (&json!("sound"), &json!(73), "audio/wav", &json!(3.2)));
}

/// The makers' path of the most detail up to 4K, a guidance against the voices, and a whole folder of diffusers' in place of the single files.
#[tokio::test(flavor = "multi_thread")]
async fn ltx_in_two_steps_and_from_a_folder() {
    let Some(r) = rig("steps").await else { return };
    super::fixtures::fake(&r.dir.join("loras"), "ltx-2.5-22b-ic-lora-pixel-spatial-upscaler-x2-1.0.safetensors", &json!({"meta": {"reference_downscale_factor": "2"}, "tensors": {"diffusion_model.transformer_blocks.0.audio_to_video_attn.to_q.lora_A.weight": ["BF16", [16, 4096]], "diffusion_model.transformer_blocks.0.attn1.to_q.lora_A.weight": ["BF16", [16, 4096]], "diffusion_model.transformer_blocks.0.attn1.to_q.lora_B.weight": ["BF16", [4096, 16]]}}));
    let more = |sample: Value, encode: Value| {
        let mut j = json!({"e": {"type": "encode-ltx", "inputs": {"te": ["t", 0], "vae": ["v", 0], "prompt": "a"}}, "l": {"type": "empty-latent", "inputs": {"width": 3840, "height": 2176, "seconds": 2.0}},
            "s": {"type": "sample", "inputs": {"model": ["m", 0], "positive": ["e", 0], "latent": ["l", 0]}}});
        j["s"]["inputs"].as_object_mut().unwrap().extend(sample.as_object().unwrap().clone());
        j.as_object_mut().unwrap().extend(encode.as_object().unwrap().clone());
        j
    };
    let up = json!({"latent_upscaler": "ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors", "size_doublings": 2});
    let (_, j, _) = r.run("256 192 49 0", &[], more(up.clone(), json!({})), json!(["d", 1])).await.unwrap();
    assert_eq!((&j["render"], &j["width"], j.get("tile")), (&json!({"rounds": 0, "spatial": 2}), &json!(3840), None));
    assert!(j["models"]["detailing_lora"]["path"].as_str().unwrap().contains("pixel-spatial-upscaler"));
    let e = r.run("256 192 49 0", &[], more(up, json!({"l": {"type": "empty-latent", "inputs": {"width": 1984, "height": 1088, "seconds": 2.0}}})), json!(["d", 1])).await.err().unwrap();
    assert!(e.contains("multiples of 128"), "{e}");
    // keyframes the model makes, for the decoder too; guidance against the voices
    let small = json!({"l": {"type": "empty-latent", "inputs": {"width": 256, "height": 192, "seconds": 2.0}}, "voice": r.url("s.wav", "audio/wav"), "x": {"type": "ltx-reference", "inputs": {"conditioning": ["e", 0], "reference": ["voice", 0]}},
        "s": {"type": "sample", "inputs": {"model": ["m", 0], "positive": ["x", 0], "latent": ["l", 0], "slots": 3, "decode_slots": true, "guidance": {"identity": 3.0, "identity_end": 0.9}}}});
    let (_, j, _) = r.run("256 192 49 96000", &[], more(json!({}), small), json!(["d", 1])).await.unwrap();
    assert_eq!((&j["slots"], &j["decode_slots"], &j["guidance"], j["voices"].as_array().unwrap().len()), (&json!(3), &json!(true), &json!({"identity": 3.0, "identity_end": 0.9}), 1));
    // the whole folder: every part of it from it
    let x = super::fixtures::published_folder(&r.dir.join("diffusion_models/LTX-2.5-Diffusers"));
    std::fs::create_dir_all(x.join("tokenizer")).unwrap();
    std::fs::copy(r.dir.join("text_encoders/tokenizer.json"), x.join("tokenizer/tokenizer.json")).unwrap();
    let name = |p: &str| format!("LTX-2.5-Diffusers/{p}/{}.safetensors{}", if p == "text_encoder" { "model" } else { "diffusion_pytorch_model" }, if ["transformer", "text_encoder"].contains(&p) { ".index.json" } else { "" });
    let folder = json!({"m": {"type": "load-model", "inputs": {"dit": name("transformer")}}, "t": {"type": "load-te", "inputs": {"te": name("text_encoder")}}, "v": {"type": "load-vae", "inputs": {"vae": name("diffusion_decoder")}},
        "l": {"type": "empty-latent", "inputs": {"width": 256, "height": 256, "seconds": 2.0}}, "e": {"type": "encode-ltx", "inputs": {"te": ["t", 0], "vae": ["v", 0], "prompt": "a", "image_1": ["p", 0]}}, "p": r.picture(64, 48)});
    let (_, j, _) = r.run("256 256 49 96000", &[], more(json!({}), folder), json!(["d", 1])).await.unwrap();
    let at = |p: &str| json!(x.join(p));
    assert_eq!((&j["models"]["dit"], &j["models"]["vae"]), (&at("transformer/diffusion_pytorch_model.safetensors.index.json"), &at("vae/diffusion_pytorch_model.safetensors")));
    let log = std::fs::read_to_string(r.dir.join("log")).unwrap();
    let of = |cmd: &str| log.lines().map(|l| serde_json::from_str::<Value>(l).unwrap()).find(|j| j["cmd"] == cmd).unwrap_or(Value::Null);
    assert_eq!(of("text")["te_proj"], at("connectors/diffusion_pytorch_model.safetensors.index.json"), "{}", of("text"));
    let d = of("vae_decode");
    assert_eq!((&d["decoder"], &d["audio_vae"], &d["vocoder"]), (&at("diffusion_decoder/diffusion_pytorch_model.safetensors"), &at("audio_vae/diffusion_pytorch_model.safetensors"), &at("vocoder/diffusion_pytorch_model.safetensors")));
}

/// The VAE a sound goes through is the one wired beside the video's, not the first in the folders; without a sound the engine is told of none; and a latent's sound
/// is had without its pictures. For LTX, then for MiniMax H3 (a video that is only made larger, which needs no text encoder).
#[tokio::test(flavor = "multi_thread")]
async fn a_sound_goes_through_the_vae_that_is_wired() {
    let Some(r) = rig("audio-vae").await else { return };
    // (all there before the folders are read for the first time: what is in them is kept for a while)
    let fake = |dir: &str, name: &str, meta: Value, tensors: Value| super::fixtures::fake(&r.dir.join(dir), name, &json!({"meta": meta, "tensors": tensors}));
    fake("vae", "h3_video.safetensors", json!({}), json!({"latents_mean": ["F32", [24]], "decoder.x_embedder.weight": ["BF16", [2048, 24]], "encoder.x.weight": ["BF16", [8, 8]]}));
    for n in ["h3_audio_a.safetensors", "h3_audio_b.safetensors"] {
        fake("vae", n, json!({}), json!({"dec_in_proj.weight": ["F32", [8, 8]], "encoder.x.weight": ["F32", [8, 8]]}));
    }
    fake("latent_upscale_models", "steppe_h3_video.safetensors", json!({"steppe.format": "1", "steppe.latent_space": "h3_video"}), json!({"x.weight": ["BF16", [8, 8]]}));
    let last = |cmd: &str| {
        let log = std::fs::read_to_string(r.dir.join("log")).unwrap();
        log.lines().map(|l| serde_json::from_str::<Value>(l).unwrap()).filter(|j| j["cmd"] == cmd).last().unwrap_or(Value::Null)
    };
    let at = |n: &str| json!(r.dir.join("vae").join(n));
    let (first, mine) = ("ltx-2.5-audio-vae-bf16.safetensors", "ltx-2.5-audio-vae-mine.safetensors");
    std::fs::copy(r.dir.join("vae").join(first), r.dir.join("vae").join(mine)).unwrap();
    let ltx = |decode: Value, encode: Value| {
        let mut j = json!({"w": {"type": "load-vae", "inputs": {"vae": mine}}, "snd": r.url("s.wav", "audio/wav"), "e": {"type": "encode-ltx", "inputs": {"te": ["t", 0], "vae": ["v", 0], "prompt": "a"}},
            "s": {"type": "sample", "inputs": {"model": ["m", 0], "positive": ["e", 0], "latent": ["l", 0], "seed": 1}}, "d": {"type": "vae-decode", "inputs": {"latent": ["s", 0], "vae": ["v", 0]}}});
        j["d"]["inputs"].as_object_mut().unwrap().extend(decode.as_object().unwrap().clone());
        j["e"]["inputs"].as_object_mut().unwrap().extend(encode.as_object().unwrap().clone());
        j
    };
    for (given, vae) in [(json!({}), at(first)), (json!({"audio_vae": ["w", 0]}), at(mine)), (json!({"silent": true}), Value::Null)] {
        let (o, _, _) = r.run("256 192 49 96000", &[], ltx(given, json!({})), json!(["d", 1])).await.unwrap();
        let d = last("vae_decode");
        assert_eq!((&d["audio_vae"], d.get("output_audio").is_some(), o.mime), (&vae, !vae.is_null(), "video/mp4"));
    }
    // what is heard goes through it, too
    let (_, j, _) = r.run("256 192 49 96000", &[], ltx(json!({}), json!({"audio": ["snd", 0], "audio_vae": ["w", 0]})), json!(["d", 1])).await.unwrap();
    assert_eq!(j["models"]["audio_vae"], at(mine));
    // the sound alone: no pictures asked for, nor their VAE
    let mut alone = ltx(json!({}), json!({}));
    alone["h"] = json!({"type": "vae-decode-audio", "inputs": {"latent": ["s", 0], "audio_vae": ["w", 0]}});
    let (o, _, _) = r.run("0 0 0 96000", &[], alone.clone(), json!(["h", 0])).await.unwrap();
    let d = last("vae_decode");
    assert_eq!((d.get("output"), d.get("vae"), &d["audio_vae"], o.mime, &o.params["seconds"]), (None, None, &at(mine), "audio/wav", &json!(2.0)));
    // a video that follows a sound is as long as it, and that sound is what is heard of it
    alone.as_object_mut().unwrap().extend(json!({"x": {"type": "ltx-sound", "inputs": {"conditioning": ["e", 0], "audio": ["snd", 0], "audio_vae": ["w", 0]}},
        "s": {"type": "sample", "inputs": {"model": ["m", 0], "positive": ["x", 0]}}}).as_object().unwrap().clone());
    let (o, j, _) = r.run("0 0 0 0", &[], alone, json!(["h", 0])).await.unwrap();
    assert_eq!((&j["frames"], &j["sound"]["samples"], &j["models"]["audio_vae"], o.mime), (&json!(49), &json!(32000), &at(mine), "audio/wav"));
    assert!((o.params["seconds"].as_f64().unwrap() - 2.0).abs() < 0.05, "{}", o.params);

    // ---- MiniMax H3
    let h3 = |encode: Value, ty: &str, decode: Value| {
        let mut j = json!({"clip": r.url("v.mp4", "video/mp4"), "auto": {"type": "load-vae", "inputs": {}}, "b": {"type": "load-vae", "inputs": {"vae": "h3_audio_b.safetensors"}},
            "e": {"type": "vae-encode", "inputs": {"image": ["clip", 0], "vae": ["auto", 0]}}, "s": {"type": "start-h3", "inputs": {"latent": ["e", 0], "upscaler": "steppe_h3_video.safetensors", "scale": 2.0}},
            "d": {"type": ty, "inputs": {"latent": ["s", 0]}}});
        j["d"]["inputs"].as_object_mut().unwrap().extend(decode.as_object().unwrap().clone());
        j["e"]["inputs"].as_object_mut().unwrap().extend(encode.as_object().unwrap().clone());
        j
    };
    let wired = json!({"audio_vae": ["b", 0]});
    let (o, _, _) = r.run("640 384 56 64000", &[], h3(wired.clone(), "vae-decode", json!({"vae": ["auto", 0], "audio_vae": ["b", 0]})), json!(["d", 1])).await.unwrap();
    let (up, d) = (last("latent_upscale"), last("vae_decode"));
    assert_eq!((&up["vae"], &up["audio_vae"], &d["vae"], &d["audio_vae"], o.mime), (&at("h3_video.safetensors"), &at("h3_audio_b.safetensors"), &at("h3_video.safetensors"), &at("h3_audio_b.safetensors"), "video/mp4"));
    r.run("640 384 56 64000", &[], h3(json!({}), "vae-decode", json!({"vae": ["auto", 0]})), json!(["d", 1])).await.unwrap();
    assert_eq!((&last("latent_upscale")["audio_vae"], &last("vae_decode")["audio_vae"]), (&at("h3_audio_a.safetensors"), &at("h3_audio_a.safetensors")));
    r.run("640 384 56 0", &[], h3(json!({}), "vae-decode", json!({"vae": ["auto", 0], "silent": true})), json!(["d", 1])).await.unwrap();
    assert!(last("vae_decode").get("audio_vae").is_none());
    let (o, _, _) = r.run("0 0 0 64000", &[], h3(json!({}), "vae-decode-audio", wired), json!(["d", 0])).await.unwrap();
    let d = last("vae_decode");
    assert_eq!((d.get("output"), d.get("vae"), &d["audio_vae"], o.mime), (None, None, &at("h3_audio_b.safetensors"), "audio/wav"));
    let e = r.run("0 0 0 0", &[], h3(json!({}), "vae-decode-audio", json!({"audio_vae": ["v", 0]})), json!(["d", 0])).await.err().unwrap();
    assert!(e.contains("is not MiniMax H3's audio VAE"), "{e}");
}

/// SCAIL-2 through its node: what `generate.py` takes and nothing else. The picture, the driving video's every frame, a mask for each, and further pictures that each go to the model by themselves
/// (`--additional_ref_image`, `--additional_ref_mask_image`): no pixel is painted over, nobody is looked for or cut out.
#[tokio::test(flavor = "multi_thread")]
async fn a_figure_moves_by_the_makers_inputs() {
    /// The colours of the model's masks (plugins/official/picture-and-video scail.rs): one a figure, the ground, what is seen.
    const COLOURS: [[u8; 3]; 2] = [[0, 0, 255], [255, 0, 0]];
    const BLACK: [u8; 3] = [0, 0, 0];
    const WHITE: [u8; 3] = [255, 255, 255];
    use image::{Rgba, RgbaImage};
    let Some(r) = rig("figure").await else { return };
    let fake = |folder: &str, name: &str, tensors: Value| super::fixtures::fake(&r.dir.join(folder), name, &json!({"meta": {}, "tensors": tensors}));
    fake("diffusion_models", "scail2.safetensors", json!({"patch_embedding.weight": ["F16", [5120, 20, 1, 2, 2]], "patch_embedding_mask.weight": ["F16", [5120, 28, 1, 2, 2]], "blocks.0.self_attn.norm_q.weight": ["F16", [128]]}));
    fake("text_encoders", "umt5.safetensors", json!({"shared.weight": ["F16", [256384, 4096]], "encoder.block.0.layer.1.DenseReluDense.wi_0.weight": ["F16", [10240, 4096]],
        "encoder.block.1.layer.0.SelfAttention.relative_attention_bias.weight": ["F16", [32, 64]]}));
    fake("clip_vision", "clip_vision_h.safetensors", json!({"vision_model.embeddings.class_embedding": ["F16", [1280]], "vision_model.encoder.layers.31.self_attn.q_proj.weight": ["F16", [1280, 1280]]}));
    fake("vae", "wan_2.1_vae.safetensors", json!({"decoder.upsamples.0.residual.0.gamma": ["F32", [384, 1, 1, 1]], "encoder.conv1.weight": ["F32", [96, 3, 3, 3, 3]], "conv2.weight": ["F32", [16, 16, 1, 1, 1]]}));
    // ---- two people, each a white box: in the driving video (v.mp4: 3 s of 30 frames), in the picture, and one of them once more in a picture of her own
    let boxed = |name: &str, x: u32, frames: &str| {
        let of = format!("color=c=black:size=320x192:rate=30,drawbox=x={x}:y=40:w=60:h=120:color=white:t=fill");
        assert!(ffmpeg(&["-f", "lavfi", "-i", &of, "-frames:v", frames, "-c:v", "libx264", "-crf", "1", "-pix_fmt", "yuv420p", &r.dir.join(name).to_string_lossy()]));
        r.url(name, "video/mp4")["inputs"]["data"].clone()
    };
    let (left, right, short) = (boxed("m1.mp4", 20, "90"), boxed("m2.mp4", 220, "90"), boxed("m3.mp4", 20, "45"));
    let png = |im: &RgbaImage| {
        let mut b = Vec::new();
        im.write_to(&mut std::io::Cursor::new(&mut b), image::ImageFormat::Png).unwrap();
        json!(format!("data:image/png;base64,{}", base64::engine::general_purpose::STANDARD.encode(b)))
    };
    let scene = |k: u32| RgbaImage::from_fn(320, 192, |x, y| Rgba([(x * k % 256) as u8, (y * k % 256) as u8, 40 * k as u8, 255]));
    let mask = |x0: u32| RgbaImage::from_fn(320, 192, |x, y| if (x0..x0 + 50).contains(&x) && y > 60 { Rgba([255; 4]) } else { Rgba([0, 0, 0, 255]) });
    let node = |ty: &str, data: Vec<Value>| json!({"type": ty, "inputs": {"data": data}});
    let graph = |more: Value| {
        let mut m = json!({"m": {"type": "load-model", "inputs": {"dit": "scail2.safetensors"}}, "clip": r.url("v.mp4", "video/mp4"), "pic": node("image", vec![png(&scene(1))]),
            "who": node("image", vec![png(&mask(200)), png(&mask(10))]), "moves": node("media", vec![left.clone(), right.clone()]),
            "back": node("image", vec![png(&scene(2))]), "hers": node("image", vec![png(&mask(130))]), "room": node("image", vec![png(&scene(3))]),
            "f": {"type": "move-figure", "inputs": {"model": ["m", 0], "image": ["pic", 0], "video": ["clip", 0], "mask": ["who", 0], "mask_video": ["moves", 0], "image_2": ["back", 0], "mask_2": ["hers", 0],
                "image_3": ["room", 0], "figures": "2", "prompt": "a b", "seed": 3, "exact": true}}});
        for (k, v) in more.as_object().unwrap() {
            if k == "f" { m["f"]["inputs"].as_object_mut().unwrap().extend(v.as_object().unwrap().clone()) } else { m[k] = v.clone() }
        }
        m
    };
    let run = async |more: Value| r.run("320 192 90 0", &[], graph(more), json!(["f", 0])).await;
    let kept = |n: &str| std::fs::read(r.dir.join("kept").join(n)).unwrap();
    let pixels = |n: &str| kept(n).chunks_exact(4).map(|p| [p[0], p[1], p[2]]).collect::<Vec<_>>();
    let at = |v: &[[u8; 3]], x: usize, y: usize| v[y * 320 + x];
    let own = |k: u32| scene(k).pixels().map(|p| [p[0], p[1], p[2]]).collect::<Vec<_>>();

    let (o, j, _) = run(json!({})).await.unwrap();
    assert_eq!((&j["width"], &j["height"], j["fps"].as_f64(), &j["video"]["frames"], &j["mask_video"]["frames"], &j["replace"]), (&json!(320), &json!(192), Some(30.0), &json!(90), &json!(90), &json!(false)));
    assert_eq!((o.mime, o.params["figures"].as_u64()), ("video/mp4", Some(2)));
    // the picture as it came, its figures from left to right, its own ground to be seen
    let m = pixels("picture.mask");
    assert!(pixels("picture.rgba") == own(1));
    assert_eq!((at(&m, 30, 100), at(&m, 220, 100), at(&m, 120, 100)), (COLOURS[0], COLOURS[1], WHITE));
    // the second figure once more: alone, as it came, in her colour, what is around her not to be seen; the room: all of it
    assert_eq!(j["more"].as_array().map(Vec::len), Some(2));
    let m = pixels("reference0.mask");
    assert!(pixels("reference0.rgba") == own(2) && pixels("reference1.rgba") == own(3));
    assert_eq!((at(&m, 150, 100), at(&m, 30, 100)), (COLOURS[1], BLACK));
    assert!(pixels("reference1.mask").iter().all(|p| *p == WHITE));
    // who moves in the video, in the same colours
    let d = kept("driving.mask");
    let v = |x: usize| { let i = (89 * 192 * 320 + 100 * 320 + x) * 3; [d[i], d[i + 1], d[i + 2]] };
    assert_eq!((d.len(), v(40), v(250), v(150)), (90 * 320 * 192 * 3, COLOURS[0], COLOURS[1], BLACK));
    // in the video's place: its ground is to be seen, the picture's is not; still nothing is painted over
    run(json!({"f": {"replace": true}})).await.unwrap();
    assert!(pixels("picture.rgba") == own(1) && at(&pixels("picture.mask"), 120, 100) == BLACK);
    let d = kept("driving.mask");
    assert_eq!([d[150 * 3], d[150 * 3 + 1], d[150 * 3 + 2]], WHITE);
    // a rate that is asked for
    let (_, j, _) = run(json!({"f": {"fps": 15}})).await.unwrap();
    assert_eq!(&j["video"]["frames"], &json!(45));
    // a video with an odd side, whose mask has one column less (H.264): whole cells of its middle, the mask at the same place
    let at_dir = |n: &str| r.dir.join(n).to_string_lossy().into_owned();
    assert!(ffmpeg(&["-f", "lavfi", "-i", "testsrc=size=353x192:rate=30:duration=1", "-c:v", "libx264", "-pix_fmt", "yuv444p", &at_dir("odd353.mp4")]));
    assert!(ffmpeg(&["-f", "lavfi", "-i", "color=c=black:size=352x192:rate=30,drawbox=x=100:y=0:w=50:h=192:color=white:t=fill", "-frames:v", "30", "-c:v", "libx264", "-crf", "1", "-pix_fmt", "yuv420p", &at_dir("oddmask.mp4")]));
    let still = |f: &dyn Fn(u32) -> u8| node("image", vec![png(&RgbaImage::from_fn(353, 192, |x, _| Rgba([f(x), f(x), f(x), 255])))]);
    let (_, j, _) = r.run("352 192 30 0", &[], graph(json!({"clip": r.url("odd353.mp4", "video/mp4"), "moves": r.url("oddmask.mp4", "video/mp4"), "pic": still(&|x| x as u8), "who": still(&|x| if (100..150).contains(&x) { 255 } else { 0 }),
        "back": still(&|_| 9), "hers": still(&|_| 255), "room": still(&|_| 7), "f": {"figures": ""}})), json!(["f", 0])).await.unwrap();
    let (d, m) = (kept("driving.mask"), kept("picture.mask"));
    let edges = |v: &[u8], c: usize| (0..352).filter(|x| v[(90 * 352 + x) * c + 2] == 255 && v[(90 * 352 + x) * c] == 0).fold((999, 0), |(a, b), x| (a.min(x), b.max(x)));
    assert_eq!((&j["width"], edges(&d, 3), edges(&m, 4)), (&json!(352), (100, 149), (100, 149)));
    // what is not there, or does not go together, is said
    let without = |k: &str| { let mut g = graph(json!({})); g["f"]["inputs"].as_object_mut().unwrap().remove(k); g };
    for k in ["mask", "mask_video"] {
        assert!(r.run("320 192 90 0", &[], without(k), json!(["f", 0])).await.err().unwrap().contains("needs a mask"), "{k}");
    }
    for (more, why) in [
        (json!({"moves": node("media", vec![short.clone()])}), "its mask 45"),
        (json!({"back": node("image", vec![png(&RgbaImage::new(320, 200))])}), "reference 1 is 320 x 200"),
        (json!({"hers": node("image", vec![png(&RgbaImage::new(160, 96))])}), "the mask is 160 x 96"),
        (json!({"f": {"figures": "3"}}), "reference 1 shows figure 3"),
    ] {
        let e = run(more).await.err().unwrap();
        assert!(e.contains(why), "{e}");
    }
}
