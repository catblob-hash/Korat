//! A generation request of the inference API, run as a graph, and its output (PNG with the parameters, or MP4); videos made of raw frames, and played at another rate.

use crate::graph::Item;
use crate::images;
use crate::pictures::{with, Folders};
use crate::state::{Active, App};
use anyhow::{anyhow, bail, Context, Result};
use base64::Engine as _;
use image::RgbaImage;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub use korat_pictures::requests::Request as GenerateRequest;

pub struct Output {
    pub bytes: Vec<u8>,
    pub mime: &'static str,
    pub width: u32,
    pub height: u32,
    pub seed: u64,
    pub params: Value,
    pub timings: Value,
}

/// The ending of a file by its type.
pub fn ending(mime: &str) -> &'static str {
    match mime {
        "image/png" => "png",
        "video/mp4" => "mp4",
        "video/quicktime" => "mov",
        "application/json" => "json",
        "application/zip" => "zip",
        "audio/wav" => "wav",
        "audio/mpeg" => "mp3",
        "audio/flac" => "flac",
        "audio/ogg" => "opus",
        "audio/aac" => "aac",
        "audio/pcm" => "pcm",
        "application/x-subrip" => "srt",
        _ => "bin",
    }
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

// ------------------------------------------------------------------ a request

/// One generation of the inference API: the request as a graph (the picture models' crate writes it), run like any other, and what came of it with all that it was made with.
pub async fn generate(app: &Arc<App>, a: &Active, id: &str, mut req: GenerateRequest) -> Result<Output> {
    if let Some(m) = req.model.as_ref().filter(|m| !m.is_empty() && **m != a.inst.name) {
        bail!("this is instance {}, not {m} (models are switched on the local interface, not named in a request)", a.inst.name);
    }
    let t0 = std::time::Instant::now();
    let seed = req.seed.unwrap_or_else(|| u64::from(rand::random::<u32>()));
    req.seed = Some(seed);
    let at = Folders::of(&a.inst);
    let mut p = tokio::task::block_in_place(|| with(at.clone(), || korat_pictures::requests::graph(&a.set, &req)))?;
    let told = p["events"].take() == true;
    if !told {
        app.job_event(id, json!({"event": "stage", "id": id, "stage": "engine"}));
    }
    let r = crate::graph::run_for(app, id, serde_json::from_value(p)?, told).await?;
    let (item, mut timings) = (r.item, r.timings);
    if timings.is_null() {
        timings = json!({});
    }
    let size = match &item {
        Item::Image(im) => im.dimensions(),
        Item::Video(o) | Item::File(o) => (o.width, o.height),
        o => bail!("the job made {}", o.kind()),
    };
    let mut said = r.said;
    if let (Item::Video(o) | Item::File(o), Some(s)) = (&item, said.as_object_mut()) {
        s.extend(o.params.as_object().cloned().unwrap_or_default());
    }
    let mut params = with(at, || korat_pictures::requests::told(&a.set, &req, size, &said))?;
    (params["timings"], params["total_ms"]) = (timings.clone(), json!(t0.elapsed().as_millis() as u64));
    let (bytes, mime) = match item {
        Item::Image(im) => {
            let text = params.to_string();
            (tokio::task::spawn_blocking(move || images::encode_png(&im, &[("parameters", text)])).await??, "image/png")
        }
        Item::Video(o) | Item::File(o) => (o.bytes.clone(), o.mime),
        _ => unreachable!("looked at above"),
    };
    Ok(Output { bytes, mime, width: size.0, height: size.1, seed, timings, params })
}

// ------------------------------------------------------------------ videos

/// The ticks a second a video's times are counted in: whole ones a frame at every usual rate, so that [`played_at`] another is exact.
pub(crate) const TICKS: &str = "240000";

/// Raw RGB8 frames (`fps`) and, if any, raw f32 stereo at `audio.1` Hz muxed into an MP4 at `dst` (H.264 CRF 16, AAC
/// cut at the video's end; a visible label and CRF 18 with `watermark`), `comment` in its metadata.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn mux_video(rgb: &Path, audio: Option<(&Path, u64)>, dst: &Path, w: u32, h: u32, frames: u64, fps: u64, watermark: bool, comment: &Value) -> Result<Vec<u8>> {
    let mut cmd = media_tool("ffmpeg");
    cmd.args(["-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", &format!("{w}x{h}"), "-r", &fps.to_string(), "-i"]).arg(rgb);
    if let Some((f, rate)) = audio {
        cmd.args(["-f", "f32le", "-ar", &rate.to_string(), "-ac", "2", "-i"]).arg(f);
    }
    if watermark {
        cmd.args(["-vf", &format!("drawtext=text='AI-generated':fontcolor=white@0.15:fontsize={}:x=w-tw-10:y=h-th-10:\
                                   shadowcolor=black@0.10:shadowx=1:shadowy=1", (w / 32).max(18))]);
    }
    cmd.args(["-c:v", "libx264", "-preset", "medium", "-crf", if watermark { "18" } else { "16" }, "-pix_fmt", "yuv420p", "-video_track_timescale", TICKS, "-movflags", "+faststart"]);
    if audio.is_some() {
        // the decoded audio is up to 1/3 frame longer than the video (official: not trimmed); cut it at the video end
        cmd.args(["-c:a", "aac", "-b:a", "256k", "-t", &format!("{:.6}", frames as f64 / fps as f64)]);
    }
    cmd.args(["-metadata", &format!("comment={}", as_comment(comment))]).arg(dst);
    let out = cmd.output().await.map_err(|e| anyhow!("ffmpeg: {e}"))?;
    if !out.status.success() {
        bail!("ffmpeg failed: {}", String::from_utf8_lossy(&out.stderr));
    }
    Ok(tokio::fs::read(dst).await?)
}

/// What a video was made with, for its metadata: as an argument of a program it may have 128 KB on Linux, and a video is not to be lost over a long prompt.
fn as_comment(v: &Value) -> String {
    let all = v.to_string();
    if all.len() < 100_000 {
        return all;
    }
    let short = |v: &Value| !matches!(v.to_string().len(), 2000..);
    Value::Object(v.as_object().into_iter().flatten().filter(|(_, v)| short(v)).map(|(k, v)| (k.clone(), v.clone())).collect()).to_string()
}

/// The samples a second of a sound that is made faster or slower.
const HZ: u64 = 48_000;

/// What makes a sound so many times as fast: at the pitch it has, or as a tape does it, higher the faster. (Twice or half in one go at most: more leaves pieces out.)
fn faster(times: f64, pitch: bool, hz: u64) -> String {
    if !pitch {
        return format!("asetrate={},aresample={hz}", (hz as f64 * times).round());
    }
    let n = times.log2().abs().ceil().max(1.0);
    vec![format!("atempo={}", times.powf(1.0 / n)); n as usize].join(",")
}

/// A video at another rate: the same frames, not encoded again, each shown for as long as `fps` says; its sound as much faster or slower as they are, at its own
/// pitch or not. (`from`, `to`: files of its own while it is made.)
pub(crate) async fn played_at(v: &Output, fps: f64, pitch: bool, (from, to): (PathBuf, PathBuf)) -> Result<Output> {
    let was = v.params["fps"].as_f64().filter(|f| *f > 0.0).ok_or_else(|| anyhow!("the video does not say its frame rate"))?;
    let frames = v.params["frames"].as_f64().ok_or_else(|| anyhow!("the video does not say how many frames it has"))?;
    let (by, long) = (was / fps, format!("{:.6}", frames / fps));
    let mut params = v.params.clone();
    (params["fps"], params["seconds"]) = (if fps.fract() == 0.0 { json!(fps as u64) } else { json!(fps) }, json!(frames / fps));
    tokio::fs::write(&from, &v.bytes).await?;
    let mut cmd = media_tool("ffmpeg");
    // (the file twice: out of one reader the pictures, which are only copied, can wait for the sound for good, and it for them)
    cmd.args(["-hide_banner", "-loglevel", "error", "-y", "-i"]).arg(&from).arg("-i").arg(&from).args(["-map", "0:v:0", "-map", "1:a:0?"]);
    cmd.args(["-c:v", "copy", "-bsf:v", &format!("setts=pts=PTS*{by}:dts=DTS*{by}:duration=DURATION*{by}"), "-video_track_timescale", TICKS, "-movflags", "+faststart"]);
    // (as long as the pictures to the sample)
    cmd.args(["-af", &format!("aresample={HZ},{},apad,atrim=end={long}", faster(fps / was, pitch, HZ)), "-c:a", "aac", "-b:a", "256k"]);
    cmd.args(["-metadata", &format!("comment={}", as_comment(&params))]).arg(&to);
    let out = cmd.output().await.map_err(|e| anyhow!("ffmpeg: {e}"))?;
    if !out.status.success() {
        bail!("ffmpeg failed: {}", String::from_utf8_lossy(&out.stderr));
    }
    let bytes = tokio::fs::read(&to).await?;
    for f in [&from, &to] {
        let _ = tokio::fs::remove_file(f).await;
    }
    Ok(Output { bytes, mime: v.mime, width: v.width, height: v.height, seed: v.seed, params, timings: Value::Null })
}

/// ffmpeg / ffprobe (Windows: without a console window of their own, which a console program started by a backend
/// that has no console would get).
pub(crate) fn media_tool(name: &str) -> tokio::process::Command {
    #[allow(unused_mut)]
    let mut cmd = tokio::process::Command::new(name);
    // (gone with who waits for it: a job that is cancelled)
    cmd.kill_on_drop(true);
    #[cfg(windows)]
    cmd.creation_flags(crate::win::CREATE_NO_WINDOW);
    cmd
}

pub(crate) async fn ffmpeg_out(args: &[&std::ffi::OsStr]) -> Result<Vec<u8>> {
    let out = media_tool("ffmpeg").args(crate::media::guarded(args)).output().await.map_err(|e| anyhow!("ffmpeg: {e}"))?;
    if !out.status.success() {
        bail!("ffmpeg: {}", String::from_utf8_lossy(&out.stderr).trim());
    }
    Ok(out.stdout)
}

/// (its own module: it needs ffmpeg, which not every machine that builds this has)
#[cfg(test)]
mod rate_tests {
    use super::*;

    /// Slower, faster and at a rate that is no whole number: every frame is there, evenly laid, and the sound is as much slower or faster, at the pitch it had or not.
    #[tokio::test]
    async fn a_video_plays_at_another_rate() {
        if std::process::Command::new("ffmpeg").arg("-version").output().is_err() {
            return;
        }
        let dir = std::env::temp_dir().join(format!("korat-rate-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (w, h, n) = (64u32, 48u32, 41u64);
        let (rgb, sound) = (dir.join("a.rgb"), dir.join("a.f32"));
        std::fs::write(&rgb, (0..n).flat_map(|k| (0..w * h * 3).map(move |i| (u64::from(i) * 7 + k * 31) as u8)).collect::<Vec<u8>>()).unwrap();
        // (400 Hz for the first half of the video, then 800)
        let long = 32000 * n as usize / 24;
        std::fs::write(&sound, (0..long * 2).flat_map(|i| (((i / 2) as f32 * std::f32::consts::TAU * if i < long { 400.0 } else { 800.0 } / 32000.0).sin() * 0.3).to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        let params = json!({"video": true, "frames": n, "fps": 24, "seconds": n as f64 / 24.0});
        let bytes = mux_video(&rgb, Some((&sound, 32000)), &dir.join("a.mp4"), w, h, n, 24, false, &params).await.unwrap();
        let made = Output { bytes, mime: "video/mp4", width: w, height: h, seed: 0, params, timings: Value::Null };
        let ask = |v: &Output, stream: &str, entries: &str| {
            let f = dir.join("see.mp4");
            std::fs::write(&f, &v.bytes).unwrap();
            let o = std::process::Command::new("ffprobe").args(["-v", "error", "-select_streams", stream, "-show_entries", entries, "-of", "csv=p=0"]).arg(&f).output().unwrap();
            String::from_utf8(o.stdout).unwrap().lines().filter_map(|l| l.trim_end_matches(',').parse::<f64>().ok()).collect::<Vec<_>>()
        };
        // how high a part of the sound is, from `a` of its length to `b`
        let hz = |v: &Output, a: f64, b: f64| {
            let f = dir.join("hear.mp4");
            std::fs::write(&f, &v.bytes).unwrap();
            let o = std::process::Command::new("ffmpeg").args(["-v", "error", "-i"]).arg(&f).args(["-vn", "-ac", "1", "-ar", "48000", "-f", "f32le", "-"]).output().unwrap().stdout;
            let s: Vec<f32> = o.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            let s = &s[(s.len() as f64 * a) as usize..(s.len() as f64 * b) as usize];
            s.windows(2).filter(|w| w[0] < 0.0 && w[1] >= 0.0).count() as f64 * 48000.0 / s.len() as f64
        };
        for (fps, pitch) in [(12.0, true), (24.0, true), (30.0, true), (48.0, true), (29.97, true), (5.0, true), (120.0, true), (12.0, false), (30.0, false), (48.0, false)] {
            let v = played_at(&made, fps, pitch, (dir.join("from.mp4"), dir.join("to.mp4"))).await.unwrap();
            let mut at = ask(&v, "v", "packet=pts_time");
            at.sort_by(f64::total_cmp);
            assert_eq!(at.len() as u64, n, "{fps}");
            assert!(at.iter().enumerate().all(|(k, t)| (t - k as f64 / fps).abs() < 1e-4), "{fps}: {at:?}");
            assert!((ask(&v, "v", "stream=duration")[0] - n as f64 / fps).abs() < 1e-4, "{fps}");
            assert!((ask(&v, "a", "stream=duration")[0] - n as f64 / fps).abs() < 1e-3, "{fps}: the sound is as long as the pictures");
            // what was heard halfway still is
            let high = if pitch { 1.0 } else { fps / 24.0 };
            for (a, b, is) in [(0.1, 0.4, 400.0), (0.6, 0.9, 800.0)] {
                let is = is * high;
                let heard = hz(&v, a, b);
                assert!((heard - is).abs() < is * 0.05, "{fps} {pitch}: {heard} Hz, not {is}");
            }
            assert_eq!((v.params["fps"].as_f64(), v.params["frames"].as_u64()), (Some(fps), Some(n)));
        }
        // (one with no sound)
        let params = json!({"video": true, "frames": n, "fps": 24, "seconds": n as f64 / 24.0});
        let bytes = mux_video(&rgb, None, &dir.join("b.mp4"), w, h, n, 24, false, &params).await.unwrap();
        let v = played_at(&Output { bytes, mime: "video/mp4", width: w, height: h, seed: 0, params, timings: Value::Null }, 48.0, true, (dir.join("from.mp4"), dir.join("to.mp4"))).await.unwrap();
        assert_eq!((ask(&v, "v", "packet=pts_time").len() as u64, ask(&v, "a", "stream=duration").len()), (n, 0));
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_long_prompt_does_not_cost_the_video() {
        let v = json!({"prompt": "a".repeat(200_000), "width": 64, "models": {"dit": "x"}});
        assert_eq!(serde_json::from_str::<Value>(&as_comment(&v)).unwrap(), json!({"width": 64, "models": {"dit": "x"}}));
        assert_eq!(as_comment(&json!({"prompt": "b"})), r#"{"prompt":"b"}"#);
    }
}
