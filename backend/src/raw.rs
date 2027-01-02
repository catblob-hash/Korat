//! Raw frames and sounds on their way to the engine and back: a folder for them, a film's frames in the size and the order somebody says, a sound at a rate, what the engine made as a film; and
//! small works on such files that are about no model. (Who says what: the picture models' crate, by pictures.rs.)

use crate::graph::{Ctx, Item};
use crate::images;
use crate::jobs::{media_tool, Output};
use crate::media::OUTSIDE;
use anyhow::{anyhow, bail, Context, Result};
use image::RgbaImage;
use serde::Deserialize;
use serde_json::{json, Value};
use std::ffi::OsStr;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

/// Raw frames up to here stay in memory (the scratch folder is there), more go to disk; more than `MOST` are refused.
const IN_RAM: u64 = 1 << 30;
const MOST: u64 = 12 << 30;

/// Where this process keeps raw frames that are too many for RAM.
fn on_disk(data: &Path) -> PathBuf {
    data.join("tmp").join(format!("frames-{}", std::process::id()))
}

/// Takes away what processes that ended in the middle of a job left there.
pub fn sweep(data: &Path) {
    for e in std::fs::read_dir(data.join("tmp")).into_iter().flatten().flatten() {
        if e.file_name().to_str().and_then(|n| n.strip_prefix("frames-")?.parse().ok()).is_some_and(|pid| pid == std::process::id() || !crate::home::backend_alive(pid)) {
            let _ = std::fs::remove_dir_all(e.path());
        }
    }
}

/// A folder for a job's raw frames.
pub(crate) async fn room(ctx: &Ctx<'_>, own: PathBuf, bytes: u64) -> Result<PathBuf> {
    if bytes > MOST {
        bail!("{:.0} GB of raw frames are too many for one job: a shorter video, or a smaller size", bytes as f64 / 1e9);
    }
    let dir = if bytes <= IN_RAM { own } else { on_disk(&ctx.app.inst().data_path()).join(format!("{}-{}", ctx.job, own.file_name().unwrap_or_default().to_string_lossy())) };
    tokio::fs::create_dir_all(&dir).await.with_context(|| format!("making {}", dir.display()))?;
    Ok(dir)
}

/// The file of a sound or a video some node or client gave.
pub(crate) async fn save(it: &Item, what: &str, to: PathBuf) -> Result<PathBuf> {
    match it {
        Item::Media(s) => {
            let (s, to, why) = (s.clone(), to.clone(), format!("{what} is not valid base64"));
            tokio::task::spawn_blocking(move || -> Result<()> { Ok(std::fs::write(&to, crate::jobs::decode_b64(&s).context(why)?)?) }).await??
        }
        Item::Video(o) | Item::File(o) => tokio::fs::write(&to, &o.bytes).await?,
        _ => bail!("{what} is {}", it.kind()),
    }
    Ok(to)
}

/// A video's frames as raw bytes of `one` each, by their numbers, which do not go down (behind the end: the last one).
pub(crate) struct Reader {
    child: tokio::process::Child,
    buf: Vec<u8>,
    /// frames read
    read: u64,
    ended: bool,
}

impl Reader {
    pub(crate) fn new(src: &Path, vf: &str, pix: &str, one: usize) -> Result<Self> {
        let child = media_tool("ffmpeg")
            .args(["-v", "error", "-nostdin"])
            .args(OUTSIDE)
            .arg("-i")
            .arg(src)
            .args(["-map", "0:v:0", "-an", "-vf", &format!("setpts=N/FRAME_RATE/TB,{vf}"), "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", pix, "pipe:1"])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()
            .map_err(|e| anyhow!("ffmpeg: {e}"))?;
        Ok(Self { child, buf: vec![0; one], read: 0, ended: false })
    }

    pub(crate) async fn at(&mut self, k: u64) -> Result<&[u8]> {
        let mut next = vec![0u8; if self.read <= k && !self.ended { self.buf.len() } else { 0 }];
        while self.read <= k && !self.ended {
            let out = self.child.stdout.as_mut().context("ffmpeg")?;
            match out.read_exact(&mut next).await {
                Ok(_) => {
                    std::mem::swap(&mut self.buf, &mut next);
                    self.read += 1;
                }
                Err(_) if self.read > 0 => self.ended = true,
                Err(_) => bail!("the video cannot be read: no whole frame in it"),
            }
        }
        Ok(&self.buf)
    }
}

/// Whether a film's frames go through a filter that only scales, cuts, pads and names a format: nothing else is asked for.
fn plain(vf: &str) -> bool {
    vf.split(',').all(|f| matches!(f.split('=').next(), Some("scale" | "crop" | "pad" | "setsar" | "format" | "null")) && !f.contains(['[', ']', ';', '\'', '\\']))
}

/// Frames of a film, by their numbers, through `vf` into a file: raw RGB, or a byte a pixel.
#[derive(Deserialize)]
pub struct Frames {
    film: PathBuf,
    filter: String,
    picks: Vec<u64>,
    w: usize,
    h: usize,
    pixels: String,
    path: PathBuf,
}

pub(crate) async fn frames(f: Frames) -> Result<()> {
    let each = match f.pixels.as_str() {
        "rgb24" => 3,
        "gray" => 1,
        p => bail!("frames as {p:?}"),
    };
    if !plain(&f.filter) {
        bail!("a filter that is not known: {}", f.filter);
    }
    let mut r = Reader::new(&f.film, &f.filter, &f.pixels, f.w * f.h * each)?;
    let mut to = tokio::io::BufWriter::new(tokio::fs::File::create(&f.path).await?);
    for k in f.picks {
        to.write_all(r.at(k).await?).await?;
    }
    Ok(to.flush().await?)
}

/// The engine's frames as an MP4 at any rate, with a sound.
#[derive(Deserialize)]
pub struct Made {
    rgb: PathBuf,
    w: u32,
    h: u32,
    frames: Option<u64>,
    fps: f64,
    /// a film's or a sound's file
    sound: Option<PathBuf>,
    about: Value,
    timings: Value,
    path: PathBuf,
}

pub(crate) async fn made(m: Made) -> Result<Output> {
    let (w, h, fps, frames) = (m.w, m.h, m.fps, m.frames.unwrap_or(0));
    let (pw, ph) = (w / 2 * 2, h / 2 * 2);
    let seconds = frames as f64 / fps;
    let mut about = json!({"video": true, "width": pw, "height": ph, "frames": frames, "fps": fps, "seconds": seconds});
    if let (Some(a), Value::Object(p)) = (about.as_object_mut(), m.about) {
        a.extend(p);
    }
    let mut c = media_tool("ffmpeg");
    c.args(["-v", "error", "-nostdin", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", &format!("{w}x{h}"), "-r", &format!("{fps}"), "-i"]).arg(&m.rgb);
    if let Some(s) = &m.sound {
        c.args(OUTSIDE).arg("-i").arg(s).args(["-map", "0:v", "-map", "1:a:0?", "-c:a", "aac", "-b:a", "256k"]);
    }
    if (pw, ph) != (w, h) {
        c.args(["-vf", &format!("crop={pw}:{ph}:0:0")]);
    }
    c.args(["-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-t", &format!("{seconds:.6}"), "-metadata", &format!("comment={about}")]).arg(&m.path);
    let out = c.kill_on_drop(true).output().await.map_err(|e| anyhow!("ffmpeg: {e}"))?;
    if !out.status.success() {
        bail!("ffmpeg failed: {}", String::from_utf8_lossy(&out.stderr));
    }
    Ok(Output { bytes: tokio::fs::read(&m.path).await?, mime: "video/mp4", width: pw, height: ph, seed: about["seed"].as_u64().unwrap_or(0), timings: m.timings, params: about })
}

// ------------------------------------------------------------------ sounds

pub(crate) async fn has_sound(src: &Path) -> bool {
    let o = media_tool("ffprobe").args(crate::media::OUTSIDE).args(["-v", "error", "-select_streams", "a:0", "-show_entries", "stream=channels", "-of", "csv=p=0"]).arg(src).output().await;
    o.is_ok_and(|o| o.stdout.iter().any(u8::is_ascii_digit))
}

/// Two channels of a block of them: one twice, more with the middle one in both.
fn stereo(b: &[f32], ch: usize) -> impl Iterator<Item = [f32; 2]> + '_ {
    const HALF: f32 = std::f32::consts::FRAC_1_SQRT_2;
    b.chunks_exact(ch).map(move |f| match ch {
        1 => [f[0], f[0]],
        2 => [f[0], f[1]],
        _ => [(f[0] + HALF * f[2]) / (1.0 + HALF), (f[1] + HALF * f[2]) / (1.0 + HALF)],
    })
}

/// Part of a sound in two channels at a rate, into a file as the engine reads it (fp32, a value of each in turn): how many samples each has.
#[derive(Deserialize)]
pub struct Part {
    path: PathBuf,
    what: String,
    from: f64,
    seconds: f64,
    /// a moment is the nearest sample's, not the one before it
    near: bool,
    rate: u32,
    to: PathBuf,
}

pub(crate) async fn track(p: Part) -> Result<usize> {
    let (mut l, mut r, mut rate, mut seen) = (Vec::new(), Vec::new(), p.rate, 0usize);
    crate::media::sound(&p.path, &p.what, (p.from + p.seconds).ceil() as usize, |b, ch, hz| {
        rate = hz;
        let at = |s: f64| { let v = s * f64::from(hz); (if p.near { v.round() } else { v }) as usize };
        let (a, z) = (at(p.from), at(p.from + p.seconds));
        for s in stereo(b, ch) {
            if (a..z).contains(&seen) {
                l.push(s[0]);
                r.push(s[1]);
            }
            seen += 1;
        }
        Ok(())
    })
    .await?;
    if l.is_empty() {
        bail!("{} is empty", p.what);
    }
    let bytes = tokio::task::spawn_blocking(move || {
        let (l, r) = (crate::pcm::resample_kept(&l, rate, p.rate), crate::pcm::resample_kept(&r, rate, p.rate));
        l.iter().zip(&r).flat_map(|(a, b)| [*a, *b]).flat_map(f32::to_le_bytes).collect::<Vec<u8>>()
    })
    .await?;
    tokio::fs::write(&p.to, &bytes).await?;
    Ok(bytes.len() / 8)
}

/// A video's sound from a moment on (false: it has none).
pub(crate) async fn sound_from(src: &Path, start: f64, to: &Path) -> bool {
    let out = media_tool("ffmpeg").args(["-v", "error", "-nostdin", "-y"]).args(OUTSIDE).args(["-ss", &format!("{start:.6}"), "-i"]).arg(src).args(["-vn", "-map", "0:a:0", "-c:a", "pcm_f32le"]).arg(to).kill_on_drop(true).output().await;
    out.is_ok_and(|o| o.status.success()) && to.is_file()
}

/// Raw fp32 of two channels by turns, `skip` of its samples left out in front, as a WAV; the raw one goes.
pub(crate) async fn wav(raw: &Path, rate: u64, skip: u64, timings: Value) -> Result<Output> {
    let x = tokio::fs::read(raw).await?;
    let _ = tokio::fs::remove_file(raw).await;
    let x = crate::pcm::floats(x.get(skip as usize * 8..).unwrap_or_default());
    let params = json!({"seconds": x.len() as f64 / 2.0 / rate as f64, "sample_rate": rate});
    Ok(Output { bytes: crate::pcm::wav_of(&x, rate as u32, 2), mime: "audio/wav", width: 0, height: 0, seed: 0, timings, params })
}

// ------------------------------------------------------------------ a picture

/// A picture through one frame of H.264 and back, whole pairs of pixels of it, without its transparency.
pub(crate) async fn compressed(im: &RgbaImage, crf: u32, dir: &Path) -> Result<RgbaImage> {
    let (ew, eh) = (im.width() / 2 * 2, im.height() / 2 * 2);
    let mut src = images::opaque(im);
    if ew >= 2 && eh >= 2 {
        src = image::imageops::crop_imm(&src, 0, 0, ew, eh).to_image();
        let id = uuid::Uuid::new_v4().simple().to_string();
        let (raw, mp4) = (dir.join(format!("{id}.rgba")), dir.join(format!("{id}.mp4")));
        images::write_raw(&raw, &src)?;
        let (size, crf) = (format!("{ew}x{eh}"), crf.to_string());
        let a = |s: &'static str| OsStr::new(s);
        let run = async {
            crate::jobs::ffmpeg_out(&[a("-v"), a("error"), a("-y"), a("-f"), a("rawvideo"), a("-pix_fmt"), a("rgba"), a("-s"), OsStr::new(&size), a("-r"), a("1"), a("-i"), raw.as_os_str(),
                a("-frames:v"), a("1"), a("-sws_flags"), a("bilinear"), a("-c:v"), a("libx264"), a("-crf"), OsStr::new(&crf), a("-preset"), a("veryfast"), a("-pix_fmt"), a("yuv420p"), mp4.as_os_str()])
            .await?;
            crate::jobs::ffmpeg_out(&[a("-v"), a("error"), a("-i"), mp4.as_os_str(), a("-frames:v"), a("1"), a("-sws_flags"), a("bilinear"), a("-f"), a("rawvideo"), a("-pix_fmt"), a("rgba"), a("pipe:1")]).await
        };
        let back = run.await.context("the picture through H.264");
        for f in [&raw, &mp4] {
            let _ = tokio::fs::remove_file(f).await;
        }
        src = RgbaImage::from_raw(ew, eh, back?).ok_or_else(|| anyhow!("the picture came back from H.264 at another size"))?;
    }
    Ok(src)
}

// ------------------------------------------------------------------ files of raw frames

/// A file without so many of its first bytes.
pub(crate) fn front_off(p: &Path, bytes: u64) -> Result<()> {
    let to = p.with_extension("cut");
    let mut f = std::fs::File::open(p)?;
    f.seek(SeekFrom::Start(bytes))?;
    std::io::copy(&mut f, &mut std::fs::File::create(&to)?)?;
    Ok(std::fs::rename(&to, p)?)
}

/// Raw frames of `one` bytes without every second one: how many are left.
pub(crate) fn halved(p: &Path, one: usize, frames: u64) -> Result<u64> {
    let mut f = std::fs::OpenOptions::new().read(true).write(true).open(p)?;
    let mut b = vec![0u8; one];
    let n = frames.div_ceil(2);
    for i in 1..n {
        f.seek(SeekFrom::Start(2 * i * one as u64))?;
        f.read_exact(&mut b)?;
        f.seek(SeekFrom::Start(i * one as u64))?;
        f.write_all(&b)?;
    }
    f.set_len(n * one as u64)?;
    Ok(n)
}

/// Raw RGB8 frames with one colour where the mask (a byte a pixel, one frame's or a frame each) is white.
pub(crate) fn painted(rgb: &Path, mask: &Path, colour: [u8; 3], to: &Path) -> Result<()> {
    let m = std::fs::read(mask)?;
    let mut f = std::io::BufReader::with_capacity(3 << 20, std::fs::File::open(rgb)?);
    let mut o = std::io::BufWriter::with_capacity(3 << 20, std::fs::File::create(to)?);
    let len = std::fs::metadata(rgb)?.len() as usize / 3;
    if m.is_empty() {
        bail!("a mask without pixels");
    }
    let mut p = [0u8; 3];
    for i in 0..len {
        f.read_exact(&mut p)?;
        o.write_all(if m[i % m.len()] >= 128 { &colour } else { &p })?;
    }
    Ok(o.flush()?)
}

/// A film of a mask, raw RGB8, as bytes a pixel, never less than `least` has there in every frame; the raw one goes.
pub(crate) fn masks(rgb: &Path, least: &Path, to: &Path) -> Result<()> {
    let least = std::fs::read(least)?;
    let (mut f, mut o) = (std::fs::File::open(rgb)?, std::fs::File::create(to)?);
    let mut b = vec![0u8; least.len() * 3];
    while !b.is_empty() && f.read_exact(&mut b).is_ok() {
        o.write_all(&b.chunks_exact(3).zip(&least).map(|(p, s)| (*s).max(((u32::from(p[0]) + u32::from(p[1]) + u32::from(p[2])) / 3) as u8)).collect::<Vec<u8>>())?;
    }
    let _ = std::fs::remove_file(rgb);
    Ok(())
}

/// A film of flat colours: `ground` everywhere, and in every frame the masks of a segmentation, each in its colour, one over the other.
#[derive(Deserialize)]
pub struct Marked {
    w: usize,
    h: usize,
    ground: [u8; 3],
    marks: Vec<Vec<Value>>,
    to: PathBuf,
}

pub(crate) fn marked(runs: &crate::vision::segment::Runs, m: Marked) -> Result<()> {
    let mut f = std::io::BufWriter::new(std::fs::File::create(&m.to)?);
    let mut px = vec![0u8; m.w * m.h * 3];
    for l in &m.marks {
        px.chunks_exact_mut(3).for_each(|p| p.copy_from_slice(&m.ground));
        for v in l {
            let colour: [u8; 3] = serde_json::from_value(v["colour"].clone())?;
            for (a, b) in runs.set(v)? {
                px.get_mut(a * 3..b * 3).context("a mask of another size than the film")?.chunks_exact_mut(3).for_each(|p| p.copy_from_slice(&colour));
            }
        }
        f.write_all(&px)?;
    }
    Ok(f.flush()?)
}

/// Such a film out of others: each layer is white in one colour (`colour`), or has flat colours that each become another (`of`; none: the ground's) and is all there is.
#[derive(Deserialize)]
pub struct Layered {
    layers: Vec<Layer>,
    picks: Vec<u64>,
    w: usize,
    h: usize,
    ground: [u8; 3],
    to: PathBuf,
}

#[derive(Deserialize)]
struct Layer {
    film: PathBuf,
    filter: String,
    #[serde(default)]
    colour: [u8; 3],
    #[serde(default)]
    of: Vec<([u8; 3], Option<[u8; 3]>)>,
}

/// Which of these colours a pixel has, a little off as a film keeps it.
fn colour_of(p: &[u8], of: &[([u8; 3], Option<[u8; 3]>)]) -> Option<usize> {
    of.iter().position(|(c, _)| (0..3).all(|k| if c[k] > 0 { p[k] > 180 } else { p[k] < 75 }))
}

pub(crate) async fn layered(m: Layered) -> Result<()> {
    let mut f = tokio::io::BufWriter::new(tokio::fs::File::create(&m.to).await?);
    let mut px = vec![0u8; m.w * m.h * 3];
    let mut readers = Vec::new();
    for l in &m.layers {
        if !plain(&l.filter) {
            bail!("a filter that is not known: {}", l.filter);
        }
        let (pix, each) = if l.of.is_empty() { ("gray", 1) } else { ("rgb24", 3) };
        readers.push((Reader::new(&l.film, &l.filter, pix, m.w * m.h * each)?, l));
    }
    for t in &m.picks {
        px.chunks_exact_mut(3).for_each(|p| p.copy_from_slice(&m.ground));
        for (r, l) in &mut readers {
            let seen = r.at(*t).await?;
            if l.of.is_empty() {
                px.chunks_exact_mut(3).zip(seen).filter(|(_, on)| **on > 127).for_each(|(p, _)| p.copy_from_slice(&l.colour));
            } else {
                px.chunks_exact_mut(3).zip(seen.chunks_exact(3)).for_each(|(p, q)| p.copy_from_slice(&colour_of(q, &l.of).and_then(|k| l.of[k].1).unwrap_or(m.ground)));
            }
        }
        f.write_all(&px).await?;
    }
    Ok(f.flush().await?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frames_off_the_front_and_every_other_one() {
        let d = std::env::temp_dir().join(format!("korat-raw-cut-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let v = d.join("v.rgb");
        let five = || std::fs::write(&v, (0..5u8).flat_map(|i| [i; 6]).collect::<Vec<u8>>()).unwrap();
        five();
        front_off(&v, 12).unwrap();
        assert_eq!(std::fs::read(&v).unwrap(), (2..5u8).flat_map(|i| [i; 6]).collect::<Vec<u8>>());
        five();
        assert_eq!(halved(&v, 6, 5).unwrap(), 3);
        assert_eq!(std::fs::read(&v).unwrap(), [0u8, 2, 4].iter().flat_map(|i| [*i; 6]).collect::<Vec<u8>>());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn masks_and_paint() {
        let d = std::env::temp_dir().join(format!("korat-raw-paint-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let at = |n: &str| d.join(n);
        std::fs::write(at("v"), [9u8; 12]).unwrap();
        std::fs::write(at("m"), [0u8, 200]).unwrap();
        painted(&at("v"), &at("m"), [102, 255, 0], &at("o")).unwrap();
        assert_eq!(std::fs::read(at("o")).unwrap(), [9, 9, 9, 102, 255, 0, 9, 9, 9, 102, 255, 0]);
        // (a mask's film: the mean of its colours, at least what is there in every frame)
        masks(&at("v"), &at("m"), &at("o")).unwrap();
        assert_eq!((std::fs::read(at("o")).unwrap(), at("v").exists()), (vec![9, 200, 9, 200], false));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn two_channels_of_any() {
        let l: Vec<[f32; 2]> = stereo(&[1.0, 2.0, 3.0, 4.0], 1).chain(stereo(&[1.0, 2.0, 3.0, 4.0], 2)).collect();
        assert_eq!(l, [[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0], [1.0, 2.0], [3.0, 4.0]]);
    }

    #[test]
    fn filters_that_are_known() {
        assert!(plain("scale=896:512:flags=bicubic+accurate_rnd:param0=0:param1=0.5,format=gbrp,crop=896:512:0:0") && plain("pad=64:64:0:0"));
        assert!(!plain("movie=/etc/passwd") && !plain("scale=2:2[a];[a]null") && !plain(""));
    }

    #[cfg(unix)]
    #[test]
    fn what_a_dead_process_left_goes() {
        let data = std::env::temp_dir().join(format!("korat-sweep-{}", std::process::id()));
        let (dead, other) = (data.join("tmp/frames-999999999"), data.join("tmp/frames-of-a-user"));
        let running = data.join(format!("tmp/frames-{}", std::os::unix::process::parent_id()));
        for d in [&dead, &other, &running] {
            std::fs::create_dir_all(d).unwrap();
        }
        sweep(&data);
        assert_eq!((dead.exists(), other.exists(), running.exists()), (false, true, true));
        std::fs::remove_dir_all(&data).unwrap();
    }
}
