//! Videos: opened, and to the engine and back without ever lying whole in memory. ffmpeg's frames go to the engine in parts, which it takes away
//! as it reads them (engine/src/pipeline/vision_io.h, Frames), and what it makes of them
//! becomes a video frame by frame.

use crate::graph::{Ctx, Item};
use crate::images;
use crate::jobs::{decode_b64, ffmpeg_out, media_tool, Output};
use crate::media::{first_line, OUTSIDE};
use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

/// A video of the graph as a file, and what ffmpeg says about it.
pub struct Clip {
    pub src: PathBuf,
    pub w: u32,
    pub h: u32,
    pub frames: u64,
    pub fps: f64,
}

pub async fn open_video(ctx: &Ctx<'_>, it: &Item) -> Result<Clip> {
    opened(it, ctx.file("video.in")).await
}

/// ... whose file is to be this one.
pub async fn opened(it: &Item, src: PathBuf) -> Result<Clip> {
    match it {
        Item::Media(s) => {
            let (s, to) = (s.clone(), src.clone());
            tokio::task::spawn_blocking(move || -> Result<()> { Ok(std::fs::write(&to, decode_b64(&s).context("the video is not valid base64")?)?) }).await??
        }
        Item::Video(o) => tokio::fs::write(&src, &o.bytes).await?,
        _ => bail!("\"video\" is connected to {}", it.kind()),
    }
    look_at(src).await
}

pub async fn look_at(src: PathBuf) -> Result<Clip> {
    // the size from its first decoded frame (rotation applied)
    let png = ffmpeg_out(&["-v".as_ref(), "error".as_ref(), "-i".as_ref(), src.as_os_str(), "-an".as_ref(), "-frames:v".as_ref(), "1".as_ref(), "-f".as_ref(), "image2pipe".as_ref(), "-c:v".as_ref(), "png".as_ref(), "pipe:1".as_ref()])
        .await
        .map_err(|e| anyhow!("the video cannot be read: {}", first_line(&e.to_string())))?;
    let first = images::decode(&png).context("the video cannot be read: no frame in it")?;
    let out = media_tool("ffprobe")
        .args(OUTSIDE)
        .args(["-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries", "stream=nb_read_packets,avg_frame_rate,r_frame_rate", "-of", "json"])
        .arg(&src)
        .output()
        .await
        .map_err(|e| anyhow!("ffprobe: {e}"))?;
    let v: Value = serde_json::from_slice(&out.stdout).unwrap_or(Value::Null);
    let st = &v["streams"][0];
    let rate = |k: &str| {
        let (a, b) = st[k].as_str()?.split_once('/')?;
        let r = a.parse::<f64>().ok()? / b.parse::<f64>().ok()?;
        (r.is_finite() && r > 0.0 && r <= 1000.0).then_some(r)
    };
    let frames = st["nb_read_packets"].as_str().and_then(|n| n.parse().ok()).unwrap_or(0).max(1);
    Ok(Clip { src, w: first.width(), h: first.height(), frames, fps: rate("avg_frame_rate").or(rate("r_frame_rate")).unwrap_or(24.0) })
}

// ------------------------------------------------------------------ to the engine and back

/// What a part holds at most, and how many wait to be read.
const PART: u64 = 32 << 20;
const WAITING: u64 = 3;

fn part(base: &Path, k: u64) -> PathBuf {
    let mut p = base.as_os_str().to_owned();
    p.push(format!(".{k}"));
    p.into()
}

/// Runs `cmd` on the frames of a video. `mask`: a video of masks beside it (white: what is meant), frame for frame: RGBA to the engine. `more`: what else its
/// "video" says.
pub async fn run(ctx: &Ctx<'_>, mut cmd: Value, c: &Clip, mask: Option<&Path>, more: Value) -> Result<Value> {
    let (base, one) = (ctx.file("frames"), u64::from(c.w) * u64::from(c.h) * if mask.is_some() { 4 } else { 3 });
    let chunk = (PART / one).clamp(1, 64);
    cmd["video"] = json!({"path": base, "w": c.w, "h": c.h, "frames": c.frames, "chunk": chunk, "mask": mask.is_some()});
    if let (Some(v), Value::Object(m)) = (cmd["video"].as_object_mut(), more) {
        v.extend(m);
    }
    let mask = mask.map(|m| (m.to_owned(), c.w, c.h));
    let sender = tokio::spawn(send(c.src.clone(), mask, base.clone(), one as usize, chunk as usize));
    // (what stops the job stops the frames too)
    struct Stop(tokio::task::AbortHandle);
    impl Drop for Stop {
        fn drop(&mut self) {
            self.0.abort();
        }
    }
    let _stop = Stop(sender.abort_handle());
    let done = ctx.engine(cmd).await;
    match done {
        Ok(v) => {
            sender.await.map_err(|e| anyhow!("{e}"))??;
            Ok(v)
        }
        // (a video that cannot be read is the reason, not that its frames did not come)
        Err(e) => match if sender.is_finished() { sender.await.ok() } else { None } {
            Some(Err(why)) if e.to_string() != "cancelled" => Err(why),
            _ => Err(e),
        },
    }
}

/// ffmpeg's frames into parts; the last thing written is `base`.end.
async fn send(src: PathBuf, mask: Option<(PathBuf, u32, u32)>, base: PathBuf, one: usize, chunk: usize) -> Result<()> {
    let r = parts(&src, mask, &base, one, chunk).await;
    let mut end = base.as_os_str().to_owned();
    end.push(".end");
    tokio::fs::write(end, b"").await?;
    r
}

async fn parts(src: &Path, mask: Option<(PathBuf, u32, u32)>, base: &Path, one: usize, chunk: usize) -> Result<()> {
    let mut c = media_tool("ffmpeg");
    c.args(["-v", "error", "-nostdin"]).args(OUTSIDE).arg("-i").arg(src);
    if let Some((mask, w, h)) = mask {
        // (both on one clock: the n-th mask goes with the n-th frame, the last one with those that are left)
        let clock = "settb=1/1000,setpts=N*40";
        c.args(OUTSIDE).arg("-i").arg(mask).args(["-filter_complex", &format!("[0:v]{clock},format=rgba[v];[1:v]{clock},scale={w}:{h}:flags=bilinear,format=gray[m];[v][m]alphamerge,format=rgba[o]")]);
        c.args(["-map", "[o]", "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgba", "pipe:1"]);
    } else {
        // (numbered on, so that no frame is doubled or left out for the rate's sake)
        c.args(["-an", "-vf", "setpts=N/FRAME_RATE/TB", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]);
    }
    let mut child = c
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .map_err(|e| anyhow!("ffmpeg: {e}"))?;
    let (mut out, mut err) = (child.stdout.take().context("ffmpeg")?, child.stderr.take().context("ffmpeg")?);
    let said = tokio::spawn(async move {
        let mut s = Vec::new();
        let _ = (&mut err).take(4096).read_to_end(&mut s).await;
        let _ = tokio::io::copy(&mut err, &mut tokio::io::sink()).await;
        String::from_utf8_lossy(&s).trim().to_owned()
    });
    let mut k = 0u64;
    let mut buf = vec![0u8; one * chunk];
    let mut whole = true;
    loop {
        let mut n = 0;
        while n < buf.len() {
            match out.read(&mut buf[n..]).await? {
                0 => break,
                m => n += m,
            }
        }
        whole &= n % one == 0;
        let n = n / one * one;
        if n == 0 {
            break;
        }
        while k >= WAITING && tokio::fs::try_exists(part(base, k - WAITING)).await.unwrap_or(false) {
            tokio::time::sleep(Duration::from_millis(3)).await;
        }
        let (tmp, to) = (part(base, k).with_extension(format!("{k}.tmp")), part(base, k));
        tokio::fs::write(&tmp, &buf[..n]).await.context("writing the video's frames (is /dev/shm full?)")?;
        tokio::fs::rename(&tmp, &to).await?;
        k += 1;
        if n < buf.len() {
            break;
        }
    }
    let status = child.wait().await?;
    let said = said.await.unwrap_or_default();
    if !status.success() || k == 0 || !whole {
        bail!("the video cannot be read: {}", if said.is_empty() { "no whole frame in it" } else { first_line(&said) });
    }
    Ok(())
}

// ------------------------------------------------------------------ videos made here

/// A video being made of raw frames, H.264 in an MP4.
pub struct Film {
    child: tokio::process::Child,
    dst: PathBuf,
    mime: &'static str,
    size: (u32, u32),
    fps: f64,
    frames: u64,
}

impl Film {
    /// `format`: of the frames, ffmpeg's name for it. `over`: a video they are laid over.
    pub fn new(ctx: &Ctx<'_>, format: &str, (w, h): (u32, u32), fps: f64, over: Option<&Path>) -> Result<Self> {
        let dst = ctx.file("made.mp4");
        let size = ((w / 2).max(1) * 2, (h / 2).max(1) * 2);
        let mut c = media_tool("ffmpeg");
        c.args(["-v", "error", "-nostats", "-y"]);
        if let Some(p) = over {
            c.args(OUTSIDE).arg("-i").arg(p);
        }
        c.args(["-f", "rawvideo", "-pix_fmt", format, "-s", &format!("{w}x{h}"), "-r", &format!("{fps:.6}"), "-i", "pipe:0", "-an"]);
        let fit = if size == (w, h) { String::new() } else { format!(",crop={}:{}:0:0", size.0, size.1) };
        if over.is_some() {
            c.args(["-filter_complex", &format!("[0:v]setpts=N/({fps:.6}*TB)[a];[1:v]setpts=N/({fps:.6}*TB)[b];[a][b]overlay=shortest=1:format=auto{fit}")]);
        } else {
            c.args(["-vf", &format!("null{fit}")]);
        }
        c.args(["-r", &format!("{fps:.6}"), "-c:v", "libx264", "-preset", "medium", "-crf", "14", "-pix_fmt", "yuv420p", "-movflags", "+faststart"]).arg(&dst);
        let child = c.stdin(Stdio::piped()).stdout(Stdio::null()).stderr(Stdio::piped()).kill_on_drop(true).spawn().map_err(|e| anyhow!("ffmpeg: {e}"))?;
        Ok(Self { child, dst, mime: "video/mp4", size, fps, frames: 0 })
    }

    pub async fn put(&mut self, frame: &[u8]) -> Result<()> {
        self.frames += 1;
        // (one that ffmpeg no longer takes: finish() says why)
        if let Some(i) = self.child.stdin.as_mut() {
            if i.write_all(frame).await.is_err() {
                self.child.stdin = None;
            }
        }
        Ok(())
    }

    pub async fn finish(mut self) -> Result<Output> {
        drop(self.child.stdin.take());
        let out = self.child.wait_with_output().await?;
        if !out.status.success() {
            bail!("ffmpeg: {}", first_line(String::from_utf8_lossy(&out.stderr).trim()));
        }
        let params = json!({"video": true, "width": self.size.0, "height": self.size.1, "frames": self.frames, "fps": self.fps, "seconds": self.frames as f64 / self.fps});
        Ok(Output { bytes: tokio::fs::read(&self.dst).await?, mime: self.mime, width: self.size.0, height: self.size.1, seed: 0, timings: json!({}), params })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parts_have_their_numbers() {
        assert_eq!(part(Path::new("/a/frames"), 12), Path::new("/a/frames.12"));
    }
}
