//! What ffmpeg is given of files that come from outside, and what it may give back: a file that names others (a playlist) is not followed, and a small one that
//! unpacks into hours is read as it comes, not into memory.

use crate::jobs::media_tool;
use crate::pcm;
use anyhow::{anyhow, bail, Result};
use std::ffi::OsStr;
use std::path::Path;
use std::process::Stdio;
use tokio::io::AsyncReadExt;

/// In front of every `-i` (ffprobe: the file) of a file from outside: files that hold what they show and sound. (HLS, DASH and concat lists name other files
/// and addresses.) And no frames over 8192 x 8192: a video of 750 kB with frames of 16000 x 16000 took ffmpeg 8.8 GB.
pub const OUTSIDE: [&str; 6] = ["-max_pixels", "67108864", "-protocol_whitelist", "file", "-format_whitelist", FORMATS];
const FORMATS: &str = "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi,mpegts,mpeg,mpegvideo,h264,hevc,av1,obu,m4v,vc1,ivf,flv,live_flv,asf,ogg,gif,apng,png_pipe,jpeg_pipe,webp_pipe,wav,w64,mp3,aac,ac3,eac3,dts,flac,aiff,au,caf,amr,amrnb,amrwb,\
ape,wv,tta,tak,mpc,mpc8,dsf,iff,voc,rm,mxf,gxf,dv,wtv,nut,yuv4mpegpipe";

/// [`OUTSIDE`] put in front of the first input of a line of arguments, unless that says what its input is (raw frames of our own).
pub fn guarded<'a>(args: &[&'a OsStr]) -> Vec<&'a OsStr> {
    let at = args.iter().position(|a| *a == "-i").unwrap_or(args.len());
    if at == args.len() || args[..at].iter().any(|a| *a == "-f") {
        return args.to_vec();
    }
    args[..at].iter().copied().chain(OUTSIDE.iter().map(|a| OsStr::new(*a))).chain(args[at..].iter().copied()).collect()
}

/// What ffmpeg says first, without its part's name and address (`[matroska,webm @ 0x…]`): the lines after it follow from that.
pub(crate) fn first_line(e: &str) -> &str {
    // (ffmpeg's word for what [`OUTSIDE`] leaves out, with the whole list behind it)
    if e.contains("not on whitelist") {
        return "its format is not one that is taken";
    }
    let l = e.lines().next().unwrap_or("");
    l.split_once("] ").filter(|(part, _)| part.contains(" @ 0x")).map_or(l, |(_, said)| said)
}

/// Where the samples begin in a WAV that ffmpeg writes into a pipe, its channels, its rate (None: more of it is needed).
pub(crate) fn head(b: &[u8]) -> Option<(usize, usize, u32)> {
    let u32_at = |i: usize| Some(u32::from_le_bytes(b.get(i..i + 4)?.try_into().ok()?));
    let (mut i, mut form) = (12, (0, 0));
    loop {
        let (id, n) = (b.get(i..i + 4)?, u32_at(i + 4)? as usize);
        i += 8;
        match id {
            b"fmt " => form = (u16::from_le_bytes(b.get(i + 2..i + 4)?.try_into().ok()?) as usize, u32_at(i + 4)?),
            b"data" => return Some((i, form.0, form.1)),
            _ => {}
        }
        i = i.checked_add(n + n % 2)?;
    }
}

/// How long a sound file is.
pub async fn seconds(src: &Path, what: &str) -> Result<f64> {
    let (mut n, mut rate) = (0usize, 1);
    sound(src, what, 3600, |b, ch, hz| {
        (n, rate) = (n + b.len() / ch.max(1), hz);
        Ok(())
    })
    .await?;
    if n == 0 {
        bail!("{what} is empty");
    }
    Ok(n as f64 / f64::from(rate.max(1)))
}

/// A sound file's samples as they are decoded: `take` gets blocks of whole frames (a value of each channel in turn), the channels, the rate. `most` seconds and
/// one more at the most.
pub async fn sound(src: &Path, what: &str, most: usize, mut take: impl FnMut(&[f32], usize, u32) -> Result<()>) -> Result<()> {
    let limit = (most + 1).to_string();
    let mut child = media_tool("ffmpeg")
        .args(["-v", "error", "-nostdin"])
        .args(OUTSIDE)
        .arg("-i")
        .arg(src)
        .args(["-vn", "-t", &limit, "-c:a", "pcm_f32le", "-f", "wav", "pipe:1"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| anyhow!("ffmpeg: {e}"))?;
    let (Some(mut out), Some(mut err)) = (child.stdout.take(), child.stderr.take()) else { bail!("ffmpeg") };
    // (read along: one that has a lot to complain about would wait for it)
    let said = tokio::spawn(async move {
        let mut s = Vec::new();
        let _ = (&mut err).take(4096).read_to_end(&mut s).await;
        let _ = tokio::io::copy(&mut err, &mut tokio::io::sink()).await;
        String::from_utf8_lossy(&s).trim().to_owned()
    });
    let (mut buf, mut form) = (Vec::with_capacity(1 << 20), None);
    loop {
        let n = (&mut out).take(1 << 19).read_buf(&mut buf).await?;
        if form.is_none() {
            if let Some((at, ch, rate)) = head(&buf) {
                if ch == 0 || !pcm::RATES.contains(&rate) {
                    bail!("{what} has {ch} channels at {rate} Hz: that is no sound");
                }
                buf.drain(..at);
                form = Some((ch, rate));
            } else if buf.len() > 1 << 20 {
                bail!("{what} cannot be read");
            }
        }
        if let Some((ch, rate)) = form {
            let whole = buf.len() / (4 * ch) * (4 * ch);
            if whole > 0 {
                take(&pcm::floats(&buf[..whole]), ch, rate)?;
                buf.drain(..whole);
            }
        }
        if n == 0 {
            break;
        }
    }
    let status = child.wait().await?;
    let said = said.await.unwrap_or_default();
    if !status.success() || form.is_none() {
        bail!("{what} cannot be read: {}", if said.is_empty() { "there is no sound in it" } else { first_line(&said) });
    }
    Ok(())
}

/// The mean of a sound's channels, at its own rate or (`to`) at another, resampled as it comes; `most` seconds, or an error. -> (samples, rate)
pub async fn mono(src: &Path, what: &str, most: usize, to: Option<u32>) -> Result<(Vec<f32>, u32)> {
    let (mut x, mut read, mut at, mut flow) = (Vec::new(), 0usize, 0, None);
    sound(src, what, most, |b, ch, rate| {
        read += b.len() / ch;
        at = rate;
        if read > most * rate as usize {
            bail!("{what} is longer than {most} seconds");
        }
        let m = b.chunks_exact(ch).map(|f| f.iter().sum::<f32>() / ch as f32);
        match to {
            Some(to) => x.extend(flow.get_or_insert_with(|| pcm::Stream::new(rate, to)).push(&m.collect::<Vec<_>>(), false)),
            None => x.extend(m),
        }
        Ok(())
    })
    .await?;
    if let Some(f) = &mut flow {
        x.extend(f.push(&[], true));
    }
    Ok((x, to.unwrap_or(at)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ffmpeg_is_quoted_in_one_line() {
        assert_eq!(first_line("ffmpeg: [matroska,webm @ 0x6138bbfe5f00] File ended prematurely\n[vf#0:0 @ 0x61] Cannot determine"), "File ended prematurely");
        assert_eq!(first_line("ffmpeg: No such file or directory (os error 2)"), "ffmpeg: No such file or directory (os error 2)");
        assert_eq!(first_line(""), "");
    }

    #[test]
    fn files_from_outside_are_marked() {
        let g = |a: &[&str]| guarded(&a.iter().map(OsStr::new).collect::<Vec<_>>()).into_iter().map(|a| a.to_string_lossy().into_owned()).collect::<Vec<_>>();
        assert_eq!(g(&["-v", "error", "-i", "x", "-f", "wav", "pipe:1"])[..10], ["-v", "error", "-max_pixels", "67108864", "-protocol_whitelist", "file", "-format_whitelist", FORMATS, "-i", "x"]);
        assert_eq!(g(&["-f", "rawvideo", "-i", "x"]), ["-f", "rawvideo", "-i", "x"]);
        assert!(["hls", "dash", "concat", "image2", "sdp", "lavfi"].iter().all(|f| !FORMATS.split(',').any(|g| g == *f)));
    }

    /// A WAV of silence or a tone, written by ffmpeg (none here: nothing to try).
    async fn made(name: &str, from: &str, args: &[&str]) -> Option<std::path::PathBuf> {
        let to = std::env::temp_dir().join(format!("korat-media-{}-{name}", std::process::id()));
        let ok = media_tool("ffmpeg").args(["-v", "error", "-y", "-f", "lavfi", "-i", from]).args(args).arg(&to).status().await.ok()?;
        ok.success().then_some(to)
    }

    #[tokio::test]
    async fn a_sound_is_read_as_it_comes() {
        let Some(f) = made("a.wav", "sine=frequency=440:sample_rate=44100:duration=3", &["-ac", "2", "-c:a", "pcm_s16le"]).await else { return };
        let (whole, rate) = mono(&f, "it", 5, None).await.unwrap();
        assert_eq!((whole.len(), rate), (3 * 44100, 44100));
        let (at, r) = mono(&f, "it", 5, Some(16000)).await.unwrap();
        assert!(r == 16000 && at == pcm::resample(&whole, 44100, 16000), "in pieces as whole");
        assert!(mono(&f, "it", 2, None).await.unwrap_err().to_string().contains("longer than 2 seconds"));
        // a playlist is no sound, whatever it names
        let list = f.with_extension("in");
        std::fs::write(&list, format!("#EXTM3U\n#EXT-X-TARGETDURATION:3\n#EXTINF:3,\n{}\n#EXT-X-ENDLIST\n", f.display())).unwrap();
        assert!(mono(&list, "it", 5, None).await.is_err());
        std::fs::write(&list, format!("ffconcat version 1.0\nfile '{}'\n", f.file_name().unwrap().to_string_lossy())).unwrap();
        let e = mono(&list, "it", 5, None).await.unwrap_err().to_string();
        assert!(e.contains("format"), "{e}");
        let _ = (std::fs::remove_file(&f), std::fs::remove_file(&list));
    }
}
