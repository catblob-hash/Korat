//! The audio and video tools. Audio is read as float samples (a WAV here, anything else by ffmpeg; of several, all are brought up to the
//! highest sample rate), worked on here, and written as float WAV into the temp folder; videos are taken apart, cut, joined and made by
//! ffmpeg. What a video has to be written again for keeps its sound, and its size is made even, as the codecs take it.

mod dsp;
mod more;

use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::Stdio;

use image::RgbaImage;

use super::local::{Dirs, LocalOut, Nums, cyc, ffmpeg, image_out, images_at, num_of, str_of};
use super::defs::number_text;
use super::n_image::Mt;
use super::{Data, Do, Params};
use crate::imgops;

/// How far a sound's highest sample is from silence.
#[cfg(test)]
pub use dsp::peak as loudest;
#[cfg(test)]
pub use more::read;

/// Split Video's ways to take frames.
const PICKS: &[&str] = &["按间隔", "均匀", "随机"];
/// What a stretch of a video is told in.
const UNITS: &[&str] = &["秒", "帧"];
/// The codecs of video take even sizes alone.
const EVEN: &str = "pad=ceil(iw/2)*2:ceil(ih/2)*2";
const VIDEOS: [&str; 8] = ["视频1", "视频2", "视频3", "视频4", "视频5", "视频6", "视频7", "视频8"];

// ---------------------------------------------------------------- samples

/// Audio as ComfyUI's waveform: `ch` planes of float samples at `rate`.
#[derive(Clone, Debug, PartialEq)]
pub struct Pcm {
    pub rate: u32,
    pub ch: Vec<Vec<f32>>,
}

impl Pcm {
    pub fn len(&self) -> usize {
        self.ch.first().map(Vec::len).unwrap_or(0)
    }
}

pub(super) fn need_ffmpeg() -> Result<PathBuf, String> {
    ffmpeg().ok_or_else(|| if cfg!(feature = "phone") { "手机上没有 ffmpeg，处理不了这种音视频" } else { "要 ffmpeg 才能处理音视频：装上它（如 brew install ffmpeg）" }.into())
}

fn probe_bin(bin: &Path) -> PathBuf {
    bin.with_file_name(if cfg!(windows) { "ffprobe.exe" } else { "ffprobe" })
}

/// ffprobe's answer for one stream's entries (csv), or None.
fn probe(bin: &Path, file: &Path, stream: &str, entries: &str) -> Option<String> {
    let out = crate::proc::command(probe_bin(bin)).args(["-v", "error", "-select_streams", stream, "-show_entries", entries, "-of", "csv=p=0"]).arg(file).stdin(Stdio::null()).output().ok()?;
    let s = String::from_utf8_lossy(&out.stdout).trim().trim_end_matches(',').to_owned();
    (!s.is_empty()).then_some(s)
}

fn has_sound(bin: &Path, file: &Path) -> bool {
    probe(bin, file, "a:0", "stream=index").is_some()
}

/// The sample rate and channels of a file's first audio stream.
fn audio_info(bin: &Path, file: &Path) -> Result<(u32, usize), String> {
    let s = probe(bin, file, "a:0", "stream=sample_rate,channels").ok_or_else(|| format!("{} 里没有音频（要 ffprobe，和 ffmpeg 一起装的）", file.display()))?;
    let mut it = s.lines().next().unwrap_or("").split(',');
    let rate = it.next().and_then(|v| v.trim().parse().ok()).ok_or("读不出采样率")?;
    let ch = it.next().and_then(|v| v.trim().parse().ok()).ok_or("读不出声道数")?;
    Ok((rate, ch))
}

/// A file's audio as samples (at `rate` if given: ffmpeg resamples).
pub fn load_pcm(bin: &Path, file: &Path, rate: Option<u32>) -> Result<Pcm, String> {
    let (r0, ch) = audio_info(bin, file)?;
    let rate = rate.unwrap_or(r0);
    let mut c = crate::proc::command(bin);
    c.args(["-v", "error", "-nostdin"]).arg("-i").arg(file).args(["-vn", "-f", "f32le", "-acodec", "pcm_f32le", "-ar", &rate.to_string(), "-"]);
    let out = c.stdin(Stdio::null()).stderr(Stdio::piped()).output().map_err(|e| format!("ffmpeg：{e}"))?;
    if !out.status.success() {
        return Err(format!("ffmpeg 读不了 {}：{}", file.display(), String::from_utf8_lossy(&out.stderr).trim()));
    }
    let samples: Vec<f32> = out.stdout.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    let ch = ch.max(1);
    let n = samples.len() / ch;
    Ok(Pcm { rate, ch: (0..ch).map(|c| (0..n).map(|i| samples[i * ch + c]).collect()).collect() })
}

/// A video as MP4: its pictures as they are where they are H.264 (what every service reads), made that where not.
pub fn mp4_bytes(bin: &Path, file: &Path) -> Result<Vec<u8>, String> {
    let same = probe(bin, file, "v:0", "stream=codec_name,pix_fmt").is_some_and(|s| s.starts_with("h264,yuv420p"));
    let to = std::env::temp_dir().join(format!("korat-{}-{:016x}.mp4", std::process::id(), fastrand::u64(..)));
    let mut c = crate::proc::command(bin);
    c.args(["-v", "error", "-nostdin", "-y"]).arg("-i").arg(file).args(["-map", "0:v:0", "-map", "0:a:0?"]);
    c.args(if same { &["-c:v", "copy"][..] } else { &["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p"][..] });
    c.args(["-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart"]).arg(&to);
    let out = c.stdin(Stdio::null()).output().map_err(|e| format!("ffmpeg：{e}"));
    let bytes = std::fs::read(&to);
    let _ = std::fs::remove_file(&to);
    let out = out?;
    if !out.status.success() {
        return Err(format!("ffmpeg 读不了 {}：{}", file.display(), String::from_utf8_lossy(&out.stderr).trim()));
    }
    bytes.map_err(|e| e.to_string())
}

/// A float WAV of the samples.
pub fn wav_bytes(p: &Pcm) -> Vec<u8> {
    let (ch, n) = (p.ch.len().max(1) as u32, p.len() as u32);
    let data = n * ch * 4;
    let mut b = Vec::with_capacity(data as usize + 58);
    b.extend_from_slice(b"RIFF");
    b.extend_from_slice(&(50 + data).to_le_bytes());
    b.extend_from_slice(b"WAVEfmt ");
    b.extend_from_slice(&18u32.to_le_bytes());
    b.extend_from_slice(&3u16.to_le_bytes());
    b.extend_from_slice(&(ch as u16).to_le_bytes());
    b.extend_from_slice(&p.rate.to_le_bytes());
    b.extend_from_slice(&(p.rate * ch * 4).to_le_bytes());
    b.extend_from_slice(&((ch * 4) as u16).to_le_bytes());
    b.extend_from_slice(&32u16.to_le_bytes());
    b.extend_from_slice(&0u16.to_le_bytes());
    b.extend_from_slice(b"fact");
    b.extend_from_slice(&4u32.to_le_bytes());
    b.extend_from_slice(&n.to_le_bytes());
    b.extend_from_slice(b"data");
    b.extend_from_slice(&data.to_le_bytes());
    for i in 0..n as usize {
        for c in &p.ch {
            b.extend_from_slice(&c[i].to_le_bytes());
        }
    }
    b
}

pub(super) fn write_pcm(p: &Pcm, dirs: &Dirs) -> Result<(PathBuf, u64), String> {
    let bytes = wav_bytes(p);
    let path = crate::outputs::next_temp(&dirs.temp, "wav");
    std::fs::write(&path, &bytes).map_err(|e| format!("写不了 {}：{e}", path.display()))?;
    Ok((path, imgops::hash64(&bytes)))
}

/// A sound's samples, and a sound of samples: for plugins.
pub fn read_sound(file: &Path) -> Result<Pcm, String> {
    more::read(file)
}
pub fn keep_sound(rate: u32, ch: Vec<Vec<f32>>, dirs: &Dirs) -> Result<(PathBuf, u64), String> {
    write_pcm(&Pcm { rate, ch }, dirs)
}

/// Audio Equalizer's biquads (RBJ, as torchaudio's), the output clamped to ±1 after each.
pub fn biquad(x: &mut [f32], b: [f32; 3], a: [f32; 3]) {
    let (b0, b1, b2, a1, a2) = (b[0] / a[0], b[1] / a[0], b[2] / a[0], a[1] / a[0], a[2] / a[0]);
    let (mut x1, mut x2, mut y1, mut y2) = (0f32, 0f32, 0f32, 0f32);
    for v in x.iter_mut() {
        let x0 = *v;
        let y0 = b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
        (x2, x1, y2, y1) = (x1, x0, y1, y0);
        *v = y0.clamp(-1.0, 1.0);
    }
}

pub fn equalize(p: &mut Pcm, params: &Params) {
    let num = |k: &str| num_of(params, k) as f32;
    let sr = p.rate as f32;
    let coef = |f: f32, q: f32, gain: f32| {
        let w0 = 2.0 * std::f32::consts::PI * f / sr;
        (w0.cos(), w0.sin() / 2.0 / q, (gain / 40.0 * std::f32::consts::LN_10).exp())
    };
    let stages: Vec<([f32; 3], [f32; 3])> = [(num("low_gain_dB"), num("low_freq"), 0.707, 0), (num("mid_gain_dB"), num("mid_freq"), num("mid_q").max(0.01), 1), (num("high_gain_dB"), num("high_freq"), 0.707, 2)]
        .into_iter()
        .filter(|(g, ..)| *g != 0.0)
        .map(|(gain, f, q, kind)| {
            let (cw, alpha, a) = coef(f, q, gain);
            let (t1, t2, t3) = (2.0 * a.sqrt() * alpha, (a - 1.0) * cw, (a + 1.0) * cw);
            match kind {
                0 => ([a * ((a + 1.0) - t2 + t1), 2.0 * a * ((a - 1.0) - t3), a * ((a + 1.0) - t2 - t1)], [(a + 1.0) + t2 + t1, -2.0 * ((a - 1.0) + t3), (a + 1.0) + t2 - t1]),
                1 => ([1.0 + alpha * a, -2.0 * cw, 1.0 - alpha * a], [1.0 + alpha / a, -2.0 * cw, 1.0 - alpha / a]),
                _ => ([a * ((a + 1.0) + t2 + t1), -2.0 * a * ((a - 1.0) + t3), a * ((a + 1.0) + t2 - t1)], [(a + 1.0) - t2 + t1, 2.0 * ((a - 1.0) - t3), (a + 1.0) - t2 - t1]),
            }
        })
        .collect();
    for c in &mut p.ch {
        for (b, a) in &stages {
            biquad(c, *b, *a);
        }
    }
}

/// The samples of a stretch: from `start` seconds (negative: from the end), `duration` long (0: to the end).
pub fn trim_range(len: usize, rate: u32, start: f64, duration: f64) -> Result<(usize, usize), String> {
    let t = len as i64;
    let s0 = (start * rate as f64).round_ties_even() as i64;
    let sf = if start < 0.0 { t + s0 } else { s0 }.clamp(0, t);
    let ef = if duration <= 0.0 { t } else { (sf + (duration * rate as f64).round_ties_even() as i64).clamp(0, t) };
    if sf >= ef {
        return Err(past(len as f64 / f64::from(rate.max(1))));
    }
    Ok((sf as usize, ef as usize))
}

/// A start behind the end of what is `long` seconds.
fn past(long: f64) -> String {
    format!("开始超过了结尾：总共只有 {} 秒", number_text((long * 1000.0).round() / 1000.0))
}

/// Sounds one after another, at the highest rate among them and as many channels as the one with the most.
fn one_after_another(all: Vec<Pcm>) -> Pcm {
    let rate = all.iter().map(|p| p.rate).max().unwrap_or(44100);
    let wide = all.iter().map(|p| p.ch.len()).max().unwrap_or(1).max(1);
    let mut out = Pcm { rate, ch: vec![Vec::new(); wide] };
    for p in all.iter().filter(|p| p.len() > 0).map(|p| dsp::resample(p, rate)) {
        // (a mono one is on both sides)
        out.ch.iter_mut().enumerate().for_each(|(c, to)| to.extend_from_slice(&p.ch[c.min(p.ch.len() - 1)]));
    }
    out
}

// ---------------------------------------------------------------- run

fn audios(ins: &[Option<Data>], i: usize, what: &str) -> Result<Vec<(PathBuf, u64)>, String> {
    match ins.get(i) {
        Some(Some(Data::Audio(v) | Data::Video(v))) if !v.is_empty() => Ok(v.clone()),
        _ => Err(format!("少{what}")),
    }
}

pub(super) fn videos(ins: &[Option<Data>], i: usize, what: &str) -> Result<Vec<(PathBuf, u64)>, String> {
    match ins.get(i) {
        Some(Some(Data::Video(v))) if !v.is_empty() => Ok(v.clone()),
        _ => Err(format!("少{what}")),
    }
}

fn out(outs: Vec<Option<Data>>) -> Result<LocalOut, String> {
    Ok(LocalOut { outs, shown: Vec::new(), texts: Vec::new() })
}

pub fn run(op: Do, nums: &Nums, ins: &[Option<Data>], dirs: &Dirs) -> Result<LocalOut, String> {
    run_op(op, nums, ins, dirs)
}

fn run_op(op: Do, nums: &Nums, ins: &[Option<Data>], dirs: &Dirs) -> Result<LocalOut, String> {
    let p0 = nums.params(0);
    // (one audio in, one out, item by item)
    let each_audio = |f: &dyn Fn(Pcm, &Params) -> Result<Pcm, String>| -> Result<LocalOut, String> {
        let a = audios(ins, 0, "音频")?;
        let v = (0..a.len().max(nums.len())).map(|k| write_pcm(&f(more::read(&cyc(&a, k).0)?, &nums.params(k))?, dirs)).collect::<Result<Vec<_>, _>>()?;
        out(vec![Some(Data::Audio(v))])
    };
    // (one video in, one out)
    let each_video = |f: &dyn Fn(&Path, &Path, &Params) -> Result<(PathBuf, u64), String>| -> Result<LocalOut, String> {
        let v = videos(ins, 0, "视频")?;
        let bin = need_ffmpeg()?;
        let made = (0..v.len().max(nums.len())).map(|k| f(&bin, &cyc(&v, k).0, &nums.params(k))).collect::<Result<Vec<_>, _>>()?;
        out(vec![Some(Data::Video(made))])
    };
    match op {
        Do::TrimAudio => each_audio(&|a, p| {
            if a.len() == 0 {
                return Ok(a);
            }
            let (sf, ef) = trim_range(a.len(), a.rate, num_of(p, "start_index"), num_of(p, "duration"))?;
            Ok(Pcm { rate: a.rate, ch: a.ch.iter().map(|c| c[sf..ef].to_vec()).collect() })
        }),
        Do::AudioConcat => {
            let all = (0..more::TRACKS.len()).filter_map(|i| audios(ins, i, "").ok()).flatten().map(|(p, _)| more::read(&p)).collect::<Result<Vec<_>, _>>()?;
            if all.is_empty() {
                return Err("少音频".into());
            }
            out(vec![Some(Data::Audio(vec![write_pcm(&one_after_another(all), dirs)?]))])
        }
        Do::SplitAudio => {
            let (mut l, mut r) = (Vec::new(), Vec::new());
            for (path, _) in &audios(ins, 0, "音频")? {
                // (of a mono one both sides are it; of surround sound the two in front)
                let pcm = more::read(path)?;
                let side = |c: usize| Pcm { rate: pcm.rate, ch: vec![pcm.ch[c.min(pcm.ch.len() - 1)].clone()] };
                l.push(write_pcm(&side(0), dirs)?);
                r.push(write_pcm(&side(1), dirs)?);
            }
            out(vec![Some(Data::Audio(l)), Some(Data::Audio(r))])
        }
        Do::JoinAudio => {
            let (a, b) = (audios(ins, 0, "左声道")?, audios(ins, 1, "右声道")?);
            let v = (0..a.len().max(b.len()))
                .map(|k| {
                    let (l, r) = (more::read(&cyc(&a, k).0)?, more::read(&cyc(&b, k).0)?);
                    let rate = l.rate.max(r.rate);
                    let side = |p: Pcm| dsp::resample(&Pcm { rate: p.rate, ch: vec![dsp::mono(&p)] }, rate).ch.remove(0);
                    let (mut l, mut r) = (side(l), side(r));
                    let n = l.len().min(r.len());
                    l.truncate(n);
                    r.truncate(n);
                    write_pcm(&Pcm { rate, ch: vec![l, r] }, dirs)
                })
                .collect::<Result<Vec<_>, _>>()?;
            out(vec![Some(Data::Audio(v))])
        }
        Do::EmptyAudio => {
            let v = (0..nums.len().max(1))
                .map(|k| {
                    let p = nums.params(k);
                    let rate = num_of(&p, "sample_rate").max(1.0) as u32;
                    let n = (num_of(&p, "duration") * rate as f64).round_ties_even().max(0.0) as usize;
                    write_pcm(&Pcm { rate, ch: vec![vec![0.0; n]; if str_of(&p, "channels") == more::CHANNELS[1] { 1 } else { 2 }] }, dirs)
                })
                .collect::<Result<Vec<_>, _>>()?;
            out(vec![Some(Data::Audio(v))])
        }
        Do::Equalizer => each_audio(&|mut a, p| {
            equalize(&mut a, p);
            Ok(a)
        }),
        Do::CreateVideo => {
            let imgs = images_at(ins, 0).filter(|v| !v.is_empty()).ok_or("少图")?;
            let audio = match ins.get(1) {
                Some(Some(Data::Audio(v) | Data::Video(v))) if !v.is_empty() => Some(v[0].0.clone()),
                _ => None,
            };
            let made = create_video(&need_ffmpeg()?, &imgs, num_of(&p0, "fps").max(0.01), audio.as_deref(), &str_of(&p0, "codec"), dirs)?;
            out(vec![Some(Data::Video(vec![made]))])
        }
        Do::VideoTrim => each_video(&|bin, path, p| {
            if str_of(p, "unit") == UNITS[1] {
                let total = frame_total(bin, path).ok_or("数不出视频有几帧（要 ffprobe）")?;
                let (start, long) = (num_of(p, "start_frame") as i64, num_of(p, "frames").max(0.0) as usize);
                // (one behind the end is the last)
                let from = if start < 0 { (total as i64 + start).max(0) as usize } else { start as usize }.min(total.saturating_sub(1));
                return cut_frames(bin, path, from, if long == 0 { total } else { (from + long).min(total) }, dirs);
            }
            let (mut start, long) = (num_of(p, "start"), num_of(p, "duration"));
            if start != 0.0 {
                let total = duration(bin, path).ok_or("读不出视频多长（要 ffprobe）")?;
                start = if start < 0.0 { (total + start).max(0.0) } else { start };
                if start >= total {
                    return Err(past(total));
                }
            }
            let mut args: Vec<String> = vec!["-ss".into(), format!("{start}")];
            if long > 0.0 {
                args.extend(["-t".into(), format!("{long}")]);
            }
            transcode(bin, &[path.to_path_buf()], &[], &args, "mp4", dirs)
        }),
        Do::ConcatVideo => {
            let all: Vec<PathBuf> = (0..VIDEOS.len()).filter_map(|i| videos(ins, i, "").ok()).flatten().map(|(p, _)| p).collect();
            if all.is_empty() {
                return Err("少视频".into());
            }
            out(vec![Some(Data::Video(vec![concat_videos(&need_ffmpeg()?, &all, dirs)?]))])
        }
        _ => more::run(op, nums, ins, dirs),
    }
}

/// Split Video: the pictures, the sound and the frame rate of the pictures. What nobody takes (`wired`: which outputs have a wire) is not
/// made: a film's pictures are not read for its sound.
pub(super) fn split_video(nums: &Nums, ins: &[Option<Data>], wired: Option<u64>, dirs: &Dirs) -> Result<LocalOut, String> {
    let v = videos(ins, 0, "视频")?;
    let bin = need_ffmpeg()?;
    let wants = |k: u64| wired.is_none_or(|w| w == 0 || w >> k & 1 == 1);
    let (mut frames, mut audio, mut rates) = (Vec::new(), Vec::new(), Vec::new());
    for k in 0..v.len().max(nums.len()) {
        let (p, path) = (nums.params(k), &cyc(&v, k).0);
        let rate = match frame_rate(&bin, path) {
            Some(r) => r,
            None if wants(0) || wants(2) => return Err(format!("读不出 {} 的帧率（要 ffprobe）", path.display())),
            None => 0.0,
        };
        let (way, every) = (str_of(&p, "pick"), num_of(&p, "every").max(1.0) as usize);
        let count = || frame_total(&bin, path).filter(|n| *n > 0).ok_or("数不出视频有几帧（要 ffprobe）");
        let picked = if way == PICKS[1] || way == PICKS[2] {
            let total = count()?;
            let idx = sample_indices(total, num_of(&p, "count").max(1.0) as usize, way == PICKS[2], num_of(&p, "seed").max(0.0) as u64);
            rates.push(rate * idx.len() as f64 / total as f64);
            Taken::These(idx)
        } else {
            rates.push(rate / every as f64);
            let start = num_of(&p, "start") as i64;
            let start = if start < 0 { (count()? as i64 + start).max(0) as usize } else { start as usize };
            Taken::Every { start, every, most: num_of(&p, "most").max(0.0) as usize }
        };
        if wants(0) {
            room_for(&picked, &bin, path)?;
            frames.extend(take_frames(&bin, path, &picked)?);
        }
        if wants(1) && has_sound(&bin, path) {
            audio.push(write_pcm(&load_pcm(&bin, path, None)?, dirs)?);
        }
    }
    out(vec![wants(0).then(|| image_out(frames)).flatten(), (!audio.is_empty()).then_some(Data::Audio(audio)), Some(Data::Number(rates))])
}

// ---------------------------------------------------------------- video

pub(super) fn run_ffmpeg(mut c: std::process::Command, what: &str) -> Result<(), String> {
    let res = c.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::piped()).output().map_err(|e| format!("ffmpeg：{e}"))?;
    if !res.status.success() {
        return Err(failed(what, &res.stderr));
    }
    Ok(())
}

/// What ffmpeg could not do, with the last it said.
fn failed(what: &str, said: &[u8]) -> String {
    let said = String::from_utf8_lossy(said);
    let last = said.lines().rev().find(|l| !l.trim().is_empty()).unwrap_or("").trim().to_owned();
    format!("ffmpeg 没能{what}：{last}")
}

/// A made video: where, a hash of what it is.
pub(super) fn made(path: PathBuf) -> Result<(PathBuf, u64), String> {
    let bytes = std::fs::read(&path).map_err(|e| format!("读不了 {}：{e}", path.display()))?;
    Ok((path, imgops::hash64(&bytes)))
}

fn encoder_args(codec: &str, crf: f64) -> Vec<String> {
    let crf = format!("{}", crf.round() as i64);
    let v: Vec<&str> = match codec {
        "av1" => vec!["-c:v", "libsvtav1", "-crf", &crf, "-pix_fmt", "yuv420p10le"],
        "vp9" => vec!["-c:v", "libvpx-vp9", "-crf", &crf, "-b:v", "0", "-pix_fmt", "yuv420p"],
        "prores" => vec!["-c:v", "prores_ks", "-profile:v", "3", "-pix_fmt", "yuv422p10le"],
        _ => vec!["-c:v", "libx264", "-crf", &crf, "-pix_fmt", "yuv420p"],
    };
    v.into_iter().map(str::to_owned).collect()
}

/// A sound track as a container takes it.
fn sound_track(container: &str) -> Vec<String> {
    let v: &[&str] = match container {
        "webm" => &["-c:a", "libopus", "-b:a", "192k"],
        "mov" => &["-c:a", "pcm_s16le"],
        _ => &["-c:a", "aac", "-b:a", "256k"],
    };
    v.iter().map(|x| (*x).to_owned()).collect()
}

/// Re-encodes `inputs` (`pre`: before the output's codec, e.g. a filter, without one its size is made even; `seek`: before the input) into a
/// temp file.
pub(super) fn transcode(bin: &Path, inputs: &[PathBuf], pre: &[String], seek: &[String], ext: &str, dirs: &Dirs) -> Result<(PathBuf, u64), String> {
    let to = crate::outputs::next_temp(&dirs.temp, ext);
    let mut c = crate::proc::command(bin);
    c.args(["-v", "error", "-nostdin", "-y"]);
    for i in inputs {
        c.args(seek).arg("-i").arg(i);
    }
    if !pre.iter().any(|a| a == "-vf" || a == "-filter_complex") {
        c.args(["-vf", EVEN]);
    }
    c.args(pre).args(encoder_args("h264", 18.0)).args(sound_track(ext)).arg(&to);
    run_ffmpeg(c, "处理视频")?;
    made(to)
}

/// A video of pictures: the size of the first, the others scaled to cover it.
fn create_video(bin: &Path, imgs: &[RgbaImage], fps: f64, audio: Option<&Path>, codec: &str, dirs: &Dirs) -> Result<(PathBuf, u64), String> {
    let (w, h) = imgs[0].dimensions();
    av1_fits(codec, w, h)?;
    let ext = match codec {
        "prores" => "mov",
        "vp9" => "webm",
        _ => "mp4",
    };
    let to = crate::outputs::next_temp(&dirs.temp, ext);
    let mut c = crate::proc::command(bin);
    c.args(raw_input((w, h), fps));
    if let Some(a) = audio {
        c.arg("-i").arg(a).args(["-map", "0:v", "-map", "1:a"]).args(sound_track(ext));
    }
    c.args(["-vf", EVEN]).args(encoder_args(codec, if codec == "av1" { 24.0 } else { 18.0 })).arg(&to);
    run_fed(c, "合成视频", imgs.len(), &|i| if imgs[i].dimensions() == (w, h) { imgs[i].clone() } else { crate::ops::scale(&imgs[i], crate::ops::method("bilinear"), w, h, true) })?;
    made(to)
}

/// ffmpeg's arguments for pictures of one size that are written into it.
pub(super) fn raw_input((w, h): (u32, u32), fps: f64) -> Vec<String> {
    ["-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", &format!("{w}x{h}"), "-framerate", &format!("{fps}"), "-i", "-"].map(str::to_owned).to_vec()
}

/// Runs ffmpeg with `count` pictures written into it, each made as it takes it (none is kept).
pub(super) fn run_fed(mut c: std::process::Command, what: &str, count: usize, frame: &dyn Fn(usize) -> RgbaImage) -> Result<(), String> {
    let mut child = c.stdin(Stdio::piped()).stdout(Stdio::null()).stderr(Stdio::piped()).spawn().map_err(|e| format!("ffmpeg：{e}"))?;
    // (it stops reading once something is wrong: what it says then is the error)
    if let Some(mut pipe) = child.stdin.take() {
        for i in 0..count {
            if pipe.write_all(frame(i).as_raw()).is_err() {
                break;
            }
        }
    }
    let res = child.wait_with_output().map_err(|e| format!("ffmpeg：{e}"))?;
    if !res.status.success() {
        return Err(failed(what, &res.stderr));
    }
    Ok(())
}

/// A film of `count` pictures of one size, each made as ffmpeg takes it (none is kept).
pub(super) fn film(bin: &Path, (w, h): (u32, u32), fps: f64, count: usize, dirs: &Dirs, frame: &dyn Fn(usize) -> RgbaImage) -> Result<(PathBuf, u64), String> {
    let to = crate::outputs::next_temp(&dirs.temp, "mp4");
    let mut c = crate::proc::command(bin);
    c.args(film_args((w, h), fps)).arg(&to);
    run_fed(c, "合成视频", count, frame)?;
    made(to)
}

fn film_args(size: (u32, u32), fps: f64) -> Vec<String> {
    let mut v = raw_input(size, fps);
    v.extend(["-vf", EVEN].map(str::to_owned));
    v.extend(encoder_args("h264", 18.0));
    v
}

/// SVT-AV1 takes no picture under 64 × 64.
fn av1_fits(codec: &str, w: u32, h: u32) -> Result<(), String> {
    if codec == "av1" && (w < 64 || h < 64) {
        return Err(format!("AV1 要至少 64 × 64 的画面，这是 {w} × {h}"));
    }
    Ok(())
}

fn frame_rate(bin: &Path, file: &Path) -> Option<f64> {
    // (the mean where it is known, else what it says of itself)
    ["stream=avg_frame_rate", "stream=r_frame_rate"].into_iter().find_map(|e| {
        let s = probe(bin, file, "v:0", e)?;
        let (n, d) = s.lines().next()?.trim_end_matches(',').split_once('/')?;
        let (n, d): (f64, f64) = (n.trim().parse().ok()?, d.trim().parse().ok()?);
        (n > 0.0 && d > 0.0).then(|| n / d)
    })
}

fn duration(bin: &Path, file: &Path) -> Option<f64> {
    let out = crate::proc::command(probe_bin(bin)).args(["-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0"]).arg(file).stdin(Stdio::null()).output().ok()?;
    String::from_utf8_lossy(&out.stdout).trim().parse().ok()
}

fn frame_total(bin: &Path, file: &Path) -> Option<usize> {
    let out = crate::proc::command(probe_bin(bin)).args(["-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0"]).arg(file).stdin(Stdio::null()).output().ok()?;
    String::from_utf8_lossy(&out.stdout).lines().next()?.trim().trim_end_matches(',').parse().ok()
}

fn size_of(bin: &Path, file: &Path) -> Option<(u32, u32)> {
    let s = probe(bin, file, "v:0", "stream=width,height")?;
    let mut it = s.lines().next()?.split(',');
    Some((it.next()?.trim().parse().ok()?, it.next()?.trim().parse().ok()?))
}

/// Which frames of a video.
#[derive(Clone, Debug, PartialEq)]
enum Taken {
    /// One of every so many from one on, `most` of them (0: all).
    Every { start: usize, every: usize, most: usize },
    These(Vec<usize>),
}

/// The filter and the options that take them, a run of ffmpeg each (a line of arguments holds a thousand numbers with ease).
fn taking(t: &Taken) -> Vec<Vec<String>> {
    let v = match t {
        Taken::Every { start: 0, every: 1, most } => vec![(None, *most)],
        Taken::Every { start, every, most } => vec![(Some(format!("select='gte(n,{start})*not(mod(n-{start},{every}))'")), *most)],
        Taken::These(idx) => idx.chunks(1000).map(|c| (Some(format!("select='{}'", c.iter().map(|i| format!("eq(n,{i})")).collect::<Vec<_>>().join("+"))), c.len())).collect(),
    };
    v.into_iter()
        .map(|(filter, most)| {
            let mut a: Vec<String> = filter.map(|f| vec!["-vf".into(), f]).unwrap_or_default();
            if most > 0 {
                a.extend(["-frames:v".into(), most.to_string()]);
            }
            a
        })
        .collect()
}

/// The pictures come over a pipe as PAM: each says its size, and see-through ones stay so.
fn take_frames(bin: &Path, file: &Path, t: &Taken) -> Result<Vec<RgbaImage>, String> {
    let mut all = Vec::new();
    for args in taking(t) {
        let mut c = crate::proc::command(bin);
        c.args(["-v", "error", "-nostdin"]).arg("-i").arg(file).args(args).args(["-an", "-sn", "-dn", "-fps_mode", "passthrough", "-pix_fmt", "rgba", "-c:v", "pam", "-f", "image2pipe", "-"]);
        let mut child = c.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().map_err(|e| format!("ffmpeg：{e}"))?;
        // (what it says is read beside: a full pipe would hold it up)
        let said = child.stderr.take().map(|mut e| {
            std::thread::spawn(move || {
                let mut b = Vec::new();
                let _ = e.read_to_end(&mut b);
                b
            })
        });
        let before = all.len();
        if let Some(o) = child.stdout.take() {
            let mut o = BufReader::with_capacity(1 << 20, o);
            while let Some(img) = read_pam(&mut o) {
                all.push(img);
            }
        }
        let ok = child.wait().is_ok_and(|s| s.success());
        let said = said.and_then(|t| t.join().ok()).unwrap_or_default();
        if !ok && all.len() == before {
            return Err(failed("取帧", &said));
        }
    }
    if all.is_empty() {
        return Err(if matches!(t, Taken::Every { start: 1.., .. }) { "没取到画面：起始帧在视频的结尾之后" } else { "没取到画面" }.into());
    }
    Ok(all)
}

/// The next picture of a stream of PAM ones with four channels.
fn read_pam(from: &mut impl BufRead) -> Option<RgbaImage> {
    let (mut w, mut h, mut line) = (0u32, 0u32, String::new());
    loop {
        line.clear();
        if from.read_line(&mut line).ok()? == 0 {
            return None;
        }
        match line.trim_end().split_once(' ') {
            Some(("WIDTH", v)) => w = v.trim().parse().ok()?,
            Some(("HEIGHT", v)) => h = v.trim().parse().ok()?,
            None if line.trim_end() == "ENDHDR" => break,
            _ => {}
        }
    }
    let mut px = vec![0; w as usize * h as usize * 4];
    from.read_exact(&mut px).ok()?;
    RgbaImage::from_raw(w, h, px)
}

/// Refuses more pictures than this computer holds: a minute of a film is ten gigabytes and more.
fn room_for(t: &Taken, bin: &Path, file: &Path) -> Result<(), String> {
    let (Some((w, h)), ram) = (size_of(bin, file), ram()) else { return Ok(()) };
    let count = match t {
        Taken::These(idx) => idx.len(),
        Taken::Every { most: 1..=64, .. } => return Ok(()),
        Taken::Every { start, every, most } => {
            let all = frame_total(bin, file).unwrap_or(0).saturating_sub(*start).div_ceil(*every);
            if *most > 0 { all.min(*most) } else { all }
        }
    };
    let need = count as u64 * u64::from(w) * u64::from(h) * 4;
    if ram > 0 && need > ram / 4 * 3 {
        let gb = |b: u64| (b as f64 / 1e9).round().max(1.0);
        return Err(format!("{count} 帧 {w} × {h} 的图要 {} GB 内存，这台电脑有 {} GB：加大间隔、限制帧数，或者先把视频缩小、截短", gb(need), gb(ram)));
    }
    Ok(())
}

/// This computer's memory in bytes (0: not known).
fn ram() -> u64 {
    #[cfg(windows)]
    return crate::win::ram();
    #[cfg(unix)]
    // SAFETY: only asks for two numbers.
    unsafe {
        let (pages, size) = (libc::sysconf(libc::_SC_PHYS_PAGES), libc::sysconf(libc::_SC_PAGESIZE));
        u64::try_from(pages).unwrap_or(0) * u64::try_from(size).unwrap_or(0)
    }
    #[cfg(not(any(windows, unix)))]
    0
}

/// `n` of `t` frames: evenly from the first to the last (one: the middle one), or drawn, in their order.
pub fn sample_indices(t: usize, n: usize, random: bool, seed: u64) -> Vec<usize> {
    let n = n.min(t);
    if random {
        let mut v: Vec<usize> = Mt::new(seed).permutation(t).into_iter().take(n).collect();
        v.sort_unstable();
        return v;
    }
    match n {
        1 => vec![t / 2],
        _ => (0..n).map(|i| (i as f64 * (t - 1) as f64 / (n - 1).max(1) as f64).round_ties_even() as usize).collect(),
    }
}

/// Frames `from..to` of a video, with the sound of that stretch.
fn cut_frames(bin: &Path, file: &Path, from: usize, to: usize, dirs: &Dirs) -> Result<(PathBuf, u64), String> {
    let fps = frame_rate(bin, file).unwrap_or(30.0);
    let made_to = crate::outputs::next_temp(&dirs.temp, "mp4");
    let mut c = crate::proc::command(bin);
    c.args(["-v", "error", "-nostdin", "-y"]).arg("-i").arg(file).args(cut_args(from, to, fps, has_sound(bin, file))).args(encoder_args("h264", 18.0)).arg(&made_to);
    run_ffmpeg(c, "处理视频")?;
    made(made_to)
}

fn cut_args(from: usize, to: usize, fps: f64, sound: bool) -> Vec<String> {
    let mut v = vec!["-vf".into(), format!("trim=start_frame={from}:end_frame={to},setpts=PTS-STARTPTS,{EVEN}")];
    if sound {
        v.extend(["-af".into(), format!("atrim=start={}:end={},asetpts=PTS-STARTPTS", from as f64 / fps, to as f64 / fps)]);
        v.extend(sound_track("mp4"));
    } else {
        v.push("-an".into());
    }
    v
}

fn concat_videos(bin: &Path, files: &[PathBuf], dirs: &Dirs) -> Result<(PathBuf, u64), String> {
    let (w, h) = size_of(bin, &files[0]).ok_or("读不出第一个视频的大小（要 ffprobe）")?;
    let fps = frame_rate(bin, &files[0]).unwrap_or(30.0);
    let sound: Vec<bool> = files.iter().map(|f| has_sound(bin, f)).collect();
    // (one without sound is silent for as long as it is, where another has some)
    let quiet: Vec<Option<f64>> = files.iter().zip(&sound).map(|(f, s)| (!s && sound.contains(&true)).then(|| duration(bin, f).unwrap_or(0.0))).collect();
    let to = crate::outputs::next_temp(&dirs.temp, "mp4");
    let mut c = crate::proc::command(bin);
    c.args(["-v", "error", "-nostdin", "-y"]);
    for f in files {
        c.arg("-i").arg(f);
    }
    c.args(concat_args((w.div_ceil(2) * 2, h.div_ceil(2) * 2), fps, &sound, &quiet)).args(encoder_args("h264", 18.0)).arg(&to);
    run_ffmpeg(c, "处理视频")?;
    made(to)
}

/// The filter that joins them: `quiet`, how long each that has no sound is silent.
fn concat_args((w, h): (u32, u32), fps: f64, sound: &[bool], quiet: &[Option<f64>]) -> Vec<String> {
    let with_audio = sound.contains(&true);
    let mut graph = String::new();
    for i in 0..sound.len() {
        graph.push_str(&format!("[{i}:v]scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps={fps}[v{i}];"));
        match quiet[i] {
            Some(long) => graph.push_str(&format!("anullsrc=r=48000:cl=stereo,atrim=duration={long}[a{i}];")),
            None if with_audio => graph.push_str(&format!("[{i}:a]aresample=48000,aformat=channel_layouts=stereo[a{i}];")),
            None => {}
        }
    }
    for i in 0..sound.len() {
        graph.push_str(&format!("[v{i}]"));
        if with_audio {
            graph.push_str(&format!("[a{i}]"));
        }
    }
    graph.push_str(&format!("concat=n={}:v=1:a={}[v]{}", sound.len(), u8::from(with_audio), if with_audio { "[a]" } else { "" }));
    let mut v: Vec<String> = ["-filter_complex", &graph, "-map", "[v]"].map(str::to_owned).to_vec();
    if with_audio {
        v.extend(["-map", "[a]"].map(str::to_owned));
        v.extend(sound_track("mp4"));
    }
    v
}

/// Save's: a video into `container` with `codec` ("自动": what the container takes of it is copied, the rest written anew).
pub(super) fn save_video(bin: &Path, from: &Path, to: &Path, container: &str, codec: &str, crf: f64) -> Result<(), String> {
    let name = |stream: &str| probe(bin, from, stream, "stream=codec_name").map(|s| s.lines().next().unwrap_or("").trim().trim_end_matches(',').to_owned()).unwrap_or_default();
    let (w, h) = size_of(bin, from).unwrap_or((0, 0));
    if w > 0 {
        av1_fits(codec, w, h)?;
    }
    let mut c = crate::proc::command(bin);
    c.args(["-v", "error", "-nostdin", "-y"]).arg("-i").arg(from).args(save_args(container, codec, crf, &name("v:0"), &name("a:0"))).arg(to);
    run_ffmpeg(c, "保存视频")
}

fn save_args(container: &str, codec: &str, crf: f64, video: &str, audio: &str) -> Vec<String> {
    let (videos, audios, own): (&[&str], &[&str], &str) = match container {
        "webm" => (&["vp8", "vp9", "av1"], &["opus", "vorbis"], "vp9"),
        "mov" => (&["h264", "hevc", "prores"], &["aac", "mp3", "alac", "pcm_s16le", "pcm_s24le"], "prores"),
        "mp4" => (&["h264", "hevc", "av1"], &["aac", "mp3", "ac3", "eac3", "alac"], "h264"),
        // (Matroska takes them all)
        _ => (&[], &[], "h264"),
    };
    let any = videos.is_empty();
    let auto = !["h264", "av1", "vp9", "prores"].contains(&codec);
    let mut v: Vec<String> = ["-map", "0:v:0", "-map", "0:a:0?"].map(str::to_owned).to_vec();
    if auto && (any || videos.contains(&video)) {
        v.extend(["-c:v", "copy"].map(str::to_owned));
        // (Apple's players know HEVC by this name alone)
        if video == "hevc" && !any {
            v.extend(["-tag:v", "hvc1"].map(str::to_owned));
        }
    } else {
        v.extend(["-vf", EVEN].map(str::to_owned));
        v.extend(encoder_args(if auto { own } else { codec }, crf));
    }
    if any || audios.contains(&audio) { v.extend(["-c:a", "copy"].map(str::to_owned)) } else { v.extend(sound_track(container)) }
    v
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    use serde_json::Value;

    /// How many frames a made video has.
    pub fn frames(d: &Data) -> usize {
        let Data::Video(v) = d else { panic!("{d:?}") };
        frame_total(&need_ffmpeg().unwrap(), &v[0].0).unwrap()
    }

    #[test]
    fn a_stretch_of_samples() {
        assert_eq!(trim_range(48000, 48000, 0.25, 0.5).unwrap(), (12000, 36000));
        assert_eq!(trim_range(48000, 48000, -0.25, 60.0).unwrap(), (36000, 48000));
        assert_eq!(trim_range(48000, 48000, 0.25, 0.0).unwrap(), (12000, 48000), "0: to the end");
        assert_eq!(trim_range(48000, 48000, 2.0, 1.0).unwrap_err(), "开始超过了结尾：总共只有 1 秒");
    }

    #[test]
    fn sounds_one_after_another() {
        let a = Pcm { rate: 10, ch: vec![vec![0.1, 0.2]] };
        let b = Pcm { rate: 10, ch: vec![vec![0.3], vec![0.4]] };
        assert_eq!(one_after_another(vec![a.clone(), a.clone()]), Pcm { rate: 10, ch: vec![vec![0.1, 0.2, 0.1, 0.2]] });
        assert_eq!(one_after_another(vec![a, b]).ch, [vec![0.1, 0.2, 0.3], vec![0.1, 0.2, 0.4]], "a mono one is on both sides");
        // (at the highest rate)
        let (slow, fast) = (Pcm { rate: 8000, ch: vec![vec![0.0; 800]] }, Pcm { rate: 16000, ch: vec![vec![0.0; 160]] });
        let j = one_after_another(vec![slow, fast]);
        assert_eq!((j.rate, j.len()), (16000, 1760));
    }

    #[test]
    fn equalizer_at_zero_gain_changes_nothing() {
        let mut p = Pcm { rate: 44100, ch: vec![(0..100).map(|i| (i as f32 * 0.1).sin() * 0.5).collect()] };
        let before = p.clone();
        let params: Params = [("low_gain_dB", 0.0), ("low_freq", 100.0), ("mid_gain_dB", 0.0), ("mid_freq", 1000.0), ("mid_q", 0.707), ("high_gain_dB", 0.0), ("high_freq", 5000.0)].into_iter().map(|(k, v)| (k.to_owned(), Value::from(v))).collect();
        equalize(&mut p, &params);
        assert_eq!(p, before);
        let mut q = params.clone();
        q.insert("low_gain_dB".into(), Value::from(12.0));
        equalize(&mut p, &q);
        assert_ne!(p, before);
        assert!(p.ch[0].iter().all(|v| v.abs() <= 1.0));
    }

    #[test]
    fn samples_frames_as_comfyuis() {
        assert_eq!(sample_indices(100, 5, false, 0), vec![0, 25, 50, 74, 99]);
        assert_eq!(sample_indices(10, 1, false, 0), vec![5]);
        assert_eq!(sample_indices(4, 9, false, 0), vec![0, 1, 2, 3]);
        let r = sample_indices(50, 6, true, 3);
        assert_eq!(r.len(), 6);
        assert!(r.windows(2).all(|w| w[0] < w[1]));
    }

    /// What ffmpeg is asked for: frames, a stretch, videos joined, a video in another file.
    #[test]
    fn ffmpeg_s_arguments() {
        let every = |start, every, most| Taken::Every { start, every, most };
        assert_eq!(taking(&every(0, 1, 0)), [Vec::<String>::new()], "all of them");
        assert_eq!(taking(&every(3, 5, 2)), [["-vf", "select='gte(n,3)*not(mod(n-3,5))'", "-frames:v", "2"]]);
        assert_eq!(taking(&Taken::These(vec![0, 7])), [["-vf", "select='eq(n,0)+eq(n,7)'", "-frames:v", "2"]]);
        // (a thousand numbers a run: a line of arguments has an end)
        let many = taking(&Taken::These((0..2500).collect()));
        assert_eq!(many.iter().map(|a| a[3].as_str()).collect::<Vec<_>>(), ["1000", "1000", "500"]);
        assert!(many.iter().flatten().all(|a| a.len() < 30_000));
        // (an even size, and the sound of the stretch)
        let a = cut_args(6, 16, 12.0, true);
        assert_eq!(a[1], format!("trim=start_frame=6:end_frame=16,setpts=PTS-STARTPTS,{EVEN}"));
        assert_eq!(a[3], "atrim=start=0.5:end=1.3333333333333333,asetpts=PTS-STARTPTS");
        assert_eq!(cut_args(0, 4, 12.0, false).last().unwrap(), "-an");
        // (one without sound among others that have some is silent for as long as it is)
        let j = concat_args((64, 48), 24.0, &[true, false], &[None, Some(1.5)]);
        assert!(j[1].contains("anullsrc=r=48000:cl=stereo,atrim=duration=1.5[a1];") && j[1].ends_with("[v0][a0][v1][a1]concat=n=2:v=1:a=1[v][a]"), "{}", j[1]);
        let j = concat_args((64, 48), 24.0, &[false, false], &[None, None]);
        assert!(j[1].ends_with("[v0][v1]concat=n=2:v=1:a=0[v]") && !j.contains(&"[a]".to_owned()), "{}", j[1]);
        // (what the container takes is copied: each track by itself)
        let of = |container: &str, codec: &str, video: &str, audio: &str| save_args(container, codec, 30.0, video, audio).join(" ");
        assert_eq!(of("mkv", "自动", "vp9", "flac"), "-map 0:v:0 -map 0:a:0? -c:v copy -c:a copy");
        assert_eq!(of("mp4", "自动", "h264", "opus"), "-map 0:v:0 -map 0:a:0? -c:v copy -c:a aac -b:a 256k");
        assert_eq!(of("mov", "自动", "hevc", "aac"), "-map 0:v:0 -map 0:a:0? -c:v copy -tag:v hvc1 -c:a copy");
        assert_eq!(of("webm", "自动", "h264", "aac"), format!("-map 0:v:0 -map 0:a:0? -vf {EVEN} -c:v libvpx-vp9 -crf 30 -b:v 0 -pix_fmt yuv420p -c:a libopus -b:a 192k"));
        assert_eq!(of("mp4", "h264", "h264", "aac"), format!("-map 0:v:0 -map 0:a:0? -vf {EVEN} -c:v libx264 -crf 30 -pix_fmt yuv420p -c:a copy"));
        assert!(of("mov", "自动", "vp9", "").contains("prores_ks"));
        assert!(film_args((3, 5), 24.0).join(" ").contains(&format!("-s 3x5 -framerate 24 -i - -vf {EVEN}")));
    }

    #[test]
    fn frames_come_over_a_pipe() {
        let mut b = Vec::new();
        for (w, h) in [(2, 1), (1, 3)] {
            b.extend(format!("P7\nWIDTH {w}\nHEIGHT {h}\nDEPTH 4\nMAXVAL 255\nTUPLTYPE RGB_ALPHA\nENDHDR\n").bytes());
            b.extend((0..w * h * 4).map(|i| i as u8));
        }
        let mut from = &b[..];
        let (a, c) = (read_pam(&mut from).unwrap(), read_pam(&mut from).unwrap());
        assert_eq!((a.dimensions(), a.get_pixel(1, 0).0, c.dimensions()), ((2, 1), [4, 5, 6, 7], (1, 3)));
        assert!(read_pam(&mut from).is_none() && read_pam(&mut &b[..70]).is_none(), "no picture where it breaks off");
        assert!(ram() > 1 << 30);
    }

    /// Every audio and video node through a real ffmpeg: `KORAT_MEDIA_DIR=<empty dir> cargo test media_live -- --ignored`
    /// (ffmpeg and ffprobe on PATH).
    #[test]
    #[ignore]
    fn media_live() {
        use super::super::local::{Own, Shown, run_local};
        let root = PathBuf::from(std::env::var("KORAT_MEDIA_DIR").expect("KORAT_MEDIA_DIR"));
        let dirs = Dirs { outputs: root.join("output"), temp: root.join("temp"), inputs: root.join("input"), origin: None };
        // (a node's own values where the test says nothing)
        let p = |op: Do, kv: &[(&str, Value)]| -> Params { super::super::def(op).widgets.iter().map(|w| (w.key().to_owned(), w.default_value())).chain(kv.iter().map(|(k, v)| ((*k).to_owned(), v.clone()))).collect() };
        let run = |op: Do, kv: &[(&str, Value)], ins: Vec<Option<Data>>| run_local(op, &p(op, kv), &ins, Own::default(), &dirs).unwrap_or_else(|e| panic!("{op:?} {kv:?}: {e}"));
        let one = |o: LocalOut, i: usize| o.outs[i].clone().unwrap();
        let bin = ffmpeg().unwrap();
        let pcm = |d: &Data| match d {
            Data::Audio(v) => load_pcm(&bin, &v[0].0, None).unwrap(),
            _ => panic!("not audio"),
        };
        let count = |d: &Data| match d {
            Data::Video(v) => frame_total(&bin, &v[0].0).unwrap(),
            _ => panic!("not a video"),
        };
        let path = |d: &Data| match d {
            Data::Video(v) | Data::Audio(v) => v[0].0.clone(),
            _ => panic!(),
        };
        // (each frame a grey of its own, to be told by)
        let grey = |i: u32| (i * 10 + 5) as u8;
        let imgs: Vec<RgbaImage> = (0..24).map(|i| RgbaImage::from_pixel(80, 64, image::Rgba([grey(i), grey(i), grey(i), 255]))).collect();
        let told = |v: &[super::super::Px]| v.iter().map(|p| ((f32::from(p.to_rgba().get_pixel(40, 32)[0]) - 5.0) / 10.0).round() as i32).collect::<Vec<_>>();
        let tone = Pcm { rate: 44100, ch: vec![(0..88200).map(|i| (i as f32 * 0.05).sin() * 0.4).collect(), (0..88200).map(|i| (i as f32 * 0.02).sin() * 0.3).collect()] };
        let tone = Data::Audio(vec![write_pcm(&tone, &dirs).unwrap()]);
        // ---- video
        let img = Data::Image(imgs.iter().cloned().map(super::super::Px::rgba).collect());
        let video = one(run(Do::CreateVideo, &[("fps", 12.into())], vec![Some(img.clone()), Some(tone.clone())]), 0);
        assert_eq!((count(&video), frame_rate(&bin, &path(&video)), has_sound(&bin, &path(&video))), (24, Some(12.0), true));
        for codec in ["av1", "vp9", "prores"] {
            let o = one(run(Do::CreateVideo, &[("fps", 8.into()), ("codec", codec.into())], vec![Some(img.clone()), Some(tone.clone())]), 0);
            assert_eq!((count(&o), has_sound(&bin, &path(&o))), (24, true), "{codec}");
        }
        // (an odd size, and pictures of another one)
        let odd = Data::Image(vec![super::super::Px::rgba(RgbaImage::from_pixel(81, 65, image::Rgba([200, 0, 0, 255]))), super::super::Px::rgba(RgbaImage::from_pixel(30, 90, image::Rgba([0, 200, 0, 255])))]);
        let odd = one(run(Do::CreateVideo, &[("fps", 0.5.into())], vec![Some(odd), None]), 0);
        assert_eq!((size_of(&bin, &path(&odd)), count(&odd)), (Some((82, 66)), 2));
        let split = |kv: &[(&str, Value)], v: &Data| {
            let o = run(Do::VideoSplit, kv, vec![Some(v.clone())]);
            let (Some(Data::Image(i)), Some(Data::Number(r))) = (&o.outs[0], &o.outs[2]) else { panic!() };
            (told(i), r[0])
        };
        assert_eq!(split(&[], &video), ((0..24).collect(), 12.0));
        assert_eq!(split(&[("start", 3.into()), ("every", 5.into())], &video), (vec![3, 8, 13, 18, 23], 2.4));
        assert_eq!(split(&[("start", 3.into()), ("every", 5.into()), ("most", 2.into())], &video), (vec![3, 8], 2.4));
        assert_eq!(split(&[("start", (-1).into())], &video), (vec![23], 12.0));
        assert_eq!(split(&[("pick", "均匀".into()), ("count", 4.into())], &video), (vec![0, 8, 15, 23], 2.0));
        assert_eq!(split(&[("pick", "随机".into()), ("count", 4.into()), ("seed", 3.into())], &video).0.len(), 4);
        assert!(run_local(Do::VideoSplit, &p(Do::VideoSplit, &[("start", 99.into())]), &[Some(video.clone())], Own::default(), &dirs).err().unwrap().contains("结尾之后"));
        // (its sound alone: no picture is read)
        let o = run_local(Do::VideoSplit, &p(Do::VideoSplit, &[]), &[Some(video.clone())], Own { wired: Some(0b10), ..Own::default() }, &dirs).unwrap();
        assert!(o.outs[0].is_none() && (pcm(o.outs[1].as_ref().unwrap()).len() as i64 - 88200).abs() < 2100);
        let silent = one(run(Do::CreateVideo, &[("fps", 12.into())], vec![Some(img.clone()), None]), 0);
        assert!(run(Do::VideoSplit, &[], vec![Some(silent.clone())]).outs[1].is_none());
        // (in a workflow: only what is wired is made, and what is made already is not made again when less is)
        {
            use super::super::{Op, State, enqueue, refresh_families, set_param, tests::demo_app};
            let mut app = demo_app();
            std::fs::create_dir_all(app.inputs_dir()).unwrap();
            std::fs::copy(path(&video), app.inputs_dir().join("v.mp4")).unwrap();
            let g = &mut app.graph;
            let (load, part, heard) = (g.add(Op::LoadVideo, 0.0, 0.0), g.add(Op::VideoSplit, 300.0, 0.0), g.add(Op::Preview, 600.0, 400.0));
            g.connect(load, 0, part, 0).unwrap();
            g.connect(part, 1, heard, 0).unwrap();
            set_param(&mut app, load, "video", "v.mp4".into());
            let go = |app: &mut super::super::App| {
                refresh_families(app);
                enqueue(app, None, None, 1);
                while app.graph.run.is_some() {
                    app.tick();
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
                assert!(app.graph.done[0].ok, "{:?}", app.graph.note);
                let n = app.graph.node(part).unwrap();
                (n.state.clone(), n.outs.iter().map(Option::is_some).collect::<Vec<_>>())
            };
            assert_eq!(go(&mut app), (State::Done, vec![false, true, true]));
            assert_eq!(go(&mut app), (State::Cached, vec![false, true, true]));
            let seen = app.graph.add(Op::Preview, 600.0, 0.0);
            app.graph.connect(part, 0, seen, 0).unwrap();
            assert_eq!(go(&mut app), (State::Done, vec![true, true, true]));
            app.graph.disconnect(heard, 0);
            app.graph.nodes.retain(|n| n.id != heard);
            assert_eq!(go(&mut app), (State::Cached, vec![true, true, true]));
        }
        // ---- a stretch: by seconds and by frames, its sound with it
        let long = |d: &Data| duration(&bin, &path(d)).unwrap();
        for (kv, first, n) in [(vec![("start", Value::from(-1.0))], 12, 12), (vec![("start", 0.5.into()), ("duration", 0.5.into())], 6, 6), (vec![("unit", "帧".into()), ("start_frame", 6.into()), ("frames", 10.into())], 6, 10), (vec![("unit", "帧".into()), ("start_frame", (-4).into())], 20, 4)] {
            let t = one(run(Do::VideoTrim, &kv, vec![Some(video.clone())]), 0);
            assert_eq!((split(&[], &t).0, has_sound(&bin, &path(&t))), ((first..first + n).collect(), true), "{kv:?}");
            assert!((long(&t) - f64::from(n) / 12.0).abs() < 0.12, "{kv:?} {}", long(&t));
        }
        assert!(run_local(Do::VideoTrim, &p(Do::VideoTrim, &[("start", 9.into())]), &[Some(video.clone())], Own::default(), &dirs).err().unwrap().starts_with("开始超过了结尾"));
        let joined = one(run(Do::ConcatVideo, &[], vec![Some(video.clone()), Some(silent.clone()), Some(odd.clone())]), 0);
        assert_eq!((count(&joined), has_sound(&bin, &path(&joined)), size_of(&bin, &path(&joined))), (24 + 24 + 48, true, Some((80, 64))));
        assert!((long(&joined) - 8.0).abs() < 0.1, "{}", long(&joined));
        // ---- saved
        let save = |kv: &[(&str, Value)], d: &Data| match &run(Do::SaveAny, kv, vec![Some(d.clone())]).shown[0] {
            Shown::Video(f) | Shown::Picture(_, _, _, Some(f)) => f.clone(),
            _ => panic!("{kv:?}"),
        };
        for (container, codec, is) in [("mp4", "自动", "h264"), ("mkv", "自动", "h264"), ("webm", "自动", "vp9"), ("mov", "自动", "h264"), ("webm", "av1", "av1"), ("mp4", "h264", "h264"), ("mp4", "av1", "av1"), ("mkv", "vp9", "vp9"), ("mov", "prores", "prores")] {
            let key = format!("{container}_codec");
            let f = save(&[("video_format", container.into()), (key.as_str(), codec.into()), ("crf", 30.into()), ("prefix", "video/t".into())], &video);
            assert_eq!((frame_total(&bin, &f), probe(&bin, &f, "v:0", "stream=codec_name").as_deref(), has_sound(&bin, &f), f.extension().unwrap().to_str()), (Some(24), Some(is), true, Some(container)), "{codec}");
        }
        assert_eq!(std::fs::read(save(&[], &video)).unwrap(), std::fs::read(path(&video)).unwrap(), "as it is");
        for (fmt, q, codec) in [("flac", "", "flac"), ("mp3", "V0", "mp3"), ("mp3", "128k", "mp3"), ("opus", "64k", "opus"), ("wav", "", "pcm_f32le")] {
            let mut kv = vec![("audio_format", Value::from(fmt)), ("prefix", "audio/t".into())];
            let key = format!("{fmt}_quality");
            if !q.is_empty() {
                kv.push((key.as_str(), q.into()));
            }
            let f = save(&kv, &tone);
            assert!(f.extension().unwrap() == fmt && std::fs::metadata(&f).unwrap().len() > 1000, "{f:?}");
            assert_eq!((audio_info(&bin, &f).unwrap().1, probe(&bin, &f, "a:0", "stream=codec_name").as_deref()), (2, Some(codec)));
            // (and back into a WAV)
            let back = save(&[("audio_format", "wav".into())], &Data::Audio(vec![(f.clone(), 0)]));
            assert_eq!(probe(&bin, &back, "a:0", "stream=codec_name").as_deref(), Some(if fmt == "wav" { "pcm_f32le" } else { "pcm_s24le" }));
        }
        // ---- pictures ffmpeg writes: WebP with loss, and those that move
        let photo = RgbaImage::from_fn(160, 120, |x, y| image::Rgba([(x * 3 / 2) as u8, (y * 2) as u8, ((x * y) % 251) as u8, if x < 40 { 0 } else { 255 }]));
        let f = save(&[("image_format", "webp".into()), ("webp_quality", 90.into())], &Data::Image(vec![super::super::Px::rgba(photo.clone())]));
        let back = image::open(&f).unwrap().to_rgba8();
        assert!(back.dimensions() == (160, 120) && back.get_pixel(10, 10)[3] == 0 && back.get_pixel(100, 60)[3] == 255);
        for (fmt, quality) in [("webp 动图", 100), ("webp 动图", 80), ("apng", 0), ("gif", 0)] {
            let f = save(&[("image_format", fmt.into()), ("fps", 6.into()), ("webp_quality", quality.into()), ("prefix", "anim/t".into())], &img);
            let b = std::fs::read(&f).unwrap();
            if fmt == "webp 动图" {
                assert_eq!((&b[..4], &b[8..12]), (&b"RIFF"[..], &b"WEBP"[..]));
                assert_eq!(b.windows(4).filter(|w| *w == b"ANMF").count(), 24, "quality {quality}");
                assert_eq!(b.windows(4).any(|w| w == b"VP8L"), quality == 100);
            } else {
                assert_eq!((frame_total(&bin, &f), frame_rate(&bin, &f).map(f64::round)), (Some(24), Some(6.0)), "{fmt}");
            }
        }
    }

    #[test]
    fn wav_is_float_riff() {
        let b = wav_bytes(&Pcm { rate: 8000, ch: vec![vec![0.0, 1.0], vec![-1.0, 0.5]] });
        assert_eq!(&b[..4], b"RIFF");
        assert_eq!(u16::from_le_bytes([b[20], b[21]]), 3);
        assert_eq!(b.len(), 58 + 16);
        assert_eq!(f32::from_le_bytes([b[62], b[63], b[64], b[65]]), -1.0);
    }
}
