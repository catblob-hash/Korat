//! ComfyUI's model-free audio and video nodes (nodes_audio, nodes_video, the video ones of nodes_dataset), ported over
//! ffmpeg: audio is read as float samples (the lower sample rate brought up to the higher, as ComfyUI does), worked on here
//! as ComfyUI's tensors are, and written as float WAV into the temp folder; videos are cut, joined and made by ffmpeg.

use std::path::{Path, PathBuf};
use std::process::Stdio;

use image::RgbaImage;

use super::local::{Dirs, LocalOut, Nums, Shown, cyc, ffmpeg, image_out, images_at, num_of, str_of};
use super::more::{growing, node};
use super::n_image::Mt;
use super::{Data, Def, Op, Params, Src, Ty, W, slot_of};
use crate::imgops;

const AV: &str = "音视频";
pub const CONCAT_SIDES: &[&str] = &["后面", "前面"];
pub const MERGES: &[&str] = &["相加", "平均", "相减", "相乘"];
pub const AUDIO_FORMATS: &[&str] = &["flac", "mp3", "opus"];
pub const MP3_QUALITY: &[&str] = &["V0", "128k", "320k"];
pub const OPUS_QUALITY: &[&str] = &["64k", "96k", "128k", "192k", "320k"];
pub const CONTAINERS: &[&str] = &["mp4", "webm", "mkv", "mov"];
pub const CODECS: &[&str] = &["自动", "h264", "av1", "vp9", "prores"];
pub const SAMPLINGS: &[&str] = &["均匀", "开头", "结尾", "随机"];
const VIDEOS: [&str; 8] = ["视频1", "视频2", "视频3", "视频4", "视频5", "视频6", "视频7", "视频8"];

fn float(key: &'static str, label: &'static str, min: f64, max: f64, step: f64, def: f64) -> W {
    W::Float { key, label, min, max, step, def }
}

fn int(key: &'static str, label: &'static str, min: f64, max: f64, def: f64) -> W {
    W::Int { key, label, min, max, step: 1.0, def }
}

fn combo(key: &'static str, label: &'static str, choices: &'static [&'static str]) -> W {
    W::Combo { key, label, src: Src::Fixed(choices), def: choices[0] }
}

fn opt(name: &'static str, ty: Ty) -> super::SlotDef {
    super::SlotDef { optional: true, ..slot_of(name, ty) }
}

pub fn defs(v: &mut Vec<Def>) {
    use Ty::{Audio as A, Image as I, Number as N, Video as V};
    let a = || vec![slot_of("音频", A)];
    let vd = || vec![slot_of("视频", V)];
    // ---- audio
    v.push(node(Op::TrimAudio, "trim-audio", "截取音频", AV, "从起点（秒，负数从结尾数）取这么长", a(), a(), vec![float("start_index", "起点（秒）", -1e9, 1e9, 0.01, 0.0), float("duration", "长度（秒）", 0.0, 1e9, 0.01, 60.0)]));
    v.push(node(Op::SplitAudio, "split-audio", "拆分声道", AV, "立体声拆成左、右两段单声道", a(), vec![slot_of("左", A), slot_of("右", A)], vec![]));
    v.push(node(Op::JoinAudio, "join-audio", "合成立体声", AV, "两段单声道合成立体声（取短的那段的长度）", vec![slot_of("左", A), slot_of("右", A)], a(), vec![]));
    v.push(node(Op::ConcatAudio, "concat-audio", "拼接音频", AV, "第二段接在第一段的后面或前面", vec![slot_of("音频1", A), slot_of("音频2", A)], a(), vec![combo("direction", "音频2 放在", CONCAT_SIDES)]));
    v.push(node(Op::MergeAudio, "merge-audio", "混合音频", AV, "按第一段的长度混合；超过满幅时整体压回", vec![slot_of("音频1", A), slot_of("音频2", A)], a(), vec![combo("merge_method", "方法", MERGES)]));
    v.push(node(Op::AudioVolume, "audio-volume", "调音量", AV, "加减这么多分贝", a(), a(), vec![int("volume", "分贝", -100.0, 100.0, 1.0)]));
    v.push(node(Op::EmptyAudio, "empty-audio", "空音频", AV, "一段静音", vec![], a(), vec![float("duration", "长度（秒）", 0.0, 1e9, 0.01, 60.0), int("sample_rate", "采样率", 1.0, 192000.0, 44100.0), int("channels", "声道", 1.0, 2.0, 2.0)]));
    v.push(Def {
        width: 280.0,
        ..node(
            Op::Equalizer,
            "equalizer",
            "三段均衡",
            AV,
            "低、中、高三段的增益（分贝）",
            a(),
            a(),
            vec![
                float("low_gain_dB", "低音增益", -24.0, 24.0, 0.1, 0.0),
                int("low_freq", "低音频率", 20.0, 500.0, 100.0),
                float("mid_gain_dB", "中音增益", -24.0, 24.0, 0.1, 0.0),
                int("mid_freq", "中音频率", 200.0, 4000.0, 1000.0),
                float("mid_q", "中音 Q", 0.1, 10.0, 0.1, 0.707),
                float("high_gain_dB", "高音增益", -24.0, 24.0, 0.1, 0.0),
                int("high_freq", "高音频率", 1000.0, 15000.0, 5000.0),
            ],
        )
    });
    v.push(Def {
        preview: true,
        output_node: true,
        when: vec![("mp3_quality", "format", &["mp3"]), ("opus_quality", "format", &["opus"])],
        ..node(
            Op::SaveAudio,
            "save-audio",
            "保存音频",
            AV,
            "存进输出文件夹（要 ffmpeg）",
            a(),
            vec![],
            vec![
                W::Text { key: "prefix", label: "文件名前缀", multiline: false },
                combo("format", "格式", AUDIO_FORMATS),
                combo("mp3_quality", "质量", MP3_QUALITY),
                W::Combo { key: "opus_quality", label: "质量", src: Src::Fixed(OPUS_QUALITY), def: "128k" },
            ],
        )
    });
    // ---- video
    v.push(node(Op::CreateVideo, "create-video", "合成视频", AV, "一串图按帧率做成视频，可配上音频", vec![slot_of("图像", I), opt("音频", A)], vd(), vec![float("fps", "帧率", 1.0, 120.0, 1.0, 30.0), combo("codec", "编码", &CODECS[1..])]));
    v.push(node(Op::VideoParts, "video-parts", "拆开视频", AV, "视频的每一帧、音频和帧率", vd(), vec![slot_of("图像", I), slot_of("音频", A), slot_of("帧率", N)], vec![]));
    v.push(node(Op::TrimVideo, "trim-video", "截取视频", AV, "从起点（秒，负数从结尾数）取这么长；长度 0 取到结尾", vd(), vd(), vec![float("start_time", "起点（秒）", -1e5, 1e5, 0.001, 0.0), float("duration", "长度（秒）", 0.0, 1e9, 0.001, 0.0)]));
    v.push(node(Op::ConcatVideo, "concat-video", "拼接视频", AV, "按接口顺序接成一个（大小、帧率按第一个）", growing(&VIDEOS, V, true), vd(), vec![]));
    v.push(node(
        Op::CropVideo,
        "crop-video",
        "裁剪视频",
        AV,
        "宽或高为 0 时不裁那一边",
        vd(),
        vd(),
        vec![int("x", "X", 0.0, 16384.0, 0.0), int("y", "Y", 0.0, 16384.0, 0.0), int("width", "宽度", 0.0, 16384.0, 0.0), int("height", "高度", 0.0, 16384.0, 0.0)],
    ));
    v.push(Def {
        when: vec![("seed", "strategy", &["随机"])],
        ..node(
            Op::SampleFrames,
            "sample-frames",
            "抽帧",
            AV,
            "从视频里挑这么多帧做成新视频（不带音频）",
            vd(),
            vd(),
            vec![int("num_frames", "帧数", 1.0, 9999.0, 16.0), combo("strategy", "挑法", SAMPLINGS), W::Int { key: "seed", label: "种子", min: 0.0, max: super::SEED_MAX, step: 1.0, def: 0.0 }],
        )
    });
    v.push(node(Op::FrameRange, "frame-range", "按帧截取", AV, "从第几帧起取这么多帧", vd(), vd(), vec![int("start_frame", "起始帧", 0.0, 99999.0, 0.0), int("length", "帧数", 1.0, 99999.0, 16.0)]));
    v.push(Def {
        preview: true,
        output_node: true,
        ..node(
            Op::SaveVideo,
            "save-video",
            "保存视频",
            AV,
            "存进输出文件夹；编码自动时能不重编就不重编",
            vd(),
            vec![],
            vec![W::Text { key: "prefix", label: "文件名前缀", multiline: false }, combo("container", "格式", CONTAINERS), combo("codec", "编码", CODECS), float("crf", "CRF", 0.0, 63.0, 1.0, 18.0)],
        )
    });
}

pub fn icon(op: Op) -> Option<&'static str> {
    Some(match op {
        Op::TrimAudio | Op::SplitAudio | Op::JoinAudio | Op::ConcatAudio | Op::MergeAudio | Op::AudioVolume | Op::EmptyAudio | Op::Equalizer => "Volume2",
        Op::SaveAudio | Op::SaveVideo => "Download",
        Op::CreateVideo | Op::VideoParts | Op::TrimVideo | Op::ConcatVideo | Op::CropVideo | Op::SampleFrames | Op::FrameRange => "MonitorPlay",
        _ => return None,
    })
}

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

fn need_ffmpeg() -> Result<PathBuf, String> {
    ffmpeg().ok_or_else(|| "要 ffmpeg 才能处理音视频：装上它（如 brew install ffmpeg）".into())
}

fn probe_bin(bin: &Path) -> PathBuf {
    bin.with_file_name(if cfg!(windows) { "ffprobe.exe" } else { "ffprobe" })
}

/// ffprobe's answer for one stream's entries (csv), or None.
fn probe(bin: &Path, file: &Path, stream: &str, entries: &str) -> Option<String> {
    let out = crate::proc::command(probe_bin(bin)).args(["-v", "error", "-select_streams", stream, "-show_entries", entries, "-of", "csv=p=0"]).arg(file).stdin(Stdio::null()).output().ok()?;
    let s = String::from_utf8_lossy(&out.stdout).trim().to_owned();
    (!s.is_empty()).then_some(s)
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

fn write_pcm(p: &Pcm, dirs: &Dirs) -> Result<(PathBuf, u64), String> {
    let bytes = wav_bytes(p);
    let path = crate::outputs::next_temp(&dirs.temp, "wav");
    std::fs::write(&path, &bytes).map_err(|e| format!("写不了 {}：{e}", path.display()))?;
    Ok((path, imgops::fnv64(&bytes)))
}

/// Two audios at one rate: the lower brought up to the higher.
fn matched(bin: &Path, a: &Path, b: &Path) -> Result<(Pcm, Pcm), String> {
    let (ra, rb) = (audio_info(bin, a)?.0, audio_info(bin, b)?.0);
    let r = ra.max(rb);
    Ok((load_pcm(bin, a, Some(r))?, load_pcm(bin, b, Some(r))?))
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

/// Merge Audio: `b` cut or padded with silence to `a`'s length, then `MERGES`; brought back under full scale.
pub fn merge(a: &Pcm, b: &Pcm, method: usize) -> Pcm {
    let n = a.len();
    if n == 0 || b.len() == 0 {
        return a.clone();
    }
    // (mono against stereo: the mono one is used for both)
    let chans = a.ch.len().max(b.ch.len());
    let mut out: Vec<Vec<f32>> = (0..chans)
        .map(|c| {
            let (x, y) = (&a.ch[c.min(a.ch.len() - 1)], &b.ch[c.min(b.ch.len() - 1)]);
            (0..n)
                .map(|i| {
                    let (p, q) = (x[i], y.get(i).copied().unwrap_or(0.0));
                    match method {
                        1 => (p + q) / 2.0,
                        2 => p - q,
                        3 => p * q,
                        _ => p + q,
                    }
                })
                .collect()
        })
        .collect();
    let m = out.iter().flatten().fold(0f32, |m, v| m.max(v.abs()));
    if m > 1.0 {
        out.iter_mut().flatten().for_each(|v| *v /= m);
    }
    Pcm { rate: a.rate, ch: out }
}

/// Trim Audio Duration's samples: from `start` seconds (negative: from the end) for `duration`.
pub fn trim_range(len: usize, rate: u32, start: f64, duration: f64) -> Result<(usize, usize), String> {
    let t = len as i64;
    let s0 = (start * rate as f64).round_ties_even() as i64;
    let sf = if start < 0.0 { t + s0 } else { s0 }.clamp(0, t);
    let ef = (sf + (duration * rate as f64).round_ties_even() as i64).clamp(0, t);
    if sf >= ef {
        return Err("起点要在音频里，且比终点早".into());
    }
    Ok((sf as usize, ef as usize))
}

// ---------------------------------------------------------------- run

fn audios(ins: &[Option<Data>], i: usize, what: &str) -> Result<Vec<(PathBuf, u64)>, String> {
    match ins.get(i) {
        Some(Some(Data::Audio(v) | Data::Video(v))) if !v.is_empty() => Ok(v.clone()),
        _ => Err(format!("少{what}")),
    }
}

fn videos(ins: &[Option<Data>], i: usize, what: &str) -> Result<Vec<(PathBuf, u64)>, String> {
    match ins.get(i) {
        Some(Some(Data::Video(v))) if !v.is_empty() => Ok(v.clone()),
        _ => Err(format!("少{what}")),
    }
}

fn out(outs: Vec<Option<Data>>) -> Result<LocalOut, String> {
    Ok(LocalOut { outs, shown: Vec::new(), texts: Vec::new() })
}

pub fn run(op: Op, nums: &Nums, ins: &[Option<Data>], dirs: &Dirs) -> Option<Result<LocalOut, String>> {
    icon(op)?;
    Some(run_op(op, nums, ins, dirs))
}

fn run_op(op: Op, nums: &Nums, ins: &[Option<Data>], dirs: &Dirs) -> Result<LocalOut, String> {
    let p0 = nums.params(0);
    let s = |p: &Params, k: &str| str_of(p, k);
    let bin = need_ffmpeg()?;
    // (one audio in, one out, item by item)
    let each_audio = |f: &dyn Fn(Pcm, &Params) -> Result<Pcm, String>| -> Result<LocalOut, String> {
        let a = audios(ins, 0, "音频")?;
        let v = (0..a.len().max(nums.len())).map(|k| write_pcm(&f(load_pcm(&bin, &cyc(&a, k).0, None)?, &nums.params(k))?, dirs)).collect::<Result<Vec<_>, _>>()?;
        out(vec![Some(Data::Audio(v))])
    };
    // (two audios in, one out)
    let pair = |f: &dyn Fn(Pcm, Pcm, &Params) -> Result<Pcm, String>| -> Result<LocalOut, String> {
        let (a, b) = (audios(ins, 0, "第一段音频")?, audios(ins, 1, "第二段音频")?);
        let n = a.len().max(b.len()).max(nums.len());
        let v = (0..n)
            .map(|k| {
                let (x, y) = matched(&bin, &cyc(&a, k).0, &cyc(&b, k).0)?;
                write_pcm(&f(x, y, &nums.params(k))?, dirs)
            })
            .collect::<Result<Vec<_>, _>>()?;
        out(vec![Some(Data::Audio(v))])
    };
    match op {
        Op::TrimAudio => each_audio(&|a, p| {
            if a.len() == 0 {
                return Ok(a);
            }
            let (sf, ef) = trim_range(a.len(), a.rate, num_of(p, "start_index"), num_of(p, "duration"))?;
            Ok(Pcm { rate: a.rate, ch: a.ch.iter().map(|c| c[sf..ef].to_vec()).collect() })
        }),
        Op::SplitAudio => {
            let a = audios(ins, 0, "音频")?;
            let (mut l, mut r) = (Vec::new(), Vec::new());
            for (path, _) in &a {
                let pcm = load_pcm(&bin, path, None)?;
                if pcm.ch.len() != 2 {
                    return Err(format!("要立体声（2 个声道），这段是 {} 个", pcm.ch.len()));
                }
                l.push(write_pcm(&Pcm { rate: pcm.rate, ch: vec![pcm.ch[0].clone()] }, dirs)?);
                r.push(write_pcm(&Pcm { rate: pcm.rate, ch: vec![pcm.ch[1].clone()] }, dirs)?);
            }
            out(vec![Some(Data::Audio(l)), Some(Data::Audio(r))])
        }
        Op::JoinAudio => pair(&|l, r, _| {
            if l.ch.len() != 1 || r.ch.len() != 1 {
                return Err("两段都要是单声道".into());
            }
            let n = l.len().min(r.len());
            Ok(Pcm { rate: l.rate, ch: vec![l.ch[0][..n].to_vec(), r.ch[0][..n].to_vec()] })
        }),
        Op::ConcatAudio => pair(&|a, b, p| {
            let stereo = |x: Pcm| if x.ch.len() == 1 { Pcm { rate: x.rate, ch: vec![x.ch[0].clone(), x.ch[0].clone()] } } else { x };
            let (a, b) = (stereo(a), stereo(b));
            if a.ch.len() != b.ch.len() {
                return Err(format!("声道数不一样（{} 和 {}）", a.ch.len(), b.ch.len()));
            }
            let (first, second) = if s(p, "direction") == "前面" { (b, a) } else { (a, b) };
            Ok(Pcm { rate: first.rate, ch: first.ch.iter().zip(&second.ch).map(|(x, y)| x.iter().chain(y).copied().collect()).collect() })
        }),
        Op::MergeAudio => pair(&|a, b, p| Ok(merge(&a, &b, MERGES.iter().position(|m| *m == s(p, "merge_method")).unwrap_or(0)))),
        Op::AudioVolume => each_audio(&|mut a, p| {
            let db = num_of(p, "volume");
            if db != 0.0 {
                let gain = 10f64.powf(db / 20.0) as f32;
                a.ch.iter_mut().flatten().for_each(|v| *v *= gain);
            }
            Ok(a)
        }),
        Op::EmptyAudio => {
            let v = (0..nums.len().max(1))
                .map(|k| {
                    let p = nums.params(k);
                    let rate = num_of(&p, "sample_rate").max(1.0) as u32;
                    let n = (num_of(&p, "duration") * rate as f64).round_ties_even().max(0.0) as usize;
                    write_pcm(&Pcm { rate, ch: vec![vec![0.0; n]; num_of(&p, "channels").clamp(1.0, 2.0) as usize] }, dirs)
                })
                .collect::<Result<Vec<_>, _>>()?;
            out(vec![Some(Data::Audio(v))])
        }
        Op::Equalizer => each_audio(&|mut a, p| {
            equalize(&mut a, p);
            Ok(a)
        }),
        Op::SaveAudio => {
            let a = audios(ins, 0, "音频")?;
            let fmt = s(&p0, "format");
            let prefix = s(&p0, "prefix");
            let prefix = if prefix.trim().is_empty() { "audio/Korat".to_owned() } else { prefix };
            let mut shown = Vec::new();
            for (path, _) in &a {
                let to = crate::outputs::next_output(&dirs.outputs, &prefix, &fmt);
                let mut c = crate::proc::command(&bin);
                c.args(["-v", "error", "-nostdin", "-y"]).arg("-i").arg(path).arg("-vn");
                match fmt.as_str() {
                    "mp3" => match s(&p0, "mp3_quality").as_str() {
                        "V0" => c.args(["-c:a", "libmp3lame", "-q:a", "0"]),
                        q => c.args(["-c:a", "libmp3lame", "-b:a", q]),
                    },
                    // (opus takes 8, 12, 16, 24 or 48 kHz: libopus picks)
                    "opus" => c.args(["-c:a", "libopus", "-b:a", &s(&p0, "opus_quality")]),
                    _ => c.args(["-c:a", "flac"]),
                };
                let res = c.arg(&to).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::piped()).output().map_err(|e| format!("ffmpeg：{e}"))?;
                if !res.status.success() {
                    return Err(format!("ffmpeg 没能存音频：{}", String::from_utf8_lossy(&res.stderr).trim()));
                }
                shown.push(Shown::Video(to));
            }
            crate::outputs::touch();
            Ok(LocalOut { outs: Vec::new(), shown, texts: Vec::new() })
        }
        Op::CreateVideo => {
            let imgs = images_at(ins, 0).filter(|v| !v.is_empty()).ok_or("少图")?;
            let audio = match ins.get(1) {
                Some(Some(Data::Audio(v) | Data::Video(v))) if !v.is_empty() => Some(v[0].0.clone()),
                _ => None,
            };
            let fps = num_of(&p0, "fps").max(0.01);
            let made = create_video(&bin, &imgs, fps, audio.as_deref(), &s(&p0, "codec"), dirs)?;
            out(vec![Some(Data::Video(vec![made]))])
        }
        Op::VideoParts => {
            let v = videos(ins, 0, "视频")?;
            let (mut frames, mut audio, mut fps) = (Vec::new(), Vec::new(), Vec::new());
            for (path, _) in &v {
                frames.extend(all_frames(&bin, path)?);
                fps.push(frame_rate(&bin, path).unwrap_or(0.0));
                if probe(&bin, path, "a:0", "stream=index").is_some() {
                    audio.push(write_pcm(&load_pcm(&bin, path, None)?, dirs)?);
                }
            }
            out(vec![image_out(frames), (!audio.is_empty()).then_some(Data::Audio(audio)), Some(Data::Number(fps))])
        }
        Op::TrimVideo => {
            let v = videos(ins, 0, "视频")?;
            let made = (0..v.len().max(nums.len()))
                .map(|k| {
                    let p = nums.params(k);
                    let path = &cyc(&v, k).0;
                    let mut start = num_of(&p, "start_time");
                    if start < 0.0 {
                        let total = duration(&bin, path).ok_or("从结尾数要知道视频多长（要 ffprobe）")?;
                        start = (total + start).max(0.0);
                    }
                    let dur = num_of(&p, "duration");
                    let mut args: Vec<String> = vec!["-ss".into(), format!("{start}")];
                    if dur > 0.0 {
                        args.extend(["-t".into(), format!("{dur}")]);
                    }
                    transcode(&bin, &[path.clone()], &[], &args, "mp4", dirs)
                })
                .collect::<Result<Vec<_>, _>>()?;
            out(vec![Some(Data::Video(made))])
        }
        Op::ConcatVideo => {
            let all: Vec<PathBuf> = (0..ins.len()).filter_map(|i| videos(ins, i, "").ok()).flatten().map(|(p, _)| p).collect();
            if all.is_empty() {
                return Err("少视频".into());
            }
            out(vec![Some(Data::Video(vec![concat_videos(&bin, &all, dirs)?]))])
        }
        Op::CropVideo => {
            let v = videos(ins, 0, "视频")?;
            let made = (0..v.len().max(nums.len()))
                .map(|k| {
                    let p = nums.params(k);
                    let (x, y, w, h) = (num_of(&p, "x") as u32, num_of(&p, "y") as u32, num_of(&p, "width") as u32, num_of(&p, "height") as u32);
                    let cw = if w == 0 { "iw".to_owned() } else { w.to_string() };
                    let ch = if h == 0 { "ih".to_owned() } else { h.to_string() };
                    let f = format!("crop=w='min({cw},iw-{x})':h='min({ch},ih-{y})':x={x}:y={y},scale=trunc(iw/2)*2:trunc(ih/2)*2");
                    transcode(&bin, &[cyc(&v, k).0.clone()], &["-vf".into(), f], &[], "mp4", dirs)
                })
                .collect::<Result<Vec<_>, _>>()?;
            out(vec![Some(Data::Video(made))])
        }
        Op::SampleFrames | Op::FrameRange => {
            let v = videos(ins, 0, "视频")?;
            let made = (0..v.len().max(nums.len()))
                .map(|k| {
                    let p = nums.params(k);
                    let path = &cyc(&v, k).0;
                    let t = frame_total(&bin, path).ok_or("数不出视频有几帧（要 ffprobe）")?;
                    let idx: Vec<usize> = if op == Op::FrameRange {
                        let start = (num_of(&p, "start_frame").max(0.0) as usize).min(t.saturating_sub(1));
                        let len = (num_of(&p, "length").max(1.0) as usize).min(t - start);
                        (start..start + len).collect()
                    } else {
                        sample_indices(t, num_of(&p, "num_frames").max(1.0) as usize, &s(&p, "strategy"), num_of(&p, "seed").max(0.0) as u64)
                    };
                    pick_frames(&bin, path, &idx, op == Op::FrameRange, dirs)
                })
                .collect::<Result<Vec<_>, _>>()?;
            out(vec![Some(Data::Video(made))])
        }
        Op::SaveVideo => {
            let v = videos(ins, 0, "视频")?;
            let prefix = s(&p0, "prefix");
            let prefix = if prefix.trim().is_empty() { "video/Korat".to_owned() } else { prefix };
            let container = s(&p0, "container");
            let mut shown = Vec::new();
            for (path, _) in &v {
                let to = crate::outputs::next_output(&dirs.outputs, &prefix, &container);
                save_video(&bin, path, &to, &container, &s(&p0, "codec"), num_of(&p0, "crf"))?;
                shown.push(Shown::Video(to));
            }
            crate::outputs::touch();
            Ok(LocalOut { outs: Vec::new(), shown, texts: Vec::new() })
        }
        _ => Err("这个节点不在本机做".into()),
    }
}

// ---------------------------------------------------------------- video

fn run_ffmpeg(mut c: std::process::Command, what: &str) -> Result<(), String> {
    let res = c.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::piped()).output().map_err(|e| format!("ffmpeg：{e}"))?;
    if !res.status.success() {
        let err = String::from_utf8_lossy(&res.stderr);
        let last = err.lines().rev().find(|l| !l.trim().is_empty()).unwrap_or("").trim().to_owned();
        return Err(format!("ffmpeg 没能{what}：{last}"));
    }
    Ok(())
}

/// A made video: where, a hash of what it is.
fn made(path: PathBuf) -> Result<(PathBuf, u64), String> {
    let bytes = std::fs::read(&path).map_err(|e| format!("读不了 {}：{e}", path.display()))?;
    Ok((path, imgops::fnv64(&bytes)))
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

fn audio_codec(container: &str) -> &'static str {
    match container {
        "webm" => "libopus",
        "mov" => "pcm_s16le",
        _ => "aac",
    }
}

/// Re-encodes `inputs` (`pre`: before the output's codec, e.g. a filter; `seek`: before the input) into a temp file.
fn transcode(bin: &Path, inputs: &[PathBuf], pre: &[String], seek: &[String], ext: &str, dirs: &Dirs) -> Result<(PathBuf, u64), String> {
    let to = crate::outputs::next_temp(&dirs.temp, ext);
    let mut c = crate::proc::command(bin);
    c.args(["-v", "error", "-nostdin", "-y"]);
    for i in inputs {
        c.args(seek).arg("-i").arg(i);
    }
    c.args(pre).args(encoder_args("h264", 18.0)).args(["-c:a", "aac"]).arg(&to);
    run_ffmpeg(c, "处理视频")?;
    made(to)
}

fn create_video(bin: &Path, imgs: &[RgbaImage], fps: f64, audio: Option<&Path>, codec: &str, dirs: &Dirs) -> Result<(PathBuf, u64), String> {
    let dir = std::env::temp_dir().join(format!("korat-video-{}-{}", std::process::id(), fastrand::u64(..)));
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let (w, h) = imgs[0].dimensions();
    av1_fits(codec, w, h)?;
    for (i, img) in imgs.iter().enumerate() {
        let img = if img.dimensions() == (w, h) { img.clone() } else { crate::ops::scale(img, crate::ops::method("bilinear"), w, h, true) };
        img.save(dir.join(format!("f{i:06}.png"))).map_err(|e| e.to_string())?;
    }
    let ext = if codec == "prores" {
        "mov"
    } else if codec == "vp9" {
        "webm"
    } else {
        "mp4"
    };
    let to = crate::outputs::next_temp(&dirs.temp, ext);
    let mut c = crate::proc::command(bin);
    c.args(["-v", "error", "-nostdin", "-y", "-framerate", &format!("{fps}")]).arg("-i").arg(dir.join("f%06d.png"));
    if let Some(a) = audio {
        c.arg("-i").arg(a).args(["-map", "0:v", "-map", "1:a", "-c:a", audio_codec(ext)]);
    }
    c.args(["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2"]).args(encoder_args(codec, if codec == "av1" { 24.0 } else { 18.0 })).arg(&to);
    let r = run_ffmpeg(c, "做成视频");
    let _ = std::fs::remove_dir_all(&dir);
    r?;
    made(to)
}

/// SVT-AV1 takes no picture under 64 × 64.
fn av1_fits(codec: &str, w: u32, h: u32) -> Result<(), String> {
    if codec == "av1" && (w < 64 || h < 64) {
        return Err(format!("AV1 要至少 64 × 64 的画面，这是 {w} × {h}"));
    }
    Ok(())
}

fn frame_rate(bin: &Path, file: &Path) -> Option<f64> {
    let s = probe(bin, file, "v:0", "stream=avg_frame_rate")?;
    let (n, d) = s.lines().next()?.split_once('/')?;
    let (n, d): (f64, f64) = (n.trim().parse().ok()?, d.trim().parse().ok()?);
    (d != 0.0).then(|| n / d)
}

fn duration(bin: &Path, file: &Path) -> Option<f64> {
    let out = crate::proc::command(probe_bin(bin)).args(["-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0"]).arg(file).stdin(Stdio::null()).output().ok()?;
    String::from_utf8_lossy(&out.stdout).trim().parse().ok()
}

fn frame_total(bin: &Path, file: &Path) -> Option<usize> {
    probe_counted(bin, file)
}

fn probe_counted(bin: &Path, file: &Path) -> Option<usize> {
    let out = crate::proc::command(probe_bin(bin)).args(["-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0"]).arg(file).stdin(Stdio::null()).output().ok()?;
    String::from_utf8_lossy(&out.stdout).trim().parse().ok()
}

fn all_frames(bin: &Path, file: &Path) -> Result<Vec<RgbaImage>, String> {
    let dir = std::env::temp_dir().join(format!("korat-frames-{}-{}", std::process::id(), fastrand::u64(..)));
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let mut c = crate::proc::command(bin);
    c.args(["-v", "error", "-nostdin", "-y"]).arg("-i").arg(file).args(["-fps_mode", "passthrough"]).arg(dir.join("f%06d.png"));
    let r = run_ffmpeg(c, "取帧");
    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir).map(|r| r.filter_map(|e| e.ok().map(|e| e.path())).collect()).unwrap_or_default();
    files.sort();
    let imgs: Vec<RgbaImage> = files.iter().filter_map(|f| image::open(f).ok().map(|i| i.to_rgba8())).collect();
    let _ = std::fs::remove_dir_all(&dir);
    r?;
    if imgs.is_empty() {
        return Err("没取到画面".into());
    }
    Ok(imgs)
}

/// Sample Video Frame's frames: `n` of `t` as `strategy` (`SAMPLINGS`).
pub fn sample_indices(t: usize, n: usize, strategy: &str, seed: u64) -> Vec<usize> {
    let n = n.min(t);
    match SAMPLINGS.iter().position(|s| *s == strategy).unwrap_or(0) {
        1 => (0..n).collect(),
        2 => (t - n..t).collect(),
        3 => {
            let mut v: Vec<usize> = Mt::new(seed).permutation(t).into_iter().take(n).collect();
            v.sort_unstable();
            v
        }
        _ if n == 1 => vec![t / 2],
        _ => (0..n).map(|i| (i as f64 * (t - 1) as f64 / (n - 1).max(1) as f64).round_ties_even() as usize).collect(),
    }
}

/// A video of the frames `idx` of a video (at its frame rate; `keep_audio`: the audio of that stretch too).
fn pick_frames(bin: &Path, file: &Path, idx: &[usize], keep_audio: bool, dirs: &Dirs) -> Result<(PathBuf, u64), String> {
    let (Some(&first), Some(&last)) = (idx.first(), idx.last()) else { return Err("一帧都没挑到".into()) };
    let fps = frame_rate(bin, file).unwrap_or(30.0);
    let contiguous = idx.windows(2).all(|w| w[1] == w[0] + 1);
    let to = crate::outputs::next_temp(&dirs.temp, "mp4");
    let mut c = crate::proc::command(bin);
    c.args(["-v", "error", "-nostdin", "-y"]).arg("-i").arg(file);
    if contiguous {
        let vf = format!("trim=start_frame={first}:end_frame={},setpts=PTS-STARTPTS", last + 1);
        c.args(["-vf", &vf]);
        if keep_audio && probe(bin, file, "a:0", "stream=index").is_some() {
            let af = format!("atrim=start={}:end={},asetpts=PTS-STARTPTS", first as f64 / fps, (last + 1) as f64 / fps);
            c.args(["-af", &af, "-c:a", "aac"]);
        } else {
            c.arg("-an");
        }
    } else {
        let sel = idx.iter().map(|i| format!("eq(n\\,{i})")).collect::<Vec<_>>().join("+");
        c.args(["-vf", &format!("select='{sel}',setpts=N/({fps}*TB)"), "-an", "-fps_mode", "passthrough"]);
    }
    c.args(encoder_args("h264", 18.0)).arg(&to);
    run_ffmpeg(c, "挑帧")?;
    made(to)
}

fn concat_videos(bin: &Path, files: &[PathBuf], dirs: &Dirs) -> Result<(PathBuf, u64), String> {
    let size = probe(bin, &files[0], "v:0", "stream=width,height").ok_or("读不出第一个视频的大小（要 ffprobe）")?;
    let mut it = size.lines().next().unwrap_or("").split(',');
    let (w, h): (u32, u32) = (it.next().and_then(|v| v.trim().parse().ok()).unwrap_or(0), it.next().and_then(|v| v.trim().parse().ok()).unwrap_or(0));
    let (w, h) = (w.div_ceil(2) * 2, h.div_ceil(2) * 2);
    let fps = frame_rate(bin, &files[0]).unwrap_or(30.0);
    let with_audio = files.iter().all(|f| probe(bin, f, "a:0", "stream=index").is_some());
    let mut graph = String::new();
    for i in 0..files.len() {
        graph.push_str(&format!("[{i}:v]scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps={fps}[v{i}];"));
        if with_audio {
            graph.push_str(&format!("[{i}:a]aresample=48000,aformat=channel_layouts=stereo[a{i}];"));
        }
    }
    for i in 0..files.len() {
        graph.push_str(&format!("[v{i}]"));
        if with_audio {
            graph.push_str(&format!("[a{i}]"));
        }
    }
    graph.push_str(&format!("concat=n={}:v=1:a={}[v]{}", files.len(), u8::from(with_audio), if with_audio { "[a]" } else { "" }));
    let to = crate::outputs::next_temp(&dirs.temp, "mp4");
    let mut c = crate::proc::command(bin);
    c.args(["-v", "error", "-nostdin", "-y"]);
    for f in files {
        c.arg("-i").arg(f);
    }
    c.args(["-filter_complex", &graph, "-map", "[v]"]);
    if with_audio {
        c.args(["-map", "[a]", "-c:a", "aac"]);
    }
    c.args(encoder_args("h264", 18.0)).arg(&to);
    run_ffmpeg(c, "拼接视频")?;
    made(to)
}

/// Save Video: into `container` with `codec` ("自动": the streams copied when the container takes them).
fn save_video(bin: &Path, from: &Path, to: &Path, container: &str, codec: &str, crf: f64) -> Result<(), String> {
    let mut c = crate::proc::command(bin);
    c.args(["-v", "error", "-nostdin", "-y"]).arg("-i").arg(from);
    if codec == "自动" {
        let src = probe(bin, from, "v:0", "stream=codec_name").unwrap_or_default();
        let fits = match container {
            "webm" => matches!(src.trim(), "vp8" | "vp9" | "av1"),
            "mov" => matches!(src.trim(), "h264" | "hevc" | "prores"),
            "mp4" => matches!(src.trim(), "h264" | "hevc" | "av1"),
            _ => true,
        };
        if fits {
            c.args(["-c", "copy"]);
        } else {
            let pick = match container {
                "webm" => "vp9",
                "mov" => "prores",
                _ => "h264",
            };
            c.args(encoder_args(pick, crf)).args(["-c:a", audio_codec(container)]);
        }
    } else {
        if let Some(size) = probe(bin, from, "v:0", "stream=width,height") {
            let mut it = size.lines().next().unwrap_or("").split(',').map(|v| v.trim().parse::<u32>().unwrap_or(0));
            av1_fits(codec, it.next().unwrap_or(0), it.next().unwrap_or(0))?;
        }
        if container == "webm" && !matches!(codec, "vp9" | "av1") {
            return Err(format!("webm 用不了 {codec}：选 vp9 或 av1"));
        }
        if container == "mp4" && matches!(codec, "vp9" | "prores") {
            return Err(format!("mp4 用不了 {codec}"));
        }
        c.args(encoder_args(codec, crf)).args(["-c:a", audio_codec(container)]);
    }
    c.arg(to);
    run_ffmpeg(c, "存视频")
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    #[test]
    fn trims_and_merges_as_comfyuis() {
        assert_eq!(trim_range(48000, 48000, 0.25, 0.5).unwrap(), (12000, 36000));
        assert_eq!(trim_range(48000, 48000, -0.25, 60.0).unwrap(), (36000, 48000));
        assert!(trim_range(48000, 48000, 2.0, 1.0).is_err());
        let a = Pcm { rate: 10, ch: vec![vec![0.5, 0.5, 0.5, 0.5]] };
        let b = Pcm { rate: 10, ch: vec![vec![0.75, 0.75]] };
        // (the second padded with silence; over full scale brought back)
        assert_eq!(merge(&a, &b, 0).ch[0], vec![1.0, 1.0, 0.4, 0.4]);
        assert_eq!(merge(&a, &b, 1).ch[0], vec![0.625, 0.625, 0.25, 0.25]);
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
        assert_eq!(sample_indices(100, 5, "均匀", 0), vec![0, 25, 50, 74, 99]);
        assert_eq!(sample_indices(10, 1, "均匀", 0), vec![5]);
        assert_eq!(sample_indices(10, 3, "结尾", 0), vec![7, 8, 9]);
        assert_eq!(sample_indices(4, 9, "开头", 0), vec![0, 1, 2, 3]);
        let r = sample_indices(50, 6, "随机", 3);
        assert_eq!(r.len(), 6);
        assert!(r.windows(2).all(|w| w[0] < w[1]));
    }

    /// Every audio and video node through a real ffmpeg: `KORAT_MEDIA_DIR=<empty dir> cargo test media_live -- --ignored`
    /// (ffmpeg and ffprobe on PATH).
    #[test]
    #[ignore]
    fn media_live() {
        use super::super::local::{Own, run_local};
        let root = PathBuf::from(std::env::var("KORAT_MEDIA_DIR").expect("KORAT_MEDIA_DIR"));
        let dirs = Dirs { outputs: root.join("output"), temp: root.join("temp"), inputs: root.join("input") };
        let p = |kv: &[(&str, Value)]| -> Params { kv.iter().map(|(k, v)| (k.to_string(), v.clone())).collect() };
        let run = |op: Op, kv: &[(&str, Value)], ins: Vec<Option<Data>>| run_local(op, &p(kv), &ins, Own::default(), &dirs).unwrap_or_else(|e| panic!("{op:?}: {e}"));
        let one = |o: LocalOut, i: usize| o.outs[i].clone().unwrap();
        let bin = ffmpeg().unwrap();
        let pcm = |d: &Data| match d {
            Data::Audio(v) => load_pcm(&bin, &v[0].0, None).unwrap(),
            _ => panic!("not audio"),
        };
        let eq = [("low_gain_dB", 6.0), ("low_freq", 100.0), ("mid_gain_dB", -3.0), ("mid_freq", 1000.0), ("mid_q", 0.707), ("high_gain_dB", 2.0), ("high_freq", 5000.0)].map(|(k, v)| (k, Value::from(v)));
        // ---- audio: a tone made through the volume and equaliser of silence would stay silent, so start from a video's
        let imgs: Vec<RgbaImage> = (0..24).map(|i| RgbaImage::from_fn(80, 64, |x, y| image::Rgba([(x * 4 + i * 8) as u8, (y * 5) as u8, (i * 10) as u8, 255]))).collect();
        let silence = one(run(Op::EmptyAudio, &[("duration", 1.5.into()), ("sample_rate", 22050.into()), ("channels", 2.into())], vec![]), 0);
        let a = pcm(&silence);
        assert_eq!((a.rate, a.ch.len(), a.len()), (22050, 2, 33075));
        let tone = Pcm { rate: 44100, ch: vec![(0..44100).map(|i| (i as f32 * 0.05).sin() * 0.4).collect(), (0..44100).map(|i| (i as f32 * 0.02).sin() * 0.3).collect()] };
        let tone = Data::Audio(vec![write_pcm(&tone, &dirs).unwrap()]);
        let louder = one(run(Op::AudioVolume, &[("volume", 6.into())], vec![Some(tone.clone())]), 0);
        let (t0, t1) = (pcm(&tone), pcm(&louder));
        assert!((t1.ch[0][100] / t0.ch[0][100] - 1.9953).abs() < 1e-3);
        let eqd = pcm(&one(run(Op::Equalizer, &eq, vec![Some(tone.clone())]), 0));
        assert_eq!(eqd.len(), 44100);
        let trimmed = pcm(&one(run(Op::TrimAudio, &[("start_index", (-0.25).into()), ("duration", 10.0.into())], vec![Some(tone.clone())]), 0));
        assert_eq!(trimmed.len(), 11025);
        assert_eq!(trimmed.ch[0][0], t0.ch[0][44100 - 11025]);
        let split = run(Op::SplitAudio, &[], vec![Some(tone.clone())]);
        let (l, r) = (split.outs[0].clone().unwrap(), split.outs[1].clone().unwrap());
        assert_eq!(pcm(&r).ch, vec![t0.ch[1].clone()]);
        let joined = pcm(&one(run(Op::JoinAudio, &[], vec![Some(l), Some(r)]), 0));
        assert_eq!(joined, t0);
        // (22.05 kHz silence brought up to 44.1 kHz, put before)
        let cat = pcm(&one(run(Op::ConcatAudio, &[("direction", "前面".into())], vec![Some(tone.clone()), Some(silence.clone())]), 0));
        assert_eq!((cat.rate, cat.len()), (44100, 66150 + 44100));
        assert_eq!(cat.ch[0][66150 + 7], t0.ch[0][7]);
        let mixed = pcm(&one(run(Op::MergeAudio, &[("merge_method", "相加".into())], vec![Some(tone.clone()), Some(louder.clone())]), 0));
        assert!(mixed.ch.iter().flatten().all(|v| v.abs() <= 1.0));
        for (fmt, q) in [("flac", ""), ("mp3", "V0"), ("mp3", "128k"), ("opus", "64k")] {
            let o = run(Op::SaveAudio, &[("format", fmt.into()), ("mp3_quality", q.into()), ("opus_quality", q.into()), ("prefix", "audio/t".into())], vec![Some(tone.clone())]);
            let Shown::Video(f) = &o.shown[0] else { panic!() };
            assert!(f.extension().unwrap() == fmt && std::fs::metadata(f).unwrap().len() > 1000, "{f:?}");
            assert_eq!(audio_info(&bin, f).unwrap().1, 2);
        }
        // ---- video
        let img = Data::Image(imgs.iter().cloned().map(super::super::Px::rgba).collect());
        let video = one(run(Op::CreateVideo, &[("fps", 12.into()), ("codec", "h264".into())], vec![Some(img.clone()), Some(tone.clone())]), 0);
        let Data::Video(v) = &video else { panic!() };
        assert_eq!(frame_total(&bin, &v[0].0), Some(24));
        for codec in ["av1", "vp9", "prores"] {
            let o = one(run(Op::CreateVideo, &[("fps", 8.into()), ("codec", codec.into())], vec![Some(img.clone()), None]), 0);
            let Data::Video(o) = o else { panic!() };
            assert_eq!(frame_total(&bin, &o[0].0), Some(24), "{codec}");
        }
        let parts = run(Op::VideoParts, &[], vec![Some(video.clone())]);
        let Some(Data::Image(frames)) = &parts.outs[0] else { panic!() };
        assert_eq!((frames.len(), frames[0].to_rgba().dimensions()), (24, (80, 64)));
        assert!(matches!(&parts.outs[2], Some(Data::Number(f)) if f == &vec![12.0]));
        assert!((pcm(parts.outs[1].as_ref().unwrap()).len() as i64 - 44100).abs() < 2048);
        let count = |d: &Data| match d {
            Data::Video(v) => frame_total(&bin, &v[0].0).unwrap(),
            _ => panic!(),
        };
        let trimmed = one(run(Op::TrimVideo, &[("start_time", (-1.0).into()), ("duration", 0.0.into())], vec![Some(video.clone())]), 0);
        assert_eq!(count(&trimmed), 12);
        let cropped = one(run(Op::CropVideo, &[("x", 10.into()), ("y", 4.into()), ("width", 30.into()), ("height", 0.into())], vec![Some(video.clone())]), 0);
        let Data::Video(c) = &cropped else { panic!() };
        assert_eq!(probe(&bin, &c[0].0, "v:0", "stream=width,height").unwrap(), "30,60");
        let joined = one(run(Op::ConcatVideo, &[], vec![Some(video.clone()), Some(cropped.clone())]), 0);
        assert_eq!(count(&joined), 48);
        let sampled = one(run(Op::SampleFrames, &[("num_frames", 5.into()), ("strategy", "均匀".into()), ("seed", 0.into())], vec![Some(video.clone())]), 0);
        assert_eq!(count(&sampled), 5);
        let ranged = one(run(Op::FrameRange, &[("start_frame", 6.into()), ("length", 10.into())], vec![Some(video.clone())]), 0);
        assert_eq!(count(&ranged), 10);
        for (container, codec) in [("mp4", "自动"), ("mkv", "自动"), ("webm", "自动"), ("mov", "自动"), ("webm", "av1"), ("mp4", "h264")] {
            let o = run(Op::SaveVideo, &[("container", container.into()), ("codec", codec.into()), ("crf", 30.into()), ("prefix", "video/t".into())], vec![Some(video.clone())]);
            let Shown::Video(f) = &o.shown[0] else { panic!() };
            assert_eq!(frame_total(&bin, f), Some(24), "{container} {codec}");
        }
        // ---- animated WebP and PNG
        for (fmt, lossless) in [("webp", true), ("webp", false), ("png", false)] {
            let o = run(Op::SaveAnimated, &[("format", fmt.into()), ("fps", 6.into()), ("lossless", lossless.into()), ("quality", 80.into()), ("compress_level", 4.into()), ("prefix", "anim/t".into())], vec![Some(img.clone())]);
            let f = match &o.shown[0] {
                Shown::Video(f) | Shown::Picture(_, _, _, Some(f)) => f.clone(),
                _ => panic!("{fmt}"),
            };
            if fmt == "webp" {
                let b = std::fs::read(&f).unwrap();
                assert_eq!((&b[..4], &b[8..12]), (&b"RIFF"[..], &b"WEBP"[..]));
                assert_eq!(b.windows(4).filter(|w| *w == b"ANMF").count(), 24, "webp lossless {lossless}");
            } else {
                assert_eq!(frame_total(&bin, &f), Some(24), "{fmt}");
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
