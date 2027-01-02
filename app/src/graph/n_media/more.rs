//! The audio nodes whose work is done here (`dsp`): a WAV is read without ffmpeg, anything else by it.

use std::path::{Path, PathBuf};

use image::{GrayImage, Rgba, RgbaImage};
use serde_json::Value;

use super::super::defs::number_text;
use super::super::local::{Dirs, LocalOut, Nums, cyc, image_out, num_of, parse_color, str_of};
use super::super::{Data, Do, Params};
use super::dsp::{self, Pass};
use super::{Pcm, audios, load_pcm, need_ffmpeg, out, write_pcm};

pub(super) const TRACKS: [&str; 8] = ["音频1", "音频2", "音频3", "音频4", "音频5", "音频6", "音频7", "音频8"];
const LEVELS: [(&str, &str); 8] = [("db_1", "音量1（dB）"), ("db_2", "音量2（dB）"), ("db_3", "音量3（dB）"), ("db_4", "音量4（dB）"), ("db_5", "音量5（dB）"), ("db_6", "音量6（dB）"), ("db_7", "音量7（dB）"), ("db_8", "音量8（dB）")];
/// Mix Audio's ways to put them together, how long it is, and what is done where it is over full scale.
const MERGES: &[&str] = &["相加", "平均", "相减", "相乘"];
const LENGTHS: &[&str] = &["最长", "最短", "第一段"];
const PEAKS: &[&str] = &["限幅", "归一化"];
const CURVES: &[&str] = &["等功率", "线性"];
pub(super) const CHANNELS: &[&str] = &["不变", "单声道", "立体声"];
const PASSES: &[&str] = &["低通", "高通", "带通", "带阻"];
const SLOPES: &[&str] = &["12 dB", "24 dB", "48 dB"];
const AXES: &[&str] = &["对数", "线性"];

/// A WAV's samples: whole numbers of 8 to 32 bits, or floats (none: something else).
pub fn read_wav(b: &[u8]) -> Option<Pcm> {
    if b.get(..4)? != b"RIFF" || b.get(8..12)? != b"WAVE" {
        return None;
    }
    let n16 = |at: usize| b.get(at..at + 2).map(|v| u16::from_le_bytes([v[0], v[1]]));
    let n32 = |at: usize| b.get(at..at + 4).map(|v| u32::from_le_bytes([v[0], v[1], v[2], v[3]]));
    let (mut at, mut form) = (12, None);
    while let Some(len) = n32(at + 4) {
        let from = at + 8;
        match &b[at..at + 4] {
            b"fmt " => {
                let kind = n16(from)?;
                // (the long form names its kind further on)
                let kind = if kind == 0xFFFE { n16(from + 24)? } else { kind };
                form = Some((kind, n16(from + 2)?.max(1) as usize, n32(from + 4)?, n16(from + 14)? as usize / 8));
            }
            b"data" => {
                let (kind, ch, rate, wide) = form?;
                let data = &b[from..from.saturating_add(len as usize).min(b.len())];
                let one = |v: &[u8]| -> f32 {
                    match (kind, wide) {
                        (3, 4) => f32::from_le_bytes([v[0], v[1], v[2], v[3]]),
                        (3, _) => f64::from_le_bytes([v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]]) as f32,
                        (_, 1) => (f32::from(v[0]) - 128.0) / 128.0,
                        (_, 2) => f32::from(i16::from_le_bytes([v[0], v[1]])) / 32768.0,
                        (_, 3) => (i32::from_le_bytes([0, v[0], v[1], v[2]]) >> 8) as f32 / 8_388_608.0,
                        _ => i32::from_le_bytes([v[0], v[1], v[2], v[3]]) as f32 / 2_147_483_648.0,
                    }
                };
                if !matches!((kind, wide), (1, 1..=4) | (3, 4 | 8)) || rate == 0 {
                    return None;
                }
                let mut p = Pcm { rate, ch: vec![Vec::with_capacity(data.len() / wide / ch); ch] };
                for f in data.chunks_exact(wide * ch) {
                    p.ch.iter_mut().zip(f.chunks_exact(wide)).for_each(|(c, v)| c.push(one(v)));
                }
                return Some(p);
            }
            _ => {}
        }
        at = from + (len as usize + 1) / 2 * 2;
    }
    None
}

/// A file's samples: a WAV's read here, anything else by ffmpeg.
pub fn read(file: &Path) -> Result<Pcm, String> {
    use std::io::Read;
    let mut head = [0u8; 12];
    let wav = std::fs::File::open(file).and_then(|mut f| f.read_exact(&mut head)).is_ok() && &head[..4] == b"RIFF";
    if let Some(p) = wav.then(|| std::fs::read(file).ok()).flatten().and_then(|b| read_wav(&b)) {
        return Ok(p);
    }
    load_pcm(&need_ffmpeg()?, file, None)
}

pub fn run(op: Do, nums: &Nums, ins: &[Option<Data>], dirs: &Dirs) -> Result<LocalOut, String> {
    run_op(op, nums, ins, dirs)
}

fn flag(p: &Params, k: &str) -> bool {
    p.get(k).and_then(Value::as_bool).unwrap_or(false)
}
fn at(p: &Params, k: &str, of: &[&str]) -> usize {
    let v = str_of(p, k);
    of.iter().position(|x| *x == v).unwrap_or(0)
}

fn channels(p: Pcm, n: usize) -> Pcm {
    match (n, p.ch.len()) {
        (1, 2..) => Pcm { rate: p.rate, ch: vec![dsp::mono(&p)] },
        (2, 1) => Pcm { rate: p.rate, ch: vec![p.ch[0].clone(), p.ch[0].clone()] },
        // (more than two: into the middle, both sides alike)
        (2, 3..) => {
            let m = dsp::mono(&p);
            Pcm { rate: p.rate, ch: vec![m.clone(), m] }
        }
        _ => p,
    }
}

fn run_op(op: Do, nums: &Nums, ins: &[Option<Data>], dirs: &Dirs) -> Result<LocalOut, String> {
    let list = || audios(ins, 0, "音频");
    // (one audio in, any number out, item by item)
    let each = |f: &dyn Fn(Pcm, &Params) -> Result<Vec<Pcm>, String>| -> Result<LocalOut, String> {
        let a = list()?;
        let mut made: Vec<(PathBuf, u64)> = Vec::new();
        for k in 0..a.len().max(nums.len()) {
            for p in f(read(&cyc(&a, k).0)?, &nums.params(k))? {
                made.push(write_pcm(&p, dirs)?);
            }
        }
        out(vec![Some(Data::Audio(made))])
    };
    let pictures = |f: &dyn Fn(&Pcm, &Params) -> Result<RgbaImage, String>| -> Result<LocalOut, String> {
        let a = list()?;
        let made = (0..a.len().max(nums.len())).map(|k| f(&read(&cyc(&a, k).0)?, &nums.params(k))).collect::<Result<Vec<_>, _>>()?;
        out(vec![image_out(made)])
    };
    match op {
        Do::TrimSilence => each(&|a, p| {
            let t = dsp::trimmed(&a, num_of(p, "threshold"), num_of(p, "keep"), flag(p, "inside").then(|| num_of(p, "longest")));
            if t.len() == 0 { Err("整段都是静音".into()) } else { Ok(vec![t]) }
        }),
        Do::SplitAtSilence => each(&|a, p| {
            let v = dsp::split(&a, num_of(p, "threshold"), num_of(p, "pause"), num_of(p, "least"));
            if v.is_empty() { Err("整段都是静音".into()) } else { Ok(v) }
        }),
        Do::NormalizeLoudness => each(&|mut a, p| {
            if dsp::normalize(&mut a, num_of(p, "lufs"), num_of(p, "ceiling")) { Ok(vec![a]) } else { Err("太短或没有声音，量不出响度".into()) }
        }),
        Do::FadeAudio => each(&|mut a, p| {
            let n = a.len();
            let span = |k: &str| ((num_of(p, k) * f64::from(a.rate)) as usize).min(n);
            let (i, o, even) = (span("fade_in"), span("fade_out"), at(p, "curve", CURVES) == 1);
            let shape = |t: f32| if even { t } else { (t * std::f32::consts::FRAC_PI_2).sin() };
            for c in &mut a.ch {
                (0..i).for_each(|k| c[k] *= shape(k as f32 / i as f32));
                (0..o).for_each(|k| c[n - 1 - k] *= shape(k as f32 / o as f32));
            }
            Ok(vec![a])
        }),
        Do::AudioVolume => each(&|mut a, p| {
            let db = num_of(p, "volume");
            if db != 0.0 {
                dsp::gain(&mut a, db);
            }
            Ok(vec![a])
        }),
        Do::AudioSpeed => each(&|a, p| {
            let s = num_of(p, "speed").max(0.01);
            let a = if flag(p, "keep_pitch") { dsp::stretch(&a, s) } else { dsp::faster(&a, s) };
            Ok(vec![dsp::pitch(&a, num_of(p, "half_tones"))])
        }),
        Do::ResampleAudio => each(&|a, p| Ok(vec![dsp::resample(&channels(a, at(p, "channels", CHANNELS)), num_of(p, "sample_rate").max(1.0) as u32)])),
        Do::FilterAudio => each(&|mut a, p| {
            let kind = [Pass::Low, Pass::High, Pass::Band, Pass::Notch][at(p, "kind", PASSES)];
            let qs = if matches!(kind, Pass::Low | Pass::High) { dsp::sections(2 << at(p, "slope", SLOPES)) } else { vec![num_of(p, "q")] };
            dsp::pass(&mut a, kind, num_of(p, "freq"), &qs);
            Ok(vec![a])
        }),
        Do::DenoiseAudio => each(&|a, p| Ok(vec![dsp::denoise(&a, num_of(p, "db"))])),
        Do::AudioMix => {
            let tracks: Vec<(usize, Vec<(PathBuf, u64)>)> = (0..TRACKS.len()).filter_map(|i| Some((i, audios(ins, i, "").ok()?))).collect();
            if tracks.is_empty() {
                return Err("少音频".into());
            }
            let n = tracks.iter().map(|t| t.1.len()).max().unwrap_or(0).max(nums.len());
            let made = (0..n)
                .map(|k| {
                    let p = nums.params(k);
                    let all = tracks.iter().map(|(i, v)| Ok((num_of(&p, LEVELS[*i].0), read(&cyc(v, k).0)?))).collect::<Result<Vec<_>, String>>()?;
                    let how = Mixed { method: at(&p, "method", MERGES), length: at(&p, "length", LENGTHS), again: flag(&p, "again"), scaled: at(&p, "peaks", PEAKS) == 1 };
                    write_pcm(&mix(all, &how), dirs)
                })
                .collect::<Result<Vec<_>, _>>()?;
            out(vec![Some(Data::Audio(made))])
        }
        Do::AudioInfo => {
            let mut rows: [Vec<f64>; 6] = Default::default();
            let mut texts = Vec::new();
            for (path, _) in list()? {
                let a = read(&path)?;
                let (long, loud, high, beat) = (a.len() as f64 / f64::from(a.rate), dsp::loudness(&a), 20.0 * f64::from(dsp::true_peak(&a)).max(1e-10).log10(), dsp::tempo(&a));
                let short = |v: f64| number_text((v * 10.0).round() / 10.0);
                let mut words = vec![format!("{} 秒，{} Hz，{} 声道", number_text((long * 100.0).round() / 100.0), a.rate, a.ch.len()), format!("峰值 {} dB", short(high))];
                words.extend(loud.map(|l| format!("响度 {} LUFS", short(l))));
                words.extend(beat.map(|b| format!("{} BPM", short(b))));
                texts.push(words.iter().map(|w| crate::i18n::tr(w).to_string()).collect::<Vec<_>>().join("\n"));
                // (what cannot be told: silence is as soft as it gets, no beat is 0)
                for (r, v) in rows.iter_mut().zip([long, f64::from(a.rate), a.ch.len() as f64, loud.unwrap_or(-70.0), high, beat.unwrap_or(0.0)]) {
                    r.push(v);
                }
            }
            Ok(LocalOut { outs: rows.into_iter().map(|r| Some(Data::Number(r))).chain([Some(Data::Text(texts))]).collect(), shown: Vec::new(), texts: Vec::new() })
        }
        Do::Waveform => pictures(&|a, p| Ok(waveform(a, num_of(p, "width") as u32, num_of(p, "height") as u32, parse_color(&str_of(p, "font_color"))?, parse_color(&str_of(p, "background"))?))),
        Do::Spectrogram => pictures(&|a, p| Ok(spectrogram(a, num_of(p, "width") as u32, num_of(p, "height") as u32, at(p, "axis", AXES) == 0, num_of(p, "top"), num_of(p, "range").max(1.0) as f32))),
        _ => Err("这个节点不在本机做".into()),
    }
}

/// How tracks are mixed: `MERGES`, `LENGTHS`, whether shorter ones go round, and whether all of it is scaled down to full scale where it is
/// over it (else what is over is held down, and the rest stays as it is).
struct Mixed {
    method: usize,
    length: usize,
    again: bool,
    scaled: bool,
}

/// Tracks laid over each other, each this many dB up or down, at the highest rate among them.
fn mix(all: Vec<(f64, Pcm)>, how: &Mixed) -> Pcm {
    let rate = all.iter().map(|t| t.1.rate).max().unwrap_or(44100);
    let wide = all.iter().map(|t| t.1.ch.len()).max().unwrap_or(1);
    let all: Vec<(f32, Pcm)> = all.into_iter().map(|(db, p)| (10f64.powf(db / 20.0) as f32, dsp::resample(&p, rate))).collect();
    let long = all.iter().map(|t| t.1.len());
    let n = match how.length {
        0 => long.max(),
        1 => long.min(),
        _ => all.first().map(|t| t.1.len()),
    };
    let mut out = Pcm { rate, ch: vec![vec![0.0; n.unwrap_or(0)]; wide] };
    // (one with nothing in it takes no part)
    for (i, (k, p)) in all.iter().filter(|t| t.1.len() > 0).enumerate() {
        for (c, to) in out.ch.iter_mut().enumerate() {
            let from = &p.ch[c.min(p.ch.len() - 1)];
            for (t, a) in to.iter_mut().enumerate() {
                let b = if how.again { from[t % from.len()] } else { from.get(t).copied().unwrap_or(0.0) } * k;
                match how.method {
                    _ if i == 0 => *a = b,
                    2 => *a -= b,
                    3 => *a *= b,
                    _ => *a += b,
                }
            }
        }
    }
    let used = all.iter().filter(|t| t.1.len() > 0).count();
    if how.method == 1 && used > 1 {
        out.ch.iter_mut().flatten().for_each(|v| *v /= used as f32);
    }
    let high = dsp::peak(&out);
    if !how.scaled {
        dsp::limit(&mut out, 0.99);
    } else if high > 1.0 {
        out.ch.iter_mut().flatten().for_each(|v| *v /= high);
    }
    out
}

fn waveform(a: &Pcm, w: u32, h: u32, ink: [u8; 3], ground: [u8; 3]) -> RgbaImage {
    let mut img = RgbaImage::from_pixel(w, h, Rgba([ground[0], ground[1], ground[2], 255]));
    let rows = a.ch.len().max(1);
    let tall = h as f32 / rows as f32;
    let mut cover = GrayImage::new(w, h);
    for (r, c) in a.ch.iter().enumerate() {
        let mid = (r as f32 + 0.5) * tall;
        let y = |v: f32| mid - v.clamp(-1.0, 1.0) * tall * 0.47;
        for x in 0..w {
            let (from, to) = ((x as u64 * c.len() as u64 / u64::from(w)) as usize, ((x as u64 + 1) * c.len() as u64 / u64::from(w)) as usize);
            let s = &c[from.min(c.len())..to.max(from + 1).min(c.len())];
            let (lo, hi, sum) = s.iter().fold((0f32, 0f32, 0f32), |(l, h, s), v| (l.min(*v), h.max(*v), s + v * v));
            let even = (sum / s.len().max(1) as f32).sqrt();
            // (the peaks light, what is loud all through solid)
            for (a, b, k) in [(y(hi) - 0.5, y(lo) + 0.5, 0.45), (y(even), y(-even), 1.0)] {
                for py in a.max(0.0).floor() as u32..(b.ceil().max(0.0) as u32).min(h) {
                    let on = (b.min(py as f32 + 1.0) - a.max(py as f32)).clamp(0.0, 1.0) * k * 255.0;
                    let p = cover.get_pixel_mut(x, py);
                    p[0] = p[0].max(on as u8);
                }
            }
        }
    }
    for (p, c) in img.pixels_mut().zip(cover.pixels()) {
        let k = f32::from(c[0]) / 255.0;
        (0..3).for_each(|i| p[i] = (f32::from(ground[i]) * (1.0 - k) + f32::from(ink[i]) * k).round() as u8);
    }
    img
}

/// From dark over violet and orange to near white.
fn heat(v: f32) -> [u8; 3] {
    const STOPS: [[f32; 3]; 6] = [[6.0, 5.0, 14.0], [59.0, 15.0, 111.0], [140.0, 41.0, 129.0], [222.0, 73.0, 104.0], [254.0, 159.0, 109.0], [252.0, 253.0, 191.0]];
    let t = v.clamp(0.0, 1.0) * 5.0;
    let i = (t as usize).min(4);
    std::array::from_fn(|c| (STOPS[i][c] + (STOPS[i + 1][c] - STOPS[i][c]) * (t - i as f32)).round() as u8)
}

fn spectrogram(a: &Pcm, w: u32, h: u32, log: bool, top: f64, range: f32) -> RgbaImage {
    const SIZE: usize = 4096;
    let s = dsp::spectra(&dsp::mono(a), SIZE, w as usize);
    let half = f64::from(a.rate) / 2.0;
    let top = if top > 0.0 { top.min(half) } else { half };
    let low = 30f64.min(top / 4.0);
    // (the frequency at an edge between rows, as a place among the transform's)
    let edge = |y: f64| {
        let t = 1.0 - y / f64::from(h);
        let f = if log { low * (top / low).powf(t) } else { top * t };
        f / half * (SIZE / 2) as f64
    };
    let rows: Vec<(f64, f64)> = (0..h).map(|y| (edge(f64::from(y) + 1.0), edge(f64::from(y)))).collect();
    let most = s.iter().flatten().fold(1e-9f32, |m, v| m.max(*v));
    RgbaImage::from_fn(w, h, |x, y| {
        let (lo, hi) = rows[y as usize];
        let col = &s[x as usize];
        // (a row of many: the loudest of them; one between two: a line between)
        let v = if hi - lo > 1.0 {
            col[lo as usize..=(hi as usize).min(SIZE / 2)].iter().fold(0f32, |m, v| m.max(*v))
        } else {
            let m = (lo + hi) / 2.0;
            let i = (m as usize).min(SIZE / 2 - 1);
            col[i] + (col[i + 1] - col[i]) * (m - i as f64) as f32
        };
        let c = heat(1.0 + 20.0 * (v / most).max(1e-9).log10() / range);
        Rgba([c[0], c[1], c[2], 255])
    })
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn dirs() -> Dirs {
        let d = std::env::temp_dir().join(format!("korat-sound-{}-{}", std::process::id(), fastrand::u64(..)));
        Dirs { outputs: d.join("output"), temp: d.join("temp"), inputs: d.join("input"), origin: None }
    }
    fn run(op: Do, kv: &[(&str, Value)], ins: Vec<Option<Data>>, d: &Dirs) -> Result<LocalOut, String> {
        let mut p: Params = kv.iter().map(|(k, v)| ((*k).to_owned(), v.clone())).collect();
        let def = crate::graph::def(op);
        for w in &def.widgets {
            p.entry(w.key().to_owned()).or_insert(w.default_value());
        }
        let mut ins = ins;
        ins.resize(def.inputs.len(), None);
        crate::graph::local::run_local(op, &p, &ins, Default::default(), d)
    }
    fn sound(p: &Pcm, d: &Dirs) -> Data {
        Data::Audio(vec![write_pcm(p, d).unwrap()])
    }
    fn made(o: Result<LocalOut, String>) -> Vec<Pcm> {
        let Some(Data::Audio(v)) = &o.unwrap().outs[0] else { panic!() };
        v.iter().map(|(p, _)| read(p).unwrap()).collect()
    }

    /// Two tones with a pause between them, in two channels.
    fn talk() -> Pcm {
        let c: Vec<f32> = (0..66150).map(|i| if (22050..44100).contains(&i) { 0.0 } else { (i as f32 * 0.06).sin() * 0.4 }).collect();
        Pcm { rate: 22050, ch: vec![c.iter().map(|v| v * 0.5).collect(), c] }
    }

    #[test]
    fn wavs_are_read_here() {
        let p = Pcm { rate: 8000, ch: vec![vec![0.0, 1.0, -0.25], vec![-1.0, 0.5, 0.25]] };
        assert_eq!(read_wav(&super::super::wav_bytes(&p)), Some(p));
        // (16 bits, with a chunk of an odd length before the samples)
        let mut b = b"RIFF\0\0\0\0WAVEfmt \x10\0\0\0\x01\0\x01\0\x40\x1f\0\0\x80\x3e\0\0\x02\0\x10\0LIST\x03\0\0\0abc\0data\x04\0\0\0".to_vec();
        b.extend([0x00, 0x40, 0x00, 0x80]);
        assert_eq!(read_wav(&b), Some(Pcm { rate: 8000, ch: vec![vec![0.5, -1.0]] }));
        assert_eq!(read_wav(b"RIFF1234WAVE"), None);
        assert_eq!(read_wav(b"ID3"), None);
    }

    #[test]
    fn sounds_go_through() {
        let d = dirs();
        let a = sound(&talk(), &d);
        let one = |op: Do, kv: &[(&str, Value)]| made(run(op, kv, vec![Some(a.clone())], &d)).remove(0);
        let short = one(Do::TrimSilence, &[("inside", json!(true)), ("longest", json!(0.2)), ("keep", json!(0.0))]);
        assert!((short.len() as i64 - 44100 - 4410).abs() < 500, "{}", short.len());
        assert_eq!(made(run(Do::SplitAtSilence, &[("least", json!(0.5))], vec![Some(a.clone())], &d)).len(), 2);
        assert!((dsp::loudness(&one(Do::NormalizeLoudness, &[("lufs", json!(-20.0))])).unwrap() + 20.0).abs() < 0.1);
        let f = one(Do::FadeAudio, &[("fade_in", json!(1.0)), ("curve", json!("线性"))]);
        assert!(f.ch[1][11025..11100].iter().fold(0f32, |m, v| m.max(v.abs())) < 0.21);
        // (faster and at another pitch: together what they are one after the other)
        assert_eq!(one(Do::AudioSpeed, &[]), talk(), "as it was");
        for (kv, was) in [
            (vec![("speed", json!(2.0))], dsp::stretch(&talk(), 2.0)),
            (vec![("speed", json!(2.0)), ("keep_pitch", json!(false))], dsp::faster(&talk(), 2.0)),
            (vec![("half_tones", json!(-3.0))], dsp::pitch(&talk(), -3.0)),
            (vec![("speed", json!(1.5)), ("half_tones", json!(2.0))], dsp::pitch(&dsp::stretch(&talk(), 1.5), 2.0)),
        ] {
            assert_eq!(one(Do::AudioSpeed, &kv), was, "{kv:?}");
        }
        assert_eq!(one(Do::AudioVolume, &[]), talk());
        assert!((one(Do::AudioVolume, &[("volume", json!(6.0))]).ch[1][100] / talk().ch[1][100] - 1.9953).abs() < 1e-3);
        assert_eq!(one(Do::Equalizer, &[]), talk());
        // ---- its last quarter of a second; both sides, and together again; silence
        let end = one(Do::TrimAudio, &[("start_index", json!(-0.25))]);
        assert_eq!((end.len(), end.ch[1][5000]), (5512, talk().ch[1][66150 - 5512 + 5000]));
        let sides = run(Do::SplitAudio, &[], vec![Some(a.clone())], &d).unwrap().outs;
        assert_eq!(made(run(Do::JoinAudio, &[], sides.clone(), &d)).remove(0), talk());
        let left = run(Do::SplitAudio, &[], vec![sides[0].clone()], &d).unwrap().outs;
        assert_eq!(made(run(Do::JoinAudio, &[], left, &d)).remove(0).ch, [talk().ch[0].clone(), talk().ch[0].clone()], "one channel is on both sides");
        let e = made(run(Do::EmptyAudio, &[("duration", json!(1.5)), ("sample_rate", json!(22050)), ("channels", json!("单声道"))], vec![], &d)).remove(0);
        assert_eq!((e.rate, &e.ch), (22050, &vec![vec![0.0; 33075]]));
        // (every item of every input, one after another)
        let two = Data::Audio([&e, &talk()].map(|p| write_pcm(p, &d).unwrap()).to_vec());
        let all = made(run(Do::AudioConcat, &[], vec![Some(two), Some(a.clone())], &d));
        assert_eq!((all.len(), all[0].ch.len(), all[0].len()), (1, 2, 33075 + 66150 * 2));
        assert_eq!(all[0].ch[1][33075..33075 + 66150], talk().ch[1]);
        let r = one(Do::ResampleAudio, &[("sample_rate", json!(16000)), ("channels", json!("单声道"))]);
        assert_eq!((r.rate, r.ch.len(), r.len()), (16000, 1, 48000));
        assert!(dsp::peak(&one(Do::FilterAudio, &[("kind", json!("高通")), ("freq", json!(5000)), ("slope", json!("48 dB"))])) < 0.1);
        assert_eq!(one(Do::DenoiseAudio, &[]).len(), 66150);
        let quiet = sound(&Pcm { rate: 44100, ch: vec![vec![0.1; 44100]] }, &d);
        let m = made(run(Do::AudioMix, &[("db_2", json!(-20.0)), ("length", json!("第一段")), ("again", json!(true))], vec![Some(a.clone()), Some(quiet)], &d)).remove(0);
        assert_eq!((m.rate, m.ch.len(), m.len()), (44100, 2, 132300));
        assert!((m.ch[0][66150] - 0.01).abs() < 1e-3, "the short one goes round: {}", m.ch[0][66150]);
        assert!(run(Do::TrimSilence, &[], vec![Some(sound(&Pcm { rate: 8000, ch: vec![vec![0.0; 8000]] }, &d))], &d).is_err());
        let i = run(Do::AudioInfo, &[], vec![Some(a.clone())], &d).unwrap();
        assert!(matches!(&i.outs[0], Some(Data::Number(v)) if *v == [3.0]) && matches!(&i.outs[6], Some(Data::Text(t)) if t[0].contains("22050 Hz")));
        for op in [Do::Waveform, Do::Spectrogram] {
            let o = run(op, &[("width", json!(120)), ("height", json!(60))], vec![Some(a.clone())], &d).unwrap();
            let Some(Data::Image(v)) = &o.outs[0] else { panic!() };
            let p = v[0].to_rgba();
            let bright = |x0: u32, x1: u32| (x0..x1).flat_map(|x| (0..60).map(move |y| (x, y))).map(|(x, y)| u32::from(p.get_pixel(x, y)[0])).sum::<u32>();
            assert!(p.dimensions() == (120, 60) && bright(0, 30) > 3 * bright(48, 72), "{op:?}");
        }
    }

    /// Mix Audio does what the two nodes before it did, to the sample: Merge Audio (two, as long as the first, scaled down as a whole) and
    /// Mix Audio Tracks (up to eight, a level each, held under full scale). Here they are as they were.
    #[test]
    fn a_mix_is_what_it_was() {
        fn merged(a: &Pcm, b: &Pcm, method: usize) -> Pcm {
            let chans = a.ch.len().max(b.ch.len());
            let mut out: Vec<Vec<f32>> = (0..chans)
                .map(|c| {
                    let (x, y) = (&a.ch[c.min(a.ch.len() - 1)], &b.ch[c.min(b.ch.len() - 1)]);
                    (0..a.len())
                        .map(|i| {
                            let (p, q) = (x[i], y.get(i).copied().unwrap_or(0.0));
                            [p + q, (p + q) / 2.0, p - q, p * q][method]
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
        fn tracks(all: &[(f64, Pcm)], first: bool, again: bool) -> Pcm {
            let (rate, wide) = (all[0].1.rate, all.iter().map(|t| t.1.ch.len()).max().unwrap());
            let n = if first { all[0].1.len() } else { all.iter().map(|t| t.1.len()).max().unwrap() };
            let mut out = Pcm { rate, ch: vec![vec![0.0; n]; wide] };
            for (db, p) in all {
                let k = 10f64.powf(db / 20.0) as f32;
                for (c, to) in out.ch.iter_mut().enumerate() {
                    let from = &p.ch[c.min(p.ch.len() - 1)];
                    if again { to.iter_mut().zip(from.iter().cycle()).for_each(|(a, b)| *a += b * k) } else { to.iter_mut().zip(from).for_each(|(a, b)| *a += b * k) }
                }
            }
            dsp::limit(&mut out, 0.99);
            out
        }
        let wave = |n: usize, f: f32, k: f32| (0..n).map(|i| (i as f32 * f).sin() * k).collect::<Vec<_>>();
        let (a, b) = (Pcm { rate: 8000, ch: vec![wave(4000, 0.05, 0.8), wave(4000, 0.07, 0.6)] }, Pcm { rate: 8000, ch: vec![wave(2500, 0.03, 0.7)] });
        let how = |method, length, again, scaled| Mixed { method, length, again, scaled };
        for (x, y) in [(&a, &b), (&b, &a)] {
            for method in 0..4 {
                assert_eq!(mix(vec![(0.0, x.clone()), (0.0, y.clone())], &how(method, 2, false, true)), merged(x, y, method), "{}", MERGES[method]);
            }
            for (first, again) in [(false, false), (true, false), (false, true), (true, true)] {
                let all = vec![(3.0, x.clone()), (-6.0, y.clone()), (0.0, x.clone())];
                assert_eq!(mix(all.clone(), &how(0, if first { 2 } else { 0 }, again, false)), tracks(&all, first, again));
            }
        }
        assert!(dsp::peak(&mix(vec![(6.0, a.clone()), (6.0, a.clone())], &how(0, 0, false, false))) <= 0.99);
        assert_eq!(mix(vec![(0.0, a.clone()), (0.0, b.clone())], &how(0, 1, false, false)).len(), 2500, "as long as the shortest");
        assert_eq!(mix(vec![(0.0, a.clone())], &how(1, 0, false, true)), a, "one alone is as it was");
    }

    /// Pictures to look at: `KORAT_SHOTS=<folder> cargo test sound_pictures -- --ignored`.
    #[test]
    #[ignore]
    fn sound_pictures() {
        let Some(dir) = std::env::var_os("KORAT_SHOTS").map(PathBuf::from) else { return };
        let rate = 44100;
        let c: Vec<f32> = (0..rate * 6)
            .map(|i| {
                let t = i as f32 / rate as f32;
                let beat = (t * 2.0).fract();
                ((t * t * 600.0 + t * 200.0) * std::f32::consts::TAU).sin() * 0.4 * (1.0 - beat) + (t * 110.0 * std::f32::consts::TAU).sin() * 0.3 * (t / 6.0)
            })
            .collect();
        let p = Pcm { rate, ch: vec![c.clone(), c.iter().map(|v| v * 0.4).collect()] };
        waveform(&p, 1024, 256, [94, 170, 255], [22, 23, 27]).save(dir.join("waveform.png")).unwrap();
        spectrogram(&p, 1024, 384, true, 0.0, 80.0).save(dir.join("spectrogram.png")).unwrap();
    }
}
