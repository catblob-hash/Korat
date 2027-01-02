//! Sounds as the previews have them: read (every kind something here has a reader for), drawn as a wave, and as a WAV for
//! the system to play. Also the ones that come without a head: raw samples, told by their type or name (`audio/L16`,
//! `pcm_24000`, `ulaw_8000`), are given one.

use std::path::Path;
use std::sync::Arc;

use korat_parts::audio::{self, DecodedAudio};
use image::{Rgba, RgbaImage};

/// A sound read: its wave, what is known of it.
pub struct Sound {
    /// The loudest of each piece of it, 0–1.
    wave: Vec<f32>,
    pub seconds: f64,
    pub rate: u32,
    pub channels: u16,
    /// For the player.
    pub wav: Arc<Vec<u8>>,
}

/// How long a sound may be to be read whole, packed or not.
const MOST: u64 = 48 << 20;
const MOST_RAW: u64 = 600 << 20;
/// The pieces its wave has.
const PIECES: usize = 2048;

pub fn load(path: &Path) -> Result<Sound, String> {
    let wrong = |e: String| format!("读不了 {}：{e}", path.display());
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or_default().to_ascii_lowercase();
    let size = std::fs::metadata(path).map_err(|e| wrong(e.to_string()))?.len();
    if size > if ["wav", "aif", "aiff", "aifc", "au", "snd", "caf"].contains(&ext.as_str()) { MOST_RAW } else { MOST } {
        return Err("太长，画不出波形".into());
    }
    let b = std::fs::read(path).map_err(|e| wrong(e.to_string()))?;
    // (samples without a head, told by the name alone)
    let b = match raw_of("", &path.file_name().unwrap_or_default().to_string_lossy()).filter(|_| ["pcm", "ulaw", "alaw"].contains(&ext.as_str()) && !b.starts_with(b"RIFF")) {
        Some(raw) => raw.wav(&b),
        None => b,
    };
    let a = au(&b)
        .or_else(|| audio::decode_audio(b, if ["pcm", "ulaw", "alaw"].contains(&ext.as_str()) { "wav" } else { &ext }))
        .or_else(|| by_ffmpeg(path))
        .filter(|a| !a.samples.is_empty() && a.rate > 0 && a.channels > 0)
        .ok_or("这种声音在这里听不了：装上 ffmpeg 再试")?;
    let peaks = audio::peaks(&a, PIECES);
    Ok(Sound { wave: peaks, seconds: a.duration(), rate: a.rate, channels: a.channels, wav: Arc::new(audio::encode_wav(&a)) })
}

/// What only ffmpeg reads (WMA; AMR and AC-3 where the system does not).
fn by_ffmpeg(path: &Path) -> Option<DecodedAudio> {
    let p = crate::graph::load_pcm(&crate::graph::ffmpeg()?, path, None).ok()?;
    let n = p.ch.first().map_or(0, Vec::len);
    Some(DecodedAudio { samples: (0..n).flat_map(|i| p.ch.iter().map(move |c| c[i])).collect(), channels: p.ch.len() as u16, rate: p.rate })
}

impl Sound {
    pub fn facts(&self) -> Vec<String> {
        let k = f64::from(self.rate) / 1000.0;
        let ways = match self.channels {
            1 => "单声道".to_owned(),
            2 => "立体声".to_owned(),
            n => format!("{n} 声道"),
        };
        vec![crate::look::clock(self.seconds as f32), format!("{k} kHz"), ways]
    }

    /// Its wave, on no ground of its own: it stands on what it is shown on, light or dark.
    pub fn render(&self, w: u32, h: u32) -> RgbaImage {
        let (w, h) = (w.clamp(1, 16384), h.clamp(1, 8192));
        let mut out = RgbaImage::new(w, h);
        let step = (h as f32 / 48.0).clamp(3.0, 9.0).round() as u32;
        let bars = (w / step).max(1);
        // (as loud as it gets fills the picture, but what is nearly silent stays low)
        let top = self.wave.iter().fold(0.05f32, |a, b| a.max(*b));
        for i in 0..bars {
            let (a, b) = (i as usize * self.wave.len() / bars as usize, (i as usize + 1) * self.wave.len() / bars as usize);
            let v = self.wave.get(a..b.max(a + 1)).unwrap_or_default().iter().fold(0.0f32, |a, b| a.max(*b)) / top;
            let tall = (v * h as f32 * 0.84).max(step as f32 * 0.5);
            let (y0, y1) = ((h as f32 - tall) / 2.0, (h as f32 + tall) / 2.0);
            for y in y0.floor() as u32..(y1.ceil() as u32).min(h) {
                let k = (y1.min(y as f32 + 1.0) - y0.max(y as f32)).clamp(0.0, 1.0);
                for x in i * step..(i * step + (step * 2 / 3).max(1)).min(w) {
                    out.put_pixel(x, y, Rgba([96, 165, 250, (k * 255.0).round() as u8]));
                }
            }
        }
        out
    }
}

// ---------------------------------------------------------------- without a head, or an old one

/// How a sample is kept.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Sample {
    /// Whole numbers of 8 (from 0 to 255), 16, 24 or 32 bits.
    Whole(u8),
    /// Of 8 bits, about 0.
    Signed8,
    Float,
    Double,
    MuLaw,
    ALaw,
}

/// Samples without a head: how they are kept, big ends first or not (none: not said), how many a second, how many at once.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Raw {
    pub sample: Sample,
    pub big: Option<bool>,
    pub rate: Option<u32>,
    pub channels: Option<u16>,
}

/// Whether a type or a name says raw samples, and which: `audio/L16;rate=24000`, `audio/basic`, `pcm_16000`, `s16le`,
/// `ulaw_8000`, `raw-24khz-16bit-mono-pcm`, an ending (`.pcm`).
pub fn raw_of(mime: &str, name: &str) -> Option<Raw> {
    let mime = mime.to_ascii_lowercase();
    let name = name.split(['?', '#']).next().unwrap_or_default().rsplit('/').next().unwrap_or_default().to_ascii_lowercase();
    let (kind, says) = mime.split_once(';').unwrap_or((&mime, ""));
    let (kind, sound) = (kind.trim().strip_prefix("audio/").unwrap_or_default(), kind.trim());
    let mut out = Raw { sample: Sample::Whole(16), big: None, rate: None, channels: None };
    let mut is = false;
    // (a name's last part, or all of one that has no ending; a type's own name; what a type says after it)
    let ends = name.rsplit_once('.').map_or(name.as_str(), |(_, e)| e);
    let words = |s: &str| s.split(|c: char| !c.is_ascii_alphanumeric()).map(str::to_owned).collect::<Vec<_>>();
    // (a type that says another kind is right: a name only where it says nothing)
    let known = words(kind).iter().any(|w| ["pcm", "raw", "linear16", "ulaw", "mulaw", "pcmu", "basic", "alaw", "pcma", "g711", "l8", "l16", "l24", "s16le", "f32le"].contains(&w.as_str()));
    if !known && !["", "application/octet-stream", "binary/octet-stream", "audio/*"].contains(&sound) {
        return None;
    }
    for (w, whole) in words(kind).iter().chain(&words(ends)).map(|w| (w, true)).chain(words(says).iter().map(|w| (w, false))) {
        let w = w.as_str();
        let sample = match w {
            "pcm" | "raw" | "linear" | "lpcm" => Some(out.sample),
            "ulaw" | "mulaw" | "pcmu" | "mulaw8" | "g711u" | "g711" => Some(Sample::MuLaw),
            // (RFC 2046: 8000 a second, one channel)
            "basic" if kind == "basic" => {
                (out.rate, out.channels) = (Some(8000), Some(1));
                Some(Sample::MuLaw)
            }
            "alaw" | "pcma" | "g711a" => Some(Sample::ALaw),
            "l8" | "u8" | "pcm8" => Some(Sample::Whole(8)),
            "s8" => Some(Sample::Signed8),
            "l16" | "s16" | "s16le" | "s16be" | "pcm16" | "linear16" | "int16" | "16bit" => Some(Sample::Whole(16)),
            "l24" | "s24" | "s24le" | "s24be" | "pcm24" | "int24" | "24bit" => Some(Sample::Whole(24)),
            "l32" | "s32" | "s32le" | "s32be" | "pcm32" | "int32" => Some(Sample::Whole(32)),
            "f32" | "f32le" | "f32be" | "float32" | "float" | "floating" => Some(Sample::Float),
            "f64" | "f64le" | "f64be" | "float64" => Some(Sample::Double),
            _ => None,
        };
        if let Some(s) = sample {
            out.sample = s;
            // (`encoding=float` of a sound that has a head says nothing of it; `16bit` in a file's name neither)
            is |= whole && !matches!(w, "16bit" | "24bit" | "float" | "floating" | "linear" | "u8" if kind.is_empty() && !name.contains("pcm") && !name.contains("raw"));
        }
        if w.ends_with("be") && w.len() == 5 || w == "big" {
            out.big = Some(true);
        } else if w.ends_with("le") && w.len() == 5 || w == "little" {
            out.big = Some(false);
        } else if w == "mono" || w == "stereo" {
            out.channels = Some(if w == "mono" { 1 } else { 2 });
        } else if let Some(k) = w.strip_suffix("khz").and_then(|k| k.parse::<u32>().ok()) {
            out.rate = Some(k * 1000);
        } else if whole && let Some(r) = w.strip_suffix("hz").unwrap_or(w).parse::<u32>().ok().filter(|r| (4000..=768_000).contains(r)) {
            out.rate = Some(r);
        }
    }
    let said = |k: &[&str]| says.split(';').find_map(|p| p.split_once('=').filter(|(n, _)| k.contains(&n.trim())).and_then(|(_, v)| v.trim().trim_matches('"').parse::<u32>().ok()));
    out.rate = said(&["rate", "samplerate", "sample_rate", "sample-rate"]).or(out.rate);
    out.channels = said(&["channels", "channel"]).and_then(|c| u16::try_from(c).ok()).or(out.channels);
    match said(&["bits", "bitdepth", "bit_depth", "bits_per_sample"]) {
        Some(b @ (8 | 16 | 24 | 32)) if matches!(out.sample, Sample::Whole(_)) => out.sample = Sample::Whole(b as u8),
        _ => {}
    }
    (is && (0..=768_000).contains(&out.rate.unwrap_or(1)) && out.rate != Some(0) && out.channels.is_none_or(|c| (1..=64).contains(&c))).then_some(out)
}

/// µ-law or A-law (G.711) as 16 bits.
fn law(v: u8, a: bool) -> i16 {
    if a {
        let v = v ^ 0x55;
        let (e, m) = (i32::from(v >> 4 & 7), i32::from(v & 15));
        let t = if e == 0 { m * 16 + 8 } else { (m * 16 + 264) << (e - 1) };
        (if v & 128 != 0 { t } else { -t }) as i16
    } else {
        let v = !v;
        let t = ((i32::from(v & 15) * 8 + 132) << (v >> 4 & 7)) - 132;
        (if v & 128 != 0 { -t } else { t }) as i16
    }
}

impl Raw {
    /// The samples as a WAV: of 8000 a second where they are a telephone's, of 24000 as most that speak have them, unless
    /// it is said.
    pub fn wav(self, b: &[u8]) -> Vec<u8> {
        let telephone = matches!(self.sample, Sample::MuLaw | Sample::ALaw);
        let (rate, channels) = (self.rate.unwrap_or(if telephone { 8000 } else { 24000 }), self.channels.unwrap_or(1));
        let wide = match self.sample {
            Sample::Whole(n) => usize::from(n) / 8,
            Sample::Float => 4,
            Sample::Double => 8,
            _ => 1,
        };
        // (`audio/L16` is big ends first by its RFC, and little by nearly all who send it: where nothing says which, the
        // one that makes the smoother wave)
        let big = self.big.unwrap_or_else(|| self.sample == Sample::Whole(16) && rough(b, true) < rough(b, false) * 0.5);
        let mut data: Vec<u8> = match self.sample {
            Sample::MuLaw | Sample::ALaw => b.iter().flat_map(|v| law(*v, self.sample == Sample::ALaw).to_le_bytes()).collect(),
            Sample::Signed8 => b.iter().map(|v| v ^ 128).collect(),
            _ if big => b.chunks_exact(wide).flat_map(|c| c.iter().rev().copied()).collect(),
            _ => b.to_vec(),
        };
        let (tag, wide) = match self.sample {
            Sample::Float | Sample::Double => (3u16, wide),
            Sample::MuLaw | Sample::ALaw => (1, 2),
            _ => (1, wide),
        };
        let one = wide * usize::from(channels);
        data.truncate(data.len() / one * one);
        let mut out = Vec::with_capacity(data.len() + 44);
        out.extend(b"RIFF");
        out.extend((36 + data.len() as u32).to_le_bytes());
        out.extend(b"WAVEfmt ");
        out.extend(16u32.to_le_bytes());
        out.extend(tag.to_le_bytes());
        out.extend(channels.to_le_bytes());
        out.extend(rate.to_le_bytes());
        out.extend(rate.saturating_mul(one as u32).to_le_bytes());
        out.extend((one as u16).to_le_bytes());
        out.extend((wide as u16 * 8).to_le_bytes());
        out.extend(b"data");
        out.extend((data.len() as u32).to_le_bytes());
        out.extend(data);
        out
    }
}

/// How far samples of 16 bits jump from one to the next, all told, by how loud they are.
fn rough(b: &[u8], big: bool) -> f64 {
    let v: Vec<f64> = b.chunks_exact(2).take(48_000).map(|c| f64::from(if big { i16::from_be_bytes([c[0], c[1]]) } else { i16::from_le_bytes([c[0], c[1]]) })).collect();
    let loud: f64 = v.iter().map(|v| v.abs()).sum();
    v.windows(2).map(|w| (w[1] - w[0]).abs()).sum::<f64>() / loud.max(1.0)
}

/// Sun's `.au`, NeXT's `.snd`.
fn au(b: &[u8]) -> Option<DecodedAudio> {
    let n = |k: usize| b.get(k * 4..k * 4 + 4).map(|v| u32::from_be_bytes([v[0], v[1], v[2], v[3]]));
    if !b.starts_with(b".snd") {
        return None;
    }
    let (from, kind, rate, channels) = (n(1)? as usize, n(3)?, n(4)?, n(5)?);
    let d = b.get(from..)?;
    let wide = match kind {
        1 | 2 | 27 => 1,
        3 => 2,
        4 => 3,
        5 | 6 => 4,
        7 => 8,
        _ => return None,
    };
    let samples = d.chunks_exact(wide).map(|c| match kind {
        1 | 27 => f32::from(law(c[0], kind == 27)) / 32768.0,
        2 => f32::from(c[0] as i8) / 128.0,
        6 => f32::from_be_bytes([c[0], c[1], c[2], c[3]]),
        7 => f64::from_be_bytes(c.try_into().unwrap_or_default()) as f32,
        _ => {
            let mut w = [0u8; 4];
            w[..wide].copy_from_slice(c);
            i32::from_be_bytes(w) as f32 / 2147483648.0
        }
    });
    let samples = samples.map(|v| if v.is_finite() { v } else { 0.0 }).collect();
    Some(DecodedAudio { samples, channels: u16::try_from(channels).ok().filter(|c| (1..=64).contains(c))?, rate: Some(rate).filter(|r| (1..=768_000).contains(r))? })
}

#[cfg(test)]
pub mod tests {
    use super::*;

    /// A tone of 16 bits, `n` samples, little ends first.
    fn tone(n: usize) -> Vec<u8> {
        (0..n).flat_map(|i| (((i as f32 * 0.05).sin() * 12000.0) as i16).to_le_bytes()).collect()
    }

    #[test]
    fn what_says_raw_samples() {
        let r = |mime: &str, name: &str| raw_of(mime, name).map(|r| (r.sample, r.big, r.rate, r.channels));
        use Sample::*;
        assert_eq!(r("audio/L16;codec=pcm;rate=24000", ""), Some((Whole(16), None, Some(24000), None)));
        assert_eq!(r("audio/l16; rate=16000; channels=2; endianness=big-endian", ""), Some((Whole(16), Some(true), Some(16000), Some(2))));
        assert_eq!(r("audio/pcm;encoding=float;bits=32;rate=44100", ""), Some((Float, None, Some(44100), None)));
        assert_eq!(r("audio/basic", ""), Some((MuLaw, None, Some(8000), Some(1))));
        assert_eq!(r("audio/x-mulaw;rate=8000", ""), Some((MuLaw, None, Some(8000), None)));
        for (name, want) in [
            ("pcm_16000", (Whole(16), None, Some(16000), None)),
            ("pcm_48000", (Whole(16), None, Some(48000), None)),
            ("ulaw_8000", (MuLaw, None, Some(8000), None)),
            ("alaw_8000", (ALaw, None, Some(8000), None)),
            ("pcm_f32le", (Float, Some(false), None, None)),
            ("s24le", (Whole(24), Some(false), None, None)),
            ("raw-24khz-16bit-mono-pcm", (Whole(16), None, Some(24000), Some(1))),
            ("raw-8khz-8bit-mono-mulaw", (MuLaw, None, Some(8000), Some(1))),
            ("https://a.b/c/out.pcm?x=1", (Whole(16), None, None, None)),
            ("linear16", (Whole(16), None, None, None)),
        ] {
            assert_eq!(r("", name), Some(want), "{name}");
        }
        for (mime, name) in [("audio/mpeg", "a.mp3"), ("audio/wav", "pcm_24000.wav"), ("", "24000.wav"), ("image/png", "raw_16000.png"), ("audio/ogg;codecs=opus", ""), ("", "song"), ("", "mp3_44100_128"), ("", "")] {
            assert_eq!(r(mime, name), None, "{mime} {name}");
        }
    }

    #[test]
    fn a_head_for_raw_samples() {
        let t = tone(4000);
        let big: Vec<u8> = t.chunks_exact(2).flat_map(|c| [c[1], c[0]]).collect();
        let l16 = raw_of("audio/L16;rate=24000", "").unwrap();
        // (whichever end comes first, unless it is said)
        assert_eq!(l16.wav(&t), l16.wav(&big));
        let wav = l16.wav(&t);
        assert_eq!((&wav[44..], wav.len()), (&t[..], t.len() + 44));
        let a = audio::decode_audio(wav, "wav").unwrap();
        assert_eq!((a.rate, a.channels, a.samples.len()), (24000, 1, 4000));
        assert_eq!(&Raw { big: Some(true), ..l16 }.wav(&t)[44..], &big[..]);
        // (G.711's own figures: silence, and as loud as it gets)
        assert_eq!([0xFF, 0x7F, 0x80, 0x00].map(|v| law(v, false)), [0, 0, 32124, -32124]);
        assert_eq!([0xD5, 0x55, 0xAA, 0x2A].map(|v| law(v, true)), [8, -8, 32256, -32256]);
        let a = audio::decode_audio(raw_of("", "ulaw_8000").unwrap().wav(&[0xFF, 0x80, 0x00]), "wav").unwrap();
        assert!(a.rate == 8000 && a.samples.len() == 3 && (a.samples[1] - 0.98).abs() < 0.01);
    }

    #[test]
    fn an_au_and_what_it_looks_like() {
        let dir = std::env::temp_dir().join(format!("korat-sound-{}", fastrand::u64(..)));
        std::fs::create_dir_all(&dir).unwrap();
        let mut b = b".snd".to_vec();
        for v in [24u32, 0xFFFF_FFFF, 3, 22050, 1] {
            b.extend(v.to_be_bytes());
        }
        b.extend(tone(22050).chunks_exact(2).flat_map(|c| [c[1], c[0]]));
        std::fs::write(dir.join("a.au"), &b).unwrap();
        let s = load(&dir.join("a.au")).unwrap();
        assert_eq!(s.facts(), ["1.0 秒", "22.05 kHz", "单声道"]);
        let img = s.render(400, 200);
        assert!(img.get_pixel(0, 100)[3] == 255 && img.get_pixel(0, 2)[3] == 0);
        for cut in [0, 3, 9, 24, 25] {
            std::fs::write(dir.join("b.au"), &b[..cut]).unwrap();
            assert!(load(&dir.join("b.au")).is_err() || cut > 24);
        }
        let _ = std::fs::remove_dir_all(dir);
    }
}
