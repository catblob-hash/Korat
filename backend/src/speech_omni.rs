//! OmniVoice (k2-fsa, 24 kHz, some 600 languages) among the speech models (speech.rs): a voice of its own, one described by its traits, or that of a recording. What
//! stands around its network is here and in speech_text.rs (words) and pcm.rs (samples), as its own code has it; the engine gets tokens and samples and gives samples.

use crate::graph::{Ctx, Inputs};
use crate::models::{self, ModelDirs};
use crate::pcm;
use crate::prompt::Prompter;
use crate::speech::{number, samples_in, Hear, Made, Task};
use crate::speech_text as words;
use crate::state::App;
use crate::voices::Take;
use crate::{speech_gguf, voices};
use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

pub const FAMILY: &str = "omnivoice";
pub const RATE: u32 = 24_000;
/// Samples of a frame of codes, frames of a second.
const HOP: usize = 960;
const FRAMES: f64 = 25.0;
/// Longer speech is made in pieces (seconds): above how much, of how much. Sent as it is made, the first is a short one: it is heard when it is there.
const WHOLE: f64 = 30.0;
const PIECE: f64 = 15.0;
const FIRST: f64 = 5.0;
pub const MAX_SECONDS: f64 = 3600.0;

/// What of a request it takes beside what every model does (speech.rs `takes`).
pub const TAKES: &[&str] = &["language", "steps", "guidance", "clean", "trim", "denoise", "t_shift", "layer_penalty", "position_temperature", "class_temperature", "fade", "pad"];

pub struct Files {
    pub model: PathBuf,
    pub codec: PathBuf,
    pub prompter: Arc<Prompter>,
}

/// The model's file, its codec beside it (or the first there is), its tokenizer: tokenizer.json, or a GGUF file's own.
pub fn paths(dirs: &ModelDirs, model: &Path) -> Result<(PathBuf, PathBuf)> {
    if speech_gguf::is_package(model) {
        return Ok((speech_gguf::part(model, "audio_tokenizer_weights/"), model.to_owned()));
    }
    let dir = model.parent().unwrap_or(Path::new(""));
    let tokenizer = Some(dir.join("tokenizer.json")).filter(|p| crate::packed::is_file(p)).or_else(|| models::is_gguf(model).then(|| model.to_owned()));
    let tokenizer = tokenizer.ok_or_else(|| anyhow!("{} is not there: OmniVoice needs the tokenizer.json of its folder", dir.join("tokenizer.json").display()))?;
    let own = dir.join("audio_tokenizer/model.safetensors");
    let codec = if crate::packed::is_file(&own) { Some(own) } else { speech_gguf::beside(dirs, model, &["higgs2"]) };
    let codec = codec.ok_or_else(|| anyhow!("OmniVoice's codec is not there: the folder audio_tokenizer beside {}", model.display()))?;
    Ok((codec, tokenizer))
}

pub fn files(app: &App, dirs: &ModelDirs, model: &Path) -> Result<Files> {
    let (codec, tokenizer) = paths(dirs, model)?;
    let prompter = speech_gguf::prompter(app, &tokenizer)?;
    if prompter.encode("<|text_start|>")?.len() != 1 {
        bail!("{} is not OmniVoice's: it does not know <|text_start|>", tokenizer.display());
    }
    Ok(Files { model: model.to_owned(), codec, prompter })
}

// ------------------------------------------------------------------ what to say, in pieces

/// One pass of the network: its words and tokens, and the frames of sound it makes.
struct Piece {
    text: String,
    tokens: Vec<u32>,
    frames: usize,
}

struct Asked<'a> {
    text: &'a str,
    /// a reference's words and its frames of codes
    reference: Option<(&'a str, usize)>,
    language: Option<&'a str>,
    voice: Option<&'a str>,
    speed: f64,
    /// seconds: instead of the speed
    duration: Option<f64>,
    /// the noise of the reference is not to be copied
    denoise: bool,
    /// seconds: longer ones are made in pieces, of how long each (0: never)
    piece: Option<f64>,
    /// the first piece a short one
    soon: bool,
}

/// OmniVoice.generate's way: how long the text will take; above 30 seconds in pieces, each spoken with the reference, or
/// without one with the first piece as the voice of the others.
fn pieces(p: &Prompter, a: &Asked<'_>) -> Result<Vec<Piece>> {
    let mut speed = a.speed;
    let mut frames = words::frames_for(a.text, a.reference, if a.duration.is_some() { 1.0 } else { speed });
    if let Some(d) = a.duration {
        let want = ((d * FRAMES) as usize).max(1);
        speed = frames as f64 / want as f64;
        frames = want;
    }
    if frames as f64 > MAX_SECONDS * FRAMES {
        bail!("this text takes {:.0} minutes to say, {:.0} are the most", frames as f64 / FRAMES / 60.0, MAX_SECONDS / 60.0);
    }
    let one = |text: &str, reference: Option<(&str, usize)>, frames: usize| -> Result<Piece> {
        Ok(Piece { text: text.to_owned(), tokens: words::tokens(p, text, reference.map(|r| r.0), a.language, a.voice, a.denoise && reference.is_some())?, frames })
    };
    let (whole, each) = match a.piece {
        None => (WHOLE, PIECE),
        Some(s) if s > 0.0 => (s, s),
        Some(_) => (f64::MAX, PIECE),
    };
    let soon = a.soon && a.duration.is_none() && frames as f64 > 1.6 * FIRST * FRAMES;
    if frames as f64 <= whole * FRAMES && !soon {
        return Ok(vec![one(a.text, a.reference, frames)?]);
    }
    let a_letter = frames as f64 / a.text.chars().count() as f64;
    let cut = |text: &str, seconds: f64| words::pieces(text, (seconds * FRAMES / a_letter) as usize, 3);
    let mut parts = cut(a.text, each);
    if soon {
        // (the first sentences by themselves)
        let head = cut(a.text, FIRST).swap_remove(0);
        if let Some(rest) = a.text.trim_start().strip_prefix(&head).filter(|r| !r.trim().is_empty()) {
            parts = cut(rest, each);
            parts.insert(0, head);
        }
    }
    let mut out: Vec<Piece> = Vec::new();
    for t in &parts {
        let reference = a.reference.or_else(|| out.first().map(|f| (parts[0].as_str(), f.frames)));
        out.push(one(t, reference, words::frames_for(t, reference, speed))?);
    }
    Ok(out)
}

// ------------------------------------------------------------------ the sound of a reference, and of the answer

/// How the answer's ends are made.
#[derive(Clone, Copy)]
struct Ends {
    trim: bool,
    fade: f64,
    pad: f64,
}

/// A reference as the codec reads it: evenly loud, long silences cut, whole frames; and how loud it was.
fn prepare(x: &[f32], rate: u32, clean: bool) -> Result<(Vec<f32>, f32)> {
    let mut x = pcm::resample(x, rate, RATE);
    let loud = pcm::rms(&x);
    if loud > 0.0 && loud < 0.1 {
        x.iter_mut().for_each(|v| *v = *v * 0.1 / loud);
    }
    if clean {
        x = pcm::cut_silence(&x, RATE, 200, 100, 200);
    }
    x.truncate(x.len() / HOP * HOP);
    if x.is_empty() {
        bail!("nothing is to be heard in the reference sound");
    }
    Ok((x, loud))
}

/// The pieces as one sound: long silences cut, as loud as the reference (none: its peak at half), faded in and out.
fn finish(parts: Vec<Vec<f32>>, loud: Option<f32>, e: Ends) -> Vec<f32> {
    let mut x = pcm::join(parts, RATE);
    if e.trim {
        x = pcm::cut_silence(&x, RATE, 500, 100, 100);
    }
    match loud {
        Some(l) if l < 0.1 => x.iter_mut().for_each(|v| *v = *v * l / 0.1),
        Some(_) => {}
        None => {
            let peak = x.iter().fold(0f32, |m, v| m.max(v.abs()));
            if peak > 1e-6 {
                x.iter_mut().for_each(|v| *v = *v / peak * 0.5);
            }
        }
    }
    pcm::fade_and_pad(x, RATE, e.fade, e.pad)
}

/// The same piece by piece, for a sound that is heard while it is made: silences are cut in each by itself, and without a reference all are as loud as the first's peak asks.
struct Finisher {
    loud: Option<f32>,
    ends: Ends,
    of: usize,
    gain: Option<f32>,
}

impl Finisher {
    fn piece(&mut self, x: Vec<f32>, k: usize) -> Vec<f32> {
        let mut x = if self.ends.trim { pcm::cut_silence(&x, RATE, 500, 100, 100) } else { x };
        let gain = match self.loud {
            Some(l) => if l < 0.1 { l / 0.1 } else { 1.0 },
            None => *self.gain.get_or_insert_with(|| {
                let peak = x.iter().fold(0f32, |m, v| m.max(v.abs()));
                if peak > 1e-6 { 0.5 / peak } else { 1.0 }
            }),
        };
        x.iter_mut().for_each(|v| *v = (*v * gain).clamp(-1.0, 1.0));
        pcm::joined(x, RATE, k == 0, k + 1 == self.of, self.ends.fade, self.ends.pad)
    }
}

struct Reference {
    file: PathBuf,
    /// a voice that was saved: its codes instead of the file
    codes: Vec<i32>,
    frames: usize,
    loud: f32,
    words: String,
}

/// A recording made ready in a file for the engine.
async fn reference(file: PathBuf, x: Vec<f32>, rate: u32, said: &str, clean: bool) -> Result<Reference> {
    let to = file.clone();
    let (frames, loud) = tokio::task::spawn_blocking(move || -> Result<(usize, f32)> {
        let (x, loud) = prepare(&x, rate, clean)?;
        std::fs::write(&to, x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
        Ok((x.len() / HOP, loud))
    })
    .await??;
    let words = if clean { words::ended(said) } else { said.to_owned() };
    Ok(Reference { file, codes: Vec::new(), frames, loud, words })
}

async fn recorded(ctx: &Ctx<'_>, takes: &[Take], clean: bool) -> Result<Reference> {
    // (its words as they were saved, with the mark at their end; how loud it was before it was evened)
    if let [t] = takes {
        if let Some(b) = voices::saved(&t.sound) {
            let v = crate::saved_voice::read(&b)?;
            if v.words.trim().is_empty() {
                bail!("the saved voice has no words with it: OmniVoice needs them");
            }
            return Ok(Reference { file: PathBuf::new(), codes: v.codes, frames: v.frames, loud: v.loud, words: v.words });
        }
    }
    let (x, rate, said) = voices::one(ctx, takes, RATE, false).await?;
    if said.trim().is_empty() {
        bail!("the words said in the reference sound are missing: OmniVoice needs them beside it");
    }
    reference(ctx.file("voice.f32"), x, rate, &said, clean).await
}

/// Says every line, one after the other. A voice of its own making that has several lines keeps the sound of its first.
pub async fn say(ctx: &Ctx<'_>, ins: &Inputs<'_>, f: &Files, t: &Task, hear: Option<Hear<'_>>) -> Result<(Vec<Made>, Value)> {
    let steps = number(ins, "steps", 32.0, 1.0, 200.0)? as u64;
    let guidance = number(ins, "guidance", 2.0, 0.0, 20.0)?;
    let (clean, denoise) = (ins.b("clean", true), ins.b("denoise", true));
    let ends = Ends { trim: ins.b("trim", true), fade: number(ins, "fade", 0.1, 0.0, 5.0)?, pad: number(ins, "pad", 0.1, 0.0, 60.0)? };
    let mut refs: Vec<Option<Reference>> = Vec::new();
    for v in &t.cast {
        if v.ahead.is_some() || !v.mix.is_empty() {
            bail!("OmniVoice follows one voice: it goes on from no other recording and mixes none");
        }
        refs.push(if v.takes.is_empty() { None } else { Some(recorded(ctx, &v.takes, clean).await?) });
    }
    let mut out: Vec<Made> = Vec::new();
    let mut timings = Value::Null;
    for (i, l) in t.lines.iter().enumerate() {
        ctx.cancelled()?;
        let v = &t.cast[l.who];
        let r = refs[l.who].as_ref();
        let how = if l.how.is_empty() { &v.how } else { &l.how };
        // (a voice that was made up in the line before is told what is new only)
        let told = [v.voice.trim(), how.trim()].iter().filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto")).copied().collect::<Vec<_>>().join(", ");
        let traits = words::voice(&told, &l.text)?;
        let asked = Asked { text: &l.text, reference: r.map(|r| (r.words.as_str(), r.frames)), language: words::language(&v.language)?, voice: traits.as_deref(), speed: l.speed, duration: l.seconds, denoise,
            piece: t.piece, soon: hear.is_some() };
        let parts = pieces(&f.prompter, &asked)?;
        let file = ctx.file("speech.f32");
        let mut cmd = json!({"cmd": "speech", "model": f.model, "codec": f.codec, "steps": steps, "guidance": guidance, "seed": l.seed,
            "pieces": parts.iter().map(|p| json!({"tokens": p.tokens, "frames": p.frames})).collect::<Vec<_>>(), "output": file});
        t.head(&mut cmd);
        for (key, lo, hi) in [("t_shift", 0.001, 10.0), ("layer_penalty", 0.0, 100.0), ("position_temperature", 0.0, 100.0), ("class_temperature", 0.0, 100.0)] {
            if ins.lit(key).is_some() {
                cmd[key] = json!(number(ins, key, 0.0, lo, hi)?);
            }
        }
        if let Some(r) = r {
            cmd["voice"] = if r.codes.is_empty() { json!({"path": r.file, "frames": r.frames}) } else { json!({"codes": r.codes, "frames": r.frames}) };
        }
        let (loud, lens) = (r.map(|r| r.loud), parts.iter().map(|p| p.frames * HOP).collect::<Vec<_>>());
        let ahead = t.lines[i + 1..].iter().any(|n| n.who == l.who) && r.is_none();
        let last = parts.len() - 1;
        let (x, first) = if let Some(hear) = hear {
            cmd["stream"] = json!(true);
            let made = Mutex::new((Finisher { loud, ends, of: parts.len(), gain: None }, Vec::new(), Vec::new()));
            let each = |x: &[f32], k: usize, end: bool| {
                let mut g = made.lock().unwrap();
                g.1.extend_from_slice(x);
                if end {
                    let raw = std::mem::take(&mut g.1);
                    if k == 0 {
                        g.2 = raw.clone();
                    }
                    hear(&g.0.piece(raw, k), i, k == last);
                }
            };
            timings = ctx.engine_heard(cmd, Some(&each)).await?["timings"].take();
            let first = std::mem::take(&mut made.lock().unwrap().2);
            (Vec::new(), first)
        } else {
            timings = ctx.engine(cmd).await?["timings"].take();
            tokio::task::spawn_blocking(move || -> Result<(Vec<f32>, Vec<f32>)> {
                let mut all = samples_in(&file, &lens)?;
                let first = if ahead { all[0].clone() } else { Vec::new() };
                Ok((finish(std::mem::take(&mut all), loud, ends), first))
            })
            .await??
        };
        if hear.is_none() && x.is_empty() {
            bail!("the model made silence only: try another seed");
        }
        if ahead && !first.is_empty() {
            refs[l.who] = Some(reference(ctx.file("voice.f32"), first, RATE, &parts[0].text, clean).await.context("the voice the model made up for the first line")?);
        }
        out.push(Made { samples: x, seed: l.seed, ..Made::default() });
    }
    Ok((out, timings))
}

#[cfg(test)]
mod tests {
    use super::*;

    const OWN: Ends = Ends { trim: true, fade: 0.1, pad: 0.1 };

    /// Optional reference data in KORAT_SPEECH_REF.
    fn published() -> Option<(PathBuf, Value)> {
        let d = PathBuf::from(std::env::var_os("KORAT_SPEECH_REF")?);
        let v = serde_json::from_slice(&std::fs::read(d.join("ref.json")).unwrap()).unwrap();
        Some((d, v))
    }

    fn sound(d: &Path, name: String) -> Vec<f32> {
        pcm::floats(&std::fs::read(d.join(name + ".f32")).unwrap())
    }

    #[test]
    fn texts_as_the_official_code_has_them() {
        let Some((d, v)) = published() else { return };
        // how long each letter takes, of all that Python knows (a class may have changed since)
        let steps = [0.0, 0.2, 0.5, 1.0, 1.5, 1.8, 2.2, 2.5, 3.0, 3.5];
        let other: Vec<char> = v["weights"].as_str().unwrap().chars().enumerate().filter_map(|(c, w)| Some((char::from_u32(c as u32)?, steps[w.to_digit(10)? as usize]))).filter(|(c, w)| words::frames_for(&c.to_string(), Some(("aaaaaaaaaa", 100_000)), 1.0) != words::frames_for_weight(*w, 10.0, 100_000)).map(|x| x.0).collect();
        eprintln!("other letters: {other:?}");
        assert!(other.len() < 5, "{} letters: {:?}", other.len(), &other[..other.len().min(40)]);
        let p = Prompter::load_plain(&d.join("tokenizer.json")).unwrap();
        let (mut n, mut many) = (0, 0);
        for g in v["generate"].as_array().unwrap() {
            let a = Asked {
                text: g["text"].as_str().unwrap(),
                reference: g["ref_text"].as_str().map(|t| (t, g["ref_tokens"].as_u64().unwrap() as usize)),
                language: g["lang"].as_str(),
                voice: g["instruct"].as_str(),
                speed: g["speed"].as_f64().unwrap(),
                duration: g["duration"].as_f64(),
                denoise: true,
                piece: None,
                soon: false,
            };
            let got: Vec<Value> = pieces(&p, &a).unwrap().into_iter().map(|p| json!([p.tokens, p.frames])).collect();
            let want = g["want"].as_array().unwrap();
            assert_eq!(got.iter().map(|g| &g[1]).collect::<Vec<_>>(), want.iter().map(|g| &g[1]).collect::<Vec<_>>(), "frames of {g}");
            assert_eq!(&got, want, "tokens of {:?}", a.text);
            n += 1;
            many += (got.len() > 1) as usize;
        }
        assert!(n > 300 && many > 50);
        for c in v["chunks"].as_array().unwrap() {
            assert_eq!(json!(words::pieces(c["text"].as_str().unwrap(), c["len"].as_u64().unwrap() as usize, 3)), c["want"]);
        }
        for e in v["ended"].as_array().unwrap() {
            assert_eq!(words::ended(e[0].as_str().unwrap()), e[1].as_str().unwrap());
        }
    }

    #[test]
    fn sounds_as_the_official_code_has_them() {
        let Some((d, v)) = published() else { return };
        for (i, m) in v["cut"].as_array().unwrap().iter().enumerate() {
            let m: Vec<usize> = m.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
            let (got, want) = (pcm::cut_silence(&sound(&d, format!("cut{i}")), RATE, m[0], m[1], m[2]), sound(&d, format!("cut{i}w")));
            assert!(got == want, "cut {i}: {} samples of {}", got.len(), want.len());
        }
        for (i, n) in v["finish"].as_array().unwrap().iter().enumerate() {
            let mut all = sound(&d, format!("join{i}")).into_iter();
            let parts = n.as_array().unwrap().iter().map(|n| all.by_ref().take(n.as_u64().unwrap() as usize).collect()).collect();
            assert!(pcm::fade_and_pad(pcm::join(parts, RATE), RATE, 0.1, 0.1) == sound(&d, format!("join{i}w")), "join {i}");
        }
        for (i, r) in v["resample"].as_array().unwrap().iter().enumerate() {
            let (got, want) = (pcm::resample(&sound(&d, format!("rate{i}")), r[0].as_u64().unwrap() as u32, r[1].as_u64().unwrap() as u32), sound(&d, format!("rate{i}w")));
            assert_eq!(got.len(), want.len(), "{r}");
            let worst = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(worst < 1e-6, "{r}: off by {worst}");
        }
    }

    /// A reference on its way to the codec. (Resampled ones differ in the last bit of fp32 here and there, which the cut's 16 bits turn into one of
    /// theirs.)
    #[test]
    fn a_reference_is_prepared_as_the_official_code_does() {
        let Some((d, v)) = published() else { return };
        for (i, c) in v["prepare"].as_array().unwrap().iter().enumerate() {
            let (rate, ch) = (c[0].as_u64().unwrap() as u32, c[1].as_u64().unwrap() as usize);
            let mut w = b"RIFF\xff\xff\xff\xffWAVEfmt \x10\0\0\0\x03\0".to_vec();
            w.extend((ch as u16).to_le_bytes());
            w.extend(rate.to_le_bytes());
            w.extend([0u8; 8]);
            w.extend(b"data\xff\xff\xff\xff");
            w.extend(std::fs::read(d.join(format!("voice{i}.f32"))).unwrap());
            let (x, r) = crate::speech::floats_of_wav(&w).unwrap();
            let (got, loud) = prepare(&x, r, true).unwrap();
            let want = sound(&d, format!("voice{i}w"));
            assert_eq!((got.len(), r), (want.len(), rate));
            assert!((loud as f64 / c[2].as_f64().unwrap() - 1.0).abs() < 1e-5);
            let off = got.iter().zip(&want).filter(|(a, b)| a != b).count();
            let worst = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            eprintln!("reference {i}, {rate} Hz: {off} of {} samples differ, at most {} of 32768", got.len(), worst * 32768.0);
            assert!(worst <= 1.0 / 32768.0 && off * 200 < got.len() && (off == 0 || rate != RATE));
        }
    }

    #[test]
    fn a_text_is_one_line_and_cut_at_its_marks() {
        assert_eq!(words::frames_for("Nice to meet you.", None, 1.0), 39);
        assert_eq!(words::ended(" 你好 "), "你好。");
        assert_eq!(words::ended("Hello!"), "Hello!");
        let p = words::pieces("Dr. Lee said so. He did! \"Yes.\" Fine", 17, 3);
        assert_eq!(p, ["Dr. Lee said so.", "He did! \"Yes.\"", "Fine"]);
    }

    #[test]
    fn languages_and_voices_by_their_names() {
        assert_eq!(words::languages().len(), 646);
        for (s, id) in [("English", Some("en")), ("zh", Some("zh")), ("EN", Some("en")), ("auto", None), ("", None), ("Cantonese", Some("yue")), ("ömie", Some("aom"))] {
            assert_eq!(words::language(s).unwrap(), id, "{s}");
        }
        assert!(words::language("Klingon").unwrap_err().to_string().contains("Klingon"));
        let v = |s: &str, t: &str| words::voice(s, t).map(|v| v.unwrap_or_default()).unwrap_or_else(|e| format!("! {e}"));
        assert_eq!(v("Female，  British accent", "Hello"), "female, british accent");
        assert_eq!(v("female, young adult", "你好"), "女，青年");
        assert_eq!(v("女，british accent", "你好"), "female, british accent");
        assert_eq!(v("male, 四川话", "Hello"), "男，四川话");
        assert_eq!(v(" , ", "Hello"), "");
        assert!(v("female, squeaky", "").contains("squeaky"));
        assert!(v("female, 男", "").starts_with("! a voice has one attribute of a kind"));
        assert!(v("四川话, indian accent", "").contains("not both"));
    }

    #[test]
    fn silence_is_cut_and_ends_fade() {
        let tone = |ms: usize| (0..ms * 24).map(|i| 0.4 * (i as f32 * 0.1).sin()).collect::<Vec<f32>>();
        let gap = |ms: usize| vec![0f32; ms * 24];
        let x = [gap(700), tone(400), gap(1500), tone(400), gap(900)].concat();
        let y = pcm::cut_silence(&x, RATE, 500, 100, 100);
        // (a gap keeps half a second on either side of what sounds)
        assert_eq!(y.len() / 24, 100 + 400 + 1000 + 400 + 100);
        assert!(pcm::cut_silence(&gap(900), RATE, 200, 100, 200).is_empty());
        assert!(prepare(&gap(900), RATE, true).unwrap_err().to_string().contains("nothing is to be heard"));
        let (r, loud) = prepare(&tone(1000).iter().map(|v| v * 0.1).collect::<Vec<_>>(), RATE, true).unwrap();
        assert!((loud - 0.0283).abs() < 1e-3 && (pcm::rms(&r) - 0.1).abs() < 2e-3 && r.len() % HOP == 0);
        let out = finish(vec![tone(1000)], None, OWN);
        assert_eq!(out.len(), 24 * 1200);
        assert_eq!((out[0], out[2400], *out.last().unwrap()), (0.0, 0.0, 0.0));
        assert!((out.iter().fold(0f32, |m, v| m.max(v.abs())) - 0.5).abs() < 1e-3);
        assert_eq!(finish(vec![tone(100), tone(100)], Some(1.0), Ends { trim: false, ..OWN }).len(), 24 * 200 + 2400 + 4800);
        let f = pcm::wav(&out, RATE);
        assert_eq!((f.len(), &f[..4], u32::from_le_bytes(f[24..28].try_into().unwrap())), (44 + 2 * out.len(), &b"RIFF"[..], RATE));
    }

    /// A sound that is heard while it is made: the first piece is short, and with a reference and no silence to cut the pieces are the whole sound's samples.
    #[test]
    fn pieces_heard_as_they_are_made() {
        let tone = |ms: usize| (0..ms * 24).map(|i| 0.4 * (i as f32 * 0.1).sin()).collect::<Vec<f32>>();
        let ends = Ends { trim: false, ..OWN };
        for loud in [Some(0.05), Some(0.3)] {
            let parts = [tone(700), tone(1500), tone(300)];
            let mut f = Finisher { loud, ends, of: 3, gain: None };
            let one: Vec<f32> = parts.iter().enumerate().flat_map(|(k, p)| f.piece(p.clone(), k)).collect();
            let all = finish(parts.to_vec(), loud, ends);
            assert!(one.len() == all.len() && one.iter().zip(&all).all(|(a, b)| (a - b).abs() < 1e-7));
        }
        let mut f = Finisher { loud: None, ends: OWN, of: 2, gain: None };
        let a = f.piece(tone(700), 0);
        let b = f.piece(tone(700).iter().map(|v| v * 0.5).collect(), 1);
        let peak = |x: &[f32]| x.iter().fold(0f32, |m, v| m.max(v.abs()));
        assert!((peak(&a) - 0.5).abs() < 1e-3 && (peak(&b) - 0.25).abs() < 1e-3);
        let Some((d, _)) = published() else { return };
        let p = Prompter::load_plain(&d.join("tokenizer.json")).unwrap();
        let text = "One sentence stands here. ".repeat(30);
        let a = |soon, piece| pieces(&p, &Asked { text: &text, reference: None, language: None, voice: None, speed: 1.0, duration: None, denoise: true, piece, soon }).unwrap();
        let (whole, soon, never) = (a(false, None), a(true, None), a(false, Some(0.0)));
        assert!(whole.len() > 2 && never.len() == 1 && soon[0].frames < 7 * 25 && whole[0].frames > 9 * 25);
        let words = |l: &[Piece]| l.iter().map(|p| p.text.trim().to_owned()).collect::<Vec<_>>().join(" ").split_whitespace().map(str::to_owned).collect::<Vec<_>>();
        assert_eq!(words(&soon), words(&whole));
    }
}
