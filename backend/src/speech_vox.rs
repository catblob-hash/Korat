//! VoxCPM (OpenBMB) among the speech models (speech.rs): what its folder has, and its prompts, as its own package makes them (github OpenBMB/VoxCPM,
//! src/voxcpm/{core,model/voxcpm2,model/voxcpm,model/utils}.py and app.py, Apache-2.0). VoxCPM2 (48 kHz, 30 languages) speaks in a voice of its own, in one described in
//! words, in that of a recording (told how, if one likes), or goes on from a recording whose words are given: that one, or another. VoxCPM 1.5 (44.1 kHz) and 0.5B
//! (16 kHz), Chinese and English, speak in a voice of their own or go on from a recording.

use crate::graph::{Ctx, Inputs};
use crate::models::{self, ModelDirs};
use crate::prompt::Prompter;
use crate::speech::{lengths, number, put, samples_in, Hear, Made, Task};
use crate::state::App;
use crate::{speech_gguf, voices};
use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

pub const FAMILY: &str = "voxcpm2";
pub const CODEC: &str = "voxcpm2_vae";
/// A text of n tokens takes 6 n + 10 patches at the most (4096 in all); one that took 6 n is made again, twice at the most.
const PER_TOKEN: f64 = 6.0;
const MOST: usize = 4096;
const TRIES: f64 = 3.0;
/// Long texts make it hurry and slur: above these seconds a text is said in pieces of so many.
pub const CUTS: (f64, f64) = (45.0, 30.0);
/// The longest line whose sound the voice's other lines go on from (seconds).
const LEAD: f64 = 30.0;

/// What of a request it takes beside what every model does (speech.rs `takes`).
pub const TAKES: &[&str] = &["steps", "guidance", "tries", "ratio", "min_seconds", "max_seconds", "voice_only", "denoise"];

/// What a listing says it can do (speech.rs `can`); `kind` "first": 1.5 and 0.5B.
pub fn can(kind: &str) -> Value {
    let two = kind != "first";
    json!({"reference": true, "describe": two, "told": two, "ahead": two})
}

pub struct Files {
    model: PathBuf,
    /// a GGUF model's other files
    more: Vec<PathBuf>,
    codec: PathBuf,
    prompter: Arc<Prompter>,
    /// VoxCPM2: it takes a voice by itself, and is told how
    two: bool,
    /// what the audio VAE reads; samples a second of what is said
    hears: u32,
    pub rate: u32,
    /// seconds of a patch
    patch: f64,
}

pub fn files(app: &App, dirs: &ModelDirs, model: &Path) -> Result<Files> {
    let dir = model.parent().unwrap_or(Path::new(""));
    let there = |names: &[&str]| names.iter().map(|n| dir.join(n)).find(|p| crate::packed::is_file(p));
    let missing = |n: &str| anyhow!("{} is not there: VoxCPM needs its folder whole", dir.join(n).display());
    let gguf = models::is_gguf(model);
    // (one GGUF file with all of it, or the language model's and one with the rest)
    let package = speech_gguf::is_package(model);
    let whole = !gguf || package || models::read_gguf(model, &[]).is_some_and(|g| g.str("general.architecture") == "voxcpm2" || !g.str("voxcpm_architecture").is_empty());
    let rest = if whole { None } else { Some(speech_gguf::beside(dirs, model, &[speech_gguf::REST]).ok_or_else(|| anyhow!("{} is VoxCPM2's language model alone: the file with the rest (mmproj, Acoustic) belongs beside it", model.display()))?) };
    let own = there(&["audiovae.safetensors", "audiovae.pth"]);
    let codec = own.or_else(|| (package && models::classify(model).kind != "first").then(|| speech_gguf::part(model, "audiovae_weights/"))).or_else(|| rest.clone()).or_else(|| gguf.then(|| model.to_owned())).ok_or_else(|| anyhow!("VoxCPM's audio VAE is not there: audiovae.pth beside {}", model.display()))?;
    let tokenizer = there(&["tokenizer.json"]).filter(|_| !package).or_else(|| gguf.then(|| model.to_owned())).ok_or_else(|| missing("tokenizer.json"))?;
    let config: Value = if package {
        serde_json::from_str(&speech_gguf::text_in(model, "config.json")?).with_context(|| model.display().to_string())?
    } else if gguf {
        let g = models::read_gguf(model, &[]);
        match g.as_ref().filter(|g| !g.str("voxcpm_architecture").is_empty()) {
            Some(g) => {
                let of = |k: &str| g.kv.get(&format!("voxcpm_{k}")).cloned().unwrap_or(Value::Null);
                json!({"architecture": of("architecture"), "patch_size": of("patch_size"), "audio_vae_config": {"sample_rate": of("audio_vae_config_sample_rate"), "out_sample_rate": of("audio_vae_config_out_sample_rate"), "encoder_rates": of("audio_vae_config_encoder_rates")}})
            }
            // (all of the others are VoxCPM2)
            None => json!({"architecture": "voxcpm2"}),
        }
    } else {
        let p = there(&["config.json"]).ok_or_else(|| missing("config.json"))?;
        serde_json::from_slice(&std::fs::read(&p)?).with_context(|| p.display().to_string())?
    };
    let two = config["architecture"] == "voxcpm2" || models::classify(model).kind != "first";
    let vae = &config["audio_vae_config"];
    let n = |v: &Value, or: u32| v.as_u64().map_or(or, |v| v as u32);
    let hears = n(&vae["sample_rate"], 16_000);
    let rate = n(&vae["out_sample_rate"], if two { 48_000 } else { hears });
    let hop: u64 = vae["encoder_rates"].as_array().map_or(640, |r| r.iter().filter_map(Value::as_u64).product());
    let patch = f64::from(n(&config["patch_size"], if two { 4 } else { 2 })) * hop as f64 / f64::from(hears);
    Ok(Files { model: model.to_owned(), more: rest.into_iter().collect(), codec, prompter: speech_gguf::prompter(app, &tokenizer)?, two, hears, rate, patch })
}

/// A text as it is said: one line, what tells how it is said in brackets in front.
fn said(text: &str, how: &str) -> String {
    let mut line = String::with_capacity(text.len());
    let mut gap = false;
    for c in text.trim().chars() {
        // (Python's \s: what str.isspace says, of which char::is_whitespace has all but four control characters)
        if c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c) {
            gap = true;
            continue;
        }
        if std::mem::take(&mut gap) {
            line.push(' ');
        }
        line.push(c);
    }
    let how: String = how.chars().filter(|c| !"()（）".contains(*c)).collect();
    if how.trim().is_empty() { line } else { format!("({}){line}", how.trim()) }
}

/// What a voice's lines are said with: a recording that is its voice, one they go on from and its words (indices into the engine's voices).
#[derive(Clone, Default)]
struct Follow {
    voice: Option<usize>,
    before: Option<usize>,
    words: String,
}

/// The lines from `from` on that can be said side by side: a voice that is made up as it speaks is there for its other lines once its first is said.
fn round(lines: &[usize], from: usize, made_up: &[bool]) -> usize {
    let mut n = from;
    while n < lines.len() && !(made_up[lines[n]] && lines[from..n].contains(&lines[n])) {
        n += 1;
    }
    n
}

/// Says every line, all of them at once where their voices are known.
pub async fn say(ctx: &Ctx<'_>, ins: &Inputs<'_>, f: &Files, t: &Task, hear: Option<Hear<'_>>) -> Result<(Vec<Made>, Value)> {
    let (steps, guidance) = (number(ins, "steps", 10.0, 1.0, 200.0)? as u32, number(ins, "guidance", 2.0, 0.0, 20.0)?);
    let (tries, ratio) = (number(ins, "tries", TRIES, 1.0, 20.0)? as u32, number(ins, "ratio", PER_TOKEN, 1.0, 100.0)?);
    let patches = |key: &str| ins.f(key).filter(|s| *s > 0.0).map(|s| ((s / f.patch).ceil() as usize).clamp(1, MOST));
    let (least, most) = (patches("min_seconds"), patches("max_seconds"));
    let (alone, clean) = (ins.b("voice_only", false), ins.b("denoise", false));
    let p = &f.prompter;
    let mut heard: Vec<Value> = Vec::new();
    let mut follow: Vec<Follow> = Vec::new();
    for v in &t.cast {
        if !v.mix.is_empty() {
            bail!("VoxCPM mixes no voices: Qwen3-TTS does");
        }
        let mut own = Follow::default();
        let mut add = |file: PathBuf| {
            heard.push(json!({"path": file}));
            heard.len() - 1
        };
        if !v.takes.is_empty() {
            let (x, rate, said) = voices::one(ctx, &v.takes, f.hears, clean).await?;
            let k = add(put(ctx.file("voice.f32"), x, rate, f.hears).await?);
            own.voice = Some(k);
            if !said.trim().is_empty() && !alone {
                (own.before, own.words) = (Some(k), said.trim().to_owned());
            }
        }
        if let Some(a) = &v.ahead {
            let (x, rate, said) = voices::one(ctx, std::slice::from_ref(a), f.hears, clean).await?;
            own.before = Some(add(put(ctx.file("voice.f32"), x, rate, f.hears).await?));
            own.words = said.trim().to_owned();
        }
        if !f.two {
            if own.voice.is_some() && own.before.is_none() {
                bail!("the words said in the reference sound are missing: VoxCPM 1.5 and 0.5B go on from it, VoxCPM2 can do without them");
            }
            own.voice = None;
        }
        follow.push(own);
    }
    let who: Vec<usize> = t.lines.iter().map(|l| l.who).collect();
    let mut made_up: Vec<bool> = follow.iter().map(|f| f.voice.is_none() && f.before.is_none()).collect();
    let mut out: Vec<Made> = Vec::new();
    let mut timings = Value::Null;
    while out.len() < t.lines.len() {
        ctx.cancelled()?;
        let from = out.len();
        let to = round(&who, from, &made_up);
        let mut pieces = Vec::new();
        for l in &t.lines[from..to] {
            let v = &t.cast[l.who];
            let own = &follow[l.who];
            // (what a voice is like and how it speaks: one thing here. A voice that is there needs no description)
            let how = [if own.voice.is_some() { "" } else { v.voice.trim() }, if l.how.is_empty() { v.how.trim() } else { l.how.trim() }];
            let how = how.iter().filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto")).copied().collect::<Vec<_>>().join(", ");
            if !f.two && !how.is_empty() {
                bail!("VoxCPM 1.5 and 0.5B take no voice in words and are not told how to speak: VoxCPM2 is");
            }
            if v.ahead.is_some() && !how.is_empty() {
                bail!("VoxCPM2 goes on from a recording in its manner: leave out either it or how it is to be spoken");
            }
            // (told how, it follows the recording's voice and not its manner)
            let before = own.before.filter(|_| how.is_empty());
            let line = said(&l.text, &how);
            let long = p.encode_by_letter(&line)?.len() as f64 * ratio;
            let words = if before.is_some() { own.words.as_str() } else { "" };
            let mut piece = json!({"tokens": p.encode_by_letter(&format!("{words}{line}"))?, "seed": l.seed, "most": most.unwrap_or((long as usize + 10).min(MOST)), "bad": long as usize});
            if let Some(k) = own.voice {
                piece["voice"] = json!(k);
            }
            if let Some(k) = before {
                piece["before"] = json!(k);
            }
            pieces.push(piece);
        }
        let file = ctx.file("speech.f32");
        let mut cmd = json!({"cmd": "speech", "model": f.model, "codec": f.codec, "pieces": pieces, "voices": heard, "steps": steps, "guidance": guidance, "tries": tries, "output": file});
        t.head(&mut cmd);
        if !f.more.is_empty() {
            cmd["more"] = json!(f.more);
        }
        if let Some(n) = least {
            cmd["least"] = json!(n);
        }
        // the voices whose other lines wait for these
        let lead: Vec<usize> = (from..to).filter(|i| made_up[who[*i]] && who[to..].contains(&who[*i])).collect();
        let keep: Mutex<Vec<Vec<f32>>> = Mutex::new(vec![Vec::new(); to - from]);
        let mut done = if let Some(hear) = hear {
            cmd["stream"] = json!(1);
            let each = |x: &[f32], k: usize, end: bool| {
                if lead.contains(&(from + k)) {
                    keep.lock().unwrap()[k].extend_from_slice(x);
                }
                hear(x, from + k, end);
            };
            ctx.engine_heard(cmd, Some(&each)).await?
        } else {
            ctx.engine(cmd).await?
        };
        let lens = lengths(&done, to - from)?;
        let mut sounds = keep.into_inner().unwrap();
        if hear.is_none() {
            sounds = tokio::task::spawn_blocking(move || samples_in(&file, &lens)).await??;
        }
        for i in lead {
            let x = &sounds[i - from];
            let l = &t.lines[i];
            let short = x.len() as f64 <= LEAD * f64::from(f.rate);
            // (one that ran on and on is a voice all the same, not something to go on from)
            let x = x[..x.len().min((LEAD * f64::from(f.rate)) as usize)].to_vec();
            let Ok(file) = put(ctx.file("voice.f32"), x, f.rate, f.hears).await else { continue };
            heard.push(json!({"path": file}));
            let k = Some(heard.len() - 1);
            if short || f.two {
                follow[l.who] = Follow { voice: k.filter(|_| f.two), before: k.filter(|_| short), words: said(&l.text, "") };
                made_up[l.who] = false;
            }
        }
        for (k, x) in sounds.into_iter().enumerate() {
            let seed = done["seeds"][k].as_u64().unwrap_or(t.lines[from + k].seed);
            out.push(Made { samples: if hear.is_some() { Vec::new() } else { x }, seed, ..Made::default() });
        }
        timings = done["timings"].take();
    }
    Ok((out, timings))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_line_as_the_package_makes_it() {
        for (text, how, want) in [
            ("Hello,\n  world\t! ", "", "Hello, world !"),
            ("你好", "年轻女性，温柔（甜美）", "(年轻女性，温柔甜美)你好"),
            ("Hi", " (slow) ", "(slow)Hi"),
            ("a\u{a0}\u{3000}b", "()", "a b"),
        ] {
            assert_eq!(said(text, how), want);
        }
    }

    #[test]
    fn a_made_up_voice_is_there_after_its_first_line() {
        // (0 and 1 are made up, 2 is a recording)
        let up = [true, true, false];
        let rounds = |l: &[usize]| {
            let (mut from, mut out) = (0, Vec::new());
            let mut up = up;
            while from < l.len() {
                let to = round(l, from, &up);
                l[from..to].iter().for_each(|w| up[*w] = false);
                out.push(to - from);
                from = to;
            }
            out
        };
        assert_eq!(rounds(&[0]), [1]);
        assert_eq!(rounds(&[2, 2, 2, 2]), [4]);
        assert_eq!(rounds(&[0, 1, 0, 1, 2, 0]), [2, 4]);
        assert_eq!(rounds(&[0, 0, 1, 1, 0]), [1, 2, 2]);
    }

    /// Optional reference data in KORAT_VOX_REF.
    #[test]
    fn tokens_as_the_package_makes_them() {
        let Some(d) = std::env::var_os("KORAT_VOX_REF").map(PathBuf::from) else { return };
        let p = Prompter::load_plain(&d.join("tokenizer.json")).unwrap();
        let v: Vec<(String, Vec<u32>)> = serde_json::from_slice(&std::fs::read(d.join("ref.json")).unwrap()).unwrap();
        for (text, want) in &v {
            assert_eq!(&p.encode_by_letter(text).unwrap(), want, "{text:?}");
        }
        assert!(v.len() > 100);
    }
}
