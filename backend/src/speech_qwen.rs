//! Qwen3-TTS (12.5 frames a second, 24 kHz) among the speech models (speech.rs): what its folder has, what each kind of it can
//! do, and its prompts, as its own package makes them (github QwenLM/Qwen3-TTS, qwen_tts/inference/qwen3_tts_model.py, Apache-2.0).
//! The kinds: Base speaks in the voice of a recording, CustomVoice in one of its named voices (the 1.7B also as told: "very
//! happy"), VoiceDesign in a voice described in words.

use crate::graph::{Ctx, Inputs};
use crate::models::{self, ModelDirs};
use crate::prompt::Prompter;
use crate::speech::{lengths, number, put, samples_in, Hear, Made, Task};
use crate::state::App;
use crate::{script, speech_gguf, voices};
use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub const FAMILY: &str = "qwen3_tts";
pub const CODEC: &str = "qwen3_tts_codec";
pub const RATE: u32 = 24_000;
/// (the first codes of a sequence are its end token's: longer than this it was taught nothing)
const MAX_FRAMES: u32 = 8192;
const FRAMES: f64 = 12.5;
/// It keeps to a text of several minutes; above these seconds it is said in pieces of so many.
const CUTS: (f64, f64) = (300.0, 120.0);
/// Sent as it is made: frames of a piece of sound.
const LIVE: u32 = 5;

/// What of a request it takes beside what every model does (speech.rs `takes`).
pub const TAKES: &[&str] = &["temperature", "top_k", "top_p", "repetition_penalty", "sub_temperature", "sub_top_k", "sub_top_p", "max_seconds", "text_first", "voice_only", "denoise"];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Base,
    CustomVoice,
    VoiceDesign,
}

/// What config.json says of a model.
#[derive(Clone, Debug)]
pub struct Facts {
    pub kind: Kind,
    /// it can be told how to speak
    pub told: bool,
    /// a named voice: its id, and the dialect it speaks where Chinese is spoken
    pub voices: BTreeMap<String, (i64, Option<String>)>,
    /// the languages it can be told, by their English names (dialects too: only a voice has those)
    pub languages: BTreeMap<String, i64>,
}

/// The kind by tensors' names, and by the config.json beside where there is one.
pub fn kind(path: &Path, speaker_encoder: bool) -> &'static str {
    match read(path) {
        Ok(f) if f.kind == Kind::CustomVoice => "custom_voice",
        Ok(f) if f.kind == Kind::VoiceDesign => "voice_design",
        Ok(_) => "base",
        Err(_) if speaker_encoder => "base",
        Err(_) => "",
    }
}

pub fn read(model: &Path) -> Result<Facts> {
    let p = model.with_file_name("config.json");
    let v: Value = if models::is_gguf(model) {
        speech_gguf::qwen_config(model)?
    } else {
        serde_json::from_str(&std::fs::read_to_string(&p).map_err(|_| anyhow!("{} is not there: Qwen3-TTS needs its folder whole", p.display()))?).with_context(|| p.display().to_string())?
    };
    let kind = match v["tts_model_type"].as_str() {
        Some("base") => Kind::Base,
        Some("custom_voice") => Kind::CustomVoice,
        Some("voice_design") => Kind::VoiceDesign,
        t => bail!("{}: an unknown kind of Qwen3-TTS ({})", p.display(), t.unwrap_or("none given")),
    };
    let t = &v["talker_config"];
    let ids = |k: &str| -> BTreeMap<String, i64> { t[k].as_object().into_iter().flatten().filter_map(|(k, v)| Some((k.to_lowercase(), v.as_i64()?))).collect() };
    let voices = ids("spk_id").into_iter().map(|(n, id)| {
        let d = t["spk_is_dialect"][&n].as_str().map(str::to_owned);
        (n, (id, d))
    });
    Ok(Facts { kind, told: kind == Kind::CustomVoice && v["tts_model_size"].as_str() != Some("0b6"), voices: voices.collect(), languages: ids("codec_language_id") })
}

/// What a listing says a model can do (speech.rs `can`).
pub fn can(path: &Path) -> Value {
    let Ok(f) = read(path) else { return json!({}) };
    json!({"reference": f.kind == Kind::Base, "describe": f.kind == Kind::VoiceDesign, "told": f.told, "voices": f.voices.keys().collect::<Vec<_>>(),
        "languages": f.languages.keys().filter(|l| !l.contains("dialect")).collect::<Vec<_>>()})
}

pub struct Files {
    model: PathBuf,
    codec: PathBuf,
    /// llama.cpp's pair: all but the talker's layers
    rest: Option<PathBuf>,
    /// whether the codec hears recordings (the ones in GGUF files that begin with the talker only speak)
    hears: bool,
    prompter: Arc<Prompter>,
    facts: Facts,
}

impl Files {
    /// (a voice described in words is another one in every piece)
    pub fn cuts(&self) -> Option<(f64, f64)> {
        (self.facts.kind != Kind::VoiceDesign).then_some(CUTS)
    }
    pub fn knows(&self, voice: &str) -> bool {
        let one = |v: &str| self.facts.voices.contains_key(&plain(v));
        one(voice) || script::mix(voice).is_some_and(|m| m.iter().all(|(n, _)| one(n)))
    }
}

/// A voice's name as the config has it.
fn plain(voice: &str) -> String {
    voice.trim().to_lowercase().replace([' ', '-'], "_")
}

/// The codec beside the model (its folder's, or a GGUF file's) or in its own file, the tokenizer: the folder's own files, or what a GGUF file carries.
pub fn files(app: &App, dirs: &ModelDirs, model: &Path) -> Result<Files> {
    let dir = model.parent().unwrap_or(Path::new(""));
    let own = dir.join("speech_tokenizer/model.safetensors");
    let package = speech_gguf::is_package(model);
    let codec = if crate::packed::is_file(&own) { Some(own) } else if package { Some(speech_gguf::part(model, "speech_tokenizer_weights/")) } else { speech_gguf::beside(dirs, model, &[CODEC]) };
    // (one beside it reads recordings too, one in the model's own file does not)
    let codec = codec.or_else(|| speech_gguf::whole(model).then(|| model.to_owned()));
    let rest = if speech_gguf::is_pair(model) { Some(speech_gguf::beside(dirs, model, &[speech_gguf::QWEN_REST]).ok_or_else(|| anyhow!("{} is Qwen3-TTS's talker alone: its mmproj file belongs beside it", model.display()))?) } else { None };
    let codec = codec.or_else(|| rest.clone());
    let hears = codec.as_ref().is_some_and(|c| c != model && Some(c) != rest.as_ref());
    let codec = codec.ok_or_else(|| anyhow!("Qwen3-TTS's codec is not there: the folder speech_tokenizer beside {}", model.display()))?;
    let tokenizer = crate::bpe::file(dir).filter(|_| !package).or_else(|| models::is_gguf(model).then(|| model.to_owned()));
    let tokenizer = tokenizer.ok_or_else(|| anyhow!("{} has no tokenizer: vocab.json, merges.txt and tokenizer_config.json belong beside the model", dir.display()))?;
    let prompter = speech_gguf::prompter(app, &tokenizer)?;
    if prompter.encode("<|im_start|>")?.len() != 1 {
        bail!("{} is not Qwen3-TTS's: it does not know <|im_start|>", tokenizer.display());
    }
    Ok(Files { model: model.to_owned(), codec, rest, hears, prompter, facts: read(model)? })
}

/// The languages by their codes.
const CODES: &[(&str, &str)] = &[("zh", "chinese"), ("en", "english"), ("de", "german"), ("it", "italian"), ("pt", "portuguese"), ("es", "spanish"), ("ja", "japanese"), ("ko", "korean"), ("fr", "french"), ("ru", "russian")];

/// A code's language ("" stays "").
pub fn language_of(code: &str) -> &str {
    CODES.iter().find(|c| c.0 == code).map_or(code, |c| c.1)
}

/// A language as the model has it: its English name or its code. None: left to the model.
fn language(f: &Facts, s: &str) -> Result<Option<String>> {
    let low = s.trim().to_lowercase();
    if low.is_empty() || low == "auto" || low == "none" {
        return Ok(None);
    }
    let name = language_of(&low);
    if !f.languages.contains_key(name) || name.contains("dialect") {
        let all: Vec<&str> = f.languages.keys().filter(|l| !l.contains("dialect")).map(String::as_str).collect();
        bail!("Qwen3-TTS does not know the language {s:?}; it knows: {}", all.join(", "));
    }
    Ok(Some(name.to_owned()))
}

/// The ids a piece begins with: its language's (a voice's dialect where Chinese is spoken or nothing is said), its voice's.
fn ids(f: &Facts, language: Option<&str>, voice: &str) -> Result<(Option<i64>, Option<i64>)> {
    let (id, dialect) = if f.kind == Kind::CustomVoice {
        let (id, d) = f.voices.get(&plain(voice)).ok_or_else(|| {
            let all = f.voices.keys().map(String::as_str).collect::<Vec<_>>().join(", ");
            if voice.trim().is_empty() { anyhow!("choose a voice of the model: {all}") } else { anyhow!("the model has no voice called {voice:?}; it has: {all}") }
        })?;
        (Some(*id), d.as_deref())
    } else {
        (None, None)
    };
    let l = match (language, dialect) {
        (None | Some("chinese"), Some(d)) => Some(*f.languages.get(d).ok_or_else(|| anyhow!("the model has no id for {d}"))?),
        (Some(l), _) => f.languages.get(l).copied(),
        (None, None) => None,
    };
    Ok((l, id))
}

/// The tokens of what is said and of how: as the package's chat texts, without what the network never sees of them.
fn said(p: &Prompter, text: &str) -> Result<Vec<u32>> {
    let mut t = p.encode(&format!("<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n"))?;
    // (the last five are those behind the text)
    if t.len() < 9 {
        bail!("no text to say");
    }
    t.truncate(t.len() - 5);
    Ok(t)
}
fn told(p: &Prompter, how: &str) -> Result<Vec<u32>> {
    if how.trim().is_empty() {
        return Ok(Vec::new());
    }
    p.encode(&format!("<|im_start|>user\n{how}<|im_end|>\n"))
}
fn words(p: &Prompter, text: &str) -> Result<Vec<u32>> {
    let t = p.encode(&format!("<|im_start|>assistant\n{text}<|im_end|>\n"))?;
    Ok(t[3..t.len() - 2].to_vec())
}

/// What was asked for that this model cannot do.
fn misses(f: &Facts, reference: bool, voice: &str, how: &str) -> Result<()> {
    if reference && f.kind != Kind::Base {
        bail!("this Qwen3-TTS does not follow a recorded voice: its Base models do");
    }
    if !reference && f.kind == Kind::Base {
        bail!("Qwen3-TTS Base speaks in the voice of a recording: give it a reference sound");
    }
    if f.kind == Kind::Base && !(voice.trim().is_empty() && how.trim().is_empty()) {
        bail!("Qwen3-TTS Base takes the voice of its reference sound, not one in words, and is not told how to speak");
    }
    if f.kind == Kind::CustomVoice && !f.told && !how.trim().is_empty() {
        bail!("the 0.6B model cannot be told how to speak: the 1.7B can");
    }
    Ok(())
}

/// Says every line, all of them at once.
pub async fn say(ctx: &Ctx<'_>, ins: &Inputs<'_>, f: &Files, t: &Task, hear: Option<Hear<'_>>) -> Result<(Vec<Made>, Value)> {
    let (p, facts) = (&f.prompter, &f.facts);
    // (a codec that does not hear: the voice's vector is what there is of a recording)
    let (alone, clean) = (ins.b("voice_only", false) || !f.hears, ins.b("denoise", false));
    // the recordings: each voice's as one, and those of voices put together
    let mut heard: Vec<Value> = Vec::new();
    let mut follow: Vec<(Option<usize>, Vec<(usize, f32)>)> = Vec::new();
    for v in &t.cast {
        if v.ahead.is_some() {
            bail!("Qwen3-TTS follows one recording: it does not go on from another");
        }
        let mut own = |x: PathBuf, said: Vec<u32>| {
            heard.push(json!({"path": x, "words": said}));
            heard.len() - 1
        };
        if v.mix.is_empty() {
            if v.takes.is_empty() {
                follow.push((None, Vec::new()));
                continue;
            }
            let (x, rate, said) = voices::one(ctx, &v.takes, RATE, clean).await?;
            let file = put(ctx.file("voice.f32"), x, rate, RATE).await?;
            let said = if alone || said.trim().is_empty() { Vec::new() } else { words(p, &said)? };
            follow.push((Some(own(file, said)), Vec::new()));
        } else {
            let mut m = Vec::new();
            for (v, share) in &v.mix {
                if v.takes.is_empty() {
                    bail!("a voice can only be mixed out of recordings: {:?} is a description", v.name);
                }
                let (x, rate, _) = voices::one(ctx, &v.takes, RATE, clean).await?;
                m.push((own(put(ctx.file("voice.f32"), x, rate, RATE).await?, Vec::new()), *share));
            }
            follow.push((None, m));
        }
    }
    let first = ins.lit("text_first").is_some().then(|| ins.b("text_first", true)).unwrap_or(facts.kind != Kind::Base);
    let mut pieces = Vec::new();
    for l in &t.lines {
        let v = &t.cast[l.who];
        let (own, mixed) = &follow[l.who];
        let reference = own.is_some() || !mixed.is_empty();
        // (what a kept voice says of itself is nothing Base was asked)
        let spare = facts.kind == Kind::Base && v.kept;
        let how = if !l.how.is_empty() || spare { &l.how } else { &v.how };
        let voice = if spare { "" } else { v.voice.as_str() };
        misses(facts, reference, voice, how)?;
        // (a voice in words may come as either: it is the one thing this kind is told)
        let how = if facts.kind == Kind::VoiceDesign { [v.voice.trim(), how.trim()].iter().filter(|s| !s.is_empty()).copied().collect::<Vec<_>>().join("\n") } else { how.clone() };
        let lang = language(facts, &v.language)?;
        let blend = if facts.kind == Kind::CustomVoice { script::mix(voice) } else { None };
        let mut piece = json!({"tokens": said(p, &l.text)?, "instruct": told(p, &how)?, "voice": own.map_or(-1, |k| k as i64), "text_first": first, "seed": l.seed});
        let one = blend.as_ref().map_or(voice, |b| b.iter().fold(&b[0], |a, v| if v.1 > a.1 { v } else { a }).0.as_str());
        let (lang, id) = ids(facts, lang.as_deref(), one)?;
        (piece["language"], piece["speaker"]) = (json!(lang.unwrap_or(-1)), json!(id.unwrap_or(-1)));
        if let Some(b) = blend {
            // (nobody's dialect)
            piece["language"] = json!(language(facts, &v.language)?.and_then(|l| facts.languages.get(&l).copied()).unwrap_or(-1));
            piece["mix"] = b.iter().map(|(n, w)| Ok(json!([ids(facts, None, n)?.1, w]))).collect::<Result<Vec<_>>>()?.into();
        }
        if !mixed.is_empty() {
            piece["mix_voices"] = json!(mixed);
        }
        pieces.push(piece);
    }
    let (heat, k, top) = (number(ins, "temperature", 0.9, 0.0, 5.0)?, number(ins, "top_k", 50.0, 0.0, 2048.0)?, number(ins, "top_p", 1.0, 0.01, 1.0)?);
    let most = ins.f("max_seconds").filter(|s| *s > 0.0).map_or(MAX_FRAMES, |s| ((s * FRAMES).ceil() as u32).clamp(1, MAX_FRAMES));
    let file = ctx.file("speech.f32");
    // (the codes behind the first of a frame as that one, unless told otherwise)
    let mut cmd = json!({"cmd": "speech", "model": f.model, "codec": f.codec, "pieces": pieces, "voices": heard,
        "temperature": heat, "top_k": k as u32, "top_p": top, "repetition_penalty": number(ins, "repetition_penalty", 1.05, 0.1, 10.0)?,
        "sub_temperature": number(ins, "sub_temperature", heat, 0.0, 5.0)?, "sub_top_k": number(ins, "sub_top_k", k, 0.0, 2048.0)? as u32, "sub_top_p": number(ins, "sub_top_p", top, 0.01, 1.0)?, "max_frames": most, "output": file});
    t.head(&mut cmd);
    if let Some(r) = &f.rest {
        cmd["rest"] = json!(r);
    }
    if hear.is_some() {
        cmd["stream"] = json!(LIVE);
    }
    let mut done = ctx.engine_heard(cmd, hear).await?;
    let lens = lengths(&done, t.lines.len())?;
    if lens.contains(&0) {
        bail!("the model said nothing: try another seed");
    }
    let sounds = if hear.is_some() { vec![Vec::new(); lens.len()] } else { tokio::task::spawn_blocking(move || samples_in(&file, &lens)).await?? };
    Ok((sounds.into_iter().zip(&t.lines).map(|(samples, l)| Made { samples, seed: l.seed, ..Made::default() }).collect(), done["timings"].take()))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn config(kind: &str, size: &str) -> Value {
        json!({"model_type": "qwen3_tts", "tts_model_type": kind, "tts_model_size": size, "talker_config": {
            "codec_language_id": {"chinese": 2055, "english": 2050, "japanese": 2058, "sichuan_dialect": 2062},
            "spk_id": if kind == "custom_voice" { json!({"vivian": 3065, "uncle_fu": 3010, "eric": 2875}) } else { json!({}) },
            "spk_is_dialect": if kind == "custom_voice" { json!({"vivian": false, "uncle_fu": false, "eric": "sichuan_dialect"}) } else { json!({}) }}})
    }

    fn facts(kind: &str, size: &str) -> Facts {
        static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let d = std::env::temp_dir().join(format!("korat-qtts-{}-{}", N.fetch_add(1, std::sync::atomic::Ordering::SeqCst), std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("config.json"), config(kind, size).to_string()).unwrap();
        let f = read(&d.join("model.safetensors")).unwrap();
        let _ = std::fs::remove_dir_all(&d);
        f
    }

    #[test]
    fn a_model_says_what_it_can_do() {
        let (big, small, base, design) = (facts("custom_voice", "1b7"), facts("custom_voice", "0b6"), facts("base", "1b7"), facts("voice_design", "1b7"));
        assert_eq!((big.kind, big.told, small.told, base.told, design.told), (Kind::CustomVoice, true, false, false, false));
        assert_eq!(big.voices.keys().collect::<Vec<_>>(), ["eric", "uncle_fu", "vivian"]);
        assert!(base.voices.is_empty() && design.kind == Kind::VoiceDesign);
        assert!(read(Path::new("/nowhere/model.safetensors")).unwrap_err().to_string().contains("its folder whole"));
    }

    #[test]
    fn languages_voices_and_dialects() {
        let f = facts("custom_voice", "1b7");
        assert_eq!(language(&f, "EN").unwrap().as_deref(), Some("english"));
        assert_eq!(language(&f, "Japanese").unwrap().as_deref(), Some("japanese"));
        assert_eq!(language(&f, "auto").unwrap(), None);
        for bad in ["fr", "sichuan_dialect", "Klingon"] {
            assert!(language(&f, bad).unwrap_err().to_string().contains("it knows: chinese, english, japanese"), "{bad}");
        }
        let of = |l: Option<&str>, v: &str| ids(&f, l, v).map_err(|e| e.to_string());
        assert_eq!(of(Some("english"), "Vivian"), Ok((Some(2050), Some(3065))));
        assert_eq!(of(None, "Uncle Fu"), Ok((None, Some(3010))));
        // (Eric speaks his dialect, unless another language is asked for)
        assert_eq!((of(None, "eric"), of(Some("chinese"), "eric")), (Ok((Some(2062), Some(2875))), Ok((Some(2062), Some(2875)))));
        assert_eq!(of(Some("english"), "eric"), Ok((Some(2050), Some(2875))));
        assert!(of(None, "alloy").unwrap_err().contains("eric, uncle_fu, vivian") && of(None, "").unwrap_err().starts_with("choose a voice"));
        assert_eq!(ids(&facts("base", "1b7"), Some("chinese"), "").unwrap(), (Some(2055), None));
    }

    #[test]
    fn prompts_without_what_the_network_never_sees() {
        let d = std::env::temp_dir().join(format!("korat-qtts-tok-{}", std::process::id()));
        crate::bpe::tests::small(&d);
        let p = Prompter::load_plain(&d.join("vocab.json")).unwrap();
        // (a vocabulary of bytes: "assistant\n" is ten tokens here where the real one has two; what counts is where it is cut)
        let whole = p.encode("<|im_start|>assistant\nhello w<|im_end|>\n<|im_start|>assistant\n").unwrap();
        assert_eq!(said(&p, "hello w").unwrap(), whole[..whole.len() - 5]);
        assert!(told(&p, " ").unwrap().is_empty());
        assert_eq!(told(&p, "hello").unwrap(), p.encode("<|im_start|>user\nhello<|im_end|>\n").unwrap());
        let _ = std::fs::remove_dir_all(&d);
    }
}
