//! Kokoro-82M (hexgrad, 24 kHz; v1.0 with 54 voices in nine languages, v1.1-zh with a hundred Chinese ones) among the speech models (speech.rs): what its folder has, its
//! voices and their mixtures, and its pieces. The words become phonemes in phones/ (misaki's rules), as its own package does it (github hexgrad/kokoro, Apache-2.0); a voice's
//! first letter says which language it speaks.

use crate::graph::{Ctx, Inputs};
use crate::models;
use crate::phones::{self, Lang};
use crate::speech::{lengths, samples_in, Hear, Made, Task};
use crate::speech_gguf;
use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

pub const FAMILY: &str = "kokoro";
/// The second file of llama.cpp's GGUF pair (mmproj-Kokoro-..): all but PL-BERT, and the voices.
pub const REST: &str = "kokoro_rest";
pub const RATE: u32 = 24_000;
/// What of a request it takes beside what every model does (speech.rs `takes`): nothing.
pub const TAKES: &[&str] = &[];
/// OpenAI's voices as Kokoro-FastAPI, the server most of its users run, has them.
const OPENAI: &[(&str, &str)] = &[
    ("alloy", "am_adam"), ("ash", "af_nicole"), ("ballad", "bm_fable"), ("cedar", "am_fenrir"), ("coral", "bf_emma"), ("echo", "af_bella"), ("fable", "af_sarah"),
    ("marin", "af_heart"), ("nova", "bf_isabella"), ("onyx", "bm_george"), ("sage", "am_michael"), ("shimmer", "af_sky"), ("verse", "am_puck"),
];
/// Whether that is a name of OpenAI's voices (clients of its call always name one).
pub fn openai(name: &str) -> bool {
    OPENAI.iter().any(|o| o.0.eq_ignore_ascii_case(name))
}
/// The languages by what a node or a call names them: codes of the official package, tags, English names.
const LANGUAGES: &[(&str, &[&str], Lang)] = &[
    ("American English", &["en-us", "a", "en", "english"], Lang::American),
    ("British English", &["en-gb", "b"], Lang::British),
    ("Chinese", &["zh", "z", "zh-cn", "mandarin chinese"], Lang::Chinese),
    ("Japanese", &["ja", "j"], Lang::Japanese),
    ("Spanish", &["es", "e"], Lang::Spanish),
    ("French", &["fr", "fr-fr", "f"], Lang::French),
    ("Hindi", &["hi", "h"], Lang::Hindi),
    ("Italian", &["it", "i"], Lang::Italian),
    ("Portuguese", &["pt", "pt-br", "p", "brazilian portuguese"], Lang::Portuguese),
];

/// By the names in its files: the published .pth (a dict a part, "module." in front), or the same as safetensors.
pub fn is_kokoro(keys: &[&str]) -> bool {
    let ends = |e: &str| keys.iter().any(|k| k.ends_with(e));
    // (names an exporter to ONNX leaves as they are)
    ends("generator.m_source.l_linear.bias") && ends("predictor.text_encoder.lstms.1.fc.weight") && ends("encoder.embedding_hidden_mapping_in.bias")
        || ends("generator.m_source.l_linear.bias") && ends("text_encoder.lstms.1.fc.weight") && ends("encoder.embedding_hidden_mapping_in.bias")
}

/// The folder a model's other files are in: its own, or the one above "onnx" (as transformers.js has them).
fn home(model: &Path) -> &Path {
    let own = model.parent().unwrap_or(Path::new(""));
    if own.file_name().is_some_and(|n| n == "onnx") { own.parent().unwrap_or(own) } else { own }
}

/// A voice's name and where its table is: a file, or one tensor of a file.
type Voice = (String, PathBuf, String);

/// The file that goes with a GGUF model, in its folder.
fn rest(model: &Path) -> Option<PathBuf> {
    if !models::is_gguf(model) || speech_gguf::is_package(model) {
        return None;
    }
    let mut all: Vec<PathBuf> = crate::packed::list(model.parent()?).into_iter().filter(|p| models::is_gguf(p) && models::classify(p).family == REST).collect();
    all.sort();
    all.into_iter().next()
}

/// A model's voices.
fn voices(model: &Path) -> Vec<Voice> {
    let dir = home(model).join("voices");
    if speech_gguf::is_package(model) {
        // (audio.cpp's package keeps the tables in it: engine/src/core/gguf.h "inside")
        let g = models::gguf(model);
        let names = g.as_ref().and_then(|g| g.kv.get("audiocpp.embedded_files.names")).and_then(Value::as_array);
        let one = |n: &Value| {
            let n = n.as_str()?;
            let mut p = model.as_os_str().to_owned();
            p.push("!");
            p.push(n);
            Some((n.strip_prefix("voices/")?.strip_suffix(".bin")?.to_owned(), PathBuf::from(p), String::new()))
        };
        let mut v: Vec<Voice> = names.into_iter().flatten().filter_map(one).collect();
        v.sort_by(|a, b| (a.0 != "af_heart", &a.0).cmp(&(b.0 != "af_heart", &b.0)));
        return v;
    }
    let within = rest(model).and_then(|p| Some((models::gguf(&p)?, p)));
    let mut v: Vec<Voice> = within.iter().flat_map(|(g, p)| g.tensors.iter().filter_map(|t| Some((t.name.strip_prefix("voice.")?.to_owned(), p.clone(), t.name.clone())))).collect();
    v.extend( std::fs::read_dir(dir).into_iter().flatten().flatten().map(|e| e.path())
        .filter(|p| matches!(p.extension().and_then(|x| x.to_str()), Some("pt" | "safetensors" | "bin")))
        .filter_map(|p| Some((p.file_stem()?.to_str()?.to_owned(), p.clone(), String::new()))));
    // (the one its package's examples speak with first)
    v.sort_by(|a, b| (a.0 != "af_heart", &a.0).cmp(&(b.0 != "af_heart", &b.0)));
    v.dedup_by(|a, b| a.0 == b.0);
    v
}

/// The phonemes' numbers, and whether it is v1.1-zh (whose table has bopomofo).
fn table(model: &Path) -> Result<(HashMap<char, u32>, bool)> {
    if let Some(tokens) = Some(model).filter(|m| models::is_gguf(m)).and_then(models::gguf_tokens) {
        let one = |s: &str| s.chars().next().filter(|_| s.chars().count() == 1);
        let t: HashMap<char, u32> = tokens.iter().enumerate().filter_map(|(i, s)| Some((one(s)?, i as u32))).collect();
        let zh = t.contains_key(&'ㄅ');
        return Ok((t, zh));
    }
    // (config.json has the table; in the ONNX folders tokenizer.json does)
    let own = |n: &str| std::fs::read(home(model).join(n)).ok().and_then(|b| serde_json::from_slice::<Value>(&b).ok());
    if let Some(t) = own("config.json").filter(|c| c["vocab"].is_null()).and_then(|_| own("tokenizer.json")) {
        let t: HashMap<char, u32> = t["model"]["vocab"].as_object().into_iter().flatten().filter(|(k, _)| k.chars().count() == 1).filter_map(|(k, v)| Some((k.chars().next()?, v.as_u64()? as u32))).collect();
        if !t.is_empty() {
            let zh = t.contains_key(&'ㄅ');
            return Ok((t, zh));
        }
    }
    let p = home(model).join("config.json");
    let text = if speech_gguf::is_package(model) { speech_gguf::text_in(model, "config.json")? } else { std::fs::read_to_string(&p).map_err(|_| anyhow!("{} is not there: Kokoro needs the config.json of its folder", p.display()))? };
    let v: Value = serde_json::from_str(&text).with_context(|| p.display().to_string())?;
    let t: HashMap<char, u32> = v["vocab"].as_object().into_iter().flatten().filter_map(|(k, v)| Some((k.chars().next()?, v.as_u64()? as u32))).collect();
    if t.is_empty() {
        bail!("{} has no vocab: it is not Kokoro's", p.display());
    }
    let zh = t.contains_key(&'ㄅ');
    Ok((t, zh))
}

/// What a listing says it can do (speech.rs `can`).
pub fn can(model: &Path) -> Value {
    let names: Vec<String> = voices(model).into_iter().map(|v| v.0).collect();
    let mut spoken: Vec<&str> = Vec::new();
    // (those of whom it knows words, not only phonemes)
    for (name, _, lang) in LANGUAGES {
        if names.iter().any(|v| Lang::of_voice(v, false) == Some(*lang)) {
            spoken.push(name);
        }
    }
    // (its seed is the breath behind the voice alone: nobody chooses by it)
    json!({"reference": false, "voices": names, "mix": true, "seed": false, "languages": spoken})
}

/// A voice, or a mixture: names with "+" or "," between them, a part's weight in brackets behind it ("af_bella(2)+af_sky") or after a star. Without weights the plain mean, as officially.
fn mixture(voice: &str, have: &[Voice]) -> Result<Vec<(usize, f32)>> {
    let voice = voice.trim();
    if matches!(voice.to_lowercase().as_str(), "" | "auto" | "default") {
        return Ok(vec![(0, 1.0)]);
    }
    let joined = voice.split(',').map(str::trim).filter(|p| !p.is_empty()).collect::<Vec<_>>().join("+");
    let parts = if joined.contains('+') { crate::script::mix(&joined).ok_or_else(|| anyhow!("{voice:?} is no mixture of voices: write af_bella(2)+af_sky(1)"))? } else { vec![(joined, 1.0)] };
    parts.into_iter().filter(|p| p.1 > 0.0).map(|(name, w)| {
        let low = name.to_lowercase();
        let find = |n: &str| have.iter().position(|v| v.0 == n);
        let k = find(&name).or_else(|| find(&low)).or_else(|| OPENAI.iter().find(|o| o.0 == low).and_then(|o| find(o.1)));
        Ok((k.ok_or_else(|| anyhow!("Kokoro has no voice called {name:?} here; in its folder voices: {}", have.iter().map(|v| v.0.as_str()).collect::<Vec<_>>().join(", ")))?, w))
    }).collect()
}

/// The language of a text: what was asked for, else the voice's, but that of the letters where the voice's has none of them (its rules would leave them out).
fn language(asked: &str, voice: &str, text: &str, v11: bool) -> Result<Lang> {
    let chinese = if v11 { Lang::Chinese11 } else { Lang::Chinese };
    let low = asked.trim().to_lowercase();
    if !low.is_empty() && low != "auto" {
        let l = LANGUAGES.iter().find(|l| l.0.to_lowercase() == low || l.1.contains(&low.as_str())).map(|l| l.2);
        let l = l.ok_or_else(|| anyhow!("Kokoro does not know the language {asked:?}; it knows: {}", LANGUAGES.iter().map(|l| l.0).collect::<Vec<_>>().join(", ")))?;
        // ("English" is the voice's own kind of it)
        return Ok(match l {
            Lang::Chinese => chinese,
            Lang::American if matches!(low.as_str(), "en" | "english") && Lang::of_voice(voice, v11) == Some(Lang::British) => Lang::British,
            l => l,
        });
    }
    let own = Lang::of_voice(voice, v11).unwrap_or(Lang::American);
    let any = |f: &dyn Fn(char) -> bool| text.chars().any(f);
    let (kana, han) = (any(&|c| ('\u{3041}'..='\u{30ff}').contains(&c)), any(&|c| ('\u{4e00}'..='\u{9fff}').contains(&c)));
    Ok(match own {
        Lang::Chinese | Lang::Chinese11 | Lang::Japanese => own,
        _ if kana => Lang::Japanese,
        _ if han => chinese,
        l => l,
    })
}

pub struct Files {
    model: PathBuf,
    /// its voices: name, table
    have: Vec<Voice>,
    rest: Option<PathBuf>,
    ids: HashMap<char, u32>,
    /// v1.1-zh: Chinese in other symbols
    v11: bool,
}

pub fn files(model: &Path) -> Result<Files> {
    let rest = rest(model);
    if rest.is_none() && models::is_gguf(model) && !speech_gguf::is_package(model) {
        bail!("{} is one of two files: mmproj-Kokoro-..gguf of the same page belongs beside it", model.display());
    }
    let have = voices(model);
    if have.is_empty() {
        bail!("no voices: the folder voices of Kokoro's repository belongs beside {}", model.display());
    }
    let (ids, v11) = table(model)?;
    Ok(Files { model: model.to_owned(), have, rest, ids, v11 })
}

impl Files {
    pub fn knows(&self, voice: &str) -> bool {
        mixture(voice, &self.have).is_ok()
    }
}

/// A text as the engine gets it: phonemes' numbers with the row of the voice's table they go by. The phonemes too, and which words they are of.
#[derive(Debug)]
struct Piece {
    asks: Value,
    phonemes: String,
    /// (English only) a word, how many phonemes it has, whether a space stands behind it
    words: Vec<(String, usize, bool)>,
}

fn pieces(f: &Files, text: &str, first: &str, asked: &str) -> Result<Vec<Piece>> {
    let lang = language(asked, first, text, f.v11)?;
    let mut out = Vec::new();
    for p in phones::pieces(text, lang, None)? {
        let known = |s: &str| s.chars().filter(|c| f.ids.contains_key(c)).count();
        let tokens: Vec<u32> = p.phonemes.chars().filter_map(|c| f.ids.get(&c).copied()).collect();
        if !tokens.is_empty() {
            let words = p.words.iter().map(|w| (w.text.clone(), known(&w.phonemes), w.space)).collect();
            // (the row goes by the phonemes as they stand, those the table lacks with them)
            out.push(Piece { asks: json!({"tokens": tokens, "row": p.phonemes.chars().count() - 1}), phonemes: p.phonemes, words });
        }
    }
    if out.is_empty() {
        bail!("nothing of this text can be spoken: {text:?}");
    }
    Ok(out)
}

/// When each word is said, in seconds: `frames` how long the start, every phoneme and the end last (600 samples each). kokoro/pipeline.py `join_timestamps`: a space goes half to the word before it.
fn times(words: &[(String, usize, bool)], frames: &[u64]) -> Vec<(String, f64, f64)> {
    let mut out = Vec::new();
    if frames.len() < 3 {
        return out;
    }
    // (counted in half frames)
    let mut left = 2 * frames[0].saturating_sub(3);
    let mut right = left;
    let mut i = 1;
    for (text, n, space) in words {
        if i + 1 >= frames.len() {
            break;
        }
        if *n == 0 {
            if *space {
                // (as there: the length of what stands behind the space)
                i += 1;
                let d = frames.get(i).copied().unwrap_or(0);
                left = right + d;
                right = left + d;
                i += 1;
            }
            continue;
        }
        let j = i + n;
        if j >= frames.len() {
            break;
        }
        let begin = left;
        let quiet = if *space { frames[j] } else { 0 };
        left = right + 2 * frames[i..j].iter().sum::<u64>() + quiet;
        out.push((text.clone(), begin as f64 / 80.0, left as f64 / 80.0));
        right = left + quiet;
        i = j + usize::from(*space);
    }
    out
}

/// Says every line, their pieces side by side.
pub async fn say(ctx: &Ctx<'_>, _ins: &Inputs<'_>, f: &Files, t: &Task, hear: Option<Hear<'_>>) -> Result<(Vec<Made>, Value)> {
    if !t.loras.is_empty() {
        bail!("Kokoro takes no LoRAs");
    }
    let mut mixes = Vec::new();
    for v in &t.cast {
        if !v.takes.is_empty() || v.ahead.is_some() || !v.mix.is_empty() {
            bail!("Kokoro speaks in its own voices: it cannot take one from a recording");
        }
        if !v.how.trim().is_empty() && !v.kept || t.lines.iter().any(|l| !l.how.trim().is_empty()) {
            bail!("Kokoro is not told how to speak: a voice, a language and the speed are all it takes");
        }
        // (a voice that is kept as a description is none of its)
        mixes.push(if v.kept && mixture(&v.voice, &f.have).is_err() { vec![(0, 1.0)] } else { mixture(&v.voice, &f.have)? });
    }
    // which line each piece is of, and whether it is its last
    let (mut list, mut of, mut said, mut words) = (Vec::new(), Vec::new(), vec![String::new(); t.lines.len()], Vec::new());
    for (i, l) in t.lines.iter().enumerate() {
        let own = pieces(f, &l.text, &f.have[mixes[l.who][0].0].0, &t.cast[l.who].language)?;
        let n = own.len();
        for (j, mut p) in own.into_iter().enumerate() {
            (p.asks["voice"], p.asks["speed"], p.asks["seed"]) = (json!(l.who), json!(l.speed), json!(l.seed.wrapping_add(j as u64 * 1_000_003)));
            list.push(p.asks);
            of.push((i, j + 1 == n));
            words.push(p.words);
            said[i] = [std::mem::take(&mut said[i]), p.phonemes].iter().filter(|s| !s.is_empty()).cloned().collect::<Vec<_>>().join(" ");
        }
    }
    let file = ctx.file("speech.f32");
    let voices: Vec<Value> = mixes.iter().map(|m| m.iter().map(|(k, w)| json!({"path": f.have[*k].1, "tensor": f.have[*k].2, "weight": w})).collect()).collect();
    let mut cmd = json!({"cmd": "speech", "model": f.model, "pieces": list, "voices": voices, "output": file});
    if let Some(p) = &f.rest {
        cmd["codec"] = json!(p);
    }
    let mut done = if let Some(hear) = hear {
        cmd["stream"] = json!(1);
        let each = |x: &[f32], k: usize, end: bool| hear(x, of[k].0, end && of[k].1);
        ctx.engine_heard(cmd, Some(&each)).await?
    } else {
        ctx.engine(cmd).await?
    };
    // (a line's length, and when its words are said in it)
    let (mut lens, mut spoken) = (vec![0; t.lines.len()], vec![Vec::new(); t.lines.len()]);
    for (k, n) in lengths(&done, of.len())?.into_iter().enumerate() {
        let (i, at) = (of[k].0, lens[of[k].0] as f64 / f64::from(RATE));
        let frames: Vec<u64> = done["frames"][k].as_array().into_iter().flatten().filter_map(Value::as_u64).collect();
        spoken[i].extend(times(&words[k], &frames).into_iter().map(|(w, a, b)| json!({"text": w, "start": at + a, "end": at + b})));
        lens[i] += n;
    }
    let sounds = if hear.is_some() { vec![Vec::new(); lens.len()] } else { tokio::task::spawn_blocking(move || samples_in(&file, &lens)).await?? };
    let made = sounds.into_iter().zip(said).zip(spoken).zip(&t.lines).map(|(((samples, phonemes), words), l)| {
        let mut own: serde_json::Map<String, Value> = [("phonemes".to_owned(), json!(phonemes))].into_iter().collect();
        if !words.is_empty() {
            own.insert("words".into(), json!(words));
        }
        Made { samples, seed: l.seed, own }
    });
    Ok((made.collect(), done["timings"].take()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The folders other people publish it in: transformers.js's ONNX one, llama.cpp's pair of GGUF files.
    #[test]
    fn other_peoples_folders() {
        let d = std::env::temp_dir().join(format!("korat-kokoro-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(d.join("a/onnx")).unwrap();
        std::fs::create_dir_all(d.join("a/voices")).unwrap();
        std::fs::create_dir_all(d.join("b")).unwrap();
        let of = |p: &Path| (models::classify(p).role, models::classify(p).family);
        let onnx = d.join("a/onnx/model.onnx");
        std::fs::write(&onnx, crate::onnx::tests::small(&["encoder.predictor.text_encoder.lstms.1.fc.weight", "encoder.bert.encoder.embedding_hidden_mapping_in.bias", "decoder.generator.m_source.l_linear.bias"])).unwrap();
        std::fs::write(d.join("a/config.json"), r#"{"model_type": "style_text_to_speech_2"}"#).unwrap();
        std::fs::write(d.join("a/tokenizer.json"), r#"{"model": {"vocab": {"$": 0, ";": 1, "a": 43}}}"#).unwrap();
        std::fs::write(d.join("a/voices/af_sky.bin"), [0u8; 1024]).unwrap();
        assert_eq!(of(&onnx), ("speech", FAMILY));
        let f = files(&onnx).unwrap();
        assert_eq!((f.have[0].0.as_str(), f.have[0].2.as_str(), f.ids[&'a'], f.v11, f.rest.is_none()), ("af_sky", "", 43, false, true));

        let (lm, more) = (d.join("b/Kokoro-82M-F32.gguf"), d.join("b/mmproj-Kokoro-82M-F16.gguf"));
        let write = crate::gguf_lm::tests::write;
        write(&lm, &[("general.architecture", json!("kokoro")), ("tokenizer.ggml.tokens", json!(["<pad>", ";", "[UNUSED_2]", "a"]))], &[("token_embd_proj.weight", &[128, 768], 0)]);
        assert!(files(&lm).err().unwrap().to_string().contains("mmproj-Kokoro"));
        write(&more, &[("general.architecture", json!("clip")), ("clip.gen.audio.projector_type", json!("kokoro"))], &[("a.gen.bert_enc.weight", &[768, 512], 0), ("voice.af_bella", &[256, 510], 0), ("voice.af_heart", &[256, 510], 0)]);
        assert_eq!((of(&lm), of(&more)), (("speech", FAMILY), ("speech_codec", REST)));
        let f = files(&lm).unwrap();
        assert_eq!((f.have.len(), f.have[0].0.as_str(), &f.have[0].1, f.have[0].2.as_str(), f.rest.as_ref()), (2, "af_heart", &more, "voice.af_heart", Some(&more)));
        assert_eq!((f.ids.len(), f.ids[&'a']), (2, 3));
        std::fs::remove_dir_all(&d).unwrap();
    }

    fn here() -> Vec<Voice> {
        ["af_heart", "af_bella", "af_sky", "am_adam", "bf_emma", "zf_xiaobei"].iter().map(|n| (n.to_string(), PathBuf::from(format!("{n}.pt")), String::new())).collect()
    }

    #[test]
    fn a_voice_or_a_mixture_by_name() {
        let v = here();
        assert_eq!(mixture("", &v).unwrap(), [(0, 1.0)]);
        assert_eq!(mixture("bf_emma", &v).unwrap(), [(4, 1.0)]);
        assert_eq!(mixture("af_bella,af_sky", &v).unwrap(), [(1, 0.5), (2, 0.5)]);
        assert_eq!(mixture("af_bella(3) + AF_SKY(1)", &v).unwrap(), [(1, 0.75), (2, 0.25)]);
        assert_eq!(mixture("af_bella*0.5+af_sky*0", &v).unwrap(), [(1, 1.0)]);
        assert_eq!(mixture("alloy", &v).unwrap(), [(3, 1.0)]);
        assert_eq!(mixture("Coral", &v).unwrap(), [(4, 1.0)]);
        for bad in ["onyx", "af_bella+af_sky(x)", "af_bella(0)+af_sky(0)", "nobody"] {
            assert!(mixture(bad, &v).is_err(), "{bad}");
        }
    }

    #[test]
    fn a_text_is_said_in_the_language_of_its_voice() {
        let l = |a: &str, v: &str, t: &str| language(a, v, t, false).unwrap();
        assert_eq!(l("", "af_heart", "Hello"), Lang::American);
        assert_eq!(l("auto", "bf_emma", "Hello"), Lang::British);
        assert_eq!(l("English", "bf_emma", "Hello"), Lang::British);
        assert_eq!(l("en-us", "bf_emma", "Hello"), Lang::American);
        assert_eq!(l("", "zf_xiaobei", "Hello"), Lang::Chinese);
        assert_eq!(l("", "af_heart", "你好"), Lang::Chinese);
        assert_eq!(l("", "af_heart", "こんにちは"), Lang::Japanese);
        assert_eq!(language("", "zf_001", "你好", true).unwrap(), Lang::Chinese11);
        assert!(language("Klingon", "af_heart", "x", false).is_err());
    }

    /// Worked out by the package's own function (kokoro/pipeline.py), run on these: "Hello world." of 5 and 7 phonemes with a space between, a full stop; a word nothing is said of.
    #[test]
    fn words_have_their_times() {
        let w = |l: &[(&str, usize, bool)]| l.iter().map(|x| (x.0.to_owned(), x.1, x.2)).collect::<Vec<_>>();
        let got = times(&w(&[("Hello", 5, true), ("world", 6, false), (".", 1, false)]), &[8, 2, 3, 1, 4, 5, 2, 3, 3, 3, 2, 2, 4, 6, 9]);
        assert_eq!(got, [("Hello".to_owned(), 0.125, 0.525), ("world".into(), 0.525, 0.975), (".".into(), 0.975, 1.125)]);
        assert_eq!(times(&w(&[("a", 1, false), ("b", 9, false)]), &[3, 4, 5]), [("a".to_owned(), 0.0, 0.1)]);
        assert!(times(&w(&[("a", 1, false)]), &[1, 2]).is_empty());
    }

    #[test]
    fn pieces_are_phonemes_by_the_table() {
        let ids: HashMap<char, u32> = "həlˈO wɜɹd.".chars().enumerate().map(|(i, c)| (c, i as u32 + 1)).collect();
        let f = Files { model: PathBuf::new(), have: here(), rest: None, ids, v11: false };
        let s = pieces(&f, "/həlˈO wˈɜɹld/", "af_heart", "").unwrap();
        assert_eq!((s.len(), s[0].phonemes.as_str(), &s[0].asks["row"]), (1, "həlˈO wˈɜɹld", &json!(11)));
        assert_eq!(s[0].asks["tokens"].as_array().unwrap().len(), 12);
        assert!(pieces(&f, "/ʒ/", "af_heart", "").is_err());
        assert!(pieces(&f, "Привет", "af_heart", "French").unwrap_err().to_string().contains("Latin"));
        assert!(f.knows("af_bella(2)+af_sky") && f.knows("Coral") && !f.knows("nobody"));
    }
}
