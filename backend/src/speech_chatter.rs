//! Chatterbox (ResembleAI, 24 kHz, MIT) among the speech models (speech.rs): the original (English), Multilingual (23 languages), Turbo and Nano (English, with tags like [laugh]).
//! What its folder has, its texts as its own package makes them (github resemble-ai/chatterbox, tts.py, tts_turbo.py, mtl_tts.py, models/tokenizers/tokenizer.py), the voice of a
//! recording, or the one in the folder's conds.pt. Two things its package has are not here: the watermark it puts into every sound (Perth, a network of its own), and the helpers
//! for some languages that are other packages (a reading for kanji: kana only here; Hebrew's vowels and Russian's stress: those texts go as they are, as there without them).

use crate::graph::{Ctx, Inputs, Item};
use crate::jobs::Output;
use crate::models::{self, ModelDirs};
use crate::prompt::Prompter;
use crate::speech::{lengths, number, samples_in, Hear, Made, Task};
use crate::state::App;
use crate::{pcm, speech_gguf, speech_kokoro, voices};
use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use unicode_normalization_alignments::UnicodeNormalization;

pub const FAMILY: &str = "chatterbox";
pub const CODEC: &str = "chatterbox_s3gen";
pub const ENCODER: &str = "chatterbox_ve";
pub const RATE: u32 = 24_000;
/// What its encoders of a voice hear.
const HEARS: u32 = 16_000;
/// Speech tokens of a piece at most (its package's limit: 40 s), 25 a second. Above these seconds a text is said in pieces of so many: as its users' servers do it, it loses its way in long ones.
const MOST: u32 = 1000;
pub const CUTS: (f64, f64) = (20.0, 15.0);
/// Seconds of a recording that can be said anew in one go.
const REPEATS: usize = 300;
/// What of a request it takes beside what every model does (speech.rs `takes`); Turbo and Nano.
pub const TAKES: &[&str] = &["exaggeration", "guidance", "temperature", "top_p", "top_k", "min_p", "repetition_penalty", "steps", "denoise"];
const TAKES_TURBO: &[&str] = &["temperature", "top_p", "top_k", "repetition_penalty", "steps", "denoise"];
/// The languages of Multilingual.
const LANGUAGES: &[(&str, &str)] = &[
    ("ar", "Arabic"), ("da", "Danish"), ("de", "German"), ("el", "Greek"), ("en", "English"), ("es", "Spanish"), ("fi", "Finnish"), ("fr", "French"), ("he", "Hebrew"), ("hi", "Hindi"), ("it", "Italian"), ("ja", "Japanese"),
    ("ko", "Korean"), ("ms", "Malay"), ("nl", "Dutch"), ("no", "Norwegian"), ("pl", "Polish"), ("pt", "Portuguese"), ("ru", "Russian"), ("sv", "Swedish"), ("sw", "Swahili"), ("tr", "Turkish"), ("zh", "Chinese"),
];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    English,
    Multilingual,
    Turbo,
}

/// T3 by its tensors' names; its sound decoder, its voice encoder.
pub fn recognise(keys: &[&str]) -> Option<(&'static str, &'static str, &'static str)> {
    let has = |l: &[&str]| l.iter().all(|k| keys.contains(k));
    if has(&["speech_emb.weight", "speech_head.weight", "cond_enc.spkr_enc.weight", "text_emb.weight"]) {
        return Some(("speech", FAMILY, if keys.contains(&"tfmr.h.0.ln_1.weight") { "turbo" } else { "" }));
    }
    if has(&["flow.encoder.pre_lookahead_layer.conv1.weight", "flow.decoder.estimator.time_mlp.linear_1.weight", "mel2wav.m_source.l_linear.weight"]) {
        return Some(("speech_codec", CODEC, ""));
    }
    if has(&["lstm.weight_ih_l2", "proj.weight", "similarity_weight"]) {
        return Some(("speech_codec", ENCODER, ""));
    }
    None
}

/// The rest of llama.cpp's pair: S3Gen, the voice encoder, what T3 has beside its layers, and the voice it comes with.
pub const REST: &str = "chatterbox_rest";

/// Its GGUF files (engine/src/models/chatter_files.h): llama.cpp's pair, CrispASR's two files, the makers' own names. Kind "turbo": the ones of Turbo and Nano, a T3's as its sound decoder's.
pub fn recognise_gguf(g: &models::Gguf) -> Option<(&'static str, &'static str, &'static str)> {
    let turbo = |t: bool| if t { "turbo" } else { "" };
    match g.str("general.architecture") {
        // (a language model whose table ends in the 8194 or 6563 rows of speech)
        "llama" if g.tensor("rope_freqs.weight").is_some() && words(g).is_some() => Some(("speech", FAMILY, "")),
        "gpt2" if g.tensor("output.bias").is_some() && words(g).is_some() => Some(("speech", FAMILY, "turbo")),
        "clip" if g.str("clip.gen.audio.projector_type") == "chatterbox" => Some(("speech_codec", REST, turbo(g.tensor("a.gen.est.time_embed_mixer.weight").is_some()))),
        "chatterbox" if g.tensor("t3.speech_emb.weight").is_some() => Some(("speech", FAMILY, turbo(g.tensor("t3.wpe.weight").is_some()))),
        "chatterbox-s3gen" if g.tensor("s3.fe.an.weight").is_some() => Some(("speech_codec", CODEC, turbo(g.tensor("s3.fd.tmx.weight").is_some()))),
        _ => None,
    }
}

/// How many words the text table of a T3 in a GGUF file has (None: no T3).
fn words(g: &models::Gguf) -> Option<u64> {
    let rows = |n: &str| g.tensor(n).and_then(|t| t.dims.get(1)).copied();
    if let Some(n) = ["t3.text_emb.weight", "text_emb.weight"].iter().find_map(|n| rows(n)) {
        return Some(n);
    }
    let speech = if g.tensor("position_embd.weight").is_some() { 6563 } else { 8194 };
    let named = g.str("general.name").to_lowercase().contains("chatterbox");
    rows("token_embd.weight").filter(|n| named || matches!(n.saturating_sub(speech), 704 | 2454 | 50276)).and_then(|n| n.checked_sub(speech)).filter(|n| *n > 0)
}

/// Which of them a T3 is: its backbone, and how many words its text table has.
fn kind(model: &Path) -> Kind {
    if speech_gguf::is_package(model) {
        // (audio.cpp's: Turbo's, or one with English and Multilingual v2 and v3, of which v3 speaks)
        return if models::classify(model).kind == "turbo" { Kind::Turbo } else { Kind::Multilingual };
    }
    let n = if models::is_gguf(model) { models::read_gguf(model, &[]).and_then(|g| words(&g)) } else { models::tensor_shape(model, "text_emb.weight").first().copied() };
    match n {
        Some(n) if n > 10_000 => Kind::Turbo,
        Some(n) if n > 1000 => Kind::Multilingual,
        _ => Kind::English,
    }
}

/// What a listing says it can do (speech.rs `can`).
pub fn can(model: &Path) -> Value {
    let k = kind(model);
    let languages: Vec<&str> = if k == Kind::Multilingual { LANGUAGES.iter().map(|l| l.0).collect() } else { vec!["en"] };
    json!({"reference": true, "takes": if k == Kind::Turbo { TAKES_TURBO } else { TAKES }, "languages": languages, "own_voice": builtin(model).is_some(), "converts": true})
}

/// The files beside a T3 or an S3Gen.
fn beside(dir: &Path, names: &[&str]) -> Option<PathBuf> {
    names.iter().map(|n| dir.join(n)).find(|p| crate::packed::is_file(p))
}
const S3GEN: &[&str] = &["s3gen.safetensors", "s3gen.pt", "s3gen_v3.safetensors", "s3gen_v3.pt"];
const S3GEN_TURBO: &[&str] = &["s3gen_meanflow.safetensors", "s3gen_meanflow.pt"];

/// A GGUF file of these families in the folder that goes with a T3 of this kind (S3Gen of the makers' names does not say which it is).
fn gguf_beside(dir: &Path, families: &[&str], turbo: bool) -> Option<PathBuf> {
    let mut all: Vec<PathBuf> = crate::packed::list(dir).into_iter().filter(|p| models::is_gguf(p)).collect();
    all.sort();
    all.into_iter().find(|p| {
        let i = models::classify(p);
        families.contains(&i.family) && (i.kind == "turbo") == turbo
    })
}
/// The sound decoder of a T3 of this kind: the makers' file, else a GGUF one.
fn decoder(dir: &Path, turbo: bool) -> Option<PathBuf> {
    beside(dir, if turbo { S3GEN_TURBO } else { S3GEN }).or_else(|| gguf_beside(dir, &[CODEC, REST], turbo))
}
/// The file with the voice a model comes with: conds.pt, else its own GGUF file, or the one that belongs to it.
fn builtin(model: &Path) -> Option<PathBuf> {
    if speech_gguf::is_package(model) {
        if models::classify(model).kind == "turbo" {
            return Some(model.to_owned());
        }
        let mut p = model.as_os_str().to_owned();
        p.push("!conds.pt");
        return Some(PathBuf::from(p));
    }
    let dir = model.parent().unwrap_or(Path::new(""));
    beside(dir, &["conds.pt"]).or_else(|| {
        if !models::is_gguf(model) {
            return None;
        }
        let has = |p: &PathBuf| models::read_gguf(p, &[]).is_some_and(|g| ["conds.gen.prompt_feat", "voice.default.ref_feat"].iter().any(|n| g.tensor(n).is_some()));
        let own = model.to_owned();
        has(&own).then_some(own).or_else(|| gguf_beside(dir, &[REST], models::classify(model).kind == "turbo").filter(has))
    })
}

/// Where the table for Chinese is: in the model's folder, or in the package.
enum Home {
    Folder(PathBuf),
    Package(PathBuf),
}

pub struct Files {
    kind: Kind,
    model: PathBuf,
    codec: PathBuf,
    encoder: Option<PathBuf>,
    /// the voice it comes with
    builtin: Option<PathBuf>,
    prompter: Arc<Prompter>,
    home: Home,
}

pub fn files(app: &App, model: &Path) -> Result<Files> {
    let dir = model.parent().unwrap_or(Path::new(""));
    let kind = kind(model);
    let missing = |what: &str, n: &str| anyhow!("Chatterbox's {what} is not there: {n} beside {}", model.display());
    let turbo = kind == Kind::Turbo;
    if speech_gguf::is_package(model) {
        // (Turbo's holds nothing that hears: it speaks in the voice it comes with)
        let encoder = (!turbo).then(|| speech_gguf::part(model, "voice_encoder/"));
        let t3 = if turbo { model.to_owned() } else { speech_gguf::part(model, "t3_multilingual_v3/") };
        return Ok(Files { kind, model: t3, codec: speech_gguf::part(model, "s3gen/"), encoder, builtin: builtin(model), prompter: app.graph.of_file(model, || tokenizer_in(model))?, home: Home::Package(model.to_owned()) });
    }
    let codec = decoder(dir, turbo).ok_or_else(|| missing("sound decoder", if turbo { S3GEN_TURBO[0] } else { S3GEN[0] }))?;
    let words = match kind { Kind::English => "tokenizer.json", Kind::Multilingual => "grapheme_mtl_merged_expanded_v1.json", Kind::Turbo => "vocab.json" };
    let gguf = models::is_gguf(model);
    let prompter = match beside(dir, &[words]) {
        Some(p) => app.graph.prompter_plain(&p)?,
        None if gguf => app.graph.of_file(model, || tokenizer_in(model))?,
        None => return Err(missing("tokenizer", words)),
    };
    // (the voice encoder: the makers' file, or in the file with the voice)
    let encoder = beside(dir, &["ve.safetensors", "ve.pt"]).or_else(|| gguf_beside(dir, &[ENCODER], false)).or_else(|| {
        [model, codec.as_path()].into_iter().find(|p| models::is_gguf(p) && models::read_gguf(p, &[]).is_some_and(|g| ["ve.lstm.weight_ih_l2", "a.ve.lstm.weight_ih_l2"].iter().any(|n| g.tensor(n).is_some()))).map(Path::to_owned)
    });
    Ok(Files { kind, model: model.to_owned(), codec, encoder, builtin: builtin(model), prompter, home: Home::Folder(dir.to_owned()) })
}

/// The tokenizer a T3's GGUF file carries, as the makers' files have it. CrispASR's have their words as they are; llama.cpp's spelled in GPT-2's bytes, with merges of their own that put a letter's
/// bytes together, and `[SPACE]` as a blank.
fn tokenizer_in(model: &Path) -> Result<tokenizers::Tokenizer> {
    let made = |b: Vec<u8>| tokenizers::Tokenizer::from_bytes(b).map_err(|e| anyhow!("{}: its tokenizer: {e}", model.display()));
    if speech_gguf::is_package(model) {
        if let Some(b) = models::gguf_inside(model, "grapheme_mtl_merged_expanded_v1.json") {
            return made(b);
        }
        // (Turbo's: GPT-2's two files and the marks behind them)
        let read = |n: &str| speech_gguf::text_in(model, &format!("chatterbox_turbo_{n}"));
        let mut vocab: Value = serde_json::from_str(&read("vocab.json")?)?;
        let marks: Vec<Value> = serde_json::from_str(&read("special_tokens.json")?)?;
        // (in the vocabulary too: a mark that is not there gets the next free number, not its own)
        if let Some(v) = vocab.as_object_mut() {
            v.extend(marks.iter().filter_map(|m| Some((m["token"].as_str()?.to_owned(), m["id"].clone()))));
        }
        let merges: Vec<String> = read("merges.txt")?.lines().filter(|l| !l.starts_with("#version") && !l.trim().is_empty()).map(str::to_owned).collect();
        let mark = |t: &Value, id: &Value| json!({"id": id, "content": t, "special": true, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false});
        let mut added: Vec<Value> = vocab.get("<|endoftext|>").map(|id| mark(&json!("<|endoftext|>"), id)).into_iter().collect();
        added.extend(marks.iter().map(|m| mark(&m["token"], &m["id"])));
        return made(serde_json::to_vec(&json!({"version": "1.0", "added_tokens": added, "normalizer": null, "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true}, "post_processor": null, "decoder": null,
            "model": {"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null, "end_of_word_suffix": null, "fuse_unk": false, "vocab": vocab, "merges": merges}}))?);
    }
    const WANT: &[&str] = &["tokenizer.ggml.tokens", "tokenizer.ggml.merges", "tokenizer.ggml.token_type"];
    let g = models::read_gguf(model, WANT).ok_or_else(|| anyhow!("{}: not a readable GGUF file", model.display()))?;
    let list = |k: &str| g.kv.get(k).and_then(Value::as_array).map(Vec::as_slice).unwrap_or_default();
    let n = words(&g).unwrap_or(0) as usize;
    let tokens: Vec<&str> = list("tokenizer.ggml.tokens").iter().take(n).filter_map(Value::as_str).collect();
    let merges: Vec<(&str, &str)> = list("tokenizer.ggml.merges").iter().filter_map(|m| m.as_str()?.split_once(' ')).collect();
    if tokens.len() != n || n == 0 || merges.is_empty() {
        bail!("{} carries no tokenizer: the makers' tokenizer file belongs beside it", model.display());
    }
    let mark = |t: &str| t.len() > 2 && (t.starts_with('[') && t.ends_with(']') || t == "<|endoftext|>");
    // (GPT-2's own words end where its first mark stands)
    let added = |v: &[(usize, String)]| -> Value { v.iter().filter(|(i, t)| mark(t) && (n < 10_000 || *i >= 50_256)).map(|(i, t)| json!({"id": i, "content": t, "special": true, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false})).collect() };
    let whole = |all: Vec<(usize, String)>, merges: Vec<String>, words: Value, unk: Value| {
        let vocab: serde_json::Map<String, Value> = all.iter().map(|(i, t)| (t.clone(), json!(i))).collect();
        json!({"version": "1.0", "added_tokens": added(&all), "normalizer": null, "pre_tokenizer": words, "post_processor": null, "decoder": null,
            "model": {"type": "BPE", "dropout": null, "unk_token": unk, "continuing_subword_prefix": null, "end_of_word_suffix": null, "fuse_unk": false, "vocab": vocab, "merges": merges}})
    };
    let j = if n > 10_000 {
        // GPT-2's
        whole(tokens.iter().enumerate().map(|(i, t)| (i, (*t).to_owned())).collect(), merges.iter().map(|(a, b)| format!("{a} {b}")).collect(), json!({"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true}), Value::Null)
    } else {
        let coded = g.str("general.architecture") == "llama";
        let letters = crate::bpe::byte_letters();
        // (None: some bytes of a letter)
        let plain = |t: &str| if coded { String::from_utf8(t.chars().map(|c| letters.get(&c).copied()).collect::<Option<Vec<u8>>>()?).ok() } else { Some(t.to_owned()) };
        let word = |(i, t): (usize, &&str)| {
            let t = if mark(t) { (*t).to_owned() } else { plain(t)? };
            (!t.starts_with("[unused_")).then(|| (i, if t == " " && coded { "[SPACE]".to_owned() } else { t }))
        };
        let pairs = merges.iter().filter_map(|(a, b)| { let (a, b) = (plain(a)?, plain(b)?); Some(format!("{a} {b}")) }).collect();
        whole(tokens.iter().enumerate().filter_map(word).collect(), pairs, json!({"type": "Whitespace"}), json!("[UNK]"))
    };
    tokenizers::Tokenizer::from_bytes(serde_json::to_vec(&j)?).map_err(|e| anyhow!("{}: its tokenizer: {e}", model.display()))
}

// ------------------------------------------------------------------ texts

/// Its package's `punc_norm`.
fn tidy(text: &str, kind: Kind) -> String {
    let mut c = text.chars();
    // (Python's str.split: every run of white space one space)
    let text = match c.next() {
        Some(f) if f.is_lowercase() => f.to_uppercase().collect::<String>() + c.as_str(),
        _ => text.to_owned(),
    };
    let mut t = text.split(|c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)).filter(|w| !w.is_empty()).collect::<Vec<_>>().join(" ");
    for (from, to) in [("...", ", "), ("…", ", "), (":", ","), (" - ", ", "), (";", ", "), ("—", "-"), ("–", "-"), (" ,", ","), ("“", "\""), ("”", "\""), ("‘", "'"), ("’", "'")] {
        t = t.replace(from, to);
    }
    let mut t = t.trim_end_matches(' ').to_owned();
    let ends: &str = if kind == Kind::Multilingual { ".!?-,、，。？！" } else { ".!?-," };
    if !t.ends_with(|c| ends.contains(c)) {
        t.push('.');
    }
    t
}

fn han(c: char) -> bool {
    ('\u{4e00}'..='\u{9fff}').contains(&c)
}

/// Chinese characters as the keys of the Cangjie input method: character -> its code, and its place among those with the same one.
struct Cangjie(HashMap<char, String>);
/// (2 MB of a text file: read once)
static CANGJIE: OnceLock<Cangjie> = OnceLock::new();
impl Cangjie {
    fn of(dir: &Home) -> Result<&'static Self> {
        if CANGJIE.get().is_none() {
            let _ = CANGJIE.set(Self::load(dir)?);
        }
        Ok(CANGJIE.get().unwrap())
    }

    fn load(dir: &Home) -> Result<Self> {
        const FILE: &str = "Cangjie5_TC.json";
        let (p, raw) = match dir {
            Home::Folder(d) => (d.join(FILE), std::fs::read(d.join(FILE)).ok()),
            Home::Package(p) => (p.clone(), models::gguf_inside(p, FILE)),
        };
        let raw = raw.ok_or_else(|| anyhow!("{} is not there: Chatterbox reads Chinese through {FILE} (a file of ResembleAI/chatterbox)", p.display()))?;
        let list: Vec<String> = serde_json::from_slice(&raw).with_context(|| p.display().to_string())?;
        let (mut code_of, mut words) = (HashMap::new(), HashMap::<String, Vec<char>>::new());
        for e in &list {
            let mut f = e.split('\t');
            let (Some(w), Some(code)) = (f.next().and_then(|w| w.chars().next()), f.next()) else { continue };
            // (of a character that is there twice the last code counts, at its first place among that code's)
            code_of.insert(w, code.to_owned());
            words.entry(code.to_owned()).or_default().push(w);
        }
        Ok(Self(code_of.into_iter().map(|(w, code)| {
            let k = words[&code].iter().position(|x| *x == w).unwrap_or(0);
            (w, if k > 0 { format!("{code}{k}") } else { code })
        }).collect()))
    }

    fn write(&self, text: &str) -> String {
        let mut out = String::new();
        for c in text.chars() {
            match self.0.get(&c).filter(|_| c.is_alphabetic() && !c.is_lowercase() && !c.is_uppercase()) {
                Some(code) => { code.chars().for_each(|k| out += &format!("[cj_{k}]")); out += "[cj_.]"; }
                None => out.push(c),
            }
        }
        out
    }
}

/// A text for the multilingual tokenizer: `MTLTokenizer.encode` up to the tokenizer itself. (Words of Chinese apart: its package cuts them with pkuseg, a network; here jieba's.)
fn spelled(text: &str, language: &str, dir: &Home) -> Result<String> {
    let mut t: String = text.to_lowercase().nfkd().map(|c| c.0).collect();
    match language {
        "zh" => t = Cangjie::of(dir)?.write(&crate::phones::chinese_words(&t).join(" ")),
        "ja" if t.chars().any(han) => bail!("Chatterbox reads Japanese in kana: write the kanji of this text as hiragana"),
        "ko" => t = t.trim().to_owned(),
        _ => {}
    }
    Ok(format!("[{language}]{t}"))
}

/// The tokens of a piece.
fn tokens(p: &Prompter, kind: Kind, piece: &str, language: &str, dir: &Home) -> Result<Vec<u32>> {
    let t = tidy(piece, kind);
    match kind {
        Kind::Turbo => p.encode(&t),
        Kind::English => p.encode(&t.replace(' ', "[SPACE]")),
        Kind::Multilingual => p.encode(&spelled(&t, language, dir)?.replace(' ', "[SPACE]")),
    }
}

/// A language as Multilingual has it: its code or its English name; left out: by the letters, else English.
fn language(s: &str, text: &str) -> Result<&'static str> {
    let low = s.trim().to_lowercase();
    if low.is_empty() || low == "auto" {
        let any = |f: &dyn Fn(char) -> bool| text.chars().any(f);
        let of = |code: &str| LANGUAGES.iter().find(|l| l.0 == code).unwrap().0;
        return Ok(if any(&|c| ('\u{3041}'..='\u{30ff}').contains(&c)) { of("ja") } else if any(&|c| ('\u{ac00}'..='\u{d7af}').contains(&c)) { of("ko") } else if any(&han) { of("zh") }
            else if any(&|c| ('\u{0590}'..='\u{05ff}').contains(&c)) { of("he") } else if any(&|c| ('\u{0600}'..='\u{06ff}').contains(&c)) { of("ar") } else if any(&|c| ('\u{0900}'..='\u{097f}').contains(&c)) { of("hi") }
            else if any(&|c| ('\u{0370}'..='\u{03ff}').contains(&c)) { of("el") } else if any(&|c| ('\u{0400}'..='\u{04ff}').contains(&c)) { of("ru") } else { of("en") });
    }
    LANGUAGES.iter().find(|l| l.0 == low || l.1.to_lowercase() == low).map(|l| l.0)
        .ok_or_else(|| anyhow!("Chatterbox does not know the language {s:?}; it knows: {}", LANGUAGES.iter().map(|l| l.1).collect::<Vec<_>>().join(", ")))
}

// ------------------------------------------------------------------ the voice

/// A voice's recordings for the engine: at 24 kHz, and that at 16 kHz. (Its package resamples with soxr; here torchaudio's filter.) Turbo's at -27 LUFS, and longer than 5 seconds.
async fn voice(ctx: &Ctx<'_>, v: &voices::Voice, turbo: bool, clean: bool) -> Result<Value> {
    let (x, rate, _) = voices::one(ctx, &v.takes, RATE, clean).await?;
    let (a, b) = (ctx.file("voice.f32"), ctx.file("voice-16.f32"));
    let (to24, to16) = (a.clone(), b.clone());
    tokio::task::spawn_blocking(move || -> Result<()> {
        let mut x = pcm::resample(&x, rate, RATE);
        if x.iter().all(|v| v.abs() < 1e-4) {
            bail!("nothing is to be heard in the reference sound");
        }
        if turbo {
            if x.len() <= 5 * RATE as usize {
                bail!("Chatterbox Turbo wants more than 5 seconds of a voice: this one has {:.1}", x.len() as f64 / f64::from(RATE));
            }
            // (its package measures with pyloudnorm: the same to 1e-5 dB over sounds of these lengths)
            if let Some(l) = pcm::loudness(&x, RATE) {
                let gain = 10f64.powf((-27.0 - l) / 20.0);
                x.iter_mut().for_each(|v| *v = (f64::from(*v) * gain) as f32);
            }
        }
        write(&to16, &pcm::resample(&x, RATE, HEARS))?;
        write(&to24, &x)
    })
    .await??;
    Ok(json!({"path": a, "path16": b}))
}

fn write(p: &Path, x: &[f32]) -> Result<()> {
    Ok(std::fs::write(p, x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?)
}

/// The recordings of the cast, and which of them each of it speaks with (-1: the voice it comes with).
async fn cast(ctx: &Ctx<'_>, all: &[voices::Voice], turbo: bool, clean: bool, builtin: Option<&PathBuf>) -> Result<(Vec<Value>, Vec<i64>)> {
    let (mut heard, mut who) = (Vec::new(), Vec::new());
    for v in all {
        if !v.mix.is_empty() || v.ahead.is_some() {
            bail!("Chatterbox mixes no voices and goes on from no recording: one voice a speaker");
        }
        if !v.takes.is_empty() {
            heard.push(voice(ctx, v, turbo, clean).await?);
            who.push(heard.len() as i64 - 1);
            continue;
        }
        // (clients of OpenAI's always name a voice: those names stand for the one it comes with)
        let name = v.voice.trim();
        if !matches!(name.to_lowercase().as_str(), "" | "auto" | "default") && !speech_kokoro::openai(name) {
            bail!("Chatterbox has no voice called {name:?} and makes none from a description: give a recording of one, or leave it out for the voice it comes with");
        }
        if builtin.is_none() {
            bail!("no voice: connect a recording of one, or put the conds.pt of Chatterbox's repository beside the model");
        }
        who.push(-1);
    }
    Ok((heard, who))
}

/// Says every line, up to eight side by side.
pub async fn say(ctx: &Ctx<'_>, ins: &Inputs<'_>, f: &Files, t: &Task, hear: Option<Hear<'_>>) -> Result<(Vec<Made>, Value)> {
    let turbo = f.kind == Kind::Turbo;
    if turbo && ["exaggeration", "guidance", "min_p"].iter().any(|k| ins.f(k).is_some()) {
        bail!("Chatterbox Turbo has no exaggeration, no guidance and no min_p");
    }
    let mut how = serde_json::Map::new();
    for (key, name, lo, hi) in [("exaggeration", "exaggeration", 0.0, 2.0), ("guidance", "guidance", 0.0, 5.0), ("temperature", "temperature", 0.05, 5.0), ("top_p", "top_p", 0.0, 1.0), ("min_p", "min_p", 0.0, 1.0), ("top_k", "top_k", 0.0, 8194.0),
        ("repetition_penalty", "repetition", 0.5, 5.0), ("steps", "steps", 1.0, 200.0)] {
        if ins.f(key).is_some() {
            let v = number(ins, key, 0.0, lo, hi)?;
            how.insert(name.into(), if matches!(key, "top_k" | "steps") { json!(v as u32) } else { json!(v) });
        }
    }
    for v in &t.cast {
        if !v.how.trim().is_empty() && !v.kept || t.lines.iter().any(|l| !l.how.trim().is_empty()) {
            bail!("Chatterbox is not told in words how to speak{}", if turbo { ": it reads marks in the text, as [laugh], [sigh], [whispering]" } else { ": how strongly it feels is its exaggeration" });
        }
        if f.kind != Kind::Multilingual && !matches!(v.language.trim().to_lowercase().as_str(), "" | "auto" | "en" | "english") {
            bail!("this Chatterbox speaks English: Chatterbox Multilingual (t3_mtl23ls_v3.safetensors) knows other languages");
        }
    }
    let (heard, who) = cast(ctx, &t.cast, turbo, ins.b("denoise", false), f.builtin.as_ref()).await?;
    if !heard.is_empty() && f.encoder.is_none() {
        if matches!(f.home, Home::Package(_)) {
            bail!("this package of Chatterbox Turbo has nothing in it that hears a recording: it speaks in the voice it comes with alone (the makers' files hear)");
        }
        bail!("Chatterbox's voice encoder is not there: ve.safetensors beside {}", f.model.display());
    }
    let mut pieces = Vec::new();
    for l in &t.lines {
        let lang = if f.kind == Kind::Multilingual { language(&t.cast[l.who].language, &l.text)? } else { "en" };
        pieces.push(json!({"tokens": tokens(&f.prompter, f.kind, &l.text, lang, &f.home)?, "voice": who[l.who], "seed": l.seed}));
    }
    let file = ctx.file("speech.f32");
    let mut cmd = json!({"cmd": "speech", "model": f.model, "codec": f.codec, "encoder": f.encoder.as_deref().unwrap_or(Path::new("")), "builtin": f.builtin.as_deref().unwrap_or(Path::new("")), "pieces": pieces, "voices": heard, "most": MOST, "output": file});
    t.head(&mut cmd);
    cmd.as_object_mut().unwrap().extend(how);
    let mut done = if let Some(hear) = hear {
        cmd["stream"] = json!(true);
        ctx.engine_heard(cmd, Some(hear)).await?
    } else {
        ctx.engine(cmd).await?
    };
    let lens = lengths(&done, t.lines.len())?;
    let sounds = if hear.is_some() { vec![Vec::new(); lens.len()] } else { tokio::task::spawn_blocking(move || samples_in(&file, &lens)).await?? };
    Ok((sounds.into_iter().zip(&t.lines).map(|(samples, l)| Made { samples, seed: l.seed, ..Made::default() }).collect(), done["timings"].take()))
}

// ------------------------------------------------------------------ a recording said anew in another voice

pub fn title(ty: &str) -> Option<&'static str> {
    (ty == "change-voice").then_some("Change Voice")
}

pub fn required(ty: &str) -> Option<&'static [(&'static str, &'static str)]> {
    (ty == "change-voice").then_some(&[("model", "a speech model"), ("source", "a sound")])
}

/// `change-voice` {model, source, voice_1 | audio | voice, steps, seed, denoise} -> what is said in each source, in the voice (its package's ChatterboxVC: S3Gen alone).
pub async fn run_node(ctx: &Ctx<'_>, ty: &str, ins: &Inputs<'_>) -> Result<Option<Vec<Vec<Item>>>> {
    if ty != "change-voice" {
        return Ok(None);
    }
    let m = ins.one("model", "a speech model", |i| if let Item::Speech(m) = i { Some(m.clone()) } else { None })?;
    let dirs = ctx.app.inst().dirs();
    let all: Vec<voices::Voice> = crate::speech::cast(ins, 1)?.0;
    let (dirs2, all) = (dirs.clone(), all);
    let (codec, builtin, all) = tokio::task::spawn_blocking(move || -> Result<(PathBuf, Option<PathBuf>, Vec<voices::Voice>)> {
        let (codec, builtin) = converter(&dirs2, m.path.as_deref())?;
        let all = all.into_iter().map(|v| if v.takes.is_empty() && !v.voice.trim().is_empty() { Ok(voices::called(&dirs2, &v.voice)?.unwrap_or(v)) } else { Ok(v) }).collect::<Result<_>>()?;
        Ok((codec, builtin, all))
    })
    .await??;
    let (heard, who) = cast(ctx, &all, false, ins.b("denoise", false), builtin.as_ref()).await?;
    let seed = ins.f("seed").unwrap_or(0.0).max(0.0) as u64;
    let (mut pieces, mut texts) = (Vec::new(), Vec::new());
    let sources = ins.list("source");
    for (k, it) in sources.iter().enumerate() {
        let (x, _) = crate::media::mono(&crate::speech::given(ctx, it, "the recording").await?.0, "the recording", REPEATS, Some(HEARS)).await?;
        if x.len() < HEARS as usize / 5 || x.iter().all(|v| v.abs() < 1e-4) {
            bail!("nothing is to be heard in the recording");
        }
        let p = ctx.file("source.f32");
        write(&p, &x)?;
        pieces.push(json!({"sound": p, "voice": who[k % who.len()], "seed": seed.wrapping_add(k as u64)}));
        texts.push(if let Item::File(o) = it { o.params["text"].clone() } else { Value::Null });
    }
    let file = ctx.file("speech.f32");
    let n = pieces.len();
    let done = ctx.engine(json!({"cmd": "speech", "codec": codec, "builtin": builtin.unwrap_or_default(), "pieces": pieces, "voices": heard, "steps": number(ins, "steps", 0.0, 0.0, 200.0)? as u32, "output": file})).await?;
    let lens = lengths(&done, n)?;
    let sounds = tokio::task::spawn_blocking(move || samples_in(&file, &lens)).await??;
    let out = sounds.into_iter().enumerate().map(|(k, x)| {
        let params = json!({"audio": true, "seconds": x.len() as f64 / f64::from(RATE), "sample_rate": RATE, "text": texts[k], "seed": seed.wrapping_add(k as u64), "timings": done["timings"]});
        Item::File(Arc::new(Output { bytes: pcm::wav(&x, RATE), mime: "audio/wav", width: 0, height: 0, seed: 0, params, timings: json!({}) }))
    });
    Ok(Some(vec![out.collect()]))
}

/// The S3Gen that says a recording anew: the one with ten steps, as its package takes it; Turbo's where there is no other. And the voice beside it.
fn converter(dirs: &ModelDirs, model: Option<&Path>) -> Result<(PathBuf, Option<PathBuf>)> {
    let model = match model {
        Some(p) => p.to_owned(),
        None => dirs.first(crate::speech::KIND, |p| matches!(models::classify(p).family, FAMILY | CODEC | REST)).map(|f| f.1).ok_or_else(|| anyhow!("no Chatterbox in the {} folder: its s3gen.safetensors says a recording in another voice", crate::speech::KIND))?,
    };
    let dir = model.parent().unwrap_or(Path::new(""));
    let i = models::classify(&model);
    let codec = match i.family {
        CODEC => model.clone(),
        REST => model.clone(),
        FAMILY if speech_gguf::is_package(&model) => speech_gguf::part(&model, "s3gen/"),
        FAMILY => decoder(dir, false).or_else(|| decoder(dir, true)).ok_or_else(|| anyhow!("Chatterbox's sound decoder is not there: s3gen.safetensors beside {}", model.display()))?,
        _ => bail!("{} says no recording in another voice: Chatterbox does", model.display()),
    };
    let voice = builtin(&model).or_else(|| builtin(&codec));
    Ok((codec, voice))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_text_as_the_package_tidies_it() {
        for (text, kind, want) in [
            ("hello   there", Kind::English, "Hello there."),
            ("Wait... what — no: \"yes\"; “ok”", Kind::English, "Wait,  what - no, \"yes\",  \"ok\"."),
            ("one - two ,three!", Kind::Turbo, "One, two,three!"),
            ("你好。", Kind::Multilingual, "你好。"),
            ("你好。", Kind::English, "你好。."),
            ("élan", Kind::Multilingual, "Élan."),
            ("it’s", Kind::English, "It's."),
        ] {
            assert_eq!(tidy(text, kind), want);
        }
    }

    #[test]
    fn a_language_by_name_code_or_letters() {
        for (s, t, want) in [("French", "x", "fr"), ("ZH", "x", "zh"), ("", "你好", "zh"), ("", "こんにちは漢字", "ja"), ("auto", "안녕", "ko"), ("", "Привет", "ru"), ("", "Hallo", "en")] {
            assert_eq!(language(s, t).unwrap(), want);
        }
        assert!(language("Klingon", "x").unwrap_err().to_string().contains("Swahili"));
    }

    /// Optional reference data in KORAT_CHATTER_GGUF.
    #[test]
    fn a_gguf_file_has_the_same_tokens() {
        let (Some(h), Some(d)) = (std::env::var_os("KORAT_CHATTER_GGUF").map(PathBuf::from), std::env::var_os("KORAT_CHATTER_REF").map(PathBuf::from)) else { return };
        let v: Vec<(String, String, String, Vec<u32>)> = serde_json::from_slice(&std::fs::read(d.join("ref.json")).unwrap()).unwrap();
        for (f, k, role, turbo) in [("ggml-org/chatterbox-GGUF/chatterbox-Q8_0.gguf", Kind::Multilingual, "speech", false), ("cstr/chatterbox-GGUF/chatterbox-v3-t3-q8_0.gguf", Kind::Multilingual, "speech", false),
            ("ggml-org/chatterbox-turbo-GGUF/chatterbox-turbo-Q8_0.gguf", Kind::Turbo, "speech", true), ("cstr/chatterbox-turbo-GGUF/chatterbox-turbo-t3-q8_0.gguf", Kind::Turbo, "speech", true),
            ("audio-cpp/audio.cpp-gguf/Chatterbox-GGUF/chatterbox-q8_0.gguf", Kind::Multilingual, "speech", false), ("audio-cpp/audio.cpp-gguf/Chatterbox-Turbo-GGUF/chatterbox-turbo-q8_0.gguf", Kind::Turbo, "speech", true)] {
            let p = h.join(f);
            let i = models::classify(&p);
            assert_eq!((i.role, i.family, i.kind == "turbo", kind(&p)), (role, FAMILY, turbo, k), "{f}");
            assert!(builtin(&p).is_some() && (speech_gguf::is_package(&p) || decoder(p.parent().unwrap(), turbo).is_some()), "{f}");
            let t = Prompter::from_tokenizer(tokenizer_in(&p).unwrap());
            let mut n = 0;
            for (kind, lang, text, want) in v.iter().filter(|x| (x.0 == "mtl") == (k == Kind::Multilingual) && x.0 != "en") {
                assert_eq!(&tokens(&t, k, text, lang, &Home::Folder(d.join("chatterbox"))).unwrap(), want, "{f} {kind} {lang} {text:?}");
                n += 1;
            }
            assert!(n > 20, "{f}: {n}");
        }
    }

    /// Optional reference data in KORAT_CHATTER_REF.
    #[test]
    fn tokens_as_the_package_makes_them() {
        let Some(d) = std::env::var_os("KORAT_CHATTER_REF").map(PathBuf::from) else { return };
        let v: Vec<(String, String, String, Vec<u32>)> = serde_json::from_slice(&std::fs::read(d.join("ref.json")).unwrap()).unwrap();
        for (kind, lang, text, want) in &v {
            let (k, sub, file) = match kind.as_str() { "en" => (Kind::English, "chatterbox", "tokenizer.json"), "mtl" => (Kind::Multilingual, "chatterbox", "grapheme_mtl_merged_expanded_v1.json"), _ => (Kind::Turbo, "turbo", "vocab.json") };
            let dir = d.join(sub);
            let p = Prompter::load_plain(&dir.join(file)).unwrap();
            assert_eq!(&tokens(&p, k, text, lang, &Home::Folder(dir.clone())).unwrap(), want, "{kind} {lang} {text:?}");
        }
        assert!(v.len() > 100);
    }
}
