//! Fish Audio Drama 3 (44.1 kHz, 80 and more languages, many voices in one text) among the speech models (speech.rs): what its folder has, and its prompts as the makers' code and report have
//! them: `reference-bracket-v1` (github fishaudio/fish-speech, fish_omni/{generate,chunking}.py; sgl-project/sglang-omni, fishaudio_drama3/prompt.py, Apache-2.0) and the forms of the
//! report's appendices (arXiv 2610.18010): lines apart, a scene told in words, takes directed one after the other, a gap filled, text with one piece of look-ahead.
//!
//! A text: words with tags in them ("[sighs]", "<whisper>..</whisper>"), who speaks by a script (script.rs) or by `<|speaker:N|>`. The voices are those of every speech model
//! (voices.rs): recordings with their words, or, where none of them has one, a scene in which they are told in words (`voice`: what each is like). All lines of a text are said
//! in one go; they come apart where silence is asked for between two, or with `lines`, a sound of each.

#[path = "dialogue.rs"]
mod dialogue;
use dialogue::planned;
#[cfg(test)]
use dialogue::bound;
use crate::graph::{at, Ctx, Inputs, Item};
use crate::models;
use crate::prompt::Prompter;
use crate::script::{self, Part};
use crate::speech::{lengths, number, put, samples_in, Hear, Line, Made, Task, MAX_REFERENCE};
use crate::state::App;
use crate::voices::Voice;
use anyhow::{anyhow, bail, Context, Result};
use base64::Engine as _;
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub const FAMILY: &str = "drama3";
pub const CODEC: &str = "fish_s2_codec";
/// What it takes beside what is the same for every model.
pub const TAKES: &[&str] = &["scene", "lines", "look_ahead", "sampling", "temperature", "top_p", "top_k", "epsilon_cutoff", "max_seconds", "before", "before_text", "previous", "mend", "from", "to"];
/// What a request writes otherwise than a node: `asked`.
pub const ASKED: &[&str] = &["previous_takes", "mend", "spoken", "next"];
pub const RATE: u32 = 44_100;
/// Samples of a frame.
const HOP: usize = 2048;
const BOOKS: usize = 10;
const LONGEST: usize = 380;
const BYTES_A_SECOND: f64 = 15.0;
pub(crate) use drama3::{whole, lines_of};
use drama3::{Asked, Before, Clip, Request, Split, check, tag, tagged, told, transcript, CHUNK, MARK, MOST_FRAMES, SPEAKERS};
#[cfg(test)]
use drama3::{chunks, TTS, REFERENCES, LINES, SCENE, FILL, AHEAD};

/// The model by its tensors' names (its index has them all) and its config.json, and its codec.
pub fn recognise(keys: &[&str]) -> Option<(&'static str, &'static str, &'static str)> {
    let has = |l: &[&str]| l.iter().all(|k| keys.contains(k));
    if has(&["audio_decoder.codebook_embeddings.weight", "audio_decoder_mtp_shared.layers.0.eh_proj.weight", "model.language_model.embed_tokens.weight"]) {
        return Some(("speech", FAMILY, ""));
    }
    // (T8's single file for ComfyUI)
    if has(&["tower.codebook_embeddings.weight", "tower.shared_layers.0.eh_proj.weight", "audio_head.weight"]) {
        return Some(("speech", FAMILY, ""));
    }
    if has(&["quantizer.semantic_quantizer.quantizers.0.codebook.weight", "quantizer.post_module.norm.weight"]) {
        return Some(("speech_codec", CODEC, ""));
    }
    None
}

/// ... by a GGUF file's metadata: audio.cpp's, speech.cpp's, 0xE2E's, llama.cpp's pair (the language model; its other half, the mmproj, is no model by itself: "") and the codec alone.
pub fn recognise_gguf(path: &Path, g: &models::Gguf) -> Option<(&'static str, &'static str, &'static str)> {
    match g.str("general.architecture") {
        "drama3" | "fish_drama3" => Some(("speech", FAMILY, "")),
        "audiocpp" if g.str("audiocpp.model_spec.family") == "fish_drama3" => Some(("speech", FAMILY, "")),
        // (it says nothing of what it is but by its vocabulary, or by what lies beside it)
        "qwen35moe" if g.tensors.iter().any(|t| t.name == "token_embd.weight" && t.dims.last() == Some(&252_288)) || other_half(path).is_some() => Some(("speech", FAMILY, "")),
        "clip" if g.str("clip.gen.audio.projector_type") == PAIR => Some(("", "", "the audio decoder and the codec of Drama 3 as GGUF: loaded with the language model beside it, not a model by itself")),
        "fish-speech-codec" => Some(("speech_codec", CODEC, "")),
        _ => None,
    }
}
const PAIR: &str = "drama3_gen";
/// The mmproj of llama.cpp's pair beside its language model; of several the one that also reads recordings.
fn other_half(model: &Path) -> Option<PathBuf> {
    let mut all: Vec<(bool, PathBuf)> = crate::packed::list(model.parent()?)
        .into_iter()
        .filter(|p| p != model && models::is_gguf(p) && p.file_name().is_some_and(|n| n.to_string_lossy().to_lowercase().contains("mmproj")))
        .filter_map(|p| models::gguf(&p).filter(|g| g.str("clip.gen.audio.projector_type") == PAIR).map(|g| (!hears(&g), p)))
        .collect();
    all.sort();
    all.into_iter().next().map(|x| x.1)
}
fn hears(g: &models::Gguf) -> bool {
    g.tensors.iter().any(|t| t.name.starts_with("a.codec.enc."))
}

/// A LoRA by its modules' names: those of fish-speech's own model (Scicom's trainer), or of the published weights.
pub fn is_lora(keys: &[&str]) -> bool {
    keys.iter().any(|k| ["audio_decoder.shared_layers.", "audio_decoder.residual_layers.", "audio_decoder_mtp"].iter().any(|m| k.contains(m)) && k.contains("lora_"))
}

/// What a listing says it can do (speech.rs `can`). `scene`: voices told in words are of a play; `codes`: a voice may come as the codes of its recording; `arriving`: a piece of a text
/// that is still being written hears those before it (speech_session.rs).
pub fn can() -> Value {
    json!({"reference": true, "describe": true, "told": true, "scene": true, "codes": true, "arriving": true})
}

/// Where a model's words come from.
#[derive(Clone, Debug, PartialEq)]
enum Words {
    /// a tokenizer.json
    Json(PathBuf),
    /// the same as one of the files in audio.cpp's
    Inside(PathBuf),
    /// ... in pieces among 0xE2E's metadata
    Pieces(PathBuf),
    /// a vocabulary and its merges, as llama.cpp's and speech.cpp's files have them
    Vocabulary(PathBuf),
}
/// A model's files: itself, the other half of llama.cpp's pair, the codec, the words.
#[derive(Debug)]
struct Places {
    model: PathBuf,
    /// the other half of llama.cpp's pair
    with: Option<PathBuf>,
    codec: PathBuf,
    words: Words,
}

pub struct Files {
    model: PathBuf,
    with: Option<PathBuf>,
    codec: PathBuf,
    prompter: Arc<Prompter>,
}

fn places(model: &Path) -> Result<Places> {
    let dir = model.parent().unwrap_or(Path::new(""));
    let there = |names: &[&str]| names.iter().map(|n| dir.join(n)).find(|p| crate::packed::is_file(p));
    const CODECS: &[&str] = &["codec.pth", "codec.safetensors", "drama3-codec.safetensors", "drama3_codec.safetensors", "codec.gguf", "codec/codec.gguf", "../codec/codec.gguf"];
    if let Some(g) = models::is_gguf(model).then(|| models::gguf(model)).flatten() {
        let own = |p: &str| g.tensors.iter().any(|t| t.name.starts_with(p));
        let of = |with: Option<PathBuf>, inside: bool, words: Words| -> Result<Places> {
            let codec = if inside { model.to_owned() } else { there(CODECS).or_else(|| with.clone()).ok_or_else(|| anyhow!("{} needs codec.pth of fishaudio/drama-3 beside it", model.display()))? };
            // (a tokenizer.json beside a file goes before what the file has: nothing to be made anew)
            Ok(Places { model: model.to_owned(), with, codec, words: there(&["tokenizer.json"]).map_or(words, Words::Json) })
        };
        return match g.str("general.architecture") {
            "audiocpp" => {
                let mut f = of(None, own("codec_weights/"), Words::Inside(model.to_owned()))?;
                f.words = if models::gguf_inside(model, "tokenizer.json").is_some() { Words::Inside(model.to_owned()) } else { f.words };
                Ok(f)
            }
            "fish_drama3" => of(None, false, Words::Pieces(model.to_owned())),
            "drama3" => of(None, own("codec."), Words::Vocabulary(model.to_owned())),
            _ => {
                let half = other_half(model).ok_or_else(|| anyhow!("{} is the language model of Drama 3 alone: the mmproj file of the same place belongs beside it", model.display()))?;
                of(Some(half), false, Words::Vocabulary(model.to_owned()))
            }
        };
    }
    let missing = |n: &str| anyhow!("{} is not there: Drama 3 needs its folder whole", dir.join(n).display());
    // (ComfyUI's single file has its configuration in it)
    let whole = crate::packed::is_file(model) && models::header(model).is_some_and(|h| h.get("__metadata__").and_then(|m| m.get("drama3_config")).is_some());
    Ok(Places {
        model: model.to_owned(),
        with: None,
        codec: there(CODECS).ok_or_else(|| missing("codec.pth"))?,
        words: Words::Json(there(&["config.json"]).or(whole.then(PathBuf::new)).and(there(&["tokenizer.json"])).ok_or_else(|| missing(if !whole && there(&["config.json"]).is_none() { "config.json" } else { "tokenizer.json" }))?),
    })
}

/// A tokenizer out of any of these.
fn tokenizer(w: &Words) -> Result<tokenizers::Tokenizer> {
    let bytes = |b: Vec<u8>| tokenizers::Tokenizer::from_bytes(b).map_err(|e| anyhow!("{e}"));
    match w {
        Words::Json(p) => bytes(std::fs::read(p)?),
        Words::Inside(p) => bytes(models::gguf_inside(p, "tokenizer.json").ok_or_else(|| anyhow!("{} has no tokenizer.json in it", p.display()))?),
        Words::Pieces(p) => {
            let g = models::gguf(p).ok_or_else(|| anyhow!("{}: not a readable GGUF file", p.display()))?;
            let at = "fish_drama3.resource.tokenizer.json";
            let n = g.uint(&format!("{at}.chunk_count")).unwrap_or(0);
            bytes((0..n).map(|k| g.str(&format!("{at}.chunk.{k:04}")).to_owned()).collect::<String>().into_bytes())
        }
        Words::Vocabulary(p) => {
            if models::gguf(p).is_some_and(|g| g.str("general.architecture") == "drama3") {
                // speech.cpp's words for the same things: as llama.cpp's
                let own = "drama3.tokenizer.";
                let mut g = models::read_gguf(p, &["drama3.tokenizer.tokens", "drama3.tokenizer.merges", "drama3.tokenizer.added_ids"]).ok_or_else(|| anyhow!("{}: not a readable GGUF file", p.display()))?;
                let tokens = g.kv.remove(&format!("{own}tokens")).ok_or_else(|| anyhow!("{} has no vocabulary", p.display()))?;
                let mut types = vec![1; tokens.as_array().map_or(0, Vec::len)];
                for i in g.kv.remove(&format!("{own}added_ids")).as_ref().and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_u64) {
                    *types.get_mut(i as usize).ok_or_else(|| anyhow!("{}: token {i} is not in its vocabulary", p.display()))? = 3;
                }
                let merges = g.kv.remove(&format!("{own}merges")).unwrap_or_default();
                for (k, v) in [("tokens", tokens), ("merges", merges), ("token_type", json!(types)), ("model", json!("gpt2")), ("pre", json!("qwen35"))] {
                    g.kv.insert(format!("tokenizer.ggml.{k}"), v);
                }
                return Ok(crate::gguf_lm::of(&g).with_context(|| p.display().to_string())?.tok);
            }
            Ok(crate::gguf_lm::read(p)?.tok)
        }
    }
}

pub fn files(app: &App, model: &Path) -> Result<Files> {
    let f = places(model)?;
    let prompter = match &f.words {
        Words::Json(p) => app.graph.prompter_plain(p)?,
        w => app.graph.of_file(&f.model, || tokenizer(w))?,
    };
    if prompter.encode("<|speaker:15|>")?.len() != 1 || prompter.encode(MARK)?.len() != 1 {
        bail!("the tokenizer of {} is not Drama 3's: it does not know <|speaker:15|>", f.model.display());
    }
    Ok(Files { model: f.model, with: f.with, codec: f.codec, prompter })
}

// ------------------------------------------------------------------ the node

/// Codes in a sound's parameters: 16 bits each, ten a frame.
pub fn pack<C: Into<Value> + Clone>(codes: &[C]) -> String {
    let b: Vec<u8> = codes.iter().flat_map(|c| (c.clone().into().as_u64().unwrap_or(0) as u16).to_le_bytes()).collect();
    base64::engine::general_purpose::STANDARD.encode(b)
}
/// ... of a sound made here, of a client: that text, or a table [books][frames] or [frames][books], or one list of ten a frame.
pub fn codes(v: &Value) -> Result<Vec<u64>> {
    let out: Vec<u64> = match v {
        Value::String(s) => base64::engine::general_purpose::STANDARD.decode(s.trim()).context("codes are base64 of 16-bit numbers")?.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]]) as u64).collect(),
        Value::Array(a) if a.iter().all(Value::is_array) => {
            let t: Vec<Vec<u64>> = a.iter().map(|r| r.as_array().into_iter().flatten().filter_map(Value::as_u64).collect()).collect();
            let n = t.first().map_or(0, Vec::len);
            if t.iter().any(|r| r.len() != n) || (t.len() != BOOKS && n != BOOKS) {
                bail!("codes are a table of {BOOKS} books by frames");
            }
            if t.len() == BOOKS { (0..n).flat_map(|f| t.iter().map(move |r| r[f])).collect() } else { t.concat() }
        }
        Value::Array(a) => a.iter().filter_map(Value::as_u64).collect(),
        _ => bail!("codes are a table of numbers, or their base64"),
    };
    if out.is_empty() || out.len() % BOOKS != 0 || out.iter().any(|c| *c >= 4096) {
        bail!("codes are {BOOKS} a frame, each below 4096");
    }
    Ok(out)
}

/// Recordings for the engine: a sound's own codes where it was made here with them, else its samples in a file.
struct Heard {
    list: Vec<Value>,
    frames: Vec<usize>,
}

impl Heard {
    async fn add(&mut self, ctx: &Ctx<'_>, it: &Item, what: &str, most: usize) -> Result<usize> {
        let own = if let Item::File(o) = it { o.params["codes"].as_str().map(|s| codes(&json!(s))) } else { None };
        if let Some(c) = own {
            return Ok(self.codes(c?));
        }
        let (x, rate) = crate::speech::heard(ctx, it, what, most).await?;
        let file = put(ctx.file("heard.f32"), x, rate, RATE).await?;
        let n = tokio::fs::metadata(&file).await?.len() as usize / 4;
        self.list.push(json!({"path": file}));
        self.frames.push(n.div_ceil(HOP));
        Ok(self.list.len() - 1)
    }
    fn codes(&mut self, c: Vec<u64>) -> usize {
        self.frames.push(c.len() / BOOKS);
        self.list.push(json!({"codes": c}));
        self.list.len() - 1
    }
}

/// The numbers of voices by their names: a name that is a number is that one; the same name, the same voice.
fn numbers(names: &[String]) -> Result<Vec<usize>> {
    let mut of: Vec<(String, usize)> = Vec::new();
    let mut out = Vec::new();
    let given: Vec<Option<usize>> = names.iter().map(|n| n.parse::<usize>().ok().filter(|k| *k < SPEAKERS)).collect();
    for (i, n) in names.iter().enumerate() {
        let low = n.to_lowercase();
        let k = match (given[i], of.iter().find(|o| !low.is_empty() && o.0 == low)) {
            (Some(k), _) => k,
            (None, Some(o)) => o.1,
            (None, None) => (0..).find(|k| !given.contains(&Some(*k)) && !of.iter().any(|o| o.1 == *k)).unwrap_or(0),
        };
        if k >= SPEAKERS {
            bail!("Drama 3 tells {SPEAKERS} voices apart in one text");
        }
        of.push((low, k));
        out.push(k);
    }
    Ok(out)
}

/// "[audio tokens: 65] [language: en]".
fn hints(language: &str, seconds: f64) -> String {
    let mut h = Vec::new();
    if seconds > 0.0 {
        h.push(format!("[audio tokens: {}]", ((seconds * RATE as f64 / HOP as f64).round() as usize).max(1)));
    }
    let l = language.trim().to_lowercase();
    if !l.is_empty() && l != "auto" && l != "none" {
        let code = crate::speech_text::languages().iter().find(|(id, name)| *id == l || name.to_lowercase() == l).map_or(l.as_str(), |x| x.0);
        h.push(format!("[language: {code}]"));
    }
    h.join(" ")
}

/// What a voice is like, where words describe it and no recording has it.
fn told_as(v: &Voice) -> &str {
    let s = v.voice.trim();
    if !v.takes.is_empty() || s.eq_ignore_ascii_case("auto") || s.eq_ignore_ascii_case("default") { "" } else { s }
}

/// Whether a text is a scene: told in words, or with voices that are. Its lines then begin with the names as they stand.
pub fn played(cast: &[Voice], scene: &str) -> bool {
    !scene.trim().is_empty() || cast.iter().any(|v| !told_as(v).is_empty())
}

/// The scene with its characters, and their names.
fn scene_of(cast: &[Voice], scene: &str) -> Result<(String, Vec<String>)> {
    let told: Vec<&Voice> = cast.iter().filter(|v| !told_as(v).is_empty()).collect();
    if let Some(v) = cast.iter().find(|v| !v.takes.is_empty()) {
        let who = if v.name.trim().is_empty() { "a voice" } else { v.name.trim() };
        bail!("{who} has a recording, and the scene or another voice is told in words: the model takes either all voices of one text from recordings or none");
    }
    let names: Vec<String> = told.iter().enumerate().map(|(k, v)| if v.name.trim().is_empty() { format!("Speaker {}", k + 1) } else { v.name.trim().to_owned() }).collect();
    let who = told.iter().zip(&names).map(|(v, n)| format!("- {n}: {}", told_as(v))).collect::<Vec<_>>().join("\n");
    let scene = scene.trim();
    Ok((
        match (scene.is_empty(), who.is_empty()) {
            (_, true) => scene.to_owned(),
            (true, _) => format!("Characters:\n{who}"),
            _ => format!("Scene: {}\nCharacters:\n{who}", scene.trim_start_matches("Scene:").trim()),
        },
        names,
    ))
}

/// A text's lines in the model's own notation: how each is said, and by whom where there is more than one voice. (Lines that will be put together again by `chunks`, which writes a blank
/// behind every voice's mark and a new line behind its words: without either)
fn written(l: &[Line], cast: &[Voice], of: &[usize], many: bool, directed: bool, cut: bool) -> String {
    let one = |l: &Line| {
        let how = if l.how.trim().is_empty() { cast[l.who].how.trim() } else { l.how.trim() };
        // (a take directed after those before it has the direction in a line of its own)
        let x = if directed { l.text.clone() } else { told(&l.text, how) };
        match (many, cut) {
            (false, _) => x,
            (true, true) if tag(x.trim_start()).is_none() => format!("<|speaker:{}|>{}", of[l.who], x.trim()),
            _ => tagged(&x, of[l.who]),
        }
    };
    l.iter().map(one).collect::<Vec<_>>().join(if many && cut { "" } else { "\n" })
}

/// A script as it was given, in that notation: for a take before this one, whose text is told as it stood.
fn rewritten(text: &str, names: &[String], of: &[usize]) -> String {
    let parts = script::parts(text, names);
    if !parts.iter().any(|p| matches!(p, Part::Say { who: Some(_), .. })) {
        return text.to_owned();
    }
    let one = |p: Part| match p {
        Part::Say { who, how, text } => Some(tagged(&told(text.trim(), &how), who.map_or(0, |w| of[w]))),
        Part::Rest(_) => None,
    };
    parts.into_iter().filter_map(one).collect::<Vec<_>>().join("\n")
}

/// Says every text, all of them at once, each with all its lines in one go.
pub async fn say(ctx: &Ctx<'_>, ins: &Inputs<'_>, f: &Files, t: &Task, hear: Option<Hear<'_>>, plugin: Option<&'static crate::plugins::Here>) -> Result<(Vec<Made>, Value)> {
    let p = &*f.prompter;
    // ---- who speaks
    let mut heard = Heard { list: vec![], frames: vec![] };
    let mut own: Vec<Vec<(usize, String)>> = Vec::new(); // of every voice: the engine's numbers of its recordings, the words
    for v in &t.cast {
        if !v.mix.is_empty() {
            bail!("Drama 3 mixes no voices: Qwen3-TTS does");
        }
        if v.ahead.is_some() {
            bail!("Drama 3 goes on from no recording: give it as the voice's, or as the take before this one");
        }
        let mut l = Vec::new();
        for take in &v.takes {
            check(&transcript(&take.words, 0), "of a recording")?;
            l.push((heard.add(ctx, &take.sound, "the reference sound", MAX_REFERENCE).await?, take.words.clone()));
        }
        own.push(l);
    }
    let said = ins.str_("scene");
    // ---- takes before this one, a recording to mend
    let notes = ins.texts("before_text");
    let mut before = Vec::new();
    for (k, s) in ins.list("before").iter().enumerate() {
        let own = if let Item::File(o) = s { o.params["text"].as_str().map(str::to_owned) } else { None };
        let text = Some(at(&notes, k).unwrap_or_default()).filter(|t| !t.trim().is_empty()).or(own).ok_or_else(|| anyhow!("what was said in take {} is missing", k + 1))?;
        let n = heard.add(ctx, s, "the take before", LONGEST).await?;
        before.push(Before { text, k: n, frames: heard.frames[n] });
    }
    for r in ins.lit("previous").and_then(Value::as_array).into_iter().flatten() {
        let n = heard.codes(codes(&r["codes"])?);
        before.push(Before { text: r["text"].as_str().unwrap_or("").to_owned(), k: n, frames: heard.frames[n] });
    }
    for b in &before {
        check(&b.text, "of a take before")?;
    }
    // ---- a text that goes on (speech_session.rs): the pieces spoken before this one, the piece behind it
    let mut so_far = Vec::new();
    for r in ins.lit("spoken").and_then(Value::as_array).into_iter().flatten() {
        let n = heard.codes(codes(&r["codes"])?);
        so_far.push(Before { text: r["text"].as_str().unwrap_or("").to_owned(), k: n, frames: heard.frames[n] });
    }
    let next = ins.lit("next").and_then(Value::as_str);
    let goes_on = !so_far.is_empty() || next.is_some();
    let mend = ins.list("mend");
    let split = match t.piece {
        _ if ins.b("look_ahead", false) => Split::Ahead,
        None => Split::Bytes(CHUNK),
        Some(s) if s > 0.0 => Split::Bytes(((s * BYTES_A_SECOND) as usize).clamp(50, 5000)),
        Some(_) => Split::Whole,
    };
    let frames = ins.f("max_seconds").filter(|s| *s > 0.0).map(|s| ((s * f64::from(RATE) / HOP as f64).ceil() as usize).clamp(1, MOST_FRAMES));
    // ---- the texts, each as its lines from one to another; those that come apart
    let mut texts: Vec<(usize, usize)> = Vec::new();
    for (i, l) in t.lines.iter().enumerate() {
        match texts.last_mut() {
            Some(x) if t.lines[x.0].of == l.of => x.1 = i + 1,
            _ => texts.push((i, i + 1)),
        }
    }
    if goes_on && (texts.len() != 1 || !before.is_empty() || !mend.is_empty()) {
        bail!("a text that goes on is one text, without takes before it and nothing to mend");
    }
    let mut speeches = Vec::new();
    let mut apart: Vec<Vec<(usize, usize)>> = Vec::new();
    for (k, (a, b)) in texts.iter().copied().enumerate() {
        let l = &t.lines[a..b];
        let mut parts: Vec<(usize, usize)> = Vec::new();
        for (i, x) in l.iter().enumerate() {
            match parts.last_mut() {
                Some(o) if x.with => o.1 = a + i + 1,
                _ => parts.push((a + i, a + i + 1)),
            }
        }
        // the voices of this text, and their numbers in it
        let here: Vec<usize> = (0..t.cast.len()).filter(|w| !t.each || l.iter().any(|x| x.who == *w)).collect();
        let voices: Vec<Voice> = here.iter().map(|w| t.cast[*w].clone()).collect();
        let mut of = vec![0; t.cast.len()];
        for (w, k) in here.iter().zip(numbers(&voices.iter().map(|v| v.name.trim().to_owned()).collect::<Vec<_>>())?) {
            of[*w] = k;
        }
        let clips: Vec<Clip> = here.iter().flat_map(|w| own[*w].iter().map(|(n, words)| Clip { k: *n, frames: heard.frames[*n], words: transcript(words, of[*w]) })).collect();
        let (names, numbered): (Vec<String>, Vec<usize>) = here.iter().map(|w| (t.cast[*w].name.clone(), of[*w])).unzip();
        let before: Vec<Before> = before.iter().map(|b| Before { text: rewritten(&b.text, &names, &numbered), ..*b }).collect();
        let play = played(&voices, &said);
        if goes_on && (play || parts.len() > 1) {
            bail!("a text that goes on has no scene, no silences and no lines apart");
        }
        let so_far: Vec<Before> = so_far.iter().map(|b| Before { text: rewritten(&b.text, &names, &numbered), ..*b }).collect();
        let next = next.map(|t| rewritten(t, &names, &numbered));
        let (scene, names) = if play { scene_of(&voices, &said)? } else { Default::default() };
        let voice = &t.cast[l[0].who];
        let how = if l[0].how.trim().is_empty() { voice.how.trim() } else { l[0].how.trim() };
        let hint = hints(&voice.language, l[0].seconds.unwrap_or(0.0));
        let ask = if let Some(rec) = mend.get(k % mend.len().max(1)) {
            if !clips.is_empty() || !before.is_empty() || play || parts.len() > 1 {
                bail!("a recording is mended by itself: without other voices, takes, scenes, silences or lines apart");
            }
            let n = heard.add(ctx, rec, "the recording to mend", LONGEST).await?;
            let (all, frame) = (heard.frames[n], f64::from(RATE) / HOP as f64);
            let from = ((number(ins, "from", 0.0, 0.0, 1e6)? * frame).round() as usize).min(all);
            let to = ins.f("to").filter(|t| *t > 0.0).map_or(all, |t| ((t * frame).round() as usize).min(all));
            if to < from || (from == 0 && to == all) {
                bail!("what is to be made anew lies between two times of the recording: \"from\" before \"to\", in seconds, and something of it stays");
            }
            Request::Fill { text: written(l, &t.cast, &of, here.len() > 1, false, false), hints: hint, k: n, frames: all, from, to, most: frames }
        } else {
            let many = here.len() > 1 && !play;
            if play && !how.is_empty() {
                bail!("how the voices of a scene speak belongs into the scene, or into the lines: \"[softly]\"");
            }
            if !before.is_empty() && l.iter().any(|x| !x.how.trim().is_empty() && x.how.trim() != how) {
                bail!("a take directed after another has one direction");
            }
            let cut = split != Split::Whole && parts.len() == 1 && before.is_empty() && !goes_on && !l.iter().any(|x| x.text.contains(MARK));
            let mut text = parts.iter().map(|(a, b)| if play { t.lines[*a..*b].iter().map(|l| l.text.trim()).collect::<Vec<_>>().join("\n") } else { written(&t.lines[*a..*b], &t.cast, &of, many, !before.is_empty(), cut) }).collect::<Vec<_>>().join(MARK);
            // (one voice told in words: the lines are its own, named or not)
            if let ([one], false) = (&names[..], lines_of(&text).iter().any(|l| names.iter().any(|n| l.starts_with(&format!("{n}:"))))) {
                text = text.split(MARK).map(|t| format!("{one}: {}", t.trim())).collect::<Vec<_>>().join(MARK);
            }
            if parts.len() > 1 && lines_of(&text).len() != parts.len() {
                bail!("{MARK} and other marks between lines do not go together: leave one of them out");
            }
            let how = if before.is_empty() { "" } else { how };
            Request::Speak(Asked { text, clips, before, spoken: so_far, next, scene, how: how.to_owned(), hints: hint, lines: parts.len() > 1, split, frames })
        };
        let mut s = planned(plugin, ask, p, &heard.frames).await?;
        s["seed"] = json!(l[0].seed);
        speeches.push(s);
        apart.push(parts);
    }
    let sampling = match ins.str_("sampling").trim() {
        "" | "default" => "omni".to_owned(),
        s @ ("omni" | "fish" | "reference" | "reference_ras") => s.to_owned(),
        s => bail!("unknown sampling {s:?}: omni, fish, reference or reference_ras"),
    };
    // (each way's own numbers)
    let (temperature, top, k, eps) = match sampling.as_str() {
        "omni" => (1.0, 0.9, 0.0, 0.0),
        "fish" => (0.7, 0.7, 30.0, 0.0),
        _ => (1.0, 1.0, 0.0, 1e-3),
    };
    let file = ctx.file("speech.f32");
    let mut cmd = json!({"cmd": "speech", "model": f.model, "codec": f.codec, "with": f.with, "recordings": heard.list, "speeches": speeches, "sampling": sampling,
        "temperature": number(ins, "temperature", temperature, 0.0, 5.0)?, "top_p": number(ins, "top_p", top, 0.01, 1.0)?, "top_k": number(ins, "top_k", k, 0.0, 4096.0)? as u32,
        "epsilon": number(ins, "epsilon_cutoff", eps, 0.0, 0.5)?, "return_codes": true, "output": file});
    t.head(&mut cmd);
    // (heard while it is spoken: a text whose lines stay together)
    let flows = hear.filter(|_| mend.is_empty() && apart.len() == 1 && apart[0].len() == 1);
    let done = if let Some(hear) = flows {
        cmd["stream"] = json!(4);
        let each = |x: &[f32], _: usize, _: bool| hear(x, 0, false);
        ctx.engine_heard(cmd, Some(&each)).await?
    } else {
        ctx.engine(cmd).await?
    };
    let lens = lengths(&done, texts.len())?;
    let l = lens.clone();
    let sounds = if flows.is_some() { vec![Vec::new()] } else { tokio::task::spawn_blocking(move || samples_in(&file, &l)).await?? };
    let mut out: Vec<Made> = t.lines.iter().map(|l| Made { seed: l.seed, ..Made::default() }).collect();
    for (k, (x, own)) in sounds.into_iter().zip(&apart).enumerate() {
        if lens[k] == 0 {
            bail!("the model said nothing: try another seed");
        }
        let marks: Vec<usize> = done["lines"][k].as_array().into_iter().flatten().filter_map(Value::as_u64).map(|n| (n as usize).min(lens[k])).collect();
        let short = done["cut"][k].as_array().is_some_and(|c| !c.is_empty());
        if let [(a, _)] = own[..] {
            out[a].samples = x;
            let m = &mut out[a].own;
            // (what a take after this one hears)
            if mend.is_empty() {
                let all: Vec<Value> = done["codes"][k].as_array().into_iter().flatten().filter_map(Value::as_array).flatten().cloned().collect();
                m.insert("codes".into(), json!(pack(&all)));
            }
            if !marks.is_empty() {
                m.insert("lines".into(), json!(marks.iter().map(|m| *m as f64 / f64::from(RATE)).collect::<Vec<_>>()));
            }
        } else {
            let mut from = 0;
            for (j, (a, _)) in own.iter().enumerate() {
                let to = if j + 1 == own.len() { x.len() } else { marks.get(j).copied().unwrap_or(x.len()) }.max(from);
                out[*a].samples = x[from..to].to_vec();
                from = to;
            }
        }
        if short {
            own.iter().for_each(|(a, _)| { out[*a].own.insert("cut".into(), json!(true)); });
        }
    }
    if let Some(hear) = hear {
        for (i, m) in out.iter_mut().enumerate() {
            hear(&std::mem::take(&mut m.samples), i, true);
        }
    }
    Ok((out, done["timings"].clone()))
}

/// What a request writes otherwise than the `speak` node has it: takes before this one, a recording to mend, a text that goes on. `media`: a node for a sound of the request's.
pub fn asked(r: &Map<String, Value>, media: &mut dyn FnMut(&str, &Value) -> Value, of: &mut Map<String, Value>) -> Result<()> {
    if let Some(l) = r.get("previous_takes") {
        let l = l.as_array().ok_or_else(|| anyhow!("previous_takes is a list of {{input, codes}}, the oldest first"))?;
        for t in l {
            let Some(o) = t.as_object() else { bail!("previous_takes is a list of {{input, codes}}, the oldest first") };
            if let Some(k) = o.keys().find(|k| !["input", "codes", "audio"].contains(&k.as_str())) {
                bail!("a take before has no {k:?}: input, codes or audio");
            }
            if o.get("input").and_then(Value::as_str).is_none_or(|t| t.trim().is_empty()) {
                bail!("what was said in a take before is missing: \"input\"");
            }
        }
        if !l.is_empty() && l.iter().all(|t| t.get("codes").is_some()) {
            of.insert("previous".into(), l.iter().map(|t| Ok(json!({"text": t["input"], "codes": pack(&codes(&t["codes"])?)}))).collect::<Result<Vec<Value>>>()?.into());
        } else if !l.is_empty() {
            if l.iter().any(|t| t.get("audio").and_then(Value::as_str).is_none()) {
                bail!("the takes before come all with codes, or all with audio");
            }
            of.insert("before".into(), media("b", &l.iter().map(|t| t["audio"].clone()).collect::<Vec<_>>().into()));
            of.insert("before_text".into(), l.iter().map(|t| t["input"].clone()).collect::<Vec<_>>().into());
        }
    }
    // (a session's own words: speech_session.rs)
    if let Some(l) = r.get("spoken") {
        let one = |t: &Value| match (t["input"].as_str(), t.get("codes")) {
            (Some(w), Some(c)) => Ok(json!({"text": w, "codes": pack(&codes(c)?)})),
            _ => bail!("the pieces spoken before this one come with their words and codes: {{input, codes}}"),
        };
        of.insert("spoken".into(), l.as_array().into_iter().flatten().map(one).collect::<Result<Vec<Value>>>()?.into());
    }
    if let Some(n) = r.get("next") {
        of.insert("next".into(), json!(n.as_str().ok_or_else(|| anyhow!("next is a text"))?));
    }
    if let Some(m) = r.get("mend") {
        let Some(o) = m.as_object().filter(|o| o.keys().all(|k| ["audio", "from", "to"].contains(&k.as_str())) && o.get("audio").is_some_and(Value::is_string)) else {
            bail!("mend is {{audio, from, to}}: a recording, and the seconds of it to be made anew");
        };
        of.insert("mend".into(), media("g", &o["audio"]));
        for k in ["from", "to"] {
            if let Some(v) = o.get(k) {
                of.insert(k.into(), v.clone());
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_text_in_the_makers_chunks() {
        // (short: as it is, white space and all)
        assert_eq!(chunks(" Hi. ", 300), [" Hi. "]);
        assert!(chunks(" \n", 300).is_empty());
        // sentences together as far as they fit; no cut in 3.14, in a tag, between a pair of tags, in special tokens
        assert_eq!(chunks("One two. Three four! Five.", 12), ["One two.", "Three four!", "Five."]);
        assert_eq!(chunks("It is 3.14 now. Yes.", 15), ["It is 3.14 now.", "Yes."]);
        assert_eq!(chunks("Go. <whisper>Do. it. now.</whisper> End.", 10), ["Go.", "<whisper>Do. it. now.</whisper>", "End."]);
        assert_eq!(chunks("a [long. pause. here] b. c.", 8), ["a", "[long. pause. here]", "b. c."]);
        // a long sentence: commas, then spaces, then anywhere, in bytes and between letters
        assert_eq!(chunks("aaaa, bbbb, cccc", 6), ["aaaa,", "bbbb,", "cccc"]);
        assert_eq!(chunks("aaaa bbbb cccc", 5), ["aaaa", "bbbb", "cccc"]);
        assert_eq!(chunks("你好你好你好", 7), ["你好", "你好", "你好"]);
        assert_eq!(chunks("他来了。她走了！", 12), ["他来了。", "她走了！"]);
    }

    #[test]
    fn voices_in_chunks() {
        // (a short stretch keeps the space behind its tag, as the makers have it: two then)
        let t = "Hello.<|speaker:1|>Hi there.<|speaker:0|> Bye.";
        assert_eq!(chunks(t, 300), ["<|speaker:0|> Hello.\n<|speaker:1|> Hi there.\n<|speaker:0|>  Bye."]);
        // a fourth voice begins the next one; a long stretch keeps its tag
        let four = "<|speaker:0|>a<|speaker:1|>b<|speaker:2|>c<|speaker:3|>d<|speaker:0|>e";
        assert_eq!(chunks(four, 300), ["<|speaker:0|> a\n<|speaker:1|> b\n<|speaker:2|> c", "<|speaker:3|> d\n<|speaker:0|> e"]);
        assert_eq!(chunks("<|speaker:2|> One two. Three four!", 12), ["<|speaker:2|> One two.", "<|speaker:2|> Three four!"]);
        // (the size counts the lines without what joins them)
        assert_eq!(chunks("<|speaker:0|>aa<|speaker:1|>bb", 32).len(), 1);
        assert_eq!(chunks("<|speaker:0|>aa<|speaker:1|>bb", 31).len(), 2);
    }

    #[test]
    fn names_for_tags() {
        let of = |n: &[&str]| numbers(&n.iter().map(|s| s.to_string()).collect::<Vec<_>>());
        assert_eq!(of(&["Ann", "Tom", "ann", "", ""]).unwrap(), [0, 1, 0, 2, 3]);
        assert_eq!(of(&["1", "Ann", "0", "Bob", "1"]).unwrap(), [1, 2, 0, 3, 1]);
        assert!(of(&["x"; 40]).unwrap().iter().all(|k| *k == 0));
        assert!(of(&(0..17).map(|k| ["", "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m", "n", "o", "p"][k]).collect::<Vec<_>>()).is_err());
        assert_eq!(transcript("", 3), "<|speaker:3|> ");
        assert_eq!(transcript("  <|speaker:1|> Hi", 3), "<|speaker:1|>   Hi");
        assert_eq!(told("One.<|speaker:1|> Two.", "sadly"), "<|speaker:0|> [sadly] One.\n<|speaker:1|> [sadly] Two.");
        assert_eq!(told(" One.", "sadly"), "[sadly] One.");
        assert_eq!(hints("English", 3.0), "[audio tokens: 65] [language: en]");
        assert_eq!(hints("auto", 0.0), "");
    }

    #[test]
    fn what_no_text_may_have() {
        for bad in ["", " \u{3000}", "a<|im_end|>", "<|semantic:4|>", "<|speaker:16|> a", "<|speaker:01|> a", "<|speaker|> a"] {
            assert!(check(bad, "").is_err(), "{bad:?}");
        }
        check("<|speaker:15|> [sighs] <whisper>a</whisper>", "").unwrap();
    }

    #[test]
    fn codes_in_every_form() {
        let flat: Vec<u64> = (0..30).map(|k| k * 100).collect();
        let by_frame: Vec<&[u64]> = flat.chunks(10).collect();
        let by_book: Vec<Vec<u64>> = (0..10).map(|b| by_frame.iter().map(|f| f[b]).collect()).collect();
        for v in [json!(flat), json!(by_frame), json!(by_book), json!(pack(&flat))] {
            assert_eq!(codes(&v).unwrap(), flat);
        }
        assert!(codes(&json!([1, 2])).is_err() && codes(&json!(vec![5000; 10])).is_err() && codes(&json!("?")).is_err() && codes(&json!([[1, 2], [3]])).is_err());
    }

    /// Optional reference data in KORAT_DRAMA_REF.
    #[test]
    fn prompts_as_the_makers_have_them() {
        let Some(d) = std::env::var_os("KORAT_DRAMA_REF").map(PathBuf::from) else { return };
        let p = Prompter::load_plain(&d.join("tokenizer.json")).unwrap();
        let v: Vec<Value> = serde_json::from_slice(&std::fs::read(d.join("prompts.json")).unwrap()).unwrap();
        let mut n = 0;
        for c in &v {
            let s = |k: &str| c[k].as_str().unwrap_or("");
            let clips: Vec<Clip> = c["clips"].as_array().into_iter().flatten().enumerate().map(|(k, r)| Clip { k, frames: 7, words: transcript(r[1].as_str().unwrap(), r[0].as_u64().unwrap() as usize) }).collect();
            let before: Vec<Before> = c["before"].as_array().into_iter().flatten().enumerate().map(|(k, t)| Before { text: t.as_str().unwrap().into(), k: k + clips.len(), frames: 7 }).collect();
            let split = match s("split") {
                "ahead" => Split::Ahead,
                "none" => Split::Whole,
                _ => Split::Bytes(300),
            };
            let (ask, lengths) = if s("form") == "fill" {
                (Request::Fill { text: s("text").into(), hints: String::new(), k: 0, frames: 40, from: 10, to: 25, most: None }, vec![40])
            } else {
                let lengths = vec![7; clips.len() + before.len()];
                (Request::Speak(Asked { text: s("text").into(), clips, before, spoken: vec![], next: None, scene: s("scene").into(), how: s("how").into(), hints: s("hints").into(), lines: c["lines"] == true, split, frames: None }), lengths)
            };
            let got = bound(drama3::plan(&ask).unwrap(), &p, &lengths).unwrap()["takes"].clone();
            // tokens and sounds in their order, whatever the parts are cut into
            let plain = |take: &Value| -> Vec<Value> {
                let mut out = Vec::new();
                for part in take["prompt"].as_array().unwrap() {
                    match part["tokens"].as_array() {
                        Some(t) => out.extend(t.iter().cloned()),
                        None => {
                            let mut part = part.clone();
                            part.as_object_mut().unwrap().remove("keep");
                            out.push(part);
                        }
                    }
                }
                out
            };
            let (got, want) = (got.as_array().unwrap(), c["want"].as_array().unwrap());
            assert_eq!(got.len(), want.len(), "takes of {c}");
            for (g, w) in got.iter().zip(want) {
                assert_eq!(&plain(g), w.as_array().unwrap(), "{} {:?}", s("form"), s("text"));
                n += 1;
            }
        }
        assert!(n > 20, "{n}");
    }

    /// The same words out of the files that hold a vocabulary and its merges in place of a tokenizer.json: llama.cpp's and speech.cpp's (KORAT_DRAMA_REF as above).
    #[test]
    fn a_vocabulary_is_the_same_tokenizer() {
        let Some(d) = std::env::var_os("KORAT_DRAMA_REF").map(PathBuf::from) else { return };
        let own = d.join("tokenizer.json");
        let t: Value = serde_json::from_slice(&std::fs::read(&own).unwrap()).unwrap();
        let mut words: Vec<(u64, String, bool)> = t["model"]["vocab"].as_object().unwrap().iter().map(|(k, v)| (v.as_u64().unwrap(), k.clone(), false)).collect();
        words.extend(t["added_tokens"].as_array().unwrap().iter().map(|a| (a["id"].as_u64().unwrap(), a["content"].as_str().unwrap().to_owned(), true)));
        words.sort();
        assert!(words.iter().enumerate().all(|(i, w)| w.0 == i as u64));
        let merges: Vec<String> = t["model"]["merges"].as_array().unwrap().iter().map(|m| m.as_str().map_or_else(|| format!("{} {}", m[0].as_str().unwrap(), m[1].as_str().unwrap()), str::to_owned)).collect();
        let s = |s: &str| [&(s.len() as u64).to_le_bytes()[..], s.as_bytes()].concat();
        let text = |k: &str, v: &str| [s(k), 8u32.to_le_bytes().to_vec(), s(v)].concat();
        let list = |k: &str, ty: u32, n: usize, b: Vec<u8>| [s(k), 9u32.to_le_bytes().to_vec(), ty.to_le_bytes().to_vec(), (n as u64).to_le_bytes().to_vec(), b].concat();
        let all = |v: &[String]| v.iter().flat_map(|w| s(w)).collect::<Vec<u8>>();
        let tokens: Vec<String> = words.iter().map(|w| w.1.clone()).collect();
        let dir = std::env::temp_dir().join(format!("korat-words-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let write = |name: &str, kvs: &[Vec<u8>]| {
            let p = dir.join(name);
            std::fs::write(&p, [&b"GGUF"[..], &3u32.to_le_bytes(), &0u64.to_le_bytes(), &(kvs.len() as u64).to_le_bytes(), &kvs.concat(), &[0; 64]].concat()).unwrap();
            p
        };
        let added: Vec<u64> = words.iter().filter(|w| w.2).map(|w| w.0).collect();
        let pair = write("model.gguf", &[
            text("general.architecture", "qwen35moe"), text("tokenizer.ggml.model", "gpt2"), text("tokenizer.ggml.pre", "qwen35"), list("tokenizer.ggml.tokens", 8, tokens.len(), all(&tokens)), list("tokenizer.ggml.merges", 8, merges.len(), all(&merges)),
            list("tokenizer.ggml.token_type", 5, words.len(), words.iter().flat_map(|w| if w.2 { 3i32 } else { 1 }.to_le_bytes()).collect()),
        ]);
        let speech = write("speech.gguf", &[
            text("general.architecture", "drama3"), list("drama3.tokenizer.tokens", 8, tokens.len(), all(&tokens)), list("drama3.tokenizer.merges", 8, merges.len(), all(&merges)), list("drama3.tokenizer.added_ids", 4, added.len(), added.iter().flat_map(|i| (*i as u32).to_le_bytes()).collect()),
        ]);
        let want = tokenizer(&Words::Json(own)).unwrap();
        let prompts: Vec<Value> = serde_json::from_slice(&std::fs::read(d.join("prompts.json")).unwrap()).unwrap();
        let mut texts: Vec<String> = prompts.iter().filter_map(|c| c["text"].as_str()).map(str::to_owned).collect();
        texts.extend([TTS, REFERENCES, LINES, SCENE, FILL, AHEAD, "<|im_start|>assistant\n<|voice|>", "<|speaker:0|> [sighs] It's 3.14, isn't it?\n\n  <|audio_separator|>\t", "e\u{301}te\u{301} \u{ac00}\u{1100}\u{1161} \u{e01}\u{e33} हिन्दी ١٢٣ 😀👩‍👩‍👧 他說：「好。」", "a<|im_end|>b <|endofturn|> <think>"].map(str::to_owned));
        for p in [pair, speech] {
            let got = tokenizer(&Words::Vocabulary(p.clone())).unwrap();
            for t in &texts {
                let ids = |k: &tokenizers::Tokenizer| k.encode(t.as_str(), false).unwrap().get_ids().to_vec();
                assert_eq!(ids(&got), ids(&want), "{t:?} by {}", p.display());
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A file as audio.cpp writes it: the published files in it whole; and one of speech.cpp's, which needs two beside it.
    #[test]
    fn gguf_files_with_all_in_them() {
        let d = std::env::temp_dir().join(format!("korat-drama-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let text = |s: &str| [&(s.len() as u64).to_le_bytes()[..], s.as_bytes()].concat();
        let kv = |k: &str, ty: u32, b: Vec<u8>| [text(k), ty.to_le_bytes().to_vec(), b].concat();
        let arr = |k: &str, ty: u32, n: usize, b: Vec<u8>| kv(k, 9, [&ty.to_le_bytes()[..], &(n as u64).to_le_bytes(), &b].concat());
        let write = |name: &str, kvs: &[Vec<u8>], tensor: &str| {
            let t = [text(tensor), 1u32.to_le_bytes().to_vec(), 4u64.to_le_bytes().to_vec(), 0u32.to_le_bytes().to_vec(), 0u64.to_le_bytes().to_vec()].concat();
            let mut b = [&b"GGUF"[..], &3u32.to_le_bytes(), &1u64.to_le_bytes(), &(kvs.len() as u64).to_le_bytes(), &kvs.concat(), &t].concat();
            b.resize(b.len().div_ceil(32) * 32 + 16, 0);
            std::fs::write(d.join(name), b).unwrap();
            d.join(name)
        };
        let (one, two) = ("x".repeat(300), r#"{"a": 1}"#);
        let all = write("a.gguf", &[
            kv("general.architecture", 8, text("audiocpp")), kv("audiocpp.model_spec.family", 8, text("fish_drama3")),
            arr("audiocpp.embedded_files.names", 8, 2, [text("README.md"), text("tokenizer.json")].concat()),
            arr("audiocpp.embedded_files.offsets", 10, 2, [0u64.to_le_bytes(), 300u64.to_le_bytes()].concat()),
            arr("audiocpp.embedded_files.data", 0, 300 + two.len(), [one.as_bytes(), two.as_bytes()].concat()),
        ], "codec_weights/a");
        assert_eq!(models::gguf_inside(&all, "tokenizer.json").unwrap(), two.as_bytes());
        assert_eq!(models::gguf_inside(&all, "README.md").unwrap(), one.as_bytes());
        assert!(models::gguf_inside(&all, "config.json").is_none());
        let strings = write("c.gguf", &[
            kv("general.architecture", 8, text("audiocpp")), kv("audiocpp.model_spec.family", 8, text("fish_drama3")),
            arr("audiocpp.embedded_files.names", 8, 2, [text("README.md"), text("tokenizer.json")].concat()),
            arr("audiocpp.embedded_files.contents", 8, 2, [text(&one), text(two)].concat()),
        ], "model_weights/a");
        assert_eq!(models::gguf_inside(&strings, "tokenizer.json").unwrap(), two.as_bytes());
        let i = models::classify(&all);
        assert_eq!((i.role, i.family), ("speech", FAMILY), "{}", i.what);
        let f = places(&all).unwrap();
        assert!(f.codec == all && f.words == Words::Inside(all.clone()) && f.with.is_none());
        let bare = write("b.gguf", &[kv("general.architecture", 8, text("drama3"))], "token_embd");
        assert_eq!(models::classify(&bare).family, FAMILY);
        assert!(places(&bare).unwrap_err().to_string().contains("codec.pth"));
        for n in ["codec.pth", "tokenizer.json"] {
            std::fs::write(d.join(n), "").unwrap();
        }
        assert_eq!(places(&bare).unwrap().codec, d.join("codec.pth"));
        let _ = std::fs::remove_dir_all(&d);
    }

    fn voice(name: &str, like: &str) -> Voice {
        Voice { name: name.into(), voice: like.into(), ..Voice::default() }
    }

    #[test]
    fn a_scene_has_its_characters() {
        assert!(!played(&[voice("Ann", ""), voice("", "auto")], " ") && played(&[voice("Ann", "old")], "") && played(&[], "a kitchen"));
        let (s, n) = scene_of(&[voice("Ann", "old, dry"), voice("", "a boy")], "Scene: a kitchen").unwrap();
        assert_eq!((s.as_str(), n), ("Scene: a kitchen\nCharacters:\n- Ann: old, dry\n- Speaker 2: a boy", vec!["Ann".to_owned(), "Speaker 2".to_owned()]));
        assert_eq!(scene_of(&[voice("Ann", "old")], "").unwrap().0, "Characters:\n- Ann: old");
        let heard = Voice { takes: vec![crate::voices::Take { sound: Item::Text("".into()), words: String::new() }], ..voice("Tom", "") };
        assert!(scene_of(&[voice("Ann", "old"), heard], "").unwrap_err().to_string().starts_with("Tom has a recording"));
    }

    #[test]
    fn lines_in_the_models_notation() {
        let cast = [Voice { how: "tired".into(), ..voice("Ann", "") }, voice("0", "")];
        let of = numbers(&cast.iter().map(|v| v.name.clone()).collect::<Vec<_>>()).unwrap();
        assert_eq!(of, [1, 0]);
        let line = |who: usize, how: &str, text: &str| Line { text: text.into(), who, how: how.into(), ..Line::default() };
        let l = [line(0, "", "Hi."), line(1, "softly", "Oh."), line(0, "loud", "No!")];
        assert_eq!(written(&l, &cast, &of, true, false, false), "<|speaker:1|> [tired] Hi.\n<|speaker:0|> [softly] Oh.\n<|speaker:1|> [loud] No!");
        assert_eq!(chunks(&written(&l, &cast, &of, true, false, true), 300), ["<|speaker:1|> [tired] Hi.\n<|speaker:0|> [softly] Oh.\n<|speaker:1|> [loud] No!"]);
        assert_eq!(written(&l[..1], &cast[..1], &of, false, false, true), "[tired] Hi.");
        assert_eq!(written(&l[..1], &cast[..1], &of, false, true, false), "Hi.");
        let names = ["Ann".to_owned(), "Tom".to_owned()];
        assert_eq!(rewritten("Ann: Hi.\nTom (sad): Oh.[pause 1]Ann: So.", &names, &[1, 0]), "<|speaker:1|> Hi.\n<|speaker:0|> [sad] Oh.\n<|speaker:1|> So.");
        assert_eq!(rewritten(" Hi: you.", &names, &[1, 0]), " Hi: you.");
        // (tags of the text's own stay)
        assert_eq!(written(&[line(0, "", "<|speaker:3|> a")], &cast[1..], &of, true, false, true), "<|speaker:3|> a");
    }

    #[test]
    fn a_request_as_a_graph() {
        use crate::speech::{graph_of, Request};
        let of = |v: Value, family: &str| -> Result<Value> {
            Ok(json!(graph_of(&Request::of(v)?, family)?.nodes.into_iter().map(|(k, n)| (k, json!({"type": n.ty, "inputs": n.inputs}))).collect::<serde_json::Map<_, _>>()))
        };
        let g = of(json!({"input": "Ann: Hi!\nTom: Oh.", "voices": [{"name": "Ann", "ref_audio": ["AAAA", "CCCC"], "ref_text": ["One.", ""]}, {"name": "Tom", "codes": vec![1; 20], "ref_text": "Two."}]}), FAMILY).unwrap();
        assert_eq!((&g["s"]["inputs"]["voice_1"], &g["v1"]["type"], &g["v2"]["inputs"]["ref_text"]), (&json!(["v1", 0]), &json!("voice"), &json!("Two.")));
        assert_eq!(codes(&g["v2"]["inputs"]["codes"]).unwrap(), [1; 20]);
        let g = of(json!({"input": "Again.", "instructions": "softer", "previous_takes": [{"input": "Again.", "codes": vec![1; 20]}]}), FAMILY).unwrap();
        assert_eq!((&g["s"]["inputs"]["previous"][0]["text"], &g["s"]["inputs"]["instructions"]), (&json!("Again."), &json!("softer")));
        let g = of(json!({"input": "All of it.", "mend": {"audio": "AAAA", "from": 1.0, "to": 2.5}}), FAMILY).unwrap();
        assert_eq!((&g["s"]["inputs"]["mend"], &g["s"]["inputs"]["to"], &g["g"]["inputs"]["data"]), (&json!(["g", 0]), &json!(2.5), &json!("AAAA")));
        let g = of(json!({"input": "x", "scene": "a kitchen", "look_ahead": true, "lines": true, "response_format": "pcm", "stream_format": "audio"}), FAMILY).unwrap();
        assert_eq!((&g["s"]["inputs"]["stream"], &g["s"]["inputs"]["scene"], &g["f"]["inputs"]["format"]), (&json!(1), &json!("a kitchen"), &json!("wav")));
        for bad in [json!({"input": "x", "steps": 3}), json!({"input": "x", "ref_text": "y"}), json!({"input": "x", "voices": [{"codes": [1]}]}), json!({"input": "x", "previous_takes": [{"input": "a", "audio": "A"}, {"input": "b", "codes": vec![1; 10]}]}),
            json!({"input": "x", "previous_takes": [{"codes": vec![1; 10]}]}), json!({"input": "x", "mend": {"audio": "A", "at": 1}}), json!({"input": "x", "what": 1})] {
            assert!(of(bad.clone(), FAMILY).is_err(), "{bad}");
        }
        // (and nobody else takes what is Drama 3's)
        for (k, v) in [("lines", json!(true)), ("mend", json!({"audio": "A"})), ("voices", json!([{"name": "a", "codes": vec![1; 10]}]))] {
            assert!(of(json!({"input": "x", k: v}), "omnivoice").is_err(), "{k}");
        }
    }
}
