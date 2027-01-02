//! ACE-Music V1 Flash (ACE Music) behind the nodes and the call of music.rs: songs whose sound comes while they are written. What stands around its networks is here as its own code has it
//! (github ACE-Music/ACE-Music-V1-Flash, Apache-2.0: acemusic/lm/{contract,conditions,stages,audio_prompt}.py, options.py, cover/encoded.py). The planner is asked for a plan (YAML: tempo,
//! description, length, key, language, metre), then, unless told otherwise, for a score in ABC, then for the music; what the user gave is written into the plan as it is being made. The engine
//! runs each stage and makes the sound while the music tokens come (its command "music" with "flash": engine/src/pipeline/engine_music_flash.cpp).
//!
//!   text      a song from a description and words, or sung from a score
//!   cover     ... from the score that SheetSage2 hears in a recording (song.rs)
//!   continue  goes on behind a recording, from the second `start` on
//!   render    the music tokens of a recording sung anew: the same tune with other noise, another solver, another description
//!
//! A song made here is known by its sound (song.rs `sound_key`): its plan, tokens and latent are kept. The tokens of other recordings are read by a LoRA of the planner somebody trained
//! (HoppouAI's audio tokenizer) out of a latent somebody else's encoder makes (mcnameface's MS2 encoder), where those files are in the folders.

mod yaml;

use crate::graph::{at, Ctx, Inputs, Item};
use crate::jobs::Output;
use crate::models::{self, ModelDirs};
use crate::music::MusicModel;
use crate::prompt::Prompter;
use crate::{pcm, song};
use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

pub const FAMILY: &str = "ace_flash";
/// The parts in ComfyUI's one file.
const DIT_IN: &str = "model.diffusion_model.";
const LM_TOKENIZER: &str = "text_encoders.ace_lm_tokenizer_json";
const DIT_TOKENIZER: &str = "text_encoders.ace_dit_tokenizer_json";
/// Seconds: of a song at the most, of one whose length the planner chooses at the least; music tokens a second.
const MOST: f64 = 600.0;
const LEAST: f64 = 30.0;
const RATE: f64 = 25.0;
/// Samples of a frame, values of its latent.
const SAMPLES: usize = 1920;
const LATENT: usize = 128;
/// Letters of the description and the words together.
const LETTERS: usize = 4096;
/// Tries for a plan that can be read, and what a seed goes up by for each.
const TRIES: u64 = 5;
const STRIDE: u64 = 1_000_003;
/// How loud a recording is made for the ear that reads its tokens: as loud as this model's own songs (song_encoder.py: -13 dB below full scale).
const LEVEL: f64 = 0.223_872_113_856_834;
/// Latents of songs that are kept, the newest: for one of three minutes 2.3 MB.
const KEPT_LATENTS: usize = 64;
/// The fields of a plan in its order.
const FIELDS: [&str; 6] = ["bpm", "caption", "duration", "keyscale", "language", "timesignature"];

// ------------------------------------------------------------------ files

/// The model (its DiT leads), its LoRAs, and what others made to hear recordings with: role, family, kind.
pub fn recognise(keys: &[&str], shape: &dyn Fn(&str) -> Vec<u64>) -> Option<(&'static str, &'static str, &'static str)> {
    let has = |k: &str| keys.contains(&k);
    // (the makers' names, ComfyUI's)
    if ["model.", DIT_IN].iter().any(|p| ["flow_head.weight", "vocal_ref_encoder.null_token"].iter().all(|k| has(&format!("{p}{k}")))) {
        return Some(("music", FAMILY, ""));
    }
    if has("0/linear_attn/in_proj_qkv/A") {
        return Some(("music_ear", FAMILY, "codes"));
    }
    if ["mean", "std", "slot", "net.0.weight", "net.4.weight"].iter().all(|k| has(k)) && shape("net.0.weight").get(1).is_none_or(|n| *n == LATENT as u64) {
        return Some(("music_ear", FAMILY, "projector"));
    }
    if ["bass_patch.0.weight", "subspace", "wide.1.weight"].iter().all(|k| has(k)) {
        return Some(("music_ear", FAMILY, "latent"));
    }
    // LoRAs (lora.py): the DiT's layers are below "transformer", the planner's a Qwen3.5-2B's
    if keys.iter().any(|k| k.contains(".lora_")) && keys.iter().any(|k| k.contains(".linear_attn.")) {
        let planner = keys.iter().filter(|k| k.contains("linear_attn.in_proj_qkv.lora_")).any(|k| shape(k).get(1) == Some(&2048));
        return if keys.iter().any(|k| k.contains("transformer.layers.")) { Some(("lora", FAMILY, "dit")) } else if planner { Some(("lora", FAMILY, "planner")) } else { None };
    }
    None
}

/// What it takes beside a prompt, a seed, steps, seconds and takes: names of `make-sound`'s inputs, which show where they stand here.
pub const TAKES: &[&str] = &["lyrics", "score", "source", "bpm", "key", "meter", "language", "rounds", "plan", "mode", "solver", "temperature", "top_p", "top_k", "repetition", "score_temperature", "score_top_p", "score_top_k", "score_repetition", "start", "more", "drafter", "master", "sooner"];

/// ... in a listing. (0 seconds: the planner says how long)
pub fn can() -> Value {
    json!({"makes": ["music"], "takes": TAKES, "lyrics": true, "tasks": ["text", "cover", "continue", "render"], "sings": true, "scores": true, "least": 1.0, "most": MOST, "seconds": 0.0, "steps": 16, "guidance": 0.0, "lyrics_guidance": 0.0,
        "solver": "midpoint", "solvers": ["midpoint", "euler", "ab3"], "modes": ["full", "off"], "languages": languages(), "planner": true, "vae": true, "streams": true,
        // (its licence asks for a link the user sees, wherever it is used: clause 3)
        "credit": crate::args::credits()[0]})
}

/// The languages of its training (conditions.py), those the nodes have a name for by their codes there.
fn languages() -> &'static [&'static str] {
    &["en", "es", "pt", "ja", "fr", "ru", "ko", "de", "it", "tr", "id", "pl", "th", "hi", "sv", "vi", "ar", "he", "nl", "zh", "no", "uk", "el", "tl", "fi", "hu", "cs", "hr", "da", "ca", "ro", "ms", "fa", "sr", "pa", "bn", "af", "ta", "az", "sk", "sw", "zu", "lv", "te", "bg", "lt",
        "kk", "is", "ur", "la"]
}

/// ... of a GGUF file: audio.cpp's, with all parts, or Serveurperso's, a part each.
pub fn recognise_gguf(g: &models::Gguf) -> Option<(&'static str, &'static str, &'static str)> {
    Some(match g.str("general.architecture") {
        "audiocpp" if g.str("audiocpp.model_spec.family") == "ace_music" => ("music", FAMILY, ""),
        "acemusic-dit" => ("music", FAMILY, ""),
        "acemusic-lm" => ("music_part", FAMILY, "planner"),
        "acemusic-decoder" => ("music_part", FAMILY, "decoder"),
        "acemusic-tokenizer" => ("music_ear", FAMILY, "reader"),
        // HOT-Step's (scragnog): the planner is a Qwen3.5 of llama.cpp's with the loop's numbers in it
        "ace-music-flash-dit" if g.tensor("backbone.norm").is_some() => ("music", FAMILY, ""),
        "ace-music-flash-audio-decoder" => ("music_part", FAMILY, "decoder"),
        "qwen35" if g.tensor("loop.projection").is_some() => ("music_part", FAMILY, "planner"),
        // (its -encoder-, of romananderson's, is another network than the one that is read here)
        _ => return None,
    })
}

/// Where a tokenizer is: a file; a tensor of ComfyUI's one file, or a file kept in audio.cpp's (their names there); the words in a GGUF file's metadata.
#[derive(Clone, Debug)]
enum Text {
    File(PathBuf),
    Tensor(PathBuf, &'static str),
    Kept(PathBuf, &'static str),
    Words(PathBuf),
    /// ... cut as Qwen2's: HOT-Step's planner names the base model's rule, the makers' tokenizer.json has the older one
    Qwen2(PathBuf),
}

impl Text {
    fn read(&self, app: &crate::state::App) -> Result<Arc<Prompter>> {
        let of = |p: &Path, name: &str, b: Option<Vec<u8>>| app.graph.of_file(&p.join(name), || tokenizers::Tokenizer::from_bytes(b.ok_or_else(|| anyhow!("{} has no {name}", p.display()))?).map_err(|e| anyhow!("{name}: {e}")));
        match self {
            Text::File(p) => app.graph.prompter_plain(p),
            Text::Tensor(p, k) => of(p, k, models::tensor_bytes(p, k)),
            Text::Kept(p, k) => of(p, k, models::gguf_inside(p, k)),
            Text::Words(p) => crate::speech_gguf::prompter(app, p),
            Text::Qwen2(p) => app.graph.of_file(&p.join("qwen2"), || crate::speech_gguf::tokenizer_as(p, Some("qwen2"))),
        }
    }
}

#[derive(Clone, Debug)]
struct Files {
    lm: PathBuf,
    dit: PathBuf,
    decoder: PathBuf,
    drafter: Option<PathBuf>,
    lm_text: Text,
    dit_text: Text,
}

fn hot_step(p: &Path) -> bool {
    models::is_gguf(p) && models::gguf(p).is_some_and(|g| g.str("general.architecture") == "ace-music-flash-dit")
}

/// The parts that go with a DiT: the makers' folder; one file with all of it (ComfyUI's, audio.cpp's); GGUF files of a part each. The two last kinds of parts may stand in for one another.
fn files(dirs: &ModelDirs, dit: &Path) -> Result<Files> {
    let all = |f: &Path, lm_text, dit_text| Files { lm: f.to_owned(), dit: f.to_owned(), decoder: f.to_owned(), drafter: None, lm_text, dit_text };
    let gguf = models::is_gguf(dit);
    if gguf && models::gguf(dit).is_some_and(|g| g.str("general.architecture") == "audiocpp") {
        return Ok(all(dit, Text::Kept(dit.to_owned(), "lm/tokenizer.json"), Text::Kept(dit.to_owned(), "dit/tokenizer/tokenizer.json")));
    }
    if !gguf && models::header(dit).is_some_and(|h| h.contains_key(LM_TOKENIZER)) {
        return Ok(all(dit, Text::Tensor(dit.to_owned(), LM_TOKENIZER), Text::Tensor(dit.to_owned(), DIT_TOKENIZER)));
    }
    let root = if gguf { dit.parent() } else { dit.parent().and_then(Path::parent) }.unwrap_or(Path::new(""));
    // (of several files of a part the one in the DiT's own format first)
    let format = models::classify(dit).format;
    let part = |kind: &str| {
        let is = |i: &models::Info| (i.role, i.family, i.kind) == ("music_part", FAMILY, kind);
        crate::music::first_that(dirs, "music_part", dit, &|i| is(i) && i.format == format).or_else(|| crate::music::first_that(dirs, "music_part", dit, &|i| is(i)))
    };
    let whole = |d: &Path| crate::packed::is_file(d.join("model.safetensors")) && crate::packed::is_file(d.join("loop/weights.safetensors")) && crate::packed::is_file(d.join("tokenizer.json"));
    // (the 16-bit one first: every precision is made of it; then those that keep their own)
    let own = ["lm", "lm-fp8", "lm-int8", "lm-mxfp8", "lm-int4"].iter().map(|n| root.join(n)).find(|d| whole(d));
    let (lm, lm_text) = match own {
        Some(d) => (d.clone(), Text::File(d.join("tokenizer.json"))),
        None => part("planner").map(|p| (p.clone(), if models::gguf(&p).is_some_and(|g| g.str("general.architecture") == "qwen35") { Text::Qwen2(p) } else { Text::Words(p) })).ok_or_else(|| anyhow!("ACE-Music V1 Flash's planner is not there: {} beside {}", if gguf { "its GGUF file (ACE-Music-V1-Flash-lm-..)" } else { "the folder lm (or lm-fp8 ..), whole with loop/ and tokenizer.json," }, dit.display()))?,
    };
    let there = |p: &str| Some(root.join(p)).filter(|p| crate::packed::is_file(p));
    let decoder = there("decoder/weights.safetensors").or_else(|| part("decoder")).ok_or_else(|| anyhow!("ACE-Music V1 Flash's decoder is not there: {} beside {}", if gguf { "its GGUF file (ACE-Music-V1-Flash-decoder-..)" } else { "decoder/weights.safetensors" }, dit.display()))?;
    let dit_text = match there("dit/tokenizer/tokenizer.json") {
        Some(p) => Text::File(p),
        // (HOT-Step's DiT has no words: Qwen3.5's stand in its planner's file)
        None if hot_step(dit) => match &lm_text { Text::Qwen2(p) => Text::Words(p.clone()), t => t.clone() },
        None if gguf => Text::Words(dit.to_owned()),
        None => bail!("{} is not there: ACE-Music V1 Flash needs it", root.join("dit/tokenizer/tokenizer.json").display()),
    };
    let drafter = Some(root.join("drafter")).filter(|d| crate::packed::is_file(d.join("model.safetensors")));
    Ok(Files { lm, dit: dit.to_owned(), decoder, drafter, lm_text, dit_text })
}

/// What hears recordings: the encoder of latents; the planner's LoRA and projector that read tokens out of those (or both in one GGUF file).
#[derive(Clone, Debug)]
struct Ear {
    encoder: Option<PathBuf>,
    codes: Option<(PathBuf, PathBuf)>,
}
fn ear(dirs: &ModelDirs, by: &Path) -> Ear {
    let of = |kind: &str| crate::music::first_that(dirs, "music_ear", by, &|i| (i.role, i.family, i.kind) == ("music_ear", FAMILY, kind));
    Ear { encoder: of("latent"), codes: of("codes").zip(of("projector")).or_else(|| of("reader").map(|p| (p.clone(), p))) }
}

// ------------------------------------------------------------------ the plan

/// The value of a YAML scalar as it stands behind its key, further lines with it.
fn value(lines: &[&str]) -> Result<String> {
    let mut s = String::new();
    let mut gap = 0;
    for (i, l) in lines.iter().enumerate() {
        let l = l.trim_matches([' ', '\t']);
        if l.is_empty() && i > 0 {
            gap += 1;
            continue;
        }
        if i > 0 && !s.is_empty() {
            if gap > 0 { s.extend(std::iter::repeat_n('\n', gap)) } else { s.push(' ') }
        }
        gap = 0;
        s += l;
    }
    if let Some(q) = s.strip_prefix('\'') {
        let q = q.strip_suffix('\'').ok_or_else(|| anyhow!("a quotation without its end"))?;
        return Ok(q.replace("''", "'"));
    }
    if let Some(q) = s.strip_prefix('"') {
        let q = q.strip_suffix('"').ok_or_else(|| anyhow!("a quotation without its end"))?;
        let mut out = String::new();
        let mut c = q.chars();
        while let Some(x) = c.next() {
            if x != '\\' {
                out.push(x);
                continue;
            }
            let hex = |c: &mut std::str::Chars<'_>, n: usize| u32::from_str_radix(&c.by_ref().take(n).collect::<String>(), 16).ok().and_then(char::from_u32);
            match c.next() {
                Some('n') => out.push('\n'),
                Some('t') => out.push('\t'),
                Some('x') => out.extend(hex(&mut c, 2)),
                Some('u') => out.extend(hex(&mut c, 4)),
                Some('U') => out.extend(hex(&mut c, 8)),
                Some(' ') | None => {}
                Some(o) => out.push(o),
            }
        }
        return Ok(out);
    }
    if s.contains(": ") || s.ends_with(':') || s.starts_with(['[', '{', '&', '*', '!', '|', '>', '%', '@', '`']) {
        bail!("a value that is no plain text: {s:?}");
    }
    Ok(s.split(" #").next().unwrap_or("").trim_end().to_owned())
}

/// Where a field stands in a plan: its lines from .. to (its further, indented ones with it).
struct Field<'a> {
    key: &'a str,
    from: usize,
    to: usize,
    lines: Vec<&'a str>,
}

/// The plan's fields; an error where it is no flat mapping.
fn fields(plan: &str) -> Result<Vec<Field<'_>>> {
    let begin = plan.find("<think>").map_or(0, |i| i + 7);
    let end = plan[begin..].find("</think>").map_or(plan.len(), |i| begin + i);
    let mut out: Vec<Field<'_>> = Vec::new();
    let mut from = begin;
    for l in plan[begin..end].split_inclusive('\n') {
        let to = from + l.len();
        let text = l.trim_end_matches('\n');
        if text.starts_with([' ', '\t']) || text.is_empty() {
            match out.last_mut() {
                Some(f) => { f.lines.push(text); if !text.is_empty() { f.to = to; } }
                None if text.trim().is_empty() => {}
                None => bail!("a line of no field: {text:?}"),
            }
        } else {
            // (a key is what stands before the first colon with a space or nothing behind it, whatever it is)
            let (key, v) = match (text.find(": "), text.strip_suffix(':')) { (Some(i), _) => (&text[..i], &text[i + 1..]), (None, Some(k)) => (k, ""), _ => bail!("a line that is no field: {text:?}") };
            let key = key.trim_end().trim_matches(['"', '\'']);
            if key.is_empty() || key.starts_with(['-', '?', '[', '{', '#', '&', '*', '!', '|', '>', '%', '@', '`']) {
                bail!("a line that is no field: {text:?}");
            }
            out.push(Field { key, from, to, lines: vec![v] });
        }
        from = to;
    }
    if out.is_empty() {
        bail!("nothing in it");
    }
    Ok(out)
}

/// What a plan says of a field ("": nothing).
fn said(plan: &str, key: &str) -> Result<String> {
    let all = fields(plan)?;
    // (as PyYAML: the last of several)
    let Some(f) = all.iter().rev().find(|f| f.key == key) else { return Ok(String::new()) };
    let v = value(&f.lines)?;
    let none = |v: &str| matches!(v, "" | "N/A" | "null" | "Null" | "NULL" | "~") || key == "caption" && matches!(v.trim().to_lowercase().as_str(), "n/a" | "none" | "null");
    Ok(if none(&v) { String::new() } else { v })
}

/// The plan up to where it departs from what was given, with that field as given (`given_plan_prefix`); None: it says all of it.
fn as_given(plan: &str, given: &[(&'static str, String)]) -> Option<String> {
    let place = |k: &str| FIELDS.iter().position(|f| *f == k);
    // (lines that begin a field, whatever stands between them)
    let mut all = Vec::new();
    let mut from = 0;
    for l in plan.split_inclusive('\n') {
        if let Some((k, v)) = l.trim_end_matches('\n').split_once(':').filter(|(k, _)| !k.is_empty() && k.chars().all(|c| c.is_ascii_lowercase() || c == '_')) {
            all.push((from, k, v.trim()));
        }
        from += l.len();
    }
    for key in FIELDS {
        let Some((_, want)) = given.iter().find(|g| g.0 == key) else { continue };
        let written = all.iter().find(|f| f.1 == key);
        if written.is_some_and(|f| f.2 == want) {
            continue;
        }
        let cut = match written {
            Some(f) => f.0,
            None => all.iter().filter(|f| place(f.1) > place(key)).map(|f| f.0).min().or_else(|| plan.find("</think>")).unwrap_or(plan.len()),
        };
        return Some(format!("{}{key}: {want}\n", &plan[..cut]));
    }
    None
}

/// A field with another value (`replace_cot_field`).
fn replaced(plan: &str, key: &str, v: &str) -> Result<String> {
    let all = fields(plan)?;
    if all.iter().filter(|f| f.key == key).count() > 1 {
        bail!("{key} stands there twice");
    }
    Ok(match all.iter().find(|f| f.key == key) {
        Some(f) => format!("{}{key}: {v}{}{}", &plan[..f.from], if plan[f.from..f.to].ends_with('\n') { "\n" } else { "" }, &plan[f.to..]),
        None => {
            let end = plan.find("</think>").unwrap_or(plan.len());
            format!("{}\n{key}: {v}\n{}", plan[..end].trim_end(), &plan[end..])
        }
    })
}

/// Key, metre and tempo of a score as a plan writes them (`score_metas`).
fn of_score(abc: &str) -> Vec<(&'static str, String)> {
    let head = |c: &str| abc.lines().filter_map(|l| l.strip_prefix(c)).map(str::trim).next();
    let mut out = Vec::new();
    if let Some(k) = head("K:") {
        let (note, rest) = k.split_at(k.chars().next().map_or(0, char::len_utf8));
        let (sign, mode) = match rest.chars().next() { Some('#') => ("#", &rest[1..]), Some('b') => ("♭", &rest[1..]), _ => ("", rest) };
        if note.chars().all(|c| ('A'..='G').contains(&c)) && !note.is_empty() {
            match mode.trim() {
                "" | "maj" | "major" => out.push(("keyscale", format!("{note}{sign} major"))),
                "m" | "min" | "minor" => out.push(("keyscale", format!("{note}{sign} minor"))),
                _ => {}
            }
        }
    }
    if let Some((a, b)) = head("M:").and_then(|m| m.split_once('/')) {
        if !a.is_empty() && !b.is_empty() && (a.to_owned() + b).chars().all(|c| c.is_ascii_digit()) {
            out.push(("timesignature", a.to_owned()));
        }
    }
    if let Some(q) = head("Q:") {
        let (unit, n) = q.split_once('=').map_or((1.0, q), |(u, n)| (u.trim().split_once('/').and_then(|(a, b)| Some(4.0 * a.trim().parse::<f64>().ok()? / b.trim().parse::<f64>().ok()?)).unwrap_or(f64::NAN), n));
        if let Some(bpm) = n.trim().parse::<f64>().ok().map(|n| n * unit).filter(|b| b.is_finite() && !n.trim().starts_with(['+', '-', '.'])) {
            out.push(("bpm", if bpm.fract() == 0.0 { format!("{}", bpm as i64) } else { format!("{:.1}", bpm) }));
        }
    }
    out
}

// ------------------------------------------------------------------ texts

fn no_marks(l: &str) -> &str {
    let odd = |c: char| matches!(c, '\u{feff}' | '\u{200b}'..='\u{200f}' | '\u{61c}' | '\u{202a}'..='\u{202e}' | '\u{2066}'..='\u{2069}');
    l.trim().trim_matches(odd).trim()
}

/// Python's str.splitlines (after "\r\n" and "\r" have become "\n").
fn lines(s: &str) -> impl Iterator<Item = &str> {
    let ends = |c: char| matches!(c, '\n' | '\u{b}' | '\u{c}' | '\u{1c}'..='\u{1e}' | '\u{85}' | '\u{2028}' | '\u{2029}');
    s.strip_suffix(ends).unwrap_or(s).split(ends).filter(move |_| !s.is_empty())
}

/// Whether nothing is to be sung: only [marks] (`is_instrumental_lyric`).
fn silent(lyrics: &str) -> bool {
    static MARKS: std::sync::LazyLock<onig::Regex> = std::sync::LazyLock::new(|| onig::Regex::new(r"\A(?:\[\s*\*\s*\]|(?:\[\d{1,2}:\d{2}\]\s*)*(?:\[[^\]]+\]\s*)+)\z").unwrap());
    no_marks(lyrics).is_empty() || lines(lyrics).map(no_marks).filter(|l| !l.is_empty()).all(|l| MARKS.is_match(l))
}

/// The user's turn (`prepare_user_prompt`).
fn user(caption: &str, lyrics: &str) -> String {
    let lyrics = lyrics.trim_start_matches('\u{feff}').replace("\r\n", "\n").replace('\r', "\n");
    let lyrics = if silent(&lyrics) { "[Instrumental]".to_owned() } else { lines(&lyrics).map(str::trim).collect::<Vec<_>>().join("\n") };
    format!("# Caption\n{}\n\n# Lyric\n{lyrics}\n", caption.trim_start_matches('\u{feff}').trim()).chars().take(LETTERS).collect()
}

fn chat(user: &str, score: bool) -> String {
    format!("<|im_start|>system\n# Instruction\nGenerate audio semantic tokens based on the given conditions:<|im_end|>\n<|im_start|>user\n{user}\n\n# Reference\nnone\nuse_abc: {score}<|im_end|>\n<|im_start|>assistant\n")
}

/// The language line of the DiT's text (`dit_language`): zxx where nothing is sung, else the plan's, else by the letters. (Its own code asks a classifier there, langid: a text in Latin
/// letters whose language the plan does not say is taken for English here.)
fn sung(planned: &str, lyrics: &str) -> String {
    let mut words = String::new();
    let mut inside = false;
    for c in lyrics.chars() {
        match c { '[' => inside = true, ']' if inside => inside = false, c if !inside => words.push(c), _ => {} }
    }
    if words.trim().is_empty() {
        return "zxx".into();
    }
    let first = planned.split(',').next().unwrap_or("").trim();
    if !matches!(first, "" | "unknown" | "und" | "zxx" | "None" | "none" | "null" | "N/A") {
        return first.to_owned();
    }
    let any = |a: char, b: char| words.chars().any(|c| (a..=b).contains(&c));
    for (a, b, l) in [('\u{3041}', '\u{30ff}', "ja"), ('\u{ac00}', '\u{d7af}', "ko"), ('\u{4e00}', '\u{9fff}', "zh"), ('\u{0400}', '\u{04ff}', "ru"), ('\u{0600}', '\u{06ff}', "ar"), ('\u{0e00}', '\u{0e7f}', "th"), ('\u{0900}', '\u{097f}', "hi"),
        ('\u{0370}', '\u{03ff}', "el"), ('\u{0590}', '\u{05ff}', "he")]
    {
        if any(a, b) {
            return l.into();
        }
    }
    "en".into()
}

/// The two texts of the DiT (`format_condition`).
fn told(plan: &str, caption: &str, lyrics: &str, seconds: f64) -> Result<(String, String)> {
    let or = |v: String| if matches!(v.trim(), "" | "-1" | "None" | "none" | "null" | "N/A") { "N/A".to_owned() } else { v.trim().to_owned() };
    let metre = said(plan, "timesignature")?.replace("time signature", "");
    let own = said(plan, "caption")?;
    Ok((
        format!("# Instruction\nGenerate audio semantic tokens based on the given conditions:\n\n# Caption\n{}\n\n# Metas\n- bpm: {}\n- timesignature: {}\n- keyscale: {}\n- duration: {} seconds\n<|endoftext|>\n",
            if own.trim().is_empty() { caption } else { own.trim() }, or(said(plan, "bpm")?), or(metre), or(said(plan, "keyscale")?), seconds.ceil() as u64),
        format!("# Languages\n{}\n\n# Lyric\n{lyrics}<|endoftext|>\n", sung(&said(plan, "language")?, lyrics)),
    ))
}

/// A plan for a song that came without one: what is known of it, the rest "N/A" (cover/encoded.py).
fn described(caption: &str, lyrics: &str, seconds: f64) -> String {
    let line = |k: &str, v: &str| format!("{k}:{}\n", yaml::scalar(v, k.chars().count() + 1));
    let one = caption.split_whitespace().collect::<Vec<_>>().join(" ");
    format!("<think>\nbpm: N/A\n{}duration: {}\nkeyscale: N/A\n{}timesignature: N/A\n</think>", line("caption", &one), seconds.round() as u64, line("language", &sung("", lyrics)))
}

/// A given score up to its last whole bar (`completed_abc_prefix`); None: it has no key or no bar.
fn whole_bars(text: &str) -> Option<&str> {
    let mut from = None;
    let mut at = 0;
    let (mut end, mut notes) = (None, false);
    for l in text.split_inclusive('\n') {
        if from.is_none() {
            if l.starts_with("K:") && l.ends_with('\n') {
                from = Some(at + l.len());
            }
        } else {
            let t = l.trim_start();
            let c: Vec<(usize, char)> = l.char_indices().collect();
            // (a remark, a field of its own; chord names in quotes and what stands behind a percent sign are no music)
            let field = t.starts_with('%') || t.as_bytes().first().is_some_and(u8::is_ascii_alphabetic) && t.as_bytes().get(1) == Some(&b':');
            let mut i = 0;
            while !field && i < c.len() {
                match c[i].1 {
                    '%' => break,
                    '"' => match c[i + 1..].iter().position(|x| x.1 == '"') { Some(n) => i += n + 1, None => {} },
                    'A'..='G' | 'a'..='g' | 'z' | 'Z' => notes |= true,
                    '|' => {
                        if matches!(c.get(i + 1).map(|x| x.1), Some('|' | ']' | ':')) {
                            i += 1;
                        }
                        if notes { end = Some(at + c[i].0 + 1); }
                    }
                    ':' if c.get(i + 1).is_some_and(|x| x.1 == '|') => {
                        i += 1;
                        if notes { end = Some(at + c[i].0 + 1); }
                    }
                    _ => {}
                }
                i += 1;
            }
        }
        at += l.len();
    }
    end.map(|e| &text[..e])
}

// ------------------------------------------------------------------ songs that are kept

/// A song as it was made: what stood before its music tokens, those, and where its latent lies.
#[derive(Clone, Debug, Default)]
struct Known {
    caption: String,
    lyrics: String,
    plan: String,
    score: String,
    tokens: Vec<u32>,
    latent: PathBuf,
    /// what its sound was multiplied with before it was saved (loudness.rs)
    gain: f32,
}

fn known(name: &str) -> Option<Known> {
    let at = song::songs().join(format!("{name}.json"));
    let j: Value = serde_json::from_slice(&std::fs::read(&at).ok()?).ok()?;
    if j["family"] != FAMILY {
        return None;
    }
    let word = |k: &str| j[k].as_str().unwrap_or_default().to_owned();
    Some(Known { caption: word("caption"), lyrics: word("lyrics"), plan: word("plan"), score: word("score"), tokens: numbers(&j["tokens"]), latent: at.with_extension("latent"), gain: j["gain"].as_f64().filter(|g| *g > 0.0).unwrap_or(1.0) as f32 })
}

/// (its latent, a file of the job's, moves there)
fn keep(name: &str, k: &Known) {
    let d = song::songs();
    let put = || -> Result<()> {
        std::fs::create_dir_all(&d)?;
        let to = d.join(format!("{name}.latent"));
        if std::fs::rename(&k.latent, &to).is_err() {
            std::fs::copy(&k.latent, &to)?;
            std::fs::remove_file(&k.latent)?;
        }
        std::fs::write(d.join(format!("{name}.json")), serde_json::to_vec(&json!({"family": FAMILY, "caption": k.caption, "lyrics": k.lyrics, "plan": k.plan, "score": k.score, "tokens": k.tokens, "gain": k.gain}))?)?;
        for (ending, most) in [("latent", KEPT_LATENTS), ("json", 1000)] {
            let mut all: Vec<_> = std::fs::read_dir(&d)?.flatten().map(|f| f.path()).filter(|p| p.extension().is_some_and(|e| e == ending) && p.file_name().is_some_and(|n| n.to_string_lossy().starts_with("sound-")))
                .filter_map(|p| Some((p.metadata().ok()?.modified().ok()?, p))).collect();
            all.sort();
            for (_, p) in all.iter().take(all.len().saturating_sub(most)) {
                let _ = std::fs::remove_file(p);
            }
        }
        Ok(())
    };
    if let Err(e) = put() {
        tracing::warn!("a song's tokens were not kept: {e:#}");
    }
}

fn numbers(v: &Value) -> Vec<u32> {
    v.as_array().into_iter().flatten().filter_map(|t| t.as_u64()).map(|t| t as u32).collect()
}

// ------------------------------------------------------------------ the job

/// What was asked for of a song.
#[derive(Clone, Debug)]
struct Asked {
    caption: String,
    lyrics: String,
    /// (only what was given, in the plan's own words)
    given: Vec<(&'static str, String)>,
    seconds: Option<f64>,
    /// "": none is written; None: the model writes one; a given one
    score: Option<String>,
    seed: u64,
}

/// The tokens the planner is known by.
struct Words {
    p: Arc<Prompter>,
    dit: Arc<Prompter>,
    /// (the engine looks a score's end up in it)
    file: PathBuf,
    first: u32,
    stops: [u32; 2],
    think: u32,
}

/// (reads both tokenizers: blocking)
fn words(app: &crate::state::App, f: &Files, data: &Path) -> Result<Words> {
    let (p, dit) = (f.lm_text.read(app)?, f.dit_text.read(app)?);
    let file = match &f.lm_text {
        Text::File(p) => p.clone(),
        // (one for each file: they may be of different makers)
        Text::Tensor(m, _) | Text::Kept(m, _) | Text::Words(m) | Text::Qwen2(m) => {
            let at = data.join(format!("ace-flash-tokenizer-{:016x}.json", song::name_hash(&m.display().to_string())));
            let raw = p.json()?;
            if std::fs::metadata(&at).map(|m| m.len()).ok() != Some(raw.len() as u64) {
                std::fs::create_dir_all(data)?;
                std::fs::write(&at, raw).with_context(|| at.display().to_string())?;
            }
            at
        }
    };
    let one = |t: &str| -> Result<u32> { match p.encode(t)?[..] { [id] => Ok(id), _ => bail!("the planner's tokenizer does not know {t}: it is not ACE-Music V1 Flash's") } };
    let (first, last) = (one("<|00000|>")?, one("<|32767|>")?);
    if last.wrapping_sub(first) != 32_767 {
        bail!("the planner's tokenizer has its music tokens elsewhere");
    }
    Ok(Words { first, stops: [one("<|endoftext|>")?, one("<|im_end|>")?], think: one("</think>")?, p, dit, file })
}

type Kept = Vec<(String, (String, String))>;
/// A song planned once is remembered: another number of steps does not ask the planner for its plan and its score again.
static KEPT: Mutex<Kept> = Mutex::new(Vec::new());

/// The plan and the score ("": none) of a song.
async fn plan(ctx: &Ctx<'_>, base: &Value, w: &Words, a: &Asked, how_score: &Value) -> Result<(String, String)> {
    let key = format!("{base}|{a:?}|{how_score}");
    if let Some((_, p)) = KEPT.lock().unwrap().iter().find(|k| k.0 == key) {
        return Ok(p.clone());
    }
    let chat = chat(&user(&a.caption, &a.lyrics), a.score.as_deref() != Some(""));
    let ask = |prefix: &str, done: &str, more: Value| -> Result<Value> {
        let mut c = base.clone();
        (c["op"], c["tokens"], c["done"]) = (json!("write"), json!(w.p.encode(prefix)?), json!(w.p.encode(done)?));
        c.as_object_mut().unwrap().extend(more.as_object().cloned().unwrap_or_default());
        Ok(c)
    };
    let (mut attempt, mut fixed) = (0u64, 0usize);
    let start = a.given.iter().find(|g| g.0 == "bpm").map_or(String::new(), |g| format!("<think>\nbpm: {}\n", g.1));
    let mut done = start.clone();
    let mut plan = loop {
        let r = ctx.engine(ask(&chat, &done, json!({"limit": 1024, "ids": [0, w.first], "stops": [w.think, w.stops[0], w.stops[1]], "seed": a.seed.wrapping_add(attempt * STRIDE),
            "sampling": {"temperature": 1.0, "top_k": 30, "top_p": 0.9, "penalty": 1.0, "window": 0}}))?).await?;
        let closed = r["stop"].as_u64() == Some(u64::from(w.think));
        let text = w.p.decode(&numbers(&r["tokens"]), false)? + if closed { "</think>" } else { "" };
        let read = || -> Result<Option<String>> {
            if !closed {
                bail!("the planner did not close the plan");
            }
            if let Some(cut) = as_given(&text, &a.given) {
                return Ok(Some(cut));
            }
            if said(&text, "duration")?.parse::<f64>().ok().filter(|d| d.is_finite()).is_none() {
                bail!("the plan has no length");
            }
            FIELDS.iter().try_for_each(|k| said(&text, k).map(|_| ()))?;
            Ok(None)
        };
        match read() {
            Ok(None) => break text,
            Ok(Some(cut)) if fixed < a.given.len() => {
                fixed += 1;
                done = cut;
            }
            e => {
                attempt += 1;
                if attempt >= TRIES {
                    bail!("the planner's plan cannot be read ({TRIES} tries): {}", e.err().map_or("it does not keep to what was given".to_owned(), |e| format!("{e:#}")));
                }
                (done, fixed) = (start.clone(), 0);
            }
        }
    };
    // (a length the model chose lies between half a minute and the most)
    if a.seconds.is_none() && said(&plan, "duration")?.parse::<f64>().unwrap_or(LEAST) > MOST {
        plan = replaced(&plan, "duration", &format!("{MOST}"))?;
    }
    let score = match &a.score {
        Some(s) if s.is_empty() => String::new(),
        Some(s) => format!("{s}\n</abc>"),
        None => {
            let r = ctx.engine(ask(&format!("{chat}{plan}\n<abc>\n"), "", json!({"limit": 8192, "ids": [0, w.stops[0]], "stops": w.stops, "until": "</abc>", "tokenizer": w.file, "seed": a.seed, "sampling": how_score}))?).await?;
            let mut s = w.p.decode(&numbers(&r["tokens"]), false)?;
            // (the engine cuts by tokens: what stands behind the mark in the last one goes)
            match s.find("</abc>") {
                Some(i) => s.truncate(i + 6),
                None => s += "\n</abc>",
            }
            // the score's own head decides what the user did not
            for (k, v) in of_score(&s) {
                if !a.given.iter().any(|g| g.0 == k) && said(&plan, k)? != v {
                    plan = replaced(&plan, k, &v)?;
                }
            }
            s
        }
    };
    let mut kept = KEPT.lock().unwrap();
    kept.insert(0, (key, (plan.clone(), score.clone())));
    kept.truncate(16);
    Ok((plan, score))
}

/// What the planner reads before the music tokens.
fn before(caption: &str, lyrics: &str, plan: &str, score: &str) -> String {
    let score_ = if score.is_empty() { "\n\n".to_owned() } else { format!("\n<abc>\n{score}\n\n") };
    chat(&user(caption, lyrics), !score.is_empty()) + plan + &score_
}

/// A recording in the engine's file, two values a sample, times `gain`.
async fn put(ctx: &Ctx<'_>, p: &Arc<crate::music::Planes>, gain: f32) -> Result<PathBuf> {
    let (to, p) = (ctx.file("song-in.f32"), p.clone());
    tokio::task::spawn_blocking(move || -> Result<PathBuf> {
        std::fs::write(&to, p[0].iter().zip(&p[1]).flat_map(|(a, b)| [(a * gain).to_le_bytes(), (b * gain).to_le_bytes()].concat()).collect::<Vec<u8>>())?;
        Ok(to)
    })
    .await?
}

/// The latent of a recording, at its own level or (`heard`) as loud as the ear wants it.
async fn encode(ctx: &Ctx<'_>, base: &Value, e: &Ear, p: &Arc<crate::music::Planes>, heard: bool) -> Result<PathBuf> {
    let encoder = e.encoder.as_ref().ok_or_else(|| anyhow!("this sound was not made here. What reads other recordings is mcnameface/ACE-Music-v1-Flash-MS2-Latent-Encoder (ms2_latent_encoder.safetensors), in the {} folder", crate::music::KIND))?;
    let power = p.iter().flatten().map(|v| f64::from(*v) * f64::from(*v)).sum::<f64>() / (2 * p[0].len()) as f64;
    let gain = if heard && power.sqrt() > 1e-5 { LEVEL / power.sqrt() } else { 1.0 };
    let (sound, to) = (put(ctx, p, gain as f32).await?, ctx.file("song-in.latent"));
    let mut c = base.clone();
    (c["op"], c["encoder"], c["sound"], c["latent"]) = (json!("encode"), json!(encoder), json!(sound), json!(to));
    ctx.engine(c).await?;
    let _ = tokio::fs::remove_file(sound).await;
    Ok(to)
}

/// The music tokens of a recording (audio_tokenizer.py), told what is known of it.
async fn listen(ctx: &Ctx<'_>, base: &Value, w: &Words, e: &Ear, p: &Arc<crate::music::Planes>, caption: &str, lyrics: &str) -> Result<Vec<u32>> {
    let (lora, projector) = e.codes.as_ref().ok_or_else(|| anyhow!("this sound was not made here. The music tokens of other recordings are read by HoppouAI/ACE-Music-v1-Flash-LM-Audio-Tokenizer (its lora and its projector), in the {} folder", crate::music::KIND))?;
    let latent = encode(ctx, base, e, p, true).await?;
    let mut parts: Vec<String> = Vec::new();
    for (name, text) in [("Caption", caption.trim()), ("Lyric", lyrics.trim())] {
        if !text.is_empty() {
            parts.push(format!("# {name}\n{text}\n"));
        }
    }
    let head = format!("<|im_start|>system\n# Instruction\nGenerate audio semantic tokens based on the given conditions:<|im_end|>\n<|im_start|>user\n{}{}# Audio\n", parts.join("\n"), if parts.is_empty() { "" } else { "\n" });
    let mut c = base.clone();
    c.as_object_mut().unwrap().extend(json!({"op": "listen", "listener": {"lora": lora, "projector": projector}, "latent": latent, "tokens": w.p.encode(&head)?, "tail": w.p.encode("<|im_end|>\n<|im_start|>assistant\n\n")?, "first": w.first, "codes": 32768}).as_object().cloned().unwrap());
    // (it has two rounds and 16 bits whatever the songs are made with)
    c.as_object_mut().unwrap().remove("loops");
    let r = ctx.engine(c).await?;
    let _ = tokio::fs::remove_file(latent).await;
    Ok(numbers(&r["tokens"]))
}

/// A number within its bounds (not given, or 0: `def`).
fn number(ins: &Inputs<'_>, key: &str, def: f64, lo: f64, hi: f64) -> Result<f64> {
    let v = ins.f(key).filter(|v| *v != 0.0).unwrap_or(def);
    if !(lo..=hi).contains(&v) {
        bail!("{key} lies between {lo} and {hi}");
    }
    Ok(v)
}

/// How a stage is drawn (options.py SAMPLING_DEFAULTS, SAMPLING_RANGES).
fn sampling(ins: &Inputs<'_>, p: &str, d: (f64, f64, f64, f64, u32)) -> Result<Value> {
    let k = |s: &str| format!("{p}{s}");
    Ok(json!({"temperature": number(ins, &k("temperature"), d.0, 0.05, 2.0)?, "top_k": number(ins, &k("top_k"), d.1, 1.0, 1000.0)? as u32, "top_p": number(ins, &k("top_p"), d.2, 0.01, 1.0)?, "penalty": number(ins, &k("repetition"), d.3, 1.0, 2.0)?, "window": d.4}))
}

/// A key as the plan has them, "B♭ major": "c# min", "Am", "Bb" are read too.
fn key(s: &str) -> Result<String> {
    let t = s.trim();
    let mut c = t.chars();
    let Some(note) = c.next().map(|c| c.to_ascii_uppercase()) else { return Ok(String::new()) };
    let bad = || anyhow!("{t:?} is not a key: write one as \"C major\" or \"F# minor\"");
    let rest = c.as_str();
    let (sign, rest) = match rest.chars().next() {
        Some('#' | '♯') => ("#", rest.trim_start_matches(['#', '♯'])),
        Some('b' | '♭') => ("♭", &rest[rest.chars().next().map_or(0, char::len_utf8)..]),
        _ => ("", rest),
    };
    let mode = match (rest.trim(), rest.trim().to_lowercase().as_str()) {
        ("" | "M", _) | (_, "major" | "maj") => "major",
        ("m", _) | (_, "minor" | "min") => "minor",
        _ => return Err(bad()),
    };
    if !('A'..='G').contains(&note) {
        return Err(bad());
    }
    Ok(format!("{note}{sign} {mode}"))
}

/// What of the user's stands in the plan as it is given.
fn given(ins: &Inputs<'_>, seconds: Option<f64>) -> Result<Vec<(&'static str, String)>> {
    let bpm = ins.f("bpm").unwrap_or(0.0);
    if bpm != 0.0 && !(20.0..=300.0).contains(&bpm) {
        bail!("bpm lies between 20 and 300");
    }
    let language = ins.str_("language").trim().to_lowercase();
    let language = if matches!(language.as_str(), "auto" | "unknown") { String::new() } else { language };
    if !language.is_empty() && !languages().contains(&language.as_str()) {
        bail!("ACE-Music V1 Flash does not sing in {language:?}; it knows: {}", languages().join(", "));
    }
    let meter = match ins.str_("meter").trim() {
        "" | "0" | "0.0" => String::new(),
        m => m.split('/').next().filter(|n| n.parse::<u32>().is_ok_and(|n| (1..=16).contains(&n))).ok_or_else(|| anyhow!("{m:?} is no time signature: write one as 4/4"))?.to_owned(),
    };
    // (in YAML "no" is a word of its own; the makers' list has Norwegian as nb)
    let all = [("bpm", if bpm > 0.0 { format!("{bpm}") } else { String::new() }), ("duration", seconds.map(|s| format!("{s}")).unwrap_or_default()), ("keyscale", key(&ins.str_("key"))?), ("language", if language == "no" { "nb".into() } else { language }), ("timesignature", meter)];
    Ok(all.into_iter().filter(|g| !g.1.is_empty()).collect())
}

/// Songs, or (score_only) their scores alone: [0] the sounds, [1] the scores, [2] the plans.
pub async fn make(ctx: &Ctx<'_>, ins: &Inputs<'_>, m: &Arc<MusicModel>, model: &Path, score_only: bool) -> Result<Vec<Vec<Item>>> {
    let mut prec = korat_pictures::precision::Precision::default();
    prec.dit = Default::default();
    if let Some(over) = crate::graph::nested_precision(&[&m.precision]) {
        prec.overlay(&over)?;
    }
    prec.check()?;
    // ---- what is asked for
    for k in ["negative", "tracks", "hum", "reference"] {
        if ins.wired(k) || !matches!(ins.str_(k).trim(), "" | "0" | "0.0") {
            bail!("ACE-Music V1 Flash takes no {k}");
        }
    }
    if ["guidance", "lyrics_guidance"].iter().any(|k| ins.f(k).is_some_and(|g| g != 0.0 && g != 1.0)) {
        bail!("ACE-Music V1 Flash was distilled: it has no guidance");
    }
    let task = match ins.str_("task").as_str() {
        "" | "text" | "text2music" => "text",
        "cover" => "cover",
        "continue" if !score_only => "continue",
        "render" if !score_only => "render",
        t => bail!("ACE-Music V1 Flash has no task {t:?}: text, cover, continue, render"),
    };
    let (mut texts, mut lyrics, mut scores) = (ins.texts("text"), ins.texts("lyrics"), ins.texts("score"));
    let source = ins.list("source").first().cloned();
    if (task != "text") != source.is_some() {
        bail!("{}", if source.is_some() { "a source sound goes with a task: cover, continue or render" } else { "the task takes a source sound" });
    }
    let blank = |l: &[String]| l.iter().all(|t| t.trim().is_empty());
    let written = match ins.str_("mode").as_str() { "" | "auto" | "full" | "melody" => true, "off" => false, m => bail!("unknown mode {m:?}: full or off") };
    if task == "cover" {
        if !blank(&scores) {
            bail!("a cover's score is the one heard in its source: give a score without the task cover");
        }
        scores = vec![song::hear_score(ctx, source.as_ref().unwrap(), true, None).await?.write()?];
    }
    let sings_score = !blank(&scores);
    if (sings_score || score_only) && !written {
        bail!("a score needs the mode full");
    }
    let mut lists: Vec<String> = Vec::new();
    for s in &scores {
        let s = s.replace("\r\n", "\n");
        lists.push(if s.trim().is_empty() { String::new() } else { whole_bars(&(s.trim().to_owned() + "\n")).ok_or_else(|| anyhow!("the score needs a line K: with its key and at least one whole bar"))?.to_owned() });
    }
    let seconds = ins.f("seconds").filter(|s| *s > 0.0);
    if seconds.is_some_and(|s| !(1.0..=MOST).contains(&s)) {
        bail!("a song of ACE-Music V1 Flash has 1 to {MOST} seconds");
    }
    // the makers' last step before a song is saved: one loudness for all; the first sound after 10 s of music in place of 31 (it goes over into the next window in 2 s, not 10)
    let (master, sooner) = (ins.b("master", true), ins.b("sooner", false));
    let takes = number(ins, "takes", 1.0, 1.0, crate::music::MOST_TAKES as f64)? as u64;
    let solver = match ins.str_("solver").as_str() { "" | "auto" => "midpoint".to_owned(), s @ ("midpoint" | "euler" | "ab3") => s.to_owned(), s => bail!("unknown solver {s:?}: midpoint, euler or ab3") };
    let steps = number(ins, "steps", if solver == "ab3" { 15.0 } else { 16.0 }, 1.0, 100.0)? as u64;
    let rounds = number(ins, "rounds", 2.0, 1.0, 3.0)? as u64;
    let seed = ins.lit("seed").and_then(Value::as_u64).unwrap_or_else(|| ins.f("seed").unwrap_or(0.0).max(0.0) as u64);
    let given = given(ins, seconds)?;
    let (how_score, how) = (sampling(ins, "score_", (0.7, 30.0, 0.9, 1.005, 100))?, sampling(ins, "", (1.0, 100.0, 0.95, 1.2, 50))?);
    // ---- files
    let (app, model2, by, dirs, data) = (ctx.app.clone(), model.to_owned(), model.to_owned(), ctx.app.inst().dirs(), ctx.app.inst().data_path().join("music"));
    let (f, w, e) = tokio::task::spawn_blocking(move || -> Result<(Files, Words, Ear)> {
        let f = files(&dirs, &model2)?;
        let w = words(&app, &f, &data)?;
        Ok((f, w, ear(&dirs, &by)))
    })
    .await??;
    let mut flash = json!({"lm": f.lm, "dit": f.dit, "decoder": f.decoder});
    if let Some(d) = f.drafter.as_ref().filter(|_| ins.b("drafter", false)) {
        flash["drafter"] = json!(d);
    }
    for (p, s) in &m.loras {
        let part = match models::classify(p) { i if i.family != FAMILY => bail!("LoRA {} is not for ACE-Music V1 Flash", crate::instance::file_name(p)), i => i.kind };
        let list = if part == "dit" { "dit_loras" } else { "lm_loras" };
        if flash[list].is_null() {
            flash[list] = json!([]);
        }
        flash[list].as_array_mut().unwrap().push(json!({"path": p, "strength": s}));
    }
    // ("auto": as the files are stored)
    let mut precision = serde_json::Map::new();
    for (k, p) in [("lm", &prec.planner), ("dit", &prec.dit)] {
        if p.w != "auto" || !p.rounding.is_empty() {
            precision.insert(k.into(), p.json());
        }
    }
    let base = json!({"cmd": "music", "flash": flash, "precision": precision, "loops": rounds});
    // ---- the song it goes on from, or sings anew
    let mut old: Option<(Known, Arc<crate::music::Planes>)> = None;
    if let (Some(it), "continue" | "render") = (&source, task) {
        let p = Arc::new(crate::music::stereo(ctx, it, "the source sound", MOST as usize, 48_000, false).await?);
        if p[0].len() < 2 * SAMPLES || p.iter().flatten().all(|v| v.abs() < 1e-6) {
            bail!("nothing is to be heard in the source sound");
        }
        let mut k = match known(&song::read_key(&p[0])) {
            Some(k) => k,
            None => {
                let (caption, words) = (at(&texts, 0).unwrap_or_default(), at(&lyrics, 0).unwrap_or_default());
                if caption.trim().is_empty() {
                    bail!("describe the source sound: it was not made here, and what it is like guides the new one");
                }
                let tokens = listen(ctx, &base, &w, &e, &p, &caption, &words).await?;
                Known { tokens, gain: 1.0, ..Known::default() }
            }
        };
        if task == "continue" && !crate::packed::is_file(&k.latent) {
            k.latent = encode(ctx, &base, &e, &p, false).await?;
        }
        if blank(&texts) {
            texts = vec![k.caption.clone()];
        }
        if blank(&lyrics) {
            lyrics = vec![k.lyrics.clone()];
        }
        old = Some((k, p));
    }
    let n = texts.len().max(lyrics.len()).max(lists.len()).max(1);
    let mut out = vec![vec![], vec![], vec![]];
    for k in 0..n {
        let (caption, lyrics) = (at(&texts, k).unwrap_or_default().trim().to_owned(), at(&lyrics, k).unwrap_or_default().trim().to_owned());
        if caption.is_empty() {
            bail!("ACE-Music V1 Flash wants a description of the song: its style, instruments, voice, mood");
        }
        if caption.chars().count() + lyrics.chars().count() > LETTERS {
            bail!("the description and the words of a song have {LETTERS} letters at the most together");
        }
        let score = at(&lists, k).filter(|s| !s.is_empty()).or_else(|| if written { None } else { Some(String::new()) });
        for t in 0..takes {
            ctx.cancelled()?;
            let seed = seed.wrapping_add(t);
            // what stands before the music tokens; those there are; the frames in all
            let (plan_, score_, limit) = match &old {
                None => {
                    let mut a = Asked { caption: caption.clone(), lyrics: lyrics.clone(), given: given.clone(), seconds, score: score.clone(), seed };
                    // (a given score says its tempo, key and metre where the user does not)
                    for g in of_score(score.as_deref().unwrap_or("")) {
                        if !a.given.iter().any(|x| x.0 == g.0) {
                            a.given.push(g);
                        }
                    }
                    ctx.event(json!({"event": "stage", "stage": "planner"}));
                    let (p, s) = plan(ctx, &base, &w, &a, &how_score).await?;
                    (p, s, (seconds.unwrap_or(MOST) * RATE) as u64)
                }
                Some((o, _)) => {
                    let whole = o.tokens.len() as f64 / RATE;
                    let from = ins.f("start").filter(|s| *s > 0.0 && task == "continue").unwrap_or(whole).min(whole);
                    let end = if task == "render" { whole } else { ins.f("more").filter(|m| *m > 0.0).map(|m| from + m).or(seconds).unwrap_or(0.0).min(MOST) };
                    if task == "continue" && end > 0.0 && end <= from {
                        bail!("the source sound up to where it goes on is {from:.1} s long: ask for more seconds in all");
                    }
                    // (left to the model: at least another half minute in its plan)
                    let told = if end > 0.0 { end } else { (from + LEAST).max(said(&o.plan, "duration").ok().and_then(|d| d.parse().ok()).unwrap_or(0.0)).min(MOST) };
                    let mut p = if o.plan.is_empty() { described(&caption, &lyrics, told) } else { o.plan.clone() };
                    if !o.plan.is_empty() && task == "continue" {
                        p = replaced(&p, "duration", &format!("{}", told.round()))?;
                    }
                    if !o.plan.is_empty() && caption != o.caption {
                        p = replaced(&p, "caption", yaml::scalar(&caption.split_whitespace().collect::<Vec<_>>().join(" "), 8).trim_start())?;
                    }
                    (p, o.score.clone(), (if end > 0.0 { end } else { MOST } * RATE) as u64)
                }
            };
            let bare = score_.trim_end_matches("</abc>").trim().to_owned();
            if score_only {
                out[0].push(Item::Text(bare.into()));
                continue;
            }
            let length = match (&old, seconds) { (None, Some(s)) => s, (None, None) => said(&plan_, "duration")?.parse::<f64>().unwrap_or(LEAST).clamp(LEAST, MOST), (Some(_), _) => said(&plan_, "duration")?.parse::<f64>().unwrap_or(limit as f64 / RATE) };
            let (about, sing) = told(&plan_, &caption, &lyrics, length)?;
            let (file, latent) = (ctx.file("song.f32"), ctx.file("song.latent"));
            let mut c = base.clone();
            c.as_object_mut().unwrap().extend(json!({
                "op": "song", "tokens": w.p.encode(&before(&caption, &lyrics, &plan_, &score_))?, "first": w.first, "codes": 32768, "stops": w.stops, "limit": limit, "sampling": how, "seed": seed.wrapping_add(1), "noise_seed": seed,
                "prompt": w.dit.encode(&about)?, "lyrics": w.dit.encode(&sing)?, "solver": solver, "steps": steps, "streaming": true, "output": file, "latent": latent, "first_window": if sooner { 256 } else { 768 }, "hold": if sooner { 48 } else { 256 },
            }).as_object().cloned().unwrap_or_default());
            if let Some((o, p)) = &old {
                if task == "render" {
                    c["music"] = json!(o.tokens);
                } else {
                    let whole = o.tokens.len().min(p[0].len() / SAMPLES);
                    let k = ins.f("start").filter(|s| *s > 0.0).map_or(whole, |s| ((s * RATE) as usize).min(whole)) / 2 * 2;
                    if k < 2 {
                        bail!("the source sound is too short to go on from");
                    }
                    c["from"] = json!({"tokens": o.tokens[..k], "latent": o.latent, "sound": put(ctx, p, 1.0 / o.gain).await?});  // (as the decoder made it: the whole gets one gain)
                }
            }
            let done = if n == 1 && takes == 1 && ins.f("stream").is_some_and(|s| s > 0.0) {
                (c["stream"], c["channels"]) = (json!(1), json!(2));
                let sent = Mutex::new(0usize);
                ctx.engine_heard(c, Some(&|x: &[f32], _, _| {
                    let mut at = sent.lock().unwrap();
                    ctx.sound_of(x, *at, 48_000, 2);
                    *at += x.len() / 2;
                })).await?
            } else {
                ctx.engine(c).await?
            };
            let (frames, rate) = (done["samples"].as_u64().unwrap_or(0) as usize, done["sample_rate"].as_u64().unwrap_or(48_000) as u32);
            let (wav, name, gain) = tokio::task::spawn_blocking(move || -> Result<(Vec<u8>, String, f32)> {
                let raw = std::fs::read(&file).context("the engine's sound cannot be read")?;
                let _ = std::fs::remove_file(&file);
                let x = pcm::floats(&raw);
                if frames == 0 || x.len() != frames * 2 {
                    bail!("the engine gave {} samples, not {frames} of 2 channels", x.len());
                }
                let (x, gain) = if master { crate::loudness::master(x)? } else { (x, 1.0) };
                let bits = pcm::s16(&x);
                Ok((pcm::wav_of(&x, rate, 2), song::sound_key(bits.chunks_exact(4).map(|b| i16::from_le_bytes([b[0], b[1]]))), gain))
            })
            .await??;
            let own = Known { caption: caption.clone(), lyrics: lyrics.clone(), plan: plan_.clone(), score: score_.clone(), tokens: numbers(&done["tokens"]), latent, gain };
            tokio::task::spawn_blocking(move || keep(&name, &own)).await?;
            let number = |k: &str| said(&plan_, k).unwrap_or_default();
            let params = json!({"text": caption, "song": {"caption": number("caption"), "lyrics": lyrics, "score": bare, "bpm": number("bpm"), "key": number("keyscale"), "time_signature": number("timesignature"), "language": number("language"), "ended": done["why"] == "stop"},
                "audio": true, "seconds": frames as f64 / f64::from(rate), "sample_rate": rate, "channels": 2, "seed": seed, "timings": done["timings"]});
            out[0].push(Item::File(Arc::new(Output { bytes: wav, mime: "audio/wav", width: 0, height: 0, seed, params, timings: json!({}) })));
            out[1].push(Item::Text(bare.into()));
            out[2].push(Item::Text(plan_.replace("<think>\n", "").replace("</think>", "").trim().into()));
        }
    }
    if score_only {
        out.truncate(1);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const PLAN: &str = "<think>\nbpm: 120\ncaption: 'A bright song: it''s fast'\nduration: 95\nkeyscale: B♭ major\nlanguage: en\ntimesignature: 4\n</think>";

    #[test]
    fn a_plan_is_read_as_yaml() {
        assert_eq!(said(PLAN, "caption").unwrap(), "A bright song: it's fast");
        assert_eq!(said(PLAN, "timesignature").unwrap(), "4");
        assert_eq!(said(PLAN, "nothing").unwrap(), "");
        let long = "<think>\nbpm: 90\ncaption: A slow piece for piano that goes on\n  over two lines\nduration: 40\nlanguage: N/A\n</think>";
        assert_eq!(said(long, "caption").unwrap(), "A slow piece for piano that goes on over two lines");
        assert_eq!(said(long, "language").unwrap(), "");
        assert_eq!(said("<think>\ncaption: \"a\\u266d \\\"b\\\"\"\n</think>", "caption").unwrap(), "a♭ \"b\"");
        let twice = "<think>\nbpm: 1\nbpm: 2\n</think>";
        assert_eq!(said(twice, "bpm").unwrap(), "2");
        assert!(replaced(twice, "bpm", "3").is_err());
        for bad in ["<think>\nno field here\n</think>", "<think>\ncaption: a: b\n</think>", "<think>\n</think>", "<think>\ncaption: 'open\n</think>"] {
            assert!(said(bad, "caption").is_err(), "{bad}");
        }
    }

    #[test]
    fn what_was_given_is_written_into_the_plan() {
        let g = |l: &[(&'static str, &str)]| l.iter().map(|(k, v)| (*k, v.to_string())).collect::<Vec<_>>();
        assert_eq!(as_given(PLAN, &g(&[("bpm", "120"), ("duration", "95")])), None);
        assert_eq!(as_given(PLAN, &g(&[("duration", "60")])).unwrap(), "<think>\nbpm: 120\ncaption: 'A bright song: it''s fast'\nduration: 60\n");
        // a field that is not there goes before the first one behind it
        let less = "<think>\nbpm: 90\ncaption: x\ntimesignature: 3\n</think>";
        assert_eq!(as_given(less, &g(&[("keyscale", "C major")])).unwrap(), "<think>\nbpm: 90\ncaption: x\nkeyscale: C major\n");
        assert_eq!(as_given("<think>\nbpm: 90\n</think>", &g(&[("language", "en")])).unwrap(), "<think>\nbpm: 90\nlanguage: en\n");
        assert_eq!(replaced(PLAN, "duration", "600").unwrap(), PLAN.replace("95", "600"));
        assert_eq!(replaced("<think>\nbpm: 90\n</think>", "keyscale", "A minor").unwrap(), "<think>\nbpm: 90\nkeyscale: A minor\n</think>");
    }

    #[test]
    fn a_score_says_its_key_metre_and_tempo() {
        let s = of_score("X:1\nM:3/4\nQ:1/8=180\nK:Bbm\nabc|\n");
        assert_eq!(s, [("keyscale", "B♭ minor".to_owned()), ("timesignature", "3".to_owned()), ("bpm", "90".to_owned())]);
        assert_eq!(of_score("Q:60\nK:D\n"), [("keyscale", "D major".to_owned()), ("bpm", "60".to_owned())]);
        assert_eq!(of_score("K:Dmix\nM:C\n"), []);
    }

    #[test]
    fn a_given_score_ends_with_its_last_bar() {
        let head = "X:1\nM:4/4\nK:C\n";
        for (body, want) in [("abc|def|ga", Some("abc|def|")), ("abc|def||\n", Some("abc|def||")), ("|: abc :|\n% x | y\nV:1\ngg", Some("|: abc :|")), ("\"A|m\"c", None), ("| | |", None), ("abc", None), ("w: la | la\nz4|", Some("w: la | la\nz4|"))] {
            assert_eq!(whole_bars(&format!("{head}{body}")).map(str::to_owned), want.map(|w| format!("{head}{w}")), "{body}");
        }
        assert_eq!(whole_bars("abc|def|"), None);
    }

    #[test]
    fn a_stranger_gets_a_plan_of_what_is_known() {
        let p = described("Slow: a  piano", "la", 61.6);
        assert_eq!(p, "<think>\nbpm: N/A\ncaption: 'Slow: a piano'\nduration: 62\nkeyscale: N/A\nlanguage: en\ntimesignature: N/A\n</think>");
        assert_eq!((said(&p, "caption").unwrap(), said(&p, "bpm").unwrap()), ("Slow: a piano".into(), String::new()));
        assert_eq!((key("c# min").unwrap(), key("Bb").unwrap(), key("F♯ major").unwrap(), key("Am").unwrap()), ("C# minor".into(), "B♭ major".into(), "F# major".into(), "A minor".into()));
        assert!(key("H major").is_err() && key("C dorian").is_err());
    }

    #[test]
    fn its_files_are_known_by_their_names() {
        let r = |k: &[&str], s: &[u64]| recognise(k, &|_| s.to_vec());
        for p in ["model.", "model.diffusion_model."] {
            let k = [format!("{p}flow_head.weight"), format!("{p}vocal_ref_encoder.null_token")];
            assert_eq!(r(&[&k[0], &k[1]], &[]), Some(("music", FAMILY, "")));
        }
        assert_eq!(r(&["model.transformer.layers.0.linear_attn.out_proj.lora_down.weight"], &[]), Some(("lora", FAMILY, "dit")));
        assert_eq!(r(&["base_model.model.model.layers.0.linear_attn.in_proj_qkv.lora_A.weight"], &[16, 2048]), Some(("lora", FAMILY, "planner")));
        assert_eq!(r(&["base_model.model.model.layers.0.linear_attn.in_proj_qkv.lora_A.weight"], &[16, 5120]), None);
        assert_eq!(r(&["0/linear_attn/in_proj_qkv/A", "0/linear_attn/in_proj_qkv/B"], &[]), Some(("music_ear", FAMILY, "codes")));
        assert_eq!(r(&["mean", "std", "slot", "net.0.weight", "net.2.weight", "net.4.weight"], &[2048, 128]), Some(("music_ear", FAMILY, "projector")));
    }

    #[test]
    fn texts_as_the_makers_have_them() {
        assert_eq!(user(" Piano ", ""), "# Caption\nPiano\n\n# Lyric\n[Instrumental]\n");
        assert_eq!(user("x", "[Verse]\n[Chorus]"), "# Caption\nx\n\n# Lyric\n[Instrumental]\n");
        assert_eq!(user("x", "[Verse]\r\n  Hello \r\n"), "# Caption\nx\n\n# Lyric\n[Verse]\nHello\n");
        assert!(chat("u\n", true).contains("use_abc: true<|im_end|>\n<|im_start|>assistant\n"));
        assert_eq!((sung("", "[Verse]"), sung("ja, en", "la"), sung("unknown", "你好"), sung("", "la la")), ("zxx".into(), "ja".into(), "zh".into(), "en".into()));
        let (a, b) = told(PLAN, "c", "la", 94.2).unwrap();
        assert_eq!(a, "# Instruction\nGenerate audio semantic tokens based on the given conditions:\n\n# Caption\nA bright song: it's fast\n\n# Metas\n- bpm: 120\n- timesignature: 4\n- keyscale: B♭ major\n- duration: 95 seconds\n<|endoftext|>\n");
        assert_eq!(b, "# Languages\nen\n\n# Lyric\nla<|endoftext|>\n");
    }

    /// Optional reference data in KORAT_FLASH_REF.
    #[test]
    fn plans_as_the_makers_functions_take_them() {
        let Some(p) = std::env::var_os("KORAT_FLASH_REF") else { return };
        let v: Value = serde_json::from_slice(&std::fs::read(p).unwrap()).unwrap();
        let mut n = 0;
        for c in v["plans"].as_array().unwrap() {
            let plan = c["plan"].as_str().unwrap();
            let given: Vec<(&'static str, String)> = c["given"].as_object().unwrap().iter().map(|(k, v)| (*FIELDS.iter().find(|f| *f == k).unwrap(), v.as_str().unwrap().to_owned())).collect();
            assert_eq!(as_given(plan, &given).as_deref(), c["prefix"].as_str(), "{plan} {given:?}");
            for k in FIELDS {
                match c["read"][k].as_str() {
                    Some(want) => assert_eq!(said(plan, k).unwrap(), want, "{k} of {plan}"),
                    None if c["read"].is_null() => assert!(FIELDS.iter().any(|k| said(plan, k).is_err()), "{plan} was read"),
                    None => assert_eq!(said(plan, k).unwrap(), "", "{k} of {plan}"),
                }
            }
            if let Some(want) = c["shorter"].as_str() {
                assert_eq!(replaced(plan, "duration", "600").unwrap(), want);
            }
            n += 1;
        }
        for c in v["scores"].as_array().unwrap() {
            let got: serde_json::Map<String, Value> = of_score(c["abc"].as_str().unwrap()).into_iter().map(|(k, v)| (k.into(), json!(v))).collect();
            assert_eq!(Value::Object(got), c["metas"], "{}", c["abc"]);
        }
        for c in v["described"].as_array().unwrap() {
            assert_eq!(described(c["caption"].as_str().unwrap(), "[x]", 61.0), c["plan"].as_str().unwrap());
        }
        for c in v["bars"].as_array().unwrap() {
            assert_eq!(whole_bars(c["text"].as_str().unwrap()).unwrap_or(""), c["whole"].as_str().unwrap(), "{}", c["text"]);
        }
        for c in v["users"].as_array().unwrap() {
            assert_eq!(chat(&user(c["caption"].as_str().unwrap(), c["lyrics"].as_str().unwrap()), true), c["chat"].as_str().unwrap());
        }
        assert!(n > 100);
    }
}
