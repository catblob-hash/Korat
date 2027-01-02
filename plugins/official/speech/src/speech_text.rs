//! What OmniVoice's own code does with the words before its network sees them (k2-fsa/OmniVoice, omnivoice/models/omnivoice.py and
//! utils/{text,duration,voice_design,lang_map}.py, Apache-2.0): how text is joined and cut, how long it takes to say, which
//! languages and voice attributes there are, and the tokens. Texts are counted in code points, as Python counts them.
//! (Its optional rewriting of numbers into words, off by default there, is a library of its own and not here.)

use crate::prompt::Prompter;
use anyhow::{anyhow, bail, Result};
use std::sync::LazyLock;

/// Python's str.isspace, and its regular expressions' \s.
fn space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

fn strip(s: &str) -> &str {
    s.trim_matches(space)
}

fn chinese(c: char) -> bool {
    ('\u{4e00}'..='\u{9fff}').contains(&c)
}

// ------------------------------------------------------------------ languages

static LANGS: LazyLock<Vec<(&str, &str)>> = LazyLock::new(|| include_str!("speech_langs.tsv").lines().filter_map(|l| l.split_once('\t')).collect());

/// The languages the model was taught: (its id, name).
pub fn languages() -> &'static [(&'static str, &'static str)] {
    &LANGS
}

/// A language by its id or its name, as the model is told it ("", "none", "auto": not told).
pub fn language(s: &str) -> Result<Option<&'static str>> {
    let s = strip(s);
    if s.is_empty() || s.eq_ignore_ascii_case("none") || s.eq_ignore_ascii_case("auto") {
        return Ok(None);
    }
    let low = s.to_lowercase();
    LANGS
        .iter()
        .find(|(id, _)| *id == s)
        .or_else(|| LANGS.iter().find(|(_, name)| name.to_lowercase() == low))
        .or_else(|| LANGS.iter().find(|(id, _)| *id == low))
        .map(|l| Some(l.0))
        .ok_or_else(|| anyhow!("OmniVoice does not know the language {s:?}: give its code (en, zh, ja ...) or its English name"))
}

// ------------------------------------------------------------------ a voice in words

/// The attributes, by kind: of each kind at most one. (English, Chinese); an accent has no Chinese, a dialect no English.
const ATTRIBUTES: &[&[(&str, &str)]] = &[
    &[("male", "男"), ("female", "女")],
    &[("child", "儿童"), ("teenager", "少年"), ("young adult", "青年"), ("middle-aged", "中年"), ("elderly", "老年")],
    &[("very low pitch", "极低音调"), ("low pitch", "低音调"), ("moderate pitch", "中音调"), ("high pitch", "高音调"), ("very high pitch", "极高音调")],
    &[("whisper", "耳语")],
    &[
        ("american accent", ""),
        ("british accent", ""),
        ("australian accent", ""),
        ("chinese accent", ""),
        ("canadian accent", ""),
        ("indian accent", ""),
        ("korean accent", ""),
        ("portuguese accent", ""),
        ("russian accent", ""),
        ("japanese accent", ""),
    ],
    &[
        ("", "河南话"),
        ("", "陕西话"),
        ("", "四川话"),
        ("", "贵州话"),
        ("", "云南话"),
        ("", "桂林话"),
        ("", "济南话"),
        ("", "石家庄话"),
        ("", "甘肃话"),
        ("", "宁夏话"),
        ("", "青岛话"),
        ("", "东北话"),
    ],
];

/// The attributes of a voice in one language, checked: Chinese words where Chinese is spoken, else English ones; a dialect
/// makes them Chinese, an accent English. None: nothing said.
pub fn voice(s: &str, text: &str) -> Result<Option<String>> {
    let mut found: Vec<(usize, &(&str, &str))> = Vec::new();
    let mut unknown = Vec::new();
    for raw in s.split([',', '，']).map(strip).filter(|x| !x.is_empty()) {
        let low = raw.to_lowercase();
        match ATTRIBUTES.iter().enumerate().find_map(|(k, l)| Some((k, l.iter().find(|(e, z)| *e == low || *z == low)?))) {
            Some(a) => found.push(a),
            None => unknown.push(raw),
        }
    }
    if !unknown.is_empty() {
        let all: Vec<&str> = ATTRIBUTES.iter().flat_map(|l| l.iter().map(|(e, z)| if e.is_empty() { *z } else { *e })).collect();
        bail!("OmniVoice does not know the voice attribute {:?}; it knows: {}", unknown.join(", "), all.join(", "));
    }
    if found.is_empty() {
        return Ok(None);
    }
    let (accent, dialect) = (found.iter().any(|f| f.0 == 4), found.iter().any(|f| f.0 == 5));
    if accent && dialect {
        bail!("a voice has an English accent or a Chinese dialect, not both");
    }
    let zh = dialect || (!accent && text.chars().any(chinese));
    let word = |f: &(usize, &(&'static str, &'static str))| if (zh && !f.1 .1.is_empty()) || f.1 .0.is_empty() { f.1 .1 } else { f.1 .0 };
    for (i, a) in found.iter().enumerate() {
        if let Some(b) = found[..i].iter().find(|b| b.0 == a.0) {
            // (the same one twice is one too many as well: officially a list's length counts)
            bail!("a voice has one attribute of a kind, not {:?} and {:?}", word(b), word(a));
        }
    }
    let words: Vec<&str> = found.iter().map(word).collect();
    let sep = if words.iter().any(|w| w.chars().any(chinese)) { "，" } else { ", " };
    Ok(Some(words.join(sep)))
}

// ------------------------------------------------------------------ how long a text takes

/// (last code point, how long one of its letters takes against a Latin one)
const SCRIPTS: &[(u32, f64)] = &{
    const CJK: f64 = 3.0;
    const HANGUL: f64 = 2.5;
    const KANA: f64 = 2.2;
    const ETHIOPIC: f64 = 3.0;
    const YI: f64 = 3.0;
    const INDIC: f64 = 1.8;
    const THAI_LAO: f64 = 1.5;
    const KHMER_MYANMAR: f64 = 1.8;
    const ARABIC: f64 = 1.5;
    const HEBREW: f64 = 1.5;
    const LATIN: f64 = 1.0;
    const CYRILLIC: f64 = 1.0;
    const GREEK: f64 = 1.0;
    const ARMENIAN: f64 = 1.0;
    const GEORGIAN: f64 = 1.0;
    const OTHER: f64 = 1.0;
    [
        (0x02AF, LATIN),
        (0x03FF, GREEK),
        (0x052F, CYRILLIC),
        (0x058F, ARMENIAN),
        (0x05FF, HEBREW),
        (0x08FF, ARABIC),
        (0x0DFF, INDIC),
        (0x0EFF, THAI_LAO),
        (0x0FFF, INDIC),
        (0x109F, KHMER_MYANMAR),
        (0x10FF, GEORGIAN),
        (0x11FF, HANGUL),
        (0x139F, ETHIOPIC),
        (0x177F, OTHER),
        (0x17FF, KHMER_MYANMAR),
        (0x18FF, OTHER),
        (0x19DF, INDIC),
        (0x19FF, KHMER_MYANMAR),
        (0x1C7F, INDIC),
        (0x1C8F, CYRILLIC),
        (0x1CBF, GEORGIAN),
        (0x1CFF, INDIC),
        (0x1DBF, LATIN),
        (0x1DFF, OTHER),
        (0x1EFF, LATIN),
        (0x30FF, KANA),
        (0x312F, CJK),
        (0x318F, HANGUL),
        (0x9FFF, CJK),
        (0xA4CF, YI),
        (0xA63F, OTHER),
        (0xA69F, CYRILLIC),
        (0xA6FF, OTHER),
        (0xA7FF, LATIN),
        (0xA82F, INDIC),
        (0xA87F, OTHER),
        (0xA95F, INDIC),
        (0xA97F, HANGUL),
        (0xA9DF, INDIC),
        (0xA9FF, KHMER_MYANMAR),
        (0xAA5F, INDIC),
        (0xAA7F, KHMER_MYANMAR),
        (0xAAFF, INDIC),
        (0xAB2F, ETHIOPIC),
        (0xAB6F, LATIN),
        (0xABBF, OTHER),
        (0xABFF, INDIC),
        (0xD7AF, HANGUL),
        (0xFAFF, CJK),
        (0xFDFF, ARABIC),
        (0xFE6F, OTHER),
        (0xFEFF, ARABIC),
        (0xFFEF, LATIN),
    ]
};

/// How long a letter takes to say: 1 for a Latin one. Marks take nothing, whatever their script.
fn weight(c: char) -> f64 {
    static KINDS: LazyLock<[(onig::Regex, f64); 4]> = LazyLock::new(|| [(r"\p{M}", 0.0), (r"[\p{P}\p{S}]", 0.5), (r"\p{Z}", 0.2), (r"\p{N}", 3.5)].map(|(r, w)| (onig::Regex::new(r).expect("a class of letters"), w)));
    let n = c as u32;
    if c.is_ascii_alphabetic() {
        return 1.0;
    }
    if c == ' ' {
        return 0.2;
    }
    if n == 0x0640 {
        return 0.0; // (Arabic tatweel)
    }
    let mut b = [0u8; 4];
    let s: &str = c.encode_utf8(&mut b);
    if let Some((_, w)) = KINDS.iter().find(|(r, _)| r.is_match(s)) {
        return *w;
    }
    match SCRIPTS.get(SCRIPTS.partition_point(|r| r.0 < n)) {
        Some(r) => r.1,
        None if n > 0x20000 => 3.0,
        None => 1.0,
    }
}

fn weights(s: &str) -> f64 {
    s.chars().map(weight).sum()
}

/// Frames a text takes at the pace of a reference (its text and frames; none: an even pace), `speed` times as fast.
pub fn frames_for(text: &str, reference: Option<(&str, usize)>, speed: f64) -> usize {
    let (rt, rf) = reference.filter(|r| !r.0.is_empty()).unwrap_or(("Nice to meet you.", 25));
    let est = frames_of(weights(text), weights(rt), rf);
    ((if speed > 0.0 && speed != 1.0 { est / speed } else { est }) as usize).max(1)
}

fn frames_of(w: f64, rw: f64, rf: usize) -> f64 {
    let mut est = 0.0;
    if rf > 0 && rw > 0.0 {
        est = w / (rw / rf as f64);
        // (short ones get more time than their letters)
        if est < 50.0 {
            est = 50.0 * (est / 50.0).powf(1.0 / 3.0);
        }
    }
    est
}

#[cfg(test)]
pub fn frames_for_weight(w: f64, rw: f64, rf: usize) -> usize {
    (frames_of(w, rw, rf) as usize).max(1)
}

// ------------------------------------------------------------------ long texts, in pieces

const SPLIT: &str = ".,;:!?。，；：！？";
const CLOSING: &str = "\"'“”‘’）]》>」】";
const ABBREVIATIONS: &[&str] = &[
    "Mr.", "Mrs.", "Ms.", "Dr.", "Prof.", "Sr.", "Jr.", "Rev.", "Fr.", "Hon.", "Pres.", "Gov.", "Capt.", "Gen.", "Sen.", "Rep.", "Col.", "Maj.", "Lt.", "Cmdr.", "Sgt.", "Cpl.", "Co.", "Corp.", "Inc.",
    "Ltd.", "Est.", "Dept.", "St.", "Ave.", "Blvd.", "Rd.", "Mt.", "Ft.", "No.", "Jan.", "Feb.", "Mar.", "Apr.", "Aug.", "Sep.", "Sept.", "Oct.", "Nov.", "Dec.", "i.e.", "e.g.", "vs.", "Vs.", "Etc.",
    "approx.", "fig.", "def.",
];

/// A long text in pieces of at most `most` letters (a sentence longer than that stays whole), cut behind its punctuation;
/// pieces of fewer than `least` go to a neighbour.
pub fn pieces(text: &str, most: usize, least: usize) -> Vec<String> {
    let mut sentences: Vec<Vec<char>> = Vec::new();
    let mut now: Vec<char> = Vec::new();
    for c in text.chars() {
        if now.is_empty() && !sentences.is_empty() && (SPLIT.contains(c) || CLOSING.contains(c)) {
            sentences.last_mut().unwrap().push(c);
            continue;
        }
        now.push(c);
        if SPLIT.contains(c) {
            let short = c == '.' && {
                let s: String = now.iter().collect();
                s.split(space).rfind(|w| !w.is_empty()).is_some_and(|w| ABBREVIATIONS.contains(&w))
            };
            if !short {
                sentences.push(std::mem::take(&mut now));
            }
        }
    }
    if !now.is_empty() {
        sentences.push(now);
    }
    let mut merged: Vec<Vec<char>> = Vec::new();
    let mut now: Vec<char> = Vec::new();
    for s in sentences {
        if now.len() + s.len() <= most {
            now.extend(s);
        } else {
            if !now.is_empty() {
                merged.push(now);
            }
            now = s;
        }
    }
    if !now.is_empty() {
        merged.push(now);
    }
    let first_short = merged.first().is_some_and(|m| m.len() < least);
    let mut out: Vec<Vec<char>> = Vec::new();
    for (i, m) in merged.into_iter().enumerate() {
        match out.last_mut() {
            Some(last) if (i == 1 && first_short) || m.len() < least => last.extend(m),
            _ => out.push(m),
        }
    }
    out.iter().map(|m| strip(&m.iter().collect::<String>()).to_owned()).filter(|s| !s.is_empty()).collect()
}

/// A reference's words, ended with a full stop where they end without a mark.
pub fn ended(text: &str) -> String {
    let t = strip(text);
    match t.chars().last() {
        None => String::new(),
        Some(c) if ";:,.!?…)]}\"'“”‘’；：，。！？、）】".contains(c) => t.to_owned(),
        _ => format!("{t}{}", if t.chars().any(chinese) { "。" } else { "." }),
    }
}

// ------------------------------------------------------------------ tokens

/// A reference's words and the new ones as one line, without spaces next to Chinese characters.
fn joined(reference: Option<&str>, text: &str) -> String {
    let all = match reference.filter(|r| !r.is_empty()) {
        Some(r) => format!("{} {}", strip(r), strip(text)),
        None => strip(text).to_owned(),
    };
    let mut line: Vec<char> = Vec::with_capacity(all.len());
    for c in all.chars() {
        let c = match c {
            '\r' | '\n' => continue,
            '（' => '(',
            '）' => ')',
            '\t' => ' ',
            c => c,
        };
        if !(c == ' ' && line.last() == Some(&' ')) {
            line.push(c);
        }
    }
    let mut out = String::with_capacity(all.len());
    let mut i = 0;
    while i < line.len() {
        if !space(line[i]) {
            out.push(line[i]);
            i += 1;
            continue;
        }
        let end = line[i..].iter().position(|c| !space(*c)).map_or(line.len(), |n| i + n);
        if !(i > 0 && chinese(line[i - 1]) || end < line.len() && chinese(line[end])) {
            out.extend(&line[i..end]);
        }
        i = end;
    }
    out
}

/// Sounds that are no words: each is tokenised alone.
pub const SOUNDS: &[&str] = &[
    "laughter",
    "sigh",
    "confirmation-en",
    "question-en",
    "question-ah",
    "question-oh",
    "question-ei",
    "question-yi",
    "surprise-ah",
    "surprise-oh",
    "surprise-wa",
    "surprise-yo",
    "dissatisfaction-hnn",
];

/// A text cut around those sounds.
fn around_sounds(s: &str) -> Vec<&str> {
    let (mut out, mut from, mut at) = (Vec::new(), 0, 0);
    while let Some(i) = s[at..].find('[').map(|i| at + i) {
        let tag = s[i + 1..].find(']').map(|n| &s[i + 1..i + 1 + n]).filter(|t| SOUNDS.contains(t));
        match tag {
            Some(t) => {
                let end = i + t.len() + 2;
                out.extend([&s[from..i], &s[i..end]]);
                (from, at) = (end, end);
            }
            None => at = i + 1,
        }
    }
    out.push(&s[from..]);
    out.retain(|p| !p.is_empty());
    out
}

/// Everything in front of the sound: `reference`: the words of the reference; `cleaner`: its noise is not to be copied
/// (only where there is one).
pub fn tokens(p: &Prompter, text: &str, reference: Option<&str>, language: Option<&str>, voice: Option<&str>, cleaner: bool) -> Result<Vec<u32>> {
    let (lang, voice) = (language.unwrap_or("None"), voice.unwrap_or("None"));
    let mut ids = p.encode(&format!("{}<|lang_start|>{lang}<|lang_end|><|instruct_start|>{voice}<|instruct_end|>", if cleaner { "<|denoise|>" } else { "" }))?;
    for part in around_sounds(&format!("<|text_start|>{}<|text_end|>", joined(reference, text))) {
        ids.extend(p.encode(part)?);
    }
    Ok(ids)
}

/// The attributes a voice can have, by kind, in both languages.
pub fn attributes() -> serde_json::Value {
    let names = ["gender", "age", "pitch", "style", "accent", "dialect"];
    names.iter().zip(ATTRIBUTES).map(|(n, l)| ((*n).to_owned(), l.iter().map(|(e, z)| serde_json::json!({"en": e, "zh": z})).collect())).collect::<serde_json::Map<_, _>>().into()
}
