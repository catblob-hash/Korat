//! Text as tokens, as Hugging Face's `tokenizers` cuts it for the kinds of tokenizers speech and music models come with: byte-level BPE behind a regular expression (GPT-2, Qwen, Llama 3), and
//! BPE over letters with bytes to fall back on (Llama, MiniCPM, Gemma), and SentencePiece's unigram models (T5, umT5). What a file asks for beside that is refused, not passed over.

pub mod gguf;

use std::collections::HashMap;
use std::sync::Mutex;

use anyhow::{Context, Result, bail};
use fancy_regex::Regex;
use serde_json::Value;
use unicode_normalization::UnicodeNormalization;

mod ranks;
mod unigram;
use unigram::{Unigram, Written};

/// How Qwen2 cuts a text before its merges.
const QWEN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const GPT2: &str = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";

enum Normal { Nfc, Nfkc, Lower, Prepend(String), Replace(String, String), Swap(Regex, String), Strip { left: bool, right: bool }, Written(Written) }
#[derive(Clone, Copy, PartialEq)]
enum Prepend { Always, First, Never }
enum Cut { Regex(Regex), Only(Regex), Digits, Bytes { space: bool, cut: Option<Regex> }, Behind(String), Marked { mark: String, prepend: Prepend, split: bool } }
struct Added { text: String, id: u32, left: bool, right: bool, normal: bool }

pub struct Tokenizer {
    normal: Vec<Normal>,
    cuts: Vec<Cut>,
    /// tokens as the bytes they stand for (byte level), or as they are written
    vocab: HashMap<Box<[u8]>, u32>,
    merges: HashMap<(u32, u32), (u32, u32)>,
    /// of every byte: its token, and `<0xXX>`
    bytes: Vec<Option<u32>>,
    fallback: Vec<Option<u32>>,
    level: bool,
    unk: Option<u32>,
    fuse: bool,
    whole: bool,
    /// a unigram model in place of the merges
    unigram: Option<Unigram>,
    added: Vec<Added>,
    /// the bytes any of them begins with
    begins: [bool; 256],
    /// words that came before
    known: Mutex<HashMap<Box<[u8]>, Box<[u32]>>>,
}

/// Texts of a byte-level tokenizer's tokens ([`Tokenizer::back`]).
pub struct Back<'a>(Vec<&'a [u8]>);
impl Back<'_> {
    pub fn text(&self, ids: &[u32]) -> String { String::from_utf8_lossy(&ids.iter().filter_map(|i| self.0.get(*i as usize)).flat_map(|b| b.iter()).copied().collect::<Vec<u8>>()).into_owned() }
}

/// The letters GPT-2's byte level writes bytes with -> the bytes.
fn letters() -> HashMap<char, u8> {
    let printable = |b: u8| (33..=126).contains(&b) || (161..=172).contains(&b) || b >= 174;
    let mut next = 0x100;
    (0..=255u8).map(|b| (if printable(b) { char::from(b) } else { next += 1; char::from_u32(next - 1).unwrap_or(' ') }, b)).collect()
}
fn regex(p: &str) -> Result<Regex> { Regex::new(p).with_context(|| format!("the tokenizer's cut {p:?}")) }

fn normals(v: &Value, to: &mut Vec<Normal>) -> Result<()> {
    match v["type"].as_str() {
        None if v.is_null() => {}
        Some("Sequence") => for n in v["normalizers"].as_array().into_iter().flatten() { normals(n, to)?; },
        Some("NFC") => to.push(Normal::Nfc),
        Some("NFKC") => to.push(Normal::Nfkc),
        Some("Lowercase") => to.push(Normal::Lower),
        Some("Prepend") => to.push(Normal::Prepend(v["prepend"].as_str().unwrap_or("").into())),
        Some("Replace") if v["pattern"]["String"].is_string() => to.push(Normal::Replace(v["pattern"]["String"].as_str().unwrap_or("").into(), v["content"].as_str().unwrap_or("").into())),
        Some("Replace") if v["pattern"]["Regex"].is_string() => to.push(Normal::Swap(regex(v["pattern"]["Regex"].as_str().unwrap_or(""))?, v["content"].as_str().unwrap_or("").into())),
        Some("Strip") => to.push(Normal::Strip { left: v["strip_left"] == true, right: v["strip_right"] == true }),
        Some("Precompiled") => to.push(Normal::Written(Written::of(&unigram::unpacked(v["precompiled_charsmap"].as_str().unwrap_or("")).context("a tokenizer's character map")?)?)),
        t => bail!("a tokenizer that normalises by {t:?}"),
    }
    Ok(())
}
fn cuts(v: &Value, to: &mut Vec<Cut>) -> Result<()> {
    match v["type"].as_str() {
        None if v.is_null() => {}
        Some("Sequence") => for n in v["pretokenizers"].as_array().into_iter().flatten() { cuts(n, to)?; },
        Some("Split") if v["behavior"] == "Isolated" && v["invert"] != true => to.push(Cut::Regex(match (&v["pattern"]["Regex"], &v["pattern"]["String"]) {
            (Value::String(r), _) => regex(r)?,
            (_, Value::String(s)) => regex(&fancy_regex::escape(s))?,
            _ => bail!("a tokenizer without a pattern to cut by"),
        })),
        Some("Whitespace") => to.push(Cut::Only(regex(r"\w+|[^\w\s]+")?)),
        Some("Split") if v["behavior"] == "MergedWithPrevious" && v["invert"] != true && v["pattern"]["String"].as_str().is_some_and(|s| !s.is_empty()) => to.push(Cut::Behind(v["pattern"]["String"].as_str().unwrap_or("").into())),
        Some("Metaspace") => {
            let prepend = match v["prepend_scheme"].as_str() { Some("never") => Prepend::Never, Some("first") => Prepend::First, _ => if v["add_prefix_space"] == false { Prepend::Never } else { Prepend::Always } };
            to.push(Cut::Marked { mark: v["replacement"].as_str().unwrap_or("\u{2581}").into(), prepend, split: v["split"] != false });
        }
        Some("Digits") if v["individual_digits"] == true => to.push(Cut::Digits),
        Some("ByteLevel") => to.push(Cut::Bytes { space: v["add_prefix_space"] == true, cut: if v["use_regex"] != false { Some(regex(GPT2)?) } else { None } }),
        t => bail!("a tokenizer that cuts by {t:?}"),
    }
    Ok(())
}

impl Tokenizer {
    /// Of a tokenizer.json.
    pub fn read(json: &[u8]) -> Result<Tokenizer> { Tokenizer::of(&serde_json::from_slice(json).context("tokenizer.json")?) }

    /// Of a folder's older files: vocab.json, merges.txt and tokenizer_config.json (Qwen2's and GPT-2's), as transformers makes a fast one of them.
    pub fn older(vocab: &[u8], merges: &str, config: &[u8]) -> Result<Tokenizer> {
        let config: Value = serde_json::from_slice(config).context("tokenizer_config.json")?;
        let class = config["tokenizer_class"].as_str().unwrap_or("");
        let gpt2 = class.starts_with("GPT2Tokenizer");
        if !gpt2 && !class.starts_with("Qwen2Tokenizer") { bail!("a {class}, and no tokenizer.json"); }
        let added = config["added_tokens_decoder"].as_object().into_iter().flatten().filter_map(|(id, t)| { let mut t = t.clone(); t["id"] = id.parse::<u64>().ok()?.into(); Some(t) }).collect();
        let vocab: Value = serde_json::from_slice(vocab).context("vocab.json")?;
        let merges = merges.lines().filter(|l| !l.starts_with("#version") && !l.trim().is_empty()).map(|l| l.split_once(' ').context("merges.txt")).collect::<Result<Vec<_>>>()?;
        let cuts = if gpt2 { vec![Cut::Bytes { space: false, cut: Some(regex(GPT2)?) }] } else { vec![Cut::Regex(regex(QWEN)?), Cut::Bytes { space: false, cut: None }] };
        Tokenizer::made(vocab.as_object().context("vocab.json")?, &merges, if gpt2 { vec![] } else { vec![Normal::Nfc] }, cuts, &Value::Array(added), &Value::Null)
    }

    fn of(v: &Value) -> Result<Tokenizer> {
        let m = &v["model"];
        if m["type"] == "Unigram" {
            let (mut n, mut c) = (Vec::new(), Vec::new());
            normals(&v["normalizer"], &mut n)?;
            cuts(&v["pre_tokenizer"], &mut c)?;
            return Ok(Tokenizer { unigram: Some(Unigram::of(m)?), ..Tokenizer::made(&Default::default(), &[], n, c, &v["added_tokens"], &Value::Null)? });
        }
        // (files of old have no word for it)
        if !matches!(m["type"].as_str(), Some("BPE") | None) || !m["merges"].is_array() { bail!("a tokenizer of the kind {}", m["type"]); }
        let (mut n, mut c) = (Vec::new(), Vec::new());
        normals(&v["normalizer"], &mut n)?;
        cuts(&v["pre_tokenizer"], &mut c)?;
        let merges = m["merges"].as_array().into_iter().flatten().map(|p| match p {
            Value::String(s) => s.split_once(' '),
            Value::Array(l) => l.first().and_then(Value::as_str).zip(l.get(1).and_then(Value::as_str)),
            _ => None,
        }.context("a merge of a tokenizer")).collect::<Result<Vec<_>>>()?;
        Tokenizer::made(m["vocab"].as_object().context("a tokenizer without a vocabulary")?, &merges, n, c, &v["added_tokens"], m)
    }

    fn made(vocab: &serde_json::Map<String, Value>, merges: &[(&str, &str)], normal: Vec<Normal>, cuts: Vec<Cut>, added: &Value, m: &Value) -> Result<Tokenizer> {
        let level = cuts.iter().any(|c| matches!(c, Cut::Bytes { .. }));
        let letters = letters();
        let plain = |s: &str| -> Box<[u8]> { if level { s.chars().map(|c| letters.get(&c).copied()).collect::<Option<Vec<u8>>>().unwrap_or_else(|| s.as_bytes().to_vec()).into() } else { s.as_bytes().into() } };
        let id = |v: &Value| v.as_u64().map(|v| v as u32).context("a token without a number");
        let all: HashMap<Box<[u8]>, u32> = vocab.iter().map(|(k, v)| Ok((plain(k), id(v)?))).collect::<Result<_>>()?;
        let mut pairs = HashMap::with_capacity(merges.len());
        for (rank, (a, b)) in merges.iter().enumerate() {
            let (a, b) = (plain(a), plain(b));
            let whole = [&a[..], &b].concat();
            // (a merge of what is no token does nothing)
            if let (Some(a), Some(b), Some(w)) = (all.get(&a), all.get(&b), all.get(&whole[..])) { pairs.entry((*a, *b)).or_insert((rank as u32, *w)); }
        }
        let bytes = (0..=255u8).map(|b| all.get(&[b][..]).copied()).collect();
        let fallback = (0..=255u8).map(|b| if m["byte_fallback"] == true { all.get(format!("<0x{b:02X}>").as_bytes()).copied() } else { None }).collect();
        let mut added: Vec<Added> = added.as_array().into_iter().flatten().map(|t| Ok(Added { text: t["content"].as_str().context("an added token without a text")?.into(), id: id(&t["id"])?, left: t["lstrip"] == true, right: t["rstrip"] == true, normal: t["normalized"] == true })).collect::<Result<_>>()?;
        added.retain(|a| !a.text.is_empty());
        added.sort_by_key(|a| std::cmp::Reverse(a.text.len()));
        let mut begins = [false; 256];
        added.iter().for_each(|a| begins[a.text.as_bytes()[0] as usize] = true);
        let unk = m["unk_token"].as_str().and_then(|u| all.get(u.as_bytes()).copied());
        Ok(Tokenizer { normal, cuts, vocab: all, merges: pairs, bytes, fallback, level, unk, fuse: m["fuse_unk"] == true, whole: m["ignore_merges"] == true, unigram: None, added, begins, known: Mutex::default() })
    }

    /// A token's number by its text: an added one, or one of the vocabulary as the file writes it.
    pub fn id(&self, text: &str) -> Option<u32> {
        if let Some(a) = self.added.iter().find(|a| a.text == text) { return Some(a.id); }
        if let Some(u) = &self.unigram { return u.id(text); }
        let letters = letters();
        let k: Option<Vec<u8>> = if self.level { text.chars().map(|c| letters.get(&c).copied()).collect() } else { Some(text.as_bytes().to_vec()) };
        self.vocab.get(&k?[..]).copied()
    }

    /// The way back, for many tokens: what each stands for.
    pub fn back(&self) -> Back<'_> {
        let most = self.vocab.values().copied().chain(self.added.iter().map(|a| a.id)).max().map_or(0, |i| i as usize + 1);
        let mut l: Vec<&[u8]> = vec![&[]; most];
        for (b, i) in &self.vocab { l[*i as usize] = b; }
        for a in &self.added { l[a.id as usize] = a.text.as_bytes(); }
        Back(l)
    }

    /// All tokens of a text, without what a template would put around them.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        // added tokens that are looked for as the text is written, then those in the normalised one
        self.apart(text, false, &mut out, &mut |raw, out| {
            let n = self.normalised(raw);
            // (whether it is the text's beginning)
            let first = std::ptr::eq(raw.as_ptr(), text.as_ptr());
            self.apart(&n, true, out, &mut |s, out| self.words(s, first && std::ptr::eq(s.as_ptr(), n.as_ptr()), out));
        });
        out
    }
    /// The added tokens of a text (`normal`: which kind of them), and what lies between them through `plain`.
    fn apart(&self, text: &str, normal: bool, out: &mut Vec<u32>, plain: &mut dyn FnMut(&str, &mut Vec<u32>)) {
        let (mut from, mut at) = (0, 0);
        while at < text.len() {
            let Some(a) = (self.begins[text.as_bytes()[at] as usize] && text.is_char_boundary(at)).then(|| self.added.iter().find(|a| a.normal == normal && text[at..].starts_with(&a.text))).flatten() else { at += 1; continue };
            let before = if a.left { text[from..at].trim_end() } else { &text[from..at] };
            if !before.is_empty() { plain(before, out); }
            out.push(a.id);
            at += a.text.len();
            if a.right { at = text.len() - text[at..].trim_start().len(); }
            from = at;
        }
        if from < text.len() { plain(&text[from..], out); }
    }
    fn normalised(&self, s: &str) -> String {
        self.normal.iter().fold(s.to_owned(), |s, n| match n {
            Normal::Nfc => s.nfc().collect(),
            Normal::Nfkc => s.nfkc().collect(),
            Normal::Lower => s.to_lowercase(),
            Normal::Prepend(p) => if s.is_empty() { s } else { format!("{p}{s}") },
            Normal::Replace(a, b) => s.replace(a, b),
            Normal::Swap(r, b) => r.replace_all(&s, fancy_regex::NoExpand(b)).into_owned(),
            Normal::Strip { left, right } => { let s = if *left { s.trim_start() } else { &s }; (if *right { s.trim_end() } else { s }).to_owned() }
            Normal::Written(w) => w.text(&s),
        })
    }
    fn words(&self, text: &str, first: bool, out: &mut Vec<u32>) {
        let mut l: Vec<String> = vec![text.to_owned()];
        let isolated = |r: &Regex, s: &str| -> Vec<String> {
            let (mut v, mut from) = (Vec::new(), 0);
            for m in r.find_iter(s).map_while(|m| m.ok()) {
                if m.start() > from { v.push(s[from..m.start()].to_owned()); }
                if m.end() > m.start() { v.push(m.as_str().to_owned()); }
                from = m.end();
            }
            if from < s.len() { v.push(s[from..].to_owned()); }
            v
        };
        for c in &self.cuts {
            l = l.into_iter().flat_map(|s| match c {
                Cut::Regex(r) => isolated(r, &s),
                Cut::Only(r) => r.find_iter(&s).map_while(|m| m.ok()).map(|m| m.as_str().to_owned()).collect(),
                Cut::Digits => {
                    let mut v: Vec<String> = Vec::new();
                    let mut open = false;
                    for ch in s.chars() {
                        if ch.is_numeric() || !open { v.push(ch.to_string()); } else if let Some(w) = v.last_mut() { w.push(ch); }
                        open = !ch.is_numeric();
                    }
                    v
                }
                // (behind every one; of several in a row the first goes with what is before it, the others are alone)
                Cut::Behind(p) => {
                    let (mut v, mut from, mut at): (Vec<String>, _, _) = (Vec::new(), 0, 0);
                    while let Some(i) = s[at..].find(p.as_str()).map(|i| i + at) {
                        at = i + p.len();
                        v.push(s[from..at].to_owned());
                        from = at;
                    }
                    if from < s.len() { v.push(s[from..].to_owned()); }
                    v
                }
                Cut::Marked { mark, prepend, split } => {
                    let mut s = s.replace(' ', mark);
                    if !s.starts_with(mark.as_str()) && (*prepend == Prepend::Always || *prepend == Prepend::First && first) { s.insert_str(0, mark); }
                    if !split { return vec![s]; }
                    let mut at: Vec<usize> = s.match_indices(mark.as_str()).map(|m| m.0).filter(|i| *i > 0).collect();
                    at.push(s.len());
                    let mut from = 0;
                    at.into_iter().map(|to| { let w = s[from..to].to_owned(); from = to; w }).collect()
                }
                Cut::Bytes { space, cut } => {
                    let s = if *space && !s.starts_with(' ') { format!(" {s}") } else { s };
                    match cut { Some(r) => isolated(r, &s), None => vec![s] }
                }
            }).collect();
        }
        for w in l { if let Some(u) = &self.unigram { u.cut(&w, out); } else { self.word(w.as_bytes(), &w, out); } }
    }
    fn word(&self, raw: &[u8], text: &str, out: &mut Vec<u32>) {
        if let Some(t) = self.known.lock().unwrap_or_else(|p| p.into_inner()).get(raw) { return out.extend(t.iter()); }
        let from = out.len();
        if self.whole && let Some(t) = self.vocab.get(raw) { out.push(*t); } else { self.merged(raw, text, out); }
        let mut k = self.known.lock().unwrap_or_else(|p| p.into_inner());
        if raw.len() < 64 && k.len() < 10_000 { k.insert(raw.into(), out[from..].into()); }
    }
    fn merged(&self, raw: &[u8], text: &str, out: &mut Vec<u32>) {
        let mut l: Vec<u32> = Vec::with_capacity(raw.len());
        if self.level {
            l.extend(raw.iter().filter_map(|b| self.bytes[*b as usize]));
        } else {
            let mut lost = false;
            let mut b = [0u8; 4];
            for c in text.chars() {
                let c = c.encode_utf8(&mut b).as_bytes();
                if let Some(t) = self.vocab.get(c) { l.push(*t); lost = false; continue; }
                let f: Option<Vec<u32>> = c.iter().map(|b| self.fallback[*b as usize]).collect();
                if let Some(f) = f { l.extend(f); lost = false; } else if let Some(u) = self.unk { if !(lost && self.fuse) { l.push(u); } lost = true; }
            }
        }
        // the lowest rank first, the leftmost of equal ones; long words by a heap
        let n = l.len();
        if n < 2 { return out.extend(l); }
        let mut next: Vec<u32> = (1..=n as u32).collect();
        let mut prev: Vec<u32> = (0..n as u32).map(|i| i.wrapping_sub(1)).collect();
        let mut gone = vec![false; n];
        let mut heap = std::collections::BinaryHeap::new();
        let look = |l: &[u32], a: usize, b: usize| self.merges.get(&(l[a], l[b])).copied();
        for i in 0..n - 1 { if let Some((r, t)) = look(&l, i, i + 1) { heap.push(std::cmp::Reverse((r, i as u32, t, l[i], l[i + 1]))); } }
        while let Some(std::cmp::Reverse((_, i, t, a, b))) = heap.pop() {
            let i = i as usize;
            let j = next[i] as usize;
            if gone[i] || j >= n || l[i] != a || l[j] != b { continue; }
            l[i] = t;
            gone[j] = true;
            next[i] = next[j];
            let k = next[i] as usize;
            if k < n {
                prev[k] = i as u32;
                if let Some((r, t)) = look(&l, i, k) { heap.push(std::cmp::Reverse((r, i as u32, t, l[i], l[k]))); }
            }
            if let Some(h) = usize::try_from(prev[i]).ok().filter(|h| *h < n) && let Some((r, t)) = look(&l, h, i) { heap.push(std::cmp::Reverse((r, h as u32, t, l[h], l[i]))); }
        }
        out.extend(l.iter().zip(&gone).filter(|x| !x.1).map(|x| *x.0));
    }
}
