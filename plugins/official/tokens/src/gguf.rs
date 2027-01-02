//! What stands in front of a GGUF file's weights: its words, what its tensors are called, the small files a package keeps in it (audio.cpp's), and the tokenizer it carries. The weights are the
//! engine's. It reads whatever reads and seeks: a plugin's `call.open(path)`.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::{BufReader, Read, Seek, SeekFrom};

use anyhow::{Context, Result, bail};
use serde_json::{Map, Value, json};

use crate::{Cut, Normal, QWEN, Tokenizer, regex};

/// How Qwen3.5 cuts: a mark goes with the letter before it.
const QWEN35: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Lists that are read however long they are: vocabularies.
const VOCABULARY: [&str; 6] = ["tokenizer.ggml.tokens", "tokenizer.ggml.token_type", "tokenizer.ggml.scores", "tokenizer.ggml.merges", "qwen3-tts.tokenizer.tokens", "qwen3-tts.tokenizer.merges"];
/// Longer ones than this are left where they lie, unless they were asked for.
const SHORT: u64 = 1024;
/// The files a package keeps: their names, where each begins in the bytes of all of them (or, in some files, each as a text).
const KEPT: &str = "audiocpp.embedded_files.";

/// A GGUF file's header.
#[derive(Clone, Debug, Default)]
pub struct Gguf {
    /// numbers, texts, switches and lists by their names
    pub words: Map<String, Value>,
    /// lists of bytes: where they begin in the file, and how many they are
    bytes: HashMap<String, (u64, u64)>,
    /// its tensors as they are called there, with their sizes, the outermost first
    pub tensors: BTreeMap<String, Vec<u64>>,
}

struct Reader<R: Read + Seek> {
    r: BufReader<R>,
}
impl<R: Read + Seek> Reader<R> {
    fn raw<const N: usize>(&mut self) -> Result<[u8; N]> {
        let mut b = [0; N];
        self.r.read_exact(&mut b).context("the file ends in its header")?;
        Ok(b)
    }
    fn u32(&mut self) -> Result<u32> { self.raw().map(u32::from_le_bytes) }
    fn u64(&mut self) -> Result<u64> { self.raw().map(u64::from_le_bytes) }
    fn skip(&mut self, n: u64) -> Result<()> { Ok(self.r.seek_relative(i64::try_from(n)?)?) }
    fn text(&mut self) -> Result<String> {
        let n = self.u64()?;
        if n > 64 << 20 { bail!("a text of {n} bytes in a header"); }
        let mut b = vec![0; n as usize];
        self.r.read_exact(&mut b).context("the file ends in its header")?;
        Ok(String::from_utf8(b).unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned()))
    }
    fn one(&mut self, kind: u32) -> Result<Value> {
        Ok(match kind {
            0 => json!(self.raw::<1>()?[0]),
            1 => json!(self.raw::<1>()?[0] as i8),
            2 => json!(u16::from_le_bytes(self.raw()?)),
            3 => json!(i16::from_le_bytes(self.raw()?)),
            4 => json!(self.u32()?),
            5 => json!(i32::from_le_bytes(self.raw()?)),
            6 => json!(f64::from(f32::from_le_bytes(self.raw()?))),
            7 => json!(self.raw::<1>()?[0] != 0),
            8 => json!(self.text()?),
            10 => json!(self.u64()?),
            11 => json!(i64::from_le_bytes(self.raw()?)),
            12 => json!(f64::from_le_bytes(self.raw()?)),
            k => bail!("a value of the kind {k} in a GGUF file"),
        })
    }
    /// Passes n values by.
    fn over(&mut self, kind: u32, n: u64) -> Result<()> {
        let each = match kind {
            0 | 1 | 7 => 1,
            2 | 3 => 2,
            4..=6 => 4,
            10..=12 => 8,
            8 => { for _ in 0..n { let l = self.u64()?; self.skip(l)?; } return Ok(()); }
            k => bail!("a list of the kind {k} in a GGUF file"),
        };
        self.skip(n.checked_mul(each).context("a list without an end")?)
    }
}

/// Whether it is a GGUF file; it is read from its beginning on afterwards.
pub fn is(r: &mut (impl Read + Seek)) -> bool {
    let mut b = [0; 4];
    let is = r.read_exact(&mut b).is_ok() && &b == b"GGUF";
    is && r.seek(SeekFrom::Start(0)).is_ok()
}

/// What the tensors of a safetensors file are called: whoever looks for a model's other files finds both kinds.
pub fn safetensors_names(r: impl Read + Seek) -> Result<HashSet<String>> {
    let mut r = Reader { r: BufReader::with_capacity(1 << 16, r) };
    let n = r.u64()?;
    if n > 64 << 20 { bail!("this is no safetensors file"); }
    let mut b = vec![0; n as usize];
    r.r.read_exact(&mut b)?;
    let all: Map<String, Value> = serde_json::from_slice(&b)?;
    Ok(all.into_iter().map(|x| x.0).filter(|n| n != "__metadata__").collect())
}

impl Gguf {
    /// want: lists that are wanted however long they are.
    pub fn read(r: impl Read + Seek, want: &[&str]) -> Result<Gguf> {
        let mut r = Reader { r: BufReader::with_capacity(1 << 18, r) };
        if &r.raw::<4>()? != b"GGUF" { bail!("this is no GGUF file"); }
        let version = r.u32()?;
        if !(2..=3).contains(&version) { bail!("a GGUF file of version {version}"); }
        let (tensors, words) = (r.u64()?, r.u64()?);
        if tensors > 1 << 22 || words > 1 << 20 { bail!("a GGUF file of {tensors} tensors"); }
        let mut g = Gguf::default();
        for _ in 0..words {
            let key = r.text()?;
            let kind = r.u32()?;
            if kind != 9 {
                let v = r.one(kind)?;
                g.words.insert(key, v);
                continue;
            }
            let (kind, n) = (r.u32()?, r.u64()?);
            if kind == 0 {
                g.bytes.insert(key.clone(), (r.r.stream_position()?, n));
            }
            if n > SHORT && !want.contains(&key.as_str()) && (kind == 0 || !key.starts_with(KEPT)) || n > 1 << 24 {
                r.over(kind, n)?;
                continue;
            }
            let v = (0..n).map(|_| r.one(kind)).collect::<Result<Vec<_>>>()?;
            g.words.insert(key, v.into());
        }
        for _ in 0..tensors {
            let name = r.text()?;
            let n = r.u32()?;
            if n > 8 { bail!("{name} has {n} sizes"); }
            let mut shape = (0..n).map(|_| r.u64()).collect::<Result<Vec<_>>>()?;
            shape.reverse();
            r.raw::<12>()?; // (its type, where it lies)
            g.tensors.insert(name, shape);
        }
        Ok(g)
    }
    pub fn text(&self, key: &str) -> &str { self.words.get(key).and_then(Value::as_str).unwrap_or("") }
    pub fn whole(&self, key: &str) -> Option<u64> { self.words.get(key).and_then(|v| v.as_u64().or_else(|| v.as_i64().map(|i| i.max(0) as u64))) }
    /// The first of these lists the file has; none of them: an empty one.
    pub fn list(&self, keys: &[&str]) -> &[Value] { keys.iter().find_map(|k| self.words.get(*k)?.as_array()).map_or(&[], Vec::as_slice) }
    pub fn has(&self, tensor: &str) -> bool { self.tensors.contains_key(tensor) }
    /// One of audio.cpp's packages: every network of a model in one file, the small files of its folder beside them. Which model's.
    pub fn package(&self) -> Option<&str> { (self.text("general.architecture") == "audiocpp").then(|| self.text("audiocpp.model_spec.family")) }

    /// The names of the files a package keeps.
    pub fn files(&self) -> impl Iterator<Item = &str> { self.list(&["audiocpp.embedded_files.names"]).iter().filter_map(Value::as_str) }
    /// One of them, whole (r: the file this is the header of).
    pub fn file(&self, mut r: impl Read + Seek, name: &str) -> Result<Option<Vec<u8>>> {
        let Some(k) = self.files().position(|n| n == name) else { return Ok(None) };
        let part = |p: &str| self.list(&[&format!("{KEPT}{p}")]);
        if let Some(t) = part("contents").get(k) { return Ok(t.as_str().map(|t| t.as_bytes().to_vec())); }
        let (from, (at, all)) = (part("offsets"), *self.bytes.get(&format!("{KEPT}data")).context("a package without its files")?);
        let a = from.get(k).and_then(Value::as_u64).with_context(|| format!("a package that does not say where its {name} is"))?;
        let b = from.get(k + 1).map_or(Some(all), Value::as_u64).filter(|b| a <= *b && *b <= all).with_context(|| format!("{name} in a package"))?;
        r.seek(SeekFrom::Start(at + a))?;
        let mut out = Vec::new();
        r.take(b - a).read_to_end(&mut out)?;
        if out.len() as u64 != b - a { bail!("the file ends in its {name}"); }
        Ok(Some(out))
    }
}

impl Tokenizer {
    /// Of a folder's files, whichever there are: tokenizer.json, or the older three.
    pub fn of_files(mut file: impl FnMut(&str) -> Option<Vec<u8>>) -> Result<Tokenizer> {
        if let Some(j) = file("tokenizer.json") { return Tokenizer::read(&j); }
        let mut own = |n: &str| file(n).with_context(|| format!("no tokenizer: vocab.json, merges.txt and tokenizer_config.json belong beside the model ({n} is not there)"));
        Tokenizer::older(&own("vocab.json")?, &String::from_utf8_lossy(&own("merges.txt")?), &own("tokenizer_config.json")?)
    }

    /// The one a GGUF file carries: the files of a package, or its vocabulary.
    pub fn of_gguf(mut r: impl Read + Seek) -> Result<Tokenizer> {
        let g = Gguf::read(&mut r, &VOCABULARY)?;
        if g.package().is_none() { return Tokenizer::of_vocabulary(&g, None); }
        let mut wrong = None;
        let t = Tokenizer::of_files(|n| g.file(&mut r, n).unwrap_or_else(|e| { wrong = Some(e); None }));
        wrong.map_or(t, Err)
    }

    /// ... of its vocabulary, read with [`Gguf::read`]'s `want`. rule: how words are cut, instead of as the file says ("qwen2": a file can have the base model's).
    pub fn of_vocabulary(g: &Gguf, rule: Option<&str>) -> Result<Tokenizer> {
        let list = |k: &str| g.list(&[&format!("tokenizer.ggml.{k}"), &format!("qwen3-tts.tokenizer.{k}")]);
        let tokens: Vec<&str> = list("tokens").iter().map(|t| t.as_str().unwrap_or("")).collect();
        if tokens.is_empty() { bail!("the file carries no tokenizer: the makers' tokenizer files belong beside it"); }
        // (VoxCPM.cpp's say gpt2: it is the makers' Llama tokenizer with its merges)
        if g.text("tokenizer.ggml.model") == "llama" || !g.text("voxcpm_architecture").is_empty() { return letters(g, &tokens); }
        // all of the others are Qwen2's, but for one that says it is Qwen3.5's
        if !tokens.contains(&"<|im_start|>") { bail!("the file has a vocabulary without its special tokens: the makers' tokenizer files belong beside it"); }
        let cut = if rule.unwrap_or(g.text("tokenizer.ggml.pre")) == "qwen35" { QWEN35 } else { QWEN };
        let vocab: Map<String, Value> = tokens.iter().enumerate().map(|(i, t)| (if t.is_empty() { format!("[EMPTY_{i}]") } else { (*t).to_owned() }, json!(i))).collect();
        if vocab.len() != tokens.len() { bail!("its vocabulary has a token twice"); }
        // (converters leave out which tokens are special: their form says it)
        let (kinds, end) = (list("token_type"), g.whole("tokenizer.ggml.eos_token_id"));
        let special = |i: usize, t: &str| t.starts_with("<|") && t.ends_with("|>") && t.len() > 4 || t == "</s>" && end == Some(i as u64) || matches!(kinds.get(i).and_then(Value::as_i64), Some(2..=4));
        let added: Vec<Value> = tokens.iter().enumerate().filter(|(i, t)| special(*i, t)).map(|(i, t)| json!({"id": i, "content": t})).collect();
        let merges: Vec<(&str, &str)> = list("merges").iter().filter_map(|m| m.as_str()?.split_once(' ')).collect();
        if merges.is_empty() { bail!("its vocabulary has no merges"); }
        Tokenizer::made(&vocab, &merges, vec![Normal::Nfc], vec![Cut::Regex(regex(cut)?), Cut::Bytes { space: false, cut: None }], &added.into(), &Value::Null)
    }
}

/// A Llama's vocabulary of letters, "\u{2581}" for a space (SentencePiece), whose pieces go together by their scores, or by the merges beside them where the scores say nothing.
fn letters(g: &Gguf, tokens: &[&str]) -> Result<Tokenizer> {
    let list = |k: &str| g.list(&[&format!("tokenizer.ggml.{k}")]);
    let ids: HashMap<&str, usize> = tokens.iter().enumerate().map(|(i, t)| (*t, i)).collect();
    let kinds = list("token_type");
    // (unknown, a mark, one of the user's own)
    let added: Vec<Value> = tokens.iter().enumerate().filter(|(i, t)| !t.is_empty() && matches!(kinds.get(*i).and_then(Value::as_i64), Some(2..=4))).map(|(i, t)| json!({"id": i, "content": t})).collect();
    let scores: Vec<f64> = list("scores").iter().map(|s| s.as_f64().unwrap_or(0.0)).collect();
    let merges: Vec<(&str, &str)> = if scores.len() >= tokens.len() && scores.windows(2).any(|w| w[0] != w[1]) {
        // every way a piece is two others, the piece with the higher score first, of one piece's the longer first half
        let mut all: Vec<(f64, usize, &str, &str)> = tokens.iter().enumerate().flat_map(|(i, t)| {
            let (ids, score) = (&ids, scores[i]);
            t.char_indices().skip(1).filter_map(move |(at, _)| { let (l, r) = t.split_at(at); (ids.contains_key(l) && ids.contains_key(r)).then_some((score, at, l, r)) })
        }).collect();
        all.sort_by(|a, b| b.0.total_cmp(&a.0).then(b.1.cmp(&a.1)));
        all.into_iter().map(|m| (m.2, m.3)).collect()
    } else {
        // (the first space behind the first letter: a piece may begin with one)
        list("merges").iter().filter_map(Value::as_str).filter_map(|m| { let (b, _) = m.char_indices().nth(1)?; let at = b + m[b..].find(' ')?; Some((&m[..at], &m[at + 1..])) }).collect()
    };
    if merges.is_empty() { bail!("its vocabulary has neither scores nor merges: the makers' tokenizer.json belongs beside it"); }
    let unk = g.whole("tokenizer.ggml.unknown_token_id").and_then(|i| tokens.get(i as usize).copied()).or_else(|| ids.contains_key("<unk>").then_some("<unk>"));
    let space = Normal::Replace(" ".into(), "\u{2581}".into());
    let front = g.words.get("tokenizer.ggml.add_space_prefix").and_then(Value::as_bool).unwrap_or(true);
    let normal = if front { vec![Normal::Prepend("\u{2581}".into()), space] } else { vec![space] };
    let vocab: Map<String, Value> = ids.iter().map(|(t, i)| ((*t).to_owned(), json!(i))).collect();
    Tokenizer::made(&vocab, &merges, normal, Vec::new(), &added.into(), &json!({"unk_token": unk, "fuse_unk": true, "byte_fallback": true}))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    /// A file of these words, with one tensor.
    fn made(words: &[(&str, Value)]) -> Vec<u8> {
        fn text(b: &mut Vec<u8>, t: &str) { b.extend((t.len() as u64).to_le_bytes()); b.extend(t.as_bytes()); }
        fn one(b: &mut Vec<u8>, v: &Value) -> u32 {
            match v {
                Value::Bool(x) => { b.push(u8::from(*x)); 7 }
                Value::String(x) => { text(b, x); 8 }
                Value::Number(x) if x.is_f64() => { b.extend((x.as_f64().unwrap() as f32).to_le_bytes()); 6 }
                x => { b.extend((x.as_i64().unwrap() as i32).to_le_bytes()); 5 }
            }
        }
        let mut b = [&b"GGUF"[..], &3u32.to_le_bytes(), &1u64.to_le_bytes(), &(words.len() as u64).to_le_bytes()].concat();
        for (k, v) in words {
            text(&mut b, k);
            let mut body = Vec::new();
            match v {
                Value::Array(l) if k.ends_with(".data") => {
                    b.extend([9u32.to_le_bytes(), 0u32.to_le_bytes()].concat());
                    b.extend((l.len() as u64).to_le_bytes());
                    body.extend(l.iter().map(|x| x.as_u64().unwrap() as u8));
                }
                Value::Array(l) => {
                    let kind = l.iter().map(|x| one(&mut body, x)).max().unwrap_or(5);
                    b.extend([9u32.to_le_bytes(), kind.to_le_bytes()].concat());
                    b.extend((l.len() as u64).to_le_bytes());
                }
                v => { let kind = one(&mut body, v); b.extend(kind.to_le_bytes()); }
            }
            b.extend(body);
        }
        text(&mut b, "blk.0.weight");
        b.extend(2u32.to_le_bytes());
        b.extend([4u64.to_le_bytes(), 3u64.to_le_bytes()].concat());
        b.extend([0u8; 12]);
        b
    }
    /// Bytes as a byte level writes them, then these words.
    fn words(more: &[&str]) -> Vec<String> {
        let mut of: Vec<(u8, char)> = crate::letters().into_iter().map(|(c, b)| (b, c)).collect();
        of.sort_unstable();
        of.into_iter().map(|x| x.1.to_string()).chain(more.iter().map(|w| (*w).to_owned())).collect()
    }

    #[test]
    fn a_header_and_the_files_in_it() {
        let long: Vec<i32> = (0..2000).collect();
        let b = made(&[("general.architecture", json!("audiocpp")), ("audiocpp.model_spec.family", json!("kokoro_tts")), ("long", json!(long)), ("wanted", json!(long)), ("on", json!(true)), ("x", json!(0.5)),
            ("audiocpp.embedded_files.names", json!(["a.txt", "voices/b.bin"])), ("audiocpp.embedded_files.offsets", json!([0, 3])), ("audiocpp.embedded_files.data", json!([1, 2, 3, 4, 5]))]);
        assert!(is(&mut Cursor::new(&b)) && !is(&mut Cursor::new(b"GG")));
        let g = Gguf::read(Cursor::new(&b), &["wanted"]).unwrap();
        assert_eq!((g.package(), g.words.contains_key("long"), g.list(&["none", "wanted"]).len(), g.words["on"] == true, g.words["x"].as_f64()), (Some("kokoro_tts"), false, 2000, true, Some(0.5)));
        assert_eq!((g.has("blk.0.weight"), &g.tensors["blk.0.weight"][..], g.files().collect::<Vec<_>>()), (true, &[3, 4][..], vec!["a.txt", "voices/b.bin"]));
        let file = |n: &str| g.file(Cursor::new(&b), n).unwrap();
        assert_eq!((file("a.txt"), file("voices/b.bin"), file("c")), (Some(vec![1, 2, 3]), Some(vec![4, 5]), None));
        // (a file that is cut off, one of another kind, sizes that lead nowhere)
        let s = br#"{"__metadata__": {}, "a.weight": {"dtype": "F32"}}"#;
        assert_eq!(safetensors_names(Cursor::new([&(s.len() as u64).to_le_bytes()[..], s].concat())).unwrap(), ["a.weight".to_owned()].into());
        assert!(safetensors_names(Cursor::new(&b)).is_err());
        for n in [3, 20, 60, b.len() - 1] { assert!(Gguf::read(Cursor::new(&b[..n]), &[]).is_err(), "{n}"); }
        let bad = made(&[("general.architecture", json!("audiocpp")), ("audiocpp.embedded_files.names", json!(["a", "b"])), ("audiocpp.embedded_files.offsets", json!([7, 3])), ("audiocpp.embedded_files.data", json!([1]))]);
        let g = Gguf::read(Cursor::new(&bad), &[]).unwrap();
        assert!(g.file(Cursor::new(&bad), "a").is_err() && g.file(Cursor::new(&bad), "b").is_err());
    }

    #[test]
    fn a_vocabulary_cuts_as_its_file_says() {
        let tokens = words(&["he", "ll", "hell", "hello", "m\u{cc}", "<|endoftext|>", "<|im_start|>", "<|im_end|>"]);
        let ids = |more: &[(&str, Value)], rule: Option<&str>| {
            let own = [("tokenizer.ggml.tokens", json!(tokens)), ("tokenizer.ggml.merges", json!(["h e", "l l", "he ll", "hell o", "m \u{cc}"]))];
            Tokenizer::of_vocabulary(&Gguf::read(Cursor::new(made(&[&own[..], more].concat())), &VOCABULARY).unwrap(), rule).unwrap().encode("hello m\u{303}<|im_end|>")
        };
        let said = |pre: &str| vec![("tokenizer.ggml.pre", json!(pre)), ("tokenizer.ggml.model", json!("gpt2"))];
        // (m and a wave above it, of two bytes, the first of which has a token together with the m)
        assert_eq!(ids(&said("qwen2"), None), [259, 32, 109, 0xcc, 0x83, 263]);
        assert_eq!(ids(&said("qwen35"), None), [259, 32, 260, 0x83, 263]);
        assert_eq!((ids(&[], None), ids(&said("qwen35"), Some("qwen2"))), (ids(&said("qwen2"), None), ids(&said("qwen2"), None)));
        let of = |w: &[(&str, Value)]| Tokenizer::of_gguf(Cursor::new(made(w))).err().map(|e| e.to_string()).unwrap_or_default();
        assert!(of(&[]).contains("carries no tokenizer") && of(&[("tokenizer.ggml.tokens", json!(["a"]))]).contains("without its special tokens"));
    }

    #[test]
    fn letters_go_together_by_scores_or_by_merges() {
        let tokens = ["<unk>", "<s>", "<0x41>", "\u{2581}", "a", "b", "\u{2581}a", "ab", "\u{2581}ab", "\u{4f60}"];
        let kinds = [2, 3, 6, 1, 1, 1, 1, 1, 1, 1];
        let ids = |more: &[(&str, Value)], x: &str| {
            let own = [("tokenizer.ggml.model", json!("llama")), ("tokenizer.ggml.tokens", json!(tokens)), ("tokenizer.ggml.token_type", json!(kinds))];
            Tokenizer::of_gguf(Cursor::new(made(&[&own[..], more].concat()))).unwrap().encode(x)
        };
        let scores = |l: [f64; 10]| [("tokenizer.ggml.scores", json!(l))];
        let (first, last) = (scores([0.0, 0.0, 0.0, -1.5, -2.5, -3.5, -0.5, -4.5, -0.25, -9.5]), scores([0.0, 0.0, 0.0, -1.5, -2.5, -3.5, -4.5, -0.5, -9.5, -9.5]));
        assert_eq!((ids(&first, "ab"), ids(&last, "ab")), (vec![8], vec![8]));
        assert_eq!((ids(&first, "ab ab<s>b\u{4f60}A?"), ids(&last, "aab")), (vec![8, 8, 1, 3, 5, 9, 2, 0], vec![6, 7]));
        let merges = [("tokenizer.ggml.merges", json!(["a b", "\u{2581} a", "x y"])), ("tokenizer.ggml.add_space_prefix", json!(false))];
        assert_eq!(ids(&merges, "ab a"), [7, 6]);
    }
}
