//! SentencePiece's unigram models (T5's, umT5's), as Hugging Face's `tokenizers` cuts by them: of all ways to cut a word into pieces the likeliest one. And the character map that goes with them.

use std::collections::HashMap;

use anyhow::{Context, Result, bail};
use serde_json::Value;
use unicode_segmentation::UnicodeSegmentation;

/// What a character no piece has costs, below the unlikeliest piece.
const UNKNOWN: f64 = 10.0;

pub struct Unigram {
    /// piece -> its number and how likely it is
    pieces: HashMap<Box<[u8]>, (u32, f64)>,
    longest: usize,
    least: f64,
    unk: Option<u32>,
    /// a character no piece has is written as its bytes
    bytes: bool,
}

impl Unigram {
    pub fn of(m: &Value) -> Result<Unigram> {
        let one = |v: &Value| Some((v.get(0)?.as_str()?.to_owned(), v.get(1)?.as_f64()?));
        let vocab: Vec<(String, f64)> = m["vocab"].as_array().context("a tokenizer without a vocabulary")?.iter().map(one).collect::<Option<_>>().context("a piece of a tokenizer")?;
        let unk = m["unk_id"].as_u64().map(|v| v as u32);
        if unk.is_some_and(|u| u as usize >= vocab.len()) { bail!("a tokenizer whose unknown piece is not there"); }
        Ok(Unigram {
            longest: vocab.iter().map(|p| p.0.len()).max().unwrap_or(0),
            least: vocab.iter().map(|p| p.1).fold(f64::INFINITY, f64::min),
            pieces: vocab.into_iter().enumerate().map(|(i, (p, s))| (p.into_bytes().into(), (i as u32, s))).collect(),
            unk,
            bytes: m["byte_fallback"] == true,
        })
    }

    pub fn id(&self, piece: &str) -> Option<u32> { self.pieces.get(piece.as_bytes()).map(|p| p.0) }

    pub fn cut(&self, text: &str, out: &mut Vec<u32>) {
        // of every place: the best way there: how likely, from where, the last piece (none: unknown)
        let n = text.len();
        let mut best: Vec<Option<(f64, usize, Option<u32>)>> = vec![None; n + 1];
        best[0] = Some((0.0, 0, None));
        for (at, c) in text.char_indices() {
            let so_far = best[at].map_or(0.0, |b| b.0);
            let mut single = false;
            let mut put = |to: usize, score: f64, id: Option<u32>| if best[to].is_none_or(|b| score > b.0) { best[to] = Some((score, at, id)) };
            for to in at + 1..=n.min(at + self.longest) {
                let Some((id, score)) = self.pieces.get(&text.as_bytes()[at..to]) else { continue };
                put(to, score + so_far, Some(*id));
                single |= to == at + c.len_utf8();
            }
            if !single { put(at + c.len_utf8(), self.least - UNKNOWN + so_far, self.unk); }
        }
        let (mut l, mut to) = (Vec::new(), n);
        while to > 0 {
            let Some((_, from, id)) = best[to] else { return };
            l.push((from, to, id));
            to = from;
        }
        // (unknown ones in a row are one)
        let mut l = l.into_iter().rev().peekable();
        while let Some((from, mut to, id)) = l.next() {
            if id == self.unk {
                while let Some(next) = l.next_if(|x| x.2 == self.unk) { to = next.1; }
            }
            let piece = &text[from..to];
            if let Some(id) = self.id(piece) { out.push(id); continue; }
            let written: Option<Vec<u32>> = if self.bytes { piece.bytes().map(|b| self.id(&format!("<0x{b:02X}>"))).collect() } else { None };
            match written { Some(b) => out.extend(b), None => out.extend(self.unk) }
        }
    }
}

/// SentencePiece's own table of what characters are written as (`precompiled_charsmap`): a double array of prefixes, and the texts it leads to.
pub struct Written { units: Vec<u32>, texts: Vec<u8> }

impl Written {
    pub fn of(b: &[u8]) -> Result<Written> {
        let bad = "a tokenizer's character map";
        let (n, rest) = b.split_first_chunk().context(bad)?;
        let (units, texts) = rest.split_at_checked(u32::from_le_bytes(*n) as usize).context(bad)?;
        Ok(Written { units: units.as_chunks().0.iter().map(|b| u32::from_le_bytes(*b)).collect(), texts: texts.to_vec() })
    }

    /// What the shortest prefix of a text that is in the table is written as.
    fn one(&self, s: &str) -> Option<&str> {
        let offset = |u: u32| ((u >> 10) << ((u & (1 << 9)) >> 6)) as usize;
        let mut at = offset(*self.units.first()?);
        for c in s.bytes().take_while(|c| *c != 0) {
            at ^= c as usize;
            let u = *self.units.get(at)?;
            if u & (1 << 31 | 0xff) != u32::from(c) { return None; }
            at ^= offset(u);
            if u >> 8 & 1 == 1 {
                let from = (*self.units.get(at)? & ((1 << 31) - 1)) as usize;
                let text = self.texts.get(from..)?;
                return std::str::from_utf8(&text[..text.iter().position(|b| *b == 0).unwrap_or(text.len())]).ok();
            }
        }
        None
    }

    pub fn text(&self, s: &str) -> String {
        let mut out = String::with_capacity(s.len());
        for g in s.graphemes(true) {
            if g.len() < 6 && let Some(t) = self.one(g) { out.push_str(t); continue; }
            for c in g.chars() {
                match self.one(c.encode_utf8(&mut [0; 4])) { Some(t) => out.push_str(t), None => out.push(c) }
            }
        }
        out
    }
}

/// Base64, as a tokenizer.json has the table.
pub fn unpacked(s: &str) -> Option<Vec<u8>> {
    let (mut out, mut held, mut bits) = (Vec::with_capacity(s.len() / 4 * 3), 0u32, 0);
    for c in s.bytes().filter(|c| *c != b'=' && !c.is_ascii_whitespace()) {
        let v = match c { b'A'..=b'Z' => c - b'A', b'a'..=b'z' => c - b'a' + 26, b'0'..=b'9' => c - b'0' + 52, b'+' => 62, b'/' => 63, _ => return None };
        held = held << 6 | u32::from(v);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((held >> bits) as u8);
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn the_likeliest_way() {
        let u = Unigram::of(&json!({"unk_id": 0, "byte_fallback": false, "vocab": [["<unk>", 0.0], ["a", -5.0], ["b", -5.0], ["ab", -3.0], ["ba", -4.0], ["aba", -9.0]]})).unwrap();
        let of = |s: &str| { let mut l = Vec::new(); u.cut(s, &mut l); l };
        assert_eq!(of("aba"), [3, 1]);
        assert_eq!(of("abba"), [3, 4]);
        // (what no piece has is one, however long)
        assert_eq!(of("axyzb"), [1, 0, 2]);
        assert_eq!(of(""), [0u32; 0]);
        let mut b: Vec<Value> = vec![json!(["<unk>", 0.0]), json!(["a", -1.0])];
        b.extend((0..256).map(|i| json!([format!("<0x{i:02X}>"), -20.0])));
        let u = Unigram::of(&json!({"unk_id": 0, "byte_fallback": true, "vocab": b})).unwrap();
        let mut l = Vec::new();
        u.cut("aé", &mut l);
        assert_eq!(l, [1, 2 + 0xc3, 2 + 0xa9]);
    }

    #[test]
    fn base64() {
        assert_eq!(unpacked("aGVsbG8=").unwrap(), b"hello");
        assert!(unpacked("a*").is_none());
    }
}
