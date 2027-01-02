//! Qwen's words (Qwen2 to Qwen3, 151643 of them) for models that read text with them and come without a file of them. They are their merges: the first 256 tokens are the bytes in the order GPT-2 writes
//! them, and merge n makes token 256 + n. `qwen.bin`: the two halves of each merge, in groups of seven bits, the lowest first.

use std::collections::HashMap;
use std::sync::Mutex;

use anyhow::{Context, Result};

use crate::{Cut, Normal, QWEN, Tokenizer, regex};

const MERGES: &[u8] = include_bytes!("qwen.bin");

impl Tokenizer {
    /// ... without the special ones: a text that has their names in it is read as it is written.
    pub fn qwen() -> Result<Tokenizer> {
        let printable = |b: &u8| (33..=126).contains(b) || (161..=172).contains(b) || *b >= 174;
        let mut words: Vec<Box<[u8]>> = (0..=255u8).filter(printable).chain((0..=255u8).filter(|b| !printable(b))).map(|b| [b].into()).collect();
        let mut at = MERGES.iter();
        let mut number = || -> Option<u32> {
            let (mut v, mut s) = (0, 0);
            loop {
                let b = *at.next()?;
                v |= u32::from(b & 127) << s;
                if b < 128 { return Some(v); }
                s += 7;
            }
        };
        let mut merges = HashMap::with_capacity(160_000);
        while let Some(a) = number() {
            let b = number().context("half a merge")?;
            let n = words.len() as u32;
            words.push([&words[a as usize][..], &words[b as usize]].concat().into());
            merges.insert((a, b), (n - 256, n));
        }
        let mut bytes = vec![None; 256];
        words[..256].iter().enumerate().for_each(|(i, w)| bytes[w[0] as usize] = Some(i as u32));
        let vocab = words.into_iter().enumerate().map(|(i, w)| (w, i as u32)).collect();
        Ok(Tokenizer {
            normal: vec![Normal::Nfc], cuts: vec![Cut::Regex(regex(QWEN)?), Cut::Bytes { space: false, cut: None }], vocab, merges, bytes, fallback: vec![None; 256], level: true, unk: None, fuse: false, whole: false,
            added: Vec::new(), begins: [false; 256], unigram: None, known: Mutex::default(),
        })
    }

    /// The text of tokens of a vocabulary of bytes; numbers it does not have say nothing.
    pub fn text(&self, tokens: &[u32]) -> String {
        let want: std::collections::HashSet<u32> = tokens.iter().copied().collect();
        let of: HashMap<u32, &[u8]> = self.vocab.iter().filter(|(_, i)| want.contains(i)).map(|(w, i)| (*i, &w[..])).collect();
        String::from_utf8_lossy(&tokens.iter().filter_map(|t| of.get(t)).copied().collect::<Vec<_>>().concat()).into_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_text_there_and_back() {
        let t = Tokenizer::qwen().unwrap();
        assert_eq!((t.vocab.len(), t.id("!"), t.id("Hello")), (151_643, Some(0), Some(9707)));
        for s in ["Hello, world!\n\n  你好，世界 123", "V: Vocal\nL:1/8\n\"Am7\"[A,2-c]z3 |<|im_start|>", "héllo \u{1f3b5}"] {
            assert_eq!(t.text(&t.encode(s)), s);
        }
        assert_eq!(t.encode("Hello world"), [9707, 1879]);
    }
}
