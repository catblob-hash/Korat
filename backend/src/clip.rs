//! CLIP's tokenizer (OpenAI's SimpleTokenizer, MIT), which SAM 3 reads its phrases with: the text cleaned and in small letters,
//! cut into words, each word's bytes joined by the list of merges in `clip_merges.txt`. The vocabulary is that list: 256 bytes, the same
//! at the end of a word, then what each merge makes. HTML entities are read first and accents put together, as the original does with
//! html and ftfy (Hugging Face's CLIPTokenizer leaves the entities as they are).

use anyhow::{anyhow, Result};
use serde_json::{json, Map};
use std::sync::OnceLock;
use tokenizers::Tokenizer;

fn build() -> Result<Tokenizer> {
    let merges: Vec<&str> = include_str!("clip_merges.txt").lines().skip(1).filter(|l| !l.is_empty()).collect();
    // (a byte's letter: itself where it can be seen, else one from 256 on)
    let seen: Vec<u32> = (33..127).chain(161..173).chain(174..256).collect();
    let unseen = (0..256u32).filter(|b| !seen.contains(b)).enumerate().map(|(i, _)| 256 + i as u32);
    let letters: Vec<String> = seen.iter().copied().chain(unseen).filter_map(char::from_u32).map(String::from).collect();
    let mut vocab = Map::new();
    let ends = letters.iter().map(|l| format!("{l}</w>"));
    let made = merges.iter().map(|m| m.replacen(' ', "", 1));
    for (i, t) in letters.iter().cloned().chain(ends).chain(made).chain(["<|startoftext|>".into(), "<|endoftext|>".into()]).enumerate() {
        vocab.insert(t, json!(i));
    }
    let v = json!({
        "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
        "normalizer": {"type": "Sequence", "normalizers": [{"type": "NFC"}, {"type": "Lowercase"}]},
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": "'s|'t|'re|'ve|'m|'ll|'d|[\\p{L}]+|[\\p{N}]|[^\\s\\p{L}\\p{N}]+"}, "behavior": "Removed", "invert": true},
            {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false}]},
        "post_processor": null, "decoder": null,
        "model": {"type": "BPE", "dropout": null, "unk_token": "<|endoftext|>", "continuing_subword_prefix": "", "end_of_word_suffix": "</w>",
            "fuse_unk": false, "byte_fallback": false, "vocab": vocab, "merges": merges}
    });
    Tokenizer::from_bytes(v.to_string()).map_err(|e| anyhow!("CLIP's tokenizer: {e}"))
}

/// A phrase's tokens, without the start and the end (the engine puts them round it, and cuts it at 30).
pub fn tokens(text: &str) -> Result<Vec<u32>> {
    static ONE: OnceLock<Result<Tokenizer, String>> = OnceLock::new();
    let t = ONE.get_or_init(|| build().map_err(|e| e.to_string())).as_ref().map_err(|e| anyhow!("{e}"))?;
    let e = t.encode(korat_pictures::prompt::clean_text(text), false).map_err(|e| anyhow!("tokenising {text:?}: {e}"))?;
    Ok(e.get_ids().to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;


    #[test]
    fn phrases_are_cut_as_the_original_does() {
        let want: Vec<(String, Vec<u32>)> = serde_json::from_str(include_str!("../testdata/clip_tokens.json")).unwrap();
        assert!(want.len() > 30);
        for (text, ids) in want {
            assert_eq!(tokens(&text).unwrap(), ids, "{text:?}");
        }
        assert_eq!(tokens("cat").unwrap(), [2368]);
    }
}
