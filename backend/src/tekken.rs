//! Mistral's own tokenizer file, tekken.json (NemoChonk's), made a tokenizer as transformers does it (its MistralConverter).

use anyhow::{anyhow, Result};
use serde_json::{json, Value};
use std::collections::HashMap;
use tokenizers::Tokenizer;

/// A tekken.json: special tokens first, then the vocabulary by rank.
pub fn read(file: &[u8]) -> Result<Tokenizer> {
    use base64::Engine as _;
    let v: Value = serde_json::from_slice(file)?;
    let config = &v["config"];
    let (special, all) = (config["default_num_special_tokens"].as_u64().unwrap_or(1000) as usize, config["default_vocab_size"].as_u64().unwrap_or(131072) as usize);
    let pattern = config["pattern"].as_str().ok_or_else(|| anyhow!("no config.pattern"))?;
    let words: Vec<Vec<u8>> = v["vocab"]
        .as_array()
        .ok_or_else(|| anyhow!("no vocab"))?
        .iter()
        .take(all.saturating_sub(special))
        .map(|w| Ok(base64::engine::general_purpose::STANDARD.decode(w["token_bytes"].as_str().unwrap_or_default())?))
        .collect::<Result<_>>()?;
    let rank: HashMap<&[u8], usize> = words.iter().enumerate().map(|(i, w)| (w.as_slice(), i)).collect();
    // (the bytes as ByteLevel writes them: printable ones as they are, the others from U+0100 on)
    let mut letters = ['\0'; 256];
    let mut next = 256u32;
    for b in 0..256u32 {
        let printable = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        letters[b as usize] = char::from_u32(if printable { b } else { next += 1; next - 1 }).unwrap_or(' ');
    }
    let text = |w: &[u8]| w.iter().map(|b| letters[*b as usize]).collect::<String>();
    // a merge for every way a word is two others, by its rank, then the halves'
    let mut merges: Vec<[String; 2]> = Vec::new();
    for w in &words {
        let mut own: Vec<(usize, usize, usize)> = (1..w.len()).filter_map(|k| Some((*rank.get(&w[..k])?, *rank.get(&w[k..])?, k))).collect();
        own.sort();
        merges.extend(own.into_iter().map(|(_, _, k)| [text(&w[..k]), text(&w[k..])]));
    }
    let named: HashMap<u64, &str> = v["special_tokens"].as_array().into_iter().flatten().filter_map(|t| Some((t["rank"].as_u64()?, t["token_str"].as_str()?))).collect();
    let names: Vec<String> = (0..special).map(|i| named.get(&(i as u64)).map_or_else(|| format!("<SPECIAL_{i}>"), |s| s.to_string())).collect();
    let vocab: serde_json::Map<String, Value> = names.iter().cloned().chain(words.iter().map(|w| text(w))).enumerate().map(|(i, w)| (w, json!(i))).collect();
    let added: Vec<Value> = names.iter().enumerate().map(|(i, s)| json!({"id": i, "content": s, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true})).collect();
    let whole = json!({
        "version": "1.0", "truncation": null, "padding": null, "added_tokens": added, "normalizer": null,
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": pattern}, "behavior": "Isolated", "invert": false},
            {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false}]},
        "post_processor": null,
        "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
        "model": {"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null, "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false, "ignore_merges": true,
                  "vocab": vocab, "merges": merges},
    });
    Tokenizer::from_bytes(serde_json::to_vec(&whole)?).map_err(|e| anyhow!("{e}"))
}
