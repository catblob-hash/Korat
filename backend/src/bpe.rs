//! The tokenizer of a model folder that has no tokenizer.json but its older files: vocab.json, merges.txt and the added tokens in
//! tokenizer_config.json (Qwen3-TTS, Chatterbox Turbo as published), made as transformers turns its Qwen2Tokenizer into a fast one.

use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use tokenizers::Tokenizer;

/// How Qwen2 cuts a text before its merges.
const SPLIT: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Mistral's own tokenizer file.
const TEKKEN: &str = "tekken.json";

/// The file a folder's tokenizer begins with: tokenizer.json, else vocab.json, else (NemoChonk's folder) tekken.json.
pub fn file(dir: &Path) -> Option<PathBuf> {
    ["tokenizer.json", "vocab.json", TEKKEN].iter().map(|n| dir.join(n)).find(|p| p.is_file())
}

/// The tokenizer whose first file that is.
pub fn load(path: &Path) -> Result<Tokenizer> {
    let name = path.file_name().unwrap_or_default();
    load_as(path, if name == TEKKEN { "tekken" } else if name == "vocab.json" { "vocab" } else { "tokenizer" })
}

/// ... of a form: tekken (Mistral's own), vocab (vocab.json with the files beside it), tokenizer (tokenizer.json).
pub fn load_as(path: &Path, form: &str) -> Result<Tokenizer> {
    let e = |e| anyhow!("loading tokenizer {}: {e}", path.display());
    match form {
        "tekken" => return crate::tekken::read(&std::fs::read(path)?).with_context(|| path.display().to_string()),
        "vocab" => {}
        _ => return Tokenizer::from_file(path).map_err(e),
    }
    let read = |name: &str| {
        let p = path.with_file_name(name);
        std::fs::read_to_string(&p).with_context(|| p.display().to_string())
    };
    of(path, &read)
}

/// ... of files that `read` gives by their names (a folder's, or those an audio.cpp package keeps in it).
pub fn of(path: &Path, read: &dyn Fn(&str) -> Result<String>) -> Result<Tokenizer> {
    let e = |e| anyhow!("loading tokenizer {}: {e}", path.display());
    let config: Value = serde_json::from_str(&read("tokenizer_config.json")?).context("tokenizer_config.json")?;
    let class = config["tokenizer_class"].as_str().unwrap_or_default();
    let gpt2 = matches!(class, "GPT2Tokenizer" | "GPT2TokenizerFast");
    if !gpt2 && !matches!(class, "Qwen2Tokenizer" | "Qwen2TokenizerFast") {
        bail!("{} belongs to a {class}: no tokenizer.json beside it", path.display());
    }
    let vocab: Value = serde_json::from_str(&read("vocab.json")?).context("vocab.json")?;
    let merges: Vec<String> = read("merges.txt")?.lines().filter(|l| !l.starts_with("#version") && !l.trim().is_empty()).map(str::to_owned).collect();
    let mut added: Vec<(u64, Value)> = Vec::new();
    for (id, t) in config["added_tokens_decoder"].as_object().into_iter().flatten() {
        let id: u64 = id.parse().with_context(|| format!("added token {id:?}"))?;
        let flag = |k: &str| t[k].as_bool().unwrap_or(false);
        added.push((id, json!({"id": id, "content": t["content"], "single_word": flag("single_word"), "lstrip": flag("lstrip"), "rstrip": flag("rstrip"), "normalized": flag("normalized"), "special": flag("special")})));
    }
    added.sort_by_key(|a| a.0);
    let bytes = |regex: bool| json!({"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": regex});
    // (GPT-2's own cut is the one the byte level brings along; it leaves accents as they were written)
    let cut = if gpt2 { bytes(true) } else { json!({"type": "Sequence", "pretokenizers": [{"type": "Split", "pattern": {"Regex": SPLIT}, "behavior": "Isolated", "invert": false}, bytes(false)]}) };
    let whole = json!({
        "version": "1.0", "truncation": null, "padding": null,
        "added_tokens": added.into_iter().map(|a| a.1).collect::<Vec<_>>(),
        "normalizer": if gpt2 { Value::Null } else { json!({"type": "NFC"}) },
        "pre_tokenizer": cut,
        "post_processor": bytes(false),
        "decoder": bytes(false),
        "model": {"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": "", "end_of_word_suffix": "", "fuse_unk": false, "byte_fallback": false, "vocab": vocab, "merges": merges},
    });
    Tokenizer::from_bytes(serde_json::to_vec(&whole)?).map_err(e)
}

/// The letters GPT-2's byte level writes bytes with -> the bytes: printable ones as they are, the others from U+0100 on.
pub fn byte_letters() -> std::collections::HashMap<char, u8> {
    let printable = |b: u8| (33..=126).contains(&b) || (161..=172).contains(&b) || b >= 174;
    let mut next = 0x100;
    (0..=255u8).map(|b| (if printable(b) { char::from(b) } else { next += 1; char::from_u32(next - 1).unwrap() }, b)).collect()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A folder with a vocabulary of single bytes, a few merges and the tokens of Qwen3-TTS's kind.
    pub fn small(d: &Path) {
        let mut vocab = serde_json::Map::new();
        // (the bytes as ByteLevel writes them: printable ones as they are, the others from U+0100 on)
        let printable = |b: u32| (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        let (mut k, mut next) = (0, 256);
        for b in 0..256u32 {
            let c = if printable(b) { b } else { next += 1; next - 1 };
            vocab.insert(char::from_u32(c).unwrap().to_string(), json!(k));
            k += 1;
        }
        for w in ["he", "ll", "hell", "hello", "Ġw"] {
            vocab.insert(w.into(), json!(k));
            k += 1;
        }
        std::fs::create_dir_all(d).unwrap();
        std::fs::write(d.join("vocab.json"), Value::Object(vocab).to_string()).unwrap();
        std::fs::write(d.join("merges.txt"), "#version: 0.2\nh e\nl l\nhe ll\nhell o\nĠ w\n").unwrap();
        let t = |c: &str, s: bool| json!({"content": c, "lstrip": false, "normalized": false, "rstrip": false, "single_word": false, "special": s});
        let mut added = serde_json::Map::new();
        for (i, (c, s)) in [("<|endoftext|>", true), ("<|im_start|>", true), ("<|im_end|>", true), ("<|audio_start|>", true), ("<|audio_end|>", true), ("<|audio_pad|>", true), ("<asr_text>", false), ("<timestamp>", false)].iter().enumerate() {
            added.insert((k + i as i32).to_string(), t(c, *s));
        }
        std::fs::write(d.join("tokenizer_config.json"), json!({"tokenizer_class": "Qwen2Tokenizer", "added_tokens_decoder": added}).to_string()).unwrap();
    }

    #[test]
    fn the_older_files_make_a_tokenizer() {
        let d = std::env::temp_dir().join(format!("korat-bpe-{}", std::process::id()));
        small(&d);
        assert_eq!(file(&d), Some(d.join("vocab.json")));
        let t = load(&d.join("vocab.json")).unwrap();
        let ids = |s: &str| t.encode(s, false).unwrap().get_ids().to_vec();
        assert_eq!(ids("hello"), [259]);
        assert_eq!(ids("<|im_start|>hello w<|im_end|>\n"), [262, 259, 260, 263, 10]);
        // (NFC: e with an accent as one letter, however it was written)
        assert_eq!(ids("e\u{301}"), ids("é"));
        assert_eq!(t.decode(&ids("hello w你好é"), false).unwrap(), "hello w你好é");
        // the special ones drop out of a text, <asr_text> does not
        assert_eq!(t.decode(&ids("hello<asr_text><|im_end|>"), true).unwrap(), "hello<asr_text>");
        std::fs::write(d.join("tokenizer_config.json"), r#"{"tokenizer_class": "LlamaTokenizer"}"#).unwrap();
        assert!(load(&d.join("vocab.json")).unwrap_err().to_string().contains("LlamaTokenizer"));
        let _ = std::fs::remove_dir_all(&d);
    }

    /// Optional reference data in KORAT_BPE_REF.

    #[test]
    fn as_transformers_has_it() {
        let Some(d) = std::env::var_os("KORAT_BPE_REF").map(PathBuf::from) else { return };
        let t = load(&d.join("vocab.json")).unwrap();
        let all: Vec<Value> = serde_json::from_slice(&std::fs::read(d.join("bpe.json")).unwrap()).unwrap();
        for r in &all {
            let text = r["text"].as_str().unwrap();
            let ids = t.encode(text, false).unwrap().get_ids().to_vec();
            assert_eq!(json!(ids), r["ids"], "{text:?}");
            assert_eq!(t.decode(&ids, false).unwrap(), r["back"], "{text:?}");
        }
        assert!(all.len() > 1000);
    }
}
