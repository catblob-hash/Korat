//! Speech models as GGUF files: which one a file is, what its metadata say of it, its tokenizer, and the files that go with it. The engine reads the same files
//! (engine/src/core/gguf_speech.h lists the layouts); nothing here looks at a weight.

use crate::models::{self, Gguf, ModelDirs};
use crate::speech::KIND;
use crate::{gguf_lm, speech_qwen, speech_vox};
use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use tokenizers::Tokenizer;

/// The file with all of VoxCPM2 but its language model (llama.cpp's mmproj): role speech_codec.
pub const REST: &str = "voxcpm2_rest";

/// ... with all of Qwen3-TTS but its talker's layers.
pub const QWEN_REST: &str = "qwen3_tts_rest";

/// (role, family, kind), as speech.rs `recognise` has them.
pub fn recognise(g: &Gguf) -> Option<(&'static str, &'static str, &'static str)> {
    let has = |n: &str| g.tensors.iter().any(|t| t.name == n);
    match g.str("general.architecture") {
        // (audio.cpp's packages: one file with every network, the tokenizer and the settings. ACE-Music's and Drama 3's are told by their own files)
        "audiocpp" => {
            if !g.arrays.contains_key("audiocpp.tensor_names") {
                return None; // (a form with names of its own: Kokoro's of nine languages)
            }
            Some(match g.str("audiocpp.model_spec.family") {
                "qwen3_tts" => ("speech", speech_qwen::FAMILY, ""),
                "voxcpm2" => ("speech", speech_vox::FAMILY, ""),
                "voxcpm1" => ("speech", speech_vox::FAMILY, "first"),
                "omnivoice" => ("speech", "omnivoice", ""),
                "kokoro_tts" => ("speech", crate::speech_kokoro::FAMILY, ""),
                "chatterbox" => ("speech", crate::speech_chatter::FAMILY, ""),
                "chatterbox_turbo" => ("speech", crate::speech_chatter::FAMILY, "turbo"),
                _ => return None,
            })
        }
        "qwen3-tts" | "qwen3tts" if has("talker.blk.0.attn_q.weight") || has("talker.blk.0.attn_q") => Some(("speech", speech_qwen::FAMILY, qwen_kind(g))),
        // (llama.cpp's pair: the talker as a language model, the mmproj with the code predictor, the speaker encoder and the codec)
        "qwen3tts" if has("blk.0.attn_q_norm.weight") && has("output.weight") => Some(("speech", speech_qwen::FAMILY, qwen_kind(g))),
        "clip" if g.str("clip.gen.audio.projector_type") == "qwen3tts_gen" => Some(("speech_codec", QWEN_REST, "")),
        "qwen3-tts-tokenizer" if has("tok_dec.pre_conv.weight") => Some(("speech_codec", "qwen3_tts_codec", "")),
        "omnivoice-lm" if has("audio_heads.weight") => Some(("speech", "omnivoice", "")),
        "omnivoice-tokenizer" if has("fc2.weight") => Some(("speech_codec", "higgs2", "")),
        "minicpm" | "minicpm4" if has("rope_factors_short.weight") && vox(g) => Some(("speech", speech_vox::FAMILY, "")),
        // (VoxCPM.cpp's: any of the three sizes in one file)
        "llama" if !g.str("voxcpm_architecture").is_empty() => Some(("speech", speech_vox::FAMILY, if has("proj.fusion_concat.weight") { "" } else { "first" })),
        "voxcpm2" if has("ralm.output_norm.weight") => Some(("speech", speech_vox::FAMILY, "")),
        "clip" if g.str("clip.gen.audio.projector_type") == "voxcpm2_gen" => Some(("speech_codec", REST, "")),
        // (llama.cpp's pair: PL-BERT with the table of phonemes, and what stands around it with the voices)
        "kokoro" if has("token_embd_proj.weight") => Some(("speech", crate::speech_kokoro::FAMILY, "")),
        "clip" if g.str("clip.gen.audio.projector_type") == "kokoro" => Some(("speech_codec", crate::speech_kokoro::REST, "")),
        "voxcpm-acoustic" => Some(("speech_codec", REST, "")),
        _ => crate::speech_chatter::recognise_gguf(g),
    }
}

/// VoxCPM2's language model among other MiniCPMs: its name, or its sizes and vocabulary.
fn vox(g: &Gguf) -> bool {
    let n = |k: &str| g.uint(&format!("{}.{k}", g.str("general.architecture")));
    g.str("general.name").contains("VoxCPM") || (n("block_count") == Some(28) && n("embedding_length") == Some(2048) && g.tensor("token_embd.weight").is_some_and(|t| t.dims.get(1) == Some(&73448)))
}

fn qwen_type(g: &Gguf) -> String {
    let said = ["qwen3-tts.model_type", "qwen3tts.tts_model_type"].iter().map(|k| g.str(k)).find(|s| !s.is_empty()).unwrap_or("");
    if !said.is_empty() {
        return said.to_owned();
    }
    // (speech.cpp's say it in the name)
    let t = [g.str("general.finetune"), g.str("general.name"), g.str("general.basename")].join(" ").to_lowercase();
    if t.contains("custom") || !g.str("speech.voices").is_empty() || g.kv.contains_key("speech.voices") {
        "custom_voice".into()
    } else if t.contains("design") {
        "voice_design".into()
    } else {
        "base".into()
    }
}
fn qwen_kind(g: &Gguf) -> &'static str {
    match qwen_type(g).as_str() {
        "custom_voice" => "custom_voice",
        "voice_design" => "voice_design",
        _ => "base",
    }
}

/// Qwen3-TTS's config.json, as far as speech_qwen.rs reads it.
pub fn qwen_config(path: &Path) -> Result<Value> {
    if is_package(path) {
        return serde_json::from_str(&text_in(path, "config.json")?).with_context(|| path.display().to_string());
    }
    const WANT: &[&str] = &["qwen3-tts.codec.language_names", "qwen3-tts.codec.language_ids", "qwen3-tts.codec.speaker_names", "qwen3-tts.codec.speaker_ids", "qwen3-tts.codec.speaker_dialects", "qwen3-tts.languages.names", "qwen3-tts.languages.ids"];
    let g = models::read_gguf(path, WANT).ok_or_else(|| anyhow!("{}: not a readable GGUF file", path.display()))?;
    let list = |keys: &[&str]| keys.iter().find_map(|k| g.kv.get(*k).and_then(Value::as_array).cloned()).unwrap_or_default();
    let pairs = |names: &[Value], ids: &[Value]| -> Value { names.iter().zip(ids).filter_map(|(n, i)| Some((n.as_str()?.to_lowercase(), json!(i.as_i64()?)))).collect::<serde_json::Map<_, _>>().into() };
    let (langs, ids) = (list(&["qwen3-tts.codec.language_names", "qwen3tts.codec_language_names", "qwen3-tts.languages.names"]), list(&["qwen3-tts.codec.language_ids", "qwen3tts.codec_language_ids", "qwen3-tts.language_ids", "qwen3-tts.languages.ids"]));
    // (speech.cpp has the languages' codes, in the order of their ids)
    let langs = if langs.is_empty() { list(&["general.languages"]).iter().map(|c| json!(speech_qwen::language_of(c.as_str().unwrap_or("")))).collect() } else { langs };
    let mut languages = pairs(&langs, &ids);
    if languages.as_object().is_none_or(|l| l.is_empty()) {
        // (llama.cpp's pair says nothing of them: the ten of every config.json its makers published)
        languages = json!({"chinese": 2055, "english": 2050, "french": 2061, "german": 2053, "italian": 2070, "japanese": 2058, "korean": 2064, "portuguese": 2071, "russian": 2069, "spanish": 2054});
    }
    let (names, vids) = (list(&["qwen3-tts.codec.speaker_names", "speech.voices", "qwen3tts.speaker_names"]), list(&["qwen3-tts.codec.speaker_ids", "qwen3-tts.speaker_ids", "qwen3tts.speaker_ids"]));
    let mut dialects = serde_json::Map::new();
    let spoken = list(&["qwen3-tts.codec.speaker_dialects"]);
    for (n, d) in names.iter().zip(&spoken) {
        if let (Some(n), Some(d)) = (n.as_str(), d.as_str().filter(|d| !d.is_empty())) {
            dialects.insert(n.to_lowercase(), json!(d));
        }
    }
    for (n, d) in names.iter().zip(list(&["qwen3-tts.dialect_ids"])) {
        if let (Some(n), Some(d)) = (n.as_str(), d.as_i64().filter(|d| *d >= 0)) {
            // (its number alone: the two there are)
            let name = format!("{}_dialect", match d { 2062 => "sichuan", 2074 => "beijing", _ => n });
            languages[&name] = json!(d);
            dialects.insert(n.to_lowercase(), json!(name));
        }
    }
    let size = [g.str("qwen3-tts.model_size"), g.str("general.size_label")].into_iter().find(|s| !s.is_empty()).unwrap_or("");
    let wide = g.tensors.iter().find(|t| t.name.starts_with("talker.blk.0.attn_norm") || t.name == "blk.0.attn_norm.weight").is_some_and(|t| t.dims.first() == Some(&2048));
    let small = size.starts_with("0b6") || size.starts_with("0.6") || !wide;
    Ok(json!({"tts_model_type": qwen_type(&g), "tts_model_size": if small { "0b6" } else { "1b7" }, "talker_config": {"codec_language_id": languages, "spk_id": pairs(&names, &vids), "spk_is_dialect": dialects}}))
}

/// The special tokens these files have without saying that they are any (OmniVoice's converter writes no types), and what a talker's text begins with.
const MARKS: &[&str] = &["<|denoise|>", "<|lang_start|>", "<|lang_end|>", "<|instruct_start|>", "<|instruct_end|>", "<|text_start|>", "<|text_end|>", "<|im_start|>", "<|im_end|>", "<|endoftext|>"];

/// The tokenizer a file carries.
pub fn tokenizer(path: &Path) -> Result<Tokenizer> {
    if is_package(path) {
        return tokenizer_packed(path);
    }
    tokenizer_as(path, None)
}

/// The tokenizer a package keeps: tokenizer.json, or the older files of its folder.
fn tokenizer_packed(path: &Path) -> Result<Tokenizer> {
    match models::gguf_inside(path, "tokenizer.json") {
        Some(b) => Tokenizer::from_bytes(b).map_err(|e| anyhow!("the tokenizer in {}: {e}", path.display())),
        None => crate::bpe::of(path, &|n| text_in(path, n)),
    }
}

/// ... its words cut by another rule than the file says ("qwen2"), where the file has the base model's.
pub fn tokenizer_as(path: &Path, rule: Option<&str>) -> Result<Tokenizer> {
    const WANT: &[&str] = &["tokenizer.ggml.tokens", "tokenizer.ggml.token_type", "tokenizer.ggml.scores", "tokenizer.ggml.merges", "qwen3-tts.tokenizer.tokens", "qwen3-tts.tokenizer.merges"];
    let mut g = models::read_gguf(path, WANT).ok_or_else(|| anyhow!("{}: not a readable GGUF file", path.display()))?;
    for (from, to) in [("qwen3-tts.tokenizer.tokens", "tokenizer.ggml.tokens"), ("qwen3-tts.tokenizer.merges", "tokenizer.ggml.merges")] {
        if let Some(v) = g.kv.get(from).cloned() {
            g.kv.insert(to.into(), v);
        }
    }
    let Some(tokens) = g.kv.get("tokenizer.ggml.tokens").and_then(Value::as_array).cloned() else { bail!("{} carries no tokenizer: the makers' tokenizer files belong beside it", path.display()) };
    if !g.str("voxcpm_architecture").is_empty() {
        // (VoxCPM.cpp's says gpt2: it is the makers' Llama tokenizer with its merges)
        g.kv.insert("tokenizer.ggml.model".into(), json!("llama"));
    }
    let llama = g.str("tokenizer.ggml.model") == "llama";
    if !llama {
        // (all of the others are Qwen2's, but for ACE-Music's DiT, which says so: it keeps the marks on a letter with it)
        g.kv.insert("tokenizer.ggml.model".into(), json!("gpt2"));
        if rule.unwrap_or(g.str("tokenizer.ggml.pre")) != "qwen35" {
            g.kv.insert("tokenizer.ggml.pre".into(), json!("qwen2"));
        }
        if !tokens.iter().any(|t| t == "<|im_start|>") {
            bail!("{} has a vocabulary without its special tokens: the makers' tokenizer files belong beside it", path.display());
        }
    }
    let mut types: Vec<Value> = g.kv.get("tokenizer.ggml.token_type").and_then(Value::as_array).cloned().unwrap_or_default();
    types.resize(tokens.len(), json!(1));
    for (t, ty) in tokens.iter().zip(&mut types) {
        let t = t.as_str().unwrap_or("");
        if !llama && (MARKS.contains(&t) || (t.starts_with("<|") && t.ends_with("|>") && t.len() > 4)) {
            *ty = json!(3);
        }
    }
    g.kv.insert("tokenizer.ggml.token_type".into(), types.into());
    if llama {
        return letters(&g).with_context(|| path.display().to_string());
    }
    Ok(gguf_lm::of(&g).with_context(|| path.display().to_string())?.tok)
}

/// VoxCPM's: a Llama's vocabulary of letters, "\u{2581}" for a space (SentencePiece), whose pieces go together by their scores, or by the merges beside them where the scores say nothing.
fn letters(g: &Gguf) -> Result<Tokenizer> {
    let list = |k: &str| g.kv.get(&format!("tokenizer.ggml.{k}")).and_then(Value::as_array).map(Vec::as_slice).unwrap_or_default();
    let tokens: Vec<&str> = list("tokens").iter().map(|t| t.as_str().unwrap_or("")).collect();
    let ids: HashMap<&str, usize> = tokens.iter().enumerate().map(|(i, t)| (*t, i)).collect();
    let types: Vec<i64> = list("token_type").iter().map(|t| t.as_i64().unwrap_or(1)).collect();
    // (unknown, a mark, one of the user's own)
    let added: Vec<Value> = tokens.iter().zip(&types).enumerate().filter(|(_, (t, ty))| (2..=4).contains(*ty) && !t.is_empty())
        .map(|(i, (t, ty))| json!({"id": i, "content": t, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": *ty != 4})).collect();
    let scores: Vec<f64> = list("scores").iter().map(|s| s.as_f64().unwrap_or(0.0)).collect();
    let merges: Vec<[&str; 2]> = if scores.len() >= tokens.len() && scores.windows(2).any(|w| w[0] != w[1]) {
        // every way a piece is two others, the piece with the higher score first, of one piece's the longer first half
        let mut all: Vec<(f64, usize, &str, &str)> = tokens.iter().enumerate().flat_map(|(i, t)| {
            let (ids, score) = (&ids, scores[i]);
            t.char_indices().skip(1).filter_map(move |(at, _)| { let (l, r) = t.split_at(at); (ids.contains_key(l) && ids.contains_key(r)).then_some((score, at, l, r)) })
        }).collect();
        all.sort_by(|a, b| b.0.total_cmp(&a.0).then(b.1.cmp(&a.1)));
        all.into_iter().map(|m| [m.2, m.3]).collect()
    } else {
        // (the first space behind the first letter: a piece may begin with one)
        list("merges").iter().filter_map(Value::as_str).filter_map(|m| { let (b, _) = m.char_indices().nth(1)?; let at = b + m[b..].find(' ')?; Some([&m[..at], &m[at + 1..]]) })
            .filter(|[l, r]| ids.contains_key(l) && ids.contains_key(r) && ids.contains_key(format!("{l}{r}").as_str())).collect()
    };
    if tokens.is_empty() || merges.is_empty() {
        bail!("its vocabulary has neither scores nor merges: the makers' tokenizer.json belongs beside it");
    }
    let unk = g.uint("tokenizer.ggml.unknown_token_id").and_then(|i| tokens.get(i as usize).copied()).or_else(|| ids.contains_key("<unk>").then_some("<unk>"));
    let space = json!({"type": "Replace", "pattern": {"String": " "}, "content": "\u{2581}"});
    let prefix = g.kv.get("tokenizer.ggml.add_space_prefix").and_then(Value::as_bool).unwrap_or(true);
    let normalizer = if prefix { json!({"type": "Sequence", "normalizers": [{"type": "Prepend", "prepend": "\u{2581}"}, space]}) } else { space };
    let vocab: serde_json::Map<String, Value> = ids.iter().map(|(t, i)| ((*t).to_owned(), json!(i))).collect();
    let whole = json!({"version": "1.0", "truncation": null, "padding": null, "added_tokens": added, "normalizer": normalizer, "pre_tokenizer": null, "post_processor": null, "decoder": null,
        "model": {"type": "BPE", "dropout": null, "unk_token": unk, "continuing_subword_prefix": null, "end_of_word_suffix": null, "fuse_unk": true, "byte_fallback": true, "vocab": vocab, "merges": merges}});
    Tokenizer::from_bytes(serde_json::to_vec(&whole)?).map_err(|e| anyhow!("its tokenizer: {e}"))
}

/// The tokenizer of a file (tokenizer.json, vocab.json, a GGUF model), read once.
pub fn prompter(app: &crate::state::App, file: &Path) -> Result<std::sync::Arc<crate::prompt::Prompter>> {
    if models::is_gguf(file) { app.graph.of_file(file, || tokenizer(file)) } else { app.graph.prompter_plain(file) }
}

/// Whether a talker's file has the codec in it as well (speech.cpp's: its decoder, which is all that a model of named or described voices needs).
pub fn whole(model: &Path) -> bool {
    models::is_gguf(model) && models::read_gguf(model, &[]).is_some_and(|g| ["codec.pre_conv.weight", "codec.vq.first.out_proj", "codec.dec.out_conv.weight"].iter().all(|n| g.tensor(n).is_some()))
}

/// Whether this is one of audio.cpp's packages.
pub fn is_package(model: &Path) -> bool {
    models::is_gguf(model) && models::gguf(model).is_some_and(|g| g.str("general.architecture") == "audiocpp")
}

/// A network of a package by the name its tensors stand under, as the engine takes it ("FILE#audiovae_weights/").
pub fn part(model: &Path, front: &str) -> PathBuf {
    let mut p = model.as_os_str().to_owned();
    p.push("#");
    p.push(front);
    PathBuf::from(p)
}

/// A small file a package keeps, as text.
pub fn text_in(model: &Path, name: &str) -> Result<String> {
    let b = models::gguf_inside(model, name).ok_or_else(|| anyhow!("{} has no {name} in it", model.display()))?;
    String::from_utf8(b).with_context(|| format!("{name} in {}", model.display()))
}

/// Whether this is the talker of llama.cpp's pair.
pub fn is_pair(model: &Path) -> bool {
    models::is_gguf(model) && models::read_gguf(model, &[]).is_some_and(|g| g.str("general.architecture") == "qwen3tts" && g.tensor("blk.0.attn_q_norm.weight").is_some())
}

/// The file of a role and family that goes with a model: beside it, else the first of the folder.
pub fn beside(dirs: &ModelDirs, model: &Path, families: &[&str]) -> Option<PathBuf> {
    let is = |p: &Path| {
        let i = models::classify(p);
        i.role == "speech_codec" && families.contains(&i.family)
    };
    let dir = model.parent().unwrap_or(Path::new(""));
    let mut own: Vec<PathBuf> = crate::packed::list(dir).into_iter().filter(|p| crate::packed::is_file(p) && p.extension().is_some_and(|x| ["gguf", "safetensors", "pth"].iter().any(|e| x.eq_ignore_ascii_case(e)))).collect();
    own.sort();
    own.into_iter().find(|p| is(p)).or_else(|| dirs.first(KIND, is).map(|f| f.1))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// ACE-Music's planner cuts words as Qwen2 does, its DiT as Qwen3.5 does (their tokenizer.json files): a mark goes with its letter or does not.
    #[test]
    fn words_are_cut_as_the_file_says() {
        let d = std::env::temp_dir().join(format!("korat-speech-gguf-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let words = crate::gguf_lm::tests::byte_words(&["he", "ll", "hell", "hello", "m\u{cc}", "<|endoftext|>", "<|im_start|>", "<|im_end|>"]);
        let ids_by = |pre: &str, rule: Option<&str>| {
            let p = d.join(format!("{pre}.gguf"));
            crate::gguf_lm::tests::small(&p, &[("tokenizer.ggml.pre", json!(pre)), ("tokenizer.ggml.tokens", json!(words)), ("tokenizer.ggml.token_type", json!([])), ("tokenizer.ggml.merges", json!(["h e", "l l", "he ll", "hell o", "m \u{cc}"]))]);
            crate::prompt::Prompter::from_tokenizer(tokenizer_as(&p, rule).unwrap()).encode("hello m\u{303}").unwrap()
        };
        let ids = |pre: &str| ids_by(pre, None);
        // (m and a wave above it, of two bytes, the first of which has a token together with the m)
        let (space, m) = (32, u32::from(b'm'));
        assert_eq!(ids("qwen2"), [259, space, m, 0xcc, 0x83]);
        assert_eq!(ids("qwen35"), [259, space, 260, 0x83]);
        assert_eq!(ids("anything"), ids("qwen2"));
        assert_eq!(ids_by("qwen35", Some("qwen2")), ids("qwen2"));
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// audio.cpp's packages and llama.cpp's pair of Qwen3-TTS by their published headers (KORAT_CHATTER_GGUF: a folder of them, REPOSITORY/FILE; not there: nothing to look at).
    #[test]
    fn packages_have_all_in_them() {
        let Some(d) = std::env::var_os("KORAT_CHATTER_GGUF").map(PathBuf::from) else { return };
        let of = |f: &str| d.join("audio-cpp/audio.cpp-gguf").join(f);
        let ids = |p: &Path, x: &str| crate::prompt::Prompter::from_tokenizer(tokenizer(p).unwrap()).encode(x).unwrap();
        for (f, family, kind) in [("Qwen3-TTS-12Hz-1.7B-Base-GGUF/qwen3-tts-12hz-1.7b-base-q8_0_v2.gguf", speech_qwen::FAMILY, "base"), ("Qwen3-TTS-12Hz-1.7B-CustomVoice-GGUF/qwen3-tts-12hz-1.7b-customvoice-q8_0.gguf", speech_qwen::FAMILY, "custom_voice"),
            ("VoxCPM2-GGUF/voxcpm2-q8_0.gguf", speech_vox::FAMILY, ""), ("OmniVoice-GGUF/omnivoice-q8_0.gguf", "omnivoice", ""), ("Kokoro-82M-GGUF/kokoro-82m-q8_0.gguf", crate::speech_kokoro::FAMILY, ""),
            ("Chatterbox-GGUF/chatterbox-q8_0.gguf", crate::speech_chatter::FAMILY, ""), ("Chatterbox-Turbo-GGUF/chatterbox-turbo-q8_0.gguf", crate::speech_chatter::FAMILY, "turbo")] {
            let i = models::classify(&of(f));
            assert_eq!((i.role, i.family, i.kind), ("speech", family, kind), "{f}: {}", i.what);
            assert!(is_package(&of(f)), "{f}");
        }
        let base = of("Qwen3-TTS-12Hz-1.7B-Base-GGUF/qwen3-tts-12hz-1.7b-base-q8_0_v2.gguf");
        assert_eq!(ids(&base, "<|im_start|>assistant\nHello, w\u{f6}rld!")[..3], [151644, 77091, 198]);
        assert_eq!(qwen_config(&base).unwrap()["talker_config"]["codec_language_id"]["english"], json!(2050));
        assert_eq!(ids(&of("OmniVoice-GGUF/omnivoice-q8_0.gguf"), "<|text_start|>").len(), 1);
        assert!(ids(&of("VoxCPM2-GGUF/voxcpm2-q8_0.gguf"), "Hello there").len() > 1);
        let k = crate::speech_kokoro::can(&of("Kokoro-82M-GGUF/kokoro-82m-q8_0.gguf"));
        assert!(k["voices"].as_array().unwrap().len() > 50 && k["voices"][0] == "af_heart", "{k}");
        // (the pair says nothing of its languages: the makers' ten)
        let pair = d.join("ggml-org/Qwen3-TTS-12Hz-1.7B-Base-GGUF/Qwen3-TTS-12Hz-1.7B-Base-Q8_0.gguf");
        assert!(is_pair(&pair) && qwen_config(&pair).unwrap()["talker_config"]["codec_language_id"].as_object().unwrap().len() == 10);
        assert_eq!(ids(&pair, "<|im_start|>assistant\n"), [151644, 77091, 198]);
        assert_eq!(models::classify(&pair.with_file_name("mmproj-Qwen3-TTS-12Hz-1.7B-Base-Q8_0.gguf")).family, QWEN_REST);
        // VoxCPM.cpp's files: which size, and the tokens those of the makers' tokenizer
        let v = of("VoxCPM2-GGUF/voxcpm2-q8_0.gguf");
        for (f, kind) in [("bluryar/VoxCPM-GGUF/voxcpm2-q8_0.gguf", ""), ("bluryar/VoxCPM-GGUF/voxcpm1.5-q8_0.gguf", "first"), ("bluryar/VoxCPM-GGUF/voxcpm-0.5b-q8_0.gguf", "first"), ("ggml-org/VoxCPM2-GGUF/VoxCPM2-Q8_0.gguf", ""),
            ("DennisHuang648/VoxCPM2-GGUF/VoxCPM2-BaseLM-Q8_0.gguf", "")] {
            let p = d.join(f);
            let i = models::classify(&p);
            assert_eq!((i.role, i.family, i.kind), ("speech", speech_vox::FAMILY, kind), "{f}: {}", i.what);
            let [a, b] = [&p, &v].map(|p| crate::prompt::Prompter::from_tokenizer(tokenizer(p).unwrap()));
            for x in ["Hello, w\u{f6}rld! \u{4f60}\u{597d}\u{ff0c}\u{4e16}\u{754c}\u{3002}1234", "(slowly)It's 3 o'clock, so what?"] {
                assert_eq!(a.encode_by_letter(x).unwrap(), b.encode_by_letter(x).unwrap(), "{f}: {x:?}");
            }
        }
        assert_eq!(models::classify(&of("VoxCPM1-GGUF/voxcpm-0.5b-q8_0-audiovae-f16.gguf")).kind, "first");
        // Drama 3 cut down, its small files as strings
        let cut = d.join("17slever17/Drama-3-RU-EN-17B-104E-NVFP4/Drama-3-RU-EN-17B-104E-NVFP4.gguf");
        assert_eq!(models::classify(&cut).family, crate::speech_fish::FAMILY);
        assert!(Tokenizer::from_bytes(models::gguf_inside(&cut, "tokenizer.json").unwrap()).unwrap().token_to_id("<|semantic:0|>").is_some());
        let l = qwen_config(&d.join("librellama/qwen3-tts-GGUF/qwen3-tts-1.7b-q8_0.gguf")).unwrap();
        assert_eq!(l["talker_config"]["codec_language_id"]["russian"], json!(2069));
    }

    /// Optional reference data in KORAT_SPEECH_GGUF.
    #[test]
    fn published_files_say_what_they_are() {
        let Some(d) = std::env::var_os("KORAT_SPEECH_GGUF").map(PathBuf::from) else { return };
        let of = |f: &str| models::classify(&d.join(f));
        for (f, role, family, kind) in [
            ("Serveurperso--Qwen3-TTS-GGUF--qwen-talker-1.7b-base-Q4_K_M.gguf", "speech", speech_qwen::FAMILY, "base"),
            ("Serveurperso--Qwen3-TTS-GGUF--qwen-talker-0.6b-customvoice-Q8_0.gguf", "speech", speech_qwen::FAMILY, "custom_voice"),
            ("Serveurperso--Qwen3-TTS-GGUF--qwen-tokenizer-12hz-Q8_0.gguf", "speech_codec", "qwen3_tts_codec", ""),
            ("sakasegawa--Qwen3-TTS-12Hz-1.7B-CustomVoice-GGUF--Qwen3-TTS-12Hz-1.7B-CustomVoice-Q4_K.gguf", "speech", speech_qwen::FAMILY, "custom_voice"),
            ("cstr--qwen3-tts-1.7b-voicedesign-GGUF--qwen3-tts-12hz-1.7b-voicedesign-q8_0.gguf", "speech", speech_qwen::FAMILY, "voice_design"),
            ("Serveurperso--OmniVoice-GGUF--omnivoice-base-Q8_0.gguf", "speech", "omnivoice", ""),
            ("Serveurperso--OmniVoice-GGUF--omnivoice-tokenizer-Q8_0.gguf", "speech_codec", "higgs2", ""),
            ("ggml-org--VoxCPM2-GGUF--VoxCPM2-Q8_0.gguf", "speech", speech_vox::FAMILY, ""),
            ("ggml-org--VoxCPM2-GGUF--mmproj-VoxCPM2-BF16.gguf", "speech_codec", REST, ""),
            ("DennisHuang648--VoxCPM2-GGUF--VoxCPM2-BaseLM-Q8_0.gguf", "speech", speech_vox::FAMILY, ""),
            ("DennisHuang648--VoxCPM2-GGUF--VoxCPM2-Acoustic-F16.gguf", "speech_codec", REST, ""),
            ("cstr--voxcpm2-GGUF--voxcpm2-q8_0.gguf", "speech", speech_vox::FAMILY, ""),
        ] {
            let i = of(f);
            assert_eq!((i.role, i.family, i.kind), (role, family, kind), "{f}: {}", i.what);
        }
        // the voices and languages, as the makers' config.json has them
        let c = qwen_config(&d.join("Serveurperso--Qwen3-TTS-GGUF--qwen-talker-0.6b-customvoice-Q8_0.gguf")).unwrap();
        let k = &c["talker_config"];
        assert_eq!((&c["tts_model_size"], &k["spk_id"]["vivian"], &k["spk_is_dialect"]["eric"], &k["codec_language_id"]["sichuan_dialect"], k["spk_id"].as_object().unwrap().len()), (&json!("0b6"), &json!(3065), &json!("sichuan_dialect"), &json!(2062), 9));
        let s = qwen_config(&d.join("sakasegawa--Qwen3-TTS-12Hz-1.7B-CustomVoice-GGUF--Qwen3-TTS-12Hz-1.7B-CustomVoice-Q4_K.gguf")).unwrap();
        let o = &s["talker_config"];
        assert_eq!((&s["tts_model_type"], &s["tts_model_size"], &o["spk_id"], &o["spk_is_dialect"]), (&json!("custom_voice"), &json!("1b7"), &k["spk_id"], &json!({"eric": "sichuan_dialect", "dylan": "beijing_dialect"})));
        assert_eq!(o["codec_language_id"], k["codec_language_id"]);
        // the tokens, against the makers' own tokenizer (KORAT_SPEECH_TOK: their folders)
        let Some(t) = std::env::var_os("KORAT_SPEECH_TOK").map(PathBuf::from) else { return };
        let texts = ["<|im_start|>assistant\nHello, wörld! 你好，世界。1234<|im_end|>\n", "It's 3 o'clock\n\n  so what?", "これは　テスト です", "<|text_start|>a [laughter] b<|text_end|>"];
        for (f, own) in [("Serveurperso--Qwen3-TTS-GGUF--qwen-talker-1.7b-base-Q4_K_M.gguf", "omnivoice/tokenizer.json"), ("sakasegawa--Qwen3-TTS-12Hz-1.7B-CustomVoice-GGUF--Qwen3-TTS-12Hz-1.7B-CustomVoice-Q4_K.gguf", "omnivoice/tokenizer.json"),
            ("Serveurperso--OmniVoice-GGUF--omnivoice-base-Q8_0.gguf", "omnivoice/tokenizer.json")] {
            let (a, b) = (crate::prompt::Prompter::from_tokenizer(tokenizer(&d.join(f)).unwrap()), crate::prompt::Prompter::load_plain(&t.join(own)).unwrap());
            // (Qwen3-TTS's ids as OmniVoice's tokenizer has them, a Qwen one with tokens of its own)
            for x in texts.into_iter().filter(|x| !(own.starts_with("omnivoice") && !f.contains("omnivoice") && x.contains("text_start"))) {
                assert_eq!(a.encode(x).unwrap(), b.encode(x).unwrap(), "{f}: {x:?}");
            }
        }
        // (VoxCPM2's: the scores of the one file, the merges of the other)
        let [a, b] = ["ggml-org--VoxCPM2-GGUF--VoxCPM2-Q8_0.gguf", "DennisHuang648--VoxCPM2-GGUF--VoxCPM2-BaseLM-Q8_0.gguf"].map(|f| crate::prompt::Prompter::from_tokenizer(tokenizer(&d.join(f)).unwrap()));
        for x in ["Hello, wörld! 你好，世界。1234", "(slowly)It's 3 o'clock, so what?", "这是一个很长的句子，中英 mixed", "これは テスト です😀"] {
            let t = a.encode_by_letter(x).unwrap();
            assert!(t == b.encode_by_letter(x).unwrap() && t.len() > 5, "{x:?}");
        }
        assert!(tokenizer(&d.join("cstr--voxcpm2-GGUF--voxcpm2-q8_0.gguf")).is_err_and(|e| e.to_string().contains("carries no tokenizer")));
    }
}
