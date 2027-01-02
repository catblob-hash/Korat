//! GGUF shard names and tokenizers used by the speech models.
//! Language model descriptions are supplied by the language plugin.

use crate::models::{self, Gguf};
#[cfg(test)]
use crate::template::Template;
use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use tokenizers::Tokenizer;

#[cfg(test)]
use crate::llm_config::{CHONK, MUSE};

/// llama.cpp's architectures korat-llm runs, and the `model_type` each is.
#[cfg(test)]
const ARCHS: &[(&str, &str)] = &[
    ("qwen35", "qwen3_5"), ("qwen35moe", "qwen3_5_moe"),
    // (Qwen4 and Qwen3.8-Flash-Next)
    ("qwen4exp", "qwen4_moe"), ("qwen3next", "qwen3_next"),
    ("nemochonk", CHONK), ("muse-glimmer", MUSE),
];

/// ggml types with one to two bits a weight as Bonsai's files have them: the engine multiplies with them as they are, and only so.
/// (Q2_0, 42, also stands among the types of other models' files: there it is one like the others.)
#[cfg(test)]
const LOW: &[u32] = &[41, 42, 142, 143];
#[cfg(test)]
const LOW_ARCHS: &[&str] = &["qwen35"];

/// The language model file a path means: a GGUF file itself (of a split one its first part), or the one GGUF model of a folder that has no
/// weights of another kind (an `mmproj` beside it is no model). None: not that.
#[cfg(test)]
pub fn file(p: &Path) -> Option<PathBuf> {
    let is = |p: &Path| p.extension().is_some_and(|x| x.eq_ignore_ascii_case("gguf")) && models::gguf(p).is_some_and(|g| g.is_llm());
    if crate::packed::is_file(p) {
        return is(p).then(|| p.to_owned());
    }
    if !p.is_dir() || crate::bare_lm::weights_in(p).is_some() {
        return None;
    }
    let mut all: Vec<PathBuf> = crate::packed::list(p).into_iter().filter(|p| is(p) && !named(p, "mtp-") && part(p).is_none_or(|(n, _)| n == 1)).collect();
    if all.len() == 1 { all.pop() } else { None }
}

/// Whether a file's name begins so.
#[cfg(test)]
fn named(p: &Path, with: &str) -> bool {
    p.file_name().is_some_and(|n| n.to_string_lossy().starts_with(with))
}

/// The GGUF files beside a model's file whose names have `with` in them (a file in parts lies in a folder below the others; a next-token layer in a
/// folder `mtp`), as korat-llm looks for them.
#[cfg(test)]
fn beside(p: &Path, with: &str) -> Vec<PathBuf> {
    let at = p.parent().unwrap_or(Path::new("."));
    let mut dirs = vec![at.to_owned()];
    dirs.extend(at.parent().map(Path::to_owned));
    dirs.extend([at.join("mtp"), at.join("../mtp")]);
    for d in dirs {
        let mut v: Vec<PathBuf> = crate::packed::list(d).into_iter().filter(|p| p.extension().is_some_and(|x| x == "gguf") && p.file_name().is_some_and(|n| n.to_string_lossy().contains(with))).collect();
        v.sort();
        if !v.is_empty() {
            return v;
        }
    }
    Vec::new()
}

/// What a NemoChonk's file has beside it: the encoder of its pictures, as the `vision_encoder` of Mistral's params.json, and whether there is a
/// next-token layer (in the file itself, or in an mtp-*.gguf).
#[cfg(test)]
fn chonk(p: &Path, g: &Gguf) -> (Option<Value>, bool) {
    let see = |p: &PathBuf| {
        let m = models::gguf(p).filter(|m| m.str("clip.projector_type") == "pixtral")?;
        let n = |k: &str| m.uint(&format!("clip.vision.{k}"));
        Some(json!({"patch_size": n("patch_size"), "spatial_merge_size": n("spatial_merge_size"), "max_image_size": n("preproc_image_size"), "image_token_id": 10}))
    };
    let next = |g: &Gguf| g.tensors.iter().any(|t| t.name.ends_with(".nextn.eh_proj.weight"));
    (beside(p, "mmproj").iter().find_map(see), next(g) || beside(p, "mtp-").iter().filter_map(|p| models::gguf(p)).any(|g| g.str("general.architecture") == CHONK && next(&g)))
}

/// What a Muse Glimmer's file has beside it: the encoder of its pictures, as its makers' config.json has it, and which of the two it belongs to (1.5: `muse-glimmer-1.5`).
#[cfg(test)]
fn muse(p: &Path) -> Option<Value> {
    let m = models::gguf(&models::mmproj_for(p)?)?;
    // (the makers' own file has it under the second name)
    let v = match ["clip.projector_type", "clip.vision.projector_type"].map(|k| m.str(k)).into_iter().find(|t| !t.is_empty())? {
        "muse-glimmer-1.5" => json!({"use_ij_pos_encoding": true, "video_compression_ratio": 4}),
        "muse-glimmer" => json!({}),
        _ => return None,
    };
    let mut c = json!({"model_type": "muse_glimmer_vision", "patch_size": m.uint("clip.vision.patch_size").unwrap_or(14), "merge_size": m.uint("clip.vision.spatial_merge_size").unwrap_or(2), "patch_temporal": 2});
    c.as_object_mut()?.extend(v.as_object()?.clone());
    Some(c)
}

/// [`config`] of a file, and what lies beside it.
#[cfg(test)]
pub fn config_of(p: &Path) -> Option<Value> {
    let g = models::gguf(p)?;
    let mut c = config(&g)?;
    if c["model_type"] == CHONK {
        let (sees, next) = chonk(p, &g);
        c["num_nextn_predict_layers"] = json!(u32::from(next));
        if let Some(v) = sees {
            c["image_token_id"] = json!(10);
            c["vision_config"] = v;
        }
    }
    if c["model_type"] == MUSE {
        if let Some(v) = muse(p) {
            (c["image_token_id"], c["video_token_id"], c["vision_config"]) = (json!(200092), json!(200091), v);
        }
    }
    Some(c)
}

/// The next-token layer beside a model that has none: `mtp-*.gguf` in its folder or in `MTP/` there, of the same architecture and width (korat-llm finds the same: engine llm/mtp.cpp).
#[cfg(test)]
pub fn layer_beside(p: &Path, g: &Gguf) -> bool {
    let dir = p.parent().unwrap_or(Path::new(""));
    let like = |f: &Path| {
        f.file_name().is_some_and(|n| n.to_string_lossy().starts_with("mtp-"))
            && f.extension().is_some_and(|x| x == "gguf")
            && models::gguf(f).is_some_and(|m| m.has_layer() && m.str("general.architecture") == g.str("general.architecture") && m.hidden() == g.hidden())
    };
    [dir.to_owned(), dir.join("MTP")].iter().flat_map(crate::packed::list).any(|p| like(&p))
}

/// The hidden size of a folder's language model (`text_config` or the file itself), and of a drafter's folder.
#[cfg(test)]
fn width(dir: &Path) -> Option<(Value, u64)> {
    let c: Value = serde_json::from_slice(&std::fs::read(dir.join("config.json")).ok()?).ok()?;
    let h = c["text_config"]["hidden_size"].as_u64().or_else(|| c["hidden_size"].as_u64())?;
    Some((c, h))
}

/// Whether a folder is a block drafter's (its config.json has a `dflash_config`): no model by itself.
#[cfg(test)]
pub fn drafter_folder(dir: &Path) -> bool {
    width(dir).is_some_and(|(c, _)| c["dflash_config"].is_object())
}

/// What Muse Glimmer's makers call a drafter's folder: the model's name with this behind it.
#[cfg(test)]
pub const ASSISTANT: &str = "-assistant";

/// The DFlash 2 drafters for a model: files and folders with `dflash` in their names, folders called `..-assistant`, in its own folder, in `MTP/` there (those korat-llm finds by itself, engine llm/dflash.cpp: first),
/// and beside the folder, made for a model as wide. A width alone does not say for which model a drafter was made: the names tell the user.
#[cfg(test)]
pub fn drafters(model: &Path) -> Vec<PathBuf> {
    let (dir, hidden) = match file(model) {
        Some(f) => (f.parent().unwrap_or(Path::new("")).to_owned(), models::gguf(&f).and_then(|g| g.hidden())),
        // (one file of weights: its folder is where a file's drafters lie)
        None if crate::packed::is_file(model) => (model.parent().unwrap_or(Path::new("")).to_owned(), crate::bare_lm::known(model).and_then(|b| b.config["text_config"]["hidden_size"].as_u64())),
        None => (model.to_owned(), width(model).map(|w| w.1)),
    };
    let fits = |p: &Path| {
        p.file_name().map(|n| n.to_string_lossy().to_lowercase()).is_some_and(|n| n.contains("dflash") || n.ends_with(ASSISTANT))
            && if p.is_dir() {
                width(p).is_some_and(|(c, h)| Some(h) == hidden && c["dflash_config"]["selector_rank"].as_u64().is_some_and(|r| r > 0))
            } else {
                p.extension().is_some_and(|x| x == "gguf") && models::gguf(p).is_some_and(|g| g.drafts_for(hidden))
            }
    };
    let mut out = Vec::new();
    for d in [Some(dir.clone()), Some(dir.join("MTP")), dir.parent().map(Path::to_owned)].into_iter().flatten() {
        let mut here: Vec<PathBuf> = crate::packed::list(d).into_iter().filter(|p| fits(p) && !out.contains(p)).collect();
        here.sort();
        out.extend(here);
    }
    out
}

/// `…-00002-of-00003.gguf`: (2, 3), a part of a file that was split (gguf-split).
pub fn part(p: &Path) -> Option<(u32, u32)> {
    let s = p.file_stem()?.to_str()?;
    let (head, of) = s.rsplit_once("-of-")?;
    let (_, no) = head.rsplit_once('-')?;
    let n = |s: &str| (s.len() == 5).then(|| s.parse::<u32>().ok()).flatten();
    Some((n(no)?, n(of)?))
}

/// The parts of a split file, by its first (one: the file).
pub fn parts(first: &Path) -> Vec<PathBuf> {
    let Some((_, of)) = part(first) else { return vec![first.to_owned()] };
    let name = first.file_name().unwrap_or_default().to_string_lossy().into_owned();
    let stem = &name[..name.len() - "00001-of-00001.gguf".len()];
    (1..=of).map(|n| first.with_file_name(format!("{stem}{n:05}-of-{of:05}.gguf"))).collect()
}

/// Whether the weights have one to two bits and stay so.
#[cfg(test)]
pub fn low(g: &Gguf) -> bool {
    LOW_ARCHS.contains(&g.str("general.architecture")) && g.tensors.iter().any(|t| LOW.contains(&t.ty))
}

/// The bytes of the file (all its parts).
#[cfg(test)]
pub fn bytes(p: &Path) -> u64 {
    parts(p).iter().map(crate::packed::len).sum()
}

/// config.json as the metadata say it: what this program asks of a model (llm_config.rs). None: no language model korat-llm runs.
#[cfg(test)]
pub fn config(g: &Gguf) -> Option<Value> {
    let arch = g.str("general.architecture");
    let mt = ARCHS.iter().find(|a| a.0 == arch)?.1;
    let key = |k: &str| format!("{arch}.{k}");
    let n = |k: &str| g.uint(&key(k));
    let f = |k: &str| g.kv.get(&key(k)).and_then(Value::as_f64);
    let heads = n("attention.head_count")?;
    let hidden = n("embedding_length")?;
    // (heads of K and V by layer, too; llama.cpp's own default for the width of a head)
    let kv = g.kv.get(&key("attention.head_count_kv")).and_then(|v| v.as_u64().or_else(|| v.as_array()?.first()?.as_u64())).unwrap_or(heads);
    let mut c = json!({
        "model_type": mt, "hidden_size": hidden, "num_attention_heads": heads, "num_key_value_heads": kv,
        "head_dim": n("attention.key_length").unwrap_or(hidden / heads.max(1)),
        "num_hidden_layers": n("block_count")? - n("nextn_predict_layers").unwrap_or(0).min(n("block_count")?),
        "vocab_size": g.tensor("token_embd.weight").and_then(|t| t.dims.get(1).copied()).or(n("vocab_size")),
        "intermediate_size": n("feed_forward_length"), "max_position_embeddings": n("context_length"), "rms_norm_eps": f("attention.layer_norm_rms_epsilon"),
        "eos_token_id": g.uint("tokenizer.ggml.eos_token_id"),
    });
    if let Some(e) = n("expert_count").filter(|e| *e > 0) {
        c["num_experts"] = json!(e);
        c["num_experts_per_tok"] = json!(n("expert_used_count"));
    }
    Some(c)
}

/// Why korat-llm does not run a GGUF language model (None: nothing against it that can be seen from here).
#[cfg(test)]
pub fn refused(p: &Path) -> Option<String> {
    let g = models::gguf(p)?;
    let arch = g.str("general.architecture");
    if !ARCHS.iter().any(|a| a.0 == arch) {
        return Some(format!("its architecture {arch} is not supported"));
    }
    for part in parts(p) {
        let Some(h) = models::gguf(&part) else { return Some(format!("{} is missing (an unfinished download?)", part.file_name().unwrap_or_default().to_string_lossy())) };
        if let Some(t) = h.tensors.iter().find(|t| models::ggml_type(t.ty).is_none()) {
            return Some(format!("its weights of ggml type {} are not supported", t.ty));
        }
        if crate::packed::len(&part) < h.data_end() {
            return Some("the file is not complete (an unfinished download?)".into());
        }
    }
    if arch == CHONK && g.tensor("blk.0.attn_norm.weight").is_none() {
        return Some("it is the next-token layer alone: put it beside the model's file".into());
    }
    if !LOW_ARCHS.contains(&arch) && g.tensors.iter().any(|t| t.ty != 42 && LOW.contains(&t.ty)) {
        return Some(format!("weights of one or two bits are not supported in the architecture {arch}"));
    }
    // (its n-gram table is a part of its own; some makers keep one file of it for all their sizes, to be named as the last part)
    if arch == "qwen4exp" && g.uint("qwen4exp.ple.ngram_size").is_some() && !parts(p).iter().filter_map(|p| models::gguf(p)).any(|h| h.tensor("per_layer_token_embd.weight").is_some()) {
        return Some("its n-gram table (per_layer_token_embd) is missing".into());
    }
    pre(&g).err().map(|e| e.to_string())
}

// ------------------------------------------------------------------ the tokenizer

/// How a vocabulary cuts a text (tokenizer.ggml.pre): into bytes, by these expressions one after the other, then merged.
struct Pre {
    names: &'static [&'static str],
    cut: &'static [&'static str],
    /// a word that is a token is that token, whatever the merges make of it
    whole: bool,
    nfc: bool,
}

const GPT2: &str = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)";
const QWEN2: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
pub(crate) const QWEN35: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const TEKKEN: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";
/// (NemoChonk: digits by threes from a number's end)
const TEKKEN_NUM3: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const O200K: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";
/// The pre-tokenizers by the names converters give them (llama-vocab.cpp `load`, `llama_vocab_get_bpe_pre`).
const PRES: &[Pre] = &[
    Pre { names: &["qwen2"], cut: &[QWEN2], whole: false, nfc: true },
    Pre { names: &["qwen35"], cut: &[QWEN35], whole: false, nfc: true },
    Pre { names: &["qwen4"], cut: &[QWEN35], whole: true, nfc: false },
    Pre { names: &["tekken", "pixtral"], cut: &[TEKKEN], whole: true, nfc: false },
    Pre { names: &["tekken-num3"], cut: &[TEKKEN_NUM3], whole: true, nfc: false },
    // (Muse Glimmer: `inkling2` in its makers' files. Older ones say `llama4`, whose words are cut the same; its tokenizer.json takes a word that is a token whole)
    Pre { names: &["inkling2", "llama4"], cut: &[O200K], whole: true, nfc: false },
    Pre { names: &["default", ""], cut: &[r"[\p{P}\$\+<=>\^~\|]+", GPT2, r"\p{N}+", r"[0-9][0-9][0-9]"], whole: false, nfc: false },
];

fn pre(g: &Gguf) -> Result<&'static Pre> {
    let pre = g.str("tokenizer.ggml.pre");
    match g.str("tokenizer.ggml.model") {
        "gpt2" => PRES.iter().find(|p| p.names.contains(&pre)).ok_or_else(|| anyhow!("its tokenizer of the kind {pre} is not supported")),
        "" => bail!("it has no tokenizer (tokenizer.ggml.model)"),
        t => bail!("its tokenizer of the kind {t} is not supported"),
    }
}

/// Tokens that end a generation wherever a vocabulary has them, by their text (llama-vocab.cpp `load`, special_eog_ids), and those
/// that fill in the middle of a text and end it too.
const ENDS: &[&str] = &["<|im_end|>", "<|endoftext|>", "</s>", "<|eot|>"];
const FILLS: &[(&str, &[&str])] = &[
    ("tokenizer.ggml.fim_pad_token_id", &["<|fim_pad|>"]),
    ("tokenizer.ggml.fim_rep_token_id", &["<|repo_name|>"]),
    ("tokenizer.ggml.fim_sep_token_id", &["<|file_sep|>"]),
];

/// A speech model's tokenizer.
pub struct Lm {
    pub tok: Tokenizer,
}

// (types of tokens: tokenizer.ggml.token_type)
const UNKNOWN: i64 = 2;
const CONTROL: i64 = 3;
const OWN: i64 = 4;

/// A file's chat templates (None: a base model).
#[cfg(test)]
pub fn template(p: &Path) -> Result<Option<Template>> {
    let at = || format!("{}: its chat template", p.display());
    let beside = crate::bare_lm::beside(p, "chat_template.jinja");
    let g = models::read_gguf(p, &["tokenizer.ggml.tokens", "tokenizer.chat_templates"]).ok_or_else(|| anyhow!("{}: not a readable GGUF file", p.display()))?;
    let (mut templates, specials) = chat(&g);
    // (one that lies beside the file goes before its own)
    if let Ok(t) = std::fs::read_to_string(&beside) {
        templates = vec![("default".to_owned(), t)];
    }
    if templates.is_empty() && g.str("general.architecture") == "muse-glimmer" {
        templates.push(("default".to_owned(), crate::template::MUSE.to_owned()));
    }
    if templates.is_empty() { Ok(None) } else { Template::new(templates, specials, crate::jinja::wall).with_context(at).map(Some) }
}

/// The templates by name ("default", "tool_use": `tokenizer.chat_template`, and named ones), and bos_token, eos_token, .. as they read them.
#[allow(clippy::type_complexity)]
#[cfg(test)]
fn chat(g: &Gguf) -> (Vec<(String, String)>, Vec<(String, String)>) {
    let list = |k: &str| g.kv.get(k).and_then(Value::as_array).map(Vec::as_slice).unwrap_or_default();
    let mut templates: Vec<(String, String)> = Vec::new();
    if let Some(t) = g.kv.get("tokenizer.chat_template").and_then(Value::as_str) {
        templates.push(("default".into(), t.into()));
    }
    for n in list("tokenizer.chat_templates").iter().filter_map(Value::as_str) {
        if let Some(t) = g.kv.get(&format!("tokenizer.chat_template.{n}")).and_then(Value::as_str).filter(|_| n != "default") {
            templates.push((n.into(), t.into()));
        }
    }
    if templates.len() == 1 {
        templates[0].0 = "default".into();
    }
    let tokens = list("tokenizer.ggml.tokens");
    let specials = [("bos_token", "bos"), ("eos_token", "eos"), ("unk_token", "unknown"), ("pad_token", "padding"), ("sep_token", "seperator"), ("mask_token", "mask")];
    let specials = specials.into_iter().filter_map(|(k, n)| {
        let i = g.uint(&format!("tokenizer.ggml.{n}_token_id"))?;
        Some((k.to_owned(), tokens.get(usize::try_from(i).ok()?)?.as_str()?.to_owned()))
    });
    (templates, specials.collect())
}

pub fn read(p: &Path) -> Result<Lm> {
    let g = models::read_gguf(p, &["tokenizer.ggml.tokens", "tokenizer.ggml.token_type", "tokenizer.ggml.merges"])
        .ok_or_else(|| anyhow!("{}: not a readable GGUF file", p.display()))?;
    of(&g).with_context(|| p.display().to_string())
}

pub(crate) fn of(g: &Gguf) -> Result<Lm> {
    let pre = pre(g)?;
    let list = |k: &str| g.kv.get(k).and_then(Value::as_array);
    let tokens: Vec<String> = list("tokenizer.ggml.tokens")
        .ok_or_else(|| anyhow!("no tokenizer.ggml.tokens"))?
        .iter()
        .enumerate()
        .map(|(i, t)| t.as_str().filter(|t| !t.is_empty()).map(str::to_owned).unwrap_or_else(|| format!("[EMPTY_{i}]")))
        .collect();
    let ids: HashMap<&str, u32> = tokens.iter().enumerate().map(|(i, t)| (t.as_str(), i as u32)).collect();
    if ids.len() != tokens.len() {
        bail!("its vocabulary has a token twice");
    }
    let mut types: Vec<i64> = list("tokenizer.ggml.token_type").map(|l| l.iter().map(|t| t.as_i64().unwrap_or(1)).collect()).unwrap_or_default();
    types.resize(tokens.len(), 1);

    // the special tokens: those the file names, those llama.cpp knows by their text
    let id = |k: &str| g.uint(k).map(|v| v as u32).filter(|i| (*i as usize) < tokens.len());
    let eos = id("tokenizer.ggml.eos_token_id");
    for t in ENDS {
        if let Some(i) = ids.get(t).filter(|i| *t != "</s>" || types[**i as usize] == CONTROL || eos == Some(**i)) {
            types[*i as usize] = CONTROL;
        }
    }
    for (k, texts) in FILLS {
        let named = id(k);
        if let Some(i) = named.or_else(|| texts.iter().find_map(|t| ids.get(t).copied())) {
            if named.is_none() {
                types[i as usize] = CONTROL;
            }
        }
    }
    let whole = tokenizer(g, pre, &tokens, &types, &ids)?;
    let tok = Tokenizer::from_bytes(serde_json::to_vec(&whole)?).map_err(|e| anyhow!("its tokenizer: {e}"))?;
    Ok(Lm { tok })
}

/// tokenizer.json, as transformers would have written it for this vocabulary.
fn tokenizer(g: &Gguf, p: &Pre, tokens: &[String], types: &[i64], ids: &HashMap<&str, u32>) -> Result<Value> {
    let vocab: Map<String, Value> = tokens.iter().enumerate().map(|(i, t)| (t.clone(), json!(i))).collect();
    let added: Vec<Value> = tokens
        .iter()
        .enumerate()
        .filter(|(i, _)| matches!(types[*i], UNKNOWN | CONTROL | OWN))
        .map(|(i, t)| json!({"id": i, "content": t, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": types[i] != OWN}))
        .collect();
    let known = |s: &str| ids.contains_key(s);
    let l = g.kv.get("tokenizer.ggml.merges").and_then(Value::as_array).ok_or_else(|| anyhow!("no tokenizer.ggml.merges"))?;
    let mut joined = String::new();
    let merges: Vec<[&str; 2]> = l
        .iter()
        .filter_map(Value::as_str)
        .filter_map(|m| m.split_once(' ').map(|(l, r)| [l, r]))
        .filter(|[l, r]| {
            joined.clear();
            joined.push_str(l);
            joined.push_str(r);
            known(l) && known(r) && known(&joined)
        })
        .collect();
    let bytes = json!({"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false});
    let nfc = if p.nfc || g.kv.get("tokenizer.ggml.normalizer.nfc") == Some(&json!(true)) { json!({"type": "NFC"}) } else { Value::Null };
    let split = |r: &str| json!({"type": "Split", "pattern": {"Regex": r}, "behavior": "Isolated", "invert": false});
    let mut cuts: Vec<Value> = p.cut.iter().map(|r| split(r)).collect();
    cuts.push(bytes.clone());
    Ok(json!({
        "version": "1.0", "truncation": null, "padding": null, "added_tokens": added, "normalizer": nfc, "pre_tokenizer": {"type": "Sequence", "pretokenizers": cuts}, "post_processor": null, "decoder": bytes,
        "model": {"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null, "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false,
                  "ignore_merges": p.whole, "vocab": vocab, "merges": merges},
    }))
}

#[cfg(test)]
pub mod tests {
    use super::*;

    /// A GGUF file of these metadata (arrays of strings, whole numbers or floats) and tensors (name, ggml dims, type), its data a hole.
    pub fn write(p: &Path, kv: &[(&str, Value)], tensors: &[(&str, &[u64], u32)]) {
        let mut b: Vec<u8> = b"GGUF".to_vec();
        let s = |b: &mut Vec<u8>, t: &str| {
            b.extend((t.len() as u64).to_le_bytes());
            b.extend(t.as_bytes());
        };
        b.extend(3u32.to_le_bytes());
        b.extend((tensors.len() as u64).to_le_bytes());
        b.extend((kv.len() as u64).to_le_bytes());
        // (its type, its bytes)
        fn one(b: &mut Vec<u8>, v: &Value, s: &dyn Fn(&mut Vec<u8>, &str)) -> u32 {
            match v {
                Value::Bool(x) => {
                    b.push(*x as u8);
                    7
                }
                Value::String(x) => {
                    s(b, x);
                    8
                }
                Value::Number(x) if x.is_f64() => {
                    b.extend((x.as_f64().unwrap() as f32).to_le_bytes());
                    6
                }
                Value::Number(x) => {
                    b.extend((x.as_i64().unwrap() as i32).to_le_bytes());
                    5
                }
                _ => panic!("{v}"),
            }
        }
        for (k, v) in kv {
            s(&mut b, k);
            let mut body = Vec::new();
            if let Value::Array(a) = v {
                let ty = a.iter().map(|x| one(&mut body, x, &s)).max().unwrap_or(5);
                b.extend(9u32.to_le_bytes());
                b.extend(ty.to_le_bytes());
                b.extend((a.len() as u64).to_le_bytes());
            } else {
                let ty = one(&mut body, v, &s);
                b.extend(ty.to_le_bytes());
            }
            b.extend(body);
        }
        let mut at = 0u64;
        for (n, dims, ty) in tensors {
            s(&mut b, n);
            b.extend((dims.len() as u32).to_le_bytes());
            dims.iter().for_each(|d| b.extend(d.to_le_bytes()));
            b.extend(ty.to_le_bytes());
            b.extend(at.to_le_bytes());
            let (_, blk, size) = models::ggml_type(*ty).unwrap();
            at = (at + dims.iter().product::<u64>() / blk * size).div_ceil(32) * 32;
        }
        b.resize(b.len().div_ceil(32) * 32, 0);
        let end = b.len() as u64 + at;
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, b).unwrap();
        std::fs::OpenOptions::new().write(true).open(p).unwrap().set_len(end).unwrap();
    }

    /// Where a file's header ends, which is padded with zeros.
    fn head_len(p: &Path) -> u64 {
        std::fs::read(p).unwrap().iter().rposition(|b| *b != 0).unwrap() as u64 + 1
    }

    /// Bytes as a vocabulary of the gpt2 kind has them, then these words.
    pub fn byte_words(words: &[&str]) -> Vec<String> {
        let printable = |b: u32| (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        let mut next = 256;
        let mut v: Vec<String> = (0..256u32).map(|b| char::from_u32(if printable(b) { b } else { next += 1; next - 1 }).unwrap().to_string()).collect();
        v.extend(words.iter().map(|w| w.to_string()));
        v
    }

    const CHAT: &str = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";

    /// A small Qwen3.5 of 1-bit weights.
    pub fn small(p: &Path, more: &[(&str, Value)]) {
        small_without(p, more, &[]);
    }

    fn small_without(p: &Path, more: &[(&str, Value)], none: &[&str]) {
        let words = byte_words(&["he", "ll", "hell", "hello", "Ġw", "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>"]);
        let mut types = vec![1; words.len()];
        types[261..264].fill(3);
        types[264] = 4;
        let mut kv = vec![
            ("general.architecture", json!("qwen35")), ("general.file_type", json!(40)), ("qwen35.block_count", json!(1)), ("qwen35.context_length", json!(4096)),
            ("qwen35.embedding_length", json!(1024)), ("qwen35.feed_forward_length", json!(1536)), ("qwen35.attention.head_count", json!(8)), ("qwen35.attention.head_count_kv", json!(2)),
            ("qwen35.attention.key_length", json!(128)), ("qwen35.attention.layer_norm_rms_epsilon", json!(1e-6)), ("qwen35.rope.freq_base", json!(1e6)), ("qwen35.full_attention_interval", json!(4)),
            ("qwen35.rope.dimension_count", json!(32)), ("qwen35.ssm.group_count", json!(16)), ("qwen35.ssm.time_step_rank", json!(32)), ("qwen35.ssm.state_size", json!(128)), ("qwen35.ssm.inner_size", json!(4096)), ("qwen35.ssm.conv_kernel", json!(4)),
            ("tokenizer.ggml.model", json!("gpt2")), ("tokenizer.ggml.pre", json!("qwen35")), ("tokenizer.ggml.tokens", json!(words)), ("tokenizer.ggml.token_type", json!(types)),
            ("tokenizer.ggml.merges", json!(["h e", "l l", "he ll", "hell o", "Ġ w"])), ("tokenizer.ggml.eos_token_id", json!(263)), ("tokenizer.chat_template", json!(CHAT)),
        ];
        kv.retain(|(k, _)| more.iter().all(|m| m.0 != *k) && !none.contains(k));
        kv.extend(more.iter().cloned());
        write(p, &kv, &[("token_embd.weight", &[1024, 265], 41), ("blk.0.attn_q.weight", &[1024, 1024], 41)]);
    }

    /// Files of this kind for the comparison with the plugin (language/tests.rs).
    pub fn made(root: &Path) -> Vec<PathBuf> {
        let mut all = Vec::new();
        let see = [("general.architecture", json!("clip")), ("general.type", json!("mmproj")), ("clip.projector_type", json!("qwen3vl_merger")), ("clip.vision.projection_dim", json!(1024)), ("clip.vision.patch_size", json!(16)), ("clip.vision.spatial_merge_size", json!(2)),
            ("clip.vision.block_count", json!(12)), ("clip.vision.embedding_length", json!(768)), ("clip.vision.feed_forward_length", json!(3072)), ("clip.vision.attention.head_count", json!(12))];
        for (name, eyes, more) in [
            ("low", false, vec![]),
            ("sampled", true, vec![("general.sampling.temp", json!(0.5)), ("general.sampling.top_k", json!(20)), ("general.sampling.penalty_repeat", json!(1.1))]),
            ("bos", false, vec![("tokenizer.ggml.add_bos_token", json!(true)), ("tokenizer.ggml.bos_token_id", json!(262)), ("tokenizer.ggml.pre", json!("qwen2"))]),
            ("named", false, vec![("tokenizer.chat_templates", json!(["tool_use"])), ("tokenizer.chat_template.tool_use", json!("{% for m in messages %}{{ m.content }}{% endfor %}{{ tools | tojson }}")), ("tokenizer.ggml.token_type", json!([]))]),
            ("base", true, vec![("tokenizer.chat_template", json!(null))]),
            ("other", false, vec![("general.architecture", json!("mamba"))]),
            ("nobodys", false, vec![("tokenizer.ggml.pre", json!("nobodys"))]),
        ] {
            let p = root.join(name).join("m.gguf");
            let none: Vec<&str> = more.iter().filter(|m| m.1.is_null()).map(|m| m.0).collect();
            let more: Vec<(&str, Value)> = more.iter().filter(|m| !m.1.is_null()).cloned().collect();
            small_without(&p, &more, &none);
            if eyes {
                write(&p.with_file_name("mmproj-m.gguf"), &see, &[("v.patch_embd.weight", &[16, 16, 3, 768], 1), ("v.position_embd.weight", &[768, 2304], 1)]);
            }
            all.push(p);
        }
        // (a split one, its second part there and missing; a folder with one file)
        for (name, second) in [("split", true), ("cut", false)] {
            let at = |n: u32| root.join(name).join(format!("m-{n:05}-of-00002.gguf"));
            small(&at(1), &[("split.count", json!(2))]);
            if second {
                write(&at(2), &[("split.no", json!(1))], &[("blk.0.ffn_up.weight", &[1024, 1536], 41)]);
            }
            all.push(at(1));
        }
        all
    }

    fn tmp(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("korat-gguf-lm-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn a_file_is_a_model() {
        let d = tmp("model");
        let p = d.join("models/llm/Bonsai.gguf");
        small(&p, &[("general.sampling.temp", json!(0.5)), ("general.sampling.top_k", json!(20))]);
        assert_eq!(crate::llm::model_type(&p).as_deref(), Some("qwen3_5"));
        let is = crate::llm::describe(&p);
        assert_eq!((is["error"].clone(), is["ctx"].clone(), is["thinks"].clone(), is["w"].clone(), is["a"].clone()), (Value::Null, json!(4096), json!(false), json!([]), json!(["bf16", "int8"])));
        // listed beside the folders, with its folder's name where it has one of its own; a folder with the one file is that file
        let dirs = models::ModelDirs { roots: vec![d.join("models")], yaml: vec![] };
        assert_eq!(dirs.llm_folders().into_iter().map(|x| (x.0, x.2)).collect::<Vec<_>>(), [("llm", "Bonsai.gguf".to_owned())]);
        assert_eq!(dirs.resolve_llm("Bonsai.gguf"), Some(p.clone()));
        assert_eq!(models::llm_folder_info(&p), (std::fs::metadata(&p).unwrap().len(), "qwen3_5 · gguf Q1_0".to_owned()));
        assert_eq!(file(p.parent().unwrap()), Some(p.clone()));
        // its precision: the activations alone
        let args = |v: Value| crate::llm::options(&p, Some(&v), None);
        assert_eq!(args(json!({})).unwrap(), Vec::<String>::new());
        assert_eq!(args(json!({"dense.a": "int8", "head.a": "bf16"})).unwrap(), ["--dense", "file/i8", "--head", "file/bf16"]);
        assert!(args(json!({"dense.w": "int8"})).is_err());
        assert!(args(json!({"dense.a": "int4"})).is_err());
        // tokens, prompts, ends, sampling
        let w = crate::llm::Words::cached(&p).unwrap();
        let msgs = [crate::openai::ChatMsg { role: "user".into(), text: "hello w<think>".into(), ..Default::default() }];
        let (ids, _, thinking) = w.prompt(&msgs, &Default::default(), &[]).unwrap();
        let b = |s: &str| s.bytes().map(u32::from).collect::<Vec<_>>();
        assert_eq!(ids, [vec![262], b("user\n"), vec![259, 260, 264, 263, 10, 262], b("assistant\n")].concat());
        assert!(!thinking);
        assert_eq!(w.ends, [263, 261]);
        assert_eq!(w.decode(&[259, 260, 263]), "hello w");
        let s = w.defaults(false);
        assert_eq!((s.temperature, s.top_k, s.top_p), (0.5, 20, 1.0));
        // a template beside the file goes before the one in it
        std::fs::write(p.with_extension("jinja"), "{%- for m in messages %}{{- 'w' + m.content }}{%- endfor %}").unwrap();
        let w = crate::llm::Words::cached(&p).unwrap();
        assert_eq!(w.prompt(&[crate::openai::ChatMsg { role: "user".into(), text: "hello".into(), ..Default::default() }], &Default::default(), &[]).unwrap().0, [b("w"), vec![259]].concat());
        std::fs::remove_file(p.with_extension("jinja")).unwrap();
        // a file that is cut off, and what is not run
        std::fs::OpenOptions::new().write(true).open(&p).unwrap().set_len(20000).unwrap();
        assert!(refused(&p).unwrap().contains("not complete"));
        let q = d.join("models/llm/other.gguf");
        small(&q, &[("tokenizer.ggml.pre", json!("nobodys"))]);
        assert!(refused(&q).unwrap().contains("nobodys"));
        small(&q, &[("general.architecture", json!("mamba"))]);
        assert_eq!(crate::llm::model_type(&q), None);
        assert!(refused(&q).unwrap().contains("mamba"));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_split_file_is_one() {
        let d = tmp("split");
        let at = |n: u32| d.join(format!("m-{n:05}-of-00002.gguf"));
        small(&at(1), &[("split.count", json!(2))]);
        assert_eq!(part(&at(1)), Some((1, 2)));
        assert_eq!(parts(&at(1)), [at(1), at(2)]);
        assert!(refused(&at(1)).unwrap().contains("m-00002-of-00002.gguf is missing"));
        write(&at(2), &[("split.no", json!(1))], &[("blk.0.ffn_up.weight", &[1024, 1536], 41)]);
        assert_eq!(refused(&at(1)), None);
        assert_eq!(file(&d), Some(at(1)));
        assert_eq!(bytes(&at(1)), [1, 2].iter().map(|n| std::fs::metadata(at(*n)).unwrap().len()).sum::<u64>());
        let _ = std::fs::remove_dir_all(&d);
    }

    /// Qwen4 (metadata alone in the first part, the n-gram table in the last), 2-bit types among others.
    #[test]
    fn newer_architectures() {
        let d = tmp("newer");
        let at = |n: u32| d.join(format!("q/m-{n:05}-of-00003.gguf"));
        let kv = |arch: &str, more: &[(&str, Value)]| -> Vec<(String, Value)> {
            let own = [("block_count", json!(4)), ("context_length", json!(262144)), ("embedding_length", json!(2560)), ("attention.head_count", json!(24)), ("attention.head_count_kv", json!(2)), ("attention.key_length", json!(256)),
                ("attention.layer_norm_rms_epsilon", json!(1e-6)), ("rope.dimension_count", json!(64)), ("ssm.group_count", json!(16)), ("ssm.time_step_rank", json!(32)), ("ssm.state_size", json!(128)), ("ssm.inner_size", json!(4096)), ("ssm.conv_kernel", json!(4)),
                ("expert_feed_forward_length", json!(640)), ("expert_shared_feed_forward_length", json!(640)), ("hyper_connection.count", json!(4)), ("hyper_connection.low_rank", json!(320)), ("attention.indexer.head_count", json!(4)), ("attention.indexer.key_length", json!(128)),
                ("attention.indexer.top_k", json!(2048)), ("attention.compress_ratios", json!([0, 0, 4, 4]))];
            let mut v: Vec<(String, Value)> = own.iter().filter(|o| more.iter().all(|m| m.0 != o.0)).chain(more).map(|(k, v)| (format!("{arch}.{k}"), v.clone())).collect();
            let words = byte_words(&["<|endoftext|>", "<|im_start|>", "<|im_end|>"]);
            v.extend([("general.architecture", json!(arch)), ("tokenizer.ggml.model", json!("gpt2")), ("tokenizer.ggml.pre", json!("qwen4")), ("tokenizer.ggml.token_type", json!(vec![1; words.len()])),
                ("tokenizer.ggml.tokens", json!(words)), ("tokenizer.ggml.merges", json!([])), ("tokenizer.ggml.eos_token_id", json!(258)), ("tokenizer.chat_template", json!(CHAT))].map(|(k, v)| (k.to_owned(), v)));
            v
        };
        let put = |p: &Path, kv: &[(String, Value)], t: &[(&str, &[u64], u32)]| write(p, &kv.iter().map(|(k, v)| (k.as_str(), v.clone())).collect::<Vec<_>>(), t);
        let mut head = kv("qwen4exp", &[("nextn_predict_layers", json!(1)), ("expert_count", json!(512)), ("expert_used_count", json!(10)), ("ple.ngram_size", json!(3))]);
        head.push(("split.count".into(), json!(3)));
        head.push(("general.name".into(), json!("ends in no zero")));
        put(&at(1), &head, &[]);
        // (as published: it ends where the header does, on any byte)
        let f = std::fs::OpenOptions::new().write(true).open(at(1)).unwrap();
        f.set_len(f.metadata().unwrap().len().min(head_len(&at(1)))).unwrap();
        write(&at(2), &[("split.no", json!(1))], &[("token_embd.weight", &[2560, 259], 20), ("blk.0.ffn_up_exps.weight", &[2560, 640, 4], 42), ("blk.0.ffn_down_exps.weight", &[640, 2560, 4], 20)]);
        write(&at(3), &[("split.no", json!(2))], &[("blk.1.ffn_norm.weight", &[2560], 0)]);
        assert_eq!(refused(&at(1)).as_deref(), Some("its n-gram table (per_layer_token_embd) is missing"));
        write(&at(3), &[("split.no", json!(2))], &[("per_layer_token_embd.weight", &[160, 1000], 20)]);
        assert_eq!((refused(&at(1)), crate::llm::model_type(&at(1)).as_deref(), file(&at(1).with_file_name(""))), (None, Some("qwen4_moe"), Some(at(1))));
        let is = crate::llm::describe(&at(1));
        assert_eq!((is["error"].clone(), is["experts"].clone(), is["ctx"].clone(), is["modalities"].clone()), (Value::Null, json!(true), json!(262144), json!([])));
        assert!(!low(&models::gguf(&at(2)).unwrap()), "Q2_0 is a type like the others there");
        assert_eq!(is["w"], json!(["bf16", "fp16", "int8", "fp8", "int4"]));
        let _ = std::fs::remove_dir_all(&d);
    }

    /// Optional reference data in KORAT_GGUF_REF.

    #[test]
    fn as_llama_cpp_and_transformers_have_it() {
        let Some(d) = std::env::var_os("KORAT_GGUF_REF").map(PathBuf::from) else { return };
        let all: Value = serde_json::from_slice(&std::fs::read(d.join("ref.json")).unwrap()).unwrap();
        let mut bad = 0;
        for (name, r) in all.as_object().unwrap() {
            let p = d.join(name);
            if let Some(why) = crate::llm::refused(&p) {
                println!("{name}: {why}");
                continue;
            }
            let w = crate::llm::Words::cached(&p).unwrap();
            let (mut n, mut off, mut hf, mut known) = (0, 0, 0, 0);
            for t in r["texts"].as_array().unwrap() {
                let text = t["text"].as_str().unwrap();
                let ids = json!(w.tokens(text, &[]).unwrap().0);
                n += 1;
                if ids != t["cpp"] && (t["hf"].is_null() || ids != t["hf"]) {
                    off += 1;
                    if off <= 3 {
                        println!("{name}: {text:?}\n   ours {ids}\n   llama.cpp {}", t["cpp"]);
                    }
                }
                if !t["hf"].is_null() {
                    known += 1;
                    if ids != t["hf"] {
                        hf += 1;
                        if hf <= 3 {
                            println!("{name}: {text:?}\n   ours {ids}\n   transformers {}", t["hf"]);
                        }
                    }
                }
            }
            let mut ends = w.ends.clone();
            ends.extend(r["html"].as_u64().map(|i| i as u32));
            ends.sort();
            println!("{name}: {n} texts, {off} not as llama.cpp, {hf} of {known} not as transformers; ends {ends:?}");
            let (mut cn, mut coff) = (0, 0);
            for c in r["chats"].as_array().unwrap() {
                let msgs: Vec<crate::openai::ChatMsg> = c["messages"].as_array().unwrap().iter().map(|m| crate::openai::ChatMsg { role: m["role"].as_str().unwrap().into(), text: m["content"].as_str().unwrap().into(), ..Default::default() }).collect();
                let o = crate::openai::ChatOpts { thinking: c["thinking"].as_bool(), ..Default::default() };
                cn += 1;
                match w.prompt(&msgs, &o, &[]) {
                    Ok((ids, ..)) if json!(ids) == c["ids"] => {}
                    got => {
                        coff += 1;
                        if coff <= 2 {
                            println!("{name}: {}\n   ours {:?}\n   {:?}\n   theirs {}", c["messages"], w.render(&msgs, &o).map(|r| r.0), got.map(|g| g.0), c["text"]);
                        }
                    }
                }
            }
            println!("{name}: {}", crate::llm::describe(&p));
            println!("{name}: {cn} chats, {coff} other; sampling {:?}; ends {}", w.defaults(true), r["ends"]);
            bad += (off + coff > 0 || r["ends"] != json!(ends)) as u32;
        }
        assert_eq!(bad, 0);
    }
}
