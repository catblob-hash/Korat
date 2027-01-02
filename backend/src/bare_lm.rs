//! What a language model is, by its weights: the names and shapes of its tensors say which one it is, and a model that is known needs no config.json and no tokenizer.json, which are the
//! same wherever it is published. What cannot be read off the weights (how long a text it takes, how many experts answer for a token, how Qwen4's n-gram table is cut) is a number of the
//! model's, kept here; the tokenizers are those Korat ships, the chat formats the families' own.
//!
//! Folders are read as they come: models of one file, of many and folders of models may lie side by side, each is one by itself. Files beside a model only override what is known of it, and
//! only where they can be nobody else's: `NAME.config.json`, `NAME.tokenizer.json`, `NAME.jinja` .. for `NAME.safetensors` (or .gguf), or by any name where the folder has one model.
//!
//! From here on such a model is one like any other (llm_config.rs reads its configuration through this file): which engine runs it follows from what it is, not from how its files lie.

use crate::llm_config::{CHONK, MUSE};
use crate::models;
use serde_json::{json, Map, Value};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::SystemTime;
use tokenizers::Tokenizer;

/// What is known of such a model.
pub struct Bare {
    /// as its config.json would say it, the text model under `text_config`
    pub config: Value,
    /// what the engine is told, where that is another file's words (NemoChonk's params.json)
    engine: Option<Value>,
    pub names: HashSet<String>,
    /// Why korat-llm cannot run it as it lies there
    lacks: Option<String>,
}

impl Bare {
    /// `--config` for the engine.
    pub fn for_engine(&self) -> String {
        self.engine.as_ref().unwrap_or(&self.config).to_string()
    }
}

#[cfg(test)]
pub use crate::language::with_data;

/// Tokens of Qwen3.5's vocabulary, and of the models' after it.
const QWEN35: u64 = 248070;

/// The names a folder's weights go by (transformers', Mistral's own), in one file or listed.
const WEIGHTS: [&str; 4] = ["model.safetensors", "model.safetensors.index.json", "consolidated.safetensors", "consolidated.safetensors.index.json"];

// ------------------------------------------------------------------ files and folders

/// A path that ends in .safetensors.
pub fn is_one(p: &Path) -> bool {
    p.extension().is_some_and(|x| x.eq_ignore_ascii_case("safetensors"))
}

fn is_gguf(p: &Path) -> bool {
    p.extension().is_some_and(|x| x.eq_ignore_ascii_case("gguf"))
}

fn name_of(p: &Path) -> String {
    p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
}

/// `..-00002-of-00005.safetensors`: a part of a model in several files.
fn is_shard(p: &Path) -> bool {
    let n = name_of(p);
    let digits = |s: &str| s.len() == 5 && s.bytes().all(|b| b.is_ascii_digit());
    n.strip_suffix(".safetensors").and_then(|n| n.rsplit_once("-of-")).is_some_and(|(a, b)| digits(b) && a.rsplit_once('-').is_some_and(|(_, k)| digits(k)))
}

/// The models whose files lie in a folder itself: a list of shards is one, a file that is no part of one another, a GGUF file (in parts: its first). What only goes with a model
/// (an encoder of pictures, a next-token layer, a drafter, an adapter) is none.
fn models_in(dir: &Path) -> Vec<PathBuf> {
    type Kept = Vec<(PathBuf, Option<SystemTime>, Vec<PathBuf>)>;
    static KEPT: Mutex<Kept> = Mutex::new(Vec::new());
    let when = std::fs::metadata(dir).and_then(|m| m.modified()).ok();
    if let Some((.., v)) = KEPT.lock().unwrap().iter().find(|(d, w, _)| d == dir && *w == when) {
        return v.clone();
    }
    let all: Vec<PathBuf> = crate::packed::list(dir).into_iter().filter(|p| !name_of(p).starts_with('.') && crate::packed::is_file(p)).collect();
    let lists: Vec<&PathBuf> = all.iter().filter(|p| models::is_index(p)).collect();
    let parts: HashSet<PathBuf> = lists.iter().flat_map(|l| models::index_shards(l).unwrap_or_default()).collect();
    let goes_with = |n: &str| n.starts_with("mtp-") || ["mmproj", "dflash", "adapter_model", "lora"].iter().any(|k| n.to_lowercase().contains(k));
    let mut v: Vec<PathBuf> = lists.into_iter().cloned().collect();
    v.extend(all.iter().filter(|p| !goes_with(&name_of(p)) && (is_one(p) && !parts.contains(*p) && !is_shard(p) || is_gguf(p) && crate::gguf_lm::part(p).is_none_or(|(n, _)| n == 1))).cloned());
    v.sort();
    // (a folder that has just changed may change again within the same tick of its clock, 2 s on some disks: read anew until then)
    if when.and_then(|w| w.elapsed().ok()).is_none_or(|t| t.as_secs() < 3) {
        return v;
    }
    let mut kept = KEPT.lock().unwrap();
    kept.retain(|(d, ..)| d != dir);
    kept.insert(0, (dir.to_owned(), when, v.clone()));
    kept.truncate(256);
    v
}

/// The weights that make a folder a model: by the usual names, else the one list of shards there. (One file under a name of its own is a model by itself, the folder only where it lies.)
pub fn weights_in(dir: &Path) -> Option<PathBuf> {
    WEIGHTS.iter().map(|w| dir.join(w)).find(|p| crate::packed::is_file(p)).or_else(|| {
        let mut v = models_in(dir);
        if v.len() == 1 && models::is_index(&v[0]) { v.pop() } else { None }
    })
}

/// Whether a folder is only where models lie, each a file of its own. A config.json among several is none of theirs.
pub fn only_holds(dir: &Path) -> bool {
    weights_in(dir).is_none() && !models_in(dir).is_empty()
}

/// The one model that lies in such a folder: what the folder's name means where a model is asked for.
pub fn only(dir: &Path) -> Option<PathBuf> {
    let mut v = if dir.is_dir() && only_holds(dir) { models_in(dir) } else { Vec::new() };
    if v.len() == 1 { v.pop() } else { None }
}

/// The file whose header names a model's tensors: a safetensors file itself (or the list of several), a folder's.
fn header_at(model: &Path) -> Option<PathBuf> {
    if model.is_dir() {
        // (a folder without a config.json is a model by the usual names; any other file in it is one by itself)
        return if crate::packed::is_file(model.join("config.json")) { weights_in(model) } else { WEIGHTS.iter().map(|w| model.join(w)).find(|p| crate::packed::is_file(p)) };
    }
    (is_one(model) || models::is_index(model)).then(|| model.to_owned()).filter(|p| crate::packed::is_file(p))
}

/// The folder a model is, where a path names the weights inside it (`X/model.safetensors`, where X is that model); any other path as it is.
pub fn whole(p: PathBuf) -> PathBuf {
    match p.parent().filter(|d| (is_one(&p) || models::is_index(&p)) && crate::packed::is_file(d.join("config.json")) && crate::llm::model_type(d).is_some() && weights_in(d).as_ref() == Some(&p)) {
        Some(d) => d.to_owned(),
        None => p,
    }
}

/// A file that goes with a model, under the name a model folder has it by (it may not be there). For one file: `NAME.<name>` beside it, else the plain name where the folder has no other
/// model. A chat template may have any name that ends in .jinja.
pub fn beside(model: &Path, name: &str) -> PathBuf {
    let (dir, stem) = if crate::packed::is_file(model) {
        let n = name_of(model);
        let n = n.strip_suffix(".index.json").unwrap_or(&n);
        (model.parent().unwrap_or(Path::new("")), Some(n.rsplit_once('.').map_or(n, |s| s.0).to_owned()))
    } else {
        (model, None)
    };
    let template = name == "chat_template.jinja";
    let mut own = Vec::new();
    if let Some(s) = &stem {
        own.push(dir.join(format!("{s}.{name}")));
        own.extend(template.then(|| dir.join(format!("{s}.jinja"))));
    }
    if let Some(p) = own.iter().find(|p| crate::packed::is_file(p)) {
        return p.clone();
    }
    let plain = dir.join(name);
    if stem.is_none() && crate::packed::is_file(&plain) || (crate::packed::is_file(&plain) || template && dir.is_dir()) && models_in(dir).len() == 1 {
        if crate::packed::is_file(&plain) {
            return plain;
        }
        let mut all: Vec<PathBuf> = crate::packed::list(dir).into_iter().filter(|p| p.extension().is_some_and(|x| x == "jinja") && !name_of(p).starts_with('.')).collect();
        if all.len() == 1 {
            return all.remove(0);
        }
    }
    own.into_iter().next().unwrap_or(plain)
}

fn json_at(p: &Path) -> Option<Value> {
    serde_json::from_slice(&std::fs::read(p).ok()?).ok().filter(Value::is_object)
}

// ------------------------------------------------------------------ what a model is

/// What a model is by its weights. None: not one of the language models korat-llm runs, or one that its own config.json (or params.json) speaks for.
pub fn known(model: &Path) -> Option<Arc<Bare>> {
    type Stamp = (Option<SystemTime>, u64, Option<SystemTime>);
    static KEPT: Mutex<Vec<(PathBuf, Stamp, Option<Arc<Bare>>)>> = Mutex::new(Vec::new());
    let own = beside(model, "config.json");
    if model.is_dir() && (json_at(&own).is_some_and(|c| ours(&c)) || json_at(&model.join("params.json")).is_some_and(|p| crate::llm_config::params(&p).is_some())) {
        return None;
    }
    let at = header_at(model)?;
    let when = |p: &Path| std::fs::metadata(p).and_then(|m| m.modified()).ok();
    let (len, written) = crate::packed::stamp(&at).unwrap_or_default();
    let stamp = (written, len, when(&own));
    if let Some((_, _, b)) = KEPT.lock().unwrap().iter().find(|(p, s, _)| p == model && *s == stamp) {
        return b.clone();
    }
    // (a matrix of bitsandbytes' has its shape beside it)
    let packed = |k: &str| -> Option<Vec<u64>> { serde_json::from_slice::<Value>(&models::tensor_bytes(&at, &format!("{k}.weight.{NF4}"))?).ok()?["shape"].as_array().map(|s| s.iter().filter_map(Value::as_u64).collect()) };
    let b = models::header(&at).and_then(|h| read(&h, json_at(&own), &packed)).map(Arc::new);
    let mut kept = KEPT.lock().unwrap();
    kept.retain(|(p, ..)| p != model);
    kept.insert(0, (model.to_owned(), stamp, b.clone()));
    kept.truncate(512);
    b
}

/// A config.json of a model korat-llm runs.
fn ours(c: &Value) -> bool {
    crate::llm::MODEL_TYPES.contains(&c["model_type"].as_str().unwrap_or(""))
}

/// Why korat-llm does not run it (None: nothing against it, or not such a model).
pub fn refused(model: &Path) -> Option<String> {
    let b = known(model)?;
    b.lacks.clone().or_else(|| words(model).err())
}

/// Where a model's tokenizer comes from.
#[derive(Debug, PartialEq)]
pub enum Words {
    /// the file beside it
    File(PathBuf),
    /// one Korat ships, changed to how this model cuts a text
    Ours(PathBuf, Cut),
}

/// Muse Glimmer's tokenizer.json among those Korat brings (Apache-2.0, 28 MB), and the rows of its table.
pub const MUSE_WORDS: (&str, u64) = ("muse_tokenizer.json", 202048);

/// Qwen3.5's words serve three ways of cutting a text: the file Korat has is MOSS-Image's (letters without their marks); the language models take the marks along; Qwen4 does too, brings
/// nothing into the composed form and knows a word that is a token before it merges one.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Cut {
    AsIs,
    Marks,
    Four,
}

/// The tokenizer of a model: the file beside it, else the one Korat has for its vocabulary.
pub fn words(model: &Path) -> Result<Words, String> {
    let own = beside(model, "tokenizer.json");
    if crate::packed::is_file(&own) {
        return Ok(Words::File(own));
    }
    let c = crate::llm_config::Config::read(model);
    let kind = c.as_ref().map(|c| c.model_type().to_owned()).unwrap_or_default();
    if kind == CHONK {
        let own = beside(model, "tekken.json");
        // (its makers' licence does not go with this program's: the one file Korat cannot bring along)
        return if crate::packed::is_file(&own) { Ok(Words::File(own)) } else { Err(format!("its tokenizer is not among those Korat may ship: put the makers' tekken.json beside it, named {}", name_of(&own))) };
    }
    let vocab = c.map(|c| c.top()["text_config"]["vocab_size"].as_u64().or(c.top()["vocab_size"].as_u64()).unwrap_or(0)).unwrap_or(0);
    // (tables have rows behind the last token: Qwen3.5's 248320, Qwen3's 151936; some who merge models cut or add a few)
    let (file, cut) = match vocab {
        QWEN35..=248600 => ("qwen35_tokenizer.json", if kind == "qwen4_moe" { Cut::Four } else { Cut::Marks }),
        151669..=152100 => ("qwen3vl_tokenizer.json", Cut::AsIs),
        n if n == MUSE_WORDS.1 && kind == MUSE => (MUSE_WORDS.0, Cut::AsIs),
        _ => return Err(format!("its vocabulary of {vocab} is none of those Korat has: put its tokenizer.json beside it, named {}", name_of(&own))),
    };
    crate::language::data(file).map(|p| Words::Ours(p, cut))
}

impl Words {
    pub fn load(&self) -> anyhow::Result<Tokenizer> {
        let (path, cut) = match self {
            Words::File(p) => return crate::bpe::load(p),
            Words::Ours(p, Cut::AsIs) => return crate::bpe::load(p),
            Words::Ours(p, cut) => (p, *cut),
        };
        let bad = |e: &str| anyhow::anyhow!("loading tokenizer {}: {e}", path.display());
        let mut t: Value = serde_json::from_slice(&std::fs::read(path)?)?;
        // (as Qwen3.5-9B's and Qwen4-35B-A3B's own files have it)
        let bytes = json!({"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false});
        t["pre_tokenizer"] = json!({"type": "Sequence", "pretokenizers": [{"type": "Split", "pattern": {"Regex": crate::gguf_lm::QWEN35}, "behavior": "Isolated", "invert": false}, bytes]});
        t["decoder"] = bytes;
        if cut == Cut::Four {
            t["normalizer"] = Value::Null;
            t["model"]["ignore_merges"] = json!(true);
        }
        Tokenizer::from_bytes(serde_json::to_vec(&t)?).map_err(|e| bad(&e.to_string()))
    }
}

/// Codes of four bits the engine multiplies as they are stored (engine/src/models/stored_forms.h): bitsandbytes' NF4; integers with a scale (and a zero point) a group, as Muse Glimmer's INT4
/// files, compressed-tensors, GPTQ and AWQ have them; NVFP4 (ModelOpt's and compressed-tensors'); AMD Quark's MXFP4. A type that is chosen in their place is made of them on loading.
use crate::llm::FOURS;
pub const PACKED: &str = "int4 (packed)";

/// The type most of the weights of a model's layers, or of the encoder of its pictures (`visual`), are stored in, by the names a front end has for them, and [`FOURS`] (None: cannot be told).
pub fn stored(model: &Path, visual: bool) -> Option<&'static str> {
    let h = models::header(&if model.is_dir() { weights_in(model)? } else { header_at(model)? })?;
    let sees = |k: &str| k.contains("visual") || k.contains("vision_tower");
    let has = |end: &str| h.keys().any(|k| k.ends_with(end) && sees(k) == visual);
    if has(NF4) {
        return Some(FOURS[0]);
    }
    if has(".weight_scale_2") || has(".weight_global_scale") {
        return Some(FOURS[2]);
    }
    if has(".weight_packed") || has(".qweight") {
        return Some(PACKED);
    }
    // (NemoChonk's experts lie so too, among 16-bit layers a type can be chosen for: they have other names)
    if h.iter().any(|(k, v)| k.ends_with("_proj.weight_scale") && sees(k) == visual && v["dtype"] == "U8") {
        return Some(FOURS[3]);
    }
    let mut by: std::collections::HashMap<&'static str, u64> = Default::default();
    for (k, v) in &h {
        if !(k.contains("layers.") || visual && k.contains("blocks.")) || sees(k) != visual || v["shape"].as_array().is_none_or(|s| s.len() != 2) {
            continue;
        }
        let t = match v["dtype"].as_str().unwrap_or("") {
            // (codes of fewer bits are turned into int8 as they are read)
            "I8" | "U8" => "int8",
            "F8_E4M3" => "fp8",
            "F16" => "fp16",
            "BF16" | "F32" => "bf16",
            _ => continue,
        };
        *by.entry(t).or_default() += v["shape"].as_array().into_iter().flatten().filter_map(Value::as_u64).product::<u64>();
    }
    by.into_iter().max_by_key(|(_, n)| *n).map(|(t, _)| t)
}

/// What a matrix in bitsandbytes' NF4 has beside it (JSON: its shape, the values a scale).
const NF4: &str = "quant_state.bitsandbytes__nf4";

/// The prefixes a language model's tensors have in the wild (engine/src/llm/weights.cpp `canon`).
const PREFIXES: [&str; 5] = ["model.language_model.", "language_model.model.", "language_model.", "model.", ""];

/// What the weights of a Qwen with experts do not say: the model (width, layers, experts), its `model_type`, how many experts answer for a token, the longest text; of those with an n-gram
/// table (Qwen4's) the numbers its rows are counted by. As their makers' config.json files have it.
struct Mixture {
    size: (u64, usize, u64),
    kind: &'static str,
    per_token: u64,
    longest: u64,
    /// (ngram_vocab_size_base, make_ngram_vocab_size_divisible_by)
    ngrams: Option<(u64, u64)>,
}
const MIXTURES: [Mixture; 3] = [
    Mixture { size: (2048, 40, 256), kind: "qwen4_moe", per_token: 8, longest: 1 << 20, ngrams: Some((10_000_000, 512)) }, // Qwen4-35B-A3B
    Mixture { size: (2560, 48, 512), kind: "qwen4_exp", per_token: 10, longest: 262144, ngrams: Some((20_000_000, 128)) }, // Qwen3.8-Flash-Next
    Mixture { size: (2048, 48, 512), kind: "qwen3_next", per_token: 10, longest: 262144, ngrams: None },                    // Qwen3-Next-80B-A3B, Qwen3-Coder-Next
];

/// By a header's names and shapes, and the config.json that lies beside it (of this model, as far as can be told: with its width and layers).
fn read(h: &Map<String, Value>, own: Option<Value>, packed: &dyn Fn(&str) -> Option<Vec<u64>>) -> Option<Bare> {
    let shape = |k: &str| -> Option<Vec<u64>> { Some(h.get(k)?["shape"].as_array()?.iter().filter_map(Value::as_u64).collect()) };
    let names = || h.keys().filter(|k| *k != "__metadata__").cloned().collect();
    if let Some(b) = chonk(&shape, h) {
        return Some(Bare { names: names(), ..b });
    }
    if let Some(b) = muse(&shape, h, own.as_ref()) {
        return Some(Bare { names: names(), ..b });
    }
    let pre = PREFIXES.iter().find(|p| h.contains_key(&format!("{p}embed_tokens.weight")))?;
    let has = |k: &str| h.contains_key(&format!("{pre}{k}"));
    let len = |k: &str| shape(&format!("{pre}{k}"))?.first().copied().filter(|n| *n > 0);
    // (rows of a matrix, however it is stored: torchao has another name for it)
    let rows = |k: &str| {
        let k = format!("{pre}{k}");
        if h.contains_key(&format!("{k}.weight.{NF4}")) { packed(&k) } else { shape(&format!("{k}.weight")).or_else(|| shape(&format!("{k}._weight_qdata"))) }.and_then(|s| s.first().copied()).filter(|n| *n > 0)
    };
    let four = h.keys().any(|k| k.ends_with(".attn_hyper_connection.hc_norm.weight"));
    let layer = |i: usize| has(&format!("layers.{i}.input_layernorm.weight")) || has(&format!("layers.{i}.attn_hyper_connection.hc_norm.weight"));
    let layers = (0..).take_while(|i| layer(*i)).count();
    let linear: Vec<bool> = (0..layers).map(|i| has(&format!("layers.{i}.linear_attn.norm.weight"))).collect();
    // (all of these have layers of linear attention among their layers; a text encoder may end anywhere: a model has the norm behind its last layer)
    let (first_linear, first_attn) = (linear.iter().position(|l| *l)?, linear.iter().position(|l| !*l)?);
    if !has("norm.weight") && !has("hyper_connection_mixer.hc_norm.weight") {
        return None;
    }
    let table = shape(&format!("{pre}embed_tokens.weight")).filter(|s| s.len() == 2)?;
    let (vocab, hidden) = (table[0], if four { table[1] } else { len("layers.0.input_layernorm.weight")? });
    let head = h.contains_key("lm_head.weight") || h.contains_key("lm_head._weight_qdata");
    // (the small ones have their table for a head, the others' text encoders have lost theirs)
    if !head && hidden > 2560 {
        return None;
    }
    if let Some(c) = own.filter(|c| of_this(c, hidden, layers)) {
        return Some(Bare { config: c, engine: None, names: names(), lacks: None });
    }
    let l = |k: &str| format!("layers.{first_linear}.linear_attn.{k}");
    let a = |k: &str| format!("layers.{first_attn}.self_attn.{k}");
    let next = has(&l("in_proj_qkvz.weight")) || has(&l("in_proj_ba.weight"));
    let experts = rows("layers.0.mlp.gate").or_else(|| rows(&format!("layers.{}.mlp.gate", layers - 1)));
    let head_dim = len(&a("q_norm.weight"))?;
    // (a head's query and its gate are one matrix, unless there is one more)
    let heads = rows(&a("q_proj"))? / head_dim / if has(&a("gate_proj.weight")) { 1 } else { 2 };
    // the linear attention: [q | k] of its key heads, [v] of its value heads (and [z], in another matrix or, in Qwen3-Next, behind them)
    let dv = len(&l("norm.weight"))?;
    let nv = if next { rows(&l("in_proj_ba"))? / 2 } else { rows(&l("in_proj_a"))? };
    let kernel = shape(&format!("{pre}{}", l("conv1d.weight")))?;
    // (the convolution runs over q, k and v)
    let nk = kernel.first()?.checked_sub(nv * dv)? / 2 / dv;
    let known = experts.and_then(|e| MIXTURES.iter().find(|m| m.size == (hidden, layers, e) && m.ngrams.is_some() == four && (four || next)));
    let model_type = match known {
        Some(m) => m.kind,
        None if four => "qwen4_moe",
        None if next => "qwen3_next",
        None if experts.is_some() => "qwen3_5_moe",
        None => "qwen3_5",
    };
    let mut t = json!({
        "model_type": if next { "qwen3_next".to_owned() } else { format!("{model_type}_text") },
        "vocab_size": vocab, "hidden_size": hidden, "num_hidden_layers": layers, "rms_norm_eps": 1e-6, "hidden_act": "silu",
        "num_attention_heads": heads, "num_key_value_heads": rows(&a("k_proj"))? / head_dim, "head_dim": head_dim,
        "layer_types": linear.iter().map(|l| if *l { "linear_attention" } else { "full_attention" }).collect::<Vec<_>>(),
        "linear_num_key_heads": nk, "linear_num_value_heads": nv, "linear_key_head_dim": dv, "linear_value_head_dim": dv, "linear_conv_kernel_dim": kernel.last()?,
        // (pictures count in three directions; Qwen3-Next reads texts alone)
        "rope_parameters": if next { json!({"rope_type": "default", "rope_theta": 1e7, "partial_rotary_factor": 0.25}) } else { json!({"rope_type": "default", "rope_theta": 1e7, "partial_rotary_factor": 0.25, "mrope_section": [11, 11, 10]}) },
        "max_position_embeddings": known.map_or(262144, |m| m.longest), "tie_word_embeddings": !head,
        "mtp_num_hidden_layers": (0..).take_while(|i| ["input_layernorm", "attn_hyper_connection.hc_norm"].iter().any(|n| h.contains_key(&format!("mtp.layers.{i}.{n}.weight")))).count(),
        // (Qwen4's n-grams end at this one)
        "eos_token_id": if vocab >= QWEN35 { json!(248044) } else { json!([151645, 151643]) },
    });
    let mut lacks = None;
    let mut unknown = |what: String| lacks = Some(format!("{what} cannot be told from the weights, and it is no model Korat knows: put its config.json beside it, named like the file (NAME.config.json)"));
    if let Some(e) = experts {
        let of = |k: &str| (0..layers).find_map(|i| rows(&format!("layers.{i}.mlp.{k}")));
        // (all experts of a layer in one tensor [experts, 2 x width, hidden], or each by itself)
        let stacked = (0..layers).find_map(|i| ["gate_up_proj", "gate_up_proj.weight"].iter().find_map(|k| shape(&format!("{pre}layers.{i}.mlp.experts.{k}")))).filter(|s| s.len() == 3).map(|s| s[1] / 2);
        // (korat-llm's own store has them in files of another kind: as wide as the shared one in every model of these)
        let shared = of("shared_expert.gate_proj");
        t["num_experts"] = json!(e);
        t["moe_intermediate_size"] = json!(stacked.or_else(|| of("experts.0.gate_proj")).or(shared)?);
        t["shared_expert_intermediate_size"] = json!(shared.unwrap_or(0));
        // (Qwen3.5-35B-A3B and 122B-A10B have 256 experts and take 8, 397B-A17B 512 and 10)
        match known.map(|m| m.per_token).or(match e { 256 if !four => Some(8), 512 if !four => Some(10), _ => None }) {
            Some(n) => t["num_experts_per_tok"] = json!(n),
            None => unknown(format!("how many of its {e} experts answer for a token")),
        }
    } else {
        t["intermediate_size"] = json!(rows("layers.0.mlp.gate_proj")?);
    }
    if four {
        let hc = "layers.0.attn_hyper_connection.";
        t["output_gate_type"] = json!("sigmoid");
        t["hc_count"] = json!(len(&format!("{hc}hc_norm.weight"))? / hidden);
        t["hc_lowrank"] = json!(rows(&format!("{hc}input_mix_weight_down"))?);
        // (counted from 1)
        let ple: Vec<usize> = (0..layers).filter(|i| has(&format!("layers.{i}.ple.key_proj.weight"))).collect();
        if let Some(p) = ple.first().map(|i| format!("layers.{i}.ple.")) {
            t["ple_embed_dim"] = json!(shape(&format!("{pre}{p}key_proj.weight"))?.get(1)?);
            t["ple_conv_kernel_size"] = json!(shape(&format!("{pre}{p}conv1d.weight"))?.last()?);
            t["ngram_size"] = json!(3);
            t["heads_per_ngram"] = json!(len(&format!("{p}ple_embedding.ngram_heads_vocab_sizes")).map_or(8, |n| n / 2));
            match known.and_then(|m| m.ngrams) {
                Some((base, by)) => (t["ngram_vocab_size_base"], t["make_ngram_vocab_size_divisible_by"]) = (json!(base), json!(by)),
                None => unknown("how its n-gram table is cut".to_owned()),
            }
        }
        t["ple_layer_ids"] = json!(ple.iter().map(|i| i + 1).collect::<Vec<_>>());
        // (queries of several heads and a key of one, in one matrix)
        if let Some(d) = len(&a("indexer.k_layernorm.weight")) {
            t["indexer_head_dim"] = json!(d);
            t["indexer_n_heads"] = json!(rows(&a("indexer.index_qk_proj"))? / d - 1);
            t["indexer_kv_heads"] = json!(1);
            t["indexer_budget"] = json!(2048);
            t["indexer_compress_ratio"] = json!(4);
        }
    }
    let mut config = json!({"model_type": model_type, "text_config": t, "tie_word_embeddings": !head});
    if let Some(v) = tower(&shape, h).filter(|_| vocab >= QWEN35) {
        config["vision_config"] = v;
        for (k, id) in [("image_token_id", 248056), ("video_token_id", 248057), ("vision_start_token_id", 248053), ("vision_end_token_id", 248054)] {
            config[k] = json!(id);
        }
    }
    Some(Bare { config, engine: None, names: names(), lacks })
}

/// Whether a config.json beside weights of this width and so many layers is theirs.
fn of_this(c: &Value, hidden: u64, layers: usize) -> bool {
    if !ours(c) {
        return false;
    }
    let t = if c["text_config"].is_object() { &c["text_config"] } else { c };
    let same = |k: &str, n: u64| t[k].as_u64().is_none_or(|v| v == n);
    let is = same("hidden_size", hidden) && same("num_hidden_layers", layers as u64);
    if !is {
        tracing::warn!("a config.json for another model (width {}, {} layers) beside one of width {hidden} and {layers} layers: left out", t["hidden_size"], t["num_hidden_layers"]);
    }
    is
}

/// Muse Glimmer 30B by its names: a gate a channel and four norms a layer, 52 of them. There is one of it, so all its numbers are known (1.5's config.json). The first one's weights look the
/// same; its pictures and videos are cut otherwise and its texts end earlier, so it wants its own config.json beside it.
fn muse(shape: &dyn Fn(&str) -> Option<Vec<u64>>, h: &Map<String, Value>, own: Option<&Value>) -> Option<Bare> {
    let pre = PREFIXES.iter().find(|p| h.contains_key(&format!("{p}layers.51.pre_feedforward_layernorm.weight")))?;
    // (a matrix may be stored under other names than `.weight`)
    let has = |k: &str| h.keys().any(|x| x.strip_prefix(k).is_some_and(|r| r.starts_with('.')));
    if shape(&format!("{pre}norm.weight"))? != [6656] || h.contains_key(&format!("{pre}layers.52.input_layernorm.weight")) || !has(&format!("{pre}layers.0.self_attn.gate_proj")) || !has("lm_head") {
        return None;
    }
    let sees = h.keys().any(|k| k.ends_with("vision_tower.patch_embedder.patch_embedding.weight"));
    if let Some(c) = own.filter(|c| of_this(c, 6656, 52)) {
        return Some(Bare { config: c.clone(), engine: None, names: HashSet::new(), lacks: None });
    }
    let full = |i: usize| i % 4 == 3;
    let mut c = json!({
        "model_type": MUSE,
        "text_config": {
            "model_type": "muse_glimmer_text", "vocab_size": MUSE_WORDS.1, "hidden_size": 6656, "intermediate_size": 19968, "num_hidden_layers": 52, "num_attention_heads": 32, "num_key_value_heads": 2, "head_dim": 128,
            "hidden_activation": "silu", "attention_bias": false, "rms_norm_eps": 1e-5, "post_norm_eps": 1e-8, "qk_scale_factor": 3.87, "output_multiplier": 0.196_116_135_138_184_04, "final_logit_softcapping": 20.0,
            "sliding_window": 2048, "layer_types": (0..52).map(|i| if full(i) { "full_attention" } else { "sliding_attention" }).collect::<Vec<_>>(), "layer_rope_theta": (0..52).map(|i| if full(i) { 0.0 } else { 500_000.0 }).collect::<Vec<_>>(),
            "rope_parameters": {"rope_type": "default", "rope_theta": 500_000.0}, "max_position_embeddings": 1 << 20, "tie_word_embeddings": false, "eos_token_id": 200001,
        },
        "tie_word_embeddings": false,
    });
    if sees {
        let whole = |i: usize| full(i) || i == 49;
        for (k, v) in [("image_token_id", json!(200092)), ("video_token_id", json!(200091)), ("projector_hidden_size", json!(4096)), ("out_hidden_size", json!(6144)), ("projector_hidden_act", json!("gelu"))] {
            c[k] = v;
        }
        c["vision_config"] = json!({
            "model_type": "muse_glimmer_vision", "hidden_size": 1536, "num_hidden_layers": 50, "num_attention_heads": 16, "intermediate_size": 8960, "hidden_act": "gelu", "layer_norm_eps": 1e-5, "patch_size": 14, "patch_temporal": 2, "merge_size": 2,
            "pos_emb_height": 32, "pos_emb_width": 32, "max_position_embeddings": 1024, "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
            "layer_types": (0..50).map(|i| if whole(i) { "full_attention" } else { "window_attention" }).collect::<Vec<_>>(), "use_ij_pos_encoding": true, "video_compression_ratio": 4,
        });
    }
    Some(Bare { config: c, engine: None, names: HashSet::new(), lacks: None })
}

/// NemoChonk Nano 95B by the names Mistral gives its tensors: there is one of it, so all its numbers are known (its params.json).
fn chonk(shape: &dyn Fn(&str) -> Option<Vec<u64>>, h: &Map<String, Value>) -> Option<Bare> {
    if !h.contains_key("layers.0.attention_connection.reader.read_logit") || shape("tok_embeddings.weight")? != [262144, 3072] || !h.contains_key("layers.71.ffn_norm.weight") {
        return None;
    }
    let pattern = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
    let dsa = |kv8: bool| json!({"topk": 2048, "n_heads": 4, "head_dim": 128, "rope_head_dim": 0, "norm_eps": 1e-6, "fp8_kv_cache": kv8});
    let mut p = json!({
        "dim": 3072, "n_layers": 72, "head_dim": 256, "hidden_dim": 12288, "n_heads": 16, "n_kv_heads": 1, "norm_eps": 1e-5, "vocab_size": 262144, "max_position_embeddings": 1048576,
        "nope": "nope", "dsa": dsa(true), "hybrid_layer_pattern": pattern, "layer_naming_convention": "megatron", "ffn_type": "squared_relu", "squared_relu_tanh_clamp_scale": 16.0,
        "moe": {"num_experts": 512, "num_experts_per_tok": 10, "num_expert_groups": 1, "routed_scale": 3.16, "expert_hidden_dim": 4096, "num_shared_experts": 1, "expert_latent_dim": 768,
                "expert_latent_rms_norm": true, "shortcut_moe_pos1": true, "renorm_strategy": "NORMALIZED_SIGMOID", "router_bias_space": "score"},
        "gdp": {"n_qk_heads": 24, "n_v_heads": 24, "qk_head_dim": 128, "v_head_dim": 64, "conv_kernel_size": 4, "output_gate": "mamba2", "decay": {"activation": "softplus", "lower_bound": null}, "num_householder": 3},
        "residual": {"wide_residual": {"num_residuals": 3, "wide_embedding": false, "retention": {"init": 0.999, "max_forget": 0.1}}},
    });
    if h.contains_key("mtp_linear.weight") {
        p["mtp"] = json!({"n_layers": 1, "depth": 3, "norm_strategy": "megatron", "dspark": null, "is_moe": true, "shortcut_moe": true, "dsa": dsa(false)});
    }
    if h.contains_key("vision_encoder.patch_conv.weight") {
        p["vision_encoder"] = json!({
            "image_token_id": 10, "image_break_token_id": 12, "image_end_token_id": 13, "intermediate_size": 6144, "num_hidden_layers": 30, "num_attention_heads": 16, "mm_projector_id": "patch_merge",
            "spatial_merge_size": 2, "hidden_size": 2048, "num_channels": 3, "image_size": 1540, "max_image_size": 1540, "patch_size": 14, "rope_theta": 10000.0,
            "add_pre_mm_projector_layer_norm": true, "adapter_bias": false, "projector_gelu_tanh_approximate": true});
    }
    Some(Bare { config: crate::llm_config::params(&p)?, engine: Some(p), names: HashSet::new(), lacks: None })
}

/// The encoder of its pictures: Qwen3.5's `vision_config`.
fn tower(shape: &dyn Fn(&str) -> Option<Vec<u64>>, h: &Map<String, Value>) -> Option<Value> {
    let pre = ["model.visual.", "visual."].into_iter().find(|p| h.contains_key(&format!("{p}patch_embed.proj.weight")))?;
    let at = |k: &str| shape(&format!("{pre}{k}"));
    let rows = |k: &str| at(&format!("{k}.weight")).or_else(|| at(&format!("{k}._weight_qdata"))).and_then(|s| s.first().copied());
    // [width, colours, steps, patch, patch]
    let patch = at("patch_embed.proj.weight").filter(|s| s.len() == 5)?;
    let depth = (0..).take_while(|i| h.contains_key(&format!("{pre}blocks.{i}.norm1.weight"))).count();
    Some(json!({
        "model_type": "qwen3_5", "hidden_size": patch[0], "depth": depth, "intermediate_size": rows("blocks.0.mlp.linear_fc1")?,
        // (heads of 72 in the encoder all large ones have, of 64 in the small ones')
        "num_heads": if patch[0] == 1152 { 16 } else { patch[0] / 64 },
        "patch_size": patch[4], "temporal_patch_size": patch[2], "spatial_merge_size": 2, "num_position_embeddings": rows("pos_embed").unwrap_or(2304), "deepstack_visual_indexes": [],
    }))
}

#[cfg(test)]
pub mod tests {
    use super::*;

    type Tensors = Vec<(String, &'static str, Vec<u64>)>;

    fn write(p: &Path, t: &Tensors) {
        let mut at = 0;
        let h: Map<String, Value> = t.iter().map(|(k, d, s)| {
            let n = s.iter().product::<u64>();
            at += n;
            (k.clone(), json!({"dtype": d, "shape": s, "data_offsets": [at - n, at]}))
        }).collect();
        let j = serde_json::to_vec(&h).unwrap();
        std::fs::write(p, [&(j.len() as u64).to_le_bytes()[..], &j].concat()).unwrap();
    }

    /// Qwen3.5's names: `n` layers, every fourth of full attention, (hidden, ffn, heads, heads of k and v, vocabulary); `w` the type of its matrices.
    fn qwen(pre: &str, n: usize, (h, f, heads, kv, vocab): (u64, u64, u64, u64, u64), w: &'static str) -> Tensors {
        let mut t: Tensors = vec![(format!("{pre}embed_tokens.weight"), w, vec![vocab, h]), (format!("{pre}norm.weight"), "BF16", vec![h])];
        for i in 0..n {
            let l = format!("{pre}layers.{i}.");
            t.extend(["input_layernorm", "post_attention_layernorm"].map(|k| (format!("{l}{k}.weight"), "BF16", vec![h])));
            t.extend([("gate_proj", vec![f, h]), ("up_proj", vec![f, h]), ("down_proj", vec![h, f])].map(|(k, s)| (format!("{l}mlp.{k}.weight"), w, s)));
            if (i + 1) % 4 == 0 {
                t.extend([("q_proj", vec![2 * heads * 256, h]), ("k_proj", vec![kv * 256, h]), ("v_proj", vec![kv * 256, h]), ("o_proj", vec![h, heads * 256])].map(|(k, s)| (format!("{l}self_attn.{k}.weight"), w, s)));
                t.extend(["q_norm", "k_norm"].map(|k| (format!("{l}self_attn.{k}.weight"), "BF16", vec![256])));
            } else {
                t.extend([("in_proj_qkv", vec![8192, h]), ("in_proj_z", vec![4096, h]), ("out_proj", vec![h, 4096])].map(|(k, s)| (format!("{l}linear_attn.{k}.weight"), w, s)));
                t.extend([("in_proj_a.weight", vec![32, h]), ("in_proj_b.weight", vec![32, h]), ("conv1d.weight", vec![8192, 1, 4]), ("norm.weight", vec![128]), ("A_log", vec![32]), ("dt_bias", vec![32])].map(|(k, s)| (format!("{l}linear_attn.{k}"), "BF16", s)));
            }
        }
        t
    }

    fn sees(t: &mut Tensors) {
        t.extend([("patch_embed.proj.weight", vec![1152, 3, 2, 16, 16]), ("pos_embed.weight", vec![2304, 1152]), ("blocks.0.norm1.weight", vec![1152]), ("blocks.1.norm1.weight", vec![1152]), ("blocks.0.mlp.linear_fc1.weight", vec![4304, 1152])].map(|(k, s)| (format!("model.visual.{k}"), "BF16", s)));
    }

    /// Models of weights alone for the comparison with the plugin (language/tests.rs).
    pub fn made(root: &Path) -> Vec<PathBuf> {
        std::fs::create_dir_all(root.join("hf")).unwrap();
        std::fs::create_dir_all(root.join("beside")).unwrap();
        let mut t = qwen("model.language_model.", 8, NINE, "I8");
        t.extend([("lm_head.weight".to_owned(), "I8", vec![248320, 4096]), ("mtp.layers.0.input_layernorm.weight".to_owned(), "BF16", vec![4096])]);
        sees(&mut t);
        let small = qwen("model.", 12, (1024, 3584, 4, 2, 248320), "BF16");
        let odd = qwen("model.", 12, (1024, 3584, 4, 2, 7000), "BF16");
        let mut moe = qwen("model.language_model.", 8, (2048, 512, 8, 2, 248320), "F8_E4M3");
        moe.retain(|t| !t.0.contains(".mlp."));
        moe.push(("lm_head.weight".into(), "BF16", vec![248320, 2048]));
        for i in 0..8 {
            let l = format!("model.language_model.layers.{i}.mlp.");
            moe.extend([("gate.weight", vec![256, 2048]), ("shared_expert.gate_proj.weight", vec![512, 2048]), ("experts.gate_up_proj", vec![256, 1024, 2048])].map(|(k, s)| (format!("{l}{k}"), "BF16", s)));
        }
        let mut all = Vec::new();
        for (name, t) in [("nine.safetensors", &t), ("small.safetensors", &small), ("moe.safetensors", &moe), ("hf/model.safetensors", &t), ("odd.safetensors", &odd), ("beside/mine.safetensors", &small)] {
            write(&root.join(name), t);
            all.push(root.join(name));
        }
        // (a folder without a config.json; what lies beside a file, by its name)
        all[3] = root.join("hf");
        std::fs::write(root.join("beside/mine.config.json"), json!({"model_type": "qwen3_5", "text_config": {"model_type": "qwen3_5_text", "hidden_size": 1024, "num_hidden_layers": 12, "vocab_size": 248320, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 256, "intermediate_size": 3584, "max_position_embeddings": 4096}}).to_string()).unwrap();
        std::fs::write(root.join("beside/own.jinja"), "{% for m in messages %}{{ m.content }}{% endfor %}{# preserve_thinking #}").unwrap();
        std::fs::write(root.join("beside/generation_config.json"), json!({"temperature": 0.3}).to_string()).unwrap();
        all
    }

    fn folder(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("korat-bare-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    const NINE: (u64, u64, u64, u64, u64) = (4096, 12288, 16, 4, 248320);

    /// (the numbers of Qwen3.5-9B's published config.json)
    #[test]
    fn a_configuration_by_names_and_shapes() {
        let d = folder("config");
        let p = d.join("qwen3.5_9b_int8.safetensors");
        let mut t = qwen("model.language_model.", 8, NINE, "I8");
        t.extend([("lm_head.weight".to_owned(), "I8", vec![248320, 4096]), ("mtp.layers.0.input_layernorm.weight".to_owned(), "BF16", vec![4096])]);
        sees(&mut t);
        write(&p, &t);
        let b = known(&p).unwrap();
        let c = &b.config["text_config"];
        assert_eq!((crate::llm::model_type(&p).as_deref(), crate::llm::layers(&p).as_str(), crate::llm::longest(&p), crate::llm::can(&p).guesses), (Some("qwen3_5"), "qwen3_5", Some(262144), 7));
        for (k, v) in [("hidden_size", 4096), ("num_hidden_layers", 8), ("vocab_size", 248320), ("num_attention_heads", 16), ("num_key_value_heads", 4), ("head_dim", 256), ("intermediate_size", 12288), ("linear_num_key_heads", 16), ("linear_num_value_heads", 32), ("linear_key_head_dim", 128), ("linear_value_head_dim", 128), ("linear_conv_kernel_dim", 4), ("mtp_num_hidden_layers", 1)] {
            assert_eq!(c[k], v, "{k}");
        }
        assert_eq!((&c["layer_types"][2], &c["layer_types"][3], &c["tie_word_embeddings"]), (&json!("linear_attention"), &json!("full_attention"), &json!(false)));
        let v = &b.config["vision_config"];
        assert_eq!(["hidden_size", "depth", "num_heads", "intermediate_size", "patch_size", "num_position_embeddings"].map(|k| v[k].as_u64().unwrap()), [1152, 2, 16, 4304, 16, 2304]);
        assert_eq!((crate::sight::takes(&p).sees, stored(&p, false)), (true, Some("int8")));
        // activations alone go with the weights that are there
        let args = crate::llm::options(&p, Some(&json!({"dense.a": "int8"})), None).unwrap();
        assert_eq!(args, ["--dense", "i8/i8"]);
        assert!(crate::llm::options(&p, None, Some(&json!({"spec": "mtp:3"}))).unwrap().contains(&"mtp:3".to_owned()));
        // the same weights in a folder without its config.json, and under torchao's names
        let f = d.join("folder");
        std::fs::create_dir_all(&f).unwrap();
        let t: Tensors = t.into_iter().map(|(k, d, s)| if d == "I8" && !k.contains("embed") { (k.replace(".weight", "._weight_qdata"), "F8_E4M3", s) } else { (k, d, s) }).collect();
        write(&f.join("model.safetensors"), &t);
        assert_eq!((&known(&f).unwrap().config, stored(&f, false)), (&b.config, Some("fp8")));
        assert_eq!(crate::llm::model_type(&f.join("model.safetensors")).as_deref(), Some("qwen3_5"));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn what_is_no_language_model_by_itself() {
        let d = folder("others");
        let p = d.join("a.safetensors");
        let at = |t: &Tensors| {
            // (a time stamp and a size of its own each)
            let _ = std::fs::remove_file(&p);
            write(&p, t);
            known(&p)
        };
        // a large one's text encoder without its head; the small ones have their table for one
        assert!(at(&qwen("model.", 8, NINE, "BF16")).is_none());
        let small = at(&qwen("model.", 12, (1024, 3584, 4, 2, 248320), "BF16")).unwrap();
        assert_eq!((&small.config["text_config"]["tie_word_embeddings"], &small.config["text_config"]["num_attention_heads"], small.config["vision_config"].is_null()), (&json!(true), &json!(4), true));
        // cut short: no norm behind its last layer
        let mut cut = qwen("model.", 9, NINE, "BF16");
        cut.push(("lm_head.weight".into(), "BF16", vec![248320, 4096]));
        cut.retain(|t| t.0 != "model.norm.weight");
        assert!(at(&cut).is_none());
        // Qwen3 has no linear attention (the image engine's)
        let mut plain = qwen("model.", 10, NINE, "BF16");
        plain.push(("lm_head.weight".into(), "BF16", vec![248320, 4096]));
        plain.retain(|t| !t.0.contains("linear_attn"));
        assert!(at(&plain).is_none());
        let _ = std::fs::remove_dir_all(&d);
    }

    /// Experts, stacked or each by itself; what the weights do not say is asked for, and taken from a file beside them.
    #[test]
    fn experts_and_files_beside() {
        let d = folder("experts");
        let moe = |experts: u64, stacked: bool| {
            let mut t = qwen("model.language_model.", 8, (2048, 512, 8, 2, 248320), "BF16");
            t.retain(|t| !t.0.contains(".mlp."));
            t.push(("lm_head.weight".into(), "BF16", vec![248320, 2048]));
            for i in 0..8 {
                let l = format!("model.language_model.layers.{i}.mlp.");
                t.extend([("gate.weight", vec![experts, 2048]), ("shared_expert.gate_proj.weight", vec![512, 2048])].map(|(k, s)| (format!("{l}{k}"), "BF16", s)));
                t.push(if stacked { (format!("{l}experts.gate_up_proj"), "BF16", vec![experts, 1024, 2048]) } else { (format!("{l}experts.0.gate_proj.weight"), "BF16", vec![512, 2048]) });
            }
            t
        };
        for stacked in [true, false] {
            let p = d.join(format!("m{stacked}.safetensors"));
            write(&p, &moe(256, stacked));
            let c = &known(&p).unwrap().config;
            assert_eq!(["num_experts", "num_experts_per_tok", "moe_intermediate_size", "shared_expert_intermediate_size"].map(|k| c["text_config"][k].as_u64().unwrap()), [256, 8, 512, 512]);
            assert_eq!(crate::llm::layers(&p), "qwen3_5_moe");
        }
        let p = d.join("odd.v2.safetensors");
        write(&p, &moe(100, true));
        assert!(refused(&p).unwrap().contains("NAME.config.json"));
        std::fs::write(d.join("odd.v2.config.json"), json!({"model_type": "qwen3_5_moe", "text_config": {"hidden_size": 2048, "num_experts": 100, "vocab_size": 7, "max_position_embeddings": 4096}}).to_string()).unwrap();
        assert_eq!((crate::llm::longest(&p), refused(&p).unwrap()), (Some(4096), "its vocabulary of 7 is none of those Korat has: put its tokenizer.json beside it, named odd.v2.tokenizer.json".to_owned()));
        std::fs::write(d.join("odd.v2.tokenizer.json"), "{}").unwrap();
        assert_eq!(refused(&p), None);
        // (plain names count only where they can be nobody else's)
        std::fs::write(d.join("chat_template.jinja"), "x").unwrap();
        assert_eq!(beside(&p, "chat_template.jinja"), d.join("odd.v2.chat_template.jinja"));
        for f in ["mtrue.safetensors", "mfalse.safetensors"] {
            std::fs::remove_file(d.join(f)).unwrap();
        }
        assert_eq!(beside(&p, "chat_template.jinja"), d.join("chat_template.jinja"));
        // the weights inside a model's folder are that folder
        let f = d.join("whole");
        std::fs::create_dir_all(&f).unwrap();
        write(&f.join("model.safetensors"), &moe(256, true));
        assert_eq!(whole(f.join("model.safetensors")), f.join("model.safetensors"));
        std::fs::write(f.join("config.json"), json!({"model_type": "qwen3_5_moe"}).to_string()).unwrap();
        assert_eq!((whole(f.join("model.safetensors")), whole(p.clone())), (f.clone(), p));
        // (whatever they are called, where there is no doubt)
        std::fs::rename(f.join("model.safetensors"), f.join("my-merge.safetensors")).unwrap();
        let one = f.join("my-merge.safetensors");
        assert_eq!((whole(one.clone()), only(&f), stored(&one, false), crate::llm_config::Config::read(&f).is_none()), (one.clone(), Some(one), Some("bf16"), true));
        // (with another beside it both are models by themselves, and the config.json is neither's)
        write(&f.join("another.safetensors"), &moe(256, true));
        assert_eq!((weights_in(&f), only(&f), crate::llm::model_type(&f)), (None, None, None));
        assert_eq!(crate::llm::model_type(&f.join("another.safetensors")).as_deref(), Some("qwen3_5_moe"));
        let _ = std::fs::remove_dir_all(&d);
    }

    /// bitsandbytes' files: the codes in one column, the shape in a JSON tensor beside them.
    #[test]
    fn packed_in_four_bits() {
        let d = folder("nf4");
        let p = d.join("qwen3.5_9b_nf4.safetensors");
        let mut t = qwen("model.language_model.", 8, NINE, "BF16");
        t.push(("lm_head.weight".into(), "BF16", vec![248320, 4096]));
        let mut notes = Vec::new();
        for i in 0..t.len() {
            if t[i].0.contains(".layers.") && t[i].2.len() == 2 {
                let (k, s) = (t[i].0.clone(), t[i].2.clone());
                (t[i].1, t[i].2) = ("U8", vec![s[0] * s[1] / 2, 1]);
                let j = json!({"quant_type": "nf4", "blocksize": 64, "shape": s}).to_string();
                notes.push((format!("{k}.{NF4}"), "U8", vec![j.len() as u64], j));
            }
        }
        t.extend(notes.iter().map(|n| (n.0.clone(), n.1, n.2.clone())));
        write(&p, &t);
        // (the notes alone have bytes in this file; the rest is a hole)
        let (h, at) = (models::header(&p).unwrap(), 8 + u64::from_le_bytes(std::fs::read(&p).unwrap()[..8].try_into().unwrap()));
        let f = std::fs::File::options().write(true).open(&p).unwrap();
        for (k, .., j) in &notes {
            use std::io::{Seek, Write};
            let mut f = &f;
            f.seek(std::io::SeekFrom::Start(at + h[k]["data_offsets"][0].as_u64().unwrap())).unwrap();
            f.write_all(j.as_bytes()).unwrap();
        }
        let c = &known(&p).unwrap().config["text_config"];
        assert_eq!(["num_attention_heads", "num_key_value_heads", "intermediate_size", "linear_num_value_heads"].map(|k| c[k].as_u64().unwrap()), [16, 4, 12288, 32]);
        assert_eq!(stored(&p, false), Some("nf4"));
        let args = |v: Value| crate::llm::options(&p, Some(&v), None).map_err(|e| e.to_string());
        assert_eq!((args(json!({"dense.a": "bf16"})).unwrap(), args(json!({"dense.w": "int8"})).unwrap()), (vec![], vec!["--dense".to_owned(), "i8".to_owned()]));
        assert_eq!(args(json!({"dense.a": "int8"})).unwrap(), ["--dense", "file/i8"]);
        assert!(args(json!({"dense.a": "int4"})).unwrap_err().contains("W nf4 / A int4"));
        let _ = std::fs::remove_dir_all(&d);
    }

    /// The other forms of four bits, by the names their makers' tools give what lies beside the codes; heads, gates and more stay in 16 bits in such folders.
    #[test]
    fn stored_by_its_names() {
        let d = folder("forms");
        for (form, codes, beside, is) in [
            ("ct-nvfp4", (".weight_packed", "U8"), &[(".weight_scale", "F8_E4M3"), (".weight_global_scale", "F32")][..], Some("nvfp4")),
            ("modelopt", (".weight", "U8"), &[(".weight_scale", "F8_E4M3"), (".weight_scale_2", "F32")], Some("nvfp4")),
            ("ct-int4", (".weight_packed", "I32"), &[(".weight_scale", "BF16"), (".weight_shape", "I64")], Some("int4 (packed)")),
            ("gptq", (".qweight", "I32"), &[(".qzeros", "I32"), (".scales", "F16")], Some("int4 (packed)")),
            ("quark", (".weight", "U8"), &[(".weight_scale", "U8")], Some("mxfp4")),
            ("fp8", (".weight", "F8_E4M3"), &[(".weight_scale", "BF16")], Some("fp8")),
        ] {
            let p = d.join(form);
            std::fs::create_dir_all(&p).unwrap();
            let mut t: Tensors = Vec::new();
            for (k, dt, s) in qwen("model.language_model.", 4, NINE, "BF16") {
                let Some(m) = k.strip_suffix(".weight").filter(|m| m.contains(".layers.") && (m.ends_with("_proj") || m.contains("in_proj"))) else {
                    t.push((k, dt, s));
                    continue;
                };
                t.push((format!("{m}{}", codes.0), codes.1, vec![s[0], s[1] / 2]));
                t.extend(beside.iter().map(|(n, dt)| (format!("{m}{n}"), *dt, vec![s[0], 1])));
            }
            t.push(("lm_head.weight".into(), "BF16", vec![248320, 4096]));
            write(&p.join("model.safetensors"), &t);
            std::fs::write(p.join("config.json"), crate::language::tests::numbers("qwen3_5").to_string()).unwrap();
            assert_eq!(stored(&p, false), is, "{form}");
            if FOURS.contains(&is.unwrap()) {
                let args = |v: Value| crate::llm::options(&p, Some(&v), None).unwrap();
                assert_eq!(args(json!({"dense.a": "int8", "head.a": "int8"})), ["--dense", "file/i8", "--head", "file/i8"], "{form}");
            }
        }
        let _ = std::fs::remove_dir_all(&d);
    }

    /// (the numbers of Qwen4-35B-A3B's published config.json, from its published tensors' shapes)
    #[test]
    fn qwen4_needs_no_file_beside_it() {
        let d = folder("qwen4");
        let p = d.join("qwen4_35b_a3b.safetensors");
        let four = |layers: usize, hidden: u64, experts: u64| {
            let mut t = qwen("model.language_model.", layers, (hidden, 512, 16, 2, 248320), "BF16");
            t.retain(|t| !t.0.contains(".mlp.") && !t.0.contains("layernorm.weight") && t.0 != "model.language_model.norm.weight");
            t.push(("lm_head.weight".into(), "BF16", vec![248320, hidden]));
            let hc = |at: &str| [("hc_norm", vec![4 * hidden]), ("input_mix_weight_down", vec![256, 4 * hidden]), ("input_mix_weight_up", vec![4 * hidden, 256])].map(|(k, s)| (format!("{at}.{k}.weight"), "BF16", s));
            t.extend(hc("model.language_model.hyper_connection_mixer"));
            for i in 0..layers {
                let l = format!("model.language_model.layers.{i}.");
                t.extend(hc(&format!("{l}attn_hyper_connection")));
                t.extend([("gate.weight", vec![experts, hidden]), ("shared_expert.gate_proj.weight", vec![512, hidden])].map(|(k, s)| (format!("{l}mlp.{k}"), "BF16", s)));
                t.push((format!("{l}mlp.experts.gate_up_proj"), "BF16", vec![experts, 1024, hidden]));
                if (i + 1) % 4 == 0 {
                    t.extend([("index_qk_proj.weight", vec![640, hidden]), ("k_layernorm.weight", vec![128])].map(|(k, s)| (format!("{l}self_attn.indexer.{k}"), "BF16", s)));
                }
            }
            t.extend([("key_proj.weight", vec![4 * hidden, hidden]), ("conv1d.weight", vec![4 * hidden, 1, 4]), ("ple_embedding.ngram_heads_vocab_sizes", vec![16])].map(|(k, s)| (format!("model.language_model.layers.1.ple.{k}"), "BF16", s)));
            t.push(("mtp.layers.0.attn_hyper_connection.hc_norm.weight".into(), "BF16", vec![4 * hidden]));
            t
        };
        write(&p, &four(40, 2048, 256));
        let b = known(&p).unwrap();
        let want = json!({
            "full": 10, "hc_count": 4, "hc_lowrank": 256, "head_dim": 256, "heads_per_ngram": 8, "hidden_size": 2048, "indexer_budget": 2048, "indexer_compress_ratio": 4, "indexer_head_dim": 128,
            "indexer_kv_heads": 1, "indexer_n_heads": 4, "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128, "linear_num_key_heads": 16, "linear_num_value_heads": 32, "linear_value_head_dim": 128,
            "make_ngram_vocab_size_divisible_by": 512, "max_position_embeddings": 1048576, "moe_intermediate_size": 512, "mtp_num_hidden_layers": 1, "ngram_size": 3, "ngram_vocab_size_base": 10000000,
            "eos_token_id": 248044, "num_attention_heads": 16, "num_experts": 256, "num_experts_per_tok": 8, "num_hidden_layers": 40, "num_key_value_heads": 2, "output_gate_type": "sigmoid", "ple_conv_kernel_size": 4,
            "ple_embed_dim": 2048, "ple_layer_ids": [2], "shared_expert_intermediate_size": 512, "vocab_size": 248320, "tie_word_embeddings": false});
        let c = &b.config["text_config"];
        for (k, v) in want.as_object().unwrap() {
            let got = if k == "full" { json!(c["layer_types"].as_array().unwrap().iter().filter(|t| *t == "full_attention").count()) } else { c[k].clone() };
            assert_eq!(got, *v, "{k}");
        }
        assert_eq!((crate::llm::layers(&p).as_str(), &b.lacks), ("qwen4_moe", &None));
        // its words are Qwen3.5's, cut in its own way
        std::fs::write(d.join("qwen35_tokenizer.json"), json!({"version": "1.0", "added_tokens": [], "normalizer": {"type": "NFC"}, "pre_tokenizer": null, "post_processor": null, "decoder": null,
            "model": {"type": "BPE", "ignore_merges": false, "vocab": {"a": 0, "b": 1, "ab": 2}, "merges": [["a", "b"]]}}).to_string()).unwrap();
        let w = with_data(&d, || words(&p)).unwrap();
        assert_eq!(w, Words::Ours(d.join("qwen35_tokenizer.json"), Cut::Four));
        let t: Value = serde_json::from_str(&w.load().unwrap().to_string(false).unwrap()).unwrap();
        assert_eq!((&t["normalizer"], &t["model"]["ignore_merges"], t["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"].as_str()), (&Value::Null, &json!(true), Some(crate::gguf_lm::QWEN35)));
        // another cut of it is asked about
        write(&p, &four(8, 1024, 64));
        assert!(refused(&p).unwrap().contains("it is no model Korat knows"));
        let _ = std::fs::remove_dir_all(&d);
    }

    /// One folder with models of every shape: each is one by itself, what lies beside them overrides only where it can be one model's alone.
    #[test]
    fn folders_as_they_come() {
        let d = folder("mixed");
        let nine = |p: &Path| {
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            let mut t = qwen("model.", 8, NINE, "I8");
            t.push(("lm_head.weight".into(), "I8", vec![248320, 4096]));
            write(p, &t);
        };
        let put = |p: &str, text: &str| {
            std::fs::create_dir_all(d.join(p).parent().unwrap()).unwrap();
            std::fs::write(d.join(p), text).unwrap();
        };
        nine(&d.join("llm/shelf/a-int8.safetensors"));
        nine(&d.join("llm/shelf/b.safetensors"));
        nine(&d.join("llm/shelf/hf/model.safetensors"));
        nine(&d.join("llm/shelf/hf/also-here.safetensors"));
        nine(&d.join("llm/shelf/alone/c.safetensors"));
        put("llm/shelf/hf/config.json", &json!({"model_type": "qwen3_5", "text_config": {"max_position_embeddings": 1000}}).to_string());
        // (nobody's: two models lie there)
        put("llm/shelf/config.json", &json!({"model_type": "qwen3_5", "text_config": {"max_position_embeddings": 2000}}).to_string());
        put("llm/shelf/notes.jinja", "nobody's");
        put("llm/shelf/b.jinja", "b's");
        // (c's, by any name; the numbers of another model are not)
        put("llm/shelf/alone/my own.jinja", "c's");
        put("llm/shelf/alone/config.json", &json!({"model_type": "qwen3_5", "text_config": {"hidden_size": 5120, "max_position_embeddings": 3000}}).to_string());
        let dirs = models::ModelDirs { roots: vec![d.clone()], yaml: vec![] };
        let got: Vec<String> = dirs.llm_folders().into_iter().map(|f| f.2).collect();
        assert_eq!(got, ["shelf/a-int8.safetensors", "shelf/alone/c.safetensors", "shelf/b.safetensors", "shelf/hf", "shelf/hf/also-here.safetensors"]);
        let at = |n: &str| dirs.resolve_llm(n).unwrap();
        assert_eq!(["shelf/a-int8.safetensors", "shelf/hf", "shelf/hf/also-here.safetensors", "shelf/alone/c.safetensors"].map(|n| crate::llm::longest(&at(n)).unwrap()), [262144, 1000, 262144, 262144]);
        assert_eq!(at("shelf/hf/model.safetensors"), d.join("llm/shelf/hf"));
        let jinja = |n: &str| std::fs::read_to_string(beside(&at(n), "chat_template.jinja")).ok();
        assert_eq!(["shelf/a-int8.safetensors", "shelf/b.safetensors", "shelf/alone/c.safetensors"].map(jinja), [None, Some("b's".to_owned()), Some("c's".to_owned())]);
        put("llm/shelf/alone/config.json", &json!({"model_type": "qwen3_5", "text_config": {"hidden_size": 4096, "max_position_embeddings": 3000}}).to_string());
        assert_eq!(crate::llm::longest(&at("shelf/alone/c.safetensors")), Some(3000));
        let _ = std::fs::remove_dir_all(&d);
    }
}
