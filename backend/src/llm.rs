//! The LLM engine (`korat-llm <model> serve`, continuous batching over a paged KV cache, see
//! engine/src/llm/README.md) as a child process: JSON lines over its stdin / stdout. Tokenisation (the model's
//! tokenizer.json), the chat formats and the prefix-cache marks live here; the engine batches the requests and
//! samples. openai.rs serves it as OpenAI / Anthropic chat (`korat-serve serve <folder>`); an instance starts one for
//! a text generation node on a model folder (engine.rs: it and the image engine take turns on the GPU).
//!
//! Pictures and videos of a conversation go to the engine as files, a token for each in the prompt (sight.rs).
//!
//! Language plugins describe each model's tokenizer, chat templates, capabilities and network.

use crate::atem;
use crate::engine::EngineSpec;
use crate::language::{self, Can};
use crate::language::Defaults;
#[cfg(test)]
use crate::llm_config;
use crate::openai::{ChatMsg, ChatOpts};
use crate::pe::ThinkSplit;
use crate::replies::Calls;
use crate::sight::{Bit, Laid, Sight};
use crate::template::{Template, Thinks};
use crate::tools::{CallSplit, Tool};
use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tokenizers::Tokenizer;
use tokio::io::{AsyncWriteExt, BufReader};
use tokio::sync::{mpsc, Mutex};

/// Reference chat format fixtures for template tests.
#[cfg(test)]
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Family {
    Qwen35,
    Qwen4,
}
/// The architectures korat-llm runs (config.json `model_type`).
#[cfg(test)]
pub const MODEL_TYPES: &[&str] = &["qwen3_5", "qwen3_5_moe", "qwen4_moe", "qwen4_exp", "qwen3_next", llm_config::CHONK, llm_config::MUSE];

/// The kind of a model folder's layers, for [`options`] and [`speedups`]: its `model_type` ("" where korat-llm does not run
/// it), " moe" behind it where it has routed experts and its name does not say so.
#[cfg(test)]
pub fn layers(dir: &Path) -> String {
    let m = language::look(dir);
    if m.can.experts && !m.kind.contains("moe") { format!("{} moe", m.kind) } else { m.kind.clone() }
}

/// The family of a language model korat-llm runs, by its path (None: it is none).
pub fn model_type(dir: &Path) -> Option<String> {
    Some(language::look(dir)).filter(|m| !m.kind.is_empty()).map(|m| m.kind.clone())
}

/// The path a model goes by: the folder whose weights a path names, the one model of a folder that only holds it; any other path as it is.
pub fn whole(p: PathBuf) -> PathBuf {
    language::look(&p).path.clone()
}

/// The type most of the weights of a model's layers, or of the encoder of its pictures (`visual`), are stored in.
pub fn stored(dir: &Path, visual: bool) -> Option<String> {
    language::look(dir).can.stored[usize::from(visual)].clone()
}

/// The files a model's weights are in.
pub fn files(dir: &Path) -> Vec<PathBuf> {
    language::look(dir).weights.clone()
}

/// Every kernel of a language model that rounds otherwise than its baseline: the same formula on the same types. The loader's `rounding` asks for it ([`rounding`]); `moe-bf16`, which
/// stores the experts' outputs in fewer bits, is asked for by its name alone.
pub const ROUNDING: &str = "rounding";
const PACKED: &str = "int4 (packed)";
pub const FOURS: [&str; 4] = ["nf4", PACKED, "nvfp4", "mxfp4"];
/// A part of it, as older clients name it: Gated DeltaNet's chunked recurrence with its three large products on 16-bit operands, where the engine has no asm kernels for it.
pub const GDN_FP16: &str = "gdn-fp16";
/// Another part: the linears of 65 to 512 rows (a short prompt) with their sums cut in pieces where a launch would leave the card half empty.
pub const GEMM_SPLIT: &str = "gemm-split";

/// A language model's options with what its loader's `rounding` stands for.
pub fn rounding(opts: Option<Value>) -> Value {
    let mut o = opts.and_then(|v| if let Value::Object(o) = v { Some(o) } else { None }).unwrap_or_default();
    let mut l = o.get("lossy").and_then(Value::as_array).cloned().unwrap_or_default();
    if !l.iter().any(|x| x == ROUNDING) {
        l.push(json!(ROUNDING));
    }
    o.insert("lossy".into(), json!(l));
    Value::Object(o)
}

/// The speed-ups that change a model's rounding (`--lossy`): all that only do that, their older parts, and the experts' outputs in fewer bits.
#[cfg(test)]
fn speedups(layers: &str) -> &'static [&'static str] {
    match layers.split(' ').next().unwrap_or_default() {
        llm_config::CHONK | llm_config::MUSE => &[ROUNDING],
        "qwen3_next" | "qwen4_exp" => &["moe-bf16", ROUNDING, GDN_FP16, GEMM_SPLIT],
        t if t.contains("moe") => &["moe-bf16", ROUNDING, GDN_FP16, GEMM_SPLIT],
        _ => &[ROUNDING, GDN_FP16, GEMM_SPLIT],
    }
}

/// Why korat-llm does not run a model it lists, for the user (a GGUF file, or a folder as NemoChonk's makers publish it: another folder is the engine's to judge).
pub fn refused(dir: &Path) -> Option<String> {
    language::missing().or_else(|| language::look(dir).why_not())
}

/// What a loader can say of a model.
pub fn can(dir: &Path) -> Can {
    language::look(dir).can.clone()
}
/// Of a layer that is asked again and again, and of a drafter's block of eight.
const MOST_GUESSES: u32 = 7;

/// The most tokens a drafter guesses: its block but the token it begins with (Muse Glimmer's: 15).
pub fn block_guesses(dir: &Path, drafter: Option<&Path>) -> u32 {
    drafter.and_then(|d| language::look(dir).drafters.iter().find(|x| x.0 == d).map(|x| x.1)).unwrap_or(MOST_GUESSES)
}
/// The DFlash 2 drafters that fit a model, in the order korat-llm looks for one (engine llm/dflash.cpp `draft_beside`): those in the model's own folder, the makers' repository beside it that has
/// the folder's name with `-assistant` behind it (Muse Glimmer's), the others.
pub fn drafters(dir: &Path) -> Vec<PathBuf> {
    language::look(dir).drafters.iter().map(|d| d.0.clone()).collect()
}

/// The drafter a model runs with: the one that is named, else the first. (Whether one pays is korat-llm's to say, so none is passed on that was not asked for.)
pub fn drafter(dir: &Path, named: Option<&Path>) -> Option<PathBuf> {
    named.map(Path::to_owned).or_else(|| drafters(dir).into_iter().next())
}

/// The first of the language model folders that korat-llm runs (what "none chosen" means).
pub fn first(dirs: &crate::models::ModelDirs) -> Option<PathBuf> {
    dirs.llm_folders().into_iter().map(|(_, dir, name)| dir.join(name)).find(|p| refused(p).is_none())
}

/// The longest sequence a model folder's model takes, in tokens (None: its config.json does not say).
pub fn longest(dir: &Path) -> Option<u32> {
    language::look(dir).context
}

/// What a front end offers for a model folder: {"thinks": it thinks before it answers, "efforts": how much it can be
/// told to ([]: nothing to choose), "tools": it calls functions, "ctx": the longest sequence, "lossy": its speed-ups,
/// "experts": it has routed experts, "modalities": what it takes besides text ([] | image, video), "tower": its
/// pictures have an encoder of their own, with a precision of its own, "guesses" (there where a layer of its own guesses the next tokens): how many of them at most (`spec`),
/// "drafters": the DFlash 2 drafters that fit it [{"name", "path", "guesses"}] (`spec_file`),
/// "kv_formats", "kv_places" (there where there is a choice): what keys and values are kept in (`kv.w`), and where (`kv`)}, or {"error": why korat-llm does not run it}. A GGUF file's weights stay as they are
/// unless a type is chosen: "w" the types it can be converted to on loading ([]: none), "a" the activations its own go with.
pub fn describe(dir: &Path) -> Value {
    let mut v = described(dir);
    // (they come and go without a change to the model's own files)
    if v.get("error").is_none() {
        let all = drafters(dir);
        if !all.is_empty() {
            v["drafters"] = all.iter().map(|p| json!({"name": p.file_name().unwrap_or_default().to_string_lossy(), "path": p, "guesses": block_guesses(dir, Some(p))})).collect();
        }
    }
    v
}

fn described(dir: &Path) -> Value {
    type Tried = Vec<(Vec<(String, String)>, Value)>;
    static KEPT: std::sync::Mutex<Tried> = std::sync::Mutex::new(Vec::new());
    let m = language::look(dir);
    if let Some(why) = language::missing().or_else(|| m.why_not()) {
        return json!({"error": why});
    }
    let kept = KEPT.lock().unwrap().iter().find(|k| k.0 == m.said.templates).map(|k| k.1.clone());
    let own = kept.unwrap_or_else(|| {
        // (a template that does not even compile is said when a chat asks for it)
        let t = m.said.template().unwrap_or_else(|e| { tracing::warn!("{}: {e:#}", dir.display()); None });
        let v = json!({"thinks": t.as_ref().is_some_and(|t| t.thinks != Thinks::No), "efforts": t.as_ref().map(Template::efforts).unwrap_or_default().iter().map(|e| e.name()).collect::<Vec<_>>(), "tools": t.as_ref().is_some_and(Template::takes_tools)});
        let mut kept = KEPT.lock().unwrap();
        kept.insert(0, (m.said.templates.clone(), v.clone()));
        kept.truncate(256);
        v
    });
    let can = &m.can;
    let mut v = json!({"ctx": m.context, "experts": can.experts, "lossy": can.lossy, "modalities": can.takes.names(), "tower": can.takes.tower});
    if let (Some(v), Value::Object(own)) = (v.as_object_mut(), own) {
        v.extend(own);
    }
    if can.guesses > 0 {
        v["guesses"] = json!(can.guesses);
    }
    if !can.kv.is_empty() {
        v["kv_formats"] = json!(can.kv);
    }
    if !can.kv_places.is_empty() {
        v["kv_places"] = json!(can.kv_places);
    }
    if let Some((w, a)) = &can.blocks {
        (v["w"], v["a"]) = (json!(w), json!(a));
    }
    v
}

/// korat-llm's options for a model folder: [`llm_args`], and the precision of the encoder of its pictures
/// ("vision.w", "vision.a") where it has one.
pub fn options(dir: &Path, precision: Option<&Value>, opts: Option<&Value>) -> Result<Vec<String>> {
    let can = can(dir);
    let whole = with_stored(&can, precision);
    let precision = whole.as_ref().or(precision);
    let mut args = llm_args(precision, opts, &can)?;
    // (elsewhere it is a setting of another model's)
    if !can.kv.is_empty() {
        args.extend(kv_args(precision, &can.kv)?);
    }
    // (a layer in a file of its own, named)
    let named = opts.and_then(|o| o["spec_file"].as_str()).filter(|f| !f.is_empty()).map(Path::new);
    let by = drafter(dir, named);
    args.extend(spec_args(if by.is_some() { block_guesses(dir, by.as_deref()) } else { can.guesses }, by.is_some(), opts)?);
    if can.takes.tower {
        if let Some(p) = stage(precision, "vision", None)? {
            args.extend(["--vision".to_owned(), p]);
        }
    }
    Ok(args)
}

/// Activations chosen without weights go with the weights the files have ("file/int8"): that type, said. None: nothing to say.
fn with_stored(can: &Can, precision: Option<&Value>) -> Option<Value> {
    if can.blocks.is_some() {
        return None;
    }
    let set = |p: &serde_json::Map<String, Value>, k: String| p.get(&k).and_then(Value::as_str).is_some_and(|s| !matches!(s, "" | "auto"));
    let mut p = precision?.as_object()?.clone();
    let open: Vec<&str> = ["dense", "experts", "head", "vision"].into_iter().filter(|s| set(&p, format!("{s}.a")) && !set(&p, format!("{s}.w"))).collect();
    if open.is_empty() {
        return None;
    }
    for s in open {
        if let Some(w) = &can.stored[usize::from(s == "vision")] {
            p.insert(format!("{s}.w"), json!(w));
        }
    }
    Some(Value::Object(p))
}

/// What a model's keys and values can be kept in, the default first: a NemoChonk's fp8, as its makers have it; those of Muse Glimmer's layers that see the whole context in bf16 or, as its makers
/// trained their INT4 and NVFP4 models, int4 or nvfp4; so can those of Qwen3.5, 3.6, 3.8 and Qwen3-Next, whose makers have no such form (Qwen4 reads a part of its context: a place, not a type).
/// Empty: bf16, no choice.
#[cfg(test)]
fn kv_formats(layers: &str) -> &'static [&'static str] {
    if layers.starts_with(llm_config::CHONK) {
        &["fp8", "bf16"]
    } else if layers == llm_config::MUSE || layers.starts_with("qwen3_5") || layers.starts_with("qwen3_next") {
        &["bf16", "int4", "nvfp4"]
    } else {
        &[]
    }
}

/// `precision` "kv.w" for the engine.
fn kv_args(precision: Option<&Value>, all: &[String]) -> Result<Vec<String>> {
    match precision.and_then(|p| p["kv.w"].as_str()).filter(|k| !k.is_empty() && *k != "auto") {
        None => Ok(Vec::new()),
        Some(k) if all.iter().any(|a| a == k) => Ok(vec!["--kv".to_owned(), k.to_owned()]),
        Some(k) => bail!("kv: keys and values in {k} are not supported ({})", all.join(", ")),
    }
}

/// What guesses a model's next tokens, and how many (`opts` "spec": off, mtp, mtp:1 .. mtp:`most`, and where a drafter may be there (`block`) dflash, dflash:1 .. dflash:`most`;
/// left out: the better of the two, as many as pay).
fn spec_args(most: u32, block: bool, opts: Option<&Value>) -> Result<Vec<String>> {
    let Some(s) = opts.and_then(|o| o["spec"].as_str()).filter(|s| !matches!(*s, "" | "auto")) else { return Ok(Vec::new()) };
    if most == 0 {
        // (a setting of another model's)
        return Ok(Vec::new());
    }
    let (by, n) = s.split_once(':').map_or((s, None), |(by, n)| (by, Some(n)));
    if s != "off" && !(matches!(by, "mtp") || block && by == "dflash") || n.is_some_and(|n| !n.parse::<u32>().is_ok_and(|n| (1..=most).contains(&n))) {
        bail!("spec {s}: off, mtp, mtp:1 to mtp:{most}{}", if block { format!(", dflash, dflash:1 to dflash:{most}") } else { String::new() });
    }
    Ok(vec!["--spec".to_owned(), s.to_owned()])
}

/// A stage's weights / activations as korat-llm's options have them (None: not chosen). `blocks`: a GGUF file's weights stay as they are
/// where no type is chosen, whatever the activations ("file"); the types they can become (none: they stay).
fn stage(precision: Option<&Value>, stage: &str, blocks: Option<&[String]>) -> Result<Option<String>> {
    let engine_type = |t: &str| -> Option<&'static str> {
        Some(match t {
            "bf16" => "bf16",
            "fp16" => "f16",
            "int8" => "i8",
            "fp8" => "fp8",
            "int4" => "i4",
            _ => return None,
        })
    };
    let p = precision.and_then(Value::as_object);
    let get = |part: &str| p.and_then(|o| o.get(&format!("{stage}.{part}"))).and_then(Value::as_str).filter(|s| !s.is_empty() && *s != "auto");
    let (w, a) = (get("w"), get("a"));
    if blocks.is_some_and(|b| w.is_none() || b.is_empty()) {
        return match (w, a) {
            (Some(w), _) => bail!("{stage}: weights of one or two bits stay as they are, not {w}"),
            (_, None) => Ok(None),
            (_, Some("bf16" | "fp16")) => Ok(Some("file/bf16".into())),
            (_, Some("int8")) => Ok(Some("file/i8".into())),
            (_, Some(a)) => bail!("{stage}: a GGUF file's weights / A {a} is not a pair korat-llm runs (bf16, int8)"),
        };
    }
    let Some(w) = w else {
        if let Some(a) = a {
            bail!("{stage}: activation {a} needs a weight type");
        }
        return Ok(None);
    };
    if FOURS.contains(&w) {
        // (as the file has them, [`with_stored`]: multiplied in their four bits. A vision encoder runs in 16 bits, and an NF4 file's head and experts)
        let either = stage == "dense" || matches!(stage, "head" | "experts") && w != "nf4";
        return match a {
            // (said, where the model runs otherwise by itself: [`as_made`])
            Some("bf16" | "fp16") if w == PACKED && either => Ok(Some("file/bf16".into())),
            None | Some("bf16" | "fp16") => Ok(None),
            Some("int8") if either => Ok(Some("file/i8".into())),
            Some(a) => bail!("{stage}: W {w} / A {a} is not a pair korat-llm runs (bf16{}; or choose a weight type)", if either { ", int8" } else { "" }),
        };
    }
    let wt = engine_type(w).ok_or_else(|| anyhow!("{stage}: unknown weight type {w}"))?;
    if stage == "experts" && wt == "f16" {
        bail!("experts: fp16 weights are not supported (bf16 int8 fp8 int4)");
    }
    let Some(a) = a else { return Ok(Some(wt.to_owned())) };
    let at = engine_type(a).ok_or_else(|| anyhow!("{stage}: unknown activation type {a}"))?;
    // (models/layers.cpp act_for: 16-bit weights run their own type, 8-bit weights 16-bit or their own, int4 any;
    // experts run 16-bit activations as bf16)
    let ok = match wt {
        "bf16" | "f16" => at == wt,
        "i8" | "fp8" => at == "bf16" || at == "f16" || at == wt,
        _ => true,
    } && !(stage == "experts" && at == "f16");
    if !ok {
        bail!("{stage}: W {w} / A {a} is not a pair korat-llm runs");
    }
    Ok(Some(format!("{wt}/{at}")))
}

/// korat-llm's options from a text generation node's settings: `precision` {"dense.w": "int8", "dense.a": "int8",
/// "experts.w": .., "experts.a": .., "head.w": .., "head.a": ..} (the app's type names: bf16 fp16 int8 fp8 int4; a
/// stage's A needs its W) and `opts` {"lossy": ["moe-bf16", "gdn-fp16", "gemm-split"], "decode_chunk": N,
/// "chunk": N, "slots": N, "spec": "off" | "mtp" | "mtp:K" | "dflash" | "dflash:K" (guesses at the next K tokens), "spec_file": the next-token layer's own file, or the drafter, "kv": "vram" | "ram" (Qwen4), "loras": [{"name", "path", "strength", "merged"}]}
/// (an adapter beside the model, at that strength where a request does not say; merged: part of it for good). Unset = korat-llm's default. The pairs korat-llm runs are checked here, so a bad choice
/// says why instead of the engine failing to load. What the model has not (routed experts, a [`speedups`] of layers it
/// does not have) is left out, so it neither reaches korat-llm nor starts it again.
pub fn llm_args(precision: Option<&Value>, opts: Option<&Value>, can: &Can) -> Result<Vec<String>> {
    let mut args = Vec::new();
    for name in ["dense", "experts", "head"].into_iter().filter(|s| *s != "experts" || can.experts) {
        if let Some(p) = stage(precision, name, can.blocks.as_ref().map(|b| &b.0[..]))? {
            args.extend([format!("--{name}"), p]);
        }
    }
    let o = opts.and_then(Value::as_object);
    if let Some(l) = o.and_then(|o| o.get("lossy")).and_then(Value::as_array) {
        let mut names: Vec<&str> = l.iter().filter_map(Value::as_str).collect();
        if let Some(bad) = names.iter().find(|n| !["moe-bf16", ROUNDING, GDN_FP16, GEMM_SPLIT].contains(n)) {
            bail!("unknown speed-up {bad}");
        }
        names.retain(|n| can.lossy.iter().any(|l| l == n));
        if !names.is_empty() {
            args.extend(["--lossy".to_owned(), names.join(",")]);
        }
    }
    for (key, flag, min, max) in [("decode_chunk", "--decode-chunk", 0.0, 65536.0), ("chunk", "--chunk", 256.0, 65536.0), ("slots", "--slots", 1.0, 256.0)] {
        if let Some(v) = o.and_then(|o| o.get(key)).and_then(Value::as_f64) {
            args.extend([flag.to_owned(), (v.clamp(min, max) as u32).to_string()]);
        }
    }
    if let Some(k) = o.and_then(|o| o.get("kv")).and_then(Value::as_str).filter(|k| !k.is_empty()) {
        if !matches!(k, "vram" | "ram") {
            bail!("kv {k}: vram or ram");
        }
        // (only where a step reads a part of its context)
        if !can.kv_places.is_empty() {
            args.extend(["--kv".to_owned(), k.to_owned()]);
        }
    }
    if let Some(f) = o.and_then(|o| o.get("spec_file")).and_then(Value::as_str).filter(|s| !s.is_empty()) {
        args.extend(["--spec-file".to_owned(), f.to_owned()]);
    }
    for l in o.and_then(|o| o.get("loras")).and_then(Value::as_array).into_iter().flatten() {
        let path = l["path"].as_str().filter(|p| !p.is_empty()).ok_or_else(|| anyhow!("loras: a path is wanted"))?;
        let x = l["strength"].as_f64().unwrap_or(1.0).clamp(-100.0, 100.0);
        if l["merged"] == true {
            if x != 0.0 {
                args.extend(["--lora".to_owned(), format!("{path}@{x}")]);
            }
            continue;
        }
        let name = l["name"].as_str().map(str::to_owned).unwrap_or_else(|| Path::new(path).file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default());
        if name.is_empty() || name.contains('=') {
            bail!("loras: {path}: a name without `=` is wanted");
        }
        args.extend(["--lora".to_owned(), format!("{name}={path}@{x}")]);
    }
    Ok(args)
}

/// The `loras` of these options, files or folders of the loras folder ([file, strength] or {"file", "strength", "merged"}), as korat-llm takes them: by a path, each with a name of its own.
/// And how strong those beside the model are: a request can say so (`lora`), where another strength is not worth loading the model again (`beside`).
pub fn with_adapters(dirs: &crate::models::ModelDirs, opts: Option<&Value>, beside: bool) -> Result<(Option<Value>, Vec<(String, f64)>)> {
    let Some(rows) = opts.and_then(|o| o["loras"].as_array()).filter(|l| !l.is_empty()) else { return Ok((opts.cloned(), Vec::new())) };
    let (mut out, mut said) = (Vec::new(), Vec::new());
    for l in rows {
        if l["path"].as_str().is_some_and(|p| !p.is_empty()) {
            out.push(l.clone());
            continue;
        }
        let file = l[0].as_str().or(l["file"].as_str()).unwrap_or("");
        let x = l[1].as_f64().or(l["strength"].as_f64()).unwrap_or(1.0);
        if file.is_empty() {
            continue;
        }
        let path = dirs.resolve("loras", file).ok_or_else(|| anyhow!("LoRA {file} is not in the model folders"))?;
        if l["merged"] == true {
            out.push(json!({"path": path, "strength": x, "merged": true}));
            continue;
        }
        let of = file.replace('=', "-");
        let name = std::iter::once(of.clone()).chain((2..).map(|k| format!("{of} {k}"))).find(|n| said.iter().all(|s: &(String, f64)| s.0 != *n)).unwrap_or_default();
        out.push(json!({"name": name, "path": path, "strength": if beside { 1.0 } else { x }}));
        said.push((name, x));
    }
    let mut o = opts.cloned().unwrap_or_default();
    o["loras"] = Value::Array(out);
    Ok((Some(o), said))
}

/// The names of the adapters korat-llm is started with.
pub fn adapters(args: &[String]) -> Vec<String> {
    args.windows(2).filter(|a| a[0] == "--lora").filter_map(|a| a[1].split_once('=')).map(|(n, _)| n.to_owned()).collect()
}

/// A model folder's chat format and tokenizer: a conversation's tokens, without the engine.
pub struct Words {
    tok: Tokenizer,
    /// The plugin's chat template, absent on base models.
    own: Option<Template>,
    /// the added tokens a text can be cut before: what stands on either side is tokenised the same apart
    cuts: Vec<String>,
    /// added tokens with one of those inside them: no place to cut
    covers: Vec<String>,
    /// how pictures and videos stand in its prompts (None: it takes text alone)
    pub sight: Option<Sight>,
    /// The token a plain text starts with.
    bos: Option<(String, u32)>,
    /// ... and a conversation's prompt that does not have it from its template (a GGUF file: llama.cpp puts it there)
    bos_first: bool,
    /// the tokens that end a reply
    pub ends: Vec<u32>,
    /// Sampling defaults for ordinary replies and for thinking.
    sampling: [Defaults; 2],
}

impl Words {
    /// By what a plugin says of a model. `tokenizer`: one from elsewhere.
    fn described(m: &language::Model, tokenizer: Option<PathBuf>) -> Result<Arc<Self>> {
        let of = || m.path.display().to_string();
        let tok = match tokenizer {
            Some(p) => crate::bpe::load(&p)?,
            None => m.said.tokenizer.load().with_context(of)?,
        };
        let own = m.said.template().with_context(of)?;
        let added = tok.get_added_tokens_decoder();
        // (runs of line breaks and spaces may be tokens of every length: a place inside one is none)
        let cuts = cuts(added.values());
        let covers = added.values().filter(|t| cuts.iter().any(|c| t.content.rfind(c.as_str()).is_some_and(|i| i > 0))).map(|t| t.content.clone()).collect();
        // (what the description names, and the token the template puts after a turn: configurations of before name only the end of a text)
        let mut ends: Vec<u32> = m.said.ends.iter().filter_map(|e| e.as_ref().map_or_else(|t| tok.token_to_id(t), |i| Some(*i))).collect();
        ends.extend(own.as_ref().and_then(|t| turn_end(added.iter(), t)));
        let mut seen = std::collections::HashSet::new();
        ends.retain(|e| seen.insert(*e));
        let puts = || tok.encode("", true).ok().and_then(|e| e.get_ids().first().copied());
        let (mut bos, mut bos_first) = (None, false);
        if let Some((t, added, first)) = &m.said.bos {
            bos = tok.token_to_id(t).filter(|id| added.unwrap_or_else(|| puts() == Some(*id))).map(|id| (t.clone(), id));
            bos_first = *first;
        }
        let sight = Sight::said(&m.sight, &tok);
        Ok(Arc::new(Self { own, cuts, covers, sight, bos, bos_first, ends, sampling: m.said.defaults, tok }))
    }

    fn of(model: &Path, tokenizer: Option<PathBuf>) -> Result<Arc<Self>> {
        Self::described(&*language::open(model)?, tokenizer)
    }

    #[cfg(test)]
    pub fn by_template(model: &Path) -> Result<Arc<Self>> {
        Self::of(model, None)
    }
    /// Read anew, whatever is kept.
    #[cfg(test)]
    pub fn of_now(model: &Path) -> Result<Arc<Self>> {
        Self::of(model, None)
    }

    /// A model folder's, read once (the last few kept) and again when its files change.
    pub fn cached(model: &Path) -> Result<Arc<Self>> {
        static KEPT: std::sync::Mutex<Vec<(Arc<language::Model>, Arc<Words>)>> = std::sync::Mutex::new(Vec::new());
        // (another look is the same one as long as its files are)
        let look = language::look(model);
        if let Some((_, w)) = KEPT.lock().unwrap().iter().find(|(m, _)| m.same_files(&look)) {
            return Ok(w.clone());
        }
        let w = Self::of(model, None)?;
        let mut kept = KEPT.lock().unwrap();
        kept.retain(|(m, _)| m.path != look.path);
        kept.insert(0, (look, w.clone()));
        kept.truncate(4);
        Ok(w)
    }

    /// The prompt in the model's chat format: (prompt, inside its thinking, cache marks). The marks are byte offsets
    /// at which the engine saves a prefix (prefix cache): the end of a leading system message (shared by every
    /// conversation that starts with it) and the start of the generation suffix. History turns are rendered without the
    /// `<think>` block the generation prompt opens with, so the next turn of a conversation diverges from this prompt
    /// exactly there. That mark costs the engine one more pass for the few suffix tokens, so it is only given to
    /// conversations that look multi-turn (a system message or an earlier assistant turn). Every mark is followed by
    /// a special token, so tokenising the pieces apart gives the tokens of the whole.
    pub fn render(&self, msgs: &[ChatMsg], o: &ChatOpts) -> Result<(String, bool, Vec<usize>)> {
        let bits = msgs.iter().flat_map(|m| &m.parts).filter_map(Bit::what);
        let takes = self.sight.as_ref().map(|s| s.takes).unwrap_or_default();
        for w in bits {
            takes.check(w)?;
        }
        let t = self.own.as_ref().ok_or_else(|| anyhow!("this model has no chat template (a base model: it goes on from a text, /v1/completions; a chat_template.jinja in its folder makes it chat)"))?;
        t.render(msgs, o, &|text, upto| self.cut(text, upto))
    }

    /// A conversation as korat-llm takes it: (tokens, the token counts at the cache marks, inside its thinking).
    /// `media`: its pictures and videos in their order ([`Sight::lay`]).
    pub fn prompt(&self, msgs: &[ChatMsg], o: &ChatOpts, media: &[Laid]) -> Result<(Vec<u32>, Vec<usize>, bool)> {
        let (mut text, mut thinking, mut marks) = self.render(msgs, o)?;
        if o.asked.budget.is_some() && self.marks().is_some() {
            // (only where the prompt begins the thinking can its tokens be told from an answer's: any message begins alike)
            text += atem::TO_SELF;
            thinking = true;
        }
        if let Some(s) = self.sight.as_ref().filter(|_| !media.is_empty()) {
            (text, marks) = s.write(&text, &marks, media)?;
            // (a template that says itself where a prompt is worth keeping says it in front of a token)
            if !self.own.as_ref().is_some_and(|t| t.keeps) {
                // (what a video begins with is plain text: no place to cut)
                marks = marks.into_iter().filter_map(|m| self.cut(&text, m)).filter(|m| *m > 0).collect();
                marks.dedup();
            }
        }
        let (mut ids, mut cache_at) = self.tokens(&text, &marks)?;
        if let Some((_, bos)) = self.bos.as_ref().filter(|(t, _)| self.bos_first && !text.starts_with(t.as_str())) {
            ids.insert(0, *bos);
            cache_at.iter_mut().for_each(|n| *n += 1);
        }
        Ok((ids, cache_at, thinking))
    }

    /// The last place at or before `upto` where a token starts that a text can be cut before.
    fn cut(&self, text: &str, upto: usize) -> Option<usize> {
        let mut first = [false; 256];
        self.cuts.iter().for_each(|c| first[c.as_bytes()[0] as usize] = true);
        let b = text.as_bytes();
        let inside = |i: usize| self.covers.iter().any(|c| (i.saturating_sub(c.len() - 1)..i).any(|j| b[j..].starts_with(c.as_bytes())));
        (0..=upto.min(b.len().saturating_sub(1))).rev().find(|i| first[b[*i] as usize] && self.cuts.iter().any(|c| b[*i..].starts_with(c.as_bytes())) && !inside(*i))
    }

    /// Splits a reply into its thinking and the rest (`opened`: the prompt ends inside the thinking).
    pub fn split(&self, opened: bool) -> ThinkSplit {
        match &self.own {
            Some(t) if t.messages => ThinkSplit::messages(opened),
            Some(t) => ThinkSplit::between(opened, t.tags),
            None => ThinkSplit::new(opened),
        }
    }

    /// The tokens its thinking begins and ends with, and what ends one that was told to end: Qwen's own words for it (the thinking budgets of its documentation), then the token.
    /// (Of one that writes messages: the token behind any message's head, and the one that ends any.)
    pub fn thinking_tokens(&self) -> Option<(u32, u32, Vec<u32>)> {
        let (open, close) = self.own.as_ref().map_or(("<think>", "</think>"), |t| if t.messages { (atem::MESSAGE, atem::EOM) } else { t.tags });
        let (a, b) = (self.tok.token_to_id(open)?, self.tok.token_to_id(close)?);
        let words = self.tok.encode("\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n", false).ok()?;
        Some((a, b, words.get_ids().iter().copied().chain([b]).collect()))
    }

    /// It thinks always and opens the thinking itself: a prompt ends in front of it.
    pub fn opens_thinking(&self) -> bool {
        self.own.as_ref().is_some_and(|t| t.thinks == Thinks::Always)
    }

    /// The tokens between the messages of its replies (None: it writes none).
    pub fn marks(&self) -> Option<crate::shape::Marks> {
        self.own.as_ref().filter(|t| t.messages)?;
        let id = |t: &str| self.tok.token_to_id(t);
        Some(crate::shape::Marks { start: id(atem::START)?, message: id(atem::MESSAGE)?, end: id(atem::EOM)? })
    }

    /// How it writes its calls, where shape.rs has a grammar for that (Muse Glimmer's: [`Words::marks`]).
    pub fn calls_way(&self) -> Option<crate::shape::Way> {
        use crate::{replies::Style, shape::Way};
        match self.own.as_ref()?.calls? {
            Style::Tags => Some(Way::Tags),
            Style::Hermes => Some(Way::Hermes),
            // (before `[ARGS]` was a token, calls were a list: no grammar)
            Style::Mistral => Some(Way::Names { calls: self.token_of("[TOOL_CALLS]")?, args: self.token_of("[ARGS]")? }),
            Style::Atem => None,
        }
    }

    /// The token a call begins with.
    pub fn call_token(&self) -> Option<u32> {
        match self.calls_way()? {
            crate::shape::Way::Names { calls, .. } => Some(calls),
            _ => self.token_of("<tool_call>"),
        }
    }

    pub fn token_of(&self, text: &str) -> Option<u32> {
        self.tok.token_to_id(text)
    }

    /// Every token as it stands in a text, by its number, and whether it is one that no text has (<|im_end|>).
    pub fn pieces(&self) -> Vec<(Vec<u8>, bool)> {
        let all = self.tok.get_vocab(true);
        let n = all.values().max().map_or(0, |m| *m as usize + 1);
        let mut v = vec![(Vec::new(), true); n];
        let bytes = all.contains_key("\u{120}") || !all.keys().take(4096).any(|k| k.contains('\u{2581}'));
        for (t, id) in all {
            let raw = |t: &str| t.strip_prefix("<0x").and_then(|h| u8::from_str_radix(h.strip_suffix('>')?, 16).ok()).map(|b| vec![b]);
            let b = if bytes { t.chars().map(byte_of).collect::<Option<Vec<u8>>>() } else { raw(&t) };
            v[id as usize] = (b.unwrap_or_else(|| t.replace('\u{2581}', " ").into_bytes()), false);
        }
        for (id, t) in self.tok.get_added_tokens_decoder() {
            v[id as usize] = (t.content.into_bytes(), t.special);
        }
        v
    }

    /// The same as the file korat-llm reads for its grammars (engine/src/llm/grammar.h `Vocab`).
    fn write_vocab(&self, to: &Path) -> Result<()> {
        let v = self.pieces();
        let mut out = Vec::with_capacity(v.len() * 12);
        out.extend((v.len() as u32).to_le_bytes());
        for (b, special) in &v {
            out.extend((b.len().min(u16::MAX as usize) as u16).to_le_bytes());
            out.push(u8::from(*special));
            out.extend(&b[..b.len().min(u16::MAX as usize)]);
        }
        std::fs::write(to, out).with_context(|| format!("{}", to.display()))
    }

    /// One token's text, as a list of probabilities shows it, and its bytes.
    pub fn token(&self, id: u32) -> (String, Vec<u8>) {
        let Some(t) = self.tok.id_to_token(id) else { return (String::new(), Vec::new()) };
        if self.tok.get_added_tokens_decoder().contains_key(&id) {
            return (t.clone(), t.into_bytes());
        }
        match t.chars().map(byte_of).collect::<Option<Vec<u8>>>().filter(|_| !t.contains('\u{2581}')) {
            Some(b) => (String::from_utf8_lossy(&b).into_owned(), b),
            None => {
                let s = t.replace('\u{2581}', " ");
                (s.clone(), s.into_bytes())
            }
        }
    }

    /// Reads the calls out of a reply, as this model writes them.
    pub fn reader(&self, tools: Arc<Vec<Tool>>) -> Box<dyn Calls> {
        match self.own.as_ref().and_then(|t| t.calls) {
            Some(style) => style.reader(tools),
            None => Box::new(CallSplit::new(tools)),
        }
    }

    /// The id of a new call, in the form the model's chat format takes back.
    pub fn call_id(&self) -> String {
        let id = uuid::Uuid::new_v4().simple().to_string();
        if self.own.as_ref().is_some_and(Template::short_ids) { id[..9].to_owned() } else { format!("call_{}", &id[..24]) }
    }

    /// The sampling of a request that does not say (`thinking`: the prompt ends inside the thinking).
    pub fn defaults(&self, thinking: bool) -> Defaults {
        self.sampling[usize::from(thinking)]
    }

    /// The prompt's tokens, cut at the marks: (ids, the token counts at the marks).
    pub fn tokens(&self, prompt: &str, marks: &[usize]) -> Result<(Vec<u32>, Vec<usize>)> {
        let mut ids: Vec<u32> = Vec::new();
        let mut cache_at = Vec::new();
        let mut from = 0usize;
        for end in marks.iter().copied().chain(std::iter::once(prompt.len())) {
            if end < from || end > prompt.len() {
                continue;
            }
            ids.extend_from_slice(self.tok.encode(&prompt[from..end], false).map_err(|e| anyhow!("{e}"))?.get_ids());
            if end < prompt.len() {
                cache_at.push(ids.len());
            }
            from = end;
        }
        Ok((ids, cache_at))
    }

    /// Generated tokens as text (the tokens that end a reply left out).
    pub fn decode(&self, ids: &[u32]) -> String {
        let ids: Vec<u32> = ids.iter().copied().filter(|t| !self.ends.contains(t)).collect();
        self.tok.decode(&ids, false).unwrap_or_default()
    }

    /// The same of tokens that go on from a text whose last token is `last`: a tokenizer may leave the space before a
    /// text's first word out, which is this one's.
    pub fn decode_after(&self, last: Option<u32>, ids: &[u32]) -> String {
        let Some(last) = last.filter(|l| !self.ends.contains(l)) else { return self.decode(ids) };
        let before = self.decode(&[last]);
        let whole = self.decode(&[&[last], ids].concat());
        whole.strip_prefix(&before).map(str::to_owned).unwrap_or_else(|| self.decode(ids))
    }

    /// Plain text's tokens (a completion's prompt), its bos_token before them where the model wants one (a chat
    /// template writes its own).
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let mut ids = self.tok.encode(text, false).map_err(|e| anyhow!("{e}"))?.get_ids().to_vec();
        if let Some((_, bos)) = self.bos.as_ref().filter(|(t, _)| !text.starts_with(t.as_str())) {
            ids.insert(0, *bos);
        }
        Ok(ids)
    }
}

/// The byte a letter of a byte-level vocabulary stands for (GPT-2's table: what can be printed is itself, the others follow from 256 on).
fn byte_of(c: char) -> Option<u8> {
    let shown = |b: u32| (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
    match c as u32 {
        b if shown(b) => Some(b as u8),
        x @ 256..=323 => (0..256u32).filter(|b| !shown(*b)).nth(x as usize - 256).map(|b| b as u8),
        _ => None,
    }
}

/// The added tokens a text can be cut before.
fn cuts<'a>(added: impl Iterator<Item = &'a tokenizers::AddedToken>) -> Vec<String> {
    added.filter(|t| !t.lstrip && !t.single_word && !t.normalized && !t.content.trim().is_empty()).map(|t| t.content.clone()).collect()
}

/// The token a template puts after a reply.
fn turn_end<'a>(added: impl Iterator<Item = (&'a u32, &'a tokenizers::AddedToken)>, t: &Template) -> Option<u32> {
    added.filter(|(_, a)| a.special && t.after.starts_with(&a.content)).max_by_key(|(_, a)| a.content.len()).map(|(id, _)| *id)
}

pub struct LlmEngine {
    words: Arc<Words>,
    stop_ids: Vec<u32>,
    /// the longest sequence it was started for
    pub ctx: u32,
    /// its adapters
    pub adapters: Vec<String>,
    to_engine: mpsc::UnboundedSender<String>,
    pending: Mutex<HashMap<String, mpsc::UnboundedSender<Value>>>,
    child: std::sync::Mutex<Option<tokio::process::Child>>,
    /// the process still runs
    alive: AtomicBool,
    /// [`stop`](Self::stop) was asked: its end is no failure
    stopping: AtomicBool,
    /// the file of the tokens' texts, once the engine was told of it (it is gone when the engine has read it)
    vocab: std::sync::Mutex<Option<PathBuf>>,
}

/// Sampling of one generation, as the engine takes it.
#[derive(Default)]
pub struct Sampling {
    pub max_tokens: u32,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub min_p: f32,
    pub presence_penalty: f32,
    pub repetition_penalty: f32,
    pub seed: Option<u64>,
    pub ignore_eos: bool,
    /// further tokens that end the answer
    pub stop_ids: Vec<u32>,
    /// further fields of the engine's (asked.rs)
    pub more: serde_json::Map<String, Value>,
    /// answers (0: one); the events of the second on are of `<id>-1`, `<id>-2` ..
    pub n: usize,
}

impl LlmEngine {
    /// Starts `program` (korat-llm) on `model` (a Hugging Face folder or a korat-llm store) with `args` (its options:
    /// --dense, --experts, --ctx, --slots, ...), as the image engine is started (kernel library, device), and
    /// waits for it to be ready. `quit_with_it`: when it ends unasked, this backend does too (`serve`, where it is all
    /// there is to serve; a supervisor restarts the backend); else the next use starts it again.
    pub async fn start(spec: &EngineSpec, program: &Path, model: &Path, tokenizer: Option<PathBuf>, args: &[String], quit_with_it: bool) -> Result<Arc<Self>> {
        let words = if tokenizer.is_some() { Words::of(model, tokenizer)? } else { Words::cached(model)? };
        let stop_ids = words.ends.clone();
        // (korat-llm's own default: 8192)
        let ctx = args.iter().rposition(|a| a == "--ctx").and_then(|i| args.get(i + 1)?.parse().ok()).unwrap_or(crate::engine::LLM_MIN_CTX);
        let mut cmd = crate::engine::command(spec, program)?;
        // (the file the prompts were made for)
        let said = language::look(model);
        let encoder = said.eyes.clone().map(|f| [std::ffi::OsString::from("--mmproj"), f.into()]);
        let config = (!args.iter().any(|a| a == "--config")).then(|| ["--config".to_owned(), said.for_engine(&|t| words.token_of(t))]);
        let own: Vec<String> = can(model).as_made.into_iter().filter(|o| !args.contains(&o[0])).flatten().collect();
        let mut child = cmd
            .arg(&said.path)
            .args(own)
            .args(args)
            .args(encoder.into_iter().flatten())
            .args(config.into_iter().flatten())
            .arg("serve")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .kill_on_drop(true)
            .spawn()
            .with_context(|| format!("cannot start {}", program.display()))?;
        #[cfg(windows)]
        if let Some(h) = child.raw_handle() {
            let _ = crate::win::end_with_this_process(h);
        }
        let mut stdin = child.stdin.take().unwrap();
        let (mut lines, mut buf) = (BufReader::new(child.stdout.take().unwrap()), Vec::new());
        let ready = match crate::engine::next_line(&mut lines, &mut buf).await {
            Some(l) => l,
            None => {
                let st = child.wait().await.map(|s| s.to_string()).unwrap_or_default();
                bail!("{} exited while loading {} ({st}; its log has why)", program.display(), model.display());
            }
        };
        tracing::info!("korat-llm: {ready}");
        let (to_engine, mut from_app) = mpsc::unbounded_channel::<String>();
        tokio::spawn(async move {
            while let Some(l) = from_app.recv().await {
                if stdin.write_all(format!("{l}\n").as_bytes()).await.is_err() {
                    break;
                }
            }
        });
        let me = Arc::new(Self {
            words,
            stop_ids,
            ctx,
            adapters: adapters(args),
            to_engine,
            pending: Mutex::new(HashMap::new()),
            child: std::sync::Mutex::new(Some(child)),
            alive: AtomicBool::new(true),
            stopping: AtomicBool::new(false),
            vocab: Default::default(),
        });
        let reader = me.clone();
        tokio::spawn(async move {
            // (a pass that fails says why once, then ends each request in it with "done": "error")
            let mut said = String::from("the language model engine failed");
            while let Some(l) = crate::engine::next_line(&mut lines, &mut buf).await {
                let Ok(mut v) = serde_json::from_str::<Value>(&l) else { continue };
                if v.get("vocab").is_some() {
                    if let Some(f) = reader.vocab.lock().unwrap().as_ref() {
                        let _ = std::fs::remove_file(f);
                    }
                    continue;
                }
                let Some(id) = v.get("id").and_then(|x| x.as_str()).map(str::to_owned) else {
                    if let Some(e) = v.get("error").and_then(Value::as_str) {
                        said = e.to_owned();
                    }
                    tracing::warn!("korat-llm: {l}");
                    continue;
                };
                if v["done"] == "error" {
                    v = json!({"id": id, "error": said});
                }
                let end = v.get("done").is_some() || v.get("error").is_some();
                let mut p = reader.pending.lock().await;
                if let Some(tx) = p.get(&id) {
                    let _ = tx.send(v);
                }
                if end {
                    p.remove(&id);
                }
            }
            // (the engine is gone: what waits for it ends, the generations with "went away")
            reader.alive.store(false, Ordering::SeqCst);
            reader.pending.lock().await.clear();
            let child = reader.child.lock().unwrap().take();
            if let Some(mut c) = child {
                let _ = c.wait().await;
            }
            if reader.stopping.load(Ordering::SeqCst) {
                return;
            }
            tracing::error!("korat-llm exited");
            if quit_with_it {
                // (nothing can be served any more; a supervisor restarts the backend)
                std::process::exit(1);
            }
        });
        Ok(me)
    }

    /// The process still runs.
    pub fn alive(&self) -> bool {
        self.alive.load(Ordering::SeqCst)
    }

    /// Ends the process (asked to quit, killed after a while), its GPU memory freed when this returns; generations
    /// under way end with "went away".
    pub async fn stop(&self) {
        self.stopping.store(true, Ordering::SeqCst);
        let _ = self.to_engine.send(json!({"op": "quit"}).to_string());
        let child = self.child.lock().unwrap().take();
        if let Some(mut c) = child {
            if tokio::time::timeout(std::time::Duration::from_secs(10), c.wait()).await.is_err() {
                let _ = c.kill().await;
            }
        }
        self.alive.store(false, Ordering::SeqCst);
    }

    /// The model's chat format and tokenizer.
    pub fn words(&self) -> &Arc<Words> {
        &self.words
    }

    /// Generated tokens as text (stop tokens left out).
    pub fn decode(&self, ids: &[u32]) -> String {
        self.words.decode(ids)
    }

    /// Starts a generation: its events ({"tokens": [...]}, then {"done": "stop" | "length", "cached_tokens"} or
    /// {"error"}) come on the receiver.
    /// `media`: the pictures and videos its placeholders stand for (their files are read before the first event).
    pub async fn generate(&self, id: &str, ids: &[u32], s: &Sampling, cache_at: &[usize], media: &[Laid]) -> mpsc::UnboundedReceiver<Value> {
        let (tx, rx) = mpsc::unbounded_channel::<Value>();
        let also: Vec<String> = (1..s.n).map(|k| format!("{id}-{k}")).collect();
        {
            let mut p = self.pending.lock().await;
            also.iter().for_each(|i| drop(p.insert(i.clone(), tx.clone())));
            p.insert(id.to_owned(), tx);
        }
        // (what is no number to JSON goes as null, which ends korat-llm; its lengths are ints)
        let f = |v: f32| v.clamp(-1e30, 1e30);
        let mut g = json!({"op": "generate", "id": id, "tokens": ids, "max_tokens": s.max_tokens.min(i32::MAX as u32), "temperature": f(s.temperature),
            "top_p": f(s.top_p), "top_k": s.top_k, "min_p": f(s.min_p), "presence_penalty": f(s.presence_penalty),
            "repetition_penalty": f(s.repetition_penalty), "stop": if s.ignore_eos { s.stop_ids.clone() } else { [&self.stop_ids[..], &s.stop_ids].concat() },
            "cache_at": cache_at});
        if let Some(seed) = s.seed {
            g["seed"] = json!(seed);
        }
        if !also.is_empty() {
            g["also"] = also.iter().enumerate().map(|(k, i)| s.seed.map_or_else(|| json!({"id": i}), |x| json!({"id": i, "seed": x.wrapping_add(k as u64 + 1)}))).collect();
        }
        if s.more.contains_key("grammar") {
            self.tell_vocab();
        }
        if let Some(o) = g.as_object_mut() {
            o.extend(s.more.clone());
        }
        if !media.is_empty() {
            g["media"] = media.iter().map(|m| m.entry.clone()).collect();
        }
        let _ = self.to_engine.send(g.to_string());
        rx
    }

    /// The tokens' texts to the engine, once: what it holds grammars against. (Its answer comes behind the request that needs them, which finds them: it reads its lines in order.)
    fn tell_vocab(&self) {
        let mut told = self.vocab.lock().unwrap();
        if told.is_some() {
            return;
        }
        let f = std::env::temp_dir().join(format!("korat-vocab-{}", uuid::Uuid::new_v4().simple()));
        match self.words.write_vocab(&f) {
            Ok(()) => {
                let _ = self.to_engine.send(json!({"op": "vocab", "file": f}).to_string());
                *told = Some(f);
            }
            Err(e) => tracing::error!("the tokens' texts for the engine: {e:#}"),
        }
    }

    pub fn cancel(&self, id: &str) {
        let _ = self.to_engine.send(json!({"op": "cancel", "id": id}).to_string());
    }
}

/// How much a model thinks before it answers: Qwen4's four efforts, and Muse Glimmer's medium (High where a model has
/// none). A model that only thinks or not (Qwen3.5) thinks at any but Off.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Effort {
    Off,
    Low,
    Medium,
    High,
    Xhigh,
}

impl Effort {
    /// What a model thinks at when nothing is said.
    pub const DEFAULT: Effort = Effort::High;

    /// Reads an effort as clients write it, leniently: any case, spacing or `-` / `_`, other APIs' names for the
    /// nearest of them (none, minimal, max, ...), the app's own words, true / false, and a number (0: off,
    /// any other: on). None: nothing said, or a word it does not know (the model's default).
    pub fn read(v: &Value) -> Option<Effort> {
        let on = |yes: bool| Some(if yes { Effort::DEFAULT } else { Effort::Off });
        match v {
            Value::Bool(b) => on(*b),
            Value::Number(n) => on(n.as_f64() != Some(0.0)),
            Value::String(s) => {
                let s: String = s.chars().filter(|c| !c.is_whitespace() && !matches!(c, '-' | '_')).flat_map(char::to_lowercase).collect();
                if let Ok(n) = s.parse::<f64>() {
                    return on(n != 0.0);
                }
                match s.as_str() {
                    "off" | "none" | "no" | "false" | "disable" | "disabled" | "关" | "无" => Some(Effort::Off),
                    "minimal" | "min" | "low" | "light" | "低" => Some(Effort::Low),
                    "medium" | "med" | "mid" | "normal" | "standard" | "中" => Some(Effort::Medium),
                    "high" | "on" | "yes" | "true" | "enable" | "enabled" | "高" | "开" => Some(Effort::High),
                    "xhigh" | "extrahigh" | "veryhigh" | "max" | "maximum" | "highest" | "ultra" | "极高" | "最高" => Some(Effort::Xhigh),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// As the chat formats have it.
    pub fn name(self) -> &'static str {
        match self {
            Effort::Off => "off",
            Effort::Low => "low",
            Effort::Medium => "medium",
            Effort::High => "high",
            Effort::Xhigh => "xhigh",
        }
    }
}

/// A conversation that is likely to be continued: it has a system message or an earlier assistant turn.
pub fn multi_turn(msgs: &[ChatMsg]) -> bool {
    msgs.iter().any(|m| matches!(m.role.as_str(), "system" | "developer" | "assistant"))
}

#[cfg(test)]
fn render(family: Family, msgs: &[ChatMsg], o: &ChatOpts) -> Result<(String, bool, Vec<usize>)> {
    let mut p = String::new();
    match family {
        Family::Qwen4 => {
            // (it knows no medium)
            let effort = o.effort.map(|e| if e == Effort::Medium { Effort::High } else { e }).unwrap_or(if o.thinking == Some(false) { Effort::Off } else { Effort::DEFAULT });
            p += &format!("<|im_start|>system\nReasoning effort is set to {}.", effort.name());
            if !o.tools.is_empty() {
                p += "\n\n";
                p += &crate::tools::system4(&o.tools);
            }
            p += "<|im_end|>\n";
            let mut marks = Vec::new();
            // (the functions and the system message are long and the same in every conversation with them)
            let mut leading = !o.tools.is_empty();
            let all = crate::tools::results_in_order(msgs);
            // (preserve_thinking: false: what it thought before the last question is left out)
            let drop = o.kwargs.iter().any(|(k, v)| k == "preserve_thinking" && *v == crate::tools::Json::Leaf(false.into()));
            let last = if drop { all.iter().rposition(|m| m.role == "user").unwrap_or(0) } else { 0 };
            for (i, m) in all.into_iter().enumerate() {
                let role = if m.role == "developer" { "system" } else { m.role.as_str() };
                if leading && role != "system" {
                    marks.push(p.len());
                    leading = false;
                }
                if role == "assistant" {
                    p += "<|im_start|>assistant\n<think>";
                    p += m.reasoning.as_deref().filter(|_| i >= last).unwrap_or("").trim();
                    p += "</think>";
                    p += m.text.trim();
                    p += &crate::tools::calls4(&m.calls);
                    p += "<|im_end|>\n";
                } else if role == "tool" {
                    p += &format!("<|im_start|>tool\n{}\n<|im_end|>\n", m.text);
                } else {
                    p += &format!("<|im_start|>{role}\n{}<|im_end|>\n", m.text);
                }
            }
            let gen = p.len() + "<|im_start|>assistant\n".len();
            p += "<|im_start|>assistant\n<think>";
            if effort == Effort::Off {
                p += "</think>";
            }
            if multi_turn(msgs) {
                marks.push(gen);
            }
            Ok((p, effort != Effort::Off, marks))
        }
        Family::Qwen35 => {
            let thinking = o.thinks();
            let mut marks = Vec::new();
            let turns = crate::tools::turns35(msgs, &o.tools);
            for (i, (role, text, _)) in turns.iter().enumerate() {
                p += &format!("<|im_start|>{role}\n{text}<|im_end|>\n");
                if i == 0 && role == "system" && turns.len() > 1 {
                    marks.push(p.len());
                }
            }
            p += "<|im_start|>assistant\n";
            if multi_turn(msgs) {
                marks.push(p.len());
            }
            p += if thinking { "<think>\n" } else { "<think>\n\n</think>\n\n" };
            Ok((p, thinking, marks))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What a kind of model's loader can say.
    fn of(kind: &str) -> Can {
        let own = |l: &[&str]| l.iter().map(|s| (*s).to_owned()).collect::<Vec<_>>();
        Can { experts: kind.contains("moe"), lossy: own(speedups(kind)), kv: own(kv_formats(kind)), kv_places: if kind.starts_with("qwen4") { own(&["vram", "ram"]) } else { vec![] }, ..Default::default() }
    }

    fn msg(role: &str, text: &str) -> ChatMsg {
        ChatMsg { role: role.into(), text: text.into(), ..Default::default() }
    }

    #[test]
    fn chat_formats() {
        let o = ChatOpts::default();
        let (p, thinking, marks) = render(Family::Qwen35, &[msg("system", "Be brief."), msg("user", "Hi")], &o).unwrap();
        assert!(thinking);
        assert_eq!(p, "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n");
        assert_eq!(marks, [p.find("<|im_start|>user").unwrap(), p.find("<think>").unwrap()]);
        let off = ChatOpts { thinking: Some(false), ..ChatOpts::default() };
        let (p, thinking, marks) = render(Family::Qwen35, &[msg("user", "Hi")], &off).unwrap();
        assert!(!thinking && marks.is_empty());
        assert!(p.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
        let (p, thinking, _) = render(Family::Qwen4, &[msg("user", "Hi")], &off).unwrap();
        assert!(!thinking && p.starts_with("<|im_start|>system\nReasoning effort is set to off.") && p.ends_with("<think></think>"));
        let low = ChatOpts { effort: Some(Effort::Low), ..ChatOpts::default() };
        let (p, thinking, _) = render(Family::Qwen4, &[msg("user", "Hi")], &low).unwrap();
        assert!(thinking && p.starts_with("<|im_start|>system\nReasoning effort is set to low.") && p.ends_with("<think>"));
        let medium = ChatOpts { effort: Some(Effort::Medium), ..ChatOpts::default() };
        assert!(render(Family::Qwen4, &[msg("user", "Hi")], &medium).unwrap().0.starts_with("<|im_start|>system\nReasoning effort is set to high."));
        let thought = ChatMsg { reasoning: Some("hm".into()), ..msg("assistant", "Yes") };
        let kept = |o: &ChatOpts| render(Family::Qwen4, &[msg("user", "Hi"), thought.clone(), msg("user", "Ok")], o).unwrap().0.contains("<think>hm</think>Yes");
        let not = ChatOpts { kwargs: vec![("preserve_thinking".into(), crate::tools::Json::Leaf(false.into()))], ..ChatOpts::default() };
        assert!(kept(&ChatOpts::default()) && !kept(&not));
        let (_, thinking, _) = render(Family::Qwen35, &[msg("user", "Hi")], &low).unwrap();
        assert!(thinking, "on or off only: on");
        let off = ChatOpts { effort: Some(Effort::Off), ..ChatOpts::default() };
        assert!(!render(Family::Qwen35, &[msg("user", "Hi")], &off).unwrap().1);
    }

    /// Functions, calls and results against the official chat templates (testdata/chat_tools.json: conversations
    /// rendered with Qwen3.5-9B's and Qwen4-35B-A3B's chat_template.jinja; Qwen3.6's gives the same here).
    #[test]
    fn functions_as_the_official_templates() {
        use crate::tools::Json;
        let cases: Json = serde_json::from_str(include_str!("../testdata/chat_tools.json")).unwrap();
        let Json::List(cases) = cases else { panic!("a list") };
        assert!(!cases.is_empty());
        for c in &cases {
            let body = format!("{{\"messages\": {}, \"tools\": {}}}", c.get("messages").unwrap().dump(), c.get("tools").unwrap().dump());
            let (msgs, tools) = crate::openai::chat_of(body.as_bytes()).unwrap_or_else(|_| panic!("{body}"));
            let o = ChatOpts { tools, ..Default::default() };
            for (family, key) in [(Family::Qwen35, "qwen35"), (Family::Qwen4, "qwen4")] {
                let (p, _, marks) = render(family, &msgs, &o).unwrap();
                assert_eq!(p, c.get(key).unwrap().str().unwrap());
                // (every mark is at the start of a special token, so the pieces tokenise as the whole)
                assert!(marks.iter().all(|m| p[*m..].starts_with("<|im_start|>") || p[*m..].starts_with("<think>")), "{marks:?}");
            }
        }
    }

    #[test]
    fn efforts_are_read_leniently() {
        let read = |v: Value| Effort::read(&v);
        for v in [json!("off"), json!("None"), json!(" OFF "), json!("关"), json!(false), json!("false"), json!(0), json!("0")] {
            assert_eq!(read(v.clone()), Some(Effort::Off), "{v}");
        }
        for v in [json!("low"), json!("Minimal"), json!("低")] {
            assert_eq!(read(v.clone()), Some(Effort::Low), "{v}");
        }
        for v in [json!("medium"), json!("Med"), json!("中")] {
            assert_eq!(read(v.clone()), Some(Effort::Medium), "{v}");
        }
        for v in [json!("high"), json!("HIGH"), json!("高"), json!(true), json!("on"), json!(1024)] {
            assert_eq!(read(v.clone()), Some(Effort::High), "{v}");
        }
        for v in [json!("xhigh"), json!("x-high"), json!("Extra High"), json!("max"), json!("极高")] {
            assert_eq!(read(v.clone()), Some(Effort::Xhigh), "{v}");
        }
        for v in [json!(null), json!(""), json!("auto"), json!("whatever"), json!({"a": 1})] {
            assert_eq!(read(v.clone()), None, "{v}");
        }
    }

    /// Token ids against transformers' own tokenizers, on model folders without their weights: KORAT_FOLDERS=<their
    /// folder>, KORAT_IDS=<file with what transformers gives>.
    #[test]
    #[ignore]
    fn ids_as_transformers() {
        use crate::tools::Json;
        let (root, want) = (PathBuf::from(std::env::var("KORAT_FOLDERS").unwrap()), std::env::var("KORAT_IDS").unwrap());
        let all: Json = serde_json::from_str(&std::fs::read_to_string(want).unwrap()).unwrap();
        let list = |j: Option<&Json>| if let Some(Json::List(l)) = j { l.clone() } else { vec![] };
        let ids = |j: Option<&Json>| list(j).iter().map(|v| v.dump().parse::<u32>().unwrap()).collect::<Vec<_>>();
        let mut wrong = Vec::new();
        let (mut seen, mut same, mut dated) = (0, 0, 0);
        for f in list(all.get("folders")) {
            let name = f.get("folder").unwrap().str().unwrap().to_owned();
            let w = match Words::of(&root.join(&name), None) {
                Ok(w) => w,
                Err(e) => {
                    println!("{name}: NOT TAKEN: {e:#}");
                    continue;
                }
            };
            // (transformers 5 makes a LlamaTokenizer anew from the vocabulary, not as the tokenizer.json has it)
            let skip = f.get("class").and_then(Json::str) == Some("LlamaTokenizer");
            let ends: Vec<String> = w.ends.iter().map(|e| format!("{e} {}", w.tok.id_to_token(*e).unwrap_or_default())).collect();
            println!("{name}: ends {ends:?}, bos {:?}, {}", w.bos, describe(&root.join(&name)));
            for c in list(f.get("cases")) {
                let (on, tools) = (c.get("on").unwrap().str().unwrap().to_owned(), c.get("tools") == Some(&Json::Leaf(true.into())));
                let body = format!("{{\"messages\": {}, \"tools\": {}}}", all.get("conversations").unwrap().get(&on).unwrap().dump(), if tools { all.get("tools").unwrap().dump() } else { "null".into() });
                let (msgs, tools) = crate::openai::chat_of(body.as_bytes()).unwrap_or_else(|_| panic!("{body}"));
                let kwargs = if let Some(Json::Map(m)) = c.get("kwargs") { m.clone() } else { vec![] };
                let o = ChatOpts { tools, kwargs, ..Default::default() };
                let (text, opened, marks) = match w.render(&msgs, &o) {
                    Ok(t) => t,
                    Err(e) => {
                        println!("  {on}: {e:#}");
                        continue;
                    }
                };
                seen += 1;
                let (got, at) = w.tokens(&text, &marks).unwrap();
                let whole = w.tok.encode(text.as_str(), false).unwrap().get_ids().to_vec();
                if skip {
                    continue;
                }
                if got != whole {
                    let n = got.iter().zip(&whole).take_while(|(a, b)| a == b).count();
                    wrong.push(format!("{name} {on}: cut at the marks {at:?}, from {n}: {:?}, whole {:?}", &got[n..got.len().min(n + 6)], &whole[n..whole.len().min(n + 6)]));
                }
                println!("  {on}{}: {} tokens, inside the thinking {opened}, cut at {at:?} before {:?}", if o.tools.is_empty() { "" } else { " with functions" }, got.len(), marks.iter().map(|m| text[*m..].chars().take(18).collect::<String>()).collect::<Vec<_>>());
                // (a template with the date in it: another day)
                if text != c.get("text").unwrap().str().unwrap() {
                    // (the date in it, and what template.rs's test knows of: transformers' own text then)
                    println!("  {on}: ANOTHER TEXT");
                    let got = w.tokens(c.get("text").unwrap().str().unwrap(), &[]).unwrap().0;
                    dated += usize::from(got == ids(c.get("ids")));
                } else {
                    same += usize::from(got == ids(c.get("ids")));
                    if got != ids(c.get("ids")) {
                        let want = ids(c.get("ids"));
                        let n = got.iter().zip(&want).take_while(|(a, b)| a == b).count();
                        wrong.push(format!("{name} {on}: from token {n}: {:?}, transformers {:?}", &got[n..got.len().min(n + 8)], &want[n.min(want.len())..want.len().min(n + 8)]));
                    }
                }
            }
            // (a text cut in two anywhere goes on as it was)
            let line = w.tok.encode("Once upon a time, 猫 said: \"it's\"  two spaces.\n\n Then", false).unwrap().get_ids().to_vec();
            let all_of = w.decode(&line);
            for k in 1..line.len() {
                let (a, b) = (w.decode(&line[..k]), w.decode_after(Some(line[k - 1]), &line[k..]));
                // (not inside a character: its bytes are tokens of their own)
                if !a.ends_with('\u{fffd}') && !w.decode(&[line[k - 1]]).contains('\u{fffd}') && format!("{a}{b}") != all_of {
                    wrong.push(format!("{name}: {a:?} + {b:?}"));
                }
            }
            let config: Value = serde_json::from_slice(&std::fs::read(root.join(&name).join("tokenizer_config.json")).unwrap()).unwrap();
            for p in list(f.get("plain")).into_iter().filter(|_| !skip) {
                let p = list(Some(&p));
                let (t, want) = (p[0].str().unwrap(), ids(p.get(1)));
                let got = w.encode(t).unwrap();
                // (a bos_token is not doubled; add_bos_token counts, which transformers 5 passes over for some)
                let bos = f.get("bos").and_then(|b| b.dump().parse::<u32>().ok());
                let twice = want.len() > 1 && want.first() == want.get(1) && want.first().copied() == bos;
                let more = config["add_bos_token"] == true && got.first().copied() == bos && got[1..] == want[..];
                if got != want && !(twice && got[..] == want[1..]) && !more {
                    wrong.push(format!("{name}, plain {t:?}: {got:?}, transformers {want:?}"));
                }
            }
        }
        println!("{seen} conversations, {same} with transformers' text and ids, {dated} with its ids for its text");
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    /// Every published model's own way of writing a turn (its chat template, its tokenizer) read back as a reply that
    /// comes token by token: the thinking, the text and the calls it was made of. KORAT_FOLDERS as above.
    #[test]
    #[ignore]
    fn replies_are_read_back() {
        use crate::replies::tests::whole;
        use crate::tools::Json;
        let root = PathBuf::from(std::env::var("KORAT_FOLDERS").unwrap());
        let tool = |s: &str| Tool::openai(serde_json::from_str::<Json>(s).unwrap()).unwrap();
        let tools = Arc::new(vec![
            tool(r#"{"name": "get_weather", "description": "d", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}, "near": {"type": "number"}, "now": {"type": "boolean"}, "deep": {"type": "object"}, "l": {"type": "array"}}}}"#),
            tool(r#"{"name": "now", "description": "d", "parameters": {"type": "object", "properties": {"zone": {"type": "string"}}}}"#),
        ]);
        let args = [r#"{"city": "São \"Paulo\" <b> & 猫\n  line 2", "days": 3, "near": 0.25, "now": true, "deep": {"b": [1, null, "x y"], "a": {"c": false}}, "l": ["p", 2]}"#, r#"{"zone": "UTC"}"#];
        let call = |i: usize| crate::tools::Call::openai(["a1B2c3D4e", "Zz9Yy8Xx7"][i], ["get_weather", "now"][i], args[i]);
        let turn = |text: &str, thought: Option<&str>, calls: Vec<crate::tools::Call>| ChatMsg { calls, reasoning: thought.map(str::to_owned), ..msg("assistant", text) };
        let (mut wrong, mut checked) = (Vec::new(), 0);
        let mut folders: Vec<_> = std::fs::read_dir(&root).unwrap().flatten().map(|e| e.path()).collect();
        folders.sort();
        for f in folders {
            let name = f.file_name().unwrap().to_string_lossy().into_owned();
            let Ok(w) = Words::of(&f, None) else { continue };
            let Some(t) = &w.own else { continue };
            let mut done = Vec::new();
            for (what, reply) in [
                ("a text", turn("One {line}.\n\nAnother <b>one</b>.", None, vec![])),
                ("a thought", turn("The answer.", Some("First this.\nThen that."), vec![])),
                ("a call", turn("", None, vec![call(1)])),
                ("two calls", turn("", None, vec![call(0), call(1)])),
                ("text and calls", turn("Let me look.", None, vec![call(0), call(1)])),
                ("all", turn("Let me look.", Some("I need the tool."), vec![call(0)])),
            ] {
                let with = !reply.calls.is_empty();
                if with && !t.takes_tools() {
                    continue;
                }
                for thinking in [None, Some(true)] {
                    let o = ChatOpts { tools: if with { tools.clone() } else { Default::default() }, thinking, ..Default::default() };
                    let ask = [msg("user", "Weather?")];
                    let (p, ..) = w.render(&ask, &o).unwrap();
                    // (some templates leave the last turn's thinking or text out: then it is not in what is read)
                    let Ok(past) = t.past(&[ask[0].clone(), reply.clone()], &o) else { continue };
                    let (a, b) = (w.tokens(&p, &[]).unwrap().0, w.tokens(&past, &[]).unwrap().0);
                    let mut n = a.iter().zip(&b).take_while(|(a, b)| a == b).count();
                    // (a prompt that opens the thinking, a turn without any: the model closes it at once)
                    let close = w.tok.encode(t.tags.1, false).unwrap().get_ids().to_vec();
                    let common = w.tok.decode(&b[..n], false).unwrap();
                    let opened = common.trim_end().ends_with(t.tags.0) || b[n..].starts_with(&close);
                    // (a turn in the middle of a tag of several tokens)
                    while n > 0 && !opened && w.tok.decode(&b[..n], false).unwrap().trim_end().ends_with(['<', '/']) {
                        n -= 1;
                    }
                    let upto = b[n..].iter().position(|i| w.ends.contains(i)).map_or(b.len(), |i| n + i);
                    let ids = &b[n..upto];
                    let past = w.tok.decode(&b[n..], false).unwrap();
                    let n = 0;
                    for step in [1, 2, 7, ids.len().max(1)] {
                        let (mut split, mut calls, mut thought, mut parts, mut at) = (w.split(opened), w.reader(o.tools.clone()), String::new(), Vec::new(), 0);
                        let mut take = |v: Vec<(usize, String)>, calls: &mut Box<dyn Calls>, parts: &mut Vec<_>| {
                            for (k, d) in v {
                                if k == 0 { thought += &d } else if k == crate::pe::CALLED { parts.extend(calls.called(&d)) } else if with { parts.extend(calls.push(&d)) } else { parts.push(crate::tools::Part::Text(d)) }
                            }
                        };
                        let mut toks = Vec::new();
                        for c in ids.chunks(step) {
                            toks.extend_from_slice(c);
                            let text = w.decode(&toks);
                            if !text.ends_with('\u{fffd}') && text.len() > at && text.is_char_boundary(at) {
                                let d = text[at..].to_owned();
                                at = text.len();
                                take(split.push(&d), &mut calls, &mut parts);
                            }
                        }
                        take(split.rest(), &mut calls, &mut parts);
                        if with {
                            parts.extend(calls.finish());
                        }
                        let (text, made) = whole(parts);
                        let want: Vec<Value> = reply.calls.iter().map(|c| json!([c.name, serde_json::from_str::<Value>(&c.json.dump()).unwrap()])).collect();
                        let got: Vec<Value> = made.iter().map(|(n, a)| json!([n, serde_json::from_str::<Value>(a).unwrap_or(json!(format!("NO JSON {a}")))])).collect();
                        let shown = past[n..].contains(reply.text.trim()) && !reply.text.is_empty();
                        let thought_shown = reply.reasoning.as_ref().is_some_and(|r| past[n..].contains(r.as_str()));
                        let fine = got == want && (!shown || text.trim() == reply.text.trim()) && (!thought_shown || thought.trim() == reply.reasoning.as_deref().unwrap_or("") || thought.contains(&reply.text));
                        if step == 1 && thinking.is_none() {
                            done.push(format!("{what}{}{}", if shown { "" } else { " (no text)" }, if thought_shown { " with its thinking" } else { "" }));
                        }
                        checked += 1;
                        if !fine {
                            wrong.push(format!("{name}, {what}, {thinking:?}, {step} at once:\n  of {:?}\n  thinking {thought:?}, text {text:?}, calls {got:?}", &past[n..]));
                            break;
                        }
                    }
                }
            }
            println!("{name}: {}", done.join(", "));
        }
        println!("{checked} replies read");
        assert!(wrong.is_empty(), "{} wrong\n{}", wrong.len(), wrong.join("\n"));
    }

    #[test]
    fn adapters_by_their_files() {
        let d = std::env::temp_dir().join(format!("korat-adapters-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        for f in ["story/adapter_model.safetensors", "tone.safetensors"] {
            let p = d.join("models/loras").join(f);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, b"").unwrap();
        }
        let dirs = crate::models::ModelDirs::under(&d);
        let o = json!({"spec": "off", "loras": [["story/adapter_model.safetensors", 0.8], {"file": "tone.safetensors", "strength": 0.5, "merged": true}, ["", 1.0]]});
        let (opts, said) = with_adapters(&dirs, Some(&o), true).unwrap();
        assert_eq!(said, [("story/adapter_model.safetensors".to_owned(), 0.8)]);
        let args = llm_args(None, opts.as_ref(), &of("qwen3_5")).unwrap();
        // (another strength of one beside the model starts nothing anew)
        assert!(args[1].starts_with("story/adapter_model.safetensors=") && args[1].ends_with("@1") && args[3].ends_with("tone.safetensors@0.5"), "{args:?}");
        assert_eq!(adapters(&args), ["story/adapter_model.safetensors"]);
        assert!(llm_args(None, with_adapters(&dirs, Some(&o), false).unwrap().0.as_ref(), &of("qwen3_5")).unwrap()[1].ends_with("@0.8"));
        assert!(with_adapters(&dirs, Some(&json!({"loras": [["gone.safetensors", 1]]})), true).is_err());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn engine_options() {
        assert!(llm_args(None, None, &of("qwen4_moe")).unwrap().is_empty());
        let p = json!({"dense.w": "int8", "dense.a": "int8", "experts.w": "int4", "experts.a": "fp8", "head.w": "fp8", "head.a": ""});
        let o = json!({"lossy": ["moe-bf16", "gdn-fp16"], "decode_chunk": 256, "slots": 16});
        assert_eq!(
            llm_args(Some(&p), Some(&o), &of("qwen4_moe")).unwrap(),
            ["--dense", "i8/i8", "--experts", "i4/fp8", "--head", "fp8", "--lossy", "moe-bf16,gdn-fp16", "--decode-chunk", "256", "--slots", "16"]
        );
        // (a dense model: no expert settings)
        assert_eq!(llm_args(Some(&p), Some(&o), &of("qwen3_5")).unwrap(), ["--dense", "i8/i8", "--head", "fp8", "--lossy", "gdn-fp16", "--decode-chunk", "256", "--slots", "16"]);
        for bad in [json!({"dense.a": "int8"}), json!({"dense.w": "int8", "dense.a": "fp8"}), json!({"experts.w": "fp16"}), json!({"experts.w": "int4", "experts.a": "fp16"}), json!({"head.w": "bf16", "head.a": "int8"}), json!({"dense.w": "q4"})] {
            assert!(llm_args(Some(&bad), None, &of("qwen4_moe")).is_err(), "{bad}");
        }
        assert!(llm_args(None, Some(&json!({"lossy": ["decode-gemm"]})), &of("qwen4_moe")).is_err());
        assert_eq!(llm_args(None, Some(&json!({"spec": "dflash:7", "spec_file": "/m/d"})), &of("qwen3_5")).unwrap(), ["--spec-file", "/m/d"]);
        assert_eq!(spec_args(7, true, Some(&json!({"spec": "dflash:7"}))).unwrap(), ["--spec", "dflash:7"]);
        assert!(spec_args(7, false, Some(&json!({"spec": "dflash"}))).is_err());
        assert!(spec_args(0, false, Some(&json!({"spec": "dflash"}))).unwrap().is_empty());
        for bad in ["dflash:8", "dflash:0", "dflash2", "mtp:"] {
            assert!(spec_args(7, true, Some(&json!({"spec": bad}))).is_err(), "{bad}");
        }
    }
}
