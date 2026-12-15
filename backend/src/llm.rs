//! The LLM engine (`korat-llm <model> serve`, continuous batching over a paged KV cache, see
//! engine/src/llm/README.md) as a child process: JSON lines over its stdin / stdout. Tokenisation (the model's
//! tokenizer.json), the Qwen3.5 / Qwen4 chat formats and the prefix-cache marks live here; the engine batches the
//! requests and samples. openai.rs serves it as OpenAI / Anthropic chat (`korat-serve serve <folder>`); an instance
//! starts one for a text generation node on a model folder (engine.rs: it and the image engine take turns on the
//! GPU).

use crate::engine::EngineSpec;
use crate::openai::{ChatMsg, ChatOpts};
use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tokenizers::Tokenizer;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::sync::{mpsc, Mutex};

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Family {
    Qwen35,
    Qwen4,
}

/// The architectures korat-llm runs (config.json `model_type`).
pub const MODEL_TYPES: &[&str] = &["qwen3_5", "qwen3_5_moe", "qwen4_moe"];

/// The `model_type` of a model folder (a Hugging Face folder or a korat-llm store: its config.json), when korat-llm
/// runs it.
pub fn model_type(dir: &Path) -> Option<String> {
    let cfg: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).ok()?).ok()?;
    let mt = cfg.get("model_type")?.as_str()?.to_owned();
    MODEL_TYPES.contains(&mt.as_str()).then_some(mt)
}

/// korat-llm's options from a text generation node's settings: `precision` {"dense.w": "int8", "dense.a": "int8",
/// "experts.w": .., "experts.a": .., "head.w": .., "head.a": ..} (the app's type names: bf16 fp16 int8 fp8 int4; a
/// stage's A needs its W) and `opts` {"lossy": ["moe-bf16", "gdn-fp16"], "decode_chunk": N,
/// "chunk": N, "slots": N}. Unset = korat-llm's default. The pairs korat-llm runs are checked here, so a bad choice
/// says why instead of the engine failing to load. `moe`: the model has routed experts (else their settings are left
/// out, so they neither reach korat-llm nor start it again).
pub fn llm_args(precision: Option<&Value>, opts: Option<&Value>, moe: bool) -> Result<Vec<String>> {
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
    let mut args = Vec::new();
    let p = precision.and_then(Value::as_object);
    for stage in ["dense", "experts", "head"] {
        if stage == "experts" && !moe {
            continue;
        }
        let get = |part: &str| p.and_then(|o| o.get(&format!("{stage}.{part}"))).and_then(Value::as_str).filter(|s| !s.is_empty() && *s != "auto");
        let (w, a) = (get("w"), get("a"));
        let Some(w) = w else {
            if let Some(a) = a {
                bail!("{stage}: activation {a} needs a weight type");
            }
            continue;
        };
        let wt = engine_type(w).ok_or_else(|| anyhow!("{stage}: unknown weight type {w}"))?;
        if stage == "experts" && wt == "f16" {
            bail!("experts: fp16 weights are not supported (bf16 int8 fp8 int4)");
        }
        let Some(a) = a else {
            args.extend([format!("--{stage}"), wt.to_owned()]);
            continue;
        };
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
        args.extend([format!("--{stage}"), format!("{wt}/{at}")]);
    }
    let o = opts.and_then(Value::as_object);
    if let Some(l) = o.and_then(|o| o.get("lossy")).and_then(Value::as_array) {
        let mut names: Vec<&str> = l.iter().filter_map(Value::as_str).collect();
        if let Some(bad) = names.iter().find(|n| !["moe-bf16", "gdn-fp16"].contains(n)) {
            bail!("unknown speed-up {bad}");
        }
        names.retain(|n| moe || *n != "moe-bf16");
        if !names.is_empty() {
            args.extend(["--lossy".to_owned(), names.join(",")]);
        }
    }
    for (key, flag, min, max) in [("decode_chunk", "--decode-chunk", 0.0, 65536.0), ("chunk", "--chunk", 256.0, 65536.0), ("slots", "--slots", 1.0, 256.0)] {
        if let Some(v) = o.and_then(|o| o.get(key)).and_then(Value::as_f64) {
            args.extend([flag.to_owned(), (v.clamp(min, max) as u32).to_string()]);
        }
    }
    Ok(args)
}

pub struct LlmEngine {
    tok: Tokenizer,
    pub family: Family,
    stop_ids: Vec<u32>,
    to_engine: mpsc::UnboundedSender<String>,
    pending: Mutex<HashMap<String, mpsc::UnboundedSender<Value>>>,
    child: std::sync::Mutex<Option<tokio::process::Child>>,
    /// the process still runs
    alive: AtomicBool,
    /// [`stop`](Self::stop) was asked: its end is no failure
    stopping: AtomicBool,
}

/// Sampling of one generation, as the engine takes it.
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
}

impl LlmEngine {
    /// Starts `program` (korat-llm) on `model` (a Hugging Face folder or a korat-llm store) with `args` (its options:
    /// --dense, --experts, --ctx, --slots, ...), as the image engine is started (GPU module libraries, device), and
    /// waits for it to be ready. `quit_with_it`: when it ends unasked, this backend does too (`serve`, where it is all
    /// there is to serve; a supervisor restarts the backend); else the next use starts it again.
    pub async fn start(spec: &EngineSpec, program: &Path, model: &Path, tokenizer: Option<PathBuf>, args: &[String], quit_with_it: bool) -> Result<Arc<Self>> {
        let tok_path = tokenizer.unwrap_or_else(|| {
            let c = model.join("tokenizer-compat/tokenizer.json");
            if c.exists() { c } else { model.join("tokenizer.json") }
        });
        let tok = Tokenizer::from_file(&tok_path).map_err(|e| anyhow!("{}: {e}", tok_path.display()))?;
        let mt = model_type(model).ok_or_else(|| anyhow!("{}: not a model folder korat-llm runs (config.json model_type one of {})", model.display(), MODEL_TYPES.join(", ")))?;
        let family = if mt.starts_with("qwen4") { Family::Qwen4 } else { Family::Qwen35 };
        let stop_ids: Vec<u32> = ["<|im_end|>", "<|endoftext|>"].iter().filter_map(|s| tok.token_to_id(s)).collect();
        let mut cmd = crate::engine::command(spec, program)?;
        let mut child = cmd
            .arg(model)
            .args(args)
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
        let mut lines = BufReader::new(child.stdout.take().unwrap()).lines();
        let ready = match lines.next_line().await? {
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
            tok,
            family,
            stop_ids,
            to_engine,
            pending: Mutex::new(HashMap::new()),
            child: std::sync::Mutex::new(Some(child)),
            alive: AtomicBool::new(true),
            stopping: AtomicBool::new(false),
        });
        let reader = me.clone();
        tokio::spawn(async move {
            while let Ok(Some(l)) = lines.next_line().await {
                let Ok(v) = serde_json::from_str::<Value>(&l) else { continue };
                let Some(id) = v.get("id").and_then(|x| x.as_str()).map(str::to_owned) else {
                    tracing::warn!("korat-llm: {l}");
                    continue;
                };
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

    /// The prompt in the model's chat format: (prompt, thinking on, cache marks). The marks are byte offsets at which
    /// the engine saves a prefix (prefix cache): the end of a leading system message (shared by every conversation
    /// that starts with it) and the start of the generation suffix. History turns are rendered without the `<think>`
    /// block the generation prompt opens with, so the next turn of a conversation diverges from this prompt exactly
    /// there. That mark costs the engine one more pass for the few suffix tokens, so it is only given to
    /// conversations that look multi-turn (a system message or an earlier assistant turn). Every mark is followed by
    /// a special token, so tokenising the pieces apart gives the tokens of the whole.
    pub fn render(&self, msgs: &[ChatMsg], o: &ChatOpts) -> Result<(String, bool, Vec<usize>)> {
        render(self.family, msgs, o)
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

    /// Plain text's tokens (a completion's prompt).
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        Ok(self.tok.encode(text, false).map_err(|e| anyhow!("{e}"))?.get_ids().to_vec())
    }

    /// Generated tokens as text (stop tokens left out).
    pub fn decode(&self, ids: &[u32]) -> String {
        let ids: Vec<u32> = ids.iter().copied().filter(|t| !self.stop_ids.contains(t)).collect();
        self.tok.decode(&ids, false).unwrap_or_default()
    }

    /// Starts a generation: its events ({"tokens": [...]}, then {"done": "stop" | "length", "cached_tokens"} or
    /// {"error"}) come on the receiver.
    pub async fn generate(&self, id: &str, ids: &[u32], s: &Sampling, cache_at: &[usize]) -> mpsc::UnboundedReceiver<Value> {
        let (tx, rx) = mpsc::unbounded_channel::<Value>();
        self.pending.lock().await.insert(id.to_owned(), tx);
        let mut g = json!({"op": "generate", "id": id, "tokens": ids, "max_tokens": s.max_tokens, "temperature": s.temperature,
            "top_p": s.top_p, "top_k": s.top_k, "min_p": s.min_p, "presence_penalty": s.presence_penalty,
            "repetition_penalty": s.repetition_penalty, "stop": if s.ignore_eos { Vec::new() } else { self.stop_ids.clone() },
            "cache_at": cache_at});
        if let Some(seed) = s.seed {
            g["seed"] = json!(seed);
        }
        let _ = self.to_engine.send(g.to_string());
        rx
    }

    pub fn cancel(&self, id: &str) {
        let _ = self.to_engine.send(json!({"op": "cancel", "id": id}).to_string());
    }
}

/// A conversation that is likely to be continued: it has a system message or an earlier assistant turn.
fn multi_turn(msgs: &[ChatMsg]) -> bool {
    msgs.iter().any(|m| matches!(m.role.as_str(), "system" | "developer" | "assistant"))
}

fn render(family: Family, msgs: &[ChatMsg], o: &ChatOpts) -> Result<(String, bool, Vec<usize>)> {
    if msgs.iter().any(|m| !m.images.is_empty()) {
        bail!("this model does not take pictures");
    }
    let mut p = String::new();
    match family {
        Family::Qwen4 => {
            let effort = match (o.effort.as_deref(), o.thinking) {
                (Some(e), _) => e.to_owned(),
                (None, Some(false)) => "off".into(),
                _ => "high".into(),
            };
            if !["xhigh", "high", "low", "off"].contains(&effort.as_str()) {
                bail!("reasoning_effort must be xhigh, high, low or off");
            }
            p += &format!("<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n");
            for m in msgs {
                let role = if m.role == "developer" { "system" } else { m.role.as_str() };
                if role == "assistant" {
                    p += "<|im_start|>assistant\n<think>";
                    p += m.reasoning.as_deref().unwrap_or("").trim();
                    p += "</think>";
                    p += m.text.trim();
                    p += "<|im_end|>\n";
                } else {
                    p += &format!("<|im_start|>{role}\n{}<|im_end|>\n", m.text);
                }
            }
            let gen = p.len() + "<|im_start|>assistant\n".len();
            p += "<|im_start|>assistant\n<think>";
            if effort == "off" {
                p += "</think>";
            }
            let marks = if multi_turn(msgs) { vec![gen] } else { Vec::new() };
            Ok((p, effort != "off", marks))
        }
        Family::Qwen35 => {
            let thinking = o.thinking.unwrap_or(true) && o.effort.as_deref() != Some("off");
            let mut marks = Vec::new();
            for (i, m) in msgs.iter().enumerate() {
                let role = if m.role == "developer" { "system" } else { m.role.as_str() };
                if role == "assistant" {
                    p += "<|im_start|>assistant\n";
                    p += m.text.trim();
                    p += "<|im_end|>\n";
                } else {
                    p += &format!("<|im_start|>{role}\n{}<|im_end|>\n", m.text);
                }
                if i == 0 && role == "system" && msgs.len() > 1 {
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

    fn msg(role: &str, text: &str) -> ChatMsg {
        ChatMsg { role: role.into(), text: text.into(), reasoning: None, images: Vec::new() }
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
        let bad = ChatOpts { effort: Some("medium".into()), ..ChatOpts::default() };
        assert!(render(Family::Qwen4, &[msg("user", "Hi")], &bad).is_err());
    }

    #[test]
    fn engine_options() {
        assert!(llm_args(None, None, true).unwrap().is_empty());
        let p = json!({"dense.w": "int8", "dense.a": "int8", "experts.w": "int4", "experts.a": "fp8", "head.w": "fp8", "head.a": ""});
        let o = json!({"lossy": ["moe-bf16", "gdn-fp16"], "decode_chunk": 256, "slots": 16});
        assert_eq!(
            llm_args(Some(&p), Some(&o), true).unwrap(),
            ["--dense", "i8/i8", "--experts", "i4/fp8", "--head", "fp8", "--lossy", "moe-bf16,gdn-fp16", "--decode-chunk", "256", "--slots", "16"]
        );
        // (a dense model: no expert settings)
        assert_eq!(llm_args(Some(&p), Some(&o), false).unwrap(), ["--dense", "i8/i8", "--head", "fp8", "--lossy", "gdn-fp16", "--decode-chunk", "256", "--slots", "16"]);
        for bad in [json!({"dense.a": "int8"}), json!({"dense.w": "int8", "dense.a": "fp8"}), json!({"experts.w": "fp16"}), json!({"experts.w": "int4", "experts.a": "fp16"}), json!({"head.w": "bf16", "head.a": "int8"}), json!({"dense.w": "q4"})] {
            assert!(llm_args(Some(&bad), None, true).is_err(), "{bad}");
        }
        assert!(llm_args(None, Some(&json!({"lossy": ["decode-gemm"]})), true).is_err());
    }
}
