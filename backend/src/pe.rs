//! Built-in prompt enhancement: the model set's [pe] model (Qwen3-VL / Qwen3.5 with lm_head, safetensors or GGUF) run
//! by the engine; generated ids are detokenised incrementally and streamed as text.

use crate::atem::Messages;
use crate::instance::PeModel;
use crate::engine::Engine;
use crate::images;
use korat_pictures::precision::StagePrec;
use crate::prompt::Prompter;
use anyhow::Result;
use image::RgbaImage;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::Arc;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct PeRequest {
    /// the user's request text
    pub prompt: String,
    /// reference images (base64 / data URLs), shown to the model first
    pub images: Vec<String>,
    pub system_prompt: String,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub min_p: f32,
    pub presence_penalty: f32,
    pub repetition_penalty: f32,
    pub max_tokens: u32,
    pub seed: Option<u64>,
    /// images are shrunk to about this many pixels
    pub image_area: u32,
    /// language model and vision tower {w, a}
    pub precision: PePrecision,
    pub stream: bool,
    /// Qwen3.5: think before answering (None: yes, as before); Qwen3-VL Instruct models do not think
    pub thinking: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct PePrecision {
    pub pe: StagePrec,
    pub vision: StagePrec,
}

impl Default for PePrecision {
    fn default() -> Self {
        Self { pe: StagePrec::new("int8", "bf16"), vision: StagePrec::default() }
    }
}

impl Default for PeRequest {
    fn default() -> Self {
        Self {
            prompt: String::new(),
            images: vec![],
            system_prompt: String::new(),
            temperature: 0.7,
            top_p: 0.8,
            top_k: 20,
            min_p: 0.0,
            presence_penalty: 0.0,
            repetition_penalty: 1.0,
            max_tokens: 1024,
            seed: None,
            image_area: 512 * 512,
            precision: PePrecision::default(),
            stream: false,
            thinking: None,
        }
    }
}

fn pe_image(img: &RgbaImage, area: u32) -> RgbaImage {
    let ratio = img.width() as f64 / img.height() as f64;
    let target = (area as f64).min(img.width() as f64 * img.height() as f64).max(64.0 * 64.0);
    let (w, h) = images::calc_dims(target, ratio);
    images::resize(img, w, h)
}

/// The engine's "pe" job: the model (safetensors, or GGUF with its vision projector in "mmproj" when one goes with
/// it), per-stage precision, chat tokens, images (raw RGBA files) and sampling parameters.
fn engine_cmd(pe: &PeModel, job_id: &str, s: &PeRequest, tokens: &[u32], images: Vec<Value>, stop_ids: &[u32]) -> Value {
    let mut cmd = json!({
        "cmd": "pe", "id": job_id, "model": pe.path,
        "precision": {"pe": s.precision.pe.json(), "vision": s.precision.vision.json()},
        "tokens": tokens, "images": images,
        "params": {
            "max_new_tokens": s.max_tokens, "temperature": s.temperature, "top_p": s.top_p, "top_k": s.top_k,
            "min_p": s.min_p, "presence_penalty": s.presence_penalty, "repetition_penalty": s.repetition_penalty,
            "seed": s.seed.unwrap_or_else(|| rand::random::<u32>() as u64), "stop_ids": stop_ids,
        }
    });
    if let Some(m) = &pe.mmproj {
        cmd["mmproj"] = json!(m);
    }
    cmd
}

/// What the assistant turn starts with: Qwen3.5's chat template opens the think block (thinking on) or puts an empty
/// one (thinking off); Qwen3-VL's has nothing.
pub fn assistant_prefix(pe: &PeModel, thinking: Option<bool>) -> &'static str {
    match (pe.qwen35, thinking) {
        (true, Some(false)) => "<think>\n\n</think>\n\n",
        (true, _) => "<think>\n",
        (false, _) => "",
    }
}

/// The sides of a generation: what it thinks, what it says, and (a model that writes messages, atem.rs) what it writes to a function; an empty piece of that is a call's end.
pub const THINKING: usize = 0;
pub const REPLY: usize = 1;
pub const CALLED: usize = 2;

/// What the thinking stands between, where a model does not have other tags.
const THINK: (&str, &str) = ("<think>", "</think>");

/// A generation split into its thinking and its reply as it streams: the text before `</think>` is the thinking
/// (when the prompt opened the think block, or the model opened one itself), the rest the reply. `push` gives what
/// is new on each side; a tail that may be the start of `</think>` waits for the next piece.
#[derive(Debug)]
pub struct ThinkSplit {
    /// what the thinking stands between
    tags: (&'static str, &'static str),
    text: String,
    /// the prompt opened the think block
    opened: bool,
    sent: [usize; 2],
    /// the model writes its replies in messages
    messages: Option<Messages>,
}

impl ThinkSplit {
    pub fn new(opened: bool) -> Self {
        Self::between(opened, THINK)
    }

    pub fn between(opened: bool, tags: (&'static str, &'static str)) -> Self {
        Self { tags, text: String::new(), opened, sent: [0; 2], messages: None }
    }

    /// Of a model that writes its replies in messages.
    pub fn messages(opened: bool) -> Self {
        Self { messages: Some(Messages::new(opened)), ..Self::new(opened) }
    }

    /// (thinking, reply) of the text so far; `partial`: hold back a tail that may become `</think>`.
    fn parts(&self, partial: bool) -> (&str, &str) {
        let t = self.text.as_str();
        // (the model may be about to open a think block itself)
        if partial && !self.opened && self.tags.0.starts_with(t.trim_start()) {
            return ("", "");
        }
        let (start, opened) = match t.trim_start().strip_prefix(self.tags.0) {
            Some(rest) if !self.opened => (t.len() - rest.len(), true),
            _ => (0, self.opened),
        };
        if !opened {
            return ("", t.trim_start());
        }
        let body = &t[start..];
        let end = self.tags.1;
        match body.find(end) {
            Some(i) => (&body[..i], body[i + end.len()..].trim_start()),
            None if partial => {
                let keep = (1..end.len()).rev().find(|k| body.ends_with(&end[..*k])).unwrap_or(0);
                (&body[..body.len() - keep], "")
            }
            None => (body, ""),
        }
    }

    /// Adds generated text: what is new on each side.
    pub fn push(&mut self, delta: &str) -> Vec<(usize, String)> {
        self.text.push_str(delta);
        if let Some(m) = &mut self.messages {
            return m.push(delta);
        }
        self.news(true)
    }

    fn news(&mut self, partial: bool) -> Vec<(usize, String)> {
        let (think, reply) = self.parts(partial);
        let (think, reply) = (think.trim_start().to_owned(), reply.to_owned());
        let mut out = Vec::new();
        for (k, part) in [think, reply].into_iter().enumerate() {
            if part.len() > self.sent[k] && part.is_char_boundary(self.sent[k]) {
                out.push((k, part[self.sent[k]..].to_owned()));
                self.sent[k] = part.len();
            }
        }
        out
    }

    /// What was still held back when the reply ended: the start of a tag that never came is text ("<" is an answer).
    pub fn rest(&mut self) -> Vec<(usize, String)> {
        match &mut self.messages {
            Some(m) => m.finish(),
            None => self.news(false),
        }
    }

    /// The thinking and the reply of the whole generation (its calls in the reply, as they were written).
    pub fn finish(&self) -> (String, String) {
        if self.messages.is_some() {
            let (mut m, mut out) = (Messages::new(self.opened), [String::new(), String::new()]);
            let all = m.push(&self.text);
            all.into_iter().chain(m.finish()).for_each(|(side, t)| out[side.min(REPLY)] += &t);
            return (out[THINKING].trim().to_owned(), out[REPLY].trim().to_owned());
        }
        let (think, reply) = self.parts(false);
        (think.trim().to_owned(), reply.trim().to_owned())
    }
}

/// Pictures for the model: each shrunk to about `area` pixels and written as a raw RGBA file the engine job names;
/// the job's image entries and their sizes (in the order the prompt's vision placeholders take them).
pub fn prepare_images(scratch: &std::path::Path, imgs: &[RgbaImage], area: u32) -> Result<(Vec<Value>, Vec<(u32, u32)>)> {
    let mut sizes = Vec::new();
    let mut files = Vec::new();
    for (i, im) in imgs.iter().enumerate() {
        let r = pe_image(im, area);
        let p = scratch.join(format!("pe_{i}.rgba"));
        images::write_raw(&p, &r)?;
        files.push(json!({"path": p, "w": r.width(), "h": r.height()}));
        sizes.push((r.width(), r.height()));
    }
    Ok((files, sizes))
}

/// What a generation came to.
pub struct Generated {
    pub text: String,
    /// tokens generated (the end-of-turn token included)
    pub tokens: usize,
    pub timings: Value,
}

/// Generates from `tokens` (a whole prompt, its pictures in `files`) with the sampling of `s`; the text streams to
/// `on_text` as it is decoded.
#[allow(clippy::too_many_arguments)]
pub async fn generate<F>(engine: &Arc<Engine>, prompter: &Prompter, pe: &PeModel, job_id: &str, s: &PeRequest, tokens: &[u32], files: Vec<Value>, mut on_text: F) -> Result<Generated>
where
    F: FnMut(&str),
{
    s.precision.pe.check("PE")?;
    s.precision.vision.check("PE vision")?;
    let cmd = engine_cmd(pe, job_id, s, tokens, files, &prompter.stop_ids);
    let mut ids: Vec<u32> = Vec::new();
    let mut text = String::new();
    let mut err: Option<anyhow::Error> = None;
    let done = engine
        .run(cmd, |ev| {
            if ev["event"] == "tokens" {
                if let Some(a) = ev["ids"].as_array() {
                    ids.extend(a.iter().filter_map(|v| v.as_u64()).map(|v| v as u32));
                    match prompter.decode(&ids, true) {
                        Ok(t) => {
                            // only emit complete characters (decode may end in a partial UTF-8 sequence)
                            let clean = t.trim_end_matches('\u{FFFD}');
                            if clean.len() > text.len() && clean.starts_with(&text) {
                                on_text(&clean[text.len()..]);
                                text = clean.to_string();
                            } else if !clean.starts_with(&text) {
                                text = clean.to_string();
                            }
                        }
                        Err(e) => err = Some(e),
                    }
                }
            }
        })
        .await?;
    if let Some(e) = err {
        return Err(e);
    }
    let full = prompter.decode(&ids, true)?;
    if full.len() > text.len() && full.starts_with(&text) {
        on_text(&full[text.len()..]);
    }
    Ok(Generated { text: full, tokens: ids.len(), timings: done["timings"].clone() })
}

/// A prompt enhancement: the request's system prompt, prompt and pictures in the model's chat template.
#[allow(clippy::too_many_arguments)]
pub async fn run_builtin<F>(
    engine: &Arc<Engine>,
    prompter: &Prompter,
    pe: &PeModel,
    job_id: &str,
    scratch: PathBuf,
    s: &PeRequest,
    imgs: &[RgbaImage],
    on_text: F,
) -> Result<(String, Value)>
where
    F: FnMut(&str),
{
    let (files, sizes) = prepare_images(&scratch, imgs, s.image_area)?;
    let tokens = prompter.chat_tokens(&s.system_prompt, &s.prompt, &sizes, assistant_prefix(pe, s.thinking))?;
    let g = generate(engine, prompter, pe, job_id, s, &tokens, files, on_text).await?;
    Ok((g.text, g.timings))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn streamed(opened: bool, pieces: &[&str]) -> (String, String, String, String) {
        let mut s = ThinkSplit::new(opened);
        let mut got = [String::new(), String::new()];
        for p in pieces {
            for (k, d) in s.push(p) {
                got[k].push_str(&d);
            }
        }
        let (t, r) = s.finish();
        let [a, b] = got;
        (a, b, t, r)
    }

    #[test]
    fn thinking_and_reply_split_as_they_stream() {
        // the end tag split over pieces never shows in the thinking
        let (a, b, t, r) = streamed(true, &["Let me", " think.\n</th", "ink>\n\nThe ", "answer."]);
        assert_eq!((a.as_str(), b.as_str()), ("Let me think.\n", "The answer."));
        assert_eq!((t.as_str(), r.as_str()), ("Let me think.", "The answer."));
        // thinking off: everything is the reply
        let (a, b, t, r) = streamed(false, &["Hi", " there"]);
        assert_eq!((a.as_str(), b.as_str(), t.as_str(), r.as_str()), ("", "Hi there", "", "Hi there"));
        // a model that opens the think block itself
        let (_, b, t, r) = streamed(false, &["<think>\nhm", "</think>", "ok"]);
        assert_eq!((b.as_str(), t.as_str(), r.as_str()), ("ok", "hm", "ok"));
        // cut off while thinking: all of it is thinking
        let (_, _, t, r) = streamed(true, &["still going </thi"]);
        assert_eq!((t.as_str(), r.as_str()), ("still going </thi", ""));
        // what was held back as the start of a tag comes at the end
        let all = |opened: bool, text: &str| {
            let mut s = ThinkSplit::new(opened);
            let mut l = s.push(text);
            l.extend(s.rest());
            assert!(s.rest().is_empty());
            l.into_iter().fold([String::new(), String::new()], |mut a, (k, d)| { a[k] += &d; a })
        };
        assert_eq!(all(false, "<"), ["", "<"]);
        assert_eq!(all(false, "<thin"), ["", "<thin"]);
        assert_eq!(all(true, "a </thi"), ["a </thi", ""]);
        assert_eq!(all(true, "a</think>b <"), ["a", "b <"]);
        assert_eq!(all(false, "<think>"), ["", ""]);
    }

    #[test]
    fn job_names_the_mmproj_of_a_gguf() {
        let s = PeRequest { seed: Some(7), ..PeRequest::default() };
        let mut pe = PeModel { path: "/m/llm/q.gguf".into(), qwen35: true, gguf: true, mmproj: Some("/m/llm/mmproj.gguf".into()), vision: true };
        let c = engine_cmd(&pe, "pe-1", &s, &[1, 2], vec![], &[248046, 248044]);
        assert_eq!((c["cmd"].as_str(), c["model"].as_str(), c["mmproj"].as_str()), (Some("pe"), Some("/m/llm/q.gguf"), Some("/m/llm/mmproj.gguf")));
        assert_eq!(c["params"]["stop_ids"], json!([248046, 248044]));
        assert_eq!(c["tokens"], json!([1, 2]));
        // no mmproj (safetensors, or a GGUF without one): the job is as before
        pe.mmproj = None;
        let c = engine_cmd(&pe, "pe-1", &s, &[1, 2], vec![], &[248046, 248044]);
        assert!(c.get("mmproj").is_none());
        let keys: Vec<&String> = c.as_object().unwrap().keys().collect();
        assert_eq!(keys.len(), 7, "{keys:?}");
    }
}
