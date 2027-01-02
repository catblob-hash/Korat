//! Tokenisation, and the chat templates of the language models the image engine runs (prompt enhancers): Qwen3-VL's and Qwen3.5's.

use anyhow::{anyhow, bail, Result};
use std::path::Path;
use tokenizers::Tokenizer;

pub const IMAGE_PAD: &str = "<|image_pad|>";

pub struct Prompter {
    tok: Tokenizer,
    #[allow(dead_code)]
    pub image_pad_id: u32,
    pub stop_ids: Vec<u32>,
}

impl Prompter {
    pub fn load(path: &Path) -> Result<Self> {
        Self::chat(Tokenizer::from_file(path).map_err(|e| anyhow!("loading tokenizer {}: {e}", path.display()))?)
    }

    fn chat(tok: Tokenizer) -> Result<Self> {
        let id = |s: &str| tok.token_to_id(s).ok_or_else(|| anyhow!("token {s} missing from tokenizer"));
        let image_pad_id = id(IMAGE_PAD)?;
        let stop_ids = vec![id("<|im_end|>")?, id("<|endoftext|>")?];
        Ok(Self { tok, image_pad_id, stop_ids })
    }

    /// A plain tokenizer (no chat template).
    /// (or a vocab.json with its merges: bpe.rs)
    pub fn load_plain(path: &Path) -> Result<Self> {
        let tok = crate::bpe::load(path)?;
        Ok(Self { tok, image_pad_id: 0, stop_ids: vec![] })
    }

    pub fn from_tokenizer(tok: Tokenizer) -> Self {
        Self { tok, image_pad_id: 0, stop_ids: vec![] }
    }

    /// Whether a GGUF LLM's vocabulary (tokenizer.ggml.tokens, by id) is this tokenizer's: the same token at every id
    /// it has; ids past them may only be the "[PADn]" rows llama.cpp's converter adds up to the embedding's size.
    pub fn check_vocab(&self, tokens: &[String]) -> Result<()> {
        let n = self.tok.get_vocab_size(true);
        if tokens.len() < n {
            bail!("its vocabulary has {} tokens, the tokenizer {n}", tokens.len());
        }
        for (i, t) in tokens.iter().enumerate() {
            let mine = self.tok.id_to_token(i as u32);
            if !mine.as_ref().map_or(t.starts_with("[PAD"), |m| m == t) {
                bail!("token {i} is {t:?}, the tokenizer's {:?}", mine.unwrap_or_default());
            }
        }
        Ok(())
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let enc = self.tok.encode(text, false).map_err(|e| anyhow!("tokenize: {e}"))?;
        Ok(enc.get_ids().to_vec())
    }

    /// ... with words of several Chinese characters taken apart, a token a character (VoxCPM2: `mask_multichar_chinese_tokens`).
    pub fn encode_by_letter(&self, text: &str) -> Result<Vec<u32>> {
        let mut out = Vec::new();
        for id in self.encode(text)? {
            let word = self.tok.id_to_token(id).unwrap_or_default().replace('\u{2581}', "");
            if word.chars().count() >= 2 && word.chars().all(|c| ('\u{4e00}'..='\u{9fff}').contains(&c)) && self.tok.token_to_id(&word).is_some() {
                out.extend(word.chars().map(|c| self.tok.token_to_id(c.encode_utf8(&mut [0; 4])).unwrap_or(0)));
            } else {
                out.push(id);
            }
        }
        Ok(out)
    }

    /// The tokenizer as a tokenizer.json.
    pub fn json(&self) -> Result<String> {
        self.tok.to_string(false).map_err(|e| anyhow!("tokenizer: {e}"))
    }

    pub fn decode(&self, ids: &[u32], skip_special: bool) -> Result<String> {
        self.tok.decode(ids, skip_special).map_err(|e| anyhow!("detokenize: {e}"))
    }

    fn pads(n: usize) -> String {
        IMAGE_PAD.repeat(n)
    }

    /// Qwen3-VL chat template for the prompt enhancer: system, user (images first, then text), assistant.
    pub fn chat_tokens(&self, system: &str, user: &str, images: &[(u32, u32)], assistant_prefix: &str) -> Result<Vec<u32>> {
        let mut s = String::new();
        if !system.is_empty() {
            s.push_str(&format!("<|im_start|>system\n{system}<|im_end|>\n"));
        }
        s.push_str("<|im_start|>user\n");
        for (w, h) in images {
            s.push_str(&format!("<|vision_start|>{}<|vision_end|>", Self::pads(((w / 32) * (h / 32)) as usize)));
        }
        s.push_str(user);
        s.push_str("<|im_end|>\n<|im_start|>assistant\n");
        s.push_str(assistant_prefix);
        self.encode(&s)
    }

    /// The same chat template over a whole conversation (system / user / assistant turns, each user turn's pictures
    /// before its text, `images` giving their sizes in order), the assistant's turn opened with `assistant_prefix`.
    /// Earlier assistant turns go in without their thinking, as the Qwen templates render history.
    pub fn conversation_tokens(&self, turns: &[(String, String, usize)], images: &[(u32, u32)], assistant_prefix: &str) -> Result<Vec<u32>> {
        let mut s = String::new();
        let mut pics = images.iter();
        for (role, text, n_images) in turns {
            let role = if role == "developer" { "system" } else { role.as_str() };
            s.push_str(&format!("<|im_start|>{role}\n"));
            for _ in 0..*n_images {
                let (w, h) = pics.next().copied().ok_or_else(|| anyhow::anyhow!("more pictures named than given"))?;
                s.push_str(&format!("<|vision_start|>{}<|vision_end|>", Self::pads(((w / 32) * (h / 32)) as usize)));
            }
            s.push_str(text.trim());
            s.push_str("<|im_end|>\n");
        }
        s.push_str("<|im_start|>assistant\n");
        s.push_str(assistant_prefix);
        self.encode(&s)
    }
}
