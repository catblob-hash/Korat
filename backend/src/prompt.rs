//! Tokenisation and the official Qwen-Image 2.1 / Qwen3-VL chat templates.

use anyhow::{anyhow, bail, Result};
use std::path::Path;
use tokenizers::Tokenizer;

pub const IMAGE_PAD: &str = "<|image_pad|>";
/// The text-encoder system turn of QwenImage21Pipeline (dropped from the hidden states).
pub const TE_SYSTEM: &str = "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n";

/// Krea 2 text template (krea-ai/krea-2 encoder.py; diffusers Krea2Pipeline)
pub const KREA_PREFIX: &str = "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, \
spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n";
pub const KREA_SUFFIX: &str = "<|im_end|>\n<|im_start|>assistant\n";
pub const KREA_DROP: usize = 34;

pub struct Prompter {
    tok: Tokenizer,
    #[allow(dead_code)]
    pub image_pad_id: u32,
    pub stop_ids: Vec<u32>,
    te_drop: usize,
}

impl Prompter {
    pub fn load(path: &Path) -> Result<Self> {
        let tok = Tokenizer::from_file(path).map_err(|e| anyhow!("loading tokenizer {}: {e}", path.display()))?;
        let id = |s: &str| tok.token_to_id(s).ok_or_else(|| anyhow!("token {s} missing from tokenizer"));
        let image_pad_id = id(IMAGE_PAD)?;
        let stop_ids = vec![id("<|im_end|>")?, id("<|endoftext|>")?];
        let mut p = Self { tok, image_pad_id, stop_ids, te_drop: 0 };
        p.te_drop = p.encode(TE_SYSTEM)?.len();
        Ok(p)
    }

    /// A plain tokenizer (no chat template: Vidu S3's T5Gemma, whose captions are tokenized raw, without BOS / EOS).
    pub fn load_plain(path: &Path) -> Result<Self> {
        let tok = Tokenizer::from_file(path).map_err(|e| anyhow!("loading tokenizer {}: {e}", path.display()))?;
        Ok(Self { tok, image_pad_id: 0, stop_ids: vec![], te_drop: 0 })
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

    pub fn decode(&self, ids: &[u32], skip_special: bool) -> Result<String> {
        self.tok.decode(ids, skip_special).map_err(|e| anyhow!("detokenize: {e}"))
    }

    fn pads(n: usize) -> String {
        IMAGE_PAD.repeat(n)
    }

    /// Text-encoder tokens exactly as QwenImage21Pipeline builds them (raw template, not the chat template):
    /// system turn, then `<imageN><|vision_start|>pads<|vision_end|>` blocks, then the prompt.
    /// `images` are the (width, height) of each condition image as fed to the vision tower.
    pub fn te_tokens(&self, prompt: &str, images: &[(u32, u32)]) -> Result<(Vec<u32>, usize)> {
        let prompt = if prompt.is_empty() { " " } else { prompt };
        let mut user = String::new();
        for (i, (w, h)) in images.iter().enumerate() {
            if i > 0 {
                user.push(' ');
            }
            user.push_str(&format!(
                "<image{}><|vision_start|>{}<|vision_end|>",
                i + 1,
                Self::pads(((w / 32) * (h / 32)) as usize)
            ));
        }
        let text = format!("{TE_SYSTEM}<|im_start|>user\n{user}{prompt}<|im_end|>\n<|im_start|>assistant\n");
        Ok((self.encode(&text)?, self.te_drop))
    }

    /// MOSS-Image text-encoder tokens (Qwen3.5 tokenizer): the chat template with thinking on and no system turn,
    /// `<|im_start|>user\n{content}<|im_end|>\n<|im_start|>assistant\n<think>\n`, content trimmed. Text-encoder
    /// images (ai-toolkit edit LoRAs) come first as `Picture N: <|vision_start|>pads<|vision_end|>`; `images` are
    /// their (width, height), multiples of 32. Text-only prompts are cut at 4096 tokens like the official pipeline.
    pub fn moss_tokens(&self, prompt: &str, images: &[(u32, u32)]) -> Result<Vec<u32>> {
        let mut content = String::new();
        for (i, (w, h)) in images.iter().enumerate() {
            content.push_str(&format!("Picture {}: <|vision_start|>{}<|vision_end|>", i + 1, Self::pads(((w / 32) * (h / 32)) as usize)));
        }
        content.push_str(prompt);
        let text = format!("<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n", content.trim());
        let mut ids = self.encode(&text)?;
        if images.is_empty() && ids.len() > 4096 {
            ids.truncate(4096);
        }
        Ok(ids)
    }

    /// Krea 2 text-encoder tokens (Qwen3-VL tokenizer), the official layout without its padding:
    /// `[system prefix | prompt | <|im_end|>\n<|im_start|>assistant\n]`. The prefix (34 tokens) is dropped from the
    /// hidden states; prefix + prompt are cut at 541 tokens (max_sequence_length 512 with the 5 suffix tokens).
    pub fn krea_tokens(&self, prompt: &str) -> Result<(Vec<u32>, usize)> {
        let mut ids = self.encode(&format!("{KREA_PREFIX}{prompt}"))?;
        ids.truncate(512 + KREA_DROP - 5);
        ids.extend(self.encode(KREA_SUFFIX)?);
        Ok((ids, KREA_DROP))
    }

    /// Ideogram 4.6 text-encoder tokens (Qwen3-VL tokenizer, pipeline_ideogram4_6.py `_tokenize`):
    /// `<|im_start|>user\n{prompt}<|im_end|>\n`, plus `<|im_start|>assistant\n` when there are no reference images;
    /// at most 2048 tokens (official max_text_tokens: longer prompts are refused).
    pub fn ideogram_tokens(&self, prompt: &str, has_refs: bool) -> Result<Vec<u32>> {
        let mut text = format!("<|im_start|>user\n{prompt}<|im_end|>\n");
        if !has_refs {
            text.push_str("<|im_start|>assistant\n");
        }
        let ids = self.encode(&text)?;
        if ids.len() > 2048 {
            bail!("the prompt has {} tokens, Ideogram 4.6 takes at most 2048", ids.len());
        }
        Ok(ids)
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
