//! What a language model folder's own files say of it before korat-llm is started: the longest sequence it takes, whether it
//! has experts, what ends a reply, the sampling it is meant to run at. Everything else is the engine's to read and to refuse
//! (engine/src/llm/config.cpp).

use serde_json::Value;
use std::path::Path;

/// A model folder's config.json: the text model's part of it, and the whole.
pub struct Config {
    top: Value,
}

fn json(p: &Path) -> Option<Value> {
    serde_json::from_slice(&std::fs::read(p).ok()?).ok()
}

/// NemoChonk Nano 95B (engine/src/llm/config_chonk.cpp): Mistral's own files, params.json and consolidated.safetensors, no config.json.
pub const CHONK: &str = "nemochonk";

/// Muse Glimmer 30B, 1.5 and the first one.
pub const MUSE: &str = "muse_glimmer";

/// Mistral's params.json in the words of a config.json, where it is one korat-llm runs in that form (None: another model's;
/// their Hugging Face folders have a config.json).
pub(crate) fn params(p: &Value) -> Option<Value> {
    if !(p["hybrid_layer_pattern"].is_string() && p["gdp"].is_object()) {
        return None;
    }
    let vision = &p["vision_encoder"];
    let mut c = serde_json::json!({
        "model_type": CHONK, "hidden_size": p["dim"], "num_hidden_layers": p["n_layers"], "vocab_size": p["vocab_size"], "max_position_embeddings": p["max_position_embeddings"],
        "num_experts": p["moe"]["num_experts"], "num_experts_per_tok": p["moe"]["num_experts_per_tok"], "num_nextn_predict_layers": p["mtp"]["n_layers"], "eos_token_id": 2,
    });
    if vision.is_object() {
        c["vision_config"] = vision.clone();
        c["image_token_id"] = vision["image_token_id"].clone();
    }
    Some(c)
}

/// The names a folder's weights go by: transformers', Mistral's own.
const WEIGHTS: [&str; 2] = ["model.safetensors", "consolidated.safetensors"];

impl Config {
    /// Of a folder, of a GGUF file by its metadata (gguf_lm.rs), of weights that have no configuration by their names and shapes (bare_lm.rs).
    pub fn read(dir: &Path) -> Option<Self> {
        if crate::packed::is_file(dir) {
            if let Some(f) = crate::gguf_lm::file(dir) {
                return crate::gguf_lm::config_of(&f).map(|top| Self { top });
            }
            return Self::bare(dir);
        }
        let own = json(&dir.join("config.json")).or_else(|| params(&json(&dir.join("params.json"))?)).map(|top| Self { top });
        if crate::bare_lm::only_holds(dir) {
            return None;
        }
        // (one that says another kind of model, or half of what there is: the weights know)
        if own.as_ref().is_some_and(|c| crate::llm::MODEL_TYPES.contains(&c.model_type())) { own } else { Self::bare(dir).or(own) }
    }

    fn bare(model: &Path) -> Option<Self> {
        crate::bare_lm::known(model).map(|b| Self { top: b.config.clone() })
    }

    /// One that is not a file's.
    pub fn of(top: Value) -> Self {
        Self { top }
    }

    /// config.json's model_type.
    pub fn model_type(&self) -> &str {
        self.top["model_type"].as_str().unwrap_or("")
    }

    /// It has layers of routed experts.
    pub fn experts(&self) -> bool {
        self.int("num_experts").unwrap_or(0) > 0
    }

    /// The whole file.
    pub fn top(&self) -> &Value {
        &self.top
    }

    fn text(&self) -> &Value {
        self.top.get("text_config").unwrap_or(&self.top)
    }

    /// A value of the text model's part (null as if it were not there).
    fn get(&self, k: &str) -> Option<&Value> {
        self.text().get(k).filter(|v| !v.is_null())
    }

    fn int(&self, k: &str) -> Option<u64> {
        self.get(k).and_then(|v| v.as_u64().or_else(|| v.as_f64().filter(|f| *f >= 0.0).map(|f| f as u64)))
    }

    /// The longest sequence the model takes, in tokens: max_position_embeddings.
    pub fn longest(&self) -> Option<u32> {
        self.int("max_position_embeddings").map(|n| n.clamp(64, 1 << 24) as u32)
    }
}

/// The names of a folder's tensors (None: its files are not there or cannot be read).
pub fn names(dir: &Path) -> Option<std::collections::HashSet<String>> {
    if crate::packed::is_file(dir) {
        return crate::bare_lm::known(dir).map(|b| b.names.clone());
    }
    if let Some(index) = index(dir) {
        return Some(index["weight_map"].as_object()?.keys().cloned().collect());
    }
    crate::models::header_keys(&crate::bare_lm::weights_in(dir)?).map(|n| n.into_iter().collect())
}

/// The list of a folder's files, where its weights are in several.
fn index(dir: &Path) -> Option<Value> {
    WEIGHTS.iter().find_map(|w| json(&dir.join(format!("{w}.index.json"))))
}

/// Why korat-llm does not run a NemoChonk's folder as its makers publish it: files that are not there. None: nothing against it that can be seen from here, or another
/// model's folder, which is the engine's to judge.
pub fn refused(dir: &Path) -> Option<String> {
    if crate::gguf_lm::drafter_folder(dir) {
        return Some("a block drafter (DFlash): guesses for a language model (`spec_file`), not a model by itself".into());
    }
    if crate::bare_lm::known(dir).is_some() {
        return crate::bare_lm::refused(dir);
    }
    Config::read(dir).filter(|c| c.model_type() == CHONK)?;
    if crate::bpe::file(dir).is_none() {
        return Some("it has no tekken.json (its tokenizer, beside params.json)".into());
    }
    if let Some(index) = index(dir) {
        return index["weight_map"].as_object()?.values().filter_map(Value::as_str).find(|f| !crate::packed::is_file(dir.join(f))).map(|f| format!("{f} is missing (an unfinished download?)"));
    }
    (!WEIGHTS.iter().any(|w| crate::packed::is_file(dir.join(w)))).then(|| "it has no consolidated.safetensors (or consolidated.safetensors.index.json with its files)".into())
}

/// The tokens that end a reply: generation_config.json's eos_token_id (one or a list) and config.json's, as vLLM takes
/// them (the tokenizer's own and the template's end of a turn: llm.rs).
pub fn ends(dir: &Path) -> Vec<u32> {
    let mut out: Vec<u32> = Vec::new();
    let generation = json(&crate::bare_lm::beside(dir, "generation_config.json"));
    let config = Config::read(dir);
    let all = [generation.as_ref().map(|g| &g["eos_token_id"]), config.as_ref().map(|c| &c.text()["eos_token_id"]), config.as_ref().map(|c| &c.top["eos_token_id"])];
    for v in all.into_iter().flatten() {
        let ids: Vec<u32> = match v {
            Value::Array(a) => a.iter().filter_map(Value::as_u64).map(|x| x as u32).collect(),
            v => v.as_u64().map(|x| x as u32).into_iter().collect(),
        };
        for id in ids {
            if !out.contains(&id) {
                out.push(id);
            }
        }
    }
    out
}

use crate::language::Defaults;

impl Defaults {
    /// generation_config.json's values, else vLLM's own (vllm/config/model.py `get_diff_sampling_param`, the
    /// `_DEFAULT_SAMPLING_PARAMS` of its chat requests).
    pub fn of(dir: &Path) -> Self {
        let g = json(&crate::bare_lm::beside(dir, "generation_config.json")).unwrap_or(Value::Null);
        Self::from(&g, Config::read(dir).as_ref().map_or("", |c| c.model_type()))
    }

    /// ... `g`: that file (null: there is none), of a model of this type.
    pub fn from(g: &Value, model_type: &str) -> Self {
        let f = |k: &str, or: f32| g[k].as_f64().map(|x| x as f32).unwrap_or(or);
        // (Muse Glimmer's model card, and its generation_config.json: for its weights alone)
        let muse = model_type == MUSE;
        Self {
            max_tokens: g["max_new_tokens"].as_u64().map(|x| x.min(u32::MAX as u64) as u32),
            temperature: f("temperature", 1.0),
            top_p: f("top_p", if muse { 0.95 } else { 1.0 }),
            // (-1, vLLM's word for all)
            top_k: g["top_k"].as_i64().unwrap_or(if muse { 64 } else { 0 }).max(0) as i32,
            // (NemoChonk's model card; its files say nothing)
            min_p: f("min_p", if model_type == CHONK { 0.005 } else { 0.0 }),
            presence_penalty: f("presence_penalty", 0.0),
            repetition_penalty: f("repetition_penalty", 1.0),
        }
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use serde_json::json;

    fn of(v: Value) -> Config {
        Config { top: v }
    }

    /// (published config.json files: Qwen3.5-9B's, Qwen3-Next-80B-A3B's)
    #[test]
    fn lengths_and_experts() {
        let c = of(json!({"model_type": "qwen3_5", "text_config": {"model_type": "qwen3_5_text", "max_position_embeddings": 262144}}));
        assert_eq!((c.model_type(), c.longest(), c.experts()), ("qwen3_5", Some(262144), false));
        let c = of(json!({"model_type": "qwen3_next", "max_position_embeddings": 262144, "num_experts": 512}));
        assert_eq!((c.model_type(), c.longest(), c.experts()), ("qwen3_next", Some(262144), true));
        assert_eq!(of(json!({"model_type": "qwen4_moe"})).longest(), None);
    }

    #[test]
    fn ends_and_defaults() {
        let d = std::env::temp_dir().join(format!("korat-llm-ends-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("config.json"), json!({"model_type": "qwen3_next", "eos_token_id": 128009}).to_string()).unwrap();
        assert_eq!(ends(&d), [128009]);
        assert_eq!(Defaults::of(&d), Defaults { max_tokens: None, temperature: 1.0, top_p: 1.0, top_k: 0, min_p: 0.0, presence_penalty: 0.0, repetition_penalty: 1.0 });
        std::fs::write(d.join("generation_config.json"), json!({"do_sample": true, "eos_token_id": [128001, 128008, 128009], "repetition_penalty": 1.05, "temperature": 0.7, "top_p": 0.8, "top_k": 20}).to_string()).unwrap();
        assert_eq!(ends(&d), [128001, 128008, 128009]);
        assert_eq!(Defaults::of(&d), Defaults { max_tokens: None, temperature: 0.7, top_p: 0.8, top_k: 20, min_p: 0.0, presence_penalty: 0.0, repetition_penalty: 1.05 });
        let _ = std::fs::remove_dir_all(&d);
    }
}
