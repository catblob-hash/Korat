//! Per-stage precision: the weight storage and activation type of every pipeline stage, chosen per request and run
//! as given by the engine (see `parse_stage` in engine/src/pipeline/engine_util.h).

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

const TYPES: &[&str] = &["auto", "bf16", "fp16", "int8", "fp8", "int4"];

/// One stage. `w`: storage of the stage's 16-bit checkpoint weights, converted at load ("auto" follows `a`);
/// quantised checkpoints always keep their format. `a`: GEMM activation type ("auto" = the type the weights are
/// stored in, i.e. the checkpoint's own WxAx). Values: auto | bf16 | fp16 | int8 | fp8 | int4.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct StagePrec {
    pub w: String,
    pub a: String,
}

impl Default for StagePrec {
    fn default() -> Self {
        Self::new("auto", "auto")
    }
}

impl StagePrec {
    pub fn new(w: &str, a: &str) -> Self {
        Self { w: w.into(), a: a.into() }
    }
    pub fn check(&self, what: &str) -> Result<()> {
        for v in [&self.w, &self.a] {
            if !TYPES.contains(&v.as_str()) {
                bail!("unknown {what} precision {v}");
            }
        }
        Ok(())
    }
    pub fn json(&self) -> Value {
        json!({"w": self.w, "a": self.a})
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct Precision {
    /// text encoder (language model)
    pub te: StagePrec,
    /// its vision tower (reference images the text encoder / PE sees)
    pub vision: StagePrec,
    pub dit: StagePrec,
    /// DiT attention: bf16 | int8 (Q·K)
    pub attn: String,
    /// MiniMax H3 ViT VAEs (the convolutional VAEs of Qwen-Image / MOSS-Image always run bf16)
    pub vae: StagePrec,
    /// Vidu S3's refiner (its backbone is `dit`)
    pub refiner: StagePrec,
}

impl Default for Precision {
    fn default() -> Self {
        Self {
            te: StagePrec::new("int8", "bf16"),
            vision: StagePrec::default(),
            dit: StagePrec::default(),
            attn: "bf16".into(),
            vae: StagePrec::new("fp16", "fp16"),
            refiner: StagePrec::default(),
        }
    }
}

impl Precision {
    /// defaults of a model family (docs/precision.md): the text encoder W8A16, the DiT at the checkpoint's own WxAx,
    /// MiniMax H3's DiT int8 weights (its 16-bit file fits neither VRAM nor RAM) with bf16 / native activations
    pub fn default_for(family: &str) -> Self {
        let mut p = Self::default();
        match family {
            "h3" => p.dit = StagePrec::new("int8", "bf16"),
            "h3v" => p.dit = StagePrec::new("int8", "auto"),
            _ => {}
        }
        p
    }
    /// the stages a family has (for UIs): te, vision, dit (+ attention), vae
    pub fn stages(family: &str) -> Vec<&'static str> {
        match family {
            "qwen" | "moss" => vec!["te", "vision", "dit"],
            "krea" | "ideogram" => vec!["te", "dit"],
            "ksr" => vec!["dit"],
            "h3" | "h3v" => vec!["te", "dit", "vae"],
            "vidu" => vec!["te", "dit", "refiner"],
            _ => vec![],
        }
    }
    /// overlay a partial precision object ({"te": {"w": ..}, "attn": ..}) on this one
    pub fn overlay(&mut self, v: &Value) -> Result<()> {
        let Some(o) = v.as_object() else { return Ok(()) };
        for (k, val) in o {
            match k.as_str() {
                "attn" => self.attn = val.as_str().unwrap_or("bf16").to_string(),
                "te" | "vision" | "dit" | "vae" | "refiner" => {
                    let st = match k.as_str() {
                        "te" => &mut self.te,
                        "vision" => &mut self.vision,
                        "dit" => &mut self.dit,
                        "refiner" => &mut self.refiner,
                        _ => &mut self.vae,
                    };
                    if let Some(w) = val.get("w").and_then(|x| x.as_str()) { st.w = w.into(); }
                    if let Some(a) = val.get("a").and_then(|x| x.as_str()) { st.a = a.into(); }
                    if let Some(at) = val.get("attn").and_then(|x| x.as_str()) { if k == "dit" { self.attn = at.into(); } }
                }
                _ => bail!("unknown precision stage {k}"),
            }
        }
        Ok(())
    }
    pub fn check(&self) -> Result<()> {
        self.te.check("text encoder")?;
        self.vision.check("vision")?;
        self.dit.check("DiT")?;
        self.vae.check("VAE")?;
        self.refiner.check("refiner")?;
        if self.attn != "bf16" && self.attn != "int8" {
            bail!("unknown attention precision {}", self.attn);
        }
        Ok(())
    }
    /// the engine job's "precision" object
    pub fn engine(&self) -> Value {
        json!({
            "te": self.te.json(), "vision": self.vision.json(),
            "dit": {"w": self.dit.w, "a": self.dit.a, "attn": self.attn},
            "vae": self.vae.json(), "refiner": self.refiner.json(),
        })
    }
}
