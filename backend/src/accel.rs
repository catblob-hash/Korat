//! Lossy acceleration of a request: a step cache (first-block residual cache) and a guidance schedule. Both are
//! training-free and need no calibration and no new weight format, so they work on every checkpoint and fine-tune
//! of a model as it is, in every precision (engine side: AccelRun in engine/src/pipeline/engine_util.h and
//! engine/src/models/step_cache.h). Off by default: a request without it runs exactly as before.
//!
//! Request: `"accel": "medium"` (a preset) or `{"preset": "medium", "cache": {"threshold": 0.1, ..}, "cfg": {"end": 0.7}}`
//! (fields over the preset).
//!
//! Three levels, all reachable from a request: a preset; the grouped fields (cache threshold / front / back / start /
//! end / max_run, cfg start / end / every); and the finest form the engine runs, a threshold per DiT block
//! (`cache.blocks`, exactly as many as the DiT has) and a policy per step (`cache.steps`: c compute, a auto, r reuse;
//! `cfg.steps`: f full guidance, r reuse the last guidance difference, n none). A finest field replaces the grouped
//! fields it covers. [`Accel::expand`] shows what any setting means in the finest form.

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

/// Step cache: every evaluation runs the first `front` blocks; when the relative L1 change of their output
/// residual since the last fully computed step is below `threshold`, the middle blocks are skipped and their
/// residual from that step is reused; the last `back` blocks always run. Reuse only on steps in [start, end)
/// (fractions of the steps), at most `max_run` in a row (0 = no limit). threshold 0 = off.
/// Finest form: `blocks` = a threshold per block (0 = always runs; consecutive equal values = one cached segment,
/// whose change is measured at its first block; block 0 always runs), replacing threshold / front / back; `steps` = one
/// letter per step (c compute, a auto: below the threshold and within max_run, r reuse whenever a reference exists;
/// steps past its end compute), replacing start / end.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct CacheCfg {
    pub threshold: f64,
    pub front: u32,
    pub back: u32,
    pub start: f64,
    pub end: f64,
    pub max_run: u32,
    pub blocks: Vec<f64>,
    pub steps: String,
}

impl Default for CacheCfg {
    fn default() -> Self {
        Self { threshold: 0.0, front: 1, back: 0, start: 0.0, end: 1.0, max_run: 0, blocks: vec![], steps: String::new() }
    }
}

/// Guidance schedule (jobs with cfg > 1): the uncond pass only on steps in [start, end) (fractions of the steps;
/// elsewhere v = v_cond), and there only every `every` steps (the steps between reuse the last v_cond - v_uncond).
/// Finest form: `steps` = one letter per step (f full guidance, r reuse the last guidance difference, n none: cond
/// only; steps past its end get full guidance), replacing start / end / every.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct GuideCfg {
    pub start: f64,
    pub end: f64,
    pub every: u32,
    pub steps: String,
}

impl Default for GuideCfg {
    fn default() -> Self {
        Self { start: 0.0, end: 1.0, every: 1, steps: String::new() }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
#[serde(default)]
pub struct Accel {
    /// the preset this started from: off | light | medium | strong ("custom" when fields were changed)
    pub preset: String,
    pub cache: CacheCfg,
    pub cfg: GuideCfg,
}

pub const PRESETS: &[&str] = &["off", "light", "medium", "strong"];

/// What a family supports: (step cache, guidance schedule). Kandinsky ImageSR is one step: nothing to reuse.
/// MiniMax-H3-Image's 6 distilled steps change 0.19-0.55 between steps (front 2): the cache would only measure and
/// never reuse, so it is not offered (the engine still takes it). MiniMax H3 has no CFG.
pub fn supports(family: &str) -> (bool, bool) {
    match family {
        "qwen" | "moss" | "krea" => (true, true),
        "h3v" | "ideogram" => (true, false),
        _ => (false, false),
    }
}

/// The presets (the same for every family: the cache threshold is relative to the model's own step-to-step change,
/// so few-step distilled checkpoints reuse fewer steps by themselves; measured in docs/precision.md, "Lossy acceleration").
pub fn preset(name: &str) -> Result<Accel> {
    let (cache, cfg) = match name {
        "off" | "" => (CacheCfg::default(), GuideCfg::default()),
        // one front / back setting for all presets: the measured change has one scale per model, so a stronger
        // preset never reuses less than a lighter one
        "light" => (CacheCfg { threshold: 0.08, front: 2, back: 2, start: 0.2, max_run: 2, ..CacheCfg::default() }, GuideCfg { end: 0.8, ..GuideCfg::default() }),
        "medium" => (CacheCfg { threshold: 0.12, front: 2, back: 2, start: 0.2, max_run: 3, ..CacheCfg::default() }, GuideCfg { end: 0.6, ..GuideCfg::default() }),
        "strong" => (CacheCfg { threshold: 0.18, front: 2, back: 2, start: 0.15, max_run: 4, ..CacheCfg::default() }, GuideCfg { end: 0.5, ..GuideCfg::default() }),
        _ => bail!("unknown accel preset {name} (known: {})", PRESETS.join(", ")),
    };
    Ok(Accel { preset: if name.is_empty() { "off".into() } else { name.into() }, cache, cfg })
}

impl Accel {
    /// a default (a preset name or an object), else off
    pub fn from_default(v: Option<&Value>) -> Result<Self> {
        let mut a = preset("off")?;
        if let Some(v) = v {
            a.overlay(v)?;
        }
        Ok(a)
    }
    /// overlay a request value: a preset name or {"preset", "cache": {..}, "cfg": {..}} (fields over the preset)
    pub fn overlay(&mut self, v: &Value) -> Result<()> {
        match v {
            Value::Null => {}
            Value::String(s) => *self = preset(s)?,
            Value::Object(o) => {
                // "custom" keeps the current values (a resolved default that was edited)
                if let Some(p) = o.get("preset").and_then(|p| p.as_str()).filter(|p| *p != "custom") {
                    *self = preset(p)?;
                }
                let mut changed = false;
                for (k, val) in o {
                    match k.as_str() {
                        "preset" => {}
                        "cache" => {
                            let mut c = serde_json::to_value(&self.cache)?;
                            merge(&mut c, val, "accel.cache")?;
                            let n: CacheCfg = serde_json::from_value(c).map_err(|e| anyhow::anyhow!("accel.cache: {e}"))?;
                            changed |= n != self.cache;
                            self.cache = n;
                        }
                        "cfg" => {
                            let mut c = serde_json::to_value(&self.cfg)?;
                            merge(&mut c, val, "accel.cfg")?;
                            let n: GuideCfg = serde_json::from_value(c).map_err(|e| anyhow::anyhow!("accel.cfg: {e}"))?;
                            changed |= n != self.cfg;
                            self.cfg = n;
                        }
                        _ => bail!("unknown accel field {k} (preset, cache, cfg)"),
                    }
                }
                if changed {
                    self.preset = if *self == preset(&self.preset).unwrap_or_default() { self.preset.clone() } else { "custom".into() };
                }
            }
            _ => bail!("accel must be a preset name or an object"),
        }
        Ok(())
    }
    pub fn check(&self) -> Result<()> {
        let c = &self.cache;
        let frac = |v: f64, what: &str| -> Result<()> {
            if !(0.0..=1.0).contains(&v) {
                bail!("{what} must be in [0, 1]");
            }
            Ok(())
        };
        if !(0.0..=10.0).contains(&c.threshold) {
            bail!("accel.cache.threshold must be in [0, 10]");
        }
        if c.front < 1 || c.front > 64 || c.back > 64 {
            bail!("accel.cache.front must be 1..64, back 0..64");
        }
        frac(c.start, "accel.cache.start")?;
        frac(c.end, "accel.cache.end")?;
        frac(self.cfg.start, "accel.cfg.start")?;
        frac(self.cfg.end, "accel.cfg.end")?;
        if self.cfg.every < 1 || self.cfg.every > 100 {
            bail!("accel.cfg.every must be 1..100");
        }
        if c.blocks.len() > 4096 || c.blocks.iter().any(|t| !(0.0..=10.0).contains(t)) {
            bail!("accel.cache.blocks: one threshold per block, each in [0, 10]");
        }
        let letters = |s: &str, ok: &str, what: &str| -> Result<()> {
            if s.len() > 10000 {
                bail!("{what} is too long");
            }
            if let Some(ch) = s.chars().find(|ch| !ok.contains(*ch)) {
                bail!("{what}: '{ch}' is not one of {}", ok.chars().map(String::from).collect::<Vec<_>>().join(" / "));
            }
            Ok(())
        };
        letters(&c.steps, "car", "accel.cache.steps")?;
        letters(&self.cfg.steps, "frn", "accel.cfg.steps")?;
        Ok(())
    }
    /// The DiT has `blocks` blocks (0 = not known): a per-block list must have exactly that many.
    pub fn check_blocks(&self, blocks: u32) -> Result<()> {
        let n = self.cache.blocks.len();
        if n > 0 && blocks > 0 && n != blocks as usize {
            bail!("accel.cache.blocks has {n} thresholds; this DiT has {blocks} blocks (one threshold per block)");
        }
        Ok(())
    }
    pub fn cache_on(&self) -> bool {
        if self.cache.blocks.is_empty() { self.cache.threshold > 0.0 } else { self.cache.blocks.iter().any(|t| *t > 0.0) }
    }
    pub fn cfg_on(&self) -> bool {
        if self.cfg.steps.is_empty() { self.cfg.start > 0.0 || self.cfg.end < 1.0 || self.cfg.every > 1 } else { self.cfg.steps.contains(['r', 'n']) }
    }
    /// The finest form of this setting for a DiT of `blocks` blocks and a run of `steps` steps: {"cache": {"blocks",
    /// "steps", "max_run"}, "cfg": {"steps"}} (what the engine does; a finest field given is kept as it is).
    pub fn expand(&self, blocks: u32, steps: u32) -> Value {
        let (l, n) = (blocks as usize, steps.max(1) as usize);
        let c = &self.cache;
        let per_block: Vec<f64> = if !c.blocks.is_empty() {
            c.blocks.clone()
        } else if c.threshold > 0.0 && l >= 2 {
            let f = (c.front as usize).clamp(1, l - 1);
            let e = l.saturating_sub(c.back as usize).clamp(f, l);
            (0..l).map(|b| if b >= f && b < e { c.threshold } else { 0.0 }).collect()
        } else {
            vec![0.0; l]
        };
        let within = |s: usize, lo: f64, hi: f64| {
            let p = s as f64 / n as f64;
            p >= lo - 1e-9 && p < hi - 1e-9
        };
        let cache_steps: String = if !c.steps.is_empty() {
            c.steps.clone()
        } else if self.cache_on() {
            (0..n).map(|s| if within(s, c.start, c.end) { 'a' } else { 'c' }).collect()
        } else {
            "c".repeat(n)
        };
        let g = &self.cfg;
        let cfg_steps: String = if !g.steps.is_empty() {
            g.steps.clone()
        } else {
            let mut last: Option<usize> = None;
            (0..n)
                .map(|s| {
                    if !within(s, g.start, g.end) {
                        'n'
                    } else if g.every > 1 && last.is_some_and(|u| s - u < g.every as usize) {
                        'r'
                    } else {
                        last = Some(s);
                        'f'
                    }
                })
                .collect()
        };
        json!({"cache": {"blocks": per_block, "steps": cache_steps, "max_run": c.max_run}, "cfg": {"steps": cfg_steps}})
    }
    /// the engine job's "accel" object for this family (null when nothing applies: the job runs as without it)
    pub fn engine(&self, family: &str, uses_cfg: bool) -> Value {
        let (cache_ok, cfg_ok) = supports(family);
        let mut o = serde_json::Map::new();
        // (the finest fields only when given: a grouped setting reaches the engine as before)
        let strip = |mut v: Value| {
            if let Some(m) = v.as_object_mut() {
                m.retain(|k, x| !((k == "blocks" && x.as_array().is_some_and(|a| a.is_empty())) || (k == "steps" && x.as_str() == Some(""))));
            }
            v
        };
        if cache_ok && self.cache_on() {
            o.insert("cache".into(), strip(json!(self.cache)));
        }
        if cfg_ok && uses_cfg && self.cfg_on() {
            o.insert("cfg".into(), strip(json!(self.cfg)));
        }
        if o.is_empty() { Value::Null } else { Value::Object(o) }
    }
    /// what applies to this request, for the image's parameters (None: nothing)
    pub fn summary(&self, family: &str, uses_cfg: bool) -> Option<Value> {
        let e = self.engine(family, uses_cfg);
        if e.is_null() {
            return None;
        }
        let mut s = e;
        s["preset"] = json!(self.preset);
        Some(s)
    }
}

fn merge(base: &mut Value, over: &Value, what: &str) -> Result<()> {
    let (Some(b), Some(o)) = (base.as_object_mut(), over.as_object()) else { bail!("{what} must be an object") };
    for (k, v) in o {
        if !b.contains_key(k) {
            bail!("unknown field {what}.{k} (known: {})", b.keys().cloned().collect::<Vec<_>>().join(", "));
        }
        b.insert(k.clone(), v.clone());
    }
    Ok(())
}

/// /studio/describe "accel": what the family supports, the presets, the field docs and the DiT's block count (what a
/// per-block list must match; 0 = not known)
pub fn describe(family: &str, blocks: u32, steps: u32, default: &Accel) -> Value {
    let (cache, cfg) = supports(family);
    // what each preset (and the default) means for this DiT at the default step count
    let mut expanded: serde_json::Map<String, Value> =
        PRESETS.iter().map(|p| (p.to_string(), preset(p).expect("preset").expand(blocks, steps))).collect();
    expanded.insert("default".into(), default.expand(blocks, steps));
    let presets: serde_json::Map<String, Value> =
        PRESETS.iter().map(|p| (p.to_string(), json!(preset(p).expect("preset")))).collect();
    json!({
        "cache": cache, "cfg": cfg,
        "presets": presets,
        "preset_names": PRESETS,
        "blocks": blocks,
        "expanded": expanded,
        "levels": ["preset", "cache.threshold / front / back / start / end / max_run, cfg.start / end / every",
                   "cache.blocks (a threshold per block), cache.steps, cfg.steps (a letter per step)"],
        "fields": {
            "cache.threshold": "relative change of the first blocks' output since the last fully computed step below which the middle blocks are reused (0 = off)",
            "cache.front": "blocks always computed at the start (the change is measured after them)",
            "cache.back": "blocks always computed at the end",
            "cache.start": "no reuse before this fraction of the steps",
            "cache.end": "no reuse from this fraction of the steps on",
            "cache.max_run": "consecutive reused steps at most (0 = no limit)",
            "cfg.start": "guidance (uncond pass) from this fraction of the steps",
            "cfg.end": "guidance until this fraction of the steps (after it: cond only)",
            "cfg.every": "inside the guidance range, the uncond pass every N steps (between: reuse the last guidance difference)",
            "cache.blocks": "finest: a threshold per DiT block, exactly `blocks` of them (0 = the block always runs; consecutive equal values form one cached segment, its change measured at its first block; block 0 always runs); replaces threshold / front / back",
            "cache.steps": "finest: one letter per step, c = compute, a = auto (reuse below the threshold, at most max_run in a row), r = reuse whenever there is a reference; steps past its end compute; replaces start / end",
            "cfg.steps": "finest: one letter per step, f = guidance (uncond pass), r = reuse the last guidance difference (f when there is none), n = none (cond only); steps past its end: f; replaces start / end / every",
        },
        "note": match family {
            "h3" => "MiniMax-H3-Image's 6 distilled steps change too much from step to step for a step cache to reuse any; params.min_area (the generation canvas, official 2048) is its speed / quality knob",
            "ksr" => "one-step super-resolution: nothing to reuse; params.overlap (tile overlap) is its speed / quality knob",
            _ => "",
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presets_and_overlay() {
        let mut a = Accel::from_default(None).unwrap();
        assert_eq!(a.preset, "off");
        assert!(a.engine("moss", true).is_null());
        a.overlay(&json!("medium")).unwrap();
        assert_eq!(a.preset, "medium");
        let e = a.engine("moss", true);
        assert_eq!(e["cache"]["threshold"].as_f64().unwrap(), 0.12);
        assert_eq!(e["cfg"]["end"].as_f64().unwrap(), 0.6);
        // no cfg schedule without guidance, no cache for ImageSR
        assert!(a.engine("moss", false).get("cfg").is_none());
        assert!(a.engine("ksr", true).is_null());
        assert!(a.engine("h3v", false).get("cache").is_some());
        assert!(a.engine("h3", false).is_null());
        // field over a preset
        a.overlay(&json!({"preset": "light", "cache": {"threshold": 0.05}})).unwrap();
        assert_eq!(a.preset, "custom");
        assert_eq!(a.cache.front, 2);
        assert_eq!(a.cache.threshold, 0.05);
        // the same values as the preset keep its name
        a.overlay(&json!({"preset": "strong", "cfg": {"end": 0.5}})).unwrap();
        assert_eq!(a.preset, "strong");
        // a resolved custom default round-trips
        let mut c = Accel::from_default(Some(&json!({"preset": "light", "cache": {"threshold": 0.05}}))).unwrap();
        let again = Accel::from_default(Some(&json!(c.clone()))).unwrap();
        assert_eq!(again, c);
        c.overlay(&json!("off")).unwrap();
        assert!(!c.cache_on() && !c.cfg_on());
        assert!(a.overlay(&json!({"cache": {"thresh": 1}})).is_err());
        assert!(a.overlay(&json!("fast")).is_err());
        let mut b = Accel::default();
        b.cache.start = 2.0;
        assert!(b.check().is_err());
    }

    #[test]
    fn finest_fields() {
        // a preset in the finest form: blocks F..L-B at its threshold, auto steps from start, cfg until end
        let m = preset("medium").unwrap();
        let e = m.expand(10, 10);
        assert_eq!(e["cache"]["blocks"], json!([0.0, 0.0, 0.12, 0.12, 0.12, 0.12, 0.12, 0.12, 0.0, 0.0]));
        assert_eq!(e["cache"]["steps"], "ccaaaaaaaa");
        assert_eq!(e["cfg"]["steps"], "ffffffnnnn");
        let mut g = preset("off").unwrap();
        g.cfg.every = 3;
        g.cfg.end = 0.5;
        assert_eq!(g.expand(4, 8)["cfg"]["steps"], "frrfnnnn");
        assert_eq!(g.expand(4, 8)["cache"]["blocks"], json!([0.0, 0.0, 0.0, 0.0]));
        // given in the finest form: replaces the grouped fields, reaches the engine as given
        let mut a = preset("light").unwrap();
        a.overlay(&json!({"cache": {"blocks": [0, 0.1, 0.1, 0.2, 0], "steps": "ccaar"}, "cfg": {"steps": "ffrn"}})).unwrap();
        assert_eq!(a.preset, "custom");
        a.check().unwrap();
        assert!(a.check_blocks(5).is_ok() && a.check_blocks(0).is_ok());
        assert!(a.check_blocks(60).is_err());
        let e = a.engine("moss", true);
        assert_eq!(e["cache"]["blocks"], json!([0.0, 0.1, 0.1, 0.2, 0.0]));
        assert_eq!(e["cache"]["steps"], "ccaar");
        assert_eq!(e["cfg"]["steps"], "ffrn");
        // a grouped setting reaches the engine without the empty finest fields
        let e = preset("medium").unwrap().engine("moss", true);
        assert!(e["cache"].get("blocks").is_none() && e["cache"].get("steps").is_none() && e["cfg"].get("steps").is_none());
        // all-zero blocks / all-full cfg plan = off
        let mut z = preset("off").unwrap();
        z.overlay(&json!({"cache": {"blocks": [0, 0, 0]}, "cfg": {"steps": "fff"}})).unwrap();
        assert!(!z.cache_on() && !z.cfg_on());
        assert!(z.engine("moss", true).is_null());
        // bad letters, bad thresholds
        let mut bad = preset("off").unwrap();
        bad.overlay(&json!({"cache": {"steps": "cax"}})).unwrap();
        assert!(bad.check().is_err());
        let mut bad = preset("off").unwrap();
        bad.overlay(&json!({"cfg": {"steps": "fc"}})).unwrap();
        assert!(bad.check().is_err());
        let mut bad = preset("off").unwrap();
        bad.overlay(&json!({"cache": {"blocks": [0, -1]}})).unwrap();
        assert!(bad.check().is_err());
        // a TOML default with the finest fields round-trips
        let d = Accel::from_default(Some(&json!({"preset": "strong", "cache": {"blocks": [0, 0.3]}}))).unwrap();
        assert_eq!(Accel::from_default(Some(&json!(d.clone()))).unwrap(), d);
    }
}
