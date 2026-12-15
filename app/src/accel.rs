//! Lossy acceleration in levels. The backend takes it at its finest: a cache threshold per DiT block and a plan per
//! sampling step (`accel.cache.blocks`, `accel.cache.steps`, `accel.cfg.steps`). For ease of use the app offers it
//! grouped as well: a preset (Off / Light / Medium / Strong), then the grouped settings over it (one threshold for the middle blocks
//! between `front` and `back`, the reuse window `start`..`end`, the guidance window and its every-N), and the finest
//! form stays open to anyone who wants to write each block's threshold or each step's plan.
//!
//! [`resolve`] puts a request's `accel` over the family's default the way korat-serve does; the `grouped_*` and
//! `*_plan` functions expand the grouped form into the finest one with the engine's own rules (what a preset means
//! block by block and step by step); [`parse_blocks`] / [`parse_plan`] read what is typed.

use serde_json::{Map, Value, json};

/// The presets: (key the backend knows, what the app calls it).
pub const PRESETS: [(&str, &str); 4] = [("off", "关"), ("light", "轻"), ("medium", "中"), ("strong", "强")];

/// A preset's key from its label (or the key itself).
pub fn preset_key(label: &str) -> &str {
    PRESETS.iter().find(|(k, l)| *l == label || *k == label).map(|(k, _)| *k).unwrap_or("")
}

/// Cache plan letters: c = always compute, a = reuse when the change is below the threshold, r = reuse whenever there
/// is something cached.
pub const CACHE_PLAN: &str = "car";
/// Guidance plan letters: f = the uncond pass runs, r = the last guidance difference is reused, n = cond only.
pub const CFG_PLAN: &str = "frn";

fn f(v: &Value, k: &str, d: f64) -> f64 {
    v.get(k).and_then(Value::as_f64).unwrap_or(d)
}

/// `a` over `b` key by key, one level deep for `cache` and `cfg` (as the backend's overlay).
fn merge_part(base: &mut Value, over: &Value) {
    if !base.is_object() {
        *base = json!({});
    }
    if let (Some(b), Some(o)) = (base.as_object_mut(), over.as_object()) {
        for (k, v) in o {
            b.insert(k.clone(), v.clone());
        }
    }
}

/// The acceleration a request asks for over the description `dep` (a family's in `/studio/info`, or a setup's from `/studio/describe`): the default (`defaults.accel`)
/// or the named preset, the fields set over it. Always {preset, cache: {..}, cfg: {..}}.
pub fn resolve(dep: &Value, accel: &Value) -> Value {
    let preset_of = |name: &str| -> Value {
        let p = &dep["accel"]["presets"][name];
        if p.is_object() { p.clone() } else { json!({"preset": name}) }
    };
    let mut out = if dep["defaults"]["accel"].is_object() { dep["defaults"]["accel"].clone() } else { preset_of("off") };
    match accel {
        Value::String(p) => out = preset_of(p),
        Value::Object(o) => {
            if let Some(p) = o.get("preset").and_then(Value::as_str).filter(|p| !p.is_empty() && *p != "custom") {
                out = preset_of(p);
            }
            let mut changed = false;
            for part in ["cache", "cfg"] {
                if let Some(v) = o.get(part).filter(|v| v.as_object().is_some_and(|m| !m.is_empty())) {
                    merge_part(&mut out[part], v);
                    changed = true;
                }
            }
            if changed {
                out["preset"] = json!("custom");
            }
        }
        _ => {}
    }
    for part in ["cache", "cfg"] {
        if !out[part].is_object() {
            out[part] = json!({});
        }
    }
    out
}

/// One threshold per block from the grouped form: `threshold` on the middle blocks [front, L - back), 0 elsewhere
/// (the engine's rule: at least one front block, the middle never empty).
pub fn grouped_blocks(threshold: f64, front: i64, back: i64, l: usize) -> Vec<f64> {
    let mut out = vec![0.0; l];
    if threshold <= 0.0 || l < 2 {
        return out;
    }
    let l = l as i64;
    let a = front.clamp(1, l - 1);
    let b = (l - back.max(0)).clamp(a, l);
    for v in out.iter_mut().take(b as usize).skip(a as usize) {
        *v = threshold;
    }
    out
}

/// The thresholds a resolved `cache` object stands for, block by block: its own list when it has one (cut or padded
/// with 0 to `l`), else the grouped form.
pub fn blocks_of(cache: &Value, l: usize) -> Vec<f64> {
    if let Some(list) = cache.get("blocks").and_then(Value::as_array).filter(|a| !a.is_empty()) {
        let mut out: Vec<f64> = list.iter().map(|v| v.as_f64().unwrap_or(0.0)).collect();
        out.resize(l, 0.0);
        if let Some(first) = out.first_mut() {
            *first = 0.0;
        }
        return out;
    }
    grouped_blocks(f(cache, "threshold", 0.0), f(cache, "front", 1.0) as i64, f(cache, "back", 0.0) as i64, l)
}

/// Whether step `s` of `n` is inside [lo, hi) (fractions of the steps), as the engine checks it.
fn inside(lo: f64, hi: f64, s: usize, n: usize) -> bool {
    let p = s as f64 / n.max(1) as f64;
    p >= lo - 1e-9 && p < hi - 1e-9
}

/// The cache plan of the grouped form: `a` in the reuse window, `c` outside.
pub fn window_plan(start: f64, end: f64, n: usize) -> String {
    (0..n).map(|s| if inside(start, end, s, n) { 'a' } else { 'c' }).collect()
}

/// The cache plan a resolved `cache` object stands for over `n` steps (its own plan when it has one, `c` past its end).
pub fn cache_plan(cache: &Value, n: usize) -> String {
    if let Some(p) = cache.get("steps").and_then(Value::as_str).filter(|p| !p.is_empty()) {
        return p.chars().chain(std::iter::repeat('c')).take(n).collect();
    }
    if f(cache, "threshold", 0.0) <= 0.0 && cache.get("blocks").and_then(Value::as_array).is_none_or(|a| a.is_empty()) {
        return "c".repeat(n);
    }
    window_plan(f(cache, "start", 0.0), f(cache, "end", 1.0), n)
}

/// The guidance plan of the grouped form, as the engine runs it: inside [start, end) the uncond pass runs on the first
/// step and then every `every` steps (the steps between reuse its difference), outside it does not run.
pub fn grouped_cfg_plan(start: f64, end: f64, every: i64, n: usize) -> String {
    let every = every.max(1) as usize;
    let mut last: Option<usize> = None;
    (0..n)
        .map(|s| {
            if !inside(start, end, s, n) {
                'n'
            } else if every > 1 && last.is_some_and(|l| s > l && s - l < every) {
                'r'
            } else {
                last = Some(s);
                'f'
            }
        })
        .collect()
}

/// The guidance plan a resolved `cfg` object stands for over `n` steps (its own plan when it has one, `f` past its end).
pub fn cfg_plan(cfg: &Value, n: usize) -> String {
    if let Some(p) = cfg.get("steps").and_then(Value::as_str).filter(|p| !p.is_empty()) {
        return p.chars().chain(std::iter::repeat('f')).take(n).collect();
    }
    grouped_cfg_plan(f(cfg, "start", 0.0), f(cfg, "end", 1.0), f(cfg, "every", 1.0) as i64, n)
}

/// The cached segments of a threshold list: runs of equal non-zero thresholds (block 0 always runs), as
/// (first block, one past the last, threshold).
pub fn segments(blocks: &[f64]) -> Vec<(usize, usize, f64)> {
    let mut out: Vec<(usize, usize, f64)> = Vec::new();
    for (i, &t) in blocks.iter().enumerate().skip(1) {
        if t <= 0.0 {
            continue;
        }
        match out.last_mut() {
            Some(last) if last.1 == i && last.2 == t => last.1 = i + 1,
            _ => out.push((i, i + 1, t)),
        }
    }
    out
}

/// "Blocks 2–39 threshold 0.12", several segments joined, or no caching.
pub fn blocks_words(blocks: &[f64]) -> String {
    let segs = segments(blocks);
    if segs.is_empty() {
        return "不缓存".to_owned();
    }
    let one = |(a, b, t): (usize, usize, f64)| {
        if b - a == 1 { format!("块 {a} 阈值 {}", num(t)) } else { format!("块 {a}–{} 阈值 {}", b - 1, num(t)) }
    };
    if segs.len() <= 3 { segs.into_iter().map(one).collect::<Vec<_>>().join("，") } else { format!("{} 段，{}，……", segs.len(), one(segs[0])) }
}

/// How many steps of a plan are which letter: "自动 24 · 计算 6".
pub fn plan_words(plan: &str, cfg: bool) -> String {
    let names: &[(char, &str)] = if cfg { &[('f', "负向"), ('r', "复用差值"), ('n', "只正向")] } else { &[('a', "自动"), ('r', "强制复用"), ('c', "计算")] };
    let parts: Vec<String> = names
        .iter()
        .filter_map(|(c, name)| {
            let k = plan.chars().filter(|x| x == c).count();
            (k > 0).then(|| format!("{name} {k}"))
        })
        .collect();
    if parts.is_empty() { "（没有步）".to_owned() } else { parts.join(" · ") }
}

/// A number as short as it reads: 0.12, 1, 0.075.
pub fn num(v: f64) -> String {
    let s = format!("{:.4}", v);
    let s = s.trim_end_matches('0').trim_end_matches('.');
    if s.is_empty() || s == "-0" { "0".to_owned() } else { s.to_owned() }
}

/// A threshold list as typed back: runs written `value*count` ("0*2, 0.12*38, 0*2").
pub fn blocks_text(blocks: &[f64]) -> String {
    let mut out: Vec<String> = Vec::new();
    let mut i = 0;
    while i < blocks.len() {
        let mut j = i + 1;
        while j < blocks.len() && blocks[j] == blocks[i] {
            j += 1;
        }
        out.push(if j - i > 1 { format!("{}*{}", num(blocks[i]), j - i) } else { num(blocks[i]) });
        i = j;
    }
    out.join(", ")
}

/// A typed threshold list: a JSON array, or numbers split by commas / spaces, `value*count` for a run.
pub fn parse_blocks(text: &str) -> Result<Vec<f64>, String> {
    let text = text.trim();
    if text.is_empty() {
        return Ok(Vec::new());
    }
    if text.starts_with('[') {
        let v: Vec<f64> = serde_json::from_str(text).map_err(|_| "逐块阈值的 JSON 列表读不了".to_owned())?;
        return check_blocks(v);
    }
    let mut out = Vec::new();
    for tok in text.split([',', ' ', '\n', '\t', '，']).map(str::trim).filter(|t| !t.is_empty()) {
        let (v, n) = match tok.split_once(['*', '×', 'x']) {
            Some((v, n)) => (v.trim(), n.trim().parse::<usize>().map_err(|_| format!("逐块阈值里「{tok}」的个数不对"))?),
            None => (tok, 1),
        };
        let v: f64 = v.parse().map_err(|_| format!("逐块阈值里「{tok}」不是数字"))?;
        if n > 4096 {
            return Err(format!("逐块阈值里「{tok}」太多了"));
        }
        out.extend(std::iter::repeat_n(v, n));
    }
    check_blocks(out)
}

fn check_blocks(v: Vec<f64>) -> Result<Vec<f64>, String> {
    if let Some(bad) = v.iter().find(|t| !t.is_finite() || **t < 0.0 || **t > 10.0) {
        return Err(format!("逐块阈值要在 0 到 10 之间：{}", num(*bad)));
    }
    Ok(v)
}

/// A typed plan: its letters (case and spaces ignored), `x*count` for a run; only the letters of `allowed`.
pub fn parse_plan(text: &str, allowed: &str) -> Result<String, String> {
    let mut out = String::new();
    for tok in text.split([',', ' ', '\n', '\t', '，']).map(str::trim).filter(|t| !t.is_empty()) {
        let tok = tok.to_lowercase();
        match tok.split_once(['*', '×']) {
            Some((c, n)) => {
                let n: usize = n.trim().parse().map_err(|_| format!("计划里「{tok}」的个数不对"))?;
                let c = c.trim();
                if c.chars().count() != 1 || !allowed.contains(c) || n > 4096 {
                    return Err(format!("计划里「{tok}」不对：只能用 {}", letters(allowed)));
                }
                out.push_str(&c.repeat(n));
            }
            None => {
                if let Some(bad) = tok.chars().find(|c| !allowed.contains(*c)) {
                    return Err(format!("计划里有「{bad}」：只能用 {}", letters(allowed)));
                }
                out.push_str(&tok);
            }
        }
    }
    Ok(out)
}

fn letters(allowed: &str) -> String {
    allowed.chars().map(|c| c.to_string()).collect::<Vec<_>>().join(" / ")
}

/// The next letter of a plan cell when clicked.
pub fn cycle(c: char, allowed: &str) -> char {
    let v: Vec<char> = allowed.chars().collect();
    let i = v.iter().position(|x| *x == c).unwrap_or(v.len() - 1);
    v[(i + 1) % v.len()]
}

/// The `accel` after a node of the chain sets `part`'s fields (`cache` or `cfg`) over `upstream` (Null: none yet).
/// Nothing set: `upstream` as it is.
pub fn overlay(upstream: &Value, part: &str, fields: Map<String, Value>) -> Value {
    if fields.is_empty() {
        return upstream.clone();
    }
    let mut out = match upstream {
        Value::Object(_) => upstream.clone(),
        Value::String(p) => json!({"preset": p}),
        _ => json!({}),
    };
    merge_part(&mut out[part], &Value::Object(fields));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dep() -> Value {
        json!({
            "accel": {"blocks": 42, "presets": {
                "off": {"preset": "off", "cache": {"threshold": 0.0, "front": 1, "back": 0, "start": 0.0, "end": 1.0, "max_run": 0}, "cfg": {"start": 0.0, "end": 1.0, "every": 1}},
                "medium": {"preset": "medium", "cache": {"threshold": 0.12, "front": 2, "back": 2, "start": 0.2, "end": 1.0, "max_run": 3}, "cfg": {"start": 0.0, "end": 0.6, "every": 1}}}},
            "defaults": {"accel": {"preset": "off", "cache": {"threshold": 0.0, "front": 1, "back": 0, "start": 0.0, "end": 1.0, "max_run": 0}, "cfg": {"start": 0.0, "end": 1.0, "every": 1}}},
        })
    }

    #[test]
    fn grouped_settings_expand_as_the_engine_runs_them() {
        let b = grouped_blocks(0.12, 2, 2, 10);
        assert_eq!(b, vec![0.0, 0.0, 0.12, 0.12, 0.12, 0.12, 0.12, 0.12, 0.0, 0.0]);
        // front at least 1, an empty middle when back eats it, nothing without a threshold
        assert_eq!(grouped_blocks(0.1, 0, 0, 4), vec![0.0, 0.1, 0.1, 0.1]);
        assert!(grouped_blocks(0.1, 3, 5, 6).iter().all(|v| *v == 0.0));
        assert!(grouped_blocks(0.0, 2, 2, 6).iter().all(|v| *v == 0.0));
        // reuse window: steps 2..10 of 10 with start 0.2
        assert_eq!(window_plan(0.2, 1.0, 10), "ccaaaaaaaa");
        assert_eq!(window_plan(0.0, 0.5, 4), "aacc");
        // guidance: every 1 inside, nothing after the end; every 3 reuses between
        assert_eq!(grouped_cfg_plan(0.0, 0.6, 1, 10), "ffffffnnnn");
        assert_eq!(grouped_cfg_plan(0.0, 1.0, 3, 8), "frrfrrfr");
        assert_eq!(grouped_cfg_plan(0.25, 1.0, 2, 8), "nnfrfrfr");
    }

    #[test]
    fn requests_resolve_over_the_default_and_the_preset() {
        let d = dep();
        let off = resolve(&d, &Value::Null);
        assert_eq!(off["preset"], json!("off"));
        assert_eq!(cache_plan(&off["cache"], 4), "cccc");
        let med = resolve(&d, &json!({"preset": "medium"}));
        assert_eq!(blocks_of(&med["cache"], 42).iter().filter(|v| **v > 0.0).count(), 38);
        assert_eq!(cache_plan(&med["cache"], 10), "ccaaaaaaaa");
        assert_eq!(cfg_plan(&med["cfg"], 10), "ffffffnnnn");
        // fields over the preset; the finest form over the grouped one
        let c = resolve(&d, &json!({"preset": "medium", "cache": {"threshold": 0.2, "blocks": [0, 0.1, 0.1, 0.3], "steps": "cr"}, "cfg": {"steps": "fn"}}));
        assert_eq!(c["preset"], json!("custom"));
        assert_eq!(blocks_of(&c["cache"], 6), vec![0.0, 0.1, 0.1, 0.3, 0.0, 0.0]);
        assert_eq!(cache_plan(&c["cache"], 4), "crcc");
        assert_eq!(cfg_plan(&c["cfg"], 4), "fnff");
        assert_eq!(c["cache"]["max_run"], json!(3), "the preset's other fields stay");
        assert_eq!(resolve(&d, &json!("medium"))["cache"]["threshold"], json!(0.12));
    }

    #[test]
    fn typed_lists_and_plans_read_and_write_back() {
        assert_eq!(parse_blocks("0, 0, 0.12*3 ,0").unwrap(), vec![0.0, 0.0, 0.12, 0.12, 0.12, 0.0]);
        assert_eq!(parse_blocks("[0, 0.1]").unwrap(), vec![0.0, 0.1]);
        assert_eq!(parse_blocks(" ").unwrap(), Vec::<f64>::new());
        assert!(parse_blocks("0, x").is_err());
        assert!(parse_blocks("0, -1").is_err());
        let b = vec![0.0, 0.0, 0.12, 0.12, 0.12, 0.0];
        assert_eq!(blocks_text(&b), "0*2, 0.12*3, 0");
        assert_eq!(parse_blocks(&blocks_text(&b)).unwrap(), b);
        assert_eq!(parse_plan("cc aaa r*2", CACHE_PLAN).unwrap(), "ccaaarr");
        assert_eq!(parse_plan("F*2 N", CFG_PLAN).unwrap(), "ffn");
        assert!(parse_plan("cax", CACHE_PLAN).is_err());
        assert_eq!(cycle('c', CACHE_PLAN), 'a');
        assert_eq!(cycle('r', CACHE_PLAN), 'c');
        assert_eq!(segments(&[0.1, 0.1, 0.1, 0.2, 0.0, 0.2]), vec![(1, 3, 0.1), (3, 4, 0.2), (5, 6, 0.2)], "block 0 always runs");
        assert_eq!(blocks_words(&b), "块 2–4 阈值 0.12");
        assert_eq!(blocks_words(&[0.0, 0.0]), "不缓存");
        assert_eq!(plan_words("ccaaar", false), "自动 3 · 强制复用 1 · 计算 2");
    }

    #[test]
    fn nodes_overlay_their_fields() {
        let mut m = Map::new();
        m.insert("threshold".into(), json!(0.1));
        let a = overlay(&json!({"preset": "medium"}), "cache", m.clone());
        assert_eq!(a, json!({"preset": "medium", "cache": {"threshold": 0.1}}));
        let mut g = Map::new();
        g.insert("end".into(), json!(0.5));
        assert_eq!(overlay(&a, "cfg", g), json!({"preset": "medium", "cache": {"threshold": 0.1}, "cfg": {"end": 0.5}}));
        assert_eq!(overlay(&Value::Null, "cache", m), json!({"cache": {"threshold": 0.1}}));
        assert_eq!(overlay(&json!({"preset": "light"}), "cache", Map::new()), json!({"preset": "light"}));
        assert_eq!(preset_key("中"), "medium");
        assert_eq!(preset_key("strong"), "strong");
    }
}
