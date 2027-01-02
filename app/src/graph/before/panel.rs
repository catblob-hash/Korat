//! The panel "精度 / 加速" that samplers, encoders, decoders and other nodes with a model had until 2026-12-25: the types of the weights and the
//! activations of each part (`precision`: {"dit.a": type, …}), and the lossy acceleration as a preset with values over it, thresholds painted by
//! block, letters by step, stretches of the steps. A node has an option for the activation type now, and its acceleration is two lists of
//! thresholds, by block and by step, whose last number holds for the rest.

use super::*;

/// What a node kept of its acceleration.
pub(in crate::graph) const ACCEL: [&str; 13] = [
    "accel", "cache.threshold", "cache.front", "cache.back", "cache.start", "cache.end", "cache.max_run", "cache.blocks", "cache.steps", "cfg.start", "cfg.end", "cfg.every", "cfg.steps",
];

/// Whoever has one of the panel's words is of before, whatever version its file is: a node the library did not have keeps what it was read with.
pub(in crate::graph) fn renew(g: &mut Graph) {
    for n in g.nodes.iter_mut().filter(|n| !library::is_missing(n.op)) {
        let d = def(n.op);
        if ACCEL.iter().any(|k| n.params.contains_key(*k)) {
            let (blocks, steps) = lists(&n.params);
            ACCEL.iter().for_each(|k| drop(n.params.remove(*k)));
            for (key, list) in [("cache_blocks", blocks), ("cache_steps", steps)] {
                if d.widget(key).is_some() && !list.is_empty() {
                    n.params.insert(key.into(), json!(said(&list)));
                }
            }
        }
        if let Some((key, stages)) = d.activation().map(|m| (m.key, m.stages)).or(line::stages(n.op).map(|s| ("activation", s)))
            && let Some(p) = n.params.remove("precision")
            // (the first of the parts it runs that had one; "auto" was the weights' own, as the option's first choice is)
            && let Some(a) = stages.iter().filter_map(|s| p[format!("{s}.a")].as_str()).find(|a| !matches!(*a, "" | "auto"))
        {
            n.params.insert(key.into(), json!(a));
        }
        // (a language model in one file: its weights are as the file has them)
        if d.opens(Opens::Precision).is_some()
            && let Some(p) = n.params.get_mut("precision").and_then(Value::as_object_mut)
        {
            p.remove("te.w");
        }
    }
}

/// The thresholds by block and by step that come nearest to what was set. (How often it may reuse in a row, the last blocks that always ran and
/// the stretch with guidance have nothing to be said in.)
fn lists(p: &Params) -> (Vec<f64>, Vec<f64>) {
    // (what each preset had: the threshold, the blocks in front, where in the steps it began)
    let (threshold, front, start) = match p.get("accel").and_then(Value::as_str).unwrap_or("") {
        "轻" => (0.08, 2.0, 0.2),
        "中" => (0.12, 2.0, 0.2),
        "强" => (0.18, 2.0, 0.15),
        _ => (0.0, 1.0, 0.0),
    };
    let or = |k: &str, preset: f64| p.get(k).and_then(Value::as_f64).unwrap_or(preset);
    let threshold = or("cache.threshold", threshold);
    let painted: Vec<f64> = p.get("cache.blocks").and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_f64).collect()).unwrap_or_default();
    // (what a step that may reuse says: no less than its blocks do)
    let most = painted.iter().copied().fold(if painted.is_empty() { threshold } else { 0.0 }, f64::max);
    if most <= 0.0 {
        return Default::default();
    }
    let blocks = if painted.is_empty() {
        let front = or("cache.front", front).max(1.0) as usize;
        // (the first one always runs)
        std::iter::repeat_n(0.0, if front > 1 { front } else { 0 }).chain([threshold]).collect()
    } else {
        painted
    };
    let may = |yes: bool| if yes { most } else { 0.0 };
    let steps = match p.get("cache.steps").and_then(Value::as_str).filter(|s| !s.is_empty()) {
        // (past the last letter all is computed)
        Some(letters) => letters.chars().map(|c| may(c != 'c')).chain([0.0]).collect(),
        None => {
            let (n, start, end) = (or("steps", 0.0) as usize, or("cache.start", start), or("cache.end", 1.0));
            let at = |i: usize| i as f64 / n as f64;
            if start > 0.0 || end < 1.0 { (0..n).map(|i| may(at(i) >= start - 1e-9 && at(i) < end - 1e-9)).collect() } else { Vec::new() }
        }
    };
    (short(blocks), short(steps))
}

/// The same list without the numbers its last one stands for.
fn short(mut l: Vec<f64>) -> Vec<f64> {
    while l.len() > 1 && l[l.len() - 1] == l[l.len() - 2] {
        l.pop();
    }
    l
}

fn said(l: &[f64]) -> String {
    l.iter().map(|x| number_text((x * 1e4).round() / 1e4)).collect::<Vec<_>>().join(", ")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn of(p: Value) -> (String, String) {
        let p: Params = p.as_object().unwrap().iter().map(|(k, v)| (k.clone(), v.clone())).collect();
        let (b, s) = lists(&p);
        (said(&b), said(&s))
    }

    #[test]
    fn what_the_panel_set_is_two_lists() {
        let is = |p: Value, blocks: &str, steps: &str| assert_eq!(of(p.clone()), (blocks.to_owned(), steps.to_owned()), "{p}");
        is(json!({}), "", "");
        is(json!({"accel": "关", "cfg.end": 0.5}), "", "");
        is(json!({"accel": "中", "steps": 10.0}), "0, 0, 0.12", "0, 0, 0.12");
        is(json!({"accel": "强", "steps": 0.0}), "0, 0, 0.18", "");
        is(json!({"accel": "轻", "cache.threshold": 0.05, "cache.front": 1.0, "cache.start": 0.0}), "0.05", "");
        is(json!({"cache.threshold": 0.1, "cache.end": 0.5, "steps": 4.0}), "0.1", "0.1, 0.1, 0");
        // painted: with nothing said of the steps, and with letters
        is(json!({"cache.blocks": [0, 0.1, 0.1, 0.25, 0, 0, 0]}), "0, 0.1, 0.1, 0.25, 0", "");
        is(json!({"cache.blocks": [0, 0.1, 0.2], "cache.steps": "ccar"}), "0, 0.1, 0.2", "0, 0, 0.2, 0.2, 0");
        is(json!({"cache.blocks": [0, 0, 0], "accel": "中"}), "", "");
    }
}
