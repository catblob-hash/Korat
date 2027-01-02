//! What a node with a language model is set to beyond what it shows: korat-llm's precision and speed-ups, and what each LoRA of a loader has
//! besides its strength.

use std::sync::Arc;

use super::el::*;
use fluent::theme::*;
use serde_json::{Value, json};

use crate::app::App;
use crate::graph;

use super::widgets::{E, named_row};

/// How wide the column of the names is.
const NAMES_W: f32 = 124.0;

fn prow(label: impl Into<Arc<str>>, tip: Option<String>, control: E) -> E {
    named_row(label, tip, NAMES_W, control)
}

/// A part's name, what there is of it, and what goes at its end.
fn heading(title: &str, words: String, end: Option<E>) -> E {
    let t = theme();
    row()
        .w_full()
        .min_h(32.0)
        .gap(10.0)
        .items_center()
        .mt(10.0)
        .child(text(title.to_owned()).ty(BODY_STRONG).color(t.text_primary).nowrap())
        .child(text(words).ty(CAPTION).color(t.text_secondary).ellipsis().flex1().min_w(0.0))
        .children(end)
}

// ---------------------------------------------------------------- precision

/// A node's precision setting (`precision` of its params: "dit.w" → a type; missing = the family's default).
fn precision_of(app: &App, id: u64, key: &str) -> String {
    app.graph.node(id).and_then(|n| n.params.get("precision")).and_then(|p| p.get(key)).and_then(Value::as_str).unwrap_or("").to_owned()
}

fn set_precision(app: &mut App, id: u64, key: &str, v: String) {
    let Some(n) = app.graph.node_mut(id) else {
        return;
    };
    let mut p = n.params.get("precision").and_then(Value::as_object).cloned().unwrap_or_default();
    if v.is_empty() {
        p.remove(key);
    } else {
        p.insert(key.to_owned(), json!(v));
    }
    n.params.insert("precision".into(), Value::Object(p));
    graph::save(app);
    repaint();
}

/// What a stage's weights and activations run at, side by side.
fn w_and_a(weights: Option<E>, activations: E) -> E {
    let t = theme();
    let one = |part: &'static str, tip: &'static str, sel: E| row().flex1().min_w(0.0).gap(6.0).items_center().child(raw_text(part).ty(FINE_STRONG).color(t.text_tertiary).w(12.0).text_center()).tip(tip).child(div().flex1().min_w(0.0).child(sel));
    let mut pair = row().w_full().gap(8.0).items_center();
    if let Some(w) = weights {
        pair = pair.child(one("W", "权重精度：16 位的模型在加载时转换，量化模型保持原格式", w));
    }
    pair.child(one("A", "激活精度", activations))
}

// ---------------------------------------------------------------- text generation on korat-llm

fn llm_opts(app: &App, id: u64) -> serde_json::Map<String, Value> {
    app.graph.node(id).and_then(|n| n.params.get("llm")).and_then(Value::as_object).cloned().unwrap_or_default()
}

fn set_llm_opt(app: &mut App, id: u64, key: &str, v: Value) {
    let mut o = llm_opts(app, id);
    if v.is_null() || v.as_array().is_some_and(|a| a.is_empty()) {
        o.remove(key);
    } else {
        o.insert(key.to_owned(), v);
    }
    graph::set_param(app, id, "llm", if o.is_empty() { Value::Null } else { Value::Object(o) });
}

/// The types there are.
const TYPES: &[&str] = &["bf16", "fp16", "int8", "fp8", "int4"];
/// korat-llm's activations each weight type pairs with (experts have no fp16).
fn llm_a_for(stage: &str, w: &str) -> &'static [&'static str] {
    let dense = stage != "experts";
    match (w, dense) {
        ("int8", true) => &["fp16", "int8"],
        ("int8", false) => &["int8"],
        ("fp8", true) => &["fp16", "fp8"],
        ("fp8", false) => &["fp8"],
        ("int4", true) => &["fp16", "int8", "fp8", "int4"],
        ("int4", false) => &["int8", "fp8", "int4"],
        _ => &[],
    }
}

/// One choice among `options` after a default ("" = the default).
fn choice(key: (u64, String), default: &str, options: &[&str], current: &str, on: impl Fn(&mut App, String) + 'static) -> E {
    let mut labels: Vec<Arc<str>> = vec![crate::i18n::tr(default)];
    labels.extend(options.iter().map(|o| Arc::from(*o)));
    let selected = options.iter().position(|o| *o == current).map(|i| i + 1).unwrap_or(0);
    let values: Vec<String> = options.iter().map(|o| (*o).to_owned()).collect();
    select(("korat-llm-prec", key), labels, selected, move |app: &mut App, at| on(app, if at == 0 { String::new() } else { values[at - 1].clone() }))
}

/// A whole number of korat-llm's options (empty = its default, the placeholder).
fn llm_number(app: &App, id: u64, key: &'static str, label: &str, tip: &str, default: u32) -> E {
    let value = llm_opts(app, id).get(key).and_then(Value::as_f64).map(|v| (v as i64).to_string()).unwrap_or_default();
    let f = field::<App>(("korat-llm-num", id, key), value)
        .ty(CAPTION)
        .ph(default.to_string())
        .on_change(move |app, v| {
            let v = v.trim();
            set_llm_opt(app, id, key, v.parse::<u32>().map(|x| json!(x)).unwrap_or(Value::Null));
        })
        .on_blur(|app, _| graph::save(app))
        .build();
    prow(label.to_owned(), Some(crate::i18n::tr(tip).to_string()), f)
}

/// Whether a node's language model runs on korat-llm, with settings of its own (a single file runs on the image engine).
pub fn runs_llm(app: &App, n: &graph::Node) -> bool {
    let files = |k: &str| app.conn.models[k].as_array().is_some_and(|a| !a.is_empty());
    let llm = if n.model.name.is_empty() { files("llm") || !files("text_encoders") } else { n.model.list == "llm" };
    llm && graph::def(n.op).opens(graph::Opens::Precision).is_some()
}

/// A text generation node's korat-llm settings: W / A of the dense layers, the routed experts (MoE models), the
/// output head and the encoder of its pictures (models that have one), and the speed-ups (the three that change rounding, then batch and chunk sizes). Empty = korat-llm's
/// default; a change starts korat-llm again on the next run.
fn llm_editor(app: &App, id: u64) -> E {
    let t = theme();
    let entry = app.graph.node(id).and_then(|n| graph::model_of(app, n));
    let moe = entry.is_none_or(|e| e["experts"] == true);
    let speeds = |name: &str| entry.is_none_or(|e| e["lossy"].as_array().is_some_and(|l| l.iter().any(|x| x == name)));
    let mut body = col().key(("korat-advanced", id)).w_full().px(18.0).py(10.0).gap(4.0);
    let name = entry.and_then(|e| e["name"].as_str()).map(str::to_owned).unwrap_or_else(|| crate::i18n::tr("没有模型").to_string());
    body = body.child(raw_text(format!("korat-llm · {name}")).ty(CAPTION).color(t.text_secondary).ellipsis());
    body = body.child(text("精度").ty(BODY_STRONG).color(t.text_primary).pt(6.0));
    let tower = entry.is_some_and(|e| e["tower"] == true);
    let stages = [("dense", "稠密层", true), ("experts", "专家", moe), ("head", "输出头", true), ("vision", "视觉编码器", tower)];
    for (stage, label, _) in stages.into_iter().filter(|s| s.2) {
        let wk = format!("{stage}.w");
        let ak = format!("{stage}.a");
        let w = precision_of(app, id, &wk);
        let a = precision_of(app, id, &ak);
        // (a GGUF file's weights stay as they are unless a type is chosen: which ones it can be, and the activations its own go with)
        let own = entry.filter(|_| stage != "vision").and_then(|e| e["w"].as_array().zip(e["a"].as_array()));
        let ws: Vec<&str> = TYPES.iter().copied().filter(|x| stage != "experts" || *x != "fp16").filter(|x| own.is_none_or(|(w, _)| w.iter().any(|v| v == x))).collect();
        let gguf = own.is_some();
        let wsel = choice((id, wk.clone()), if gguf { "原格式" } else { "默认" }, &ws, &w, move |app, v| {
            // (an activation the new weights do not pair with goes back to the default)
            let a = precision_of(app, id, &ak);
            if !a.is_empty() && !(gguf && v.is_empty()) && !llm_a_for(stage, &v).contains(&a.as_str()) {
                set_precision(app, id, &ak, String::new());
            }
            set_precision(app, id, &wk, v);
        });
        let a_opts = if gguf && w.is_empty() { &["int8"] } else { llm_a_for(stage, &w) };
        let a_default = if gguf && w.is_empty() { "默认（16 位）".to_owned() } else if w.is_empty() || w == "bf16" || w == "fp16" { "默认".to_owned() } else { "默认（bf16）".to_owned() };
        let ak2 = format!("{stage}.a");
        let asel = choice((id, ak2.clone()), &a_default, a_opts, &a, move |app, v| set_precision(app, id, &ak2, v));
        body = body.child(prow(label, None, w_and_a((!ws.is_empty()).then_some(wsel), asel)));
    }
    body = body.child(text("加速").ty(BODY_STRONG).color(t.text_primary).pt(10.0));
    let count = |k: &str| entry.and_then(|e| e[k].as_u64()).unwrap_or(0);
    let words = |k: &str| -> Vec<&str> { entry.and_then(|e| e[k].as_array()).into_iter().flatten().filter_map(Value::as_str).collect() };
    let set = |k: &str| llm_opts(app, id).get(k).and_then(Value::as_str).unwrap_or("").to_owned();
    // (a model with a layer that guesses the next tokens, or with a drafter beside it: as many as pay, none, or so many)
    let drafters: Vec<(String, String)> = entry.and_then(|e| e["drafters"].as_array()).into_iter().flatten().filter_map(|d| Some((d["name"].as_str()?.to_owned(), d["path"].as_str()?.to_owned()))).collect();
    // (a drafter guesses its block; a backend that does not say how many: seven)
    let block = entry.and_then(|e| e["drafters"].as_array()).into_iter().flatten().map(|d| d["guesses"].as_u64().unwrap_or(7)).max().unwrap_or(0);
    if count("guesses") > 0 || !drafters.is_empty() {
        let ways = (1..=count("guesses")).map(|n| ("mtp", n)).chain((1..=block).map(|n| ("dflash", n)));
        let of: Vec<String> = std::iter::once("off".to_owned()).chain(ways.clone().map(|(w, n)| format!("{w}:{n}"))).collect();
        // (with a drafter the two are told apart)
        let said = |(w, n): (&str, u64)| Arc::from(match w { _ if drafters.is_empty() => n.to_string(), "mtp" => format!("MTP {n}"), _ => format!("DFlash {n}") });
        let labels: Vec<Arc<str>> = ["自动", "关"].map(crate::i18n::tr).into_iter().chain(ways.map(said)).collect();
        let selected = of.iter().position(|x| *x == set("spec")).map_or(0, |i| i + 1);
        let sel = select(("korat-llm-spec", id), labels, selected, move |app: &mut App, at| {
            set_llm_opt(app, id, "spec", if at == 0 { Value::Null } else { json!(of[at - 1]) });
            graph::save(app);
        });
        body = body.child(prow("推测解码（Token）", Some(crate::i18n::tr("模型的 MTP 层或草稿模型（DFlash）先猜后面几个 Token，再一起验证；结果不变").to_string()), sel));
    }
    // (several drafters fit: which)
    if drafters.len() > 1 && !set("spec").starts_with("mtp") && set("spec") != "off" {
        let labels: Vec<Arc<str>> = std::iter::once(crate::i18n::tr("自动")).chain(drafters.iter().map(|d| Arc::from(d.0.as_str()))).collect();
        let selected = drafters.iter().position(|d| d.1 == set("spec_file")).map_or(0, |i| i + 1);
        let paths: Vec<String> = drafters.into_iter().map(|d| d.1).collect();
        let sel = select(("korat-llm-drafter", id), labels, selected, move |app: &mut App, at| {
            set_llm_opt(app, id, "spec_file", if at == 0 { Value::Null } else { json!(paths[at - 1]) });
            graph::save(app);
        });
        body = body.child(prow("草稿模型", None, sel));
    }
    // (what its keys and values are kept in, and where)
    if !words("kv_formats").is_empty() {
        let sel = choice((id, "kv.w".into()), "默认", &words("kv_formats"), &precision_of(app, id, "kv.w"), move |app, v| set_precision(app, id, "kv.w", v));
        body = body.child(prow("KV 缓存精度", None, sel));
    }
    if words("kv_places").len() > 1 {
        let of: Vec<String> = words("kv_places").into_iter().map(str::to_owned).collect();
        let labels: Vec<Arc<str>> = std::iter::once(crate::i18n::tr("默认")).chain(of.iter().map(|x| crate::i18n::tr(if x == "ram" { "内存" } else { "显存" }))).collect();
        let selected = of.iter().position(|x| *x == set("kv")).map_or(0, |i| i + 1);
        let sel = select(("korat-llm-kv", id), labels, selected, move |app: &mut App, at| {
            set_llm_opt(app, id, "kv", if at == 0 { Value::Null } else { json!(of[at - 1]) });
            graph::save(app);
        });
        body = body.child(prow("KV 缓存位置", Some(crate::i18n::tr("放在内存里能用更长的上下文，慢一些").to_string()), sel));
    }
    let lossy: Vec<String> = llm_opts(app, id).get("lossy").and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_str).map(str::to_owned).collect()).unwrap_or_default();
    let mut tog: Vec<(&'static str, &str, &str)> = Vec::new();
    if speeds("moe-bf16") {
        tog.push(("moe-bf16", "专家输出 bf16", "MoE 专家的输出先舍入到 bf16 再加权求和，大批量预填充更快；结果不再逐位相同"));
    }
    // (on the model's loader, where the library in use has it there)
    if speeds("gdn-fp16") && graph::def(graph::Op::LoadTe).widget("rounding").is_none() {
        tog.push(("gdn-fp16", "DeltaNet fp16", "Gated DeltaNet 分块递推的三个大矩阵乘用 fp16 计算，预填充更快；结果不再逐位相同"));
    }
    for (name, label, tip) in tog {
        let on = lossy.iter().any(|x| x == name);
        let sw = switch(on, move |app: &mut App| {
            let mut l: Vec<String> = llm_opts(app, id).get("lossy").and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_str).map(str::to_owned).collect()).unwrap_or_default();
            if l.iter().any(|x| x == name) {
                l.retain(|x| x != name);
            } else {
                l.push(name.to_owned());
            }
            set_llm_opt(app, id, "lossy", json!(l));
            graph::save(app);
            repaint();
        });
        // (the switch first: its words take the row)
        body = body.child(row().w_full().min_h(32.0).items_center().gap(10.0).child(sw).child(text(label).ty(CAPTION).color(t.text_secondary).tip(crate::i18n::tr(tip))));
    }
    body = body.child(llm_number(app, id, "slots", "最大并发数", "最多同时生成的序列数，其余的排队", 4));
    body = body.child(llm_number(app, id, "chunk", "预填充分块", "预填充时每步最多处理的 token 数", 2048));
    body = body.child(llm_number(app, id, "decode_chunk", "解码时预填充分块", "有序列在解码时，每步最多预填充的 token 数：越小解码越平稳，0 与预填充分块相同", 512));
    col().w_full().h_full().scroll_y().child(body)
}

/// The editor of a language model's settings: korat-llm's, or the activation types of one that runs on the image engine (its weights are as the
/// file has them).
pub fn editor(app: &mut App, id: u64) -> E {
    let Some(n) = app.graph.node(id) else {
        return div();
    };
    if runs_llm(app, n) {
        return llm_editor(app, id);
    }
    let stages = graph::def(n.op).opens(graph::Opens::Precision).map_or(&[][..], |m| m.stages);
    let mut body = col().key(("korat-advanced", id)).w_full().px(18.0).py(10.0).gap(4.0);
    for stage in stages {
        let key = format!("{stage}.a");
        let sel = choice((id, key.clone()), "默认", TYPES, &precision_of(app, id, &key), move |app, v| set_precision(app, id, &key, v));
        body = body.child(prow(if *stage == "te" { "文本编码器" } else { "视觉编码器" }, None, w_and_a(None, sel)));
    }
    col().w_full().h_full().scroll_y().child(body)
}

/// How strengths by block are written.
const BLOCKS_FORM: &str = "0-9: 0.5, 10: 0";

/// What each LoRA of a loader has besides its strength: the parts of the model it works on, when.
pub fn loras(app: &App, id: u64) -> E {
    let Some(n) = app.graph.node(id) else { return div() };
    let mut body = col().key(("korat-loras", id)).w_full().px(18.0).py(10.0).gap(4.0);
    let of: Vec<&(graph::W, graph::More)> = graph::def(n.op).more.iter().flat_map(|m| m.row).filter(|(_, m)| !n.lacks.contains(graph::of_row(m.key))).collect();
    for (row_, (file, strength)) in n.loras().into_iter().enumerate() {
        let name = graph::file_label(&file).rsplit('/').next().unwrap_or(&file).trim_end_matches(".safetensors").to_owned();
        body = body.child(heading(&name, format!("{strength}"), None));
        for (w, m) in &of {
            let (w, key) = (*w, m.key);
            let start = w.default_value();
            let now = graph::lora_has(n, row_, key);
            if matches!(w, graph::W::Toggle { .. }) {
                let on = now.as_bool().or(start.as_bool()).unwrap_or(false);
                let flip = switch(on, move |app: &mut App| {
                    graph::set_lora_has(app, id, row_, key, json!(!on));
                    graph::save(app);
                    repaint();
                });
                body = body.child(prow(crate::i18n::tr(w.label()).to_string(), None, flip));
                continue;
            }
            let shown = if now.is_null() { String::new() } else { crate::form::num_text(now) };
            // (empty: as it starts, or what its label says of that)
            let label = crate::i18n::tr(w.label());
            let (name, rest) = graph::name_and_rest(&label);
            let empty = if key == "blocks" { BLOCKS_FORM.to_owned() } else { rest.map_or_else(|| crate::form::num_text(&start), str::to_owned) };
            let f = field::<App>(("korat-lora-has", id, row_, key), shown)
                .ty(CAPTION)
                .ph(empty)
                .on_change(move |app, v| {
                    let v = v.trim();
                    let set = match w {
                        _ if v.is_empty() => Some(Value::Null),
                        graph::W::Float { min, max, .. } | graph::W::Int { min, max, .. } => v.parse::<f64>().ok().map(|x| json!(x.clamp(min, max))),
                        _ => Some(json!(v)),
                    };
                    if let Some(set) = set {
                        graph::set_lora_has(app, id, row_, key, set);
                    }
                })
                .on_blur(|app, _| graph::save(app))
                .build();
            body = body.child(prow(name.into_owned(), None, f));
        }
    }
    col().w_full().h_full().scroll_y().child(body)
}
