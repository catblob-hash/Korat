//! A generation node's precision and acceleration, beyond what the node shows: W / A per stage (and attention), the
//! acceleration's grouped fields over its preset, and its finest form written by hand — a cache threshold per DiT
//! block as a bar chart (painted with the brush value, by height, or back to 0) beside its list as text, a plan per
//! sampling step as a row of cells (clicked through c → a → r, or f → r → n) beside its letters as text. Until the
//! finest form is written the node sends its grouped fields, and the chart and cells show what those (over the preset)
//! stand for, block by block and step by step: painting starts from that. Empty = the backend's default: nothing here
//! changes what the family's default does unless it is set.

use std::sync::Arc;

use super::el::*;
use fluent::theme::*;
use fluent::{Rect, Ui, rect};
use serde_json::{Value, json};

use crate::accel::{self, CACHE_PLAN, CFG_PLAN};
use crate::app::App;
use crate::form::{ACCEL_FIELDS, Dep};
use crate::graph;

use super::widgets::{E, note, prow, segmented};

/// Room for the block numbers under the bars, and beside them for the scale.
const AXIS_H: f32 = 18.0;
const SCALE_W: f32 = 34.0;

/// The thresholds a node sends block by block (its own, else what its grouped fields mean), and whether they are its
/// own.
fn blocks_now(app: &App, id: u64, l: usize) -> (Vec<f64>, bool) {
    let Some(n) = app.graph.node(id) else {
        return (Vec::new(), false);
    };
    match n.params.get("cache.blocks").and_then(Value::as_array).filter(|a| !a.is_empty()) {
        Some(a) => {
            let mut v: Vec<f64> = a.iter().map(|x| x.as_f64().unwrap_or(0.0)).collect();
            if l > 0 {
                v.resize(l, 0.0);
            }
            (v, true)
        }
        None => (accel::blocks_of(&graph::grouped_accel(app, id)["cache"], l), false),
    }
}

/// The plan a node sends step by step (its own, else what its grouped fields mean), and whether it is its own.
fn plan_now(app: &App, id: u64, n_steps: usize, cfg: bool) -> (String, bool) {
    let Some(n) = app.graph.node(id) else {
        return (String::new(), false);
    };
    match n.params.get(if cfg { "cfg.steps" } else { "cache.steps" }).and_then(Value::as_str).filter(|s| !s.is_empty()) {
        Some(p) => (p.chars().chain(std::iter::repeat(if cfg { 'f' } else { 'c' })).take(n_steps.max(p.chars().count())).collect(), true),
        None => {
            let a = graph::grouped_accel(app, id);
            (if cfg { accel::cfg_plan(&a["cfg"], n_steps) } else { accel::cache_plan(&a["cache"], n_steps) }, false)
        }
    }
}

fn set_blocks(app: &mut App, id: u64, blocks: Option<Vec<f64>>) {
    graph::set_param(app, id, "cache.blocks", blocks.map(|b| json!(b)).unwrap_or(Value::Null));
}

fn set_plan(app: &mut App, id: u64, plan: Option<String>, cfg: bool) {
    graph::set_param(app, id, if cfg { "cfg.steps" } else { "cache.steps" }, plan.map(Value::String).unwrap_or(Value::Null));
}

/// The scale of the chart: the smallest of a few that shows every bar (and the brush).
fn top_of(blocks: &[f64], brush: f64) -> f64 {
    let most = blocks.iter().copied().fold(brush, f64::max);
    [0.3, 0.6, 1.5, 3.0, 10.0].into_iter().find(|t| most <= *t).unwrap_or(10.0)
}

/// The bars' area inside the chart's rectangle.
fn plot(r: Rect) -> Rect {
    rect(r.x + SCALE_W, r.y + 6.0, (r.w - SCALE_W - 6.0).max(10.0), (r.h - AXIS_H - 8.0).max(10.0))
}

fn paint_bars(app: &mut App, ui: &mut Ui<'_>, r: Rect, id: u64, l: usize) {
    let t = theme();
    let (blocks, own) = blocks_now(app, id, l);
    let top = top_of(&blocks, app.graph.brush);
    let p = plot(r);
    ui.fill(r, 8.0, t.control_fill);
    let ty = FINE;
    for k in 0..=3 {
        let v = top * k as f64 / 3.0;
        let y = p.bottom() - p.h * k as f32 / 3.0;
        ui.fill(rect(p.x, y.floor(), p.w, 1.0), 0.0, t.divider);
        ui.label_right(p.x - 6.0, y - ty.line * 0.5, &accel::num(v), &ty, t.text_tertiary);
    }
    if l == 0 {
        return;
    }
    let bw = p.w / l as f32;
    let gap = if bw > 6.0 { 1.5 } else { 0.5 };
    let color = if own { t.accent } else { t.accent.fade(0.45) };
    for (i, v) in blocks.iter().enumerate() {
        let x = p.x + i as f32 * bw;
        if i == 0 {
            // (the first block always runs: the change is measured after it)
            ui.fill(rect(x + gap, p.y, (bw - gap * 2.0).max(1.0), p.h), 2.0, t.subtle_hover);
            continue;
        }
        if *v > 0.0 {
            let h = (p.h * (*v / top) as f32).clamp(2.0, p.h);
            ui.fill(rect(x + gap, p.bottom() - h, (bw - gap * 2.0).max(1.0), h), 2.0, color);
        }
    }
    // block numbers every few bars
    let every = [1usize, 2, 5, 10, 20].into_iter().find(|e| bw * *e as f32 >= 22.0).unwrap_or(20);
    for i in (0..l).step_by(every) {
        let x = p.x + (i as f32 + 0.5) * bw;
        let s = i.to_string();
        let w = ui.measure(&s, &ty);
        ui.label(x - w * 0.5, p.bottom() + 4.0, &s, &ty, t.text_tertiary);
    }
    // the bar under the pointer
    if let Some((x, y)) = ui.input.pointer
        && p.contains(x, y)
    {
        let i = (((x - p.x) / bw) as usize).min(l - 1);
        let words = crate::i18n::tr(&if i == 0 { "块 0：总是计算".to_owned() } else { format!("块 {i}：{}", accel::num(blocks[i])) });
        let w = ui.measure(&words, &CAPTION) + 12.0;
        let bx = (x + 12.0).min(r.right() - w - 4.0);
        ui.card(rect(bx, p.y + 2.0, w, CAPTION.line + 8.0), 5.0, t.layer, t.card_stroke);
        ui.label(bx + 6.0, p.y + 6.0, &words, &CAPTION, t.text_primary);
        ui.fill(rect(p.x + i as f32 * bw, p.y, bw, p.h), 0.0, t.text_primary.fade(0.05));
        repaint();
    }
}

/// A press or drag on the chart: the bar under it takes the brush value, the height, or 0.
fn paint_event(app: &mut App, ev: PointerEvent, id: u64, l: usize) {
    if l == 0 || matches!(ev.phase, Phase::Up) {
        if matches!(ev.phase, Phase::Up) {
            graph::save(app);
        }
        return;
    }
    let p = plot(ev.rect);
    let bw = p.w / l as f32;
    let i = ((ev.x - p.x) / bw).floor();
    if i < 1.0 || i >= l as f32 {
        return;
    }
    let (mut blocks, _) = blocks_now(app, id, l);
    let value = match app.graph.brush_mode {
        1 => {
            let top = top_of(&blocks, app.graph.brush);
            let v = top * ((p.bottom() - ev.y) / p.h).clamp(0.0, 1.0) as f64;
            (v / 0.005).round() * 0.005
        }
        2 => 0.0,
        _ => app.graph.brush,
    };
    blocks[i as usize] = (value * 10000.0).round() / 10000.0;
    blocks[0] = 0.0;
    set_blocks(app, id, Some(blocks));
    repaint();
}

/// A row of step cells, each clicked to its next letter.
fn plan_cells(id: u64, plan: &str, own: bool, cfg: bool) -> E {
    let t = theme();
    let allowed = if cfg { CFG_PLAN } else { CACHE_PLAN };
    let mut cells = row().w_full().gap(2.0).wrap().gap_y(2.0);
    let chars: Vec<char> = plan.chars().collect();
    for (i, c) in chars.iter().copied().enumerate() {
        let (bg, fg) = match c {
            'a' | 'f' => (t.accent.fade(if own { 0.9 } else { 0.45 }), t.text_on_accent),
            'r' => (t.caution.fade(if own { 0.85 } else { 0.45 }), t.text_on_accent),
            _ => (t.control_fill, t.text_secondary),
        };
        let whole = chars.clone();
        cells = cells.child(
            col()
                .key(("korat-accel-cell", id, cfg, i))
                .w(26.0)
                .h(34.0)
                .radius(5.0)
                .bg(bg)
                .border(t.control_stroke)
                .center()
                .hover_bg(bg.mix(t.text_primary, 0.12))
                .tip(format!("第 {} 步：{}", i + 1, letter_words(c, cfg)))
                .child(text(c.to_string()).ty(CAPTION_STRONG).color(fg))
                .child(text((i + 1).to_string()).ty(FINE).color(fg.fade(0.7)))
                .on_click(move |app: &mut App| {
                    let mut p = whole.clone();
                    p[i] = accel::cycle(p[i], allowed);
                    set_plan(app, id, Some(p.into_iter().collect()), cfg);
                    graph::save(app);
                    repaint();
                }),
        );
    }
    cells
}

fn letter_words(c: char, cfg: bool) -> &'static str {
    match (c, cfg) {
        ('c', false) => "计算（不复用）",
        ('a', false) => "自动（变化小于阈值才复用）",
        ('r', false) => "强制复用（有缓存就用）",
        ('f', true) => "跑负向",
        ('r', true) => "复用上次的负向差值",
        ('n', true) => "不跑负向（只正向）",
        _ => "",
    }
}

/// A text field holding the finest values as typed: read back on Enter or when it loses focus.
fn text_field(key: (&'static str, u64), value: String, placeholder: &'static str, read: impl Fn(&mut App, &str) -> Result<(), String> + Clone + 'static) -> E {
    let err = use_state((key.0, key.1, "err"), String::new);
    let (e1, e2) = (err.clone(), err.clone());
    let (r1, r2) = (read.clone(), read);
    let f = field::<App>(key, value)
        .ty(MONO_SMALL)
        .ph(placeholder)
        .on_submit(move |app, s| {
            e1.set(r1(app, &s).err().unwrap_or_default());
            graph::save(app);
            repaint();
        })
        .on_blur(move |app, s| {
            e2.set(r2(app, &s).err().unwrap_or_default());
            graph::save(app);
            repaint();
        })
        .build();
    let words = err.get();
    let mut out = col().w_full().gap(2.0).child(f);
    if !words.is_empty() {
        out = out.child(text(words).ty(FINE).color(theme().critical));
    }
    out
}

fn heading(title: &str, words: String, own: bool) -> E {
    let t = theme();
    row()
        .w_full()
        .gap(8.0)
        .items_center()
        .pt(10.0)
        .child(text(title.to_owned()).ty(BODY_STRONG).color(t.text_primary))
        .child(row().h(20.0).px(7.0).items_center().radius(10.0).bg(if own { t.accent.fade(0.15) } else { t.subtle_hover }).child(text(if own { "自定义" } else { "跟分组设置" }).ty(FINE).color(if own { t.accent_text } else { t.text_secondary })))
        .child(text(words).ty(CAPTION).color(t.text_secondary).ellipsis().flex1().min_w(0.0))
}

/// A plan section (the cache's or the guidance's): its cells, its letters, start-from and back-to buttons.
fn plan_section(app: &App, id: u64, n_steps: usize, cfg: bool) -> E {
    let t = theme();
    let (plan, own) = plan_now(app, id, n_steps, cfg);
    let allowed = if cfg { CFG_PLAN } else { CACHE_PLAN };
    let title = if cfg { "逐步计划（CFG）" } else { "逐步计划（缓存）" };
    let legend = if cfg {
        "f 跑负向 · r 复用上次的负向差值 · n 只跑正向；写了就代替起点 / 终点 / 每 N 步，计划之后的步跑负向"
    } else {
        "c 计算 · a 变化小于阈值才复用（最多连续复用照样有效） · r 有缓存就复用；写了就代替复用起点 / 终点，计划之后的步都计算"
    };
    let read = move |app: &mut App, s: &str| -> Result<(), String> {
        let p = accel::parse_plan(s, allowed)?;
        set_plan(app, id, (!p.is_empty()).then_some(p), cfg);
        Ok(())
    };
    let shown = if own { plan.clone() } else { String::new() };
    let buttons = row()
        .gap(6.0)
        .child(button("按分组设置生成").tip("把现在的分组设置（和预设）展开成逐步计划，再改").on_click(move |app: &mut App| {
            let a = graph::grouped_accel(app, id);
            let p = if cfg { accel::cfg_plan(&a["cfg"], n_steps) } else { accel::cache_plan(&a["cache"], n_steps) };
            set_plan(app, id, Some(p), cfg);
            graph::save(app);
            repaint();
        }))
        .child(button("清除（回到分组设置）").disabled(!own).when(own, |e| {
            e.on_click(move |app: &mut App| {
                set_plan(app, id, None, cfg);
                graph::save(app);
                repaint();
            })
        }));
    col()
        .w_full()
        .gap(6.0)
        .child(heading(title, format!("{n_steps} 步 · {}", accel::plan_words(&plan, cfg)), own))
        .child(plan_cells(id, &plan, own, cfg))
        .child(row().w_full().gap(8.0).items_start().child(div().flex1().min_w(0.0).child(text_field(("korat-accel-plan", id), shown, if cfg { "f*10 n*20" } else { "c*6 a*24" }, read))).child(buttons))
        .child(text(legend).ty(FINE).color(t.text_tertiary))
}

/// The block section: the chart, its tools, its list.
fn block_section(app: &App, id: u64, l: usize) -> E {
    let t = theme();
    let (blocks, own) = blocks_now(app, id, l);
    let words = if l == 0 { "不知道这个 DiT 有几块（连上后端、读到模型列表后才有）".to_owned() } else { format!("{l} 块 · {}", accel::blocks_words(&blocks)) };
    let mode = app.graph.brush_mode as usize;
    let brush = accel::num(app.graph.brush);
    let brush_field = field::<App>("korat-accel-brush", brush)
        .ty(MONO_SMALL)
        .align_end()
        .on_change(|app, s| {
            if let Ok(v) = s.trim().parse::<f64>()
                && (0.0..=10.0).contains(&v)
            {
                app.graph.brush = v;
                repaint();
            }
        })
        .build();
    let tools = row()
        .w_full()
        .gap(8.0)
        .items_center()
        .wrap()
        .gap_y(6.0)
        .child(div().w(250.0).child(segmented("korat-accel-mode", &["刷成这个值", "按高度画", "擦成 0"], mode, |app: &mut App, i| {
            app.graph.brush_mode = i as u8;
            repaint();
        })))
        .child(text("值").ty(CAPTION).color(t.text_secondary))
        .child(div().w(64.0).child(brush_field))
        .child(spacer())
        .child(button("按分组设置生成").tip("把现在的分组设置（阈值、前段 / 后段块数，和预设）展开成每块一个阈值，再改").on_click(move |app: &mut App| {
            let b = accel::blocks_of(&graph::grouped_accel(app, id)["cache"], l);
            set_blocks(app, id, (l > 0).then_some(b));
            graph::save(app);
            repaint();
        }))
        .child(button("清除（回到分组设置）").disabled(!own).when(own, |e| {
            e.on_click(move |app: &mut App| {
                set_blocks(app, id, None);
                graph::save(app);
                repaint();
            })
        }));
    let chart = div()
        .key(("korat-accel-chart", id))
        .w_full()
        .h(210.0)
        .cursor(fluent::ui::CursorKind::Crosshair)
        .on_pointer(move |app: &mut App, ev| paint_event(app, ev, id, l))
        .child(custom::<App>(move |app, ui, r| paint_bars(app, ui, r, id, l)).absolute().inset(0.0).pass_through());
    let read = move |app: &mut App, s: &str| -> Result<(), String> {
        let b = accel::parse_blocks(s)?;
        if l > 0 && !b.is_empty() && b.len() != l {
            return Err(format!("写了 {} 个，这个 DiT 有 {l} 块（每块一个）", b.len()));
        }
        set_blocks(app, id, (!b.is_empty()).then_some(b));
        Ok(())
    };
    let shown = if own { accel::blocks_text(&blocks) } else { String::new() };
    col()
        .w_full()
        .gap(6.0)
        .child(heading("逐块阈值", words, own))
        .child(tools)
        .child(chart)
        .child(text_field(("korat-accel-blocks", id), shown, "0*2, 0.12*38, 0*2", read))
}

// ---------------------------------------------------------------- precision

fn stage_name(stage: &str) -> &str {
    match stage {
        "te" => "文本编码器",
        "vision" => "视觉塔",
        "dit" => "DiT",
        "vae" => "VAE",
        other => other,
    }
}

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

fn precision_select(app: &App, id: u64, key: String, options: &[&str], default: String) -> E {
    let current = precision_of(app, id, &key);
    let mut labels: Vec<Arc<str>> = vec![Arc::from(format!("默认（{default}）"))];
    labels.extend(options.iter().map(|o| Arc::from(*o)));
    let selected = options.iter().position(|o| *o == current).map(|i| i + 1).unwrap_or(0);
    let values: Vec<String> = options.iter().map(|o| (*o).to_owned()).collect();
    select(("korat-prec", id, key.clone()), labels, selected, move |app: &mut App, at| {
        set_precision(app, id, &key, if at == 0 { String::new() } else { values[at - 1].clone() });
    })
}

/// W / A of the loader's stages (`mine`) its family lists, and the DiT's attention: the node's own choice, else the
/// family's default.
fn precision_section(app: &App, id: u64, dep: Dep<'_>, mine: &[&str], attention: bool) -> E {
    let t = theme();
    let mut block = col().w_full().gap(2.0).child(text("精度").ty(BODY_STRONG).color(t.text_primary).pt(6.0));
    let all = dep.stages();
    if all.is_empty() {
        return block.child(note("选了模型（并连上后端）后，这里按模型系列列出每个阶段的权重 / 激活精度。"));
    }
    let stages: Vec<&str> = all.into_iter().filter(|s| mine.contains(s)).collect();
    if stages.is_empty() && !attention {
        return block.child(note(format!("{} 的这个模型没有可选的精度。", dep.family_name())));
    }
    let types = dep.types();
    for stage in stages {
        let mut pair = row().w_full().gap(6.0).items_center();
        for part in ["w", "a"] {
            let key = format!("{stage}.{part}");
            let default = dep.default_precision(&key);
            pair = pair.child(row().flex1().min_w(0.0).gap(4.0).items_center().child(text(part.to_uppercase()).ty(FINE_STRONG).color(t.text_tertiary)).child(div().flex1().min_w(0.0).child(precision_select(app, id, key, &types, default))));
        }
        block = block.child(prow(stage_name(stage), None, pair));
    }
    let attention = if attention { dep.attention() } else { Vec::new() };
    if !attention.is_empty() {
        block = block.child(prow("DiT 注意力", None, precision_select(app, id, "attn".into(), &attention, dep.default_precision("attn"))));
    }
    block.child(note("W 是权重，A 是激活。W 只作用于 16 位模型，加载时转换（换 W 会重新加载）；量化模型保持原格式。默认 = 这个模型系列的默认值。"))
}

// ---------------------------------------------------------------- grouped acceleration

/// The grouped acceleration fields over the node's preset (empty = the preset's value, shown as the placeholder).
fn grouped_section(app: &App, id: u64, dep: Dep<'_>, cache_ok: bool, cfg_ok: bool) -> E {
    let t = theme();
    let Some(n) = app.graph.node(id) else {
        return div();
    };
    let label = n.text("accel");
    let preset = match crate::accel::preset_key(&label) {
        "" => dep.default_accel_preset(),
        k => k.to_owned(),
    };
    let mut block = col().w_full().gap(2.0).child(
        row()
            .w_full()
            .gap(8.0)
            .items_center()
            .pt(10.0)
            .child(text("加速（分组设置）").ty(BODY_STRONG).color(t.text_primary))
            .child(text(format!("预设：{}（在节点的「有损加速」里换）", if label.is_empty() { "默认".to_owned() } else { label })).ty(CAPTION).color(t.text_secondary)),
    );
    let mut grid = row().w_full().wrap().gap(8.0).gap_y(2.0);
    for (field_key, field_label, need) in ACCEL_FIELDS {
        if (*need == 0 && !cache_ok) || (*need == 1 && !cfg_ok) {
            continue;
        }
        let key = *field_key;
        let value = n.params.get(key).filter(|v| v.is_number()).map(crate::form::num_text).unwrap_or_default();
        let f = field::<App>(("korat-accel-field", id, key), value)
            .ty(CAPTION)
            .ph(dep.accel_value(&preset, key))
            .on_change(move |app, v| {
                let v = v.trim();
                let val = if v.is_empty() { Value::Null } else { v.parse::<f64>().map(|f| json!(f)).unwrap_or(Value::Null) };
                graph::set_param(app, id, key, val);
            })
            .on_blur(|app, _| graph::save(app))
            .build();
        grid = grid.child(div().w(250.0).child(prow(*field_label, dep.accel_doc(key).map(str::to_owned), f)));
    }
    block = block.child(grid);
    block.child(note("训练无关、不用新的量化格式，对任何微调都能用。缓存在两步之间变化小时复用中间各块的结果（阈值越大越快、细节变化越多）；CFG 终点之后只跑正向。"))
}

/// Where the loader's model runs. The backend runs one GPU per instance and does not report its devices yet, so this
/// only says so (device groups, and listing the activation types every chosen device computes natively, need it).
fn device_section() -> E {
    let t = theme();
    col().w_full().gap(2.0).child(text("设备").ty(BODY_STRONG).color(t.text_primary).pt(10.0)).child(note("现在都在实例用的那张 GPU 上跑。选设备组（多卡 NVLink / H2D 互联）、按所选设备只列它们原生能算的激活精度，要等后端报告设备和能力；还没做。"))
}

// ---------------------------------------------------------------- text generation on korat-llm

/// The korat-llm model folder a text generation node runs: the listed entry of its text encoder loader's choice (none
/// chosen: the first language model folder). None: a single file (it runs on the image engine), or not listed.
fn llm_entry(app: &App, id: u64) -> Option<&Value> {
    let models = &app.conn.models;
    let name = match app.graph.input_of(id, 0).and_then(|(from, _)| app.graph.node(from)) {
        Some(n) if n.op == graph::Op::LoadTe => n.text("te"),
        _ => String::new(),
    };
    if name.is_empty() {
        return models["llm"].as_array().and_then(|a| a.first());
    }
    crate::conn::model_entry(models, "llm", &name)
}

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

/// korat-llm's weight types per stage (experts have no fp16), and the activations each weight type pairs with.
const LLM_W: &[&str] = &["bf16", "fp16", "int8", "fp8", "int4"];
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

/// A text generation node's korat-llm settings: W / A of the dense layers, the routed experts (MoE models) and the
/// output head, and the speed-ups (the three that change rounding, then batch and chunk sizes). Empty = korat-llm's
/// default; a change starts korat-llm again on the next run.
fn llm_editor(app: &App, id: u64) -> E {
    let t = theme();
    let entry = llm_entry(app, id);
    let moe = entry.is_none_or(|e| e["format"].as_str().unwrap_or("").contains("moe"));
    let mut body = col().key(("korat-advanced", id)).w_full().px(18.0).py(10.0).gap(4.0);
    let name = entry.and_then(|e| e["name"].as_str()).map(str::to_owned).unwrap_or_else(|| crate::i18n::tr("不是 korat-llm 的模型目录").to_string());
    body = body.child(raw_text(format!("korat-llm · {name}")).ty(CAPTION).color(t.text_secondary).ellipsis());
    body = body.child(text("精度").ty(BODY_STRONG).color(t.text_primary).pt(6.0));
    let stages: &[(&str, &str)] = if moe { &[("dense", "稠密层"), ("experts", "专家"), ("head", "输出头")] } else { &[("dense", "稠密层"), ("head", "输出头")] };
    for (stage, label) in stages {
        let stage = *stage;
        let wk = format!("{stage}.w");
        let ak = format!("{stage}.a");
        let w = precision_of(app, id, &wk);
        let a = precision_of(app, id, &ak);
        let ws: Vec<&str> = LLM_W.iter().copied().filter(|x| stage != "experts" || *x != "fp16").collect();
        let wsel = choice((id, wk.clone()), "默认", &ws, &w, move |app, v| {
            // (an activation the new weights do not pair with goes back to the default)
            let a = precision_of(app, id, &ak);
            if !a.is_empty() && !llm_a_for(stage, &v).contains(&a.as_str()) {
                set_precision(app, id, &ak, String::new());
            }
            set_precision(app, id, &wk, v);
        });
        let a_opts = llm_a_for(stage, &w);
        let a_default = if w.is_empty() || w == "bf16" || w == "fp16" { "默认".to_owned() } else { "默认（bf16）".to_owned() };
        let ak2 = format!("{stage}.a");
        let asel = choice((id, ak2.clone()), &a_default, a_opts, &a, move |app, v| set_precision(app, id, &ak2, v));
        let mut pair = row().w_full().gap(6.0).items_center();
        for (part, sel) in [("W", wsel), ("A", asel)] {
            pair = pair.child(row().flex1().min_w(0.0).gap(4.0).items_center().child(raw_text(part).ty(FINE_STRONG).color(t.text_tertiary)).child(div().flex1().min_w(0.0).child(sel)));
        }
        body = body.child(prow(*label, None, pair));
    }
    body = body.child(text("加速").ty(BODY_STRONG).color(t.text_primary).pt(10.0));
    let lossy: Vec<String> = llm_opts(app, id).get("lossy").and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_str).map(str::to_owned).collect()).unwrap_or_default();
    let mut tog: Vec<(&'static str, &str, &str)> = Vec::new();
    if moe {
        tog.push(("moe-bf16", "专家输出 bf16", "MoE 专家的结果先存成 bf16 再加权求和（大批预填充更快）"));
    }
    tog.push(("gdn-fp16", "DeltaNet fp16", "Gated DeltaNet 分块递推的三个大乘法用 fp16 WMMA（预填充更快）"));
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
    body = body.child(note("这些开关会改变舍入，结果和默认不再逐位相同。"));
    body = body.child(llm_number(app, id, "slots", "同时生成", "最多同时生成几条（多了排队）", 4));
    body = body.child(llm_number(app, id, "chunk", "预填充块", "提示词每轮最多算多少 token", 2048));
    body = body.child(llm_number(app, id, "decode_chunk", "解码时预填充块", "有序列在解码时，每轮带多少提示词 token（小：解码更平稳；0：同预填充块）", 512));
    col().w_full().h_full().scroll_y().child(body)
}

/// The editor of a loader's precision (and a Load Model's acceleration), or a text generation node's korat-llm
/// settings.
pub fn editor(app: &mut App, id: u64) -> E {
    let t = theme();
    let Some(n) = app.graph.node(id) else {
        return div();
    };
    if n.op == graph::Op::TextGen {
        return llm_editor(app, id);
    }
    let (key, mine, what): (&str, &[&str], &str) = match n.op {
        graph::Op::LoadModel => ("dit", &["dit"], "模型"),
        graph::Op::LoadTe => ("te", &["te", "vision"], "文本编码器"),
        graph::Op::LoadVae => ("vae", &["vae"], "VAE"),
        _ => return div(),
    };
    let op = n.op;
    let fam = graph::node_family(app, n);
    let dep_v = app.family_desc(&fam).clone();
    let dep = Dep(&dep_v);
    let l = graph::node_blocks(app, id);
    let steps = graph::node_steps(app, id);
    let file = n.text(key);
    let file = if file.is_empty() { "自动".to_owned() } else { file };
    let mut body = col().key(("korat-advanced", id)).w_full().px(18.0).py(10.0).gap(4.0);
    // (a language model folder runs on korat-llm: its precision is the text generation node's)
    if op == graph::Op::LoadTe && crate::conn::model_entry(&app.conn.models, "llm", &n.text("te")).is_some() {
        return col().w_full().h_full().scroll_y().child(body.child(note("模型目录跑在 korat-llm 上：精度和加速在文本生成节点里设。")));
    }
    let head =
        if op == graph::Op::LoadModel { format!("{} · {file} · {steps} 步（接它的采样器的步数，没写就是默认）", crate::form::family_display(&fam)) } else { format!("{} · {what} {file}", crate::form::family_display(&fam)) };
    body = body.child(text(head).ty(CAPTION).color(t.text_secondary).ellipsis());
    body = body.child(precision_section(app, id, dep, mine, op == graph::Op::LoadModel));
    body = body.child(device_section());
    if op != graph::Op::LoadModel || fam == "ksr" {
        return col().w_full().h_full().scroll_y().child(body);
    }
    let (cache_ok, cfg_ok) = match fam.as_str() {
        "qwen" | "moss" | "krea" | "" => (true, true),
        "h3v" => (true, false),
        _ => (false, false),
    };
    if !cache_ok && !cfg_ok {
        body = body.child(note(format!("{} 用不上有损加速（没有可复用的，或者是几步的蒸馏模型）。", crate::form::family_display(&fam))));
        return col().w_full().h_full().scroll_y().child(body);
    }
    body = body.child(grouped_section(app, id, dep, cache_ok, cfg_ok));
    let eff = graph::node_accel(app, id);
    let sent =
        format!("发出去的：{} · 缓存计划 {} · CFG 计划 {}", accel::blocks_words(&accel::blocks_of(&eff["cache"], l)), accel::plan_words(&accel::cache_plan(&eff["cache"], steps), false), accel::plan_words(&accel::cfg_plan(&eff["cfg"], steps), true));
    body = body.child(text(sent).ty(CAPTION).color(t.text_tertiary).ellipsis());
    if cache_ok {
        body = body.child(block_section(app, id, l)).child(plan_section(app, id, steps, false));
    }
    if cfg_ok {
        body = body.child(plan_section(app, id, steps, true));
    }
    col().w_full().h_full().scroll_y().child(body)
}
