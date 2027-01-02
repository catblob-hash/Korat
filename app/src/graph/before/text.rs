//! The text, number, logic and list nodes of before 12-24.

use super::super::more::{ALL, GROW};
use super::growing;
use super::super::n_text::{self, Piece};
use super::*;

pub(super) const RENAMED: &[Renamed] = &[
    (Op::TextCase, "mode", &[("首字母大写", "句首大写"), ("每词首字母大写", "单词首字母大写")]),
    (Op::TextTrim, "mode", &[("两头", "两端")]),
    (Op::Resolution, "aspect_ratio", &[("1:1 方形", "1:1"), ("2:3 竖版照片", "2:3"), ("3:2 照片", "3:2"), ("3:4 竖版标准", "3:4"), ("4:3 标准", "4:3"), ("9:16 竖版宽屏", "9:16"), ("16:9 宽屏", "16:9"), ("21:9 超宽", "21:9")]),
];

/// Math Expression's and Format Text's inputs.
const LETTERS: [&str; 26] = ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m", "n", "o", "p", "q", "r", "s", "t", "u", "v", "w", "x", "y", "z"];
/// And's and Or's.
const VALUES: [&str; GROW] = ["值1", "值2", "值3", "值4", "值5", "值6", "值7", "值8"];
const PICTURES: [&str; 5] = ["图像1", "图像2", "图像3", "图像4", "图像5"];
const MASKS: [&str; GROW] = ["遮罩1", "遮罩2", "遮罩3", "遮罩4", "遮罩5", "遮罩6", "遮罩7", "遮罩8"];

pub(super) fn defs(v: &mut Vec<Def>) {
    use Ty::{Any, Bool as B, Image as I, Mask as M, Number as N, Text as T};
    let text = |key| W::Text { key, label: "", multiline: true, def: "" };
    let toggle = |key| W::Toggle { key, label: "", def: false };
    let int = |key| W::Int { key, label: "", min: -NUM_MAX, max: NUM_MAX, step: 1.0, def: 0.0 };
    let float = |key| W::Float { key, label: "", min: -NUM_MAX, max: NUM_MAX, step: 0.01, def: 0.0 };
    let combo = |key| W::Combo { key, label: "", src: Src::Fixed(&[]), def: "" };
    let out = |tys: &[Ty]| tys.iter().map(|t| slot_of("", *t)).collect::<Vec<_>>();
    let flags = || [toggle("case_insensitive"), toggle("multiline"), toggle("dotall")];
    v.push(was(Op::Text, "text", vec![opt("文本1", T), opt("文本2", T)], out(&[T]), vec![text("text"), toggle("split")]));
    v.push(was(Op::FormatText, "format-text", growing(&LETTERS, Any, false), out(&[T]), vec![text("f_string")]));
    v.push(was(Op::TextConcat, "text-concat", vec![], out(&[T]), vec![text("string_a"), text("string_b"), text("delimiter"), toggle("whole")]));
    v.push(was(Op::Substring, "substring", vec![], out(&[T]), vec![text("string"), int("start"), int("end")]));
    v.push(was(Op::TextReplace, "text-replace", vec![], out(&[T]), vec![text("string"), text("find"), text("replace")]));
    v.push(was(Op::TextContains, "text-contains", vec![], out(&[B]), vec![text("string"), text("substring"), toggle("case_sensitive")]));
    v.push(was(Op::TextCompare, "text-compare", vec![], out(&[B]), vec![text("string_a"), text("string_b"), combo("mode"), toggle("case_sensitive")]));
    v.push(was(Op::RegexMatch, "regex-match", vec![], out(&[B]), [vec![text("string"), text("regex_pattern")], flags().to_vec()].concat()));
    v.push(was(Op::RegexExtract, "regex-extract", vec![], out(&[T]), [vec![text("string"), text("regex_pattern"), combo("mode")], flags().to_vec(), vec![int("group_index")]].concat()));
    v.push(was(Op::RegexReplace, "regex-replace", vec![], out(&[T]), [vec![text("string"), text("regex_pattern"), text("replace")], flags().to_vec(), vec![int("count")]].concat()));
    v.push(was(Op::Truncate, "truncate-text", vec![], out(&[T]), vec![text("string"), int("max_length")]));
    v.push(Def { preview: true, ..was(Op::PreviewText, "preview-text", vec![SlotDef { every: true, ..slot_of("输入", Ty::Any) }], out(&[T]), vec![]) });
    v.push(was(Op::Int, "int", vec![], out(&[N]), vec![int("value")]));
    v.push(was(Op::Float, "float", vec![], out(&[N]), vec![float("value")]));
    v.push(was(Op::Math, "math", vec![], out(&[N]), vec![float("a"), float("b"), combo("op"), combo("round")]));
    v.push(was(Op::Expression, "math-expression", growing(&LETTERS, N, false), out(&[N, N, B]), vec![W::Text { key: "expression", label: "", multiline: true, def: "a + b" }]));
    v.push(was(Op::NumberConvert, "number-convert", vec![slot_of("值", Ty::Any)], out(&[N, N]), vec![]));
    v.push(was(Op::Switch, "switch", vec![opt("假", Any), opt("真", Any)], vec![SlotDef { follows: &[0, 1], ..slot_of("", Ty::Any) }], vec![toggle("switch")]));
    v.push(was(Op::Not, "not", vec![slot_of("值", Ty::Any)], out(&[B]), vec![]));
    v.push(was(Op::And, "and", growing(&VALUES, Any, true), out(&[B]), vec![]));
    v.push(was(Op::Or, "or", growing(&VALUES, Any, true), out(&[B]), vec![]));
    v.push(was(Op::ListPick, "list-pick", vec![slot_of("列表", Ty::Any)], vec![SlotDef { follows: ALL, ..slot_of("", Ty::Any) }], vec![int("index")]));
    v.push(was(Op::ImageBatch, "image-batch", growing(&PICTURES, I, true), out(&[I]), vec![]));
    v.push(was(Op::MaskBatch, "mask-batch", growing(&MASKS, M, true), out(&[M]), vec![]));
    v.push(was(Op::ImagePick, "image-pick", vec![slot_of("图像", I)], out(&[I]), vec![int("start"), int("count")]));
    v.push(was(Op::RepeatImage, "repeat-image", vec![slot_of("图像", I)], out(&[I]), vec![int("amount")]));
    v.push(was(Op::ShuffleImages, "shuffle", vec![slot_of("列表", Ty::Any), opt("文本", T)], vec![SlotDef { follows: &[0], ..slot_of("", Ty::Any) }, slot_of("", T)], vec![int("seed")]));
}

pub(super) fn renew(g: &mut Graph) {
    let mut each = |op: Op, f: fn(&mut Graph, u64)| of(g, op).into_iter().for_each(|id| f(g, id));
    each(Op::Text, text);
    each(Op::FormatText, format_text);
    each(Op::TextConcat, concat);
    each(Op::Substring, substring);
    each(Op::Truncate, |g, id| {
        let length = num(g, id, "max_length");
        turn(g, id, Op::TextSlice, &[("max_length", "length")], &[], |_, p| p.extend([("start".to_owned(), json!(0.0)), ("length".to_owned(), json!(length))]));
    });
    each(Op::TextReplace, |g, id| turn(g, id, Op::FindReplace, &[], &[], |_, _| {}));
    each(Op::RegexReplace, |g, id| {
        let pattern = pattern(g, id);
        turn(g, id, Op::FindReplace, &[("regex_pattern", "find"), ("case_insensitive", "case_sensitive")], &[], |_, p| p.extend([("find".to_owned(), json!(pattern)), ("regex".to_owned(), json!(true))]));
    });
    each(Op::TextContains, |g, id| compare(g, id, "string", "substring", "包含"));
    each(Op::TextCompare, |g, id| {
        let mode = say(g, id, "mode");
        compare(g, id, "string_a", "string_b", if mode.is_empty() { "开头是" } else { &mode });
    });
    each(Op::RegexMatch, |g, id| {
        let pattern = pattern(g, id);
        set(g, id, &[("regex_pattern", json!(pattern))]);
        compare(g, id, "string", "regex_pattern", "匹配正则");
    });
    each(Op::RegexExtract, regex_extract);
    each(Op::PreviewText, preview_text);
    each(Op::Float, |g, id| turn(g, id, Op::Number, &[], &[], |_, _| {}));
    each(Op::Int, |g, id| match source(g, id, "value") {
        // (what came over a wire was made a whole number; from a tool it is one)
        Some((from, _)) if !g.is_tool(from) => formula(g, id, "round(x)", &[("value", "x")], &[]),
        _ => turn(g, id, Op::Number, &[], &[], |_, _| {}),
    });
    each(Op::Math, math);
    each(Op::Expression, expression);
    each(Op::NumberConvert, |g, id| {
        let whole = goes_to(g, id, 1);
        let number = source(g, id, "值").and_then(|s| g.out_ty(s)).is_some_and(|t| matches!(t, Ty::Number | Ty::Bool));
        if number && !whole.is_empty() && goes_to(g, id, 0).is_empty() {
            return formula(g, id, "int(x)", &[("值", "x")], &[(1, 0)]);
        }
        turn(g, id, Op::ToNumber, &[], &[(0, 0)], |_, _| {});
        whole_part(g, id, whole);
    });
    each(Op::Switch, |g, id| turn(g, id, Op::IfElse, &[("假", "on_false"), ("真", "on_true"), ("switch", "condition")], &[], |was, p| drop(p.insert("condition".into(), was.get("switch").cloned().unwrap_or(json!(false))))));
    for (op, says) in [(Op::And, "与"), (Op::Or, "或"), (Op::Not, "非")] {
        let ins: Vec<(&str, &str)> = VALUES.into_iter().chain(["值"]).zip(def(Op::Logic).inputs.iter().take(GROW).chain(&def(Op::Logic).inputs[..1]).map(slot_id)).collect();
        for id in of(g, op) {
            turn(g, id, Op::Logic, &ins, &[], |_, p| drop(p.insert("op".into(), json!(says))));
        }
    }
    for op in [Op::ImageBatch, Op::MaskBatch] {
        let ins: Vec<(&str, &str)> = def(op).inputs.iter().map(slot_id).zip(super::super::more::NUMBERED).collect();
        for id in of(g, op) {
            turn(g, id, Op::ListMake, &ins, &[], |_, _| {});
        }
    }
    let mut each = |op: Op, f: fn(&mut Graph, u64)| of(g, op).into_iter().for_each(|id| f(g, id));
    each(Op::ListPick, |g, id| {
        let start = num(g, id, "index");
        turn(g, id, Op::ListSlice, &[("index", "start")], &[], |_, p| drop(p.insert("start".into(), json!(start))));
    });
    each(Op::ImagePick, |g, id| turn(g, id, Op::ListSlice, &[("图像", "列表")], &[], |_, _| {}));
    each(Op::RepeatImage, |g, id| turn(g, id, Op::ListRepeat, &[("图像", "列表")], &[], |_, _| {}));
    each(Op::ShuffleImages, |g, id| turn(g, id, Op::ListShuffle, &[("文本", "配对列表")], &[], |_, _| {}));
}

fn say(g: &Graph, id: u64, key: &str) -> String {
    g.node(id).map(|n| n.text(key)).unwrap_or_default()
}

fn num(g: &Graph, id: u64, key: &str) -> f64 {
    g.node(id).and_then(|n| n.num(key)).unwrap_or(0.0)
}

fn on(g: &Graph, id: u64, key: &str) -> bool {
    g.node(id).is_some_and(|n| n.flag(key))
}

// ---------------------------------------------------------------- into a Text

/// Makes a node a Text with this in it, its wires into the names of `ins` (what it was called, the name).
fn into_text(g: &mut Graph, id: u64, text: &str, split: bool, ins: &[(&str, &str)]) {
    turn(g, id, shapes::of(Op::TextBox, text), ins, &[], |_, p| p.extend([("text".to_owned(), json!(text)), ("split".to_owned(), json!(split))]));
}

fn name(s: &str) -> Piece {
    Piece::Mark(n_text::mark(&format!("{s}}}"), 0).expect("a name"))
}

/// Words that had no names, apart: `{so}` in them is a name now, which nothing comes in for, so it stays as it is written. One of
/// `taken`, which something does come in for, is words still.
fn plain(text: &str, taken: &[&str]) -> Vec<Piece> {
    let (mut out, mut from, mut i) = (Vec::new(), 0, 0);
    while let Some(k) = text[i..].find('{').map(|k| i + k + 1) {
        i = k;
        if let Some(m) = n_text::mark(&text[k..], 0).filter(|m| !taken.contains(&m.name.as_str())) {
            i = k + m.whole.len() + 1;
            out.extend([Piece::Words(text[from..k - 1].into()), Piece::Mark(m)]);
            from = i;
        }
    }
    out.push(Piece::Words(text[from..].into()));
    out.retain(|p| !matches!(p, Piece::Words(w) if w.is_empty()));
    out
}

/// Text: `{1}` and `{2}` were what came in, and what came in for neither was put after it.
fn text(g: &mut Graph, id: u64) {
    let (written, split) = (say(g, id, "text"), on(g, id, "split"));
    let wired: Vec<&str> = [("文本1", "1"), ("文本2", "2")].into_iter().filter(|(s, _)| source(g, id, s).is_some()).map(|x| x.1).collect();
    let ins = [("文本1", "1"), ("文本2", "2")];
    let line = |t: &str| -> String {
        // (only the bare marks were: `{1:d}` is words)
        let mut pieces: Vec<Piece> = plain(t, &[]).into_iter().map(|p| match p {
            Piece::Mark(m) if ["1", "2"].contains(&m.name.as_str()) && m.whole != m.name => Piece::Words(format!("{{{}}}", m.whole)),
            p => p,
        }).collect();
        for n in &wired {
            if !pieces.iter().any(|p| matches!(p, Piece::Mark(m) if m.name == *n)) {
                if pieces.iter().all(|p| matches!(p, Piece::Words(w) if w.trim().is_empty())) {
                    pieces.clear();
                } else {
                    pieces.push(Piece::Words(", ".into()));
                }
                pieces.push(name(n));
            }
        }
        n_text::written(&pieces)
    };
    let Some(from) = source(g, id, "text") else {
        let lines: Vec<String> = written.lines().map(str::trim).filter(|l| !l.is_empty()).map(line).collect();
        let text = if !split { line(written.trim()) } else if lines.is_empty() { line("") } else { lines.join("\n") };
        return into_text(g, id, &text, split, &ins);
    };
    // the text itself came over a wire
    if wired.is_empty() {
        return into_text(g, id, &line(&written), split, &ins);
    }
    if g.node(from.0).is_some_and(|n| wired.iter().any(|w| n.text("text").contains(&format!("{{{w}}}")))) {
        // (with the marks in it: a text over a wire has the names of the node)
        return into_text(g, id, &wired.iter().map(|w| format!("{{{w}}}")).collect::<String>(), split, &ins);
    }
    let whole = std::iter::once(&"text").chain(&wired).map(|w| format!("{{{w}}}")).collect::<Vec<_>>().join(", ");
    into_text(g, id, &whole, false, &[&ins[..], &[("text", "text")]].concat());
    if split {
        let lines = beside(g, id, Op::TextBox, (-350.0, 0.0));
        set(g, lines, &[("split", json!(true))]);
        wire(g, from, lines, "text");
        wire(g, (lines, 0), id, "text");
    }
}

/// Format Text: Python's `str.format`, taken apart as it does (`None`: it could not).
fn python(template: &str) -> Option<Vec<Piece>> {
    let (mut out, mut words, mut rest) = (Vec::new(), String::new(), template);
    while let Some(k) = rest.find(['{', '}']) {
        words.push_str(&rest[..k]);
        let brace = &rest[k..=k];
        rest = &rest[k + 1..];
        if let Some(r) = rest.strip_prefix(brace) {
            words.push_str(brace);
            rest = r;
        } else {
            let field = &rest[..rest.find('}').filter(|_| brace == "{")?];
            rest = &rest[field.len() + 1..];
            // (a space for a sign has to be told by its side now: numbers are at the right anyway)
            let field = field.replacen(": ", if field.split_once(": ").is_some_and(|(_, s)| s.starts_with(['<', '>', '^', '='])) { ": " } else { ":> " }, 1);
            let m = n_text::mark(&format!("{field}}}"), 0).filter(|m| m.whole == field)?;
            out.extend([Piece::Words(std::mem::take(&mut words)), Piece::Mark(m)]);
        }
    }
    words.push_str(rest);
    out.push(Piece::Words(words));
    out.retain(|p| !matches!(p, Piece::Words(w) if w.is_empty()));
    Some(out)
}

fn format_text(g: &mut Graph, id: u64) {
    let template = say(g, id, "f_string");
    let mut text = match python(&template) {
        Some(pieces) => {
            // (true and false were True and False)
            let truth = |n: &str| source(g, id, n).and_then(|s| g.out_ty(s)) == Some(Ty::Bool);
            let pieces: Vec<Piece> = pieces.into_iter().map(|p| match p {
                Piece::Mark(m) if m.conv.is_none() && m.spec.is_empty() && truth(&m.name) => name(&format!("{}!s", m.whole)),
                p => p,
            }).collect();
            n_text::written(&pieces)
        }
        None => template,
    };
    if source(g, id, "f_string").is_some() {
        // (the template came over a wire: its names are those that something comes in for)
        let had = def(shapes::of(Op::TextBox, &text));
        text.extend(LETTERS.iter().filter(|l| source(g, id, l).is_some() && !had.inputs.iter().any(|s| s.key == **l)).map(|l| format!("{{{l}}}")));
    }
    into_text(g, id, &text, false, &[("f_string", "text")]);
}

/// Concatenate Text: A, the separator and B; or the list that came into A as one.
fn concat(g: &mut Graph, id: u64) {
    if on(g, id, "whole") {
        if source(g, id, "string_a").is_none() {
            let text = n_text::written(&plain(&say(g, id, "string_a"), &[]));
            return into_text(g, id, &text, false, &[("string_a", ""), ("string_b", ""), ("delimiter", ""), ("whole", "")]);
        }
        let between = Some(say(g, id, "delimiter")).filter(|d| !d.is_empty()).unwrap_or_else(|| "\n\n".into());
        let first = slot_id(&def(Op::TextJoin).inputs[0]);
        return turn(g, id, Op::TextJoin, &[("string_a", first), ("delimiter", n_text::SEPARATOR)], &[], |_, p| drop(p.insert(n_text::SEPARATOR.into(), json!(n_text::escaped(&between)))));
    }
    // (a tool's parameter keeps its name)
    let called = |key: &'static str, short: &'static str| source(g, id, key).map(|(f, _)| if g.is_tool(f) { key } else { short });
    let parts = [("string_a", called("string_a", "A")), ("delimiter", called("delimiter", "separator")), ("string_b", called("string_b", "B"))];
    let taken: Vec<&str> = parts.iter().filter_map(|p| p.1).collect();
    let pieces: Vec<Piece> = parts.iter().flat_map(|(key, wired)| wired.map_or_else(|| plain(&say(g, id, key), &taken), |n| vec![name(n)])).collect();
    let ins: Vec<(&str, &str)> = parts.iter().map(|(key, n)| (*key, n.unwrap_or(""))).chain([("whole", "")]).collect();
    into_text(g, id, &n_text::written(&pieces), false, &ins);
}

/// Preview as Text: a Preview, and where its text went on, a Text of what came in.
fn preview_text(g: &mut Graph, id: u64) {
    let (from, to) = (source(g, id, "输入"), goes_to(g, id, 0));
    turn(g, id, Op::Preview, &[], &[], |_, _| {});
    let Some(from) = from.filter(|_| !to.is_empty()) else { return };
    let out = if g.out_ty(from) == Some(Ty::Text) {
        from
    } else {
        let words = beside(g, id, shapes::of(Op::TextBox, "{value}"), (0.0, 300.0));
        set(g, words, &[("text", json!("{value}"))]);
        wire(g, from, words, "value");
        (words, 0)
    };
    for (n, p) in to {
        let _ = g.connect(out.0, out.1, n, p);
    }
}

// ---------------------------------------------------------------- texts

/// Substring: from a start to an end, not a length.
fn substring(g: &mut Graph, id: u64) {
    let (start, end) = (num(g, id, "start").round(), num(g, id, "end").round());
    let (from, to) = (source(g, id, "start"), source(g, id, "end"));
    let known = match (start, end) {
        _ if from.is_some() || to.is_some() => None,
        // (nothing: from beyond the end on)
        (s, e) if e == 0.0 || (s >= 0.0 && e > 0.0 && e <= s) => Some((1e9, 0.0)),
        (_, e) if e < 0.0 => Some((start, end)),
        (s, _) if s >= 0.0 => Some((start, end - start)),
        _ => None,
    };
    let string = source(g, id, "string");
    turn(g, id, Op::TextSlice, &[("start", ""), ("end", "")], &[], |_, p| {
        let (start, length) = known.unwrap_or_default();
        p.extend([("start".to_owned(), json!(start)), ("length".to_owned(), json!(length))]);
    });
    if known.is_some() {
        return;
    }
    // one from either end of the text: how long it is says where that is
    let count = beside(g, id, Op::TextLength, (-620.0, 0.0));
    match string {
        Some(s) => wire(g, s, count, "string"),
        None => set(g, count, &[("string", json!(say(g, id, "string")))]),
    }
    let place = |at: f64, name: &str, wired: bool| match at {
        _ if wired => format!("(max(n + {name}, 0) if {name} < 0 else min({name}, n))"),
        x if x < 0.0 => format!("max(n - {}, 0)", -x),
        x => format!("min({x}, n)"),
    };
    let (a, b) = (place(start, "start", from.is_some()), place(end, "end", to.is_some()));
    for (key, expression, y) in [("start", format!("{a} if {b} > {a} else n"), 120.0), ("length", format!("max({b} - {a}, 0)"), 300.0)] {
        let f = beside(g, id, shapes::of(Op::Formula, &expression), (-310.0, y));
        set(g, f, &[("expression", json!(expression))]);
        wire(g, (count, 0), f, "n");
        for (name, s) in [("start", from), ("end", to)] {
            if let Some(s) = s {
                wire(g, s, f, name);
            }
        }
        wire(g, (f, 0), id, key);
    }
}

/// A regex node's pattern with its flags in it, its Ignore Case turned around (over a wire too).
fn pattern(g: &mut Graph, id: u64) -> String {
    let flags: String = [("multiline", 'm'), ("dotall", 's')].iter().filter(|(k, _)| on(g, id, k)).map(|x| x.1).collect();
    let flags = if flags.is_empty() { flags } else { format!("(?{flags})") };
    let ignored = on(g, id, "case_insensitive");
    set(g, id, &[("case_insensitive", json!(!ignored)), ("case_sensitive", json!(!ignored))]);
    if let Some(from) = source(g, id, "case_insensitive") {
        let not = beside(g, id, Op::Logic, (-310.0, 160.0));
        set(g, not, &[("op", json!("非"))]);
        wire(g, from, not, slot_id(&def(Op::Logic).inputs[0]));
        wire(g, (not, 0), id, "case_insensitive");
    }
    if let Some(from) = source(g, id, "regex_pattern").filter(|_| !flags.is_empty()) {
        let text = format!("{flags}{{regex}}");
        let whole = beside(g, id, shapes::of(Op::TextBox, &text), (-350.0, 0.0));
        set(g, whole, &[("text", json!(text))]);
        wire(g, from, whole, "regex");
        wire(g, (whole, 0), id, "regex_pattern");
    }
    format!("{flags}{}", say(g, id, "regex_pattern"))
}

/// Contains, Compare and Regex Match: what is compared, with what, how.
fn compare(g: &mut Graph, id: u64, text: &str, with: &str, mode: &str) {
    let (a, b, case) = (say(g, id, text), say(g, id, with), on(g, id, "case_sensitive"));
    // (the option of the regex nodes is no other's)
    let regex = g.node(id).is_some_and(|n| n.op == Op::RegexMatch);
    let case = if regex { on(g, id, "case_insensitive") } else { case };
    turn(g, id, Op::CompareText, &[(text, "string"), (with, "value"), ("mode", ""), ("case_insensitive", "case_sensitive")], &[], |_, p| {
        p.extend([("string".to_owned(), json!(a)), ("value".to_owned(), json!(b)), ("mode".to_owned(), json!(mode)), ("case_sensitive".to_owned(), json!(case))]);
    });
}

/// Regex Extract: all the matches were one text, a line each.
fn regex_extract(g: &mut Graph, id: u64) {
    let (mode, group) = (say(g, id, "mode"), num(g, id, "group_index").max(0.0));
    // (all of them: the first group's, as Python's findall, where the pattern has one)
    let groups = fancy_regex::Regex::new(&say(g, id, "regex_pattern")).map_or(0, |r| r.captures_len() - 1);
    let (all, at) = match mode.as_str() {
        "全部匹配" => (true, if groups > 0 { 1.0 } else { 0.0 }),
        "第一个分组" => (false, group),
        "全部分组" => (true, group),
        _ => (false, 0.0),
    };
    let pattern = pattern(g, id);
    let case = on(g, id, "case_insensitive");
    turn(g, id, Op::RegexFind, &[("mode", ""), ("case_insensitive", "case_sensitive")], &[], |_, p| {
        let mode = n_text::EXTRACTS[usize::from(all)];
        p.extend([("regex_pattern".to_owned(), json!(pattern)), ("mode".to_owned(), json!(mode)), ("group_index".to_owned(), json!(at)), ("case_sensitive".to_owned(), json!(case))]);
    });
    let to = goes_to(g, id, 0);
    if all && !to.is_empty() {
        let join = beside(g, id, Op::TextJoin, (310.0, 0.0));
        wire(g, (id, 0), join, slot_id(&def(Op::TextJoin).inputs[0]));
        for (n, p) in to {
            let _ = g.connect(join, 0, n, p);
        }
    }
}

// ---------------------------------------------------------------- numbers

/// Makes a node a Math Expression.
fn formula(g: &mut Graph, id: u64, expression: &str, ins: &[(&str, &str)], outs: &[(usize, usize)]) {
    turn(g, id, shapes::of(Op::Formula, expression), ins, outs, |_, p| drop(p.insert("expression".into(), json!(expression))));
}

/// An output of before that was a node's number cut to a whole one: worked out after it.
fn whole_part(g: &mut Graph, id: u64, to: Vec<(u64, usize)>) {
    if to.is_empty() {
        return;
    }
    let f = beside(g, id, shapes::of(Op::Formula, "int(x)"), (310.0, 60.0));
    set(g, f, &[("expression", json!("int(x)"))]);
    wire(g, (id, 0), f, "x");
    for (n, p) in to {
        let _ = g.connect(f, 0, n, p);
    }
}

/// Math: two numbers, what is done with them, and what the result is rounded to.
fn math(g: &mut Graph, id: u64) {
    let written = |key: &str| {
        let x = num(g, id, key);
        if source(g, id, key).is_some() { key.to_owned() } else if x < 0.0 { format!("({x})") } else { format!("{x}") }
    };
    let (a, b) = (written("a"), written("b"));
    let op = say(g, id, "op");
    let sum = matches!(op.as_str(), "A + B" | "A − B");
    let all = match op.as_str() {
        "A + B" => format!("{a} + {b}"),
        "A − B" => format!("{a} - {b}"),
        "A ÷ B" => format!("{a} / {b}"),
        "较小的" => format!("min({a}, {b})"),
        "较大的" => format!("max({a}, {b})"),
        "A 的 B 次方" => format!("{a} ** {b}"),
        // (never below 0)
        "A 除以 B 的余数" => format!("{a} % {}", if b == "b" { "abs(b)".into() } else { num(g, id, "b").abs().to_string() }),
        _ => format!("{a} * {b}"),
    };
    let all = match say(g, id, "round").as_str() {
        "取整" => format!("round({all})"),
        r => match r.strip_suffix(" 的倍数") {
            Some(m) if sum => format!("round(({all}) / {m}) * {m}"),
            Some(m) => format!("round({all} / {m}) * {m}"),
            None => all,
        },
    };
    formula(g, id, &all, &[], &[]);
}

/// Math Expression: `values` was all that came in, `round` Python's, and one output the result cut to a whole number.
fn expression(g: &mut Graph, id: u64) {
    let mut text = say(g, id, "expression");
    let all = LETTERS.iter().filter(|l| source(g, id, l).is_some()).copied().collect::<Vec<_>>().join(", ");
    for at in expr::names(&text).iter().rev().filter(|n| n.0 == "values").map(|n| n.1).collect::<Vec<_>>() {
        text.replace_range(at..at + "values".len(), &format!("[{all}]"));
    }
    let rounds: Vec<usize> = text.match_indices("round").map(|m| m.0).filter(|at| !text[..*at].ends_with(n_text::name_char) && text[at + 5..].trim_start().starts_with('(')).collect();
    for at in rounds.into_iter().rev() {
        text.replace_range(at..at + 5, "rint");
    }
    let whole = goes_to(g, id, 1);
    let alone = !whole.is_empty() && goes_to(g, id, 0).is_empty() && goes_to(g, id, 2).is_empty() && source(g, id, "expression").is_none();
    if alone {
        return formula(g, id, &format!("int({text})"), &[], &[(1, 0)]);
    }
    formula(g, id, &text, &[], &[(0, 0), (2, 1)]);
    whole_part(g, id, whole);
}

#[cfg(test)]
#[path = "text_tests.rs"]
mod tests;
