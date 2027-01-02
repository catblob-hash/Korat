//! The request a Custom API node sends, as its user writes it (`graph::n_custom`): the settings of that node. Beside it,
//! what is asked after it, where its results are, and what was last answered.

use serde_json::Value;

use super::el::*;
use super::widgets::{E, note};
use crate::app::App;
use crate::graph::{self, n_custom};
use crate::media::run::custom;
use fluent::theme::*;

/// The most rows an answer is shown in.
const ROWS: usize = 400;
/// What stands over and under the fields that take the height there is.
const HEAD: f32 = 46.0;

fn label(words: &'static str) -> E {
    text(words).ty(CAPTION).color(theme().text_secondary)
}

/// A part of the request: what it is, then a field with what is written there (`h`: its least and most height, one line
/// without).
fn part(app: &App, id: u64, name: &'static str, key: &'static str, form: &'static str, h: Option<(f32, f32)>) -> E {
    let value = app.graph.node(id).map(|n| n.text(key)).unwrap_or_default();
    let f = field::<App>(("korat-request", id, key), value).ty(MONO_BODY).placeholder(form).on_change(move |app, s| n_custom::write(app, id, key, s)).on_blur(|app, _| graph::save(app));
    let f = match h {
        Some((least, most)) => f.multiline(least, most),
        None => f,
    };
    col().w_full().shrink0().gap(4.0).child(label(name)).child(f.build())
}

pub fn editor(app: &App, id: u64, tall: f32) -> E {
    let t = theme();
    let Some(n) = app.graph.node(id) else { return div() };
    let room = tall - HEAD;
    let wrong = n_custom::asked(&n.params).err();
    let body = (room - 200.0).max(150.0);
    let left = col().w_full().gap(12.0).child(part(app, id, "路径", custom::PATH, "/v1/images/generations", None)).child(part(app, id, "请求头", custom::HEADERS, "X-Name: value", Some((30.0, 64.0)))).child(
        part(app, id, "请求体", custom::BODY, "{\"prompt\": \"\", \"image\": \"data:{mime};base64,{base64}\"}", Some((body, body))).child(match wrong {
            Some(e) => note(e),
            None => note("每个键和花括号里的每个词都是输入；{base64} {url} {mime} {name} 是接入的文件"),
        }),
    );
    let right = col().w_full().h_full().gap(12.0).child(part(app, id, "查询", custom::QUERY, "/v1/tasks/{id}", None)).child(part(app, id, "输出", custom::OUTPUTS, "data.*.url", Some((30.0, 132.0)))).child(n.said.as_ref().map(|v| answer(id, v)));
    row()
        .key(("korat-request", id))
        .w_full()
        .h_full()
        .child(col().flex1().min_w(0.0).h_full().scroll_y().child(div().w_full().px(18.0).py(12.0).child(left)))
        .child(div().w(1.0).h_full().shrink0().bg(t.divider))
        .child(col().w_pct(40.0).shrink0().h_full().px(18.0).pt(12.0).child(right))
}

/// One row of an answer: how deep it is, what it says, and where that is (what ends a list or an object: no place).
struct Row {
    deep: usize,
    key: String,
    words: String,
    place: String,
    /// It opens a list or an object.
    opens: bool,
}

/// A list short enough for a row of its own: numbers, a few words.
fn in_a_row(a: &[Value]) -> Option<String> {
    let s = a.iter().map(|v| (!v.is_array() && !v.is_object()).then(|| v.to_string())).collect::<Option<Vec<_>>>()?.join(", ");
    (a.len() == 1 || s.len() < 60).then(|| format!("[{s}]"))
}

fn rows_of(v: &Value, key: String, place: &str, deep: usize, out: &mut Vec<Row>) {
    if out.len() >= ROWS {
        return;
    }
    let under = |k: &str| if place.is_empty() { k.to_owned() } else { format!("{place}.{k}") };
    let (open, close, all): (_, _, Vec<(String, String, &Value)>) = match v {
        Value::Object(o) if !o.is_empty() => ("{", "}", o.iter().map(|(k, v)| (k.clone(), under(&k.replace('.', "\\.")), v)).collect()),
        // (each of a list: all of them are wanted, mostly)
        Value::Array(a) if in_a_row(a).is_none() => ("[", "]", a.iter().map(|v| (String::new(), under("*"), v)).collect()),
        v => {
            let words = v.as_array().and_then(|a| in_a_row(a)).unwrap_or_else(|| v.to_string());
            out.push(Row { deep, key, words, place: place.to_owned(), opens: false });
            return;
        }
    };
    out.push(Row { deep, key, words: open.to_owned(), place: place.to_owned(), opens: true });
    for (k, p, v) in all {
        rows_of(v, k, &p, deep + 1, out);
    }
    out.push(Row { deep, key: String::new(), words: close.to_owned(), place: String::new(), opens: true });
}

/// The last answer; a value pressed is an output.
fn answer(id: u64, v: &Value) -> E {
    let t = theme();
    let mut list = col().w_full().pb(12.0);
    if let Value::String(s) = v {
        list = list.child(raw_text(s.as_str()).ty(MONO_SMALL).color(t.text_secondary));
    } else {
        let mut rows = Vec::new();
        rows_of(v, String::new(), "", 0, &mut rows);
        for (i, r) in rows.into_iter().enumerate() {
            let mut line = row().key(("korat-answer", i)).w_full().min_h(18.0).pl(4.0 + r.deep as f32 * 12.0).pr(4.0).gap(6.0).radius(3.0).items_center();
            if !r.key.is_empty() {
                line = line.child(raw_text(format!("{}:", r.key)).ty(MONO_SMALL).color(t.text_tertiary).shrink0());
            }
            line = line.child(raw_text(r.words).ty(MONO_SMALL).color(if r.opens { t.text_tertiary } else { t.text_primary }).ellipsis().flex1().min_w(0.0));
            if !r.place.is_empty() {
                let place = r.place;
                line = line.hover_bg(t.subtle_hover).tip(place.clone()).on_click(move |app: &mut App| n_custom::add_output(app, id, &place));
            }
            list = list.child(line);
        }
    }
    col().w_full().flex1().min_h(0.0).gap(4.0).child(label("上次响应")).child(col().key(("korat-answers", id)).w_full().flex1().min_h(0.0).scroll_y().child(list))
}
