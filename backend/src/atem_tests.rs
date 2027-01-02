use super::*;
use crate::pe::ThinkSplit;
use crate::replies::Style;
use crate::tools::Json;

type Read = (String, String, Vec<(String, String)>);

fn tools() -> Arc<Vec<Tool>> {
    let f = r#"{"name": "f", "parameters": {"type": "object", "properties": {"s": {"type": "string"}, "n": {"type": "integer"}, "x": {"type": "number"}, "b": {"type": "boolean"}, "l": {"type": "array"}, "o": {"type": "object"}, "a\"&'<b>": {"type": "integer"}}}}"#;
    Arc::new([f, r#"{"name": "g.h"}"#].iter().map(|t| Tool::openai(serde_json::from_str::<Json>(t).unwrap()).unwrap()).collect())
}

/// A reply as openai.rs's `Sink` reads it, in these pieces.
fn pieces(opened: bool, it: &[&str]) -> Read {
    let (mut split, mut calls) = (ThinkSplit::messages(opened), Style::Atem.reader(tools()));
    let (mut thought, mut parts) = (String::new(), Vec::new());
    let mut take = |v: Pieces, parts: &mut Vec<Part>| {
        for (side, t) in v {
            match side {
                THINKING => thought += &t,
                REPLY => parts.extend(calls.push(&t)),
                _ => parts.extend(calls.called(&t)),
            }
        }
    };
    it.iter().for_each(|p| {
        let v = split.push(p);
        take(v, &mut parts);
    });
    take(split.rest(), &mut parts);
    parts.extend(calls.finish());
    assert!(!parts.iter().any(|p| matches!(p, Part::Text(t) if t.is_empty())));
    let (text, made) = crate::replies::tests::whole(parts);
    assert_eq!(calls.made(), made.len());
    (thought, text, made)
}

/// However the text is cut: always the same.
fn read_from(opened: bool, s: &str) -> Read {
    let all = pieces(opened, &[s]);
    let ends: Vec<usize> = s.char_indices().map(|(i, _)| i).chain([s.len()]).collect();
    for n in 1..24 {
        let cuts: Vec<usize> = ends.iter().copied().step_by(n).chain([s.len()]).collect();
        assert_eq!(pieces(opened, &cuts.windows(2).map(|w| &s[w[0]..w[1]]).collect::<Vec<_>>()), all, "in pieces of {n}: {s}");
    }
    all
}

fn read(s: &str) -> Read {
    read_from(false, s)
}

fn is(got: Read, thought: &str, text: &str, calls: &[(&str, &str)]) {
    assert_eq!((got.0.as_str(), got.1.as_str(), got.2.iter().map(|c| (c.0.as_str(), c.1.as_str())).collect::<Vec<_>>()), (thought, text, calls.to_vec()));
}

const NEXT: &str = "<|eom|><|start|>assistant";

fn call(name: &str, params: &str) -> String {
    format!(" to={name}<|message|><atem:function_calls>\n<atem:invoke name=\"{name}\">\n{params}</atem:invoke>\n</atem:function_calls>")
}

fn param(k: &str, v: &str) -> String {
    format!("<atem:parameter name=\"{k}\">{v}</atem:parameter>\n")
}

#[test]
fn messages_go_where_they_are_sent() {
    is(read(&format!(" to=self<|message|>Hm.\n2 < 3{NEXT} to=user<|message|>It is <b>4</b>.<|eot|>")), "Hm.\n2 < 3", "It is <b>4</b>.", &[]);
    is(read(" to=user<|message|>\n Yes. <|eot|>"), "", "Yes. ", &[]);
    is(read("<|message|>Yes."), "", "Yes.", &[]);
    // it thinks again, it says something while it works: a paragraph each
    is(read(&format!(" to=self<|message|>A{NEXT} to=commentary<|message|>One moment.{NEXT} to=self<|message|>B{NEXT} to=user<|message|>Done.")), "A\n\nB", "One moment.\n\nDone.", &[]);
    // the prompt began the thinking
    is(read_from(true, &format!("Hm.{NEXT} to=user<|message|>Yes.")), "Hm.", "Yes.", &[]);
    // cut off in its thinking, in a head; nothing at all
    is(read(" to=self<|message|>Hm. <|eo"), "Hm. <|eo", "", &[]);
    is(read(&format!(" to=self<|message|>Hm.{NEXT} to=us")), "Hm.", "", &[]);
    is(read(" to=se"), "", "", &[]);
    is(read(""), "", "", &[]);
    // no message at all: a text, a long one as it comes
    is(read("Just words."), "", "Just words.", &[]);
    let long = "words ".repeat(100);
    is(read(&long), "", &long, &[]);
    assert_eq!(Messages::new(false).push(&long).len(), 1);
}

#[test]
fn calls_are_read_as_they_stream() {
    let v = format!("{}{}{}{}{}{}", param("s", " São \"Paulo\"\n  <b> & </atem:parameter> x\n"), param("n", "3"), param("b", "true"), param("l", "[1, {\"z\": null}]"), param("o", "{\"k\": \"v\"}"), param("x", "0.5"));
    let args = "{\"s\":\" São \\\"Paulo\\\"\\n  <b> & </atem:parameter> x\\n\",\"n\":3,\"b\":true,\"l\":[1,{\"z\":null}],\"o\":{\"k\":\"v\"},\"x\":0.5}";
    is(read(&format!(" to=self<|message|>I need f.{NEXT} to=commentary<|message|>Let me look.{NEXT}{}{NEXT}{}<|eot|>", call("f", &v), call("g.h", ""))), "I need f.", "Let me look.", &[("f", args), ("g.h", "{}")]);
    // names as they are written in tags; a value the schema does not name, or that is not what it says: a text
    is(read(&call("f", &(param("a&quot;&amp;&#39;&lt;b&gt;", "7") + &param("other", "7") + &param("n", "soon")))), "", "", &[("f", "{\"a\\\"&'<b>\":7,\"other\":\"7\",\"n\":\"soon\"}")]);
    is(read(&call("f", &param("s", ""))), "", "", &[("f", "{\"s\":\"\"}")]);
    // several in one message; between them a text to the user
    let two = call("f", &param("n", "1")).replace("</atem:invoke>\n", "</atem:invoke>\n<atem:invoke name=\"g.h\">\n</atem:invoke>\n");
    is(read(&two), "", "", &[("f", "{\"n\":1}"), ("g.h", "{}")]);
    is(read(&format!("{}{NEXT} to=commentary<|message|>And now{NEXT}{}", call("g.h", ""), call("g.h", ""))), "", "And now", &[("g.h", "{}"), ("g.h", "{}")]);
    // a long text comes in pieces
    let mut r = Style::Atem.reader(tools());
    r.called("<atem:function_calls>\n<atem:invoke name=\"f\">\n<atem:parameter name=\"s\">");
    assert_eq!(r.called("one"), [Part::Args(0, "{\"s\":\"one".into())]);
    assert_eq!(r.called(" two</atem:"), [Part::Args(0, " two".into())]);
    assert_eq!(r.called("x"), [Part::Args(0, "</atem:x".into())]);
}

#[test]
fn what_is_no_call_is_text_and_half_a_call_stays_open() {
    // tags in a message to the user; a message to a function without them; one that only begins so
    let told = format!("Write {} to call.", &call("f", "")[" to=f<|message|>".len()..]);
    is(read(&format!(" to=user<|message|>{told}")), "", &told, &[]);
    for t in ["{\"s\": 1}", "<atem:function_calls>\nno", "<atem:invoke name=\"\">", "<atem:function_calls>", "<atem:invoke name=\"f", "<atem:fun"] {
        is(read(&format!(" to=f<|message|>{t}")), "", t, &[]);
        is(read(&format!(" to=f<|message|>{t}{NEXT} to=user<|message|>So.")), "", &format!("{t}\n\nSo.").replace("\n\nSo.", "So."), &[]);
    }
    // cut off in a value: no JSON, so nothing runs on half of it
    is(read(" to=f<|message|><atem:function_calls>\n<atem:invoke name=\"f\">\n<atem:parameter name=\"s\">Os"), "", "", &[("f", "{\"s\":\"Os")]);
    is(read(" to=f<|message|><atem:function_calls>\n<atem:invoke name=\"f\">\n<atem:parameter name=\"n\">12"), "", "", &[("f", "")]);
    is(read(&format!(" to=f<|message|><atem:function_calls>\n<atem:invoke name=\"f\">\n<atem:parameter name=\"s\">Os{NEXT}{}", call("g.h", ""))), "", "", &[("f", "{\"s\":\"Os"), ("g.h", "{}")]);
    // behind a parameter: more may have been to come, unless the message was ended
    let whole = call("f", &param("s", "1"));
    for (cut, end) in [("\n</atem:function_calls>", "{\"s\":\"1\"}"), ("</atem:invoke>\n</atem:function_calls>", "{\"s\":\"1")] {
        let t = whole.strip_suffix(cut).unwrap();
        is(read(t), "", "", &[("f", end)]);
        is(read(&(t.trim_end().to_owned() + NEXT + " to=user<|message|>Hi")), "", "Hi", &[("f", "{\"s\":\"1\"}")]);
    }
    is(read(" to=f<|message|><atem:function_calls>\n<atem:invoke name=\"f\">\n"), "", "", &[("f", "{")]);
}

/// What a template that shows no calls gets in their place, and names there and back.
#[test]
fn written_and_read() {
    let s = write("f", "{\"s\": \"a <b>\", \"n\": 2, \"a\\\"&'<b>\": 3}");
    let (_, _, calls) = read(&format!(" to=f<|message|>{s}"));
    assert_eq!(serde_json::from_str::<serde_json::Value>(&calls[0].1).unwrap(), serde_json::json!({"s": "a <b>", "n": 2, "a\"&'<b>": 3}));
    assert_eq!(name(&format!(" name=\"{}\"", escaped("a\"&'<&lt;>"))).as_deref(), Some("a\"&'<&lt;>"));
    assert!(is_so("<|start|>user<|message|>a<|eot|><|start|>assistant to=user<|message|>b<|eot|>") && !is_so("<|im_start|>user\na<|im_end|>"));
}

fn is_so(t: &str) -> bool {
    super::is(t)
}
