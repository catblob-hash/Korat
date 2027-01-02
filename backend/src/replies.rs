//! How language models write the functions they call, read back out of a reply as it streams (tools.rs has Qwen3.5's
//! and Qwen4's own way, Qwen3-Coder-Next's too). Two more ways, both of them JSON:
//!
//! ```text
//! <tool_call>{"name": "f", "arguments": {..}}</tool_call>     Hermes, Qwen3-Next (one block a call)
//! [TOOL_CALLS] [{"name": "f", "arguments": {..}}, ..]         Mistral
//! [TOOL_CALLS]f[ARGS]{..}                                     Mistral since its v11 tokenizer
//! ```
//!
//! Muse Glimmer's, in tags and in messages of their own: atem.rs.
//!
//! A reader gives the same parts however the text is cut, and passes the arguments on as they are written: a long one
//! shows as it grows. What only looks like a call comes out as text.

use crate::atem::AtemCalls;
use crate::tools::{CallSplit, Part, Tool};
use std::sync::Arc;

/// Reads the calls out of a reply.
pub trait Calls: Send {
    /// More of the reply: what it turns out to be.
    fn push(&mut self, delta: &str) -> Vec<Part>;
    /// More of a message to a function, of a model that writes such (an empty text: it is at its end).
    fn called(&mut self, delta: &str) -> Vec<Part> {
        self.push(delta)
    }
    /// What was held back, when the reply has ended.
    fn finish(&mut self) -> Vec<Part>;
    /// Calls begun.
    fn made(&self) -> usize;
}

impl Calls for CallSplit {
    fn push(&mut self, delta: &str) -> Vec<Part> {
        CallSplit::push(self, delta)
    }

    fn finish(&mut self) -> Vec<Part> {
        CallSplit::finish(self)
    }

    fn made(&self) -> usize {
        self.calls
    }
}

/// The way a model writes its calls.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Style {
    /// `<tool_call><function=f><parameter=k>v</parameter></function></tool_call>` (tools.rs)
    Tags,
    Hermes,
    Mistral,
    /// `<atem:function_calls><atem:invoke name="f"><atem:parameter name="k">v</atem:parameter></atem:invoke></atem:function_calls>` (atem.rs)
    Atem,
}

impl Style {
    /// The way a text calls functions: a call as a chat template writes it, or the template itself, which tells the model
    /// how.
    pub fn of(text: &str) -> Option<Self> {
        let has = |s: &str| text.contains(s);
        if has("<atem:invoke") {
            Some(Style::Atem)
        } else if has("<function=") && has("<parameter=") {
            Some(Style::Tags)
        } else if has("[TOOL_CALLS]") {
            Some(Style::Mistral)
        } else if has("<tool_call>") {
            Some(Style::Hermes)
        } else {
            None
        }
    }

    pub fn reader(self, tools: Arc<Vec<Tool>>) -> Box<dyn Calls> {
        match self {
            Style::Tags => Box::new(CallSplit::new(tools)),
            Style::Atem => Box::new(AtemCalls::new(tools)),
            s => Box::new(JsonCalls::new(s)),
        }
    }

    /// A call as text, for a template that shows the model no earlier calls of its own accord.
    pub fn write(self, name: &str, args: &str) -> String {
        let q = serde_json::Value::from(name);
        match self {
            // (tools.rs writes those of its own)
            Style::Tags | Style::Hermes => format!("<tool_call>\n{{\"name\": {q}, \"arguments\": {args}}}\n</tool_call>"),
            Style::Mistral => format!("[TOOL_CALLS] [{{\"name\": {q}, \"arguments\": {args}}}]"),
            Style::Atem => crate::atem::write(name, args),
        }
    }
}

// ------------------------------------------------------------------ a call's JSON as it comes

/// The end of a JSON value, found as its text comes.
#[derive(Debug, Default, Clone)]
struct Scan {
    at: usize,
    depth: usize,
    string: bool,
    escaped: bool,
    begun: bool,
}

impl Scan {
    /// Goes on from where it was in `s` (which starts with the value): the value's length once it is all there.
    fn run(&mut self, s: &str) -> Option<usize> {
        let b = s.as_bytes();
        while self.at < b.len() {
            let c = b[self.at];
            self.at += 1;
            if self.string {
                match c {
                    _ if self.escaped => self.escaped = false,
                    b'\\' => self.escaped = true,
                    b'"' => {
                        self.string = false;
                        if self.depth == 0 {
                            return Some(self.at);
                        }
                    }
                    _ => {}
                }
                continue;
            }
            match c {
                b'"' => self.string = true,
                b'{' | b'[' => self.depth += 1,
                b'}' | b']' if self.depth == 0 => return Some(self.at - 1),
                b'}' | b']' => {
                    self.depth -= 1;
                    if self.depth == 0 {
                        return Some(self.at);
                    }
                }
                b',' | b' ' | b'\n' | b'\r' | b'\t' if self.depth == 0 && self.begun => return Some(self.at - 1),
                _ => {}
            }
            self.begun = true;
        }
        None
    }
}

/// How far a call's object is read.
#[derive(Debug, Clone, PartialEq)]
enum In {
    /// before its `{`
    Start,
    /// between members
    Member,
    /// after a key: its `:` and value
    Value(String),
}

#[derive(Debug, PartialEq)]
enum Got {
    /// more text is needed
    Wait,
    /// something was read: go on
    More,
    /// the object is whole
    Done,
    /// this is no call
    Bad,
}

/// One call's JSON object: its function's name, its arguments.
#[derive(Debug)]
struct Object {
    at: In,
    scan: Scan,
    /// objects within the object ({"type": "function", "function": {..}})
    inner: usize,
    /// what was read before the call was sure (it is text if there is none)
    raw: String,
    name: Option<String>,
    /// arguments that came before the name
    early: Option<String>,
    /// the call went out
    open: bool,
    /// ... and its arguments, whole
    given: bool,
    /// how much of the arguments that are coming went out
    sent: usize,
}

impl Object {
    fn new() -> Self {
        Self { at: In::Start, scan: Scan::default(), inner: 0, raw: String::new(), name: None, early: None, open: false, given: false, sent: 0 }
    }

    fn eat(&mut self, buf: &mut String, n: usize) {
        let t: String = buf.drain(..n).collect();
        if !self.open {
            self.raw.push_str(&t);
        }
    }

    /// `n`: the call's number.
    fn step(&mut self, buf: &mut String, n: usize, out: &mut Vec<Part>) -> Got {
        let space = buf.len() - buf.trim_start().len();
        let Some(c) = buf[space..].chars().next() else { return Got::Wait };
        match self.at.clone() {
            In::Start => {
                if c != '{' {
                    return Got::Bad;
                }
                self.eat(buf, space + 1);
                self.at = In::Member;
                Got::More
            }
            In::Member => match c {
                ',' => {
                    self.eat(buf, space + 1);
                    Got::More
                }
                '}' if self.inner > 0 => {
                    self.inner -= 1;
                    self.eat(buf, space + 1);
                    Got::More
                }
                '}' => {
                    if self.name.is_none() {
                        return Got::Bad;
                    }
                    self.eat(buf, space + 1);
                    if !self.given {
                        let args = self.early.take().unwrap_or_else(|| "{}".into());
                        self.call(n, out);
                        out.push(Part::Args(n, args));
                        self.given = true;
                    }
                    Got::Done
                }
                '"' => {
                    let Some(end) = self.scan.run(&buf[space..]) else { return Got::Wait };
                    self.scan = Scan::default();
                    let Ok(key) = serde_json::from_str::<String>(&buf[space..space + end]) else { return Got::Bad };
                    let rest = buf[space + end..].trim_start();
                    // (its colon with it: a key alone says nothing yet)
                    if rest.is_empty() {
                        return Got::Wait;
                    }
                    if !rest.starts_with(':') {
                        return Got::Bad;
                    }
                    let upto = buf.len() - rest.len() + 1;
                    self.eat(buf, upto);
                    self.at = In::Value(key);
                    Got::More
                }
                _ => Got::Bad,
            },
            In::Value(key) => {
                if space > 0 {
                    self.eat(buf, space);
                }
                match key.as_str() {
                    "name" if self.name.is_none() => {
                        if c != '"' {
                            return Got::Bad;
                        }
                        let Some(end) = self.scan.run(buf) else { return Got::Wait };
                        self.scan = Scan::default();
                        let name = serde_json::from_str::<String>(&buf[..end]).unwrap_or_default();
                        if name.is_empty() {
                            return Got::Bad;
                        }
                        self.name = Some(name);
                        self.eat(buf, end);
                        if let Some(a) = self.early.take() {
                            self.call(n, out);
                            out.push(Part::Args(n, a));
                            self.given = true;
                        }
                    }
                    "arguments" | "parameters" if !self.given && self.early.is_none() => {
                        if c == '{' && self.name.is_some() {
                            // (an object: as it comes)
                            self.call(n, out);
                            let end = self.scan.run(buf);
                            let upto = end.unwrap_or(buf.len());
                            if upto > self.sent {
                                out.push(Part::Args(n, buf[self.sent..upto].to_owned()));
                                self.sent = upto;
                            }
                            let Some(end) = end else { return Got::Wait };
                            self.scan = Scan::default();
                            self.given = true;
                            self.eat(buf, end);
                        } else {
                            let Some(end) = self.scan.run(buf) else { return Got::Wait };
                            self.scan = Scan::default();
                            // (JSON in a string; no arguments at all)
                            let args = match serde_json::from_str::<serde_json::Value>(&buf[..end]) {
                                Ok(serde_json::Value::String(s)) if s.trim_start().starts_with('{') => s,
                                Ok(serde_json::Value::Null) => "{}".into(),
                                Ok(serde_json::Value::String(s)) if s.trim().is_empty() => "{}".into(),
                                _ => buf[..end].to_owned(),
                            };
                            self.eat(buf, end);
                            if self.name.is_some() {
                                self.call(n, out);
                                out.push(Part::Args(n, args));
                                self.given = true;
                            } else {
                                self.early = Some(args);
                            }
                        }
                    }
                    "function" if c == '{' => {
                        self.inner += 1;
                        self.eat(buf, 1);
                    }
                    _ => {
                        let Some(end) = self.scan.run(buf) else { return Got::Wait };
                        if end == 0 {
                            return Got::Bad;
                        }
                        self.scan = Scan::default();
                        self.eat(buf, end);
                    }
                }
                self.at = In::Member;
                Got::More
            }
        }
    }

    fn call(&mut self, n: usize, out: &mut Vec<Part>) {
        if !self.open {
            self.open = true;
            self.raw.clear();
            out.push(Part::Call(n, self.name.clone().unwrap_or_default()));
        }
    }
}

// ------------------------------------------------------------------ the replies

const OPEN: &str = "<tool_call>";
const CLOSE: &str = "</tool_call>";
const CALLS: &str = "[TOOL_CALLS]";
const ARGS: &str = "[ARGS]";
const CALL_ID: &str = "[CALL_ID]";

#[derive(Debug)]
enum At {
    Text,
    /// where a call may begin; `raw`: what was taken for its start (text again when none comes), `list`: in Mistral's
    /// [ .. ], `first`: none was read since the tag
    Next { raw: String, list: bool, first: bool },
    Call { obj: Box<Object>, list: bool },
    /// a Mistral call whose name stands before its arguments
    Named { raw: String },
    /// ... its arguments
    Args { scan: Scan, sent: usize },
}

/// Reads calls written as JSON.
pub struct JsonCalls {
    style: Style,
    buf: String,
    at: At,
    made: usize,
}

/// The end of `s` that may be the start of `tag`.
fn tail(s: &str, tag: &str) -> usize {
    (1..tag.len()).rev().find(|k| tag.is_char_boundary(*k) && s.ends_with(&tag[..*k])).unwrap_or(0)
}

/// Whether `s` is cut off inside `tag`.
fn begins(s: &str, tag: &str) -> bool {
    s.len() < tag.len() && tag.starts_with(s)
}

/// What stands before a Mistral call's arguments.
enum Head {
    Wait,
    /// the function's name; where its arguments start
    Is(String, usize),
    No,
}

/// NAME[CALL_ID]id[ARGS]{ .. } or NAME{ .. }, up to the arguments.
fn head(s: &str) -> Head {
    let lead = s.len() - s.trim_start().len();
    let Some(n) = s[lead..].find(|c: char| c.is_whitespace() || matches!(c, '[' | '{')) else { return Head::Wait };
    let name = s[lead..lead + n].to_owned();
    if name.is_empty() {
        return Head::No;
    }
    let mut at = lead + n;
    loop {
        at += s[at..].len() - s[at..].trim_start().len();
        let rest = &s[at..];
        if rest.starts_with('{') {
            return Head::Is(name, at);
        }
        if rest.starts_with(ARGS) {
            return Head::Is(name, at + ARGS.len());
        }
        if let Some(id) = rest.strip_prefix(CALL_ID) {
            let Some(k) = id.find(['[', '{']) else { return Head::Wait };
            at += CALL_ID.len() + k;
            continue;
        }
        return if rest.is_empty() || begins(rest, ARGS) || begins(rest, CALL_ID) { Head::Wait } else { Head::No };
    }
}

impl JsonCalls {
    pub fn new(style: Style) -> Self {
        Self { style, buf: String::new(), at: At::Text, made: 0 }
    }

    fn tag(&self) -> &'static str {
        match self.style {
            Style::Mistral => CALLS,
            _ => OPEN,
        }
    }

    fn eat(&mut self, n: usize) -> String {
        self.buf.drain(..n).collect()
    }

    fn text(out: &mut Vec<Part>, t: String) {
        if !t.is_empty() {
            out.push(Part::Text(t));
        }
    }

    /// One step: true when there may be more to do with what is there. `end`: no more is coming.
    fn step(&mut self, out: &mut Vec<Part>, end: bool) -> bool {
        let space = self.buf.len() - self.buf.trim_start().len();
        let rest = &self.buf[space..];
        match &mut self.at {
            At::Text => {
                let tag = self.tag();
                if let Some(i) = self.buf.find(tag) {
                    // (the spaces before a call are not the reply's)
                    let keep = self.buf[..i].trim_end().len();
                    let t = self.eat(keep);
                    Self::text(out, t);
                    let raw = self.eat(i - keep + tag.len());
                    self.at = At::Next { raw, list: false, first: true };
                    return true;
                }
                let keep = self.buf.len() - if end { 0 } else { tail(&self.buf, tag) };
                let keep = if end && self.made == 0 { keep } else { self.buf[..keep].trim_end().len() };
                let t = self.eat(keep);
                Self::text(out, t);
                false
            }
            At::Next { raw, list, first } => {
                let (l, f) = (*list, *first);
                let Some(c) = rest.chars().next() else {
                    if end && f {
                        let t = std::mem::take(raw) + &self.buf;
                        self.buf.clear();
                        Self::text(out, t);
                    }
                    return false;
                };
                match (self.style, c) {
                    (_, '{') => {
                        let mut obj = Object::new();
                        obj.raw = std::mem::take(raw);
                        self.at = At::Call { obj: Box::new(obj), list: l };
                        return true;
                    }
                    (Style::Mistral, '[') if !l && f => {
                        let mut r = std::mem::take(raw);
                        r += &self.eat(space + 1);
                        self.at = At::Next { raw: r, list: true, first: true };
                        return true;
                    }
                    (Style::Mistral, ',') if l => {
                        let n = space + 1;
                        self.eat(n);
                        return true;
                    }
                    (Style::Mistral, ']') if l && !f => {
                        let n = space + 1;
                        self.eat(n);
                        self.at = At::Text;
                        return true;
                    }
                    (Style::Mistral, _) if !l && f => {
                        self.at = At::Named { raw: std::mem::take(raw) };
                        return true;
                    }
                    (Style::Hermes, '<') if !f && (rest.starts_with(CLOSE) || (begins(rest, CLOSE) && !rest.starts_with(OPEN))) => {
                        if !rest.starts_with(CLOSE) {
                            if end {
                                self.buf.clear();
                            }
                            return false;
                        }
                        let n = space + CLOSE.len();
                        self.eat(n);
                    }
                    _ => {
                        // (no call after all: the reply speaks of one)
                        if f {
                            let t = std::mem::take(raw);
                            Self::text(out, t);
                        }
                    }
                }
                self.at = At::Text;
                true
            }
            At::Call { obj, list } => {
                let n = self.made;
                let list = *list;
                let got = obj.step(&mut self.buf, n, out);
                match got {
                    Got::More => true,
                    Got::Done => {
                        self.made += 1;
                        self.at = At::Next { raw: String::new(), list, first: false };
                        true
                    }
                    Got::Wait if !end => false,
                    // cut off in the middle: a call that went out stays open, so that nothing runs on half of it
                    Got::Wait | Got::Bad => {
                        if obj.open {
                            self.made += 1;
                            if got == Got::Wait {
                                self.buf.clear();
                            }
                        } else {
                            let t = std::mem::take(&mut obj.raw);
                            Self::text(out, t);
                        }
                        self.at = At::Text;
                        true
                    }
                }
            }
            At::Named { raw } => match head(&self.buf) {
                Head::Wait if !end => false,
                Head::Is(name, from) => {
                    self.eat(from);
                    out.push(Part::Call(self.made, name));
                    self.made += 1;
                    self.at = At::Args { scan: Scan::default(), sent: 0 };
                    true
                }
                _ => {
                    let t = std::mem::take(raw);
                    self.at = At::Text;
                    Self::text(out, t);
                    true
                }
            },
            At::Args { scan, sent } => {
                if rest.is_empty() {
                    if end {
                        self.at = At::Text;
                    }
                    return false;
                }
                if *sent == 0 && space > 0 {
                    self.eat(space);
                    return true;
                }
                if *sent == 0 && !self.buf.starts_with('{') {
                    // (a function without arguments)
                    out.push(Part::Args(self.made.saturating_sub(1), "{}".into()));
                    self.at = At::Text;
                    return true;
                }
                let done = scan.run(&self.buf);
                let upto = done.unwrap_or(self.buf.len());
                if upto > *sent {
                    out.push(Part::Args(self.made.saturating_sub(1), self.buf[*sent..upto].to_owned()));
                    *sent = upto;
                }
                match done {
                    Some(n) => {
                        self.eat(n);
                        self.at = At::Text;
                        true
                    }
                    None => {
                        if end {
                            self.buf.clear();
                            self.at = At::Text;
                        }
                        false
                    }
                }
            }
        }
    }
}

impl Calls for JsonCalls {
    fn push(&mut self, delta: &str) -> Vec<Part> {
        self.buf.push_str(delta);
        let mut out = Vec::new();
        while self.step(&mut out, false) {}
        out
    }

    fn finish(&mut self) -> Vec<Part> {
        let mut out = Vec::new();
        while self.step(&mut out, true) {}
        // (spaces alone: the reply's, when there was no call)
        let t = std::mem::take(&mut self.buf);
        if self.made == 0 || !t.trim().is_empty() {
            Self::text(&mut out, t);
        }
        self.at = At::Text;
        out
    }

    fn made(&self) -> usize {
        self.made
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::tools::Json;

    fn tools() -> Arc<Vec<Tool>> {
        let t = |n: &str| Tool::openai(serde_json::from_str::<Json>(&format!("{{\"name\": \"{n}\", \"parameters\": {{}}}}")).unwrap()).unwrap();
        Arc::new(vec![t("weather"), t("now")])
    }

    /// The parts put together: (text, [(function, arguments)]).
    pub fn whole(parts: Vec<Part>) -> (String, Vec<(String, String)>) {
        let (mut text, mut calls) = (String::new(), Vec::<(String, String)>::new());
        for p in parts {
            match p {
                Part::Text(t) => text += &t,
                Part::Call(i, n) => {
                    assert_eq!(i, calls.len());
                    calls.push((n, String::new()));
                }
                Part::Args(i, a) => {
                    assert_eq!(i + 1, calls.len());
                    calls[i].1 += &a;
                }
            }
        }
        (text, calls)
    }

    /// A reply read in these pieces.
    fn pieces<'a>(style: Style, it: impl Iterator<Item = &'a str>) -> (String, Vec<(String, String)>) {
        let mut r = style.reader(tools());
        let mut parts = Vec::new();
        for p in it {
            parts.extend(r.push(p));
        }
        parts.extend(r.finish());
        let got = whole(parts);
        assert_eq!(r.made(), got.1.len());
        got
    }

    /// Read at once, in pieces of every size up to 7 characters, and cut at random places: always the same.
    pub fn read(style: Style, s: &str) -> (String, Vec<(String, String)>) {
        use rand::{Rng, SeedableRng};
        let all = pieces(style, std::iter::once(s));
        let ends: Vec<usize> = s.char_indices().map(|(i, _)| i).chain([s.len()]).collect();
        for n in 1..8 {
            let cuts: Vec<usize> = ends.iter().copied().step_by(n).chain([s.len()]).collect();
            assert_eq!(pieces(style, cuts.windows(2).map(|w| &s[w[0]..w[1]])), all, "in pieces of {n}: {s}");
        }
        let mut rng = rand::rngs::StdRng::seed_from_u64(s.len() as u64);
        for _ in 0..60 {
            let mut cuts: Vec<usize> = (0..rng.gen_range(0..12)).map(|_| ends[rng.gen_range(0..ends.len())]).chain([0, s.len()]).collect();
            cuts.sort_unstable();
            assert_eq!(pieces(style, cuts.windows(2).map(|w| &s[w[0]..w[1]])), all, "cut at {cuts:?}: {s}");
        }
        all
    }

    /// What a reply without calls comes out as.
    pub fn plain(style: Style, s: &str) {
        assert_eq!(read(style, s), (s.to_owned(), vec![]));
    }

    fn one(name: &str, args: &str) -> (String, String) {
        (name.to_owned(), args.to_owned())
    }

    #[test]
    fn hermes() {
        let s = "Let me look.\n\n<tool_call>\n{\"name\": \"weather\", \"arguments\": {\"city\": \"São \\\"Paulo\\\" }\", \"o\": {\"a\": [1, true]}}}\n</tool_call>\n<tool_call>\n{\"name\": \"now\", \"arguments\": {}}\n</tool_call>";
        let want = (String::from("Let me look."), vec![one("weather", "{\"city\": \"São \\\"Paulo\\\" }\", \"o\": {\"a\": [1, true]}}"), one("now", "{}")]);
        assert_eq!(read(Style::Hermes, s), want);
        // arguments first; none; as JSON in a string; the closing tag left out; a function that was not offered
        assert_eq!(read(Style::Hermes, "<tool_call>{\"arguments\": {\"a\": 1}, \"name\": \"now\"}</tool_call>").1, [one("now", "{\"a\": 1}")]);
        assert_eq!(read(Style::Hermes, "<tool_call>\n{\"name\": \"now\"}\n</tool_call>").1, [one("now", "{}")]);
        assert_eq!(read(Style::Hermes, "<tool_call>\n{\"name\": \"now\", \"arguments\": null}").1, [one("now", "{}")]);
        assert_eq!(read(Style::Hermes, "<tool_call>\n{\"name\": \"now\", \"arguments\": \"{\\\"a\\\": 1}\"}\n<tool_call>{\"name\": \"other\", \"arguments\": {}}").1, [one("now", "{\"a\": 1}"), one("other", "{}")]);
        // text after a call stays
        assert_eq!(read(Style::Hermes, "<tool_call>{\"name\": \"now\", \"arguments\": {}}</tool_call> And so."), (" And so.".into(), vec![one("now", "{}")]));
        // cut off in the middle: left open
        assert_eq!(read(Style::Hermes, "<tool_call>\n{\"name\": \"weather\", \"arguments\": {\"city\": \"Os").1, [one("weather", "{\"city\": \"Os")]);
        for s in ["a < b and <tool_ca", "write <tool_call> to call", "<tool_call>{\"a\": 1}</tool_call>", "<tool_call>[1]</tool_call>", "<tool_call>{\"name\": 3}", " done \n", "", "<tool_call>", "x <tool_call> \n", "<tool_call>{\"name\" \"now\"}"] {
            plain(Style::Hermes, s);
        }
    }

    #[test]
    fn mistral() {
        assert_eq!(read(Style::Mistral, "[TOOL_CALLS] [{\"name\": \"weather\", \"arguments\": {\"city\": \"Oslo]\"}, \"id\": \"a1B2c3D4e\"}, {\"name\": \"now\", \"arguments\": {}}]"), (String::new(), vec![one("weather", "{\"city\": \"Oslo]\"}"), one("now", "{}")]));
        assert_eq!(read(Style::Mistral, "Hm.\n[TOOL_CALLS][{\"name\": \"now\", \"arguments\": {}}]").0, "Hm.");
        // the tokenizers of v11 and later
        assert_eq!(read(Style::Mistral, "[TOOL_CALLS]weather[ARGS]{\"city\": \"{Oslo}\"}[TOOL_CALLS]now[CALL_ID]a1B2c3D4e[ARGS]{}").1, [one("weather", "{\"city\": \"{Oslo}\"}"), one("now", "{}")]);
        assert_eq!(read(Style::Mistral, "[TOOL_CALLS]now{\"a\": 1}").1, [one("now", "{\"a\": 1}")]);
        assert_eq!(read(Style::Mistral, "[TOOL_CALLS]now[ARGS]{\"a\": \"b").1, [one("now", "{\"a\": \"b")]);
        for s in ["[1] and [TOOL", "the [TOOL_CALLS] tag is used", "[TOOL_CALLS]", "[TOOL_CALLS] [", "[TOOL_CALLS] [1, 2]", "[TOOL_CALLS] now", "[TOOL_CALLS]now [x]"] {
            plain(Style::Mistral, s);
        }
    }

    #[test]
    fn long_arguments_come_in_pieces() {
        let mut r = Style::Hermes.reader(tools());
        assert_eq!(r.push("<tool_call>\n{\"name\": \"weather\", \"arg"), []);
        assert_eq!(r.push("uments\": {\"city\": \"one"), [Part::Call(0, "weather".into()), Part::Args(0, "{\"city\": \"one".into())]);
        assert_eq!(r.push(" two"), [Part::Args(0, " two".into())]);
        assert_eq!(r.push("\"}}\n</tool_call>"), [Part::Args(0, "\"}".into())]);
        assert!(r.finish().is_empty());
    }
}
