//! Muse Glimmer's replies: a row of messages, each to somebody. What it thinks goes to itself, its text to the user (what it says while it is still at work: `commentary`),
//! a call to the function; one call a message.
//!
//! ```text
//!  to=self<|message|>..<|eom|><|start|>assistant to=user<|message|>..<|eot|>
//!  to=self<|message|>..<|eom|><|start|>assistant to=commentary<|message|>Let me look.<|eom|><|start|>assistant to=f<|message|>CALL<|eom|><|start|>assistant to=g<|message|>CALL<|eot|>
//!
//! CALL:  <atem:function_calls>
//!        <atem:invoke name="f">
//!        <atem:parameter name="k">v</atem:parameter>
//!        </atem:invoke>
//!        </atem:function_calls>
//! ```
//!
//! The prompt ends behind `<|start|>assistant`. `<|eom|>` ends a message and not the reply. A value is the text as it is, every space of it; which JSON type it is comes from the function's
//! schema. Names have `& " ' < >` written as in XML. Only a message to a function is read for calls: a text that speaks of the tags is a text.

use crate::pe::{CALLED, REPLY, THINKING};
use crate::replies::Calls;
use crate::tools::{begins, quoted, tail, typed, Kind, Part, Tool};
use std::sync::Arc;

pub const START: &str = "<|start|>";
pub const MESSAGE: &str = "<|message|>";
pub const EOM: &str = "<|eom|>";
const EOT: &str = "<|eot|>";
/// What a message of its thinking begins with, behind the prompt.
pub const TO_SELF: &str = " to=self<|message|>";
/// A message's head longer than this is none.
const HEAD: usize = 256;

/// Whether a conversation (a question, an answer) is written so.
pub fn is(talk: &str) -> bool {
    talk.contains(START) && talk.contains(MESSAGE) && !talk.contains("<|channel|>")
}

// ------------------------------------------------------------------ the messages

#[derive(Debug)]
enum To {
    /// in a message's head: to whom it goes
    Head(String),
    /// in its text; `fresh`: none of it came yet
    Body { side: usize, fresh: bool },
    /// between messages
    Between,
}

/// What of a reply goes where, as it comes: [`THINKING`], [`REPLY`], [`CALLED`] (an empty piece: that message is at its end).
#[derive(Debug)]
pub struct Messages {
    at: To,
    buf: String,
    /// something came of the thinking, of the reply
    came: [bool; 2],
    /// any message began
    any: bool,
}

type Pieces = Vec<(usize, String)>;

impl Messages {
    /// `opened`: the prompt ends inside the thinking.
    pub fn new(opened: bool) -> Self {
        Self { at: if opened { To::Body { side: THINKING, fresh: true } } else { To::Head(String::new()) }, buf: String::new(), came: [false; 2], any: opened }
    }

    pub fn push(&mut self, delta: &str) -> Pieces {
        self.buf.push_str(delta);
        self.read(false)
    }

    /// What was held back, when the reply has ended.
    pub fn finish(&mut self) -> Pieces {
        let mut out = self.read(true);
        if let To::Head(h) = std::mem::replace(&mut self.at, To::Between) {
            // (no message at all: a text as it is; a head that was cut off is nobody's)
            if !self.any && !h.trim().is_empty() && !h.trim_start().starts_with("to=") {
                out.push((REPLY, h));
            }
        }
        out
    }

    fn read(&mut self, end: bool) -> Pieces {
        const MARKS: [&str; 4] = [START, MESSAGE, EOM, EOT];
        let mut out = Vec::new();
        loop {
            let next = MARKS.iter().filter_map(|m| self.buf.find(m).map(|i| (i, *m))).min();
            let upto = next.map_or_else(|| self.buf.len() - if end { 0 } else { MARKS.iter().map(|m| tail(&self.buf, m)).max().unwrap_or(0) }, |n| n.0);
            let text: String = self.buf.drain(..upto).collect();
            self.text(text, &mut out);
            let Some((_, m)) = next else { return out };
            self.buf.drain(..m.len());
            match m {
                MESSAGE => self.begin(),
                m => {
                    if matches!(self.at, To::Body { side: CALLED, .. }) {
                        out.push((CALLED, String::new()));
                    }
                    self.at = if m == START { To::Head(String::new()) } else { To::Between };
                }
            }
        }
    }

    /// Behind a head: whose the text is.
    fn begin(&mut self) {
        let To::Head(h) = &self.at else { return };
        let whom = h.find("to=").and_then(|i| h[i + 3..].split_whitespace().next());
        let side = match whom {
            Some("self") => THINKING,
            None | Some("user" | "commentary" | "assistant") => REPLY,
            Some(_) => CALLED,
        };
        (self.at, self.any) = (To::Body { side, fresh: true }, true);
    }

    fn text(&mut self, t: String, out: &mut Pieces) {
        if t.is_empty() {
            return;
        }
        match &mut self.at {
            To::Head(h) => {
                h.push_str(&t);
                if h.len() > HEAD {
                    // (no head: the text itself)
                    let h = std::mem::take(h);
                    (self.at, self.any) = (To::Body { side: REPLY, fresh: true }, true);
                    self.text(h, out);
                }
            }
            To::Body { side: CALLED, .. } => out.push((CALLED, t)),
            To::Body { side, fresh } => {
                // (the spaces a message begins with are not its; two of one kind: a paragraph each)
                let s = if *fresh { t.trim_start() } else { &t };
                if s.is_empty() {
                    return;
                }
                let lead = if *fresh && self.came[*side] { "\n\n" } else { "" };
                out.push((*side, format!("{lead}{s}")));
                (*fresh, self.came[*side]) = (false, true);
            }
            // (nothing belongs here but line breaks: a text without a head is the reply)
            To::Between if t.trim().is_empty() => {}
            To::Between => {
                self.at = To::Body { side: REPLY, fresh: true };
                self.text(t, out);
            }
        }
    }
}

// ------------------------------------------------------------------ the calls

const GROUP: &str = "<atem:function_calls>";
const GROUP_END: &str = "</atem:function_calls>";
const INVOKE: &str = "<atem:invoke";
const INVOKE_END: &str = "</atem:invoke>";
const PARAM: &str = "<atem:parameter";
pub const PARAM_END: &str = "</atem:parameter>";

/// A name as it stands in a tag.
pub fn escaped(s: &str) -> String {
    s.replace('&', "&amp;").replace('"', "&quot;").replace('\'', "&#39;").replace('<', "&lt;").replace('>', "&gt;")
}

/// The name in a tag's text: `name="f"`.
fn name(tag: &str) -> Option<String> {
    let v = tag.split_once("name=\"")?.1.split_once('"')?.0.trim();
    (!v.is_empty()).then(|| v.replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", "\"").replace("&#39;", "'").replace("&amp;", "&"))
}

/// A call as it is written.
pub fn write(function: &str, args: &str) -> String {
    let all: serde_json::Map<String, serde_json::Value> = serde_json::from_str(args).unwrap_or_default();
    let of: String = all.iter().map(|(k, v)| format!("{PARAM} name=\"{}\">{}{PARAM_END}\n", escaped(k), v.as_str().map(str::to_owned).unwrap_or_else(|| v.to_string()))).collect();
    format!("{GROUP}\n{INVOKE} name=\"{}\">\n{of}{INVOKE_END}\n{GROUP_END}", escaped(function))
}

#[derive(Debug)]
enum At {
    /// before a message's call; what was taken for its start is text again when none comes
    Open(String),
    /// behind one: another may follow
    Next,
    /// between parameters; how many there were
    Params(usize),
    /// in a value; `sent`: how much of it went out (a text goes out as it comes)
    Value { params: usize, key: String, kind: Kind, sent: usize, begun: bool },
    /// a message to a function that is no call: a text
    Plain,
}

/// Reads the calls out of the messages to functions. The other messages are text.
pub struct AtemCalls {
    tools: Arc<Vec<Tool>>,
    buf: String,
    at: At,
    tool: Option<usize>,
    made: usize,
}

impl AtemCalls {
    pub fn new(tools: Arc<Vec<Tool>>) -> Self {
        Self { tools, buf: String::new(), at: At::Open(String::new()), tool: None, made: 0 }
    }

    fn args(&self, s: impl Into<String>) -> Part {
        Part::Args(self.made.saturating_sub(1), s.into())
    }

    /// Behind `space` spaces a tag begins: its text and where it ends (None: it is not all there).
    fn tag(&self, space: usize) -> Option<(&str, usize)> {
        self.buf[space..].find('>').map(|e| (&self.buf[space..space + e], space + e + 1))
    }

    /// One step: true when there may be more to do with what is there.
    fn step(&mut self, out: &mut Vec<Part>) -> bool {
        let space = self.buf.len() - self.buf.trim_start().len();
        let t = &self.buf[space..];
        let waits = |tags: &[&str]| tags.iter().any(|g| begins(t, g));
        match &mut self.at {
            At::Plain => {
                if !self.buf.is_empty() {
                    out.push(Part::Text(std::mem::take(&mut self.buf)));
                }
                false
            }
            At::Open(raw) if t.starts_with(GROUP) && !raw.contains(GROUP) => {
                raw.extend(self.buf.drain(..space + GROUP.len()));
                true
            }
            At::Next if t.starts_with(GROUP_END) => {
                self.buf.drain(..space + GROUP_END.len());
                true
            }
            At::Open(_) | At::Next => {
                let first = matches!(self.at, At::Open(_));
                if t.starts_with(INVOKE) {
                    let found = self.tag(space).map(|(t, end)| (name(t), end));
                    match found {
                        Some((Some(name), end)) => {
                            self.buf.drain(..end);
                            self.tool = self.tools.iter().position(|t| t.name == name);
                            out.push(Part::Call(self.made, name));
                            self.made += 1;
                            self.at = At::Params(0);
                            return true;
                        }
                        // (a tag has one line)
                        None if !t.contains('\n') => return false,
                        _ => {}
                    }
                } else if t.is_empty() || waits(&[INVOKE, if first { GROUP } else { GROUP_END }]) {
                    return false;
                }
                // (no call after all; a text behind one)
                if let At::Open(raw) = std::mem::replace(&mut self.at, At::Plain) {
                    self.buf.insert_str(0, &raw);
                }
                true
            }
            At::Params(params) => {
                let params = *params;
                if t.starts_with(INVOKE_END) {
                    self.buf.drain(..space + INVOKE_END.len());
                    out.push(self.args(if params == 0 { "{}" } else { "}" }));
                    self.at = At::Next;
                    return true;
                }
                if t.starts_with(PARAM) {
                    let Some((t, end)) = self.tag(space) else { return false };
                    if let Some(key) = name(t) {
                        let kind = self.tool.map_or(Kind::Text, |i| self.tools[i].kind(&key));
                        self.buf.drain(..end);
                        self.at = At::Value { params, key, kind, sent: 0, begun: false };
                        return true;
                    }
                } else if waits(&[PARAM, INVOKE_END]) {
                    return false;
                }
                // (not part of the format: up to the next tag)
                let skip = t.char_indices().skip(1).find(|(_, c)| *c == '<').map_or(self.buf.len(), |(i, _)| space + i);
                self.buf.drain(..skip);
                !self.buf.is_empty()
            }
            At::Value { params, key, kind, sent, begun } => {
                // the value's end: its closing tag with another parameter or the call's end behind it (its text may have the tag in it)
                let (mut end, mut open, mut from) = (None, None, 0);
                while let Some(i) = self.buf[from..].find(PARAM_END).map(|i| i + from) {
                    let after = self.buf[i + PARAM_END.len()..].trim_start();
                    if after.starts_with(PARAM) || after.starts_with(INVOKE_END) {
                        end = Some(i);
                        break;
                    }
                    if begins(after, PARAM) || begins(after, INVOKE_END) {
                        open = Some(i);
                        break;
                    }
                    from = i + PARAM_END.len();
                }
                let upto = end.or(open).unwrap_or_else(|| self.buf.len() - tail(&self.buf, PARAM_END));
                let n = self.made.saturating_sub(1);
                let first = !*begun;
                let lead = || if first { format!("{}{}:", if *params == 0 { "{" } else { "," }, quoted(key)) } else { String::new() };
                match kind {
                    Kind::Text => {
                        let new = self.buf.get(*sent..upto).unwrap_or("");
                        if !new.is_empty() || end.is_some() {
                            let q = quoted(new);
                            out.push(Part::Args(n, format!("{}{}{}{}", lead(), if first { "\"" } else { "" }, &q[1..q.len() - 1], if end.is_some() { "\"" } else { "" })));
                            (*sent, *begun) = (*sent + new.len(), true);
                        }
                    }
                    Kind::Other if end.is_some() => out.push(Part::Args(n, lead() + &typed(&self.buf[..upto]).to_string())),
                    Kind::Other => {}
                }
                let Some(i) = end else { return false };
                let params = *params + 1;
                self.buf.drain(..i + PARAM_END.len());
                self.at = At::Params(params);
                true
            }
        }
    }

    /// The message is over. `whole`: another follows, so the model ended it itself; else it may have been cut off, and a call without its end stays open: its arguments are no JSON then, so
    /// nothing runs on half of them.
    fn over(&mut self, whole: bool, out: &mut Vec<Part>) {
        if whole && matches!(self.at, At::Value { .. }) && self.buf.trim_end().ends_with(PARAM_END) {
            // (the call's own end left out)
            self.buf.push_str(INVOKE_END);
            while self.step(out) {}
        }
        let rest = std::mem::take(&mut self.buf);
        match std::mem::replace(&mut self.at, At::Open(String::new())) {
            At::Open(raw) if !(raw.is_empty() && rest.trim().is_empty()) => out.push(Part::Text(raw + &rest)),
            At::Params(n) if whole => out.push(self.args(if n == 0 { "{}" } else { "}" })),
            At::Params(0) => out.push(self.args("{")),
            _ => {}
        }
    }
}

impl Calls for AtemCalls {
    fn push(&mut self, delta: &str) -> Vec<Part> {
        if delta.is_empty() { Vec::new() } else { vec![Part::Text(delta.to_owned())] }
    }

    fn called(&mut self, delta: &str) -> Vec<Part> {
        let mut out = Vec::new();
        if delta.is_empty() {
            self.over(true, &mut out);
            return out;
        }
        self.buf.push_str(delta);
        while self.step(&mut out) {}
        out
    }

    fn finish(&mut self) -> Vec<Part> {
        let mut out = Vec::new();
        self.over(false, &mut out);
        out
    }

    fn made(&self) -> usize {
        self.made
    }
}

#[cfg(test)]
#[path = "atem_tests.rs"]
mod tests;
