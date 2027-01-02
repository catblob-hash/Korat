//! Tools (function calling) in the chat endpoints, for the Qwen3.5 / Qwen4 chat formats: the functions a request
//! offers as the model is told of them, earlier calls and their results as the formats write them, and the calls a
//! model makes read back out of its text as it streams.
//!
//! Both families write a call the same way:
//!
//! ```text
//! <tool_call>
//! <function=NAME>
//! <parameter=KEY>
//! VALUE
//! </parameter>
//! </function>
//! </tool_call>
//! ```
//!
//! A value is plain text: which JSON type it is comes from the function's schema.

use crate::openai::ChatMsg;
use serde::de::{Deserialize, Deserializer, MapAccess, SeqAccess, Visitor};
use serde_json::Value;
use std::sync::Arc;

// ------------------------------------------------------------------ JSON with its keys in the order they came

/// JSON that keeps its objects' order: a function's schema reaches the model as its author wrote it.
#[derive(Debug, Clone, PartialEq)]
pub enum Json {
    /// null, true / false, a number, a string
    Leaf(Value),
    List(Vec<Json>),
    Map(Vec<(String, Json)>),
}

impl Default for Json {
    fn default() -> Self {
        Json::Map(Vec::new())
    }
}

impl<'de> Deserialize<'de> for Json {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = Json;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("JSON")
            }
            fn visit_unit<E>(self) -> Result<Json, E> {
                Ok(Json::Leaf(Value::Null))
            }
            fn visit_bool<E>(self, v: bool) -> Result<Json, E> {
                Ok(Json::Leaf(v.into()))
            }
            fn visit_i64<E>(self, v: i64) -> Result<Json, E> {
                Ok(Json::Leaf(v.into()))
            }
            fn visit_u64<E>(self, v: u64) -> Result<Json, E> {
                Ok(Json::Leaf(v.into()))
            }
            fn visit_f64<E>(self, v: f64) -> Result<Json, E> {
                Ok(Json::Leaf(v.into()))
            }
            fn visit_str<E>(self, v: &str) -> Result<Json, E> {
                Ok(Json::Leaf(v.into()))
            }
            fn visit_string<E>(self, v: String) -> Result<Json, E> {
                Ok(Json::Leaf(v.into()))
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut a: A) -> Result<Json, A::Error> {
                let mut out = Vec::new();
                while let Some(v) = a.next_element()? {
                    out.push(v);
                }
                Ok(Json::List(out))
            }
            fn visit_map<A: MapAccess<'de>>(self, mut a: A) -> Result<Json, A::Error> {
                let mut out = Vec::new();
                while let Some(kv) = a.next_entry()? {
                    out.push(kv);
                }
                Ok(Json::Map(out))
            }
        }
        d.deserialize_any(V)
    }
}

impl From<&Value> for Json {
    fn from(v: &Value) -> Self {
        match v {
            Value::Array(a) => Json::List(a.iter().map(Json::from).collect()),
            Value::Object(o) => Json::Map(o.iter().map(|(k, v)| (k.clone(), Json::from(v))).collect()),
            v => Json::Leaf(v.clone()),
        }
    }
}

impl Json {
    pub fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Map(m) => m.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    pub fn str(&self) -> Option<&str> {
        match self {
            Json::Leaf(Value::String(s)) => Some(s),
            _ => None,
        }
    }

    /// As Python's json.dumps(ensure_ascii=False) writes it, which is what the chat templates' `tojson` is.
    pub fn dump(&self) -> String {
        let mut s = String::new();
        self.write(&mut s);
        s
    }

    fn write(&self, out: &mut String) {
        match self {
            // (a float as Python writes it)
            Json::Leaf(Value::Number(n)) if n.is_f64() => out.push_str(&crate::jinja::float(n.as_f64().unwrap_or(0.0))),
            Json::Leaf(v) => out.push_str(&v.to_string()),
            Json::List(l) => {
                out.push('[');
                for (i, v) in l.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    v.write(out);
                }
                out.push(']');
            }
            Json::Map(m) => {
                out.push('{');
                for (i, (k, v)) in m.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    out.push_str(&quoted(k));
                    out.push_str(": ");
                    v.write(out);
                }
                out.push('}');
            }
        }
    }
}

pub(crate) fn quoted(s: &str) -> String {
    Value::from(s).to_string()
}

// ------------------------------------------------------------------ the functions a request offers

/// A function a request offers, in OpenAI's form ({"type": "function", "function": {name, description, parameters}}).
#[derive(Debug, Clone, PartialEq)]
pub struct Tool {
    pub name: String,
    pub spec: Json,
    /// its arguments have to fit its schema
    pub strict: bool,
}

/// What a parameter takes, as far as reading its value back goes.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum Kind {
    /// text, as it is
    Text,
    /// JSON of another type (text when it is not)
    Other,
}

impl Tool {
    /// OpenAI's `tools` entry; a function without the wrapper is taken too.
    pub fn openai(v: Json) -> Result<Self, String> {
        let spec = if v.get("function").is_some() {
            if v.get("type").is_some() { v } else { wrap(v.get("function").cloned().unwrap_or(Json::Map(vec![]))) }
        } else if v.get("name").is_some() && v.get("type").and_then(Json::str).is_none_or(|t| t == "function") {
            // (the Responses form has the type among the function's own fields)
            match v {
                Json::Map(m) => wrap(Json::Map(m.into_iter().filter(|(k, _)| k != "type").collect())),
                _ => return Err("tools: a list of functions is required".into()),
            }
        } else {
            return Err("tools: only functions are supported".into());
        };
        Self::of(spec)
    }

    /// Anthropic's `tools` entry ({name, description, input_schema}).
    pub fn anthropic(v: &Json) -> Result<Self, String> {
        let mut f = Vec::new();
        let Some(name) = v.get("name") else { return Err("tools: a tool without a name".into()) };
        let Some(schema) = v.get("input_schema") else {
            return Err(format!("tools: {} has no input_schema (the server's own tools are not supported)", name.dump()));
        };
        f.push(("name".to_owned(), name.clone()));
        if let Some(d) = v.get("description") {
            f.push(("description".to_owned(), d.clone()));
        }
        f.push(("parameters".to_owned(), schema.clone()));
        let strict = v.get("strict") == Some(&Json::Leaf(true.into()));
        Self::of(wrap(Json::Map(f))).map(|t| Self { strict, ..t })
    }

    fn of(spec: Json) -> Result<Self, String> {
        let name = spec.get("function").and_then(|f| f.get("name")).and_then(Json::str).unwrap_or("").to_owned();
        if name.is_empty() {
            return Err("tools: a function without a name".into());
        }
        let yes = Some(&Json::Leaf(true.into()));
        let strict = spec.get("function").and_then(|f| f.get("strict")) == yes || spec.get("strict") == yes;
        Ok(Self { name, spec, strict })
    }

    /// The schema of its arguments (nothing, where it gives none).
    pub(crate) fn schema(&self) -> Json {
        self.spec.get("function").and_then(|f| f.get("parameters")).cloned().unwrap_or_default()
    }

    pub(crate) fn kind(&self, key: &str) -> Kind {
        let schema = self.spec.get("function").and_then(|f| f.get("parameters")).and_then(|p| p.get("properties")).and_then(|p| p.get(key));
        // (a parameter the schema does not name, or says nothing of: text)
        let Some(schema) = schema else { return Kind::Text };
        let mut types = Vec::new();
        types_of(schema, &mut types);
        if types.iter().all(|t| *t == "string") { Kind::Text } else { Kind::Other }
    }
}

fn wrap(function: Json) -> Json {
    Json::Map(vec![("type".into(), Json::Leaf("function".into())), ("function".into(), function)])
}

/// The JSON types a schema allows ("type": one or several; those of its anyOf / oneOf; an enum's values).
fn types_of<'a>(s: &'a Json, out: &mut Vec<&'a str>) {
    match s.get("type") {
        Some(Json::List(l)) => out.extend(l.iter().filter_map(Json::str)),
        Some(t) => out.extend(t.str()),
        None => {}
    }
    for k in ["anyOf", "oneOf", "allOf"] {
        if let Some(Json::List(l)) = s.get(k) {
            l.iter().for_each(|s| types_of(s, out));
        }
    }
    if s.get("type").is_none() {
        if let Some(Json::List(l)) = s.get("enum") {
            out.extend(l.iter().map(|v| if v.str().is_some() { "string" } else { "other" }));
        }
    }
}

// ------------------------------------------------------------------ what the model is told

/// A call an earlier assistant turn made.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Call {
    pub id: String,
    pub name: String,
    /// its arguments, each value as the chat format writes it
    pub args: Vec<(String, String)>,
    /// ... and as they are
    pub json: Json,
}

impl Call {
    pub fn new(id: &str, name: &str, args: &Json) -> Self {
        let json = args.clone();
        let args = match args {
            Json::Map(m) => m.iter().map(|(k, v)| (k.clone(), v.str().map(str::to_owned).unwrap_or_else(|| v.dump()))).collect(),
            _ => Vec::new(),
        };
        Self { id: id.to_owned(), name: name.to_owned(), args, json }
    }

    /// OpenAI's form: the arguments as JSON in a string. (A call cut short is no JSON: its text as it stands, so the
    /// model sees what it wrote.)
    pub fn openai(id: &str, name: &str, args: &str) -> Self {
        if args.trim().is_empty() {
            return Self::new(id, name, &Json::Map(vec![]));
        }
        match serde_json::from_str::<Json>(args) {
            Ok(j) => Self::new(id, name, &j),
            Err(_) => Self { id: id.to_owned(), name: name.to_owned(), args: vec![("arguments".into(), args.to_owned())], json: Json::Map(vec![("arguments".into(), Json::Leaf(args.into()))]) },
        }
    }

    fn text(&self) -> String {
        let mut s = format!("<tool_call>\n<function={}>\n", self.name);
        for (k, v) in &self.args {
            s += &format!("<parameter={k}>\n{v}\n</parameter>\n");
        }
        s + "</function>\n</tool_call>"
    }
}

/// Qwen3.5's system message with the functions in it (`system`: the conversation's own).
fn system35(tools: &[Tool], system: &str) -> String {
    let mut s = "# Tools\n\nYou have access to the following functions:\n\n<tools>".to_owned();
    for t in tools {
        s += "\n";
        s += &t.spec.dump();
    }
    s += "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>";
    if !system.trim().is_empty() {
        s += "\n\n";
        s += system.trim();
    }
    s
}

/// What Qwen4's first system message says of the functions (after the reasoning effort).
#[cfg(test)]
pub fn system4(tools: &[Tool]) -> String {
    let mut s = "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n".to_owned();
    for t in tools {
        s += &t.spec.dump();
        s += "\n";
    }
    s + "</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>"
}

/// Qwen4 writes an assistant turn's calls one after another, right after its text.
pub fn calls4(calls: &[Call]) -> String {
    calls.iter().map(Call::text).collect()
}

/// A conversation as Qwen3.5's turns, (role, text, pictures): the functions in the system message, results in a user
/// turn, calls in their assistant turn's text. An assistant turn after the last question (the model is still at work
/// on it, calling functions) keeps its thinking; earlier ones are without it.
pub fn turns35(msgs: &[ChatMsg], tools: &[Tool]) -> Vec<(String, String, usize)> {
    let mut out: Vec<(String, String, usize)> = Vec::new();
    let system = |m: &ChatMsg| matches!(m.role.as_str(), "system" | "developer");
    let mut from = 0;
    if !tools.is_empty() {
        let own = msgs.first().filter(|m| system(m));
        from = usize::from(own.is_some());
        out.push(("system".into(), system35(tools, own.map(|m| m.text.as_str()).unwrap_or("")), 0));
    }
    let last_question = msgs.iter().rposition(|m| m.role == "user");
    // (the user turn being filled with results)
    let mut results = false;
    for (i, m) in msgs.iter().enumerate().skip(from) {
        if m.role == "tool" {
            let t = format!("<tool_response>\n{}\n</tool_response>", m.text.trim());
            match out.last_mut().filter(|_| results) {
                Some(last) => {
                    last.1 += "\n";
                    last.1 += &t;
                    last.2 += m.pictures().count();
                }
                None => out.push(("user".into(), t, m.pictures().count())),
            }
            results = true;
            continue;
        }
        results = false;
        let role = if system(m) { "system" } else { m.role.as_str() };
        if role != "assistant" {
            out.push((role.into(), m.text.clone(), m.pictures().count()));
            continue;
        }
        let text = m.text.trim();
        let mut t = String::new();
        if last_question.is_some_and(|q| i > q) {
            t += &format!("<think>\n{}\n</think>\n\n", m.reasoning.as_deref().unwrap_or("").trim());
        }
        t += text;
        for (k, c) in m.calls.iter().enumerate() {
            if k > 0 {
                t += "\n";
            } else if !text.is_empty() {
                t += "\n\n";
            }
            t += &c.text();
        }
        out.push(("assistant".into(), t, m.pictures().count()));
    }
    out
}

/// The conversation with each run of results in the order of the calls they answer (Qwen4's format; a run with a
/// result that names no call of the turn before stays as it came).
#[cfg(test)]
pub fn results_in_order(msgs: &[ChatMsg]) -> Vec<&ChatMsg> {
    let mut out: Vec<&ChatMsg> = Vec::new();
    let mut ids: Vec<&str> = Vec::new();
    let mut i = 0;
    while i < msgs.len() {
        if msgs[i].role != "tool" {
            if msgs[i].role == "assistant" {
                ids = msgs[i].calls.iter().map(|c| c.id.as_str()).collect();
            }
            out.push(&msgs[i]);
            i += 1;
            continue;
        }
        let n = msgs[i..].iter().take_while(|m| m.role == "tool").count();
        let mut run: Vec<(Option<usize>, &ChatMsg)> = msgs[i..i + n].iter().map(|m| (m.call_id.as_deref().and_then(|c| ids.iter().position(|x| *x == c)), m)).collect();
        if run.iter().all(|r| r.0.is_some()) {
            run.sort_by_key(|r| r.0);
        }
        out.extend(run.into_iter().map(|r| r.1));
        i += n;
    }
    out
}

// ------------------------------------------------------------------ the calls a model makes

/// What a reply's text turns out to be, as it comes.
#[derive(Debug, PartialEq)]
pub enum Part {
    Text(String),
    /// a call begins: its number in the reply, its function
    Call(usize, String),
    /// the next piece of a call's arguments (the pieces together are one JSON object)
    Args(usize, String),
}

const CALL: &str = "<tool_call>";
const CALL_END: &str = "</tool_call>";
const FUNCTION: &str = "<function=";
const FUNCTION_END: &str = "</function>";
const PARAM: &str = "<parameter=";
const PARAM_END: &str = "</parameter>";

#[derive(Debug)]
enum At {
    Text,
    /// after <tool_call>
    Open,
    /// in a function, between parameters
    Function { params: usize },
    /// in a parameter's value; `sent`: how much of it went out (a text goes out as it comes)
    Param { params: usize, key: String, kind: Kind, sent: usize, begun: bool },
    /// after </function>
    Closing,
}

/// Reads the calls out of a reply as it streams: text passes, a call's arguments come out as JSON (texts piece by
/// piece, so a long one, a file being written, shows as it grows).
pub struct CallSplit {
    tools: Arc<Vec<Tool>>,
    buf: String,
    at: At,
    tool: Option<usize>,
    /// the spaces before the last <tool_call>: text again when it was no call
    gap: String,
    /// calls begun
    pub calls: usize,
}

/// The end of `s` that may be the start of `tag`.
pub(crate) fn tail(s: &str, tag: &str) -> usize {
    (1..tag.len()).rev().find(|k| s.ends_with(&tag[..*k])).unwrap_or(0)
}

/// Whether `s` is cut off inside `tag`.
pub(crate) fn begins(s: &str, tag: &str) -> bool {
    s.len() < tag.len() && tag.starts_with(s)
}

impl CallSplit {
    pub fn new(tools: Arc<Vec<Tool>>) -> Self {
        Self { tools, buf: String::new(), at: At::Text, tool: None, gap: String::new(), calls: 0 }
    }

    pub fn push(&mut self, delta: &str) -> Vec<Part> {
        self.buf.push_str(delta);
        let mut out = Vec::new();
        while self.step(&mut out) {}
        out
    }

    /// What was held back, when the reply has ended. A value cut off in the middle is left open (the arguments are no
    /// JSON then), so that nothing runs on half of it.
    pub fn finish(&mut self) -> Vec<Part> {
        let mut out = Vec::new();
        match std::mem::replace(&mut self.at, At::Text) {
            At::Text => {
                let t = std::mem::take(&mut self.buf);
                let t = if self.calls > 0 { t.trim_end().to_owned() } else { t };
                if !t.is_empty() {
                    out.push(Part::Text(t));
                }
            }
            At::Open => out.push(Part::Text(format!("{}{CALL}{}", self.gap, self.buf))),
            At::Function { params } => out.push(self.args(if params == 0 { "{}" } else { "}" }.into())),
            At::Param { .. } | At::Closing => {}
        }
        self.buf.clear();
        out
    }

    fn args(&self, s: String) -> Part {
        Part::Args(self.calls.saturating_sub(1), s)
    }

    /// The buffer without its first `n` bytes.
    fn eat(&mut self, n: usize) {
        self.buf.drain(..n);
    }

    /// One step: true when there may be more to do with what is there.
    fn step(&mut self, out: &mut Vec<Part>) -> bool {
        let space = self.buf.len() - self.buf.trim_start().len();
        match &mut self.at {
            At::Text => {
                if let Some(i) = self.buf.find(CALL) {
                    let t = self.buf[..i].trim_end().to_owned();
                    self.gap = self.buf[t.len()..i].to_owned();
                    if !t.is_empty() {
                        out.push(Part::Text(t));
                    }
                    self.eat(i + CALL.len());
                    self.at = At::Open;
                    return true;
                }
                // (the spaces before a call are not the reply's)
                let keep = self.buf.len() - tail(&self.buf, CALL);
                let keep = self.buf[..keep].trim_end().len();
                if keep > 0 {
                    out.push(Part::Text(self.buf[..keep].to_owned()));
                    self.eat(keep);
                }
                false
            }
            At::Open => {
                let t = &self.buf[space..];
                if let Some(rest) = t.strip_prefix(FUNCTION) {
                    let Some(end) = rest.find('>') else { return false };
                    let name = rest[..end].trim().to_owned();
                    self.tool = self.tools.iter().position(|t| t.name == name);
                    self.eat(space + FUNCTION.len() + end + 1);
                    out.push(Part::Call(self.calls, name));
                    self.calls += 1;
                    self.at = At::Function { params: 0 };
                    return true;
                }
                if begins(t, FUNCTION) {
                    return false;
                }
                // (no call after all: the reply speaks of one)
                out.push(Part::Text(std::mem::take(&mut self.gap) + CALL));
                self.at = At::Text;
                true
            }
            At::Function { params } => {
                let params = *params;
                let t = &self.buf[space..];
                if let Some(rest) = t.strip_prefix(PARAM) {
                    let Some(end) = rest.find('>') else { return false };
                    let key = rest[..end].trim().to_owned();
                    let kind = self.tool.map(|i| self.tools[i].kind(&key)).unwrap_or(Kind::Text);
                    self.eat(space + PARAM.len() + end + 1);
                    self.at = At::Param { params, key, kind, sent: 0, begun: false };
                    return true;
                }
                if t.starts_with(FUNCTION_END) {
                    self.eat(space + FUNCTION_END.len());
                    let end = self.args(if params == 0 { "{}" } else { "}" }.into());
                    out.push(end);
                    self.at = At::Closing;
                    return true;
                }
                if begins(t, PARAM) || begins(t, FUNCTION_END) {
                    return false;
                }
                // (not part of the format: up to the next tag)
                let skip = space + t.char_indices().skip(1).find(|(_, c)| *c == '<').map(|(i, _)| i).unwrap_or(t.len());
                self.eat(skip);
                !self.buf.is_empty()
            }
            At::Param { params, key, kind, sent, begun } => {
                // the value's end: a </parameter> with another parameter or the function's end after it (the value
                // may have the tag in its text)
                let mut end = None;
                let mut open = None;
                let mut from = 0;
                while let Some(i) = self.buf[from..].find(PARAM_END).map(|i| i + from) {
                    let after = self.buf[i + PARAM_END.len()..].trim_start();
                    if after.starts_with(PARAM) || after.starts_with(FUNCTION_END) {
                        end = Some(i);
                        break;
                    }
                    if begins(after, PARAM) || begins(after, FUNCTION_END) {
                        open = Some(i);
                        break;
                    }
                    from = i + PARAM_END.len();
                }
                // the value: without the line breaks around it
                let first = usize::from(self.buf.starts_with('\n'));
                let upto = end.or(open).unwrap_or_else(|| self.buf.len() - tail(&self.buf, PARAM_END));
                let upto = if self.buf[..upto].ends_with('\n') { upto - 1 } else { upto }.max(first);
                let lead = |begun: &mut bool| -> String {
                    if std::mem::replace(begun, true) {
                        String::new()
                    } else {
                        format!("{}{}:", if *params == 0 { "{" } else { "," }, quoted(key))
                    }
                };
                let n = self.calls.saturating_sub(1);
                match kind {
                    Kind::Text => {
                        let new = self.buf.get(first + *sent..upto).unwrap_or("");
                        if !new.is_empty() || end.is_some() {
                            let opening = !*begun;
                            let mut s = lead(begun);
                            if opening {
                                s.push('"');
                            }
                            let q = quoted(new);
                            s.push_str(&q[1..q.len() - 1]);
                            *sent += new.len();
                            if end.is_some() {
                                s.push('"');
                            }
                            out.push(Part::Args(n, s));
                        }
                    }
                    Kind::Other => {
                        if end.is_some() {
                            let v = typed(&self.buf[first..upto]);
                            out.push(Part::Args(n, lead(begun) + &v.to_string()));
                        }
                    }
                }
                let Some(i) = end else { return false };
                let params = *params + 1;
                self.eat(i + PARAM_END.len());
                self.at = At::Function { params };
                true
            }
            At::Closing => {
                let t = &self.buf[space..];
                if t.starts_with(CALL_END) {
                    self.eat(space + CALL_END.len());
                } else if begins(t, CALL_END) {
                    return false;
                }
                // (a second function in the same <tool_call>)
                self.at = if self.buf.trim_start().starts_with(FUNCTION) { At::Open } else { At::Text };
                true
            }
        }
    }
}

/// A value whose schema allows something else than text: JSON (Python's True / False / None too), else the text.
pub(crate) fn typed(s: &str) -> Value {
    let t = s.trim();
    match t {
        "True" => return Value::Bool(true),
        "False" => return Value::Bool(false),
        "None" => return Value::Null,
        _ => {}
    }
    serde_json::from_str(t).unwrap_or_else(|_| Value::from(s))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn weather() -> Json {
        serde_json::from_str(
            r#"{"type": "function", "function": {"name": "weather", "description": "Weather — 天气", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}, "units": {"anyOf": [{"type": "string"}, {"type": "null"}]}, "opts": {"type": "object"}}, "required": ["city"]}}}"#,
        )
        .unwrap()
    }

    fn tools() -> Arc<Vec<Tool>> {
        Arc::new(vec![Tool::openai(weather()).unwrap()])
    }

    /// The parts put together: (text, [(function, arguments)]).
    fn whole(parts: Vec<Part>) -> (String, Vec<(String, String)>) {
        let (mut text, mut calls) = (String::new(), Vec::<(String, String)>::new());
        for p in parts {
            match p {
                Part::Text(t) => text += &t,
                Part::Call(i, n) => {
                    assert_eq!(i, calls.len());
                    calls.push((n, String::new()));
                }
                Part::Args(i, a) => calls[i].1 += &a,
            }
        }
        (text, calls)
    }

    /// Read at once, and in pieces of every size up to 7 characters: always the same.
    fn read(s: &str) -> (String, Vec<(String, String)>) {
        let chars: Vec<char> = s.chars().collect();
        let run = |n: usize| {
            let mut c = CallSplit::new(tools());
            let mut parts = Vec::new();
            for p in chars.chunks(n) {
                parts.extend(c.push(&p.iter().collect::<String>()));
            }
            parts.extend(c.finish());
            whole(parts)
        };
        let all = run(chars.len().max(1));
        for n in 1..8 {
            assert_eq!(run(n), all, "in pieces of {n}");
        }
        all
    }

    fn json(s: &str) -> Value {
        serde_json::from_str(s).unwrap()
    }

    #[test]
    fn calls_are_read_as_they_stream() {
        let (t, c) = read("Let me look.\n\n<tool_call>\n<function=weather>\n<parameter=city>\nSão \"Paulo\"\n</parameter>\n<parameter=days>\n3\n</parameter>\n<parameter=opts>\n{\"a\": [1, true]}\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=weather>\n<parameter=city>\nOslo\n</parameter>\n</function>\n</tool_call>");
        assert_eq!(t, "Let me look.");
        assert_eq!(c.len(), 2);
        assert_eq!(json(&c[0].1), serde_json::json!({"city": "São \"Paulo\"", "days": 3, "opts": {"a": [1, true]}}));
        assert_eq!(c[0].1, r#"{"city":"São \"Paulo\"","days":3,"opts":{"a":[1,true]}}"#);
        assert_eq!(json(&c[1].1), serde_json::json!({"city": "Oslo"}));
    }

    #[test]
    fn values_keep_their_text() {
        // line breaks, the format's own tags, and an empty value
        let v = "a\n\n  <parameter=x>\nb\n</parameter> and </tool_call>\nc\n";
        let (_, c) = read(&format!("<tool_call>\n<function=weather>\n<parameter=city>\n{v}\n</parameter>\n<parameter=units>\nnull\n</parameter>\n</function>\n</tool_call>"));
        assert_eq!(json(&c[0].1), serde_json::json!({"city": v, "units": null}));
        for empty in ["\n\n</parameter>", "\n</parameter>", "</parameter>"] {
            let (_, c) = read(&format!("<tool_call>\n<function=weather>\n<parameter=city>{empty}\n</function>\n</tool_call>"));
            assert_eq!(json(&c[0].1), serde_json::json!({"city": ""}));
        }
        // a text where the schema says a number stays a text; a function not offered: texts
        let (_, c) = read("<tool_call>\n<function=weather>\n<parameter=days>\nsoon\n</parameter>\n</function>\n</tool_call>");
        assert_eq!(json(&c[0].1), serde_json::json!({"days": "soon"}));
        let (_, c) = read("<tool_call>\n<function=other>\n<parameter=n>\n1\n</parameter>\n</function>\n</tool_call>");
        assert_eq!((c[0].0.as_str(), json(&c[0].1)), ("other", serde_json::json!({"n": "1"})));
        let (_, c) = read("<tool_call>\n<function=weather>\n</function>\n</tool_call>");
        assert_eq!(c[0].1, "{}");
    }

    #[test]
    fn text_passes_and_half_a_call_stays_open() {
        assert_eq!(read("a < b, <tool> and <tool_ca").0, "a < b, <tool> and <tool_ca");
        assert_eq!(read("write <tool_call> to call").0, "write <tool_call> to call");
        assert_eq!(read("done \n").0, "done \n");
        let (t, c) = read("<tool_call>\n<function=weather>\n<parameter=city>\nOsl");
        assert_eq!((t.as_str(), c[0].1.as_str()), ("", "{\"city\":\"Osl"));
        // (only the closing tags missing: the call is whole)
        let (_, c) = read("<tool_call>\n<function=weather>\n<parameter=city>\nOslo\n</parameter>\n</function>");
        assert_eq!(json(&c[0].1), serde_json::json!({"city": "Oslo"}));
    }

    #[test]
    fn long_texts_come_in_pieces() {
        let mut c = CallSplit::new(tools());
        c.push("<tool_call>\n<function=weather>\n<parameter=city>\n");
        assert_eq!(c.push("one"), [Part::Args(0, "{\"city\":\"one".into())]);
        assert_eq!(c.push(" two\n"), [Part::Args(0, " two".into())]);
        assert_eq!(c.push("three"), [Part::Args(0, "\\nthree".into())]);
    }

    #[test]
    fn schemas_keep_their_order() {
        let t = Tool::openai(weather()).unwrap();
        assert!(t.spec.dump().starts_with("{\"type\": \"function\", \"function\": {\"name\": \"weather\", \"description\": \"Weather — 天气\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": "));
        let a: Json = serde_json::from_str(r#"{"name": "weather", "description": "d", "input_schema": {"type": "object"}, "cache_control": {"type": "ephemeral"}}"#).unwrap();
        assert_eq!(Tool::anthropic(&a).unwrap().spec.dump(), r#"{"type": "function", "function": {"name": "weather", "description": "d", "parameters": {"type": "object"}}}"#);
        assert!(Tool::anthropic(&serde_json::from_str(r#"{"type": "web_search_20250305", "name": "web_search"}"#).unwrap()).is_err());
        assert!(Tool::openai(serde_json::from_str(r#"{"type": "web_search"}"#).unwrap()).is_err());
    }
}
