//! A request as its user writes it, read: each value of its body is an input of the node that sends it, named by its
//! key, and so is each word in braces (`{topic}`) in the body, the path or the headers. Written out again it is what was
//! written, letter for letter, but for the values that are others now and those that are left empty, which are left out.

use std::collections::{HashMap, HashSet};
use std::ops::Range;

use serde_json::{Value, json};

/// The most inputs a request has (what is after them goes as it is written): a node's wires are the bits of a `u64`.
pub const MOST: usize = 48;
/// The most values a list takes by its inputs. (A longer one is one input, a text that is JSON.)
const LIST: usize = 8;

/// What an input is on the node.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    /// A text box (`lines`: of several lines), which takes what is wired into it too.
    Text {
        lines: bool,
    },
    Int,
    Float,
    /// A whole number called `seed` (one drawn anew stays below 2³¹, unless what is written is not).
    Seed {
        large: bool,
    },
    Bool,
    /// Only what is wired in: any value (`null`, the next of a list), …
    Wire,
    /// … a file (it is written how one goes in).
    File,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Input {
    pub name: String,
    pub kind: Kind,
    /// What is written there.
    pub start: Value,
    /// Shows once the one before it is wired.
    pub grow: bool,
}

/// What an input holds when the request is written out.
pub enum Given {
    Value(Value),
    File,
}

/// Where the inputs' values are.
pub trait Fill {
    /// (none: empty)
    fn given(&self, name: &str) -> Option<Given>;
    /// An input's file as a text: `base64`, `url`, `mime`, `name`, else a data address.
    fn part(&self, name: &str, what: &str) -> Result<String, String>;
}

/// A body written out.
#[derive(Debug, PartialEq)]
pub enum Sent {
    Nothing,
    Json(String),
    Form(Vec<(String, Field)>),
    /// The file of this input.
    File(String),
    Text(String),
}

/// A form's value: its words, or the file of an input.
#[derive(Debug, PartialEq)]
pub enum Field {
    Words(String),
    File(String),
}

/// A request read: its inputs, and its body with where they go in it.
#[derive(Clone, Debug, Default)]
pub struct Asked {
    pub inputs: Vec<Input>,
    body: Body,
    src: String,
    /// What the values (by where they start) and the lists are.
    roles: HashMap<usize, Role>,
}

#[derive(Clone, Debug, Default)]
enum Body {
    #[default]
    None,
    Json(Node),
    /// Each name, its value and where that starts.
    Form(Vec<(String, Range<usize>)>),
    File(String),
    Text,
}

#[derive(Clone, Debug)]
enum Role {
    /// The value of this input.
    Is(usize),
    /// A text with names in it (its own file is this input's).
    Named(Option<usize>),
    /// A list: its inputs.
    List(Range<usize>),
}

/// What is read of what the user wrote; what is wrong with it, else.
pub fn read(path: &str, headers: &str, body: &str) -> Result<Asked, String> {
    let kind = headers.lines().flat_map(|l| l.split_once(':')).find(|(k, _)| k.trim().eq_ignore_ascii_case("content-type")).map(|(_, v)| v.trim().to_lowercase()).unwrap_or_default();
    let mut found = Finder::default();
    found.words(path, None)?;
    found.words(headers, None)?;
    let before = std::mem::take(&mut found.all);
    let src = body.to_owned();
    let start = src.len() - src.trim_start().len();
    let s = src.trim();
    let shape = if s.is_empty() {
        Body::None
    } else if let Some((n, _)) = name_at(s).filter(|(n, len)| *len == s.len() && is_word(n) && !n.contains('.')) {
        found.word(n, Kind::File)?;
        Body::File(n.to_owned())
    } else if !kind.is_empty() && !kind.contains("json") && !kind.contains("form") {
        found.words(s, None)?;
        Body::Text
    } else if s.starts_with(['{', '[', '"']) && !kind.contains("form") {
        let node = Reader { s: &src, at: start, deep: 0, last: start }.whole()?;
        found.node(&src, &node, &mut Vec::new(), false)?;
        Body::Json(node)
    } else {
        let rows = rows_of(&src);
        let Some(rows) = rows else {
            return Err(if kind.contains("form") { "表单要每行一个 名字=值".into() } else { "请求体要是 JSON，或者每行一个 名字=值 的表单".into() });
        };
        found.form(&src, &rows)?;
        Body::Form(rows)
    };
    let mut asked = found.named(before);
    (asked.body, asked.src) = (shape, src);
    Ok(asked)
}

/// A form's lines, `name=value` each (none: it is no form).
fn rows_of(s: &str) -> Option<Vec<(String, Range<usize>)>> {
    let mut out = Vec::new();
    let mut at = 0;
    for l in s.split_inclusive('\n') {
        let from = at;
        at += l.len();
        if l.trim().is_empty() {
            continue;
        }
        let (k, v) = l.split_once('=')?;
        let name = k.trim();
        if name.is_empty() || !name.chars().all(|c| c.is_alphanumeric() || "_-.[]".contains(c)) {
            return None;
        }
        let lead = from + k.len() + 1 + (v.len() - v.trim_start().len());
        out.push((name.to_owned(), lead..lead + v.trim().len()));
    }
    Some(out)
}

// ---------------------------------------------------------------- names in braces

/// The name in braces a text starts with (`{topic}`, `{data.id}`, `{image.base64}`), and how long it is with them.
pub fn name_at(s: &str) -> Option<(&str, usize)> {
    let inner = s.strip_prefix('{')?;
    let end = inner.find('}').filter(|e| (1..200).contains(e))?;
    let name = &inner[..end];
    let first = name.chars().next()?;
    ((first.is_alphanumeric() || "_@*$".contains(first)) && name.chars().all(|c| c.is_alphanumeric() || "_@*$.-?=[]\\".contains(c))).then_some((name, end + 2))
}

/// Whether a name can be an input's: it starts as a word does. (`{3}` is what a pattern has.)
fn is_word(n: &str) -> bool {
    n.starts_with(|c: char| c.is_alphabetic() || c == '_') && !n.contains(['*', '$', '?', '=', '\\', '['])
}

/// A piece of a text with names in it.
#[derive(Debug, PartialEq)]
pub enum Bit<'a> {
    Text(&'a str),
    /// A name in braces (`{topic}`, `{image.mime}`).
    Name(&'a str),
}

/// A text cut at the names in it. `{{topic}}` is the words `{topic}`; what is in braces and no name stays as it is.
pub fn bits(s: &str) -> Vec<Bit<'_>> {
    let mut out = Vec::new();
    let (mut from, mut i) = (0, 0);
    while let Some(k) = s[i..].find('{') {
        i += k;
        if s[i..].starts_with("{{")
            && let Some((_, len)) = name_at(&s[i + 1..])
            && s[i + 1 + len..].starts_with('}')
        {
            out.extend([Bit::Text(&s[from..i]), Bit::Text(&s[i + 1..i + 1 + len])]);
            i += len + 2;
            from = i;
        } else if let Some((n, len)) = name_at(&s[i..]) {
            out.extend([Bit::Text(&s[from..i]), Bit::Name(n)]);
            i += len;
            from = i;
        } else {
            i += 1;
        }
    }
    out.push(Bit::Text(&s[from..]));
    out.retain(|b| *b != Bit::Text(""));
    out
}

const PARTS: [&str; 4] = ["base64", "url", "mime", "name"];

/// Whether a name says how the file of the value it stands in is written (`{name}` only beside another of them: by
/// itself it is a word like any).
fn is_part(n: &str, of: &[Bit]) -> bool {
    PARTS[..3].contains(&n) || (n == "name" && of.iter().any(|b| matches!(b, Bit::Name(x) if PARTS[..3].contains(x))))
}

fn is_input(n: &str) -> bool {
    is_word(n) && n != "key"
}

const KEY_SAID: &str = "密钥由提供商带着，不写在请求里";

// ---------------------------------------------------------------- what is an input

/// Keys that say which kind of thing an entry of a list is: no inputs there.
const SAYS_KIND: [&str; 2] = ["type", "role"];

#[derive(Default)]
struct Finder {
    all: Vec<Found>,
    roles: Vec<(usize, Was)>,
}

struct Found {
    path: Vec<String>,
    kind: Kind,
    start: Value,
    /// A list's values (`start` is none).
    list: Option<Vec<Value>>,
    /// A word in braces: the input of that name, where there is one.
    word: bool,
}

/// A role before the inputs have their numbers: by their place among what was found.
enum Was {
    Is(usize),
    Named(Option<usize>),
    List(usize),
}

impl Finder {
    fn put(&mut self, path: &[String], kind: Kind, start: Value) -> usize {
        self.all.push(Found { path: path.to_vec(), kind, start, list: None, word: false });
        self.all.len() - 1
    }

    fn word(&mut self, n: &str, kind: Kind) -> Result<(), String> {
        if n == "key" {
            return Err(KEY_SAID.into());
        }
        self.all.push(Found { path: vec![n.to_owned()], kind, start: json!(""), list: None, word: true });
        Ok(())
    }

    /// The words in a text. `own`: where it stands, when it is a value of the body (the parts of its own file are no
    /// words).
    fn words(&mut self, s: &str, own: Option<&[String]>) -> Result<Option<usize>, String> {
        let bits = bits(s);
        let mut at = None;
        for b in &bits {
            let Bit::Name(n) = b else { continue };
            if let Some(path) = own.filter(|_| is_part(n, &bits)) {
                at = Some(at.unwrap_or_else(|| self.put(path, Kind::File, Value::Null)));
            } else if *n == "key" {
                return Err(KEY_SAID.into());
            } else if is_word(n) {
                let part = n.rsplit_once('.').is_some_and(|(_, p)| PARTS.contains(&p));
                let last = n.split('.').next().unwrap_or(n);
                self.word(n, if part { Kind::File } else { Kind::Text { lines: own.is_some() && says_words(last) } })?;
            }
        }
        Ok(at)
    }

    fn node(&mut self, src: &str, n: &Node, path: &mut Vec<String>, listed: bool) -> Result<(), String> {
        match &n.what {
            What::Object(members) => {
                for (key, _, child) in members {
                    path.push(key.clone());
                    self.node(src, child, path, listed)?;
                    path.pop();
                }
            }
            What::List(of) => {
                let plain = |n: &Node| match &n.what {
                    What::Text(_) => !bits(&src[n.at.start + 1..n.at.end - 1]).iter().any(|b| matches!(b, Bit::Name(n) if is_input(n) || *n == "key")),
                    What::Value(_) => true,
                    _ => false,
                };
                let single = |n: &Node| matches!(n.what, What::Text(_) | What::Value(_));
                if of.len() <= LIST && of.iter().all(plain) {
                    let list = of.iter().map(|n| n.what.value()).collect();
                    self.all.push(Found { path: path.clone(), kind: Kind::Wire, start: Value::Null, list: Some(list), word: false });
                    self.roles.push((n.at.start, Was::List(self.all.len() - 1)));
                } else if of.iter().all(|n| single(n) && plain(n)) || of.iter().any(|n| matches!(n.what, What::List(_))) {
                    // (a list of lists, a long one: written by hand)
                    let i = self.put(path, Kind::Text { lines: false }, json!(&src[n.at.clone()]));
                    self.roles.push((n.at.start, Was::Is(i)));
                } else {
                    for (i, child) in of.iter().enumerate() {
                        path.push(i.to_string());
                        self.node(src, child, path, true)?;
                        path.pop();
                    }
                }
            }
            What::Text(s) => {
                let raw = &src[n.at.start + 1..n.at.end - 1];
                if bits(raw).iter().any(|b| matches!(b, Bit::Name(n) if is_word(n))) {
                    let own = self.words(raw, Some(path))?;
                    self.roles.push((n.at.start, Was::Named(own)));
                    return Ok(());
                }
                let key = path.last().map_or("", String::as_str);
                if listed && SAYS_KIND.contains(&key) && !s.is_empty() {
                    return Ok(());
                }
                let i = self.put(path, Kind::Text { lines: s.contains('\n') || (s.chars().count() > 40 && s.contains(char::is_whitespace)) || says_words(key) }, json!(s));
                self.roles.push((n.at.start, Was::Is(i)));
            }
            What::Value(v) => {
                let i = self.put(path, kind_of(v, path.last().map_or("", String::as_str)), v.clone());
                self.roles.push((n.at.start, Was::Is(i)));
            }
        }
        Ok(())
    }

    fn form(&mut self, src: &str, rows: &[(String, Range<usize>)]) -> Result<(), String> {
        let named = |v: &str| bits(v).iter().any(|b| matches!(b, Bit::Name(n) if is_word(n)));
        for (i, (name, at)) in rows.iter().enumerate() {
            let v = &src[at.clone()];
            // (`image[]=` is a list, however many of it there are)
            let same = || rows.iter().filter(|(n, _)| n == name).map(|(_, at)| &src[at.clone()]).collect::<Vec<_>>();
            let base = name.strip_suffix("[]").filter(|b| !b.is_empty());
            if let Some(base) = base.filter(|_| same().len() <= LIST && !same().iter().any(|v| named(v))) {
                if rows[..i].iter().all(|(n, _)| n != name) {
                    let list = same().iter().map(|v| form_value(v)).collect();
                    self.all.push(Found { path: vec![base.to_owned()], kind: Kind::Wire, start: Value::Null, list: Some(list), word: false });
                    self.roles.push((at.start, Was::List(self.all.len() - 1)));
                }
                continue;
            }
            let path = [base.unwrap_or(name).to_owned()];
            if named(v) {
                let own = self.words(v, Some(&path))?;
                self.roles.push((at.start, Was::Named(own)));
                continue;
            }
            let start = form_value(v);
            let kind = if start.is_string() { Kind::Text { lines: v.chars().count() > 40 && v.contains(' ') || says_words(name) } } else { kind_of(&start, name) };
            let i = self.put(&path, kind, start);
            self.roles.push((at.start, Was::Is(i)));
        }
        Ok(())
    }

    /// All that was found (`before`: in the path and the headers) with its names: each value its key, with as much of
    /// where it stands as tells it from the others.
    fn named(self, before: Vec<Found>) -> Asked {
        let first = before.len();
        let all: Vec<Found> = before.into_iter().chain(self.all).collect();
        let paths: Vec<&[String]> = all.iter().filter(|f| !f.word).map(|f| &*f.path).collect();
        let mut names = short(&paths).into_iter();
        let names: Vec<String> = all.iter().map(|f| if f.word { f.path[0].clone() } else { names.next().unwrap_or_default() }).collect();
        let values: HashSet<&str> = all.iter().zip(&names).filter(|(f, _)| !f.word).map(|(_, n)| n.as_str()).collect();
        let mut out = Asked::default();
        let mut taken: HashSet<String> = HashSet::new();
        // (by its place among what was found: its inputs)
        let mut at: Vec<Option<Range<usize>>> = Vec::new();
        for (f, name) in all.iter().zip(&names) {
            if f.word {
                // (a value's own name, or a word written before: that one)
                let root = root_of(name, |n| values.contains(n) || taken.contains(n));
                match out.inputs.iter().position(|i| i.name == root) {
                    Some(i) if out.inputs[i].kind == Kind::File && f.kind != Kind::File && !values.contains(root) => out.inputs[i].kind = f.kind,
                    Some(_) => {}
                    None if !values.contains(root) && out.inputs.len() < MOST => {
                        taken.insert(root.to_owned());
                        out.inputs.push(Input { name: root.to_owned(), kind: f.kind, start: json!(""), grow: false });
                    }
                    None => {}
                }
                at.push(None);
                continue;
            }
            let from = out.inputs.len();
            match &f.list {
                Some(list) if from + LIST <= MOST => {
                    let gap = if name.ends_with(|c: char| c.is_ascii_digit()) { "_" } else { "" };
                    for i in 0..LIST {
                        let (kind, start) = match list.get(i) {
                            Some(Value::String(s)) if s.is_empty() => (Kind::Wire, json!("")),
                            Some(v) => (kind_of(v, ""), v.clone()),
                            None => (Kind::Wire, Value::Null),
                        };
                        out.inputs.push(Input { name: free(&mut taken, format!("{name}{gap}{}", i + 1)), kind, start, grow: i > 0 && i >= list.len() });
                    }
                }
                None if from < MOST => out.inputs.push(Input { name: free(&mut taken, name.clone()), kind: f.kind, start: f.start.clone(), grow: false }),
                _ => {
                    at.push(None);
                    continue;
                }
            }
            at.push(Some(from..out.inputs.len()));
        }
        for (start, was) in self.roles {
            let of = |i: usize| at.get(first + i).cloned().flatten();
            let role = match was {
                Was::Is(i) => of(i).map(|r| Role::Is(r.start)),
                Was::Named(own) => Some(Role::Named(own.and_then(of).map(|r| r.start))),
                Was::List(i) => of(i).map(Role::List),
            };
            if let Some(role) = role {
                out.roles.insert(start, role);
            }
        }
        out
    }
}

/// A name not taken yet.
fn free(taken: &mut HashSet<String>, name: String) -> String {
    let n = std::iter::once(name.clone()).chain((2..).map(|k| format!("{name}_{k}"))).find(|n| !taken.contains(n)).unwrap_or(name);
    taken.insert(n.clone());
    n
}

/// The input a name in braces is of: one it names whole or up to a dot (`image.base64`), else its first part.
fn root_of(name: &str, known: impl Fn(&str) -> bool) -> &str {
    let ends = name.match_indices('.').map(|(i, _)| i).chain([name.len()]);
    ends.rev().map(|e| &name[..e]).find(|n| known(n)).unwrap_or_else(|| name.split('.').next().unwrap_or(name))
}

/// Values by their keys: each its last one, or as much of its path as tells it from the others (never one that starts
/// with a number: what the number is in goes with it).
fn short(paths: &[&[String]]) -> Vec<String> {
    let number = |s: &String| s.bytes().all(|b| b.is_ascii_digit());
    let whole = |p: &[String], mut n: usize| {
        while n < p.len() && number(&p[p.len() - n]) {
            n += 1;
        }
        n
    };
    let mut long: Vec<usize> = paths.iter().map(|p| whole(p, 1)).collect();
    let name = |p: &[String], n: usize| p[p.len() - n.min(p.len())..].iter().map(|s| if s.is_empty() { "_" } else { s }).collect::<Vec<_>>().join(".");
    loop {
        let names: Vec<String> = paths.iter().zip(&long).map(|(p, n)| name(p, *n)).collect();
        let mut seen: HashMap<&str, usize> = HashMap::new();
        for n in &names {
            *seen.entry(n).or_default() += 1;
        }
        let mut grew = false;
        for (i, n) in names.iter().enumerate() {
            if seen[n.as_str()] > 1 && long[i] < paths[i].len() {
                long[i] = whole(paths[i], long[i] + 1);
                grew = true;
            }
        }
        if !grew {
            // (a body that is one value has no key)
            return names.into_iter().map(|n| if n.is_empty() { "body".into() } else { n }).collect();
        }
    }
}

/// Whether what stands under a key is sentences, by its last word (`negativePrompt`, `input_text`).
fn says_words(key: &str) -> bool {
    let cut = key.char_indices().filter(|(_, c)| c.is_uppercase()).map(|(i, _)| i).last().unwrap_or(0);
    let last = key[cut..].rsplit(|c: char| !c.is_alphanumeric()).next().unwrap_or_default().to_lowercase();
    ["prompt", "text", "content", "contents", "instruction", "instructions", "lyrics", "description", "caption", "message", "query", "question", "system", "script", "transcript", "input"].contains(&last.as_str())
}

fn kind_of(v: &Value, key: &str) -> Kind {
    match v {
        Value::Bool(_) => Kind::Bool,
        Value::Number(n) if n.is_f64() => Kind::Float,
        Value::Number(n) if key == "seed" => Kind::Seed { large: n.as_f64().is_some_and(|x| x >= 2_147_483_648.0) },
        Value::Number(_) => Kind::Int,
        Value::String(s) => Kind::Text { lines: s.contains('\n') },
        _ => Kind::Wire,
    }
}

/// A form's value by what it looks like (all of them are sent as words).
fn form_value(s: &str) -> Value {
    let digits = s.strip_prefix('-').unwrap_or(s);
    let (whole, part) = digits.split_once('.').unwrap_or((digits, "0"));
    let all = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    let number = all(whole) && all(part) && (whole == "0" || !whole.starts_with('0')) && s.len() < 16;
    match s {
        "true" => json!(true),
        "false" => json!(false),
        s if number => serde_json::from_str(s).unwrap_or_else(|_| json!(s)),
        s => json!(s),
    }
}

// ---------------------------------------------------------------- JSON, and where in it things are

#[derive(Clone, Debug)]
struct Node {
    at: Range<usize>,
    what: What,
}

#[derive(Clone, Debug)]
enum What {
    /// Each member's key, where that starts, and its value.
    Object(Vec<(String, usize, Node)>),
    List(Vec<Node>),
    Text(String),
    Value(Value),
}

impl What {
    fn value(&self) -> Value {
        match self {
            What::Text(s) => json!(s),
            What::Value(v) => v.clone(),
            _ => Value::Null,
        }
    }
}

struct Reader<'a> {
    s: &'a str,
    at: usize,
    deep: usize,
    /// Where what was read last ends.
    last: usize,
}

impl Reader<'_> {
    fn line(&self, at: usize) -> usize {
        self.s[..at.min(self.s.len())].matches('\n').count() + 1
    }

    fn wrong<T>(&self) -> Result<T, String> {
        Err(format!("请求体第 {} 行不是对的 JSON", self.line(self.at)))
    }

    fn space(&mut self) -> Option<u8> {
        let rest = &self.s[self.at..];
        self.at += rest.len() - rest.trim_start_matches([' ', '\t', '\r', '\n']).len();
        self.s.as_bytes().get(self.at).copied()
    }

    fn whole(mut self) -> Result<Node, String> {
        let n = self.value()?;
        if self.space().is_some() { self.wrong() } else { Ok(n) }
    }

    /// The end of a list or an object (true), or the comma before what is next in it.
    fn next(&mut self, close: u8) -> Result<bool, String> {
        self.last = self.at;
        match self.space() {
            Some(c) if c == close => {
                self.at += 1;
                Ok(true)
            }
            Some(b',') => {
                let comma = self.at;
                self.at += 1;
                match self.space() {
                    Some(b']' | b'}') => Err(format!("请求体第 {} 行多了个逗号", self.line(comma))),
                    _ => Ok(false),
                }
            }
            Some(b'"' | b'{' | b'[' | b'0'..=b'9' | b'-' | b't' | b'f' | b'n') => Err(format!("请求体第 {} 行少个逗号", self.line(self.last))),
            _ => self.wrong(),
        }
    }

    fn text(&mut self) -> Result<String, String> {
        let from = self.at;
        let mut i = from + 1;
        let b = self.s.as_bytes();
        while i < b.len() && b[i] != b'"' && b[i] >= 0x20 {
            i += if b[i] == b'\\' { 2 } else { 1 };
        }
        if i >= b.len() || b[i] != b'"' {
            return self.wrong();
        }
        let Ok(s) = serde_json::from_str(&self.s[from..=i]) else { return self.wrong() };
        self.at = i + 1;
        Ok(s)
    }

    fn value(&mut self) -> Result<Node, String> {
        let c = self.space();
        let from = self.at;
        self.deep += 1;
        if self.deep > 100 {
            return self.wrong();
        }
        let what = match c {
            Some(b'{') => {
                self.at += 1;
                let mut all = Vec::new();
                let mut done = self.space() == Some(b'}');
                if done {
                    self.at += 1;
                }
                while !done {
                    if self.space() != Some(b'"') {
                        return self.wrong();
                    }
                    let k = self.at;
                    let key = self.text()?;
                    if self.space() != Some(b':') {
                        return self.wrong();
                    }
                    self.at += 1;
                    all.push((key, k, self.value()?));
                    done = self.next(b'}')?;
                }
                What::Object(all)
            }
            Some(b'[') => {
                self.at += 1;
                let mut all = Vec::new();
                let mut done = self.space() == Some(b']');
                if done {
                    self.at += 1;
                }
                while !done {
                    all.push(self.value()?);
                    done = self.next(b']')?;
                }
                What::List(all)
            }
            Some(b'"') => What::Text(self.text()?),
            _ => {
                let len = self.s[from..].find(|c: char| !(c.is_ascii_alphanumeric() || "+-.".contains(c))).unwrap_or(self.s.len() - from);
                let Ok(v) = serde_json::from_str(&self.s[from..from + len]) else { return self.wrong() };
                self.at = from + len;
                What::Value(v)
            }
        };
        self.deep -= 1;
        Ok(Node { at: from..self.at, what })
    }
}

// ---------------------------------------------------------------- written out

/// Whether a value is the one that is written (a number may have come back as another kind of number).
pub fn same(a: &Value, b: &Value) -> bool {
    a == b || (a.is_number() && a.as_f64() == b.as_f64())
}

/// A number without the point a whole one does not need.
fn number(v: &Value) -> Value {
    match v.as_f64() {
        Some(x) if v.is_f64() && x.fract() == 0.0 && x.abs() < 9e15 => json!(x as i64),
        _ => v.clone(),
    }
}

fn words(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        v => number(v).to_string(),
    }
}

/// A text as it stands between the quotes of a JSON one.
fn quoted(s: &str) -> String {
    let q = json!(s).to_string();
    q[1..q.len() - 1].to_owned()
}

/// What stands for a name in braces.
enum Put {
    /// It has nothing in it (`file`: and that would be a file).
    Empty {
        file: bool,
    },
    Value(Value),
    /// It has a text where the parts of a file were asked for: that text, whole, is the value.
    Whole(String),
}

impl Asked {
    pub fn input(&self, name: &str) -> Option<&Input> {
        self.inputs.iter().find(|i| i.name == name)
    }

    /// What a name in braces stands for (`None`: it is no input of the request).
    pub fn lookup(&self, name: &str, fill: &dyn Fill) -> Result<Option<Value>, String> {
        let root = root_of(name, |n| self.input(n).is_some());
        if self.input(root).is_none() {
            return Ok(None);
        }
        Ok(Some(match self.stand(name, None, fill)? {
            Put::Empty { .. } => Value::Null,
            Put::Value(v) => v,
            Put::Whole(s) => json!(s),
        }))
    }

    fn stand(&self, name: &str, own: Option<usize>, fill: &dyn Fill) -> Result<Put, String> {
        let (root, what) = match own {
            Some(i) => (self.inputs[i].name.as_str(), name),
            None => {
                let root = root_of(name, |n| self.input(n).is_some());
                (root, name[root.len()..].trim_start_matches('.'))
            }
        };
        let part = PARTS.contains(&what);
        match fill.given(root) {
            None => Ok(Put::Empty { file: part }),
            Some(Given::File) if what.is_empty() || part => Ok(Put::Value(json!(fill.part(root, what)?))),
            Some(Given::Value(v)) if what.is_empty() => Ok(Put::Value(v)),
            // (an address, or a data address, in place of the file)
            Some(Given::Value(Value::String(s))) if part => Ok(match (s.strip_prefix("data:").and_then(|d| d.split_once(";base64,")), what) {
                (Some((_, data)), "base64") => Put::Value(json!(data)),
                (Some((mime, _)), "mime") => Put::Value(json!(mime.split(';').next().unwrap_or_default())),
                _ => Put::Whole(s),
            }),
            // (a text that is JSON: what is at a path of it)
            Some(Given::Value(Value::String(s))) => {
                let inside = serde_json::from_str::<Value>(&s).ok().and_then(|v| super::found(&v, what).first().map(|v| (*v).clone()));
                inside.map(Put::Value).ok_or_else(|| format!("「{root}」里没有 {what}"))
            }
            Some(Given::Value(_)) => Err(format!("「{root}」里没有 {what}")),
            Some(Given::File) => Err(format!("没有 {{{name}}}：文件可以写 {{{root}.base64}}、{{{root}.url}}、{{{root}.mime}}、{{{root}.name}}")),
        }
    }

    /// A text with its names written out, each as `put` writes it; `None`: what it says is not there. A name by itself
    /// is the value it stands for.
    fn say(&self, s: &str, own: Option<usize>, fill: &dyn Fill, put: &dyn Fn(&str) -> String) -> Result<Option<Result<String, Value>>, String> {
        let bits = bits(s);
        let (mut out, mut empty, mut none, mut said) = (String::new(), false, false, false);
        for b in &bits {
            let n = match b {
                Bit::Text(t) => {
                    out += t;
                    said |= !t.trim().is_empty();
                    continue;
                }
                Bit::Name(n) => *n,
            };
            if !is_word(n) {
                out += &format!("{{{n}}}");
                said = true;
                continue;
            }
            match self.stand(n, own.filter(|_| is_part(n, &bits)), fill)? {
                Put::Empty { file } => (empty, none) = (true, none || file),
                Put::Whole(s) => return Ok(Some(Ok(put(&s)))),
                Put::Value(v) if bits.len() == 1 => return Ok(Some(Err(v))),
                Put::Value(v) => {
                    out += &put(&words(&v));
                    said = true;
                }
            }
        }
        Ok((!none && (said || !empty)).then_some(Ok(out)))
    }

    /// A line of the path or the headers with its names written out (`None`: one of them has nothing in it).
    pub fn line(&self, s: &str, fill: &dyn Fill, put: &dyn Fn(&str) -> String) -> Result<Result<String, String>, String> {
        let mut out = String::new();
        for b in bits(s) {
            match b {
                Bit::Text(t) => out += t,
                Bit::Name("key") => return Err(KEY_SAID.into()),
                Bit::Name(n) if !is_word(n) => out += &format!("{{{n}}}"),
                Bit::Name(n) => match self.stand(n, None, fill)? {
                    Put::Empty { .. } => return Ok(Err(root_of(n, |n| self.input(n).is_some()).to_owned())),
                    Put::Value(v) => out += &put(&words(&v)),
                    Put::Whole(s) => out += &put(&s),
                },
            }
        }
        Ok(Ok(out))
    }

    pub fn body(&self, fill: &dyn Fill) -> Result<Sent, String> {
        Ok(match &self.body {
            Body::None => Sent::Nothing,
            Body::File(n) => match fill.given(n) {
                None => return Err(format!("「{n}」是空的")),
                Some(Given::File) => Sent::File(n.clone()),
                Some(Given::Value(v)) => Sent::Text(words(&v)),
            },
            Body::Text => Sent::Text(match self.say(self.src.trim(), None, fill, &str::to_owned)? {
                Some(Ok(s)) => s,
                Some(Err(v)) => words(&v),
                None => String::new(),
            }),
            Body::Form(rows) => Sent::Form(self.form(rows, fill)?),
            Body::Json(n) => Sent::Json(self.json(n, false, &mut false, fill)?.unwrap_or_else(|| if matches!(n.what, What::List(_)) { "[]".into() } else { "{}".into() })),
        })
    }

    /// An input's value as JSON, where it is not the one written.
    fn value(&self, i: usize, fill: &dyn Fill) -> Result<Option<String>, String> {
        let input = &self.inputs[i];
        Ok(match fill.given(&input.name) {
            None => None,
            Some(Given::File) => Some(json!(fill.part(&input.name, "")?).to_string()),
            Some(Given::Value(v)) => Some(match (&input.start, &v) {
                // (a text is there: a text goes there)
                (Value::String(_), v) => json!(words(v)).to_string(),
                (_, Value::String(s)) if matches!(serde_json::from_str(s), Ok(Value::Array(_) | Value::Object(_))) => s.clone(),
                (_, v) => number(v).to_string(),
            }),
        })
    }

    /// A value of the body written out (`None`: left out). `listed`: it stands in an entry of a list. `lost`: something
    /// in it was left out.
    fn json(&self, n: &Node, listed: bool, lost: &mut bool, fill: &dyn Fill) -> Result<Option<String>, String> {
        let src = &self.src;
        let written = || src[n.at.clone()].to_owned();
        let role = self.roles.get(&n.at.start);
        // (what is kept, between the marks and the spaces that were around it)
        let joined = |kept: &[(usize, String)], from: &[usize], ends: &[usize]| {
            let (Some(first), Some(last)) = (from.first(), ends.last()) else { return written() };
            let mut out = src[n.at.start..*first].to_owned();
            for (k, (i, s)) in kept.iter().enumerate() {
                if k > 0 {
                    out += &src[ends[i - 1]..from[*i]];
                }
                out += s;
            }
            out + &src[*last..n.at.end]
        };
        match (&n.what, role) {
            (What::List(of), Some(Role::List(range))) => {
                let mut all: Vec<String> = Vec::new();
                let mut own = true;
                for (k, i) in range.clone().enumerate() {
                    let as_is = of.get(k).filter(|_| matches!(fill.given(&self.inputs[i].name), Some(Given::Value(v)) if same(&v, &self.inputs[i].start)));
                    match as_is {
                        Some(n) => all.push(src[n.at.clone()].to_owned()),
                        None => {
                            let v = self.value(i, fill)?;
                            own &= v.is_none() && k >= of.len();
                            all.extend(v);
                        }
                    }
                }
                if all.is_empty() {
                    *lost = true;
                    return Ok(None);
                }
                Ok(Some(if own { written() } else { format!("[{}]", all.join(", ")) }))
            }
            (What::List(of), None) => {
                let (mut kept, mut gone) = (Vec::new(), false);
                for (i, c) in of.iter().enumerate() {
                    match self.json(c, true, &mut gone, fill)? {
                        Some(s) => kept.push((i, s)),
                        None => gone = true,
                    }
                }
                *lost |= gone;
                if gone && kept.is_empty() {
                    return Ok(None);
                }
                let (from, ends): (Vec<_>, Vec<_>) = of.iter().map(|c| (c.at.start, c.at.end)).unzip();
                Ok(Some(joined(&kept, &from, &ends)))
            }
            (What::Object(of), _) => {
                let (mut kept, mut gone) = (Vec::new(), false);
                for (i, (_, k, c)) in of.iter().enumerate() {
                    match self.json(c, listed, &mut gone, fill)? {
                        Some(s) => kept.push((i, format!("{}{s}", &src[*k..c.at.start]))),
                        None => gone = true,
                    }
                }
                *lost |= gone;
                // (an entry that only says what it would have been)
                if gone && (kept.is_empty() || (listed && kept.iter().all(|(i, _)| SAYS_KIND.contains(&of[*i].0.as_str())))) {
                    return Ok(None);
                }
                let (from, ends): (Vec<_>, Vec<_>) = of.iter().map(|(_, k, c)| (*k, c.at.end)).unzip();
                Ok(Some(joined(&kept, &from, &ends)))
            }
            (_, Some(Role::Is(i))) => match fill.given(&self.inputs[*i].name) {
                Some(Given::Value(v)) if same(&v, &self.inputs[*i].start) => Ok(Some(written())),
                // (a list of lists is there as a text)
                Some(Given::Value(Value::String(s))) if matches!(n.what, What::List(_)) && serde_json::from_str::<Value>(&s).is_ok() => Ok(Some(s)),
                _ => self.value(*i, fill),
            },
            (What::Text(_), Some(Role::Named(own))) => Ok(match self.say(&src[n.at.start + 1..n.at.end - 1], *own, fill, &quoted)? {
                Some(Ok(s)) => Some(format!("\"{s}\"")),
                Some(Err(v)) => Some(number(&v).to_string()),
                None => None,
            }),
            _ => Ok(Some(written())),
        }
    }

    fn form(&self, rows: &[(String, Range<usize>)], fill: &dyn Fill) -> Result<Vec<(String, Field)>, String> {
        let mut out = Vec::new();
        let field = |i: usize, written: Option<&str>| {
            let input = &self.inputs[i];
            match fill.given(&input.name)? {
                Given::File => Some(Field::File(input.name.clone())),
                Given::Value(v) => Some(Field::Words(written.filter(|_| same(&v, &input.start)).map_or_else(|| words(&v), str::to_owned))),
            }
        };
        let mut lists: HashSet<&str> = HashSet::new();
        for (name, at) in rows {
            let v = &self.src[at.clone()];
            match self.roles.get(&at.start) {
                Some(Role::Is(i)) => out.extend(field(*i, Some(v)).map(|f| (name.clone(), f))),
                Some(Role::List(range)) => {
                    lists.insert(name);
                    let written: Vec<&str> = rows.iter().filter(|(n, _)| n == name).map(|(_, at)| &self.src[at.clone()]).collect();
                    out.extend(range.clone().enumerate().filter_map(|(k, i)| Some((name.clone(), field(i, written.get(k).copied())?))));
                }
                Some(Role::Named(own)) => {
                    // (a file by itself is sent as one)
                    if let [Bit::Name(n)] = bits(v)[..]
                        && !is_part(n, &[])
                        && self.input(n).is_some()
                        && matches!(fill.given(n), Some(Given::File))
                    {
                        out.push((name.clone(), Field::File(n.to_owned())));
                        continue;
                    }
                    match self.say(v, *own, fill, &str::to_owned)? {
                        Some(Ok(s)) => out.push((name.clone(), Field::Words(s))),
                        Some(Err(v)) => out.push((name.clone(), Field::Words(words(&v)))),
                        None => {}
                    }
                }
                None if lists.contains(name.as_str()) => {}
                None => out.push((name.clone(), Field::Words(v.to_owned()))),
            }
        }
        Ok(out)
    }
}

// ---------------------------------------------------------------- what comes out of it

/// A result: what it is called, and where it is.
#[derive(Clone, Debug, PartialEq)]
pub struct Output {
    pub name: String,
    pub at: String,
}

/// The results as they are written, one a line: `name: place`, or a place by itself, called by its last key.
pub fn outputs(s: &str) -> Vec<Output> {
    let lines: Vec<&str> = s.lines().map(str::trim).filter(|l| !l.is_empty()).take(MOST).collect();
    let given = |l: &str| {
        let (n, at) = l.split_once(':')?;
        let (n, at) = (n.trim(), at.trim());
        (!n.is_empty() && !at.is_empty() && !at.starts_with("//") && !n.contains(['{', '}', '/', '.', '[', '*', '$', '"'])).then(|| (n.to_owned(), at.to_owned()))
    };
    let lines: Vec<(Option<String>, String)> = lines.into_iter().map(|l| given(l).map_or_else(|| (None, l.to_owned()), |(n, at)| (Some(n), at))).collect();
    let paths: Vec<Vec<String>> = lines.iter().filter(|(n, _)| n.is_none()).map(|(_, at)| keys_of(at)).collect();
    let mut names = short(&paths.iter().map(Vec::as_slice).collect::<Vec<_>>()).into_iter();
    let mut taken = HashSet::new();
    lines
        .into_iter()
        .map(|(n, at)| {
            let n = n.unwrap_or_else(|| names.next().unwrap_or_default());
            Output { name: free(&mut taken, n), at }
        })
        .collect()
}

/// The keys on the way to a place (of an address: its parts; of words with names in them: the first name's).
fn keys_of(at: &str) -> Vec<String> {
    let l = super::line(at);
    let name = |s: &str| bits(s).iter().find_map(|b| if let Bit::Name(n) = b { Some((*n).to_owned()) } else { None });
    let place = if super::asks(at) {
        let parts: Vec<String> = l.path.split(['?', '#']).next().unwrap_or_default().split('/').filter(|p| !p.is_empty() && !p.contains(['{', ':'])).map(str::to_owned).collect();
        if let Some(last) = parts.last() {
            return vec![last.clone()];
        }
        name(l.path).unwrap_or_default()
    } else {
        name(at).unwrap_or_else(|| at.to_owned())
    };
    let keys: Vec<String> = super::dotted(&place).split('.').filter(|k| !k.is_empty() && *k != "*" && !k.starts_with('?')).map(str::to_owned).collect();
    if keys.is_empty() { vec!["result".into()] } else { keys }
}
