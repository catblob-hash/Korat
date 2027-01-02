//! The text nodes. ComfyUI's (nodes_string, and Truncate Text of nodes_dataset) are where they come from, and they work as Python's
//! `str` and `re` do: lengths and places count characters, case changes are Unicode's. Every text is a widget with a socket, so each
//! node works item by item on the lists wired in. A Text's inputs are the names written in it (see `shapes`), and what comes in is
//! written as Python's `str.format` would ([`parse`], [`fill`]).

use std::sync::LazyLock;

use fancy_regex::{Captures, Regex};
use serde_json::Value;

use super::local::{LocalOut, Nums, cyc, num_of, str_of};
use super::more::{GROW, option_lines};
use super::{Data, Do, Params, number_text};

pub const CASES: &[&str] = &["全大写", "全小写", "句首大写", "单词首字母大写"];
pub const TRIMS: &[&str] = &["两端", "开头", "结尾"];
pub const COMPARES: &[&str] = &["相同", "包含", "开头是", "结尾是", "匹配正则"];
pub const EXTRACTS: &[&str] = &["第一个匹配", "全部匹配"];

/// Join Text's separator, as it is typed on its one line ([`unescaped`]).
pub const SEPARATOR: &str = "separator";

pub fn run(op: Do, nums: &Nums, ins: &[Option<Data>]) -> Result<LocalOut, String> {
    let ps = || -> Vec<Params> { (0..nums.len().max(1)).map(|k| nums.params(k)).collect() };
    let s = |p: &Params, k: &str| str_of(p, k);
    let flag = |p: &Params, k: &str| p.get(k).and_then(Value::as_bool).unwrap_or(false);
    let count = |p: &Params, k: &str| num_of(p, k).max(0.0) as usize;
    let texts = |f: &dyn Fn(&Params) -> Result<String, String>| ps().iter().map(f).collect::<Result<Vec<_>, _>>().map(|v| vec![Data::Text(v)]);
    let made = match op {
        Do::TextBox => text_box(nums, ins).map(|v| vec![Data::Text(v)]),
        Do::TextJoin => {
            let all: Vec<String> = ins.iter().take(GROW).filter_map(|d| if let Some(Data::Text(v)) = d { Some(v.clone()) } else { None }).flatten().collect();
            texts(&|p| Ok(all.join(&unescaped(&s(p, SEPARATOR)))))
        }
        Do::TextSlice => texts(&|p| Ok(slice(&s(p, "string"), num_of(p, "start") as i64, num_of(p, "length") as i64))),
        Do::FindReplace => texts(&|p| {
            let (t, find, to) = (s(p, "string"), s(p, "find"), s(p, "replace"));
            if find.is_empty() {
                return Ok(t);
            }
            match (flag(p, "regex"), flag(p, "case_sensitive")) {
                (true, case) => sub(&regex(&find, case)?, &to, &t, count(p, "count")),
                (false, true) if count(p, "count") == 0 => Ok(t.replace(&find, &to)),
                (false, true) => Ok(t.replacen(&find, &to, count(p, "count"))),
                (false, false) => swap(&regex(&fancy_regex::escape(&find), false)?, &t, count(p, "count"), &mut |_, out| {
                    out.push_str(&to);
                    Ok(())
                }),
            }
        }),
        Do::CompareText => ps().iter().map(|p| compares(&s(p, "string"), &s(p, "mode"), &s(p, "value"), flag(p, "case_sensitive"))).collect::<Result<_, _>>().map(|v| vec![Data::Bool(v)]),
        Do::RegexFind => {
            let all = ps().iter().map(|p| extract(&s(p, "string"), &regex(&s(p, "regex_pattern"), flag(p, "case_sensitive"))?, s(p, "mode") == EXTRACTS[1], count(p, "group_index"))).collect::<Result<Vec<_>, String>>();
            // (nothing found anywhere: an empty text, as the first match of nothing is, not a list that stops what comes after)
            all.map(|v| v.concat()).map(|v| vec![Data::Text(if v.is_empty() { vec![String::new()] } else { v })])
        }
        Do::JsonExtract => texts(&|p| Ok(json_extract(&s(p, "json_string"), &s(p, "key")))),
        Do::TextCase => texts(&|p| Ok(case(&s(p, "string"), &s(p, "mode")))),
        Do::TextTrim => texts(&|p| {
            let t = s(p, "string");
            Ok(match TRIMS.iter().position(|m| *m == s(p, "mode")).unwrap_or(0) {
                0 => t.trim_matches(py_space).to_owned(),
                1 => t.trim_start_matches(py_space).to_owned(),
                _ => t.trim_end_matches(py_space).to_owned(),
            })
        }),
        Do::TextLength => Ok(vec![Data::Number(ps().iter().map(|p| s(p, "string").chars().count() as f64).collect())]),
        Do::CustomCombo => {
            let lists = ps().into_iter().map(|p| {
                let choice = s(&p, "choice");
                // (as ComfyUI's: the choice, and where it is among the options; 0 if it is not one)
                (option_lines(&s(&p, "options")).iter().position(|l| *l == choice).unwrap_or(0) as f64, choice)
            });
            let (at, choices): (Vec<f64>, Vec<String>) = lists.unzip();
            Ok(vec![Data::Text(choices), Data::Number(at)])
        }
        _ => Err(format!("{op:?} is not done here")),
    };
    made.map(|v| LocalOut { outs: v.into_iter().map(Some).collect(), shown: Vec::new(), texts: Vec::new() })
}

/// Text: what is written, a line at a time where it is split, what comes in put in for the names; the lists cycle.
fn text_box(nums: &Nums, ins: &[Option<Data>]) -> Result<Vec<String>, String> {
    let d = nums.d;
    let typed = d.inputs.iter().position(|s| s.widget == Some("text")).and_then(|i| ins.get(i)).is_none_or(Option::is_none);
    let named: Vec<(&str, Vec<Py>)> = d.inputs.iter().zip(ins).filter(|(s, _)| s.widget.is_none()).filter_map(|(s, d)| Some((s.key, Py::all(d.as_ref()?)))).filter(|(_, v)| !v.is_empty()).collect();
    let lines = |t: &str| -> Vec<String> {
        let v: Vec<String> = t.lines().map(str::trim).filter(|l| !l.is_empty()).map(str::to_owned).collect();
        if v.is_empty() { vec![String::new()] } else { v }
    };
    let split = |k: usize| nums.params(k).get("split").and_then(Value::as_bool).unwrap_or(false);
    let written: Vec<(String, bool)> = (0..nums.len().max(1))
        .flat_map(|k| {
            let t = str_of(&nums.params(k), "text");
            let split = split(k);
            let v = if split { lines(&t) } else { vec![t] };
            v.into_iter().map(move |t| (t, split))
        })
        .collect();
    let mut out = Vec::new();
    for k in 0..named.iter().map(|(_, v)| v.len()).max().unwrap_or(0).max(written.len()) {
        let (t, split) = cyc(&written, k);
        let get = |name: &str| named.iter().find(|(n, _)| *n == name).map(|(_, v)| cyc(v, k).clone());
        let t = fill(t, &|name| typed || d.inputs.iter().any(|s| s.widget.is_none() && s.key == name), &get)?;
        // (what came in may have lines of its own: each is an item too)
        out.extend(if *split { lines(&t) } else { vec![t] });
    }
    Ok(out)
}

/// A separator as typed on one line: `\n` a new line, `\t` a tab, `\\` a backslash.
pub fn unescaped(s: &str) -> String {
    let mut out = String::new();
    let mut it = s.chars().peekable();
    while let Some(c) = it.next() {
        let said = match (c, it.peek()) {
            ('\\', Some('n')) => '\n',
            ('\\', Some('t')) => '\t',
            ('\\', Some('\\')) => '\\',
            _ => {
                out.push(c);
                continue;
            }
        };
        it.next();
        out.push(said);
    }
    out
}

/// The way back.
pub fn escaped(s: &str) -> String {
    s.replace('\\', "\\\\").replace('\n', "\\n").replace('\t', "\\t")
}

/// Python's `str.isspace` (Unicode's white space and the separators \x1c … \x1f).
pub fn py_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// `length` characters from `start` on (0: to the end; negative: to that many before the end). A start before the beginning counts
/// all the same: -5 and 3 of "abcd" is "ab", what there is of the three.
pub fn slice(s: &str, start: i64, length: i64) -> String {
    let chars: Vec<char> = s.chars().collect();
    let len = chars.len() as i64;
    let from = if start < 0 { len + start } else { start };
    let to = match length {
        0 => len,
        n if n < 0 => len + n,
        n => from + n,
    };
    let (a, b) = (from.clamp(0, len) as usize, to.clamp(0, len) as usize);
    if a >= b { String::new() } else { chars[a..b].iter().collect() }
}

fn cased(c: char) -> bool {
    c.is_lowercase() || c.is_uppercase()
}

/// UPPERCASE / lowercase / Sentence case / Title Case (`CASES`).
pub fn case(s: &str, mode: &str) -> String {
    match CASES.iter().position(|m| *m == mode) {
        Some(0) => s.to_uppercase(),
        Some(1) => s.to_lowercase(),
        Some(2) => {
            // (a sentence starts after a full stop and a space, or a new line)
            let mut out = String::new();
            let (mut starts, mut ended) = (true, false);
            for c in s.to_lowercase().chars() {
                starts |= c == '\n' || (ended && c.is_whitespace());
                if matches!(c, '.' | '!' | '?' | '…') {
                    ended = true;
                } else if matches!(c, '。' | '！' | '？') {
                    starts = true;
                } else if !matches!(c, '"' | '\'' | '”' | '’' | ')') {
                    ended = false;
                }
                if starts && c.is_alphanumeric() {
                    out.extend(c.to_uppercase());
                    starts = false;
                } else {
                    out.push(c);
                }
            }
            out
        }
        Some(_) => {
            // (as Python's: a word starts after any character without case: "they're" → "They'Re")
            let mut out = String::new();
            let mut after_cased = false;
            for c in s.chars() {
                if cased(c) {
                    if after_cased {
                        out.extend(c.to_lowercase())
                    } else {
                        out.extend(c.to_uppercase())
                    }
                    after_cased = true;
                } else {
                    out.push(c);
                    after_cased = false;
                }
            }
            out
        }
        None => s.to_owned(),
    }
}

// ---------------------------------------------------------------- regex

fn regex(pattern: &str, case_sensitive: bool) -> Result<Regex, String> {
    let pattern = if case_sensitive { pattern.to_owned() } else { format!("(?i){pattern}") };
    Regex::new(&pattern).map_err(|e| format!("正则表达式有误：{e}"))
}

/// Whether a text is like another, by `COMPARES`.
fn compares(a: &str, mode: &str, b: &str, case: bool) -> Result<bool, String> {
    let mode = COMPARES.iter().position(|m| *m == mode).unwrap_or(0);
    if mode == 4 {
        return regex(b, case)?.is_match(a).map_err(|e| format!("正则表达式匹配失败：{e}"));
    }
    let (a, b) = if case { (a.to_owned(), b.to_owned()) } else { (a.to_lowercase(), b.to_lowercase()) };
    Ok(match mode {
        0 => a == b,
        1 => a.contains(&b),
        2 => a.starts_with(&b),
        _ => a.ends_with(&b),
    })
}

fn group<'a>(c: &Captures<'a>, i: usize) -> Option<&'a str> {
    c.get(i).map(|m| m.as_str())
}

/// What of a text a pattern finds: the group `at` of the first place (nothing found: an empty text), or of each.
fn extract(s: &str, re: &Regex, all: bool, at: usize) -> Result<Vec<String>, String> {
    if at >= re.captures_len() {
        return Err(format!("正则表达式里没有第 {at} 个分组"));
    }
    // (a group that took no part in a match is empty)
    let of = |c: &Captures| group(c, at).unwrap_or_default().to_owned();
    let failed = |e: fancy_regex::Error| format!("正则表达式匹配失败：{e}");
    if all {
        return re.captures_iter(s).map(|c| c.map(|c| of(&c)).map_err(failed)).collect();
    }
    Ok(vec![re.captures(s).map_err(failed)?.map(|c| of(&c)).unwrap_or_default()])
}

/// A text with each place a pattern finds (`count` of them at most; 0: every one) put otherwise.
fn swap(re: &Regex, s: &str, count: usize, put: &mut dyn FnMut(&Captures, &mut String) -> Result<(), String>) -> Result<String, String> {
    let mut out = String::new();
    let mut last = 0;
    for (n, c) in re.captures_iter(s).enumerate() {
        if count > 0 && n >= count {
            break;
        }
        let c = c.map_err(|e| format!("正则表达式匹配失败：{e}"))?;
        let m = c.get(0).expect("group 0");
        out.push_str(&s[last..m.start()]);
        put(&c, &mut out)?;
        last = m.end();
    }
    out.push_str(&s[last..]);
    Ok(out)
}

/// `re.sub(pattern, repl, s, count)`: Python's replacement syntax (\1, \g<1>, \g<name>, \n …).
pub fn sub(re: &Regex, repl: &str, s: &str, count: usize) -> Result<String, String> {
    swap(re, s, count, &mut |c, out| expand(re, c, repl, out))
}

fn expand(re: &Regex, c: &Captures, repl: &str, out: &mut String) -> Result<(), String> {
    let cs: Vec<char> = repl.chars().collect();
    let mut i = 0;
    let push_group = |out: &mut String, i: usize| -> Result<(), String> {
        if i >= re.captures_len() {
            return Err(format!("正则表达式里没有第 {i} 个分组"));
        }
        out.push_str(group(c, i).unwrap_or(""));
        Ok(())
    };
    while i < cs.len() {
        let ch = cs[i];
        if ch != '\\' || i + 1 == cs.len() {
            out.push(ch);
            i += 1;
            continue;
        }
        let e = cs[i + 1];
        i += 2;
        match e {
            'n' => out.push('\n'),
            't' => out.push('\t'),
            'r' => out.push('\r'),
            'f' => out.push('\x0c'),
            'v' => out.push('\x0b'),
            'a' => out.push('\x07'),
            'b' => out.push('\x08'),
            '\\' => out.push('\\'),
            'g' => {
                let close = cs[i..].iter().position(|c| *c == '>').filter(|_| cs.get(i) == Some(&'<')).ok_or("「替换为」里的 \\g 要写成 \\g<name>")?;
                let name: String = cs[i + 1..i + close].iter().collect();
                i += close + 1;
                match name.parse::<usize>() {
                    Ok(k) => push_group(out, k)?,
                    Err(_) => out.push_str(c.name(&name).map(|m| m.as_str()).ok_or_else(|| format!("正则表达式里没有名为 {name} 的分组"))?),
                }
            }
            d if d.is_ascii_digit() => {
                // (one or two digits: \1 … \99)
                let mut k = d.to_digit(10).unwrap_or(0) as usize;
                if let Some(d2) = cs.get(i).and_then(|c| c.to_digit(10)) {
                    k = k * 10 + d2 as usize;
                    i += 1;
                }
                push_group(out, k)?;
            }
            a if a.is_ascii_alphabetic() => return Err(format!("「替换为」里的 \\{a} 无效")),
            other => {
                out.push('\\');
                out.push(other);
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------- JSON

/// A step of a path into a JSON value.
#[derive(Debug, PartialEq)]
enum Step {
    Key(String),
    At(i64),
}

/// `a.b[0]`, `a["b"][-1]`, `a.0`, and all of it after a `$` as JSONPath starts.
fn steps(path: &str) -> Vec<Step> {
    let path = path.trim();
    let mut rest = path.strip_prefix('$').unwrap_or(path);
    let mut out = Vec::new();
    while !rest.is_empty() {
        if let Some((inside, after)) = rest.strip_prefix('[').and_then(|r| r.split_once(']')) {
            let quoted = ['"', '\''].iter().find_map(|q| inside.trim().strip_prefix(*q)?.strip_suffix(*q));
            out.push(match (quoted, inside.trim().parse()) {
                (None, Ok(at)) => Step::At(at),
                (q, _) => Step::Key(q.unwrap_or(inside).to_owned()),
            });
            rest = after;
            continue;
        }
        let r = rest.strip_prefix('.').unwrap_or(rest);
        let end = r.char_indices().find(|(i, c)| *c == '.' || (*c == '[' && *i > 0)).map_or(r.len(), |x| x.0);
        if end > 0 {
            out.push(Step::Key(r[..end].to_owned()));
        }
        rest = &r[end..];
    }
    out
}

fn step<'a>(v: &'a Value, s: &Step) -> Option<&'a Value> {
    let item = |at: i64| v.as_array().and_then(|a| a.get(usize::try_from(if at < 0 { at + a.len() as i64 } else { at }).ok()?));
    match s {
        Step::Key(k) => v.get(k).or_else(|| item(k.parse().ok()?)),
        Step::At(at) => item(*at),
    }
}

/// JSON Extract: what is at a path of the first JSON in the text that reads (an object, a list where the path starts with a place in one):
/// a text as it is, a number, true / false, an object or a list as JSON; none, or null: "". No path: the JSON itself, out of what is
/// around it.
pub fn json_extract(s: &str, path: &str) -> String {
    let steps = steps(path);
    let opens: &[char] = match steps.first() {
        None => &['{', '['],
        Some(Step::At(_)) => &['['],
        Some(Step::Key(_)) => &['{'],
    };
    for (i, _) in s.match_indices(opens) {
        let mut it = serde_json::Deserializer::from_str(&s[i..]).into_iter::<Value>();
        let Some(Ok(v)) = it.next() else { continue };
        // (a key may have dots and brackets itself)
        let found = if steps.is_empty() { Some(&v) } else { v.get(path).or_else(|| steps.iter().try_fold(&v, step)) };
        return match found {
            None | Some(Value::Null) => String::new(),
            Some(Value::String(t)) => t.clone(),
            Some(Value::Number(n)) if !n.is_i64() && !n.is_u64() => py_float(n.as_f64().unwrap_or(f64::NAN)),
            Some(x) => x.to_string(),
        };
    }
    String::new()
}

/// Python's `repr` of a str: single quotes unless it has ' and no ".
pub fn py_str_repr(s: &str) -> String {
    let q = if s.contains('\'') && !s.contains('"') { '"' } else { '\'' };
    let mut out = String::from(q);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == q => {
                out.push('\\');
                out.push(c);
            }
            c if (c as u32) < 0x20 || c as u32 == 0x7f => out.push_str(&format!("\\x{:02x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push(q);
    out
}

/// Python's `repr` of a float: the shortest that reads back, written out between 1e-4 and 1e16, else with an exponent.
pub fn py_float(x: f64) -> String {
    if x.is_nan() {
        return "nan".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "inf" } else { "-inf" }.into();
    }
    if x == 0.0 {
        return if x.is_sign_negative() { "-0.0" } else { "0.0" }.into();
    }
    let e = format!("{x:e}");
    let (mant, exp) = e.split_once('e').unwrap_or((&e, "0"));
    let exp: i32 = exp.parse().unwrap_or(0);
    let neg = mant.starts_with('-');
    let digits: String = mant.chars().filter(char::is_ascii_digit).collect();
    let sign = if neg { "-" } else { "" };
    if (-4..16).contains(&exp) {
        let s = if exp >= 0 {
            let int_len = exp as usize + 1;
            let padded = format!("{digits:0<int_len$}");
            let (a, b) = padded.split_at(int_len);
            format!("{a}.{}", if b.is_empty() { "0" } else { b })
        } else {
            format!("0.{}{digits}", "0".repeat((-exp - 1) as usize))
        };
        format!("{sign}{s}")
    } else {
        let (a, b) = digits.split_at(1);
        let m = if b.is_empty() { a.to_owned() } else { format!("{a}.{b}") };
        format!("{sign}{m}e{}{:02}", if exp < 0 { '-' } else { '+' }, exp.abs())
    }
}

// ---------------------------------------------------------------- the names in a text

/// What comes in for a name, as Python has it (a whole number is an int).
#[derive(Clone, Debug, PartialEq)]
pub enum Py {
    Str(String),
    Int(i64),
    Float(f64),
    Bool(bool),
}

impl Py {
    /// Each item of what comes in: what is no value is told in words, as a Preview would.
    pub fn all(d: &Data) -> Vec<Py> {
        match d {
            Data::Number(v) => v.iter().map(|x| Py::num(*x)).collect(),
            Data::Bool(v) => v.iter().map(|b| Py::Bool(*b)).collect(),
            other => other.words().into_iter().map(Py::Str).collect(),
        }
    }
    pub fn num(x: f64) -> Py {
        if x.fract() == 0.0 && x.abs() < 9.007_199_254_740_992e15 { Py::Int(x as i64) } else { Py::Float(x) }
    }
    /// As it goes into a text over a wire.
    fn plain(&self) -> String {
        match self {
            Py::Float(f) => number_text(*f),
            Py::Bool(b) => b.to_string(),
            other => other.str(),
        }
    }
    fn str(&self) -> String {
        match self {
            Py::Str(s) => s.clone(),
            Py::Int(i) => i.to_string(),
            Py::Float(f) => py_float(*f),
            Py::Bool(b) => if *b { "True" } else { "False" }.into(),
        }
    }
    fn repr(&self) -> String {
        match self {
            Py::Str(s) => py_str_repr(s),
            other => other.str(),
        }
    }
}

/// A name in a text that something goes in for: `{name}`, and as `str.format` has it `{name:spec}`, `{name!r}`, `{name[i]}` (a character
/// of a text).
#[derive(Clone, Debug, PartialEq)]
pub struct Mark {
    pub name: String,
    index: Option<i64>,
    pub conv: Option<char>,
    pub spec: String,
    /// All that is between the braces, and where that starts in the text (in bytes).
    pub whole: String,
    pub at: usize,
}

/// A text apart: words, and the names in it.
#[derive(Clone, Debug, PartialEq)]
pub enum Piece {
    Words(String),
    Mark(Mark),
}

/// Whether a name may have it: letters of any script (with the signs some write over and under them), digits, `_`.
pub fn name_char(c: char) -> bool {
    static WORD: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\w").expect("a pattern"));
    c.is_alphanumeric() || c == '_' || (!c.is_ascii() && WORD.is_match(c.encode_utf8(&mut [0; 4])).unwrap_or(false))
}

/// The name (and how it is to be written) that `s` starts with, where a brace closes right after it.
pub fn mark(s: &str, at: usize) -> Option<Mark> {
    let end = s.find(|c: char| !name_char(c)).filter(|e| *e > 0)?;
    let (name, mut rest) = s.split_at(end);
    let mut index = None;
    if let Some((i, after)) = rest.strip_prefix('[').and_then(|r| r.split_once(']')) {
        (index, rest) = (Some(i.parse().ok()?), after);
    }
    let conv = rest.strip_prefix('!').and_then(|r| r.chars().next()).filter(|c| "sra".contains(*c));
    if conv.is_some() {
        rest = &rest[2..];
    }
    let spec = match rest.strip_prefix(':') {
        Some(r) => {
            let spec = &r[..r.find(['{', '}', '\n'])?];
            rest = &r[spec.len()..];
            // (what cannot be a format is no name, and neither is `{a: 1}`: a space for a sign has to be told by its side, `{a:> d}`)
            let sided = spec.chars().nth(1).is_some_and(|c| "<>^=".contains(c));
            parse_spec(spec).ok().filter(|s| (sided || !spec.starts_with(' ')) && s.ty.is_none_or(|t| "bcdeEfFgGnosxX%".contains(t)))?;
            spec
        }
        None => "",
    };
    rest.starts_with('}').then(|| Mark { name: name.into(), index, conv, spec: spec.into(), whole: s[..s.len() - rest.len()].into(), at })
}

/// Takes a text apart. `{name}` is a name; twice as many braces are the words: `{{name}}` is `{name}` written out, `{{{name}}}` a name in
/// braces, as `str.format` has them. Any other brace is what it is (JSON, `{a|b}`), and so is a name that `known` does not know.
pub fn parse(text: &str, known: &dyn Fn(&str) -> bool) -> Vec<Piece> {
    let braces = |s: &str, b: char| s.len() - s.trim_start_matches(b).len();
    let (mut out, mut words, mut i) = (Vec::new(), String::new(), 0);
    while let Some(start) = text[i..].find('{').map(|k| i + k) {
        let inner = start + braces(&text[start..], '{');
        words.push_str(&text[i..start]);
        let Some(m) = mark(&text[inner..], inner).filter(|m| known(&m.name)) else {
            words.push_str(&text[start..inner]);
            i = inner;
            continue;
        };
        let close = inner + m.whole.len();
        let (before, after) = (inner - start, braces(&text[close..], '}'));
        let both = before.min(after);
        words.push_str(&"{".repeat(before - both + both / 2));
        if both % 2 == 1 {
            out.extend([Piece::Words(std::mem::take(&mut words)), Piece::Mark(m)]);
        } else {
            words.push_str(&m.whole);
        }
        words.push_str(&"}".repeat(after - both + both / 2));
        i = close + after;
    }
    words.push_str(&text[i..]);
    out.push(Piece::Words(words));
    out.retain(|p| !matches!(p, Piece::Words(w) if w.is_empty()));
    out
}

/// The text that is taken apart into these.
pub fn written(pieces: &[Piece]) -> String {
    let mut all: Vec<Piece> = Vec::new();
    for p in pieces {
        match (all.last_mut(), p) {
            (Some(Piece::Words(a)), Piece::Words(b)) => a.push_str(b),
            _ => all.push(p.clone()),
        }
    }
    let opens = |p: Option<&Piece>| if let Some(Piece::Words(w)) = p { w.len() - w.trim_end_matches('{').len() } else { 0 };
    let closes = |p: Option<&Piece>| if let Some(Piece::Words(w)) = p { w.len() - w.trim_start_matches('}').len() } else { 0 };
    let mut out = String::new();
    for (k, p) in all.iter().enumerate() {
        match p {
            // (the braces next to a name are written with it)
            Piece::Mark(m) => {
                let (x, y) = (opens(k.checked_sub(1).map(|j| &all[j])), closes(all.get(k + 1)));
                out.push_str(&format!("{}{}{}", "{".repeat(x + x.min(y) + 1), m.whole, "}".repeat(y + x.min(y) + 1)));
            }
            Piece::Words(w) => {
                let marked = |j: Option<usize>| matches!(j.and_then(|j| all.get(j)), Some(Piece::Mark(_)));
                let w = if marked(k.checked_sub(1)) { w.trim_start_matches('}') } else { w };
                let mut w = if marked(Some(k + 1)) { w.trim_end_matches('{') } else { w };
                // (words that read as a name: twice the braces)
                while let Some(start) = w.find('{') {
                    let inner = w.len() - w[start..].trim_start_matches('{').len();
                    let Some(m) = mark(&w[inner..], 0) else {
                        out.push_str(&w[..inner]);
                        w = &w[inner..];
                        continue;
                    };
                    let after = &w[inner + m.whole.len()..];
                    let rest = after.trim_start_matches('}');
                    let (x, y) = (inner - start, after.len() - rest.len());
                    out.push_str(&format!("{}{}{}{}", &w[..start], "{".repeat(x + x.min(y)), m.whole, "}".repeat(y + x.min(y))));
                    w = rest;
                }
                out.push_str(w);
            }
        }
    }
    out
}

/// A text with what comes in put in for its names (those `known` knows); one that nothing comes in for stays as it is written.
pub fn fill(text: &str, known: &dyn Fn(&str) -> bool, get: &dyn Fn(&str) -> Option<Py>) -> Result<String, String> {
    let mut out = String::new();
    for p in parse(text, known) {
        match p {
            Piece::Words(w) => out.push_str(&w),
            Piece::Mark(m) => match get(&m.name) {
                Some(v) => out.push_str(&put_in(&m, v).map_err(|e| format!("「{{{}}}」：{e}", m.whole))?),
                None => out.push_str(&format!("{{{}}}", m.whole)),
            },
        }
    }
    Ok(out)
}

fn put_in(m: &Mark, mut v: Py) -> Result<String, String> {
    if let Some(at) = m.index {
        let Py::Str(s) = &v else { return Err("只有文本能取第几个字符".into()) };
        let chars: Vec<char> = s.chars().collect();
        let c = usize::try_from(if at < 0 { at + chars.len() as i64 } else { at }).ok().and_then(|k| chars.get(k)).ok_or_else(|| format!("没有第 {at} 个字符"))?;
        v = Py::Str(c.to_string());
    }
    match m.conv {
        None if m.spec.is_empty() => return Ok(v.plain()),
        None => {}
        Some('s') => v = Py::Str(v.str()),
        Some(_) => v = Py::Str(v.repr()),
    }
    format_spec(&v, &m.spec)
}

struct Spec {
    fill: char,
    align: Option<char>,
    sign: char,
    alt: bool,
    width: usize,
    group: Option<char>,
    prec: Option<usize>,
    ty: Option<char>,
}

fn parse_spec(spec: &str) -> Result<Spec, String> {
    let cs: Vec<char> = spec.chars().collect();
    let mut i = 0;
    let mut s = Spec { fill: ' ', align: None, sign: '-', alt: false, width: 0, group: None, prec: None, ty: None };
    let aligns = ['<', '>', '^', '='];
    if cs.len() >= 2 && aligns.contains(&cs[1]) {
        (s.fill, s.align, i) = (cs[0], Some(cs[1]), 2);
    } else if cs.first().is_some_and(|c| aligns.contains(c)) {
        (s.align, i) = (Some(cs[0]), 1);
    }
    if let Some(c @ ('+' | '-' | ' ')) = cs.get(i) {
        s.sign = *c;
        i += 1;
    }
    if cs.get(i) == Some(&'#') {
        s.alt = true;
        i += 1;
    }
    if cs.get(i) == Some(&'0') {
        if s.align.is_none() {
            (s.fill, s.align) = ('0', Some('='));
        }
        i += 1;
    }
    let digits = |i: &mut usize| {
        let st = *i;
        while cs.get(*i).is_some_and(char::is_ascii_digit) {
            *i += 1;
        }
        (st < *i).then(|| cs[st..*i].iter().collect::<String>().parse::<usize>().unwrap_or(0))
    };
    s.width = digits(&mut i).unwrap_or(0);
    if let Some(c @ (',' | '_')) = cs.get(i) {
        s.group = Some(*c);
        i += 1;
    }
    if cs.get(i) == Some(&'.') {
        i += 1;
        s.prec = Some(digits(&mut i).ok_or("格式里的 . 后面要写位数")?);
    }
    if let Some(c) = cs.get(i) {
        s.ty = Some(*c);
        i += 1;
    }
    if i != cs.len() {
        return Err(format!("格式「{spec}」看不懂"));
    }
    Ok(s)
}

fn group_digits(int_part: &str, sep: char, every: usize) -> String {
    let n = int_part.len();
    let mut out = String::new();
    for (i, c) in int_part.chars().enumerate() {
        if i > 0 && (n - i) % every == 0 {
            out.push(sep);
        }
        out.push(c);
    }
    out
}

/// Python's `format(value, spec)`.
pub fn format_spec(v: &Py, spec: &str) -> Result<String, String> {
    if spec.is_empty() {
        return Ok(v.str());
    }
    let s = parse_spec(spec)?;
    // (a bool with a spec is an int)
    let v = match v {
        Py::Bool(b) => Py::Int(*b as i64),
        v => v.clone(),
    };
    let (neg, body, default_align) = match (&v, s.ty) {
        (Py::Str(t), None | Some('s')) => {
            let t: String = match s.prec {
                Some(p) => t.chars().take(p).collect(),
                None => t.clone(),
            };
            (false, t, '<')
        }
        (Py::Str(_), Some(t)) => return Err(format!("文本用不了格式 {t}")),
        (Py::Int(i), None | Some('d' | 'n' | 'b' | 'o' | 'x' | 'X' | 'c')) => {
            if s.prec.is_some() {
                return Err("整数的格式不能写精度".into());
            }
            let a = i.unsigned_abs();
            let (body, every) = match s.ty {
                Some('b') => (format!("{}{a:b}", if s.alt { "0b" } else { "" }), 4),
                Some('o') => (format!("{}{a:o}", if s.alt { "0o" } else { "" }), 4),
                Some('x') => (format!("{}{a:x}", if s.alt { "0x" } else { "" }), 4),
                Some('X') => (format!("{}{a:X}", if s.alt { "0X" } else { "" }), 4),
                Some('c') => (char::from_u32(*i as u32).map(String::from).ok_or("这个数不是一个字符")?, 3),
                _ => (a.to_string(), 3),
            };
            let body = match s.group {
                Some(g) if !s.alt => group_digits(&body, g, every),
                _ => body,
            };
            (*i < 0, body, '>')
        }
        (Py::Int(i), Some(t)) => return float_body(*i as f64, &s, t),
        (Py::Float(f), t) => return float_body(*f, &s, t.unwrap_or('_')),
        (Py::Bool(_), _) => unreachable!(),
    };
    Ok(pad(&s, neg, &body, default_align))
}

fn float_body(x: f64, s: &Spec, ty: char) -> Result<String, String> {
    let neg = x.is_sign_negative() && !(x == 0.0 && ty == '_' && false);
    let a = x.abs();
    let upper = ty.is_ascii_uppercase();
    let body = if !a.is_finite() {
        let t = if a.is_nan() { "nan" } else { "inf" };
        if upper { t.to_uppercase() } else { t.into() }
    } else {
        match ty {
            'f' | 'F' => format!("{a:.*}", s.prec.unwrap_or(6)),
            'e' | 'E' => sci(a, s.prec.unwrap_or(6), upper),
            '%' => format!("{:.*}%", s.prec.unwrap_or(6), a * 100.0),
            'g' | 'G' | 'n' => general(a, s.prec.unwrap_or(6), s.alt, upper),
            '_' => match s.prec {
                // (no type: repr, or like g with at least one digit after the point)
                None => py_float(a),
                Some(p) => {
                    let g = general(a, p, s.alt, false);
                    if g.contains(['.', 'e']) { g } else { format!("{g}.0") }
                }
            },
            t => return Err(format!("小数用不了格式 {t}")),
        }
    };
    let body = match s.group {
        Some(g) if a.is_finite() => {
            let (int_part, rest) = body.find(|c: char| !c.is_ascii_digit()).map(|i| body.split_at(i)).unwrap_or((&body, ""));
            format!("{}{rest}", group_digits(int_part, g, 3))
        }
        _ => body,
    };
    Ok(pad(s, neg && !(x == 0.0 && !x.is_sign_negative()), &body, '>'))
}

/// `%e`-style: one digit, the point, `prec` digits, e±XX.
fn sci(a: f64, prec: usize, upper: bool) -> String {
    let e = format!("{a:.prec$e}");
    let (m, x) = e.split_once('e').unwrap_or((&e, "0"));
    let x: i32 = x.parse().unwrap_or(0);
    format!("{m}{}{}{:02}", if upper { 'E' } else { 'e' }, if x < 0 { '-' } else { '+' }, x.abs())
}

/// Python's `g`: `prec` significant digits, fixed or with an exponent, trailing zeros dropped (kept with #).
fn general(a: f64, prec: usize, alt: bool, upper: bool) -> String {
    let p = prec.max(1);
    if a == 0.0 {
        return if alt { format!("0.{}", "0".repeat(p - 1)) } else { "0".into() };
    }
    let e = format!("{a:.*e}", p - 1);
    let exp: i32 = e.split_once('e').and_then(|(_, x)| x.parse().ok()).unwrap_or(0);
    let s = if exp >= -4 && exp < p as i32 { format!("{a:.*}", (p as i32 - 1 - exp).max(0) as usize) } else { sci(a, p - 1, upper) };
    if alt {
        return s;
    }
    let (m, tail) = match s.find(['e', 'E']) {
        Some(i) => s.split_at(i),
        None => (s.as_str(), ""),
    };
    let m = if m.contains('.') { m.trim_end_matches('0').trim_end_matches('.') } else { m };
    format!("{m}{tail}")
}

fn pad(s: &Spec, neg: bool, body: &str, default_align: char) -> String {
    let sign = match (neg, s.sign) {
        (true, _) => "-",
        (false, '+') => "+",
        (false, ' ') => " ",
        _ => "",
    };
    let len = sign.chars().count() + body.chars().count();
    let fill = |n: usize| std::iter::repeat_n(s.fill, n).collect::<String>();
    if len >= s.width {
        return format!("{sign}{body}");
    }
    let n = s.width - len;
    match s.align.unwrap_or(default_align) {
        '<' => format!("{sign}{body}{}", fill(n)),
        '^' => format!("{}{sign}{body}{}", fill(n / 2), fill(n - n / 2)),
        '=' => format!("{sign}{}{body}", fill(n)),
        _ => format!("{}{sign}{body}", fill(n)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f(t: &str, vals: &[(&str, Py)]) -> Result<String, String> {
        fill(t, &|_| true, &|n| vals.iter().find(|(k, _)| *k == n).map(|(_, v)| v.clone()))
    }

    #[test]
    fn formats_as_python_does() {
        let v = [("a", Py::Str("cat".into())), ("b", Py::Float(3.14159)), ("c", Py::Int(42)), ("d", Py::Bool(true)), ("e", Py::Float(1.0))];
        assert_eq!(f("{a!s} {b!s} {c!s} {d!s} {e!s}", &v).unwrap(), "cat 3.14159 42 True 1.0");
        assert_eq!(f("{b:.2f}|{c:05d}|{a:>6}|{a:^7}|{c:x}|{c:#b}", &v).unwrap(), "3.14|00042|   cat|  cat  |2a|0b101010");
        assert_eq!(f("{a!r} {{x}} {a[0]} {a[-1]}", &v).unwrap(), "'cat' {x} c t");
        assert_eq!(f("{c:,}|{b:e}|{b:.3g}|{d:d}|{b:+.1f}", &[("c", Py::Int(1234567)), ("b", Py::Float(3.14159)), ("d", Py::Bool(true))]).unwrap(), "1,234,567|3.141590e+00|3.14|1|+3.1");
        assert_eq!(f("{e:.1%}|{e:g}|{x:g}", &[("e", Py::Float(0.25)), ("x", Py::Float(1e-7))]).unwrap(), "25.0%|0.25|1e-07");
        assert_eq!(f("{c:> d}", &v).unwrap(), " 42");
        // (as they are: what a wire into a text makes of them)
        assert_eq!(f("{a} {b} {c} {d} {e} {g}", &[&v[..], &[("g", Py::Float(0.1 + 0.2))]].concat()).unwrap(), "cat 3.14159 42 true 1 0.3");
        let wrong = |t: &str| f(t, &v).unwrap_err();
        assert_eq!([wrong("{a:.2f}"), wrong("{a[7]}"), wrong("{b[0]}"), wrong("{c:.2d}")], ["「{a:.2f}」：文本用不了格式 f", "「{a[7]}」：没有第 7 个字符", "「{b[0]}」：只有文本能取第几个字符", "「{c:.2d}」：整数的格式不能写精度"]);
    }

    #[test]
    fn a_brace_that_holds_no_name_is_a_brace() {
        let v = [("name", Py::Str("x".into())), ("主体", Py::Str("猫".into())), ("1", Py::Str("one".into()))];
        for (t, is) in [
            ("一只{主体}，{1}", "一只猫，one"),
            ("{हिन्दी}", "{हिन्दी}"),
            (r#"{"a": 1, "b": {name}}"#, r#"{"a": 1, "b": x}"#),
            (r#"{"a":{"b":{name}}}"#, r#"{"a":{"b":x}}"#),
            ("{a|b} {} {a b} { name } {name", "{a|b} {} {a b} { name } {name"),
            ("a { color: red } {name: 1} {name:hover}", "a { color: red } {name: 1} {name:hover}"),
            ("{{name}} {{{name}}} {{{{name}}}} {{name} {name}}", "{name} {x} {{name}} {x x}"),
            ("{{ {name} }}", "{{ x }}"),
            // (nothing comes in for it)
            ("{other} {other:.2f} {name}", "{other} {other:.2f} x"),
            ("}{name}{", "}x{"),
        ] {
            assert_eq!(f(t, &v).unwrap(), is, "{t}");
        }
        assert_eq!(parse("{हिन्दी}{é}{a-b}", &|_| true).iter().filter(|p| matches!(p, Piece::Mark(_))).count(), 2, "letters of any script");
        // over a wire: only the names the node has
        let text = "{name} {{name}} {{other}} {1}";
        assert_eq!(fill(text, &|n| n == "name", &|_| Some(Py::Int(5))).unwrap(), "5 {name} {{other}} {1}");
    }

    /// Whatever words and names stand beside each other, there is a text that is taken apart into them.
    #[test]
    fn a_text_is_written_as_it_is_taken_apart() {
        let mark = |s: &str| Piece::Mark(mark(&format!("{s}}}"), 0).unwrap());
        let mut rng = fastrand::Rng::with_seed(7);
        let words = ["{", "}", "a", "{a", "a}", "{a}", " ", ":", "{{", "}}", "{b:d}", "|"];
        for _ in 0..20_000 {
            let mut pieces: Vec<Piece> = Vec::new();
            for _ in 0..rng.usize(1..7) {
                match (rng.bool(), pieces.last_mut()) {
                    (true, _) => pieces.push(mark(["a", "b:.2f", "猫", "1!r"][rng.usize(0..4)])),
                    (false, Some(Piece::Words(w))) => w.push_str(words[rng.usize(0..words.len())]),
                    (false, _) => pieces.push(Piece::Words(words[rng.usize(0..words.len())].into())),
                }
            }
            let text = written(&pieces);
            let mut back = parse(&text, &|_| true);
            for p in &mut back {
                if let Piece::Mark(m) = p {
                    m.at = 0;
                }
            }
            assert_eq!(back, pieces, "{text}");
        }
    }

    #[test]
    fn floats_print_as_python_repr() {
        for (x, s) in [(0.1, "0.1"), (1.0, "1.0"), (1e16, "1e+16"), (1e-5, "1e-05"), (123456.5, "123456.5"), (0.0001, "0.0001"), (-2.5e-7, "-2.5e-07"), (1.5e300, "1.5e+300")] {
            assert_eq!(py_float(x), s);
        }
    }

    #[test]
    fn a_slice_counts_characters_from_either_end() {
        let of = |start, length| slice("你好abc", start, length);
        assert_eq!([of(0, 0), of(1, 2), of(-3, 2), of(-2, 0), of(3, 100), of(5, 1), of(9, 0)], ["你好abc", "好a", "ab", "bc", "bc", "", ""]);
        // (a length to leave at the end)
        assert_eq!([of(0, -1), of(2, -1), of(-4, -2), of(4, -1), of(0, -9)], ["你好ab", "ab", "好a", "", ""]);
        // (what there is of a piece that starts before the beginning)
        assert_eq!([of(-7, 3), of(-7, 2), of(-9, 0)], ["你", "", "你好abc"]);
    }

    #[test]
    fn cases() {
        assert_eq!(case("they're bill's", "单词首字母大写"), "They'Re Bill'S");
        assert_eq!(case("hELLO wORLD", "句首大写"), "Hello world");
        assert_eq!(case("ONE. two 3.5 mm! \"THREE?\" four\nfive。six", "句首大写"), "One. Two 3.5 mm! \"Three?\" Four\nFive。Six");
        assert_eq!(case("straße", "全大写"), "STRASSE");
        assert_eq!("\x1c a \u{85}".trim_matches(py_space), "a");
    }

    #[test]
    fn a_separator_is_typed_on_a_line() {
        assert_eq!(unescaped(r"\n\t, \\n \x \"), "\n\t, \\n \\x \\");
        for s in ["\n\n", " | ", "a\\nb\t", "\\"] {
            assert_eq!(unescaped(&escaped(s)), s);
        }
    }

    #[test]
    fn regex_as_python_does() {
        let re = Regex::new(r"(\w+)@(?P<host>\w+)").unwrap();
        assert_eq!(sub(&re, r"\2 at \g<1> (\g<host>)\n", "x a@b y c@d", 0).unwrap(), "x b at a (b)\n y d at c (d)\n");
        assert_eq!(sub(&re, r"[\g<0>]", "a@b c@d", 1).unwrap(), "[a@b] c@d");
        assert!(sub(&re, r"\d", "a@b", 0).is_err());
        assert_eq!(sub(&re, r"\&", "a@b", 0).unwrap(), "\\&");
        let get = |pat: &str, case: bool, all: bool, at: usize| extract("a1 b22 c333", &regex(pat, case).unwrap(), all, at);
        assert_eq!(get(r"[a-z]\d+", true, false, 0).unwrap(), ["a1"]);
        assert_eq!(get(r"[a-z](\d+)", true, true, 1).unwrap(), ["1", "22", "333"]);
        assert_eq!(get(r"[a-z]\d+", true, true, 0).unwrap(), ["a1", "b22", "c333"]);
        assert_eq!(get(r"([a-z])(\d+)|z", true, false, 2).unwrap(), ["1"]);
        assert_eq!(get("z", true, true, 0).unwrap(), [""; 0]);
        assert_eq!(get("z", true, false, 0).unwrap(), [""]);
        assert_eq!(get(r"B(?=\d)", false, false, 0).unwrap(), ["b"]);
        assert_eq!(get("a", true, false, 1).unwrap_err(), "正则表达式里没有第 1 个分组");
        assert!(regex("(", true).is_err());
    }

    #[test]
    fn json_by_a_path() {
        let t = r#"noise {"a": 1.0, "b": true, "n": null, "x.y": "dots", "c": {"d": [1, "x", {"e": "猫"}]}} tail"#;
        let of = |p: &str| json_extract(t, p);
        assert_eq!([of("a"), of("b"), of("n"), of("nothing"), of("x.y")], ["1.0", "true", "", "", "dots"]);
        assert_eq!([of("c.d[1]"), of("c.d[2].e"), of("$.c.d[-1]['e']"), of("c.d.0"), of("c.d[7]"), of("a.b")], ["x", "猫", "猫", "1", "", ""]);
        assert_eq!([of("c.d"), of(r#"c["d"][2]"#)], [r#"[1,"x",{"e":"猫"}]"#, r#"{"e":"猫"}"#], "what can be read again");
        assert_eq!(json_extract(r#"{bad {"k": "v"}"#, "k"), "v");
        assert_eq!(json_extract("see [1] and [{\"a\": 5}] {\"a\": 6}", "a"), "5");
        assert_eq!(json_extract(r#"list: [{"a": 5}, 7]"#, "[1]"), "7");
        assert_eq!(json_extract("```json\n[1, 2]\n```", ""), "[1,2]");
        assert_eq!(json_extract("no json", "k"), "");
    }

    #[test]
    fn texts_compare() {
        let is = |a: &str, mode: &str, b: &str, case: bool| compares(a, mode, b, case).unwrap();
        assert!(is("Cat", "相同", "Cat", true) && !is("Cat", "相同", "cat", true) && is("Cat", "相同", "cat", false));
        assert!(is("a Cat", "包含", "Cat", true) && !is("a Cat", "包含", "cat", true) && is("a Cat", "包含", "cAT", false));
        assert!(is("a cat", "开头是", "a", true) && !is("a cat", "结尾是", "a", true) && is("a cat", "结尾是", "CAT", false));
        assert!(is("a cat", "匹配正则", r"c.t$", true) && !is("a cat", "匹配正则", "CAT", true) && is("a cat", "匹配正则", "CAT", false));
        assert!(compares("a", "匹配正则", "(", true).unwrap_err().starts_with("正则表达式有误"));
    }
}
