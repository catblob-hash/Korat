//! ComfyUI's text nodes (nodes_string, and Truncate Text of nodes_dataset), ported to work as Python's `str` and `re` do:
//! lengths and places count characters, case changes are Unicode's, Format Text is `str.format` with the inputs a … z.
//! Every text is a widget with a socket, so each node works item by item on the lists wired in.

use fancy_regex::{Captures, Regex};
use serde_json::Value;

use super::local::{LocalOut, Nums, cyc, num_of, str_of};
use super::more::{LETTERS, growing, node};
use super::{Data, Def, Op, Params, Src, Ty, W, slot_of};

pub const CASES: &[&str] = &["全大写", "全小写", "首字母大写", "每词首字母大写"];
pub const TRIMS: &[&str] = &["两头", "开头", "结尾"];
pub const COMPARES: &[&str] = &["开头是", "结尾是", "相同"];
pub const EXTRACTS: &[&str] = &["第一个匹配", "全部匹配", "第一个分组", "全部分组"];

const TEXT: &str = "文本";

fn text(key: &'static str, label: &'static str) -> W {
    W::Text { key, label, multiline: true }
}

fn line(key: &'static str, label: &'static str) -> W {
    W::Text { key, label, multiline: false }
}

fn toggle(key: &'static str, label: &'static str, def: bool) -> W {
    W::Toggle { key, label, def }
}

fn int(key: &'static str, label: &'static str, min: f64, max: f64, def: f64) -> W {
    W::Int { key, label, min, max, step: 1.0, def }
}

fn combo(key: &'static str, label: &'static str, choices: &'static [&'static str]) -> W {
    W::Combo { key, label, src: Src::Fixed(choices), def: choices[0] }
}

/// The regex nodes' flags (as ComfyUI's: case is ignored unless turned off).
fn flags() -> [W; 3] {
    [toggle("case_insensitive", "忽略大小写", true), toggle("multiline", "多行", false), toggle("dotall", ". 也配换行", false)]
}

pub fn defs(v: &mut Vec<Def>) {
    use Ty::{Bool as B, Number as N, Text as T};
    let out = || vec![slot_of(TEXT, T)];
    v.push(Def {
        width: 300.0, ..node(Op::FormatText, "format-text", "格式化文本", TEXT, "按 Python 的 str.format 填进 {a} {b} …：{a:.2f}、{a:>8}、{{ }} 都行", growing(&LETTERS, Ty::Any, false), out(), vec![text("f_string", "模板")])
    });
    v.push(node(Op::TextConcat, "text-concat", "连接文本", TEXT, "A + 分隔符 + B", vec![], out(), vec![text("string_a", "文本 A"), text("string_b", "文本 B"), line("delimiter", "分隔符")]));
    v.push(node(Op::Substring, "substring", "截取文本", TEXT, "从起点到终点（不含）的字符，负数从结尾数，同 Python 的切片", vec![], out(), vec![text("string", TEXT), int("start", "起点", -1e9, 1e9, 0.0), int("end", "终点", -1e9, 1e9, 0.0)]));
    v.push(node(Op::TextLength, "text-length", "文本长度", TEXT, "有几个字符", vec![], vec![slot_of("长度", N)], vec![text("string", TEXT)]));
    v.push(node(Op::TextCase, "text-case", "大小写", TEXT, "", vec![], out(), vec![text("string", TEXT), combo("mode", "改成", CASES)]));
    v.push(node(Op::TextTrim, "text-trim", "去掉空白", TEXT, "去掉开头、结尾的空格和换行", vec![], out(), vec![text("string", TEXT), combo("mode", "去掉", TRIMS)]));
    v.push(node(Op::TextReplace, "text-replace", "替换文本", TEXT, "每一处都换掉", vec![], out(), vec![text("string", TEXT), text("find", "查找"), text("replace", "替换为")]));
    v.push(node(Op::TextContains, "text-contains", "包含文本", TEXT, "", vec![], vec![slot_of("包含", B)], vec![text("string", TEXT), text("substring", "要找的"), toggle("case_sensitive", "区分大小写", true)]));
    v.push(node(Op::TextCompare, "text-compare", "比较文本", TEXT, "", vec![], vec![slot_of("结果", B)], vec![text("string_a", "文本 A"), text("string_b", "文本 B"), combo("mode", "A", COMPARES), toggle("case_sensitive", "区分大小写", true)]));
    let mut w = vec![text("string", TEXT), text("regex_pattern", "正则")];
    w.extend(flags());
    v.push(node(Op::RegexMatch, "regex-match", "正则匹配", TEXT, "文本里找得到这个正则就是真；正则写错了是假", vec![], vec![slot_of("匹配", B)], w));
    let mut w = vec![text("string", TEXT), text("regex_pattern", "正则"), combo("mode", "取", EXTRACTS)];
    w.extend(flags());
    w.push(int("group_index", "第几组", 0.0, 100.0, 1.0));
    v.push(node(Op::RegexExtract, "regex-extract", "正则提取", TEXT, "取出匹配到的部分，多个时一行一个；正则写错了是空", vec![], out(), w));
    let mut w = vec![text("string", TEXT), text("regex_pattern", "正则"), text("replace", "替换为")];
    w.extend(flags());
    w.push(int("count", "最多换几处", 0.0, 100.0, 0.0));
    v.push(node(Op::RegexReplace, "regex-replace", "正则替换", TEXT, "替换为里 \\1、\\g<name> 是分组；最多换几处为 0 时全换", vec![], out(), w));
    v.push(node(Op::JsonExtract, "json-extract", "从 JSON 取值", TEXT, "文本里第一个读得懂的 JSON 对象的这个键，没有是空", vec![], out(), vec![text("json_string", "JSON"), line("key", "键")]));
    v.push(node(Op::Truncate, "truncate-text", "截断文本", TEXT, "最多留这么多字符", vec![], out(), vec![text("string", TEXT), int("max_length", "最多字符", 1.0, 10000.0, 77.0)]));
}

pub fn icon(op: Op) -> Option<&'static str> {
    Some(match op {
        Op::RegexMatch | Op::RegexExtract | Op::RegexReplace => "Search",
        Op::TextContains | Op::TextCompare => "ListChecks",
        Op::JsonExtract => "FileCode2",
        Op::FormatText | Op::TextConcat | Op::Substring | Op::TextLength | Op::TextCase | Op::TextTrim | Op::TextReplace | Op::Truncate => "FileText",
        _ => return None,
    })
}

pub fn run(op: Op, nums: &Nums, ins: &[Option<Data>]) -> Option<Result<LocalOut, String>> {
    if !matches!(
        op,
        Op::FormatText | Op::TextConcat | Op::Substring | Op::TextLength | Op::TextCase | Op::TextTrim | Op::TextReplace | Op::TextContains | Op::TextCompare | Op::RegexMatch | Op::RegexExtract | Op::RegexReplace | Op::JsonExtract | Op::Truncate
    ) {
        return None;
    }
    let lens = ins.iter().map(|d| d.as_ref().map(Data::len).unwrap_or(0));
    let n = if op == Op::FormatText { lens.max().unwrap_or(0).max(nums.len()).max(1) } else { nums.len().max(1) };
    Some(items(op, nums, ins, n).map(|d| LocalOut { outs: vec![Some(d)], shown: Vec::new(), texts: Vec::new() }))
}

fn items(op: Op, nums: &Nums, ins: &[Option<Data>], n: usize) -> Result<Data, String> {
    let ps: Vec<Params> = (0..n).map(|k| nums.params(k)).collect();
    let s = |p: &Params, k: &str| str_of(p, k);
    let flag = |p: &Params, k: &str| p.get(k).and_then(Value::as_bool).unwrap_or(false);
    let texts = |f: &dyn Fn(&Params) -> Result<String, String>| ps.iter().map(f).collect::<Result<Vec<_>, _>>().map(Data::Text);
    let bools = |f: &dyn Fn(&Params) -> bool| Data::Bool(ps.iter().map(f).collect());
    Ok(match op {
        Op::FormatText => {
            let vals: Vec<Option<&Data>> = ins.iter().map(Option::as_ref).collect();
            Data::Text(
                (0..n)
                    .map(|k| {
                        let get = |name: &str| -> Option<Py> {
                            let i = LETTERS.iter().position(|l| *l == name)?;
                            vals.get(i).copied().flatten().and_then(|d| Py::of(d, k))
                        };
                        format(&s(&ps[k], "f_string"), &get)
                    })
                    .collect::<Result<_, _>>()?,
            )
        }
        Op::TextConcat => texts(&|p| Ok(format!("{}{}{}", s(p, "string_a"), s(p, "delimiter"), s(p, "string_b"))))?,
        Op::Substring => texts(&|p| Ok(slice(&s(p, "string"), num_of(p, "start") as i64, num_of(p, "end") as i64)))?,
        Op::TextLength => Data::Number(ps.iter().map(|p| s(p, "string").chars().count() as f64).collect()),
        Op::TextCase => texts(&|p| Ok(case(&s(p, "string"), &s(p, "mode"))))?,
        Op::TextTrim => texts(&|p| {
            let t = s(p, "string");
            Ok(match TRIMS.iter().position(|m| *m == s(p, "mode")).unwrap_or(0) {
                0 => t.trim_matches(py_space).to_owned(),
                1 => t.trim_start_matches(py_space).to_owned(),
                _ => t.trim_end_matches(py_space).to_owned(),
            })
        })?,
        Op::TextReplace => texts(&|p| Ok(s(p, "string").replace(&s(p, "find"), &s(p, "replace"))))?,
        Op::TextContains => bools(&|p| {
            let (a, b) = (s(p, "string"), s(p, "substring"));
            if flag(p, "case_sensitive") { a.contains(&b) } else { a.to_lowercase().contains(&b.to_lowercase()) }
        }),
        Op::TextCompare => bools(&|p| {
            let (mut a, mut b) = (s(p, "string_a"), s(p, "string_b"));
            if !flag(p, "case_sensitive") {
                (a, b) = (a.to_lowercase(), b.to_lowercase());
            }
            match COMPARES.iter().position(|m| *m == s(p, "mode")).unwrap_or(0) {
                0 => a.starts_with(&b),
                1 => a.ends_with(&b),
                _ => a == b,
            }
        }),
        Op::RegexMatch => bools(&|p| regex(p).ok().is_some_and(|re| re.is_match(&s(p, "string")).unwrap_or(false))),
        Op::RegexExtract => texts(&|p| extract(p))?,
        Op::RegexReplace => texts(&|p| {
            let re = regex(p)?;
            sub(&re, &s(p, "replace"), &s(p, "string"), num_of(p, "count").max(0.0) as usize)
        })?,
        Op::JsonExtract => texts(&|p| Ok(json_extract(&s(p, "json_string"), &s(p, "key"))))?,
        Op::Truncate => texts(&|p| Ok(s(p, "string").chars().take(num_of(p, "max_length").max(0.0) as usize).collect()))?,
        _ => unreachable!(),
    })
}

/// Python's `str.isspace` (Unicode's white space and the separators \x1c … \x1f).
pub fn py_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// `s[start:end]` by characters.
pub fn slice(s: &str, start: i64, end: i64) -> String {
    let chars: Vec<char> = s.chars().collect();
    let len = chars.len() as i64;
    let at = |i: i64| if i < 0 { (i + len).max(0) } else { i.min(len) } as usize;
    let (a, b) = (at(start), at(end));
    if a >= b { String::new() } else { chars[a..b].iter().collect() }
}

fn cased(c: char) -> bool {
    c.is_lowercase() || c.is_uppercase()
}

/// UPPERCASE / lowercase / Capitalize / Title Case (`CASES`), as Python's.
pub fn case(s: &str, mode: &str) -> String {
    match CASES.iter().position(|m| *m == mode) {
        Some(0) => s.to_uppercase(),
        Some(1) => s.to_lowercase(),
        Some(2) => {
            let mut cs = s.chars();
            match cs.next() {
                Some(first) => first.to_uppercase().chain(cs.as_str().to_lowercase().chars()).collect(),
                None => String::new(),
            }
        }
        Some(_) => {
            // (a word starts after any character without case: "they're" → "They'Re")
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

fn regex(p: &Params) -> Result<Regex, String> {
    let flag = |k: &str| p.get(k).and_then(Value::as_bool).unwrap_or(false);
    let mut f = String::new();
    for (k, c) in [("case_insensitive", 'i'), ("multiline", 'm'), ("dotall", 's')] {
        if flag(k) {
            f.push(c);
        }
    }
    let pat = str_of(p, "regex_pattern");
    let pat = if f.is_empty() { pat } else { format!("(?{f}){pat}") };
    Regex::new(&pat).map_err(|e| format!("正则写错了：{e}"))
}

fn group<'a>(c: &Captures<'a>, i: usize) -> Option<&'a str> {
    c.get(i).map(|m| m.as_str())
}

/// Extract Text's modes (`EXTRACTS`); a bad pattern gives "".
fn extract(p: &Params) -> Result<String, String> {
    let Ok(re) = regex(p) else { return Ok(String::new()) };
    let s = str_of(p, "string");
    let idx = num_of(p, "group_index").max(0.0) as usize;
    let groups = re.captures_len() - 1;
    let all = || re.captures_iter(&s).filter_map(Result::ok).collect::<Vec<_>>();
    Ok(match EXTRACTS.iter().position(|m| *m == str_of(p, "mode")).unwrap_or(0) {
        0 => re.captures(&s).ok().flatten().and_then(|c| group(&c, 0).map(str::to_owned)).unwrap_or_default(),
        // (as findall: the whole match without groups, else the first group)
        1 => all().iter().map(|c| group(c, if groups == 0 { 0 } else { 1 }).unwrap_or("")).collect::<Vec<_>>().join("\n"),
        2 => re.captures(&s).ok().flatten().filter(|_| groups >= idx).and_then(|c| group(&c, idx).map(str::to_owned)).unwrap_or_default(),
        _ => {
            if groups == 0 || groups < idx {
                return Ok(String::new());
            }
            let found = all();
            let parts: Option<Vec<&str>> = found.iter().map(|c| group(c, idx)).collect();
            parts.ok_or_else(|| format!("第 {idx} 组有一处没匹配上"))?.join("\n")
        }
    })
}

/// `re.sub(pattern, repl, s, count)`: Python's replacement syntax (\1, \g<1>, \g<name>, \n …).
pub fn sub(re: &Regex, repl: &str, s: &str, count: usize) -> Result<String, String> {
    let mut out = String::new();
    let mut last = 0;
    for (n, c) in re.captures_iter(s).enumerate() {
        if count > 0 && n >= count {
            break;
        }
        let c = c.map_err(|e| format!("正则：{e}"))?;
        let m = c.get(0).expect("group 0");
        out.push_str(&s[last..m.start()]);
        expand(re, &c, repl, &mut out)?;
        last = m.end();
    }
    out.push_str(&s[last..]);
    Ok(out)
}

fn expand(re: &Regex, c: &Captures, repl: &str, out: &mut String) -> Result<(), String> {
    let cs: Vec<char> = repl.chars().collect();
    let mut i = 0;
    let push_group = |out: &mut String, i: usize| -> Result<(), String> {
        if i >= re.captures_len() {
            return Err(format!("替换为里的第 {i} 组不存在"));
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
                let close = cs[i..].iter().position(|c| *c == '>').filter(|_| cs.get(i) == Some(&'<')).ok_or("替换为里的 \\g 要写成 \\g<名字>")?;
                let name: String = cs[i + 1..i + close].iter().collect();
                i += close + 1;
                match name.parse::<usize>() {
                    Ok(k) => push_group(out, k)?,
                    Err(_) => out.push_str(c.name(&name).map(|m| m.as_str()).ok_or_else(|| format!("没有叫 {name} 的分组"))?),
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
            a if a.is_ascii_alphabetic() => return Err(format!("替换为里的 \\{a} 认不得")),
            other => {
                out.push('\\');
                out.push(other);
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------- JSON

/// Extract Text from JSON: the key of the first JSON object in the text that reads (from any `{`), as Python's `str` writes
/// it; none, or null: "".
pub fn json_extract(s: &str, key: &str) -> String {
    for (i, _) in s.match_indices('{') {
        let mut it = serde_json::Deserializer::from_str(&s[i..]).into_iter::<Value>();
        let Some(Ok(v)) = it.next() else { continue };
        return match v.get(key) {
            None | Some(Value::Null) => String::new(),
            Some(Value::String(t)) => t.clone(),
            Some(x) => py_repr(x),
        };
    }
    String::new()
}

/// A JSON value as Python's `repr` of what `json.loads` makes of it.
pub fn py_repr(v: &Value) -> String {
    match v {
        Value::Null => "None".into(),
        Value::Bool(b) => if *b { "True" } else { "False" }.into(),
        Value::Number(n) => match (n.as_i64(), n.as_u64()) {
            (Some(i), _) => i.to_string(),
            (_, Some(u)) => u.to_string(),
            _ => py_float(n.as_f64().unwrap_or(f64::NAN)),
        },
        Value::String(s) => py_str_repr(s),
        Value::Array(a) => format!("[{}]", a.iter().map(py_repr).collect::<Vec<_>>().join(", ")),
        Value::Object(o) => format!("{{{}}}", o.iter().map(|(k, v)| format!("{}: {}", py_str_repr(k), py_repr(v))).collect::<Vec<_>>().join(", ")),
    }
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

// ---------------------------------------------------------------- str.format

/// A value as Python has it: what flows here (a whole number is an int).
#[derive(Clone, Debug, PartialEq)]
pub enum Py {
    Str(String),
    Int(i64),
    Float(f64),
    Bool(bool),
}

impl Py {
    pub fn of(d: &Data, k: usize) -> Option<Py> {
        Some(match d {
            Data::Text(v) if !v.is_empty() => Py::Str(cyc(v, k).clone()),
            Data::Number(v) if !v.is_empty() => Py::num(*cyc(v, k)),
            Data::Bool(v) if !v.is_empty() => Py::Bool(*cyc(v, k)),
            _ => return None,
        })
    }
    pub fn num(x: f64) -> Py {
        if x.fract() == 0.0 && x.abs() < 9.007_199_254_740_992e15 { Py::Int(x as i64) } else { Py::Float(x) }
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

/// Python's `template.format(**values)` for named fields: `{name}`, `{name!r}`, `{name:spec}`, `{name[i]}` (a character
/// of a text), `{{` and `}}`.
pub fn format(template: &str, get: &dyn Fn(&str) -> Option<Py>) -> Result<String, String> {
    let cs: Vec<char> = template.chars().collect();
    let mut out = String::new();
    let mut i = 0;
    while i < cs.len() {
        match cs[i] {
            '{' if cs.get(i + 1) == Some(&'{') => {
                out.push('{');
                i += 2;
            }
            '}' if cs.get(i + 1) == Some(&'}') => {
                out.push('}');
                i += 2;
            }
            '}' => return Err("模板里有一个单独的 }：写成 }}".into()),
            '{' => {
                let close = cs[i..].iter().position(|c| *c == '}').ok_or("模板里的 { 没有对应的 }：要写 { 本身就写成 {{")?;
                let field: String = cs[i + 1..i + close].iter().collect();
                i += close + 1;
                out.push_str(&field_text(&field, get)?);
            }
            c => {
                out.push(c);
                i += 1;
            }
        }
    }
    Ok(out)
}

fn field_text(field: &str, get: &dyn Fn(&str) -> Option<Py>) -> Result<String, String> {
    let (head, spec) = field.split_once(':').unwrap_or((field, ""));
    let (name, conv) = head.split_once('!').unwrap_or((head, ""));
    let (base, index) = match name.split_once('[') {
        Some((b, rest)) => (b, Some(rest.strip_suffix(']').ok_or_else(|| format!("模板里的「{field}」少了 ]"))?)),
        None => (name, None),
    };
    if base.is_empty() || base.chars().all(|c| c.is_ascii_digit()) {
        return Err(format!("模板里的「{field}」要写名字（a 到 z）"));
    }
    let mut v = get(base).ok_or_else(|| format!("模板用到的「{base}」没接"))?;
    if let Some(ix) = index {
        let Py::Str(s) = &v else { return Err(format!("「{base}」不是文本，取不了 [{ix}]")) };
        let at: i64 = ix.parse().map_err(|_| format!("「{base}[{ix}]」的序号不是整数"))?;
        let chars: Vec<char> = s.chars().collect();
        let k = if at < 0 { at + chars.len() as i64 } else { at };
        let c = usize::try_from(k).ok().and_then(|k| chars.get(k)).ok_or_else(|| format!("「{base}」没有第 {at} 个字符"))?;
        v = Py::Str(c.to_string());
    }
    let v = match conv {
        "" => v,
        "s" => Py::Str(v.str()),
        "r" | "a" => Py::Str(v.repr()),
        c => return Err(format!("模板里的 !{c} 认不得（只有 !s !r !a）")),
    };
    format_spec(&v, spec)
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
        format(t, &|n| vals.iter().find(|(k, _)| *k == n).map(|(_, v)| v.clone()))
    }

    #[test]
    fn format_as_python_does() {
        let v = [("a", Py::Str("cat".into())), ("b", Py::Float(3.14159)), ("c", Py::Int(42)), ("d", Py::Bool(true)), ("e", Py::Float(1.0))];
        assert_eq!(f("{a} {b} {c} {d} {e}", &v).unwrap(), "cat 3.14159 42 True 1.0");
        assert_eq!(f("{b:.2f}|{c:05d}|{a:>6}|{a:^7}|{c:x}|{c:#b}", &v).unwrap(), "3.14|00042|   cat|  cat  |2a|0b101010");
        assert_eq!(f("{a!r} {{x}} {a[0]} {a[-1]}", &v).unwrap(), "'cat' {x} c t");
        assert_eq!(f("{c:,}|{b:e}|{b:.3g}|{d:d}|{b:+.1f}", &[("c", Py::Int(1234567)), ("b", Py::Float(3.14159)), ("d", Py::Bool(true))]).unwrap(), "1,234,567|3.141590e+00|3.14|1|+3.1");
        assert_eq!(f("{e:.1%}|{e:g}|{x:g}", &[("e", Py::Float(0.25)), ("x", Py::Float(1e-7))]).unwrap(), "25.0%|0.25|1e-07");
        assert!(f("{z}", &v).is_err());
        assert!(f("{}", &v).is_err());
        assert!(f("{a", &v).is_err());
    }

    #[test]
    fn floats_print_as_python_repr() {
        for (x, s) in [(0.1, "0.1"), (1.0, "1.0"), (1e16, "1e+16"), (1e-5, "1e-05"), (123456.5, "123456.5"), (0.0001, "0.0001"), (-2.5e-7, "-2.5e-07"), (1.5e300, "1.5e+300")] {
            assert_eq!(py_float(x), s);
        }
    }

    #[test]
    fn strings_as_python_does() {
        assert_eq!(slice("hello", 1, -1), "ell");
        assert_eq!(slice("hello", -3, 100), "llo");
        assert_eq!(slice("hello", 3, 1), "");
        assert_eq!(slice("你好世界", 1, 3), "好世");
        assert_eq!(case("they're bill's", "每词首字母大写"), "They'Re Bill'S");
        assert_eq!(case("hELLO wORLD", "首字母大写"), "Hello world");
        assert_eq!(case("straße", "全大写"), "STRASSE");
        assert_eq!("\x1c a \u{85}".trim_matches(py_space), "a");
        assert_eq!("abc".replace("", "-"), "-a-b-c-");
    }

    #[test]
    fn regex_as_python_does() {
        let re = Regex::new(r"(\w+)@(?P<host>\w+)").unwrap();
        assert_eq!(sub(&re, r"\2 at \g<1> (\g<host>)\n", "x a@b y c@d", 0).unwrap(), "x b at a (b)\n y d at c (d)\n");
        assert_eq!(sub(&re, r"[\g<0>]", "a@b c@d", 1).unwrap(), "[a@b] c@d");
        assert!(sub(&re, r"\d", "a@b", 0).is_err());
        assert_eq!(sub(&re, r"\&", "a@b", 0).unwrap(), "\\&");
        let p = |pat: &str, mode: &str, idx: f64| -> Params {
            [("string", Value::from("a1 b22 c333")), ("regex_pattern", Value::from(pat)), ("mode", Value::from(mode)), ("group_index", Value::from(idx)), ("case_insensitive", Value::from(true))].into_iter().map(|(k, v)| (k.to_owned(), v)).collect()
        };
        assert_eq!(extract(&p(r"[a-z]\d+", "第一个匹配", 1.0)).unwrap(), "a1");
        assert_eq!(extract(&p(r"[a-z](\d+)", "全部匹配", 1.0)).unwrap(), "1\n22\n333");
        assert_eq!(extract(&p(r"([a-z])(\d+)", "全部分组", 2.0)).unwrap(), "1\n22\n333");
        assert_eq!(extract(&p(r"([a-z])(\d+)", "第一个分组", 3.0)).unwrap(), "");
        assert_eq!(extract(&p(r"(", "第一个匹配", 1.0)).unwrap(), "");
        assert_eq!(extract(&p(r"B(?=\d)", "第一个匹配", 0.0)).unwrap(), "b");
    }

    #[test]
    fn json_extract_as_comfyuis() {
        assert_eq!(json_extract(r#"noise {"a": 1.0, "b": true, "c": {"d": [1, "x"]}} tail"#, "a"), "1.0");
        assert_eq!(json_extract(r#"{"a": 1.0, "b": true}"#, "b"), "True");
        assert_eq!(json_extract(r#"{"c": {"d": [1, "x", null]}}"#, "c"), "{'d': [1, 'x', None]}");
        assert_eq!(json_extract(r#"{bad {"k": "v"}"#, "k"), "v");
        assert_eq!(json_extract(r#"{"k": null}"#, "k"), "");
        assert_eq!(json_extract("no json", "k"), "");
    }
}
