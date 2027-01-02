//! Jinja as transformers sets it up for chat templates (utils/chat_template_utils.py `_compile_jinja_template`: an
//! ImmutableSandboxedEnvironment with trim_blocks, lstrip_blocks, loop controls and the `generation` tag, `tojson` as
//! json.dumps, raise_exception, strftime_now), on minijinja. Where the two differ in what a template sees (Python's
//! True / None, a dictionary as text, floats, `is iterable` of a text), it is Python's way here.

use minijinja::value::{Kwargs, Value, ValueKind};
use minijinja::{Environment, Error, ErrorKind, State};

/// A moment as clocks on the wall show it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Moment {
    pub year: i32,
    /// 1..12
    pub month: u32,
    pub day: u32,
    pub hour: u32,
    pub minute: u32,
    pub second: u32,
}

/// Where the time comes from (tests stop it).
pub type Clock = fn() -> Moment;

/// Now, local time.
#[cfg(unix)]
#[cfg_attr(test, allow(dead_code))]
pub fn now() -> Moment {
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0) as libc::time_t;
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    unsafe { libc::localtime_r(&t, &mut tm) };
    Moment { year: tm.tm_year + 1900, month: tm.tm_mon as u32 + 1, day: tm.tm_mday as u32, hour: tm.tm_hour as u32, minute: tm.tm_min as u32, second: tm.tm_sec as u32 }
}

/// Now, local time.
#[cfg(windows)]
#[cfg_attr(test, allow(dead_code))]
pub fn now() -> Moment {
    let mut t: windows_sys::Win32::Foundation::SYSTEMTIME = unsafe { std::mem::zeroed() };
    unsafe { windows_sys::Win32::System::SystemInformation::GetLocalTime(&mut t) };
    Moment { year: t.wYear as i32, month: t.wMonth as u32, day: t.wDay as u32, hour: t.wHour as u32, minute: t.wMinute as u32, second: t.wSecond as u32 }
}

/// The clock of a model folder's own templates.
#[cfg(not(test))]
pub use now as wall;
/// In tests: the day the references with a date in them were made on (testdata/chat_pages.json, gguf_text_ref.py).
#[cfg(test)]
pub fn wall() -> Moment {
    Moment { year: 2026, month: 12, day: 24, hour: 12, minute: 0, second: 0 }
}

impl Moment {
    /// Day of the week, 0 Sunday (Sakamoto).
    fn weekday(&self) -> usize {
        const T: [i32; 12] = [0, 3, 2, 5, 0, 3, 5, 1, 4, 6, 2, 4];
        let y = if self.month < 3 { self.year - 1 } else { self.year };
        (y + y / 4 - y / 100 + y / 400 + T[(self.month.clamp(1, 12) - 1) as usize] + self.day as i32).rem_euclid(7) as usize
    }

    fn day_of_year(&self) -> u32 {
        let leap = self.year % 4 == 0 && (self.year % 100 != 0 || self.year % 400 == 0);
        const D: [u32; 12] = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334];
        D[(self.month.clamp(1, 12) - 1) as usize] + self.day + u32::from(leap && self.month > 2)
    }

    /// strftime in the C locale, with glibc's `%-d` (no leading zero); a code it does not know stays as it is.
    pub fn format(&self, f: &str) -> String {
        const DAYS: [&str; 7] = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"];
        const MONTHS: [&str; 12] = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
        let (day, month) = (DAYS[self.weekday()], MONTHS[(self.month.clamp(1, 12) - 1) as usize]);
        let twelve = if self.hour % 12 == 0 { 12 } else { self.hour % 12 };
        let mut out = String::new();
        let mut it = f.chars().peekable();
        while let Some(c) = it.next() {
            if c != '%' {
                out.push(c);
                continue;
            }
            let bare = it.next_if_eq(&'-').is_some();
            let two = |out: &mut String, v: u32| out.push_str(&if bare { format!("{v}") } else { format!("{v:02}") });
            match it.next() {
                Some('Y') => out.push_str(&format!("{}", self.year)),
                Some('y') => two(&mut out, self.year.rem_euclid(100) as u32),
                Some('m') => two(&mut out, self.month),
                Some('d') => two(&mut out, self.day),
                Some('e') => out.push_str(&if bare { format!("{}", self.day) } else { format!("{:2}", self.day) }),
                Some('H') => two(&mut out, self.hour),
                Some('I') => two(&mut out, twelve),
                Some('M') => two(&mut out, self.minute),
                Some('S') => two(&mut out, self.second),
                Some('p') => out.push_str(if self.hour < 12 { "AM" } else { "PM" }),
                Some('j') => out.push_str(&if bare { format!("{}", self.day_of_year()) } else { format!("{:03}", self.day_of_year()) }),
                Some('A') => out.push_str(day),
                Some('a') => out.push_str(&day[..3]),
                Some('B') => out.push_str(month),
                Some('b' | 'h') => out.push_str(&month[..3]),
                Some('F') => out.push_str(&self.format("%Y-%m-%d")),
                Some('T') => out.push_str(&self.format("%H:%M:%S")),
                Some('R') => out.push_str(&self.format("%H:%M")),
                Some('D' | 'x') => out.push_str(&self.format("%m/%d/%y")),
                Some('X') => out.push_str(&self.format("%H:%M:%S")),
                Some('c') => out.push_str(&self.format("%a %b %e %H:%M:%S %Y")),
                Some('w') => out.push_str(&format!("{}", self.weekday())),
                // (datetime.now() has no zone: Python writes nothing)
                Some('z' | 'Z') => {}
                Some('n') => out.push('\n'),
                Some('t') => out.push('\t'),
                Some('%') => out.push('%'),
                Some(o) => {
                    out.push('%');
                    if bare {
                        out.push('-');
                    }
                    out.push(o);
                }
                None => out.push('%'),
            }
        }
        out
    }
}

// ------------------------------------------------------------------ values as Python writes them

/// A float as Python's repr.
pub fn float(f: f64) -> String {
    if f.is_nan() {
        return "nan".into();
    }
    if f.is_infinite() {
        return if f > 0.0 { "inf" } else { "-inf" }.into();
    }
    let a = f.abs();
    if a != 0.0 && !(1e-4..1e16).contains(&a) {
        let s = format!("{f:e}");
        let (m, e) = s.split_once('e').unwrap_or((&s, "0"));
        let e: i32 = e.parse().unwrap_or(0);
        return format!("{m}e{}{:02}", if e < 0 { '-' } else { '+' }, e.abs());
    }
    format!("{f:?}")
}

fn number(v: &Value) -> String {
    if v.is_integer() { v.to_string() } else { f64::try_from(v.clone()).map(float).unwrap_or_else(|_| v.to_string()) }
}

/// A value's entries, when it is a map.
fn entries(v: &Value) -> Result<Vec<(Value, Value)>, Error> {
    v.try_iter()?.map(|k| v.get_item(&k).map(|x| (k, x))).collect()
}

/// str(v), an undefined one nothing.
pub fn text(v: &Value) -> Result<String, Error> {
    match v.kind() {
        ValueKind::Undefined => Ok(String::new()),
        ValueKind::String => Ok(v.as_str().unwrap_or("").to_owned()),
        _ => {
            let mut s = String::new();
            repr(v, &mut s)?;
            Ok(s)
        }
    }
}

fn repr(v: &Value, out: &mut String) -> Result<(), Error> {
    match v.kind() {
        ValueKind::None => out.push_str("None"),
        ValueKind::Undefined => out.push_str("Undefined"),
        ValueKind::Bool => out.push_str(if v.is_true() { "True" } else { "False" }),
        ValueKind::Number => out.push_str(&number(v)),
        ValueKind::String => {
            let s = v.as_str().unwrap_or("");
            let q = if s.contains('\'') && !s.contains('"') { '"' } else { '\'' };
            out.push(q);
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
                    // (what Python takes as not printable: controls, spaces other than the plain one)
                    c if (c.is_control() || (c.is_whitespace() && c != ' ')) && (c as u32) < 0x100 => out.push_str(&format!("\\x{:02x}", c as u32)),
                    c if c.is_whitespace() && c != ' ' => out.push_str(&format!("\\u{:04x}", c as u32)),
                    c => out.push(c),
                }
            }
            out.push(q);
        }
        ValueKind::Map => {
            out.push('{');
            for (i, (k, x)) in entries(v)?.into_iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                repr(&k, out)?;
                out.push_str(": ");
                repr(&x, out)?;
            }
            out.push('}');
        }
        ValueKind::Seq | ValueKind::Iterable => {
            out.push('[');
            for (i, x) in v.try_iter()?.enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                repr(&x, out)?;
            }
            out.push(']');
        }
        _ => out.push_str(&v.to_string()),
    }
    Ok(())
}

/// How json.dumps writes.
struct Dumps {
    ascii: bool,
    /// one step of the indentation (none: all on one line)
    indent: Option<String>,
    item: String,
    key: String,
    sort: bool,
}

impl Dumps {
    fn string(&self, s: &str, out: &mut String) {
        out.push('"');
        for c in s.chars() {
            match c {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                '\u{8}' => out.push_str("\\b"),
                '\u{c}' => out.push_str("\\f"),
                c if (c as u32) < 0x20 || (self.ascii && !(' '..='~').contains(&c)) => {
                    for u in c.encode_utf16(&mut [0; 2]) {
                        out.push_str(&format!("\\u{u:04x}"));
                    }
                }
                c => out.push(c),
            }
        }
        out.push('"');
    }

    fn line(&self, depth: usize, out: &mut String) {
        if let Some(i) = &self.indent {
            out.push('\n');
            (0..depth).for_each(|_| out.push_str(i));
        }
    }

    fn write(&self, v: &Value, depth: usize, out: &mut String) -> Result<(), Error> {
        match v.kind() {
            ValueKind::None => out.push_str("null"),
            ValueKind::Bool => out.push_str(if v.is_true() { "true" } else { "false" }),
            ValueKind::Number => out.push_str(&match number(v).as_str() {
                "nan" => "NaN".to_owned(),
                "inf" => "Infinity".to_owned(),
                "-inf" => "-Infinity".to_owned(),
                n => n.to_owned(),
            }),
            ValueKind::String => self.string(v.as_str().unwrap_or(""), out),
            ValueKind::Map => {
                let mut m = entries(v)?;
                if self.sort {
                    m.sort_by(|a, b| a.0.as_str().unwrap_or("").chars().cmp(b.0.as_str().unwrap_or("").chars()));
                }
                if m.is_empty() {
                    out.push_str("{}");
                    return Ok(());
                }
                out.push('{');
                for (i, (k, x)) in m.into_iter().enumerate() {
                    if i > 0 {
                        out.push_str(&self.item);
                    }
                    self.line(depth + 1, out);
                    match k.as_str() {
                        Some(s) => self.string(s, out),
                        None => {
                            let mut s = String::new();
                            self.write(&k, 0, &mut s)?;
                            self.string(&s, out);
                        }
                    }
                    out.push_str(&self.key);
                    self.write(&x, depth + 1, out)?;
                }
                self.line(depth, out);
                out.push('}');
            }
            ValueKind::Seq | ValueKind::Iterable => {
                let l: Vec<Value> = v.try_iter()?.collect();
                if l.is_empty() {
                    out.push_str("[]");
                    return Ok(());
                }
                out.push('[');
                for (i, x) in l.iter().enumerate() {
                    if i > 0 {
                        out.push_str(&self.item);
                    }
                    self.line(depth + 1, out);
                    self.write(x, depth + 1, out)?;
                }
                self.line(depth, out);
                out.push(']');
            }
            k => return Err(Error::new(ErrorKind::InvalidOperation, format!("Object of type {k} is not JSON serializable"))),
        }
        Ok(())
    }
}

/// transformers' `tojson`: json.dumps(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False).
fn tojson(v: &Value, ensure_ascii: Option<bool>, kw: Kwargs) -> Result<Value, Error> {
    let indent = match kw.get::<Option<Value>>("indent")?.filter(|v| !v.is_none()) {
        None => None,
        Some(v) => Some(match v.as_str() {
            Some(s) => s.to_owned(),
            None => " ".repeat(v.as_i64().unwrap_or(0).clamp(0, 64) as usize),
        }),
    };
    let sep = kw.get::<Option<Value>>("separators")?.filter(|v| !v.is_none());
    let part = |i: usize| sep.as_ref().and_then(|s| s.get_item_by_index(i).ok()).and_then(|s| s.as_str().map(str::to_owned));
    let d = Dumps {
        ascii: ensure_ascii.or(kw.get::<Option<bool>>("ensure_ascii")?).unwrap_or(false),
        item: part(0).unwrap_or_else(|| if indent.is_some() { "," } else { ", " }.into()),
        key: part(1).unwrap_or_else(|| ": ".into()),
        sort: kw.get::<Option<bool>>("sort_keys")?.unwrap_or(false),
        indent,
    };
    kw.assert_all_used()?;
    let mut s = String::new();
    d.write(v, 0, &mut s)?;
    Ok(Value::from(s))
}

/// The methods of Python's strings minijinja-contrib does not have.
fn method(state: &mut State, v: &Value, name: &str, args: &[Value]) -> Result<Value, Error> {
    if let Some(s) = v.as_str() {
        let arg = args.first().and_then(Value::as_str);
        let three = |a: &str, b: &str, c: &str| Ok(Value::from(vec![Value::from(a), Value::from(b), Value::from(c)]));
        match (name, arg) {
            ("removeprefix", Some(p)) => return Ok(Value::from(s.strip_prefix(p).unwrap_or(s))),
            ("removesuffix", Some(p)) => return Ok(Value::from(s.strip_suffix(p).unwrap_or(s))),
            ("partition", Some(p)) if !p.is_empty() => {
                return match s.split_once(p) {
                    Some((a, b)) => three(a, p, b),
                    None => three(s, "", ""),
                };
            }
            ("rpartition", Some(p)) if !p.is_empty() => {
                return match s.rsplit_once(p) {
                    Some((a, b)) => three(a, p, b),
                    None => three("", "", s),
                };
            }
            ("rsplit", Some(p)) if !p.is_empty() => {
                let most = args.get(1).and_then(Value::as_i64).filter(|n| *n >= 0);
                let mut l: Vec<Value> = match most {
                    Some(n) => s.rsplitn(n as usize + 1, p).map(Value::from).collect(),
                    None => s.rsplit(p).map(Value::from).collect(),
                };
                l.reverse();
                return Ok(Value::from(l));
            }
            _ => {}
        }
    }
    minijinja_contrib::pycompat::unknown_method_callback(state, v, name, args)
}

/// The `generation` tag (it marks what the assistant wrote, for training) as a block that is always there.
fn without_generation(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let mut rest = src;
    while let Some(i) = rest.find("{%") {
        let (before, tag) = rest.split_at(i);
        out.push_str(before);
        let Some(end) = tag.find("%}") else { break };
        let inner = &tag[2..end];
        let open = inner.starts_with(['-', '+']).then(|| &inner[..1]).unwrap_or("");
        let body = &inner[open.len()..];
        let close = body.ends_with(['-', '+']).then(|| &body[body.len() - 1..]).unwrap_or("");
        match body[..body.len() - close.len()].trim() {
            "generation" => out.push_str(&format!("{{%{open} if true {close}%}}")),
            "endgeneration" => out.push_str(&format!("{{%{open} endif {close}%}}")),
            _ => out.push_str(&tag[..end + 2]),
        }
        rest = &tag[end + 2..];
    }
    out.push_str(rest);
    out
}

/// What a template may do in all: a template is part of a download, and one that never ends has to stop.
const FUEL: u64 = 500_000_000;

/// What `keep()` writes: found and taken out again behind the template (template.rs). Another in every process, so that no text has it.
pub static KEEP: std::sync::LazyLock<String> = std::sync::LazyLock::new(|| format!("\u{10fffe}{}\u{10fffe}", uuid::Uuid::new_v4().simple()));

/// An environment with these templates (name, source).
pub fn environment(templates: &[(String, String)], clock: Clock) -> Result<Environment<'static>, Error> {
    let mut env = Environment::new();
    env.set_syntax(minijinja::syntax::SyntaxConfig::builder().trim_blocks(true).lstrip_blocks(true).build()?);
    env.set_fuel(Some(FUEL));
    env.set_auto_escape_callback(|_| minijinja::AutoEscape::None);
    env.set_unknown_method_callback(method);
    env.set_formatter(|out, _, v| match v.as_str() {
        Some(s) => out.write_str(s).map_err(Error::from),
        None => out.write_str(&text(v)?).map_err(Error::from),
    });
    env.add_filter("tojson", tojson);
    env.add_filter("string", |v: &Value| text(v).map(Value::from));
    env.add_test("iterable", |v: &Value| matches!(v.kind(), ValueKind::Seq | ValueKind::Map | ValueKind::Iterable | ValueKind::String | ValueKind::Undefined));
    env.add_test("sequence", |v: &Value| matches!(v.kind(), ValueKind::Seq | ValueKind::Map | ValueKind::String | ValueKind::Undefined));
    env.add_function("raise_exception", |m: &Value| -> Result<Value, Error> { Err(Error::new(ErrorKind::InvalidOperation, text(m)?)) });
    // (docs/plugins.md, "Language models": a template that says itself where a prompt is worth keeping)
    env.add_function("keep", || KEEP.as_str());
    env.add_function("strftime_now", move |f: &str| clock().format(f));
    for (name, src) in templates {
        env.add_template_owned(name.clone(), without_generation(src))?;
    }
    Ok(env)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at() -> Moment {
        Moment { year: 2026, month: 3, day: 1, hour: 9, minute: 5, second: 7 }
    }

    fn render(src: &str) -> String {
        let env = environment(&[("t".into(), src.into())], at).unwrap();
        env.get_template("t").unwrap().render(Value::from_pairs([("x", Value::from(1))])).unwrap()
    }

    #[test]
    fn times() {
        assert_eq!(at().format("%A %a %d %-d %e %B %b %Y %y %H:%M:%S %I %p %j %F %% %Q"), "Sunday Sun 01 1  1 March Mar 2026 26 09:05:07 09 AM 060 2026-03-01 % %Q");
        assert_eq!(Moment { year: 2024, month: 12, day: 31, hour: 0, minute: 0, second: 0 }.format("%a %j %I%p"), "Tue 366 12AM");
        let n = now();
        assert!(n.year >= 2026 && (1..=12).contains(&n.month) && (1..=31).contains(&n.day));
    }

    #[test]
    fn values_as_python_writes_them() {
        assert_eq!(render("{{ true }} {{ none }} {{ [1, 1.0, 'a', \"it's\", none] }} {{ {'k': false} }}{{ nothing }}"), "True None [1, 1.0, 'a', \"it's\", None] {'k': False}");
        assert_eq!(render("{{ {'b': 'é\\n<&>', 'a': [1, 0.00001, {}, []]} | tojson }}"), "{\"b\": \"é\\n<&>\", \"a\": [1, 1e-05, {}, []]}");
        assert_eq!(render("{{ {'b': 1, 'a': [1, 2]} | tojson(indent=2, sort_keys=true) }}"), "{\n  \"a\": [\n    1,\n    2\n  ],\n  \"b\": 1\n}");
        assert_eq!(render("{{ {'b': 'é'} | tojson(ensure_ascii=true, separators=(',', ':')) }}"), "{\"b\":\"\\u00e9\"}");
        assert_eq!(render("{{ 'a' is iterable }} {{ none is iterable }} {{ 'a' is sequence }} {{ {} is mapping }} {{ {} is sequence }}"), "True False True True True");
        assert_eq!(render("{{ {'a': 1} | string }}{{ 'x.y.z'.rsplit('.', 1)[-1] }}{{ 'a=b'.partition('=')[2] }}"), "{'a': 1}zb");
    }

    #[test]
    fn blocks() {
        assert_eq!(render("  {% generation %}\n  a\n  {%- endgeneration -%}  b\n"), "  ab");
        assert_eq!(render("{% for i in [1, 2, 3] %}{% if i == 2 %}{% continue %}{% endif %}{{ i }}{{ loop.nextitem }}{% endfor %}"), "123");
        assert_eq!(render("{% set ns = namespace(a=1) %}{% if x %}{% set y = 2 %}{% set ns.a = 5 %}{% endif %}{{ y }}{{ ns.a }}{{ [3, 4][::-1][0] }}"), "254");
        let env = environment(&[("t".into(), "{{ raise_exception('No ' ~ 1) }}".into())], at).unwrap();
        assert_eq!(env.get_template("t").unwrap().render(()).unwrap_err().detail(), Some("No 1"));
        let env = environment(&[("t".into(), "{% macro f(n) %}{{ f(n) }}{% endmacro %}{{ f(1) }}".into())], at).unwrap();
        assert!(env.get_template("t").unwrap().render(()).is_err(), "it ends");
    }
}
