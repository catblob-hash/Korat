//! What an answer has to look like, as the grammar korat-llm keeps it to (engine/src/llm/grammar.h: GBNF over bytes and tokens): a JSON schema, a regular expression, a list of choices, a
//! grammar as it is given, free text with pieces of a form in it (shape_tags.rs), and the calls of functions as the Qwen models, NemoChonk and Muse Glimmer write them.
//!
//! A schema says more than a grammar can hold; what is left out would be a promise broken, so it is an error with its name (`uniqueItems`, `not`, `multipleOf` ..). An object's
//! properties come in the schema's order, those not required may be left out, others only where `additionalProperties` says so (or the schema names none at all).

use crate::atem::escaped;
use crate::tools::{Json, Tool};
use serde_json::Value;
use std::collections::HashMap;
use std::fmt::Write;

type Out<T> = Result<T, String>;

/// Between JSON's pieces: nothing, a space, or a new line and its indent. (Any number of spaces is what a model without a way on writes for ever.)
const WS: &str = "ws ::= | \" \" | \"\\n\" [ \\t]{0,24}\n";
const CHAR: &str = "char ::= [^\"\\\\\\x00-\\x1f\\x7f] | \"\\\\\" ([\"\\\\/bfnrt] | \"u\" [0-9a-fA-F]{4})\n";

/// The text of a grammar as it grows: rules by name, one for a thing however often it is asked for.
#[derive(Default)]
struct Book {
    rules: Vec<(String, String)>,
    named: HashMap<String, usize>,
    /// a `$ref`'s rule, of the schema at hand ([`Book::schema`])
    refs: HashMap<String, String>,
    n_refs: usize,
    n: usize,
    /// rules that came as a grammar's text
    given: String,
}

/// A literal as the grammar writes it.
fn lit(s: &str) -> String {
    let mut o = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            c if (c as u32) < 0x20 || c as u32 == 0x7f => drop(write!(o, "\\x{:02x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

/// A code point inside a class.
fn point(c: u32) -> String {
    match char::from_u32(c) {
        Some(c) if c.is_ascii_alphanumeric() => c.to_string(),
        _ if c < 0x10000 => format!("\\u{c:04x}"),
        _ => format!("\\U{c:08x}"),
    }
}

impl Book {
    fn rule(&mut self, name: &str, body: String) -> String {
        if let Some(i) = self.named.get(name) {
            debug_assert_eq!(self.rules[*i].1, body);
            return name.to_owned();
        }
        self.named.insert(name.to_owned(), self.rules.len());
        self.rules.push((name.to_owned(), body));
        name.to_owned()
    }

    fn fresh(&mut self, body: String) -> String {
        if let Some((n, _)) = self.rules.iter().find(|(n, b)| n.starts_with("r-") && *b == body) {
            return n.clone();
        }
        self.n += 1;
        let n = format!("r-{}", self.n);
        self.rule(&n, body)
    }

    fn text(self, root: &str) -> String {
        let mut o = format!("root ::= {root}\n{WS}{CHAR}");
        for (n, b) in &self.rules {
            let _ = writeln!(o, "{n} ::= {b}");
        }
        o + &self.given
    }

    /// A whole schema's values. (Another schema's `$ref`s are other places, by whatever names.)
    fn schema(&mut self, root: &Json, s: &Json) -> Out<String> {
        self.refs.clear();
        Schema { book: self, root, depth: 0 }.of(s)
    }

    /// Any JSON value.
    fn any(&mut self) -> String {
        if !self.named.contains_key("value") {
            self.rule("value", "object | array | string | number | \"true\" | \"false\" | \"null\"".into());
            self.rule("object", "\"{\" ws (string ws \":\" ws value (ws \",\" ws string ws \":\" ws value)*)? ws \"}\"".into());
            self.rule("array", "\"[\" ws (value (ws \",\" ws value)*)? ws \"]\"".into());
            self.string();
            self.number();
        }
        "value".into()
    }

    fn string(&mut self) -> String {
        self.rule("string", "\"\\\"\" char* \"\\\"\"".into())
    }

    fn number(&mut self) -> String {
        let int = self.integer();
        self.rule("number", format!("{int} (\".\" [0-9]{{1,20}})? ([eE] [-+]? [0-9]{{1,3}})?"))
    }

    fn integer(&mut self) -> String {
        self.rule("integer", "\"-\"? (\"0\" | [1-9] [0-9]{0,18})".into())
    }
}

// ------------------------------------------------------------------ JSON schemas

/// What of a schema is no rule for the text (or is one a model need not hear of).
const SAYS_NOTHING: &[&str] = &[
    "$schema", "$id", "$comment", "$anchor", "title", "description", "default", "examples", "example", "deprecated", "readOnly", "writeOnly", "strict", "$defs", "definitions", "nullable", "discriminator", "x-order",
];

fn num(v: Option<&Json>) -> Option<f64> {
    match v {
        Some(Json::Leaf(v)) => v.as_f64(),
        _ => None,
    }
}

fn count(s: &Json, k: &str) -> Out<Option<usize>> {
    match s.get(k) {
        None => Ok(None),
        Some(Json::Leaf(v)) if v.as_u64().is_some_and(|n| n <= 4096) => Ok(v.as_u64().map(|n| n as usize)),
        Some(v) => Err(format!("schema: {k} {}: a number up to 4096 is wanted", v.dump())),
    }
}

fn only(s: &Json, known: &[&str]) -> Out<()> {
    let Json::Map(m) = s else { return Ok(()) };
    match m.iter().find(|(k, _)| !known.contains(&k.as_str()) && !SAYS_NOTHING.contains(&k.as_str())) {
        Some((k, _)) => Err(format!("schema: `{k}` is not supported here")),
        None => Ok(()),
    }
}

struct Schema<'a> {
    book: &'a mut Book,
    /// the whole, where `$ref`s point
    root: &'a Json,
    depth: usize,
}

impl Schema<'_> {
    fn find(&self, r: &str) -> Out<Json> {
        let mut at = self.root;
        let Some(p) = r.strip_prefix('#') else { return Err(format!("schema: $ref {r}: only places inside the schema")) };
        for k in p.split('/').filter(|k| !k.is_empty()) {
            let k = percent_encoding::percent_decode_str(k).decode_utf8_lossy().replace("~1", "/").replace("~0", "~");
            at = match at {
                Json::List(l) => k.parse::<usize>().ok().and_then(|i| l.get(i)),
                _ => at.get(&k),
            }
            .ok_or_else(|| format!("schema: $ref {r}: there is no such place"))?;
        }
        Ok(at.clone())
    }

    /// The rule (or a piece in brackets) of a schema's values.
    fn of(&mut self, s: &Json) -> Out<String> {
        self.depth += 1;
        let r = if self.depth > 100 { Err("schema: too deep".into()) } else { self.one(s) };
        self.depth -= 1;
        r
    }

    fn one(&mut self, s: &Json) -> Out<String> {
        if let Json::Leaf(Value::Bool(yes)) = s {
            return if *yes { Ok(self.book.any()) } else { Err("schema: `false` allows nothing".into()) };
        }
        let Json::Map(m) = s else { return Err("schema: an object is wanted".into()) };
        if let Some(r) = s.get("$ref").and_then(Json::str) {
            only(s, &["$ref"])?;
            if let Some(n) = self.book.refs.get(r) {
                return Ok(n.clone());
            }
            // (its name first: it may name itself)
            self.book.n_refs += 1;
            let n = format!("ref-{}", self.book.n_refs);
            self.book.refs.insert(r.to_owned(), n.clone());
            let to = self.find(r)?;
            let body = self.of(&to)?;
            return Ok(self.book.rule(&n, body));
        }
        if let Some(v) = s.get("const") {
            return Ok(lit(&v.dump()));
        }
        if let Some(Json::List(l)) = s.get("enum") {
            if l.is_empty() {
                return Err("schema: an empty enum".into());
            }
            let of = types(s);
            let fits: Vec<String> = l.iter().filter(|v| of.is_empty() || of.iter().any(|t| is(v, t))).map(|v| lit(&v.dump())).collect();
            return if fits.is_empty() { Err("schema: no value of the enum has its type".into()) } else { Ok(format!("({})", fits.join(" | "))) };
        }
        for k in ["anyOf", "oneOf"] {
            if let Some(Json::List(l)) = s.get(k) {
                // (what stands beside it holds for each)
                let rest = Json::Map(m.iter().filter(|(x, _)| x != k && !matches!(x.as_str(), "type") && !SAYS_NOTHING.contains(&x.as_str())).cloned().collect());
                let mut all = Vec::new();
                for v in l {
                    let v = if matches!(&rest, Json::Map(r) if r.is_empty()) { v.clone() } else { self.both(&rest, v)? };
                    let r = self.of(&v)?;
                    if !all.contains(&r) {
                        all.push(r);
                    }
                }
                return if all.is_empty() { Err(format!("schema: an empty {k}")) } else { Ok(format!("({})", all.join(" | "))) };
            }
        }
        if let Some(Json::List(l)) = s.get("allOf") {
            let mut to = Json::Map(m.iter().filter(|(x, _)| x != "allOf").cloned().collect());
            for v in l {
                to = self.both(&to, v)?;
            }
            return self.of(&to);
        }
        let mut of = types(s);
        if of.is_empty() {
            let has = |k: &[&str]| k.iter().any(|k| s.get(k).is_some());
            if has(&["properties", "required", "additionalProperties"]) {
                of.push("object".into());
            } else if has(&["items", "prefixItems", "minItems", "maxItems"]) {
                of.push("array".into());
            } else if has(&["pattern", "format", "minLength", "maxLength"]) {
                of.push("string".into());
            } else if has(&["minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"]) {
                of.push("number".into());
            } else {
                only(s, &["type"])?;
                return Ok(self.book.any());
            }
        }
        if matches!(s.get("nullable"), Some(Json::Leaf(Value::Bool(true)))) && !of.iter().any(|t| t == "null") {
            of.push("null".into());
        }
        let mut all = Vec::new();
        for t in &of {
            all.push(match t.as_str() {
                "null" => "\"null\"".to_owned(),
                "boolean" => "(\"true\" | \"false\")".to_owned(),
                "integer" | "number" => self.numbers(s, t == "integer")?,
                "string" => self.strings(s)?,
                "array" => self.arrays(s)?,
                "object" => self.objects(s)?,
                t => return Err(format!("schema: no type `{t}`")),
            });
        }
        Ok(if all.len() == 1 { all.remove(0) } else { format!("({})", all.join(" | ")) })
    }

    /// Two schemas that both hold, as one: objects' properties together, the narrower of two numbers.
    fn both(&self, a: &Json, b: &Json) -> Out<Json> {
        let open = |v: &Json| -> Out<Json> {
            match v.get("$ref").and_then(Json::str) {
                Some(r) => self.find(r),
                None => Ok(v.clone()),
            }
        };
        let (a, b) = (open(a)?, open(b)?);
        let (Json::Map(mut m), Json::Map(b)) = (a, b) else { return Err("schema: allOf of what are no objects".into()) };
        for (k, v) in b {
            let Some(at) = m.iter().position(|(x, _)| *x == k) else {
                m.push((k, v));
                continue;
            };
            let old = m[at].1.clone();
            if old == v || SAYS_NOTHING.contains(&k.as_str()) {
                continue;
            }
            m[at].1 = match (k.as_str(), old, v) {
                ("properties", Json::Map(mut p), Json::Map(q)) => {
                    for (n, s) in q {
                        match p.iter().position(|(x, _)| *x == n) {
                            Some(i) => p[i].1 = self.both(&p[i].1, &s)?,
                            None => p.push((n, s)),
                        }
                    }
                    Json::Map(p)
                }
                ("required", Json::List(mut p), Json::List(q)) => {
                    q.into_iter().for_each(|x| if !p.contains(&x) { p.push(x) });
                    Json::List(p)
                }
                ("minimum" | "exclusiveMinimum" | "minLength" | "minItems", x, y) => if num(Some(&x)) >= num(Some(&y)) { x } else { y },
                ("maximum" | "exclusiveMaximum" | "maxLength" | "maxItems", x, y) => if num(Some(&x)) <= num(Some(&y)) { x } else { y },
                ("type", x, y) => {
                    let (p, q) = (types_in(&x), types_in(&y));
                    let t: Vec<Json> = p.iter().filter(|t| q.contains(t) || (*t == "integer" && q.iter().any(|t| t == "number"))).map(|t| Json::Leaf(t.as_str().into())).collect();
                    if t.is_empty() {
                        return Err("schema: allOf of two types".into());
                    }
                    Json::List(t)
                }
                ("enum", Json::List(p), Json::List(q)) => Json::List(p.into_iter().filter(|x| q.contains(x)).collect()),
                (k, ..) => return Err(format!("schema: two different `{k}` in allOf")),
            };
        }
        Ok(Json::Map(m))
    }

    fn strings(&mut self, s: &Json) -> Out<String> {
        only(s, &["type", "minLength", "maxLength", "pattern", "format", "contentEncoding", "contentMediaType"])?;
        let (lo, hi) = (count(s, "minLength")?, count(s, "maxLength")?);
        if let Some(p) = s.get("pattern").and_then(Json::str) {
            if lo.is_some() || hi.is_some() {
                return Err("schema: `pattern` beside a length is not supported".into());
            }
            let body = Regex::new(p, Text::Json, true)?.grammar(self.book)?;
            return Ok(self.book.fresh(format!("\"\\\"\" {body} \"\\\"\"")));
        }
        if let Some(f) = s.get("format").and_then(Json::str) {
            let date = "[0-9]{4} \"-\" (\"0\" [1-9] | \"1\" [0-2]) \"-\" (\"0\" [1-9] | [12] [0-9] | \"3\" [01])";
            let time = "([01] [0-9] | \"2\" [0-3]) \":\" [0-5] [0-9] \":\" [0-5] [0-9] (\".\" [0-9]{1,9})? (\"Z\" | [-+] ([01] [0-9] | \"2\" [0-3]) \":\" [0-5] [0-9])";
            let byte = "(\"25\" [0-5] | \"2\" [0-4] [0-9] | \"1\" [0-9] [0-9] | [1-9] [0-9] | [0-9])";
            let body = match f {
                "date" => Some(date.to_owned()),
                "time" => Some(time.to_owned()),
                "date-time" => Some(format!("{date} \"T\" {time}")),
                "uuid" => Some("[0-9a-f]{8} \"-\" [0-9a-f]{4} \"-\" [0-9a-f]{4} \"-\" [0-9a-f]{4} \"-\" [0-9a-f]{12}".to_owned()),
                "ipv4" => Some(format!("{byte} (\".\" {byte}){{3}}")),
                "email" => Some("[a-zA-Z0-9._%+-]{1,64} \"@\" [a-zA-Z0-9-]{1,63} (\".\" [a-zA-Z0-9-]{1,63}){1,8}".to_owned()),
                // (JSON Schema's `format` is a note where nobody checks it)
                _ => None,
            };
            if let Some(b) = body.filter(|_| lo.is_none() && hi.is_none()) {
                return Ok(self.book.fresh(format!("\"\\\"\" {b} \"\\\"\"")));
            }
        }
        Ok(match (lo, hi) {
            (None, None) => self.book.string(),
            (lo, hi) => self.book.fresh(format!("\"\\\"\" char{} \"\\\"\"", times(lo.unwrap_or(0), hi)?)),
        })
    }

    fn numbers(&mut self, s: &Json, whole: bool) -> Out<String> {
        only(s, &["type", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "format"])?;
        let (mut lo, mut hi) = (num(s.get("minimum")), num(s.get("maximum")));
        let (elo, ehi) = (num(s.get("exclusiveMinimum")), num(s.get("exclusiveMaximum")));
        if lo.is_none() && hi.is_none() && elo.is_none() && ehi.is_none() {
            return Ok(if whole { self.book.integer() } else { self.book.number() });
        }
        if whole {
            if let Some(x) = elo { lo = Some(lo.unwrap_or(f64::MIN).max(x.floor() + 1.0)); }
            if let Some(x) = ehi { hi = Some(hi.unwrap_or(f64::MAX).min(x.ceil() - 1.0)); }
            let (a, b) = (lo.map(|x| x.ceil()), hi.map(|x| x.floor()));
            if [a, b].into_iter().flatten().any(|x| x.abs() > 1e18) {
                return Err("schema: a bound beyond 10^18".into());
            }
            let r = whole_between(a.map(|x| x as i64), b.map(|x| x as i64))?;
            return Ok(self.book.fresh(r));
        }
        // numbers between two whole ones: the whole part with any fraction, the ends themselves without
        let ends = [lo.or(elo), hi.or(ehi)];
        if ends.iter().flatten().any(|x| x.fract() != 0.0 || x.abs() > 1e15) {
            return Err("schema: a bound of a `number` has to be a whole number".into());
        }
        let (a, b) = (ends[0].map(|x| x as i64), ends[1].map(|x| x as i64));
        if let (Some(a), Some(b)) = (a, b) {
            if a > b || (a == b && (elo.is_some() || ehi.is_some())) {
                return Err("schema: no number is between the bounds".into());
            }
        }
        let frac = "(\".\" [0-9]{1,20})?";
        let mut all = Vec::new();
        // 0 and up: n .. n + 1 with its fraction; below: mirrored
        let from = a.unwrap_or(i64::MIN / 4);
        let to = b.unwrap_or(i64::MAX / 4);
        if to > 0 {
            all.push(format!("({}) {frac}", whole_between(Some(from.max(0)), b.map(|b| b - 1))?));
        }
        if from < 0 {
            all.push(format!("\"-\" ({}) {frac}", whole_between(Some((-to).max(0)), a.map(|a| -a - 1))?));
        }
        for (x, open) in [(b, ehi.is_some()), (a.filter(|a| *a < 0), elo.is_some())] {
            if let (Some(x), false) = (x, open) {
                all.push(format!("{} (\".\" \"0\"{{1,20}})?", lit(&x.to_string())));
            }
        }
        if elo.is_some() && from >= 0 || ehi.is_some() && to <= 0 {
            return Err("schema: an exclusive bound of a `number` is only supported on the far side of 0".into());
        }
        Ok(self.book.fresh(all.join(" | ")))
    }

    fn arrays(&mut self, s: &Json) -> Out<String> {
        only(s, &["type", "items", "prefixItems", "minItems", "maxItems", "additionalItems"])?;
        let (lo, hi) = (count(s, "minItems")?.unwrap_or(0), count(s, "maxItems")?);
        let first: Vec<Json> = match (s.get("prefixItems"), s.get("items")) {
            (Some(Json::List(l)), _) | (None, Some(Json::List(l))) => l.clone(),
            _ => Vec::new(),
        };
        let rest = match s.get(if matches!(s.get("items"), Some(Json::List(_))) { "additionalItems" } else { "items" }) {
            Some(Json::Leaf(Value::Bool(false))) => None,
            Some(i) => Some(self.of(i)?),
            None if first.is_empty() => Some(self.book.any()),
            // (a tuple: as many as it names)
            None => None,
        };
        if hi.is_some_and(|h| h < lo) {
            return Err("schema: maxItems below minItems".into());
        }
        let sep = "ws \",\" ws";
        // from the end: what may come behind item i
        let k = first.len();
        let most = hi.unwrap_or(usize::MAX);
        let mut tail = match &rest {
            Some(r) if most > k => {
                let need = lo.saturating_sub(k);
                let more = hi.map(|h| h - k);
                if k > 0 {
                    format!("({sep} {r}){}", times(need, more)?)
                } else {
                    // the first without a comma
                    let t = format!("{r} ({sep} {r}){}", times(need.saturating_sub(1), more.map(|m| m - 1))?);
                    if need == 0 { format!("({t})?") } else { t }
                }
            }
            _ if lo > k => return Err("schema: minItems beyond the items there are".into()),
            _ => String::new(),
        };
        for (i, f) in first.iter().enumerate().rev() {
            if i >= most {
                tail = String::new();
                continue;
            }
            let f = self.of(f)?;
            let t = format!("{}{f} {tail}", if i > 0 { format!("{sep} ") } else { String::new() });
            tail = if lo > i { t } else { format!("({t})?") };
        }
        Ok(self.book.fresh(format!("\"[\" ws {tail} ws \"]\"")))
    }

    fn objects(&mut self, s: &Json) -> Out<String> {
        only(s, &["type", "properties", "required", "additionalProperties", "propertyOrdering", "minProperties", "maxProperties"])?;
        let props: &[(String, Json)] = match s.get("properties") {
            Some(Json::Map(m)) => m,
            _ => &[],
        };
        let mut need: Vec<&str> = match s.get("required") {
            Some(Json::List(l)) => l.iter().filter_map(Json::str).collect(),
            _ => Vec::new(),
        };
        let extra = match s.get("additionalProperties") {
            Some(Json::Leaf(Value::Bool(yes))) => yes.then(|| self.book.any()),
            Some(v) => Some(self.of(v)?),
            None => props.is_empty().then(|| self.book.any()),
        };
        let (lo, hi) = (count(s, "minProperties")?, count(s, "maxProperties")?);
        if (lo.is_some() || hi.is_some()) && !(props.is_empty() && need.is_empty()) {
            return Err("schema: `minProperties`, `maxProperties` beside named properties are not supported".into());
        }
        let mut fields: Vec<(String, String, bool)> = Vec::new();
        for (k, v) in props {
            let r = self.of(v)?;
            let must = need.iter().any(|n| n == k);
            fields.push((k.clone(), r, must));
        }
        need.retain(|n| !props.iter().any(|(k, _)| k == n));
        for k in need {
            // (required, and nothing said of it)
            let Some(r) = extra.clone() else { return Err(format!("schema: `{k}` is required, but no property")) };
            fields.push((k.to_owned(), r, true));
        }
        let string = self.book.string();
        let more = extra.map(|r| format!("{string} ws \":\" ws {r}"));
        if fields.is_empty() {
            let Some(m) = more else { return Ok("\"{\" ws \"}\"".to_owned()) };
            let (lo, hi) = (lo.unwrap_or(0), hi);
            if hi == Some(0) {
                return Ok("\"{\" ws \"}\"".to_owned());
            }
            let t = format!("{m} (ws \",\" ws {m}){}", times(lo.saturating_sub(1), hi.map(|h| h - 1))?);
            return Ok(self.book.fresh(format!("\"{{\" ws {} ws \"}}\"", if lo == 0 { format!("({t})?") } else { t })));
        }
        // from the last field back: what comes behind it with a comma in front, and what if nothing has come before it. Each a rule, so the text grows with the fields, not with their choices
        let (mut then, mut alone) = match &more {
            Some(m) => (format!("(ws \",\" ws {m})*"), format!("({m} (ws \",\" ws {m})*)?")),
            None => (String::new(), String::new()),
        };
        for (k, r, must) in fields.iter().rev() {
            let one = format!("{} ws \":\" ws {r}", lit(&crate::tools::quoted(k)));
            // (an empty alternative stands first: behind the last `|` a grammar goes on in the next line)
            let or = |x: String, y: &str| if y.is_empty() { format!("| {x}") } else { format!("{x} | {y}") };
            let (t, a) = (format!("ws \",\" ws {one} {then}"), format!("{one} {then}"));
            let (t, a) = if *must { (t, a) } else { (or(t, &then), or(a, &alone)) };
            then = self.book.fresh(t);
            alone = self.book.fresh(a);
        }
        Ok(self.book.fresh(format!("\"{{\" ws {alone} ws \"}}\"")))
    }
}

fn types_in(v: &Json) -> Vec<String> {
    match v {
        Json::List(l) => l.iter().filter_map(Json::str).map(str::to_owned).collect(),
        v => v.str().map(str::to_owned).into_iter().collect(),
    }
}

fn types(s: &Json) -> Vec<String> {
    s.get("type").map(types_in).unwrap_or_default()
}

fn is(v: &Json, t: &str) -> bool {
    match v {
        Json::List(_) => t == "array",
        Json::Map(_) => t == "object",
        Json::Leaf(v) => match t {
            "null" => v.is_null(),
            "boolean" => v.is_boolean(),
            "string" => v.is_string(),
            "number" => v.is_number(),
            "integer" => v.as_f64().is_some_and(|x| x.fract() == 0.0),
            _ => false,
        },
    }
}

/// `{lo,hi}`, short where there is a sign for it.
fn times(lo: usize, hi: Option<usize>) -> Out<String> {
    Ok(match (lo, hi) {
        (0, None) => "*".into(),
        (1, None) => "+".into(),
        (0, Some(1)) => "?".into(),
        (lo, None) => format!("{{{lo},}}"),
        (lo, Some(hi)) if hi < lo => return Err("an upper bound below the lower one".into()),
        (lo, Some(hi)) => format!("{{{lo},{hi}}}"),
    })
}

/// Whole numbers from a to b (none: no end), as alternatives.
fn whole_between(a: Option<i64>, b: Option<i64>) -> Out<String> {
    if let (Some(a), Some(b)) = (a, b) {
        if a > b {
            return Err("schema: no number is between the bounds".into());
        }
    }
    let mut all = Vec::new();
    if a.is_none_or(|a| a < 0) {
        // -hi .. -lo
        let hi = a.map(|a| a.unsigned_abs());
        let lo = b.filter(|b| *b < 0).map_or(1, |b| b.unsigned_abs());
        all.push(format!("\"-\" ({})", digits(lo, hi).join(" | ")));
    }
    if b.is_none_or(|b| b >= 0) {
        all.extend(digits(a.unwrap_or(0).max(0) as u64, b.map(|b| b as u64)));
    }
    Ok(all.join(" | "))
}

/// Numbers from a to b without a sign.
fn digits(a: u64, b: Option<u64>) -> Vec<String> {
    let mut all = Vec::new();
    let len = |x: u64| x.to_string().len();
    let class = |x: u8, y: u8| if x == y { format!("\"{}\"", x as char) } else { format!("[{}-{}]", x as char, y as char) };
    // x and y have as many digits
    fn same(x: &[u8], y: &[u8], class: &dyn Fn(u8, u8) -> String, out: &mut Vec<String>, before: &str) {
        let Some(i) = (0..x.len()).find(|i| x[*i] != y[*i]) else {
            out.push(format!("{before}\"{}\"", String::from_utf8_lossy(x)));
            return;
        };
        let head = if i > 0 { format!("{before}\"{}\" ", String::from_utf8_lossy(&x[..i])) } else { before.to_owned() };
        let left = x.len() - i - 1;
        let any = |n: usize| if n == 0 { String::new() } else { format!(" [0-9]{{{n}}}") };
        let (mut f, mut t) = (x[i], y[i]);
        if x[i + 1..].iter().any(|c| *c != b'0') {
            let nines = vec![b'9'; left];
            same(&x[i + 1..], &nines, class, out, &format!("{head}\"{}\" ", f as char));
            f += 1;
        }
        let last = y[i + 1..].iter().any(|c| *c != b'9');
        if last {
            t -= 1;
        }
        if f <= t {
            out.push(format!("{head}{}{}", class(f, t), any(left)));
        }
        if last {
            let zeros = vec![b'0'; left];
            same(&zeros, &y[i + 1..], class, out, &format!("{head}\"{}\" ", y[i] as char));
        }
    }
    let end = b.map_or(len(a), len);
    for n in len(a)..=end {
        let lo = if n == len(a) { a } else { 10u64.pow(n as u32 - 1) };
        let hi = match b {
            Some(b) if n == end => b,
            _ => 10u64.checked_pow(n as u32).map_or(u64::MAX, |x| x - 1),
        };
        same(lo.to_string().as_bytes(), hi.to_string().as_bytes(), &class, &mut all, "");
    }
    if b.is_none() {
        let n = len(a);
        if n < 19 {
            all.push(format!("[1-9] [0-9]{{{n},18}}"));
        }
    }
    all
}

// ------------------------------------------------------------------ regular expressions

/// Where the text an expression is for stands.
#[derive(Clone, Copy, PartialEq)]
enum Text {
    /// as it is
    Plain,
    /// inside a JSON string: some letters only behind a backslash
    Json,
}

/// An expression read: letters, classes, groups, `|`, `* + ? {m,n}` (greedy or not: which text fits is the same), `^` and `$` at the ends of an alternative.
struct Regex {
    text: Text,
    /// found anywhere in the text (a schema's `pattern`), not the whole of it
    anywhere: bool,
    c: Vec<char>,
    p: usize,
}

type Range = (u32, u32);

fn normal(mut v: Vec<Range>, no: bool) -> Vec<Range> {
    v.sort_unstable();
    let mut m: Vec<Range> = Vec::new();
    for (a, b) in v {
        match m.last_mut() {
            Some(l) if a <= l.1 + 1 => l.1 = l.1.max(b),
            _ => m.push((a, b)),
        }
    }
    if !no {
        return m;
    }
    let mut o = Vec::new();
    let mut at = 0;
    for (a, b) in m {
        if a > at {
            o.push((at, a - 1));
        }
        at = b + 1;
    }
    if at <= 0x10ffff {
        o.push((at, 0x10ffff));
    }
    o
}

impl Regex {
    fn new(s: &str, text: Text, anywhere: bool) -> Out<Self> {
        Ok(Self { text, anywhere, c: s.chars().collect(), p: 0 })
    }

    fn bad<T>(&self, what: &str) -> Out<T> {
        Err(format!("regex, letter {}: {what}", self.p + 1))
    }

    fn grammar(mut self, book: &mut Book) -> Out<String> {
        let r = self.alternatives(book, 0)?;
        if self.p < self.c.len() {
            return self.bad("a bracket that nothing opened");
        }
        Ok(r)
    }

    fn alternatives(&mut self, book: &mut Book, depth: usize) -> Out<String> {
        if depth > 100 {
            return self.bad("too many brackets inside each other");
        }
        let any = self.class(&[(0, 0x10ffff)]);
        let mut all = Vec::new();
        loop {
            let open = !self.eat('^');
            let mut parts = Vec::new();
            let mut closed = false;
            while let Some(c) = self.peek() {
                match c {
                    '|' | ')' => break,
                    '$' => {
                        self.p += 1;
                        closed = true;
                        if !matches!(self.peek(), None | Some('|') | Some(')')) {
                            return self.bad("$ inside the text");
                        }
                    }
                    _ => parts.push(self.piece(book, depth)?),
                }
            }
            let mut t = parts.join(" ");
            if self.anywhere && depth == 0 {
                if open {
                    t = format!("{any}* {t}");
                }
                if !closed {
                    t = format!("{t} {any}*");
                }
            }
            all.push(t);
            if !self.eat('|') {
                break;
            }
        }
        Ok(if all.len() == 1 { all.remove(0) } else { format!("({})", all.join(" | ")) })
    }

    fn peek(&self) -> Option<char> {
        self.c.get(self.p).copied()
    }

    fn eat(&mut self, c: char) -> bool {
        let yes = self.peek() == Some(c);
        self.p += usize::from(yes);
        yes
    }

    fn piece(&mut self, book: &mut Book, depth: usize) -> Out<String> {
        let c = self.c[self.p];
        self.p += 1;
        let one = match c {
            '(' => {
                if self.eat('?') {
                    match self.peek() {
                        Some(':') => self.p += 1,
                        Some('P') | Some('<') if self.c.get(self.p + 1).is_some_and(|c| !matches!(c, '=' | '!')) => {
                            while self.peek().is_some_and(|c| c != '>') {
                                self.p += 1;
                            }
                            self.p += 1;
                        }
                        _ => return self.bad("looking ahead or back is not supported"),
                    }
                }
                let r = self.alternatives(book, depth + 1)?;
                if !self.eat(')') {
                    return self.bad("a bracket without its end");
                }
                format!("({r})")
            }
            '[' => {
                let r = self.set()?;
                self.class(&r)
            }
            '.' => self.class(&normal(vec![(10, 10), (13, 13)], true)),
            '\\' => {
                let r = self.escape()?;
                self.class(&r)
            }
            '*' | '+' | '?' => return self.bad("nothing stands in front of a repeat"),
            '^' => return self.bad("^ inside the text"),
            c => self.class(&[(c as u32, c as u32)]),
        };
        let (lo, hi) = match self.peek() {
            Some('*') => (0, None),
            Some('+') => (1, None),
            Some('?') => (0, Some(1)),
            Some('{') if self.c.get(self.p + 1).is_some_and(|c| c.is_ascii_digit() || *c == ',') => {
                let end = self.c[self.p..].iter().position(|c| *c == '}').ok_or("regex: { without }")? + self.p;
                let t: String = self.c[self.p + 1..end].iter().collect();
                let n = |s: &str| s.trim().parse::<usize>().ok().filter(|n| *n <= 4096);
                let r = match t.split_once(',') {
                    None => n(&t).map(|n| (n, Some(n))),
                    Some((a, "")) => n(a).map(|a| (a, None)),
                    Some(("", b)) => n(b).map(|b| (0, Some(b))),
                    Some((a, b)) => n(a).zip(n(b)).map(|(a, b)| (a, Some(b))),
                };
                self.p = end;
                r.ok_or("regex: {m,n} of numbers up to 4096 is wanted")?
            }
            _ => return Ok(one),
        };
        self.p += 1;
        // (lazy or possessive)
        let _ = self.eat('?') || self.eat('+');
        Ok(format!("{one}{}", times(lo, hi)?))
    }

    /// What a backslash means: a class of letters, or one.
    fn escape(&mut self) -> Out<Vec<Range>> {
        let Some(c) = self.peek() else { return self.bad("ends behind a backslash") };
        self.p += 1;
        let digit = vec![(48, 57)];
        let word = vec![(48, 57), (65, 90), (95, 95), (97, 122)];
        let space = vec![(9, 13), (32, 32)];
        let hex = |me: &mut Self, n: usize| -> Out<Vec<Range>> {
            let t: String = me.c[me.p..].iter().take(n).collect();
            let v = u32::from_str_radix(&t, 16).ok().filter(|_| t.len() == n).ok_or_else(|| format!("regex: {n} hexadecimal digits are wanted"))?;
            me.p += n;
            Ok(vec![(v, v)])
        };
        Ok(match c {
            'd' => digit,
            'D' => normal(digit, true),
            'w' => word,
            'W' => normal(word, true),
            's' => space,
            'S' => normal(space, true),
            'n' => vec![(10, 10)],
            'r' => vec![(13, 13)],
            't' => vec![(9, 9)],
            'f' => vec![(12, 12)],
            'v' => vec![(11, 11)],
            '0' => vec![(0, 0)],
            'x' => hex(self, 2)?,
            'u' => hex(self, 4)?,
            c if c.is_ascii_alphanumeric() => return self.bad(&format!("\\{c} is not supported")),
            c => vec![(c as u32, c as u32)],
        })
    }

    fn set(&mut self) -> Out<Vec<Range>> {
        let no = self.eat('^');
        let mut v = Vec::new();
        let mut first = true;
        loop {
            let Some(c) = self.peek() else { return self.bad("[ without ]") };
            self.p += 1;
            if c == ']' && !first {
                break;
            }
            first = false;
            let a = if c == '\\' { self.escape()? } else { vec![(c as u32, c as u32)] };
            let range = self.peek() == Some('-') && self.c.get(self.p + 1).is_some_and(|c| *c != ']');
            if !range || a.len() != 1 || a[0].0 != a[0].1 {
                v.extend(a);
                continue;
            }
            self.p += 1;
            let c = self.c[self.p];
            self.p += 1;
            let b = if c == '\\' { self.escape()? } else { vec![(c as u32, c as u32)] };
            if b.len() != 1 || b[0].0 < a[0].0 {
                return self.bad("a range that runs backwards");
            }
            v.push((a[0].0, b[0].1));
        }
        Ok(normal(v, no))
    }

    /// Letters as the grammar's class, those a JSON string cannot have as they are behind their backslash.
    fn class(&self, r: &[Range]) -> String {
        let show = |r: &[Range]| {
            let mut o = String::from("[");
            for (a, b) in r {
                o += &point(*a);
                if b > a {
                    o.push('-');
                    o += &point(*b);
                }
            }
            o + "]"
        };
        if self.text == Text::Plain {
            return show(r);
        }
        let has = |c: u32| r.iter().any(|(a, b)| *a <= c && c <= *b);
        let mut cut: Vec<Range> = vec![(0, 0x1f), (0x22, 0x22), (0x5c, 0x5c), (0x7f, 0x7f)];
        cut.extend(normal(r.to_vec(), true));
        let plain = normal(cut, true);
        let mut all = Vec::new();
        if !plain.is_empty() {
            all.push(show(&plain));
        }
        let mut esc = String::new();
        for (c, e) in [(0x22, "\\\""), (0x5c, "\\\\"), (8, "b"), (12, "f"), (10, "n"), (13, "r"), (9, "t")] {
            if has(c) {
                esc += e;
            }
        }
        if !esc.is_empty() {
            all.push(format!("\"\\\\\" [{esc}]"));
        }
        if all.is_empty() { "[^\\x00-\\U0010ffff]".into() } else if all.len() == 1 && !plain.is_empty() { all.remove(0) } else { format!("({})", all.join(" | ")) }
    }
}

// ------------------------------------------------------------------ what a request may ask for

/// A grammar's text for a model that opens its thinking itself: what stands between the two tokens is free, and the answer has the shape whether it thinks first or not.
pub fn behind_thinking(text: &str, open: u32, close: u32) -> String {
    format!("root ::= (<[{open}]> [^\\x00]* <[{close}]>)? shaped-answer\n{}", under(text))
}

/// A grammar's text whose `root` is called `shaped-answer`, to stand in another one.
fn under(text: &str) -> String {
    renamed(text, |w| if w == "root" { "shaped-answer".into() } else { w.into() })
}

/// A grammar's text with other names for its rules.
fn renamed(text: &str, name: impl Fn(&str) -> String) -> String {
    let mut o = String::new();
    let (mut c, mut word) = (text.chars().peekable(), String::new());
    let end = |w: &mut String, o: &mut String| {
        if !w.is_empty() {
            o.push_str(&name(w));
        }
        w.clear();
    };
    while let Some(x) = c.next() {
        if x.is_ascii_alphanumeric() || x == '-' || x == '_' {
            word.push(x);
            continue;
        }
        end(&mut word, &mut o);
        o.push(x);
        // (texts, classes, numbers of times and remarks as they are)
        let until = match x {
            '"' => '"',
            '[' => ']',
            '{' => '}',
            '#' => '\n',
            _ => continue,
        };
        while let Some(y) = c.next() {
            o.push(y);
            if y == '\\' && until != '\n' {
                o.extend(c.next());
            } else if y == until {
                break;
            }
        }
    }
    end(&mut word, &mut o);
    o
}

/// Behind its thinking a model begins with line breaks (`lead`).
fn led(lead: bool, r: &str) -> String {
    if lead { format!("\"\\n\"{{0,2}} ({r})") } else { r.to_owned() }
}

/// JSON of a schema.
pub fn schema(s: &Json, lead: bool) -> Out<String> {
    let mut book = Book::default();
    let r = book.schema(s, s)?;
    Ok(book.text(&led(lead, &format!("ws {r} ws"))))
}

/// Any JSON object.
pub fn object(lead: bool) -> String {
    let mut book = Book::default();
    book.any();
    book.text(&led(lead, "ws object ws"))
}

/// A text a regular expression fits as a whole.
pub fn regex(p: &str, lead: bool) -> Out<String> {
    let mut book = Book::default();
    let r = Regex::new(p, Text::Plain, false)?.grammar(&mut book)?;
    Ok(book.text(&led(lead, &r)))
}

/// One of these.
pub fn choice(of: &[String], lead: bool) -> Out<String> {
    if of.is_empty() {
        return Err("choice: an empty list".into());
    }
    Ok(format!("root ::= {}\n", led(lead, &of.iter().map(|s| lit(s)).collect::<Vec<_>>().join(" | "))))
}

/// Any text without `end` in it, as a rule's name.
fn without(book: &mut Book, end: &str) -> String {
    // the places in `end` a text can have got to, as Knuth, Morris and Pratt go through it
    let c: Vec<char> = end.chars().collect();
    let name = |i: usize| format!("text-{i}");
    let to = |i: usize, x: char| -> usize {
        // the longest beginning of `end` that c[..i] + x ends with
        let mut t: Vec<char> = c[..i].to_vec();
        t.push(x);
        (0..=t.len().min(c.len())).rev().find(|k| t[t.len() - k..] == c[..*k]).unwrap_or(0)
    };
    let mut set: Vec<char> = c.clone();
    set.sort_unstable();
    set.dedup();
    let none: String = set.iter().map(|x| point(*x as u32)).collect();
    for i in 0..c.len() {
        let mut alt = vec![String::new(), format!("[^{none}] {}", name(0))];
        for x in &set {
            let k = to(i, *x);
            if k < c.len() {
                alt.push(format!("[{}] {}", point(*x as u32), name(k)));
            }
        }
        book.rule(&name(i), alt.join(" | "));
    }
    name(0)
}

/// How a reply with calls goes.
#[derive(Clone, Debug, PartialEq)]
pub enum Must {
    /// one of the functions is called, or this one
    Call(Option<String>),
    /// the model may call; where it does, the call fits the function's schema
    Fit,
}

/// How a call is written around its parameters, for a grammar.
struct Tags {
    /// the end of a value, and what a text among the values cannot have in it
    end: &'static str,
    /// any parameter of a function that says nothing of them
    any: &'static str,
    key: fn(&str) -> String,
}

const QWEN: Tags = Tags { end: "\n</parameter>\n", any: "\"<parameter=\" [^>\\n]{1,200} \">\\n\"", key: |k| format!("<parameter={k}>\n") };
const ATEM: Tags = Tags { end: "</atem:parameter>\n", any: "\"<atem:parameter name=\\\"\" [^\"<>\\n]{1,200} \"\\\">\"", key: |k| format!("<atem:parameter name=\"{}\">", escaped(k)) };

/// A function's parameters one after the other, each value as its schema has it: text as it is, JSON else. `loose`: their form alone.
fn parameters(book: &mut Book, t: &Tool, tags: &Tags, loose: bool) -> Out<String> {
    if loose {
        let v = without(book, tags.end);
        return Ok(format!("({} {v} {})*", tags.any, lit(tags.end)));
    }
    fields(book, &t.schema(), tags).map_err(|e| format!("{}, {e}", t.name))
}

/// The properties of a schema as parameters in tags.
fn fields(book: &mut Book, root: &Json, tags: &Tags) -> Out<String> {
    let (mut fields, mut p) = (String::new(), root.clone());
    book.refs.clear();
    if let Some(r) = p.get("$ref").and_then(Json::str).map(str::to_owned) {
        p = Schema { book, root, depth: 0 }.find(&r)?;
    }
    let need: Vec<String> = match p.get("required") {
        Some(Json::List(l)) => l.iter().filter_map(Json::str).map(str::to_owned).collect(),
        _ => Vec::new(),
    };
    if let Some(Json::Map(m)) = p.get("properties") {
        for (k, v) in m {
            let r = value(book, root, v, tags.end).map_err(|e| format!("{k}: {e}"))?;
            let f = format!("{} {r} {}", lit(&(tags.key)(k)), lit(tags.end));
            let _ = if need.contains(k) { write!(fields, "{f} ") } else { write!(fields, "({f})? ") };
        }
    }
    Ok(fields)
}

/// None of the functions is the one that has to be called.
fn nobody(must: &Must) -> String {
    match must {
        Must::Call(Some(n)) => format!("tool_choice: there is no function {n}"),
        _ => "tool_choice: no functions to call".into(),
    }
}

/// The tokens between the messages of a reply that is written in such (atem.rs): what begins one, what stands behind its head, what ends it with another to come.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Marks {
    pub start: u32,
    pub message: u32,
    pub end: u32,
}

/// What a reply in messages may be besides its thinking.
pub enum Reply<'a> {
    /// a call, or several
    Calls(&'a Must),
    /// an answer of this form (a grammar's text, its `root` the whole)
    Form(&'a str),
    /// a call, or an answer of this schema
    Either(&'a Json),
}

/// A reply in messages: it may think first, then come the calls (each parameter as [`parameters`] has it) or the answer. `opened`: the text begins behind the end of a thinking the prompt
/// has begun. With [`Must::Fit`] the model says and calls what it likes; what it calls fits.
pub fn messages(m: Marks, opened: bool, tools: &[Tool], what: &Reply, many: bool) -> Out<String> {
    let Marks { start, message, end } = m;
    let next = format!("<[{end}]> <[{start}]> \"assistant\"");
    let head = if opened { format!("<[{start}]> \"assistant\" korat-thinking*") } else { "korat-thinking*".to_owned() };
    let thinking = format!("korat-thinking ::= \" to=self\" <[{message}]> korat-text {next}\nkorat-text ::= [^\\x00]*\n");
    if let Reply::Form(text) = what {
        return Ok(format!("root ::= {head} \" to=user\" <[{message}]> shaped-answer\n{thinking}{}", under(text)));
    }
    let any = Must::Call(None);
    let must = if let Reply::Calls(m) = what { m } else { &any };
    let mut book = Book::default();
    let mut one = Vec::new();
    for t in tools.iter().filter(|t| !matches!(must, Must::Call(Some(n)) if *n != t.name)) {
        let of = parameters(&mut book, t, &ATEM, *must == Must::Fit && !t.strict)?;
        // (a name in a head has no line of its own; in a tag it is escaped)
        let whom = lit(&format!(" to={}", t.name.replace(['\r', '\n'], " ")));
        let open = lit(&format!("<atem:function_calls>\n<atem:invoke name=\"{}\">\n", escaped(&t.name)));
        one.push(book.fresh(format!("{whom} <[{message}]> {open} {of} \"</atem:invoke>\\n</atem:function_calls>\"")));
    }
    if one.is_empty() {
        return Err(nobody(must));
    }
    let call = format!("({})", one.join(" | "));
    let calls = if many { format!("{call} ({next} {call})*") } else { call.clone() };
    let root = match what {
        // (it may talk while it works, and answer in the end)
        Reply::Calls(Must::Fit) => format!("{head} ((\" to=commentary\" <[{message}]> korat-text | {call}) {next} korat-thinking*)* ({call} | \" to=user\" <[{message}]> korat-text)"),
        Reply::Either(s) => {
            let r = book.schema(s, s)?;
            format!("{head} ({calls} | \" to=user\" <[{message}]> ws {r} ws)")
        }
        _ => format!("{head} {calls}"),
    };
    Ok(book.text(&root) + &thinking)
}

/// How a model writes its calls, of the ways there are a grammar for (replies.rs `Style`; Muse Glimmer's: [`messages`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Way {
    /// `<tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n</function>\n</tool_call>`: Qwen3.5 to Qwen4, Qwen3-Coder-Next. A value is as its schema has it: text as it is, JSON else
    Tags,
    /// `<tool_call>\n{"name": "NAME", "arguments": {..}}\n</tool_call>`: Qwen3-Next
    Hermes,
    /// `[TOOL_CALLS]NAME[ARGS]{..}`: NemoChonk; the numbers of the two tokens
    Names { calls: u32, args: u32 },
}

/// The calls of a model that writes them in this way. `many`: several one after the other. With [`Must::Fit`] the text begins behind the token that opens a call. `or`: a schema the reply may be of
/// instead of a call.
pub fn calls(way: Way, tools: &[Tool], must: &Must, many: bool, or: Option<&Json>) -> Out<String> {
    let mut book = Book::default();
    let mut one = Vec::new();
    for t in tools {
        if matches!(must, Must::Call(Some(n)) if *n != t.name) {
            continue;
        }
        let loose = *must == Must::Fit && !t.strict;
        let call = match way {
            Way::Tags => {
                let fields = parameters(&mut book, t, &QWEN, loose)?;
                format!("{} {fields} \"</function>\\n</tool_call>\"", lit(&format!("\n<function={}>\n", t.name)))
            }
            Way::Hermes => format!("{} {} \"}}\\n</tool_call>\"", lit(&format!("\n{{\"name\": {}, \"arguments\": ", crate::tools::quoted(&t.name))), arguments(&mut book, t, loose)?),
            Way::Names { args, .. } => format!("{} <[{args}]> {}", lit(&t.name), arguments(&mut book, t, loose)?),
        };
        one.push(book.fresh(call));
    }
    if one.is_empty() {
        return Err(nobody(must));
    }
    let one = format!("({})", one.join(" | "));
    if *must == Must::Fit {
        return Ok(book.text(&one));
    }
    let (first, next) = match way {
        Way::Names { calls, .. } => (format!("<[{calls}]>"), format!("<[{calls}]>")),
        _ => ("\"\\n\"{0,2} \"<tool_call>\"".to_owned(), "\"\\n\"? \"<tool_call>\"".to_owned()),
    };
    let more = if many { format!(" ({next} {one})*") } else { String::new() };
    let mut root = format!("{first} {one}{more}");
    if let Some(s) = or {
        let r = book.schema(s, s)?;
        root = format!("({root} | ws {r} ws)");
    }
    Ok(book.text(&root))
}

/// A call's arguments as one JSON object of the function's schema (any object, where that says nothing or `loose`).
fn arguments(book: &mut Book, t: &Tool, loose: bool) -> Out<String> {
    let p = t.schema();
    if loose || ["$ref", "properties", "anyOf", "oneOf", "allOf"].iter().all(|k| p.get(k).is_none()) {
        book.any();
        return Ok("object".into());
    }
    book.schema(&p, &p).map_err(|e| format!("{}: {e}", t.name))
}

/// A parameter's value between its tags, the second of which is `end`.
fn value(book: &mut Book, root: &Json, s: &Json, end: &str) -> Out<String> {
    let of = match s.get("$ref").and_then(Json::str) {
        Some(r) => Schema { book, root, depth: 0 }.find(r)?,
        None => s.clone(),
    };
    let t = types(&of);
    if let Some(Json::List(l)) = of.get("enum") {
        // (texts as they are)
        return Ok(format!("({})", l.iter().map(|v| lit(&v.str().map(str::to_owned).unwrap_or_else(|| v.dump()))).collect::<Vec<_>>().join(" | ")));
    }
    if let Some(v) = of.get("const") {
        return Ok(lit(&v.str().map(str::to_owned).unwrap_or_else(|| v.dump())));
    }
    if t == ["string"] || (t.is_empty() && ["anyOf", "oneOf", "allOf", "properties", "items"].iter().all(|k| of.get(k).is_none())) {
        if let Some(p) = of.get("pattern").and_then(Json::str) {
            return Regex::new(p, Text::Plain, true)?.grammar(book);
        }
        return Ok(without(book, end));
    }
    if t.iter().any(|t| t == "string") || of.get("anyOf").is_some() || of.get("oneOf").is_some() {
        let mut kinds = Vec::new();
        fn all(s: &Json, out: &mut Vec<String>) {
            out.extend(types(s));
            for k in ["anyOf", "oneOf"] {
                if let Some(Json::List(l)) = s.get(k) {
                    l.iter().for_each(|s| all(s, out));
                }
            }
        }
        all(&of, &mut kinds);
        if kinds.is_empty() || kinds.iter().any(|t| t == "string") {
            // (a text among them: any text is one)
            return Ok(without(book, end));
        }
    }
    Schema { book, root, depth: 0 }.of(s)
}

#[path = "shape_tags.rs"]
mod tags;
pub use tags::structural;

#[cfg(test)]
#[path = "shape_tests.rs"]
mod tests;
