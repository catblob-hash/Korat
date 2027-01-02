//! Free text with pieces of a given form in it: xgrammar's structural tags, as vLLM and SGLang take them (`response_format` or `structured_outputs` of the type `structural_tag`), and their first
//! form (`structures`, `triggers`). The formats known: const_string, json_schema (JSON, Qwen's and Muse Glimmer's parameters in tags), regex, grammar, any_text, token, sequence, or, optional, plus,
//! star, repeat, tag, triggered_tags, token_triggered_tags, tags_with_separator, dispatch. What cannot be kept is an error with its name.

use super::{fields, led, lit, point, Book, Json, Out, Regex, Text, ATEM, QWEN};
use serde_json::Value;

/// Token numbers by their text.
type Ids<'a> = &'a dyn Fn(&str) -> Option<u32>;

/// Any text (a control token has none).
const ANY: &str = "[^\\x00]*";

struct Tags<'a> {
    book: Book,
    ids: Ids<'a>,
    /// texts and grammars so far, for the names of their rules
    n: usize,
}

/// The grammar of a structural tag.
pub fn structural(v: &Json, lead: bool, ids: Ids) -> Out<String> {
    let mut t = Tags { book: Book::default(), ids, n: 0 };
    let r = match v.get("format") {
        Some(f) => t.of(f, None)?,
        None => t.first_form(v)?,
    };
    Ok(t.book.text(&led(lead, &r)))
}

fn text<'j>(v: &'j Json, k: &str) -> Out<&'j str> {
    v.get(k).and_then(Json::str).ok_or_else(|| format!("structural_tag: {k}: a text is wanted"))
}

fn list<'j>(v: &'j Json, k: &str) -> Out<&'j [Json]> {
    match v.get(k) {
        Some(Json::List(l)) => Ok(l),
        None => Ok(&[]),
        _ => Err(format!("structural_tag: {k}: a list is wanted")),
    }
}

fn some<'j>(v: &'j Json, k: &str) -> Out<&'j [Json]> {
    list(v, k).and_then(|l| if l.is_empty() { Err(format!("structural_tag: {k}: an empty list")) } else { Ok(l) })
}

fn texts(v: &Json, k: &str) -> Out<Vec<String>> {
    list(v, k)?.iter().map(|x| x.str().filter(|s| !s.is_empty()).map(str::to_owned).ok_or_else(|| format!("structural_tag: {k}: texts are wanted"))).collect()
}

fn yes(v: &Json, k: &str) -> bool {
    v.get(k) == Some(&Json::Leaf(Value::Bool(true)))
}

/// Fields that would be a promise broken.
fn without(v: &Json, kind: &str, no: &[&str]) -> Out<()> {
    let says = |x: &Json| !matches!(x, Json::Leaf(Value::Null)) && *x != Json::List(vec![]);
    no.iter().find(|k| v.get(k).is_some_and(says)).map_or(Ok(()), |k| Err(format!("structural_tag: {k} of {kind} is not supported")))
}

impl Tags<'_> {
    /// {"structures": [{"begin", "schema", "end"}, ..], "triggers": [..]}
    fn first_form(&mut self, v: &Json) -> Out<String> {
        if v.get("structures").is_none() {
            return Err("structural_tag: neither `format` nor `structures`".into());
        }
        let mut rules = Vec::new();
        for s in some(v, "structures")? {
            let schema = s.get("schema").cloned().unwrap_or(Json::Leaf(true.into()));
            let schema = match schema.str() {
                Some(t) => serde_json::from_str(t).map_err(|e| format!("structural_tag: the schema is not JSON: {e}"))?,
                None => schema,
            };
            let r = self.book.schema(&schema, &schema)?;
            rules.push((text(s, "begin")?.to_owned(), format!("ws {r} ws {}", lit(text(s, "end")?))));
        }
        let triggers = texts(v, "triggers")?;
        self.triggered(&triggers, rules, false, false, &[])
    }

    /// A format's piece. `end`: what a text in it ends at (a tag's).
    fn of(&mut self, v: &Json, end: Option<&[String]>) -> Out<String> {
        let kind = text(v, "type")?;
        let all = |me: &mut Self, k: &str| -> Out<Vec<String>> { some(v, k)?.iter().map(|x| me.of(x, None)).collect() };
        let one = |me: &mut Self| v.get("content").ok_or_else(|| format!("structural_tag: {kind} without its content")).and_then(|c| me.of(c, None));
        Ok(match kind {
            "const_string" => lit(text(v, "value")?),
            "json_schema" | "qwen_xml_parameter" => {
                without(v, kind, &["excludes", "max_whitespace_cnt"])?;
                let s = v.get("json_schema").ok_or("structural_tag: json_schema without a schema")?;
                // (`any_order`: the schema's own is one of them)
                match v.get("style").and_then(Json::str).unwrap_or(if kind == "json_schema" { "json" } else { "qwen_xml" }) {
                    "json" => format!("ws {} ws", self.book.schema(s, s)?),
                    "qwen_xml" => format!("\"\\n\"? {}", fields(&mut self.book, s, &QWEN)?),
                    "muse_xml" => format!("\"\\n\"? {}", fields(&mut self.book, s, &ATEM)?),
                    k => return Err(format!("structural_tag: json_schema in the style {k} is not supported (json, qwen_xml, muse_xml)")),
                }
            }
            "regex" => format!("({})", Regex::new(text(v, "pattern")?, Text::Plain, false)?.grammar(&mut self.book)?),
            "grammar" => {
                if v.get("syntax").and_then(Json::str).is_some_and(|s| s != "ebnf") {
                    return Err("structural_tag: a grammar in another syntax than ebnf is not supported".into());
                }
                self.n += 1;
                let mine = format!("g{}-", self.n);
                let given = super::renamed(text(v, "grammar")?, |w| format!("{mine}{w}"));
                self.book.given += &given;
                self.book.given.push('\n');
                format!("{mine}root")
            }
            "any_text" => {
                without(v, kind, &["max_tokens"])?;
                let mut stops = texts(v, "excludes")?;
                stops.extend(end.unwrap_or_default().iter().filter(|e| !e.is_empty()).cloned());
                match v.get("max_chars") {
                    None | Some(Json::Leaf(Value::Null)) if stops.is_empty() => ANY.into(),
                    None | Some(Json::Leaf(Value::Null)) => self.free(&stops, None, true),
                    Some(Json::Leaf(n)) if stops.is_empty() && n.as_u64().is_some_and(|n| n <= 4096) => format!("[^\\x00]{{0,{n}}}"),
                    _ => return Err("structural_tag: max_chars goes up to 4096, and not with a text that something ends".into()),
                }
            }
            "token" => self.token(v.get("token"))?,
            "sequence" => all(self, "elements")?.join(" "),
            "or" => format!("({})", all(self, "elements")?.join(" | ")),
            "optional" => format!("({})?", one(self)?),
            "plus" => format!("({})+", one(self)?),
            "star" => format!("({})*", one(self)?),
            "repeat" => {
                let n = |k: &str| if let Some(Json::Leaf(x)) = v.get(k) { x.as_i64() } else { None };
                match (n("min"), n("max")) {
                    (Some(a @ 0..=4096), Some(-1)) => format!("({}){{{a},}}", one(self)?),
                    (Some(a @ 0..=4096), Some(b @ 0..=4096)) if a <= b => format!("({}){{{a},{b}}}", one(self)?),
                    _ => return Err("structural_tag: repeat: min and max are wanted, up to 4096".into()),
                }
            }
            "tag" => {
                let (begin, rest) = self.tag(v)?;
                format!("{} {rest}", begin.map_or_else(|| self.token(v.get("begin")), |b| Ok(lit(&b)))?)
            }
            "tags_with_separator" => {
                let tags: Vec<String> = all(self, "tags")?;
                let t = self.book.fresh(tags.join(" | "));
                let more = if yes(v, "stop_after_first") { String::new() } else { format!(" ({} {t})*", lit(text(v, "separator")?)) };
                if yes(v, "at_least_one") { format!("{t}{more}") } else { format!("({t}{more})?") }
            }
            "triggered_tags" => {
                let mut rules = Vec::new();
                for t in some(v, "tags")? {
                    let (begin, rest) = self.tag(t)?;
                    rules.push((begin.ok_or("structural_tag: triggered_tags: a tag begins with a text")?, rest));
                }
                self.triggered(&texts(v, "triggers")?, rules, yes(v, "at_least_one"), yes(v, "stop_after_first"), &texts(v, "excludes")?)?
            }
            "token_triggered_tags" => {
                // (a control token is no text: nothing has to be kept out of it)
                without(v, kind, &["exclude_tokens"])?;
                let tags = all(self, "tags")?;
                let t = self.book.fresh(tags.join(" | "));
                let more = if yes(v, "stop_after_first") { String::new() } else { format!(" ({ANY} {t})* {ANY}") };
                if yes(v, "at_least_one") { format!("{ANY} {t}{more}") } else { format!("{ANY} ({t}{more})?") }
            }
            "dispatch" => {
                let mut rules = Vec::new();
                for r in some(v, "rules")? {
                    let Json::List(r) = r else { return Err("structural_tag: dispatch: pairs of a text and a format are wanted".into()) };
                    let [Json::Leaf(Value::String(p)), f] = r.as_slice() else { return Err("structural_tag: dispatch: pairs of a text and a format are wanted".into()) };
                    let f = self.of(f, None)?;
                    rules.push((p.clone(), f));
                }
                let on: Vec<String> = rules.iter().map(|r| r.0.clone()).collect();
                self.triggered(&on, rules, false, v.get("loop") == Some(&Json::Leaf(false.into())), &texts(v, "excludes")?)?
            }
            k => return Err(format!("structural_tag: the format {k} is not supported")),
        })
    }

    fn token(&self, v: Option<&Json>) -> Out<String> {
        let v = v.map(|v| v.get("token").unwrap_or(v));
        let id = match v {
            Some(Json::Leaf(Value::Number(n))) => n.as_u64().and_then(|n| u32::try_from(n).ok()),
            Some(Json::Leaf(Value::String(s))) => Some((self.ids)(s).ok_or_else(|| format!("structural_tag: this model has no token {s}"))?),
            _ => None,
        };
        id.map(|n| format!("<[{n}]>")).ok_or_else(|| "structural_tag: a token is wanted, its number or its text".into())
    }

    /// A tag: the text it begins with (None: a token), and what follows that.
    fn tag(&mut self, v: &Json) -> Out<(Option<String>, String)> {
        let begin = v.get("begin").ok_or("structural_tag: a tag without `begin`")?.str().map(str::to_owned);
        let c = v.get("content").ok_or("structural_tag: a tag without its content")?;
        let (ends, end) = match v.get("end") {
            Some(Json::Leaf(Value::String(s))) => (vec![s.clone()], lit(s)),
            Some(Json::List(_)) => {
                let l: Vec<String> = some(v, "end")?.iter().map(|s| s.str().map(str::to_owned).ok_or("structural_tag: end: texts are wanted")).collect::<Result<_, _>>()?;
                let r = format!("({})", l.iter().map(|s| lit(s)).collect::<Vec<_>>().join(" | "));
                (l, r)
            }
            e => (Vec::new(), self.token(e)?),
        };
        let c = self.of(c, Some(&ends))?;
        Ok((begin, format!("{c} {end}")))
    }

    /// Text up to one of the `triggers`, then what goes with it: (what it begins with, what follows), each behind the trigger that is its beginning.
    fn triggered(&mut self, triggers: &[String], rules: Vec<(String, String)>, need: bool, once: bool, excludes: &[String]) -> Out<String> {
        if triggers.is_empty() {
            return Err("structural_tag: no triggers".into());
        }
        let mut by = vec![Vec::new(); triggers.len()];
        for (begin, rest) in rules {
            let i = triggers.iter().position(|t| begin.starts_with(t.as_str())).ok_or_else(|| format!("structural_tag: no trigger is the beginning of {begin}"))?;
            by[i].push(if begin == triggers[i] { rest } else { format!("{} {rest}", lit(&begin[triggers[i].len()..])) });
        }
        let hits: Vec<String> = by.into_iter().map(|b| if b.is_empty() { String::new() } else { self.book.fresh(b.join(" | ")) }).collect();
        if let Some(i) = hits.iter().position(String::is_empty) {
            return Err(format!("structural_tag: no tag begins with the trigger {}", triggers[i]));
        }
        let mut stops = triggers.to_vec();
        stops.extend(excludes.iter().cloned());
        if once {
            return Ok(self.free(&stops, Some(&hits), !need));
        }
        // (behind a tag the text goes on: a rule that names itself)
        self.n += 1;
        let on = format!("on-{}", self.n);
        let hits: Vec<String> = hits.into_iter().map(|h| format!("{h} {on}")).collect();
        let r = self.free(&stops, Some(&hits), true);
        self.book.rule(&on, r);
        Ok(if need { self.free(&stops, Some(&hits), false) } else { on })
    }

    /// Text without any of `stops` in it, as a rule's name; with `then` the first of them may come, each with what follows it. `ends`: it may end before.
    fn free(&mut self, stops: &[String], then: Option<&[String]>, ends: bool) -> String {
        self.n += 1;
        // the places a text can have got to in them, as Aho and Corasick go through several at once
        let stops: Vec<Vec<char>> = stops.iter().map(|s| s.chars().collect()).collect();
        let mut places: Vec<Vec<char>> = vec![Vec::new()];
        for s in &stops {
            for k in 1..s.len() {
                if !places.iter().any(|p| p[..] == s[..k]) {
                    places.push(s[..k].to_vec());
                }
            }
        }
        let mut set: Vec<char> = stops.iter().flatten().copied().collect();
        set.sort_unstable();
        set.dedup();
        let none: String = set.iter().map(|x| point(*x as u32)).collect();
        let name = |i: usize| format!("free-{}-{i}", self.n);
        for (i, p) in places.iter().enumerate() {
            let mut alt = if ends { vec![String::new()] } else { Vec::new() };
            alt.push(format!("[^\\x00{none}] {}", name(0)));
            for x in &set {
                let t: Vec<char> = p.iter().copied().chain([*x]).collect();
                if let Some(k) = stops.iter().position(|s| t.ends_with(s)) {
                    if let Some(then) = then.and_then(|h| h.get(k)) {
                        alt.push(format!("[{}] {then}", point(*x as u32)));
                    }
                    continue;
                }
                let to = (0..=t.len()).find_map(|a| places.iter().position(|q| q[..] == t[a..])).unwrap_or(0);
                alt.push(format!("[{}] {}", point(*x as u32), name(to)));
            }
            self.book.rule(&name(i), alt.join(" | "));
        }
        name(0)
    }
}
