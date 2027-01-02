//! Requests out of the catalogue's templates: names put in, what is not there left out; conditions; paths into answers.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Map, Value};

/// A file in a filled body stands as an object with this one key (its number among the request's files).
pub const FILE: &str = "\u{1}file";

/// What the names of a template stand for. What is not there has no entry.
#[derive(Clone, Debug, Default)]
pub struct Names {
    pub vals: BTreeMap<String, Value>,
    /// The widgets' values as the node has them (conditions compare these, not the provider's words for them).
    pub plain: BTreeMap<String, String>,
}

impl Names {
    pub fn set(&mut self, name: &str, v: Value) {
        self.vals.insert(name.to_owned(), v);
    }

    /// The value of `name` or `name.path`.
    pub fn get(&self, name: &str) -> Option<Value> {
        // (a file's type and ending stand beside it: `video.mime`)
        if let Some(v) = self.vals.get(name) {
            return Some(v.clone()).filter(there);
        }
        let (root, rest) = split(name);
        let v = self.vals.get(&root)?;
        let found = match rest {
            None => Some(v.clone()),
            Some(path) => {
                let many = path.split('.').any(|p| p == "*");
                let all = at(v, &path);
                if many { (!all.is_empty()).then(|| Value::Array(all.into_iter().cloned().collect())) } else { all.first().map(|v| (*v).clone()) }
            }
        };
        found.filter(there)
    }

    /// Whether a condition holds.
    pub fn holds(&self, cond: &str) -> bool {
        if let Some(name) = cond.strip_prefix('!') {
            return !self.holds(name);
        }
        let (name, op, right) = parts(cond);
        let plain = || self.plain.get(name).cloned().or_else(|| self.get(name).map(|v| text(&v)));
        match op {
            "" => self.get(name).is_some_and(|v| v != Value::Bool(false)),
            "=" => plain().is_some_and(|v| right.split('|').any(|r| r == v)),
            "!=" => plain().is_none_or(|v| right.split('|').all(|r| r != v)),
            _ => {
                let n = match self.get(name) {
                    Some(Value::Array(a)) => a.len() as f64,
                    Some(Value::Number(n)) => n.as_f64().unwrap_or(0.0),
                    Some(Value::String(s)) if s.parse::<f64>().is_ok() => s.parse().unwrap_or(0.0),
                    Some(_) => 1.0,
                    None => 0.0,
                };
                let r: f64 = right.parse().unwrap_or(0.0);
                if op == ">" { n > r } else { n < r }
            }
        }
    }

    pub fn all_hold(&self, conds: &[String]) -> bool {
        conds.iter().all(|c| self.holds(c))
    }
}

fn there(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        _ => true,
    }
}

/// A condition's name, its operator ("": none) and what it is compared with.
fn parts(cond: &str) -> (&str, &str, &str) {
    let end = cond.find(|c: char| !(c.is_ascii_alphanumeric() || matches!(c, '_' | '.'))).unwrap_or(cond.len());
    let (name, rest) = cond.split_at(end);
    for op in ["!=", "=", ">", "<"] {
        if let Some(r) = rest.strip_prefix(op) {
            return (name, op, r);
        }
    }
    (name, "", "")
}

/// A value written out.
pub fn text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Null => String::new(),
        v => v.to_string(),
    }
}

fn name_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '\\' | '*' | '-')
}

fn name_start(c: char) -> bool {
    c.is_ascii_lowercase() || c == '_'
}

/// The name a string is when it is nothing else (`$name`).
fn whole(s: &str) -> Option<&str> {
    let n = s.strip_prefix('$')?;
    (n.starts_with(name_start) && n.chars().all(name_char)).then_some(n)
}

/// The pieces of a string: its words, and the names in braces.
fn pieces(s: &str) -> Vec<(bool, &str)> {
    let mut out = Vec::new();
    let mut rest = s;
    let mut from = 0;
    while let Some(i) = rest[from..].find('{').map(|i| i + from) {
        let inner = &rest[i + 1..];
        match inner.find('}') {
            Some(j) if inner.starts_with(name_start) && inner[..j].chars().all(name_char) => {
                out.push((false, &rest[..i]));
                out.push((true, &inner[..j]));
                rest = &inner[j + 1..];
                from = 0;
            }
            _ => from = i + 1,
        }
    }
    out.push((false, rest));
    out
}

/// A string with its names written out (None: one is not there).
pub fn write(s: &str, n: &Names) -> Option<String> {
    let mut out = String::new();
    for (name, piece) in pieces(s) {
        if name { out += &text(&n.get(piece)?) } else { out += piece }
    }
    Some(out)
}

/// A template with its names put in (None: nothing of it is there).
pub fn fill(t: &Value, n: &Names) -> Option<Value> {
    match t {
        Value::String(s) => {
            if let Some(rest) = s.strip_prefix("$$") {
                return Some(Value::String(format!("${rest}")));
            }
            match whole(s) {
                Some(name) => n.get(name),
                None => write(s, n).map(Value::String),
            }
        }
        Value::Array(list) if list.is_empty() => Some(t.clone()),
        Value::Array(list) => {
            let mut out = Vec::new();
            for x in list {
                match x.as_object().filter(|o| o.contains_key("$each")) {
                    Some(o) => out.extend(each(o, n)),
                    None => out.extend(fill(x, n)),
                }
            }
            (!out.is_empty()).then_some(Value::Array(out))
        }
        Value::Object(o) if o.is_empty() => Some(t.clone()),
        Value::Object(o) => {
            if let Some(Value::Array(list)) = o.get("$first") {
                return list.iter().find_map(|x| fill(x, n));
            }
            if o.contains_key("$each") {
                let v = each(o, n);
                return (!v.is_empty()).then_some(Value::Array(v));
            }
            if let Some(c) = o.get("$if") {
                let holds = match c {
                    Value::Array(all) => all.iter().filter_map(Value::as_str).all(|c| n.holds(c)),
                    c => n.holds(c.as_str().unwrap_or_default()),
                };
                if !holds {
                    return None;
                }
                if let Some(v) = o.get("$value") {
                    return fill(v, n);
                }
            }
            let out: Map<String, Value> = o.iter().filter(|(k, _)| *k != "$if").filter_map(|(k, v)| Some((k.clone(), fill(v, n)?))).collect();
            (!out.is_empty()).then_some(Value::Object(out))
        }
        v => Some(v.clone()),
    }
}

fn each(o: &Map<String, Value>, n: &Names) -> Vec<Value> {
    if let Some(c) = o.get("$if").and_then(Value::as_str)
        && !n.holds(c)
    {
        return Vec::new();
    }
    let name = o.get("$each").and_then(Value::as_str).unwrap_or_default().trim_start_matches('$');
    let items = match n.get(name) {
        Some(Value::Array(a)) => a,
        // (a text field that takes a list: a line, or what is between commas, each)
        Some(Value::String(s)) if n.plain.contains_key(name) => s.split(['\n', ',', '，', '、']).map(str::trim).filter(|s| !s.is_empty()).map(Value::from).collect(),
        Some(v) => vec![v],
        None => Vec::new(),
    };
    let as_is = Value::String("$item".into());
    let what = o.get("$as").unwrap_or(&as_is);
    let mut inner = n.clone();
    items
        .into_iter()
        .enumerate()
        .filter_map(|(i, x)| {
            inner.set("item", x);
            inner.set("item.n", Value::from(i + 1));
            for k in ["mime", "ext", "width", "height"] {
                inner.set(&format!("item.{k}"), n.vals.get(&format!("{name}.{i}.{k}")).cloned().unwrap_or_default());
            }
            fill(what, &inner)
        })
        .collect()
}

/// The names a template uses (their roots), its conditions' too.
pub fn roots(t: &Value, out: &mut BTreeSet<String>) {
    match t {
        Value::String(s) if s.starts_with("$$") => {}
        Value::String(s) => match whole(s) {
            Some(n) => {
                out.insert(split(n).0);
            }
            None => out.extend(pieces(s).into_iter().filter(|(name, _)| *name).map(|(_, p)| split(p).0)),
        },
        Value::Array(v) => v.iter().for_each(|x| roots(x, out)),
        Value::Object(o) => {
            for (k, v) in o {
                match k.as_str() {
                    "$each" => {
                        out.extend(v.as_str().map(|s| split(s.trim_start_matches('$')).0));
                    }
                    "$if" => match v {
                        Value::Array(a) => out.extend(a.iter().filter_map(Value::as_str).map(|c| cond_name(c).to_owned())),
                        v => out.extend(v.as_str().map(|c| cond_name(c).to_owned())),
                    },
                    _ => roots(v, out),
                }
            }
        }
        _ => {}
    }
}

/// What a condition looks at (its root).
pub fn cond_name(c: &str) -> &str {
    parts(c.trim_start_matches('!')).0.split('.').next().unwrap_or_default()
}

/// A name's first part, and the path after it.
fn split(name: &str) -> (String, Option<String>) {
    match name.split_once('.') {
        Some((a, b)) => (a.to_owned(), Some(b.to_owned())),
        None => (name.to_owned(), None),
    }
}

/// What is at a path of an answer: `data.0.url`, `data.*.url` (each), `data.?type=glb.url` (those of that type), `a\.b` a
/// key with a dot.
pub fn at<'a>(v: &'a Value, path: &str) -> Vec<&'a Value> {
    let mut keys = vec![String::new()];
    let mut chars = path.chars();
    while let Some(c) = chars.next() {
        match c {
            '\\' => keys.last_mut().unwrap().extend(chars.next()),
            '.' => keys.push(String::new()),
            c => keys.last_mut().unwrap().push(c),
        }
    }
    let mut now = vec![v];
    for k in keys.iter().filter(|k| !k.is_empty()) {
        now = now
            .into_iter()
            .flat_map(|v| -> Vec<&Value> {
                match (k.as_str(), v) {
                    ("*", Value::Array(a)) => a.iter().collect(),
                    ("*", Value::Object(o)) => o.values().collect(),
                    // (`?type=glb`: those of a list that say this of themselves)
                    (k, Value::Array(a)) if k.starts_with('?') => {
                        let (field, is) = k[1..].split_once('=').unwrap_or((&k[1..], ""));
                        a.iter().filter(|x| text(&x[field]).eq_ignore_ascii_case(is)).collect()
                    }
                    (k, Value::Array(a)) => k.parse::<usize>().ok().and_then(|i| a.get(i)).into_iter().collect(),
                    (k, Value::Object(o)) => o.get(k).into_iter().collect(),
                    _ => Vec::new(),
                }
            })
            .collect();
    }
    now
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn names() -> Names {
        let mut n = Names::default();
        for (k, v) in [("prompt", json!("a cat")), ("width", json!(1024)), ("height", json!(768)), ("image", json!(["A", "B"])), ("sound", json!(false)), ("seconds", json!(5)), ("submit", json!({"data": {"id": "t1", "a.b": 3}}))] {
            n.set(k, v);
        }
        n.plain.insert("mode".into(), "pro".into());
        n
    }

    #[test]
    fn names_go_in_with_their_types_and_what_is_not_there_goes_away() {
        let n = names();
        let t = json!({
            "p": "$prompt", "w": "$width", "size": "{width}x{height}", "neg": "$negative", "say": "no {negative} here",
            "nest": {"x": "$nothing"}, "empty": {}, "list": ["$nothing"], "none": [], "money": "$$prompt", "json": "{\"a\": 1}",
            "imgs": [{"$each": "image", "$as": {"url": "$item", "n": "n-{item}"}}, {"$if": "video", "v": 1}],
            "first": "$image.0", "third": "$image.2", "off": "$sound",
            "fixed": {"$if": "!sound", "$value": "mute"}, "gone": {"$if": ["image", "mode=fast"], "$value": 1},
            "best": {"$first": ["$size", "{width}:{none}", "$height"]}, "id": "{submit.data.id}", "dot": "$submit.data.a\\.b"
        });
        assert_eq!(
            fill(&t, &n).unwrap(),
            json!({
                "p": "a cat", "w": 1024, "size": "1024x768", "empty": {}, "none": [], "money": "$prompt", "json": "{\"a\": 1}",
                "imgs": [{"url": "A", "n": "n-A"}, {"url": "B", "n": "n-B"}], "first": "A", "off": false, "fixed": "mute", "best": 768, "id": "t1", "dot": 3
            })
        );
    }

    #[test]
    fn conditions() {
        let n = names();
        for yes in ["image", "!sound", "mode=pro|max", "mode!=fast", "image>1", "seconds>4", "!mask", "mask!=x", "image<3"] {
            assert!(n.holds(yes), "{yes}");
        }
        for no in ["sound", "!image", "mode=fast", "image>2", "mask", "seconds<5", "mask=x"] {
            assert!(!n.holds(no), "{no}");
        }
    }

    #[test]
    fn paths_into_answers() {
        let v = json!({"data": [{"url": "1"}, {"url": "2"}, {"b64": "3"}], "a.b": {"c": 4}});
        assert_eq!(at(&v, "data.*.url"), [&json!("1"), &json!("2")]);
        assert_eq!(at(&v, "data.1.url"), [&json!("2")]);
        assert_eq!(at(&v, "a\\.b.c"), [&json!(4)]);
        let files = json!({"data": [{"type": "obj", "url": "1"}, {"type": "GLB", "url": "2"}]});
        assert_eq!(at(&files, "data.?type=glb.url"), [&json!("2")]);
        assert!(at(&v, "data.7.url").is_empty() && at(&v, "no.where").is_empty());
    }

    #[test]
    fn the_names_a_template_uses() {
        let mut r = BTreeSet::new();
        roots(&json!({"a": "$prompt", "b": "{width}x{height}", "c": [{"$each": "image", "$as": "$item"}], "d": {"$if": "!sound", "$value": "$$no"}, "e": "$submit.id"}), &mut r);
        assert_eq!(r.into_iter().collect::<Vec<_>>(), ["height", "image", "item", "prompt", "sound", "submit", "width"]);
    }
}
