//! A request the user wrote (the node `custom-api`): a path, headers and a body of their own, sent to the address of the
//! key's provider, in that provider's way of taking a key. What is written in it are the node's inputs ([`request`]); in
//! what is asked after it, `{id}` is what was answered. The address and the key are never the node's: a workflow of
//! someone else's can send a key only where that key's provider is.

use std::borrow::Cow;
use std::cell::RefCell;
use std::sync::OnceLock;

use super::*;
use crate::formats::{self, Hint, Told};
use request::{Asked, Field, Fill, Given, Sent};

#[path = "request.rs"]
pub mod request;

/// What stands for the user's own requests where a model of the catalogue would be.
pub fn model() -> &'static Model {
    static M: OnceLock<Model> = OnceLock::new();
    M.get_or_init(|| {
        let m = json!({"key": "custom-api", "title": "自定义 API", "out": "file", "zh": "", "en": "", "widgets": []});
        serde_json::from_value(m).expect("written here")
    })
}

pub fn is(m: &Model) -> bool {
    std::ptr::eq(m, model())
}

/// No route of the catalogue's: what it says nothing of.
pub fn route() -> &'static Route {
    static R: OnceLock<Route> = OnceLock::new();
    R.get_or_init(|| serde_json::from_value(json!({"model": "*"})).expect("written here"))
}

/// The parts of a request the user writes, as an [`Item`] has them; the values of its inputs are there by their names
/// after [`INPUT`].
pub const PATH: &str = "path";
pub const HEADERS: &str = "headers";
pub const BODY: &str = "body";
pub const QUERY: &str = "query";
pub const OUTPUTS: &str = "outputs";
pub const INPUT: &str = "in.";

/// Which of the results a file kept is of, and whether it is words.
pub fn out_of(g: &Got) -> (usize, bool) {
    (g.out / 2, g.out % 2 == 1)
}

const METHODS: [&str; 5] = ["GET", "POST", "PUT", "PATCH", "DELETE"];
/// How often a task is asked after (seconds).
const EVERY: f64 = if cfg!(test) { 0.01 } else { 3.0 };
/// How many answers in a row may say nothing of how far it is.
const SILENT: usize = 20;

/// Domains whose hosts are anyone's: another host there is not the same owner's.
const SHARED: &[&str] = &[
    "aliyuncs.com",
    "amazonaws.com",
    "azure.com",
    "azurewebsites.net",
    "windows.net",
    "cloudfront.net",
    "googleapis.com",
    "googleusercontent.com",
    "run.app",
    "appspot.com",
    "web.app",
    "firebaseapp.com",
    "myqcloud.com",
    "tencentcos.cn",
    "volces.com",
    "bcebos.com",
    "myhuaweicloud.com",
    "vercel.app",
    "netlify.app",
    "workers.dev",
    "pages.dev",
    "github.io",
    "herokuapp.com",
    "onrender.com",
    "fly.dev",
    "hf.space",
    "modal.run",
    "ngrok.io",
    "ngrok.app",
    "ngrok-free.app",
    "trycloudflare.com",
];

// ---------------------------------------------------------------- how it is written

/// `POST /v1/tasks {"id": "{id}"}`: the method and the body may be left out.
struct Line<'a> {
    method: &'static str,
    path: &'a str,
    body: &'a str,
}

fn line(s: &str) -> Line<'_> {
    let s = s.trim();
    let named = |w: &str| METHODS.iter().find(|m| m.eq_ignore_ascii_case(w)).copied();
    let first = s.split(char::is_whitespace).next().unwrap_or_default();
    let (method, rest) = named(first).map_or(("", s), |m| (m, s[first.len()..].trim_start()));
    let (path, body) = rest.split_once(char::is_whitespace).unwrap_or((rest, ""));
    Line { method, path, body: body.trim() }
}

/// Whether what is written for the results asks once more for them (`/v1/files/{id}/content`, `GET {response_url}`).
fn asks(s: &str) -> bool {
    let l = line(s);
    !l.method.is_empty() || l.path.starts_with('/') || l.path.contains("://")
}

/// Headers as they are written: one a line, or with semicolons between them (`a: 1; b: 2`, not that of `text/html;
/// charset=x`).
fn header_lines(s: &str) -> Vec<&str> {
    let mut out: Vec<&str> = Vec::new();
    for l in s.lines() {
        let mut from = 0;
        for (i, _) in l.match_indices(';') {
            let next = l[i + 1..].trim_start();
            let name = next.split(':').next().filter(|n| n.len() < next.len()).unwrap_or_default();
            if next.starts_with('?') || (!name.is_empty() && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')) {
                out.push(&l[from..i]);
                from = i + 1;
            }
        }
        out.push(&l[from..]);
    }
    out.into_iter().map(str::trim).filter(|l| !l.is_empty()).collect()
}

fn header(l: &str) -> Result<(String, String), String> {
    let (k, v) = l.split_once(':').ok_or_else(|| format!("请求头「{l}」要写成 名字: 值"))?;
    let k = k.trim().to_lowercase();
    if k.is_empty() || !k.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_') {
        return Err(format!("请求头「{l}」要写成 名字: 值"));
    }
    // (where it goes is the provider's address and nothing else: a host said here could lead it elsewhere)
    if ["host", "content-length", "transfer-encoding", "connection"].contains(&k.as_str()) {
        return Err(format!("请求头里不能写 {k}"));
    }
    Ok((k, v.trim().to_owned()))
}

/// How a provider whose format is the user's own takes its key: the lines of its option (without a key, those that name
/// none).
pub(super) fn signed(opts: &Map<String, Value>, of: &str, key: Option<&str>, url: &mut String) -> Result<Vec<(String, String)>, String> {
    let lines = opts.get(of.strip_prefix("opt.").unwrap_or(of)).and_then(Value::as_str).unwrap_or_default();
    let mut out = Vec::new();
    for l in header_lines(lines) {
        if l.contains("{key}") && key.is_none() {
            continue;
        }
        let key = key.unwrap_or_default();
        if let Some(q) = l.strip_prefix('?') {
            *url += &format!("{}{}", if url.contains('?') { "&" } else { "?" }, q.replace("{key}", &crate::api::escaped(key)));
        } else {
            let (k, v) = header(l)?;
            out.push((k, v.replace("{key}", key)));
        }
    }
    Ok(out)
}

/// The names in braces of a text.
fn names_in(s: &str) -> impl Iterator<Item = &str> {
    s.match_indices('{').filter_map(|(i, _)| request::name_at(&s[i..])).map(|(n, _)| n)
}

/// A path into an answer, as others write it too (`$.data[0].url`, `data[*].url`).
fn dotted(path: &str) -> String {
    let p = path.trim();
    let p = p.strip_prefix("$.").or_else(|| p.strip_prefix('$')).unwrap_or(p);
    p.replace("['", ".").replace("']", "").replace("[\"", ".").replace("\"]", "").replace('[', ".").replace(']', "").trim_matches('.').to_owned()
}

fn found<'a>(v: &'a Value, path: &str) -> Vec<&'a Value> {
    at(v, &dotted(path)).into_iter().filter(|v| !v.is_null()).collect()
}

/// An answer, short enough to be shown in a message.
fn brief(r: &Reply) -> String {
    fn cut(s: &str, most: usize) -> String {
        if s.chars().count() > most { s.chars().take(most).chain(['…']).collect() } else { s.to_owned() }
    }
    fn short(v: &Value) -> Value {
        match v {
            Value::String(s) => json!(cut(s, 120)),
            Value::Array(a) => Value::Array(a.iter().take(4).map(short).collect()),
            Value::Object(o) => Value::Object(o.iter().map(|(k, v)| (k.clone(), short(v))).collect()),
            v => v.clone(),
        }
    }
    if r.json.is_null() { cut(String::from_utf8_lossy(&r.bytes[..r.bytes.len().min(2000)]).trim(), 400) } else { cut(&short(&r.json).to_string(), 600) }
}

// ---------------------------------------------------------------- what stands for the names

/// Where a text goes: what is put into it is written as that takes it.
#[derive(Clone, Copy, PartialEq)]
enum To {
    Json,
    Address,
    Plain,
}

struct Writer<'a> {
    call: &'a Call<'a>,
    item: &'a Item,
    asked: Asked,
    /// What was answered so far, the last first.
    answers: Vec<Value>,
    names: Names,
    ready: RefCell<BTreeMap<String, Arc<Ready>>>,
    /// Headers a file put up asks for.
    on_top: RefCell<Vec<(String, String)>>,
}

impl Fill for Writer<'_> {
    fn given(&self, name: &str) -> Option<Given> {
        let k = format!("{INPUT}{name}");
        if self.item.files.get(&k).is_some_and(|v| !v.is_empty()) {
            return Some(Given::File);
        }
        let v = self.item.values.get(&k).or_else(|| self.asked.input(name).map(|i| &i.start))?;
        (!v.is_null() && v.as_str() != Some("")).then(|| Given::Value(v.clone()))
    }

    fn part(&self, name: &str, what: &str) -> Result<String, String> {
        let f = self.file(name)?;
        let b64 = || base64_simd::STANDARD.encode_to_string(&f.bytes);
        Ok(match what {
            "base64" => b64(),
            "mime" => f.mime.to_owned(),
            "name" => f.name.clone(),
            "url" => self.url_of(name, &f)?,
            _ => format!("data:{};base64,{}", f.mime, b64()),
        })
    }
}

impl<'a> Writer<'a> {
    fn new(call: &'a Call<'a>, item: &'a Item) -> Result<Self, String> {
        let g = call.g;
        let mut names = Names::default();
        names.set("cred", json!(g.key.as_ref().map(|k| k.cred.clone()).unwrap_or_default()));
        names.set("var", Value::Object(g.via.proto.vars_at(&g.via.base)));
        names.set("opt", Value::Object(g.opts.clone()));
        names.set("uuid", json!(uuid()));
        names.set("now", json!(now()));
        let part = |k: &str| item.values.get(k).and_then(Value::as_str).unwrap_or_default();
        let asked = request::read(part(PATH), part(HEADERS), part(BODY))?;
        Ok(Self { call, item, asked, answers: Vec::new(), names, ready: RefCell::default(), on_top: RefCell::default() })
    }

    fn part_of(&self, k: &str) -> &str {
        self.item.values.get(k).and_then(Value::as_str).unwrap_or_default()
    }

    fn outputs(&self) -> Vec<request::Output> {
        request::outputs(self.part_of(OUTPUTS))
    }

    fn file(&self, name: &str) -> Result<Arc<Ready>, String> {
        if let Some(r) = self.ready.borrow().get(name) {
            return Ok(r.clone());
        }
        let f = self.item.files.get(&format!("{INPUT}{name}")).and_then(|v| v.first()).ok_or_else(|| format!("「{name}」是空的"))?;
        // (what it is called where it goes: as its input, in letters any service reads)
        let plain: String = name.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' { c } else { '_' }).collect();
        let r = Arc::new(ready(f, if plain.bytes().all(|b| b == b'_') { "file" } else { &plain }, &[], "white", None)?);
        self.ready.borrow_mut().insert(name.to_owned(), r.clone());
        Ok(r)
    }

    /// An address of a file: the one it came from, else one where the provider takes files.
    fn url_of(&self, name: &str, f: &Arc<Ready>) -> Result<String, String> {
        let from = self.item.files.get(&format!("{INPUT}{name}")).and_then(|v| v.first()).and_then(|it| address_for(&self.call.g.store, it, &f.bytes));
        if let Some(url) = from {
            return Ok(url);
        }
        let proto = self.call.g.via.proto;
        if proto.upload.is_none() && proto.uploads.is_empty() {
            return Err(format!("「{name}」要的是网址：接刚由 API 节点做出来的文件，「{}」没有传文件的地方", self.call.g.via.name));
        }
        self.call.put_up(f, name, &self.names, &mut self.on_top.borrow_mut()).map(|v| text(&v))
    }

    /// What a name in braces stands for in what is asked after the request, and whether it is an input of the node's:
    /// what was answered, else that.
    fn value(&self, name: &str) -> Result<(Value, bool), String> {
        if name == "key" {
            return Err("密钥由提供商带着，不写在请求里".into());
        }
        if let Some(v) = self.answers.iter().find_map(|a| found(a, name).first().map(|v| (*v).clone())) {
            return Ok((v, false));
        }
        match self.asked.lookup(name, self)? {
            Some(Value::Null) => Err(format!("「{name}」是空的")),
            Some(v) => Ok((v, true)),
            None => {
                let last = self.answers.first().cloned().unwrap_or_default();
                Err(format!("它的回答里没有 {{{name}}}：{}", brief(&Reply { status: 200, json: last, ..Reply::default() })))
            }
        }
    }

    /// A text with its names written out.
    fn put(&self, s: &str, to: To) -> Result<String, String> {
        let mut out = String::with_capacity(s.len());
        let (mut i, mut quoted) = (0, false);
        while let Some(c) = s[i..].chars().next() {
            if let Some((name, len)) = request::name_at(&s[i..]) {
                let (v, own) = self.value(name)?;
                match to {
                    To::Plain => out += &text(&v),
                    To::Address => out += &addressed(&text(&v), own),
                    To::Json if quoted => {
                        let q = json!(text(&v)).to_string();
                        out += &q[1..q.len() - 1];
                    }
                    To::Json => out += &v.to_string(),
                }
                i += len;
                continue;
            }
            out.push(c);
            i += c.len_utf8();
            if to == To::Json && c == '"' {
                quoted = !quoted;
            } else if to == To::Json
                && quoted
                && c == '\\'
                && let Some(next) = s[i..].chars().next()
            {
                out.push(next);
                i += next.len_utf8();
            }
        }
        Ok(out)
    }

    /// Where a path leads (`written`: before the names in it were), and whether the key goes there: at the provider's
    /// address, or at one that was answered.
    fn address(&self, written: &str, to: &str) -> Result<(String, bool), String> {
        let (base, _) = self.call.address("", &self.names)?;
        if base.is_empty() {
            return Err(format!("「{}」没填地址", self.call.g.via.name));
        }
        let to = to.replace(' ', "%20");
        if !to.starts_with("http://") && !to.starts_with("https://") {
            return Ok((joined(&base, &to), true));
        }
        let (there, here) = (host(&to), host(&base));
        if there.is_some() && there == here {
            return Ok((to, true));
        }
        // (typed: only a key's own address; answered: another host of the same owner's gets the key too, any other not)
        if written.contains("://") || there.is_none() {
            return Err(format!("这个网址不是「{}」的：在设置的 API 里加上它，用它的密钥", self.call.g.via.name));
        }
        if !to.starts_with("https://") && !crate::api::is_local(&to) {
            return Err("它给的地址不是 https".into());
        }
        let shared = there.as_ref().is_some_and(|h| SHARED.iter().any(|d| h.split(':').next().is_some_and(|h| h.ends_with(&format!(".{d}")))));
        let trusted = !shared && kin(&to, &base);
        Ok((to, trusted))
    }

    /// The address of what is asked after the request.
    fn next(&self, path: &str) -> Result<(String, bool), String> {
        self.address(path, &self.put(path, To::Address)?)
    }

    /// The body of what is asked after the request.
    fn next_body(&self, s: &str) -> Result<Body, String> {
        if s.is_empty() {
            return Ok(Body::None);
        }
        let full = self.put(s, To::Json)?;
        serde_json::from_str::<serde::de::IgnoredAny>(&full).map_err(|_| "「查询」里的请求体不是对的 JSON".to_owned())?;
        Ok(Body::Json(full.into_bytes()))
    }

    /// The body as it is written: JSON, a form, a file by itself.
    fn body(&self, kind: &str) -> Result<Body, String> {
        Ok(match self.asked.body(self)? {
            Sent::Nothing => Body::None,
            Sent::Json(s) => Body::Json(s.into_bytes()),
            Sent::Text(s) => Body::Raw(if kind.is_empty() { "text/plain; charset=utf-8".into() } else { kind.to_owned() }, s.into_bytes()),
            Sent::File(n) => {
                let f = self.file(&n)?;
                Body::Raw(if kind.is_empty() { f.mime.to_owned() } else { kind.to_owned() }, f.bytes.clone())
            }
            Sent::Form(all) if kind.contains("urlencoded") => {
                let row = |(k, v): (String, Field)| {
                    let v = match v {
                        Field::Words(s) => s,
                        Field::File(n) => self.part(&n, "")?,
                    };
                    Ok(format!("{}={}", crate::api::escaped(&k), crate::api::escaped(&v)))
                };
                Body::Raw(kind.to_owned(), all.into_iter().map(row).collect::<Result<Vec<_>, String>>()?.join("&").into_bytes())
            }
            Sent::Form(all) => {
                let mut rows = Vec::new();
                for (k, v) in all {
                    let v = match v {
                        Field::Words(s) => json!(s),
                        Field::File(n) => {
                            let f = self.file(&n)?;
                            let mut files = lock(&self.call.files);
                            files.push(f);
                            json!({FILE: files.len() - 1})
                        }
                    };
                    rows.push((k, v));
                }
                self.call.form_of(rows)?
            }
        })
    }
}

/// A value in an address: one of the user's with all but its slashes escaped; one that was answered only where an
/// address cannot have it.
fn addressed(s: &str, own: bool) -> String {
    let fine = |b: u8| b.is_ascii_alphanumeric() || b"-_.~/".contains(&b) || (!own && b":?#[]@!$&'()*+,;=%".contains(&b));
    s.bytes().map(|b| if fine(b) { (b as char).to_string() } else { format!("%{b:02X}") }).collect()
}

/// The host (and port) of an address, if it is one with nothing odd in it.
fn host(url: &str) -> Option<String> {
    let rest = url.split_once("://")?.1;
    let h = rest.split(['/', '?', '#']).next()?;
    (!h.is_empty() && h.bytes().all(|b| b.is_ascii_alphanumeric() || b".-:[]_".contains(&b))).then(|| h.to_lowercase())
}

/// A path at an address. Docs write a whole path (`/v1/images`) where the address has the start of it (`…/v1`): that is
/// there once.
fn joined(base: &str, path: &str) -> String {
    let base = base.trim_end_matches('/');
    if path.is_empty() || path.starts_with('?') {
        return format!("{base}{path}");
    }
    let path = path.trim_start_matches('/');
    let of = base.split_once("://").map_or("", |(_, r)| r).split('/').skip(1).collect::<Vec<_>>();
    let whole = path.split(['?', '#']).next().unwrap_or_default().split('/').collect::<Vec<_>>();
    let twice = (1..=of.len()).rev().find(|k| whole.len() >= *k && whole[..*k] == of[of.len() - *k..]).unwrap_or(0);
    let again: usize = of[of.len() - twice..].iter().map(|s| s.len() + 1).sum();
    let path = path.get(again..).unwrap_or_default();
    if path.is_empty() { base.to_owned() } else { format!("{base}/{path}") }
}

// ---------------------------------------------------------------- the request

/// An item's name in the store by what is asked alone: where its results are looked for in the answer is not part of it
/// (`name`: that of the whole item, which may be the second of its kind).
pub(super) fn asked_name(g: &Go, item: &Item, name: &str) -> String {
    let mut bare = item.clone();
    bare.values.remove(OUTPUTS);
    let again = name.split_once('-').map(|(_, k)| format!("-{k}")).unwrap_or_default();
    item_hash(g, &bare) + &again
}

pub(super) fn run(call: &Call, item: &Item, tell: &Tell) -> Result<Vec<Piece>, String> {
    let (g, via) = (call.g, &call.g.via);
    let mut w = Writer::new(call, item)?;
    let mut headers: Vec<(String, String)> = Vec::new();
    put_headers(&mut headers, &via.proto.headers, &w.names);
    let mut kind = String::new();
    for l in header_lines(w.part_of(HEADERS)) {
        // (one whose value is empty is left out)
        let Ok(l) = w.asked.line(l, &w, &str::to_owned)? else { continue };
        let (k, v) = header(&l)?;
        if k == "content-type" {
            kind = v.to_lowercase();
            continue;
        }
        headers.retain(|(h, _)| *h != k);
        headers.push((k, v));
    }

    // (an answer that is here, its results looked for elsewhere in it: it is not paid for again)
    if let Some((reply, before)) = Kept::read(call, w.part_of(OUTPUTS)) {
        w.answers = before;
        call.say(&reply);
        return take(&mut w, reply, &headers, tell);
    }

    let query = w.part_of(QUERY).trim().to_owned();
    // (a task sent before the app left, or before the connection broke)
    if !g.force
        && !query.is_empty()
        && let Some(old) = std::fs::read(&call.record).ok().and_then(|b| serde_json::from_slice::<Value>(&b).ok())
        && old["flow"] == "custom"
        && now().saturating_sub(old["at"].as_u64().unwrap_or(0)) < TASK_KEPT
        && g.key.as_ref().is_none_or(|k| old["key"] == k.id.as_str())
    {
        w.answers = vec![old["submit"].clone()];
        let r = follow(&mut w, &query, &headers, tell);
        if !matches!(&r, Err(e) if e == CANCELLED || e.starts_with(LOST)) {
            let _ = std::fs::remove_file(&call.record);
        }
        match r {
            Ok(v) => return Ok(v),
            Err(e) if e == CANCELLED => return Err(e),
            // (it is gone or it failed: sent anew)
            Err(_) => w.answers.clear(),
        }
    }

    let written = w.part_of(PATH).trim();
    let l = line(written);
    // (all that is after the method: an address has no spaces, but one may be typed)
    let path = if l.method.is_empty() { written } else { written[l.method.len()..].trim_start() };
    let body = w.body(&kind)?;
    let to = w.asked.line(path, &w, &|v| addressed(v, true))?.map_err(|n| format!("「{n}」是空的"))?;
    let (url, trusted) = w.address(path, &to)?;
    // (what a file put up asks for)
    headers.extend(w.on_top.borrow().iter().cloned());
    tell("sending", 0.0);
    let reply = sent(call, l.method, &url, trusted, &headers, &body, tell)?;
    call.say(&reply);
    if query.is_empty() {
        Kept::write(call, &reply, &[], w.part_of(OUTPUTS));
        return take(&mut w, reply, &headers, tell);
    }
    let first = Heard::of(&reply).json().cloned().unwrap_or_default();
    if !first.is_object() && !first.is_array() {
        return Err(format!("它的回答不是 JSON：{}", brief(&reply)));
    }
    let mut kept = w.names.clone();
    kept.set("flow", json!("custom"));
    kept.set("submit", first.clone());
    w.answers = vec![first];
    // (what is asked after it is written down once it can be)
    w.next(line(&query).path)?;
    call.note(&kept, 0);
    let r = follow(&mut w, &query, &headers, tell);
    if !matches!(&r, Err(e) if e.starts_with(LOST)) {
        let _ = std::fs::remove_file(&call.record);
    }
    r
}

/// The last answer of a request, whole, kept a while: when its results are only looked for elsewhere in it, it is there.
/// (Asked for the same again, it was no good: it is asked for anew.)
struct Kept;

impl Kept {
    const MOST: usize = 64 << 20;

    fn at(call: &Call) -> Option<PathBuf> {
        Some(call.g.store.join(ANSWERS).join(call.record.file_stem()?))
    }

    fn write(call: &Call, r: &Reply, before: &[Value], outputs: &str) {
        let Some(at) = Self::at(call).filter(|_| r.bytes.len() < Self::MOST) else { return };
        let head = json!({"at": now(), "mime": r.mime, "name": r.name, "before": before, "outputs": outputs}).to_string();
        // (a key that came back in it is written nowhere)
        let keyed = |s: &str| call.hide(s.to_owned()) != s;
        if keyed(&head) || std::str::from_utf8(&r.bytes).is_ok_and(keyed) {
            return;
        }
        let whole = [head.as_bytes(), b"\n", &r.bytes].concat();
        let _ = at.parent().map(std::fs::create_dir_all);
        let _ = std::fs::write(at, whole);
    }

    fn read(call: &Call, outputs: &str) -> Option<(Reply, Vec<Value>)> {
        let at = Self::at(call).filter(|_| !call.g.force)?;
        let whole = std::fs::read(&at).ok()?;
        let end = whole.iter().position(|b| *b == b'\n')?;
        let head: Value = serde_json::from_slice(&whole[..end]).ok()?;
        let s = |k: &str| head[k].as_str().unwrap_or_default().to_owned();
        if s("outputs") == outputs || now().saturating_sub(head["at"].as_u64()?) > FROM_KEPT {
            let _ = std::fs::remove_file(at);
            return None;
        }
        let bytes = whole[end + 1..].to_vec();
        let r = Reply { status: 200, json: serde_json::from_slice(&bytes).unwrap_or_default(), mime: s("mime"), name: s("name"), bytes, again: None };
        let before = head["before"].as_array().cloned().unwrap_or_default();
        Self::write(call, &r, &before, outputs);
        Some((r, before))
    }
}

/// Sends a request, again while what goes wrong could pass.
fn sent(call: &Call, method: &'static str, url: &str, trusted: bool, headers: &[(String, String)], body: &Body, tell: &Tell) -> Result<Reply, String> {
    let method = if !method.is_empty() {
        method
    } else if matches!(body, Body::None) {
        "GET"
    } else {
        "POST"
    };
    let submit = Request { method: method.into(), ..Request::default() };
    let flow = Flow { submit, task: Vec::new(), poll: None, fetch: Vec::new(), cancel: None, result: Vec::new(), error: Vec::new() };
    let mut tries = 0;
    loop {
        if call.cancelled() {
            return Err(CANCELLED.into());
        }
        match call.ask_at(&flow.submit, url, trusted, headers, clone(body), "", SUBMIT_MOST, &flow) {
            Ok(r) => return Ok(r),
            Err(f) if f.passing && tries < 6 => {
                tries += 1;
                tell("queued", 0.0);
                call.rest(2f64.powi(tries))?;
            }
            Err(f) => return Err(f.into()),
        }
    }
}

/// Asks after a task until it is done, then what it made.
fn follow(w: &mut Writer, query: &str, headers: &[(String, String)], tell: &Tell) -> Result<Vec<Piece>, String> {
    let call = w.call;
    let l = line(query);
    let (url, trusted) = w.next(l.path)?;
    let body = w.next_body(l.body)?;
    let method = match (l.method, &body) {
        ("", Body::None) => "GET",
        ("", _) => "POST",
        (m, _) => m,
    };
    let none = Flow { submit: Request::default(), task: Vec::new(), poll: None, fetch: Vec::new(), cancel: None, result: Vec::new(), error: Vec::new() };
    let q = Request { method: method.into(), ..Request::default() };
    let places: Vec<String> = w.outputs().into_iter().map(|o| o.at).filter(|at| !asks(at) && names_in(at).next().is_none()).collect();
    let started = Instant::now();
    let (mut lost, mut silent) = (0, 0);
    tell("running", -1.0);
    loop {
        call.rest(EVERY)?;
        let reply = match call.ask_at(&q, &url, trusted, headers, clone(&body), "", ASK_MOST, &none) {
            Ok(r) => r,
            Err(f) if (f.passing || f.status == 404) && lost < 10 => {
                lost += 1;
                call.rest(f64::from(lost.min(6)) * EVERY)?;
                continue;
            }
            Err(f) if f.passing => return Err(format!("{LOST}：{}", f.words)),
            Err(f) => return Err(f.into()),
        };
        lost = 0;
        call.say(&reply);
        match state(&reply, &places) {
            State::Done => {
                Kept::write(call, &reply, &w.answers, w.part_of(OUTPUTS));
                return take(w, reply, headers, tell);
            }
            State::Failed => return Err(call.words(&reply, &none).filter(|w| word(w) != Some(State::Failed) || w.contains(' ')).unwrap_or_else(|| format!("它说没做成：{}", brief(&reply)))),
            State::Going(far) => {
                silent = 0;
                tell("running", far);
            }
            State::Silent if silent >= SILENT => return Err(format!("看不出它做完没有：{}", brief(&reply))),
            State::Silent => silent += 1,
        }
        if started.elapsed() > TASK_MOST {
            return Err(format!("{LOST}：等了三个小时还没做完"));
        }
    }
}

// ---------------------------------------------------------------- how far it is

#[derive(Clone, Copy, Debug, PartialEq)]
enum State {
    Done,
    Failed,
    /// (how much is done, 0–1; below 0: not said)
    Going(f32),
    /// The answer says nothing of it.
    Silent,
}

/// What a service's word for how a task is means (None: no word known here).
fn word(s: &str) -> Option<State> {
    const FAILED: &[&str] = &["failed", "fail", "failure", "error", "errored", "canceled", "cancelled", "expired", "rejected", "timeout", "aborted", "moderated", "incomplete", "refused"];
    const GOING: &[&str] = &[
        "queued",
        "queue",
        "queueing",
        "queuing",
        "pending",
        "waiting",
        "wait",
        "running",
        "processing",
        "progress",
        "submitted",
        "submitting",
        "starting",
        "started",
        "created",
        "preparing",
        "preprocessing",
        "generating",
        "rendering",
        "working",
        "accepted",
        "scheduled",
        "assigned",
        "initializing",
        "initialized",
        "uploading",
        "downloading",
        "doing",
        "not",
        "staged",
        "received",
        "partial",
        "first",
        "text",
        "booting",
        "throttled",
        "dispatched",
        "ongoing",
    ];
    const DONE: &[&str] = &["succeeded", "succeed", "success", "successful", "completed", "complete", "done", "finished", "finish", "ready", "generated", "ended"];
    let s = s.to_lowercase();
    let has = |of: &[&str]| s.split(|c: char| !c.is_ascii_alphanumeric()).any(|w| of.contains(&w));
    match () {
        () if has(FAILED) => Some(State::Failed),
        () if has(GOING) => Some(State::Going(-1.0)),
        () if has(DONE) => Some(State::Done),
        () => None,
    }
}

/// Everything an answer says under some names, wherever in it.
fn under<'a>(v: &'a Value, of: &[&str], deep: usize, out: &mut Vec<&'a Value>) {
    match v {
        Value::Object(o) => {
            for (k, x) in o {
                let k: String = k.chars().filter(char::is_ascii_alphanumeric).collect::<String>().to_lowercase();
                if of.contains(&k.as_str()) {
                    out.push(x);
                }
                if deep > 0 {
                    under(x, of, deep - 1, out);
                }
            }
        }
        Value::Array(a) if deep > 0 => a.iter().take(64).for_each(|x| under(x, of, deep - 1, out)),
        _ => {}
    }
}

/// How a task is, by an answer about it (`places`: where its results will be, as far as that was said).
fn state(r: &Reply, places: &[String]) -> State {
    if r.status == 202 && r.json.is_null() {
        return State::Going(-1.0);
    }
    // (the thing itself)
    if r.json.is_null() {
        return if r.bytes.is_empty() { State::Silent } else { State::Done };
    }
    let all = |of: &[&str]| {
        let mut v = Vec::new();
        under(&r.json, of, 4, &mut v);
        v
    };
    let far = all(&["progress", "percentage", "percent", "progresspercentage", "progresspercent"]).into_iter().map(fraction).find(|f| *f >= 0.0).unwrap_or(-1.0);
    let said = all(&["status", "state", "taskstatus", "taskstate", "jobstatus", "jobstate", "phase"]);
    let words: Vec<Option<State>> = said.iter().filter_map(|v| v.as_str()).filter(|s| !s.is_empty()).map(word).collect();
    let flags: Vec<bool> = all(&["done", "completed", "finished", "isfinished", "iscompleted"]).into_iter().filter_map(Value::as_bool).collect();
    let is = |s: State| words.contains(&Some(s));
    if is(State::Failed) || (flags.contains(&true) && r.json.get("error").is_some_and(|e| !e.is_null())) {
        return State::Failed;
    }
    if is(State::Going(-1.0)) || flags.contains(&false) {
        return State::Going(far);
    }
    let filled = |p: &String| found(&r.json, p).iter().any(|v| v.as_str() != Some("") && v.as_array().is_none_or(|a| !a.is_empty()));
    let there = if places.is_empty() { !spots(&r.json).is_empty() } else { places.iter().any(filled) };
    match () {
        () if is(State::Done) || flags.contains(&true) || there => State::Done,
        // (a word not known here, or how much of it is done)
        () if !words.is_empty() || far >= 0.0 => State::Going(far),
        () => State::Silent,
    }
}

// ---------------------------------------------------------------- what an answer is

/// An answer as what it holds.
enum Heard<'a> {
    Json(&'a Value),
    /// It came bit by bit: server-sent events, or a value a line.
    Events(Vec<Value>),
    /// Several answers in one (`multipart/…`), each with what it is called.
    Parts(Vec<(String, Reply)>),
    /// A file, or a text.
    File,
}

impl<'a> Heard<'a> {
    fn of(r: &'a Reply) -> Self {
        if !r.json.is_null() {
            return Heard::Json(&r.json);
        }
        if r.mime.starts_with("multipart/") {
            return Heard::Parts(parts_of(&r.bytes));
        }
        match events_of(r) {
            Some(v) if !v.is_empty() => Heard::Events(v),
            _ => Heard::File,
        }
    }

    /// The JSON it says things in: the last of what came bit by bit.
    fn json(&self) -> Option<&Value> {
        match self {
            Heard::Json(v) => Some(v),
            Heard::Events(v) => v.last(),
            Heard::Parts(v) => v.iter().map(|(_, r)| &r.json).find(|j| !j.is_null()),
            Heard::File => None,
        }
    }
}

fn events_of(r: &Reply) -> Option<Vec<Value>> {
    let s = std::str::from_utf8(&r.bytes).ok()?;
    let head = s.trim_start_matches('\u{feff}').trim_start();
    let mut all = Vec::new();
    if r.mime.contains("event-stream") || head.starts_with("data:") || head.starts_with("event:") {
        // (the last one may have no empty line after it)
        let whole = [s.as_bytes(), b"\n\n"].concat();
        net::events(&whole[..], |_, data| {
            all.extend(serde_json::from_str::<Value>(data.trim()).ok().filter(|v| !v.is_null()));
            true
        })
        .ok()?;
        return Some(all);
    }
    if !head.starts_with(['{', '[']) {
        return None;
    }
    for l in s.lines().map(|l| l.trim_matches(['\u{1e}', ' ', '\t'])).filter(|l| !l.is_empty()) {
        all.push(serde_json::from_str(l).ok()?);
    }
    Some(all)
}

/// The parts of a `multipart/…` answer. (What it says its edge is lies in its first line as well.)
fn parts_of(b: &[u8]) -> Vec<(String, Reply)> {
    let find = |what: &[u8], from: usize| (from..b.len().saturating_sub(what.len() - 1)).find(|i| b[*i] == what[0] && b[*i..].starts_with(what));
    let mut out = Vec::new();
    let Some(first) = (if b.starts_with(b"--") { Some(0) } else { find(b"\n--", 0).map(|i| i + 1) }) else { return out };
    let end = find(b"\n", first).unwrap_or(b.len());
    let edge = b[first..end].trim_ascii_end();
    if edge.len() < 3 {
        return out;
    }
    let mut at = first + edge.len();
    while !b[at..].starts_with(b"--") {
        let Some(start) = find(b"\n", at).map(|i| i + 1) else { break };
        let next = find(edge, start).unwrap_or(b.len());
        let part = &b[start..next];
        let (head, body) = if part.starts_with(b"\r\n") {
            (&part[..0], &part[2..])
        } else {
            let gap = |g: &[u8]| (0..part.len()).find(|i| part[*i] == g[0] && part[*i..].starts_with(g)).map(|i| (&part[..i], &part[i + g.len()..]));
            let Some(cut) = gap(b"\r\n\r\n").or_else(|| gap(b"\n\n")) else { break };
            cut
        };
        let body = body.strip_suffix(b"\n").map_or(body, |b| b.strip_suffix(b"\r").unwrap_or(b));
        let head = String::from_utf8_lossy(head).into_owned();
        let of = |k: &str| head.lines().filter_map(|l| l.split_once(':')).find(|(n, _)| n.trim().eq_ignore_ascii_case(k)).map(|(_, v)| v.trim().to_owned()).unwrap_or_default();
        let coded = of("content-transfer-encoding").eq_ignore_ascii_case("base64");
        let bytes = if coded { base64(&String::from_utf8_lossy(body)).unwrap_or_default() } else { body.to_vec() };
        let (mime, said) = (of("content-type").to_lowercase(), of("content-disposition"));
        let json = if mime.contains("json") || mime.is_empty() { serde_json::from_slice(&bytes).unwrap_or_default() } else { Value::Null };
        out.push((param(&said, "name"), Reply { status: 200, json, bytes, mime, name: file_name(&said), again: None }));
        at = next + edge.len();
        if at >= b.len() {
            break;
        }
    }
    out
}

/// A part of a header's value (`form-data; name="a"`).
fn param(s: &str, k: &str) -> String {
    let of = |p: &str| p.trim().split_once('=').filter(|(n, _)| n.trim().eq_ignore_ascii_case(k)).map(|(_, v)| v.trim().trim_matches('"').to_owned());
    s.split(';').find_map(of).unwrap_or_default()
}

/// What a `Content-Disposition` calls a file.
pub(super) fn file_name(said: &str) -> String {
    let coded = param(said, "filename*");
    match coded.rsplit_once('\'') {
        Some((_, n)) => String::from_utf8_lossy(&unescaped(n)).into_owned(),
        None => param(said, "filename"),
    }
}

fn unescaped(s: &str) -> Vec<u8> {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        let byte = (b[i] == b'%').then(|| s.get(i + 1..i + 3)).flatten().and_then(|h| u8::from_str_radix(h, 16).ok());
        out.push(byte.unwrap_or(b[i]));
        i += if byte.is_some() { 3 } else { 1 };
    }
    out
}

impl Call<'_> {
    /// Keeps an answer for the one who wrote the request to look at: long texts cut, the key taken out.
    fn say(&self, r: &Reply) {
        let shown = self.shown(r);
        *lock(&self.g.said) = shown;
    }

    fn shown(&self, r: &Reply) -> Value {
        match Heard::of(r) {
            Heard::Json(v) => self.cut(v),
            Heard::Events(v) => self.cut(&Value::Array(v)),
            Heard::Parts(v) => Value::Array(v.iter().map(|(_, r)| self.shown(r)).collect()),
            Heard::File => {
                let file = formats::sniff(&r.bytes).is_some() || std::str::from_utf8(&r.bytes).is_err();
                if !file {
                    return json!(self.hide(String::from_utf8_lossy(&r.bytes).chars().take(4000).collect()));
                }
                let kb = r.bytes.len() as f64 / 1024.0;
                let size = if kb < 1024.0 { format!("{kb:.1} KB") } else { format!("{:.1} MB", kb / 1024.0) };
                json!(if r.mime.is_empty() { size } else { format!("{} · {size}", r.mime) })
            }
        }
    }

    fn cut(&self, v: &Value) -> Value {
        const LIST: usize = 30;
        match v {
            Value::String(s) => {
                let many = s.chars().count();
                // (a file written in it is told by its start)
                let most = if s.contains(' ') { 400 } else { 160 };
                json!(self.hide(if many > most { s.chars().take(if s.contains(' ') { 400 } else { 60 }).chain(['…']).collect() } else { s.clone() }))
            }
            Value::Array(a) => Value::Array(a.iter().take(LIST).map(|v| self.cut(v)).chain((a.len() > LIST).then(|| json!(format!("… {}", a.len())))).collect()),
            Value::Object(o) => Value::Object(o.iter().map(|(k, v)| (k.clone(), self.cut(v))).collect()),
            v => v.clone(),
        }
    }
}

// ---------------------------------------------------------------- what is said beside a file

/// What an answer says of a file somewhere else in it.
#[derive(Clone, Debug, Default, PartialEq)]
struct Near {
    mime: String,
    name: String,
    /// (a format's word that is a file's ending)
    ext: String,
    rate: Option<u32>,
    channels: Option<u16>,
}

/// The way to a value in an answer: the keys (a list's: `*`), and what it is in, the nearest first.
fn way_to<'a>(root: &'a Value, to: &Value) -> Option<(Vec<String>, Vec<&'a Map<String, Value>>)> {
    if std::ptr::eq(root, to) {
        return Some(Default::default());
    }
    match root {
        Value::Object(o) => o.iter().find_map(|(k, v)| {
            let (mut path, mut of) = way_to(v, to)?;
            path.insert(0, k.replace('.', "\\."));
            of.push(o);
            Some((path, of))
        }),
        Value::Array(a) => a.iter().find_map(|v| {
            let (mut path, of) = way_to(v, to)?;
            path.insert(0, "*".into());
            Some((path, of))
        }),
        _ => None,
    }
}

impl Near {
    /// What is beside it, then beside what it is in (`extra_info: {audio_format, audio_sample_rate}`; not what is said in
    /// there of another file).
    fn of(chain: &[&Map<String, Value>]) -> Self {
        let mut n = Self::default();
        let other = |o: &Map<String, Value>| o.values().filter_map(Value::as_str).any(|s| s.len() >= 128 || s.starts_with("http") || s.starts_with("data:"));
        for (i, o) in chain.iter().enumerate() {
            n.read(o, i == 0);
            o.values().filter_map(Value::as_object).filter(|o| !other(o)).for_each(|o| n.read(o, false));
        }
        n
    }

    fn read(&mut self, o: &Map<String, Value>, own: bool) {
        for (k, v) in o {
            let k = k.chars().filter(char::is_ascii_alphanumeric).collect::<String>().to_lowercase();
            let s = v.as_str().map(str::trim).filter(|s| s.len() < 200).unwrap_or_default();
            let n = v.as_f64().or_else(|| s.parse().ok()).filter(|n| *n > 0.0);
            match k.as_str() {
                "mimetype" | "contenttype" | "mediatype" | "mime" | "type" if s.contains('/') && (own || k != "type") => {
                    if self.mime.is_empty() {
                        self.mime = s.to_owned();
                    }
                }
                "filename" | "name" if own && ending(s).is_some() => self.name = s.to_owned(),
                "samplerate" | "sampleratehz" | "sampleratehertz" | "samplingrate" | "audiosamplerate" => self.rate = self.rate.or(n.map(|n| n as u32)),
                "channels" | "channelcount" | "numchannels" | "audiochannel" | "audiochannels" => self.channels = self.channels.or(n.map(|n| n as u16)),
                "encoding" | "audioencoding" | "codec" | "extension" | "ext" | "filetype" => self.format(s),
                k if k.ends_with("format") => self.format(s),
                _ => {}
            }
        }
    }

    /// A word for a format: `mp3_44100_128`, `pcm_s16le`, `ulaw_8000`, `audio/wav`, `glb`.
    fn format(&mut self, s: &str) {
        if s.is_empty() || !self.ext.is_empty() {
            return;
        }
        if s.contains('/') {
            if self.mime.is_empty() {
                self.mime = s.to_owned();
            }
            return;
        }
        let s = s.to_lowercase();
        let bits: Vec<&str> = s.split(|c: char| !c.is_ascii_alphanumeric()).filter(|b| !b.is_empty()).collect();
        let has = |of: &[&str]| bits.iter().any(|b| of.contains(b));
        let (ext, mime) = match () {
            () if has(&["ulaw", "mulaw", "pcmu"]) || s.contains("mu-law") || s.contains("u-law") => ("ulaw", "audio/basic"),
            () if has(&["alaw", "pcma"]) || s.contains("a-law") => ("alaw", "audio/x-alaw-basic"),
            () if has(&["l16", "lpcm", "linear16", "linearpcm", "s16le"]) || s.starts_with("pcm") => ("pcm", "audio/pcm"),
            () => match bits.first().copied() {
                Some(e) if known(e) => (e, ""),
                _ => return,
            },
        };
        self.ext = ext.to_owned();
        if self.mime.is_empty() {
            self.mime = mime.to_owned();
        }
        self.rate = self.rate.or(bits.iter().filter_map(|b| b.parse().ok()).find(|n| (4000..=384_000).contains(n)));
    }

    /// Whether it says that something is a file (and not words).
    fn says(&self) -> bool {
        let m = self.mime.to_lowercase();
        !self.ext.is_empty() || !self.name.is_empty() || (!m.is_empty() && !m.starts_with("text/") && !m.contains("json"))
    }

    /// What a file is, by all that is said of it (`mime`, `name`: with it).
    fn tell(&self, bytes: Vec<u8>, mime: &str, name: &str) -> Told {
        if mime.contains("json") || ending(name).as_deref() == Some("json") {
            if let Some(t) = serde_json::from_slice(&bytes).ok().and_then(|v| formats::tell_json(&v)) {
                return t;
            }
        }
        let vague = mime.is_empty() || mime.contains("octet-stream") || mime.contains("binary") || mime.contains("download");
        let own = format!("x.{}", self.ext);
        let name = match () {
            () if ending(name).is_some() => name,
            () if !self.name.is_empty() => &self.name,
            () if !self.ext.is_empty() => &own,
            () => name,
        };
        formats::tell(bytes, &Hint { mime: if vague && !self.mime.is_empty() { &self.mime } else { mime }, name, rate: self.rate, channels: self.channels })
    }
}

/// Whether a word is what files are called at their end.
fn known(e: &str) -> bool {
    formats::ty_of(e, &[]) != graph::Ty::File || ["zip", "pdf", "svg", "srt", "vtt", "step", "stp", "csv", "docx", "pptx", "xlsx", "gltf"].contains(&e)
}

/// How a file is written in a text of an answer.
#[derive(Clone, Copy, PartialEq)]
enum Way {
    /// `data:image/png;base64,…`
    Data,
    /// A format that is words itself (a BVH, an SVG).
    Words,
    Hex,
    Base64,
}

/// Whether a file is written in a text (`key`: what it stands under), and how: something known by its first bytes, or
/// what is said beside it.
fn way(s: &str, key: &str, near: &dyn Fn() -> Near) -> Option<Way> {
    if s.starts_with("data:") {
        return s[..s.len().min(200)].contains(',').then_some(Way::Data);
    }
    let start = s.get(..s.len().min(400)).unwrap_or_default();
    if start.contains([' ', '<', '\n']) && formats::sniff(s.as_bytes()).is_some_and(|e| ["svg", "bvh", "ply", "step", "dae", "gltf", "xml"].contains(&e)) {
        return Some(Way::Words);
    }
    let head = s.get(..64)?;
    if !s.bytes().all(|b| b.is_ascii_alphanumeric() || b"+/-_=\r\n".contains(&b)) {
        return None;
    }
    let hex = s.len() % 2 == 0 && s.bytes().all(|b| b.is_ascii_hexdigit());
    if hex && unhexed(head).is_some_and(|b| formats::sniff(&b).is_some()) {
        return Some(Way::Hex);
    }
    if base64(head).is_some_and(|b| formats::sniff(&b).is_some()) {
        return Some(Way::Base64);
    }
    let key = key.to_lowercase();
    let holds = ["data", "base64", "b64", "bytes", "audio", "sound", "speech", "content", "image", "video", "file", "mesh", "model", "delta", "chunk"].iter().any(|w| key.contains(w));
    (holds && s.len() >= 128 && near().says()).then_some(if hex { Way::Hex } else { Way::Base64 })
}

fn unhexed(s: &str) -> Option<Vec<u8>> {
    (0..s.len() / 2).map(|i| u8::from_str_radix(s.get(i * 2..i * 2 + 2)?, 16).ok()).collect()
}

/// The file written in a text, and its type where that is said in it.
fn opened(s: &str, way: Way) -> Option<(Vec<u8>, String)> {
    let plain = |b: Option<Vec<u8>>| Some((b?, String::new()));
    match way {
        Way::Data => {
            let (head, data) = s.strip_prefix("data:")?.split_once(',')?;
            match head.strip_suffix(";base64") {
                Some(mime) => Some((base64(data)?, mime.to_owned())),
                None => Some((unescaped(data), head.to_owned())),
            }
        }
        Way::Words => plain(Some(s.as_bytes().to_vec())),
        Way::Hex => plain(unhexed(s)),
        Way::Base64 => plain(base64(s)),
    }
}

// ---------------------------------------------------------------- what it made

/// The results of the last answer: where the user said each is, else what is a file in it, else its words.
fn take(w: &mut Writer, last: Reply, headers: &[(String, String)], tell: &Tell) -> Result<Vec<Piece>, String> {
    tell("saving", -1.0);
    let call = w.call;
    let outputs = w.outputs();
    let heard = Heard::of(&last);
    if outputs.is_empty() {
        return usual(call, &last, &heard).map(|v| v.into_iter().map(|p| of_output(p, 0)).collect());
    }
    w.answers.splice(0..0, heard.json().cloned());
    let (mut out, mut wrong) = (Vec::new(), None);
    for (k, o) in outputs.iter().enumerate() {
        let made = if asks(&o.at) {
            let l = line(&o.at);
            w.next(l.path).and_then(|(url, trusted)| {
                let r = sent(call, l.method, &url, trusted, headers, &w.next_body(l.body)?, tell)?;
                usual(call, &r, &Heard::of(&r))
            })
        } else if names_in(&o.at).next().is_some() {
            w.put(&o.at, To::Plain).map(|s| vec![words_of(call, s)])
        } else {
            at_place(call, &last, &heard, &o.at).and_then(|v| if v.is_empty() { Err(format!("它的回答里没有 {}：{}", o.at, brief(&last))) } else { Ok(v) })
        };
        // (what one of them has not, the others may)
        match made {
            Ok(v) => out.extend(v.into_iter().map(|p| of_output(p, k))),
            Err(e) if e == CANCELLED => return Err(e),
            Err(e) => wrong = wrong.or(Some(e)),
        }
    }
    match wrong {
        Some(e) if out.is_empty() => Err(e),
        _ => Ok(out),
    }
}

fn of_output(p: Piece, k: usize) -> Piece {
    Piece { out: k * 2 + p.out, ..p }
}

/// A text it made (a key that came back in it is taken out).
fn words_of(call: &Call, s: String) -> Piece {
    Piece { out: 1, ext: Some("txt".into()), bytes: call.hide(s).into_bytes(), ..Piece::default() }
}

fn file_of(t: Told, from: Option<String>) -> Piece {
    Piece { ext: Some(t.ext), bytes: t.bytes, from, ..Piece::default() }
}

/// What is at a place of an answer.
fn at_place(call: &Call, r: &Reply, heard: &Heard, place: &str) -> Result<Vec<Piece>, String> {
    // (each of what came bit by bit, or in parts, is asked by itself: as one of a list it may be written too)
    let place = match heard {
        Heard::Events(_) | Heard::Parts(_) => match dotted(place).strip_prefix('*') {
            Some(rest) => &place[place.len() - rest.trim_start_matches('.').len()..],
            None => place,
        },
        _ => place,
    };
    let whole = dotted(place).is_empty();
    match heard {
        Heard::Json(v) => pieces(call, v, found(v, place)),
        Heard::Events(all) if whole => usual(call, r, &Heard::Events(all.clone())),
        Heard::Events(all) => joined_up(call, &all.iter().flat_map(|e| found(e, place).into_iter().map(move |v| (e, v))).collect::<Vec<_>>()),
        Heard::Parts(all) => {
            let mut out = Vec::new();
            for (name, r) in all {
                if whole || *name == place {
                    out.extend(usual(call, r, &Heard::of(r))?);
                } else if !r.json.is_null() {
                    out.extend(pieces(call, &r.json, found(&r.json, place))?);
                }
            }
            Ok(out)
        }
        Heard::File if whole => usual(call, r, heard),
        Heard::File => Ok(Vec::new()),
    }
}

fn pieces(call: &Call, root: &Value, all: Vec<&Value>) -> Result<Vec<Piece>, String> {
    let mut out = Vec::new();
    for v in all {
        piece(call, root, v, &mut out)?;
    }
    Ok(out)
}

/// A value of an answer: the file at an address or written in it, else its words.
fn piece(call: &Call, root: &Value, v: &Value, out: &mut Vec<Piece>) -> Result<(), String> {
    let s = match v {
        Value::String(s) => s.trim(),
        Value::Null => return Ok(()),
        Value::Array(_) | Value::Object(_) => {
            if let Some(t) = formats::tell_json(v) {
                out.push(file_of(t, None));
                return Ok(());
            }
            let files = spots(v);
            match v {
                Value::Array(a) if a.iter().all(|x| !x.is_object() && !x.is_array()) => return a.iter().try_for_each(|x| piece(call, root, x, out)),
                _ if !files.is_empty() => return files.into_iter().try_for_each(|x| piece(call, root, x, out)),
                _ => out.push(words_of(call, serde_json::to_string_pretty(v).unwrap_or_default())),
            }
            return Ok(());
        }
        v => {
            out.push(words_of(call, v.to_string()));
            return Ok(());
        }
    };
    let (path, chain) = way_to(root, v).unwrap_or_default();
    let near = Near::of(&chain);
    if let Some(url) = address_in(call, s) {
        // (a file on the provider's own host may ask for the key; no other host is given it)
        let own = host(&url).is_some() && host(&url) == host(&call.g.via.base);
        let r = fetched(call, &url, own)?;
        let from = (s.starts_with("https://") && !own).then(|| s.to_owned());
        out.push(file_of(near.tell(r.bytes, &r.mime, if ending(&r.name).is_some() { &r.name } else { s }), from));
        return Ok(());
    }
    let key = path.iter().rev().find(|k| *k != "*").map_or("", String::as_str);
    if let Some((bytes, mime)) = way(s, key, &|| near.clone()).and_then(|w| opened(s, w)) {
        out.push(file_of(near.tell(bytes, &mime, ""), None));
        return Ok(());
    }
    // (JSON in a text: a skeleton may be handed on so)
    if s.starts_with(['{', '['])
        && let Some(t) = serde_json::from_str(s).ok().and_then(|v| formats::tell_json(&v))
    {
        out.push(file_of(t, None));
        return Ok(());
    }
    out.push(words_of(call, s.to_owned()));
    Ok(())
}

/// The address a text is, whole (one on the provider's host may be only its path).
fn address_in<'a>(call: &Call, s: &'a str) -> Option<Cow<'a, str>> {
    if s.contains(char::is_whitespace) {
        return None;
    }
    if s.starts_with("https://") || s.starts_with("http://") {
        return Some(Cow::Borrowed(s));
    }
    (s.starts_with('/') && !s.starts_with("//") && s.len() < 2000 && ending(s).is_some()).then(|| Cow::Owned(format!("{}{s}", origin(&call.g.via.base))))
}

/// A result's file with what is said of it as it comes: its type, its name (else its address).
fn fetched(call: &Call, url: &str, own: bool) -> Result<Reply, String> {
    let mut tries = 0;
    loop {
        let r = if own {
            let r = call.send("GET", url, &[], Body::None, true, "", FILE_MOST, "").map_err(String::from);
            r.and_then(|r| if (200..300).contains(&r.status) { Ok(r) } else { Err(format!("HTTP {}", r.status)) })
        } else {
            open_file(url)
        };
        match r {
            Ok(r) => return Ok(r),
            // (a large one may not be ready at once)
            Err(_) if tries < 5 => {
                tries += 1;
                call.rest(2f64.powi(tries))?;
            }
            Err(e) => return Err(format!("结果下载不了：{e}")),
        }
    }
}

/// A file at an address anyone may ask.
fn open_file(url: &str) -> Result<Reply, String> {
    let agent = net::agent_to(FILE_MOST);
    let mut to = url.to_owned();
    for _ in 0..8 {
        let mut r = agent.get(&to).header("user-agent", concat!("korat/", env!("CARGO_PKG_VERSION"))).call().map_err(net::describe)?;
        let status = r.status().as_u16();
        let head = |k: &str| r.headers().get(k).and_then(|v| v.to_str().ok()).unwrap_or_default().to_owned();
        let on = head("location");
        if (300..400).contains(&status) && !on.is_empty() {
            to = match () {
                () if on.starts_with("//") => format!("https:{on}"),
                () if on.starts_with('/') => format!("{}{on}", origin(&to)),
                () => on,
            };
            continue;
        }
        if !(200..300).contains(&status) {
            return Err(format!("HTTP {status}"));
        }
        let (mime, name) = (head("content-type").to_lowercase(), file_name(&head("content-disposition")));
        let bytes = r.body_mut().with_config().limit(ANSWER_MOST * 4).read_to_vec().map_err(net::describe)?;
        return Ok(Reply { status, bytes, mime, name: if name.is_empty() { to } else { name }, ..Reply::default() });
    }
    Err("HTTP 302".into())
}

/// The results of an answer nothing was said about.
fn usual(call: &Call, r: &Reply, heard: &Heard) -> Result<Vec<Piece>, String> {
    match heard {
        Heard::Json(v) => {
            if let Some(e) = refused(v) {
                return Err(e);
            }
            let files = spots(v);
            if !files.is_empty() {
                return pieces(call, v, files);
            }
            let posed = posed(v);
            if !posed.is_empty() {
                return Ok(posed.into_iter().map(|t| file_of(t, None)).collect());
            }
            let said = SAID.iter().find_map(|p| {
                let s: Vec<&str> = found(v, p).into_iter().filter_map(Value::as_str).filter(|s| !s.is_empty()).collect();
                (!s.is_empty()).then(|| s.concat())
            });
            Ok(vec![words_of(call, said.unwrap_or_else(|| serde_json::to_string_pretty(v).unwrap_or_default()))])
        }
        Heard::Events(all) => {
            if let Some(e) = all.iter().find_map(refused) {
                return Err(e);
            }
            // (files: the last that says where they are; one that comes in pieces, under one key)
            let there = all.iter().rev().map(|e| (e, spots(e))).find(|(_, s)| s.iter().any(|v| v.as_str().is_some_and(|s| address_in(call, s.trim()).is_some())));
            if let Some((e, files)) = there {
                return pieces(call, e, files);
            }
            let first = all.iter().find_map(|e| spots(e).first().and_then(|v| way_to(e, v)));
            let place = first.map(|(p, _)| p.join(".")).or_else(|| all.iter().find_map(raw_sound));
            if let Some(p) = place {
                return joined_up(call, &all.iter().flat_map(|e| at(e, &p).into_iter().map(move |v| (e, v))).collect::<Vec<_>>());
            }
            for p in SAID_IN_BITS {
                let bits: Vec<_> = all.iter().flat_map(|e| found(e, p).into_iter().map(move |v| (e, v))).filter(|(_, v)| v.is_string()).collect();
                if !bits.is_empty() {
                    return joined_up(call, &bits);
                }
            }
            Ok(vec![words_of(call, serde_json::to_string_pretty(all).unwrap_or_default())])
        }
        Heard::Parts(all) => {
            // (what it says of them, only where that is all)
            let files: Vec<&(String, Reply)> = all.iter().filter(|(_, r)| r.json.is_null() && !r.mime.starts_with("text/")).collect();
            let of = if files.is_empty() { all.iter().collect() } else { files };
            let mut out = Vec::new();
            for (_, r) in of {
                out.extend(usual(call, r, &Heard::of(r))?);
            }
            if out.is_empty() { Err("它没给出结果".into()) } else { Ok(out) }
        }
        Heard::File => {
            if r.bytes.is_empty() {
                return Err("它没给出结果".into());
            }
            let words = r.mime.is_empty() || r.mime.starts_with("text/") || r.mime.contains("json") || r.mime.contains("xml");
            let named = ending(&r.name).is_some_and(|e| !["txt", "json", "md", "html"].contains(&e.as_str()));
            if words
                && !named
                && formats::sniff(&r.bytes).is_none()
                && let Ok(s) = std::str::from_utf8(&r.bytes)
            {
                return Ok(vec![words_of(call, s.to_owned())]);
            }
            Ok(vec![file_of(Near::default().tell(r.bytes.clone(), &r.mime, &r.name), None)])
        }
    }
}

/// Where an answer's words are.
const SAID: &[&str] = &["choices.0.message.content", "output_text", "output.*.content.*.text", "content.*.text", "candidates.0.content.parts.*.text", "text"];
/// Where each bit of them is, of one that comes bit by bit.
const SAID_IN_BITS: &[&str] = &["choices.0.delta.content", "choices.0.message.content", "choices.0.text", "delta.text", "candidates.0.content.parts.*.text", "message.content", "response", "token.text", "delta", "data.text", "text", "content"];

/// What went wrong, of an answer that went well.
fn refused(v: &Value) -> Option<String> {
    let e = v.get("error").filter(|e| e.is_object() || e.as_str().is_some_and(|s| !s.is_empty()))?;
    Some(found(e, "message").first().map(|v| text(v)).unwrap_or_else(|| text(e)))
}

/// The things in an answer that are no texts but results by themselves (a skeleton's points).
fn posed(v: &Value) -> Vec<Told> {
    if let Some(t) = formats::tell_json(v) {
        return vec![t];
    }
    match v {
        Value::Object(o) => o.values().flat_map(posed).collect(),
        Value::Array(a) => a.iter().take(256).flat_map(posed).collect(),
        _ => Vec::new(),
    }
}

/// Where the sound is in an event that says nothing of what kind it is: raw samples, by their key.
fn raw_sound(e: &Value) -> Option<String> {
    fn walk(v: &Value, path: &mut Vec<String>) -> Option<String> {
        match v {
            Value::Object(o) => o.iter().find_map(|(k, v)| {
                path.push(k.replace('.', "\\."));
                let r = walk(v, path);
                path.pop();
                r
            }),
            Value::Array(a) => a.iter().find_map(|v| {
                path.push("*".into());
                let r = walk(v, path);
                path.pop();
                r
            }),
            Value::String(s) => (s.len() >= 128 && path.iter().any(|k| k.to_lowercase().contains("audio")) && !s.contains(' ') && base64(s).is_some()).then(|| path.join(".")),
            _ => None,
        }
    }
    walk(e, &mut Vec::new())
}

/// The values at one place of what came bit by bit: texts one after another, a file in pieces put together (one that
/// comes whole each time, better and better: the last), addresses each.
fn joined_up(call: &Call, all: &[(&Value, &Value)]) -> Result<Vec<Piece>, String> {
    let mut out = Vec::new();
    let texts: Option<Vec<&str>> = all.iter().map(|(_, v)| v.as_str()).collect();
    let Some(texts) = texts.filter(|t| t.len() > 1 && t.iter().all(|s| address_in(call, s.trim()).is_none())) else {
        for (e, v) in all {
            piece(call, e, v, &mut out)?;
        }
        return Ok(out);
    };
    // (some say it all once more at the end)
    fn once<T: PartialEq + Clone>(all: Vec<Vec<T>>) -> Vec<T> {
        let (last, before) = all.split_last().expect("more than one");
        let sum: usize = before.iter().map(Vec::len).sum();
        if sum > 0 && last.len() >= sum && before.concat() == last[..sum] { last.clone() } else { all.concat() }
    }
    let ways: Vec<_> = all.iter().map(|(e, v)| (way_to(e, v).unwrap_or_default(), *v)).collect();
    let near = ways.iter().map(|((_, chain), _)| Near::of(chain)).find(Near::says).unwrap_or_default();
    let key = ways[0].0.0.iter().rev().find(|k| *k != "*").cloned().unwrap_or_default();
    let how = texts.iter().find_map(|s| way(s.trim(), &key, &|| near.clone())).or_else(|| raw_sound(all[0].0).is_some_and(|p| at(all[0].0, &p).first().is_some_and(|v| std::ptr::eq(*v, all[0].1))).then_some(Way::Base64));
    let Some(how) = how.filter(|h| *h != Way::Words) else {
        return Ok(vec![words_of(call, String::from_utf8_lossy(&once(texts.iter().map(|s| s.as_bytes().to_vec()).collect())).into_owned())]);
    };
    let opened: Vec<(Vec<u8>, String)> = texts.iter().filter_map(|s| opened(s.trim(), how)).collect();
    let mime = opened.first().map(|(_, m)| m.clone()).unwrap_or_default();
    let mut files: Vec<Vec<u8>> = opened.into_iter().map(|(b, _)| b).collect();
    // (sounds have a mark at each of their frames: no sign of a whole one)
    let whole = |b: &Vec<u8>| formats::sniff(b).is_some_and(|e| !["mp3", "aac", "ogg", "opus", "adts"].contains(&e));
    let bytes = match files.len() {
        0 => return Ok(out),
        1 => files.remove(0),
        _ if files[1..].iter().any(whole) => files.into_iter().rev().find(whole).unwrap_or_default(),
        _ => once(files),
    };
    let near = if near.says() || formats::sniff(&bytes).is_some() { near } else { Near { mime: "audio/pcm".into(), ..near } };
    out.push(file_of(near.tell(bytes, &mime, ""), None));
    Ok(out)
}

/// The files in an answer: of its addresses and what is written in it, those of the most telling kind (a model before
/// the pictures of it, a video before its cover).
fn spots(root: &Value) -> Vec<&Value> {
    struct Seen<'a> {
        all: Vec<(u8, &'a str, &'a Value)>,
        chain: Vec<&'a Map<String, Value>>,
    }
    fn walk<'a>(v: &'a Value, key: &str, to: &mut Seen<'a>) {
        match v {
            Value::Object(o) => {
                to.chain.insert(0, o);
                o.iter().for_each(|(k, x)| walk(x, &k.to_lowercase(), to));
                to.chain.remove(0);
            }
            Value::Array(a) => a.iter().for_each(|x| walk(x, key, to)),
            Value::String(s) => {
                let s = s.trim();
                if let Some(n) = telling(s, key, &|| Near::of(&to.chain))
                    && !to.all.iter().any(|(_, x, _)| *x == s)
                {
                    to.all.push((n, s, v));
                }
            }
            _ => {}
        }
    }
    let mut to = Seen { all: Vec::new(), chain: Vec::new() };
    walk(root, "", &mut to);
    let most = to.all.iter().map(|(n, ..)| *n).max().unwrap_or(0);
    let mut best: Vec<(&str, &Value)> = to.all.into_iter().filter(|(n, ..)| *n == most).map(|(_, s, v)| (s, v)).collect();
    // (one model in many formats: the most complete one)
    if let Some(e) = ENDINGS_MESH.iter().find(|e| best.iter().any(|(s, _)| ending(s).as_deref() == Some(e))) {
        best.retain(|(s, _)| ending(s).as_deref() == Some(e));
    }
    best.into_iter().map(|(_, v)| v).collect()
}

/// How surely a text of an answer is a result's file (None: it is none).
fn telling(s: &str, key: &str, near: &dyn Fn() -> Near) -> Option<u8> {
    let names = |of: &[&str]| of.iter().any(|w| key.contains(w));
    let small = names(&["thumb", "cover", "preview", "poster", "avatar", "icon", "logo"]);
    if !(s.starts_with("https://") || s.starts_with("http://")) {
        return way(s, key, near).map(|_| if small { 1 } else { 4 });
    }
    let is = |of: &[&str]| ending(s).is_some_and(|e| of.contains(&e.as_str()));
    let n = match () {
        () if s.contains(char::is_whitespace) => return None,
        () if is(ENDINGS_MESH) || is(&["splat", "spz", "ksplat", "sog", "bvh"]) => 6,
        () if is(&["mp4", "mov", "webm", "mkv", "m4v"]) => 5,
        () if is(&["mp3", "wav", "flac", "m4a", "ogg", "opus", "aac"]) => 4,
        () if is(&["png", "jpg", "jpeg", "webp", "gif", "avif"]) => 3,
        () if is(&["zip", "pdf", "mid", "midi", "svg", "step", "stp", "srt", "vtt"]) => 3,
        // (an address that does not say what it is: by what it is called, not one to ask at)
        () if names(&["status", "response", "cancel", "webhook", "callback", "stream", "polling", "docs", "homepage", "website"]) || ["get", "self", "web", "href", "link"].contains(&key) => return None,
        () if names(&["video"]) => 5,
        () if names(&["audio", "music", "song"]) => 4,
        () if names(&["url", "uri", "image", "output", "result", "file", "download", "sample"]) => 2,
        () => return None,
    };
    Some(if small { 1 } else { n })
}

#[cfg(test)]
#[path = "custom_tests.rs"]
mod tests;
