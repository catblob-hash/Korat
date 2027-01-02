//! The node library a backend gave (`docs/node-protocol.md`), read. Each definition is read by itself: one that cannot be, or that asks for what
//! this app does not have, is still a kind of node, which says what it lacks ([`Def::lost`]). What was read stays for good: a library is
//! read once a version of a backend.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{LazyLock, Mutex, RwLock};
#[cfg(test)]
use std::sync::OnceLock;

use serde_json::{Value, json};

use super::ability::{self, Ability};
use super::defs::*;
use super::rules::Expr;
use super::{before, n_custom, shapes};
use crate::media::catalog::Catalog;

/// The protocol this app speaks.
pub const PROTOCOL: u64 = 1;

pub struct Type {
    pub name: &'static str,
    /// Its wires' colour in the dark and in the light, where the library says.
    pub color: Option<(u32, u32)>,
}

/// A list of model files as the side panel shows it, and the loader a file of it goes to.
pub struct Files {
    pub list: &'static str,
    pub name: &'static str,
    pub node: Op,
    /// Which of the list's files are meant (`it`; none said: all).
    pub of: Option<&'static Expr>,
}

impl Files {
    /// Whether a file of its list is one of these.
    pub fn has(&self, entry: &Value) -> bool {
        self.of.is_none_or(|e| e.holds_for(entry))
    }
}

/// A workflow that comes with the library.
pub struct Made {
    /// What it is listed under: the plugin it is of, or 官方.
    pub group: &'static str,
    pub title: &'static str,
    /// Of Korat's own: the model it runs.
    pub about: &'static str,
    /// A workflow file.
    pub file: Value,
}

pub struct Library {
    /// What `/studio/info` calls it ("": none yet).
    pub id: String,
    pub defs: Vec<Def>,
    at: HashMap<&'static str, usize>,
    pub categories: Vec<&'static str>,
    pub types: BTreeMap<&'static str, Type>,
    pub files: Vec<Files>,
    pub families: Value,
    pub sets: Value,
    /// Its texts in other languages: {language: {text: text}}.
    pub words: Value,
    /// The names its kinds had before.
    pub was: HashMap<&'static str, &'static str>,
    /// What a new tab starts with: a workflow file.
    pub starter: Value,
    /// Workflows that come with it: Korat's own, and its plugins'.
    pub workflows: Vec<Made>,
    /// The models behind APIs and who runs them.
    pub api: &'static Catalog,
    /// Files among the backend's plugins that are none: which, and why.
    pub wrong: Vec<(String, String)>,
    /// The addresses outside Korat's list that plugins ask or link to, by the plugins.
    pub outside: BTreeMap<String, Vec<String>>,
    /// The plugins its nodes are of, and their versions.
    pub plugins: BTreeMap<String, String>,
    /// Nodes that keep the names they had before they were a plugin's, and whose they are.
    pub moved: BTreeMap<String, String>,
    /// The model files it knows where to find, by their names.
    pub models: HashMap<String, korat_plugin_host::source::Model>,
}

// ---------------------------------------------------------------- the one in use

static ACTIVE: LazyLock<RwLock<&'static Library>> = LazyLock::new(|| RwLock::new(Box::leak(Box::new(Library::none()))));

thread_local! {
    /// This thread's own library ([`with`]), a test's.
    pub static MINE: std::cell::Cell<Option<&'static Library>> = const { std::cell::Cell::new(None) };
}

/// Does something with another library than the one in use, on this thread: reads a workflow of another instance.
pub fn with<T>(l: &'static Library, f: impl FnOnce() -> T) -> T {
    let was = MINE.replace(Some(l));
    let made = f();
    MINE.set(was);
    made
}

/// The library of the instance that is open (of the last one, while there is none).
pub fn active() -> &'static Library {
    if let Some(l) = MINE.get() {
        return l;
    }
    #[cfg(test)]
    {
        static FIRST: OnceLock<&'static Library> = OnceLock::new();
        FIRST.get_or_init(|| read(&crate::demo::library(true)).expect("the library in backend/nodes"))
    }
    #[cfg(not(test))]
    {
        *ACTIVE.read().unwrap_or_else(|p| p.into_inner())
    }
}

/// Puts another library in use. The graphs that are open have to be read anew (`file::renewed`).
pub fn activate(l: &'static Library) {
    #[cfg(test)]
    MINE.set(Some(l));
    *ACTIVE.write().unwrap_or_else(|p| p.into_inner()) = l;
}

/// A word kept for good, each once.
pub fn word(s: &str) -> &'static str {
    static WORDS: Mutex<Option<HashSet<&'static str>>> = Mutex::new(None);
    let mut held = WORDS.lock().unwrap_or_else(|p| p.into_inner());
    let words = held.get_or_insert_default();
    if let Some(w) = words.get(s) {
        return w;
    }
    let w: &'static str = s.to_owned().leak();
    words.insert(w);
    w
}

/// What a kind is made of: the library's, one of the shapes a node's text gives it, one of before, or a kind that is not there.
pub fn def(op: Op) -> &'static Def {
    let lib = active();
    if let Some(i) = lib.at.get(op.0) {
        return &lib.defs[*i];
    }
    if let Some(d) = shapes::def_of(op).or_else(|| n_custom::def_of(op)).or_else(|| before::def_of(op)).or_else(|| before::then::def_of(op.0)) {
        return d;
    }
    missing(op)
}

/// The kinds no library has, or whose definition cannot be read, as the files that have nodes of them tell their slots: by the library.
static MISSING: LazyLock<Mutex<HashMap<(usize, &'static str), &'static Def>>> = LazyLock::new(Default::default);
/// Between a missing kind's name and its slots.
const SLOTS: char = '\u{2}';
/// Before the number of a slot whose name nobody told.
const UNNAMED: char = '#';
const GONE: &str = "服务端没有这个节点";

fn missing(op: Op) -> &'static Def {
    let lib = active();
    let mut held = MISSING.lock().unwrap_or_else(|p| p.into_inner());
    held.entry((std::ptr::from_ref(lib) as usize, op.0)).or_insert_with(|| {
        let (key, slots) = op.0.split_once(SLOTS).unwrap_or((op.0, ""));
        let (ins, outs) = slots.split_once(SLOTS).unwrap_or((slots, ""));
        let list = |s: &str, out: bool| -> Vec<SlotDef> {
            // (what goes through one is not known: whatever a file wires to it stays)
            let one = |k: &str| SlotDef { optional: true, every: true, key: word(&if out { format!("{OUT}{k}") } else { k.to_owned() }), ..slot_of(word(k.trim_start_matches(UNNAMED)), Ty::Any) };
            s.split('\u{1}').filter(|k| !k.is_empty()).map(one).collect()
        };
        let mut d = match lib.at.get(key) {
            // (there, and not understood: what it says of itself)
            Some(i) => Def { op, ..lib.defs[*i].clone() },
            None => Def { key: word(key), title: word(key), lost: Some(lib.plugin_of(key).filter(|p| !lib.plugins.contains_key(*p)).map_or(GONE, |p| word(&format!("缺少插件 {p}")))), ..Def::bare(op) },
        };
        (d.inputs, d.outputs) = (list(ins, false), list(outs, true));
        d.widgets.clear();
        Box::leak(Box::new(d))
    })
}

/// What a file calls a slot it has no name of.
pub(super) fn unnamed(i: usize) -> String {
    format!("{UNNAMED}{}", i + 1)
}

/// Which slot is called so.
pub(super) fn unnamed_at(id: &str) -> Option<usize> {
    id.strip_prefix(UNNAMED)?.parse::<usize>().ok()?.checked_sub(1)
}

/// A kind the library does not have (or that this app cannot read), with the slots a file says a node of it has.
pub fn missing_op(key: &str, ins: &[String], outs: &[String]) -> Op {
    if ins.is_empty() && outs.is_empty() {
        return Op::named(key);
    }
    Op::named(&format!("{key}{SLOTS}{}{SLOTS}{}", ins.join("\u{1}"), outs.join("\u{1}")))
}

impl Library {
    /// The plugin a kind of node is of: its name stands before the point, but for those that were Korat's own.
    pub fn plugin_of<'a>(&'a self, key: &'a str) -> Option<&'a str> {
        self.moved.get(key).map(String::as_str).or_else(|| key.split_once('.').map(|k| k.0))
    }
}

/// Whether a kind is one no library has.
pub fn is_missing(op: Op) -> bool {
    def(op).lost.is_some() && !active().at.contains_key(op.0)
}

// ---------------------------------------------------------------- reading

fn leak<T>(v: Vec<T>) -> &'static [T] {
    Box::leak(v.into_boxed_slice())
}

fn expr(v: &Value) -> Result<&'static Expr, String> {
    let s = v.as_str().ok_or_else(|| format!("no expression: {v}"))?;
    Expr::read(s).map(|e| &*Box::leak(Box::new(e)))
}

/// `[[expression, x], …, x]`, or x alone.
fn told<T: Copy>(v: &Value, one: &dyn Fn(&Value) -> Option<T>) -> Result<Told<T>, String> {
    let bad = || format!("not understood: {v}");
    if let Some(x) = one(v) {
        return Ok((&[], x));
    }
    let (last, first) = v.as_array().and_then(|l| l.split_last()).ok_or_else(bad)?;
    let first = first.iter().map(|x| Ok((Expr::read(x[0].as_str().ok_or_else(bad)?)?, one(&x[1]).ok_or_else(bad)?))).collect::<Result<Vec<_>, String>>()?;
    Ok((leak(first), one(last).ok_or_else(bad)?))
}

fn text(v: &Value) -> Option<&'static str> {
    v.as_str().map(word)
}

fn texts(v: &Value) -> Option<&'static [&'static str]> {
    v.as_array()?.iter().map(text).collect::<Option<Vec<_>>>().map(leak)
}

/// Nothing is said that this app does not understand: what it leaves out could change what a node does. (`_…`: a remark an app may pass over.)
fn only(v: &Value, fields: &[&str]) -> Result<(), String> {
    match v.as_object().and_then(|o| o.keys().find(|k| !k.starts_with('_') && !fields.contains(&k.as_str()))) {
        Some(k) => Err(format!("unknown field {k}")),
        None => Ok(()),
    }
}

const NODE: &[&str] = &["key", "title", "category", "about", "icon", "width", "preview", "ends", "hidden", "was", "in", "out", "options", "written", "model", "gives", "says", "refuse", "renews", "anew", "steps", "between", "run"];
const SLOT: &[&str] = &["key", "name", "type", "optional", "more", "option", "show", "every", "insist", "takes", "as", "with"];
const OPTION: &[&str] = &[
    "key", "name", "kind", "lines", "min", "max", "step", "start", "of", "from", "auto", "fits", "fill", "strict", "called", "own", "start_by", "socket", "show", "advanced", "row", "opens", "on", "stages", "form", "link", "url",
];
const STEP: &[&str] = &["app", "backend", "service", "api", "as", "in", "with", "out", "plugin", "module", "bands", "whole", "net", "reads", "data", "model_files"];

/// An option as it is said, its choices from `src`.
fn widget(key: &'static str, label: &'static str, o: &Value, src: Option<Src>) -> Result<W, String> {
    let num = |k: &str, or: f64| o[k].as_f64().unwrap_or(or);
    let start = text(&o["start"]).unwrap_or("");
    Ok(match o["kind"].as_str().unwrap_or("") {
        "text" => W::Text { key, label, multiline: o["lines"] == true, def: start },
        "int" => W::Int { key, label, min: num("min", -NUM_MAX), max: num("max", NUM_MAX), step: num("step", 1.0), def: num("start", 0.0) },
        "seed" => W::Int { key, label, min: 0.0, max: num("max", SEED_MAX), step: 1.0, def: 0.0 },
        "float" => W::Float { key, label, min: num("min", -NUM_MAX), max: num("max", NUM_MAX), step: num("step", AS_WRITTEN), def: num("start", 0.0) },
        "choice" => W::Combo { key, label, src: src.ok_or_else(|| format!("{key} has no choices"))?, def: start },
        "toggle" => W::Toggle { key, label, def: o["start"] == true },
        "color" => W::Color { key, label, def: start },
        "button" => W::Button { key, label },
        "loras" => W::Loras { key, src: src.ok_or_else(|| format!("{key} has no choices"))? },
        k => return Err(format!("unknown kind of option {k}")),
    })
}

struct Reader<'a> {
    types: &'a BTreeMap<&'static str, Type>,
    /// The names in expressions: whether one reads what the node is wired to.
    reads_to: bool,
}

impl Reader<'_> {
    fn ty(&self, v: &Value) -> Result<Ty, String> {
        let k = v.as_str().unwrap_or("");
        CARRIED.iter().find(|x| x.0 == k).map(|x| x.1).or_else(|| self.types.get_key_value(k).map(|(k, _)| Ty::Held(k))).ok_or_else(|| format!("unknown type {v}"))
    }

    fn show(&mut self, v: &Value) -> Result<Option<&'static Expr>, String> {
        if v.is_null() {
            return Ok(None);
        }
        let e = expr(v)?;
        self.reads_to |= e.reads_to();
        Ok(Some(e))
    }

    /// The slots of one side; an output goes by the inputs, by their keys.
    fn slots(&mut self, v: &Value, ins: Option<&[SlotDef]>) -> Result<Vec<SlotDef>, String> {
        let mut out: Vec<SlotDef> = Vec::new();
        let input = |k: &Value| ins.unwrap_or(&[]).iter().position(|s| Some(s.key) == k.as_str()).ok_or_else(|| format!("no input {k}"));
        for s in v.as_array().into_iter().flatten() {
            let key = s["key"].as_str().filter(|k| !k.is_empty()).ok_or_else(|| format!("a slot without a key: {s}"))?;
            only(s, SLOT)?;
            let tys: Vec<Ty> = match &s["type"] {
                Value::Array(l) => l.iter().map(|t| self.ty(t)).collect::<Result<_, _>>()?,
                t => vec![self.ty(t)?],
            };
            let (ty, also) = tys.split_first().ok_or("a slot without a type")?;
            let (names, name) = if s["name"].is_null() { (&[][..], word(key)) } else { told(&s["name"], &text)? };
            let is = |k: &str| s[k] == true;
            let key = if ins.is_some() { word(&format!("{OUT}{key}")) } else { word(key) };
            if out.iter().any(|o| o.key == key) {
                return Err(format!("two slots {key}"));
            }
            out.push(SlotDef {
                optional: is("optional"),
                names,
                show: self.show(&s["show"])?,
                widget: text(&s["option"]),
                grow: is("more"),
                every: is("every"),
                insist: is("insist"),
                takes_file: self.show(&s["takes"])?,
                also: leak(also.to_vec()),
                follows: leak(s["as"].as_array().into_iter().flatten().map(input).collect::<Result<_, _>>()?),
                with: if s["with"].is_null() { None } else { Some(input(&s["with"])?) },
                key,
                ..slot_of(name, *ty)
            });
        }
        Ok(out)
    }

    fn source(&mut self, s: &str) -> Result<Src, String> {
        const KINDS: [&str; 5] = ["image", "video", "audio", "mesh", "file"];
        Ok(match s {
            "folders" => Src::Folders,
            "keys" => Src::Keys,
            s if s.starts_with("files.") => Src::Inputs(KINDS.into_iter().find(|k| s[6..] == **k).ok_or_else(|| format!("unknown files {s}"))?),
            s if s.starts_with("lines(v.") && s.ends_with(')') => Src::Lines(word(&s[8..s.len() - 1])),
            s => {
                let e = Expr::read(s)?;
                self.reads_to |= e.reads_to();
                Src::Said(Box::leak(Box::new(e)))
            }
        })
    }

    /// An option: what it is, and what is said of it besides.
    fn option(&mut self, o: &Value) -> Result<(W, More), String> {
        let key = text(&o["key"]).filter(|k| !k.is_empty()).ok_or_else(|| format!("an option without a key: {o}"))?;
        only(o, OPTION)?;
        let (names, label) = if o["name"].is_null() { (&[][..], key) } else { told(&o["name"], &text)? };
        let mut src = None;
        if let Some(s) = o["from"].as_str() {
            src = Some(self.source(s)?);
        } else if let Some(of) = texts(&o["of"]) {
            src = Some(Src::Fixed(of));
        }
        let w = widget(key, label, o, src)?;
        let own = match &o["own"] {
            Value::Null => None,
            v => {
                only(&v[1], &["name", "min", "max", "step", "start"])?;
                let mut is = o.clone();
                for (k, x) in v[1].as_object().into_iter().flatten() {
                    is[k] = x.clone();
                }
                Some(&*Box::leak(Box::new((Expr::read(v[0].as_str().ok_or("own without an expression")?)?, widget(key, text(&v[1]["name"]).unwrap_or(label), &is, src)?))))
            }
        };
        let opens = match o["opens"].as_str() {
            None => None,
            Some("upload") => Some(Opens::Upload),
            Some("pick") => Some(Opens::Pick),
            Some("precision") => Some(Opens::Precision),
            Some("layout") => Some(Opens::Layout),
            Some("regions") => Some(Opens::Regions),
            Some("link") => Some(Opens::Link),
            Some("marks") => Some(Opens::Marks),
            Some("path") => Some(Opens::Path),
            Some("request") => Some(Opens::Request),
            Some("address") => Some(Opens::Address),
            Some("mcp_address") => Some(Opens::McpAddress),
            Some(x) => return Err(format!("unknown editor {x}")),
        };
        let called = match &o["called"] {
            Value::Null => None,
            c => {
                let to: Vec<(&str, &str)> = c[1].as_object().into_iter().flatten().filter_map(|(k, v)| Some((word(k), text(v)?))).collect();
                Some(&*Box::leak(Box::new((Expr::read(c[0].as_str().unwrap_or(""))?, to))))
            }
        };
        let strict = match &o["strict"] {
            Value::Bool(true) => Some(expr(&json!("true"))?),
            Value::Null | Value::Bool(false) => None,
            e => Some(expr(e)?),
        };
        let lists = match src {
            Some(Src::Said(e)) => leak(e.lists().into_iter().map(word).collect()),
            _ => &[],
        };
        let is = |k: &str| o[k] == true;
        let url = match text(&o["url"]) {
            Some(u) if korat_plugin_host::address(u).is_none() => return Err(format!("{key}: no address of a page on the web")),
            u => u,
        };
        let auto_is = if o["auto"].is_string() { Some(expr(&o["auto"])?) } else { None };
        let row = o["row"].as_array().into_iter().flatten().map(|x| self.option(x)).collect::<Result<Vec<_>, _>>()?;
        Ok((w, More { key, names, show: self.show(&o["show"])?, advanced: is("advanced"), row: leak(row), auto_is, auto: is("auto") || auto_is.is_some(), fits: is("fits"), fill: is("fill"), strict, lists, called, own, start_by: self.show(&o["start_by"])?, opens, link: self.show(&o["link"])?, url, on: text(&o["on"]).unwrap_or(""), stages: texts(&o["stages"]).unwrap_or_default(), form: text(&o["form"]).unwrap_or("") }))
    }

    /// The parts a node and an ability have alike.
    pub fn parts(&mut self, d: &mut Def, v: &Value) -> Result<(), String> {
        d.inputs = self.slots(&v["in"], None)?;
        d.outputs = self.slots(&v["out"], Some(&d.inputs))?;
        let mut without = HashSet::new();
        for o in v["options"].as_array().into_iter().flatten() {
            let (w, more) = self.option(o)?;
            if d.widgets.iter().any(|x| x.key() == w.key()) {
                return Err(format!("two options {}", w.key()));
            }
            let socket = o["socket"].as_bool().unwrap_or(o["from"].is_null());
            if !socket {
                without.insert(w.key());
            }
            d.widgets.push(w);
            d.more.push(more);
        }
        // (the button that shows them comes behind the options, in front of the buttons that are always there)
        if d.more.iter().any(|m| m.advanced) {
            let at = d.widgets.iter().zip(&d.more).rposition(|(w, m)| m.advanced || !matches!(w, W::Button { .. })).map_or(0, |i| i + 1);
            d.widgets.insert(at, W::Button { key: REST, label: "高级" });
            d.more.insert(at, More::button(REST, Opens::Rest));
        }
        if let Some(at) = d.more.iter().position(|m| !m.row.is_empty()) {
            d.widgets.insert(at + 1, W::Button { key: EACH, label: "LoRA 选项…" });
            d.more.insert(at + 1, More::button(EACH, Opens::Loras));
        }
        if let Some(s) = d.inputs.iter().find_map(|s| s.widget.filter(|w| d.widget(w).is_none())) {
            return Err(format!("no option {s}"));
        }
        if let Some(w) = v["written"].as_object() {
            let key = text(&w["option"]).filter(|k| d.widget(k).is_some()).ok_or("the option names are written in is not there")?;
            d.written = Some(Written { key, formula: w.get("as").and_then(Value::as_str) == Some("expression"), ty: self.ty(&w["type"])?, optional: w.get("optional") == Some(&json!(true)) });
            // (what it starts with has names in it too)
            let first = shapes::first_inputs(d);
            d.inputs.splice(0..0, first);
        }
        sockets(d, &|k| without.contains(k));
        d.reads_to = self.reads_to;
        Ok(())
    }

    fn goes(&self, d: &Def, v: &Value) -> Result<Vec<Goes>, String> {
        let one = |s: &Value| {
            let s = s.as_str().unwrap_or("");
            Ok(match s.split_once('.') {
                None if s == "first" => Goes::First,
                None if s == "out" => Goes::Out,
                None if s == "kept" => Goes::Kept,
                Some(("v", k)) if d.widget(k).is_some() => Goes::Named(word(k)),
                Some(("family", f)) => Goes::Family(word(f)),
                Some(("in", k)) => Goes::In(d.inputs.iter().position(|s| s.key == k).ok_or_else(|| format!("no input {k}"))?),
                _ => return Err(format!("unknown model {s}")),
            })
        };
        v.as_array().into_iter().flatten().map(one).collect()
    }

    fn step(&self, d: &Def, v: &Value, before: &[(&str, &'static Ability)]) -> Result<Step, String> {
        let input = |k: &str| d.inputs.iter().position(|s| s.key == k);
        let comes = |s: &str| -> Result<Comes, String> {
            if let Some((step, out)) = s.split_once('.')
                && let Some(i) = before.iter().position(|b| b.0 == step)
            {
                return Ok(Comes::Step(i, out_of(&before[i].1.sig, out)?));
            }
            input(s).map(Comes::In).ok_or_else(|| format!("no input {s}"))
        };
        // (what goes into each of these inputs: as it is said, else the node's own of the name)
        let ins = |of: &[SlotDef]| -> Result<&'static [Option<Comes>], String> {
            if let Some(k) = v["in"].as_object().and_then(|o| o.keys().find(|k| !of.iter().any(|s| s.key == **k))) {
                return Err(format!("no input {k}"));
            }
            let one = |s: &SlotDef| match &v["in"][s.key] {
                Value::Null => Ok(input(s.key).map(Comes::In)),
                x => comes(x.as_str().unwrap_or("")).map(Some),
            };
            of.iter().map(one).collect::<Result<Vec<_>, String>>().map(leak)
        };
        if let Some(name) = v["app"].as_str() {
            let a = ability::of(name).ok_or_else(|| format!("unknown ability {name}"))?;
            let mut with = Vec::new();
            for (k, x) in v["with"].as_object().into_iter().flatten() {
                let w = a.sig.widget(k).ok_or_else(|| format!("{name} has no option {k}"))?;
                with.push((w.key(), match &x["option"] {
                    Value::Null => Given::Fixed(Box::leak(Box::new(x.clone()))),
                    o => Given::Option(o.as_str().and_then(|o| d.widget(o)).map(W::key).ok_or_else(|| format!("no option {o}"))?),
                }));
            }
            let outs = match &v["out"] {
                Value::Null => (0..a.sig.outputs.len()).collect(),
                l => l.as_array().into_iter().flatten().map(|k| out_of(&a.sig, k.as_str().unwrap_or(""))).collect::<Result<_, _>>()?,
            };
            return Ok(Step { does: Does::App(a.does), ins: ins(&a.sig.inputs)?, with: leak(with), outs: leak(outs) });
        }
        let plain = |does| Ok(Step { does, ins: ins(&d.inputs)?, with: &[], outs: &[] });
        if let Some(s) = v["service"].as_str() {
            return plain(Does::Service(match s {
                "gateway" => Service::Gateway,
                "llm" => Service::Llm,
                "tool" => Service::Tool,
                _ => return Err(format!("unknown service {s}")),
            }));
        }
        if v["api"] == "custom" {
            return plain(Does::Custom);
        }
        if let (Some(name), Some(module)) = (text(&v["plugin"]), text(&v["module"])) {
            let bands = v["bands"].as_u64().map(|b| b as u32);
            let whole = texts(&v["whole"]).unwrap_or_default().to_vec();
            let net = texts(&v["net"]).unwrap_or_default().to_vec();
            let reads = texts(&v["reads"]).unwrap_or_default().to_vec();
            let data = texts(&v["data"]).unwrap_or_default().to_vec();
            return plain(Does::Plugin(Box::leak(Box::new(crate::plugins::Function { module, name, bands, whole, net, reads, data, model_files: v["model_files"] == true }))));
        }
        let key = v["backend"].as_str().ok_or_else(|| format!("unknown step {v}"))?;
        plain(Does::Backend(word(key)))
    }

    fn node(&mut self, d: &mut Def, v: &Value) -> Result<(), String> {
        self.reads_to = false;
        self.parts(d, v)?;
        only(v, NODE)?;
        (d.goes_by, d.gives) = (self.goes(d, &v["model"])?, self.goes(d, &v["gives"])?);
        for (k, e) in v["says"].as_object().into_iter().flatten() {
            let e = Expr::read(e.as_str().unwrap_or(""))?;
            self.reads_to |= e.reads_to();
            d.says.push((word(k), e));
        }
        for r in v["refuse"].as_array().into_iter().flatten() {
            let e = Expr::read(r["if"].as_str().unwrap_or(""))?;
            self.reads_to |= e.reads_to();
            d.refuse.push((e, text(&r["say"]).ok_or("a refusal without words")?));
        }
        d.reads_to = self.reads_to;
        d.step_preview = text(&v["steps"]);
        let own = json!({"backend": d.key});
        let list = match &v["run"] {
            Value::Null => std::slice::from_ref(&own),
            Value::Array(l) => &l[..],
            one => std::slice::from_ref(one),
        };
        let mut before: Vec<(&str, &'static Ability)> = Vec::new();
        d.between = self.slots(&v["between"], None)?;
        for s in list {
            only(s, STEP)?;
            let step = self.step(d, s, &before)?;
            // (what the app can do comes first; then one step of another's, or a plugin's functions, one of them on the backend at most)
            let after = |f: fn(&Does) -> bool| d.steps.iter().any(|s| f(&s.does));
            match step.does {
                Does::App(_) if after(|x| !matches!(x, Does::App(_))) => return Err("what the app does comes before the rest".into()),
                Does::App(a) => before.push((s["as"].as_str().unwrap_or(""), ability::of(a.0).ok_or("no such ability")?)),
                Does::Plugin(_) if after(|x| !matches!(x, Does::App(_) | Does::Plugin(_) | Does::Backend(_))) => return Err("only the last step can be another's".into()),
                Does::Plugin(_) => {}
                Does::Backend(_) if after(|x| !matches!(x, Does::App(_) | Does::Plugin(_))) => return Err("one step at most is the backend's".into()),
                Does::Backend(_) => {}
                _ if after(|x| !matches!(x, Does::App(_))) => return Err("only the last step can be another's".into()),
                _ => {}
            }
            d.steps.push(step);
        }
        if !d.between.is_empty() && d.functions().next().is_none() {
            return Err("between is what a plugin's functions hand to each other".into());
        }
        if d.steps.is_empty() {
            return Err("it does nothing".into());
        }
        // (whoever the backend is: nothing of its user's gets into an address by a plugin's node, nor into whether there is one)
        if d.functions().next().is_some() && d.more.iter().any(|m| m.opens == Some(Opens::Link) && (m.url.is_none() || m.link.is_some() || m.show.is_some())) {
            return Err("a plugin's link is one written out".into());
        }
        // (one with the network: nothing gets to it but what is typed on it. It has no inputs, those behind its options among them)
        let net = d.functions().find(|f| !f.net.is_empty());
        if let Some(f) = net {
            let files = v["options"].as_array().into_iter().flatten().any(|o| !o["from"].is_null() || o["opens"] == "pick");
            if !d.inputs.is_empty() || files || d.written.is_some() || d.steps.len() != 1 || !d.between.is_empty() || !f.reads.is_empty() || f.bands.is_some() || !f.net.iter().all(|s| korat_plugin_host::base(s)) {
                return Err("a node with the network sees what is typed on it, and nothing else".into());
            }
            let mut hosts: Vec<&str> = Vec::new();
            for h in f.net.iter().filter_map(|s| korat_plugin_host::address(s)) {
                if !hosts.contains(&h) {
                    hosts.push(h);
                }
            }
            for (i, host) in hosts.into_iter().enumerate() {
                let key = word(&format!("_site {i}"));
                d.widgets.insert(i, W::Button { key, label: word(host) });
                d.more.insert(i, More::button(key, Opens::Site));
            }
        }
        Ok(())
    }
}

/// An output's key as the definition has it.
pub fn out_key(key: &str) -> &str {
    key.strip_prefix(OUT).unwrap_or(key)
}

fn out_of(sig: &Def, key: &str) -> Result<usize, String> {
    sig.outputs.iter().position(|s| s.key.strip_prefix(OUT) == Some(key)).ok_or_else(|| format!("no output {key}"))
}

/// What an ability takes and gives, as a definition has it.
pub(super) fn signature(v: &Value) -> Result<Def, String> {
    let mut d = Def::bare(Op(""));
    Reader { types: &BTreeMap::new(), reads_to: false }.parts(&mut d, v)?;
    Ok(d)
}

/// The kinds of `before/then.json`: as far as a file is read by them.
pub(super) fn of_before(v: &Value) -> Vec<Def> {
    let types: BTreeMap<&'static str, Type> = texts(&v["types"]).unwrap_or(&[]).iter().map(|t| (*t, Type { name: t, color: None })).collect();
    let engine = texts(&v["engine"]).unwrap_or(&[]);
    let one = |n: &Value| {
        let key = word(n["key"].as_str().unwrap_or(""));
        let mut d = Def { key, title: key, lost: Some(GONE), ..Def::bare(Op(key)) };
        Reader { types: &types, reads_to: false }.parts(&mut d, n).unwrap_or_else(|e| panic!("then.json: {key}: {e}"));
        if engine.contains(&key) {
            d.steps.push(Step { does: Does::Backend(key), ins: &[], with: &[], outs: &[] });
        }
        d
    };
    v["nodes"].as_array().into_iter().flatten().map(one).collect()
}

fn hex(v: &Value) -> Option<u32> {
    u32::from_str_radix(v.as_str()?.strip_prefix('#')?, 16).ok()
}

impl Library {
    /// No library: before the first backend was asked.
    fn none() -> Library {
        Library { id: String::new(), defs: vec![], at: HashMap::new(), categories: vec![], types: BTreeMap::new(), files: vec![], families: Value::Null, sets: Value::Null, words: Value::Null, was: HashMap::new(), starter: Value::Null, workflows: vec![], api: Box::leak(Box::default()), wrong: vec![], outside: BTreeMap::new(), plugins: BTreeMap::new(), moved: BTreeMap::new(), models: HashMap::new() }
    }

    pub fn op_of(&self, key: &str) -> Option<Op> {
        self.at.get(key).map(|i| self.defs[*i].op)
    }

    /// The first kind that does something by itself.
    pub fn that_does(&self, what: super::Do) -> Option<Op> {
        self.defs.iter().find(|d| d.ability() == Some(what) && !d.cat.is_empty()).map(|d| d.op)
    }

    pub fn service(&self, s: Service) -> Option<Op> {
        self.defs.iter().find(|d| d.does() == Does::Service(s)).map(|d| d.op)
    }
}

/// Reads a library. What is wrong with one definition is that definition's ([`Def::lost`]); an error is one of the whole.
pub fn read(v: &Value) -> Result<&'static Library, String> {
    let p = v["protocol"].as_u64().unwrap_or(0);
    if p != PROTOCOL {
        return Err(if p > PROTOCOL { "这个服务端比 app 新：更新 app".into() } else { "这个服务端太旧，没有节点库：更新服务端".to_owned() });
    }
    // Service nodes are owned by the client. Older libraries also provide them,
    // and can still attribute llm-serve to the language model plugin.
    let mut services = Vec::<Value>::new();
    let mut words = v["words"].clone();
    if v["categories"].as_array().is_some_and(|a| a.iter().any(|c| c == "服务")) {
        services = serde_json::from_str(include_str!("../../../backend/nodes/basic/service.json")).unwrap();
        let llm: Value = serde_json::from_str(include_str!("../../nodes/llm-serve.json")).unwrap();
        // Pre-loader libraries expose their model and sampling options on
        // the service itself. Keep those slots while connected to that API.
        let inline = v["nodes"].as_array().into_iter().flatten().any(|n| n["key"] == "llm-serve"
            && n["options"].as_array().into_iter().flatten().any(|o| o["key"] == "model"));
        if !inline {
            services.push(llm["node"].clone());
        }
        for (k, v) in llm["en"].as_object().unwrap() {
            words["en"][k] = v.clone();
        }
    }
    let mut types: BTreeMap<&'static str, Type> = v["types"].as_object().into_iter().flatten().map(|(k, t)| (word(k), Type { name: text(&t["name"]).unwrap_or(word(k)), color: hex(&t["color"][0]).zip(hex(&t["color"][1])) })).collect();
    if !services.is_empty() {
        types.entry("llm").or_insert(Type { name: "LLM", color: hex(&json!("#4FD8D2")).zip(hex(&json!("#08807B"))) });
    }
    let mut families = v["families"].clone();
    for (k, f) in families.as_object_mut().into_iter().flatten() {
        if let Some(f) = f.as_object_mut() {
            f.insert("key".into(), json!(k));
        }
    }
    let mut r = Reader { types: &types, reads_to: false };
    let mut defs: Vec<Def> = Vec::new();
    let client = |key: &str| services.iter().any(|n| n["key"] == key);
    for n in v["nodes"].as_array().into_iter().flatten().filter(|n| !client(n["key"].as_str().unwrap_or(""))).chain(&services) {
        let Some(key) = n["key"].as_str().filter(|k| !k.is_empty() && !k.contains(['\u{1}', '\u{2}'])) else { continue };
        let mut d = Def::bare(Op(word(key)));
        if defs.iter().any(|x| x.key == d.key) {
            continue;
        }
        let say = |k: &str| text(&n[k]);
        (d.title, d.blurb, d.icon) = (say("title").unwrap_or(d.key), say("about").unwrap_or(""), say("icon").unwrap_or("Box"));
        d.cat = if n["hidden"] == true { "" } else { say("category").unwrap_or("") };
        d.width = n["width"].as_f64().unwrap_or(280.0) as f32;
        (d.preview, d.output_node, d.renews, d.anew) = (n["preview"] == true, n["ends"] == true, !n["renews"].is_null(), n["anew"] == true);
        if let Err(e) = r.node(&mut d, n) {
            d.lost = Some(word(&format!("更新 app 后才能用（{e}）")));
            d.steps.clear();
        }
        #[cfg(feature = "phone")]
        if d.lost.is_none() {
            d.lost = crate::phone::cannot(&d);
        }
        defs.push(d);
    }
    // (as the categories stand: what is likeliest comes first where many are listed)
    let categories: Vec<&'static str> = v["categories"].as_array().into_iter().flatten().filter_map(text).collect();
    defs.sort_by_key(|d| categories.iter().position(|c| *c == d.cat).unwrap_or(usize::MAX));
    // (kept for good, as everything read here: the nodes have its words)
    let api: &'static Catalog = Box::leak(Box::new(crate::media::catalog::read(&v["api"])));
    super::n_api::defs(&mut defs, api);
    let at = defs.iter().enumerate().map(|(i, d)| (d.key, i)).collect::<HashMap<_, _>>();
    let files = v["files"].as_array().into_iter().flatten().filter_map(|f| Some(Files { list: text(&f["list"])?, name: text(&f["name"])?, node: Op(at.get_key_value(f["node"].as_str()?)?.0), of: if f["of"].is_null() { None } else { Some(expr(&f["of"]).ok()?) } })).collect();
    let id = v["id"].as_str().unwrap_or("").to_owned();
    let mut outside: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for d in &defs {
        let asks = d.functions().flat_map(|f| &f.net).filter(|s| !korat_plugin_host::sites::site(s));
        for s in asks.chain(d.more.iter().filter_map(|m| m.url.as_ref()).filter(|u| !korat_plugin_host::sites::page(u))) {
            let all = outside.entry(d.key.split('.').next().unwrap_or(d.key).to_owned()).or_default();
            if !all.iter().any(|x| x == s) {
                all.push((*s).to_owned());
            }
        }
    }
    let wrong = v["plugins_wrong"].as_array().into_iter().flatten().filter_map(|w| Some((w["file"].as_str()?.to_owned(), w["why"].as_str()?.to_owned()))).collect();
    let plugins = v["plugins"].as_array().into_iter().flatten().filter_map(|p| Some((p["name"].as_str()?.to_owned(), p["version"].as_str().unwrap_or("").to_owned()))).collect();
    let moved = v["moved"].as_object().into_iter().flatten().filter(|(k, _)| !matches!(k.as_str(), "gateway" | "llm-serve" | "mcp-tool")).filter_map(|(k, p)| Some((k.clone(), p.as_str()?.to_owned()))).collect();
    let mut models = HashMap::new();
    for m in v["models"].as_array().into_iter().flatten().filter_map(korat_plugin_host::source::Model::of).filter(|m| !m.sha256.is_empty()) {
        models.entry(m.name.clone()).or_insert(m);
    }
    let made = |w: &Value| {
        let file = w["workflow"].clone();
        super::is_workflow(&serde_json::to_vec(&file).ok()?).then_some(Made { group: text(&w["plugin"]).unwrap_or("官方"), title: text(&w["title"])?, about: text(&w["about"]).unwrap_or(""), file })
    };
    let workflows = v["workflows"].as_array().into_iter().flatten().filter_map(made).collect();
    let was = v["nodes"].as_array().into_iter().flatten().flat_map(|n| n["was"].as_array().into_iter().flatten().filter_map(|w| Some((text(w)?, text(&n["key"])?)))).collect();
    Ok(Box::leak(Box::new(Library { id, defs, at, categories, types, files, families, sets: v["sets"].clone(), words, was, starter: v["starter"].clone(), workflows, api, wrong, outside, plugins, moved, models })))
}
