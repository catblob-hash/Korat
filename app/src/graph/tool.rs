//! An MCP tool node: a piece of the graph called from outside. Its outputs are the parameters: each goes into some
//! node's input, and that input says what the parameter is (a widget's input: the widget's kind, range, choices and
//! value as the default; another input: its type). Its inputs are the results. A call runs what makes the results, as
//! "run to here" does, with the parameters' values coming out of the tool node (see `run`).

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::rc::Rc;

pub use korat_parts::tools::{Given, OUTPUT_DIR, WORKSPACE};
use korat_parts::tools::{ToolParam, ToolSpec};
use serde_json::{Value, json};

use super::*;
use crate::tool_words::{self as words, Words};

/// A parameter: the output it comes out of, its type, and what a model is told of it (`is.node`: the node it goes
/// into, by its name on the canvas, else its kind's in English; `is.key` and `is.input`: that input's prompt key,
/// `korat.input.<kind>.<input>`, and its name, for a key no kind of node has any more).
#[derive(Clone, Debug, PartialEq)]
pub struct Param {
    pub out: usize,
    pub ty: Ty,
    /// The other kinds its input takes: what a file given is says which of them it goes in as.
    pub also: &'static [Ty],
    pub is: ToolParam,
    /// A list's choices as its widget has them; the model is told them in English ([`told`]).
    pub choices: &'static [&'static str],
    /// What its input is called on the canvas, in the app's language: for a program that shows it to somebody.
    pub label: String,
}

/// A list's choices as a model is told them and gives them: in English, or as they stand where two would be the same. (Asked for with every
/// frame a tool's node is drawn in.)
fn told(list: &'static [&'static str]) -> Rc<[String]> {
    thread_local!(static KNOWN: RefCell<HashMap<(usize, usize), Rc<[String]>>> = RefCell::default());
    KNOWN.with_borrow_mut(|known| {
        let make = || {
            let english: Vec<String> = list.iter().map(|c| crate::i18n::english(c)).collect();
            list.iter().zip(&english).map(|(c, e)| if english.iter().filter(|x| *x == e).count() == 1 { e.clone() } else { (*c).to_owned() }).collect()
        };
        known.entry((list.as_ptr() as usize, list.len())).or_insert_with(make).clone()
    })
}

/// Who a tool is told to, and calls it.
#[derive(Clone, Copy, Debug)]
pub enum Caller<'a> {
    /// Korat's own Agent, which has the files of its conversation's workspace, on whichever machine that is.
    Agent,
    /// Another program, over a gateway: where its results go when it does not say, and whether it tells its workspaces.
    Program { folder: &'a str, workspaces: bool },
}

/// What a parameter is, in `w`'s words.
fn description(p: &ToolParam, to: Caller, w: &Words) -> String {
    let about = w.say(words::PARAM, &[("node", &p.node), ("input", &w.text(&p.key, &p.input))]);
    let how = match to {
        _ if !p.file => return about,
        _ if p.kind == "any" => words::PARAM_ANY,
        Caller::Agent if ["image", "mask", "file"].contains(&p.kind.as_str()) => words::PARAM_PICTURE,
        Caller::Agent => words::PARAM_WORKSPACE_FILE,
        Caller::Program { .. } => words::PARAM_FILE,
    };
    w.say(how, &[("param", &about)])
}

/// What an input is called as a parameter, and in its key in the prompt profile: its widget's key, else its own, else
/// its name in English.
pub fn input_name(slot: &SlotDef) -> String {
    match slot.widget {
        Some(key) => key.to_owned(),
        None if !slot.key.is_empty() => slot.key.to_owned(),
        None => ascii_name(&crate::i18n::english(slot.name)),
    }
}

/// A character a gateway's name and a tool's ID are typed in (MCP's names: letters, digits, `_` and `-`); their fields
/// take no other.
pub fn id_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_' || c == '-'
}

/// A gateway's name or a tool's ID as typed: of what was typed before the fields took these only, the rest left out.
pub fn id_of(s: &str) -> String {
    s.chars().filter(|c| id_char(*c)).take(64).collect()
}

/// A parameter's name in MCP made of an input's English name (letters, digits, `_` and `-`).
pub fn ascii_name(s: &str) -> String {
    let mut out = String::new();
    for c in s.trim().chars() {
        if c.is_ascii_alphanumeric() || c == '-' {
            out.push(c.to_ascii_lowercase());
        } else if !out.is_empty() && !out.ends_with('_') {
            out.push('_');
        }
    }
    out.trim_end_matches('_').chars().take(64).collect()
}

fn unique(base: String, taken: &mut HashSet<String>) -> String {
    let name = std::iter::once(base.clone()).chain((2..).map(|k| format!("{base}_{k}"))).find(|s| !taken.contains(s)).unwrap_or(base);
    taken.insert(name.clone());
    name
}

/// The parameters of a tool node, from where its outputs go (the first wire of each).
pub fn params(g: &Graph, id: u64) -> Vec<Param> {
    let Some(n) = g.node(id).filter(|n| is_service(n.op, Service::Tool)) else { return Vec::new() };
    // (the parameters of the call alone: where it works, and where its results go)
    let mut taken: HashSet<String> = [OUTPUT_DIR, WORKSPACE].map(str::to_owned).into();
    let mut v = Vec::new();
    for k in 0..def(n.op).outputs.len() {
        let Some(w) = g.wires.iter().find(|w| w.from == id && w.out == k) else { continue };
        let Some(t) = g.node(w.to) else { continue };
        let d = def(t.op);
        let Some(slot) = d.inputs.get(w.port) else { continue };
        let widget = slot.widget.and_then(|key| own::widget_of(t, key));
        let widget = widget.as_ref();
        // (one the user named, in a request or a text: that name, if it has a letter MCP takes)
        let base = shapes::slot_name(t.op, w.port).unwrap_or_else(|| input_name(slot));
        let name = unique(if base.is_empty() { format!("param_{}", k + 1) } else { base }, &mut taken);
        let node = if t.title.trim().is_empty() { crate::i18n::english(d.title) } else { t.title.trim().to_owned() };
        let (key, input) = (words::input_key(d, slot), crate::i18n::english(widget.map(|x| x.label()).unwrap_or(slot.name)));
        let label = crate::i18n::tr(widget.map(|x| x.label()).unwrap_or(slot.name)).to_string();
        let current = widget.and_then(|x| t.params.get(x.key()).cloned());
        let (ty, mut schema, required) = match widget {
            Some(W::Int { min, max, .. }) => (Ty::Number, json!({"type": "integer", "minimum": min, "maximum": max}), false),
            Some(W::Float { min, max, .. }) => (Ty::Number, json!({"type": "number", "minimum": min, "maximum": max}), false),
            Some(W::Toggle { .. }) => (Ty::Bool, json!({"type": "boolean"}), false),
            Some(W::Combo { src: Src::Fixed(list), .. }) => (Ty::Text, json!({"type": "string", "enum": *told(list)}), false),
            Some(W::Text { .. } | W::Color { .. }) => (Ty::Text, json!({"type": "string"}), current.as_ref().and_then(Value::as_str).is_none_or(|s| s.trim().is_empty())),
            Some(_) => (Ty::Text, json!({"type": "string"}), false),
            None => {
                let s = match slot.ty {
                    Ty::Number => json!({"type": "number"}),
                    Ty::Bool => json!({"type": "boolean"}),
                    _ => json!({"type": "string"}),
                };
                let ty = match slot.ty {
                    Ty::Any if n_custom::slot_takes_file(t.op, w.port) => Ty::File,
                    // (a request's: what its key takes is the user's to know)
                    Ty::Any if def(t.op).does() == Does::Custom => Ty::Any,
                    Ty::Any => Ty::Text,
                    ty => ty,
                };
                (ty, s, !slot.optional || shapes::asked_for(t.op, w.port))
            }
        };
        let choices = if let Some(W::Combo { src: Src::Fixed(list), .. }) = widget { *list } else { &[] };
        if let Some(c) = current.filter(|c| !required && !c.is_null() && c.as_str() != Some("")) {
            schema["default"] = choices.iter().position(|x| c.as_str() == Some(x)).map_or(c, |k| json!(told(choices)[k]));
        }
        let file = matches!(ty, Ty::Image | Ty::Mask | Ty::Video | Ty::Audio | Ty::Any) || ty.is_files();
        v.push(Param { out: k, ty, also: slot.also, is: ToolParam { name, kind: ty.key().into(), file, schema, required, node, key, input }, choices, label });
    }
    v
}

/// What a tool node's tool is, as a model is told of it.
pub fn spec(g: &Graph, n: &Node) -> ToolSpec {
    ToolSpec { id: tool_name(g, n), about: n.text("about").trim().to_owned(), params: params(g, n.id).into_iter().map(|p| p.is).collect() }
}

/// A tool's description, in `w`'s words when its node has none ("": none).
pub fn about(spec: &ToolSpec, w: &Words) -> String {
    if spec.about.is_empty() { w.text(words::TOOL, "") } else { spec.about.clone() }
}

/// The JSON schema of a tool's arguments, in `w`'s words.
pub fn schema(params: &[ToolParam], to: Caller, w: &Words) -> Value {
    let mut props: serde_json::Map<String, Value> = params
        .iter()
        .map(|p| {
            let mut s = p.schema.clone();
            s["description"] = json!(description(p, to, w));
            (p.name.clone(), s)
        })
        .collect();
    let (key, folder) = match to {
        Caller::Agent => (words::PARAM_OUTPUT_DIR, ".korat/output"),
        Caller::Program { folder, workspaces: true } => (words::PARAM_OUTPUT_DIR, folder),
        Caller::Program { folder, workspaces: false } => (words::PARAM_OUTPUT_DIR_ABSOLUTE, folder),
    };
    props.insert(OUTPUT_DIR.into(), json!({"type": "string", "description": w.say(key, &[("folder", folder)])}));
    let required: Vec<&str> = params.iter().filter(|p| p.required).map(|p| p.name.as_str()).collect();
    json!({"type": "object", "properties": props, "required": required})
}

/// What a tool node's slot is called on the canvas: a parameter by its name, a result by the type of what is wired.
pub fn slot_label(g: &Graph, n: &Node, i: usize, out: bool) -> Option<String> {
    if !is_service(n.op, Service::Tool) {
        return None;
    }
    if out {
        return params(g, n.id).into_iter().find(|p| p.out == i).map(|p| p.is.name);
    }
    let (from, o) = g.input_of(n.id, i).filter(|_| i > 0)?;
    let ty = g.out_ty((from, o))?;
    (ty != Ty::Any).then(|| crate::i18n::tr(ty.name()).to_string())
}

/// The tool ID its node gives a tool, as typed.
pub fn typed_id(n: &Node) -> String {
    n.text("name").trim().to_owned()
}

/// What a tool node's tool gives back, in the order of its results.
pub fn returns(g: &Graph, n: &Node) -> Vec<Ty> {
    (1..def(n.op).inputs.len()).filter_map(|i| g.input_of(n.id, i)).filter_map(|f| g.out_ty(f)).collect()
}

/// What a tool is called, as MCP has it, before it is told apart from others of the same ID (see `services`): its
/// node's tool ID as typed, else what it makes.
pub fn tool_name(g: &Graph, n: &Node) -> String {
    let own = id_of(&n.text("name"));
    if !own.is_empty() {
        return own;
    }
    let what = match returns(g, n).first() {
        Some(Ty::Image | Ty::Mask) => "image",
        Some(Ty::Video) => "video",
        Some(Ty::Audio) => "audio",
        Some(Ty::Mesh | Ty::Rig | Ty::Splat) => "3d",
        Some(Ty::Motion) => "motion",
        Some(Ty::Midi) => "midi",
        Some(Ty::File) => "file",
        Some(Ty::Text) => "text",
        _ => "result",
    };
    format!("make_{what}")
}

// ---------------------------------------------------------------- a call's values

/// How a call's caller has a path opened: a file here, or one's bytes.
pub type Open<'a> = &'a dyn Fn(&str) -> Result<Given, String>;

/// The file another program names: a path of this computer (`~/` the home folder, `file://` before it).
pub fn open_here(s: &str) -> Result<Given, String> {
    let path = s.strip_prefix("file://").unwrap_or(s);
    if Path::new(path).is_absolute() || path.starts_with('~') {
        let path = match path.strip_prefix("~/") {
            Some(rest) => std::env::home_dir().unwrap_or_default().join(rest),
            None => PathBuf::from(path),
        };
        return if path.is_file() { Ok(Given::Here(path)) } else { Err(format!("no such file: {}", path.display())) };
    }
    Err(format!("not a file path, URL or base64: {}", s.chars().take(60).collect::<String>()))
}

/// The file a parameter names: a data: or http(s) URL, one `open` has, or one in base64.
fn given(s: &str, open: Open) -> Result<Given, String> {
    let s = s.trim();
    if let Some(b) = crate::pics::data_url_bytes(s) {
        return Ok(Given::Bytes(b));
    }
    if s.starts_with("http://") || s.starts_with("https://") {
        return crate::net::get_bytes(s, 512 << 20, std::time::Duration::from_secs(120)).map(Given::Bytes);
    }
    // (a short word that happens to be base64 is a path mistyped, not a file)
    open(s).or_else(|e| if s.len() < 64 { Err(e) } else { base64_simd::STANDARD.decode_to_vec(s.as_bytes()).map(Given::Bytes).map_err(|_| e) })
}

/// A video, a sound or another file given, as a file: one here as it is, bytes written into `temp` under what they say
/// they are.
fn file_of(s: &str, temp: &Path, open: Open) -> Result<(PathBuf, u64), String> {
    put_down(given(s, open)?, s, temp)
}

fn put_down(file: Given, s: &str, temp: &Path) -> Result<(PathBuf, u64), String> {
    match file {
        Given::Here(path) => {
            let meta = std::fs::metadata(&path).map_err(|e| e.to_string())?;
            let h = crate::imgops::fnv64(format!("{}|{}|{:?}", path.display(), meta.len(), meta.modified().ok()).as_bytes());
            Ok((path, h))
        }
        Given::Bytes(bytes) => {
            let h = crate::imgops::hash64(&bytes);
            let name = if s.trim_start().starts_with("data:") { "" } else { s.trim() };
            let told = crate::formats::tell(bytes, &crate::formats::Hint { name, ..Default::default() });
            let _ = std::fs::create_dir_all(temp);
            let to = temp.join(format!("tool-{h:016x}.{}", told.ext));
            if !to.is_file() {
                std::fs::write(&to, &told.bytes).map_err(|e| e.to_string())?;
            }
            Ok((to, h))
        }
    }
}

fn one(p: &Param, v: &Value, temp: &Path, open: Open, w: &Words) -> Result<Data, String> {
    let words = |v: &Value| match v {
        Value::String(s) => s.clone(),
        Value::Null => String::new(),
        o => o.to_string(),
    };
    let name = &p.is.name;
    let bad = || w.say(words::ERROR_NOT_TAKEN, &[("param", name), ("value", &v.to_string())]);
    let file = || file_of(&words(v), temp, open).map_err(|e| format!("{name}: {e}"));
    if !p.also.is_empty() {
        let s = words(v);
        let got = given(&s, open).map_err(|e| format!("{name}: {e}"))?;
        let is = match &got {
            Given::Here(path) => crate::outputs::played(path).or_else(|| crate::outputs::kind_of_file(path)),
            Given::Bytes(b) => Some(crate::formats::tell(b.clone(), &crate::formats::Hint { name: if s.trim_start().starts_with("data:") { "" } else { s.trim() }, ..Default::default() }).ty),
        };
        if let Some(t) = is.filter(|t| p.also.contains(t)) {
            let f = vec![put_down(got, &s, temp).map_err(|e| format!("{name}: {e}"))?];
            return Ok(match t {
                Ty::Video => Data::Video(f),
                Ty::Audio => Data::Audio(f),
                t => Data::Files(t, f),
            });
        }
    }
    Ok(match p.ty {
        Ty::Number => Data::Number(vec![v.as_f64().or_else(|| v.as_str().and_then(|s| s.trim().parse().ok())).ok_or_else(bad)?]),
        Ty::Bool => Data::Bool(vec![v.as_bool().or_else(|| v.as_str().map(|s| s == "true")).ok_or_else(bad)?]),
        Ty::Image | Ty::Mask => {
            let bytes = match given(&words(v), open).map_err(|e| format!("{name}: {e}"))? {
                Given::Here(path) => std::fs::read(&path).map_err(|e| format!("{name}: {}: {e}", path.display()))?,
                Given::Bytes(bytes) => bytes,
            };
            let img = crate::decode::open(&bytes).map_err(|_| format!("{name}: not a picture that can be read"))?;
            if p.ty == Ty::Mask { Data::Mask(vec![Px::gray(image::DynamicImage::ImageRgba8(img.look()).to_luma8())]) } else { Data::Image(vec![Px::of_img(img)]) }
        }
        Ty::Video => Data::Video(vec![file()?]),
        Ty::Audio => Data::Audio(vec![file()?]),
        // (the file it names, if it names one: text else, an address too)
        Ty::Any => {
            let s = words(v);
            let path = !s.contains('\n') && s.len() < 1024 && s.contains(['/', '\\', '.', '[']) && !["http://", "https://", "data:"].iter().any(|at| s.starts_with(at));
            match path.then(|| open(s.trim())) {
                Some(Ok(f)) => Data::Files(Ty::File, vec![put_down(f, &s, temp).map_err(|e| format!("{name}: {e}"))?]),
                _ => Data::Text(vec![s]),
            }
        }
        t if t.is_files() => Data::Files(t, vec![file()?]),
        _ => {
            let s = words(v);
            Data::Text(vec![told(p.choices).iter().position(|c| *c == s).map_or(s, |k| p.choices[k].to_owned())])
        }
    })
}

/// A call's arguments as what the tool node's outputs carry (a list given: a list, as wires carry); a parameter not
/// given: nothing, so its input takes its widget's own value. What is wrong with them is said in `w`'s words.
pub fn values(params: &[Param], args: &Value, temp: &Path, open: Open, w: &Words) -> Result<Vec<Option<Data>>, String> {
    let mut outs: Vec<Option<Data>> = vec![None; library::active().service(Service::Tool).map_or(0, |op| def(op).outputs.len())];
    for p in params {
        let v = match args.get(&p.is.name) {
            None | Some(Value::Null) if p.is.required => return Err(w.say(words::ERROR_REQUIRED, &[("param", &p.is.name)])),
            None | Some(Value::Null) => continue,
            Some(v) => v,
        };
        let items: Vec<&Value> = match v {
            Value::Array(a) if !a.is_empty() => a.iter().collect(),
            v => vec![v],
        };
        let mut all: Option<Data> = None;
        for it in items {
            let d = one(p, it, temp, open, w)?;
            all = Some(match (all, d) {
                (None, d) => d,
                (Some(Data::Image(mut a)), Data::Image(b)) | (Some(Data::Mask(mut a)), Data::Mask(b)) => {
                    a.extend(b);
                    if p.ty == Ty::Mask { Data::Mask(a) } else { Data::Image(a) }
                }
                (Some(Data::Text(mut a)), Data::Text(b)) => Data::Text({
                    a.extend(b);
                    a
                }),
                (Some(Data::Number(mut a)), Data::Number(b)) => Data::Number({
                    a.extend(b);
                    a
                }),
                (Some(Data::Bool(mut a)), Data::Bool(b)) => Data::Bool({
                    a.extend(b);
                    a
                }),
                (Some(Data::Video(mut a)), Data::Video(b)) => Data::Video({
                    a.extend(b);
                    a
                }),
                (Some(Data::Audio(mut a)), Data::Audio(b)) => Data::Audio({
                    a.extend(b);
                    a
                }),
                (Some(Data::Files(t, mut a)), Data::Files(_, b)) => Data::Files(t, {
                    a.extend(b);
                    a
                }),
                (Some(a), _) => a,
            });
        }
        if let Some(slot) = outs.get_mut(p.out) {
            *slot = all;
        }
    }
    Ok(outs)
}

// ---------------------------------------------------------------- a call's results

/// A piece of what a tool answers: words, a picture for the model to see, or a file.
#[derive(Clone, Debug, PartialEq)]
pub enum Piece {
    Text(String),
    /// Where it is, as the model is told (`said`) and as a program takes it, and what kind of thing is in it.
    File { said: String, path: String, kind: &'static str },
    Picture(Vec<u8>),
}

/// What a tool made, for its caller: every picture, then where it is (one of light, HDR, as an EXR); a video, a sound and any other file as where it
/// is; the rest as text. Every file is kept in `kept` (Korat's outputs) and handed to `put`, which puts it where the
/// caller wants it (`None`: nowhere else) and says where that is; the model is told one place of each, in `w`'s words.
pub fn results(data: &[Data], kept: &Path, put: &mut dyn FnMut(&Path, &str) -> Option<Result<String, String>>, w: &Words) -> Vec<Piece> {
    let mut out: Vec<Piece> = Vec::new();
    let mut saved = false;
    let mut keep = |ext: &str, kind: Ty, fill: &dyn Fn(&Path) -> std::io::Result<()>| -> Piece {
        let here = match crate::outputs::place_numbered(kept, ext, |to| fill(to)) {
            Ok(here) => here,
            Err(e) => return Piece::Text(w.say(words::RESULT_NOT_SAVED, &[("error", &e.to_string())])),
        };
        saved = true;
        let path = here.display().to_string();
        let (said, path) = match put(&here, ext) {
            None => (w.say(words::RESULT_FILE, &[("path", &path)]), path),
            Some(Ok(there)) => (w.say(words::RESULT_FILE, &[("path", &there)]), there),
            Some(Err(e)) => (w.say(words::RESULT_NOT_COPIED, &[("path", &path), ("error", &e)]), path),
        };
        Piece::File { said, path, kind: kind.key() }
    };
    let ext_of = |p: &Path| p.extension().and_then(|e| e.to_str()).map(str::to_ascii_lowercase).filter(|e| e.bytes().all(|b| b.is_ascii_alphanumeric())).unwrap_or_else(|| "bin".into());
    for d in data {
        match d {
            Data::Image(v) | Data::Mask(v) => {
                for p in v {
                    let png = if matches!(d, Data::Mask(_)) { crate::imgops::png_gray(p.w, p.h, &p.px) } else { crate::imgops::png_rgba(p.w, p.h, &p.px) };
                    let light = p.light.as_ref().and_then(|l| l.exr(false).ok());
                    let at = match &light {
                        Some(exr) => keep("exr", d.ty(), &|to| std::fs::write(to, exr)),
                        None => keep("png", d.ty(), &|to| std::fs::write(to, &png)),
                    };
                    out.extend([Piece::Picture(png), at]);
                }
            }
            Data::Video(v) | Data::Audio(v) | Data::Files(_, v) => {
                for (p, _) in v {
                    let ext = ext_of(p);
                    // (a picture among files of several kinds is seen too)
                    if crate::formats::ty_of(&ext, &[]) == Ty::Image
                        && let Ok(img) = crate::decode::load(p)
                    {
                        out.push(Piece::Picture(crate::imgops::png_rgba(img.width(), img.height(), img.as_raw())));
                    }
                    out.push(keep(&ext, d.ty(), &|to| std::fs::copy(p, to).map(|_| ())));
                }
            }
            Data::Text(v) => out.extend(v.iter().cloned().map(Piece::Text)),
            Data::Number(v) => out.extend(v.iter().map(|x| Piece::Text(x.to_string()))),
            Data::Bool(v) => out.extend(v.iter().map(|x| Piece::Text(x.to_string()))),
            // (a model, a condition, a latent: the backend's, nothing of them leaves it)
            Data::Held(..) => {}
        }
    }
    if saved {
        crate::outputs::touch();
    }
    if out.is_empty() {
        out.push(Piece::Text(w.text(words::RESULT_NOTHING, "")));
    }
    out
}
