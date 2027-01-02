//! Language models, as a plugin describes them (docs/kernels.md, "Models that are described, not driven"; docs/plugins.md, "Language models"): what a path among the model folders is, its network,
//! how it is spoken to, how it sees, what a loader can say of it. The plugin's function is asked once for a model, in the sandbox, and again when a file it looked at has changed; nothing of it
//! runs while a model answers. What it says is looked through here: every file it names lies where it was allowed to look, every number and name is one there can be.

use crate::template::Template;
use anyhow::{anyhow, bail, Context, Result};
use korat_plugin_host::{self as host, pak};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, SystemTime};
use tokenizers::Tokenizer;

/// The official one.
pub const OFFICIAL: &str = "language-model-executor";

// ------------------------------------------------------------------ who describes

/// Asks for the description of a model: its place, and whether it is opened (else a first look). The description, and the tokenizer.json made for it.
type Ask = dyn Fn(Finds, &str, bool) -> Result<(String, Option<String>), String> + Send + Sync;
/// What a describer opens and lists.
pub struct Finds {
    pub file: Arc<dyn Fn(&str) -> Option<PathBuf> + Send + Sync>,
    pub list: Arc<dyn Fn(&str) -> Option<Vec<host::Listed>> + Send + Sync>,
}

/// The function of a plugin that describes language models (its `plugin.json`: `"language": {"describe": "<function>"}`).
fn function(p: &crate::plugins::Plugin) -> Option<&str> {
    p.says["language"]["describe"].as_str()
}

/// The plugins that describe language models, the official one first, by their names.
fn describers() -> Vec<(String, Arc<Ask>)> {
    #[cfg(test)]
    if let Some(a) = tests::instead() {
        return vec![(OFFICIAL.into(), a)];
    }
    let mut all: Vec<&'static crate::plugins::Plugin> = crate::plugins::found().plugins.iter().filter(|p| function(p).is_some()).collect();
    all.sort_by_key(|p| (p.name != OFFICIAL, &p.name));
    all.into_iter().map(|p| (p.id.clone(), Arc::new(move |f: Finds, path: &str, whole: bool| in_sandbox(p, f, path, whole)) as Arc<Ask>)).collect()
}

/// Installed providers, ordered by priority. A change invalidates cached
/// model lists and tokenizers even when the model files themselves did not change.
pub fn providers() -> String {
    describers().into_iter().map(|(id, _)| id).collect::<Vec<_>>().join(" ")
}

/// Compiled once, by whoever comes first: the others wait for that.
fn loaded(p: &crate::plugins::Plugin) -> Result<Arc<host::Plugin>, String> {
    static ONE: Mutex<()> = Mutex::new(());
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    host::Plugin::load(&p.bytes, &p.id)
}

/// Has the plugins ready that describe language models, beside whatever else starts: the first list of models is asked for at once.
pub fn ready() {
    std::thread::spawn(|| crate::plugins::found().plugins.iter().filter(|p| function(p).is_some()).for_each(|p| drop(loaded(p))));
}

fn in_sandbox(p: &'static crate::plugins::Plugin, f: Finds, path: &str, whole: bool) -> Result<(String, Option<String>), String> {
    let (file, list) = (f.file, f.list);
    let finds = host::Finds {
        whose: String::new(),
        file: Some(Arc::new(move |p| if let host::Place::Models(l, n) = p { file(&format!("{l}/{n}")) } else { None })),
        list: Some(Arc::new(move |f| if let host::Folder::Models(l) = f { list(l) } else { None })),
    };
    let options = [("path".to_owned(), json!(path)), ("whole".to_owned(), json!(whole))].into_iter().collect();
    let task = host::Task { node: function(p).unwrap_or("").to_owned(), finds, calls: vec![host::Call { options, inputs: BTreeMap::new() }], ..Default::default() };
    let since = std::time::Instant::now();
    let mut given = loaded(p)?.run(&task, &|| since.elapsed() > PATIENCE)?.pop().unwrap_or_default();
    let mut text = |k: &str| given.remove(k).and_then(|mut l| if let Some(host::Value::Text(t)) = l.pop() { Some(t) } else { None });
    Ok((text("description").ok_or("it gave no description")?, text("tokenizer")))
}
/// So long may a description take.
const PATIENCE: Duration = Duration::from_secs(120);

/// Why there is no language model here, where no plugin brings any (None: one does).
pub fn missing() -> Option<String> {
    describers().is_empty().then(|| format!("no language models here: they need the plugin \"{OFFICIAL}\" (Language Models), which is not installed"))
}

// ------------------------------------------------------------------ where it looks

/// The endings of the files that say what a model is.
const LOOKS: [&str; 6] = ["safetensors", "gguf", "json", "jinja", "txt", "x16"];
/// The list's name in the places a describer is given.
const LIST: &str = "llm";

type Stamp = Option<(u64, Option<SystemTime>)>;

/// The folders a model lies in: its own and the one that is in, by names beneath that.
struct Around {
    root: PathBuf,
    /// What was looked at, and how it was: another answer needs a change in one of these.
    seen: Mutex<BTreeMap<PathBuf, Stamp>>,
}

fn stamp(p: &Path) -> Stamp {
    match std::fs::metadata(p) {
        Ok(m) if m.is_dir() => Some((0, m.modified().ok())),
        _ => pak::stamp(p),
    }
}

impl Around {
    fn of(model: &Path) -> Self {
        // (of a file the folder above its own too: an encoder, a drafter may lie there)
        let up = model.parent().unwrap_or(model);
        let root = if model.is_dir() { up } else { up.parent().filter(|p| p.parent().is_some()).unwrap_or(up) };
        Around { root: root.to_owned(), seen: Mutex::default() }
    }

    fn see(&self, p: PathBuf) -> PathBuf {
        self.seen.lock().unwrap().entry(p.clone()).or_insert_with(|| stamp(&p));
        p
    }

    /// The path of a name as a describer has it (`llm/a/b.gguf`), of a file it may open.
    fn file(&self, name: &str) -> Option<PathBuf> {
        let name = name.strip_prefix(LIST)?.strip_prefix('/')?;
        let known = Path::new(name).extension().and_then(|e| e.to_str()).is_some_and(|e| LOOKS.iter().any(|l| e.eq_ignore_ascii_case(l)));
        (known && !name.split('/').any(|p| p.starts_with('.') || p.is_empty() || p.contains('\\')) && name.split('/').count() <= 5).then(|| self.see(self.root.join(name)))
    }

    fn list(&self, name: &str) -> Option<Vec<host::Listed>> {
        let name = name.strip_prefix(LIST)?;
        if !name.is_empty() && (!name.starts_with('/') || name.split('/').skip(1).any(|p| p.starts_with('.') || p.is_empty() || p.contains('\\')) || name.split('/').count() > 5) {
            return None;
        }
        let at = self.see(self.root.join(name.trim_start_matches('/')));
        let looks = |n: &str| n.ends_with('/') || Path::new(n).extension().and_then(|e| e.to_str()).is_some_and(|e| LOOKS.iter().any(|l| e.eq_ignore_ascii_case(l)));
        at.is_dir().then(|| host::beside(&at).into_iter().filter(|l| looks(&l.name)).collect())
    }

    /// A path as a describer has it.
    fn name(&self, p: &Path) -> Option<String> {
        let n: Vec<&str> = p.strip_prefix(&self.root).ok()?.iter().map(|x| x.to_str()).collect::<Option<_>>()?;
        Some(format!("models/{LIST}/{}", n.join("/")))
    }

    /// A path a description names: beneath the root, and there.
    fn real(&self, v: &Value) -> Result<PathBuf, String> {
        let n = v.as_str().and_then(|s| s.strip_prefix("models/")?.strip_prefix(LIST)?.strip_prefix('/')).filter(|n| n.split('/').all(|p| !p.is_empty() && p != "." && p != ".." && !p.contains('\\')) && n.split('/').count() <= 5);
        let p = self.root.join(n.ok_or_else(|| format!("{v} is no file among the models"))?);
        if p.is_dir() || pak::is_file(&p) { Ok(p) } else { Err(format!("{v} is not there")) }
    }
}

// ------------------------------------------------------------------ what it says

/// What a loader can say of a model, and what goes with it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Can {
    /// it has layers of routed experts
    pub experts: bool,
    /// its speed-ups that change its rounding (`--lossy`)
    pub lossy: Vec<String>,
    /// what its keys and values can be kept in, the default first (empty: bf16, no choice)
    pub kv: Vec<String>,
    /// ... and where
    pub kv_places: Vec<String>,
    /// the most tokens its own next-token layer guesses ahead (0: it has none)
    pub guesses: u32,
    /// a GGUF file's weights stay as they are unless a type is chosen: the types they can become (empty: none), and the activations their own go with
    pub blocks: Option<(Vec<String>, Vec<String>)>,
    /// the types the weights of its layers and of its pictures' encoder are stored in
    pub stored: [Option<String>; 2],
    /// what korat-llm is told where nobody has said otherwise
    pub as_made: Vec<[String; 2]>,
    pub takes: crate::sight::Takes,
}

/// What a request that does not say gets.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Defaults {
    pub max_tokens: Option<u32>,
    pub temperature: f32,
    pub top_p: f32,
    /// 0: all
    pub top_k: i32,
    pub min_p: f32,
    pub presence_penalty: f32,
    pub repetition_penalty: f32,
}

/// vLLM's own.
impl Default for Defaults {
    fn default() -> Self {
        Self { max_tokens: None, temperature: 1.0, top_p: 1.0, top_k: 0, min_p: 0.0, presence_penalty: 0.0, repetition_penalty: 1.0 }
    }
}

/// How a model is spoken to.
#[derive(Clone, Debug, Default)]
pub struct Said {
    pub tokenizer: Tokens,
    pub templates: Vec<(String, String)>,
    pub specials: Vec<(String, String)>,
    /// the token a plain text begins with, whether it does (None: as the tokenizer's own file has it), whether a conversation's prompt gets it too where the template does not write it
    pub bos: Option<(String, Option<bool>, bool)>,
    /// by their numbers or their texts
    pub ends: Vec<Result<u32, String>>,
    pub defaults: [Defaults; 2],
}

/// Where a tokenizer is.
#[derive(Clone, Debug, Default)]
pub enum Tokens {
    /// comes when the model is opened
    #[default]
    Later,
    /// a tokenizer.json
    Text(Arc<str>),
    /// a file, and its form: tokenizer (tokenizer.json), vocab (vocab.json with merges.txt), tekken
    File(PathBuf, &'static str),
    /// one Korat ships, with other values in some of its fields
    Data(&'static str, Map<String, Value>),
    /// there is none: why. (One can be named: `serve --tokenizer`.)
    Lacks(String),
}
const FORMS: [&str; 3] = ["tokenizer", "vocab", "tekken"];
/// The tokenizers Korat ships.
const DATA: [&str; 3] = ["qwen35_tokenizer.json", "qwen3vl_tokenizer.json", "muse_tokenizer.json"];

/// Where the tokenizers Korat ships lie, once an instance has said so.
static SHIPPED: RwLock<Option<PathBuf>> = RwLock::new(None);

pub fn data_at(dir: PathBuf) {
    *SHIPPED.write().unwrap() = Some(dir);
}

/// `f` with these tokenizers for Korat's own, one at a time.
#[cfg(test)]
pub fn with_data<T>(dir: &Path, f: impl FnOnce() -> T) -> T {
    static ONE: Mutex<()> = Mutex::new(());
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let was = SHIPPED.write().unwrap().replace(dir.to_owned());
    let r = f();
    *SHIPPED.write().unwrap() = was;
    r
}

/// One of them.
pub fn data(name: &str) -> Result<PathBuf, String> {
    let path = SHIPPED.read().unwrap().clone().unwrap_or_else(crate::home::default_data_dir).join(name);
    if !pak::is_file(&path) {
        return Err(format!("Korat's own tokenizer for it, {}, is missing", path.display()));
    }
    Ok(path)
}

impl Tokens {
    pub fn load(&self) -> Result<Tokenizer> {
        let of = |t: &[u8]| Tokenizer::from_bytes(t).map_err(|e| anyhow!("its tokenizer: {e}"));
        match self {
            Tokens::Later => bail!("the plugin that describes it gives no tokenizer"),
            Tokens::Lacks(why) => bail!("{why}"),
            Tokens::Text(t) => of(t.as_bytes()),
            Tokens::File(p, form) => crate::bpe::load_as(p, form),
            Tokens::Data(name, set) => {
                let p = data(name).map_err(|e| anyhow!(e))?;
                if set.is_empty() {
                    return crate::bpe::load_as(&p, "tokenizer");
                }
                let mut t: Value = serde_json::from_slice(&std::fs::read(&p)?)?;
                for (k, v) in set {
                    // (of the model its fields, of anything else the whole)
                    match (t[k.as_str()].as_object_mut().filter(|_| k == "model"), v) {
                        (Some(has), Value::Object(v)) => has.extend(v.clone()),
                        _ => t[k.as_str()] = v.clone(),
                    }
                }
                of(&serde_json::to_vec(&t)?)
            }
        }
    }
}

impl Said {
    /// Its chat template (None: it has none).
    pub fn template(&self) -> Result<Option<Template>> {
        if self.templates.is_empty() {
            return Ok(None);
        }
        Template::new(self.templates.clone(), self.specials.clone(), crate::jinja::wall).context("its chat template").map(Some)
    }
}

/// A description, looked through.
#[derive(Clone, Debug, Default)]
pub struct Model {
    /// what the path that was asked for means: a folder, a file, the list of several
    pub path: PathBuf,
    /// its family, for people and logs ("": no language model of the plugin's)
    pub kind: String,
    /// ... and how its weights lie
    pub about: String,
    /// why it does not run
    pub refused: Option<String>,
    /// the longest sequence it takes
    pub context: Option<u32>,
    pub weights: Vec<PathBuf>,
    /// the encoder of its pictures, where that is a file of its own
    pub eyes: Option<PathBuf>,
    /// drafters beside it, the first the one it runs with, and how many tokens each guesses at most
    pub drafters: Vec<(PathBuf, u32)>,
    pub can: Can,
    pub network: Value,
    pub sight: Value,
    pub said: Said,
    /// the files it was read from, as they were
    seen: Vec<(PathBuf, Stamp)>,
    providers: String,
}

/// A name of a type, an option: nothing that could be another argument.
fn word(s: &str) -> bool {
    (1..=40).contains(&s.len()) && s.bytes().all(|b| b.is_ascii_alphanumeric() || b"_-./() ".contains(&b)) && !s.starts_with('-')
}

/// Tokens a list or a line has at most.
const MOST: usize = 4096;

impl Model {
    fn of(v: &Value, tokenizer: Option<String>, asked: &Path, at: &Around) -> Result<Self, String> {
        let mut m = Model { path: asked.to_owned(), ..Default::default() };
        if !v["model"].is_null() {
            m.path = at.real(&v["model"])?;
        }
        let text = |v: &Value, most: usize| v.as_str().map(|s| s.chars().filter(|c| !c.is_control()).take(most).collect::<String>()).filter(|s| !s.is_empty());
        m.kind = text(&v["kind"], 40).unwrap_or_default();
        m.about = text(&v["about"], 200).unwrap_or_default();
        m.refused = text(&v["refused"], 500);
        m.context = v["context"].as_u64().map(|n| n.clamp(64, 1 << 24) as u32);
        let list = |v: &Value| -> Vec<Value> { v.as_array().into_iter().flatten().take(MOST).cloned().collect() };
        // (a file of the weights that is not there is what `refused` says)
        m.weights = list(&v["files"]["weights"]).iter().filter_map(|f| at.real(f).ok()).collect();
        if m.kind.is_empty() || m.refused.is_some() {
            return Ok(m);
        }
        if !v["files"]["sight"].is_null() {
            m.eyes = Some(at.real(&v["files"]["sight"])?);
        }
        for g in list(&v["files"]["guesses"]) {
            m.drafters.push((at.real(&g["file"])?, g["most"].as_u64().unwrap_or(7).clamp(1, 63) as u32));
        }
        // the network and the encoder of pictures: numbers the engine looks through (network.cpp, sight.cpp)
        if v["network"]["network"] != crate::kernels::NETWORK {
            return Err(format!("a network of another form than this backend knows ({})", v["network"]["network"]));
        }
        (m.network, m.sight) = (v["network"].clone(), v["sight"].clone());
        if m.network.to_string().len() + m.sight.to_string().len() > 1 << 20 {
            return Err("a network of more than a megabyte".into());
        }
        m.can = Self::can(&v["takes"])?;
        m.can.takes = crate::sight::takes_of(&m.sight)?;
        m.said = Self::said(&v["words"], tokenizer, at)?;
        if let Tokens::Data(name, _) = &m.said.tokenizer {
            match data(name) {
                Ok(p) => drop(at.see(p)),
                Err(e) => m.said.tokenizer = Tokens::Lacks(e),
            }
        }
        Ok(m)
    }

    fn can(t: &Value) -> Result<Can, String> {
        let words = |k: &str| -> Result<Vec<String>, String> { t[k].as_array().into_iter().flatten().map(|s| s.as_str().filter(|s| word(s)).map(str::to_owned).ok_or_else(|| format!("takes.{k}: {s}"))).collect() };
        // (what goes onto korat-llm's command line is of these)
        let among = |k: &str, all: &[&str]| words(k).and_then(|l| l.iter().find(|x| !all.contains(&x.as_str())).map_or(Ok(l.clone()), |x| Err(format!("takes.{k}: {x} is none of {}", all.join(", ")))));
        const TYPES: [&str; 6] = ["bf16", "fp16", "int8", "fp8", "int4", "nvfp4"];
        let mut as_made = Vec::new();
        for p in t["as_made"].as_array().into_iter().flatten() {
            match (p[0].as_str(), p[1].as_str()) {
                (Some(k), Some(v)) if ["--dense", "--experts", "--head", "--vision", "--kv", "--lossy"].contains(&k) && word(v) && !v.contains(' ') => as_made.push([k.to_owned(), v.to_owned()]),
                _ => return Err(format!("takes.as_made: {p}")),
            }
        }
        let stored = |k: &str| t["stored"][k].as_str().filter(|s| word(s)).map(str::to_owned);
        Ok(Can {
            experts: t["experts"] == true,
            lossy: among("lossy", &["moe-bf16", crate::llm::ROUNDING, crate::llm::GDN_FP16, crate::llm::GEMM_SPLIT])?,
            kv: among("kv", &TYPES)?,
            kv_places: among("kv_places", &["vram", "ram"])?,
            guesses: t["guesses"].as_u64().unwrap_or(0).min(63) as u32,
            blocks: if t["activations"].is_array() { Some((among("weights", &TYPES)?, among("activations", &TYPES)?)) } else { None },
            stored: [stored("layers"), stored("sight")],
            as_made,
            takes: Default::default(),
        })
    }

    fn said(w: &Value, tokenizer: Option<String>, at: &Around) -> Result<Said, String> {
        let t = &w["tokenizer"];
        let tokenizer = if let Some(t) = tokenizer {
            Tokens::Text(t.into())
        } else if !t["file"].is_null() {
            let form = FORMS.iter().find(|f| t["form"] == **f).ok_or_else(|| format!("words.tokenizer.form: {}", t["form"]))?;
            Tokens::File(at.real(&t["file"])?, form)
        } else if !t["data"].is_null() {
            let name = DATA.iter().find(|f| t["data"] == **f).ok_or_else(|| format!("words.tokenizer.data: Korat has no {}", t["data"]))?;
            Tokens::Data(name, t["set"].as_object().cloned().unwrap_or_default())
        } else if let Some(why) = t["lacks"].as_str() {
            Tokens::Lacks(why.chars().take(500).collect())
        } else {
            Tokens::Later
        };
        let pairs = |v: &Value, most: usize| -> Vec<(String, String)> { v.as_object().into_iter().flatten().take(64).filter_map(|(k, t)| Some((k.clone(), t.as_str().filter(|t| t.len() <= most)?.to_owned()))).collect() };
        let ends = w["ends"].as_array().into_iter().flatten().take(MOST).filter_map(|e| e.as_u64().and_then(|i| u32::try_from(i).ok()).map(Ok).or_else(|| e.as_str().map(|s| Err(s.to_owned())))).collect();
        let s = &w["sampling"];
        let of = |think: bool| {
            let num = |k: &str, none: f32, lo: f32, hi: f32| (if think { s["thinking"][k].as_f64() } else { None }).or(s[k].as_f64()).map_or(none, |x| (x as f32).clamp(lo, hi));
            Defaults {
                max_tokens: s["max_tokens"].as_u64().map(|n| n.min(u32::MAX as u64) as u32),
                temperature: num("temperature", 1.0, 0.0, 100.0),
                top_p: num("top_p", 1.0, 0.0, 1.0),
                top_k: num("top_k", 0.0, 0.0, 1e9) as i32,
                min_p: num("min_p", 0.0, 0.0, 1.0),
                presence_penalty: num("presence_penalty", 0.0, -100.0, 100.0),
                repetition_penalty: num("repetition_penalty", 1.0, 0.01, 100.0),
            }
        };
        Ok(Said {
            tokenizer,
            templates: pairs(&w["templates"], 4 << 20),
            specials: pairs(&w["specials"], 256),
            bos: w["bos"].as_str().map(|b| (b.to_owned(), w["bos_added"].as_bool(), w["bos_first"] == true)),
            ends,
            defaults: [of(false), of(true)],
        })
    }

    /// Why it does not run as it lies there.
    pub fn why_not(&self) -> Option<String> {
        self.refused.clone().or_else(|| if let Tokens::Lacks(why) = &self.said.tokenizer { Some(why.clone()) } else { None })
    }

    /// Its files are what they were when it was described.
    fn holds(&self) -> bool {
        self.seen.iter().all(|(p, s)| stamp(p) == *s)
    }
    /// Another description than `other`'s may come of these files.
    pub fn same_files(&self, other: &Model) -> bool {
        self.providers == other.providers && self.path == other.path && self.seen == other.seen
    }

    /// What korat-llm is told of it (`--config`). `id`: the number of a token by its text.
    pub fn for_engine(&self, id: &dyn Fn(&str) -> Option<u32>) -> String {
        let mut n = self.network.clone();
        if self.sight.is_object() {
            let mut s = self.sight.clone();
            for t in s["tokens"].as_object_mut().into_iter().flatten().map(|x| x.1) {
                *t = t["id"].as_u64().or_else(|| t["name"].as_str().and_then(id).map(u64::from)).map_or(json!(-1), |i| json!(i));
            }
            // (what is the back end's alone)
            if let Some(s) = s.as_object_mut() {
                s.remove("film");
                if let Some(v) = s.get_mut("videos").and_then(Value::as_object_mut) {
                    v.retain(|k, _| k != "fps" && k != "frames");
                }
            }
            n["sight"] = s;
        }
        n.to_string()
    }
}

// ------------------------------------------------------------------ asked once

/// First looks, by the path that was asked for: what each describer's module said.
#[allow(clippy::type_complexity)]
static KEPT: Mutex<Option<HashMap<PathBuf, (String, Arc<Model>)>>> = Mutex::new(None);

fn asked(path: &Path, whole: bool) -> Result<Arc<Model>, String> {
    let who = describers();
    let by = who.iter().map(|w| w.0.as_str()).collect::<Vec<_>>().join(" ");
    if !whole {
        if let Some((b, m)) = KEPT.lock().unwrap().get_or_insert_default().get(path) {
            if *b == by && m.holds() {
                return Ok(m.clone());
            }
        }
    }
    let at = Arc::new(Around::of(path));
    let Some(name) = at.name(path) else { return Err(format!("{}: a name that is no text", path.display())) };
    let mut m = Model { path: path.to_owned(), ..Default::default() };
    let since = std::time::Instant::now();
    for (id, ask) in &who {
        let (a, b) = (at.clone(), at.clone());
        let r = ask(Finds { file: Arc::new(move |n| a.file(n)), list: Arc::new(move |n| b.list(n)) }, &name, whole)
            .and_then(|(t, tok)| Model::of(&serde_json::from_str(&t).map_err(|e| format!("the description: {e}"))?, tok, path, &at));
        match r {
            Ok(one) if one.kind.is_empty() && one.refused.is_none() && m.refused.is_some() => {}
            Ok(one) => m = one,
            Err(e) => {
                tracing::warn!("{}: the plugin that describes language models ({}): {e}", path.display(), &id[..id.len().min(16)]);
                m.refused = Some(e);
            }
        }
        if !m.kind.is_empty() {
            break;
        }
    }
    m.providers = by.clone();
    m.seen = std::mem::take(&mut *at.seen.lock().unwrap()).into_iter().collect();
    tracing::debug!("{}: {} {}, {:.1} ms", path.display(), if whole { "described" } else { "looked at" }, if m.kind.is_empty() { "nothing" } else { &m.kind }, since.elapsed().as_secs_f64() * 1e3);
    let m = Arc::new(m);
    // (a folder that has just changed may change again within the same tick of its clock, 2 s on some disks: asked anew until then)
    let still = m.seen.iter().filter_map(|(_, s)| s.as_ref()?.1).all(|t| t.elapsed().map_or(false, |d| d.as_secs() >= 3));
    if !whole && still {
        let mut kept = KEPT.lock().unwrap();
        let kept = kept.get_or_insert_default();
        if kept.len() >= MOST {
            kept.clear();
        }
        kept.insert(path.to_owned(), (by, m.clone()));
    }
    Ok(m)
}

/// What a path is, by its headers and small files: quick, for a list of models.
pub fn look(path: &Path) -> Arc<Model> {
    asked(path, false).unwrap_or_else(|e| Arc::new(Model { path: path.to_owned(), refused: Some(e), ..Default::default() }))
}

/// A model as it is opened, with its tokenizer.
pub fn open(path: &Path) -> Result<Arc<Model>> {
    if let Some(why) = missing() {
        bail!(why);
    }
    let m = asked(path, true).map_err(|e| anyhow!(e))?;
    if let Some(why) = &m.refused {
        bail!("{}: korat-llm does not run this model: {why}", path.display());
    }
    if m.kind.is_empty() {
        bail!("{}: no language model", path.display());
    }
    Ok(m)
}

#[cfg(test)]
pub mod tests;
