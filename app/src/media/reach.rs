//! What is at an address the user typed: one of the catalogue's services, or a relay that lists its models, which are
//! told apart here: which of ours each is, and whose requests it takes there.

use serde_json::Value;

use super::*;

/// The protocol of Google's own way to ask, for the relays that pass it on.
const GEMINI: &str = "gemini-compatible";

/// A model as a service lists it.
#[derive(Clone, Debug, Default)]
pub struct Listed {
    pub id: String,
    /// The model of ours it is, though nothing at this address can ask it as that model has to be.
    pub is: Option<&'static Model>,
    /// What people call it ("": not said).
    name: String,
    /// What it makes, where the list says so (nothing of ours: empty).
    makes: Option<Vec<Kind>>,
    /// The kinds of endpoint it is asked at, where the list says so (New API's `supported_endpoint_types`).
    ways: Vec<String>,
}

// ---------------------------------------------------------------- the address

fn host(url: &str) -> &str {
    let rest = url.trim().split_once("://").map_or(url.trim(), |(_, r)| r);
    rest.split(['/', '?', '#']).next().unwrap_or_default()
}

/// The catalogue's official service at an address, and its own address there (its region's): the host itself, a host
/// of the shape of one (`<resource>.services.ai.azure.com`), or another host of a domain only one service has.
pub fn official(typed: &str) -> Option<(&'static Provider, String)> {
    // (asked for each API node with every frame, and the catalogue does not change: once a host)
    type Known = std::collections::HashMap<String, Option<(&'static Provider, String)>>;
    static KNOWN: std::sync::LazyLock<std::sync::Mutex<Known>> = std::sync::LazyLock::new(Default::default);
    let at = host(typed).to_lowercase();
    if at.is_empty() {
        return None;
    }
    let mut known = KNOWN.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(v) = known.get(&at) {
        return v.clone();
    }
    // (typed letter by letter, a few make many)
    if known.len() > 500 {
        known.clear();
    }
    let v = official_at(&at);
    known.insert(at, v.clone());
    v
}

fn official_at(at: &str) -> Option<(&'static Provider, String)> {
    let all = || {
        let services = catalog().providers.iter().filter(|p| p.is_service() && !matches!(p.auth, Auth::Chatgpt {}));
        services.flat_map(|p| std::iter::once(&p.base).chain(p.regions.iter().map(|r| &r.base)).map(move |b| (p, b)))
    };
    if let Some((p, b)) = all().find(|(_, b)| host(b) == at) {
        return Some((p, b.clone()));
    }
    let shaped = all().find_map(|(p, b)| {
        let rest = host(b).rsplit_once('}')?.1;
        (rest.starts_with('.') && at.len() > rest.len() && at.ends_with(rest)).then(|| (p, format!("https://{at}{}", path_of(b))))
    });
    if shaped.is_some() {
        return shaped;
    }
    let mut by: Vec<&'static Provider> = all().filter(|(_, b)| !b.contains('{') && domain(host(b)) == domain(at)).map(|(p, _)| p).collect();
    by.dedup_by_key(|p| &p.id);
    match by[..] {
        [p] => Some((p, p.base.clone())),
        _ => None,
    }
}

/// The part of a host its owner registered: `klingai.com` of `api-singapore.klingai.com`, `bigmodel.cn`.
fn domain(host: &str) -> String {
    let at = host.split(':').next().unwrap_or_default();
    let parts: Vec<&str> = at.split('.').collect();
    let shared = parts.len() > 2 && ["com", "net", "org", "co", "ac", "gov", "edu"].contains(&parts[parts.len() - 2]);
    parts[parts.len().saturating_sub(if shared { 3 } else { 2 })..].join(".")
}

/// The leader's service built in at an address (each of its addresses is one of its own).
pub fn known(base: &str) -> Option<(&'static Provider, String)> {
    let (p, at) = official(base).filter(|(p, _)| p.builtin)?;
    // (the first region is what a key has that names none)
    let region = p.regions.iter().position(|r| r.base == at).filter(|i| *i > 0).map(|i| p.regions[i].base.clone());
    Some((p, region.unwrap_or_default()))
}

/// What a service is called by its address: `https://api.some-relay.com/v1` is "some-relay".
pub fn name_of(base: &str) -> Option<String> {
    let at = host(base).split(':').next().unwrap_or_default();
    let parts: Vec<&str> = at.split('.').collect();
    if parts.len() < 2 || parts.iter().all(|p| p.parse::<u8>().is_ok()) {
        return None;
    }
    let shared = parts.len() > 2 && ["com", "net", "org", "co", "ac"].contains(&parts[parts.len() - 2]);
    Some(parts[parts.len() - if shared { 3 } else { 2 }].to_owned()).filter(|s| !s.is_empty())
}

/// An address without the version OpenAI's clients are given with it (`/v1`): where every protocol's own path starts.
fn root(typed: &str) -> &str {
    let t = typed.trim().trim_end_matches('/');
    match t.rsplit_once('/') {
        Some((before, last)) if last.strip_prefix('v').is_some_and(|n| n.starts_with(|c: char| c.is_ascii_digit())) => before,
        _ => t,
    }
}

/// Where a protocol is at an address whose protocol was left open.
pub fn base_at(p: &Provider, typed: &str) -> String {
    if p.id == COMMON {
        let t = typed.trim().trim_end_matches('/');
        // (as typed where it has a path: some services have theirs at another)
        return if root(t).len() < t.len() || host(t).len() < t.split_once("://").map_or(t, |(_, r)| r).len() { t.to_owned() } else { format!("{t}/v1") };
    }
    format!("{}{}", root(typed), path_of(&p.base))
}

fn path_of(url: &str) -> &str {
    url.split_once("://").and_then(|(_, r)| r.find('/').map(|i| r[i..].trim_end_matches('/'))).unwrap_or_default()
}

/// Where a service may list its models, the likeliest first.
fn lists(typed: &str) -> Vec<String> {
    let t = typed.trim().trim_end_matches('/');
    let origin = t.split_once("://").map_or_else(|| t.to_owned(), |(s, r)| format!("{s}://{}", host(r)));
    let mut out: Vec<String> = Vec::new();
    for at in [if root(t).len() < t.len() { format!("{t}/models") } else { format!("{t}/v1/models") }, format!("{t}/models"), format!("{origin}/v1/models"), format!("{origin}/api/v1/models")] {
        if !out.contains(&at) {
            out.push(at);
        }
    }
    out
}

// ---------------------------------------------------------------- the list

/// What a word of a list says a model makes: one of our kinds, something else (`Err(true)`), or nothing we know.
fn made(word: &str) -> Result<Kind, bool> {
    let w = word.trim().to_lowercase().replace('_', "-");
    if ["classification", "detection", "segmentation"].iter().any(|k| w.ends_with(k)) || w.contains("understanding") {
        return Err(true);
    }
    // (words written down of a sound or a page: a node of ours, not a model that talks)
    if ["transcri", "speech-recognition", "speech-to-text", "audio-to-text", "document-pars"].iter().any(|k| w.contains(k)) || ["stt", "asr", "ocr"].contains(&w.as_str()) {
        return Ok(Kind::Text);
    }
    if w.contains("recognition") {
        return Err(true);
    }
    // (of "image-to-video" what comes out)
    let out = w.rsplit_once("-to-").map_or(w.as_str(), |(_, o)| o);
    if out.contains("video") {
        Ok(Kind::Video)
    } else if out.contains("3d") || out.contains("mesh") {
        Ok(Kind::Mesh)
    } else if out.contains("image") {
        Ok(Kind::Image)
    } else if ["audio", "speech", "tts", "music", "sound", "voice"].iter().any(|k| out.contains(k)) {
        Ok(Kind::Audio)
    } else {
        let text = ["text", "chat", "llm", "language", "embedding", "embeddings", "rerank", "reranker", "moderation", "completion", "completions", "code", "responses"].contains(&out);
        Err(text || out.starts_with("text-"))
    }
}

/// A service's list, as any of them writes it.
pub fn read(v: &Value) -> Vec<Listed> {
    const LISTS: [&str; 6] = ["data", "models", "result", "response", "items", "list"];
    fn rows(v: &Value, deep: bool) -> Option<&Vec<Value>> {
        v.as_array().or_else(|| LISTS.iter().find_map(|k| v[*k].as_array())).or_else(|| if deep { LISTS.iter().find_map(|k| rows(&v[*k], false)) } else { None })
    }
    let words = |v: &Value| -> Vec<String> {
        match v {
            Value::String(s) => s.split(',').map(|s| s.trim().to_owned()).filter(|s| !s.is_empty()).collect(),
            Value::Array(a) => a.iter().filter_map(|x| x.as_str().or_else(|| x["type"].as_str())).map(str::to_owned).collect(),
            _ => Vec::new(),
        }
    };
    let mut out: Vec<Listed> = Vec::new();
    for r in rows(v, true).into_iter().flatten() {
        let Some(id) = r.as_str().or_else(|| ["id", "model_id", "modelId", "model_name", "endpoint_id", "model", "slug", "name"].iter().find_map(|k| r[*k].as_str())) else { continue };
        let id = id.trim();
        let id = id.strip_prefix("models/").unwrap_or(id);
        if id.is_empty() || out.iter().any(|l| l.id == id) {
            continue;
        }
        let name = ["display_name", "displayName", "name", "model_name"].iter().find_map(|k| r[*k].as_str()).map(str::trim).filter(|n| *n != id).unwrap_or_default();
        // (what comes out where it is said outright, else by what kind of model it is)
        let out_of = [&r["output_modalities"], &r["architecture"]["output_modalities"], &r["modalities"]["output"]].into_iter().map(&words).find(|w| !w.is_empty());
        let said = out_of.or_else(|| ["types", "type", "category", "task", "mode", "pipeline_tag", "model_type"].iter().map(|k| words(&r[*k])).find(|w| w.iter().any(|w| made(w) != Err(false))));
        let makes = said.map(|w| {
            let mut kinds: Vec<Kind> = Vec::new();
            for k in w.iter().filter_map(|w| made(w).ok()) {
                if !kinds.contains(&k) {
                    kinds.push(k);
                }
            }
            kinds
        });
        out.push(Listed { id: id.to_owned(), name: name.to_owned(), makes, ways: words(&r["supported_endpoint_types"]), is: None });
    }
    out
}

impl Listed {
    /// One a list names and says nothing else of.
    pub fn named(id: String, name: String) -> Listed {
        Listed { id, name, ..Listed::default() }
    }

    /// Whether it may be a media model at all: as its list says, else by its name.
    fn media(&self) -> bool {
        if let Some(m) = &self.makes {
            return !m.is_empty();
        }
        if self.ways.iter().any(|w| w.contains("image") || w.contains("video") || w.contains("speech")) {
            return true;
        }
        let id = self.id.to_lowercase();
        let has = |l: &[&str]| l.iter().any(|w| id.contains(w));
        if has(&["whisper", "transcri", "ocr"]) || id.split(|c: char| !c.is_ascii_alphanumeric()).any(|w| ["asr", "stt", "3d"].contains(&w)) {
            return true;
        }
        if has(&["embedding", "2vec", "rerank", "-vl"]) {
            return false;
        }
        if has(&[
            "image",
            "img",
            "video",
            "tts",
            "speech",
            "audio",
            "music",
            "sound",
            "voice",
            "sfx",
            "diffusion",
            "sdxl",
            "t2i",
            "i2i",
            "t2v",
            "i2v",
            "r2v",
            "dall-e",
            "dalle",
            "midjourney",
            "suno",
            "lipsync",
            "lip-sync",
            "upscal",
            "avatar",
            "sora",
            "imagen",
        ]) {
            return true;
        }
        // (the first word of a model of ours that makes nothing but media: "kling", "nano" of "Nano Banana")
        static FAMILIES: super::catalog::Once<HashSet<String>> = super::catalog::Once::new();
        let family = |id: &str| id.rsplit('/').next().unwrap_or(id).chars().take_while(char::is_ascii_alphabetic).collect::<String>().to_lowercase();
        const TALK_TOO: [&str; 31] = [
            "mistral",
            "gpt",
            "gemini",
            "qwen",
            "grok",
            "minimax",
            "glm",
            "step",
            "hunyuan",
            "ernie",
            "mimo",
            "meta",
            "doubao",
            "nova",
            "muse",
            "ming",
            "baidu",
            "tencent",
            "agnes",
            "mai",
            "longcat",
            "google",
            "azure",
            "microsoft",
            "alibaba",
            "bytedance",
            "openai",
            "voxtral",
            "seed",
            "text",
            "clip",
        ];
        let f = FAMILIES.get(|| catalog().models.iter().flat_map(|m| [family(&m.key), family(&m.title)]).filter(|f| f.len() > 2 && !TALK_TOO.contains(&f.as_str())).collect());
        f.contains(&family(&id))
    }
}

// ---------------------------------------------------------------- which of ours

/// A model's name as services spell it, for telling which of ours it is: lowercase letters and digits only, without the
/// folder before it and the date after it.
pub fn plain(id: &str) -> String {
    words(id).concat()
}

fn words(id: &str) -> Vec<String> {
    let id = id.rsplit('/').next().unwrap_or(id).to_lowercase();
    // (`:free` is the same model on a smaller allowance)
    let id = id.strip_suffix(":free").unwrap_or(&id);
    let mut w: Vec<String> = id.split(|c: char| !c.is_alphanumeric()).filter(|p| !p.is_empty()).map(str::to_owned).collect();
    let digits = |p: &String, n: usize| p.len() == n && p.bytes().all(|b| b.is_ascii_digit());
    if w.len() > 3 && digits(&w[w.len() - 3], 4) && digits(&w[w.len() - 2], 2) && digits(&w[w.len() - 1], 2) {
        w.truncate(w.len() - 3);
    }
    while w.len() > 1 && w.last().is_some_and(|p| digits(p, 6) || digits(p, 8)) {
        w.pop();
    }
    w
}

impl Listed {
    /// Whether it makes what the model does, as far as its list says.
    pub fn can_be(&self, m: &Model) -> bool {
        // ("3D" is a model, a splat, a skeleton's motion or a CAD file)
        let three = matches!(m.out, Kind::Splat | Kind::Motion | Kind::File);
        self.makes.as_ref().is_none_or(|k| k.is_empty() || k.contains(&m.out) || (three && k.contains(&Kind::Mesh)))
    }

    /// The models named like it, the nearest first.
    pub fn near(&self, among: &[&'static Model]) -> Vec<&'static Model> {
        let mine = loose(&words(&self.id));
        let like = |name: &str| loose(&words(name)).bytes().zip(mine.bytes()).take_while(|(a, b)| a == b).count();
        let mut all: Vec<(usize, &'static Model)> = among.iter().map(|m| (like(&m.key).max(like(&m.title)), *m)).filter(|(n, _)| *n > 3).collect();
        all.sort_by_key(|(n, _)| std::cmp::Reverse(*n));
        all.into_iter().take(6).map(|(_, m)| m).collect()
    }
}

/// A name with its version written the one way: "kling-v3-omni" is "kling-3-0-omni".
fn loose(w: &[String]) -> String {
    let number = |p: &str| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit());
    let mut out: Vec<&str> = Vec::new();
    for p in w {
        let p = p.strip_prefix('v').filter(|n| number(n)).unwrap_or(p);
        // (the 0 of "3.0")
        if p == "0" && out.last().is_some_and(|l| l.ends_with(|c: char| c.is_ascii_digit())) {
            continue;
        }
        out.push(p);
    }
    out.concat()
}

/// Whether a service's id is a model's name: an endpoint's path ("fal-ai/x/edit") ends in what it does.
fn is_name(id: &str) -> bool {
    !id.is_empty() && id.matches('/').count() < 2
}

/// A model by one of its names; where that is its name for one use only, which set of names by use it is of.
type Named = (&'static Model, Option<usize>);

/// Our models by every name they go by (their keys, titles, the names their files keep, what the catalogue's services
/// call them), and by the same written loosely; the sets of names by use. A name of two models is none's.
struct Known {
    by: [HashMap<String, Option<Named>>; 2],
    sets: Vec<Vec<Task>>,
}

fn names() -> &'static Known {
    static BY: super::catalog::Once<Known> = super::catalog::Once::new();
    BY.get(|| {
        let mut all: Vec<(Vec<String>, Named)> = Vec::new();
        let mut sets: Vec<Vec<Task>> = Vec::new();
        let mut set = |all: &mut Vec<(Vec<String>, Named)>, m: &'static Model, s: Vec<Task>| {
            for t in &s {
                all.push((words(&t.id), (m, Some(sets.len()))));
            }
            sets.push(s);
        };
        for m in &catalog().models {
            all.push((words(&m.title), (m, None)));
            all.extend(m.names.iter().map(|n| (words(n), (m, None))));
            for s in &m.by_use {
                set(&mut all, m, s.iter().filter(|t| is_name(&t.id)).cloned().collect());
            }
        }
        for p in &catalog().providers {
            for r in p.routes.iter().filter(|r| r.model != "*") {
                let Some(m) = catalog::model(&r.model) else { continue };
                let s: Vec<Task> = r.asks().iter().map(|a| Task { when: a.when.to_vec(), id: if a.id.is_empty() { r.id.clone() } else { a.id.to_owned() } }).filter(|t| is_name(&t.id)).collect();
                // (one name for whatever it is asked, or a name for each use)
                if s.iter().all(|t| t.id == s[0].id) && s.iter().any(|t| t.when.is_empty()) {
                    all.push((words(&s[0].id), (m, None)));
                } else if !s.is_empty() {
                    set(&mut all, m, s);
                }
            }
        }
        // (a name for whatever it is asked before one for a use; of two sets a name is in, the one with more uses)
        let more = |a: Option<usize>, b: Option<usize>| Some(if sets[b?].len() > sets[a?].len() { b? } else { a? });
        let table = |key: &dyn Fn(&[String]) -> String| {
            let mut by: HashMap<String, Option<Named>> = HashMap::new();
            // (ours before anyone else's)
            for m in &catalog().models {
                by.entry(key(&words(&m.key))).and_modify(|was| *was = None).or_insert(Some((m, None)));
            }
            let ours: HashSet<String> = by.keys().cloned().collect();
            for (w, (m, r)) in &all {
                let name = key(w);
                if name.len() < 3 || ours.contains(&name) {
                    continue;
                }
                by.entry(name).and_modify(|was| *was = was.filter(|w| w.0.key == m.key).map(|w| (*m, more(w.1, *r)))).or_insert(Some((m, *r)));
            }
            by
        };
        Known { by: [table(&|w| w.concat()), table(&loose)], sets }
    })
}

/// Whether a model a service lists is one of ours, or may be a media model by its name (one that is neither is a
/// language model, or something else).
pub fn is_media(id: &str) -> bool {
    let l = Listed { id: id.to_owned(), ..Listed::default() };
    which(&l).is_some() || l.media()
}

/// Which of our models a listed one is.
fn which(l: &Listed) -> Option<Named> {
    let [exact, about] = &names().by;
    let fits = |m: &Named| l.can_be(m.0);
    let get = |w: &[String]| exact.get(&w.concat()).copied().flatten().or_else(|| about.get(&loose(w)).copied().flatten()).filter(fits);
    let w = words(&l.id);
    if let Some(m) = get(&w) {
        return Some(m);
    }
    // (what a relay or a maker puts after the name, one after the other, and the maker before it)
    let mut cut = w.clone();
    while cut.len() > 1 && cut.last().is_some_and(|p| ["preview", "latest", "official", "stable", "generate", "001"].contains(&p.as_str())) {
        cut.pop();
        if let Some(m) = get(&cut) {
            return Some(m);
        }
    }
    let named = (!l.name.is_empty()).then(|| l.name.rsplit(": ").next().unwrap_or(&l.name)).and_then(|n| get(&words(n)));
    named.or_else(|| if cut.len() > 1 { get(&cut[1..]).filter(|(m, _)| plain(&m.maker_en).starts_with(&cut[0]) || plain(&m.maker).starts_with(&cut[0])) } else { None })
}

/// The protocol a model is asked in at a relay that says at which endpoints it has it ("": the provider's own), and
/// where that protocol starts there when it is not at the usual place.
fn way(l: &Listed, m: &'static Model, paths: &HashMap<String, String>) -> (String, String) {
    let gemini = || l.ways.iter().any(|w| w == "gemini") && catalog::provider(GEMINI).is_some_and(|p| p.route(m, false).is_some());
    if gemini() {
        return (GEMINI.into(), String::new());
    }
    if l.ways.iter().any(|w| ["image-generation", "openai-video"].contains(&w.as_str())) {
        return Default::default();
    }
    // (an endpoint of the relay's own naming: whose it is, by its path)
    for path in l.ways.iter().filter_map(|w| paths.get(w)) {
        for p in catalog().providers.iter().filter(|p| p.is_service()) {
            let Some(r) = p.route(m, false) else { continue };
            for a in r.asks() {
                let own = format!("{}{}", path_of(&p.base), if a.path.is_empty() { p.flows.get(a.flow).map_or("", |f| &f.submit.path) } else { a.path });
                if own.len() > 1 && !own.contains('{') && path.ends_with(&own) {
                    return (p.id.clone(), format!("{}{}", &path[..path.len() - own.len()], path_of(&p.base)));
                }
            }
        }
    }
    Default::default()
}

/// What a list comes to: our models in it (each with whose requests it takes there, where the list says), and the media
/// models that are none of ours.
#[derive(Debug, Default)]
pub struct Found {
    pub models: Vec<OwnModel>,
    pub unknown: Vec<Listed>,
}

pub fn recognise(o: &Own, list: &[Listed], paths: &HashMap<String, String>) -> Found {
    let mut out = Found::default();
    // (a batch is a request of another kind: answered within a day)
    let listed: Vec<(&Listed, Option<Named>)> = list.iter().filter(|l| !l.id.ends_with(":batch") && l.makes.as_ref().is_none_or(|m| !m.is_empty())).map(|l| (l, which(l))).filter(|(l, found)| found.is_some() || l.media()).collect();
    for (l, found) in &listed {
        let Some((m, by_use)) = *found else {
            out.unknown.push((*l).clone());
            continue;
        };
        // (its own name before those it has for one use or another)
        let own_name = listed.iter().any(|(_, f)| matches!(f, Some((x, None)) if x.key == m.key));
        if out.models.iter().any(|x| x.key == m.key) || (by_use.is_some() && own_name) {
            continue;
        }
        let (protocol, base) = way(l, m, paths);
        let mut it = OwnModel { key: m.key.clone(), protocol, base, ..OwnModel::default() };
        match by_use {
            Some(set) => it.tasks = uses(m, set, &listed),
            None => it.id = l.id.clone(),
        }
        let with = Own { models: vec![it.clone()], ..o.clone() };
        let Some(v) = own_via(&with, m) else {
            if !out.unknown.iter().any(|u| u.is.is_some_and(|x| x.key == m.key)) {
                out.unknown.push(Listed { is: Some(m), ..(*l).clone() });
            }
            continue;
        };
        // (asked in the provider's own format after all: nothing of another is kept)
        if v.proto.id != it.protocol {
            (it.protocol, it.base) = Default::default();
        }
        // (a protocol that knows the model has a name for each use itself)
        if v.route.model != "*" {
            it.tasks.clear();
        }
        out.models.push(it);
    }
    out
}

/// What a list calls a model for each of the uses of a set of names by use, in the set's order.
fn uses(m: &'static Model, set: usize, listed: &[(&Listed, Option<Named>)]) -> Vec<Task> {
    names().sets[set]
        .iter()
        .filter_map(|t| {
            let l = listed.iter().find(|(l, f)| f.is_some_and(|(x, _)| x.key == m.key) && (plain(&l.id) == plain(&t.id) || loose(&words(&l.id)) == loose(&words(&t.id))))?.0;
            Some(Task { when: t.when.clone(), id: l.id.clone() })
        })
        .collect()
}

/// A listed model as the one of ours the user says it is.
pub fn as_this(o: &Own, l: &Listed, m: &'static Model) -> OwnModel {
    let (protocol, base) = way(l, m, &HashMap::new());
    let it = OwnModel { key: m.key.clone(), id: l.id.clone(), protocol, base, ..OwnModel::default() };
    let with = Own { models: vec![it.clone()], ..o.clone() };
    if own_via(&with, m).is_some_and(|v| v.proto.id == it.protocol) { it } else { OwnModel { protocol: String::new(), base: String::new(), ..it } }
}

// ---------------------------------------------------------------- asking

/// What an address answered when it was asked for its models.
#[derive(Debug, Default)]
pub struct Answer {
    pub list: Vec<Listed>,
    /// Where the endpoints are that the service has names of its own for.
    pub paths: HashMap<String, String>,
    /// The address its list was found at, where that is not under the one typed (a page of its console, say): that one
    /// and the right one.
    pub moved: Option<(String, String)>,
}

/// Asks a provider of the user's for its models, as the common clients list them.
pub fn ask(o: &Own, key: &str) -> Result<Answer, String> {
    use crate::api::client::json_at;
    let mut last = Err("还没填地址".to_owned());
    if o.base.trim().is_empty() {
        return last;
    }
    for url in lists(&o.base) {
        match json_at(&url, key).map(|v| read(&v)) {
            Ok(list) if !list.is_empty() => {
                const USUAL: [&str; 14] = [
                    "openai",
                    "openai-response",
                    "openai-response-compact",
                    "openai-alpha-search",
                    "deepseek-tools-search",
                    "deepseek-tools-fetch",
                    "anthropic",
                    "gemini",
                    "jina-rerank",
                    "image-generation",
                    "embeddings",
                    "openai-video",
                    "chat",
                    "responses",
                ];
                let at = url.strip_suffix("/models").unwrap_or(&url);
                // (New API's price list says where the others are; it is public, so it gets no key)
                let more = list.iter().any(|l| l.ways.iter().any(|w| !USUAL.contains(&w.as_str())));
                let prices = if more { json_at(&format!("{}/api/pricing", root(at)), "").ok() } else { None };
                let named = prices.as_ref().and_then(|v| v["supported_endpoint"].as_object()).into_iter().flatten();
                let paths = named.filter_map(|(k, e)| Some((k.clone(), format!("{}{}", root(at), e["path"].as_str().or_else(|| e.as_str()).filter(|p| p.starts_with('/'))?)))).collect();
                let moved = (o.format() == COMMON && root(at) != root(&o.base)).then(|| (o.base.clone(), at.to_owned()));
                return Ok(Answer { list, paths, moved });
            }
            Ok(_) => last = Err("列表是空的".into()),
            // (what the likeliest place said stays, unless it was only that there is nothing there)
            Err(e) if last.as_ref().is_err_and(|l: &String| !l.starts_with("没有这个地址") && l != "还没填地址") => drop(e),
            Err(e) => last = Err(e),
        }
    }
    last
}

/// The format an address answers in, with what it lists: the common one where the common clients' list is there (its
/// media models are told apart by it), else one of the other formats relays speak, by the list each has for its language
/// models. Only lists are asked for: nothing that could cost anything.
pub fn identify(o: &Own, key: &str) -> Result<(String, Answer), String> {
    let common = ask(&Own { protocol: COMMON.to_owned(), ..o.clone() }, key);
    let e = match common {
        Ok(a) => return Ok((COMMON.to_owned(), a)),
        Err(e) => e,
    };
    let others = catalog().providers.iter().filter(|p| p.id == GEMINI || p.id == "anthropic");
    match others.into_iter().find(|p| llm::answers(p, &o.base, key)) {
        Some(p) => Ok((p.id.clone(), Answer::default())),
        None => Err(e),
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn at(base: &str) -> Own {
        Own { id: "own-1".into(), name: "API".into(), base: base.into(), ..Own::default() }
    }

    fn found(list: &Value) -> Found {
        recognise(&at("https://relay.example/v1"), &read(list), &HashMap::new())
    }

    fn keys(f: &Found) -> Vec<&str> {
        f.models.iter().map(|m| m.key.as_str()).collect()
    }

    #[test]
    fn an_address_says_whose_it_is() {
        assert_eq!(known("https://API.openai.com/v1/").unwrap().0.id, "openai");
        // (a region other than the first is the key's)
        let p = catalog::provider("dashscope").unwrap();
        let r = &p.regions[1];
        assert_eq!(known(&format!("{}/v1", r.base)).map(|(p, r)| (p.id.as_str(), r)), Some(("dashscope", r.base.clone())));
        assert_eq!(known("https://api.z.ai/api/paas/v4").map(|(p, r)| (p.id.as_str(), r)), Some(("zhipu", "https://api.z.ai/api".into())));
        // (a maker that is not built in is a format)
        assert!(known("https://api.bfl.ai").is_none());
        let at = |typed: &str| official(typed).map(|(p, b)| (p.id.as_str(), b));
        assert_eq!(at("https://API.bfl.ai/v1/"), Some(("bfl", "https://api.bfl.ai".into())));
        assert_eq!(at("api-beijing.klingai.com"), Some(("kling", "https://api-beijing.klingai.com".into())));
        assert_eq!(at("https://klingai.com/console"), Some(("kling", catalog::provider("kling").unwrap().base.clone())));
        assert_eq!(at("https://my-res.services.ai.azure.com"), Some(("azure", "https://my-res.services.ai.azure.com".into())));
        // (a domain of two services is neither's; a relay is nobody's)
        assert!(at("https://googleapis.com").is_none() && at("https://queue.fal.run").is_none() && at("https://relay.example").is_none());
        assert!(known("https://relay.example").is_none() && known("http://localhost:8000/v1").is_none() && known("").is_none());
        assert_eq!(name_of("https://api.some-relay.com/v1").as_deref(), Some("some-relay"));
        assert_eq!(name_of("https://relay.com.cn").as_deref(), Some("relay"));
        assert!(name_of("http://192.168.1.4:3000").is_none() && name_of("http://localhost:8000/v1").is_none());
    }

    #[test]
    fn an_address_is_taken_with_and_without_its_version() {
        let (common, gemini) = (catalog::provider(COMMON).unwrap(), catalog::provider(GEMINI).unwrap());
        for typed in ["https://r.example", "https://r.example/", "https://r.example/v1"] {
            assert_eq!(base_at(common, typed), "https://r.example/v1");
            assert_eq!(base_at(gemini, typed), "https://r.example");
            assert_eq!(lists(typed)[0], "https://r.example/v1/models");
        }
        // (under a path of its own)
        assert_eq!(base_at(common, "https://r.example/openai"), "https://r.example/openai");
        assert_eq!(base_at(gemini, "https://r.example/relay/v1"), "https://r.example/relay");
        assert!(lists("https://r.example/openai").contains(&"https://r.example/openai/models".to_owned()));
    }

    #[test]
    fn a_list_is_read_however_it_is_written() {
        let ids = |v: Value| read(&v).into_iter().map(|l| l.id).collect::<Vec<_>>();
        assert_eq!(ids(json!({"object": "list", "data": [{"id": "a"}, {"id": "a"}, {"id": "models/b"}]})), ["a", "b"]);
        assert_eq!(ids(json!([{"model_name": "x/y", "type": "text-to-image"}])), ["x/y"]);
        assert_eq!(ids(json!({"data": {"models": ["a", "b"]}})), ["a", "b"]);
        assert!(ids(json!({"error": "no"})).is_empty());
        let one = |v: Value| read(&json!([v])).remove(0);
        assert_eq!(one(json!({"id": "a", "architecture": {"output_modalities": ["text", "image"]}})).makes, Some(vec![Kind::Image]));
        assert_eq!(one(json!({"id": "a", "types": "image_generation,video"})).makes, Some(vec![Kind::Image, Kind::Video]));
        assert_eq!(one(json!({"id": "a", "type": "image-to-video"})).makes, Some(vec![Kind::Video]));
        assert_eq!(one(json!({"id": "a", "type": "chat"})).makes, Some(vec![]));
        assert_eq!(one(json!({"id": "a", "task": "automatic-speech-recognition"})).makes, Some(vec![Kind::Text]));
        assert_eq!(one(json!({"id": "a", "type": "image-to-3d"})).makes, Some(vec![Kind::Mesh]));
        assert_eq!(one(json!({"id": "a", "type": "image-recognition"})).makes, Some(vec![]));
        // (a word that says nothing is as if it was not there)
        assert_eq!(one(json!({"id": "a", "type": "model"})).makes, None);
    }

    #[test]
    fn ids_of_a_relay_are_recognised() {
        assert_eq!(plain("black-forest-labs/FLUX.2-pro"), plain("flux-2-pro"));
        assert_eq!(plain("seedream-4-0-250828"), plain("seedream-4-0"));
        assert_eq!(plain("gpt-image-2-2026-04-21"), plain("gpt-image-2"));
        let f = found(&json!({"data": [{"id": "black-forest-labs/flux.2-pro"}, {"id": "gpt-image-2-2026-04-21"}, {"id": "gemini-3-pro-image-preview"}, {"id": "gpt-image-2:batch"},
            {"id": "gpt-6.3-astra"}, {"id": "deepseek-v4.1-flash"}, {"id": "sora-9-ultra"}, {"id": "text-embedding-3"}, {"id": "whisper-large-v3"}, {"id": "mistral-large-4"}, {"id": "kling-v9-turbo"}, {"id": "nano-banana-pro"}, {"id": "nano-banana-hd"}]}));
        assert_eq!(keys(&f), ["flux-2-pro", "gpt-image-2", "gemini-3-pro-image", "whisper-large-v3"]);
        assert_eq!(f.models[0].id, "black-forest-labs/flux.2-pro");
        // (what talks is none of its business; what looks like media and is none of ours is said)
        assert_eq!(f.unknown.iter().map(|l| l.id.as_str()).collect::<Vec<_>>(), ["sora-9-ultra", "kling-v9-turbo", "nano-banana-hd"]);
        let f = found(&json!(["nano-banana-pro", "nano-banana-2"]));
        assert_eq!(keys(&f), ["gemini-3-pro-image", "gemini-3-1-flash-image"]);
    }

    #[test]
    fn a_model_is_asked_where_its_relay_has_it() {
        let list = json!({"data": [
            {"id": "gemini-3-pro-image", "supported_endpoint_types": ["gemini", "openai"]},
            {"id": "gpt-image-2", "supported_endpoint_types": ["image-generation", "openai"]},
            {"id": "flux-2-pro", "supported_endpoint_types": ["bfl"]},
        ]});
        let paths = HashMap::from([("bfl".to_owned(), "https://relay.example/bfl/v1/flux-2-pro".to_owned())]);
        let mut o = at("https://relay.example/v1");
        let f = recognise(&o, &read(&list), &paths);
        // (only what is asked in another format than the provider's says so)
        let said: Vec<(&str, &str)> = f.models.iter().map(|m| (m.protocol.as_str(), m.base.as_str())).collect();
        assert_eq!(said, [(GEMINI, ""), ("", ""), ("bfl", "https://relay.example/bfl")]);
        o.models = f.models;
        let via = |k: &str| own_via(&o, catalog::model(k).unwrap()).map(|v| (v.proto.id.as_str(), v.base)).unwrap();
        assert_eq!(via("gemini-3-pro-image"), (GEMINI, "https://relay.example".to_owned()));
        assert_eq!(via("gpt-image-2"), (COMMON, "https://relay.example/v1".to_owned()));
        assert_eq!(via("flux-2-pro"), ("bfl", "https://relay.example/bfl".to_owned()));
    }

    #[test]
    fn a_model_listed_by_its_uses_is_called_by_the_one_at_hand() {
        let list = json!(["happyhorse-1.1-t2v", "happyhorse-1.1-i2v", "happyhorse-1.1-r2v", "kling-v3-omni"]);
        let f = found(&list);
        assert_eq!(keys(&f), ["happyhorse-1-1", "kling-3-0-omni"]);
        let m = &f.models[0];
        let ids: Vec<&str> = m.tasks.iter().map(|t| t.id.as_str()).collect();
        assert!(m.id.is_empty() && ids.contains(&"happyhorse-1.1-i2v") && ids.contains(&"happyhorse-1.1-t2v"), "{m:?}");
        let mut n = Names::default();
        let at = |n: &Names| m.tasks.iter().find(|t| n.all_hold(&t.when)).map(|t| t.id.as_str());
        assert_eq!(at(&n), Some("happyhorse-1.1-t2v"));
        n.set("first_frame", json!("there"));
        assert_eq!(at(&n), Some("happyhorse-1.1-i2v"));
    }

    #[test]
    fn the_models_one_is_named_like_come_first() {
        let all: Vec<&'static Model> = catalog().models.iter().collect();
        let near = |id: &str| read(&json!([id])).remove(0).near(&all).iter().map(|m| m.title.clone()).collect::<Vec<_>>();
        assert!(near("kling-v2-master").iter().all(|t| t.to_lowercase().contains("kling")) && !near("kling-v2-master").is_empty());
        assert!(near("nano-banana-hd")[0].starts_with("Nano Banana"));
        assert!(near("zzz-1").is_empty());
    }

    #[test]
    fn what_the_common_requests_cannot_ask_is_not_offered() {
        let o = at("https://relay.example");
        let can = |k: &str| own_can(&o, catalog::model(k).unwrap());
        assert!(can("flux-2-pro") && can("kling-3-0") && can("eleven-v3"));
        // (an upscaler has no prompt, music no voice, a lip sync needs the video nobody can send)
        assert!(!can("real-esrgan") && !can("eleven-music-v2") && !can("lipsync-2"));
        let f = found(&json!(["real-esrgan", "lipsync-2"]));
        assert!(f.models.is_empty() && f.unknown.iter().all(|l| l.is.is_some()));
    }

    /// What is recognised of lists fetched into a folder: `KORAT_LISTS=<folder> cargo test real_lists -- --ignored --nocapture`.
    #[test]
    #[ignore = "reads lists fetched by hand"]
    fn real_lists() {
        let dir = std::env::var("KORAT_LISTS").unwrap();
        for f in std::fs::read_dir(dir).unwrap().flatten().filter(|f| f.path().extension().is_some_and(|e| e == "json")) {
            let Ok(v) = serde_json::from_slice::<Value>(&std::fs::read(f.path()).unwrap()) else { continue };
            let list = read(&v);
            if list.len() < 3 {
                continue;
            }
            let r = recognise(&at("https://relay.example"), &list, &HashMap::new());
            println!("## {:?}: {} listed, {} ours, {} not known", f.file_name(), list.len(), r.models.len(), r.unknown.len());
            println!(
                "   {}",
                r.models
                    .iter()
                    .filter(|m| plain(&m.id) != plain(&m.key))
                    .map(|m| if m.tasks.is_empty() { format!("{}={}", m.id, m.key) } else { format!("{}={}", m.tasks.iter().map(|t| format!("{:?} {}", t.when, t.id)).collect::<Vec<_>>().join("/"), m.key) })
                    .collect::<Vec<_>>()
                    .join("  ")
            );
            println!("   ?? {}", r.unknown.iter().map(|l| if l.is.is_some() { format!("({})", l.id) } else { l.id.clone() }).collect::<Vec<_>>().join("  "));
        }
    }
}
