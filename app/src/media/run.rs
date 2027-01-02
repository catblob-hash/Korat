//! A node's requests carried out: files put up, the request sent, its task followed, what it made fetched and kept.
//! What was paid for is never asked for twice: results stay on this disk by what was asked for, and a task that was sent
//! but not finished when the app left is followed on. Blocking; runs on a thread of its own.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime};

use serde_json::{Map, Value, json};

use super::catalog::{Ask, Auth, Flow, Kind, Model, Provider, Request, Route, Take, Widget, Wk, choice_text};
use super::sign;
use super::template::{self, FILE, Names, at, fill, text, write};
use crate::graph::{self, Px};
use crate::imgops;
use crate::net;

pub mod custom;

/// What "stopped by the user" says, as a backend's job does.
pub const CANCELLED: &str = "cancelled";

/// Who a request goes to, and how.
#[derive(Clone, Debug)]
pub struct Via {
    /// The provider chosen (a catalogue's, or one of the user's own).
    pub provider: String,
    pub name: String,
    /// Whose way of speaking it is.
    pub proto: &'static Provider,
    pub route: &'static Route,
    /// What it calls the model.
    pub model: String,
    pub base: String,
    /// What it calls it for one use or another, where that has names of its own (the first whose conditions hold).
    pub tasks: Vec<super::Task>,
    /// One of the user's own: everything goes to its address, with its one key.
    pub own: bool,
}

/// A key, as a thread takes it: where it is kept, and what is in it once read.
#[derive(Clone, Debug, Default)]
pub struct Key {
    pub id: String,
    pub cred: BTreeMap<String, String>,
}

#[derive(Clone, Debug)]
pub enum File {
    Image(Px),
    Mask(Px),
    /// A video or a sound (and the hash it flows with).
    Path(PathBuf, u64),
}

impl File {
    fn hash(&self) -> u64 {
        match self {
            File::Image(p) | File::Mask(p) => p.hash,
            File::Path(_, h) => *h,
        }
    }
}

/// One request: the widgets' values (what is not there left out) and the files by input.
#[derive(Clone, Debug, Default)]
pub struct Item {
    pub values: BTreeMap<String, Value>,
    pub files: BTreeMap<String, Vec<File>>,
}

pub struct Go {
    pub model: &'static Model,
    pub via: Via,
    pub key: Option<Key>,
    pub items: Vec<Item>,
    /// The provider's own options, as they stand.
    pub opts: Map<String, Value>,
    /// Where results are kept.
    pub store: PathBuf,
    /// Ask again even for what was made before.
    pub force: bool,
    /// The last answer to a request the user wrote, as it is shown (null: none).
    pub said: Mutex<Value>,
}

/// A result: its file in the store and its bytes, and which of the model's outputs it is (0: the first, then its `more`).
#[derive(Clone, Debug)]
pub struct Got {
    pub file: PathBuf,
    pub bytes: Arc<Vec<u8>>,
    pub out: usize,
}

/// A result as it came: what its address or its route calls such a file (`glb`; none: nothing said).
#[derive(Default)]
struct Piece {
    out: usize,
    bytes: Vec<u8>,
    ext: Option<String>,
    /// Out of an archive: its name in it, and what else was there (an .obj's materials and pictures).
    name: Option<String>,
    beside: Vec<(String, Vec<u8>)>,
    /// The address it came from (one that needs no key).
    from: Option<String>,
}

/// How far a node is: what is going on, and how much of all its requests is done (0–1; below 0: not known).
pub type Tell<'a> = dyn Fn(&'static str, f32) + Sync + 'a;

/// How many of a node's requests are under way at once.
const AT_ONCE: usize = 3;
const SUBMIT_MOST: Duration = Duration::from_secs(20 * 60);
const ASK_MOST: Duration = Duration::from_secs(60);
const FILE_MOST: Duration = Duration::from_secs(30 * 60);
/// A task is followed for this long.
const TASK_MOST: Duration = Duration::from_secs(3 * 3600);
/// One sent to be made when the service has time (the provider's option `off_peak`) is asked for less often, and for this
/// long: those that have it promise two days.
const SLOW_MOST: Duration = Duration::from_secs(49 * 3600);
const SLOW_EVERY: f64 = 30.0;
/// A task sent before the app left is worth following for this long.
const TASK_KEPT: u64 = 50 * 3600;
const ANSWER_MOST: u64 = 1 << 30;

pub fn now() -> u64 {
    SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

// ---------------------------------------------------------------- all of a node's requests

/// Carries out a node's requests, a few at a time: what each made, in their order. One that fails stops those not sent
/// yet; what the others made is kept for the next run.
pub fn go(g: &Go, cancel: &AtomicBool, tell: &Tell) -> Result<Vec<Got>, String> {
    let mut seen: HashMap<String, usize> = HashMap::new();
    // (the same request twice in one run: two results)
    let names: Vec<String> = g
        .items
        .iter()
        .map(|i| {
            let h = item_hash(g, i);
            let k = seen.entry(h.clone()).or_insert(0);
            *k += 1;
            if *k == 1 { h } else { format!("{h}-{k}") }
        })
        .collect();
    let next = AtomicUsize::new(0);
    let failed: Mutex<Option<String>> = Mutex::new(None);
    let made: Vec<Mutex<Vec<Got>>> = g.items.iter().map(|_| Mutex::new(Vec::new())).collect();
    let far: Vec<Mutex<f32>> = g.items.iter().map(|_| Mutex::new(0.0)).collect();
    let many = g.items.len().max(1);
    std::thread::scope(|s| {
        for _ in 0..many.min(AT_ONCE) {
            s.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Ordering::SeqCst);
                    if i >= g.items.len() || cancel.load(Ordering::SeqCst) || lock(&failed).is_some() {
                        return;
                    }
                    let tell = |stage: &'static str, f: f32| {
                        // (one request whose service does not say how far it is: none is shown)
                        if many == 1 && f < 0.0 {
                            return tell(stage, -1.0);
                        }
                        *lock(&far[i]) = f.max(0.0);
                        tell(stage, far.iter().map(|m| *lock(m)).sum::<f32>() / many as f32);
                    };
                    match one(g, &g.items[i], &names[i], cancel, &tell) {
                        Ok(v) => {
                            *lock(&made[i]) = v;
                            *lock(&far[i]) = 1.0;
                        }
                        Err(e) => {
                            lock(&failed).get_or_insert(e);
                        }
                    }
                }
            });
        }
    });
    if cancel.load(Ordering::SeqCst) {
        return Err(CANCELLED.into());
    }
    if let Some(e) = lock(&failed).take() {
        return Err(e);
    }
    Ok(made.into_iter().flat_map(|m| m.into_inner().unwrap_or_else(|p| p.into_inner())).collect())
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

/// What a request's result depends on (not the key it is paid with).
fn item_hash(g: &Go, i: &Item) -> String {
    let files: BTreeMap<&String, Vec<u64>> = i.files.iter().map(|(k, v)| (k, v.iter().map(File::hash).collect())).collect();
    let all = json!([g.model.key, g.via.provider, g.via.model, g.via.tasks, g.via.base, i.values, files, super::marks(&g.via, &g.opts)]);
    sign::hex(&sign::sha256(all.to_string().as_bytes())[..16])
}

fn one(g: &Go, item: &Item, name: &str, cancel: &AtomicBool, tell: &Tell) -> Result<Vec<Got>, String> {
    let dir = g.store.join(name);
    if !g.force
        && let Some(v) = kept(&dir)
    {
        if let Some(said) = std::fs::read(dir.join(ANSWER)).ok().and_then(|b| serde_json::from_slice(&b).ok()) {
            *lock(&g.said) = said;
        }
        return Ok(v);
    }
    let own = custom::is(g.model);
    let record = if own { custom::asked_name(g, item, name) } else { name.to_owned() };
    let call = Call { g, cancel, files: Mutex::new(Vec::new()), record: g.store.join("tasks").join(format!("{record}.json")) };
    let r = if own { custom::run(&call, item, tell) } else { call.run(item, tell) };
    let bytes = r.map_err(|e| if e == CANCELLED { e } else { call.hide(format!("{}：{e}", g.via.name)) })?;
    note_addresses(&g.store, &bytes);
    let made = keep(&dir, g.model, bytes)?;
    if own {
        let _ = std::fs::write(dir.join(ANSWER), lock(&g.said).to_string());
    }
    Ok(made)
}

/// The last answers to the requests the user wrote, whole ([`custom`]'s), and what is shown of one beside its results.
const ANSWERS: &str = "answers";
const ANSWER: &str = "answer.json";

// ---------------------------------------------------------------- where a file came from

/// The addresses results were fetched from, by what is in them: a service that takes only addresses is given that of a
/// file another request made, while it holds.
const FROM: &str = "from";
/// (services keep what they made for a day, some for less)
const FROM_KEPT: u64 = 20 * 3600;

fn note_addresses(store: &Path, list: &[Piece]) {
    let dir = store.join(FROM);
    for p in list {
        if let Some(url) = &p.from
            && std::fs::create_dir_all(&dir).is_ok()
        {
            let note = json!({"url": url, "at": now()}).to_string();
            // (a picture goes on as its pixels)
            if matches!(imgops::kind_of(&p.bytes).1, "png" | "jpg" | "webp")
                && let Ok(img) = image::load_from_memory(&p.bytes)
            {
                let _ = std::fs::write(dir.join(name_of_pixels(&Px::rgba(img.to_rgba8()))), &note);
            }
            let _ = std::fs::write(dir.join(name_of(&p.bytes)), note);
        }
    }
}

/// The address a file came from, while it holds (`bytes`: as it is sent).
fn address_for(store: &Path, f: &File, bytes: &[u8]) -> Option<String> {
    let own = match f {
        File::Image(p) => read_address(&store.join(FROM).join(name_of_pixels(p))),
        File::Mask(_) => None,
        // (as it was fetched, which is not always how it is sent)
        File::Path(p, _) => crate::origin::without(p).ok().and_then(|b| address_of(store, &b)),
    };
    own.or_else(|| address_of(store, bytes))
}

fn name_of_pixels(p: &Px) -> String {
    format!("px-{:016x}-{}x{}", p.hash, p.w, p.h)
}

fn address_of(store: &Path, bytes: &[u8]) -> Option<String> {
    read_address(&store.join(FROM).join(name_of(bytes)))
}

fn read_address(note: &Path) -> Option<String> {
    let v: Value = serde_json::from_slice(&std::fs::read(note).ok()?).ok()?;
    (now().saturating_sub(v["at"].as_u64()?) < FROM_KEPT).then(|| v["url"].as_str().map(str::to_owned)).flatten()
}

fn name_of(bytes: &[u8]) -> String {
    sign::hex(&sign::sha256(bytes)[..16])
}

// ---------------------------------------------------------------- what is kept

/// The results in a folder of the store, if it is whole.
fn kept(dir: &Path) -> Option<Vec<Got>> {
    // (a name, or one with the number of its output)
    let list: Vec<Value> = serde_json::from_slice(&std::fs::read(dir.join("made.json")).ok()?).ok()?;
    let v: Option<Vec<Got>> = list
        .iter()
        .map(|f| {
            let (name, out) = (f.as_str().or_else(|| f[0].as_str())?, f[1].as_u64().unwrap_or(0) as usize);
            Some(Got { file: dir.join(name), bytes: Arc::new(std::fs::read(dir.join(name)).ok()?), out })
        })
        .collect();
    // (used again: the last to go)
    let _ = std::fs::write(dir.join("made.json"), json!(list).to_string());
    v.filter(|v| !v.is_empty())
}

fn keep(dir: &Path, m: &Model, list: Vec<Piece>) -> Result<Vec<Got>, String> {
    let failed = |e: std::io::Error| format!("存不了结果：{e}");
    let _ = std::fs::remove_dir_all(dir);
    std::fs::create_dir_all(dir).map_err(failed)?;
    let mut out = Vec::new();
    let mut names = Vec::new();
    for (i, p) in list.into_iter().enumerate() {
        let more = p.out.checked_sub(1).and_then(|k| m.more.get(k));
        let ext = if custom::is(m) { p.ext.clone().unwrap_or_else(|| "bin".into()) } else { extension(&p.bytes, more.map_or(m.out, |o| o.ty), p.ext.as_deref()) };
        let f = match &p.name {
            // (with what lay beside it, in a folder of their own)
            Some(name) => {
                for (n, b) in p.beside.iter().map(|(n, b)| (n, b)).chain([(name, &p.bytes)]) {
                    let to = dir.join((i + 1).to_string()).join(n);
                    to.parent().map_or(Ok(()), std::fs::create_dir_all).and_then(|()| std::fs::write(to, b)).map_err(failed)?;
                }
                format!("{}/{name}", i + 1)
            }
            None => {
                let f = format!("{}{}.{ext}", i + 1, more.map(|o| format!("-{}", o.key)).unwrap_or_default());
                std::fs::write(dir.join(&f), &p.bytes).map_err(failed)?;
                f
            }
        };
        out.push(Got { file: dir.join(&f), bytes: Arc::new(p.bytes), out: p.out });
        names.push(if p.out == 0 { json!(f) } else { json!([f, p.out]) });
    }
    // (last: a folder without it is not whole)
    std::fs::write(dir.join("made.json"), json!(names).to_string()).map_err(failed)?;
    Ok(out)
}

/// What a file is called by its first bytes, else as was said (`said`), else as its kind mostly is.
fn extension(b: &[u8], kind: Kind, said: Option<&str>) -> String {
    match kind {
        Kind::Text => said.unwrap_or("txt").to_owned(),
        _ if said.is_none() && crate::formats::sniff(b).is_none() => match kind {
            Kind::Image | Kind::Mask => "png",
            Kind::Video => "mp4",
            Kind::Audio => "mp3",
            Kind::Mesh => "glb",
            Kind::Splat => "ply",
            Kind::Motion => "bvh",
            Kind::Midi => "mid",
            _ => "bin",
        }
        .to_owned(),
        _ => crate::formats::ending_of(b, said.map(str::to_owned), ""),
    }
}

const ENDINGS_MESH: &[&str] = &["glb", "gltf", "fbx", "usdz", "usd", "usdc", "usda", "obj", "stl", "ply", "3mf", "off", "dae", "3ds"];

/// What files of a kind are called, the most complete first (nothing: any name).
fn endings(kind: Kind) -> &'static [&'static str] {
    match kind {
        Kind::Mesh => ENDINGS_MESH,
        Kind::Splat => &["ply", "spz", "splat", "ksplat", "sog"],
        Kind::Motion => &["bvh", "vrma", "vmd", "fbx", "glb", "npz", "npy", "c3d", "trc", "json"],
        Kind::Midi => &["mid", "midi"],
        _ => &[],
    }
}

/// What an archive's files of a kind may be called.
fn packed(kind: Kind) -> &'static [&'static str] {
    match kind {
        Kind::Audio => crate::outputs::AUDIO,
        Kind::Image => crate::outputs::IMAGE,
        Kind::Video => crate::outputs::VIDEO,
        Kind::Text => &["md", "txt"],
        k => endings(k),
    }
}

/// The file of a kind (or of the ending `ext`) in an archive, with all that is beside it there. What is no archive is the
/// file itself.
fn unpacked(b: Vec<u8>, kind: Kind, ext: &str) -> Result<Vec<Piece>, String> {
    if !b.starts_with(b"PK\x03\x04") {
        return Ok(vec![Piece { bytes: b, ext: (!ext.is_empty()).then(|| ext.to_owned()), ..Piece::default() }]);
    }
    let bad = |e: String| format!("结果的压缩包读不了：{e}");
    let mut zip = zip::ZipArchive::new(std::io::Cursor::new(b)).map_err(|e| bad(e.to_string()))?;
    let mut all: Vec<(String, Vec<u8>)> = Vec::new();
    let mut sum = 0;
    for i in 0..zip.len() {
        let mut f = zip.by_index(i).map_err(|e| bad(e.to_string()))?;
        // (nothing goes outside the folder it is unpacked into)
        let Some(name) = f.enclosed_name().filter(|_| !f.is_dir()).map(|p| p.to_string_lossy().replace('\\', "/")) else { continue };
        if name.starts_with("__MACOSX") || name.ends_with(".DS_Store") {
            continue;
        }
        let mut out = Vec::new();
        (&mut f).take(ANSWER_MOST * 4 - sum).read_to_end(&mut out).map_err(|e| bad(e.to_string()))?;
        sum += out.len() as u64;
        if sum >= ANSWER_MOST * 4 {
            return Err(bad("太大了".into()));
        }
        all.push((name, out));
    }
    // (an .obj says of itself only what it is called)
    let wanted: Vec<&str> = if ext.is_empty() { packed(kind).to_vec() } else { vec![ext] };
    let Some(i) = wanted.iter().find_map(|e| all.iter().position(|(n, _)| ending(n).as_deref() == Some(e))) else { return Err("结果的压缩包里没有要的文件".into()) };
    // (sounds and pictures stand each for itself: the parts of a song)
    if matches!(kind, Kind::Audio | Kind::Image | Kind::Video) {
        let e = ending(&all[i].0);
        all.sort_by(|a, b| a.0.cmp(&b.0));
        return Ok(all.into_iter().filter(|(n, _)| ending(n) == e).map(|(name, bytes)| Piece { bytes, ext: e.clone(), name: Some(name), ..Piece::default() }).collect());
    }
    let (name, bytes) = all.remove(i);
    Ok(vec![Piece { bytes, ext: ending(&name), name: Some(name), beside: all, ..Piece::default() }])
}

/// A filled body as the fields of a web form (application/x-www-form-urlencoded).
fn coded(body: &Value) -> Body {
    let mut out = String::new();
    for (k, v) in body.as_object().into_iter().flatten() {
        for (i, part) in [k.clone(), text(v)].iter().enumerate() {
            out.push_str(if i == 1 {
                "="
            } else if out.is_empty() {
                ""
            } else {
                "&"
            });
            for b in part.bytes() {
                match b {
                    b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'-' | b'.' | b'_' | b'~' => out.push(b as char),
                    b => out.push_str(&format!("%{b:02X}")),
                }
            }
        }
    }
    Body::Raw("application/x-www-form-urlencoded".into(), out.into_bytes())
}

/// The ending of the file an address names.
fn ending(url: &str) -> Option<String> {
    let path = url.split(['?', '#']).next()?;
    let (_, ext) = path.rsplit('/').next()?.rsplit_once('.')?;
    ((1..=8).contains(&ext.len()) && ext.bytes().all(|c| c.is_ascii_alphanumeric())).then(|| ext.to_ascii_lowercase())
}

/// What the store holds at most; the oldest used go first. Called at start, when no node holds any of it.
pub fn prune(store: &Path, most: u64) {
    let Ok(rd) = std::fs::read_dir(store) else { return };
    let mut all: Vec<(SystemTime, u64, PathBuf)> = rd
        .flatten()
        .filter(|e| e.path().is_dir() && e.file_name() != "tasks" && e.file_name() != FROM && e.file_name() != ANSWERS)
        .map(|e| {
            let size = size_of(&e.path());
            let used = std::fs::metadata(e.path().join("made.json")).and_then(|m| m.modified()).unwrap_or(SystemTime::UNIX_EPOCH);
            (used, size, e.path())
        })
        .collect();
    all.sort_by(|a, b| b.0.cmp(&a.0));
    let mut sum = 0;
    for (_, size, path) in all {
        sum += size;
        if sum > most {
            let _ = std::fs::remove_dir_all(path);
        }
    }
    for (folder, most) in [("tasks", TASK_KEPT), (FROM, FROM_KEPT), (ANSWERS, FROM_KEPT)] {
        for e in std::fs::read_dir(store.join(folder)).into_iter().flatten().flatten() {
            let old = e.metadata().and_then(|m| m.modified()).ok().and_then(|t| t.elapsed().ok()).is_none_or(|d| d.as_secs() > most);
            if old {
                let _ = std::fs::remove_file(e.path());
            }
        }
    }
}

fn size_of(dir: &Path) -> u64 {
    std::fs::read_dir(dir).into_iter().flatten().flatten().filter_map(|f| Some((f.path(), f.metadata().ok()?))).map(|(p, m)| if m.is_dir() { size_of(&p) } else { m.len() }).sum()
}

// ---------------------------------------------------------------- files as a request carries them

/// A file ready to go: its bytes, its type and a name.
struct Ready {
    bytes: Vec<u8>,
    mime: &'static str,
    name: String,
}

fn mime_of(path: &Path, bytes: &[u8]) -> &'static str {
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or_default().to_lowercase();
    match ext.as_str() {
        "mp4" | "m4v" => "video/mp4",
        "mov" => "video/quicktime",
        "webm" => "video/webm",
        "mkv" => "video/x-matroska",
        "avi" => "video/x-msvideo",
        "wav" => "audio/wav",
        "mp3" => "audio/mpeg",
        "flac" => "audio/flac",
        "m4a" => "audio/mp4",
        "aac" => "audio/aac",
        "ogg" | "opus" => "audio/ogg",
        "glb" => "model/gltf-binary",
        "gltf" => "model/gltf+json",
        "obj" => "model/obj",
        "stl" => "model/stl",
        "3mf" => "model/3mf",
        "usdz" => "model/vnd.usdz+zip",
        "fbx" | "ply" | "off" | "usd" | "splat" | "spz" | "ksplat" | "sog" | "bvh" | "step" | "stp" | "iges" => "application/octet-stream",
        "dae" => "model/vnd.collada+xml",
        "mid" | "midi" => "audio/midi",
        "pdf" => "application/pdf",
        "svg" => "image/svg+xml",
        "csv" => "text/csv",
        "json" => "application/json",
        "zip" => "application/zip",
        "docx" => "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "pptx" => "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        "xlsx" => "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "txt" | "srt" | "vtt" | "ass" | "md" | "tsv" | "tex" | "pdb" | "cif" | "sdf" => "text/plain",
        "html" => "text/html",
        "xml" | "musicxml" => "application/xml",
        _ => imgops::kind_of(bytes).0,
    }
}

/// A mask as a provider reads it: white, black or clear where the picture is to be made anew.
fn mask_bytes(m: &Px, way: &str) -> Vec<u8> {
    match way {
        "black" => imgops::png_gray(m.w, m.h, &m.px.iter().map(|v| 255 - v).collect::<Vec<_>>()),
        "alpha" => imgops::png_rgba(m.w, m.h, &m.px.iter().flat_map(|v| [0, 0, 0, 255 - v]).collect::<Vec<_>>()),
        _ => imgops::png_gray(m.w, m.h, &m.px),
    }
}

/// `types`: the ones the service takes (none: any); what is none of them is made the first. `like`: the size of the
/// picture a mask is of (services want them the same).
fn ready(f: &File, key: &str, types: &[&str], mask: &str, like: Option<(u32, u32)>) -> Result<Ready, String> {
    Ok(match f {
        File::Image(p) if types.first() == Some(&"image/jpeg") => {
            // (no transparency in it: over white)
            let rgb: Vec<u8> = p.px.chunks_exact(4).flat_map(|c| [0, 1, 2].map(|i| ((u32::from(c[i]) * u32::from(c[3]) + 255 * (255 - u32::from(c[3])) + 127) / 255) as u8)).collect();
            let mut bytes = Vec::new();
            image::codecs::jpeg::JpegEncoder::new_with_quality(&mut bytes, 95).encode(&rgb, p.w, p.h, image::ExtendedColorType::Rgb8).map_err(|e| e.to_string())?;
            Ready { bytes, mime: "image/jpeg", name: format!("{key}.jpg") }
        }
        File::Image(p) => {
            let opaque = p.px.chunks_exact(4).all(|c| c[3] == 255);
            let bytes = if opaque {
                let mut out = Vec::new();
                let rgb: Vec<u8> = p.px.chunks_exact(4).flat_map(|c| [c[0], c[1], c[2]]).collect();
                image::ImageEncoder::write_image(image::codecs::png::PngEncoder::new(&mut out), &rgb, p.w, p.h, image::ExtendedColorType::Rgb8).map_err(|e| e.to_string())?;
                out
            } else {
                imgops::png_rgba(p.w, p.h, &p.px)
            };
            Ready { bytes, mime: "image/png", name: format!("{key}.png") }
        }
        File::Mask(m) => {
            let fit = like.filter(|s| *s != (m.w, m.h)).map(|(w, h)| Px::gray(crate::ops::fit_mask(&m.to_gray(), w, h)));
            Ready { bytes: mask_bytes(fit.as_ref().unwrap_or(m), mask), mime: "image/png", name: format!("{key}.png") }
        }
        File::Path(p, _) => {
            let bytes = crate::origin::without(p).map_err(|e| format!("读不了 {}：{e}", p.display()))?;
            let mime = mime_of(p, &bytes);
            let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("bin").to_lowercase();
            // (types may be said as endings: `.glb`)
            if !types.is_empty() && !types.iter().any(|t| t.strip_prefix('.').map_or(*t == mime, |t| t == ext)) {
                let bin = || graph::ffmpeg().ok_or("要 ffmpeg 才能处理音视频：装上它（如 brew install ffmpeg）");
                match types[0] {
                    "audio/mpeg" => return Ok(Ready { bytes: to_mp3(&bin()?, p)?, mime: "audio/mpeg", name: format!("{key}.mp3") }),
                    "audio/wav" => {
                        let sound = graph::load_pcm(&bin()?, p, None)?;
                        return Ok(Ready { bytes: whole_samples(graph::wav_bytes(&sound)), mime: "audio/wav", name: format!("{key}.wav") });
                    }
                    "video/mp4" => return Ok(Ready { bytes: graph::mp4_bytes(&bin()?, p)?, mime: "video/mp4", name: format!("{key}.mp4") }),
                    // (a model of another format is written as one it takes)
                    _ if types.contains(&".glb") && ENDINGS_MESH.contains(&ext.as_str()) => {
                        let made = crate::mesh::load(p).map(|s| crate::mesh::gltf::write(&s)).map_err(|e| format!("把 .{ext} 转成 GLB 没成功：{e}"))?;
                        return Ok(Ready { bytes: made, mime: "model/gltf-binary", name: format!("{key}.glb") });
                    }
                    _ if types.iter().all(|t| t.starts_with('.')) => return Err(format!("它不收 .{ext}，只收 {}", types.join(" "))),
                    _ => {}
                }
            }
            let bytes = if mime == "audio/wav" { whole_samples(bytes) } else { bytes };
            Ready { mime, name: format!("{key}.{ext}"), bytes }
        }
    })
}

/// `mime` of a route or its provider for a file: the types taken, by input, else by what it is, or one for all pictures.
fn wants<'a>(m: &'a Option<Value>, input: &str, f: &File) -> Option<Vec<&'a str>> {
    let kind = match f {
        File::Image(_) => "image",
        File::Mask(_) => "mask",
        File::Path(p, _) => mime_of(p, &[]).split('/').next().unwrap_or_default(),
    };
    let v = match m.as_ref()? {
        Value::Object(o) => o.get(input).or_else(|| o.get(kind)).or_else(|| o.get("*"))?,
        v => v,
    };
    Some(match v {
        Value::Array(l) => l.iter().filter_map(Value::as_str).collect(),
        v => v.as_str().into_iter().collect(),
    })
}

/// A sound as MP3, for services that take no other.
fn to_mp3(bin: &Path, p: &Path) -> Result<Vec<u8>, String> {
    let out = crate::proc::command(bin).args(["-v", "error", "-i"]).arg(p).args(["-vn", "-b:a", "320k", "-f", "mp3", "-"]).stdin(std::process::Stdio::null()).output().map_err(|e| format!("ffmpeg：{e}"))?;
    if !out.status.success() || out.stdout.is_empty() {
        return Err(format!("ffmpeg 没能存音频：{}", String::from_utf8_lossy(&out.stderr).trim()));
    }
    Ok(out.stdout)
}

/// A WAV of 32-bit float samples (as the nodes here write them) made one of 16-bit samples, which every service reads;
/// any other is left as it is.
fn whole_samples(b: Vec<u8>) -> Vec<u8> {
    let num = |at: usize, n: usize| b.get(at..at + n).map_or(0, |s| s.iter().rev().fold(0usize, |v, x| v << 8 | *x as usize));
    if !b.starts_with(b"RIFF") {
        return b;
    }
    let (mut at, mut form) = (12, None);
    while at + 8 <= b.len() {
        let size = num(at + 4, 4);
        match &b[at..at + 4] {
            b"fmt " => {
                // (an extensible header says what it holds further on)
                let kind = if num(at + 8, 2) == 0xfffe { num(at + 32, 2) } else { num(at + 8, 2) };
                form = Some((kind, num(at + 10, 2), num(at + 12, 4), num(at + 22, 2)));
            }
            b"data" => {
                let Some((3, channels, rate, 32)) = form else { return b };
                let end = (at + 8).saturating_add(size).min(b.len());
                let pcm: Vec<u8> = b[at + 8..end].chunks_exact(4).flat_map(|c| ((f32::from_le_bytes([c[0], c[1], c[2], c[3]]).clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes()).collect();
                return pcm_wav(&pcm, rate as u32, channels as u16);
            }
            _ => {}
        }
        at = at.saturating_add(8 + size + size % 2);
    }
    b
}

// ---------------------------------------------------------------- one request

enum Body {
    None,
    Json(Vec<u8>),
    /// (its type)
    Raw(String, Vec<u8>),
}

#[derive(Default)]
struct Reply {
    status: u16,
    json: Value,
    bytes: Vec<u8>,
    /// What it says it is ("": nothing).
    mime: String,
    /// What it says it is called.
    name: String,
    again: Option<f64>,
}

struct Call<'a> {
    g: &'a Go,
    cancel: &'a AtomicBool,
    files: Mutex<Vec<Arc<Ready>>>,
    /// Where the task under way is written down, to be followed on if the app leaves.
    record: PathBuf,
}

/// A failure of a request: whether asking again could go better.
struct Fault {
    words: String,
    passing: bool,
    status: u16,
}

impl From<Fault> for String {
    fn from(f: Fault) -> String {
        f.words
    }
}

impl Call<'_> {
    fn cancelled(&self) -> bool {
        self.cancel.load(Ordering::SeqCst)
    }

    /// Waits, unless it is cancelled meanwhile.
    fn rest(&self, secs: f64) -> Result<(), String> {
        let until = Instant::now() + Duration::from_secs_f64(secs.clamp(0.0, 600.0));
        while Instant::now() < until {
            if self.cancelled() {
                return Err(CANCELLED.into());
            }
            std::thread::sleep(Duration::from_millis(100).min(until.saturating_duration_since(Instant::now())));
        }
        if self.cancelled() { Err(CANCELLED.into()) } else { Ok(()) }
    }

    /// A message with the key taken out of it.
    fn hide(&self, mut s: String) -> String {
        for v in self.g.key.iter().flat_map(|k| k.cred.values()).filter(|v| v.len() > 5) {
            s = s.replace(v.as_str(), "•••");
        }
        s
    }

    fn flow(&self, ask: &Ask) -> Result<&'static Flow, String> {
        self.g.via.proto.flows.get(ask.flow).ok_or_else(|| "目录里没有这种走法".to_owned())
    }

    /// The whole request of an item: sent (or a task of before followed), waited for, its results' bytes.
    fn run(&self, item: &Item, tell: &Tell) -> Result<Vec<Piece>, String> {
        let (via, record) = (&self.g.via, &self.record);
        let mut names = Names::default();
        for (k, v) in &item.values {
            names.plain.insert(k.clone(), choice_text(v));
            let word = via.route.map.get(k).and_then(|m| m.get(&choice_text(v))).cloned();
            names.set(k, word.unwrap_or_else(|| v.clone()));
        }
        for (k, v) in &item.files {
            // (what is there, for the conditions; the files themselves once the request is picked)
            let many = self.g.model.inputs.iter().any(|i| i.key == *k && i.max > 1);
            names.set(k, if many { json!(vec!["there"; v.len()]) } else { json!("there") });
        }
        names.set("opt", Value::Object(self.g.opts.clone()));
        names.set("var", Value::Object(via.proto.vars_at(&via.base)));
        let ask = via.route.asks().into_iter().find(|a| names.all_hold(a.when)).ok_or_else(|| self.wanting(&names))?;
        // (nothing wired is left out in silence)
        // (a table is not read yet: what the request takes of it is named in its body)
        let told = |i: &str| via.route.how.of(i).or_else(|| via.proto.how.of(i)) == Some("table") && ask.body.to_string().contains(&format!("\"${i}."));
        if let Some(i) = self.g.model.inputs.iter().filter(|i| item.files.contains_key(&i.key) && !told(&i.key)).find(|i| idle(via.route, &via.proto.flows, &ask, &names, &i.key)) {
            return Err(format!("这样接，{} 用不上「{}」", via.name, crate::i18n::tr(i.label().0)));
        }
        let id = if via.tasks.is_empty() {
            if ask.id.is_empty() || via.model != via.route.id { via.model.as_str() } else { ask.id }
        } else {
            via.tasks.iter().find(|t| names.all_hold(&t.when)).map(|t| t.id.as_str()).ok_or_else(|| format!("这样接，{} 没有能用的 {}", via.name, self.g.model.title))?
        };
        names.set("model", json!(id));
        names.set("cred", json!(self.g.key.as_ref().map(|k| k.cred.clone()).unwrap_or_default()));
        names.set("uuid", json!(uuid()));
        names.set("now", json!(now()));
        let flow = self.flow(&ask)?;

        // (a task sent before the app left, or before the connection broke)
        if !self.g.force
            && let Some(old) = std::fs::read(record).ok().and_then(|b| serde_json::from_slice::<Value>(&b).ok())
            && old["flow"] == ask.flow
            && now().saturating_sub(old["at"].as_u64().unwrap_or(0)) < TASK_KEPT
            && self.g.key.as_ref().is_none_or(|k| old["key"] == k.id.as_str())
        {
            let mut n = names.clone();
            n.set("submit", old["submit"].clone());
            n.set("task", old["task"].clone());
            match self.follow(flow, &mut n, old["step"].as_u64().unwrap_or(0) as usize, tell) {
                Ok(v) => {
                    let _ = std::fs::remove_file(record);
                    return Ok(v);
                }
                Err(e) if e == CANCELLED => return Err(e),
                // (it is gone or it failed: sent anew)
                Err(_) => drop(std::fs::remove_file(record)),
            }
        }

        let mut headers: Vec<(String, String)> = Vec::new();
        self.files_in(item, &ask, &mut names, &mut headers, tell)?;
        for h in [&via.proto.headers, &flow.submit.headers, ask.headers[0], ask.headers[1]] {
            put_headers(&mut headers, h, &names);
        }
        let path = if ask.path.is_empty() { &flow.submit.path } else { ask.path };
        let template = if ask.body.is_null() { &flow.submit.body } else { ask.body };
        let body = match fill(template, &names) {
            Some(b) => b,
            None if template.is_null() => Value::Null,
            None => return Err("什么都没填".into()),
        };
        let form = ask.form || flow.submit.form == Value::Bool(true);
        let action = if ask.action.is_empty() { &flow.submit.action } else { ask.action };
        tell("sending", 0.0);
        if self.cancelled() {
            return Err(CANCELLED.into());
        }
        let mut tries = 0;
        let reply = loop {
            let packed = if flow.submit.raw {
                self.bare(&body).ok_or("没有可发的文件")?
            } else if flow.submit.form == json!("url") {
                coded(&body)
            } else if form {
                self.form(&body)?
            } else if body.is_null() {
                Body::None
            } else {
                Body::Json(body.to_string().into_bytes())
            };
            match self.ask(&flow.submit, path, &headers, packed, action, SUBMIT_MOST, &names, flow) {
                Ok(r) => break r,
                // (too many at once, or it never got there: nothing was made of it)
                Err(f) if f.passing && tries < 6 => {
                    tries += 1;
                    tell("queued", 0.0);
                    self.rest(2f64.powi(tries))?;
                }
                Err(f) => return Err(f.into()),
            }
        };
        names.set("submit", reply.json.clone());
        if !flow.task.is_empty() {
            let task = flow.task.iter().find_map(|p| at(&reply.json, p).first().map(|v| (*v).clone()).filter(|v| !v.is_null()));
            match task {
                Some(t) => names.set("task", t),
                None => return Err(self.words(&reply, flow).map_or("它没说任务的编号".into(), |w| w)),
            }
        }
        names.set("flow", json!(ask.flow));
        if flow.poll.is_none() {
            return self.take(flow, &reply, &mut names, 0, tell);
        }
        self.note(&names, 0);
        let r = self.follow(flow, &mut names, 0, tell);
        // (only one the connection broke on is worth following again)
        if !matches!(&r, Err(e) if e.starts_with(LOST)) {
            let _ = std::fs::remove_file(record);
        }
        r
    }

    /// The task under way written down (`step`: which of the flow's `fetch` it is the task of, from 1; 0: what was sent).
    fn note(&self, names: &Names, step: usize) {
        if let Some(dir) = self.record.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        let get = |k: &str| names.get(k).unwrap_or_default();
        let note = json!({"flow": get("flow"), "at": now(), "key": self.g.key.as_ref().map(|k| &k.id), "submit": get("submit"), "task": get("task"), "step": step});
        let _ = std::fs::write(&self.record, note.to_string());
    }

    /// Why no request fits what is wired: the input one of them waits for, if that is all.
    fn wanting(&self, names: &Names) -> String {
        let input = |c: &String| self.g.model.inputs.iter().find(|i| i.key == *c);
        let one = self.g.via.route.asks().iter().find_map(|a| {
            let mut open = a.when.iter().filter(|c| !names.holds(c));
            open.next().and_then(input).filter(|_| open.next().is_none())
        });
        one.map_or_else(|| "这样接它做不了".to_owned(), |i| format!("{} 上要接「{}」", self.g.via.name, crate::i18n::tr(i.label().0)))
    }

    /// Follows a task until it is done, then its results (`step`: the task of that step of `fetch`, as `note` has it).
    fn follow(&self, flow: &'static Flow, names: &mut Names, step: usize, tell: &Tell) -> Result<Vec<Piece>, String> {
        let poll = if step == 0 { flow.poll.as_ref() } else { flow.fetch.get(step - 1).and_then(|f| f.poll.as_deref()) };
        let last = self.wait(poll.ok_or("目录里没写怎么查它")?, flow, names, tell)?;
        self.take(flow, &last, names, step, tell)
    }

    /// Asks how a task is until it is done: its last answer.
    fn wait(&self, poll: &'static Request, flow: &'static Flow, names: &mut Names, tell: &Tell) -> Result<Reply, String> {
        let started = Instant::now();
        let mut lost = 0;
        let slow = names.get("opt.off_peak") == Some(Value::Bool(true));
        let every = if poll.every > 0.0 { poll.every } else { 3.0 };
        let is = |v: &str, list: &[Value]| list.iter().any(|x| text(x).eq_ignore_ascii_case(v));
        tell("running", -1.0);
        loop {
            if let Err(e) = self.rest(if slow && started.elapsed().as_secs() > 600 { every.max(SLOW_EVERY) } else { every }) {
                self.call_off(flow, names);
                return Err(e);
            }
            let body = fill(&poll.body, names).filter(|b| !b.is_null());
            let mut headers = Vec::new();
            put_headers(&mut headers, &self.g.via.proto.headers, names);
            put_headers(&mut headers, &poll.headers, names);
            let reply = match self.ask(poll, &poll.path, &headers, body.map_or(Body::None, |b| if poll.form == json!("url") { coded(&b) } else { Body::Json(b.to_string().into_bytes()) }), &poll.action, ASK_MOST, names, flow) {
                Ok(r) => r,
                Err(f) if (f.passing || f.status == 404) && lost < 10 => {
                    lost += 1;
                    self.rest(f64::from(lost.min(6)) * 2.0)?;
                    continue;
                }
                Err(f) if f.passing => return Err(format!("{LOST}：{}", f.words)),
                Err(f) => return Err(f.into()),
            };
            lost = 0;
            names.set("poll", reply.json.clone());
            // (a job of several parts has a status each: failed with one of them, done with all)
            let states: Vec<String> = if poll.status.is_empty() { Vec::new() } else { at(&reply.json, &poll.status).into_iter().map(text).filter(|s| !s.is_empty()).collect() };
            if let Some(status) = states.iter().find(|s| is(s, &poll.failed)) {
                return Err(self.words(&reply, flow).filter(|w| w != status).unwrap_or_else(|| format!("它说没做成（{status}）")));
            }
            let has = |path: &str| !path.is_empty() && at(&reply.json, path).iter().any(|v| !v.is_null() && v.as_str() != Some("") && v.as_array().is_none_or(|a| !a.is_empty()) && **v != Value::Bool(false));
            if has(&poll.failed_if) {
                return Err(self.words(&reply, flow).unwrap_or_else(|| "它说没做成".into()));
            }
            if has(&poll.done_if) || (!states.is_empty() && states.iter().all(|s| is(s, &poll.done))) {
                return Ok(reply);
            }
            tell("running", if poll.progress.is_empty() { -1.0 } else { at(&reply.json, &poll.progress).first().map_or(-1.0, |v| fraction(v)) });
            if started.elapsed() > if slow { SLOW_MOST } else { TASK_MOST } {
                return Err(format!("{LOST}：{}", if slow { "等了两天还没做完" } else { "等了三个小时还没做完" }));
            }
        }
    }

    /// The service is told to drop a task (if it can be).
    fn call_off(&self, flow: &'static Flow, names: &Names) {
        if let Some(c) = &flow.cancel {
            let body = fill(&c.body, names).map_or(Body::None, |b| if b.is_null() { Body::None } else { Body::Json(b.to_string().into_bytes()) });
            let mut headers = Vec::new();
            put_headers(&mut headers, &self.g.via.proto.headers, names);
            put_headers(&mut headers, &c.headers, names);
            let _ = self.ask(c, &c.path, &headers, body, &c.action, Duration::from_secs(20), names, flow);
        }
    }

    /// What the last answer (or one more, asked for now) has: downloaded or decoded.
    fn take(&self, flow: &'static Flow, reply: &Reply, names: &mut Names, step: usize, tell: &Tell) -> Result<Vec<Piece>, String> {
        tell("saving", -1.0);
        let mut held: Option<Reply> = None;
        for (i, f) in flow.fetch.iter().enumerate().skip(step) {
            let mut headers = Vec::new();
            put_headers(&mut headers, &self.g.via.proto.headers, names);
            put_headers(&mut headers, &f.headers, names);
            let body = fill(&f.body, names).filter(|b| !b.is_null());
            let mut lost = 0;
            let r = loop {
                match self.ask(f, &f.path, &headers, body.as_ref().map_or(Body::None, |b| Body::Json(b.to_string().into_bytes())), &f.action, FILE_MOST, names, flow) {
                    Ok(r) => break r,
                    Err(e) if e.passing && lost < 5 => {
                        lost += 1;
                        self.rest(f64::from(lost) * 2.0)?;
                    }
                    Err(e) => return Err(e.into()),
                }
            };
            names.set("poll", r.json.clone());
            // (one that is a task itself: followed as the first was)
            held = Some(match &f.poll {
                Some(poll) => {
                    match f.task.iter().find_map(|p| at(&r.json, p).first().map(|v| (*v).clone()).filter(|v| !v.is_null())) {
                        Some(t) => names.set("task", t),
                        None => return Err(self.words(&r, flow).unwrap_or_else(|| "它没说任务的编号".into())),
                    }
                    self.note(names, i + 1);
                    let r = self.wait(poll, flow, names, tell)?;
                    tell("saving", -1.0);
                    r
                }
                None => r,
            });
        }
        let last = held.as_ref().unwrap_or(reply);
        let takes = if self.g.via.route.result.is_empty() { &flow.result } else { &self.g.via.route.result };
        let mut all = Vec::new();
        // (what was asked for by itself: once each)
        let mut own: BTreeMap<&str, Option<Reply>> = BTreeMap::new();
        for (out, (key, kind)) in std::iter::once(("", self.g.model.out)).chain(self.g.model.more.iter().map(|o| (o.key.as_str(), o.ty))).enumerate() {
            for t in takes.iter().filter(|t| t.to == key) {
                if !t.get.is_empty() && !own.contains_key(t.get.as_str()) {
                    own.insert(&t.get, self.asked(&t.get, flow, names, out == 0)?);
                }
                let Some(from) = (if t.get.is_empty() { Some(last) } else { own[t.get.as_str()].as_ref() }) else { continue };
                let found = self.found(t, kind, from, names)?;
                if !found.is_empty() {
                    all.extend(found.into_iter().map(|p| Piece { out, ..p }));
                    break;
                }
            }
            // (what it makes besides may not be there; its first output has to be)
            if out == 0 && all.is_empty() {
                return Err(self.words(last, flow).unwrap_or_else(|| "它没给出结果".into()));
            }
        }
        Ok(all)
    }

    /// The answer an entry of a `result` asks for by itself (None: there is none, which only what `must` be there says).
    fn asked(&self, path: &str, flow: &'static Flow, names: &Names, must: bool) -> Result<Option<Reply>, String> {
        let q = Request { method: "GET".into(), ..Request::default() };
        let mut headers = Vec::new();
        put_headers(&mut headers, &self.g.via.proto.headers, names);
        let mut lost = 0;
        loop {
            match self.ask(&q, path, &headers, Body::None, "", FILE_MOST, names, flow) {
                Ok(r) => return Ok(Some(r)),
                Err(e) if e.passing && lost < 5 => {
                    lost += 1;
                    self.rest(f64::from(lost) * 2.0)?;
                }
                Err(e) if !must && (400..500).contains(&e.status) => return Ok(None),
                Err(e) => return Err(e.into()),
            }
        }
    }

    /// What one entry of a `result` finds for an output of a kind.
    fn found(&self, t: &Take, kind: Kind, r: &Reply, names: &Names) -> Result<Vec<Piece>, String> {
        let said = (!t.ext.is_empty()).then(|| t.ext.clone());
        let piece = |bytes: Vec<u8>, ext: &Option<String>| Piece { bytes, ext: ext.clone(), ..Piece::default() };
        // (`{format}` in it: the answer has a list of files, and says of each what it is)
        let Some(path) = write(&t.path, names) else { return Ok(Vec::new()) };
        let wav = |b: Vec<u8>| match t.pcm {
            Some(rate) => pcm_wav(&b, rate, t.channels.unwrap_or(1)),
            None => b,
        };
        if t.how == "binary" {
            return Ok(if r.json.is_null() && !r.bytes.is_empty() { vec![piece(wav(r.bytes.clone()), &said)] } else { Vec::new() });
        }
        if t.how == "zip" && path.is_empty() {
            return Ok(if r.bytes.is_empty() { Vec::new() } else { unpacked(r.bytes.clone(), kind, &t.ext)? });
        }
        if let Some(cue) = &t.cue {
            let lines = super::cues::lines(&at(&r.json, &path), cue);
            return Ok(if lines.is_empty() { Vec::new() } else { vec![piece(super::cues::srt(&lines).into_bytes(), &Some("srt".into()))] });
        }
        if t.how == "text" || t.how == "json" {
            // (an answer that is the text itself: no path)
            if path.is_empty() && r.json.is_null() {
                return Ok(if r.bytes.is_empty() { Vec::new() } else { vec![piece(r.bytes.clone(), &said)] });
            }
            let mut out = Vec::new();
            for v in if path.is_empty() { vec![&r.json] } else { at(&r.json, &path) } {
                match v {
                    Value::Null => {}
                    v if t.how == "json" => out.push(piece(serde_json::to_vec_pretty(v).unwrap_or_default(), &Some(said.clone().unwrap_or_else(|| "json".into())))),
                    Value::Array(a) => out.extend(a.iter().map(|x| piece(text(x).into_bytes(), &said))),
                    v => out.push(piece(text(v).into_bytes(), &said)),
                }
            }
            if let Some(between) = &t.join
                && !out.is_empty()
            {
                out = vec![piece(out.into_iter().map(|p| p.bytes).collect::<Vec<_>>().join(between.as_bytes()), &said)];
            }
            return Ok(out);
        }
        let mut words: Vec<&str> = Vec::new();
        // (an address made of the task's number, where the answer does not say it)
        if path.starts_with("https://") {
            words.push(&path);
        }
        for v in at(&r.json, &path) {
            match v {
                Value::String(s) => words.push(s),
                Value::Array(a) => words.extend(a.iter().filter_map(Value::as_str)),
                _ => {}
            }
        }
        words.retain(|s| !s.trim().is_empty());
        // (a model, its pictures and its materials in one list: only the model)
        if endings(kind).iter().any(|e| words.iter().any(|w| ending(w).as_deref() == Some(e))) {
            words.retain(|w| ending(w).is_some_and(|w| endings(kind).contains(&w.as_str())));
        }
        let mut out: Vec<Piece> = Vec::new();
        for s in words {
            let s = s.trim();
            if t.how == "zip" {
                let bytes = self.download(s, t.auth)?;
                out.extend(unpacked(bytes, kind, &t.ext)?.into_iter().map(|p| Piece { from: p.name.is_none().then(|| s.to_owned()), ext: p.ext.or_else(|| ending(s)), ..p }));
                continue;
            }
            let named = said.clone().or_else(|| ending(s).filter(|_| s.starts_with("http") || s.starts_with('/')));
            let bytes = match t.how.as_str() {
                "hex" => from_hex(s).ok_or("结果读不了（不是十六进制）")?,
                // (an address that is the file itself, or a file where an address was to be)
                _ if s.starts_with("data:") => base64(s.split_once(',').map_or("", |(_, d)| d)).ok_or("结果读不了（不是 base64）")?,
                // (one on the service itself)
                "url" if s.starts_with('/') => self.download(&format!("{}{s}", origin(&self.g.via.base)), true)?,
                "url" => self.download(s, t.auth)?,
                _ if s.starts_with("https://") => self.download(s, t.auth)?,
                _ => base64(s).ok_or("结果读不了（不是 base64）")?,
            };
            // (one that needs the key is no use to anyone else)
            let from = (s.starts_with("https://") && !t.auth).then(|| s.to_owned());
            out.push(Piece { from, ..piece(bytes, &named) });
        }
        // (a sound that came in pieces)
        if self.g.model.out == Kind::Audio && t.path.starts_with("events.") && out.len() > 1 {
            out = vec![piece(out.into_iter().flat_map(|p| p.bytes).collect(), &said)];
        }
        Ok(out.into_iter().map(|p| Piece { bytes: wav(p.bytes), ..p }).collect())
    }

    // ---------------------------------------------------------------- files

    /// The item's files put into the names as the route wants them (put up first where it wants addresses).
    fn files_in(&self, item: &Item, ask: &Ask, names: &mut Names, headers: &mut Vec<(String, String)>, tell: &Tell) -> Result<(), String> {
        let via = &self.g.via;
        // (an input only a condition looks at is not read)
        let mut used = BTreeSet::new();
        template::roots(ask.body, &mut used);
        template::roots(&Value::String(ask.path.to_owned()), &mut used);
        let like = item.files.get("image").and_then(|v| v.first()).and_then(|f| if let File::Image(p) = f { Some((p.w, p.h)) } else { None });
        for (key, list) in item.files.iter().filter(|(k, _)| used.contains(*k)) {
            let how = via.route.how.of(key).or_else(|| via.proto.how.of(key)).unwrap_or("data");
            let mask = via.route.mask.as_deref().or(via.proto.mask.as_deref()).unwrap_or("white");
            let mut vals = Vec::new();
            for f in list {
                if self.cancelled() {
                    return Err(CANCELLED.into());
                }
                let types = wants(&via.route.mime, key, f).or_else(|| wants(&via.proto.mime, key, f)).unwrap_or_default();
                let r = Arc::new(ready(f, key, &types, mask, like)?);
                let ext = r.name.rsplit('.').next().unwrap_or_default().to_lowercase();
                let size = if let File::Image(p) = f { Some((p.w, p.h)) } else { None };
                for at in [format!("{key}.{}", vals.len())].into_iter().chain(vals.is_empty().then(|| key.clone())) {
                    names.set(&format!("{at}.mime"), json!(r.mime));
                    names.set(&format!("{at}.ext"), json!(ext));
                    if let Some((w, h)) = size {
                        names.set(&format!("{at}.width"), json!(w));
                        names.set(&format!("{at}.height"), json!(h));
                    }
                }
                vals.push(match how {
                    "base64" => json!(base64_simd::STANDARD.encode_to_string(&r.bytes)),
                    "file" => {
                        let mut all = lock(&self.files);
                        all.push(r);
                        json!({FILE: all.len() - 1})
                    }
                    "url" => {
                        tell("uploading", 0.0);
                        self.put_up(&r, key, names, headers)?
                    }
                    // (numbers in the request itself: `$file.numbers`, `$file.columns.y`)
                    "table" => super::table::read(&r.bytes)?,
                    // (a service with nowhere to put a file: one that already has an address)
                    "address" => json!(address_for(&self.g.store, f, &r.bytes).ok_or("它只收网址：这里要接刚由 API 节点做出来的文件")?),
                    _ => json!(format!("data:{};base64,{}", r.mime, base64_simd::STANDARD.encode_to_string(&r.bytes))),
                });
            }
            let many = self.g.model.inputs.iter().any(|i| i.key == *key && i.max > 1);
            names.set(key, if many { Value::Array(vals) } else { vals.into_iter().next().unwrap_or(Value::Null) });
        }
        Ok(())
    }

    /// Puts a file up where the provider takes files: what stands for it in the request.
    fn put_up(&self, r: &Arc<Ready>, input: &str, names: &Names, on_top: &mut Vec<(String, String)>) -> Result<Value, String> {
        // (some take pictures at one place and sounds at another: by the input, else by what it is)
        let by = &self.g.via.proto.uploads;
        let kind = r.mime.split('/').next().unwrap_or_default();
        let up = by.get(input).or_else(|| by.get(kind)).or(self.g.via.proto.upload.as_ref()).ok_or("这个提供商收不了本地文件")?;
        let mut n = names.clone();
        let index = {
            let mut all = lock(&self.files);
            all.push(r.clone());
            all.len() - 1
        };
        n.set("file", json!({"name": r.name, "mime": r.mime, "size": r.bytes.len(), "input": input, "kind": kind}));
        // (the file itself in a body: only written out where one asks for it)
        let told = [up.start.as_ref(), Some(&up.send)].into_iter().flatten().map(|q| q.body.to_string()).collect::<String>();
        if told.contains("file.base64") || told.contains("file.data") {
            let b = base64_simd::STANDARD.encode_to_string(&r.bytes);
            n.set("file.data", json!(format!("data:{};base64,{b}", r.mime)));
            n.set("file.base64", json!(b));
        }
        let none = Flow { submit: Request::default(), task: Vec::new(), poll: None, fetch: Vec::new(), cancel: None, result: Vec::new(), error: Vec::new() };
        let failed = |e: String| format!("传文件没成功：{e}");
        let own = |headers: &mut Vec<(String, String)>, q: &Request, n: &Names| {
            if q.auth != Some(false) {
                put_headers(headers, &self.g.via.proto.headers, n);
            }
            put_headers(headers, &q.headers, n);
        };
        if let Some(s) = &up.start {
            let mut h = Vec::new();
            own(&mut h, s, &n);
            let body = fill(&s.body, &n).filter(|b| !b.is_null());
            let body = if s.form == Value::Bool(true) { self.form(&body.unwrap_or_default())? } else { body.map_or(Body::None, |b| Body::Json(b.to_string().into_bytes())) };
            let reply = self.again(|| self.ask(s, &s.path, &h, clone(&body), &s.action, ASK_MOST, &n, &none)).map_err(failed)?;
            n.set("up", reply.json);
        }
        let s = &up.send;
        let mut h = Vec::new();
        own(&mut h, s, &n);
        let is_form = s.form.is_object() || s.form == Value::Bool(true);
        let body = if is_form {
            // (`$file` is the file itself; its name and type are `{file.name}`, `{file.mime}`)
            let mut form = Map::new();
            if !s.fields.is_empty() {
                // (an object, or one written as a text)
                let all = match n.get(&s.fields) {
                    Some(Value::String(s)) => serde_json::from_str(&s).unwrap_or_default(),
                    v => v.unwrap_or_default(),
                };
                let Value::Object(all) = all else { return Err("提供商没说文件该怎么传".into()) };
                form.extend(all);
            }
            let template = if s.form.is_object() { &s.form } else { &s.body };
            for (k, v) in template.as_object().into_iter().flatten() {
                if v.as_str() == Some("$file") {
                    form.insert(k.clone(), json!({FILE: index}));
                } else if let Some(v) = fill(v, &n) {
                    form.insert(k.clone(), v);
                }
            }
            // (the file goes last: what reads such a form may stop at it)
            let (files, rest): (Vec<_>, Vec<_>) = form.into_iter().partition(|(_, v)| v.get(FILE).is_some());
            self.form_of(rest.into_iter().chain(files))?
        } else {
            let mime = h.iter().find(|(k, _)| k.eq_ignore_ascii_case("content-type")).map(|(_, v)| v.clone()).unwrap_or_else(|| r.mime.to_owned());
            h.retain(|(k, _)| !k.eq_ignore_ascii_case("content-type"));
            match fill(&s.body, &n).filter(|b| !b.is_null()) {
                Some(b) => Body::Json(b.to_string().into_bytes()),
                None => Body::Raw(mime, r.bytes.clone()),
            }
        };
        let reply = self.again(|| self.ask(s, &s.path, &h, clone(&body), &s.action, FILE_MOST, &n, &none)).map_err(failed)?;
        n.set("sent", reply.json);
        for (k, v) in &up.headers {
            if let Some(v) = fill(v, &n) {
                on_top.retain(|(h, _)| h != k);
                on_top.push((k.clone(), text(&v)));
            }
        }
        let value = fill(&up.value, &n).ok_or_else(|| failed("它没给出文件的地址".into()))?;
        Ok(match value {
            Value::String(s) if up.bare => json!(s.split('?').next()),
            v => v,
        })
    }

    /// Asks again (a few times) while what goes wrong could pass.
    fn again(&self, f: impl Fn() -> Result<Reply, Fault>) -> Result<Reply, String> {
        let mut tries = 0;
        loop {
            match f() {
                Err(e) if e.passing && tries < 4 => {
                    tries += 1;
                    self.rest(2f64.powi(tries))?;
                }
                r => return r.map_err(String::from),
            }
        }
    }

    /// A filled body that is one file: the file.
    fn bare(&self, body: &Value) -> Option<Body> {
        let v = body.as_array().map_or(Some(body), |a| a.first())?;
        let files = lock(&self.files);
        files.get(v.get(FILE)?.as_u64()? as usize).map(|f| Body::Raw(f.mime.to_owned(), f.bytes.to_vec()))
    }

    /// A filled body as multipart/form-data.
    fn form(&self, body: &Value) -> Result<Body, String> {
        // (the files last: some read no field after one)
        let held = |v: &Value| v.get(FILE).is_some() || v.as_array().is_some_and(|a| a.iter().any(|x| x.get(FILE).is_some()));
        let (files, words): (Vec<_>, Vec<_>) = body.as_object().cloned().unwrap_or_default().into_iter().partition(|(_, v)| held(v));
        self.form_of(words.into_iter().chain(files))
    }

    fn form_of(&self, entries: impl IntoIterator<Item = (String, Value)>) -> Result<Body, String> {
        let edge = format!("korat-{}", uuid());
        let mut out = Vec::new();
        let files = lock(&self.files);
        let mut part = |name: &str, v: &Value| {
            out.extend(format!("--{edge}\r\ncontent-disposition: form-data; name=\"{name}\"").into_bytes());
            match v.get(FILE).and_then(Value::as_u64).and_then(|i| files.get(i as usize)) {
                Some(f) => {
                    out.extend(format!("; filename=\"{}\"\r\ncontent-type: {}\r\n\r\n", f.name, f.mime).into_bytes());
                    out.extend(&f.bytes);
                }
                None => {
                    out.extend(b"\r\n\r\n");
                    out.extend(text(v).into_bytes());
                }
            }
            out.extend(b"\r\n");
        };
        for (k, v) in entries {
            match &v {
                // (a list of files or of words: a part each)
                Value::Array(a) if a.iter().all(|x| !x.is_object() || x.get(FILE).is_some()) => a.iter().for_each(|x| part(&k, x)),
                v => part(&k, v),
            }
        }
        out.extend(format!("--{edge}--\r\n").into_bytes());
        Ok(Body::Raw(format!("multipart/form-data; boundary={edge}"), out))
    }

    // ---------------------------------------------------------------- the wire

    /// A path of the catalogue as an address, and whether the key goes there.
    fn address(&self, path: &str, names: &Names) -> Result<(String, bool), String> {
        let via = &self.g.via;
        let cred = self.g.key.as_ref().map(|k| &k.cred);
        let has = |part: &str| cred.and_then(|c| c.get(part)).is_some_and(|v| !v.trim().is_empty());
        // (a part of the key may be in an address: a workspace's own host)
        let put = |s: &str| {
            write(s, names).ok_or_else(|| {
                let unset = via.proto.cred.iter().find(|c| s.contains(&format!("{{cred.{}}}", c.key)) && !has(&c.key));
                match unset {
                    Some(c) if c.plain => format!("先在密钥里填「{}」", crate::i18n::tr(&c.label)),
                    _ if s.contains("{cred.") => "密钥没填全".to_owned(),
                    _ => "目录里的地址少了东西".to_owned(),
                }
            })
        };
        let to = put(path)?;
        if !to.contains("://") {
            return Ok((format!("{}{to}", put(&via.base)?), true));
        }
        // (written in the catalogue: that provider's own; one out of an answer gets the key only on its own hosts)
        let host = |s: &str| s.split_once("://").map(|(_, rest)| rest.split(['/', '?', '#']).next().unwrap_or_default().to_owned());
        let fixed = host(path).is_some_and(|h| !h.contains('{'));
        // (a part of the key in a host the catalogue writes is a part of that host and no more)
        let in_host = host(path).unwrap_or_default();
        let typed = cred.into_iter().flatten().filter(|(k, _)| in_host.contains(&format!("{{cred.{k}}}"))).map(|(_, v)| v.trim());
        if let Some(t) = typed.into_iter().find(|t| !t.chars().all(|c| c.is_ascii_alphanumeric() || c == '-')) {
            return Err(format!("「{t}」不是能放进地址的样子"));
        }
        if fixed && via.own {
            return Err("这个模型在它的协议里走另一个地址，自定义提供商用不了".into());
        }
        if !to.starts_with("https://") && !crate::api::is_local(&to) {
            return Err("它给的地址不是 https".into());
        }
        let trusted = fixed || kin(&to, &via.base);
        Ok((to, trusted))
    }

    #[allow(clippy::too_many_arguments)]
    fn ask(&self, q: &Request, path: &str, headers: &[(String, String)], body: Body, action: &str, most: Duration, names: &Names, flow: &Flow) -> Result<Reply, Fault> {
        let (url, trusted) = self.address(path, names).map_err(|words| Fault { words, passing: false, status: 0 })?;
        self.ask_at(q, &url, trusted, headers, body, action, most, flow)
    }

    /// Asks at a whole address (`trusted`: the key goes there).
    #[allow(clippy::too_many_arguments)]
    fn ask_at(&self, q: &Request, url: &str, trusted: bool, headers: &[(String, String)], body: Body, action: &str, most: Duration, flow: &Flow) -> Result<Reply, Fault> {
        let fail = |words: String| Fault { words, passing: false, status: 0 };
        let method = match q.method.as_str() {
            "" if matches!(body, Body::None) && q.stream.is_empty() && std::ptr::eq(q, &flow.submit) => "POST",
            "" if matches!(body, Body::None) => "GET",
            "" => "POST",
            m => m,
        };
        let mut r = self.send(method, url, headers, body, trusted && q.auth != Some(false), action, most, &q.stream)?;
        if let Some(fine) = &q.ok {
            let said = at(&r.json, &fine.path).first().map(|v| text(v)).unwrap_or_default();
            if !fine.is.iter().any(|x| text(x).eq_ignore_ascii_case(&said)) {
                r.status = 200;
                return Err(fail(self.words(&r, flow).unwrap_or_else(|| format!("它说没做成（{said}）"))));
            }
        }
        if !(200..300).contains(&r.status) {
            let said = self.words(&r, flow).unwrap_or_else(|| String::from_utf8_lossy(&r.bytes).chars().take(200).collect());
            let (status, why) = (r.status, r.status);
            let words = match why {
                401 | 403 => format!("密钥不对，或它没有权限：{said}"),
                402 => format!("余额不够：{said}"),
                429 => format!("请求太多：{said}"),
                s => format!("HTTP {s}：{said}"),
            };
            // (a 429 that is about money does not pass)
            let broke = ["quota", "billing", "credit", "balance", "余额", "欠费"].iter().any(|w| said.to_lowercase().contains(w));
            let submits = std::ptr::eq(q, &flow.submit);
            let passing = (status == 429 && !broke) || (!submits && matches!(status, 408 | 425 | 500..=599));
            if passing && let Some(s) = r.again {
                let _ = self.rest(s.min(60.0));
            }
            return Err(Fault { words, passing, status });
        }
        Ok(r)
    }

    #[allow(clippy::too_many_arguments)]
    fn send(&self, method: &str, url: &str, headers: &[(String, String)], body: Body, auth: bool, action: &str, most: Duration, stream: &str) -> Result<Reply, Fault> {
        let fail = |words: String| Fault { words, passing: false, status: 0 };
        let mut url = url.to_owned();
        let (kind, bytes) = match body {
            Body::None => (String::new(), Vec::new()),
            Body::Json(b) => ("application/json".to_owned(), b),
            Body::Raw(m, b) => (m, b),
        };
        let mut all: Vec<(String, String)> = vec![("user-agent".into(), concat!("korat/", env!("CARGO_PKG_VERSION")).into()), ("accept".into(), if stream == "sse" { "text/event-stream" } else { "*/*" }.into())];
        if !kind.is_empty() {
            all.push(("content-type".into(), kind.clone()));
        }
        all.extend(headers.iter().cloned());
        if auth {
            let signed = self.sign(method, &mut url, &kind, &bytes, action).map_err(fail)?;
            all.extend(signed);
        }
        let mut req = ureq::http::Request::builder().method(method).uri(url.as_str());
        let mut seen: Vec<String> = Vec::new();
        // (the last one of a name is the one)
        for (k, v) in all.iter().rev() {
            if !seen.iter().any(|s| s.eq_ignore_ascii_case(k)) {
                seen.push(k.clone());
                req = req.header(k.as_str(), v.as_str());
            }
        }
        let agent = net::agent_to(most);
        let sent =
            if matches!(method, "GET" | "HEAD") || (method == "DELETE" && bytes.is_empty()) { req.body(()).map_err(|e| e.to_string()).map(|r| agent.run(r)) } else { req.body(bytes).map_err(|e| e.to_string()).map(|r| agent.run(r)) }.map_err(fail)?;
        let mut reply = sent.map_err(|e| {
            // (it never got there)
            let passing = matches!(&e, ureq::Error::ConnectionFailed | ureq::Error::HostNotFound) || matches!(&e, ureq::Error::Io(i) if i.kind() == std::io::ErrorKind::ConnectionRefused) || (method == "GET" && !matches!(e, ureq::Error::BadUri(_)));
            Fault { words: net::describe(e), passing, status: 0 }
        })?;
        let status = reply.status().as_u16();
        let head = |k: &str| reply.headers().get(k).and_then(|v| v.to_str().ok()).map(str::to_owned);
        let again = head("retry-after").and_then(|s| s.trim().parse().ok());
        if (300..400).contains(&status)
            && let Some(to) = head("location")
        {
            // (a file kept elsewhere: the key does not go along)
            let to = if to.starts_with('/') { format!("{}{to}", origin(&url)) } else { to };
            let bytes = net::get_bytes(&to, ANSWER_MOST * 4, FILE_MOST).map_err(fail)?;
            return Ok(Reply { status: 200, bytes, name: to, again, ..Reply::default() });
        }
        if !stream.is_empty() && (200..300).contains(&status) {
            let mut events = Vec::new();
            let reader = std::io::BufReader::new(reply.into_body().into_with_config().limit(u64::MAX).reader());
            let mut take = |data: &str| {
                if let Ok(v) = serde_json::from_str::<Value>(data.trim()) {
                    events.push(v);
                }
                !self.cancelled()
            };
            let read = if stream == "sse" {
                net::events(reader, |_, d| take(d))
            } else {
                std::io::BufRead::lines(reader)
                    .try_for_each(|l| {
                        l.map(|l| {
                            take(&l);
                        })
                    })
                    .map_err(|e| format!("连接断了：{e}"))
            };
            read.map_err(fail)?;
            return Ok(Reply { status, json: json!({"events": events}), again, ..Reply::default() });
        }
        let mime = head("content-type").unwrap_or_default().to_lowercase();
        let name = head("content-disposition").map(|d| custom::file_name(&d)).unwrap_or_default();
        let is_json = mime.contains("json");
        let there = head("operation-location").or_else(|| head("location"));
        let bytes = reply.body_mut().with_config().limit(ANSWER_MOST).read_to_vec().map_err(|e| Fault { words: net::describe(e), passing: method == "GET", status: 0 })?;
        let looks = is_json || matches!(bytes.iter().find(|b| !b.is_ascii_whitespace()), Some(b'{' | b'['));
        let mut json = if looks { serde_json::from_slice(&bytes).unwrap_or(Value::Null) } else { Value::Null };
        // (a task taken on whose number is only in a header)
        if let Some(to) = there.filter(|_| bytes.is_empty() || json.is_object()) {
            if !json.is_object() {
                json = json!({});
            }
            json["@id"] = json!(to.split('?').next().and_then(|p| p.rsplit('/').next()));
        }
        Ok(Reply { status, json, bytes, mime, name, again })
    }

    /// The token a key is good for, kept until shortly before it ends.
    fn token(&self, url: &str, form: &Map<String, Value>, basic: &str, at_: &str, n: &Names) -> Result<String, String> {
        static KEPT: Mutex<BTreeMap<String, (String, u64)>> = Mutex::new(BTreeMap::new());
        // (Baidu's takes the key in the address)
        let url = &write(url, n).ok_or("密钥没填全")?;
        let mut body = String::new();
        for (k, v) in form {
            let v = fill(v, n).ok_or("密钥没填全")?;
            body += &format!("{}{}={}", if body.is_empty() { "" } else { "&" }, crate::api::escaped(k), crate::api::escaped(&text(&v)));
        }
        let basic = if basic.is_empty() { String::new() } else { format!("Basic {}", base64_simd::STANDARD.encode_to_string(write(basic, n).ok_or("密钥没填全")?)) };
        let who = sign::hex(&sign::sha256(format!("{url}\n{body}\n{basic}").as_bytes()));
        // (one asks for it, the others wait)
        let mut kept = lock(&KEPT);
        if let Some((token, until)) = kept.get(&who)
            && *until > now() + 60
        {
            return Ok(token.clone());
        }
        let mut q = net::agent_to(ASK_MOST).post(url).header("content-type", if form.is_empty() { "application/json" } else { "application/x-www-form-urlencoded" });
        if !basic.is_empty() {
            q = q.header("authorization", basic);
        }
        let mut r = q.send(body.as_bytes()).map_err(|e| format!("连接断了：{e}"))?;
        let status = r.status().as_u16();
        let said: Value = r.body_mut().read_json().unwrap_or_default();
        let Some(token) = at(&said, if at_.is_empty() { "access_token" } else { at_ }).first().and_then(|v| v.as_str()).filter(|_| (200..300).contains(&status)) else {
            let why = ["error_description", "message", "msg", "error"].iter().find_map(|k| said[*k].as_str()).map_or_else(|| format!("HTTP {status}"), str::to_owned);
            return Err(format!("密钥不对，或它没有权限：{why}"));
        };
        // (seconds; Adobe's older service says milliseconds)
        let lasts = said["expires_in"].as_u64().unwrap_or(600);
        kept.insert(who, (token.to_owned(), now() + if lasts > 10_000_000 { lasts / 1000 } else { lasts }));
        Ok(token.to_owned())
    }

    fn sign(&self, method: &str, url: &mut String, kind: &str, body: &[u8], action: &str) -> Result<Vec<(String, String)>, String> {
        let via = &self.g.via;
        if let Auth::Lines { of } = &via.proto.auth {
            let key = self.g.key.as_ref().and_then(|k| k.cred.get("key")).map(|k| k.trim());
            return custom::signed(&self.g.opts, of, key, url);
        }
        let Some(key) = &self.g.key else { return Ok(Vec::new()) };
        let mut n = Names::default();
        n.set("cred", json!(key.cred));
        let put = |s: &str| write(s, &n).ok_or_else(|| "密钥没填全".to_owned());
        let (host, path, query) = {
            let rest = url.split_once("://").map_or("", |(_, r)| r);
            let (host, tail) = rest.split_at(rest.find(['/', '?']).unwrap_or(rest.len()));
            let (path, query) = tail.split_once('?').unwrap_or((tail, ""));
            (host.to_owned(), path.to_owned(), query.to_owned())
        };
        // (one of the user's own has one key, sent as most services take it unless its protocol says how)
        if via.own && !matches!(&via.proto.auth, Auth::Header { value, .. } | Auth::Query { value, .. } if template_creds(value) == ["key"]) {
            return Ok(vec![("authorization".into(), format!("Bearer {}", put("{cred.key}")?))]);
        }
        Ok(match &via.proto.auth {
            Auth::Header { name, value } => vec![(name.to_lowercase(), put(value)?)],
            Auth::Basic { value } => vec![("authorization".into(), format!("Basic {}", base64_simd::STANDARD.encode_to_string(put(value)?)))],
            Auth::Query { name, value } => {
                *url += &format!("{}{name}={}", if url.contains('?') { "&" } else { "?" }, crate::api::escaped(&put(value)?));
                Vec::new()
            }
            Auth::Jwt { iss, secret } => vec![("authorization".into(), format!("Bearer {}", sign::jwt(&put(iss)?, &put(secret)?, now())))],
            Auth::Tc3 { service, version, region } => sign::tc3(&put("{cred.id}")?, &put("{cred.secret}")?, &host, service, version, region, action, body, now()),
            Auth::Volc4 { service, region } => sign::volc4(&put("{cred.id}")?, &put("{cred.secret}")?, method, &host, &path, &query, service, region, if kind.is_empty() { "application/json" } else { kind }, body, now()),
            Auth::Oauth { url: at, form, basic, token, query } => {
                let token = self.token(at, form, basic, token, &n)?;
                if query.is_empty() {
                    vec![("authorization".into(), format!("Bearer {token}"))]
                } else {
                    *url += &format!("{}{query}={}", if url.contains('?') { "&" } else { "?" }, crate::api::escaped(&token));
                    Vec::new()
                }
            }
            Auth::Chatgpt {} => super::chatgpt::headers(&key.id)?,
            Auth::Lines { .. } => Vec::new(),
        })
    }

    /// What a service says went wrong.
    fn words(&self, r: &Reply, flow: &Flow) -> Option<String> {
        const USUAL: &[&str] = &["error.message", "error.detail", "detail.message", "detail.0.msg", "message", "detail", "error", "msg", "errors.0.message", "error_message"];
        let own = flow.error.iter().map(String::as_str);
        own.chain(USUAL.iter().copied())
            .flat_map(|p| at(&r.json, p))
            .filter_map(|v| match v {
                Value::String(s) => Some(s.trim().to_owned()),
                Value::Array(a) => Some(a.iter().filter_map(Value::as_str).collect::<Vec<_>>().join("；")),
                _ => None,
            })
            .find(|s| !s.is_empty())
            .map(|s| s.chars().take(600).collect())
    }

    /// A result's file.
    fn download(&self, url: &str, auth: bool) -> Result<Vec<u8>, String> {
        if !url.starts_with("https://") && !(url.starts_with("http://")) {
            return Err("结果的地址不对".into());
        }
        let mut tries = 0;
        loop {
            let r = if auth && kin(url, &self.g.via.base) {
                self.send("GET", url, &[], Body::None, true, "", FILE_MOST, "").map_err(String::from).and_then(|r| if (200..300).contains(&r.status) { Ok(r.bytes) } else { Err(format!("HTTP {}", r.status)) })
            } else {
                net::get_bytes(url, ANSWER_MOST * 4, FILE_MOST)
            };
            match r {
                Ok(b) => return Ok(b),
                // (a large one may not be ready at once)
                Err(_) if tries < 5 => {
                    tries += 1;
                    self.rest(2f64.powi(tries))?;
                }
                Err(e) => return Err(format!("结果下载不了：{e}")),
            }
        }
    }
}

/// How a message starts whose task may still be going on.
const LOST: &str = "查不到它做得怎样了";

fn clone(b: &Body) -> Body {
    match b {
        Body::None => Body::None,
        Body::Json(b) => Body::Json(b.clone()),
        Body::Raw(m, b) => Body::Raw(m.clone(), b.clone()),
    }
}

fn put_headers(to: &mut Vec<(String, String)>, from: &Map<String, Value>, n: &Names) {
    for (k, v) in from {
        if let Some(v) = fill(v, n) {
            to.retain(|(h, _)| !h.eq_ignore_ascii_case(k));
            to.push((k.to_lowercase(), text(&v)));
        }
    }
}

/// Whether a request would be the same without what is wired into an input.
fn idle(route: &'static Route, flows: &HashMap<String, Flow>, ask: &Ask, names: &Names, input: &str) -> bool {
    let mut without = names.clone();
    without.vals.remove(input);
    if route.asks().iter().position(|a| names.all_hold(a.when)) != route.asks().iter().position(|a| without.all_hold(a.when)) {
        return false;
    }
    let submit = flows.get(ask.flow).map(|f| &f.submit);
    let body = if ask.body.is_null() { submit.map_or(&Value::Null, |s| &s.body) } else { ask.body };
    let path = if ask.path.is_empty() { submit.map_or("", |s| &s.path) } else { ask.path };
    fill(body, names) == fill(body, &without) && write(path, names) == write(path, &without)
}

/// The parts of a key a text names.
fn template_creds(s: &str) -> Vec<String> {
    s.split("{cred.").skip(1).filter_map(|r| r.split('}').next()).map(str::to_owned).collect()
}

fn origin(url: &str) -> &str {
    let from = url.find("://").map_or(0, |i| i + 3);
    &url[..url[from..].find('/').map_or(url.len(), |i| from + i)]
}

/// Whether two addresses are of one owner: the same host, or hosts under one domain.
fn kin(a: &str, b: &str) -> bool {
    let host = |u: &str| origin(u).split_once("://").map(|(_, h)| h.to_lowercase()).unwrap_or_default();
    let (a, b) = (host(a), host(b));
    let domain = |h: &str| {
        let name = h.split(':').next().unwrap_or_default().to_owned();
        let parts: Vec<&str> = name.split('.').collect();
        // (co.uk, com.cn and their like: one part more)
        let n = if parts.len() > 2 && ["com", "co", "net", "org", "gov", "edu", "ac"].contains(&parts[parts.len() - 2]) { 3 } else { 2 };
        (parts.len() >= n && name.parse::<std::net::IpAddr>().is_err()).then(|| parts[parts.len() - n..].join("."))
    };
    a == b || (domain(&a).is_some() && domain(&a) == domain(&b))
}

fn fraction(v: &Value) -> f32 {
    let (n, hundred) = match v {
        Value::Number(n) => (n.as_f64().unwrap_or(-1.0), false),
        Value::String(s) => match s.trim().strip_suffix('%') {
            Some(p) => (p.trim().parse().unwrap_or(-1.0), true),
            None => (s.trim().parse().unwrap_or(-1.0), false),
        },
        _ => (-1.0, false),
    };
    (if hundred || n > 1.0 { n / 100.0 } else { n }).min(1.0) as f32
}

fn uuid() -> String {
    let (a, b) = (fastrand::u64(..), fastrand::u64(..));
    format!("{:08x}-{:04x}-4{:03x}-{:04x}-{:012x}", a >> 32, a >> 16 & 0xffff, a & 0xfff, b >> 48 & 0x3fff | 0x8000, b & 0xffff_ffff_ffff)
}

fn base64(s: &str) -> Option<Vec<u8>> {
    let clean: Vec<u8> = s
        .bytes()
        .filter(|b| !b.is_ascii_whitespace() && *b != b'=')
        .map(|b| {
            if b == b'-' {
                b'+'
            } else if b == b'_' {
                b'/'
            } else {
                b
            }
        })
        .collect();
    base64_simd::STANDARD_NO_PAD.decode_to_vec(clean).ok().filter(|b| !b.is_empty())
}

fn from_hex(s: &str) -> Option<Vec<u8>> {
    let b = s.as_bytes();
    (b.len() % 2 == 0).then(|| b.chunks_exact(2).map(|p| u8::from_str_radix(std::str::from_utf8(p).ok()?, 16).ok()).collect()).flatten()
}

/// Raw 16-bit little-endian samples as a WAV file (one that is a WAV already stays).
pub fn pcm_wav(b: &[u8], rate: u32, channels: u16) -> Vec<u8> {
    if b.starts_with(b"RIFF") {
        return b.to_vec();
    }
    let mut out = Vec::with_capacity(b.len() + 44);
    out.extend(b"RIFF");
    out.extend((36 + b.len() as u32).to_le_bytes());
    out.extend(b"WAVEfmt ");
    out.extend(16u32.to_le_bytes());
    out.extend(1u16.to_le_bytes());
    out.extend(channels.to_le_bytes());
    out.extend(rate.to_le_bytes());
    out.extend((rate * u32::from(channels) * 2).to_le_bytes());
    out.extend((channels * 2).to_le_bytes());
    out.extend(16u16.to_le_bytes());
    out.extend(b"data");
    out.extend((b.len() as u32).to_le_bytes());
    out.extend(b);
    out
}

// ---------------------------------------------------------------- the node's values

/// A widget's value as the API takes it (None: not there, the API's own default).
pub fn typed(w: &Widget, v: Option<&Value>) -> Option<Value> {
    let v = v.filter(|v| !v.is_null()).unwrap_or(&w.def);
    let number = || v.as_f64().or_else(|| v.as_str().and_then(|s| s.parse().ok())).filter(|n| w.omit.is_none_or(|o| (o - n).abs() > 1e-9));
    match w.kind {
        Wk::Text => v.as_str().filter(|s| !s.trim().is_empty()).map(|s| json!(s)),
        Wk::Choice => {
            let s = choice_text(v);
            w.of.iter().find(|o| choice_text(o) == s).cloned().filter(|v| !v.is_null())
        }
        Wk::Int => number().map(|n| json!(n.round() as i64)),
        Wk::Float => number().map(|n| json!((n * 1e6).round() / 1e6)),
        Wk::Toggle => Some(json!(v.as_bool().unwrap_or(false))),
        Wk::Seed => v.as_f64().map(|n| json!((n.max(0.0) as u64).min(w.max.max(1.0) as u64))),
    }
}

#[cfg(test)]
#[path = "run_tests.rs"]
pub(crate) mod tests;
