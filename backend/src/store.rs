//! What this backend fetches for its front ends, and keeps in order: the plugins of the instance, from the index of plugins ([`index`]) into its own
//! folder ([`folder`]), and models Korat holds, known by the hash of the original ([`held`]), into the model folders. Korat fetches, never a plugin; a file
//! has its name once it is the one its hash says ([`get`]).
//!
//! What is asked for is a task, which goes on by itself, whoever asked: `GET /studio/downloads` says how each is. A change of a plugin that a job is
//! at work with waits until that is over; then the folder is read again, and the node library is another (`nodes` in the answers).

mod catalogue;
pub mod folder;
mod get;
mod held;
mod index;

use axum::{extract::Path as At, http::StatusCode, response::{IntoResponse, Response}, routing::{get, post}, Json, Router};
use get::Fault;
use catalogue::{cached, index_now};
use index::describe_installation;
pub(crate) use index::check_activation;
use korat_plugin_host::source::{Held, Model, COMPRESSED};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// How long the end of a task is told.
const TOLD: Duration = Duration::from_secs(600);
/// How many files are fetched at once.
const AT_ONCE: usize = 3;

/// What the rest of the backend tells this: with an engine there are jobs, and folders for models.
#[derive(Clone)]
pub struct Host {
    /// Whether a job has nodes of this plugin ("": of any).
    pub busy: Arc<dyn Fn(&str) -> bool + Send + Sync>,
    /// Where a new file of a list goes (none: this backend has no such list).
    pub models: Arc<dyn Fn(&str) -> Option<PathBuf> + Send + Sync>,
    /// A file was put into one of those folders.
    pub put: Arc<dyn Fn() + Send + Sync>,
    /// Has a model's file compressed, its original gone then: the job of the queue that does it (none: it cannot be).
    pub compress: Arc<dyn Fn(&str, PathBuf) -> Option<String> + Send + Sync>,
    /// With the nodes of the API providers.
    pub api: bool,
}

impl Host {
    /// A backend that runs nothing itself.
    pub fn bare(api: bool) -> Host {
        Host { busy: Arc::new(|_| false), models: Arc::new(|_| None), put: Arc::new(|| {}), compress: Arc::new(|_, _| None), api }
    }
}

// ---------------------------------------------------------------- tasks

struct Task {
    id: u64,
    /// model | install | update | enable | disable | remove
    what: &'static str,
    name: String,
    /// Only an explicit install can pin an older release.
    version: Option<String>,
    /// a model's list
    folder: String,
    bytes: u64,
    got: AtomicU64,
    stop: AtomicBool,
    /// the job that compresses what came
    job: Mutex<String>,
    /// queued | running | waiting (for a job to end) | done | stopped | failed, why, and when it ended
    now: Mutex<(&'static str, String, Option<Instant>)>,
}

impl Task {
    fn new(what: &'static str, name: &str, folder: &str, bytes: u64, version: Option<&str>) -> Arc<Task> {
        // (told from those of the program before this one)
        static NEXT: OnceLock<AtomicU64> = OnceLock::new();
        let next = NEXT.get_or_init(|| AtomicU64::new(std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(1, |d| d.as_millis() as u64)));
        Arc::new(Task { id: next.fetch_add(1, Ordering::Relaxed), what, name: name.to_owned(), version: version.map(str::to_owned), folder: folder.to_owned(), bytes, got: AtomicU64::new(0), stop: AtomicBool::new(false), job: Mutex::default(), now: Mutex::new(("queued", String::new(), None)) })
    }

    fn set(&self, state: &'static str) {
        self.now.lock().unwrap().0 = state;
    }

    fn end(&self, r: Result<(), Fault>) {
        let (state, why) = match r {
            Ok(()) => ("done", String::new()),
            Err(Fault::Stopped) => ("stopped", String::new()),
            Err(e) => ("failed", index::said(e)),
        };
        if state == "failed" {
            tracing::warn!("{} {}: {why}", self.what, self.name);
        }
        *self.now.lock().unwrap() = (state, why, Some(Instant::now()));
    }

    fn over(&self) -> bool {
        self.now.lock().unwrap().2.is_some()
    }

    fn says(&self) -> Value {
        let now = self.now.lock().unwrap().clone();
        let mut o = json!({"id": self.id, "what": self.what, "name": self.name, "state": now.0, "got": self.got.load(Ordering::Relaxed), "bytes": self.bytes});
        if let Some(version) = &self.version {
            o["version"] = json!(version);
        }
        for (k, v) in [("folder", &self.folder), ("error", &now.1), ("job", &*self.job.lock().unwrap())] {
            if !v.is_empty() {
                o[k] = json!(v);
            }
        }
        o
    }

    /// How much is there; whether to go on.
    fn on(&self, got: u64) -> bool {
        self.got.store(got, Ordering::Relaxed);
        !self.stop.load(Ordering::Relaxed)
    }
}

static TASKS: Mutex<Vec<Arc<Task>>> = Mutex::new(Vec::new());

/// Puts a task among the others, unless one for the same is under way: that one, then.
fn among(t: Arc<Task>) -> (Arc<Task>, bool) {
    let mut all = TASKS.lock().unwrap();
    all.retain(|t| t.now.lock().unwrap().2.is_none_or(|at| at.elapsed() < TOLD));
    if let Some(same) = all.iter().find(|x| !x.over() && x.name == t.name && x.folder == t.folder) {
        return (same.clone(), false);
    }
    // (what is said is how it went the last time)
    all.retain(|x| !(x.name == t.name && x.folder == t.folder));
    all.push(t.clone());
    (t, true)
}

fn tasks() -> Value {
    TASKS.lock().unwrap().iter().map(|t| t.says()).collect()
}

fn line() -> &'static tokio::sync::Semaphore {
    static LINE: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(AT_ONCE);
    &LINE
}

// ---------------------------------------------------------------- models

/// Free room where a folder is or will be.
fn room(dir: &Path) -> Option<u64> {
    let there = dir.ancestors().find(|d| d.is_dir())?;
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        let path = std::ffi::CString::new(there.as_os_str().as_bytes()).ok()?;
        let mut s: libc::statvfs = unsafe { std::mem::zeroed() };
        // (one read of the system's into a value of our own)
        (unsafe { libc::statvfs(path.as_ptr(), &mut s) } == 0).then(|| (s.f_bavail as u64).saturating_mul(s.f_frsize as u64))
    }
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        let path: Vec<u16> = there.as_os_str().encode_wide().chain([0]).collect();
        let mut free = 0u64;
        (unsafe { windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW(path.as_ptr(), &mut free, std::ptr::null_mut(), std::ptr::null_mut()) } != 0).then_some(free)
    }
}

/// Where requests for models go: to the host they are held on, and nowhere else. (`KORAT_DEV_SITES`, in a debug build: a server that stands for it, for tests.)
fn site(url: &str) -> (String, impl Fn(&str) -> bool) {
    let dev = std::env::var("KORAT_DEV_SITES").ok().filter(|_| cfg!(debug_assertions));
    let at = match &dev {
        Some(d) => format!("{d}/{}", url.trim_start_matches("https://")),
        None => url.to_owned(),
    };
    (at, move |u: &str| dev.as_ref().map_or_else(|| korat_plugin_host::source::leads(u), |d| u.starts_with(d)))
}

/// Fetches a model into the folder of its list, compressed as Korat holds it or as its publisher has it (blocking). Then the file is told that is to be compressed here.
fn fetch(m: &Model, h: &Held, dir: &Path, t: &Task) -> Result<Option<PathBuf>, Fault> {
    let (itself, packed) = (dir.join(m.leaf()), dir.join(format!("{}{COMPRESSED}", m.leaf())));
    let (to, other) = if h.original { (itself, packed) } else { (packed, itself) };
    // (under that name there is a model already: the other form of this one, or another one)
    if other.exists() {
        return Err(Fault::Said(format!("there is another file {} already", other.display())));
    }
    let was = to.exists();
    let (at, goes) = site(&held::url(h)?);
    let w = get::Wanted { url: &at, to: &to, bytes: h.bytes, sha256: &h.sha256, goes: &goes };
    let left = h.bytes.saturating_sub(w.part().metadata().map_or(0, |p| p.len()));
    if let Some(free) = room(dir).filter(|free| !was && *free < left) {
        return Err(Fault::Said(format!("not enough room in {}: {:.1} GB free, {:.1} GB needed", dir.display(), free as f64 / 1e9, left as f64 / 1e9)));
    }
    get::file(&w, &mut |got| t.on(got))?;
    // (one that lay there before is its owner's, as it is)
    Ok((h.original && !was).then_some(to))
}

/// `POST /studio/downloads {"model": {name, folder, bytes, sha256}}`: whoever wrote what is asked for, only its hash says which file comes, out of those Korat holds or knows its publisher of; it lies in the folder of a list there
/// is, under a plain name of a file of weights.
async fn download(h: Host, body: Value) -> Response {
    let Some(m) = Model::of(&body["model"]).filter(|m| !m.sha256.is_empty()) else {
        return refuse(StatusCode::BAD_REQUEST, "model: a name that ends with .safetensors or .gguf, a folder, its bytes and its sha256".into());
    };
    let Some(dir) = (h.models)(&m.folder) else {
        return refuse(StatusCode::BAD_REQUEST, format!("there is no list {}", m.folder));
    };
    let one = match held::index().await {
        Err(e) => return refuse(StatusCode::BAD_GATEWAY, e),
        Ok(i) => match held::find(&i, &m.sha256) {
            None => return refuse(StatusCode::CONFLICT, format!("{}: Korat holds no such model", m.leaf())),
            Some(h) => h.clone(),
        },
    };
    let (t, new) = among(Task::new("model", m.leaf(), &m.folder, one.bytes, None));
    if new {
        let t = t.clone();
        tokio::spawn(async move {
            let _one = line().acquire().await;
            t.set("running");
            let of = t.clone();
            let r = tokio::task::spawn_blocking(move || fetch(&m, &one, &dir, &of)).await.unwrap_or_else(|e| Err(e.into()));
            if r.is_ok() {
                (h.put)();
            }
            t.end(r.map(|came| {
                let job = came.and_then(|file| (h.compress)(&t.name, file));
                *t.job.lock().unwrap() = job.unwrap_or_default();
            }));
        });
    }
    (StatusCode::ACCEPTED, Json(t.says())).into_response()
}

/// `POST /studio/models/held {"sha256": [..]}`: which of these can be fetched, how large they come, under which licence.
async fn holds(body: Value) -> Response {
    match held::index().await {
        Err(e) => refuse(StatusCode::BAD_GATEWAY, e),
        Ok(i) => {
            let asked = body["sha256"].as_array().into_iter().flatten().filter_map(Value::as_str).take(1024);
            let all: serde_json::Map<String, Value> = asked.filter_map(|k| Some((k.to_owned(), held::find(&i, k)?.says()))).collect();
            Json(json!({"models": all})).into_response()
        }
    }
}

// ---------------------------------------------------------------- plugins

const DOES: [&str; 5] = ["install", "update", "enable", "disable", "remove"];

/// Does something with a plugin of this folder, from its file being fetched to its nodes being there.
async fn act(h: &Host, dir: PathBuf, t: Arc<Task>, preferred: String) -> Result<(), Fault> {
    let name = t.name.clone();
    let mut bytes = None;
    if matches!(t.what, "install" | "update") {
        let index = index_now(crate::plugins::folder()).await?;
        let e = index.entry(&name).ok_or_else(|| Fault::Said(format!("the index has no plugin {name}")))?;
        let v = e.select(crate::bare::API, t.version.as_deref()).ok_or_else(|| Fault::Said(match &t.version {
            Some(version) => format!("{name} {version} is unavailable or incompatible with this service or kernel library"),
            None => format!("{name} needs a newer service or kernel library"),
        }))?.clone();
        let (index, to, of, official) = (index.clone(), dir.clone(), t.clone(), e.official);
        let b = tokio::task::spawn_blocking(move || -> Result<Vec<u8>, Fault> {
            index.download(&to, &of.name, &v, official, &preferred, &mut |got| of.on(got))
        });
        bytes = Some(b.await.map_err(Fault::from)??);
    }
    // (one at a time; and none under a job that works with it)
    static ONE: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());
    let _one = loop {
        let one = ONE.lock().await;
        if t.stop.load(Ordering::Relaxed) {
            return Err(Fault::Stopped);
        }
        if !(h.busy)(&name) {
            break one;
        }
        drop(one);
        t.set("waiting");
        tokio::time::sleep(Duration::from_millis(300)).await;
    };
    t.set("running");
    let what = t.what;
    tokio::task::spawn_blocking(move || {
        match (what, bytes) {
            ("enable", _) => folder::turn(&dir, &name, true)?,
            ("disable", _) => folder::turn(&dir, &name, false)?,
            ("remove", _) => folder::remove(&dir, &name, &crate::plugins::found().wrong)?,
            (_, Some(b)) => folder::put(&dir, &name, &b)?,
            _ => {}
        }
        crate::plugins::again();
        Ok(())
    })
    .await
    .map_err(Fault::from)?
}

/// A task of the manager's, by its words.
fn asked(what: &str, name: &str, version: Option<&str>) -> Result<Arc<Task>, String> {
    let what = *DOES.iter().find(|d| **d == what).ok_or_else(|| format!("{what}: {}", DOES.join(", ")))?;
    // (a file that is no plugin can be removed, by its name)
    let file = what == "remove" && name.ends_with(".wasm") && !name.contains(['/', '\\']);
    if !crate::plugins::is_name(name) && !file {
        return Err(format!("{name}: no plugin's name"));
    }
    if version.is_some_and(|v| what != "install" || !index::valid_version(v)) {
        return Err("version requires install and a release number such as 1.0.0".into());
    }
    Ok(Task::new(what, korat_plugin_host::source::current_id(name), "", 0, version))
}

/// The plugins here of which there is a newer version that runs here: name, what it is, what there is.
async fn updates(dir: &Path) -> Result<Vec<(String, String, String)>, String> {
    let (index, dir) = (index_now(crate::plugins::folder()).await?, dir.to_owned());
    let look = move || {
        let here = folder::all(&dir).into_iter().filter_map(|l| Some((l.name()?.to_owned(), l.read.as_ref().ok()?.says["version"].as_str().unwrap_or("").to_owned())));
        here.filter_map(|(name, has)| index.newer(&name, &has, crate::bare::API).map(|v| v.version.clone()).map(|new| (name, has, new))).collect()
    };
    tokio::task::spawn_blocking(look).await.map_err(|e| e.to_string())
}

fn told(all: &[(String, String, String)]) -> Value {
    json!({"updates": all.iter().map(|(name, has, new)| json!({"name": name, "version": has, "newer": new})).collect::<Vec<_>>()})
}

/// `korat-serve plugins <instance> [install|update|enable|disable|remove <plugin>.. | updates | index]`: says what there is then. `update` alone: all that can be.
pub async fn command(words: &[String]) -> anyhow::Result<Value> {
    if words.first().is_some_and(|w| w == "index") {
        let option = |what: &str| words[1..].iter().any(|s| s == what);
        return catalogue::listing(option("--compact"), option("--refresh"), crate::plugins::folder()).await.map_err(anyhow::Error::msg);
    }
    if let Some((what, names)) = words.split_first() {
        let dir = crate::plugins::folder().ok_or_else(|| anyhow::anyhow!("no plugins folder"))?.to_owned();
        let (mut source, mut version, mut names) = (None, None, names);
        while let Some((option, rest)) = names.split_first().filter(|(o, _)| o.starts_with("--")) {
            match option.split_once('=') {
                Some(("--source", s)) if source.is_none() => source = Some(s),
                Some(("--version", v)) if what == "install" && version.is_none() => version = Some(v),
                _ => anyhow::bail!("{what}: unknown or repeated option {option}"),
            }
            names = rest;
        }
        let source = source.unwrap_or("");
        if korat_plugin_host::source::platform(source).is_none() { anyhow::bail!("unknown plugin source"); }
        let all = if what == "updates" || (what == "update" && names.is_empty()) { Some(updates(&dir).await.map_err(anyhow::Error::msg)?) } else { None };
        if what == "updates" {
            return Ok(told(&all.unwrap_or_default()));
        }
        let every: Vec<String> = all.iter().flatten().map(|u| u.0.clone()).collect();
        let names = if all.is_some() { &every[..] } else { names };
        if all.is_some() && names.is_empty() {
            return Ok(crate::plugins::list());
        }
        if names.is_empty() {
            anyhow::bail!("{what}: which plugin?");
        }
        for n in names {
            let t = asked(what, n, version).map_err(anyhow::Error::msg)?;
            act(&Host::bare(true), dir.clone(), t, source.to_owned()).await.map_err(|e| anyhow::anyhow!("{n}: {}", index::said(e)))?;
        }
    }
    Ok(crate::plugins::list())
}

// ---------------------------------------------------------------- the interface

fn refuse(status: StatusCode, why: String) -> Response {
    (status, Json(json!({"error": why}))).into_response()
}

async fn listed(h: &Host) -> Value {
    let (api, busy) = (h.api, h.busy.clone());
    let says = move || {
        // (whatever was put there or taken away by hand: it counts from when somebody looks)
        if TASKS.lock().unwrap().iter().all(|t| t.over()) && !busy("") {
            crate::plugins::again();
        }
        let mut all = crate::plugins::list();
        all["nodes"] = json!(crate::nodes::library(api).id);
        all["off"] = json!(crate::plugins::is_off());
        all
    };
    tokio::task::spawn_blocking(says).await.unwrap_or(Value::Null)
}

pub fn routes<S: Clone + Send + Sync + 'static>(h: Host) -> Router<S> {
    let (a, b, c, d) = (h.clone(), h.clone(), h.clone(), h);
    Router::new()
        .route("/studio/plugins", get(move || async move { Json(listed(&a).await) }).post(move |Json(q): Json<Value>| async move {
            if crate::plugins::is_off() {
                return refuse(StatusCode::CONFLICT, "this instance is started without plugins (--disable-plugins)".into());
            }
            let Some(dir) = crate::plugins::folder().map(Path::to_owned) else { return refuse(StatusCode::CONFLICT, "no plugins folder".into()) };
            let version = match &q["version"] {
                Value::Null => None,
                Value::String(v) if q["do"] == "install" => Some(v.as_str()),
                _ => return refuse(StatusCode::BAD_REQUEST, "version is a release number for install only".into()),
            };
            let source = q["source"].as_str().unwrap_or("");
            if korat_plugin_host::source::platform(source).is_none() {
                return refuse(StatusCode::BAD_REQUEST, "unknown plugin source".to_owned());
            }
            let begin = |t: Arc<Task>| {
                let source = source.to_owned();
                let (current, new) = among(t.clone());
                if !new && (current.what != t.what || current.version != t.version) {
                    return None;
                }
                if new {
                    let (t, b, dir) = (t.clone(), b.clone(), dir.clone());
                    tokio::spawn(async move {
                        let r = act(&b, dir, t.clone(), source).await;
                        t.end(r);
                    });
                }
                Some(current.says())
            };
            // (`{"do": "update"}` without a name: all that can be)
            if q["do"] == "update" && q["name"].is_null() {
                return match updates(&dir).await {
                    Err(e) => refuse(StatusCode::BAD_GATEWAY, e),
                    Ok(all) => (StatusCode::ACCEPTED, Json(json!({"tasks": all.iter().filter_map(|u| asked("update", &u.0, None).ok()).filter_map(begin).collect::<Vec<_>>()}))).into_response(),
                };
            }
            match asked(q["do"].as_str().unwrap_or(""), q["name"].as_str().unwrap_or(""), version) {
                Err(e) => refuse(StatusCode::BAD_REQUEST, e),
                Ok(t) => match begin(t) {
                    Some(task) => (StatusCode::ACCEPTED, Json(task)).into_response(),
                    None => refuse(StatusCode::CONFLICT, "another action is in progress for this plugin".into()),
                },
            }
        }))
        .route("/studio/plugins/updates", get(|| async {
            let Some(dir) = crate::plugins::folder() else { return refuse(StatusCode::CONFLICT, "no plugins folder".into()) };
            match updates(dir).await {
                Ok(all) => Json(told(&all)).into_response(),
                Err(e) => refuse(StatusCode::BAD_GATEWAY, e),
            }
        }))
        .route("/studio/plugins/index", get(|axum::extract::Query(q): axum::extract::Query<std::collections::HashMap<String, String>>| async move {
            let option = |key: &str| q.get(key).is_some_and(|v| v == "1" || v == "true");
            match catalogue::listing(option("compact"), option("refresh"), crate::plugins::folder()).await {
                Ok(index) => Json(index).into_response(),
                Err(e) => refuse(StatusCode::BAD_GATEWAY, e),
            }
        }))
        .route("/studio/models/held", post(|Json(q): Json<Value>| holds(q)))
        .route("/studio/downloads", get(move || async move { Json(json!({"tasks": tasks(), "nodes": crate::nodes::library(c.api).id})) }).post(move |Json(q): Json<Value>| download(d, q)))
        .route("/studio/downloads/{id}/stop", post(|At(id): At<u64>| async move {
            match TASKS.lock().unwrap().iter().find(|t| t.id == id) {
                Some(t) => {
                    t.stop.store(true, Ordering::Relaxed);
                    Json(t.says()).into_response()
                }
                None => refuse(StatusCode::NOT_FOUND, "no such download".into()),
            }
        }))
}
