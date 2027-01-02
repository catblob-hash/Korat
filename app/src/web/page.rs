//! What the page does that the desktop's window has the system for: file dialogs, downloads, the clipboard, opening things; and what it
//! asks of the server's half.

use std::collections::BTreeMap;
use std::ffi::OsStr;
use std::path::PathBuf;
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

use serde_json::{Value, json};

use super::{disk, wire};
use crate::app::App;
use crate::pick::Clip;

pub fn now_ns() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64)
}

/// What went wrong with no `App` in reach: said by the next frame.
static WRONG: Mutex<Vec<String>> = Mutex::new(Vec::new());

fn wrong(words: String) {
    let mut all = WRONG.lock().unwrap_or_else(|p| p.into_inner());
    if !all.contains(&words) {
        all.push(words);
    }
    drop(all);
    super::shell::wake();
}

pub fn take_wrong() -> Vec<String> {
    std::mem::take(&mut *WRONG.lock().unwrap_or_else(|p| p.into_inner()))
}

/// A file that could not be written where it belongs.
pub fn lost(path: &str) {
    wrong(format!("没能写到服务器上：{path}"));
}

// ---------------------------------------------------------------- files in and out

/// Where files put for the browser to download are, under a name of their own each. They are never the server's.
const DOWNLOADS: &str = "/downloads";

/// Where to write a file that the browser is to download.
pub fn download_as(name: &str) -> Option<PathBuf> {
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let dir = format!("{DOWNLOADS}/{}", N.fetch_add(1, std::sync::atomic::Ordering::Relaxed));
    disk::room(&dir);
    Some(PathBuf::from(dir).join(name.replace(['/', '\\'], "_")))
}

/// Whether a file being written goes to the browser, and hands it over if so.
pub fn downloads(path: &str, bytes: &[u8]) -> bool {
    if !path.starts_with(DOWNLOADS) {
        return false;
    }
    wire::save(path.rsplit('/').next().unwrap_or("file"), bytes);
    true
}

fn address(path: &str) -> String {
    format!("/web/file?path={}", wire::escaped(path))
}

/// A file that was uploaded is where it belongs by now: the one it came as goes.
pub fn taken_in(path: &std::path::Path) {
    if let Some(dir) = path.parent().filter(|d| d.parent().is_some_and(|up| up.ends_with("uploads") && up.starts_with(crate::outputs::temp_dir(std::path::Path::new(""))))) {
        let _ = std::fs::remove_file(path);
        let _ = std::fs::remove_dir(dir);
    }
}

/// Has the browser download a file of the server's.
pub fn download(path: &std::path::Path) {
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    wire::say(&json!({"download": format!("{}&name={}", address(&path.to_string_lossy()), wire::escaped(&name)), "name": name}));
}

/// Opens an address, or a file of the server's, in a tab of its own.
pub fn open(what: &OsStr) {
    let what = what.to_string_lossy();
    let to = if what.contains("://") { what.into_owned() } else { address(&what) };
    wire::say(&json!({"open": to}));
}

/// The dialogs that wait for the user, and what was picked in them.
#[allow(clippy::type_complexity)]
static PICKED: (Mutex<BTreeMap<u64, Option<Vec<PathBuf>>>>, Condvar) = (Mutex::new(BTreeMap::new()), Condvar::new());

/// Has the user pick files, which are uploaded; where they are then. Waits: not on the page's own thread.
pub fn pick(endings: &[String], many: bool) -> Option<Vec<PathBuf>> {
    said(|id| json!({"pick": id, "endings": endings, "many": many}))
}

/// Asks the page something under a number of its own, and waits for what it says to it.
fn said(what: impl FnOnce(u64) -> Value) -> Option<Vec<PathBuf>> {
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let id = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let (picked, said) = &PICKED;
    wire::say(&what(id));
    let mut all = picked.lock().unwrap_or_else(|p| p.into_inner());
    loop {
        if let Some(got) = all.remove(&id) {
            return got.filter(|v| !v.is_empty());
        }
        all = said.wait(all).unwrap_or_else(|p| p.into_inner());
    }
}

/// The page says what was picked in dialog `id`, uploaded by now (none: nothing).
pub fn was_picked(id: u64, files: Option<Vec<PathBuf>>) {
    let (picked, said) = &PICKED;
    picked.lock().unwrap_or_else(|p| p.into_inner()).insert(id, files);
    said.notify_all();
}

// ---------------------------------------------------------------- the clipboard

/// What was pasted or copied here last, and when: a page is given what is on the clipboard with a paste, and else has to ask for it.
static CLIP: Mutex<(Option<Instant>, Clip)> = Mutex::new((None, Clip { text: None, png: None }));

/// What was pasted or copied last.
pub fn last_clip() -> Clip {
    let c = &CLIP.lock().unwrap_or_else(|p| p.into_inner()).1;
    Clip { text: c.text.clone(), png: c.png.clone() }
}

/// What is on the clipboard: that of the paste under way, else the page asks for it (and the browser perhaps the user). Waits: not on the page's
/// own thread.
pub fn clip() -> Clip {
    let now = CLIP.lock().unwrap_or_else(|p| p.into_inner()).0.is_some_and(|at| at.elapsed() < Duration::from_secs(1));
    if !now {
        let _ = said(|id| json!({"look": id}));
    }
    last_clip()
}

/// Something was pasted.
pub fn pasted(clip: Clip) {
    *CLIP.lock().unwrap_or_else(|p| p.into_inner()) = (Some(Instant::now()), clip);
}

pub fn put_text(text: String) {
    wire::say(&json!({"copy": text}));
    pasted(Clip { text: Some(text), png: None });
}

pub fn put_image(bytes: &[u8]) {
    // (a browser takes a PNG and nothing else)
    let png = if bytes.starts_with(b"\x89PNG") { Some(bytes.to_vec()) } else { crate::pics::rgba(bytes).map(|(px, w, h)| crate::imgops::png_rgba(w, h, &px)) };
    if let Some(png) = png {
        wire::copy_png(&png);
        pasted(Clip { text: None, png: Some(png) });
    }
}

// ---------------------------------------------------------------- the server's half

fn told(r: &wire::Answer) -> Result<Value, String> {
    let v: Value = serde_json::from_slice(&r.body).unwrap_or_default();
    match r.status {
        200..300 => Ok(v),
        0 => Err("连不上服务器".into()),
        s => Err(v["error"].as_str().map_or_else(|| format!("HTTP {s}"), str::to_owned)),
    }
}

/// Asks the server's half for something, once what was written before is there. What goes wrong is said.
fn ask_after(url: String, body: Vec<u8>, before: impl FnOnce() + Send + 'static) {
    crate::app::after_writes(move || {
        before();
        if let Err(e) = told(&wire::ask("POST", &url, "", &body)) {
            wrong(e);
        }
    });
}

/// A run of the tab in view, with its workflow as it is now and the painted masks it needs.
pub fn ask_run(app: &App, workflow: Vec<u8>, masks: Vec<(PathBuf, Vec<u8>)>, targets: &[u64], force: Option<u64>) {
    let arg = |k: &str, v: Option<String>| v.map(|v| format!("&{k}={v}")).unwrap_or_default();
    let to = targets.iter().map(u64::to_string).reduce(|a, b| format!("{a},{b}"));
    let url = format!("/web/run?tab={}{}{}", app.graph.tab, arg("target", to), arg("force", force.map(|f| f.to_string())));
    ask_after(url, workflow, move || {
        for (path, bytes) in masks {
            if !path.exists() {
                let _ = std::fs::write(path, bytes);
            }
        }
    });
}

/// Stops the run of the tab in view.
pub fn ask_stop(app: &App) {
    if app.graph.run.is_some() {
        ask_after(format!("/web/stop?tab={}", app.graph.tab), Vec::new(), || {});
    }
}

/// Takes run `no` of the tab in view back.
pub fn ask_withdraw(app: &App, no: u64) {
    ask_after(format!("/web/withdraw?tab={}&run={no}", app.graph.tab), Vec::new(), || {});
}

/// Has the server forget the runs of the tab in view that ended.
pub fn ask_forget(app: &App) {
    ask_after(format!("/web/forget?tab={}", app.graph.tab), Vec::new(), || {});
}

pub fn ask_clear(app: &App) {
    ask_after(format!("/web/clear?tab={}", app.graph.tab), Vec::new(), || {});
}

/// Has the server connect to its backend again.
pub fn ask_connect() {
    ask_after("/web/connect".into(), Vec::new(), || {});
}

/// A picture only the server has a reader for.
pub fn decoded(bytes: &[u8]) -> Option<image::RgbaImage> {
    let r = wire::ask("POST", "/web/decode", "", bytes);
    (r.status == 200).then(|| image::load_from_memory(&r.body).ok().map(image::DynamicImage::into_rgba8))?
}

/// A small picture of a file of the server's, made there: `side` at most, what there is to say of it, and whether it is a sheet (`look::Small`).
pub fn glance(path: &std::path::Path, side: u32) -> Option<(image::RgbaImage, String, bool)> {
    let r = wire::ask("GET", &format!("/web/glance?path={}&side={side}", wire::escaped(&path.to_string_lossy())), "", &[]);
    if r.status != 200 {
        return None;
    }
    let facts = wire::header(&r.head, "x-facts").and_then(|f| base64_simd::STANDARD.decode_to_vec(f).ok()).map(|f| String::from_utf8_lossy(&f).into_owned());
    Some((image::load_from_memory(&r.body).ok()?.into_rgba8(), facts.unwrap_or_default(), wire::header(&r.head, "x-sheet") != Some("0")))
}
