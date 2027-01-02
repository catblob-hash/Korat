//! Generating: a node's request with its pictures put in (off the UI thread), queued on the backend as one batch per
//! request (the switch to its setup, then the generation: `/studio/queue`), its events followed, and what comes back saved on this machine with its parameters. Also the painters' live textures and a few
//! file actions.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::Ordering;

use fluent::el::repaint;
use serde_json::Value;

use crate::app::{App, Job, Task};
use crate::conn::cancel_remote;

use crate::graph::remote::{self, RNode};
use crate::imgops;
use crate::net::Endpoint;
use crate::pics;

fn post_job(task: &Task, id: u64, f: impl FnOnce(&mut Job) + Send + 'static) {
    task.post(move |app| {
        if let Some(j) = app.jobs.get_mut(&id) {
            f(j);
        }
        repaint();
    });
}

/// What a backend graph made for this machine: a picture or a video, saved under `outputs/`.
pub struct Made {
    /// Which of the outputs asked for it is of.
    pub at: usize,
    pub bytes: Arc<Vec<u8>>,
    pub video: bool,
    pub file: PathBuf,
    pub shown: Option<(pics::Pic, (u32, u32))>,
    pub error: Option<String>,
}

/// How a node of a backend graph goes: it starts, what it made before is taken, it is done (and how long it took).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NodeEvent {
    Starts,
    Kept,
    Done(u64),
}

/// How long each node of a request takes, from its events. One runs at a time: from its start to its `node_done` (which
/// says its time), or on a backend that does not send that, to the next node's start or the first output.
#[derive(Default)]
struct NodeClock {
    running: Option<(String, std::time::Instant)>,
    took: std::collections::HashMap<String, u64>,
}

impl NodeClock {
    fn event(&mut self, event: &str, v: &Value, now: std::time::Instant) -> Vec<(String, NodeEvent)> {
        let mut out = Vec::new();
        let said = (event == "node_done").then(|| v["ms"].as_u64()).flatten();
        if matches!(event, "node" | "node_done" | "output" | "done")
            && let Some((node, since)) = self.running.take()
        {
            let ms = said.unwrap_or_else(|| now.saturating_duration_since(since).as_millis() as u64);
            // (a node of the library may be several of the engine's: they add up)
            let all = self.took.entry(node.clone()).or_default();
            *all += ms;
            out.push((node, NodeEvent::Done(*all)));
        }
        if event == "node"
            && let Some(node) = v["node"].as_str()
        {
            if v["cached"].as_bool() == Some(true) {
                // (unless another part of it ran)
                if !self.took.contains_key(node) {
                    self.took.insert(node.to_owned(), 0);
                    out.push((node.to_owned(), NodeEvent::Kept));
                }
            } else {
                self.running = Some((node.to_owned(), now));
                out.push((node.to_owned(), NodeEvent::Starts));
            }
        }
        out
    }
}

/// How far a run's events were followed. Who asks for them again is told all of them from the start, but of steps one
/// after the other only the last: those there were are passed over by counting the others.
#[derive(Default)]
struct Place {
    seen: usize,
    /// How many of those still to come were seen before.
    old: usize,
}

#[derive(Debug, PartialEq)]
enum At {
    New,
    Old,
    /// The run is not one the backend knows: another process than it was asked of.
    Lost,
}

impl Place {
    /// The events are asked for again.
    fn again(&mut self) {
        self.old = self.seen;
    }

    fn at(&mut self, event: &str) -> At {
        match event {
            // (a sign that it is there, or what is told to who listens at the time)
            ":" => At::Old,
            "sound" => At::New,
            "step" if self.old > 0 => At::Old,
            "step" => At::New,
            // (a run that ended was not followed any further)
            "done" | "error" | "cancelled" if self.old > 0 => At::Lost,
            _ if self.old > 0 => {
                self.old -= 1;
                At::Old
            }
            _ => {
                self.seen += 1;
                At::New
            }
        }
    }
}

/// Waits for a lost connection to come back. False: it did not, or the run was stopped meanwhile.
fn back(endpoint: &Endpoint, stopped: &dyn Fn() -> bool) -> bool {
    let since = std::time::Instant::now();
    while since.elapsed() < crate::conn::LOST && !stopped() {
        if endpoint.answers() {
            return !stopped();
        }
        std::thread::sleep(std::time::Duration::from_millis(700));
    }
    false
}

/// What a backend graph's outputs made: pictures and videos, and texts (by output, one per item); `ms`: what the node
/// they come from took, without the nodes before it.
#[derive(Default)]
pub struct Ran {
    pub made: Vec<Made>,
    pub texts: BTreeMap<usize, Vec<String>>,
    pub ms: u64,
    /// What each node of the graph took (0: kept from before).
    pub took: std::collections::HashMap<String, u64>,
}

/// Runs a piece of the backend's graph (`/studio/prompt`): its progress on job `id` (a text as it is generated to
/// `on_text`: output, item, the new part; its nodes as they run to `on_node`, by their ids there), then what its outputs made, fetched and saved. Err("cancelled") when it was
/// cancelled.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_graph(
    task: &Task,
    endpoint: &Endpoint,
    id: u64,
    nodes: &BTreeMap<String, Arc<RNode>>,
    outputs: &[(String, usize)],
    preview: bool,
    out_dir: PathBuf,
    on_text: &dyn Fn(&Task, usize, usize, String),
    on_node: &dyn Fn(&Task, String, NodeEvent),
) -> Result<Ran, String> {
    let t0 = std::time::Instant::now();
    post_job(task, id, |j| {
        j.state = "queued".into();
        j.stage = "queued".into();
    });
    let cancel = {
        let (tx, rx) = std::sync::mpsc::channel();
        task.post(move |app| {
            let _ = tx.send(app.jobs.get(&id).map(|j| j.cancel.clone()));
        });
        rx.recv_timeout(std::time::Duration::from_secs(5)).ok().flatten()
    };
    if cancel.as_ref().is_some_and(|c| c.load(Ordering::SeqCst)) {
        return Err("cancelled".into());
    }
    let body = remote::request(nodes, outputs, preview)?;
    let answer = endpoint.post_json("/studio/prompt", &body)?;
    let rid = answer["id"].as_str().ok_or("服务端的队列没有回答")?.to_owned();
    {
        let rid = rid.clone();
        post_job(task, id, move |j| j.remote = Some(rid));
    }
    let mut cancel_sent = false;
    // (each file, the output it is of, and its ending where the backend says it)
    let mut files: Vec<(u64, usize, Option<String>)> = Vec::new();
    let mut texts: BTreeMap<usize, Vec<String>> = BTreeMap::new();
    let mut done = false;
    let mut failure: Option<String> = None;
    let mut clock = NodeClock::default();
    let mut compressed = false;
    // (each step's preview is made at the size the one before it is drawn at: sharp from its first frame)
    let mut last_preview: Option<pics::Pic> = None;
    let place = std::cell::RefCell::new(Place::default());
    let mut follow = |event: &str, data: &str| {
        if let Some(c) = &cancel
            && c.load(Ordering::SeqCst)
            && !cancel_sent
        {
            cancel_sent = true;
            cancel_remote(endpoint, &rid);
        }
        match place.borrow_mut().at(event) {
            At::New => {}
            At::Old => return true,
            At::Lost => {
                failure = Some("断线的时候服务端重启了，这次运行没有结果".into());
                return false;
            }
        }
        let v: Value = serde_json::from_str(data).unwrap_or(Value::Null);
        for (node, e) in clock.event(event, &v, std::time::Instant::now()) {
            on_node(task, node, e);
        }
        match event {
            "started" => {
                post_job(task, id, |j| {
                    j.state = "running".into();
                    j.stage = "engine".into();
                });
                true
            }
            "stage" => {
                let stage = v["stage"].as_str().unwrap_or("").to_owned();
                // (a loader has its model compressed first: how far that is, in MB)
                let part = |k: &str| (stage == "compress").then(|| v[k].as_u64().unwrap_or(0) / 1_000_000).unwrap_or(0);
                let (step, total) = (part("done"), part("all"));
                compressed |= stage == "compress";
                post_job(task, id, move |j| {
                    j.state = "running".into();
                    if j.stage == "compress" || stage == "compress" {
                        (j.step, j.total) = (step, total);
                    }
                    j.stage = stage;
                });
                true
            }
            "step" => {
                let (step, total, ms) = (v["step"].as_u64().unwrap_or(0), v["total"].as_u64().unwrap_or(0), v["ms"].as_f64().unwrap_or(0.0));
                let size = last_preview.and_then(|p| pics::shown_size(p, pics::Spot::Node));
                let bytes = v["preview"].as_str().and_then(pics::data_url_bytes);
                let preview = bytes.as_ref().and_then(|b| pics::texture_sized(b, 1024, size).ok()).map(|(pic, _)| pic);
                last_preview = preview.or(last_preview);
                task.post(move |app| {
                    match app.jobs.get_mut(&id) {
                        Some(j) => {
                            j.state = "running".into();
                            j.stage = "sampling".into();
                            j.step = step;
                            j.total = total;
                            j.ms = ms;
                            #[cfg(feature = "web")]
                            if let Some(b) = bytes {
                                let no = j.seen.as_ref().map_or(0, |s| s.0) + 1;
                                j.seen = Some((no, Arc::new(b)));
                            }
                            if let Some(pic) = preview
                                && let Some(old) = j.preview.replace(pic)
                            {
                                old.release();
                            }
                        }
                        None => {
                            if let Some(pic) = preview {
                                pic.release();
                            }
                        }
                    }
                    repaint();
                });
                true
            }
            "text" => {
                let (k, i) = (v["output"].as_u64().unwrap_or(0) as usize, v["index"].as_u64().unwrap_or(0) as usize);
                if let Some(d) = v["delta"].as_str().filter(|d| !d.is_empty()) {
                    on_text(task, k, i, d.to_owned());
                }
                true
            }
            "output" => {
                match v["text"].as_str() {
                    Some(t) => {
                        let (k, i) = (v["output"].as_u64().unwrap_or(0) as usize, v["index"].as_u64().unwrap_or(0) as usize);
                        let l = texts.entry(k).or_default();
                        if l.len() <= i {
                            l.resize(i + 1, String::new());
                        }
                        l[i] = t.to_owned();
                    }
                    None => {
                        let at = outputs.iter().position(|(n, k)| v["node"] == **n && v["output"] == *k).unwrap_or(0);
                        files.extend(v["file"].as_u64().map(|k| (k, at, v["ext"].as_str().map(str::to_owned))));
                    }
                }
                true
            }
            "done" => {
                done = true;
                false
            }
            "error" | "cancelled" => {
                failure = Some(if event == "cancelled" { "cancelled".into() } else { v["message"].as_str().map(crate::i18n::from_backend).unwrap_or_else(|| "出错了".to_owned()) });
                false
            }
            _ => true,
        }
    };
    // (a connection lost on the way: the backend goes on, and tells from the start to who asks again)
    let (events, stopped) = (format!("/studio/generations/{rid}/events"), || cancel.as_ref().is_some_and(|c| c.load(Ordering::SeqCst)));
    let (mut ended, mut idle) = (false, 0);
    let cut = loop {
        let before = place.borrow().seen;
        let r = endpoint.get_sse(&events, |event, data| {
            let on = follow(event, data);
            ended = !on;
            on
        });
        if ended {
            break None;
        }
        // (asked again a few times at most with nothing new to hear)
        idle = if place.borrow().seen > before { 0 } else { idle + 1 };
        if idle > 5 || !back(endpoint, &stopped) {
            break Some(r.err().unwrap_or_else(|| "服务端没给结果就断开了".into()));
        }
        place.borrow_mut().again();
    };
    if compressed {
        task.post(crate::conn::load_models);
    }
    if !done {
        return Err(failure.or(cut).unwrap_or_else(|| "服务端没给结果就断开了".into()));
    }
    // ---- fetched and saved
    let _ = std::fs::create_dir_all(&out_dir);
    let total_ms = t0.elapsed().as_millis() as u64;
    let mut made = Vec::new();
    for (k, at, ext) in files {
        let from = format!("/studio/generations/{rid}/files/{k}");
        let bytes = endpoint.get_raw(&from).or_else(|e| if back(endpoint, &stopped) { endpoint.get_raw(&from) } else { Err(e) })?;
        let video = bytes.len() > 12 && &bytes[4..8] == b"ftyp";
        // (a file that is no picture has an ending of its own)
        let own = ext.filter(|e| !matches!(e.as_str(), "png" | "mp4") && e.chars().all(|c| c.is_ascii_alphanumeric()));
        let shown = if video || own.is_some() { None } else { pics::texture(&bytes, pics::FULL).ok() };
        // (shown only: into the temp folder, as ComfyUI's previews; Save writes to the outputs folder)
        let path = crate::outputs::next_temp(&out_dir, if video { "mp4" } else { own.as_deref().unwrap_or(imgops::kind_of(&bytes).1) });
        let saved = std::fs::write(&path, &bytes);
        made.push(Made { at, bytes: Arc::new(bytes), video, file: path, shown, error: saved.err().map(|e| format!("没能保存：{e}")) });
    }
    let ms = outputs.first().and_then(|(node, _)| clock.took.get(node)).copied().unwrap_or(total_ms);
    Ok(Ran { made, texts, ms, took: clock.took })
}

/// `YYYYmmdd_HHMMSS` in local time where the system says what that is.
#[cfg_attr(windows, allow(unreachable_code))]
pub(crate) fn timestamp() -> String {
    #[cfg(windows)]
    {
        let (y, mo, d, h, mi, s) = crate::win::local_now();
        return format!("{y:04}{mo:02}{d:02}_{h:02}{mi:02}{s:02}");
    }
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0) as i64;
    #[cfg(unix)]
    {
        // SAFETY: localtime_r writes into the tm we own; time_t is i64 on the platforms built for.
        unsafe {
            let t = secs as libc::time_t;
            let mut tm: libc::tm = std::mem::zeroed();
            if !libc::localtime_r(&t, &mut tm).is_null() {
                return format!("{:04}{:02}{:02}_{:02}{:02}{:02}", tm.tm_year + 1900, tm.tm_mon + 1, tm.tm_mday, tm.tm_hour, tm.tm_min, tm.tm_sec);
            }
        }
    }
    // (a page is told how far its clock is from UTC, in minutes)
    #[cfg(target_family = "wasm")]
    let secs = secs + std::env::var("KORAT_ZONE").ok().and_then(|m| m.parse::<i64>().ok()).unwrap_or(0) * 60;
    let days = secs.div_euclid(86400);
    let rem = secs.rem_euclid(86400);
    // civil from days (UTC)
    let z = days + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + if m <= 2 { 1 } else { 0 };
    format!("{y:04}{m:02}{d:02}_{:02}{:02}{:02}", rem / 3600, rem / 60 % 60, rem % 60)
}

/// Writes a picture where the user picks.
pub fn save_as(app: &mut App, bytes: Arc<Vec<u8>>, name: String) {
    app.spawn(move |_| {
        if let Some(path) = crate::pick::FileDialog::new().set_file_name(&name).save_file() {
            let _ = std::fs::write(path, bytes.as_slice());
        }
    });
}

/// A copy of a file, where the user says.
pub fn save_copy(app: &mut App, from: std::path::PathBuf, name: String) {
    app.spawn(move |_| {
        if let Some(to) = crate::pick::FileDialog::new().set_file_name(&name).save_file() {
            let _ = crate::outputs::copy(&from, &to);
        }
    });
}

pub fn copy_image(app: &mut App, bytes: Arc<Vec<u8>>) {
    app.spawn(move |_| {
        crate::pick::put_image(&bytes);
    });
}

/// Opens a web page in the user's browser.
pub fn open_url(url: &str) {
    crate::proc::open(url);
}

/// Opens a file with the system's default program (videos, the outputs folder).
pub fn open_path(path: &Path) {
    crate::proc::open(path);
}

/// What [`reveal_path`] is called, and its icon.
pub const REVEAL: (&str, &str) = if cfg!(target_family = "wasm") {
    ("下载", "Download")
} else if cfg!(target_os = "macos") {
    ("在访达中显示", "FolderOpen")
} else {
    ("在文件夹中显示", "FolderOpen")
};

/// Shows a file in the system's file manager, selected. In a browser: downloads it.
pub fn reveal_path(path: &Path) {
    #[cfg(target_family = "wasm")]
    crate::web::download(path);
    #[cfg(target_os = "macos")]
    let _ = crate::proc::command("open").arg("-R").arg(path).spawn();
    #[cfg(windows)]
    let _ = crate::proc::command("explorer").arg(format!("/select,{}", path.display())).spawn();
    #[cfg(not(any(target_os = "macos", windows, target_family = "wasm")))]
    let _ = crate::proc::command("xdg-open").arg(path.parent().unwrap_or(path)).spawn();
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    /// A backend that does what it is told with each connection: how much of the run's events it says before it hangs up.
    fn backend(says: Vec<Vec<(&'static str, Value)>>) -> Endpoint {
        use std::io::{BufRead, BufReader, Read, Write};
        let l = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let base = format!("http://{}", l.local_addr().unwrap());
        std::thread::spawn(move || {
            let mut says = says.into_iter();
            for c in l.incoming().flatten() {
                let mut r = BufReader::new(c.try_clone().unwrap());
                let (mut first, mut line, mut long) = (String::new(), String::new(), 0);
                let _ = r.read_line(&mut first);
                while r.read_line(&mut line).is_ok_and(|n| n > 2) {
                    long = line.to_lowercase().strip_prefix("content-length:").map_or(long, |n| n.trim().parse().unwrap());
                    line.clear();
                }
                let _ = r.read_exact(&mut vec![0; long]);
                let mut c = c;
                if first.contains("/events") {
                    let _ = c.write_all(b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\nconnection: close\r\n\r\n: hello\n\n");
                    for (event, data) in says.next().unwrap_or_default() {
                        let _ = c.write_all(format!("event: {event}\ndata: {data}\n\n").as_bytes());
                    }
                    continue;
                }
                let body = if first.contains("/health") { "ok" } else { r#"{"id": "g-1"}"# };
                let _ = c.write_all(format!("HTTP/1.1 200 OK\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}", body.len()).as_bytes());
            }
        });
        Endpoint { base, key: String::new() }
    }

    fn follow(says: Vec<Vec<(&'static str, Value)>>) -> (Result<Ran, String>, String, usize) {
        let dir = std::env::temp_dir().join(format!("korat-follow-{}", fastrand::u64(..)));
        let mut app = App::new(dir.clone(), Arc::new(|| {}));
        app.jobs.insert(1, Job::default());
        let (task, at) = (app.task(), backend(says));
        let run = std::thread::spawn(move || {
            let (text, nodes) = (std::cell::RefCell::new(String::new()), std::cell::Cell::new(0));
            let r = run_graph(&task, &at, 1, &BTreeMap::new(), &[("n".into(), 0)], false, dir, &|_, _, _, t| text.borrow_mut().push_str(&t), &|_, _, _| nodes.set(nodes.get() + 1));
            (r, text.into_inner(), nodes.get())
        });
        while !run.is_finished() {
            app.tick();
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        run.join().unwrap()
    }

    #[test]
    fn a_run_goes_on_after_a_lost_connection() {
        let node = |n: &str| ("node", json!({"node": n}));
        let step = |k: u64| ("step", json!({"step": k, "total": 9}));
        let text = |t: &str| ("text", json!({"output": 0, "index": 0, "delta": t}));
        let whole = ("output", json!({"node": "n", "output": 0, "text": "one two three"}));
        // (cut in the middle twice, once with nothing new; told again, steps are only the last of them)
        let (r, said, nodes) = follow(vec![
            vec![("queued", json!({})), ("started", json!({})), node("a"), step(1), step(2), node("n"), text("one ")],
            vec![("queued", json!({})), ("started", json!({}))],
            vec![("queued", json!({})), ("started", json!({})), node("a"), step(9), node("n"), text("one "), text("two ")],
            vec![("queued", json!({})), ("started", json!({})), node("a"), step(9), node("n"), text("one "), text("two "), text("three"), whole.clone(), ("done", json!({}))],
        ]);
        assert_eq!((said.as_str(), r.as_ref().map(|r| r.texts[&0][0].as_str())), ("one two three", Ok("one two three")));
        assert_eq!(nodes, 4, "each node starts and ends once");
    }

    #[test]
    fn a_run_the_backend_no_longer_knows_is_over() {
        let gone = vec![("error", json!({"message": "no such job"}))];
        let (r, ..) = follow(vec![vec![("queued", json!({})), ("started", json!({}))], gone]);
        assert!(r.err().unwrap().contains("服务端重启了"));
        // (one that hangs up again and again is not asked for ever)
        let (r, ..) = follow(vec![vec![("queued", json!({}))]]);
        assert!(r.err().unwrap().contains("断开"));
        // (its own failure is its own)
        let (r, ..) = follow(vec![vec![("queued", json!({}))], vec![("queued", json!({})), ("started", json!({})), ("error", json!({"message": "x"}))]]);
        assert_eq!(r.err().unwrap(), "x");
    }

    #[test]
    fn each_node_takes_its_own_time() {
        let t0 = std::time::Instant::now();
        let at = |ms: u64| t0 + std::time::Duration::from_millis(ms);
        let node = |id: &str, cached: bool| json!({"node": id, "cached": cached});
        // a backend that only says when a node starts: until the next one's start, the last until the first output
        let mut c = NodeClock::default();
        assert_eq!(c.event("node", &node("te", true), at(0)), [("te".to_owned(), NodeEvent::Kept)]);
        assert_eq!(c.event("node", &node("smp", false), at(10)), [("smp".to_owned(), NodeEvent::Starts)]);
        assert!(c.event("step", &json!({"node": "smp"}), at(500)).is_empty());
        assert_eq!(c.event("node", &node("dec", false), at(6010)), [("smp".to_owned(), NodeEvent::Done(6000)), ("dec".to_owned(), NodeEvent::Starts)]);
        assert_eq!(c.event("output", &json!({"node": "dec"}), at(6410)), [("dec".to_owned(), NodeEvent::Done(400))]);
        assert!(c.event("output", &json!({"node": "dec"}), at(6900)).is_empty(), "the second picture's fetching is not its time");
        assert!(c.event("done", &Value::Null, at(7000)).is_empty());
        assert_eq!((c.took["te"], c.took["smp"], c.took["dec"]), (0, 6000, 400));
        // one that says how long it took
        let mut c = NodeClock::default();
        c.event("node", &node("dec", false), at(0));
        assert_eq!(c.event("node_done", &json!({"node": "dec", "ms": 380}), at(900)), [("dec".to_owned(), NodeEvent::Done(380))]);
        assert!(c.event("output", &json!({"node": "dec"}), at(1000)).is_empty());
        // one in two parts, the first kept from before; then the other way round
        let mut c = NodeClock::default();
        c.event("node", &node("n", true), at(0));
        c.event("node", &node("n", false), at(0));
        c.event("node_done", &json!({"node": "n", "ms": 30}), at(30));
        c.event("node", &node("n", false), at(30));
        assert_eq!(c.event("node_done", &json!({"node": "n", "ms": 12}), at(42)), [("n".to_owned(), NodeEvent::Done(42))]);
        assert!(c.event("node", &node("n", true), at(42)).is_empty() && c.took["n"] == 42, "it ran, if not all of it");
    }

    #[test]
    fn a_time_as_a_name() {
        assert_eq!(timestamp().len(), 15);
    }
}
