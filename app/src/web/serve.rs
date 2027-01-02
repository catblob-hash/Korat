//! `korat-web` on the machine with the GPU: gives the page out, and does for it what a browser cannot: keep files, ask other addresses, run
//! workflows. Everything under `/web/` is for the page of the one who owns this Korat ([`door`]).

pub mod door;
pub mod http;
pub mod watch;

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::{Value, json};

use super::host::{self, After, Host, Hub};
use crate::net;
use http::{Reply, Request};

/// What a file opened by itself may load: itself, and how it is set.
const SHOWN: &str = "img-src 'self'; media-src 'self'; style-src 'unsafe-inline'";

const HELP: &str = "korat-web: Korat in a browser

korat-web [options]            serves it
  --listen ADDR                where (default 0.0.0.0:6006)
  --data DIR                   where settings, workflows, inputs and outputs are (default: as the desktop app)
  --instance NAME              the instance of the backend on this machine (default: the first)
  --page DIR                   the page's files (default: page/ beside this program)
  --verbose                    a line for every request
  --open                       lets everybody in (behind a door of your own: an ssh tunnel, a proxy with a password)
korat-web key [--data DIR]     a link that lets one more browser in (the first to come owns this Korat)
korat-web reset [--data DIR]   forgets who owns it: the next browser to come does";

/// A small picture (a PNG), what there is to say of it, and whether it is a sheet (`look::Small`).
struct Small {
    png: Vec<u8>,
    facts: String,
    sheet: bool,
}

impl Small {
    fn reply(&self) -> Reply {
        Reply::text(200, "image/png", self.png.clone()).header("x-facts", base64_simd::STANDARD.encode_to_string(&self.facts)).header("x-sheet", u8::from(self.sheet).to_string())
    }
}

struct Server {
    hub: Arc<Hub>,
    host: Host,
    door: door::Door,
    page: PathBuf,
    data: PathBuf,
    temp: PathBuf,
    /// The page's files as they were at the start: what they are called with, and the fonts among them (those it starts with, those it gets later).
    build: String,
    fonts: [Vec<String>; 2],
    /// How large the app is, and how much memory it starts with (in pages of 64 KiB).
    size: u64,
    pages: u32,
    /// `--verbose`: a line for every request.
    says: bool,
    /// Small pictures made lately.
    small: Mutex<std::collections::VecDeque<(String, Arc<Small>)>>,
}

pub fn run(args: Vec<String>) -> Result<(), String> {
    let value = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned();
    if args.iter().any(|a| a == "--help" || a == "-h") {
        println!("{HELP}");
        return Ok(());
    }
    let data = value("--data").map_or_else(crate::app::data_dir, PathBuf::from);
    std::fs::create_dir_all(&data).map_err(|e| format!("{}: {e}", data.display()))?;
    let data = data.canonicalize().map_err(|e| e.to_string())?;
    // SAFETY: nothing else runs yet
    unsafe { std::env::set_var("KORAT_APP_DIR", &data) };
    match args.first().map(String::as_str) {
        Some("key") => {
            println!("{}", door::new_key(&data)?);
            return Ok(());
        }
        Some("reset") => {
            door::reset(&data)?;
            println!("the next browser to come owns this Korat");
            return Ok(());
        }
        _ => {}
    }
    let beside = || Some(std::env::current_exe().ok()?.parent()?.join("page"));
    let page = value("--page").map(PathBuf::from).or_else(beside).filter(|p| p.join("index.html").is_file()).ok_or("the page's files are not there (--page DIR)")?;
    let wasm = page.join("korat.wasm");
    let pages = std::fs::read(&wasm).ok().and_then(|b| memory_of(&b)).ok_or_else(|| format!("{} is not there, or is not one", wasm.display()))?;
    let meta = std::fs::metadata(&wasm).map_err(|e| e.to_string())?;
    let fonts = ["", "later/"].map(|at| {
        let mut all: Vec<String> = std::fs::read_dir(page.join("fonts").join(at)).into_iter().flatten().flatten().map(|f| f.file_name().to_string_lossy().into_owned()).filter(|n| [".ttf", ".otf"].iter().any(|e| n.ends_with(e))).map(|n| format!("{at}{n}")).collect();
        all.sort();
        all
    });
    crate::outputs::clear_temp(&data);
    crate::media::start(&data);
    let temp = crate::outputs::temp_dir(&data);
    for dir in ["inputs", "outputs", "workflows", "library", "nodes", "api"].map(|d| data.join(d)).iter().chain([&temp]) {
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    let hub = Arc::new(Hub::new(watch::Watch::new(&data)));
    let host = host::start(data.clone(), value("--instance"), hub.clone())?;
    let at = value("--listen").unwrap_or_else(|| "0.0.0.0:6006".into());
    let listener = TcpListener::bind(&at).map_err(|e| format!("{at}: {e}"))?;
    let door = door::Door::new(&data, args.iter().any(|a| a == "--open"));
    let build = format!("{:x}", crate::imgops::fnv64(format!("{:?}{}", meta.modified().ok(), meta.len()).as_bytes()));
    let server = Arc::new(Server { hub: hub.clone(), host, door, page, data, temp, build, fonts, size: meta.len(), pages, says: args.iter().any(|a| a == "--verbose"), small: Mutex::default() });
    std::thread::spawn(move || {
        loop {
            // (not while the folder is locked: a wait is long)
            let handle = hub.watch.lock().unwrap_or_else(|p| p.into_inner()).handle();
            handle.wait();
            // (a file is written in many steps: once it is quiet, or a moment later)
            std::thread::sleep(Duration::from_millis(40));
            hub.files();
        }
    });
    println!("Korat: http://{at}");
    for c in listener.incoming().flatten() {
        let server = server.clone();
        std::thread::spawn(move || {
            let _ = c.set_nodelay(true);
            let _ = c.set_read_timeout(Some(Duration::from_secs(120)));
            let _ = c.set_write_timeout(Some(Duration::from_secs(120)));
            server.talk(c);
        });
    }
    Ok(())
}

/// The memory a module asks for at the start (of its import `env.memory`), in pages.
fn memory_of(b: &[u8]) -> Option<u32> {
    let number = |at: &mut usize| -> Option<u64> {
        let (mut v, mut shift) = (0u64, 0);
        loop {
            let x = *b.get(*at)?;
            *at += 1;
            v |= u64::from(x & 0x7f) << shift;
            shift += 7;
            if x & 0x80 == 0 {
                return Some(v);
            }
        }
    };
    if !b.starts_with(b"\0asm") {
        return None;
    }
    let mut at = 8;
    loop {
        let kind = *b.get(at)?;
        at += 1;
        let size = number(&mut at)? as usize;
        if kind != 2 {
            at += size;
            continue;
        }
        for _ in 0..number(&mut at)? {
            for _ in 0..2 {
                at += number(&mut at)? as usize;
            }
            let what = *b.get(at)?;
            at += 1;
            match what {
                0 => drop(number(&mut at)?),
                2 => {
                    number(&mut at)?;
                    return Some(number(&mut at)? as u32);
                }
                3 => at += 2,
                _ => return None,
            }
        }
        return None;
    }
}

fn fault(status: u16, why: impl std::fmt::Display) -> Reply {
    Reply::json(status, &json!({"error": why.to_string()}))
}

fn of_io(e: &std::io::Error) -> Reply {
    use std::io::ErrorKind::*;
    let status = match e.kind() {
        NotFound => 404,
        PermissionDenied => 403,
        AlreadyExists => 409,
        DirectoryNotEmpty => 412,
        _ => 500,
    };
    fault(status, e)
}

impl Server {
    fn talk(&self, c: TcpStream) {
        let Ok(mut from) = c.try_clone().map(std::io::BufReader::new) else { return };
        let mut to = c;
        // (one after another on the same connection)
        while let Some(mut r) = Request::read(&mut from) {
            let reply = if r.path == "/web/events" && self.door.lets(&r) { return self.events(&r, to) } else { self.answer(&mut r) };
            // (what was sent and not read would be taken for the next request)
            let whole = r.done();
            if self.says {
                println!("{} {} {}", reply.status, r.method, r.path);
            }
            if reply.write(&r, &mut to, whole).is_err() || !whole || r.closes() {
                return;
            }
        }
    }

    fn answer(&self, r: &mut Request) -> Reply {
        if let Some(rest) = r.path.strip_prefix("/web/").map(str::to_owned) {
            if !r.of_this_site() {
                return fault(403, "a page of another site");
            }
            if rest == "enter" && r.method == "POST" {
                return self.enter(r);
            }
            if !self.door.lets(r) {
                return fault(401, "not let in");
            }
            return self.work(&rest, r);
        }
        if r.method != "GET" && r.method != "HEAD" {
            return fault(405, "GET");
        }
        self.page(r)
    }

    /// The page's own files.
    fn page(&self, r: &Request) -> Reply {
        let name = http::unescaped(r.path.trim_start_matches('/'));
        let name = if name.is_empty() { "index.html".to_owned() } else { name };
        if name.split('/').any(|p| p.is_empty() || p.starts_with('.')) || name.contains('\\') {
            return fault(404, "not there");
        }
        // (asked for by the build: it never changes)
        let lasts = r.arg("v").is_some_and(|v| v == self.build);
        Reply::file(&self.page.join(&name), r, if lasts { "public, max-age=31536000, immutable" } else { "no-cache" })
    }

    /// A page wants in.
    fn enter(&self, r: &mut Request) -> Reply {
        let Ok(body) = r.body(64 << 10) else { return fault(400, "no body") };
        let asked: Value = serde_json::from_slice(&body).unwrap_or_default();
        let cookie = match self.door.enter(r, asked["key"].as_str().unwrap_or("")) {
            Ok(c) => c,
            Err(why) => return fault(403, why),
        };
        let session = self.hub.enter();
        let hello = json!({"session": session, "data": self.data, "temp": self.temp, "instance": self.host.instance, "build": self.build, "size": self.size, "pages": self.pages, "fonts": self.fonts[0], "later": self.fonts[1]});
        let reply = Reply::json(200, &hello);
        match cookie {
            Some(c) => reply.header("set-cookie", c),
            None => reply,
        }
    }

    /// The place on the disk a request names, if it is one of Korat's.
    fn place(&self, r: &Request, arg: &str) -> Result<PathBuf, Reply> {
        let path = r.arg(arg).ok_or_else(|| fault(400, format!("no {arg}")))?;
        let mut plain = PathBuf::new();
        for part in Path::new(&path).components() {
            match part {
                std::path::Component::ParentDir => drop(plain.pop()),
                std::path::Component::CurDir => {}
                p => plain.push(p),
            }
        }
        if plain.starts_with(&self.data) && plain != self.data && !door::is_its(&self.data, &plain) { Ok(plain) } else { Err(fault(403, "not one of Korat's files")) }
    }

    fn work(&self, what: &str, r: &mut Request) -> Reply {
        let number = |k: &str| r.arg(k).and_then(|v| v.parse::<u64>().ok());
        let done = |e: Result<(), String>| e.map_or_else(|e| fault(400, e), |()| Reply::json(200, &json!({})));
        match (r.method.as_str(), what) {
            ("GET", "tree") => Reply::text(200, "text/plain; charset=utf-8", self.hub.watch.lock().unwrap_or_else(|p| p.into_inner()).all()),
            ("GET" | "HEAD", "file") => match self.place(r, "path") {
                Ok(path) => {
                    let lasts = r.arg("v").is_some();
                    let reply = Reply::file(&path, r, if lasts { "private, max-age=31536000, immutable" } else { "no-cache" });
                    let kind = http::kind_of(&path);
                    let reply = match kind.split('/').next() {
                        // (the browser's own reader, which such a policy would stop)
                        _ if kind == "application/pdf" => reply,
                        // (what plays asks for itself again, and from a sandbox that would come without the cookie)
                        Some("image" | "video" | "audio") if !kind.contains("svg") => reply.header("content-security-policy", format!("default-src 'none'; {SHOWN}")),
                        // (what is in it is somebody's: it does nothing here)
                        _ => reply.header("content-security-policy", format!("sandbox; default-src 'none'; {SHOWN}")),
                    };
                    match r.arg("name") {
                        Some(name) => reply.header("content-disposition", format!("attachment; filename*=UTF-8''{}", http::escaped(&name))),
                        None => reply,
                    }
                }
                Err(e) => e,
            },
            ("PUT", "file") => match self.place(r, "path") {
                Ok(path) => {
                    let new = r.arg("new").is_some();
                    let reply = write(&path, r, new);
                    self.host.written(&path);
                    reply
                }
                Err(e) => e,
            },
            ("PUT", "upload") => self.upload(r),
            ("POST", "do") => self.act(r),
            ("POST", "relay") => {
                // (a file of Korat's as what is sent)
                let file = match r.arg("path").map(|_| self.place(r, "path")) {
                    Some(Ok(p)) => match std::fs::read(&p) {
                        Ok(b) => Some(b),
                        Err(e) => return of_io(&e),
                    },
                    Some(Err(e)) => return e,
                    None => None,
                };
                relay(r, file)
            }
            ("POST", "run") => {
                let (Some(tab), force) = (number("tab"), number("force")) else { return fault(400, "no tab") };
                // (the nodes it is for, a comma between them; none: all)
                let targets: Vec<u64> = r.arg("target").map(|t| t.split(',').filter_map(|n| n.parse().ok()).collect()).unwrap_or_default();
                match r.body(256 << 20) {
                    Ok(b) => done(self.host.run(tab, b, targets, force)),
                    Err(e) => fault(400, e),
                }
            }
            ("POST", "stop") => done(self.host.stop(number("tab").unwrap_or(0))),
            ("POST", "clear") => done(self.host.clear(number("tab").unwrap_or(0))),
            ("POST", "withdraw") => done(self.host.withdraw(number("tab").unwrap_or(0), number("run").unwrap_or(0))),
            ("POST", "forget") => done(self.host.forget(number("tab").unwrap_or(0))),
            ("POST", "connect") => done(self.host.connect()),
            ("GET", "glance") => match self.place(r, "path") {
                Ok(path) => self.glance(&path, number("side").unwrap_or(512).clamp(16, 4096) as u32),
                Err(e) => e,
            },
            ("POST", "decode") => {
                let Ok(b) = r.body(512 << 20) else { return fault(400, "no picture") };
                match crate::decode::decode(&b) {
                    Ok(img) => Reply::text(200, "image/png", crate::imgops::png_rgba(img.width(), img.height(), img.as_raw())),
                    Err(e) => fault(415, e),
                }
            }
            _ => fault(404, "not there"),
        }
    }

    /// A file from the user's own computer, put where the app takes it in from.
    fn upload(&self, r: &mut Request) -> Reply {
        let name = r.arg("name").unwrap_or_default();
        let name = name.rsplit(['/', '\\']).next().unwrap_or("").trim().trim_start_matches('.').chars().filter(|c| !c.is_control()).collect::<String>();
        let name = if name.is_empty() { "file".to_owned() } else { name };
        let dir = self.temp.join("uploads").join(format!("{:x}", fastrand::u64(..)));
        if let Err(e) = std::fs::create_dir_all(&dir) {
            return of_io(&e);
        }
        let path = dir.join(&name);
        let reply = write(&path, r, true);
        if reply.status != 200 {
            let _ = std::fs::remove_dir_all(&dir);
            return reply;
        }
        Reply::json(200, &json!({"path": path, "line": watch::line_of(&path).unwrap_or_default()}))
    }

    fn act(&self, r: &Request) -> Reply {
        let path = match self.place(r, "path") {
            Ok(p) => p,
            Err(e) => return e,
        };
        let to = || self.place(r, "to");
        let went = match r.arg("what").as_deref() {
            Some("mkdir") => std::fs::create_dir(&path),
            Some("rmdir") => std::fs::remove_dir(&path),
            Some("unlink") => std::fs::remove_file(&path),
            Some(what @ ("rename" | "copy")) => {
                let to = match to() {
                    Ok(p) => p,
                    Err(e) => return e,
                };
                if what == "copy" {
                    // (whole at once, for whoever looks meanwhile)
                    let part = to.with_file_name(format!(".korat-{:x}.part", fastrand::u64(..)));
                    let went = std::fs::copy(&path, &part).and_then(|_| std::fs::rename(&part, &to));
                    if went.is_err() {
                        let _ = std::fs::remove_file(&part);
                    }
                    went
                } else {
                    let went = std::fs::rename(&path, &to);
                    self.host.written(&to);
                    went
                }
            }
            _ => return fault(400, "no such thing to do"),
        };
        match went {
            Ok(()) => {
                let at = r.arg("to").filter(|t| !t.is_empty()).map_or(path, PathBuf::from);
                stamped(Reply::json(200, &json!({})), &at)
            }
            Err(e) => of_io(&e),
        }
    }

    /// A small picture of a file, as the desktop app draws it.
    fn glance(&self, path: &Path, side: u32) -> Reply {
        let Ok(meta) = std::fs::metadata(path) else { return fault(404, "not there") };
        let key = format!("{}|{:?}|{side}", path.display(), meta.modified().ok());
        let known = || self.small.lock().unwrap_or_else(|p| p.into_inner()).iter().find(|(k, _)| *k == key).map(|(_, b)| b.clone());
        if let Some(b) = known() {
            return b.reply();
        }
        let ty = crate::outputs::played(path).or_else(|| crate::outputs::kind_of_file(path));
        let (img, facts, sheet) = match ty {
            Some(ty) => match crate::look::small(ty, path, side) {
                crate::look::Small { img: Some(img), facts, sheet, .. } => (img, facts, sheet),
                _ => return fault(415, "no picture of it"),
            },
            None => match crate::decode::load(path) {
                Ok(img) => (img, String::new(), true),
                Err(e) => return fault(415, e),
            },
        };
        let (w, h) = img.dimensions();
        let k = (side as f32 / w.max(h).max(1) as f32).min(1.0);
        let (tw, th) = (((w as f32 * k).round() as u32).max(1), ((h as f32 * k).round() as u32).max(1));
        let mut px = img.into_raw();
        if (tw, th) != (w, h) {
            crate::resample::premultiply(&mut px);
            px = crate::resample::resize(&px, w, h, tw, th);
            crate::resample::unpremultiply(&mut px);
        }
        let png = Arc::new(Small { png: crate::imgops::png_rgba(tw, th, &px), facts, sheet });
        let mut small = self.small.lock().unwrap_or_else(|p| p.into_inner());
        small.push_back((key, png.clone()));
        while small.iter().map(|s| s.1.png.len()).sum::<usize>() > 64 << 20 {
            small.pop_front();
        }
        png.reply()
    }

    /// What happens here, for as long as the page listens.
    fn events(&self, r: &Request, mut to: TcpStream) {
        let session = r.arg("session").and_then(|s| s.parse().ok()).unwrap_or(0);
        let mut last: u64 = r.header("last-event-id").and_then(|v| v.parse().ok()).unwrap_or(0);
        let head = "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncache-control: no-store\r\nx-accel-buffering: no\r\nconnection: close\r\ncross-origin-resource-policy: same-origin\r\n\r\nretry: 1000\ndata: {\"hello\":1}\n\n";
        if to.write_all(head.as_bytes()).is_err() {
            return;
        }
        loop {
            let out = match self.hub.after(session, last) {
                After::Moved => "data: {\"moved\":1}\n\n".to_owned(),
                After::Stranger => "data: {\"stranger\":1}\n\n".to_owned(),
                After::Words(words, lost) => {
                    let mut out = String::new();
                    if lost {
                        out += &format!("data: {}\n\n", json!({"tree": self.hub.watch.lock().unwrap_or_else(|p| p.into_inner()).all()}));
                    }
                    if words.is_empty() {
                        out += ": \n\n";
                    }
                    for (n, w) in words {
                        out += &format!("id: {n}\ndata: {w}\n\n");
                        last = n;
                    }
                    if to.write_all(out.as_bytes()).and_then(|()| to.flush()).is_err() {
                        return;
                    }
                    continue;
                }
            };
            let _ = to.write_all(out.as_bytes());
            return;
        }
    }
}

/// How large a file is and when it was written, on an answer about it.
fn stamped(reply: Reply, path: &Path) -> Reply {
    match std::fs::metadata(path) {
        Ok(m) => reply.header("x-size", m.len().to_string()).header("x-time", watch::time_of(&m).to_string()),
        Err(_) => reply,
    }
}

/// Writes what a request brings to `path`: beside it first, there in one step.
fn write(path: &Path, r: &mut Request, new: bool) -> Reply {
    let secret = path.file_name().is_some_and(|n| n == crate::api::keys::KEYS);
    let part = path.with_file_name(format!(".korat-{:x}.part", fastrand::u64(..)));
    let bring = |r: &mut Request| -> std::io::Result<()> {
        let mut how = std::fs::OpenOptions::new();
        how.write(true).create_new(true);
        #[cfg(unix)]
        if secret {
            std::os::unix::fs::OpenOptionsExt::mode(&mut how, 0o600);
        }
        #[cfg(not(unix))]
        let _ = secret;
        let mut f = how.open(&part)?;
        let want = r.length();
        let got = std::io::copy(&mut r.reader(), &mut f)?;
        if want.is_some_and(|w| w != got) {
            return Err(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "it did not all arrive"));
        }
        drop(f);
        if new {
            // (never over another: a link is not made where there is one)
            std::fs::hard_link(&part, path).or_else(|e| if e.kind() == std::io::ErrorKind::AlreadyExists || path.exists() { Err(std::io::ErrorKind::AlreadyExists.into()) } else { std::fs::rename(&part, path) })?;
            let _ = std::fs::remove_file(&part);
            Ok(())
        } else {
            std::fs::rename(&part, path)
        }
    };
    match bring(r) {
        Ok(()) => stamped(Reply::json(200, &json!({})), path),
        Err(e) => {
            let _ = std::fs::remove_file(&part);
            of_io(&e)
        }
    }
}

/// Asks another address for the page: the request as its HTTP client wrote it, the answer as that reads one (`web::relay`).
fn relay(r: &mut Request, file: Option<Vec<u8>>) -> Reply {
    let site = r.header("x-site").unwrap_or("").to_owned();
    let most = r.header("x-most").and_then(|v| v.parse().ok()).filter(|ms| *ms > 0).unwrap_or(3_600_000);
    let Ok(raw) = r.body(1 << 30) else { return fault(400, "no request") };
    let Some(end) = raw.windows(4).position(|w| w == b"\r\n\r\n") else { return fault(400, "no request") };
    let head = String::from_utf8_lossy(&raw[..end]).into_owned();
    let mut lines = head.split("\r\n");
    let mut first = lines.next().unwrap_or("").split(' ');
    let (method, path) = (first.next().unwrap_or("GET").to_owned(), first.next().unwrap_or("/").to_owned());
    let mut ask = ureq::http::Request::builder().method(method.as_str()).uri(format!("{site}{path}"));
    let mut chunked = false;
    for (k, v) in lines.filter_map(|l| l.split_once(':')) {
        match k.trim().to_ascii_lowercase().as_str() {
            "transfer-encoding" => chunked = v.to_ascii_lowercase().contains("chunked"),
            "host" | "connection" | "content-length" | "accept-encoding" => {}
            k => ask = ask.header(k, v.trim()),
        }
    }
    let body = if let Some(b) = file { b } else if chunked { http::unchunked(&raw[end + 4..]) } else { raw[end + 4..].to_vec() };
    let agent = net::agent_to(Duration::from_millis(most));
    let sent = if body.is_empty() && matches!(method.as_str(), "GET" | "HEAD" | "DELETE" | "OPTIONS") {
        ask.body(()).map_err(|e| e.to_string()).map(|q| agent.run(q))
    } else {
        ask.body(body).map_err(|e| e.to_string()).map(|q| agent.run(q))
    };
    let mut got = match sent {
        Ok(Ok(got)) => got,
        Ok(Err(e)) => {
            let kind = match &e {
                ureq::Error::Io(e) if e.kind() == std::io::ErrorKind::ConnectionRefused => "refused",
                ureq::Error::Timeout(_) => "timeout",
                ureq::Error::HostNotFound => "host",
                ureq::Error::ConnectionFailed => "connect",
                _ => "other",
            };
            return Reply::text(502, "text/plain; charset=utf-8", e.to_string()).header("x-kind", kind.into());
        }
        Err(e) => return fault(400, e),
    };
    let status = got.status();
    let mut out = format!("HTTP/1.1 {} {}\r\n", status.as_u16(), status.canonical_reason().unwrap_or(""));
    for (k, v) in got.headers() {
        if !matches!(k.as_str(), "transfer-encoding" | "content-length" | "connection" | "keep-alive")
            && let Ok(v) = v.to_str()
        {
            out += &format!("{k}: {v}\r\n");
        }
    }
    let mut body = Vec::new();
    if let Err(e) = got.body_mut().with_config().limit(4 << 30).reader().read_to_end(&mut body) {
        return Reply::text(502, "text/plain; charset=utf-8", e.to_string()).header("x-kind", "other".into());
    }
    out += &format!("content-length: {}\r\nconnection: close\r\n\r\n", body.len());
    let mut all = out.into_bytes();
    all.append(&mut body);
    Reply::text(200, "application/octet-stream", all)
}
