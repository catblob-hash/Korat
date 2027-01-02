//! The disk of a page: the folder Korat keeps its things in on the machine `korat-web` runs on, under the same paths as there.
//!
//! What Rust's own `std::fs` asks of a WASI system is answered here (the page's `wasi.js` hands each call on), so everything in the app
//! that reads, writes, lists or moves files does so without knowing where they are. What is there (names, sizes, times) is known from
//! the start and kept up by the server (`changed`), so looking costs nothing; a file's bytes are fetched when they are read, and written
//! when it is closed. All of it waits for the network where a disk would be waited for.
//!
//! Besides, `/fonts` holds what came with the page.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use super::wire;
use crate::graph::Ty;

/// WASI's words for what went wrong.
mod err {
    pub const OK: i32 = 0;
    pub const ACCES: i32 = 2;
    pub const BADF: i32 = 8;
    pub const EXIST: i32 = 20;
    pub const INVAL: i32 = 28;
    pub const IO: i32 = 29;
    pub const ISDIR: i32 = 31;
    pub const NOENT: i32 = 44;
    pub const NOTDIR: i32 = 54;
    pub const NOTEMPTY: i32 = 55;
    pub const NOTSUP: i32 = 58;
}

/// What the server says of a request that went wrong, as WASI does.
fn wrong(status: u32) -> i32 {
    match status {
        404 => err::NOENT,
        403 => err::ACCES,
        409 => err::EXIST,
        412 => err::NOTEMPTY,
        _ => err::IO,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Meta {
    dir: bool,
    size: u64,
    /// In nanoseconds since 1970.
    time: u64,
    /// What it is, where its name does not say and the server did.
    kind: Option<Ty>,
}

impl Meta {
    const FOLDER: Meta = Meta { dir: true, size: 0, time: 0, kind: None };

    fn file(size: u64, time: u64) -> Self {
        Self { dir: false, size, time, kind: None }
    }
}

/// A file is read whole up to this size, a larger one in pieces of it.
const PIECE: u64 = 4 << 20;
/// Small files stay for a while: they are read again and again.
const SMALL: u64 = 1 << 20;
const KEPT: usize = 48 << 20;

#[derive(Default)]
struct Disk {
    /// What is in each folder, by its path (no slash at its end).
    folders: HashMap<String, BTreeMap<String, Meta>>,
    /// Files that are only here.
    held: HashMap<String, Arc<Vec<u8>>>,
    /// Small files as they were last read or written, the oldest first, and how much that is.
    kept: VecDeque<(String, Meta, Arc<Vec<u8>>)>,
    weight: usize,
    open: HashMap<i32, Open>,
    next: i32,
}

struct Open {
    path: String,
    kind: Kind,
}

enum Kind {
    Folder,
    Read { meta: Meta, at: u64, pieces: Vec<(u64, Arc<Vec<u8>>)> },
    /// Being written: it goes to the server when it is closed.
    Write { bytes: Vec<u8>, at: u64, end: bool, new: bool, dirty: bool },
}

fn disk() -> MutexGuard<'static, Disk> {
    static DISK: OnceLock<Mutex<Disk>> = OnceLock::new();
    DISK.get_or_init(|| Mutex::new(Disk { next: 8, ..Disk::default() })).lock().unwrap_or_else(|p| p.into_inner())
}

/// (the folder it is in, its name)
fn split(path: &str) -> (&str, &str) {
    path.rsplit_once('/').unwrap_or(("", path))
}

/// `/a/./b/../c/` as `/a/c`.
fn plain(path: &str) -> String {
    let mut parts: Vec<&str> = Vec::new();
    for p in path.split('/') {
        match p {
            "" | "." => {}
            ".." => drop(parts.pop()),
            p => parts.push(p),
        }
    }
    parts.iter().fold(String::new(), |s, p| s + "/" + p)
}

impl Disk {
    fn meta(&self, path: &str) -> Option<Meta> {
        if path.is_empty() {
            return Some(Meta::FOLDER);
        }
        let (dir, name) = split(path);
        self.folders.get(dir)?.get(name).copied()
    }

    fn put(&mut self, path: &str, meta: Meta) {
        let (dir, name) = split(path);
        if !dir.is_empty() && self.meta(dir).is_none() {
            self.put(dir, Meta { time: meta.time, ..Meta::FOLDER });
        }
        self.folders.entry(dir.to_owned()).or_default().insert(name.to_owned(), meta);
        if meta.dir {
            self.folders.entry(path.to_owned()).or_default();
        }
    }

    fn take_out(&mut self, path: &str) {
        let (dir, name) = split(path);
        if let Some(f) = self.folders.get_mut(dir) {
            f.remove(name);
        }
        let inside = format!("{path}/");
        self.folders.retain(|p, _| p != path && !p.starts_with(&inside));
        self.forget(path);
    }

    fn forget(&mut self, path: &str) {
        let weight = &mut self.weight;
        self.kept.retain(|(p, _, b)| {
            let stays = p != path;
            if !stays {
                *weight -= b.len();
            }
            stays
        });
    }

    fn keep(&mut self, path: &str, meta: Meta, bytes: Arc<Vec<u8>>) {
        self.forget(path);
        if bytes.len() as u64 > SMALL {
            return;
        }
        self.weight += bytes.len();
        self.kept.push_back((path.to_owned(), meta, bytes));
        while self.weight > KEPT {
            let Some((_, _, gone)) = self.kept.pop_front() else { break };
            self.weight -= gone.len();
        }
    }

    /// The bytes that are here already, if they are those of the file as it is now.
    fn here(&self, path: &str, meta: Meta) -> Option<Arc<Vec<u8>>> {
        self.held.get(path).cloned().or_else(|| self.kept.iter().rev().find(|(p, m, _)| p == path && *m == meta).map(|(_, _, b)| b.clone()))
    }

    fn moved(&mut self, from: &str, to: &str) {
        let Some(meta) = self.meta(from) else { return };
        if meta.dir {
            let inside = format!("{from}/");
            let all: Vec<String> = self.folders.keys().filter(|p| *p == from || p.starts_with(&inside)).cloned().collect();
            let taken: Vec<(String, BTreeMap<String, Meta>)> = all.into_iter().filter_map(|p| Some((format!("{to}{}", &p[from.len()..]), self.folders.remove(&p)?))).collect();
            self.take_out(from);
            self.put(to, meta);
            self.folders.extend(taken);
        } else {
            let bytes = self.here(from, meta);
            self.take_out(from);
            self.put(to, meta);
            match bytes {
                Some(b) => self.keep(to, meta, b),
                None => self.forget(to),
            }
        }
    }

    fn opened(&mut self, path: String, kind: Kind) -> i32 {
        let fd = self.next;
        self.next += 1;
        self.open.insert(fd, Open { path, kind });
        fd
    }
}

// ---------------------------------------------------------------- what the server says

/// A line of a listing: `d<time> <path>` a folder, `f<time> <size> <path>` a file, `- <path>` gone.
fn line(d: &mut Disk, l: &str) {
    let Some((head, rest)) = l.split_once(' ') else { return };
    if head == "-" {
        // (one being written here is not gone)
        return d.take_out(rest);
    }
    let Some(time) = head.get(1..).and_then(|t| t.parse().ok()) else { return };
    if head.starts_with('d') {
        d.put(rest, Meta { time, ..Meta::FOLDER });
    } else if let Some((size, path)) = rest.split_once(' ') {
        let (size, kind) = size.split_once('/').unwrap_or((size, ""));
        d.put(path, Meta { kind: Ty::of_key(kind), ..Meta::file(size.parse().unwrap_or(0), time) });
    }
}

/// All there is, at the start or after the connection was gone.
pub fn all(listing: &str) {
    let mut d = disk();
    let fonts = d.folders.remove("/fonts");
    d.folders.clear();
    listing.lines().for_each(|l| line(&mut d, l));
    if let Some(f) = fonts {
        d.put("/fonts", Meta::FOLDER);
        d.folders.insert("/fonts".into(), f);
    }
}

/// What changed there.
pub fn changed(lines: &str) {
    let mut d = disk();
    lines.lines().for_each(|l| line(&mut d, l));
}

/// A folder that is only here.
pub fn room(path: &str) {
    disk().put(path, Meta { time: super::now_ns(), ..Meta::FOLDER });
}

/// What the server said a file is.
pub fn kind(path: &std::path::Path) -> Option<Ty> {
    disk().meta(&plain(&path.to_string_lossy()))?.kind
}

/// A file that came with the page.
pub fn hold(path: &str, bytes: Vec<u8>) {
    let mut d = disk();
    d.put(path, Meta::file(bytes.len() as u64, 0));
    d.held.insert(path.to_owned(), Arc::new(bytes));
}

// ---------------------------------------------------------------- asking the server

fn at(path: &str) -> String {
    format!("/web/file?path={}", wire::escaped(path))
}

/// The same as it was at a time: that never changes, so the browser may keep it.
fn then(path: &str, meta: Meta) -> String {
    format!("{}&v={}", at(path), meta.time)
}

/// The size and the time the server says a file has now.
fn told(head: &str, size: u64) -> Meta {
    Meta::file(wire::header(head, "x-size").and_then(|v| v.parse().ok()).unwrap_or(size), wire::header(head, "x-time").and_then(|v| v.parse().ok()).unwrap_or(0))
}

fn fetch(path: &str, meta: Meta, from: u64) -> Result<Arc<Vec<u8>>, i32> {
    if meta.size == 0 {
        return Ok(Arc::default());
    }
    let whole = meta.size <= PIECE;
    let range = format!("range: bytes={from}-{}", (from + PIECE).min(meta.size) - 1);
    let r = wire::ask("GET", &then(path, meta), if whole { "" } else { &range }, &[]);
    if !(200..300).contains(&r.status) {
        return Err(wrong(r.status));
    }
    let bytes = Arc::new(r.body);
    if whole {
        disk().keep(path, meta, bytes.clone());
    }
    Ok(bytes)
}

/// Sends a file. `new`: it must not be there yet.
fn send(path: &str, bytes: &[u8], new: bool) -> Result<Meta, i32> {
    let r = wire::ask("PUT", &(at(path) + if new { "&new=1" } else { "" }), "", bytes);
    if (200..300).contains(&r.status) { Ok(told(&r.head, bytes.len() as u64)) } else { Err(wrong(r.status)) }
}

fn act(what: &str, path: &str, to: &str) -> i32 {
    let r = wire::ask("POST", &format!("/web/do?what={what}&path={}&to={}", wire::escaped(path), wire::escaped(to)), "", &[]);
    if (200..300).contains(&r.status) { err::OK } else { wrong(r.status) }
}

/// Copies a file where it is, its bytes staying on the server.
pub fn copy(from: &std::path::Path, to: &std::path::Path) -> std::io::Result<u64> {
    let (from, to) = (plain(&from.to_string_lossy()), plain(&to.to_string_lossy()));
    let r = wire::ask("POST", &format!("/web/do?what=copy&path={}&to={}", wire::escaped(&from), wire::escaped(&to)), "", &[]);
    if !(200..300).contains(&r.status) {
        return Err(std::io::Error::other(String::from_utf8_lossy(&r.body).into_owned()));
    }
    let meta = told(&r.head, 0);
    let mut d = disk();
    d.forget(&to);
    d.put(&to, meta);
    Ok(meta.size)
}

/// Writes what is open for writing to the server.
fn flush(fd: i32) -> i32 {
    let (path, bytes, was_new) = {
        let mut d = disk();
        let Some(o) = d.open.get_mut(&fd) else { return err::BADF };
        let path = o.path.clone();
        match &mut o.kind {
            Kind::Write { bytes, dirty, new, .. } if *dirty => {
                *dirty = false;
                (path, bytes.clone(), std::mem::take(new))
            }
            _ => return err::OK,
        }
    };
    if super::downloads(&path, &bytes) {
        disk().take_out(&path);
        return err::OK;
    }
    match send(&path, &bytes, false) {
        Ok(meta) => {
            let mut d = disk();
            d.put(&path, meta);
            d.keep(&path, meta, Arc::new(bytes));
            err::OK
        }
        Err(e) => {
            if was_new {
                disk().take_out(&path);
            }
            super::lost(&path);
            e
        }
    }
}

// ---------------------------------------------------------------- WASI's calls

/// The path of a call. (Everything is asked from the root: the one folder there is to start from.)
unsafe fn path_of(fd: i32, ptr: *const u8, len: usize) -> Option<String> {
    // SAFETY: the caller's string
    let p = std::str::from_utf8(unsafe { std::slice::from_raw_parts(ptr, len) }).ok()?;
    let from = if fd == 3 { String::new() } else { disk().open.get(&fd)?.path.clone() };
    Some(plain(&format!("{from}/{p}")))
}

unsafe fn write_stat(to: *mut u8, meta: Meta, path: &str) {
    let ino = path.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3));
    let mut s = [0u8; 64];
    s[0] = 1;
    s[8..16].copy_from_slice(&ino.to_le_bytes());
    s[16] = if meta.dir { 3 } else { 4 };
    s[24] = 1;
    s[32..40].copy_from_slice(&meta.size.to_le_bytes());
    for at in [40, 48, 56] {
        s[at..at + 8].copy_from_slice(&meta.time.to_le_bytes());
    }
    // SAFETY: 64 bytes of the caller's
    unsafe { to.copy_from_nonoverlapping(s.as_ptr(), 64) };
}

const CREATE: u32 = 1;
const DIRECTORY: u32 = 2;
const EXCLUSIVE: u32 = 4;
const TRUNCATE: u32 = 8;
const MAY_READ: u64 = 1 << 1;
const MAY_WRITE: u64 = 1 << 6;
const APPEND: u32 = 1;

/// # Safety
/// As WASI's `path_open`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fs_path_open(dir: i32, _: u32, path: *const u8, len: usize, how: u32, rights: u64, _: u64, flags: u32, to: *mut i32) -> i32 {
    // SAFETY: the caller's string, and its number
    let (Some(path), out) = (unsafe { path_of(dir, path, len) }, to) else { return err::INVAL };
    let give = |d: &mut Disk, path: String, kind: Kind| {
        let fd = d.opened(path, kind);
        unsafe { *out = fd };
        err::OK
    };
    let mut d = disk();
    let there = d.meta(&path);
    if let Some(m) = there
        && m.dir
    {
        if how & EXCLUSIVE != 0 {
            return err::EXIST;
        }
        return if rights & MAY_WRITE != 0 && how & DIRECTORY == 0 && how & (CREATE | TRUNCATE) != 0 { err::ISDIR } else { give(&mut d, path, Kind::Folder) };
    }
    if how & DIRECTORY != 0 {
        return if there.is_some() { err::NOTDIR } else { err::NOENT };
    }
    if rights & MAY_WRITE == 0 {
        return match there {
            Some(meta) => give(&mut d, path, Kind::Read { meta, at: 0, pieces: Vec::new() }),
            None => err::NOENT,
        };
    }
    if there.is_none() && how & CREATE == 0 {
        return err::NOENT;
    }
    if there.is_some() && how & EXCLUSIVE != 0 {
        return err::EXIST;
    }
    if !d.meta(split(&path).0).is_some_and(|m| m.dir) {
        return err::NOENT;
    }
    if d.held.contains_key(&path) {
        return err::ACCES;
    }
    drop(d);
    if how & EXCLUSIVE != 0 {
        // (there for everybody from now on, and nobody else's)
        return match send(&path, &[], true) {
            Ok(meta) => {
                let mut d = disk();
                d.put(&path, meta);
                give(&mut d, path, Kind::Write { bytes: Vec::new(), at: 0, end: flags & APPEND != 0, new: false, dirty: false })
            }
            Err(e) => e,
        };
    }
    // (what is in it already, where it stays)
    let bytes = match there.filter(|_| how & TRUNCATE == 0) {
        Some(meta) => match whole(&path, meta) {
            Ok(b) => b.to_vec(),
            Err(e) => return e,
        },
        None => Vec::new(),
    };
    let mut d = disk();
    if there.is_none() {
        d.put(&path, Meta::file(0, super::now_ns()));
    }
    let dirty = there.is_none() || how & TRUNCATE != 0;
    let _ = rights & MAY_READ;
    give(&mut d, path, Kind::Write { bytes, at: 0, end: flags & APPEND != 0, new: there.is_none(), dirty })
}

/// A file's bytes.
fn whole(path: &str, meta: Meta) -> Result<Arc<Vec<u8>>, i32> {
    if let Some(b) = disk().here(path, meta) {
        return Ok(b);
    }
    if meta.size <= PIECE {
        return fetch(path, meta, 0);
    }
    let r = wire::ask("GET", &then(path, meta), "", &[]);
    if (200..300).contains(&r.status) { Ok(Arc::new(r.body)) } else { Err(wrong(r.status)) }
}

/// Reads from `from` into `to`; how much that was.
fn read_at(fd: i32, from: u64, to: &mut [u8]) -> Result<usize, i32> {
    let mut done = 0;
    while done < to.len() {
        let (path, meta, piece) = {
            let d = disk();
            let o = d.open.get(&fd).ok_or(err::BADF)?;
            match &o.kind {
                Kind::Folder => return Err(err::ISDIR),
                Kind::Write { bytes, .. } => {
                    let left = bytes.get((from as usize).min(bytes.len())..).unwrap_or_default();
                    let n = left.len().min(to.len());
                    to[..n].copy_from_slice(&left[..n]);
                    return Ok(n);
                }
                Kind::Read { meta, pieces, .. } => {
                    let now = from + done as u64;
                    if now >= meta.size {
                        break;
                    }
                    let start = now / PIECE * PIECE;
                    let have = pieces.iter().find(|p| p.0 == start).map(|p| p.1.clone());
                    (o.path.clone(), *meta, have.or_else(|| d.here(&o.path, *meta).filter(|_| meta.size <= PIECE || d.held.contains_key(&o.path))).ok_or(start))
                }
            }
        };
        let start = (from + done as u64) / PIECE * PIECE;
        let held = matches!(&piece, Ok(b) if b.len() as u64 == meta.size);
        let bytes = match piece {
            Ok(b) => b,
            Err(start) => {
                let b = fetch(&path, meta, start)?;
                let mut d = disk();
                if let Some(Open { kind: Kind::Read { pieces, .. }, .. }) = d.open.get_mut(&fd) {
                    // (two of them: something that goes back and forth in it a little)
                    if pieces.len() > 1 {
                        pieces.remove(0);
                    }
                    pieces.push((start, b.clone()));
                }
                b
            }
        };
        let base = if held { 0 } else { start };
        let left = bytes.get((from + done as u64 - base) as usize..).unwrap_or_default();
        if left.is_empty() {
            // (shorter than it was said to be: another is in its place by now)
            break;
        }
        let n = left.len().min(to.len() - done);
        to[done..done + n].copy_from_slice(&left[..n]);
        done += n;
    }
    Ok(done)
}

/// # Safety
/// As WASI's `fd_pread`, of one piece of memory.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fs_read(fd: i32, to: *mut u8, len: usize, from: i64, read: *mut usize) -> i32 {
    let at = if from >= 0 {
        from as u64
    } else {
        match disk().open.get(&fd).map(|o| &o.kind) {
            Some(Kind::Read { at, .. } | Kind::Write { at, .. }) => *at,
            Some(Kind::Folder) => return err::ISDIR,
            None => return err::BADF,
        }
    };
    // SAFETY: the caller's memory
    match read_at(fd, at, unsafe { std::slice::from_raw_parts_mut(to, len) }) {
        Ok(n) => {
            if from < 0
                && let Some(Kind::Read { at, .. } | Kind::Write { at, .. }) = disk().open.get_mut(&fd).map(|o| &mut o.kind)
            {
                *at += n as u64;
            }
            unsafe { *read = n };
            err::OK
        }
        Err(e) => e,
    }
}

/// # Safety
/// As WASI's `fd_pwrite`, of one piece of memory.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fs_write(fd: i32, from: *const u8, len: usize, place: i64) -> i32 {
    // SAFETY: the caller's memory
    let new = unsafe { std::slice::from_raw_parts(from, len) };
    let mut d = disk();
    let Some(o) = d.open.get_mut(&fd) else { return err::BADF };
    let Kind::Write { bytes, at, end, dirty, .. } = &mut o.kind else { return err::BADF };
    let start = if place >= 0 { place as usize } else if *end { bytes.len() } else { *at as usize };
    if bytes.len() < start + len {
        bytes.resize(start + len, 0);
    }
    bytes[start..start + len].copy_from_slice(new);
    if place < 0 {
        *at = (start + len) as u64;
    }
    *dirty = true;
    err::OK
}

#[unsafe(no_mangle)]
pub extern "C" fn fs_close(fd: i32) -> i32 {
    let e = flush(fd);
    if disk().open.remove(&fd).is_none() { err::BADF } else { e }
}

#[unsafe(no_mangle)]
pub extern "C" fn fs_sync(fd: i32) -> i32 {
    flush(fd)
}

/// # Safety
/// As WASI's `fd_seek`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fs_seek(fd: i32, by: i64, whence: u32, to: *mut u64) -> i32 {
    let mut d = disk();
    let Some(o) = d.open.get_mut(&fd) else { return err::BADF };
    let (at, size) = match &mut o.kind {
        Kind::Read { at, meta, .. } => (at, meta.size),
        Kind::Write { at, bytes, .. } => (at, bytes.len() as u64),
        Kind::Folder => return err::ISDIR,
    };
    let base = match whence {
        0 => 0,
        1 => *at as i64,
        _ => size as i64,
    };
    let Ok(now) = u64::try_from(base + by) else { return err::INVAL };
    *at = now;
    // SAFETY: the caller's number
    unsafe { *to = now };
    err::OK
}

#[unsafe(no_mangle)]
pub extern "C" fn fs_resize(fd: i32, size: u64) -> i32 {
    let mut d = disk();
    let Some(Kind::Write { bytes, dirty, .. }) = d.open.get_mut(&fd).map(|o| &mut o.kind) else { return err::BADF };
    bytes.resize(size as usize, 0);
    *dirty = true;
    err::OK
}

/// What an open file is: 3 a folder, 4 a file, 0 nothing.
#[unsafe(no_mangle)]
pub extern "C" fn fs_kind(fd: i32) -> i32 {
    match disk().open.get(&fd).map(|o| &o.kind) {
        Some(Kind::Folder) => 3,
        Some(_) => 4,
        None => 0,
    }
}

/// # Safety
/// As WASI's `fd_filestat_get`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fs_fd_stat(fd: i32, to: *mut u8) -> i32 {
    let d = disk();
    let Some(o) = d.open.get(&fd) else { return err::BADF };
    let meta = match &o.kind {
        Kind::Folder => d.meta(&o.path).unwrap_or(Meta::FOLDER),
        Kind::Read { meta, .. } => *meta,
        Kind::Write { bytes, .. } => Meta::file(bytes.len() as u64, d.meta(&o.path).map_or(0, |m| m.time)),
    };
    // SAFETY: the caller's memory
    unsafe { write_stat(to, meta, &o.path) };
    err::OK
}

/// # Safety
/// As WASI's `path_filestat_get`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fs_path_stat(dir: i32, path: *const u8, len: usize, to: *mut u8) -> i32 {
    // SAFETY: the caller's string and memory
    let Some(path) = (unsafe { path_of(dir, path, len) }) else { return err::INVAL };
    match disk().meta(&path) {
        Some(m) => {
            unsafe { write_stat(to, m, &path) };
            err::OK
        }
        None => err::NOENT,
    }
}

/// # Safety
/// As WASI's `fd_readdir`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fs_read_dir(fd: i32, to: *mut u8, len: usize, cookie: u64, used: *mut usize) -> i32 {
    let d = disk();
    let Some(o) = d.open.get(&fd) else { return err::BADF };
    if !matches!(o.kind, Kind::Folder) {
        return err::NOTDIR;
    }
    let mut out: Vec<u8> = Vec::new();
    for (k, (name, meta)) in d.folders.get(&o.path).into_iter().flatten().enumerate().skip(cookie as usize) {
        if out.len() >= len {
            break;
        }
        out.extend((k as u64 + 1).to_le_bytes());
        out.extend((k as u64 + 1).to_le_bytes());
        out.extend((name.len() as u32).to_le_bytes());
        out.extend([if meta.dir { 3 } else { 4 }, 0, 0, 0]);
        out.extend(name.as_bytes());
    }
    // (full: there is more)
    out.truncate(len);
    // SAFETY: the caller's memory, as long as it says
    unsafe {
        to.copy_from_nonoverlapping(out.as_ptr(), out.len());
        *used = out.len();
    }
    err::OK
}

/// # Safety
/// The caller's string. `what`: 0 a folder made, 1 a folder gone, 2 a file gone.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fs_change(what: u32, dir: i32, path: *const u8, len: usize) -> i32 {
    // SAFETY: as said
    let Some(path) = (unsafe { path_of(dir, path, len) }) else { return err::INVAL };
    let there = disk().meta(&path);
    match (what, there) {
        (0, Some(_)) => return err::EXIST,
        (0, None) if !disk().meta(split(&path).0).is_some_and(|m| m.dir) => return err::NOENT,
        (0, None) => {}
        (_, None) => return err::NOENT,
        (1, Some(m)) if !m.dir => return err::NOTDIR,
        (1, Some(_)) if disk().folders.get(&path).is_some_and(|f| !f.is_empty()) => return err::NOTEMPTY,
        (2, Some(m)) if m.dir => return err::ISDIR,
        _ => {}
    }
    let e = act(["mkdir", "rmdir", "unlink"][what.min(2) as usize], &path, "");
    let mut d = disk();
    match (what, e) {
        // (made by somebody else meanwhile: it is there, which is what was asked)
        (0, err::OK | err::EXIST) => d.put(&path, Meta { time: super::now_ns(), ..Meta::FOLDER }),
        (_, err::OK | err::NOENT) => d.take_out(&path),
        _ => {}
    }
    e
}

/// # Safety
/// As WASI's `path_rename`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fs_rename(dir: i32, from: *const u8, from_len: usize, to_dir: i32, to: *const u8, to_len: usize) -> i32 {
    // SAFETY: the caller's strings
    let (Some(from), Some(to)) = (unsafe { path_of(dir, from, from_len) }, unsafe { path_of(to_dir, to, to_len) }) else { return err::INVAL };
    if disk().meta(&from).is_none() {
        return err::NOENT;
    }
    let e = act("rename", &from, &to);
    if e == err::OK {
        disk().moved(&from, &to);
    }
    e
}

/// Links are not made here.
#[unsafe(no_mangle)]
pub extern "C" fn fs_no() -> i32 {
    err::NOTSUP
}
