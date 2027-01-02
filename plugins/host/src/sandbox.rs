//! A plugin at work.
//!
//! Every call has an instance of its own, with memory nobody else has seen: nothing is left over from one to the next. An instance costs some
//! microseconds, so the calls of a list, and the bands of a picture, go over all cores. Data is copied once on its way in and once on its way out.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, Weak};
use std::time::Duration;

use serde_json::{Map, Value as Json, json};
use wasmtime::{Caller, Config, Engine, Extern, ExternType, Instance, InstancePre, Linker, Memory, Module, Store, TypedFunc, UpdateDeadline};

use crate::pure::{self, Band};
use crate::gpu::Gpu;
use crate::solid::cross;
use crate::{ABI, Ask, Audio, Call, Finds, Folder, Given, Net, Pixels, Place, Task, Value, Waiting, Works, bytes_of, pak};

/// What belongs to an instance on this side.
struct Host {
    /// the files it opened, and how long they are
    files: Vec<(Arc<pak::Reader>, u64)>,
    finds: Finds,
    stop: Arc<AtomicBool>,
    /// the graphics card, once it was asked for
    gpu: Option<Gpu>,
    net: Net,
    works: Works,
    /// which of a node's calls it is
    call: usize,
    /// how often it asked, and what came last
    asked: u32,
    answer: Vec<u8>,
    /// the numbers that came with the engine's last answer
    numbers: Vec<u8>,
    /// what the engine was sent and not yet asked for the answer of, by its number
    sent: BTreeMap<u64, Waiting>,
    last: u64,
    /// what went wrong on the card or in the network last
    wrong: String,
    /// what it had to make for itself, that could have been ready ([`Warm`])
    wants: Vec<String>,
}

/// Memory a plugin made ready: tables, dictionaries, whatever a call would begin with making. It is laid over that of a new instance before its call. The instance that made it was told the
/// names of what is wanted and had the folders, no inputs and no options: nothing of a call is in it.
#[derive(Default)]
struct Warm {
    has: Vec<String>,
    /// how large the memory is, in WebAssembly's pages
    pages: u64,
    /// where it differs from an instance that has done nothing
    parts: Vec<(usize, Vec<u8>)>,
    bytes: usize,
}
/// So much of it at most, and so many names: beyond that it begins anew with what was wanted last.
const WARM: usize = 256 << 20;
const NAMES: usize = 64;
/// So long may one take to be made.
const WARMING: Duration = Duration::from_secs(60);

/// The most requests of one call.
const REQUESTS: u32 = 256;
/// What a request's body can be.
const KINDS: [&str; 3] = ["application/json", "application/x-www-form-urlencoded", "text/plain; charset=utf-8"];

/// A request of a function's: to one of the addresses its definition names, and only `GET` to those of Korat's list.
fn request(h: &mut Host, url: &str, body: Option<(&'static str, &[u8])>) -> Result<i64, String> {
    let ask = h.net.ask.as_ref().ok_or("this function has no network: its definition names no address")?;
    let base = h.net.to.iter().find(|b| pure::beneath(b, url)).ok_or("this address is none of those the definition names")?;
    if body.is_some() && crate::sites::site(base) {
        return Err("a site of Korat's list is asked with GET".into());
    }
    h.asked += 1;
    if h.asked > REQUESTS {
        return Err(format!("more than {REQUESTS} requests"));
    }
    let a = ask(Ask { url, body, to: &h.net.to, stop: &h.stop })?;
    h.answer = a.body;
    Ok(i64::from(a.status) << 40 | h.answer.len() as i64)
}

/// What a function can ask the engine for, and the fields of it that are passed on. Everything else it says is left out.
const ENGINE: [(&str, &[&str]); 6] = [
    ("kernels", &[]),
    ("tensors", &["path", "meta"]),
    ("tensor_values", &["path", "names"]),
    ("tensor_rows", &["path", "tables"]),
    ("plan_model", &["key", "weights", "data", "about", "host", "rounding", "files", "matrices", "convs", "depthwise", "snakes", "books", "vectors", "tables", "precision"]),
    ("plan_run", &["key", "plan", "rounding", "as", "made"]),
];

/// So many requests are under way at most: each holds the numbers that went with it.
const UNDER_WAY: usize = 16;

/// A file as a request to the engine names it: `FILE`, or `FILE|SECOND` for a model in two files. Behind either there can be `#PREFIX`, the network of a package whose tensors' names begin so, or
/// `!NAME`, a file kept in it. Each file is one of the places there are; what stands behind it only says what of that file is meant, and is no way to another one. -> them, as the engine takes them
fn source(finds: &Finds, said: &Json) -> Result<(String, Option<String>), String> {
    let all = said.as_str().unwrap_or("");
    let file = |p: &str| Place::of(p).and_then(|p| finds.file.as_ref()?(p)).filter(|p| pak::is_file(p)).and_then(|p| p.to_str().map(str::to_owned));
    let one = |p: &str| {
        file(p).or_else(|| {
            let at = p.rfind(['#', '!'])?;
            let part = &p[at + 1..];
            // (a prefix ends with one of these)
            let named = pure::inside(part.strip_suffix(['/', '.']).unwrap_or(part));
            Some(format!("{}{}", file(&p[..at]).filter(|_| named)?, &p[at..]))
        }).ok_or_else(|| format!("{}: no such file", if p.is_empty() { "path" } else { p }))
    };
    // (no name of a place has this sign: `pure::inside`)
    match all.split_once('|') {
        None => Ok((one(all)?, None)),
        Some((a, b)) => Ok((one(a)?, Some(one(b)?))),
    }
}

/// A request to the engine: of the list, its files among the places there are.
fn work(h: &Host, what: &[u8], with: &[u8]) -> Result<Waiting, String> {
    if h.sent.len() >= UNDER_WAY {
        return Err(format!("{UNDER_WAY} requests to the engine are under way: wait for one first"));
    }
    let send = h.works.send.as_ref().ok_or("there is no engine here: a function that runs a model is one on the backend")?;
    let said: Json = serde_json::from_slice(what).map_err(|e| e.to_string())?;
    let (cmd, fields) = ENGINE.iter().find(|x| said["cmd"] == x.0).ok_or("the engine does no such thing for a plugin")?;
    let mut j = json!({"cmd": cmd});
    for f in *fields {
        if let Some(v) = said.get(*f) {
            j[*f] = v.clone();
        }
    }
    let put = |to: &mut Json, p: &Json| -> Result<(), String> {
        let (path, beside) = source(&h.finds, p)?;
        to["path"] = json!(path);
        if let Some(b) = beside {
            to["beside"] = json!(b);
        }
        Ok(())
    };
    if fields.contains(&"path") {
        put(&mut j, &said["path"])?;
    }
    if let Some(files) = said["files"].as_object() {
        let mut of = Map::new();
        for (k, f) in files {
            let loras = f["loras"].as_array().into_iter().flatten().map(|l| { let mut x = json!({"strength": l["strength"].as_f64().unwrap_or(1.0)}); put(&mut x, &l["path"])?; Ok(x) }).collect::<Result<Vec<_>, String>>()?;
            let mut x = json!({"loras": loras, "lora_prefixes": f["lora_prefixes"]});
            put(&mut x, &f["path"])?;
            of.insert(k.clone(), x);
        }
        j["files"] = Json::Object(of);
    }
    send(j, with.to_vec())
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

fn memory(c: &mut Caller<'_, Host>) -> Option<Memory> {
    if let Some(Extern::Memory(m)) = c.get_export("memory") { Some(m) } else { None }
}

/// Opens a file for a plugin, to be read: one of the places there are ([`Place`]), an ordinary file and nothing else.
fn open(h: &mut Host, path: &str) -> Option<u32> {
    let at = Place::of(path).and_then(|p| h.finds.file.as_ref()?(p))?;
    // (looked at first: to open a pipe is to wait for somebody)
    let f = Some(&at).filter(|p| pak::is_file(p)).and_then(|p| pak::open(p).ok())?;
    let size = f.len();
    if h.files.len() >= 256 {
        return None;
    }
    h.files.push((Arc::new(f), size));
    Some(h.files.len() as u32 - 1)
}

/// All a plugin can call. `open(path)` gives a file's number, or -1. `read(file, at, to, len)` puts up to `len` bytes of it into the plugin's memory:
/// how many, 0 at the file's end, -1 where there is no such file or place.
fn linker(e: &Engine) -> wasmtime::Result<Linker<Host>> {
    let mut l = Linker::new(e);
    l.func_wrap("korat", "open", |mut c: Caller<'_, Host>, at: u32, len: u32| -> i32 {
        let Some((all, h)) = both(&mut c) else { return -1 };
        let path = piece(all, at, len.min(4096)).ok().and_then(|b| std::str::from_utf8(b).ok()).map(str::to_owned);
        path.and_then(|p| open(h, &p)).map_or(-1, |n| n as i32)
    })?;
    l.func_wrap("korat", "size", |c: Caller<'_, Host>, file: u32| c.data().files.get(file as usize).map_or(-1, |f| f.1 as i64))?;
    l.func_wrap("korat", "read", |mut c: Caller<'_, Host>, file: u32, at: u64, to: u32, len: u32| -> i64 {
        let Some((m, f)) = memory(&mut c).zip(c.data().files.get(file as usize).map(|f| f.0.clone())) else { return -1 };
        let all = m.data_mut(&mut c);
        let Some((a, b)) = pure::span(to.into(), len.into(), all.len() as u64) else { return -1 };
        f.read_at(&mut all[a as usize..b as usize], at).map_or(-1, |n| n as i64)
    })?;
    // (what is in a folder, as JSON: how long that is, or -1 where there is no such folder; `take` gives it)
    l.func_wrap("korat", "list", |mut c: Caller<'_, Host>, at: u32, len: u32| -> i64 {
        let Some((all, h)) = both(&mut c) else { return -1 };
        let folder = piece(all, at, len.min(4096)).ok().and_then(|b| std::str::from_utf8(b).ok()).and_then(Folder::of);
        let Some(files) = folder.and_then(|f| h.finds.list.as_ref()?(f)) else { return -1 };
        h.answer = Json::Array(files.into_iter().map(|f| json!([f.name, f.size, f.modified])).collect()).to_string().into_bytes();
        h.answer.len() as i64
    })?;
    // (why the last call of `net_ask`, or of one of the card's, gave -1: as much as there is room for, and how long it is)
    l.func_wrap("korat", "error", move |mut c: Caller<'_, Host>, to: u32, len: u32| -> i32 {
        both(&mut c).and_then(|(all, h)| tell(all, h.wrong.as_bytes(), to, len).ok()).unwrap_or(-1)
    })?;
    // (the status, and in the lower 40 bits how long the answer is; `body` of a kind of `KINDS`, counted from 1, or 0 for none)
    l.func_wrap("korat", "net_ask", |mut c: Caller<'_, Host>, url: u32, url_len: u32, kind: u32, body: u32, body_len: u32| -> i64 {
        let Some((all, h)) = both(&mut c) else { return -1 };
        let mut ask = || {
            let url = std::str::from_utf8(piece(all, url, url_len)?).map_err(|e| e.to_string())?;
            let body = if kind == 0 { None } else { Some((*KINDS.get(kind as usize - 1).ok_or("a body of no kind there is")?, piece(all, body, body_len)?)) };
            request(h, url, body)
        };
        ask().unwrap_or_else(|e| {
            h.wrong = e;
            -1
        })
    })?;
    // (the last answer of `list` or `net_ask`: as much as there is room for)
    l.func_wrap("korat", "take", |mut c: Caller<'_, Host>, to: u32, len: u32| -> i32 {
        both(&mut c).and_then(|(all, h)| tell(all, &h.answer, to, len).ok()).unwrap_or(-1)
    })?;
    // (a request to the engine and the numbers that go with it: what to wait for)
    l.func_wrap("korat", "warm", |mut c: Caller<'_, Host>, at: u32, len: u32| {
        let Some(m) = memory(&mut c) else { return };
        let (all, h) = m.data_and_store_mut(&mut c);
        if let Some(what) = pure::span(at.into(), len.into(), all.len() as u64).and_then(|(a, b)| std::str::from_utf8(&all[a as usize..b as usize]).ok())
            && what.len() <= 1024 && h.wants.len() < NAMES
        {
            h.wants.push(what.to_owned());
        }
    })?;
    l.func_wrap("korat", "engine_send", |mut c: Caller<'_, Host>, at: u32, len: u32, with: u32, with_len: u32| -> i64 {
        let Some((all, h)) = both(&mut c) else { return -1 };
        match piece(all, at, len).and_then(|what| work(h, what, piece(all, with, with_len)?)) {
            Ok(w) => {
                h.last += 1;
                h.sent.insert(h.last, w);
                h.last as i64
            }
            Err(e) => {
                h.wrong = e;
                -1
            }
        }
    })?;
    // (how long the answer is, which `take` gives; `engine_take` gives the numbers that came with it, or how many bytes they are)
    l.func_wrap("korat", "engine_wait", |mut c: Caller<'_, Host>, sent: u64| -> i64 {
        let Some((_, h)) = both(&mut c) else { return -1 };
        match h.sent.remove(&sent).ok_or_else(|| "nothing was sent under this number".to_owned()).and_then(|w| w()) {
            Ok((answer, numbers)) => {
                (h.answer, h.numbers) = (answer.to_string().into_bytes(), numbers);
                h.answer.len() as i64
            }
            Err(e) => {
                h.wrong = e;
                -1
            }
        }
    })?;
    l.func_wrap("korat", "engine_take", |mut c: Caller<'_, Host>, to: u32, len: u32| -> i64 {
        let Some((all, h)) = both(&mut c) else { return -1 };
        if len == 0 { h.numbers.len() as i64 } else { tell(all, &h.numbers, to, len).map_or(-1, |n| n as i64) }
    })?;
    // (a sound's next values, for whoever listens while it is made: 1 where somebody does. With no values it only asks)
    l.func_wrap("korat", "so_far", |mut c: Caller<'_, Host>, name: u32, name_len: u32, from: u64, rate: u32, channels: u32, at: u32, values: u32| -> i32 {
        let Some((all, h)) = both(&mut c) else { return 0 };
        let Some(hears) = h.works.hears.clone() else { return 0 };
        let name = piece(all, name, name_len.min(256)).ok().and_then(|b| std::str::from_utf8(b).ok());
        let bytes = values.checked_mul(4).and_then(|n| piece(all, at, n).ok());
        if let (Some(name), Some(b), 1..=8, 1..=384_000, 1..) = (name, bytes, channels, rate, values)
            && values % channels == 0
        {
            let samples = b.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
            hears(h.call, name, from, Audio { rate, channels, samples });
        }
        1
    })?;
    cards(&mut l)?;
    Ok(l)
}

/// Puts bytes into the plugin's memory: as many as there is room for. How many there are.
fn tell(all: &mut [u8], b: &[u8], to: u32, len: u32) -> Result<i32, String> {
    let n = u32::try_from(b.len()).unwrap_or(u32::MAX).min(len);
    piece(all, to, n)?;
    all[to as usize..(to + n) as usize].copy_from_slice(&b[..n as usize]);
    i32::try_from(b.len()).map_err(|e| e.to_string())
}

/// The names of all a plugin can call. Each brings something in, or works in graphics memory of the call's own. **One takes something out**,
/// `net_ask`, and it is for functions that have no data to take. What any other has made leaves by one way, the outputs of its node, which are fetched
/// from its memory when its function has ended (`value`, `part`), and `so_far`: the beginning of such an output, a sound, to whoever listens to the job.
pub const CALLS: [&str; 20] = ["open", "size", "read", "list", "take", "error", "warm", "so_far", "net_ask", "engine_send", "engine_wait", "engine_take", "gpu_open", "gpu_about", "gpu_shader", "gpu_buffer", "gpu_write", "gpu_load", "gpu_run", "gpu_read"];

/// The memory of a plugin and, apart from it, what belongs to its call here.
fn both<'a>(c: &'a mut Caller<'_, Host>) -> Option<(&'a mut [u8], &'a mut Host)> {
    let m = memory(c)?;
    Some(m.data_and_store_mut(c))
}

fn piece(all: &[u8], at: u32, len: u32) -> Result<&[u8], String> {
    pure::span(at.into(), len.into(), all.len() as u64).map(|(a, b)| &all[a as usize..b as usize]).ok_or_else(|| "memory it does not have".into())
}

/// Does `f` on the card: what it gives, or -1 with the reason kept for `error`.
fn on_card(c: &mut Caller<'_, Host>, f: impl FnOnce(&mut [u8], &mut Gpu, &[(Arc<pak::Reader>, u64)]) -> Result<i32, String>) -> i32 {
    let Some((all, h)) = both(c) else { return -1 };
    let r = match h.gpu.as_mut() {
        None => Err("the graphics card is not open".to_owned()),
        Some(g) => f(all, g, &h.files),
    };
    r.unwrap_or_else(|e| {
        h.wrong = e;
        -1
    })
}

/// The graphics card's part of them: every number is of a shader, a buffer or a file of this call's, every place goes through [`pure::span`].
fn cards(l: &mut Linker<Host>) -> wasmtime::Result<()> {
    l.func_wrap("korat", "gpu_open", |mut c: Caller<'_, Host>| -> i32 {
        let h = c.data_mut();
        if h.net.ask.is_some() {
            h.wrong = "a function with the network works on no card".into();
            return 0;
        }
        if h.gpu.is_none() {
            match Gpu::open(h.stop.clone()) {
                Ok(g) => h.gpu = Some(g),
                Err(e) => h.wrong = e,
            }
        }
        on_card(&mut c, |_, _, _| Ok(0)) + 1
    })?;
    l.func_wrap("korat", "gpu_about", move |mut c: Caller<'_, Host>, to: u32, len: u32| on_card(&mut c, |all, g, _| tell(all, g.about().to_owned().as_bytes(), to, len)))?;
    l.func_wrap("korat", "gpu_shader", |mut c: Caller<'_, Host>, at: u32, len: u32| {
        on_card(&mut c, |all, g, _| Ok(g.shader(std::str::from_utf8(piece(all, at, len)?).map_err(|e| e.to_string())?)? as i32))
    })?;
    l.func_wrap("korat", "gpu_buffer", |mut c: Caller<'_, Host>, len: u64| on_card(&mut c, |_, g, _| Ok(g.buffer(len)? as i32)))?;
    l.func_wrap("korat", "gpu_write", |mut c: Caller<'_, Host>, buffer: u32, to: u64, at: u32, len: u32| on_card(&mut c, |all, g, _| g.write(buffer, to, piece(all, at, len)?).map(|()| 0)))?;
    l.func_wrap("korat", "gpu_load", |mut c: Caller<'_, Host>, buffer: u32, to: u64, file: u32, from: u64, len: u64| {
        on_card(&mut c, |_, g, files| {
            let (f, size) = files.get(file as usize).ok_or("no such file")?;
            pure::span(from, len, *size).ok_or("the file ends before that")?;
            g.load(buffer, to, f.plain().ok_or("the file is compressed: only the engine reads its weights")?, from, len).map(|()| 0)
        })
    })?;
    l.func_wrap("korat", "gpu_run", |mut c: Caller<'_, Host>, shader: u32, entry: u32, entry_len: u32, buffers: u32, count: u32, x: u32, y: u32, z: u32| {
        on_card(&mut c, |all, g, _| {
            let name = std::str::from_utf8(piece(all, entry, entry_len)?).map_err(|e| e.to_string())?;
            // (pairs: the binding, the buffer)
            let list: Vec<(u32, u32)> = piece(all, buffers, count.checked_mul(8).ok_or("too many buffers")?)?.chunks_exact(8).map(|b| (u32::from_le_bytes([b[0], b[1], b[2], b[3]]), u32::from_le_bytes([b[4], b[5], b[6], b[7]]))).collect();
            g.run(shader, name, &list, [x, y, z]).map(|()| 0)
        })
    })?;
    l.func_wrap("korat", "gpu_read", |mut c: Caller<'_, Host>, buffer: u32, from: u64, at: u32, len: u32| {
        on_card(&mut c, |all, g, _| {
            piece(all, at, len)?;
            g.read(buffer, from, &mut all[at as usize..(at + len) as usize]).map(|()| 0)
        })
    })?;
    Ok(())
}

/// What a plugin's module asks for that no plugin gets.
fn refused(m: &Module) -> Option<String> {
    let known = |i: &wasmtime::ImportType| i.module() == "korat" && CALLS.contains(&i.name()) && matches!(i.ty(), ExternType::Func(_));
    let i = m.imports().find(|i| !known(i))?;
    if i.module() == "korat" {
        // (one of a later kit's: said so, whichever of Korat's programs it is)
        return Some(format!("it wants {}, which this version of Korat does not have: update Korat", i.name()));
    }
    Some(format!("it wants {}.{}, which a plugin does not have (build it for wasm32-unknown-unknown)", i.module(), i.name()))
}

fn engine() -> &'static Engine {
    static ONE: OnceLock<Engine> = OnceLock::new();
    ONE.get_or_init(|| {
        let mut c = Config::new();
        // The phone runs Wasm as interpreted bytecode, with no executable JIT pages.
        #[cfg(feature = "interpreter")]
        c.target("pulley64").expect("64-bit Pulley interpreter").signals_based_traps(false);
        // (how a run is stopped: a look at a number, once a turn of a loop)
        c.epoch_interruption(true);
        // (a plugin gives the same on every machine)
        c.wasm_relaxed_simd(false);
        c.max_wasm_stack(1 << 20);
        Engine::new(&c).expect("this machine has a compiler for WebAssembly")
    })
}

/// A plugin, compiled.
pub struct Plugin {
    pre: InstancePre<Host>,
    me: Weak<Plugin>,
    /// by whose folders it was made from
    warm: Mutex<HashMap<String, Arc<Warm>>>,
    warming: Mutex<HashSet<String>>,
}

struct Inside {
    store: Store<Host>,
    it: Instance,
    memory: Memory,
}

/// Why something of the sandbox's ended.
fn plain(e: &wasmtime::Error) -> String {
    e.downcast_ref::<wasmtime::Trap>().map_or_else(|| e.root_cause().to_string(), ToString::to_string)
}

impl Inside {
    /// Why its call ended: what the plugin left written for that, which is asked for here, else what the sandbox says.
    fn why(&mut self, e: &wasmtime::Error) -> String {
        let why = plain(e);
        if self.store.data().stop.load(Ordering::Relaxed) {
            return why;
        }
        let Ok(f) = self.of::<(), u64>("korat_why") else { return why };
        let Ok(at) = f.call(&mut self.store, ()) else { return why };
        match self.slice(at >> 32, (at & 0xffff_ffff).min(4096)).map(|b| String::from_utf8_lossy(b).into_owned()) {
            Ok(said) if !said.is_empty() => said,
            _ => why,
        }
    }

    fn of<P: wasmtime::WasmParams, R: wasmtime::WasmResults>(&mut self, name: &str) -> Result<TypedFunc<P, R>, String> {
        self.it.get_typed_func(&mut self.store, name).map_err(|_| format!("it has no {name}: made with another version of korat-plugin?"))
    }

    fn slice(&mut self, at: u64, len: u64) -> Result<&mut [u8], String> {
        let all = self.memory.data_mut(&mut self.store);
        pure::span(at, len, all.len() as u64).map(|(a, b)| &mut all[a as usize..b as usize]).ok_or_else(|| "the plugin names memory it does not have".to_owned())
    }

    /// Puts bytes into its memory, for the plugin to own: where they are.
    fn give(&mut self, b: &[u8], align: u32) -> Result<u64, String> {
        let n = u32::try_from(b.len()).map_err(|_| "more than a plugin's memory holds (4 GB)")?;
        let at = self.of::<(u32, u32), u32>("korat_alloc")?.call(&mut self.store, (n, align)).map_err(|e| plain(&e))?;
        if at == 0 {
            return Err("the plugin has no memory left for what comes in".into());
        }
        self.slice(at.into(), n.into())?.copy_from_slice(b);
        Ok(at.into())
    }

    /// A value as the plugin gets it; of a picture worked on in bands, its rows alone.
    fn take(&mut self, v: &Value, band: Option<&Band>) -> Result<Json, String> {
        let mut pixels = |k: &str, p: &Pixels, px: u64| {
            let row = u64::from(p.w) * px;
            if p.px.len() as u64 != row * u64::from(p.h) {
                return Err("a picture that is none".to_owned());
            }
            let (top, bottom) = band.map_or((0, p.h.into()), |b| (b.top, b.bottom));
            let part = &p.px[(top * row) as usize..(bottom * row) as usize];
            Ok(json!({k: [p.w, bottom - top], "ptr": self.give(part, 1)?, "len": part.len()}))
        };
        Ok(match v {
            Value::Image(p) => pixels("image", p, 4)?,
            Value::Mask(p) => pixels("mask", p, 1)?,
            Value::Audio(a) => {
                // (samples as they lie in memory: every machine this runs on has the small end first, as WebAssembly has)
                let raw = unsafe { std::slice::from_raw_parts(a.samples.as_ptr().cast::<u8>(), a.samples.len() * 4) };
                json!({"audio": [a.rate, a.channels], "ptr": self.give(raw, 4)?, "len": raw.len()})
            }
            Value::File(ending, b) => json!({"file": ending, "ptr": self.give(b, 1)?, "len": b.len()}),
            Value::Mesh(m) => cross::mesh(self, m)?,
            Value::Rig(r) => cross::rig(self, r)?,
            Value::Text(t) => json!(t),
            Value::Number(n) => json!(n),
            Value::Bool(b) => json!(b),
        })
    }
}

impl cross::Memory for Inside {
    fn put(&mut self, b: &[u8]) -> Result<u64, String> {
        self.give(b, 4)
    }
    fn get(&mut self, at: u64, len: u64) -> Result<&[u8], String> {
        self.slice(at, len).map(|b| &*b)
    }
}

/// A picture the bands of a call put together, written by several threads at once in rows that never meet (`pure::band`).
struct Canvas {
    w: u32,
    image: bool,
    px: Vec<u8>,
    /// where `px` lies: written through this alone while there are bands to come
    at: *mut u8,
}
// SAFETY: the pointer is to the buffer beside it.
unsafe impl Send for Canvas {}

/// What a call gives, from the bands of it that are done.
#[derive(Default)]
struct Whole {
    given: Given,
    /// Of one made in bands: what the first of them said it gives, the pictures by their outputs, and how many rows are there.
    said: Option<Map<String, Json>>,
    canvases: Vec<(String, Canvas)>,
    rows: u64,
}

/// The size all pictures and masks of a call have (`None`: they differ, or there is none, or other data came in with them).
fn one_size(c: &Call) -> Option<(u64, u64)> {
    let mut size = None;
    for v in c.inputs.values().flatten() {
        let s = match v {
            Value::Image(p) | Value::Mask(p) => (p.w.into(), p.h.into()),
            Value::Audio(_) | Value::File(..) | Value::Mesh(_) | Value::Rig(_) => return None,
            _ => continue,
        };
        if *size.get_or_insert(s) != s {
            return None;
        }
    }
    size
}

impl Plugin {
    /// Compiles a plugin, once for each `id` (its hash, which must be the bytes' own). Who comes while that goes on waits for it.
    pub fn load(bytes: &[u8], id: &str) -> Result<Arc<Plugin>, String> {
        type One = Arc<Mutex<Option<Arc<Plugin>>>>;
        static KNOWN: Mutex<Option<HashMap<String, One>>> = Mutex::new(None);
        let one = lock(&KNOWN).get_or_insert_default().entry(id.to_owned()).or_default().clone();
        let mut one = lock(&one);
        if let Some(p) = &*one {
            return Ok(p.clone());
        }
        if crate::id_of(bytes) != id {
            return Err("the plugin's file is not what it was".into());
        }
        let m = Module::new(engine(), bytes).map_err(|e| format!("{e:#}"))?;
        if let Some(why) = refused(&m) {
            return Err(why);
        }
        let pre = linker(engine()).and_then(|l| l.instantiate_pre(&m)).map_err(|e| format!("{e:#}"))?;
        let p = Arc::new_cyclic(|me| Plugin { pre, me: me.clone(), warm: Mutex::default(), warming: Mutex::default() });
        let mut i = p.instance(&Task::default(), &Default::default())?;
        let abi = i.of::<(), u32>("korat_abi")?.call(&mut i.store, ()).map_err(|e| plain(&e))?;
        if abi != ABI {
            return Err(format!("made for version {abi} of the plugin interface, this is {ABI}"));
        }
        *one = Some(p.clone());
        Ok(p)
    }

    /// One that was loaded.
    pub fn known(id: &str) -> Option<Arc<Plugin>> {
        // (loading looks at the bytes only when it has to)
        Plugin::load(&[], id).ok()
    }

    fn instance(&self, t: &Task, stop: &Arc<AtomicBool>) -> Result<Inside, String> {
        let mut store = Store::new(engine(), Host { files: Vec::new(), finds: t.finds.clone(), stop: stop.clone(), gpu: None, net: t.net.clone(), works: t.works.clone(), call: 0, asked: 0, answer: Vec::new(), numbers: Vec::new(), sent: BTreeMap::new(), last: 0, wrong: String::new(), wants: Vec::new() });
        store.set_epoch_deadline(1);
        // (the number is one for all plugins: it says that somebody is to stop)
        store.epoch_deadline_callback(|s| if s.data().stop.load(Ordering::Relaxed) { Err(wasmtime::Error::msg("stopped")) } else { Ok(UpdateDeadline::Continue(1)) });
        let it = self.pre.instantiate(&mut store).map_err(|e| plain(&e))?;
        let memory = it.get_memory(&mut store, "memory").ok_or("it has no memory")?;
        Ok(Inside { store, it, memory })
    }

    /// ... with what the plugin has made ready for these folders. Never one with the network: what was read from a file could lie in that memory, and leave with a request.
    fn ready(&self, t: &Task, stop: &Arc<AtomicBool>) -> Result<Inside, String> {
        let mut i = self.instance(t, stop)?;
        if t.net.ask.is_none() && let Some(w) = lock(&self.warm).get(&t.finds.whose).cloned() {
            let more = w.pages.saturating_sub(i.memory.size(&i.store));
            i.memory.grow(&mut i.store, more).map_err(|e| plain(&e))?;
            let all = i.memory.data_mut(&mut i.store);
            for (at, b) in &w.parts {
                all[*at..at + b.len()].copy_from_slice(b);
            }
        }
        Ok(i)
    }

    /// Has what a call made for itself ready for the next one: made anew, beside whatever else goes on.
    fn warm_up(&self, finds: &Finds, wants: Vec<String>) {
        let Some(me) = self.me.upgrade() else { return };
        if !lock(&self.warming).insert(finds.whose.clone()) {
            return; // (the next call will want it again)
        }
        let finds = finds.clone();
        let whose = finds.whose.clone();
        let made = std::thread::Builder::new().name("plugin-warm".into()).spawn(move || {
            let stop = Arc::new(AtomicBool::new(false));
            let (over, done) = std::sync::mpsc::channel::<()>();
            std::thread::scope(|s| {
                let work = || {
                    let over = over;
                    let _ = me.make_warm(&finds, &wants, &stop);
                    drop(over);
                };
                let _ = std::thread::Builder::new().stack_size(8 << 20).spawn_scoped(s, work);
                if done.recv_timeout(WARMING) == Err(std::sync::mpsc::RecvTimeoutError::Timeout) {
                    stop.store(true, Ordering::Relaxed);
                    engine().increment_epoch();
                }
            });
            lock(&me.warming).remove(&finds.whose);
        });
        if made.is_err() {
            lock(&self.warming).remove(&whose);
        }
    }

    fn make_warm(&self, finds: &Finds, wants: &[String], stop: &Arc<AtomicBool>) -> Result<(), String> {
        // (the plugin's own folder and the models: what a call worked on is the call's)
        let (file, list) = (finds.file.clone(), finds.list.clone());
        let finds = &Finds {
            whose: finds.whose.clone(),
            file: file.map(|f| Arc::new(move |p: Place| matches!(p, Place::Own(_) | Place::Models(..)).then(|| f(p)).flatten()) as _),
            list: list.map(|f| Arc::new(move |p: Folder| matches!(p, Folder::Own | Folder::Models(..)).then(|| f(p)).flatten()) as _),
        };
        let t = Task { finds: finds.clone(), ..Task::default() };
        let mut has = lock(&self.warm).get(&finds.whose).map(|w| w.has.clone()).unwrap_or_default();
        let mut i = if has.len() + wants.len() > NAMES { has.clear(); self.instance(&t, stop)? } else { self.ready(&t, stop)? };
        for again in [false, true] {
            if again {
                has.clear();
                i = self.instance(&t, stop)?;
            }
            for w in wants {
                if has.contains(w) {
                    continue;
                }
                let at = i.give(w.as_bytes(), 1)?;
                if i.of::<(u32, u32), u32>("korat_warm")?.call(&mut i.store, (at as u32, w.len() as u32)).map_err(|e| i.why(&e))? != 1 {
                    return Err(format!("{w}: not made ready"));
                }
                has.push(w.clone());
            }
            let clean = self.instance(&t, stop)?;
            let (now, was) = (i.memory.data(&i.store), clean.memory.data(&clean.store));
            const PAGE: usize = 4096;
            let mut parts: Vec<(usize, Vec<u8>)> = Vec::new();
            let mut bytes = 0;
            for (n, b) in now.chunks(PAGE).enumerate() {
                let at = n * PAGE;
                if was.get(at..at + b.len()).map_or_else(|| b.iter().all(|x| *x == 0), |w| w == b) {
                    continue;
                }
                bytes += b.len();
                match parts.last_mut() {
                    Some((from, p)) if *from + p.len() == at => p.extend_from_slice(b),
                    _ => parts.push((at, b.to_vec())),
                }
            }
            if bytes <= WARM {
                let pages = i.memory.size(&i.store);
                lock(&self.warm).insert(finds.whose.clone(), Arc::new(Warm { has, pages, parts, bytes }));
                return Ok(());
            }
        }
        Err("too much to be kept ready".into())
    }

    /// How much memory it keeps ready for its calls.
    pub fn warm_bytes(&self) -> usize {
        lock(&self.warm).values().map(|w| w.bytes).sum()
    }

    /// Runs a node's calls and gives what each of them gave. `stopped` is asked now and then whether to go on.
    pub fn run(&self, t: &Task, stopped: &dyn Fn() -> bool) -> Result<Vec<Given>, String> {
        // The rule the network hangs on. It is looked at here, where a function starts, whoever asks for it and whatever a definition says.
        if t.net.ask.is_some() && (t.works.send.is_some() || t.finds.file.is_some() || t.finds.list.is_some() || t.bands.is_some() || t.calls.iter().any(|c| !c.inputs.is_empty())) {
            return Err("a function with the network has no inputs and no files".into());
        }
        let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
        // the work: calls, or bands of them
        let mut jobs: Vec<(usize, Option<Band>)> = Vec::new();
        for (i, c) in t.calls.iter().enumerate() {
            match t.bands.map(u64::from).zip(one_size(c)).map(|(margin, (_, h))| (margin, h, pure::bands(h, margin, cores as u64, t.calls.len() as u64))).filter(|x| x.2 > 1) {
                None => jobs.push((i, None)),
                Some((margin, h, count)) => jobs.extend((0..count).map(|k| (i, Some(pure::band(h, count, k, margin))))),
            }
        }
        let (next, left, stop) = (AtomicUsize::new(0), AtomicUsize::new(jobs.len()), Arc::new(AtomicBool::new(false)));
        let whole: Vec<Mutex<Whole>> = t.calls.iter().map(|_| Mutex::default()).collect();
        let failed: Mutex<Option<String>> = Mutex::new(None);
        let asks = std::thread::current();
        let work = || {
            while let Some((i, band)) = jobs.get(next.fetch_add(1, Ordering::Relaxed)) {
                if !stop.load(Ordering::Relaxed)
                    && let Err(e) = self.one(t, *i, band.as_ref(), &whole[*i], &stop)
                {
                    lock(&failed).get_or_insert(e);
                    stop.store(true, Ordering::Relaxed);
                    engine().increment_epoch();
                }
                if left.fetch_sub(1, Ordering::AcqRel) == 1 {
                    asks.unpark();
                }
            }
        };
        std::thread::scope(|s| {
            let many = cores.min(jobs.len());
            let got = (0..many).filter(|_| std::thread::Builder::new().stack_size(8 << 20).spawn_scoped(s, work).is_ok()).count();
            if got == 0 {
                // (none to be had: here, then)
                work();
            }
            while left.load(Ordering::Acquire) > 0 {
                std::thread::park_timeout(Duration::from_millis(20));
                if !stop.load(Ordering::Relaxed) && stopped() {
                    stop.store(true, Ordering::Relaxed);
                    lock(&failed).get_or_insert("stopped".into());
                }
                if stop.load(Ordering::Relaxed) {
                    engine().increment_epoch();
                }
            }
        });
        if let Some(e) = lock(&failed).take() {
            // (words of a stranger's: as much as fits a notice)
            return Err(pure::text(&e).chars().take(500).collect());
        }
        Ok(whole.into_iter().map(|w| w.into_inner().unwrap_or_else(|p| p.into_inner()).given).collect())
    }

    fn one(&self, t: &Task, call: usize, band: Option<&Band>, whole: &Mutex<Whole>, stop: &Arc<AtomicBool>) -> Result<(), String> {
        let c = &t.calls[call];
        let mut i = self.ready(t, stop)?;
        i.store.data_mut().call = call;
        let mut ins = Map::new();
        for (k, l) in &c.inputs {
            ins.insert(k.clone(), l.iter().map(|v| i.take(v, band)).collect::<Result<Json, _>>()?);
        }
        let mut head = json!({"node": t.node, "options": c.options, "in": ins});
        if let Some(b) = band {
            head["band"] = json!([b.top, b.height]);
        }
        let head = head.to_string();
        let at = i.give(head.as_bytes(), 1)?;
        let f = i.of::<(u32, u32), u64>("korat_call")?;
        let r = f.call(&mut i.store, (at as u32, head.len() as u32)).map_err(|e| i.why(&e))?;
        let answer: Json = serde_json::from_slice(i.slice(r >> 32, r & 0xffff_ffff)?).map_err(|_| "the plugin answers nonsense")?;
        let wants = std::mem::take(&mut i.store.data_mut().wants);
        if !wants.is_empty() && t.net.ask.is_none() {
            self.warm_up(&t.finds, wants);
        }
        if let Some(e) = answer["error"].as_str() {
            return Err(e.to_owned());
        }
        let outs = answer["out"].as_object().ok_or("the plugin answers nonsense")?;
        match band {
            None => {
                let given = outs.iter().map(|(k, l)| Ok((k.clone(), l.as_array().into_iter().flatten().map(|v| value(&mut i, v).map_err(|e| format!("{k}: {e}"))).collect::<Result<Vec<_>, String>>()?))).collect::<Result<Given, String>>()?;
                lock(whole).given = given;
                Ok(())
            }
            Some(b) => part(&mut i, outs, b, whole),
        }
    }
}

/// A value the plugin gives, checked and copied out of its memory.
fn value(i: &mut Inside, v: &Json) -> Result<Value, String> {
    let bad = || "a value that is none".to_owned();
    match v {
        Json::String(s) => return Ok(Value::Text(pure::text(s))),
        Json::Number(n) => return n.as_f64().filter(|x| x.is_finite()).map(Value::Number).ok_or_else(bad),
        Json::Bool(b) => return Ok(Value::Bool(*b)),
        _ => {}
    }
    if v["text"] == true {
        let b = i.slice(v["ptr"].as_u64().ok_or_else(bad)?, v["len"].as_u64().ok_or_else(bad)?)?;
        return Ok(Value::Text(pure::text(std::str::from_utf8(b).map_err(|_| bad())?)));
    }
    if v["file"].is_string() {
        return Err("a plugin gives pictures, masks, sounds, meshes, rigs, texts, numbers and switches; files are Korat's to write".into());
    }
    if v["mesh"].is_object() {
        return cross::mesh_of(i, &v["mesh"]).map(Value::Mesh);
    }
    if v["rig"].is_object() {
        return cross::rig_of(i, &v["rig"]).map(Value::Rig);
    }
    let len = bytes_of(v).ok_or_else(bad)?;
    let b = i.slice(v["ptr"].as_u64().ok_or_else(bad)?, len)?;
    let n = |k: &str, i: usize| v[k][i].as_u64().unwrap_or(0) as u32;
    let pixels = |k: &str, b: &[u8]| Pixels { w: n(k, 0), h: n(k, 1), px: Arc::new(b.to_vec()) };
    Ok(if v["image"].is_array() {
        Value::Image(pixels("image", b))
    } else if v["mask"].is_array() {
        Value::Mask(pixels("mask", b))
    } else {
        let samples = b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).map(|x| if x.is_finite() { x } else { 0.0 }).collect();
        Value::Audio(Audio { rate: n("audio", 0), channels: n("audio", 1), samples })
    })
}

/// A band's part of the pictures a call gives, put where it belongs in them.
fn part(i: &mut Inside, outs: &Map<String, Json>, b: &Band, whole: &Mutex<Whole>) -> Result<(), String> {
    const PICTURES: &str = "a node worked on in bands gives pictures and masks, as high as those it gets";
    // (every band says the same of the whole)
    let (mut said, mut rows) = (Map::new(), Vec::new());
    for (k, l) in outs {
        let mut list = Vec::new();
        for v in l.as_array().into_iter().flatten() {
            let kind = ["image", "mask"].into_iter().find(|x| v[*x].is_array());
            let (Some(kind), Some(len), Some(ptr)) = (kind, bytes_of(v), v["ptr"].as_u64()) else { return Err(format!("{k}: {PICTURES}")) };
            if v[kind][1] != json!(b.bottom - b.top) {
                return Err(format!("{k}: {PICTURES}"));
            }
            rows.push((ptr, len / (b.bottom - b.top)));
            list.push(json!({kind: [v[kind][0], b.height]}));
        }
        said.insert(k.clone(), Json::Array(list));
    }
    let to: Vec<(usize, u64)> = {
        let mut w = lock(whole);
        if w.said.is_none() {
            let mut rows = rows.iter();
            for (k, l) in &said {
                for (v, (_, row)) in l.as_array().into_iter().flatten().zip(rows.by_ref()) {
                    let mut px = vec![0u8; (row * b.height) as usize];
                    let at = px.as_mut_ptr();
                    let image = v["image"].is_array();
                    w.canvases.push((k.clone(), Canvas { w: v[if image { "image" } else { "mask" }][0].as_u64().unwrap_or(0) as u32, image, px, at }));
                }
            }
            w.said = Some(said.clone());
        }
        if w.said.as_ref() != Some(&said) {
            return Err("the bands of one picture differ in what they give".into());
        }
        w.canvases.iter().map(|(_, c)| (c.at as usize, c.px.len() as u64)).collect()
    };
    for ((ptr, row), (at, len)) in rows.into_iter().zip(to) {
        let from = i.slice(ptr, row * (b.bottom - b.top))?;
        let from = &from[((b.first - b.top) * row) as usize..((b.end - b.top) * row) as usize];
        let (a, z) = pure::span(b.first * row, (b.end - b.first) * row, len).ok_or("a band outside its picture")?;
        // SAFETY: a..z lies in the canvas's buffer, which stays where it is in `whole` until every row is there and is not looked at before; the
        // rows of two bands never meet (`pure`: every_picture_is_covered_once).
        unsafe { std::ptr::copy_nonoverlapping(from.as_ptr(), (at as *mut u8).add(a as usize), (z - a) as usize) };
    }
    let mut w = lock(whole);
    w.rows += b.end - b.first;
    if w.rows == b.height {
        w.given = said.keys().map(|k| (k.clone(), Vec::new())).collect();
        for (k, c) in std::mem::take(&mut w.canvases) {
            let p = Pixels { w: c.w, h: b.height as u32, px: Arc::new(c.px) };
            w.given.entry(k).or_default().push(if c.image { Value::Image(p) } else { Value::Mask(p) });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// All there is to call is on the list, and the list is as short as this: every one of them brings something in or stays on the card, but for one, whose callers have nothing to take out. One more
    /// is one more thing to be sure of, here and in docs/plugins.md.
    #[test]
    fn there_is_no_more_to_call_than_this() {
        let mut store = Store::new(engine(), Host { files: Vec::new(), finds: Finds::default(), stop: Default::default(), gpu: None, net: Net::default(), works: Works::default(), call: 0, asked: 0, answer: Vec::new(), numbers: Vec::new(), sent: BTreeMap::new(), last: 0, wrong: String::new(), wants: Vec::new() });
        let mut there: Vec<(String, String)> = linker(engine()).unwrap().iter(&mut store).map(|(m, n, _)| (m.to_owned(), n.to_owned())).collect();
        there.sort();
        let mut list: Vec<(String, String)> = CALLS.iter().map(|n| ("korat".to_owned(), (*n).to_owned())).collect();
        list.sort();
        assert_eq!(there, list);
        const IN: [&str; 7] = ["open", "size", "read", "list", "take", "error", "warm"];
        const EARLY: [&str; 1] = ["so_far"];
        const NET: [&str; 1] = ["net_ask"];
        const MODELS: [&str; 3] = ["engine_send", "engine_wait", "engine_take"];
        const ON_THE_CARD: [&str; 8] = ["gpu_open", "gpu_about", "gpu_shader", "gpu_buffer", "gpu_write", "gpu_load", "gpu_run", "gpu_read"];
        assert_eq!(CALLS.to_vec(), [&IN[..], &EARLY[..], &NET[..], &MODELS[..], &ON_THE_CARD[..]].concat());
    }

    /// A path to the engine leads to files of the places there are, whatever stands behind it.
    #[test]
    fn a_part_of_a_file_is_no_way_out_of_it() {
        let dir = std::env::temp_dir().join(format!("korat-plugin-source-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("a.gguf#")).unwrap();
        for f in ["a.gguf", "b.gguf", "c#d.gguf", "e.gguf.korat", "secret"] { std::fs::write(dir.join(f), b"x").unwrap(); }
        let own = dir.clone();
        let finds = Finds { file: Some(Arc::new(move |p| if let Place::Models("l", n) = p { Some(own.join(n)) } else { None })), ..Finds::default() };
        let at = |s: &str| dir.join(s).to_str().unwrap().to_owned();
        let of = |s: &str| source(&finds, &json!(s)).ok();
        assert_eq!(of("models/l/a.gguf"), Some((at("a.gguf"), None)));
        assert_eq!(of("models/l/a.gguf|models/l/b.gguf"), Some((at("a.gguf"), Some(at("b.gguf")))));
        assert_eq!(of("models/l/a.gguf#talker.|models/l/b.gguf#x/"), Some((at("a.gguf#talker."), Some(at("b.gguf#x/")))));
        assert_eq!(of("models/l/a.gguf!voices/af_heart.bin"), Some((at("a.gguf!voices/af_heart.bin"), None)));
        // (a name with that sign in it; one whose bytes are compressed, which the engine knows)
        assert_eq!((of("models/l/c#d.gguf"), of("models/l/c#d.gguf#p.")), (Some((at("c#d.gguf"), None)), Some((at("c#d.gguf#p."), None))));
        // A .korat suffix alone is insufficient. The package must stand for the original.
        assert_eq!(of("models/l/e.gguf"), None);
        std::fs::write(dir.join("e.gguf.korat"), pak::tests::packed(&[[0, 6, 112]], 6)).unwrap();
        assert_eq!(of("models/l/e.gguf"), Some((at("e.gguf"), None)));
        for bad in [
            "", "|", "models/l/a.gguf|", "|models/l/a.gguf", "models/l/a.gguf|models/l/b.gguf|models/l/a.gguf", "models/l/none.gguf", "models/l/none.gguf#x", "models/l/a.gguf|models/l/none.gguf", "own/a.gguf",
            // (a folder with such a name lies there)
            "models/l/a.gguf#/../secret", "models/l/a.gguf#/secret", "models/l/a.gguf#x/../../secret", "models/l/a.gguf#", "models/l/a.gguf!", "models/l/a.gguf!../secret", "models/l/a.gguf#..", "models/l/a.gguf#x/..", "models/l/a.gguf#x/../", "models/l/a.gguf#x\\..\\secret", "/etc/passwd", "/etc/passwd#x", "models/l/../l/a.gguf#x",
        ] {
            assert_eq!(of(bad), None, "{bad}");
        }
        assert!(source(&finds, &json!(7)).is_err() && source(&finds, &Json::Null).unwrap_err() == "path: no such file");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
