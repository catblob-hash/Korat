//! The korat-engine child process (JSON lines over stdin / stdout), restarted when it dies. Events are routed to the
//! job that sent the command (per-job channels: a busy engine streams thousands of step events).
//!
//! An instance's text generation on a language model folder runs on korat-llm (llm.rs) instead, started here on
//! demand. The two never hold the GPU at once: korat-llm starts with the engine process stopped, and the engine
//! process starts with korat-llm stopped (each frees all of its GPU memory by ending), as ComfyUI unloads one model
//! for another. korat-llm stays up between uses until the engine is needed.

use anyhow::{anyhow, Result};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, Command};
use tokio::sync::{broadcast, mpsc, Mutex, OwnedRwLockReadGuard, RwLock};

use crate::llm::LlmEngine;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct EngineSpec {
    pub path: PathBuf,
    /// folders put first on the engine's LD_LIBRARY_PATH: its kernel library's lib/, the trunk's lib/ (Windows: on its PATH,
    /// the trunk's lib\ only)
    pub libs: Vec<PathBuf>,
    /// Windows: the kernel library's lib\ (KORAT_GPU_MODULE: the engine loads korat-gpu.dll from there itself); None on Unix,
    /// where it is in `libs`
    pub gpu_module: Option<PathBuf>,
    pub device: i32,
    /// sent as {"cmd": "configure", ...} whenever the process starts
    pub configure: Value,
}

pub struct Engine {
    spec: std::sync::Mutex<EngineSpec>,
    inner: Mutex<Option<Running>>,
    routes: Arc<std::sync::Mutex<HashMap<String, mpsc::UnboundedSender<Value>>>>,
    /// log lines and lifecycle events ({"event": "log" | "exited" | "ready"})
    pub events: broadcast::Sender<Value>,
    /// bumped when a process ends: values kept in an older process are gone
    epoch: Arc<std::sync::atomic::AtomicU64>,
    /// korat-llm while it has the GPU (locked before `inner` where both are)
    llm: Arc<RwLock<Option<LlmHeld>>>,
    /// held by every command under way: korat-llm, whose start ends the process, waits for them (locked after `llm`)
    at_work: Arc<RwLock<()>>,
    /// jobs told to stop that have not yet
    stopping: std::sync::Mutex<HashSet<String>>,
    /// when the process last said anything
    heard: Arc<std::sync::Mutex<Instant>>,
    /// milliseconds an engine may say nothing at all while a job it was told to stop goes on; then it is ended
    patience: std::sync::atomic::AtomicU64,
}

/// (loading a large model from a slow disk is the longest silence there is; a GPU that hangs is silent for good)
const PATIENCE: Duration = Duration::from_secs(300);

/// korat-llm on a model, sized for sequences of up to `ctx` tokens.
pub struct LlmHeld {
    pub path: PathBuf,
    pub ctx: u32,
    /// its options beyond --ctx (precision, speed-ups: llm::llm_args)
    pub args: Vec<String>,
    pub engine: Arc<LlmEngine>,
}

/// korat-llm for as long as it is held, by as many as use it at once: meanwhile it neither stops nor starts again on
/// another model, and the engine process cannot start.
pub struct LlmLease {
    _gpu: OwnedRwLockReadGuard<Option<LlmHeld>>,
    pub engine: Arc<LlmEngine>,
}

/// The shortest context korat-llm is started with (its own default).
pub const LLM_MIN_CTX: u32 = 8192;

struct Running {
    child: Child,
    /// its stdin: a task writes whole lines. (Who gives up waiting leaves no half of one behind, which would spoil the next job's; an engine that does
    /// not read holds up nobody who asks for something else.)
    lines: mpsc::UnboundedSender<String>,
    /// ends with its stdout, once every job that waited has been told
    reader: tokio::task::JoinHandle<()>,
    /// the epoch it ran in
    epoch: u64,
}

impl Running {
    fn alive(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None)) && !self.reader.is_finished()
    }

    fn say(&self, line: String) -> Result<()> {
        log_cmd(&line);
        self.lines.send(line).map_err(|_| anyhow!("engine not running"))
    }

    /// Its end, asked for or not.
    async fn end(mut self, wait: Duration) {
        let _ = tokio::time::timeout(wait, self.child.wait()).await;
        let _ = self.child.kill().await;
        let _ = tokio::time::timeout(Duration::from_secs(2), self.reader).await;
    }
}

/// The next line of a process's output; what is not UTF-8 in it does not end the reading. (A pipe nobody reads any more fills, and stops who writes.)
pub(crate) async fn next_line(r: &mut (impl AsyncBufRead + Unpin), buf: &mut Vec<u8>) -> Option<String> {
    buf.clear();
    match r.read_until(b'\n', buf).await {
        Ok(0) | Err(_) => None,
        Ok(_) => Some(String::from_utf8_lossy(buf).trim_end_matches(['\r', '\n']).to_owned()),
    }
}

/// A job the engine was sent ([`Engine::begin`]).
pub struct Begun {
    engine: Arc<Engine>,
    id: String,
    rx: mpsc::UnboundedReceiver<Value>,
    /// It ends with whoever waits for it: dropped before its end, the engine is told to stop it.
    left: bool,
    /// (the process, that nothing takes it away meanwhile)
    _at_work: OwnedRwLockReadGuard<()>,
}

impl Begun {
    /// Its end, or none: something it says on its way, which `on_event` hears.
    fn over(&self, ev: Value, on_event: &mut impl FnMut(&Value)) -> Option<Result<Value>> {
        Some(match ev["event"].as_str().unwrap_or("") {
            "exited" if self.engine.stopping.lock().unwrap().contains(&self.id) => Err(anyhow!("cancelled")),
            "exited" if ev["why"].is_string() => Err(anyhow!("the engine cannot run: {}", ev["why"].as_str().unwrap_or(""))),
            "exited" => Err(anyhow!("engine process exited (crash?) while running job {}", self.id)),
            "done" | "status" => Ok(ev),
            "error" => Err(anyhow!("{}", ev["message"].as_str().unwrap_or("engine error"))),
            "cancelled" => Err(anyhow!("cancelled")),
            _ => {
                on_event(&ev);
                return None;
            }
        })
    }

    /// Waits for its end. Whoever gives up waiting has it stopped.
    pub async fn end(mut self) -> Result<Value> {
        self.left = true;
        while let Some(ev) = self.rx.recv().await {
            if let Some(end) = self.over(ev, &mut |_| {}) {
                self.left = false;
                return end;
            }
        }
        Err(anyhow!("engine event channel closed"))
    }
}

impl Drop for Begun {
    fn drop(&mut self) {
        self.engine.routes.lock().unwrap().remove(&self.id);
        self.engine.stopping.lock().unwrap().remove(&self.id);
        if self.left {
            let (engine, id) = (self.engine.clone(), std::mem::take(&mut self.id));
            // (nobody hears of it any more: it only has to end)
            tokio::spawn(async move {
                if let Some(r) = engine.inner.lock().await.as_ref() {
                    let _ = r.say(format!("{}\n", json!({"cmd": "cancel", "target": id})));
                }
            });
        }
    }
}

impl Engine {
    pub fn new(spec: EngineSpec) -> Arc<Self> {
        let (tx, _) = broadcast::channel(1024);
        Arc::new(Self { spec: std::sync::Mutex::new(spec), inner: Mutex::new(None), routes: Default::default(), events: tx, epoch: Default::default(), llm: Default::default(), at_work: Default::default(), stopping: Default::default(),
            heard: Arc::new(std::sync::Mutex::new(Instant::now())), patience: (PATIENCE.as_millis() as u64).into() })
    }

    /// New binary / device / options: options are sent to a running engine, the others restart it (call when idle).
    pub async fn set_spec(self: &Arc<Self>, spec: EngineSpec) -> Result<()> {
        let old = self.spec.lock().unwrap().clone();
        *self.spec.lock().unwrap() = spec.clone();
        if old.path != spec.path || old.libs != spec.libs || old.gpu_module != spec.gpu_module || old.device != spec.device {
            self.stop_llm().await;
            self.stop().await;
        } else if old.configure != spec.configure && self.running().await {
            let mut cmd = json!({"cmd": "configure", "id": format!("cfg-{}", uuid::Uuid::new_v4())});
            merge(&mut cmd, &spec.configure);
            self.run(cmd, |_| {}).await?;
        }
        Ok(())
    }

    pub async fn stop(&self) {
        let mut g = self.inner.lock().await;
        if let Some(r) = g.take() {
            let _ = r.say("{\"cmd\":\"quit\"}\n".into());
            r.end(Duration::from_secs(10)).await;
        }
    }

    /// Stops korat-llm, if it runs.
    pub async fn stop_llm(&self) {
        if let Some(h) = self.llm.write().await.take() {
            tracing::info!("stopping korat-llm ({})", h.path.display());
            h.engine.stop().await;
        }
    }

    /// korat-llm on `model` with `args` (llm::llm_args) for sequences of `need_ctx` tokens: the one running if it fits
    /// (the same model and options), else (the engine process stopped, another korat-llm too) a new one, with a context
    /// of the next power of two from 8192 (of no more than the model takes). Held until the lease drops; leases on the
    /// same one run together, one that needs another waits for them. `loading` is called when it has to start.
    pub async fn llm(self: &Arc<Self>, model: &Path, args: &[String], need_ctx: u32, loading: impl FnOnce()) -> Result<LlmLease> {
        self.llm_with(model, args, need_ctx, None, loading).await
    }

    /// ... with a tokenizer from elsewhere: a model that is one file (its config.json among the `args`).
    pub async fn llm_with(self: &Arc<Self>, model: &Path, args: &[String], need_ctx: u32, tokenizer: Option<&PathBuf>, loading: impl FnOnce()) -> Result<LlmLease> {
        let longest = crate::llm::longest(model).unwrap_or(u32::MAX);
        let need_ctx = need_ctx.min(longest);
        let fits = |h: &Option<LlmHeld>| h.as_ref().filter(|h| h.path == model && h.args == args && h.ctx >= need_ctx && h.engine.alive()).map(|h| h.engine.clone());
        let g = self.llm.clone().read_owned().await;
        if let Some(engine) = fits(&g) {
            return Ok(LlmLease { _gpu: g, engine });
        }
        drop(g);
        // (said before anything that runs has to stop for it)
        if let Some(why) = crate::llm::refused(model) {
            anyhow::bail!("{}: korat-llm does not run this model: {why}", model.display());
        }
        let mut g = self.llm.clone().write_owned().await;
        if fits(&g).is_none() {
            // (what runs on the engine ends first: its process goes)
            let _alone = self.at_work.write().await;
            loading();
            if let Some(h) = g.take() {
                tracing::info!("stopping korat-llm ({}) for {}", h.path.display(), model.display());
                h.engine.stop().await;
            }
            // (the engine's GPU memory back first: its values go with it, as when it restarts)
            self.stop().await;
            let spec = self.spec.lock().unwrap().clone();
            let program = llm_program(&spec.path);
            let ctx = need_ctx.max(LLM_MIN_CTX).next_power_of_two().min(longest);
            tracing::info!("starting korat-llm {} on {} (ctx {ctx}{}{})", program.display(), model.display(), if args.is_empty() { "" } else { " " }, args.join(" "));
            let mut all = vec!["--ctx".to_owned(), ctx.to_string()];
            all.extend_from_slice(args);
            let engine = LlmEngine::start(&spec, &program, model, tokenizer.cloned(), &all, false).await?;
            *g = Some(LlmHeld { path: model.to_owned(), ctx, args: args.to_vec(), engine });
        }
        let engine = g.as_ref().map(|h| h.engine.clone()).ok_or_else(|| anyhow!("korat-llm is not running"))?;
        Ok(LlmLease { _gpu: g.downgrade(), engine })
    }

    /// Whether korat-llm is up on this model with these options (false too while it starts or stops).
    pub fn llm_is(&self, model: &Path, args: &[String]) -> bool {
        self.llm.try_read().is_ok_and(|g| g.as_ref().is_some_and(|h| h.path == model && h.args == args && h.engine.alive()))
    }

    async fn ensure(self: &Arc<Self>) -> Result<()> {
        {
            let mut g = self.inner.lock().await;
            if g.as_mut().is_some_and(Running::alive) {
                return Ok(());
            }
        }
        // (korat-llm has the GPU: it goes first, and cannot come back until this one runs)
        let mut llm = self.llm.write().await;
        if let Some(h) = llm.take() {
            tracing::info!("stopping korat-llm ({}) for the engine", h.path.display());
            h.engine.stop().await;
        }
        let mut g = self.inner.lock().await;
        if g.as_mut().is_some_and(Running::alive) {
            return Ok(());
        }
        if let Some(r) = g.take() {
            // (a process that ended, its reader not there yet: its values are gone all the same, and it tells nobody else's job that it has)
            let epoch = r.epoch;
            r.end(Duration::ZERO).await;
            let _ = self.epoch.compare_exchange(epoch, epoch + 1, std::sync::atomic::Ordering::SeqCst, std::sync::atomic::Ordering::SeqCst);
        }
        let spec = self.spec.lock().unwrap().clone();
        tracing::info!("starting engine {} (device {})", spec.path.display(), spec.device);
        let mut cmd = command(&spec, &spec.path)?;
        let mut child = cmd
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .map_err(|e| anyhow!("cannot start engine {}: {e}", spec.path.display()))?;
        // Windows: in a job that ends with this process, so the engine cannot outlive a backend that crashed or was
        // ended (on Unix it sees its stdin close and exits)
        #[cfg(windows)]
        if let Some(h) = child.raw_handle() {
            if let Err(e) = crate::win::end_with_this_process(h) {
                tracing::warn!("engine: no job object ({e}): it would outlive this backend if this backend crashed");
            }
        }
        let stdout = child.stdout.take().unwrap();
        let stderr = child.stderr.take().unwrap();
        let mut stdin = child.stdin.take().unwrap();
        let routes = self.routes.clone();
        let tx = self.events.clone();
        let epoch = self.epoch.clone();
        let started = self.epoch();
        let heard = self.heard.clone();
        *heard.lock().unwrap() = Instant::now();
        let reader = tokio::spawn(async move {
            let (mut from, mut buf, mut fatal) = (BufReader::new(stdout), Vec::new(), Value::Null);
            while let Some(line) = next_line(&mut from, &mut buf).await {
                *heard.lock().unwrap() = Instant::now();
                let Ok(v) = serde_json::from_str::<Value>(&line) else {
                    tracing::warn!("engine stdout: {line}");
                    continue;
                };
                // (its last word: no GPU it runs on, a driver it cannot use)
                if v["event"] == "fatal" {
                    fatal = v["message"].clone();
                    tracing::error!("engine: {}", fatal.as_str().unwrap_or(""));
                }
                let id = v["id"].as_str().unwrap_or("").to_string();
                let sent = !id.is_empty() && routes.lock().unwrap().get(&id).map(|s| s.send(v.clone()).is_ok()).unwrap_or(false);
                if !sent {
                    // (an error that names no job, or one that nobody waits for any more)
                    if v["event"] == "error" {
                        tracing::warn!("engine: {}", v["message"].as_str().unwrap_or("an error without a word"));
                    }
                    let _ = tx.send(v);
                }
            }
            // the process is gone: its values with it, and every waiting job fails
            let _ = epoch.compare_exchange(started, started + 1, std::sync::atomic::Ordering::SeqCst, std::sync::atomic::Ordering::SeqCst);
            let exited = json!({"event": "exited", "why": fatal});
            for (_, s) in routes.lock().unwrap().drain() {
                let _ = s.send(exited.clone());
            }
            let _ = tx.send(exited);
            tracing::warn!("engine exited");
        });
        let tx2 = self.events.clone();
        let heard = self.heard.clone();
        tokio::spawn(async move {
            let (mut from, mut buf) = (BufReader::new(stderr), Vec::new());
            while let Some(line) = next_line(&mut from, &mut buf).await {
                *heard.lock().unwrap() = Instant::now();
                tracing::info!(target: "engine", "{line}");
                let _ = tx2.send(json!({"event": "log", "line": line}));
            }
        });
        let mut conf = json!({"cmd": "configure", "id": "boot-configure"});
        merge(&mut conf, &spec.configure);
        let (lines, mut given) = mpsc::unbounded_channel::<String>();
        tokio::spawn(async move {
            while let Some(line) = given.recv().await {
                if stdin.write_all(line.as_bytes()).await.is_err() || stdin.flush().await.is_err() {
                    return;
                }
            }
        });
        lines.send(format!("{conf}\n"))?;
        *g = Some(Running { child, lines, reader, epoch: started });
        drop(llm);
        Ok(())
    }

    /// Send a command and stream its events until a terminal event (done / status / error / cancelled / exited).
    pub async fn run<F>(self: &Arc<Self>, cmd: Value, mut on_event: F) -> Result<Value>
    where
        F: FnMut(&Value),
    {
        let mut b = self.begin(cmd).await?;
        while let Some(ev) = b.rx.recv().await {
            if let Some(end) = b.over(ev, &mut on_event) {
                return end;
            }
        }
        Err(anyhow!("engine event channel closed"))
    }

    /// Sends a job that is waited for later ([`Begun::end`]): those that are sent after it come behind it.
    pub async fn begin(self: &Arc<Self>, cmd: Value) -> Result<Begun> {
        let id = cmd["id"].as_str().unwrap_or_default().to_string();
        if id.is_empty() {
            return Err(anyhow!("engine command without id"));
        }
        // (the process, and that nothing takes it away meanwhile)
        let at_work = loop {
            self.ensure().await?;
            let g = self.at_work.clone().read_owned().await;
            if self.running().await {
                break g;
            }
        };
        let (tx, rx) = mpsc::unbounded_channel();
        self.routes.lock().unwrap().insert(id.clone(), tx);
        let b = Begun { engine: self.clone(), id, rx, left: false, _at_work: at_work };
        self.inner.lock().await.as_ref().ok_or_else(|| anyhow!("engine not running"))?.say(format!("{cmd}\n"))?;
        Ok(b)
    }

    /// The process the engine's values live in (see graph.rs): a new one has none of the old one's.
    pub fn epoch(&self) -> u64 {
        self.epoch.load(std::sync::atomic::Ordering::SeqCst)
    }

    /// Lets go of values of process `epoch` (nothing to do when that process is gone; never starts one).
    pub async fn free_values(&self, ids: Vec<String>, epoch: u64) {
        if ids.is_empty() || epoch != self.epoch() {
            return;
        }
        let mut g = self.inner.lock().await;
        let Some(r) = g.as_mut() else { return };
        if !r.alive() {
            return;
        }
        let _ = r.say(format!("{}\n", json!({"cmd": "free", "id": format!("free-{}", uuid::Uuid::new_v4().simple()), "values": ids})));
    }

    /// Whether the engine has been given a job that has not ended.
    pub fn has(&self, id: &str) -> bool {
        self.routes.lock().unwrap().contains_key(id)
    }

    /// Tells the engine to stop a job; nothing to do where it has none of that name (it is not started for it). An engine that then goes on saying nothing at
    /// all is ended, and starts again with the next job.
    pub async fn cancel(self: &Arc<Self>, id: &str) -> Result<()> {
        if !self.has(id) {
            return Ok(());
        }
        if let Some(r) = self.inner.lock().await.as_ref() {
            r.say(format!("{}\n", json!({"cmd": "cancel", "target": id})))?;
        }
        if self.stopping.lock().unwrap().insert(id.to_owned()) {
            let (me, id, since) = (self.clone(), id.to_owned(), Instant::now());
            tokio::spawn(async move {
                let patience = Duration::from_millis(me.patience.load(std::sync::atomic::Ordering::SeqCst));
                while me.has(&id) {
                    let quiet = me.heard.lock().unwrap().max(since).elapsed();
                    if quiet >= patience {
                        tracing::error!("the engine was told to stop job {id} and has said nothing for {} s: ending it", quiet.as_secs());
                        if let Some(r) = me.inner.lock().await.as_mut() {
                            let _ = r.child.start_kill();
                        }
                        return;
                    }
                    tokio::time::sleep((patience - quiet).min(Duration::from_secs(5))).await;
                }
                me.stopping.lock().unwrap().remove(&id);
            });
        }
        Ok(())
    }

    #[cfg(test)]
    pub fn set_patience(&self, d: Duration) {
        self.patience.store(d.as_millis() as u64, std::sync::atomic::Ordering::SeqCst);
    }

    pub async fn running(&self) -> bool {
        self.inner.lock().await.as_mut().is_some_and(Running::alive)
    }
}

/// (debugging: KORAT_ENGINE_LOG=file gets every command)
fn log_cmd(line: &str) {
    if let Some(p) = std::env::var_os("KORAT_ENGINE_LOG") {
        use std::io::Write as _;
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(p) {
            let _ = f.write_all(line.as_bytes());
        }
    }
}

fn merge(dst: &mut Value, src: &Value) {
    if let (Some(d), Some(s)) = (dst.as_object_mut(), src.as_object()) {
        for (k, v) in s {
            d.insert(k.clone(), v.clone());
        }
    }
}

/// korat-llm: the one beside the engine, else the trunk's.
fn llm_program(engine: &Path) -> PathBuf {
    let beside = engine.with_file_name(crate::home::exe_name("korat-llm"));
    if beside.is_file() { beside } else { crate::home::default_program("korat-llm") }
}

/// Whether a folder of libraries is that of a kernel library for NVIDIA cards.
fn for_nvidia(lib: &Path) -> bool {
    let about = lib.parent().and_then(|m| std::fs::read_to_string(m.join("module.json")).ok());
    about.and_then(|t| serde_json::from_str::<Value>(&t).ok()).is_some_and(|m| m["vendor"] == "nvidia")
}

/// A program of the trunk started as the engine is: the kernel library's and the trunk's libraries first (Windows: the
/// module where it loads korat-gpu.dll from), on the instance's GPU. korat-llm runs this way too.
pub fn command(spec: &EngineSpec, program: &std::path::Path) -> Result<Command> {
    anyhow::ensure!(!spec.path.as_os_str().is_empty(), "this instance has no engine");
    let mut cmd = Command::new(program);
    // (when this process is gone, the engine drops its jobs instead of finishing them)
    cmd.env("KORAT_OWNED", "1");
    #[cfg(unix)]
    if !spec.libs.is_empty() {
        let mut paths = spec.libs.clone();
        paths.extend(std::env::var_os("LD_LIBRARY_PATH").map(|o| std::env::split_paths(&o).collect::<Vec<_>>()).unwrap_or_default());
        cmd.env("LD_LIBRARY_PATH", std::env::join_paths(paths)?);
    }
    #[cfg(windows)]
    {
        if let Some(m) = &spec.gpu_module {
            cmd.env("KORAT_GPU_MODULE", m);
        }
        if !spec.libs.is_empty() {
            let mut paths = spec.libs.clone();
            paths.extend(std::env::var_os("PATH").map(|o| std::env::split_paths(&o).collect::<Vec<_>>()).unwrap_or_default());
            cmd.env("PATH", std::env::join_paths(paths)?);
        }
        // (a console program started by a backend that has no console would get a console window of its own)
        cmd.creation_flags(crate::win::CREATE_NO_WINDOW);
    }
    // the GPU: Linux hides the other AMD ones from the engine's runtime; on Windows HIP_VISIBLE_DEVICES counts every AMD GPU
    // (the CPU's integrated one too) while the runtime lists only those it supports, and an NVIDIA card of another
    // generation may lie beside the one there is a module for: there the engine picks by its own count of the GPUs its
    // module has code for (NVIDIA's driver lists them by speed unless told to go by the bus, as nvidia-smi does)
    if spec.device >= 0 {
        let nvidia = cfg!(unix) && spec.libs.iter().any(|l| for_nvidia(l));
        if nvidia {
            cmd.env("CUDA_DEVICE_ORDER", "PCI_BUS_ID");
        }
        cmd.env(if cfg!(windows) || nvidia { "KORAT_DEVICE" } else { "HIP_VISIBLE_DEVICES" }, spec.device.to_string());
    }
    Ok(cmd)
}
