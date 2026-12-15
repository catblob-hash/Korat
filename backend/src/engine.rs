//! The korat-engine child process (JSON lines over stdin / stdout), restarted when it dies. Events are routed to the
//! job that sent the command (per-job channels: a busy engine streams thousands of step events).
//!
//! An instance's text generation on a language model folder runs on korat-llm (llm.rs) instead, started here on
//! demand. The two never hold the GPU at once: korat-llm starts with the engine process stopped, and the engine
//! process starts with korat-llm stopped (each frees all of its GPU memory by ending), as ComfyUI unloads one model
//! for another. korat-llm stays up between uses until the engine is needed.

use anyhow::{anyhow, Result};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, Command};
use tokio::sync::{broadcast, mpsc, Mutex, OwnedMutexGuard};

use crate::llm::LlmEngine;

#[derive(Clone, Debug, PartialEq)]
pub struct EngineSpec {
    pub path: PathBuf,
    /// folders put first on the engine's LD_LIBRARY_PATH: its GPU module's lib/, the trunk's lib/ (Windows: on its PATH,
    /// the trunk's lib\ only)
    pub libs: Vec<PathBuf>,
    /// Windows: the GPU module's lib\ (KORAT_GPU_MODULE: the engine loads korat-gpu.dll from there itself); None on Unix,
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
    llm: Arc<Mutex<Option<LlmHeld>>>,
}

/// korat-llm on a model, sized for sequences of up to `ctx` tokens.
pub struct LlmHeld {
    pub path: PathBuf,
    pub ctx: u32,
    /// its options beyond --ctx (precision, speed-ups: llm::llm_args)
    pub args: Vec<String>,
    pub engine: Arc<LlmEngine>,
}

/// korat-llm for as long as it is held: the engine process cannot start meanwhile.
pub struct LlmLease {
    _gpu: OwnedMutexGuard<Option<LlmHeld>>,
    pub engine: Arc<LlmEngine>,
}

/// The shortest context korat-llm is started with (its own default).
const LLM_MIN_CTX: u32 = 8192;

struct Running {
    child: Child,
    stdin: ChildStdin,
    /// the epoch it ran in
    epoch: u64,
}

impl Engine {
    pub fn new(spec: EngineSpec) -> Arc<Self> {
        let (tx, _) = broadcast::channel(1024);
        Arc::new(Self { spec: std::sync::Mutex::new(spec), inner: Mutex::new(None), routes: Default::default(), events: tx, epoch: Default::default(), llm: Default::default() })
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
        if let Some(mut r) = g.take() {
            let _ = r.stdin.write_all(b"{\"cmd\":\"quit\"}\n").await;
            let _ = tokio::time::timeout(std::time::Duration::from_secs(10), r.child.wait()).await;
            let _ = r.child.kill().await;
        }
    }

    /// Stops korat-llm, if it runs.
    pub async fn stop_llm(&self) {
        if let Some(h) = self.llm.lock().await.take() {
            tracing::info!("stopping korat-llm ({})", h.path.display());
            h.engine.stop().await;
        }
    }

    /// korat-llm on `model` with `args` (llm::llm_args) for sequences of `need_ctx` tokens: the one running if it fits
    /// (the same model and options), else (the engine process stopped, another korat-llm too) a new one, with a context
    /// of the next power of two from 8192. Held until the lease drops. `loading` is called when it has to start.
    pub async fn llm(self: &Arc<Self>, model: &Path, args: &[String], need_ctx: u32, loading: impl FnOnce()) -> Result<LlmLease> {
        let mut g = self.llm.clone().lock_owned().await;
        let fits = g.as_ref().is_some_and(|h| h.path == model && h.args == args && h.ctx >= need_ctx && h.engine.alive());
        if !fits {
            loading();
            if let Some(h) = g.take() {
                tracing::info!("stopping korat-llm ({}) for {}", h.path.display(), model.display());
                h.engine.stop().await;
            }
            // (the engine's GPU memory back first: its values go with it, as when it restarts)
            self.stop().await;
            let spec = self.spec.lock().unwrap().clone();
            let program = llm_program(&spec.path);
            let ctx = need_ctx.max(LLM_MIN_CTX).next_power_of_two();
            tracing::info!("starting korat-llm {} on {} (ctx {ctx}{}{})", program.display(), model.display(), if args.is_empty() { "" } else { " " }, args.join(" "));
            let mut all = vec!["--ctx".to_owned(), ctx.to_string()];
            all.extend_from_slice(args);
            let engine = LlmEngine::start(&spec, &program, model, None, &all, false).await?;
            *g = Some(LlmHeld { path: model.to_owned(), ctx, args: args.to_vec(), engine });
        }
        let engine = g.as_ref().map(|h| h.engine.clone()).ok_or_else(|| anyhow!("korat-llm is not running"))?;
        Ok(LlmLease { _gpu: g, engine })
    }

    async fn ensure(self: &Arc<Self>) -> Result<()> {
        {
            let mut g = self.inner.lock().await;
            if let Some(r) = g.as_mut() {
                if r.child.try_wait()?.is_none() {
                    return Ok(());
                }
            }
        }
        // (korat-llm has the GPU: it goes first, and cannot come back until this one runs)
        let mut llm = self.llm.lock().await;
        if let Some(h) = llm.take() {
            tracing::info!("stopping korat-llm ({}) for the engine", h.path.display());
            h.engine.stop().await;
        }
        let mut g = self.inner.lock().await;
        if let Some(r) = g.as_mut() {
            if r.child.try_wait()?.is_none() {
                return Ok(());
            }
            // (a process that ended, its reader not there yet: its values are gone all the same)
            let _ = self.epoch.compare_exchange(r.epoch, r.epoch + 1, std::sync::atomic::Ordering::SeqCst, std::sync::atomic::Ordering::SeqCst);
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
        tokio::spawn(async move {
            let mut lines = BufReader::new(stdout).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                let Ok(v) = serde_json::from_str::<Value>(&line) else {
                    tracing::warn!("engine stdout: {line}");
                    continue;
                };
                let id = v["id"].as_str().unwrap_or("").to_string();
                let sent = !id.is_empty() && routes.lock().unwrap().get(&id).map(|s| s.send(v.clone()).is_ok()).unwrap_or(false);
                if !sent {
                    let _ = tx.send(v);
                }
            }
            // the process is gone: its values with it, and every waiting job fails
            let _ = epoch.compare_exchange(started, started + 1, std::sync::atomic::Ordering::SeqCst, std::sync::atomic::Ordering::SeqCst);
            let exited = json!({"event": "exited"});
            for (_, s) in routes.lock().unwrap().drain() {
                let _ = s.send(exited.clone());
            }
            let _ = tx.send(exited);
            tracing::warn!("engine exited");
        });
        let tx2 = self.events.clone();
        tokio::spawn(async move {
            let mut lines = BufReader::new(stderr).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                tracing::info!(target: "engine", "{line}");
                let _ = tx2.send(json!({"event": "log", "line": line}));
            }
        });
        let mut conf = json!({"cmd": "configure", "id": "boot-configure"});
        merge(&mut conf, &spec.configure);
        let mut line = serde_json::to_string(&conf)?;
        line.push('\n');
        stdin.write_all(line.as_bytes()).await?;
        *g = Some(Running { child, stdin, epoch: started });
        drop(llm);
        Ok(())
    }

    async fn send(self: &Arc<Self>, cmd: &Value) -> Result<()> {
        self.ensure().await?;
        let mut g = self.inner.lock().await;
        let r = g.as_mut().ok_or_else(|| anyhow!("engine not running"))?;
        let mut line = serde_json::to_string(cmd)?;
        line.push('\n');
        log_cmd(&line);
        r.stdin.write_all(line.as_bytes()).await?;
        r.stdin.flush().await?;
        Ok(())
    }

    /// Send a command and stream its events until a terminal event (done / status / error / cancelled / exited).
    pub async fn run<F>(self: &Arc<Self>, cmd: Value, mut on_event: F) -> Result<Value>
    where
        F: FnMut(&Value),
    {
        let id = cmd["id"].as_str().unwrap_or_default().to_string();
        if id.is_empty() {
            return Err(anyhow!("engine command without id"));
        }
        let (tx, mut rx) = mpsc::unbounded_channel();
        self.routes.lock().unwrap().insert(id.clone(), tx);
        struct Unroute(Arc<std::sync::Mutex<HashMap<String, mpsc::UnboundedSender<Value>>>>, String);
        impl Drop for Unroute {
            fn drop(&mut self) {
                self.0.lock().unwrap().remove(&self.1);
            }
        }
        let _unroute = Unroute(self.routes.clone(), id.clone());
        self.send(&cmd).await?;
        while let Some(ev) = rx.recv().await {
            match ev["event"].as_str().unwrap_or("") {
                "exited" => return Err(anyhow!("engine process exited (crash?) while running job {id}")),
                "done" | "status" => return Ok(ev),
                "error" => return Err(anyhow!("{}", ev["message"].as_str().unwrap_or("engine error"))),
                "cancelled" => return Err(anyhow!("cancelled")),
                _ => on_event(&ev),
            }
        }
        Err(anyhow!("engine event channel closed"))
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
        if !matches!(r.child.try_wait(), Ok(None)) {
            return;
        }
        let cmd = json!({"cmd": "free", "id": format!("free-{}", uuid::Uuid::new_v4().simple()), "values": ids});
        let mut line = cmd.to_string();
        line.push('\n');
        log_cmd(&line);
        let _ = r.stdin.write_all(line.as_bytes()).await;
        let _ = r.stdin.flush().await;
    }

    pub async fn cancel(self: &Arc<Self>, id: &str) -> Result<()> {
        self.send(&json!({"cmd": "cancel", "target": id})).await
    }

    pub async fn running(&self) -> bool {
        let mut g = self.inner.lock().await;
        match g.as_mut() {
            Some(r) => matches!(r.child.try_wait(), Ok(None)),
            None => false,
        }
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

/// A program of the trunk started as the engine is: the GPU module's and the trunk's libraries first (Windows: the
/// module where it loads korat-gpu.dll from), on the instance's GPU. korat-llm runs this way too.
pub fn command(spec: &EngineSpec, program: &std::path::Path) -> Result<Command> {
    let mut cmd = Command::new(program);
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
    // the GPU: Linux hides the others from the engine's runtime; on Windows HIP_VISIBLE_DEVICES counts every AMD GPU
    // (the CPU's integrated one too) while the runtime lists only those it supports, so the engine picks by its own
    // count of the GPUs its module has code for
    if spec.device >= 0 {
        #[cfg(unix)]
        cmd.env("HIP_VISIBLE_DEVICES", spec.device.to_string());
        #[cfg(windows)]
        cmd.env("KORAT_DEVICE", spec.device.to_string());
    }
    Ok(cmd)
}
