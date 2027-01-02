//! Local administration over a Unix socket (mode 0600, only this machine's user; on Windows a named pipe only this user
//! and SYSTEM can open, local clients only), and the `korat-serve ctl` client that talks to it (run it on the machine,
//! e.g. over ssh): switching the running instance to a setup (into its queue, as the local interface does), its
//! process settings (mode, max_active, ...), freeing GPU memory, asking it to shut down. The inference API has no way
//! to do any of this.

use crate::instance::{self, Instance, Mode};
use crate::models;
use crate::queue::Work;
use crate::state::App;
use anyhow::{anyhow, bail, Context, Result};
use axum::{
    extract::{Query, State},
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

type St = State<Arc<App>>;

struct AdminError(anyhow::Error);
impl IntoResponse for AdminError {
    fn into_response(self) -> Response {
        (StatusCode::BAD_REQUEST, Json(json!({"error": format!("{:#}", self.0)}))).into_response()
    }
}
impl<E: Into<anyhow::Error>> From<E> for AdminError {
    fn from(e: E) -> Self {
        AdminError(e.into())
    }
}

pub fn router(app: Arc<App>) -> Router {
    if app.inst().no_engine {
        return Router::new()
            .route("/instance", get(show))
            .route("/models", get(list_models))
            .route("/shutdown", post(shutdown))
            .with_state(app);
    }
    Router::new()
        .route("/instance", get(show).post(change))
        .route("/switch", post(switch))
        .route("/reload", post(reload))
        .route("/models", get(list_models))
        .route("/unload", post(unload))
        .route("/restart-engine", post(restart_engine))
        .route("/shutdown", post(shutdown))
        .with_state(app)
}

/// Set when the admin socket is asked to shut the instance down (POST /shutdown): main.rs then does what it does on
/// SIGTERM / ^C.
pub static SHUTDOWN: tokio::sync::Notify = tokio::sync::Notify::const_new();

/// POST /shutdown: the instance exits as on SIGTERM (stops taking connections, gives running requests a few seconds,
/// stops the engine). `korat-serve stop` uses it on Windows, which has no SIGTERM.
async fn shutdown() -> Json<Value> {
    tracing::info!("shutdown asked for on the admin socket");
    SHUTDOWN.notify_one();
    Json(json!({"shutting_down": true}))
}

/// Removes the admin socket file when the instance stops (a named pipe goes with its last handle).
pub fn remove_socket(sock: &Path) {
    #[cfg(unix)]
    let _ = std::fs::remove_file(sock);
    #[cfg(windows)]
    let _ = sock;
}

#[cfg(unix)]
pub async fn serve(app: Arc<App>, sock: &Path) -> Result<()> {
    if let Some(dir) = sock.parent() {
        std::fs::create_dir_all(dir)?;
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700));
    }
    let _ = std::fs::remove_file(sock);
    let listener = tokio::net::UnixListener::bind(sock).with_context(|| format!("binding {}", sock.display()))?;
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(sock, std::fs::Permissions::from_mode(0o600))?;
    }
    tracing::info!("admin socket {}", sock.display());
    axum::serve(listener, router(app)).await?;
    Ok(())
}

/// Windows: the admin interface on a named pipe (`sock` is its name, \\.\pipe\korat-<name>), see win::pipe_server.
#[cfg(windows)]
pub async fn serve(app: Arc<App>, sock: &Path) -> Result<()> {
    let name = sock.as_os_str().to_owned();
    let first = crate::win::pipe_server(&name, true)
        .with_context(|| format!("creating the admin pipe {} (taken: does the instance run already?)", sock.display()))?;
    tracing::info!("admin pipe {}", sock.display());
    axum::serve(PipeListener { name, next: Some(first) }, router(app)).await?;
    Ok(())
}

/// The admin pipe's connections, one pipe instance each: the next instance is created as soon as one is connected,
/// before it is served, so a client always finds one free and clients are served side by side.
#[cfg(windows)]
struct PipeListener {
    name: std::ffi::OsString,
    next: Option<tokio::net::windows::named_pipe::NamedPipeServer>,
}

#[cfg(windows)]
impl axum::serve::Listener for PipeListener {
    type Io = tokio::net::windows::named_pipe::NamedPipeServer;
    type Addr = String;

    async fn accept(&mut self) -> (Self::Io, Self::Addr) {
        loop {
            let pipe = match self.next.take() {
                Some(p) => p,
                None => match crate::win::pipe_server(&self.name, false) {
                    Ok(p) => p,
                    Err(e) => {
                        tracing::warn!("admin pipe: {e}");
                        tokio::time::sleep(std::time::Duration::from_secs(1)).await;
                        continue;
                    }
                },
            };
            match pipe.connect().await {
                Ok(()) => {
                    self.next = crate::win::pipe_server(&self.name, false).map_err(|e| tracing::warn!("admin pipe: {e}")).ok();
                    return (pipe, self.name.to_string_lossy().into_owned());
                }
                // (a client that left before it was taken: a new instance waits, made before this one goes so that the
                // name is never free for another process to take)
                Err(e) => {
                    tracing::debug!("admin pipe: {e}");
                    self.next = crate::win::pipe_server(&self.name, false).map_err(|e| tracing::warn!("admin pipe: {e}")).ok();
                    drop(pipe);
                    tokio::time::sleep(std::time::Duration::from_millis(20)).await;
                }
            }
        }
    }

    fn local_addr(&self) -> std::io::Result<Self::Addr> {
        Ok(self.name.to_string_lossy().into_owned())
    }
}

async fn show(State(app): St) -> Json<Value> {
    let inst = app.inst();
    Json(json!({"config_path": app.config_path, "instance": inst, "queued": app.queue.waiting(),
                "admin_socket": inst.admin_socket(), "pid": std::process::id(), "version": crate::home::VERSION,
                "exe": std::env::current_exe().ok(), "engine": (!inst.no_engine).then(|| inst.engine_path()),
                "module": (!inst.no_engine).then(|| crate::home::engine_module(None, !inst.engine.as_os_str().is_empty(), crate::home::wanted_module().as_deref()).ok().flatten().map(|(id, _)| id))}))
}

/// New process settings, applied in the queue's order (after the jobs before them).
async fn apply(app: &Arc<App>, inst: Instance, persist: bool, dry_run: bool) -> Result<Value> {
    if dry_run {
        return Ok(json!({"dry_run": true, "instance": inst}));
    }
    let (tx, rx) = tokio::sync::oneshot::channel();
    let id = format!("settings-{}", uuid::Uuid::new_v4());
    app.queue.push(vec![(id, Work::Settings(inst, persist, tx))]);
    rx.await.map_err(|_| anyhow!("the queue stopped"))?
}

/// A job of the queue, waited for: its result, or its error.
async fn queued(app: &Arc<App>, kind: &str, work: Work) -> Result<Value> {
    let (id, mut rx) = app.new_job(kind);
    app.queue.push(vec![(id, work)]);
    loop {
        match rx.recv().await {
            Ok(ev) => match ev["event"].as_str() {
                Some("done") => return Ok(ev),
                Some("error" | "cancelled") => bail!("{}", ev["message"].as_str().unwrap_or("failed")),
                _ => {}
            },
            Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
            Err(_) => bail!("the job vanished"),
        }
    }
}

/// POST /switch {setup}: what follows in the queue runs on it.
async fn switch(State(app): St, Json(body): Json<Value>) -> Result<Json<Value>, AdminError> {
    let setup: crate::studio::Setup = serde_json::from_value(body.get("setup").cloned().unwrap_or(body.clone()))?;
    Ok(Json(queued(&app, "sw", Work::Switch(setup)).await?))
}

fn as_str(v: &Value) -> Result<String> {
    Ok(match v {
        Value::String(s) => s.clone(),
        Value::Number(n) => n.to_string(),
        Value::Bool(b) => b.to_string(),
        _ => bail!("expected a value, got {v}"),
    })
}

/// Changes on top of the running instance's process settings, e.g. {"mode": "concurrent", "max_active": 4,
/// "persist": true}. Models are not settings: they are switched (`switch`).
pub fn edit(mut d: Instance, body: &Value) -> Result<Instance> {
    let Some(o) = body.as_object() else { bail!("expected a JSON object") };
    for (k, v) in o {
        match k.as_str() {
            "persist" | "dry_run" => {}
            "mode" => {
                d.mode = match as_str(v)?.as_str() {
                    "single" => Mode::Single,
                    "concurrent" => Mode::Concurrent,
                    m => bail!("mode must be single or concurrent, not {m}"),
                }
            }
            "max_active" => d.max_active = as_str(v)?.parse()?,
            "max_batch_rows" => d.max_batch_rows = as_str(v)?.parse()?,
            "max_queue" => d.max_queue = as_str(v)?.parse()?,
            "device" => d.device = as_str(v)?.parse()?,
            "engine" => d.engine = as_str(v)?.into(),
            "api_key" => d.api_key = as_str(v)?,
            "model_paths" | "model_dirs" => {
                // a list, or paths with commas between ([] or "": the home's models/)
                d.model_paths = match v {
                    Value::Array(a) => a.iter().map(as_str).collect::<Result<Vec<_>>>()?,
                    v => as_str(v)?.split(',').map(str::to_owned).collect(),
                };
                d.model_paths = d.model_paths.iter().map(|p| p.trim().to_owned()).filter(|p| !p.is_empty()).collect();
                d.model_dirs = None;
                if let Some(missing) = d.dirs().roots.iter().find(|p| !d.model_paths.is_empty() && !p.is_dir()) {
                    bail!("model directory {} is not on this machine", missing.display());
                }
            }
            "task" | "dit" | "te" | "vae" | "loras" | "pe" | "defaults" => bail!("{k} is not a setting: models are switched (ctl <name> switch dit=... )"),
            _ => bail!("unknown setting {k}"),
        }
    }
    Ok(d)
}

async fn change(State(app): St, Json(body): Json<Value>) -> Result<Json<Value>, AdminError> {
    let d = edit(app.inst(), &body)?;
    let persist = body.get("persist").and_then(|v| v.as_bool()).unwrap_or(true);
    let dry = body.get("dry_run").and_then(|v| v.as_bool()).unwrap_or(false);
    Ok(Json(apply(&app, d, persist, dry).await?))
}

async fn reload(State(app): St) -> Result<Json<Value>, AdminError> {
    let d = Instance::load(&app.config_path)?;
    Ok(Json(apply(&app, d, false, false).await?))
}

async fn list_models(State(app): St, Query(q): Query<HashMap<String, String>>) -> Json<Value> {
    let dirs = app.inst().dirs();
    let kinds: Vec<String> = match q.get("kind") {
        Some(k) => vec![k.clone()],
        None => models::KINDS.iter().map(|s| s.to_string()).collect(),
    };
    let fam = q.get("family").cloned();
    let out = tokio::task::spawn_blocking(move || models_json(&dirs, &kinds, fam.as_deref())).await.unwrap_or(Value::Null);
    Json(out)
}

/// The model files by role (classified from their headers, whatever directory they are in): diffusion_models =
/// DiTs, text_encoders, vae (incl. the audio VAE), loras, audio_encoders; `family` narrows to one family (and the
/// text encoders and VAEs it takes); `dirs` = the model directories.
pub fn models_json(dirs: &models::ModelDirs, kinds: &[String], family: Option<&str>) -> Value {
    let all = models::catalog(dirs);
    let mut out = serde_json::Map::new();
    for kind in kinds.iter().map(String::as_str) {
        if kind == "llm" {
            // (language model folders for korat-llm: no family)
            let list: Vec<Value> = if family.is_some() {
                Vec::new()
            } else {
                dirs.llm_folders()
                    .into_iter()
                    .map(|(folder, dir, name)| {
                        let (bytes, format) = models::llm_folder_info(&dir.join(&name));
                        let mut v = json!({"name": name, "folder": folder, "dir": dir, "bytes": bytes, "role": "llm", "family": "", "family_name": "", "format": format});
                        crate::packing::say(&dir.join(&name), &mut v);
                        // (what it can do, or why it does not run)
                        if let (Some(v), Value::Object(is)) = (v.as_object_mut(), crate::llm::describe(&dir.join(&name))) {
                            v.extend(is);
                        }
                        v
                    })
                    .collect()
            };
            out.insert(kind.to_string(), json!(list));
            continue;
        }
        let list: Vec<Value> = all
            .iter()
            .filter(|e| models::kind_of(e.info.role) == kind)
            .filter(|e| {
                family.is_none_or(|w| korat_pictures::instance::goes_with(w, e.info.role, e.info.family))
            })
            .map(|e| {
                let mut v = json!(e);
                crate::packing::say(&e.dir.join(&e.name), &mut v);
                v["family_name"] = json!(match e.info.family {
                    "" => "",
                    // (a text encoder serves several families: named for what it is)
                    f if e.info.role == "te" => instance::te_name(f),
                    f => instance::family_name(f),
                });
                if let Some(f) = korat_pictures::instance::listed_as(e.info.family) {
                    v["family"] = json!(f);
                }
                if e.info.role == "dit" {
                    v["tasks"] = json!(instance::family_tasks(e.info.family));
                }
                if e.info.role == "speech" {
                    v["can"] = crate::speech::can(&e.dir.join(&e.name), &e.info);
                }
                if e.info.role == "music" {
                    v["can"] = crate::music::can(&e.dir.join(&e.name), &e.info);
                }
                if e.info.role == "te" {
                    v["extra"] = json!({"pe": e.info.pe});
                    // (a language model: as llm::describe says it of a folder)
                    if e.info.pe {
                        v["thinks"] = json!(e.info.thinks);
                        v["efforts"] = if e.info.thinks { json!(["off", "high"]) } else { json!([]) };
                    }
                }
                v
            })
            .collect();
        out.insert(kind.to_string(), json!(list));
    }
    if kinds.len() > 1 {
        out.insert("dirs".into(), json!(dirs.roots));
        out.insert("folders".into(), json!(models::FOLDERS.iter().map(|k| (k.to_string(), json!(dirs.folders(k)))).collect::<serde_json::Map<_, _>>()));
    }
    Value::Object(out)
}

async fn unload(State(app): St, Json(body): Json<Value>) -> Result<Json<Value>, AdminError> {
    let what = body.get("what").and_then(|v| v.as_str()).unwrap_or("all").to_string();
    Ok(Json(queued(&app, "free", Work::Free(what)).await?))
}

async fn restart_engine(State(app): St) -> Result<Json<Value>, AdminError> {
    let mut v = queued(&app, "engine", Work::StopEngine).await?;
    v["note"] = json!("the engine starts again with the next job");
    Ok(Json(v))
}

// ------------------------------------------------------------------ client (korat-serve ctl)

/// Windows: opens the admin pipe (waiting a little while all its instances are taken).
#[cfg(windows)]
async fn open_pipe(sock: &Path) -> std::io::Result<tokio::net::windows::named_pipe::NamedPipeClient> {
    let t = std::time::Instant::now();
    loop {
        match tokio::net::windows::named_pipe::ClientOptions::new().open(sock) {
            Err(e) if e.raw_os_error() == Some(crate::win::ERROR_PIPE_BUSY as i32) && t.elapsed() < std::time::Duration::from_secs(5) => {
                tokio::time::sleep(std::time::Duration::from_millis(50)).await
            }
            r => return r,
        }
    }
}

/// One HTTP/1.1 request over the admin socket.
pub async fn request(sock: &Path, method: &str, path: &str, body: Option<&Value>) -> Result<(u16, Value)> {
    #[cfg(unix)]
    let mut s = tokio::net::UnixStream::connect(sock)
        .await
        .with_context(|| format!("connecting to {} (is the instance running?)", sock.display()))?;
    #[cfg(windows)]
    let mut s = open_pipe(sock).await.with_context(|| format!("connecting to {} (is the instance running?)", sock.display()))?;
    let b = body.map(|v| v.to_string()).unwrap_or_default();
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{b}",
        b.len()
    );
    s.write_all(req.as_bytes()).await?;
    let mut resp = Vec::new();
    #[cfg(unix)]
    s.read_to_end(&mut resp).await?;
    // (the server closing its end shows as a broken pipe once the response is read)
    #[cfg(windows)]
    {
        let mut buf = [0u8; 8192];
        loop {
            match s.read(&mut buf).await {
                Ok(0) => break,
                Ok(n) => resp.extend_from_slice(&buf[..n]),
                Err(e) if !resp.is_empty() && e.kind() == std::io::ErrorKind::BrokenPipe => break,
                Err(e) => return Err(e.into()),
            }
        }
    }
    let text = String::from_utf8_lossy(&resp);
    let (head, body) = text.split_once("\r\n\r\n").ok_or_else(|| anyhow!("bad response from the admin socket"))?;
    let code: u16 = head.split_whitespace().nth(1).and_then(|c| c.parse().ok()).unwrap_or(0);
    // chunked bodies: strip the chunk sizes
    let body = if head.to_ascii_lowercase().contains("transfer-encoding: chunked") {
        let mut out = String::new();
        let mut rest = body;
        while let Some((size, tail)) = rest.split_once("\r\n") {
            let n = usize::from_str_radix(size.trim(), 16).unwrap_or(0);
            if n == 0 || tail.len() < n {
                break;
            }
            out.push_str(&tail[..n]);
            rest = tail[n..].trim_start_matches("\r\n");
        }
        out
    } else {
        body.to_string()
    };
    Ok((code, serde_json::from_str(&body).unwrap_or(Value::String(body))))
}

const USAGE: &str = "usage: korat-serve ctl <instance name | socket path> <command>
  show                                  settings, jobs queued, engine
  switch dit=<file> [task=T] [te=<file>] [vae=<file>] [lora=<file>]... [pe=<file>]
                                        queue a switch: the jobs after it run on these models (what a family needs
                                        besides its DiT is found when left out); waits for it
  set key=value ...                     process settings of the running instance, e.g. set mode=concurrent max_active=4,
                                        set model_paths=~/ComfyUI/models,/data/models (each must be there)
                                        (saved to the instance file; --no-persist: only until restart;
                                         --dry-run: only check)
  models [kind] [family]                the model files by role, classified from their headers
                                        (kind: diffusion_models | text_encoders | vae | loras | other)
  unload [all|te|dit|vae|cache]         free GPU memory, in the queue's order (models load again on demand)
  reload                                re-read the instance file
  restart-engine                        stop the engine process (it starts with the next job)
  shutdown                              stop the instance (as SIGTERM does; `korat-serve stop` uses it on Windows)";

pub async fn ctl(args: &[String]) -> Result<()> {
    if args.len() < 2 {
        println!("{USAGE}");
        return Ok(());
    }
    let target = &args[0];
    let sock = if instance::is_socket_path(target) { std::path::PathBuf::from(target) } else { instance::default_socket(target) };
    let mut persist = true;
    let mut dry = false;
    let rest: Vec<&String> = args[2..]
        .iter()
        .filter(|a| match a.as_str() {
            "--no-persist" => { persist = false; false }
            "--dry-run" => { dry = true; false }
            _ => true,
        })
        .collect();
    let kv = |items: &[&String]| -> Result<serde_json::Map<String, Value>> {
        let mut m = serde_json::Map::new();
        for it in items {
            let (k, v) = it.split_once('=').ok_or_else(|| anyhow!("expected key=value, got {it}"))?;
            // JSON lists / objects as such (defaults={"steps": 20}), everything else as text
            let val = if v.starts_with('[') || v.starts_with('{') { serde_json::from_str(v).unwrap_or(json!(v)) } else { json!(v) };
            m.insert(k.to_string(), val);
        }
        Ok(m)
    };
    let (method, path, body): (&str, String, Option<Value>) = match args[1].as_str() {
        "show" | "status" => ("GET", "/instance".into(), None),
        "set" => {
            let mut m = kv(&rest)?;
            m.insert("persist".into(), json!(persist));
            m.insert("dry_run".into(), json!(dry));
            ("POST", "/instance".into(), Some(Value::Object(m)))
        }
        "switch" => {
            let mut models = serde_json::Map::new();
            let mut setup = json!({});
            let mut loras = Vec::new();
            for it in &rest {
                let (k, v) = it.split_once('=').ok_or_else(|| anyhow!("expected key=value, got {it}"))?;
                match k {
                    "task" | "pe" => setup[k] = json!(v),
                    "lora" | "loras" => loras.extend(v.split(',').filter(|x| !x.is_empty()).map(|x| json!(x))),
                    "dit" | "te" | "vae" | "audio_vae" | "upscaler" => {
                        models.insert(k.to_owned(), json!(v));
                    }
                    _ => bail!("switch takes dit, te, vae, audio_vae, upscaler, task, lora, pe (not {k})"),
                }
            }
            setup["models"] = Value::Object(models);
            setup["loras"] = json!(loras);
            ("POST", "/switch".into(), Some(json!({"setup": setup})))
        }
        "models" => {
            let mut q = Vec::new();
            if let Some(k) = rest.first() {
                q.push(format!("kind={k}"));
            }
            if let Some(f) = rest.get(1) {
                q.push(format!("family={f}"));
            }
            ("GET", format!("/models{}{}", if q.is_empty() { "" } else { "?" }, q.join("&")), None)
        }
        "unload" => ("POST", "/unload".into(), Some(json!({"what": rest.first().map(|s| s.as_str()).unwrap_or("all")}))),
        "reload" => ("POST", "/reload".into(), Some(json!({}))),
        "restart-engine" => ("POST", "/restart-engine".into(), Some(json!({}))),
        "shutdown" => ("POST", "/shutdown".into(), Some(json!({}))),
        _ => {
            println!("{USAGE}");
            return Ok(());
        }
    };
    let (code, v) = request(&sock, method, &path, body.as_ref()).await?;
    println!("{}", serde_json::to_string_pretty(&v)?);
    if code >= 400 {
        std::process::exit(1);
    }
    Ok(())
}
