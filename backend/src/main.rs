//! korat-serve: one instance of the backend on one GPU (instance.rs). Two layers of requests share one ordered queue
//! (queue.rs): the local interface on a loopback address (studio.rs, reached over an ssh tunnel) and the admin socket
//! (admin.rs) switch the models, the inference API (api.rs; served on the loopback address too) runs jobs on them.
//!
//!   korat-serve <instance.toml>                   run
//!   korat-serve serve <model> [options]           serve one model over the OpenAI / Anthropic API, as `vllm serve`
//!                                                 (serve.rs)
//!   korat-serve ctl <name | socket> <command>     administer a running instance (see `korat-serve ctl x help`)
//!   korat-serve models                            the model files of the model folder, by role
//!   korat-serve ls | new | start | stop | rm | log | use | gc | link | version
//!                                                 the instances of this machine, for a front end that only logs in
//!                                                 (see home.rs)

mod accel;
mod admin;
mod api;
mod instance;
mod engine;
mod graph;
mod home;
mod images;
mod jobs;
mod llm;
mod models;
mod openai;
mod pe;
mod precision;
mod prompt;
mod queue;
mod serve;
mod state;
mod studio;
#[cfg(windows)]
mod win;

use anyhow::{bail, Context, Result};
use instance::Instance;
use engine::Engine;
use serde_json::json;
use state::App;
use std::path::PathBuf;
use std::sync::Arc;

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()))
        .with_writer(std::io::stderr)
        .init();
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(|s| s.as_str()) {
        Some("ctl") => return admin::ctl(&args[2..]).await,
        Some("ls") => return home::ls(&args[2..]).await,
        Some("new") => return home::new(&args[2..]).await,
        Some("start") => return home::start(&args[2..]).await,
        Some("stop") => return home::stop(&args[2..]).await,
        Some("rm") => return home::rm(&args[2..]).await,
        Some("log") => return home::log(&args[2..]).await,
        Some("use") => return home::use_backend(&args[2..]).await,
        Some("gc") => return home::gc(&args[2..]).await,
        Some("link") => return home::link(&args[2..]),
        Some("version" | "--version") => return home::version(),
        Some("models") => {
            // models [<instance> | --model-dir DIR ...]: the files of an instance's model directories, or of these
            let rest = &args[2..];
            let d = match rest.first().map(String::as_str) {
                Some("--model-dir") => Instance { model_paths: rest.chunks(2).filter(|c| c[0] == "--model-dir").filter_map(|c| c.get(1).cloned()).collect(), ..Instance::default() },
                Some(name) => Instance::load(&home::find_config(name).await?)?,
                None => Instance::default(),
            };
            let kinds: Vec<String> = models::KINDS.iter().map(|s| s.to_string()).collect();
            println!("{}", serde_json::to_string_pretty(&admin::models_json(&d.dirs(), &kinds, None))?);
            return Ok(());
        }
        Some("--moss-tokens") if args.len() >= 4 => {
            // debug: korat-serve --moss-tokens <qwen35 tokenizer.json> <prompt>
            let p = prompt::Prompter::load(std::path::Path::new(&args[2]))?;
            println!("{}", json!({"tokens": p.moss_tokens(&args[3], &[])?}));
            return Ok(());
        }
        Some("--te-tokens") if args.len() >= 6 => {
            // debug: korat-serve --te-tokens <tokenizer.json> <prompt> <w> <h>
            let p = prompt::Prompter::load(std::path::Path::new(&args[2]))?;
            let (t, drop) = p.te_tokens(&args[3], &[(args[4].parse()?, args[5].parse()?)])?;
            println!("{}", json!({"tokens": t, "drop": drop}));
            return Ok(());
        }
        Some("--krea-tokens") if args.len() >= 4 => {
            // debug: korat-serve --krea-tokens <qwen3vl tokenizer.json> <prompt>
            let p = prompt::Prompter::load(std::path::Path::new(&args[2]))?;
            let (t, drop) = p.krea_tokens(&args[3])?;
            println!("{}", json!({"tokens": t, "drop": drop}));
            return Ok(());
        }
        // (serve <instance.toml>: an instance; serve <model> [options]: one model, as vLLM)
        Some("serve") if args.len() == 3 && args[2].ends_with(".toml") && std::path::Path::new(&args[2]).is_file() => return serve(PathBuf::from(&args[2])).await,
        Some("serve") => return serve::main(&args[2..]).await,
        Some(p) if !p.starts_with('-') && args.len() == 2 => return serve(PathBuf::from(p)).await,
        _ => {}
    }
    eprintln!("usage: korat-serve <instance.toml> | ctl <name> <command> | models
       korat-serve serve <model> [--port N] [--api-key KEY] ...   (serve --help)
       korat-serve ls | new <name> [--module ID] [--port N] [--model-dir DIR]...
       korat-serve start | stop | rm | log <name | instance.toml>   (stop --all)
       korat-serve use <name | instance.toml> [--module ID | auto] [--restart] | gc
       korat-serve link [dir] | version");
    std::process::exit(2);
}

async fn serve(config: PathBuf) -> Result<()> {
    let inst = Instance::load(&config)?;
    run(inst, config, None, String::new()).await
}

/// Runs an instance (`serving`: the one model `serve <model>` serves; `root_path`: the path the API is served under).
pub(crate) async fn run(inst: Instance, config: PathBuf, serving: Option<Arc<openai::Serving>>, root_path: String) -> Result<()> {
    if inst.listen.is_empty() && inst.studio.is_empty() {
        bail!("{}: neither listen (the inference API) nor studio (the studio interface) is set", config.display());
    }
    let studio_addr = if inst.studio.is_empty() {
        None
    } else {
        let a: std::net::SocketAddr = inst.studio.parse().with_context(|| format!("studio = {}: an address like 127.0.0.1:8300", inst.studio))?;
        if !a.ip().is_loopback() {
            bail!("studio = {}: the studio interface listens on a loopback address only (reach it from elsewhere through an ssh tunnel)", inst.studio);
        }
        Some(a)
    };
    // (the GPU module for this machine's GPU, the only one the engine loads: a missing one stops it here, not at the
    // first job)
    match crate::home::engine_module(None, !inst.engine.as_os_str().is_empty(), crate::home::wanted_module().as_deref()).with_context(|| format!("instance {}", config.display()))? {
        Some((id, lib)) => tracing::info!("engine {} on GPU module {id} ({})", inst.engine_path().display(), lib.display()),
        None => tracing::info!("engine {}", inst.engine_path().display()),
    }
    std::fs::create_dir_all(inst.scratch())?;
    let engine = Engine::new(inst.engine_spec());
    let sock = inst.admin_socket();
    let app = Arc::new(App {
        config_path: home::canonical(&config).unwrap_or(config.clone()),
        inst: std::sync::RwLock::new(inst.clone()),
        sets: Default::default(),
        queue: Default::default(),
        engine: engine.clone(),
        jobs: Default::default(),
        stats: Default::default(),
        graph: Default::default(),
        serving,
        root_path,
    });
    tracing::info!("instance {}: mode {:?}, no models until the queue switches to some", inst.name, inst.mode);
    tokio::spawn(queue::run(app.clone()));
    // records of finished jobs expire
    {
        let app = app.clone();
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(std::time::Duration::from_secs(60)).await;
                app.gc();
            }
        });
    }
    {
        let app = app.clone();
        let sock = sock.clone();
        tokio::spawn(async move {
            if let Err(e) = admin::serve(app, &sock).await {
                tracing::error!("admin socket: {e:#}");
            }
        });
    }
    // on SIGTERM / ^C (Windows: ^C, ^Break, the console closing, the system shutting down) or when the admin socket
    // asks for it: stop taking connections, give running requests and open event streams (which never end on their
    // own) a few seconds, then stop the engine and exit
    let (down_tx, down_rx) = tokio::sync::watch::channel(false);
    {
        let app = app.clone();
        let sock = sock.clone();
        tokio::spawn(async move {
            #[cfg(unix)]
            {
                let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).expect("signal");
                tokio::select! {
                    _ = tokio::signal::ctrl_c() => {},
                    _ = term.recv() => {},
                    _ = admin::SHUTDOWN.notified() => {},
                }
            }
            #[cfg(windows)]
            {
                use tokio::signal::windows;
                let mut c = windows::ctrl_c().expect("signal");
                let mut b = windows::ctrl_break().expect("signal");
                let mut close = windows::ctrl_close().expect("signal");
                let mut shut = windows::ctrl_shutdown().expect("signal");
                tokio::select! {
                    _ = c.recv() => {},
                    _ = b.recv() => {},
                    _ = close.recv() => {},
                    _ = shut.recv() => {},
                    _ = admin::SHUTDOWN.notified() => {},
                }
            }
            tracing::info!("shutting down");
            let _ = down_tx.send(true);
            tokio::time::sleep(std::time::Duration::from_secs(5)).await;
            app.engine.stop().await;
            admin::remove_socket(&sock);
            std::process::exit(0);
        });
    }
    let down = |mut rx: tokio::sync::watch::Receiver<bool>| async move {
        let _ = rx.wait_for(|d| *d).await;
    };
    let mut servers = Vec::new();
    if !inst.listen.is_empty() {
        let listener = tokio::net::TcpListener::bind(&inst.listen).await.with_context(|| format!("binding {}", inst.listen))?;
        tracing::info!("inference API on http://{}", inst.listen);
        let router = api::router(app.clone());
        let rx = down_rx.clone();
        servers.push(tokio::spawn(async move { axum::serve(listener, router).with_graceful_shutdown(down(rx)).await }));
    }
    if let Some(a) = studio_addr {
        let listener = tokio::net::TcpListener::bind(a).await.with_context(|| format!("binding {a}"))?;
        tracing::info!("studio interface on http://{a}");
        let router = studio::router(app.clone());
        let rx = down_rx.clone();
        servers.push(tokio::spawn(async move { axum::serve(listener, router).with_graceful_shutdown(down(rx)).await }));
    }
    for s in servers {
        s.await??;
    }
    app.engine.stop().await;
    admin::remove_socket(&sock);
    Ok(())
}

