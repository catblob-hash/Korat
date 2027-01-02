//! korat-serve: one instance of the backend on one GPU (instance.rs). Two layers of requests share one ordered queue
//! (queue.rs): the local interface on a loopback address (studio.rs, reached over an ssh tunnel) and the admin socket
//! (admin.rs) switch the models, the inference API (api.rs; served on the loopback address too) runs jobs on them.
//!
//!   korat-serve <instance.toml>                   run
//!   korat-serve serve <model> [options]           serve one model over the OpenAI / Anthropic API, as `vllm serve`
//!                                                 (serve.rs)
//!   korat-serve ctl <name | socket> <command>     administer a running instance (see `korat-serve ctl x help`)
//!   korat-serve models                            the model files of the model folder, by role
//!   korat-serve plugins                           the plugins of this machine (plugins.rs)
//!   korat-serve ls | new | start | stop | rm | log | use | gc | link | version
//!                                                 the instances of this machine, for a front end that only logs in
//!                                                 (see home.rs)

mod args;
mod bare;
mod doors;
mod kernels;
mod nodes;
mod plugins;
mod store;

mod ace_flash;
mod admin;
mod api;
mod asked;
mod atem;
mod blend;
mod bpe;
#[cfg(all(test, unix))]
mod chat_tests;
#[cfg(test)]
mod chonk_tests;
#[cfg(all(test, unix))]
mod muse_tests;
mod clip;
mod instance;
mod engine;
#[cfg(all(test, unix))]
mod engine_tests;
mod film;
mod exr;
mod gguf_lm;
mod graph;
mod hdr;
mod home;
mod images;
mod jobs;
mod jinja;
mod llm;
mod language;
mod llm_params;
mod startup;
mod loudness;
#[cfg(test)]
mod bare_lm;
#[cfg(test)]
mod llm_config;
mod packed;
mod packing;
mod media;
mod models;
mod music;
mod official;
mod one_file;
mod onnx;
mod openai;
#[path = "../../plugins/official/speech/src/pcm.rs"]
mod pcm;
#[cfg(all(test, unix))]
mod pictures_record;
mod pe;
#[path = "../../plugins/official/phones/src/phones/mod.rs"]
mod phones;
mod pictures;
mod prompt;
mod queue;
mod raw;
mod replies;
mod responses;
#[path = "../../plugins/official/speech/src/saved_voice.rs"]
mod saved_voice;
#[path = "../../plugins/official/speech/src/script.rs"]
mod script;
mod serve;
mod services;
mod shape;
mod sight;
mod song;
mod speech;
mod square;
mod speech_chatter;
mod speech_fish;
mod speech_session;
mod speech_gguf;
#[path = "../../plugins/official/speech/src/speech_join.rs"]
mod speech_join;
mod speech_kokoro;
mod speech_omni;
mod speech_qwen;
#[path = "../../plugins/official/speech/src/speech_text.rs"]
mod speech_text;
mod speech_vox;
#[path = "../../plugins/official/speech/src/spoken/mod.rs"]
mod spoken;
mod state;
mod studio;
mod tekken;
mod template;
mod told;
mod texts;
mod tools;
mod vision;
mod voices;
#[cfg(windows)]
mod win;

use anyhow::Result;
use {anyhow::{bail, Context}, engine::Engine, instance::Instance, state::App, std::path::PathBuf, std::sync::Arc};

#[tokio::main]
async fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if !cfg!(feature = "engine") {
        kernels::without_engine();
    }
    match args.get(1).map(|s| s.as_str()) {
        // the node library, printed (`--disable-api-nodes`: without those)
        Some("nodes") => {
            let options = args::read(&args[2..])?;
            if cfg!(feature = "engine") {
                kernels::of_engine(&Instance::default().engine_spec());
                plugins::instance_at(options.plugins_dir.unwrap_or_else(|| home::home().join("plugins").join("serve")))?;
            } else if let Some(folder) = options.plugins_dir {
                plugins::at(folder);
            }
            println!("{}", nodes::library(options.api_nodes).text);
            return Ok(());
        }
        // the plugins of a folder, and what is wrong with those that are not used; what is to be done with them (store.rs)
        Some("plugins") if args.get(2).is_some_and(|a| a.starts_with("--")) => {
            if cfg!(feature = "engine") {
                kernels::of_engine(&Instance::default().engine_spec());
            }
            let end = args[2..].iter().position(|a| !a.starts_with("--plugins-directory=") && args::DOES.contains(&a.as_str())).map_or(args.len(), |i| i + 2);
            if let Some(d) = args::read(&args[2..end])?.plugins_dir {
                plugins::at(d);
            }
            println!("{:#}", store::command(&args[end..]).await?);
            return Ok(());
        }
        // A foreground instance tied to its caller’s stdin.
        Some("bare") => {
            let a = args::read(&args[2..])?;
            args::log(&a);
            return bare::serve(a).await;
        }
        _ => {}
    }
    // (an instance: its log as its options say)
    let own = match args.get(1) {
        Some(p) if p.ends_with(".toml") => Instance::load(std::path::Path::new(p)).map(|i| i.args).unwrap_or_default(),
        _ => vec![],
    };
    let of_instance = args.get(1).is_some_and(|p| p.ends_with(".toml"));
    let options = if of_instance { args::read(&[&own[..], &args[2..]].concat())? } else { args::Args::default() };
    args::log(&options);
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
        Some("args") => return home::args(&args[2..]).await,
        // (an instance's)
        Some("plugins") if args.len() >= 3 => {
            let config = home::find_config(&args[2]).await?;
            let mut inst = configured(&config)?;
            let mut words = &args[3..];
            if let Some(path) = words.first().and_then(|arg| arg.strip_prefix("--plugins-directory=")) {
                inst.options.plugins_dir = Some(path.into());
                words = &words[1..];
            }
            // `start` runs in the instance file's directory. Use the same folder while stopped.
            if let (Some(base), Some(dir)) = (config.parent(), &mut inst.options.plugins_dir) {
                *dir = base.join(&*dir);
            }
            inst.prepare_plugins()?;
            println!("{:#}", store::command(words).await?);
            return Ok(());
        }
        Some("version" | "--version") => return home::version(),
        Some("models") => {
            // models [<instance> | --model-dir DIR ...]: the files of an instance's model directories, or of these
            let rest = &args[2..];
            let d = match rest.first().map(String::as_str) {
                Some("--model-dir") => Instance { model_paths: rest.chunks(2).filter(|c| c[0] == "--model-dir").filter_map(|c| c.get(1).cloned()).collect(), ..Instance::default() },
                Some(name) => configured(&home::find_config(name).await?)?,
                None => Instance::default(),
            };
            let mut d = d;
            if d.name.is_empty() {
                d.name = "serve".into();
                d.no_engine = !cfg!(feature = "engine");
            }
            d.prepare_plugins()?;
            language::data_at(d.data_path());
            let kinds: Vec<String> = models::KINDS.iter().map(|s| s.to_string()).collect();
            println!("{}", serde_json::to_string_pretty(&admin::models_json(&d.dirs(), &kinds, None))?);
            return Ok(());
        }
        Some("--tokens") if args.len() >= 5 => {
            // debug: korat-serve --tokens <family> <folder of the tokenizers | text encoder> <prompt>...: a prompt as a picture model's text encoder is given it
            let at = std::path::Path::new(&args[3]);
            let folders = pictures::Folders::words(if at.is_dir() { at } else { std::path::Path::new(".") });
            for t in &args[4..] {
                println!("{}", pictures::with(folders.clone(), || korat_pictures::prompt::tokens(&args[2], at, t))?);
            }
            return Ok(());
        }
        // (serve <instance.toml>: an instance; serve <model> [options]: one model, as vLLM)
        Some("serve") if args.len() == 3 && args[2].ends_with(".toml") && std::path::Path::new(&args[2]).is_file() => return serve(PathBuf::from(&args[2])).await,
        Some("serve") => return serve::main(&args[2..]).await,
        Some(p) if of_instance || !p.starts_with('-') && args.len() == 2 => {
            let mut inst = Instance::load(std::path::Path::new(p))?;
            inst.start_with(options);
            return run(inst, PathBuf::from(p), None, String::new()).await;
        }
        _ => {}
    }
    eprintln!("usage: korat-serve <instance.toml> [options] | ctl <name> <command> | models
       korat-serve serve <model> [--port N] [--api-key KEY] ...   (serve --help)
       korat-serve ls | new <name> [--no-engine | --module ID] [--port N] [--model-dir DIR]...
       korat-serve start <name | instance.toml> [options]
       korat-serve stop | rm | log <name | instance.toml>   (stop --all)
       korat-serve args <name | instance.toml> [options | --clear]
       korat-serve plugins <name | instance.toml> install [--source=HOST] [--version=X.Y.Z] <plugin>...
       korat-serve plugins <name | instance.toml> [update [--source=HOST] [plugin]... | enable | disable | remove <plugin>... | updates | index [--compact] [--refresh]]
       korat-serve use <name | instance.toml> [--module ID | auto] [--restart] | gc
       korat-serve link [dir] | version | nodes
{}", args::USAGE);
    std::process::exit(2);
}

fn configured(config: &std::path::Path) -> Result<Instance> {
    let mut inst = Instance::load(config)?;
    let options = args::read(&inst.args)?;
    inst.start_with(options);
    Ok(inst)
}

async fn serve(config: PathBuf) -> Result<()> {
    let inst = configured(&config)?;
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
    if inst.no_engine && !inst.listen.is_empty() {
        bail!("an instance without an engine has no inference API");
    }
    if !inst.no_engine {
        match home::engine_module(None, !inst.engine.as_os_str().is_empty(), home::wanted_module().as_deref()).with_context(|| format!("instance {}", config.display()))? {
            Some((id, lib)) => tracing::info!("engine {} on kernel library {id} ({})", inst.engine_path().display(), lib.display()),
            None => tracing::info!("engine {}", inst.engine_path().display()),
        }
    }
    let sock = inst.admin_socket();
    let app = start_runtime(&inst, config, serving, root_path)?;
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

/// The queue and plugin host are shared by named instances and foreground servers.
fn start_runtime(inst: &Instance, config: PathBuf, serving: Option<Arc<openai::Serving>>, root_path: String) -> Result<Arc<App>> {
    inst.prepare_plugins()?;
    plugins::get_ready();
    inst.open_scratch()?;
    if !inst.no_engine {
        language::data_at(inst.data_path());
        language::ready();
        raw::sweep(&inst.data_path());
    }
    graph::KEEP_RUNS.store(inst.options.cache_runs, std::sync::atomic::Ordering::Relaxed);
    let engine = Engine::new(inst.engine_spec());
    let app = Arc::new(App {
        config_path: home::canonical(&config).unwrap_or(config.clone()),
        inst: std::sync::RwLock::new(inst.clone()),
        sets: Default::default(),
        queue: Default::default(),
        engine,
        jobs: Default::default(),
        stats: Default::default(),
        graph: Default::default(),
        serving,
        services: Default::default(),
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
    Ok(app)
}
