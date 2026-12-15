//! Korat desktop app: a node-graph front end for korat-serve instances, on this machine or over SSH. One window: the
//! instance manager lists the instances; one opens in its place (its backend starts, an SSH tunnel to it opens), the
//! chip at the top left goes back to the list. Opening another, or closing the window, stops the one open.
//!
//!   korat                                       the window
//!   korat --theme dark                          in a theme
//!   korat --headless --demo <scene> --shot x.png [--size 2400x1500] [--scale 2] [--frames 30]
//!                                               draw a demo scene off screen (scenes: see demo.rs)
//!   korat --headless --live --run-graph --data <dir> [--instance NAME] [--stop-after] [--shot x.png]
//!                                               open an instance (the first, or NAME) and run its tab in view
//!   korat --headless --live --setup <host> [--home DIR] [--name NAME] [--version V] [--switch-to V] --data <dir>
//!         [--model-dir DIR]... [--stop-after] [--delete-after | --uninstall-after]
//!                                               a new instance the dialog's way (a backend of its own: the newest
//!                                               stable of the release index, or V; another version put in its place if
//!                                               asked), then one text-to-image run; after: the instance deleted the
//!                                               manager's way, or the whole home (KORAT_RELEASES: another index)

// (a window program on Windows: no console of its own; one it was started from is borrowed for what it prints)
#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

mod accel;
mod app;
mod conn;
mod demo;
mod form;
mod graph;
mod i18n;
mod imgops;
mod instances;
mod jobs;
mod library;
mod local;
#[cfg(target_os = "macos")]
mod mac;
mod machine;
mod net;
mod ops;
mod outputs;
mod pics;
mod proc;
mod releases;
mod ui;
mod update;
#[cfg(windows)]
mod win;

use std::sync::Arc;
use std::time::{Duration, Instant};

use app::App;
use fluent::gpu::SURFACE_FORMAT;
use fluent::ui::{Clipboard, CursorKind, Input, Key, KeyPress, NoClipboard, Ui, UiMemory};
use fluent::{Gpu, Renderer, Scene, TextCtx};
use winit::application::ApplicationHandler;
use winit::dpi::{LogicalSize, PhysicalPosition, PhysicalSize};
use winit::event::{ElementState, Ime, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop, EventLoopProxy};
use winit::keyboard::{Key as WKey, KeyCode, ModifiersState, NamedKey, PhysicalKey};
use winit::window::{Window, WindowId};

struct Args(Vec<String>);

impl Args {
    fn value(&self, name: &str) -> Option<&str> {
        self.0.iter().position(|a| a == name).and_then(|i| self.0.get(i + 1)).map(String::as_str)
    }
    fn flag(&self, name: &str) -> bool {
        self.0.iter().any(|a| a == name)
    }
    /// Every value of a flag given more than once.
    fn values(&self, name: &str) -> Vec<String> {
        self.0.windows(2).filter(|w| w[0] == name).map(|w| w[1].clone()).collect()
    }
    fn num<T: std::str::FromStr>(&self, name: &str, default: T) -> Result<T, String> {
        match self.value(name) {
            Some(v) => v.parse().map_err(|_| format!("{name}: bad value {v}")),
            None => Ok(default),
        }
    }
}

/// One window's app and what its frames keep (the text and the renderer are every window's).
struct View {
    app: App,
    scene: Scene,
    mem: UiMemory,
    input: Input,
    started: Instant,
    last_frame: Instant,
    scale: f32,
    size_px: (u32, u32),
}

struct FrameOutcome {
    animating: bool,
    again: bool,
    wake_in: Option<f32>,
    cursor: CursorKind,
    /// A resize cursor the canvas asked for (edges as `graph::L` … bits; 0: none).
    resize: u8,
    ime_area: Option<fluent::ui::Rect>,
    submission: wgpu::SubmissionIndex,
}

impl View {
    fn new(app: App, scale: f32, size_px: (u32, u32)) -> Self {
        let now = Instant::now();
        Self { app, scene: Scene::default(), mem: UiMemory::default(), input: Input::default(), started: now, last_frame: now, scale, size_px }
    }

    fn frame(&mut self, text: &mut TextCtx, renderer: &mut Renderer, target: &wgpu::TextureView, clipboard: &mut dyn Clipboard) -> FrameOutcome {
        let t0 = Instant::now();
        let dt = t0.duration_since(self.last_frame).as_secs_f32().min(0.1);
        self.last_frame = t0;
        let time = t0.duration_since(self.started).as_secs_f32();
        // (what another `App` of the data folder changed in the settings, before anything here reads them)
        self.app.sync();
        let theme = self.app.theme();
        let size = (self.size_px.0 as f32 / self.scale, self.size_px.1 as f32 / self.scale);
        text.set_scale(self.scale);
        self.app.tick();
        let epoch = text.epoch;
        self.scene.clear();
        // (drags and the wheel move the canvas before the frame is built: drawn where the pointer is, not a frame late)
        ui::pre_frame(&mut self.app, &mut self.input);
        ui::take_resize_cursor();
        let mut ui = Ui::new(&mut self.scene, text, theme, &self.input, &mut self.mem, clipboard, self.scale, size, dt, time);
        fluent::el::set_theme(theme);
        fluent::el::set_window_size(size.0, size.1);
        fluent::el::set_window_scale(self.scale);
        let view = ui::root(&mut self.app);
        let again = fluent::el::render(view, &mut self.app, &mut ui);
        let (animating, wake_in, cursor, ime_area) = (ui.animating, ui.wake_in.or(ui.paint_wake_in), ui.cursor, ui.ime_area);
        let resize = ui::take_resize_cursor();
        drop(ui);
        let animating = animating || text.epoch != epoch;
        self.input.end_frame();
        text.flush_atlases(renderer);
        let submission = renderer.render(&self.scene, &theme, target, self.size_px);
        let again = again || fluent::el::take_repaint_request();
        FrameOutcome { animating, again, wake_in, cursor, resize, ime_area, submission }
    }
}

// ---------------------------------------------------------------- headless

fn run_headless(args: &Args) -> Result<(), String> {
    let size: (u32, u32) = {
        let s = args.value("--size").unwrap_or("2400x1500");
        let (w, h) = s.split_once('x').ok_or("--size WxH")?;
        (w.parse().map_err(|_| "--size")?, h.parse().map_err(|_| "--size")?)
    };
    let scale: f32 = args.num("--scale", 2.0)?;
    let frames: u32 = args.num("--frames", 30)?;
    let data = std::env::temp_dir().join(format!("korat-headless-{}", std::process::id()));
    let mut app = App::new(args.value("--data").map(std::path::PathBuf::from).unwrap_or(data), Arc::new(|| {}));
    outputs::clear_temp(&app.data_dir);
    app.system_dark = args.value("--theme") != Some("light");
    if let Some(scene) = args.value("--demo") {
        demo::load(&mut app, scene)?;
    } else if args.flag("--live") && args.flag("--run-graph") && args.value("--setup").is_none() {
        let want = args.value("--instance");
        let id = app.saved.instances.iter().find(|i| want.is_none_or(|w| i.name == w || i.conn.name == w)).map(|i| i.id).ok_or("no such instance in --data")?;
        instances::open(&mut app, id);
    }
    apply_args(&mut app, args);

    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let gpu = Arc::new(Gpu::new(instance, None)?);
    let mut renderer = Renderer::new(gpu.clone());
    let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("headless"),
        size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: SURFACE_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let target_view = target.create_view(&Default::default());
    let mut text = TextCtx::new(scale);
    let mut view = View::new(app, scale, size);
    let mut clipboard = NoClipboard;
    let wait: f32 = args.num("--wait", 0.0)?;
    let mut until = Instant::now() + Duration::from_secs_f32(wait);
    let mut frame_no = 0u32;
    let mut script = Script::from(args);
    while frame_no < frames || Instant::now() < until {
        if script.active && live_step(&mut view.app, &mut script) {
            // done: a few more frames so the result is on screen
            script.active = false;
            frame_no = frames.saturating_sub(15);
            until = Instant::now();
        }
        // A pointer for scenes that show one (the brush ring).
        if let Some(p) = args.value("--pointer").and_then(|p| p.split_once(',')).and_then(|(x, y)| Some((x.parse::<f32>().ok()?, y.parse::<f32>().ok()?))) {
            view.input.pointer = Some(p);
        }
        let outcome = view.frame(&mut text, &mut renderer, &target_view, &mut clipboard);
        let _ = gpu.device.poll(wgpu::PollType::Wait { submission_index: Some(outcome.submission), timeout: Some(Duration::from_secs(5)) });
        frame_no += 1;
        std::thread::sleep(Duration::from_millis(16));
    }
    if let Some(path) = args.value("--shot") {
        save_png(&gpu, &target, size, path)?;
        println!("wrote {path}");
    }
    if !view.app.demo && view.app.open.is_some() {
        // (as the window closing: a live run leaves its instance running unless asked to stop it)
        view.app.close_instance(script.stop_after);
    }
    app::flush_writes();
    conn::finish_stops(Duration::from_secs(60));
    Ok(())
}

/// A `--live` scripted run: the instance opens (made first with `--setup`), its backend starts, the tab in view runs
/// as Run does, every node is reported; the instance stops after (`--stop-after`), the backend is uninstalled
/// (`--uninstall-after`).
struct Script {
    active: bool,
    stage: u8,
    stop_after: bool,
    started: Instant,
    /// `--setup HOST`: the new-instance dialog's way first (look, install, make the instance `--name`), then a
    /// text-to-image run of a fresh two-node workflow
    setup: Option<String>,
    home: String,
    name: String,
    prompt: String,
    uninstall_after: bool,
    /// `--delete-after`: the instance deleted as the manager does it (its backend with it), then the machine looked at
    delete_after: bool,
    /// `--model-dir DIR` (any number): the new instance's model directories
    model_dirs: Vec<String>,
    /// `--version V`: the version to make the instance with (else the default, the newest stable one)
    version: Option<String>,
    /// `--switch-to V`: move the instance to this version before the run
    switch_to: Option<String>,
    /// the instance made or opened
    id: u64,
}

impl Script {
    fn from(args: &Args) -> Self {
        let setup = args.value("--setup").map(str::to_owned);
        Self {
            active: args.flag("--live") && (args.flag("--run-graph") || setup.is_some()),
            stage: if setup.is_some() { 20 } else { 0 },
            stop_after: args.flag("--stop-after"),
            started: Instant::now(),
            setup,
            home: args.value("--home").unwrap_or("").to_owned(),
            name: args.value("--name").unwrap_or("korat").to_owned(),
            prompt: args.value("--prompt").unwrap_or("a red apple on a wooden table, soft window light").to_owned(),
            uninstall_after: args.flag("--uninstall-after"),
            delete_after: args.flag("--delete-after"),
            model_dirs: args.values("--model-dir"),
            version: args.value("--version").map(str::to_owned),
            switch_to: args.value("--switch-to").map(str::to_owned),
            id: 0,
        }
    }
}

/// The `--setup` stages: the new-instance dialog driven as a person would.
fn setup_step(app: &mut App, s: &mut Script) -> bool {
    let say = |s: &Script, what: String| eprintln!("[{:6.1}s] {what}", s.started.elapsed().as_secs_f32());
    let settled = |app: &App| app.setup.busy.is_none() && app.setup.probe.is_some() && !app.setup.releases_busy;
    let report = |app: &App, s: &Script| {
        if let Some(n) = &app.setup.note {
            say(s, format!("note: {n}"));
        }
        if let Some(e) = &app.setup.error {
            say(s, format!("error: {e}"));
        }
    };
    match s.stage {
        20 => {
            ui::connect::open_new(app);
            if let Some(d) = app.draft.as_mut() {
                d.host = s.setup.clone().unwrap_or_default();
                d.home = s.home.clone();
            }
            say(s, format!("looking at {} (home {}), releases {}", s.setup.as_deref().unwrap_or(""), if s.home.is_empty() { "~/.korat" } else { &s.home }, releases::index_location()));
            app.setup.pick_new = s.version.clone();
            machine::look(app, false);
            s.stage = 21;
        }
        21 if settled(app) => {
            let probe = match app.setup.probe.clone() {
                Some(Ok(p)) => p,
                Some(Err(e)) => {
                    say(s, format!("cannot reach it: {}", e.words(s.setup.as_deref().unwrap_or(""))));
                    return true;
                }
                None => return false,
            };
            say(s, format!("machine: {} | problems {:?} | instance names there {:?}", probe.summary(), probe.problems(), probe.names));
            say(
                s,
                format!(
                    "instances there: {}",
                    probe
                        .instances()
                        .iter()
                        .map(|i| format!(
                            "{}({}, studio {}, version {}, pinned {}, module {})",
                            i["name"].as_str().unwrap_or(""),
                            if i["running"].as_bool() == Some(true) { "running" } else { "stopped" },
                            i["studio"],
                            i["version"],
                            i["pinned"],
                            i["module"]
                        ))
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
            );
            if let Some(Err(e)) = &app.setup.releases {
                say(s, format!("release index: {e}"));
                return true;
            }
            say(s, format!("offers: {}", app.setup.offers().iter().map(|o| format!("{} ({})", o.label(), o.about())).collect::<Vec<_>>().join(", ")));
            let modules = |o: &releases::Offer| o.release.files.iter().filter_map(|f| f.module.as_ref().map(|m| m.id.clone())).collect::<Vec<_>>();
            say(s, format!("modules: {:?}", app.setup.offers().iter().map(|o| format!("{}: {:?}, for this machine {}", o.version(), modules(o), o.sniffed.clone().unwrap_or_default())).collect::<Vec<_>>()));
            if probe.names.iter().any(|n| *n == s.name) {
                // (made before: taken over as it is)
                let conn = conn::ConnSettings { name: s.name.clone(), ..app.draft.clone().unwrap_or_default() };
                s.id = instances::add(app, s.name.clone(), conn);
                ui::connect::close(app);
                say(s, format!("instance {} is there already: opening it", s.name));
                s.stage = 23;
                return false;
            }
            app.setup.new_name = s.name.clone();
            app.setup.model_dirs = s.model_dirs.clone();
            let picked = app.setup.picked();
            let module = picked.as_ref().and_then(|p| app.setup.module_of(p));
            say(s, format!("making instance {} with {} (module {:?}, {} MB to download)", s.name, picked.map(|p| p.version().to_owned()).unwrap_or_default(), module.map(|m| m.info.id), app.setup.download_bytes() >> 20));
            machine::create(app);
            s.stage = 22;
        }
        22 => {
            if let Some(id) = app.open {
                // (made and opened: its backend starts; a version change first is done with it closed)
                report(app, s);
                s.id = id;
                if s.switch_to.is_some() {
                    app.close_instance(true);
                    conn::finish_stops(Duration::from_secs(60));
                    s.stage = 23;
                } else {
                    say(s, format!("opened {}", app.instance_name()));
                    s.stage = 27;
                }
            } else if app.setup.busy.is_none() && app.setup.error.is_some() {
                report(app, s);
                return true;
            }
        }
        23 => {
            if s.switch_to.is_none() {
                s.stage = 26;
                return false;
            }
            ui::connect::open_version(app, s.id);
            s.stage = 24;
        }
        24 if settled(app) => {
            say(s, format!("{} runs {:?}", s.name, app.setup.runs()));
            if let Some(v) = s.switch_to.take() {
                if !app.setup.offers().iter().any(|o| o.version() == v) {
                    say(s, format!("no version {v} for it in the index"));
                    return true;
                }
                app.setup.pick_new = Some(v);
            }
            let target = app.setup.target();
            let module = target.as_ref().and_then(|t| app.setup.module_of(t));
            say(s, format!("giving {} {:?} (module {:?})", s.name, target.map(|t| t.version().to_owned()), module.map(|m| m.info.id)));
            machine::change_version(app);
            s.stage = 25;
        }
        25 if app.setup.busy.is_none() && (app.setup.note.is_some() || app.setup.error.is_some()) => {
            report(app, s);
            if app.setup.error.is_some() {
                return true;
            }
            ui::connect::close(app);
            s.stage = 26;
        }
        26 => {
            instances::open(app, s.id);
            say(s, format!("opened {}", app.instance_name()));
            s.stage = 27;
        }
        27 if app.conn.link == conn::Link::Online && app.conn.info.is_object() => {
            // (a new tab's starter workflow goes: this run is one chain on the machine's first model into one Save)
            let first = conn::dit_names(&app.conn.models).into_iter().next().unwrap_or_default();
            let fam = conn::model_family(&app.conn.models, "diffusion_models", &first);
            let g = &mut app.graph;
            g.nodes.clear();
            g.wires.clear();
            let c = graph::add_chain(g, 0.0, 0.0, &fam);
            let out = g.add(graph::Op::Save, 1440.0, 0.0);
            if let Err(e) = g.connect(c.dec, 0, out, 0) {
                say(s, format!("graph: {e}"));
                return true;
            }
            if let Some(n) = g.node_mut(c.enc) {
                n.params.insert("prompt".into(), serde_json::json!(s.prompt));
            }
            if let Some(n) = g.node_mut(c.smp) {
                n.params.insert("steps".into(), serde_json::json!(12.0));
            }
            s.stage = 0;
        }
        27 => {
            if let conn::Link::NeedsSetup(e) | conn::Link::Down(e) = &app.conn.link {
                say(s, format!("backend: {e}"));
                return true;
            }
            if s.started.elapsed() > Duration::from_secs(900) {
                say(s, "gave up waiting for the backend".into());
                return true;
            }
        }
        _ => {}
    }
    false
}

fn live_step(app: &mut App, s: &mut Script) -> bool {
    let say = |s: &Script, what: String| eprintln!("[{:6.1}s] {what}", s.started.elapsed().as_secs_f32());
    if s.stage >= 20 {
        return setup_step(app, s);
    }
    match s.stage {
        0 => {
            if s.id == 0 {
                s.id = app.open.unwrap_or(0);
            }
            if let conn::Link::NeedsSetup(e) | conn::Link::Down(e) = &app.conn.link {
                say(s, format!("backend: {e}"));
                if let Some(log) = &app.conn.log {
                    say(s, format!("log:\n{log}"));
                }
                return true;
            }
            if app.conn.link == conn::Link::Online && app.conn.info.is_object() {
                let info = &app.conn.info;
                let fams: Vec<&str> = info["families"].as_object().map(|f| f.keys().map(String::as_str).collect()).unwrap_or_default();
                say(s, format!("online: {} backend {} device {} families {fams:?} diffusion models {:?}", info["name"].as_str().unwrap_or(""), info["version"].as_str().unwrap_or("?"), info["device"], conn::dit_names(&app.conn.models)));
                graph::refresh_families(app);
                say(s, format!("running the workflow ({} nodes)", app.graph.nodes.len()));
                graph::enqueue(app, None, None, 1);
                s.stage = 2;
            }
        }
        2 => {
            if app.graph.run.is_some() || !app.graph.queue.is_empty() {
                return false;
            }
            for f in &app.graph.done {
                say(s, format!("run #{} {}: {} ({})", f.no, f.label, f.words, if f.ok { "ok" } else { "failed" }));
            }
            for n in &app.graph.nodes {
                let jobs: Vec<String> = n.shown.iter().filter_map(|j| app.jobs.get(j)).map(|j| format!("{} {:?} accel {} loras {}", j.state, j.file, j.params["accel"], j.params["loras"])).collect();
                say(s, format!("node {} {}: {:?} {}", n.id, n.name(), n.state, jobs.join(" | ")));
            }
            if s.stop_after {
                say(s, "closing the instance (it stops)".into());
                app.close_instance(true);
                s.stop_after = false;
                s.stage = 3;
                return false;
            }
            return true;
        }
        3 => {
            conn::finish_stops(Duration::from_secs(60));
            say(s, "stopped".into());
            if s.delete_after {
                say(s, format!("deleting instance {} (as the manager does)", s.name));
                instances::delete(app, s.id);
                conn::finish_stops(Duration::from_secs(120));
                ui::connect::open_new(app);
                if let Some(d) = app.draft.as_mut() {
                    d.host = s.setup.clone().unwrap_or_default();
                    d.home = s.home.clone();
                }
                machine::look(app, false);
                s.stage = 7;
                return false;
            }
            if s.uninstall_after {
                ui::connect::open_version(app, s.id);
                s.stage = 4;
                return false;
            }
            return true;
        }
        4 if app.setup.busy.is_none() && app.setup.probe.is_some() => {
            say(s, "uninstalling".into());
            machine::uninstall(app);
            s.stage = 5;
        }
        5 if app.setup.busy.is_none() && (app.setup.note.is_some() || app.setup.error.is_some()) => {
            say(s, format!("uninstall: {:?} {:?}", app.setup.note, app.setup.error));
            s.stage = 6;
        }
        6 if app.setup.busy.is_none() && app.setup.probe.is_some() => {
            let p = app.setup.probe.clone().and_then(|p| p.ok()).unwrap_or_default();
            say(s, format!("after uninstall: installed {}, bin {:?}", p.installed(), p.bin));
            return true;
        }
        7 if app.setup.busy.is_none() && app.setup.probe.is_some() => {
            match app.setup.probe.clone() {
                Some(Ok(p)) => say(s, format!("after deleting: instance names there {:?}", p.names)),
                Some(Err(e)) => say(s, format!("after deleting: {}", e.words(s.setup.as_deref().unwrap_or("")))),
                None => {}
            }
            return true;
        }
        // (waiting for the dialog's work)
        4..=7 => {}
        _ => return true,
    }
    false
}

fn apply_args(app: &mut App, args: &Args) {
    if let Some(t) = args.value("--theme") {
        app.saved.theme = t.to_owned();
    }
    if let Some(l) = args.value("--lang") {
        app.saved.lang = l.to_owned();
    }
    crate::i18n::set(crate::i18n::of_setting(&app.saved.lang));
    app.update.auto = args.flag("--update");
}

fn save_png(gpu: &Gpu, texture: &wgpu::Texture, size: (u32, u32), path: &str) -> Result<(), String> {
    let row = size.0 * 4;
    let aligned = row.div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor { label: Some("readback"), size: (aligned * size.1) as u64, usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false });
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo { texture, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
        wgpu::TexelCopyBufferInfo { buffer: &buffer, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(aligned), rows_per_image: None } },
        wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
    );
    gpu.queue.submit([encoder.finish()]);
    let slice = buffer.slice(..);
    slice.map_async(wgpu::MapMode::Read, |_| {});
    gpu.device.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| e.to_string())?;
    let data = slice.get_mapped_range().map_err(|e| format!("{e:?}"))?;
    let mut rgba = Vec::with_capacity((row * size.1) as usize);
    for y in 0..size.1 as usize {
        let line = &data[y * aligned as usize..y * aligned as usize + row as usize];
        for px in line.as_chunks::<4>().0 {
            rgba.extend_from_slice(&[px[2], px[1], px[0], 255]);
        }
    }
    image::save_buffer(path, &rgba, size.0, size.1, image::ColorType::Rgba8).map_err(|e| e.to_string())
}

// ---------------------------------------------------------------- windowed

#[derive(Debug)]
enum UserEvent {
    /// Work posted to the app (its next frame runs it).
    Wake,
    /// Debug builds: a step of `KORAT_DEV_IME` (see `mac::dev`): the input source, a key, the end.
    #[cfg(all(debug_assertions, target_os = "macos"))]
    DevIme(DevIme),
}

#[cfg(all(debug_assertions, target_os = "macos"))]
#[derive(Debug)]
enum DevIme {
    Select(String),
    Done,
}

/// Debug builds: the window's NSView, for `mac::dev`.
#[cfg(all(debug_assertions, target_os = "macos"))]
fn dev_ime_view(window: &Window) -> Option<*mut objc2::runtime::AnyObject> {
    use winit::raw_window_handle::{HasWindowHandle, RawWindowHandle};
    match window.window_handle().ok()?.as_raw() {
        RawWindowHandle::AppKit(handle) => Some(handle.ns_view.as_ptr().cast()),
        _ => None,
    }
}

struct SystemClipboard(Option<arboard::Clipboard>);

impl Clipboard for SystemClipboard {
    fn get(&mut self) -> Option<String> {
        self.0.as_mut()?.get_text().ok()
    }
    fn set(&mut self, text: &str) {
        if let Some(c) = self.0.as_mut() {
            let _ = c.set_text(text);
        }
    }
}

/// The window: the instance manager, or the open instance.
struct Win {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    gpu: Arc<Gpu>,
    renderer: Renderer,
    text: TextCtx,
    view: View,
    present_blocked: bool,
    next_wake: Option<Instant>,
    last_click: Option<Instant>,
    title: String,
}

struct Shell {
    args: Args,
    proxy: EventLoopProxy<UserEvent>,
    win: Option<Win>,
    modifiers: ModifiersState,
    clipboard: SystemClipboard,
    error: Option<String>,
    /// Debug builds: the input source `KORAT_DEV_IME` took the place of.
    #[cfg(all(debug_assertions, target_os = "macos"))]
    dev_ime_before: Option<String>,
}

const BLOCKED_RETRY: Duration = Duration::from_millis(100);

fn cursor_icon(c: CursorKind) -> winit::window::CursorIcon {
    match c {
        CursorKind::Default => winit::window::CursorIcon::Default,
        CursorKind::Hand => winit::window::CursorIcon::Pointer,
        CursorKind::Text => winit::window::CursorIcon::Text,
        CursorKind::ColResize => winit::window::CursorIcon::ColResize,
        CursorKind::RowResize => winit::window::CursorIcon::RowResize,
        CursorKind::Grab => winit::window::CursorIcon::Grab,
        CursorKind::Grabbing => winit::window::CursorIcon::Grabbing,
        CursorKind::Crosshair => winit::window::CursorIcon::Crosshair,
    }
}

/// The cursor for resizing by edges (`graph::L` … bits): diagonal at a corner, sideways or up and down at an edge.
fn resize_icon(edges: u8) -> winit::window::CursorIcon {
    use graph::{B, L, R, T};
    use winit::window::CursorIcon;
    match edges {
        e if e == L | T || e == R | B => CursorIcon::NwseResize,
        e if e == R | T || e == L | B => CursorIcon::NeswResize,
        e if e & (T | B) != 0 && e & (L | R) == 0 => CursorIcon::NsResize,
        _ => CursorIcon::EwResize,
    }
}

/// The window's title: the instance's name while it is in view, or the app's.
fn title_of(app: &App) -> String {
    match app.open {
        Some(_) if !app.home => format!("{} · Korat", app.instance_name()),
        _ => "Korat".to_owned(),
    }
}

impl Shell {
    fn create_window(&mut self, event_loop: &ActiveEventLoop) -> Result<(), String> {
        #[allow(unused_mut)]
        let mut attributes = Window::default_attributes().with_title("Korat").with_inner_size(LogicalSize::new(1440.0, 920.0)).with_min_inner_size(LogicalSize::new(820.0, 560.0));
        #[cfg(target_os = "macos")]
        {
            use winit::platform::macos::WindowAttributesExtMacOS;
            attributes = attributes.with_titlebar_transparent(true).with_fullsize_content_view(true).with_title_hidden(true);
        }
        // (the title bar and the task switcher on Linux; macOS takes the bundle's icon, Windows the program's below)
        #[cfg(not(any(target_os = "macos", windows)))]
        {
            let icon = image::load_from_memory(include_bytes!("../icons/window.png")).ok().map(|icon| icon.to_rgba8());
            let icon = icon.and_then(|rgba| {
                let (w, h) = rgba.dimensions();
                winit::window::Icon::from_rgba(rgba.into_raw(), w, h).ok()
            });
            attributes = attributes.with_window_icon(icon);
        }
        let window = Arc::new(event_loop.create_window(attributes).map_err(|e| e.to_string())?);
        // (korat.exe's own icon, group 1 of its resources (build.rs), at the title bar's and the taskbar's sizes)
        #[cfg(windows)]
        {
            use winit::platform::windows::{IconExtWindows, WindowExtWindows};
            let scale = window.scale_factor();
            let icon = |points: f64| {
                let px = (points * scale).round() as u32;
                winit::window::Icon::from_resource(1, Some(PhysicalSize::new(px, px))).ok()
            };
            window.set_window_icon(icon(16.0));
            window.set_taskbar_icon(icon(32.0));
        }
        window.set_ime_allowed(true);
        // (what a Chinese input method types for the punctuation keys: see mac.rs)
        #[cfg(target_os = "macos")]
        mac::install();
        #[cfg(all(debug_assertions, target_os = "macos"))]
        if let Ok(plan) = std::env::var("KORAT_DEV_IME")
            && let Some((source, keys)) = plan.split_once(':')
            && let Some(view) = dev_ime_view(&window)
        {
            let (proxy, source, view) = (self.proxy.clone(), source.to_owned(), view as usize);
            let keys: Vec<u16> = keys.split(',').filter_map(|k| k.trim().parse().ok()).collect();
            std::thread::spawn(move || {
                let pause = |ms| std::thread::sleep(Duration::from_millis(ms));
                pause(2000);
                let _ = proxy.send_event(UserEvent::DevIme(DevIme::Select(source)));
                pause(1500);
                for key in keys {
                    eprintln!("dev-ime: key {key}");
                    mac::dev::press(view as *mut _, key);
                    pause(400);
                }
                let _ = proxy.send_event(UserEvent::DevIme(DevIme::Done));
            });
        }
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_with_display_handle(Box::new(event_loop.owned_display_handle())));
        let surface = instance.create_surface(window.clone()).map_err(|e| e.to_string())?;
        let gpu = Arc::new(Gpu::new(instance, Some(&surface))?);
        let renderer = Renderer::new(gpu.clone());
        let text = TextCtx::new(window.scale_factor() as f32);
        let px = window.inner_size();
        let caps = surface.get_capabilities(&gpu.adapter);
        if !caps.formats.contains(&SURFACE_FORMAT) {
            return Err(format!("surface does not support {SURFACE_FORMAT:?}: {:?}", caps.formats));
        }
        let mut config = surface.get_default_config(&gpu.adapter, px.width.max(1), px.height.max(1)).ok_or("surface is not compatible with the adapter")?;
        config.format = SURFACE_FORMAT;
        config.present_mode = wgpu::PresentMode::AutoVsync;
        // (one frame queued: a drag shows up on the next refresh, not two later)
        config.desired_maximum_frame_latency = 1;
        config.view_formats = vec![];
        surface.configure(&gpu.device, &config);

        let proxy = self.proxy.clone();
        let wake: Arc<dyn Fn() + Send + Sync> = Arc::new(move || {
            let _ = proxy.send_event(UserEvent::Wake);
        });
        let mut app = App::new(app::data_dir(), wake);
        app.system_dark = window.theme().is_none_or(|t| t == winit::window::Theme::Dark);
        apply_args(&mut app, &self.args);
        match self.args.value("--demo") {
            Some(scene) => demo::load(&mut app, scene)?,
            None => app.check_releases(),
        }
        let title = title_of(&app);
        window.set_title(&title);
        let view = View::new(app, window.scale_factor() as f32, (config.width, config.height));
        window.focus_window();
        window.request_redraw();
        self.win = Some(Win { window, surface, config, gpu, renderer, text, view, present_blocked: false, next_wake: None, last_click: None, title });
        Ok(())
    }

    /// The window goes, and the app with it: the open instance stops on its machine (waited for as the app leaves).
    fn close(&mut self, event_loop: &ActiveEventLoop) {
        if let Some(mut win) = self.win.take() {
            win.view.app.close_instance(true);
            win.window.set_visible(false);
        }
        event_loop.exit();
    }

    fn redraw(&mut self) {
        let Some(win) = self.win.as_mut() else {
            return;
        };
        let frame = match win.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(f) | wgpu::CurrentSurfaceTexture::Suboptimal(f) => Some(f),
            wgpu::CurrentSurfaceTexture::Lost | wgpu::CurrentSurfaceTexture::Outdated => {
                win.surface.configure(&win.gpu.device, &win.config);
                win.window.request_redraw();
                return;
            }
            _ => None,
        };
        let Some(frame) = frame else {
            // (hidden or minimised: the work posted to it still runs)
            win.present_blocked = true;
            win.view.app.tick();
            win.next_wake = Some(Instant::now() + BLOCKED_RETRY);
            return;
        };
        win.present_blocked = false;
        let target = frame.texture.create_view(&Default::default());
        let outcome = win.view.frame(&mut win.text, &mut win.renderer, &target, &mut self.clipboard);
        // (a pinch zooms for the one frame it arrives in; after it, Command or Control held says)
        win.view.input.zoom_modifier = self.modifiers.super_key() || self.modifiers.control_key();
        win.window.pre_present_notify();
        win.gpu.queue.present(frame);
        win.window.set_cursor(if outcome.resize != 0 { resize_icon(outcome.resize) } else { cursor_icon(outcome.cursor) });
        if let Some(area) = outcome.ime_area {
            let scale = win.view.scale as f64;
            win.window.set_ime_cursor_area(PhysicalPosition::new(area.x as f64 * scale, area.y as f64 * scale), PhysicalSize::new(area.w as f64 * scale, area.h as f64 * scale));
        }
        win.next_wake = outcome.wake_in.map(|s| Instant::now() + Duration::from_secs_f32(s.max(0.001)));
        if outcome.animating || outcome.again {
            win.window.request_redraw();
        }
        let title = title_of(&win.view.app);
        if title != win.title {
            win.window.set_title(&title);
            win.title = title;
        }
    }

    fn on_key(&mut self, event: winit::event::KeyEvent) {
        let Some(win) = self.win.as_mut() else {
            return;
        };
        if event.state != ElementState::Pressed {
            return;
        }
        let cmd = if cfg!(target_os = "macos") { self.modifiers.super_key() } else { self.modifiers.control_key() };
        let key = match &event.logical_key {
            WKey::Named(NamedKey::Enter) => Some(Key::Enter),
            WKey::Named(NamedKey::Backspace) => Some(Key::Backspace),
            WKey::Named(NamedKey::Delete) => Some(Key::Delete),
            WKey::Named(NamedKey::ArrowLeft) => Some(Key::Left),
            WKey::Named(NamedKey::ArrowRight) => Some(Key::Right),
            WKey::Named(NamedKey::ArrowUp) => Some(Key::Up),
            WKey::Named(NamedKey::ArrowDown) => Some(Key::Down),
            WKey::Named(NamedKey::Home) => Some(Key::Home),
            WKey::Named(NamedKey::End) => Some(Key::End),
            WKey::Named(NamedKey::Escape) => Some(Key::Escape),
            WKey::Named(NamedKey::Tab) => Some(Key::Tab),
            WKey::Named(NamedKey::PageUp) => Some(Key::PageUp),
            WKey::Named(NamedKey::PageDown) => Some(Key::PageDown),
            WKey::Character(s) if cmd => s.chars().next().map(|c| Key::Char(c.to_ascii_lowercase())),
            // (⌥ and a letter: the letter's key, whatever character ⌥ makes of it; the character still goes to a text field)
            WKey::Character(_) if self.modifiers.alt_key() => match event.physical_key {
                PhysicalKey::Code(code) => letter_of(code).map(Key::Char),
                PhysicalKey::Unidentified(_) => None,
            },
            _ => None,
        };
        if let Some(key) = key {
            win.view.input.keys.push(KeyPress { key, shift: self.modifiers.shift_key(), cmd, alt: self.modifiers.alt_key(), ctrl: self.modifiers.control_key() });
        }
        #[cfg(all(debug_assertions, target_os = "macos"))]
        if std::env::var_os("KORAT_DEV_IME").is_some() {
            eprintln!("dev-ime: a press typing {:?}", event.text.as_deref());
        }
        if !cmd
            && let Some(text) = &event.text
            && !text.chars().any(|c| c.is_control())
        {
            win.view.input.text.push_str(text);
        }
        win.window.request_redraw();
    }
}

impl ApplicationHandler<UserEvent> for Shell {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.win.is_some() {
            return;
        }
        if let Err(e) = self.create_window(event_loop) {
            self.error = Some(e);
            event_loop.exit();
        }
    }

    fn user_event(&mut self, _event_loop: &ActiveEventLoop, event: UserEvent) {
        match event {
            #[cfg(all(debug_assertions, target_os = "macos"))]
            UserEvent::DevIme(step) => {
                let Some(view) = self.win.as_ref().and_then(|win| dev_ime_view(&win.window)) else { return };
                match step {
                    DevIme::Select(source) => {
                        self.dev_ime_before = mac::dev::input_source(view);
                        eprintln!("dev-ime: input source {:?} -> {source}", self.dev_ime_before);
                        mac::dev::select_input_source(view, &source);
                    }
                    DevIme::Done => {
                        if let Some(before) = self.dev_ime_before.take() {
                            mac::dev::select_input_source(view, &before);
                        }
                        eprintln!("dev-ime: done, input source {:?}", mac::dev::input_source(view));
                        self.close(_event_loop);
                    }
                }
            }
            UserEvent::Wake => {
                if let Some(win) = self.win.as_mut() {
                    if win.present_blocked {
                        // (drawn as soon as it can be; its work runs at the next try)
                        win.next_wake = Some(Instant::now());
                    } else {
                        win.window.request_redraw();
                    }
                }
            }
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
        if let WindowEvent::RedrawRequested = event {
            self.redraw();
            return;
        }
        if let WindowEvent::KeyboardInput { event, .. } = event {
            self.on_key(event);
            return;
        }
        if let WindowEvent::CloseRequested = event {
            self.close(event_loop);
            return;
        }
        let Some(state) = self.win.as_mut() else {
            return;
        };
        let input = &mut state.view.input;
        let scale = state.view.scale;
        match event {
            WindowEvent::Resized(size) => {
                state.config.width = size.width.max(1);
                state.config.height = size.height.max(1);
                state.surface.configure(&state.gpu.device, &state.config);
                state.view.size_px = (state.config.width, state.config.height);
            }
            WindowEvent::ScaleFactorChanged { scale_factor, .. } => state.view.scale = scale_factor as f32,
            WindowEvent::ThemeChanged(theme) => state.view.app.system_dark = theme == winit::window::Theme::Dark,
            WindowEvent::Occluded(false) | WindowEvent::Focused(true) => state.present_blocked = false,
            WindowEvent::ModifiersChanged(m) => {
                self.modifiers = m.state();
                let held = [(self.modifiers.shift_key(), ui::MOD_SHIFT), (self.modifiers.control_key(), ui::MOD_CTRL), (self.modifiers.super_key(), ui::MOD_CMD), (self.modifiers.alt_key(), ui::MOD_ALT)];
                ui::set_mods(held.iter().filter(|(on, _)| *on).fold(0, |m, (_, b)| m | b));
                input.shift = self.modifiers.shift_key();
                input.alt = self.modifiers.alt_key();
                // Command (Control elsewhere) with the wheel zooms the workflow canvas.
                input.zoom_modifier = self.modifiers.super_key() || self.modifiers.control_key();
            }
            WindowEvent::PinchGesture { delta, .. } => {
                // (scaled so the canvas follows the fingers one to one: see `ZOOM_PER_PX`)
                input.scroll += delta as f32 / ui::ZOOM_PER_PX;
                input.scroll_is_pixels = true;
                input.zoom_modifier = true;
            }
            WindowEvent::CursorMoved { position, .. } => input.pointer = Some((position.x as f32 / scale, position.y as f32 / scale)),
            WindowEvent::CursorLeft { .. } => input.pointer = None,
            WindowEvent::MouseInput { state: button_state, button, .. } => match (button, button_state) {
                (MouseButton::Left, ElementState::Pressed) => {
                    let now = Instant::now();
                    let double = state.last_click.is_some_and(|l| now.duration_since(l) < Duration::from_millis(400));
                    state.last_click = Some(now);
                    // (the title bar's empty stretches move the window; a double click there zooms it, as macOS does)
                    if state.view.app.over_drag {
                        if double {
                            state.window.set_maximized(!state.window.is_maximized());
                        } else {
                            let _ = state.window.drag_window();
                        }
                        return;
                    }
                    input.down = true;
                    input.pressed = true;
                    input.double_click = double;
                }
                (MouseButton::Left, ElementState::Released) => {
                    input.down = false;
                    input.released = true;
                }
                (MouseButton::Right, ElementState::Pressed) => input.right_pressed = true,
                (MouseButton::Middle, ElementState::Pressed) => input.middle_pressed = true,
                _ => {}
            },
            WindowEvent::MouseWheel { delta, .. } => match delta {
                MouseScrollDelta::LineDelta(x, y) => {
                    input.scroll += y * 48.0;
                    input.scroll_x += x * 48.0;
                    input.scroll_is_pixels = false;
                }
                MouseScrollDelta::PixelDelta(p) => {
                    input.scroll += p.y as f32 / scale;
                    input.scroll_x += p.x as f32 / scale;
                    input.scroll_is_pixels = true;
                }
            },
            WindowEvent::Ime(ime) => match ime {
                Ime::Commit(text) => {
                    #[cfg(all(debug_assertions, target_os = "macos"))]
                    if std::env::var_os("KORAT_DEV_IME").is_some() {
                        eprintln!("dev-ime: a commit of {text:?}");
                    }
                    input.ime_preedit = None;
                    // (two commits before a frame: both, in order)
                    match &mut input.ime_commit {
                        Some(before) => before.push_str(&text),
                        None => input.ime_commit = Some(text),
                    }
                }
                Ime::Preedit(text, _) => input.ime_preedit = Some(text),
                Ime::Disabled => input.ime_preedit = None,
                Ime::Enabled => {}
            },
            WindowEvent::DroppedFile(path) => {
                input.hovered_file = false;
                input.dropped.push(path);
            }
            WindowEvent::HoveredFile(path) => {
                input.hovered_file = true;
                input.hovered_paths.push(path);
            }
            WindowEvent::HoveredFileCancelled => {
                input.hovered_file = false;
                input.hovered_paths.clear();
            }
            _ => return,
        }
        state.window.request_redraw();
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        let now = Instant::now();
        // (an update is in place: the app leaves, as when its window is closed, and the new one opens)
        if self.win.as_ref().is_some_and(|win| win.view.app.update.leaving) {
            self.close(event_loop);
        }
        let Some(win) = self.win.as_mut() else {
            event_loop.set_control_flow(ControlFlow::Wait);
            return;
        };
        if win.next_wake.is_some_and(|t| t <= now) {
            win.next_wake = None;
            if win.present_blocked {
                self.redraw();
            } else {
                win.window.request_redraw();
            }
        }
        match self.win.as_ref().and_then(|w| w.next_wake) {
            Some(when) if when <= Instant::now() => event_loop.set_control_flow(ControlFlow::Poll),
            Some(when) => event_loop.set_control_flow(ControlFlow::WaitUntil(when)),
            None => event_loop.set_control_flow(ControlFlow::Wait),
        }
    }

    fn exiting(&mut self, _: &ActiveEventLoop) {
        // (quitting closes the open instance as closing the window does: it stops)
        if let Some(mut win) = self.win.take() {
            win.view.app.close_instance(true);
            win.window.set_visible(false);
        }
        app::flush_writes();
        conn::finish_stops(Duration::from_secs(20));
    }
}

fn run_windowed(args: Args) -> Result<(), String> {
    outputs::clear_temp(&app::data_dir());
    update::clean(&app::data_dir());
    let event_loop = EventLoop::<UserEvent>::with_user_event().build().map_err(|e| e.to_string())?;
    let proxy = event_loop.create_proxy();
    let mut shell = Shell {
        args,
        proxy,
        win: None,
        modifiers: ModifiersState::empty(),
        clipboard: SystemClipboard(arboard::Clipboard::new().ok()),
        error: None,
        #[cfg(all(debug_assertions, target_os = "macos"))]
        dev_ime_before: None,
    };
    event_loop.run_app(&mut shell).map_err(|e| e.to_string())?;
    update::relaunch();
    match shell.error {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

fn main() {
    // as ssh's askpass (setting up a key with the password typed once): answer and leave, no window
    if let Some(file) = std::env::var_os(machine::ASKPASS_ENV) {
        machine::askpass(&file);
        return;
    }
    let args = Args(std::env::args().skip(1).collect());
    #[cfg(windows)]
    if !args.0.is_empty() {
        win::attach_console();
    }
    if args.flag("--help") || args.flag("-h") {
        println!(
            "korat [--theme system|light|dark] [--lang zh|en] [--update]\nkorat --headless (--demo SCENE | --live (--run-graph [--instance NAME] | --setup HOST [--name NAME] [--version V])) [--shot PNG] [--size WxH] [--scale F] [--frames N] [--wait SECONDS] [--data DIR] [--stop-after]"
        );
        return;
    }
    let result = if args.flag("--headless") { run_headless(&args) } else { run_windowed(args) };
    if let Err(e) = result {
        eprintln!("{e}");
        std::process::exit(1);
    }
}

/// The letter a key is on (a US layout's), for shortcuts with ⌥.
fn letter_of(code: KeyCode) -> Option<char> {
    use KeyCode::*;
    let letters = [KeyA, KeyB, KeyC, KeyD, KeyE, KeyF, KeyG, KeyH, KeyI, KeyJ, KeyK, KeyL, KeyM, KeyN, KeyO, KeyP, KeyQ, KeyR, KeyS, KeyT, KeyU, KeyV, KeyW, KeyX, KeyY, KeyZ];
    letters.iter().position(|k| *k == code).map(|i| (b'a' + i as u8) as char)
}
